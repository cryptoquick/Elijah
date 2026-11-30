#include "../src/ELIJAH.HC"
#include "../src/MATH.HC"
#include "../src/BPE.HC"
#include "TERRY.HC"
#include "TRAINMOD.HC"

#define SFT_MAX_T 128

class QAPair {
  I64 off;
  I64 len;
};

class SftSample {
  I64 T;
  I32 toks[SFT_MAX_T];
  I32 tgts[SFT_MAX_T];
};

class SftWorkerArg {
  I64 tid;
  I64 num_threads;
  I64 batch;
  ElijahTrainModel *model;
  ElijahTrainModel *grad;
  ElijahTrainAct   *act;
  SftSample        *samples;
  I64 n_samples;
  U64 rng;
  F64 loss_sum;
  I64 count;
  I64 toks_done;
};

U0 *SftWorker(U0 *p) {
  SftWorkerArg *w = p(SftWorkerArg *);
  ElijahZeroTrainModel(w->grad);
  w->loss_sum = 0.0;
  w->count = 0;
  w->toks_done = 0;
  I64 b;
  for (b = w->tid; b < w->batch; b += w->num_threads) {
    I64 idx = (XorShift64(&w->rng) % w->n_samples(U64))(I64);
    F64 loss = ElijahTrainFwdBwd(w->model, w->grad, w->act, w->samples[idx].toks, w->samples[idx].tgts, w->samples[idx].T, 1, 0);
    w->loss_sum += loss;
    w->count++;
    w->toks_done += w->samples[idx].T;
  }
  return NULL;
}

class AccumLayerArg {
  ElijahTrainModel *dst;
  ElijahTrainModel **srcs;
  I64 nsrcs;
  I64 layer;
  F64 scale;
};

U0 *AccumLayerWorker(U0 *p) {
  AccumLayerArg *a = p(AccumLayerArg *);
  ZeroAndAccumLayer(a->dst, a->srcs, a->nsrcs, a->layer, a->scale);
  return NULL;
}

class OptLayerArg {
  TerryOpt *opt;
  ElijahTrainModel *m;
  ElijahTrainModel *g;
  I64 layer;
  F64 lr;
  F64 eff_rms;
  I64 eff_ns;
  F64 t;
  F64 *scr;
};

U0 *OptLayerWorker(U0 *p) {
  OptLayerArg *a = p(OptLayerArg *);
  ElijahTrainModel *m = a->m, *g = a->g, *mom = a->opt->m;
  I64 i = a->layer;
  TerryOpt *opt = a->opt;
  F64 lr = a->lr, eff_rms = a->eff_rms, t = a->t;
  I64 eff_ns = a->eff_ns;
  F64 *scr = a->scr;

  TerryUpdateTable(opt, m->l[i].rms_att, g->l[i].rms_att, mom->l[i].rms_att, m->dim, lr, eff_rms, 1.0);
  TerryUpdateMatrixScr(opt, m->l[i].wq, g->l[i].wq, mom->l[i].wq, m->dim, m->dim, lr, eff_rms, eff_ns, t, scr);
  TerryUpdateMatrixScr(opt, m->l[i].wk, g->l[i].wk, mom->l[i].wk, m->kv_dim, m->dim, lr, eff_rms, eff_ns, t, scr);
  TerryUpdateMatrixScr(opt, m->l[i].wv, g->l[i].wv, mom->l[i].wv, m->kv_dim, m->dim, lr, eff_rms, eff_ns, t, scr);
  TerryUpdateMatrixScr(opt, m->l[i].wo, g->l[i].wo, mom->l[i].wo, m->dim, m->dim, lr, eff_rms, eff_ns, t, scr);
  TerryUpdateTable(opt, m->l[i].q_norm, g->l[i].q_norm, mom->l[i].q_norm, m->head_dim, lr, eff_rms, 1.0);
  TerryUpdateTable(opt, m->l[i].k_norm, g->l[i].k_norm, mom->l[i].k_norm, m->head_dim, lr, eff_rms, 1.0);
  TerryUpdateTable(opt, m->l[i].rms_ffn, g->l[i].rms_ffn, mom->l[i].rms_ffn, m->dim, lr, eff_rms, 1.0);
  TerryUpdateMatrixScr(opt, m->l[i].w_gate, g->l[i].w_gate, mom->l[i].w_gate, m->mlp_hid, m->dim, lr, eff_rms, eff_ns, t, scr);
  TerryUpdateMatrixScr(opt, m->l[i].w_up, g->l[i].w_up, mom->l[i].w_up, m->mlp_hid, m->dim, lr, eff_rms, eff_ns, t, scr);
  TerryUpdateMatrixScr(opt, m->l[i].w_down, g->l[i].w_down, mom->l[i].w_down, m->dim, m->mlp_hid, lr, eff_rms, eff_ns, t, scr);
  return NULL;
}

U0 TerryStepModelMP(TerryOpt *opt, ElijahTrainModel *m, ElijahTrainModel *g, F64 lr, F64 **layer_scr) {
  opt->step_count++;
  F64 t = 1.0;
  if (opt->warmup_steps > 0) {
    t = opt->step_count(F64) / opt->warmup_steps(F64);
    if (t > 1.0) t = 1.0;
  }
  F64 eff_rms = opt->target_rms * (0.2 + 0.8 * t);
  I64 eff_ns = (opt->ns_steps(F64) * t + 0.5)(I64);
  if (eff_ns < 2) eff_ns = 2;

  OptLayerArg larg[ELIJAH_LAYERS];
  pthread_t *lth[ELIJAH_LAYERS];
  I64 i;
  for (i = 0; i < m->layers; i++) {
    larg[i].opt = opt; larg[i].m = m; larg[i].g = g; larg[i].layer = i;
    larg[i].lr = lr; larg[i].eff_rms = eff_rms; larg[i].eff_ns = eff_ns; larg[i].t = t;
    larg[i].scr = layer_scr[i];
    pthread_create(&lth[i], NULL, &OptLayerWorker, &larg[i]);
  }
  ElijahTrainModel *mom = opt->m;
  TerryUpdateTable(opt, m->tok_emb, g->tok_emb, mom->tok_emb, m->vocab * m->dim, lr, eff_rms, 1.0);
  TerryUpdateTable(opt, m->rms_final, g->rms_final, mom->rms_final, m->dim, lr, eff_rms, 1.0);
  for (i = 0; i < m->layers; i++) pthread_join(lth[i], NULL);
}

I64 ParseQA(U8 *text, I64 file_len, QAPair *pairs) {
  I64 n = 0, i = 0, start = -1, line_start = 1;
  while (i < file_len) {
    if (line_start && i + 6 < file_len && text[i] == 'S' && text[i + 1] == 'y' && text[i + 2] == 's' && text[i + 6] == ':') {
      if (start >= 0) {
        pairs[n].off = start;
        pairs[n].len = i - start;
        n++;
      }
      start = i;
    }
    if (text[i] == '\n') line_start = 1;
    else line_start = 0;
    i++;
  }
  if (start >= 0) {
    pairs[n].off = start;
    pairs[n].len = file_len - start;
    n++;
  }
  return n;
}

U0 Main(I64 argc, U8 **argv) {
  I64 steps = 150, batch = 30, ncores = 15;
  F64 peak_lr = 0.003;
  U8 *in_path = "elijah_yarn.bin";
  U8 *out_path = "elijah_sft_2048.bin";
  if (argc > 1) steps = strtol(argv[1], NULL, 10);
  if (argc > 2) batch = strtol(argv[2], NULL, 10);
  if (argc > 3) ncores = strtol(argv[3], NULL, 10);
  if (argc > 4) peak_lr = strtod(argv[4], NULL);
  if (argc > 5) in_path = argv[5];
  if (argc > 6) out_path = argv[6];
  if (ncores < 1) ncores = 1;
  if (ncores > ELIJAH_MAX_CORES) ncores = ELIJAH_MAX_CORES;
  if (ncores > batch) ncores = batch;

  BpeTok *tok = CAlloc(sizeof(BpeTok));
  if (BpeLoad(tok, "weights/elijah_bpe.bin") < 0 && BpeLoad(tok, "elijah_bpe.bin") < 0) {
    "missing elijah_bpe.bin\n";
    return;
  }
  ElijahTrainModel *m = CAlloc(sizeof(ElijahTrainModel));
  if (ElijahLoadTrainModel(m, in_path, ELIJAH_SEQ) < 0) {
    "missing %s\n", in_path;
    return;
  }

  I32 cfd = open("data/QNA.TXT", O_RDONLY, 0);
  if (cfd < 0) cfd = open("QNA.TXT", O_RDONLY, 0);
  if (cfd < 0) cfd = open("qna.txt", O_RDONLY, 0);
  if (cfd < 0) { "missing data/QNA.TXT\n"; return; }
  I64 file_len = lseek(cfd, 0, 2);
  lseek(cfd, 0, 0);
  U8 *text = MAlloc(file_len + 1);
  read(cfd, text, file_len);
  text[file_len] = 0;
  close(cfd);

  QAPair *pairs = MAlloc(sizeof(QAPair) * (file_len / 4 + 8));
  I64 n_pairs = ParseQA(text, file_len, pairs);
  SftSample *samples = MAlloc(sizeof(SftSample) * (n_pairs + 1));
  I32 *sc = MAlloc(4096 * sizeof(I32));
  I64 p, i, n_samples = 0;
  for (p = 0; p < n_pairs; p++) {
    if (pairs[p].len >= 4096) continue;
    I64 enc_len = BpeEncode(tok, text + pairs[p].off, pairs[p].len, sc);
    if (enc_len < 2 || enc_len > SFT_MAX_T) continue;
    I64 T = enc_len - 1;
    samples[n_samples].T = T;
    for (i = 0; i < T; i++) {
      samples[n_samples].toks[i] = sc[i];
      samples[n_samples].tgts[i] = sc[i + 1];
    }
    n_samples++;
  }
  "SFT encoded %d samples (from %d pairs) | cores=%d | batch=%d\n", n_samples, n_pairs, ncores, batch;
  fflush(NULL);
  Free(sc); Free(pairs); Free(text);
  if (n_samples < 1) return;

  ElijahTrainModel *grad = CAlloc(sizeof(ElijahTrainModel));
  ElijahTrainModel *mom = CAlloc(sizeof(ElijahTrainModel));
  ElijahAllocTrainModel(grad, SFT_MAX_T);
  ElijahAllocTrainModel(mom, SFT_MAX_T);

  TerryOpt *opt = CAlloc(sizeof(TerryOpt));
  opt->lr = peak_lr; opt->beta = 0.95; opt->table_beta = 0.95;
  opt->wd = 0.01; opt->target_rms = 0.2; opt->ns_steps = 5;
  opt->warmup_steps = steps / 10;
  if (opt->warmup_steps < 10) opt->warmup_steps = 10;
  opt->m = mom;
  opt->ns_scratch = AllocF64(1024 * 1024);

  F64 *layer_scr[ELIJAH_LAYERS];
  for (i = 0; i < ELIJAH_LAYERS; i++) layer_scr[i] = AllocF64(1024 * 1024);

  SftWorkerArg args[ELIJAH_MAX_CORES];
  ElijahTrainModel *srcs[ELIJAH_MAX_CORES];
  pthread_t *th[ELIJAH_MAX_CORES];
  for (i = 0; i < ncores; i++) {
    args[i].tid = i; args[i].num_threads = ncores; args[i].batch = batch;
    args[i].model = m;
    args[i].grad = CAlloc(sizeof(ElijahTrainModel));
    ElijahAllocTrainModel(args[i].grad, SFT_MAX_T);
    args[i].act = ElijahAllocTrainAct(m, SFT_MAX_T);
    args[i].samples = samples; args[i].n_samples = n_samples;
    args[i].rng = 424242 + i * 999983;
    srcs[i] = args[i].grad;
  }

  U64 t0 = NowMilliseconds();
  I64 step, total_toks = 0;
  F64 inv_b = 1.0 / batch(F64);
  for (step = 0; step < steps; step++) {
    for (i = 0; i < ncores; i++) pthread_create(&th[i], NULL, &SftWorker, &args[i]);
    for (i = 0; i < ncores; i++) pthread_join(th[i], NULL);

    AccumLayerArg aarg[ELIJAH_LAYERS];
    pthread_t *ath[ELIJAH_LAYERS];
    for (i = 0; i < m->layers; i++) {
      aarg[i].dst = grad; aarg[i].srcs = srcs; aarg[i].nsrcs = ncores;
      aarg[i].layer = i; aarg[i].scale = inv_b;
      pthread_create(&ath[i], NULL, &AccumLayerWorker, &aarg[i]);
    }
    ZeroAndAccumHead(grad, srcs, ncores, inv_b);
    for (i = 0; i < m->layers; i++) pthread_join(ath[i], NULL);

    F64 loss_sum = 0.0;
    I64 cnt = 0;
    for (i = 0; i < ncores; i++) {
      loss_sum += args[i].loss_sum;
      cnt += args[i].count;
      total_toks += args[i].toks_done;
    }

    F64 lr = CosineLr(step, steps, peak_lr, peak_lr * 0.1, opt->warmup_steps);
    TerryStepModelMP(opt, m, grad, lr, layer_scr);

    if (step % 5 == 0 || step == steps - 1) {
      F64 sec = (NowMilliseconds() - t0)(F64) / 1000.0;
      if (sec < 0.001) sec = 0.001;
      "sft step %4d/%d | loss %.4f | lr %.5f | %.0f tok/s | %.1fs\n",
        step, steps, loss_sum / cnt(F64), lr, total_toks(F64) / sec, sec;
      fflush(NULL);
    }
  }
  ElijahSaveTrainModel(m, out_path);
  "saved %s\n", out_path;
}
