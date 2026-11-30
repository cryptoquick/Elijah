#include "../src/ELIJAH.HC"
#include "../src/MATH.HC"
#include "../src/BPE.HC"
#include "TERRY.HC"
#include "TRAINMOD.HC"

class TrainWorkerArg {
  I64 tid;
  I64 num_threads;
  I64 batch;
  I64 T;
  ElijahTrainModel *model;
  ElijahTrainModel *grad;
  ElijahTrainAct   *act;
  I32 *tokens;
  I64 num_tokens;
  I32 *toks;
  I32 *tgts;
  U64 rng;
  F64 loss_sum;
  I64 count;
};

U0 *TrainWorker(U0 *p) {
  TrainWorkerArg *w = p(TrainWorkerArg *);
  ElijahZeroTrainModel(w->grad);
  w->loss_sum = 0.0;
  w->count = 0;
  I64 max_start = w->num_tokens - w->T - 2;
  I64 b, i;
  for (b = w->tid; b < w->batch; b += w->num_threads) {
    I64 pos = (XorShift64(&w->rng) % max_start(U64))(I64);
    for (i = 0; i < w->T; i++) {
      w->toks[i] = w->tokens[pos + i];
      w->tgts[i] = w->tokens[pos + i + 1];
    }
    F64 loss = ElijahTrainFwdBwd(w->model, w->grad, w->act, w->toks, w->tgts, w->T, 1, 0);
    w->loss_sum += loss;
    w->count++;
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

U0 Main(I64 argc, U8 **argv) {
  I64 steps = 215, batch = 60, ncores = 15, seq = 128;
  F64 peak_lr = 0.015;
  U8 *init_path = NULL;
  U8 *out_path = "elijah.bin";
  if (argc > 1) steps = strtol(argv[1], NULL, 10);
  if (argc > 2) batch = strtol(argv[2], NULL, 10);
  if (argc > 3) ncores = strtol(argv[3], NULL, 10);
  if (argc > 4) peak_lr = strtod(argv[4], NULL);
  if (argc > 5) seq = strtol(argv[5], NULL, 10);
  if (argc > 6) init_path = argv[6];
  if (argc > 7) out_path = argv[7];
  if (ncores < 1) ncores = 1;
  if (ncores > ELIJAH_MAX_CORES) ncores = ELIJAH_MAX_CORES;
  if (ncores > batch) ncores = batch;

  I32 cfd = open("data/BIBLE.TXT", O_RDONLY, 0);
  if (cfd < 0) cfd = open("BIBLE.TXT", O_RDONLY, 0);
  if (cfd < 0) cfd = open("bible.txt", O_RDONLY, 0);
  if (cfd < 0) { "missing data/BIBLE.TXT\n"; return; }
  I64 file_len = lseek(cfd, 0, 2);
  lseek(cfd, 0, 0);
  U8 *text = MAlloc(file_len + 1);
  read(cfd, text, file_len);
  text[file_len] = 0;
  close(cfd);

  BpeTok *tok = CAlloc(sizeof(BpeTok));
  if (init_path) {
    if (BpeLoad(tok, "weights/elijah_bpe.bin") < 0 && BpeLoad(tok, "elijah_bpe.bin") < 0) {
      "missing elijah_bpe.bin\n";
      return;
    }
    "loaded elijah_bpe.bin | seq=%d | cores=%d\n", seq, ncores;
  } else {
    "training bpe vocab=%d on %d bytes...\n", ELIJAH_VOCAB, file_len;
    BpeTrain(tok, text, file_len, ELIJAH_VOCAB);
    BpeSave(tok, "elijah_bpe.bin");
  }

  I32 *tokens = MAlloc(file_len * sizeof(I32));
  I64 num_tokens = BpeEncode(tok, text, file_len, tokens);
  "encoded %d tokens (%.2fx) | cores=%d | batch=%d | seq=%d\n",
    num_tokens, file_len(F64) / num_tokens(F64), ncores, batch, seq;
  fflush(NULL);
  Free(text);

  ElijahTrainModel *m = CAlloc(sizeof(ElijahTrainModel));
  ElijahTrainModel *grad = CAlloc(sizeof(ElijahTrainModel));
  ElijahTrainModel *mom = CAlloc(sizeof(ElijahTrainModel));
  if (init_path) {
    if (ElijahLoadTrainModel(m, init_path, seq) < 0) { "failed to load %s\n", init_path; return; }
    "resumed %s\n", init_path;
  } else {
    ElijahAllocTrainModel(m, seq);
    ElijahInitTrainWeights(m, 7777777);
  }
  ElijahAllocTrainModel(grad, seq);
  ElijahAllocTrainModel(mom, seq);

  TerryOpt *opt = CAlloc(sizeof(TerryOpt));
  opt->lr = peak_lr; opt->beta = 0.95; opt->table_beta = 0.95;
  opt->wd = 0.01; opt->target_rms = 0.2; opt->ns_steps = 5;
  opt->warmup_steps = steps / 10;
  if (opt->warmup_steps < 10) opt->warmup_steps = 10;
  opt->m = mom;
  opt->ns_scratch = AllocF64(1024 * 1024);

  F64 *layer_scr[ELIJAH_LAYERS];
  I64 i;
  for (i = 0; i < ELIJAH_LAYERS; i++) layer_scr[i] = AllocF64(1024 * 1024);

  TrainWorkerArg args[ELIJAH_MAX_CORES];
  ElijahTrainModel *srcs[ELIJAH_MAX_CORES];
  pthread_t *th[ELIJAH_MAX_CORES];
  for (i = 0; i < ncores; i++) {
    args[i].tid = i; args[i].num_threads = ncores; args[i].batch = batch; args[i].T = seq;
    args[i].model = m;
    args[i].grad = CAlloc(sizeof(ElijahTrainModel));
    ElijahAllocTrainModel(args[i].grad, seq);
    args[i].act = ElijahAllocTrainAct(m, seq);
    args[i].tokens = tokens; args[i].num_tokens = num_tokens;
    args[i].toks = MAlloc(seq * sizeof(I32));
    args[i].tgts = MAlloc(seq * sizeof(I32));
    args[i].rng = 1337 + i * 999983;
    srcs[i] = args[i].grad;
  }

  U64 t0 = NowMilliseconds();
  I64 step, total_toks = 0;
  F64 inv_b = 1.0 / batch(F64);
  for (step = 0; step < steps; step++) {
    for (i = 0; i < ncores; i++) pthread_create(&th[i], NULL, &TrainWorker, &args[i]);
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
    for (i = 0; i < ncores; i++) { loss_sum += args[i].loss_sum; cnt += args[i].count; }

    F64 lr = CosineLr(step, steps, peak_lr, peak_lr * 0.1, opt->warmup_steps);
    TerryStepModelMP(opt, m, grad, lr, layer_scr);
    total_toks += batch * seq;

    if (step % 5 == 0 || step == steps - 1) {
      F64 sec = (NowMilliseconds() - t0)(F64) / 1000.0;
      if (sec < 0.001) sec = 0.001;
      "step %4d/%d | loss %.4f | lr %.5f | %.0f tok/s | %.1fs\n",
        step, steps, loss_sum / cnt(F64), lr, total_toks(F64) / sec, sec;
      fflush(NULL);
    }
    if (step > 0 && step % 25 == 0) ElijahSaveTrainModel(m, out_path);
  }
  ElijahSaveTrainModel(m, out_path);
  "saved %s\n", out_path;
}
