#ifndef ELIJAH_MODEL_HC
#define ELIJAH_MODEL_HC

#include "ELIJAH.HC"
#include "MATH.HC"

F64 g_samp_probs[ELIJAH_VOCAB];
I32 g_samp_idx[ELIJAH_VOCAB];
U8  g_samp_seen[ELIJAH_VOCAB];

ElijahAct *ElijahAllocInfer(ElijahModel *m, I64 max_seq) {
  ElijahAct *a = CAlloc(sizeof(ElijahAct));
  I64 i;
  a->seq = max_seq;
  a->x = AllocF64(m->dim);
  a->xb = AllocF64(m->dim);
  a->xb2 = AllocF64(m->dim);
  a->q = AllocF64(m->dim);
  a->att = AllocF64(max_seq);
  a->att_out = AllocF64(m->dim);
  a->gate = AllocF64(m->mlp_hid);
  a->up = AllocF64(m->mlp_hid);
  a->swiglu = AllocF64(m->mlp_hid);
  a->mlp_out = AllocF64(m->dim);
  a->logits = AllocF64(m->vocab);
  for (i = 0; i < m->layers; i++) {
    a->l_k[i] = AllocF64(max_seq * m->kv_dim);
    a->l_v[i] = AllocF64(max_seq * m->kv_dim);
  }
  return a;
}

U0 ElijahFreeInfer(ElijahAct *a, I64 layers) {
  I64 i;
  if (!a) return;
  Free(a->x); Free(a->xb); Free(a->xb2); Free(a->q);
  Free(a->att); Free(a->att_out);
  Free(a->gate); Free(a->up); Free(a->swiglu);
  Free(a->mlp_out); Free(a->logits);
  for (i = 0; i < layers; i++) {
    Free(a->l_k[i]);
    Free(a->l_v[i]);
  }
  Free(a);
}

U0 ElijahFreeModel(ElijahModel *m) {
  I64 i;
  if (!m) return;
  Free(m->tok_emb);
  Free(m->rms_final);
  Free(m->rope_cos);
  Free(m->rope_sin);
  FreeQMat(m->q_emb);
  for (i = 0; i < m->layers; i++) {
    Free(m->l[i].rms_att);
    Free(m->l[i].q_norm);
    Free(m->l[i].k_norm);
    Free(m->l[i].rms_ffn);
    FreeQMat(m->l[i].q_wq);
    FreeQMat(m->l[i].q_wk);
    FreeQMat(m->l[i].q_wv);
    FreeQMat(m->l[i].q_wo);
    FreeQMat(m->l[i].q_gate);
    FreeQMat(m->l[i].q_up);
    FreeQMat(m->l[i].q_down);
  }
}

I64 ElijahLoad(ElijahModel *m, U8 *path) {
  I32 fd = open(path, O_RDONLY, 0);
  if (fd < 0) return -1;
  I64 sz = lseek(fd, 0, 2);
  lseek(fd, 0, 0);
  U8 *buf = MAlloc(sz);
  read(fd, buf, sz);
  close(fd);

  U8 *p = buf;
  I64 magic = 0, v = 0, ly = 0, d = 0, qh = 0, kvh = 0, mh = 0;
  MemCpy(&magic, p, sizeof(I64)); p += sizeof(I64);
  MemCpy(&v, p, sizeof(I64));     p += sizeof(I64);
  MemCpy(&ly, p, sizeof(I64));    p += sizeof(I64);
  MemCpy(&d, p, sizeof(I64));     p += sizeof(I64);
  MemCpy(&qh, p, sizeof(I64));    p += sizeof(I64);
  MemCpy(&kvh, p, sizeof(I64));   p += sizeof(I64);
  MemCpy(&mh, p, sizeof(I64));    p += sizeof(I64);
  if (magic != 0x484A494C45) {
    Free(buf);
    return -1;
  }

  m->vocab = v; m->layers = ly; m->dim = d;
  m->q_heads = qh; m->kv_heads = kvh;
  m->head_dim = d / qh;
  m->kv_dim = kvh * m->head_dim;
  m->mlp_hid = mh;
  m->seq = ELIJAH_SEQ;

  m->tok_emb = AllocF64(m->vocab * m->dim);
  I64 n = m->vocab * m->dim * sizeof(F64); MemCpy(m->tok_emb, p, n); p += n;
  m->q_emb = QuantizeMat(m->tok_emb, m->vocab * m->dim);

  I64 kvd = m->kv_dim, hd = m->head_dim, mh_sz = m->mlp_hid;
  I64 per_layer = d + d * d + kvd * d + kvd * d + d * d + hd + hd + d + mh_sz * d + mh_sz * d + d * mh_sz;
  I64 expected_base = 7 * sizeof(I64) + (v * d + d + ly * per_layer) * sizeof(F64);
  if (sz >= expected_base + (m->dim * 64 + 1) * sizeof(F64)) {
    p += (m->dim * 64 + 1) * sizeof(F64);
  }

  m->rms_final = AllocF64(m->dim);
  n = m->dim * sizeof(F64); MemCpy(m->rms_final, p, n); p += n;

  m->rope_cos = AllocF64(m->seq * (m->head_dim / 2));
  m->rope_sin = AllocF64(m->seq * (m->head_dim / 2));
  RopeInit(m->rope_cos, m->rope_sin, m->seq, m->head_dim, ELIJAH_ROPE_THETA, ELIJAH_ORIG_SEQ);

  F64 *tmp = AllocF64(m->mlp_hid * m->dim);
  I64 i;
  for (i = 0; i < m->layers; i++) {
    m->l[i].rms_att = AllocF64(m->dim);
    m->l[i].q_norm  = AllocF64(m->head_dim);
    m->l[i].k_norm  = AllocF64(m->head_dim);
    m->l[i].rms_ffn = AllocF64(m->dim);

    n = m->dim * sizeof(F64);       MemCpy(m->l[i].rms_att, p, n); p += n;
    n = m->dim * m->dim;            MemCpy(tmp, p, n * sizeof(F64)); p += n * sizeof(F64); m->l[i].q_wq = QuantizeMat(tmp, n);
    n = m->kv_dim * m->dim;         MemCpy(tmp, p, n * sizeof(F64)); p += n * sizeof(F64); m->l[i].q_wk = QuantizeMat(tmp, n);
    n = m->kv_dim * m->dim;         MemCpy(tmp, p, n * sizeof(F64)); p += n * sizeof(F64); m->l[i].q_wv = QuantizeMat(tmp, n);
    n = m->dim * m->dim;            MemCpy(tmp, p, n * sizeof(F64)); p += n * sizeof(F64); m->l[i].q_wo = QuantizeMat(tmp, n);
    n = m->head_dim * sizeof(F64);  MemCpy(m->l[i].q_norm, p, n);  p += n;
    n = m->head_dim * sizeof(F64);  MemCpy(m->l[i].k_norm, p, n);  p += n;
    n = m->dim * sizeof(F64);       MemCpy(m->l[i].rms_ffn, p, n); p += n;
    n = m->mlp_hid * m->dim;        MemCpy(tmp, p, n * sizeof(F64)); p += n * sizeof(F64); m->l[i].q_gate = QuantizeMat(tmp, n);
    n = m->mlp_hid * m->dim;        MemCpy(tmp, p, n * sizeof(F64)); p += n * sizeof(F64); m->l[i].q_up   = QuantizeMat(tmp, n);
    n = m->dim * m->mlp_hid;        MemCpy(tmp, p, n * sizeof(F64)); p += n * sizeof(F64); m->l[i].q_down = QuantizeMat(tmp, n);
  }
  Free(tmp);
  Free(buf);
  return 0;
}

U0 ElijahStepKV(ElijahModel *m, ElijahAct *a, I32 tok, I64 pos) {
  I64 D = m->dim, HD = m->head_dim, QH = m->q_heads, KVH = m->kv_heads;
  I64 G = QH / KVH, MH = m->mlp_hid, V = m->vocab;
  I64 l, h, s, i, kvh;
  F64 scale = 1.0 / sqrt(HD(F64));

  MemCpy(a->x, m->tok_emb + tok(I64) * D, D * sizeof(F64));

  for (l = 0; l < m->layers; l++) {
    ElijahLayer *ly = &m->l[l];
    RmsNormFwd(a->xb, a->x, ly->rms_att, 1, D);
    LinearFwd1Q(a->q, a->xb, ly->q_wq, D, D);
    F64 *k_pos = a->l_k[l] + pos * m->kv_dim;
    F64 *v_pos = a->l_v[l] + pos * m->kv_dim;
    LinearFwd1Q(a->xb2, a->xb, ly->q_wk, D, m->kv_dim);
    LinearFwd1Q(v_pos, a->xb, ly->q_wv, D, m->kv_dim);

    RmsNormFwd(a->q, a->q, ly->q_norm, QH, HD);
    RmsNormFwd(k_pos, a->xb2, ly->k_norm, KVH, HD);
    RopeApplyPos(a->q, m->rope_cos, m->rope_sin, pos, QH, HD);
    RopeApplyPos(k_pos, m->rope_cos, m->rope_sin, pos, KVH, HD);

    F64 *probs = a->att;
    for (h = 0; h < QH; h++) {
      kvh = h / G;
      F64 *qh = a->q + h * HD;
      F64 maxv = -1000000000.0;
      for (s = 0; s <= pos; s++) {
        F64 *kh = a->l_k[l] + (s * KVH + kvh) * HD;
        F64 dot = 0.0;
        for (i = 0; i < HD; i += 4) {
          dot += qh[i] * kh[i] + qh[i + 1] * kh[i + 1] + qh[i + 2] * kh[i + 2] + qh[i + 3] * kh[i + 3];
        }
        dot *= scale;
        probs[s] = dot;
        if (dot > maxv) maxv = dot;
      }
      F64 sum = 0.0;
      for (s = 0; s <= pos; s++) {
        F64 e = exp(probs[s] - maxv);
        probs[s] = e;
        sum += e;
      }
      F64 invs = 1.0 / sum;
      F64 *oh = a->att_out + h * HD;
      ZeroF64(oh, HD);
      for (s = 0; s <= pos; s++) {
        F64 p = probs[s] * invs;
        F64 *vh = a->l_v[l] + (s * KVH + kvh) * HD;
        for (i = 0; i < HD; i += 4) {
          oh[i]     += p * vh[i];
          oh[i + 1] += p * vh[i + 1];
          oh[i + 2] += p * vh[i + 2];
          oh[i + 3] += p * vh[i + 3];
        }
      }
    }

    LinearFwd1Q(a->xb2, a->att_out, ly->q_wo, D, D);
    for (i = 0; i < D; i += 4) {
      a->x[i]     += a->xb2[i];
      a->x[i + 1] += a->xb2[i + 1];
      a->x[i + 2] += a->xb2[i + 2];
      a->x[i + 3] += a->xb2[i + 3];
    }

    RmsNormFwd(a->xb, a->x, ly->rms_ffn, 1, D);
    LinearFwd1Q(a->gate, a->xb, ly->q_gate, D, MH);
    LinearFwd1Q(a->up, a->xb, ly->q_up, D, MH);
    for (i = 0; i < MH; i++) {
      F64 g = a->gate[i];
      a->swiglu[i] = g * Sigmoid(g) * a->up[i];
    }
    LinearFwd1Q(a->mlp_out, a->swiglu, ly->q_down, MH, D);
    for (i = 0; i < D; i += 4) {
      a->x[i]     += a->mlp_out[i];
      a->x[i + 1] += a->mlp_out[i + 1];
      a->x[i + 2] += a->mlp_out[i + 2];
      a->x[i + 3] += a->mlp_out[i + 3];
    }
  }

  RmsNormFwd(a->xb, a->x, m->rms_final, 1, D);
  LinearFwd1Q(a->logits, a->xb, m->q_emb, D, V);
}

I32 ElijahSampleLogits(ElijahModel *m, ElijahAct *a, F64 temp, I64 top_k, F64 top_p, F64 rep_pen, I32 *hist, I64 hist_n, U64 *rng) {
  F64 *logits = a->logits;
  I64 V = m->vocab, i, j, k, keep, best_j;
  I32 best, tmp, tid;
  F64 best_v, maxv, sum, sub_sum, cum, w, v, r, cdf;

  MemSet(g_samp_seen, 0, V);
  if (rep_pen > 1.0 && hist && hist_n > 0) {
    for (i = 0; i < hist_n; i++) {
      tid = hist[i];
      if (tid >= 0 && tid < V) g_samp_seen[tid] = 1;
    }
  }

  for (i = 0; i < V; i++) {
    v = logits[i];
    if (g_samp_seen[i] && rep_pen > 1.0) {
      if (v > 0.0) v = v / rep_pen;
      else v = v * rep_pen;
    }
    g_samp_probs[i] = v;
    g_samp_idx[i] = i(I32);
  }

  if (temp <= 0.0) {
    best = 0;
    best_v = g_samp_probs[0];
    for (i = 1; i < V; i++) {
      if (g_samp_probs[i] > best_v) {
        best_v = g_samp_probs[i];
        best = i(I32);
      }
    }
    return best;
  }

  for (i = 0; i < V; i++) g_samp_probs[i] /= temp;

  k = top_k;
  if (k <= 0 || k > V) k = V;
  for (i = 0; i < k; i++) {
    best_j = i;
    for (j = i + 1; j < V; j++) {
      if (g_samp_probs[g_samp_idx[j]] > g_samp_probs[g_samp_idx[best_j]]) best_j = j;
    }
    tmp = g_samp_idx[i];
    g_samp_idx[i] = g_samp_idx[best_j];
    g_samp_idx[best_j] = tmp;
  }

  maxv = g_samp_probs[g_samp_idx[0]];
  sum = 0.0;
  for (i = 0; i < k; i++) {
    g_samp_probs[g_samp_idx[i]] = exp(g_samp_probs[g_samp_idx[i]] - maxv);
    sum += g_samp_probs[g_samp_idx[i]];
  }

  keep = k;
  sub_sum = sum;
  if (top_p > 0.0 && top_p < 1.0) {
    cum = 0.0;
    sub_sum = 0.0;
    keep = 0;
    for (i = 0; i < k; i++) {
      w = g_samp_probs[g_samp_idx[i]];
      cum += w / sum;
      sub_sum += w;
      keep++;
      if (cum >= top_p) break;
    }
    if (keep < 1) {
      keep = 1;
      sub_sum = g_samp_probs[g_samp_idx[0]];
    }
  }

  r = RandUniform(rng) * sub_sum;
  cdf = 0.0;
  for (i = 0; i < keep; i++) {
    cdf += g_samp_probs[g_samp_idx[i]];
    if (r <= cdf) return g_samp_idx[i];
  }
  return g_samp_idx[0];
}

#endif
