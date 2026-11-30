#ifndef ELIJAH_TRAINMOD_HC
#define ELIJAH_TRAINMOD_HC

#include "../src/ELIJAH.HC"
#include "../src/MATH.HC"
#include "../src/BPE.HC"
#include "TERRY.HC"

U0 TrainLinearFwd(F64 *y, F64 *x, F64 *w, I64 T, I64 in_d, I64 out_d) {
  I64 t, o, i, lim = in_d - (in_d & 3);
  for (t = 0; t < T; t++) {
    F64 *xt = x + t * in_d;
    F64 *yt = y + t * out_d;
    for (o = 0; o < out_d; o++) {
      F64 *wo = w + o * in_d;
      F64 a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
      for (i = 0; i < lim; i += 4) {
        a0 += xt[i]     * wo[i];
        a1 += xt[i + 1] * wo[i + 1];
        a2 += xt[i + 2] * wo[i + 2];
        a3 += xt[i + 3] * wo[i + 3];
      }
      F64 acc = (a0 + a1) + (a2 + a3);
      while (i < in_d) { acc += xt[i] * wo[i]; i++; }
      yt[o] = acc;
    }
  }
}

U0 TrainLinearBwd(F64 *dx, F64 *dw, F64 *dy, F64 *x, F64 *w, I64 T, I64 in_d, I64 out_d) {
  I64 t, o, i, lim = in_d - (in_d & 3);
  for (t = 0; t < T; t++) {
    F64 *xt = x + t * in_d;
    F64 *dyt = dy + t * out_d;
    F64 *dxt = dx + t * in_d;
    for (o = 0; o < out_d; o++) {
      F64 g = dyt[o];
      F64 *wo = w + o * in_d;
      F64 *dwo = dw + o * in_d;
      for (i = 0; i < lim; i += 4) {
        dxt[i]     += g * wo[i];
        dxt[i + 1] += g * wo[i + 1];
        dxt[i + 2] += g * wo[i + 2];
        dxt[i + 3] += g * wo[i + 3];
        dwo[i]     += g * xt[i];
        dwo[i + 1] += g * xt[i + 1];
        dwo[i + 2] += g * xt[i + 2];
        dwo[i + 3] += g * xt[i + 3];
      }
      while (i < in_d) {
        dxt[i] += g * wo[i];
        dwo[i] += g * xt[i];
        i++;
      }
    }
  }
}

class ElijahTrainAct {
  I64 seq;
  F64 *x;
  F64 *xb;
  F64 *xb2;
  F64 *q;
  F64 *k;
  F64 *v;
  F64 *att;
  F64 *att_out;
  F64 *gate;
  F64 *up;
  F64 *swiglu;
  F64 *mlp_out;
  F64 *logits;
  F64 *dx;
  F64 *dxb;
  F64 *dq;
  F64 *dk;
  F64 *dv;
  F64 *dgate;
  F64 *dup;
  F64 *dswiglu;
  F64 *dlogits;
  F64 *dp;
  F64 *l_x[ELIJAH_LAYERS];
  F64 *l_xb_att[ELIJAH_LAYERS];
  F64 *l_q_pre[ELIJAH_LAYERS];
  F64 *l_k_pre[ELIJAH_LAYERS];
  F64 *l_q[ELIJAH_LAYERS];
  F64 *l_k[ELIJAH_LAYERS];
  F64 *l_v[ELIJAH_LAYERS];
  F64 *l_att_out[ELIJAH_LAYERS];
  F64 *l_x_mid[ELIJAH_LAYERS];
  F64 *l_xb_ffn[ELIJAH_LAYERS];
  F64 *l_gate[ELIJAH_LAYERS];
  F64 *l_up[ELIJAH_LAYERS];
  F64 *l_swiglu[ELIJAH_LAYERS];
  F64 *final_in;
};

U0 ElijahAllocTrainModel(ElijahTrainModel *m, I64 seq_len) {
  I64 i;
  m->vocab = ELIJAH_VOCAB;
  m->layers = ELIJAH_LAYERS;
  m->dim = ELIJAH_DIM;
  m->q_heads = ELIJAH_Q_HEADS;
  m->kv_heads = ELIJAH_KV_HEADS;
  m->head_dim = ELIJAH_HEAD_DIM;
  m->kv_dim = ELIJAH_KV_DIM;
  m->mlp_hid = ELIJAH_MLP_HID;
  m->seq = seq_len;

  m->tok_emb = AllocF64(m->vocab * m->dim);
  m->rms_final = AllocF64(m->dim);
  m->rope_cos = AllocF64(m->seq * (m->head_dim / 2));
  m->rope_sin = AllocF64(m->seq * (m->head_dim / 2));

  for (i = 0; i < m->layers; i++) {
    m->l[i].rms_att = AllocF64(m->dim);
    m->l[i].wq = AllocF64(m->dim * m->dim);
    m->l[i].wk = AllocF64(m->kv_dim * m->dim);
    m->l[i].wv = AllocF64(m->kv_dim * m->dim);
    m->l[i].wo = AllocF64(m->dim * m->dim);
    m->l[i].q_norm = AllocF64(m->head_dim);
    m->l[i].k_norm = AllocF64(m->head_dim);
    m->l[i].rms_ffn = AllocF64(m->dim);
    m->l[i].w_gate = AllocF64(m->mlp_hid * m->dim);
    m->l[i].w_up = AllocF64(m->mlp_hid * m->dim);
    m->l[i].w_down = AllocF64(m->dim * m->mlp_hid);
  }
  RopeInit(m->rope_cos, m->rope_sin, m->seq, m->head_dim, ELIJAH_ROPE_THETA, ELIJAH_ORIG_SEQ);
}

U0 ElijahFreeTrainModel(ElijahTrainModel *m) {
  I64 i;
  if (!m) return;
  Free(m->tok_emb);
  Free(m->rms_final);
  Free(m->rope_cos);
  Free(m->rope_sin);
  for (i = 0; i < m->layers; i++) {
    Free(m->l[i].rms_att);
    Free(m->l[i].wq);
    Free(m->l[i].wk);
    Free(m->l[i].wv);
    Free(m->l[i].wo);
    Free(m->l[i].q_norm);
    Free(m->l[i].k_norm);
    Free(m->l[i].rms_ffn);
    Free(m->l[i].w_gate);
    Free(m->l[i].w_up);
    Free(m->l[i].w_down);
  }
}

ElijahTrainAct *ElijahAllocTrainAct(ElijahTrainModel *m, I64 max_t) {
  ElijahTrainAct *a = CAlloc(sizeof(ElijahTrainAct));
  I64 T = max_t, i;
  a->seq = T;
  a->x = AllocF64(T * m->dim);
  a->xb = AllocF64(T * m->dim);
  a->xb2 = AllocF64(T * m->dim);
  a->q = AllocF64(T * m->dim);
  a->k = AllocF64(T * m->kv_dim);
  a->v = AllocF64(T * m->kv_dim);
  a->att = AllocF64(T);
  a->att_out = AllocF64(T * m->dim);
  a->gate = AllocF64(T * m->mlp_hid);
  a->up = AllocF64(T * m->mlp_hid);
  a->swiglu = AllocF64(T * m->mlp_hid);
  a->mlp_out = AllocF64(T * m->dim);
  a->logits = AllocF64(T * m->vocab);

  a->dx = AllocF64(T * m->dim);
  a->dxb = AllocF64(T * m->dim);
  a->dq = AllocF64(T * m->dim);
  a->dk = AllocF64(T * m->kv_dim);
  a->dv = AllocF64(T * m->kv_dim);
  a->dgate = AllocF64(T * m->mlp_hid);
  a->dup = AllocF64(T * m->mlp_hid);
  a->dswiglu = AllocF64(T * m->mlp_hid);
  a->dlogits = AllocF64(T * m->vocab);
  a->dp = AllocF64(T);
  a->final_in = AllocF64(T * m->dim);
  for (i = 0; i < m->layers; i++) {
    a->l_x[i] = AllocF64(T * m->dim);
    a->l_xb_att[i] = AllocF64(T * m->dim);
    a->l_q_pre[i] = AllocF64(T * m->dim);
    a->l_k_pre[i] = AllocF64(T * m->kv_dim);
    a->l_q[i] = AllocF64(T * m->dim);
    a->l_k[i] = AllocF64(T * m->kv_dim);
    a->l_v[i] = AllocF64(T * m->kv_dim);
    a->l_att_out[i] = AllocF64(T * m->dim);
    a->l_x_mid[i] = AllocF64(T * m->dim);
    a->l_xb_ffn[i] = AllocF64(T * m->dim);
    a->l_gate[i] = AllocF64(T * m->mlp_hid);
    a->l_up[i] = AllocF64(T * m->mlp_hid);
    a->l_swiglu[i] = AllocF64(T * m->mlp_hid);
  }
  return a;
}

U0 ElijahFreeTrainAct(ElijahTrainAct *a, I64 layers) {
  I64 i;
  if (!a) return;
  Free(a->x); Free(a->xb); Free(a->xb2);
  Free(a->q); Free(a->k); Free(a->v);
  Free(a->att); Free(a->att_out);
  Free(a->gate); Free(a->up); Free(a->swiglu);
  Free(a->mlp_out); Free(a->logits);
  Free(a->dx); Free(a->dxb);
  Free(a->dq); Free(a->dk); Free(a->dv);
  Free(a->dgate); Free(a->dup);
  Free(a->dswiglu); Free(a->dlogits); Free(a->dp);
  Free(a->final_in);
  for (i = 0; i < layers; i++) {
    Free(a->l_x[i]); Free(a->l_xb_att[i]);
    Free(a->l_q_pre[i]); Free(a->l_k_pre[i]);
    Free(a->l_q[i]); Free(a->l_k[i]); Free(a->l_v[i]);
    Free(a->l_att_out[i]);
    Free(a->l_x_mid[i]); Free(a->l_xb_ffn[i]);
    Free(a->l_gate[i]); Free(a->l_up[i]); Free(a->l_swiglu[i]);
  }
  Free(a);
}

U0 ElijahZeroTrainModel(ElijahTrainModel *m) {
  I64 i;
  ZeroF64(m->tok_emb, m->vocab * m->dim);
  ZeroF64(m->rms_final, m->dim);
  for (i = 0; i < m->layers; i++) {
    ZeroF64(m->l[i].rms_att, m->dim);
    ZeroF64(m->l[i].wq, m->dim * m->dim);
    ZeroF64(m->l[i].wk, m->kv_dim * m->dim);
    ZeroF64(m->l[i].wv, m->kv_dim * m->dim);
    ZeroF64(m->l[i].wo, m->dim * m->dim);
    ZeroF64(m->l[i].q_norm, m->head_dim);
    ZeroF64(m->l[i].k_norm, m->head_dim);
    ZeroF64(m->l[i].rms_ffn, m->dim);
    ZeroF64(m->l[i].w_gate, m->mlp_hid * m->dim);
    ZeroF64(m->l[i].w_up, m->mlp_hid * m->dim);
    ZeroF64(m->l[i].w_down, m->dim * m->mlp_hid);
  }
}

U0 AccumArr(F64 *dst, F64 *src, I64 n, F64 s) {
  I64 i, lim = n - (n & 3);
  for (i = 0; i < lim; i += 4) {
    dst[i]     += src[i]     * s;
    dst[i + 1] += src[i + 1] * s;
    dst[i + 2] += src[i + 2] * s;
    dst[i + 3] += src[i + 3] * s;
  }
  while (i < n) {
    dst[i] += src[i] * s;
    i++;
  }
}

U0 ZeroAndAccumHead(ElijahTrainModel *dst, ElijahTrainModel **srcs, I64 nsrcs, F64 scale) {
  I64 w;
  ZeroF64(dst->tok_emb, dst->vocab * dst->dim);
  ZeroF64(dst->rms_final, dst->dim);
  for (w = 0; w < nsrcs; w++) {
    AccumArr(dst->tok_emb, srcs[w]->tok_emb, dst->vocab * dst->dim, scale);
    AccumArr(dst->rms_final, srcs[w]->rms_final, dst->dim, scale);
  }
}

U0 ZeroAndAccumLayer(ElijahTrainModel *dst, ElijahTrainModel **srcs, I64 nsrcs, I64 i, F64 scale) {
  I64 w;
  ElijahTrainLayer *dly = &dst->l[i];
  ZeroF64(dly->rms_att, dst->dim);
  ZeroF64(dly->wq, dst->dim * dst->dim);
  ZeroF64(dly->wk, dst->kv_dim * dst->dim);
  ZeroF64(dly->wv, dst->kv_dim * dst->dim);
  ZeroF64(dly->wo, dst->dim * dst->dim);
  ZeroF64(dly->q_norm, dst->head_dim);
  ZeroF64(dly->k_norm, dst->head_dim);
  ZeroF64(dly->rms_ffn, dst->dim);
  ZeroF64(dly->w_gate, dst->mlp_hid * dst->dim);
  ZeroF64(dly->w_up, dst->mlp_hid * dst->dim);
  ZeroF64(dly->w_down, dst->dim * dst->mlp_hid);
  for (w = 0; w < nsrcs; w++) {
    ElijahTrainLayer *sly = &srcs[w]->l[i];
    AccumArr(dly->rms_att, sly->rms_att, dst->dim, scale);
    AccumArr(dly->wq, sly->wq, dst->dim * dst->dim, scale);
    AccumArr(dly->wk, sly->wk, dst->kv_dim * dst->dim, scale);
    AccumArr(dly->wv, sly->wv, dst->kv_dim * dst->dim, scale);
    AccumArr(dly->wo, sly->wo, dst->dim * dst->dim, scale);
    AccumArr(dly->q_norm, sly->q_norm, dst->head_dim, scale);
    AccumArr(dly->k_norm, sly->k_norm, dst->head_dim, scale);
    AccumArr(dly->rms_ffn, sly->rms_ffn, dst->dim, scale);
    AccumArr(dly->w_gate, sly->w_gate, dst->mlp_hid * dst->dim, scale);
    AccumArr(dly->w_up, sly->w_up, dst->mlp_hid * dst->dim, scale);
    AccumArr(dly->w_down, sly->w_down, dst->dim * dst->mlp_hid, scale);
  }
}

U0 InitMat(F64 *w, I64 n, F64 std, U64 *rng) {
  I64 i;
  for (i = 0; i < n; i++) w[i] = RandNormal(rng) * std;
}

U0 ElijahInitTrainWeights(ElijahTrainModel *m, U64 seed) {
  U64 rng = seed;
  I64 i, j;
  F64 s_d = 1.0 / sqrt(m->dim(F64));
  F64 s_res = s_d / sqrt(2.0 * m->layers(F64));
  F64 s_m = 1.0 / sqrt(m->mlp_hid(F64)) / sqrt(2.0 * m->layers(F64));
  InitMat(m->tok_emb, m->vocab * m->dim, 0.02, &rng);
  for (i = 0; i < m->dim; i++) m->rms_final[i] = 1.0;
  for (i = 0; i < m->layers; i++) {
    for (j = 0; j < m->dim; j++) {
      m->l[i].rms_att[j] = 1.0;
      m->l[i].rms_ffn[j] = 1.0;
    }
    for (j = 0; j < m->head_dim; j++) {
      m->l[i].q_norm[j] = 1.0;
      m->l[i].k_norm[j] = 1.0;
    }
    InitMat(m->l[i].wq, m->dim * m->dim, s_d, &rng);
    InitMat(m->l[i].wk, m->kv_dim * m->dim, s_d, &rng);
    InitMat(m->l[i].wv, m->kv_dim * m->dim, s_d, &rng);
    InitMat(m->l[i].wo, m->dim * m->dim, s_res, &rng);
    InitMat(m->l[i].w_gate, m->mlp_hid * m->dim, s_d, &rng);
    InitMat(m->l[i].w_up, m->mlp_hid * m->dim, s_d, &rng);
    InitMat(m->l[i].w_down, m->dim * m->mlp_hid, s_m, &rng);
  }
}

F64 ElijahTrainFwdBwd(ElijahTrainModel *m, ElijahTrainModel *grad, ElijahTrainAct *a, I32 *toks, I32 *tgts, I64 T, I64 train_mode, I64 zero_grad) {
  I64 D = m->dim, HD = m->head_dim, QH = m->q_heads, KVH = m->kv_heads;
  I64 G = QH / KVH, MH = m->mlp_hid, V = m->vocab;
  I64 l, t, h, s, i, kvh;
  F64 scale = 1.0 / sqrt(HD(F64));

  for (t = 0; t < T; t++) {
    MemCpy(a->x + t * D, m->tok_emb + toks[t](I64) * D, D * sizeof(F64));
  }

  for (l = 0; l < m->layers; l++) {
    ElijahTrainLayer *ly = &m->l[l];
    MemCpy(a->l_x[l], a->x, T * D * sizeof(F64));
    RmsNormFwd(a->l_xb_att[l], a->x, ly->rms_att, T, D);
    TrainLinearFwd(a->l_q_pre[l], a->l_xb_att[l], ly->wq, T, D, D);
    TrainLinearFwd(a->l_k_pre[l], a->l_xb_att[l], ly->wk, T, D, m->kv_dim);
    TrainLinearFwd(a->l_v[l], a->l_xb_att[l], ly->wv, T, D, m->kv_dim);

    RmsNormFwd(a->l_q[l], a->l_q_pre[l], ly->q_norm, T * QH, HD);
    RmsNormFwd(a->l_k[l], a->l_k_pre[l], ly->k_norm, T * KVH, HD);
    RopeApplySeq(a->l_q[l], m->rope_cos, m->rope_sin, T, QH, HD, 1);
    RopeApplySeq(a->l_k[l], m->rope_cos, m->rope_sin, T, KVH, HD, 1);

    F64 *probs = a->att;
    for (h = 0; h < QH; h++) {
      kvh = h / G;
      for (t = 0; t < T; t++) {
        F64 *qh = a->l_q[l] + (t * QH + h) * HD;
        F64 maxv = -1000000000.0;
        for (s = 0; s <= t; s++) {
          F64 *kh = a->l_k[l] + (s * KVH + kvh) * HD;
          F64 d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0;
          for (i = 0; i + 3 < HD; i += 4) {
            d0 += qh[i] * kh[i];
            d1 += qh[i + 1] * kh[i + 1];
            d2 += qh[i + 2] * kh[i + 2];
            d3 += qh[i + 3] * kh[i + 3];
          }
          F64 dot = (d0 + d1) + (d2 + d3);
          while (i < HD) { dot += qh[i] * kh[i]; i++; }
          dot *= scale;
          probs[s] = dot;
          if (dot > maxv) maxv = dot;
        }
        F64 sum = 0.0;
        for (s = 0; s <= t; s++) {
          F64 e = exp(probs[s] - maxv);
          probs[s] = e;
          sum += e;
        }
        F64 invs = 1.0 / sum;
        for (s = 0; s <= t; s++) probs[s] *= invs;

        F64 *oh = a->l_att_out[l] + (t * QH + h) * HD;
        ZeroF64(oh, HD);
        for (s = 0; s <= t; s++) {
          F64 p = probs[s];
          F64 *vh = a->l_v[l] + (s * KVH + kvh) * HD;
          for (i = 0; i + 3 < HD; i += 4) {
            oh[i]     += p * vh[i];
            oh[i + 1] += p * vh[i + 1];
            oh[i + 2] += p * vh[i + 2];
            oh[i + 3] += p * vh[i + 3];
          }
          while (i < HD) { oh[i] += p * vh[i]; i++; }
        }
      }
    }

    TrainLinearFwd(a->xb2, a->l_att_out[l], ly->wo, T, D, D);
    for (i = 0; i < T * D; i++) a->x[i] += a->xb2[i];

    MemCpy(a->l_x_mid[l], a->x, T * D * sizeof(F64));
    RmsNormFwd(a->l_xb_ffn[l], a->x, ly->rms_ffn, T, D);
    TrainLinearFwd(a->l_gate[l], a->l_xb_ffn[l], ly->w_gate, T, D, MH);
    TrainLinearFwd(a->l_up[l], a->l_xb_ffn[l], ly->w_up, T, D, MH);
    for (i = 0; i < T * MH; i++) {
      F64 g = a->l_gate[l][i];
      a->l_swiglu[l][i] = g * Sigmoid(g) * a->l_up[l][i];
    }
    TrainLinearFwd(a->mlp_out, a->l_swiglu[l], ly->w_down, T, MH, D);
    for (i = 0; i < T * D; i++) a->x[i] += a->mlp_out[i];
  }

  MemCpy(a->final_in, a->x, T * D * sizeof(F64));
  RmsNormFwd(a->xb, a->final_in, m->rms_final, T, D);
  TrainLinearFwd(a->logits, a->xb, m->tok_emb, T, D, V);

  F64 loss = 0.0;
  F64 invT = 1.0 / T(F64);
  for (t = 0; t < T; t++) {
    F64 *lt = a->logits + t * V;
    F64 *dlt = a->dlogits + t * V;
    F64 maxv = -1000000000.0;
    for (i = 0; i < V; i++) if (lt[i] > maxv) maxv = lt[i];
    F64 sum = 0.0;
    for (i = 0; i < V; i++) {
      F64 e = exp(lt[i] - maxv);
      dlt[i] = e;
      sum += e;
    }
    F64 invs = 1.0 / sum;
    I32 tgt = tgts[t];
    F64 ptgt = dlt[tgt] * invs;
    if (ptgt < 0.000000000001) ptgt = 0.000000000001;
    loss -= log(ptgt);
    if (train_mode) {
      for (i = 0; i < V; i++) dlt[i] = dlt[i] * invs * invT;
      dlt[tgt] -= invT;
    }
  }
  loss *= invT;
  if (!train_mode) return loss;

  if (zero_grad) ElijahZeroTrainModel(grad);
  ZeroF64(a->dx, T * D);
  ZeroF64(a->dxb, T * D);
  TrainLinearBwd(a->dxb, grad->tok_emb, a->dlogits, a->xb, m->tok_emb, T, D, V);
  RmsNormBwd(a->dx, grad->rms_final, a->dxb, a->final_in, m->rms_final, T, D);

  for (l = m->layers - 1; l >= 0; l--) {
    ElijahTrainLayer *ly = &m->l[l];
    ElijahTrainLayer *gly = &grad->l[l];

    ZeroF64(a->dswiglu, T * MH);
    TrainLinearBwd(a->dswiglu, gly->w_down, a->dx, a->l_swiglu[l], ly->w_down, T, MH, D);
    for (i = 0; i < T * MH; i++) {
      F64 g = a->l_gate[l][i];
      F64 sig = Sigmoid(g);
      F64 silu = g * sig;
      F64 dsilu = sig + g * sig * (1.0 - sig);
      F64 ds = a->dswiglu[i];
      a->dup[i] = ds * silu;
      a->dgate[i] = ds * a->l_up[l][i] * dsilu;
    }
    ZeroF64(a->dxb, T * D);
    TrainLinearBwd(a->dxb, gly->w_gate, a->dgate, a->l_xb_ffn[l], ly->w_gate, T, D, MH);
    TrainLinearBwd(a->dxb, gly->w_up, a->dup, a->l_xb_ffn[l], ly->w_up, T, D, MH);
    RmsNormBwd(a->dx, gly->rms_ffn, a->dxb, a->l_x_mid[l], ly->rms_ffn, T, D);

    ZeroF64(a->dxb, T * D);
    TrainLinearBwd(a->dxb, gly->wo, a->dx, a->l_att_out[l], ly->wo, T, D, D);
    ZeroF64(a->dq, T * D);
    ZeroF64(a->dk, T * m->kv_dim);
    ZeroF64(a->dv, T * m->kv_dim);

    F64 *probs = a->att;
    for (h = 0; h < QH; h++) {
      kvh = h / G;
      for (t = 0; t < T; t++) {
        F64 *doh = a->dxb + (t * QH + h) * HD;
        F64 *qh = a->l_q[l] + (t * QH + h) * HD;
        F64 *dqh = a->dq + (t * QH + h) * HD;

        F64 maxv = -1000000000.0;
        for (s = 0; s <= t; s++) {
          F64 *kh = a->l_k[l] + (s * KVH + kvh) * HD;
          F64 d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0;
          for (i = 0; i + 3 < HD; i += 4) {
            d0 += qh[i] * kh[i];
            d1 += qh[i + 1] * kh[i + 1];
            d2 += qh[i + 2] * kh[i + 2];
            d3 += qh[i + 3] * kh[i + 3];
          }
          F64 dot = (d0 + d1) + (d2 + d3);
          while (i < HD) { dot += qh[i] * kh[i]; i++; }
          dot *= scale;
          probs[s] = dot;
          if (dot > maxv) maxv = dot;
        }
        F64 sum = 0.0;
        for (s = 0; s <= t; s++) {
          F64 e = exp(probs[s] - maxv);
          probs[s] = e;
          sum += e;
        }
        F64 invs = 1.0 / sum;
        for (s = 0; s <= t; s++) probs[s] *= invs;

        F64 *dp = a->dp;
        F64 dot_p = 0.0;
        for (s = 0; s <= t; s++) {
          F64 p = probs[s];
          F64 *vh = a->l_v[l] + (s * KVH + kvh) * HD;
          F64 *dvh = a->dv + (s * KVH + kvh) * HD;
          F64 d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0;
          for (i = 0; i + 3 < HD; i += 4) {
            d0 += doh[i] * vh[i];
            d1 += doh[i + 1] * vh[i + 1];
            d2 += doh[i + 2] * vh[i + 2];
            d3 += doh[i + 3] * vh[i + 3];
            dvh[i]     += p * doh[i];
            dvh[i + 1] += p * doh[i + 1];
            dvh[i + 2] += p * doh[i + 2];
            dvh[i + 3] += p * doh[i + 3];
          }
          F64 d = (d0 + d1) + (d2 + d3);
          while (i < HD) { d += doh[i] * vh[i]; dvh[i] += p * doh[i]; i++; }
          dp[s] = d;
          dot_p += p * d;
        }
        for (s = 0; s <= t; s++) {
          F64 dscore = probs[s] * (dp[s] - dot_p) * scale;
          F64 *kh = a->l_k[l] + (s * KVH + kvh) * HD;
          F64 *dkh = a->dk + (s * KVH + kvh) * HD;
          for (i = 0; i + 3 < HD; i += 4) {
            dqh[i]     += dscore * kh[i];
            dqh[i + 1] += dscore * kh[i + 1];
            dqh[i + 2] += dscore * kh[i + 2];
            dqh[i + 3] += dscore * kh[i + 3];
            dkh[i]     += dscore * qh[i];
            dkh[i + 1] += dscore * qh[i + 1];
            dkh[i + 2] += dscore * qh[i + 2];
            dkh[i + 3] += dscore * qh[i + 3];
          }
          while (i < HD) {
            dqh[i] += dscore * kh[i];
            dkh[i] += dscore * qh[i];
            i++;
          }
        }
      }
    }

    RopeApplySeq(a->dq, m->rope_cos, m->rope_sin, T, QH, HD, -1);
    RopeApplySeq(a->dk, m->rope_cos, m->rope_sin, T, KVH, HD, -1);

    ZeroF64(a->xb, T * D);
    ZeroF64(a->xb2, T * m->kv_dim);
    RmsNormBwd(a->xb, gly->q_norm, a->dq, a->l_q_pre[l], ly->q_norm, T * QH, HD);
    RmsNormBwd(a->xb2, gly->k_norm, a->dk, a->l_k_pre[l], ly->k_norm, T * KVH, HD);

    ZeroF64(a->dxb, T * D);
    TrainLinearBwd(a->dxb, gly->wq, a->xb, a->l_xb_att[l], ly->wq, T, D, D);
    TrainLinearBwd(a->dxb, gly->wk, a->xb2, a->l_xb_att[l], ly->wk, T, D, m->kv_dim);
    TrainLinearBwd(a->dxb, gly->wv, a->dv, a->l_xb_att[l], ly->wv, T, D, m->kv_dim);
    RmsNormBwd(a->dx, gly->rms_att, a->dxb, a->l_x[l], ly->rms_att, T, D);
  }

  for (t = 0; t < T; t++) {
    F64 *demb = grad->tok_emb + toks[t](I64) * D;
    F64 *dxt = a->dx + t * D;
    for (i = 0; i < D; i++) demb[i] += dxt[i];
  }
  return loss;
}

I64 ElijahSaveTrainModel(ElijahTrainModel *m, U8 *path) {
  I32 fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 420);
  if (fd < 0) return -1;
  I64 magic = 0x484A494C45;
  write(fd, &magic, sizeof(I64));
  write(fd, &m->vocab, sizeof(I64));
  write(fd, &m->layers, sizeof(I64));
  write(fd, &m->dim, sizeof(I64));
  write(fd, &m->q_heads, sizeof(I64));
  write(fd, &m->kv_heads, sizeof(I64));
  write(fd, &m->mlp_hid, sizeof(I64));
  write(fd, m->tok_emb, m->vocab * m->dim * sizeof(F64));
  write(fd, m->rms_final, m->dim * sizeof(F64));
  I64 i;
  for (i = 0; i < m->layers; i++) {
    write(fd, m->l[i].rms_att, m->dim * sizeof(F64));
    write(fd, m->l[i].wq, m->dim * m->dim * sizeof(F64));
    write(fd, m->l[i].wk, m->kv_dim * m->dim * sizeof(F64));
    write(fd, m->l[i].wv, m->kv_dim * m->dim * sizeof(F64));
    write(fd, m->l[i].wo, m->dim * m->dim * sizeof(F64));
    write(fd, m->l[i].q_norm, m->head_dim * sizeof(F64));
    write(fd, m->l[i].k_norm, m->head_dim * sizeof(F64));
    write(fd, m->l[i].rms_ffn, m->dim * sizeof(F64));
    write(fd, m->l[i].w_gate, m->mlp_hid * m->dim * sizeof(F64));
    write(fd, m->l[i].w_up, m->mlp_hid * m->dim * sizeof(F64));
    write(fd, m->l[i].w_down, m->dim * m->mlp_hid * sizeof(F64));
  }
  close(fd);
  return 0;
}

I64 ElijahLoadTrainModel(ElijahTrainModel *m, U8 *path, I64 seq_len) {
  I32 fd = open(path, O_RDONLY, 0);
  if (fd < 0) return -1;
  I64 sz = lseek(fd, 0, 2);
  lseek(fd, 0, 0);
  I64 magic = 0, v = 0, ly = 0, d = 0, qh = 0, kvh = 0, mh = 0;
  read(fd, &magic, sizeof(I64));
  read(fd, &v, sizeof(I64));
  read(fd, &ly, sizeof(I64));
  read(fd, &d, sizeof(I64));
  read(fd, &qh, sizeof(I64));
  read(fd, &kvh, sizeof(I64));
  read(fd, &mh, sizeof(I64));
  if (magic != 0x484A494C45) { close(fd); return -1; }
  ElijahAllocTrainModel(m, seq_len);
  read(fd, m->tok_emb, m->vocab * m->dim * sizeof(F64));

  I64 per_layer = m->dim + m->dim * m->dim + m->kv_dim * m->dim + m->kv_dim * m->dim + m->dim * m->dim +
                  m->head_dim + m->head_dim + m->dim + m->mlp_hid * m->dim + m->mlp_hid * m->dim + m->dim * m->mlp_hid;
  I64 expected_base = 7 * sizeof(I64) + (v * d + d + ly * per_layer) * sizeof(F64);
  if (sz >= expected_base + (m->dim * 64 + 1) * sizeof(F64)) {
    lseek(fd, (m->dim * 64 + 1) * sizeof(F64), 1);
  }

  read(fd, m->rms_final, m->dim * sizeof(F64));
  I64 i;
  for (i = 0; i < m->layers; i++) {
    read(fd, m->l[i].rms_att, m->dim * sizeof(F64));
    read(fd, m->l[i].wq, m->dim * m->dim * sizeof(F64));
    read(fd, m->l[i].wk, m->kv_dim * m->dim * sizeof(F64));
    read(fd, m->l[i].wv, m->kv_dim * m->dim * sizeof(F64));
    read(fd, m->l[i].wo, m->dim * m->dim * sizeof(F64));
    read(fd, m->l[i].q_norm, m->head_dim * sizeof(F64));
    read(fd, m->l[i].k_norm, m->head_dim * sizeof(F64));
    read(fd, m->l[i].rms_ffn, m->dim * sizeof(F64));
    read(fd, m->l[i].w_gate, m->mlp_hid * m->dim * sizeof(F64));
    read(fd, m->l[i].w_up, m->mlp_hid * m->dim * sizeof(F64));
    read(fd, m->l[i].w_down, m->dim * m->mlp_hid * sizeof(F64));
  }
  close(fd);
  return 0;
}

#endif
