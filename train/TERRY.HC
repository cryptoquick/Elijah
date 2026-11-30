#ifndef ELIJAH_TERRY_HC
#define ELIJAH_TERRY_HC

#include "../src/ELIJAH.HC"
#include "../src/MATH.HC"

#ifndef ELIJAH_TRAIN_MODEL_DECLARED
#define ELIJAH_TRAIN_MODEL_DECLARED
class ElijahTrainLayer {
  F64 *rms_att;
  F64 *wq;
  F64 *wk;
  F64 *wv;
  F64 *wo;
  F64 *q_norm;
  F64 *k_norm;
  F64 *rms_ffn;
  F64 *w_gate;
  F64 *w_up;
  F64 *w_down;
};

class ElijahTrainModel {
  I64 vocab;
  I64 layers;
  I64 dim;
  I64 q_heads;
  I64 kv_heads;
  I64 head_dim;
  I64 kv_dim;
  I64 mlp_hid;
  I64 seq;
  F64 *tok_emb;
  F64 *rms_final;
  F64 *rope_cos;
  F64 *rope_sin;
  ElijahTrainLayer l[ELIJAH_LAYERS];
};
#endif

class TerryOpt {
  F64 lr;
  F64 beta;
  F64 table_beta;
  F64 wd;
  F64 target_rms;
  I64 ns_steps;
  I64 warmup_steps;
  I64 step_count;
  ElijahTrainModel *m;
  F64 *ns_scratch;
};

U0 MatMulSelfT(F64 *a, F64 *x, I64 r, I64 c) {
  I64 i, j, k;
  for (i = 0; i < r; i++) {
    F64 *xi = x + i * c;
    for (j = i; j < r; j++) {
      F64 *xj = x + j * c;
      F64 acc = 0.0;
      for (k = 0; k < c; k++) acc += xi[k] * xj[k];
      a[i * r + j] = acc;
      a[j * r + i] = acc;
    }
  }
}

U0 MatMulSq(F64 *out, F64 *a, F64 *b, I64 n) {
  I64 i, j, k;
  ZeroF64(out, n * n);
  for (i = 0; i < n; i++) {
    F64 *oi = out + i * n;
    F64 *ai = a + i * n;
    for (k = 0; k < n; k++) {
      F64 aik = ai[k];
      F64 *bk = b + k * n;
      for (j = 0; j < n; j++) oi[j] += aik * bk[j];
    }
  }
}

U0 MatMulLeftSq(F64 *out, F64 *b, F64 *x, I64 r, I64 c) {
  I64 i, j, k;
  ZeroF64(out, r * c);
  for (i = 0; i < r; i++) {
    F64 *oi = out + i * c;
    F64 *bi = b + i * r;
    for (k = 0; k < r; k++) {
      F64 bik = bi[k];
      F64 *xk = x + k * c;
      for (j = 0; j < c; j++) oi[j] += bik * xk[j];
    }
  }
}

U0 NewtonSchulz(F64 *g, F64 *out, I64 rows, I64 cols, I64 steps, F64 *scr) {
  F64 a = 3.4445, b = -4.7750, c = 2.0315;
  I64 n = rows * cols, trans = 0, r = rows, k_dim = cols;
  if (rows > cols) {
    trans = 1;
    r = cols;
    k_dim = rows;
  }
  F64 *x = scr;
  F64 *a_mat = scr + n;
  F64 *aa_mat = a_mat + r * r;
  F64 *b_mat = aa_mat + r * r;
  F64 *bx = b_mat + r * r;
  I64 i, j, s;
  F64 norm2 = 0.0;
  for (i = 0; i < n; i++) norm2 += g[i] * g[i];
  F64 nm = sqrt(norm2) + 0.0000001;
  F64 inv = 1.0 / nm;
  if (!trans) {
    for (i = 0; i < n; i++) x[i] = g[i] * inv;
  } else {
    for (i = 0; i < rows; i++) {
      for (j = 0; j < cols; j++) x[j * rows + i] = g[i * cols + j] * inv;
    }
  }
  for (s = 0; s < steps; s++) {
    MatMulSelfT(a_mat, x, r, k_dim);
    MatMulSq(aa_mat, a_mat, a_mat, r);
    for (i = 0; i < r * r; i++) b_mat[i] = b * a_mat[i] + c * aa_mat[i];
    MatMulLeftSq(bx, b_mat, x, r, k_dim);
    for (i = 0; i < n; i++) x[i] = a * x[i] + bx[i];
  }
  if (!trans) {
    for (i = 0; i < n; i++) out[i] = x[i];
  } else {
    for (i = 0; i < rows; i++) {
      for (j = 0; j < cols; j++) out[i * cols + j] = x[j * rows + i];
    }
  }
}

U0 MatchRms(F64 *z, I64 n, F64 target) {
  I64 i;
  F64 ss = 0.0;
  for (i = 0; i < n; i++) ss += z[i] * z[i];
  F64 rms = sqrt(ss / n(F64));
  F64 s = target / (rms + 0.000000000001);
  for (i = 0; i < n; i++) z[i] *= s;
}

U0 TerryUpdateMatrixScr(TerryOpt *opt, F64 *p, F64 *g, F64 *m, I64 rows, I64 cols, F64 lr, F64 eff_rms, I64 eff_ns, F64 t, F64 *scr) {
  I64 n = rows * cols, i;
  F64 bb = opt->beta;
  F64 *d = scr + n * 2 + 384 * 384 * 3;
  F64 *upd = d + n;
  for (i = 0; i < n; i++) {
    m[i] = bb * m[i] + (1.0 - bb) * g[i];
    if (t >= 1.0) d[i] = bb * m[i] + g[i];
    else d[i] = (bb * t) * m[i] + g[i];
  }
  NewtonSchulz(d, upd, rows, cols, eff_ns, scr);
  MatchRms(upd, n, eff_rms);
  F64 decay = 1.0 - lr * opt->wd;
  for (i = 0; i < n; i++) p[i] = p[i] * decay - lr * upd[i];
}

U0 TerryUpdateTable(TerryOpt *opt, F64 *p, F64 *g, F64 *m, I64 n, F64 lr, F64 eff_rms, F64 scale) {
  I64 i;
  F64 bb = opt->table_beta;
  for (i = 0; i < n; i++) {
    m[i] = bb * m[i] + (1.0 - bb) * g[i];
    F64 sgn = 0.0;
    if (m[i] > 0.0) sgn = 1.0;
    else if (m[i] < 0.0) sgn = -1.0;
    p[i] -= lr * scale * sgn * eff_rms;
  }
}

F64 CosineLr(I64 step, I64 total, F64 peak, F64 floor, I64 warmup) {
  if (warmup > 0 && step < warmup) return peak * (step + 1)(F64) / warmup(F64);
  I64 denom = total - warmup;
  if (denom < 1) denom = 1;
  F64 t = (step - warmup)(F64) / denom(F64);
  if (t < 0.0) t = 0.0;
  if (t > 1.0) t = 1.0;
  return floor + 0.5 * (peak - floor) * (1.0 + cos(3.141592653589793 * t));
}

#endif
