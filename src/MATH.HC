#ifndef ELIJAH_MATH_HC
#define ELIJAH_MATH_HC

#define ELIJAH_RMS_EPS    0.000001
#define ELIJAH_ROPE_THETA 10000.0
#define ELIJAH_Q8_MAX     127.0

U64 XorShift64(U64 *state) {
  U64 x = *state;
  x ^= x >> 12;
  x ^= x << 25;
  x ^= x >> 27;
  *state = x;
  return x * 2685821657736338717;
}

F64 RandUniform(U64 *state) {
  U64 r = XorShift64(state) >> 11;
  return r(F64) * (1.0 / 9007199254740992.0);
}

F64 RandNormal(U64 *state) {
  F64 u1 = RandUniform(state);
  F64 u2 = RandUniform(state);
  if (u1 < 0.000000000001) u1 = 0.000000000001;
  return sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2);
}

F64 *AllocF64(I64 n) {
  return CAlloc(n * sizeof(F64));
}

U0 ZeroF64(F64 *p, I64 n) {
  MemSet(p, 0, n * sizeof(F64));
}

F64 Sigmoid(F64 x) {
  if (x >= 0.0) {
    F64 z = exp(-x);
    return 1.0 / (1.0 + z);
  }
  F64 z = exp(x);
  return z / (1.0 + z);
}

U0 RmsNormFwd(F64 *out, F64 *x, F64 *w, I64 rows, I64 d) {
  I64 r, i;
  for (r = 0; r < rows; r++) {
    F64 *xr = x + r * d;
    F64 *orow = out + r * d;
    F64 ss = 0.0;
    for (i = 0; i < d; i++) ss += xr[i] * xr[i];
    F64 inv = 1.0 / sqrt(ss / d(F64) + ELIJAH_RMS_EPS);
    for (i = 0; i < d; i++) orow[i] = xr[i] * inv * w[i];
  }
}

U0 RmsNormBwd(F64 *dx, F64 *dw, F64 *dy, F64 *x, F64 *w, I64 T, I64 d) {
  I64 t, i;
  for (t = 0; t < T; t++) {
    F64 *xt = x + t * d;
    F64 *dyt = dy + t * d;
    F64 *dxt = dx + t * d;
    F64 ss = 0.0;
    for (i = 0; i < d; i++) ss += xt[i] * xt[i];
    F64 rms = sqrt(ss / d(F64) + ELIJAH_RMS_EPS);
    F64 inv = 1.0 / rms;
    F64 inv3 = inv * inv * inv / d(F64);
    F64 dot = 0.0;
    for (i = 0; i < d; i++) {
      dot += dyt[i] * w[i] * xt[i];
      dw[i] += dyt[i] * xt[i] * inv;
    }
    for (i = 0; i < d; i++) {
      dxt[i] += dyt[i] * w[i] * inv - xt[i] * dot * inv3;
    }
  }
}

U0 RopeInit(F64 *cos_buf, F64 *sin_buf, I64 max_seq, I64 head_dim, F64 theta, I64 orig_seq) {
  I64 half = head_dim / 2;
  I64 t, i, ilow, ihigh;
  F64 scale = 1.0, mscale = 1.0, low = 0.0, high = 0.0;
  if (orig_seq > 0 && max_seq > orig_seq) {
    scale = max_seq(F64) / orig_seq(F64);
    mscale = 0.1 * log(scale) + 1.0;
    F64 two_pi = 6.283185307179586;
    F64 denom = 2.0 * log(theta);
    F64 c_low = head_dim(F64) * log(orig_seq(F64) / (32.0 * two_pi)) / denom;
    F64 c_high = head_dim(F64) * log(orig_seq(F64) / two_pi) / denom;
    ilow = 0;
    if (c_low > 0.0) ilow = c_low(I64);
    ihigh = c_high(I64);
    if (c_high > ihigh(F64)) ihigh++;
    if (ihigh > half - 1) ihigh = half - 1;
    low = ilow(F64);
    high = ihigh(F64);
  }
  for (i = 0; i < half; i++) {
    F64 pw = (2.0 * i(F64)) / head_dim(F64);
    F64 base_freq = 1.0 / pow(theta, pw);
    F64 freq = base_freq;
    if (scale > 1.0) {
      F64 ramp = 1.0;
      if (high > low) {
        ramp = (i(F64) - low) / (high - low);
        if (ramp < 0.0) ramp = 0.0;
        if (ramp > 1.0) ramp = 1.0;
      } else if (i(F64) < high) {
        ramp = 0.0;
      }
      F64 smooth = 1.0 - ramp;
      freq = (base_freq / scale) * (1.0 - smooth) + base_freq * smooth;
    }
    for (t = 0; t < max_seq; t++) {
      F64 ang = t(F64) * freq;
      cos_buf[t * half + i] = cos(ang) * mscale;
      sin_buf[t * half + i] = sin(ang) * mscale;
    }
  }
}

U0 RopeApplyPos(F64 *x, F64 *cos_buf, F64 *sin_buf, I64 pos, I64 heads, I64 head_dim) {
  I64 half = head_dim / 2;
  F64 *c = cos_buf + pos * half;
  F64 *s = sin_buf + pos * half;
  I64 h, i;
  for (h = 0; h < heads; h++) {
    F64 *xh = x + h * head_dim;
    for (i = 0; i < half; i++) {
      F64 x0 = xh[i];
      F64 x1 = xh[i + half];
      xh[i] = x0 * c[i] - x1 * s[i];
      xh[i + half] = x0 * s[i] + x1 * c[i];
    }
  }
}

U0 RopeApplySeq(F64 *x, F64 *cos_buf, F64 *sin_buf, I64 T, I64 heads, I64 head_dim, I64 dir) {
  I64 half = head_dim / 2;
  I64 t, h, i;
  for (t = 0; t < T; t++) {
    F64 *c = cos_buf + t * half;
    F64 *s = sin_buf + t * half;
    for (h = 0; h < heads; h++) {
      F64 *xh = x + (t * heads + h) * head_dim;
      for (i = 0; i < half; i++) {
        F64 x0 = xh[i];
        F64 x1 = xh[i + half];
        F64 sv = -s[i];
        if (dir > 0) sv = s[i];
        xh[i] = x0 * c[i] - x1 * sv;
        xh[i + half] = x0 * sv + x1 * c[i];
      }
    }
  }
}

QMat *QuantizeMat(F64 *w, I64 n) {
  QMat *qm = MAlloc(sizeof(QMat));
  I64 i;
  F64 mx = 0.0, v, inv;
  for (i = 0; i < n; i++) {
    v = w[i];
    if (v < 0.0) v = -v;
    if (v > mx) mx = v;
  }
  if (mx < 0.000000000001) mx = 0.000000000001;
  qm->scale = mx / ELIJAH_Q8_MAX;
  inv = ELIJAH_Q8_MAX / mx;
  qm->q = MAlloc(n);
  for (i = 0; i < n; i++) qm->q[i] = (w[i] * inv)(I64)(I8);
  return qm;
}

U0 FreeQMat(QMat *qm) {
  if (!qm) return;
  Free(qm->q);
  Free(qm);
}

I64        g_xq[1024];
F64       *g_lin_y  = NULL;
I8        *g_lin_wq = NULL;
F64        g_lin_sc = 0.0;
I64        g_lin_in = 0;
I64        g_lin_s[ELIJAH_MAX_CORES];
I64        g_lin_e[ELIJAH_MAX_CORES];
I64        g_lin_go[ELIJAH_MAX_CORES];
I64        g_lin_quit   = 0;
I64        g_lin_ncores = 1;
pthread_t *g_lin_th[ELIJAH_MAX_CORES];
I64        g_lin_ids[ELIJAH_MAX_CORES];

U0 LinearRangeQ(F64 *y, I64 *xq, I8 *wq, F64 sc, I64 in_d, I64 s, I64 e) {
  I64 o, i;
  for (o = s; o + 1 < e; o += 2) {
    I8 *w0 = wq + o * in_d;
    I8 *w1 = w0 + in_d;
    I64 *xp = xq;
    I64 a0 = 0, b0 = 0;
    for (i = 0; i + 3 < in_d; i += 4) {
      I64 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
      a0 += x0 * w0[0](I64) + x1 * w0[1](I64) + x2 * w0[2](I64) + x3 * w0[3](I64);
      b0 += x0 * w1[0](I64) + x1 * w1[1](I64) + x2 * w1[2](I64) + x3 * w1[3](I64);
      xp += 4;
      w0 += 4;
      w1 += 4;
    }
    for (; i < in_d; i++) {
      I64 x0 = *xp++;
      a0 += x0 * (*w0++)(I64);
      b0 += x0 * (*w1++)(I64);
    }
    y[o]     = a0(F64) * sc;
    y[o + 1] = b0(F64) * sc;
  }
  for (; o < e; o++) {
    I8 *w0 = wq + o * in_d;
    I64 *xp = xq;
    I64 a0 = 0;
    for (i = 0; i < in_d; i++) a0 += *xp++ * (*w0++)(I64);
    y[o] = a0(F64) * sc;
  }
}

U0 *LinearWorker(U0 *p) {
  I64 cid = *(p(I64 *));
  while (!g_lin_quit) {
    if (g_lin_go[cid]) {
      LinearRangeQ(g_lin_y, g_xq, g_lin_wq, g_lin_sc, g_lin_in, g_lin_s[cid], g_lin_e[cid]);
      g_lin_go[cid] = 0;
    } else {
      sched_yield();
    }
  }
  return NULL;
}

U0 LinearInitMP(I64 max_cores=0) {
  I64 n = max_cores;
  if (n <= 0) n = sysconf(84);
  if (n > 8) n = 8;
  if (n > ELIJAH_MAX_CORES) n = ELIJAH_MAX_CORES;
  if (n < 1) n = 1;
  if (g_lin_ncores > 1) return;
  g_lin_quit = 0;
  g_lin_ncores = n;
  I64 c;
  for (c = 0; c < ELIJAH_MAX_CORES; c++) {
    g_lin_go[c] = 0;
    g_lin_th[c] = NULL;
    g_lin_ids[c] = c;
  }
  for (c = 1; c < n; c++) {
    pthread_create(&g_lin_th[c], NULL, &LinearWorker, &g_lin_ids[c]);
  }
}

U0 LinearStopMP() {
  I64 c;
  if (g_lin_ncores > 1) {
    g_lin_quit = 1;
    for (c = 1; c < g_lin_ncores; c++) {
      if (g_lin_th[c]) {
        pthread_join(g_lin_th[c], NULL);
        g_lin_th[c] = NULL;
      }
    }
    g_lin_ncores = 1;
  }
}

U0 LinearFwd1Q(F64 *y, F64 *x, QMat *qm, I64 in_d, I64 out_d) {
  I64 i, c, nc = g_lin_ncores, chunk, s0, e0;
  F64 mx = 0.0, v, sx, inv, sc;
  for (i = 0; i < in_d; i++) {
    v = x[i];
    if (v < 0.0) v = -v;
    if (v > mx) mx = v;
  }
  if (mx < 0.000000000001) mx = 0.000000000001;
  sx = mx / ELIJAH_Q8_MAX;
  inv = ELIJAH_Q8_MAX / mx;
  for (i = 0; i < in_d; i++) g_xq[i] = (x[i] * inv)(I64);
  sc = sx * qm->scale;

  if (nc > 1 && out_d * in_d >= 65536) {
    chunk = out_d / nc;
    g_lin_y = y;
    g_lin_wq = qm->q;
    g_lin_sc = sc;
    g_lin_in = in_d;
    for (c = 1; c < nc; c++) {
      s0 = c * chunk;
      e0 = s0 + chunk;
      if (c == nc - 1) e0 = out_d;
      g_lin_s[c] = s0;
      g_lin_e[c] = e0;
      g_lin_go[c] = 1;
    }
    LinearRangeQ(y, g_xq, qm->q, sc, in_d, 0, chunk);
    for (c = 1; c < nc; c++) {
      while (g_lin_go[c]) {}
    }
  } else {
    LinearRangeQ(y, g_xq, qm->q, sc, in_d, 0, out_d);
  }
}

#endif
