#ifndef ELIJAH_HC
#define ELIJAH_HC

#define ELIJAH_VOCAB     1024
#define ELIJAH_LAYERS    7
#define ELIJAH_DIM       128
#define ELIJAH_Q_HEADS   4
#define ELIJAH_KV_HEADS  2
#define ELIJAH_HEAD_DIM  32
#define ELIJAH_KV_DIM    64
#define ELIJAH_MLP_HID   384
#define ELIJAH_SEQ       2048
#define ELIJAH_ORIG_SEQ  128
#define ELIJAH_MAX_CORES 32

public extern "c" I64 fflush(U0 *stream);
public extern "c" I64 sysconf(I32 name);
public extern "c" I32 sched_yield();
public extern "c" I64 strtol(U8 *nptr, U8 **endptr, I32 base);
public extern "c" F64 strtod(U8 *nptr, U8 **endptr);

class QMat {
  I8 *q;
  F64 scale;
};

class BpeMerge {
  I32 left, right, id;
};

class BpeTok {
  I64 vocab_size;
  I64 num_merges;
  BpeMerge merges[1024];
  U8 *tok_str[1024];
  I64 tok_len[1024];
};

class ElijahLayer {
  F64  *rms_att;
  F64  *q_norm;
  F64  *k_norm;
  F64  *rms_ffn;
  QMat *q_wq;
  QMat *q_wk;
  QMat *q_wv;
  QMat *q_wo;
  QMat *q_gate;
  QMat *q_up;
  QMat *q_down;
};

class ElijahModel {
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
  ElijahLayer l[ELIJAH_LAYERS];
  QMat *q_emb;
};

class ElijahAct {
  I64 seq;
  F64 *x;
  F64 *xb;
  F64 *xb2;
  F64 *q;
  F64 *att;
  F64 *att_out;
  F64 *gate;
  F64 *up;
  F64 *swiglu;
  F64 *mlp_out;
  F64 *logits;
  F64 *l_k[ELIJAH_LAYERS];
  F64 *l_v[ELIJAH_LAYERS];
};

#endif
