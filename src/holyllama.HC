#include "ELIJAH.HC"
#include "MATH.HC"
#include "BPE.HC"
#include "MODEL.HC"

class ElijahSess {
  ElijahModel *m;
  ElijahAct   *act;
  BpeTok      *tok;
  U64          rng;
  I64          pos;
  I64          max_toks;
  F64          temp;
  I64          top_k;
  F64          top_p;
  F64          rep_pen;
  I32          hist[64];
  I64          hist_n;
  I64          total_toks;
  F64          total_dt;
  Bool         chat_mode;
  U8           sys_prompt[256];
};

F64 ClampF64(F64 v, F64 lo, F64 hi) {
  if (v < lo) return lo;
  if (v > hi) return hi;
  return v;
}

I64 ClampI64L(I64 v, I64 lo, I64 hi) {
  if (v < lo) return lo;
  if (v > hi) return hi;
  return v;
}

I64 ReadLineStdin(U8 *buf, I64 max_len) {
  I64 n = 0;
  U8 ch = 0;
  while (n < max_len - 1) {
    I64 r = read(0, &ch, 1);
    if (r <= 0) {
      if (n == 0) return -1;
      break;
    }
    if (ch == '\r') continue;
    if (ch == '\n') break;
    buf[n++] = ch;
  }
  buf[n] = 0;
  return n;
}

U0 ElijahPushHist(ElijahSess *s, I32 tid) {
  I64 i;
  if (s->hist_n < 64) {
    s->hist[s->hist_n++] = tid;
  } else {
    for (i = 0; i < 63; i++) s->hist[i] = s->hist[i + 1];
    s->hist[63] = tid;
  }
}

U0 ElijahFeedToken(ElijahSess *s, I32 tid) {
  if (s->pos >= ELIJAH_SEQ - 1) s->pos = 0;
  ElijahStepKV(s->m, s->act, tid, s->pos);
  ElijahPushHist(s, tid);
  s->pos++;
}

U0 ElijahFeedStr(ElijahSess *s, U8 *str) {
  I64 slen = StrLen(str)(I64);
  I32 *ctx = MAlloc((slen + 8) * sizeof(I32));
  I64 plen = BpeEncode(s->tok, str, slen, ctx);
  I64 g;
  if (plen > ELIJAH_SEQ - 1) plen = ELIJAH_SEQ - 1;
  for (g = 0; g < plen; g++) ElijahFeedToken(s, ctx[g]);
  Free(ctx);
}

Bool ElijahEndsWith(U8 *buf, I64 len, U8 *pat) {
  I64 plen = StrLen(pat)(I64);
  if (len < plen) return FALSE;
  return !memcmp(buf + len - plen, pat, plen);
}

Bool ElijahHitStop(U8 *tail, I64 tlen) {
  if (ElijahEndsWith(tail, tlen, "\nUser:"))   return TRUE;
  if (ElijahEndsWith(tail, tlen, "\nSystem:")) return TRUE;
  if (ElijahEndsWith(tail, tlen, "<|end|>"))  return TRUE;
  return FALSE;
}

I64 ElijahStream(ElijahSess *s, U8 *prompt, I64 n_toks, Bool use_chat, F64 *out_dt) {
  U8 formatted[512];
  U8 tail[64];
  U8 hold[16];
  U8 *stop = "<|end|>";
  I64 tlen = 0, hold_n = 0, g, i, gen = 0;
  Bool hit_stop = FALSE;
  U64 t0 = NowMilliseconds();

  if (use_chat) {
    s->pos = 0;
    s->hist_n = 0;
    if (s->sys_prompt[0]) {
      StrPrint(formatted, "System: %s\n", s->sys_prompt);
      ElijahFeedStr(s, formatted);
    }
    StrPrint(formatted, "User: %s\nGod:", prompt);
  } else {
    StrPrint(formatted, "%s", prompt);
  }
  ElijahFeedStr(s, formatted);

  MemSet(tail, 0, 64);
  for (g = 0; g < n_toks; g++) {
    I32 nxt = ElijahSampleLogits(s->m, s->act, s->temp, s->top_k, s->top_p, s->rep_pen, s->hist, s->hist_n, &s->rng);
    U8 *ts = s->tok->tok_str[nxt];
    I64 sl = s->tok->tok_len[nxt];
    if (tlen + sl >= 60) {
      MemCpy(tail, tail + 30, tlen - 30);
      tlen -= 30;
    }
    MemCpy(tail + tlen, ts, sl);
    tlen += sl;
    tail[tlen] = 0;

    if (use_chat) {
      for (i = 0; i < sl; i++) {
        U8 ch = ts[i];
        if (ch == stop[hold_n]) {
          hold[hold_n++] = ch;
          if (hold_n == 7) {
            hit_stop = TRUE;
            break;
          }
        } else {
          if (hold_n > 0) {
            hold[hold_n] = 0;
            "%s", hold;
            hold_n = 0;
          }
          if (ch == stop[0]) {
            hold[hold_n++] = ch;
          } else {
            "%c", ch;
          }
        }
      }
      fflush(NULL);
      if (hit_stop || ElijahHitStop(tail, tlen)) break;
    } else {
      for (i = 0; i < sl; i++) "%c", ts[i];
      fflush(NULL);
    }

    gen++;
    if (s->pos >= ELIJAH_SEQ - 1) break;
    ElijahStepKV(s->m, s->act, nxt, s->pos);
    ElijahPushHist(s, nxt);
    s->pos++;
  }
  if (!hit_stop && hold_n > 0 && hold_n < 7) {
    hold[hold_n] = 0;
    "%s", hold;
  }
  U64 t1 = NowMilliseconds();
  F64 dt = (t1 - t0)(F64) / 1000.0;
  if (dt < 0.0001) dt = 0.0001;
  *out_dt = dt;
  return gen;
}

U0 ElijahPrintHelp(ElijahSess *s) {
  "Commands:\n";
  "  /sys <txt>  Set System: prompt\n";
  "  /raw        Toggle SFT chat vs raw (%d)\n", s->chat_mode;
  "  /temp <f>   Temperature (%.2f)\n", s->temp;
  "  /topk <n>   Top-K (%d)\n", s->top_k;
  "  /topp <f>   Top-P (%.2f)\n", s->top_p;
  "  /rep <f>    Repetition penalty (%.2f)\n", s->rep_pen;
  "  /len <n>    Max tokens (%d)\n", s->max_toks;
  "  /bench      50-token throughput test\n";
  "  /god        Reseed RNG & speak oracle\n";
  "  /stats      Throughput & KV context telemetry\n";
  "  /reset      Clear KV cache\n";
  "  /quit       Shutdown workers & exit\n";
}

U0 ElijahPrintStats(ElijahSess *s) {
  F64 avg = 0.0;
  if (s->total_dt > 0.0) avg = s->total_toks(F64) / s->total_dt;
  "[toks=%d | avg=%.1f tok/s | ctx=%d/%d | cores=%d]\n",
    s->total_toks, avg, s->pos, ELIJAH_SEQ, g_lin_ncores;
}

Bool ElijahHandleCmd(ElijahSess *s, U8 *line) {
  F64 dt;
  I64 saved_pos, saved_hn, n;
  if (!StrCmp(line, "/help")) {
    ElijahPrintHelp(s);
    return TRUE;
  }
  if (!StrCmp(line, "/reset")) {
    s->pos = 0;
    s->hist_n = 0;
    "[KV cache cleared]\n";
    return TRUE;
  }
  if (!StrCmp(line, "/raw")) {
    s->chat_mode = !s->chat_mode;
    if (s->chat_mode) "[mode: System/User/God]\n";
    else "[mode: raw completion]\n";
    return TRUE;
  }
  if (!StrNCmp(line, "/sys ", 5)) {
    StrCpy(s->sys_prompt, line + 5);
    s->pos = 0;
    s->hist_n = 0;
    "[System: set, KV reset]\n";
    return TRUE;
  }
  if (!StrCmp(line, "/stats")) {
    ElijahPrintStats(s);
    return TRUE;
  }
  if (!StrNCmp(line, "/temp ", 6)) {
    s->temp = ClampF64(strtod(line + 6, NULL), 0.0, 5.0);
    "[temp=%.2f]\n", s->temp;
    return TRUE;
  }
  if (!StrNCmp(line, "/topk ", 6)) {
    s->top_k = ClampI64L(strtol(line + 6, NULL, 10), 1, ELIJAH_VOCAB);
    "[top_k=%d]\n", s->top_k;
    return TRUE;
  }
  if (!StrNCmp(line, "/topp ", 6)) {
    s->top_p = ClampF64(strtod(line + 6, NULL), 0.05, 1.0);
    "[top_p=%.2f]\n", s->top_p;
    return TRUE;
  }
  if (!StrNCmp(line, "/rep ", 5)) {
    s->rep_pen = ClampF64(strtod(line + 5, NULL), 1.0, 2.5);
    "[rep_pen=%.2f]\n", s->rep_pen;
    return TRUE;
  }
  if (!StrNCmp(line, "/len ", 5)) {
    s->max_toks = ClampI64L(strtol(line + 5, NULL, 10), 1, ELIJAH_SEQ);
    "[max_toks=%d]\n", s->max_toks;
    return TRUE;
  }
  if (!StrCmp(line, "/bench")) {
    saved_pos = s->pos;
    saved_hn = s->hist_n;
    s->pos = 0;
    s->hist_n = 0;
    "[bench 50 tokens]\n";
    n = ElijahStream(s, "In the beginning ", 50, FALSE, &dt);
    s->pos = saved_pos;
    s->hist_n = saved_hn;
    s->total_toks += n;
    s->total_dt += dt;
    "\n[%.2fs | %.1f tok/s | %d cores]\n", dt, n(F64) / dt, g_lin_ncores;
    return TRUE;
  }
  if (!StrCmp(line, "/god")) {
    s->rng = NowMilliseconds() ^ 0x9E3779B97F4A7C15;
    "Oracle>";
    fflush(NULL);
    n = ElijahStream(s, "Speak thy word unto me.", s->max_toks, TRUE, &dt);
    s->total_toks += n;
    s->total_dt += dt;
    "\n[%.2fs | %.1f tok/s | ctx=%d/%d]\n", dt, n(F64) / dt, s->pos, ELIJAH_SEQ;
    return TRUE;
  }
  return FALSE;
}

U0 Main(I64 argc, U8 **argv) {
  U64 t_load = NowMilliseconds();
  I64 max_toks = 80;
  F64 temp = 0.55;
  I64 top_k = 20;
  F64 top_p = 0.88;
  F64 rep_pen = 1.12;
  U8 *weights = NULL;
  U8 *one_prompt = NULL;

  if (argc > 1) one_prompt = argv[1];
  if (argc > 2) max_toks = strtol(argv[2], NULL, 10);
  if (argc > 3) temp = strtod(argv[3], NULL);
  if (argc > 4) top_k = strtol(argv[4], NULL, 10);
  if (argc > 5) top_p = strtod(argv[5], NULL);
  if (argc > 6) rep_pen = strtod(argv[6], NULL);
  if (argc > 7) weights = argv[7];

  BpeTok *tok = MAlloc(sizeof(BpeTok));
  if (BpeLoad(tok, "weights/elijah_bpe.bin") < 0 && BpeLoad(tok, "elijah_bpe.bin") < 0) {
    "Error: failed to load elijah_bpe.bin\n";
    Free(tok);
    return;
  }

  ElijahModel *m = MAlloc(sizeof(ElijahModel));
  I64 ok = -1;
  if (weights) ok = ElijahLoad(m, weights);
  if (ok < 0) ok = ElijahLoad(m, "weights/elijah_sft_2048.bin");
  if (ok < 0) ok = ElijahLoad(m, "elijah_sft_2048.bin");
  if (ok < 0) ok = ElijahLoad(m, "elijah_sft.bin");
  if (ok < 0) ok = ElijahLoad(m, "elijah.bin");
  if (ok < 0) {
    "Error: failed to load weights\n";
    BpeFree(tok); Free(tok); Free(m);
    return;
  }

  ElijahSess s;
  s.m = m;
  s.tok = tok;
  s.act = ElijahAllocInfer(m, ELIJAH_SEQ);
  s.rng = NowMilliseconds() ^ 0x9E3779B97F4A7C15;
  s.pos = 0;
  s.hist_n = 0;
  s.max_toks = max_toks;
  s.temp = temp;
  s.top_k = top_k;
  s.top_p = top_p;
  s.rep_pen = rep_pen;
  s.total_toks = 0;
  s.total_dt = 0.0;
  s.chat_mode = TRUE;
  StrCpy(s.sys_prompt, "Speak as God.");

  LinearInitMP(1);
  F64 load_dt = (NowMilliseconds() - t_load)(F64) / 1000.0;
  "ELIJAH-1.5M (Q8 | SFT | %d ctx | %d cores | %.2fs)  /help\n",
    ELIJAH_SEQ, g_lin_ncores, load_dt;

  F64 dt;
  I64 n;
  if (one_prompt) {
    if (one_prompt[0] == '/') {
      ElijahHandleCmd(&s, one_prompt);
    } else {
      "God>";
      fflush(NULL);
      n = ElijahStream(&s, one_prompt, s.max_toks, s.chat_mode, &dt);
      "\n[%.2fs | %.1f tok/s | ctx=%d/%d]\n", dt, n(F64) / dt, s.pos, ELIJAH_SEQ;
    }
  } else {
    U8 line[256];
    while (TRUE) {
      "User> ";
      fflush(NULL);
      if (ReadLineStdin(line, 255) < 0) break;
      if (!StrCmp(line, "/quit")) break;
      if (!(line[0] == '/' && ElijahHandleCmd(&s, line))) {
        if (line[0]) {
          "God>";
          fflush(NULL);
          n = ElijahStream(&s, line, s.max_toks, s.chat_mode, &dt);
          s.total_toks += n;
          s.total_dt += dt;
          "\n[%.2fs | %.1f tok/s | ctx=%d/%d]\n",
            dt, n(F64) / dt, s.pos, ELIJAH_SEQ;
        }
      }
    }
  }

  LinearStopMP();
  ElijahFreeInfer(s.act, m->layers);
  ElijahFreeModel(m);
  BpeFree(tok);
  Free(tok);
  Free(m);
}
