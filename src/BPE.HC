#ifndef ELIJAH_BPE_HC
#define ELIJAH_BPE_HC

#include "ELIJAH.HC"

U0 BpeInitBase(BpeTok *tok) {
  I64 i;
  tok->vocab_size = 256;
  tok->num_merges = 0;
  for (i = 0; i < 256; i++) {
    U8 *s = MAlloc(2);
    s[0] = i(U8);
    s[1] = 0;
    tok->tok_str[i] = s;
    tok->tok_len[i] = 1;
  }
}

U0 BpeFree(BpeTok *tok) {
  I64 i;
  for (i = 0; i < tok->vocab_size; i++) {
    if (tok->tok_str[i]) {
      Free(tok->tok_str[i]);
      tok->tok_str[i] = NULL;
    }
  }
}

U0 BpeTrain(BpeTok *tok, U8 *text, I64 len, I64 target_vocab) {
  I64 sample_len = len;
  if (sample_len > 65536) sample_len = 65536;
  I32 *ids = MAlloc(sample_len * sizeof(I32));
  I32 *counts = MAlloc(1024 * 1024 * sizeof(I32));
  I64 i, n = sample_len;
  BpeInitBase(tok);
  for (i = 0; i < n; i++) ids[i] = text[i](I32);

  while (tok->vocab_size < target_vocab && n > 1) {
    I64 v = tok->vocab_size;
    MemSet(counts, 0, v * 1024 * sizeof(I32));
    for (i = 0; i < n - 1; i++) {
      I64 id0 = ids[i](I64);
      I64 id1 = ids[i + 1](I64);
      counts[id0 * 1024 + id1]++;
    }
    I32 best_cnt = 1, best_l = -1, best_r = -1;
    I64 a, b;
    for (a = 0; a < v; a++) {
      I64 base = a * 1024;
      for (b = 0; b < v; b++) {
        I32 c = counts[base + b];
        if (c > best_cnt) {
          best_cnt = c;
          best_l = a(I32);
          best_r = b(I32);
        }
      }
    }
    if (best_l < 0) break;
    I32 new_id = tok->vocab_size(I32);
    I64 m_idx = tok->num_merges;
    tok->merges[m_idx].left = best_l;
    tok->merges[m_idx].right = best_r;
    tok->merges[m_idx].id = new_id;
    tok->num_merges++;
    tok->vocab_size++;

    I64 l1 = tok->tok_len[best_l];
    I64 l2 = tok->tok_len[best_r];
    U8 *ns = MAlloc(l1 + l2 + 1);
    MemCpy(ns, tok->tok_str[best_l], l1);
    MemCpy(ns + l1, tok->tok_str[best_r], l2);
    ns[l1 + l2] = 0;
    tok->tok_str[new_id] = ns;
    tok->tok_len[new_id] = l1 + l2;

    I64 write_i = 0;
    i = 0;
    while (i < n) {
      if (i + 1 < n && ids[i] == best_l && ids[i + 1] == best_r) {
        ids[write_i++] = new_id;
        i += 2;
      } else {
        ids[write_i++] = ids[i];
        i++;
      }
    }
    n = write_i;
  }
  Free(ids);
  Free(counts);
}

I64 BpeSave(BpeTok *tok, U8 *path) {
  I32 fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 420);
  if (fd < 0) return -1;
  write(fd, &tok->vocab_size, sizeof(I64));
  write(fd, &tok->num_merges, sizeof(I64));
  write(fd, tok->merges, tok->num_merges * sizeof(BpeMerge));
  close(fd);
  return 0;
}

I64 BpeLoad(BpeTok *tok, U8 *path) {
  I32 fd = open(path, O_RDONLY, 0);
  if (fd < 0) return -1;
  BpeInitBase(tok);
  I64 vs = 0, nm = 0;
  read(fd, &vs, sizeof(I64));
  read(fd, &nm, sizeof(I64));
  read(fd, tok->merges, nm * sizeof(BpeMerge));
  close(fd);
  tok->num_merges = nm;
  tok->vocab_size = 256 + nm;
  I64 i;
  for (i = 0; i < nm; i++) {
    I32 l = tok->merges[i].left;
    I32 r = tok->merges[i].right;
    I32 nid = tok->merges[i].id;
    I64 l1 = tok->tok_len[l];
    I64 l2 = tok->tok_len[r];
    U8 *ns = MAlloc(l1 + l2 + 1);
    MemCpy(ns, tok->tok_str[l], l1);
    MemCpy(ns + l1, tok->tok_str[r], l2);
    ns[l1 + l2] = 0;
    tok->tok_str[nid] = ns;
    tok->tok_len[nid] = l1 + l2;
  }
  return 0;
}

I64 BpeEncode(BpeTok *tok, U8 *text, I64 len, I32 *out_ids) {
  I64 i, n = len, m;
  for (i = 0; i < n; i++) out_ids[i] = text[i](I32);
  for (m = 0; m < tok->num_merges; m++) {
    I32 bl = tok->merges[m].left;
    I32 br = tok->merges[m].right;
    I32 nid = tok->merges[m].id;
    I64 w = 0;
    i = 0;
    while (i < n) {
      if (i + 1 < n && out_ids[i] == bl && out_ids[i + 1] == br) {
        out_ids[w++] = nid;
        i += 2;
      } else {
        out_ids[w++] = out_ids[i];
        i++;
      }
    }
    n = w;
  }
  return n;
}

#endif
