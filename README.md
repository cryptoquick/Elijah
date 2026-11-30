<h1 align="center">ELIJAH-1.5M (Linux / hcc)</h1>

<p align="center">
  Linux port of ELIJAH-1.5M compiled with <a href="https://github.com/Jamesbarford/holyc-lang">holyc-lang</a> (<code>hcc</code>).<br/>
  Backported Q8 inference, KV cache, YaRN-2048 RoPE, O(T) attention, and pthread training.
</p>

> Looking for the native Ring-0 TempleOS version? See the [main branch](https://github.com/veriepicc/Elijah).

---

## Build

Requires [`Jamesbarford/holyc-lang`](https://github.com/Jamesbarford/holyc-lang) (`hcc`):

```bash
hcc -O -o holyllama src/holyllama.HC
hcc -O -o elijah_train train/TRAIN.HC
hcc -O -o elijah_sft train/SFT.HC
```

---

## Inference (`./holyllama`)

Loads F64 checkpoints, quantizes linear weights to symmetric Q8 (`I8 * I64`) in ~0.02s, and runs KV-cached YaRN-2048 decoding:

```bash
# interactive shell (/god, /bench, /temp, /topk, /topp, /rep, /len, /sys, /raw, /stats, /reset, /quit)
./holyllama

# one-shot prompt or command
./holyllama /bench
./holyllama "Who slew Goliath?"
```

---

## Training

```bash
# 1. pretrain (steps, batch, threads, lr, seq)
./elijah_train 215 60 15 0.015 128

# 2. YaRN 2048 extension (resume from elijah.bin)
./elijah_train 20 18 15 0.002 2048 elijah.bin elijah_yarn.bin

# 3. SFT on data/QNA.TXT
./elijah_sft 150 30 15 0.003 elijah_yarn.bin elijah_sft_2048.bin
```

---

## Layout

```text
src/       ELIJAH.HC, MATH.HC, BPE.HC, MODEL.HC, holyllama.HC
train/     TRAINMOD.HC, TERRY.HC, TRAIN.HC, SFT.HC
weights/   elijah_bpe.bin, elijah_sft_2048.bin
data/      BIBLE.TXT, QNA.TXT
```
