# Per-token byte / FLOP budget — SenseNova-Loop-9B v3 on one RX 580 (gfx803)

Batch 1, text only, no MTP (block 56 is unused before P11). Sources: `tensors.md` (byte inventory),
`ceilings.md` (measured 229.6 GB/s median / 229.8 GB/s best memory bandwidth; 5.39 TFLOPS `v_mac_f32`
peak), `refs/graph-names.md` (execution order), `SPEC.md`.

Model facts: `d = 4096`, FFN `12288`, vocab `248320`, 16 q heads / 4 kv heads / head_dim `256` on full
attention, 16 k heads / 32 v heads / head_dim `128` / conv4 on GDN. 56 executions per token: logical
0–3 once, 4–27 twice (physical `blk.4..27` reused), coda 52–55 once. Of these, **14** are full attention
(`3`, `7,11,15,19,23,27` ×2, `55`) and **42** are GDN.

Quant bytes per parameter (ggml block sizes), used for the parameter counts:

| Type | Bytes / parameter |
|---|---:|
| F32 | 4 |
| Q8_0 | 34/32 = 1.0625 |
| Q4_K | 144/256 = 0.5625 |
| Q5_K | 176/256 = 0.6875 |
| Q6_K | 210/256 = 0.8203125 |
| IQ4_XS | 17/32 = 0.53125 |

## 1. Decode weight bytes per token (D = 0)

Each execution reads its physical block's weights once; loop blocks are read twice.

| Group | Executions | Physical blocks | Bytes per execution | Bytes per token |
|---|---:|---|---:|---:|
| Prelude | 1 | 0–3 | 719,638,784 | 719,638,784 |
| Loop | 2 | 4–27 (each block seen twice) | 3,150,769,152 | 6,301,538,304 |
| Coda | 1 | 52–55 | 523,030,784 | 523,030,784 |
| Head | 1 | `output.weight` + `output_norm.weight` | 572,145,664 | 572,145,664 |
| **Total** | **56 + head** | | | **8,116,353,536** |

Sum lines (all numbers from `tensors.md`):

```
prelude = 182,240,000 (blk.0) + 182,240,000 (blk.1) + 182,240,000 (blk.2) + 172,918,784 (blk.3)
        = 719,638,784
loop    = Σ bytes(blk.4..27)  = 3,150,769,152              → 2 × = 6,301,538,304
coda    = 129,417,984 × 3 (blk.52-54) + 134,776,832 (blk.55) = 523,030,784
head    = 572,129,280 (output.weight) + 16,384 (output_norm.weight) = 572,145,664
distinct GPU weights = prelude + loop + coda + head = 4,965,584,384 (4.624 GiB)
bytes/token          = distinct + loop (second visit) = 8,116,353,536 (7.560 GiB)
```

Cross-check against `tensors.md` Q2: distinct tensor bytes 6,183,196,160 − `token_embd.weight`
1,080,688,640 = 5,102,507,520; minus unused MTP `blk.56` 136,923,136 = **4,965,584,384** ✓.
Full file check: 4,965,584,384 + 1,080,688,640 + 136,923,136 = 6,183,196,160 tensor bytes
(+ 10,974,912 header/alignment = 6,194,171,072 file size) ✓.
`token_embd.weight` is kept in host RAM (one row read per token ≈ 0 GPU bytes); `blk.56` is excluded.

## 2. Depth-dependent bytes

**KV (q8_0).** Per full-attention execution: `4 kv heads × 256 × 2 (K,V) × D × 34/32 B = 2176·D` bytes.
Across 14 executions:

```
KV(D) = 14 × 2176 × D = 30,464·D bytes
```

**GDN recurrent state (f32), read + write.** Constant in D:

```
GDN = 42 exec × 32 v heads × 128 × 128 × 4 B × 2 = 176,160,768 bytes (0.164 GiB)
```

**Total bytes per decode token:**

```
B(D) = 8,116,353,536 + 176,160,768 + 30,464·D = 8,292,514,304 + 30,464·D bytes
```

| Depth D | KV bytes | GDN state bytes | Weight bytes | Total bytes | GiB |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 176,160,768 | 8,116,353,536 | 8,292,514,304 | 7.723 |
| 16,384 | 499,122,176 | 176,160,768 | 8,116,353,536 | 8,791,636,480 | 8.186 |
| 65,536 | 1,996,488,704 | 176,160,768 | 8,116,353,536 | 10,289,003,008 | 9.582 |

## 3. Decode targets

`ms/token = B(D) / BW`; effective BW at 85 % = 0.85 × 229.6 = **195.16 GB/s**. Best measured 229.8 GB/s
is a 0.09 % spread from the median, so the median is the planning figure. These are pure byte/roofline
targets: dispatch overhead, dequant work and occupancy are not included.

| Depth D | Total bytes | ms/token @100 % | tok/s @100 % | ms/token @85 % | tok/s @85 % | vs 15.6 tok/s fork |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 8,292,514,304 | 36.12 | 27.69 | 42.49 | 23.53 | 1.51× |
| 16,384 | 8,791,636,480 | 38.29 | 26.12 | 45.05 | 22.20 | 1.42× |
| 65,536 | 10,289,003,008 | 44.81 | 22.32 | 52.72 | 18.97 | 1.22× |

Fork baseline: 15.6 tok/s (W1.1). At 85 % the roofline targets require 1.22–1.51× over it, with the
tightest case at 64k where KV dominates the extra bytes.

## 4. Prefill FLOPs per token

**Weights** (each parameter = 2 FLOPs per token; loop counted twice; head included):

```
prelude (blk.0-3)      =    864,945,216 params
loop (blk.4-27) ×2     = 2 × 5,192,817,408 = 10,385,634,816 params
coda (blk.52-55)       =    864,945,216 params
head (output + norm)   =  1,017,118,720 + 4,096 = 1,017,122,816 params
Σ params/token         =   13,132,648,064  →  26,265,296,128 FLOPs/token (26.27 GFLOP)
```

Excluded: `token_embd.weight` (1,017,118,720 params) and MTP `blk.56` (243,290,624 params).

**Full attention**, average causal depth `D_avg = L/2` for a prompt of length L:

```
per key: 2 matmuls (QKᵀ, PV) × 2 FLOPs × 16 heads × 256 = 16,384 FLOPs
per token: 14 exec × 16,384 × D_avg = 229,376 × D_avg
L = 4,096  (D_avg 2,048)  →    469,762,048 FLOPs (0.470 GFLOP)
L = 32,768 (D_avg 16,384) → 3,758,096,384 FLOPs (3.758 GFLOP)
```

**GDN chunk FLOPs (estimate).** Assumptions: chunk size C = 64, `d_k = d_v = 128`, 32 v heads,
42 executions; the O(C·d²) part dominates (decayed state update, delta correction, chunk output ≈
three dense d×d passes per token per head), 2 FLOPs per MAC; intra-chunk O(C²·d) terms, norms and
SiLU ignored.

```
per v head per token = 3 × 2 × 128² = 98,304 FLOPs
GDN/token = 42 × 32 × 98,304 = 132,120,576 FLOPs (0.132 GFLOP)
```

**Targets.** 85 % of the measured compute ceiling: 0.85 × 5.39 = **4.5815 TFLOPS**; requires
`acc += a*b` GEMMs emitting `v_mac_f32`. Batched prefill (≥ 32 tokens/chunk) is assumed so weights
are reused; a single-token GEMV would be bandwidth-bound at the decode numbers above.

| Prompt length L | Weight FLOPs | Attention FLOPs | GDN FLOPs | Total FLOPs/token | GFLOP/token | tok/s @100 % | tok/s @85 % |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 26,265,296,128 | 469,762,048 | 132,120,576 | 26,867,178,752 | 26.87 | 200.6 | 170.5 |
| 32,768 | 26,265,296,128 | 3,758,096,384 | 132,120,576 | 30,155,513,088 | 30.16 | 178.7 | 151.9 |

Fork baseline: 77 tok/s at a 32-token prompt (W1.1) — **not comparable** to 4k/32k: its attention
term is negligible and its weight-traffic regime differs; it is included only as context.

## Appendix — per-block bytes used in §1

| Block | Group | Bytes | Block | Group | Bytes |
|---|---|---:|---|---|---:|
| blk.0 | prelude | 182,240,000 | blk.15 | loop | 125,864,000 |
| blk.1 | prelude | 182,240,000 | blk.16 | loop | 128,893,760 |
| blk.2 | prelude | 182,240,000 | blk.17 | loop | 128,893,760 |
| blk.3 | prelude | 172,918,784 | blk.18 | loop | 128,893,760 |
| blk.4 | loop | 144,622,400 | blk.19 | loop | 125,864,000 |
| blk.5 | loop | 144,622,400 | blk.20 | loop | 120,505,152 |
| blk.6 | loop | 144,622,400 | blk.21 | loop | 120,505,152 |
| blk.7 | loop | 141,592,640 | blk.22 | loop | 120,505,152 |
| blk.8 | loop | 144,622,400 | blk.23 | loop | 125,864,000 |
| blk.9 | loop | 144,622,400 | blk.24 | loop | 120,505,152 |
| blk.10 | loop | 144,622,400 | blk.25 | loop | 120,505,152 |
| blk.11 | loop | 141,592,640 | blk.26 | loop | 120,505,152 |
| blk.12 | loop | 128,893,760 | blk.27 | loop | 125,864,000 |
| blk.13 | loop | 128,893,760 | blk.52 | coda | 129,417,984 |
| blk.14 | loop | 128,893,760 | blk.53 | coda | 129,417,984 |
| blk.54 | coda | 129,417,984 | blk.55 | coda | 134,776,832 |

Excluded: `token_embd.weight` 1,080,688,640 bytes (host RAM), `blk.56` 136,923,136 bytes (MTP).
