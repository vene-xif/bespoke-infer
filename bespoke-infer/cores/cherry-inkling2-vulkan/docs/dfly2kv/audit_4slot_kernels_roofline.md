# 4-slot concurrent decode: kernel physics, bottlenecks and theoretical maximum throughput
**Target:** RX 6900 XT (gfx1030, 512 GB/s GDDR6 spec, 507 GB/s measured stream, 128 MB Infinity Cache, 80 CU,
64.2 TOPS `v_dot4_i32_i8`, 46.08 TFLOPS FP16) — `cores/cherry-inkling2-vulkan`
**Model:** Inkling-2-Mini `UD-IQ3_XXS` (mainline, 11,111.6 MiB of tensors)
**Mode:** read-only audit. No repo file edited, no GPU command issued, no service touched.

Tags used below: **[MEASURED]** = taken from `engine/LOG.md`, `README.md` or `kernel-kb/` (values the owner
already ran); **[DERIVED]** = exact arithmetic over the GGUF tensor directory + code paths; **[INFERENCE]** = my
estimate, no measurement exists.

---

## 0. Sources and how the byte model was built

| What | Where |
|---|---|
| dispatch gates, constants | `engine/src/engine.rs` (line numbers cited inline) |
| measured per-stage / per-depth ms | `engine/LOG.md` L-002..L-044, `README.md` "Measured throughput" |
| measured kernel bandwidth | `kernel-kb/hardware/gfx1030/membw_and_matvec_baseline.md`, `records/2026-11-27_mmv7-moe-waves-grid_attempt01.md`, LOG L-035d/L-037/L-042 |
| exact tensor list / types / bytes | GGUF directory of `/mnt/dura/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf` (header-only parse, 744 tensors) |
| KV formats | `engine/src/engine.rs:1251-1285` (`fmt_db`/`fmt_sb`/`pool_plane_bytes`), `src/qsa.rs` (`QsaCfg`, `cache_mib`) |

**Traffic model, validated twice.** Summing every non-expert tensor once per visited slot, plus the loop-control
tensors on the 24 message visits, plus the LM head:

```
base  = dense(1307.69) + loop_ctrl(216.84) + head/norms(303.70)      = 1828.23 MiB / step
expert= U(n) x (86.54 gate_up + 68.34 down) = U(n) x 154.88 MiB      (per unique expert over 48 visits)
total = 1828.23 + 154.88 x U(n)  MiB
```

Two independent checks against the repo's own numbers:

* n=1 ⇒ 3067.3 MiB = **3.21 GB/token** — LOG L-003 states "3.1 GB/token"; LOG L-002's line item
  `moe_gate_up 2.17 ms` implies 692 MiB; the model gives gate_up = 8 × 86.54 = **692.3 MiB** — exact match with
  LOG L-042 ("Gate_up is 692.3 MiB/step of decode (22.6 % of the bytes)"). 692.3/3067.3 = 22.6 %. ✔
* head = 303.70 MiB, matching `output.weight` 303.67 MiB + 4 norms.

**Shape facts that drive everything** (`model.rs:96-98`, `slot_layer` at `engine.rs:1648`):

* 24 physical layers, `loop.count = 3`, `core_start = 6`, `core_end = 18` ⇒ **48 visited slots**:
  6 prelude (0-5) + 12 core (6-17) × 3 passes + 6 coda (18-23).
* **8 full-attention slots** (layers 5, 11, 17, 23 and the pass-2/3 repeats of 11/17), **40 SWA slots**
  (window 1024). Verified by the boot assert `nf == 8 && ns == 40` (`engine.rs:2138`).
* Core layers carry the loop controls (`loop_{q,k,v,ffn}_ctrl_{down,gain,forget}` + `loop_msg_query`), i.e. the
  extra 9.03 MiB/visit is read on **24 of 48 visits** (all `pass > 1`).
* Expert formats are mixed: gate_up = IQ2_XXS (L0), IQ2_XS (L4), IQ2_S (L1-3,5-8,12,18), IQ3_XXS (L9-11,13-17,19-23);
  down = NVFP4 (L0-19) / IQ4_NL (L20-23). Per-visit weighted expert size: gate_up 86.54 MiB, down 68.34 MiB.

---

## 1. Case A — 4-slot non-speculative decode (n = 4)

### 1.1 Unique experts

For row `i`, the router picks 8 of 128 experts; a given expert is missed with probability `1 - 8/128 = 120/128`.
Over `n` independent rows (four sequences, one row each) the expected distinct experts per layer is

$$E[U(n)] = 128\left(1-\left(\tfrac{120}{128}\right)^{n}\right) = 128\left(1-(15/16)^n\right)$$

| n | 1 | 2 | 4 | 8 | 12 | 16 | 24 | 32 |
|---|---|---|---|---|---|---|---|---|
| `(15/16)^n` | 0.9375 | 0.8789 | 0.7725 | 0.5967 | 0.4633 | 0.3561 | 0.2125 | 0.1269 |
| **E[U(n)]** | **8.000** | **15.500** | **29.123** | **51.620** | **68.998** | **82.423** | **100.803** | **111.771** |
| pair-slot duplication (n·8 vs E[U]) | 0 % | 3.2 % | **9.9 %** | 24.0 % | 39.1 % | 55.3 % | 90.3 % | 125.9 % |

Two consequences that matter for the whole audit:

1. At n=4 the dedup opportunity is only **9.9 %** of expert bytes (28.9 vs 32 pair reads). Dedup machinery
   (router_dedup + worklists + two extra dispatches per MoE stage) is close to break-even at n=4 — consistent with
   the measured "1.02–1.03× at gate_up n=4, parity at n=8" in `moe_dedup_gu`'s doc (`engine.rs:468-475`).
2. Expert bytes **saturate** as n grows: n=32 still reads 111.8/128 = 87 % of a full 128-expert sweep, but
   produces 8× the tokens of n=1. This is the entire economic case for wide speculation (§2).

### 1.2 Exact weight bytes and roofline (Case A, n=4)

| component | MiB/step | share |
|---|---:|---:|
| Dense attn/FFN-in/router/conv/clip (48 visits) | 1307.69 | 20.6 % |
| — `attn_output` Q8_0 336.08 · `attn_gate` Q8_0/Q4_K 329.96 · `attn_q` Q6_K/Q8_0/Q5_K 306.91 · `attn_v` 112.57 · `attn_k` 110.58 · `ffn_gate_inp` F32 54.00 · `attn_rel` 39.74 | | |
| Loop controls (24 msg visits × 9.03) | 216.84 | 3.4 % |
| LM head `output.weight` Q5_K + norms | 303.70 | 4.8 % |
| **MoE gate_up** `U(4) × 86.54` | 2519.8 | 39.8 % |
| **MoE down** `U(4) × 68.34` | 1990.0 | 31.4 % |
| **total weights** | **6338.8 MiB = 6.647 GB** | |

KV/QSA traffic (one row-set per layer; the four rows of a layer share L2/IC when the per-layer working set fits
128 MB — true at 4k, false at 32k for the dense full-attention scan):

| depth | mode | full-attention read | SWA rings (40 × 1024 × 4096 B) | indexer `kc` scan | QSA block-cache f16 traffic | total |
|---|---|---:|---:|---:|---:|---:|
| 4k | dense (no `--qsa`) | 47.2 MB | 167.8 MB | – | – | **215.0 MB** |
| 32k | dense (no `--qsa`) | 377.5 MB (×1–4 rows, see note) | 167.8 MB | – | – | **545.3 MB – 1.68 GB** |
| 4k | QSA K=512, QW=1024, packed pool | 35.4 MB | 167.8 MB | 2.1 MB | – | **205.3 MB** |
| 32k | QSA, packed pool | 35.4 MB | 167.8 MB | 16.8 MB | – | **219.9 MB** |
| 4k | QSA + 256 MiB block cache (default with `--ram-kv`) | – | 167.8 MB | 2.1 MB | 100.7 MB | **270.5 MB** |
| 32k | QSA + 256 MiB block cache | – | 167.8 MB | 16.8 MB | 100.7 MB | **285.2 MB** |

Note the direction of the trade: the block cache is **not** a byte saving — it reads 270 MB against 205 MB packed
(and against 47 MB of dense full-attention at 4k). It replaces KVarN decode with unpacked-f16 cells (L-041) and
wins on kernel efficiency, not bandwidth; the roofline below reflects that.

Per-token pool bytes for the `kvarn_hi` recipe: slot0-2 `kvarn6:kvarn6` = 1664 B, slot3-4 `kvarn5` = 1408 B,
slot5-6 `kvarn5:kvarn4` = 1280 B, slot7 `kvarn4` = 1152 B ⇒ **11,520 B/token across the 8 full slots**; SWA
`f16:f16` = 8 heads × 128 dim × 2 planes × 2 B = 4096 B/token/layer. The cache line is the unpacked f16 cell
(2 planes × 8 heads × 4 tokens × 256 B = 16 KiB per 4-token block = 4096 B/token), i.e. the block cache
deliberately pays 2.8× the packed bytes to get f16-class decode.

**Note on n rows vs KV reads.** `attn3` runs one row per workgroup, so each row scans its own context; a layer's
KV is only read once across rows if it stays in the 128 MB IC between rows. At 4k the full-layer selected set is
4.4 MB (QSA) / 47 MB (dense) — shared. At 32k, dense full-layer is 377 MB > IC — not shared, so the dense 32k
number is 1×–4×. With QSA (production) every layer's selected set is ~4.4 MB — always shared.

### 1.3 Roofline result (Case A)

| configuration | bytes | @512 GB/s (spec) | @507 GB/s (measured stream) | per-slot tok/s | **4-slot aggregate** |
|---|---:|---:|---:|---:|---:|
| weights + QSA packed pool, 4k | 6535 MiB | **13.38 ms/step** | 13.51 ms | **74.7** | **299 tok/s** |
| weights + QSA packed pool, 32k | 6549 MiB | 13.41 ms/step | 13.54 ms | 74.6 | 298 tok/s |
| weights + QSA + 256 MiB block cache, 4k (production) | 6597 MiB | **13.51 ms/step** | 13.64 ms | **74.0** | **296 tok/s** |
| weights + QSA + block cache, 32k (production) | 6611 MiB | 13.54 ms/step | 13.67 ms | 73.9 | 295 tok/s |
| weights + dense attention (no `--qsa`), 4k | 6544 MiB | 13.40 ms/step | 13.53 ms | 74.6 | 298 tok/s |
| weights + dense attention (no `--qsa`), 32k (rows share L2) | 6859 MiB | 14.05 ms/step | 14.19 ms | 71.2 | 285 tok/s |
| weights + dense attention (no `--qsa`), 32k (no row sharing) | 7939 MiB | 16.26 ms/step | 16.42 ms | 61.5 | 246 tok/s |

**Case A roofline headline: 13.4 ms/step (13.5 ms for the shipped QSA + block-cache config) ⇒ 296–299 tok/s
aggregate over 4 slots, 74–75 tok/s per slot.** Depth is almost free with QSA: 4k and 32k differ by 0.03 ms.

Compute check (why this is a pure bandwidth problem at n=4): 9.8 GFLOP/row (MoE 6.1 + dense 2.75 + head 0.93) ⇒
39.2 GFLOP for 4 rows ⇒ 0.85 ms at 46.08 TFLOPS FP16, 0.61 ms at 64.2 TOPS dot4, ≈2.6 ms at the **measured**
~15 TFLOPS effective dot4 rate (1600 tok/s prefill × 9.6 GFLOP/token). Compute is 4–20 % of the 13.3 ms memory
time: never the binding constraint for n ≤ 8.

### 1.4 Measured reality vs roofline

| n | measured ms/step (depth 8k) | source | implied GB/s (weights only) | % of roofline |
|---:|---:|---|---:|---:|
| 1 | 13.4 (bench-depth; 11.8 at depth 0 per README) | LOG L-012 | 240 | 47 % |
| 2 | 22.06 | L-019b | 201 | 39 % |
| 4 | **24.96** | L-019b (grouped `mmv7_moe`, waves=4) | **266** | **52 %** |
| 8 | 31.94 | L-019b | 322 | 63 % |

⇒ **measured 4-slot aggregate = 160 tok/s**, i.e. 53 % of the ~300 tok/s roofline. That gap, not the roofline, is
the honest optimisation target for Case A.

Where the gap lives (only the pieces the repo measured per kernel):

* MoE expert GEMMs *are* at the roofline: `mmv7_moe` at n=8 w4 = gate_up 6.29 + down 3.62 + `moe_route` 0.52 =
  10.43 ms for 33 % of the step [MEASURED, profiled run]. (The implied 823 GB/s on that pass is above DRAM;
  it is IC-assisted intra-dispatch reuse or a lower distinct-expert count in that synthetic bench — treat the
  split as an upper bound on expert time, not a bandwidth datum.)
* The dense half is far off its own roofline. At n=1 [MEASURED, L-002]: `moe_gate_up` 2.17, `router` 1.29,
  `controls` 1.38, `conv` 0.80, `mix_a+mix_b` 0.98, `attn3` 0.36; at depth 0 [L-025] `q` 1.98 ms for 266 MiB =
  **141 GB/s**, `o` 1.00 (336 GB/s) and `ffn_gate_inp` at **77.5 GB/s** (54 MiB, latency-bound 15 µs × 48).
  Total non-MoE 11.0–11.6 ms against a byte roofline of ~2050 MiB = 4.0 ms.
* Fixed dispatch cost: LOG L-005 counted **1,621 dispatches/token** and a 2.2 ms gap between kernel sum and
  step time (≈1.3 µs/dispatch). At n=4 the count is similar while the bytes barely move ⇒ the fixed share grows.
  This is the mechanism behind the bad `n → t` curve: 13.4 ms at n=1 → 25.0 ms at n=4 while bytes only double.
* One concrete, already-implemented lever is switched **off**: `mix32` (`CHERRY_MIX32=1`, default off,
  `engine.rs:533,3711`) turns the wave64 mix grid `(n, 9)` = 36 WGs for n=4 (45 % of 80 CUs) into
  `(72, n)` = 288 WGs. The mix pair is ~1.0 ms/step of the step.
* `mix_conv_fuse` is gated to `n == 1 || spec == 2 && runs1` (`engine.rs:4250`), so a normal 4-slot batch (4 runs
  of 1 row) pays **two separate `conv` dispatches per post-conv per visit** instead of the deferred fused mix —
  ~96 extra dispatches/step, although every run has exactly one row (`i == 0` for all rows, the condition the
  mode-2 commit actually needs).

---

## 2. Case B — 4 slots with batched DFlash-2 speculation (n = 4·(W+1))

### 2.1 Physics

A batched verify runs `n = 4(W+1)` rows in one forward. Weight bytes = the same law with `U(n)`; attention
changes family at n ≥ 16 (`K::pf()`, `gemm_min() = 16`):

* **n ≥ 16 ⇒ `pf()`** ⇒ `attn_pf` (21-row tiles, so n=32 reads the context twice) and `gemm_moe`
  (64-token items ⇒ exactly one weight read per distinct expert, i.e. **dedup for free**).
* The apparent byte waste of "n·8 pairs at n≥16" does **not** happen: `moe_route` emits one item per
  (expert, ≤64 tokens), so bytes = `U(n)`, not `n·8`.

Roofline (weights only, 512 GB/s — attention excluded on every row so the ratios stay like-for-like), plus the
measured anchors.

| W | n | E[U] | expert MiB | total MiB | **ms @512** | ms @507 | agg tok/s at A=W+1 (perfect) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| – | 4 | 29.12 | 4510.6 | 6338.8 | **12.98** | 13.11 | 308 (A=1) |
| 1 | 8 | 51.62 | 7994.9 | 9823.2 | **20.12** | 20.32 | 398 (A=2) |
| 3 | 16 | 82.42 | 12765.7 | 14593.9 | **29.89** | 30.18 | 535 (A=4) |
| 5 | 24 | 100.80 | 15612.5 | 17440.7 | **35.72** | 36.07 | 448 (A=6) |
| 7 | 32 | 111.77 | 17311.2 | 19139.4 | **39.20** | 39.58 | 408 (A=8) |

Compute for the same rows (9.8 GFLOP/row: MoE 6.1 + dense 2.75 + head 0.93), at the three rates that matter:

| n | GFLOP | @64.2 TOPS dot4 (theoretical) | @46.08 TFLOPS FP16 | @15 TFLOPS effective (measured prefill) |
|---:|---:|---:|---:|---:|
| 4 | 39 | 0.61 ms | 0.85 ms | 2.6 ms |
| 8 | 78 | 1.22 ms | 1.70 ms | 5.2 ms |
| 16 | 157 | 2.44 ms | 3.40 ms | 10.5 ms |
| 24 | 235 | 3.66 ms | 5.11 ms | 15.7 ms |
| 32 | 314 | 4.89 ms | 6.81 ms | 20.9 ms |

At n ≤ 16 compute is 20–35 % of the memory time (harmless). **At n=32 compute is 53 % of it**, so the n≥16 path is
no longer purely bandwidth-bound: a prefill-family kernel that reaches only 15 TFLOPS leaves ~21 ms of ALU under a
39 ms memory shadow, which is exactly why O1's row-exact kernel (more tokens per weight read, less tile waste)
matters more than raw bandwidth there.

KV adder at depth (`attn_pf` 21-row tiles, dense full-attention scan): the ms column above is weights only.
Add +0.43 GB (2 tiles × 205 MiB) at 4k and +1.09 GB at 32k for n = 24/32; +0.21 GB / +0.55 GB for n = 16
(1 tile); +0.13 GB / +0.15 GB for n = 8 (QSA-capable decode family, block cache). That is +2–6 % at 4k and
+1–6 % at 32k: n=32 at 32k is **41.3 ms** not 39.2, so the W=7 aggregate at 32k is ~285 tok/s rather than 296.

### 2.2 Break-even acceptance and optimal W

Define `A` = tokens advanced per slot per verify step (accepted drafts + 1 bonus), `A ≤ W+1`.
Throughput = `4A / t(n)`. Versus Case A (`4 / t(4)`):

$$A^{*}(W)=\frac{t(4(W+1))}{t(4)}$$

| W | n | **A\* roofline** | **A\* measured-model** | A\* if n≥16 marginal BW is 300 GB/s [INFERENCE] |
|---:|---:|---:|---:|---:|
| 1 | 8 | **1.55** | **1.28** | 1.28 |
| 3 | 16 | **2.30** | **1.66** | 1.96 |
| 5 | 24 | **2.75** | **1.89** | 2.44 |
| 7 | 32 | **3.02** | **2.03** | 2.79 |

"measured-model" = `t(4)=24.96 ms` measured, then marginal expert bytes at the **measured marginal rate of the
n=4→n=8 step, 523 GB/s** (`Δbytes 3485 MiB / Δt 6.98 ms`), giving `t = {8: 31.9, 16: 41.5, 24: 47.2, 32: 50.6}` ms;
plus 0.7 ms for one batched drafter round (346 MiB draft weights amortised over ≤8 draft rows). Both endpoints come
from the same profiled run, so the differential cancels most profiler inflation; and 523 GB/s is *conservative*
versus that run's own MoE kernel split (7995 MiB in 9.91 ms = 845 GB/s), i.e. the step's non-MoE terms are being
charged to the marginal expert bytes here. The pessimistic row of the table instead assumes the n≥16`gemm_moe`
path only reaches 300 GB/s marginal.

### 2.3 DFlash-2 acceptance is the deciding number

From the repo's own live and spec-check data [MEASURED]:

* W=3 greedy, 40.2 % of 3 drafts accepted ⇒ `A(3) = 1 + 1.21 = 2.2` at 34.4 ms ⇒ 64 tok/s round-rate;
  W=7 (n=8 verify, 36.4 ms) ⇒ `A(7) ≈ 3.7` (2.7/7 = 39 % per draft).
* Both fit a flat ~40 % per-draft acceptance: `A(W) ≈ 1 + 0.40·W` ⇒ **A(1)=1.4, A(3)=2.2, A(5)=3.0, A(7)=3.8**.
* Live end-to-end: 101.8 tok/s mean with `--draft-max 7` + adaptive 0.45 vs 84.8 non-spec solo (+20 %).

Predicted 4-slot aggregate (4·A/t, draft round folded in):

| W | n | t meas-model (ms) | A ≈ 1+0.4W | **measured-model tok/s** | roofline tok/s |
|---:|---:|---:|---:|---:|---:|
| – | 4 | 24.96 | 1.0 | **160** (baseline) | 308 (296 with attention) |
| 1 | 8 | 32.64 | 1.4 | 172 (+7 %) | 278 |
| 3 | 16 | 42.21 | 2.2 | **208 (+30 %)** | 294 |
| 5 | 24 | 47.92 | 3.0 | **250 (+56 %)** | 336 |
| 7 | 32 | 51.32 | 3.8 | **296 (+85 %)** | 388 |

**Answer to "does batched speculation beat non-speculative n=4, and at what W?"**

* **Yes, for W ≥ 3, and W = 7 (n = 32) is optimal** under both the roofline and the measured-calibrated model, *if*
  the ~40 %/draft acceptance carries over to four independent sequences (it should — the slots are independent,
  so acceptance is a per-slot statistic).
* **W = 1 is not worth it**: it needs `A ≥ 1.28–1.55` and delivers ~1.4; upside is 7 % measured / −10 % roofline.
  It only pays if you fix the n=8 path's efficiency (it is the worst point on the measured curve: 63 % of
  roofline at 31.94 ms).
* W = 3 is the "safe" choice: +30 % measured / −5 % roofline; W = 7 has the best ceiling but is the most exposed
  to the n ≥ 16 prefill-family cliff (§3, C1) and to adaptive-width padding.
* **Crossover form:** speculation wins iff `A > t(n)/t(4)`. Improving Case A's own kernels raises that bar — a
  4-slot tick at 75 % of roofline (17.3 ms) demands `A ≥ 1.84 / 2.40 / 2.73 / 2.93`, which is at/above DFlash-2's
  measured 1.4/2.2/3.0/3.8 for W=1/3/5/7. In other words: **kernel work on the shared paths partly cannibalises
  the speculation win** — they are not additive.

### 2.4 Three engineering facts that bound Case B

1. **Batched multi-slot speculation does not exist today.** `src/serve.rs:505-560` runs `spec_round` for
   `active[0]` only; a speculate-enabled job holds the GPU for its round (draft → verify → accept/rewind), and
   other slots wait. Everything in §2.3 assumes a verify that batches 4 slots' candidate rows into one forward,
   which is a new scheduler path, not a kernel change.
2. **Adaptive width must be padded.** `CHERRY_ADAPTIVE_W=0.45` picks a per-slot width in [1..7]; a single verify
   must use `max W` across the batch, so rows for the narrower slots are wasted ALU/L2 but *not* extra weight
   bytes (`U(n)` saturates). Expect the effective `n` to sit near `4·(E[max W]+1)`; with per-slot
   `W ∈ {2..7}` that is ~n=29 instead of `4·(E[A])`. That costs ~5–8 % of the numbers above, not more.
3. Also note `spec_rows_cap(pos0)` / KVarN seal-tile straddle (`serve.rs:508-530`) can shrink a round's width at
   depth; and `--slots 4` is required (README's shipped command uses `--slots 2`), which doubles KV pool pressure
   at 256k ctx on a 16 GiB card.

---

## 3. Kernel-level bottleneck audit (dispatch thresholds around n = 4, 8, 16, 32)

`gemm_min() = 16` (`engine.rs:1039`) is the single most consequential constant: `K::pf() = n ≥ 16 || multi`
(`2553`), and `multi` is forced **false** for verify (`6533`), so a verify batch switches to the *prefill* kernel
family exactly at n=16.

| # | stage | gate (line) | n=4 | n=8 | n=9..15 | n=16 | n=24/32 |
|---|---|---|---|---|---|---|---|
| C1 | all stages | `K::pf()` `2553` | decode | decode | decode | **prefill** | prefill |
| C2 | dense proj | `pf_gemm_route` `865` | dot4 GEMV | dot4 GEMV | **mmv7 nb=16** | `gemm_mmq` | `gemm_mmq` |
| C3 | dense dot4 | `(1..=8).contains(&n)` `2744` | ✓ Q8_1 dot4 | ✓ | **✗ cliff** | ✗ | ✗ |
| C4 | dense verify row split | `chunk = 16`, nb exact `2826,4141` | nb=4 | nb=8 | nb=exact | nb=16 | nb=32 |
| C5 | MoE gate_up | `grouped` `5047`, `soa_gu` `5060` | `mmv7_moe` w4 | `mmv7_moe` w4 | `mmv7_moe` w4 | `gemm_moe` TN=64 | `gemm_moe` TN=64 |
| C6 | MoE down | `grouped`/`g_dn` `5047,5304` | `mmv7_moe` | `mmv7_moe` | `mmv7_moe` | `gemm_moe` | `gemm_moe` |
| C7 | down dedup on verify | `dedup … (2..=8)` `5056` | ✓ (down only) | ✓ (down only) | **✗** | implicit | implicit |
| C8 | verify MoE grouping | `spec != 2` `5047` | **✗ ungrouped at spec=2** | ✗ | **✗ + no dedup** | (prefill) | (prefill) |
| C9 | verify prefill fusions | `spec != 2` `3329,5845` | – | – | – | **✗ gu_q8, TK=64 down** | ✗ |
| C10 | attention family | `pf_visit` `3927,5998` | `attn3` | `attn3` | `attn3` | **`attn_pf`** | `attn_pf` |
| C11 | QSA chain (score/select/gather) | `!pf && n ≤ SPARSE_ROWS(8)` `4445,4629` | ✓ | ✓ | **✗ dense scan** | ✗ | ✗ |
| C12 | QSA union / union8 | `n ≤ 8` `4719,6570` | ✓ | ✓ | ✗ | ✗ | ✗ |
| C13 | `attn3` KMAX sizing | `debug_assert n ≤ 16` `4900` | ✓ | ✓ | ✓ | – | – |
| C14 | mix wave32 | opt-in, `n ≤ 16` `533,3711` | **off (36 WGs)** | off | off | off/off | **off** |
| C15 | conv mode | `n ≤ CTL_GROUP_ROWS(64)` `4361` | mode 2 | mode 2 | mode 2 | mode 2 | mode 2 |
| C16 | conv deferred fuse | `n ≤ 8 && (n==1 \|\| spec==2&&runs1)` `4250` | **✗** | ✗ | ✗ | ✗ | ✗ |
| C17 | ctrl `ks8`+`ctrl_post_w4` | `1..=16 && !pf` `5390` | ✓ | ✓ | ✓ | **✗ (pf@16)** | ✗ |
| C18 | ctrl 3-control group | `n ≤ 64` `5354` | ✓ | ✓ | ✓ | ✓ | ✓ |
| C19 | router | default `mmv`+`router` (`router_fused`/`gemv1` opt-in, `5858,5865`) | 2 disp | 2 disp | 2 disp | `router_mrow` (`5058`) | `router_mrow` |
| C20 | router_dedup | `2..=8 && !grouped` `5056` | ✗ | ✗ | ✗ | ✗ | ✗ |
| C21 | LM head | `mmv_l → gemm` at pf | `mmv7/dot4` | dot4 | mmv7 | `gemm_mmq` | `gemm_mmq` |
| C22 | output rows | `NOUT = 64` `1150` | 4 | 8 | ≤15 | 16 | 32 (64 = 8 slots max) |

### Cliffs, ranked by cost

**C1/C2/C5 — the n ≥ 16 family switch (biggest).** At n=16 the whole step changes kernel family at once, although
each family has an independent switch. At 16–32 rows the prefill variants are poor fits: `gemm_mmq`'s dense tile is
128 rows × 64 tokens (so a 16-32-token batch uses 25–50 % of TN), `gemm_moe`'s item is one expert × ≤64 tokens
with 36 row-tiles per item, and `attn_pf` uses 21-row tiles (n=24/32 ⇒ 2 context scans). Byte-wise it is correct
(dedup is implicit); ALU/tile-wise it throws away most of the tile. **Cost [INFERENCE]: 25–40 % of the n≥16 step**
versus a decode-shaped kernel at the same row count; this is the single reason a wide-W batched verify is a bet.

**C3 + C2 — dense cliff at n=9.** The Q8_1 `v_dot4` GEMV family is hard-gated to `n ≤ 8` for no architectural
reason (the kernel takes `NB` as a spec constant and its grid is `rows/(RPW·WAVES)`); above 8 rows dense falls to
`mmv7` at nb=16, then to `gemm_mmq` at 16. The measured cost of the *first* step is 12 % (the Q5_K head runs
433 GB/s at nb4 vs 492 for mmv6, kernel-kb `membw_and_matvec_baseline`); the nb=16/`gemm_mmq` step at 16–32 rows is
unmeasured [INFERENCE: another 20–40 %]. That is an efficiency hole exactly in the 9–15 band that 2–3 concurrent
slots × W=2..4 would land in.

**C8 + C7 — the 9–15 "no dedup, no grouping" hole.** Verify (`spec=2`) is unconditionally excluded from the grouped
MoE path (`5047`) *and* from `router_dedup` (`5056` needs `!grouped && 2..=8`). So a 9–15-row verify reads
`n·8` expert weights with zero dedup: at n=12 that is 96 reads vs `U(12)=69` ⇒ **+39 % expert bytes** on top of
the C2 dense hole. The L-012 reason is real (grouped sums change bit-identity vs solo), but it is a *summation
order* constraint, not a "must re-read bytes" constraint — see O2.

**C11 — QSA chain dies at n=9.** `qsa_chain` requires `n ≤ SPARSE_ROWS(8)` (`4445`) even though the decode
attention path itself runs to n≤16 (`attn3` KMAX assert) and n=8 is the current ceiling for the 8-row union.
Consequence: a 9–15-row batch at depth runs **dense `attn3` over the whole context, one row per workgroup**
(no cross-row KV sharing): at 32k that is 12 × 377 MB ≈ 4.5 GB of full-layer KV traffic (≈9 ms) versus ~52 MB
with the QSA chain (the 168 MB of SWA rings is paid either way). This is the second-largest cliff and it is
invisible at shallow depth.

**C17 — ctrl `ks8` is dead exactly at n=16.** `(1..=16).contains(&k.n) && !k.pf()`; since `pf()` is true at
n=16, the wave-rich `ctrl_down_ks8`+`ctrl_post_w4` pair (1.54× at n=4 [MEASURED]) is disabled precisely at the
first row count where the batch is big. Off-by-one against the 16 degenerate/regular boundary.

**C14/C16 — decode-side quality-of-life left off.** `mix32` (grid (72, n) instead of (n, 9)) is a boot toggle that
is off by default; `mix_conv_fuse` refuses a normal multi-slot batch because it requires `runs1` (one run) while
the actual requirement is "every run has 1 row" (i.e. `i == 0` for all rows), which is trivially true for slot
decode. Together they cost ~1.3 ms of the ~25 ms n=4 step and ~130 dispatches/step.

**C15/C18 — not cliffs.** Conv mode 2 holds to n=64 and the 3-control grouped stage holds to n=64; the premise in
the brief (mode 2 / ctrl at n≤16) does not match the code — the 16 constant governs `ks8`, not the grouping.

**C9 — verify gives up prefill's own fusions.** At n≥16 a verify (`spec=2`) disables `gemm_mmq_gu_q8` (fused
gate_up→SiTU→Q8_1) and the TK=64 down tile. Both are documented as bit-identical arms; the `spec != 2` exclusion
looks defensive rather than required, and it applies exactly to the Case B path.

**C19 — router is latency-bound, unchanged at every n.** `ffn_gate_inp` F32 128×2304 = 1.125 MiB at 77.5 GB/s
(15 µs) × 48 visits = 0.72 ms/step, 2.9 % of the n=4 step; the only fixes measured were neutral-to-negative
(`router_fused` +1.4 ms), so quantization is the remaining lever.

**C21 — head is 304 MiB/step at 490 GB/s = 0.65 ms** and is *amortised* over rows: it is 4.8 % of Case A and
1.6 % of the n=32 step. Leave it alone.

**Ops, not kernel:** the shipped serve command is `--slots 2`; a 4-slot premise needs `--slots 4`
(+ `--state-slots`, host pages, and 4 resident KV slots at 12.85/16.37 GiB today).

---

## 4. Concrete work to approach the 4-slot roofline

Ordered by expected effect per unit of risk. Targets are ms/step at n=4 and aggregate tok/s on 4 slots, measured
against today's 24.96 ms / 160 tok/s.

**O1 — "verify family" between decode and prefill (fixes C1/C2/C5/C9).**
Keep the decode kernels up to n=32 instead of switching the whole family at 16:
* extend the dot4 GEMV gate to `n ≤ 32` (C3) — the shader only needs a larger `NB` bucket;
* run `mmv7_moe`-style grouped expert GEMV with an item list that admits up to 32 rows per expert (the list format
  already carries `(expert, offset, count)`; `MOE7_ROWS = 8` at `engine.rs:1584` is the only cap — and at n>8 it
  currently splits an expert with >8 pairs into two items, re-reading its weights);
* keep `attn_pf` only for attention (its 21-row tile is the right shape) — dense dot4 for the projections,
  `mix_a_conv`/mode-2 conv, `ctrl` `ks8`, `router_mrow` for n ≥ 16.
* re-enable `gemm_mmq_gu_q8` and the TK=64 down tile for `spec=2` where the CB is recorded from the same arm.
Target: n=16 from 41.5 → **33–35 ms**, n=32 from 50.6 → **41–44 ms** (i.e. the realised marginal rate from
523 GB/s back toward 420–470 GB/s and no 64-token tile waste). At W=7 that is **296 → ~350 tok/s**.

**O2 — expert-staged multi-row MoE GEMV (fixes C7/C8 without breaking L-012).**
One workgroup per (expert, weight tile): stage the expert's weight tile once in LDS, then loop that expert's
`count ≤ 32` (row, pair) entries accumulating each row into *its own* accumulator, in ascending superblock order.
Per-row accumulation order is then byte-identical to the solo per-row kernel by construction (same argument as
L-025's sorted stream), so verify bit-identity survives; weight bytes drop from `n·8` to `U(n)` reads.
* n=9..15: −28 % expert bytes at n=12 (96 → 69 reads).
* n=2..8 spec verify: −9.9 % (n=4) / −24 % (n=8) expert bytes versus today's ungrouped `mmv_moe`.
* n≥16: replaces `gemm_moe`'s 64-token tiles with a row-exact body.
Target: −2.5 ms at n=8 verify, −3.5 ms at n=12, and it is the enabling kernel for O1's n≥16 story.

**O3 — lift the QSA chain to n ≤ 16 (fixes C11).**
`SPARSE_ROWS` is the shared constant for `sel`, the union bitmaps and the `attn3` QSA branch; the rings are
already sized `8 × kblk` and the 8-row union would become a 16-row union (bitmap 16 × 2048 blocks). Cost: a
wider `sel`/`req` ring and a `qsa_score` grid `(nx, n)`. Target: **−4.5 ms at n=12/32k** (dense 12-row scan →
QSA gather), zero at 4k. Note it also restores QSA for any 4-slot W=2 style batch (n=12) that is not on a 4-row
grid.

**O4 — turn on the already-built decode-side pair (fixes C14/C16).**
`CHERRY_MIX32=1` for `spec == 0` (bit-identical only at row-count granularity, so decode-only; verify keeps
wave64) and relax `mix_conv_fuse` to "every run has 1 row" instead of `runs1`. Target: **−0.8…−1.3 ms** at n=4
(≈ −5 %), ~120 fewer dispatches.

**O5 — quantize the loop-control weights (3.4 % of Case A bytes, 7 % at n=1).**
`loop_*_ctrl_{down,gain,forget}` are F32 (216.84 MiB/step). Q8_0 or BF16 at load time (the same repack machinery
as `CHERRY_GATE_UP_SOA`) cuts that to 54–108 MiB. The ctrl kernels are already split-K/`ks8`; a Q8_0 reader is a
small variant of `mmv6`. Target: **−0.3 ms** at n=4, −0.7 ms at n=8 (also helps every verify shape).

**O6 — fix the n=16 `ks8` off-by-one (C17)** and the router (C19: BF16/Q8_0 `ffn_gate_inp`, 54 → 14 MiB/step,
latency 15 µs → ~12 µs). Target: −0.2 ms and −0.3 ms respectively.

**O7 — batched multi-slot spec round (§2.4).** Scheduler work in `src/serve.rs`: collect every speculate-eligible
slot in the tick, draft all of them (the DFlash-2 drafter natively runs 8 rows), pad to `max W`, verify once with
`spec=2`, then per-slot accept/rewind. Without this, Case B is unreachable no matter how good the kernels get.

**Combined realistic target for Case A:** 24.96 → **20–21 ms** (O4 + O5 + O6 + dispatch reduction from O2 at the
dense-heavy visits) ⇒ **190–200 tok/s** aggregate, ~65–70 % of roofline. Reaching the roofline itself
(13.4–13.5 ms / 296–299 tok/s) requires the dense-half rewrite (per-dispatch efficiency from 141–266 GB/s to
~440 GB/s at 48 small tensors), which is a different, larger project than the MoE work.

---

## 5. Risks, uncertainties and doc/code mismatches found

1. **n≥16 is unmeasured.** `gemm_mmq`/`gemm_moe` at 16–32 token rows has no benchmark in the repo; all Case B
   n≥16 numbers are [INFERENCE] from the 523 GB/s marginal rate. The W=7 recommendation is conditional on O1.
   The pessimistic band (300 GB/s marginal) still gives 218 tok/s at W=7, i.e. +36 % over Case A.
2. **`CHERRY_GATE_UP_SOA` default disagrees between README/LOG and code.** README table and LOG L-042 say
   default `1`; `model.rs:176-181` uses `is_ok_and(|v| v == "1")`, i.e. **default OFF** (and its own doc comment
   says "Default OFF (CHERRY_GATE_UP_SOA=1 opts in)"). This is not cosmetic: with SoA on, `soa_gu` is true and
   the grouped gate_up arm is disabled (`g_gu = grouped && !soa_gu`, `5056`), so gate_up falls back to per-row
   `mmv_moe` reading `n·8` pair weights (64 reads at n=8 vs `U(8)=51.6`, i.e. +24 %) while `moe_route_dec` still
   runs for the down projection. The deployed behaviour depends on which document the operator trusted.
3. **`pf_moe_down_opt` doc says "strict opt-in, default 0"** (`engine.rs:692-696`) but the code is
   `cfg01_default(name, true)` ⇒ default **ON**. Same class of mismatch for `CHERRY_DENSE_Q8_REGX`
   (`engine.rs:715-718`: doc "default 0 until the paired A/B", code `cfg01_default(..., true)`).
4. **L-019b's kernel split implies 823 GB/s on the expert pass at n=8**, above the 507 GB/s stream ceiling.
   Either that synthetic bench had fewer distinct experts than `U(8)=51.6` or the pass is IC-assisted within the
   dispatch. Cite the *total* ms/step from that table (which I do), not its per-kernel bandwidth.
5. **`--slots`/VRAM**: 4 concurrent slots at 262k ctx on 16 GiB requires `--ram-kv` + host pages and
   `--slots 4`; today's shipped config is 2 slots at 12.85/16.37 GiB. A 4-slot projection that ignores this is
   not deployable.
6. **Bit-identity contract**: every optimisation proposed above preserves per-row dot order by construction
   (O2) or is decode-only (O4). Anything that changes the summation order in verify (e.g. naively enabling the
   grouped path for `spec=2`) reproduces the L-012 near-tie argmax flips and invalidates spec-check.

---

## 6. Bottom line

* **Case A roofline: 13.4–13.5 ms/step ⇒ 296–299 tok/s aggregate (4 slots), 74–75 tok/s per slot.** The weights
  are 6.65 GB/step, of which 71 % is expert weights; KV is 270–285 MB *because* the 40 SWA rings alone are 168 MB —
  QSA is what keeps the 8 full layers at 37 MB (4k) / 52 MB (32k) instead of 47 MB / 377 MB.
* **Measured Case A: 24.96 ms ⇒ 160 tok/s (53 % of roofline).** The expert GEMMs are at the roofline; the dense
  half (48 small GEMVs at 141–266 GB/s, ~1,600 dispatches/step, `mix32` and conv fusion left off) is where the
  11 ms lives.
* **Case B: speculation only pays above A\* = 1.28/1.66/1.89/2.03 tokens per slot per step (measured-model) or
  1.55/2.30/2.75/3.02 (roofline) for W = 1/3/5/7.** DFlash-2's measured ~40 %/draft gives
  A ≈ 1.4/2.2/3.0/3.8, so **W=1 is a wash, W=3 is +30 %, W=5 is +56 %, W=7 is +85 % (296 tok/s) — optimum at
  W=7**, contingent on the n≥16 verify path being fixed (O1) and a batched spec scheduler existing (O7).
* **The three cliffs to remove:** (1) the all-or-nothing prefill switch at n=16, (2) the dot4/QSA/dedup triple
  dead-zone at n=9..15 (39 % extra expert bytes, no QSA chain, `attn3` dense scan), (3) the decode-side quality
  switches left off (`mix32`, conv fusion, `ks8` at exactly n=16).
