# Prefill audit — Attention / KV / RoPE on CHERRY (gfx1030)

Read-only audit. No repo file changed, no GPU binary run. Every number below is either (a) read out of the
source, (b) derived arithmetically from the constants in the source, or (c) marked **[estimate]**.
Baseline: commit `680e8c0`, n=2048 chunk, 1658 tok/s, 1182 ms GPU, attention block 182.9 ms (15.5 %).

Files read in full: `attn_pf.comp`, `attn_merge.comp`, `qkvr.comp`, `kvq.comp`, `qsa_k.comp`, `reltab.comp`,
`conv_kv_fused.comp`, `kv.glsl`, `common.glsl`, `attn3.comp` (decode reference), the attn-prep / attn-dispatch /
`write_tick` regions of `engine/src/engine.rs` (3330-3430, 3560-3745, 3960-4185), `attn_chunk`/`PART_BYTES`
(384-388, 700-731), `conv_kv_fuse_arm` (280-296), `model.rs` hparams, `kernel-kb/deadends.md`,
`kernel-kb/index.md`, `kernel-kb/hardware/gfx1030/*`, and the attn_pf / attn_merge records.

---

## 0. Two corrections to the framing (read first)

**(a) The 19 % denominator is wrong, the 38-41 % one is right.** attn_pf issues FP32 `v_fma_f32` only. The card's
f32 FMA peak is 23.04 TFLOPS (5120 lanes × 2 × 2.25 GHz); 46.1 TFLOPS exists **only** through packed
`v_pk_fma_f16` / `v_dot2_f32_f16`, and ACO provably will not emit either from GLSL f16 vectors
(`deadends.md` 2026-11-28, `RADV_DEBUG=shaderstats`: 0 `v_dot2_f32_f16`, 0 `v_pk_fma_f16`). So the kernel is at
**≈ 41 % of the pipe it actually uses**, not 19 % of a pipe it cannot reach. Any plan that targets "95 % of 46.1"
through f16 math is chasing a compiler dead end; the reachable ceilings are 23.04 TFLOPS (f32) or 92.2 TOPS (int8
`v_dot4_i32_i8`), and the int8 pipe is the only one that is both reachable and 4× wider.

**(b) "rel" is not `reltab`.** Prefill does **not** dispatch `reltab` (`engine.rs:3713`, `if !pf { dispatch }`).
`"rel"` is the label of the **R projection GEMM** (`engine.rs:3539`, `proj(attn_rel.weight, …, "rel")`, 3072→384).
It is a GEMM, not an attention-prep kernel.

**One inventory fact everything below depends on:** a forward is **48 attention slot-visits** = 8 full-attention +
40 sliding-window (`engine.rs:1607-1621`, `ensure!(nf == 8 && ns == 40)`), and **prefill always takes attn_pf** —
the `qattn`/attn_qsa arm is unreachable while `pf` is true (`engine.rs:3996-4034`). At depth 0 the SWA layers carry
**79 % of all query-key pairs** (40 layers × 1024 keys/row vs 8 layers × causal-avg 1024 keys/row); at depth they
stay constant while the full layers grow linearly.

---

## 1. Dispatch inventory and the traffic it actually moves (n = 2048, depth 0)

| kernel | dispatch / grid | WGs per forward | bytes it moves | measured |
|---|---|---|---|---|
| `attn_pf` | `(ceil(n/21), 8, gz)`; gz = 4 full / 1 SWA | 8·3136 + 40·784 = **56 448** | 4.94 GB of `part` stores + K/V reads | 103.04 ms |
| `attn_merge` | `(n, 24, 1)` | 48 · 49 152 = **2 359 296** | 4.83 GB read + 1.2 GB write + 1.2 GB gate | 39.22 ms |
| `qkvr` | `(n, 64, 1)`, 64 thr | 48 · 131 072 = **6 291 456** | ~90 MB/visit, in-place | 22.98 ms |
| `qsa_k` (QKB=1) | `(8, ceil(nb/2), 1)`, 256 thr | 8 · 4096 = **32 768** | 590 KB weights (L2) + 4×2304 f32 per block | 6.12 ms |
| `kvq` | `(n, 1, 1)`, 64 thr | 48 · 2048 = **98 304** | 1.2 GB (f32→f16 planes) | 3.84 ms |
| `conv_kv_fused` | `(16, n, 1)` | 48 · 32 768 = **1 572 864** | K/V + conv state | 3.54 ms |
| `"rel"` = R GEMM | dense GEMM 3072→384 | 48 | — | 3.70 ms |

Derivations (all from source constants):

* `attn_chunk` (`engine.rs:384-388`): `nch_max = 256 MiB / (n·8·392·4) = 10` at n=2048; `ck = max(maxkeys/10, min)`
  rounded up to 256. **Full** (`min = ckf_min() = 512`, `engine.rs:31`): ck = 512 → **nch = 4**. **SWA**
  (`min = 256`, `engine.rs:3359`): maxkeys_swa = 1024 → ck = 256 → **nch = 4**.
  ⇒ *every one of the 48 visits runs nch = 4 at n=2048*, so every visit pays a 4-way partial split.
* Partial slot = 392 f32 = 1568 B per (row, kv-head, chunk) (`attn_pf.comp:279`, `attn_merge.comp:35`).
  attn_pf writes `n · 8 · nch · 1568` = **102.8 MB per visit**, ×48 = **4.94 GB per forward** — and 3 of every 4
  slots are the *empty* `m=-1e30 / l=0 / acc=0` partials written by the zero-fill loop (`attn_pf.comp:287-292`).
* Total KV payload that the attention actually reads: 2048 × 48 × 8 × 128 × 2 (K,V) × 2 B ≈ **322 MB**. The
  partial plumbing is **15× the KV data itself**.

---

## 2. RDNA2 facts the analysis uses

| fact | value | source |
|---|---|---|
| CU | 64 shaders (2 SIMD32 × 32) → 1 f32 FMA/lane/clk | 23.04 TFLOPS @ 2.25 GHz |
| packed f16 | 2 MAC/lane/clk → 46.1 TFLOPS, **unreachable from GLSL on ACO** | deadends 2026-11-28 |
| `v_dot4_i32_i8` | 4 MAC/lane/clk → 92.2 TOPS, **reachable** (`gemm_mmq`, `dotPacked4x8EXT`) | README + `gpu.rs:242` |
| LDS | 128 B/clk **per CU** (32 banks × 4 B); a wave32 `LDS.128` = 512 B requested = 4 phases, reduced only by same-address multicast | — |
| transcendental (`v_exp_f32`) | ¼ rate → 8 lanes/clk/SIMD | — |
| VGPR file | 256/SIMD32 → a 128-VGPR thread gets **2 waves/SIMD = 8 waves/CU = exactly one 256-thread WG** | `attn_pf` shaderstats: VGPR 128, LDS 16 384 B, 0 spills (L-034 record) |
| LDS per CU | 64 KiB → the FP16=1 build (16 KiB) allows 3 WGs; the **VGPR cap allows 1** ⇒ occupancy is 8/16 waves, and every `barrier()` drains the whole CU | — |
| DRAM | 507 GB/s streaming (dword), 771 GB/s cached | `hardware/gfx1030/membw_and_matvec_baseline.md` |
| grid barrier / dispatch | ~50 µs for a 36-WG persistent barrier; per-dispatch cost is real, WGs must be fat enough | same file |

---

## 3. attn_pf: why 9.5 TFLOPS (= 41 % of the f32 pipe)

### 3.1 The FLOP counts, honestly

| bucket | pairs (q·k) | share |
|---|---|---|
| 8 full layers | 8 · Σ_{r<2048}(r+1) = 16.8 M | 21 % |
| 40 SWA layers | 40 · (Σ_{r<1024}(r+1) + 1024·1024) = 62.9 M | **79 %** |

× 24 heads × 128 dims × 2 (QK) × 2 (PV) = **979 GFLOP / 0.103 s = 9.5 TFLOPS = 41 % of 23.04**.
(The owner's 8.7 is the same number with a slightly different pair count; the ratio to 23.04 is 38 %.)
Pure FMA time would be **53.8 ms**; the kernel takes 103.04, so **49 ms is non-FMA**.

### 3.2 The instruction mix per (lane, key) — the actual bottleneck

Per lane per key (dim split = 4 lanes/query × 32 dims, `attn_pf.comp:236-248` and `:262-266`):

| op | count | pipe cycles |
|---|---|---|
| `LDS.128` for K (8 × `Ks[key][sl*9+e]`) | 8 | 8 × 4 = 32 |
| f32 FMA QK (8 vec4 dots = 8 mul + 24 fma) | 32 | 32 |
| `ds_bpermute` (`shuffleXor` 1, 2) | 2 | 8 |
| `LDS.128` for V | 8 | 32 |
| f32 FMA PV (8 vec4 fma) | 32 | 32 |
| `v_exp_f32` (÷4 rate, shared by 4 lanes) | 0.25 | 1 |
| mask/predicate/`sc[16]` bookkeeping | ~6 | 6 |

**LDS = 64 cycles, FMA = 64 cycles, other ≈ 15.** The kernel is exactly co-limited by LDS issue and f32 FMA, which
is what 41 % of peak looks like. Two amplifiers on top:

1. **LDS bytes per FMA is fixed at 4 B/FMA by the mapping.** Each K element is loaded once per lane and used by
   exactly one query, so `LDS_B/FMA = 4 / (queries sharing the accumulator in that lane) = 4`. The CU's budget is
   128 B/clk against 128 FMA/clk, i.e. **1 B/FMA is the break-even**; at 4 B/FMA the ceiling is 25 % if LDS were
   serialised, 50 % with perfect `LDS.128` phasing. **You cannot fix this with better tiling alone — you must
   either cut bytes/element or raise MACs/instruction.** That is precisely what int8 dot4 does (§6 R1).
2. **One WG per CU (VGPR 128).** With `barrier()` twice per 16-key block (`attn_pf.comp:123` and `:229`) and no
   second WG to fill the drain, each block pays a full-CU sync. At 65 blocks per SWA WG that is ~130 drains.
   Dropping to 2 WGs/CU needs ≤64 VGPRs, unreachable with `qv[8]+acc[8]+sc[16]+rq[4]`.

### 3.3 The K/V dequant, quantified (and why it is *not* the main cost)

Per key per kv-head, per tile (each key is decoded **once per 21-row tile**, `attn_pf.comp:145-215`):

* full/KVarN: 16 × (2 code dwords + 2 axis f16 + 4×16 B axis LDS) ≈ 130 B global + 512 B LDS + ~40 ALU per 8 dims
* SWA/f16: 16 × (1 uvec4 + 8 cvt) = 256 B global, no axes.

63 queries × 16 (QK+PV) FMA per key = 2016 FMA vs ~1280 ALU-equivalents of decode for K+V ⇒ decode is **~10-15 %**
of ALU. It matters mostly because it is *serial with* the FMA (it feeds the barrier). The 2.5× per-key cost ratio
between KVarN and f16 explains why the 21 %-of-pairs full layers take ~40 % of attn_pf.

The real dequant sin is **Br = 21 rows**: 98 tiles × 8 kv-heads re-read/re-decode the same key ~50× per layer.
But since decode is only 10-15 % of the work, enlarging Br is worth ~5-8 %, not 2× (see R8) — and `RT 21` is
welded to the 4-lanes-per-query × 3-heads mapping (`attn_pf.comp:25`, `:68-71`).

### 3.4 Things that are *not* the problem

* **Causal triangle:** `kh` is bounded by `pos_last+1` and per-key validity is predicated, so over-scan is ~20 keys
  of a 1024-key window (2 %). But note phase 1 computes the QK dot **unconditionally** (`:236-248`, deliberate:
  subgroup-uniform dots) — a fully-masked 16-key block still pays full QK. With `kb_hi = min(khi, …)` this is
  bounded to ≤1 block per tile. Not worth changing.
* **`exp2`:** the FA2 two-phase block softmax (`:252-270`) is correct and already optimal — 1 exp per key, one
  rescale per 16 keys. exp2 is ¼-rate but only 1 per (query,key) ⇒ ~1.3 ms total including the 4-lane redundancy.
* **GQA sharing:** the 3 query heads of a kv-head share the K/V staging correctly (one WG per (tile, g) covers all
  3). V re-reads per head are inherent (per-head probabilities), and they are served by 4-address multicast.
* **LDS bank conflicts:** `sidx(v4) = (v4>>3)*9 + (v4&7)` gives the 4 lane-slices a 4-bank offset — conflict-free.
  Do not "fix" this.

---

## 4. attn_merge: why 39.22 ms for 7.2 GB

Mechanism chain, each step measured or derived:

1. **2 359 296 workgroups per forward** (48 visits × 2048 rows × 24 heads, `attn_merge.comp:25`,
   `engine.rs:4174` `dispatch(..., (k.n, 24, 1))`). One WG per (row, *query head*) = 128 output floats.
2. **Per WG it does three dependent global-load waves** (max walk → `ce[]` → accumulator walk) and two
   `wg_max`/`wg_sum` reductions, each with a `barrier()` (`:74`, `:89`). LDS is `H[128]+cm[1024]+ce[1024]` = 8.7 KiB
   → 7 WGs/CU, so latency is only partly hidden; at chunks=4 the *work* per WG is 24 dwords per lane, i.e. the
   kernel is 100 % latency + launch, 0 % throughput.
3. **Traffic:** reads `nch · 128 · 4 B` per (row,head) = 4.83 GB/forward, plus 1.2 GB gate read and 1.2 GB `att` write.
   7.2 GB / 39.22 ms = **184 GB/s = 36 % of DRAM**. Both the byte count and the achieved bandwidth are wrong.
4. **nch = 4 is what makes it 4× too big** (§1). With nch=1 the same kernel moves 1.2 GB + 1.2 + 1.2 = 3.6 GB.
5. **A single-split visit can and should skip the chunk machinery entirely** — but only `engine.rs:4029` and
   `attn_merge.comp:34-35` disagree today, so nothing does. When `chunks == 1`, `M = max(0, m)`,
   `L = exp(-M) + l·exp(m-M)`, `A = acc` is *bit-identical* to the loop's ascending-c evaluation
   (`M` starts at the sink logit 0 and only maxes with `part.m`, `:35-36`), so the fast path is free of any
   numerical argument. It also deletes the `cm[1024]`/`ce[1024]` LDS arrays and both barriers.
6. **The Hadamard unrotation is 7 barrier-separated butterflies over `H[128]`** (`:107-117`) per (row,head) — 7
   more full-WG syncs for 128 floats. It only runs when `rot&4` (low-bit KV), i.e. always on the shipped recipe.

Verified: **39.22 ms = 2.36 M WGs × ~16.6 ns of amortised serial WG cost.** The kernel is launch- and
latency-bound, not bandwidth-bound; fixing only the byte count (R2) leaves most of it on the table, and fixing
only the WG shape (R3) leaves 4× the bytes. **They must be done together.**

---

## 5. The other five kernels

**`qkvr` — 22.98 ms, 6.29 M WGs of 64 threads** (`qkvr.comp:49-52`, grid `(n, 64, 1)`). Per WG: 2 f32 per lane,
one `wg_sum` (a cross-subgroup reduction with 2 barriers), 2 stores, plus 7 butterflies for the Hadamard, for
256 B-in/256 B-out. Bytes: ~90 MB per visit (q 50 MB r+w, k/v 34 MB r+w, r 6 MB) = 0.18 ms at 507 GB/s vs the
0.479 ms measured ⇒ **2.6× off roofline, entirely WG-granularity and barrier cost**. Three independent defects:
(a) 64 WGs per row for 64 threads each; (b) on prefill the K and V arms read+write exactly the rows `kvq` reads
5 µs later; (c) the 3 Q/K/V Hadamard butterflies + `wg_sum` serialise a wave that has only 2 VGPRs of payload.
Note `conv_kv_fused` **already contains a bit-exact copy of the K-clip + `fwht` and the V-rmsnorm + `fwht`**
(`conv_kv_fused.comp:110-136`), and `conv_kv_fuse_arm` refuses it on prefill (`engine.rs:290`: `!k.pf()`).

**`kvq` — 3.84 ms.** 98 304 WGs, 1.2 GB at 315 GB/s. It re-quantizes every prefill K/V row to f16 batch planes
(`fmt 7`, exact) whose only readers are (i) `attn_pf`'s staging, which immediately **dequantizes them back to f32**,
and (ii) `kv_commit`. On the prefill path the f32 source (`b.k`/`b.v`, already clipped/rotated by qkvr) is sitting
right there. Pure round trip.

**`qsa_k` QKB=1 — 6.12 ms, 32 768 WGs.** The inner loop (`qsa_k.comp:159-176`) runs **1152 iterations per lane**,
each with 6 global loads: 2 dwords of `wk` and **4 scalar f32 loads of the 4 source rows**, and every one of the
128 lanes per block redundantly recomputes the same 4-row mean `m0/m1` (`(a+b+c+d)*0.25`). Arithmetic: 2048 rows ×
128 dims × 2304 = 0.60 GMAC per layer-visit; 6.12 ms over 8 visits = 1.6 TFLOPS-equivalent, i.e. it is
instruction-bound by the 4 redundant loads and the serial 1152-deep loop.

**`"rel"` R GEMM — 3.70 ms.** 2048 × 384 × 2304 = 1.81 GMAC per visit; if it runs on all 48 visits that is
87 GMAC / 3.7 ms = 23.5 GMAC/s = **51 % of the int8 dot4 peak** — a healthy GEMM, no attention-side defect. Its
*output* (16 dims × 24 heads per row, 3 MB/visit) is exactly the vector the relative-bias term consumes, which is
what R7 attacks. (Cross-check with the GEMM audit before touching it.)

**`conv_kv_fused` — 3.54 ms.** 1.57 M WGs, 16 per row (2 streams × 8 head-tiles). Fine; it is the vehicle for R4.

---

## 6. Ranked proposals

Ranking is ROI = (ms saved at n=2048) / (implementation + validation risk). Sizes are **[estimate]** unless the
byte count is exact. Detail per proposal: files/lines → root cause → mechanism → saving → risk → decode safety.

---

### R1 — attn_pf: do QK and PV on the int8 dot4 pipe, straight from the KV codes
**ROI 1st by ceiling, 2nd by effort. 103 → ~40 ms at n=2048; ~405 → ~140 ms per 2048-token chunk at 16k.**

* **Files:** `attn_pf.comp:145-215` (staging), `:231-270` (QK/PV), `:31-66` (LDS), `engine.rs:3992-3994`
  (spec word / pipe), `kv.glsl:—` (`kvn_codes_row`/`kvn_codes_q_row`, `kvn_apply8`). New spec bit, default 0.
* **Root cause:** 4 B of LDS per FMA and 1 MAC per FMA slot, on a pipe that can do 4 MACs/slot and 1 B/MAC.
* **Mechanism:** use the KVarN algebra that attn3 already trusts (L-018 hoist) and that the codes make trivial:
  `K_tc = Ck_t·(Ak_c·u_tc + Bk_c)` ⇒ `q·K_t = Ck_t·[ (1/s)·dot4(qa, u_t) + β_q ]`, with `qa_c = round(s·q_c·Ak_c)`
  (i8), `β_q = Σ_c q_c Bk_c` (one 128-FMA dot per (query, **128-key tile**), forfeited in the tile-axis staging),
  `s` the per-(query,tile) i8 scale. Same for V: `out_c += Cv_c·[ s_w·dot4(w8, u_c) + Σ_t p_t Bv_t ]` with
  `w8_t = round(p_t·Av_t / s_w)`, `s_w` a per-16-key block scale (max is already local to the lane — no shuffle).
  LDS then holds **raw codes** (96 B/key at 6 bit, memcpy-staged, no unpack), not f32.
* **Why it wins on three axes at once:** MACs/instruction ×4; LDS bytes/MAC ÷4 (128 B/key vs 512 B); VGPRs for `q`
  drop 32→8 (i8) and `acc` becomes i32 32 → **~64-80 VGPRs → 2 WGs/CU**, so the per-block `barrier()` drains stop
  being exposed. Nothing else in this audit compounds like that.
* **Saving [estimate]:** QK+PV 53.8 ms of FMA → ~14 ms; decode/staging 15 ms → ~5; softmax/exp/bias unchanged
  ~20; epilogue ~7 ⇒ **103 → ~40 ms**. At 16k, full-layer share 324 ms → ~110.
* **Risk/accuracy:** the *only* new approximation is 8-bit rounding of `q·Ak` (and of `p·Av`); the KV codes are
  already 5-6-bit. KVarN's own decode path ships the same hoist, and the P-quantisation error is ~2⁻⁸ per key,
  i.e. below the 5-6-bit KV error. **Contract:** the existing attn_pf CPU mirror (`selftest.rs:5155-5205`) gates
  m/l to 1e-3 and acc to 2e-3 relative — the i8 path will not pass a *bit*-compare (that is what killed L-020a5's
  f16 attempt), so the gate is that mirror **plus** the prefill KL 2.9e-4 / top-1 gates. Add a `attn_pf` selftest
  arm with the band, do not reuse the byte-compare.
* **Decode safety:** decode uses `attn3`/`attn_qsa`, never attn_pf. The spec bit rides the pipe key
  (recorded-CB safe, `deadends` 2026-12-01 "no per-visit values in pushes").
* **Do not** confuse with L-020a5 (packed f16 → ACO refusal). This is integer, and `v_dot4_i32_i8` is already
  proven in-engine by `CHERRY_MMQ=1`.

### R2 — Make the prefill chunk count derive from the row-key budget, not from PART_BYTES ÷ n
**Best effort/ROI on the board: 6 lines. −29 ms of attn_merge, −7 ms of attn_pf stores at n=2048; −43 ms per
chunk at 16k.**

* **Files:** `engine.rs:384-388` (`attn_chunk`), `:713` (`PART_BYTES` + the budget comment), `:3358-3359`,
  `:4029-4033`; consumers `attn_pf.comp:279-292`, `attn_merge.comp:34-35`.
* **Root cause:** `ck = max(maxkeys.div_ceil(nch_max), min)` treats `nch_max` (=10) as a **target**, so at n=2048
  it always produces 4 chunks; and the SWA `min = 256` floor was chosen for *decode* workgroup count
  ("Wave 9 lever 2"), where it does not apply to a 2048-row prefill tile. Both effects are visible in the source's
  own comment at `engine.rs:707-712`: the design intent is "≤ 7.3 M row-key units per dispatch", and
  `2048 × 2048 = 4.2 M` is *under* it, so nch = 1 is legal today and never chosen.
* **Mechanism:** choose the largest ck that respects both caps —
  `ck = if n >= 128 { max(ck_old, next256(PF_ROWKEY_BUDGET / n)) } else { ck_old }`, capped at `maxkeys`, with
  `PF_ROWKEY_BUDGET = 7_300_000` (the L-022 proven-clean figure already quoted in the constant's comment).
  Add a `min(.., maxkeys)` so ck never exceeds the range. Keep the `n >= 128` guard so decode (`n ≤ 8`,
  spec-verify `n ≤ 8`) is bit-for-bit unchanged; both `write_tick` and the attn_pf `gz` read the same helper, so
  `tick.nchf == gz` continues to hold, and the chunking is host-computed per replay key (no recorded-CB hazard).
* **Result:** nch at depth 0/2k = **1**, 4k = 2, 8k = 3, 16k = 5, 32k = 10 (today: 4, 8, 8, 10, 10).
* **Saving:** exact byte counts — partials 4.94 GB → 1.24 GB (−3.7 GB of stores inside attn_pf, −7 ms; −4.83 GB
  of reads in attn_merge at 184 GB/s, **−26 ms**), plus the whole chunk loop disappears (R3). SWA (40 of 48
  visits, 32.7 of the 39.22 ms) goes to nch=1 with **zero dispatch-grid change**, because SWA was never split
  (gz stays 1).
* **Risk:** the accumulation order of the merge changes (L-022 already documents "acceptance band, not
  bit-equality" for any `(ck,nch)` change) — so the 32k-forward bit-identity gate will need the same documented
  band the key-split change already uses. TDR: the budget is the measured 7.3 M; going 4.2 M at n=2048 is *inside*
  proven-safe territory. **This is not the `deadends` 2026-11-28 entry** — that one made the split *unconditional*
  for formats/SWA; this one *removes* splits that were never needed and keeps the depth gate.
* **Do not** touch `attn3`'s own `attn_chunk(k.n, MAXPAGES*256, …)` KMAX sizing (`engine.rs:4089`) — decode.

### R3 — attn_merge: one WG per (row, kv-head) covering all 3 heads, plus a chunks == 1 fast path
**39.22 → ~8 ms at n=2048 (−31); ~98 → ~20 ms per chunk at 16k.**

* **Files:** `attn_merge.comp:24-35` (grid mapping `r=wg.x, h=wg.y`), `:36-104` (walks), `:107-117` (Hadamard),
  `engine.rs:4146-4176` (dispatch + push: `(k.n, 24, 1)` → `(k.n, 8, 1)`).
* **Root cause:** 2.36 M WGs each owning 128 of the 384 floats of a partial slot — 3× too many WGs, and each one
  reads a *strided* 128-of-384 window (three 512 B reads at 512 B stride) instead of the contiguous 1568 B.
* **Mechanism:** `g = wg.y`, 128 lanes = the 128 dims, and a 3-iteration loop over `hj` with `M/L/A` triples in
  registers. Each slot is read **contiguously** (392 floats coalesced), WG count ÷3, and the `wg_max`/`wg_sum`
  work is amortised 3× (still one reduction per head, but the barrier count per byte drops 3×). Add the
  `chunks == 1` path: `M = max(0.0, m)`, `L = exp(-M) + l·exp(m-M)`, `A = acc` — bit-identical to the ascending-c
  loop by the argument in §4 step 5 — which also dead-strips `cm[1024]`/`ce[1024]` (8.7 KiB → 0.5 KiB LDS,
  occupancy 7 → ~16 WGs/CU). Keep `bg` and the `chunks > 1024` serial fallback.
* **Saving:** with R2 (3.6 GB, 786 k WGs, no barrier chain) ⇒ **~6-8 ms**; at 16k with nch=5 ⇒ ~20 ms.
* **Risk:** the `hj` loop must keep each head's own ascending-c order (do not fold across heads); the fixture in
  `2026-12-01_attn-merge-unroll_attempt01` (chunks {0,1,3,4,5,7,16,…}, rot 0/4, bg 0/1, both wave pipelines)
  already covers the matrix and is the right gate. `rot&4` becomes 3 Hadamard passes per WG over the same `H[128]`
  — must re-barrier between heads (it already does per lane set; verify).
* **Decode safety:** decode visits keep nch=4 (R2's `n>=128` guard) and still get one WG per (row, g) with the
  general chunk loop; the QSA arm (`attn_qsa_merge`) is untouched. Decode/verify n ≤ 8 ⇒ 8·8 = 64 WGs instead of
  192 per visit — *fewer* WGs at 11.8 ms/step, where 64 tiny WGs may underfill 80 CUs. **Gate this one on the
  paired decode bench too**, and keep the old grid behind a toggle if decode regresses.

### R4 — qkvr: arm the existing K/V fusion on prefill, then fatten the WG
**22.98 → ~10 ms (−13).**

* **Files:** `engine.rs:280-296` (`conv_kv_fuse_arm`, drop `!k.pf()` / `!(k.n>=2 && pf_fam("attn"))`),
  `:3570-3577`; `qkvr.comp:49-93`; `conv_kv_fused.comp:110-136` (the bit-exact clip/rms/fwht copies already there).
* **Root cause (a):** on prefill, K clip+fwht and V rmsnorm+fwht run in qkvr's 16 of 64 heads *through memory*,
  although `conv_kv_fused` holds the identical row in registers and already implements both transforms bit-exactly.
  Arming it is a measured-path, zero-code change: grid 64 → 48 heads (−25 % of qkvr ≈ **−5.7 ms**) and k/v are no
  longer written and re-read (33.5 MB/visit ⇒ **−3.2 ms**).
* **Root cause (b):** 6.29 M WGs of 64 threads for 2 f32/lane. **Mechanism:** grid `(ceil(n/4), 64)` with one
  64-lane wave per row (`row = wg.x*4 + gl_SubgroupID`), 4 rows per 256-thread WG, identical math per row ⇒
  bit-identical, 4× fewer WGs (**−3 to −4 ms**).
* **Saving:** ~10 ms total. Constant per token, so it is worth the same at 16k/32k.
* **Risk:** `conv_kv_fused` mode 0/1 state-commit order must not change (it does not — kv=1 only adds the epilogue
  transforms). The `conv_kv_fuse_arm` gate is part of the replay key (`engine.rs:545-549`), so a toggled binary
  cannot replay an unfused CB.
* **Decode safety:** the fusion is already validated for decode (`CHERRY_CONV_KV_ROPE=1`); this only *widens* it
  to prefill. Keep the env gate as the A/B.

### R5 — Delete kvq from the prefill path
**3.84 → 0 (−3.8), plus it removes a WAR barrier and 1.2 GB of traffic.**

* **Files:** `engine.rs:3722-3727` (kvq dispatch), `kv_commit.comp` / `engine.rs:3998-4002`, `attn_pf.comp:196-212`
  (the `batch_plane` branch), `kv.glsl:—` (`kv_row8(fmt 0)` reads f32? add a "source is f32" decode).
* **Root cause:** the batch planes are f16 and only exist so `attn_pf` and `kv_commit` can read them; attn_pf
  immediately dequantizes them, and the f32 source is already post-clip.
* **Mechanism:** (i) `attn_pf` reads `b.k`/`b.v` f32 for `base <= kpos < khi` (in-batch keys) — strictly *more*
  accurate and skips 16 f16 unpacks per key; (ii) `kv_commit` gains a spec bit to read f32 and quantize to the pool
  format itself (it already converts format→format). With both, kvq is dead on prefill; keep it for decode
  (`KVB` is the verify path's exact-f16 contract, `deadends` 2026-11-28 L-020a4).
* **Saving:** 3.84 ms + one dispatch + one barrier. Constant per token.
* **Risk:** `kv_commit` is shared with decode — must be a spec constant, and the f16 batch planes are load-bearing
  for spec=2 verify equality (do not touch the decode arm). KVarN seal sources from the *tail ring*, not the batch
  planes, so sealing is unaffected — verify that in the seal path before landing.

### R6 — qsa_k prefill: stage the 4-row mean, unroll the e-loop
**6.12 → ~2.0-2.5 ms (−3.7).**

* **Files:** `qsa_k.comp:159-176` (the `QKB == 1` loop), `:60` (`shared float red[4]` → add a mean staging array).
* **Root cause:** every one of 128 lanes recomputes the same `0.25*(x0[e]+x1[e]+x2[e]+x3[e])` for all 1152
  iterations = 4 scalar global loads + 3 adds per lane per e, i.e. 4608 loads per lane per block, and the loop is
  1152 deep with a serial dependency.
* **Mechanism:** cooperatively compute `mean[2304]` once per block into LDS (256 threads × 9 values, same
  expression and operand order ⇒ bit-identical), then each lane does 2 LDS reads per e; unroll 4 e's per
  iteration with `vec4`/`U4` dword loads of `wk`. Cuts the loop body from ~10 to ~4 instructions.
* **Risk:** low (same arithmetic, same order); `red[t>>6]` semantics unchanged. Decode path is `QKB = 2/3` — do not
  touch it. LDS +9 KiB: check occupancy (the shader is 256 threads with low VGPR counts, so it stays wide).

### R7 — Relative bias: quantize the table and `rq`, and compute it once per row
**Part of attn_pf's non-FMA 49 ms; −6 to −8 ms at n=2048.**

* **Files:** `attn_pf.comp:216-228` (the `Tb` fill), `:105` (`rq[4]`), `reltab.comp` (the table builder, decode
  path), `engine.rs:1657-1658` (the `tab` allocation — already prefill-excluded).
* **Root cause:** per (query, key) the bias is a 16-FMA dot plus **4 vec4 global loads** of `relb[dist]` (64 B),
  and it is computed **3× per (row, key)** — once per query head of the kv-head — while the i8 rewrite (R1) shrinks
  the QK term to 8 dot4, making the bias relatively *bigger*.
* **Mechanism:** (i) pre-quantize `relb` to i8 (1025 × 16 B = 16 KB, built once per forward by a 1-WG dispatch, or
  in `reltab`) and `rq` to i8 per (row,head) → the bias becomes 4 `dot4` (same 4× as R1); (ii) share across the 3
  heads of a row: `Tb` is indexed by `qi = 3*ri+hj`, so compute it for `hj=0` and broadcast through LDS for
  `hj=1,2` behind the block barrier that already exists at `:229`.
* **Saving:** ~10-15 % of attn_pf's non-FMA time, i.e. 6-8 ms (and it is a prerequisite for R1 to reach its 40 ms).
* **Risk:** the bias is *added to a logit*, so a 2⁻⁸ relative error on it is 1e-3 absolute on scores — well inside
  the same band R1 already accepts; validate together with R1's KL gate. `extent = 1024` is fixed by the model
  (`model.rs:97`), so the table is bounded.

### R8 — Halve the block barrier rate: KB 16 → 32 with double-buffered staging
**−5 to −8 % of attn_pf (5-8 ms) once R1 has shrunk the arithmetic.**

* **Files:** `attn_pf.comp:26` (`#define KB 16`), `:122-229` (the two barriers per block), `:31-35` (LDS sizing).
* **Root cause:** with 1 WG/CU (VGPR 128), the two `barrier()`s per 16-key block are full-CU drains —
  ~130 per SWA WG, ~65 per full WG.
* **Mechanism:** `KB = 32` halves the barrier count per key and makes the staging loop's 4 iterations amortise the
  same per-block preamble. LDS doubles (f16 staging 16 KiB → 32 KiB, still fine at ≤2 WGs/CU by VGPR); the `sc[32]`
  array must stay statically indexed (keep `[[unroll]]`) or it spills — **check VGPR ≤ 128 and spills == 0 with
  `RADV_DEBUG=shaderstats` before timing**.
* **Saving:** 5-8 % [estimate]. Independent of R1-R7; do it last.
* **Risk:** `sc[32]` (32 VGPRs) may push the tail over 128 VGPRs and halve occupancy — measure first; abandon on
  any spill. Bit-identical (same values, same order), so the L-034 byte-compare fixture applies directly.
* **Explicitly not proposed:** enlarging `RT` 21 → 42/84. There is an unlanded `draft-l026-attn-pf-rt42.md` and a
  `plan-l026-attn-pf-rt42-verified.md` in the scratch dir — read them before retrying; the arithmetic here says the
  prize is only the 10-15 % dequant share, and the accumulator VGPRs (3 heads × 32 floats) do not fit at RT > 21
  without spilling.

**Not to retry** (all proven on this card): packed f16 LDS staging / `v_dot2_f32_f16` from GLSL (ACO emits nothing);
unconditional key splits for SWA visits; per-visit values in recorded pushes; block-sparse prefill selection;
`qsa_k` grids above 512 without the `run < 8` guard.

---

## 7. Depth scaling (per 2048-token prefill chunk, 8 chunks for 16k)

| bucket | n=2048 (d=0) | 4k | 16k | 32k |
|---|---|---|---|---|
| full-layer pairs (8 layers) | 16.8 M | 50 M | 252 M | 520 M |
| SWA pairs (40 layers) | 62.9 M | 84 M | 84 M | 84 M |
| attn_pf (measured → projected) | 103 ms | ~175 | ~405 | ~730 |
| attn_merge (nch 4/8/10/10) | 39 ms | ~78 | ~98 | ~98 |
| qkvr + kvq + qsa_k + conv | 37 ms | 37 | 37 | 37 |
| **attention / total chunk** | **183 / 1182 = 15.5 %** | ~24 % | **~39 %** | **~52 %** |

SWA is a **constant** 84 M pairs per chunk at every depth (1024-key window) and is 79 % of the depth-0 work; the
full layers are linear in depth and take over past ~8k. After R1-R7 the same table becomes roughly
`40 / 8 / 20 / 730→260` ⇒ **−10 % wall at 2k, −24 % at 16k, −32 % at 32k**.

Ceiling statement, to keep expectations honest: the attention block is 15.5 % of the depth-0 prefill, so no
amount of attention work can move the n=2048 number by more than +18 %. The 95 %-of-hardware goal is a *GEMM*
goal (see `prefill_audit_gemm.md`); attention's job is to stop being 39-52 % of the cost at depth.

---

## 8. Verification plan (each item is a gate, not a check)

1. `RADV_DEBUG=shaderstats` on every shader change: VGPR ≤ 128, **spills == 0**, LDS printed. A tile knob adopted
   on timing alone is how the gemm2 tx-64 NaN got in (`deadends` 2026-11-25).
2. R1/R7 → `selftest --filter attn_pf` (the CPU mirror at `selftest.rs:5155-5205` is a 1e-3 / 2e-3 **band**, keep it
   that way) + prefill KL 2.9e-4 + top-1 == 1 on the 4-case suite.
3. R2/R3 → the `attn_merge` GPU byte-compare fixture from `2026-12-01_attn-merge-unroll_attempt01` (chunks
   {0,1,3,4,5,7,16,128,129,512,1024,1200}, n {1,4}, rot {0,4}, bg {0,1}, both wave pipelines) must be **bit-identical
   for nch≥2** and the nch==1 path must match the verbatim pre-change shader.
4. R2 → 32k forward: the L-020a/L-022 "acceptance band, not bit-equality" applies; record the KL delta, do not
   demand bit-identity. Also re-run the 131k TDR probe only if the budget constant changes.
5. Decode regression gate for R3/R4/R5: paired `bench-ram` at n=1/4/8 + `spec-check 0,1,3,7` + the KL gate. R3 is
   the one that can plausibly hurt decode (WG count at n≤8).
6. `AUX_PROF=1` before/after on labels `attn_pf`, `attn_merge`, `qkvr`, `kvq`, `qsa_k`, `conv` — and confirm the
   *other* labels do not move (the usual way a "win" turns out to be an attribution shift).

## 9. Open items for the owner

* Confirm the AUX_PROF label set: `"rel"` is the R projection (384 out), not `reltab`. If its 3.70 ms is over 48
  visits it implies 51 % of the int8 peak — plausible — but it should be cross-checked against the GEMM audit so
  the two audits do not claim the same milliseconds.
* `draft-l026-attn-pf-rt42.md` / `plan-l026-attn-pf-rt42-verified.md` sit unlanded in this scratch dir; read them
  before R8 so the RT question is answered once.
