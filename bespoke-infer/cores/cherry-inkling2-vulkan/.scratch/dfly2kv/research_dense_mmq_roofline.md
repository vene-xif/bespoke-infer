# Dense Q8_0 prefill MMQ on gfx1030: why ~45 % of `v_dot4_i32_i8` peak, and the next three levers

**Date:** 2026-12-01 · **Access:** read-only on the git repo; only this scratch file was written.
**Sources:** `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/gemm_mmq_v5.comp`
(hereafter `v5`), `.../shaders/gemm_mmq.comp` (`v4`),
`.../engine/src/engine.rs:2741-2826` (dense dispatch),
`bespoke-infer/kernel-kb/deadends.md:89-91`,
`bespoke-infer/kernel-kb/records/2026-12-01_dense-tk32-rn4_attempt01.md`,
`bespoke-infer/cores/cherry-inkling2-vulkan/research/2026-11-29-gemm-mmq-v5-isa-analysis.md` (ACO ISA + shaderstats),
`bespoke-infer/cores/cherry-inkling2-vulkan/research/2026-11-29-gfx1030-90pct-prefill-playbook.md` (measured issue rates),
`bespoke-infer/cores/cherry-inkling2-vulkan/research/2026-11-29-gfx1030-roofline-audit.md` (tensor inventory/FLOP budget),
`bespoke-infer/cores/cherry-inkling2-vulkan/engine/LOG.md:3205-3212` (Batch 3A card results).

Everything labelled **[INFERENCE]** is derived from the supplied walls and the compiled ISA tables, **not**
a new GPU measurement. No kernel was run, no service was touched, no repo file was changed.

---

## 1. Normalising the supplied numbers

The five listed walls sum to `344.25 ms`. The FLOP denominator that reproduces `29.65 TOPS` is the
**48 logical visits** of the Inkling-2-Mini graph (24 physical layers; core 6..17 executed 3×),
each visit issuing q, gate, o, k, v once (`roofline-audit.md:24-52,173-195`):

| GEMM | rows × K | TFLOP over 4096 tok × 48 visits | measured ms | TOPS | ideal ms @64.2 |
|---|---|---:|---:|---:|---:|
| gate | 3072 × 2304 | 2.783 | 92.91 | 29.95 | 43.35 |
| q | 3072 × 2304 | 2.783 | 90.68 | 30.70 | 43.35 |
| o | 3072 × 2304 | 2.783 | 87.33 | 31.87 | 43.35 |
| k | 1024 × 2304 | 0.928 | 36.91 | 25.13 | 14.45 |
| v | 1024 × 2304 | 0.928 | 36.42 | 25.48 | 14.45 |
| **total** | | **10.205 TFLOP** | **344.25** | **29.65** | **158.95** |

`29.65 / 64.2 = 46.2 %`; against the higher 66.8 TOPS figure it is `44.4 %`. The whole gap to
peak is `185.3 ms`; that is the absolute ceiling for *all* kernel work combined, not a realistic
target for one change.

### Arithmetic intensity rules out bandwidth

`40.4 GB/s × 344.25 ms = 13.91 GB` of aggregate traffic for these five GEMMs, so
`AI = 10.205 TFLOP / 13.91 GB ≈ 734 FLOP/B`. The RDNA2 crossover for dot4 is
`64.2e12 / 507e9 ≈ 127 FLOP/B` (or `83 FLOP/B` against the 771 GB/s Infinity-Cache figure).
The dense GEMMs are **~5.8× compute-bound** even counting every output-store byte in the 40.4 GB/s.
This is not a DRAM problem: 507 GB/s would move the 13.91 GB in 27 ms; the kernel takes 344 ms.
L2/Infinity Cache is doing its job (weights and Q8_1 activations are re-read across 48 visits and
across 16 token tiles per visit, and fit in 128 MB), but cache hits do not create dot throughput.

### Tile/grid actually dispatched

`engine.rs:2760-2775` selects v5 with `FMT=2`, `MOE=0`, `TX=16`, `RN=8`, `TK=64` (auto rule),
`KS=1`, `XQ=1`, `RM=4`. `TY=16`, so `TM=4×16=64`, `TN=8×16=128`. `engine.rs:2805-2814` uses
`grid=(rows/64, n/128, ks)`.

At `M=2048` tokens/chunk: q/gate/o have `48×16=768` WGs/chunk; k/v have `16×16=256`.
Q8_0 is `HALF_SCALE=false`, `MIN_TERM=false` (`v5:25-28`), so the format branch at `v5:236-247`
is just two `b32h` loads + one `f16` scale load per row per 32-K block — there is **no integer
unpack/dequant** left in Q8_0 staging. The remaining work is scale flush, LDS operand traffic,
barriers and address arithmetic.

---

## 2. First-principles explanation of the 45 % ceiling

### 2.1 Dot instructions are only ~half of the issued instruction stream

ACO's final ISA for the closest compiled control (v4 dense Q8_0, `RM=8/RN=8/TK=32`; ISA-analysis
§5, tables at lines 89-141) is, per thread per 32-K step:

| item | instructions | note |
|---|---:|---|
| `v_dot4*` | **512** | `RM×RN×8`; ACO issue rate ~0.73/clk/SIMD32 (`playbook:57-71`) |
| FP flush: `cvt_f32_i32` + `mul_f32` + `fmac_f32` | **192** | 64 outputs × 3 ops; one flush per 32-K block |
| other VALU (address, prefetch, guards) | ~555 | includes 72 LDS `b64` reads, 7 LDS writes, 15 global loads |
| barriers / `s_waitcnt` sites | 1 / 42 | one barrier per 32 K ⇒ 72 barriers for K=2304 |

Dot fraction = `512/932 ≈ 55 %`. RDNA2 has **one instruction/clk/SIMD32 and no VOPD**
(`playbook:488-496`), so the dot pipe cannot be issued more than ~55 % of the time no matter how
good the memory pipeline is. Applying the 0.73 issue rate gives an issue-limited ceiling around
`0.55 × 64.2 ≈ 35 TOPS`; the measured 29.65 TOPS is that ceiling minus barrier/latency stalls.
**This is the main answer:** the kernel is *instruction-mix bound*, not dot-unit bound.

v5 changes the shape to `RM=4/RN=8/TK=64`. It halves row staging, adds static fragment prefetch
(`v5:391-425`), and halves barriers (one per 64 K ⇒ 36 for K=2304). It does **not** change the
basic ratio: one 64-K step still issues 512 dots for the same 192-op flush and a comparable
number of LDS/address ops. That is exactly why a 2× dot ALU cannot show up as 2× wall time.

### 2.2 Occupancy: LDS-limited at 2 WGs/CU

Dense Q8_0 v5 declared LDS (`v5:33-47`, `TK=64`, `BUF=2`, `TM=64`, `TN=128`):

| array | bytes |
|---|---:|
| `Wi[2][16][64]` | 8,192 |
| `Ws[2][2][64]` | 1,024 |
| `Xi[2][16][128]` | 16,384 |
| `Xs[2][2][128]` | 2,048 |
| dummy `Wm/Xsum/WT/SM/FP4_*/IQ4NL` slots | ~20 |
| **total** | **27,668 B (~27 KiB)** |

With 64 KiB LDS/CU this caps residency at **2 WGs/CU**; registers are ~128 VGPR/thread
(engine comment `engine.rs:910-913`, L-052 gate `LOG.md:3194`) and are not the tighter limit.
2 WGs/CU is enough for q/gate/o (768 WGs = 4.8 waves of resident work), but k/v's 256 WGs =
**1.6 waves** — consistent with their lower 25 TOPS. `CHERRY_DENSE_WGS_MIN` was tried on decode
and lost (`deadends.md:67`); do not reuse that lever here.

### 2.3 LDS layout is already close to conflict-free; bank conflicts are not the story

`dots_jg` maps `rbase = tx*4` (rows) and `tbase = jg*4*TY + ty*4` (tokens) (`v5:427-433`).
Within a wave, 16 `tx` lanes broadcast the same row fragment and 16 `ty` lanes cover contiguous
token groups; `Wi[k4][row]` and `Xi[k4][tok]` are dword arrays with unit strides on the reused
axis. ACO emits `ds_read_b64` (two fragments/load), not `ds_read_b128`; a claim of `b128` from
`ivec4` alone is disproved by `gemm2` (ISA-analysis §6). Removing LDS reads is possible only by changing
*where X lives*, not by redeclaring the array.

### 2.4 Why the two obvious tile knobs failed

- `CHERRY_DENSE_TK32=1`: +3.8 ms, bit-exact (`deadends.md:89`). TK=64 halves the barrier count
  (72 → 36 per 2304 K) without raising LDS; TK=32 gives up that win with no occupancy gain
  (TK32 LDS 16 KiB is still ≤4 WGs/CU, but VGPR/issue mix dominates).
- `CHERRY_DENSE_RN4=1`: +28.9 ms, bit-exact (`deadends.md:90`). TN 128 → 64 doubles token-tile
  waves and re-reads each weight row twice, but halves X reuse across rows; it does not remove
  any non-dot instruction per dot. On k/v it does not even increase total WG count
  (`gx 16→16`, `gy 16→32` = 256 WGs either way with the shipped RM).

Both confirm the issue-mix diagnosis: tuning tile *shape* without changing the *number of
non-dot instructions per dot* cannot move the roofline.

---

## 3. Top three concrete levers (ranked)

All three are strict kernel changes on the dense Q8_0 path. None is TK32, RN4, RAW128, f16 LDS
staging, split-K, `tx=64`, wave32, or producer Q8_1 fusion; none touches the separate
Q+K+V+gate tail-packing work. All preserve the 48-visit accumulation order and the Q8_1 byte
contract, so they are bit-exact against the current v5 arm by construction (verify on card).

### Lever 1 — X-fragment register residency for Q8_0 (delete `Xi`/`Xs` LDS)

**Change:** keep the next k-group of Q8_1 payloads in registers instead of LDS. With `TN=128`,
`TY=16`, one thread owns 8 tokens; for one k-group it loads 8 dwords (one per token, 40-B Q8_1
block stride) plus the paired next k-group = 16 int registers, plus 8 `dx` floats. Feed
`DOT_ROW` from those registers; keep `Wi/Ws` double-buffered LDS unchanged. `stage_x_q`
(`v5:156-193`) becomes a register prefetch; `XIP`/`LOAD_XV` (`v5:407-412`) are removed.

**Why it pays:** removes ~2/3 of the LDS read instructions in the dot block (~72 `b64` reads per
64-K step) at the cost of ~16 additional global loads/step that hit hot L2, and cuts LDS from
27,668 B to **9,236 B** — 7 WGs/CU by LDS, 3–4 WGs/CU after VGPR. Dot fraction rises by roughly
5–7 percentage points; the k/v under-fill also improves.

**Budget:** **VGPR 152–168** (+24–40), **LDS 9.2 KiB**, 0 spills/scratch required; W double-buffer
and TK=64 auto rule stay. Grid unchanged. Gate on `lgkmcnt` falling and no regression in VMEM
sector count (`x` rows are 2880 B apart at K=2304 — check 4-lane/token coalescing).

**Estimated saving [INFERENCE]:** **−45 to −75 ms** over the 344.25 ms (13–22 %), i.e.
29.65 → 33.5–36.2 TOPS. Highest of the three because it attacks both instruction count and
occupancy. Risk: register pressure; stop if shaderstats exceeds 168 VGPR or spills.

### Lever 2 — dual integer accumulators: overlap the 192-op scale flush with the next dot chain

**Change:** `dots_jg` (`v5:427-518`) currently zeroes `iacc[RM][4]`, dots eight k-groups, then
flushes all 16 outputs with `cvt+mul+fmac`. Hold **two** `iacc` sets: while block `b` flushes,
block `b+1` dots into the other set, preserving per-output addition order (`acc` is only touched
in K order). Same idea can interleave `jg=0` and `jg=1` inside one 64-K step. The existing
`wn/xn` fragment prefetch (`v5:444-505`) already supplies the operands; this extends it across
the flush boundary. Keep one barrier/step and the TK=64 staging.

**Why it pays:** the flush is 192 of ~950 instructions/step; it forms a serial dependent tail
after the dot chain and contributes to the 42 `s_waitcnt` sites. **[INFERENCE]** This lever does
*not* reduce instruction count, so on a purely issue-bound kernel it cannot beat the ~55 % dot
fraction. Its upside is the measurable fraction of the gap that is latency, not issue; use
`AUX_GEMM_KO=1/2` plus `AUX_PROF` to bound it before committing.

**Budget:** **VGPR 144–160** (+16–32 int registers), **LDS unchanged 27,668 B (2 WGs/CU)**, no
grid/push change. Bit-exact by accumulation order.

**Estimated saving [INFERENCE]:** **−20 to −45 ms** (6–13 %). Treat the upper end as conditional
on KO/latency attribution; if KO shows pure issue-bound behaviour, expect the lower end.

### Lever 3 — dense N-chunk persistence for q/gate/o only (weight-stationary across token tiles)

**Change:** fork `v5` into a dense variant where one WG owns a 64-row tile and **two consecutive
TN=128 token tiles** (`gy = n/256`), staging `Wi/Ws` once per 64-K block and dotting both token
tiles against the same LDS fragments; two static `g_acc` sets keep each tile's K order and flush
identical. This is the dense analogue of the ROI #15 *MoE* persist fork
(`gemm_mmq_v5_persist.comp`, `records/2026-12-01_roi15-persist-moe-gemm_attempt01.md`) but with
`MOE=0`, no `peitem/pecnt`, no expert list, and TN=128 — do not reuse the MoE pipe spec or grid.

**Why it pays:** halves W load/expand/LDS-write instructions and barriers per dot for the three
3072-row GEMMs (267 ms of the 344 ms). At 2048 tokens the grid falls from 768 to 384 WGs/chunk
(2.4 waves of resident work), still above the 160-WG residency floor; **exclude k/v**, whose
256-WG grid would drop to 128 and under-fill the card.

**Budget:** **VGPR 128–144**, **LDS 27,668 B**, grid `gy 16→8` for q/gate/o only; replay key must
carry the new arm bit (spec/grid change). Bit-exact per tile if the two accumulators are flushed
in the original order.

**Estimated saving [INFERENCE]:** **−15 to −35 ms** (4–10 %), limited because Q8_0 W staging is
already only ~12 instructions/row/64 K (the big IQ3 decode win does not transfer).

### Combined expectation and the honest ceiling

The three overlap in mechanism; a realistic net is **[INFERENCE] −80 to −120 ms**
(29.65 → 35–40 TOPS, 55–62 % of 64.2 TOPS). Even all three together do not change the 3-op
scale-flush ratio enough to reach 70–90 %. Getting past ~60 % requires changing the *quantization
contract* (e.g. power-of-two or few-bit scale buckets so several 32-K blocks share one flush),
which is a bundle regeneration with a KL gate, not a kernel-only edit under ground rule 1.
Do not present any of the above as a path to 90 % of dot4 peak.

Micro-op, not top-three: the epilogue issues 32 scalar `F32(ya)` stores/thread
(`v5:623-637`); `tile_row` makes `i=0..3` four contiguous rows, so one `uvec4` store per
`(jg,j)` cuts 24 store instructions and improves write coalescing. **[INFERENCE] 2–5 ms**;
zero extra LDS, +4 VGPR. Worth bundling with Lever 1, not worth a standalone A/B.

---

## 4. Measurement gates before any adoption

1. `RADV_DEBUG=shaders,shaderstats` per dense specialization: assert VGPR/LDS above, **0 spills,
   0 scratch**, expected `v_dot4*` count (512 per RM=4/RN=8/64-K step), and record `lgkmcnt` /
   `vmcnt` — Lever 1 must show fewer LDS reads, not just fewer instructions.
2. `selftest --filter gemm_mmq` TK64/RN8 control twin: bit-exact vs current v5 for all three
   tile levers; v5-vs-gemm2 stays on the `rel L2 ≤ 1e-2, 0 nonfinite` gate (`LOG.md:3211`).
3. `AUX_GEMM_KO=1/2` + `AUX_PROF` on the same 4096-token fixture to bound Lever 2's latency
   share before wiring it; **AUX_NO_REPLAY=1** for every in-process arm sweep
   (`deadends.md:52`).
4. Fresh-process ABBA at 4096 tok, then a 16k/32k forward regression and KL/top-1 + spec-check
   on any path that changes the replay key (Lever 3).
5. Keep each lever a strict boot-time opt-in, default 0, until the card numbers pass ground rule 4.
