# Prefill GEMM audit — CHERRY / `cherry-inkling2-vulkan` (2026-12-01)

**Scope.** Read-only codebase research. No repo file edited, no GPU binary run, no service touched.
Target: RX 6900 XT (`gfx1030`, 80 CU, 16 GiB, 507 GB/s measured DRAM, 128 MB Infinity Cache),
Inkling-2-Mini `UD-IQ3_XXS`, core at `bespoke-infer/cores/cherry-inkling2-vulkan/`, commit
`680e8c0`. Baseline (`AUX_PROF=1`, n=2048 chunk): prefill 1,182 ms; GEMMs 817.9 ms:
`gemm_gate_up` 446.99 ms (18.7 TFLOPS), `gemm_down` 175.50 ms (23.8 TFLOPS), dense
q/gate/o/k/v 195.41 ms (26.1 TFLOPS).

**Evidence classes.** Measured = owner-supplied AUX_PROF numbers, repository ISA/shaderstats
forensics (`bespoke-infer/cores/cherry-inkling2-vulkan/research/2026-11-29-gemm-mmq-v5-isa-analysis.md`), dead ends and verified
toggles. `[INFERENCE]` = arithmetic projection from those facts; it is a hypothesis, not a
measurement. All savings below are `[INFERENCE]` until a quiet-card A/B confirms them.

---

## 0. Bottom line

1. **The dot units are not the problem; operand supply is.** At the shipped IQ3 gate_up tile,
   ACO issues **0.711 instructions per MAC**, of which only **0.25** are `v_dot4_i32_i8`;
   there are **1.85 non-dot instructions and 0.13 `s_waitcnt` per dot**, plus 1.25 barriers
   per 32 K. Even if every non-dot instruction vanished, gate_up could only fall from 447 ms
   to ~290 ms. Dense GEMMs are closer (0.455 instr/MAC, 1.82 instr/dot) but still not dot-bound.
2. **Occupancy is capped by LDS, not by VGPRs on the worst kernel.** IQ3 `RAW=1` gate_up uses
   28.7 KiB LDS → 2 WG/CU → 4 wave32 waves/SIMD out of 8 allowed by 128 VGPRs (50 %).
   The down tile (15.4 KiB) and the A256/TN128 tile (~16–21 KiB) reach 3–4 WG/CU and explain
   most of the 18.7 → 23.8 → 26.1 TFLOPS ladder.
3. **MoE tail waste is ~24 % on gate_up at n=2048** (mean 128 pairs/expert, `E[items]≈2.48`
   at TN=64), and every token item re-pays the entire IQ3 weight decode. TN128 reduces the
   repetition factor 1.68×; expert-stationary persistence removes it outright.
4. **95 % of the nominal 92.2 TOPS is not physically reachable at stock clocks.**
   The same-silicon V620 probe measured `v_dot4_i32_i8` at 0.726 instructions/clk/lane and
   64.2 TOPS at 2.16 GHz (`2026-11-29-gfx1030-90pct-prefill-playbook.md` §0); at 2.25 GHz
   that is ~66.8 TOPS (72 % of nominal). To hit 87.6 TOPS (95 % of 92.2) needs ~1.31× the
   measured issue rate or ~3.0 GHz. The honest target is **~95 % of the achievable ~64–67 TOPS
   dot4 ceiling**, i.e. ~61–64 TOPS-equivalent, and ~90 % of that for a real GEMM. This report
   ranks changes that move the GEMMs from 18.7/23.8/26.1 toward 35–50 TOPS-equivalent.
5. **Top three ranked wins** (overlaps counted once): enable the already-bit-exact A256/TN128
   MoE tiles (−95…−150 ms), make the expert GEMM weight-stationary across token items
   (−40…−90 ms incremental), and pre-unpack IQ3 into a per-chunk signed-i8 staging plane
   (−50…−90 ms, mutually exclusive with part of #2). Together with a fused gate_up→SiTU→Q8
   epilogue and dense dot2-f16, a defensible end-to-end target is **~2,000–2,250 tok/s**
   (from 1,658), not 3,600 tok/s.

---

## 1. Work, geometry and launch counts (n = 2048)

Constants (pinned by `engine/src/model.rs:83-99` and `engine.rs:12`): `D=2304`, `ff=1152`,
`top_k=8`, `n_exp=128`, 24 physical layers / 48 logical passes (8 full + 40 SWA), `NMAX=2048`.
Formats: `ffn_gate_up_exps` = IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS (13 of 24 layers IQ3),
`ffn_down_exps` = NVFP4 (20) / IQ4_NL (4), dense Q8_0/Q6_K/Q5_K/Q4_K, head Q5_K
(`bespoke-infer/cores/cherry-inkling2-vulkan/research/2026-11-29-gfx1030-roofline-audit.md` §1).

| kernel | FLOPs (2·MAC) per pass | ×48 calls | ideal @92.2 | ideal @64.2 | measured | eff (92.2 / 64.2) |
|---|---:|---:|---:|---:|---:|---:|
| gate_up (8×2304×2304) | 173.9 GF | 8.349 TF | 90.6 ms | 130.1 ms | 446.99 ms | 20.3 % / 29.1 % |
| down (8×1152×2304) | 86.96 GF | 4.175 TF | 45.3 ms | 65.0 ms | 175.50 ms | 25.8 % / 37.1 % |
| dense q/gate/o/k/v (+rel/sink/kdyn/vdyn) | ~106 GF | ~5.100 TF | 55.3 ms | 79.4 ms | 195.41 ms | 28.3 % / 40.7 % |

Total GEMM floor: **191 ms** at nominal 92.2 TOPS, **275 ms** at the measured dot4
ceiling. Measured 818 ms → maximum theoretical saving 627 ms; a realistic 95 %-of-achievable
target (~289 ms) saves **~529 ms**, taking the pass to ~653 ms / **3,135 tok/s** *only* if
attention and the non-GEMM remainder stay fixed. That is an absolute bound, not a plan.

### 1.1 Tile and grid defaults in effect

`engine.rs:407-505, 614-682, 2406-2492, 2571-2655`. Defaults at this commit: `CHERRY_MMQ=1`,
`CHERRY_MMQ_NO_XQ` unset (XQ=1), v5 ON, wave32 ON, `CHERRY_A256` unset (**OFF**),
`CHERRY_MOE_TN128` unset (**OFF**), `CHERRY_GATE_UP_SOA=1`.

| path | pipeline / specs | tile BM×BN×BK | LDS / VGPR | WGs per call (n=2048) |
|---|---|---|---|---|
| gate_up IQ3 | `gemm_mmq` v4+LUT: `[9,1,16,4,32,1,WSKIP,RAW=1,KO,1,SOA]` (`engine.rs:2628`) | 128×64×32 | 28,672 B / 128 (2 WG/CU) | 18 row tiles × ~318 items ≈ **5,719** |
| down NVFP4 | `gemm_mmq_v5`: `[11,1,16,4,32,1,WSKIP,RAW=0,KO,1,RM=4,SOA]` (`engine.rs:2622-2625`) | 128×64×32 | 15,360 B / 128 (4 WG/CU) | 18 × ~318 ≈ **5,719** |
| dense Q8/Q6 | `gemm_mmq_v5`: `[fmt,0,16,8,TK=64,ks,WSKIP,0,KO,1,RM=4]` (`engine.rs:2435-2440`) | 64×128×64 | 26.1–28 KiB / 128 (2 WG/CU) | e.g. q 48×16 = 768; k/v 16×16=256 |
| fallback | `gemm2` TM=128/TN=64/TK=16 RAW, non-MMQ formats | 128×64×16 | 20,992 B (gu) / 26,112 B (dn) | same row/token tiling |

Wave32 (8 waves/WG) at 5,719 WGs = ~572 waves/CU for gate_up — the machine is never
starved of work; its problem is per-wave efficiency. Dense split-K (`engine.rs:1163-1171`)
requires `rows·ks·2 ≤ 2048`, so for `rows ≥ 128` it is 1; the `CHERRY_SPLITK_*` sweep was
already inert (`kernel-kb/records/2026-11-25_splitk-prefill-gemm-tiles_attempt01.md`).

### 1.2 MoE distribution / padding / tail

`moe_route.comp:12-46`: one 1024-thread WG counts `np = n·8 = 16,384` assignments into 128
experts, emits `(expert, list offset, count≤cap)` items via `atomicAdd`, and writes indirect
args `items[1..3] = (row_tiles, item_count, 1)`; `combine.comp`, `gather.comp`,
`conv_precombine.comp` consume the output rows. Per expert: mean `μ=128`, `σ=√(128·127/128)=11.27`.
With `cap=TN`:

| TN | `E[ceil(C/TN)]` | padded slots | useful fill | padding waste | weight decode repeats |
|---:|---:|---:|---:|---:|---:|
| 32 | 4.482 | 18,343 | 89.3 % | 12 % | 4.48× |
| **64 (shipped)** | **2.482** | **20,258** | **80.6 %** | **24 %** | **2.48×** |
| 128 (`CHERRY_MOE_TN128`) | 1.482 | 24,281 | 67.5 % | 48 % | 1.48× |

So TN128 wastes more *dot* work but performs **1.68× fewer weight decodes per useful token**
(`2.482·728/128 = 14.1` vs `1.482·932/128 = 10.8` static instructions per useful token per
32 K). IQ3 is decode-heavy, so TN128 wins on instruction count, not on fill. `WSKIP`
(`gemm_mmq_v5.comp:512,549,563`) skips whole wave32 waves of tail items; with cap 64 and wave
coverage 8 tokens/wave it helps only the last item of an expert.

### 1.3 Arithmetic intensity / VRAM

Per gate_up WG: weights `128·2304·98/256 = 112.9 KiB` (IQ3 = 98 B/256 weights = 3.06 bpw),
XQ activations `64·2304·40/32 = 184.3 KiB` (Q8_1 = 1.25 B/value), outputs
`64·128·4 = 32 KiB`; **AI ≈ 37.7 MFLOP / 297 KiB ≈ 127 FLOP/B**, below the 182 FLOP/B
FP32/DGM crossover, but XQ (23.6 MB = 22.5 MiB) and one layer's weight set are L2/IC-resident across
replays, so DRAM is not the limiter: 447 ms corresponds to only ~70 GB/s of unique weight
traffic. `gsplit` is 16.8 MiB (`engine.rs:1677`), `xq` 23.6 MB (`engine.rs:1680`).
Fused `b.gu` traffic if split: `2048·8·2304·4 = 151 MB/pass × 48 = 7.25 GB` (~14 ms write +
read at 507 GB/s before cache). The whole weight set is ~10.9 GiB; a persistent i8 copy of the
MoE weights would add ~8–10 GiB and **does not fit** — only per-chunk staging is viable.

---

## 2. Why 20–28 % of peak: first-principles RDNA2 analysis

### 2.1 Exact instruction budget per MAC (final ACO ISA, from the forensics report §5)

Counts are per thread per `TK=32` K-step on identical clock/driver; `dot4` = 4 MAC = 8 FLOP.

| kernel | total instr | dot4 | non-dot instr | VALU incl dots | non-dot VALU | LDS reads / writes | barriers | `s_waitcnt` | instr/MAC | non-dot instr/dot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gate_up IQ3 `RAW=1,RN=4` | 728.4 | 256 | 472.4 | 535.4 | 279.4 | 72.75 / 6.75 | 1.25 | 33.75 | **0.711** | **1.85** |
| gate_up IQ3 `RAW=0,RN=4` | 605 | 256 | 349 | 461 | 205 | 60 / 5 | 1 | 30 | 0.591 | 1.36 |
| down NVFP4 `RN=4` | 719 | 256 | 463 | 556 | 300 | 74 / 5 | 1 | 36 | **0.702** | **1.81** |
| dense Q8_0 `RN=8` | 932 | 512 | 420 | 747 | 235 | 72 / 7 | 1 | 42 | **0.455** | **0.82** |
| dense Q6_K `RN=8` | 1,217 | 512 | 705 | 1,000 | 488 | 76 / 7 | 1 | 51 | 0.594 | 1.38 |

**IQ3 gate_up, per 1,024 MAC / 256 dots:**
- 256 `v_dot4_i32_i8` → 0.25 dot/MAC (the irreducible issue).
- `stage()` = 121 VALU + 33 SALU + 3 VMEM + 12 LDS reads + 5 writes; it decodes 16 IQ3
  values per thread-half: `rb16`, 2× `WT[]` LDS lookups, 2× `SM[]` sign masks, 4×
  `apply_sign_mask4` (`xor`, `add`, `and` = 3 ALU each), `aux` shifts, f16 unpack, scale
  multiply. ≈ **7.6 VALU per decoded weight**, amortized to 0.118 VALU/MAC over RN=4 tokens.
- raw superblock loader = 52.6 VALU + 30.3 SALU + 3.25 VMEM + 1.75 SMEM + 1.875 waits,
  amortized 1/8 K-steps (0.051 VALU/MAC), plus 689 instructions per 256-K superblock with
  26 global loads and 14 scalar loads (`gemm_mmq.comp:117-161,448-488`).
- dot/flush block = 360 VALU, of which 256 dots and 104 others: **32 `cvt_f32_i32` +
  32 `mul_f32` (ws·xs) + 32 `fmac_f32`** + loop/index ALU. This flush is unavoidable at
  signed-i8 granularity: `iacc` must cross into f32 once per 32-K block.
- 33.75 waitcnt sites/step (0.132/dot), 1.25 barriers/step, 72.75 LDS reads/step.

**NVFP4 down:** half-scale formats flush twice per 32 K: **64 converts + 64 scale multiplies +
64 FMACs = 192 FP instructions beside 256 dots** (75 % extra FP issue). The 256-entry paired
byte LUT already removed 12 of 16 LDS reads per half (`gemm_mmq_v5.comp:42-43,533-537`);
the remaining cost is converts, not decode. No RAW loader, 15.4 KiB LDS → 4 WG/CU: this is
why down beats gate_up despite the same 0.70 instr/MAC.

**Dense:** Q8_0 has 192 FP flush instructions per 512 dots; Q6_K has 384 (two 16-value halves,
`HALF_SCALE`). v5's RM=4/TN=128 tile and TK=64 halve the stage repetitions and barriers;
the dot share rises to 55 %, hence 26.1 TFLOPS. Q4_K additionally pays a `Wm·Xsum` min-term
flush per block (`gemm_mmq_v5.comp:474-479`) and an extra scale dword in every Q8_1 block.

**Dual issue:** RDNA2's VALU can dual-issue limited integer/FP pairs only when there is no
data dependency. Here every dot result feeds `iacc +=`, every `iacc` feeds `cvt`, and LDS
loads feed dots; the chain is strictly dependent. The claimed `ds_read_b128` in shader
comments is stale — forensics §6 measured **zero** `ds_read_b128` (ACO emits `ds_read_b64`);
`ivec4` declarations alone do not change that.

### 2.2 Tile / LDS / banks / occupancy

| shape | tile | LDS breakdown | WG/CU | wave32 waves/SIMD | limit |
|---|---|---|---:|---:|---|
| gate_up v4 RAW1 RN4 | 128×64×32 | Wi 8,192 + Ws 1,024 + Xi 4,096 + Xs 512 + WT 1,536 + SM 1,024 + RW 12,800 + RMIS 512 = **29,696 B** (shaderstats 28,672) | 2 | 4 / 8 | **LDS** (VGPR 128 would allow 8) |
| gate_up A256 RN4 RAW0 TK64 | 64×64×64 | ~20,992 B (no RW/RMIS) | 3 | 6 / 8 | LDS |
| TN128 v5 RN8 RAW0 TK32 | 64×128×32 | ~15,872 B (Wi 4,096, Xi 8,192, Xs/Ws 1,024, tables 2,560) | 4 | 8 / 8 | balanced |
| down NVFP4 v5 RN4 | 128×64×32 | 15,360 B | 4 | 8 / 8 | balanced |
| dense v5 RN8 TK64 | 64×128×64 | 26,112 B (Q8_0) / 28,672 B (Q6_K): Wi 8 KiB, Xi 16 KiB, scales 1–2 KiB | 2 | 4 / 8 | LDS |

LDS bank conflicts are **not the dominant term** in the shipped dot loop: `Wi[b][k4][row]`
is row-contiguous, 4-row groups are read by `tx`, and duplicate `ty` lanes broadcast the same
address; `RWW=25` (odd) was chosen to decorrelate IQ3 raw rows. The measurable defect is
**72.75 LDS reads per thread per step**, not their bank pattern. Random `WT`/`SM` lookups can
conflict (gfx803 measured a 0.6× sign-mask table), but enlarging the merged LUT to 16 KiB
halves residency and is a recorded dead end.

### 2.3 MoE work stealing / split-K

`moe_route` builds a fixed item list; there is **no dynamic work stealing** — a persistent
WG cannot pick up another expert's tail. Each `(expert, row tile, token item)` is an
independent WG with its own decode. Split-K was measured inert (`rows·ks·2 ≤ 2048` fails for
`rows=2304`, and the 2026-11-11 sweep showed 4.77–4.80 s at any tile cap). Increasing gsplit
to 37.7 MiB for `ks=2` would add a `ksum` over `2048·2304` floats per call and double the
weight staging traffic for no proven benefit: reject.

### 2.4 Formats, fusion and chunk residency

- **Pre-unpack:** converting IQ3 to i8 in VRAM costs ~8–10 GiB (does not fit with the 4 GiB KV
  pool); converting *per active chunk* into a 8-expert staging plane costs ~42 MB/layer and can
  be amortized over 18 row tiles × 2.48 token items. The failed `WTf` constant-table path
  (`deadends.md` 2026-11-28; KL 14.5) proves a byte-layout oracle is mandatory.
- **Cooperative LDS dequant** already exists (`RAW=1`); its 689-instruction loader is the
  target, not the idea. `SOA=1` (`model.rs` load-time repack) made field reads aligned but did
  not remove the decode math.
- **Fused gate+up+act+Q8:** `situ_q8.comp:23-62` already fuses SiTU→Q8_1 **after** gate_up;
  it does not fuse the g/u row pair itself, so `b.gu` (151 MB/pass) still round-trips.
- **Chunk size / IC:** n=2048 gives 5,719 MoE WGs and XQ=23.6 MB (22.5 MiB, IC-resident). Raising the
  chunk further halves no decode work — weight bytes per expert chunk are constant while
  token items grow linearly — and 2048 is already the ring/scratch cap with a documented
  TDR history (`deadends.md` 2026-11-30, 2026-11-27). Do not chase chunk 4096.

---

## 3. Ranked proposals (ms saved on n=2048, `[INFERENCE]`)

| # | proposal | est. ms saved | confidence | decode regression risk |
|---:|---|---:|---|---|
| 1 | Enable A256 + TN128 MoE tiles (`CHERRY_A256=1`, `CHERRY_MOE_TN128=1`) | **95–150** | high (bit-exact already proven; timing A/B pending) | none (prefill-only gate) |
| 2 | Expert-stationary persistent GEMM: decode weights once per expert row tile, stream all token items | **40–90 incremental** | medium | none (new prefill shader) |
| 3 | Per-chunk cooperative pre-unpack IQ3 → signed-i8 staging plane | **50–90** (overlaps #2) | medium | none if scratch regions separate |
| 4 | Fuse gate/up row pair → SiTU → Q8_1 in the gate_up epilogue | **25–45** | medium-high | decode `situ` path untouched |
| 5 | Dense `v_dot2_f32_f16` via `GL_EXT_spirv_intrinsics` (f32 accumulate) | **40–70** | medium (driver/ISA gate) | none (decode uses mmv7 dot4) |
| 6 | Register-fragment + K-fragment prefetch to the A256/NVFP4 tiles | **25–50** (overlaps #1/#2) | medium | none |
| 7 | Dense projection uber-GEMM (one indirect dispatch for q/rel/gate/sink/k/v/kdyn/vdyn) | **15–30** | medium | none (decode group unchanged) |
| 8 | `x_quant` `NEED_SUM` + producer-fused Q8_1 (`CHERRY_XQ_FUSE` promotion) | **8–20** | high for mechanism, low for wall | must keep 40 B layout for decode |
| 9 | ISA-gated LDS load/vectorization pass (`ds_read_b64` → wider, bank swizzle) | **10–25** | low (prior b128 attempt failed) | none |
| 10 | Adaptive TN32/64/128 per expert from `moe_route` counts | **10–25** | medium | none, replay-key work required |

Totals are **not additive** (1–3, 6, 10 share the same mechanism). A realistic combined
GEMM budget is 400–550 ms (−270…−420 ms), i.e. prefill ~760–910 ms → **2,250–2,700 tok/s**.

---

## 4. Detailed proposals

### #1 — Enable the already-correct A256 / TN128 MoE tiles

**Files/lines.** `engine/src/engine.rs:485-499` (`mmq_a256()` currently requires
`CHERRY_A256=1`), `:614-682` (`moe_tn128()`, `moe_gu()/moe_dn()`, `moe_gu_rows()`,
`moe_dn_rows()`), `:2594-2626` (`gemm_moe` arm selection), `:4378-4387` (prefill route/tiles);
shader `engine/shaders/gemm_mmq_v5.comp:228-350,390-488` (RAW0/A256 staging and dots).
Toggle: `CHERRY_A256=1 CHERRY_MOE_TN128=1` (both default OFF).

**Root cause.** v4+LUT gate_up keeps `RAW=1` (12.8 KiB RW + 689-instruction loader), 28.7 KiB
LDS → 2 WG/CU, and 2.48 token items/expert; v5 with `RM=8,TN=64,IQ3` was measured 160 VGPRs
and lost by 14 % to v4.

**Mechanism.** `A256` = `RM=4,TM=64,RN=4,TN=64,TK=64,RAW=0`: 80 VGPRs, no RW/RMIS,
~21 KiB LDS (3 WG/CU); `TN128` = `RM=4,TM=64,RN=8,TN=128,TK=32`: 128 VGPRs, ~15.9 KiB
(4 WG/CU) and a 1.68× reduction in weight-decode repetitions. `moe_route` row tiles drop
from 18 to 18/36 and must match the shader tile exactly (the record documents a real NaN bug
when they do not, `deadends.md` 2026-11-25).

**Math.** Gate_up instruction-per-useful-token drops 14.1 → 10.8 (−23.6 %); occupancy 4 →
6–8 waves/SIMD; recorded A256 gain +14.8 % on ragged gate_up shapes. Gate_up
`447 → 350–365 ms` (**−82…−97 ms**); down `175 → 145–160 ms` (**−15…−30 ms**). The two
toggles compose: `moe_gu_rows` returns 64 for both, so no tile mismatch.

**Risk / VRAM / accuracy.** Byte-identical logits at 181/1,024/2,048 rows were already
verified (`kernel-kb/records/2026-11-30_mmq-v5-moe-tn128_attempt01.md`); zero extra VRAM;
the only missing gate is a quiet-card latency A/B (prior A/B was contaminated by a co-resident
benchmark). Must confirm `--filter gemm_mmq` and full forward bit-parity in the same binary.

**Decode interaction.** Both predicates are prefill-only (`xdiv`/`tn` gates inside
`gemm_moe`); decode's `mmv/mmv6/mmv7` choices and `q4_pf` regions are untouched. Env toggles
are static per process, so replay keys do not need a new bit.

### #2 — Expert-stationary persistent MoE GEMM (kill repeated weight decode)

**Files/lines.** New `engine/shaders/gemm_mmq_v5_persist.comp` derived from
`gemm_mmq_v5.comp:228-350,490-600`; `engine/src/engine.rs:2552-2569` (`moe_route` item
format), `:2574-2655` (`gemm_moe` indirect dispatch), `:4378-4387`.

**Root cause.** A WG is `(expert, row tile, token item)`. It decodes 128 rows × 32 K into LDS
for **only 64 or 128 tokens**, then exits. `moe_route` has no work-stealing; the same expert
weight block is decoded `E[items]=2.48` times (TN64) per layer.

**Mechanism.** Reassign one WG to `(expert, row tile)` and let it iterate the expert's token
items: stage/decode the 32-K weight tile once, then loop token items, reusing `Wi/Ws` in LDS
while only `Xi/Xs` change. Keep the K-major accumulation order per `(row, token)` identical by
resetting `g_acc` per item and using the same scale-flush points. Grid stays 18×128=2,304 WGs
(≥28 WGs/CU), enough to fill the GPU; use a device-built per-expert item count from
`moe_route` and no grid barrier.

**Math.** Removes `(2.482−1)/2.482 = 60 %` of the 121+52.6 VALU/step staging work and most
RW global loads: gate_up `447 → 355–380 ms` standalone, **−67…−92 ms**; incremental after
#1 (TN128 item factor 1.482) **−40…−60 ms**. Down (NVFP4 `stage()` ~102 VALU/step) gains
less: **−10…−25 ms**.

**Risk / VRAM / accuracy.** Bit-exact is achievable because the dot order, K order and scale
flushes are unchanged; the risk is a subtle register/WAR race between item loops and the
double-buffer barriers. No new VRAM (uses existing `plist/items`). Must pass
`selftest --filter gemm_mmq`, short/deep KL and 32k byte-parity.

**Decode interaction.** Separate pipeline and prefill-only dispatch; no decode kernel,
scheduler, or replay key touched.

### #3 — Cooperative per-chunk pre-unpack of IQ3 to signed i8

**Files/lines.** New `engine/shaders/iq3_unpack.comp`; `gemm_mmq_v5.comp:274-308` replaced by
an i8 global load path behind `UNPACK=1`; `engine/src/engine.rs:2574-2655,1680` (staging
arena), `gemm_mmq_v5.comp:56-66` LDS layout.

**Root cause.** The 256-entry grid LUT + sign-mask LUT decode is 121 VALU/step plus random LDS
lookups; no pre-unpacked copy exists because a full-model i8 expansion (~+8–10 GiB) cannot fit.

**Mechanism.** One prep dispatch per visited expert (8 experts/chunk) expands the active
IQ3 rows into a scratch plane of packed signed i8 (exact grid bytes, signs applied) plus the
existing per-32 `ws` scale, using the *same* arithmetic as `dq.glsl:163-173` / `gemm_mmq_v5.comp:274-308`.
The GEMM then stages coalesced `uint` words from that plane (like Q8_0), removing `WT`, `SM`
and `apply_sign_mask4` from the hot loop. Scratch `8 × 2304 × 2304 B = 42.5 MB` per layer,
reused across all 18 row tiles × items; add ~64 B page slack (`deadends.md` 2026-11-24).

**Math.** Removes ~121 VALU + ~14 LDS reads + 2 random table lookups per 32-K step; at
0.711 instr/MAC, a 20–30 % instruction cut is plausible: gate_up `447 → 350–395 ms`
(**−52…−97 ms**), overlapping #2. Extra traffic 42.5 MB ×48 = 2.0 GB ~4 ms at 507 GB/s,
so net saving stays positive.

**Risk / VRAM / accuracy.** The failed `WTf` constant-table attempt (KL 14.5, top-1 0.016)
means **a standalone byte oracle for the unpacked plane is mandatory** before wiring. The
staging plane must be bit-exact to the current WT+SM decode; keep the per-block scale in f32
(no requantization, no new KL). VRAM +42.5 MB (fits within the ~580–640 MiB free budget on
cherry). Decode interaction: scratch must be disjoint from `b.xq` / `Q4_PF_MAX` region; no
decode kernel is modified.

### #4 — Fuse gate/up row pair + SiTU + Q8_1 in the gate_up epilogue

**Files/lines.** `engine/shaders/gemm_mmq_v5.comp:501-599` (epilogue), `situ_q8.comp:23-62`,
`engine/src/engine.rs:4378-4433` (current gate_up → situ_q8 → down chain).

**Root cause.** `ff=1152` and `2·ff=2304` are both multiples of 64, so gate row `m` and up row
`m+1152` fall in tiles 18 apart, but they are computed in separate WGs. `b.gu` (151 MB/pass)
is written, read by `situ_q8`, then Q8 blocks are written to `b.xq` and read again by down.

**Mechanism.** Give each WG two row tiles (`m0` and `m0+ff`) with the same token columns.
Keep the gate accumulator in registers while computing the up tile, apply `situ_act`
(`situ.glsl`) in the epilogue and emit the exact 40-byte Q8_1 block (4-lane xor reductions,
`mx/127`, `round/clamp`) directly to `b.xq`. Down then reads XQ as it does today.

**Math.** Removes the `situ_q8` dispatch (L-034 measured −30.36 ms at 4k/chunk-2048 vs the
unfused pair) and the 7.25 GB `b.gu` round trip (≤29 ms at DRAM speed); with partial IC hits
and extra LDS staging, net **−25…−45 ms**.

**Risk / VRAM / accuracy.** LDS for two row tiles rises from ~21 to ~42 KiB → 1 WG/CU; use
`RM=2,RN=4` per half (two sequential row halves, 32+32 accumulators, max 128 VGPRs) to stay
≤32 KiB. Q8 bytes must be byte-identical to `situ_q8` (golden block comparison + KL), and
the gate/up accumulation order must not change. No VRAM growth (removes a producer).

**Decode interaction.** Prefill-only gate at `engine.rs:4407`; decode keeps the standalone
`situ` dispatch and mmv6 fused SiTU. Must not steal the decode `o` xq region (dead end
2026-12-01 o-copy epoch).

### #5 — Dense GEMM via SPV_VALVE mixed float dot (f16 in, f32 accumulate)

**Files/lines.** New `engine/shaders/gemm_mmq_v5_dot2.comp` (fork of `gemm_mmq_v5.comp:31-54,390-488`);
`engine/src/engine.rs:2419-2492` (dense arm), `:2031-2037` (pipe selection).

**Root cause.** Q8_1 X quantization adds ~0.8 % per-element error (KL 2.9e-4 measured), and
the int8 flush costs 192–384 FP instructions per 512 dots. f16 has ~0.05 % element error with
f32 accumulation, and `v_dot2_f32_f16` delivers 2 FLOP/lane/cycle with **no flush**.

**Mechanism.** Emit `OpFDot2MixAcc32VALVE` (opcode 6916, capability 6912) through
`GL_EXT_spirv_intrinsics`; ACO selects `v_dot2_f32_f16` on NAVI21 (playbook §0). Expand
Q8_0/Q6_K weight tiles to f16 in LDS, stage activations as f16, accumulate directly in the
existing `g_acc[RM][RN]`. No 1/64 scale, no ±64 clamp, no 192-instruction flush.

**Math.** Dense 5.10 TF / 38.0 TF = 134 ms vs 195.41 ms → **−61 ms**; at a conservative 32 TF
realized, −43 ms. Score **−40…−70 ms**.

**Risk / VRAM / accuracy.** Requires the driver to advertise
`VK_VALVE_shader_mixed_float_dot_product`; verify ISA (≥1 `v_dot2_f32_f16` per dot pair, 0
scalar-FMA fallback) and KL/top-1. The recorded dead end is **GLSL f16 vectors with f32
accumulators** (0 packed ops, +5.7 % wall) — this intrinsic is a different code path; do not
confuse them. VRAM unchanged. Decode interaction: dense prefill arm only; decode GEMVs and
their `q4_pf` scratch stay on mmv7 dot4.

### #6 — Deeper register + K-fragment prefetch on the new tiles

**Files/lines.** `gemm_mmq_v5.comp:354-488` (`DECL_WV/LOAD_WV/DOT_WV` macros), v4
`gemm_mmq.comp:320-394`; `engine.rs:2435-2440,2614-2626`.

**Root cause.** Forensics measured 34–51 `s_waitcnt` sites per dense step and 33.75 for IQ3
RAW; 54 LDS reads/thread/step feed a strictly dependent dot chain. The v5 macro prefetches
one `k4+1` fragment, but not a whole 128-K superblock or two `k4` ahead.

**Mechanism.** At RM=4/RN=8 (32 accumulators), reserve 32 W + 32 X fragment registers,
prefetch two `k4` ahead under static names, and issue dots only from registers while the next
tile's global loads are in flight. Keep LDS double-buffering; do not reintroduce the rolled
`jg` loop that spilled `g_acc` (`gemm_mmq.comp:386-394`).

**Math.** If 30 of the 33.75 wait sites/step are hidden, ~5–10 % of gate_up/down time:
**−25…−50 ms** gate_up, −10…−20 ms dense. Overlaps #1/#2.

**Risk / VRAM / accuracy.** ISA gate: 0 spills, VGPR ≤128, `dot4` count unchanged, fewer
`lgkmcnt` waits; bit-exact. Decode untouched.

### #7 — Dense projection uber-GEMM

**Files/lines.** `engine/src/engine.rs:3519-3548` (8 projections in one barrier-free group but
8 dispatches), `:2406-2492`; `gemm_mmq_v5.comp:490-600` (push ABI).

**Root cause.** Six-to-eight short GEMM dispatches per visit ×48 visits = ~384 launches; small
ones (`rel` 384 rows, `sink` 24) have only 6–48 row tiles and leave tail waves idle.

**Mechanism.** One indirect dispatch whose grid enumerates `(projection, row tile, token tile)`
with a compact device-side descriptor row per projection (weight base, M, K, output base).
Same tile/accumulation order per projection; XQ region shared as today.

**Math.** Even at 5 µs of launch/tail overhead per dispatch, 384 × 5 µs ≈ 1.9 ms is too small
to explain 195 ms — the real gain is wave packing (~10–15 % of the dense time): **−15…−30 ms**.

**Risk / VRAM / accuracy.** Bit-exact if per-projection row order is unchanged; descriptor
buffer ~1 KiB; no decode change (L1071 decode group is separate).

### #8 — `x_quant`: drop the unused sum and fuse at the producer

**Files/lines.** `engine/shaders/x_quant.comp:26-57` (always computes/stores `sum`),
`engine/src/engine.rs:2284-2301,2303-2366` (regions), `engine/src/engine.rs:560-562`
(`xq_fuse_on()`, `CHERRY_XQ_FUSE`, default OFF) and `:2309-2336` (`fused_xq_regions()`);
`engine/LOG.md` L-047; `rmsnorm.comp` epilogue (correct fusion site per `deadends.md` ROI #12).

**Root cause.** 7 scalar adds + 2 DPP adds + one 40-byte block store dword per Q8_1 block for a
`sum` only Q4_K consumes; separate `rmsnorm → barrier → x_quant → barrier → GEMM` chain.

**Mechanism.** Add `NEED_SUM` specialization; keep the 40-byte layout (decode compatibility);
promote the already-implemented `CHERRY_XQ_FUSE` after its gates, never fuse into
`ctrl_post_w4`/decode `mix_b` (proven wrong output/reader).

**Math.** ~8–10 % off `x_quant` itself plus 1 dispatch/barrier per visited norm group:
**−8…−20 ms** at n=2048.

**Risk / VRAM / accuracy.** Q8_1 bytes must stay byte-identical; decode's `q4_pf` regions must
keep their `Q4_PF_MAX` offset. No VRAM growth. Decode path unchanged if fusion is gated to
prefill.

### #9 — ISA-gated LDS/vectorization cleanup

**Files/lines.** `gemm_mmq_v5.comp:31-54,356-488`, `gemm_mmq.comp:56-66,317-384`; prior
forensics §6; dead end 2026-11-28 (SWIZZLE 4/8 no ≥3 % win).

**Root cause.** 72.75 LDS reads/thread/step and zero `ds_read_b128`; array-of-int LDS and
4-row fragment reads force `ds_read_b64`, and the raw RW stride is optimized for bank
decorrelation, not vector width.

**Mechanism.** Try one ISA-gated candidate: `ivec4` fragment arrays with an explicit 16-byte
load, padded row pitch (power-of-two + 1), and ACO verification. **Do not claim a win without
counting `ds_read_b128` in final ISA**; gemm2 already proved `ivec4`-only does not do it.

**Math.** If LDS issue drops 25 %, ~10–25 ms; otherwise 0. Low confidence by construction.

**Risk / VRAM / accuracy.** Bit-exact by data layout if indices are correct; LDS may rise and
drop residency. Decode untouched.

### #10 — Adaptive TN per expert from routing counts

**Files/lines.** `moe_route.comp:12-46` (already knows `cnt[e]`), `engine.rs:2552-2569,2574-2655`
(indirect args), `gemm_mmq_v5.comp` (RN specialization).

**Root cause.** TN64 wastes 24 % of tokens; TN128 wastes 48 %, but the optimum depends on
`cnt[e]`: TN32 gives 89 % fill for sparse experts at the price of 4.48× weight staging.

**Mechanism.** Emit two/three item lists keyed by `cnt[e]` threshold (e.g. `cnt ≤ 80 → TN32`,
`80 < cnt ≤ 160 → TN64`, else TN128) and dispatch three pipelines from the same `moe_route`
WG through three indirect arg blocks; no CPU readback, no grid barrier.

**Math.** Model tokens per useful stage: TN64 51.6, TN128 86.4; per-expert routing selects
the smaller TN for low-count experts. Expected saving **−10…−25 ms** over a single TN after
#1/#2.

**Risk / VRAM / accuracy.** Three PSO variants per format, replay keys must include the split
(static per process, so no dynamic pushes); bit-exact outputs (different tile order per expert
does not change a pair's dot order). Decode untouched.

---

## 5. Do-not-retry list (grounded in `kernel-kb/deadends.md`)

- **No packed-f16 GEMM from GLSL `f16vec4` tiles with f32 accumulators**: 0 packed ops,
  −4.4 % at 32k; same for SWIZZLE 4/8 (2026-11-28). Use the SPV intrinsic (#5) or nothing.
- **No per-token `Xabs` prescale / float-bit atomics**, no `WTf[2*gi+(p&1)]` constant table
  (2026-11-28: KL 14.5, top-1 0.016). The byte layout is not understood; use a byte oracle.
- **No `CHERRY_GEMM2_F16` default flip**: +5.7 % at 32k even after correctness fixes.
- **No down tile `tx=64` in gemm2**: 512 rows staged into a 256-row LDS slice → NaNs; the
  apparent 33 % win was garbage production (2026-11-25).
- **No split-K cap increase / tile sweep without logits in the same command.**
- **No enlarged 16 KiB signed IQ LUT** without first fixing residency: gate_up LDS would go
  from 28.7 to ~43 KiB → 1 WG/CU.
- **No 2.5M+ row prefill** (ring timeouts), no chunk 4096, no host-side CPU grid choice on a
  recorded/replayed dispatch.
- **No decode grouped MoE for spec=2** and no cross-verify-row shared selection: bit-identity
  is a hard requirement.
- **No `i8` full-weight pre-unpack in VRAM**: +8–10 GiB breaks the KV/VRAM budget.
- **W4A4 / `v_dot8_i32_i4`** (133.7 TOPS) is not ranked: 4-bit activations increase Q8_1's
  per-element error ~16×; the llama.cpp RDNA2 experiment was quality-neutral at best.

---

## 6. Verification protocol (mandatory before any adoption)

1. **Static gates:** `glslc -O --target-env=vulkan1.3` + `spirv-val` for every spec combo;
   `RADV_DEBUG=shaders,shaderstats`: expected dot4 count, no scalar fallback, 0 spills,
   LDS/VGPR within budget, actual `ds_read_b128` count if claimed.
2. **Kernel correctness:** `selftest --filter gemm_mmq` (0 FAIL, 0 nonfinite), plus a byte
   oracle against `dq.glsl` for any new unpacked/expanded weight plane.
3. **Model correctness:** short KL/top-1 vs `short.ref.f32` (dKL ≤5e-4, top1 ≥0.985),
   deep 32k paired dumps, `spec-check --widths 0,1,3,7` (0 mismatches) to prove decode
   invariance, `AUX_NO_REPLAY=1` for every arm sweep (replay cache otherwise freezes arm 0).
4. **Timing:** interleave 3+ runs per arm at chunk 512/1024/2048, paired with before/after in
   the same binary; compare `AUX_PROF` per-label GPU ns **and** end-to-end wall; 16k prefill
   must not regress.
5. **Acceptance math:** with measured GEMM totals `G`, prefill wall ≈ `1182 − (818 − G)` ms
   if the non-GEMM 364 ms is unchanged. `G=550` → 914 ms (2,241 tok/s); `G=400` → 764 ms
   (2,680 tok/s). Anything beyond that requires attacking attention/remainder, not these GEMMs.

---

## Appendix A — files read

- Shaders: `gemm2.comp`, `gemm_mmq.comp`, `gemm_mmq_v5.comp`, `dq.glsl`, `dq16.glsl`,
  `x_quant.comp`, `situ.comp`, `situ_q8.comp`, `moe_route.comp`, `moe_pair_order.comp`,
  `router.comp`, `gather.comp`, `combine.comp`, `conv_precombine.comp`, `common.glsl`.
- Host: `engine/src/engine.rs` (dispatch/tuning/gates/scratch), `engine/src/tune.rs`
  (mat-vec-only tuner; **prefill GEMM tiles are env constants, not autotuned**),
  `engine/src/model.rs`, `engine/build.rs`, `engine/LOG.md`, `engine/SPEC.md`, core `README.md`.
- KB: `kernel-kb/README.md`, `deadends.md`, `index.md`, `hardware/gfx1030/*`, records
  `2026-11-25_splitk-prefill-gemm-tiles`, `2026-11-28_gemm2-attn-pf_fp16-lds-staging`,
  `2026-11-28_l023b-unified-prefill-leap`, `2026-11-29_gemm-mmq-dot4`,
  `2026-11-30_mmq-v5-moe-tn128`, `2026-11-30_mmv7_q8-dot4`, `2026-11-30_mmv7-q5-q6-dot4`.
- Prior research: `bespoke-infer/cores/cherry-inkling2-vulkan/research/2026-11-29-gfx1030-roofline-audit.md`,
  `2026-11-29-gemm-mmq-v5-isa-analysis.md`, `2026-11-29-gfx1030-90pct-prefill-playbook.md`.

## Appendix B — assumptions and open measurements

- NMAX was 1024 and the dot4 ceiling was taken as 64.2 TOPS in the 2026-11-29 documents;
  this audit uses the owner's current NMAX=2048 and nominal 92.2 TOPS, and explicitly
  separates nominal from measured dot4 issue.
- Per-kernel wall attribution comes from `AUX_PROF` labels; group-tag overlap means absolute
  tag sums can exceed wall, but the three GEMM labels are single dispatches per call and are
  directly comparable.
- All estimated savings assume the non-GEMM 364 ms and attention stay constant and that
  instruction-count reductions translate to wall time; the A/B protocol above is what turns
  them into facts.
