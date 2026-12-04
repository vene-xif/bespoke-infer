# Spec: dense Q8_0 prefill GEMM — register-resident X fragments (`REGX`), fmt == 2 only

**Date:** 2026-12-01 · **Target:** `bespoke-infer/cores/cherry-inkling2-vulkan` (RX 6900 XT, gfx1030/RDNA2, RADV wave32)
**Input:** `scratch/research_dense_mmq_roofline.md` (Lever #1 + Lever #2).
**Repo state:** read-only task. No repo file was edited; only this scratch spec was written.

---

## 0. Decisions up front

1. **Occupancy premise in the request is wrong; use the table in §2.** gfx1030 has **1024 VGPR per SIMD32 (wave32)**, not 512, and wave32 VGPR allocation granularity is **16** (not 8). `128 VGPR → 8 waves/SIMD → 4 WGs/CU` for a 256-thread WG; `168 VGPR → 5 waves/SIMD → 2 WGs/CU`, not 3. The cliff that costs a WG/CU starts at **161 VGPR**, not 168. Dual accumulators are safe only if the compiled shader stays **≤160 VGPR**; target ≤144.
2. **Lever #1's sketch undercounts the X data.** A dot thread consumes **64 X dwords per 32-K block** (8 tokens × 8 `kk` positions), not 8. Keeping X in the *loading* thread's registers requires either a 16× global-load amplification or 4 dynamic shuffles per `kk`; neither raises the dot fraction. To get the promised LDS cut **without losing instructions**, the XQ payload must be written in a **dot-thread-major (transposed) layout** by a gated producer variant. That is the primary design below.
3. **Lever #2 can be combined**, but only as a second, separately measured opt-in with a hard VGPR ceiling. It does not change LDS, grid, push ABI, barriers or accumulation order.
4. Everything is a boot-time, strict `0`/`1`, default-`0` opt-in behind replay bits 24 (`REGX`) and 25 (`DUAL`). Decode and `spec == 2` verify stay byte-identical and on the current replay key.

---

## 1. Verified baseline (what we are changing)

Measured `RADV_DEBUG=shaderstats` on the owner's card for the current dense `FMT=2 / RM=4 / RN=8 / TK=64 / KS=1 / XQ=1 / wave32` specialization (`/tmp/mmq-promote-20261130/stats/after_v5_q2_tk64_wave32.log`, corroborated by `/tmp/mmqv6-isa-v5/q2_rm4_rn8.shaderstats`):

| field | value |
|---|---:|
| SGPRs | 108 |
| VGPRs | **128** |
| Spilled SGPRs / VGPRs / Scratch | 0 / 0 / 0 |
| LDS size | **27,648 B** (declared 27,648: `Wi` 8,192 + `Ws` 1,024 + `Xi` 16,384 + `Xs` 2,048; dummy arrays eliminated) |
| Subgroups per SIMD | 8 (wave32) |
| Instructions / VALU / VMEM | 1,683 / 1,036 / 61 |

Array declarations: `gemm_mmq_v5.comp:33-38` with `BUF=2, K4=16, NK=2, TM=64, TN=128, HALF_SCALE=false, MIN_TERM=false`.
Dispatch: `engine.rs:2760-2814` — `grid=(rows/64, n/128, ks)`; q/gate/o = 768 WGs at 2048 tokens, k/v = 256 WGs.
`FMT=2` has no integer unpack in staging (`v5:236-247`): only `2×b32h` + one `f16` scale per row per 32-K block.

Instruction budget per thread per 64-K step (from the ISA analysis in the input research): 512 `v_dot4_i32_i8`, ~192 scale-flush ops, ~4 `ds_read_b64` per `kk` for X (64 per step total), ~16 `Xs` reads, ~10 X LDS writes, one barrier. **LDS is the limiter: 65,536/27,648 = 2 WGs/CU**, while 128 VGPR would allow 4.

---

## 2. Exact gfx1030 occupancy math (corrected)

Authoritative sources:

- LLVM `AMDGPUBaseInfo.cpp` `getVGPRAllocGranule`: for `hasGFX10_3Insts` (gfx1030) it returns **16 for wave32, 8 for wave64**; `getNumWavesPerEUWithNumVGPRs` = `min(1024 / alignTo(N,16), MaxWaves)`.
- LLVM `AMDGPUTargetParser.cpp` `getTotalNumVGPRs`: gfx10 non-1536-VGPR parts get **1024 (wave32)** / 512 (wave64).
- GPUOpen, *Occupancy explained*: **RDNA2 has 16 wave slots per SIMD**; occupancy is waves/SIMD ÷ 16.
- Local `bespoke-infer/cores/cherry-inkling2-vulkan/research/2026-11-29-gfx1030-90pct-prefill-playbook.md:227-236` agrees on 1024 dwords/SIMD and `1024/N` waves, but omits the gfx10.3 granule-16 rounding.
- LLVM `AMDGPUTargetParser.h:216-225`: gfx1030 LDS = 128 KiB per WGP, **64 KiB addressable per WG**, i.e. 64 KiB/CU for occupancy.

For a **256-thread WG = 8 wave32 = 2 wave32/SIMD** (4 SIMDs per CU), WGs/CU = `min(floor(1024/align16(N)), 16) / 2`, capped by `floor(65536/LDS_WG)`.

| VGPR/thread | alloc'd | waves/SIMD | WGs/CU by VGPR |
|---:|---:|---:|---:|
| 64 | 64 | 16 | 8 |
| 96 | 96 | 10 | 5 |
| 112 | 112 | 9 | 4 |
| 120–128 | 128 | 8 | **4** |
| 129–144 | 144 | 7 | 3 |
| 152–160 | 160 | 6 | **3** |
| **161–192** | 176/192 | **5** | **2** |
| 208–256 | 208–256 | 4 | 2 |
| 272–336 | 272–336 | 3 | 1 |
| 352–512 | 352–512 | 2 | 1 |
| >512 | — | 1 | **0 — 256-thread WG cannot launch** |

LDS side: 27,648 B → 2 WGs/CU; 18,432 B → 3; **9,216 B → 7**. After REGX the limiter is VGPR, not LDS.

**Consequences for the two levers:**

- REGX alone at ≤128 VGPR → **4 WGs/CU** (2× today). Measured shaderstats must report `Subgroups per SIMD: 8`.
- REGX + DUAL at 144–160 VGPR → **3 WGs/CU** (1.5× today), 6 waves/SIMD. Still a net occupancy gain.
- **161 VGPR is the hard stop.** 168 rounds to 176 → 5 waves → 2 WGs/CU: all occupancy gain is lost. Any spill/scratch is an automatic reject.
- Do not use the request's numbers (128 = 2 WGs/CU, 168 = 1 WG/CU); those describe a 512-VGPR/SIMD machine (RDNA1), not gfx1030.

---

## 3. Why the research sketch needs a corrected dataflow

`dots_jg` (`v5:427-518`) threads own `RM=4` rows (`tx*4..+3`) and 4 tokens (`jg*64 + ty*4 + j`, `j=0..3`); with `RN=8` there are two `jg` calls. Per 32-K block that is **8 tokens × 8 `kk` positions = 64 X dwords/thread**, each reused across 4 rows.

`stage_x_q` (`v5:156-193`) instead loads 4 dwords/thread/block (2 tokens × 2 positions, 4 lanes/token). Therefore:

- "one thread owns 8 tokens; 8 dwords per k-group" is short by 8×. Those 8 registers can feed only one of the eight `kk` positions.
- Making the dot thread load its own 64 dwords/block from canonical 40-B Q8_1 rows would issue **128 scalar global loads per 64-K step** (vs 4 with `stage_x_q`); sectors stay similar (all 16 `tx` lanes broadcast) but VMEM issue cost grows by ~120 instructions/step — worse than the 64 `ds_read_b64` it removes.
- Redistributing via `subgroupShuffle` costs 4 shuffles/`kk` (128/step), also a net instruction loss on an already issue-mix-bound kernel.

**Primary design:** change only the *layout* of the prefill XQ scratch for the REGX arm so each dot thread can load its 4 tokens' `kk` fragment with **one `uvec4` load**. 32 vector loads + 4 scale-vector loads per 64-K step remove ~64 X LDS reads, ~16 scale reads and ~10 X LDS writes. The quantization bytes are unchanged; the producer is a gated `x_quant` variant writing the same `q[]`/`dx` to a second, device-local scratch plane.

A fallback "canonical XQ, scalar loads" variant is described in §9 for the case where the owner forbids the producer change; it is expected to lose on issue count and must not be adopted without an A/B win.

---

## 4. XQ2 layout (new scratch plane)

Canonical `x_quant` output (`x_quant.comp:3-5,50-56`): `xq[row][kb]` = 40 B (8 dwords of `q`, `dx` at +32, `sum` at +36).

REGX plane `XQ2`, one 144-B record per **(4-token group, 32-K block)**:

```
record(tg, kb) = 144 B, 16-B aligned:
  bytes   0..127:  XD[8][4]  -- 8 u32 dwords, each 4 tokens' q for kk = 0..7
                   XD[kk][j] = q((4*tg+j)*40 + 2 + 4*kk)   (j=0..3)
  bytes 128..143:  DX[4]     -- 4 f32 dx, one per token 4*tg+0..3

address(tg, kb) = xq2 + (uint64(tg) * uint64(K/32) + uint64(kb)) * 144
```

Byte-for-byte identical values to canonical; only the addressing transposes `[token][kk] → [kk][token]`. `sum` at canonical +36 is **not** copied: `MIN_TERM=false` for `FMT=2`, so no Q4_K/Q5_K min term exists on this path. REGX is gated to `FMT=2` only; fmt 3/4/5/9/11 stay on the shipped LDS path.

Producer: `x_quant.comp` gains specialization constant `REGX` at `constant_id = 4` (default 0). When `REGX=1`, after the existing `q[]` computation, each lane additionally stores
`U32(dst2 + 8*part)` and `U32(dst2 + 8*part + 4)` with `dst2 = p.xq2 + ((row>>2)*(K/32) + blk)*144 + 8*part`, and lane `part==0` stores `F32(dst2 + 128 + 4*(row&3)).v[0] = dx`. `dx` is per row and rows are separate dispatches along `grid.y`; each row writes only its own `DX[row&3]` slot, so the four writers of a 144-B record never collide. Do **not** assume rows in one WG cooperate.

Push for `x_quant` becomes: `p.x, p.xq, p.tick, p.xq2` (4 pointers) then `K, ldx, n, xmul` — 48 B. `REGX=0` keeps the old 40-B prefix and ignores `p.xq2`; old callers pass `p.xq2 = 0`.

Scratch: allocate a separate `Card::bufs.xq2` arena of `NMAX * (D/32) * 144` = **21.2 MB at D=2304** (vs `xq` 23.6 MB). Allocate it only when `CHERRY_DENSE_Q8_REGX=1`; include it in the VRAM reserve accounting (`Card::new`'s `ours0`/budget check). Three REGX regions mirror `x_quant_pf`'s three canonical regions (`base + i*stride2`, `stride2 = n*(D/32)*144`). If `xq_fuse_on()` (ROI #12 rmsnorm Q8_1 epilogue) supplies the region instead, **REGX is disarmed** unless the rmsnorm epilogue is extended to emit XQ2 too; the gate in §7 includes `!xq_fuse_on()`.

---

## 5. Shader: `gemm_mmq_v5.comp` REGX path

New specialization constant at `constant_id = 11`: `REGX = 0u` (currently free; 0..10 are FMT, MOE, TX, RN, TK, KS, WSKIP, RAW, KO, XQ, RM). `DUAL` at `constant_id = 12`. Defaults keep every other specialization bit-for-bit identical.

```glsl
layout(constant_id = 11) const uint REGX = 0u;
layout(constant_id = 12) const uint DUAL = 0u;   // Lever #2, §8
```

### 5.1 Static gates

```glsl
const bool REGX_ON = (REGX == 1u) && (FMT == FMT_Q8_0) && (MOE == 0u)
                     && (XQ == 1u) && (RN == 8u) && (RM == 4u)
                     && (TK == 64u) && (KS == 1u) && (RAW == 0u);
```

Any other tuple must fall through to the shipped path (the host gate in §7 already prevents it; this is defense in depth). `shared Xi[..]`/`Xs[..]` declarations stay in the shader source but become dead when `REGX_ON`: compile-time `if` guards remove them from the SPIR-V, so RADV reports **LDS = 9,216 B**. Assert in the selftest that `REGX=1` on a non-qualifying tuple compiles to the old LDS size.

### 5.2 Remove X staging

- `stage_x_q` / `stage_x`: for `REGX_ON`, return immediately — no global loads, no LDS stores. `stage32` keeps its `W` path (`v5:236-247`) unchanged.
- `dots_jg` loads X itself:

```glsl
// add beside the other buffer_reference blocks in common.glsl (16-B aligned vector view of XQ2)
layout(buffer_reference, scalar, buffer_reference_align = 16) buffer UV4 { uvec4 v[]; };
uint tg = jg * 16u + ty;                       // 4-token group (0..31 for TN=128)
uint64_t xr2 = p.xq2 + uint64_t(tg * (p.K >> 5u) + kb) * 144ul;  // kb = (k0>>5) + q, passed from dots(b)
vec4 xsc = V4(xr2 + 128ul).v[0];               // 4 dx, one vector load
float xs[4] = { xsc.x, xsc.y, xsc.z, xsc.w };
// per kk, before the dot chain (same prefetch discipline as v5:475-504):
uvec4 xc4 = UV4(xr2 + 8u * kk).v[0];
uvec4 xn4 = UV4(xr2 + 8u * (kk + 1u)).v[0];    // only when kk+1 < 8
// DOT_ROW uses int(xc4.x/.y/.z/.w); rotation xc4 = xn4 after each dot round
```

`UV4` is a new 16-B-aligned `uvec4` buffer-reference view (added to `common.glsl`); `V4` already exists there. The 16-B load is legal: each record is 144 B and `p.xq2` is arena-aligned, so `xr2 + 8*kk` is 16-B aligned. Change `dots_jg` to take the **global** 32-K block index `kb = (k0 >> 5u) + q` from `dots(b)`; `blk32` remains the local 0..NK-1 LDS buffer index and must not be used for XQ2 addressing.

- Delete `LOAD_XV`/`XIP` uses on the REGX path; keep `DECL_WV`/`LOAD_WV`/`ADVANCE_WV`/`DOT_WV` byte-identical. `MIN_TERM` reads stay disabled for fmt 2.
- The `ws[i]` load and the `g_acc += float(iacc)*ws*xs` flush are unchanged — including operand order and `iacc` reset per block. Bit-exactness vs the control follows from identical dot order and identical flush order.

### 5.3 Push ABI (append only; old arms unaffected)

`P` in `gemm_mmq_v5.comp:60-65` gains `uint64_t xq2;` **after** `acc`. Host `gemm_inner` appends `.p(xq2)` after `.u(0)` (`engine.rs:2803`). Resulting layout: words 0..15 = 8 pointers; 16..22 = `row_bytes,K,M,n,ldx,ldy,expert_bytes`; 23 = `xdiv`; 24 = `acc`; 25..26 = `xq2`. Total 108 B of the 256-B push range. Every non-REGX dispatch passes `xq2 = 0` and the shader ignores it. Selftest pushes must be updated at the same time.

### 5.4 Barriers

**No barrier reduction:** the prologue (`barrier(); stage(kb,0); barrier();`) and the single barrier per 64-K step (`v5:613-621`, 36 barriers for K=2304) remain, because W still double-buffers in LDS. REGX removes X from the staged work inside `stage`, not a synchronization point. If a later variant tries to drop the per-step barrier, it must re-prove W RAW/WAR; out of scope here. Expected measurable effect is fewer `s_waitcnt lgkmcnt` sites and fewer `ds_*` instructions, not fewer `barrier` instructions.

---

## 6. Host wiring

### 6.1 Toggle and replay

```rust
/// Dense fmt 2 Q8_0 register-resident X fragments (transposed XQ2 plane).
/// Strict boot-time opt-in; replay bit 24 keeps a REGX CB from replaying on the old XQ ABI.
fn dense_q8_regx() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| cfg01("CHERRY_DENSE_Q8_REGX"));
    *ON
}
const ARM_DENSE_Q8_REGX: u32 = 1 << 24;
```

`cfg01` (`engine.rs:659-668`) already panics on anything but trimmed `0`/`1`; unset = false. Add the const next to `ARM_MMQ_IQ4NL` (`engine.rs:845`) and update the replay-key comment at `engine.rs:2317-2319`. Bits 19–23 stay free; bit 15 stays free as documented.

In `arms_for` (`engine.rs:5435-5442`):

```rust
let pf_arm = k.pf() && k.spec != 2;
if pf_arm && dense_q8_regx() { a |= ARM_DENSE_Q8_REGX; }
if pf_arm && dense_q8_dualacc() { a |= ARM_DENSE_Q8_DUALACC; } // bit 25, §8
```

`k.pf() && k.spec != 2` matches every Batch 3A dense bit: decode, speculative `spec == 2` verify and `AUX_PF_FAM=dense` (n≥2) stay on the old arm and old key.

### 6.2 Dispatch

In `gemm_inner`:

- Compute `regx` once: `t.fmt == 2 && !MOE && mmq && v5 && xq && dense_q8_regx() && !xq_fuse_on() && ks == 1 && t.k() % 64 == 0`.
- The `xq2` address is the matching `x_quant_pf` REGX region for the same norm input; keep a parallel `xq2_pre` path for `gemm_prexq` callers. If the region was not produced (fused XQ, non-hoisted path), fall back to the canonical path and **do not** set the bit for that dispatch — better: make the arm predicate include all callers so a mixed CB cannot exist. Record a one-time `eprintln!` when a REGX-armed process sees an ineligible GEMM.
- Append 12th/13th spec words `REGX` and `DUAL` at the v5 `mmq_pipe` call (`engine.rs:2775` currently passes 11 words): `[fmt,0,16,rn,tk,ks,wskip,0,ko,xq,4, regx as u32, dual as u32]`.
- Push `.p(xq2)` last. Grid `(rows/64, n/128, ks)` unchanged; no `rn`/`tk` interaction. `CHERRY_DENSE_TK32`/`RN4` remain independent and, if either is on, REGX's static gate disables the new path (TK=32/RN=4 are already refuted).

`x_quant_pf` (`engine.rs:2667-2688`) emits, for each distinct norm, a REGX dispatch with `pipe("x_quant", &[1])` writing to `xq2` region, in addition to the canonical `pipe("x_quant", &[])`. Both are outside the group and barrier-bracketed, so the existing RAW/WAR epochs cover the new plane.

### 6.3 Files to change (all in the cherry engine)

| file | change |
|---|---|
| `engine/shaders/gemm_mmq_v5.comp` | `REGX`/`DUAL` spec constants, `REGX_ON` gate, register X load path, `xq2` push field |
| `engine/shaders/x_quant.comp` | `REGX` spec constant, `p.xq2`, transposed stores (canonical bytes unchanged) |
| `engine/shaders/common.glsl` | `UV4` 16-B-aligned `uvec4` buffer-reference view for XQ2 loads |
| `engine/src/engine.rs` | toggle, two arm consts, `arms_for`, `xq2` arena, `x_quant_pf`, `gemm_inner` spec/push, budget accounting |
| `engine/src/selftest.rs` | REGX/DUAL twins + poison fixture + collapse guards (§7) |
| `engine/LOG.md`, `bespoke-infer/kernel-kb/records/2026-12-01_dense-q8-regx_attempt01.md`, `.../index.md` | mandatory per ground rule 0 and component rules |

---

## 7. Non-vacuous selftest (`--filter gemm_mmq`)

Extend `gemm_mmq_check` (`selftest.rs:29-286`) for `fmt == 2`, dense, `TK=64/RN=8` only. It runs **directly**, independent of the env toggles, like the existing TK/RN matrix.

1. Allocate `y_regx` and `y_dual`; draw X **once per tensor** via the existing `x_cache` (`selftest.rs:35-37,94-99`) so the control and REGX twin consume identical activations.
2. Dispatch `x_quant REGX=1` into a local `xq2` slice with the same `nb=80` tokens and `K`; dispatch the v5 shader with spec word 11 = 1 (and 12 = 0/1 for the dual twin) and `.p(xq2.addr)`, grid unchanged.
3. **Bit gate:** `y_regx` vs the existing `y_v5` control (TK64/RN8, REGX=0) must have `to_bits()` differences == 0; same for `y_dual`. Keep the existing `rel L2 ≤ 1e-2, 0 nonfinite` vs `gemm2` gate.
4. **Collapse guard:** `regx_seen && dual_seen` must be true at the end (mirror `tk32_seen && rn4_seen` at `selftest.rs:284`), otherwise fail. This stops a no-op specialization from passing.
5. **Poison proof (the non-vacuous part):** after a clean run, overwrite one `XD[kk][j]` dword in `xq2` for a chosen `(tg,kb,kk,j)` (e.g. `XOR 0x01010101`), re-run only the REGX dispatch into a scratch `y_poison`, and assert:
   - at least one output for token `4*tg+j` changed in `f32` bits, **and**
   - outputs for tokens outside that 4-token group are unchanged.
   This proves the shader actually reads the transposed plane at the computed address and that the `tg/j` mapping is right. A shader that silently falls back to canonical XQ fails this test.
6. **Layout proof:** CPU model of §4 from the same `xq` bytes must equal `xq2` byte-for-byte (`memcmp`) before the poison step; covers `kk=0..7`, `j=0..3`, 2 `kb`, `tg=0..(nb/4-1)`.
7. Print one `eprintln!` per check with `bit-diffs`, `rel L2`, `nonfinite`, `poison-changed`, `poison-outside`, PASS/FAIL, matching the existing log style. `fails += !ok`.

The `q5k_dot4` synthetic fixture (`selftest.rs:1310-1346`) is **not** extended: REGX is fmt 2 only.

---

## 8. Lever #2 — dual integer accumulators (`DUAL`)

### 8.1 Exact, order-preserving mechanism

`dots(b)` currently calls `dots_jg(b, jg, q)` for `q=0,1` and `jg=0,1` (`v5:520-525`). All 64-K W fragments for both `q` are already in LDS before the loop (`stage(kb,b)` stages `q=0,1` at `v5:385-387`), so there is no RAW dependency between the two `q` steps.

With `DUAL=1`:

- Keep **two** `int iacc[RM][4]` sets in registers (`iaccA`, `iaccB`); never share them between two `q` steps.
- `q=0` dots into `iaccA`; while flushing `iaccA` (the ~96 `cvt+mul+fmac` ops for one block), issue the `q=1` dots into `iaccB`. Then flush `iaccB`.
- `jg=0` and `jg=1` remain sequential (different token outputs, no dependency either way) so the two 64-token halves keep their existing order.
- Each output's `g_acc` is updated in `q=0 → q=1` order exactly as today; `iacc` is reset per block per set. No float reassociation, no new barrier, no grid/push change.

Requires refactoring the flush tail of `dots_jg` (`v5:506-509`) into a helper `flush_iacc(iacc, blk32, jg, xs)` and letting `dots()` drive the two-set pipeline. Keep one barrier per 64-K step.

**Cost/benefit:** +16 int VGPR (two `iacc[4][4]` sets) plus a few scheduling regs; overlaps one of the two 96-op flush tails per step. It does **not** reduce instruction count, so it cannot beat the issue-bound ceiling — expected saving is the latency-residual fraction only (`[INFERENCE] −5 to −20 ms` on the 344-ms baseline; upper end only if `AUX_GEMM_KO=1/2` shows a latency-bound tail).

### 8.2 Occupancy verdict

| arm | VGPR (expected) | alloc'd | waves/SIMD | WGs/CU | verdict |
|---|---:|---:|---:|---:|---|
| shipped | 128 (measured) | 128 | 8 | 2 (LDS-limited) | baseline |
| REGX | ~120–136 | 128/144 | 7–8 | 3–4 | **adopt if gates pass** |
| REGX + DUAL | ~136–152 | 144/160 | 6–7 | **3** | **safe**, conditional on shaderstats |
| REGX + DUAL with VGPR ≥161 | ≥176 | ≤5 | 2 | **reject** — no occupancy gain |

Therefore: **Lever #2 can be combined with Lever #1**, but only under a hard compiled ceiling of **160 VGPR** and **0 spills/scratch**. Implementation order: land REGX alone, measure; then enable `CHERRY_DENSE_Q8_DUALACC=1` (default 0, replay bit 25) and measure again. Do not ship a combined arm whose shaderstats reports `Subgroups per SIMD ≤ 5`. If the card shows 161+ VGPR, drop DUAL; do not try to recover occupancy with a smaller tile (`RN=4` and `TK=32` are already refuted).

---

## 9. Fallback if the XQ2 producer is rejected

Keep canonical XQ and make `dots_jg` load 4 scalar dwords per `kk` from `p.x + x_row(tok)*(K/32)*40 + kb*40 + 2 + 4*kk`. Removes Xi/Xs (LDS 9,216 B) and the X staging instructions, but adds ~120 global-load instructions per 64-K step (128 vs 8); dot fraction falls from ~55 % to ~48 %. Gate it exactly like REGX, but adopt only if a paired ABBA shows a real win — the static analysis says it will not. Do not substitute it silently for §5.

---

## 10. Verification plan

### 10.1 Static / host (no GPU)

1. `glslc -O --target-env=vulkan1.3 -Ishaders shaders/gemm_mmq_v5.comp shaders/x_quant.comp` and `spirv-val --target-env vulkan1.3 --scalar-block-layout` on both outputs.
2. `spirv-dis` REGX=1: `OpSDot` count must remain **2,304** for the dense specialization (same 512 dots × 36 steps / 8 = check against REGX=0; no scalar fallback); `OpLoad` from StorageBuffer in the dot loop must be `OpLoad` of 4-vectors; no `OpVariable` with `Workgroup` storage for Xi/Xs.
3. `cargo build --release -p cherry-inkling2-vulkan` — 0 warnings; `cargo test --release -p bespoke-cherry-inkling2` — all pass.
4. CPU byte model of §4 (`xq` → `xq2`) over random shapes: 0 byte diffs for `K/32 ∈ {32,72,96}`, `nb ∈ {1,4,80,2048}`.

### 10.2 Card gates (ground rule 4 — owner)

1. `RADV_DEBUG=shaders,shaderstats` per specialization (REGX=0 control, REGX=1, REGX+DUAL). Record SGPR/VGPR/LDS/spills/scratch/subgroups-per-SIMD/instruction counts. Hard asserts:
   - control: VGPR 128, LDS 27,648, 0/0/0, 8 subgroups/SIMD (matches the measured baseline);
   - REGX: **LDS ≤ 9,216**, VGPR ≤ 144 (soft) / ≤160 (hard), 0 spills, 0 scratch, ≥7 subgroups/SIMD, dot count unchanged;
   - DUAL: VGPR ≤160, 0 spills/scratch, ≥6 subgroups/SIMD. Reject if ≥161 VGPR or ≤5 subgroups/SIMD.
   - ISA check: `ds_read_b64` count in the dot block drops from ~64/step to W-only; VMEM loads rise by ≤36 vector loads/step. `lgkmcnt` waits must fall; VMEM sector count must not grow by >2× on the hot x rows (2880-B stride at K=2304).
2. `selftest --filter gemm_mmq` (all four checks in §7, including poison) and the full selftest on card, 0 FAIL.
3. `AUX_NO_REPLAY=1` for every in-process arm sweep (`deadends.md:52`); `AUX_GEMM_KO=1/2` + `AUX_PROF` to attribute the DUAL latency share before enabling it.
4. `spec-check --widths 0,1,3,7` (0 mismatches) and the short + 16k/32k forward + KL/top-1 gate against the pre-change binary. `spec == 2` must be bit-identical since its arm bits are never set.
5. Fresh-process ABBA at 4096 tokens, five pairs, alternating `CHERRY_DENSE_Q8_REGX=0/1` (and a third arm for DUAL), reporting the five GEMM walls separately (q/gate/o vs k/v). Adopt only on a median win with no k/v regression; update `LOG.md` and the kernel-kb record with the measured numbers, `speedup_vs_baseline`, and `verdict`.
6. Re-run the VRAM budget check with `xq2` allocated (~21 MB) at 1 and 2 resident slots; the 768-MiB reserve must still hold.

---

## 11. Risks / non-goals

- **Producer change:** XQ2 is a new scratch layout, not a GGUF/bundle change; canonical Q8_1 bytes remain for decode, MoE and `spec == 2`. If ROI #12's rmsnorm XQ fusion is on, REGX disarms rather than writing two layouts from two producers.
- **Extra VRAM:** ~21 MB, budgeted explicitly; no change to weights or KV pool.
- **Instruction mix:** the roofline analysis says the kernel is issue-mix bound; REGX's win is occupancy (2→4 WGs/CU) plus ~50 fewer non-dot instructions/step, not a dot-rate change. Do not promise >60 % of 64.2 TOPS.
- **Not in scope:** TK32, RN4, RAW128, f16 LDS staging, split-K, `tx=64`, wave32-vs-wave64 retuning, MoE/A256 paths, MoE persist forks, Q+K+V tail packing, epilogue vec4 store fusion (bundle that separately after REGX lands).

---

## 12. Source trail

- `scratch/research_dense_mmq_roofline.md` §2.2, §3 (Lever 1/2), §4.
- `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/gemm_mmq_v5.comp` (all line refs above).
- `.../engine/src/engine.rs:659-668,743-748,833-845,2346-2359,2606-2688,2731-2826,5373-5444`.
- `.../engine/src/selftest.rs:24-286,1310-1346`; `.../engine/src/gpu.rs:424-493`.
- `.../engine/LOG.md:3185-3212` (Batch 3A/B toggles, selftest gate correction, refuted levers).
- `bespoke-infer/kernel-kb/index.md` lines 59, 105, 108-110, 135-138; `.../deadends.md:67,89-90`.
- Measured shaderstats: `/tmp/mmq-promote-20261130/stats/after_v5_q2_tk64_wave32.log`.
- LLVM `llvm/lib/Target/AMDGPU/Utils/AMDGPUBaseInfo.cpp` (`getVGPRAllocGranule`, gfx10.3 → 16 wave32 / 8 wave64) and `llvm/lib/TargetParser/AMDGPUTargetParser.cpp` (`getTotalNumVGPRs`, `getLDSAllocGranule`) — sources: https://github.com/llvm/llvm-project.
- GPUOpen, *Occupancy explained*: https://gpuopen.com/learn/occupancy-explained/ (RDNA2 = 16 wave slots/SIMD).
