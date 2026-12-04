# Plan: MoE-down optimization — NVFP4 fmt 11 + IQ4_NL fmt 10 (gemm_mmq_v5.comp)

Execution plan for `bespoke-infer/cores/cherry-inkling2-vulkan`. Read-only source audit; no repo edits yet.
Merges spec `spec_pf_moe_dequant_valu.md` with Pass 1 + Pass 2 fixes. Condition: CONDITIONAL-GO.

## 0. Scope and non-goals

- In scope: down path only (`xdiv == 1`), `gemm_mmq_v5.comp` fmt 10/11, RM=8 RN=4 TK=32→64. ue4m3 LUT + FP4_HI deletion (fmt 11). IQ4_NL pre-mask (candidate 11). IQ2_XXS aux1 hoist in `gemm_mmq_gu_q8.comp` (gate_up, optional). Replay bit 26 + selftest twins.
- Out of scope (per spec NO-GO): IQ3 sign-index hoist, dyadic scale rewrite, signed WT, IQ2 grid staging for fmt 7/8, IQ2_S/XS scale hoist (already done), permute_fp4_x, GU TK=32→64, MoE worklist swizzle, IQ4_NL byte LUT (deleted).
- Ground rule 0: every lever logged to `kernel-kb/`.

## 1. Re-based baseline (Pass 2 §0/1)

- Down: K = **1152** (= ff), D = 2304, ff = 1152. (Spec's K=2304 was wrong.)
- 24 down tensors: blk.0..19 fmt 11 (NVFP4), blk.20..23 fmt 10 (IQ4_NL).
- 4,096-token bench: 96 down visits (6 prelude + 12 core×3 passes + 6 coda × 2 chunks of 2048). fmt-11 = 44 visits (91.7%), fmt-10 = 4 (8.3%).
- Down runs v5 RM=8 RN=4 TK=32 RAW=0 (`engine.rs` down branch, `tn=64`).
- Barriers/WG: 38 → 20 (TK=64), not 72→36. (2 prologue + 1/iter.)
- WGs/visit = 18 row tiles × 256 = 4,608; total 442,368 WGs.

Hard gates (gfx1030): LDS ≤ 32,768 B/WG for 2 WG/CU; VGPR ≤ 128/thread; ScratchSize = 0. IQ2 gate stays 28,672 B.

## 2. Priority order (Pass 2 §10.2)

1. **ue4m3 LUT + FP4_HI deletion** (coupled, net 0 LDS) — primary dequant lever, 91.7% of path.
2. **Down TK=32→64** behind strict toggle + gates — barrier lever.
3. **IQ4_NL pre-mask** (candidate 11) — 8.3% of path, ~0.5 ms.
4. Delete candidate 12 (byte LUT) — no redesign.

## 3. Lever A — NVFP4 ue4m3 LUT + FP4_HI deletion

Files: `engine/shaders/gemm_mmq_v5.comp`.

Edits:
- Decl (line 44-45): delete `shared int FP4_HI[...]`; add `shared float UE4M3[FMT == FMT_NVFP4 ? 256u : 1u];`. (Net LDS 0: −1024 +1024.)
- `fp4_packed4` (line 99-103): `return FP4_LO[b0] | (FP4_LO[b1] << 16);` (Pass 1 m1).
- Init (line 570-573): replace FP4_HI line with `if (FMT == FMT_NVFP4 && t < 256u) UE4M3[t] = ue4m3(t);`. Keep FP4_LO init as-is (it packs `fp4_value` nibbles, unchanged).
- Stage (line 275): `Ws[b][2u*blk32+h][r] = UE4M3[b8(blk + s)];` (was `ue4m3(b8(...))`).

Bit-exact by construction (init calls identical `ue4m3()` on same byte; subnormals/0/0x7F covered). GPU init mandatory (RADV `v_exp2_f32` may differ from host `powi`). Uniform control flow (all 256 lanes; init after WG-uniform early returns; first barrier at line 613/582 publishes it). No new barrier.

Also legal in `gemm_mmq_gu_q8.comp` fmt 11 (`FP4_LUT` init at ~:520-524, use at ~:295): declare `shared float UE4M3[256]`, init `if (FMT == FMT_NVFP4 && t < 256u) UE4M3[t] = ue4m3(t);` behind existing barrier (~:532/:568). LDS 14,920 → 15,944 B. Not on the 652 ms critical path; ship only if A/B shows win. (Pass 1 m5.)

## 4. Lever B — Down TK=32→64 (conditional)

Files: `engine/shaders/gemm_mmq_v5.comp`, `engine/src/engine.rs`.

Shader: no math change. `dots()` still flushes q=0 then q=1; two `stage32` calls (per-32-block fields `kb*18`, `(kb>>1)*36`); `g_acc[8][4]` unchanged; BUF=2 retained. `stage()`/`dots()` already NK=2-aware (`v5.comp:28,385-386,520-525`).

Engine (`engine.rs` down branch): enable TK=64 for fmt 10/11 down only when all:
- `t.k() % 64 == 0` **and** `kspan % 64 == 0` (Pass 1 M2 / Pass 2 §5.4; KS=1 here, but gate before any split-K bundle).
- `k.spec != 2` (spec≠2 parity, Pass 2 §5.3).
- (Optionally) `pf_arm` set (see §6).

Pipeline spec changes from `…,32,…` to `…,64,…` in the down `else` branch (the `t.fmt != 9` path for fmt 10/11). Keep fmt 9 gate_up on its own paths. GU stays TK=32.

K-tail guard (Pass 1 M2): tighten both RAW paths:
- RAW=0: `if (k0 + 2u*TK <= end) stage(k0 + TK, nb);` (line 618) instead of `k0 + TK < end`.
- RAW=1 BUF==1: `if (k0 + 2u*TK <= end) stage(k0 + TK, 0u);` (line 594).
- RAW=1 BUF>1: `if (k0 + TK < end && (k0 & 255u) != 256u - TK) stage(k0 + TK, nb);` → also require `k0 + 2u*TK <= end` (line 601).
Apply to TK=32 too (latent partial-tail read).

LDS budget (Pass 2 §2.1, allocation granule 1 KiB):
- fmt 10 TK64 declared 28,672 → prints 29,696 (≤ 29,696 gate).
- fmt 11 TK64 declared 31,744 (or 32,768 if ACO keeps 28 B dead arrays) → prints 31,744 or 32,768. ≤ 32,768 gate; if 32,768, driver must still report 2 WG/CU.
- Coupling load-bearing: adding UE4M3 without deleting FP4_HI = 32,796 declared → 33 KiB = 1 WG/CU. Must ship coupled.

VGPR gate (Pass 2 §2.2): fmt-11 TK=64 must measure ≤ 128 VGPR, 0 spills, Scratch=0. Baseline fmt-11 TK=32 is 128 exactly; any growth → 1 WG/CU cliff (deadends #92, +422 ms). If fail, revert TK=64 only; keep LUTs.

## 5. Lever C — IQ4_NL pre-mask (candidate 11)

File: `engine/shaders/gemm_mmq_v5.comp`.

Edits:
- Decl (line 47): `shared uint IQ4NL[FMT == FMT_IQ4_NL ? 16u : 1u];`
- Init (line 575-576): `if (FMT == FMT_IQ4_NL && t < 16u) IQ4NL[t] = uint(int(uintBitsToFloat(U32(p.tabs).v[T_IQ4NL + t]))) & 255u;`
- Decode (line 302-307): drop the four `& 255u`:
```
uint b0 = IQ4NL[(v >> sh) & 15u];
uint b1 = IQ4NL[(v >> (8u + sh)) & 15u];
uint b2 = IQ4NL[(v >> (16u + sh)) & 15u];
uint b3 = IQ4NL[(v >> (24u + sh)) & 15u];
wp[k4] = int(b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u));
```
Bit-exact (same two's-complement low byte). 0 LDS change, 0 bank-conflict change. ~16 ANDs (4/k4 × 4) removed; ~0.5 ms on 8.3% of path.

Candidate 12 (256-entry byte LUT) is **deleted**, not redesigned: one read cannot produce a 32-bit word from 4 input bytes (Pass 1 B1); dominated by candidate 11 (Pass 2 §3, deadends #22).

## 6. Lever D — IQ2_XXS aux1 hoist (gate_up, optional)

File: `engine/shaders/gemm_mmq_gu_q8.comp` (~:328-341).

Move `uint aux1 = iq2_rd32(blk, r, base + 8u * ib + 4u);` above both `h`/`l2` loops (Pass 1 M3; spec recipe C only hoisted before `l2`, leaving one read per `h`). Reuse for `sg = U32(p.tabs).v[T_KSIGNS + ((aux1>>(7u*l))&127u)]` and `wsc = d * (0.5 + float(aux1 >> 28u)) * 0.25`. Delete both inner reads. Bit-exact (same offset `base + 8*ib + 4`).

Optional lever (spec recipe D): stage IQ2_XXS grids `shared uint T2XXS[512], KS[256]` from `T_IQ2XXS`/`T_KSIGNS` in WG init; replace four `U32(p.tabs).v[...]` reads in `l2` loop. LDS 23,108 → 26,180 B (under 28,672 gate). Do NOT apply to fmt 7/8 (30,276 / 34,372 B). 0 VALU delta; adopt only on paired A/B latency win. (Candidate 4.)

Low priority (Pass 1 1b): use `bitfieldExtract(aux, int(7u*l), 7)` (`v_bfe_u32`) instead of shift+AND in IQ3 decode; −2 VALU/step. Verify final ISA shows `v_bfe_u32`; revert if ACO emits shift+AND.

## 7. Replay bit + state gates

File: `engine/src/engine.rs`.

- Add `const ARM_PF_MOE_DOWN_OPT: u32 = 1 << 26;` (bit 26 free per line 847). Default 0 until GPU-gated. spec≠2 parity: gate TK=64 (and any future down-opt) on `k.spec != 2` (Pass 2 §5.3). Do not fold into bit 18 (fmt-10-only; leaves 91.7% unkeyed).
- Update comment at line 832-833 area: bit 11 freed (reverted RAW128); bit 26 now claimed by MoE down opt.
- `pf_arm` must include ARM_PF_MOE_DOWN_OPT when the down opt is on, so recorded CBs don't replay stale pipelines (in-process CB replay stores pipeline object; dcache process-local, but convention requires a bit).
- Gate in engine: TK=64 on `t.k() % 64 == 0 && kspan % 64 == 0 && k.spec != 2 && (pf_arm bit 26 set or env default)`. Actually default 0 means off by default until GPU-gated; flip default only after ABBA. Implement as env `CHERRY_PF_MOE_DOWN_OPT` default 0 (cfg01-style) riding bit 26, mirroring `CHERRY_PF_QKVR_OPT` pattern.

Also document specialization: v5 default TK=64 (constant_id 4 default, `v5.comp:14`) vs engine-specialized TK=32 for down; K=1152 % 64 == 0 so unspecialized default is safe (Pass 1 m6).

## 8. Selftest plan (concrete, non-vacuous) — Pass 2 §8

Current gaps: no TK=64 MoE-down case; no fmt-11 bit-exact oracle; `gu_fuse_q8` uses v4 for fmt 11; `--filter a|b|c` is a broken shell pipe.

Edits in `engine/src/selftest.rs`:

1. `gemm_mmq` MoE cases: add `(11, true, 0, 4, 64, 8)` next to existing `(11, true, 0, 4, 32, 8)` (Pass 2 §8.3). Require 0 bit diffs vs TK=32 + relL2 vs gemm2.
2. `iq2_iq4nl_dot4`: extend to fmt 11 (or add `nvfp4_dot4`): decode `ffn_down_exps.weight` (K=1152) with gemm2/dq.glsl as oracle; relL2 ≤ 1e-2, 0 nonfinite, 0 `to_bits` diffs between pre- and post-change v5 pipelines on identical inputs (Pass 2 §8.1). Also add TK=32/64 twin for fmt 10 with 0 bit diffs (Pass 2 §8.2). K=1152 covers 64-divisible tail.
 3. `gu_fuse_q8`: replace single `spec_dn` with {TK32, TK64}; require `dn_t64` bits == `dn_ref` bits. Add v5 fmt-11 down arm (RM=8) — current v4 arm doesn't test shipped tile (Pass 2 §8.4). fmt 11 down kernel spec: `vec![11, 1, 16, 4, 64, 1, 1, 0, 0, 1, 8, 0]` (TK=64) and TK=32 twin.
4. shaderstats gate (manual, recorded in KB): fmt-11 TK=64 LDS ≤ 32,768, VGPR ≤ 128, Scratch=0, 0 spills; fmt-10 TK=64 LDS ≤ 29,696. Record 31,744 vs 32,768.
5. Static: `glslc -O --target-env=vulkan1.3 -Iengine/shaders` + `spirv-val --target-env vulkan1.3 --scalar-block-layout` for fmt 10/11 TK32/TK64; `cargo build --release`; `cargo test --release -p bespoke-cherry-inkling2`.
6. Bit gates: three separate commands (no `|`): `--filter gemm_mmq`, `--filter iq2_iq4nl_dot4`, `--filter gu_fuse_q8`. Gate on exit/0 FAIL, not frozen count. Plus canonical-vs-SoA and wave32-vs-wave64 0 diffs.
7. End-to-end prefill: paired 4,096-token KL/top-1/NLL A/B on mainline GGUF (`pf_bench_gate.sh ab/kl`), plus `spec-check --widths 0,1,3,7` with prompt long enough to prefill. spec-check alone is not a prefill gate.
8. ABBA: fresh process per arm, `AUX_PROF=1 AUX_NO_REPLAY=1`, control = TK=32/LUT-off; per-kernel `gemm_down` ms; adopt only on ≥2% outside noise; log each lever separately in `kernel-kb/`.

## 9. Verification gates (all required before any default flip)

1. Static gates above.
2. `RADV_DEBUG=shaderstats` on specialized fmt-11 TK=64 (and fmt-10 TK=64): VGPR ≤ 128, Scratch=0, LDS ≤ 32,768 (fmt11) / ≤ 29,696 (fmt10), 2 WG/CU, 8 subgroups/SIMD wave32. Final ISA: no `exp2` in fmt-11 hot loop (ue4m3 LUT), no new scratch arrays, `v_bfe_u32` if 1b kept.
3. Bit-exactness: 0 `to_bits` diffs for `iq2_iq4nl_dot4` and `gu_fuse_q8` (TK32/TK64 twins); `gemm_mmq` 0 FAIL; candidate-vs-baseline relL2 0 (1e-4 allowance is for end-to-end FP32 oracle drift, not dequant-table change). Canonical-vs-SoA and wave32-vs-wave64 0 diffs.
4. `spec-check` widths 0,1,3,7 + paired 4,096-token KL/top-1/NLL. Replay bits 17/18 unchanged; bit 26 new.
5. ABBA as above; down must beat 313.55 ms and GU 652.13 ms with ≥2% outside noise (combined wave). Record each lever separately.

## 10. Expected impact (issue-bound upper bounds, not measured)

- ue4m3 LUT (fmt 11, 91.7% of path): ~9 VALU + 1 `v_exp2_f32` + branch per scale → ≈ 3.3 ms VALU + 0.7 ms exp2 ≈ 4 ms.
- TK=64 barrier halving (all 96 visits): 18 fewer barriers/WG → 1.0 / 2.5 / 5.0 ms at 20/50/100 cycles.
- IQ4_NL pre-mask (8.3% of path): ~0.5 ms.
- FP4_HI deletion: init only, 0 ms hot loop.
- Combined realistic: **3–7 ms (1–2.2%)**, not 10–20 ms. 2% gate is at the edge of estimate; if combined wave misses, keep LDS-neutral LUTs and drop TK=64 (Pass 2 §10.8).
- IQ2 aux1 hoist / grid LUT: sub-ms unless global-load stalls dominate; GU dequant is not where 652 ms lives.

## 11. Stop conditions (any = stop, not "measure later")

- shaderstats: fmt-11 TK=64 VGPR > 128 or spills > 0 or Scratch > 0 → revert TK=64, keep LUTs.
- fmt-11 TK=64 prints 32,768 and driver reports 1 WG/CU → revert TK=64.
- Any `to_bits` diff in bit gates → stop, fix before proceeding.
- spec≠2 numeric change without bit-26 gating → stop.
- ABBA < 2% outside noise on combined wave → keep LUTs, drop TK=64.
- K-tail: if `kspan % 64 != 0` for any bundle using TK=64 → revert (do not ship partial-tail reads).

## 12. Files touched (summary)

- `engine/shaders/gemm_mmq_v5.comp`: decls (FP4_HI del, UE4M3 add, IQ4NL uint, IQ4NL_B not added), fp4_packed4, init, stage, decode, K-tail guards.
- `engine/shaders/gemm_mmq_gu_q8.comp`: ue4m3 LUT init/use (optional), aux1 hoist, optional grid LUT, 1b bitfieldExtract.
- `engine/src/engine.rs`: down branch TK=64 gating, `ARM_PF_MOE_DOWN_OPT` (bit 26), pf_arm inclusion, env default 0.
- `engine/src/selftest.rs`: gemm_mmq TK=64 twin, iq2_iq4nl_dot4 fmt-11 + TK twins, gu_fuse_q8 v5 TK twin.
- `kernel-kb/`: log each lever per ground rule 0.