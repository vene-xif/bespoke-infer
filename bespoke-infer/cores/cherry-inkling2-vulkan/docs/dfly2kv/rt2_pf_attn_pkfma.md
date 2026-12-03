# Spec Red-Team Pass 2 — `CHERRY_ATTN_PF_F16=2` (packed-f16 QK)

Target: `scratch/spec_pf_attn_pkfma.md` (base `b1bc495`), building on `scratch/rt1_pf_attn_pkfma.md`.
Scope: hardware/RADV/gfx1030, ABI/specialization, replay/state, kernel-kb deadends, selftest non-vacuity.
Method: read-only repo + preserved probe artifacts in `/tmp/pfprobe` + prior session logs. **No GPU run**: `/dev/dri/renderD128` is held by the live `bespoke-shell` (pid 1020794), so shaderstats/VGPR counts below are corroborated from retained ISA dumps, not re-measured. No repo file was modified; this report is the only write.

## Verdict: **NO-GO** as written

Two blocking defects remain open (Pass 1 B1 replay predicate is still wrong in the spec; §6.6's parity "guarantee" is logically false), plus an unresolved `fmt 14/14` CPU-mirror precondition and a wave64/wave32 selftest mismatch. Convert to **CONDITIONAL-GO** only after the P0 list at the end is folded into the spec and the P1 GPU gates pass. Shader arithmetic/ISA evidence itself is sound and the packed instruction is real.

---

## 1. Hardware / RADV / gfx1030

### 1.1 Corroborated (retained ACO dumps, `RADV_DEBUG=shaders`, `--sg 32`, 160-B push, 6 spec words)

| dump | spec | `v_pk_fmac_f16` | `v_pk_mul_f16` | `v_fma_mix_f32` | `v_cvt_f32_f16` | `v_fmac_f32` | `s_endpgm` |
|---|---|---:|---:|---:|---:|---:|---:|
| `c_kvarn6.isa` = `u.isa` | `[16,16,7,7,2,0]` | 448 | 64 | 1216 | 42 | 170 | 2 |
| `c_f16.isa` = `t.isa` | `[1,1,1,1,2,0]` | 448 | 64 | 1152 | 0 | 152 | 2 |
| `attn_pf_f16.isa` = `base1.isa` | `[16,16,7,7,1,0]` | 0 | 0 | 2144 | 42 | 170 | 2 |

Halving for the duplicated dump gives exactly the spec's table: 224 fmac + 32 mul + 608/576 PV `v_fma_mix_f32` + 21 cvt + 85 `v_fmac_f32` for KVarN6, and 0/0/1072/21/85 for F16=1. `v_dot2_f32_f16 = 0` in every dump. `base1.isa` vs `new1.isa` differs **only** in `source_blake3` — §1.3's F16=1 byte-identity claim holds.

### 1.2 LDS: the quoted numbers are 1 KiB granules, not analytic sizes

Retained ISA headers report `shared_size: 16068` (KVarN6, arithmetic identical at FP16=1 and 2) and `12996` (SWA f16). Spec §1.1/§3.3's `16384` / `13312` are RADV's 1 KiB allocation granules (ceil), not the exact array sum. Consequences:

- 2 WGs/CU: 2 × 16 KiB = 32 KiB ≪ 65,536 B cap; unchanged from F16=1. No occupancy regression from the packed arm.
- `kernel-kb/hardware/gfx1030/occupancy.md:10-13` says shaderstats "floors" LDS and uses `reported + 1023 >= true`; with these dumps the reported value is ≥ true (ceil), so that inequality is still safe but the word "floors" is wrong for this toolchain. Do not quote 16384 as an analytic total or compare it to 7-word LOWREG rows (which use a different shader): use identical 160-B/6-word/cold-cache recipe.
- **Still require the cold-cache shaderstats gate** (`MESA_SHADER_CACHE_DISABLE=1`, spec §6.1) in the implementation plan: VGPR 128 / 0 spilled VGPR+SGPR / 0 scratch was not re-run here (busy card). Reject at 129 VGPR (1 WG/CU).

### 1.3 No conflict with the DOT4/VGPR errata

Deadend `2026-12-01` erratum (172/240 VGPR from a different recipe) is avoided: the spec uses 6 spec words, 160-B push, cold cache, matching the measured probe. Add a note in the record that these counts are **not** comparable to the reverted LOWREG 7-word 123/127/134 numbers.

---

## 2. ABI — `constant_id = 4` reuse (0/1/2)

- `kv.glsl:31-34` owns ids 0..3; `attn_pf.comp:28` owns id 4 (`FP16`); `attn_pf.comp:31` owns id 5 (`SRC32`). Value `2` on id 4 is a new value in an existing slot; no id collision.
- `Gpu::pipe` (`gpu.rs:424-425`) and `pipe_w32` (`gpu.rs:465-467`) key on `(name, spec.to_vec())` in separate maps; `SpecializationMapEntry.constantID = i`. `[…,2,0]` and `[…,1,0]` cannot collide. §4.2's "reuse id 4, not a new id / spec id 6 stays free" is correct.
- SPIR-V check of `/tmp/pfprobe/attn_pf_pk.spv`: the `Ks/Vs` and `Ks16/Vs16` array bounds are `OpSpecConstantOp Select` driven by id 4, so specialization to 2 really collapses the f32 staging arrays to 1×1 and allocates the f16 pair at 16×36. Good — no staging LDS duplication from compile-time defaults.
- **Gap (new):** `pf_run` (§5.1) calls `g.pipe("attn_pf", …)` — wave64 by construction — while production under env=2 uses `g.pipe_w32` (`supports_w32()`, `CHERRY_ATTN_PF_W64` unset). The ISA/LDS gate is wave32-only. The non-vacuity gate therefore validates an unmeasured wave64 configuration; on a non-wave32 device it would try to create an unmeasured FP16=2 wave64 pipeline. Fix: `pf_run` must use `g.pipe_w32` when `g.supports_w32()` (and gate PK cases on an f16-support getter, per Pass 1 §5.1), or add a separate wave64 shaderstats gate before claiming equivalence.
- **Anchor drift (new):** spec says "every hunk against `b1bc495`", but the worktree has uncommitted concurrent changes (`engine.rs` +203 lines, `selftest.rs` +196, `gpu.rs` +12; new `xq2_transpose.comp` and REGX bit 24). All spec line numbers are shifted (e.g. `attn_pf_f16` now at 812, `K.arms` comment at 2402-2407). The ready implementation plan must use symbol anchors, not line numbers, and must re-check `cargo test` count (spec's "35 tests" is stale against the worktree).

---

## 3. Replay / state

### 3.1 Pass 1 B1 is still unfixed (BLOCKER)

Spec §4.3 still uses `pf_arm = k.pf() && k.spec != 2`; the shader probe in §4.2 uses `pf16` at every `pf_visit` dispatch. HEAD confirms the mismatch:

- `engine.rs:3718`: `pf_visit(k) = (k.pf() || k.n >= 2 && pf_fam("attn")) && !k.emu && !attn_pf_off()`.
- `engine.rs:4139`: `let pf = pf_visit(k)`; `engine.rs:4585-4589` dispatches `attn_pf` with that `pf`.
- With `AUX_PF_FAM=attn` and `k.pf()==false`, env=2 records an FP16=2 pipeline while bit 23 stays clear — exactly the replay collision B1 identified. Correct predicate (as Pass 1): `pf_visit(k) && k.spec != 2 && attn_pf_f16() == 2`, outside `TIER2_ARMS`. Do not duplicate B1's reasoning; fold this exact predicate into the plan.

Additional nuance beyond B1: `spec == 1` (draft capture) is **not** clamped by `attn_pf_f16_eff_word` (only `spec == 2`), but `pf_arm` includes it (`k.spec != 2`). Any parity contract that involves draft capture (candidate generation) must state which arm it uses; today env=2 makes draft capture arm 2 and verify arm 1.

### 3.2 §6.6 parity claim is false (BLOCKER, new)

"0 mismatches is **guaranteed** by the §4.1 clamp: spec==2 verify dispatches FP16=1 … only plain prefill uses FP16=2" is a non-sequitur. spec-check compares the verify path (clamped to arm 1) against plain prefill/draft capture running arm 2 under the same env. Different QK arithmetic means equal greedy tokens are an empirical result, not a guarantee. The clamp preserves the *old* verify pipeline; it does not preserve arm-1↔arm-2 token identity. Required plan change: state that spec-check under env=2 is a hard empirical gate (0 mismatches or reject), add the negative control already in §6.6, and either (a) clamp *both* sides during spec-check, or (b) accept the drift only with an explicit KL/top-1 sign-off. Do not let the unit test `attn_pf_f16_eff(2)==1` be presented as parity evidence.

### 3.3 Smaller state issues (carry-forward)

- Pass 1 M1 still open: `parse_attn_pf_f16` matches raw strings, `gpu.rs:222-224` checks `x == "1"` / §4.4 checks `"1"||"2"` without `trim()`. `"2 "`/`"02"` silently become 0 instead of hard-erroring; apply the same trim in both places.
- Pass 1 m5 still open: `K.arms` doc at `engine.rs:2407` (worktree: 2405-2407) still says "bit 23 is free again"; update both it and the `ARM_PF_QKVR_OPT` comment at 868/861.
- `attn_pf_f16()` reads `f16_supported()` + env on every call, unlike the `cfg01_default`/`LazyLock` boot-frozen pattern (`engine.rs:664-673`). §4.3's "flipping env mid-process re-records" is therefore both untested and inconsistent with the frozen-toggle convention. Freeze the parse once and drop that claim.
- Bit 23 and spec id 6 are genuinely free (LOWREG reverted cleanly; deadends `2026-12-01` / `2026-12-02` rows), so reuse itself is fine.

---

## 4. Deadends / kernel-kb

- No direct conflict on bit 23 or spec id 6: both were explicitly freed by the reverted LOWREG attempt. Reuse is legal.
- **Deadend `2026-11-28` line 58 requires explicit reconciliation (MAJOR).** It says "do not retry from GLSL f16 vectors on Mesa/ACO" and "any retry needs a path that emits `v_dot2c_f32_f16` end-to-end packed". This spec *does* retry GLSL f16 vectors, but emits `v_pk_fmac_f16` (224/shader, retained ISA) — a different operator (f16 accumulator, f32 horizontal sum), not the failed `v_dot2_f32_f16` search, which the spec correctly reports as 0. The record must cite that deadend and the retained ISA as the reason the retry is a new technique, not a rerun of the dead one. The same line also records the f16 staging error band breaking the `attn_pf` CPU-mirror contract; §4.2 clamps `pf_case` to arm 1, but arm 1 is precisely the known CPU-mirror-failing arm (§6.3's 10 FAILs). Do not describe arm 1 as "validated" against the CPU mirror.
- Deadend line 63 (`Xabs` prescale failed; use uniform 1/64 + ×64) is respected: the spec uses a uniform 2⁻⁶ on Q, no atomics. Line 65's `CHERRY_GEMM2_F16` default is untouched. §6.7's "record after pass" satisfies ground rule 0; add the deadends row only on rejection as stated.
- Deadend line 52 (`AUX_NO_REPLAY=1` for arm sweeps) is respected in §6.5. Good.

---

## 5. Selftest non-vacuity / fmt 14/14

Positive: `relb` becomes f32 16×16 (1024 B), fixing the old 256-B over-read; `rr`/`sink`/`relb` non-zero + `max_bias < 0.05` guard fixes the vacuous bias path; mutation controls 1–4 are arithmetically sound (RSCALE 63 → `|m|/64`; drop `.w` → `0.25·|m|`; no pre-scale keeping ×64 → `63·|m|`; removing pre-scale *and* RSCALE restores scale while the kfix=4096 case overflows). The overflow case is genuinely non-vacuous: per-component worst 6144 vs 65504 with pre-scale, 393216 without.

**BLOCKER — fmt 14/14 CPU mirror (new; do not dismiss).** Prior session log `task-9377.log` records the LOWREG nonzero-bias CPU mirror failing on KVarN `fmt 14/14` *even at `lr 0` = HEAD*: 71 FAIL at n=3 and 189 at n=8 for each arm (520 total; `m 11.040906 vs 12.444204`, `accrel 1.56e0`). The reverted code never resolved this. Spec §5.1's `pf_ref` reintroduces exactly the nonzero-bias mirror on the same `f.kref` reference for KVarN fixtures, so §6.3(a)'s "zero FAIL anywhere under FP16=0" is **not established**. The plan must:

1. First run HEAD (`CHERRY_ATTN_PF_F16=0`, no patch) and confirm `fmt 14/14` / all KVarN `pf_case` groups pass with the new bias-bearing mirror; if they fail, fix the reference (KVarN sealed-tile reconstruction / bias indexing) before any PK gate is trusted.
2. Enumerate the exact 10 known F16=1 failing `attn_pf prefill` groups in §6.3(b); do not allow a `fmt 14` CPU-mirror failure to be waved through as "known".
3. Keep the 1e-3/1e-3/2e-3 strict band on the CPU mirror (Pass 1 m6) and the 2e-2 PK band only for arm-vs-arm/PK-vs-CPU; never merge them.

Still-open Pass 1 minors (do not duplicate here, just carry into the plan): m1's wrong `2.1e6` full-lane figure (should be `4 × 65504 = 262144`; spec §2.4 still says 2.1e6), m2's missing `qmax < 4.19e6` guard, m3's huge-K overflow case, m4's two-fixture coverage, plus the wave64 selftest gap in §2 above.

---

## 6. Exact checklist to synthesize the ready implementation plan

**P0 — must be in the spec before implementation starts**
1. Replace §4.3 `pf_arm` with `pf_visit(k) && k.spec != 2 && attn_pf_f16() == 2`; keep bit 23 out of `TIER2_ARMS`; update both "bit 23 free" comments (Pass 1 B1 + §3.1).
2. Rewrite §6.6: the clamp does not guarantee spec-check parity. Make env=2 spec-check a hard empirical gate (0 mismatches across widths, including `spec == 1` draft capture if involved), with the existing negative control; or clamp both compared paths.
3. Add a `fmt 14/14` CPU-mirror precondition gate (§5 above) to §6.3 before any PK assertion is accepted; enumerate the known F16=1 fail set.
4. Make `pf_run` use wave32 via `pipe_w32` (or add a wave64 shaderstats gate), and gate PK calls on f16 support; freeze env parsing with `LazyLock` and drop the mid-process-flip claim; trim consistently with `gpu.rs` (Pass 1 M1).
5. Re-anchor all hunks by symbol against the *current* worktree (concurrent REGX work), not `b1bc495` line numbers.

**P1 — gates the arm (unchanged intent, tighten wording)**
6. Cold-cache shaderstats: 128 VGPR / 0 spills / 0 scratch, LDS granules 16384/13312 (analytic ACO 16068/12996), 2 WG/CU; reject 129 VGPR; keep 6-word recipe and do not compare to 7-word LOWREG rows.
7. ISA grep per shader: 224 `v_pk_fmac_f16`, 32 `v_pk_mul_f16`, 0 `v_dot2_f32_f16`; F16=1 ISA diff vs HEAD only in `source_blake3`.
8. Run mutation controls 1–5 and record the failing lines; run KL short/deep/vision (`non-finite rows 0`, mean KL ≤ 2e-4 arm-vs-arm), paired ABBA (≥ 25 ms at 4k or reject), spec-check with the corrected parity statement.
9. Add a kernel-kb record (platform gfx1030, action, compiled/correct/tolerance, latency, verifier, verdict) with an explicit deadend-line-58 reconciliation and the deadend-line-63 uniform-scale provenance; update README best-known config only after owner sign-off, default stays env=1.

**P2 — coverage add-ons if time permits**
10. Extend `pf_pkfma_case` to a second block-format fixture (e.g. `(2,2)` or `(7,7)`) or document two-fixture coverage as the contract; add a large-K overflow row (Pass 1 m3); fix §2.4's 2.1e6 figure and add the `qmax` guard.
