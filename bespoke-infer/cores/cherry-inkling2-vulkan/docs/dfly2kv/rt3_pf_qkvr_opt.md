# Pass 3 Red-Team: Wave E qkvr (pf_qkvr_opt) + Tier 2 cleanup

Verdict: **NO-GO** (kernel/shader correct; selftest has a runtime-failing case-count assertion and a mislabeled grid-guard control).

## 1. qkvr.comp
- Head remap present immediately after `uint head = gl_WorkGroupID.y;`: `if (KV == 0u && gl_NumWorkGroups.y == 48u && head >= 24u) head += 16u;` (qkvr.comp:70-76). Matches plan §1.1.
- constant_id=0 comment updated (lines 10-14).
- Emu body guarded by `if (live)` AFTER `barrier();` (lines 87-99); barrier stays in uniform `if (p.emu != 0u)` flow. No early-return of dead 4-row rows before Q branch. `subgroupShuffleXor` only under `if (live)`. Matches invariant.
- Shader compiles + spirv-val passes.

## 2. engine.rs
- `pf_qkvr_opt()` added, env `CHERRY_PF_QKVR_OPT`, strict 0/1, default false (lines 171-180). Default 0 confirmed.
- `ARM_PF_QKVR_OPT = 1 << 25` (line 856); doc notes bit 25 qkvr, 23/24 unclaimed, 26 free (lines 853-855, 2376-2377).
- `qkvr_rows`: `r4 = qkvr_4row() || (pf_qkvr_opt() && k.spec != 2)` (lines 3612-3616); both opt predicates carry `k.spec != 2`. Parity holds.
- `qkvr_trim_arm`: `pf_qkvr_opt() && k.spec != 2 && pf_visit(k) && conv_kv_fuse_arm(k)` (lines 3620-3622).
- Dispatch `gy = if trim { 48 } else { 64 }` with debug_assert trim→kv_fuse (lines 4093-4117).
- `arms_for` sets bit 25 under `qkvr_trim_arm` (line 5505); Tier 2 arms const includes `ARM_PF_QKVR_OPT` (line 5556).
- Tier 2 defaults: `pf_ctrl_gf_fused`, `pf_mix_fused`, `pf_router_mrow` all `cfg01_default(..., true)` (lines 869,889,895). Four losers (CTRL_GEMM/XQ3/CONV_PRECOMBINE_N/attn_pf RT=42) have no remaining references; x_quant3/conv_pf_fused shaders deleted; attn_pf.comp unchanged (constant_ids 0..5, spec id 6 free).
- Build: 0 warnings; engine lib tests 34/34 pass.

## 3. selftest.rs qkvr_rows_check
- Extended to n in [2,4,5], gy dimension, emu parameter; A/B/A+B matrix, K/V untouched checks, distinct-head check, non-vacuity per-head check, emu=1 tail cases all present.
- GPU run: all printed rows `0 word diffs ok` for both `CHERRY_PF_QKVR_OPT=0/1` (n=2/4/5, kv=0/1, rot 0/1/2/4/6, emu 0/1).
- **BUG:** `cases` incremented once per (n,kv,rot,emu) reference → 60, but `ensure!(cases == 30, ...)` at line 8522. Selftest therefore returns `Err("qkvr_rows ran only 60 cases")` and fails. Fix: align assertion to 60 (or drop emu from case counting). This is a hard NO-GO for the shipped selftest.
- **Grid-guard control deviation:** plan requires an explicit `run(64, 64, ...)` compare labeled "grid-guard" in the kv==0 block. Code labels "grid-guard" on the 4-row `A` run (256,64) instead (lines 8483-8487), which is redundant with the "A" compare and does not exercise the gy==48 guard term. Reference itself is (64,64), so the control is only implicit.
- Optional n=3 case not included (acceptable, plan says optional).

## Recommendation
Fix the `ensure!` count (60) and make the grid-guard control an explicit (64,64) run; re-run `--filter qkvr_rows` to confirm clean exit. Kernel/shader/engine work is sound.