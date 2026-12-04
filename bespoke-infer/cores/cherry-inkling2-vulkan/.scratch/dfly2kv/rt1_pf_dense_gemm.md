# Red-Team Pass 1 — dense prefill GEMM spec (control flow, barriers, subgroup/wave, LDS, edge cases)

Scope: `scratch/spec_pf_dense_gemm.md` vs `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/gemm_mmq_v5.comp` and `engine/src/engine.rs`. Read-only. No GPU binaries run.

## Verified (not findings)

- `CHERRY_A256` does not touch the dense path: `gemm_inner()` (`engine.rs:2637-2697`) never calls `mmq_a256()`/`moe_gu_a256()`; dense spec stays `[fmt,0,16,8,tk,ks,...]`. Spec §1 correct.
- Dense formats on v5 are only 2/3/5; fmt 4 (Q5_K) and fmt 1 (BF16) go to `gemm2` (`mmq_fmt`, `engine.rs:607-609`). Spec §2.2 correct.
- `split_k()` keeps `(K/ks)%32==0` for accepted `ks` (condition `k % (16*ks*2)==0`), so the proposed TK=32 guard is satisfied for every real dense tensor; `AUX_NO_SPLITK` gives `ks=1`.
- Bit-exactness of TK=32/RN=4 follows from existing shader guards: `stage()` is unchanged, `dots()` calls `dots_jg(b,0,q)` and conditionally `dots_jg(b,1,q)` (`gemm_mmq_v5.comp:483-488`), epilogue loops `jg < RN/4` (`:584`).

## BLOCKER

None identified in the spec's control-flow/LDS claims. (All dense knobs are boot-time and fixed for the process; no stale replay within a run.)

## MAJOR

1. **Dense grid is hardcoded to RN=8.** `engine.rs:2689` uses `self.n.div_ceil(128)` for every mmq dense dispatch, while the v5 spec word at `:2657` hardcodes RN=8. A `CHERRY_DENSE_RN4` arm must change **both** the spec word (`8 -> rn`) **and** the grid (`self.n.div_ceil(rn * 16)`). Changing only the spec word dispatches RN=4 tiles over a 128-token grid and drops half the tokens / reads out of range. Also update `selftest.rs`'s dense `gy = nb.div_ceil(128)` (`selftest.rs` around the dense dispatch) to `nb.div_ceil(rn*16)` for RN=4 arms.

2. **LDS residency numbers for RN=4/Q4_K do not reconcile.** Declared sums (from `gemm_mmq_v5.comp:22-36`): Q4_K TK=64/RN=4 = **20,496 B**; spec §2.2 table lists **~21,472 B**. All other projected shaderstats are declared-minus-compiler-elision estimates (e.g. Q8_0 TK=32/RN=8 declared 13,848 vs projected 12,288). Because RADV silently permits OOB LDS and emits NaNs (spec §4 gate 2), the **actual** `RADV_DEBUG=shaders,shaderstats` LDS must be the gate, not the declared/projection columns. Boot asserts must use the measured shaderstats, with margin.

3. **Wi reuse across jg halves is a VGPR-spill risk.** Widening `iacc[RM][4] -> [RM][8]` (`dots_jg`, `gemm_mmq_v5.comp:390-481`) adds 16 integer accumulators per HALF_SCALE pass plus `xs[8]`/`xsum[8]`, on top of the shipped 128 VGPR / 8 subgroups. If ACO spills or WGs/CU drops, the projected 175-185 ms win disappears. Gate on `shaderstats` VGPR ≤128 and 0 spills before adopting; abort otherwise.

4. **Wi reuse is not automatically bit-exact.** It must preserve (a) the Q6_K two-half scale loop (`HALF_SCALE` `h=0,1`, `Ws[2*blk32+h]`) and (b) the Q4_K `wm*xsum` term (`gemm_mmq_v5.comp:474-479`). The integer dot order per token must stay identical and each `g_acc[i][4*jg+j] +=` must remain a separate FMA; otherwise the byte-diff gate fails. Requires a rewrite of `dots()`/`dots_jg()`, not a one-line change.

## MINOR

5. **WSKIP skips only `dots()`, never `stage()`.** `gemm_mmq_v5.comp:577-582` (RAW=0 path) and `:579` guard dots only. At TK=32 the empty-token waves pay doubled staging. Performance caveat only; no correctness issue.

6. **Tail rows in a workgroup are not zeroed in shared memory.** `stage32` guards writes with `g_m0 + r < p.M` (`:235,248,267,288`), but `Wi`/`Ws` for out-of-range rows are left uninitialized; `dots()` still loads them and computes discarded accumulators. Epilogue guards `m < p.M` (`:592`), so outputs are correct, but compute is wasted and a NaN in a discarded accumulator is harmless only because it is never stored.

7. **XQ=0 dense path does not zero Xs for invalid tail tokens.** `stage_x` (`:191-224`) sets `Xs = dx` unconditionally and only zeroes `Xsum` via `g_xok`. Invalid tokens are skipped in the epilogue, so no output corruption, but their dots still run. Default path is XQ=1 (`mmq_xq`, `engine.rs:617`), so this is a fallback-only caveat.

8. **Replay bits 0-10 are all consumed** (`engine.rs:735-751`). The spec's "no replay bit needed" holds only while the knobs remain boot-time strict parses. If they are ever made runtime-tunable, a new bit (and a prefill-CB replay-key bump) is required; do not reuse bits 0-10.

9. **Q6_K ALU fold (`is_neg << 2 | <<1 | is_neg`, `:259-260`) is exactly replaceable by `is_neg * 7u`** (mod 2^32, no byte carry), but the byte-compare gate must still run. The Q4_K min-term fold (`:290-301,474-479`) is not algebraically mergeable (different unpacked scales) and the spec correctly marks it high-risk/low-value.

10. **Selftest coverage gap.** `selftest.rs` dense arms use `rn=8` and `gy=nb.div_ceil(128)`. Adding `CHERRY_DENSE_RN4` without new selftest arms (RN=4, `gy=nb.div_ceil(64)`) would leave the new tile unverified; the spec's gate-3 requirement must include both wave sizes and `diffs == 0` vs the TK=64/RN=8 control.