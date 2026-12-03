# Pass 3 Post-Implementation Diff Red-Team — IQ2 (fmt 6/7/8) BSOA pf2

Scope: uncommitted changes in `bespoke-infer/cores/cherry-inkling2-vulkan` (model.rs, engine.rs, tune.rs, gemm_mmq_gu_q8.comp, mmv6.comp, selftest.rs) vs plan `plan_impl_pf_moe_iq2_bsoa.md`.

## Verification performed
- `cargo build --release --bin cherry-inkling2-vulkan` (CHERRY_GU_BSOA=1, FUSE=1, SITU=1, MMQ=1): OK.
- `glslc` + `spirv-val` on both shaders: OK.
- `cargo test --release` (engine crate): 47 passed, 0 failed.
- `model::soa_tests` (incl. bsoa plan/repack/permutation/block-major IQ2): all passed.

## Findings

### BLOCKER
None.

### MAJOR
None.

### MINOR
1. `mmv6.comp` `group_dot_bsoa` fmt 8 (IQ2_S) uses the sign byte directly as the `gd` sign-mask argument, matching the canonical `group_dot` IQ2_S contract. The plan snippet suggested `TB(KS_OFF + (sgi & 127))` for this case, which would be wrong; the implementation is correct. Plan text should be corrected, no code change.
2. `gemm_mmq_gu_q8.comp` `bsoa_load` has no explicit `wrow` bounds guard, relying on the tile-alignment invariant (boot asserts `ff % 64 == 0`, main returns when `m0 >= p.M`). Consistent with the canonical `stage()` bound logic and the plan's "zero OOB" intent; acceptable.
3. `selftest.rs` `bsoa_check_fmt` non-vacuity mutation requires `nmut > 0` per format. For the current model this holds (assert passed in build/test path is logic-only; GPU run pending). A future model whose q-halves are degenerate for a format would skip that format rather than fail — acceptable, matches plan.
4. IQ2 d-plane addressing is correctly differentiated from fmt 9 in both Rust (`soa_layout_block`: `d = rows * sb * 2`, block-major) and both shaders (`sb * rows + row` vs `row * (K>>8) + sb`). No unification attempted. Good.

## Area-by-area
1. model.rs `soa_layout_block`: per-format qs/extra match plan (fmt6 32/32, fmt7 64/8, fmt8 64/16, fmt9 64/32); totals 1,368,576 / 1,534,464 / 1,700,352 / 2,032,128 verified by tests.
   `repack_expert_bsoa_iq2`: byte offsets match plan (fmt6 u16×2 + u32; fmt7 u32×2 + u8; fmt8 u32×2 split 16/16 + u16) and multiset permutation test passes.
   `layout_of`: BSOA path covers fmt 6/7/8/9 under `gate_up_bsoa_on()`; `gate_up_bsoa_on()` panics on `AUX_EMU=1`. OK.
2. gemm `bsoa_load`/`bsoa_decode_w`: format branches for 6/7/8/9 present; HALF_SCALE `Ws[b][h]` usage correct (fmt6 single slot, fmt7/8 two slots); barriers uniform. OK.
3. mmv6 `group_dot_bsoa`: SITU=0/1 paired rows handled via `rows = (SITU?2:1)*p.M` and `ridx`; d addressing block-major for IQ2, row-major for fmt9. OK.
4. engine.rs boot asserts cover fmt 6/7/8/9 and down fmt 10/11; SITU WAVES>=2 clamp in tune.rs:98 and engine.rs:3351 covers fmt 6/7/8/9. OK.
5. selftest `bsoa_check`: filters fmt 6/7/8/9, picks blk.0/blk.4/blk.1/blk.9, per-format mutation (qw=2 for fmt6, 4 otherwise), non-vacuity controls (d1>0, d2>0, dm>0, finite output) for SITU 0/1. OK.

## Verdict
GO — run the GPU gate (`selftest --filter bsoa` and `--filter soa`). No blockers or majors found in static review.