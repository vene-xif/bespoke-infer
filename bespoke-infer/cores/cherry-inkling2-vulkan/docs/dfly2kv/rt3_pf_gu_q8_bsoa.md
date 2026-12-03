# Pass 3 Red-Team — IQ3_XXS BSOA pf2 (uncommitted diff)

Scope: `model.rs`, `gpu.rs`, `tune.rs`, `engine.rs`, `gemm_mmq_gu_q8.comp`, `mmv6.comp`, `selftest.rs`.

Verification run:
- `cargo build --release` OK.
- `glslc -O` + `spirv-val` all `.comp` OK; `spirv-opt` BSOA spec (10:2) + val OK.
- `cargo test --release -p bespoke-cherry-inkling2`: 44 passed.
- GPU selftest `CHERRY_GU_BSOA=1 ... selftest --filter bsoa`: parity arms 0 bit-diffs, both negative controls 18432 diffs, but **2 kernel checks failed** (mutation control). Result: `bsoa: FAIL`.

## BLOCKER
- **B1 — Mutation control is non-vacuous in SITU=1.** `selftest.rs` `bsoa_check` mutates `planed_b` with `mutated.swap(h0, h1)` where `h0=sp_b.a`, `h1=h0+rows*4`. That swaps only **one byte** of the two 4-byte qs halves instead of all 4 bytes. SITU=1 arm reports `swapped-halves 0 bit-different` → FAIL; SITU=0 reports 2 bit-different but may also trip the nonzero/finite threshold. Gate acceptance requires 0 FAIL. Fix: swap the full 4-byte halves (`for i in 0..4 { mutated.swap(h0+i, h1+i); }`). Until fixed/re-run: NO-GO.

## MAJOR
- **M1 — `mmv6_min_wgs` post-clamp can violate its own occupancy floor.** `engine.rs` `mmv_moe_situ` raises WAVES to `max(2, ...)` after `mmv6_min_wgs`. If the min_wgs search legitimately selected 1 wave (because 2 waves fell below `min_wgs`), forcing 2 waves leaves fewer workgroups than `min_wgs`. Correctness preserved (BSOA SITU needs sector fill), but occupancy heuristic regresses. Consider clamping the selected waves up only when `wgs(2) >= min_wgs`, else keep the min_wgs-chosen value and accept BSOA constraint; or document as accepted tradeoff.
- **M2 — Mutation-control threshold brittleness.** `count(... min_nz)` requires `nz >= min_nz && all finite`. A 1-byte mutation that zeroes one output can drop below threshold and fail even though layout sensitivity holds. Full 4-byte swap (B1) mitigates; alternatively assert `dm > 0` only for the mutation arm.

## MINOR
- **m1 — `mmv6.comp` `group_dot_bsoa` rows expression.** `rows = (SITU != 0u ? 2u : 1u) * p.M` is correct for both arms (SITU=0: p.M=2ff; SITU=1: p.M=ff), verified against repack stride. No OOB.
- **m2 — `gemm_mmq_gu_q8.comp` BSOA prefetch strict bounds.** `kb+TK<end`, `k0+TK<end`, `k0+2*TK<end` are strict and correct for tail; `m0>=p.M` return plus `ff%64==0` guarantees `row_addr` in-range. No GPUVM hazard found.
- **m3 — `repack_expert_bsoa` offsets sum correctly.** d @ 0, qs @ `a+(((s*8+ib)*2+h)*rows+row)*4`, aux @ `b+((s*8+ib)*rows+row)*4`; total 2,032,128 B for `[2304,2304,128]`. Unit test + permutation test pass.
- **m4 — u32 soa_kind migration complete.** `mmv6_spec_soa(u32)` callers in `tune.rs`, `selftest.rs` (lines 842/1012/3637), `gu_fuse_q8_one` all migrated; `soa_flag()` returns kind. No bool remnants.
- **m5 — Boot guard placement correct.** `Card::new` asserts before `upload_card`; fail-closed. Replay bit 27 (`ARM_GU_BSOA`) set unconditionally in `arms_for` when armed.
- **m6 — `layout_of` error propagation.** Uses `?` in both sizing and repack paths; fail-closed boot on non-repackable fmt 9.

## Verdict
**NO-GO** for running the GPU gate until B1 is fixed and `selftest --filter bsoa` re-runs with 0 FAIL. Kernel parity itself is green (0 bit-diffs all WAVES/SITU/TLDS; prefill 0 byte-diffs).