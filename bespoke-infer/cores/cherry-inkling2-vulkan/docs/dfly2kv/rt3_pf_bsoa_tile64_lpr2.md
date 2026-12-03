# Pass 3 Red-Team: tile64 BSOA + RPW=32/LPR=2 decode (cherry-inkling2-vulkan)

Verdict: **GO** — run the GPU gate.

## Cross-check 1 — model.rs tile64 byte placement vs shaders

`model.rs::repack_expert_bsoa_fmt9` and `_iq2` lay out:
- `d [tile][sb][64]` u16 at `((tile*sb+s)*64+rt)*2`
- `qs [tile][bi][half][64]` u16/u32 at `a + (((tile*sb*8+bi)*2+h)*64+rt)*w`
- `extra [tile][bi][64]` u8/u16/u32 at `b + ((tile*sb*8+bi)*64+rt)*w`

`gemm_mmq_gu_q8.comp::bsoa_load`: `didx=(tile*dmp+sb)*64+rt`, `qidx=((tile*dmp*8+bi)*2+h)*64+rt`, `aidx=(tile*dmp*8+bi)*64+rt` — matches (dmp=K/256=sb-count). `mmv6.comp::group_dot_bsoa`: `didx=(tile*dmp+sb)*64+rt`, `qidx=(tile*dmp*8+bi)*128+rt` (half stride 64), `aidx=(tile*dmp*8+bi)*64+rt` — matches. All four formats (6/7/8/9) covered in model tests (`bsoa_planes_are_tile64_for_all_formats`) and selftest `bsoa_check_fmt`.

## Cross-check 2 — mmv6.comp LPR=2 reader

- 4 accumulators `s0/s2/s4/s6` over `j += 8` calling `group_dot_bsoa(..., j+ib+{0,2,4,6})`, then `acc = (s0+s4)+(s2+s6)`; reduction finishes with existing `if (LPR>=2) acc += subgroupShuffleXor(acc,1)` (xor-1). Matches research §2.1.
- `ridx = PAIRED ? row + upper*p.M : row` passed to `group_dot_bsoa` so SITU=1 reads up weights from paired row. Good.
- Grid: tune.rs `wgs = rows.div_ceil(32*wv)` with rpw=32 → 18 WGs (research §5). `mmv6_min_wgs` skipped for BSOA so the 18-WG grid is not lowered. Good.
- n=1/2/4/8 exercised in selftest production path (`for n in [1,2,4,8]`) with SGN=1 both arms.

## Cross-check 3 — tune/gpu/engine

- `BSOA_CHOICE = 2004`, `CANDIDATES_VERSION = 27` unchanged. `is_bsoa` keys on `SOA_BLOCK`; row-major (c=1) path untouched.
- `mmv6_choice_s` forces spec_bsoa (RPW 32, W4, SGN1, TLDS1, XLDS2, UNR0) and ignores cached choice bits; `mmv6_min_wgs` no-ops for BSOA.
- `key_t` appends `-bsoa` for SOA_BLOCK tensors; choice_s returns fixed 2004 before cache lookup.
- engine.rs: BSOA forces RAW=0 fused prefill path, fails closed on dedup gate_up, skips min-wgs in both mmv_moe and mmv_moe_situ, ARM_GU_BSOA bit 27 set. Non-BSOA SoA tensors still use 2000..4000 family. Build + 48 lib tests pass.

## Cross-check 4 — selftest bsoa_check non-vacuity

- Negative controls: canonical bytes read with BSOA reader (d1>0), BSOA bytes read with canonical reader (d2>0), swapped q-halves mutation (dm>0) with `nmut>0` ensure. min_nz thresholds enforced. Production path compares canonical LPR8 vs BSOA RPW32 at n=1/2/4/8 SITU 0/1. Prefill anchor compares gemm_mmq→situ_q8 vs both fused arms byte-for-byte. Non-vacuous.

## Findings

- BLOCKER: none.
- MAJOR: none.
- MINOR: selftest production grid over-provisions (`rows.div_ceil(32)` = 72 WGs vs engine's 18); guarded by `row < p.M`, no correctness impact. Bench path uses `mmv6_rpw` (8) for SoA tensors including BSOA — bit-exact LPR=8, not production RPW, but bench-only.

## Verdict

GO. All four checks pass; build and unit tests green. Run GPU gate (`selftest --filter bsoa` + decode gate).
