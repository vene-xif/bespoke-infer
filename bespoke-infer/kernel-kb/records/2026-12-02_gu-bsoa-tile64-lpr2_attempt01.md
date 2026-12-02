---
task: cherry-inkling2-vulkan fmt 6/7/8/9 (IQ2_XXS/XS/S / IQ3_XXS) ffn_gate_up_exps, K=2304 rows=2304 sb=9, 13 layers x 128 experts; in-place tile64 BSOA + RPW=32/LPR=2 mmv6 decode reader
platform: gfx1030
stage: refine
state: memory-bound (owner probe: 32-B sector amplification on the untiled block-major planes)
action: permute the ONE gate_up tensor into 64-row tiles and replace the BSOA decode reader with LPR=2 + the replicated xor4/xor2/xor1 reduction tree; force WAVES=4/SGN=1/TLDS=1/XLDS=2/UNR=0 instead of replaying the tuned 3416
compiled: yes
correct: bitwise host tests pass (48/48); GPU bit-identity shown in the owner's standalone probe (YHASH table), in-engine selftest/spec-check still owner-gated
tolerance: bitwise (f32 to_bits for decode; Q8_1 byte stream for prefill); negative controls require >=1 finite nonzero differing value
latency_ms: owner probe, best of 10: canonical 0.0598-0.0601 ms/visit n=1; tile64 LPR2/W4/SGN1 0.0520-0.0521 (-7.9 us); untiled shipped BSOA 3416 0.0801 (+20.2 us); n=8 tile64 0.294-0.296 vs canonical 0.296-0.298 (parity). Prefill 2048 tok 4.176-4.184 vs 4.189-4.193 untiled BSOA and 5.005-5.032 shipped RAW=1, same YHASH.
speedup_vs_baseline: n=1 -13.2 % per visit; n=8 parity/-1.6 %; predicted bench-ram 32768 13.97 ms/step (canonical 14.20 - 29*7.9 us). NOT re-measured in-engine here.
verifier: glslc -O --target-env=vulkan1.3 -Iengine/shaders + spirv-val --target-env vulkan1.3 --scalar-block-layout on all .comp incl. BSOA specializations; cargo build --release --bin cherry-inkling2-vulkan; cargo test --release -p bespoke-cherry-inkling2 (48/48). No GPU dispatch, full-model benchmark or service touch.
verdict: statically adopted behind CHERRY_GU_BSOA=0; owner GPU decode/spec/prefill gates pending
---

## Evidence

- Tile64 planes: `d [tile][sb][64]` u16, `qs [tile][bi][2][64]` (u16 for fmt 6, u32 for 7/8/9), `extra [tile][bi][64]` (u32/u8/u16/u32 for fmt 6/7/8/9), `tile = row/64`, `rt = row%64`, `bi = sb*8+ib`. Sizes are unchanged: 41,472 + {663,552+663,552 / 1,327,104+165,888 / 1,327,104+331,776 / 1,327,104+663,552} = 1,368,576 / 1,534,464 / 1,700,352 / 2,032,128 B per expert; zero extra VRAM.
- The q plane's `bi` stride is `2*64` elements, not 64: a unit test that pins byte placement for rows 0/63/64/127 and bi 0/7 caught an early implementation where adjacent `bi` and `h` planes overlapped (byte-multiset failure).
- LPR=2 lane `ib` (0/1) owns residues `ib, ib+2, ib+4, ib+6` of each 8-group superblock; `acc = (s0+s4)+(s2+s6)` is the canonical `t_ib + t_(ib+2) = u_ib`, and the existing xor-1 finishes `u0+u1`. A naive one-lane-per-row sum in the owner's probe gave YHASH `9ffff6516e9d26ea` vs canonical `69e58a45105dcce8`, proving the local tree is required.
- Owner probe hashes: canonical == tile64 at n=1 (1 and 29 visits), n=2, n=4, n=8 (1 and 8 visits), SITU 0/1 and prefill 2048 tok; e.g. n=1 `69e58a45105dcce8`, n=8/8 visits `5fab9ad774d142f6`, prefill `cd80cfcfe4a4be00`.
- Tuned 3416 (W16/UNR1/SGN0) is pathological at 0.0801 ms/visit n=1 and 0.555 ms/visit n=8; the fixed spec is enforced in `gpu::mmv6_spec_bsoa`, `tune::mmv6_choice_s` and `tune::tune_one`, with `is_bsoa()` short-circuiting the choice cache. `CANDIDATES_VERSION` stays 27 (a global bump previously re-tuned unrelated nb=1 shapes and broke the n=1 <-> spec=2 contract).

## Why it worked or failed

Untiled block-major planes put q01/q23 about 9 KiB apart and let a wave touch half of each 32-B sector; at LPR=2 a 32-lane half-warp reads 16 rows x 2 groups = 64 B per field (two full sectors), and `d` becomes 16 x 2 B = one full sector. Tile64 keeps all four streams of one 64-row tile inside ~56 KiB, which restores n=8 parity where DRAM page locality matters. The reduction tree preserves the canonical FP association order, so the speedup is traffic-only, not an approximation.

## When to apply

fmt 6/7/8/9 gate_up on gfx1030 with `ff % 64 == 0`, wave64, MMQ+XQ+GU-fuse+SITU-Q8 on, default AUX_GU geometry, no dedup-GU/TN128/A256, `CANDIDATES_VERSION=27`, replay bit 27. Keep `CHERRY_GU_BSOA=0` until cold-cache shaderstats, `selftest --filter bsoa` (including the production n=1/2/4/8 parity sweep), prefill byte/KL and `bench-ram 32768`/spec-check gates pass. Both prefill and decode must read the same in-place tensor; there is no dual-copy fallback.

## When not to apply

Other formats/tensors, padded or non-multiple-of-64 row shapes, AUX_EMU=1, wave32, or any stale uploaded BSOA buffer from the previous layout. Do not reintroduce the `mmv6_min_wgs`/WAVES>=2 clamps for BSOA: n=1 is 18 tiles x 8 pairs = 144 workgroups, and W2 halves the sector fill. Do not globally bump `CANDIDATES_VERSION` to invalidate a cached 3416; the forced spec already does that.

## Follow-up

GPU gates listed above are outstanding. If a later tune is wanted, constrain candidates to RPW in {16,32,64}, WAVES in {2,4,8}, SGN=1, TLDS=1, XLDS=2, UNR=0 and keep the `-bsoa` key.
