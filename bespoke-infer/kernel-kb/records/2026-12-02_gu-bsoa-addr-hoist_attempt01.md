---
task: cherry-inkling2-vulkan fmt 6/7/8/9 (IQ2_XXS/XS/S / IQ3_XXS) ffn_gate_up_exps tile64 BSOA prefill (gemm_mmq_gu_q8.comp, K=2304, ff=2304, TK=32, 256 threads/WG); hoist loop-invariant d/q/aux address math out of bsoa_load
platform: gfx1030
stage: refine
state: unknown (owner probe attributes ~+20 ms over 4096 tokens to untiled vs tiled BSOA; no on-engine A/B run here)
action: compute tile/rt/h byte bases once per thread in main's SOA==2 arm and reduce bsoa_load to per-K sb/kb offsets; reuse the hoisted r/h in bsoa_decode_w
compiled: yes
correct: address algebra exhaustively checked old vs new; GPU bit-identity not run
tolerance: bitwise (byte addresses unchanged; decode FP expression tree untouched)
latency_ms: unknown (no GPU benchmark run in this session by request)
speedup_vs_baseline: unknown
verifier: glslc -O --target-env=vulkan1.3 -Iengine/shaders + spirv-val --target-env vulkan1.3 --scalar-block-layout (99/99); cargo build --release --manifest-path engine/Cargo.toml; cargo test --manifest-path engine/Cargo.toml (48/48); Python old-vs-new address model (19,464,192 tuples)
verdict: inconclusive (address-exact static landing; shaderstats/selftest/ABBA speed gate pending)
---

## Evidence

- Old `bi = sb*8 + ib` is exactly `kb`, so the multiply/add chain disappears. The three old indices decompose as `didx*2 = (tile*dmp*64 + rt)*2 + sb*128`, `qidx*qw = (tile*dmp*1024 + h*64 + rt)*qw + kb*128*qw`, `aidx*aw = (tile*dmp*512 + rt)*aw + kb*64*aw`; the parenthesised terms are loop-invariant.
- Exhaustive model check over fmt 6/7/8/9 widths (`qw` 2/4/4/4, `aw` 4/1/2/4), K in {256,1024,2048,2304,3072,8192}, all 36 gate/up tile origins, all 256 lanes, all kb per K, random 64-bit `wbase`/plane offsets: 19,464,192/19,464,192 old and new (d,q,aux) byte triples identical with GLSL uint32 wrap modelled.
- Only `gemm_mmq_gu_q8.comp` changed: two file-level width constants, three globals for lane r/h plus d/q/aux bases, one hoist block in the `SOA == 2u` arm and the reduced `bsoa_load`. Push layout, `BUF`/`TK`, barrier count, LDS arrays, decode FP trees, host code, selftest and NVFP4 untouched.

## Why it worked or failed

No arithmetic association or rounding changes: only identical byte addresses are rebuilt in different places, so decoded values and the Q8_1 epilogue stay bit-identical by construction. The win, if any, is ALU: ~10-12 integer ops, one compare/select, two push loads and three 64-bit add chains per lane per K step collapse to one shifted 32-bit offset per plane. Whether that recovers the measured ~20 ms tile64 prefill delta is not established without a paired on-engine A/B.

## When to apply

Only the `SOA == 2u`, `RAW = 0` prefill path for fmt 6/7/8/9 on gfx1030, with bases rebuilt per workgroup/lane from `row_addr(g_r)` (including up-half rows: `tile` comes from the computed `wrow`, never `g_m0 >> 6`). Keep `CHERRY_GU_BSOA=0` until `selftest --filter bsoa`, cold-cache shaderstats (<=128 VGPR, 0 spills) and a paired ABBA 4096-token prefill confirm parity and a >10 ms win.

## When not to apply

Any canonical/row-major path, NVFP4, or a reader reached outside `main`'s BSOA arm: `g_r`/`g_h`/the three bases are assigned only there. Plane widths must remain `qw = 2` for fmt 6 else 4, and `aw = 1/2/4` for fmt 7/8/(6,9); a different layout needs a rewrite, not these constants. If ABBA is flat, keep the simpler tree and close the item as measurement-limited.
