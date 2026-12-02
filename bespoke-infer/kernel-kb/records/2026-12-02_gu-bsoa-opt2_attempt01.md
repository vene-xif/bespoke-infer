---
task: cherry-inkling2-vulkan fmt 6/7/8/9 (IQ2_XXS/XS/S / IQ3_XXS) gate_up BSOA prefill `gemm_mmq_gu_q8.comp` (SOA=2, RAW=0, RN=4, TK=32, 256 threads/WG); LDS IQ2 codebooks, superblock-d hoist, 64-bit xprefetch
platform: gfx1030
stage: refine
state: unknown (no GPU dispatch or profiler run in this pass; owner probe baseline 468.7 ms / 4096 tokens)
action: stage IQ2 grid/ksign codebooks in specialization-sized LDS before the existing barrier, cache the converted superblock d in one register refreshed at kb%8==0, and load each xpre word pair as one aligned uvec2 with the scale load guarded to part 0
compiled: yes
correct: static bit-exactness models passed; GPU byte/KL parity not run
tolerance: bitwise (Q8_1 output bytes / YHASH unchanged; decoded packed i8 words and f32 scale words compared as raw 32-bit patterns)
latency_ms: unknown (no GPU benchmark run in this pass)
speedup_vs_baseline: unknown
verifier: glslc -O --target-env=vulkan1.3 -Iengine/shaders + spirv-val --target-env vulkan1.3 --scalar-block-layout (100/100 shaders and 8/8 fmt 6/7/8/9 x SOA=2/1 specializations via spirv-opt --set-spec-const-default-value); cargo build --release -p cherry-inkling2-vulkan; cargo test --manifest-path engine/Cargo.toml (52/52 PASS); Python old-vs-new models (1,880 dd steps, 30,000 decode groups, 100,000 xpre blocks)
verdict: inconclusive (bitwise-exact static landing; GPU parity, shaderstats and ABBA gate pending)
---

## Evidence

- **Opt 1:** `IQ2G` / `IQ2KS` are declared with specialization-constant sizes (`IQ2_LDS = SOA==2 && fmt 6..8`). The existing `barrier()` at the top of the BSOA arm now publishes them; 256 lanes copy `IQ2_GRID` (512/1024/2048) grid words and 128 ksign words in coalesced 4-B steps. `bsoa_decode_w` reads the same 32-bit words from LDS instead of `p.tabs`; all masks, `gi`/`sg` expressions, `apply_sign_mask4_z` trees and `SM[16]` are unchanged. 30,000 randomized old-vs-new decode groups matched bit-for-bit for fmt 6/7/8.
- **LDS bytes** (analytic, `BUF=2`, `TM=128`, `TN=64`): fmt 6 13,912 + 2,560 = 16,472 (17 KiB allocated); fmt 7 14,936 + 4,608 = 19,544 (20 KiB); fmt 8 14,936 + 8,192 = 23,128 (24 KiB); fmt 9 unchanged 16,408 (17 KiB). RN=8 / TN=128 selftest shape adds 4,608 B (fmt 8 max 27,736 B, 28 KiB). `reported + 1023 >= analytic_true` holds with the L-067 padding margin; worst case 2 x 24 KiB (or 2 x 28 KiB at TN=128) stays below the 32 KiB/WG target.
- **Opt 2:** `g_d` replaces the per-step `dd` out-param and `unpackHalf2x16`; `bsoa_load(k0,...,first)` refreshes it only when `first || (kb & 7u)==0u`. Prefetch is two tiles ahead: the call loading `kb_p = k0+2` refreshes `g_d` exactly when `kb_p` crosses an 8-block boundary, one decode before `kb_p` becomes the consumed tile. A model over 10 tile origins (including non-aligned starts) x 9 K spans matched the paired `d` word on all 1,880 decoded prefetch steps, including 17/64/65-step spans across multiple superblocks. `d` is the identical f16->f32 conversion; no scale is reused across a superblock boundary.
- **Opt 3:** `xpre_load` issues `U64v(...).v[0]` (`OpLoad %v2uint ... Aligned 8` at all three call sites in the specialized SPIR-V) and loads the scale only when `part == 0u && g_xok[pass]`. `xpre_commit` stores `Xs` only on `part == 0u`, so the 3/4 discarded loads and the invalid-token 0.0 are gone without changing committed data. 100,000 randomized 40-B blocks matched the committed `(w0, w1, Xs)` raw words.
- **Boundaries:** push layout (124 B), dispatch spec/grid, `TK`, `BUF`, barrier count and order, `WT`/`SM` for fmt 9, `FP4_LUT`, `mmv6`, epilogue, replay bit 27, engine and selftest are untouched. `CHERRY_GU_BSOA` remains opt-in at 0.

## Why it worked or failed

All three changes move *where* identical bits are read, not *how* they are combined: LDS words are verbatim `p.tabs` copies, `g_d` is the same converted value refreshed on the same `sb` changes, and the dwordx2 load returns the same two dwords in the same order. The guard on `dv` removes loads already discarded by the commit. The expected win is fewer global transactions and less unpack ALU; no speed claim is made without a paired on-engine A/B.

## When to apply

Only the `SOA == 2u`, `RAW = 0` prefill path in `gemm_mmq_gu_q8.comp` for fmt 6/7/8/9 on gfx1030, with the existing two-tile-ahead prefetch order intact. Keep `CHERRY_GU_BSOA=0` until `selftest --filter bsoa` is 0 FAIL, shaderstats shows <=128 VGPR / 0 spills / Scratch 0 and the LDS table above at >=2 WG/CU, and a paired 4096-token ABBA shows >10 ms with no other tag >1 ms and unchanged YHASH.

## When not to apply

Canonical / row-major SoA (`SOA != 2`), `RAW != 0`, NVFP4, decode (`mmv6`), or any future change that reorders the two-ahead prefetch: the `kb & 7u` guard assumes `g_d` is refreshed by the load that pairs with the consumed `qd`/`aux`. A different prefetch distance needs a new proof and a new record, not a reused guard.
