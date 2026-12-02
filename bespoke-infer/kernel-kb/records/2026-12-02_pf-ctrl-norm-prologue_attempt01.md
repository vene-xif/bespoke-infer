---
task: cherry prefill F32 ctrl_down (gfx1030, D=2304, n up to 2048, [64 x 4608] weights, KS=16 split-K): delete the normalized-concat round trip by fusing cur/msg RMS scaling into the shipped gemm2 tile
platform: gfx1030
stage: refine
state: memory-bound (owner spec: ctrl+ctrl_down 18.6 + 55.2 ms, 113.2 MB of concat traffic per control tile)
action: add `NORM` (constant_id 13) to gemm2.comp and ctrl modes 3/4, plus a 100-B-push NORM gemm2 wrapper behind CHERRY_PF_CTRL_NORM_PROLOGUE (replay bit 30)
compiled: yes
correct: unknown on GPU; static bit-exact argument (same f32 product, KS=16 slice order and split-K/ksum order)
tolerance: exact bitwise f32 for cgate / cgate-derived logits
latency_ms: unknown
speedup_vs_baseline: unknown (spec estimate ~9 ms on ctrl+ctrl_down at 4096 tokens, not measured)
verifier: glslc -O --target-env=vulkan1.3 -Iengine/shaders + spirv-val --target-env vulkan1.3 --scalar-block-layout (100/100 .comp + NORM=1 specialization); cargo build --release -p cherry-inkling2-vulkan; cargo test --manifest-path engine/Cargo.toml (54/54)
verdict: inconclusive (strict default 0 pending owner shaderstats / bit-diff / ABBA / KL / spec-check gates)
---

## Evidence

All 100 shaders compile and validate; the NORM=1 specialization (`0:0 1:0 2:16 3:8 4:16 5:16 8:4 13:1`) also validates. The release build and all 54 CPU tests are clean; two tests pin the prefill-only gate and the distinct replay bit. No GPU dispatch, shaderstats, ABBA or KL measurement was made in this pass.

The arithmetic argument: ctrl mode 0/2 computes `sa = 1/sqrt(wg_sum(x*x)/D + 1e-6)` and stores `f32(x*sa)` to cg, which gemm2 later reads as a vec4. Mode 3/4 computes the identical `sa` (same loads, same per-lane `a += x*x`, same `wg_sum`) and stores only `sa`. Gemm2's NORM arm loads raw `cur`/`msg`, multiplies each vec4 component by the staged `sa` and stores the same 32-bit product into `Xt`. The tile (RM=4/TN=128/TK=16/KS=16), kq order, 16-slice split-K and `ksum` are unchanged, so every FMA and every partial-sum addition has the same operands in the same order.

## Why it should work

`D = 2304` is divisible by both `TK = 16` and the 288-value K slice, so a slice is entirely `cur` (z < 8) or entirely `msg` (z >= 8); the per-step `k < D` select is wave-uniform. The removed cg write + cg read are two of the three 37.75 MB f32-matrix passes on the control path; the replacement raw `cur`/`msg` read keeps the third, so net removable traffic is one third of the control path, not two thirds. The cost is 1,024 B of extra LDS and four scale registers per thread; the first K loop barrier publishes the scale staging without a new barrier.

## When to apply

Plain prefill only: `k.pf()`, `spec != 2`, no emulation, `AUX_SKIP=ctrl` free, F32 [64 x 2D] control shape, `CHERRY_PF_CTRL_NORM_PROLOGUE=1`. `AUX_PROF=1` deliberately keeps the arm on so `ctrl` and `ctrl_down` can be timed. Replay bit 30 freezes the changed dispatch set independently of bit 15 (Fusion A) and bit 31 (RM=4 down).

## When not to apply

Toggle 0 (the default), decode, speculative verify (`spec=2`), emulation, skipped controls and other tensor shapes keep mode 0/2 pre-norm and the tuned `mmv_l` ctrl_down. This is not the reverted Fusion B: it does not use a 32x32 tile or a single-pass K reduction, and it makes no claim about changing the sum order.

## Reopen / gate

Owner: cold-cache shaderstats (gemm2 NORM <=18 KiB LDS, <=128 VGPR, Scratch 0), `ctrl_down[0..3]` 0/65536 bit diffs and bit-identical cgate, paired ABBA 4096-token prefill accepting only >=5 ms on ctrl+ctrl_down with KL <=1e-5, and `spec-check --widths 0,1,3,7` (0/128). Keep the toggle at 0 until those pass.
