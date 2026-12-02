---
task: prefill loop controls (q/k/v and ffn) on cherry: remove the cgain/cforget and [n][2D] cg VRAM round-trips; F32 W[64 x 4608] down and W[D x 64] gain/forget, n=2048
platform: gfx1030
stage: draft
state: unknown
action: add gemm2_gf_post (fused gain+forget+GEMM epilogue) and gemm2_ctrl_down (inv_rms LDS scaling of raw cur/msg, 32x32 tile), plus ctrl.comp modes 3/4 writing only inv_rms; strict CHERRY_PF_CTRL_FUSE_IO=1, replay bit 15
compiled: yes
correct: unknown
tolerance: none measured yet; plan F32 exact Math with ABBA KL <= 1e-5 vs toggle-off and 0/128 spec-check
latency_ms: unknown
speedup_vs_baseline: unknown
verifier: glslc -O --target-env=vulkan1.3 -Iengine/shaders + spirv-val --target-env vulkan1.3 (101/101 shaders); cargo build --release -p cherry-inkling2-vulkan from /home/vene/Projects/Bespoke; cargo test --manifest-path engine/Cargo.toml (50/50)
verdict: inconclusive
---

## Evidence

All three touched/new shaders compile and validate. The release build is warning-free and all 50 CPU tests pass, including two new tests pinning the prefill-only gate and replay bit 15. No GPU was dispatched: latency, occupancy, KL and logit parity are unmeasured here. The 58 GB / -60..-95 ms figures are from the owner's spec, not from this task.

The down GEMM is single-pass over K=4608 rather than the old 16-way split-K + `ksum`, so the F32 sum order (not the product order) changes; bit-identity is not claimed and the ABBA/KL gate must decide.

## Why it should work

Fusion A (`gemm2_gf_post.comp`): one RM=4 / RN=8 / TK=16 (TM=64, TN=128) dispatch computes both gain and forget tiles with the same sequential FMA order as `gemm2_gf`, then applies `(x - tanh_s(f)*x) + tanh_s(g)*xm` per `(tok, m)` straight into `dst`. `dst == cur` when there is no post norm, and each thread owns exactly one element, so the in-place write cannot race another thread's read. When a norm exists, `dst` is the following input-norm buffer, followed by the unchanged `rmsnorm_n` call. LDS = 4 KiB gain + 4 KiB forget + 8 KiB X = 16 KiB.

Fusion B (`ctrl.comp` modes 3/4 + `gemm2_ctrl_down.comp`): modes 3/4 compute the unchanged `1/sqrt(mean(x^2) + 1e-6)` but write only one float per `(row, half)` into the first `n*2*4` bytes of the existing `c.cg` slice (zero extra VRAM). `gemm2_ctrl_down` stages these 256 floats once per workgroup and scales the raw `cur` / `msg` X loads on the fly; `D = 2304` is a multiple of `TK = 16`, so the cur/msg branch is WG-uniform. Its 32x32 tile gives 2 x 64 = 128 WGs at n=2048 (80 CUs), instead of the 16 full-width WGs the 128-token tile would launch. LDS = 2 KiB Wt + 2 KiB Xt + 1 KiB SA.

## When to apply

Exactly the plain-prefill visits that already satisfy the Tier-2 F32 control-shape gate (down [64 x 2D] F32, gain/forget [D x 64] F32): `k.pf()`, `spec != 2`, no emulation, no `AUX_SKIP=ctrl`, toggle on. Replay bit 15 separates recorded CBs from the toggle-off arm; AUX_PROF=1 deliberately keeps the arm enabled so the exact fused tags can be timed.

## When not to apply

Decode, speculative verify (`spec=2`), emulation, skipped controls, and any shape outside the F32 control gate keep the shipped paths byte-for-byte. `CHERRY_PF_CTRL_FUSE_IO=0` is the unchanged HEAD dispatch set.

## Reopen / gate

Owner must run cold-cache `RADV_DEBUG=shaderstats` (gf_post 16 KiB LDS, ctrl_down 5 KiB, 0 spills / 0 scratch), a GPU selftest comparing both fusions against toggle-off on real tensors, ABBA 4096-token prefill with `KL(A||B) <= 1e-5`, `short.ref.f32` KL <= 0.003506, `bench-ram 32768` decode regression, and `spec-check --widths 0,1,3,7` (0/128). Keep the default at 0 until all pass.
