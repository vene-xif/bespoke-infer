---
task: cherry prefill loop-control gate fusion (gfx1030): fused gain+forget GEMM with L-004 gate epilogue, D=4608, n=2048
platform: gfx1030
stage: refine
state: unknown (no ncu/nsys; owner paired ABBA only)
action: keep Fusion A (`gemm2_gf_post.comp`), flip `CHERRY_PF_CTRL_FUSE_IO` default to 1, and remove Fusion B (`ctrl.comp` modes 3/4 + `gemm2_ctrl_down.comp`)
compiled: yes
correct: yes (owner GPU report: 100% bitwise identical, KL 0.000000)
tolerance: bitwise identical / KL 0.000000
latency_ms: 1660 -> 1650 (owner paired ABBA, 4096-token prefill)
speedup_vs_baseline: 1.006x (~10 ms)
verifier: glslc -O --target-env=vulkan1.3 -Iengine/shaders + spirv-val --target-env vulkan1.3 --scalar-block-layout (100/100 .comp after the deletion); cargo build --release -p cherry-inkling2-vulkan; cargo test --manifest-path engine/Cargo.toml (52/52)
verdict: adopted
---

## Evidence

Owner GPU gate: Fusion A is 100% bitwise identical (KL 0.000000) and paired ABBA goes 1.66 s -> 1.65 s at 4096 tokens. No GPU was dispatched in this pass; static checks are the compile/validation above and 52/52 CPU tests (including the prefill-only gate and replay-bit-15 tests).

## Why it worked

`gemm2_gf_post.comp` computes both [n][D] control GEMMs in one RM=4/RN=8/TK=16 tile and applies the unchanged L-004 gate `(x - tanh_s(f)*x) + tanh_s(g)*xm` per owned `(tok, m)` in the epilogue, removing the cgain/cforget VRAM round-trip. `rmsnorm_n` still runs when a post norm exists. The down projection, `cg` write/read and quantization path stay exactly as shipped.

## When to apply

Plain prefill visits with the F32 control shape gate (`k.pf()`, `spec != 2`, no emulation, no `AUX_SKIP=ctrl`), default ON; `CHERRY_PF_CTRL_FUSE_IO=0` opts out, replay bit 15 keeps recorded CBs isolated. Deliberately allowed under `AUX_PROF=1` for exact `ctrl_gf_post` timing.

## When not to apply
- Decode, speculative verify (`spec == 2`), emulation and skipped controls keep the shipped dispatch set.

## Reopen / gate

Fusion B was unreachable (`if false && pf_io`) and had no GPU evidence; it is deleted, not deferred (see `deadends.md`). A future inv_rms-scaled raw-cur/msg `ctrl_down` needs its own measured ABBA before reintroduction.
