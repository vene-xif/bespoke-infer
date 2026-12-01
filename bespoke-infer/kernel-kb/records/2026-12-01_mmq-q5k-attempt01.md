---
task: Prefill dense Q5_K (fmt 4) GEMM on cherry/gfx1030 - dot4 arm in gemm_mmq_v5.comp (176-B blocks, v_dot4_i32_i8) routed from gemm2 by strict opt-in CHERRY_MMQ_Q5K
platform: gfx1030
stage: draft
state: unknown
action: add FMT=4 staging (low nibbles + high-bit plane + Q4_K-style sc/mn min term), widen the three XQ/Xsum/dots guards to MIN_TERM, and route fmt 4 canonical XQ v5 visits into the existing v5 pipeline without adding 4 to mmq_fmt()
compiled: yes
correct: unknown
tolerance: selftest q5k_dot4 CPU mirror vs gguf_dequant at 1e-6 and GPU rel L2 < 1e-6 with 0 nonfinite; engine KL gates still owner-pending
latency_ms: unknown
speedup_vs_baseline: unknown
verifier: glslc -O --target-env=vulkan1.3 -Ishaders shaders/gemm_mmq_v5.comp + spirv-val --target-env vulkan1.3 --scalar-block-layout; spirv-dis (one OpSDot per Q5_K body, no scalar fallback); cargo build --release -p cherry-inkling2-vulkan; cargo test --release -p bespoke-cherry-inkling2; owner pending selftest q5k_dot4 + KL + ABBA
verdict: inconclusive
---

**Evidence:** Static-only implementation on clean HEAD 8c859fa. Each 32-value group uses 8 packed i8 products (`q = low nibble | high bit << 4`, q in 0..31) with `wsc = d*sc`, `wmn = -dmin*mn`, `g_acc += float(iacc)*(ws*xs)` then `g_acc += wm*xsum` (no pre-subtraction/reassociation). Max |dot| per group <=31,496, a K=3072 row stays <1.3e7 inside i32. `mmq_fmt()` deliberately stays `2|3|5|9|11`, so v4 gemm_mmq never receives fmt 4. Replay bit 14 fences the route; no new buffer or VRAM growth. No GPU binary was run here.
**Static gates (2026-12-01):** `glslc -O --target-env=vulkan1.3 -Ishaders shaders/gemm_mmq_v5.comp` + `spirv-val --target-env vulkan1.3 --scalar-block-layout` PASS; `spirv-dis` shows 2,304 `OpSDot` instructions in the generic SPIR-V (all format arms); `cargo build --release -p cherry-inkling2-vulkan` 0 warnings; `cargo test --release -p bespoke-cherry-inkling2` 34/34 PASS. The new `q5k_dot4` fixture CPU-mirrors the v5 decode and checks it against `gguf_dequant` at 1e-6; GPU dispatch and KL are owner-pending.

**Why it worked or failed:** The staged integers are exactly the dq.glsl Q5_K decode terms; XQ uses the same Q8_1 bytes as every other mmq path. The numeric path differs from gemm2, so it needs the owner's KL/top-1/NLL gate rather than a bit-identity gate.

**When to apply:** canonical dense fmt 4 prefill when CHERRY_MMQ=1, CHERRY_NO_MMQ_V5 unset, CHERRY_MMQ_NO_XQ unset and CHERRY_MMQ_Q5K=1; composes with TK32/RN4.

**When not to apply:** SoA, MoE, XQ=0, v4 fallback (CHERRY_NO_MMQ_V5=1), decode and spec=2 verify. Do not add fmt 4 to mmq_fmt(): that selects v4 gemm_mmq, which has no Q5_K arm.
