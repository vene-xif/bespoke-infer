---
task: Tier 2 gfx1030 GPU selftest failures on x_quant3 (ROI #12), pf_ctrl_gf (#9), pf_mix_fused (#10), pf_router_mrow (#11) — host fixture diagnosis and fix
platform: gfx1030
stage: draft
state: unknown (no GPU run in this pass; owner-supplied failure logs)
action: Fix four host-side selftest fixture bugs — per-block Q8_1 byte compare, cgate baseline x stride, mix_b pad+conv push tail, and n-dependent logits index guards — without changing any shader or engine dispatch
compiled: yes
correct: unknown (card re-run pending)
tolerance: 0 bit diffs / 0 byte diffs / 0 nonfinite; x_quant3 sum=false pins word 9 to +0.0f, sum=true compares all 40 B per block
latency_ms: unknown
speedup_vs_baseline: unknown
verifier: glslc -O --target-env=vulkan1.3 -Iengine/shaders + spirv-val --target-env vulkan1.3 --scalar-block-layout (100/100 shaders); cargo build --release --bin cherry-inkling2-vulkan; cargo test --release -p bespoke-cherry-inkling2 (34/34); owner card rerun of selftest --filter {x_quant3,pf_ctrl_gf,pf_mix_fused,pf_router_mrow}
verdict: inconclusive (fixture fixes only; no kernel code or default changed)
---

**Evidence (owner card report + static proof):** `x_quant3` failed only at `sum=false` (12/12) and never at `sum=true`; 512 byte diffs at n=1/K=2304/count=1/shared, 1546 at count=3/unshared, 682 at K=3072 and 2056 at n=4 — all match `blocks_in_contiguous_prefix * 4 B sum word * 2` replays: at K=2304, `total=2880`, prefix `2880/40*36=2592` spans 64 complete blocks and their sum words, giving 64*4*2=512 exactly; 0 nonzero sum words confirms the shader's zeroing arm works. `pf_ctrl_gf` diffs are exactly `(n-1) * D * 2` (13,824 = 3*2304*2 at n=4), with row 0 clean: only the rows whose baseline `x` read crossed the packed `[n][64]` buffer boundary differ. `pf_mix_fused` panicked at 124 == 180, i.e. the fixture's `mix_b` push ends 56 B before the shader's declared block (4 B `pad` + 52 B conv tail). `pf_router_mrow` panicked at `len 128, index 128` on the first shape (n=1, `logits = n*NE`), from the unconditional `lv[NE]` write.

**Why it worked or failed:** all four defects were in the comparison/push/index math of the newly added host fixtures, not in `x_quant3.comp`, `gemm2_gf.comp`, `mix_fused.comp`, `router_mrow.comp` or `engine.rs`. The shader/engine push layouts and strides match their canonical twins (`x_quant.comp`, `Engine::gemm`'s `ldx = t.k()`, `Engine::mixes` no-conv tail, one WG per router row). Fixing the fixtures restores the intended invariant — byte-exact Q8_1 quant words and pinned sum word, F32 bit-exactness over the same activations, complete push blocks, in-bounds special values — without lowering any threshold or skipping a case.

**When to apply:** rerun the four GPU filters on cherry before any Tier 2 arm is measured or promoted; the fixes are host-only so no replay key or default changes.

**When not to apply:** do not use these results as kernel parity, KL, shaderstats or A/B evidence; no GPU kernel ran in this pass.
