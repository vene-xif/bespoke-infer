---
task: ROI #17b follow-up on cherry / gfx1030 - reuse attn_merge's allocated H[128] for the opt-in Q8_1 o epilogue with a 16-lane x_quant-exact quantizer
platform: gfx1030
stage: refine
state: launch-bound
action: stage all 128 post-gate outputs in H[128] behind one WG-uniform barrier, then let 16 lanes (4 Q8_1 blocks x 4 parts) load 8 consecutive H values and run x_quant.comp's exact max/sum/XOR-1/XOR-2/dx/round/clamp/pack4 math; remove the redundant explicit rec.barrier after the merge dispatch
compiled: yes
correct: unknown
tolerance: byte-exact Q8_1 blocks (40 B each incl. dx/sum f32 bits) vs x_quant.comp, plus bitwise f32 att output (GPU byte-compare fixture not run in this static-only task)
latency_ms: unknown
speedup_vs_baseline: unknown
verifier: glslc -O --target-env=vulkan1.3 -Ishaders shaders/attn_merge.comp + spirv-val --target-env vulkan1.3 --scalar-block-layout; cargo build --release --manifest-path bespoke-infer/cores/cherry-inkling2-vulkan/Cargo.toml; cargo test --manifest-path bespoke-infer/cores/cherry-inkling2-vulkan/engine/Cargo.toml --lib
verdict: inconclusive
---

**Evidence.** The previous epilogue gathered eight values per 8-lane part with XOR 1/2/4 and then ran a 10-shuffle 32-lane butterfly with `-3e38` / `-0.0` identities (13 shuffles total in SPIR-V). The new body has exactly 4 `OpGroupNonUniformShuffleXor` instructions (`spirv-dis` count): XOR 1 and XOR 2 on `mx` and `sum`, run by 16 lanes (`d < 16`) instead of 128. `blk_loc = d >> 2`, `blk = gl_WorkGroupID.y * 4 + blk_loc`, `part = d & 3`, and the eight values are consecutive `H[blk_loc*32 + part*8 + j]`. Push stays 60 B, LDS stays `H[128] + cm[1024] + ce[1024]`. Engine: `attn_merge` is dispatched outside any group after `group_end`, so `Rec::dispatch` already sets the one owed full barrier; the extra `rec.barrier(g)` only re-set an already-true pending flag and was removed. Static gates green: shader compile + spirv-val, release build 0 warnings, 31/31 lib tests.

**Why it works.** H is the workgroup's own scratch: after `o = H[d] * 0.08838834764831845` no lane reads it again, so overwriting it with `v = o * sigmoid(gate)` is safe. Four-lane groups are formed by adjacent lanes and never cross a 32- or 64-lane subgroup, so XOR 1/2 is valid in both wave pipelines. Using x_quant.comp's operand order (`mx = max(mx, abs(v[j]))`, `sum += v[j]` for j = 0..7, then XOR 1/2) preserves NaN/signed-zero and f32 sum order bit-for-bit; no cross-part identities are needed because each lane already owns one x_quant part. The shader still bounds `blk < p.o_blocks` for mismatched-grid selftest fixtures.

**When to apply.** `CHERRY_MERGE_XQ_O=1` (still strict opt-in, default 0) when o would otherwise re-quantize via `x_quant`, after the owner's byte-compare selftest, 32k spec-check and paired A/B demonstrate that the older slower arm is actually improved.

**When not to apply.** Prefill, QSA merge, other weight formats/acc, or any path where the xq region overlaps a q4_pf reader. The engine's single post-dispatch barrier is required for o's dot4 reader; do not reintroduce a second one.
