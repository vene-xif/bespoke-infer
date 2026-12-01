---
task: ROI #17b — emit o's Q8_1 activation blocks in attn_merge's epilogue on gfx1030
platform: gfx1030
stage: refine
state: launch-bound
action: Extended attn_merge's push to 60 bytes with xq_o/o_blocks and added a per-WG 4-block Q8_1 epilogue; host wires a dedicated region at b.xq + Q4_PF_MAX (69120 B) behind strict CHERRY_MERGE_XQ_O and passes it to mmv_l_prexq with one re-emitted RAW barrier.
compiled: yes
correct: unknown
tolerance: byte-exact Q8_1 blocks (40 B each, including dx/sum f32 bits) vs x_quant.comp + bitwise f32 att output
latency_ms: unknown
speedup_vs_baseline: unknown
verifier: glslc -O --target-env=vulkan1.3 -Iengine/shaders attn_merge.comp; spirv-val --target-env vulkan1.3 --scalar-block-layout attn_merge.spv; cargo build --release -p cherry-inkling2-vulkan; cargo test -p bespoke-cherry-inkling2; selftest --filter attn_merge (supervisor GPU gate)
verdict: inconclusive
---

**Evidence.** Target: 48 x_quant dispatches + 96 barriers per step become 0 dispatches + 48 RAW barriers (net -48/-48) when o's weight is Q8_0/Q5_K/Q6_K dot4-eligible. Static gates clean. GPU byte-compare fixture covers n in {1,4}, chunks <= 16 plus 1200, rot {0,4}, both wave pipelines, and a second submission of the same recorded CB after poisoning the xq region; legacy xq_o == 0 is compared against the reference shader with its 48-byte push. No GPU run in this pass.

**Why it should work / risks.** A WG owns 128 channels = four 32-channel Q8_1 blocks: `blk = gl_WorkGroupID.y * 4u + (d >> 5u)`, `part = (d >> 3u) & 3u` (8 lanes per part). Each lane gathers the part's eight values with subgroupShuffleXor masks 1/2/4; x_quant's sequential 8-value max/sum is computed in every lane, but only the part's lead lane (`(d & 7u) == 0u`) carries it into a full 32-lane XOR-1/2/4/8/16 butterfly (other lanes hold -3e38 / -0.0 identities). The flat butterfly then adds the four parts in x_quant's `(p0+p1)+(p2+p3)` order, including signed-zero behaviour. Packed words are stored only by `(d & 7u) == 0u`, dx/sum only by `(d & 31u) == 0u` — zero write races; all five masks stay inside a 32- or 64-lane subgroup. The 69120-byte offset is past the widest q4_pf/x_quant_pf region and the host asserts the region fits b.xq.

**When to apply.** Decode/verify (1 <= n <= 8), non-QSA, non-emu/non-profile, dot4-eligible attn_output.weight, toggle = 1, after paired GPU A/B wins in every rep and AUX_PROF confirms other labels unchanged.

**When not to apply.** Prefill, dense pf_fam batches, QSA merge arm, other weight formats/acc, or any case where the xq region overlaps an earlier q4_pf reader. Do not remove the re-emitted RAW barrier or the b.att f32 stores in this attempt.
