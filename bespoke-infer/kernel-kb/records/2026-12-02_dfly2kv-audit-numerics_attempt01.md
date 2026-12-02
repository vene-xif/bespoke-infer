---
task: DFly2-KV draft shader audit (8 comp shaders, dspark.rs, todfly2kv_gguf.py, dfly2kv_ref.py vs pinned reference_model.py/reference_kernels.py)
platform: gfx1030 (cherry, RX 6900 XT)
stage: refine
state: unknown
action: Fix CPU oracle F32 tensor layout, unit-RMSNorm anchor embedding, SWA visibility of the uncommitted anchor key, and coherent load of the chained draft id; no converter change
compiled: yes
correct: yes for 0/128-style greedy stream gate at prompt 3000; owner's deep-prompt acceptance gate unresolved
tolerance: greedy token stream exact; max |dlogit| printed by spec-check; F32 GGUF vs safetensors max abs error 0.0
latency_ms: 30.0 ms/step at W=7, 21.3 ms/step at W=1, 15.6 ms/step baseline (single 64-step run, not an ABBA gate)
speedup_vs_baseline: W=7 0.52x, W=1 0.73x (single run, not a promotion measurement)
verifier: glslc -O --target-env=vulkan1.3 + spirv-val --target-env vulkan1.3 --scalar-block-layout (8/8); cargo test --release -p bespoke-cherry-inkling2 --lib (58/58); cargo build --release -p cherry-inkling2-vulkan; CHERRY_RAM_KV=1 cherry-inkling2-vulkan --qsa inkling2-qsa-indexer-v3t.bin spec-check long.tokens --prompt 3000 --steps 64 --widths 0,1,3,7 --draft dfly2kv-Inkling-2-Mini-IQ4_NL.gguf; NumPy GGUF-vs-safetensors tensor comparison
verdict: inconclusive
---

**Evidence.** The oracle's F32 reader used `reshape(reversed(dims)).T`, so `blk.0.attn_q_scale.weight` differed from safetensors by 2.5 (all 2-D F32 tables scrambled); after the fix the worst F32/F16 GGUF-vs-safetensors difference over all 71 tensors is 0.0. The converter writes source C-order flat bytes and the shaders index them in source order, so the GPU side was already right. The anchor embedding now matches `dfly2-src/HANDOFF.md` §2 and `dfly2kv_ref.py::embed_norm` (unit RMSNorm, no `token_embd_norm` gain). Stage-B SWA visibility is now `key < p0`, excluding the anchor key that was readable for rows 1..7. `dids_dev` chain reads use `GU32`.

On card the final build gives W=1 accept len `[20,22]` (52.4 %), W=3 `[18,16,2,2]`, W=7 `[20,14,2,0,2,0,0,0]`, 0 greedy mismatches. Slot 4 accepted 2 tokens at this depth, so the owner's all-zero slots 4..7 is a quality/stochastic outcome, not a hard width cap: `NOUT=64`, logits/candidate/dids buffers are all sized for 7 slots, and H1/H2 handle W=7. A shorter W=7 probe reproduced the owner's pattern exactly (`W=3 [35,11,1,1]`, `W=7 [35,11,1,1,0,0,0,0]`) because 4 consecutive correct drafts are rare.

**Why it worked or failed.** The embedding, visibility and coherency fixes remove concrete divergences from the pinned reference, but acceptance did not move at prompt 3000 (52.4 % before and after), so the 36.6 %/75 % gap is not explained by those three items. No speed or quality claim is made beyond the measured single run.

**When to apply.** With DFly2-KV bundles whose oracle uses unit-RMSNorm embeddings and source C-order F32 tables; on gfx1030 with the v3t repacked QSA indexer.

**When not to apply.** To DFlash-2 / DSpark / 2DSD: H0's gain-scaled embedding is untouched there; the change is confined to DFly2-KV prep/correction. Do not treat these fixes as a promotion: the owner's deep-prompt acceptance A/B and the 75-85 % target remain open.
