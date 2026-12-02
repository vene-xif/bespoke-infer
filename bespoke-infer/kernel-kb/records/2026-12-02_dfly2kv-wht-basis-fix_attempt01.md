---
task: DFly2-KV stage-B context attention (24 query heads x 128 dims, 8-row block, target full slot 3 KVarN6 + f16 SWA rings) under the default WHT KV recipe on gfx1030
platform: gfx1030 (cherry, RX 6900 XT)
stage: refine
state: unknown
action: Pass the per-visit slot's qkvr rotation mask to dfly2kv_attn as a specialization constant; transform the staged Q into the stored-K basis and apply the normalized FWHT to the context V partials. Use the SWA ring's own mask (0) for MODE 0, never the full slot's mask.
compiled: yes
correct: partial - CPU mirror reaches oracle rel-L2 8e-8; on-card W=1 depth 10000 0/64 mismatches and 80.6% acceptance; W=1 prompt 3000 still shows the pre-existing KVarN spec=2 drift (11 mismatches, also present with the stock DFlash-2 drafter)
tolerance: CPU rel-L2 4e-3 vs dfly2kv_ref.py; greedy token stream exact in spec-check
latency_ms: 25.9 ms/step W=1 (38.6 tok/s) at prompt 3000; 18.6 ms/step W=1 (53.7 tok/s) at depth 10000; W=0 14.1/14.4 ms/step
speedup_vs_baseline: 80.6% vs owner-reported 36-39% at depth 10000; prompt 3000 unchanged at 52.4% W=1
verifier: glslc -O --target-env=vulkan1.3 -Iengine/shaders (build.rs); cargo test --release -p bespoke-cherry-inkling2 --lib (58/58); cargo build --release -p cherry-inkling2-vulkan; NumPy shader-mirror vs engine/tools/dfly2kv_ref.py at p0=3000; CHERRY_RAM_KV=1 cherry-inkling2-vulkan --model Inkling-2-Mini-UD-IQ3_XXS --device 03:00.0 --qsa inkling2-qsa-indexer-v3t.bin --ram-kv spec-check <tokens> --prompt 3000|10000 --steps 64 --widths 0,1,3,7 --draft dfly2kv-Inkling-2-Mini-IQ4_NL.gguf; control runs with CHERRY_KV_ROT=0 and with the stock dflash2-Q8_0 drafter
verdict: adopted (WHT basis fix); prompt-3000 acceptance and spec=2 drift remain open
---

**Evidence.** `kvarn_hi` is `full=kvarn6:...;swa=f16:f16`; `KvCfg::rot_mask(16,16) = 7`, so qkvr writes H-transformed K and V into full slot 3, including its f16 tail ring, while the f16 SWA rings stay unrotated. `dfly2kv_attn.comp` read those cells as if they were in the training basis. A NumPy mirror of the shader's exact reads/dots/softmax/merge against `dfly2kv_ref.py` at p0=3000 gave rel-L2 2.65e-3 at draft layer 1, 5.59e-3 at correction slot 1 and 5.32e-3 on logits (max |dlogit| 0.048); adding H to the context Q and H to the accumulated context V restored 8e-8 / 3e-7 / 5e-7. On card, the pre-fix binary at the same prompt gave W=1 48.8% with 11 greedy mismatches; `CHERRY_KV_ROT=0` (WHT off) gave W=1 68.4% with 0 mismatches, isolating the basis mismatch as the cause of the deep-context drop. After the fix at depth 10000: W=1 drafted 36, accepted 29 = 80.6%, 0 mismatches (max |dlogit| 1.60); W=3 55.6%, 0 mismatches. At prompt 3000 W=1 is still 52.4% with 11 mismatches, but the identical first mismatch at gen 53 and the same 2.44 max |dlogit| occur with the stock DFlash-2 drafter, so that drift belongs to the pre-existing KVarN spec=2 verify path, not to the drafter basis.

**Why it worked.** H is symmetric and orthonormal: stored K is H*k, and q*k == (H*q) . (H*k); the context chunks therefore stage Q in the same basis before all K dots. Stored V is H*v, so the chunk's exp-weighted V sum must be transformed back with the same normalized 128-point FWHT before the merge folds it with the unrotated intra-block partial. Applying that transform to the intra chunk or to SWA chunks is wrong: intra V is the drafter's own unrotated KV and the f16 rings have rot=0. An intermediate build that pushed the full-slot mask into both MODEs dropped W=1 to 1.6%, which pinned the per-mode mask split.

**When to apply.** Any DFly2-KV drafter reading a rotated (KVarN/low-bit) target full slot; the mask must come from the exact slot's format pair and be split per attention mode. `ROT` is boot-stable, so it rides a spec constant, never a per-tick push.

**When not to apply.** Unrotated full slots (q8_0/bf16), f16 SWA rings and the intra-block partial keep the original path (`ROT & 1/4 == 0`, or the intra chunk). Do not use `CHERRY_KV_ROT=0` as a production fix: it changes the target's KV quantization recipe and its serving KL, it only served as a causal A/B control here.
