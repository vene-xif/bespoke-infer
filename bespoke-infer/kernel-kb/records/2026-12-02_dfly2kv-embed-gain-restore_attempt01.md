---
task: DFly2-KV drafter embedding contract, D=2304, Q4_K token_embd + F32 token_embd_norm, block 8 (anchor + 7 slots), correction slot 1..7
platform: gfx1030 (cherry, RX 6900 XT), RADV
stage: refine
state: memory-bound
action: Restore the token_embd_norm gain in embed_normalized: prep leaves H0/host cur[0] untouched, corr MODE 0 scales the first norm by the gain, oracle embed_norm takes the gain
compiled: yes
correct: yes for the embedding contract; long/deep W=3/W=7 gates clean, but a pre-existing KVarN spec=2 near-tie still flips deep W=1 and p0=2048 W=1/W=3
tolerance: greedy token stream + deciding-row top-32 bit-exact; mask_embedding vs gained init mean cos 0.998 (rel-L2 0.063), vs unit-norm mean cos 0.567 (rel-L2 0.847)
latency_ms: long 300 W=1 13.2 ms/step (75.6 tok/s); deep 10000 W=1 14.7 ms/step (67.9 tok/s); deep W=7 25.6 ms/step
speedup_vs_baseline: unknown (confounded with L-086; acceptance A/B only)
verifier: glslc -O --target-env=vulkan1.3 -Iengine/shaders + spirv-val --target-env vulkan1.3 --scalar-block-layout (2/2); cargo test --release -p bespoke-cherry-inkling2 --lib (58/58); cargo build --release -p cherry-inkling2-vulkan; CHERRY_KV=kvarn_hi CHERRY_MMQ=1 CHERRY_ATTN_PF_F16=6 CHERRY_GU_BSOA=1 CHERRY_RESERVE_MIB=384 cherry-inkling2-vulkan --qsa inkling2-qsa-indexer-v3t.bin --ram-kv spec-check long.tokens/deep.tokens --widths 0,1,2,3,4,7/0,1,3,7 --draft dfly2kv-{Q8_0,IQ4_NL}.gguf; pre/post W=1 A/B vs the deployed 16:47 binary; NumPy mask_embedding-vs-init check
verdict: adopted
---

**Evidence.** `mask_embedding` is initialized from `teacher.embed_normalized(arange(65536)).mean(0)`
(`reference_model.py:814`). Recomputing that mean from the target GGUF (`token_embd.weight` Q4_K,
`token_embd_norm.weight` F32) gives cos 0.998045 / rel-L2 0.062832 against the shipped
`mask_embedding`; the same mean without the gain gives cos 0.566612 / rel-L2 0.847389. The trained
mask's top channels are `[845 10.8125, 1573 7.15625, 378 2.34375]`, the gain's top channels are
`[1573 11.3125, 845 10.625, 378 6.21875, 420 3.40625]`. So `embed_normalized(ids)` is
`rms_norm(embed_tokens(ids)) * token_embd_norm.weight` — the target's input-embedding path
(`engine.rs:6309`) — not the unit RMSNorm that L-083 adopted from `HANDOFF.md` §2.

The code now matches that contract: `dspark_handoff MODE 0` / `spec_draft_for` already write
`gain * rmsnorm(embed[anchor])` into `cur[0]`, and `dfly2kv_prep.comp` no longer overwrites it (push
52 B -> 32 B). `dfly2kv_corr.comp` MODE 0's first norm is `(eb[j] * inv_e) * gain[i]` (descriptor
`A_EMB_GAIN`), so its second `corr.embed_norm` norm sees the same vector as
`rms(embed_normalized(prev_tok), corr.embed_norm)`. `dfly2kv_ref.py::embed_norm` takes an optional
gain (`--target-gguf`).

GPU gate (production kernels, `kvarn_hi`, v3t QSA, `--ram-kv`, adaptive off):

| cell | W=1 | W=3 | W=7 | mismatches |
|---|---:|---:|---:|---:|
| long 300, DFly2-KV Q8_0 | 41/87 47.1 % | 55/219 25.1 % | 56/498 11.2 % | 0 all widths |
| long 300, DFly2-KV IQ4_NL | 46/82 56.1 % | 64/191 33.5 % | 66/427 15.5 % | 0 |
| long 300, DFlash-2 IQ4_NL | 52/76 68.4 % | 73/163 44.8 % | 80/333 24.0 % | 0 |
| deep 10000, DFly2-KV Q8_0 | 26/39 66.7 % | 32/99 32.3 % | 32/231 13.9 % | W=1 1 (near-tie) |
| deep 10000, DFly2-KV IQ4_NL | 25/40 62.5 % | 32/99 32.3 % | 32/231 13.9 % | W=1 1 (same) |
| deep 10000, DFlash-2 IQ4_NL | 28/37 75.7 % | 31/99 31.3 % | 42/175 24.0 % | W=3 35 (near-tie) |

The deep W=1 flip is at gen 18: W=0 top-2 150258 (27.20654) / 150729 (27.15207), verify top-2
150729 (27.21944) / 150258 (27.20596). It reproduces bit-identically on the pre-change deployed
binary, so it is not this change. The boundary sweep p0 ∈ {1,255,256,1024,1025} is 0 mismatches at
widths 0,1,3,7; p0=2048 flips the same near-tie at W=1/W=3 (0 at W=7), also identically on the old
binary and on DFlash-2 -> pre-existing KVarN spec=2 verify drift, not the new `nch`/`DSPLIT=4`
shaders.

Acceptance A/B (old deployed 16:47 binary, unit-norm, vs this build; DFly2-KV Q8_0 W=1): long
300/128 48.8 % -> 47.1 % (flat), deep 10000/64 58.5 % -> 66.7 % (+8.2 pp). In `tau = 1/(1-p)`:
long 1.95 -> 1.89, deep 2.41 -> 3.00. The pair also differs by L-086, so this is not an isolated
gain-only A/B.

**Why it worked or failed.** The gain is the model contract and the mask/init check is decisive, so
the change is adopted. It is not sufficient for the reference acceptance: long W=1 is flat and deep
W=1 is still 8-9 pp below DFlash-2. The remaining gap is a separate divergence (candidate:
target-KV extraction/caching or the drafter weight path), not the embedding.

**When to apply.** All DFly2-KV bundles: the anchor and `prev_tok` embeddings must use the target
`token_embd_norm` gain before the correction's second norm and MTP's `enorm`.

**When not to apply.** DFlash-2 / DSpark / 2DSD (H0/H3 already apply the gain). Do not treat the
acceptance number as promoted: 75-85 % / tau 3.65-4.49 remains open.
