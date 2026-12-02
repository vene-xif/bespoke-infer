---
task: DFly2-KV draft QSA full-layer key walk, 8-row block, p0 210..572 shallow and 300..428 long, KVarN full slot 3 + f16 SWA rings 17/19
platform: gfx1030 (cherry, RX 6900 XT), RADV
stage: draft
state: unknown
action: Force nsel = 0 when kme == 0 in dfly2kv_attn.comp so the chunk walk is exactly [0, p0) and matches the host dfly2kv_nch_qsa grid; also fix sampled_pairs stride 32, guard the SWA sealed load, assert the nch bound, and let DFly2-KV use the adaptive host round
compiled: yes
correct: yes (0 greedy mismatches in every width/prompt; TOPK=8 vs 32 identical sampled stream)
tolerance: greedy token stream bit-identical to W=0; sampled T=0.8 seed 42 TOPK=8 vs 32 identical text and draft_n/accepted
latency_ms: code 444 W=1 IQ4 12.6 ms (79.5 tok/s); reason 210 W=3 IQ4 11.1 ms (90.1 tok/s); long 300 W=1 Q8 12.7 ms (78.6 tok/s); best adaptive cells listed in the engine LOG L-088
speedup_vs_baseline: adaptive W=7 vs fixed W=7 +30 % code Q8, +36 % code IQ4, +26 % reason Q8, +25 % reason IQ4, +41 % long Q8
verifier: glslc -O --target-env=vulkan1.3 -Iengine/shaders + spirv-val --target-env vulkan1.3 --scalar-block-layout; cargo test --release -p bespoke-cherry-inkling2 --lib (58/58); cargo build --release -p cherry-inkling2-vulkan; spec-check --widths 0,1,3,7 --steps 128 on /tmp/chat_{code,reason}.tokens and /mnt/off/bespoke/l011/long.tokens with kvarn_hi/v3t/--ram-kv and CHERRY_ADAPTIVE_W=0|1; serve T=0.8 seed 42 TOPK=8 vs 32
verdict: adopted
---

**Evidence.** At `p0 <= QW` the target takes `plan_batch::short_dense` (`qsa_chain = false`)
and never dispatches `qsa_sel`, so the draft's `sel[]` row still holds the previous pass's ids or
a zeroed buffer. `dfly2kv_attn.comp` counted `nsel` from it, making
`total = 4*nsel + (p0 - kme)`, while the host grid `dfly2kv_nch_qsa(..., exqw=true)` computed
`ncand = 0` and `nch = ceil(p0/256)`. Whenever `p0 mod 256 > 4*nsel`, the last `4*nsel`
(up to 128) recent full-layer keys fell outside `grid.x = nch+1`; the periodic loss hits the whole
first half of a shallow generation. Forcing `nsel = 0` when `kme == 0` is exact: every selected slot
is already rejected by `key >= kme`, and `total == p0` matches the host bound.

GPU gate (new build, `kvarn_hi`, v3t QSA, `--ram-kv`, production kernels), 0 mismatches in every
cell:

| cell | W=1 | W=3 | W=7 |
|---|---:|---:|---:|
| code 444, DFly2 Q8, adap 0 | 14.9 ms / 67.2 (60.0 %) | 13.6 / 73.5 (34.6 %) | 19.5 / 51.3 (16.5 %) |
| code 444, DFly2 IQ4, adap 0 | 12.7 / 79.0 (58.0 %) | 14.1 / 71.1 (32.5 %) | 20.9 / 47.8 (15.2 %) |
| code 444, DFly2 Q8, adap 1 | 12.4 / 80.4 (avgW 1.00) | 12.7 / 78.6 (1.45) | 15.0 / 66.7 (1.52) |
| code 444, DFly2 IQ4, adap 1 | 12.6 / 79.5 (1.00) | 13.1 / 76.5 (1.46) | 15.4 / 65.1 (1.51) |
| reason 210, DFly2 Q8, adap 0 | 11.5 / 86.9 (69.7 %) | 11.1 / 89.7 (47.8 %) | 15.7 / 63.6 (23.3 %) |
| reason 210, DFly2 Q8, adap 1 | 11.4 / 88.0 (1.00) | 11.0 / 90.9 (1.77) | 12.5 / 79.9 (1.88) |
| long 300, DFly2 Q8, adap 0 | 12.7 / 78.6 (51.2 %) | 15.0 / 66.8 (26.7 %) | 22.7 / 44.1 (11.5 %) |
| long 300, DFly2 Q8, adap 1 | 12.9 / 77.6 (1.00) | 13.7 / 73.2 (1.24) | 16.1 / 62.2 (1.24) |

DFlash-2 IQ4 controls were run in the same matrix (best: code 107.8 tok/s at adaptive W=7, reason
133.1 tok/s at W=7, long 95.4 tok/s at W=3). `long` W=3 and W=7 are both 1.803 tok/round because no
round accepted 4+ drafts (`hist[4]=0`); the chat prompts do accept 5 and 6, so there is no structural
slot cap. The same `long` W=1 cell was 47.1 % in L-087 and is 51.2 % here with only this fix active.

F1: `Draft::sampled_pairs` now uses stride 32 for `DraftKind::Dfly2Kv` (the sampler always writes
32-wide rows). Serve T=0.8, seed 42, 444-token prompt, DFly2 Q8, W=7: `CHERRY_DFLASH2_TOPK=8` and
`=32` produce the identical text and `draft_n=138 / accepted=25`.

**Why it worked or failed.** The host bound and the shader walk now use the same key count for the
same reason (no remote blocks below the exact window at `kme == 0`); the fix removes wasted/invalid
sel slots and recovers the most recent keys. It is a correctness fix for the draft, not a new
approximation: the committed target stream is unchanged (0 mismatches).

**When to apply.** Every DFly2-KV bundle with QSA and `p0` inside the exact window (roughly the first
1k tokens); it is most visible on chat/code prompts shorter than ~1k tokens.

**When not to apply.** None for this shader. The Phase-3 batched `spec_note_pass_batch` per-slot
`frow = last_rows-1` is a separate latent issue (only `CHERRY_SPEC_B4 >= 2`) and was not changed here.
