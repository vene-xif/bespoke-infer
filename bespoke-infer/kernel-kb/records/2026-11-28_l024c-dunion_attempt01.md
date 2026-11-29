---
task: QSA D-UNION speculative decode (spec=2, 2..4 same-sequence verify rows, K=512 four-token blocks) on gfx1030; 32k pinned host-RAM KV pool, p0 recipe
platform: gfx1030
stage: draft
state: sync-bound (serial full-capacity union metadata dominates the measured round)
action: deduplicate per-row sel[] into ascending block entries with row masks, decode each union K/V key once for all active rows, retain the exact per-row recent window
compiled: yes
correct: yes for the kernel fixture; end-to-end gate remains blocked by pre-existing qsa_sel tie-order / spec-mt failures reproduced with CHERRY_QSA_UNION=0
tolerance: parity m/l rel <= 1e-6 and acc rel <= 1e-6 vs per-row attn_qsa; CPU m/l rel <= 1e-3 and acc rel <= 2e-3; byte-identical repeated partials
latency_ms: 32k W3 median per verify-round: baseline attn_qsa 7.738; union qsa_union 21.160 + attn_qsa_u 5.906 + window attn_qsa 1.047 = 28.112; total GPU 32.978 -> 52.976; wall 41.271 -> 63.226
speedup_vs_baseline: 0.275x union-chain kernel time; 0.622x total GPU; 0.653x wall (all slower)
verifier: glslc -O --target-env=vulkan1.3 + spirv-val; cargo build --release -p cherry-inkling2-vulkan -p bespoke-shell; selftest --filter kv; spec-check ref/long --prompt 300|2040 --steps 64 --widths 0,3 --draft intuit; spec-check g2/deep32768 --prompt 32000 --steps 64 --widths 0,3 --draft intuit with CHERRY_QSA_UNION=0|1; spec-mt g2/deep131072 --steps 64 --width 3 --draft intuit with both arms; AUX_PROF=1 32k A/B, two interleaved runs per arm
verdict: rejected (correct implementation retained behind default-off CHERRY_QSA_UNION=1; no deploy)
---

**Evidence.** All four changed shaders compile and validate. Reflected scalar push sizes are 48 B
(`qsa_union`), 148 B (`attn_qsa_u`), 144 B (`attn_qsa`) and 52 B (`attn_qsa_merge`). The supplied
blueprint's 152 B `attn_qsa_u` count was wrong: 12 u64 + 12 u32 + f32 = 148 B, with `nrow` at 140 and
`scale` at 144. `selftest --filter kv` finishes with 0 FAIL, including the new metadata/negative cases
and seven-format VRAM/host union parity matrix. Repeated union partial buffers are byte-identical.
No `amdgpu` page fault, timeout, ring reset or device-loss line appears since 20:45:52Z.

The 32k A/B used two interleaved runs per arm. Profiler ms/emitted-token values were converted with
each run's acceptance histogram (`64 / rounds`):

| cell | union=0 median | union=1 median |
|---|---:|---:|
| selected + window `attn_qsa` | 7.738 ms/round | 1.047 ms/round (window only) |
| `qsa_union` | - | 21.160 ms/round |
| `attn_qsa_u` | - | 5.906 ms/round |
| union chain | 7.738 | 28.112 ms/round |
| total GPU sum | 32.978 | 52.976 ms/round |
| total wall | 41.271 | 63.226 ms/round |

`qsa_union` serially scans all `nblk=65536` capacity blocks in thread 0 on every full-slot visit,
even at 32k. That 21.16 ms/round overwhelms the 5.91 ms/round shared gather. The union chain is
3.63x slower; total GPU/wall are 1.61x/1.53x slower.

End-to-end correctness is not stable independently of this change. At 32k, union=1 produced 27,
0 and 48 mismatches across three runs; union=0 produced 27, 50 and 0. The failure positions and
counts move with the recorded `qsa_sel` threshold-bin atomic emission order. `spec-mt` produced the
same 259 failures with both arms; its scripted prompts stay at 300..508, where `qsa_chain=false` and
D-UNION is never dispatched. Prompt 300 and 2040 `spec-check` runs both had 0 mismatches.

**Why it worked or failed.** The gather itself is exact: one K decode per union key, one V decode per
union key, per-row membership and bias, fixed `nch_cap`, a pre-indirect barrier, and an invalid-V
sentinel. The metadata construction is the bottleneck: a single thread walks the full context-sized
bitmap. The implementation also required four blueprint corrections caught by the oracle: the 148 B
push layout, `c*UC` entry indexing, `VT[grp]` staging for 16 keys at a time, and a block-format pool-V
branch that cannot enter the KVarN tail path.

**When to apply.** Only after the metadata pass is parallel or bounded by the current maximum row
position, and deterministic D-DET selection makes the end-to-end gates stable. The shared gather is
then a plausible way to remove duplicate host-pool reads across same-sequence verify rows.

**When not to apply.** Do not enable by default or deploy this version. The measured speed precondition
fails, and the existing selection-tie/spec-mt gates are red with the toggle off as well as on.
