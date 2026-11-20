---
task: Hy4-Flash Engram lookups for a prompt chunk: 4 modules x 16 rows of 96 B per token from a 63.4 GB on-disk table (Kingston NV2, btrfs, O_DIRECT 4 KiB pages), 3,775 tokens = ~241k row reads
platform: sm86
stage: refine
state: sync-bound
action: Deduplicated the rows, read them on 128 threads (deep queue) instead of rayon's 12, and moved every module's reads to a background thread joined just before its layer.
compiled: yes
correct: yes
tolerance: identical bytes (same rows); KL unchanged (0.26136 before and after)
latency_ms: 80 (inputs + Engram on the critical path, from 3,280)
speedup_vs_baseline: 1.96 (prompt end to end, 575 -> 1,127 tok/s)
verifier: HY4_PF_TIME=1 vene-hy4-cuda bench --prompt-file p4k.txt --raw
verdict: adopted
---

## Evidence
HY4_PF_TIME: "inputs + Engram reads 3280 ms, layers 2463 ms" -> "252 ms, layers 3095 ms" (dedup + 128 threads) ->
"93 ms" (all modules in the background). fio on the same drive: 190k IOPS at QD 256.

## Why it worked or failed
A random-read workload is bound by requests in flight, not threads' CPU: 12 synchronous readers give ~73k IOPS on the
NV2; 128 give close to its ~190k. Deduplication removes repeated n-grams; the background thread hides the rest behind
the first layers (module 0 is needed only at layer 1).

## When to apply
Any per-token random lookups into an on-disk table during prefill (n-gram embeddings, PLE): profile host phases first —
a GPU-side profile does not show it.

## When not to apply
Decode (64 reads per token): thread spawn costs more than it saves; the small-batch path stays on rayon.
