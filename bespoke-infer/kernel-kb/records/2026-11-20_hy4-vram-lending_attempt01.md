---
task: Hy4-Flash decode expert cache residency (24 GB card: 7.2 GB dense, 60.6 GB of routed experts)
platform: sm86
stage: refine
state: memory-bound
action: The prompt path's ~3.7 GB of buffers are carved from one arena (a dry-run bump allocation measures it). Between prompts that arena holds extra expert-cache slots per layer (slot address = own region below n_own, arena above); before a prompt the lent slots are emptied (owner / slot tables) and the arena cleared; afterwards the adaptive cache refills them from its misses.
compiled: yes
correct: yes
tolerance: KL vs Maya's prompt + token path 0.1206 vs 0.1200 without lending (4,094 positions; CPU/GPU split differs, numerics equal within noise)
latency_ms: 35.5 vs 39.2 and 36.1 vs 40.1 (interleaved pairs, per decode token, noisy CPU); 31.0 later
speedup_vs_baseline: 1.10
verifier: sim/hy4/bench.sh HY4_LEND=0|1 interleaved; vene-hy4-cuda kld --chunks 2 vs maya-c4096 (VENE)
verdict: adopted
---

## Evidence
Residents 4,059 → 5,330 of 20,992; hit (per pick) 0.741 → 0.789; misses per token 170 → 139; CPU-tier experts per token
96 → 80. Arena 3.7 GB → 1,271 slots (31 per MoE layer).

## Why it worked or failed
Decode cost is dominated by miss bytes over the shared host DRAM budget; VRAM that sits idle between prompts is the
cheapest source of hits. Refilling through the existing admission path needs no bulk copy after a prompt.

## When to apply
Any core with a large prompt-only scratch and a decode-time cache over a slower tier.

## When not to apply
When prompts and decode interleave per step (chunked prefill mixed with decode) — the arena would never be free.
