---
task: Inkling 2 prefill, chunked GEMM (gemm2 + split_k reduction) on RDNA2, 3,462-token prompt at chunk 512 / 1024:
does the split_k work bound (CHERRY_SPLITK_TILES=32 default, CHERRY_SPLITK_ROWS=2048 default) or the MoE tile
shapes (gate_up / down (tokens-per-item, threads-along-M, K-step)) leave prefill headroom?
platform: gfx1030
stage: tune
state: tile-shape explored, at local optimum
action: paired sweep (3 blocks x 2 chunk sizes): CHERRY_SPLITK_TILES 64/80, CHERRY_SPLITK_ROWS 4096, AUX_GU
(32,16,16 / 64,32,16), AUX_DN (64,64,16 / 64,64,32 / 64,16,16)
compiled: yes
correct: no - the apparent 33 % winner (AUX_DN=64,64,16) produces NaN hidden rows >= 16 of each prefill chunk:
threads-along-M tiles the down item at tx x 8 rows and the LDS staging budget is the fixed 256 rows per item
(tx = 32 fills it exactly); tx = 64 writes past the slice into neighboring state
tolerance: caught by G2 cmp_logits (KL 10.4, 3446/3462 rows non-finite) after adopting on timing alone
latency_ms: split_k bound inert at these sizes - TILES 32/64/80 and ROWS 2048/4096 all 4.77-4.80 s at chunk 512
(n=3 byte-identical medians); valid-space tiles: AUX_DN=64,16,16 4.70-4.75 s (no gain), AUX_GU=32,16,16 4.62 s
(+3 % prefill, marginal), AUX_GU=64,32,16 5.42 s (-13 % rejected); invalid AUX_DN tx=64: 3.60 s (4.79 correct)
speedup_vs_baseline: 1.00 in the valid tile space
verifier: forward --last-only paired sweep; G2 cmp_logits
verdict: rejected
---

## Evidence
The split_k loop stops on `rows.div_ceil(128) * ks < tiles` long before the tile cap binds at <= 1k-token chunks, so
raising the caps cannot help; the mechanism only pays in the ragged expert path it was tuned for (L-002). Within the
valid tile space (tx * 8 <= 256 LDS rows per item for down, L1 residency for gate_up) the shipped defaults
(GU 64,16,16 / DN 64,32,16) are already at the local optimum. The one large timing win was an out-of-bounds writer:
tx = 64 stages 512 rows into a 256-row LDS budget - the sweep measured garbage production speed, not mat-vec speed
(see deadends).

## Why it worked or failed
Timing-only sweeps of experimental tile knobs are unsound: the kernel indexes LDS without bounds checks, so an
over-budget config runs fast while corrupting rows. Correctness must ride the same command (logits compare on the
actual tokens file), not a later gate.

## When to apply
Nothing; recorded so the tx=64 idea is not retried from the timing line alone.

## When not to apply
Do not adopt a tile-shape win without a logits check in the same sweep; AUX_GU / AUX_DN experiments must satisfy
tx x 8 <= the stage's LDS row budget (256 for down).
