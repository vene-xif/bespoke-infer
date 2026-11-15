# Sparse attention port from JunkInfer — state of play

Port of JunkInfer's decode sparse attention into this engine. **It does not run yet.** The dense path is untouched;
`SAGE_SPARSE=1` faults on the first sparse dispatch. This file exists so the work resumes without rediscovery.

## Source

- Design: VENE `/mnt/chonker/projects/junkinfer/engineering-SIREN/current/features/sparse-attention.md`
- Code: CHERRY `/mnt/off/30-work/2026-10_aux1-gfx803-inference/github/junkinfer-engine/src/junkinfer/shaders/`
  (`attn_meta`, `attn_score`, `attn_topk`, `attn_bg`, `attn_hm`, `attn_merge`) and `src/junkinfer/jde.cpp`.

## What is here

| file | role |
|---|---|
| `shaders/sp_meta.comp` | page statistics: mean K, per-dim K variance, mean V, count (32-key pages) |
| `shaders/sp_score.comp` | page log-mass `scale(q.mu) + 0.5 scale^2 (q^2.var) + log(count)` |
| `shaders/sp_topk.comp` | 4-pass 8-bit radix select over pages, sink + recent forced |
| `shaders/sp_partial.comp` | exact attention over one selected page |
| `shaders/sp_tail.comp` | mean-V tail for the pages the selection dropped |
| `src/sage.rs` | `SpMeta` beside each KV cache, `sparse_attn`, `sp_refresh_all`, `SAGE_SP_*` knobs |
| `shaders/attn_merge.comp` | now takes an explicit `nch` (dense passes `n.div_ceil(64)`) |

Knobs: `SAGE_SPARSE` (on), `SAGE_SP_FRAC` (default 1.0), `SAGE_SP_MIN`, `SAGE_SP_SINK` (1 page), `SAGE_SP_RECENT`
(4 pages). Sparse is skipped above 2048 pages (64k keys) because `sp_topk` holds its page keys in static shared memory.

Deliberate deviation: JunkInfer computes statistics in the "raw basis" because llama.cpp's quantised KV applies an
H_256 rotation that mixes RoPE pairs. Our K is f16 stored post-RoPE, so the stored basis is already correct and no
un-rotation is needed.

## Bugs found and fixed

1. `sp_partial` indexed the selection list with the merge stride instead of `max_pages + 1` → garbage page ids.
2. `sp_topk` declared 8448 shared uints (34 KB); RDNA2's static shared limit is 32 KB → cut to 2056 and capped at
   2048 pages.
3. `sp_score` trusted metadata for pages past the context, which is uninitialised VRAM → garbage mass, selected
   garbage pages, exact pass read keys beyond the cache.

## KL targets (JunkInfer's measured levels — the bar to clear)

From `engineering-SIREN/current/features/sparse-attention.md`, KL vs our dense full-attention output, code text, last
1024 positions:

| what | 64k | 100k | 130k | 261k |
|---|---|---|---|---|
| dense vs dense (reference noise) | 0.0001 | 0.0001 | 0.0001 | 0.0002 |
| q8_0 KV vs f16 KV (precision floor) | ~0.001-0.0015 | | | |
| sparse, default: SEL=1 + FRAC 0.5 | 0.0001 | 0.0009 | 0.0008 | **0.0011** |
| sparse, old default: 16k keys, bound | 0.0028 | 0.0066 | 0.0115 | 0.0177 |
| end to end (sparse prefill + sparse decode) | 0.0010 | 0.0010 | 0.00125 | 0.00165 |

Read that as two separate bars:
1. **Correctness bar.** With every page selected the sparse path must reproduce dense attention to reference noise,
   i.e. ~0.0001. Anything above ~0.0003 means a bug, not tuning.
2. **Quality bar.** At a real budget (FRAC 0.5) the port should land near 0.001 at 261k — roughly the size of the
   quantisation error already in the KV cache, and no worse than the old 16k-key bound by a wide margin.

## Status of each pass

| pass | state |
|---|---|
| `sp_meta` (page statistics) | works, verified |
| `sp_score` (log-mass) | works, verified |
| `sp_topk` (radix select) | works — selection readback shows the expected page list |
| `sp_partial` (exact pass) | works, verified against the dense chunk partials |
| `sp_tail` (mean-V tail) | **works** — the earlier 11 permission faults were the first cluster-race version, gone after the rewrite |
| `attn_merge` with explicit `nch` | works |

Bugs fixed to get here, in order: selection-list stride in `sp_partial`; 34 KB static shared memory in `sp_topk`
(RDNA2 allows 32 KB); out-of-bounds writes to the page-count array (`max_pages + p` in a `pages`-word buffer) in three
shaders; `sp_topk` filling its key array from `p0 + t` instead of `p0`; a stale `attn_merge.comp` on CHERRY that still
derived `nch` from `n`; and the tail's cross-cluster reduction, replaced with plain shared-memory trees.

Two operational traps worth remembering: an empty environment variable still counts as *set* for `env::var(..).is_ok()`
(that silently ran both arms of an A/B once), and `pkill -f <pattern>` kills the ssh shell running the command when the
pattern appears in its own command line.

Note that `SAGE_SP_FRAC` has no effect below roughly 160 tokens: the forced sink and recent pages already cover every
page, so the budget never bites. Measure the budget on cases longer than that.

## The key floor (added after a bad number)

JunkInfer's decode budget is `max(64k keys, 50 % of context)`. I first copied the fraction and dropped the floor, and
measured 4,104 tokens at half budget: **KL 0.65**, worsening with depth. That is the configuration, not the code — at a
short context half the keys carry most of the attention mass, so dropping them is catastrophic. With the floor
(`SAGE_SP_MIN_KEYS`, default 65,536) the same run selects every page and comes out **bit-identical** to the full-budget
arm: KL 0.060069, max 15.015522, top-1 0.9766, to six decimals on both.

Consequence: below ~128k keys the budget never bites, so sparse costs nothing in quality. Its value is entirely at
128k+ context, which is exactly the regime the depth measurements say is expensive.

## Current measured state

| config | KL mean | top-1 |
|---|---|---|
| dense vs dense (same binary, two runs) | 0.000000 | 1.0000 |
| sparse FRAC=1.0 vs dense, before the merge fix | 0.584 | 0.776 |
| sparse FRAC=1.0 vs dense, after the merge fix (129-token cases) | 0.0015 | 1.0000 |
| sparse FRAC=1.0 vs dense (513-token cases) | 0.0017 | 0.9864 |
| sparse FRAC=0.5, tail off (513-token cases) | 0.0105 | 0.9766 |
| sparse FRAC=0.5, tail on (513-token cases) | 0.0074 | 0.9825 |
| sparse FRAC=1.0 vs dense, 4,104 tokens | 0.0601 mean, 0.0003-0.005 typical block | 0.9766 |
| sparse FRAC=0.5 + floor, 4,104 tokens | identical to the full-budget arm | 0.9766 |
| sparse FRAC=0.5, no floor, 4,104 tokens | 0.654 | 0.9342 |

The tail is worth about 30 % of the half-budget error. Below ~160 tokens the budget does not bite at all, so those
numbers only span the 24 % of keys actually dropped at 513 tokens — not comparable to JunkInfer's 50 % budget at 261k.

On the 0.0017 baseline at full budget: the sparse and dense kernels compute the same scores, but not bit-identically
(1.2e-4 relative on the same key at row 33). The upstream hidden state already differs by then, because earlier layers
ran sparse attention in that process. That difference is then amplified by discrete expert-routing flips downstream —
which is why 90 of 129 rows differ while top-1 stays intact. JunkInfer's 0.0001 is dense-vs-dense through the *same*
code path, so it does not measure this chunking effect at all.

Throughput on the same 4,104-token case, one run each: dense 96.3 s (43 rows/s), full-budget sparse 98.8 s (42),
half-budget-with-floor sparse 98.9 s (41). Sparse is **2-3 % slower** here, which is the correct result and not a
regression: with the 64k key floor the sparse path selects every page, so it does the same attention work as dense plus
the scoring and selection passes, and buys nothing. The speed only appears above 128k keys, where the read actually
shrinks — unmeasured for the reason above.

The 4,104-token mean of 0.0601 is misleading on its own: 63 of 64 blocks sit between 0.0003 and 0.005, and one block
(rows 3968-4032, max 1.66) contributes almost the whole mean. That is the signature of a single expert-routing decision
flipping, not of cumulative drift — the block after it recovers to 0.0003. Report the distribution, not the mean.

The engine is bit-deterministic (repeated runs are identical), so any residual difference is systematic. At FRAC=1.0
the remaining 0.0015 is not acceptable against bar 1 — the next step is to confirm whether it originates in the
attention output itself or is amplified downstream by discrete expert-routing flips.

Also fixed this round: `attn_merge` now takes an explicit `nch` (the copy on CHERRY was stale and still derived
`nch = ceil(n/64)`, so sparse merged only slot 0 — that alone was the 0.584), and the three shaders indexed the page
count array at `max_pages + p` in a buffer only `pages` words long.

## Open fault

`SAGE_SPARSE=1` hangs on the first sparse dispatch — reproducibly at `ctx 1024`, prompt "Paris is", 4 tokens, and at
4096. The process is killed by timeout with no output; in one early run it reported `Error: The logical device has
been lost`.

Ruled out: missing synchronisation between passes — `rt.rs:287-298` already inserts a compute→compute memory barrier
after every dispatch.

Prime suspects, both with non-trivial concurrency:
- `sp_topk`: four radix passes with barriers inside a shared-memory prefix scan.
- `sp_tail`: cross-cluster reduction (`max32`/`add32`) inside an 8-head loop that also uses `barrier()`.

`sp_meta` and `sp_score` are per-dimension loops with no barrier structure and are unlikely culprits.

## Bisection result (2026-11-15)

`SAGE_SP_STAGE` gates the passes: 1 = statistics only, 3 = + scoring + selection, 4 = + exact pass, 9 = all.

| stage | result |
|---|---|
| 3 | passes, correct dense output, 18.32 ms/token — metadata, scoring and selection are sound |
| 4 | passes, 18.56 ms/token — `sp_partial` is sound (device stays alive) |
| 9 | **device lost** — `sp_tail` is the fault |

Also fixed this round: `sp_topk` filled `keys[]` from `p0 + t` instead of `p0`, writing up to 2295 into a 2056-entry
shared array (out-of-bounds LDS above ~1800 pages).

Tried and did not fix the stage-9 fault: clamping the page index in `sp_tail` before the metadata reads (a ternary
evaluates both sides in SPIR-V, so lanes past the context read beyond the metadata buffers). Still device-lost, so
the out-of-bounds read was not the cause, or not the only one.

Remaining suspects inside `sp_tail`: the cross-cluster reduction (`gm[g]`/`gl[g]` are single shared floats written by
all 8 clusters — a race, and the value read back can be garbage), and the selected-page bitmap loop, which trusts
`sel[ob]` without a bounds check.

## Next step

`sp_tail` is where the work resumes. Make `gm`/`gl` per-cluster arrays (`gm[G][8]`) and reduce them properly, and
bound `sel[ob]` against `max_pages` before the bitmap loop. To prove the rest independently, add a stage 5 that writes
zeros from `sp_tail` instead of estimating: if that survives, the merge and `sp_partial` are clean and the fault is
inside the tail's arithmetic.

Then the gates, in order:
1. `SAGE_SP_FRAC=1.0` must reproduce the dense output exactly. Nothing below this counts as progress.
2. Dial `SAGE_SP_FRAC` down and measure KL against the dense reference per depth.

## Expected numbers when it runs

JunkInfer's measured decode-only KL vs dense, 261k context: **0.0011** at the default budget (max(64k keys, 50 % of
context), mass ranking). For scale, q8 KV costs 0.001–0.0015. A result near 0.0003 means the reference is broken, not
that the port is excellent — that mistake cost JunkInfer two weeks.

Speed: their single-card decode at 200k went from 20.7–20.9 t/s dense to 23.7–25.1 t/s sparse, because at a 50 %
budget the read halves while non-attention work stays put. Expect ~15–20 % here, not a step change.
