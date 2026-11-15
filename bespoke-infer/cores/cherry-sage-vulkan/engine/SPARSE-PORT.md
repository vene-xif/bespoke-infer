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
