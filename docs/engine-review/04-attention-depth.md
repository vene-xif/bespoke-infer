# Engine review 04 · Attention, QSA and decode at depth (2026-11-14)

Owner's observation: our decode slows down at deep contexts; Strata's does not. Secondary-session review of the
attention / QSA element with that question first. WORKPLAN item D.S.W13. Research notes:
`research-2026-11-14b.md`.

Shapes: 12 attention layers + the MTP layer (13 with KV); 24 query heads, 2 KV heads, head_dim 256; QSA indexer 4
heads × 128, one pooled key per 4-cell block, budget 2,048 cells (512 blocks) + the incomplete tail; KV streaming with
a 32,768-cell VRAM page pool per layer, q8 records in pinned RAM.

## Evidence (existing runs only)

**W5, same prompts on both engines** (`/mnt/barbara/bespoke/parity/{bespoke-1113kv,strata-1111}/w5-*.json`; 2,048
generated tokens per deep case; rounds = tokens − accepted drafts):

| | depth | t/s | ms per round | tokens per round | drafts per round | acceptance |
|---|---|---|---|---|---|---|
| ours | 8k | 72.6 | 32.0 | 2.33 | 1.73 | 0.77 |
| ours | 32k (2 cases) | 62.2 / 70.7 | 34.0 / 32.1 | 2.11 / 2.27 | 1.69 / 1.77 | 0.66 / 0.72 |
| ours | 64k (2 cases) | 65.8 / 76.9 | 32.0 / 38.2 | 2.10 / 2.94 | 1.58 / 2.34 | 0.70 / 0.83 |
| Strata | 8k | 85.9 | 22.3 | 1.92 | 1.26 | 0.73 |
| Strata | 32k (2 cases) | 87.0 / 87.2 | 21.9 / 21.8 | 1.90 / 1.91 | 1.21 / 1.22 | 0.75 / 0.75 |
| Strata | 64k (2 cases) | 79.8 / 86.5 | 19.5 / 25.5 | 1.56 / 2.21 | 0.72 / 1.54 | 0.77 / 0.78 |

Our ms per round barely moves with depth; our acceptance does (Strata's draft policy differs — greedy drafts,
cost-aware window — so compare trends, not levels).

**Same text at 8k and 32k, equal acceptance** (`prof/bespoke-1113dec/dec{8k,32k}.sqlite`, 512 tokens, 211 / 208
rounds): kernels 34.68 → 36.67 ms per round (+2.0): `moe_stage` +0.75 and EXL3 GEMV +0.71 (expert misses: the deeper
prefill borrowed more of the cache, which comes back empty), QSA + KV paging +0.35 (`qsa_score*` +0.13,
`qsa_select2*` +0.12, `kv_copy` +0.09, `kv_resolve` +0.02); the attention itself flat (QSA caps it at 2,048 cells).

**Strata's source** (`/mnt/chonker/projects/strata`):
- The MTP drafter attends **densely over its last 32,768 cells** (`--mtp-window`, default 32768,
  `src/program/generate.cpp:866`; `src/core/mtp.cpp:378` "dense attention: no indexer state is read"; selection by
  `window_ids`, attention by `qsa_decode_attn_batch`; its K/V a ring of window + 4·T + 64 cells under KV streaming).
  **Ours runs the MTP layer with QSA** (top 2,048 of the context, its own indexer) — the prime suspect for the
  acceptance drop.
- Main-model QSA (`src/kernels/cuda/qsa.cu`, ggml's `llama-memory-hybrid-idx` semantics): per-cell scores, the
  incomplete tail mapped to a spare pooled slot with a +1e9 bias, top `budget + 3 = 2,051` cells with ties by ascending
  index — so a partial 513th block can be selected. Ours: 512 whole blocks + the tail. A ≤ 3-cell difference.

## A1 · Drafter attention at depth (measure first, then the toggle)

1. **Teacher-forced acceptance by depth.** `gpu-mtp-eval` today decodes each case from position 0 (`src/main.rs:382`).
   Add `--from N --count M`: prefill the first N tokens through `prefill` (the serving path), then the existing loop
   (step, argmax, `mtp_step`, compare) for M positions; print acceptance vs the model's argmax per run. Cases: 3–4 long
   documents (W5 docs, a long code file, a book) at N = 4k, 8k, 16k, 32k, 64k, M = 512.
2. **Arms** (BESPOKE_MTP_ATTN, read at load; each arm its own captured MTP graphs):
   - `qsa` (today);
   - `window:W` (Strata): the MTP layer's attention over cells [n − min(n, W), n), dense. A tiny kernel writes the
     window positions from the step scalars (`prm[0]`) into the selection buffer and sets the MTP row's `n_sel` /
     chunk count in its own `prm_dev` (mtp_run already stages a separate prm row); `kv_resolve` takes that selection
     as it takes a QSA one; `attn_partial_gqa` / `attn_merge` unchanged (grid sized for `max(max_sel, W)`, `pm` / `pl` /
     `pacc` temporaries sized to match: 24 × 512 × 256 floats ≈ 12.6 MB). The MTP layer's page pool sized
     W + 4·8 + 64 cells (Strata's ring; today every streamed layer gets `kv_res / 4` pages, so a 32,768-cell window
     that is not page-aligned would overflow by one page): `KvStream::reserve` already takes a per-layer slot count.
     The MTP indexer can be skipped in this mode (keep appending raw keys only if switching modes mid-run matters —
     it does not: the mode is fixed at load).
   - `share`: the drafter reuses the selection of the main model's last attention layer at the same position (vLLM /
     SGLang reportedly share the indexer top-k with the MTP step; unverified). Needs the main layer's selection buffer
     kept per row and the position offset of chained drafts handled (draft j at p + j has no main selection: reuse
     p's plus the new tail cells). Build only if `window` loses or costs too much.
3. **Cost.** `window:32768` reads ~64 MB of fp16 pool per draft (~85 µs) vs QSA's ~2,048 cells; at ~1.7 drafts per
   round ≈ +0.15 ms per round. Worth it if acceptance at 32k returns from ~0.69 to ~0.75 (≈ +4–8 % tokens per round).
4. **Exactness:** the drafter only proposes; verification decides, so outputs are unchanged by construction —
   gate with kd.sh fingerprints anyway, then W5 32k / 64k tokens per round and t/s.

Pitfall (research §5): a drafter trained with its sparse indexer may not like dense attention in theory; Strata's
flat acceptance says otherwise in practice — the measurement in step 1 decides.

## A2 · Correctness at depth (we have never checked quality past 4k)

Our KL references stop at 4,097 tokens. A bug that grows with depth (RoPE angles at large positions, q8 KV, block-key
pooling, prefill pass / GDN super-block boundaries, KV paging) would show up as lower acceptance first.

1. **NLL by position.** A `gpu-nll` command (or `gpu-forward` extended): for a long document, (a) prefill path:
   logits at sampled positions via `prefill_at` (positions every 64 tokens), (b) decode path: prefill to p, then
   teacher-forced `step()` over 256 positions, at p = 4k, 8k, 16k, 32k, 64k (and 128k / 256k when the documents
   allow). Record −log p(true next token); report mean NLL per 4k bucket for both paths.
   - Red flags: NLL rising with depth on natural text (it should fall or stay flat); prefill vs decode NLL differing
     at the same positions beyond noise; steps at pass boundaries (16,384) or GDN super-block boundaries (2,048).
   - Documents: 2 books (PG-19-style), 1 concatenated code repository, the W5 documents.
2. **Cross-engine.** The same tokens through Strata if its server returns prompt logprobs (check its API); otherwise
   a needle-in-a-haystack set (10 needles at 8k / 32k / 64k / 128k) through both servers.
3. **Targeted checks** from the research (§6): GDN cumulative-decay handling in the chunked prefill scan (`gdnc_*`,
   a llama.cpp bug of this kind broke Qwen3-Coder-Next near 80k) — read the kernel's decay accumulation and test a
   chunk of strongly decaying heads at large t; RoPE angles are already double precision (`rope_sc`).
4. Gate for later QSA / KV work (A3–A7): NLL per bucket unchanged.

## A3 · QSA scoring in the verify: one pass over the block keys (expected −0 … −0.1 ms at 32k, more deep)

`qsa_score_r` (grid (nb_max / 8, T)) scores each verify row separately, so every row reads every block key: per layer
`T × nb × 512 B` (f32 keys) — at 256k (65,536 blocks) 32 MB per row per layer, ~1.7 GB per round at T = 4.

- New `qsa_score_rows`: a warp per block key (as `qsa_score_body`), the key held in registers (4 floats per lane),
  loop over the T rows' queries (T × 4 × 128 floats in shared memory) and write T scores. Per score the same
  arithmetic in the same order (4-element dot per lane, xor-shuffle reduce, relu, sum over heads in order,
  × rsqrt(ihd)) → bit-identical to `qsa_score_r`.
- **Grid independent of `kv_cap`.** Today the score grids are sized `nb_max = kv_cap / 4` and blocks past `prm[3]`
  exit; `kv_cap` only grows, so after one deep request every later request launches the deep grid (at kv_cap
  262,144: 8,192 blocks per layer per row). Use a fixed grid (e.g. 4 blocks per SM) with a grid-stride loop over
  `prm[3]` blocks (same per-score arithmetic). Same for `qsa_score` (single row).
- Gate: fingerprints identical; per-kernel time at 32k / 128k / 256k.

## A4 · QSA top-k select at 128k–256k (measure first)

`qsa_select_core` runs in one 1,024-thread block per row: four 8-bit histogram passes over all `nb` scores with
shared atomics, then the take pass. Linear in nb: +0.12 ms per round at 32k (profile), so ~1 ms per round at 256k
expected. If the profiling session confirms:
- AIR / RadiK structure: pass 1 (top 8 bits) as a multi-block histogram (per-block shared histograms, then global
  atomics; grid-stride), a filter that compacts the candidates whose top byte equals the threshold's into a small
  buffer, then the single-block passes on the candidates only.
- The selection is an exact top-k with the same tie rule (ascending block index), so any correct algorithm returns
  the same set: bit-identical by construction. Keep the deterministic tie rule (research §7: tie non-determinism
  broke other engines' sparse attention).

## A5 · Expert cache after a deep prompt (expected −0.5 … −1.5 ms per round for the first rounds after a long prompt)

The 32k profile pays +1.46 ms per round in expert misses vs 8k: the prefill borrows cache chunks (down to 50 % of the
base slots) and the lowest-score slots for its pool; they come back empty. L-093's refill (best evicted experts by
score, H2D on the main stream after prefill) measured neutral on the depth sweep.

1. **Measure** the miss curve: misses per round over the first 512 decode rounds after an 8k / 32k / 64k prompt
   (BESPOKE_STAGE_STATS every round instead of a 64-round mean, or a route trace + `placement_sim.py`).
2. **Simulator first** (`tools/placement_sim.py` models prefill borrowing): compare refill policies — (a) L-093
   (history score), (b) prompt-tail routing (the experts the last ~2k prompt tokens used, per layer; research §8: a
   request's prefill routing predicts its decode routing), (c) protect a decode-hot reserve (borrow at most down to
   e.g. 75 %: `BESPOKE_PF_BORROW_FLOOR_PCT`, prefill cost vs decode gain).
3. **Engine** for the winner: refill asynchronously on the copy stream (the first decode step does not wait), ordered
   by priority, and stop issuing refill copies once decode has staged misses in a layer (PCIe contention, research
   §8). Cache policy only: outputs unchanged.

## A6 · Selection width parity (low priority)

Ours 512 blocks + tail vs Strata / ggml 2,051 cells (tail via +1e9, a partial best-next block). Read the HF reference
modeling code for which semantics the model was trained with; if it is the 2,051-cell one, switch (KL ≤ 4k and NLL at
depth as the gate). ≤ 3 cells: expected KL-neutral.

## A7 · f16 block keys (optional, after A2)

The indexer's pooled block keys are f32 (512 B per block per layer; at 256k ~430 MB of VRAM over 13 layers). DSA runs
its indexer in FP8 without measurable loss (research §7). f16 halves the scoring traffic and frees ~215 MB (~100 expert
slots). Changes the scores' rounding → selection can change → KL at ≤ 4k and NLL at depth (A2) as the gate.

## Also noticed

`strata_engine()` (`cores/vene-flashnext-cuda/src/main.rs`) reports `kv = fp16` in its INFO line whatever
BESPOKE_KV_Q8 says (cosmetic).

## Order

A2.1 and A1.1 first (they say whether the depth drop is the drafter, a quality bug, or the cache), then A1.2 window
arm, A5, A3, A4 (after its measurement), A6, A7.
