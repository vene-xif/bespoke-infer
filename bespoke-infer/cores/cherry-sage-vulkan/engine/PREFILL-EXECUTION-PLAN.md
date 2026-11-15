# Execution plan: Sage prefill on CHERRY

Derived from `PREFILL-PLAN.md` and `PREFILL-RESEARCH-2.md`, using only levers with a measured number behind them.
Start point: **6.17 s = 1,164 tok/s**, 52/52 tests, `verify-check` 24/24.

---

## Ranking, with the reason

| # | Change | Expected saving | Evidence |
|---|---|---|---|
| 0 | KL acceptance gate | prerequisite | L-016: argmax flips on summation order alone |
| 1 | 8x8 register blocking in the GEMM | **1.26 s** | 1.98x measured with realistic traffic |
| 2 | Lazy KV allocation | **1.05 s** | GTT 12.4 GB/s; 14.4 GB of expert traffic per prompt |
| 3 | Attention K/V retile, 4 query rows | **0.52 s** | 1.93x measured, saturates at 4 rows |
| 4 | MoE rotate deduplication | **0.35 s** | 9x duplicate rows, 764 ms of passes |
| 5 | f16 global activations | **0.25 s** | 19 % of GEMM time is the input load |
| 6 | Re-tune ubatch and residency in the new VRAM budget | 0.10-0.20 s | the 4096 cliff is VRAM-pressure |

Cumulative projection: **6.17 → 2.64 s, about 2,700 tok/s.**

**That does not reach 4,000.** 1.80 s needs another 0.84 s, which the verified levers do not contain. Getting there
requires the GEMM to go beyond 2x (double-buffered staging, weight-stationary looping over row tiles) and attention
beyond 1.93x. Section "The 4,000 gap" covers what that means. This plan is honest about the frontier rather than
totalling to a number it cannot support.

### One ordering decision worth stating

**Lazy KV demotes layer-major scheduling to near-worthless, so it is dropped.** The two attack the same cost:

| State | Expert traffic | Host share | PCIe time | VRAM time |
|---|---|---|---|---|
| today | 38.8 GB | 37 % | 1.16 s | 47 ms |
| lazy KV only | 38.8 GB | ~2 % | 0.06 s | 75 ms |
| layer-major only | 11.0 GB | 37 % | 0.33 s | 21 ms |
| both | 11.0 GB | ~2 % | 0.02 s | 21 ms |

Lazy KV alone captures 1.05 s of the 1.17 s available. Layer-major then adds **0.05-0.12 s** for a scheduling rewrite
that touches every layer loop, the MoE gather, and the activation memory budget. It fails on effort per unit gain.
Revisit only if lazy KV underdelivers.

---

## Phase 0 — KL acceptance gate (prerequisite, ~2 hours)

Nothing numerical ships until this exists. `verify-check` compares argmax over 24 rows and was already shown to flip
between two builds with identical f16 chain lengths (24/24 vs 22/24, differing only in summation order). Every change
below alters summation order, so the current gate cannot judge any of them.

- Extend `tools/sage-kl.py` to run a reference forward in f64 (or f32 with tight accumulation) against the engine's
  prefill logits on 3 prompts, and report KL.
- Acceptance: **KL <= 0.0001** on all three, matching the bar already used for the sparse work
  (`engine/SPARSE-PORT.md`).
- Wire it as `tools/sage-gate.sh` so every later phase runs `cargo test --workspace`, `verify-check`, **and** the KL
  gate in one command.

Gate to proceed: the gate agrees with itself across two builds known to be equivalent.

---

## Phase 1 — 8x8 register blocking in the GEMM (1.26 s, biggest win)

**Target:** `crates/vulkan/shaders/p_gemm.comp`, tile geometry only. No change to the trellis format, no change to the
call sites.

**Mechanism, measured.** Today each thread computes 8 rows x 2 columns and issues 20 shared loads per 32 FMAs
(0.625). LDS serves roughly one wave-load per CU cycle against four SIMD issue slots, so the loop cannot feed itself.
8x8 blocking gives 16 loads per 64 FMAs (0.25) and measured **1.98x** with realistic traffic in the loop (`micro real`).

**Concrete geometry**

| Item | Today | New |
|---|---|---|
| Workgroup tile | 64 x 64 | **128 x 128** |
| Threads | 256 | 256 (16 x 16), each 8 rows x 8 cols |
| Accumulators | 16 packed f16 + 16 f32 | 32 packed f16 + 32 f32 |
| k-step | 64 | 32 (8 k-pairs) |
| LDS | `Ws[32][64]` + `Xs[64][32]` = 24 KB | `Ws[8][128]` + `Xs[128][8]` = 8 KB, plus a second buffer for double buffering = 16 KB |

- Pad the LDS inner dimension to a non-power-of-two (**33**) — measured penalties reach 14.8x on 32-way strides.
- Keep the packed-f16 accumulate plus f32 flush that is already there; the flush cadence stays at the setting that
  passed the gate, and the KL gate (Phase 0) now arbitrates it instead of argmax.
- Watch VGPRs with `RADV_DEBUG=shaderstats`. Target **<= 64 VGPRs (16 waves)**. If 8x8 pushes past 128 VGPRs, fall back
  to 8x4 and re-measure — the earlier 128-row failure was a register event, and it failed *because it added rows and
  kept 2 columns*, which is not this change.

**Risk:** the microbenchmark has no trellis decode and no global weight traffic. The 1.98x already includes both,
modelled. If the delivered gain is under 1.6x, stop and profile before continuing — everything downstream assumes the
GEMM is no longer LDS-bound.

Gate: KL pass, 52/52 tests, `verify-check` 24/24, prefill median over 5 runs <= **4.95 s**.

---

## Phase 2 — Lazy KV allocation (1.05 s)

**Target:** `crates/vulkan/src/sage.rs` lines 419-421 and 536-538. Allocation policy only.

Today every attention layer allocates K, V and V-scales for `max_ctx = 262,144` regardless of prompt:

    268 MB + 134 MB + 17 MB per layer x 10 layers = 4.19 GB
    plus 126 MB of sparse metadata
    = 4.32 GB, of which a 7,183-token prefill needs 115 MB

- Size the KV buffers at `next_pow2(prompt_len + 2,048)` with a 4x growth margin, and grow by allocate-copy-free when a
  decode crosses the boundary. Growth is rare and moves <= 115 MB, so it is cheap.
- Growth must not fragment the arena: allocate the new block, copy, then free the old one, and keep the same
  allocation order so the arena can reuse the freed span.
- The sparse metadata scales the same way (pages = ctx/32).

**Then re-sweep residency**: with ~4.3 GB freed, `--expert-gib` should go well past 11. Re-measure the sweep; the target
is host-resident experts near zero.

**Correctness risk:** none in the maths, but the 262k-context path must still work. Test a decode run past the initial
capacity to exercise growth, and confirm the sparse path still runs at FRAC 0.5.

Gate: prefill median <= **3.90 s**; a 262k-context generation run completes without reallocation faults; decode
throughput unchanged at 676 tokens of depth.

---

## Phase 3 — Attention retile, 4 query rows (0.52 s)

**Target:** `crates/vulkan/shaders/p_attn.comp` and its dispatch in `sage.rs:1741`.

**Mechanism, measured.** Attention is memory-bound on K/V re-reads: ~396 GB per prefill because each row walks its own
keys. Staging 64 keys of K in shared and scoring **4 query rows** against them measured **1.93x**, with no further gain
at 8 rows (`micro kv`).

- Keep **one 32-lane reduction per score**. The vec4-batched reduction idea was falsified: 0.29x, and the score path
  already runs at the f32 arithmetic peak.
- Stage 64 keys x 256 dims of K as f16 = 32 KB of shared, inside the 64 KiB cap. Double-buffering the key tiles would
  exceed it — do not.
- Grid becomes `(ceil(T/4), nkv, 1)`. Keep the per-row causal cap (`n = pos0 + row + 1`) so masked keys stay free.
- The existing eight-subgroups-to-eight-heads mapping stays. Do **not** re-map one head per subgroup: that costs 8x the
  score parallelism, which is why the earlier four-head attempt was both wrong and no faster than this retile.

Gate: KL pass, `verify-check` 24/24, prefill median <= **3.40 s**.

---

## Phase 4 — MoE rotate deduplication (0.35 s)

**Target:** the `p_moe` rotate chain, 764 ms of the prompt.

The MoE gathers 2,048 token rows into ~36,864 slots (8 experts, plus shared) and then rotates all of them, so the same
token's hidden state is rotated 9x. Rotate the **2,048 distinct rows once** into `xr`, and have the gate/up GEMM read
via a row map.

- The `Work` struct already carries a `pad` field with spare room; add a per-work-item row map buffer and index it in
  `p_gemm`'s X load. Keep it behind a dispatch flag so the dense path is untouched.
- This is the change that makes `xr` read pattern contiguous per work item, so it also helps Phase 5.

Gate: `verify-check` 24/24 (this one is bit-sensitive: the row map must reproduce the exact gather order), KL pass,
prefill <= **3.05 s**.

---

## Phase 5 — f16 global activations (0.25 s)

**Target:** the `xr` buffer and every consumer.

`xr` is f32 in VRAM and converted to f16 on arrival in the GEMM. Store it as packed f16 (one `u32` per k-pair) and
bitcast the load straight into the packed register: no conversion instruction, half the bytes. The 19 % input load in
the GEMM ablation is what this attacks.

- Consumers to update: `p_gemm` (both entries), `p_gemv_rows` and the MoE GEMM path. The decode path reads `xr` too, so
  it must be changed in the same commit or the decode will read garbage.
- Precision: f16 activations are already what the arithmetic uses; this only removes a round-trip. The KL gate decides.

Gate: KL pass, `verify-check` 24/24, decode benchmark unchanged, prefill <= **2.80 s**.

---

## Phase 6 — Re-tune in the new budget (0.10-0.20 s)

Only after the four structural changes land, because all the old numbers were taken in a different memory regime:

- ubatch sweep again (the 4096 cliff was VRAM pressure; with 4.3 GB freed it may be gone, and a larger ubatch cuts the
  number of expert passes)
- `--expert-gib` sweep to the new maximum
- MoE work distribution: at larger ubatch the 206 active experts per layer have very uneven row counts; a partials +
  combine split-K is the measured-cheap way to balance them (atomics collapse 1100x on this hardware)
- LDS padding audit across all shaders, not just the GEMM

Gate: best combination beats **2.64 s**.

---

## The 4,000 gap

Verified levers land at **~2.64 s = 2,700 tok/s**. The stated target is 1.80 s. The difference is 0.84 s, and it has to
come from going past the measured ratios, not from adding new categories of lever.

Where it would have to come from, in order of plausibility:

1. **GEMM beyond 2x.** Double-buffered LDS staging (fill the next k-step while multiplying the current one) plus a
   weight-stationary loop that keeps a decoded weight tile resident across several row tiles. Each is worth a few per
   cent on its own; together they are the only route to 2.5-3x on the GEMM path.
2. **Attention beyond 1.93x.** The retile saturates at 4 rows because the workgroup becomes arithmetic-bound at that
   point. Going further needs the V read to be reduced too (it is int8 and still read per row), and the softmax
   running online across staged tiles.
3. **The remaining 36 % of non-GEMM, non-attention time** (rotates, GDN, dense). After Phase 4 the rotates are lean.
   GDN is 447 ms and its microbenchmark could not represent it, so it needs to be read before it can be estimated.

If Phases 1-6 deliver ~2.7 s and the two extensions above deliver 20 %, that is ~2.2 s = 3,270 tok/s. **4,000 tok/s
would then still be ~0.4 s away**, and the only remaining lever of that size is reducing the work itself — which means
either the sparse attention path at prefill depths (a parity and quality question, not a kernel question) or a lower
quantisation (already excluded by decision).

Recommendation: execute Phases 0-6, re-measure, and treat 4,000 as a directional target rather than a contract. The
plan reaches 2,700 with measured levers and has a defined next step beyond it.

---

## Protocol for every phase

- One engine on the GPU. `pgrep -c cherry-sage` before every run; two engines produce a fake 59 s prefill.
- `tools/sage-prefill-bench.sh`, N >= 5, median and stdev. Spread has been 0.06 %, so gains under 1 % are not
  measurable and must not be claimed.
- `cargo test --workspace` (52 tests) + `verify-check` + KL gate, all three, before a commit.
- Binary A/B against the previous commit, never against a remembered number.
- Commit each phase separately with its measurement in the message, and log it in `engine/LOG.md` in the same style as
  L-008 to L-016 — including the number when a phase fails to deliver.
- Nothing lands that changes model semantics. No output caching, no layer skipping, no precision trimming beyond what
  the KL gate accepts.
