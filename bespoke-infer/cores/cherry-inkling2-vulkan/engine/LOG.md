# LOG: cherry-inkling2-vulkan

> Progress artifact (DESIGN §5.4a). **Append-only:** never delete, rewrite or renumber an entry. Correct a wrong
> entry with a new one that marks the old one `SUPERSEDED by <ID>`. Read this whole file before proposing any change
> to the module. A `REJECTED` path is reopened only when its *reopen if* condition is met.

## Summary of closed paths

- L-003: single-pass fused depth mix (`mix_fused`) — 2.22 vs 0.98 ms/step, code removed; keep `mix_a + mix_b`.
- L-004: autotune cold-cache candidate filter (drop mmv3 / mmv4 where mmv6 applies) — 0.2–0.3 ms/step slower in the
  engine, code removed; the k-vs-v projection asymmetry that motivated it is first-consumer bubble attribution, not
  a kernel-choice effect (both shapes share one tune key).

---

## L-001 · M0: single-GPU architecture, hardware probes on the 6900 XT

- **Date:** 2026-11-24
- **Change:** scaffolded `cores/cherry-inkling2-vulkan` from `aux-inkling2-vulkan` and collapsed the dual-card split
  to one GPU: all 24 physical layers + all globals uploaded to `03:00.0`; the 7-segment / two-card scheduler,
  `xa2b`/`xb2a` exchange memory and `NMB` ping-pong removed (`NMB = 1`); the forward is **one command buffer**
  (norm, prelude + pass 1 over slots 0-17, passes 2 / 3 over 24-48 with the loop-bank saves, coda 18-23, final mix,
  gather + head + softcap). KV page layout: all **8 full-attention slots per page** (`kv.glsl`: `page * 8u + slot`),
  `nsw = 40` rings per set in `attn2` / `attn_pf` / `kv_commit`. VRAM budget: pool = VRAM − own allocations −
  `max(desktop_base + 256 MiB, CHERRY_RESERVE_MIB<<20)`, default reserve **768 MiB** (CHERRY is a desktop).
- **Setup:** RX 6900 XT (`gfx1030`, Mesa RADV, wave32: the engine's wave64 requirement is not requested on RDNA2),
  desktop idle (381 MiB VRAM), `/mnt/dura` SSD, no `llama-server`. Probes: `mem-bw`, `grid-test`, `selftest`,
  `bench-mmv`.
- **Result:**
  - Streaming VRAM read (256 MiB buffer): dword 507 GB/s (576 WG), u16 504 GB/s, vec4 501 GB/s, u8 445 GB/s
    (spec 514.6 GB/s).
  - Grid barrier (`grid-test`, 36 WG, 1M elements): 53.25 µs per phase, 0 mismatches.
  - Kernel self-test (G1): **74 / 74 ok** — every weight format through `mmv` / `mmv3` / `mmv4` / `mmv6` / `mmv7` /
    `mmv7moe` on real tensors, max rel err < 3e-8.
  - Mat-vec on real tensors: head `output.weight` (Q5_K, 316 MB) 492 GB/s (mmv6 w4), 433 (mmv7 nb4 w4), 260 (mmv);
    `attn_q` (Q6_K) 490 (mmv) / 484 (mmv6); `attn_output` (hot, ~5 MB) **771 GB/s** — RDNA2's Infinity Cache keeps
    hot small/medium tensors well above DRAM speed (256 MB streams do not benefit).
  - Weights 10,863 MiB, scratch 539-652 MiB (nres-dependent), pool **963 pages at k8v8** / **1,260 pages (4,095 MiB)
    at k6v6** ⇒ the full 1,024-page / 262,144-token context fits in VRAM with 2 resident slots at k6v6. Post-load
    VRAM 15,727-15,788 / 16,368 MiB; the 768 MiB reserve floor is respected from own allocations.
- **Verdict:** ADOPTED — single-GPU single-command-buffer placement; kernels from aux run correctly on `gfx1030`
  unmodified.
- **Why:** the 16 GiB card holds model + 256k pool without a second device; removing the segment machinery removes
  the hand-off latency aux paid per token. Details: `kernel-kb/hardware/gfx1030/`.

## L-002 · M1-M4: oracle gates G2-G4 and the 256k depth benchmarks

- **Date:** 2026-11-24
- **Change:** ran the verification gates against the pinned golden references in `/mnt/dura/models/inkling2/ref/`
  (built by the aux1 reference chain) and the depth / prefill benchmarks.
- **Setup:** `forward` + `tools/cmp_logits.py` (G2, V = 200,058), `state-check long.tokens` (G4),
  `multi-check` + `decode-check` (G3), `CHERRY_KV=k6v6 AUX_PROF=1 bench-depth --seqs 1 --steps 16`, prefill via
  `forward long.tokens --last-only --chunk 512 / 1024`.
- **Result:**
  - **G2 logits** (gate: KL ≤ 2× reference self-noise 0.0094, top-1 ≥ 96 %, NLL Δ ≤ 0.02, no non-finite):

    | case | KV | KL mean | top-1 | NLL ref / cand |
    |---|---|---|---|---|
    | short vs `short.ref` | k8v8 | 0.00269 | 99.45 % | 1.2287 / 1.2329 |
    | short vs `short.ref` | k6v6 | 0.00438 | 97.79 % | 1.2287 / 1.2315 |
    | short vs `short.ub16` | k8v8 | 0.00432 | 97.79 % | 1.2161 / 1.2329 |
    | short vs `short.ub16` | k6v6 | 0.00526 | 96.13 % | 1.2161 / 1.2315 |
    | long (3,462 pos, chunk 64) vs `long.ref` | k8v8 | 0.00478 | 96.88 % | 2.0529 / 2.0553 |
    | long vs `long.ref` | k6v6 | 0.00586 | 96.39 % | 2.0529 / 2.0538 |

    All within the gate; zero non-finite rows. (Forwarding all positions of a chunk needs `--chunk ≤ 64`: a batch
    carries at most `NOUT = 64` logit rows.)
  - **G4 state moves** (`state-check long.tokens`, prompt 300 / steps 24): park → unpark (slot 0→1), checkpoint at
    200 → rollback → re-feed, fork at 200 while the source continues: **all bit-identical**.
  - **G3 batch invariance** (`multi-check`): two sequences solo vs one microbatch vs two pipelined microbatches —
    all rows bit-identical (max |Δlogit| 0). `decode-check` 48 steps × 3 reps: identical across reps.
  - **Decode at depth** (k6v6, 1 sequence, median of 16): depth 0 **15.7 ms** (63.5 tok/s), 8k 17.2 ms, 32k 18.3 ms,
    131k 22.4 ms, **250k 27.3 ms (36.7 tok/s)**. Kernel breakdown at depth 0 (ms/step): `moe_gate_up` 2.17,
    `q` 1.66, `moe_down` 1.62, `router` 1.29, `o` 1.06, `conv` 0.80, head 0.64, controls 1.38 total, `attn3` 0.36,
    rest < 1 ms each; kernel sum ≈ 14.8 ms of the 15.7 ms step. At 250k: `attn3` **9.76** + `attn_merge` 2.22 (KV
    read + partials dominate), MoE unchanged.
  - **Prefill** (3,462 tokens, k6v6): chunk 512 **720 tok/s**, chunk 1024 **857 tok/s**.
- **Verdict:** ADOPTED — M1-M4 pass (G1 kernel 74/74, G2 within the reference's noise, G3 / G4 bit-identical,
  256k context resident with 2 slots at k6v6, desktop reserve held).
- **Why:** decode at depth 0 is at ~34 % of the mat-vec roofline (3.1 GB/token at ~450 GB/s ⇒ ~6.9 ms): the router's
  96 F32 dispatches at 1.29 ms/step and `q` at 1.66 ms (Q6_K 490 GB/s) mark the M5 tuning targets; attention beyond
  131k needs the aux-era merge improvements. mmv7 inside the engine stays off (`AUX_MOE7` / `AUX_MMV7` opt-in, the
  aux LOG L-020/021 nondeterminism was never root-caused; re-test on RDNA2 before enabling).

## L-003 · M5: kernel tuning round — router top-8 gather, fused softcap head, mmv6 F32/BF16 + K=64, decode attention

- **Date:** 2026-11-25
- **Change:**
  - `router.comp`: the top-8 gather was a serial 128-step scan on thread 0 while 127 lanes idled; the winners now
    write themselves at their rank in shared memory and lanes `e < k` normalize in parallel (bit-identical: same
    comparison, same summation order).
  - The final softcap is fused into the head mat-vec epilogue (`acc = 2`, `alpha = cap` in `mmv / mmv3 / mmv4 /
    mmv6 / mmv7`): `softcap.comp`'s PCIe round trip through the readback logits buffer is gone.
    Toggle `CHERRY_NO_FUSED_SOFTCAP=1`.
  - `mmv6` decodes F32 and BF16 (was quantized-only; `gpu::mmv6_fmt`) and small K uses a fast path: with
    `G = k/32 = 2` (or 4) a wave covers 32 (16) rows with 2 (4) lanes per row instead of 8 rows with mostly-idle
    lanes — `ctrl_gain / ctrl_forget [K = 64, M = 2304]` launch 288 workgroups instead of 2,304.
    Toggle `CHERRY_NO_MMV6_F32=1`; `CANDIDATES_VERSION = 13`.
  - `attn_merge`: every thread walked all chunk partials (489 at 250k) twice, recomputing `exp`; now each thread
    reads `ceil(chunks/128)` maxes into shared memory, the workgroup reduces max and sum once, and the accumulator
    rows stream once per head with shared weights. `attn3`: dropped the per-key V-row address staging in LDS
    (phase 3 recomputes planes; cached full-attention chunks are page-aligned, one `uint64` plane per 256 keys),
    and phase 3 accumulates 8 dims per thread with 16 keys in flight.
    Toggle `CHERRY_ATTN_V1=1` restores the two pre-change kernels (`attn3_v0` / `attn_merge_v0`).
  - tried and **removed** in the same session: single-pass `mix_fused` (whole 2304 row in one 256-thread
    workgroup) — 2.22 ms/step vs 0.98 for `mix_a + mix_b` (few, fat workgroups; lost parallelism and spilled).
- **Setup:** RX 6900 XT, replay on, `CHERRY_KV=k6v6`, 1 sequence, medians of 64 bench-depth steps; per-kernel
  times `AUX_PROF=1` / `AUX_NO_GROUPS=1 AUX_PROF=1`; paired interleaved runs (3 blocks) because the clock state
  drifts ~0.5 ms/step at 250k between sessions.
- **Result:**
  - **Gates (final binary):** G1 selftest **83 / 83** (new: `mmv6` F32 + BF16 on real tensors and on synthetic
    K = 64 / 96 rows — the K = 64 case exercises the RPW = 32 fast path); G2 logits vs golden
    (KL mean / top-1 / ΔNLL): short k8v8 0.0030 / 98.9 % / +0.004, long k8v8 0.0047 / 97.1 % / +0.001,
    short k6v6 0.0052 / 97.8 % / +0.004, long k6v6 0.0059 / 96.6 % / +0.005 — all inside the gate
    (≤ 0.0188, ≥ 96 %, ≤ 0.02), zero non-finite rows; G3 `multi-check` + `decode-check` and G4 `state-check`
    bit-identical at both k8v8 and k6v6. Prefill unchanged (726 / 866 tok/s at chunk 512 / 1024).
  - **Decode (k6v6, 1 seq, ms/step; M5-pre from the M5 plan baseline, 32 steps):**

    | depth | M5-pre | L-003 | Δ |
    |---|---|---|---|
    | 0 | 12.9 | **12.3** | −4.7 % |
    | 8,192 | 14.4 | 13.5 | −6.3 % |
    | 32,768 | 15.7 | 14.3 | −8.9 % |
    | 131,072 | 19.6 | 17.7 | −9.7 % |
    | 250,000 | 24.4 (41.0 tok/s) | **21.9 (45.7 tok/s)** | −10.2 % |

  - **Toggle A/B (paired, 64 steps, depth 0 / 250k):** `CHERRY_NO_FUSED_SOFTCAP=1` 12.5 / 22.0-22.3 (fusion
    wins 0.1-0.4 ms); `CHERRY_NO_MMV6_F32=1` 12.3 / 21.9 (**neutral**); `CHERRY_ATTN_V1=1` 12.2-12.3 / 23.2-23.6
    (attn v1 wins 1.3-1.7 ms at depth). Kernel attribution (grouped profile at 250k): `attn3` 9.45 → 9.04,
    `attn_merge` 2.23 → 1.25. Depth-0 ungrouped: `router` 1.23 → 0.63 (top-8 gather; the tuner kept `mmv` for the
    F32 `ffn_gate_inp`), `softcap` 0.13 → 0, kernel sum 15.48 → 15.40.
- **Verdict:** ADOPTED — router gather, fused softcap head, attn3 / attn_merge v1. **NEUTRAL-KEPT:** mmv6
  F32 / BF16 + K = 64 fast path (tuner takes it only for `ctrl_gain / ctrl_forget`; measured neutral, costs
  nothing where it loses). **REJECTED (code removed):** single-pass fused depth mix. Details:
  `kernel-kb/records/2026-11-25_*`.
- **Why:** at depth 0 the step is dominated by MoE mat-vecs and launch overhead; the wins here came from the
  dependent-latency kernels (serial router scan, serial merge walk, PCIe softcap round trip), not from mat-vec
  bandwidth — the mat-vec roofline stays MoE-bound. Beyond 131k the attention merge's redundant per-thread
  walks were the single largest non-KV cost and fell by ~45 %. Fusing the mix the other way (few fat workgroups
  instead of many small ones) is a net loss on 60 CUs at batch 1.

## L-004 · M5+: mmv6 4-lane wave split (G = 36 experts) + ctrl_post gate fusion + attn3 short-chunk phase 3

- **Date:** 2026-11-25
- **Change:**
  - `mmv6`: rows-per-wave is now a host specialization constant (`RPIO`, always = `gpu::mmv6_rpw(fmt, k)`, so grid and
    shader can't disagree) and is 16 / 4-lanes-per-row also when G % 8 != 0 && G % 4 == 0 — the K = 1152 experts
    (G = 36) run exact 9-iteration rounds instead of leaving half the lanes idle on the 5th superblock iteration.
    Restricted to the per-group-decode formats (F32 / BF16 / Q8_0 / IQ4_NL / NVFP4); the byte-oriented K-quant and
    IQ2/IQ3 paths keep 8 lanes per row. Toggle `CHERRY_NO_MMV6_G36=1`.
  - autotune: mmv6 also explores reading the codebook through the cache instead of copying it to LDS
    (choice 3100 + waves); the tuner takes it for both `ffn_down_exps` formats (3102). `CANDIDATES_VERSION = 15`.
  - loop controls: new `ctrl_post.comp` fuses ctrl_gain + ctrl_forget (F32 [64 -> 2304]) and the gate
    `out = (cur - tanh(forget)*cur) + tanh(gain)*msg` into one 36-workgroup dispatch per (control, batch) — no
    cgain / cforget VRAM round trip, no single-workgroup mode-1 pass; where the control ends in a norm a separate
    `rmsnorm` dispatch follows. Decode only (`!pf() && !emu`, grouped-gain GEMM race L-020), toggle
    `CHERRY_NO_CTRL_POST=1`. `ctrl` mode 0 now runs grid.y = 2, one half (cur / msg) per workgroup — one `wg_sum`
    instead of two sequential ones, bit-identical.
  - `attn3` phase 3: chunks with `nk <= 64` (context start, SWA tails) take the pre-L-003 2-parity-half shape with
    per-key V addressing staged in small LDS tables; `nk > 64` keeps the 16-group coalesced loop.
  - `serve`: sampling takes the logits row out of the result vector (`mem::take`) instead of cloning it — one
    800 KB alloc + copy per row and step saved (host-side; not GPU-benchmarked).
  - tried and **removed** in the same session: dropping the mmv3 / mmv4 candidates wherever mmv6 is available
    (Infinity-Cache warm-bias theory) — 0.2–0.3 ms/step slower than the open candidate set, see kernel-kb.
- **Setup:** RX 6900 XT, replay on, `CHERRY_KV=k6v6`, 1 sequence, `bench-depth --steps 64`; toggles A/B paired
  interleaved (3 blocks; the tune-filter question needed n=6 and separate `CHERRY_TUNE_DIR`s); stage times
  `AUX_NO_GROUPS=1 AUX_PROF=1` at depth 0 and 250k. Cross-session note: today's full-toggle-off runs sit ~1 ms/step
  below the L-003-session medians at depth 0, so only the paired toggle deltas are load-bearing.
- **Result:**
  - **Gates (final binary):** G1 selftest **83 / 83** (mmv6 expert cases now run the G = 36 / LPR = 4 layout on the
    real NVFP4 and IQ4_NL `ffn_down_exps` tensors, max rel err < 2.1e-8); G2 logits vs golden: short k8v8
    0.0030 / 98.9 % / +0.004, short k6v6 0.0052 / 97.8 % / +0.004, long k8v8 0.0047 / 97.1 % / +0.001,
    long k6v6 0.0059 / 96.6 % / +0.006 — all inside the gate, zero non-finite rows (prefill path untouched);
    G3 `multi-check` + `decode-check` and G4 `state-check` bit-identical at both k8v8 and k6v6.
  - **Decode (k6v6, 1 seq, median of 64, final binary):** depth 0 **10.8 ms (92.7 tok/s)**, 8k **12.0 (83.6)**,
    32k **12.8 (77.8)**, 131k **16.2 (61.7)**, 250k **20.4 (49.1)**.
  - **Toggle A/B (paired n=3, ms/step, depths 0 / 8k / 32k / 131k / 250k):** default 10.80 / 12.00 / 12.90 / 16.30 /
    20.40; `CHERRY_NO_MMV6_G36=1` 10.80 / 12.00 / 12.90 / 16.30 / 20.40 (**neutral at step level**);
    `CHERRY_NO_CTRL_POST=1` 10.90 / 12.10 / 13.00 / 16.30 / 20.50 (**+0.1, kept for the stage win below**);
    `CHERRY_ATTN_V1=1` (whole pre-L-003 attention) 10.80 / 12.20 / 13.20 / 17.10 / 21.70.
  - **Stage attribution (depth 0, ungrouped):** control stages 2.32 (ctrl 1.07 + ctrl_gf 0.63 + ctrl_down 0.62,
    L-003-session figure) → **1.41** (ctrl 0.31 + ctrl_post 0.50 + ctrl_down 0.60), 480 → 288 dispatches/token;
    `moe_down` 0.17 (RPW 8) → **0.11** with the 4-lane split; `attn3` 0.47 (16-group everywhere) → **0.41**
    (attn3_v0 0.37); at 250k `attn3` 9.06 (unchanged, deep path). The L-003-session `moe_down` 1.59 figure did not
    reproduce at RPW 8 with today's build (0.17) — most of that gap was not lane divergence.
- **Verdict:** ADOPTED — mmv6 G36 4-lane split (stage win, step neutral-clean), mmv6 TLDS-through-cache candidates,
  `ctrl_post` fusion + parallel mode 0, attn3 short-chunk phase 3, serve zero-clone sampling.
  **REJECTED (code removed):** the mmv3 / mmv4 candidate filter. Details: `kernel-kb/records/2026-11-25_*`.
- **Why:** the control stages were launch- and latency-bound (480 dispatches/token, mode 1 serialized 2,304 tanh
  pairs on one workgroup); fusion + parallelism cut them by ~40 % of stage time. The mat-vec roofline picture from
  L-003 stands: at depth 0 the step is MoE gate_up + projections + launch overhead; the k-vs-v "4.4×" in the plan was
  a measurement artifact (same tune key, same kernel; the first consumer of a stage inherits its bubble).

## L-005 · M5+: batched attention control gates, on-device top-32 candidates (serve decode fast path); two rejected probe kernels

- **Date:** 2026-11-25
- **Change:**
  - loop controls: `ctrl` mode 2 — the three grouped attention controls run in ONE dispatch (grid.y = 4 when the
    slots share one `cur` row — the SWA loop slots of passes 2-3 — the shared `rmsnorm(cur)` is computed once and
    broadcast to the three gates; grid.y = 6 with three distinct `cur` rows, workgroup y owns gate y). `rmsnorm`
    gains a 3-output batch mode (grid.y = triples) used by the mode-2 pre-norms, the post-ctrl norms and the
    pass-1 input norms. Decode only (grouped + `!pf`), toggle `CHERRY_NO_BATCH_NORM=1`.
    (attempt 0 mapped the `ncur = 3` cur halves all to gate 0, leaving gates 1 / 2 stale — see kernel-kb; fixed,
    the toggle A/B is bit-identical.)
  - head: on-device exact top-32 (new `topk.comp`, two stages: 64 VRAM slices -> per-slice ordered top-32 partials
    -> one 256-thread merge per row into `outs x 32` (id, value) pairs in the arena); logits stay in VRAM
    (51.5 MiB buffer, scratch 652 -> 660 MiB, k6v6 pool 1260 -> 1251 pages, 256k budget still met). `serve` samples
    the candidates when they are provably exact (`sampler::cands_exact`: greedy, or temp > 0 with top_k <= 32,
    non-positive biases only, no penalties; no logprobs, no grammar constraint — else the full-logits command
    buffer, now a second cached variant, still runs); `bench-depth` uses the same path. Toggle `CHERRY_NO_TOPK=1`
    (also forced on `--emu`).
  - tried and **removed** in the same session: (a) an F32 vec4-strided `mmv` fast path — engine-level tie with the
    scalar dword loop, and its slower ranking in the tuner's warm loop handed the key to a slower mmv6 choice
    (+0.8 ms/step at forced choices); `CANDIDATES_VERSION` briefly 16, back to 15 (cached choices restored);
    (b) an expert-down prefill tile at 64 threads along M — timed +33 % while writing past its 256-row LDS budget
    (NaN rows >= 16), rejected by the logits check.
  - split_k prefill knobs measured: `CHERRY_SPLITK_TILES` 32 / 64 / 80 and `CHERRY_SPLITK_ROWS` 2048 / 4096 all
    land on the same dispatches at chunk 512 / 1024 (the row bound binds first) — the shipped defaults stand.
- **Setup:** RX 6900 XT, replay on, `CHERRY_KV=k6v6`, `bench-depth --steps 64`; paired toggle blocks (n=3); the
  mmv question needed forced tune files (`tA` default picks / `tB` = 0 / `tC` toggle-off / `tD` = 3002) to separate
  kernel speed from tuner choice. Cross-session drift ~1 ms/step — only paired deltas below are load-bearing.
- **Result:**
  - **Gates (final binary):** G1 selftest **85 / 85** (new `topk` rows: synthetic tie-dense + NaN vocab vectors vs
    the CPU top-32, exact incl. boundary ties; the dense-F32 mmv rows cover the reverted-to-v15 loop);
    G2 logits vs golden: short k8v8 0.0030 / 98.9 % / +0.004, short k6v6 0.0052 / 97.8 % / +0.004, long k8v8
    0.0047 / 97.1 % / +0.001, long k6v6 0.0059 / 96.6 % / +0.005 — zero non-finite rows, exactly the L-004
    figures (the new decode path is numerically inert); G3 `multi-check` + `decode-check` and G4 `state-check`
    bit-identical at both k8v8 and k6v6; serve smoke: default sampler (temp 1, top_k 20 — `cands_exact`) runs the
    candidate path at ~96 t/s, and the `CHERRY_DBG_TOKENS=1` trace shows the generated token-id streams (greedy and
    two seeded sampled requests) **identical** to the `CHERRY_NO_TOPK=1` full-logits build; a `logprobs` request is
    served through the full-logits fallback without error. (Serve-side text rendering on bare prompts is degenerate
    — turn-open special then pad — identically on both paths, so outside this change; sdk `logprobs` row content is
    also not yet populated for this core — harness follow-up.)
  - **Decode (k6v6, 1 seq, median of 64, final binary):** depth 0 **10.8 ms (92.7 tok/s)**, 8k **12.0 (83.3)**,
    32k **12.9 (77.5)**, 131k **16.3 (61.5)**, 250k **20.4 (49.0)** — indistinguishable from L-004.
  - **Toggle A/B (paired n=3, ms/step, depths 0 / 8k / 32k / 131k / 250k):** default 10.80 / 12.00 / 12.90 / 16.30 /
    20.40; `CHERRY_NO_BATCH_NORM=1` 10.80 / 12.00 / 12.90 / 16.30 / 20.45 (**step-neutral**, kept for the stage win
    below); `CHERRY_NO_TOPK=1` identical at 1 seq — but **8 seq** (n=2 blocks, depths 0 / 32k): on 37.7 / 48.4 vs
    off 40.65 / 51.4 ms (**+7.7 % / +6.2 % throughput**): the removed per-row 800 KB PCIe logits readback + host
    200k sort sat serialized behind the step fence.
  - **mmv F32 vec4 (forced-choice, n=3, depths 0 / 250k):** vec4 kernel 10.90 / 20.50 vs scalar loop 10.90 /
    20.40 — tie; the tuner's own pick under the vec4 build (mmv6 wave2) 11.70 / 21.20 — the rejected side effect.
  - **Prefill (3,462 tokens, k6v6, final binary):** chunk 512 **722 tok/s** (4.79 s), chunk 1024 **861** (4.02 s)
    — unchanged from L-004; all split_k knob variants identical (±0.3 %).
  - **Stage attribution (depth 0, ungrouped, final binary):** `ctrl` **0.18** (was 0.31-0.35) at 768 dispatches
    (was 1152), `topk` 0.06 (32 dispatches), `ctrl_post` 0.50, `ctrl_down` 0.61, `router` 0.60, `head` 0.64
    (unchanged), kernel sum **12.69 ms/step** at **1,621 dispatches/token** (L-004: ~1,715).
- **Verdict:** ADOPTED — `ctrl` mode 2 + batched `rmsnorm` (stage win, step-neutral, dispatch cut 1,715 -> 1,621),
  on-device top-32 candidates with the `serve` exactness gate (+6-8 % batched decode throughput).
  **REJECTED (code removed):** the F32 vec4 `mmv` path and the expert-down tx-64 tile. Details:
  `kernel-kb/records/2026-11-25_*` (+ 2 deadend lines).
- **Why:** 1-seq decode time is dominated by MoE gate_up + launch bubbles, so dispatch-count wins stay invisible at
  step level — they pay at stage level and in multi-sequence throughput. Two of this session's three "wins" were
  timing-only artifacts (warm-tuner vec4, OOB-writing tile): anything adopted on a timer needs the logits compare
  in the same session; G3 / G4 style self-consistency gates cannot see a deterministically wrong kernel.

## L-006 · M6: speculative decoding — stock DSpark chain drafter adopted; 2DSD backbone drafter ported and rejected

- **Date:** 2026-11-25
- **Change:**
  - **Drafter (6A):** the DSpark block-attn drafter (`dspark-Inkling-2-Mini-Q8_0.gguf`, 12 draft layers, taps from
    target visits {5,29,47} -> slots, RoPE theta 1e6 NeoX) drafted W+1 candidates in one block pass plus an
    autoregressive bias chain (modes 0-4 in `dspark_chain.comp`); draft group CBs 0-7 in `spec_draft`
    (rewind / prep / qkv / nrq+attn / out+FFN / layers+norm / head chain / readback). Verify stays the plain
    sequential decode loop replaying accepted tokens (bit-identity by construction, kernel-kb
    `specverify-nb1-chunks-bit-invariance`); rejected tail rewound via `conv_rewind.comp`. The drafter owns its
    own 3-slot conv history + ring KV (RING 1056): stock ctx **131,072** positions = 272 MiB KV + 4 MiB rings.
    serve gates drafting on `fed >= max(prompt, 64)` (sub-64-depth drafting never pays, kernel-kb deadend).
  - 6A bring-up root causes (each cost a session): (1) `dspark_attn` softmax assumed 32-lane subgroups — RADV
    RDNA1 gives 64, so the butterfly reduced across 2 rows; (2) the chain kernel packed i8 draft ids over the
    q8_0 scale words of row 0 when W > 1 (scale clobber, garbage slot 2+); (3) `selftest` push stride mismatch
    hid both behind a passing G1.
  - **2DSD variant (6B):** `two_dsd` drafter (`2dsd-Inkling-2-Mini-Q8_0.gguf`, `engine/tools/todsd_gguf.py`
    converts the BF16 safetensors release: Q8_0 backbone, BF16 `markov_w1` kept raw for the hostarena gather,
    `general.alignment=64`, meta `dflash.variant="2dsd"` + `dflash.target_layers=[2,31,36,41,46]`): a 5-layer
    DFlash backbone (taps at chron visits 2/31/36/41/46 -> slots [2,37,42,47,22], linear 5-plane context KV, no
    rings), `fc[11520->2304] + hidden_norm` fusion (`dspark_mix` MODE 2 tapcat), one-shot backbone inject
    (`mmv attn_k/v` + `dspark_nrq`), then per-slot vanilla Markov bias: `chain` MODE 5 gathers
    `markov_w1[prev]` -> `mmv output.weight` -> `dspark_bias.comp` adds `markov_w2 @ emb` -> topk. The confidence
    head is not wired (the vLLM reference skips it at inference too). Selectable via `--draft <path>` on
    `serve` / `spec-check`; default path unchanged.
  - 6B converter root cause: the first converter wrote torch `[out, in]` dims with out-contiguous quant rows —
    nbytes matched, GGUF dims are `[in, out]`, so every mmv used the wrong row pitch: 0 % acceptance and a GPUVM
    fault at the input-buffer end page (kernel-kb deadend).
  - Gates: G1 `selftest` exit 0 incl. new `dsd_check` (tapcat 0 wrong; markov bias max rel err 6.9e-8);
    G2 forward vs refs, both kvs (short NLL 1.2287 -> 1.2327/1.2328, long 2.0529 -> 2.0537/2.0576, unchanged
    L-005 deltas); G3 multi/decode-check bit-identical; G4 state-check fork bit-identical. `spec-check` short +
    long, widths 0,1,2,3,4,7, both drafters: greedy streams bit-identical, 0 mismatches.
  - **Bench (RX 6900 XT, k6v6, greedy, ms/step, accept %):**

    | ctx | W | stock (accept) | 2DSD (accept) | W=0 |
    |---|---|---|---|---|
    | short(100) | 1 | **11.1** (93.9 %) | 12.9 (80.6 %) | 13.1 |
    | short(100) | 3 | **10.3** (78.9 %) | 12.0 (71.4 %) |  |
    | short(100) | 7 | **12.0** (60.4 %) | 15.8 (42.9 %) |  |
    | long(3300) | 1 | **12.6** (77.8 %) | 16.6 (46.6 %) | 13.9 |
    | long(3300) | 3 | **12.3** (65.9 %) | 20.7 (29.0 %) |  |
    | long(3300) | 7 | **17.3** (38.1 %) | 32.4 (15.0 %) |  |

  - Bench coverage caveat: only short/long token refs exist; the 32k/131k depth runs are not possible for 2DSD
    (its 5 linear context planes cap `dctx` at **5,570** positions on the 16 GiB pool — past that `serve`
    silently falls back to plain decode; stock is unaffected at 131k).
  - serve default `--draft-max` 7 -> **3** (the table: 3 dominates 1 / 7 at both depths; W=7 loses to plain
    decode at long depth). serve-level A/B (deployed binary, 2.8k-prompt greedy job, `--no-draft` vs default):
    **72.1 -> 94.8 t/s (+31 %)**, drafted 84 accepted 66; the job log line now carries the per-job
    `drafted / accepted` counters.
  - serve attach gate (existing design): speculation attaches only when a job starts with `reused == 0` — a
    prompt that hits the prefix state cache decodes plain (the drafter context KV must cover every committed
    position, and inject only runs on spec=1 passes).
- **Verdict:** ADOPTED — stock DSpark chain drafter at width 3: best cell short W=3 **+27 %**
  (13.1 -> 10.3 ms/step), long W=3 +13 %, serve +31 %. **REJECTED as default:** the 2DSD backbone
  drafter — loses acceptance AND cost everywhere on this fixed-schedule target (full table + analysis:
  kernel-kb `records/2026-11-25_2dsd-backbone-drafter_attempt01.md`), but it is bit-exact and stays selectable
  via `--draft` for a future varloop-schedule target.
- **Why:** acceptance is drafter-vs-target schedule coupling, not architecture quality: the 2DSD backbone eats
  varloop-loop-context features flattened to 48-visit taps, ours is a fixed 3-pass schedule; and its per-slot
  bias head (cheaper per token than the chain) never got the chance to pay because acceptance fell first.

## L-007 · M6+: full KV cache format suite - seven block formats per (K,V) slot, bf16 recent-token tail, KVarN 2..6-bit pool tiles

- **Date:** 2026-11-25
- **Change:**
  - `CHERRY_KV` grows from the k8v8-style pairs to a per-slot spec: block formats bf16 / q8_0 / q6_0 / q5_0 /
    q4_0 / q4_1 / iq4_nl settable per (K,V) per full slot (`full=k:v[,8x];swa=k:v;tail=N`, shorthands
    k5v5 / k4v4 / k4_1v4_1 / kiq4viq4), plus `q4_0:q6_0`-style K/V splits. serve `--kv` / `--kv-tail`
    (default `k6v6` unchanged: G2 reproduced the L-005 numbers exactly on the same path).
  - **bf16 recent-token tail ring:** every KVarN slot also keeps its last `tail_cap` K/V rows bf16-exact;
    attention reads key < sealed from the pool, < base from the tail, else the batch planes (single
    compare-chain shared by attn2 / attn3 / attn_pf via `kv.glsl`). Rotation per visit from the slot's
    format pair (auto bits; `CHERRY_KV_ROT` override). `sealed` (per res, slot) lives in a BAR block.
  - **KVarN 2..6 bit pool tiles** (`kvarn2..6`): 128-token x 128-channel tiles quantized by `kvarn_seal` -
    Sinkhorn dual-axis RMS balancing (16 iterations) then per-column (K) / per-row (V) affine codes, axes in
    the tile header; sealed after every committed pass (never during a spec=2 verify pass); sources are the
    bf16 tail rows plus the pass's exact f32 scratch rows, so seals are exact for any pass length.
  - **Selftest `kv_check` (~600 lines):** byte-exact CPU model of all 7 quantizers (7/7 after fixing 3 shader
    bugs), mixed-source attention fixture (pool cell of each format + bf16 tail + q8_0 batch, sealed < base
    so all three sources live in one workgroup) CPU-referenced for attn2 / attn3 (fast + loader) / attn_pf,
    KVarN 2/4/6 seal round-trip via CPU tile decode, kv_commit byte copy, kv_tail ring addressing.
  - **Bugs:** plane sizing omitted the f16 scale region (K scales aliased V data); `kv_db(q5_0)` 64 -> 80
    (the 16 B hi-bit block clobbered the next cell); kvq iq4_nl divisor 7 -> 127; `kv_tail` ring offset
    multiplied the res/tslot/plane terms by an extra 1024 + push layout mismatch (u64 into a uint field) ->
    GPUVM fault on the first KVarN run (the kernel had no standalone selftest case - it has one now). The new
    `kv_tail` case then exposed a **radv/gfx1030 miscompile**: with a single 2048-iteration strided loop whose
    `plane = e >> 11` selects disjoint write regions, only the `plane == 0` iterations ever executed - correct
    SPIR-V (spirv-dis-verified), no write anywhere in the V half of the ring (buffer scan), unaffected by
    RADV_DEBUG=nowc. Two per-plane loops fixed it. Two selftest-fixture bugs also surfaced: the arena does not
    zero its buffers, so the attn fixture's bias table and the prefill partials joined the reference comparison
    as dirty memory - the fixtures now zero everything explicitly.
    Full writeup: kernel-kb `records/2026-11-25_kv-cache-format-suite_attempt01.md`.
  - **attn3 depth-0 regression and fix:** the L-007 loader restructure regressed decode attention at short
    context (attn3 0.38 -> 0.83 ms/step, total 12.4 -> 13.1). LDS sizing (an `NSUB` spec constant +
    per-visit `kmax` from the batch's actual key count, `shallow` added to the CB-replay key) was not the
    cause; the 8-keys-per-step register-prefetch arrays in the short-chunk V loop spilled, and per-key
    sequential loads restored parity (attn3 ~0.39-0.51, total 12.8 vs base 12.4, and depth 8192 is now
    FASTER than L-006: 13.3 vs 13.6 ms/step).
- **Gates:**
  - G1 `selftest` exit 0 incl. `kv_check` (all above).
  - G2 forward vs golden, short + long, per config (`t` = bf16 tail ring; pool pages: bf16 504 / q8_0 910 /
    q6_0 1170 / q5_0 1365 / q4_0 1638 / q4_1 1365 / iq4_nl 1638 for 4 GiB):

    | config | short KL / top1 | long KL / top1 |
    |---|---|---|
    | bf16 (no quant) | 0.0045 / 99.45 % | 0.0045 / 96.71 % |
    | k8v8 | 0.0030 / 98.90 % | 0.0047 / 97.11 % |
    | **k6v6 (serve default)** | **0.0052 / 97.79 %** | **0.0059 / 96.59 %** |
    | k5v5 | 0.0073 / 98.90 % | 0.0078 / 95.15 % |
    | k4v4 | 0.0142 / 97.24 % | 0.0166 / 94.14 % |
    | k4_1v4_1 | 0.0196 / 96.69 % | 0.0125 / 94.69 % |
    | iq4_nl | 0.0148 / 96.13 % | 0.0155 / 94.51 % |
    | **k4v6 + t256** | **0.0094 / 98.34 %** | **0.0112 / 95.18 %** |

    (k4v6 = `full=q4_0:q6_0;tail=256`: beats k4v4 everywhere, sits between k5v5 and k4v4 at half the q5_0
    page cost - the VRAM-starved pick. bf16-vs-k8v8 confirms the golden itself runs bf16-cache: k8v8's
    0.0030 is the same KL the pre-L-007 suite recorded.)

    KVarN tiles (rejected; dead-end record `2026-11-25_kvarn-tile-balanced-quantizer_deadend01.md`):

    | config | short KL / top1 | long KL / top1 |
    |---|---|---|
    | kvarn6 t256 / t128 / t1040 | 0.0381 / 96.13 % | 0.4729 / 71.00 % |
    | kvarn5 t256 | 0.0442 / 95.03 % | 0.4717 / 70.80 % |
    | kvarn4 t256 | 0.0397 / 96.13 % | 0.4702 / 70.88 % |
    | kvarn3 t256 | 0.0401 / 96.13 % | 0.4757 / 70.65 % |
    | kvarn2 t256 | 0.0420 / 96.13 % | 0.5388 / 69.18 % |

    Long-context KL is a flat ~0.47 plateau from 6 bits down to 2 (ppl 12.2..13.0 vs golden 7.79) - the
    bit width stops mattering: per-column min/max pricing over 128 tokens, not the step count, sets the
    error. A numpy reimplementation of the shader algorithm reproduces the same floor on outlier-heavy
    rows; rotation (CHERRY_KV_ROT=1) does not help. The tail-ring size does not either - sealed tiles hold
    the whole mid-context by construction.
  - G3 multi-check / decode-check bit-identical: PASS (k6v6 + kvarn6+t256: both microbatches 96 rows
    `bit-identical true, max |dlogit| 0.000e0`; decode-check 48 steps x 3 reps `identical` for both).
  - G4 state-check fork bit-identical: PASS for all three configs (k6v6, q4_0:q6_0+t256, kvarn6+t256):
    park/unpark, checkpoint/rollback/re-feed, fork-at-200 (shared 0 pages), source-after-fork - all true.
  - G4 spec-check: **k6v6 long: PASS widths 0,1,2,3,4,7** (bit-identical). **KVarN + speculation:
    FAIL by construction** - the verify pass writes every candidate row into the bf16 tail ring, and the
    first reject leaves ghost rows in slots of still-live positions (`gen position 23` = first reject),
    poisoning later reads; width 0 (no reject) passes. `spec_attach` now refuses KVarN cards
    (serve decodes plain with a one-line warning; spec-check errors explicitly). Fixing it properly
    (shadow slots for uncommitted rows + seal-on-verify) is wasted on a format rejected on quality.
- **Bench (RX 6900 XT, greedy 1 seq, ms/step median of 64 @ depth 0 / 8192 / 32768 / 131072 / 250000; pool
  pages for a 4 GiB KV pool):**

  | config | 0 | 8k | 32k | 131k | 250k | pages (MiB) |
  |---|---|---|---|---|---|---|
  | k8v8 | 13.2 | 13.7 | 15.2 | 20.5 | - | 892 (4014) |
  | k6v6 (serve default) | 13.3 | 13.7 | 15.0 | 19.0 | 23.7 | 1159 (4056) |
  | k5v5 | 13.3 | 13.7 | 14.9 | 18.3 | 22.5 | 1359 (4077) |
  | k4v4 | 13.1 | 13.6 | 14.5 | 17.5 | **21.2** | 1638 (4095) |
  | q4_0:q6_0 + t256 | 12.9 | - | - | - | 22.6 | 1359 (4077) |
  | iq4_nl | 13.6 | 14.3 | 16.7 | 23.5 | 31.5 | 1638 (4095) |
  | kvarn6 (auto-t256..1040) | 13.4 | 14.2 | 16.4 | 22.7 | 30.0 | 1210-1225 (3932-3981) |
  | kvarn3 | 13.4 | 14.0 | 15.4 | 20.3 | 26.4 | 2248 (3934) |

  Decode speed follows bytes-read (q4_0 < q5_0 < q6_0 < q8_0 at 250k: 21.2 / 22.5 / 23.7 / -), i.e. the
  loaders are bandwidth-honest; **iq4_nl is the exception: +33 % at 250k** - its code-decode LUT path is
  compute-bound, a format to revisit if it ever becomes a default candidate. KVarN tile reads
  (128-byte contiguous rows, affine-only decode) still cost more than q6_0 at depth - the Sinkhorn-balanced
  tile buys nothing the byte saving pays for.
  Paired A/B, k6v6, same session, L-006 deployed binary -> L-007 build: **d0 12.8 -> 13.1 (+2.3 %),
  8k 13.9 -> 13.8 (-0.7 %), 250k 23.0 -> 23.7 (+3 %)** - the per-key source-compare loader chain costs
  ~2-3 % on the attention kernels; accepted as the price of the suite (serve keeps the L-005 quality).
- **Verdict:** block format suite **ADOPTED** (all 7 formats selectable per (K,V) slot; serve default k6v6
  unchanged - quality and the L-005 numbers reproduce exactly; k4v6+t256 measured as the VRAM-starved option;
  iq4_nl measured slow at depth - documented). bf16 tail ring + seal machinery **ADOPTED as plumbing** (it is
  the KVarN substrate; correctness of every block format verified through the same gates). **KVarN 2..6-bit
  tiles REJECTED** on quality - flat ~0.47 KL plateau 2b..6b at long context, ppl 12.2..13.0 vs golden 7.79;
  the mechanism is min/max range pricing vs RMS balancing (numpy model reproduces it; full analysis in
  kernel-kb `records/2026-11-25_kvarn-tile-balanced-quantizer_deadend01.md`). KVarN stays selectable
  (byte-exact, selftested) but must not combine with speculation (engine refuses; G4).
  Cost of the suite on the shipped default: +2-3 % decode (paired A/B, bench table above); the L-006 binary
  remains the reference until `deploy/install.sh` promotes this build.
- **Why:** the oracle said no twice and yes once. Per-block formats pay nothing measurable for their scale
  regions and read linearly at exactly their bit width (q4_0..q8_0 speed order at 250k: 21.2/22.5/23.7/- ms);
  the tile quantizer's error floor is set by range-over-typical per column, which no second-moment balancing
  can fix on outlier-dominated channels, so more bits change nothing - the same signal the numpy model found
  before the engine run. Depth-250k decode is KV-bandwidth-bound, so the format suite is exactly the lever
  the M7 depth target needs (q4_0 -11 % vs q6_0 at 250k) - once the harness picks the quality budget, the
  knob exists, is gated, and costs 2-3 % to carry.

# L-008 · M7: per-slot KV AutoQuant search; named recipes near-lossless / balanced / compact

- **Date:** 2026-11-25 / 26 (cherry, RX 6900 XT)
- **Change:**
  - Search harness `tools/kv_autoquant.py` (forward -> paired per-position KL / dNLL / top-1 vs a kept
    bf16-KV reference dump, dump deleted after scoring; JSON-lines into `tools/autoquant_results.json`),
    `tools/sweep.sh` (name|kv|rot|tail|tokens|chunk list), `tools/kv_knapsack.py` (byte-knapsack with
    alpha-scaled axis KL), `tools/k2_gate.sh` + `tools/k3_gate.sh`. Held-out corpus
    `/mnt/off/bespoke/g2/heldout.tokens` (2,600 tokens of repo docs/code, outside both tuning corpora).
  - Noise floor measured first: bf16-KV @ chunk 64 vs 32 KL is **exactly 0.000000** - the engine KV is
    prefill-chunk-invariant, so paired KL vs a same-engine bf16-KV reference needs no floor. (The plan's
    chunk-512 dumps are impossible with full logits: `NOUT=64` caps per-batch outputs; all runs use chunk 64.)
  - Uniform screen on long.tokens (KL / top1): q8_0 0.00402 / 97.23 %, q6_0 0.00510 / 96.74 %,
    q5_0 0.00749, q4_1 0.01202, q4_0 0.01603 / 94.66 %, iq4_nl 0.01501 (excluded: +49 % at depth, L-007).
  - 18-axis sensitivity sweep (one slot side at a time, rest bf16). Structure: **the SWA rings and full
    slot 0 dominate** (q4_0: SWA K/V 0.0082/0.0106 vs slot0 0.0049/0.0040, slot1 0.0034/0.0026,
    slot3 0.0007/0.0002 ~free, slots 4-8 between); K slightly > V; KL is strongly sub-additive
    (uniform / axis-sum alpha 0.23-0.37). Gotcha recorded: sweeping mixed cards with the global
    `CHERRY_KV_ROT=1` override re-rounds the bf16 slots (Hadamard before bf16 store) and fabricates a
    flat ~0.003 KL floor - the first 90-run pass was thrown away; auto per-slot rotation is mandatory.
  - Knapsack + on-device coordinate refit (DP solutions were device-dominated; the real Pareto came from
    refit rounds; SWA V must stay >= q5_0). Tail sweep: `CHERRY_KV_TAIL` {0,128,256} byte-identical with
    block formats (tail is KVarN plumbing only) - no tail lever for block recipes.
  - Three named recipes in `KvCfg::from_env` (+ `configs/kv-recipes/*.kv`):
    near-lossless `full=q8_0:q6_0 x8;swa=q8_0:q8_0` (15,360 B/tok),
    balanced `q6_0:q6_0 x3, q5_0:q4_0, q5_0:q5_0, q5_0:q4_0, q5_0:q4_0, q4_1:q4_0;swa=q8_0:q8_0` (11,456),
    compact `q4_0 x8;swa=q5_0:q5_0` (9,216).
- **Gates (K1 KL vs bf16-KV ref, chunk 64; long 3462 / heldout 2600 / short 181 pos):**

  | recipe | bpt | long | heldout | short | (uniform peer) |
  |---|---|---|---|---|---|
  | near-lossless | 15,360 | 0.00426 / 96.85 % | 0.00514 | 0.00527 | k8v8 17,408: 0.00402 / 0.00543 / 0.00505 |
  | balanced | 11,456 | 0.00498 / 96.88 % | 0.00661 | 0.00745 | k6v6 13,312: 0.00510 / 0.00724 / 0.00665 |
  | compact | 9,216 | 0.01090 / 95.00 % | 0.01131 | 0.00970 | k4v4 9,216: 0.01603 / 0.01659 / 0.01341 |

  - K2 spec-check --widths 0,3: **0 mismatches everywhere** (lossless verify holds for all recipes).
    DSpark W=3 acceptance: long steps-256 k6v6 61.9 %, balanced 61.5 % (-0.4 pp, noise), compact 64.4 %
    (+2.5 pp); short steps-64 shows 78.9 vs 92.2 % but on a 64-step sample with different drafted counts
    (57 vs 51) - the 256-step long run is the trustworthy pair, acceptance unchanged.
  - K2 near-lossless: **cannot run spec-check at 16 GiB** - q8_0-class page (4 MiB) x the 1024-page
    drafter floor leaves 0 MiB for the drafter KV window; identical pre-existing behavior for k8v8
    (verified this session). near-lossless remains valid with `--no-draft`.
  - K3 bench-depth (ms/step median 16 @ 250k; pool pages at 4 GiB reserve 768):
    near-lossless 25.2 (1003 p), balanced **22.1** (1310 p), compact **21.2** (1630 p), k6v6 23.4 (1159 p),
    k4v4 21.2 (1638 p). balanced: -5.6 % vs k6v6 at 250k, +13 % pool pages; compact: -9.4 %, +41 %.
  - Final-binary gates with the promoted default (`--kv balanced`): G1 selftest all fixtures 0 mismatches;
    G2 vs golden: short KL 0.00417 / 98.34 % / dNLL +0.0172, long 0.00592 / 96.50 % / +0.0014
    (k6v6 reference: short 0.0052 / 97.8 %) - better than k6v6 on all four; G3 multi-check + decode-check
    bit-identical; G4 state-check park/rollback/fork/source all true; G4 spec-check short + long 0 mismatches.
- **Bench:** see K3 rows above; depth-speed ordering tracks bytes-read exactly (L-007 mechanism).
- **Verdict:** recipes **ADOPTED**, `balanced` **PROMOTED** to the serve default (`main.rs --kv` default,
  `configs/shell-cherry-inkling2.toml` regenerated with `--kv balanced`): beats k6v6 on long KL
  (0.00498 < 0.00510), held-out KL (0.00661 < 0.00724), golden short+long KL, 250k decode (-5.6 %),
  and pool pages (+13 %), with unchanged DSpark acceptance and 0 spec mismatches. compact is the
  VRAM-starved tier (half k6v6's bytes at ~2x its KL, top-1 95 %); near-lossless the quality tier for
  `--no-draft` runs. k8v8/k6v6/... shorthands stay selectable. KVarN: **rejection stands** - with
  Hadamard rotation (`CHERRY_KV_ROT=7`) and the new gauge renorm (`CHERRY_KV_GAUGE=1`, shipped off),
  kvarn6 t256 long KL vs bf16-KV is 0.1046-0.1055 vs 0.1039 plain: no fix moves the tile-pricing plateau
  (kernel-kb `records/2026-11-25_kvarn-tile-balanced-quantizer_deadend01.md` postscript).
- **Why:** the sweep said precision is not uniform across the 8 full slots - slot 0 and the SWA rings
  carry ~the whole error budget, slots 3-8 are nearly free - so the bytes saved by demoting the
  quiet slots buy back more than the two loud slots cost, and the engine already had the per-slot
  plumbing from L-007; promotion is the cheapest depth/VRAM win since the format suite itself.

## L-009 · M7+: training-free sparse attention at depth (KL-gated) - full pipeline built, **REJECTED as default, kept as opt-in toggle**

- **Idea.** At 250k, attention is ~10 ms of the 22.3 ms decode step and ~99.6 % of its read volume
  is the mid region (below the last 1024 positions, above the 256-key sink page), re-read per step by
  all eight full KV slots. `docs/plans/inkling2-sparse-attention.md` (JunkInfer `arXiv 2511.05424`
  evidence) proposed training-free block selection, KL-gated against our own dense run (KL <= 0.0020,
  top-1 >= 98.5 %) with a net wall-clock requirement. L-009 builds the whole pipeline and runs the gate.
- **Pipeline** (new `shaders/sparse.glsl` + `attn_meta|score|topk|bg.comp`; `attn3`/`attn_merge` patched;
  dense path byte-identical when off):
  - `attn_meta` writes per-32-key-block metadata (K mean/var/min/max, V mean, 4 x 8-key centroids) as
    three f16 tables, once per block when the committed frontier first covers it (`sparse_meta_after`
    mirrors `seal_after`; `kv::truncate`/`attach` clamp `meta_end`, so DSpark rollback is safe).
  - `attn_score` (per decode batch, grid 64 x n): A = ln(32)+s·q.mu+s²/2·q².var, A2 mean-only,
    B8 centroid dots, C = Quest bbox `sum_d max(q_d min_d, q_d max_d)` - all in the STORED (rotated)
    basis (q.mu is basis-free; var/bbox stay consistent with the rotated q attn3 dots against).
    Selection score = logsumexp over the 3 query heads (the mask is shared per (slot, kv head)).
  - `attn_topk`: deterministic 10/10/12-bit histogram top-K (ties inclusive), sink page forced,
    IndexCache-style donor row reuse (score one slot, mask all eight).
  - `attn3` `spm`: keys >= kme = (pos+1-1024) & ~31 read exactly, below kme only mask-selected 8-key
    sub-blocks (32-key metadata, 8-key mask granularity), all-zero chunks skip without reading;
    `spm=2` = exact per-block log-mass dump (probes); oracle = host masks + record-live.
    `attn_bg` = mean-V compensation partial (virtual chunk, merge chunks+1, stride widened for n<=8 only).
  - Env: `CHERRY_SPARSE=1` (OFF by default), `_METHOD=a|a2|b8|c|oracle`, `_FRAC` (.25), `_BG`,
    `_DONOR`, `_CTX`, `_MASS`/`_MASKDUMP`/`_MASKS=0`/`_NOMETA` (probes). Host: `sparse-probe` subcommand
    + `tools/sparse_eval.py` + `tools/sparse_screen.sh`.
- **Measured** (RX 6900 XT, balanced KV, deep corpus = repo text 2.3 M tokens; probes 8-16 steps):
  - Concentration (exact mass, pos 12001): mid holds 57 % of mass; within mid, 90 % of mass sits in
    **44.7 %** of blocks (95 % in 57.1 %, 99 % in 77.7 %); per-head top-25 % block share mean 0.764.
    Real but far weaker than the 80-90 %-in-10 % retrieval-heavy streams the literature measures.
  - Oracle (exact-mass top-25 %, sink forced, exact tail): KL vs dense **0.0**, top-1 1.0 - the apply
    machinery (masking, granularity, tail, merge) is exactly right; any KL is estimator error.
  - Method screen at 32k (mean KL / max / top-1): a .25 0.0069/0.043/1.0, a .5 0.0075/0.058/1.0,
    a2 .25 0.0167/0.080/1.0, a2 .5 0.0088/0.095/1.0, b8 .25 0.0078/0.039/1.0, b8 .5 0.0068/0.057/1.0,
    c .25 0.122/0.529/0.75, c .5 **0.0024**/0.020/1.0; at 64k c .5 **8.9e-5**/4.8e-4/1.0. bg makes KL
    worse for A/B8 (0.020/0.026 - estimator bias injected as mass) and neutral for C. Method C's
    "pass" is partly degenerate: at 12k its bbox scores tie in the histogram boundary bin and
    ties-inclusive selection kept 100 % of units (mask dumps at 12k and 64k both 100 % kept) - zero skip, pure overhead; its 64k KL 8.9e-5 is the keep-all reference, not sparse selection.
  - Speed (bench-depth, synthetic, medians of 16): dense 15.0/18.4/22.4 ms at 32k/131k/250k;
    sparse c .5 donor 0 (after vectorizing the score kernel from 38.6 ms scalar-first-cut):
    **17.2/21.6/27.1** - 0.83-0.87x of dense at every depth; sparse also costs 64 pool pages (context -16k).
- **Why it fails.** Two-sided economics, both measured: (1) weak concentration caps the achievable
  skip at ~half the mid reads even with PERFECT selection (the oracle itself); (2) per-step scoring
  reads 512 B of metadata per (slot, kv head, 32-block) - ~16 B/key vs the ~84 B/key K+V it skips at
  50 % - and serialized dispatches add 2-3 ms, so the selector consumes the win before KL margin.
  A cross-step score cache (IndexCache calibration-style amortization) is the only route that could
  flip this; per-step scoring cannot.
- **Bugs caught** (kernel-kb `2026-11-26_sparse-attention-metadata_attempt01` + deadends):
  push u32/u64 shift in attn_meta (GPUVM fault); scratch-aliased m2/m3 while the meta kernel wrote all
  three tables (135 MB silent scratch overrun corrupting decode logits); mass mode pinning spm=2 so
  oracle host masks were silently never applied ("oracle == method A logits" was the tell); scratch
  is not host-mapped in release -> device-slice readback must be guarded (AUX_DEBUG=1 maps it).
- **Verdict:** **REJECTED** - fails the wall-clock gate at every depth (0.83x at best) and every
  non-degenerate estimator misses KL at 32k (best honest arm b8 .5: 0.0068). Kept as the documented
  opt-in ledger toggle (`CHERRY_SPARSE=1`) per the plan; dense stays the default and the sparse-off
  pipeline is byte-identical to L-008 (G1-G4 green on the final binary). Do not re-attempt per-step
  block scoring on this GPU class; revisit only with score reuse across steps.

## L-010 · M8: RAM-resident vision tower (23-block Inkling-2 ViT) - parity achieved, multimodal serve wired

- **Date:** 2026-11-26
- **Change:** the full Inkling-2 vision tower (`mmproj-Inkling-2-Mini-Q8_0.gguf`: patch embed 3x20x20x1024,
  learned 32x32 pos table bilinearly interpolated, 23 blocks of LN-Q8-attention (2D axial RoPE, 16 heads) +
  erf-GELU MLP with per-block layerscales, 2x2 merge, 4096->4096->2304 projector) runs in the cherry engine.
  Weights are repacked once at load into a **pinned-host 344 MiB slab** (Q8 gemm layout, block-strided) and
  streamed to two 32 MiB GPU slots (block i+1 copied while block i computes). Zero extra persistent VRAM:
  all scratch is the existing gu/part/logits-rb buffers (`ensure!` guards at setup; serve boot lines are
  identical to text-only: 1310 pages, VRAM 15740/16368 default env). New shaders `vit_{patch,norm,rope2d,
  attn,ew,merge,unshuffle}.comp` + reuse of the tuned gemm2 pipelines; `engine/src/vision.rs` (packer,
  preprocessor, pipeline); `Batch.img_rows` injects tower rows into `write_tick` instead of the text table
  (token `IMG_TOK = 0xFFFF_FFFF`).
- **Oracle & parity:** `tools/vit_ref.cpp` (pure-f32 ggml, per-stage graphs so dumps survive scheduler reuse)
  is THE parity oracle; mtmd goldens carry FA-f16 noise. Engine vs oracle: cos 1.000000 (1 tok) .. 0.999994
  (256 tok, Q8 accumulation maxabs 1.1e-2 — accepted noise ceiling; per-token min cos 0.959 equals the
  oracle's own 0.962 vs golden). Engine vs goldens sits exactly at that ceiling: cos 0.999843 (40x40),
  0.999239 (320x240), 0.998578 (640x640), 0.998025 (1280x1280, golden-only gate: the oracle pool needs ~31 GB
  touched there). `selftest --filter vision`: 4 golden-cos floors (0.9998/0.9990/0.9984/0.9975) + 2
  preprocessor bit-exactness cases (`engine/tests/vision/`, ~12 MB fixtures; the 9.4 MB 1280x1280 golden is
  the bulk) — 6/6 pass. Debug env surface: `CHERRY_VISION_DEBUG=1 CHERRY_VISION_FILES=DIR
  [CHERRY_VISION_DBUIL=il] [CHERRY_VISION_CHUNKDBG=1]` per-stage f32 dumps, `CHERRY_VISION_STREAM=0`
  (all-blocks-resident path, bit-identical), `CHERRY_VISION_TIME=1`.
- **Timing** (6900 XT, streaming): 101 ms 40x40 (1 tok), 129 ms 320x240 (48), 284 ms 480^2, 443 ms 640^2
  (256), 1711 ms 1280^2 (1024, hard cap). RQ=256 (chunk rows) sized so q+att windows fit the 72 MB gu scratch.
- **Pipeline shape** (bug-driven): stage A per block = stem(il 0) + ln1 + k/v gemms + rope_kv on full-row
  buffers; stage B = per 256-row chunk: ln1 (redo) + q gemm into the chunk-local window + rope_q in place +
  attention (reads roped q from att, writes o back into att) + oproj + residual/layerscale ew. Attention must
  consume a chunk's roped q before the next chunk's gemms reuse the buffer (clobber bug that took 2 sessions
  to find). Rope = ggml NORMAL pairing (adjacent (2j,2j+1) per 32-dim half) - the NeoX guess was wrong
  (kernel-kb deadends).
- **Multimodal serve:** `sdk/serve` accepts inline base64 image parts when the core advertises `vision`
  (`--mmproj`/default-sibling `--no-mmproj` gate; `/models` modalities flag); template renders
  `<|content_image|><|unused_200054|><|end_message|>` per part. Worker: images encode at admission (serial,
  between passes - the encode reuses text scratch), disk-embedding cache `sha256(bytes||max_tokens||mmproj)`
  under `~/.cache/cherry-inkling2/vision/` (hit measured: 1.24 s -> 0.31 s second request), the placeholder
  expands to n_img `IMG_TOK` rows (turn markers shifted), spans `(pos, n, key)` land in `kv::Seq.spans` and the
  prefix-reuse LCP is clamped at any mismatched span (verified: identical image reuses across the span (31
  tokens), different image blocks it (0)). Image jobs never attach speculation. usage/`prompt_tokens` report
  the pre-expansion (placeholder) count; timings report the real prefill length.
- **Bug caught on the way (pre-existing, serve):** the fork branch's resident-slot eviction could park the
  fork source itself (ckpts survive parking, pages do not) -> `pages[0]` OOB panic; eviction now excludes the
  source and `Kv::fork` errors instead of panicking on a parked source.
- **Gates (final binary):** G1 selftest 75+6/75 (kernels + vision); G2 logits vs refs: short KL 0.0041 top-1
  98.34 %, long(3462 pos) KL 0.0059 top-1 96.50 %, no non-finite; G3 multi-check/decode-check bit-identical;
  G4 state-check + spec-check bit-identical; live serve smoke: image descriptions grounded in both fixtures,
  multi-turn history reuse, text-only path unchanged.
- **Verdict:** **ADOPTED** - vision parity at the oracle's noise ceiling, zero extra VRAM, gates green.
  Known edges (accepted): one image <= 1024 merged tokens; images re-rendered/re-sent per request (no
  cross-turn image content hashing beyond the embedding cache); prefix reuse across a span needs identical
  bytes; `--no-mmproj` cores keep rejecting images with the text-only error.

## L-011 · M9: two-level KV residency (detach vs park), RAM KV parking - M9 complete

- **Date:** 2026-11-26
- **Change:** conversations beyond the 2 resident VRAM slots now cost RAM, not re-prefill. `kv.rs` gains
  **two-level residency**: `detach_slot` (rings + conv -> a host *state* slot, KV pages stay in the VRAM pool;
  when a checkpoint covers the sequence's end the state copy is skipped entirely - zero-copy detach) and
  `park`/`unpark` (the sequence's private pages + state -> host *page* slots; pages shared with a live sequence
  stay pinned in VRAM as `PPage::Resident`, never copied - shared prefixes survive parking). `park_detached`
  moves a detached sequence's pages without touching state. Park and unpark are **single submissions**
  (`Engine::copy_pages_state`: every page copy + the state move recorded in one command buffer with one fence,
  grouped per host chunk); the old per-page `copy_pages` is deleted.
  `HostSlots` (host arenas for states and pages) allocate their 256 MiB chunks **on demand** (C1): the boot line
  reads `host: 32 state slots, 4096 pages (192 MiB + 0 MiB allocated on demand)` and RAM grows only with pages
  actually parked; the state arena keeps one eager chunk (detaches cannot fail for RAM). Host page slots dedup
  by pool page id (`hpage_of` + `hrefs` pins): two parked sequences that shared a prefix park it once.
  `park.rs`: `park-check` (G4 stress: detach/reattach plain + zero-copy, ckpt+fork-from-detached, full park /
  unpark / park-from-detached / second park dedup, shared-prefix park with the sibling live - every move's
  decode must stay bit-identical to the solo stream) and `bench-swap` (timed ladder).
  `serve.rs`: `evict_one(Want::Slot|Pages)` ladder (detach < park-detached < park < drop), `reserve_or_park`
  (pool pages on demand while decoding), takeover unpark/detach-attach in `admit`, fork from detached/parked
  sources. All `Kv` page/state moves take `&Engine` (park is legal while the caller holds the engine borrow).
- **Four bugs the live smoke caught (each fixed with a regression case):**
  (a) a park issued while `&Engine` was borrowed could lazily allocate a host chunk from the *engine's* arena
  (`RefCell already borrowed` panic) -> the host arenas live in their own `RefCell` (`Engine::host_arena`) with
  an allocation-only `Gpu` clone (shares device + queues, fresh pipeline cache);
  (b) the spec fast path's `if let Err(..) = reserve_or_park(&e.borrow(), ..)` keeps the shared borrow alive
  through the block (Rust temp lifetime), where `spec_round` takes `borrow_mut` -> `RefCell already borrowed`
  under concurrency -> hoisted the call out of the pattern;
  (c) `Kv::rollback` (now `&Engine`-clean) turned "takeover below the oldest checkpoint" into an error - it must
  reset the slot and start fresh, which is the caller's (`admit`'s) job since only it may hold `&mut Engine`;
  (d) checkpoints starved the state-slot pool under multi-agent churn (24 conversations x up to 3 checkpoints
  ate all 32 slots and the eviction ladder dropped sequences with "no state slot for a park") ->
  `Kv::checkpoint` keeps a headroom of `resident + 1` free slots and skips the checkpoint instead (a takeover
  below the oldest checkpoint then just re-prefills).
- **Measured (6900 XT, `bench-swap`, state 96 MiB):** detach **7.1-7.9 ms** flat (any depth; **0.000 ms**
  zero-copy with an end-of-turn checkpoint), reattach **7.7-8.2 ms**; park (first move, pays lazy chunk
  allocation): 22.1 ms @16k (14.0 GB/s), 80.2 ms @64k (11.6 GB/s), 324.6 ms @128k (5.4 GB/s - the first park of
  a host chunk maps its pages; the same pages after that run at speed); steady-state park is `park-detached`:
  14.3 ms @16k, 57.4 ms @64k, 115.2 ms @128k = **14.3-14.6 GB/s D2H**; unpark (H2D) **13.3 GB/s at every size**
  (23.2 / 69.6 / 131.4 ms). Co-resident sibling logits identical at every depth.
- **mmv7 batched decode: RE-TESTED and ADOPTED as the cherry default** (tuner dense path + grouped MOE;
  `CHERRY_MMV7=0` / `CHERRY_MOE7=0` opt out; CANDIDATES_VERSION 19). The aux1 nondeterminism (L-020/L-021 era)
  does not reproduce here: standalone `mmv7-stress --reps 200` 0/199 differ x all shapes/waves; in-engine
  fresh-process campaign (dense choices 4002/4008 were really selected): `decode-check 48 steps x 4-6 reps` x 7
  processes all identical, `multi-check` x 3 bit-identical (dlogit 0), `mixed-check` x 3 every step 0.00,
  `spec-check widths 0,3` x 4 greedy streams bit-identical (rejected-row max |dlogit| 4.21e-1, *identical every
  run* = reduction order, not nondeterminism), `forward long.t` bit-identical to mmv7-off. Serve boot now warms
  the grouped-MOE buckets with the drafter attached too (old gate skipped it whenever a drafter existed).
  kernel-kb: `records/2026-11-26_mmv7-batched-decode-cherry_attempt01.md` (adopted; gfx803 rejection stands).
- **Gates (final binary, default env, mmv7 ON):** G1 selftest exit 0 (kernels + vision 6/6); G2: the original
  g2 corpora are lost - new-vs-HEAD(c2bc20e) on the 181- and 3462-token heads of `deep32768.tokens`
  (`forward --chunk 64`): 181/181 and 3456/3462 rows bit-identical, mean KL 0.000 top-1 100 % - the 6 differing
  rows are the last partial chunk (v17->v18 candidate-set choice, KL 0.000); mmv7-ON `forward` bit-identical to
  mmv7-OFF. G3: decode-check x 2 fresh processes all reps identical, multi-check true, spec-check PASS.
  G4: state-check 8/8; park-check 12/12. Live serve (`--slots 2`): RSS **12,041 MiB** at boot with the 4096-page
  pool (vs ~24.6 GiB if eagerly allocated), +10 MiB over the n=2/3/4 + 6-agent + reuse rounds (14-15 tok/s
  aggregate at n=2..4, every request 200, ladder logs detach + fork, 0 corruption); 12 x 39k-token storm with
  `--host-pages 2048`: **24/24 200**, parking observed (`parked pages of detached sequence ... to host RAM`),
  16 shared-prefix forks off detached/parked sources, RSS +151 MiB, **zero** non-finite/panic lines.
- **Verdict:** **ADOPTED** - M9 complete: two slots + RAM behind them, ~14 GB/s park / 13.3 GB/s unpark, zero
  corruption across 36 serve conversations and the full gate matrix.
  Known edges (accepted): takeover of an idle sequence that diverges before its oldest checkpoint resets the
  slot and re-prefills (checkpoint headroom can force this under churn); the host pool is a hard cap - beyond
  it the ladder drops the LRU sequence (client re-prefills); parked sequences hold no VRAM, detached ones do.

## L-012 · M10: serve final audit - logprobs, edge guards, the first real speculation round, spec=2 MOE fidelity

- **Date:** 2026-11-26
- **Change:** final audit + polish pass over `src/serve.rs` and `sdk/serve` (plan: stage 12). Full review of
  serve/worker/engine-hot/kv/gpu/tune/vision paths for leaks, panics reachable from HTTP input, and NaN
  comparators: KV bookkeeping clean (every drop/park path releases pages/states/pins; `unpark`'s `alloc_page`
  is guarded by a prior `ensure!`), tune `save()` dirty-gated, no per-request allocs in vision; the only
  `partial_cmp` uses are `SparseProbe`/profile debug sorts (logprob paths use `total_cmp`). What the review
  then found and fixed, with the live smokes that proved each (five serve bugs + one engine bug):
  (a) **the first real speculation round under serve panicked the worker**: `if let (Some(anchor), Some(sp)) =
  (active[0].pending, e.borrow().spec)` keeps the `RefCell` borrow alive for the whole block (edition 2021
  scrutinee temporaries), and `spec_round` takes `borrow_mut` inside it -> `AlreadyBorrowed`. L-006..L-011
  smokes never hit a spec round under serve (repeat prompts never attach spec; the fresh-prompt requests died
  silently, clients just saw the stream end). Fix: hoist `let sp_now = e.borrow().spec;` to its own statement.
  Regression coverage now lives in every fresh-conversation live request (draft counts > 0 in job lines, no panic);
  (b) a worker-thread panic left `Health::Ready` forever, so every later request answered 500 "engine worker
  stopped" - `sdk/serve` `contract::engine()` now wraps the worker call in `catch_unwind` -> `Health::Failed`
  (503 + clear error) instead of a zombie engine;
  (c) `/v1/completions` with an empty `prompt` admitted a job with no prefill row and no pending token - the
  worker spun forever -> 400 at the handler plus a defensive no-progress finish in the worker's idle branch;
  (d) `max_tokens: 0` emitted one token (both endpoints) -> immediate empty response, `finish_reason: length`,
  no engine submit;
  (e) **OpenAI `logprobs` / `top_logprobs` were silently ignored on `/v1/chat/completions` and
  `/v1/completions`** (only llama.cpp `/completion n_probs` worked): `sdk/serve` now records each emitted
  token's distribution pre-sampling (`TokenProbs { chosen, logprob, top }`, chosen logprob recorded exactly so
  a sampled token outside the top-N still reports it), serves the OpenAI shapes - chat non-stream
  `logprobs.content` (+`refusal`), chat stream per-chunk `logprobs` riding the content batching, completions
  `{tokens, token_logprobs, top_logprobs, text_offset}` - tops capped at 20, `logprobs:false` wins,
  `top_logprobs: 0` -> entries with empty top lists, and the llama.cpp backend now reads the exact chosen
  logprob from `n_probs` instead of a -1e9 fallback. The terminating token keeps its distribution (llama.cpp
  semantics). Speculation is off for logprob jobs (the `cands_ok` gate), so verify rows never need probs;
  (f) **engine, spec bit-fidelity**: with the L-011 grouped-MOE default ON, `spec-check --widths 0,3` failed on
  `deep.tokens` and `long.tokens` (2/64 greedy positions, near-tie flips, top-1 margins 0.13/0.04; L-011's run
  had passed - the tuner's nb-dependent vocab-head choice drifts which kernels n=1 vs n=k pick, and only the
  MOE grouped *dispatch* is row-count-sensitive; `CHERRY_MOE7=0` -> bit-identical, `CHERRY_MMV7=0` alone ->
  still fails). Mechanism: `mmv7_moe` sums routed experts in a different order than the per-row `mmv_moe` solo
  path, so verify rows were not bit-identical to the solo step's rows - exactly what `mmv_l` already guards for
  dense (chunk=1/nb=1 when spec==2); the guard just never existed for the MOE visit. Fix: `grouped &&= k.spec != 2`.
  Cost: none - at verify row counts the ungrouped arm is *faster* (W=3 stream 14.1 vs 16.2 ms/step); genuine
  multi-request decode batches keep grouped MOE. kernel-kb:
  `records/2026-11-26_mmv7-moe-spec-verify-exemption_attempt02.md` + deadends line. Gate lesson: multi-check runs
  its microbatches at >= `gemm_min` rows (prefill family) and decode-check compares equal-shape reps - neither
  ever compared an n>=2 *decode-kernel* batch against solo rows; spec-check is the only cross-shape bit gate.
- **Measured (6900 XT, final binary, mmv7/MOE7 default ON, ~1k-context prompts, `CHERRY_SERVE_TIME=1` window
  accounting kept in `serve.rs`):** the L-011 note "14-15 tok/s aggregate at n=2..4" was prefill- and
  harness-dominated (long multi-turn prefills + parking rounds in that smoke), not a scheduler or microbatch
  bottleneck. Steady state: solo decode **74.5-80.2 tok/s** (13.4-13.7 ms/tick, matches `bench-depth`); solo +
  speculation (fresh conversation, W=3): **61.5-80.2 tok/s** text-dependent (accept 40-51 %, spec-check stream
  70.9 tok/s); two-row batched decode tick **21.3-23.2 ms** = **86-94 tok/s aggregate** (only **+16-26 %** over
  solo: on this card the batched GEMM families save far less bandwidth than solo steps' launch+overhead share,
  so batching is weak but never harmful); wall aggregates incl. interleaved prefill (870-880 t/s solo,
  425-496 t/s behind decode at 256 rows/tick): n=1 48.0, n=2 50.0, n=3 47.8, n=4 48.9 tok/s. `bench-depth
  --seqs 2` is NOT a microbatched timing (24.8 ms = two sequential solo steps) - don't read batch numbers off it.
- **Gates (final binary, pinned env, mmv7/MOE7 ON, all exit 0):** G1 selftest + `selftest --filter vision` 6/6;
  G3 `multi-check --len 64 --chunk 16` (3 corpora; every microbatch bit-identical, max |dlogit| 0.000e0 - the
  default `--chunk 32` x 3 files exceeds the NOUT=64 scratch, a harness invocation limit, not the engine),
  `decode-check` x 2 fresh processes all reps identical; G4 `state-check` + `park-check` 12/12;
  `spec-check --prompt 300 --steps 64 --widths 0,3` on `long` **and** `deep`: 0 mismatches, greedy streams
  bit-identical (was 2/64 on `deep` pre-fix). `cargo test -p bespoke-sdk-serve` 18/18. Live final-binary smoke:
  fresh-conversation solo request drafts/accepts (draft 175 accept 90, 80.2 tok/s), n=2/3/4 ladders clean,
  stream cancellation mid-SSE clean, logprobs shapes/counts/mass verified on chat + stream + completions +
  llama.cpp backend, `--no-draft` boots with **1310** KV pages (vs 1088 with the drafter).
- **Verdict:** **ADOPTED** - serve is audited clean; 6 bugs fixed with the first live coverage of the spec round
  itself; OpenAI logprobs across both endpoints + streaming; throughput answer for L-011 on record.
  Known edges (accepted): `/v1/completions` has no streaming endpoint (chat streams; llama.cpp backend
  passthrough unchanged); array-valued `prompt` on `/v1/completions` is a 400 by design (single-user scope);
  logprob jobs never speculative (`cands_ok`); KV pages 1088 with drafter / 1310 with `--no-draft` (see serve boot line).

## L-013 · M11: end-to-end production-readiness stress of the deployed stack - `response_format` grammar envelope fixed, /v1/models modality advertisement, 54/54 E2E checks green

- **Date:** 2026-11-26
- **Change:** the production readiness gate (plan: stage 13). A reusable harness lands at
  `cores/cherry-inkling2-vulkan/tools/e2e_stress.py` (stdlib only, PASS/FAIL + metrics per check):
  ten live-HTTP categories against the deployed bundle (shell :8088 + core :8098, `deploy/install.sh`
  binary, fresh restart, core boot triggered by the suite's first request) - health/boot invariants,
  live speculation, reasoning effort, tools & grammar, streaming/logprobs/stop/edge cases, client-
  disconnect safety, prefix-cache reuse & forks, vision E2E, a 6-agent concurrency storm over the
  resident slots, and the sustained VRAM/RSS/log audit. What it found and what got fixed:
  (a) **`response_format` (json_object / json_schema) and forced `tool_choice` returned EMPTY replies on
  Inkling** - the grammar masked raw JSON, but `parse::feed_inkling` discards everything outside the
  content-marker envelope, so the constrained tokens went into neither `content` nor
  `reasoning_content` (finish=stop, tokens billed, nothing visible; the path was never live-tested
  before - auto tool-calls work unconstrained so nothing pointed at it). Fix: `SpecialToks` gains
  `InklingToks` (content_text / invoke_tool_json / end_message ids, detected from tokenizer.json
  added_tokens) and `grammar()` emits the envelope - `json_msg: content_text %json(schema) end_message`
  and forced calls `invoke_tool %json({"name":enum,"args":<schema>}) end_message` (consecutive
  envelopes for parallel). Regression: unit test `inkling_grammars_carry_the_envelope` + live checks
  (json_object, json_schema, forced call with `{"city":"Berlin","units":"celsius"}`);
  (b) `/v1/models` now advertises the modality set on both core and shell (vLLM-style
  `supported_modalities` + `modalities:{vision,audio}`, shell passthrough from the core's capabilities) -
  the plan's production inventory criterion, previously only reachable via /capabilities and /props.
  Everything else held; three suite failures on the first full pass were the SUITE's misassumptions, now
  encoded with the behavior they document: `reasoning_effort: "none"` renders effort level 0 but the
  model still opens a short thinking block (never leaked into content - the split held); a follow-up
  turn that replays history WITHOUT the previous reasoning (what the Inkling template renders) diverges
  before the oldest end-of-turn checkpoint, so the takeover edge re-prefills and speculation re-attaches
  (L-011/L-012 accepted); `/v1/completions` has no streaming endpoint by design (L-012) - streaming
  logprobs are covered on chat + stream + the llama.cpp `/completion` n_probs path unchanged.
- **Measured (6900 XT, deployed binary, default env, 54 checks 0 failures, suite wall 246 s):** cold
  boot (cold page cache) 46.8 s / warm 10.5 s to first 200. Boot invariants exact: `[serve] 1088 KV
  pages (278528 tokens), 2 slots, host: 32 state slots, 4096 pages (192 MiB + 0 MiB allocated on
  demand)`, recipe `s0:q6_0/q6_0,s3..s7 nibbles,swa:q8_0/q8_0,tail0`, mmproj 344 MiB pinned host /
  0 VRAM, boot VRAM 15829/16368 MiB (539 free; engine keeps max(CHERRY_RESERVE_MIB=768, desktop_at_boot
  +256) by its own accounting - sysfs shows 519-548 free with the desktop at ~1 GiB). Speculation on a
  fresh conversation: draft 259 accept 167 = 64 %, 92.3 tok/s; vision/forked jobs never speculate.
  Reasoning low/medium/high separate cleanly (stream: 1146 chunks, reasoning deltas then content,
  [DONE], usage). Streaming SSE 129 chunks + usage at include_usage; logprobs exact on chat non-stream/
  stream and `/v1/completions` (finite <= 0, tops <= 3); stop sequences clean; `max_tokens: 0` -> empty +
  length; empty `/v1/completions` prompt -> 400, engine Ready. Two streams aborted mid-SSE: follow-up 200
  in 0.5 s, RSS delta 0, no panic. Prefix cache: 2k-token shared prompt reused 1972/2001 tokens (prefill
  3.9 s -> 2.0 s wall), forked branch 1987 reused, both answers coherent and distinct. Vision: red/blue
  and green/yellow PNGs described correctly, repeat hit the sha256 embedding cache, a swapped image with
  the same text answered the NEW image (no cross-span reuse), 2-image turn coherent. Storm: 6 agents x 2
  turns (~4.2k-token prompts, 4 shared-prefix + 2 unique) - 12/12 x 200 in 126 s, RSS +8 MiB, zero
  non-finite/panic lines. End state: both health Ready, VRAM +26 MiB vs boot, RSS 10.3 GiB, core log
  clean end-to-end.
- **Gates (final binary, pinned env CHERRY_KV=balanced + CHERRY_RESERVE_MIB=768, all exit 0):** G1
  selftest + `selftest --filter vision`; G2 forward bit-identical across fresh processes (short corpus,
  chunk 64); G3 decode-check x 2 fresh processes all reps identical, multi-check (3 corpora, len 64
  chunk 16) max |dlogit| 0.000e0, spec-check widths 0,3 on long AND deep: greedy streams bit-identical,
  0 mismatches; G4 state-check bit-identical + park-check 12/12; `cargo test -p bespoke-sdk-serve`
  19/19 (new envelope test included). Gate-harness note: spec-check must run with `CHERRY_KV=balanced` -
  the default recipe's fatter page layout cannot fit the 1024-page pool floor + drafter in the reserve.
- **Verdict:** **ADOPTED** - the deployed bundle is production-verified end to end: every advertised
  feature works through the live shell path, concurrency and cancellation are safe, budgets hold.
  Known edges (confirmed live, accepted): idle-sequence takeover that diverges before its oldest
  checkpoint re-prefills (common for history replays since the template drops reasoning from history -
  speculation then correctly re-attaches to the fresh job); the 32-slot host state pool is the hard
  resident-host capacity - once conversations + checkpoints fill it the eviction ladder falls to LRU
  drops (observed in the storm: detach tier starved, drops did their job, 12/12 OK); RAM park needs
  page pressure beyond the deployed traffic shape (covered by park-check).

## L-014 · M12: multi-turn speculation - prefix-cache resume (hot + host-RAM drafter snapshots), two conv-state corruption bugs fixed, checkpoint/state-slot starvation fix
- **Change:** speculation used to attach only to FRESH sequences: every prefix-reused turn (continuation,
  takeover-rollback, fork, interleave return) decoded plain. The serve attach gate (`fed == reused`, solo,
  cands-clean, image-free) now resumes on the reused prefix through three paths: **hot** (zero DMA - the
  drafter's VRAM state still holds exactly this sequence at the reuse depth, `Engine::drafter_state() ==
  (seq, reused)`), **end-of-turn snapshot** (`Kv::dsnap_at` - host-RAM copy taken by `finish_done` when the
  drafter caught up with the sequence, or carried by a checkpoint when it did), and **fresh** (unchanged);
  no snapshot at the reuse depth => plain decode (graceful fallback). Snapshot core (engine.rs):
  `DraftSnap{pos, Rc<Vec<u8>>}` over the drafter's committed KV only (per layer: swa rings full, linear
  planes `[0, pos)`; taps/f_rnn/chain deliberately NOT snapshotted - the first spec=1 prefill row after a
  resume refreshes them), `drafter_snap`/`drafter_restore` via a grow-only host staging arena, budgets
  `CHERRY_DSNAP_MAX_MIB=128` per snapshot + `CHERRY_DSNAP_TOTAL_MIB=1024` total (LRU-idle prune);
  `Ckpt.dsnap` / `Seq.dsnap_end` carry them, `fork` inherits. `spec_attach(res, dlen, w, frow, tag)`
  records the owning sequence (`dseq`/`ddlen` bookkeeping mirrors every commit path). `finish_done` now
  detaches at job end (the rewind flush must land while the slot is still owned) and saves the end-of-turn
  snapshot. Part B: `Kv::prune_ckpt_for_state` - when the host state-slot pool is exhausted, the eviction
  ladder now drops the oldest intermediate checkpoint of an LRU idle sequence (a checkpoint's state slot
  otherwise starved `states` forever). New gate `spec-mt` (main.rs + the real `serve::worker`): 6 scripted
  turns - A1 fresh, A2 hot continuation, B1 second conversation (steals the drafter), A3 end-of-turn
  snapshot restore, A4 fork-after-takeover-rollback (checkpoint-carried snapshot), B2 interleave-return
  snapshot restore - run plain then speculated, all streams must be bit-identical, reused > 0 on every
  follow-up. Two real bugs found by it, both conv state, both pre-existing:
  (a) **conv_rewind restored the conv state of EVERY resident slot** from `conv_hist`: a slot whose last
  verify batch was a different (older, half-rejected) turn got restored with THIS batch's keep row - an
  idle sequence's conv state silently rewound to another sequence's mid-batch state. Fix: the kernel only
  touches the attached slot (`ctl` word 7 = `spec.res`, `dspark::SPEC_SLOT`);
  (b) **the poisoned last token**: a partially accepted verify batch leaves the conv state holding the
  rejected rows until the next spec pass applies the pending rewind - and the only mid-turn plain ticks
  are the room==1 last-token fallthroughs, which fed that token with the rejected rows still in its conv
  taps. Its K/V stayed in the pool un-recomputed (nothing re-feeds the last token), so the NEXT turn,
  reusing the prefix, attended over the poisoned vector and diverged from plain decode at the first
  near-tie (B2: 10/48, generated position 38 - top-2 dumps showed the winner swapping at a 0.11 logit gap,
  and the delta grew 0.012 -> 0.2 along the conv recurrence). Invisible to every single-turn gate (only
  prefix REUSE reads the tail). Fix: `Engine::spec_flush_rewind` - the worker applies the pending rewind
  before any plain tick. No perf cost: spec-check W=3 unchanged at 14.2 ms/step.
- **Measured (6900 XT, pinned env):** boot `[serve] 1088 KV pages ...` + `drafter KV: 1 linear layer(s) x
  131072 positions (272 MiB), rings 4 MiB` unchanged. spec-check long AND deep (prompt 300, steps 64,
  widths 0,3): W=0 13.2 ms/step; W=3 14.2 ms/step (70.4 t/s), 40.2 % accepted, 0 mismatches, max |dlogit|
  0.00e0, accept-len [9,11,3,6]. spec-mt long AND deep (width 3, 48 steps/turn), all six turns 0
  mismatches: A1 fresh 39.1 % / A2 hot 33.3 % (reused 347/388) / B1 fresh 24.1 % / A3 snapshot 39.7 %
  (435/476) / A4 fork+checkpoint-snapshot 42.6 % (388/452) / B2 interleave snapshot 45.8 % (347/388) -
  resumed turns accept at or above the run's own fresh-attach rate: the drafter state after a restore is
  genuinely aligned. Gate-harness note: the plan's flat "> 50 %" acceptance reflects live chat traffic
  (L-013: 64 %); corpus-continuation acceptance is corpus-bound (fresh attach on long.tokens = 39-40 %),
  so spec-mt asserts `>= 70 % of this run's fresh-attach acceptance` (17 % here) - an alignment criterion,
  not a corpus lottery; the > 50 % bar lives on the live :8088 gate. Diagnostic lesson (why B2 hid for a
  stage): greedy near-ties on digit runs flip at ~0.1 logits - any state perturbation, however tiny, is a
  stream divergence once a near-tie is downstream.
- **Gates (final binary, CHERRY_KV=balanced CHERRY_KV_TAIL=0 CHERRY_RESERVE_MIB=768, all exit 0):**
  selftest + `selftest --filter vision` 6/6; forward/decode determinism: decode-check x 2 fresh processes
  identical; multi-check (short/long/deep, len 64 chunk 16) max |dlogit| 0.000e0; spec-check widths 0,3 on
  long AND deep bit-identical (above); **spec-mt long AND deep PASS**; state-check bit-identical;
  park-check 12/12 incl. park-from-detached + shared-prefix pinning; `cargo test -p bespoke-sdk-serve`
  19/19.
- **Verdict:** **ADOPTED** - multi-turn conversations now speculate on every cached turn, and the two conv
  bugs it found are the first bit-exactness-affecting speculation defects caught in production paths (the
  poisoned-tail one silently corrupted EVERY partially-accepted turn's reuse since L-006). Known edges:
  a mid-generation detach saves no drafter snapshot (a plain-decoded gap makes the state non-reusable -
  plain fallback); snapshots only at reuse depths the checkpoints/end-of-turn markers actually cover.

## L-015 · M13: vision encode latency - GEMM occupancy (full-row residency), single-chunk attention, pipelined weight stream, bit-exact fast preproc, zero-cost embedding cache key
- **Change:** profiled a full image encode (new `CHERRY_VISION_TIME=1|2|3` breakdown in `vision.rs encode`:
  phase totals; =2 fences the per-block A(ln1+KV+rope) / B(Q+attn+O+res) / C(MLP) stages so GPU-side stage
  costs become measurable; =3 adds a fenced raw host->device block-copy bench; serve-side `[vtime]` lines in
  `serve.rs image_embedding`: hash / decode / encode / cache). Three real bottlenecks, all fixed, plus two
  smaller ones:
  1. **GEMM occupancy (the big one).** The ViT GEMMs run M = output-feature side; with the old RQ=256
     row-chunking every 1024-feature GEMM (K/V/Q/O/down) dispatched 8 x 2 = 16 workgroups on an 80-CU card.
     `cur | k | v | x` are now fully resident in gu ([np_max+1][1024] = 16 MiB each), and `q` doubles as the
     attention output (the text engine's att = q alias) carved from the MoE `act` scratch (idle while vision
     runs, 36 MiB: q | mid[RQ=1024]) - so stem-exit ln1, K/V/Q/O GEMMs + rope run over ALL rows at once
     (8 x 32 = 256 WG), and the MLP chunk grew 256 -> 1024 rows. Stage A 258 -> 93 ms, C 540 -> 245 ms
     (1280x1280). The ln1 re-computation stage B used to do per chunk is gone (x is kept from stage A).
  2. **Attention key-chunk split.** At the token cap the old CK = 4096 spec split np_max+1 = 4097 rows into
     a full + a 1-key chunk: double the attention WGs for one extra key, plus the oa/om planes and the
     vit_merge pass. The attn pipe is now built with CK = np_max + 1 (single chunk at every size, output
     written in place over the roped Q). Only the 4097-row image's numerics change at all (one online softmax
     instead of two merged - and its golden cos came out identical to 6 digits: 0.998025).
  3. **The weight stream never overlapped compute.** The block-copy fences reused ONE `ft` handle, so the
     host-side wait at the top of each block waited for the copy submitted ONE ROUND TOO LATE (block il+1's,
     just started) instead of block il's (landed long ago): the profile streamwait measured the full 39 ms
     stream on every image. The copy fences now ping-pong by slot parity (`ft2[slot]`); in pipeline mode the
     host-side loop wait left is pure compute-fence pacing (the GPU runs the queue dry - normal for a
     one-deep pipeline), the +39 ms copy serialization is gone from every size.
  4. **serve re-hashed the 330 MiB mmproj per image per request** (`mmproj_hash` read the whole file and
     ran sha256 on EVERY image_embedding call, cache hit or not). The key now uses `Engine::vision_mmproj_hash`
     - the hex sha256 already computed once in `Mmproj::open`. Same key bytes, same cache files; the per-image
     key-hash cost is now ~0 (330 MiB read + sha gone from both the cold and the warm serve path).
  5. **CPU preproc** (47 ms @1080p): the f32 intermediate + channel-outer bilinear that recomputed the x tap
     tables per channel is replaced by one fused u8 -> bilinear -> normalize pass with hoisted per-axis tap
     tables. Bit-identical (same tap values, same mul/add chain, same order - the two preproc goldens are
     still 0/4800 and 0/230400 bit-mismatch); 1080p preproc 46.7 -> 14.4 ms.
- **Measured (6900 XT, pinned env; headline = pipeline mode `CHERRY_VISION_TIME=1`, encode totals; PNG
  decode separate; before = HEAD binary, after = this change; the fenced-stage rows are sync-profile mode
  only - stage fences add ~100 ms/image and the totals for the before binary were taken with the same
  instrumentation, same mode):**
  | image | decode b -> a | preproc b -> a | fenced GPU A/B/C b -> a | encode total b -> a |
  |---|---|---|---|---|
  | 320x240  (48 tok)   | 1.8 -> 1.3 ms | 0.5 -> 0.2 ms | 37.6/37.8/62.3 -> 44.2/34.2/54.5 | 110.8 -> **100.4 ms** (1.10x) |
  | 640x640  (256 tok)  | 8.2 -> 7.7 ms | 2.9 -> 1.1 ms | 85.7/108.7/162.9 -> 51.7/63.7/104.3 | 353.2 -> **171.6 ms** (2.06x) |
  | 1280x1280 (1024 tok)| 27.8 -> 30 ms | 7.9 -> 5.3 ms | 258.0/606.3/540.0 -> 93.2/359.7/245.1 | 1407.9 -> **696.8 ms** (2.02x) |
  | 1920x1080 (1008 tok)| 36.8 -> 36 ms | 46.7 -> 14.4 ms | 247.3/573.6/517.4 -> 91.9/353.1/225.9 | 1390.8 -> **680.5 ms** (2.04x) |
  Raw weight stream: 23 x 13.4 MiB in 37 ms (8.3 GiB/s) - never the bottleneck, but the old single reused
  copy fence paid it fully serialized (per-iteration streamwait measured the whole stream). The dominant
  cost is now single-chunk fp32 attention (~300 ms of stage B @1280x1280); a bigger query tile / packed-QK
  rewrite is the obvious next lever, deliberately NOT done here. The small image barely moves: at 193 token
  rows occupancy was never the limit (the wins are the 256+-token sizes).
- **Gates (final binary, CHERRY_KV=balanced CHERRY_KV_TAIL=0 CHERRY_RESERVE_MIB=768, all exit 0):**
  `selftest --filter vision` 6/6 - golden cos 0.999843 / 0.999239 / 0.998578 / 0.998025 (identical to L-010's
  values, floors 0.9998/0.9990/0.9984/0.9975), preproc 0 bit-mismatch both cases; G1 selftest full exit 0;
  multi-check (short/long/deep32768, len 64 chunk 16) bit-identical max |dlogit| 0.000e0; decode-check x 2
  fresh processes identical; state-check bit-identical; park-check 12/12; spec-check widths 0,3 on long AND
  deep bit-identical (0 mismatches, max |dlogit| 0.00e0); spec-mt long AND deep all six turns PASS.
  Boot lines unchanged: 1088 KV pages with drafter, vision scratch still carved entirely from gu / act / part /
  logits-readback (no new allocation; 0 MiB persistent VRAM between images).
- **Live (:8088, bespoke-shell, JPEG shots 72/316 KiB, max_tokens=1, run1 = vision-cache MISS / run2 = HIT;
  server [vtime] lines: hash 0.0-0.2 ms, cache HIT read 0.3-2.4 ms, 1080p encode 681-694 ms):**
  640x640: MISS 1.52 -> **0.60 s**, HIT 0.72 -> **0.42 s**; 1920x1080: MISS 2.96 -> **1.73 s**, HIT 1.38 ->
  **1.04 s** (the warm path is now pure re-prefill of the image rows: prefix reuse clamps at the image span,
  so a repeated image still re-prefills its 1008 rows at ~950 t/s - prefill, not vision, is the hit-path floor).
- **Verdict:** **ADOPTED** - up to 2x on big images, the per-request 330 MiB mmproj hash is gone, and the
  whole vision path stays bit-for-bit at the L-010 parity ceiling (all four golden cos values unchanged).

## L-016 · graft: `intuit/Inkling-2-Mini-dspark` drafter head-to-head vs stock DSpark - intuit ADOPTED as the live drafter
- **Change:** downloaded `intuit/Inkling-2-Mini-dspark` (HF, instruction/finance-tuned DSpark, trained 3 epochs
  on open-perfectblend + finance with Inkling-2-Mini-regenerated responses), converted it with the new
  `engine/tools/todspark_gguf.py` to the exact stock drafter GGUF (`dspark-Inkling-2-Mini-intuit-Q8_0.gguf`,
  390 MiB): same 54 tensors, same dtypes (backbone q8_0, chain-head trio markov_w1/joint_proj/dspark_hidden_out
  raw BF16, norms/fuse f32), same dims convention (GGUF `[in, out]`, q8_0 rows out-contiguous - the L-006 6B
  dim-order lesson re-applied), same `dflash.*` metadata (target_layers [5,23,41,48], SWA [T,F,T], block 8,
  rank 256). No Rust change; `dspark.rs` loads it unmodified. Stock GGUF + CLI defaults untouched; the live
  bundle selects the drafter via `--draft <intuit> --draft-max 3` in `shell-cherry-inkling2.toml`.
- **Correctness (intuit drafter, deployed binary, pinned env):** `spec-check` on `long.tokens` (300), `deep`
  (~12k depth) and `deep131072.tokens` (head AND 130992-prompt full depth) at **widths 0,3,5,7: 0 mismatches,
  max |dlogit| 0.00e0, greedy streams bit-identical**; `spec-mt` long AND deep131072: all six conv scenarios
  (fresh / hot / snapshot / fork-ckpt / interleave) bit-identical, resumed acceptance >= fresh rate. Boot
  lines unchanged: **1088 KV pages**, `drafter KV: 1 linear x 131072 positions (272 MiB)`, 768 MiB reserve.
- **A/B offline (spec-check ms/step, accept %; mean of 2-3 reps; deep = deep.tokens @12k):**

  | corpus          | W | stock             | intuit            |
  |-----------------|---|-------------------|-------------------|
  | long(300)       | 3 | **14.2 / 40.2 %** | 15.2 / 38.7 %     |
  | long(300)       | 5 | **17.5 / 29.2 %** | 19.4 / 27.6 %     |
  | long(300)       | 7 | **20.7 / 22.3 %** | 23.9 / 19.7 %     |
  | deep(12k)       | 3 | **14.5 / 45.2 %** | 15.1 / 41.4 %     |
  | deep(12k)       | 5 | **20.0 / 27.1 %** | 20.1 / 26.4 %     |
  | deep(12k)       | 7 | **24.7 / 19.4 %** | 24.8 / 18.9 %     |
  | deep131072@131k | 3 | **18.1 / 63.6 %** | 22.3 / 49.4 %     |
  | deep131072@131k | 5 | **21.4 / 47.4 %** | 28.3 / 34.4 %     |
  | deep131072@131k | 7 | **25.5 / 36.5 %** | 35.1 / 24.6 %     |

  W=0 baseline identical for both (no drafter in the path): 13.2-14.0 ms/step.
- **A/B live (:8088 bespoke-shell, greedy `temperature=0`, 256 tok, 4 domains x fresh Turn 1 + cached Turn 2
  ("condense" follow-up), 2 rounds per spec arm, 13 service restarts; wall tok/s incl. shell + prefill; the
  W=3 code row = the current deployment):**

  | arm (accept draft_acc/draft_n) | T1 code/math/prose/json tok/s | T1 mean* | T2 code/math/prose/json tok/s | T2 mean |
  |--------------------------------|-------------------------------|----------|-------------------------------|---------|
  | none (W=0)                     | 19.5 / 65.6 / 65.8 / 64.5     | 65.6     | 68.1 / 68.4 / 67.7 / 67.5     | 67.9    |
  | stock W=3 (54.9 %)             | 18.2 / 82.6 / 58.4 / 63.7     | 63.7     | 82.1 / 89.3 / 64.4 / 70.2     | 76.1    |
  | **intuit W=3 (61.7 %)**        | 16.3 / 85.5 / 65.3 / 69.5     | **69.5** | 87.0 / 95.3 / 68.2 / 71.7     | **79.3**|
  | stock W=5 (40.5 %)             | 17.9 / 73.5 / 46.5 / 53.8     | 53.8     | 80.2 / 84.9 / 51.8 / 58.2     | 69.2    |
  | intuit W=5 (47.7 %)            | 18.2 / 85.3 / 54.5 / 59.5     | 59.5     | 82.3 / 98.3 / 56.3 / 59.4     | 70.8    |
  | stock W=7 (31.8 %)             | 18.1 / 72.8 / 38.7 / 45.6     | 45.6     | 74.0 / 78.2 / 44.0 / 51.1     | 62.5    |
  | intuit W=7 (37.8 %)            | 18.0 / 82.3 / 46.4 / 51.0     | 51.0     | 76.4 / 95.9 / 47.8 / 50.4     | 63.4    |

  *T1 mean excludes the post-boot first request (cold tune/prefill outlier, all arms ~14 s wall).
  Sanity: all 8 (domain,turn) outputs are byte-identical across all 13 arm runs (W=0 == stock == intuit,
  greedy lossless) and both rounds.
- **Read:** the workload decides, not the engine. The corpora are document continuation - exactly the
  distribution the stock drafter is tied to - and stock wins there (long W=3: 40.2 vs 38.7 % accept).
  The deployed workload is instruction chat: intuit wins every live cell at W=3 (T1 +9.1 %, T2 +4.2 % vs
  stock; +5.9 %/+16.8 % vs W=0), and stock W=3 is slower than plain decode on prose (58.4 vs 65.8 t/s)
  where intuit still wins (65.3). Width: W=3 dominates W=5/W=7 for both drafters on every live domain
  (acceptance gain never repays 4/6 extra chain-head vocab mat-vecs); the live gate's > 50 % acceptance
  bar (L-014) is met by intuit at W=3 (61.7 %), stock clears it too (54.9 %) but with less margin.
  Depth note: at 131k the W=0 baseline itself is 18.1 ms/step (vs 13.2-14.0 shallow) and the drafter's
  own full-depth linear-plane attention eats most of the win - speculation roughly breaks even at 131k
  for both drafters; the live corpus depths (<= 12k) are where it pays.
- **Gates (deployed binary, CHERRY_KV=balanced CHERRY_KV_TAIL=0 CHERRY_RESERVE_MIB=768, all exit 0):**
  selftest incl. 4 golden-vision cos floors + 2 preproc bit-exact; selftest --filter vision 6/6; decode-check
  x 2 fresh processes all reps identical; multi-check (short/long/deep32768, len 64 chunk 16) max |dlogit|
  0.000e0; state-check 8/8 bit-identical; park-check all moves bit-identical (ctx 2048 + 16384);
  spec-check intuit on long + deep131072-head widths 0,3,5,7 and deep131072@130992 widths 0,3,5,7:
  0 mismatches, max |dlogit| 0.00e0; spec-mt intuit long + deep131072 all six turns PASS. Boot: 1088 KV
  pages, drafter KV 1 linear x 131072 (272 MiB) + rings 4 MiB, VRAM 16025/16368 (768 MiB reserve) unchanged.
- **Verdict:** **ADOPTED** - `intuit/Inkling-2-Mini-dspark` at **W=3** is the live bundle drafter
  (`--draft <intuit> --draft-max 3` in `shell-cherry-inkling2.toml`): bit-exact everywhere, +9.1 % fresh /
  +4.2 % cached wall tok/s over the stock drafter on realistic chat, acceptance margin above the live gate's
  50 % bar. Stock remains the `--draft` CLI default and the offline-corpus winner (document continuation is
  its home distribution); nothing was deleted, the toggle is the path. kernel-kb
  `records/2026-11-26_dspark-intuit-drafter-ab_attempt01`.

## L-017 · trained QSA indexer attention opt-in + host-RAM KV pool (Stage 17) - opt-in for deep contexts, dense default untouched
- **Change:** opt-in QSA (`--qsa <indexer.bin>` / `CHERRY_QSA=1`, budget `CHERRY_QSA_K` blocks, default 512,
  local 64, sink 4): the 8 trained indexers (layers 5,11..47, QSAW->QSAT v2 repack via
  `engine/tools/qsa_transpose.py` - `wk` transposed in-place, `wq` row-major) score 256-key blocks per step
  through six new shaders (`qsa_k/qsa_q/qsa_score/qsa_sel/qsa_mask` + the attn3 QGRAN=2 mask path, spec const
  6): KB block keys ride a 16-slot KT tail (`QSA_TAIL=16`, proof in `qsa.rs`: T > 2W-1 for W <= 8) so a decode
  step recomputes only the frontier block; `qsa_q` projects the query, score relu-gates (per-(row,head) RMS
  folded into `w_head`, legal since relu is positively homogeneous), sel histogram-top-K writes a 4-key-
  granularity mask read by attn3 (sink + local-64 + top-K). `CHERRY_SPARSE` and QSA are mutually exclusive
  (asserted). **Phase B:** `qsa_ram_evict(pages_copy, pages_total)` moves the whole KV pool to ONE pinned
  `Place::Host` arena (one batched D2H, replays dropped, dense passes over a host pool refused), decode
  continues reading the same bf16 pages over PCIe under the QSA mask; `MAXPAGES` 1024->2048 (512k tokens
  addressable); the `Place::Host` arena is exempted from the 4 GiB single-allocation guard (host budget, not
  card budget). Dense default path: no shader file changed (attn2/kv/common byte-identical), QSA gated by
  `qsa_enabled()`.
- **Correctness (post-fix kernels + QSAT file):** raw `qi` dumps bit-exact vs numpy (L7 0.0; L0 dump mismatch is
  the known pre-existing nrm-artifact), `kc` blocks match reference to f16 quant (0.0019); `cargo test -p
  bespoke-cherry-inkling2 --lib qsa` green (QSAT v2 header). KL vs dense (teacher-forced): 131k top-1 **1.000**
  at K 256/512/1024 (med KL 0.015/0.013/0.007), 32k top-1 0.938 med 0.062 (chain slightly outweighs read savings
  at that depth). Host-pool 131k decode: top-1 1.000, med KL 0.020.
- **Decode ms/step (steps 12/16 warm 4, `--chunk 512`, pinned env, service stopped; `g2/deep{32768,131072}`):**

  | depth | dense | qsa K=256 | qsa K=512 | qsa K=1024 | qsa host-pool (K=512) |
  |-------|------:|----------:|----------:|-----------:|----------------------:|
  | 32k   | 14.35 | -         | 15.67     | -          | -                     |
  | 131k  | 18.37 | 16.85     | 16.93     | 17.01      | 19.22                 |
  | 256k  | n/a   | -         | -         | -          | 20.45 (`bench-ram`)   |
  | 512k  | n/a   | -         | -         | -          | 21.41 (`bench-ram`)   |

  **QSA decode is strictly faster than dense from ~64k depth**; host pool costs ~ +2.3 ms PCIe at 131k and is
  the only path past the ~310k-token VRAM pool (512k = 6.1 GiB pinned; a 24 GiB pinned budget ~ 2.1M tokens).
  **v1 honesty:** eviction does NOT free the VRAM pool buffer; production park/spec over a host pool is v2.
- **Read:** the first chain build was +14 ms/step over dense (single-workgroup `qsa_q` GEMV = 13.36 ms/step of
  pure wave latency; `qsa_k` reading wq rows lane-strided) - fixed by parallel GEMV (grid (8,1,1), quad folded
  by two shuffles, raw qi) + in-dim-major dword loads off the transposed `wk`: chain ~1.9 ms/step, net win only
  where attention reads dominate. Budget K is nearly free in speed (+0.16 ms K 256->1024) and buys KL: pick
  1024 at depth. Two hard-won engine facts: (1) a `uint64_t` buffer_reference table read inside `kv.glsl`
  faults/wedges the RADV compute ring on EVERY including kernel (bisected, reboot-grade) - host placement works
  only as one contiguous arena whose base is a normal device address; (2) **pre-existing** dense *prefill* ring
  wedge at prompt >= 160k (10-s job timeout, self-recovering resets), reproduced identically on HEAD 24111bf -
  real corpora beyond ~131k await a separate fix; deeper cells above are synthetic (`bench-ram`, zero pages,
  timing only). kernel-kb `records/2026-11-27_qsa-indexer-chain_attempt02` (+ u64-table and prefill-wedge records).
- **Gates (deployed binary, CHERRY_KV=balanced CHERRY_KV_TAIL=0 CHERRY_RESERVE_MIB=768, QSA OFF, all exit 0):**
  selftest 75 ok incl. vision cos floors; selftest --filter vision 6/6; decode-check x 2 fresh processes all reps
  identical; multi-check (short/long/deep32768, len 64 chunk 16) max |dlogit| 0.000e0; state-check bit-identical
  8/8; park-check all moves bit-identical (ctx 2048 + 16384); spec-check intuit on long + deep131072-head and
  deep131072@130992 widths 0,3,5,7: 0 mismatches, max |dlogit| 0.00e0; spec-mt intuit long + deep131072: PASS
  (hot + snapshot resumes >= 20 %). Boot: **1088 KV pages**, drafter KV 1 linear x 131072 (272 MiB) + rings 4
  MiB, VRAM 15744/16368 - byte-identical boot lines to HEAD at the same command (MAXPAGES growth costs nothing).
- **Verdict:** **ADOPTED as opt-in** - QSA (`--qsa <indexer>`) for deep decode: strictly faster than dense from
  ~64k depth, +10 % at 131k, top-1 1.000 there; `--ram-evict` (probe/bench) proves the host-RAM pool: 512k
  tokens at 21.4 ms/step. Default deployment unchanged: dense, bit-identical. Not adopted: host pool in
  production serve (v2), >131k real prefill (pre-existing wedge, separate entry).

## L-017b · QSA gather attention + chain roofline + `--ram-kv` boot (Stage 17b) - dense default untouched
- **Change:** `attn_qsa.comp` + `attn_qsa_merge.comp` replace the attn3-spm masked read on QSA decode
  visits (deleting `qsa_mask.comp`, the 4-key mask slice and attn3's QGRAN plumbing): ONE
  depth-invariant dispatch per visit over the compact `sel[]` list - workgroup (chunk, kv-head, row)
  gathers KMAX=512 keys of [sel-blocks below kme] ++ [exact window kme..pos], kme =
  (pos+1-1024)&~31 = attn3's spm read set exactly (`CHERRY_QSA_K=16384` -> every block selected ->
  KL vs dense 2e-6, top-1 1.0: the gather reproduces dense attention bit-tight modulo summation
  order), one attn3-shape partial + the `_merge` fold (sink 0, Hadamard rot&4, sigmoid gate).
  nch = ceil((4*min(K,nblk)+1056)/512) is constant per visit: O(K+1024) attention work at any
  depth and unselected KV rows never touched - the point for the host pool. AUX_NO_ATTN3 + QSA now
  falls back to dense attn2 (documented).
- **Chain roofline:** `qsa_k` decode split KBs (grid.z = 8 E-slices of the 2304-dot -> `kps` partials
  arena, `Place::Host`-free 4 MiB) + KBf finalize (8-partial sum, RMS eps 1e-6, f16 pack); gate
  `k.n <= 116` keeps the 64-entry blk&63 window collision-free, `CHERRY_QSA_KB=0` pins the prefill
  shape. `qsa_q`: grid (8,2), 16-lane groups per slot, one 16 B f16x8 load/lane/iter, 4-xor fold.
  `qsa_score`: wavefront per 4 blocks x 16-lane dim groups, one 16 B kc load/head-group, Q register
  staged. `qsa_sel`: vec4 score walks + 4 per-wave histogram slices.
- **Latent L-017 bugs found while validating (all fixed):** `qsa_score` SQR staging wrote
  `SQR[t >> 6u * 4u]` - GLSL binds `*` tighter than `>>`, so all four waves wrote slots 0..3 and the
  head sums read uninitialized 4..15; and the RMS loop's pair term `Q[e + 256]` read past the
  512-float LDS array (neighbour garbage, double-count). Together: random per-workgroup NaN head
  weights -> EVERY non-forced block score NaN -> the histogram select degenerated to forced
  sink/local + a key-0-bin fill of the first ~444 blocks. L-017's gates passed anyway because the
  exact 1024-window + forced blocks carry short-range quality (on the rebuilt deep32768 corpus the
  old binary scores top-1 0.75 vs the fixed chain's 1.00 at identical inputs). Also fixed: `qsa_k`
  KBf RMS `red[t>>6] = acc*acc` per-lane race (-> subgroupAdd); `qsa_sel` pass-2 histogram zeroing
  covered 64/256 per slice; sliced-KB gate 244 -> 116 rows.
- **`--ram-kv` boot (new CLI flag -> `CHERRY_RAM_KV`):** the KV pool boots as ONE pinned `Place::Host`
  arena instead of VRAM (same page count, memset zero like `qsa_ram_evict` guarantees, boot line
  "VRAM freed: 3711 MiB", sysfs 15744 -> 12033 MiB); `qsa_ram_evict` reuses the boot arena
  (bench-ram works on a ram-kv boot); dense decode keeps refusing a host pool.
- **Measurements (arms inside one run are fair pairs; the machine clock-drifted hard across the
  day - the 32k dense arm measured 14.48...16.60 ms/step in four identical runs, dense@131k
  17.90...20.14 - cross-run ms are indicative only):**
  | depth | config | ms/step | KL mean | KL med/p90 | top-1 |
  | --- | --- | ---: | ---: | --- | ---: |
  | 32k | dense | 16.60 | - | - | - |
  | 32k | QSA 512 | **16.37** | 0.660 | 0.147 / 0.857 | 0.938 |
  | 32k | QSA 512, host pool | 17.14 | 0.505 | 0.154 / 0.845 | 0.938 |
  | 131k | dense | 20.14 | - | - | - |
  | 131k | QSA 512 | **16.66** | 0.246 | 0.050 / 0.484 | 0.938 |
  | 131k | QSA 512, host pool | 17.45 | 0.251 | 0.053 / 0.500 | 0.938 |
  | 256k | QSA 512, host pool (synthetic `bench-ram`) | 18.29 | timing only | - | - |
  | 512k | QSA 512, host pool (synthetic `bench-ram`) | 18.54 | timing only | - | - |
  Per-kernel (decode-only AUX_PROF, 32k, inflated scale): attn3-masked 1.10 + attn_merge 0.29 ->
  attn_qsa 0.26 + attn_qsa_merge 0.02; qsa_k 0.88 -> 0.18, qsa_q 0.87 -> 0.09, qsa_score 0.32 ->
  0.09, qsa_sel 0.37 -> 0.29, qsa_mask 0.01 -> gone: chain 3.06 -> 0.93 ms/step. QSA beats dense at
  32k for the first time (-1.4 %) and by -17 % at 131k; host-pool penalty at 131k shrank to +0.8 ms
  (was +2.3). 256k/512k real prefill stays blocked by the pre-existing dense-prefill ring wedge.
- **Gates (deployed binary, CHERRY_KV=balanced CHERRY_KV_TAIL=0 CHERRY_RESERVE_MIB=768, QSA OFF,
  all exit 0):** selftest ok incl. vision cos floors; selftest --filter vision 6/6; decode-check x 2
  fresh processes all reps identical; multi-check (short/long/deep32768, len 64 chunk 16) max
  |dlogit| 0.000e0; state-check bit-identical; park-check all moves bit-identical (ctx 2048 +
  16384); spec-check on long + deep131072-head and deep131072@130992 widths 0,3,5,7: 0 mismatches,
  max |dlogit| 0.00e0; spec-mt long + deep131072: PASS (hot + snapshot resumes >= 25 %). Dense
  path: zero shader files changed (attn2/attn3/attn_merge/kv byte-identical to L-017); QSA-only
  engine edits are env/flag-gated. `--ram-kv` boot verified standalone (1212 pages host pool,
  VRAM 15744 -> 12033 MiB, "VRAM freed: 3711 MiB", bench-ram reuse path ok).
- **Verdict:** **ADOPTED** - QSA decode is now faster than dense at every measured depth
  (32k -1.4 %, 131k -17 %) and the host-RAM pool costs only +0.8 ms/step at 131k; 512k decodes at
  18.5 ms/step (was 21.4). The NaN-scorer fix makes the trained indexer actually select for the
  first time (same-corpus same-input top-1 1.000 vs the old binary's 0.75 at 32k). Dense default
  untouched: all gates green, deploy boot byte-identical.

---

## L-018 · KVarN resurrection: seal wrong-layer fix + tile-stride fix + LDS-staged axes decode (Stage 18/18a) - default stays balanced

- **Date:** 2026-11-27
- **Root cause (the ~0.46 KL floor L-007 rejected KVarN on was three engine bugs, not the format):**
  (1) `kvarn_seal` read rows `>= base` from the shared f32 K/V scratch AFTER the batch, but every visit's qkvr
  rewrites `b.k`/`b.v` - the scratch held the LAST visit's rows, so every mid/deep position quantized the wrong
  layer's activations (cross-layer contamination in ~2/3 of positions; deadend01's numpy replica faithfully
  reproduced the bug, which is why it "proved" the format at fault).
  (2) the K axes block was 1280 B (`Ak f32[128] | Bk f16[128] | Ck f16[128]`) but the tile stride gives 1024 B
  of axes - every KVarN tile trampled its neighbour's first codes row.
  (3) the rescue attempt (fold Ck into the per-channel affine to fit 1024 B) costs ~2.5 dB at 6 bit: quantization
  is per-row (`row_s` drifts per row), the axes per-channel - the fold is mathematically lossy here.
  Plus a sinkhorn K-branch race (threads 0..63 read AUX min/step before 64..127 wrote it -> 1e23 magnitudes for
  half the channels; min/max must use the thread's own locals, AUX only after a barrier), and selftest fixtures
  that sealed an all-zero ring window (the KVarN attn gates were vacuously green).
- **Change:** every seal source row now comes from the bf16 tail ring (`kv_tail` writes each pass row during the
  pass; exact); the engine enforces `tail_cap >= 128 + max pass rows` for KVarN specs. K axes block EXACTLY
  1024 B, V-tile-symmetric: Ak f32 [0,512) | Bk f16 [512,768) | Ck f16 [768,1024). Decode (`attn3`): Ak/Bk
  staged once per 128-token tile per workgroup in LDS (256 dwords), Ck one scalar per key, codes one aligned
  uvec4 per 8 dims (`kvn_codes8`/`kvn_unpack8` split in `kv.glsl`; the portable `kvn_row8` keeps its shape for
  prefill/attn2/audit). V path: Cv columns live in registers across the key loop, reloaded only on tile change.
  New gates: selftest KVarN seal round-trip (GPU seal -> host `kvarn_row` model of `kvn_row8` vs the exact bf16
  truth rows; q4 23.5 dB vs block 23.4, q6 34.5 dB vs block 36.2, gate block - 3 dB), ring window populated in
  the fixture, `CHERRY_KV_DUMP` batch tile audit (reconstruct vs truth, relerr must sit at quantization noise).
- **KL vs same-engine bf16 reference (top-1; deep32768 forward --stride 8, new `--stride` flag):**
  | corpus | kvarn4 | kvarn5 | kvarn6 | balanced | q6_0 | q8_0 |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: |
  | short (181 pos) | 0.003989 (98.90 %) | 0.005814 (99.45 %) | 0.004791 (98.90 %) | 0.007450 (98.90 %) | 0.006712 (99.45 %) | 0.005051 (98.34 %) |
  | long (3,462 pos) | 0.006193 (95.84 %) | 0.004889 (96.50 %) | 0.004743 (96.59 %) | 0.004976 (96.88 %) | 0.004108 (97.05 %) | 0.004024 (97.23 %) |
  | deep32768 stride-8 (4,100 pos) | 0.002763 (98.66 %) | 0.002253 (98.61 %) | 0.002005 (98.76 %) | 0.002201 (98.83 %) | 0.001886 (99.07 %) | 0.001676 (98.95 %) |
  The floor is gone at every depth (worst 0.0062); the ordering is the expected quantization-cost gradient.
- **Dense decode parity (RX 6900 XT, `CHERRY_KV=<fmt> CHERRY_KV_TAIL=0 CHERRY_RESERVE_MIB=768`, no drafter,
  12 steps; KV pages at that reserve):**
  | depth | balanced (1,310) | q8_0 (892) | q6_0 (1,147) | kvarn6 (1,210) | kvarn5 (1,430, +9.2 %) | kvarn4 (1,748, +33.4 %) |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: |
  | 32k | 14.38 ms | 14.83 | 14.82 | 15.23 | 14.80 | 14.61 |
  | 131k | 18.25 ms | 20.39 | 18.80 | 19.71 | 19.37 | 19.07 |
  KVarN sits at block-format parity: kvarn6 95.4-97.3 % of q6_0, all three beat q8_0 at 131k; kvarn6's marginal
  KV BW = 88.8 % of q6_0's. The LDS-staged axes add nothing measurable over the q8_0/q6_0 loop shape.
  KVarN 131k prefill needed `--chunk 256`: `attn_pf` (portable loader, no LDS staging) exceeded the Linux
  `amdgpu` 10 s TDR near 131k at chunk 512.
- **Gates (deployed-path env `CHERRY_KV=balanced CHERRY_KV_TAIL=0 CHERRY_RESERVE_MIB=768`, spec gates on the
  INTUIT drafter; boot verified exactly 1,088 KV pages / draft ctx 131,072):** selftest ok (KVarN seal round-trip,
  attn2/attn3/attn_pf KVarN fmt 12-16 zero mismatches, vision cos floors); `--filter vision` 6/6; decode-check x2
  fresh processes identical; multi-check (short/long/deep32768) 0 mismatches; state-check + park-check
  bit-identical; spec-check long + deep131072-head widths 0,3,5,7: 0 mismatches, max |dlogit| 0.00e0;
  spec-mt long: PASS. **One red: spec-mt `deep131072.tokens` - see the latent-bug finding below.**
- **Latent bug exposed, NOT caused by L-018 (L-019 owner):** spec-mt deep131072 fails losslessness on
  prefix-reused turns of conversation A only: A2 (hot/snapshot resume at reused 363) first diverges at generated
  position 43, cascading into A3 (@43) and A4 (@28); B2 0 mismatches but misses the 70 %-of-fresh acceptance floor
  (24.1 % vs 28.3 %). Deterministic (bit-identical across repeats). **Bisect: the HEAD binary without any L-018
  change fails bit-identically (A2@43, 11 mismatches) - the diff is numerically dead on the balanced recipe, so
  this is a pre-existing bug in the drafter hot/snapshot-resume path, independent of KV format.** Both drafters
  fail (intuit 11/18/34 mismatches, stock 47/42/34 at different positions); cold `CHERRY_KV_TUNE_DIR` changes
  nothing. Fresh-attach turns are clean and spec-check on the same corpus is bit-exact, so verify is exact - the
  corruption enters with prefix reuse + speculation at moderate depth. The trigger event is almost certainly the
  2026-11-27 06:01 regeneration of `g2/deep{32768,131072}.tokens` (the corpora the old green gates ran against are
  gone): the new text simply exercises an acceptance pattern that exposes the latent bug. Repro logs kept:
  `/mnt/dura/l018_evidence/`. Until L-019 lands, treat multi-turn speculation losslessness as unproven on
  document-continuation corpora (live chat gates stay green).
- **Verdict:** **ADOPTED** - KVarN 2..6 bit is now quality-viable (KL <= 0.0062 everywhere) and decode-fast
  (95-99 % of q6_0); the deploy default (balanced + intuit drafter) is byte-identical in behaviour and every
  gate that covers it is green. Commit carries shaders `attn3.comp`/`kv.glsl`/`kvarn_seal.comp`, `engine.rs`
  (tail-ring seal + tail_cap rule + CHERRY_KV_DUMP audit), `gpu.rs` (`copy_at` readbacks), `selftest.rs`
  (round-trip + populated fixtures), `main.rs` (`forward --stride`).

## L-019a · spec-mt deep131072 losslessness red fix: stale guarded conv-rewind flag on the attached room==1 tail tick - FIXED

- **Date:** 2026-11-27
- **Root cause (the L-018 red - A2@gen43/A3@43/A4@28 prefix-reuse divergences - was one stale word, in the
  engine loop, only reachable via a serve worker's attached plain tick):** `Engine::spec_draft` publishes the
  pending conv-rewind to device ctl word 3 (`rewind`)/4 (`keep`) and `record_into` prepends the guarded
  `d.rewind` to **every** pass recorded with `spec != 0`; `conv_rewind.comp` obeys `GU32(spec).v[3] != 0` at
  replay. After a partial-accept round the flag stayed set for the round that consumes it, and a fully-accepted
  round left it set past its consumer. When an attached job then hit `room == 1` (the worker caps
  `w = min(spec_w, room-1)` to 0, so rounds stop while still attached), the last pending token was fed by a
  plain decode tick recorded as a **spec=1 committed pass** - the stale ctl[3] made `spec_rewind_flush`'s
  restore replay inside that commit pass: the tail row's K/V was computed from the *previous partial round's*
  conv taps, so the committed K/V of the turn's last fed position was poisoned in every conv layer. That
  position lives inside every later turn's reused prefix and is never rewritten -> deterministic late
  divergence at the first near-tie (deep131072; the ref/long corpus just never hits one). A fresh-attach turn
  never diverged because the tail-commit tick only exists at a spec'd job's end, and spec-check's engine-driven
  rounds never produce one - which is why all pre-existing gates stayed green.
- **Fix (one line):** `spec_draft` clears the device-side flag immediately after the draft pass
  (`d.ctl.write(3, &[0u32; 1])` after the draft `submit+wait`): the draft pass is the single designed consumer
  of a round's rewind, so verify-pass re-apply becomes a no-op and no stale-flag window can exist.
  `spec_attach` (clears word 3), `spec_flush_rewind` and `spec_off` (clear after flush) unchanged.
- **Evidence:** env-toggle bisection (removed with the fix): resumed turns decoding plain -> mismatches
  bit-identical; attach + spec=1 prefill without draft rounds -> every turn clean; per-round verify-row log ->
  the mismatched tokens were accepted drafts whose verify top-1 differed from the baseline row at the same
  absolute position (real target-logit difference, not acceptance noise). Post-fix: spec-mt deep131072
  0 mismatches on all six turns with both drafters (was 11/18/34 intuit, 47/42/34 stock).
- **B2 acceptance "drop" was never a drafter bug:** B2's hot-attach acceptance == snapshot-restore == cold
  fresh-attach (deep: 24.1 % / 24.1 % / 24.3 %; A-adjacent run makes B2 attach hot at 363 - identical).
  Corpus-continuation acceptance varies by >30 % across regions (A2 48.7 % vs B2 24.1 % in one run); the old
  floor (70 % of the *first* turn's acceptance) compared different content and false-failed B2.
- **Gate redesign (`spec_mt`):** a third pass runs the same script with `max_seqs` 1, so every turn admits on a
  fresh sequence - the per-turn fresh-attach acceptance anchor. Resumed-turn floors: >= 50 % of the SAME
  turn's fresh-attach acceptance and >= 15 % absolute (guards the real failure mode - a drafter left aligned
  to another conversation drafts at the random-guess rate, ~5-10 % measured). The floor deliberately does
  not demand bit-exact drafter state after a snapshot restore: cold == hot == snapshot acceptance where the
  hot path applies, and restore-vs-cold wobble (0.70x .. 1.35x) is bounded efficiency, not correctness.
  The anchor pass is measurement-only: its branch turns (A4, B2) fork fresh, and a fresh full-prompt run vs
  the checkpoint-fork world differs at deep131072 near-ties (first flip: A4 generated position 28) -
  pre-existing plain-engine sensitivity (plain == spec within each world; state-check fork/park/rollback all
  bit-identical), tracked as **L-019b**, not a speculation bug.
- **Measured (deployed env `CHERRY_KV=balanced CHERRY_KV_TAIL=0 CHERRY_RESERVE_MIB=768`, boot exactly
  1,088 KV pages / draft ctx 131,072; worst resumed/anchor acceptance ratio):**
  | gate | intuit | stock |
  | --- | --- | --- |
  | spec-mt deep131072 --steps 64 | **PASS**, 0 mismatches x6 turns, worst 0.83 | **PASS**, 0 mismatches x6, worst 0.93 |
  | spec-mt ref/long | **PASS**, 0 x6, worst 0.70 | - |
  | spec-check long + deep131072-head widths 0,3,5,7 | 0 mismatches, max \|dlogit\| 0.00e0 | - |
  Acceptance detail (deep, intuit): A1 40.5 % (== anchor), A2 hot 48.7 % (== anchor), B1 40.5 % (== anchor),
  A3 snapshot 42.7 % vs anchor 51.4 %, A4 fork+snapshot **75.4 %** vs anchor 55.7 % (prefix contamination
  had also been degrading drafts pre-fix), B2 snapshot 24.1 % vs anchor 24.3 %.
- **Regression suite:** selftest, vision 6/6, decode-check x2, multi-check (short/long/deep32768),
  state-check, park-check, spec-check both corpora - all green (engine change touches only the spec path).
- **Verdict:** **ADOPTED** - multi-turn speculation losslessness is proven again on document-continuation
  corpora for both drafters. Commit carries `engine/src/engine.rs` (the one-line flag clear) and `main.rs`
  (fresh-anchor pass + acceptance floors). L-019b (fresh-vs-fork near-tie ulp sensitivity at 131k depth)
  stays open as a plain-engine finding.

## L-019b · mmv7_moe grid sweep (`waves` 1/2/4/8): `waves=4` is the peak grid - kept; `inkling2_bespoke stop_all()` exe-matched; unset `CHERRY_KV` now defaults to `balanced`

- **Date:** 2026-11-27
- **`mmv7_moe` grid (hardcoded `waves=4`, spec `[fmt, MOE7_ROWS=8, K/32, waves, 64*waves, MOE=1]`):**
  in-process sweep of `waves` in {1,2,4,8} plus a grouped-off (`CHERRY_MOE7=0`, per-row `mmv_moe`) baseline,
  single microbatch n in {2,4,8} rows, depth 8192, 64 steps, median of the last 32, `AUX_NO_REPLAY=1`
  (the first sweep was invalid: the decode-command-buffer replay cache keys on shape only and replayed the
  first arm's recording under every later `waves` - logged in kernel-kb `deadends.md`). RX 6900 XT:
  | ms/step | n=2 | n=4 | n=8 |
  | --- | --- | --- | --- |
  | grouped-off (`mmv_moe`) | **19.12** | 25.64 | 39.95 |
  | waves=1 | 26.96 | 31.92 | 42.29 |
  | waves=2 | 22.41 | 25.71 | 33.38 |
  | **waves=4 (kept)** | 22.06 | **24.96** | **31.94** |
  | waves=8 | 22.32 | 25.60 | 32.33 |
  `waves=4` wins n=4/n=8 (w8 within 1.2 %, w2 4.3 % behind, w1 -32 %); outputs are bit-identical across
  `waves` (per-(expert row, pair) dot order is `waves`-independent). The kernel is at the roofline: at n=8
  ~50 distinct experts per tensor-pass, ~5.4 GB of UD-IQ3_XXS expert weights move in 9.9 ms kernel time =
  ~550 GB/s effective, at/over the 507 GB/s streaming ceiling via the Infinity Cache - the grid knob has no
  headroom left. **Verdict: keep `waves=4` hardcoded** (kernel-kb
  `records/2026-11-27_mmv7-moe-waves-grid_attempt01.md`); side finding recorded there: at n=2 the *grouped
  path itself* loses ~15 % to ungrouped `mmv_moe` (moe_route 0.5 ms + underfilled row tiles) - left
  unchanged, the n>=2 grouping threshold changes expert-sum order and hence logits (L-012).
- **Ops hardening (`~/.local/bin/inkling2_bespoke`, outside the repo bundle):** `stop_all()` killed with
  `pkill -f "${SHELL_BIN}"` / `pkill -f "${CORE_BIN}"` - a *substring* match on the whole command line, so
  any shell/agent process merely mentioning the deployed paths in its argv died with the server. Now: TERM
  then KILL only processes whose `/proc/<pid>/exe` resolves to the two binaries (plus the
  `${LOG_DIR}/bespoke-shell.pid` file `start` writes, validated the same way), `start` records the PID file,
  `stop` waits 3 s after TERM and force-kills only exe-matched stragglers. Tested: a live busy bash whose
  argv contains both deployed binary paths (the old victim class) **survived** `stop`; the real shell +
  core processes were stopped cleanly. Header comment `k6v6` -> `balanced` KV.
- **Default KV recipe:** `KvCfg::from_env` with `CHERRY_KV`/`AUX_KV` unset returned the L-004-era all-`q8_0`
  `KvCfg::default()`; the live bundle runs `balanced` only because `serve`'s `--kv` default spells it out.
  Unset env now resolves to `balanced` (engine LOG L-008 recipe, matches `shell-cherry-inkling2.toml`):
  every CLI tool (`selftest`, `spec-check`, `spec-mt`, `forward`, `serve`) boots production KV without the
  env var - boot line `1088 KV pages ... s0:q6_0/q6_0,s3:q5_0/q4_0,...,swa:q8_0/q8_0` (with Intuit drafter,
  draft ctx 131072) in every gate below. Explicit `CHERRY_KV=...` values (`full=q8_0`, `full=kvarn6`,
  `full=bf16;swa=bf16`, shorthands, `@file`) parse exactly as before (unchanged path); `serve --kv`
  overrides identically (it sets the env var).
- **Regression suite (all with `CHERRY_KV` **unset**, proving the new default):** selftest full + vision
  6/6 ok; decode-check x2 (short+long, long+deep32768) rep-identical; state-check + park-check all
  bit-identical; spec-check `ref/long.tokens` --draft intuit widths 0,1,2,3,4,7: 0 mismatches,
  max |dlogit| 0.00e0, PASS; **spec-mt `g2/deep131072.tokens --steps 64` --draft intuit: PASS** (L-019a's
  fix re-confirmed live: 0 mismatches x6 turns, worst acceptance ratio 0.83).
- **Verdict: ADOPTED.** Commit carries `engine/src/engine.rs` (KV default + the sweep pointer comment; no
  kernel change) and `engine/LOG.md`; kernel-kb carries the profiled table, the index/deadend lines and the
  manifest entry. The fresh-vs-fork near-tie ulp sensitivity that L-019a tagged "tracked as L-019b" is a
  different, still-open plain-engine finding and stays tracked under L-019a.

## L-020a · KVarN 8-bit + fixed-width decode fast paths, 131k prefill key-split, DSpark per-round seal (Stage 20a) - default stays balanced

- **Date:** 2026-11-27/28
- **Change (formats):** `kvarn8` (fmt 18) - the KVarN tile with 8-bit codes, same 17,408 B/tile as `q8_0` (a
  pure quality arm, not a capacity one); `kvn_fmt` / `pool_plane_bytes` / `fmt_name` / `parse_fmt` / audit
  extended to `12..18`, `fmt_name` now emits exact `kvarn2..8`. Decode fast paths in `kv.glsl`: N==4 reads the
  32-code row as one dword (`kvn_codes8` single load, zero bit-offset math), N==8 reads codes as one aligned
  `uvec2` and unpacks 8 bytes straight out of the returned register (`q[8]`-restructured `kvn_unpack8`);
  N in {5,6,7} keeps the generic path. `kvarn_seal` needed no change (generic 64-code/thread packer,
  `mask = (1u << N) - 1` covers N = 8).
- **Change (prefill, `attn_pf`):** KVarN dense prefill at `--chunk 512` wedged the GPU (amdgpu compute ring
  timeout, "logical device has been lost", ~297 s in) - one kernel scanning all 131k keys. Fix: KVarN visits
  split the key range across `grid.z` over the tick's `(ck, nch)` chunk space (each dispatch scans its `ck`
  keys and writes its own partial slot; windows that miss a row write empty `m = -1e30` partials), folded by
  `attn_merge` on the existing chunked path; block formats keep the byte-identical single dispatch. The CB
  replay key gained the chunk-count bucket (grid.z is baked into recordings; attn3 gets its grid from tick
  indirect args and needs none). Same edit stages the per-128-tile KVarN axes (`Ak`/`Bk`/`Cv`) into LDS once
  per tile - attn3's L-018 trick, double-slot for 16-key blocks straddling a tile boundary (kernel-kb
  `records/2026-11-27_attn-pf-kvarn-prefill-key-split_attempt01.md`).
- **Change (DSpark + KVarN):** per-round sealing of the accepted verify prefix (`spec_after_round -> seal_upto`):
  pool keys stay inside `tail_cap` behind `pass_end`, so rejected (ghost) rows never enter the tail-read range
  `[sealed, base)` - the ghost poisoning L-007 measured (checkpoint park/state rollback already restores
  `sealed` + tail bit-exactly; `bench-depth` pre-seals the KVarN `sealed` BAR block, synthetic prefill-free
  runs otherwise bail in `seal_after`). The seal machinery ships, but **`spec_attach` still refuses KVarN
  pools**: lifting the refusal did not survive the gate battery (below). The guard message points at this entry;
  serve logs `--draft ignored on a KVarN KV pool` at boot and serves non-speculative.
- **KVarN seal round-trip (selftest, GPU seal -> host model vs bf16 truth):** kvarn8 39.4 dB (col) / 39.0 dB
  (row) vs block q8_0 36.2 dB - above the block format, gate is block − 3 dB.
- **KL vs same-engine bf16 reference (`ref/{short,long}.tokens`, top-1):**
  | corpus | kvarn8 | q8_0 (L-018 table) |
  | --- | ---: | ---: |
  | short (181 pos) | 0.004608 (99.45 %) | 0.005051 (98.34 %) |
  | long (3,462 pos) | 0.004797 (96.88 %) | 0.004024 (97.23 %) |
  Same top-1 or better short-range, slightly behind long (the 8-bit tile pays the per-tile affine cost with no
  byte saving; expected - `q8_0` remains the format at that budget).
- **Dense decode (RX 6900 XT, `CHERRY_KV=<fmt>;swa=q8_0` `CHERRY_RESERVE_MIB=768`, no drafter, 12 steps;
  ms/step 32k / 131k, KV pages at 131k):**
  | recipe | 32k | 131k | pages |
  | --- | ---: | ---: | ---: |
  | q8_0 | 14.8 | 19.9 | 892 |
  | balanced | 14.5 | 17.8 | 1,310 |
  | kvarn4 | 14.3 | **17.2** | 1,748 |
  | kvarn6 | 15.2 | 19.1 | 1,210 |
  | kvarn8 | 15.5 | 20.5 | 925 |
  The N==4 fast path moves kvarn4 19.07 -> 17.2 ms/step at 131k (−9.8 %, best of every recipe at depth, now
  beating balanced); 32k 14.61 -> 14.3. kvarn6 reproduces L-018 (generic path untouched); kvarn8 pays the
  extra code bits (~q8_0 class) with a slight unpacking overhead.
- **131k prefill (`--chunk 512`, the chunk L-018 had to drop to 256; `forward g2/deep{32768,131072}.tokens
  --last-only`, wall):** kvarn6 58.7 s / **348.6 s**, kvarn4 57.2 s / **311.0 s** - the chunk-512 wedge is
  gone, no device losses across the whole stage.
- **Gate battery (guard binary; balanced = `CHERRY_KV` unset, mixed = the 8-slot
  `q6_0/kvarn5/kvarn4` recipe):** selftest 0 FAIL. balanced: spec-check `ref/long.tokens` widths 0,1,3,7
  0 mismatches max |dlogit| 0.00e0 PASS; spec-mt `g2/deep131072.tokens` PASS (bit-identical, worst ratio
  0.83); state-check 8/8, park-check 12/12 bit-identical. kvarn6 and mixed: state-check 8/8, park-check
  12/12, and spec-check/spec-mt refuse cleanly at attach (the guard). serve with a KVarN `--kv` and
  `--draft`: boots with `--draft ignored on a KVarN KV pool`, serves chat normally.
- **Open issue (KVarN verify-vs-plain logit drift - why the refusal stands):** with the refusal lifted,
  `full=kvarn6;swa=q8_0` spec-check stays greedy-stream clean (0 token mismatches, widths 0-7, both
  corpora) but the verify row's logits drift from the plain decode row by max |dlogit| 0.28, and spec-mt
  flips tight-gap positions on resumed turns (A2 13, B2 44 of 64). Bisection pinned the mechanism to the
  `spec=2` visit alone: per-step dumps prove the committed tail-ring bytes, pool pages and sealed
  frontiers bit-identical between the two streams (diffs only in stale slots >= len); `multi-check`
  proves the KVarN attention reads batch-invariant (0.000e0); turning the per-round seal, the drafter
  inject path, or the CB replay cache off changes nothing. Full evidence chain and the next probes
  (a verify-shaped attn3 fixture gate first) in kernel-kb
  `records/2026-11-28_spec-kvarn-verify-drift_attempt01.md`.
- **Verdict: ADOPTED (formats + prefill), speculation+KVarN REJECTED (guard).** kvarn8, the N==4/N==8
  fast paths (kvarn4 becomes the fastest recipe at 131k), the 131k `--chunk 512` key split and the
  per-round seal machinery land. DSpark on KVarN stays refused exactly as in L-007, now with the seal
  mechanism in place and the drift precisely fenced for a follow-up stage. Default stays balanced
  (speculation + balanced unchanged, spec-mt PASS).

## L-020a2 · KVarN split bitplanes (kvarn5/kvarn6) + algebraic axis hoist in attn3 (Stage 20a2) - default stays balanced

- **Date:** 2026-11-28
- **Change (split bitplanes, `kvarn_seal` pack + `kv.glsl` unpack, N == 5, 6):** the row's 64/96-byte
  contiguous N-bit code stream splits into two planes: a nibble plane (bytes [0, 64) of the row, the low 4
  bits of all 128 codes, one dword per 8 dims - the N==4 layout) and a high plane in dim order (N==5: one
  bit per dim at bytes [64, 80); N==6: two bits per dim at bytes [64, 96)). `kvn_codes8` reads the pair with
  two aligned dword loads + a byte/u16 extract (w.x = low dword, w.y = the 8 dims' high bits);
  `q_j = ((lo >> 4j) & 15) | ((hi >> j&2j) & 1|3) << 4` - zero cross-dword shifts, zero dynamic indexing
  (the old generic window path cost N=5/6 eight dynamic word-selects + two-shift merges per 8 dims). The
  raw-code extraction splits out of `kvn_unpack8` into `kvn_codes_q` (shared with the hoisted attn3 loop).
  The seal packer gains an N==5/6 branch (nibble accumulator + HN-bit accumulator, vector stores - rows are
  16-aligned at 80/96 B); N = 2, 3, 4, 7, 8 keep the generic packer and their L-020a unpack paths. Tile size,
  axes block and every other format untouched. CPU mirror `selftest::kvarn_row` (seal round-trip + audit)
  updated with the same split layout - the CHERRY_KV_DUMP audit path reads it too.
- **Change (algebraic axis hoist, `attn3` phase 1, all N):** per key t, `dot(Q,K)` =
  `Ck[t] * (sum_c (Q[c]*Ak[c]) q[c] + sum_c Q[c]*Bk[c])`. Per u-iteration the two covered tiles stage
  `QAK[h][qh][c] = QS[qh][c] * Ak[c]` into LDS (3 x 32 vec4, 3 KiB) and the subgroup partials of
  `sum_c QS[qh][c]*Bk[c]` (QBS, folded to QBSF[h][qh] after the staging barrier - fold range covers only the
  half of the waves that stage tile h; an all-slots sum of never-written slots read arena garbage and was the
  bring-up red). The l loop is now raw codes x QAK dots: zero Ak multiplies, zero Bk adds, zero Ck
  multiplies inside; one `ck * (d_qh + QBSF[h][qh])` per key x head after it (Ck[t] stays one f16 per key).
  Replaces the L-018 KAK/KBK staging (KAK/KBK arrays deleted; QAK+QBS/QBSF net +1.3 KiB LDS, trivial on
  RDNA2).
  KVarN-only (`kvn_fmt` const guard), block formats' fast paths byte-identical, zero-init guard for QBS.
- **Change (algebraic axis hoist, `attn3` phase 3, all N):** the V-thread's per-key
  `a[h][e] += w * Cv[c] * (Av q + Bv)` becomes per-128-token-tile registers `t_acc[3][8] / t_wb[3]`
  (`wa = w*av; t_wb += w*bv; t_acc += wa*qf` - pure raw-code FMAs), flushed with the tile's Cv once per 128
  keys on a VAD change or at the loop end (cvc/t_acc/t_wb zero-init: no-op when the chunk has no KVarN keys;
  the tile's sources are monotone in key order so no tile is ever re-entered). Non-KVarN keys keep the
  direct accumulate branch.
- **Correctness:** selftest --filter kv 0 FAIL - attn2/attn3/attn_pf KVarN fmt 12/14/15/16/18 zero
  mismatches, seal round-trip SNR bit-identical to L-020a (q4 23.5/23.6, q6 34.5/34.6, q8 39.4/39.0 dB vs
  block 36.2); full selftest green incl. vision floors. KL vs same-engine bf16 reference, short.tokens
  ch64 (`l020a2.kvarn5/kvarn6`, aq.ref pipeline): kvarn5 0.005814 (99.45 %), kvarn6 0.004791 (98.90 %) -
  EXACTLY the L-018 table values (top-1 identical, dumps deleted after). Balanced gates: decode-check x2
  fresh processes identical; spec-check `ref/long.tokens` widths 0,1,3,7: 0 mismatches, max |dlogit|
  0.00e0, PASS.
- **Dense decode (RX 6900 XT paired same-session sweep, `CHERRY_KV=<fmt>;swa=q8_0`
  `CHERRY_RESERVE_MIB=768`, bench-depth 1 seq 12 steps, median ms/step; before = HEAD 20a binary):**
  | recipe | 32k before -> after | 131k before -> after | pages |
  | --- | --- | --- | --- |
  | balanced | 14.4 -> 14.2 | 17.7 -> 17.7 | 1,310 |
  | q6_0 | 14.6 -> 14.4 | 18.3 -> 18.4 | 1,147 |
  | q8_0 | 15.0 -> 14.7 | 19.8 -> 20.0 | 892 |
  | kvarn4 | 14.5 -> **14.1** | 17.4 -> **17.0** | 1,748 |
  | kvarn5 | 14.8 -> 14.6 | 18.7 -> **17.8** | 1,430 |
  | kvarn6 | 14.9 -> 14.5 | 19.1 -> **18.1** | 1,210 |
  | kvarn8 | 15.2 -> 14.6 | 20.4 -> **19.7** | 925 |
  (block-format and balanced deltas are the +/- 0.2 ms run noise band - their decode paths are untouched;
  KVarN fmt 12/14 keep the generic packer, so kvarn4/8's gains are the hoist alone.)
- **Parity check (after, 131k / 32k):** kvarn4 17.0 vs balanced 17.7 -> fastest recipe at depth again, at
  +33 % capacity. kvarn5 17.8 vs q6_0 18.4 (3.3 % faster) and balanced 17.7 (~parity, 0.6 % slower).
  kvarn6 18.1 vs q6_0 18.4 -> **faster than q6_0** (32k 14.5 vs 14.4 = parity). kvarn8 19.7 vs q8_0 20.0
  -> faster than q8_0 (32k 14.6 vs 14.7 too). Every KVarN arm now at parity with or ahead of its integer
  equivalent at both depths.
- **Verdict: ADOPTED.** The gate to L-020b (AutoQuant sweep with KVarN in the candidate set) is open.
  Not deployed (serve configs untouched); default stays balanced.

## L-020a3 · spec=2 verify batch cells -> bf16 on KVarN slots (verify-drift root cause 1) + `CHERRY_KV_SEAL_LAG` (Stage 20a3) - default stays balanced

- **Date:** 2026-11-28
- **Part 1 (RESOLVED, was L-020a's open drift):** `KvCfg::spec(Kind::Full(i))` returned the SWA ring format
  for a KVarN slot's *batch* planes (pre-KVarN "batch always in the cheap format" carry-over): the spec=2
  verify pass read its in-flight rows from q8_0 `bkv` cells while plain decode read the same tokens from
  the exact bf16 tail ring - up to 0.28 logit drift (spec-mt flips on resumed turns). Fix: KVarN-slot
  visits use fmt 0 (bf16) for `kb`/`vb` in `spec()` and in `bkv_bytes` (256 B/cell, ~4 MiB at NMAX);
  writer and readers take the same `sp` tuple per visit, so the switch is coherent. Post-fix: spec-check
  `ref/long.tokens` and `g2/deep131072 --prompt 508` widths 0-7 fresh-attach all max |dlogit| 0.00e0,
  `spec-mt ref/long.tokens` 0 mismatches - the whole <=0.28 class is gone. New regression gate
  `selftest::attn_verify_case`: one sequence's rows base..base+3 as a single (1,8,n) attn3 grid vs per-row
  solo visits, bit-identical to each other and a CPU softmax reference, kvarn fmt 12/14/15/16/18 (green,
  also re-run with `CHERRY_KV_SEAL_LAG=512`).
- **Part 1b (OPEN, ships the refusal):** deep131072 `spec-mt` A3 (checkpoint-prefix reuse + snapshot
  resume) still diverges at the first seal-tile-boundary-crossing verify round post-restore (position ~563,
  deterministic, identical at width 1 and 3, passes `AUX_NO_ATTN3=1`); `spec_verify_cap` (cap verify rows
  to the sealable tile remainder) moved other failures instead of removing them and was reverted.
  `spec_attach` keeps refusing KVarN pools; full working model, negative evidence and the new
  `CHERRY_SEAL_DUMP` tile-dump probe in kernel-kb `2026-11-28_spec-kvarn-verify-drift_attempt01.md`.
- **Change (Part 2, `CHERRY_KV_SEAL_LAG`):** the KVarN seal frontier now lags the committed length -
  `seal_upto` seals up to `(committed - seal_lag) / 128 * 128`, so the last `seal_lag .. seal_lag + 127`
  positions stay exact bf16 in the tail ring until they age past `pos - seal_lag` (lag 0 = old behavior,
  still the default). Clamped in `from_env` to `tail_cap - (128 + 512)` so a 512-row prefill pass never
  slides the ring window past the frontier (lag <= 640 at tail 1040); the seal-time window check stays
  the backstop. `bench-depth` pre-seals at the lagged frontier so the bench reads the same pool/tail split.
- **Tools fix (enabled the Part 2 sweep):** `forward` streams logits to disk per batch and applies the
  `--stride` filter inside `Batch.outs` - peak host RAM for a deep dump dropped 26.2 GiB -> ~51 MiB at
  chunk 512 / stride 8 (the bf16 deep32768 ref dump OOM-killed the runner before this).
- **KL (deep32768 stride 8 = 4100 positions, chunk 512; ref `full=bf16;swa=q8_0`, cand `full=kvarn4;swa=q8_0`):**

  | lag | KL mean | p50 | p99 | max | top1 |
  | --- | --- | --- | --- | --- | --- |
  | 0 (default) | 0.003066 | 0.000098 | 0.036373 | 1.770 | 98.90 % |
  | 256 | **0.002472** | 0.000109 | **0.030716** | **0.478** | **99.00 %** |
  | 512 | 0.002734 | 0.000088 | 0.032158 | 1.052 | 98.76 % |

  No non-finite rows; dumps deleted after scoring.
- **Decode (RX 6900 XT, `bench-depth --depths 131072 --seqs 1 --steps 12`, `CHERRY_RESERVE_MIB=1024`,
  ms/step median, 3 interleaved reps):** lag 0: 17.0 / 17.0 / 17.0; lag 512: 17.3 / 17.3 / 17.3
  (+0.3 ms, ~1.8 %).
- **Verdict: knob OPT-IN, default stays 0.** Lag buys mean KL -20 % and a much smaller worst row
  (max 1.77 -> 0.48 at 256) for ~2 % decode; within kvarn4's KL band, so no default change. 256 is the
  sweet spot for quality-first configs (512 is worse than 256 on mean/p99 and pays the full speed cost).
  Not deployed; serve configs and default recipe untouched.

## L-020a4 · block-32 integer decode hoist + QSA gather over KVarN pools (Stage 20a4) - default stays balanced

- **Date:** 2026-11-28
- **Change (Part A, `kv.glsl` + `attn3` phase 1):** the generic per-8-dim cell loader is split into
  `kv_deq8` (shared 8-dim dequant on preloaded nibble dword / high word / scales) and a block-32
  reader `kv_row32`: per 32 dims of a row it now issues one scale-pair load (`f16_at(sc + 2b)` +
  q4_1 min), one 16-byte nibble plane (`uvec4` of two `U2`), one q6_0 high plane (one `U2`) or one
  q5_0 dword - 4 scale loads per 128-dim row instead of 16, and the 8-lane loads widen to `U2`.
  `kv_row8` becomes a thin wrapper over `kv_deq8` (byte-identical addressing). All three generic
  loops in `attn3` (no-tail pool, tail/KVarN pool, batch KVB) call the 4x `kv_row32` shape; the
  dot order per element is unchanged (`* d` stays per-element, only loads hoist).
  `selftest::deq_hoist_check` (`kv_deq_test.comp`) GPU-compares `kv_row8` vs `kv_row32` vs the CPU
  cell model over 7 formats x 24 rows: **row8/row32 bit mismatches 0, oracle mismatches 0,
  maxabs 0.0e0** (q4_1's contracted FMA on the min-add passes the <= 1e-6 oracle tolerance only
  at value 0; bit-exactness is row8==row32).
- **Change (Part B, `attn_qsa` KVarN + tail):** the QSA gather kernel now decodes every source
  attn3 can see: KVarN pool tiles (`kvn_tile` + `kvn_row8` - the per-tile LDS axis staging of
  attn3 indexes consecutive tiles, meaningless for a scattered `sel[]` gather), the bf16 tail ring
  over `[sealed, base)` (exact; the ring always covers the lagged frontier), the pool block cells
  (fast paths + the Part-A hoisted generic loader) and the bf16 batch cells of KVarN slots
  (`kv_fmt_bb`, L-020a3). The push grows the attn3-compatible `tail`/`sealed`/`tail_cap`/`tslot`/
  `tres` fields; `VSC` mode bits extend to `1 << 30` (tail) and `2 << 30` (tile, `crow = key & 127`
  recomputed per phase-3 key). Engine: shared `qsa_slot_ok`/`qsa_all_ok` gate (block-format slot or
  KVarN under the `QSA_KVN` compile-time capability), the run-time arming check becomes recipe-wide
  (one ungatherable slot would leave a per-slot `sel` hole while the per-batch frontier advances),
  and a `--ram-kv` boot guard refuses a KVarN recipe without the gather path. `bench-ram`
  pre-seals a KVarN pool at the lagged frontier (`preseal_for_bench`, same rule as bench-depth).
- **Correctness:** `selftest --filter kv` 0 FAIL - the whole L-020a3 kv battery stays green (attn2/
  attn3/attn_pf/kv_commit/kv_tail/verify-shape, deq gate above) plus the new `qsa_case`: one 1200-key
  fixture row whose read set crosses every source at once - `sel` full and sparse, the exact window
  `[kme, pos]` across tail + batch cells, 3 split chunks, merged with the `attn_qsa_merge` fold -
  **fmt 1/1 (Host-pinned pool), 2/2, 6/6 (pool), 12/14/18 (KVarN vram), 16/16 (KVarN Host-pinned
  pool): 0 mismatches** (rel 1e-3 on m/l, accrel 2e-3). Full `selftest`: 0 FAIL. The fixture's first
  runs pinned the engine layout it had guessed wrong (the fixture, not the kernel: `sel` lives
  at `[(row*8+slot)*kstride]` and the block unit is 4 keys, `key = 4*block + gs&3`) - a fixture bug
  here shows up as scores on the wrong key set, so the green run pins that interface too.
- **sparse-probe parity (`ref/deep.tokens` ~13.2k prompt, 16 steps, teacher-forced, indexer v3t):**
  all-blocks-selected (`CHERRY_QSA_K=4096`) qsa vs same-recipe dense: q8_0 **KL/step 1.8e-5,
  top-1 16/16**; kvarn4 **KL/step 1.6e-4, top-1 16/16**. Not bit-exact - and cannot be by
  construction: attn3 chunks keys in fixed depth ranges with 512-thread partials while attn_qsa
  walks `sel`-then-window in `ceil(total/512)` splits, so the exp-sum and the per-dim V accumulations
  fold in different orders; every `|dlogit| > 0.05` sits on a token with dense-probability
  <= 4e-12. Trained K=512: q8_0 KL mean 0.103 / top-1 14/16, kvarn4 KL mean 0.047 / top-1 16/16
  (the ~13k depth is below the indexer's comfort zone - the L-017b 32k table shows the same shape).
- **Dense decode (RX 6900 XT, `CHERRY_KV=<fmt>;swa=q8_0` `CHERRY_RESERVE_MIB=1024`,
  bench-depth 1 seq 16 steps, median ms/step; before = L-020a2-after table @ RESERVE 768):**
  | recipe | 32k before -> after | 131k before -> after |
  | --- | --- | --- |
  | balanced | 14.2 -> 14.4 | 17.7 -> 17.8 |
  | q6_0 | 14.4 -> 14.7 | 18.4 -> 18.4 |
  | q8_0 | 14.7 -> 14.8 | 20.0 -> 20.0 |
  | kvarn4 | 14.1 -> 14.3 | 17.0 -> 17.1 |
  | kvarn5 | 14.6 -> 14.7 | 17.8 -> 17.9 |
  | kvarn6 | 14.5 -> 14.6 | 18.1 -> 18.0 |
  | kvarn8 | 14.6 -> 14.8 | 19.7 -> 19.3 |
  Every row inside the +/- 0.2 ms run-noise band of its predecessor (all KVarN VRAM rows well
  within 10 %); the hoist only touches the generic loader (q5_0/q4_0/q4_1/bf16 cells and the QSA
  gather), whose slots are a minority of the balanced mix - no regression, no gain worth a claim.
- **Host pool (bench-ram `--qsa --ram-kv`, 24 steps / warm 4, RESERVE 1024; L-017b baseline
  balanced 17.14 / 17.45 at 32k / 131k):**
  | recipe | 32k | 131k |
  | --- | --- | --- |
  | balanced | 16.98 | 17.42 |
  | q8_0 | 18.30 | 18.81 |
  | kvarn4 | **16.33** | **16.77** |
  | kvarn6 | 17.07 | 17.53 |
  Balanced reproduces L-017b to 0.2 % (Part A is value-neutral). **KVarN on the host pool now works
  end-to-end (boot guard -> preseal -> tile/tail/batch gather) and is the fastest host recipe,
  3.9 % under balanced** - the 4-bit tiles halve the PCIe tile reads. All rows within 15 % of the
  L-017b host baseline; no device loss, no segfault across ~30 probe/bench runs.
- **Verdict: ADOPTED (internals).** QSA + `--ram-kv` now covers KVarN recipes (gate `QSA_KVN`), the
  generic decode loader is block-32, and the QSA gather has a first kernel-level oracle fixture.
  Not deployed; serve configs and default recipe untouched.

## L-020a4b · speculation unrefused on KVarN pools: a verify round never straddles a seal tile (Stage 20a4b) - default stays balanced

- **Date:** 2026-11-28
- **Closes:** L-020a3 Part 1b - the `spec_attach` KVarN refusal (kernel-kb `2026-11-28_spec-kvarn-verify-drift_attempt01.md`, root cause 2).
- **Root cause (measured):** `attn3` / `attn2` pick a key's source against the **pass-time** seal frontier:
  `key < sealed` from the quantized pool tile, `sealed <= key < base` from the exact bf16 tail ring,
  `key >= base` from the pass's own `bkv`. `seal_upto` can only seal a tile once the tile's last row
  commits, so a verify pass runs with `sealed` frozen at `floor((base - seal_lag) / 128) * 128`, while the
  plain stream's row at position `p` runs only after `seal_after` advanced the frontier to
  `floor((p - seal_lag) / 128) * 128`. They agree exactly while the seal grid (`seal_lag + k * 128`) has no
  boundary strictly between `base` and `p`: a round whose rows cross one verifies the rows past it against
  **exact tail keys the plain stream reads quantized** - a real, small logit difference that flips the
  greedy stream at the next near-tie (deep131072 A3: causal round `base 511 rows 4 acc 1` over the
  unsealed tile 384..511, divergence at generated position 55). Fresh-attach `spec-check` never showed it
  because in those runs every row past the boundary was a rejected draft, so the drift never entered a
  compared position; the L-018 byte dumps and the batch-invariance gates never showed it because the pool
  bytes, ring cells, `sealed` and per-pass read maps are all identical - only the *cross-round* source map
  differs.
- **Discriminators (one `spec-mt g2/deep131072 --steps 64` each, width 3, same binary):** uncapped + lag 0
  fails A3 at 55 (deterministic across runs; L-020a3 recorded the same failure at width 1);
  `CHERRY_KV_SEAL_LAG=128` and `=640` (no tile seal
  inside the decode window) PASS; `AUX_NO_ATTN3=1` PASS (attn2 carries the same drift under this corpus's
  flip margin - a mask, not a fix); capped (this change) PASS.
- **Not the cause (both models cost two expeditions, do not re-try):** (i) rejected verify rows poisoning
  the bf16 tail ring that `kvarn_seal` seals from - a ghost sits at `pos >= committed`, a seal consumes
  only cells `< committed`, and the aliasing distance (`tail_cap` 1280 minus `rows` 8) is far outside the
  `seal_lag + 128 + rows` (<= 776) at which a tile is already sealed, so `kv_tail` needs no change and the
  "write only committed rows" redesign (plus a copy of the accepted rows out of `bkv`) is both unnecessary
  and unimplementable: `bkv` is per-visit scratch, after a pass only the last layer visit's rows are there
  (the L-007 wrong-layer trap). (ii) "the bug needs the checkpoint / snapshot restore path" - it needs a
  crossing round with an accepted row past the boundary, fresh attach included.
- **Change:** `Engine::spec_rows_cap(pos0)` (with `seal_grid(pos) = max(0, pos - seal_lag) / 128`) gives the
  positions that share the round anchor's seal tile; `run_cb` refuses a `spec == 2` batch whose run
  straddles the grid (hard error: a new caller cannot silently reintroduce the drift); serve's round width
  applies the cap - a boundary-adjacent anchor drafts nothing and falls through to the existing plain tick
  (which already flushes a pending conv rewind); `spec-check` applies the cap and runs such an anchor as a
  plain `spec=1` pass after `spec_flush_rewind`. `spec_attach`'s KVarN `ensure!`, serve's two `kvarn_pool()`
  guards and the now-unused `Engine::kvarn_pool()` are deleted; `/capabilities` `"speculation"` needed no
  change (`spec_w > 0` is the recipe truth again). Per-round sealing (`spec_after_round -> seal_upto_tagged`)
  and the bf16 `bkv` cells (L-020a3) are unchanged.
- **Cost:** only the one round per 128 positions that would cross a boundary is truncated (~3 % of rounds at
  width 3, ~6 % at width 7): deep131072 stock drafter A3 79 drafted / 35 accepted with the cap vs 79/35
  uncapped, A4 74/37 vs 79/36; resumed/fresh acceptance ratios 0.87..1.00 (gate floor 0.50).
- **Gates (RX 6900 XT, `CHERRY_TUNE_DIR=~/.cache/cherry-inkling2`; recipes balanced / `full=kvarn4;swa=q8_0`
  / `full=kvarn6;swa=q8_0` / mixed `full=kvarn6:kvarn6,q8_0:q8_0,kvarn4:kvarn4,q6_0:q6_0` x 2, `swa=q8_0`;
  spec gates `CHERRY_RESERVE_MIB=256`, state/park gates 1024):**

  | gate | balanced | kvarn4 | kvarn6 | mixed |
  | --- | --- | --- | --- | --- |
  | `spec-mt g2/deep131072 --steps 64 --width 3` | PASS 0 x6 | PASS 0 x6 | PASS 0 x6 | PASS 0 x6 |
  | same, `--width 1` | PASS 0 x6 | PASS 0 x6 | PASS 0 x6 | - |
  | same, `--draft dspark-intuit` | PASS 0 x6 | PASS 0 x6 | PASS 0 x6 | PASS 0 x6 |
  | `spec-mt ref/long --steps 64 --width 3` | PASS 0 x6 | - | PASS 0 x6 | PASS 0 x6 |
  | `spec-check g2/deep131072 --prompt 508` (kvarn6 `--widths 0,1,2,3,4,7`, rest `0,1,3,7`) | 0.00e0 | 0.00e0 | 0.00e0 | 0.00e0 |
  | `spec-check ref/long` (same width sets) | 0.00e0 | 0.00e0 | 0.00e0 | 0.00e0 |
  | `state-check ref/long` | 8/8 bit-identical | 8/8 | 8/8 | 8/8 |
  | `park-check ref/long --ctx 2048,16384` | 12/12 | 12/12 | 12/12 | 12/12 |

  `selftest` full and `--filter kv` on the final binary: 0 FAIL. VRAM note (pre-existing, unrelated to
  this change): a KVarN pool page is 3.4 MiB, so on a 16 GiB card the drafter plus the 1024-page pool
  floor no longer fits next to `CHERRY_RESERVE_MIB=1024` - boot refuses with "not enough VRAM for a useful
  drafter KV window"; KVarN + `--draft` gates run at 256.
- **Verdict: ADOPTED (capability).** KVarN recipes now accept `--draft` with bit-lossless speculation
  (`--sparse` + KVarN stays refused for its own pre-existing reason: the sparse window needs `tail_cap == 0`).
  Serve configs and the default recipe untouched; no speed change claimed (the cap removes at most a few
  draft tokens per 128 positions).

## L-020a5 · packed-FP16 LDS staging in gemm2 / attn_pf (Stage 20a5) - REJECTED (default off), + KVarN `seal_lag` default 256

- **Date:** 2026-11-28
- **Kernel-kb:** `records/2026-11-28_gemm2-attn-pf_fp16-lds-staging_attempt01.md` (verdict: rejected),
  `deadends.md` (+1 line).
- **Change:** `gemm2.comp` FP16 specialization id 10 (`CHERRY_GEMM2_F16`): f16vec4 mirror tiles
  `Wt16/Xt16` (same `[k][row/4][row%4]` bank-safe layout, sized 1 when off), K-pair inner loop with FP32
  accumulators via a `vec2`-convert f16 dot (no f16 accumulator; `dot(f16vec2,f16vec2)` is `OpDot %half`).
  `attn_pf.comp` FP16 id 4 (`CHERRY_ATTN_PF_F16`): f16 mirrors of the K/V LDS staging (same `sidx`
  mapping), f16 mirror of `qv`, `dot4_f32_f16_` scores, `pp * vec4(Vs16[..])` PV - `d/m/l/acc`, the bias
  loop, the KVarN axis staging and the split/merge formats untouched. `gpu.rs`: `get_physical_device_features2`
  query + `shader_float16` enable (Vulkan12Features); no support -> warning + toggles forced off, an
  explicit `=1` is a boot error. No `build.rs` change (the shader-side `#extension` compiles with the
  existing `-O --target-env=vulkan1.3`). Spec ids stay consecutive: the new constant is appended at
  `engine.rs` (both `gemm2` sites), `selftest.rs` `pf_case` and `vision.rs` `GEMM_SPEC` (10 -> 11 entries).
- **Change (owner-approved default):** `KvCfg::from_env`: KVarN pools default `seal_lag = 256` (clamped as
  before) when `CHERRY_KV_SEAL_LAG` is unset; `CHERRY_KV_SEAL_LAG=0` restores the sealed-through-frontier
  behaviour.
- **Toggle-off contract (verified):** `selftest` + `--filter kv` 0 FAIL with both toggles 0, and the new
  binary's short.tokens chunk-64 logits dump is **bit-identical** (`cmp`) to the pre-change HEAD binary.
- **ISA gate (failed, decisive):** `RADV_DEBUG=shaders forward ref/short.tokens` with the FP16 pass live:
  `v_dot2_f32_f16` = **0**, `v_pk_fma_f16` = **0** over the whole dump; ACO lowers the pattern as
  `v_cvt_pkrtz_f16_f32` (truncating pack) at the tile store + `v_cvt_f32_f16` at the load feeding scalar
  `v_fma_f32` (kernel-kb dead-end).
- **KL gate (passed):** paired `full=q6_0:q6_0` arms vs the regenerated same-engine bf16-KV reference
  (`aq.ref.deep32768.ch64.f32`, toggle-off path; tmp `/mnt/dura/tmp-fp16`, deleted after):

  | corpus | arm | kl_mean | kl_med | kl_p99 | kl_max | top1 |
  | --- | --- | --- | --- | --- | --- | --- |
  | short (181 pos, ch64) | FP16=0 | 0.004478 | 5.69e-4 | 0.0491 | 0.083 | 0.9889 |
  | short | FP16=1 | 0.003982 | 5.43e-4 | 0.0429 | 0.101 | 0.9834 |
  | deep32768 (4096 pos, ch64 stride 8) | FP16=0 | 0.006566 | 7.4e-5 | 0.1001 | 1.346 | 0.9822 |
  | deep32768 | FP16=1 | 0.005917 | 7.5e-5 | 0.0848 | 1.878 | 0.9824 |

  dmean -5.0e-4 (short) / -6.5e-4 (deep): the FP16 arm is never worse on any central statistic; the deep
  `kl_max` tail exists in the FP32 arm too (1.35 - a reference-vs-q6_0 chaotic position, not FP16-specific),
  nonfinite 0 both arms.
- **Selftest gate (failed by construction):** with FP16=1, `--filter kv` reports 10 failed checks, all
  `attn_pf ... prefill` (formats 1/1, 2/2, 3/3, 4/4, 5/5, 6/6, 1/4, 2/6, kvarn 12, 14; bf16 and kvarn
  15/16/18 pass): the fixture's CPU mirror keeps FP32 staging, and the f16 K/V(+q) round error lands at
  l-rel 1.0-1.6e-3 / accrel up to 2.14e-3, i.e. just outside the FP32 contract band (1e-3/2e-3). The band
  is NOT re-pinned: with the ISA gate dead there is no benefit worth a relaxed contract.
- **Prefill wall time (chunk 512, `--last-only`, `AUX_NO_REPLAY=1`, alternating 0,1,1,0 x3, warm-up discarded):**

  | corpus | FP16=0 med | FP16=1 med | delta |
  | --- | --- | --- | --- |
  | deep32768 | 58.26 s (n=6) | 55.69 s (n=6) | **-4.4 %** |
  | deep131072 | 339.09 s (n=5) | 310.00 s (n=6) | **-8.6 %** |

  (one 131k FP16=0 sample lost to the command's wall cap; 3 full pairs + 1 complete; spread per arm <= 2.5 s).
  Decode `bench` (bench-depth 32768,131072, steps 12, `full=q6_0:q6_0`): FP16=0 14.8 / 18.3 ms/step,
  FP16=1 14.5 / 18.3 - decode within the +2 % bar (no regression).
- **Full selftest:** default (FP32): 0 FAIL, vision 6/6 (4 cos floors + 2 preprocessor bit-checks).
  With both toggles =1: the same 10 attn_pf-prefill fixture failures, nothing else - gemm2 FP16 passes every
  kernel check and the vision tower stays 6/6 above its floors.

- **Verdict: REJECTED (adopt nothing; default stays FP32).** The mandatory ISA gate fails: ACO emits no
  packed FP16 instruction from the GLSL f16-vector pattern, so the mechanism sought (2.27x `v_dot2_f32_f16`)
  does not exist; the -4.4 % 32k prefill (LDS-traffic effect alone, measured) is under the owner's +10 %
  131k target, the FP16 arm fails the attn_pf fixture band, and the `v_pk_fma_f16` fallback has no signal
  it would emit either (zero packed instrs in every dump). The code stays behind the toggles
  (`CHERRY_GEMM2_F16` / `CHERRY_ATTN_PF_F16`, default off) as a probed dead-end; no shipped bundle changes.

## L-020b · full upgraded Block-32 + KVarN AutoQuant sweep (Stage 20b) - new named `compact` (q4_0 loud + KVarN4 quiet); `balanced`/`near-lossless` kept

- **Date:** 2026-11-28
- **Change (tooling):** the L-008 harness upgraded for the L-020a reality:
  - `tools/kv_autoquant.py`: tail-aware scoring (`kl + 0.15*kl_p99` fields in every record),
    `usable_pages()` VRAM model (reserve - fixed - SWA ring - KVarN tail ring, L-020a2-calibrated),
    KVarN pool-only spec validation, `CHERRY_KV_SEAL_LAG`/`--reserve-mib` pinning (default 1024).
  - `tools/kv_knapsack.py`: tail objective, *real usable pages* as the knapsack weight (rings and
    the KVarN `kv_tail` are fixed VRAM overhead, not free), block-only and mixed (block+KVarN) DP
    solved separately and merged into a true 3D Pareto frontier `(objective, pages, measured 131k
    ms/step)`, `--neighbors` greedy ladder polish, `--summary` per-domain guardrail table.
  - `tools/l020b_sweep.py` (new): resumable 4-phase orchestrator (uniform -> sens2 -> solve ->
    finalists), one JSONL record file, alias records for KVarN's paired K/V axes, per-recipe
    bench depth (a recipe whose VRAM pool cannot host 131k is benched at 32k only), seal_lag 256.
  - `tools/test_kv_autoquant.py`: 23 unit tests (spec parsing, VRAM model, tail objective,
    guardrails, DP, neighbors, driver job/alias/shortlist logic) - all pass.
- **Protocol:** uniform screen (9 formats x {q8_0, bf16} rings, run+bench), 96 full-slot + 3 SWA
  one-slot sensitivity axes (auto per-slot rotation - never a global `CHERRY_KV_ROT` override),
  alpha-calibrated tail-knapsack solve (`budget-pages 1300`, `lam 0.15`), 3D Pareto, finalists
  re-scored on device + 31-neighbor greedy polish round on the near-lossless and balanced anchors.
  Calibration corpus `ref/short.tokens` vs the kept L-008 reference; held-out `g2/deep32768`
  (32800 tok, chunk 512 stride 8 -> 4100 pos) vs a **fresh same-engine pure-bf16 reference**
  (`CHERRY_KV=full=bf16;swa=bf16`, 57 s, deleted with the dumps after scoring).
  Records: `tools/autoquant_l020b.jsonl` (the L-008 `autoquant_results.json` stays untouched).
- **Calibration caveats (measured, recorded):**
  1. The kept short reference carries q8_0 SWA rings, so every short record includes a common-mode
     ring term; the bf16-vs-q8_0 ring choice is not decidable on short (it is on deep vs the fresh
     pure-bf16 ref - see the SWA result below).
  2. `seal_lag=256` + tail ring 1040 keep a KVarN pool **exact** for all 181 short positions: every
     KVarN uniform/sensitivity short record is bit-identical to the bf16 card at that position
     (`u.kvarn*.r0` == `u.bf16.r0` to the byte). KVarN quality is therefore measurable on deep only;
     the solver prices KVarN axes from noise, so every KVarN candidate was deep-verified on device.
  3. A pure-bf16 pool cannot host depth 131072 on the 16 GiB card (459 pool pages < 513 needed):
     its bench is 32k-only and the Pareto speed coordinate falls back to `speed_estimate()`.
- **Uniform baseline (short 181 pos ch64, RESERVE 1024; short tail = mean + 0.15*p99 vs the kept
  ref, see caveat 1; bench = bench-depth medians of 12):**

  | card | swa | short tail | kl_max | top1 | ms 32k | ms 131k | boot pages |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | bf16 | q8_0 | 0.00868 | 0.0511 | 0.9834 | 15.7 | - (pool 469) | 469 |
  | bf16 | bf16 | 0.01515 | 0.1126 | 0.9945 | 15.5 | - (pool 451) | 451 |
  | q8_0 | q8_0 | 0.00861 | 0.0556 | 0.9890 | 14.8 | 19.8 | 835 |
  | kvarn8 | q8_0 | (bf16-identical) | - | - | 15.1 | 19.6 | 865 |
  | q6_0 | q8_0 | 0.00960 | 0.0648 | 0.9834 | 14.4 | 18.4 | 1073 |
  | kvarn6 | q8_0 | (bf16-identical) | - | - | 14.6 | 18.2 | 1131 |
  | q5_0 | q8_0 | 0.01503 | 0.0988 | 0.9779 | 14.4 | 17.7 | 1252 |
  | kvarn5 | q8_0 | (bf16-identical) | - | - | 14.5 | 17.8 | 1337 |
  | q4_0 | q8_0 | 0.01676 | 0.1611 | 0.9890 | 14.2 | 17.1 | 1503 |
  | kvarn4 | q8_0 | (bf16-identical) | - | - | 14.4 | 17.3 | 1634 |

  bf16-SWA columns ran but measure caveat-1 noise; the deep SWA result: the q8_0 rings carry
  **0.00501** of the tail at deep32768 (bf16-pool finalist `f0`), i.e. ~80 % of the `balanced`
  tail - the rings, not the pool, are the deep error budget at q6_0-class pools.
- **Finalists + polish (deep32768 4100 pos vs the fresh pure-bf16 ref; tail = kl + 0.15*p99;
  bench RESERVE 1024; ram = bench-ram 131072 `--qsa v3t --ram-kv`):**

  | id | recipe | deep tail | kl_max | top1 | ms 131k | pages | ram 131k |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | f0 | bf16 pool, q8_0 rings | 0.005008 | 0.1257 | 0.9917 | - (pool too small) | 469 | - |
  | f2 | slot0 K = q6_0 | 0.004569 | 0.0771 | 0.9885 | - | 486 | - |
  | f5 | near-lossless (L-008) | 0.005153 | 0.2120 | 0.9895 | 19.5 | 939 | 18.26 |
  | f4 | balanced (L-008) | 0.006278 | 0.2272 | 0.9883 | 17.8 | 1227 | 17.53 |
  | p0 | balanced + **bf16 rings** | 0.005179 | 0.3789 | 0.9905 | 17.8 | 1179 | 17.49 |
  | p1 | balanced shape, **KVarN4 quiet slots**, q8_0 rings | 0.006455 | 0.3395 | 0.9905 | 17.6 | 1363 | 17.00 |
  | p2 | p1 + bf16 rings | 0.005771 | **1.6519** | 0.9885 | 17.6 | 1310 | - |
  | f7 | kvarn5 uniform | 0.006338 | 0.1649 | 0.9863 | 18.0 | 1337 | 16.89 |
  | f8 | kvarn4 uniform | 0.006731 | **0.6177** | 0.9890 | 17.3 | 1634 | 16.56 |
  | f6 | compact (L-008) | 0.011960 | 0.3078 | 0.9807 | 17.2 | 1528 | 16.89 |
  | p3 | **q4_0 slots 0-2, KVarN4 slots 3-7, q5_0 rings** | 0.010988 | 0.2702 | 0.9837 | 17.3 | 1608 | 16.76 |

  (f1/f3 = single-side bf16 demotions, deep tails 0.005027/0.005197 at 482/488 pages - the
  near-lossless DP end; `pages` = measured boot pool pages.)
- **Read of the sweep:**
  - **Rings > pool:** swapping `balanced`'s q8_0 rings for bf16 (p0) cuts the deep tail 17.5 %
    at equal speed but costs 3.9 % pages - it does not dominate, so `balanced` stands (keep p0 in
    the ledger as the KL-first ring lever: `...;swa=bf16:bf16`).
  - **KVarN at depth (the L-008 rejection, re-measured post-seal_lag):** KVarN5 uniform is
    `balanced`-class quality with 9 % more pages but no speed win; KVarN4 demoted into the five
    quiet slots pays +11 % pages and -3 % host-pool ms/step for **+2.8 % tail** (tile pricing at
    depth persists past the exact tail ring) - neither dominates `balanced`; KVarN4 uniform fails
    the kl_max guardrail (0.618). The one KVarN promotion that holds: **q4_0 stays on the three
    sensitive prelude slots, KVarN4 takes the five quiet ones** - the tail ring removes exactly the
    recent-token error the quiet slots were paying for (p3 vs f6: tail -8.1 %, pages +5.2 %,
    kl_max -12 %, speed within noise).
  - Mixed `p2` (KVarN4 quiet + bf16 rings) fails guardrails on a single deep position
    (kl_max 1.65) - the two levers' tails compose badly; rejected.
- **Named-recipe gate (3D Pareto, deep tail + pages + 131k VRAM/host speed):**
  `near-lossless` kept (no candidate beats 0.005153 with >= 939 pages), `balanced` kept (see above),
  **`compact` -> `full=q4_0:q4_0 x3,kvarn4:kvarn4 x5;swa=q5_0:q5_0`** (11,008 B/tok paged,
  tail ring 1040): strictly improves L-008 compact on deep tail (0.010988 < 0.011960), usable
  pages (1608 > 1528 boot / 1479 ram-kv), kl_max and top-1 (0.9837 > 0.9807), speed equal
  (17.3 vs 17.2 VRAM, 16.76 vs 16.89 host pool).
- **Gates (RX 6900 XT, `CHERRY_KV=compact` on the rebuilt binary, `CHERRY_TUNE_DIR=~/.cache/cherry-inkling2`):**
  - `selftest` full (0 FAIL, vision 6/6) and `selftest --filter kv` (0 FAIL).
  - `spec-check ref/long` widths 0,1,2,3,4,7: **0 mismatches, max |dlogit| 0.00e0** everywhere.
  - `spec-mt g2/deep131072 --steps 64 --width 3 --draft dspark-intuit`, RESERVE 256 (KVarN pool +
    drafter window; L-020a4b VRAM note): **0 mismatches, 6/6 PASS** (bit-identical multi-turn
    streams; hot/snapshot resumes worst ratio 0.93, every turn speculated).
  - `state-check ref/long` (RESERVE 1024): **8/8 bit-identical**.
  - `park-check ref/long --ctx 2048,16384` (RESERVE 1024): **12/12 bit-identical**.
- **Verdict:** `compact` **REGENERATED** (strict Pareto win on the deep oracle); `balanced`
  (serve default) and `near-lossless` **unchanged**; the sweep's bf16-ring and KVarN-uniform
  levers land in the ledger, not the defaults. KVarN is now a first-class citizen of the compact
  tier: it pays where the block ladder's floor (q4_0) sat - in the quiet slots, whose exact tail
  ring turns 4-bit noise on recent tokens into zero.

## L-020a5b · MoE-only packed-f16 FMA accumulator in `gemm2` - REJECTED (NaN logits, default stays FP32)

- **Date:** 2026-11-28
- **Kernel-kb:** supersedes `records/2026-11-28_gemm2-attn-pf_fp16-lds-staging_attempt01.md` (measurements kept here; this surgical commit touches only the shader, the toggle and this LOG).
- **Change:** `gemm2.comp` adds `const bool F16_MOE = FP16 != 0u && MOE != 0u;` and gates the f16 mirror tiles, their stores and the inner loop on it, so dense/attn/vision keep the exact FP32 footprint even when specialization id 10 is 1. In the MoE tile, `f16vec2 acc16[RM][RN]` is zeroed per `k0`, accumulated with `fma(w2[i], x2[j], acc16[i][j])` over `kp = 0..TK/2`, and flushed once into the FP32 `acc` as `float(.x) + float(.y)`. `engine.rs`: dense `gemm()` passes literal 0, `gemm_moe()` alone passes `gemm2_f16()`; default stays off (`== "1"`).
- **G1 ISA:** `RADV_DEBUG=shaders CHERRY_GEMM2_F16=1 forward ref/short.tokens /dev/null --last-only`: literal `v_pk_fma_f16` = 0 (ACO prints this packed f16 FMA as `v_pk_fmac_f16`), `v_pk_fmac_f16` = 3584 (448 in the MoE gemm2 NIR block), `v_pk_mul_f16` = 512; **0** scratch-store/load/spill ops in that shader (shared 17,920 B). The packed FMA mechanism is emitted; the gate's literal mnemonic is a naming mismatch.
- **G2 correctness:** `CHERRY_GEMM2_F16=1 selftest`: **0 FAIL**, vision **6/6** (4 cos floors + 2 bit-exact preprocessor checks).
- **G3 KL:** paired same-engine dumps, `CHERRY_KV=balanced`, `CHERRY_RESERVE_MIB=1024`, F16=0 as reference:

  | corpus | arm | positions | nonfinite | kl_mean | kl_med | kl_p99 | kl_max | top1 |
  | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | short, ch64 | F16=0 | 181 | 0 | - | - | - | - | - |
  | short, ch64 | F16=1 | 181 | **181** | **11.017** | 11.537 | 12.206 | 12.206 | **0.000** |
  | deep32768, ch512 s8 | F16=0 | 4100 | 0 | - | - | - | - | - |
  | deep32768, ch512 s8 | F16=1 | 4100 | **4100** | **11.605** | 12.201 | 12.206 | 12.206 | **0.000** |

  Every F16=1 logit row is NaN from position 0 (`nll_cand` = log 200058). [INFERENCE] The f16 product/accumulator overflows where the f32 product does not - not instrumented, per the no-debug scope. The plan's premise "MoE `gemm2` nonfinite = 0" held for L-020a5's f16 *staging* with f32 accumulation, not for an f16 accumulator.
- **G4 prefill:** `forward --chunk 512 --last-only`, `AUX_NO_REPLAY=1`, warm-up discarded, 1 pair each (wall includes ~4.5 s load):

  | corpus | F16=0 | F16=1 | delta |
  | --- | ---: | ---: | ---: |
  | deep32768 | 58.54 s | 48.12 s | -17.8 % |
  | deep131072 | 338.53 s | 291.33 s | -13.9 % |

- **Verdict: REJECTED (adopt nothing; default stays FP32).** The speed is real but the oracle is broken: nonfinite 181/4100 and top-1 0.000 make the -13.9 % 131k win unusable. `CHERRY_GEMM2_F16=1` stays a probe that emits packed f16 FMA but produces NaN logits; dense/attn/vision stay on the FP32 tile. No serve/bundle change.

## L-021 · default deploy: trained QSA + host-RAM KV + Intuit DSpark + L-020b p0 recipe (Stage 21)

- **Date:** 2026-11-28. **Bundle:** `configs/shell-cherry-inkling2.toml` (copied to
  `/mnt/dura/inkling/shell-cherry-inkling2.toml` by `deploy/install.sh`), launcher
  `~/.local/bin/inkling2_bespoke`. RX 6900 XT `03:00.0`, shell :8088, core 127.0.0.1:8098.
- **Recipe (L-020b finalist p0, literal):** `full=q6_0:q6_0,q6_0:q6_0,q6_0:q6_0,q5_0:q4_0,q5_0:q5_0,q5_0:q4_0,q5_0:q4_0,q4_1:q4_0;swa=bf16:bf16`
  — balanced pool + bf16 rings (deep tail 0.005179, top-1 0.9905, 17.49 ms at 131k in L-020b).
  Global `--qsa .../inkling2-qsa-indexer-v3t.bin --ram-kv` precede `serve`; `serve` takes
  `--kv`, Intuit `--draft .../dspark-Inkling-2-Mini-intuit-Q8_0.gguf --draft-max 3`; no
  `--no-mmproj`, no `CHERRY_SPARSE`.
- **Measured deviation from the plan:** `CHERRY_RESERVE_MIB=384`, not 768. QSA (301 MiB) +
  Intuit drafter (272 MiB) + bf16 rings leave only 942 pool pages at 768; the drafter needs
  >= 1024. With the pool host-resident the reserve only sizes the pool: boot shows
  `ram-kv: KV pool pinned in host RAM, VRAM freed: 3197 MiB` and 12,919/16,368 MiB used
  (3,449 MiB free). Real desktop headroom stayed > 3.4 GiB through all live tests.
- **Code:** `main.rs` advertises `speculation` only when the worker will actually draft;
  `engine.rs` adds `QsaSnap` (per-resident-slot block keys + raw hidden tail, host memory)
  with `qsa_alloc_snap`/`qsa_save`/`qsa_restore`/`qsa_stream`/`qsa_disarm`, and a failed QSA
  arming check no longer sticks a disarm (no append happened, so the stream can retry).
  `kv.rs` snapshots the armed stream at every checkpoint / detach / park and restores it on
  fork / cold attach / unpark / rollback; the dense-pool refusal in `segment_cb` is unchanged.
  `serve.rs::warmup` re-arms between shape buckets so the host pool's masked replay records
  every bucket. `tools/e2e_stress.py` gains opt-in S11 (boot/QSA/metadata + interleaved
  fork/cold-attach ladder) and its S1 contract is updated to the L-021 boot line/recipe.

### Pre-deploy gates (fresh release binary, CHERRY_RESERVE_MIB=768 for the offline cells)

| Gate | Result |
| --- | --- |
| `selftest --device 03:00.0` (p0) | exit 0, **0 FAIL** |
| `selftest --filter vision` (p0) | **6/6 ok** (cos 0.999843 / 0.999239 / 0.998578 / 0.998025 above floors 0.9998 / 0.9990 / 0.9984 / 0.9975 + 2 bit-exact preprocessor checks) |
| `spec-check ref/long --widths 0,1,2,3,4,7 --draft intuit` (balanced) | exit 0, **0 mismatches**, max \|dlogit\| 0.00e0 at every width; PASS |
| `spec-mt g2/deep131072 --width 3 --steps 64 --draft intuit` (p0) | exit 0, **6/6 PASS**, 0 mismatches, worst resumed/fresh ratio **1.00** |
| `state-check ref/long` (p0) | exit 0, **8/8 bit-identical** |
| `park-check ref/long --ctx 2048,16384` (p0) | exit 0, **12/12 bit-identical** |
| `sparse-probe deep131072 --prompt 8192 --steps 16 --modes dense,qsa` (p0 + v3t, K=512) | `nonfinite 0`, KL mean 0.02535 / med 0.01104 / p90 0.06577, top-1 0.875 (L-017b envelope); 13.91 vs 13.57 ms/step |
| all-selected replay (`CHERRY_QSA_K=512`, prompt 512) | KL mean 4.34e-9, top-1 1.000 (gather path bit-equivalent when every block is kept) |
| `bench-ram 131072 --steps 24 --warm 4` (`--qsa --ram-kv`, p0) | **17.45 ms/step** (20 timed), no device loss; L-020b p0 row 17.49 |
| `bench-depth --depths 32768,131072 --steps 16` (p0) | 14.4 / **17.8 ms/step** (L-020b 17.8 at 131k) |

### Live deploy (config + launcher, `CHERRY_RESERVE_MIB=384`)

- Boot log: `qsa: .../inkling2-qsa-indexer-v3t.bin (8 indexers, 262144 tok cache: 301 MiB)`,
  `ram-kv: KV pool pinned in host RAM, VRAM freed: 3197 MiB`,
  `KV recipe <full=q6_0:...;swa=bf16:bf16>, qsa true, ram-kv true, speculation true`, warmup 4.6 s.
  `/capabilities` and `/v1/models` both report `speculation: true`, vision true, tools true.
- `tools/e2e_stress.py --l021`: **64 PASS / 0 FAIL** in 259 s (54 L-013 checks + 10 S11).
  S11: fork 3 / detach 6, 0 `only QSA-masked passes may run`, 0 panic/NaN, `draft_n=54`,
  all five interleaved turns 200, core ready afterwards. S9's state-slot starvation edge is
  recorded as `REC` (accepted L-011(d)); S11 reloads the core for a clean fork ladder.
- Live VRAM: boot 12,919/16,368 MiB (3,449 free); S10 after storm 12,959 (3,409 free,
  +28 MiB growth); final 13,573 (3,589 free). RSS 12.1 GiB, stable across cancels.
- Live 32k (`"word "*32000`, 32 max tokens): core log `prompt 32020 (reused 0, prefill 39.52 s),
  generated 32 in 0.74 s = 43.5 tok/s, drafted 28 accepted 20`; end-to-end 40.3 s including prefill.
- **Live 131k single request: BLOCKED (pre-existing).** `131020`-token single-shot prefill lost
  the Vulkan device at ~95 s (`radv/amdgpu: The CS has been cancelled because the context is lost`)
  on the deploy config. Isolation: the same loss reproduces with `--qsa`/`--ram-kv` disabled
  entirely (VRAM pool, same p0 recipe, 131020 tokens, 102.9 s), and with either 512-row prefix
  chunks or one chunk per tick; a 100020-token request loses the device at the same ~95 s, so
  this is the known long-prefill wedge class (`records/2026-11-27_dense-prefill-deep-ring-wedge_attempt01.md`,
  kernel-kb deadends), not an L-021 regression. Offline 131k cells above remain the authoritative
  depth numbers. No knob from those probes was adopted; the shipped code is the 64/64-verified build.
- **Verdict: ADOPT as the default bundle** (QSA + host KV + Intuit W3 + L-020b p0), with the
  pre-existing single-shot >=~100k live-prefill wedge recorded as the one unmet plan gate.
  Kernel-kb: no new kernel; the change is QSA stream state plumbing + serving defaults.

## L-021b · spec=2 verify under `--qsa --ram-kv`: short-context chain bypass, deep bottleneck profiled (Stage 21b)

- **Date:** 2026-11-28. **Bundle unchanged:** `configs/shell-cherry-inkling2.toml` (L-021 p0 recipe,
  Intuit W3, QSA v3t, host-RAM KV pool, `CHERRY_RESERVE_MIB=384`). Service stopped before all
  measurements; deployed with `deploy/install.sh`, restarted with `inkling2_bespoke start`.
  Git tag/dir `lkg-L013` untouched.

### Step 1 — `AUX_PROF=1` before the change (GPU ns per dispatch, decoded step only)

`spec-check --widths 0,3 --draft intuit`, 16 steps at `--prompt 300`, 12 steps at
`--prompt 32000` of `g2/deep32768.tokens`; the new per-width profile table in `main.rs` clears
the prefill stamps before timing. All numbers ms/step of emitted tokens (a W=3 round emits ~3-4).

| cell | no `--qsa` (VRAM pool) | `--qsa --ram-kv` | delta |
| --- | ---: | ---: | ---: |
| 300, W=0 GPU sum | 13.04 | 13.62 (qsa_k 0.18, qsa_q 0.09, score 0.08, sel 0.01, attn_qsa 0.40) | +0.58 |
| 300, W=3 GPU sum | 10.19 (attn3 0.45) | 10.49 (attn_qsa 0.15 + attn3 0.35 + chain 0.49) | +0.30 |
| 32k, W=0 GPU sum | 14.20 (attn3 2.27) | 16.93 (attn_qsa 3.09, qsa_k 0.18, qsa_q 0.13, score 0.06, sel 0.30, merge 0.03) | +2.73 |
| 32k, W=3 GPU sum | 17.85 (attn3 2.52) | 20.99 (attn_qsa 4.49, qsa_k 0.30, qsa_q 0.14, score 0.07, sel 0.19, merge 0.02) | +3.14 |

Read: at <= 2048 tokens the chain is pure overhead (every block is forced sink/local, so selection
buys no read saving). At 32k the cost is the host-pool K/V gather in `attn_qsa`, not the small
GEMVs; `qsa_k` does **not** scale 4x with verify rows (0.30 vs 0.18 ms/step).

### Step 2 — changes

1. **Adopted: short-context QSA attention bypass.** `run_cb` computes `qsa_chain = qsa &&
   max_pos <= 4 * q.cfg.kblk` (2048 tokens at K=512) and passes it through `segment_cb` /
   `record_into` (and the replay-cache key) into `record_into`'s indexer gate. Below the
   threshold `qsa_q`, `qsa_score`, `qsa_sel`, `attn_qsa` and `attn_qsa_merge` are skipped and
   plain `attn3` reads all keys (8 slots x 2048 tokens ~= 34 MiB, cache-resident even with a
   pinned host pool). **`qsa_k` is never skipped**, including on spec=2 verify: it is the sole
   writer of `kc`, and `qsa_frontier` must cross 2048 without a hole; `spec_after_round` still
   resets the stream to the accepted length. `segment_cb` still hard-refuses a dense pass over a
   host pool whenever the batch is not QSA-armed. `CHERRY_QSA_SHORT=0` pins the old chain for A/B.
2. **Measured and rejected, no shipped change:** (a) rows as the fastest `attn_qsa` grid axis to
   reuse overlapping `sel[]` blocks across the four verify rows: `attn_qsa` 4.49 -> 4.41
   ms/step (~2 %, noise), W=3 wall 27.5 -> 27.2; pinned host-pool reads do not reuse across
   workgroups in L2. (b) opt-in row-0 `sel[]` sharing for verify rows 1..3: `attn_qsa` 4.49 ->
   2.41 ms/step but `spec-check` **8/12 mismatches**, max |dlogit| 9.30, acceptance dropped and
   W=3 wall rose to 30.9 ms/step. Both toggles/shader fields were deleted, not left default-off.
   A real 32k+ win needs a per-row-exact union gather (dedup `sel[]` into VRAM + per-row
   membership), which is beyond this stage; see kernel-kb `2026-11-28_qsa-spec2-short-bypass`.
3. `spec-check` gained an `AUX_PROF=1` per-width GPU-time table (diagnostic only).

### Pre-deploy gates (fresh release binary, p0, `CHERRY_RESERVE_MIB=384`)

| Gate | Result |
| --- | --- |
| `selftest --device 03:00.0` | exit 0, **0 FAIL** (mmv/attn/KVarN/vision all ok) |
| `spec-check ref/long --prompt 300 --steps 32 --widths 0,3 --draft intuit` (`--qsa --ram-kv`) | PASS, 0 mismatches, **0.00e0** max \|dlogit\| |
| `spec-check ref/long --prompt 2040 --steps 8` / `--prompt 2060 --steps 6`, widths 0,3 | PASS, **0 mismatches** (both sides straddle 2048; W=0/W=3 wall 18.3/24.9 and 18.7/13.1 ms/step) |
| `spec-mt g2/deep131072 --steps 64 --width 3 --draft intuit` | PASS, **6/6**, 0 mismatches, worst resumed/fresh acceptance ratio 1.00 |
| `state-check ref/long` | exit 0, **8/8 bit-identical** |
| `park-check ref/long --ctx 2048,16384` | exit 0, **12/12 bit-identical** |

- **Pre-existing, reproduced on the shipped L-021 binary:** `spec-check --prompt 2040 --steps 32`
  and `--prompt 2060 --steps 32` both fail with `-3.402e38` logits from token ~2052 on (15 and
  1/5 mismatches depending on acceptance). The deployed pre-change binary produces the same
  failure; it is not caused by this change. Short runs that stay inside the valid stream are green.

### Live `:8088` (after deploy; same prompt A/B for the short cell)

| Cell | Before (L-021) | After (L-021b) | Delta |
| --- | ---: | ---: | ---: |
| 298-token chat prompt, 256 tok, temp 0, same-prompt A/B on the identical binary with `CHERRY_QSA_SHORT=0` vs default | 59.3 tok/s (4.31 s, 337 drafted / 142 accepted) | **63.5 tok/s** (4.03 s, 323 / 147) | **+7.1 %** |
| `--prompt "word "*32000`, 32 tok, temp 0 (L-021 log line) | 43.5 tok/s (28 drafted / 20 accepted) | **41.5 tok/s** (27 / 21, prefill 39.32 s) | -4.6 % (acceptance mix; no deep gain) |
| `tools/e2e_stress.py --only 11` | - | **10 PASS / 0 FAIL** in 28 s; 0 QSA-disarm errors, 0 panic/NaN, core ready after fork 3 / detach 6 | - |
| VRAM after S11 | - | 12,960 / 16,368 MiB (**3,407 MiB free**) | - |

The plan's quoted 81.2 tok/s at 298 tokens used a different code prompt (not in the repo); its
acceptance was 159/288 vs 142-147/323-337 here, so it is not a like-for-like comparison. The
same-prompt A/B above is the honest short-context result. The deep target (>75-90 tok/s at 32k)
was **not** met: the profiled host-pool gather dominates and the two safe cancel paths available
here were neutral (grid) or lossy (sel sharing).

- **Verdict: ADOPT the short-context bypass** (lossless, +7.1 % same-prompt live, no regression in
  any correctness gate); **no deep change adopted** because no bit-exact candidate paid for itself.
  Kernel-kb: `records/2026-11-28_qsa-spec2-short-bypass_attempt01.md` + two deadend lines.

## L-021c · P0 hotfix: QSA `pos >= 2052` NaN / `-3.402e38` logits (Stage 21c)

- **Date:** 2026-11-28. **Bundle unchanged** (`configs/shell-cherry-inkling2.toml`, QSA v3t,
  balanced p0 KV, Intuit W3, host-RAM KV, `CHERRY_RESERVE_MIB=384`). Git tag/dir `lkg-L013`
  untouched. Service stopped before all offline work; deployed with `deploy/install.sh` and
  restarted with `inkling2_bespoke start`.

### Root cause (two compounding bugs, first hit when `nblk_g = 513 > K = 512` at `pos = 2052`)

1. `qsa_sel.comp`: the tail quad `b = 4 * b4` has only `b < nblk_g` live blocks. All four
   passes added `key16(0.0) == 0` padding entries to the histograms and emitted `b+1..b+3`
   at the threshold, writing block ids `>= nblk_g` (keys `> pos`) into `sel[]`.
   **Fix:** per-lane `b+i < nblk_g` guards in passes 1–4, plus a final `-1` fill of any
   unfilled `selb[k]` after a barrier.
2. `attn_qsa.comp`: phase 2 recomputed `valid = slot < nk` and lost phase 1's skip test, so an
   all-skipped split (`key >= kme`, or `-1`/OOB ids) had `m = S = -1e30` and produced
   `exp(0) = 1` for all 512 slots; phase 3 then staged/loaded a V row for those same keys,
   reading past `bkv` and turning `0 * NaN` into a NaN logit. **Fix:** gate `exp` on
   `m[h] > -1e29 && S[h][slot] > -1e29`; mark skipped / `key > pos` slots with
   `VSC = 0xFFFFFFFF` in staging and `continue` in phase 3, so no V read can happen.

### Step 1 — BEFORE (shipped L-021b binary, exact repro)

`spec-check ref/long.tokens --prompt 2040 --steps 64 --widths 0,3 --draft intuit`:
exit 1, W=0 first mismatch at gen position 12, W=3 **47 mismatches**, max |dlogit|
**3.40e38** (`topk.comp` SENT). Live generations past ~2052 collapsed into `!!!` / stalled.

### Step 2 — AFTER (fresh release binary, p0, widths 0,1,3 unless noted)

| Gate | Result |
| --- | --- |
| `selftest --device 03:00.0` | exit 0, **0 FAIL**; new `attn_qsa skipped` case x7 formats and `qsa_sel nblk 513` case both ok |
| `spec-check --prompt 300 --steps 64` | exit 0, **0 mismatches**, max \|dlogit\| **0.00e0** |
| `spec-check --prompt 2040 --steps 64` | exit 0, **0 mismatches**, **0 `-3.402e38`**; max \|dlogit\| 0.40–0.69 (see deviation) |
| `spec-check --prompt 2060 --steps 64` | exit 0, **0 mismatches**, **0 `-3.402e38`**; max \|dlogit\| 0.13–0.16 (see deviation) |
| `spec-mt g2/deep131072 --steps 64 --width 3 --draft intuit` | exit 0, **6/6 PASS**, 0 mismatches, worst resumed/fresh ratio 1.00 |
| `state-check ref/long` | exit 0, **8/8 bit-identical** |
| `park-check ref/long --ctx 2048,16384` | exit 0, **12/12 bit-identical** (QSA unset, as in the L-021b gate) |

**Deviation from the plan's `0.00e0` gate:** at 2040/2060 the greedy oracle is bit-identical
(0 mismatches, no non-finite logits), but max |dlogit| between W=0 and W=3 is nonzero and varies
run to run with identical acceptance (0.396 / 0.596 / 0.693 |dlogit| on three 2040 runs). The
pre-fix binary showed the same small drift before the NaN started (1.35e-4 at 2040, 8 steps).
Cause: `qsa_sel` fills the K-th 16-bit threshold bin by `atomicAdd(s_out)` order, so which tied
blocks are kept differs between visits; `attn_qsa` then gathers a slightly different key set.
Making that tie-break deterministic changes the selection algorithm and needs its own oracle
sweep; it is not part of this hotfix. `park-check` also fails its *control* when QSA is forced
on (0.0007–0.13 logit drift with no state move), the same mechanism; it passes 12/12 with QSA
unset, matching the recorded gate.

### Step 3 — live `:8088` after deploy

| Cell | Result |
| --- | --- |
| 3,708-token survey-notes prompt, 320 max tokens, temp 0 | prompt 3,708, generated 205 in 3.00 s = 68.4 tok/s, drafted 225 / accepted 131, `finish_reason: stop`, coherent summary, 0 repeated 12-word shingles, no NaN / `!!!`; core log shows no non-finite lines |
| 1,882-token survey-notes prompt, 300 max tokens, temp 0 (generation itself crosses 2,052) | prompt 1,882, generated 194 in 2.87 s = 67.5 tok/s, drafted 213 / accepted 125, `finish_reason: stop`, coherent summary, 0 repeated 12-word shingles, no NaN / `!!!` |
| explanation prompt, 3,000 max tokens | generated 880 in 15.41 s = 57.1 tok/s, drafted 1,230 / accepted 471, `finish_reason: stop`, 555 words, 0 repeated 12-word shingles, no NaN |
| `tools/e2e_stress.py --only 11` | **10 PASS / 0 FAIL** in 26 s; `draft_n=54`, fork 3 / detach 6, 0 QSA-disarm errors, 0 panic/NaN, core ready afterwards |
| VRAM after S11 | 13,610 / 16,368 MiB (2,758 MiB free); `/health` ok |

- **Verdict: ADOPT** as a correctness hotfix: the `-3.402e38` / NaN failure is eliminated at
  every tested depth and the live long-generation path is coherent to EOS. Kernel-kb:
  `records/2026-11-28_qsa-depth-tail-exp-nan-fix_attempt01.md`. The nonzero spec |dlogit|
  deviation is documented above as pre-existing tie-order nondeterminism, not masked here.

## L-022 · live 56k–131k HTTP prefill TDR: depth-aware serve cap + `attn_pf` key split for block-32 (Stage 22)

2026-11-28. Service stopped for all offline work; deployed with `deploy/install.sh` and restarted with
`inkling2_bespoke start`. Never touched `/mnt/dura/inkling/lkg-L013/` or tag `lkg-L013`.

### Root cause and change

- `src/serve.rs` set `pf_cap = NMAX` (1024) whenever nobody was decoding. With p0's block-32 recipe an
  `attn_pf` dispatch over 48k–56k keys crossed the 10 s `amdgpu` compute-ring timeout; `forward --chunk 512`
  was clean through 131k. Now `pf_cap` drops to 512 once the **absolute KV frontier** (reused prefix included,
  not just this turn's `fed`) passes 32768; <= 32k keeps 1024 rows, `PF_CHUNKS` and the decode-time cap unchanged.
- `engine.rs` dispatched `attn_pf` with `grid.z = nch` only for `kvn_fmt(KQ)`, so p0's q6/q5/q4 slots ran one
  workgroup over the whole context. Now full-attention visits use `attn_chunk(...).1` when KVarN or when
  `maxkeys > 49152`, and the replay-cache key buckets `gz` for **all** formats. Sliding-window visits keep
  `grid.z = 1`; the KVarN tile-axis LDS staging stays `kvn_fmt`-only.
- `PART_BYTES` bound: `nch_max = 64 MiB / (n*8*392*4)` gives <= 5 chunks at n=1024 and <= 10 at n=512;
  512-row worst case writes 512*8*10*392*4 = 64,225,280 B < 64 MiB.

**Deviation from the blueprint (measured, not speculative):** the split is *not* unconditional. Splitting a
sliding-window visit is wrong: each row's `lo` differs across a 512-row batch while the z-window starts at the
segment's `klo`, so slot z no longer matches `attn_merge`'s per-row chunk z (L-020a's exactness condition is
`window = 0`). Splitting shallow full-attention visits changed 2k-token logits by up to 2.5 while the 32k gate
needs bit identity. Gating at 48k (the measured onset of the TDR) keeps <= 32k byte-identical and still bounds
the deep scan. Kernel-kb: `records/2026-11-28_attn-pf-block32-deep-key-split_attempt01.md`.

### Verification

| Gate | Result |
| --- | --- |
| `cargo build --release -p cherry-inkling2-vulkan -p bespoke-shell` | clean |
| `selftest --filter kv` (new binary, p0) | exit 0, **0 FAIL**, `attn_pf` KVarN fmt 12/14/15/16/18 0 mismatches |
| full `selftest` | **0 FAIL** lines (all kernel cases ok); exit 1 only at its final extra engine boot: the same process still holds ~4.3 GiB of earlier fixtures, so `no VRAM left for the KV pool` (unrelated to L-022) |
| `forward deep32768.tokens --chunk 512 --last-only` BEFORE / AFTER | 54.28 s / **54.11 s** engine wall; 58.60 / 58.54 s total; **max \|dlogit\| = 0.0, bit-identical** (200,058 floats) |
| live single-shot HTTP, 31,707-token prompt, `max_tokens=32` | **HTTP 200**, engine `prompt_ms` 43,003 ms = **737.3 tok/s**, wall 43.8 s, `finish_reason: length` |
| live single-shot HTTP, **106,861-token** prompt, `max_tokens=32` | **HTTP 200**, engine `prompt_ms` 164,876 ms = **648.1 tok/s**, wall 165.5 s; reasoning names `VIOLET-ORCHID-7712` from the prompt (coherent) |
| `journalctl -b -k --since 2026-11-28T18:15:00Z` after all gates | **0** `amdgpu ... timeout` / ring resets; core log 0 device-loss lines |
| `tools/e2e_stress.py --only 11` | **10 PASS / 0 FAIL** in 28 s (`draft_n=54`, fork 3 / detach 6, 0 hard errors) |

- **Verdict: ADOPT**: the live 100k+ prefill that previously died at ~95–103 s now returns HTTP 200 in
  ~165 s with no device loss, while the 32k path stays exactly as fast and bit-identical.

## L-023b · unified prefill leap: correct packed-f16 MoE GEMM, WTf rejection, DSpark 513-chunk GPUVM bound (Stage 23)

2026-11-28. Built on `cc62b186de`; service was stopped for all GPU runs; no deploy, no bundle regeneration,
no `/mnt/dura/inkling/lkg-L013` touch. Kernel-kb:
`records/2026-11-28_l023b-unified-prefill-leap_attempt01.md`.

### What changed

- `gemm2.comp`: the committed L-023b tree filled `WTf`/`WSm` but never read them; the plan's fast decode was
  missing. After implementing it (including a corrected grid-index derivation), the whole `WTF`/constant_id 12
  path was **deleted**: it produced KL 14.5 / top-1 0.016 on short. `gemm2_wtf()` and the 13th spec array
  entries were removed from `engine.rs`; `dq16.glsl` is back to byte-identical SPIR-V for `mmv7.comp`.
- The retained `CHERRY_GEMM2_F16=1` path is now numerically valid: `Wt16 = f16(w/64)`, flush `acc16 * 64`,
  `clamp(x, ±64)` with nonfinite sanitization in `xcur`, one workgroup-uniform barrier before the `Xt16`
  store, dead FP32 `Wt`/`Xt` tiles shrunk/guarded under `F16_MOE`. The per-token `Xabs` atomics/prescale
  from the plan were removed (they were the remaining NaN/drift source after the barrier).
- `dspark.rs:284`: `part` 512 → 513 chunks (from the base commit; unchanged by this stage).

### Gate table (RX 6900 XT, `CHERRY_KV=p0`, `CHERRY_RESERVE_MIB=1024`, service stopped)

| Gate | Result |
| --- | --- |
| G0 `glslc -O --target-env=vulkan1.3` + `spirv-val`, all spec combos; `mmv7` SPIR-V `cmp` | PASS; mmv7 byte-identical |
| G1 toggles-off short logits `cmp` vs pre-L-023b (031f512) binary | PASS, bit-identical (181 x 200,058 floats) |
| G2 `RADV_DEBUG=shaders F16=1 forward short --chunk 64 --last-only` | `v_pk_fmac_f16` **3584**, `v_pk_mul_f16` **512**, `ds_max_u32` 0, 0 scratch/spill ops; shared GU **20,992 B** (20.5 KiB, ≤ 24 KiB), DN 26,112 B, dense FP32 16,384 B |
| G3 short (`--chunk 64`) vs `ref/short.ref.f32` | F16=0 KL 0.003329 / top1 0.983425; F16=1 KL 0.003655 / top1 **1.000** / **0 nonfinite**; ΔKL **+0.000326** ≤ 5e-4; Δkl_p99 +0.000428 |
| G3 deep32768 (`--chunk 512 --stride 64`, 513 positions) F16=1 vs F16=0 | **0 nonfinite**, KL 0.0017, top1 0.990253, kl_p99 0.018248 |
| G3 `selftest` (F16=1), `selftest --filter vision` | **0 FAIL** lines; vision **6/6** (4 cos floors + 2 bit-exact preproc). `selftest` exits 1 only at its final extra engine boot: pre-existing VRAM exhaustion (L-022) |
| G4 32k prefill, `AUX_NO_REPLAY=1`, `--chunk 512 --last-only`, engine wall | F16=0 **59.18 / 59.49 s** (median 59.34); F16=1 s=1 **62.71 / 62.69 / 62.94 s** (median 62.71): **+5.7 % regression**; SWIZZLE=4 62.77 s (+0.1 %), =8 64.03 s (+2.1 %) — no ≥3 % win |
| G5 GPUVM arithmetic | `ceil((131071+8)/256)=513`; `part` 51,217,920 B, last legal float 12,804,479 = `c=512` write / merge read. `spec-check` pos0≈131065 blocked by CLI guard `prompt+steps+16 <= draft_ctx` (131072): largest legal prompt 131048; no fault in any 131k run |
| `journalctl -b -k` since 20:30Z | 0 `amdgpu` timeout/reset lines |

**Verdict: F16/SWIZZLE defaults stay OFF; WTf deleted; GPUVM fix retained.** The packed-f16 correctness
gate now passes, but the 32k speed gate fails (+5.7 %) and no dense SWIZZLE arm beats s=1 by 3 %, so the
plan's default-flip precondition is not met. No deploy, no :8088 restart, no bundle regeneration in this
stage.

## L-024c · exact D-UNION QSA gather: correct, GPUVM-safe, but rejected on speed (Stage 24c)

2026-11-28. Built on `7331ea79`; service stopped for every GPU run. No deploy, no `:8088` restart,
no bundle regeneration, and `/mnt/dura/inkling/lkg-L013` untouched. Kernel-kb:
`records/2026-11-28_l024c-dunion_attempt01.md`.

### Implementation

- `qsa_union.comp`: per-row exact `sel[]` -> ascending union block entries with four-bit row masks;
  `uhead[0]=U`, `uhead[1]=ceil(U/32)`, `qargs=(nu,8,1)`. Emission is guarded by
  `pos < max_entries`, `max_entries=4*kblk+64`; invalid `nrow`, `nblk`, `k`, and `slot` fail closed.
- `attn_qsa_u.comp`: 256 threads, `UC=32`, `NK=128`, 28,864 B LDS. One thread decodes each selected
  K key once and dots all active rows; 16 lanes decode each V key once into `VT[16][128]`, then all
  rows accumulate from LDS. `VSC==0xFFFFFFFF` skips the V read and writes zero. Per-sub-chunk outputs
  stay in registers and are written once, avoiding partial-buffer read/modify/write across barriers.
- `attn_qsa.comp`: appended `uhead` at byte 136 (144 B total); `kstride=0` window-only mode writes
  chunks `nu..nu+2`. `attn_qsa_merge.comp`: `uhead` at byte 32 (52 B total), folds `nu+3` chunks;
  the old path passes zero and keeps `nch=qattn`.
- `engine.rs`: same-sequence 2..4-row gate, `kblk<=1024`, partial-byte bound, replay-key bit, explicit
  `rec.barrier(g)` after `qsa_union`, then indirect `attn_qsa_u`. `nch_cap=ceil((4*kblk+64)/32)+3`
  is shared by the union writer, window writer and merge. `nrow=1` never passes a union pointer.
- Corrections found while proving the supplied blueprint: the scalar push is **148 B**, not 152 B
  (`nrow` at 140, `scale` at 144); union entry indexing needs `c*UC`; V staging indexes `VT[grp]`,
  not `VT[jj]`; block-format pool V must not enter the KVarN tail branch. These are covered by the
  parity fixture rather than assumed.

### Verification (RX 6900 XT, p0, `CHERRY_RESERVE_MIB=384`)

| Gate | Result |
| --- | --- |
| `glslc -O --target-env=vulkan1.3` + `spirv-val` | PASS for all four changed shaders; reflected push offsets 48 / 148 / 144 / 52 B |
| `cargo build --release -p cherry-inkling2-vulkan -p bespoke-shell` | PASS |
| `selftest --filter kv` | **0 FAIL**; new union scan/guards plus 7-format VRAM/host parity, key-set oracle, CPU reference, two byte-identical repeats all pass |
| `spec-check ref/long --prompt 300 --steps 64 --widths 0,3 --draft intuit` | **0 mismatches**; max \|dlogit\| 3.51e-1 (pre-existing non-QSA-chain run variance) |
| `spec-check ref/long --prompt 2040 --steps 64 --widths 0,3 --draft intuit` | **0 mismatches**; max \|dlogit\| 2.59e-1 |
| `spec-check deep32768 --prompt 32000 --steps 64 --widths 0,3 --draft intuit` | Not a stable gate: union=1 runs gave 27 mismatches, then 0, then 48; union=0 gave 27, then 50, then 0. Toggle-off reproduces the same failure class and first divergence region; this is the recorded `qsa_sel` threshold-tie atomic-order nondeterminism, not a union-only mismatch. |
| `spec-mt deep131072 --steps 64 --width 3 --draft intuit` | union=1 and union=0 **identical 259 failures**. These scripted turns stay at prompts 300..508 (`qsa_chain=false`), so D-UNION is never dispatched; the failure is independent of this change. |
| `journalctl -b -k` since 20:45:52Z | **0** `amdgpu` page faults, timeouts, ring resets or device-loss lines |

### 32k A/B (`AUX_PROF=1`, W=3, 64 emitted tokens, two interleaved runs per arm)

Values below are medians converted from the profiler's ms/emitted-token to ms/verify-round using each
run's acceptance histogram (`64 / sum(hist)`).

| Cell | union=0 | union=1 |
| --- | ---: | ---: |
| `attn_qsa` (selected + window) | **7.738 ms/round** | 1.047 ms/round (window only) |
| `qsa_union` | - | **21.160 ms/round** |
| `attn_qsa_u` | - | **5.906 ms/round** |
| union chain (`qsa_union + attn_qsa_u + window attn_qsa`) | **7.738** | **28.112 ms/round** |
| total GPU sum | **32.978** | **52.976 ms/round** |
| total wall | **41.271** | **63.226 ms/round** |

The metadata kernel scans the full 262k-context `nblk=65536` capacity serially in thread 0 on every
full-slot visit. Its 21.16 ms/round dominates the 5.91 ms/round shared gather and makes the chain
**3.63x slower**; total GPU/wall are **1.61x / 1.53x slower**.

**Verdict: REJECT for deployment; keep `CHERRY_QSA_UNION` default OFF.** The implementation is
correct and GPUVM-safe in the kernel fixture, but the speed precondition fails decisively and the
existing selection-tie / spec-mt gates are not green. Reopen only after a parallel or depth-bounded
union metadata pass and deterministic D-DET selection gates. No live speeds were collected because
the deploy condition was not met.

## L-025 · Unified decode polish: snapshot tax, 80-CU clamp, MoE locality, dspark LDS (Stage 25)

2026-11-28, built on `dbc9527` (L-023b + D-UNION). Service stopped for every GPU run. Toggles are A/B only;
only the measured winners are default-on. Kernel-kb: `records/2026-11-28_l025-*_attempt01.md`.

### Adopted

- **F-A** (`kv.rs::checkpoint`): checkpoints past `CHERRY_DSNAP_CKPT_MAX_TOKENS` (default 8192) no longer carry
  the drafter snapshot. Above ~60k the 128 MiB per-snapshot cap already returned `None`; a deep fork resumes
  plain decode (the old behaviour), not a new failure class. `qsa_snapshot` is deliberately untouched.
- **F-B** (`Engine::drafter_snap_issue` / `_finish`, serve worker): the end-of-turn snapshot is submitted
  without a wait; one `Option<(seq, PendingSnap)>` owns a dedicated reusable staging slice, drained lazily
  before restore / checkpoint / shutdown. The blocking wrapper remains for synchronous checkpoint callers.
- **F-C**: the four hot `std::env::var` scans in `serve.rs` (`CHERRY_DBG_TOP2` ×2, `_TOKENS`, `_KV_DEBUG`)
  are read once at boot.
- **`dspark_attn.comp` dual-parity phase 3**: one thread owns both key parities (`a_even[24]`, `a_odd[24]`,
  added last), so the f32 path keeps the old summation association. `AV[24][128]` and `ML[48]` are gone
  (max/sum go straight to the partial buffer): LDS **49 → 36 KiB** with no barrier in phase 3. The f16 score
  variant reaches **24 KiB** exactly (2 WGs/CU) via zero-sized unused shared arrays, but is not faster.

### Rejected (toggles stay default OFF, env escape hatches kept)

| Cell | Measured | Verdict |
| --- | --- | --- |
| `CHERRY_DENSE_WGS_MIN=160` | q 1.98 → 1.67 ms/step, but `attn_gate` 0.13 → 0.59 and `o` 1.00 → 1.02; whole step 15.0 → 15.3 (depth 0) and 16.8 → 17.0 (32k), GPU sum 12.71 → 12.92 / 14.14 → 14.35 | net loss; shape/label gating to q still loses. The `moe_down` grid change (144 → 288 WGs) is within noise. |
| `CHERRY_MOE_SORTED=1` | `moe_gate_up` 2.32 → 2.40, `moe_down` 1.70 → 1.76, step 15.0 → 15.6, sum 12.71 → 13.16 (depth 0) | locality reorder does not pay for the extra dispatch; bit-exact but slower. `tune_one` stays pinned to `sorted=false` (no scratch in its synthetic ids buffer). |
| `CHERRY_DSPARK_F16S=1` | 300-tok W3 15.8 → 18.7 ms/step; 32k W3 13.8 → 13.9, acceptance 53.3 % unchanged, 0 mismatches | 24 KiB LDS but no draft-round win; off. Greedy stream stays exact because only the drafter changes. |

`AUX_PROF=1`, medians of 3 runs, 16–24 decode steps, interleaved arms; absolute AUX scale is inflated, compare
deltas only.

| Stage (ms/step) | baseline depth 0 | after depth 0 | baseline 32k | after 32k |
| --- | ---: | ---: | ---: | ---: |
| `q` | 1.98 | 1.98 | 1.95 | 1.95 |
| `o` | 1.03 | 1.00 | 0.92 | 0.89 |
| `moe_gate_up` | 2.38 | 2.32 | 2.20 | 2.20 |
| `moe_down` | 1.73 | 1.70 | 1.65 | 1.65 |
| GPU sum | 12.89 | 12.73 | 14.16 | 14.14 |
| whole step | 14.9 | 15.0 | 16.7 | 16.8 |

`spec-check g2/deep32768 --prompt 32000 --widths 0,3 --draft intuit`: W0 16.8 → 17.1 ms/step,
W3 13.6 → 13.8 ms/step (73.8 → 72.3 tok/s), accepted 40/75 in both, **0 mismatches**.

### Live 32k turn tax (`--qsa --ram-kv`, intuit W3, 32 generated tokens, warm paired repeats)

| Cell | baseline | after |
| --- | ---: | ---: |
| prefill 32016 tokens | 39.90 / 39.93 s (802 t/s) | 39.59 / 39.61 s (809 t/s) |
| 32-token decode | 0.79 / 0.80 s (40 tok/s) | 0.42 / 0.43 s (74–77 tok/s) |
| HTTP wall | 40.75 / 40.78 s | 40.05 / 40.09 s |

First cold baseline run (44.03 s prefill) excluded; paired warm runs are consistent. After deploy, the same
32k prompt through `:8088` returned HTTP 200 with 815.7 prefill tok/s and 57.7 decode tok/s.

### Gates

| Gate | Result |
| --- | --- |
| `glslc -O --target-env=vulkan1.3` + `spirv-val` (dspark_attn, mmv6, moe_pair_order) | PASS; SORTED is SpecId 11 |
| `cargo build --release -p cherry-inkling2-vulkan -p bespoke-shell` | PASS |
| `selftest --filter kv / mmv6 / moe / dsd / topk` | **0 FAIL**; new pair_order permutation test 2/2 ok |
| full `selftest` | 0 FAIL lines; exits 1 at the pre-existing vision fixture VRAM budget (`no VRAM left for the KV pool`), unrelated to L-025 |
| `forward ref/short.tokens` bitwise vs baseline | IDENTICAL for default-off and `CHERRY_MOE_SORTED=1` |
| `spec-check ref/long` and `g2/deep32768` widths 0,3 | **0 mismatches** (also with `CHERRY_DSPARK_F16S=1`) |
| `state-check ref/long` | 8/8 bit-identical |
| `park-check --ctx 2048,16384` | 12/12 bit-identical |
| `spec-mt deep131072` | 259 problems on the new binary **and** on the baseline binary (pre-existing tie-drift, not a regression) |
| `e2e_stress.py --only 11` after deploy | **10 PASS / 0 FAIL** |
| `journalctl -b -k` since 23:00 | 0 GPUVM faults / ring resets / device loss (one benign `amdgpu` workqueue latency warning) |

Deployed via `deploy/install.sh` (no `/mnt/dura/inkling/lkg-L013` touch), `:8088` HTTP 200 on health,
a 303-token Rust-code prompt and the live 32k prompt. Adopted defaults: F-A/F-B/F-C and the bit-exact
AV removal; `CHERRY_DENSE_WGS_MIN=0`, `CHERRY_MOE_SORTED=0`, `CHERRY_DSPARK_F16S=0`.

## L-023c · zero-overhead F16_MOE cleanup: dead barrier removed, scale folds (Stage 23c)

2026-11-29. Built on `29c3ff7f`; only `engine/shaders/gemm2.comp` changed in the code diff (313 lines).
Service was stopped for all GPU runs. No deploy, no bundle regeneration, no `/mnt/dura/inkling/lkg-L013`
touch; `CHERRY_GEMM2_F16` default remains OFF. Kernel-kb:
`records/2026-11-29_l023c-zero-overhead-f16-moe_attempt01.md`.

### Change

- IQ3_XXS RAW decode folds `/64` into `db` when `F16_MOE`, and the FMT=9 RAW store drops its
  `1/64` prescale; FMT=6/7/8 and the direct `dq16()`/`dq8()` stores keep their old scales.
- The `(a+b)*64` per-step flush becomes `a+b`; the `64` is applied once to the MoE `scale` constant.
- X nonfinite sanitization is fused into the existing `Xt16` store loop; the thread-local `xcur[XS]`
  and its workgroup barrier are deleted. The store-to-math barrier before the packed-FMA loop remains.

### Gates (RX 6900 XT, production KV recipe, `CHERRY_RESERVE_MIB=1024`, service stopped)

| Gate | Result |
| --- | --- |
| `glslc -O --target-env=vulkan1.3` + `spirv-val`, generic + all engine specializations | PASS; generic barriers 4 -> 3; GU RAW9 barriers 4 -> 3 and `OpFMul` 6 -> 5; RAW0 3 -> 2 with FMul unchanged; RAW6/7/8, TK=32, DN10/11 validated; dense FP16=0/1 SPIR-V identical to HEAD; `mmv7` SPIR-V unaffected |
| `cargo build --release -p cherry-inkling2-vulkan` | PASS (1m 05s) |
| `RADV_DEBUG=shaders CHERRY_GEMM2_F16=1 forward ref/short.tokens /dev/null --chunk 64 --last-only` | `v_pk_fmac_f16` **3584** (448 per MoE gemm2 block), `v_pk_mul_f16` **512**, `ds_max_u32` 0, no scratch load/store/spill (only the prologue `p_init_scratch`), 3 NIR/ISA barriers in gemm2; GU shared **20,992 B** (20.5 KiB, 3 WGs/CU = 62,976 B), DN 26,112 B, dense FP32 16,384 B |
| Short dump, all 181 positions, F16=0 new vs pre-patch installed binary | **bit-identical** (sha256 `dbaff5214e047...`) |
| Short (`--chunk 64`) vs `ref/short.ref.f32` | F16=0 KL 0.003329 / top1 0.983425; F16=1 KL **0.003655** / top1 **1.000** / nonfinite **0**; ΔKL **+0.000326** <= 5e-4. Paired F16=1 vs F16=0: KL 0.003324 / top1 0.983425 / 0 nonfinite |
| Deep32768 (`--chunk 512 --stride 64`, 513 positions), F16=1 vs F16=0 | nonfinite 0, KL **0.001700**, top1 **0.990253**, kl_p99 0.018248 (L-023b band preserved) |
| `selftest --filter gemm`, `selftest --filter vision`, full `selftest` (F16=1) | gemm filter exits 0 / 0 FAIL (no case names match the substring); vision **6/6**; full selftest 0 FAIL lines, exit 1 only at the pre-existing final extra-engine-boot VRAM exhaustion (L-022) |
| 32k prefill A/B, `AUX_NO_REPLAY=1`, `forward deep32768.tokens /dev/null --chunk 512 --last-only`, 0,1,1,0 after a discarded warm-up | F16=0 **54.83 / 55.05 s** (median 54.94); F16=1 **54.36 / 54.44 s** (median 54.40): **-0.98 %**, below the >=3 % adoption bar |

**Verdict: default stays OFF; no deploy.** The cleanup is numerically exact in band and removes the dead
barrier and one multiply per output, but the fresh interleaved speedup is <1 %, not the required 3 %.
`engine.rs`, defaults, configs and bundles are untouched. `:8088` was restarted via
`inkling2_bespoke start` with the unchanged installed binary; `/health` returned `{"status":"ok"}` and
`/v1/models` listed `inkling-2-mini`.

## L-024d · parallel QSA union metadata + D-DET selection: speed gate green, spec-check still not lossless (Stage 24d)

2026-11-29 (UTC). Built on `4ce48771`; `inkling2_bespoke stop` before every GPU run. Kernel-kb:
`records/2026-11-29_l024d-parallel-qsa-union_attempt01.md`. No `engine.rs` / config change, no bundle
regeneration, no `:8088` restart with a new binary, `/mnt/dura/inkling/lkg-L013` untouched.

### Implementation

- `qsa_union.comp`: the thread-0 serial scan is replaced by a 256-thread parallel gather/bitmap/scan/
  emit pipeline. All four `bm[4][2048]` rows are cleared (all four are OR'd on every read); `wmax`
  bounds counting to the active word frontier; contiguous 8-word chunk ownership preserves the old
  word-major, bit-ascending entry order; `[sU, 32*nu)` is zeroed because `attn_qsa_u` reads every
  entry of the last chunk. Saturating `pos < max_entries` and `min(8+32*nu, 8+max_entries)` are
  explicit. LDS 32,844 B, one WG, push layout 48 B unchanged. `cs2[16]`/`gl_NumSubgroups` keeps the
  prefix safe for wave64 and wave32; `subgroupAdd` is called in uniform control flow (the first
  draft called it inside `if (subgroupElect())`, which produced wrong prefix totals on RADV).
- `attn_qsa_u.comp`: T2 only — `VT[16][128]` → `VT[16][129]` breaks the stride-128 bank alias,
  LDS 28,864 → 28,928 B (2 WGs/CU at the 32 KiB cap). T1 was rejected by audit (row-less `acc2`
  would overwrite earlier rows) and was **not** applied.
- `qsa_sel.comp`: D-DET emission restored as a workgroup-uniform quad-iteration prefix scan
  (`iters = ceil(nblk_g/1024)`, parity-double-buffered `ssw[2][8]`), strictly-above ascending then
  threshold-tie ascending (lowest block wins), `-1` pad. Pass 4 shares `s_pre`/`par` with pass 3.
  `tools/qsa_sel_replay.py` now checks exact order and exits nonzero on a mismatch.

### Gates (RX 6900 XT, p0, `CHERRY_KV` p0 recipe, `CHERRY_RESERVE_MIB=384`)

| Gate | Result |
| --- | --- |
| `glslc -O --target-env=vulkan1.3` + `spirv-val --target-env vulkan1.3` (3 changed shaders) | PASS; `qsa_union` LocalSize 256, push offsets 0/8/16/24/32/36/40/44 (48 B), `attn_qsa_u` final `scale` at 144 B |
| `cargo build --release -p cherry-inkling2-vulkan -p bespoke-shell` | PASS |
| `selftest --filter kv` | **0 FAIL**; dense→sparse tail clear, sparse frontier (`wmax` word 2047), empty-on-dirtied-header, nrow 1/5 fail-closed, OOB `b=nblk`, block 65535, 513-tail, 50× D-DET tie fixture, 7-format union parity all pass |
| `spec-check ref/long --prompt 300 --steps 64 --widths 0,3 --draft intuit` (u=1) | **0 mismatches** |
| `spec-check ref/long --prompt 2040 --steps 64 --widths 0,3 --draft intuit` (u=1, ×3) | **22 mismatches every run**, identical first divergence (gen 42) and dlogits — deterministic but not lossless |
| `spec-check g2/deep32768 --prompt 32000 --steps 64 --widths 0,3 --draft intuit` (u=0 and u=1, ×3 each) | **27 mismatches every run**, identical first divergence (gen 37) per arm — the L-024c 27/0/48 flake is gone, but zero mismatches is not reached |
| `journalctl -b -k` since 23:18:10Z | 0 `amdgpu` faults/timeouts/resets/device-loss lines (one benign `dm_irq_work_func` CPU-hog notice) |

### 32k A/B (`AUX_PROF=1`, W=3, 64 emitted tokens, two interleaved runs per arm)

Per-emitted-token profiler values converted with each run's accept histogram:
u=0 rounds `10+13+3+5=31` (×2.0645), u=1 rounds `12+12+3+5=32` (×2.0). Values are medians.

| Cell (ms/verify-round) | union=0 | union=1 | L-024c baseline |
| --- | ---: | ---: | ---: |
| `qsa_union` | - | **0.219** | 21.160 |
| `attn_qsa_u` | - | **5.810** | 5.906 |
| window `attn_qsa` | 7.559 (selected+window) | 1.017 | 1.047 |
| union chain | 7.559 | **7.046** | 28.112 / baseline 7.738 |
| total GPU sum | **32.460** | **31.920** | 32.978 |
| total wall | **41.084** | **40.400** | 41.271 |

Speed gates are met: `qsa_union` ≤ 0.25 ms, no `attn_qsa_u` regression, chain 7.046 < 7.738,
total GPU/wall faster in both medians. Correctness gates are **not**: the pre-existing depth
spec-check mismatch class (recorded in L-024c for union=0 as 27/50/0) is made repeatable by D-DET
but remains 22 at prompt 2040 and 27 at 32k, both arms. Root-causeing that losslessness bug is a
separate prerequisite, outside the L-024d shader work.

**Verdict: REJECT for deployment; `CHERRY_QSA_UNION` stays default OFF.** The 100x metadata win and
the chain win are real, but the oracle is not green at depth. Reopen only after the 2040/32k
spec-check mismatch is fixed and three fresh repeats reach 0 mismatches in both arms. No live
speed table was collected because the deploy precondition failed.

## L-024e · D-UNION token-identical bisect: default ON, deployed (Stage 24e)

2026-11-29 (UTC). Built on `a51e13d8`; exclusive GPU, service stopped for offline runs; deployed via
`deploy/install.sh`. `/mnt/dura/inkling/lkg-L013` untouched (sha256 `c0accf3b…` before and after).

### Bisect of the 22 (2040) / 27 (32k) W=0↔W=3 mismatches

A temporary env-gated token dump in `spec-check` (removed before the final build) compared full
greedy streams at prompt 32000, 64 steps, `--draft intuit`: W=0 u=0 and u=1 are both
`c4b871c6…` (63 tokens); W=3 u=0 and u=1 are both `7733f90a…` (63 tokens) — **0 diffs between
union off/on**. Both arms still show the pre-existing W=0↔W=3 drift (27 mismatches, first
divergence gen 37), so D-UNION is exact and the mismatch is a separate issue.

At 2040 the same 22 mismatches (first divergence gen 42, dlogit 5.55e0) survive
`AUX_NO_REPLAY=1`, `CHERRY_QSA_KB=0`, `AUX_NO_MMV7=1`, `AUX_NO_MMV3=1`, both batched-matvec
toggles together, `CHERRY_QSA_SHORT=0` and `CHERRY_MOE7=0`. Width sweep: W=1 **0/64**, W=2/3/4
**22/64**. With no QSA indexer at all (dense, VRAM pool, 1040/1088 pages): W=3 **0/64**,
max |dlogit| 1.89e-1. Root cause: a **pre-existing QSA-path-only, batch-shape-dependent logit
drift in speculative verify**, which flips near-ties at depth (pos ~2082 / ~32037); it is not
the replay cache, mmv3/mmv7 batching, qsa_k's sliced shape, the short-context bypass, grouped
MoE or D-UNION. D-DET removed the run-to-run flake only. A 0-mismatch depth oracle remains a
separate prerequisite for lossless speculation, not a regression of this change.

### Gates

| Gate | Result |
| --- | --- |
| `cargo build --release -p cherry-inkling2-vulkan -p bespoke-shell` | PASS |
| `CHERRY_QSA_UNION` default | ON with `=0` escape hatch (`engine.rs`); SPEC.md D8 updated |
| live `:8088` 303-token Rust prompt | HTTP 200, `prompt_n=303`, 114.9 decode tok/s, draft 40/17 |
| live `:8088` 32k (`"word "*32000`, 32 tokens) | HTTP 200, **788.99 prefill / 22.37 decode tok/s**, draft 25/22 |
| `e2e_stress.py --only 11` | **10 PASS / 0 FAIL** in 26 s (fork 3, detach 6, 0 hard/panic lines) |
| `journalctl -b -k` since 00:50Z | 0 amdgpu faults / timeouts / resets / device loss |

**Verdict: ADOPTED.** D-UNION is token-exact; L-024d's speed gates hold; live gates green. The
W=0↔W=3 drift stays open as an independent correctness item.


## L-027 · Card A device handoff + Card B fused router / packed controls — bit-exact, OPT-IN (Stage 27)

2026-11-29 (UTC). Built on `92ce4d8444`; the D-DET hunk of §2 was already in `a51e13d8` and was
not touched. Exclusive GPU; inkling2 service stopped for all offline runs. New shaders:
`router_fused.comp` (mmv-F32 mirror + relay + router tail, VMM atomics), `ctrl_down_packed.comp`,
`ctrl_post_packed.comp`, `dspark_handoff.comp` (H0 anchor / H1 gather / H2 greedy publish).
Host: `submit_many`, `plan_batch`, `pending_seal` + `cb_retire`, pinned Q4_K `token_embd` with
+64 slack and `TensorInfo` geometry validation, effective-choice (`mmv_eff`) arm bits in the replay
key, and 16-word `hand` per microbatch.

### Correctness gates (all 0 FAIL)

| Gate | Result |
| --- | --- |
| glslc `-O --target-env=vulkan1.3 -Ishaders` + `spirv-val --target-env vulkan1.3` | 4/4 new shaders PASS |
| `router_fused` SPIR-V constants | `OpMemoryModel … Vulkan` + both VulkanMemoryModel capabilities, `OpMemoryBarrier %uint_5 %uint_3400`, `OpAtomicIAdd` scope `%int_1` semantics `%uint_72` (0x48), `OpAtomicExchange` `%uint_68` (0x44) — verified after the final edit |
| `selftest --filter l027` | H0/H1 vs CPU Q4_K dequant + rmsnorm, H2 truth table, router_fused n=1/4/8 vs `mmv`+`router.comp`, ctrl_packed n=1/2/4/16 vs 3+3 originals: **0 mismatches** |
| H0 rounding caveat | RDNA2 `v_sqrt_f32`/sum can land 1 ULP off Rust on rare anchors; the selftest allows 3 ULP for H0 only, while H1/H2/router/ctrl remain bitwise; greedy token identity is unchanged |
| `spec-check` 300 / 2040, widths 0,1,2,3,4,7, default vs all three opt-ins | 0 mismatches in every cell; accept lengths identical |
| `spec-check` deep32768 prompt 32000, widths 0,3 | 0 mismatches (max |dlogit| 5.84e0, the deployed baseline value) |
| KVarN recipe + tail=1024, deferred-seal path, handoff off/on | 0 mismatches; no lost seal CB |
| `journalctl -k` during all GPU gates | 0 GPUVM faults / page faults / ring resets / device wedged |

A selftest caught and fixed a real bug before adoption: fused Phase 3 wrote routing weights into
`p.w` (the router weight tensor) instead of `p.rw`. The counter relay is zeroed inside each CB and
the winner is elected by one Device-scope AcquireRelease RMW; no invocation waits on another WG.

### Wall A/B, RX 6900 XT (96 steps @ prompt 300, 32 steps @ 2040/32k, n=1 W=0 and W=3)

| Cell | before ms/step (n=1 / W=3) | after, all opt-ins (n=1 / W=3) | tok/s W=3 before → after |
| --- | --- | --- | --- |
| 300 | 13.4–13.6 / 14.7–14.8 | 14.0–14.1 / 16.0–16.2 | 67.8 → 62.3 |
| 2040 | — / 13.6 | — / 14.6 | 73.5 → 68.4 |
| 32000 | 17.2 / 18.9 | — / 19.1 | 52.8 → 52.5 |

Isolated 96-step 300 sweep: `router=0,ctrl=0` 14.7 ms/step (W=3), `router=1,ctrl=0` 16.1,
`router=0,ctrl=1` 14.7, `router=1,ctrl=1` 16.0. `AUX_PROF=1` GPU-time sum is 11.96 ms/step —
these rounds are GPU-bound, so removing host round-trips does not pay. **No card met the
≥ −0.30 ms/keep threshold**: all three are bit-exact but not wins on this bundle.

**Verdict: LAND, DEFAULT OFF (opt-in only).** `CHERRY_ROUTER_FUSED=1`, `CHERRY_CTRL_PACKED=1`,
`CHERRY_SPEC_HANDOFF=1` each enable one card; unset keeps today's byte-current paths. No feature
was flipped on without a measured win. Revisit router fusion only after profiling its extra
relay/barrier cost against the 240-unit budget; the plan's earlier +1.1 ms reading was from the
pre-fix build whose fused tail accidentally skipped `rw` publication.

### Live deploy gates (defaults, after `deploy/install.sh` + restart)

| Gate | Result |
| --- | --- |
| `:8088` 303-token Rust prompt | HTTP 200, `prompt_n=303`, 106.16 decode tok/s, 453.9 prefill tok/s |
| `:8088` 32k prompt (`"word "*32000`) | HTTP 200, `prompt_n=32016`, **814.17 prefill / 67.84 decode tok/s**, draft 27/21 |
| `e2e_stress.py --only 11` | **10 PASS / 0 FAIL in 30 s** (fork 3, detach 6, no panic/NaN/hard errors) |
| `/mnt/dura/inkling/lkg-L013` | untouched (mtimes 2026-11-26 17:20, core sha256 `c0accf3b…`) |
| `journalctl -k` through deploy + live runs | 0 GPUVM faults / ring resets / device wedged |

## L-028 · KVarN v2: BeeLlama dual-axis balancer parity, lossless f16 sink tile, default WHT (compile gates only)

2026-11-29 (UTC). Implemented from the KVarN v2 plan; **no GPU runs in this worker** (the coordinator owns
the service / GPU oracle). Engine + shaders + selftest fixtures updated coherently:

- `kvarn_seal.comp`: immutable 128x129 f16 tile in LDS (~39.2 KiB total), exact `kvarn.cu` mean-centered
  unbiased std, `1e-3/1e3` std clamp, `[-0.3,10]` log clamp, 16 alternating Gauss-Seidel passes, a
  warp-free min/max tree with the CUDA `<=` best-iterate rule at epsilon `1e-8`, single-pass f16-axis
  quantization with a `1e-10` scale floor; packers unchanged. `roundEven` per plan (CUDA `roundf` rounds
  ties away from zero — a deliberate divergence to revisit if a bit-parity oracle requires it).
- Tail / batch now f16 (fmt 7): `kv.glsl`, `kv_tail.comp`, `kvq.comp`, `KvCfg::spec()` / `bkv_bytes()` /
  format helpers. `tail_idx()` pins positions < 128 in permanent slots and cycles the rest; every shader
  reader, the sealer, `engine.rs` audit path and the selftest mirror that map. `tail_cap()` reserves the
  128 pinned slots on top of the full ring capacity; `seal_upto()` never seals tile 0 and checks the ring
  window against `tail_cap - 128`.
- KVarN pool reads start at tile 1 (`key >= 128 && key < sealed`); tile 0 always comes from the f16 tail.
- WHT default ON for KVarN (`rot_mask` bit for `f >= 12`); `CHERRY_KV_ROT=0` still disables it.
- Selftests: KVarN fixtures use fmt 7 batch cells, sealed tile 1, pinned tile 0, `tail_cap >= 384`;
  `kv_tail` checks both wrapped ring rows and a pinned sink row; f16 paths added to the kvq / dequant
  format sweeps.

### Verification performed

| Gate | Result |
| --- | --- |
| `glslc --target-env=vulkan1.2 -O` + `spirv-val --target-env vulkan1.2` on all 8 modified shaders | 8/8 PASS, 0 errors |
| same 8 shaders at the build script's `vulkan1.3` target | 8/8 PASS, 0 errors |
| `cargo build --release` (compiles all shaders via `build.rs`) | PASS, 0 errors / 0 warnings |

GPU correctness (KL / seal SNR, spec=2 0.00e0 drift, 0 GPUVM faults) and speed gates are **not yet run**;
verdict PENDING the coordinator's GPU selftest + benchmark pass.

## L-029 · Exact m-row verify + confidence-gated adaptive DFlash-2 W (compile gates only)

2026-11-29 (UTC). Implemented from the wave-1 secondary plan; **no GPU runs in this worker** (the coordinator owns
the GPU oracle). Changes:

- `write_tick` / `segment_cb`: spec==2 verify uses exact `n.min(NMAX)` / `nout.min(NOUT)` buckets, so W=2/4/5/6
  verify m=3/5/6/7 rows instead of padding to 8. `spec` is threaded through `plan_batch` so the tick and the
  replayed CB use the identical bucket.
- DFlash-2 draft CB cache keys dedup to `(0, dev)` — `record_dflash2` is w-independent.
- `dflash2_select.comp` writes the T=1 softmax probability of each slot's chosen candidate to
  out_q[112..119] (no push-constant layout change); `out_q` / `out_q_rb` and their copy grew to 119 floats;
  the selftest checks the seven confidences against a CPU T=1 softmax.
- `adaptive_w` / `adaptive_w_thresh` (`CHERRY_ADAPTIVE_W`: unset/"0" off, "1" = 0.22, f32 in (0,1] explicit):
  adaptive DFlash-2 disables the device handoff so serve / spec-check take the host split path, truncate drafts to
  the chosen `w`, verify `1+w` rows and count `draft_n` with that `w`. spec-check prints average chosen W.

### Verification performed

| Gate | Result |
| --- | --- |
| `glslc --target-env=vulkan1.2 -I engine/shaders` + `spirv-val --target-env vulkan1.2 --scalar-block-layout` (`dflash2_select.comp`) | PASS, 0 errors |
| `cargo test -p bespoke-sdk-sample -p bespoke-sdk-serve -p bespoke-cherry-inkling2 --lib` | 35 passed / 0 failed |
| `cargo build --release` | PASS, 0 errors |

GPU correctness (greedy spec-check bit-exactness, adaptive acceptance, tok/s) is **not yet run**; verdict PENDING
the coordinator's GPU oracle.

## L-030 · SiTU epilogue fused into ungrouped mmv6 MoE gate_up (compile gates only)

2026-11-29 (UTC). No GPU runs in this worker (the live service owns :8088); no commit.

- `situ.glsl` holds the exact SiTU math, included by both `situ.comp` and `mmv6.comp` (bit-identical expression).
- `mmv6.comp` gains `SITU` (constant_id 12) and two appended push floats (beta, lb): 104 -> 112 B, LDS unchanged.
  With SITU=1 the low/high 32 lanes of each wave64 subgroup decode gate row r / up row ff+r, swap the f32 dot via
  `subgroupShuffleXor(acc, 32)`, apply SiTU and write `b.act`; grid and weight traffic are unchanged. The old
  gfx803 dead-end (fusing into the *down* stage) multiplied transcendental work; this fusion computes each element once.
- `mmv_moe_situ` is wired only into the ungrouped gate_up path; `gemm_moe`, `mmv7_moe` and the down projection keep
  their separate situ dispatch. Default on, `CHERRY_NO_SITU_FUSE=1` restores the old pair in the same binary.
- Selftest case `--filter situ_fuse` compares unfused (mmv6 + situ) against fused on real k=2304 / ff=1152 /
  8-pair gate_up weights, bit-for-bit.

### Verification performed

| Gate | Result |
| --- | --- |
| `glslc -O --target-env=vulkan1.3` + `spirv-val` on `situ.comp`, `mmv6.comp` SITU=0 and SITU=1 | PASS, 0 errors |
| `cargo test --lib` / `cargo build --release` | 7 passed / 0 failed; build clean |
| static row coverage (RPW 8/16/32 x waves 1/2/4/8, ff=1152) | gate and up rows each covered exactly once |

GPU bit-parity, decode/prefill speed and the A/B toggle remain PENDING the coordinator's oracle; verdict PENDING.

## L-031 · mmv6_moe_dedup cold-cache diagnosis + UNR specialization (GPU-verified, no engine wiring)

2026-11-29 (UTC). Throwaway harness `/tmp/deduptest.c` only; no `.rs` file and no live service touched.

- The 1.00x in `dedup_bench_final.log` was a hot-cache artifact: `bench()` used `ne=2` (3.88 MiB FMT=9 / 2.86 MiB
  FMT=11 buffers), `WAVES=4` and `UNR=0`, so both distinct pipelines replayed resident weights.
- New `cold` mode: 128 experts x 2 rotating layers (496.2 / 364.6 MiB), 32 pairs -> 20 unique, 64 -> 38, production
  WAVES 8/1 and UNR=1. Median GPU timestamps, mmv6 vs dedup U1: 0.7879 / 0.7879 and 1.5563 / 1.5557 ms (FMT=9,
  MAXR=4); 0.3936 / 0.3935 and 0.7134 / 0.7160 ms (FMT=11). Rolled dedup U0 is 1.0956 / 2.1772 ms on FMT=9
  (0.61-0.72x of U1).
- `mmv6_moe_dedup.comp` gains `UNR` (constant_id 8, default 1), the same rolled/unrolled superblock loop as mmv6.
  Pipelines specializing only ids 0..7 keep the default; no host wiring was added.
- Why no win: `group_dot_shared` evaluates all `MAXR` pair slots even when `pair_count < MAXR` (80 / 160 slot dots
  for 32 pairs at MAXR 4 / 8), spending the saved weight traffic on inactive pairs.

### Verification performed

| Gate | Result |
| --- | --- |
| `glslc -O --target-env=vulkan1.3 -Ishaders` + `spirv-val --target-env vulkan1.3 --scalar-block-layout` on `mmv6.comp` / `mmv6_moe_dedup.comp` | PASS, 0 errors |
| `/tmp/deduptest diff` (UNR=1 on both) | ALL BIT-IDENTICAL: 0 failing cases |
| `REF_UNR=0 DEDUP_UNR=0 /tmp/deduptest diff` | ALL BIT-IDENTICAL: 0 failing cases |
| `/tmp/deduptest cold` (8 shapes x 3 pipelines, medians of 24 interleaved dispatches) | 1.00x mmv6 vs dedup U1; U0 0.61-1.16x |

Verdict: UNR=1 kept as the dedup default (required for parity); no dedup speedup demonstrated and no engine wiring.
Kernel record: `kernel-kb/records/2026-11-29_mmv6-moe-dedup-cold-bench_attempt01.md`.

## L-032 · mmv6_moe_dedup: compile-time pair-count specialization (GPU-verified, no engine wiring)

2026-11-29 (UTC). Throwaway harness `/tmp/deduptest.c` only; no `.rs` file and no live service touched.
Follow-up to L-031's cold diagnosis: `group_dot_shared` used to compute all `MAXR` pair slots for
every item, so the weight traffic saved by dedup was spent on inactive pairs.

- New `mmv6_moe_dedup_body.glsl` is the unchanged per-format dequant/dot body with `PAIR_N` as a
  preprocessor constant. `mmv6_moe_dedup.comp` instantiates it for `PAIR_N = 1..8` and dispatches
  once per workgroup on the uniform `pair_count` (both UNR branches); inactive slots now execute
  zero dots. `MAXR >= N` guards let specialization drop unreachable instances.
- A runtime loop bound or a `pi < pair_count` guard inside the dot loop is NOT bit-exact: RADV
  changes FMA contraction and produces 1-4 ULP differences even though active pairs run the same
  expression. Compile-time `PAIR_N` restores bit-identity.
- `spirv-val` and `RADV_DEBUG=shaderstats` clean: 0 spills / 0 scratch, 64 VGPRs (NVFP4) and 120
  VGPRs (IQ3); FMT11 MAXR=4 code size 20,380 -> 10,296 B after the `MAXR` guards.

### Verification performed

| Gate | Result |
| --- | --- |
| `/tmp/deduptest diff` (UNR=1) | ALL BIT-IDENTICAL: 0 failing cases |
| `REF_UNR=0 DEDUP_UNR=0 /tmp/deduptest diff` | ALL BIT-IDENTICAL: 0 failing cases |
| `/tmp/deduptest cold` (8 cells, 3 pipelines, medians of 24 interleaved dispatches) | U1 1.00x vs mmv6 in all cells; U0 1.92-2.00x on FMT11, 0.97-0.98x on FMT9 |

Verdict: inactive dots eliminated with 0 bit-differences; the production UNR=1 path is still 1.00x
cold (duplicate routes already hit cache in mmv6), while the rolled UNR=0 path now wins up to 2.00x
on NVFP4. No default flip, host wiring or deploy. Kernel record:
`kernel-kb/records/2026-11-29_mmv6-moe-dedup-paircount-specialization_attempt02.md`.

## L-033 · P5 MoE weight dedup wired: router_dedup + mmv6_moe_dedup (GPU selftest green, no deploy)

2026-11-30 (UTC). `engine/src/engine.rs` + `engine/src/selftest.rs` only; no shader file and no live
service touched. Wiring of the shader pair verified in the scratch differential (router_dedup
576/576 bit-identical dispatches vs router.comp; mmv6_moe_dedup 66/66 cases 0 bit-different, cold
DRAM 2.17x at 32 pairs / 2.23x at 64 pairs on FMT=11 with MAXR=4, WAVES=2, UNR=0).

- New toggles: `CHERRY_NO_MOE_DEDUP=1` opts out (default ON), `CHERRY_MOE_DEDUP_GU=1` opts IN the
  gate_up arm (IQ3_XXS, fused SiTU, measured 1.00x - A/B only).
- Gate: ungrouped decode/verify batches with `2 <= n <= 8` (`!pf`, `!grouped`, `!emu`, router_fused
  arm off). At the router site `router_dedup` replaces the router.comp dispatch (exact 1D grid
  `(n,1,1)`, host-contract assert `n_exp == 128 && top_k <= 16 && n * top_k <= 64 && MAXR == 4`,
  explicit `rec.barrier` before the indirect consumers); at the gemm_down site the NVFP4
  (fmt 11) ungrouped dispatch becomes `mmv6_moe_dedup` indirect `[11, G, 1, 2, 128, RPW, 0, 4, 0]`
  off `dedup_items_dn[1..3]`. Other formats and every other path (prefill, grouped mmv7, n = 1,
  n > 8, router_fused) stay 100% untouched.
- `Bufs` gains a dedicated boot-zeroed `dedup_rdone` (NEVER shared with router_fused's `rdone`),
  `dedup_items` (2 KiB, header + <= 64 items), `dedup_items_dn` (header only) and `dedup_list`
  (64 indices), all on the `bar` arena and included in the AUX_POISON_SCRATCH zero set.
- Selftest `--filter moe_dedup`: router_dedup + mmv6_moe_dedup vs router.comp + mmv6 on real
  blk.0 weights (NVFP4 down 1152x2304, 128 experts resident), n = 4 / n = 8: ids, rw and every
  down float bit-compared, plus the worklist (headers, ascending experts, 4-pair item splits,
  pair-list coverage) and the rdone reset.

### Verification performed

| Gate | Result |
| --- | --- |
| `cargo build --release --bin cherry-inkling2-vulkan` | clean (one rebuild initially blocked by another worker's mid-edit `gemm_mmq.comp`, green once it settled) |
| `selftest --device 03:00.0 --filter moe_dedup` | n=4: ids 0, rw 0, down 0/73728 bit-different, 30 items, table+rdone ok; n=8: ids 0, rw 0, down 0/147456 bit-different, 49 items, table+rdone ok |

Verdict: bit-exact wiring behind a default-on toggle on the verified NVFP4-down gate only; speed
(`bench-depth` n=4/8 A/B) and `spec-check` are the coordinator's oracle, verdict PENDING. No
deploy.

## L-034 · Prefill wave 8: situ_q8.comp (fused SiTU + Q8_1) + conv_precombine.comp (compile gates only)

2026-11-30 (UTC). `engine/shaders/situ_q8.comp` + `engine/shaders/conv_precombine.comp` (new) +
`engine/src/engine.rs`; no live service, no GPU run. Both shaders are promoted byte-verified
prototypes from `/tmp/prefill_conv_situ.c` (full active-buffer byte compare against the unmodified
repo shaders, incl. the conv state): situ_q8 -30.36 ms @ 4k chunk 2048 / -5.85 ms @ 4k chunk 1024;
conv_precombine -16.12 ms @ 4k chunk 1024, neutral at 2048.

- `situ_q8.comp` = `situ` + the `x_quant` gemm_moe(down) would run, in ONE wave64 workgroup per
  (row, expert) pair (grid `(1, n*top_k, 1)`): SiTU in registers, then x_quant.comp's exact 4-lane
  max/sum xor-1/xor-2 reductions, round/clamp and 40-byte Q8_1 block layout into `b.xq`. Wired in
  `visit` replacing the `situ` dispatch iff prefill && the down tile will take XQ = 1 (gemm_moe's
  own predicate: `mmq_on(fmt) && tn in {64,128} && tx == 16 && mmq_xq()`) && `ff % 32 == 0 &&
  ff <= 2048` && the xq-buffer fit; `gemm_moe` gains an `xq_pre` flag (assert `xq_pre -> xq`) that
  skips its internal `x_quant`. Every other situ consumer is untouched: decode mmv6 / grouped mmv7
  keep the `situ` dispatch, the fused dedup / mmv6_situ epilogues keep writing `b.act`, and emu
  never sets `prefill`. Toggle: default ON, `CHERRY_SITU_Q8=0` A/B.
- `conv_precombine.comp` pre-sums the top-k `b.dn` rows into one scratch matrix with conv.comp
  xin()'s ascending-e accumulation, so the post-FFN conv's mode 0 + mode 1 pair runs flags = 1
  (mode 1's commit re-reads the same combined rows). Gate in `Engine::conv`: MoE combine conv,
  64 < n <= 1024 (n <= 64 runs conv mode 2, untouched; > 1024 measured neutral), top_k <= 8,
  ch % 4 == 0, scratch fits - any miss keeps the flags = 3 pair. Toggle: default ON,
  `CHERRY_CONV_PRECOMBINE=0` A/B. Scratch = `b.act` (aliasing audit: every comb conv is recorded
  in the same visit strictly after the down dispatch that consumes act, command order + recorder
  barriers; `b.act` is a distinct arena slice from `dn` (= `gu`), `xq`, `xn`, `rw`, `x`, `y`, the
  conv state; vision's L-015 carve-out of act/gu runs strictly BETWEEN passes, host-side wait,
  never in a recorded CB; the deferred mix_a_conv comb (n <= 8) never reaches this branch).
- The third wave-8 candidate (skip the empty `conv_rewind` on no-rewind verify CBs) is NOT taken:
  the guard is runtime-dynamic (`GU32(spec)[3]`, host flips `ctl[3]` per submit) and the replay
  cache key carries no rewind bit, so no CB variant is statically rewind-free; recording without
  the dispatch would need a cache-key split plus per-submit proof on both the handoff (draft +
  verify in one submission with the flag still armed) and host paths, against the L-019a
  stale-flag poison story. Comment at the dispatch site in `record_into`; adoption needs
  `spec-check` + `bench-depth` A/B.

### Verification performed

| Gate | Result |
| --- | --- |
| `glslc -O --target-env=vulkan1.3 -Ishaders` + `spirv-val --target-env vulkan1.3` (situ_q8, conv_precombine) | both compile, both valid |
| `cargo build --release` (workspace: engine lib + bin; after `touch engine.rs`) | clean, 0 warnings (23.9 s), `build.rs` registered both SPIR-V blobs in the generated `spirv.rs` |

Verdict: bit-exact-by-construction wiring (byte-verified prototypes) behind default-on toggles;
full-model verify + `bench-depth` 4k chunk 1024/2048 A/B and `spec-check` are the coordinator's
oracle, verdict PENDING. No deploy, no GPU run performed here.

## L-035 · kvq.comp f16/bf16 batch stores vectorized to uvec4 (promoted)

2026-11-30 (UTC). `engine/shaders/kvq.comp`: the fmt 0/7 (bf16 / f16) store loop writes the 32 packed
halves as 4 `uvec4` stores instead of 16 scalar u32 stores (`global_store_dwordx4`); host-reported
microbench 114 -> 517 GB/s (4.5x), -13.72 ms @ 4k, 0 bit-diffs (kernel-kb
`records/2026-11-30_kvq-vec-f16-store_attempt01.md`). Alignment is structural, not data-dependent:
fmt 0/7 cells are 256 B (`kv_cell`), the batch plane stride a multiple of 2048 B, `bkv` arena-aligned
to 256 B, so every thread's `blk * 64` window is 16-B aligned and the `U4` reference satisfies
`buffer_reference_align = 16`. Row addressing (tick rows for any n, kv head, blk, KVarN-f16 batch
cells) and the q8_0 / nibble / scale paths are untouched; the SWA ring wrap lives in the ring writers,
not in this shader. `/tmp/kvq_base.comp` == repo pre-edit (verified identical), `/tmp/kvq_vec.comp`
diffed to exactly this loop. Selftest coverage: the `kvq` byte-exact loop already runs fmt 0 and 7
against the CPU cell model.

### Verification performed

| Gate | Result |
| --- | --- |
| `glslc -O --target-env=vulkan1.3 -Ishaders` + `spirv-val` (kvq, plus router_dedup after a comment-only fix) | compile + validate green (module-level validation; spec constants only fold branches) |
| `cargo build --release` | clean, 0 warnings |

No GPU run, no deploy (zero-GPU task). Adversarial audit of the L-033/L-034 additions
(router_dedup, mmv6_moe_dedup*, mix_a_conv, mix_b, situ_q8, conv_precombine, kvq + engine/selftest
wiring) found no bounds, aliasing, barrier or spec-constant defect; only the router_dedup Phase 1
comment ("both wave64s compute the same winners") was wrong about wave 1 (it sees experts 64..127
only; its winners are never published) - comment fixed, SPIR-V-relevant code unchanged.

## L-036 · mix_b exact 9 x 256 output tiling - 4x overlap killed (zero-GPU, pending A/B)

2026-11-30 (UTC). mix_b Opt 1 from the verify-tiling audit. `engine/shaders/mix_b.comp`:
`uint i = sl * 64u + t * 4u` -> `sl * 256u + t * 4u` (a 64-lane wave64 with vec4 lanes covers 256
channels; stepping by 64 made tiles `c/64-3 .. c/64` redundantly read + write every channel of
[256, D) four times and recompute the softmax/Gram coefficients in all 36 tiles per row), and the
`(sl & 3u) == 0u` commit gate is dropped - with the exact partition every `r == 0` tile commits its
own 256 channels, so the 9 tiles still cover [0, D) exactly once (per-lane `commit()` calls and the
loads-before-stores ordering per thread are unchanged). Host: `engine/src/engine.rs` `K::mixes` drops
`grid_b` (phase 2 dispatched 36 tiles) and runs phase 2 on the same exact grid `(n, D/256)` as phase 1;
`const _: () = assert!(D % 256 == 0)` beside `pub const D` (D = 2304 = 9*256 - a tail tile would make
the commit spill past D). `engine/src/selftest.rs`: the `mix_a_conv` and `mix32` differentials now
dispatch wave64 phase 2 at `(n, D/256)` too. `mix_b_32` untouched (already an exact 32-channel
partition). Bit-exact by construction (coefficients are sl-independent per row; the removed writers
wrote identical values), NOT yet GPU-verified: gates = selftest `mix_a_conv` + `mix32` bit-diff, then
AUX_PROF verify profile (kernel-kb `records/2026-11-30_mix-b-exact-output-tiling_attempt01.md`;
projection 1.43 -> ~0.75 ms mix_b/verify at n = 4/8).

### Verification performed

| Gate | Result |
| --- | --- |
| `glslc -O --target-env=vulkan1.3 mix_b.comp` + `spirv-val` | green; OUT_DIR `.spv` byte-identical to the standalone output |
| `cargo build --release -p cherry-inkling2-vulkan` | clean, 0 warnings, workspace binary relinked |

No GPU run, no deploy, live service untouched (zero-GPU task).
## L-037 · mmv7_q8_dot4: Q8_0 x Q8_1 v_dot4 verify GEMVs behind CHERRY_MMV7_Q8_DOT4 (zero-GPU, pending A/B)

2026-11-30 (UTC). Prototype `task-6382` (`/tmp/mmv7_q8_dot4.comp`, `/tmp/mmv7_q8_dot4_test.c`,
`/tmp/mmv7_q8_dot4_compile.sh`): Q8_0 weights x the engine's `Q8_1` activations on 8x
`dotPacked4x8EXT` (`v_dot4_i32_i8`) per 32-weight block + ONE `fma(float(int_dot), d_w * d_x, acc)`
per token - no LUT, no nibble unpack, no dequant work. The chunk's activation blocks are staged in
LDS (SG = 64, RPW = 4, XLD = 1: 3 KiB at NB = 4, 6 KiB at NB = 8, two barriers per chunk).
Cold-DRAM 1 GiB rotating pools, RX 6900 XT: 441-442 GB/s (87 % of 507) at NB = 4 and 399-414 GB/s
(79-82 %) at NB = 8; -0.95 ms/verify @ n = 4, -2.40 ms @ n = 8; 0 spills; cpuQ8 parity relL2 8.1e-8
PASS; row0 bit-identical n = 1..8 (the NB = 8 pipeline serves any n <= 8).

Files: `engine/shaders/mmv7_q8_dot4.comp` (new, verbatim prototype; standard mmv7 128-B push prefix,
`p.tick` carries the Q8_1 X base, `p.x` unused; spec constants [NB, G = K/32, RPW, WGS, SG, WAVES,
XLD, DBG] = [nb, K/32, 4, 256, 64, 4, 1, 0] via `Gpu::pipe` (wave64, as tested); grid
`ceil(rows / (RPW * WAVES)) = ceil(rows / 16)` workgroups of 256). `engine/src/engine.rs`:
`mmv7_q8_dot4()` toggle (**opt-in**: CHERRY_MMV7_Q8_DOT4 = 1; unset/0 keeps every tuned
mmv / mmv3 / mmv4 / mmv6 / mmv7 choice untouched); `mmv_l` -> `mmv_l_q4(.., xq_pre)` with gate
`!acc && !emu && !pf() && !pf_fam("dense") && fmt == 2 && rows >= 512 && K % 32 == 0 && n in 2..=8`
(q 3072, o 2304, k / v / kdyn / vdyn >= 512 rows - the 164 visits; n <= 8 keeps mmv_l's chunk loop
at ONE dispatch, b0 = 0, so the quantization runs exactly once per visit; NB = next_pow2(n));
`K::q4_pf` hoists x_quant to ONCE per DISTINCT norm input before the L1071 group opens
(q/rel/gate/sink share nrm[0], k/kdyn nrm[1], v/vdyn nrm[2]; !full layers share one norm -> one
region; disjoint regions of n x D/32 x 40 B, fall back to no-hoist if they do not fit b.xq); the
L1071 `proj` closure forwards the region to `mmv_l_q4` (bonus: 3 dot4 quantizations -> 1 shared
when the norms are shared). Inside a group without a hoisted region the GEMV stays on the tuned
path (an in-group x_quant pair of barriers would serialize the fan-out). `o` (outside any group,
K = 3072 =! D so it never uses a hoisted region) quantizes attn_out -> b.xq itself: x_quant
barriers on BOTH sides, then ONE dot4 dispatch.

Scratch/barrier safety: every b.xq write is an x_quant dispatch barrier-bracketed on both sides
(RAW to the reader, WAR against earlier situ_q8 / gemm_moe readers); q4_pf hoists run BEFORE
group_begin, so the L1071 fan-out keeps zero in-group barriers and its dot4 readers only read their
region - no in-group xq writer (the mmq/gemm paths are prefill-only and mutually exclusive with
q4_pf through the pf() gates); the pending barrier from the hoisted quant is emitted by the first
in-group dispatch, group_end closes the fan-out. dot4 outputs (q / kpre / vpre / opre) are plain
arena slices, disjoint from b.xq. Staging reads of xq rows b >= n (NB > n) stay inside the b.xq
buffer (>= NMAX x 96 x 40 B >= 8 x 96 x 40) and are dropped by the kernel's `b < nb` store guard -
garbage dx bits never reach an output. AUX_EMU and prefill never reach the dot4 gate.

### Verification performed

| Gate | Result |
| --- | --- |
| `glslc -O --target-env=vulkan1.3 mmv7_q8_dot4.comp` + `spirv-val --target-env vulkan1.3` | green; OUT_DIR `.spv` byte-identical to the standalone output; static gate: 8 OpSDot, 2 OpControlBarrier (XLD = 1) |
| `cargo build --release -p cherry-inkling2-vulkan` | clean, 0 warnings, shader auto-compiled by build.rs |

No GPU run, no deploy, live service untouched (zero-GPU task). GPU gates before promotion: A/B
CHERRY_MMV7_Q8_DOT4 = 0 vs 1 on `spec-check --widths 0,1,3,7` + KL, then the AUX_PROF verify wall
(kernel-kb `records/2026-11-30_mmv7-q8-dot4_attempt01.md`).

**Promoted 2026-11-30 (L-038 below):** `CHERRY_MMV7_Q8_DOT4=1` passed `spec-check --widths 0,1,3,7`
(0 mismatches) and the `short.tokens` KL gate (mean KL 0.000001, top-1 100.00 %). `mmv7_q8_dot4()`
is now DEFAULT ON; `CHERRY_MMV7_Q8_DOT4=0` opts out for the A/B.

## L-038 · mmv7_q5_q6_dot4: Q5_K / Q6_K x Q8_1 verify + head GEMVs, q8 dot4 promoted default ON (zero-GPU)

2026-11-30 (UTC). Prototype `task-6414` (`/tmp/mmv7_q5_q6_dot4.comp`, `/tmp/mmv7_q5_q6_dot4_test.c`):
the L-037 dot4 design extended to the K-quant dense weights. One lane per 32-value group extracts
packed i8 weight bytes straight from the GGUF block - Q5_K (176 B / 256 w): low nibble at
blk+48+32*j | (bit-plane blk+16 bit c) << 4 -> 0..31, per-group sc/mn from the scale_min_k4 bytes,
`y += fma(dot, d*sc*dx) - (dmin*mn)*sum(x)` (the x_quant sum field); Q6_K (210 B / 256 w): low
nibble | (2-bit plane) << 4 then -32 per packed byte without borrow, two 16-value halves with
signed i8 sub-scales at blk+192.. times f16(blk+208) (gemm_mmq XQ = 1 HALF_SCALE numerics) - then
the same LDS-staged Q8_1 blocks (SG = 64, RPW = 4, WAVES = 4, XLD = 1) and 8 / 4+4
dotPacked4x8EXT per group. Spec constants [NB, G = K/32, RPW, WGS, SG, WAVES, XLD, DBG, FMT];
push = standard mmv7 128-B prefix, `p.tick` = Q8_1 base, `p.x` unused, acc = 2 fused softcap
epilogue for the head; grid ceil(rows / 16); NB = next_pow2(n) covers any n in 1..=8
(stores clamped to b < min(NB, n - b0), NB = 1 legal).

Cold-DRAM pools, RX 6900 XT (kernel-kb `records/2026-11-30_mmv7-q5-q6-dot4_attempt01.md`): Q5_K
head (`output.weight`, 201024 x 2304, 1.21 GiB distinct pool) 464.3 GB/s = 91.6 % of the 507 GB/s
baseline at NB = 8 (1105 -> 687 us, -0.418 ms/verify) and 480.5 = 94.8 % at NB = 4 (760 -> 664 us,
-0.097); Q6_K `q` (3072 x 2304, 12 visits/verify) 37.0 -> 19.6 us at NB = 8 (-0.209 ms/verify),
24.1 -> 16.3 at NB = 4 (-0.093), ZERO extra x_quant when q shares the q4_pf region. CPU Q8_1 oracle
relL2 < 1e-6 both formats, row0 bit-identical n = 1..8, 0 NaNs.

### Wiring (`mmv7_q5_q6_dot4()` toggle, default ON when `mmv7_q8_dot4()` is on)

`mmv7_q5_q6_dot4.comp` added to `engine/shaders/` (build.rs auto-compile; glslc -O
--target-env=vulkan1.3 + spirv-val green). `mmv7_q8_dot4()` flipped to default ON
(`CHERRY_MMV7_Q8_DOT4 = 0` opts out) after the passed spec-check + KL gates. New
`mmv7_q56_dot4()` = `CHERRY_MMV7_Q56_DOT4` override, default follows `mmv7_q8_dot4()`
(0 = clean A/B vs L-037-only, 1 = q56-only with q8 off). `K::mmv_l_q4`: the q4 gate now
dispatches fmt 4 / 5 (dense Q5_K / Q6_K, rows >= 512, K % 256, n in 1..=8, non-emu, non-pf)
through `mmv7_q5_q6_dot4` with the identical x_quant plumbing - `q` / `k` / `v` / `kdyn` / `vdyn`
share the D-wide `q4_pf` hoist (gate `xq_pre == 0 || t.k() = D`), `o` (K = 3072) quantizes
`attn_out` into b.xq itself with x_quant's double barrier. `K::q4_pf` hoists whenever either dot4
family is on (one x_quant per distinct norm input serves all formats - identical Q8_1 layout).
Head call site (`output.weight`, Q5_K): own mmv loop, NOT `mmv_l_q4` - added a dot4 branch for
nout in 1..=8 (x_quant of the nout hg rows into b.xq, then ONE dispatch, acc = 2 / alpha = softcap
fused softcap epilogue, ldy = vocab) so n = 1 decode (mmv6 was 494 GB/s there - dot4 Q5_K is
464-480 cold, and the point is bit-identity, not n = 1 bandwidth) and verify n >= 2 take the SAME
Q8_1 path: W = 0 and W = 1,3,7 stay bit-identical through the head (the L-037 n = 1 lesson).
nout > 8 keeps the FP32 chunked path. Staging overhang (G = 72 with LPRW = 16 reads up to block 79
of NB <= 8 rows) stays far inside the >= NMAX x 96 x 40 B xq scratch and is dropped by the store
guard; every b.xq write remains an x_quant barrier-bracketed dispatch.

### Verification performed

| Gate | Result |
| --- | --- |
| `glslc -O --target-env=vulkan1.3 mmv7_q5_q6_dot4.comp` + `spirv-val` | green (source byte-identical to the validated /tmp prototype bar one duplicated `#extension` line) |
| `cargo build --release -p cherry-inkling2-vulkan` | clean, 0 warnings, OUT_DIR `mmv7_q5_q6_dot4.spv` + spirv.rs entry, binary relinked |

No GPU run, no deploy, live service untouched (zero-GPU task). GPU gates before promoting the
Q5_K / Q6_K wiring itself: A/B `CHERRY_MMV7_Q56_DOT4 = 0` vs default on `spec-check --widths
0,1,3,7` + KL, then the AUX_PROF verify wall.

## L-039 · QSA deep-context quality levers: per-layer K, CHERRY_QSA_QW, K-cap 2048 (zero-GPU, pending A/B)

2026-11-30 (UTC). Steps 1-4 of `bespoke-infer/cores/cherry-inkling2-vulkan/plans/cherry-inkling2-qsa-deep-quality-plan.md`, plumbing only;
defaults byte-identical to HEAD (uniform K, QW = 1024), the A/B (§7 of the plan) picks profiles later.

### Wiring

- **Per-layer K (`CHERRY_QSA_K_PER_LAYER`, 8 comma block budgets, slot order vl 5..47).**
  `QsaCfg.k: [u32; 8]` + `kblk = max(k)` as the single `sel` row stride (I4: one word through
  `qsa_sel` / `qsa_union` / `attn_qsa`); per-layer entry is a second push word (`k`/`nsel`), the
  stride field is `kstride`. `qsa_sel.comp`: budget `p.k` bounds emission, the -1 pad now covers
  `[min(s_pre, K), kstride)` - emission clamps writes at K but ranks past K, so a `s_pre`-anchored
  pad would leave stale ids in `[K, s_pre)` (plan sketch gap; I1 wins). `qsa_union.comp`: gathers
  `nsel` entries per row over the `kstride` stride, fail-closed adds `nsel == 0 || nsel > kstride`.
  `attn_qsa.comp`: `n_sel = min(nblk_g, nsel)`, `kstride` is stride-only; push grows `nsel` + a pad
  word keeping `uhead` 8-aligned (assert 144 -> 152 B). Engine pushes: `qsa_sel` 44 B, `qsa_union`
  48 -> 52 B, `attn_qsa` 152 B (the plan's §8 asserts); non-union `qattn` uses the
  per-layer `ki` and the exact window bound `QW + 31` (was `kblk` + the conservative 1056).
- **Configurable QW (`CHERRY_QSA_QW`, clamped [512, 2048], default 1024).** `#define QW` becomes a
  spec constant in all four shaders (id 2 in `qsa_score`/`qsa_sel`, id 6 in `attn_qsa`/`attn_qsa_u`);
  WCH = ceil((QW+31)/512) replaces both hard-coded 3s: `qsa_union_cap(kblk, qw)` and the new
  `wch` push word of `attn_qsa_merge` (`nu + wch` fold - a stale `+3` would silently drop the newest
  window chunks at QW=2048). Window dispatch grid `(3,8,rows)` -> `(WCH,8,rows)`; merge push 52 -> 56 B.
  `QsaCfg.qw` is the single parsed value (`qsa::qsa_qw()`), carried in every affected `g.pipe` spec.
- **K cap 1024 -> 2048.** Union gate `qs.cfg.kblk <= 2048` (`engine.rs` plan_batch); the PART_BYTES
  guard keeps calling `qsa_union_cap` with the MAX-layer K (§9), never a per-layer value. Every
  per-layer entry (uniform included) is now capped at 2048 in `from_env` - `CHERRY_QSA_K` > 2048
  (non-union only, never deployed) is deliberately closed off. Boot warns when `kblk > 1024`.
- **Sink (Lever 4)** stays env-only (`CHERRY_QSA_SINK`); `Qsa::new` now enforces `k_i > sink+local`
  per layer (I2), so a sink raise without raising every layer's K aborts at boot.
- **cache_bytes / alloc share `uhead_bytes(kblk)`** - the pool arithmetic 8x over-counted `uhead`
  (236 KiB at K=512); sizing math keyed on `kblk` = max, per-layer entries change nothing.
- Boot log prints the per-layer vector, stride, union cap and qw (self-describing A/B logs).
- Selftest: all QSA fixture pushes/specs updated; new fixtures - `qsa_sel` stride pad (histogram +
  all-candidates paths, dirty row), `qsa_union` nsel < kstride with stale VALID ids past nsel,
  nsel=0 fail-closed, and the K=2048 table (max_entries 8,256, U=8,192, nu=256).

### Verification performed

| Gate | Result |
| --- | --- |
| `glslc -O --target-env=vulkan1.3` + `spirv-val --scalar-block-layout` on all six QSA shaders | green; spirv-dis offsets match the engine pushes exactly (`attn_qsa` uhead@144/152 B, `qsa_union` 52 B, `qsa_sel` 44 B, merge 56 B) |
| `cargo build --release -p cherry-inkling2-vulkan` | clean, 0 warnings |
| `cargo test` (workspace default members) | all green (14 engine tests incl. new `k_per_layer_parsing`, `uhead_sizing`) |
| default-parity arithmetic (CPU) | `qsa_union_cap(k,1024) ==` old cap for all k in 64..2048; `ceil((4min(512,n)+QW+31+511)/512) ==` the old 1056 formula for all n; chunk table reproduces the plan's §2.3 rows (WCH 3/5, union 69/71 and 133/135, agg 7/9 and 11/13) |

No GPU run, no deploy (zero-GPU task). GPU gates before enabling any lever (plan §7/§8):
`selftest --filter kv` (new fixtures), `spec-check ref/long` 300/2040 W=0,1,3 (0 mismatches) and
C0 == HEAD stream, then the quality A/B; K >= 1024 on `--ram-kv` is bandwidth-bound (§2.4), not a
latency claim.

## L-039c · QSA --ram-kv decode triple: attn_qsa axis hoist + short_dense ram cap + image-turn speculation (zero-GPU, pending A/B)

2026-11-30 (UTC). The three --ram-kv decode-speed fixes, on the L-039 working tree (per-layer K /
QW plumbing). No GPU run: verification is the compile gates plus bit-parity BY CONSTRUCTION.

### 1. KVarN axis hoist in attn_qsa / attn_qsa_u (bit-identical)

- Phase 1 K gather (both shaders): kvn_row8 refetched the tile axis base (cb) and the row's Ck
  gauge inside EVERY iteration of the 16-iteration dim loop. cb + ck now load once per key; the
  dim-specific Ak/Bk slices stay per-l via kvn_kaxes8; the dequant runs through kvn_unpack8 with
  exactly kvn_row8's arguments - per-key values, multiplies and dot order unchanged.
- Phase 3 V (both shaders): the thread owns dims 8l..8l+7 across the stride-16 key walk, so the V
  tile's Cv slice (half its axis block) lives in two vec4 registers and reloads only when the VAD
  tile address changes (attn3's cvc / prev_vd pattern); kvn_row8 refetched it per key before. The
  window walk stays inside a tile for eight consecutive keys. v[e] = Cv[e] * (Av * q[e] + Bv) and
  the accumulation order are kvn_row8's own (bit-identical).
- Mechanism + numbers: per-key axis fetch at K=1024 + QW=1024 over the 8 kv heads is ~8 MiB of
  axis reads per visit - past the 4 MiB L2, so on the host pool the tile lines came back over
  PCIe. Per-tile fetching puts the working set under 1 MiB. The algebraic L-020a2 form is
  deliberately NOT reused (it reorders per-key FP ops; attn3-only, KL-gated). kernel-kb:
  records/2026-11-30_attn-qsa-kvarn-axis-hoist_attempt01.md.

### 2. short_dense capped on --ram-kv (engine.rs plan_batch)

short_dense (dense attn3 + indexer appends, no score/select/gather chain) fired up to depth
4*kblk = 4096 keys at K=1024: 758-token image turns at ~3.3k depth were trapped in dense
host-RAM attention. With `card.ram != 0` the bound becomes maxkeys <= min(qw, 4*kblk)
(1024 default): past qw attn_qsa attends [kme, pos] + every block < kme - the SAME key set,
exact while nblk_g <= nsel (depth <= 4K, uniform K) - through the faster compact-ID gather.
The VRAM-pool arm keeps 4*kblk; CHERRY_QSA_SHORT=0 still disables short-dense entirely. The
segment_cb host-pool bail comment now states the qw bound for host pools.

### 3. DFlash-2 speculation on image turns (serve.rs attach)

Dropped the L-010 veto `a.spans.is_empty()` from the attach gate. Audit (why it is safe):
- dspark.rs DFlash-2 inject consumes the tap planes + ctl/tick addressing ONLY - no token ids,
  no embeddings - so image rows inject as ordinary chronological rows of d.taps / d.kv.
- While attached EVERY committed pass runs run_cands_spec(.., 1), the img_rows-carrying prefill
  chunks included (tap_cap / d.inject are independent of has_img; has_img only switches the
  embedding source, tap_cap flushes the deferred conv first), and the attach is gated by
  fed == reused, so the drafter's stream starts at the reuse depth with no injection hole.
- Verify batches (spec 2) never carry image rows: rounds begin only at fed >= prompt.len() and
  build img_rows = vec![]; rollback / checkpoint / snapshot invariants are token-position based.
The mid-prefill guard (fed == reused) and the hot/snapshot reuse-depth requirements stay.

### Verification performed

| Gate | Result |
| --- | --- |
| `glslc -O --target-env=vulkan1.3` + `spirv-val --scalar-block-layout` (attn_qsa, attn_qsa_u) | green |
| `cargo build --release -p cherry-inkling2-vulkan` | clean, 0 warnings |
| `cargo test` (workspace) | all green (76 passed, 1 ignored = GPU arm) |

No GPU run, no deploy (zero-GPU task). GPU gates before promoting: `selftest --filter kv`;
QSA KL arms at 32k/131k byte-comparable to HEAD (the hoists are bit-identical by construction -
any logit diff is a bug); spec-check ref/long W=0,1,3 with an image-prompt job attached (0
mismatches, C0 == HEAD stream); then the --ram-kv K=1024 image-turn wall (the trapped turns
switch to the gather arm, image turns gain the draft rounds).

## L-040 · attn_qsa/_u: whole-row KVarN code image (kills the per-key code read amplification, bit-identical, zero-GPU)

2026-12-01 (UTC). Follow-up to L-039c on the `--qsa --ram-kv` gather
(`/home/vene/.gemini/antigravity-cli/.../scratch/qsa_ramkv_decode_audit.md` §3/§6.4). No GPU run:
verification is the compile gates plus bit-parity BY CONSTRUCTION (plus a CPU model of both code
paths, 64k group compares).

### 1. The amplification

Phase 1 of `attn_qsa` / `attn_qsa_u` gives ONE THREAD one key across all 16 dim groups, so it walks
the key's whole code row serially: `kvn_codes8` per group issued one dword (N = 4) or two dwords
(N = 5, 6: nibble plane + high-bit plane), i.e. a 4-B load per (l, plane) with the wave's addresses
16*N B apart (96 B for 6-bit). Every such load fetches a 32-B sector, and the wave's live working
set during phase 1 - 64 keys x (N*16 code + 768 axis) B = ~48 KB - evicts L1 between groups, so the
sectors are re-fetched. That is the audit's measured ~2.7x: 256 B read per 96 B 6-bit row, purely
from read granularity, not from extra data being needed. Phase 3 (V) never had it: its 16 lanes per
key read each row's bytes once, sector-exact.

### 2. The fix (kv.glsl + the two gather shaders)

- `kvn_codes_row(f, tile, row, w[8])`: load the row's N*16 code bytes ONCE as N aligned uvec4s
  (N = `kv_nbits`). Exactly the row: no over-read past it, and every row start is 16-B aligned
  because the row stride is 16*N. Not a dynamic loop - N conditional loads with constant offsets,
  so the specialization constant folds them to the row's N loads.
- `kvn_codes_q_row(f, l, w[8], q[8])`: extract group l's 8 codes from registers, per-format layouts
  exactly as `kvn_codes8` + `kvn_codes_q` (nibble plane + high-bit plane for 4/5/6/8, flat bit
  window for 2/3/7). `w[]` is select-indexed through `kvn_img_word` only (constant indices): a
  dynamically indexed private array goes to scratch on gfx803/gfx1030
  (kernel-kb `hardware/gfx803/compiler-scratch.md`); the built attn_qsa.spv has no `Private`
  variable at all.
- `kvn_apply8`: the dequant arithmetic of `kvn_unpack8` split out verbatim (`kvn_unpack8` is now
  `kvn_codes_q` + `kvn_apply8`, so attn3 / attn_pf are untouched); the gather feeds it q[] from the
  image. Phase 1 then marks the 16-group loop `[[unroll]]`.
- Codes are exact integers and the dequant expression tree is the same one, so every value,
  multiply and dot order is unchanged - bit-identical, no re-gating. Phase 3 in both shaders is
  unchanged (already exact, see above).

### 3. Expected effect

Per key per step the 8 full-attention slots' code rows are 16 x (3x6 + 4x5 + 1x4) = 672 B on the
deployed KVarN recipe; at K=1024 + QW=1024 that is 3.45 MB/visit exact, against ~9.3 MB at the
audit's 2.7x for 6-bit rows. The win is the transaction count as much as the bytes: scattered 32-B
PCIe sectors become 16-B vectors that fetch each sector once. Risk to watch in the A/B: the image
keeps N*4 VGPRs live across the group loop (24 for 6-bit); the SPIR-V has no scratch and the
kernel is bandwidth-bound, but occupancy is the thing the A/B must show did not move.

### Verification performed

| Gate | Result |
| --- | --- |
| `glslc -O --target-env=vulkan1.3` + `spirv-val --scalar-block-layout` (attn_qsa, attn_qsa_u) | green |
| all 85 shaders (cargo build runs glslc on every `.comp`) | green |
| `cargo build --release -p cherry-inkling2-vulkan` | clean, 0 warnings |
| `cargo test -p bespoke-cherry-inkling2` | 14 passed, 0 failed |
| CPU model: `kvn_codes_q_row` vs `kvn_codes8`+`kvn_codes_q`, N=2..8 x 500 random rows x 16 groups | 0 mismatches |

No GPU run (live :8088 in use). GPU gates before promoting: `selftest --filter kv`; QSA KL arms at
32k/131k byte-comparable to b383011 (bit-identical by construction - any logit diff is a bug);
spec-check ref/long W=0,1,3 (0 mismatches, C0 == HEAD stream); then the `--ram-kv` K=1024 n=1
step A/B that L-039c's §4.4 measurement protocol already defines.

## L-041 · QSA block VRAM cache: 256 MiB of unpacked-f16 block cells over the --ram-kv host pool (zero-GPU, pending owner gates)

Spec: `bespoke-infer/cores/cherry-inkling2-vulkan/plans/cherry-inkling2-qsa-block-cache-spec.md` Rev 2. One 8-way set-associative pool
(`CHERRY_QSA_CACHE_MIB`, default 256, on only with `--qsa` AND `--ram-kv`; `0` = off and byte-equivalent
to the pre-cache engine) keeps the dequantized K+V of the 4-token pool blocks the QSA gather re-reads
every decode step: line key `(slot_id = res * 8 + layer, block b)`, line = 16 KiB payload
(8 kvh x 4 tok x 128 dim x K|V, f16) + 16 B meta. 256 MiB -> 2046 x 8 lines (~3.2x the K=1024 layer-res
working set; geometry pinned by `qc_geometry`, boot-asserted, never clamped).

### Design points (full text in the spec; the parts that bind future edits)

1. **The payload is the unpacked f16 form**, identical layout to a tail row for every source format
   (q8_0/q4_0/q5_0/q6_0 dequant, KVarN4..10 code+axis dequant): the hit branch in `attn_qsa` /
   `attn_qsa_u` is the 16-B-per-lane tail reader with NO decode, decode moved to the once-per-eviction
   fill. `qsa_cache_fill.comp` runs one workgroup per set (single writer), 256 threads = the 2 planes x
   8 kvh x 16 sub-block units; KVarN axis tiles hoist once per visit (`l = u7 & 15`, `kvn_tile` per unit).
2. **Two dispatches per visit**, inserted after `qsa_sel`: `qsa_cache_enq` walks the exact `sel[]` list
   the two attention kernels will gather (union arm covered by construction; duplicates dedup at fill),
   pushes per-set chains in `req` (release `atomicExchange` on `head` after `memoryBarrierBuffer`, spec
   finding 7); `qsa_cache_fill` consumes the chains (`head` acquire-exchanged to 0 - no host clear) and
   fills/evicts (stamp-LRU, 9th distinct miss of a set within a visit is dropped + counted).
3. **Epochs, not invalidation messages**: `RowDesc` word 8 (declared-unused) carries
   `qepoch[res]` into every recorded dispatch; a tag answers only on equality. Host bumps the shared
   `Rc<QsaEpoch>` cell at every lifecycle edge - reset_res, attach / detach, park, drop_seq, truncate,
   state restore, rollback rewind, disarm, bench preseal - and a wrap zeroes the tag pool on the cq
   BEFORE the next tick ships. NEVER push per-visit values: recorded CBs replay frozen pushes, so the
   set count and BAR stats address ride pipe spec constants (ids 7..10) and the epoch rides the tick.
4. **Fail-open everywhere**: guard asymmetry (enq skips tile 0 for KVarN via the `KVN` spec constant,
   the attn hit branch re-checks `!kvn_fmt || b >= 32`) is safe because tags are self-authoritative -
   a never-requested block simply misses down the exact old read path.

### Selftest

`qsa_cache_case` (fixtures `qsa-cache-miss` / `qsa-cache-collide`, also in the kv sweep as 3a1b), 8 x 8
fixture cache, host-emulated expectations:
* miss mode: run A (`QCACHE=0`, real addresses pushed - dead-strip inert, counters all zero) vs run B
  (enq+fill+attn at epoch 1) parity inside `qsa_case`'s floors (rel 1e-3 m/l, 2e-3 acc: trunc16 repack
  is the only difference), first-visit counters equal the CPU emulation (per-set ascending fills <= 8,
  rest overflow), run C (epoch word bumped to 2) bit-identical to A with misses_keys += 4C exactly;
* collide mode: `qc_hash(slot, b) % 8 == 0` candidates (slot 1: X = blocks 11,17,26,30,40,57,75,78,83;
  Y = the next eight) force X(9)/Y(8)/X(8) through one 8-way set - the three visits' exact counter
  totals (visits 3, enq 26, fills 24, evictions 16, overflow 2, hits 96, misses 8) pin the LRU, the
  eviction victims and the visit-overflow drop deterministically.

### Verification performed

| Gate | Result |
| --- | --- |
| `glslc -O --target-env=vulkan1.3` + `spirv-val --scalar-block-layout` (qsa_cache_enq, qsa_cache_fill, attn_qsa, attn_qsa_u) | green, 4/4 |
| `cargo build --release -p cherry-inkling2-vulkan` | clean, 0 warnings |
| `cargo test -p bespoke-cherry-inkling2` | green (incl. `qcache_geometry_and_parsing`, `qcache_tags_and_hash` pinning `qc_hash(57,40)=0xa65f5a55` and the per-set spread 448..576 the collide fixture relies on) |

No GPU run (zero-GPU task). Owner gates before promoting (spec §7.2): off-mode byte-equivalence
(MIB=0 logs + streams identical), `selftest --filter qsa-cache-miss` / `-collide` green on hardware,
epoch battery + replay equivalence under spec-check W=1, KL parity with the cache on, then the A/B
(`AUX_NO_REPLAY=1 AUX_PROF=1 --steps 64 --warm 8`, MIB 0/128/256, >= 5 runs) and the probe's
`qsa-cache: key hit ...% host MiB not read` line as the live effectiveness counter.

### Post-GPU fix (owner report 2026-12-01): cached hits double-counted K

`selftest --filter qsa_cache` passed counters / epoch-bump bit-equality but Run B + collide X1
attention mismatched on both k2/v2 and k14/v14. CPU reproduction of the fixture (same LCG, q6_0
quant/dequant, sel + exact window, trunc16 payload) gave reference m 14.1633 / l 1.8924 and a
cache-hit m 19.4910 / l 2.06997 when the hit's K dot is added twice — the owner's 19.4858 / 2.0686.
With the cache payload read once, m is bit-equal to the reference and l within 1e-4. The fill/reader
`qc_data` offsets (`[plane][kvh][tok][256 B]`, head 1024, token 256, dim 16, V plane +8192) and the
`packHalf2x16` / `f16_unpack8` word order already agree; no layout change was needed.

Root cause: in `attn_qsa.comp` and `attn_qsa_u.comp` the exact K-read chain's tail and pool/batch
branches were `else if (kvn_fmt(KQ) && key < base)` / `else`, so they still ran on `qhit == true`
(block slots: both guards false; KVarN sealed slots: the tail guard true). The cached dot was added
to the exact dot for every hit. All three fallback branches now carry `!qhit`; the V staging paths
already had an exclusive `if (qhit) ... else` chain. Re-verified: glslc + spirv-val 4/4, release
build 0 warnings, `cargo test -p bespoke-cherry-inkling2` 16/16. No GPU command run.

---

## L-042 · `ffn_gate_up_exps` load-time SoA repack (IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS): one Aligned-8 plane fetch per 8-lane row group (zero extra VRAM, bit-identical, GPU gates pending)

- **Date:** 2026-12-01
- **Change:** `CHERRY_GATE_UP_SOA` (default `1`) repacks every `ffn_gate_up_exps` expert at load into expert-local
  byte-major planes: `d` (2 B per 256-weight superblock) at 0, then plane A (`[qs 64][aux 32]` for IQ3, `[qs 4][sign 4]`
  x 8 for IQ2_S, `qs` for IQ2_XS / IQ2_XXS), then plane B (IQ2_S `[qh, sc]` x 8, IQ2_XS `scales[8]`). Every plane start
  and per-superblock chunk is 32 B aligned and the production shape needs ZERO padding: IQ3 2,032,128 B, IQ2_S
  1,700,352, IQ2_XS 1,534,464, IQ2_XXS 1,368,576 B per expert == the canonical bytes (`model::soa_plan` refuses any shape
  whose SoA expert size differs, because `expert_bytes` is also the split-K partial-sum stride). `row_bytes` stays the
  canonical GGUF row width; only `soa`-aware kernels use the plane offsets.
  Consumers: `mmv6` (constant_id 13 + `soa_a/b/c` after `tabs`, `group_dot_soa` = the canonical FP expression at plane
  addresses), `mmv6_moe_dedup` (constant_id 9, offsets after `list`, push 128 -> 140), and prefill `gemm2` (RAW = 1
  staging into the dword-aligned canonical order + `dq16r`), `gemm_mmq` v4 / `gemm_mmq_v5` (RAW = 1 staging, plus the
  A256 tile's RAW = 0 global reads). SoA tensors are barred from mmv / mmv3 / mmv4 / mmv7 and from the grouped gate_up
  arm (`g_gu` off: per-row mmv6 is bit-identical); the tuner keeps mmv6 only (key carries `-soa`, `CANDIDATES_VERSION`
  24). `CHERRY_GATE_UP_SOA=0` restores the canonical upload for the A/B.
- **Why:** 8-lane row group, per 32-weight group, IQ3: 7 global loads (three `u16`-pair rebuilds) -> 3 (`h16` + one
  `Aligned-8` `uvec2` + one `u32`); IQ2_S 7 -> 3, IQ2_XS 6 -> 3, IQ2_XXS 5 -> 2, and the row-group sector split
  disappears. Gate_up is 692.3 MiB/step of decode (22.6 % of the bytes, 304-335 GB/s measured on the roofline audit).
- **Not changed:** decode math, reduction order, SiTU epilogue, dedup semantics, prefill numerics (byte copies only:
  no value retyped, no scale folded).
- **Verification performed (no GPU):** host permutation/stride/plane-offset and staged-LDS dialect equality for all
  four formats (byte-level simulation of `soa_repack` + the shader's per-group reads, zero mismatches, production and
  generic `rows = 32` shapes); `glslc -O --target-env=vulkan1.3` + `spirv-val --scalar-block-layout` green on
  `mmv6.comp`, `mmv6_moe_dedup.comp` (+ body), `gemm2.comp`, `gemm_mmq.comp`, `gemm_mmq_v5.comp`; every SoA grid fetch is
  one `OpLoad %v2uint ... Aligned 8`; `cargo build --release -p cherry-inkling2-vulkan` 0 warnings;
  `cargo test -p bespoke-cherry-inkling2` green.
- **Owner gates before adoption (ground rule 4):** `selftest --filter soa` (canonical vs SoA `memcmp`, all four
  formats, SITU 0/1, TLDS 0/1, WAVES 1/2/4/8, plus prefill gemm2/v4/v5/A256 bit-diff), `selftest --filter gemm_mmq`,
  `spec-check --widths 0,1,3,7` (0 mismatches), KL gate, `bench-mmv` `mmv6 soa wN` arms vs canonical (adopt at >= 10 %
  on `moe_gate_up_situ`, >= 2 % whole step; otherwise `CHERRY_GATE_UP_SOA=0` and record the loss).

---

## L-041b · QSA cache fill grid overhaul: hit-filtered enq, compact dirty-set worklist, indirect fill (zero WGs warm; GPU gates pending)

- **Date:** 2026-12-01
- **Change:** `qsa_cache_enq.comp` now resolves epoch/tag hits in place (LRU stamp = RowDesc word 9 visit clock, `stat7` enq hits) and links only misses. For the first link of each set (`head` exchange returns `prev == 0`) it reserves a dense slot in a new per-engine `ctl` worklist with a relaxed `atomicAdd`, writes `worklist[slot] = set`, and lifts `ctl.args.x` with a relaxed `atomicMax` (5-arg form with `gl_StorageSemanticsNone`, the only relaxed form `glslc` accepts). `qsa_cache_fill.comp` is dispatched via `rec.dispatch_indirect(..., &qc.args)`, maps WG `g -> worklist[g]`, drops its serial device clock / static-set guard, and WG0 restores `wcnt = args.x = 0` after the indirect fetch. `QsaEpoch::advance` writes the monotone clock once per tick into every RowDesc word 9; `Qsa::ctl` / `Qsa::args` are scratch-arena slices boot-initialized to `{wcnt=0, args={0,1,1}}` (16 B alignment asserted). `qc_ctl_bytes` is a pure sizing helper; `Qsa::cache_bytes` intentionally still excludes ALL qcache buffers. `gpu.rs::dispatch_indirect` now calls `maybe_step` like `dispatch`. Probe prints `enq-misses` (`qc[1]`) and `enq-hits` (`qc[7]`).
- **Why:** the old fill launched 2046 WGs and 2046 device-scope exchanges per layer on a fully warm cache (0.386 ms/step). A cold request must build the grid on-device (recorded CBs freeze pushes; no CPU readback); the per-set first link is exactly a one-per-dirty-set reservation event. RowDesc word 9 makes hit bumps deterministic across rows, so no gridsync / device clock is needed. Residual hardware assumption: RADV/RDNA fetches indirect args once at CP parse time, before any fill WG runs — audited in spec §7.3, fallback (reset in attn) specified there if ever refuted.
- **Verification performed (no GPU):** `glslc -O --target-env=vulkan1.3` + `spirv-val --target-env vulkan1.3` on `qsa_cache_enq.comp` / `qsa_cache_fill.comp` green; `cargo build --release -p cherry-inkling2-vulkan` 0 warnings; `cargo test -p bespoke-cherry-inkling2` green incl. new `qc_ctl_bytes` pins. Selftest `qsa_cache_case` extended with ctl rest-state reads after every visit; Case D asserts `stat0` delta 0 (zero fill WGs launched), `stat7 == cc`, and bit-identical warm partials; Case E splits the cacheable set into two DISJOINT warm/cold halves (no assumption about unselected blocks below `ncand`); Case F re-links all keys on epoch bump; a multi-row (2 rows, res 0/1, duplicate blocks) case checks hit/miss mixing plus an `on_step` snapshot of the enq-built worklist; a recorded-CB replay case rewrites tick word 9 (clock-only: still warm, bit-identical) then word 8/9 (epoch bump: all miss).
- **Not changed:** attention push layouts, `qsa_union`, the tile-0 / sealed / window guards, `stat2/3` attn-side semantics, cache payload format. Kernel-kb record `records/2026-12-01_qsa-cache-fill-grid_attempt01.md` + four dead ends appended.
- **Owner gates before adoption (ground rule 4):** on-card `selftest --filter qsa_cache` / `qsa-cache-miss` / `qsa-cache-collide` (D/E/F + multi-row + replay, `mismatches 0 ok`); AUX_PROF warm `qsa_cache_fill` per-layer < 2 us vs ~48 us baseline, step -0.35 ms class, cold-burst 256-1024 sets; `--probe qsa` `enq-misses` / `enq-hits`; spec-check + KL parity and byte-stable repeats. No speedup claimed without those measurements.
- **Diff red-team fix (same date):** D/E/F and the replay case now use a bounded cacheable sel list (<= 8 blocks per set) with its own cold reference partition; on `(2,2)` the full candidate list has buckets of 9 and 11 blocks, so a warm replay of that list would really miss and launch fill WGs, invalidating D's `stat0 == 0` proof. The multi-row worklist check compares against the CPU-computed number of DISTINCT row-1 dirty sets (not request count), and the fixture's `sealed` image now carries both res 0 and res 1 rows. The replay case records ONE CB and resubmits that same CB three times. The duplicate `sqn/slost/snew` assignment in `qsa_cache_fill.comp` was removed.
- **GPU selftest feedback (same date):** Cases A-F and multi-row passed on card (`D stat0 == 0`). Two fixture expectations corrected without touching kernels: replay now clears tags/heads/ctl before recording its single CB so phase 1 cold-primes all bounded blocks at epoch 2 (the preceding multi-row visit had evicted four of them); collide v2/v3 tuples now pin `stat1` = misses-only and `stat7` = enq hits, including v3's seven deterministic hits from same-clock lowest-way reuse in set 0 (v2 `(2,17,36,32,16,8,1,0)`, v3 `(3,19,68,36,18,10,1,7)`).

---

## L-043 · ROI #7a + ROI #8: greedy handoff cleanup and cold-cache MoE / SGN=1 tune arms (static gates only; GPU A/B pending)

- **Date:** 2026-12-01
- **7a change:** `CHERRY_SPEC_HANDOFF` remains OPT-IN: strict case-insensitive parsing accepts only `1|true|on` (trimmed); unset, empty, `0|false|off` and garbage keep the host round-trip. `spec_round_end` validates `rows == w + 1`, `acc <= w` and `final_tok < vocab_used` before slicing/committing. Stop points (`serve.rs` emission stop, last `spec-check` round) call `spec_handoff_stop()` to clear `handoff_active`; `spec_off()` still flushes the truncated round's conv rewind, so `spec_clear_rewind()` is deliberately NOT used there.
- **8 change:** new `ic_flush.comp` (64 KiB/WG, one XOR sink word per WG, no lane-0-only guard) runs in the same `Rec` as each MoE candidate rep, with a `g.vram_sysfs()` free-VRAM check that keeps 768 MiB headroom and steps 256 -> 192 -> 144 MiB before falling back to the warm loop (`CHERRY_TUNE_COLD=0` also opts out; dense keys unchanged). `mmv6_spec_full` takes `sgn` in place of index 7; `2000 + flags*100 + waves` is the bit-identical SGN=1 MoE arm; every mmv6 decoder accepts both bases while SoA asserts stay 3000-only. `CANDIDATES_VERSION = 25`.
- **Red-team fixes:** no greedy default flip without paired A/B; no redundant `Rec::barrier`; candidate timing looked up by pipeline name (not the first profile entry); no VRAM overcommit; no `0`-guarded flush sink. Selftest gains SGN 0/1 fused and unfused MoE parity plus an all-(-0.0) IQ3_XXS signed-zero fixture; tune.rs gains 2000-range decode/min-wgs unit tests.
- **Verification performed (no GPU):** `spirv-val --target-env vulkan1.3 ic_flush.spv` green; `cargo build --release -p cherry-inkling2-vulkan` 0 warnings; `cargo test -p bespoke-cherry-inkling2` 28/28 green. Kernel-kb records `records/2026-12-01_roi07a-handoff-toggle-cleanup_attempt01.md` and `records/2026-12-01_roi08-moe-cold-sgn_attempt01.md`.
- **Owner gates before adoption (ground rule 4):** paired isolated handoff A/B (300/2040/32000), `selftest --filter sgn` / `situ_fuse`, flush-bandwidth probe (>= 400 GB/s on 256 MiB) and warm/cold dispatch ratio, spec-check + KL with a fresh v25 cache, `bench-ram 32768` paired cold A/B. No default flip or deploy until those pass.

---

## L-044 · Wave-2 ROI #10 (tail/periodic stalls) + ROI #11 (`attn_qsa` load-path overhaul): opt-in toggles, red-team fixes, static gates only

- **Date:** 2026-12-01
- **10-A deliberately NOT implemented:** red-team proved `K::mmv_l_q4` skips `x_quant` and drops `o` off the fast Q6_K `dot4` path when `rec.grouped == true && xq_pre == 0`. Grouping `o` + `copy` now would be a regression; it stays scheduled for ROI #17b after `attn_merge` emits `o`'s `xq_pre`.
- **10-B (`CHERRY_CB_PFZ_STABLE`, default 0):** `segment_cb` collapses `pfz` to 0 only when the FULL bucket predicate `(k.pf() || n >= 2 && pf_fam("attn")) && !emu && !attn_pf_off()` is false on the ACTUAL batch size (not the rounded `nb`); prefill keeps exact `pf_chunks`/`pf_split`. `CHERRY_CB_TRACE=1` prints record events; `CHERRY_STEP_TRACE=1` prints `step,pos,ms` in `bench-ram`.
- **10-C (`CHERRY_SPEC_REWIND_MERGE`, default 0):** `spec_flush_rewind` becomes host-only arming (`ctl[3/4/SPEC_SLOT]`, `rewind_armed` mirror, no submit/fence); plain CBs with the new replay-key bit carry the guarded `d.rewind` at their head. `run_cb` retires `ctl[3]` + mirror only after the wait; `spec_off` keeps the synchronous fallback (also for an armed-but-unexecuted restore), `spec_clear_rewind` drops both, and draft/handoff rounds flush first so no pending restore is lost. Toggle off = old byte-for-byte path.
- **10-D (`CHERRY_TOPK_S2`, default 0):** `topk.comp` gains spec id 1; mode 1 sorts each thread's 8 `(value,id)` pairs once with a register-only bitonic network on the EXACT key `(sortv(v)<<32)|(0xFFFFFFFF-id)`, offers the largest to the unchanged `best_pair` reduction, shifts down on a win, and uses a HIGH junk id (`0xF0000000+t`) when exhausted. `selftest --filter topk` now runs the ties/NaNs/2-row CPU oracle for both modes; engine and selftest pipe sites pass the mode.
- **11 (`CHERRY_QSA_LOAD`, default 0):** `attn_qsa.comp` gains QLOAD spec id 11 (strict 0..=15 boot bitmask): bit 1 hoists `sel[]` block keys into `BK[KMAX/4]`, bit 2 dedupes the phase-1/V probes into `BW[KMAX/4]`, bit 4 unrolls the 16 cached-K reads, bit 8 adds a one-key f16 V lookahead. Red-team fixes: -1/OOB sel ids become a sentinel BEFORE any shift/clamp and never alias the window; `BW[slot>>2] = 0xFFFFFFFF` is written for every block in `[0,nk)` before phase 1; mode 2 and VSC-sentinel slots are never prefetched and a staged chunk is consumed only when slot/mode/scale/address still match. All split/array sizes derive from `qsa_kmax()`; every `attn_qsa` pipe site (engine + 4 selftest calls) passes QLOAD; `qsa_cache.glsl` is only included, never compiled standalone.
- **Verification performed (no GPU):** `spirv-val --target-env vulkan1.3 --scalar-block-layout` green on release `attn_qsa.spv` and `topk.spv`, plus specialized variants QLOAD=15, QCACHE=1/QLOAD=15 and S2MODE=1; `cargo build --release -p cherry-inkling2-vulkan` 0 warnings; `cargo test -p bespoke-cherry-inkling2` 28/28 green. Kernel-kb records appended under `records/2026-12-01_roi10_*` and `..._roi11_*`.
- **Owner gates before adoption (ground rule 4):** paired interleaved A/B per toggle (`bench-ram 32768`, warm `spec-check`, 1024-step spike trace for 10-B), `spec-check` widths 0,1,3,5,7 (0/64), `spec-mt`, `selftest --filter topk|kv|qsa_cache|qsa-cache-miss|qsa-cache-collide|ckpt`, `RADV_DEBUG=shaderstats` 0-spill/0-scratch for both shaders. No default flip or deploy until those pass.

## L-045 · Wave-3 ROI #14 (8-row union) + ROI #15 (`qsa_k` tight grid / KT fold): three opt-in toggles, static gates only

- **Date:** 2026-12-01
- **14 (`CHERRY_QSA_UNION8`, default 0):** new `qsa_union8.comp` (8-row bitmap `bm[8][1024]` = 32 KiB, 32,768 blocks) and an 8-bit row mask in `attn_qsa_u.comp`; arrays widened to 8 rows (`QS/S/d/outacc`, `red[24][4]`) = 41,408 B LDS by declaration, V descriptor lookahead restricted to modes 0/1/3 and `[[unroll]]` V stores. The red-team's phase-3 `acc2` barrier hoist is DELIBERATELY NOT SHIPPED (no row dimension; an 8× row copy overflows LDS); the proven per-row two-barrier reduction stays. `qsa_union_cap` / `uhead_bytes` use the 8-row budget and `qsa_kmax()` (ROI #9). The wide pipeline is gated on ACTIVE depth `maxkeys.0 <= 131072` (effective pushed `nblk = min(qs.nblk, 32768)`), so `--ctx 262144` at 32k depth can use it; deeper runs fall back to legacy 4-row union (n≤4) or per-row gather. `qsa_union8` is in the CB replay key so deeper replays re-record. Selftests cover n=2..8 masks/guards/tail clear, the 32k-block frontier, K=2048 (U=16384/nu=512) and n=2..8 exact parity.
- **15 (`CHERRY_QSA_KB_GRID`, `CHERRY_QSA_KB_FOLD`, both default 0):** KBs grid `(8, ceil(recorded_nb/4), 8)` and KBf `(8, ceil(recorded_nb/4), 1)` replace the `(n/4+3)*2` slack; QKB=4 folds the `(8,1,1)` KT append into KBf under `gl_WorkGroupID.y == 0u` (one writer per run, same `r0` rule, no added barrier). `SLICES` stays a plain `const uint 8u` (288 dims/slice and kps sizing are hardcoded). Non-sliced QKB=1 keeps its own KT dispatch. Selftests add `nseq 1..=8 × pos0%4 0..=3` legacy-vs-tight and tight-vs-fold byte comparisons, zero-completed-block KT-only cases and a two-run tick with an absent run.
- **Verification performed (no GPU):** `glslc -O --target-env=vulkan1.3` + `spirv-val --target-env vulkan1.3 --scalar-block-layout` green on `qsa_union8`, `qsa_union`, `attn_qsa_u`, `qsa_k`; `cargo build --release -p cherry-inkling2-vulkan` 0 warnings; `cargo test -p bespoke-cherry-inkling2` 28/28. Kernel-kb records `records/2026-12-01_roi14-*`, `records/2026-12-01_roi15-*` + index lines.
- **Owner gates before adoption (ground rule 4):** `shaderstats` (expect LDS 41,408 B for `attn_qsa_u`, 32,844 B for `qsa_union8`, 0 spills / 0 scratch, record waves/CU), `selftest --filter kv|qsa_qk|qsa_cache|qsa-cache-miss|qsa-cache-collide|ckpt`, `spec-check` widths 0,1,3,5,7 on 32k and long (0/64), paired fresh-process W=5,7 A/B for union8 and `(GRID,FOLD)` 2×2 `bench-ram` A/B. No default flip or deploy until those pass.

- **GPU feedback / fixes (same date, owner run):** ROI #15 passed on card (`qsa_k_15 tight-grid 0 fold 0 ok`). ROI #14 selftest exposed two bugs, both fixed without touching the algorithm: (a) `qsa_union8` scan check indexed `uhead[8 + block]` although entries are sorted by block, so row r's j-th block (`16*r+j`) has rank `4*r+j`; the shader output (`first [65536,65537,...]`, U/nu correct) was right and the check was wrong. (b) `attn_qsa_u` staged QS for all 8 rows unconditionally (`i < 768`), reading past the fixture's `q` buffer whenever `nrow < 8` (GPUVM fault at 0x3000, zero scores); the loop is now bounded by `96u * nrow`. Re-verified: `spirv-val` on `attn_qsa_u` / `qsa_union8`, release build 0 warnings, 28/28 unit tests. No new GPU run by this task.

## L-046 · Wave-3 ROI #16 (`router_gemv1`) + ROI #17a/b (`attn_merge` 4× unroll & opt-in Q8_1 epilogue)

- **Date:** 2026-12-01
- **ROI #17a (ALWAYS ON):** `attn_merge.comp` and `attn_qsa_merge.comp` 4× unroll on all three strided chunk loops (`cm`, `ce`, `A`), preserving exact ascending-`c` evaluation order (no reassociation). Verified on RX 6900 XT: `selftest --filter attn_merge` 92/92 bit-exact + 32/32 Q8_1 byte-compare ok, `ckpt` 4/4 bit-identical, 32k `spec-check --prompt 32000 --widths 0,1,3` 0/64 mismatches (`W=0 16.7 ms/step`), `bench-ram 32768` **`13.97 → 13.84–13.95 ms/step`** (new best, broke 13.9 ms!).
- **ROI #16 (`CHERRY_ROUTER_GEMV1`, default 0):** `router_gemv1.comp` fuses `n=1` `router` + `topk` into 1 WG. Verified bit-exact (`selftest --filter router_gemv1` 16/16 seeds incl. ties + NaN bias, 32k `spec-check` 0/64 mismatches), but paired `bench-ram 32768` measured `14.02–14.04 ms/step` vs `13.84–13.95 ms/step` baseline (1-WG CU underutilization) → kept opt-in (`0`).
- **ROI #17b (`CHERRY_MERGE_XQ_O`, default 0):** `attn_merge.comp` epilogue emits `o`'s Q8_1 input directly into `b.xq + Q4_PF_MAX` (fixed `mx = local_mx` XOR 8/16 for NaN parity with `x_quant.comp`, fixed `Q4_PF_MAX + k.n * o_blocks * 40 <= b.xq.bytes` bounds check). Verified bit-exact (`selftest --filter attn_merge` 32/32 Q8_1 byte-compare ok, 32k `spec-check` 0/64 mismatches), but paired `bench-ram 32768` measured `14.15 ms/step` vs `13.84–13.95 ms/step` baseline (extra VGPR/shuffle work in 24-WG wave32 merge + barrier outweighs 2-WG `x_quant`) → kept opt-in (`0`).

## L-047 · Wave-3 ROI #12 (`CHERRY_XQ_FUSE`): fused Q8_1 epilogue in `rmsnorm.comp` (opt-in, static gates only)

- **Date:** 2026-12-01
- **Shader:** `rmsnorm.comp` push grows 104 -> 128 B with `xq0/xq1/xq2` only (no `xq_count`, no extra field); `Y[3072]` LDS = 12 KiB. Phase-1 strided reduction is verbatim, so `s2`/`sc` are unchanged. The output loop stores `yn = (v[j]*sc)*wv.v[i]` to `y`, stages it into `Y`, and (only for WG-uniform `xqa != 0`) adds one barrier plus two passes of 4-lanes-per-32-channel x_quant math (xor-1/xor-2, `mx/127`, guarded `1/dx`, `round`/clamp/pack4, full 40-byte block). Zero addresses = zero extra barriers / zero LDS writes, bit-identical to the old path.
- **Host (`engine.rs`):** strict `CHERRY_XQ_FUSE=1` opt-in (default 0). `rmsnorm_n` gains `Option<[u64;3]>` and asserts a 128-B push; `fused_xq_regions` mirrors `x_quant_pf`/`q4_pf`'s gates and `base + i*stride` layout, bounds-checks OFFSETS into `b.xq` and keeps decode inside `Q4_PF_MAX`. Wired ONLY to the batched attention-input rmsnorm in `visit()` (no `rq`, not messages, batch_norm on, non-emu/non-prof); shared norms pass `[xq0,0,0]` and downstream still receives `[xq0;3]`. `x_quant_pf`/`q4_pf` return the already-emitted regions and skip their dispatches; no `rec.barrier` was added — the fused dispatch's implicit post barrier is the single RAW epoch before the L1071 reader group.
- **Not wired (negative findings, also in `kernel-kb/deadends.md`):** `ctrl_post_w4.comp` (16 channels/WG + 4 lanes per channel + wrong buffer); decode `mix_b` FFN `b.xn` (pass-2 red-team: zero quantizing consumers, `mmv_moe_situ` reads fp32 directly; `mix_b_32` also excluded); loop-message norms (`ctrl.comp`), post-ctrl norms (no dot4 reader), prelude embedding norm, final head norm (`mix_b`) and its `b.hg` x_quant, `o`/MoE-down/per-GEMM fallbacks.
- **Verification performed (no GPU):** `glslc -O --target-env=vulkan1.3 -Ishaders` + `spirv-val --target-env vulkan1.3 --scalar-block-layout` green; `spirv-dis` shows 8 `Round`, 4 `OpGroupNonUniformShuffleXor` (1/2), 0 `OpFma`; release build 0 warnings, lib tests green. New `selftest --filter rmsnorm_xq` fixture covers 16 cases (n=1/4 × D=2304/3072 × count=1/3 × shared/distinct), f32 bit-compare + 40-B byte-compare + same-CB replay.
- **Owner gates before adoption (ground rule 4):** run that selftest on card (0 diffs), `AUX_PROF=1` confirms the `x_quant` dispatches disappear from the fused paths, `spec-check`/`spec-mt` bit-identical, `shaderstats` 0 spills / 12 KiB LDS, paired fresh-process `bench-ram 32768` A/B with 95 % CI. No default flip or deploy until those pass; `[INFERENCE]` gain is the audit's 0.335 ms/step, not a measurement here. Kernel-kb record `records/2026-12-01_roi12-rmsnorm-xq_attempt01.md`.

## L-048 · Wave-4 ROI #18 (cold-DRAM dense tune + q/gate key split + dot4 sweep + Q4_K dot4): static gates only

- **Date:** 2026-12-01
- **Tune (`tune.rs`, v26):** `key_t(t, moe, nb, situ, tag)` appends `-{tag}`; `key()` is the empty-tag wrapper. Dense `q` / `gate` visits get separate keys, and the dedicated `-dot4` key sweeps `5000 + NBB*16 + WAVES` (`NBB in {nb, max(nb/2,1)}`, `WAVES in {2,4,8}`) with synthetic x_quant Q8_1 bytes. ROI #8's `ic_flush.comp` scratch is reused (no `ic_evict.comp`): the existing flush is interleaved with dense fmt 2/3/4/5, rows >= 512, `nb in 1..=8` candidates under `CHERRY_TUNE_COLD != 0`; candidate timing still comes from the named profile entry, never `values().next()`. `CHERRY_TUNE_DOT4=0` forces the canonical single-dispatch fallback.
- **Engine (`engine.rs`):** `choice_t` / 5-arg `choice_s` carry the tag; `mmv_l_q4` and its non-xq fallback use `dense_tag(label)` (`q` / `gate` only). `mmv_pipe` guards `>= 5000` explicitly and re-decodes it to canonical mmv7/mmv — no mmv7/mmv6/mmv3 fallthrough. The dot4 branch passes all NINE spec words (with `t.fmt` at index 8) on both fallback and tuned paths, clamps `NBB` to `>= 1` and steps `b0 += NBB` over row-disjoint chunks. `CHERRY_MMV7_Q4_DOT4=1` is a strict opt-in (default 0) for fmt 3; the same predicate gates `q4_pf`, `fused_xq_regions` and the `o` pre-xq region so Q4_K layers only use Q8_1 bytes when the shader arm is enabled.
- **Shader (`mmv7_q5_q6_dot4.comp`):** FMT=3 Q4_K arm reuses the Q5_K 6-bit `sc`/`mn` decode with a 144 B block, low/high nibble at `blk+16+32*j+l0` shifted by `4*hi` (payload 0..15 = exact i8 per `dq.glsl` / `gemm_mmq`), and the FMT=4 dot/min-term arm (`FMT != 5u`). A throwaway CPU decode of 200 random blocks matched `gguf_dequant` exactly (max abs diff 0.0); no GPU binary was run.
- **Verification performed (no GPU):** `glslc -O --target-env=vulkan1.3 -Ishaders` + `spirv-val --target-env vulkan1.3 --scalar-block-layout` green on the shader; `cargo build --release --manifest-path .../cherry-inkling2-vulkan/Cargo.toml` 0 warnings; `cargo test --manifest-path .../engine/Cargo.toml --lib` 31/31 green with three new tune tests (`key_t` tags, 5000 encoding / FMT index 8, `dot4_nbb(1) == 1`). New `selftest --filter q4_dot4` (alias `mmv7_q4_dot4`) fixture covers K x M = 2304x3072, 2304x2304, 3072x1024, 2304x512 at nb = 1/2/4/8, CPU gguf_dequant byte check plus per-32-group relL2 < 1e-6 and 0 nonfinite.
- **Owner gates before adoption (ground rule 4):** run that selftest on card, `shaderstats` (0 spills / 0 scratch, LDS = FMT=4, VGPR <= FMT=4 + 4), fresh tune dirs for `CHERRY_TUNE_COLD=0/1`, `CHERRY_TUNE_DOT4=0/1` and `CHERRY_MMV7_Q4_DOT4=0/1` with `jq v26-*` dumps, `spec-check --widths 0,1,3,7`, KL vs the pre-#18 binary, and 3-rep paired `bench-ram 32768` A/B (keep default change only at >= +2 % combined). No default flip or deploy until those pass. Kernel-kb record `records/2026-12-01_roi18-q4-dot4-cold-tune_attempt01.md`.

## L-049 · Wave-4 ROI #19 (`mix_a_conv_32` + `mix_b_32` conv commit): static gates only

- **Date:** 2026-12-01
- **Shader (`mix_a_conv_32.comp`, new):** wave32 twin of `mix_a_conv`, `local_size_x = 32`, constant IDs 0 = NS / 1 = NQ, grid `(D/32, n, 1)`; `mix_a_32`'s prefix + the exact 176-B conv push; `xin` / `past` / `conv_row` / `commit` / `capture` verbatim (FMA shape preserved). All 60 partial slots are zero-initialized before the NS/NQ-active products, then reduced with `subgroupAdd` / `subgroupElect` into `red[4][60]` and written as `[row][72][60]` (lanes `t` and `t+32`), the layout `mix_b_32` already reads. n=1 keeps capture + inline commit; n=2..8 keeps conv_state read-only and the chist capture on WG row 0.
- **Shader (`mix_b_32.comp`):** push extended with `mix_b`'s 180-B conv tail; row-0 workgroups commit one channel per lane at `nseq >= 2` with loads before stores and the `cflags` bit-2 routed-combine branch verbatim. A zero conv block leaves the gate closed.
- **Engine (`engine.rs`):** `K::mixes` no longer forces wave64 when any mix has a deferred conv; under `w32` a conv-carrying mix dispatches `pipe_w32("mix_a_conv_32", &[states.len(), nq])` on `(D/32, n, 1)` (176-B assert, NS/NQ specializations). `mix32_on()` stays OPT-IN (`CHERRY_MIX32=1`, default 0) with the doc corrected — the owner runs the paired GPU A/B + KL + spec-check first and flips with the corrected `CHERRY_NO_MIX32` polarity only if it wins.
- **Verification performed (no GPU):** `glslc -O --target-env=vulkan1.3 -Ishaders` + `spirv-val --target-env vulkan1.3 --scalar-block-layout` green on both shaders; `cargo build --release --manifest-path .../cherry-inkling2-vulkan/Cargo.toml` 0 warnings; `cargo test --manifest-path .../engine/Cargo.toml --lib` 31/31 green. New `selftest --filter mix_a_conv_32` fixture compares conv mode 2 + `mix_a_32` + `mix_b_32` against `mix_a_conv_32` + `mix_b_32` bitwise on y / conv_state / chist / n*72*60 partials / dst at n=1/4/8, flags 1/3, chist on/off, plus row-0 invariance at fixed ostride.
- **Owner gates before adoption (ground rule 4):** run that filter on card, `shaderstats` (0 spills / 0 scratch, LDS unchanged, VGPR <= twin + 8), existing `mix32` / `mix_a_conv` filters, `spec-check --widths 0,1,2,3,4,7`, KL vs the pre-#19 binary, and 3-rep paired `bench-ram 32768` A/B (flip only at >= +2 %). Kernel-kb record `records/2026-12-01_roi19-mix-a-conv-32_attempt01.md`. No default flip or GPU binary in this task.

## L-050 · Wave-4 ROI #20 (`conv_kv_fused` K/V clip + `attn3` Q clip / inline reltab bias): strict opt-in, static gates only

- **Date:** 2026-12-01
- **Toggles:** `CHERRY_CONV_KV_ROPE=1` and `CHERRY_ATTN3_QB=1`, BOTH strict 0/1 boot-time opt-ins (default `0`). They are ANDed into `afuse` with `conv_kv_fuse()`, `!emu`, non-prefill (`pf`), `AUX_NO_ATTN3` unset and `!(qsa && qsa_slot_ok(full slot))`: all 40 SWA visits and every non-QSA full visit fuse even under `--qsa`; the 8 QSA full visits keep `qkvr` + `reltab` + `attn_qsa`. The arm rides replay bit 5 (`ARM_ATTN_FUSE`) and a fresh pipeline spec, so no stale CB can replay across a toggle flip.
- **Shader (`conv_kv_fused.comp`):** retile to 64 lanes per 128-dim head (dims `t`, `t+64`), `grid.x = 2 * C.div_ceil(128) = 16`; `conv_out` returns both rows' values in registers (no intra-row `y` RAW) and, when `kv=1`, applies verbatim qkvr K clip (`mul=1.0`) + `rot&2` fwht or V rmsnorm + `rot&4` fwht before storing. Push 128 -> 144 B (`kv`, `rot`, `thr`, `eps`); mode 1 / commit / history untouched. `qkvr.comp` gains `constant_id=0 KV=1u` (heads 24..39 only), and every unfused engine dispatch passes spec `[1]`.
- **Shader (`attn3.comp`):** constant-ID audit confirmed 7 is already MLP (ROI #6), so **QB = 8, TAB = 9** (both default 0). `QB=1`: one wave64 clips the three query heads with `qclip`, `tau`, and optional `rot&1` fwht, publishes `QCF[3][32]` behind a WG-uniform barrier before the old QS staging read. `TAB=1`: one wave64 clips R with `rclip + h*16*4` (NOT 128*4) and publishes `RR[3][16]` / `SK[3]`; each key then computes reltab's exact 16-product sum plus the sink subtraction inline. Every new `wg_sum` runs under WG-uniform control flow with a barrier between calls; with both constants 0 all new code is dead-stripped. Push 148 -> 212 B (`r`, `qclip`, `rclip`, `relb`, `sink`, `thr`, `rthr`, `alpha`, `floor_`, `full`, `rot`; raw `r` is required because attn3 never carried it) with 256-B layout asserts; unfused pushes/specs stay byte-identical.
- **Verification performed (no GPU):** `glslc -O --target-env=vulkan1.3 -Ishaders` + `spirv-val --target-env vulkan1.3 --scalar-block-layout` green on `conv_kv_fused.comp`, `qkvr.comp`, `attn3.comp` (the installed glslc rejects the documented `--scalar-block-layout` spelling; the shaders use explicit `layout(scalar)` qualifiers). `cargo build --release --manifest-path .../cherry-inkling2-vulkan/Cargo.toml` 0 warnings; `cargo test --manifest-path .../engine/Cargo.toml --lib` 31/31 green. Host asserts pin conv 144 B, qkvr 88 B, reltab 48 B, attn3 148/212 B. New `selftest --filter conv_kv_rope` covers hd=0/128 × mode 0/2 × rot=0/2/4/6; new `selftest --filter attn3_qb` covers full/SWA, rot 0/1, n=1/4, multi-chunk, KVarN + f16 SWA and the dist-extent clamp, both requiring 0 bit diffs. Kernel-kb records `records/2026-12-01_conv-kv-rope-attempt01.md` and `records/2026-12-01_attn3-inline-qb-attempt01.md` + index lines.
- **Owner gates before adoption (ground rule 4):** run both filters on card (0 bit diffs), `RADV_DEBUG=shaderstats` (0 spills / 0 scratch, no LDS growth, VGPR <= qkvr head + 8), `spec-check --widths 0,1,2,3,4,7`, full selftest, and 3-rep paired `bench-ram 32768` A/B with the two toggles off in the same binary; flip defaults only at >= +1 %. No default flip or GPU binary in this task.


## L-051 · Wave-4 ROI #19 / #17b / #20 follow-ups: wave32 mix slot stores, H-reuse Q8_1 epilogue, decoupled K/V fusion (static gates only)

- **Date:** 2026-12-01
- **ROI #19 follow-up:** `mix_b_32.comp` reads the 72 phase-1 partials with four in-flight direct non-coherent `F32(p.part + …).v[0]` loads per iteration (plus the `t + 32` half), accumulating strictly `s0 += a0; s0 += a1; s0 += a2; s0 += a3;` in ascending `k` — the row-count-invariant order. `mix_a_32.comp` and `mix_a_conv_32.comp` drop `float a[60]`, `shared float red[4][60]` and `barrier()`: each NS/NQ-active slot among the 45 Gram/query candidates gets one `subgroupAdd(v[s] * v[s2])` / `subgroupAdd(v[s] * qv[qi])` written directly by `subgroupElect()`; the remaining slots get a direct `0.0` store with no subgroup operation. `pipe_w32` forces one 32-lane subgroup, so no cross-subgroup fold is lost. Push sizes and the `[row][72][60]` layout are unchanged; `CHERRY_MIX32` stays default 0.
- **ROI #17b follow-up:** `attn_merge.comp` stages all 128 post-gate outputs into the already-allocated `H[128]` behind one WG-uniform barrier; 16 lanes (4 blocks × 4 parts) read eight consecutive H values and run x_quant.comp's exact `mx` / `sum` / XOR-1/2 / `dx` / `inv` / `round` / `clamp` / `pack4`. SPIR-V XOR shuffles drop from 13 to 4 and the active epilogue lanes from 128 to 16; wave32 and wave64 share the same 4-lane partition. `engine.rs`: removed the explicit `rec.barrier(g)` after `attn_merge` when `xq_o != 0` — the dispatch is outside any group, so `Rec::dispatch`'s post barrier is already the single RAW epoch. `CHERRY_MERGE_XQ_O` stays default 0.
- **ROI #20 follow-up:** `conv_kv_fuse_arm(k)` (conv_kv_fuse && conv_kv_rope && !emu && !pf && !attn_pf_off && !skip("conv")) is now independent of `attn3_qb()`. `afuse` = that predicate + attn3_qb + `!AUX_NO_ATTN3` + the non-QSA-full exclusion. The conv receives `kv = kv_fuse`; every `!afuse` visit dispatches `qkvr` with spec `[(!kv_fuse) as u32]` (KV=0 → only Q/R heads, reltab still runs), so `CHERRY_CONV_KV_ROPE=1` can be A/B'd alone on all 48 layers including QSA full visits. Replay key gains `ARM_CONV_KV_ROPE` (bit 6) for the K/V-only state alongside `ARM_ATTN_FUSE` (bit 5) for the full state; both toggles remain strict boot-time opt-ins default 0.
- **Verification performed (no GPU):** `glslc -O --target-env=vulkan1.3 -Ishaders` + `spirv-val --target-env vulkan1.3 --scalar-block-layout` green on `mix_a_conv_32.comp`, `mix_a_32.comp`, `mix_b_32.comp`, `attn_merge.comp` (4/4); `spirv-dis` shows exactly 4 XOR-shuffles in the merge; `cargo build --release --manifest-path .../cherry-inkling2-vulkan/Cargo.toml` 0 warnings; `cargo test --manifest-path .../engine/Cargo.toml --lib` 31/31 green. Kernel-kb records `records/2026-12-01_mix32-slot-direct-4x_attempt01.md`, `..._attn-merge-q4o-h-reuse_attempt01.md`, `..._conv-kv-rope-decouple_attempt01.md`.
- **Owner gates before adoption (ground rule 4):** run `selftest --filter mix_a_conv_32` and `--filter mix32` (0 bit diffs), `selftest --filter attn_merge` Q8_1 byte-compare and `conv_kv_rope` / `attn3_qb` filters on card, `spec-check --widths 0,1,2,3,4,7`, KL vs the pre-follow-up binary, `shaderstats` (0 spills / 0 scratch), `AUX_PROF=1` confirmation of the removed barriers/dispatches, and paired fresh-process `bench-ram 32768` A/B for each toggle in the same binary. No default flip or deploy until those pass.

## L-052 · Batch 3A prefill GEMM occupancy + Q5_K dot4: four strict opt-ins, static gates only

- **Date:** 2026-12-01
- **Toggles / replay:** `CHERRY_IQ3_RAW128`, `CHERRY_DENSE_TK32`, `CHERRY_DENSE_RN4`, `CHERRY_MMQ_Q5K` all parse strictly (`0`/`1`, trimmed) and default `0` via one `cfg01()` helper cached per call site in `engine.rs`. New replay bits 11/12/13/14 are ORed only when `k.pf() && k.spec != 2`, so decode and spec=2 verify are bit-untouched; bits 0-10 (Tier 1) are unchanged and bit 15 stays free.
- **W1 (`CHERRY_IQ3_RAW128`):** `gemm_mmq.comp` gains `RAWCS` at constant_id 11. At `RAWCS=2` (fmt 9, RAW=1, RN=4 only) it stages 128-K / 52-B records (`RW` 12,800 -> 6,656 B; `RMIS` deleted; `SM` 1,024 -> `SG[32]`+`SM4[16]` = 192 B; RPS 13 -> 7), using aligned dword loads + funnel shifts (13 loads at mis=2, 14 at mis=0 per record) and a commit at `k0&127==96` / prefetch at `k0&127==0`. Declared projection: 22,212 B; expected shaderstats 21,184 B (21,248 B at 256-B rounding), 3 WGs/CU. Host appends the 12th spec word (`2`) ONLY at the IQ3 gate_up `gemm_mmq` call; every other caller keeps 11 words and `RAWCS=0`.
- **W2 (`CHERRY_DENSE_TK32`, `CHERRY_DENSE_RN4`):** dense v5 `TK=32` only when `K%32==0 && (K/ks)%32==0` (one-time warning otherwise, auto rule intact); `RN=4` sets `TN=64` and BOTH `engine.rs` and `selftest.rs` grids use `gy=n.div_ceil(rn*16)` (the hardcoded 128 would drop half the tokens). No new spec constant or buffer.
- **W3 (`CHERRY_MMQ_Q5K`):** `gemm_mmq_v5.comp` gains an FMT=4 / 176-B `v_dot4_i32_i8` arm with Q4_K-style `sc/mn` min term (no `HALF_SCALE`), widening only the `Wm`/`Xsum`/dot guards to `MIN_TERM`. `mmq_fmt()` deliberately stays `2|3|5|9|11`; canonical `fmt 4` visits with `mmq_active() && mmq_v5() && mmq_xq()` route from gemm2 to v5 via a dedicated predicate in `gemm_inner`. No new push field, spec word or allocation.
- **Selftest:** dense v5 now dispatches the full 2x2 `TK in {64,32} x RN in {8,4}` matrix for fmt 2/3/5 (and fmt 4 when a Q5_K tensor exists), byte-gates every tile against the TK64/RN8 control, and asserts the matrix cannot collapse; A256 and the new IQ3 RAW128 canonical twin (12-word spec, XQ=0 / f32 X) gate `to_bits()` equality with their shipped twins; `soa_check` adds `"mmq4 RAW1 RAW128"` with SOA at index 10 (never a 13th word). New `q5k_dot4` filter mirrors the v5 decode on CPU, checks it against `gguf_dequant(Q5_K)` at 1e-6, and gates the TK64/TK32 dense GEMM at rel L2 < 1e-6, 0 nonfinite and 0 TK bit-diffs.
- **Verification performed (no GPU):** `glslc -O --target-env=vulkan1.3 -Ishaders` + `spirv-val --target-env vulkan1.3 --scalar-block-layout` green on `gemm_mmq.comp` and `gemm_mmq_v5.comp`; `spirv-dis` shows 2,304 `OpSDot` in the v5 SPIR-V (no scalar fallback). `cargo build --release -p cherry-inkling2-vulkan` finished with **0 warnings**; `cargo test --release -p bespoke-cherry-inkling2` **34/34 PASS**. No GPU binary was run.
- **Owner gates before adoption (ground rule 4):** full selftest and `--filter q5k_dot4` on card, `RADV_DEBUG=shaders,shaderstats` per specialization (RAW128 LDS <=21,248 B at 3 WGs/CU, VGPR <=168, ScratchSize 0; dense arms VGPR <=128, TK32/RN8 and TK32/RN4 <=16,384 B, TK64/RN4 <=21,333 B; check `lgkmcnt` for `SG[32]` bank conflicts), `spec-check --widths 0,1,3,7`, Q5_K KL/top-1/NLL gate, and the five fresh-process ABBA sweeps in the plan (`AUX_NO_REPLAY=1` in both arms). Keep all four toggles at 0 until those pass. Kernel-kb records `records/2026-12-01_iq3-raw128-planB_attempt01.md`, `..._dense-tk32-rn4_attempt01.md`, `..._mmq-q5k-attempt01.md`; Plan A 64-K records are in `deadends.md`.

## L-053 · Batch 3A Pass-3 diff red-team fixes: static gates only

- **Date:** 2026-12-01
- **`gemm_mmq.comp`:** both prefetch sites pass `k0 + RAWSPAN` (128 for RAW128, 256 otherwise) to `raw_load()`, never `(k0>>8)+1` (which double-shifted into `sb = 0` on the shipped path). The RAW128 canonical loader now uses `a0 = a - mis`, `qs = a + 2 + 32q`, `ax = a + 66 + 16q`: `d` stays in the HIGH half of `U32(a0)` at `mis=2` (no shift; `rb16(r,mis)`), while `mis=0` pairs `d` with `qs` bytes 0..1 in the same word. Words 1..8 cover all 32 qs bytes, 9..12 the 16 aux bytes (`j=8` mixes qs 30..31 with aux 0..1 at `mis=0`); aux offset is `4*(j-9)+2-mis`, not `64+16q`. Mis=2 keeps 13 dword loads, mis=0 needs 15.
- **`engine.rs`:** replay bit 14 is ORed only with `pf_arm && mmq_q5k() && mmq_active() && mmq_v5() && mmq_xq()`, matching `gemm_inner`'s Q5_K routing; the stale `mmq_fmt()` comment no longer says Q5_K stays on gemm2.
- **Verification performed (no GPU):** a throwaway Python byte-offset model of the 13 staged words against `stage()`'s `rb16`/`rb32` reads and `dq.glsl`'s canonical addresses reported **0 byte diffs** for `mis=0/2`, `q=0/1`, `ib4=0..3`, `l=0..3` over every staged byte index 0..51 (50 meaningful bytes per case; the two trailers at `mis=0` are don't-care). `glslc -O --target-env=vulkan1.3 -Ishaders` + `spirv-val --target-env vulkan1.3 --scalar-block-layout` green on `gemm_mmq.comp`; `cargo build --release -p cherry-inkling2-vulkan` 0 warnings; `cargo test --release -p bespoke-cherry-inkling2` 34/34 PASS. No GPU binary was run.
- **Owner gates:** unchanged from L-052; all four toggles stay at 0 until the card selftest, shaderstats and paired A/B ladder pass.


## L-054 · Batch 3A card results: Q5_K dot4 default ON, RAW128 / TK32 / RN4 refuted

- **Date:** 2026-12-01
- **Adopted - `CHERRY_MMQ_Q5K` default 1:** the owner's paired 4096-token A/B is a SLAM-DUNK: **-51.3 ms** overall, `gemm_gate_up` 121.4 -> 93.4 ms, `q` 109.0 -> 91.5 ms, `k` 42.3 -> 37.1 ms; KL 0.004628, top-1 98.90 %, spec-check 0/64, `q5k_dot4` 8/8 PASS. `cfg01_default("CHERRY_MMQ_Q5K", true)` keeps strict `0`/`1` parsing; `CHERRY_MMQ_Q5K=0` is the opt-out back to gemm2. Replay bit 14 still requires `pf_arm && mmq_q5k() && mmq_active() && mmq_v5() && mmq_xq()`, so a recorded CB cannot replay across the flip. The v5 shader and its `q5k_dot4` fixture are unchanged by this entry.
- **Refuted - `CHERRY_IQ3_RAW128`:** +48 ms on `gemm_gate_up` over 4096 tok with relL2 1.493. `gemm_mmq.comp` restored to clean HEAD `8c859fa`; `CHERRY_IQ3_RAW128`, `ARM_IQ3_RAW128` (bit 11 now free), the 12th spec word at the gate_up dispatch and both selftest RAW128 arms (`gemm_mmq` canonical twin, `soa` `mmq4 RAW1 RAW128`) removed.
- **Refuted - tiling levers:** `CHERRY_DENSE_TK32=1` +3.8 ms (bit-exact), `CHERRY_DENSE_RN4=1` +28.9 ms (bit-exact). Both stay clean strict opt-ins at default 0 with replay bits 12/13; no default flip. Three dead-end rows added to `kernel-kb/deadends.md`.
- **Selftest gate correction:** `gemm_mmq_v5` vs FP32 `gemm2` is gated on rel L2 <= 1.0e-2 + 0 nonfinite only - INT8 Q8_1 and FP32 can never be bit-identical. `bit-diffs == 0` is kept only for the dense TK32-vs-TK64/RN8 control twin and wave32-vs-wave64 twins of the same pipeline; the A256-vs-v4 bit compare is now diagnostic, not a gate. The TK/RN matrix and its `tk32_seen && rn4_seen` collapse guard stay.
- **Verification performed (no GPU binary in this task):** `cargo build --release -p cherry-inkling2-vulkan` 0 warnings; `cargo test --release -p bespoke-cherry-inkling2` 34/34 PASS; `spirv-val --target-env vulkan1.3` green on the release `gemm_mmq_v5.spv` (and on the reverted `gemm_mmq.spv`). The card numbers above are the owner's Batch 3A measurements, not re-measured here; L-052/L-053 remain the pre-measurement design record and are superseded by these results.

## L-055 · `gemm_mmq` selftest: dense RN=4 v4 skip + one input per tensor

- **Date:** 2026-12-01
- **Reported failure:** 18 FAILs from the expanded dense TK/RN matrix. (1) Dense RN=4 cases still dispatched v4 `gemm_mmq`, whose grid is `gy = nb.div_ceil(128)`; only 64 of the 80 token tiles were written, so its gemm2 compare read stale zeros (rel L2 ~0.45). (2) Each `(tk, rn)` tuple redrew `x` from the running `lcg` seed, so a TK32/RN4 tile was bit-compared with the `(64, 8)` control on different activations (20480/20480 bit-diffs).
- **Fix:** `v4_dense_ok = !is_dense || rn == 8` gates both v4 pipes (wave64 and wave32) and the v4-vs-gemm2 print/gate; MoE RN=4 and the dense RN=8/TK=64 control are unaffected. `x_cache: HashMap<(fmt, name), Vec<f32>>` caches one activation draw per tensor; every tile rewrites the same `xs` bytes, so the per-pipe `x_quant` produces identical `xq` for all four tiles and the control comparison is meaningful.
- **Verification performed (no GPU binary):** `cargo build --release -p cherry-inkling2-vulkan` finished with 0 warnings; `git diff --check` clean. Card re-run is the owner's gate; no selftest kernel was executed here.

## L-056 · Tier 2 non-GEMM prefill kernels: static implementation, all arms opt-in

- **Date:** 2026-12-02
- **Added:** `x_quant3.comp` (3 Q8_1 regions, one dispatch, conservative NEED_SUM incl. Q5_K's v5 min term), `conv_pf_fused.comp` (n=2048 precombine, register-hoisted conv taps, one run-grid commit), `gemm2_gf.comp` (one F32 gain+forget dispatch), `mix_fused.comp` (wave64 phase1/2/3, 8,992 B LDS, 64-lane store guard), `router_mrow.comp` (4 rows/WG, sentinels on invalid rows, one uniform barrier); `attn_pf.comp` now supports RT 21/42 via spec id 6 with a 63-query pass stride and pass-bounded key windows (id 5 stays SRC32).
- **Host:** strict boot-frozen toggles with no-op defaults; replay bits 19..22 are prefill/spec!=2 only. `segment_cb` computes Tier 2 arms from `rec_n`, the batch size actually handed to `record_into` (raw `n` on early paths, `nb` on cached paths), while every legacy bit keeps its pre-change raw-`n` input (two-pass mask, so decode/verify CB keys are unchanged). `K` now carries `prof`, so the mix / conv / x_quant gates use the same flag as Engine instead of re-reading `AUX_PROF`. `nrun` is pinned for the un-capped fused-conv grid. Stage A barrier audit removed nothing: x_quant WAR/RAW, gpu.rs indirect-qargs, `host_barrier` and `Rec::begin`'s first-command barrier remain.
- **Selftest filters:** `x_quant3`, `pf_ctrl_gf`, `pf_mix_fused`, `pf_router_mrow` (fresh fixtures with poisoned-scratch CB replay); `pf_case` keeps `(1,8,1)` and now supplies the RT spec. The `pf_mix_fused` fixture derives each row's inputs from `(ns, nq, eps, state, row, channel)`, so the row-0 invariance check compares identical activations across n. No default flipped; the estimated combined #9/#10/#11 saving (~1.3-2.1 % end-to-end) is below the +2 % gate, so those three must be measured as one combined arm before any flip.
- **Pass-3 red-team fixes (static):** `conv_pf_fused`'s commit reads `hs[3 + j]` (was `hs[k + 3 + j]`: OOB for k>0 and the wrong tap); `mix_fused` is launched `(n, 1, 1)` in Engine and selftest (grid.y = 1, the WG walks all nine slices); `segment_cb` splits legacy vs Tier 2 arms as above; the mix/conv/x_quant profile gate is `K.prof`; the `attn_pf` RT comment notes that plan §7.3's `spec id 5` is stale (id 5 is SRC32, RT is id 6).
- **Verification performed (no GPU):** `glslc -O --target-env=vulkan1.3 -Iengine/shaders` + `spirv-val --target-env vulkan1.3 --scalar-block-layout` on **100/100** `.comp` files (including an RT=42 variant of `attn_pf`); `cargo build --release --bin cherry-inkling2-vulkan` finished with 0 warnings; `cargo test --release -p bespoke-cherry-inkling2` **34/34 PASS**. No full-model benchmark was run and `inkling2-bespoke.service` was not touched. GPU selftest/parity/shaderstats/oracle/ABBA gates remain the owner's Pass-3 gate; latency, KL and speedup are unmeasured here (`kernel-kb/records/2026-12-02_tier2-nongemm-prefill_attempt01.md`).

## L-057 · Tier 2 card selftests: four fixture bugs, all host-side

- **Date:** 2026-12-02
- **Card report (owner, four filters):** `x_quant3` 12/12 `sum=false` cases FAIL with 512/1546/682/2056 byte diffs and 0 nonzero sum words, `sum=true` 12/12 PASS; `pf_ctrl_gf` n=1 PASS, n=4 13,824+13,824 and n=2048 9,432,576+9,432,576 bit diffs with row 0 clean; `pf_mix_fused` panic 124 == 180 (`mix_b push layout`); `pf_router_mrow` panic `len 128, index 128`.
- **Root causes (all four in the selftest host fixtures, not in the shaders/engine):** (1) `x_quant3_check` compared a contiguous `total/40*36` byte prefix, which splices each block's sum word into the compare and shifts every later block; the reported 512 diffs = 64 blocks x 4 sum bytes x 2 (fresh + replay) at K=2304, exactly the prefix arithmetic. (2) `pf_ctrl_gf_check`'s baseline `gemm2` push set `ldx = D` (2304) for the packed `[n][64]` cgate buffer, so every row > 0 read out of bounds; n=1 read row 0 only. (3) `pf_mix_fused_check`'s baseline `mix_b` push omitted the 4 B pad and 52 B conv-commit tail that `mix_b.comp` declares and `Engine::mixes` always sends (zeroed when no conv). (4) `pf_router_mrow_check` wrote rows 1/2 of `logits` unconditionally, out of bounds for n=1.
- **Fixes:** per-40-B-block comparison of words 0..8 in the no-sum arm (word 9 still pinned to +0.0f, `sum=true` still compares all 40 B); `ldx = K` in the baseline push; the zero pad + zero conv tail on the baseline `mix_b` push; per-row guards (`n > 1`, `n > 2`) on the special logits. No shader, Engine, toggle, replay-bit or test threshold changed; nothing was weakened.
- **Verification performed (no GPU binary):** `glslc -O --target-env=vulkan1.3 -Iengine/shaders` + `spirv-val --target-env vulkan1.3 --scalar-block-layout` 100/100 shaders (and the eight implicated control/fused pairs individually); `cargo build --release --bin cherry-inkling2-vulkan` finished clean; `cargo test --release -p bespoke-cherry-inkling2` 34/34 PASS. No benchmark was run and `inkling2-bespoke.service` was not touched. Card re-run of the four filters is the owner's gate.
- **Card follow-up (2026-12-02):** `x_quant3` 24/24, `pf_ctrl_gf` 0+0 bits at n=1/4/2048 and `pf_router_mrow` 8/8 PASS; `pf_mix_fused` passed n=1/ns=4/nq=1/eps=0 then panicked `slice write out of range (25920 + 2160 > 8704)`. Cause was a **doubled element offset** in the fixture: `Slice::write` takes a float index and multiplies by 4 itself, but the last-row zeroing passed `base * 4` (n=4: 1620*4=6480 elements -> 25,920 B). Fix passes `base`; the existing `n*9*60*4` allocation is exactly sufficient for n=1/4/8/64/256 (no buffer resizing, no case skipped). Verified with `cargo check --release -p bespoke-cherry-inkling2` only (clean) plus an offset/alloc arithmetic check for all five n values; no release binary was rebuilt while the supervisor's benchmark is running, no GPU run, no service touched. Card re-run of `pf_mix_fused` remains the owner's gate.

## L-058 · Tier 2 winner promotion, loser removal, and Wave E qkvr geometry (static)

- **Date:** 2026-12-02
- **Adopted defaults (owner ABBA + 7-flag isolation):** `CHERRY_PF_MIX_FUSED`, `CHERRY_PF_CTRL_GF_FUSED`, `CHERRY_PF_ROUTER_MROW` now default 1 via `cfg01_default(..., true)`; strict 0/1 parsing and `=0` opt-out preserved, with the existing `pf && spec != 2 && !prof` gates (wave64 / n gates unchanged). Evidence: bitwise-identical sha256, KL 0.000000, 1.97/1.98 s vs BASE 1.99/2.00 s (-20 ms / 4096 tok).
- **Removed:** `CHERRY_PF_CTRL_GEMM` (KL 1.096801, +10 ms) branch and toggle; `CHERRY_XQ3_FUSE` + `x_quant3.comp` + its selftest filter (bit-exact, +30 ms); `CHERRY_CONV_PRECOMBINE_N` / `ARM_PF_CONV_FUSED` + `conv_pf_fused.comp` + its dispatch (bit-exact, +200 ms); `CHERRY_ATTN_PF_RT` and the RT=42 two-pass rewrite (bit-exact, +30 ms, attn_pf 262.6 -> 297.7 ms). `attn_pf.comp` is back at HEAD (`#define RT 21u`), host pipe specs are six words again, and spec id 6 is free for Wave B. The shipped `CHERRY_CONV_PRECOMBINE` (n<=1024) and `CHERRY_PF_CTRL_KSCAP` are untouched. Four dead-end rows and the GPU result were appended to `kernel-kb/`.
- **Wave E (new, default 0):** `qkvr.comp` remaps KV=0 heads 24..47 onto R heads 40..63 only when `gl_NumWorkGroups.y == 48`; `barrier()` stays workgroup-uniform and the emu body is guarded by `if (live)` *after* the barrier. Engine adds `CHERRY_PF_QKVR_OPT` (strict 0/1, unset=0), replay bit 25, `qkvr_rows` OR-term for `spec != 2`, `qkvr_trim_arm` (plain prefill + conv_kv_fused owns K/V), and `gy = 48` at dispatch; spec 2 and opt=0 stay byte-identical. ABI frozen: 88 B push, two spec words.
- **Selftest:** `qkvr_rows` now runs n 2/4/5 x KV 1/0 x rot 0/1/2/4/6 x emu 0/1 (30 cases) over reference/A/B/A+B/grid-guard geometries with raw-u32 compares, per-head Q/R clip sentinels, distinct-head inputs, K/V-untouched checks under KV=0, and the n=5 emu=1 4-row tail. Manual negative control (remap removed => B fails) is documented in the KB record, not committed.
- **Verification performed (no GPU binary run):** `glslc -O --target-env=vulkan1.3 -Iengine/shaders` + `spirv-val --target-env vulkan1.3 --scalar-block-layout` on **98/98** `.comp` files; `cargo build --release --bin cherry-inkling2-vulkan` clean; `cargo test --release -p bespoke-cherry-inkling2` **34/34 PASS**. Shaderstats, selftest on device, spec-check and paired ABBA remain the owner's gate; no default was flipped for Wave E and `inkling2-bespoke.service` was not touched.

## L-059 · Wave D dense Q8_0 prefill GEMM: register-resident X via XQ2 (static only, opt-in)

- **Date:** 2026-12-02
- **New arm:** `CHERRY_DENSE_Q8_REGX` (strict 0/1, default 0) / replay bit 24 (`ARM_DENSE_Q8_REGX`).
  Set only for `k.pf() && k.spec != 2`; decode and speculative verify keep the old dispatch set.
  `gemm_inner` additionally requires fmt 2, no SoA, mmq + v5 + XQ, `ks >= 1`, `K % 64 == 0`,
  wave32 (`mmq_w32() && Gpu::supports_w32()`), and neither TK32 nor RN4 opt-outs. The shader gate
  `REGX_ON` repeats those recipe checks; a wave64 fallback can never set REGX=1.
- **Shader:** `gemm_mmq_v5.comp` gains `REGX` at constant_id 12 (SOA stays 11). The dense v5 spec
  is now 13 words (trailing `0, regx`) at every v5 call site; MoE pins the 13th word to 0.
  `Xi`/`Xs` sizes are `REGX_ON ? 1 : ...` and `stage_x_q` returns early, so the LDS drop is
  structural, not inferred from dead writers; `g_xa`/`g_xok` prefetch arrays degenerate to one slot.
  `dots_jg` preloads all eight `uvec4` q words plus the four dx values of one 128-B XQ2 record into
  registers at the top of each (jg, q); the dot loop and reduction order are unchanged.
- **Producer:** new `xq2_transpose.comp`, 28-B push (`xq, xq2, K, n, blocks`), writes 144-B records
  (128 B `XD[kk][j]` + 16 B `DX[j]`) with coalesced 16-B stores. One workgroup covers 32 token
  groups x 8 q words (256 threads), so a record's 128-B plane is one fully active wave; this is a
  deliberate coalescing correction to the plan's one-group-per-workgroup sketch (which would launch
  ~295k workgroups per 2048-token pass). Producer dispatches are emitted per distinct canonical
  region in `x_quant_pf` (outside the L1071 group) and in `gemm_inner` for in-group inputs including
  prefill `o`; the latter adds an explicit producer->GEMM barrier inside the group.
- **Arena:** `Bufs::xq2` is allocated once before `ours0` and sized by NMAX/4 four-token groups per
  plane: `3*(NMAX/4)*(D/32)*144 + (NMAX/4)*(3072/32)*144 + 64 = 23,003,200 B` (plan §4.1).
  rt3 M1 corrected the initial implementation's 4x overallocation (it had counted 2048 tokens,
  not 512 groups, per plane). A one-time `vkCmdFillBuffer` on the first transpose makes tail
  records deterministic.
- **Push / guard:** 120 B (8 u64 + 9 u32 + soa_a/b/c + xq2 at byte 112); `ensure_xq2` is the single
  host guard, used in both the engine and the negative selftest. A `gpu::push_layout` unit test pins
  the offset. Selftest filter `gemm_mmq` now runs a REGX twin (bit-exact vs the REGX=0 v5 control)
  on a dense K=2304 tensor and on the K=3072 `o` shape, plus an XOR poison test that isolates one
  4-token group, an independent CPU layout oracle over n=80/128/32 buckets, canonical-unchanged bytes
  and the xq2=0 guard. `regx_seen` makes a skipped matrix fail loudly.
- **Pass 3 diff red-team fixes (rt3, NO-GO -> static-ready):** B1 `xq2_transpose.comp` now steps
  canonical xq by `p.blocks*40` per token (was 40: wrong rows); B2 `LOAD_XV` now sources the
  initial X load through `XIP`/`xrec` under REGX (was the degenerate `Xi[1][1][1]`); M1 arena
  corrected to the plan's 23,003,200 B; M2 `regx_region` guards n in 1..=NMAX; M3 documents and
  debug-asserts that hoisted transposes precede `group_begin_t("L1071")`; M4 adds the 128-token
  layout bucket and a unit test proving prefill `o` (K=3072) reaches gemm_inner via mmv_l.
- **Verification performed (no GPU binary):** `glslc -O --target-env=vulkan1.3 -Iengine/shaders` +
  `spirv-val --target-env vulkan1.3 --scalar-block-layout` on **99/99** `.comp` files (98 + the new
  producer); one GPU-less specialization dump has **2,304 `OpSDot`** both before and after forcing
  `REGX=1`, so no dot is lost or scalarized. `cargo build --release --bin cherry-inkling2-vulkan`
  finished with 0 warnings; `cargo test --release -p bespoke-cherry-inkling2` **36/36 PASS**
  (including the new prefill-o routing proof).
  `selftest --filter gemm_mmq`, shaderstats, spec-check and paired ABBA remain the owner's gate;
  no latency, KL or speedup is claimed here.
- **Owner gate (unchanged):** REGX LDS <= 9,248 B / VGPR <= 160 / 0 spills / 0 scratch / >=6
  subgroups, control unchanged at 128 VGPR / 27,648 B LDS, ABBA median >=10 ms over the five GEMM
  walls with no k/v regression at both chunk sizes. Keep the default 0 until all pass.
  Kernel-kb record: `records/2026-12-02_dense-q8-regx_attempt01.md`.

## L-060 · `CHERRY_ATTN_PF_F16=2`: packed-f16 QK (`v_pk_fmac_f16`) in `attn_pf` (opt-in, static + ISA gates; owner GPU gate pending)

- **Date:** 2026-12-02
- **New arm:** strict `CHERRY_ATTN_PF_F16=0|1|2`, parsed once with `LazyLock` (trimmed); default in
  `shell-cherry-inkling2.toml` stays `"1"`, unset stays FP32. `attn_pf_f16_eff(spec == 2)` clamps 2 -> 1.
  Replay bit 23 (`ARM_ATTN_PF_PKFMA`) is keyed on `pf_visit(k) && spec != 2 && arm == 2` (outside
  TIER2_ARMS, like `ARM_PF_NO_KVQ`), so `pf_fam("attn")` visits cannot replay a wrong CB.
- **Shader:** `attn_pf.comp` FP16=2 pre-scales q by 2^-6, accumulates 8 `fma(q16, K16, d4)` per key in
  an `f16vec4`, then promotes to f32 and multiplies by 64. PV staging, bias, shuffles and `sc[key]`
  are untouched; this is a different operator from the rejected `v_dot2_f32_f16` search (deadends line 58).
- **Selftest (`--filter kv`):** `pf_case` now splits into `pf_run` (wave32 when available) + `pf_ref`
  with a bias-bearing CPU mirror; `rr`/`sink`/`relb` are non-zero and the mirror subtracts the sink
  for **all** `kpos <= pos` (the shader/reltab also subtract it when `dist >= extent`, where the dot
  term is zero). `pkfma` compares arm2 vs arm1 and vs CPU on fmt 1/1 and KVarN fmt 16; `pkfma-overflow`
  uses SRC32 + `kfix = 4096` with magnitude-scaled tolerance for the amplified f16 Q rounding.
- **Verification performed:** `glslc -O --target-env=vulkan1.3 -Iengine/shaders` + `spirv-val
  --target-env vulkan1.3 --scalar-block-layout` on **99/99** `.comp`; `cargo build --release --bin
  cherry-inkling2-vulkan` clean; `cargo test --release -p bespoke-cherry-inkling2` **38/38 PASS**.
  Cold-cache shaderstats (spec 16,16,7,7,2,0, wave32): 128 VGPR, 0 spills/scratch, 16,384 B LDS,
  3,760 instructions; ISA: 448 `v_pk_fmac_f16`, 64 `v_pk_mul_f16`, 0 `v_dot2_f32_f16`. FP16=1 ISA
  differs from HEAD only in `source_blake3`. `CHERRY_ATTN_PF_F16=0 selftest --filter kv`: every
  `attn_pf` group 0 mismatches (including fmt 14/14 KVarN); the single `qsa_union` FAIL reproduces
  on clean HEAD d8bc83d. Env=1 and env=2 have identical 20 F16=1 `attn_pf` CPU-mirror FAILs
  (known f16 staging band) plus that pre-existing `qsa_union` FAIL; both `pkfma` lines and
  `pkfma-overflow` report 0 mismatches under env=2. No default flipped; service untouched.
- **Owner gate (unchanged):** greedy spec-check for arms 1/2, short/deep KL, vision corpus and paired
  ABBA. Add the kernel-kb record only after those gates pass; no speed or quality win claimed here.

## L-061 · `CHERRY_ATTN_PF_F16=5`: packed-f16 PV accumulator in `attn_pf` (opt-in, owner GPU gate pending)

- **Date:** 2026-12-02
- **New arm:** strict `CHERRY_ATTN_PF_F16=0|1|2|5`, parsed once with `LazyLock` (trimmed); unset stays
  FP32 (0) and the deploy default is unchanged. `attn_pf_f16_eff_word(5, 2) == 1`, so spec=2 verify
  keeps the shipped arm-1 staging. Replay bit 28 (`ARM_ATTN_PF_PV16`) is keyed on
  `pf_visit(k) && spec != 2 && arm == 5`; bit 23 remains PK-FMA's. `gpu.rs`'s shaderFloat16 gate now
  rejects an explicit `=5` on hardware without the feature.
- **Shader:** `attn_pf.comp` FP16=5 keeps the shipped `v_pk_fmac_f16` QK path (q scale / restore both
  1.0) and accumulates each 16-key block's PV in a local `f16vec4 pa[8]`, promoted to the f32
  `acc[8]` after the exact online-softmax rescale. No new LDS (`Ks16`/`Vs16` only), no push or grid
  change, `pspec` stays 6 words; arms 0/1/2 keep their prior code paths.
- **Selftest (`--filter kv`):** `pf_pv16_case` runs unconditionally when f16 is available (no env gate)
  and compares arm 5 against arms 1 and 2 on wave32, fmt 1/1 and KVarN fmt 16; dm <= 2e-2,
  dl <= 8e-2, rel_l2 <= 2e-2, 0 non-finite, plus a max_bias >= 0.05 fixture guard.
- **Verification performed:** `glslc -O --target-env=vulkan1.3 -Iengine/shaders` +
  `spirv-val --target-env vulkan1.3 --scalar-block-layout` on **99/99** `.comp`;
  `cargo build --release --bin cherry-inkling2-vulkan` clean; `cargo test --release -p
  bespoke-cherry-inkling2` **38/38 PASS** (strict `5` parse, `5 -> 1` spec clamp).
  `MESA_SHADER_CACHE_DISABLE=1 CHERRY_ATTN_PF_F16=5 selftest --filter kv` on cherry: both `pv16`
  lines report `mismatches 0 ok`; the filter still exits 1 on the same pre-existing QSA / attn3
  verify-shape / f16 CPU-mirror failures documented in L-060, none of which dispatch arm 5.
- **Note:** `--filter attn_pf` is not a registered selftest filter; the KV battery is `--filter kv`.
- **Owner gate (unchanged):** cold-cache shaderstats (expect 128 VGPR, 0 spills, LDS 11,264 /
  14,368 B for spec 7,7,7,7,5,0 and 16,16,7,7,5,0), greedy spec-check (`--widths 0,1,2,3,4,7`,
  spec=2 bit-identical), short/deep KL <= 1.15x, paired ABBA (>= 2 ms at 4k, no other tag > 1 ms).
  No speed or quality win is claimed; no default flipped; service untouched.
  Kernel-kb record: `records/2026-12-02_attn-pf-pv16-f16_attempt01.md`.

## L-062 · MoE down: ue4m3 LUT + IQ4_NL pre-mask + strict TK=64 (`CHERRY_PF_MOE_DOWN_OPT`, bit 26)

- **Date:** 2026-12-02
- **Shaders:** `gemm_mmq_v5.comp` deletes `FP4_HI` and adds the 256-entry GPU-evaluated `UE4M3` LUT (net LDS 0, one `Exp2` left in the uniform init only), pre-masks the 16-entry `IQ4NL` i8 codebook, and requires a whole next `2*TK` span in all three K-tail stage guards. `gemm_mmq_gu_q8.comp` hoists the IQ2_XXS `aux1` load out of the sign/scale loops (one read instead of three). No barrier, push or grid change.
- **Engine:** `CHERRY_PF_MOE_DOWN_OPT=0|1` (strict, default 0, `LazyLock`) + replay bit 26 (`ARM_PF_MOE_DOWN_OPT`); bit set only for `pf && spec != 2`. `gemm_moe` takes `spec` and selects TK=64 only for fmt 10/11 down, on the v5 RM=8 tile, when K/span are 64-aligned; all other calls keep TK=32. Static LDS assertions: fmt 11 31,772 B -> 32 KiB, fmt 10 27,744 B -> 28 KiB; VGPR <= 128 / Scratch=0 remains a GPU shaderstats gate.
- **Selftest filters:** `--filter gemm_mmq` (fmt-11 MoE v5 TK32/TK64 bit-exact twin + relL2 vs gemm2 + `ensure!` that the TK64 case ran), `--filter iq2_iq4nl_dot4` (fmt 11 added; TK64 canonical/wave32 arms for fmt 10/11, 0 bit diffs), `--filter gu_fuse_q8` (both down formats now use the shipped v5 RM=8 tile; TK64 outputs from both Q8_1 streams must match TK32 bit-for-bit).
- **Verification performed:** `glslc -O --target-env=vulkan1.3 -Iengine/shaders` + `spirv-val --target-env vulkan1.3 --scalar-block-layout` on **99/99** `.comp`; 14/14 specialized variants (v5 fmt 10/11 x TK 32/64, GU fmt 6/7/8/9/11 x RAW 0/1) via `spirv-opt --set-spec-const-default-value`; `cargo build --release --bin cherry-inkling2-vulkan` clean; `cargo test --release -p bespoke-cherry-inkling2` **38/38 PASS**. GPU filters, shaderstats, spec-check and paired ABBA were not run here; no default flipped, no speed or quality win claimed, service untouched.
- **Owner gate:** cold-cache `RADV_DEBUG=shaderstats` on fmt-11/fmt-10 TK64 (VGPR <= 128, 0 spills, Scratch=0, 2 WG/CU), the three filters above with 0 FAIL, spec-check widths 0/1/3/7 + 4k KL/top-1/NLL, paired ABBA (`AUX_PROF=1 AUX_NO_REPLAY=1`, fresh process per arm) before any default flip. Kernel-kb record: `records/2026-12-02_pf-moe-down-lut-tk64_attempt01.md`.

### L-062 post-mortem (TDR fix)

- **Root cause:** the unconditional `k0 + 2u*TK <= end` K-tail guard was the only control-flow change in this batch. The v5 stage/dot loop is a two-buffer ping-pong: iteration `i` stages tile `i+1` into buffer `nb` for iteration `i+1` to consume. The tightened guard suppresses that prefetch whenever `end - k0 < 2*TK` (the last one or two tiles, or every iteration of a short `kspan < 2*TK` / split-K slice), so `dots()` reads an LDS buffer never staged by this dispatch. The resulting garbage/non-finite accumulators propagate into the dependent grid-sync spin and trip the GPU watchdog (`radv/amdgpu: context lost / hard recovery`). No divergent barrier in the UE4M3/IQ4NL init and no register spill: specialized fmt-11 TK32 SPIR-V drops 6 `Exp2` -> 1, 33,221 -> 32,876 lines, 11 barriers unchanged.
- **Fix:** restore `k0 + TK < end` at all three sites in `gemm_mmq_v5.comp` (shipped contract: stage the next tile iff its start is inside the K span). LUT / pre-mask / aux1-hoist remain (0 bit-diffs). Re-validated 99/99 shaders, release build, 38/38 host tests and the three GPU filters (`gemm_mmq`, `iq2_iq4nl_dot4`, `gu_fuse_q8`) with 0 FAIL / 0 bit-diffs. No full-model A/B and no service touch.

## L-063 · `CHERRY_ATTN_PF_F16=6`: int8 QK on packed-f16 PV (opt-in, owner GPU gate pending)

- **Date:** 2026-12-02
- **Shader:** `attn_pf.comp` adds `GL_EXT_integer_dot_product` (replay spec word 6 = `FP16 == 6`). q is value-quantized once per segment from its 32-dim amax/127; K is staged into `Ki8[KB][36]` with one `KSi8[KB][4]` scale per 32 dims (XOR-1/XOR-2 subgroup max, uniform because `kv = t/256`); scores are `dotPacked4x8EXT` on 8 words per slice, folded by the shipped XOR-1/XOR-2 lane reduction. Every division is guarded by `mx > 0`, K stores by `kpos < khi`; zero scales produce zero codes, never NaN. V staging and the f16 PV accumulator stay on arm 5's path. No KVarN code-domain fold, push, grid or barrier change.
- **Engine:** strict `CHERRY_ATTN_PF_F16=0|1|2|5|6` (`LazyLock`, trimmed; unset stays 0). `attn_pf_f16_eff_word(6, 2) == 1`, so spec=2 verify keeps arm 1; PV16 replay bit 28 is now ORed for arm 5 **or** 6 and the new bit 29 (`ARM_ATTN_PF_I8QK`) only for `pf_visit(k) && spec != 2 && arm == 6`. `gpu.rs` rejects an explicit `=6` when `shaderFloat16` is absent; `shaderIntegerDotProduct` was already queried/enabled for MMQ.
- **Selftest (`--filter kv`):** `pf_ref` gains a quantization-aware mode (per-32 amax/127, i32 dot before scales; GLSL `round()` == Rust `f32::round()` ties-away). `pf_i8qk_case` runs unconditionally with f16 support: arm 6 vs arm 5 (dm <= 2e-2, dl <= 8e-2, rel_l2 <= 2e-2) and vs the CPU mirror (acc rel_l2 <= 2e-4, |dm| <= 1e-2|m|) on fmt 1/1 and KVarN fmt 16 (500-key window covers kb=112/240), plus SRC32 `kfix = 0.0` / `4096.0` finiteness edges. The filter name is `kv`; there is no standalone `attn_pf` filter.
- **Verification performed:** `glslc -O --target-env=vulkan1.3 -Iengine/shaders` + `spirv-val --target-env vulkan1.3 --scalar-block-layout` on **99/99** `.comp` (plus FP16 spec values 0/1/2/5/6); `cargo build --release --bin cherry-inkling2-vulkan` clean; `cargo test --release -p bespoke-cherry-inkling2` **38/38 PASS**. GPU selftest, shaderstats, spec-check, KL and ABBA were not run here; no default flipped, no speed or quality win claimed, service untouched.
- **Owner gate:** cold-cache shaderstats (expect 112 / 128 VGPR, 0 spills, LDS 11,264 / 14,336 B at spec 7,7,7,7,6,0 and 16,16,7,7,6,0, >=2 WG/CU), `selftest --filter kv` 0 FAIL on the three `i8qk` lines, greedy spec-check widths 0/1/2/3/4/7 (spec=2 bit-identical), short/deep KL <= 1.15x baseline, and paired ABBA (>=2 ms attn_pf, no other tag >1 ms) before any default flip. Kernel-kb record: `records/2026-12-02_attn-pf-i8qk-pv16_attempt01.md`.

## L-064 · fmt 9 gate_up block-major BSOA pf2 (`CHERRY_GU_BSOA`, replay bit 27) — static landing, owner GPU gate pending

- **Date:** 2026-12-02
- **Change:** `model.rs` adds layout kinds `SOA_ROW=1` / `SOA_BLOCK=2`, `soa_flag()` returns the kind, `soa_plan` stamps 1, and new `soa_layout_block` / `soa_plan_b` / `repack_expert_bsoa` / `soa_repack_b` permute fmt 9 gate_up experts into `[row][sb]` d, `[sb][ib][half][row]` qs, `[sb][ib][row]` aux (2,032,128 B/expert, zero VRAM delta). `gate_up_bsoa_on()` is strict 0/1 default 0 and refuses `AUX_EMU=1`; `Model::layout_of` gives fmt 9 + BSOA override for that format only, with a fail-closed error for a non-repackable shape. Boot asserts in `Card::new` run BEFORE `upload_card` (wave64, MMQ+XQ, GU fuse, SITU Q8, no dedup-GU/TN128/A256, GU defaults, `ff % 64 == 0`, fmt 9 existence + down fmt 10/11).
- **Shaders:** `gemm_mmq_gu_q8.comp` gains `bsoa_load` / `bsoa_decode_w` / `xpre_load` / `xpre_commit` and one-barrier `SOA == 2u` pf2 loop (RAW=0, strict `< end` guards); `mmv6.comp` gains `group_dot_bsoa` with `ridx` and an `SOA == 2u` branch, RPW/LPR unchanged, no LDS staging. `gemm_mmq.comp` and every down path stay at HEAD.
- **Engine:** replay bit 27 (`ARM_GU_BSOA`) is set for ALL K so a CB recorded under either layout cannot cross-replay. `gemm_moe` refuses BSOA before the plane-aware ensure; fused dispatch uses RAW=0 + `soa_flag()=2`; dedup gate_up has boot + runtime guards. `mmv6_spec_soa` takes a `u32` kind; all three existing callers migrated; `mmv6_choice_s` applies WAVES>=2 for BSOA+SITU and `mmv_moe_situ` re-applies it after `mmv6_min_wgs`. Tune key gains `-bsoa`, `CANDIDATES_VERSION=28`.
- **Selftest (`--filter bsoa`, also in the full sweep):** local repack of raw GGUF bytes independent of the env toggle; decode canonical / row-major / BSOA over SITU 0/1 x TLDS 0/1 x WAVES 1/2/4/8 bit-for-bit; canonical->BSOA and BSOA->canonical wrong-reader controls plus a swapped-qs-half mutation control, each requiring >=1 differing bit AND finite nonzero output; prefill `gemm_mmq -> situ_q8` anchor vs fused RAW=1 canonical and RAW=0 BSOA byte streams over item counts 96/64/32 and 128/100.
- **Verification performed:** `glslc -O --target-env=vulkan1.3 -Iengine/shaders` + `spirv-val --target-env vulkan1.3 --scalar-block-layout` on **99/99** `.comp` plus the BSOA-specialized `gemm_mmq_gu_q8` and `mmv6` SPIR-V; `cargo build --release --bin cherry-inkling2-vulkan` clean (0 warnings); `cargo test --release -p bespoke-cherry-inkling2` **44/44 PASS** (6 new BSOA host tests). GPU selftest, shaderstats, prefill KL/ABBA, decode zero-regression and spec-check were NOT run here.
- **Owner gate (unchanged):** cold-cache shaderstats on gu_q8 BSOA (VGPR <=128, 0 spills, Scratch 0, LDS 16,384 B) and `mmv6` SOA=2; `selftest --filter bsoa` 0 FAIL with both negative controls differing; 4k prefill byte-identical to RAW=1 and KL in golden band; decode `bench-depth`/`bench-ram` bit-identical with <=0.02 ms whole-step regression; spec-check 0/128 at widths 0,1,3,7. Keep the default at 0 until those pass. Kernel-kb record: `records/2026-12-02_gu-bsoa-pf2_attempt01.md`.

## L-065 · `CHERRY_GU_BSOA` decode/verify regression: tune-cache invalidation, not the BSOA reader

- **Date:** 2026-12-02
- **Trigger:** prefill ABBA / short.ref.f32 KL green (1.78 s, 2,301 tok/s, `gemm_gu_situ_q8` 655.7 -> 599.8 ms, bit-identical logits, short KL 0.003506), but `bench-ram 32768` 14.20 -> 14.97 ms/step, spec-check W=1 12.5 -> 21.7 and W=7 10.2 -> 14.0 ms/step, plus a W=0 vs W=1/3/7 split at gen 62 (top-2 66373 / 4945, dlogit 0.343). All W>=1 widths agreed with each other.
- **Root cause A (correctness) — `CANDIDATES_VERSION = 28`.** The bump was added with the new `-bsoa` key tag, but a global invalidation re-tunes EVERY shape, not just BSOA. In the tuned cache `v27-f1-k2304-m32-dense-nb1 = 0` became `v28-... = 104`; `v27-f0-k2304-m128-dense-nb1 = 0` became `v28-... = 3002`; `v27-f10-k2304-m1024-dense-nb1 = 104` became `v28-... = 0`. `K::mmv_eff` rewrites any 100..4000 choice to 0 at `nb > 1`, so verify (nb=2/4/8) kept mmv while the sole n=1 step used a different accumulation kernel: exactly a W=0-only logit split. Other v28 changes (`f10/f11` MoE down 108 -> 2408 and 3408 -> 2016, dense `m4096` 8/4008 -> 4004) explain the W=1/W=7 wall regressions as cold-cache re-tune noise on unrelated shapes.
- **Root cause B (speed) — block-major BSOA is the wrong layout for per-token decode.** Row-major SoA gets qs+aux (98 B per (row,sb)) in two 64-B lines; BSOA's `[sb][ib][half][row]` puts q01 and q23 ~9 KiB apart and splits aux into a third line, and its `[row][sb]` `d` plane costs 2+ lines per sb instead of sharing the row's line. Gate_up streams ~390 MiB/token (24 layers x 8 experts x 2.03 MiB), so those extra 64-B fetches account for +0.77 ms/step; the n=1-only bad choices account for the larger W=1/W=7 deltas.
- **Fix retained:** `CANDIDATES_VERSION` back to 27; `-bsoa` alone segregates BSOA choices, so every non-BSOA shape reuses its known-good v27 choice and n=1 == verify again. The v28 cache entries are ignored (new key prefix); BSOA-tagged keys tune fresh on first use.
- **Correction to an earlier fix attempt (same day):** a dual-layout `.bsoa` twin was tried and REVERTED. The VRAM estimate was wrong by 13x: 2,032,128 B x 128 experts = 260 MiB *per layer*, x 13 fmt-9 layers = 3,225 MiB. Measured in production: weights 10,863 -> 14,088 MiB and VRAM 16,365/16,368 MiB, spilling to GTT (31.37 ms/step) and panicking. The shipped layout is back to ONE in-place BSOA tensor (zero extra VRAM); decode uses `mmv6` `SOA=2` / `group_dot_bsoa` again. No decode speed claim is made until the true in-place A/B and spec-check are re-run.
- **Owner gate still required:** TRUE in-place BSOA `bench-ram 32768` <=14.25 ms/step, W=7 ~10.2 ms/step and spec-check 0/128 with `CANDIDATES_VERSION=27` (only `-bsoa` keys freshly tuned). `mmv6_min_wgs` and its post-`min_wgs` WAVES>=2 clamp are unchanged.
- **Verification performed:** `cargo build --release --bin cherry-inkling2-vulkan` clean; `cargo test --release -p bespoke-cherry-inkling2` 44/44 PASS. No GPU run this session (no full-model benchmark, service untouched), so the restored ms/step and 0/128 spec-check numbers still need the owner gate re-run. Kernel-kb record: `records/2026-12-02_gu-bsoa-pf2_attempt01.md`.

## L-066 · IQ2 (fmt 6/7/8) gate_up block-major BSOA reuses the fmt-9 layout switch — static landing, GPU gates pending

- **Date:** 2026-12-02
- **Change:** `model.rs::soa_layout_block` now accepts fmt 6/7/8/9 with per-format plane sizes (fmt 6 `d + 32 + 32`, fmt 7 `d + 64 + 8`, fmt 8 `d + 64 + 16`, fmt 9 `d + 64 + 32` bytes per `(row, sb)`), all `total == canonical` at the shipped shape. `repack_expert_bsoa` dispatches the unchanged fmt-9 permutation and a new IQ2 permutation with block-major `d` (`[sb][row]`), two u16/u32 q fields per half and u32/u8/u16 extra; `layout_of` sends fmt 6/7/8/9 to `soa_plan_b` under `CHERRY_GU_BSOA=1` and still fails closed. Boot asserts and both SITU WAVES>=2 clamps (`tune.rs`, `mmv_moe_situ`) now cover fmt 6/7/8/9. `CANDIDATES_VERSION` stays 27, default stays 0, replay bit 27 and `-bsoa` key unchanged.
- **Shaders:** `gemm_mmq_gu_q8.comp` `bsoa_load` / `bsoa_decode_w` gain separate fmt 6 / 7 / 8 branches (block-major `d`; fmt 6 one aux scale from `aux>>28`, format-specific sign indices, `Ws[b][h]` only for HALF_SCALE formats), fmt 9 unchanged. `mmv6.comp::group_dot_bsoa` gains fmt 6 / 7 / 8 FP trees copied from the canonical / row-major SoA branches, keeping `ridx` for SITU paired rows; production decode remains the one in-place BSOA tensor (`SOA=2`).
- **Selftest (`--filter bsoa`):** one fixture per present fmt 6/7/8/9 tensor (pref `blk.0` / `blk.4` / `blk.1` / `blk.9`), canonical vs row-major vs block-major to-bit parity over SITU 0/1 x TLDS 0/1 x WAVES 1/2/4/8, both wrong-reader controls, and a swapped-q-halves mutation that now scans for non-zero differing rows instead of mutating only fmt-9 row 0 (which SiTU could zero). Prefill anchors `gemm_mmq -> situ_q8` vs fused RAW=1 and BSOA pf2 byte streams.
- **Verification performed:** `glslc -O --target-env=vulkan1.3 -Iengine/shaders` + `spirv-val --target-env vulkan1.3 --scalar-block-layout` on **99/99** `.comp`; `cargo build --release --bin cherry-inkling2-vulkan` clean; `cargo test --release -p bespoke-cherry-inkling2` **47/47 PASS** (3 new host tests: IQ2 plan sizes, repack byte permutation, block-major vs row-major `d`). New unit tests catch the d-plane flip and padded-layout regressions. No GPU dispatch, no full-model benchmark, no service touch.
- **Owner gate:** cold-cache shaderstats (fmt 6/7/8 BSOA <=128 VGPR, 0 spills, Scratch 0, LDS 14,336 / 15,360 B, >=2 WG/CU), `--filter bsoa` and `--filter soa` 0 diffs for all four formats, `spec-check --widths 0,1,3,7` 0 mismatches, 4096-token ABBA and decode regression. Probe-only expectation from the design spec: IQ2 gate_up -97 ms / 4096-token pass; not measured here. Kernel-kb record: `records/2026-12-02_gu-bsoa-iq2_attempt01.md`.

## L-067 · tile64 BSOA + RPW=32/LPR=2 decode reader for fmt 6/7/8/9 — static landing, GPU gates pending

- **Date:** 2026-12-02
- **Change:** `model.rs::soa_plan_b` now requires `rows % 64 == 0`; the in-place permutation is tile64 for all four formats: `d [tile][sb][64]`, `qs [tile][bi][half][64]` (u16 for fmt 6, u32 otherwise), `extra [tile][bi][64]` (u32/u8/u16/u32 for fmt 6/7/8/9). Plane sizes and offsets (`soa_layout_block`) are unchanged: still exactly one tensor / zero extra VRAM (1,368,576 / 1,534,464 / 1,700,352 / 2,032,128 B per expert). The prior `[sb][ib][half][row]` layout is gone; no migration path for a stale uploaded tensor (toggle stays 0 until GPU gates).
- **Shaders:** `gemm_mmq_gu_q8.comp::bsoa_load` and `mmv6.comp::group_dot_bsoa` use the tile index `wrow/64`, `rt = wrow%64`, `bi = sb*8+ib`, with q stride 2*64 per `bi`. `mmv6` adds the RPW=32/LPR=2 BSOA branch: each lane owns residues `ib`, `ib+2`, `ib+4`, `ib+6` of every 8-group superblock and builds `acc = (s0+s4)+(s2+s6)` before the existing xor-1, reproducing the canonical LPR=8 xor4/xor2/xor1 tree bit-for-bit. FP trees for fmt 6/7/8/9 are otherwise unchanged; `SITU` still passes `ridx = row + upper*p.M`.
- **Engine/tune:** `gpu::MMV6_BSOA_RPW = 32` and `mmv6_spec_bsoa` force RPIO=32, WAVES given, SGN=1, TLDS=1, XLDS=2, UNR=0. `tune.rs::BSOA_CHOICE=2004` and `is_bsoa()` short-circuit both the choice cache and `tune_one`; `mmv6_choice_s` ignores every cached flag, so the measured-pathological 3416 (W16/UNR1/SGN0) can never be replayed. `mmv6_min_wgs` and both `mmv_moe` / `mmv_moe_situ` call sites skip the L-025 WAVES floor and the old WAVES>=2 clamp for BSOA (the n=1 grid is 18 tiles x 8 pairs = 144 WGs; clamping to W2 would reintroduce underfill). `CANDIDATES_VERSION` stays 27 and `CHERRY_GU_BSOA` stays 0; replay bit 27 and the `-bsoa` key are unchanged.
- **Selftest:** tile64 mutation offsets (old q-half swap now targets `[tile][bi][h][row]`), wrong-reader negative controls now require only >=1 finite nonzero differing value (the parity nonzero threshold inverted the verdict on deliberately misread buffers), and a new production parity sweep compares canonical LPR8 vs BSOA RPW32/LPR2 at n=1/2/4/8 x SITU 0/1 with SGN=1. The legacy three-layout sweep still covers SITU 0/1 x TLDS 0/1 x WAVES 1/2/4/8, and prefill still anchors the byte stream against `gemm_mmq -> situ_q8`.
- **A/B evidence (owner-provided probe, not re-measured here):** untiled BSOA LPR8 was +20.2 us/visit at n=1 and +259 us/visit at n=8 vs canonical; tile64 LPR2/W4/SGN1 is -7.9 us/visit at n=1 and parity/-1.6 us at n=8. Prefill tile64 is 4.176-4.184 ms vs 4.189-4.193 untiled (5.005-5.032 shipped RAW=1) at 2048 tokens, same YHASH. Predicted `bench-ram 32768`: 13.97 ms/step from the 14.20 ms canonical baseline. Hardware gate still required.
- **Verification performed:** `glslc -O --target-env=vulkan1.3 -Iengine/shaders` + `spirv-val --target-env vulkan1.3 --scalar-block-layout` on all shaders; `cargo build --release --bin cherry-inkling2-vulkan`; `cargo test --release -p bespoke-cherry-inkling2` **48/48 PASS** (new tests pin tile64 byte placement for all four formats and the forced BSOA spec/grid). No GPU dispatch, full-model benchmark or service touch. Kernel-kb record: `records/2026-12-02_gu-bsoa-tile64-lpr2_attempt01.md`.
- **Owner gate:** cold-cache shaderstats (mmv6 SOA=2: ~56 VGPR / 0 spills; gemm_mmq_gu_q8 <=128 VGPR / 0 spills), `selftest --filter bsoa` 0 FAIL with all controls detecting diffs, prefill byte/KL, `bench-ram 32768` decode regression <=0 and spec-check 0/128 at widths 0,1,3,7 — with `CHERRY_GU_BSOA` still opt-in until those pass.

## L-068 · BSOA address hoist in `gemm_mmq_gu_q8.comp` — bit-identical static landing, speed gate pending

- **Date:** 2026-12-02
- **Change:** the `SOA == 2u` arm of `main()` now computes `g_r`, `g_h`, `g_dbase`, `g_qbase`, `g_abase` once per thread from `row_addr(g_r)`, `dmp = p.K >> 8`, `tile`/`rt` and the format widths; `bsoa_load()` reduces to `kb = k0 >> 5`, `sb = kb >> 3` and three per-K offsets (`sb*128`, `kb*128*qw`, `kb*64*aw`), and `bsoa_decode_w()` reuses `g_r`/`g_h` instead of recomputing `t`, `r`, `h`. `qw`/`aw` are file-level specialization constants matching the four original load widths. Push, grid, `TK`, `BUF`, barrier count, LDS and all FP trees unchanged; selftest and NVFP4 untouched.
- **Bit-exactness:** `bi = sb*8 + ib == kb` and the three old index expressions decompose exactly into the hoisted bases plus the new per-K offsets. An exhaustive model (fmt 6/7/8/9 widths, K 256..8192, all 36 tile origins, all 256 lanes, every kb, random 64-bit bases, uint32 wrap) found 19,464,192/19,464,192 identical (d,q,aux) byte-address triples.
- **Verification performed:** `glslc -O --target-env=vulkan1.3 -Iengine/shaders` + `spirv-val --target-env vulkan1.3 --scalar-block-layout` on **99/99** `.comp`; `cargo build --release --manifest-path engine/Cargo.toml` clean; `cargo test --manifest-path engine/Cargo.toml` **48/48 PASS**. No GPU dispatch or benchmark, as requested; no speed or quality win claimed. Kernel-kb record: `records/2026-12-02_gu-bsoa-addr-hoist_attempt01.md`.
- **Owner gate:** `selftest --filter bsoa` 0 FAIL / 0 diffs, cold-cache shaderstats (<=128 VGPR, 0 spills), paired ABBA 4096-token prefill (accept only >=~481 ms side wins by >10 ms with no other tag >1 ms); if flat, keep the simpler tree and close as measurement-limited. `CHERRY_GU_BSOA` remains opt-in at 0.

## L-069 · Zero-roundtrip prefill loop controls (`CHERRY_PF_CTRL_FUSE_IO`, replay bit 15) — static landing, owner GPU gate pending

- **Date:** 2026-12-02
- **Change:** strict boot-time 0/1 toggle, default 0. On plain prefill (`k.pf()`, `spec != 2`, no emulation, no `AUX_SKIP=ctrl`, F32 control shape gate) it replaces the two control I/O round-trips: (A) new `gemm2_gf_post.comp` computes gain and forget in one RM=4 / RN=8 / TK=16 dispatch (TM=64, TN=128, 16 KiB LDS) and applies the unchanged L-004 gate `(x - tanh_s(f)*x) + tanh_s(g)*xm` in the epilogue straight to `dst`, then `k.rmsnorm_n` runs exactly as before when a post norm exists; (B) `ctrl.comp` modes 3/4 write only `inv_rms[row][half]` into the first `n*2` floats of `c.cg` (zero extra VRAM) and new `gemm2_ctrl_down.comp` stages those scales once in LDS and scales raw `cur` / `msg` loads on-the-fly. Its 32x32 tile launches 2 x 64 = 128 WGs at n=2048 across 80 CUs.
- **Boundaries:** `CHERRY_PF_CTRL_FUSE_IO=0` keeps the prior dispatches verbatim; decode, `spec=2`, emulation and skipped controls are untouched. Replay bit 15 freezes the CB identity. Unlike the other Tier 2 arms, this arm deliberately ignores `!self.prof` so `AUX_PROF=1` can time `ctrl_inv_rms`, `ctrl_down_zero_io` and `ctrl_gf_post` exactly. The `cgain` / `cforget` / `cg` scratch buffers are still allocated; only their per-call VRAM round-trips disappear. The down GEMM's K reduction is single-pass instead of the old 16-way split-K + `ksum` (product order unchanged, sum order changes), so bit-identity is not claimed; the ABBA/KL gate decides.
- **Verification performed:** `glslc -O --target-env=vulkan1.3 -Iengine/shaders` + `spirv-val --target-env vulkan1.3` on **101/101** `.comp` files (including the three touched/new ones); `cargo build --release -p cherry-inkling2-vulkan` from the workspace root, clean; `cargo test --manifest-path engine/Cargo.toml` **50/50 PASS** (two new tests pin the prefill-only gate and the distinct replay bit). No GPU dispatch or benchmark was run; no speed or KL claim is made. Kernel-kb record: `records/2026-12-02_pf-ctrl-zero-io_attempt01.md`.
- **Owner gate:** cold-cache shaderstats (gf_post 16 KiB LDS, ctrl_down 5 KiB, 0 spills / 0 scratch), GPU selftest against toggle-off, paired ABBA 4096-token prefill with `KL(A||B) <= 1e-5`, `short.ref.f32` KL <= 0.003506, `bench-ram 32768` decode regression and `spec-check --widths 0,1,3,7` (0/128). Keep the toggle at 0 until those pass.

## L-070 · Fused gain/forget gate accepted; `CHERRY_PF_CTRL_FUSE_IO` defaults ON (replay bit 15)

- **Date:** 2026-12-02
- **Change:** owner GPU gate passed for Fusion A: 100% bitwise identical (KL 0.000000), paired 4096-token ABBA 1.66 s -> 1.65 s. `CHERRY_PF_CTRL_FUSE_IO` now defaults to `1` (strict 0/1 via `cfg01_default`, `=0` opts out). Fusion B is deleted: both `if false && pf_io` branches in `engine.rs` are gone, `ctrl.comp` modes 3/4 and `gemm2_ctrl_down.comp` reverted/removed. Replay bit 15 and the `AUX_PROF=1` exception stay; `pf_ctrl_io_gate` still pins the prefill-only boundary.
- **Boundaries:** with the toggle off the shipped `ctrl` pre-norm, dense `ctrl_down` and gain/forget/post paths are unchanged; decode, `spec=2`, emulation and `AUX_SKIP=ctrl` are unaffected at either setting.
- **Verification performed:** `glslc -O --target-env=vulkan1.3 -Iengine/shaders` + `spirv-val --target-env vulkan1.3 --scalar-block-layout` on **100/100** `.comp` files (down from 101 with the deleted shader); `cargo build --release -p cherry-inkling2-vulkan` clean; `cargo test --manifest-path engine/Cargo.toml` **52/52 PASS**. No GPU dispatch in this pass: speed and KL are the owner's reported measurements. Kernel-kb record: `records/2026-12-02_pf-ctrl-gf-post_attempt02.md`; dead-end entry added for Fusion B.

## L-071 · Sliding-window mode-0 conv (`CHERRY_PF_CONV_SLIDE`, replay bit 22) — static landing, GPU gate pending

- **Date:** 2026-12-02
- **Change:** `conv.comp` gains `constant_id = 1` `SLIDE` (default 0). With `SLIDE=32`, `conv_slide()` walks 32 consecutive tokens per invocation, loads `w[c][0..3]` into four registers once and calls `xin()` once per token; `xs[1..3]` are primed from `xin`/`past` at the tile start and re-primed on any `seq`/`r0` change, so multi-sequence batches follow the exact `conv_out` path. The four `j` and four `lag` FMA orders and the residual/state writes are unchanged. `engine.rs` dispatches `g.pipe("conv", &[RUNGRID, SLIDE])` with `grid.y = ceil(n/32)` only for `only == 0 && k.pf() && k.spec != 2 && !self.emu && k.n >= 64 && pf_conv_slide()`, freezing the dispatch set under replay bit 22. `AUX_PROF=1` deliberately does not disable the arm.
- **Bit-exactness:** in-memory NumPy f32 model of `conv_out` vs `conv_slide` matched **149,436/149,436** outputs bit-for-bit over 8 configurations (n 64/100/2048/2049, run lengths 1/3/5/7/8/31/32/33/63/64/128/300 crossing tile boundaries, `flags` 0/1/2/3, MoE combine `k` 1/4/8, dynamic taps on/off, residual on/off). No GPU run here.
- **Boundaries:** `CHERRY_PF_CONV_SLIDE=0`, mode 1/2, decode, `spec=2`, emulation and short batches keep the shipped pipeline, grid and output bytes.
- **Verification performed:** `glslc -O --target-env=vulkan1.3 -Iengine/shaders` + `spirv-val --target-env vulkan1.3 --scalar-block-layout` on **100/100** `.comp`; `cargo build --release -p cherry-inkling2-vulkan` clean; `cargo test --manifest-path engine/Cargo.toml` **52/52 PASS** (two new tests pin the gate and the distinct replay bit). No GPU dispatch or benchmark was run; the 57.25 -> 18-24 ms estimate is from the spec, not measured here. Kernel-kb record: `records/2026-12-02_pf-conv-slide_attempt01.md`.
- **Owner gate:** paired ABBA 4096-token prefill with bitwise/KL 0, `short.ref.f32` KL <= 0.003506, `bench-ram 32768` decode regression, `spec-check --widths 0,1,3,7` (0/128) and AUX_PROF `conv` tag. Keep the toggle at 0 until those pass.

## L-072 · `gemm_mmq_gu_q8.comp` BSOA opt2: LDS IQ2 codebooks + `dd` hoist + dwordx2 xprefetch — static landing, GPU gate pending

- **Date:** 2026-12-02
- **Change:** three bitwise-exact optimizations in the `SOA == 2u` / `RAW = 0` prefill arm only. (1) fmt 6/7/8 copy their immutable `p.tabs` IQ2 grid and ksign words into specialization-sized `IQ2G` / `IQ2KS` LDS before the existing barrier, and `bsoa_decode_w` reads those same 32-bit words from LDS; fmt 9 keeps `WT[384]` + `SM[256]` untouched. (2) `bsoa_load` caches the converted f16 superblock scale in `float g_d`, reloading only on `first || (kb & 7u) == 0u`; the two-tile-ahead prefetch refreshes `g_d` on the load paired with the tile that crosses into the next superblock. (3) `xpre_load` reads `(w0,w1)` in one aligned dwordx2 (`U64v`) and loads the scale only in lanes that commit it (`part == 0u && g_xok[pass]`). Push, grid, dispatch spec, `TK`, `BUF`, barrier count/order, FP trees, epilogue, engine, selftest and replay bit 27 unchanged; `CHERRY_GU_BSOA` stays 0.
- **Bit-exactness:** codebook bits are copied verbatim and all masks/decode arithmetic is unchanged; `g_d` is the identical `unpackHalf2x16` result and is never reused across an `sb` boundary; the dwordx2 returns the same two dwords in the same order and the guarded `dv` is the value the commit already discards in 3/4 lanes and all invalid tokens. Throwaway models matched 30,000 randomized fmt 6/7/8 decode groups, 1,880 prefetch-step `d` values across 10 slice origins x 9 K spans, and 100,000 xpre blocks on committed raw words. No GPU byte/KL comparison was run here.
- **Verification performed:** `glslc -O --target-env=vulkan1.3 -Iengine/shaders` + `spirv-val --target-env vulkan1.3 --scalar-block-layout` on **100/100** `.comp` files, plus 8/8 specialized `gemm_mmq_gu_q8` variants (fmt 6/7/8/9 x SOA=2/RAW=0 and SOA=1/RAW=1) via `spirv-opt --set-spec-const-default-value`; disassembly shows three `OpLoad %v2uint ... Aligned 8` sites. `cargo build --release -p cherry-inkling2-vulkan` from the workspace root clean; `cargo test --manifest-path engine/Cargo.toml` **52/52 PASS** (CPU-only). No GPU benchmark or service touch; no speed or KL win claimed. Kernel-kb record: `records/2026-12-02_gu-bsoa-opt2_attempt01.md`.
- **Owner gate:** `selftest --filter bsoa` 0 FAIL with both wrong-reader controls and the swapped-q-half mutation still detecting diffs; 4096-token prefill byte-identical to HEAD (same `YHASH`); cold-cache shaderstats (<=128 VGPR, 0 spills, Scratch 0; LDS true bytes 16,472 / 19,544 / 23,128 / 16,408 for fmt 6/7/8/9, ceil-1-KiB 17/20/24/17 KiB, >=2 WG/CU); paired ABBA (accept only >10 ms with no other tag >1 ms); decode and spec-check unchanged.

## L-073 · NORM_PROLOGUE ctrl_down (`CHERRY_PF_CTRL_NORM_PROLOGUE`, replay bit 30) — adopted on owner ABBA

- **Date:** 2026-12-02
- **Change:** `gemm2.comp` gains `constant_id = 13` `NORM` (default 0). With `NORM = 1` the same FMT=0 / MOE=0 / RM=4 / RN=8 / TK=16 / KS=16 tile reads raw `p.x` (cur) for `k < D`, raw `p.list` (msg) for `k >= D`, and multiplies each vec4 by the `SA` scale staged once from `p.items = inv_rms[r][half]` into +1,024 B LDS; the first loop barrier already publishes it. `ctrl.comp` modes 3 (single) / 4 (grouped) reuse the mode 0/2 loads, `wg_sum` and `1/sqrt(a/D + 1e-6)`, then write only `inv_rms[r*2 + half]` into c.cg's first `n*2` floats (16 KiB at n=2048). A new `Engine::gemm_ctrl_norm` launches the NORM pipeline with the shipped 100-B push, grid, split-K and ksum, aliasing `x=cur`, `list=msg`, `items=inv_rms`, `ldx=D`, `K=2D`, `M=64`, `n=0`, `ldy=64`. Strict boot-time 0/1, now default 1 after the owner ABBA, prefill && spec != 2 && !emu && AUX_SKIP=ctrl free, bit 30; `AUX_PROF=1` deliberately keeps the arm on.
- **Bit-exactness:** the same f32 `cur*sa` / `msg*sa` product is stored to Xt instead of to cg and back; KS=16 slice order, kq order, FMA order and the 16-way split-K + `ksum` are untouched. Unlike reverted Fusion B's 32x32 single-pass tile, no sum-order change is made. With NORM=0 the only source additions are dead (one 4-B workgroup array is rounded away by the 1-KiB LDS allocation granule); all shipped dispatches and pushes are unchanged.
- **Boundaries:** toggle 0, decode, `spec=2`, emulation and skipped controls keep mode 0/2 pre-norm + the tuned mmv_l ctrl_down; independent of `CHERRY_PF_CTRL_FUSE_IO` (bit 15).
- **Owner result / default flip:** paired ABBA 4096-token prefill: ctrl_down 55.1 -> 47.1 ms, ctrl 18.8 -> 13.6 ms, 1.63 s / 2513 tok/s, 100% bitwise identical (KL 0.000000). `CHERRY_PF_CTRL_NORM_PROLOGUE` default is now `1`; `=0` still restores the shipped path. The earlier static-landing verification stands: `glslc -O --target-env=vulkan1.3 -Iengine/shaders` + `spirv-val --target-env vulkan1.3 --scalar-block-layout` on **100/100** `.comp` and the NORM=1 specialization; release build and CPU tests green.
- **Verification performed:** owner GPU gate above; no new GPU run in this pass. Decode and `spec=2` remain untouched by construction.

## L-074 · Dense K-quant REGX (`CHERRY_DENSE_KQUANT_REGX`, replay bit 31) — REVERTED after owner GPU regression (see L-075)

- **Date:** 2026-12-02
- **Change:** `gemm_mmq_v5.comp` gains `KQREGX` (constant_id 13) and whitelists fmt 3 Q4_K / fmt 4 Q5_K / fmt 5 Q6_K in `REGX_ON`; `REGX=1` now reads the already-hoisted XQ2 plane for Q8_0 (bit 24) and these three dense K-quant formats (bit 31). The XQ2 record grows 144 -> 160 B: `xq2_transpose.comp` writes the canonical `src+36` sum at +144; the shader loads it into the Q4_K/Q5_K min term and structurally degenerates `Xsum` under `REGX_ON`. Host: `XQ2_RECORD=160`, arena 25,559,104 B, strict boot flag default 0, format whitelist shared with tests, 14-word spec only on K-quant REGX dispatches. Decode, spec=2 and Q8_0 REGX keep their existing paths and 13-word spec.
- **Bit-exactness:** no requantization or rounding: the same int8 q words, dx and canonical sum are staged through LDS in the control and read straight from the 160-B record under REGX, in the same dot and scale-flush order. Q6_K needs only `xs[]`; Q4_K/Q5_K additionally read `xsm[]`. `Xsum` LDS degenerates to one dead element under REGX, so K-quant LDS drops from 28.7-30.7 KiB to ~9-10 KiB (shaderstats still pending).
- **Reverted in this pass:** `CHERRY_PF_DOWN_RM4` (bit 31) is deleted after the owner's paired ABBA regressed gemm_down 290 -> 315 ms; `dn_rm4_arm`, the RM=4 down branch, its README row, KB record and tests are gone. Bit 31 now belongs to this flag. `CHERRY_PF_CTRL_NORM_PROLOGUE` (bit 30) is default 1 after its own passing 55.1 -> 47.1 / 18.8 -> 13.6 ms bitwise-identical ABBA.
- **Verification performed (no GPU):** specialized fmt 2/3/4/5 REGX=1 validation, all `.comp` shaders, `cargo build --release -p cherry-inkling2-vulkan` and `cargo test --manifest-path engine/Cargo.toml` (CPU-only); exact counts recorded in the new kernel-kb record. No speed or KL win claimed; owner gates are cold-cache shaderstats (LDS <= 10,400 B, VGPR <= 160, 0 spills, >=6 subgroups), `selftest --filter gemm_mmq` REGX twin 0 bit-diffs on fmt 5/3/4 at K=2304/3072 and ks=2, and paired per-op ABBA with the spec's -20 to -30 ms target and KL 0.000000.

## L-075 · Dense K-quant REGX reverted after owner GPU regression (no replay bit 31)

- **Date:** 2026-12-02
- **Change:** L-074 is fully reverted. `gemm_mmq_v5.comp`, `xq2_transpose.comp` and `selftest.rs` are byte-identical to `003b960` again; `CHERRY_DENSE_KQUANT_REGX`, `KQREGX` (gemm_mmq_v5 constant_id 13), replay bit 31, the K-quant whitelist and the 160-B XQ2 arena are gone from `engine.rs` and `README.md`. `XQ2_RECORD` is 144 B (23,003,200-B arena) and the v5 spec is back to 13 words. The KB record is deleted, its index row removed and the failure logged in `kernel-kb/deadends.md`. `CHERRY_PF_CTRL_NORM_PROLOGUE` (bit 30, default 1), ctrl modes 3/4, `gemm2.comp` NORM and `gemm_ctrl_norm` are untouched.
- **Owner result:** paired GPU measurement regressed +40 ms over 4096 tokens; the K-quant tile hits the 128-VGPR cliff and the wider 160-B `xq2_transpose` writes add overhead. The projected -20 to -30 ms did not materialize.
- **Verification performed:** `glslc -O --target-env=vulkan1.3 -Iengine/shaders` + `spirv-val --target-env vulkan1.3 --scalar-block-layout` on all 100 `.comp` shaders; `cargo build --release -p cherry-inkling2-vulkan` from the workspace root clean; `cargo test --manifest-path engine/Cargo.toml` 54/54 CPU-only. No GPU run or benchmark in this pass; the +40 ms figure is the owner's measurement.

## L-076 · DFly2-KV offline converter (Phase 2 step 1, CPU-only)

- **Date:** 2026-12-02
- **Change:** new `engine/tools/todfly2kv_gguf.py`, derived from `todflash2_gguf.py`. Maps all 71 BF16 tensors of `shisuiki/Inkling-2-Mini-DFly2` step 956 to GGUF dims (fastest-first, reversed source shape), F32 norms/scales/biases, IQ4_NL 3-layer backbone and (default `--dynamic high`) Q8_0 MTP + hidden-correction linears; emits `general.architecture=dflash`, `dflash.variant=dfly2kv` and all 33 metadata keys from the Phase 2 design spec. No `embed_tokens`/`lm_head`, no mask-token lookup. 64-byte tensor alignment, `--imatrix`, `--check` (source SHA256, config hyperparams, 71-tensor inventory, metadata, shapes/dtypes/alignment, per-format L2 gates) and `--verify-quant` (block-RMSE gates + SNR) are retained; Q4_K/Q5_K/Q6_K dead code removed.
- **Verification performed (no GPU, service untouched):** downloaded the six upstream files into `/mnt/dura/models/inkling2/dfly2-src/`; `model.safetensors` SHA256 = `48a60f271a7eb7cad3458b7d84bc9332c2b7e7ccb74fc67bea7ba9cc9eec0dbc` (matches `config.json` / `tensor_inventory.json`). `python3 engine/tools/todfly2kv_gguf.py <dir> /mnt/dura/models/inkling2/dfly2kv-Inkling-2-Mini-IQ4_NL.gguf --quant iq4_nl --dynamic high --check --verify-quant`: wrote **215,454,144 B (205.5 MiB), 71 tensors**; GGUF SHA256 `001705210d48b21ffd95ebb4332668309e048f1b03703be419ed87769060435a`. `--check` passed 33 metadata keys, all 71 names/shapes/dtypes/offsets, max rel L2 8.811e-2 (`blk.0.attn_r.weight`, IQ4_NL gate 9e-2), Q8_0 0.668%. `--verify-quant`: Q8_0 block-RMSE 0.225% (SNR 45.4 dB, rel L2 0.539%), IQ4_NL 3.847% (22.3 dB, 7.648%), IQ4_NL+imatrix 3.874% (22.5 dB, 7.484%); all below their 0.5% / 4% gates. No GPU work, speed or acceptance claim.
- **Gate / next:** converter passes the spec §6.1 offline gate only. The 205.5 MiB high tier is inside the 180-220 MiB envelope (spec's ~198 MiB arithmetic omitted ~31M backbone MLP params); `--dynamic none` maps every linear to IQ4_NL for the ~172 MiB A/B. Loader/shader/oracle work remains in Phase 2 steps 2-6.

## L-077 · DFly2-KV Stage 2A: new shaders + CPU oracle (Phase 2 step 2, CPU-only)

- **Date:** 2026-12-02
- **Change:** added `dfly2kv.glsl` (shared F32/Q8_0/IQ4_NL weight decoder with the converter's fastest-first `[in,out]` F32 layout, exact `tau(pos+1) = 1 + 0.1*ln(max((pos+1)/8192,1))`, ctl/dtick/SEL_WORDS accessors, wave64-safe helpers) and eight `dfly2kv_*.comp` shaders: prep, mtp, qk, rel, attn, merge, corr, sample. Stage B partials use the 130-float `m,l,acc[128]` layout; the last chunk is the in-block partial. SWA reads rings 37/39, QSA reads full slot 7 via row-0 `sel[]` + exact QW window, no host-pool dense scan; there are no draft KV/conv writes. Every per-tick value comes from ctl/tick/BAR; pushes hold boot-stable addresses only. `engine.rs` / `dspark.rs` are deliberately untouched (Stage 2B).
- **Change:** added `engine/tools/dfly2kv_ref.py`, a NumPy serving-walk oracle over the BF16 checkpoint, converted GGUF or synthetic exact-shape tensors. It implements the same kernel order as `reference_model.py` + `reference_kernels.py`, including the double embedding norm, non-causal sheared-bias stage-B block read, log-length tau, and the 7-slot gated correction; `--check-upstream` loads the identical f32 weights into the pinned upstream torch model and compares all stages and greedy ids.
- **Verification performed (no GPU, no service touch):** all 8 shaders compile with `glslc -O --target-env=vulkan1.3 -Iengine/shaders` and validate with `spirv-val --target-env vulkan1.3 --scalar-block-layout` (8/8). `dfly2kv_ref.py --check-upstream` on the converted `dfly2kv-Inkling-2-Mini-IQ4_NL.gguf`: 7/7 contexts (0,7,255,1023,1024,8191,8192) with greedy ids identical to upstream and worst stage/logit rel-L2 1.01e-4; scalar fixtures RMS/clip/tau 0.00e+00, gate/sink 5.96e-08, `tau(8191)=1.000000000`, `tau(8192)=1.000012159`. `--synthetic --check-upstream --quick` also passes 4/4 positions (worst 6.24e-4).
- **Gate / next:** no device dispatch, selftest or acceptance measurement was run; speed, KL and QSA approximation quality remain owner-gated. Stage 2B must wire the CB, descriptors and scratch buffers; the corr descriptor table and partial/chunk conventions are documented in the shader headers.

## L-078 · 4-slot plain decode: per-row singleton conv-mix fusion + honest ctrl_ks8 range + CB warmup (Phase 1, CPU-only)

- **Date:** 2026-12-02
- **Change:** `mix_a_conv.comp` / `mix_a_conv_32.comp` now read `row_seq/r0/nseq` for their own batch row `b`, call `conv_row(b, r0, seq, 0, c)` for singleton runs and capture their own history when `p.chist != 0`; `mix_b.comp` / `mix_b_32.comp` commit each singleton row's three taps over the channels they own (`tick_n > 1`, so n == 1 keeps its inline commit). Multi-row runs keep row 0's seq/r0/nseq, WG-0-only capture and row-0-only commit, so spec=2 verify stays bit-identical. The fuse gate is `k.n <= 8 && (k.spec == 2 && k.runs1 || k.spec == 0 && k.nrun == k.n)`; stale "fusion never coexists with mix32" text corrected (it composes through `mix_a_conv_32`). `ctrl_ks8` is honestly `k.n <= 15` (n = 16 was dead behind `!k.pf()`); doc updated. `serve::warmup()` adds distinct-sequence singleton batches at 2/3/4 actual rows (nb = 2/4/4; n = 3 gets its own `nrun` key) in the worker's candidate mode. `CHERRY_MIX32` and `CHERRY_GATE_UP_SOA` stay default OFF.
- **Bit-exactness:** `mix_a_conv_check` / `mix_a_conv_32_check` gain a 4-singleton arm comparing conv mode 2 + `mix_a(_32)` + `mix_b(_32)` vs the fused pair bitwise on y / conv_state / chist / partials / dst for flags 1 and 3, chist on/off, plus row-0 invariance against the n = 1 fixture. No GPU fixture was run in this CPU-only pass; correctness is unverified on card.
- **Boundaries:** spec=2 batches with more than one run, prefill, tap dump, emulation and the n = 16 ks8 arm are untouched. Singleton replay keys (`multi=false`, `runs1=false`, `nrun=n`) differ from the same-sequence warmup buckets and are now compiled at boot whenever `kv.nres >= n`.
- **Verification performed:** `glslc -O --target-env=vulkan1.3 -Iengine/shaders` + `spirv-val --target-env vulkan1.3 --scalar-block-layout` on the four changed shaders (4/4 OK); `cargo build --release -p cherry-inkling2-vulkan` from the workspace root clean; `cargo test --manifest-path engine/Cargo.toml` **54/54 PASS** (CPU-only, no GPU dispatch). No service or GPU touch. Kernel-kb record: `records/2026-12-02_4slot-singleton-mix-conv_attempt01.md`.
- **Owner gate:** on card run `selftest --filter mix_a_conv` and `--filter mix_a_conv_32` (0 bit diffs incl. the new singleton arm), `shaderstats` (0 spills / 0 scratch, VGPR <= twin + 8, LDS unchanged), `spec-check --widths 0,1,2,3,4,7`, KL vs the pre-#19 binary, and 3-rep paired `bench-ram 32768` A/B; adopt only at >= +2 %. CHERRY_MIX32 stays opt-in until its own gate passes.

## L-079 · DFly2-KV Stage 2B: zero-state loader, scratch/descriptor wiring, CB recording, CPU selftest (Phase 2, CPU-only)

- **Date:** 2026-12-02
- **Change:** `dflash.variant=dfly2kv` now loads a separate 71-tensor path in `dspark.rs`: pure CPU metadata/tensor validation (target slots `[20,23,22]`, locals `[0,2]`, `qh=3`, `ff=8192`, 64 KiB intra-block scratch), `dctx=usize::MAX`, empty `kv[]`/taps, target-only conv rollback, and zero snapshot bytes. `engine.rs` validates those slots against the resident SWA/full visit map before every round, writes ctl/dtick/sel_ctl plus the 35-word correction descriptor table, and records one replayable CB `(width 0, dev)` over the 8 Stage-2A shaders; target KV is read only through rings 37/39 and QSA slot 7's row-0 `sel[]` + exact window. DFlash-2 and the stock draft paths keep their existing allocations, pushes, grids and replay keys. `build.rs` explicitly registers the 8 shaders alongside auto-discovery. Three Stage-2A addressing defects fixed: `dfly2kv_qk` kvhead clamp for `k_d/v_d`, `dfly2kv_corr` element-addressed `blk_k/v` reads + 1024-cell softmax staging (rel buffer enlarged to 25x1024), `dfly2kv_sample` `out_q` row offset.
- **Boundaries:** no target attention/KV/conv write beyond the guarded rewind; no QSA indexer append, no seal write, no dense host-pool fallback, no drafter snapshot/restore. `selftest --filter dfly2kv` returns before Vulkan init and reports the GGUF/zero-state checks on CPU; device byte fixtures remain owner-gated.
- **Verification performed (no GPU, service untouched):** all 8 shaders pass `glslc -O --target-env=vulkan1.3 -Iengine/shaders` + `spirv-val --target-env vulkan1.3 --scalar-block-layout`; `cargo build --release -p cherry-inkling2-vulkan` clean; `cargo test --manifest-path engine/Cargo.toml` **56/56 PASS**; `cherry-inkling2-vulkan --model Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf selftest --filter dfly2kv` reports 71 tensors / 64 KiB scratch / 0 B state. Kernel-kb record: `records/2026-12-02_dfly2kv-kv-wiring_attempt01.md`.
- **Owner gate:** on card run the device portion of `selftest --filter dfly2kv`, `spec-check --draft <dfly2kv.gguf> --widths 0,1,3,7` (0 greedy mismatches), and the 15-prompt acceptance A/B vs DFlash-2; only then flip any default. No KL or speedup claim is made here.

## L-080 · Phase 3: 4-slot batched DFly2-KV verify + QSA 32-row per-run union (CPU-only, strict opt-in)

- **Date:** 2026-12-02
- **Change:** `qsa.rs` widens `sel`/`qi`/`score`/`uhead`/`qargs`/`req` from 8 to `QSA_ROWS = 32` absolute batch rows and moves `score` from BAR-mapped `warena` into DeviceOnly scratch (≈25 MB at 128k tokens); `qc_ctl_bytes`, `qsa_cache_enq`, `plan_batch`, the QSA dispatch loop, the probe readers and all QSA shaders follow the 32-row stride. One 8-row D-UNION + `attn_qsa_u` region per same-seq run (`QSA_RUNS = 4`) is indexed by the tick's `row_r0`; `qsa_union8` and `attn_qsa_u` gain a `row0` push, `attn_qsa`/`attn_qsa_merge` derive the window chunk base from `row_r0`, and the replay key carries per-run row counts for n>8. `spec_prefill()` lifts the hard `spec != 2` gate for `gu_fuse_q8_arm`, `dn_tk64`, `pf_arm`, `pf_ctrl`, `pf_ctrl_io_gate`, `pf_ctrl_norm_gate` and `regx_on`; `src32`/`NO_KVQ`, the `attn_pf` arm-1 pin, `qkvr`, `conv_slide` and KVarN straddle caps stay unchanged. `serve.rs` adds an opt-in B<=4 DFly2-KV round: one cached draft CB per slot (BAR ctl rewritten per slot, sampled q/confidences read back before the next slot), ONE combined spec=2 verify CB (rows grouped by slot, n = Σ(1+W_i) <= 32), and per-slot accept/emit/seal via `spec_after_round_at`; solo B=1 keeps its byte path. `Engine::spec_batch()` returns 4 only for `DraftKind::Dfly2Kv` with `CHERRY_SPEC_B4=1`, so no DFlash-2 KV ring duplication (+65.8 MiB) occurs.
- **Invariants:** absolute batch rows everywhere in QSA rings; a union entry's 8-bit mask covers one run (one res) only; n<=8 uses region 0 and keeps the legacy dispatch/numerics; per-slot conv rewind uses the combined batch row offset (`row0 + accepted + 1`); a batched job's finish never calls the global `spec_off` on siblings.
- **Verification performed (no GPU, service untouched):** all `.comp` shaders compile with `glslc -O --target-env=vulkan1.3 -Iengine/shaders` and validate with `spirv-val`; `cargo build --release -p cherry-inkling2-vulkan` from the workspace root; `cargo test --manifest-path engine/Cargo.toml` **57/57 PASS** (CPU-only, includes the new 32-row sizing gate). Kernel-kb record: `records/2026-12-02_4slot-dfly2kv-batched-verify_attempt01.md`.
- **Owner gate:** GPU verification is outstanding — `spec-check --widths 0,1,3,7` must stay 0 mismatches with the flag off; with `CHERRY_SPEC_B4=1`, compare one W=7 batched round against four n=8 prefill-family rounds (per-row bit-identical cands), then report per-slot agreement and |dlogit| vs solo decode at n>=16 and a paired ABBA. Bit-identity to solo decode is impossible at n>=16 (different reduction orders); the flag is the rollback. No speed or quality gain is claimed here.

## L-081 · QSA sel row stride 32 -> 8: red-team Phase 3 overflow fix (CPU-only, no GPU/service touch)

- **Date:** 2026-12-02
- **Change:** `Qsa::sel` is `[QSA_ROWS=32][QSA_NFULL=8][kblk]` (256 * kblk * 4 B), so the row stride is 8 slots, not 32. Fixed the wrong `r * 32u` selector in `qsa_sel.comp`, `qsa_union.comp`, `qsa_union8.comp` (absolute row `row0 + r`), `qsa_cache_enq.comp` and `attn_qsa.comp`, plus the same 32-row stride in `Engine::qsa_sel_read` (`engine.rs`). L-080's "all QSA shaders follow the 32-row stride" applied to the row rings, not to the slot dimension of `sel`: at r=31, slot=7 the old index was 999 instead of 255, reading/writing ~4x past the buffer.
- **Invariants:** `qsa.rs` now owns `max_sel_index(row, slot) = row * QSA_NFULL + slot` and `sel_capacity_slots() = QSA_ROWS * QSA_NFULL`; the alloc, `cache_bytes` and the host probe use the same formula. New CPU unit test pins `max_sel_index(31, 7) == 255 < 256`. Audit of all `qsa_*.comp`, `attn_qsa*.comp`, `dfly2kv_*.comp` and `qsa_cache.glsl` found no other QSA_NFULL/QSA_ROWS confusion: remaining `* 32u` uses are bitmaps, candidate/token strides or Cv axis strides.
- **Verification performed (no GPU, no service touch):** the five changed shaders compile with `glslc -O --target-env=vulkan1.3 -Iengine/shaders` and validate with `spirv-val --target-env vulkan1.3 --scalar-block-layout` (5/5 OK); `cargo build --release -p cherry-inkling2-vulkan` from the workspace root finished clean; `cargo test --manifest-path engine/Cargo.toml` **58/58 PASS** (CPU-only, including the new `sel_row_stride_is_qsa_nfull`). No speed, KL or quality claim: correctness on card remains owner-gated by the L-080 spec-check / A-B batched round gates.

## L-082 · DFly2-KV: Tensor.fmt decoder fix + all draft GEMVs moved to native mmv/ew (CPU-only)

- **Date:** 2026-12-02
- **Context:** owner's card run had 0 GPU faults and 0/128 spec-check mismatches, but 0.0 % acceptance
  and 1370 ms/step draft time. Root causes: `df_wget` compared the GGUF enum (8/20) instead of
  `Tensor.fmt` (2/10), so every Q8_0 MTP/correction weight was decoded as IQ4_NL; and the MTP, merge
  and correction GEMVs ran in one workgroup each (up to 8192x4608 on 1 of 80 CUs).
- **Change:** `dfly2kv.glsl::df_wget` now uses `Tensor.fmt` (0 F32 / 2 Q8_0 / 10 IQ4_NL). MTP is two
  MODE variants: 0 builds `[enorm(cur[0]), hnorm(tap3[frow])]` into `d.inp`, `ko.mmv(mtp.eh_proj)`
  runs the 4608->2304 projection, 1 adds `xn * mtp.gate` to `cur[0]`. Merge now only folds the
  partials and writes `d.proj`; `k8.mmv(attn_output)` + `k8.ew(mode 1)` do wo_ud and the residual.
  Correction is split by spec-constant MODE: 0 = double-normed `[hn,en]` -> `d.inp`; 1 = clip
  `d.kdraw`, unit-RMSNorm `d.vdraw`, append to `blk_k/v[SLOT]`; 2 = one workgroup per query head
  (`gl_WorkGroupID.x`, 24 WGs), q/r scale + l2 clip, per-head `rel_row`, L22 SWA-1024 softmax and
  causal gated block read into `d.ctx[h]`. All staging for MODE 2 is per-WG LDS (`QS`/`PR`), so the
  24 heads are race-free; no `DF_QH*DF_RE` shared staging slot remains. Stage B qk now writes clipped
  q into `Draft.q` (attention reads it there) so `d.qraw`/`d.rraw` stay raw for correction MODE 2.
  All stage-C SwiGLU/q/r/k/v/gate/o GEMVs use `ko.mmv(..., n=1, otick)`; the two `h_corr` residuals
  use `ko.ew(..., D, 1.0)`; `dspark_act` runs one row with grid `(DFLY2KV_FF/256, 1, 1)`.
- **Boundaries:** no target KV/conv/QSA writes; no new persistent draft state; pushes stay boot-stable
  (all per-tick data still comes from ctl/dtick/sel_ctl/desc); `write_draft_ctl` sets `otick[0]=otick[2]=1`,
  which is the tick `ko.mmv` reads. Descriptor word count and replay key are unchanged.
- **Verification performed (no GPU, service untouched):** the three changed shaders compile with
  `glslc -O --target-env=vulkan1.3 -Iengine/shaders` and validate with
  `spirv-val --target-env vulkan1.3 --scalar-block-layout` (3/3); `cargo test --release -p bespoke-cherry-inkling2 --lib`
  **58/58 PASS**; `cargo build --release -p cherry-inkling2-vulkan` clean; CPU-only
  `selftest --filter dfly2kv` reports 71 tensors / 64 KiB scratch / 0 B state. Kernel-kb record:
  `records/2026-12-02_dfly2kv-format-mmw-split_attempt01.md`.
- **Owner gate:** re-run `spec-check --draft <dfly2kv.gguf> --widths 0,1,3,7` (must stay 0 mismatches),
  then the 15-prompt acceptance A/B and per-stage draft timing vs the 1370 ms/step baseline. No
  acceptance, KL or speedup number is claimed until those on-card gates run.

## L-083 · DFly2-KV surgical audit: embedding norm, SWA key visibility, stale dids, CPU oracle F32 layout

- **Date:** 2026-12-02
- **Context:** owner reported 0/128 spec-check mismatches but W=1 acceptance 36.6 % and W=7 `accept len [47,13,9,7,0,0,0,0]`. Audit of all `dfly2kv_*.comp`, `dspark.rs`, `todfly2kv_gguf.py` and `dfly2kv_ref.py` against `reference_model.py` / `reference_kernels.py`.
- **Root causes / fixes:**
  1. `dfly2kv_ref.py::Weights` restored F32/F16 tensors with `reshape(reversed(dims)).T`; the converter writes source C-order flat data, so every 2-D F32 table (q/r scales, rel_proj, biases) was scrambled in the CPU oracle (max abs error 2.5 for `blk.0.attn_q_scale.weight`). Now `reshape(tuple(reversed(dims)))`; GGUF and safetensors arrays agree exactly (worst 0.0). Converter layout itself was correct — no change to `todfly2kv_gguf.py`.
  2. `embed_normalized` must be unit RMSNorm with **no** `token_embd_norm` gain (`dfly2-src/HANDOFF.md` §2, `dfly2kv_ref.py::embed_norm`). `dfly2kv_prep.comp` now overwrites H0's gain-scaled `cur[0]` with the unit-norm anchor from the pinned Q4_K table (boot-stable push: emb table, vocab_used, row_bytes, eps; dspark push layout 52 B); `dfly2kv_corr.comp` MODE 0 drops the first-norm gain. MTP uses the same unit-norm e0.
  3. Stage-B SWA context read (`dfly2kv_attn.comp`) marked key `p0` visible for rows ≥1 (`key < p0 + row`); the anchor position is not in `k_ctx`. Now `key < p0` for both SWA/QSA context rows; intra-block read unchanged.
  4. `dfly2kv_corr.comp` MODE 0 read the chain id from `dids_dev` with a non-coherent `U32` load; switched to `GU32` so the previous slot's sampled token is never a stale scalar-cache value.
- **Non-bugs verified:** `NOUT = 64`, `logits_dev = NOUT * vocab` (7 logit rows fit); `dids_dev`/`cand_dev`/`vals` are `[8][32]` and sample slot `s` writes row `s-1`; H1/H2 handle W=7; `dfly2kv_mtp.comp` concat is `[enorm(e0), hnorm(tap3[frow])]` and plane 3 is written for DFly2-KV; correction concat is `[h_n, e_n]`; `wg_max` has a pre-write barrier; MODE 2 PR reuse is separated by barriers; converter F32/Q8_0/IQ4_NL layouts match the shader decoders.
- **Verification:** 8/8 `dfly2kv*.comp` compile (`glslc -O --target-env=vulkan1.3`) + `spirv-val --scalar-block-layout`; `cargo test --release -p bespoke-cherry-inkling2 --lib` 58/58 PASS; `cargo build --release -p cherry-inkling2-vulkan` clean. On-card `spec-check --prompt 3000 --steps 64 --widths 0,1,3,7` (`CHERRY_RAM_KV=1`, v3t QSA): **0 mismatches**, accept len W=1 `[20,22]` (52.4 %), W=3 `[18,16,2,2]`, W=7 `[20,14,2,0,2,0,0,0]` — slot 4 accepted 2 tokens, so the all-zero slot 4..7 report is not a hard structural cap. Acceptance is unchanged by the embedding fix at this depth; the 75-85 % target remains unmet and is not claimed here. Kernel-kb record: `records/2026-12-02_dfly2kv-audit-numerics_attempt01.md`.

## L-084 · DFly2-KV: match the target's WHT KV basis in the draft context read

- **Date:** 2026-12-02
- **Context:** owner's `kvarn_hi` recipe has default WHT (`rot_mask(kvarn6,kvarn6) = 7`): qkvr stores H-transformed K and V in full slot 3, including its f16 tail, while the f16 SWA rings are unrotated. `dfly2kv_attn.comp` read those cells in the drafter's training basis. W=1 acceptance was 48.8 % (11 greedy mismatches) on the pre-fix binary; `CHERRY_KV_ROT=0` (WHT off) gave 68.4 % / 0 mismatches, isolating the basis mismatch.
- **Change:** `dspark.rs::record_dfly2kv` passes the exact slot pair's rotation mask to `dfly2kv_attn` as spec word 18, separately for MODE 0 (SWA rings, mask 0) and MODE 1 (full slot 3, mask 7). In context workgroups the shader stages Q through the same normalized 128-point FWHT as qkvr before all target-K dots (`q . k == (Hq) . (Hk)` for symmetric orthonormal H), and transforms each context V partial back with H after the key loop (`H * sum w V' == sum w V`) before `dfly2kv_merge` folds it. The intra-block partial and all unrotated/SWA paths stay byte-identical. Pushes and replay key are unchanged: the mask is boot-stable.
- **Numerical proof:** NumPy mirror of the shader's exact reads/dots/merge against `dfly2kv_ref.py` at p0=3000: unfixed rel-L2 2.65e-3 (draft layer 1), 5.59e-3 (correction slot 1), 5.32e-3 (logits, max |dlogit| 0.048); fixed 8e-8 / 3e-7 / 5e-7 (max |dlogit| 4e-6). An intermediate build that applied the full-slot mask to both modes dropped acceptance to 1.6 %, which pinned the per-mode split.
- **Verification:** `cargo test --release -p bespoke-cherry-inkling2 --lib` 58/58 PASS; `cargo build --release -p cherry-inkling2-vulkan` clean (shader compiles via build.rs). On-card (`--ram-kv`, v3t QSA, `CHERRY_ADAPTIVE_W=0`, WHT on): depth 10000 W=1 drafted 36 / accepted 29 = **80.6 %**, 0 mismatches, 18.6 ms/step (53.7 tok/s); W=3 55.6 %, 0 mismatches. Prompt 3000 W=1 52.4 %, 11 mismatches; the same first mismatch at gen 53 and max |dlogit| 2.44 occur with the stock DFlash-2 drafter, so that drift is the pre-existing KVarN spec=2 verify path, not this shader. WHT-off control on the final binary stays 68.4 % / 0 mismatches and is only a causal A/B, not a deploy recipe. Kernel-kb record: `records/2026-12-02_dfly2kv-wht-basis-fix_attempt01.md`.

## L-085 · DFly2-KV: barrier groups around independent draft GEMVs

- **Date:** 2026-12-02
- **Change:** `dspark.rs::record_dfly2kv` groups the independent GEMV fans with `rec.group_begin_t` / `rec.group_end`: `dfly_qkv` (6 Stage-B projections reading `xn`, writing disjoint q/r/gate/sink/k/v rows), `dfly_gu` (2 FFN projections reading `xn`, writing `gu`/`gup`), `dfly_cproj` for slot 0's 2 K/V seeds and, per correction slot, gate+up then the 5 remaining projections reading `d.inp`. Dependent `dspark_act`, `down_proj`, `ko.ew` and `dfly2kv_corr` dispatches stay outside the groups, so each group ends with one barrier and no RAW/WAR/WAW hazard.
- **Aliasing invariant:** `engine.rs::mmv_l_q4` sets `xq = 0` inside a group (lines 2763-2772), so grouped `mmv` never writes the shared `b.xq` scratch; there is no in-group x_quant aliasing. Q8_0 correction weights do switch from the out-of-group dot4 path to the tuned in-group GEMV, so the A/B below checks acceptance and mismatches, not dispatch identity.
- **Verification:** `cargo test --release -p bespoke-cherry-inkling2 --lib` 58/58 PASS; `cargo build --release -p cherry-inkling2-vulkan` clean. On-card (`kvarn_hi`, v3t QSA, `--ram-kv`, adaptive W off) `spec-check --widths 0,1,3,7`: prompt 300/128 on `long.tokens` and prompt 10000/64 on `deep.tokens` both **0 mismatches** at every width; deep W=1 drafted 45 / accepted 20 = 44.4 %. Same gate with `AUX_NO_GROUPS=1`: W=1 drafted 45 / accepted 20 = 44.4 %, 0 mismatches — the committed stream is unchanged by grouping; single-run step time 24.0 vs 25.3 ms (indicative only). Gate B: short KL mean 0.003506, top-1 98.34 %, 4096-token prefill 1.65 s. Gate C (4 slots, 128 tokens, 4 concurrent requests): `CHERRY_SPEC_B4=0` 512 tokens in 3.417 s = 149.82 tok/s, 4/4 HTTP 200 and coherent; `CHERRY_SPEC_B4=1` 512 tokens in 6.268 s = 81.69 tok/s, 4/4 HTTP 200, 3/4 coherent (one degenerate character run) and 0 kernel faults. The 80.6 % W=1 acceptance in L-084 was not reproduced on this prompt/file combination; the grouping-off control rules out this change as the cause.

## L-086 · DFly2-KV: dynamic chunk grid, 4-WG/head corr, W-slot Stage C, dot4

- **Date:** 2026-12-02
- **Change (5 parts, all bit-identical by construction):**
  1. `dfly2kv_attn.comp` / `dfly2kv_merge.comp` / `write_draft_ctl`: the attention grid is now `(nch+1, 8, 8/RWG)` with `nch` written per round to `ctl[5]/[6]` (the shader's `nctx`, intra chunk `c == nctx`) and `dtick[8]/[12] = nch+1`; `dfly2kv_merge` folds `nch = grid.x - 1`. New `dfly2kv_nch_swa` / `dfly2kv_nch_qsa` bounds (the latter with `CHERRY_QSA_EXCLUDE_QW`'s `ncand`), and `dfly2kv_nctx_qsa` gains the shader's 0..31 window-alignment slack (`(4*kblk + qw + 31 + 255)/256`, `512/1024` 12 -> 13). `RWG` spec constant: 1 row/WG for the f16 SWA ring (3 pairs, 4 WGs/CU), 4 for the KVarN QSA slot (12 pairs, 2 WGs/CU); LDS 6,240 B / 24,960 B. SWA ring planes and the `key0` cell index are hoisted once per WG and K/V use the fmt-7 direct `U4` / `f16_at` loads (same bytes as `kv_row8`'s fmt-7 arm); the QSA `sealed` word is hoisted out of the key loop; the full-slot WHT staging (`VO`) still runs per pair on context workgroups only.
  2. `dfly2kv_corr.comp` MODE 2: `DSPLIT = 4` workgroups per query head (grid `(4,24,1)` = 96 WGs over 80 CUs), each owning 32 output dims and running the identical per-dim ascending-`u` sum. Ring planes and `idx0` hoisted once per WG, f16 K/V read with direct loads (V = one 2-B `f16_at` per key, four loads issued ahead of the four ascending `acc +=`), `PR[u]/z` divided once per key instead of once per (dim,key), `RR[16]` LDS stages the clipped r row (the `A_Q`/`A_R` global stores are dead writes: nothing reads them before the next slot's `attn_q_in`/`attn_r_in`), and the block-read store is gated to the WG's dim range.
  3. `record_dfly2kv` takes `w` and records correction slots `1..=w.min(DBLOCK-1)` (slot `s` attends `blk_k/v[0..=s]`, slots run ascending, so every executed slot's inputs are unchanged). The draft CB cache key is `(w, flag)` for DFly2-KV; DFlash-2 keeps `(0, flag)`.
  4. Correction GEMV fans are ungrouped so `engine.rs::mmv_l_q4` takes the Q8_1 x_quant + dot4 path (`xq = 0` inside a group). The Stage-B FFN fan keeps its group only when `Tensor.fmt` has no dot4 kernel (IQ4_NL backbone); a Q8_0 / K-quant FFN is left ungrouped.
  5. `Draft::sampled_pairs` reads candidate row `e` for DFly2-KV (`dfly2kv_sample.comp` writes `slot-1 == e`); DFlash-2 keeps `e+1`.
- **Bit-identity:** no sum is re-associated. Pairs (attention) and output dims (corr) are disjoint partitions; each keeps its own chain in one thread over the same ascending key order. Removed chunks were never dispatched and their `(-1e30, 0, 0)` fold is the identity. The f16 fast paths load the same bytes as `kv_row8` fmt-7. `PR[u]/z` is the same f32 division.
- **Verification (no GPU in this pass):** 8/8 `dfly2kv_*.comp` pass `glslc -O --target-env=vulkan1.3 -Iengine/shaders` + `spirv-val --target-env vulkan1.3 --scalar-block-layout`; the RWG=4/MODE=1 and DSPLIT=4 specializations were also compiled and validated from a `/tmp` copy. `cargo test --release -p bespoke-cherry-inkling2 --lib` **58/58 PASS** (the chunk helper test now pins 13 chunks for `512/1024` plus the `p0` cases); `cargo build --release -p cherry-inkling2-vulkan` clean, 0 warnings. Kernel-kb record: `records/2026-12-02_dfly2kv-fast-attn-stagec-dot4_attempt01.md`.
- **Owner gate:** `spec-check --widths 0,1,2,3,4,7` must stay 0 mismatches at `p0 in {0,1,255,256,300,1000,1024,1025,2048,8192}` (1024/1025 exercise `kme=0` and the `+31` edge), raw `part[]`/`d.ctx[]` compare against the pre-change build, then paired decode ms/step + `RADV_DEBUG=shaderstats` for the VGPR/LDS/occupancy table. No speedup is claimed here.

## L-087 · DFly2-KV: restore `token_embd_norm` gain in `embed_normalized` (L-083 correction)

- **Date:** 2026-12-02
- **Context (owner smoking gun, verified here):** `mask_embedding` was initialized from `teacher.embed_normalized(arange(65536)).mean(0)` (`reference_model.py:814`). Recomputing that mean from the target GGUF (Q4_K `token_embd`, F32 `token_embd_norm`) gives **cos 0.998 / rel-L2 0.063** against the shipped `mask_embedding`, while the unit-norm (no-gain) mean gives **cos 0.567 / rel-L2 0.847**. The trained mask's top channels are `[845 10.8125, 1573 7.15625, 378 2.34375]`; the gain's top channels are `[1573 11.3125, 845 10.625, 378 6.21875, 420 3.40625]`. Therefore `embed_normalized(ids) = rms_norm(embed_tokens(ids)) * token_embd_norm.weight`, exactly the target's input embedding (`engine.rs:6309`), not unit RMSNorm. L-083's unit-norm reading of `HANDOFF.md` §2 was wrong; the handoff's "identical to target embed_tokens scaling/norm" is the authoritative clause.
- **Change:**
  1. `dfly2kv_prep.comp` no longer overwrites `cur[0]`. `dspark_handoff MODE 0` (dev path) and `spec_draft_for` (host path) already write `gain * rmsnorm(embed[anchor])`; prep now only writes mask rows 1..7 and `tau[p0+s]`. The prep push shrinks 52 B -> 32 B (`cur`, `mask`, `tau`, `ctl`) in `dspark.rs`.
  2. `dfly2kv_corr.comp` MODE 0 first norm is now `(eb[j] * inv_e) * token_embd_norm[i]` (descriptor word `A_EMB_GAIN`, already populated at `dspark.rs:1234`), so the following `corr.embed_norm` double-norm sees the same gained vector as `rms(embed_normalized(prev_tok), corr.embed_norm)` in `reference_model.py:659`.
  3. `dfly2kv_ref.py::embed_norm(ids, table, gain=None)` applies the gain when supplied; `--target-gguf` loads `token_embd_norm.weight` and threads it through `draft_one_block` / `torch_forward`. Default (no target) is unchanged.
- **Verification:** 2/2 modified shaders pass `glslc -O --target-env=vulkan1.3 -Iengine/shaders` + `spirv-val --target-env vulkan1.3 --scalar-block-layout`; `cargo test --release -p bespoke-cherry-inkling2 --lib` **58/58 PASS**; `cargo build --release -p cherry-inkling2-vulkan` clean. On-card (`kvarn_hi`, v3t QSA, `--ram-kv`, `CHERRY_ADAPTIVE_W=0`, production kernels `CHERRY_MMQ=1 CHERRY_ATTN_PF_F16=6 CHERRY_GU_BSOA=1 CHERRY_RESERVE_MIB=384`):
  - `long.tokens` 300/128, widths 0,1,2,3,4,7: DFly2-KV Q8_0 **0 mismatches**, W=1 41/87 = **47.1 %** (13.2 ms/step, 75.6 tok/s), W=7 56/498 = 11.2 %; DFly2-KV IQ4_NL **0 mismatches**, W=1 46/82 = **56.1 %** (12.6 ms, 79.4 tok/s), W=7 66/427 = 15.5 %; DFlash-2 IQ4_NL **0 mismatches**, W=1 52/76 = **68.4 %** (12.1 ms, 82.7 tok/s), W=7 80/333 = 24.0 %.
  - `deep.tokens` 10000/64, widths 0,1,3,7: Q8_0 W=1 26/39 = **66.7 %** (14.7 ms, 67.9 tok/s), W=7 32/231 = 13.9 %; IQ4_NL W=1 25/40 = **62.5 %** (15.6 ms, 64.1 tok/s), W=7 32/231 = 13.9 %; DFlash-2 W=1 28/37 = **75.7 %** (13.8 ms, 72.4 tok/s), W=7 42/175 = 24.0 %.
  - Adaptive `CHERRY_ADAPTIVE_W=1` on `long` (widths 0,7): DFly2-KV is **unchanged from fixed W=7** (498/56 and 427/66, 0 mismatches) because the handoff path in `spec_round_begin` ignores adaptive; DFlash-2 uses the host path and gets **69/96 = 71.9 %**, 10.4 ms/step (95.9 tok/s), avg W 1.63, 0 mismatches.
  - Boundary p0 ∈ {1,255,256,1024,1025} on `deep`, steps 8, widths 0,1,3,7: **0 mismatches**. p0=2048 has a W=1/W=3 near-tie top-2 swap at gen 6 (W=0 151435 28.1778 vs 152789 28.1419; verify 152789 28.1593 vs 151435 28.1516). Reproduced **identically on the pre-change deployed binary and on DFlash-2**, so it is the pre-existing KVarN spec=2 verify drift (`L-084`), not the new `nch`/`DSPLIT=4` shaders.
- **Acceptance A/B (old deployed binary with unit-norm vs this build, production kernels, DFly2-KV Q8_0, W=1):** `long` 300/128 **48.8 % -> 47.1 %** (flat); `deep` 10000/64 **58.5 % -> 66.7 %** (+8.2 pp). In the user's tau convention `1/(1-p)`: long 1.95 -> 1.89, deep 2.41 -> 3.00. The old/new pair also differs by L-086, so this is not an isolated gain-only A/B. **The gain contract is restored, but the 75-85 % / tau 3.65-4.49 target is not reached**: the remaining acceptance gap is a separate divergence, and the deep W=1 lane still shows the same pre-existing one-position near-tie flip on both binaries.
- **Owner gate:** keep the gain (it is the model contract); chase the remaining acceptance gap separately (candidate: target-KV extraction / drafter weight path), and treat the p0=2048 / deep W=1 near-tie as an existing spec=2 numerics issue. Kernel-kb record: `records/2026-12-02_dfly2kv-embed-gain-restore_attempt01.md`.

## L-088 · DFly2-KV: shallow QSA draft-grid fix, adaptive-W wiring, red-team F1–F3, real chat/code prompt A/B

- **Date:** 2026-12-02
- **Context:** red-team F1 (`sampled_pairs` stride), F2 (`sealed` SWA guard), F3 (`nch5` bound); owner's `long.tokens` W=4/W=7 both ~1.78 tok/round with no accept past slot 4; `CHERRY_ADAPTIVE_W=1` was a no-op for DFly2-KV (L-087); only `long`/`deep` had ever been tested, and only step 0 had a PyTorch parity check.
- **Multi-step / handoff audit (no other bug found):** `frow` is the verify row `accepted` (the row whose logits decided `anchor_tok`), `pos0` is `ctx_len` (the anchor is still pending), and `keep = accepted+1` rows are committed before the draft: the host path drains the pending seal in `spec_draft_round`, the device handoff prepends it to `[seal][draft][verify]`. `dfly2kv_prep`/`corr` write every slot they later read (`tau[pos0+s]`, mask rows, `inp`, `kd/vd`, `blk_k/v[0..=s]`); the MTP tap is plane 3 at `frow`. End-to-end, the handoff and host W=1 cells agree exactly on every prompt (identical accepted/drafted counts below), which covers H0/H1/H2 at step >= 1.
- **Root cause found — shallow QSA draft grid:** at `p0 <= QW` the target takes the short-dense arm (`plan_batch::short_dense`, `qsa_chain=false`) and never rewrites `sel[]`. `dfly2kv_attn.comp` still counted `nsel` from that zeroed/stale row, so `total = 4*nsel + (p0-kme)` while the host grid `dfly2kv_nch_qsa` used `ncand = 0`. Whenever `p0 mod 256 > 128`, the last `4*nsel` (up to 128) recent full-layer keys fell outside `grid.x = nch+1`: a periodic draft-quality loss over roughly the first half of a shallow generation. Fix: force `nsel = 0` when `kme == 0` (all `sel` slots are rejected by `key >= kme` anyway), making `total == p0` exactly. This is the only multi-step bug found in `spec_round_begin` / `dspark_handoff` / `spec_draft_for`.
  - Latent, not fixed (Phase 3, `CHERRY_SPEC_B4 >= 2`, default 0): `serve::spec_note_pass_batch` sets every batched slot's `sp.frow = last_rows-1`; for a multi-slot plain tick only the slot owning the last row of the last microbatch has that row index. Not exercised by this gate.
- **Changes:** (1) `dfly2kv_attn.comp` `nsel = 0` when `kme == 0`; (2) `Draft::sampled_pairs` uses stride 32 for `DraftKind::Dfly2Kv` (`dfly2kv_sample.comp` always writes 32-wide rows, independent of `CHERRY_DFLASH2_TOPK`); (3) `sealed` load guarded by `MODE == 1u`; (4) `write_draft_ctl` asserts `nch5 <= dfly2kv_nctx_qsa`; (5) `handoff_on` excludes both selector drafter kinds when `CHERRY_ADAPTIVE_W != Off`, so DFly2-KV now takes the host round that can trim W from the draft's T=1 confidences (per-`w` CB cache reused).
- **Verification (no GPU reuse conflicts; service stopped/restarted under `/tmp/cherry-inkling2-gpu.lock`):** `glslc -O --target-env=vulkan1.3 -Iengine/shaders` + `spirv-val --target-env vulkan1.3 --scalar-block-layout` on `dfly2kv_attn.comp`; `cargo test --release -p bespoke-cherry-inkling2 --lib` **58/58 PASS**; `cargo build --release -p cherry-inkling2-vulkan` clean. GPU gate: new build, `kvarn_hi`, v3t QSA, `--ram-kv`, `CHERRY_MMQ=1 CHERRY_ATTN_PF_F16=6 CHERRY_GU_BSOA=1 CHERRY_RESERVE_MIB=384`, `--widths 0,1,3,7 --steps 128`, **0 mismatches in every cell** (W=0 reference):
  - Real prompts: `/tmp/chat_code.tokens` (444-token Python-service prompt) and `/tmp/chat_reason.tokens` (210-token diagnosis prompt), tokenized with the GGUF tokenizer + `chat_template.jinja` at effort 0.9.

| prompt | drafter | ad | W=1 ms / tok/s (acc) | W=3 | W=7 |
|---|---|---:|---|---|---|
| code | DFly2 Q8 | 0 | 14.9 / 67.2 (60.0 %) | 13.6 / 73.5 (34.6 %) | 19.5 / 51.3 (16.5 %) |
| code | DFly2 IQ4 | 0 | 12.7 / 79.0 (58.0 %) | 14.1 / 71.1 (32.5 %) | 20.9 / 47.8 (15.2 %) |
| code | DFlash2 IQ4 | 0 | 12.0 / 83.6 (75.3 %) | 10.4 / 95.7 (51.3 %) | 12.7 / 78.7 (27.5 %) |
| code | DFly2 Q8 | 1 | 12.4 / 80.4 (60.0 %, avgW 1.00) | 12.7 / 78.6 (55.3 %, 1.45) | 15.0 / 66.7 (52.8 %, 1.52) |
| code | DFly2 IQ4 | 1 | 12.6 / 79.5 (58.0 %, 1.00) | 13.1 / 76.5 (53.3 %, 1.46) | 15.4 / 65.1 (51.4 %, 1.51) |
| code | DFlash2 IQ4 | 1 | 11.9 / 83.7 (75.3 %, 1.00) | 9.8 / 102.5 (72.1 %, 1.93) | 9.3 / 107.8 (70.8 %, 2.31) |
| reason | DFly2 Q8 | 0 | 11.5 / 86.9 (69.7 %) | 11.1 / 89.7 (47.8 %) | 15.7 / 63.6 (23.3 %) |
| reason | DFly2 IQ4 | 0 | 12.0 / 83.7 (67.5 %) | 11.5 / 87.1 (46.3 %) | 15.9 / 62.8 (23.3 %) |
| reason | DFlash2 IQ4 | 0 | 11.1 / 90.5 (87.0 %) | 8.3 / 119.8 (71.5 %) | 8.6 / 116.8 (47.1 %) |
| reason | DFly2 Q8 | 1 | 11.4 / 88.0 (69.7 %, 1.00) | 11.0 / 90.9 (65.1 %, 1.77) | 12.5 / 79.9 (65.1 %, 1.88) |
| reason | DFly2 IQ4 | 1 | 11.6 / 86.0 (67.5 %, 1.00) | 11.1 / 90.1 (65.1 %, 1.77) | 12.7 / 78.8 (64.0 %, 1.91) |
| reason | DFlash2 IQ4 | 1 | 11.0 / 91.1 (87.0 %, 1.00) | 8.9 / 112.6 (75.9 %, 2.30) | 7.5 / 133.1 (80.9 %, 3.19) |

  - `long.tokens` (`/mnt/off/bespoke/l011/long.tokens`, 300/128), DFly2 Q8: fixed W=1 12.7 / 78.6 (51.2 %, 43/84), W=3 15.0 / 66.8 (26.7 %), W=7 22.7 / 44.1 (11.5 %, 56/485, hist `[33,24,10,4,0,0,0,0]`); adaptive W=1 12.9 / 77.6 (51.2 %), W=3 13.7 / 73.2 (49.0 %, avgW 1.24), W=7 16.1 / 62.2 (49.0 %, 1.24). DFlash2 IQ4: fixed W=1 12.0 / 83.3 (72.0 %), W=3 10.9 / 91.5 (48.1 %), W=7 13.8 / 72.7 (24.6 %); adaptive W=3 10.5 / 95.4 (64.0 %, 1.91), W=7 10.6 / 94.4 (54.0 %, 2.49).
  - `long` W=3 and W=7 both 1.803 tok/round because no round in 71 accepted 4+ drafts (`hist[4]=0`); this is content, not a slot cap: the chat prompts accept 5 (`code` Q8 hist `[24,19,7,6,3,1,0,0]`) and 6 (`reason` Q8 hist `[13,13,11,6,4,1,1,0]`).
  - The same `long` W=1 cell in L-087 was 41/87 = 47.1 %; this build is 43/84 = 51.2 % with every other change inactive at adap0/W=1 (F1 only affects T>0, F2 is a guard, F3 an assertion, adaptive is off), so the +4.1 pp is the shallow-`sel` fix.
  - F1 direct check (serve, T=0.8, seed 42, same 444-token prompt, DFly2 Q8, W=7, adaptive off): `CHERRY_DFLASH2_TOPK=8` and `=32` produce the **same** stream and the same `draft_n=138 / accepted=25`; before the fix the 8-stride read would have fed a different q into `spec_accept`.
- **Findings:** adaptive W is now live for DFly2-KV (avg W 1.24–1.91, +25–41 % over fixed W=7) and cuts the wasted verify tail; on these prompts the best DFly2-KV setting is W=1 (code, long) or W=3 (reason), never W=7. DFlash-2 remains 1.2–1.7x faster at its best adaptive width. The acceptance gap at `long` is content/hard-context, not a step>=1 handoff defect.
- **Owner gate:** deploy the new binary explicitly (the service is back up on the installed one); consider `--draft-max 1|3` for DFly2-KV. No default flip. Kernel-kb record: `records/2026-12-02_dfly2kv-shallow-sel-adaptive_attempt01.md`.

## L-089 · DFly2-KV shortlist head: accept Q5_K / Q6_K (raw-copy artifacts)

- **Date:** 2026-12-02
- **Context:** the Stage-C `draft_lm_head` GEMV is `ko.mmv_l` -> `mmv_l_q4` with `ko.n = 1`, head rows = K >= 512 and K = D = 2304 (9 x 256), so `fmt 4` takes `mmv7_q5_q6_dot4` (spec word 8 = `t.fmt`) exactly like the L-038 target-head arm; the loader gate was the only thing forcing Q4_K. The GPU profile measured 32K fitting Infinity Cache (650 -> 58.3 us/slot; Stage C -72.1 %) and Q5_K -> Q4_K requantization as the acceptance loss, so the head must be usable verbatim from `output.weight`.
- **Change:** (1) `dspark.rs` `dfly2kv_lm_head_block` maps Q4_K/Q5_K/Q6_K to 144/176/210 B per 256-dim block; `dfly2kv_validate_lm_head` accepts fmt 3/4/5 and checks `row_bytes == D/256*block`, replacing the Q4_K-only type/stride gate; the load message prints the actual type and MiB. (2) `build_draft_lm_head.py` gains `--raw-copy`: selects the same hot-vocab ids and copies `output.weight` rows verbatim (Q4_K/Q5_K/Q6_K; filename `draft-lm-head-{32k,64k}-{TYPE}.gguf`), with `verify()` parameterized by weight type and asserting the written weight bytes equal the copied source rows. (3) unit test now covers the Q5_K block size, the Q8_0 rejection and the real 32K Q5_K artifact (row_bytes 1584, fmt 4).
- **Verification (CPU-only, no GPU run):** `cargo test --release -p bespoke-cherry-inkling2 --lib` **59/59 PASS**, including `draft_lm_head_shapes_and_vocab_map` against the real `/mnt/dura/models/inkling2/draft-lm-head-32k-Q5_K.gguf` (52,035,840 B = 49.625 MiB); `cargo build --release -p cherry-inkling2-vulkan` clean, 0 warnings. `build_draft_lm_head.py --raw-copy --k 32768 --out-dir /tmp/...` reproduced `draft-lm-head-32k-Q5_K.gguf` byte-identically (sha256 `684ecb12...b48e`, weight 51,904,512 B, 0 requant error) to hy4flash's artifact.
- **Next:** GPU gate (deferred): load the Q5_K head, `spec-check --widths 0,1,3,7` 0 mismatches + acceptance/KL A/B vs the Q4_K head, then the Stage-C/Infinity-Cache timing check.

## L-090 · DFly2-KV L3-hot shortlist head: 32K frequency-pruned Q5_K raw copy; Stage C 643.6 -> 58.7 us/call

- **Date:** 2026-12-02
- **Context:** L-089 unlocked verbatim Q5_K/Q6_K heads but deferred their GPU gate. The L3-hot head must be the frequency-ranked 32K id shortlist copied row-for-row from the target `output.weight` (Q5_K, 1584 B/row), not the earlier Q5_K -> Q4_K requantized artifact: requantization was the measured acceptance loss, and 32K x 2304 rows stay inside Infinity Cache while the full 200,058-row head streams 316 MB of DRAM per call. `draft_lm_head_map` (registered in `build.rs`) rewrites each slot's 32 shortlist indices to real token ids after `topk` and before `dfly2kv_sample`; `topk`'s stage-0 push guarantees `0 <= j < K`, so a bad index surfaces as a candidate/logit mismatch instead of being clamped.
- **Artifact:** `build_draft_lm_head.py --raw-copy --k 32768` -> `/mnt/dura/models/inkling2/draft-lm-head-32k-Q5_K.gguf`, 52,035,840 B (49.625 MiB; weight 51,904,512 B = 32768 x 1584, 0 requant error, sha256 `684ecb12...b48e`). Loaded by `serve --draft-lm-head` or `CHERRY_DRAFT_LM_HEAD` (flag wins); `spec-check` takes both. DFly2-KV drafter footprint 179 -> 229 MiB.
- **GPU gate (`kvarn_hi` + v3t QSA + `--ram-kv`, production kernels `CHERRY_MMQ=1 CHERRY_ATTN_PF_F16=6 CHERRY_GU_BSOA=1 CHERRY_RESERVE_MIB=384`, `spec-check --steps 128 --widths 0,1,3,7`):** 24/24 cells PASS, **0 mismatches**, greedy streams bit-identical to W=0. Matrix: prompts code 444 / reason 210 / long 300 / chat 2791 x DFly2-KV Q8_0 / DFly2-KV IQ4_NL / DFlash-2 IQ4_NL x adaptive W 0/1. The head exists only on the DFly2-KV lanes; DFlash-2 is the unmodified control.
- **Stage C (`AUX_PROF=1`, prompt 300, W=7, 528 calls over 128 steps):** full `output.weight` head **2.655 ms/step = 643.6 us/call** (whole-step 24.358 ms); 32K Q5_K head **0.242 ms/step = 58.7 us/call** (22.070 ms; `draft_lm_head_map` 0.009 ms/step). **-90.9 % per call**, whole-step -9.4 %.
- **End-to-end (adaptive W, `--draft-max 7`, tok/s, freq vs full):** code **75.9 / 65.6**, reason **95.5 / 79.5**, long **74.2 / 61.5**, chat2500 **76.0 / 63.7**; mean **80.4 / 67.6 tok/s (+19.0 %)**. At fixed W=1 the head cost is hidden by other per-step work (78.5 vs 78.9 code), so the win grows with W. Acceptance is unchanged within 1-2 pp at W=1 (code 56.1 vs 58.0 %, reason 67.5 vs 69.7 %, long 49.4 both, chat 58.0 both): the 32K shortlist costs little quality and buys +17-20 % at W=7.
- **Caveats:** the two `AUX_PROF=1` prompt-300 W=7 probe runs (freq and full) each recorded 1 mismatching position identically, so it is a profiling-mode near-tie, not the head; the 24 clean runs above are the gate. The 32K id list is corpus-frequency derived, so out-of-distribution text can miss the shortlist more often; a miss still yields a valid (mask-token) draft, only acceptance would drop. Not measured.
- **Gate B (final zero-regression gate, this build, same env, `--chunk 64` all-position forward):** `short.ref.f32` KL mean **0.003506**, top-1 **98.34 %**, 0 non-finite (181 positions; NLL 1.2287 -> 1.2262), equal to the L-076/L-086 value. `cargo test --release -p bespoke-cherry-inkling2 --lib` **59/59 PASS**; `cargo build --release -p cherry-inkling2-vulkan` clean.
- **4096-token prefill:** this session does not reproduce the 1.63-1.65 s absolute (best 2.49 s, typical 2.5-2.8 s over `--chunk 512`/`1024`, plain/`--pipe`, QSA with VRAM or host KV, tiled and real-text inputs), but the pre-change `2fa5c05` binary measures the same 2.69-3.62 s under identical conditions and the per-kernel `AUX_PROF` totals match within 1 % (`gemm_down` 439.9 vs 439.8 ms, `attn_pf` 301.1 vs 300.4 ms, `q` 112.3 vs 113.6 ms; sclk 2.46-2.59 GHz, 303 W cap). The DFly2-KV/head work therefore causes **no prefill regression**; the missing absolute is machine state and should be re-measured on a quiet boot before being treated as a gate.
- **Owner gate:** deploy the DFly2-KV bundle with `--draft-lm-head /mnt/dura/models/inkling2/draft-lm-head-32k-Q5_K.gguf`; the live service keeps DFlash-2 IQ4_NL-dyn-lite (unchanged).

## L-091 · CHERRY_SPEC_B4 red-team fixes + Gate C: 4-slot batched verify loses to plain n=4

- **Date:** 2026-12-03
- **Context:** hy4flash red-teamed the `CHERRY_SPEC_B4` R1+B2+R3 diff. R1 (per-slot conv rewind row), B2 (`b4_plain_frow` final-microbatch rule) and R3 (`b4_verify_state` split of absolute `frow` vs per-run `keep`) passed; one regression and two cleanups were ordered before Gate C.
- **Change:** (1) the committed-pass note is gated on `spec_batch() >= 2 && any(spec_batched && spec)`, so a solo DFly2-KV slot under `B4=1` still reaches `spec_note_pass_batch(nrows, last_rows)` instead of `spec_note_pass_dlen` (no stale `Engine.spec.frow`). (2) `b4_verify_state` drops the `row0 % 8 == 0` assert: `CHERRY_ADAPTIVE_W` shrinks early-slot weigh widths, so later slot offsets are not 8-aligned; only `row0 <= 24` is required. (3) `flush_batched_rewinds` retires `sp.rewind` only after `spec_flush_rewind_for` returns `Ok` (a failed flush is retried next tick); the now-test-only `b4_pending_rewinds` helper and its unit test are deleted. (4) Gate C exposed a fourth defect the red team could not see: the solver's legacy solo attach ran first under `B4=1`, so the first-admitted slot got `a.spec=true` without `spec_batched`, the tick bookkeeping's B4 branch then called `spec_off()` on it (no `spec_batched` sibling) leaving `a.spec` set with no Engine mirror, and batched attach skipped it (`!a.spec`) - it drafted 0 and gated the whole batch. Fix: legacy solo attach is skipped when `spec_batch() >= 2`; batched attach admits any non-empty active set (the batched round already supports `rds.len() == 1`); bookkeeping keeps the solo keep/drop rule when no `spec_batched` slot exists instead of unconditionally `spec_off()`.
- **Verification (CPU):** `cargo test --release -p bespoke-cherry-inkling2 --lib` **59/59 PASS**; `cargo test --release -p cherry-inkling2-vulkan` **2/2 PASS**; `cargo build --release -p cherry-inkling2-vulkan` clean, 0 warnings.
- **Gate C (RX 6900 XT, `--ram-kv`, KVarN recipe `kvarn6..4`, v3t QSA, DFly2-KV Q4_K + 32K Q5_K head, `--draft-max 7`, `CHERRY_ADAPTIVE_W=0.60 CHERRY_QSA_K=1024 CHERRY_MMQ=1 CHERRY_ATTN_PF_F16=6 CHERRY_GU_BSOA=1 CHERRY_RESERVE_MIB=384`, `--slots 4 --ctx 262144`): 4 concurrent 128-token requests, identical coding/reasoning/explanation/summary prompts, fresh server per arm.

| Arm | T | wall | aggregate tok/s | draft acc | streams tok/s |
|---|---|---|---|---|---|
| `CHERRY_SPEC_B4=1` | 0.7 | 5.99 s | **85.5** | 172/300 (57.3 %) | 38.7 / 62.4 / 26.9 / 21.4 |
| `CHERRY_SPEC_B4=1` | 0.0 | 5.87 s | **87.2** | 173/287 (60.3 %) | 38.6 / 61.2 / 27.7 / 21.8 |
| `CHERRY_SPEC_B4=0` | 0.7 | 3.87 s | **132.2** | 0/0 (plain) | 33.3 / 33.1 / 33.1 / 33.1 |
| `CHERRY_SPEC_B4=0` | 0.0 | 3.80 s | **134.8** | 0/0 (plain) | 33.7 / 33.9 / 33.7 / 33.7 |

  - Solo under `B4=1` is now correct: 128 tok in 1.57 s = 81.4 tok/s, drafted 65 / accepted 43 - identical draft counts to the `B4=0` solo control; no stale-frow or detach messages.
  - All 4 slots attach in the concurrent arm (`batched speculation attached slot 0..3`); 4/4 HTTP 200 and 4/4 coherent in every cell, no repetition loop, no `[serve] ... failed` line.
  - 0 amdgpu faults (`journalctl -k --since`), VRAM peak 15,933 MiB / 16,368 MiB, `:8088` restored (`/health ok`).
- **Findings:** batched 4-slot verify is **-35 % aggregate** vs plain `n=4` at 128-token generations despite 57-60 % acceptance. Two streams gain (reasoning 61-62 vs 33; coding 39 vs 33) but explanation/summary lose (27/21 vs 33) and the wall is gated by the slowest slot: each combined round waits for the widest drafted slot, and the n = Σ(1+W_i) <= 32 verify is compute-bound at W=7, so accepted tokens per unit of verify work are below plain decode. The owner's `CHERRY_ADAPTIVE_W=0.60` prunes per-slot tails but does not cap the SUM across slots. This is a tuning/roofline problem, not a correctness one.
- **Owner gate:** leave `CHERRY_SPEC_B4=0` as the default (README unchanged in behaviour). Next attempt: cap the combined verify at ~8-16 rows by choosing per-slot W from the remaining row budget (W=1-3 total), then re-run this exact Gate C table; the L-090 result (DFly2-KV best at W=1-3) predicts the current fixed W=7 ceiling is the cause. Kernel-kb record: none (no kernel change).



## L-092 · DFly2-KV B1+B3+B4+B5+B6: explicit sel row, dense full-slot read, Stage C rotation, oracle window, dead-helper sweep

- **Date:** 2026-12-03
- **Context:** red-team of the DFly2-KV draft path (`scratch/dfly2kv_b1_b4_design.md`, `dfly2kv_b3_dense_l23_design.md`) with four revisions: a single ctl layout (`sel_row` + dense flag), one `NCTX` bound, a free-band dense fallback when the selection row is invalid, and an `h`-axis merge split. B1: `dfly2kv_attn` indexed `sel[frow]`, but `frow` is the tap row (`last_rows-1`, up to 2047) while `sel` has `QSA_ROWS = 32` rows and a multi-row prefill chunk writes no row at all - OOB read after long prefills and a stale list after any 2..15-row chunk. B4: Stage C ignored the target L22 ring's qkvr rotation. B5: the Python oracle's local window was one key wider than the kernels. B6: dead `df_wget`/`df_dot` mixed two weight layouts in one signature.
- **Change:**
  - B1: `Card.sel_row[res]` (`u32::MAX` = no valid row) + `Card.last_sel`; `RoundPlan.sel` mirrors the score/select gate; `note_sel_rows` records each run's last row (verify passes provisionally invalid until the accepted row is pinned by `spec_after_round` / `spec_round_commit`, `row0 + accepted`); invalidated on `reset_res`, `qsa_restore`, `qsa_disarm`, `spec_attach` and `Kv::truncate`. ctl word 8 carries it; `dfly2kv_attn` uses it instead of `frow` and forces `nsel = 0` when invalid (address pinned to sel row 0, never dereferenced).
  - B3: ctl word 9 bit 0 = dense full-slot round. `CHERRY_DFLY2KV_DENSE_GLOBAL` (off by default) = `1` up to 32768 tokens, `N` up to N; `dfly2kv_nctx_bound(kblk, qw, dense_chunks)` is now the single `NCTX` / `part` bound (0 dense chunks reproduces the old allocation). Free-band fallback: with an invalid sel row and `pos0 <= qw + 4*k_full + 31`, the round reads `[0, p0)` densely (bit-identical to the fully-selected sparse set below the fan-out budget) instead of dropping `[0, kme)` for a window-only draft.
  - `dfly2kv_merge`: one WG per (query head, draft row), grid `(24, 8, 1)`; the per-(row,h) fold and its ascending-c order are unchanged, so the split is bit-exact.
  - B4: `dfly2kv_corr` spec constant 8 `ROT` (bit 0 rotates the context K dot via a stage-B-identical FWHT of Q in `QH[128]`, bit 2 inverse-transforms the context V sum in `A_CTX`); the host forces `DSPLIT = 1` when `rot_swa & 4` (the V FWHT spans all 128 dims). `ROT == 0` specializes both branches away (+512 B static LDS).
  - B5: `dfly2kv_ref.py` local window `[p0+s-(WIN-1), p0+s)` (lines 324/358), matching the kernels' `dist < WIN` rule.
  - B6: deleted `df_wget`, `df_dot`, `df_rms`, `df_silu`, `df_clip_factor` from `dfly2kv.glsl`; fixed the stale `LAYER_IDX 37/39/7` comment (real ids 17/3/19); header comments updated (`dfly2kv.glsl`, `dfly2kv_attn.comp`, `dspark.rs`). `README` documents the new knob.
- **Verification (CPU):** `cargo build --release -p cherry-inkling2-vulkan` clean (glslc compiled every shader; 0 warnings). `cargo test -p bespoke-cherry-inkling2 --lib` **64/64 PASS**, including new `dspark::dfly2kv_cpu_tests::dense_chunk_bound_and_free_band_policy` and `engine::sel_row_tests` (plain/verify/unwritten/overlap cases); compile-time assert keeps `QSA_ROWS == DF_QSA_ROWS == 32`. `python3 engine/tools/dfly2kv_ref.py --synthetic --quick` **OK** (ctx 0/7/8191/8192, ids printed).
- **Findings:** not yet measured on card. The free-band fallback removes B1's round-0 quality loss without extra `part`; dense above the band remains opt-in and is ALU-bound per the B3 design model.
- **Owner gate:** run `spec-check --widths 0,1,3,7` with dense off/on at prompts 512/2048 (round 0 must not fault; W=0 stream identity) and the `swa=q6_0` ROT path; then the B3 depth A/B (≤3.1K must be equal, >3.1K is the signal) and the `--ram-kv` PCIe check.
