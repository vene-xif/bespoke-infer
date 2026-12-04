# Diagnostic report: 100k–131k prefill ring timeout and 32k spec-decode collapse

Date 2026-11-28. Diagnostic only: no source edits, no commits. GPU: CHERRY gfx1030 RX 6900 XT `03:00.0`,
`:8088` service stopped for profiling and restarted at the end. Binary: `/mnt/dura/inkling/bin/cherry-inkling2-vulkan`
(built 17:40, contains L-021c QSA NaN fixes). Env for all profile runs:
`CHERRY_KV='full=q6_0:q6_0,q6_0:q6_0,q6_0:q6_0,q5_0:q4_0,q5_0:q5_0,q5_0:q4_0,q5_0:q4_0,q4_1:q4_0;swa=bf16:bf16'`
(p0), `CHERRY_TUNE_DIR=$HOME/.cache/cherry-inkling2`; spec runs add `CHERRY_QSA=.../v3t.bin`,
`CHERRY_RAM_KV=1 CHERRY_RESERVE_MIB=384`, Intuit drafter.

## Part 1 — prefill wedge: measurements

Reproduced the wedge offline, with the **exact same shape `serve` uses**:

| run | rows/chunk | depth | result |
|---|---|---|---|
| `forward --chunk 1024 --last-only --pipe` | 1024 | 32768 | OK, 44.07 s; `attn_pf` 10.76 s / 1536 dispatches |
| same | 1024 | 49152 | OK, 72.82 s; `attn_pf` 22.43 s / 2304 dispatches |
| same | 1024 | 57344 | **TDR**: `ring comp_1.2.0 timeout`, device lost, ~85 s in |
| same | 1024 | 65536 | **TDR**: `ring comp_1.1.1 timeout`, device lost, ~100 s in |
| same, `CHERRY_KV=compact` (KVarN, grid.z split) | 1024 | 65536 | **TDR** too (`comp_1.1.1`) |
| same, `AUX_NO_ATTN_PF=1` (attn3 fallback) | 1024 | 65536 | GPUVM **page fault** (attn3 path is invalid at n=1024), not usable as an A/B |
| same, `AUX_SKIP=attn` / `moe` / `proj` | 1024 | 65536 | all three **complete** (65.4 / 62.6 / 90.1 s) |
| `forward --chunk 512 --last-only --pipe` | 512 | 32768 | OK, 53.87 s; `attn_pf` 13.08 s / 3072 dispatches |
| known prior gate | 512 | 131072 | OK, 310–339 s, 0 device losses |

Exact code path (all line numbers on the working tree):

* `bespoke-infer/cores/cherry-inkling2-vulkan/src/serve.rs:445` sets `pf_cap = NMAX` when no decode rows;
  `NMAX = 1024` (`engine/src/engine.rs:94`). `:456–468` plans `PF_CHUNKS=4` chunks of up to 1024 rows per tick.
  `forward --chunk 512` and `spec-check` use **512** rows — only half of live `serve`'s prefill batch.
* `engine/src/engine.rs:2066–2075`: `attn_pf` grid.z is `attn_chunk(...).1` **only when `sp[0] >= 12` (KVarN)**;
  every block-32 recipe (including p0's q6_0/q5_0/q4_0 slots) dispatches `grid.z = 1`.
* `engine/shaders/attn_pf.comp:13` documents this: "Block formats dispatch grid.z = 1";
  `:112–113` then runs `for (kb = kb_lo; kb < kb_hi; kb += KB)` where block formats have
  `kb_lo = klo = 0`, `kb_hi = khi = pos_last + 1` — one workgroup scans the **entire** context,
  with 49 row tiles × 8 KV heads = 392 workgroups per layer dispatch.
* `engine/src/engine.rs:2426–2430`: the replay-cache key only buckets `grid.z` for KVarN (`pfz`), so a
  block-format split also needs a replay-key change.

Interpretation (evidence + bound): the wedge is a compute-job timeout in the unsplit, depth-scaling
prefill scan at **1024 rows/chunk**; the threshold lies between 48k and 56k. Cutting any one of the
three large stage families (attention / MoE / projections) removes the timeout; halving the batch to
512 rows (as `forward` and `spec-check` do) makes 131k clean. The unsplit KVarN A/B shows that simply
enabling the existing grid.z split is **not sufficient by itself with 1024 rows** — the tail/partial
budget of a 1024-row pass is also at its limit (`PART_BYTES` is exactly consumed at n=1024, nch=5).

## Part 2 — spec decode at 300 vs 32k (AUX_PROF + wall clock)

`spec-check --widths 0,3 --steps 64`, p0 + `--qsa v3t` + `--ram-kv`, Intuit drafter, AUX_PROF=1.
`dump_prof` divides GPU nanoseconds by **64 emitted tokens**, not by spec rounds, so the tables below
are converted to ms/round using the printed accept-length histograms (33 rounds at 300, 32 at 32k).
The draft command buffer is recorded with `Rec::new(..., false)` / `begin(..., false)`
(`engine/src/engine.rs:3750–3751`), therefore **DSpark kernels are absent from AUX_PROF**; the
"wall − GPU" column is the draft pass + host sync/readback + master-side work.

| metric | W=0 @300 | W=3 @300 | W=0 @32k | W=3 @32k |
|---|---|---|---|---|
| wall ms/token | 16.70 | 19.10 | 19.70 | 23.40 |
| tok/s | 59.9 | 52.3 | 50.8 | 42.7 |
| rounds / 64 tokens | 64 | 33 | 64 | 32 |
| wall ms/round | 16.70 | 37.04 | 19.70 | **46.80** |
| profiled GPU ms/round (verify CB) | 13.66 | 27.79 | 16.98 | **36.71** |
| wall − GPU ms/round | 3.04 | 9.25 | 2.72 | 10.09 |

Per-round attribution of the 300→32k W=3 delta (+8.92 GPU ms/round, +9.76 wall ms/round):

| kernel family | W=3 @300 ms/round | W=3 @32k ms/round | delta |
|---|---|---|---|
| `attn_qsa` (gather; absent at 300 due to L-021b short dense bypass) | 0 | **7.95** | **+7.95** |
| qsa chain (`qsa_q/q/sel/merge`) | 0 | 0.71 | +0.71 |
| `moe_gate_up` | 6.84 | 6.61 | −0.23 |
| `moe_down` | 4.09 | 4.15 | +0.06 |
| `head` | 2.59 | 2.65 | +0.06 |
| `conv` | 2.50 | 2.37 | −0.13 |
| `o` / `q` | 1.91 / 1.77 | 2.17 / 1.84 | +0.26 / +0.07 |
| `router` | 1.07 | 1.36 | +0.29 |
| `attn3` (SWA only at 32k) | 1.29 | 1.03 | −0.26 |
| `qsa_k`, `k`, `v`, others | — | — | ≈ +0.3 |

So **~97 % of the depth regression is the QSA gather chain**, overwhelmingly `attn_qsa` itself.
The wall-vs-GPU gap (DSpark + host) is ~9–10 ms/round at *both* depths, i.e. it is a constant tax,
not the cause of the depth collapse. Offline greedy acceptance is 31 % @300 and 35 % @32k
(short of live's 78 %), but per-token wall time (23.4 ms = 42.7 tok/s) reproduces live 41–44 tok/s.

90k result (`/tmp/spec90k.log`, prompt 90000, same recipe):

| metric | W=0 @90k | W=3 @90k |
|---|---|---|
| wall ms/token | 19.80 | 19.90 |
| tok/s | 50.5 | 50.1 |
| rounds / 64 tokens | 64 | 26 |
| wall ms/round | 19.80 | 49.0 |
| profiled GPU ms/round | 17.21 | 37.16 |
| wall − GPU ms/round | 2.59 | 11.8 |
| `attn_qsa` ms/round | 6.44 | 8.48 |
| acceptance | — | 38/78 = 48.7 %, 0 mismatches, max \|dlogit\| 0.46 |

GPU work per spec round is **flat from 32k to 90k** (36.7 → 37.2 ms), and `attn_qsa` stays at
8–8.5 ms/round. 90k only looks faster per token because its greedy acceptance is 49 %
(3.46 tokens/round) vs 35 % at 32k (2 tokens/round). At 32k, plain decode is 19.7 ms/token and a
spec round is 46.8 ms: speculation pays off only above **2.4 accepted tokens/round** (≈80 % at W=3).
Live's 41–44 tok/s with 21/27 accepted is consistent with a ~70–80 ms live round, i.e. the same GPU
QSA bottleneck plus ~25–30 ms/round of serving-layer cost not present in the offline harness
(`CHERRY_SERVE_TIME=1` tick accounting is the next step to split that residue; it was not run here).

DSpark stage-split A/B at 32k (`CHERRY_DRAFT_FROM=0 CHERRY_DRAFT_TO=3|4|5|6|8`,
`--widths 3 --steps 64`; all arms except TO=8 have 64 zero-acceptance rounds, so ms/step = ms/round):

| draft groups recorded | wall ms/round | delta |
|---|---|---|
| 0–2 (rewind, prep, layer-0 qkv) | 35.0 | baseline |
| 0–3 (+ layer-0 norm/rope + **`dspark_attn` full scan**) | 36.3 | **+1.3 ms** |
| 0–4 (+ layer-0 output/FFN) | 37.0 | +0.7 ms |
| 0–5 (+ layers 1–2, incl. their SWA `dspark_attn`) | 37.0 | +0.0 ms |
| 0–7 full drafter (valid drafts, 31 rounds) | 41.5 | +4.5 vs TO=6 |

`dspark_attn` is already split over 256-key chunks (`dspark.rs:525–531`, `nch_full` from
`engine.rs:3728`, shader loop at `shaders/dspark_attn.comp:38–44`) and costs only **~1.3 ms/round at
32k**. It is explicitly **exonerated**: it is invisible to AUX_PROF because `spec_draft` records the
draft CB with profiling off (`engine.rs:3750–3751`), and the stage-split A/B puts its full-context
cost at ≤1.3 ms/round, not the missing 30 ms.

## Fix blueprints

### Part 1 — prefill wedge

**F1 (immediate, boring, safe): cap `serve` prefill chunks at 512 rows.**
`src/serve.rs:445` currently sets `pf_cap = NMAX` (1024) when no decode rows, and `:456–468` submits
four such chunks per tick. Change `pf_cap` to `.min(512)` (new `PF_CHUNK=512` constant, keep
`prefill_with_decode` as-is) so the live path uses exactly the shape already proven clean at 131k
(`forward --chunk 512`, 0 device losses). Cost: measured 32k prefill 53.9 s vs 44.1 s (+22 %), i.e.
131k ≈ 340–400 s instead of a dead GPU. Also restores the operating point assumed by the KVarN
tail/seal clamp (`engine.rs:362–374` reserves `128 + 512` rows) and by `PART_BYTES` (`engine.rs:141`).

**F2 (structural, needs gates): enable `grid.z` key-split for block-32 formats too.**
`engine.rs:2071–2075` has `let gz = if sp[0] >= 12 { chunk count } else { 1 }`; make it unconditional
and remove the `bool ksplit = kvn_fmt(KQ)` gate at `shaders/attn_pf.comp:110`, using `ck/nch` for
every format. Each z writes its own partial slot (`attn_pf.comp:207–221`), already folded by
`attn_merge`; for full visits with `window = 0` every row has `lo = klo = 0`, so the z windows are
exactly merge's chunk ranges. Add `gz` to the replay key **for all formats** (`engine.rs:2426–2430`,
currently only KVarN's `pfz`). Bound: n=1024 → `nch=5`, `ck≈26k`, 5×12.845 MB = 64.2 MB < 64 MiB
partial budget; n=512 → `nch=10`, `ck≈13k`. Do not ship F2 without F1 and the full prefill oracle:
the compact KVarN A/B shows that a grid.z split alone does not survive 1024 rows at 64k.

### Part 2 — deep spec decode

**F3 (main win): one `attn_qsa` gather per verify round (union of the 4 rows), not 4 gathers.**
At 32k, `attn_qsa` burns **7.95 ms/round** (81 % of the GPU delta) because the grid is
`(qattn=8, 8, n=4)` (`engine.rs:2109`, `qattn` from `engine.rs:2000`) and every row repeats the
same q8/bf16 pool gather. Rows 0–3 are contiguous and the forced local window covers all four, so
build one `sel[]` union (row 0's list plus the local window), dispatch `(qattn, 8, 1)`, and compute
per-row softmax with row-specific causal/sel masks. Roofline: 256 workgroups × ≤3104 keys × 128 dims
× ~2 B ≈ 200 MB/round → ~0.4 ms at 500 GB/s; measured 7.95 ms is ~20× off, i.e. duplicate-latency
bound. Target ~2 ms/round (4×). Also run `qsa_q/score/sel` once (another ~0.5 ms/round) rather than
4×. Combined GPU: 36.7 → **~30.5 ms/round**; wall ≈ **40.5 ms/round** (same ~10 ms host tax).
Projected speed: at live 3.34 tokens/round (78 % acceptance) **~82 tok/s at 32k and 131k**;
at offline 2 tokens/round ~49 tok/s. Exactness gate: `spec-check` widths 0,3 at 300/2040/2060/32k/90k
must stay 0 mismatches / 0.00e0 (the 32k arm currently reports 27 mismatches / 7.06 max dlogit on
the unmodified binary — fix/normalise that first), plus `spec-mt` deep131072 and the L-021c NaN gates.

**F4 (cheaper, smaller win): share row-0 `sel[]` for verify rows 1–3**, keep per-row q and causal
mask. Saves only the ~0.5 ms/round qsa chain; insufficient alone, and needs the same bit-exact gate.

**F5 (host tax, phase 2): remove the draft→host→tick round-trip.** After the draft CB
(`engine.rs:3747–3779`) the host does `d.dids.read` over PCIe, `ctl.write`, then builds the verify
tick. Fuse the draft ids into a BAR-resident verify tick (device-side read) or pipeline the next
draft with the current verify on a second queue/fence. Budget: 2–5 ms/round → wall 36–38 ms/round,
i.e. **~88–93 tok/s** with F3 at 78 % acceptance. Higher risk: ordering and rewind semantics
(`spec_rewind`, `spec_after_round`) must stay exact.

**F6 (diagnostic follow-up, not a fix): measure the live-only ~25–30 ms/round** with
`CHERRY_SERVE_TIME=1` (per-tick GPU vs wall) on a 32k prompt; offline AUX_PROF cannot see the
serving worker's sampling/checkpoint/host-pool costs.
