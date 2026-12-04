# Parked blueprint — MoE cost-aware adaptive draft length `W` + AdaSD stopping (CHERRY)

Status: **PARKED**. Default off. No GPU, no `cargo`, no edits to `/home/vene/Projects/Bespoke-inkling/` during blueprinting. Sources: EVICT (arXiv 2605.00342), Cascade (2506.20675), AdaSD Gen-Only (2512.11280); repo `docs/WORKPLAN.md:211-212`, `docs/research/2026-11-28-cherry-rdna2-inkling2-survey.md:140-183`, `docs/kb/speculative-decoding.md:27-70`.

## 0. Invariants (non-negotiable)

1. Only the **number of drafts generated/verified per round** changes. Target verify, greedy compare, sampled `spec_accept`, bonus draw, KV sealing, conv rewind and `spec_after_round` stay byte-for-byte the same. Losslessness is structural, not statistical.
2. `CHERRY_SPEC_ADAPT` unset/`0` reproduces today's path exactly (`w_eff = sp.w`).
3. Only the non-KVarN pool: `Engine::spec_attach` already refuses KVarN (`engine/src/engine.rs:3375-3379`); do not relax that.
4. Drafting more tokens than verified is harmless: the chain scratch (`state`, `prev`, `dids_dev`) is re-initialised every round by prep mode 0/4 (`engine/src/dspark.rs:500-509`); the drafter never writes the target's conv state. Discarding trailing drafts needs no new rollback.
5. Reserve KV at the configured cap `w` as today (`src/serve.rs:379-392`), even when `w_eff < w`; unused reservation is conservative, not a correctness change.

## 1. Per-draft-step confidence with no new GPU kernel

`topk` already computes the exact sorted top-32 `(id, value)` for every draft step into `dids_val` scratch (`engine/src/dspark.rs:271,292-293`; `engine/shaders/topk.comp:12-19,101-123`). Today only ids are copied to readback (`dspark.rs:593-595`; `engine.rs:3576`). Minimal extension:

- Add `pub dvals: Slice` to `Draft` (`dspark.rs:59-104`), allocate `rb.alloc(g, DBLOCK * TOPK * 4)` next to `dids` (`dspark.rs:271`). One extra **copy** in record group 7: `rec.copy(g, &self.dids_val, &self.dvals, DBLOCK * TOPK * 4)`. No shader change, no extra queue wait, no extra fence — the existing `gpu::wait` covers it. Incremental traffic is 896 B/round at W=7 (or read only `w*TOPK` values = 128 B/step).
- In `Engine::spec_draft` (`engine.rs:3511-3579`) read `dvals` after the fence; add `spec_draft_round_conf(anchor, pos0, w) -> Result<(Vec<u32>, Vec<DraftConf>)>` where `DraftConf { p_raw: f32, h: f32 }`. Keep `spec_draft_round` (`engine.rs:3457`) as a wrapper that discards `DraftConf`, so `spec-check` (`src/main.rs:781`) and existing callers need no signature change.
- For each verified step `j` (1-based) with top-32 logits `l[0..32]` already soft-capped by the existing head path:
  - `T = max(temperature, 1.0)` for sampled rounds, `T = 1.0` for greedy (greedy uses argmax; `T` only defines the confidence scale).
  - `q_k = exp((l[k] - l[0]) / T) / Σ_k exp((l[k] - l[0]) / T)` over `k < 32`, `p_raw = q_0`.
  - `h = -Σ_k q_k * ln(q_k)` (truncated-top-32 entropy, bounded by `ln 32 = 3.466`) — this is the AdaSD signal, computed on the host from bytes already read back.
- Calibration, because our top-1 gate is over-confident (`p=0.70 -> accepted 0.49-0.62`, L-122; `docs/kb/speculative-decoding.md:68-69`): host-side EWMA `κ`, init `0.7`, `β = 0.1`, update once per round from accepted steps only:
  `κ ← clip((1-β)*κ + β*(accepted / Σ_{j<=accepted} p_raw_j), 0.3, 1.0)`; skip update when `accepted == 0`. Effective acceptance estimate `p_j = clip(κ * p_raw_j, 0, 1)`.
- AdaSD rejected-token entropy: `H_rej` EWMA (`β = 0.1`, init `+∞` so the gate is inert until first rejection), updated with `h` at the first rejected draft index `accepted + 1` (`accepted < w_eff`). No target-logit readback is needed — this uses the drafter's own already-read values.

## 2. Exact stopping rule against the profiled MoE verify curve

Cost table `C(n)` in ms for a verify batch of `n = 1 + drafts` rows (plan figures; n=1..4 profiled, n=8 from WORKPLAN, n=5..7 linear interpolation **[INFERENCE]**, recalibrate with `CHERRY_SERVE_TIME=1` before enabling W>3):

| n | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| C(n) ms | 14 | 19 | 24 | 28 | 32 | 35 | 37 | 40 |

- Value of one plain decode token `τ = C(1) = 14 ms`. Marginal draft cost `d = 0.3 ms` (WORKLOG: draft +0.30 ms/token; L-019b measured verify n=2 22.06 / n=4 24.96 / n=8 31.94 ms — use that table instead of the plan table once A/B confirms it).
- For draft step `j`: cumulative acceptance `Ā_j = Π_{i=1..j} p_i`; marginal verify cost `ΔC_j = C(j+2) - C(j+1)`; utility
  `U_j = Ā_j * τ / (ΔC_j + d)`.
- Stop **before adding draft `j`** when either `U_j < θ` (EVICT/Cascade; `θ` = `CHERRY_SPEC_ADAPT`) **or** `h_j > H_rej` (AdaSD Gen-Only). `w_eff = max(1, j-1)`, capped by `sp.w`, remaining token room (`room-1`) and `draft_ctx` headroom.
- Worked example with `p=0.62`: `U_1 = 0.62*14/5.3 = 1.64`, `U_2 = 0.384*14/5.3 = 1.01`, `U_3 = 0.238*14/5.3 = 0.63` → `W=2`, verify `n=3` (24 ms) instead of `n=4` (28 ms); survey's directly measured `n=4 -> n=2` saving is 2.9 ms (L-019b).
- `θ` is dimensionless; `θ = 1.0` is the paper-default break-even, `<1` is aggressive, `>1` conservative. Parse once in `serve::worker`: absent / `0` / parse-failure (with a warning) ⇒ off.

## 3. Minimal call-site changes

- `engine/tools` / shaders: none except the extra readback slice.
- `engine/src/engine.rs`: new conf-returning draft variant; `DraftConf` type; no change to `Spec` (`engine.rs:719-730`), `spec_after_round`, `spec_note_pass`, or `dcache` (still keyed by cap `w`).
- `src/serve.rs`: add `adapt_kappa`, `adapt_h_rej`, `adapt_last_conf` to `Active` (`serve.rs:17-37`), reset on attach/detach. In `spec_round` (`serve.rs:757-850`): call conf variant, compute `w_eff`, build `rows` with `w_eff` drafts, verify once, run the existing accept loop, then update `κ` / `H_rej` from `cands` + `adapt_last_conf`, and call `spec_after_round(w_eff + 1, accepted)`. Timing counters (`serve.rs:391-402`) count `w_eff+1` rows for honest A/B.
- `src/main.rs`: `spec-check` (`main.rs:765-813`) keeps fixed `w` when the env is off; when on, log an effective-W histogram plus accepted/drafted per width. Adaptive mode must still produce the same emitted token stream as W=0.
- Warmup already compiles every width bucket (`serve.rs:236-251`); no new bucket needed.

## 4. A/B and adoption gate (default stays off)

1. `spec-check` widths `0,1,2,3,4,7`, greedy and seeded sampled, adapt off vs `θ ∈ {0.8, 1.0, 1.2}`: require 0 mismatches and max `|dlogit| = 0.00e0` against W=0.
2. `spec-mt` long + deep131072, all six scripted turns (`main.rs:1145-1239`), adapt on: 0 mismatches, hot/snapshot resumes unaffected; repeat with `AUX_NO_REPLAY=1`.
3. `CHERRY_SERVE_TIME=1` per-width round timings: replace interpolated `C(5..7)` with measured values; verify tok/s gain before flipping any default.
4. Only after all gates pass, record the toggle, calibration constants and measured effects in `engine/LOG.md`, `docs/WORKPLAN.md` and `docs/kb/speculative-decoding.md` (repo ground rule 4), with owner sign-off. Until then this file is documentation only.
