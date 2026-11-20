# Draft policy (sampled decode): what both engines do, the levers, and an auto-calibration

2026-11-18. Why: decode is level with Strata at 8k but +6 % at 32k and +10 % at 128k (gate g11). At equal window
width our verify windows cost what Strata's do (L-202), so the gap is how many drafts we propose and how many are
accepted. Every lever below is **exact** — the output distribution stays the target's — so they can be tuned freely
for speed.

## What the code does (read 2026-11-18)

**Ours** (`bespoke-infer/sdk/serve/src/server.rs`, sampled loop ~330-470; drafter `cores/vene-flashnext-cuda/src/main.rs`
`draft_topk`):
- The MTP head gives its top-32 candidates per draft step.
- **Draft token:** sampled from q = those candidates after the job's sampling chain (temperature, top-p, top-k;
  `sampler::dist_from_cands`), with its own seeded uniform.
- **Acceptance:** min(1, p(d) / q(d)); on a reject the next token is drawn from max(0, p − q).
- **Stop rule:** the confidence of a draft step is its top candidate's softmax over the 32 candidates (`1 / z`). Below
  `BESPOKE_SPEC_PMIN` (0.7) the draft is still proposed and drafting stops (propose-last, SD2b); at most 3 drafts.
- Existing levers: `BESPOKE_SPEC_PMIN`, `_PMIN_FIRST`, `_PLAST`, `_PMIN_DEEP` / `_PMIN_DEPTH`, `BESPOKE_SPEC_DRAFT=greedy`
  (argmax drafts), `BESPOKE_SPEC_RULE=cost|auto` + `_THETA` / `_DEPTH`, `BESPOKE_SPEC_STRATA` (its stop rule), the
  `k4` feature (4 drafts), prompt lookup (`BESPOKE_LOOKUP`), `BESPOKE_SPEC_CALIB=file` (logs each draft's
  confidence, accept bit, rows, round ms).
- In-run A/B: `BESPOKE_AB=N` alternates two arms every N rounds; arm 1 switches on named features
  (`bespoke_cpu::ab_feature`). Two arms, boolean features only.

**Strata** (`/mnt/chonker/projects/strata/src`):
- `core/mtp.cpp` `MtpDrafter::draft` (~1702): up to `max_drafts` steps in captured graphs; with `min_p` the chain stops
  on the drafter's top probability (the full softmax over the draft head's 106k subset, not top-32).
- **Default for sampled requests:** the drafter's argmax as the draft; the verifier accepts it only if the target's
  own sample for that row equals it (= probability p(d)); the bonus / replacement token is the target's sample.
- `STRATA_SPEC_PROB=1` (`include/strata/core/spec_prob.hpp`): draft sampled from q, accept min(1, p/q), residual
  max(0, p − q) — our default. Off by default in Strata.
- `STRATA_SPEC_COUPLED=1` (`coupled_draft.hpp`, `kernels/cuda/sampler.cu` ~799): the draft layer samples its draft
  with **the target's sampling chain and the target's random draw** for the row that will verify it; with
  `STRATA_SPEC_GUMBEL=1` the pick is Gumbel-max keyed on (seed, position, token id) — "support invariant": a token
  both lists contain gets the same noise in both, so when q ≈ p the draft equals the target's sample. Exact-match
  verification, exact output.
- Stop rule (L-167 port, `BESPOKE_SPEC_STRATA`): the first draft always; draft j only while draft j − 1 had top
  probability ≥ `--spec-min-p` (0.70); `--spec 4` → at most 3 drafts.

## The levers (the search space)

| Lever | Values | Exists? |
|---|---|---|
| Draft style | q-sampled + min(1, p/q) (ours) · argmax + exact match (Strata default) · Gumbel-coupled (Strata opt-in) | first two yes; coupled **new** |
| Confidence measure | top-1 over 32 candidates · full softmax over the draft vocabulary (Strata) | first yes |
| Stop threshold | 0.4-0.9 | yes |
| Threshold by depth | one value · two values split at a depth | yes (`_PMIN_DEEP`) |
| Propose-last | on / off | yes |
| Cut before the first draft | on / off (Strata: always draft once) | yes |
| Stop rule | per-draft cut · chain product ≥ θ (cost rule) | yes |
| Max drafts | 2 / 3 / 4 | 3 / 4 yes |

## Auto-calibration (counterfactual replay)

The stop-rule levers do not change *which* tokens are drafted, only *how many* of them are verified. So they can be
evaluated offline from one logging run instead of one A/B per setting:

1. **Log long windows.** Per draft style and depth (8k / 32k / 128k), one served run that always drafts the maximum
   (4) and logs, per round: depth, each draft's confidence (both measures), and the accept outcome up to the first
   rejection (`BESPOKE_SPEC_CALIB`, extended). Acceptance of draft j does not depend on drafts after it, so the log
   answers "what would a shorter window have accepted" exactly.
2. **Measure window cost per width.** Per depth, the verify + draft time for T = 1..5 (`BESPOKE_SPEC_T_CYCLE`, as
   L-202) — or fitted from the logged round times.
3. **Replay every stop policy** (thresholds 0.40-0.90 in 0.05 steps × by-depth splits × propose-last × first-cut ×
   max drafts × cost rule θ): for each logged round, the window length the policy would choose, the tokens it would
   gain (accepted prefix + 1), and its cost from step 2 → predicted ms/token per depth. A small tool,
   `tools/spec_calib.py`.
4. **Draft style** changes the drafted tokens, so each style gets its own log (step 1) and its own best stop policy;
   the styles are compared at their own optima.
5. **Validate** the predicted best combination in-run against today's default (multi-arm A/B, below), at 8k / 32k /
   128k, and adopt only on a measured win. Re-run the calibration whenever the drafter or the verify cost changes.

**Engine work for this:** extend `BESPOKE_SPEC_CALIB` (depth, both confidence measures, max-length mode
`BESPOKE_SPEC_CALIB_MAX=1`); generalize `BESPOKE_AB` to N arms with per-arm env presets (`BESPOKE_AB_ARMS=
"name:VAR=v,VAR=v;name2:…"`), so the validation compares several presets in one run; Gumbel-coupled drafts as a
third style (needs the target's sampler to use the same Gumbel draw — exact, but a different realized text).

## Presets to validate in-run (before the calibration exists, as a first look)

1. Today: q-sampled, cut 0.7, propose-last, max 3.
2. Strata default: argmax drafts, Strata's stop rule, max 3.
3. Argmax drafts with our cut 0.7 + propose-last.
4. q-sampled, cut 0.8 (fewer, safer drafts).
5. q-sampled, cut 0.6, max 4 (longer windows).
6. Cost rule θ 0.36 (stop on the chain's joint probability).

**Gate.** Sampled ms/token at 8k / 32k / 128k ≤ Strata's (g11: 10.96 / 10.75 / 11.34), validated in-run and in a gate;
output distribution exact by construction (unit test: acceptance rule against the sampler on synthetic p / q).
