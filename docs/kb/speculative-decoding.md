# Speculative decoding

## MTP drafter + batched verify
- **Mechanism:** the model's own MTP layer drafts k tokens; one graph-captured multi-row step verifies them
  (`step_multi2`); rollback restores recurrent state for rejected rows.
- **Verdict:** ADOPTED (L-007 drafter, L-009 graph-captured verify, L-016 end to end, L-026 serving).
- **Pitfall:** a verify step that isn't graph-captured is launch-bound (L-008). Hybrid models (GDN recurrent state) need
  exact rollback: see model-layers.md (GDN commit).

## Draft window: how many drafts per round
- **Per-draft confidence cut** (draft while the drafter's top probability ≥ p, up to k): ADOPTED, k = 4, p = 0.70
  (Strata's values; L-068).
- **Cost-model window** (keep drafting while the product of gate probabilities ≥ θ = (row + draft cost) / ms per
  token): OPT-IN (`BESPOKE_SPEC_RULE=cost|auto`). Looked like −1.4 ms per token at 32k on unseeded runs (L-122); on
  seeded same-text runs it's +0.3 ms per token at 32k and equal at 8k (L-123). Longer windows don't pay here.
- **Finding:** the drafter's top-32 gate probability is over-confident (p 0.70–0.95 → accepted 0.49–0.62; L-122). A
  calibrated map a(p) is the remaining lever for any window rule.
- **Finding:** acceptance tracks content, not context depth (L-119: 0.71 / 0.63 / 0.85 / 0.76 at 1k / 8k / 32k / 57k).

## Speculative sampling (temperature > 0)
- **Mechanism:** drafts drawn from the drafter's filtered q, accepted with min(1, p/q), rejections resampled from
  max(0, p − q): output distribution exactly the sampler's.
- **Verdict:** ADOPTED (L-036). With a counter-based RNG the generated text is identical across window rules / kernels
  for a fixed seed, which makes sampled A/Bs comparable (methodology.md).
- **Sampling candidates on the device** (top-32 per verified row instead of full logits to the host): ADOPTED (L-080).
- **Two-phase draft picks** (compute only the pick the caller reads): ADOPTED (L-077).

## Draft head (the drafter's vocabulary projection)
- **Pruned draft vocabulary:** REJECTED, neutral (L-054).
- **int4 head over Strata's 106k-token frequency subset:** CONFIG on VENE (L-086: greedy −2.1 % per token, sampled
  neutral to +2 %). A 40.5k-token head: neutral, config option only (L-120). Our own corpus was too narrow to build a
  subset (19.5k distinct tokens; tools/draft_vocab.py).

## Other drafters
- **Prompt lookup (suffix match) replacing MTP windows when expected to pay:** REJECTED (L-120): worse on W1 / W5.
- **Tree drafting:** not doing (verify windows are small; WORKPLAN "Not doing").

## Verify-side tricks
- **Verify attention batched over draft rows:** ADOPTED (L-083).
- **Rollback captured as a graph per (rows, kept):** no gain (L-112), kept.
- **Verify-pass expert capping:** not doing — it changes the target's output.

## Strata's draft rule (GGUF, L-167)
- **Mechanism (Strata src/core/mtp.cpp):** `--spec N` is the verify window (N rows = N − 1 drafts); the first draft is
  always proposed, draft j only while draft j − 1 had the draft layer's full-softmax p ≥ `--spec-min-p`; argmax drafts,
  verified by exact match against the seeded target sample. **Pitfall:** our old reading (4 drafts, first draft cut,
  each draft gated on its own p) and a draft p from a softmax over the top-32 logits only (overstates it).
- **Verdict:** OPT-IN (`BESPOKE_SPEC_STRATA`). Ported exactly, we still draft 2.2 per round at ~60 % vs Strata's ~1.5 at
  76 % (dec8k: 233 rounds, 23.0 ms per round): our draft layer is more confident than Strata's. Open: WORKPLAN A1.
