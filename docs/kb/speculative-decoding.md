# Speculative decoding

## MTP drafter + batched verify
- **Mechanism:** the model's own MTP layer drafts k tokens; one graph-captured multi-row step verifies them
  (`step_multi2`); rollback restores recurrent state for rejected rows.
- **Verdict:** ADOPTED (L-007 drafter, L-009 graph-captured verify, L-016 end to end, L-026 serving).
- **Pitfall:** a verify step that isn't graph-captured is launch-bound (L-008). Hybrid models (GDN recurrent state) need
  exact rollback: see model-layers.md (GDN commit).

## Adaptive candidate length (SpecDec++)
- **Mechanism (arXiv 2405.19715):** Augment the draft model with a trained acceptance prediction head. The head predicts
  the conditional acceptance probability of each candidate token. Stop speculating when the cumulative rejection
  probability exceeds a threshold. Theoretically grounded: formalizes candidate length selection as a Markov Decision
  Process, proves optimal policy is a threshold policy.
- **Training:** Weighted BCE (addresses class imbalance — most tokens accepted) + token mixing (randomly mix target
  and draft tokens to increase sparse training signal). Head is a small linear projection on draft hidden states.
- **Results:** 2.04x on Alpaca (7.2% over baseline SD), 2.26x on GSM8K (9.4%), 2.23x on HumanEval (11.1%).
  Llama-2-chat 7B & 70B.
- **Advantage over SV:** No companion model overhead. Prediction head is tiny. Works at all batch sizes (SV is best
  at 32-80). Plug-and-play with any SD implementation.
- **For Bespoke:** Could add prediction head to MTP draft. Training requires collecting accept/reject labels from
  MTP speculation rounds. MTP acceptance dynamics may differ from standard SD (higher alignment), so head needs
  MTP-specific training.
- **Status:** CANDIDATE. Requires dflash/dspine separate draft model for full applicability, or adaptation to MTP.
- **Source:** arXiv 2405.19715 (Huang et al., 2024, COLM 2025). Code: github.com/Kaffaljidhmah2/SpecDec_pp.

## Adaptive generation threshold (AdaSD Gen-Only)
- **Mechanism (arXiv 2512.11280):** Entropy-based adaptive stopping for candidate token generation. Stop generating
  when the draft token's entropy exceeds a threshold. Threshold = mean entropy of previously rejected tokens.
  Updates dynamically during inference. No training, no model changes, no hyperparameters.
- **Key distinction:** Gen-Only variant keeps exact verification (lossless). Verify-Only variant relaxes
  acceptance via JS distance (causes < 2% accuracy degradation — skip this part).
- **Results:** Gen-Only achieves 17-42% speedup over Vanilla SD while maintaining accuracy. No training
  needed. Works with off-the-shelf models.
- **For Bespoke:** Zero-cost, lossless addition to MTP speculation. The entropy threshold adapts automatically.
  Applies to MTP draft head (entropy of draft token distribution). No changes to verify logic.
- **Status:** CANDIDATE. Zero-cost first step — try before SpecDec++ (which needs training).
- **Source:** arXiv 2512.11280 (2025). No code released (Hugging Face implementation).
- **Caveats:** MMLU shows limited speedup (short outputs). Qwen 2.5 can over-generate candidates. The
  full AdaSD (with Verify-Only) trades accuracy for speed — skip Verify-Only for quality-critical serving.

## Margin-based lossy verification (AdaptiveSpec)

- **Mechanism (arXiv 2609.02897):** Two training-free adaptations to EAGLE-3 speculative decoding.
  (1) Margin-based lossy verification: promote a mismatched draft token when the ratio of target's
  probability on the drafted token to its top-1 probability exceeds threshold κ. No training, no
  lookahead window, no trained module. (2) Dynamic draft tree shaping: adjust draft tree depth/width/
  node count per step based on Draft Confidence Score (DCS = draft top-1 probability × rolling
  acceptance rate). Genuinely contracts/expands compute.
- **Results:** 17-56% speedup over EAGLE-3. 93-109% accuracy recovery. Dynamic-only (lossless):
  +21.4% speedup, 100% accuracy. Combined: +38% average, 98% accuracy recovery.
- **Advantage over AdaSD Verify-Only:** Simpler (one ratio, one threshold vs JS distance). Better
  accuracy recovery (93-109% vs < 2% degradation). Training-free.
- **For Bespoke:** The margin rule is transferable to MTP verification: promote a mismatched token
  when target's probability on it is close to top-1. Training-free. The dynamic tree shaping
  doesn't apply (MTP uses linear chains, not trees).
- **Status:** CANDIDATE. Zero-cost first step alongside AdaSD Gen-Only.
- **Source:** arXiv 2609.02897 (Urbán et al., 2026). Implemented on SGLang.
- **Caveats:** EAGLE-3 specific (tree drafting). Margin threshold κ needs per-model tuning.
  Training-free but not parameter-free (κ, d divisor).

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