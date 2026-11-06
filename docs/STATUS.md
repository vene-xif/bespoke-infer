# STATUS

> Live state of Bespoke development (DESIGN §9a). Updated and pushed at every meaningful step. History lives in git
> and in module LOG.md files; this file shows only the current state.

**Updated:** 2026-11-06

## Now

Design interview finished. M0 plan written (`docs/M0-PLAN.md`). Starting step 1: Rust workspace + oracle (reference reader, fidelity metrics).

## Latest numbers

None yet.

## Next step

M0 step 1: workspace skeleton, `cargo deny`, reference reader for the published Flash-Next sets, KL / top-1 / p99 / EAR / ΔNLL metrics verified against the published candidate logits.

## Requests to the owner

- Re-baseline Strata 0.1.56 on the official model (`gsq-iq3s` pack): W1–W5 + KL run (owner agreed to run it).
- ~~Reference-logit search~~ done: report on cherry `/mnt/off/30-work/2026-11_kld-reference-datasets/`, folded into DESIGN §5.1 and M0-PLAN §3.

## Decisions changed on evidence (for review)

None.
