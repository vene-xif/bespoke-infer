# STATUS

> Live state of Bespoke development (DESIGN §9a). Updated and pushed at every meaningful step. History lives in git
> and in module LOG.md files; this file shows only the current state.

**Updated:** 2026-11-06 22:10

## Now

Design interview finished. M0 plan written (`docs/M0-PLAN.md`). Step 1: Rust workspace + oracle. Oracle metrics done and verified. Tune / held-out split fixed (`bespoke-infer/oracle-sets/flash-next.json`). The full reference set + XeStrata candidates (~127 GB) are downloading to `vene:/mnt/chonker/bespoke-data/refs/flash-next` in the background.

## Latest numbers

- **Oracle (O2) verified:** `bespoke eval kl` matches the reference set's `compare.py` to ≤ 2.1e-12 per position, top-1 identical, 3.8× faster (9 short Flash-Next cases, XeStrata 3.05 bpw candidate: KL 0.1231, top-1 0.9011, EAR 0.9039, KL p99 2.15). LOG: `bespoke-infer/crates/oracle/LOG.md`.

## Next step

Finish step 1 (`cargo deny`, verify against the card's full-set numbers once downloaded), then step 2: CUDA toolchain on `vene`, pinned quant download, exllamav3 parity dumps (O3).

## Requests to the owner

- **Permission: build and run exllamav3 on `vene` as an offline measuring tool** (M0-PLAN O3: per-layer parity dumps on our exact quant). The harness's auto-mode check blocked `git clone` + `pip install -e` of `turboderp-org/exllamav3` as external code (2026-11-06). If you want it, add a Bash permission rule for it, or run `bespoke-infer/tools/setup_exl3.sh` on VENE yourself. Meanwhile O3 is replaced by our own slow Rust CPU reference of each module (ported from the transformers / exllamav3 sources, read only), which is weaker: it shares our reading of the model.

- Re-baseline Strata 0.1.56 on the official model (`gsq-iq3s` pack): W1–W5 + KL run (owner agreed to run it).
- ~~Reference-logit search~~ done: report on cherry `/mnt/off/30-work/2026-11_kld-reference-datasets/`, folded into DESIGN §5.1 and M0-PLAN §3.

## Decisions changed on evidence (for review)

None.
