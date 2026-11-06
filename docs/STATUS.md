# STATUS

> Live state of Bespoke development (DESIGN §9a). Updated and pushed at every meaningful step. History lives in git
> and in module LOG.md files; this file shows only the current state.

**Updated:** 2026-11-06 23:00

## Now

Design interview finished. M0 plan written (`docs/M0-PLAN.md`). Steps 1–2: Rust workspace, oracle verified, `cargo deny` licence check in place, EXL3 CPU decoder + checkpoint loader verified. Tune / held-out split fixed (`bespoke-infer/oracle-sets/flash-next.json`). The full reference set + XeStrata candidates (~127 GB) are downloading to `vene:/mnt/chonker/bespoke-data/refs/flash-next` in the background.

## Latest numbers

- **EXL3 CPU reference decoder verified** (exl3 LOG L-001): the same tensors decoded from the 3.68 and 6.05 bpw quants agree at cosine 0.9999 (7 vs 8 bit dense) and 0.995 (3.5 vs 6 bit experts, half-integer path). Finding: the pinned quant is 7-bit dense / 3.5-bit experts, so dense reads are ~3.2 GB per token (M0-PLAN §2 corrected).
- **Oracle (O2) verified:** `bespoke eval kl` matches the reference set's `compare.py` to ≤ 2.1e-12 per position, top-1 identical, 3.8× faster (9 short Flash-Next cases, XeStrata 3.05 bpw candidate: KL 0.1231, top-1 0.9011, EAR 0.9039, KL p99 2.15). LOG: `bespoke-infer/crates/oracle/LOG.md`.

## Next step

CPU reference forward pass for Flash Next (hyper-connections, GDN, QSA, MoE, PLE, head) in Rust, run on `vene` against the published references on a short case. That validates our reading of the model end to end before any CUDA work. Then CUDA kernels against it.

## Requests to the owner

- **Permission: build and run exllamav3 on `vene` as an offline measuring tool** (M0-PLAN O3: per-layer parity dumps on our exact quant). The harness's auto-mode check blocked `git clone` + `pip install -e` of `turboderp-org/exllamav3` as external code (2026-11-06). If you want it, add a Bash permission rule for it, or run `bespoke-infer/tools/setup_exl3.sh` on VENE yourself. Meanwhile O3 is replaced by our own slow Rust CPU reference of each module (ported from the transformers / exllamav3 sources, read only), which is weaker: it shares our reading of the model.

- Re-baseline Strata 0.1.56 on the official model (`gsq-iq3s` pack): W1–W5 + KL run (owner agreed to run it).
- ~~Reference-logit search~~ done: report on cherry `/mnt/off/30-work/2026-11_kld-reference-datasets/`, folded into DESIGN §5.1 and M0-PLAN §3.

## Decisions changed on evidence (for review)

None.
