# LOG: oracle

> Progress artifact (DESIGN §5.4a). Append-only.

## Summary of closed paths

None.

---

## L-001 · Rust oracle vs the reference set's compare.py

- **Date:** 2026-11-06
- **Change:** First implementation (`bespoke eval kl`): f64 log-softmax over the 248,077 valid ids, KL / top-1 / EAR /
  NLL per position, numpy-linear quantiles, rows in parallel with ordered aggregation.
- **Hypothesis:** matches `compare.py` to rounding of f64 summation order.
- **Setup:** `vene`, commit 7d7862b, reference `jyohukuchan/qwen38-flash-next-bf16-logits` vs its `candidate-xestrata`,
  the 9 short cases (3,135 positions).
- **Result:** max per-position KL difference 2.07e-12 (all cases), summary stats ≤ 1.6e-12, top-1 identical
  (0.9011164274322169). All-rows mean KL 0.12305534120393 vs compare.py 0.12305534120389. Wall time 4.8 s vs 18.1 s.
  New: EAR 0.90386 overall, KL p99 2.15.
- **Verdict:** ADOPTED
- **Why:** agreement far inside the 1e-10 tolerance; the difference is f64 summation order.
- **Reopen if:** a format with different semantics (top-k + tail) is added.
- **Commit:** 7d7862b
