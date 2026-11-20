# SD8 · QSA block scores (decode, ~0.04 ms per window)

**Measured.** T4 at 32k: qsa_score_r 222 µs vs Strata block_scores_rows_kernel 184 per window.

**Strata (source).** kernels/cuda/qsa_select.cu ~1060-1130 (`STRATA_QSA_ROWS`, in its sm_86 table): all ≤ 4 queries'
lane slices in registers for the whole kernel, every pooled key read once for all queries, the four heads' products
reduce-scattered with 9 shuffles, fixed grid (256 CTAs) striding over blocks with a CTA-uniform early exit; same bits as
its per-query kernel.

**Ours (source).** flashnext.cu `qsa_score_body` (~1455): one warp per block key per row (`qsa_score_r`: grid (nb_max/8,
t): each key read t times; 5 shuffles per head per key); `qsa_score_g` (D.S.W13 A3: one pass over the keys for all rows,
fixed grid, "bit-identical scores") exists but is opt-in (BESPOKE_QSA_G=1, flashnext.rs 3924) and was never gated.

**Steps.** 1. Gate qsa_score_g: bit-identical scores (dbench 384/384 at 32k), in-run A/B (make `qsa_g()` follow the arm).
2. If still behind: port block_scores_rows' register-resident queries and reduce-scatter into qsa_score_g.

**Gate.** Bit-identical scores; in-run A/B no worse.
