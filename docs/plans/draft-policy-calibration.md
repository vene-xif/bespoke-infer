# Draft-policy calibration: method

2026-11-18. A standalone plan (not yet on the WORKPLAN) for finding the fastest exact draft policy for sampled decode,
and for proving it. It replaces the "auto-calibration" sketch in [draft-policy.md](draft-policy.md), which keeps the
code reading and the list of levers.

**The question.** Which combination of draft-policy settings minimizes sampled decode time per token on VENE, across
the depths we serve (8k-256k) and across kinds of text, without changing the output distribution?

**Why a method at all.** Decode is level with Strata at 8k and 6-10 % behind at 32k-128k (gate g11, LOG L-209). The
candidate settings are many (16 levers, several continuous), single runs drift 5-10 % on VENE, and sampled text
differs between settings, so naive one-at-a-time A/Bs would be slow and could easily mistake noise for a win.

---

## 0. Ground rules

1. **Exactness is never a tuning variable.** Every setting must leave the output distributed exactly as the target's
   sampler. Speculative sampling with acceptance min(1, p/q) and a residual draw from max(0, p − q) is exact for any
   draft distribution q ([Leviathan et al. 2023](https://arxiv.org/abs/2211.17192); [Chen et al. 2023](https://arxiv.org/abs/2302.01318)).
   Argmax drafts are the point-mass case of the same rule. Lossy rules (typical acceptance, relaxed acceptance) are out
   of scope.
2. **p is the sampler's final distribution, not the raw softmax:** after penalties, top-k, top-p and temperature,
   renormalized. Using the raw softmax accepts tokens the sampler can never emit (Strata's note on llama.cpp #29924,
   `include/strata/core/spec_prob.hpp`). Ours already uses the final list (`sampler::dist_cands`, `server.rs`).
3. **The metric** is sampled decode ms/token = total decode time ÷ tokens emitted, per (depth, prompt). It is a ratio
   of sums, never a mean of per-window ratios, which would overweight short windows.
4. **The baseline** (today's default) runs in every experiment as a reference arm, so every result is a difference
   measured under the same conditions.

## 1. Factors

**Control factors** (what we choose). Code references: ours `sdk/serve/src/server.rs` (sampled loop),
`cores/vene-flashnext-cuda/src/main.rs` (`draft_topk`); Strata `src/core/mtp.cpp` (`MtpDrafter::draft`),
`include/strata/core/coupled_draft.hpp`, `src/kernels/cuda/sampler.cu`.

| # | Factor | Type | Levels | Changes the drafted tokens? |
|---|---|---|---|---|
| A | Draft style | categorical | sampled + min(1, p/q) (ours) · argmax + exact match (Strata default) · Gumbel-coupled (Strata opt-in, new for us) | yes |
| B | Draft temperature (q only) | continuous | 0.7-1.3 | yes (sampled style only) |
| C | Drafter candidate list size | discrete | 8 / 20 / 32 | yes (sampled style only) |
| D | Confidence measure for stopping | categorical | top-1 of 32 candidates · full softmax over the draft vocabulary (Strata) | no |
| E | Stop signal | categorical | top-1 confidence · entropy | no |
| F | Stop threshold, per draft position | continuous | 0.4-0.9 each | no |
| G | Threshold by depth | continuous | split depth + second value | no |
| H | Propose-last | 2-level | on / off | no |
| I | Cut before the first draft | 2-level | on / off | no |
| J | Stop rule | categorical | per-draft cut · joint-probability ≥ θ · expected-gain vs marginal cost | no |
| K | Max drafts | discrete | 2-7 | no |
| L | Prompt-lookup drafts | 2-level | off / on (per-round choice, built) | yes |

**Noise factors** (what the policy must be good under):

| Factor | Levels | Why |
|---|---|---|
| Depth | 8k, 32k, 128k, 256k | verify-row cost and acceptance both shift with depth; our gap grows with it |
| Content | code, prose | acceptance differs strongly between kinds of text |

**Replication:** seeds and distinct prompts within each (depth, content) cell.

**Two kinds of factors, two kinds of evaluation.** Factors that do not change the drafted tokens (D-K) can be evaluated
**offline by replay** from one logging run (§3). Factors that change the drafted tokens (A, B, C, L) need **real runs**,
screened analytically first (§4) and then measured (§5).

## 2. Engine work (before any measurement)

1. **Exactness tests** (unit, no GPU): for each draft style, sample many draws from synthetic p / q pairs (including
   disjoint supports, point masses, ties) through the actual acceptance + residual code, and check the output histogram
   against p (chi-square, fixed seed). Gumbel coupling additionally needs the target's sampler to draw by Gumbel-max with
   the same keys (seed, position, token id): exact, but a different realized text.
   *Why:* a speedup from a subtly wrong acceptance rule would look like a real win and silently change quality.
2. **Calibration log** (extends `BESPOKE_SPEC_CALIB`):
   - per round: depth, content tag, arm, window width, draft time, verify time, GPU idle, tokens emitted;
   - per draft position: both confidence measures, entropy, the drafted token, the accept bit (up to the first
     rejection), and the top-32 of both p (target, final sampler list) and q (drafter), plus each list's residual mass
     outside its top 32.
   - Buffered in memory, written at the end of the request.
   *Why:* the replay (§3) and analytic screening (§4) need exactly these; writing during decode would perturb timing.
3. **Max-length mode** (`BESPOKE_SPEC_CALIB_MAX=1`): always draft K = 7 (verify windows hold 8 rows), log everything,
   emit the normal exact output.
4. **N-arm in-run A/B** (generalizes `BESPOKE_AB`): `BESPOKE_AB_ARMS="name:VAR=v,…;name2:…"`, arms switched per block
   of rounds, block order randomized per request (seeded), per-arm graphs as today.
5. **New levers:** draft temperature (B), list size (C), full-softmax confidence (D), entropy signal (E), per-position
   thresholds (F), expected-gain stopping (J), Gumbel-coupled drafts (A).

## 3. Offline replay of stop policies (factors D-K)

**Why it is valid.** (i) The acceptance of draft j does not depend on any draft after it, so a logged max-length window
tells exactly what a shorter window would have accepted: min(L, first rejection) drafts, plus the bonus token. (ii)
Because every exact policy emits text distributed as the target's, the distribution of contexts the drafter sees is
the same under every policy; per-window averages from one policy are therefore unbiased for any other stop policy with
the same draft style. (iii) The optimal stop rule is a threshold on the rejection probability
([SpecDec++](https://arxiv.org/abs/2405.19715)), so a threshold search covers the right policy family.

**Cost model.** Window time as a function of width and depth: fitted from the logged rounds (draft time per step,
verify time per width), checked against fixed-width measurements (`BESPOKE_SPEC_T_CYCLE`, as L-202). Rejected rows
cost their full verify time plus rollback; the log measures it.

**Steps.**
1. Log max-length windows: each depth × content cell, 8+ prompts, the default draft style.
2. Replay every policy in the D-K space (thresholds in 0.05 steps, per-position, by depth, H / I / K, the three stop
   rules) → predicted ms/token per (depth, content).
3. **Validate the replay before trusting it:** replay today's default and compare with its measured ms/token from the
   reference arm of real runs. Agreement within the A/A noise floor (§6) is required; otherwise fix the cost model.
4. Output: the best stop policy per draft style, and its predicted gain per cell.

**Caveat handled:** max-length mode drafts more than any policy, which could change draft-time measurements (more MTP
steps in flight). The cost model takes draft time per step from the log, so it does not assume the max-length round time.

## 4. Analytic screening of draft styles (factors A-C)

**Why.** For one draft position, the expected acceptance of a draft from q under min(1, p/q) is exactly Σ min(p, q) =
1 − TV(p, q) ([derivation](https://ki-seki.github.io/posts/251226-spec-decoding); Leviathan et al. §3). For argmax
drafts it is p(argmax q). For Gumbel coupling it can be computed by Monte Carlo over the shared noise. All of them need
only the logged top-32 lists of p and q, re-tempered or re-truncated as each setting would.

**Steps.**
1. From the §3 logs, compute expected first-position acceptance for each style × temperature × list size on every
   logged position.
2. For later positions (which depend on the earlier draft), estimate by chaining: position j's acceptance conditional
   on the logged prefix — an approximation, labelled as such.
3. Shortlist: settings within the noise floor of the best on every depth × content cell, plus Strata's default as a
   reference.

**Bound on the error.** The logged residual mass outside each top-32 bounds what the truncation can hide; if it
exceeds 1 % anywhere, widen the logged list.

## 5. Real-run design for the shortlist

**Why not Taguchi's L18 directly.** L18 estimates main effects only and gives no protection against main effects being
biased by two-factor interactions ([Jones & Nachtsheim](https://cours.polymtl.ca/mth6301/WEB-mth8301/D/Jones-Definitive_Screening_Designs.pdf));
our factors interact (B and C have no effect under argmax drafts). Treating conditional factors as independent
columns would produce misleading effects.

**Design.**
1. **Nested:** draft style (A) is the top-level factor; each style carries only its own factors.
2. **Continuous factors within the sampled style (B, C):** a definitive screening design — 2k + 1 runs for k factors,
   main effects orthogonal to two-factor interactions and quadratic effects, curvature visible
   ([JMP](https://www.jmp.com/support/help/en/16.1/jmp/definitive-screening-designs.shtml)). With only two continuous
   factors here, a 3 × 3 full factorial (9 runs) is equally cheap and simpler — use it unless more continuous factors
   survive screening.
3. **Categorical extras (L):** crossed with the above (factor 2).
4. **Each arm uses its own best stop policy** from §3, so styles are compared at their own optimum.
5. **Robust design without extra cost:** every run covers all depths (the gate's depth sequence) and both content
   types, so each arm is measured across the whole outer array — Taguchi's inner × outer idea
   ([Penn State STAT 503](https://online.stat.psu.edu/stat503/lesson/12)), crossed for free.

**Running it — racing.** Arms run as an N-arm in-run A/B (§2.4), block by block over (depth × content × prompt). After
each block, a Friedman rank test across arms; arms clearly worse are dropped and their rounds go to the survivors
(F-race / [irace](https://cran.r-universe.dev/irace/doc/manual.html)). *Why:* the same certainty in a fraction of the
GPU time; ranks per block are robust to VENE's between-block drift.

## 6. Noise control and statistics

1. **A/A test first:** the default against itself as two arms, across all cells. Gives the noise floor (between-arm
   difference distribution) and the variance needed for sample sizes. Also run logging-on vs logging-off as an A/A to
   prove the logging does not move timing.
2. **Sample size from the A/A variance:** windows per arm per cell so that a 2 % ms/token difference is detected at
   95 % confidence; if a cell needs more than one request's windows, more prompts per cell.
3. **Warm-up excluded:** the first ~50 windows of a process run slower (graph captures, lazy loads; LOG L-188) — the
   startup warm-up absorbs them; additionally discard each request's first 16 windows from the statistics.
4. **Interleaving, randomization, common random numbers:** arms alternate in blocks within one process (same thermal
   and clock state); block order randomized; the same prompts and seeds for every arm.
5. **Autocorrelation:** consecutive windows share text and cache state, so they are not independent samples. The
   statistical unit is the (prompt, arm) block total; confidence intervals by bootstrap over prompts.
6. **Variance reduction (CUPED-style):** adjust each arm's ms/token by a covariate that predicts it but is not affected
   by the arm — the default drafter's top-1 confidence on the same text positions, computed for every arm
   (cheap) ([Statsig](https://statsig.com/perspectives/cuped-reducing-variance-results)). *Why:* text predictability
   dominates per-window variance; removing it can halve the windows needed.
7. **Report mean and spread separately**, not Taguchi's combined signal-to-noise ratio, which hides whether the mean or
   the variability moved ([Quality America](https://qualityamerica.com/LSS-Knowledge-Center/regression/taguchi_ratios.php)):
   mean ms/token per cell, the across-cell mean, and the worst cell.
8. **Multiple comparisons:** the racing's Friedman post-hoc tests (Holm-corrected) decide drops; the final adoption is
   one pre-registered comparison (winner vs default).
9. **Environment guard:** a 1 Hz `nvidia-smi` log (clock, power, throttle reasons) beside every run, as `depth.sh`
   does; blocks with throttle anomalies or another GPU process are discarded and re-run. Runs only when the owner's own
   use of VENE is idle.

## 7. Decision and confirmation

1. **Pre-registered decision rule:** adopt the winner only if (a) its across-cell mean ms/token beats the default with
   a 95 % bootstrap interval excluding zero, (b) no cell is worse by more than the noise floor, and (c) the exactness
   tests pass.
2. **Confirmation run:** winner vs default, fresh prompts not used in calibration (held-out), in-run.
3. **Gate:** the standard head-to-head vs Strata (sampled, 8k-256k, ≥ 2 reps).
4. **Refinement (optional):** if the winner sits at the edge of a continuous range, extend the range and fit a
   quadratic response surface around it.

## 8. Reproducibility and upkeep

- Every run records commit, config, arm definitions, seeds, prompts; logs under `/mnt/barbara/bespoke/sim/calib/`.
- `tools/spec_calib.py` (replay + analytic screening + statistics) is committed with tests on synthetic logs.
- **Re-calibrate** when the drafter, the verify kernels or the sampling parameters change materially; the replay makes
  that a single logging run plus minutes of CPU.

## 9. Order and cost

| Step | GPU time | Output |
|---|---|---|
| §2 engine work + exactness tests | builds only | levers, logging, N-arm A/B |
| A/A tests (§6.1) | ~1 h | noise floor, sample sizes |
| Logging runs (§3.1) | ~2-3 h | logs for every cell |
| Replay + analytic screening (§3, §4) | CPU, minutes | best stop policies, shortlist |
| Racing over the shortlist (§5) | ~3-6 h | winner |
| Confirmation + gate (§7) | ~3 h | adoption decision |

## 10. Known limits

- The analytic style screening is exact only for the first draft position; later positions are approximate — hence
  real runs for the shortlist.
- The replay assumes window cost depends on width and depth only; expert-cache misses make it vary per window. The
  cost model uses logged per-window times, and §3.3 checks predictions against measurements.
- Strata's pipelined drafting (`chain_live_` in `MtpDrafter`) changes the cost side, not the policy; it is a separate
  investigation (draft-policy.md, lever 14).
