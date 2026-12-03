# Read-Only Audit (Zero GPU): Audit EVERY `spec == 2` `chunk = 1` Matvec Call Site in `engine.rs`

## Strict Isolation Rules
- **DO NOT touch the GPU**, run `cargo`, run `git`, or edit ANY files inside `/home/vene/Projects/Bespoke-inkling/` (`omp-cc-worker` owns the GPU for `L-022`).
- Read `engine/src/engine.rs` around every occurrence of `spec == 2` and `chunk = if` **read-only**.
- Append your findings to `/home/vene/.gemini/antigravity-cli/brain/62ea1b39-9a60-45f1-93f4-e6fa902315a4/scratch/plan-fast-lm-head.md`.

## What to Check
1. List EVERY dense/projection matvec (`q`, `k`, `v`, `o`, `shared_expert`, `ctrl`, `router`, `head`) during `spec == 2` (`n=4` verify):
   - Which ones currently run `4 × nb=1` (`chunk = 1`) vs `1 × nb=4` (`mmv7`)?
   - Why was `chunk = if self.spec == 2 { 1 } else { 16 }` put there originally (`L-006` comment: greedy `spec-check` bit-identity `0.00e0` between `n=4` verify and `n=1` plain!)?
   - **CRITICAL CHECK:** If `head` (or other dense projections) switches from `4 × mmv6(nb=1)` to `1 × mmv7(nb=4)` during `spec == 2`:
     - Does `mmv7(nb=4)` produce **bit-identical** outputs to `mmv6(nb=1)` (same reduction order!), OR ~1e-6 FP32 ulp difference?
     - If `mmv7` differs by ~1e-6 ulp, how much total ms/round do we save across `head` + ALL other `chunk=1` dense matvecs (remember: in real serving & rejection sampling, 1e-6 ulp on `lm_head` is 100% lossless — and `spec-check` only checks greedy token equality + max `|dlogit|`, or we can even check if `mmv7` has identical K-reduction order to `mmv6`!).

Return a concise 5-line summary of total ms/round recoverable across `head` + any other `chunk=1` matvecs and whether `mmv7` vs `mmv6` is bit-identical or ~1e-6 ulp.
