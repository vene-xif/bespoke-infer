# Read-Only Audit (Zero GPU): Eliminate `serve.rs` ~13–14 ms/round Live 32k Snapshot Tax + Check 32k `spec-check` Mismatch Cause

## Strict Isolation Rules
- **DO NOT touch the GPU**, run `cargo`, run `git`, or edit ANY files inside `/home/vene/Projects/Bespoke-inkling/` (`omp-cc-worker` owns the GPU for `L-022`).
- Read `src/serve.rs`, `src/main.rs` (`Cmd::SpecCheck`), and `engine/src/kv.rs` **read-only**.
- Write ONLY one new ready-to-execute blueprint:
  `/home/vene/.gemini/antigravity-cli/brain/62ea1b39-9a60-45f1-93f4-e6fa902315a4/scratch/plan-serve-live-32k-tax-fix.md`

## Task 1: Audit `src/serve.rs` for the Live-Only ~13–25 ms/round 32k Spec Gap
- Read `src/serve.rs` around `spec_round`, `kv.checkpoint`, `drafter_snap`, `reserve_or_park`, and token emission/channel sends.
- Identify EVERY synchronous GPU→host copy, checkpoint, snapshot, or blocking operation that fires **per spec round** (or per token) at 32k in `serve.rs` that does NOT happen in offline `spec-check`.
- Design the exact minimal fix (e.g. taking `kv.checkpoint` / `drafter_snap` only at turn-end / idle-detach or at coarse intervals like every 256–512 tokens instead of every round, without breaking multi-turn prefix reuse, fork, or `e2e_stress.py` S1–S11!).
- Verify exact line numbers and estimate the exact ms/round saved at 32k.

## Task 2: Check `Cmd::SpecCheck` at 32k (Why 32k Had 27 Mismatches While 300 & 90k Had 0)
- Read `src/main.rs` around `Cmd::SpecCheck` and compare with `qsa_sel.comp`'s tie-breaking non-determinism (which `D-DET` fixes in `L-024`).
- Confirm whether the 32k `spec-check` mismatches are explained purely by `qsa_sel`'s tie-order non-determinism (or if `spec-check` has any QSA frontier/reset bug when looping over `--widths 0,3`!).

Return a concise summary of both findings with exact line numbers.
