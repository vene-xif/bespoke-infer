# Parallel Mission: Root-Cause KVarN+DSpark Deep-A3 Divergence (Read-Only Audit) + L-021 Stress Gate Check

## Strict Isolation Rules
- **DO NOT touch the GPU**, run `cargo`, run `git commit`/`git add`, or edit ANY files in `engine/` or `src/` (`omp-worker` is actively executing `L-020a4`).
- Read all engine/src/kernel-kb files **read-only**.
- Only write:
  1. `/home/vene/.gemini/antigravity-cli/brain/62ea1b39-9a60-45f1-93f4-e6fa902315a4/scratch/plan-fix-kvarn-spec-deep-a3.md` (new)
  2. Optional clean additions to `bespoke-infer/cores/cherry-inkling2-vulkan/tools/e2e_stress.py` (ONLY if a gap is found; verify with `python3 -m py_compile`).

## Task 1 (Highest Priority): Root-Cause KVarN + DSpark `spec-mt deep131072` Turn `A3` Divergence
Read (read-only):
- `bespoke-infer/kernel-kb/records/2026-11-28_spec-kvarn-verify-drift_attempt01.md`
- `bespoke-infer/cores/cherry-inkling2-vulkan/engine/src/engine.rs` around:
  - `seal_upto`, `sealed`, `kv_tail` ring indexing (`pos % tail_cap`), `checkpoint` / `restore` / `park` / `unpark` / `detach_slot` / `attach_slot`
  - `spec_attach`, `spec_draft`, `spec_after_round`, `spec_note_pass`, `spec_fix_len`
  - `run()` / `run_inner()` where `spec == 2` vs `spec == 0` writes to `kv_tail` and calls `seal_upto`
- `bespoke-infer/cores/cherry-inkling2-vulkan/src/main.rs` around `spec_mt` (how turns `A1`, `A2`, `A3`, `B1`, `B2`, `A4` work, and what exact operations happen right before `A3` diverges at pos 55!).

Analyze the **exact** code path of plain decode (`spec=0`) vs speculated decode (`spec=2`) across `A1 → A2 → A3` at `deep131072`:
1. Why did `bkv = bf16` make `spec-check` hit `0.00e0` AND `spec-mt long` PASS, yet `spec-mt deep131072` turn `A3` failed at pos 55?
2. Trace **exact `sealed[slot]` values, `kv_tail` ring contents, `bkv` contents, `DraftSnap` / KV restore state, and `kvarn_seal.comp` inputs** at the exact step where `A3` crosses a 128-token tile boundary!
   - Specifically check:
     - When `spec=2` verifies `W+1` tokens (say `n=4`) and accepts `k < W+1` tokens, did `kv_tail` get overwritten for the *rejected* positions `pos + k .. pos + W`, and does `seal_upto` or a subsequent `restore` / `spec_mt` turn read stale/wrong rows or seal at a different `committed` offset?
     - Does `seal_upto` synchronize `c.sealed` (BAR/host-visible buffer) properly with subsequent GPU reads in `attn3` (`vkCmdPipelineBarrier` / host-write visibility / `dcache` replay)?
     - Does `restore` / `unpark` / `fork` in `spec_mt` restore `c.sealed` and `kv_tail` cleanly when `len` is NOT a multiple of 128 vs when `spec_after_round` sealed a tile?
     - Is there a difference between `sealed` at `A3` start in plain vs spec (e.g., `A2` ended at a different `sealed` frontier in plain vs spec, OR `spec_after_round` sealed a tile whose tail rows were written by `spec=2` verify with rejected drafts)?
3. Write a surgical, concrete root-cause + fix + verification plan to `/home/vene/.gemini/antigravity-cli/brain/62ea1b39-9a60-45f1-93f4-e6fa902315a4/scratch/plan-fix-kvarn-spec-deep-a3.md` so we can unlock **KVarN + Intuit DSpark together** before `L-021`!

## Task 2: Audit `tools/e2e_stress.py` for `L-021` (`--qsa --ram-kv`) Coverage
Read `bespoke-infer/cores/cherry-inkling2-vulkan/tools/e2e_stress.py` (and `plan-stage21-default-qsa-ramkv-deploy.md`).
- Check whether the existing 54 checks already exercise interleaved multi-turn fork/detach/unpark/cold-attach under `--qsa --ram-kv` and check `/health` + `"speculation"` metadata.
- If anything critical for `L-021` is missing, add a clean opt-in test group (preserving the existing 54 checks untouched) and verify with `python3 -m py_compile`.

Return a concise summary of your exact `A3` root-cause hypothesis + proposed fix, and the `e2e_stress.py` audit result.
