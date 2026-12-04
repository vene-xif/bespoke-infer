# Stage 14 (`L-014`): DSpark Speculation on Prefix-Cached & Multi-Turn Conversations + Checkpoint Eviction Fix

## Objective
Fix the major production usability gap where DSpark speculative decoding only attaches on fresh conversations (`reused == 0`), making multi-turn and prefix-cached chats fall back to plain decode (~75–80 tok/s instead of ~92–95 tok/s). Also fix the Stage 13 checkpoint/state-slot starvation edge case under multi-agent churn.

## Ground Rules
- Last-known-good (LKG) snapshot is saved at `/mnt/dura/inkling/lkg-L013/` and git tag `lkg-L013`. Do NOT modify `/mnt/dura/inkling/lkg-L013/`.
- Always build and test with `--release`, pinning `CHERRY_KV=balanced CHERRY_KV_TAIL=0 CHERRY_TUNE_DIR=/home/vene/.cache/cherry-inkling2 CHERRY_RESERVE_MIB=768`.
- Preserve exact `1088` KV pages (with drafter) and the `768 MiB` desktop VRAM reserve.
- Keep `spec-check` bit-identical (`0 mismatches`, `max |dlogit| 0.00e0`).
- Stop `inkling2_bespoke` cleanly before running standalone GPU tests/benchmarks (to avoid VRAM contention with the running server), and restart it cleanly after `deploy/install.sh` once all gates pass.
- Do NOT yield while waiting on background jobs — wait for them to finish or run synchronously.

## Part A: DSpark Speculation Across Multi-Turn & Prefix-Cached Conversations

1. **Inspect `dspark.rs`, `engine.rs`, and `serve.rs`** to understand exactly what state DSpark maintains:
   - Drafter 1-layer linear KV (`dctx = 131072`, `272 MiB` VRAM, ~2.1 KB/tok) and `4 MiB` RNN/SWA rings, plus `dspark_pos` / anchor hidden state.
   - How `spec_attach`, `spec_off`, `run_cands_spec`, and `spec_round` manage drafter positions and reset state.

2. **Implement Persistent & Checkpointable Drafter State**:
   - **Fast Path (Same-Sequence Continuation, 0 ms overhead)**:
     - Track which sequence (`spec_seq: Option<usize>`) and token position (`spec_pos: usize`) the drafter's VRAM state currently corresponds to.
     - When a new turn arrives on the same sequence with `reused == spec_pos` (or `reused <= dctx` and the drafter already holds `seq`'s state up to `reused` with no other sequence having overwritten the drafter), **keep the drafter state hot in VRAM** instead of resetting/disabling speculation!
     - Handle the common case where Turn 1 ends at `P` (including assistant response tokens) and Turn 2's prompt starts with `0..P` + new user tokens `P..P+N`: ensure the drafter has ingested the last committed assistant token(s) cleanly so `spec_pos == reused`, then prefill `P..P+N` with `spec = 1` and decode Turn 2 with `W=3` speculation!
   - **Multi-Turn / Multi-Agent / Fork Path (Host RAM Drafter Snapshot)**:
     - When switching the drafter away from a sequence (or at turn end / checkpoint), allow snapshotting the drafter's active state to host RAM: `4 MiB` rings + `0..pos` slice of the 1-layer linear KV (`~2.1 KB/tok`, e.g., `~17 MiB` at 8k tokens, `~68 MiB` at 32k tokens — fast ~1–5 ms DMA, bounded by a sensible host RAM cap, e.g. LRU of recent sequences).
     - When a previously-speculated sequence (or a fork from its checkpoint) resumes with `reused == snap.pos`, restore its drafter snapshot into VRAM and re-attach speculation seamlessly!
   - **Graceful Fallback**:
     - If a request has images, or `prompt.len() >= dctx`, or multiple active jobs are concurrently decoding (`active.len() > 1`), or `reused > 0` has no matching drafter state/snapshot, gracefully decode plain (no panic, no corruption).
     - If a concurrent second job arrives mid-generation while a solo job is speculating, cleanly detach speculation (saving drafter snapshot if appropriate) and continue plain batched decode without corrupting logits.

3. **Verify Bit-Exactness & Acceptance Rate**:
   - Add a **multi-turn speculation correctness gate** (in `spec-check` or a dedicated subtest): simulate Turn 1 (prefill + decode), Turn 2 (prefix-reused continuation + decode), Turn 2b (forked branch from Turn 1 + decode), and interleaved Turn A → Turn B → Turn A (drafter snapshot/restore). Assert:
     - **0 mismatches** (`max |dlogit| 0.00e0`, bit-identical greedy stream vs `W=0` plain decode on every turn!).
     - High acceptance rate (`> 50%`) on Turn 2 and Turn 2b, proving the drafter state is genuinely aligned and not stale/corrupted!
   - Verify live over `:8088` with a 3-turn conversation + interleaved 2-conversation test: confirm core logs show `draft_n > 0, draft_acc > 0` and **~85–95 tok/s** on **Turn 1, Turn 2, AND Turn 3** (with `reused > 0`)!

## Part B: Checkpoint vs. State-Slot Starvation Fix (`L-011`/`L-013` Edge Case)
- In `kv.rs` / `serve.rs`, prevent intermediate checkpoints from starving the 32-slot host state pool during multi-agent churn:
  - When `evict_one` needs a state slot for `detach_slot` or `park`, evict the oldest *intermediate* checkpoint (keeping each sequence's latest checkpoint if possible) **before** dropping an idle sequence.
  - Verify via `park-check` / `state-check` + a multi-agent storm test that sequences detach/park cleanly instead of getting dropped due to checkpoint starvation.

## Part C: Full Gates, Logging & Deploy
- Run G1 (`selftest` + vision 6/6), G3 (`multi-check`, `decode-check` ×2), G4 (`state-check`, `park-check`), `spec-check --widths 0,3` (including multi-turn test), `cargo test -p bespoke-sdk-serve`.
- Log `L-014` in `bespoke-infer/cores/cherry-inkling2-vulkan/engine/LOG.md`.
- Commit cleanly on `inkling/aux`, run `deploy/install.sh`, restart `inkling2_bespoke`, and verify live multi-turn speculation (`Turn 1 -> Turn 2 -> Turn 3` all speculating at ~85–95 tok/s) + `tools/e2e_stress.py` quick check.
- Return a concise final report with exact numbers.
