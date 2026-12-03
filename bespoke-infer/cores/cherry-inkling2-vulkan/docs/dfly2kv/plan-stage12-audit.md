# Stage 12 (`L-012`): Final Codebase Audit, Micro-Optimization Sweep & Polish Pass

## Objective
Audit the entire `bespoke-infer/cores/cherry-inkling2-vulkan` crate (Rust + GLSL shaders + `sdk/serve` integration points) for correctness edge cases, polish gaps, compiler warnings, resource leaks, and low-risk decode/serve micro-optimizations before the Stage 13 E2E production stress suite.

## Ground Rules
- Always build and test with `--release`.
- Pin `CHERRY_KV=balanced CHERRY_KV_TAIL=0 CHERRY_TUNE_DIR=/home/vene/.cache/cherry-inkling2 CHERRY_RESERVE_MIB=768` explicitly.
- Preserve exact `1088` KV pages (with drafter) / `1310` KV pages (no drafter) and the `768 MiB` desktop VRAM reserve.
- Keep `mmv7` / `mmv7_moe` default-ON unless an audit uncovers a real bug; never ship workarounds.
- Do NOT yield while waiting on background commands — run synchronously or wait for completion.

## Audit & Polish Checklist

### 1. Known Polish Items (`L-005`..`L-011`)
- **`logprobs` & `top_logprobs` handling**: Check how `serve.rs` and `bespoke-infer/sdk` populate token `logprobs` / `top_logprobs` (including under speculative decoding `W=3`, where multiple tokens are committed per step!). Fix any missing or misaligned logprob reporting, and verify with a live request.
- **Bare-prompt / chat-template edge cases**: Check handling of raw `/v1/completions` (if supported) or empty/system-only/bare prompts, stop sequences, and `max_tokens` boundaries.
- **Stream cancellation & client disconnect safety**: Audit `serve.rs` when a client drops an SSE stream mid-prefill or mid-decode. Ensure:
  - Active slot is released cleanly (no stuck slot or leaked VRAM/host pages).
  - Partial/aborted turn does not corrupt `Seq` token history, checkpoints, or prefix cache.
- **Live `n=2..4` batched decode throughput sanity check**: In `L-011`, live serve reported `14-15 tok/s` aggregate at `n=2..4`. Investigate why (was it prefill-dominated / HTTP client overhead / deep context, or is there an actual `serve.rs` scheduling/batching bottleneck?). Measure pure decode tok/s for `n=1, 2, 3, 4` at short context (`~1k`) and document or fix if there is a real bottleneck.

### 2. Codebase & Resource Audit (`cherry-inkling2-vulkan`)
- Run `cargo clippy --release -p cherry-inkling2-vulkan` (or `cargo check --release`) and clean up compiler warnings and dead code.
- Audit `engine.rs`, `kv.rs`, `park.rs`, `dspark.rs`, `vision.rs`, `serve.rs`, `gpu.rs`, `tune.rs` for:
  - Any `unwrap()`/`expect()` on untrusted HTTP/request inputs or OOM/pool-exhaustion paths in `serve.rs` that could panic the server instead of returning a clean error.
  - Any Vulkan buffer/descriptor/semaphore leaks or unbounded `Vec`/`HashMap` growth across long-running server uptime (e.g., `Seq` table, vision cache, checkpoints, `HostSlots`).
  - Any `NaN`/`Inf` comparator gaps in gate tests.

### 3. Targeted Micro-Optimization Sweep (Low-Risk, Measured)
- Inspect the hot decode loop (`engine.rs` `run()`, `dspark.rs` draft/verify, `serve.rs` scheduler step) for obvious low-risk wins:
  - Host-side per-step heap allocations (`Vec` allocs per decode token), redundant Vulkan barriers/submissions, or avoidable synchronization.
- Only keep changes that are **measurably faster** (or strictly cleaner with zero regression) and pass all gates bit-identically.

### 4. Verification, Logging & Deploy
- Run the full verification matrix on the final `--release` binary:
  - G1: `selftest` + `selftest --filter vision --mmproj /mnt/dura/models/inkling2/mmproj-Inkling-2-Mini-Q8_0.gguf`
  - G3: `multi-check`, `decode-check` (×2 fresh processes)
  - G4: `state-check`, `park-check`
  - Speculation: `spec-check --draft /mnt/dura/models/inkling2/dspark-Inkling-2-Mini-Q8_0.gguf --widths 0,3`
  - Live smoke check for `logprobs`, stream cancellation, and `n=1..4` pure decode tok/s.
- Log `L-012` in `bespoke-infer/cores/cherry-inkling2-vulkan/engine/LOG.md`.
- Update `bespoke-infer/kernel-kb/` if any kernel/tuner change was made.
- Commit cleanly on `inkling/aux` and run `deploy/install.sh`.
- Return a concise final report with exact measurements and files changed.
