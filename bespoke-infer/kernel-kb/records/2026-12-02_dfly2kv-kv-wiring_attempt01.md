---
task: DFly2-KV 8-shader draft integration on cherry (gfx1030), 71-tensor drawer GGUF, 8-row block, target SWA rings 37/39 + QSA full slot 7, zero persistent draft KV/conv/snapshot state
platform: gfx1030
stage: draft
state: unknown
action: registered the 8 Stage-2A shaders in build.rs, added a separate zero-state loader and CB recorder (prep/mtp/qk/rel/attn/merge/corr/sample, read-only target KV via sel[]+window), and fixed qk kd/vd head clamping, corr blk_k/V addressing and rel staging, sample out_q row offset
compiled: yes
correct: unknown
tolerance: CPU GGUF metadata/tensor inventory exact; 0 B zero-state exact; no device numerics measured in this pass
latency_ms: unknown
speedup_vs_baseline: unknown
verifier: glslc -O --target-env=vulkan1.3 -Iengine/shaders + spirv-val --target-env vulkan1.3 --scalar-block-layout (8/8); cargo build --release -p cherry-inkling2-vulkan; cargo test --manifest-path engine/Cargo.toml (56/56 CPU); cherry-inkling2-vulkan --model <target> selftest --filter dfly2kv (CPU-only path)
verdict: inconclusive
---

**Evidence.** All 8 `dfly2kv_*.comp` shaders compile and validate after the addressing fixes. The release
build and 56/56 CPU tests pass; the CPU-only `--filter dfly2kv` path parses the 205.5 MiB converted GGUF,
checks all 71 names/dims/formats and reports 64 KiB ephemeral scratch with 0 B draft KV/conv/snapshot.
No device dispatch, KL, acceptance-length or timing measurement was run.

**Why it worked or failed.** The draft CB carries no `kv_commit`, `kv_tail`, `qsa_*`, `seal_*` or
drafter-conv writes; the only guarded write is the target conv rewind shared with other drafter kinds.
All per-tick data (anchor, pos0, frow, tau inputs, QSA grid, sampling draws) comes from `ctl` / `dtick` /
`sel_ctl` / the 35-word BAR descriptor table, so the `(width 0, dev)` replay key stays valid. The three
shader fixes remove out-of-range reads / aliased result rows that the Stage 2A compile-only check could
not catch: `dfly2kv_qk` head clamp for kvhead modes, `dfly2kv_corr` element-addressed `blk_k`/`blk_v`
reads plus the extra 1024-float softmax staging row, and `dfly2kv_sample`'s out_q row offset.

**When to apply.** Only with a DFlash-arch GGUF with `dflash.variant=dfly2kv`, the target's
`--qsa` chain armed, and target slots 20/23/22 confirmed as SWA/full/SWA at ring indices 37/7/39.

**When not to apply.** Not as a default replacement for DFlash-2 until the owner's on-card
`selftest --filter dfly2kv` device fixtures, `spec-check` greedy parity and acceptance A/B pass. No
dense host-pool fallback is permitted under `--ram-kv`.
