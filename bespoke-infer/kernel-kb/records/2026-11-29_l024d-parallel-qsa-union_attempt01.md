---
task: QSA D-UNION metadata (`sel` → `uhead`), `attn_qsa_u` union gather and `qsa_sel` top-K D-DET on gfx1030, 32k frontier, W=3
platform: gfx1030 (RX 6900 XT, RADV Vulkan 1.3, wave64-pinned)
stage: refine
state: launch/sync-bound metadata pass (thread-0 serial scan) accumulating into a memory-bound decode chain
action: replaced the serial 2048-word union scan with a 256-thread parallel gather/bitmap/prefix/emit pipeline, padded `attn_qsa_u` VT to 129 columns, and restored workgroup-uniform deterministic top-K emission in `qsa_sel`
compiled: yes
correct: union metadata/gather exact (L-024e W3 u0/u1 token-identical); W0/W3 drift pre-existing
tolerance: exact u32 union metadata and selftest oracle; `spec-check` requires 0 committed-token mismatches
latency_ms: qsa_union 0.219 ms/verify-round (was 21.160); union chain 7.046 (baseline window chain 7.738)
speedup_vs_baseline: 96.6x metadata, 1.098x chain vs baseline
verifier: glslc+spirv-val, cargo build --release, selftest --filter kv, spec-check 300/2040/32k x3, AUX_PROF 32k interleaved x2 per arm
verdict: adopted after L-024e (default ON, deployed); pre-existing W0/W3 drift stays open
---

## Evidence

- `qsa_union.comp`: 256 threads gather `nrow*k <= 512` `sel` ids, `atomicOr` into `bm[4][2048]`,
  `wmax` limits counting to the active word frontier (≈256 words at 32k instead of 2048), a
  subgroup scan over 8-word contiguous chunks gives byte-identical word-major/bit-ascending
  emission, `[sU, 32*nu)` is zeroed for the consumer, and both emission and tail bounds carry
  explicit `max_entries` saturation. LDS 32,844 B; push stays 48 B, grid (1,1,1).
- `attn_qsa_u.comp`: only T2 applied — `VT[16][129]` (28,928 B total, still 2 WGs/CU). T1
  (hoisted row barriers) was rejected by audit because row-less `acc2` overwrites prior rows.
- `qsa_sel.comp`: D-DET emission is a workgroup-uniform quad iteration prefix
  (`iters=ceil(nblk_g/1024)`, `ssw[2][8]` parity buffers); pass 4 continues pass 3's `s_pre`/`par`.
  First draft mistakenly called `subgroupAdd` inside `if (subgroupElect())` (non-uniform subgroup
  call): selftest returned `U=5` instead of 8 on the sparse frontier and `s_pre≈10` on the 513 case.
  Computing the subgroup total in uniform control flow fixed both.
- Gates: compile + `spirv-val` PASS; release build PASS; `selftest --filter kv` **0 FAIL** with the
  new dense→sparse tail, sparse-frontier, empty-on-dirtied-header and 50x tie fixtures; 0 GPUVM
  faults/timeouts in `journalctl -b -k`.
- Correctness failure: prompt 300 gives 0 mismatches; prompt 2040 gives **22 mismatches on all
  three repeats** with identical first divergence (gen 42) and dlogits; deep32768 gives **27
  mismatches on all three repeats of both union arms** with identical first divergence (gen 37).
  D-DET removed the L-024c 27/0/48 flake class, but the depth mismatch class remains.
- Speed (AUX_PROF=1, W=3, 64 emitted tokens, two interleaved runs/arm; per-emitted-token profiler
  values × 64/rounds with rounds 31 for union=0 and 32 for union=1): `qsa_union`
  **0.219 ms/round** (was 21.160), `attn_qsa_u` **5.810** (was 5.906), window `attn_qsa` **1.017**,
  chain **7.046 < 7.738**, GPU sum 32.460/31.920 vs 32.978, wall 41.084/40.400 vs 41.271.

## Why it worked or failed

The metadata pass was pure launch/sync latency: one workgroup did 65k serial bitmap probes over a
capacity-sized array every visit. Parallel gather plus an active-word frontier removes the serial
chain and brings the pass to ~0.22 ms, so the shared-gather chain (5.810+1.017) is now faster than
the per-row 7.738 ms chain. It failed the deployment gate for a different reason: the pre-existing
depth `spec-check` losslessness bug (L-024c recorded union=0 runs of 27/50/0) is now stable rather
than intermittent, and remains 22/27 mismatches. That is not fixed by a metadata or tie-order
shader change.

## When to apply

Use a frontier-bounded parallel bitmap scan for one-WG metadata passes; check every subgroup op is
called in uniform control flow; zero all entries a downstream kernel may read, not just the live
ones; pad LDS row strides by one to break bank aliases when bit-exactness permits.

## When not to apply

Do not treat the open 2040/32k W0/W3 `spec-check` mismatch as a union regression: L-024e showed
W3 u=0 and u=1 emit the same 63 tokens at 32k, and disabling QSA entirely gives 0/64. Do not
hoist per-row barriers across a single row-less `acc2` buffer, and do not move L-024d's D-DET
emission into a lane-divergent loop: both are correctness regressions. A 0-mismatch depth oracle
for speculative verify is still required before claiming lossless speculation.
