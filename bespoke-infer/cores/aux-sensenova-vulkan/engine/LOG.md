# LOG: aux-sensenova-vulkan engine

> Progress artifact (DESIGN §5.4a). **Append-only:** never delete, rewrite or renumber an entry. Correct a wrong
> entry with a new one that marks the old one `SUPERSEDED by <ID>`. Read this whole file before proposing any change
> to the module. A `REJECTED` path is reopened only when its *reopen if* condition is met.

## Summary of closed paths

none

---

## L-001 · crate skeleton + inventory

- **Date:** 2026-11-25
- **Change:** Created `aux-sensenova-vulkan` (bin) and `bespoke-aux-sensenova` (engine lib) crates, wired both into the
  workspace `members` (not `default-members`), added `SPEC.md` and this log from the templates, and implemented
  `inventory --model <gguf> --out <md>` on top of `bespoke-sdk-weights`' GGUF reader. The markdown reports file/tensor
  metadata, per-type totals, block-grouped tensors, loop-alias detection with saved bytes, GPU-byte arithmetic, quant
  types, and a byte-accounting check.
- **Hypothesis:** One host-only command answers all three P0 questions before any GPU work starts; deriving alias
  equality from tensor data offsets (not names alone) avoids mistaking two separate copies for a shared file region.
- **Setup:** bundle aux/sensenova worktree, uncommitted; CHERRY host, release build; workload = synthetic GGUFs (4 tensors
  with one alias; 7 tensors with two aliases, one unique revisit block, and an unexpected F16 tensor). Real model file
  present but incomplete: 1,838,170,112 of 6,194,171,072 bytes — no real-model inventory run.
- **Result:** `cargo build --release -p aux-sensenova-vulkan` → Finished release profile. Synthetic 7-tensor run:
  522 tensor bytes, 68 duplicate bytes, 166 GPU bytes, `blk.32-33` detected as identical-offset aliases of `blk.4-5`,
  `blk.34` flagged unaliased, `F16` flagged unexpected, byte accounting OK (1056 = 1056). First 4-tensor run exposed and
  fixed double-counting of aliased spans in the accounting check (870 ≠ 834 → 834 = 834).
- **Verdict:** ADOPTED
- **Why:** The build and both end-to-end synthetic inventories pass; alias detection, byte arithmetic and the file-size
  check are exercised. The real-file gate remains open because W0.2 has not finished downloading.
- **Reopen if:** The pinned GGUF is complete (6,194,171,072 bytes) and its inventory shows an accounting mismatch,
  unexpected quant types, or a loop-alias mapping that contradicts the plan.
- **Commit:** n/a (supervisor commits)

---

## L-002 · real pinned GGUF inventory

- **Date:** 2026-11-25
- **Change:** The download finished (file now exactly 6,194,171,072 bytes), so the inventory was run on the pinned GGUF
  and written to `engine/tensors.md`. Q1 was extended to use `sensenova_loop.block_count` and the contiguous gap of
  absent blocks: the earlier alias-only check could not distinguish "not stored twice" from "stored twice at new offsets".
- **Hypothesis:** A contiguous block-count gap following an equally long stored run is the loop's second visit; combined
  with the offset-equality check, that answers the stored-once/stored-twice question unambiguously.
- **Setup:** bundle aux/sensenova worktree, uncommitted; CHERRY host, release binary; workload = the complete
  `SenseNova-Loop-9B-8GB-v3.gguf` (6,194,171,072 bytes), host-only, no Vulkan device involved.
- **Result:** 538 tensors, 6,183,196,160 tensor bytes; accounting OK
  (10,974,912 header + 6,183,196,160 tensors = 6,194,171,072 file bytes). Metadata `block_count` = 57; 33 blocks stored
  (`blk.0-27`, `blk.52-56`), 24 absent (`blk.28-51`) → expected second visit of `blk.4-27`, **stored once**, no aliased
  duplicate bytes (0). GPU bytes = 6,183,196,160 − 1,080,688,640 (`token_embd.weight`) − 0 = 5,102,507,520 (4.752 GiB).
  Quant types exactly `F32`, `IQ4_XS`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`; no unexpected types. A hypothetical second stored
  copy of `blk.28-51` would cost 3,150,769,152 bytes.
- **Verdict:** ADOPTED
- **Why:** All three P0 questions are answered against the real pinned file, and the byte-accounting gate passes exactly.
- **Reopen if:** The pinned file's sha256 does not match HF, or a regenerated model changes block layout or quant types.
- **Commit:** n/a (supervisor commits)

---

## L-003 · W3.1 GPU-resident weight loader and load-check

- **Date:** 2026-11-25
- **Change:** Added `engine/src/weights.rs`: mmap through `sdk/weights`, skip `token_embd.weight` (host Q8_0 row
  accessor) and `blk.56.*` (MTP; TODO P11), pack the remaining 522 tensors into two exact-size device-local arenas
  (≤ 3.5 GiB each, 256-byte offsets), upload the original GGUF bytes via a 256 MiB host staging buffer on the transfer
  queue, and expose `get` / `physical_block` / `embd_row` / `readback` / `print_accounting`. `Gpu` enables
  VK_EXT_memory_budget when exposed; the CLI gained `load-check --device --model --samples` with deterministic seed-1
  sampling and byte-for-byte readback comparison.
- **Hypothesis:** Sizing from our own allocations (not nominal heap or sysfs) with a 512 MiB reserve avoids gfx803's
  silent VRAM eviction; exact-size arenas avoid chunk-tail waste; a transfer-queue staging upload keeps the weight
  buffers device-local and non-host-visible.
- **Setup:** CHERRY release build; AUX1 card A (`06:00.0`), pinned 6,194,171,072-byte GGUF, two consecutive runs with
  `--samples 10`.
- **Result:** `cargo build --release -p aux-sensenova-vulkan` clean. Both runs: 522 tensors, raw 4,965,584,384 bytes
  (exactly the W1 budget) + 16,896 bytes of 256-byte alignment padding = 4,965,601,280 bytes in arenas (arena 0:
  3,726,750,720; arena 1: 1,238,850,560). Device heap 8,589,934,592 bytes; VK_EXT_memory_budget usage 4,966,215,680
  bytes, budget 8,573,444,096 bytes; free (heap − ours) 3,624,333,312 bytes (3,456 MiB), reserve 536,870,912 bytes.
  Upload: 19 staging submissions; load 1.218 s / 1.148 s (wall time incl. device open and mmap: 1.252 s / 1.181 s).
  All 10 samples `OK`, identical sample set in both runs, exit code 0.
- **Verdict:** ADOPTED
- **Why:** The weight total matches the independently derived budget, the two arenas stay below the 4 GiB allocation
  cap with room for scratch/KV, and byte-for-byte readback verifies every quant type present in the file.
- **Reopen if:** A regenerated model changes its tensor layout/types, or a decode kernel needs tensor bytes converted
  or padded beyond the current 256-byte alignment.
- **Commit:** n/a (supervisor commits)

---

## L-004 · W3.2 one-slot KV / GDN / scratch pools and `pool-check`

- **Date:** 2026-11-25
- **Change:** Added `engine/src/pools.rs`: execution→slot maps derived from `attn_q.weight` vs `ssm_conv1d.weight`,
  two contiguous q8_0 KV buffers (14 × ctx × 1088 B each, ≤ 3.5 GiB), zeroed GDN state (42 × 2 MiB) and conv slots
  (42 × channels × 3 × f32), a seven-buffer prefill scratch laid out from a table in the source, `kv_offset` /
  `gdn_slot` helpers, exact preallocation accounting with a hard 512 MiB reserve check, and state-zero / 4 KiB
  pattern readback verification. Added CLI `pool-check --device --model --ctx --chunk`.
- **Hypothesis:** Deriving the maps from tensor names rather than hardcoding executions keeps loop re-visits separate
  without duplicating weights; checking accounting before allocating keeps a 128k overcommit from hitting driver OOM
  first, so the shortfall is reported exactly.
- **Setup:** CHERRY release build; AUX1 card A (`06:00.0`), pinned GGUF; `ctx 65536` with chunks 512/1024/2048/
  4096/4349/4350 and `ctx 131072` with chunk 512, `timeout 300` per run, binary copied to `~/sensenova/bin/`.
- **Result:** Build clean. 64k/512: K 998,244,352 B, V 998,244,352 B, state 88,080,384 B, conv 4,128,768 B,
  scratch 118,433,792 B, pools 2,207,131,648 B; free after weights+pools 1,417,201,664 B (1351 MiB); allocated
  arenas match the plan exactly. Attention map `[3,7,11,15,19,23,27,31,35,39,43,47,51,55]`; GDN map
  `[0,1,2,4,5,6,8,9,10,12,13,14,16,17,18,20,21,22,24,25,26,28,29,30,32,33,34,36,37,38,40,41,42,44,45,46,48,49,50,52,53,54]`.
  Zero checks on slot 41 and all three 4 KiB pattern round-trips pass, exit 0. Free after pools at chunks
  1024/2048/4096 = 1,299,761,152 / 1,064,880,128 / 595,118,080 B; largest passing chunk 4349 leaves
  537,085,952 B (512 MiB); 4350 fails by 14,336 B (exit 1). 128k/512: pools 4,203,620,352 B, free
  −579,287,040 B → 1,116,157,952 B (1064 MiB) short of reserve, exit 1.
- **Verdict:** ADOPTED
- **Why:** Maps match `budget.md`'s 14/42 split exactly, the 64k buffers fit with the reserve intact, and every
  device write/readback path is exercised; the 128k run reports the exact shortfall instead of a driver allocation error.
- **Reopen if:** A regenerated model changes its attention/GDN mix or conv width, or a kernel needs paged KV or
  additional scratch buffers.
- **Commit:** n/a (supervisor commits)

---

## L-005 · W4.1 decode mat-vec (Q4_K / Q5_K / Q6_K / Q8_0) and selftest G1

- **Date:** 2026-11-25
- **Change:** Copied inkling's `dq.glsl` and `mmv6.comp` verbatim into `engine/shaders/` (no codebook buffer is needed
  for these four formats; no LDS codebook staging, no tuned variants). Added `engine/src/matvec.rs`: `MatVec::new`
  owns `(format, K)` pipelines (specialization `G = K/32`), `record` appends one batch-1 dispatch with inkling's
  G1 default of 4 waves / 256 threads / 32 rows per workgroup and its push layout. Added `engine/src/selftest.rs`
  and CLI `selftest-mmv --device --model`: one real tensor per distinct (type, rows, cols) among GPU-resident
  weights, x from an LCG (seed 1, [-1, 1]), CPU `sdk/weights` dequant + f64 dot oracle, 20 timestamped
  back-to-back dispatches per shape, and a decode-weighted average using executions/token (loop blocks twice).
  `weights::Tensor` now carries its device address for the shader push constant.
- **Hypothesis:** Inkling's batch-1 byte-oriented mmv6 decode is correct on every SenseNova shape without tuning;
  per-shape bandwidth measured on card A will show where the 229.6 GB/s roofline is approached, with small tensors
  expected to be launch-overhead bound.
- **Setup:** CHERRY release build (`cargo build --release -p aux-sensenova-vulkan`, clean, no warnings); AUX1 card A
  (`06:00.0`), pinned 6,194,171,072-byte GGUF on aux at `~/sensenova/models/`, `timeout 600`, binary copied to
  `~/sensenova/bin/`, one run, exit 0. Tolerance 1e-4 on `max|y_gpu − y_ref| / max|y_ref|`.
- **Result:** 14 distinct shapes (F32, IQ4_XS, `token_embd.weight` and `blk.56.*` excluded) — all PASS, max error
  4.04e-7. Table (err, µs per dispatch, GB/s, % of 229.6 GB/s, mat-vecs/token):

  | Type | rows×cols | Tensor | err | µs | GB/s | %bw | execs/token | Result |
  |---|---:|---|---:|---:|---:|---:|---:|---|
  | Q8_0 | 32×4096 | blk.0.ssm_alpha.weight | 1.25e-7 | 34.59 | 4.03 | 1.75% | 84 | PASS |
  | Q8_0 | 1024×4096 | blk.11.attn_k.weight | 1.42e-7 | 43.18 | 103.22 | 44.95% | 28 | PASS |
  | Q8_0 | 4096×4096 | blk.0.attn_gate.weight | 1.32e-7 | 129.28 | 137.89 | 60.05% | 7 | PASS |
  | Q8_0 | 8192×4096 | blk.0.attn_qkv.weight | 2.32e-7 | 237.94 | 149.83 | 65.26% | 4 | PASS |
  | Q4_K | 4096×4096 | blk.20.attn_gate.weight | 3.12e-7 | 83.68 | 112.78 | 49.12% | 30 | PASS |
  | Q4_K | 4096×12288 | blk.10.ffn_down.weight | 3.04e-7 | 331.22 | 85.48 | 37.23% | 48 | PASS |
  | Q4_K | 8192×4096 | blk.20.attn_qkv.weight | 2.20e-7 | 152.63 | 123.66 | 53.86% | 15 | PASS |
  | Q4_K | 12288×4096 | blk.52.ffn_gate.weight | 2.65e-7 | 209.95 | 134.85 | 58.73% | 8 | PASS |
  | Q4_K | 248320×4096 | output.weight | 2.41e-7 | 3787.51 | 151.06 | 65.79% | 1 | PASS |
  | Q5_K | 4096×4096 | blk.10.attn_gate.weight | 2.42e-7 | 90.45 | 127.52 | 55.54% | 61 | PASS |
  | Q5_K | 4096×12288 | blk.52.ffn_down.weight | 3.38e-7 | 351.00 | 98.58 | 42.94% | 4 | PASS |
  | Q5_K | 8192×4096 | blk.10.attn_qkv.weight | 2.74e-7 | 163.85 | 140.79 | 61.32% | 37 | PASS |
  | Q5_K | 12288×4096 | blk.0.ffn_gate.weight | 4.04e-7 | 225.66 | 153.34 | 66.79% | 40 | PASS |
  | Q6_K | 4096×12288 | blk.0.ffn_down.weight | 2.23e-7 | 363.40 | 113.61 | 49.48% | 4 | PASS |

  Decode-weighted: 6,372,491,264 bytes / 55,600.63 µs over 371 mat-vecs/token = 114.61 GB/s =
  **49.92 %** of 229.6 GB/s. Below 50 % bandwidth (as expected for short K or tiny tensors): Q8_0 32×4096
  (1.75 %, launch-bound), Q8_0 1024×4096 (44.95 %), Q4_K 4096×12288 (37.23 %), Q4_K 4096×4096 (49.12 %),
  Q5_K 4096×12288 (42.94 %), Q6_K 4096×12288 (49.48 %).
- **Verdict:** ADOPTED
- **Why:** The port passes the external CPU oracle on every distinct resident shape (worst relative error 4e-7,
  250x inside tolerance), and the weighted byte/time arithmetic matches an independent count from `tensors.md`
  (6,372,491,264 bytes, 371 mat-vecs/token). No kernel selection beyond inkling's defaults was introduced.
- **Reopen if:** A regenerated model adds a shape with `K % 256 != 0`, a new quant type, or an IQ4_XS mat-vec
  (W4.2); or a tuned launch parameter shall replace the 4-wave default.
- **Commit:** n/a (supervisor commits)

---

## L-006 · W4.2 IQ4_XS decode mat-vec in mmv6

- **Date:** 2026-11-25
- **Change:** Added `FMT_IQ4_XS` (13) to `shaders/dq.glsl` (generic 8-value decode) and an IQ4_XS branch to
  `shaders/mmv6.comp`'s `group_dot`: lane `ib` owns sub-block `ib` of each 256-value / 136-byte super-block, reads
  its `ls` scale once (`d * (ls - 32)`), and dots the 16 low / high codebook nibbles with the lane's 32 activations.
  `engine/src/tables.rs` builds the ggml codebook buffer from `sdk/weights` (inkling's technique); `MatVec::new`
  uploads it once to the device and passes its address in the push constant, with `mmv6_spec` staging the 16 IQ4_NL
  values into LDS per workgroup (`TLDS = 1`). `matvec.rs` registers IQ4_XS (256 values / 136 B) and `selftest.rs`
  includes it in the automatic per-shape case list; W4.1's tolerance, LCG input and 20-dispatch timing are unchanged.
- **Hypothesis:** IQ4_XS can use the same 8-lane wave layout and padded-LDS activations as the K-quants, with the
  signed 16-entry codebook read from a device table staged to LDS (a GLSL const array would spill to scratch on
  gfx803); correctness against the SDK CPU dequantizer should hold at the existing 1e-4 relative tolerance.
- **Setup:** CHERRY release build (`cargo build --release -p aux-sensenova-vulkan`, clean, no warnings); AUX1 card A
  (`06:00.0`), pinned 6,194,171,072-byte GGUF, `timeout 600`, binary copied to `~/sensenova/bin/`, one final run,
  exit 0. Kernel record: `bespoke-infer/kernel-kb/records/2026-11-25_iq4xs-mmv6_attempt01.md`.
- **Result:** All 15 distinct shapes PASS (worst relative error 4.04e-7 outside IQ4_XS). IQ4_XS line:

  | Type | rows×cols | Tensor | err | µs | GB/s | %bw | execs/token | Result |
  |---|---:|---|---:|---:|---:|---:|---:|---|
  | IQ4_XS | 12288×4096 | blk.12.ffn_gate.weight | 1.22e-7 | 290.65 | 92.00 | 40.07% | 64 | PASS |

  Decode-weighted: 8,083,767,296 bytes / 74,151.08 µs over 435 mat-vecs/token = 109.02 GB/s =
  **47.48 %** of 229.6 GB/s (down from 49.92 % with the 371 IQ4_XS-free mat-vecs/token of L-005). IQ4_XS is just
  above 40 % of the measured ceiling; the other sub-40 % shapes are the same as in L-005. Two oracle-caught draft
  bugs were fixed before the final run: a missing nibble mask on the fourth byte (`v >> 24 & 15`) and treating
  `xv`'s index as a float rather than a vec4 index (`xo + i` / `xo + 4 + i`, not `2i / 2i+1`).
- **Verdict:** ADOPTED
- **Why:** IQ4_XS now passes the external CPU dequantization oracle on its real tensor shape at 1.22e-7 (820x
  inside tolerance) without changing any existing format's error, and the weighted byte / execution count matches
  `tensors.md` (855,638,016 IQ4_XS bytes, 32 tensors × 2 loop executions = 64 mat-vecs/token). No tuning was done.
- **Reopen if:** A regenerated model changes IQ4_XS block layout, a fused decode path replaces mmv6, or tuning is
  requested for the 40 % bandwidth point.
- **Commit:** n/a (supervisor commits)

---

## L-007 · W5.1 Single-token GDN attention sublayer, checked against the fork's dumps

- **Date:** 2026-11-25
- **Change:** Added `src/gdn.rs` and five f32 wave64 shaders (`gdn_norm`, `gdn_conv`, `gdn_gates`, `gdn_step`,
  `gdn_add`) implementing one token of the GDN attention half for physical layers 0-2: input → `attn_norm` →
  QKV/z/beta/alpha mat-vecs → conv1d step → Q/K L2 norm → gates → delta-rule state update → gated norm →
  `ssm_out` projection → residual. Projections use `MatVec` (W4); state/conv use `Pools` slots (W3.2). Added the
  CLI `layer-check --device <pci> --model <gguf> --refs <dir> --layers 0,1,2 --part gdn`, which resets the state,
  steps 24 tokens in order and compares every intermediate with a dump counterpart. Kernel record:
  `bespoke-infer/kernel-kb/records/2026-11-25_gdn-single-token_attempt01.md`.
- **Hypothesis:** The fork's source + per-position f32 dumps pin the semantics closely enough that a step-by-step
  f32 port matches every intermediate within 5e-3, including the recurrent state and `attn_residual`.
- **Setup:** CHERRY release build (`cargo build --release -p aux-sensenova-vulkan`, clean, no warnings), AUX1 card A
  (`06:00.0`), binary copied to `~/sensenova/bin/`, `timeout 600`, refs at `~/sensenova/refs/gdn`. One final run,
  exit 0, no GPU hang. Bring-up ran one stage at a time, comparing each stage before adding the next.
- **Result:** PASS: 24 tensors × 24 positions × 3 layers. Worst relative L2 over all positions/layers:

  | Tensor (dump name) | worst rel_l2 | Tensor (dump name) | worst rel_l2 |
  |---|---:|---|---:|
  | `attn_norm` | 2.10e-7 | `conv_input_window` | 1.05e-6 |
  | `linear_attn_qkv_mixed` | 1.13e-6 | `conv_output_raw` | 8.73e-7 |
  | `z` | 1.11e-6 | `conv_output_silu` | 1.33e-6 |
  | `alpha` | 1.83e-6 | `q_conv` / `k_conv` | 1.28e-6 / 1.43e-6 |
  | `beta` | 2.01e-6 | `v_conv_predelta` | 1.46e-6 |
  | `a_softplus` | 3.08e-6 | `q_conv_predelta` / `k_conv_predelta` | 1.19e-6 / 1.28e-6 |
  | `gate` | 2.23e-6 | `conv_state_last` (after token 23) | 9.11e-7 |
  | `beta_sigmoid` | 9.20e-7 | `attn_output` | 2.34e-6 |
  | `state_predelta` (before token 0) | 0 | `new_state` (after token 23) | 1.13e-6 |
  | `norm-#2` (pre-weight gated norm) | 1.03e-6 | `final_output` | 1.08e-5 |
  | `linear_attn_out` | 6.27e-6 | `attn_residual` | 2.14e-6 |

  `conv_state_update` is not compared: the fork's dump callback sees the zero-initialized destination view, not the
  copied window. The equivalent states are checked through `conv_input_window` (rows p..p+3) and `conv_state_last`.
- **Fork semantics pinned:** QKV = `attn_qkv.weight` (8192 rows), z = `attn_gate.weight`, beta/alpha = 32-row
  Q8_0 projections; `gate = softplus(alpha + ssm_dt.bias) * ssm_a` (ssm_a is stored as `-exp(A_log)`),
  `beta_sigmoid = sigmoid(beta)`. Conv state holds three taps oldest-first, kernel is F32 [4,8192] with tap fastest,
  SiLU after the convolution, then shift; the conv dumps are channel-major ([tap,channel], ne0 fastest). Q/K use
  `x/sqrt(sum(x^2)+1e-6)` per 128-dim head (`rms_norm(eps/N)` then `1/sqrt(N)`); 16 key heads map to 32 value heads by
  `h % 16` (no repeat in the fused path). State is transposed (`state[j*128+i] = S[i][j]`); update is scalar decay
  `exp(gate[h])`, `d = (v - decay*S*k)*beta`, `S += k*d`, output `S*q/sqrt(128)` using the post-update state.
  Gated norm: raw RMSNorm eps 1e-6 (the `norm` callback fires before the weight multiply), then per-head 128-value
  `ssm_norm.weight`, then `silu(z)`; heads flatten head-major into `final_output`, then `ssm_out` + layer input.
- **Bugs found and fixed, in pipeline order:** (1) dump rows were decoded assuming [width,T], but [feature,head,T]
  dumps needed a generic last-non-singleton token axis; (2) conv dumps are channel-major, not tap-major;
  (3) the Q/K L2 denominator used `eps*N` instead of the fork's `eps`, causing 2e-2 errors on low-norm heads;
  (4) `new_state` was read before the final state copy was recorded; (5) GLSL reserved name `out` broke compilation;
  (6) `ssm_norm.weight` was indexed with the 4096-wide head offset (out of bounds → NaN), and the comparator let
  NaNs pass because `NaN > tolerance` is false — the comparator now rejects non-finite values; (7) `norm-#2` is
  pre-weight, so the check now compares a dedicated raw-norm output; (8) during cleanup, writing the weighted norm
  and gated output to one address lost the gated result, and `STATE/8` sized `attn_output` as 65536 floats instead
  of 4096 — both fixed before the final run.
- **Verdict:** ADOPTED as a correctness oracle for this sublayer.
- **Why:** Every intermediate, including the 2 MiB per-layer recurrent state, matches an external fork dump at
  1e-5 or better (500x inside tolerance), with explicit finite-value checks. No FFN, loop/mHC, prefill, batching or
  performance path is implied by this result.
- **Reopen if:** A regenerated model changes the GDN head/state layout or eps, the fork's fused GDN path changes,
  or single-token decode needs timing/tuning rather than correctness.
- **Commit:** n/a (supervisor commits)

### Race follow-up (2026-11-26) — GTT scratch hand-off

- **Symptom:** the supervisor's four reruns of the same binary gave 2 PASS / 2 FAIL; a local eight-run repro gave
  5 PASS / 3 FAIL. Failures were random in layer/position, always numeric (`bad=0`), and the first diverging tensor
  was always `final_output`; `attn_output` and `gated_norm (pre-weight)` always passed. `linear_attn_out` and
  `attn_residual` failed only as downstream consumers of the bad `final_output`.
- **Checks, in the requested order:** (1) `gdn_norm.comp` has one reduction per invocation; with WGS 64 the
  `wg_sum` helper takes its `gl_NumSubgroups == 1` `subgroupAdd` path, so it neither writes nor reuses the shared
  `wg_red` array here — no LDS write/read barrier is missing, and every lane runs the same loop count. (2) `Rec`
  emits a full `SHADER_WRITE|TRANSFER_WRITE → SHADER_READ|WRITE` barrier after every dispatch, including between
  `gdn_step → gdn_norm` and `gdn_norm → mmv6(wsout)`; injecting more barriers cannot change an already-pending one,
  and `RADV_DEBUG=syncshaders` on the old binary made failures *more* frequent (3 PASS / 5 FAIL in eight runs), so
  this is not a shader-instruction or dispatch-barrier bug. (3) Every `Buf` field is a disjoint bump allocation from
  one arena; `final_out`, `gnorm`, `gnorm_raw`, `lin_out` and `residual` do not overlap.
- **Root cause:** the intermediates lived in `Place::Host` (GTT: host-coherent system RAM). The
  `gdn_norm → ssm_out mat-vec` GPU→GPU read of `final_out` from GTT was intermittently stale on gfx803 despite the
  full barrier; the later host readback after the fence was always correct, which is why only the tensors derived
  from that hand-off failed. Moving the intermediate arena to `Place::Device` (VRAM, `DEVICE_LOCAL|HOST_VISIBLE|
  HOST_COHERENT`, the same memory type the W4 mat-vec selftest uses) removes the stale hand-off. The comparator now
  rejects non-finite values from either side, so a NaN/Inf can no longer be scored as a PASS.
- **Proof:** clean release build, no warnings. 20 fresh `layer-check --layers 0,1,2 --part gdn` processes on AUX1
  card A: **20/20 PASS**, worst rel_l2 over all 20 runs **3.081e-6**. Five more fresh processes under
  `RADV_DEBUG=syncshaders` (option present in Mesa 26.0.3's `libvulkan_radeon.so`): **5/5 PASS**, worst **3.081e-6**.
  No GPU hang. With device-local scratch, `final_output` and `linear_attn_out` worst-case errors are 2.14e-6 and
  2.48e-6 (the older 1.08e-5 / 6.27e-6 rows above came from the GTT-scratch build); `a_softplus` at 3.08e-6 is now
  the largest value in the table.
---

## L-008 · W5.2 Single-token full-attention sublayer, checked against the fork's dumps

- **Date:** 2026-11-26
- **Change:** Added `src/attn.rs` and `shaders/attn_{norm,qknorm,split,rope,hadamard,kvq,decode,gate,add}.comp`: one
  token of physical layer 3 (input → attn_norm → Q/gate,K,V mat-vecs → Q/K RMSNorm → MRoPE/YaRN → H256/H64 rotation
  → q8_0 KV store → GQA decode attention → H64 unrotate → sigmoid gate → `attn_output` → residual). `layer-check
  --part attn` steps positions 0..23 in order, resets the KV slot first, and compares 17 tensors per position.
  Kernel record: `bespoke-infer/kernel-kb/records/2026-11-26_gfx803-attn-decode_attempt01.md`.
- **Hypothesis:** the fork's source plus per-position f32 dumps pin the q8_0 KV path closely enough for a step-by-step
  f32 port to match every intermediate within 5e-3.
- **Setup:** CHERRY release build (clean, no warnings); AUX1 card A (`06:00.0`), binary copied to
  `~/sensenova/bin/`, refs in `~/sensenova/refs/layers`, `timeout 600`. Ten fresh processes plus one GDN regression;
  no GPU hang. The earlier GDN result suggested device-local scratch; all attention scratch is again `Place::Device`.
- **Result:** **10/10 PASS** on AUX1 card A, all 24 positions and 17 tensors per run, `attn_residual-3` included.
  Worst rel_l2 over all 24 positions × 10 runs:

  | Tensor (dump name) | worst rel_l2 | Tensor (dump name) | worst rel_l2 |
  |---|---:|---|---:|
  | `attn_norm-3` | 2.02e-7 | `Qcur_normed-3` | 1.22e-6 |
  | `Qcur_full-3` | 7.50e-7 | `norm-3#2` (Q raw norm) | 1.23e-6 |
  | `Qcur_reshaped-3` | 1.25e-6 | `norm-3#3` (K raw norm) | 1.31e-6 |
  | `Kcur-3` | 1.30e-6 | `Kcur_normed-3` | 1.29e-6 |
  | `Qcur-3` (MRoPE) | 1.22e-6 | `Kcur-3#2` (MRoPE) | 1.30e-6 |
  | `gate_reshaped-3` | 6.79e-7 | `gate_sigmoid-3` | 1.24e-6 |
  | `attn_pregate-3` | 1.18e-3 | `attn_gated-3` | 1.57e-3 |
  | `attn_output-3` | 9.24e-4 | `attn_residual-3` | 3.23e-4 |

  Overall worst **1.573e-3** (300x inside tolerance). GDN regression `layer-check --layers 0,1,2 --part gdn` on the
  same binary: PASS, worst rel_l2 3.081e-6 (unchanged).
- **Fork semantics pinned:** `attn_q.weight` is 8192 rows of interleaved `[q 256, gate 256]` per head; Q/K each use a
  per-head RMSNorm (`eps=1e-6`) with the 256-wide `attn_q_norm/attn_k_norm` weight; MRoPE rotates only dims 0..63 as
  NEOX pairs `(i, i+32)`, sections `[11,11,10]` of 32 pairs are contiguous and share the same text position, theta
  advances globally with `base=1e7`; YaRN factor 2 / orig 262144 gives `freq_scale=0.5`, corr dims `[14,22]` and a
  single `1+0.1 ln 2` mscale (`llama-context.cpp` cancels the second one); `kq_scale=1/sqrt(256)`, GQA map
  `kv_head = q_head / 4`; the output gate is `sigmoid(gate)` and multiplies the attention output before `wo`.
  **Critical:** because the KV cache is q8_0, the fork rotates Q/K by H256 and V by H64 before quantizing, and
  unrotates the attention output by H64 before gating; each q8_0 block is 32 values with `d=amax/127` as f16 and
  `q=roundf(x/d)`.
- **Bugs found, in pipeline order:** (1) GLSL reserved `out` and a local named `dot` broke shader compilation;
  (2) initial rope comparison targeted the pre-weight `norm-3` dump with a weighted norm buffer — fixed by comparing
  `attn_norm-3`; (3) YaRN mscale was applied twice (5e-2 error) because `llama-context.cpp` cancels
  `get_mscale(2)`; (4) missing Hadamard rotations gave ~1e-2 on the attention output; (5) the first H64 implementation
  rotated only 64 dims per head instead of four 64-dim blocks; (6) per-token offsets were missing in split, Q/K norm,
  rope, norm, gate, residual and the KV quantizer's *source* (the last one made every position attend to token 0's
  K/V — the exact V0-only error signature); (7) dump names use `Vcur-3#2`, i.e. suffix after the layer id. The
  `kqv_out-3` dump does not equal `attn_pregate-3` (rel_l2 ~1.4) and matches no computed attention tensor; it is not
  used as a reference. This is unexplained and should not be silently substituted for `attn_pregate`.
- **Verdict:** ADOPTED as a correctness oracle for this sublayer.
- **Why:** every intermediate matches an external fork dump at 1.6e-3 or better, including the 24-step q8_0 KV
  history, with explicit non-finite checks. No FFN, loop/mHC, prefill, batching or performance path is implied.
- **Reopen if:** a regenerated model changes the attention layout, KV format, Hadamard sizes or YaRN params, or
  single-token decode needs timing/tuning instead of correctness.
- **Commit:** n/a (supervisor commits)

---

## L-009 · W5.3 Dense FFN half + layers 0-3 chained end to end (single-token decode)

- **Date:** 2026-11-26
- **Change:** Added `shaders/ffn_norm.comp` (raw + weighted RMSNorm) and `shaders/ffn_swiglu.comp`, plus
  `src/ffn.rs` (`FfnHalf::record`) and `src/layer.rs` (`Decoder::decode_layer`: GDN or attention half followed by
  the FFN half, all dispatches in **one command buffer per token**). `gdn.rs`/`attn.rs` were refactored into
  record-only `GdnHalf`/`AttnHalf` runners with the same kernels and push layouts as L-007/L-008; their CLI checks
  still submit one CB per token and print the old tables. `layer-check` gained `--part ffn` (dump-fed
  `attn_residual`, every FFN intermediate compared) and `--part chain --layers 0-3` (embedding → layers 0..3 with
  our own outputs feeding the next layer, GDN state and q8_0 KV carried over 24 positions). `--layers` now accepts
  inclusive ranges (`0-3`). All scratch stays `Place::Device` (GTT hand-off is stale on gfx803, L-007).
  Kernel record: this entry (kernel-kb lives outside this worktree's edit scope).
- **Hypothesis:** the fork's dense-FFN graph is a plain Qwen-style SwiGLU block with no clamp/scale, so an f32 port
  with `MatVec` projections matches every dump within 5e-3, and chaining four layers with our own intermediates
  stays within 1e-2 on `l_out-0..3`.
- **Setup:** CHERRY `cargo build --release -p aux-sensenova-vulkan` clean, no warnings; binary copied to AUX1
  `~/sensenova/bin/` (sha256 `bdaac3ca034bc35bed671521fecb38edd4e9930e26a391c3e59abd44674948b3` on both hosts),
  card A (`06:00.0`), refs `~/sensenova/refs/layers`, pinned GGUF, `timeout 600`, **10 fresh processes each**,
  plus one `--part gdn` and one `--part attn --layers 3` regression. No GPU hang.
- **Result:** **10/10 PASS** for `--part ffn --layers 0,1,2,3` (7 tensors × 24 positions × 4 layers each) and
  **10/10 PASS** for `--part chain --layers 0-3` (8 tensors × 24 positions each). Worst rel_l2 over all 10 runs:

  | FFN tensor (dump name) | worst rel_l2 | Chain tensor | worst rel_l2 |
  |---|---:|---|---:|
  | `norm-N#3` / `norm-3#4` (raw post norm) | 1.735e-3 | `attn_residual-0` | 1.942e-6 |
  | `attn_post_norm-N` | 8.167e-4 | `attn_residual-1` | 9.559e-7 |
  | `ffn_gate-N` | 7.404e-4 | `attn_residual-2` | 2.356e-4 |
  | `ffn_up-N` | 7.866e-4 | `attn_residual-3` | 6.312e-4 |
  | `ffn_swiglu-N` | 1.083e-3 | `l_out-0` | 1.844e-6 |
  | `ffn_out-N` | 1.052e-3 | `l_out-1` | 2.033e-4 |
  | `l_out-N` | 3.622e-4 | `l_out-2` | 6.073e-4 |
  | | | `l_out-3` | 6.686e-4 |

  FFN overall worst **1.735e-3** (2.9x inside 5e-3); chain overall worst **6.686e-4** (15x inside 1e-2).
  Individual fresh-process worsts vary between ~1e-7 and ~2e-3 with no failures; the comparator rejects non-finite
  values on either side (`bad=0` in every compared row). Regressions on the same binary: `--part gdn` PASS
  (24 tensors, worst 3.081e-6, unchanged) and `--part attn --layers 3` PASS (17 tensors, worst 1.573e-3,
  unchanged).
- **Fork semantics pinned:** `attn_residual → RMSNorm(eps=1e-6) × post_attention_norm.weight → attn_post_norm`;
  the GGUF name is `blk.N.post_attention_norm.weight` (F32[4096]), not `attn_post_norm.weight`. The fork's raw
  `norm` callback is `norm-N#3` for GDN layers 0-2 but `norm-3#4` for the full-attention layer 3 (`#2/#3` are its
  Q/K norms). `ffn_gate.weight` (4096×12288) and `ffn_up.weight` (4096×12288) are independent mat-vecs from the
  same normalized row (Q5_K on layers 0-3); `ffn_swiglu = silu(gate) × up` (`ggml_swiglu_split`, gate = src0,
  up = src1, no clamp: `swiglu_clamp_shexp` is all zero); `ffn_down.weight` (12288×4096, Q6_K on layers 0-3)
  produces `ffn_out`; `l_out = ffn_out + attn_residual` with no cvec adapter and no scaling. `eps` comes from
  `sensenova_loop.attention.layer_norm_rms_epsilon` = 9.999999974752427e-7.
- **Bugs found and fixed, in pipeline order:** (1) the post-attention norm weight was first looked up under the
  fork's C++ member name `attn_post_norm.weight` and panicked — the GGUF name is `post_attention_norm.weight`;
  (2) the raw-norm dump suffix differs on layer 3 (`norm-3#4`, not `#3`), which first tripped a shape assertion;
  (3) during the `AttnHalf` refactor the Q/K/V mat-vecs were wired to the raw layer input instead of the norm
  output — this left `attn_norm` correct while `Qcur_full`/`Kcur`/`Vcur` were off by 0.27-0.80 and broke the chain
  at layer 3; restored `buf.norm.at(nbase)` as the mat-vec source; (4) the CLI parser only accepted comma lists,
  so `--layers 0-3` now parses inclusive ranges.
- **Verdict:** ADOPTED as a correctness oracle for the dense FFN half and the four-layer chain. This result covers
  single-token decode of plain layers 0..3 only: no loop/mHC, prefill, batching, logits or performance path.
- **Reopen if:** a regenerated model changes FFN layout/quant types, norms, residual semantics or dump naming, or
  chained decode needs timing/tuning rather than correctness.
- **Commit:** n/a (supervisor commits)

---

## L-010 · W6.1 mHC route / merge around loop layers 4 and 5 (single-token decode)

- **Date:** 2026-11-26
- **Change:** Added `shaders/mhc_route.comp`, `shaders/mhc_merge.comp` (f32, 64-thread workgroups, scalar
  accumulators) and `src/mhc.rs`. `Decoder` now carries two 4096-float device-stream buffers across loop
  executions; `decode_mhc_layer` records route → bare GDN/attention half → merge → route → bare FFN half → merge,
  with the sublayer residual add disabled (`add_residual: false` in `GdnHalf`/`AttnHalf`/`FfnHalf::record`) because
  the merge *is* the residual. `--part mhc --layers 4,5` feeds layer 4 from dumped `l_out-3` and layer 5 from dumped
  `mhc_ffn_merged-4`; `--part chain` now accepts `0-5` and carries our own two streams, comparing both stream rows.
  Kernel record is this entry: `kernel-kb/` lies outside this worktree's edit scope (as in L-009).
- **Hypothesis:** the fork's fused CPU/Vulkan mHC ops can be ported directly to a single-token GPU path; the 2x2
  Sinkhorn router and the merge are exact enough that dump-fed sublayers and a six-layer chain stay inside 5e-3 / 1e-2.
- **Setup:** CHERRY `cargo build --release -p aux-sensenova-vulkan` clean, no warnings; binary sha256
  `31bd5fe74b6c5213db864096a5a5a1e961b421a368edee9a56ab9c825c434be8` on CHERRY and AUX1; AUX1 card A
  (`06:00.0`), refs `~/sensenova/refs/layers`, pinned GGUF, `timeout 600`, 24 positions, 12 compared tensors per
  mHC run, 20 per chain run. Bring-up ran route-only, then through the attention merge + FFN route, then the full
  wrapped layer before the final binary; the temporary stage switch was removed. Final: **10 fresh processes each**
  for both checks, plus one `chain 0-3` and one each of `gdn`, `attn`, `ffn`; no GPU hang.
- **Fork semantics pinned:** inputs to each router are the two *current* streams (not a normed hidden state); RMS is
  over both streams concatenated (`ss/(2d) + 1e-6`). Eight F32 logits come from `blk.N.mhc_{attn,ffn}.weight`
  `[8, 2d]`, row k = `[d weights for a][d weights for b]`, plus the F32 bias. Gates: `pre_s = sigmoid(lg_s)`,
  `post_s = 2*sigmoid(lg_{2+s})`; the 2x2 logits get 20 Sinkhorn passes alternating rows (0,1) then columns (0,1),
  each log-sum-exp with max subtraction, then `exp`. Packed row `[d+6] = [branch=d, post0, post1, m00, m01, m10,
  m11]`, `branch = pre0*a + pre1*b`. Merge: `a' = m00*a + m01*b + post0*x`, `b' = m10*a + m11*b + post1*x`;
  `l_out` is stream a, stream b is rows d..2d-1 of the merged buffer. Kind 1 (execs 4 and 28) sets both streams to
  the incoming hidden state; kind 4 carries them; there is no kind 2 / `mhc_leave` in this model. The sublayer's own
  residual add is absent inside mHC layers.
- **Result:** **10/10 PASS** for `--part mhc --layers 4,5` (worst rel_l2 **3.592e-3**, 1.4x inside 5e-3) and
  **10/10 PASS** for `--part chain --layers 0-5` (worst **2.828e-3**, 3.5x inside 1e-2); `bad=0` everywhere.
  Worst over the ten fresh processes (tolerance 5e-3 / 1e-2):

  | mHC tensor | worst rel_l2 | Chain tensor | worst rel_l2 |
  |---|---:|---|---:|
  | `mhc_attn_packed` | 1.560e-7 | `attn_residual-0` / `-1` | 1.942e-6 / 4.652e-5 |
  | `mhc_attn_norm` | 2.073e-3 | `attn_residual-2` / `-3` | 4.001e-4 / 5.098e-4 |
  | `mhc_attn_out` | 2.510e-3 | `l_out-0` / `-1` | 2.881e-5 / 3.473e-4 |
  | `mhc_attn_merged` | 4.076e-4 | `l_out-2` / `-3` | 4.843e-4 / 6.433e-4 |
  | `mhc_ffn_packed` | 4.985e-4 | `l_out-4` / `-5` | 6.821e-4 / 6.623e-4 |
  | `mhc_ffn_norm` | 2.619e-3 | `mhc_attn_packed-4` / `-5` | 6.390e-4 / 7.429e-4 |
  | `ffn_gate` / `ffn_up` | 2.829e-3 / 2.655e-3 | `mhc_attn_out-4` / `-5` | 2.828e-3 / 1.291e-3 |
  | `ffn_swiglu` / `mhc_ffn_out` | 3.592e-3 / 3.635e-3 | `mhc_ffn_merged-4` / `-5` | 7.177e-4 / 7.039e-4 |
  | `mhc_ffn_merged` / `l_out` | 7.055e-4 / 5.247e-4 | `mhc_attn_merged-4` / `-5` | 6.757e-4 / 6.550e-4 |

  Staged bring-up (single run each): route-only `mhc_attn_packed` 1.560e-7; through attention merge
  `mhc_attn_merged` 4.661e-7, `mhc_attn_out` 2.750e-6, `mhc_ffn_packed` 5.275e-7; full layer as above.
  Regressions on the final binary: `chain 0-3` PASS, `gdn 0,1,2` PASS (24 tensors), `attn 3` PASS (17 tensors),
  `ffn 0,1,2,3` PASS (7 tensors) — all unchanged.
- **Bugs found and fixed, in pipeline order:** (1) GLSL reserves `out`, so a push-field named `out` failed
  `glslc` — renamed `dst` in both shaders; (2) the full check first read `mhc_merged` after the FFN merge as if it
  were the attention merge (rel_l2 0.39, 48 violations) — added a device snapshot before the second merge;
  (3) `chain 0-5` in one command buffer per token failed at layers 4/5 with 2-5e-2: route and `mhc_attn_norm`
  matched but the GDN sublayer output was off by ~0.1. Isolation: dump-fed layer 4 and skipping plain GDN layers
  both made it pass; making GDN state/conv references `coherent` did *not* help and was reverted. A submission
  boundary at each mHC layer edge fixes it; plain chains keep one CB per token. The precise stale-scratch
  mechanism inside a long gfx803 command buffer remains unproven; (4) a mis-ranged draft edit corrupted both
  shader sources before the first build — both were rewritten from the fork and compiled cleanly.
- **Verdict:** ADOPTED as a correctness oracle for mHC route/merge and a six-layer single-token chain. No
  prefill, batching, logits, performance/tuning or loop-layer 6..51 coverage is implied.
- **Reopen if:** a regenerated model changes stream count, router weights/shape, Sinkhorn iterations, reset kinds
  or dump names; a fused single-CB path is later proven safe on gfx803 and should replace the mHC-edge submits;
  or chained decode needs timing/tuning rather than correctness.
- **Commit:** n/a (supervisor commits)

### W6.1 supervisor review follow-up (2026-11-26) — one-CB chain investigation

- The mHC-edge submission boundaries were removed and the 2-5e-2 `chain 0-5` failure reproduced on the one-CB
  path. `RADV_DEBUG=syncshaders` did **not** fix it (same failures), so this is not a shader barrier detectable
  by the driver's sync mode.
- Audited `Rec`: `sync` emits `srcStage = COMPUTE_SHADER|TRANSFER`, `dstStage = COMPUTE_SHADER|TRANSFER|
  DRAW_INDIRECT`, `srcAccess = SHADER_WRITE|TRANSFER_WRITE`, `dstAccess = SHADER_READ|SHADER_WRITE|
  TRANSFER_READ|TRANSFER_WRITE|INDIRECT_COMMAND_READ`. Every `dispatch`, `copy` and `fill` is preceded by `sync`
  and followed by `barrier()`, so no non-dispatch command lacks a two-way transfer/compute barrier. An extra
  explicit `ALL_COMMANDS|HOST` barrier at the layer-4 edge and a dummy transfer there both failed to fix the
  error.
- Snapshot audit with identical inputs: the exec-4 GDN state and conv slots match the dump-fed reference
  exactly; push constants for the divergent dispatch are byte-identical (only the base address differs). The
  first divergent intermediate is the per-head `q_norm` written by `gdn_norm` from a `conv_silu` source that
  reads identically through a transfer snapshot. Scratch aliasing between plain GDN and mHC GDN is ruled out
  (disjoint pool slots; a second `GdnHalf` with a separate scratch arena was tried and did not help).
- Experiments that did **not** reach 10/10 on one CB: coherent `GF32` on GDN state/conv/scratch readers and
  writers, a workgroup-tree reduction replacing `wg_sum`, minimal-length push constants, two command buffers
  in a single submit. Submitting every dispatch separately (host fence waits) **does** pass, as do the
  mHC-edge submission boundaries.
- **Conclusion / gotcha:** on this gfx803 + RADV build, correctness requires a device-idle submission boundary
  between plain GDN layers and mHC-wrapped GDN sublayers; barriers visible to the driver are insufficient.
  The offending operation is the `gdn_norm` dispatch that consumes `conv_silu` written by the preceding
  `gdn_conv` dispatch inside the same long command buffer. The exact driver-level mechanism remains unproven,
  so W6.2's "one command buffer per token" requirement is **blocked** here; the boundaries remain in place.
  Final binary sha256 `edd404cf43d537f46ec85e85c26be26999fa86c883d6dedb7d69fcf3853fd4b9`: mhc `4,5` 10/10,
  chain `0-5` 10/10, chain `0-3` / gdn / attn / ffn 1/1 each. All diagnostic switches were removed.

### L-010 correction (2026-11-26) — actual root cause: inter-workgroup norm race

- **SUPERSEDES the stale-scratch conclusion above.** The one-CB failures were caused by an inter-workgroup
  write race in the norm shaders, not by barriers, caches or the driver. `gdn_norm.comp`, `ffn_norm.comp` and
  `attn_qknorm.comp` computed `base`/`pos` from `gl_GlobalInvocationID` but reduced with `wg_sum`, which is
  **workgroup-local**. A row of N elements spanned N/64 workgroups: WG0 computed the full sum, later WGs
  computed partial sums and overwrote overlapping output elements with wrong denominators. With N=128 the
  q/k and gated norms had 2–4 racing writers per row; with N=4096 the input/post norms had 64. Timing,
  `RADV_DEBUG=syncshaders` and submission boundaries merely changed which writer landed last — exactly the
  observed intermittency and the misleading "stale scratch" signature.
- **Fix:** one workgroup per row in all three shaders: `base = gl_WorkGroupID.x * N`,
  `lane = gl_LocalInvocationID.x`; two passes re-read x (no runtime-indexed private `v[]`, kernel-kb gfx803
  scratch trap). Dispatch counts changed accordingly: GDN input norm 64→1, GDN q/k L2 32→16, GDN gated norm
  64→32, attention input norm 64→1, attention Q/K norms 64→16 and 16→4, FFN norm 64→1. `attn_norm.comp`,
  `attn_decode.comp` and `mhc_route.comp` were audited: they already use one workgroup per row/token/head.
- The mHC-edge submission boundaries were removed; the whole chain is again recorded in **one command buffer
  per token**. Result on AUX1 card A, binary sha256
  `0ca3fa1d56de39c4c7563e2360d7f40ac5fb156ef20777b7a3b165ac8ad4fd9a`: one-CB `chain 0-5` **10/10 PASS**,
  `mhc 4,5` **10/10 PASS**; chain `0-3` / gdn / attn / ffn **3/3 PASS** each. Worst rel_l2 in the one-CB
  chain ≈1.8e-3 (`mhc_attn_out-4`), far inside the 1e-2 tolerance.
- **Gotcha:** never derive a reduced row's base from `gl_GlobalInvocationID` when the reduction is
  workgroup-local; dispatch `(rows,1,1)` and index the row with `gl_WorkGroupID.x`.

---

## L-007 correction (2026-11-26) — the "GTT stale hand-off" was a norm-shader race

- L-007's race follow-up attributed 2 PASS / 2 FAIL GDN runs to `Place::Host` (GTT) GPU→GPU hand-off and moved
  GDN scratch to `Place::Device`. That diagnosis is **SUPERSEDED**: the L-010 correction found an
  inter-workgroup write race in `gdn_norm.comp` (and the same pattern in `ffn_norm.comp` /
  `attn_qknorm.comp`). Multiple workgroups reduced partial sums of the same row with workgroup-local `wg_sum`
  and raced to overwrite the output, which looks exactly like an intermittent stale hand-off.
- Re-test on 2026-11-26 with the fixed one-workgroup-per-row shaders: GDN scratch temporarily switched back to
  `Place::Host` (GTT), `layer-check --part gdn --layers 0,1,2` **10/10 PASS**, no non-finite values. GTT was
  therefore **not** the cause of the original failures; the scratch was restored to `Place::Device` (final
  binary sha256 `0ca3fa1d56de39c4c7563e2360d7f40ac5fb156ef20777b7a3b165ac8ad4fd9a`, one-CB chain `0-5`
  rechecked PASS) because it remains the safer/faster default, not because GTT is known to be stale on gfx803.
- **Gotcha:** before blaming memory placement for intermittent numeric failures, check whether a reduced row
  spans more than one workgroup.

---

## L-011 · W6.2 Full 56-execution forward + head and the P6 logits gate

- **Date:** 2026-11-26
- **Change:** Added `src/model.rs` (`Model::forward_token`: CPU-dequant Q8_0 embedding → executions 0..55 →
  `output_norm` → Q4_K `output.weight`), `src/head.rs` (`ffn_norm` shader reused as the final RMSNorm),
  `src/forward.rs` and the `forward` CLI (`--tokens`, `--out`, `--keep-last`, median ms/token). Extended
  `layer-check --part chain` to `0-55`: every `l_out-N`, `result_norm` and `result_output` (KL/top-1) is compared
  against the fork's 24-token dumps in **one command buffer per token**. `attn_decode.comp` now processes causal
  keys in 64-key blocks with online softmax rescaling (the old `score[64]` covered only keys 0..63);
  `attn_rope/kvq/decode` take a wrapped scratch row separate from the sequence `pos`; the KV pool offset comes from
  `Pools::kv_offset` for every full-attention execution. New `mhc_leave.comp` + `Mhc::leave` implement GGUF kind 2
  at executions 27/51. Kernel record: `bespoke-infer/kernel-kb/records/2026-11-26_gfx803-full-forward_attempt01.md`.
- **Hypothesis:** the verified single-token sublayers compose across all 56 executions and the head; the resulting
  logits pass the held-out KL/top-1 gate and repeated runs are bit-identical.
- **Setup:** CHERRY release build (clean, no warnings), binary sha256
  `7bc03b0fb4bee81c18096769d673ee0f0e739de6038ede4a4aa63e81fde49e56` on CHERRY and AUX1 card A (`06:00.0`),
  `scp target/release/aux-sensenova-vulkan aux:~/sensenova/bin/`. Dumps `~/sensenova/refs/layers`, gate cases
  `~/sensenova/refs/ref/`, `timeout 2400` per case, `ours/*.f32` deleted after each scoring.
- **Bugs found and fixed, in discovery order:** (1) the first block-wise attention rewrite reduced the per-lane V
  accumulator across the workgroup, giving every 4-wide output chunk the same vector (`attn_pregate` rel_l2 ~1);
  (2) the original `score[64]` decode path silently ignored keys beyond 63 — fatal for the 7584-token case;
  (3) all 14 full-attention executions pushed the pool base address instead of their own slot, so their K/V rows
  collided and chain 0-27 first diverged at exec 27 pos 0 (rel_l2 0.19); (4) executions 27 and 51 are **kind 2**
  in the GGUF's `sensenova_loop.mhc.layer_kinds` (not kind 4 as `refs/graph-names.md` claimed): `l_out` is the mean
  of both streams; (5) `AttnHalf::reset` reset only slot 0, now every execution's slot; (6) scratch rows were
  indexed by absolute `pos`, which overruns the 24-row buffers in long decodes, now `pos % 24`.
- **Result:** `layer-check --part chain --layers 0-55` PASS: 56 layers × 24 positions × 281 compared tensors,
  worst `l_out` rel_l2 **3.050e-3** (`l_out-55`), `result_norm` 3.055e-3, `result_output` KL mean 3e-6, top-1
  100 %, `bad=0`. `l_out` worst-case growth: 1.8e-6 (0-2) → 3.6e-4 (3) → 4.1e-4-1.4e-3 (4-26) → 2.1e-3
  (27-51) → 2.3e-3-3.1e-3 (52-55), all inside 1e-2. Gate (`engine/kl-gate.md`): 32/32 cases scored; tune
  position-weighted mean KL **4.3e-5**, top-1 **99.91 %**; heldout mean KL **2.7e-5**, top-1 **99.92 %** —
  both far inside ≤ 0.01 / ≥ 97 %. Worst case by KL mean: `t_summary_01` 2.54e-4 (max 0.170 at one position),
  then `h_tool_01` 9.8e-5 and `h_long_01` 9.7e-5. Median ms/token 121.82-124.40 for prompts ≤ 2286 tokens,
  **166.60** for `h_long_01` (7584 tokens). Determinism: `h_physics_01` and `h_tool_02` (held-out, short and
  635-token GDN-heavy) each run twice in fresh processes → f32 outputs **bit-identical** (`cmp -s`).
- **Verdict:** ADOPTED as the correctness oracle for the whole 56-execution decode + head. Held-out gate PASS
  (KL 2.7e-5, top-1 99.92 %), chain 0-55 PASS at 3.05e-3, one CB per token, deterministic.
- **Why / reopen:** correctness only: 122-167 ms/token is well outside the byte-roofline target (~42 ms) and the
  fork's 15.6 tok/s; the next expedition must cut dispatch count, not change the verified math. Reopen if the
  GGUF's `mhc.layer_kinds`, KV quant format, scratch layout or head norm changes, or when prefill/batching lands.
- **Commit:** n/a (supervisor commits)

## L-012 · W6.3 Coherence of our own generation (P6 gate, part 2)

- **Date:** 2026-11-26
- **Change:** Added `src/generate.rs` and the `generate` CLI to `aux-sensenova-vulkan`: SDK tokenizer
  (a `tokenizer.json` rebuilt from the pinned GGUF's BPE vocab/merges into `engine/refs/tokenizer.json`),
  SDK sampler (temp/top-p/seed), one-token-at-a-time `Model::forward_token`, `<|im_end|>` stop, raw
  detokenized output and tok/s; a `pos` progress line every 512 tokens was added for long-run diagnosis.
  Added `engine/refs/coherence/cases.json` (the reference probe's 8 cases × thinking on/off), 16 rendered
  prompts, 32 raw answers and the human judgement in `engine/refs/coherence-core.md` /
  `engine/refs/coherence-core/`.
- **Hypothesis:** answers generated by our own core and tokenizer are as coherent as the fork's; greedy decoding
  follows the fork's text except for expected late KL-level divergences.
- **Setup:** CHERRY release build; binary sha256
  `4e9349229ebb752431372d7a34ea55e756d8cc12895dacc5b8a1666b48b2b2ac` for the 28 short cases, then
  `e779d810af57a8a33ab97a0e9dc93b57af2c4b53660029863be4ab49e5c5d989` for the four long-summary cases
  (only the progress line differs). Deployed with
  `scp target/release/aux-sensenova-vulkan aux:~/sensenova/bin/`; AUX1 card A (`--device 06:00.0`), model
  `SenseNova-Loop-9B-8GB-v3.gguf`. 8 cases × {greedy, sampled} × {think 2048, nothink 768}. All 16 rendered
  prompt token sequences match the fork's `llama_tokenize` exactly.
- **Result:** 32/32 outputs read in full: **29 coherent, 3 degraded, 0 broken** (fork: 26/6/0). All three
  degraded variants are the Polish ones already degraded in the reference (same class; two byte-identical or
  sharing the exact offending quote); no NEW problem. Three reference problems are gone (mangled Polish in
  `multilingual__sampled__nothink`, "spirl"/unfinished edit, and the spurious Stephen King refusal).
  Greedy determinism: 7/16 byte-identical to the fork's reasoning+content, minimum common prefix 116 chars,
  no early (<100 char) divergence. Throughput: greedy 6.12–6.37 tok/s short / 3.96–3.98 tok/s at 7437-token
  prompts; sampled 5.24–5.34 / 3.58–3.60 tok/s.
- **GPU hang:** `long_summary__greedy__think` hit `fence wait: A wait operation has not completed` after
  ~24–26 min (>7.6k tokens) on three attempts. Each was followed by the prescribed 8-minute pause; a driver
  recovery took ~68 s; the fourth attempt produced all 879 tokens. Intermittent, not reproducible on demand.
- **Verdict:** ADOPTED — P6 coherence gate PASS: no NEW problems relative to the fork, and every greedy answer
  is coherent unless the fork's same variant was degraded in the same way. Reopen if the tokenizer, chat
  template, sampler or forward graph changes.
- **Commit:** n/a (supervisor commits)

## L-013 · W6.4 intermittent compute-ring hang: telemetry, progress journal and hardware/code isolation (diagnosis only)

- **Date:** 2026-11-26
- **Change (diagnostic instrumentation only, no kernel/math/pipeline change):** `engine/src/progress.rs` adds
  `--progress <path>` to `forward` and `generate`: one `BEGIN` line before each token's submit and one `DONE` line
  after its fence, with wall time, GPU-only ms, dispatch count and the last pipeline name. Every line is flushed;
  `sync_data` every 16 lines. `Rec::last` records the last dispatched pipeline per command buffer (one assignment
  per dispatch, no per-dispatch I/O). AUX1 `~/sensenova/hang/telemetry.sh` logs card A sensors every 5 s with
  `sync -f`, so the tail survives the reboot.
- **Setup:** CHERRY release build, no warnings; binary sha256
  `295d1d906a9c2c322304f58c87580be4b4931ed2428aa9778899715b191e70c6` deployed as
  `~/sensenova/bin/aux-sensenova-vulkan-w64`; AUX1 card A (`06:00.0`, 100 W cap), pinned GGUF, 12,000-token input
  (`h_long_01.tokens` concatenated twice, truncated to 48,000 bytes). Smoke `forward` on 8 tokens produced
  16 journal lines and the same logits path.

| Run | Length | Hang | Last progress line | Elapsed | Edge temp | Power W avg / max | Clocks |
|---|---|---|---|---|---|---|---|
| H1 `mem-bw`/`fma-peak` alternated | 10,179 probe pairs, 35 min | **no** | n/a (probes have no journal) | 2,100 s | 48-64 C | 74.7 / 92.6 | sclk 1360 MHz, mclk 2000 MHz throughout |
| C1 `forward` 12k, 100 W | 8,492 / 12,000 tokens | **yes**, `fence wait: A wait operation has not completed` | `BEGIN pos=8492 token=2943 wall_s=1825.614 dispatches=1474 last=mmv6` | 30.4 min | 54-60 C (58-59 C last 3 min) | 73.6 / 88.8 (74.8 last 3 min) | sclk 1360 MHz throughout |
| C2 `forward` 12k, 100 W | 8,401 / 12,000 tokens | **yes**, same error | `BEGIN pos=8401 token=279 wall_s=1875.321 dispatches=1474 last=mmv6` | 31.3 min (69.3 s cold setup) | 49-60 C (57-59 C last 3 min) | 73.4 / 89.3 (73.6 last 3 min) | sclk 1360 MHz throughout |

- **Kernel evidence:** at 13:33:53 UTC `amdgpu 0000:06:00.0: ring comp_1.3.0 timeout, signaled seq=40854,
  emitted seq=40855` (C1); at 15:14:05 local `ring comp_1.1.0 timeout, signaled seq=8415, emitted seq=8416` (C2);
  both with `GPU recovery disabled`. After the Vulkan error each process wedged in `D dma_fence_wait_any_timeout`
  (`kill -9` ineffective), so AUX1 was rebooted manually to continue and to leave the GPU clean. The udev rule
  restored the 100 W cap automatically after each reboot; no power setting was changed by this work.
- **Telemetry limits:** this kernel exposes only `temp1_input` (edge) on card A; junction/mem sensors are absent.
  `power1_average` is absent, so `power1_input` (PPT in µW) is logged and converted to W. Clocks were pinned at
  the top p-state throughout both hangs, and power dropped to a flat 58.63 W after each hang (idle/stall).
- **Per-token trend:** ms/token rose smoothly with context (C1: 119.32 mean over the first 100 tokens, 222.27 over
  the last 100, max 223.6); no spike at the hang. Every completed token in both runs had the same 1,474 dispatches
  and the same last pipeline (`mmv6`), so the journal identifies the position but not a unique failing dispatch.
- **Verdict:** in favour of a **code/path issue, not power or thermal**: two fresh processes hung 91 tokens apart
  (8,401 vs 8,492, ~1 % of the input) and ~30-31 min in, while a 35 min hardware-only soak at a *higher* temperature
  peak (64 C vs 60 C) and power peak (92.6 W vs 89.3 W) completed 10,179 probe pairs cleanly; neither hang had a
  temperature or power ramp before it. Step 6 (85 W cap) was skipped: no power/thermal evidence. No fix attempted;
  the supervisor decides. Next diagnostic would be a bisect/dispatch dump up to the hung position.
- **Reopen if:** the model, KV layout or pipeline is regenerated, or a future power-cap experiment contradicts the
  flat telemetry.
- **Commit:** n/a (supervisor commits)

### L-013 supervisor follow-up (2026-11-26): root cause, fast repro and fix

- **Journal forensics:** boots `-5..-1` on AUX1 (three W6.3 hang boots, C1, C2) contain **no**
  `VM_CONTEXT1_PROTECTION_FAULT`, `retry page fault`, `GCVM_L2_PROTECTION_FAULT` or faulting-address line; each ends
  with only `ring comp_1.x timeout, signaled seq=N, emitted seq=N+1` and `GPU recovery disabled`. No out-of-bounds
  address existed to map. `hang-probe` now prints every allocation's GPU address range at startup (weights
  `0x0000000100200000..0x0000000228375c00`, all KV/GDN/scratch slices) into its journal for future correlation.
- **Audit:** `attn_kvq` writes `pool + pos*1088` and `attn_decode` reads with `u64` addresses and `u32` block counters;
  scratch rows are `pos % 24`; `attn_rope` uses `float(pos)`; GDN/head/matvec have no position-dependent offsets; push
  constants are 256 bytes with 64-bit addresses. No 16-bit or 32-bit overflow exists for `pos <= 12000`, and no shader
  loop is data-dependent. `attn.rs:407`'s `pos*8192` host readback is only used by the 24-position `layer-check`, not
  the decode path.
- **Fast repro:** new `hang-probe --device --model --pos-from --pos-to --step` fills KV with random valid q8_0 blocks
  and GDN state/conv with small f32 noise, runs one token per position with a 10 s fence timeout, and journals
  positions, dispatch counts, per-execution dispatch ranges and the last pipeline. Debug switches added: `--tokens`
  (replay real token ids), `--ctx`, `--warm`, `--warm-dispatch`, `--step-from` (per-dispatch submit), `--exec-boundary`
  (per-execution submit), `--step/--pos-*` sweeps.
- **Fast experiments on card A (all clean):** 0..8192 step 64 (129 tokens); 8000..12000 step 16 (251); 8200..8600
  step 1 (401); exec-3-only 0..12000 step 1 (12,001); 8,192 warm CB submits; 8,192 warm submits × 1,474 dispatches;
  8000..8600 step 1 with real token ids and ctx 12,000; 0..8600 step 1 random state (8,601 normal full-token
  submissions); 0..8600 real tokens with per-dispatch submits; 0..8600 real tokens with per-execution submits.
  Random state never hung regardless of position or submission count; real accumulated KV/GDN state hung only with
  the original single long command buffer per token.
- **Root cause:** with real state past ~8.4k tokens, a single 1,474-dispatch command buffer intermittently stops the
  RADV compute ring (120 s fence wait → `ring comp_1.x timeout`). Submitting at 56 execution edges with a fence each
  removed the hang in an 8,601-token real-token run. Per-dispatch and per-execution boundaries both mask it, so no
  single shader dispatch could be isolated; there is no VM fault, no data-dependent loop and no thermal/power ramp.
  This is a long-CB/driver-state hazard, not an out-of-bounds access or a power problem.
- **Fix:** `Model::forward_token` now submits and waits at every execution edge (~0.8 % slower in the 8,601-token A/B)
  instead of one 1,474-dispatch CB; dispatch counts, phase marks and the last pipeline survive the boundaries, and
  `forward`/`generate` skip the redundant empty outer submission while reporting full token wall time. No shader or
  model math changed. Final diagnostic binary sha256 `f939be023634819332953981f0b1ffd3a3df828c2665ccc689e70fe851e4c925`.
- **Verification:** (a) `hang-probe` 0..11999 step 1 with real token ids on the production path: **12,000/12,000 OK,
  no hang** (2,464.8 s); (b) real 12,000-token `forward` with telemetry: **rc=0**, 2,909.9 s, median 199.67 ms/token,
  edge 50-60 C, power avg 74.61 W / max 88.04 W, 100 W cap, sclk 1360 MHz throughout; (c) `layer-check --part chain
  --layers 0-55`: **PASS** (56 layers, 24 positions, 281 tensors, worst `result_norm` 3.055e-3, `result_output` KL
  3e-6, top-1 100 %); `t_prose_01` KL mean **7e-6**, top-1 **100 %**, 0 non-finite rows — unchanged.
- **Reopen if:** a regenerated model/KV layout changes the long-CB behavior, or the hang returns with execution-edge
  submissions on a different card.


## L-014 · W7.1 prefill GEMM (Q4_K / Q5_K / Q6_K / Q8_0 / IQ4_XS) and selftest-gemm

- **Date:** 2026-11-26
- **Change:** `shaders/gemm2.comp` ports inkling2's dense GEMM tiling (128 rows × 128 tokens × K step 16,
  256 threads, 8×8 accumulators per thread) to our push constants; X/Y are token-major f32 (`[T][K]`,
  `[T][M]`, documented in the shader header). IQ4_XS uses our mmv6 decode with the 16-value codebook staged
  in LDS. `dq.glsl` gains an overridable IQ4 codebook read and a corrected IQ4_XS nibble/part addressing
  (`q = blk+8+16*sub+8*(part&1)`, `sh = 4*(part>>1)`; the old form failed the oracle at err ~1).
  New `engine/src/gemm.rs` (`Gemm::record`) and `selftest_gemm::run` behind the `selftest-gemm` CLI command.
  No MoE / split-K / dq16 / tick support: those stay in inkling's kernel.
- **Result:** CHERRY `cargo build --release -p aux-sensenova-vulkan` clean. AUX1 card A, 3/3 fresh runs:
  15/15 distinct (type, rows, cols) shapes PASS at T ∈ {1, 7, 64, 512}, worst rel err 5.36e-6 vs SDK
  dequant + f64 dot, threshold 1e-4. At T=512: 76-3103 GFLOP/s per shape (1.4-57.6 % of 5.39 TFLOPS);
  decode-weighted 13439.5 GFLOP / 5767.81 ms over 435 GEMMs/token = 2330 GFLOP/s = **43.23 %**
  (runs 43.27 / 43.19 / 43.23 %, spread 0.18 %). `RADV_DEBUG=shaders` shows 1024 `v_mac_f32_e32` and
  zero `v_mul_f32` / `v_add_f32` / `v_fma_f32` in every gemm2 hot block, including IQ4_XS. `selftest-mmv`
  unchanged: 15/15 PASS, 47.42 % of the bandwidth ceiling.
- **Verdict:** ADOPTED as an available kernel; not yet wired into the layer forward path (separate work item).
  See kernel-kb `records/2026-11-26_gfx803-prefill-gemm_attempt01.md`.
- **Commit:** n/a (supervisor commits)


## L-015 · W7.2 full batched prefill through 56 executions (equivalence with decode)

- **Date:** 2026-11-26
- **Change:** New `engine/src/prefill.rs` (`Prefill::exec`, `Model::prefill_chunk`) processes T prompt tokens in
  one chunk: all 4096/8192/12288-wide projections use the W7.1 `Gemm`, while norms, gates, SwiGLU, adds, RoPE,
  Hadamard, q8_0 KV store and causal attention use the decode shaders with a trailing row stride and a `BATCH=1`
  specialization (`BATCH=0` keeps every decode pipeline byte-for-byte unchanged). GDN conv/delta recurrence and
  mHC route/merge advance one token at a time in dispatch order (decode-equivalent), while their wrapped sublayers
  run batched. `forward` gains `--prefill-chunk T` (0 = unchanged decode) and `--prefill-all-logits` (batched head
  GEMM in 32-row sub-batches, for the KL gate). `generate` gains `--prefill-chunk T` for prompt prefill followed by
  decode sampling.
- **Hypothesis:** GEMM summation order is the only difference from decode; leaving KV/q8_0, GDN state, conv state
  and both mHC streams in exactly the decode order makes T decode steps and one T-token chunk state-identical.
- **Setup:** CHERRY release build, AUX1 card A (`06:00.0`), pinned GGUF and the ref fork logits/tokens under
  `/home/vene/sensenova/refs`. T ∈ {1,2,7,64,512}; cases t_py_01, h_de_01, h_tool_01, t_summary_01.
- **Result:** Build clean. `layer-check --part chain --layers 0-55`: **PASS** in 2/2 fresh processes (281 tensors,
  worst `result_norm` 3.055e-3, `result_output` KL 3e-6, top-1 100 %). Equivalence at T=64, 2 fresh runs per case
  (KL vs decode / top-1 / KL vs fork): `t_py_01` 1.3e-5 / 100.00 % / 1.4e-5; `h_de_01` 4e-6 / 99.83 % / 6e-6;
  `h_tool_01` 3.0e-5 / 99.34 % / 8.6e-5; `t_summary_01` (ref window = last 1024 positions) 4.6e-5 / 99.90 % /
  2.76e-4. Every row finite, both rounds bit-identical. Chunk boundaries on `h_de_01` T=7/64/512 all give the
  same 4e-6 / 99.83 % and 6e-6 / 99.83 % (no conv/pos off-by-one). Untuned prefill of a 4k-token prompt at T=512:
  **25.58 tok/s** (median chunk 20,232 ms). Generate continuation (32 greedy tokens, 2 prompts): after prefill the
  output is **byte-identical** to the pure-decode generate path for `t_py_01` and `h_de_01`.
- **Verdict:** state-equivalent batched path adopted; the strict KL ≤ 1e-5 vs decode is met only by `h_de_01`
  (other cases differ by GEMM-vs-mmv6 dequant rounding through the recurrence; top-1 ≥ 99.3 % everywhere). Fork
  KL ≤ 1e-4 holds except `t_summary_01`, whose P6 decode baseline is itself 2.54e-4 on that window. See kernel-kb
  `records/2026-11-26_gfx803-prefill-full_attempt01.md`.
- **Commit:** n/a (supervisor commits)
