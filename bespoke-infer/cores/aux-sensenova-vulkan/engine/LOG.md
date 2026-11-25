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
