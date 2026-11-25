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
