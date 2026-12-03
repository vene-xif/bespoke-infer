# Implementation Spec: Optimal Hybrid Prompt Caching (QSA + Dense VRAM KV)

## Goal
Overhaul sequence state storage, checkpointing, and rollback in `bespoke-infer/cores/cherry-inkling2-vulkan/` so that **both** QSA (`--qsa --ram-kv`) and Dense VRAM KV (QSA OFF) modes are:
1. **Immune to checkpoint starvation** (no fixed-slot hard refuse; byte-budgeted pageable RAM with smart eviction + tiny-prompt filter).
2. **GTT-safe** (move `Ckpt`, `dstate`, `Parked.state`, and `QsaSnap` out of pinned Vulkan GTT into pageable host RAM via reusable DMA staging buffers).
3. **Memory- and bandwidth-efficient** (window-trimmed SWA + live KVarN tail copies: `412.66 MiB → ≤ 180 MiB`, `-56%`).
4. **Instant on short rollbacks** (conv-only `Short` checkpoints of `3.66 MiB` [+ `1.125 MiB` QSA tail] for same-slot rollbacks `d <= 1056`, e.g., mid-turn interrupts).
5. **100% bit-exact** under both `--qsa --ram-kv` and dense VRAM KV modes.

---

## Files to Modify
- `bespoke-infer/cores/cherry-inkling2-vulkan/engine/src/engine.rs`
- `bespoke-infer/cores/cherry-inkling2-vulkan/engine/src/kv.rs`
- `bespoke-infer/cores/cherry-inkling2-vulkan/src/serve.rs`
- `bespoke-infer/cores/cherry-inkling2-vulkan/src/main.rs` (if CLI/startup log or selftest hooks need updating)
- `bespoke-infer/cores/cherry-inkling2-vulkan/src/selftest.rs` (add parity & starvation tests)

*(Do NOT touch `/mnt/dura/inkling/lkg-L013/`, do NOT run full-model GPU tests while `inkling2-bespoke.service` is running — the supervisor will run GPU verification after `cargo build --release` succeeds.)*

---

## Detailed Design

### 1. Reusable DMA Staging Buffers in `Engine` (`engine.rs`)
Follow the existing `snap_stage` pattern (`engine.rs:5794-5812`):
- Add a reusable `state_stage: RefCell<Option<Slice>>` (allocated from `host_arena` or a `Place::Readback` arena for `HOST_CACHED` fast CPU reads — check `gpu.rs:303-306`: `Place::Readback` is `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED`, ideal for both `save` and `restore`! Verify whether `Place::Readback` supports `TRANSFER_SRC | TRANSFER_DST` in `gpu.rs`; if so, use a small `readback_arena` or existing `rb` arena for `state_stage` and `qsa_stage`; otherwise use `host_arena`).
- Helper `fn state_stage(&self, bytes: usize) -> Result<Slice>`: allocates/grows power-of-two (or exact needed size rounded to 4 MiB) once and reuses it. Maximum size is `<= 192 MiB` (for trimmed full state) or `<= 100 MiB` (for QSA snap).
- Note: `state_stage` can be shared by both state save/restore and QSA save/restore (they are never concurrent since GPU ops are serialized on `&Engine`), keeping total staging GTT to a **single `~192 MiB` buffer**!

### 2. Window-Trimmed `StateSnap` in Pageable Host RAM (`engine.rs`)
Define:
```rust
pub struct StateSnap {
    pub pos: usize,
    pub n_swa: usize,           // pos.min(1024)
    pub swa_bytes: usize,       // 40 * pair_bytes(n_swa) (or exact packed layout)
    pub tail_start: usize,      // min(sealed[0..ntslots]) clamped to pos
    pub tail_len: usize,        // live cycling tail cells: pos.saturating_sub(tail_start.max(128))
    pub sealed: [u32; 8],
    pub bytes: Vec<u8>,         // pageable host RAM: [swa | conv (3.66 MiB) | tail_sink (128 cells) | tail_live]
}
```
Carefully verify the exact device memory layout of `c.rings`, `c.conv`, `c.tail`, `c.sealed` in `engine.rs`:
- **SWA rings (`c.rings`)**:
  - Layout: check how `c.rings` is indexed for `(res, swa_layer, K/V, cell_idx)` in `engine.rs` (search `c.rings` allocation and `record_state`).
  - Live cells for frontier `pos`: `n_swa = pos.min(1024)`. If `n_swa > 0`:
    - Start logical position `p0 = pos - n_swa`.
    - Ring start cell `c0 = p0 % RING`.
    - Range 1: `len1 = n_swa.min(RING - c0)` cells at `[c0 .. c0 + len1)`.
    - Range 2 (if `len1 < n_swa`): `len2 = n_swa - len1` cells at `[0 .. len2)`.
  - On **save**: record `cmd_copy_buffer` for Range 1 (and Range 2 if non-empty) for each of the 40 SWA layers (and K/V planes according to `kvf.pair_bytes` layout — BE 100% EXACT about whether K and V are interleaved per cell or planar per layer! Inspect `kvf.pair_bytes` and `attn2`/`kv_commit` layout carefully!).
  - On **restore**: record `cmd_copy_buffer` back to the EXACT same `[c0 .. c0 + len1)` and `[0 .. len2)` offsets in the destination resident slot `res`!
- **Conv states (`c.conv`)**:
  - `48` slots × `cper = 3 * CONV_C * 4` = `3,833,856 B` (`3.66 MiB`).
  - Save/restore all 48 slots identically to current `record_state`.
- **KVarN f16 tail ring (`c.tail`)** (when `c.kvf.ntslots() > 0`):
  - Read `sealed[0..8]` from host-visible `c.sealed` (`c.sealed.read(...)` or slice read — verify how `c.sealed` is read/written in `engine.rs`!).
  - Check `tail_idx` in `engine.rs` / shaders to be 100% sure of the exact layout:
    - `128` pinned sink slots at cell indices `0 .. 128` (for `pos.min(128)` cells; always save `pos.min(128)` cells from `0..`).
    - Cycling slots at cell indices `128 .. tail_cap` (`cycle = tail_cap - 128`):
      - Let `s_min = sealed[0..ntslots].iter().copied().min().unwrap_or(0) as usize`.
      - Also check if any shader reads below `s_min` or `pos - seal_lag` — to be 100% bit-exact, check what `attn2` / `attn3` / `attn_pf` / `kv_commit` read from `c.tail`! Specifically: `s_min` is the minimum `sealed` frontier across the `ntslots` full-attention layers. All positions `< s_min` (except sink `0..128`) are read from pool tiles, while `[s_min.max(128) .. pos)` are read from `c.tail` at `128 + ((p - 128) % cycle)`.
      - If `pos > 128` and `s_min < pos`: let `t0 = s_min.max(128)`, `t_len = (pos - t0).min(cycle)`. Copy the 1 or 2 contiguous wrap ranges in `[128 .. tail_cap)` for each `(tslot, plane)`!
      - On **restore**: copy back to the exact same cell indices in `c.tail` and write `snap.sealed` to `c.sealed`!
- **`sealed` (`c.sealed`)**:
  - Save `[u32; 8]` into `StateSnap.sealed`, restore on restore.
- **Methods on `Engine`**:
  - `pub fn save_state_snap(&self, res: usize, pos: usize) -> Result<StateSnap>`
  - `pub fn restore_state_snap(&self, res: usize, snap: &StateSnap) -> Result<()>`
  - `pub fn save_short_snap(&self, res: usize, pos: usize) -> Result<ShortSnap>` (saves ONLY `conv` 3.66 MiB + `sealed` 32 B + optional QSA `kt` tail 1.125 MiB if QSA armed & `pos % 4 != 0`!)
  - `pub fn restore_short_snap(&self, res: usize, snap: &ShortSnap) -> Result<()>` (restores ONLY `conv` + `sealed` + optional QSA `kt` tail, leaving SWA rings, tail ring, pool pages, and QSA `kc` untouched in-place!)
  - Update `copy_pages_state` (or split `park`/`unpark` to copy pages into `hpages` + call `save_state_snap`/`restore_state_snap` — clean and simple!).

### 3. Pageable `QsaSnap` (`engine.rs` + `kv.rs`)
- Change `QsaSnap` so `keys: Vec<u8>` and `tail: Vec<u8>` live in **pageable host RAM** (instead of `Slice` from `host_arena` GTT!):
  ```rust
  pub struct QsaSnap {
      pub pos: usize,
      pub nblk: usize,
      pub keys: Vec<u8>, // QSA_NFULL * nblk * QSA_DIDX * 2
      pub tail: Vec<u8>, // QSA_NFULL * QSA_TAIL * QSA_NEMBD * 4 (1.125 MiB)
  }
  ```
- `qsa_save_snap(&self, res: usize, pos: usize) -> Result<QsaSnap>`:
  - Uses the reusable staging buffer (`state_stage(total_bytes)`) to DMA `q.kc` (first `nblk` blocks per layer) + `q.kt` (all `QSA_TAIL` slots per layer) from device → staging → `Vec<u8>`.
- `qsa_restore(&self, res: usize, snap: &QsaSnap) -> Result<()>`:
  - Copies `snap.keys` + `snap.tail` into `state_stage` → DMA staging → `q.kc` + `q.kt`, then arms `qsa_frontier[res]` = `snap.pos` and `qsa_disarmed[res]` = `false`.
- Remove `Kv::qsa_free` (Rust `Drop` automatically frees `Vec<u8>` when `Rc<QsaSnap>` refcount hits 0 — zero GTT bump-arena leak!).
- Track `qsa_bytes` (or include `snap.byte_len()` in `state_bytes` accounting) so QSA snapshots are properly budgeted alongside state snapshots!

### 4. `CkptKind` (`Full` + `Short`) & Byte-Budgeted Eviction (`kv.rs` + `serve.rs`)
- In `kv.rs`:
  ```rust
  pub enum CkptKind {
      Full {
          state: StateSnap,
          qsa: Option<Rc<QsaSnap>>,
      },
      /// Valid ONLY while seq.res == Some(res_slot) and seq.tokens.len() - pos <= 1056
      /// (and QSA still armed on res_slot if QSA enabled). Dropped on detach/park.
      Short {
          conv: Vec<u8>,
          sealed: [u32; 8],
          qsa_tail: Option<Vec<u8>>, // 1.125 MiB kt tail if QSA armed at save time
          res_slot: usize,
      },
  }
  ```
- **Accounting & Budget**:
  - Replace `Kv::states: HostSlots` with `state_bytes: usize` and `state_cap: usize`.
  - Default `state_cap`: `CHERRY_STATE_RAM_MIB` env var, defaulting to `4096 MiB` (4 GiB of pageable host RAM — holds ~22 full trimmed checkpoints or hundreds of short ones, while using only `~192 MiB` of GTT!).
  - Keep `--state-slots` CLI argument accepted in `main.rs`/`serve.rs` without error (if `CHERRY_STATE_RAM_MIB` is unset, we can use `4096 MiB` or `max(state_slots * 200 MiB, 2048 MiB)` so existing configs get generous pageable RAM automatically; log the pageable state budget at startup!).
  - `Seq.dstate: Option<StateSnap>` and `Parked.state: StateSnap` live in pageable RAM and are counted in `state_bytes`.
- **Smart Checkpoint Admission & Eviction (`kv.rs`)**:
  - **NEVER** hard-refuse `checkpoint()`!
  - In `checkpoint_full(e, i)` and `checkpoint_short(e, i)`:
    - Skip if `pos < 16` (or `< min_ckpt_pos`, default `512` for `Full`, `16` for `Short` — tiny prompts `< 512` can still get a 3.66 MiB `Short` ckpt if needed, or skip `Full` below `512`!).
    - Keep up to `ckpts_per_seq` (e.g. `4`) `Full` checkpoints and up to `4` `Short` checkpoints per sequence.
    - Before/after adding, while `self.state_bytes > self.state_cap`:
      1. First evict the oldest **intermediate** checkpoint (`ckpts.len() >= 2`) of the LRU idle sequence (protects every sequence's latest checkpoint!).
      2. If still over cap, evict the oldest checkpoint of an idle sequence with the **smallest `pos`** (FlashStates cost-benefit: a 20-token helper sequence loses its checkpoint before a 100k-token main session!).
      3. If still over cap and `self.seq(i).ckpts.len() >= 2`, evict this sequence's own oldest checkpoint.
      4. Never evict the sole latest checkpoint of a busy sequence or fail `detach_slot`!
- **In-Place Rollback (`kv.rs::rollback`)**:
  - Given target `pos <= seq.tokens.len()`, let `d = seq.tokens.len() - pos`.
  - Find the highest checkpoint `c` with `c.pos <= pos` that is **eligible**:
    - `CkptKind::Full { .. }` is ALWAYS eligible.
    - `CkptKind::Short { res_slot, .. }` is eligible **IFF** `seq.res == Some(res_slot)` AND `(seq.tokens.len() - c.pos) <= 1056` AND (!e.qsa_enabled() || (e.qsa_stream(res_slot).1 && e.qsa_stream(res_slot).0 as usize >= c.pos)).
  - If the best eligible checkpoint is `Short`:
    - Call `e.restore_short_snap(r, ...)` (restores ONLY `conv` + `sealed` + `qsa_tail` if QSA enabled!), call `self.truncate(e, i, c.pos)` (which rewinds `qsa_advance(r, c.pos)`, `meta_end`, and releases pages `>= c.pos` with COW of partial page!), and return `Ok(c.pos)`!
    - Note: if `c.pos % 4 == 0` and QSA is enabled, `qsa_advance(r, c.pos)` alone is even sufficient, and restoring `qsa_tail` makes non-4-aligned `c.pos` 100% bit-exact too!
  - If the best eligible checkpoint is `Full`:
    - Restore `StateSnap` + `QsaSnap` (if QSA enabled) + `truncate(e, i, c.pos)`, return `Ok(c.pos)`.
  - On `detach_slot` / `park`:
    - Drop all `CkptKind::Short` checkpoints on sequence `i` (since its resident slot is being vacated).
    - `fork` ONLY considers `CkptKind::Full` checkpoints (cross-slot fork requires full state).
- **Checkpoint Triggers (`serve.rs:729-738`)**:
  - At `prev_turn_start` / `turn_start` / `prompt.len()`:
    - Always take a `Short` checkpoint (`3.66–4.8 MiB`, `< 1 ms`) if `at >= 64`.
    - Take a `Full` checkpoint if `at >= 512` AND (`at == a.job.prompt.len()` OR distance from last `Full` checkpoint `>= 2048`).
  - Also in `admit()` (`serve.rs:1077-1098`):
    - When evaluating `fork` vs `take` (same-sequence rollback):
      - Currently `fork` only checks `Full` checkpoints across all sequences, while `take` checks an idle sequence `i` that can roll back to its best eligible checkpoint (`Short` or `Full`)!
      - **IMPORTANT**: Make sure `admit()` compares the **best rollback position** of `take` (including its `Short` checkpoints if `s.res.is_some()`!) against `fork` — do NOT let a `fork` at `21,331` beat a `take` that can roll back in-place via a `Short` checkpoint at `98,975`!!
      - Specifically: in `admit()`, for an idle sequence `i`, compute `best_ck_pos` (max of eligible `Full` and same-slot `Short` checkpoints `<= l`). If `take` has `best_ck_pos > fork_pos`, prefer `take` (in-place rollback) over `fork`!

### 5. Verification Tests to Add in `selftest.rs`
Add targeted tests (callable via `selftest` CLI or `--test` filter):
1. **Trimmed `StateSnap` + `Short` Rollback Bit-Exact Parity Test (Dense + QSA)**:
   - Run a prompt, save `Short` and `Full` checkpoints at several positions (including non-4-aligned `pos % 4 != 0`!), continue for `d ∈ {8, 32, 1056}` tokens, then roll back via `Short` checkpoint and continue — assert **0 bit-diffs** (or exact greedy token match & `max |dlogit| < 1e-4`) vs a clean run without rollback.
   - Continue for `d = 1057` (> 1056) and verify `Short` checkpoint is NOT eligible and `Full` trimmed checkpoint restores with **0 bit-diffs** vs a clean run!
   - Also test `detach_slot` → `attach` with trimmed `StateSnap` (and `QsaSnap` when `--qsa` is enabled) and verify bit-exact continuation!
2. **Starvation Regression Unit Test (CPU-only `#[test]` or `selftest`)**:
   - Simulate 10 tiny 20-token sequences interleaved with a 100k-token sequence under a tight `state_cap`, verifying the 100k-token sequence ALWAYS retains its checkpoints and never falls back to 0 / oldest unrelated sequence.

## Acceptance Criteria
1. `cargo build --release -p cherry-inkling2-vulkan` succeeds with **0 warnings**.
2. `cargo test -p bespoke-cherry-inkling2` (any unit tests) passes.
3. All invariants above are cleanly implemented with zero `unsafe` UB, zero GTT leaks, and clean startup logging showing pageable state budget + staging GTT size.
4. Do NOT run full-model GPU commands (the live `:8088` server is currently running; the supervisor will coordinate stopping it safely to run GPU `selftest` and `spec-check`).
