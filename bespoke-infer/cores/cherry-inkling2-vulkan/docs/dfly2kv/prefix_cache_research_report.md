# Optimal Hybrid Prompt Caching for `cherry-inkling2-vulkan` — Research & Architecture Audit

Date: 2026-11-30. Read-only audit of `bespoke-infer/cores/cherry-inkling2-vulkan/` (working tree as of Nov 30) + 2025/2026 SOTA survey. No repo files were modified; no GPU commands were run.

Machine: RX 6900 XT — 16 GiB VRAM, ~15.6 GiB GTT, 31 GiB host RAM (owner figures).
Production config: `bespoke-infer/configs/shell-cherry-inkling2.toml` — `--slots 2 --ctx 262144 --qsa v3t --ram-kv --state-slots 32 --host-pages 4096`, KV recipe `full=kvarn6×3,kvarn5×2,kvarn5:kvarn4×2,kvarn4:kvarn4; swa=f16:f16` (KVarN tail default 2304), `draft-max 7`, worker `max_seqs: 64` (`src/serve.rs:692`), `ckpts_per_seq = 3` (`engine/src/kv.rs:190,236`).

---

## TL;DR

1. The 412 MiB state slot is 325 MiB SWA rings (40 layers × RING=2080 f16), 84 MiB KVarN f16 tail ring, 3.66 MiB conv, 32 B sealed. **≤ 44 % of the slot is actually live data at any frontier** (the SWA ring keeps 2080 cells but only `min(pos,1024)` are ever read; the tail ring cycles 2560 cells but reads only the ~383 live positions between the seal frontier and the frontier + 128 pinned sink slots).
2. Checkpoints live in **pinned GTT** (`Place::Host` = HOST_VISIBLE|HOST_COHERENT, non-DEVICE_LOCAL → amdgpu GTT domain, pages pinned into the GPU page table) only because `copy_state`/`copy_pages_state` issue raw `cmd_copy_buffer` into them. The engine already has the escape hatch: the drafter-snapshot path (`snap_stage` + `Rc<Vec<u8>>`, `engine.rs:5794-5812`, `DraftSnap` `engine.rs:1189`) is exactly the "pageable RAM + one reusable staging buffer" pattern.
3. For rollbacks of **≤ 1056 tokens**, the SWA rings (RING slack 2080−1024 = 1056) and the tail ring (intact for ≤ 2177 at seal_lag 256) are provably still correct **in place**; pool pages below L are untouched; QSA block keys below ⌊L/4⌋ are untouched. The only regions destroyed are **conv (3.656 MiB — all three history rows, kernel width 4; not 1.3 MiB)**, the 32 B `sealed` array, and the QSA raw-hidden `kt` tail (1.125 MiB). A "short checkpoint" of **~4.8 MiB + QSA keys** covers the exact Hermes mid-turn-interrupt class that cost 107 s of re-prefill.
4. The 12-slot starvation bug is arithmetic, not a leak: `checkpoint()` refuses when `states.free() <= resident + 1` (`kv.rs:606`), and unlike `detach_slot`/`park` it **never calls `prune_ckpt_for_state()`**. With `max_seqs 64`, `ckpts_per_seq 3` and 12 slots × 412 MiB, four tiny conversations (each checkpointing at `prompt.len()` with no minimum-size filter, `serve.rs:733`) saturate the pool and checkpointing dies globally.
5. SOTA (llama.cpp SWA checkpoints ∝ window only, vLLM deprioritization tiers instead of a hard gate, SGLang Unified-Radix-Cache component validators, FlashStates keep/evict-checkpoint-with-its-KV + price-based admission) all converge on: *store the reuse-valid part, evict by cost-benefit, never refuse a checkpoint outright because of a fixed slot budget*. Tiers 1–3 below map that onto our design.

---

## 1. Industry SOTA (verified against primary sources, 2025–2026)

### 1.1 llama.cpp (`llama-server`)

* **Context checkpoints** — `-ctxcp/--ctx-checkpoints/--swa-checkpoints N`, **default 32 per slot** (`common/common.h:662`, `common/arg.cpp:1689`), introduced by PR **#15293** (merged 2025-10): on prompt completion the server serializes a state checkpoint per slot; on slot restore it resumes from the checkpoint nearest the cached prompt end instead of re-processing the whole prompt.
* **Only the SWA/partial part is stored**: "A SWA checkpoint represents the state (both the KV cells and KV data) of the cache. **Only the SWA part is stored in the checkpoint**, therefore the size is relatively small (proportional to the SWA window that the model uses)" (PR #15293 description). The libllama API: `llama_state_seq_get_size_ext/get_data_ext/set_data_ext` with `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY = 1` ("work only with partial states, such as SWA KV cache or recurrent cache (e.g. Mamba)") and `LLAMA_STATE_SEQ_FLAGS_ON_DEVICE = 2` (keep state in device buffers for fast save/load) (`include/llama.h:926-937`).
* **`--checkpoint-min-step N`** — minimum spacing between checkpoints, **default 8192 tokens** (`common/common.h:664`, `arg.cpp:1697`) — checkpoints are deliberately sparse, they are turn-boundary anchors, not fine-grained snapshots.
* **`--cache-ram N`** — MiB budget for cached prompt data outside the context window, **default 8192 MiB**, `-1` unlimited, `0` disabled (`common/common.h:665`, `arg.cpp:1707`, PR #16391). Checkpoints are kept in **host RAM under this budget** with LRU-style retention; disk offload of checkpoints is an open feature request (#20697). Open #27211: fp32 recurrent-state checkpoints costing 2× more than needed, opt-in codec requested — i.e. llama.cpp's checkpoint store is plain host RAM, serialized tensors, no pinned mapping at all.
* Full-attention-only models need no checkpoints: prefix KV rows are kept/evicted by `--cache-ram` and reuse is a pure truncation (`--swa-full`, if set, keeps full SWA memory and allows branching at any past position instead of checkpointing — the same memory-vs-flexibility trade we revisit in Tier 2).

Takeaways for us: (a) checkpoint payload ∝ live window, not ring capacity; (b) host RAM, byte-budgeted, not slot-count-budgeted; (c) minimum spacing between checkpoints.

### 1.2 vLLM (Hybrid KV Cache Manager, `docs/design/hybrid_kv_cache_manager.md` @ main)

* One memory pool, one page size, **KV cache groups** per attention type (full / SWA / Mamba), block-id tables per group; group intersection computes the reusable prefix: full-attention hit scanned **left→right**, SWA hit scanned **right→left from the full hit length** ("cache hit prefix only requires the last `sliding_window_size - 1` tokens being cached").
* **SWA block recycling**: "we allocate different blocks for different tokens and **free blocks that are outside the sliding window**" — SWA memory is O(window), freed eagerly, and a freed window block returns to the same shared free queue and becomes reusable cache content (prefix-cachable) rather than dead ring slack.
* **Mamba/recurrent**: state cached **at block boundaries** ("Mamba state cached at block boundaries"); attention `block_size` is inflated until a block page ≥ a mamba state so the page sizes match (Case 4), padding where needed.
* **Eviction tiers, not a hard budget**: one `FreeKVCacheBlockQueue` with three tiers — uncached blocks at front, a **middle deprioritized FIFO tier**, LRU-cached blocks at tail. With prefix caching on Mamba groups, **superseded-state deprioritization** is on by default: the newest tip stays LRU, the immediate predecessor (`t-1`) stays in normal LRU "as a one-turn rollback fallback", and `t-2`+ tips are *demoted* — kept until the tail runs out, never refused. New checkpoints are **never blocked outright** because old ones exist; they compete by eviction order.

Takeaway: replace our `return Ok(false)` starvation gate with demotion/eviction order (vLLM's exact mechanism for the exact resource we ran out of).

### 1.3 SGLang (Unified Radix Cache, LMSYS blog 2026-08-11, PR #21206)

* **One token-keyed radix topology; FULL / SWA / MAMBA attach as `TreeComponent`s** with distinct reuse rules: FULL = path reuse (whole matched prefix); SWA = trailing-window reuse ("older SWA slots may be **empty tombstones** whose radix nodes remain in the shared topology"); MAMBA = **exact-frontier checkpoint reuse**, copied into a private request slot before mutation. Matching advances a candidate boundary only when *every* component validator accepts it. **Inkling is the flagship three-component model** (FULL+SWA+MAMBA on one tree; "Inkling day-0 support" blog 2026-07-15; URC benchmark uses Inkling-Small with `--mamba-radix-cache-strategy extra_buffer --swa-full-tokens-ratio 0.1 --mamba-full-memory-ratio 0.1`).
* **HiCache L1/L2/L3**: components carry the same prefix identity across GPU → host RAM → external store; multi-turn hit rates ~96.8–98 % with L3.
* **Session-aware eviction (PR #29173)**: requests carry a `session_id`; the reusable region of a finished turn (FULL path, SWA window, MAMBA frontier) registers a *reference*, which changes **eviction order, not pinning** — active sessions' entries are evicted last; `/close_session` drops references without deleting entries. Measured 2.9–16.6 % TTFT reduction vs plain LRU.
* FlashStates' measurement of SGLang's checkpoint policy is worth noting: checkpointing every 256 tokens yields **4.2× more checkpoints per request than vLLM at 32 sessions**, and the surplus checkpoints compete for a fixed-size state pool — "dependency misses" grow. Fine-grained placement without pricing is its own failure mode.

### 1.4 FlashStates (alphaxiv 2611.flashstate, flashstates.ai)

* Defines the **hybrid state** = (recurrent checkpoint, the KV that only it needs) and keeps/evicts it as **one unit** — the KV a checkpoint depends on is shared until the last state needing it leaves.
* **Exact-frontier capture (ASC)**: the recurrent checkpoint is taken *exactly where the next turn resumes* (request end, inside a prefill chunk, exported as a kernel side output) instead of at block boundaries — kills vLLM's "placement misses".
* **Price-based admission and eviction**: every state is priced by *measured prefill-time saved per block of memory* (priced once per model, nothing tuned per workload); a new checkpoint is admitted only if it outbids the cheapest cached one; the newest checkpoint of each session, where the next turn resumes, survives longest. On GLM-5.3-Flash: +26 % peak input throughput, up to −73 % p90 TTFT vs vLLM/SGLang at equal concurrency.

This is the direct generalization of our bug: a fixed-size state pool + admission by "is there a slot" starves deep, high-value checkpoints in favor of four 12-token ones.

---

## 2. Exact audit of `cherry-inkling2-vulkan` state & QSA

### 2.1 The 412 MiB state slot — exact bytes

`Engine::state_bytes()` (`engine/src/engine.rs:5884-5887`):
`40 * pair_bytes(RING) + 48 * 3 * CONV_C * 4 + ntslots * 2 * tail_cap * 2048 + 8 * 4`

with production values `RING = 2080` (`engine.rs:450`), `CONV_C = 6656` (`engine.rs:487`), `kswa = vswa = f16` (fmt 7: cell 256 B, no scale block), `ntslots = 8` (all eight full slots KVarN), `tail = 2304 → tail_cap = 128 + (2304+144).next_multiple_of(128) = 2688` (`tail_cap()`, `engine.rs:754`):

| region | formula | bytes | MiB | note |
|---|---|---:|---:|---|
| SWA rings | `40 × 2080 × 8 heads × (256+256)` | 340,787,200 | **325.00** | 8.125 MiB/layer; **only `min(pos,1024)` cells are ever read → 160 MiB live** |
| conv states | `48 × 3 × 6656 × 4` | 3,833,856 | **3.66** | 48 visits (8 full + 40 SWA layers each own a conv); rows = K[0,1024), V[1024,2048), post-attn[2048,4352), post-FFN[4352,6656) — 6656 = 1024+1024+2304+2304; **3 rows are the depth-3 history of the width-4 causal conv** (`conv.comp: "Causal short convolution (kernel 4)"`), so a conv restore needs all 3 rows — **3.66 MiB, not the ~1.3 MiB single-row figure in the brief** |
| KVarN f16 tail ring | `8 × 2 planes × 2688 × 2048` | 88,080,384 | **84.00** | 128 slots pin tile-0 sink (never overwritten, `tail_idx`), 2560 cycle; live reads ≈ 128 pinned + ≤ 383 unsealed (seal_lag 256 + tile remainder 127) → **~16 MiB live** |
| sealed | `8 × u32` | 32 | ~0 | per-KVarN-slot seal frontiers (`[sealed, base)` from tail, `< sealed` from pool tiles) |
| **total** | | **432,701,472** | **412.66** | matches the observed 412 MiB |

`copy_state` (`engine.rs:5891`) → `record_state` (`engine.rs:5899-5930`) copies **all five region classes** (rings, 48 conv blocks, tail, sealed) with 51 `cmd_copy_buffer` regions. The "detach ≈ 6 ms" comment in `kv.rs` is optimistic for a 412 MiB payload over PCIe (~63 ms @ gen3 ×8, ~32 ms @ 12.8 GB/s); treat 6 ms as stale.

Host-side bookkeeping (context, unchanged by rewind): `Seq.tokens/pages/spans`, QSA frontier — `truncate()` already rewinds `qsa_advance(r, len)` and the L-009 sparse `meta_end` (`kv.rs:447-460`), releases pages ≥ len with COW of the partial page.

### 2.2 Why checkpoints sit in pinned GTT

`Kv::states` / `Kv::hpages` are `HostSlots` carved from `engine.host_arena = Arena::new(Place::Host, 0)` (`engine.rs:2546`). `Place::Host` = `HOST_VISIBLE | HOST_COHERENT`, **not** `DEVICE_LOCAL` (`gpu.rs:305`): on amdgpu/RADV this lands in the **GTT domain — system RAM populated and pinned into the GPU page table** at allocation (the engine's own comment: "Host (pinned RAM) arena", `gpu.rs` `alloc`; `qsa_ram_evict` similarly calls the pool arena "pinned host arena"). Chunking: `per_chunk = (256 MiB / size).max(1)` → for `size = 412.66 MiB`, **one slot per 412.66 MiB Vulkan allocation**, `eager_first = true` pays one chunk at boot (`kv.rs HostSlots::new`).

Why it is built this way — and why that is only a convenience, not a necessity:

* **Necessity only for shader-read data.** `record_state` transfers are `cmd_copy_buffer` between Vulkan buffers, so the host side must be a device-addressable buffer. That applies, hard, to the **`--ram-kv` KV pool**: QSA attention kernels *read* pool pages by plain device address (RADV wedges the compute ring on `buffer_reference` — `qsa_ram_evict` comment / L-017), so the pool must stay GTT-mapped.
* **State slots and page/host-page snapshots are only ever *copied*, never shader-read.** The drafter path already proves the alternative: `snap_stage()` keeps **one reusable, power-of-two-grown staging `Slice`** in the GTT arena (`engine.rs:5794-5801`), `drafter_snap_issue/finish` do device→stage DMA with an async fence and then copy out to **pageable `Rc<Vec<u8>>`** (`DraftSnap.bytes`, `engine.rs:1189-1192`). Same pattern would move all 412 MiB × N checkpoint slots out of GTT at the cost of one extra CPU memcpy pass. (Note `Place::Host` mappings lack `HOST_CACHED` — a staging arena for *reads back to host* should use the `Readback` property set, `gpu.rs:306`.)
* Cost of the current design, at production flags: 32 state slots = **12.90 GiB pinned**, `--ram-kv` pool = 1024 pages × 2.8125 MiB = **2.81 GiB pinned**, `--host-pages 4096` lazy slots ≤ **11.25 GiB**, plus QSA snapshots (also `host_arena`, see 2.4) and dsnap staging. Worst-case pinned demand ≈ 27 GiB > 15.6 GiB GTT > what's left of 31 GiB RAM once the OS and model file cache are counted → the GTT exhaustion the owner hit when probing 32 slots, and the reason the slots were cut to 12.

### 2.3 In-place rewind safety (the ≤ 1056-token interrupt)

Setup: checkpoint at frontier F, roll back to L (d = F − L). The GPU ring/tail buffers are circular with per-cell overwrite `p'` destroys `p' − period`; the attention read at position p touches only the window/seal-live spans.

| region | needed at L | destroyed by appends in [L,F) iff | **in-place safe iff** |
|---|---|---|---|
| SWA rings (period RING=2080) | window cells `[max(0,L-1023), L]` | `F > (L-1023) + 2080` | **d ≤ 1056** — exactly the "RING = 1024 window + rollback slack" comment (`engine.rs:443-450`, 2080 = NMAX+32 is the binding constraint, and the slack equals 2080−1024) |
| KVarN tail ring (period 2560, cycling part) | `[sealed_end(L), L)` ≤ 383 cells (seal_lag 256 + tile remainder ≤ 127, `engine.rs:706-728`) + 128 pinned tile-0 slots (**never overwritten by construction**, `tail_idx`) | `F > (L-383) + 2560` | **d ≤ 2177** |
| full-attention pool pages | ids + content < L | — (truncate releases only pages ≥ L; regenerated ≥ L rewrites cells with the *new* continuation's values, which is correct) | always |
| `sealed` (8×u32) | the u32 values as of L | current device copy holds frontiers as of F; **no history is kept** | never in place — but 32 B, trivially carried in any checkpoint (or recomputable from the deterministic seal-lag rule; carrying is safer) |
| conv (48×3×6656 f32) | history as of L | conv state is updated in place every token (`mix_a_conv`, `conv_state` dispatch) | **never in place** — the 3.66 MiB must be stored per rollback point |
| QSA `kc` block keys (device, per-res flat array) | blocks `< ⌊L/4⌋` | appends write from block `⌊F/4⌋` downward-rewrite ≥ ⌊L/4⌋; lower blocks untouched **as long as the res slot was not handed to another sequence** (`detach_slot` gives the slot away → its appends corrupt the keys) | resident same-slot rollbacks only (the interrupt case) |
| QSA `kt` raw-hidden tail (16-slot ring, `pos & 15`) | `[⌊L/4⌋·4, L)` ⊆ `[L-3, L)` (straddling block) | `F > (L-3) + 16` | **d ≤ 12** when `L % 4 ≠ 0`; 0-aligned L: always. QSA_TAIL=16 is sized for the *draft* frontier (`T > 2W−1`, W ≤ 8, `qsa.rs:38-44`), not for rollback |

**Verdict.** For an interrupt with d ≤ 1056 (the Hermes case — turn-start checkpoints fire at every `prev_turn_start`/`turn_start`, so d is the length of the current turn + slack):
* SWA rings, tail ring, pool pages and QSA `kc` are **provably intact in place**;
* what must come from storage: **conv 3.66 MiB + sealed 32 B + the QSA snapshot** (`kt` is needed whenever d > 12 and `L % 4 ≠ 0`; and under `--ram-kv` a QSA snapshot is needed for *any* armed re-arm anyway — see 2.4).
* i.e. the brief's premise holds, with one correction: the conv payload is 3.66 MiB (kernel width 4 ⇒ 3 history rows), not 1.3 MiB (that number is one row: 48×6656×4).

What is NOT safe in place, to be explicit: (a) any rollback past 1056 tokens (SWA ring wrap — needs stored window or re-prefill of the gap); (b) the drafter state — speculation must resume from a `DraftSnap` if present or plain decode, exactly the existing L-025 F-A fallback (`dsnap_ckpt_max`, default 8192 tokens; 128 MiB/snap cap ≈ 60 k); (c) sequences whose resident slot was detached/reused (QSA `kc` corrupted → full snapshot restore as today).

### 2.4 QSA (`--qsa`) impact

**What QSA is here.** Opt-in indexer (v3t artifact): 8 full-attention layers × 4-head×128-d indexer scores every `QSA_BLK = 4`-token KV block from pre-projection hidden; top-K (defaults K=512 blocks = 2048 remote tokens + 64 local blocks + 4 sink) becomes the `attn3`/`attn_qsa` read mask; `--ram-kv` makes the KV pool a pinned host arena and *only QSA-masked passes may touch it* (`engine.rs:1518-1522`, `QSA_KVN` gate). QSA is what makes 262,144 ctx fit on the card — the gather reads ~2.3 k tokens per query instead of depth.

**GPU-side QSA caches (VRAM, not GTT).** `Qsa::cache_bytes` (≈ **301.3 MiB** at nres=2/ctx=262144/K=512 — matches the config comment "QSA (301 MiB)"): indexers 23.6 MiB (`warena`, `Place::Device` BAR-mapped), `kc` block keys 256 MiB + `kt` hidden tail 2.25 MiB + `kps` decode scratch 4 MiB in the `DeviceOnly` scratch arena, scores/sel/union scratch small. `QSA_MAX_CTX = 262144` (`engine.rs:456`).

**Host-side QsaSnap — where, and how big.** `qsa_alloc_snap` (`engine.rs:4598-4605`) allocates from `host_arena` → **GTT/pinned, not pageable**:
`keys = 8 layers × (pos/4 blocks) × 128 dims × f16 = 512 B/token`, `tail = 8 × 16 × 2304 × f32 = 1.125 MiB`.

| prefix pos | keys | + tail | total per snapshot |
|---:|---:|---:|---:|
| 20 k | 9.77 MiB | 1.125 | **10.89 MiB** |
| 100 k | 48.83 MiB | 1.125 | **49.95 MiB** |
| 200 k | 97.66 MiB | 1.125 | **98.78 MiB** |

Snapshots ride on `Ckpt.qsa` (per checkpoint), `Seq.qsa` (end-of-turn, detach/park) and forks; buffers are recycled by smallest-fit capacity match through `Kv::qsa_free` (`kv.rs alloc_qsa_snap/recycle_qsa`) — good, but the live set is what costs: `≤ 3 ckpts + 1 seq` × ≤ ~99 MiB ≈ **~0.4 GiB per 200 k-token sequence**, ×64 allowed sequences.

**Constraints QSA imposes on rollback/fork.**
* `QSA_BLK = 4`: snapshots carry **complete blocks only** (`nblk = floor(pos/4)`); a non-4-aligned L re-arms via the saved `kt` raw tail — and `qsa_snapshot_at` hard-rejects a resident donate when the source frontier has already cycled the 16-slot tail past L (`kv.rs` guard: `frontier ≤ (pos & !3) + QSA_TAIL`).
* **`--ram-kv` makes the snapshot mandatory**: `segment_cb` refuses dense passes over a host pool ("no dense fallback on a host pool", audit finding 6), so a cold-attached / rolled-back sequence without a snapshot is *disarmed* and cannot attend at all (`qsa_restore_seq`, `qsa_snapshot` returns `None` for disarmed streams → a later fork from that checkpoint errors). Correctness of L-021's disarm/re-arm discipline is load-bearing, not a perf knob.
* **QSA changes the optimal strategy — in both directions.** Against: per-checkpoint cost gains a term linear in depth (512 B/token), so the *cheap short-checkpoint* design (Tier 3) must carry ~11–99 MiB of QSA state and cannot be 3.7 MiB at 200 k; disarmed sequences must not be forked. For: block keys are a **pure function of the prefix** (RMS-norm of `wk·mean4(hidden)`), so keys of checkpoints on the same prefix are byte-identical → they can be shared/deduped (see R10), which no surveyed system does; and QSA keeps the *re-prefill after a missed rollback* itself cheap, so the value of a cached checkpoint = saved dense *prefill of pages* while the indexer still only reads ~2.3 k tokens — but re-prefill cost (the 107 s) is dominated by the dense full-depth chunk passes, which QSA does not exempt.

### 2.5 The checkpoint-starvation bug (production, `--state-slots 12`)

Mechanism, end to end:

1. Triggers (`serve.rs:733-737`): a checkpoint is requested at `prev_turn_start`, `turn_start`, and at `prompt.len()` — with **no minimum position**, so four tiny initial requests each burn a 412 MiB slot + a QSA snap; `admit()` could never use them anyway (it requires `c.pos >= 16` / `l >= 16`, `serve.rs:1081/1088/1146`).
2. Occupancy: a slot is held by every checkpoint (`≤ 3 × seqs`, `max_seqs 64`), every detached conversation (`dstate`, freed only on attach or drop), every parked conversation (`Parked.state`). Four conversations × ≤3 ckpts + dstates saturate 12 slots.
3. The gate (`kv.rs:606`): `if self.states.free() <= resident + 1 { return Ok(false); }` — reserves one detach slot per resident (+1 park). With `--slots 2` it needs `free ≥ 3`. **`checkpoint()` never calls `prune_ckpt_for_state()`** (which exists precisely for "checkpoints starve the state pool under churn", `kv.rs:862`, called only from `detach_slot`/`park` when `free == 0`), and its fallback — "reuse this sequence's oldest checkpoint" — no-ops for a sequence that has none. So once saturated, every `is_ck` trigger for every sequence returns false forever: **zero checkpoints from 21 k to 114 k tokens.**
4. Consequence at the interrupt: `admit()` finds no fork checkpoint and `ckpt_ok == false` for the takeover (`serve.rs:1188-1191`), so it takes the takeover-reset branch: `reset_res + truncate(0)` → **full 114 k-token re-prefill ≈ 107 s**.
5. At 32 slots the same workload kept `free ≥ 4` → invisible. The bug is latent in all configurations; 12 slots just made the steady state hit the gate. The budget `resident + 1` assumes `state_slots ≫ resident`; at 412 MiB/slot and a 15.6 GiB GTT budget, that assumption is unaffordable — every "SOTA" system in §1 replaces a hard refuse with an eviction/demotion order.

Secondary starvation path, same pool: `evict_one(Want::Slot)` → `detach_slot` may steal *another* sequence's oldest checkpoint, and if that fails, `park` fails, `drop_seq` **deletes the conversation entirely**. Under 12 slots, losing conversations is the terminal fallback; it should be unreachable by design.

---

## 3. Recommended design (ordered by ROI)

### Tier 1 — immediate, policy-only (serve.rs / kv.rs, no layout change)

* **R1. Never refuse outright: prune-then-checkpoint.** In `checkpoint()`, when `states.free() <= resident + 1`, call `prune_ckpt_for_state()` once (it already protects each sequence's latest ckpt) and proceed if it frees a slot; else drop the globally-LRU *intermediate* checkpoint (vLLM's deprioritization in our vocabulary). Each conversation's **latest** checkpoint is the one its next turn resumes from — it must be last to die (FlashStates' "newest per session survives longest").
* **R2. Minimum-value filter.** Skip `checkpoint()` when `pos < 16` (dead weight — admit/fork thresholds), and add a llama.cpp-style minimum spacing `pos - last_ckpt.pos >= M` (default ~512; llama.cpp ships 8192). Kills the four-tiny-prompts failure exactly.
* **R3. Budget in bytes, not slot counts.** Derive the checkpoint budget from a MiB cap (e.g. `CHERRY_CKPT_TOTAL_MIB`, like `CHERRY_DSNAP_TOTAL_MIB` already does for drafter snaps) with LRU victim selection via the existing `reserve_dsnap` pattern; keep the `resident + 1` *detach* reserve — it's the right idea, it just must not also gate admission to death.
* **R4. Detach-slot pressure valve.** A detached conversation pins a dstate slot indefinitely. Under slot shortage, prefer `drop_seq` of the LRU **disarmed/old** detached conversations (frees dstate + all ckpt slots, pages were already demoted by `park_detached`) before the current path can ever reach `reset_res` re-prefill.

### Tier 2 — memory reduction, moderate surgery

* **R5. Window-trimmed SWA + live-tail copies (`record_state` subregions).** Save/restore only the live bytes: SWA = the 1024 live cells per layer at the wrap-correct offsets (`pos mod 2080`), tail = 128 pinned + `[sealed_end, frontier)` cells; restore leaves the rest of the destination ring untouched (unreachable by window/seal masks). Slot payload 412.66 → **≈ 180 MiB (−56 %)**; detach attach (every `Want::Slot` eviction, ~every conversation handoff) gets 2.3× cheaper. This is llama.cpp's "checkpoint ∝ window" applied to our copy discipline.
* **R6. Move checkpoint/dstate/parked storage to pageable RAM + one reusable staging buffer.** Copy the `snap_stage` pattern (§2.2): `Ckpt`/`Parked` bytes become `Vec<u8>`; `copy_state`/`copy_pages_state` DMA through a single reusable, grown-power-of-two, `Readback`-flavored (HOST_CACHED) staging arena in ≤ 64 MiB chunks with one fence per batch. GTT shrinks to staging + ram-kv pool + QSA-snap (R10 shrinks the latter too), freeing the headroom that caused the 32→12 cut, and unswappable RAM returns to the page cache. Keep the **`--ram-kv` pool in GTT** — kernels read it by device address (L-017 `buffer_reference` wedge); only the copy-only buffers can migrate.
* **R7. Trim the tail ring itself? No — keep 2304, trim the copies.** The 2688-slot ring capacity is a prefill-pass invariant (`tail_cap − 128 ≥ 127 + NMAX + 256`, the L-020a3 drift bug class, `engine.rs:706-728`); shrinking it breaks the seal-lag guard. The savings live in R5's copy set, and the tail content past the seal window is reconstructible (pool tiles + seal replay), so it must never be copied.

### Tier 3 — SOTA-shaped (after R1–R6)

* **R8. Short checkpoints for ≤ 1056-token rollbacks (conv-only class).** Store `conv 3.66 MiB + sealed 32 B + QsaSnap` (~14.5 MiB @ 20 k, ~54 MiB @ 100 k); on rollback with `tokens.len() − ckpt.pos ≤ 1056`, restore only those regions and let the SWA rings / tail ring / pool pages / `kc` rewind **in place** (correctness per §2.3; same-slot residency required). Take these at every `turn_start` (cheap), and the full-slot checkpoint only at `prompt.len()` and every ≥ N-token turn boundary (the "far" anchor for interrupts that exceed the slack). The 107 s Hermes interrupt becomes a ~5–55 MiB restore (~ms) with **no re-prefill**.
* **R9. Price checkpoints, keep/evict them with the KV they need (FlashStates).** One-time measured metric: prefill-ms saved per checkpoint byte (≈ prefill ms/token × min(resuable-tokens, slack) / bytes). Admit by outbidding the cheapest cached checkpoint; the newest checkpoint per session is never a victim while the session lives. This subsumes R1/R3 into the principled rule and matches our session-shaped Hermes traffic.
* **R10. Share QSA key snapshots by prefix.** Block keys are deterministic in the prefix → per sequence keep one append-only keys buffer shared (`Rc`) across its checkpoints and fork siblings up to their divergence point; per-checkpoint cost becomes 1.125 MiB tail + the delta. A 200 k sequence's three checkpoints: 3 × 98.8 → ~102 MiB total. This is the "KV shared until the last state leaves" rule applied to the indexer stream.
* **R11. Session-aware retention (SGLang #29173-lite).** Tag jobs with a session/thread id (the shell already has conversation identity); order *all* state-pool victims by (referenced-by-live-session?, last_used) instead of raw LRU. References change eviction order only — no pinning, no new pools.
* **R12. Explicitly *not* worth adopting here:** vLLM-style paged SWA block tables (our fixed rings are a decode-path strength; R5 gets the memory win without indirection); block-boundary checkpoints (vLLM's placement misses — our turn-boundary exact placement is already the FlashStates answer); SGLang's 256-token checkpoint cadence (4.2× checkpoint surplus → dependency misses; R8+R9 give exact placement with pricing); L3/external cache tiers and multi-user radix sharing (out of scope, CLAUDE.md rule 6).

### Verification plan (for the implementing agent)

* Selftest additions: rollback at d ∈ {8, 1056, 1057, 4096} with `--ram-kv --qsa` under T=0 parity vs cold re-prefill (`selftest.rs` spec-check harness); non-4-aligned L at d > 12 must take the QsaSnap restore path (assert via `CHERRY_QSA_LOG`).
* Starvation regression: N tiny + N large conversations at `--state-slots 4`; assert a mid-turn interrupt of the large sequence forks/rolls back (`[serve] forked/rolled back` log) rather than hitting `reset_res`, and `states.free()` never stays at the gate floor across `is_ck` triggers (`CHERRY_KV_DEBUG`).
* Memory: R5/R6 — `HostSlots::allocated()` byte counters already logged at boot (`serve.rs:682-687`); diff them, and the detach/attach wall-clock for the R5 copy set.

---

### Evidence index

| claim | source |
|---|---|
| RING=2080 = 1024 window + 1056 rollback slack; > NMAX | `engine.rs:443-450` |
| state_bytes formula + region list (rings/48×conv/tail/sealed) | `engine.rs:5884-5930` |
| conv kernel width 4 ⇒ 3 history rows; channel layout | `engine/shaders/conv.comp:2`, `engine.rs:2355-2360` |
| tail_cap/tile-0 pinning/`tail_idx` | `engine.rs:538-545,751-760` |
| seal_lag 256 default + clamp invariant | `engine.rs:713-728` |
| Place::Host = HOST_VISIBLE\|COHERENT (GTT, pinned); Readback adds CACHED | `gpu.rs:303-306`; "pinned RAM" comment in `gpu.rs::alloc` |
| host_arena = Place::Host; HostSlots 256 MiB chunks (1 slot/chunk at 412 MiB) | `engine.rs:2546`, `kv.rs HostSlots::new` |
| pageable + reusable staging precedent (drafter snaps) | `engine.rs:1189-1192,5794-5812, drafter_snap_issue` |
| checkpoint gate `free <= resident+1`, no prune call | `kv.rs:606` (`checkpoint`), vs `kv.rs:792,862,956` (detach/park prune) |
| checkpoint triggers, no min-pos; admit/fork ≥16 | `serve.rs:733-737`, `serve.rs:1081,1088,1146` |
| takeover-reset → full re-prefill branch | `serve.rs:1188-1199` |
| QSA geometry (BLK=4, TAIL=16 > 2W−1, K/local/sink defaults) | `qsa.rs:38-52, from_env` |
| QsaSnap layout/size, alloc from host_arena, recycle via qsa_free | `engine.rs:4598-4605`, `kv.rs alloc_qsa_snap/recycle_qsa` |
| no dense fallback on host pool; disarm on snapshot-less attach | `engine.rs:1516-1522`, `kv.rs qsa_restore_seq/qsa_snapshot` |
| QSA GPU caches 301 MiB (recomputed 301.3) | `qsa.rs cache_bytes`; config comment `shell-cherry-inkling2.toml` |
| prod flags (slots 2, ctx 262144, state-slots 32, recipe, ram-kv) | `configs/shell-cherry-inkling2.toml` |
| llama.cpp defaults 32 / 8192 / 8192 MiB | `common/common.h:662-665`, `common/arg.cpp:1689-1714` |
| llama.cpp SWA-checkpoint = partial state only | PR ggml-org/llama.cpp#15293; `llama.h:926-937` |
| vLLM SWA block freeing, hit intersection, superseded-state deprioritization, tiers | `vllm/docs/design/hybrid_kv_cache_manager.md` @ main |
| SGLang URC components, Inkling FULL+SWA+MAMBA, session-aware eviction | lmsys.org/blog/2026-08-11-unified-radix-cache (PR #21206, #29173) |
| FlashStates unit-keep, ASC exact frontier, price admission, 26 %/+73 % TTFT | flashstates.ai; alphaxiv 2611.flashstate |
