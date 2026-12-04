# Cherry Inkling2 — GPU-Resident 4-Token QSA Block VRAM Cache (implementation spec, Rev 2)

*2026-12-01 · red-teamed & revised against the tree as read 2026-12-01 · target `bespoke-infer/cores/cherry-inkling2-vulkan/` · status: **spec only, nothing landed, no GPU command run***

Build contract for `CHERRY_QSA_CACHE_MIB` (default `256`, `0` = off), active only when `--qsa <v3t>` **and**
`--ram-kv` are both set. Rev 2 supersedes Rev 1 (2026-11-30). **Rev 2 is KVarN-first**: the production recipe
(owner bundle `kvarn_hi`) is 100 % KVarN on all eight full-attention slots `s0..s7`; a cache that disarms
KVarN slots has a 0 % hit rate in production and is dead on arrival. Rev 1's native-cells payload made KVarN
fall back to host RAM — that design is rejected here (§2). Shader patches are specified by
function/constant, never by line number; another worker edits `attn_qsa.comp` / `attn_qsa_u.comp`, so
re-read those two files immediately before editing. The full list of red-team findings and what changed is
§9.

---

## 0. Ground truth (files read, not inferred)

| Fact | Evidence |
|---|---|
| Production recipe is KVarN on **all 8 full slots**; the engine boot-refuses `--ram-kv` + KVarN only when `QSA_KVN` is off (it is on), and the QSA chain arms on KVarN slots through `qsa_slot_ok` | `engine.rs:508-510` (named recipes) + `CHERRY_KV` free-form string, `engine.rs:487` (`QSA_KVN: bool = true`), `engine.rs:1596` (`ensure!(!ram_kv \|\| !kvf.kvarn() \|\| QSA_KVN)`), `engine.rs:5455` (`qsa_slot_ok`), `engine.rs:3002` (per-visit gate `Kind::Full(i) if qsa_slot_ok(i)`) |
| QSA selection is `qsa_score` → `qsa_sel` → (`qsa_union` for n=2..4) → `attn_qsa`/`attn_qsa_u`; one full-attention slot per visit; union is gated at `kblk ≤ 1024` | `engine.rs:3162-3224`, `3290-3365`; deep-quality plan §2 table (`engine.rs:4585` union gate) |
| `sel[(row*8+slot)*kstride + i]` is a block id or `-1`; `kstride = cfg.kblk`, per-row `n_sel = min(nblk_g, k_i)`, `nblk_g = min((pos+1)>>2, nblk)`; emission is deterministic ascending (D-DET) | `qsa_sel.comp:66-70,226`; `attn_qsa.comp:81,107`; `qsa_union.comp:43-49` |
| `attn_qsa` attends the selected blocks' keys **below `kme`** plus the exact window `[kme,pos]`; window keys read the f16 tail ring, which is **VRAM scratch even under `--ram-kv`** | `attn_qsa.comp:96-108,268-295`; tail allocated from `scratch` (`engine.rs:1432`, `Place::DeviceOnly` per `engine.rs:1329`) |
| **Tile 0 (positions 0..127) is pinned permanently in the tail ring for KVarN slots and never sealed**; `attn_qsa`/`attn_qsa_u` therefore read `key < 128` (blocks `b < 32`) from the tail, not the pool, whenever `kvn_fmt` | `kv.glsl:54-61` (`tail_idx` comment), `attn_qsa.comp:116` (`key >= 128u && key < sealed && kvn_fmt(KQ)`), `seal_upto_record` ("Tile 0 ... is NEVER sealed", `engine.rs:5019-5024`) |
| For **block formats** (`KQ < 12`) the kernels substitute `sealed := row_base(tick,r)` (`sealed == base`), and read every `key < base` from the pool — pool tile 0 is real data there | `attn_qsa.comp:88` (`sealed = kvn_fmt(KQ) ? GU32(sealed)... : base`), same in `attn_qsa_u.comp:97` |
| KVarN tile = `2048·N` B codes (128 rows × `N·16` B) + **1024 B axis block** per (plane, head): K `Ak` f32[128]+`Bk` f16[128]+`Ck` f16[128]; V `Cv` f32[128]+`Av` f16[128]+`Bv` f16[128]; a block's 4 rows are contiguous inside the tile | `kv.glsl:22-29,53-66` (`kv_tile_bytes`), `kvn_kaxes8`, `kvn_codes8`/`kvn_codes_row` |
| KVarN dequant is `cs * (Ak[q] + Bk)` / `Cv * (Av*q + Bv)` in **f32** — the result is generally *not* the same value as any re-rounding; the L-039c/L-040 hoists keep it bit-identical by loading the same bytes in the same order | `kv.glsl:kvn_apply8/kvn_unpack8`, `attn_qsa.comp` phase-1/phase-3 comments |
| The tail ring and a KVarN slot's batch cells are **fmt 7 f16 rows** ("lossless recent-token tail ... bit-identical to the tile source"); i.e. the pipeline already represents KV as f16 rows for in-flight tokens, and the whole system therefore already assumes KV values are f16-representable | `kv.glsl:14-16`, `engine.rs:495-498` (`KvCfg` doc), `attn_qsa.comp` `tail_row`/`tail_row8` paths |
| **`packHalf2x16` on this card/driver truncates f32→f16 (round-toward-zero), not RNE** — deterministic on-card; CPU goldens must model truncation | kernel-kb `hardware/gfx1030/packhalf_rounding.md` |
| RADV gfx1030 runs **64-lane subgroups** (4 per 256-thread WG); portable partitioning must read `gl_SubgroupSize`; llvmpipe correctness runs have 8-lane subgroups | kernel-kb `hardware/gfx1030/subgroups.md`; `common.glsl:wg_sum/wg_max` |
| Host-mapped **host**-arena (Place::Host) memory written by the GPU reads **stale** from the CPU; device-local **BAR-mapped** (Place::Device) memory written by the GPU reads coherent after `gpu::wait` (this is how `qsa_sel_read` / tap dumps work); host→GPU writes (tick, `sealed`) are coherent both ways | kernel-kb `hardware/gfx1030/coherency_reads.md`; `engine.rs:5309` (`qsa_sel_read`), `seal_upto_record` (`c.sealed.write` host-side before submit) |
| **The decode command buffer is recorded once per shape key and replayed; "every per-tick value comes from the tick block"** — push constants are frozen at record time; per-token state must live in host/device memory read through pushed pointers (tick, `sealed`, ctl, indirect args) | `engine.rs:4027-4030` (doc), `4080-4103` (key + `AUX_NO_REPLAY` bypass), `gpu.rs:dispatch/dispatch_indirect` (`cmd_push_constants` records bytes), `write_tick` (`engine.rs:2709-2790`) |
| Replay cache keys: `(m, nb, ob, multi, cands, spec, shallow, sparse, qsa, qsa_chain, dump), (pfz, qsa_union, dev, arms, runs1)` + draft `dcache`; `AUX_NO_REPLAY=1` or `AUX_NO_PROF`-style bypasses re-record every step | `engine.rs:4099`, `5765/5826/5910`; kernel-kb `deadends.md` 2026-11-27 kernel-A/B line (first arm wins without `AUX_NO_REPLAY=1`) |
| `RowDesc` words **8..11 are unused** ("the KVarN cache boundary lives in the card's sealed block") — the epoch has a declared-free home inside the tick block | `common.glsl:36-40`, `write_tick` writes words 0..7 only |
| `Rec::dispatch` emits a full device barrier after each dispatch unless inside `group_begin`/`group_end`; the union arm dispatches `attn_qsa_u` **indirect outside the L1152 group**, right after `qsa_union` + explicit `rec.barrier` | `gpu.rs:753-770,831-895`; `engine.rs:3200-3220` (union dispatch_indirect), `3256-3258` (`group_begin_t("L1152")`), `3344-3358` (attn_qsa inside group), `3371` (merge) |
| Device atomics on buffer-reference members are established pattern: `atomicExchange`/`atomicAdd` on `GU32` refs with explicit device scope + release/acquire semantics | `router_fused.comp:84,135`, `router_dedup.comp:107,173`, `gridsync.glsl:21` |
| Seals advance only forward: `hi = (committed - seal_lag)/128*128`, tiles `(cur_eff, hi]` written once per tile, `sealed` is a host-written BAR word lowered **only** by `reset_res` / restore snapshots / `preseal_for_bench` | `seal_upto_record` (`engine.rs:5001-5072`), `restore_state_snap:6279`, `restore_short_snap:6344`, `reset_res:2688`, `preseal_for_bench:5538` |
| Verify batches stay inside one seal tile (`spec_rows_cap`); spec rewind is a **device-side drafter conv restore** through `d.ctl` — it never writes pool tiles or `sealed` | `engine.rs:5683+` (`spec_rows_cap`), `spec_rewind_flush:5816-5842`, `dspark.rs:record_rewind` → `rewind` (conv only) |
| `copy_page` is called from exactly two places (COW partial page in `Kv::truncate` / `Kv::fork`); `copy_pages_state` from `park_detached` / `park` / `unpark` | `kv.rs:628,732`; `kv.rs:1129,1166,1213` |
| `Kv::reserve` calls `set_pages` **append-only** (new pages map positions ≥ len, never below `sealed`) — it must not flush the cache | `kv.rs:770-788` |
| QSA chain rows are gated `k.n <= SPARSE_ROWS = 8`, `!pf`; short-dense L-021b passes run with `qsa_chain == false` and never read `sel` | `engine.rs:1046,3014,3163` |
| Pool is ONE contiguous arena; `Cache.base = c.pool_base()` is a plain device address in VRAM or pinned host RAM; `--ram-kv` boots host-resident (`Place::Host`), `qsa_ram_evict` clears the replay caches because recorded CBs bake the base | `engine.rs:1597-1607`, `4878-4922`, `kv.glsl:cache_loc` |
| `QSA_MAX_CTX = 262144` ⇒ `nblk ≤ 65536` block ids (17 bits); `CHERRY_QSA_K[_PER_LAYER] ∈ 64..2048`; default K 512, K=1024 in the current plan | `engine.rs:456`; `qsa.rs:214,229` |
| Measured anchors (same-session L-017b): 32k dense 16.60 / QSA-VRAM 16.37; 131k dense 20.14 / QSA-VRAM 16.66 / **host pool 17.45 (penalty +0.79…0.80 ms)**; bench-ram 256k/512k 18.29/18.54; K=512→1024 +0.08 ms on the VRAM pool (16.93→17.01) | `bespoke-infer/cores/cherry-inkling2-vulkan/plans/inkling2-qsa-ram-kv.md:300-320` (§3.2), §3 table |
| Host-pool byte model: 4,096 B/key at bf16-linear, `keys/step = 4·k_i + QW + ~15.5`; K=512/QW=1024 = 12.65 MB = 0.80 ms @15.8 GB/s (= the measured penalty); K=1024/QW=1024 = 21.04 MB = **1.33 ms @15.8, 3.83 ms worst-case @5.5** | `bespoke-infer/cores/cherry-inkling2-vulkan/plans/cherry-inkling2-qsa-deep-quality-plan.md:203-225` (§2.4) |
| VRAM streaming 507 GB/s dword / 501 GB/s vec4; decode's per-step weight set ~3.1 GB ⇒ ~187 GB/s sustained ⇒ real headroom for added gather reads | kernel-kb `hardware/gfx1030/membw_and_matvec_baseline.md` |
| Grid-order-only sharing of host reads is measured neutral; dedup into VRAM must be explicit | kernel-kb `deadends.md` 2026-11-28 "rows as fastest grid axis" line; `attn_qsa.comp:74-77` (L-021b) |

---

## 1. Contract and invariants

1. **Zero CPU round-trip per token.** Enqueue, tag lookup, victim choice, host→VRAM fill and fallback are
   all GPU shaders inside the recorded pass. The CPU bumps a `u32` epoch counter on lifecycle events (§4)
   and reads stats only on explicit probe exit. No per-token `vkMapMemory`, copy, fence wait or dispatch.
2. **Replay-safe dynamic state.** The cache's two dispatches ride the recorded command buffer, so **no
   per-visit value may be a push constant**: block-id epoch, stamps and heads all live in device/host memory
   read through pushed pointers. Epochs ride **RowDesc word 8 of the tick block** (declared-unused; the tick
   is host-written before every submit — exactly the "every per-tick value comes from the tick block"
   contract). Push constants may carry only values that are constant per replay key (slot `i`, `nblk`,
   `kblk`, bucketed `n`, `sets`, formats).
3. **KVarN works, all formats work.** The payload is **unpacked f16** (§2): every pool format
   (bf16/q8_0/q6_0/q5_0/q4_0/q4_1/iq4_nl/f16 and KVarN 2..8) fills the same payload and `attn_qsa`/`_u`
   read it through the kernel's **existing fmt-7 loaders** (`tail_row8` / mode-1 `VSC`). A `kvarn_hi`
   deployment must show ~hit-rate host-byte reduction; a recipe whose slots are block formats benefits too.
4. **Approximate-parity contract (replaces Rev 1's "0 bit-diffs").** A cache hit reads
   `trunc16(dequant(source cells))` instead of `dequant(source cells)`: one f16 truncation (≤ 2^-10 relative)
   on values that are themselves quantized (KVarN-N / qN relative errors ≳ 2^-4..2^-7), i.e. cache noise is
   ≤ ~1.6 % of the quantization noise the recipe already carries, and it is the *same representation family*
   the exact-f16 tail ring and the KVarN batch cells already ship (`kv.glsl:14-16`). The gate (§7) is
   measured: KL on the eval suite vs cache-off ≤ 1e-3 mean (expected ~1e-4) + top-1 agreement, **plus**:
   the *miss* path stays byte-identical to today (it is untouched code), and cache-on runs are
   deterministic byte-for-byte across repeats (truncation is deterministic on-card).
5. **Sealed-only, tile-0 excluded for KVarN.** A block `(res, layer, b)` is cacheable iff
   `b < nblk_g = min((pos+1)>>2, nblk)`, `b < ncand` (the exact `qsa_sel` candidate bound — window blocks
   never compete), `4*b+3 < sealed_eff`, and **`b >= 32` when `kvn_fmt(KQ)`** (tile 0's pool cells hold
   garbage; its live bytes are the pinned tail rows the kernel already reads free of PCIe).
   `sealed_eff = kvn_fmt(KQ) ? GU32(sealed)[res*8+slot] : row_base(tick, r)` — the exact substitution
   `attn_qsa` makes; without it block-format slots could never cache. Tiles are 128-aligned so
   `4b+3 < sealed` implies the whole block is sealed. Unsealed tokens ([sealed, base) tail + batch) stay
   on their exact VRAM paths.
6. **Set-associative, 8 ways, ONE pool shared by every res slot.** Line key `(slot_id = res*8+layer,
   block_id)`; set `hash(slot_id,b) % sets`; tag `(epoch[res] << 32) | (slot_id << 21) | (b+1)` stored as
   two `u32` (hi/lo) — tag `0` = invalid. Because the tag carries `res`, **no static per-slot partition
   exists**: one LRU pool serves all residents (a quiet second seq costs capacity only while it runs).
   `res < 2^11`, `b+1 < 2^21` asserted at boot (`nblk ≤ 65536` by `QSA_MAX_CTX`, K ≤ 2048 ⇒ true by
   construction).
7. **Single writer per set, per dispatch.** All fills for a set in one visit run inside one workgroup of
   the fill dispatch; payload/tags are published before the next dispatch's barrier; readers (both attn
   kernels) never write. enq publishes each request entry with `memoryBarrierBuffer()` **before** the
   release-mode `atomicExchange` on the set head (`GU32`, device scope — `router_fused` precedent), and
   fill/attn never run in the same `Rec` group as enq/fill.
8. **Fail-open.** Tag mismatch, chain overflow past 8 ways, or a `4b+3 < sealed_eff` failure at read time
   falls back to the existing host/tail/batch read path, byte-identical to today. A cache bug must produce
   slower correct tokens, never wrong tokens.
9. **`CHERRY_QSA_CACHE_MIB=0` = byte-for-byte the current binary's behavior**: the enq/fill dispatches are
   not recorded, and the `QCACHE` spec constant (id 7 on both attn kernels) dead-strips the lookup code, so
   the attention pipelines are the current ones. Only env parsing differs.
10. **Nothing else changes.** `qsa_score`, `qsa_sel`, `qsa_union`, `qsa_k`, budgets, QW, EXQW, merge, tail,
    seal and all decode tricks are untouched; the cache never changes *which* keys are attended, only
    where their bytes come from.

---

## 2. Storage-format decision — KVarN support is mandatory

### 2.1 The two KVarN-capable designs at `M = CHERRY_QSA_CACHE_MIB` MiB

Geometry: 8 kv heads × 128 dims, K+V, 4 tokens, one full-attention layer. The set-metadata header per way
is `{u32 tag_hi, u32 tag_lo, u32 stamp, u32 aux}` = **16 B/way**, 8 ways ⇒ 128 B/line. Lines are shared
across all 8 layers and all `res` slots (the tag disambiguates); **capacity per layer = total block slots /
8**, never divided by the resident count.

**Option A — unpacked f16 K+V blocks.**
Payload = 4 tok × 2 planes × 8 heads × 128 dims × 2 B = **16,384 B/block/layer** (16 KiB; identical
arithmetic as the tail-ring cell: 2 × 8 × 4 × 256 B). Way stride 16,400 B, line 131,200 B:

| `MIB` | lines (sets) | block slots | avg blocks/layer | vs K=1024 |
|---:|---:|---:|---:|---:|
| 128 | 1,023 | 8,184 | 1,023 | 1.0× |
| **256** | **2,046** | **16,368** | **2,046** | **2.0×** |
| 512 | 4,092 | 32,736 | 4,092 | 4.0× |

(Exact: `ways = floor(MiB·2^20 / 16,400)`, `sets = floor(ways/8)`; `cache_data = 8·sets·16,384` ≤ `M` MiB,
`cache_meta = 8·sets·16`.) With 2 busy residents the dynamic per-(layer) pool of 2,046 covers K=1024 for
**both** at ~1:1 — LRU shares it; there is no static halving.

**Option B — split KVarN cache (code blocks + shared tile-axis cache), bit-identical.**
Code payload = 4 rows × 16 streams × `N·16` B = **1024·N B/block/layer** (N=4: 4 KiB, N=6: 6 KiB, N=8:
8 KiB). Axes are per tile: 16 streams × 1,024 B = **16 KiB per (slot, layer, tile)** (128 keys). At
256 MiB the code cache alone holds 8,128 lines → **1,016 sets, 8,128 blocks/layer = 8.0× K** (N=4) — the
attractive number. But the axes are load-bearing:

| depth | hot tiles/layer (K=1024 ⇒ 4,096 keys/layer over `D/128` tiles — all tiles effectively hot) | axis MiB per (layer, res) | axis MiB, 8 layers, 2 res |
|---:|---:|---:|---:|
| 32k | 256 | 4 | 64 |
| 131k | 1,024 | 16 | **256 = the whole budget** |
| 262k | 2,048 | 32 | **512 — impossible at 256** |

At production depth (131k–262k, the plan's target) Option B spends the *entire* budget on axes and has no
room for the code cache, or — if axes are starved — suffers "code hit, axis miss" partial hits that fall
back to a full host read for that key, silently deleting the win. A per-stream (1 KiB) axis cache has the
same total bytes (16 × 1 KiB), and finer-than-tile axis entries don't exist in the format. The
"amortized 128 B/token" axis figure in §2.3 only holds *inside* a hot tile; across a scattered K=1024
selection every tile is touched, so the working set is the whole table.

### 2.2 Decision: **Option A (unpacked f16 payload)**

| axis | A: f16 blocks | B: code+axis split |
|---|---|---|
| bit-exact vs host bytes | no — 1 f16 truncation (gated, §1.4; ≈ same family as tail/batch fmt-7 cells) | yes (codes+axes verbatim) |
| capacity at 256 MiB, 131k+, 2 res | **2,046 blocks/layer, stable with depth** | 8× K only if the ≥ 256 MiB axis working set also fits — it does not; realistic: axis thrash → near-0 effective hit |
| hit-path shader work | zero dequant: existing `tail_row8` / mode-1 branch; layout `[plane][head][tok][256 B]` = the tail cell layout | two lookups (code + axis), partial-miss branch, `crow = key&127` axis addressing, per-N (2..8) format specialization via `kv.glsl` |
| extra dispatches per visit | 2 (enq, fill) | 4 (code enq+fill, axis enq+fill) + cross-cache LRU coherence (axis evicted under a live code block = fallback storm) |
| hit VRAM cost | 4,096 B/key/layer (16 KiB/block) | ~1.2·K of it (codes 4 KiB + ~1 KiB amort axes per block) |
| partial hits | impossible (self-contained payload) | inherent |
| worked example vs Rev 1 | — | Rev 1's native-cells variant: **0 % hit on `kvarn_hi`** |

B is strictly better *only* on bit-exactness and VRAM bytes/hit; it loses the production regime (depth,
2 residents) on capacity and loses implementation surface on everything else. A's parity cost is one f16
truncation on already-quantized values, measurable and gated. If the §7 KL gate fails on the owner's
corpora, the fallback is Option B scoped to shallow contexts or `MIB=0` pinned in the bundle — recorded as
contingency, not shipped blind.

**Rejected payloads (unchanged from Rev 1, now with the measured/measured-class reasons in deadends):**
f32 cells (capacity 0.5× K per slot), inline-axis KVarN (20–24 KiB/block — worse than f16 with zero
simplicity gain), native block-format cells (Rev 1's pick — dead under `kvarn_hi`).

### 2.3 Host bandwidth actually removable (honest bounds)

Window keys (`QW+31`) stay in the VRAM tail ring — never cacheable, never a PCIe cost. Selected keys per
step/visit = `4·k_i` per layer. Source bytes per key at the pool formats: q6_0 1,664 B, q4_0/KVarN4
(codes + axes amortized inside a hot tile) ≈ 1,152 B, bf16 4,096 B. The **measured** aggregate penalty is
the bound that matters: +0.79 ms/step at 131k (L-017b §3.2, K=512 host-pool arm), byte model §2.4:
0.80 ms @ K=512, **1.33 ms @ K=1024 @15.8 GB/s** (worst-case 3.83 ms @5.5 GB/s; 13 GB/s staging 1.62 ms).
A hit removes that key's host read for every subsequent visit; a miss costs the host read exactly once
(fill reads the same bytes attention would have). At the assumed 85–90 % reuse the removable slice of the
measured penalty is 0.67–1.2 ms/step — **before** Option A's added VRAM reads (§6).

---

## 3. Buffers and host plumbing

### 3.1 New buffers (from `Qsa`'s `scratch` arena — `Place::DeviceOnly`, allocated BEFORE the `ours`/`fit`
arithmetic at `engine.rs:1571` so VRAM fit accounting sees them; `scratch` is not zeroed, so §3.3 boot
zeroing is load-bearing)

| buffer | size | place | purpose |
|---|---:|---|---|
| `qc_data` | `8 · sets · 16,384` | scratch (DeviceOnly) | f16 cells per way, layout `[plane(2)][kvh(8)][tok(4)][256 B]` = the tail-cell layout |
| `qc_meta` | `8 · sets · 16` | scratch (DeviceOnly) | per way `{u32 tag_hi, u32 tag_lo, u32 stamp, u32 aux}`, way stride 16 B, **zeroed at boot** |
| `qc_req` | `SPARSE_ROWS · kblk · 12` (≤ 196,608 B at 8×2048) | scratch | entries `{u32 block, u32 row_sel, u32 next}`; `row_sel = (r<<24) \| j` |
| `qc_head` | `4 · sets` | scratch | chain heads, `rec.fill` 0 every visit (replayed command) |
| `qc_stats` | 256 B | **`bar` arena (`Place::Device` BAR)** | u64 counters (§5.6); GPU-written, BAR-coherent for the CPU probe after fence (hostarena GPU writes read stale — kb) |

**No `cache_epoch` buffer.** `epoch[res]` is an engine `u32` counter (`Card.qsa_epoch: Vec<Cell<u32>>`)
written by `write_tick` into **RowDesc word 8** of every row of its `res` (words 8..11 declared unused,
`common.glsl:36-40`), read through `row_epoch(tick, r) = U32(tick).v[TICK_ROWS + r*ROWD + 8]`. This is the
only replay-safe epoch home (push constants freeze; a side BAR buffer works but duplicates the tick's
ordering). The cost per submit is one `u32` per row already memcpy'd with the tick.

`sets`, `qc_meta` bytes, `qc_req` bytes and a `qc_on: bool` live in `Qsa`/`QsaCfg` so shaders read them
from pushed pointers or spec constants and never guess. `hash(slot_id, b)`: 32-bit avalanche
(`a = b*0x9E3779B1u ^ slot_id*0x85EBCA6Bu; a ^= a>>15; a *= 0x27d4eb2du; a ^= a>>15;` then `% sets`).
Boot asserts: `sets ≥ 128`, `kblk < 2^21`, `nblk ≤ 65536`, `SPARSE_ROWS·kblk·12` fits `qc_req`.

### 3.2 Config (`qsa.rs::from_env`, after `CHERRY_QSA_QW`)

`CHERRY_QSA_CACHE_MIB`: `parse::<usize>()`, `mib <= 1024`, default `256`, `0` disables. Malformed or
oversized values fail boot (never silently clamp). Engine gates allocation on `qsa_spec.is_some() &&
ram_kv`; when set without `--ram-kv`, log `qsa cache: CHERRY_QSA_CACHE_MIB=… ignored (needs --ram-kv)`
and allocate nothing — the non-RAM VRAM-fit arithmetic stays byte-identical. There is **no per-layer
`cache_slot_ok` format gate any more**: every pool format fills and reads the f16 payload. The only
per-visit gate is `qchain` itself (`engine.rs:3163`), which is exactly when `attn_qsa`/`_u` read `sel[]`.
Boot line: `qsa: cache 256 MiB, 2046 sets x 8 ways, f16 payload (2.0x K=1024/layer, shared across res),
epoch in RowDesc w8`.

### 3.3 Boot sequence

Allocate `qc_data`/`qc_meta`/`qc_req`/`qc_head` in the QSA block of `Card::new`; allocate `qc_stats` from
`bar`; then one `rec.fill` of `qc_meta` (tag/stamp = 0 — **required**: DeviceOnly scratch is undefined and
a garbage tag matching `epoch=1, slot, b+1` would serve wrong bytes with no fallback signal) and
`qc_stats` via the existing QSA init submit path (or a small CB like `reset_res`'), fence, done. `qc_head`
needs no boot zero (the per-visit fill precedes the first enq). Epoch counter starts at 1.

---

## 4. Invalidation — epoch ownership and proof of sealed immutability

### 4.1 Bump rule

`Engine::qsa_cache_bump(res)` increments the host counter (and `res`' successor slot's counter when a seq
moves slots). The bump is visible to the GPU exactly when the next `write_tick` ships it — every lifecycle
event below is followed by submits that re-write the tick, so ordering is free. On `epoch[res]` reaching
`0xFFFFFFFF`: zero `qc_meta` (`rec.fill`, 32 KiB, inside the lifecycle CB) and restart at 1. Skip all
bumps when the cache is off.

Cross-checked against the **28-entry lifecycle checklist** (`kv_invalidation_checklist.md`), complete:

| # | site | action | why |
|---|---|---|---|
| 1 | `kv.rs:323 alloc_page` | — (covered) | a recycled page only ever maps via reserve (append-only, positions ≥ len ⇒ unsealed, §4.2) or via 4/5/8/12 (each bumps) |
| 2 | `kv.rs:335 release` | — (covered) | unmaps only; the next mapping of the page rides a bumping site |
| 3 | `kv.rs:437 drop_seq` | **bump** | releases the slot + pages; defensive so a future `attach` cannot see this stream's tags (attach also bumps) |
| 4 | `kv.rs:616 truncate` | **bump** | COW `copy_page` + `set_pages` (`kv.rs:628,676`); positions ≥ len will be rewritten |
| 5 | `kv.rs:692 fork` | **bump new r** | COW `copy_page` + `attach`/`set_pages`; source's tags stay valid (shared pages, same bytes) |
| 6 | `kv.rs:770 reserve` | **— MUST NOT bump** | append-only page-table growth at positions ≥ len; bumping here would flush the cache every 256 tokens of prefill/decode |
| 7 | `kv.rs:950 rollback` | **bump** (via 4 + 24/25 + 16) | truncate + `restore_short_snap`/`restore_state_snap` + `qsa_restore`/`qsa_disarm`, all bump |
| 8 | `kv.rs:1000 attach` | **bump** | `set_pages` + optional `restore_state_snap` + `qsa_restore_seq` — new page table, same `b` means new bytes |
| 9 | `kv.rs:1030 detach_slot` | **bump** | ownership released (defensive; re-attach bumps anyway) |
| 10 | `kv.rs:1113 park_detached` | **bump** (defensive) | pages move to host; unpark's write-back bumps again |
| 11 | `kv.rs:1145 park` | **bump** | resident pages/state parked |
| 12 | `kv.rs:1183 unpark` | **bump** | `set_pages` + `copy_pages_state(save=false)` rewrites page contents |
| 13 | `engine.rs:2661 set_pages` | no direct bump; **invariant**: every call that can change a mapping at positions < `sealed` rides 4/5/8/12; only `reserve` (#6) appends below that bar | audit anchor |
| 14 | `engine.rs:2666 reset_res` | **bump** | zeroes rings/sealed; old lines describe another stream |
| 15 | `engine.rs:4688 qsa_advance` | — | host-side frontier word only; never rewrites KV |
| 16 | `engine.rs:4751 qsa_restore` | **bump** | stream re-arm / cold attach (conservative: KV bytes unchanged, selection meaning changes; cheap) |
| 17 | `engine.rs:4864 qsa_disarm` | **bump** (conservative) | same |
| 18 | `engine.rs:4925 seal_after` | — | monotone forward seals only (§4.2) |
| 19 | `engine.rs:4983 seal_upto_tagged` | — | same |
| 20 | `engine.rs:4997 seal_upto` | — | same |
| 21 | `engine.rs:5001 seal_upto_record` | — | same |
| 22 | `engine.rs:5538 preseal_for_bench` | **bump** | synthetic frontier over zero-filled host pages; without it the cache would happily fill from never-sealed garbage |
| 23 | `engine.rs:5631 spec_after_round` | — | per-round seal of the accepted prefix is monotone; frontier host-side |
| 24 | `engine.rs:6258 restore_state_snap` | **bump** | writes `sealed` **backwards**; positions above the new frontier will be rewritten |
| 25 | `engine.rs:6327 restore_short_snap` | **bump** | same (lowers `sealed` in place) |
| 26 | `engine.rs:6385 qsa_tail_restore` | — (called only from 25, which bumps) | indexer hidden tail only; no KV bytes |
| 27 | `engine.rs:6415 copy_pages_state` | — (covered by 10/11/12) | call sites are park/park_detached/unpark only (`kv.rs:1129,1166,1213`) |
| 28 | `engine.rs:6469 copy_page` | — (covered by 4/5) | call sites are the two COWs (`kv.rs:628,732`); target is a fresh page mapped by the bumping site |
| + | `engine.rs:5816 spec_rewind_flush` | — | device-side drafter conv restore via `d.ctl` + recorded rewind CB; touches neither pool tiles nor `sealed` |
| + | `qsa_save_snap` / `take_end_state` | — | pure device→host copies, mutate nothing |

### 4.2 Can a sealed block mutate without one of those events? No.

- `seal_upto_record` (`engine.rs:5001-5072`): `hi = (committed - seal_lag)/128*128` advances only while
  `committed` advances; tiles `(cur_eff, hi]` are each written **once**; nothing else ever writes a sealed
  pool tile (`kvq`/`kv_tail`/`kv_commit` write tail and batch cells; the fill shader never writes the pool).
- Speculation ghosts: `seal_lag` (default 256) + `spec_rows_cap` (`engine.rs:5683+`) + per-round accepted
  seals keep ghost rows out of sealed tiles; `spec_rewind_flush` restores conv only.
- The only backward writers of `sealed` are the restore snapshots / `reset_res` / `preseal_for_bench`, and
  every one of them bumps (§4.1). After a rewind, positions ≥ the restored frontier are unsealed again
  (guard fails → never read from cache); their re-sealed tiles may hold **different** bytes than the
  pre-rollback ones — which is exactly why the bump is mandatory and why the shader re-checks
  `4b+3 < sealed_eff` at fill *and* at lookup (defence in depth against a missed bump).
- `Kv::truncate` alone does not lower `sealed`; the standalone use (`rollback` always pairs it with a
  snapshot restore) still bumps via #4. Page recycling without an epoch bump is impossible: every mapping
  path either appends above the frontier (#6) or rides a bumping site (#1, #2).

**Therefore: sealed KV tiles are immutable between bumping events, and every event that can rewrite or
re-mean a position bumps. Tag = epoch + slot_id + b is airtight.**

---

## 5. Exact shader pipeline

### 5.1 Dispatch order inside `visit` (record_into), inserted **after the `qsa_union` block (and its
explicit `rec.barrier`), before the union arm's `dispatch_indirect(attn_qsa_u)` and before
`group_begin_t("L1152")`** — so the fill precedes both readers in both arms:

```
qsa_q → qsa_score → qsa_sel → [qsa_union + rec.barrier] → qsa_cache_enq → qsa_cache_fill → attn_qsa(_u) → attn_qsa_merge
```

`rec.fill(g, &qs.qc_head, qs.qc_head_bytes, 0)` first (a recorded command — replays correctly); each of
enq/fill is a normal `Rec::dispatch` outside any group, so each gets the full device barrier (transfer +
compute + `INDIRECT_COMMAND_READ`). Never group them with each other or with either attn kernel.

```
let exq = crate::qsa::exclude_qw() as u32;
let kvarn = c.kvf.kfull[i as usize] >= 12;
let pe = g.pipe("qsa_cache_enq", &[exq, qw, kvarn as u32])?;                 // ids 0/1/2 (no kv.glsl)
let push = Push::new()
    .p(qs.sel.addr).p(qs.qc_req.addr).p(qs.qc_head.addr).p(k.tick).p(c.sealed.addr)
    .u(qs.nblk).u(qs.cfg.kblk).u(ki).u(i as u32).u(k.n as u32).u(qs.qc_sets);
assert_eq!(push.0.len(), 64, "qsa_cache_enq push layout");
rec.dispatch(g, &pe, &push, ((k.n as u32 * ki).div_ceil(256), 1, 1));
let pf = g.pipe("qsa_cache_fill", &c.kvf.spec(Kind::Full(i as usize)))?;     // kv.glsl ids 0..3, as attn
let push = Push::new()
    .p(qs.qc_req.addr).p(qs.qc_head.addr).p(qs.qc_meta.addr).p(qs.qc_data.addr)
    .p(k.tick).p(c.sealed.addr).p(c.pool_base()).p(c.page_bytes as u64).p(c.slot_off[i as usize] as u64)
    .p(qs.qc_stats.addr)
    .u(qs.qc_sets).u(qs.nblk).u(i as u32);
assert_eq!(push.0.len(), 92, "qsa_cache_fill push layout");
rec.dispatch(g, &pf, &push, (qs.qc_sets, 1, 1));
```

Every pushed value is constant per replay key (`i`, `nblk`, `kblk`, `ki`, bucketed `k.n`, `sets`,
formats, pool base — the replay cache is already dropped on pool-base change, `engine.rs:4911`). No
`cache_stamp`, no epoch word, nothing per-visit rides a push constant (Rev-1 §5.1's `cache_stamp` u32
would have baked into every replayed CB — finding #4). When `MIB == 0` both dispatches are simply not
recorded (`qc_on` gate on the same `qchain` branch).

### 5.2 `qsa_cache_enq.comp` (256 threads/WG; spec `EXQW`=0, `QW`=1, `KVN`=2)

```
i = gl_GlobalInvocationID.x;  nrow = tick_n(p.tick);            if i >= nrow * nsel_r return   // per-row nsel below
r = i / p.nsel; j = i - r*p.nsel                                 // p.nsel = ki (layer budget), p.slot = i_layer
if (r >= tick_n(p.tick) || r >= p.ncap) return                  // tick_n guard EXACTLY like qsa_sel — stale rows
                                                                // past n would feed fill a dead page table (fault!)
b  = GI32(sel + (r*8+slot)*kstride*4).v[j]                       // -1 pad: return
pos = row_pos(tick,r);  nblk_g = min((pos+1)>>2, nblk)
kme = EXQW != 0 && pos+1 > QW ? (pos+1-QW) & ~31 : 0
ncand = EXQW != 0 ? min(kme>>2, nblk_g) : nblk_g
res = row_seq(tick,r);  sealed_eff = KVN != 0 ? GU32(sealed).v[res*8+slot] : row_base(tick,r)   // §1.5
if (b < 0 || uint(b) >= ncand || uint(b) >= nblk_g) return
if (4*uint(b)+3u >= sealed_eff) return
if (KVN != 0 && uint(b) < 32u) return                            // tile 0 pinned in tail; pool bytes garbage
set = hash(res*8u + slot, uint(b)) % sets
// publish payload BEFORE linking (Rev-1 had the reverse; harmless only because the inter-dispatch
// barrier covers it — state it right):
{ block: uint(b), row_sel: (r<<24)|j, next: 0 } = req[i]
memoryBarrierBuffer();
chain.next[i].u32 = atomicExchange(GU32(head)[set], i+1, gl_ScopeDevice, gl_StorageSemanticsBuffer, gl_SemanticsRelease);
```

The walk covers **all rows' `sel[]`**, so the union arm (blocks = union of rows) is covered by construction;
duplicate blocks (two verify rows, or two slots sharing a block) are kept and resolve as hits in fill.
Sinks and local blocks need no special case: tile-0 blocks are excluded by the `b ≥ 32` KVarN rule and by
the sealed guard; window blocks are excluded by `ncand`.

### 5.3 `qsa_cache_fill.comp` (256 threads/WG, grid `sets`, one WG owns one set)

```
set = gl_WorkGroupID.x; t = gl_LocalInvocationID.x
walk the head chain (bounded chunks of 64 indices into LDS, ascending sort — deterministic victim order);
if the chain holds > 8 distinct blocks, the tail past 8 is dropped (stats.overflow += dropped) and those
blocks take the exact host path in attn (fail-open).
LDS-copy the set's 8 (tag_hi, tag_lo, stamp); stamp_base = max(stamp) + 1            // device-local LRU
                                                                // clock: NO pushed stamp (replay rule)
for each queued node (ascending req index):
    r = row_sel>>24; res = row_seq(tick,r); slot_id = res*8u + p.slot; epoch = row_epoch(tick,r)
    tag_lo = (slot_id<<21) | (b+1u); tag_hi = epoch                                  // §1.6
    scan ways: match ⇒ stamp[set][w] = ++stamp_base (hit: NO host read); continue
    victim = invalid way (tag 0) else smallest stamp (tie: lowest way id)
    // dequant + pack, thread-owned unit (see below): 4 cells x 8 heads x 2 planes ->
    // qc_data[(set*8+victim)*16384 + plane*8192 + kvh*1024 + tok*256] as packHalf2x16 pairs
    memoryBarrierBuffer();                                            // payload visible before tag
    meta[set][victim] = { tag_hi, tag_lo, ++stamp_base, aux: req idx }
    stats.fills++ (GU64? -> u32 pairs; one atomicAdd per fill)
barrier(); per-subgroup hit/miss counters to stats
```

**Fill mapping per node** (specialized by `KQ`/`VQ` spec constants):
- `KQ/VQ < 12` (block formats): 256 units = (plane, kvh, tok, b32); read
  `bat_data_f(plane_of(pool_base, row_pt(tick,r), key = 4b+tok), 256, fmt, kvh, key & 255)` +
  `bat_scale_f(...)`, dequant via **`kv_row32`** (the hoisted 32-dim loader — same bytes, same arithmetic
  as every other consumer), pack 16 × `packHalf2x16` u32, store 64 B per unit coalesced.
- `KQ/VQ ≥ 12` (KVarN): 256 units = (plane, kvh, l) — the **axis loads once per node**, matching the
  attn hoists bit-for-bit: K unit runs `kvn_kaxes8` + per-tok `ck = f16_at(cb+768+crow*2)` +
  `kvn_codes8`/`kvn_codes_q` + `kvn_apply8(chan=true)` (exactly the phase-1 hoisted sequence); V unit
  loads the `Cv` slice (`V4(vcb + l*32)` pair) + per-tok `av/bv` + codes + `cf*(av*q+bv)` (exactly the
  phase-3 hoisted sequence). `crow = (4b+tok) & 127`. This keeps fill's per-node host read ≈ 16 KiB
  (4 KB codes + 12 KB axes for the node's streams) — what scattered attention would have paid anyway,
  and the **only** PCIe a miss visit costs.
  A naive per-key `kvn_row8` loop over-reads axes ~16× — use the hoisted units.

**Why zero races:** one WG per set owns all writes of that set's tags/stamps/payload this dispatch
(no cross-WG CAS anywhere); publication order payload→tag is explicit; the `Rec` full barrier between
fill and both attention dispatches makes everything visible; enq's release-exchange + coherent `GU32`
heads publish the chain. Two blocks hashing to one set are handled sequentially by the owning WG.
With `sets = 2,046` the per-layer enqueue load is ≤ `k.n·k_i/2,046` ≤ 0.50 for single-row K=1024 decode
(Poisson; `P(bucket > 8) ≈ 0`), ≤ 2.0 for 4 verify rows (loss ≈ 0.5 %), and worst-case 8.0 at 8 rows ×
K=2,048 (≈ 30 % overflow into the exact host path) — an overflow is a slower correct pass, never wrong.

### 5.4 `attn_qsa.comp` / `attn_qsa_u.comp` read path (new shared include `qsa_cache.glsl`)

Both kernels gain spec constant `QCACHE` (id 7) and two pointers appended to their existing pushes
(`meta`, `data`): the asserted layouts grow 152 → 168 B (`attn_qsa`) and 148 → 164 B (`attn_qsa_u`) —
update the engine asserts in the same commit. `QCACHE == 0` strips everything (invariant 9).

```
// qsa_cache.glsl (GU32 tag reads; the existing coherent-load discipline, common.glsl, covers it)
int qc_lookup(uint64_t meta, uint64_t tick, uint r, uint slot, uint b, out uint64_t way_base) {
    uint epoch = row_epoch(tick, r), slot_id = row_seq(tick,r)*8u + slot;
    uint lo = (slot_id<<21) | (b+1u), set = hash(slot_id, b) % sets;
    for w in 0..8: if GU32(meta)[set][w].{hi,lo} == {epoch, lo} ⇒ way_base = w; return w;
    return -1;
}
```

Phase 1 (K), **before** the existing source branches, only for `gs < 4*n_sel` slots (and in `_u`'s
per-union-key block, `t < NK`): compute `b` (already decoded from `sel`/`uhead`), apply the §1.5 guards
again (sealed/tile0 re-check), `w = qc_lookup(...)`. On hit:

```
uint64_t krow = data + ((set*8u+w)*16384ul) + uint64_t(g)*1024ul + uint64_t(key & 3u)*256ul;
for l in 0..16 { float v[8]; tail_row8(krow, l, v); dots against QS[..] as in the *existing* tail branch }
```

The K branch is the kernel's own bf16→f16 tail loop (fmt 7): same values' *representation*, same
per-l `d0 += dot(a,QS)+dot(b,QS)` order. Miss ⇒ fall through to the **unchanged** KVarN / tail / pool /
batch branches — byte-identical to today.

Phase 2 staging (V): on the same hit, set `VAD[j] = data + 8192 + g*1024 + (key&3)*256`,
`VSC[j] = 1u<<30` (the existing mode-1 `tail_row8` path). No new phase-3 mode, no scale folding, no FMA
regrouping anywhere. `attn_qsa_u` patches identically in its phase-1 K block and phase-3 VT staging
(rows of a union batch share one `res`, so one lookup serves the whole key).

**What changes numerically:** only the K̂/V̂ *values* of cached selected keys, by ≤ 1 f16 ulp
truncation (§1.4). Query staging, accumulation orders, softmax split/merge, V weights, selection (from
`kc`, never written) are untouched; determinism holds because every input is deterministic (incl.
driver-truncation, kb `packhalf_rounding`).

### 5.5 Non-union window dispatch, short-dense passes, prefill, drafter

The union arm's second `attn_qsa` dispatch (`kstride = 0`, window-only, `engine.rs:3344`) touches no
`sel` slots → no lookups. L-021b short-dense passes record no chain (`qsa_chain == false`) → no
enq/fill, `attn3` reads the bounded window directly. Prefill visits (`pf`) and the drafter's own
attention (`dspark_attn`, its private rings) are outside the gate entirely.

### 5.6 Counters

`qc_stats` (BAR, u64×8): `{visits, enq, hits_keys, misses_keys, fills, evictions, overflow_nodes,
aux}`; filled per-visit by enq/fill/attn (`atomicAdd` on `GU32` pairs or `GL`-legal 64-bit via two u32s —
one atomic per event, ≤ 65 k/step, irrelevant vs the traffic it measures). Probe exit reads after the
fence (`coherency_reads`); nothing reads it per token. Log `hit%, miss, overflow, host MiB not read =
hits_keys · B/key/layer`.

---

## 6. Latency projection (arithmetic + measured bounds, not a measurement)

Ceiling — what the cache can *remove* is the host-pool penalty of the selected-key reads:
measured **+0.79…0.80 ms/step at 131k** (K=512 arm, same-session §3.2) and byte-model
**1.33 ms/step at K=1024/QW=1024** @15.8 GB/s (worst 3.83 @5.5; 1.62 @13). The window is VRAM
already and contributes nothing.

Cost — what the cache *adds*:
1. Two dispatches + barriers per layer-visit (16 per step): budget **+0.10 ms**, AUX_PROF-verified at
   landing (grid `(2,1,1)`-ish enq + `(2,046,1,1)` mostly-idle fill WGs ≈ µs-class dispatch each).
2. Option A's f16 hits read 4,096 B/key/layer **from VRAM**: at K=1024, 8 layers, 1 resident,
   100 % hit: 32,768 keys × 4 KiB = 134 MB/step ⇒ **≤ +0.27 ms** at the measured 507 GB/s
   (≤ +0.53 ms with 2 residents). Decode's weight stream runs ~187 GB/s of the 507 GB/s ceiling
   (membw kb), so most of this overlaps the compute-bound phase; treat +0.27…0.53 ms as the hard
   upper bound and measure the real number.
3. Host reads on misses once (≈ what attention paid before; hidden PCIe fraction only).

The win is **depth-independent** (the cached key count per step is `4·k_i`, the window is VRAM), so the
savings column is roughly constant while the absolute ms/step grows with depth (17.45 host at 131k,
bench-ram 18.29/18.54 at 256k/512k — same-session §3.2 anchors):

| | cached @85 % hit, optimistic (byte model 1.33) | cached @85 %, pessimistic (measured ceiling 0.80 − full VRAM add + dispatch) |
|---|---:|---:|
| Δms/step | **−0.8** | **−0.2 … −0.3** |

The band is [−0.2, −0.8] ms/step in the design regime — **an A/B decision, not an assumption to ship**:
`AUX_NO_REPLAY=1 AUX_PROF=1 --steps 64 --warm 8`, cache 0/128/256, ≥5 round-robin runs, measured hit
rate from `qc_stats`. If measured reuse < 70 % or Δ ≥ −0.15 ms, pin `CHERRY_QSA_CACHE_MIB=0` in the
bundle (short-dense and `qsa_chain == false` passes record no cache dispatches anyway). 262k+ timing
still goes through `bench-ram` because real deep prefill
hits the pre-existing compute-ring wedge (kernel-kb deadend 2026-11-27).

---

## 7. Parity proof and gates

### 7.1 Why this is a rounding analysis, not a bit proof

Rev 1's "0 differing f32 words vs cache-off" gate was only achievable because Rev 1 cached exact bytes —
and Rev 1 was exact *only where production has no bytes to cache* (KVarN). Under Option A the on-hit
value is `trunc16(dequant(cells))`: |Δ| ≤ 2^-10 relative (truncation, kb packhalf), vs recipe quantization
already at ≳ 2^-4..2^-7 relative, and identical in representation to the tail-ring/batch fmt-7 cells the
pipeline ships today (the whole engine already treats KV as f16-representable). Per-key logit error is a
few e-4 relative, softmax-weighted: expected mean KL ~1e-4, and greedy streams may diverge at rare
near-ties — **expected behavior**, bounded by the gate below. Misses remain exact: the fallback branch is
untouched code reading untouched host bytes. Determinism: cache evolution is a deterministic function of
the visit sequence (D-DET selection, sorted fill order, device-local stamps), replayed identically.

### 7.2 Verification matrix (all must pass before default-on in a bundle)

| gate | command / assertion | pass |
|---|---|---|
| off-equivalence | `CHERRY_QSA_CACHE_MIB=0` vs HEAD, `sparse-probe` 64k C0 | logits + token stream byte-equal |
| miss-path exactness | `selftest --filter qsa-cache-miss`: force `sets=1` fixture (near-total miss), `--qsa v3t --ram-kv`, KVarN *and* a block-format recipe | logits byte-equal to cache-off (miss path untouched), 0 non-finite |
| KL parity | cache 0 vs 256, `--qsa v3t --ram-kv --modes dense,qsa`, 64k + 128k corpora, production `kvarn_hi` | KL mean ≤ 1e-3 (expect ~1e-4), p90 ≤ 5e-3, top-1 agreement ≥ 99 % |
| determinism | cache 256, same prompt/seed × 2 | logits `.f32` byte-equal; `qc_stats` deltas equal |
| speculation, cache-on | `spec-check ref/long --prompt 300 --steps 64 --widths 0,1,3` with cache 256 | 0 verify/plain mismatches within the cache-on arm (Rev 1's "vs cache-off" variant is meaningless now — see 7.1) |
| union ⇔ per-row | `CHERRY_QSA_UNION=1` vs `=0`, cache 256, W=0 | identical greedy streams (both arms cache-on) |
| collisions | `selftest --filter qsa-cache-collide`: `sets=8` fixture, ≥ 9 selected blocks into one set, third-pass eviction | fill+lookup+fallback correct, wrong logits 0 |
| epoch | rewind/fork/attach/unpark/park/truncate/reset battery, 263-step replay (kernel-kb L-027 fixture), cache 256 | 0 logit diffs vs the same battery at cache 0 run-to-run structure; `misses` counter jumps at every bump |
| replay equivalence | same process, `AUX_NO_REPLAY=1` vs replay-on, cache 256 | logits byte-equal (proves no baked push state, §1.2) |
| perf | `AUX_NO_REPLAY=1 AUX_PROF=1 --steps 64 --warm 8`, cache 0/128/256, 5+ round-robin | hit rate + Δms/step measured; replaces the §6 budget |
| compile | `glslc -O --target-env=vulkan1.3` + `spirv-val` on the two new shaders + patched attn pair, `cargo build --release -p cherry-inkling2-vulkan`, `cargo test -p cherry-inkling2-vulkan` | clean |

### 7.3 Kernel-kb obligation (repo ground rule 0)

One attempt record `records/2026-12-01_qsa-block-vram-cache_attempt01.md`: task, `platform: gfx1030`,
`stage: refine`, state, `latency_ms`, `speedup_vs_baseline`, verifier, measured hit rate, the exact
capacity math and the A/B table. `deadends.md` gains the rejected payloads and measured reasons:
native-cells cache **dead for KVarN recipes (production) — 0 % hits**; unpacked f32 / inline-axis KVarN —
capacity; Option B code+axis split — axis working set ≥ budget at production depth (§2.1), recorded even
though never built, with the arithmetic.

---

## 8. Risks / non-goals

- **Not bit-exact vs cache-off on hits.** Accepted per §1.4/§7.1 with a hard measured gate; the exact-bytes
  alternative (Option B) is recorded with its capacity arithmetic as the contingency if the gate fails.
- **Net latency can be marginal.** The removable pool is a *measured* 0.8–1.3 ms/step ceiling while f16
  hits add up to +0.27…0.53 ms of VRAM reads (§6); ship only where the A/B shows the win, pin `0`
  elsewhere. Shallow depths likely pin `0`.
- **2 residents + K=2048 + verify n=4** push bucket load to ~8 → overflow tail (fail-open, slower).
  K ≤ 1024 keeps it ≤ 2.0.
- **VRAM**: +256 MiB `Place::DeviceOnly` before pool fit (`ours` at `engine.rs:1571`); under `--ram-kv`
  the pool itself freed far more than that (3,711 MiB at 1,212 pages, §3.2). VRAM-pool recipes get
  nothing and pay nothing (gated off).
- **`preseal_for_bench`** must bump (#22) — synthetic benches otherwise "populate" from zero pages.
- **No CPU-side tag/LRU table** — any design that reintroduces a per-token round trip is rejected by
  construction.
- **Stats are best-effort**: BAR counters are read only after a fence; never consume them mid-pass.
- **Driver rounding** (`packHalf2x16` truncation) is load-bearing for cache-value determinism; a driver
  change would alter cached *values* (not correctness — the gate is distributional, and any value is a
  ≤ 1-ulp f16 rounding). CPU goldens for any future byte-exact fixtures must model truncation (kb rule).
- **KVarN fill must use the hoisted axis mapping** (§5.3); the naive `kvn_row8`-per-key loop reads ~16×
  the axes per node and can cost a miss pass more than no cache.

---

## 9. Red-team changelog vs Rev 1 (2026-11-30)

1. **KVarN gate was fatal**: Rev-1 §3.2's `cache_slot_ok = KQ < 12 && VQ < 12` disables every full slot
   under the production `kvarn_hi` recipe → 0 % production hit rate. Rev 2 caches every format via the
   f16 payload and the kernels' existing fmt-7 loaders. (Supervisor flag, confirmed against
   `engine.rs:508-510/5455`, `attn_qsa.comp:116`.)
2. **Capacity was halved by a static 2-res-slot partition** ("L/16 for 2 slots") even though the tag
   carries `res`. One shared LRU: per-layer capacity is `ways/8 layers`, independent of `nres` (§2.1).
3. **Payload decision reversed to Option A** after re-deriving Option B's economics at production depth:
   hot KVarN tile axes alone are 128 MiB/res at 131k and 512 MiB at 262k+2res vs a 256 MiB budget
   (§2.1 table) → code-hit/axis-miss fallback storms, 4 dispatches, per-N shader specialization; A is
   self-contained, depth-stable, zero new attn branches. Bit-exactness traded for a measured KL gate
   (§1.4, §7.1) with B as documented contingency.
4. **`cache_stamp` was a per-visit u32 push constant** → frozen into every replayed CB (decode replay is
   the design point: `engine.rs:4027`), corrupting the LRU clock. Stamps are now device-local (per-set
   `max+1` from the set's own stored stamps, §5.3). Same rule drove the epoch into RowDesc word 8 (§3.1)
   instead of Rev-1's pushed `cache_stamp` + side epoch buffer.
5. **Block formats could never have cached**: Rev-1 §5.2 read `sealed` unguarded; the kernels substitute
   `sealed := row_base` for `KQ < 12` (`attn_qsa.comp:88`). §1.5 mirrors the substitution.
6. **"Sink blocks b < 4" was wrong** — tile 0 is blocks 0..31 and is *pinned in the tail ring* for KVarN
   slots; Rev 1 would have filled blocks 4..31 of tile 0 from pool bytes that were never written (sink
   picks always hit tile 0!). Correct guards: `b ≥ 32` for KVarN; tile 0 caches normally for block
   formats (their pool tile 0 is real), §1.5/#7 in §0.
7. **Row guards**: enq must gate on `tick_n(tick)`, not the pushed bucketed `n` — stale `RowDesc`s past
   `n` would produce phantom requests whose `row_pt` page table can address out-of-range cells (device
   fault). Mirrors `qsa_sel.comp`'s `r >= min(tick_n, ncap)` guard (§5.2).
8. **Publication order** in the enq chain was inverted (exchange before payload); fixed with an explicit
   `memoryBarrierBuffer` + device-scope release exchange on coherent `GU32` (driver precedent in-tree),
   plus the note that today's correctness rests on the inter-dispatch `Rec` barrier, which grouping
   must never remove.
9. **Invalidation table completed** against the 28-entry checklist: added `drop_seq`, `park_detached`,
   the `set_pages`-vs-`reserve` invariant (bumping `reserve` would flush every 256 tokens), proof that
   `copy_page`/`copy_pages_state` are covered by their only callers, and explicit no-bump entries
   (`spec_rewind_flush` device-side conv restore, `qsa_save_snap`, seals) with reasons (§4.1/4.2).
10. **§6 rewritten around measured bounds**: total host penalty is +0.80 ms (131k, §3.2) — Rev 1's
    −0.8 ms "saving" was the whole penalty at 85 % reuse and ignored Option-scale added VRAM reads
    (≤ +0.27…0.53 ms, §6). Net band [−0.3, −1.0], ship decision A/B-gated.
11. **Parity gates rewritten** (0-diff vs cache-off is incompatible with the f16 payload): miss-path
    byte-exactness, cache-on determinism, measured KL, union/spec gates re-scoped to cache-on arms,
    new replay-equivalence gate (§7.2).
12. **Boot-zeroing of `qc_meta` added** — `scratch` is DeviceOnly (undefined bytes); a garbage tag
    matching the epoch-1 keys would serve wrong bytes silently (§3.3).
13. **Stats placement fixed**: GPU-written `Place::Host` reads stale on CPU (kb `coherency_reads`);
    `qc_stats` goes to the BAR arena like tap dumps (§3.1/5.6).
14. **Sizing corrected**: enq rows are bounded by `SPARSE_ROWS = 8` (chain gate), so `qc_req ≤ 196,608 B`;
    Rev-1's `8·Kmax` was coincidentally right but un-justified, and its 256 KiB `cache_req` arithmetic
    ("128 KiB at Kmax=2048") was off 2× for the entry count actually possible.
15. **Spec-constant collision avoided**: Rev-1 enq wanted `EXQW/QW` at ids 1/2 "like qsa_sel" while
    including `kv.glsl` (ids 0..3 are `KQ/VQ/KVB/VVB`); enq now takes ids 0/1/2 without `kv.glsl` and gets
    `KVN` as its own constant (§5.1/5.2).
16. **"uhead metadata" misnomer** (Rev 1 §2.1) collided with the real `uhead` union buffer (`qsa.rs:46`,
    `qsa_union.comp`); renamed `qc_meta`.
17. `fill`'s dequant mapping pinned to the hoisted axis pattern with a cost warning (§5.3, §8) — Rev 1's
    "copy 4 cells" pseudocode silently over-reads KVarN axes ~16× per node if implemented via `kvn_row8`.
18. Union-window and short-dense interactions made explicit (§5.5); Rev 1 never mentioned that the union
    arm dispatches `attn_qsa_u` *before* the L1152 group and outside it — the fill must precede it, which
    the insertion point now states operationally (§5.1).
