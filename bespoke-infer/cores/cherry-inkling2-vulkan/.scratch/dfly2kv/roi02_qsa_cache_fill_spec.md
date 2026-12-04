# ROI #2 — qsa_cache_fill grid overhaul (cherry-inkling2-vulkan)

**Status:** implementation-ready spec, Rev 1 (2026-12-01). Read-only design pass; no repo files touched.
**Target:** `bespoke-infer/cores/cherry-inkling2-vulkan/engine` — L-041 QSA block VRAM cache.
**Budget:** the fill dispatch costs **0.386 ms/step (≈48 us/layer)** on warm decode and must cost ≈0 when
no miss occurs, while staying fast on cold bursts of 256–1024 misses.

---

## 1. Problem, precisely

Per qsa decode visit, per full-attention layer (`engine/src/engine.rs` ~3321–3355):

1. `qsa_cache_enq` (grid `(k.n·ki + 255)/256`): every cacheable `sel[]` entry stores a `QcReq`,
   `memoryBarrierBuffer()`, then links it into the per-set chain via a **release** `atomicExchange` on
   `head[set]` (`shaders/qsa_cache_enq.comp:60–64`).
2. `qsa_cache_fill` (`engine.rs:3354`): `rec.dispatch(g, &pcf, &pushf, (qc.sets, 1, 1))` — **one WG per
   cache set, always**. At the shipped 256 MiB geometry `qc.sets = 2046` (`qsa.rs:qc_geometry`,
   `qsa.rs:418` pins `(256, 2046)`).
   Every one of those 2046 WGs:
   - loads the set's 8-way meta image (3 × 8 GU32) unconditionally (`qsa_cache_fill.comp` LDS preload),
   - executes a **device-scope acquire `atomicExchange(head[set], 0)`** even when the chain is empty
     (`qsa_cache_fill.comp`, "CONSUME the chain" block).

On warm decode `head[set] == 0` for essentially all sets and all requests are tag hits, yet the full
2046-WG launch plus 2046 device-scope atomics still run — 0.386 ms/step for pure bookkeeping of an
idle cache. Two independent costs: (a) launching 2046 WGs, (b) 2046 device-scope RMW atomics + 2046 ×
96 B meta loads. Killing only the atomic (plain coherent load + early exit) leaves (a) and the meta
preload: insufficient. The grid must become **proportional to the dirty sets**, and warm must launch
**zero** work.

## 2. Design in one paragraph

`qsa_cache_enq` grows a tag check: a request whose line already carries the row epoch **is resolved in
place** (deterministic LRU stamp bump, no link). Only real misses link a chain *and* — for the first
request of their set, detected by `prev == 0` from the exchange they already perform — reserve a slot
in a compact **worklist** with one relaxed `atomicAdd` and lift the indirect dispatch grid word with
one `atomicMax` (`args.x ← slot+1`). `qsa_cache_fill` is dispatched with
`rec.dispatch_indirect(..., &qc.args)`: `args.x` = number of dirty sets, so a warm visit launches
**0 workgroups** (a `vkCmdDispatchIndirect` with `x == 0` is a no-op). WG `g` reads
`set = worklist[g]` instead of `gl_WorkGroupID.x`. The same fill's WG 0 zeroes the counter and
`args.x` for the next visit — no extra dispatch, no extra barrier, no CPU anywhere. The LRU stamp
moves from the fill's serial device-local clock to a **deterministic per-visit tick clock** (new
RowDesc word 9, host-written), which is what makes the enq-side hit bump race-free *and* keeps gate
7.2 (byte-deterministic repeats) intact.

## 3. Why this shape (rejected alternatives)

| Variant | Warm cost | Verdict |
|---|---|---|
| Keep 2046-WG grid, replace the acquire exchange with a plain load + exit | 2046 WG launches + 2046 meta preload remain (~10s of us/layer) | fails "~0 us" |
| Static grid = `min(8·kblk, sets)` (up to 16384) WGs, WG exits when `worklist[g]` holds a stale visit tag | thousands of empty WG launches every layer | fails "~0 us" |
| gridsync (device barrier inside `enq`) + thread 0 writes the args | a whole-grid barrier per layer, always (~2–5 us × layers) | fails warm budget, more moving parts |
| tiny 1-thread finalize dispatch after `enq` writes `args = {wcnt,1,1}` and zeroes `wcnt` | +1 dispatch +1 barrier per layer ≈ 50–70 us/step | burns ~1/5 of the saving unconditionally |
| host readback of the count + CPU-side grid choice | — | forbidden: recorded CBs must work with no CPU knowledge (spec 1.2 / replay rule, `qsa_cache.glsl` header, Rev-1 finding 4) |
| **enq-built worklist + `atomicMax`→`args.x` + `dispatch_indirect` + fill self-reset** | enq gains a 128 B meta line read per request; fill launches 0 WGs | **chosen** |

The chosen scheme reuses machinery the engine already relies on: `qsa_union` publishes
`vkDispatchBase`-free indirect args from a compute dispatch and the engine consumes them via
`dispatch_indirect` (`engine.rs` ~3361–3372, `gpu.rs:941`); the only difference is that the grid word
is accumulated by many threads instead of written by one WG.

## 4. Correctness invariants (must hold; each is checked in §9)

**I1 — head emptiness at visit start.** At the start of every `qsa_cache_enq` dispatch, every
`head[set] == 0`. Proof by induction: boot zeroes `head` (`qsa.rs:238`); each enq is immediately
followed (same recorded block, both outside any group) by the fill, whose WG owning each dirty set
exchanges the head to 0 and walks the *entire* chain (nodes past `QCAP` are dropped but the head is
already zeroed by the exchange). `enq` and `fill` are only ever emitted as a pair
(`engine.rs` qcache block, `selftest.rs` `qvisit`). Epoch bumps / wrap zeroing touch `meta` tags
only (`engine.rs:2803`), never heads.

**I2 — ctl rest state.** Outside dispatch execution, `ctl.wcnt == 0` and `ctl.args.x == 0` (boot
value; restored by fill; a visit with count 0 never dirties them).

**I3 — one worklist slot per dirty set, dense.** The exchange in enq returns `prev == 0` exactly once
per non-empty chain ⇒ exactly one slot reservation per dirty set; `atomicAdd` over a counter starting
at 0 (I2) hands out slots densely `0..count-1`, and `atomicMax(args.x, slot+1)` ends at `count` once
the dispatch completes (max is order-independent; the inter-dispatch barrier publishes it to the
indirect read).

**I4 — worklist entries are defined before any reader can use them.** WG `g` of fill exists only if
`g < args.x == count`, so `worklist[g]` was written by the thread that reserved slot `g` in *this*
visit; stale entries past `count` are never read. Publication: the `Rec` barrier between the enq and
fill dispatches (both ungrouped ⇒ `Rec::dispatch` leaves `pending = true`, `sync()` emits a full
device barrier, `gpu.rs:863–881`) orders all enq writes before all fill reads — same discipline the
payload/chain split already uses ("never group them", `qsa_cache_enq.comp` header).

**I5 — determinism (gate 7.2).** Every meta word written in a visit is a deterministic function of
the visit: tags = epoch/tag constants, stamp = `row_clock(tick, r)` (§6.3, identical for all rows of
the submit), aux = the request index, payload = sorted-order-dependent way assignment only
(existing `sq[]` insertion sort, D-DET). No value depends on atomic ordering: `atomicMax` results and
dense slot sets are order-independent; the `prev == 0` detection marks *which* thread appends the set
but not what is written.

**I6 — replay safety.** No per-visit value rides a push constant or CPU state: the clock/epoch come
from the tick block (host-rewritten before every submit, `write_tick`, `engine.rs:2789`), the args
and worklist are device-written into a stable buffer, and recorded CBs freeze only addresses
(`qsa_cache.glsl` header; Rev-1 finding 4 removal rationale). Identical code path for replay,
non-replay and prof — `dispatch_indirect` stamps the prof name like `dispatch` (`gpu.rs:962`) and
handles `step` mode the same way.

## 5. Memory layout — new `ctl` buffer

One new slice per engine (NOT per microbatch / per recorded Rec — everything is serialized on `cq`
and every enq/fill pair is self-contained):

```
Qsa::qcache.ctl : Slice, bytes = 32 + 4 * wl_cap,   wl_cap = min(8 * kblk, sets)
offset  0  u32  wcnt      atomicAdd slot counter (relaxed, device); rest value 0  (I2)
offset  4..15  padding (keep zero)
offset 16  u32  args.x    indirect gridX = dirty-set count; rest value 0; atomicMax target
offset 20  u32  args.y = 1
offset 24  u32  args.z = 1
offset 32  u32  worklist[wl_cap]   set ids, written once per slot, never reset (I4)
```

* `args = ctl.sub(16, 12)` (`Slice::sub` exists, `gpu.rs:87`). Arena buffers all carry
  `INDIRECT_BUFFER` usage (`gpu.rs:323–330`), so `ctl` can come from the scratch arena exactly like
  `head` (`qsa.rs:227`); alignment: chunk ALIGN is 256, so `ctl.off % 4 == 0` trivially satisfies
  `minIndirectOffsetAlignment` (= 4 on RADV; 16 chosen as layout constant anyway).
* `wl_cap` bound: requests are the enq-guarded grid `i < nrow·nsel ≤ ncap·kblk` (`ncap = 8 =
  SPARSE_ROWS` in the engine; `qsa_cache_enq.comp:44`), and distinct sets ≤ `sets`. This matches the
  existing `req` sizing `8 · kblk · 12` (`qsa.rs:227`) — same worst case, same argument.
* Boot init, appended to the existing boot zeroing in `Qsa::new` (`qsa.rs:235–240`, which already
  `cmd_fill_buffer`s `meta`/`head`/`data`):
  `cmd_fill_buffer(ctl, off, bytes, 0u32)` then `cmd_fill_buffer(ctl, off + 20, 8, 1u32)`
  (`vkCmdFillBuffer` writes a 32-bit pattern; two calls set `{0,0,0,0, 0,1,1,·}`).

Add to `qsa_cache.glsl`:

```glsl
// ctl layout constants (engine/src/qsa.rs mirrors these offsets; selftest uses them too)
#define QC_WCNT   0u          // ctl word 0: enq slot counter, rest value 0
#define QC_ARGS   4u          // ctl word 4: vkDispatchIndirect args start (byte offset 16)
#define QC_WL     8u          // ctl word 8: worklist start (byte offset 32)

// RowDesc word 9: the per-submit visit clock (host writer: Engine::write_tick, §6.3).
// Deterministic across rows of one submit; monotone across submits; never 0 or 0xFFFFFFFF.
uint row_clock(uint64_t tick, uint r) { return U32(tick).v[TICK_ROWS + r * ROWD + 9]; }
```

Word 9 is unused today (`ROWD = 12`, `common.glsl:40`; words in use: 0–4, 5–6 `row_pt`, 7, 8 — see
`write_tick` `engine.rs:2831–2841`; the selftest fixture leaves it 0). Words 10–11 stay reserved.

## 6. Shader changes

### 6.1 `qsa_cache_enq.comp` — hit resolution, worklist, indirect args

Push grows from 5 u64 + 6 u32 (= 64) to **8 u64 + 6 u32 (= 88)**:

```glsl
layout(push_constant, scalar) uniform P {
    uint64_t sel, req, head, ctl, meta, tick, sealed, stats;
    uint nblk, kstride, nsel, slot, ncap, sets;
} p;
```

After the existing cacheability guards (window bound / `nblk_g` / `sealed_eff` / tile-0 — unchanged)
and before any link, insert the hit filter:

```glsl
const uint res  = row_seq(p.tick, r);                       // (existing)
const uint epoch = row_epoch(p.tick, r);
const uint set = qc_hash(res * 8u + p.slot, uint(b)) % p.sets;   // (existing, moved up)
if (qc_lookup(p.meta, set, epoch, qc_tag_lo(res * 8u + p.slot, uint(b))) >= 0) {
    // warm hit: no host read this visit and nothing for the fill. Bump the LRU stamp with the
    // visit clock (I5: the same value from every row, so concurrent bumps are benign) and skip.
    // qc_lookup returned the way index w; stamp is meta word (set*8+w)*4+2:
    GU32(p.meta).v[((set * 8u + uint(hit)) * 4u) + 2u] = row_clock(p.tick, r);
    qc_stat(p.stats, 7u, 1u);                               // enq-side hit skips (new counter)
    return;
}
QCREQ(p.req).v[i] = QcReq(uint(b), (r << 24) | j, 0u);
memoryBarrierBuffer();
const uint prev = atomicExchange(GU32(p.head).v[set], i + 1u, gl_ScopeDevice,
                                 gl_StorageSemanticsBuffer, gl_SemanticsRelease);
QCREQ(p.req).v[i].next = prev;
if (prev == 0u) {   // first request of this set this visit (I3) — exactly one thread gets here
    const uint s = atomicAdd(GU32(p.ctl).v[QC_WCNT], 1u, gl_ScopeDevice,
                             gl_StorageSemanticsBuffer, gl_SemanticsRelaxed);
    GU32(p.ctl).v[QC_WL + s] = set;                         // published by the dispatch barrier (I4)
    atomicMax(GU32(p.ctl).v[QC_ARGS], s + 1u, gl_ScopeDevice,
              gl_StorageSemanticsBuffer, gl_SemanticsRelaxed);
}
```

Notes:
* `qc_lookup` / `GU32` / `qc_stat` all come from the already-included `qsa_cache.glsl` +
  `common.glsl`; `enq` still does not include `kv.glsl` (Rev-1 finding 15 preserved).
* `enq` needs `meta` coherent for the stamp store — the same GU32 write discipline `fill` already
  uses on the identical words; no new extension.
* Duplicates within a visit (two verify rows selecting the same block, both cold): both see a tag
  miss, both link; the fill resolves the second node as an LDS-image hit exactly as today.
* A duplicate whose way was filled *in the same visit* cannot occur (fill is a later dispatch).
* Stats semantics after the change: `stat2/stat3` (hits_keys/misses_keys) stay **attn-side per-key**
  counters in `attn_qsa.comp:152,163` — untouched. `stat1` = enq requests **linked** (misses only).
  `stat7` (was unused, selftest asserted 0) = enq-side hit skips.

### 6.2 `qsa_cache_fill.comp` — worklist mapping + self-reset; drop the serial clock

Push grows from 10 u64 + 3 u32 (= 92) to **11 u64 + 3 u32 (= 100)** — insert `ctl` after `data`:

```glsl
layout(push_constant, scalar) uniform P {
    uint64_t req, head, meta, data, ctl, tick, sealed, base, page_bytes, slot_off, stats;
    uint sets, nblk, slot;
} p;   // `sets` is now vestigial in the shader; keep the word (engine/selftest assert updates only)
```

`main()` head becomes:

```glsl
void main() {
    const uint g = gl_WorkGroupID.x;                       // worklist index, NOT a set id
    const uint t = gl_LocalInvocationID.x;
    if (g == 0u && t == 0u) {
        qc_stat(p.stats, 0u, 1u);                          // visits: once per *executed* fill
        // ctl self-reset for the next visit (I2). Safe: the only other consumers of wcnt/args.x
        // are the NEXT visit's enq (ordered after this dispatch completes) and this dispatch's
        // indirect-args fetch, which happened before any WG of this dispatch could execute (§7.3).
        GU32(p.ctl).v[QC_WCNT]  = 0u;
        GU32(p.ctl).v[QC_ARGS]  = 0u;
    }
    const uint set = GU32(p.ctl).v[QC_WL + g];             // enq wrote it before this dispatch (I4)
    ...
```

* Delete `if (set >= p.sets) return;` and the old `if (set == 0u && t == 0u) qc_stat(...)` line.
* WG count == `args.x` == dirty sets; the LDS meta preload and the head-consumption acquire now
  touch only dirty sets.
* **Stamp clock**: remove `sclk` (and the `t == 0u` `max(stamp)` init block). Every stamp store —
  hit bump (`s_act == 1`) and fill (`s_act == 2`) — writes `const uint clk = row_clock(p.tick, s_r);`
  instead of `sclk += 1`. Tie-break "lowest way id" already covers clock ties (two fills in the same
  visit into the same set: ascending request order fixes way assignment — D-DET unchanged).
* Everything else — chain walk, `QCAP` bound with `slost` → `stat6`, overflow fail-open (`stat6 +=
  sqn - a`), `memoryBarrierBuffer()` before the tag publish, dequant/pack mapping, KVarN hoisted
  loaders — is byte-for-byte unchanged.

### 6.3 Visit clock (LRU stamp) — host side

`QsaEpoch` (`engine.rs:1053–1056`) gains a third counter:

```rust
pub struct QsaEpoch {
    v: Vec<std::cell::Cell<u32>>,
    wrap: std::cell::Cell<bool>,
    clock: std::cell::Cell<u32>,   // L-041b: monotone visit clock for the LRU stamp
}
impl QsaEpoch {
    /// Advance once per tick write; the stamp never stores 0 (boot) or 0xFFFFFFFF (wrap restart
    /// at 1, like the epoch — no pool zeroing: the stamp is a heuristic, a wrapped clock merely
    /// looks "old" to one LRU sweep).
    pub fn advance(&self) -> u32 {
        let c = self.clock.get();
        let n = if c >= 0xFFFF_FFFE { 1 } else { c + 1 };
        self.clock.set(n);
        n
    }
}
```

`write_tick` (`engine.rs:2789`): once per call, `let clk = self.card.qepoch.as_ref().map_or(0,
|q| q.advance());`, then in the row loop next to `w[o + 8] = ...` (`engine.rs:2840`) add
`w[o + 9] = clk;`. Same value for every row of the submit ⇒ the enq hit bump is deterministic (I5)
and replays read the live tick (I6). The epoch wrap tag-pool zeroing (`engine.rs:2796–2812`) is
unaffected: `ctl` rest state does not participate in tags.

## 7. Dispatch & barrier protocol (no gpu.rs changes)

Per layer visit, recorded inline (unchanged positions, both ungrouped ⇒ `Rec::sync` full barrier
between every pair, `gpu.rs:863–881`):

```
qsa_score → qsa_sel → qsa_cache_enq → qsa_cache_fill(indirect on ctl.args) → [qsa_union] → attn_qsa | attn_qsa_u
```

### 7.1 enq → indirect fetch
`sync()` already covers exactly what is needed: `dst_access_mask` includes
`INDIRECT_COMMAND_READ` and `dst_stage` includes `DRAW_INDIRECT` (`gpu.rs:870–877`). The engine's
`qsa_union` site additionally calls `rec.barrier(g)` because it records inside a step where the
pending flag may already be clear; **not needed here** — `rec.dispatch` sets `pending = true` after
every ungrouped dispatch (`gpu.rs:914`), so the barrier before `dispatch_indirect` is automatic. No
extra `rec.barrier`.

### 7.2 enq → fill reads (worklist, req, head)
The same full device barrier (I4). The release/acquire chain discipline inside the dispatches is
kept verbatim for the chains (Rev-1 finding 8); the worklist/args need nothing beyond the dispatch
barrier because no group in fill may start before enq completed.

### 7.3 fill → next visit's enq (the reset)
`wcnt`/`args.x` rest state is restored by fill WG 0 (a plain coherent store). Visibility to the next
enq's atomics: fill completes before the next enq dispatch runs, barrier-covered. Visibility to the
next `dispatch_indirect` *hardware* fetch: the reset store is in dispatch v, the fetch is in
dispatch v+1, and the v→v+1 execution dependency (with the `sync()` barrier whose dst includes
DRAW_INDIRECT/INDIRECT_COMMAND_READ) orders them **provably**.

*Audited assumption (the only one):* within one dispatch, the hardware reads the indirect buffer
before any workgroup executes. Vulkan orders the fetch only against *later* barriers, but RADV on
RDNA (the only target) fetches the args once at CP/ME parse time, before ACQ dispatches WGs — no
known hardware re-reads the buffer mid-dispatch. Fallback if an audit rejects this: move the two
reset stores into `attn_qsa`/`attn_qsa_u` (a global-invocation-0 branch under `qc_sets != 0`, +1 u64
push word `ctl` to each — both kernels are always dispatched after fill on every qsa decode path,
`engine.rs:3513` / `engine.rs:3373`, and provably run after the fill dispatch's fetch). Not chosen:
one more push constant on the two hottest kernels to insure against a fetch pattern RADV does not
implement.

### 7.4 Warm step accounting (W=0 decode, kblk ≤ 512)
Per layer: enq = 1–2 WGs of cheap work (guards + one 128 B meta line read per request, all hit →
return); fill = one recorded `cmd_dispatch_indirect` with `x == 0` → GPU no-op, no WG launched, no
atomic executed. The 2046 device-scope acquire exchanges and their meta preloads are gone. Expected:
the profiled `qsa_cache_fill` timestamps collapse from ~48 us/layer to launch-noise, recovering the
measured 0.386 ms/step minus enq's added tag lookups.

### 7.5 Cold burst
`args.x` = dirty sets ≤ `min(8·kblk, sets)` (≤ 8184, well under any limit; per-visit requests are
≤ `8·kblk` by the existing `ncap`/`req` bound). Fill does per-set exactly the work it does today;
the extra atomics are 1 add + 1 max per *distinct set*, ≤ 1024 relaxed device atomics per layer at a
full burst. `dispatch_indirect` skips nothing: `x == 0` no-ops are valid Vulkan.

## 8. Host-side changes, file by file (exact anchors)

### `engine/src/qsa.rs`
1. `QCache` (`qsa.rs:82–96`): add
   ```rust
   /// L-041b ctl block: wcnt@0, indirect args {x,1,1}@16, worklist@32 (qsa_cache.glsl QC_*)
   pub ctl: Slice,
   /// dispatch_indirect args window = ctl[16..28] (12 B)
   pub args: Slice,
   ```
2. New pure helper next to `qc_geometry` (`qsa.rs:98–105`), unit-tested alongside it:
   ```rust
   pub fn qc_ctl_bytes(sets: u32, kblk: u32) -> usize {
       32 + 4 * (8usize * kblk as usize).min(sets as usize)
   }
   ```
3. `Qsa::new` qcache block (`qsa.rs:219–251`): allocate `let ctl = s.alloc(g, qc_ctl_bytes(sets, cfg.kblk))?;`
   (scratch arena — `head`/`req` live there and every arena buffer is `INDIRECT_BUFFER`-usable,
   `gpu.rs:323`), boot-init in the existing boot `Rec` next to the `meta`/`head` fills
   (`qsa.rs:235–240`): zero the whole slice, then `cmd_fill_buffer(rec.cb, ctl.buf, ctl.off as u64 +
   20, 8, 1)` for `args.y/z`. Construct `args: ctl.sub(16, 12)`; store both into `QCache`.
   `debug_assert_eq!(ctl.off % 16, 0, "indirect args alignment")`.
4. Accounting: `cache_bytes` (`qsa.rs:~260`) + unit tests get `qc_ctl_bytes` added; sizes change by
   ≤ 64 KiB — update the expected `(sets, data, meta)` assertions in `qcache_geometry_and_parsing`
   (`qsa.rs:407–421`) only if that test sums the ctl bytes (keep geometry assertions, add ctl ones:
   `qc_ctl_bytes(2046, 512) == 32 + 4*2046`, `qc_ctl_bytes(8, 512) == 32 + 32`).
5. CPU mirror note: `qc_hash` mirror (`qsa.rs`, used by selftest) is unchanged — set computation
   does not move.

### `engine/src/engine.rs`
1. **`QsaEpoch`** (`engine.rs:1053–1075`): add the `clock` cell + `advance()` (§6.3). Construction
   site (`engine.rs:1685`) adds `clock: std::cell::Cell::new(0)`.
2. **`write_tick`** (`engine.rs:2789`, row loop at `2831–2841`): compute `clk` once, write
   `w[o + 9] = clk;` beside `w[o + 8]` (§6.3). Wrap zeroing untouched.
3. **qcache visit block** (`engine.rs:3321–3355`):
   * enq push: insert `.p(qc.ctl.addr).p(qc.meta.addr)` after `.p(qc.head.addr)` and `.p(qc.stats.addr)`
     at the end (u64 order: `sel, req, head, ctl, meta, tick, sealed, stats`); u32 tail unchanged.
     `assert_eq!(pushq.0.len(), 88, "qsa_cache_enq push layout");`
   * fill push: insert `.p(qc.ctl.addr)` after `.p(qc.data.addr)` (order `req, head, meta, data,
     ctl, tick, sealed, base, page_bytes, slot_off, stats`); u32 tail unchanged.
     `assert_eq!(pushf.0.len(), 100, "qsa_cache_fill push layout");`
   * **`rec.dispatch(g, &pcf, &pushf, (qc.sets, 1, 1));` (`engine.rs:3354`) →
     `rec.dispatch_indirect(g, &pcf, &pushf, &qc.args);`**
   * Update the block comment (3316–3321): fill is now a compact worklist launch, zero WGs warm;
     the enq→fill→attn device-barrier rule and "never group" rule are unchanged; note the args
     INDIRECT_COMMAND_READ is covered by `Rec::sync` (no extra `rec.barrier`, unlike the `qsa_union`
     site because these dispatches are ungrouped and already set `pending`).
4. No changes to `qsa_cache_bump` (`engine.rs:4875`), the attn push layouts (`attn_qsa` 168 B,
   `attn_qsa_u` 164 B), `qsa_union`, or the L1152 attention group.

### `engine/shaders/qsa_cache.glsl`
Add `QC_WCNT/QC_ARGS/QC_WL` defines and `row_clock` (§5); extend the header comment with the ctl
block and the reset protocol.

### `engine/shaders/qsa_cache_enq.comp` / `qsa_cache_fill.comp`
§6.1 / §6.2 verbatim; update the two file-header comments (the fill header's "ONE WORKGROUP PER SET"
paragraph becomes "one workgroup per DIRTY SET, grid = ctl.args.x written by enq; zero warm").

### `engine/src/gpu.rs`
**No changes.** `dispatch_indirect` (`gpu.rs:941`) + `sync` (`gpu.rs:863`) already provide the
DRAW_INDIRECT stage bit, prof stamping, and step-mode handling the redesign needs. (The in-function
comment at `gpu.rs:953–958` stays accurate: this new indirect site is ungrouped, like the qsa_union
one.)

## 9. Selftest plan (`engine/src/selftest.rs`, `qsa_cache_case` @ 3088)

Fixture changes:
* Allocate `let ctl = arena.alloc(g, 32 + SETS as usize * 4)?;` (`SETS = 8` ⇒ 64 B) next to
  `req`/`head` (`selftest.rs:3185–3188`).
* Zero it in **both** reset blocks — run A (`selftest.rs:~3270`) and the collide `visit 1`
  (`~3290`) — with `rec.fill(g, &ctl, ctl.bytes, 0)` **plus**
  `unsafe { g.device.cmd_fill_buffer(rec.cb, ctl.buf, (ctl.off + 20) as u64, 8, 1) };` (args.y/z).
  Without the pattern fill `args = {n,0,0}` and the indirect dispatch no-ops silently — pin this.
* Tick fixtures (`selftest.rs:3113–3130`): `tickw[16 + 9] = 7` (visit clock), `tickw2[16 + 9] = 8`
  (epoch bump also advances the clock — mirrors `write_tick`).
* `qvisit` (`selftest.rs:3202–3217`): new push layouts + asserts (88 / 100) and
  `rec.dispatch_indirect(g, &pfill, &pushf, &ctl.sub(16, 12))` in place of `(SETS, 1, 1)`.
* Host readback helper for the rest state: the fixture arena is host-visible (`stats.read` works),
  so `let ctlw = ctl.read::<u32>(0, 8);` after each submit → assert `ctlw[0] == 0 && ctlw[4] == 0`
  (I2) and `ctlw[5] == 1 && ctlw[6] == 1` (boot pattern survives every visit).

Expected counter deltas (existing expectations **all survive unchanged**, because B/collide v1–v3
visit all-miss chains: B `stat1 = cc`, collide `(1,9,…)` / `(2,17,…)` / `(3,26,…)`; C epoch-bump
attn-side `stat2/stat3` semantics untouched):

| Case | What runs | Assertions |
|---|---|---|
| **A** QCACHE=0 (existing) | attn only, `qc = 0` | unchanged: all counters 0; ctl untouched |
| **B** cold miss (existing) | qvisit + attn | unchanged totals + new: `stat7 == 0`, ctl rest-state |
| **D** warm zero-miss (**new**, non-collide) | `qvisit(sel_x)` + attn into `part_d` | `stat1/4/5/6` deltas **0**; `stat7` delta == cacheable count `cc`; `stat2` delta == `4·cc`, `stat3` delta == 0 (attn-side, all hit); `part_d` **bit-identical** to `part_b` (both served from cache — same f16 lines, gate 7.2); ctl rest-state ⇒ **fill launched 0 WGs** (rest-state + zero stat4 proves no fill work happened; no CPU grid knowledge involved) |
| **E** partial miss (**new**) | qvisit with a sel list = half of `sel_x` (cached) + same count of blocks below `ncand` not yet selected (cold) | `stat1` delta == #cold distinct-entry links, `stat4` delta == fills, `stat7` delta == hits, `stat6` delta == 0, ctl rest-state |
| **F** epoch invalidation on warm (**new**; extends C) | after D: qvisit + attn on `tick2` (epoch 2, clock 8) | `stat1` delta == `cc` again (everything re-links: enq tag check misses), fills == cacheable, ctl rest-state, partials within trunc16 tolerance of the exact reference (same check as B) |
| collide v1–v3 (existing) | unchanged scenarios | unchanged counters (all-miss by construction ⇒ `stat7` stays 0 — assert it) |

D/E/F exercise the mandated coverage: **zero-miss** (D), **partial-miss** (E), **full-miss** (B/F),
**multi-slot epoch invalidation** (C with epoch bump + F with warm→bump; sets are shared across
`slot_id = res·8 + slot` and the fixture runs row 0 on res 0 — the collide fixture already forces
17-in-one-set collisions across the shared set space). `qsa.rs` unit test `uhead_sizing` neighbours:
add `qc_ctl_bytes` cases (§8.qsa.rs.4).

Filters: the case stays under the existing `qsa_cache` / `qsa-cache-miss` / `qsa-cache-collide`
filters (`selftest.rs:1128–1130`) — extend, do not rename.

## 10. Worked races (why it is 100 % race-free)

1. **Two enq threads, same set, first link:** one exchange returns 0 ⇒ single `wcnt` reservation,
   single worklist write, single `atomicMax` operand chain; the other appends to the chain. Final
   chain order is the existing atomic-exchange race, deliberately irrelevant because the fill
   insertion-sorts request indices (D-DET, unchanged).
2. **Enq hit bump vs fill meta preload:** different dispatches, full barrier between.
3. **Enq hit bump vs attn tag reads:** word 2 (stamp) vs words 0/1 (tags); attn never reads the stamp;
   dispatches ordered enq→fill→attn anyway.
4. **Enq stamp stores vs each other (same way, two rows):** identical value (§6.3) ⇒ no torn word,
   no ordering effect.
5. **`wcnt` vs `atomicMax(args.x)` (relaxed):** no data dependency; `x = max(slot+1) = count` needs
   only the set of results, all published by the end-of-dispatch barrier. `worklist[s]` publish:
   same barrier (I4).
6. **Fill WG 0 reset vs fill WGs:** touches only `wcnt`/`args.x`, which no fill WG reads; disjoint
   from every other fill write.
7. **Fill WG 0 reset vs next enq / next indirect fetch:** ordered by the v→v+1 dispatch dependency +
   `sync()` barrier (§7.3); §7.3's audited single-fetch assumption is the whole residual risk and it
   is RADV-verified-by-design (CP fetches indirect args before ACQ dispatch).
8. **Fill WG `g` reads `worklist[g]` stale?** Impossible: `g < count` and slot `g` was written in
   this visit (I3+I4); past-count entries are never in range.
9. **`head[set]` non-zero at enq start (would corrupt the `prev == 0` test):** ruled out by I1;
   the walk-cap overflow tail is *not* a leak (head is exchanged to 0 up front, nodes past `QCAP`
   are dropped from processing, not from the chain).
10. **Two layers' pairs interleaved?** No: a visit runs layer `i` fully (enq→fill→attn) before
    layer `i+1`'s enq on the same queue CB; the shared `ctl` is back at rest before the next enq.

## 11. Cross-cutting requirements checklist

* **Replay CBs, no CPU readback:** all per-visit state lives in the tick block (word 8/9,
  host-rewritten per submit) and `ctl` (device-written); pushes carry addresses only. ✔ (I6)
* **Non-replay / prof:** same recorded path; `dispatch_indirect` stamps the prof name (`gpu.rs:962`)
  and prof timestamps land the same slots; `AUX_TRACE` step mode works (`maybe_step` path exists on
  `dispatch_indirect` too via the shared `if !self.grouped || self.step.is_some()` — note it has its
  own copy of the branch, `gpu.rs:959`). ✔
* **W = 0 (`attn_qsa`) and W = 1..7 (`attn_qsa_u`):** neither kernel's interface changes; the
  row/res dimensionality is entirely inside enq's existing `tick_n`-bounded grid, and the worklist
  merges requests from all rows/slots exactly as chains do today. ✔
* **Res slots / epochs:** tags keep the epoch protocol (`row_epoch`, word 8); invalidation still
  costs one bump + (on wrap) one tag-pool zeroing; `ctl` is epoch-agnostic. ✔
* **`qsa_chain` gate, `!pf`, `n <= SPARSE_ROWS`, KVarN tile-0 rule, `sealed_eff`, `CHERRY_RAM_KV`
  / stats-BAR plumbing, probe `--probe qsa` counters 0–6:** all untouched; `stat7` joins them. ✔
* **Determinism gate 7.2 / byte-stable repeats:** I5 + selftest D bit-identity. ✔
* **kernel-kb (CLAUDE.md rule 0):** the implementation MR must append an L-041b entry to
  `bespoke-infer/kernel-kb/` (platform, before/after prof numbers, dead ends from §3).

## 12. Verification protocol (implementation MR)

1. `cargo build` + `cargo test` (`qsa.rs` unit tests: geometry, `qc_ctl_bytes`, hash mirror).
2. On-card selftest: `qsa_cache`, `qsa-cache-miss`, `qsa-cache-collide` (expect `mismatches 0 ok`,
   including new D/E/F assertions and ctl rest-state reads).
3. Full selftest sweep (engine-wide) to catch push-layout asserts elsewhere (grep shows only
   engine + selftest build these pushes; asserts are hard).
4. Perf on the target card, 256 MiB cache (`CHERRY_QSA_CACHE_MIB=256` ⇒ 2046 sets), warm decode,
   prof timestamps: `qsa_cache_fill` per-layer time before ≈ 48 us, expected < 2 us; step time
   −0.35 ms class. `--probe qsa` stats: warm run shows `stat1` growth ≈ 0/layer, `stat7 > 0`; cold
   run shows `stat4` fills and burst grid sizes via `stat1`.
5. Parity: existing QSA parity arms (exact-reference tolerance cells, cache-on vs cache-off bit
   stability across two repeats of the same prompt).

## 13. Risks / follow-ups

* **§7.3 fetch-order assumption:** audited; RADV/RDNA single-fetch. Fallback (§7.3) fully specified
  if an audit demands formal Vulkan ordering.
* **LRU quality:** stamps are now visit-clock (coarser than the old serial clock: two fills in one
  visit tie). Victim determinism is preserved by the request-index sort; expect no measurable
  hit-rate change — confirm with `stat5` (evictions) on a long replay before/after.
* `sets` push word is vestigial in fill; keep for the MR's minimal diff, delete in a follow-up
  sweep alongside the assert constants.
* `stat0` ("visits") now counts *executed* fills — a pure-warm visit does not bump it (D asserts
  this explicitly); the probe README wording, if any, adjusts by one line.
