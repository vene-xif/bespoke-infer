# ROI #15 (renamed in ledger: `PERSIST_MOE_GEMM`) — Expert-stationary persistent MoE GEMM
## Implementation blueprint, shipped 256-K `RAW=1` v4+LUT baseline

**Target:** `bespoke-infer/cores/cherry-inkling2-vulkan/` @ `f47ed2d` (main).  
**Scope:** prefill-only, opt-in (`CHERRY_MOE_PERSIST=1`), gate_up first. Down and A256 are later, separate arms.  
**Baseline tile:** `gemm_mmq` v4+LUT, spec `[9,1,16,4,32,1,WSKIP,RAW=1,KO,1,SOA]`, TM=128, TN=64, TK=32, BUF=2, 28,672 B shaderstats LDS, 128 VGPR, 2 WG/CU.  
**No repo file is edited by this blueprint.**

---

## 0. Corrections folded in from `rt2_pf_gemm_tier3.md`

| rt2 id | disposition in this blueprint |
|---|---|
| BLK-1 | **LDS-accumulator fallback deleted.** `g_acc[RM][RN]` is per-thread; an LDS copy is `256*RM*RN*4 B`, not 256 B. Gate is `0 spills && VGPR <= 168 && measured residency >= 2 WG/CU`. If it fails, reject; do not drop `CH`. |
| BLK-2 | **Barrier count is a gate.** Ping-pong `Xi`: slot 0 -> `Xi[b]`, slot 1 -> `Xi[nb]`, so 2 barriers/tile (+ 2 per 1-in-8 commit tile = 2.25/tile), not 4. Add a barrier column to the verification report. |
| MAJ-1/2/3 | **64-K / 128-K records are out of scope.** This arm runs on the shipped 256-K record. If later composed, land RAWCS first, fork post-RAWCS, and apply MAJ-1 (aligned dword loads + funnel shift), MAJ-2 (`rpre[8]`), MAJ-3 (Plan B 128-K with its table cuts). |
| MAJ-4 | **Non-vacuous selftest required** (§6). `diffs == 0` added to `ok`; synthetic `peitem`/`pecnt`; `count == cap`; multi-row tile; persist vs v4 twin comparison. |
| MAJ-5 | ROI #16 stays rejected; if revived it must fork `gemm_mmq.comp` (v4), not v5. |
| MAJ-6 | Tail is real: 2,304 WGs / 14.4 waves vs baseline 35.8. Gate reports **p99/median WG duration** plus an `ecnt` histogram, not mean ms. |
| MIN-1 | Route push is **64 -> 80 B**; persist GEMM push is **112 -> 128 B** (Vulkan floor, `push_bytes = 256`). |
| MIN-2 | Use **bit 11** (free in `f47ed2d`); no `u16 -> u32` widening needed now. Qualify the ROI label in the ledger to avoid collision with the existing `ROI #15` qsak record. |
| MIN-3 | Anchors below are re-verified against `f47ed2d`. |
| MIN-9 | Chunk epilogue re-reads `items[5+3i]` / `items[6+3i]` per slot (2 `GU32` each). |
| MIN-10 | `arms_for` bit must mirror the shipped-tile gate (`fmt == 9 && !a256 && tn == 64`). |

---

## 1. Data flow and new buffers

Add to `Bufs` (`engine/src/engine.rs:1436-1480`) next to `pitems`/`pitems2` (`:1912-1913`):

```rust
pub peitem: Slice,   // [list0 512 B][list1 512 B]
pub pecnt:  Slice,   // [list0 512 B][list1 512 B]
```

Allocation (`engine/src/engine.rs:1912-1913`):

```rust
peitem: s.alloc(&g, 2 * 128 * 4)?,
pecnt:  s.alloc(&g, 2 * 128 * 4)?,
```

Also add both slices to the zero-fill lists at `engine/src/engine.rs:5357` and `:7875`. Total +2 KiB device memory; KV-pool delta is `floor(2048/page_bytes) = 0` at the pinned page size.

## 2. `moe_route_persist.comp` (new file)

Copy `engine/shaders/moe_route.comp` verbatim, add two `uint64_t` push fields `peitem, pecnt` (push 64 -> 80 B). Inside the existing `if (t < 2u)` loop, before the `s` loop:

```glsl
uint64_t estat  = t == 0u ? p.peitem : p.peitem + 512ul;
uint64_t ecstat = t == 0u ? p.pecnt  : p.pecnt  + 512ul;
for (uint e = 0u; e < p.ne; ++e) {
    uint c = cnt[e];
    U32(estat ).v[e] = ni;                     // first item index of e
    U32(ecstat).v[e] = (c + cap - 1u) / cap;   // ceil(c/cap); 0 when c==0 (cap>=32)
    ... existing s loop emitting items[4+3ni .. 6+3ni] ...
    o += c;
}
```

`items[]`/`plist[]` bytes stay byte-identical to `moe_route.comp`; `moe_route_dec` untouched. `cap >= 32` is a host static assert.

New host function `moe_route_persist` (mirror of `moe_route` at `engine/src/engine.rs:2817`):

```rust
pub fn moe_route_persist(&self, rec, gu_row_tiles, dn_row_tiles) -> Result<()> {
    let b = &self.c.bufs;
    let p = self.g().pipe("moe_route_persist", &[])?;
    let push = Push::new()
        .p(b.ids.addr).p(b.plist.addr).p(b.pitems.addr).p(self.tick).p(b.pitems2.addr)
        .u(self.hp.top_k as u32).u(self.hp.n_exp as u32)
        .u(gu_row_tiles).u(moe_gu().0).u(moe_dn().0).u(dn_row_tiles)
        .p(b.peitem.addr).p(b.pecnt.addr);   // +16 B -> 80
    rec.dispatch(self.g(), &p, &push, (1,1,1));
    Ok(())
}
```

## 3. `gemm_mmq_persist.comp` (new file, fork of `gemm_mmq.comp`)

Fork the shipped v4+LUT IQ3 RAW=1 path only. No new specialization constants; the spec vector stays the v4 MoE 11-word form `[fmt,1,16,rn,32,1,wskip,raw,ko,xq,soa]` (constant ids 0..10). `CH = 2` only.

WG assignment (direct dispatch, no indirect):

- `gx = gl_WorkGroupID.x` -> `m0 = gx * 128` (`M = 2304` -> 18 row tiles).
- `gy = gl_WorkGroupID.y` -> expert id `e` (0..127).
- Grid `(18, 128, 1) = 2,304 WGs`. Counts come from `peitem`/`pecnt` at replay time; no host readback.

Entry, WG-uniform, before any barrier:

```glsl
uint e = gl_WorkGroupID.y;
uint ecnt = GU32(p.pecnt_off).v[e];   // p.pecnt already offset by list (see §4)
if (ecnt == 0u) return;               // empty expert: no barrier, no K loop
uint it0 = GU32(p.peitem_off).v[e];
if (m0 >= p.M) return;
uint64_t wbase = p.w + uint64_t(e) * p.expert_bytes;
float sc = F32(p.scale).v[e];
```

`p` gains `peitem_off`, `pecnt_off` (the list-offset pointers, §4) instead of a `list_id` word.

Weight staging is unchanged: `WT`/`SM`/`FP4_LUT`/`RW`/`RMIS` exactly as `gemm_mmq.comp:434-447`. Accumulators stay in VGPRs: `g_acc0[8][4]`, `g_acc1[8][4]`. **No LDS accumulator array.**

Split `stage()` (`gemm_mmq.comp:218-315`) into:

- `stage_w(k0, b)` = lines `220-313` minus the `stage_x(k0,b)` call at `314`; writes `Wi[b]`, `Ws[b]` only.
- `setup_item(i)` = per-item version of `gemm_mmq.comp:428-433`: reads `GU32(p.items).v[5+3i] -> g_off_i`, `[6+3i] -> g_n_tok_i`, resolves `x_row(tok)` from `p.list`, sets `g_xa`, `g_xok`, `wave_tok0_i`; asserts `[4+3i] == e` in debug.
- `stage_x_item(k0, b, i)` = `stage_x`/`stage_x_q` (`gemm_mmq.comp:167-212`) with base addresses from `setup_item`; writes `Xi[b]`, `Xs[b]` only.

Per-chunk schedule (`CH = 2`, `TK = 32`, `BUF = 2`), barriers counted per 32-K tile:

```glsl
// per-chunk init (repeated for every chunk so b starts at 0)
zero g_acc0, g_acc1 with literal static stores;
raw_load(kb >> 8u); raw_commit(); barrier();   // publish WT/SM/LUT/RW/RMIS
stage_w(kb, 0u); barrier();                    // publish W(kb)

for (uint k0 = kb; k0 < end; k0 += TK) {
    uint b = ((k0 - kb) / TK) & 1u, nb = b ^ 1u;
    if ((k0 & 255u) == 0u && k0 + 256u < end) raw_load((k0 >> 8u) + 1u);
    if (k0 + TK < end && (k0 & 255u) != 224u) stage_w(k0 + TK, nb);   // next W

    // slot 0 -> Xi[b], slot 1 -> Xi[nb]  (ping-pong, 2 barriers/tile)
    uint i0 = base + 0u;
    if (i0 < ecnt) { setup_item(i0); stage_x_item(k0, b, i0); }
    uint i1 = base + 1u;
    if (i1 < ecnt) { setup_item(i1); stage_x_item(k0, nb, i1); }

    barrier();   // publish Xi[b], Xi[nb], and Wi[nb]
    if (i0 < ecnt && (KO != 2u) && (WSKIP == 0u || wave_tok0_0 < g_n_tok_0)) dots_a0(b);
    if (i1 < ecnt && (KO != 2u) && (WSKIP == 0u || wave_tok0_1 < g_n_tok_1)) dots_a1(b, nb);

    barrier();   // retire Xi/Wi[b] before next item or tile

    if ((k0 & 255u) == 224u && k0 + TK < end) {   // superblock commit
        raw_commit(); barrier();
        stage_w(k0 + TK, nb); barrier();
    }
}
// chunk epilogue: re-read items[5+3i]/[6+3i] per slot (MIN-9), use g_acc0/g_acc1
```

`dots_a0`/`dots_a1` are generated by `DEFINE_DOTS_ACC` with static accumulator indices (no dynamic indexing of `g_acc`). `dots_a0(xb)` uses `wb = xb` (Wi[xb]/Ws[xb] with Xi[xb]/Xs[xb]); `dots_a1(wb, xb)` separates them so slot 1 reads `Wi[b]/Ws[b]` (`W(k0)`) with `Xi[nb]/Xs[nb]` (`X(k0, i1)`), NOT next-tile `Wi[nb]` (`W(k0+32)`). `WSKIP` is evaluated per item using that item's `g_n_tok_i` (M1).

Chunk loop:

```glsl
for (uint base = 0u; base < ecnt; base += 2u) {
    ... per-chunk init above ...
}
```

`if (i >= ecnt) continue;` guards are WG-uniform (`base`, `ecnt`, literal slot). No truncation, no cap assert in production.

## 4. Host integration

Toggle and predicate (`engine/src/engine.rs`, near `moe_gu_a256` at `:714` and arm bits at `:778-785`):

```rust
fn moe_persist_on() -> bool {
    std::env::var("CHERRY_MOE_PERSIST").is_ok_and(|v| v == "1")
}
const ARM_MOE_PERSIST: u16 = 1 << 11;
```

In `arms_for()` (`:5174`), after the existing prefill bits:

```rust
if k.pf() && k.spec != 2 && moe_persist_on() && mmq_active() {
    // mirror the shipped-tile gate (MIN-10)
    if let Some(t) = layer("ffn_gate_up_exps.weight") {
        if t.fmt == 9 && !moe_gu_a256(t) && moe_gu().0 == 64 {
            a |= ARM_MOE_PERSIST;
        }
    }
}
```

Call site (`engine/src/engine.rs:4690-4695`): keep the baseline route/GEMM by default; when the toggle and shipped tile gate hold, call `moe_route_persist` and a new `gemm_moe_persist` path. The persist GEMM push carries the list-offset pointers:

```rust
let (peitem, pecnt) = if xdiv == 1 {
    (b.peitem.addr + 512, b.pecnt.addr + 512)
} else {
    (b.peitem.addr, b.pecnt.addr)
};
// push appends .p(peitem).p(pecnt)  -> 112 + 16 = 128 B
```

`gemm_moe_persist` is otherwise identical to `gemm_moe`'s shipped v4 branch except: pipe name `gemm_mmq_persist`, direct dispatch `(ceil(M/128), 128, 1)` instead of indirect, and the two extra push pointers. Keep `raw`, `ko`, `xq`, `wskip` identical so numerics match.

## 5. Kernel-kb

Open a record under `bespoke-infer/kernel-kb/records/` before implementation (ground rule 0), named e.g. `2026-12-01_roi15-persist-moe-gemm_attempt01.md`, documenting the 2-barrier schedule, VGPR gate, and tail measurement.

## 6. Verification (non-vacuous)

1. **Compile:** `glslc -O --target-env=vulkan1.3 -Ishaders` + `spirv-val` for both new shaders.  
   `RADV_DEBUG=shaders,shaderstats`: `0 spills`, `VGPR <= 168`, LDS <= 28,672 B + 0 (persist adds no LDS), **2 WG/CU measured residency** (3 only if composed with a future RAWCS arm). Report dot4 count as **256 per 32-K step per thread** (not per step).  
   Barrier column in the report: baseline 1.25 / persist 2.25 per 32-K tile (2/tile + 2 per 1-in-8 commit tile).

2. **Selftest** (`engine/src/selftest.rs`, `gemm_mmq_check`): add a persist case with:
   - `ecnt in {0, 1, 2, 3, 4, 5, 7}` (forced via host-built synthetic `pitems`/`peitem`/`pecnt`, never by mutating production counts);
   - at least one item with `count == cap` (`cap = tn = 64`);
   - `rows = 256` so `row_tiles = 2` (multi-row tile);
   - both lists;
   - canonical and SoA tensors;
   - compare persist output to the v4 `gemm_mmq` twin and require **`diffs == 0`** (add `diffs == 0` to the `ok` predicate; today `selftest.rs:228-229` only prints diffs).
   - `spec` vector must have all 11 entries (ids 0..10); a missing entry silently runs `RAW=0`/`SOA=0`.
   - TK=32 dense coverage (`tk32_seen`/`rn4_seen`) must remain asserted; persist does not weaken it.
   Run: `selftest --device 03:00.0 --filter gemm_mmq`, 0 FAIL, 0 nonfinite.

3. **Bit invariance:** same `k0` order, same `dotPacked4x8EXT` count, same `iacc -> f32` flush, same `wsc`, same `sc` and epilogue. Only weight reuse changes.

4. **Model:** forward bit-parity at 181/1024/2048 rows, `--chunk 2048`; short KL vs `ref/short.ref.f32` ΔKL <= 5e-4, top1 >= 0.985; deep 32k paired dumps 0 nonfinite; `spec-check --widths 0,1,3,7` 0 mismatches. `AUX_NO_REPLAY=1` on every sweep. Flip bit 11 independently and confirm the cached CB is invalidated, not replayed under the other arm.

5. **Timing (quiet card):** `AUX_PROF=1`, interleave >=3 runs per arm at chunk 512/1024/2048. Report **p99 and median WG duration** plus an `ecnt` histogram (MAJ-6); mean ms alone is not sufficient. Gate: gate_up <= 380 ms standalone or >= 40 ms incremental after an adopted tile arm; reject below 3 % net GEMM-budget win. Boot invariants: 1088 KV pages, 768 MiB reserve, 0 GPUVM faults.

## 7. Non-goals / boundaries

- No change to `gemm_mmq` v4/v5 numerics, `moe_route`'s existing items/plist, decode kernels, or `moe_route_dec`.
- No RAWCS/64-K/128-K record changes in this arm (§0).
- No down projection, no A256, no TN128 in this arm.
- No `WTf`-style table, no f16 scales, no requantization.
- No silently skipped experts: the dynamic chunk loop computes every item; no host readback of counts.
- No reuse of bits 0-10 or 12-15 for this arm; bit 11 only. `1 << 7` stays `ARM_CONV_RUNGRID`.

## 8. Closure map (rt2 -> this blueprint)

| rt2 id | closure |
|---|---|
| BLK-1 | §0, §3 (no LDS accumulator; VGPR gate) |
| BLK-2 | §0, §3 (ping-pong `Xi`, 2 barriers/tile) |
| MAJ-1/2/3 | §0 (explicitly out of scope; composition note) |
| MAJ-4 | §6 item 2 (non-vacuous selftest) |
| MAJ-5 | §7 (ROI #16 rejected) |
| MAJ-6 | §0, §6 item 5 (tail reporting) |
| MIN-1 | §0, §1, §2, §4 (64->80 / 112->128) |
| MIN-2 | §0, §4 (bit 11; ledger label qualified) |
| MIN-3 | §1-§4 (re-verified anchors) |
| MIN-9 | §3 (epilogue re-reads per slot) |
| MIN-10 | §4 (`arms_for` mirrors tile gate) |