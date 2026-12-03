# Stage 2 — IC-Resident Pure-INT8 v_dot4 GEMM: MoE Prefill

**Target:** cherry / gfx1030 (RX 6900 XT, 80 CU, wave64, 64.2 TOPS v_dot4_i32_i8, 128 MB Infinity Cache, ~580 MiB free VRAM). Model: Qwen3.8 Flash Next UD-IQ3_XXS (MoE 512 experts top-10 + shared, hidden D=K=2304, ff=1152, 2*ff=2304).

**Baseline:** `gemm_gu_situ_q8` 662 ms + `gemm_down` 314 ms = 976 ms prefill MoE. **Target ~485 ms (-480 ms)** via pure v_dot4_i32_i8 over an IC-resident int8 weight ring, with X staying Q8_1 per-32.

**References:** `scratch/research_ic_superblock_i8_gemm.md` (feasibility audit); `engine/shaders/gemm_mmq_gu_q8.comp`, `gemm_mmq_v5.comp`, `moe_route.comp`; `engine/src/engine.rs` MoE dispatch (line ~5033); `engine/src/selftest.rs` `gu_fuse_q8_check`.

**Scope:** MoE prefill only (`k.pf() && k.spec != 2`). Dense path (Stage 1) ships first and provides the tested int8 GEMM infra; this spec is Stage 2.

---

## 1. Memory layout — 8-expert IC-resident ring

VRAM buffers (allocated once at model load, in `Gpu::bufs`):

| buffer | size | derivation |
|---|---|---|
| `b.icr_gu` (int8 weights) | 8 * 2304 * 2304 = 42.47 MB | 8 slots * (2*ff) rows * K cols |
| `b.icr_dn` (int8 weights) | 8 * 2304 * 1152 = 21.23 MB | 8 slots * D rows * ff cols |
| `b.icr_sc_gu` (fp32 scales) | 8 * 2304 * 9 * 4 = 663 KB | slot * rows * (K/256) superblocks |
| `b.icr_sc_dn` (fp32 scales) | 8 * 2304 * (1152/256) * 4 = 331 KB | slot * D rows * (ff/256) |
| `b.hot_slot` (u32[512]) | 2 KB | expert id -> ring slot (0..7) or 0xFFFFFFFF |
| `b.pitems_hot` | same as `b.pitems` | hot-expert item list |
| `b.pitems_cold` | same as `b.pitems` | cold-expert item list |

Total new VRAM: ~64.7 MB. Fits in 128 MB Infinity Cache partially (hot working set) and 580 MB free VRAM fully. Ring slots are contiguous per expert; slot stride = matrix bytes. LRU eviction by token count; re-dequant on re-entry (0.036 ms, negligible).

Superblock format (both weights): **256 contiguous int8 values + 1 fp32 scale** (`d_w = max|w|/127` over the 256 values). No per-32 or per-16 secondary scales. This is the only format the stage-2 GEMM consumes.

---

## 2. Hot/cold expert selection in `moe_route.comp`

Extend `moe_route.comp` push constants:

```glsl
layout(push_constant, scalar) uniform P {
    uint64_t ids, list, items, tick, items2;
    uint k, ne, row_tiles, cap, cap2, row_tiles2;
    // NEW:
    uint hot_threshold;   // token_count >= threshold -> hot (default 32)
    uint cold_cap;        // cap for cold item tiles (same as cap)
};
```

`moe_route` already computes `cnt[e]`. Add a second pass that splits experts into two item lists:

- `pitems_hot` (`items` when `hot_only=1`): experts with `cnt[e] >= hot_threshold`, ascending expert order, same triple layout `(expert, offset, count <= cap)`.
- `pitems_cold` (`items2` repurposed, or new buffer): experts with `cnt[e] < hot_threshold`.

Output `b.pitems_hot[0]` = hot item count, `b.pitems_cold[0]` = cold item count. Indirect dispatch words at offsets 4..12 for each, as before.

Threshold default 32 (env `CHERRY_PF_MOE_I8_HOT` strict {16,32,64}). Cold experts never get dequanted: zero wasted dequant, zero ring churn for one-off experts.

---

## 3. Fast coalesced dequant-to-INT8 shaders

New shader `dequant_i8.comp`. One dispatch per batch of up to 8 hot experts, batched over `gl_WorkGroupID.z` (expert slot within batch):

```
layout(local_size_x = 256) in;
layout(constant_id = 0) const uint FMT = 9u;   // 9,6,7,8,10,11
layout(constant_id = 1) const uint ROWS = 2304u; // gate_up 2*ff or down D
layout(constant_id = 2) const uint K = 2304u;    // or ff for down
```

Push constants (scalar, 8-byte aligned):

```
uint64_t w_src, w_dst, scale_dst, tabs;
uint row_bytes, K, M, expert_bytes;
uint fmt, superblocks, expert_base;
```

Algorithm per thread: coalesced load of the source superblock (IQ3_XXS 98 B / IQ2 66-82 B / NVFP4 36 B per 64 values but 256-K record / IQ4_NL 32-value blocks grouped into 256), dequant to f32 in registers, find `max|w|` over 256 values, `d = max/127`, store `round(w/d)` as int8 to `w_dst[slot]` contiguous, store `d` to `scale_dst[slot]` once per 256-block.

Coalescing: each workgroup owns 64 rows (`ROWS/64`? actually 256 threads / 4 = 64 rows per WG slice) and loads 256-weight superblocks with 256-thread coalesced 4-byte loads, mirroring `raw_load` in `gemm_mmq_gu_q8.comp` but writing int8 instead of staging in LDS. No LDS needed beyond codebook LUTs (WT/SM in shared memory for IQ3, FP4_LO/HI for NVFP4, IQ4NL table from `tabs`).

Supported formats and exact KL bounds (from audit §2.1; X unchanged = Q8_1 per-32, zero additional activation KL):

| fmt | format | native relL2 | int8 stage relL2 | extra KL vs bf16 |
|---|---|---|---|---|
| 9 | IQ3_XXS | 0.04-0.06 | 0.04-0.06 (int8 err ~0.004, negligible) | +<0.001 |
| 6/7/8 | IQ2_XXS/XS/S | 0.08-0.12 | 0.08-0.12 | +<0.001 |
| 11 | NVFP4 | 0.012 | 0.015-0.018 | +0.001-0.002 |
| 10 | IQ4_NL | 0.012 | 0.015-0.018 | +0.001-0.002 |

All within engine KL gate (0.006-0.013 typical) because base quantization dominates; int8 staging error is 0.003-0.005 at worst.

Dispatch grid: `(M / 64, 1, batch_size)` where batch_size <= 8. One barrier after the whole dequant dispatch.

---

## 4. Pure v_dot4_i32_i8 MoE shaders

### 4.1 `gemm_pf_ic_moe_gu.comp` — gate_up + SiTU + Q8_1 epilogue

Mirror of `gemm_mmq_gu_q8.comp` ROI #19 path but operands are already int8 (no codebook decode, no per-32 W scale). Tile: TM=128 rows (64 gate + 64 up), TN=64 tokens (RN=4, TY=16), TK=32. LDS: Wi 2*8*128*4=8192 B, Xi 2*8*64*4=4096 B, Xs 2*64*4=512 B, (no Ws/Wm). Total ~13 KB -> 2 WG/CU. VGPR target <=128, 0 spills.

K-loop (per 32-block): load W int8 tile (ds_read_b128) and X int8 tile; `v_dot4_i32_i8` accumulates into int32; per-32 X scale `d_x` applied as fma. Every 8 steps (256 K) multiply the accumulated sum by the single W scale `d_w[sb]` (one fma per 256-block, not per 32). SiTU (SiLU(gate)*up) + Q8_1 quantization epilogue writes `b.act` (40 B per 32 values) for the down GEMM, byte-identical contract to `situ_q8.comp`.

X stays Q8_1 per-32 (option A from audit §2.2): `d_x` per 32-block, no coarsening. Zero additional activation KL.

Push constants (scalar, 120 B + tail, mirror `gemm_mmq_gu_q8` minus SoA plane offsets which are 0):

```
uint64_t w_ring;       // int8 gate_up ring base
uint64_t x;            // xq input base (Q8_1 blocks)
uint64_t y;            // output base (b.act)
uint64_t tick;
uint64_t list;         // plist (pair indices)
uint64_t items;        // pitems_hot
uint64_t scale_ring;   // fp32 W scales
uint64_t hot_slot;     // u32[ne]: expert -> slot
uint row_bytes;        // K (int8 row stride inside a slot = K)
uint K;                // 2304
uint M;                // 2*ff = 2304 (gate_up rows per expert)
uint n;                // 0 (unused, kept for ABI)
uint ldx;              // K
uint ldy;              // 2*ff
uint expert_bytes;     // 2*ff * K (slot stride)
uint xdiv;             // 1 (gate_up reads input rows)
uint acc;              // 0
uint F;                // ff (gate rows per expert; up rows = F..2F)
float beta, lb;        // SiTU
```

Size: 8*8 + 4*? Let's count pointers: 8 pointers = 64 B; then u32 fields row_bytes,K,M,n,ldx,ldy,expert_bytes,xdiv,acc,F = 9*4 = 36 B; beta,lb = 8 B. Total 108 B. Pad to 112 or keep 108 (scalar layout allows unaligned? existing uses scalar, so any size ok but assert in Rust). We'll assert `push.0.len()` in engine.

Slot resolution in shader: `uint slot = hot_slot[expert]; uint64_t wbase = w_ring + uint64_t(slot) * expert_bytes; uint64_t sbase = scale_ring + uint64_t(slot) * (M * (K/256) * 4);`

### 4.2 `gemm_pf_ic_moe_down.comp` — down projection

Same tile (TM=128 or 64 depending on D, TN=64), reads int8 W from `icr_dn` + scales from `icr_sc_dn`, X from `b.act` (Q8_1, SiTU output), writes f32 to `b.dn`. No SiTU (down is linear). Push constants same shape with `M = D`, `K = ff`, `xdiv = top_k` (down reads act rows = n*top_k).

---

## 5. Barrier / ring synchronization across 16 batches of 8 experts

Per prefill MoE visit (engine.rs `visit`, prefill branch), when `ARM_PF_MOE_I8` recorded and `pf_moe_i8_on()`:

```
// 1. route + split
k.moe_route(rec, gu_tiles, dn_tiles)?;   // populates pitems_hot, pitems_cold, hot_slot

// 2. hot path in batches of 8
let hot_count = readback or GPU-side: number of hot experts (pitems_hot item count not enough; use a new
                `b.n_hot` u32 written by moe_route, or derive from hot_slot scan).
// For simplicity: moe_route also writes b.n_hot (new field, u32) = count of hot experts.
for batch in 0..((n_hot + 7)/8):
    // dequant gate_up + down for experts [batch*8 .. batch*8+8)
    dispatch dequant_i8 for gate_up (fmt = gu.fmt) and down (fmt = dn.fmt) into ring slots 0..7
    rec.barrier(g);
    // GEMM over the subset of pitems_hot whose expert is in this batch.
    // Use a filtered item list: engine dispatches a small `moe_batch_filter` compaction,
    // or (simpler, recommended) moe_route is called per-batch with e_start/e_end + hot_only.
    dispatch gemm_pf_ic_moe_gu over pitems_hot_batch
    dispatch gemm_pf_ic_moe_down over pitems_hot_batch
    rec.barrier(g);

// 3. cold path (existing, unchanged)
k.gemm_moe(... pitems_cold ...)   // gate_up fused MMQ + situ_q8 as before
k.gemm_moe(... down ...)          // down MMQ
```

To avoid per-batch moe_route readback stalls, `moe_route` is extended with `e_start`, `e_end`, `hot_only` (see §2) and called per batch for the hot list, and once with `hot_only=0` for cold. This keeps all splitting on GPU; engine holds no per-layer readback. `b.n_hot` not needed; batch count = ceil(n_hot/8) where n_hot comes from a single u32 written by the all-hot moe_route pass (or engine counts via the item list count of distinct experts — simpler: one extra `moe_route` pass with hot_only=1, e_start=0, e_end=ne produces pitems_hot for ALL hot experts; then a `moe_split_hot` compaction partitions by expert groups). 

Given the complexity, the **recommended minimal implementation**: keep a single moe_route pass producing `pitems_hot` (all hot) and `pitems_cold`. Batch the hot GEMM by filtering items with a new `moe_hot_batch.comp` that takes `pitems_hot`, a `batch_id`, and an `experts_per_batch=8` LUT, writing `pitems_batch`. This is one extra dispatch per batch (cheap). Ring slots assigned in the order experts appear in `pitems_hot` grouped order; `hot_slot[expert]` written by moe_route.

---

## 6. Replay bit 27 — `ARM_PF_MOE_I8`

In `engine.rs` constants block (near line 890):

```rust
const ARM_PF_MOE_I8: u32 = 1 << 27;
```

Env gate (default off until GPU-verified):

```rust
fn pf_moe_i8_on() -> bool {
    std::env::var("CHERRY_PF_MOE_I8").is_ok_and(|v| v == "1")
}
```

Arm computation (in the recorded-arm block, `spec != 2` only), near line 5677:

```rust
if pf_arm && pf_moe_i8_on() && k.spec != 2 { a |= ARM_PF_MOE_I8; }
```

Dispatch gate in prefill MoE branch (line ~5033):

```rust
let pf_ic_moe = k.pf() && k.spec != 2 && pf_moe_i8_on()
    && k.arms & ARM_PF_MOE_I8 != 0
    && gu_fuse_q8_layer(gu_w, dn_w);   // same fmt eligibility (9/8 gu, 10/11 dn)
```

When `pf_ic_moe` is true, use the new path (§5) instead of `fuse_q8`. `ARM_PF_MOE_I8` keeps a toggled binary from replaying a CB recorded on the other arm (bit 27 currently free; bits 22/26 also free but reserved).

Speculative verify (`spec == 2`) never sets the bit and always runs the existing `gemm_mmq`/`situ_q8` path — **spec != 2 parity preserved**. Boot-frozen: changing the env after recording invalidates the CB (replay mismatch -> re-record).

---

## 7. Non-vacuous selftest plan

Add `selftest --filter pf_ic_moe_i8` -> `pf_ic_moe_i8_check` in `selftest.rs`, mirroring `gu_fuse_q8_check`:

1. **Dequant correctness (non-vacuous: >=2 formats):** For fmt_gu in {9, 8} and fmt_dn in {11, 10}, dequant a 2-expert tensor into the int8 ring; compare the ring's int8 weights + scales byte-for-byte against the reference int8 expansion produced by the existing MMQ path's `stage`/`raw_load` decode (extracted into a shared helper). Assert 0 byte diffs for weights and 0 ulp diffs for scales (scales may differ in last ulp due to max over 256 vs max over 32; allow <= 1 ulp, assert relL2 of reconstructed weights <= bounds in §3).

2. **Gate_up parity:** Run `gemm_pf_ic_moe_gu` and the reference `gemm_mmq_gu_q8` chain over the SAME XQ input (2 experts * (64+32) pairs, canonical + SoA). Assert the `b.act` Q8_1 byte streams are identical (0 byte diffs). Non-vacuous: both canonical and SoA cases must run (`cases >= 2`).

3. **Down parity:** Feed both Q8_1 streams into `gemm_pf_ic_moe_down` and the reference down GEMM; assert f32 outputs bit-identical (0 ulp diffs).

4. **Cold path:** Construct a routing with `token_count = 16` (< 32) for one expert; assert it lands in `pitems_cold` and its output matches the MMQ path (no dequant into ring; `hot_slot == 0xFFFFFFFF`).

5. **KL gate:** Reconstruct f32 weights from the int8 ring and compute relL2 vs bf16 reference; assert <= 0.06 (IQ3), <= 0.12 (IQ2), <= 0.018 (NVFP4/IQ4_NL).

6. **Occupancy check:** Shader-stats / `AUX_NO_RAW`-style gate: assert the compiled `gemm_pf_ic_moe_gu` reports <= 128 VGPR, 0 spills, and the dispatch achieves >= 2 WG/CU (via existing `occupancy.md` measurement harness). Fail the selftest if spill count > 0.

7. Filter name `pf_ic_moe_i8`; wire into the selftest dispatcher (line ~1940 block) with `if filter.is_empty() || filter == "pf_ic_moe_i8"`.

---

## 8. Expected outcome

| component | current ms | new ms (est.) | saving |
|---|---|---|---|
| MoE gate_up (`gemm_gu_situ_q8`) | 662 | ~331 | -331 |
| MoE down (`gemm_down`) | 314 | ~157 | -157 |
| **MoE total** | **976** | **~488** | **-488** |

Combined with Stage 1 (Dense, ~-161 ms) = ~-649 ms on prefill GEMMs. Dequant overhead ~2 ms total. Pure v_dot4 at ~50 TOPS (78% of 64.2 peak) at <=128 VGPR / 2 WG/CU; if register pressure spills to 1 WG/CU, throughput drops to ~30-35 TOPS and the path is not worth shipping (revert, keep MMQ).

**Risks:** X coarsening is NOT applied (X stays per-32) — the single biggest quality risk is avoided. Ring thrashing if >8 hot experts per layer (measure distribution; if common, raise ring to 16). SiTU fusion must preserve byte-identical Q8_1 output for down (covered by selftest §7.2-3).
