# SPEC — Horizontal fusion of dense prefill Q + K + V + gate GEMMs (`CHERRY_PF_QKVG_FUSE`, replay bit 22)

Status: **design, not landed**. Target core: `bespoke-infer/cores/cherry-inkling2-vulkan` (gfx1030 / RX 6900 XT, RADV wave32).
Owner constraint: read-only git repo; this document is the only artifact written.

## 0. Ground truth used

- `scratch/research_attn_and_dense_gemm.md` §2: 256.9 ms = q 90.7 + gate 92.9 + k 36.9 + v 36.4 over 96 visits (4096 tok, `--chunk 2048`, 48 slots/chunk × 2).
- `engine/shaders/gemm_mmq_v5.comp` (639 lines): dense tile `TX=16, TY=16, RM=4 (TM=64), RN=8 (TN=128), TK=64`, `BUF=2`, `dotPacked4x8EXT`, XQ=1 Q8_1 input. Push block at lines 60–65; row tiling `tile_row()` line 389; dot chain lines 427–525; main loop lines 527–639.
- `engine/shaders/gemm_mmq.comp` (585 lines): v4+LUT tile, `TK=32`, `RM=8`, rolled `jg` spills `g_acc` (comment lines 450–458) — **do not use v4 as the fusion base**.
- `engine/src/engine.rs`: `K::gemm_inner` lines 2741–2827 (push ABI, grid, split-K, ksum); projection fan-out lines 3914–3943 (`L1071`, xq hoist); replay arms lines 815–845, `arms_for` 5375–5444, key 5505–5507; toggles 689–698.
- `engine/src/model.rs:106-124,137-162`; `sdk/weights/src/gguf.rs:39-61` for GGUF type → fmt mapping.
- Direct read of `/mnt/dura/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf` header (GGUF v3, 744 tensors, 63 KV): **§1 table**. `sliding_window_pattern = [1,1,1,1,1,0] × 4` → full layers **5, 11, 17, 23**; `hp.loop.start=6, end=18, count=3`; `slot_layer()` (`engine.rs:1470-1478`) gives 48 visits/chunk = 8 full + 40 SWA.
- `kernel-kb/deadends.md`:
  - runtime `fmt` branch inside `group_dot` changes FMA contraction (2026-11-30 projection uber) → format must be compile-time or branch hoisted around the whole K loop;
  - CB replay freezes pushes and grid; per-visit values must ride the tick block, not pushes (2026-12-01 QSA cache);
  - in-process arm sweep without `AUX_NO_REPLAY=1` measures the first arm (2026-11-27 mmv7 waves);
  - never read u64 BDA tables from shader headers compiled into every kernel (2026-11-27 KV pool);
  - weight buffers need ≥64 B trailing slack when the tensor size is an exact 4096 B multiple (2026-11-24 mmv3/mmv4; `blk*.attn_q.weight` Q8_0 = 7,520,256 B = `0x72c000` is exactly such a case);
  - `CHERRY_DENSE_TK32=1` +3.8 ms and `CHERRY_DENSE_RN4=1` +28.9 ms over 4096 tok — keep the auto tile defaults in the fused arm too.
- `kernel-kb/hardware/gfx1030/`: 80 CU, 64 KiB LDS/CU, 65,536 VGPR/CU, wave32 via `Gpu::pipe_w32`, ~507 GB/s DRAM, 128 MB Infinity Cache.

## 1. Exact tensors: Q, K, V, attention-gate (all 24 layers)

GGUF dims are `[K, M]`; shader `t.k()=2304`, `t.rows()=M`. **"gate" here is `attn_gate.weight` (attention output gate), not the MoE `ffn_gate_up_exps`.** All four are canonical GGUF row-major, `t.soa.is_none()`, `RAW=0` in v5, no codebook tables needed. `t.addr` bases are byte offsets into one weight arena; every buffer must be allocated with **+64 B slack**.

| fmt | GGUF type | block | row bytes (K=2304) | bytes, M=3072 (q/gate) | bytes, M=1024 (k/v) | v5 arm |
|---:|---:|---:|---:|---:|---:|---|
| 2 | Q8_0 (8) | 34 B / 32 | 2448 | 7,520,256 | 2,506,752 | `FMT_Q8_0` |
| 3 | Q4_K (12) | 144 B / 256 | 1296 | 3,981,312 | 1,327,104 | `FMT_Q4_K`, `MIN_TERM` |
| 4 | Q5_K (13) | 176 B / 256 | 1584 | 4,866,048 | 1,622,016 | `FMT_Q5_K`, `MIN_TERM` (v5 only) |
| 5 | Q6_K (14) | 210 B / 256 | 1890 | 5,806,080 | 1,935,360 | `FMT_Q6_K`, `HALF_SCALE` |

Per-layer formats (layer → `fmt(q), fmt(k), fmt(v), fmt(gate)`), read from the shipped GGUF:

```
 0: 5,2,2,2     1: 5,2,2,2     2: 5,2,2,2     3: 2,2,2,2
 4: 2,2,2,2     5: 2,2,2,2     6: 2,2,2,2     7: 2,2,2,2
 8: 2,2,2,2     9: 2,2,2,2    10: 2,2,2,2    11: 2,2,2,2
12: 2,2,2,2    13: 2,2,2,2    14: 2,2,2,2    15: 5,2,2,2
16: 5,2,2,2    17: 5,2,2,2    18: 4,5,2,5    19: 3,4,2,4
20: 4,4,5,4    21: 3,5,5,4    22: 3,4,5,4    23: 4,5,5,4
```

Consequences:
1. The research note's "all four are Q8_0" is true only for layers 3–14 and 5/11 among full layers. Six layers have a Q6_K q against Q8_0 k/v/gate; layers 18–23 mix Q4_K/Q5_K/Q6_K/Q8_0. A fused shader that assumes one format for all four roles is **wrong on 18 of 48 visits per chunk**.
2. Visit-weighted format classes per chunk: **30 visits have 1 class, 14 have 2 classes, 4 have 3 classes** (full layers 5, 11×3, 17×3, 23; SWA includes 18–22).
3. The arm must refuse (fall back to four unfused dispatches) if any of the four `Tensor.fmt` is outside `{2,3,4,5}` or `soa.is_some()` (e.g. a different bundle with IQ2_S/IQ3_XXS dense projections). That is a host-side predicate, not a shader branch.

X inputs (`x_quant_pf`, `engine.rs:2667-2688`): Q8_1 blocks, row stride `(K/32)*40 = 2880 B`, `n` rows. Full visits get three distinct regions `[b.xq, b.xq+stride, b.xq+2*stride]` mapped to `nrm[0]` (q/gate), `nrm[1]` (k), `nrm[2]` (v); `!full` visits share `b.xq` for all four. ROI #12 (`CHERRY_XQ_FUSE`) may emit the same bytes in the rmsnorm epilogue; `x_quant_pf` then returns the already-expanded regions. The fused shader consumes **these** addresses; it never re-quantizes.

Split-K (`split_k`, `engine.rs:1460-1468`, defaults `rows_cap=2048`, `tiles=32`): q, gate `rows=3072` → **ks=1**; k, v `rows=1024` → **ks=2** (K slice 1152, partials in `b.gsplit`, stride `n_rec*1024*4` per slice, then `ksum`). The fused design must preserve this or change numerics.

## 2. Design decision and why

**Primary arm (what `CHERRY_PF_QKVG_FUSE=1` means):** one pipeline/dispatch **per format class present in the visit**; the grid is a compact, zero-waste N-tiled band over the active roles and their row/split tiles. Role, weight pointer, output pointer, X region, row bytes, M and ks come from push-resident BDA tables. The staging/dot/epilogue code is a verbatim copy of `gemm_mmq_v5` with the same `FMT` specialization, so every role's output is **bit-identical** to the current four-dispatch path. 30/48 visits really are a single dispatch across all four roles; mixed visits take 2 or 3 dispatches.

Rejected shortcut: one dispatch for all visits with a runtime `fmt` branch inside the K loop. `deadends.md` 2026-11-30 records ~60 % 1-ulp differences from exactly that in `mmv6_proj_uber`; bit-identity is the product's gate, so this is not acceptable.

Optional stretch variant (Appendix B): one dispatch on every visit via four macro-instantiated monomorphic bodies selected by a *uniform top-level* `fmt` branch (hoisted around the whole K loop). It buys ~5–9 ms more but must pass the same bitwise selftest before it may replace the primary arm. It is **not** part of this toggle's first landing and needs its own replay bit if it ever lands (bit 22 stays the arm bit for both; the binary is boot-static, so a pairwise A/B never mixes them in one process).

## 3. Toggle and replay identity

```rust
/// Strict 0/1 boot-time, default 0: one dispatch per format class replaces the four
/// independent q/k/v/gate prefill GEMM dispatches. spec=2 and decode are untouched.
fn pf_qkvg_fuse() -> bool { cfg01("CHERRY_PF_QKVG_FUSE") }   // next to dense_tk32(), engine.rs:689
const ARM_PF_QKVG_FUSE: u32 = 1 << 22;                       // next to ARM_MMQ_IQ4NL, engine.rs:845
```
- `arms_for` (`engine.rs:5435-5440`): `let pf_arm = k.pf() && k.spec != 2;` then
  `if pf_arm && pf_qkvg_fuse() && mmq_active() && mmq_v5() && mmq_xq() && !skip("proj") { a |= ARM_PF_QKVG_FUSE; }`.
  Same predicate as the dispatch gate (one helper `pf_qkvg_arm(k)` shared by both, so a CB can never be recorded under one predicate and replayed under another).
- `arms` is already field 5 of the replay key (`engine.rs:5505-5507`); adding bit 22 needs **no other key change**. `spec` is also in the key, so a spec=2 CB can never reuse a fused CB.
- Replay safety: every pointer and tile boundary is derived from recording-time state (`layer` tensors, `self.n` → grid.y, `x_quant_pf` regions). The only per-visit value is `n_actual = tick_n(p.tick)` for the tail guard, read from the tick block exactly as v5 does. No per-visit push, no host readback, no grid chosen at replay.
- Ksum: keep the existing two `ksum` dispatches for k/v in the first landing; §4.5 specifies an optional single fused ksum. Both are outside `L1071` and keep the same `n_rec*M` total, so replay is unchanged.

## 4. New shader `engine/shaders/gemm_mmq_qkvg.comp`

`build.rs` auto-registers every `*.comp`, so no build-file edit is needed. Include `dq.glsl`, `#extension GL_EXT_integer_dot_product : require`, `local_size_x = 256`. Specialization constants (ids 0–10, same positions as v5 so the A/B can copy its spec builder):

```
id 0 FMT (unused in the primary arm; pass the class fmt for readability)
id 1 MOE = 0, id 2 TX = 16, id 3 RN = 8 (or 4), id 4 TK = 64 (or 32),
id 5 KS = 1, id 6 WSKIP = 1, id 7 RAW = 0, id 8 KO = 0, id 9 XQ = 1, id 10 RM = 4
```

### 4.1 Push-constant struct (236 B of the 256 B range; exact byte offsets)

GLSL `layout(push_constant, scalar) uniform P { ... }`; Rust `Push::new()` appends fields in exactly this order (all `u64` first, then `u32`; `Push::align(8)` keeps the offsets):

| off | field | meaning |
|---:|---|---|
| 0 | `uint64_t w[4]` | BDA weight bases, role order `0=Q,1=K,2=V,3=gate` |
| 32 | `uint64_t y[4]` | BDA final output bases: `b.q, b.kpre, b.vpre, b.gte` |
| 64 | `uint64_t x[3]` | BDA XQ region bases for `nrm[0], nrm[1], nrm[2]` |
| 88 | `uint64_t tick` | tick block (only `tick_n()` is read) |
| 96 | `uint64_t part` | `b.gsplit.addr`; partial-sum base for ks>1 roles, else ignored |
| 104 | `uint64_t tabs` | codebook BDA, kept for ABI parity; unused by fmt 2/3/4/5 |
| 112 | `uint mtiles[4]` | `ceil(M[r]/TM)`: `{48,16,16,48}` (default RM=4 tile) |
| 128 | `uint M[4]` | `{3072,1024,1024,3072}` |
| 144 | `uint row_bytes[4]` | per-role canonical bytes/row (§1) |
| 160 | `uint xidx[4]` | `{0,1,2,0}` on full visits; `{0,0,0,0}` on SWA |
| 176 | `uint fmt[4]` | per-role fmt; `0` = inactive role in this dispatch |
| 192 | `uint ks[4]` | `{1,2,2,1}` (from `split_k`) |
| 208 | `uint K` | 2304 |
| 212 | `uint n_rec` | recorded/grid batch (`self.n`, padded bucket), for part strides |
| 216 | `uint n_roles` | 1..=4 |
| 220 | `uint n_groups` | 1 for one format class; kept for the stretch variant |
| 224 | `uint wskip` | `wskip()` (AUX_WSKIP) |
| 228 | `uint ko` | `AUX_GEMM_KO` timing knockout |
| 232 | `uint acc` | 0 (no fp32 accumulation into y on prefill) |
| 236 | — | 20 B zero tail (dispatch resizes to 256) |

`ldy` is **not** a field: the output row stride is `M[rid]` (`engine.rs` pushes `p.ldy = t.rows()`; `gemm_mmq_v5.comp:631` uses it as the output row stride, not as NMAX). `n` is not a field: the shader always uses `tick_n(p.tick)` for the actual row count, while `n_rec` freezes the partial-sum stride.

BDA pointer table = `w[4] | y[4] | x[3]` (11 u64, 88 B) in push constants. **No shader-side u64 descriptor dereference** — `deadends.md` 2026-11-27 records a RADV compute-ring wedge from reading a u64 BDA address table inside a shader header; keeping the pointers in the push block avoids that mechanism entirely.

### 4.2 LDS / shared layout

Identical shapes to `gemm_mmq_v5.comp:33-47`, allocated to the worst case over fmt 2/3/4/5 (so the allocation does not depend on role):

```
Wi[2][16][TM=64]  int   =  8192 B     // BUF=2, K4=8*TK/32=16
Ws[2][4][64]      float =  2048 B     // 2 half-scale slots (Q6_K)
Wm[2][2*64]       float =  1024 B     // Q4_K/Q5_K min term
Xi[2][16][TN=128] int   = 16384 B
Xs[2][2*128]      float =  2048 B
Xsum[2][2*128]    float =  2048 B
WT/SM/FP4/IQ4NL           =      0 B   // no IQ/MXFP4 role in the arm
-----------------------------------------
total                          31744 B = 31.0 KiB
```
`2 × 31,744 = 63,488 B ≤ 64 KiB` → **2 workgroups/CU** on gfx1030. With RN=4/TN=64 the total drops to 21,504 B (21.0 KiB) but occupancy stays 2/CU. Copy the v5 staging pre-expansion order and barriers verbatim (`stage32`, `stage_x_q`, `stage`, `dots_jg`, `dots`): a `stage_X` rewrite would break bit-identity.

### 4.3 Grid decomposition (zero wasted work)

Let `TN = RN*TY` (128 default), `TM = RM*TX` (64). Host computes, for the active format class:

```
band[r] = mtiles[r] * ks[r]                 // 48, 32, 32, 48 with defaults
grid.x  = sum band[r]                        // 160 band tiles for a 4-role class
grid.y  = ceil(n_rec / TN)                   // 16 at chunk 2048, 8 at chunk 1024
grid.z  = 1
```

Shader decodes the band once, uniformly for the whole workgroup:

```
uint bid = gl_WorkGroupID.x, base = 0, rid = 0, tile = 0, slice = 0;
for (uint r = 0; r < p.n_roles; ++r) {
    if (p.fmt[r] == 0u) continue;
    uint span = p.mtiles[r] * p.ks[r];
    if (bid < base + span) {
        rid = r;
        tile  = (bid - base) / p.ks[r];
        slice = (bid - base) % p.ks[r];
        break;
    }
    base += span;
}
uint m0 = tile * TM;
uint g_off = gl_WorkGroupID.y * TN;
uint n_actual = tick_n(p.tick);
if (g_off >= n_actual || m0 >= p.M[rid] || rid >= p.n_roles) return;
uint g_n_tok = min(TN, n_actual - g_off);
```

No WG covers a nonexistent row tile: k/v get `mtiles=16`, q/gate `48`, and the role loop in the host builds `grid.x` from the per-role spans, not from a padded common M. Splits are inner (`slice = band % ks`), so q/gate get exactly one slice and k/v exactly two — no duplicated q/gate work.

### 4.4 K loop, routing, epilogue

Per role, with `Kspan = p.K / p.ks[rid]`, `kb = slice * Kspan`, `end = kb + Kspan`:

```
wbase   = p.w[rid];  row_bytes = p.row_bytes[rid];  M = p.M[rid];
xbase   = p.x[p.xidx[rid]];                 // Q8_1 blocks, 40 B / 32 K
kspan   = Kspan;
ybase   = (p.ks[rid] > 1u)
        ? p.part + uint64_t(slice) * uint64_t(p.n_rec) * uint64_t(M) * 4u
        : p.y[rid];
```

Then the body is `gemm_mmq_v5.comp:549-639` verbatim with `fmt` from `p.fmt[rid]` (primary arm: specialization constant, same value for every active role in the dispatch; stretch arm: macro body). Token→x-row mapping stays `g_off + tok` (`x_row()` degenerates for `MOE=0`). Epilogue writes `ybase + (tok*M + m)*4`, skips `tok >= g_n_tok`, skips `m >= M`, and does `if (p.acc != 0u) v += F32(ya).v[0]` (acc is 0 on this path). `WSKIP` uses the same wave-uniform `wave_tok0` broadcast as v5 so all barriers stay uniform.

Barriers: identical count/order to v5 (`barrier()` after each `stage`/`dots` pair; one per TK tile in the non-RAW double-buffer loop). The fused dispatch is inside the existing `L1071` group, so `Rec::dispatch` emits no per-dispatch barrier; the group-end barrier is the single RAW epoch before conv/qkvr. Split-role partials require the explicit barrier before `ksum` exactly as `gemm_inner:2815-2823` does today.

### 4.5 Optional fused ksum (second landing step)

New `ksum_qkvg.comp`, push `{ uint64_t part[2], y[2]; uint total, ks; }`, `local_size_x=256`, one dispatch replacing the two ksum calls:

```
i = gl_GlobalInvocationID.x;
rid = i < total ? 0 : 1; j = i - rid*total; if (j >= total) return;
s = 0; for (k=0; k<ks; ++k) s += F32(part[rid]).v[k*total + j];
F32(y[rid]).v[j] = s;
```
`total = n_rec*1024`, `ks=2`, ascending slice order — bit-identical to two `ksum` dispatches. Grid `ceil(2*total/256)`. This is a separate commit step; the first landing keeps the two original ksum dispatches and still satisfies the parity gate.

## 5. Host integration (`engine/src/engine.rs`)

1. Add `pf_qkvg_fuse()` and `ARM_PF_QKVG_FUSE` (§3); add `pf_qkvg_arm(k)` shared by `arms_for` and the dispatch gate.
2. In `K`, add:
   ```rust
   fn gemm_qkvg(&self, rec: &mut Rec, spec: &[u32], roles: &[usize],
                w: [u64;4], y: [u64;4], x: [u64;3],
                xqr: [u64;3], ko: u32) -> Result<()>
   ```
   It builds the §4.1 push in field order, computes `band`/`grid.x` from `mtiles[]`, `ks[]`, `fmt[r]`, records `rec.tag = Some("qkvg")`, dispatches via `self.mmq_pipe("gemm_mmq_qkvg", spec)` (so wave32/wave64 A/B works), then emits the ksum barrier per split role.
3. Replace the four `proj(...)` calls at `engine.rs:3933-3938` for q, gate, k, v with:
   ```rust
   if pf_qkvg_arm(k) && xqr != [0;3] && [fmt_q,fmt_k,fmt_v,fmt_gate].all(supported) {
       // group roles by fmt; one gemm_qkvg dispatch per class
       rec.group_begin_t("L1071");
       ... gemm_qkvg(...) ...
       rec.group_end(g);
       ... ksum for k and v ...
   } else { /* existing four proj calls, unchanged */ }
   ```
   `rel` and `sink` stay as separate projections — they have different K/M and must not be pulled into this arm. `attn_k_conv_proj`/`attn_v_conv_proj` on full visits likewise stay separate (K=2304, M=1024 but different output semantics and X region).
4. Weight `row_bytes` and `M` come from the four `Tensor`s; `fmt` from `Tensor.fmt`; no hard-coded formats. Weight allocations already add the +64 B slack; **verify** it for all four in the new path (q Q8_0 is the exact-page case).
5. No new scratch allocation, no new device buffer, no extra VRAM. `xq` reuse is the same three regions as today.

## 6. Resource budget and expected saving

### 6.1 Budget (default TK=64, RN=8, RM=4, wave32)

- LDS **31,744 B** (31.0 KiB), 2 WG/CU; with TK32/RN4: 21,504 B.
- Registers: copy of v5's static `g_acc[RM][RN]` = 32 floats + prefetch/decode temporaries; shipped v5 measures **128 VGPRs / 0 spills** on wave32 (engine.rs:750-752). The fusion adds only uniform role decode and per-role scalar fetches; it keeps **one** accumulator live and never holds two roles' accumulators. Target: **≤128 VGPRs, 0 spills**. Verify with `RADV_DEBUG=shaders` (`Pre-Sched`/`Post-Sched` VGPR, scratch/spills) on all four format classes; if a class exceeds 128, split that class into separate dispatches (already the primary design) or move the role-decode scalars to LDS — never raise the accumulator count.
- No subgroup assumption: role decode uses `gl_WorkGroupID`, reductions/subgroup shuffles remain the v5 wave-size-agnostic tree (`subgroupShuffleXor`), so wave32 and wave64 twins both work.

### 6.2 Work accounting (per visit, chunk 2048)

| path | dispatches | GEMM workgroups | 160-WG rounds |
|---|---:|---:|---:|
| current q/gate/k/v | 4 GEMM + 2 ksum | 768+768+512+512 = 2560 | 5+5+4+4 = **18** |
| fused, one format class | 1 GEMM + 2 ksum | 160×16 = 2560 | ceil(2560/160) = **16** |
| fused, two classes | 2 GEMM + 2 ksum | still 2560 | 17 (one class gets a partial tail) |
| fused, three classes | 3 GEMM + 2 ksum | still 2560 | 17–18 |

The saving mechanism is **tail-wave packing plus fewer dispatches**, not less arithmetic and not less X traffic: a workgroup still owns exactly one (role,row tile,token tile,split) and stages its own X tile. Do not claim 4× X reuse — with one live `g_acc` and ≤128 VGPRs, holding four roles' accumulators (4×32 floats) or their LDS mirrors (4×32 KiB) is impossible, so persistent-X overlap is out of scope (see §7 risk).

### 6.3 Expected ms vs 256.9 ms

- Perfect-packing limit: 2 of 18 rounds removed → 11.1 % of the GEMM GPU time ≈ **28.5 ms**, plus ~0.5–2.4 ms of dispatch/launch reduction (244 fewer GEMM dispatch calls over 96 visits; 70 fused dispatches/chunk vs 192 today, at ~2–10 µs each) → **~29–31 ms**.
- Weighted by the actual class mix (30/48 single, 14/48 two, 4/48 three classes): ≈ 8–9 % of GEMM time → **20–27 ms**.
- **Expected: 256.9 → 228–238 ms (−19 to −29 ms, 7–11 %)** for the primary arm; **220–232 ms (−25 to −37 ms)** if the macro single-dispatch variant passes. `research_attn_and_dense_gemm.md`'s 30–60 ms is the optimistic ceiling: 30 ms requires perfect packing on every visit; 60 ms additionally requires X-staging work to disappear, which the tile analysis above does not support. Gate on paired measurement, not on the projection.
- Acceptance for promotion: median ≥15 ms saving over 4096 tok/chunk-2048 in ≥2 paired ABBA runs with ≤2 ms spread, **0 output bit-diffs**, 0 spills, no TDR. Below 15 ms keep the toggle default 0 and record the negative in `kernel-kb/deadends.md`.

## 7. Edge cases and failure modes

| case | handling |
|---|---|
| tail token tile (`n_rec % TN != 0`) | grid.y from `n_rec`; actual `n_actual = tick_n(p.tick)` at replay; `g_n_tok = min(TN, n_actual-g_off)`, xq scale 0 for invalid tokens, epilogue skips them — exactly v5. Fixture n=129, 130, 2047, 2048. |
| chunk 1024 vs 2048 | grid.y = 8 vs 16; `n_rec` recorded per CB; replay key already buckets `nb`. Chunk 512 also legal in principle; 1024/2048 are the measured configurations. |
| `M` not divisible by 64 (other bundles) | `mtiles[r] = ceil(M[r]/TM)`, epilogue row guard retained; if a role has a partial row tile, the band still has no other role's wasted tile. |
| split-K k/v (`ks=2`) | band span `mtiles*ks`; partials into `part + slice*n_rec*M*4`; explicit barrier then ksum; ascending slice order preserved bit-for-bit. If `CHERRY_SPLITK_TILES/ROWS` changes ks, the host recomputes `ks[4]`; selftest must run the ks=1 and ks=2 cases. |
| `spec == 2` verify | arm off (`pf_arm` false); verify streams keep all four original dispatches and ksums. Bit-identity of the spec-check path is a hard gate. |
| decode / `k.n < gemm_min` | `k.pf()` false → arm off. No effect on the 11.8 ms/step decode path. |
| replay CB freeze | no per-visit push, no data-dependent grid; arm bit 22 in key; `AUX_NO_REPLAY=1` for any in-process arm sweep (deadend). |
| `CHERRY_XQ_FUSE=1` | consume rmsnorm's xq regions; `xidx` still `{0,1,2,0}` / `{0}`; never emit a second x_quant writer. |
| `CHERRY_DENSE_TK32/RN4` | inherit same spec calculation as `gemm_inner`; selftest covers (64,8) default and at least one (32,4) case; replay bits 12/13 already distinguish. |
| unsupported fmt / SoA dense | host predicate refuses and keeps the four-dispatch path; never pass a Q8_1 X region to a shader that expects f32 X. |
| `AUX_EMU`, `AUX_SKIP=proj`, profiling mode | arm off, matching `arms_for`'s other prefill arms. |
| weight buffer tail | all four tensors allocated with +64 B slack; q Q8_0 (7,520,256 B) is the exact-page case from the deadend. |
| cache | weight bytes per layer 11.8–19.1 MiB; with 128 MB IC the four weight sets are cache-resident, so DRAM bandwidth is not the saving mechanism. |

## 8. Selftest plan (non-vacuous)

Add `gemm_qkvg_check` to `engine/src/selftest.rs` under a new `--filter qkvg` case. Structure:

1. **Real weights, representative layers.** For each of `L ∈ {0, 3, 5, 15, 17, 18, 19, 20, 21, 23}` pick the actual `blk.L.attn_{q,k,v,gate}.weight` tensors via `model.gguf.bytes(name)`, copied into `Arena` slices with `+64` B slack. This set covers Q8_0-only (3,5), Q6_K+Q8_0 (0,15,17), Q4_K/Q5_K/Q6_K/Q8_0 mixtures (18–21,23), both full-X and shared-X layouts. Refuse to run (fail loudly) if the model lacks any of these formats.
2. **Distinct deterministic inputs.** Seed LCG (`selftest.rs:10-13`) separately per norm region: `x0[n,K]`, `x1[n,K]`, `x2[n,K]`, with `x1/x2` deliberately different from `x0`. Full layers use `xidx={0,1,2,0}`; SWA uses `{0,0,0,0}` with one X. Run `x_quant.comp` into three disjoint xq regions (same layout as `x_quant_pf`). A wrong `xidx` routing therefore produces different bytes, not a false pass.
3. **Reference = shipped path.** In one recorded-and-submitted `Rec`, dispatch four `gemm_mmq_v5` with the current spec `[fmt,0,16,rn,tk,ks,1,0,ko,1,4]` and the current push (one per role, split as needed) into `y_ref_q/k/v/gate`, followed by the two original `ksum` dispatches for k/v. Use `g.pipe_w32` and `g.pipe` twins where supported.
4. **Fused path.** Dispatch `gemm_mmq_qkvg` for each format class of the layer into disjoint output slices `y_got_*`, plus the same ksum handling. Use identical tile/TK/RN/WSKIP/KO.
5. **Assertions (all must hold):**
   - `y_got_r` **bitwise equal** (`f32::to_bits`) to `y_ref_r` for every element of all four roles, including k/v after ksum. Expected 0 diffs; any diff is FAIL (not a tolerance check).
   - 0 non-finite outputs; guard bands (4 KiB before/after every output and gsplit slice, prefilled with `0xdeadbeef`) unchanged after dispatch — catches role/y/x crosstalk and OOB writes.
   - CPU oracle sanity: `gemm2` dequant reference on a reduced row subset, rel L2 ≤ 1e-2 (same gate as `gemm_mmq_check`) — prevents two wrong GPU paths agreeing with each other.
   - wave32 vs wave64 fused outputs bitwise equal (when `supports_w32()`), matching v5's existing twin contract.
   - Cases: `n ∈ {16, 128, 129, 2048}` (tail tile + full tile), `(TK,RN) ∈ {(64,8),(32,4)}`, both `ks` states from `split_k(1024,2304)=2` and an `AUX_NO_SPLITK=1` fixture (ks=1). Every case prints `fmt`, layer, `n`, tile, diff count.
6. **Non-vacuity / negative controls (run once in the same selftest binary):** intentionally (a) permute `xidx[1]↔xidx[2]` and (b) swap `w[0]↔w[3]` in a copy of the fused push, and assert the checker reports `FAIL` with >0 bit diffs and the guard bands intact. If the negative controls pass, the harness is vacuous and the gate is invalid.
7. **Engine-level gates:** `CHERRY_PF_QKVG_FUSE=1` vs `0`: `forward 4096` outputs bitwise identical (spec !=2), `spec-check --widths 0,1,3,7` 0 mismatches (spec=2 untouched), `selftest --filter qkvg` 0 FAIL, `RADV_DEBUG=shaders` shows ≤128 VGPR / 0 spills / 31,744 B LDS, `CHERRY_CB_TRACE` shows the arm bit 22 changes the key when toggled. A/B with `AUX_PROF=1` or `AUX_NO_REPLAY=1`, 3+ alternating runs, median of q/gate/k/v labels vs the 256.9 ms baseline.

## 9. Kernel-kb obligations (after the gate, not before)

- Record `kernel-kb/records/2026-12-01_pf-qkvg-fusion_attempt01.md` with the full schema (`task`, `platform`, `stage: refine`, `state: compute/launch-bound`, `action`, `compiled`, `correct`, `tolerance: bitwise`, `latency_ms`, `speedup_vs_baseline`, `verifier`, `verdict`) and the per-layer format table; add one `index.md` line and, if rejected, one `deadends.md` line (`<date> | gfx1030 | dense prefill QKVG fusion | <what failed> | <why> | <do not retry if>`).
- Do **not** record a speedup without the paired baseline and the exact command; do not promote the default from 0 on a single run.

## Appendix B — strict one-dispatch variant (only if owner requires it)

Same push and grid as §4, but all four roles are always active in one dispatch. Generate four monomorphic bodies with a macro parameter `F`:

```
#define QKVG_BODY(F, SUF) void body_##SUF(uint rid, uint64_t wb, uint64_t xb, uint64_t yb, uint kspan, uint kb) { \
    const uint fmt = F; /* compile-time inside this instantiation */ \
    ... verbatim stage32/stage_x_q/dots_jg/dots with fmt ... \
}
QKVG_BODY(FMT_Q8_0, q8) QKVG_BODY(FMT_Q4_K, q4) QKVG_BODY(FMT_Q5_K, q5) QKVG_BODY(FMT_Q6_K, q6)
```

`main()` selects with one **uniform** top-level chain outside any K loop:
`if (f == 2u) body_q8(...); else if (f == 3u) body_q4(...); ...`.
This satisfies the deadend's "format branch hoisted around the whole group loop" condition: ACO constant-folds each body, so each role's FMA contraction matches its separate v5 pipeline. Risks: ~4× source/ISA footprint, possibly higher VGPR from the union of branches (must re-measure the 128 VGPR budget), and a new replay bit if it ever becomes the default. Until the bitwise selftest in §8 passes for all four bodies on real tensors, this variant stays unimplemented; the primary arm is the shipped interpretation of `CHERRY_PF_QKVG_FUSE=1`.
