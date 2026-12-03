# Prefill Tier 3 — ROI #15 / ROI #16 implementation spec (CHERRY, 2026-12-01)

**Status:** read-only spec. No repo file edited, no GPU binary run. Evidence tags: `[M]` = repository fact or owner measurement; `[I]` = arithmetic projection, not measured.

**Red-team resolution (pass 1).** `rt1_pf_roi15.md` found four correctness blockers (B1 arm-bit collision, B2 >4-item truncation, B3 missing list slice, B4 monolithic `stage()`) and five major findings (M1 per-item WSKIP guard, M2 empty experts, M3 chunk reset, M4 register pressure, M5 decode-path isolation). All are resolved in §0/§1/§2.4/§3 below; §4's old "second pass" wording is removed. ROI #16 remains rejected.

**Why this exists.** Quiet-card A/B refuted `CHERRY_A256=1` (+54 ms on `gemm_gate_up`) and `CHERRY_MOE_TN128=1` (+481 ms on `gemm_gate_up`) at n=2048; TN128 pads 48 % of token slots and A256 doubles row tiles (18→36) without RAW=1. The shipped RAW=1 TN=64 tile (128×64×32) remains best. Target budget: MoE GEMM **447 ms gate_up + 175.5 ms down = 622.5 ms** (`prefill_audit_gemm.md:7,55-58`). Accept a change only on a quiet card with bitwise correctness first. Per repo ground rule 0, implementation must open a `bespoke-infer/kernel-kb/` record before writing either kernel.

---

## 0. Baseline facts (exact anchors)

| fact | evidence |
|---|---|
| `D=2304`, `ff=1152`, `top_k=8`, `n_exp=128`, `NMAX=2048`, 24 physical layers / 48 visits | [M] `engine/src/model.rs:83-99`, `engine/src/engine.rs:12,605,1603-1622` |
| Gate_up shipped tile: v4+LUT `gemm_mmq` spec `[9,1,16,4,32,1,WSKIP,RAW=1,KO,1,SOA]`, TM=128, TN=64, TK=32, BUF=2, 29,696 B declared / 28,672 B shaderstats LDS / 128 VGPR / 2 WG/CU | [M] `engine.rs:2627-2628`, `gemm_mmq.comp:19-23,35-75,451-489`; `prefill_audit_gemm.md:74,167` |
| Down tile: v5 NVFP4 spec `[11,1,16,4,32,1,WSKIP,RAW=0,KO,1,4,SOA]`, 15,360 B, 4 WG/CU | [M] `engine.rs:2622-2625`, `gemm_mmq_v5.comp:264-278`; audit `:75,170` |
| `A256` and `TN128` are **both OFF by default**: `mmq_a256()` requires `CHERRY_A256=1` | [M] `engine.rs:489-491,620-622`. Note stale comment at `:485-488` claims default-ON and `CHERRY_NO_A256`; code wins. |
| `moe_route` = one 1024-thread WG; `np=n*8=16,384`; `cnt[e]` mean 128, σ≈11.27; item cap = TN | [M] `shaders/moe_route.comp:7-17`, audit `:86-96` |
| **All 128 experts are active at n=2048.** Binomial tail P(count=0)=(127/128)^16384≈2.6e-56 | [I] from `np=16,384`, `p=1/128` |
| Tail multiplicities at cap 64: P(C>64)≈1, P(C>128)=0.4765, P(C>192)=5.3e-8, P(C>256)=8.2e-24. `E[ceil(C/64)]=2.482`; at cap 128: 1.482 | [I] Poisson(128); audit `:92-96` |
| Free VRAM at boot ≈539 MiB (15,829/16,368 MiB), 1088 KV pages with `CHERRY_RESERVE_MIB=768` | [M] `engine/LOG.md:781`; `engine.rs:1799-1801,1900-1911` |
| Staging scratch is allocated **before** KV-pool sizing; adding S bytes to `ours` removes `floor(S/page_bytes)` KV pages | [M] `engine.rs:1628,1806,1899-1910,1926` |
| Replay arm bits **0–10 are occupied**: 0–3 router/ctrl, 4 `ARM_ROUTER_GEMV1`, 5 `ARM_ATTN_FUSE`, 6 `ARM_CONV_KV_ROPE`, **7 `ARM_CONV_RUNGRID`**, 8 `ARM_QKVR_4ROW`, 9 `ARM_PF_NO_KVQ`, 10 `ARM_QSAK_LDS`; 11–13 allocated to ROI #9–11 (owner). **Only 14 and 15 are free** | [M] `engine.rs:654-670,5034-5092` (bits 0–10); 11–13 per owner allocation. **`1<<7` is NOT free** — the earlier spec line claiming so was wrong. |

---

## 1. ROI #15 — Expert-stationary persistent MoE GEMM

### 1.1 What `moe_route` emits, and the new `eitem`/`ecnt` arrays (fixes B3, m1, m2, M5)

`shaders/moe_route.comp:8-11,23-37`:

- `items[0]=ni` (item count), `items[1]=row_tiles`, `items[2]=ni`, `items[3]=1`; indirect grid `(x=row_tiles, y=ni, z=1)` from `items.sub(4,12)` (`engine.rs:2652`).
- Entry `i`: `items[4+3i]=expert`, `items[5+3i]=plist start`, `items[6+3i]=count≤cap`.
- `plist[offs[e]+cur[e]++]=pair index` (`:41-45`). `offs/cnt/cur` are LDS-only (`:9-11`) and vanish at dispatch end.
- Host allocation: `pitems`, `pitems2` are `(4+3*(128+NMAX*8/32))*4 = 7,696 B` each (`engine.rs:1797-1798`): 640 item slots. TN64 needs ≤256, TN32 ≤512 — headroom exists, but no per-expert `(start,count)` array exists today.

**New buffers.** Add to `Bufs` next to `pitems`/`pitems2` (`engine.rs:1797-1798`):

```
peitem: s.alloc(&g, 2 * 128 * 4)?,   // 1024 B: [list0 512][list1 512]
pecnt:  s.alloc(&g, 2 * 128 * 4)?,   // 1024 B: [list0 512][list1 512]
```

Total +2 KiB device memory (KV-pool delta must be re-checked against the 1088-page boot invariant; `floor(2048/page_bytes)` is 0 at the pinned page size).

**New route shader `shaders/moe_route_persist.comp`** — a *copy* of `moe_route.comp`, never an in-place edit (M5). Same 1024-thread WG, same `ids/list/items/tick/items2`, same `k/ne/row_tiles/cap/cap2/row_tiles2` push fields, plus two u64 pointers `peitem`, `pecnt` (push grows 112→128 B, within the Vulkan 1.3 guaranteed minimum). Inside the existing `if (t < 2u)` loop (`:19-38`), before the `s` loop:

```
uint64_t estat = t == 0u ? p.peitem : p.peitem + 512ul;   // list slice
uint64_t ecstat = t == 0u ? p.pecnt  : p.pecnt  + 512ul;
for (uint e = 0u; e < p.ne; ++e) {
    uint c = cnt[e];
    U32(estat ).v[e] = ni;                  // FIRST item index of e, before the s loop
    U32(ecstat).v[e] = (c + cap - 1u) / cap; // ceil(c/cap); c=0 -> 0 since cap>=32
    ... existing s loop emitting items[4+3ni .. 6+3ni] ...
    o += c;
}
```

`ni` is the running item index, so items `[eitem[e], eitem[e]+ecnt[e])` are exactly expert `e`'s contiguous items. `eitem[e]` for `c=0` equals the next expert's first item and `ecnt[e]=0`; the persist GEMM early-returns on `ecnt==0` and never dereferences it (§1.2, m1). Host static assert `cap>=32 && cap2>=32` (shipped 32/64/128) makes the `(c+cap-1)/cap` form safe (m2). `items[]`/`plist[]` bytes stay identical to the original route; decode `moe_route_dec` (`engine.rs:2494-2511`) untouched.

**List slice threading (fixes B3).** `gemm_moe` already selects `items` by `xdiv` (`engine.rs:2710`): `xdiv==1` → `pitems2` (down), else `pitems` (gate_up). The persist push carries the *already-offset* pointers:

```
let t = if xdiv == 1 { 1usize } else { 0usize };
... .p(b.peitem.addr + (t * 512) as u64).p(b.pecnt.addr + (t * 512) as u64) ...
```

so the shader needs no `list_id` word: `eitem = GU32(p.peitem).v[e]`, `ecnt = GU32(p.pecnt).v[e]` always refer to the correct list. `GU32` (coherent) matches the baseline's read of `GU32(p.items)`, and the route writes with `U32(...)` as before; the dispatch boundary publishes the writes.

### 1.2 Work assignment, grid, entry sequence (fixes B1, M1, M2, m1)

New shader `shaders/gemm_mmq_v5_persist.comp`, forked from `gemm_mmq.comp:117-161,218-315,317-517` (IQ3 RAW=1 gate_up) with a separate specialization derived from `gemm_mmq_v5.comp:228-350,390-600` (v5 RAW=0 A256 down).

- `gx = gl_WorkGroupID.x` → row tile `m0 = gx*TM` (TM=128 shipped; 64 on A256).
- `gy = gl_WorkGroupID.y` → **expert id** `e` (0..127). `wbase = p.w + e*p.expert_bytes`, `sc = F32(p.scale).v[e]` exactly as `gemm_mmq.comp:403-410`.
- Dispatch **direct** `(x=ceil(M/TM), y=128, z=1)`, `M=t.rows()=2304` → 18×128 = **2,304 WGs** shipped (audit `:74`). Grid depends only on tensor dims, so it is replay-safe; counts are read from `peitem/pecnt` at replay time (no host readback).
- Push = baseline `gemm_moe` push (`engine.rs:2765-2783`, 112 B) + `peitem`/`pecnt` (§1.1) = 128 B; all other fields, including `acc`, are unchanged so the epilogue stays byte-identical.

Entry (WG-uniform for all 256 threads):

```
uint e = gy;
uint ecnt = GU32(p.pecnt).v[e];
if (ecnt == 0u) return;              // M2: no barrier reached; empty expert costs nothing
uint it0  = GU32(p.peitem).v[e];
// selftest/debug only: assert(it0 + ecnt <= GU32(p.items).v[0]);  (m1)
if (m0 >= p.M) return;               // same guard as baseline; may follow the ecnt return
uint64_t wbase = p.w + uint64_t(e) * p.expert_bytes;
float sc = F32(p.scale).v[e];
uint wave_tok0 = subgroupBroadcastFirst(((t & ~63u) / TX) * 4u);  // lane-static
g_wbase = wbase;  g_m0 = m0;  g_t = t;
// WT / SM / FP4_LUT staging: identical to gemm_mmq.comp:434-447 / v5 equivalent
```

There is no cross-WG barrier, so the early return is safe. `wave_tok0` depends only on `t` and may be hoisted; **the guard is recomputed per item against that item's `g_n_tok`** (§1.4, M1).

### 1.3 Arbitrary item counts: dynamic chunk loop, no accumulator overflow (fixes B2, M3, M4)

The old "two passes × two items, overflow dropped" design is **removed**. There is no cap on `ecnt[e]`.

**Chunking.** Compile-time `CH = (RM == 8u) ? 2u : 4u` (RM is a specialization constant: 2 static accumulator slots for shipped gate_up RM8/RN4, 4 for A256 RM4/RN4). The outer chunk loop is dynamic:

```
for (uint base = 0u; base < ecnt; base += CH) {   // base = 0, CH, 2*CH, ... ; arbitrary ecnt
    ... full K loop for this chunk, then its epilogue ...
}
```

A chunk is skipped naturally when `base >= ecnt`; the inner unrolled slot loop guards with `if (i >= ecnt) continue;` (uniform: `base`, `ecnt`, and the literal `slot` are WG-uniform). No 4-item or 6-item assumption, no debug cap assert, no silent truncation (B2). At shipped cap 64, `E[ceil(E[items]/CH)] ≈ 0.52·1 + 0.48·2 ≈ 1.48` weight-decode passes per expert instead of the baseline's `E[items]=2.482` [I]; the rare ≥5-item expert simply runs a third chunk. The 5th/6th/7th items are computed, not dropped.

**Static accumulators only.** Never dynamically index an accumulator: `g_acc0/g_acc1[RM][RN]` (and `g_acc2/g_acc3` for CH=4) are distinct global arrays. One preprocessor body generates one dots function per slot:

```
#define DEFINE_DOTS_ACC(NAME, ACC) \
  void NAME(uint b, uint jg) { ... ACC[i][4u*jg + j] += float(iacc[i][j]) * (ws[i]*xs[j]); ... }
DEFINE_DOTS_ACC(dots_a0, g_acc0)
DEFINE_DOTS_ACC(dots_a1, g_acc1)
```

The unrolled `[[unroll]] for (slot=0; slot<CH; ++slot)` dispatches with literal `slot==0u ? dots_a0 : dots_a1` (and `: dots_a2 / : dots_a3`), so ACO inlines each call and every `g_accN` index resolves to a static VGPR — the same rule that fixed the v3.1 `jg` rollback (`gemm_mmq.comp:386-394`). A live accumulator across the dynamic chunk/K loop is fine; **dynamic indexing is the failure mode**, not loop liveness.

**Register gate + LDS fallback (M4).** Baseline is already 128 VGPR: adding `g_acc1[8][4]` (32 floats) plus live `iacc[8][4]`, `xs/ws`, and (v5) `wc/wn`/`xc/xn` can exceed 128 and spill. `RADV_DEBUG=shaders,shaderstats` is a **hard gate**: 0 spills and ≤128 VGPR. On failure, switch the `ACC` token in the macro to LDS scratch:

```
shared float Acc[CH][RM][RN];   // 256 B at CH=2, 512 B at CH=4
```

with unchanged static slot indices; each thread owns distinct `[i][j]` elements, so no additional barriers are needed (the Xi publish/retire barriers remain). Measured LDS then becomes 29,696+256 = 29,952 B (gate_up) / 20,992+512 = 21,504 B (A256) — both **<32 KiB** and still 2 WG/CU. The audit's 28,672 B is the v4 baseline shaderstats, not a new hard ceiling; the fallback must be re-measured and must not drop occupancy. If spills persist, reject the arm (do not drop CH to 1, which would erase all weight reuse).

### 1.4 Barrier / WAR / RAW rules with split staging (fixes B4, M1, M3)

`stage()` in `gemm_mmq.comp:218-315` decodes W **and** calls `stage_x(k0,b)` at `:314`; reusing it per item would re-decode weights and leave `Wb` unstable. In the persist shader split it into three functions with no barriers inside:

| function | reads | writes |
|---|---|---|
| `stage_w(k0, b)` | `RW`/`RMIS` (RAW=1), `g_wbase`, `WT`/`SM` — body = `gemm_mmq.comp:220-313` minus `:314` | `Wi[b]`, `Ws[b]`, (`Wm[b]` for Q4_K) only |
| `setup_item(i)` | `GU32(p.items).v[5+3i]` → `g_off_i`, `[6+3i]` → `g_n_tok_i`, `GU32(p.list)` for `x_row(tok)`, `p.x`/`p.K` | `g_xa[pass]`, `g_xok[pass]`, `wave_tok0_i`; debug-assert `[4+3i]==e` |
| `stage_x_item(k0, b, i)` | `g_xa`/`g_xok`, `p.x` (xq or f32) | `Xi[b]`, `Xs[b]` (and `Xsum[b]` for Q4_K) only |

`setup_item` is the per-item version of `gemm_mmq.comp:428-433`; `stage_x_item` is `stage_x`/`stage_x_q` (`:167-212`) with its base addresses supplied by `setup_item`. Neither touches W/RW/tables. `stage_w(k0+TK, nb)` runs once per K tile, regardless of item count.

**Per-chunk schedule** (K tiles `k0 = kb; k0 < end; k0 += TK`, `TK=32`, `BUF=2`; v4 RAW=1 variant shown):

```
// per-chunk init (M3): repeated for EVERY chunk, so b always starts at 0
// zero g_acc0/g_acc1 [+ g_acc2/g_acc3] with literal, statically indexed stores
raw_load(kb >> 8u);                 // reload sb0; previous chunk's reads were retired
raw_commit();
barrier();                          // publish WT/SM/LUT/RW/RMIS
stage_w(kb, 0u);
barrier();                          // publish W(kb)

for (uint k0 = kb; k0 < end; k0 += TK) {
    uint b = ((k0 - kb) / TK) & 1u, nb = b ^ 1u;
    if ((k0 & 255u) == 0u && k0 + 256u < end) raw_load((k0 >> 8u) + 1u);  // in flight during dots
    if (k0 + TK < end && (k0 & 255u) != 224u) stage_w(k0 + TK, nb);        // next W, published by first item barrier

    [[unroll]] for (uint slot = 0u; slot < CH; ++slot) {
        uint i = base + slot;
        if (i >= ecnt) continue;                  // WG-uniform, no barrier skipped
        setup_item(i);                             // M1: g_off_i / g_n_tok_i / g_xa / g_xok / wave_tok0_i
        stage_x_item(k0, b, i);                    // X only; W in b stays stable
        barrier();                                 // publish X_i (and Wi[nb])
        if (KO != 2u && (WSKIP == 0u || wave_tok0_i < g_n_tok_i)) dots_a<slot>(b);
        barrier();                                 // retire X_i and Wi[b] before the next item / tile
    }
    if ((k0 & 255u) == 224u && k0 + TK < end) {    // superblock commit
        raw_commit();  barrier();                  // RW now holds sb+1
        stage_w(k0 + TK, nb);  barrier();          // first W tile of sb+1, published
    }
}
// chunk epilogue: same tok/m/ya/sc/p.acc arithmetic as gemm_mmq.comp:501-516,
// using each item's g_off_i / g_n_tok_i and the matching g_accN
```

Race analysis:

- **RAW.** `raw_load(sb+1)` is in flight before the current superblock's dots; `raw_commit()` runs only after all eight `stage_w` calls of the current superblock retired their RW reads (last item's retire barrier). `stage_w` for the first tile of sb+1 is skipped before the commit and re-issued after the `raw_commit` barrier (mirrors `gemm_mmq.comp:476-488`).
- **WAR.** `Wi[b]`/`Xs[b]`/`Xi[b]` are read only inside `dots_a<slot>(b)`; both publish and retire barriers execute per item, and every wave executes them even when WSKIP skips dots. `stage_w(nb)` writes the other buffer, so W and X never race across tiles.
- **W source stability.** All items of a tile read the same `Wi[b]`; `stage_w(k0+TK, nb)` cannot overwrite it. `sc` is per expert and constant across items; `acc` epilogue unchanged.
- **Chunk boundary.** The final tile's retire barrier completes before the next chunk's `raw_load/raw_commit` and `stage_w(kb,0)`; no cross-dispatch barrier is needed.
- **Outputs.** `plist[g_off_i+tok]` rows are disjoint across items of one expert (route emits each pair once), so epilogue writes never collide; KS=1 (`items[3]=1`).

### 1.5 Bit invariance, files, toggles (fixes B1, M5)

- Same `k0` order, same `dotPacked4x8EXT` count (256 dots per 32-K step per thread when no WSKIP), same `iacc`→f32 flush, same `wsc = d*(0.5+float(aux>>28))*0.5`, same `WT`/`SM` arithmetic (`dq.glsl:163-173`), same `sc` and epilogue. Only the source of weight reuse changes; `[I]` bitwise equality, gated as below.
- **Arm bits (B1):** add near `engine.rs:670`:
  ```
  const ARM_MOE_PERSIST: u16 = 1 << 14;   // ROI #15: new route + GEMM pipes/pushes
  const ARM_IQ3_UNPACK: u16 = 1 << 15;   // ROI #16, mutually exclusive, rejected in §2
  ```
  In `arms_for()` (`:5034-5092`), set `a |= ARM_MOE_PERSIST` when `moe_persist_on() && pf_visit(k)` (and `ARM_IQ3_UNPACK` for `iq3_unpack_on() && pf_visit(k)`). Both bits ride the replay key (`:5032-5033`), so a cached CB can never replay under the wrong arm. **`1<<7` stays `ARM_CONV_RUNGRID`** and is never reused.
- **Files:** new `shaders/moe_route_persist.comp` and `shaders/gemm_mmq_v5_persist.comp`; `engine/src/engine.rs:1797-1798` (arrays), `:2685-2702` (route push, new pipe under toggle), `:2707-2787` (persist GEMM push/dispatch), `:4548-4556` (call site gated by `CHERRY_MOE_PERSIST=1`, default OFF), `:670` + `:5034-5092` (arm). Original `moe_route.comp`, `gemm_mmq`, `gemm_mmq_v5`, `mmv/mmv6/mmv7`, `q4_pf` and `Q4_PF_MAX` untouched. `build.rs:10-29` auto-compiles any new `shaders/*.comp`; no build change, but the `pipe()` names must match the file stems. Open a kernel-kb record before implementation (ground rule 0).
- VRAM: +2 KiB, no other new buffer. Expected saving [I]: **gate_up** ≈40 % fewer weight-decode passes (`E[chunks]≈1.48` vs `E[items]=2.482`), ~−40…−60 ms standalone and not additive with a tile arm; **down** is a later, separate specialization (NVFP4 has no IQ3 decode, and RM8/RN4×CH risks VGPR pressure — gate_up selftest first). Only a measured ≥3 % net GEMM-budget win promotes it.

---

## 2. ROI #16 — Per-chunk cooperative IQ3 → signed-i8 staging plane

### 2.1 Correction to the audit: all 128 experts, not 8

The audit's `8 experts/chunk` and `8 × 2304 × 2304 B = 42.5 MB` (`prefill_audit_gemm.md:300-305`) are wrong by 16×. At n=2048 top_k=8 every one of the 128 experts has expected count 128 and P(count=0)≈2.6e-56 (§0). There is no sparsity to exploit.

**Exact VRAM math** (one physical layer's `ffn_gate_up_exps`, rows=2304, K=2304, FN=9, 98 B per 256 weights, 72 scale blocks/row):

| plane | bytes | MiB | MB |
|---|---:|---:|---:|
| IQ3 source (reference) | 128·2304·2304·98/256 = 260,112,384 | 248.1 | 260.1 |
| signed-i8 grid bytes | 128·2304·2304 = **679,477,248** | **648.0** | **679.5** |
| f32 `wsc` per 32 values | 128·2304·72·4 = 84,934,656 | 81.0 | 84.9 |
| **one layer, bytes+scales** | **764,411,904** | **729.0** | **764.4** |
| 64 experts (bytes only / with scales) | 339,738,624 / 382,205,952 | 324.0 / 364.5 | 339.7 / 382.2 |
| 32 experts with scales | 191,102,976 | 182.2 | 191.1 |
| 16 experts with scales | 95,551,488 | 91.1 | 95.6 |

**Verdict [I]:** the full 128-expert plane (648 MiB i8 alone, 729 MiB with f32 scales) **does not fit** the ~539 MiB boot free VRAM (`engine/LOG.md:781`). Dropping per-32 scales does not rescue it (648 MiB > 539 MiB). Storing scales as f16 changes `d*(0.5+float(aux>>28))*0.5` rounding → not bit-exact, reject. Only 13 of 24 gate_up layers are IQ3 (audit `:51`), so ROI #16 cannot touch the full 447 ms anyway.

### 2.2 KV-pool coupling (often missed in VRAM estimates)

`scratch` arena is created at `engine.rs:1628` and `ours` is computed at `:1806,1899` before the KV fit at `:1900-1910`. Adding S bytes of staging **shrinks the VRAM KV pool by `floor(S/page_bytes)` pages** while leaving the 768 MiB reserve intact. A 364.5 MiB 64-expert staging plane therefore breaks the pinned boot invariant of **1088 KV pages** (`LOG.md:781`). Options, in order of preference:

1. **Do not allocate persistent staging in the pinned VRAM-pool config.** Keep `1088` pages and the exact boot VRAM.
2. If evaluated with `--ram-kv` (KV pool in host RAM, `engine.rs:1902-1907`), VRAM headroom is larger and even the full 729 MiB plane may fit — but this is a **different deployment bundle**, not a promotion path for the pinned config; all VRAM numbers must be re-measured at boot before drawing conclusions.
3. Expert-batched staging (32 experts = 182.2 MiB) still removes ~182 MiB from the KV pool; only acceptable as an explicitly gated A/B arm, never as default. It also requires splitting the MoE dispatch into 4 expert-range batches per GEMM (128/32), each with its own filtered item list / shader expert-range offset, doubling-to-quadrupling dispatch count.

### 2.3 Traffic reality check — the audit's 2.0 GB / 4 ms is off by ~21×

Per IQ3 layer per chunk: read 248.1 MiB IQ3 + write 729 MiB staged + read 729 MiB staged = **1.67 GiB**. There are 13 IQ3 physical layers × 2 visits = 26 visits/forward → **43.3 GiB/forward**, ≥**92 ms** at the measured 507 GB/s (`LOG.md:28`), before dispatch overhead and with no overlap (the WAR/RAW barriers serialize unpack before GEMM). The audit's `42.5 MB × 48 = 2.0 GB ~4 ms` (`:309`) used 8 experts and omitted scales and the GEMM read. Net −50…−90 ms `[I]` is therefore **not established**: the traffic floor alone consumes it. Accept ROI #16 only if paired AUX_PROF shows gate_up falling more than staging+unpack cost; otherwise prefer ROI #15 (which needs no staging traffic).

### 2.4 If implemented (gated experiment only; currently rejected)

- New `shaders/iq3_unpack.comp` behind an `UNPACK=1` specialization of `gemm_mmq_v5.comp:279-343`: replace `WT/SM` decode with coalesced i8 loads + f32 scale load; keep `Ws[b][blk32][row]` ordering and the same dot/flush (`gemm_mmq_v5.comp:340-341,469-473`).
- Handle both canonical and SoA source layouts (`gemm_mmq.comp:127-141`, `gemm_mmq_v5.comp:117-131`; `soa_a/soa_c` push at `engine.rs:2650`).
- Byte layout: for each row, 32-K block, 16-value half `hh`, emit the four packed signed bytes produced by `WT[qq&255] / WT[qq>>8]` and `apply_sign_mask4(..., SM[2*si/2*si+1])` (`gemm_mmq_v5.comp:328-337`), and the exact f32 `wsc` from `:327`. Add ~64 B page slack (`deadends.md:2026-11-24`); scratch must be disjoint from `b.xq`, `b.gu`, `gsplit`, and `Q4_PF_MAX` (`engine.rs:4163-4168,1677,1680,2284-2301`).
- Toggle `CHERRY_IQ3_UNPACK=1`, new pipe names, replay bit **`1 << 15` = `ARM_IQ3_UNPACK`** (§1.5), mutually exclusive with ROI #15's `1 << 14` in `arms_for()`. Default OFF. **Never `1<<7`** — that is `ARM_CONV_RUNGRID`.
- The prior `WTf` constant-table attempt produced KL 14.5 / top-1 0.016 (`LOG.md:2071`); a byte oracle is mandatory before any GEMM wiring.

---

## 3. Verification gates (exact)

1. **Static:** `glslc -O --target-env=vulkan1.3 -Ishaders` (`engine/build.rs:10-29`) + `spirv-val` for every specialization; `RADV_DEBUG=shaders,shaderstats`: dot4 count unchanged (256 dots per 32-K step per thread when WSKIP passes), **0 spills, ≤128 VGPR**, LDS ≤29,696 B declared / ≤32 KiB compiled with **2 WG/CU** preserved (v4 gate_up baseline 28,672 B shaderstats; A256 ≤20,992 B); no scalar-FMA fallback. The register gate is mandatory, not advisory: on failure apply the LDS accumulator fallback (§1.3, 256/512 B) and re-measure LDS/occupancy; if still spilling, reject the arm.
2. **Kernel:** add persist cases to `engine/src/selftest.rs:34-250,1319-1321`; run `selftest --device 03:00.0 --filter gemm_mmq` (0 FAIL, 0 nonfinite). Cases: `ecnt ∈ {0,1,2,3,4,5,7}` per expert, empty waves, both lists, canonical and SoA tensors, and bitwise equality vs `gemm2`/`gemm_mmq` on the same bytes. **`ecnt ≥5` must be forced with host-built synthetic `pitems`/`peitem`/`pecnt` buffers in the selftest only** (never by mutating counts in production) so the third/fourth chunk is actually executed; the old probabilistic-tail argument is not a correctness proof. New filter `iq3_unpack`: ≥N random superblocks, staged bytes and f32 scales compared byte-for-byte to the CPU twin of `gemm_mmq_v5.comp:327-341` and `dq.glsl:163-173`; 0 byte diffs.
3. **Model:** forward bit-parity at 181/1024/2048 rows with `--chunk 2048` (method in `kernel-kb/records/2026-11-30_mmq-v5-moe-tn128_attempt01.md`); short KL vs `ref/short.ref.f32` ΔKL≤5e-4, top1≥0.985; deep 32k paired dumps 0 nonfinite; `spec-check --widths 0,1,3,7` 0 mismatches. `AUX_NO_REPLAY=1` on **every** arm sweep. Also flip each replay bit (14 for #15, 15 for #16) independently and confirm the cached CB is invalidated, not replayed under the other arm (B1 regression test).
4. **Timing (quiet card, no co-resident benchmarks):** `AUX_PROF=1`, interleave ≥3 runs per arm at chunk 512/1024/2048, same binary; compare `gemm_gate_up` / `gemm_down` GPU ns and end-to-end wall; 16k prefill and boot invariants (1088 KV pages, 768 MiB reserve, 0 GPUVM faults) must not regress.
5. **Acceptance:** ROI #15 gate_up ≤380 ms standalone or ≥40 ms incremental after an adopted tile arm; ROI #16 gate_up saving must exceed unpack+extra-DRAM cost measured in the same run (traffic floor ≥92 ms/forward [I] — likely reject). Non-additive: A/B arms = baseline, #15, #16, #15+#16. Reject anything below a 3 % net GEMM-budget win regardless of instruction-count projections.

---

## 4. Do-not-retry / boundaries

- No change to `gemm_mmq` v4/v5 numerics, `moe_route`'s existing items/plist, or decode kernels; all work is prefill-only and opt-in behind its own arm bit (14 / 15).
- No full-model i8 expansion (+8–10 GiB) and no persistent VRAM staging plane in the pinned VRAM-pool config (§2.2).
- No `WTf`-style constant-table shortcut, no f16 scales, no requantization (KL 14.5 dead end).
- No chunk 4096 / 2.5M-row prefill; no split-K (inert, `engine.rs:2419-2489`; audit `:180-187`).
- **No silently skipped experts:** `ecnt[e]` is arbitrary and the dynamic chunk loop (§1.3) computes every item; no host readback of counts, no debug cap assert used as a correctness argument.
- No reuse of replay bits 0–13; no in-place mutation of `moe_route.comp`'s push layout; no `1<<7` for either ROI.

---

## Appendix — blocker / major finding closure map

| id | finding | resolution |
|---|---|---|
| B1 | `1<<7` collision (`ARM_CONV_RUNGRID`) | §0 bit map; §1.5 `ARM_MOE_PERSIST=1<<14`, §2.4 `ARM_IQ3_UNPACK=1<<15`, both threaded through `arms_for()`/replay key; §3 item 3 bit-flip regression |
| B2 | >4-item overflow / truncation | §1.3 dynamic `for (base=0; base<ecnt; base+=CH)` with per-slot `if (i>=ecnt) continue;` — arbitrary `ecnt`, no cap |
| B3 | no `eitem`/`ecnt` slice selection | §1.1 `peitem/pecnt` buffers sliced per list (`+t*512` host side), §1.2 push carries the offset pointers; no `list_id` needed |
| B4 | monolithic `stage()` | §1.4 `stage_w` / `setup_item` / `stage_x_item` split with explicit publish/retire barriers and full per-chunk schedule |
| M1 | per-item WSKIP guard | §1.2 `wave_tok0` recomputed in `setup_item`; §1.4 guard uses per-item `g_n_tok_i` |
| M2 | empty experts run full K loop | §1.2 `if (ecnt==0u) return;` before any barrier |
| M3 | pass skip / buffer-index reset | §1.3 chunk guard + §1.4 per-chunk init (`raw_load`/`raw_commit`/`barrier`/`stage_w(kb,0)`/`barrier`) so `b` always starts at 0 |
| M4 | optimistic VGPR estimate | §1.3 mandatory shaderstats gate + LDS accumulator fallback (256/512 B, static slot indices), §3.1 |
| M5 | decode path must stay byte-identical | §1.1/§1.5 new shader files and pipe names, original `moe_route.comp` untouched, call site gated behind `CHERRY_MOE_PERSIST=1` |
| m1 | empty `eitem` past end | §1.1/§1.2 `ecnt==0` early return, selftest `it0+ecnt<=items[0]` |
| m2 | `ceil(c/cap)` form | §1.1 `(c+cap-1u)/cap`, host assert cap≥32 |
| m3 | build system | §1.5 `build.rs` auto-compiles new `shaders/*.comp`; pipe names = file stems |
| m4 | ROI #16 math | §2.1–2.3 unchanged; §2.4 arm bit fixed to `1<<15`; caveat on 13-of-24 count noted, rejection stands |
