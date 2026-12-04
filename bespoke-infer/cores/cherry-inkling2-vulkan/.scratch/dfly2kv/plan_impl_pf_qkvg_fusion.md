# PLAN — Wave C: dense prefill Q+K+V+gate horizontal fusion (`CHERRY_PF_QKVG_FUSE`, replay bit 22)

Target core: `bespoke-infer/cores/cherry-inkling2-vulkan` (gfx1030 / RX 6900 XT, RADV wave32).
Status: implementation-ready execution plan. Default toggle **0** until GPU-gated (§Promotion).

Merges `spec_pf_qkvg_fusion.md` with all BLOCKER/MAJOR fixes from `rt1` and `rt2`.
Read-only repo: edits land in the core tree; this document is the only scratch artifact.

## 0. Resolved conflicts and decisions

1. **Replay bit 22 collision.** `ARM_PF_CONV_FUSED` already occupies bit 22 (`engine.rs:853,5578`). The spec's "bit 22 free" claim is wrong. Resolution: define `ARM_PF_QKVG_FUSE = 1 << 22` and **relocate `ARM_PF_CONV_FUSED` to `1 << 23`** (free) in the same commit, updating `arms_for` line 5578 and the conv CB key. Existing conv CBs invalidate (bundle regeneration, acceptable). Alternative if owner rejects relocation: allocate qkvg to bit 23 and document; never share a bit.
2. **Arm predicate.** `pf_qkvg_arm(k)` is an engine method (not K-only) so it can scan `self.card.w.layers` for fmt/SoA/Q5K support and full-visit `xidx` pointers. Signature: `fn pf_qkvg_arm(&self, k: &K) -> bool`. Shared by `arms_for` and the dispatch gate (one helper → no predicate drift).
3. **Profiling decision.** Arm stays **on** in prof (matches other prefill bits; `AUX_PROF=1` bypasses replay and is the A/B path). Drop "arm off in prof" from §7. A/B uses `AUX_PROF=1` or `AUX_NO_REPLAY=1`; never in-process without one of them.
4. **Spec=1 / multi-row decode.** Exclude from arm: require `k.spec == 0` (plain prefill) OR add spec=1 draft + multi-row small-batch bitwise gates. Default decision: `k.spec == 0` only for first landing; document.
5. **Split-K partials.** Per-role `poff` in band decode; `gsplit` sized to sum over split roles (32 MiB default k+v); per-role ksum bases. Drops "no new scratch/VRAM" claim.
6. **Format selector.** `p.fmt[4]` renamed `p.active[4]` (1/0). Compile-time `FMT` spec constant is the only format selector (dead-end 2026-11-30 compliance). Class key = `(FMT, TK)`.
7. **Occupancy.** Measure dense v5 + fused shaderstats before any saving claim; if fused class >128 VGPR → drop arm for that class/visit (fall back to unfused), not "split the class". No LDS fallback (margin ~1 KiB at 256-B granule).
8. **Selftest.** Production grouping + production gsplit layout + buffer reuse; real CPU Q8_1 dequant oracle; k/v partial-alias negative control; dispatch-count assertion.

## 1. Files to touch

- `engine/shaders/gemm_mmq_qkvg.comp` (new)
- `engine/src/engine.rs` (toggle, const, predicate, `gemm_qkvg`, visit integration)
- `engine/src/selftest.rs` (`gemm_qkvg_check`, filter `qkvg`)
- `kernel-kb/records/2026-12-01_pf-qkvg-fusion_attempt01.md` + `index.md` (+ `manifest.md`) after gate

## 2. Toggle and replay identity (engine.rs)

Next to `dense_rn4()` (~line 687):

```rust
fn pf_qkvg_fuse() -> bool { cfg01("CHERRY_PF_QKVG_FUSE") }   // default 0
```

Next to `ARM_PF_ROUTER_MROW` (~line 842), relocate conv then add:

```rust
const ARM_PF_CONV_FUSED: u32 = 1 << 23;   // moved from 22
const ARM_PF_QKVG_FUSE: u32 = 1 << 22;
```

`arms_for` (~line 5566): `let pf_arm = k.pf() && k.spec == 0;` then

```rust
if pf_arm && pf_qkvg_fuse() && mmq_active() && mmq_v5() && mmq_xq() && !k.emu
   && !skip("proj") && (mmq_q5k() || no_fmt4_in_any_layer())
{ a |= ARM_PF_QKVG_FUSE; }
```

`arms` is field 5 of replay key (`engine.rs:5505-5507`); bit 22 needs no other key change. `spec` already in key → spec=2 CB never reuses fused CB. Verify with `CHERRY_CB_TRACE` that toggling changes the key.

## 3. Shader `engine/shaders/gemm_mmq_qkvg.comp`

Copy `gemm_mmq_v5.comp` staging/dot/epilogue verbatim. Spec constants ids 0–10 (11 values), same positions as v5 except no SOA (id 11 absent):

```
id0 FMT (compile-time format selector; used by stage32/dots/HALF_SCALE/MIN_TERM)
id1 MOE=0  id2 TX=16  id3 RN=8(or4)  id4 TK=64(or32)
id5 KS=1 (dead; per-role ks from push — do not read in body)
id6 WSKIP=wskip()  id7 RAW=0  id8 KO=ko  id9 XQ=1  id10 RM=4
```

Push struct (236 B, `layout(push_constant, scalar)`, requires `scalar_block_layout`):

| off | field |
|---:|---|
| 0 | `uint64_t w[4]` (Q,K,V,gate) |
| 32 | `uint64_t y[4]` (b.q, b.kpre, b.vpre, b.gte) |
| 64 | `uint64_t x[3]` (nrm[0..2]) |
| 88 | `uint64_t tick` |
| 96 | `uint64_t part` (gsplit base) |
| 104 | `uint64_t tabs` (ABI parity; unused by fmt 2/3/4/5) |
| 112 | `uint mtiles[4]` |
| 128 | `uint M[4]` |
| 144 | `uint row_bytes[4]` |
| 160 | `uint xidx[4]` ({0,1,2,0} full; {0,0,0,0} SWA) |
| 176 | `uint active[4]` (1=active, 0=inactive; NOT a format) |
| 192 | `uint ks[4]` |
| 208 | `uint K` (host-derived t.k()) |
| 212 | `uint n_rec` (raw self.n) |
| 216 | `uint n_roles` (=4 always) |
| 220 | `uint n_groups` (=1 primary) |
| 224 | `uint wskip` |
| 228 | `uint ko` |
| 232 | `uint acc` (=0) |

LDS: fixed worst-case arrays, no v5's 1-element IQ tables beyond what v5 itself declares (keep WT/SM/FP4_LO/FP4_HI/IQ4NL/RW/RMIS as in v5 to stay bit-identical in staging). Measured allocated LDS gate = 2 WG/CU (§Verify). RN=4/TN=64 variant ~21,532 B is the fallback if arrays grow.

Band decode (uniform, per-WG) — advance `base` unconditionally, zero-span for inactive roles:

```glsl
uint base = 0u, poff = 0u, rid = 0u, tile = 0u, slice = 0u;
for (uint r = 0u; r < 4u; ++r) {
    uint span = (active[r] != 0u) ? mtiles[r] * ks[r] : 0u;
    if (span != 0u && bid < base + span) { rid = r; tile = (bid-base)/ks[r]; slice = (bid-base)%ks[r]; break; }
    base += span;
    poff += (active[r] != 0u && ks[r] > 1u) ? ks[r] * n_rec * M[r] * 4u : 0u;
}
if (rid >= n_roles || active[rid] == 0u) return;
uint64_t part_r = part + uint64_t(poff);
```

Grid: `grid.x = sum active spans` (160 for 4-role class), `grid.y = ceil(n_rec / TN)`, `grid.z = 1`. No padded common M; `m0 = tile*TM`, `g_off = gl_WorkGroupID.y * TN`, `n_actual = tick_n(tick)`.

Per-role K loop:

```
Kspan = K / ks[rid];  kb = slice*Kspan;  end = kb + Kspan;
wbase = w[rid];  row_bytes = row_bytes[rid];  M = M[rid];
xbase = x[xidx[rid]];
ybase = (ks[rid] > 1) ? part_r : y[rid];
```

Body = v5 lines 549–639 verbatim with `fmt = FMT` (compile-time). Epilogue (P1-B1 fix): `yr = g_off + tok`; write `ybase + (yr*M + m)*4`; skip `tok >= g_n_tok`, `m >= M`; `if (acc != 0) v += F32(ya).v[0]`. Barriers identical to v5. Split roles: one `rec.barrier` before ksum (host side, inside the single group).

Early-return guard (P1 m1): `if (m0 >= M[rid]) return;` (uniform, rid uniform).

## 4. Host integration (engine.rs)

Add method on `K`:

```rust
pub fn gemm_qkvg(&self, rec: &mut Rec, spec: &[u32], roles_active: [bool;4],
                 w: [u64;4], y: [u64;4], x: [u64;3], xidx: [u32;4],
                 mtiles: [u32;4], M: [u32;4], row_bytes: [u32;4],
                 ks: [u32;4], K: u32, n_rec: u32, ko: u32) -> Result<()>
```

Builds push in field order; computes `band`/`grid.x` from `mtiles`/`ks`/`active`; asserts:
- `ks[r] >= 1`, `K % ks[r] == 0`, `K/ks[r] >= 128`, `ks[r] <= 8`
- `mtiles[r]*ks[r]` fits u32; `sum spans` fits u32
- `sum over split roles ks[r]*n_rec*M[r]*4 <= gsplit.bytes` (ensure)
- if `!full`: `x[0]==x[1] && x[0]==x[2]`
- if `full`: `x[1] != x[0] && x[2] != x[0]`

Records `rec.tag = Some("qkvg")`, dispatches via `self.mmq_pipe("gemm_mmq_qkvg", spec)`. If any role ks>1: one `rec.barrier(self.g())` before returning; ksums recorded by caller.

Visit integration (engine.rs ~4035, replace q/gate/k/v proj lines; keep rel/sink/kdyn/vdyn as separate proj):

```rust
if pf_qkvg_arm(k) && xqr != [0;3] && full_x_guard_ok && supported_fmts {
    // group roles by (fmt, TK); one gemm_qkvg dispatch per class
    // active[r] = fmt[r] == class_fmt && tk[r] == class_tk
    // NO nested group_begin_t: reuse the existing single L1071 group
    ... gemm_qkvg(...) per class ...
    // ksum for k and v (inside group, existing barrier pattern)
} else {
    // existing four proj calls, unchanged
}
```

`rel` and `sink` stay separate projections; `attn_k_conv_proj`/`attn_v_conv_proj` on full visits stay separate. `n_rec = self.n` (raw, not padded nb).

## 5. Selftest `engine/src/selftest.rs` (filter `qkvg`)

Non-vacuous requirements (P2-B3):

1. **Production grouping.** Call the same host builder (`gemm_qkvg` push + grid) as production; all active roles of a class in one dispatch. Assert dispatch count: layer 3 (all Q8_0) → exactly 1 GEMM dispatch (not four); if four, the test is exercising fallback → FAIL.
2. **Production gsplit layout.** Allocate gsplit = 32 MiB (2 × 16 MiB for k+v), with 4 KiB guard bands at the end of each role's 16 MiB window. Single 16 MiB buffer with aliasing must make the test FAIL.
3. **Buffer reuse.** Allocate max shapes once and reuse across the 10 layers (avoid VRAM OOM; ~2.6 GB otherwise).
4. **Real weights.** Layers `L ∈ {0,3,5,11,15,17,18,19,20,21,23}` (added 11 per m4). Refuse loudly if model lacks any format.
5. **Distinct inputs.** Seed LCG separately per norm region x0/x1/x2; full layers xidx={0,1,2,0}, SWA {0,0,0,0} with one X. Run x_quant into three disjoint xq regions.
6. **Reference = shipped path.** In one recorded Rec, four `gemm_mmq_v5` (spec `[fmt,0,16,rn,tk,ks,1,0,ko,1,4]` with `wskip()`) into y_ref, plus two original ksum. Use `pipe_w32`/`pipe` twins.
7. **Fused path.** `gemm_mmq_qkvg` per format class into disjoint y_got, same ksum handling, identical tile/TK/RN/WSKIP/KO.
8. **Assertions:**
   - `f32::to_bits` bitwise equality all four roles incl. k/v after ksum (0 diffs).
   - 0 non-finite; guard bands (4 KiB before/after every output and gsplit slice, prefilled 0xdeadbeef) unchanged.
   - CPU oracle: real CPU spot check — `gguf_dequant::dequant` each weight row, dequantize Q8_1 x bytes (`d*q` per 32-block from x_quant's 40 B layout), f64 dot, `maxrel < 1e-5` on a row subset. (Not gemm2 GPU-vs-GPU.)
   - wave32 vs wave64 fused bitwise equal (when `supports_w32()`).
   - Cases: `n ∈ {16,128,129,2048}`, `(TK,RN) ∈ {(64,8),(32,4)}`, both ks states (split_k(1024,2304)=2 and `AUX_NO_SPLITK=1` ks=1). Print fmt/layer/n/tile/diff count.
9. **Negative controls (same binary):**
   - (a) permute xidx[1]↔xidx[2] → FAIL >0 diffs, guards intact.
   - (b) swap w[0]↔w[3] → FAIL.
   - (c) swap y[0]↔y[3] → FAIL.
   - (d) set ks[1]=1 (k without split) → FAIL.
   - (e) k/v partial-alias: deliberately alias part_k==part_v → FAIL >0 diffs (P2-B3).
   - (f) force a role whose tensor fmt differs from pipeline FMT into the class → host refuses to form the class (P2-B2).
   If any negative control passes, harness is vacuous → gate invalid.
10. **Engine-level gates:** `CHERRY_PF_QKVG_FUSE=1` vs `0`: forward 4096 bitwise identical (spec!=2); `spec-check --widths 0,1,3,7` 0 mismatches (spec=2 untouched); selftest 0 FAIL; shaderstats ≤128 VGPR/0 spills/measured LDS 2 WG/CU; `CHERRY_CB_TRACE` shows bit 22 changes key when toggled.

## 6. Verification commands (exact)

Build shader (manual, before cargo):

```bash
cd bespoke-infer/cores/cherry-inkling2-vulkan
GLSLC=glslc glslc -O --target-env=vulkan1.3 -Iengine/shaders -o /tmp/qkvg.spv engine/shaders/gemm_mmq_qkvg.comp
spirv-val --scalar-block-layout /tmp/qkvg.spv
```

Cargo:

```bash
cd bespoke-infer/cores/cherry-inkling2-vulkan
cargo build --release
```

Occupancy (all four format classes, both tile sets):

```bash
RADV_DEBUG=shaderstats CHERRY_PF_QKVG_FUSE=1 ./target/release/bespoke-cherry-inkling2-vulkan selftest --device 0 --filter qkvg
```

Selftest:

```bash
CHERRY_PF_QKVG_FUSE=1 ./target/release/bespoke-cherry-inkling2-vulkan selftest --device 0 --filter qkvg
```

Parity (spec!=2):

```bash
CHERRY_PF_QKVG_FUSE=1 ./target/release/bespoke-cherry-inkling2-vulkan forward --tokens ...  # 4096 tok, bitwise vs FUSE=0
CHERRY_PF_QKVG_FUSE=0 ./target/release/bespoke-cherry-inkling2-vulkan spec-check --tokens ... --widths 0,1,3,7
```

CB trace:

```bash
CHERRY_CB_TRACE=1 CHERRY_PF_QKVG_FUSE=1 ./target/release/bespoke-cherry-inkling2-vulkan ...  # bit 22 present
CHERRY_CB_TRACE=1 CHERRY_PF_QKVG_FUSE=0 ./target/release/bespoke-cherry-inkling2-vulkan ...  # bit 22 absent
```

A/B (two processes, never in-process without AUX):

```bash
AUX_PROF=1 CHERRY_PF_QKVG_FUSE=1 ./target/release/...   # fused
AUX_PROF=1 CHERRY_PF_QKVG_FUSE=0 ./target/release/...   # baseline
```

## 7. Promotion (default stays 0 until)

- Paired ABBA, ≥2 runs, ≤2 ms spread, median saving ≥15 ms over 4096 tok/chunk-2048.
- 0 output bit-diffs, 0 spills, no TDR, ≤128 VGPR, 2 WG/CU.
- Honest projection: ~16–22 ms (6–9%), not the spec's 28.5 ms (equal-work fallacy; k/v are half-K). Do not claim 28.5 ms as perfect-packing limit.
- If below 15 ms: keep default 0, record negative in `kernel-kb/deadends.md`.

## 8. Kernel-kb obligations (after gate)

- `kernel-kb/records/2026-12-01_pf-qkvg-fusion_attempt01.md` (full schema: task/platform/stage/state/action/compiled/correct/tolerance/latency_ms/speedup_vs_baseline/verifier/verdict) + per-layer format table.
- One `index.md` line; if rejected, one `deadends.md` line.
- Update `manifest.md` (README requires it at end of expedition).
- Add measured vulkaninfo/shaderstats facts to `kernel-kb/hardware/gfx1030/` (currently no file states 64 KiB LDS / 65,536 VGPR; `engine.rs:750-752` is the v6 comment, not v5).
- Do not record a speedup without paired baseline + exact command; do not promote default from 0 on a single run.

## 9. Minor fixes to fold in

- K host-derived (`t.k()`), assert all four roles agree; do not hardcode 2304.
- `n_rec` raw `self.n` (not padded `nb`); document bucket contract.
- `wskip()` not literal 1; `KO` same env as reference; `XQ=1`.
- No nested `group_begin_t`; reuse single L1071 group; remove "ksums outside L1071" claim (they're inside).
- SWA x pointer equality guard (full: distinct; SWA: equal).
- LDS numbers: 31,772 B fixed (with v5 1-element tables) and 21,532 B for RN=4/TN=64; gate on measured allocation, not 31,744 literal.
- Layer set includes 11; test host fallback (unsupported fmt/SoA) asserts four unfused dispatches; assert bit 22 clear in spec=2 CB.
- KO=0 and WSKIP from `wskip()` in selftest; don't assert on KO=1 garbage.
- `Gpu::open` add `ensure!(max_push_constants >= 256)`.
- `spirv-val --scalar-block-layout` build gate for new shader.