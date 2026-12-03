# Wave D execution plan — dense Q8_0 prefill GEMM, register-resident X via XQ2 (`REGX` only)

**Owner scope:** cherry engine `bespoke-infer/cores/cherry-inkling2-vulkan`. Single replay bit 24 (`ARM_DENSE_Q8_REGX`). `DUAL` is **out of scope** (deferred; ROI #15 prior says 240–248 VGPR → 1 WG/CU). Default `CHERRY_DENSE_Q8_REGX=0` until a GPU-gated win.

**Condition:** Pass 2 CONDITIONAL-GO. All blocker/major fixes from rt1 (B1–B6, M1–M6) and rt2 (B1–B8, M1–M7) are folded in; the red-team findings that survive are listed verbatim in §9.

---

## 0. Decisions (frozen)

1. **One replay bit:** `ARM_DENSE_Q8_REGX = 1 << 24`. Bit 25 (DUAL) is **not** allocated in this change. Highest used bit is 22 (`ARM_PF_CONV_FUSED`); update the "bits 19–23 free" comment accordingly.
2. **Producer:** dedicated coalesced `xq2_transpose.comp` (reads canonical `xq`, writes XQ2). No gated `x_quant` variant → kills rt1 B5/B6 and the x_quant spec/push/duplicate blockers.
3. **Coverage:** Q/K/V/gate **and** `o` (K=3072). `o` gets a 4th plane and in-group plumbing; the merge-emitted `xq_o` is decode-only.
4. **Occupancy target = 3 WGs/CU** (144 VGPR), not 4. REGX adds ~+9…+13 VGPR on top of the 128-VGPR control; `align16` → 144. 4 WGs/CU is a bonus requiring the explicit VGPR reductions in §3.4.
5. **`ks >= 1`** (not `ks == 1`): k/v split-K (ks=2) covered; global `kb = (k0>>5)+q` already handles it.
6. **Consumer and producer keyed on `K.arms & ARM_DENSE_Q8_REGX`**, never on `dense_q8_regx()` alone → spec==2 / decode CBs unchanged by construction.
7. **LDS drop is forced structurally** (array sizes gated on `REGX_ON`), not assumed from dead code.
8. **Wave32 only:** REGX static gate requires the wave32 pipeline (`mmq_w32()`). Wave64 is outside the occupancy table.

---

## 1. Pre-conditions (do before coding)

1. Settle 64 KiB/CU LDS: run `llvm-calc-occupancy -mcpu=gfx1030` on the dumped control kernel. If 128 KiB/CU were true, REGX buys zero occupancy → stop. (rt2 §1.1)
2. Occupancy probe (throwaway): size `Xi/Xs` to 1 element, compile, record `shaderstats` + wall on the 2048-row fixture. If 3–4 WGs/CU does not move the wall ≥5 %, stop. (rt2 §9.2)
3. Verify dot count on the REGX=1 dump: expect **2,304 `OpSDot`** unchanged. If it changes, stop. (rt2 §9.2)

---

## 2. Files to change (cherry engine only)

| file | change |
|---|---|
| `engine/shaders/gemm_mmq_v5.comp` | `REGX` spec const at **12** (SOA stays 11); `REGX_ON` gate; `Xi/Xs` sized with `REGX_ON`; register X load path; remove `g_xa`/`g_xok` under `REGX_ON`; push field `xq2` after `soa_c`; prefetch depth |
| `engine/shaders/xq2_transpose.comp` | **NEW** producer (coalesced 16-B quads) |
| `engine/shaders/common.glsl` | `UV4` 16-B-aligned `uvec4` view (already exists at line 17; reuse) |
| `engine/src/engine.rs` | toggle, arm const, `arms_for`, `xq2` arena in `Bufs`, `x_quant_pf` transpose dispatch, `gemm_inner` regx predicate + spec/push, `ensure!(xq2 != 0)` |
| `engine/src/selftest.rs` | REGX twin + poison + layout oracle + tail buckets (§7) |
| `engine/LOG.md`, `kernel-kb/records/2026-12-0X_dense-q8-regx_attempt01.md`, `index.md` | mandatory (ground rule 0) |

---

## 3. Constants, spec word, push ABI

### 3.1 Spec constant
In `gemm_mmq_v5.comp`:
```glsl
layout(constant_id = 11) const uint SOA  = 0u;   // unchanged
layout(constant_id = 12) const uint REGX = 0u;   // NEW (was: collision with SOA)
```
Dense v5 spec slice = **13 words**: `[fmt, 0, 16, rn, tk, ks, wskip, 0, ko, xq, 4, 0 (SOA), regx]`.

### 3.2 Static gate
```glsl
const bool REGX_ON = (REGX == 1u) && (FMT == FMT_Q8_0) && (MOE == 0u)
                     && (XQ == 1u) && (RN == 8u) && (RM == 4u)
                     && (TK == 64u) && (KS >= 1u) && (RAW == 0u)
                     && mmq_w32();   // wave64 out of scope (rt2 M2)
```
Note: `KS == 1u` → `KS >= 1u` so k/v split-K (ks=2) qualify (rt2 §4).

### 3.3 Force LDS elimination (rt2 M1)
```glsl
const uint XB = REGX_ON ? 1u : BUF;
shared int   Xi[XB][REGX_ON ? 1u : K4][REGX_ON ? 1u : TN];
shared float Xs[XB][REGX_ON ? 1u : NK * TN];
```
Specialization constants are constant expressions → legal. LDS assertion becomes a static SPIR-V `Workgroup` `OpVariable` array-size check (rt1 N3; host cannot query LDS).

### 3.4 VGPR reductions
Under `REGX_ON`, delete the per-pass `g_xa[TN/64]` address prefetch and `g_xok` masking (5 regs recovered). Use 32-bit record offsets relative to a per-`jg` base to push toward 4 WGs/CU.

### 3.5 Push ABI (rt1 B3)
`P` gains `uint64_t xq2;` **after** `soa_c`:
```glsl
uint64_t acc; ...; uint64_t soa_a, soa_b, soa_c; uint64_t xq2;
```
Host suffix: `.soa(t.soa).p(xq2)` → **120 B** (was 100 B assert). Update assert `100 → 120`. `push_bytes` is 256 unconditionally (gpu.rs:433/475), driver zero-pads → one push path for all pipes.
`ensure!(xq2 != 0)` whenever the REGX spec word is 1 (rt2 B6) — a zero field under REGX=1 is a GPUVM fault, not a wrong answer.

### 3.6 Prefetch depth (rt2 M3)
Replace the 1-deep `xc4/xn4` rotation with **whole-record preload** (32 regs: all 8 `uvec4` of the 128-B `XD` block) at the top of each `(jg, q)`, keeping the 1-deep variant as an A/B arm only. Hard ceiling 160 VGPR.

---

## 4. XQ2 layout & arena (rt2 §2)

Record = 144 B per (4-token group, 32-K block): `XD[8][4]` (128 B) + `DX[4]` (16 B). For a fixed `kk`, the 4 tokens' packed q occupy 4 contiguous u32 at byte offset `16*kk` (16 B). `dx` for the 4 tokens sits at byte offset 128 (4 f32).

Address: `xr2 = p.xq2 + (tg*(K/32) + kb)*144`, `kb = (k0>>5)+q` (global, NOT `blk32`).

Consumer load:
```glsl
uvec4 xc4 = UV4(xr2 + 16u * kk).v[0];   // 4 tokens' q for this kk
vec4  xsc = V4(xr2 + 128ul).v[0];       // 4 dx
```

Producer (`xq2_transpose.comp`): one thread per `(tg, kb, kk)` writes one 16-B `uvec4`:
```glsl
// rec = p.xq2 + (tg*(K/32) + kb)*144
uvec4 q4 = uvec4(
    U32(p.xq + (uint64_t(4u*tg+0u)*p.blocks + kb)*40ul + 4ul*kk).v[0],
    U32(p.xq + (uint64_t(4u*tg+1u)*p.blocks + kb)*40ul + 4ul*kk).v[0],
    U32(p.xq + (uint64_t(4u*tg+2u)*p.blocks + kb)*40ul + 4ul*kk).v[0],
    U32(p.xq + (uint64_t(4u*tg+3u)*p.blocks + kb)*40ul + 4ul*kk).v[0]);
UV4(rec + 16ul*kk).v[0] = q4;          // 4 tokens' q at position kk
if (kk == 0u) V4(rec + 128ul).v[0] = vec4(dx0, dx1, dx2, dx3);  // kk==0 thread writes dx
```
`xc4.x/.y/.z/.w` then feed the 4 rows directly (consumer `int(xc4.x)` etc.). Coalesced 16-B stores; 2 threads fill a 32-B sector. ~0.1–0.3 ms per 2048-token pass. Grid: `(ceil(n/4), K/32, 8)`.

### 4.1 Arena (rt2 B3/B4/B5)
Add `xq2: Slice` to `Bufs`. Allocate **inside `Bufs` construction, before `ours0`** (rt2 §2.2), zero-filled (M1/M5 tail safety):
```rust
xq2: s.alloc(&g, XQ2_BYTES)?,   // 23,003,136 + 64 slack
```
where
```rust
const XQ2_BYTES: usize = 3 * (NMAX * (D / 32)) * 144   // 3 D-wide planes (q/gate/k/v share D=2304)
                       + (NMAX * 3072 / 32) * 144        // o plane (K=3072)
                       + 64;                              // tail slack (rt2 B5 / deadends 2026-11-24)
// = 3*5,308,416 + 7,077,888 + 64 = 23,003,136 + 64 = 23,003,200 B (21.94 MiB + 64 B)
```
Size by **NMAX**, not by live `n`, so every bucket (incl. nb=32/80) lands inside the plane (rt2 B5). Zero-fill at allocation (verify `alloc` zeroes; if not, write zeros).

- **Layout proof (selftest §7.5):** independent CPU oracle (NOT a transcription of the producer formula). Canonical q for token row `r = 4*tg+j`, block `kb` lives at byte `r*(K/32)*40 + kb*40 + 4*kk` (u32 index `kk` within the 40-B row; dx at +32, sum at +36). Oracle XQ2 record: `XD[kk][j] = canonical_u32(r, kb, kk)`, `DX[j] = dx(r, kb)`, `addr = (tg*(K/32) + kb)*144`. Assert byte-for-byte `memcmp` over `kk=0..7, j=0..3`, all blocks (96 for K=3072), `tg = 0..nb/4-1`, both `nb ∈ {80, 128}` and `nb = 32` (tail bucket).

Region bases (boot-fixed, never resized — rt2 M7):
- `base0 = bufs.xq2.addr` (D-wide, shared q/gate/rel/sink)
- Region stride (D-wide) = `NMAX * (D/32) * 144` = 5,308,416. Regions:
  - region[0] = base0
  - region[1] = base0 + 5,308,416
  - region[2] = base0 + 2*5,308,416
  - o region = base0 + 3*5,308,416 = base0 + 15,925,248 (6.75 MiB, 96 blocks)

Producer dispatches one transpose per distinct norm, writing into the matching region. Consumer's `xq2` is the matching region (parallel to `xaddr` in `gemm_inner`).

---

## 5. Host wiring (engine.rs)

### 5.1 Toggle & arm
```rust
fn dense_q8_regx() -> bool { cfg01("CHERRY_DENSE_Q8_REGX") }  // default 0
const ARM_DENSE_Q8_REGX: u32 = 1 << 24;
```
In `arms_for`:
```rust
let pf_arm = k.pf() && k.spec != 2;
if pf_arm && dense_q8_regx() { a |= ARM_DENSE_Q8_REGX; }
```
No `dense_q8_dualacc` (dropped).

### 5.2 Regx predicate in `gemm_inner`
```rust
let regx = t.fmt == 2 && !MOE && mmq && v5 && xq && dense_q8_regx()
          && (K.arms & ARM_DENSE_Q8_REGX != 0)   // rt2 B7
          && ks >= 1 && t.k() % 64 == 0;
```
Remove `!xq_fuse_on()` from the o path (rt2 B4): keep `!xq_fuse_on()` only for the rmsnorm-fused hoist region.

### 5.3 xq2 region selection (parallel to `xaddr`)
```rust
let xq2 = if !regx { 0 }
          else if let Some(a) = xq_pre { <matching xq2 region for that hoisted input> }
          else { /* in-group: run canonical x_quant into bufs.xq, then transpose into the region */ };
```
For the in-group prefill path (`gemm` with `xq_pre == None`, incl. `o`), produce canonical xq as today, then dispatch `xq2_transpose` for that region before the GEMM. `ensure!(xq2 != 0)`.

### 5.4 spec slice & push
```rust
self.mmq_pipe("gemm_mmq_v5", &[t.fmt, 0, 16, rn, tk, ks as u32, wskip(), 0, ko, xq as u32, 4, 0, regx as u32])?
```
Push:
```rust
Push::new()...u(0)   // acc
    .soa(t.soa)
    .p(xq2)           // NEW, after soa_c
```
Assert `push.0.len() == 120` for the mmq path.

### 5.5 `x_quant_pf` transpose emission
When `dense_q8_regx()` and the arm bit is set, after each canonical `x_quant` dispatch (or the fused region), emit `xq2_transpose` into the matching region. Cover all 3 D-wide regions plus the o region (K=3072). Gate producer on `K.arms & ARM_DENSE_Q8_REGX` (rt2 B7). When the arm bit is 0, emit only canonical (unchanged).

---

## 6. `xq2_transpose.comp` (new producer)

```glsl
#version 460
#include "common.glsl"
layout(local_size_x = 256) in;
layout(push_constant, scalar) uniform P {
    uint64_t xq, xq2;   // canonical xq in, XQ2 out
    uint K, n, blocks;   // blocks = K/32
} p;
void main() {
    uint t = gl_LocalInvocationID.x;
    uint tg = gl_WorkGroupID.x;          // 4-token group
    uint kb = gl_WorkGroupID.y;          // 32-K block
    uint kk = gl_WorkGroupID.z;          // 0..7
    if (tg*4 >= p.n || kb >= p.blocks || kk >= 8u) return;
    // coalesced: thread writes one 16-B quad
    uint64_t src_base = p.xq + (uint64_t(4u*tg) * p.blocks + kb) * 40ul; // first token of group
    uvec4 q4 = uvec4(
        U32(src_base + 0ul*40ul + 4ul*kk).v[0],
        U32(src_base + 1ul*40ul + 4ul*kk).v[0],
        U32(src_base + 2ul*40ul + 4ul*kk).v[0],
        U32(src_base + 3ul*40ul + 4ul*kk).v[0]);
    uint64_t rec = p.xq2 + (uint64_t(tg) * p.blocks + kb) * 144ul;
    UV4(rec + 16ul*kk).v[0] = q4;
    if (kk == 0u) {
        // dx for the 4 tokens
        float dx[4];
        for (uint j=0u;j<4u;++j) dx[j] = F32(src_base + uint64_t(j)*40ul + 32ul).v[0];
        V4(rec + 128ul).v[0] = vec4(dx[0],dx[1],dx[2],dx[3]);
    }
}
```
Grid: `(ceil(n/4), K/32, 8)`. Coalesced 16-B stores; 2 threads fill a 32-B sector. ~0.1–0.3 ms per 2048-token pass.

---

## 7. Selftest (`--filter gemm_mmq`)

Extend `gemm_mmq_check` for fmt==2, dense, TK=64/RN=8. Runs directly, independent of env toggles.

1. Allocate `y_regx` (and `y_poison`); reuse existing `x_cache` so control and REGX twin see identical activations.
2. Dispatch `xq2_transpose` into a local plane sized for `ceil(nb/128)*128/4` groups (fixes rt2 B8 tail reads), zero-filled; then v5 with spec word 12 = 1 and `.p(xq2)`. Grid unchanged.
3. **Bit gate:** `y_regx` vs control `y_v5` (REGX=0) must have `to_bits()` diff == 0. Keep existing `rel L2 ≤ 1e-2, 0 nonfinite` vs `gemm2`.
4. **Poison proof:** XOR `0x01010101` into one `XD[kk][j]` dword for a chosen `(tg,kb,kk,j)`, re-run REGX into `y_poison`; assert ≥1 output for token `4*tg+j` changed in f32 bits AND outputs for tokens outside that 4-token group unchanged. (Proves real transposed-plane read; canonical-fallback fails.)
5. **Layout proof:** independent CPU oracle (NOT a transcription of the producer formula). Canonical q for token row `r = 4*tg+j`, block `kb` lives at byte `r*(K/32)*40 + kb*40 + 4*kk` (u32 index `kk` within the 40-B row; dx at +32, sum at +36). Oracle XQ2 record: `XD[kk][j] = canonical_u32(r, kb, kk)`, `DX[j] = dx(r, kb)`, `addr = (tg*(K/32) + kb)*144`. Assert byte-for-byte `memcmp` over `kk=0..7, j=0..3`, all blocks (96 for K=3072), `tg = 0..nb/4-1`, both `nb ∈ {80, 128}` and `nb = 32` (tail bucket). (rt2 M5.)
6. **Canonical unchanged:** `memcmp` xq bytes before/after the REGX producer.
7. **Shared region:** one norm for all three readers; poison still isolates one 4-token group.
8. **xq2 = 0 guard:** negative test that `ensure!` fires.
9. **K=3072** case (`attn_output.weight`), since record stride is `K/32`.
10. Print `eprintln!` per check with `bit-diffs`, `rel L2`, `nonfinite`, `poison-changed`, `poison-outside`, PASS/FAIL. `fails += !ok`. Collapse guard `regx_seen` must be true (mirror `tk32_seen && rn4_seen`); **drop `dual_seen`** (vacuous — DUAL is bit-exact by construction; rt2 M6).

---

## 8. Verification commands

### 8.1 Static / host (no GPU)
```sh
cd bespoke-infer/cores/cherry-inkling2-vulkan
glslc -O --target-env=vulkan1.3 -Ishaders shaders/gemm_mmq_v5.comp shaders/xq2_transpose.comp
spirv-val --target-env vulkan1.3 --scalar-block-layout shaders/*.spv
spirv-dis ... | grep -c OpSDot   # must be 2304
cargo build --release -p cherry-inkling2-vulkan
cargo test --release -p bespoke-cherry-inkling2
```

### 8.2 Card gates
```sh
RADV_DEBUG=shaders,shaderstats CHERRY_DENSE_Q8_REGX=0 ...   # control: VGPR 128, LDS 27648, 0/0/0, 8 subgroups/SIMD
RADV_DEBUG=shaders,shaderstats CHERRY_DENSE_Q8_REGX=1 ...   # REGX: LDS <= 9248, VGPR <= 160, 0 spills/scratch, subgroups >= 6
```
Hard asserts: control matches baseline; REGX LDS ≤ 9,248 B (9,216 + slack headroom), VGPR ≤ 160, 0 spills, 0 scratch, subgroups ≥ 6. Reject if VGPR ≥ 161 or subgroups ≤ 5.
ISA: `ds_read_b64` in dot block drops from ~64/step to W-only; VMEM loads rise ≤ 36 vector loads/step; VMEM sector count must not grow >2× on hot x rows (2880-B stride at K=2304).

```sh
selftest --filter gemm_mmq          # 0 FAIL (poison + layout + canonical unchanged)
spec-check --widths 0,1,3,7         # 0 mismatches
# spec==2 forward bit-identical to pre-change binary
```

### 8.3 ABBA (fresh process, AUX_NO_REPLAY=1)
```sh
AUX_NO_REPLAY=1 CHERRY_DENSE_Q8_REGX=0/1 --chunk 2048  # 5 pairs, 4096 tokens
AUX_NO_REPLAY=1 CHERRY_DENSE_Q8_REGX=0/1 --chunk 512   # serve cap
```
Report five GEMM walls separately (q/gate/o vs k/v). Adopt only on median win ≥ 10 ms with no k/v regression. Pin `CHERRY_MMQ=1` (v5 only) and state chunk size in the report.

---

## 9. Risk / reject thresholds (from red-team)

- **Win expectation:** ≈ −20 ms (−14…−31) on the current ~293 ms five-wall baseline, i.e. 5–9 % GEMM win. Abandon below −10 ms median. (rt2 §6.3)
- **o exclusion** halves the addressable wall (78 ms); this plan covers o, but if plumbing fails, state "o out of scope" and halve the claim.
- **Global-load latency** (rt2 M3): if the 1-deep variant exposes L1/L2 latency (100–300 cyc) and cancels the win, switch to whole-record preload (32 regs) or 3–4 deep; if still 0…−5 ms, abandon.
- **Producer cost** 0.1–0.3 ms/pass; if the 4-B sector-partial stores show up, use the 160-B record variant (25.0 MiB for 4 regions) + transpose kernel.
- **Chunk-size caveat:** at the 512-row serve cap the win is ~half. (rt2 §6.4)
- **Tail safety:** size by NMAX (not n); zero-fill; rt2 B5 + deadends 2026-11-24 (reads 4–12 B past page-multiple allocation fault).
- **Frozen arena:** `bufs.xq2` allocated once at boot, never resized; region bases derived from the bucket `n` already in the replay key (rt2 M7).
- **Projection uber (deadends 2026-12-01):** bit-identity gate runs on the compiled artifact, not on "source arithmetic is identical" (RADV FMA contraction).
- **Do not touch** `gemm_mmq.comp`'s 11-word spec (deadends 2026-12-01 IQ3 RAW128 row).
- **DUAL deferred:** if pursued later, separate change, hard ≤160 VGPR / ≥3 WG gate, ROI #15 as prior (240–248 VGPR).

---

## 10. Acceptance (done = all of)

- `cargo build --release` 0 warnings; `cargo test --release` all pass.
- Selftest `--filter gemm_mmq` 0 FAIL incl. poison + layout + canonical-unchanged + tail buckets + xq2=0 guard.
- `spec-check --widths 0,1,3,7` 0 mismatches; spec==2 forward bit-identical.
- shaderstats: control VGPR 128 / LDS 27,648 / 0/0/0 / 8 subgroups; REGX LDS ≤ 9,248 / VGPR ≤ 160 / 0 spills / 0 scratch / subgroups ≥ 6.
- ABBA median win ≥ 10 ms, no k/v regression, at both chunk sizes.
- `LOG.md` + `kernel-kb/records/...attempt01.md` + `index.md` updated with measured numbers, `speedup_vs_baseline`, verdict.