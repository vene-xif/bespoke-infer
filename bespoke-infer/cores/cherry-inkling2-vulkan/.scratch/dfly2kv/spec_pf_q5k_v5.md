# Spec: Q5_K (fmt 4, 176 B / 256 weights) arm for `gemm_mmq_v5.comp`

Scope: dense prefill GEMM on cherry (gfx1030 / RX 6900 XT, RADV). Q5_K is 10.23 % of dense GEMM FLOPs and
currently falls through `mmq_fmt()` to FP32 `gemm2`. This adds a dot4 arm to the existing v5 shader; no new
shader, no new spec constant, no push-ABI change. Decode contract is `dq.glsl` (GPU) and the CPU twin
`sdk/weights/gguf_dequant.rs`; the already-shipped Q5_K extraction in `mmv7_q5_q6_dot4.comp:115-140,162-177`
is the reference implementation of the same bytes.

Files touched by the implementer:
`engine/shaders/gemm_mmq_v5.comp`, `engine/src/engine.rs`, `engine/src/selftest.rs`, plus one kernel-kb record.

---

## 1. Exact Q5_K staging (176 B block) into `Wi` / `Ws` / `Wm`

### 1.1 Block layout (ground truth: `dq.glsl:106-120`, `dq.glsl:243-257`, `dq.glsl:381-396`)

One 176 B superblock = 256 weights = eight 32-value groups `c = 0..7`:

| offset | field | use in this arm |
|---|---|---|
| `+0` | f16 `d` | `wsc = d * sc` |
| `+2` | f16 `dmin` | `wmn = -dmin * mn` |
| `+4..+15` | 12 B, 6-bit `sc[c] / mn[c]` | `scale_min_k4(c, blk+4, sc, mn)` — **identical helper to Q4_K** (`dq.glsl:48-57`) |
| `+16..+47` | `qh[32]`, bit `c` of byte `l` | 5th (high) bit of weight `32*c+l` |
| `+48..+175` | `ql[128]`, nibble `hi` of byte `l` in 32-byte half `j` | low 4 bits of weight |

For 32-block index `kb` (the shader's `kb = k0 >> 5u`):

```
c  = kb & 7u;      j = c >> 1u;      hi = c & 1u;
l0 = 4u * k4 + 16u * hh;             // k4 = 0..3, hh = 0..1 (16-value half inside the 32-block)
q  = ((byte(blk + 48 + 32*j + l0) >> (4*hi)) & 15u)
   | (((byte(blk + 16 + l0) >> c) & 1u) << 4);      // q in [0,31]
w  = d * sc * q - dmin * mn;                         // dq.glsl:119
```

This is byte-for-byte the FMT=4 branch of `mmv7_q5_q6_dot4.comp:117-139`: `l0 = 4*(k4&3)+16*(k4>>2)` there
is the same 8-word walk split into `hh = k4>>2`, `k4' = k4&3` here.

### 1.2 Shader edits (`gemm_mmq_v5.comp`)

**a) Shared-array declarations (lines 31-36).** Introduce one predicate and use it everywhere the Q4_K
min-term currently appears; do **not** set `HALF_SCALE` for Q5_K (one scale per 32 values, not two halves):

```glsl
const bool MIN_TERM = (FMT == FMT_Q4_K) || (FMT == FMT_Q5_K);   // sc/mn affine term -dmin*mn*sum(x)
shared float Wm[MIN_TERM ? BUF : 1u][MIN_TERM ? NK * TM : 1u];
shared float Xsum[MIN_TERM ? BUF : 1u][MIN_TERM ? NK * TN : 1u];
```

`Wi`, `Ws`, `Xi`, `Xs` declarations are unchanged. `Ws[b][blk32][r]` (non-`HALF_SCALE`) is correct for Q5_K.

**b) `stage32` (lines 290-301).** Add a `FMT == FMT_Q5_K` branch next to the Q4_K branch inside the
`RAW == 0` / canonical `else` path (Q5_K dense weights are canonical 176 B rows; no RAW, no SOA, no LUT):

```glsl
if (FMT == FMT_Q5_K) {
    uint c  = kb & 7u, j = c >> 1u, hi = c & 1u;
    uint64_t blk = row + uint64_t(kb >> 3u) * 176u;
    float d = f16_at(blk), dmin = f16_at(blk + 2u);
    float sc, mn;
    scale_min_k4(c, blk + 4u, sc, mn);          // Q4_K's 2u*g4+hi is exactly c
    wsc = d * sc;
    wmn = -dmin * mn;
    uint64_t ql = blk + 48u + 32u * j + 16u * hh;
    uint64_t qh = blk + 16u + 16u * hh;
    [[unroll]] for (uint k4 = 0u; k4 < 4u; ++k4) {
        uint lo = U32(ql + 4u * k4).v[0];
        uint hiw = U32(qh + 4u * k4).v[0];
        wp[k4] = int(((lo >> (4u * hi)) & 0x0F0F0F0Fu)
                   | (((hiw >> c) & 0x01010101u) << 4u));
    }
}
```

Invariant for the lane owning `(kb, hh)`: `hh == (kb & 1u) == hi` (first 16 values use low nibble, second
16 use high nibble), matching `dq.glsl`'s `hi = (v0 >> 5u) & 1u`. The common stores below the branch already
handle the rest — change only the `Wm` guard from `FMT == FMT_Q4_K` to `MIN_TERM` (line 342):

```glsl
[[unroll]] for (uint k4 = 0u; k4 < 4u; ++k4)
    Wi[b][8u * blk32 + 4u * hh + k4][r] = wp[k4];
Ws[b][blk32][r] = wsc;
if (MIN_TERM && hh == 0u) Wm[b][blk32 * TM + r] = wmn;
```

`Wm` is written once per 32-block (`hh == 0`), because both 16-value halves share `sc/mn`.

**c) X staging (lines 172, 186, 222).** Replace the three `if (FMT == FMT_Q4_K)` guards with
`if (MIN_TERM)`. With XQ=1 this stores `Xsum[b][xo+tok] = F32(xb+36)` (the f32 `sum(x)` field of the
40 B Q8_1 block emitted by `x_quant.comp`), exactly the min-term source used by
`mmv7_q5_q6_dot4.comp:103,176`. With XQ=0 it stores the on-the-fly f32 sum of the 8 values (line 222).

**d) Dots (lines 397-401, 474-479).** Replace the two `if (FMT == FMT_Q4_K)` guards with `if (MIN_TERM)`.
Q5_K takes the non-`HALF_SCALE` 8-dword loop (lines 433-472), giving 8 `dotPacked4x8EXT` per 32 values per
(weight row, token) pair, then:

```glsl
g_acc[i][4u*jg+j] += float(iacc[i][j]) * (ws[i] * xs[j]);  // existing, unchanged
g_acc[i][4u*jg+j] += wm[i] * xsum[j];                       // wm = -dmin*mn
```

Do not pre-subtract the min into `Wi` or reorder the two additions (dead-end: `q4_pf` pre-subtraction
reassociates; playbook §5). FMA contraction is not required; the 1e-2 matrix gate covers f32 noise.

### 1.3 Integer-range proof (required by the dot4 gate)

`dotPacked4x8EXT(int, int)` is used with **both operands signed**: `q` bytes are `0..31` (low nibble
`0..15` OR bit 4; bit 5 can never be set, so the i8 sign bit is always 0), `x` bytes are Q8_1 i8
`clamp(round(x/dx), -127, 127)` (`-128` never produced). Per packed dot: 8 products, each bounded by
`31*127 = 3937`, so `|dot| <= 31,496`; a full K=3072 row accumulates 96 groups × 8 dots, worst case
`< 1.3e7`, far inside i32 (`2^31-1`). No `+0x80` bias and no unsigned/signed mixed path are needed
(gfx1030 does not accelerate mixed signedness — prefill playbook §8.6). The min term never touches i8:
`wmn` and `xsum` are f32. The staged bytes are the exact Q5_K dequant integers, so decode is invariant:
`float(iacc)*(d*sc*dx) + (-dmin*mn)*sum(x) == sum(dq.glsl_w[i] * x[i])` up to f32 accumulation order only.

---

## 2. LDS, occupancy, and gates

### 2.1 Exact LDS bytes

Dense tile: `TX=16, TY=16, RM=4 -> TM=64, RN=8 -> TN=128, BUF=2` (`RAW=0`), `MIN_TERM=true`.
Array arithmetic from lines 31-43 (all arrays 4 B/element):

| array | TK=64 (`NK=2, K4=16`) | TK=32 (`NK=1, K4=8`) |
|---|---:|---:|
| `Wi[2][K4][64]` | 8,192 | 4,096 |
| `Ws[2][NK][64]` | 1,024 | 512 |
| `Wm[2][NK*64]` | 1,024 | 512 |
| `Xi[2][K4][128]` | 16,384 | 8,192 |
| `Xs[2][NK*128]` | 2,048 | 1,024 |
| `Xsum[2][NK*128]` | 2,048 | 1,024 |
| **functional total** | **30,720 B (30 KiB)** | **15,360 B (15 KiB)** |
| `WT/SM/FP4_LO/FP4_HI/RW/RMIS` dummy `[1]` arrays | +24 B (normally eliminated) | +24 B |
| worst case | 30,744 B | 15,384 B |

30,744 B is below the gfx1030 **64 KiB/WG hard cap** and below the **32 KiB/WG budget for 2 WGs/CU**
(prefill playbook §8.1 and §3.1). Unused dummy arrays may be dropped by the compiler; do not rely on it —
the worst case still fits. Compare with current Q4_K: identical totals (Q5_K adds no new array).

### 2.2 Occupancy / static gate

- VGPR **<= 128 per thread** at 256 threads (32,768 VGPR/WG hard limit) and **ScratchSize = 0**.
  At 128 VGPR the playbook's occupancy table gives 8 wave32 waves/SIMD32; with `CHERRY_MMQ_W64`
  unset (`mmq_w32()` default true) the engine uses `pipe_w32`, matching the existing v5 tile.
- TK=64 is LDS-bound at 2 WGs/CU; TK=32 is LDS/VGPR-balanced at up to 4 WGs/CU.
- Verify with `RADV_DEBUG=shaderstats` (or `llvm-calc-occupancy -mcpu=gfx1030`) on the compiled
  `gemm_mmq_v5` FMT=4 specialisation; reject if VGPR > 128, ScratchSize != 0, or LDS > 32,768 B.
- Compile gate: `glslc -O --target-env=vulkan1.3 -Ishaders` + `spirv-val`; expect **one** static
  `OpSDot`/`dotPacked4x8EXT` per Q4_K/Q5_K body and no scratch stores. `cargo build --release
  -p cherry-inkling2-vulkan` must stay 0 warnings.

### 2.3 Engine toggle and replay bit (`engine.rs`)

**Do not add 4 to `mmq_fmt()`** (line 607): that would route Q5_K into `gemm_mmq` v4 on
`CHERRY_NO_MMQ_V5=1`, and v4 has no Q5_K arm. Add a dedicated boot-time strict toggle near `mmq_v5()`:

```rust
/// Q5_K (fmt 4) prefill arm of gemm_mmq_v5. Strict 0/1, default 0 for paired A/B.
fn mmq_q5k() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        match std::env::var("CHERRY_MMQ_Q5K") {
            Ok(v) => match v.trim().parse::<u32>() {
                Ok(0) => false,
                Ok(1) => true,
                _ => panic!("CHERRY_MMQ_Q5K must be 0 or 1 (got {v})"),
            },
            Err(_) => false,
        }
    });
    *ON
}
```

In `gemm_inner` (lines 2640-2643) extend the predicate, not `mmq_fmt`:

```rust
let q5k = t.fmt == 4 && t.soa.is_none() && mmq_active() && mmq_v5() && mmq_xq() && mmq_q5k();
let mmq = mmq_on(t.fmt) || q5k;
let xq = mmq && mmq_xq();
let v5 = mmq && mmq_v5();
```

Everything downstream is unchanged: `gemm_mmq_v5` spec `[t.fmt, 0, 16, 8, tk, ks, wskip, 0, ko, xq, 4]`,
`tk = 64` when `t.k() % 64 == 0 && (t.k()/ks) % 64 == 0` else 32, grid `x = rows/64`, `y = n/128`.
`CHERRY_MMQ=1` and integer-dot support remain mandatory (`mmq_active()`); `CHERRY_NO_MMQ_V5=1` or
`CHERRY_MMQ_NO_XQ=1` disables the Q5_K arm (keep the XQ=0 variant out of scope for this landing; its
`Xsum` path in the shader is still implemented for symmetry). MoE / SoA / IQ3 paths untouched.

**Replay arm bit.** Bit 11 is the first free `u16` arm bit (`arms_for()` at engine.rs:5125-5184 uses
0..=10: 0 router_fused, 1/2/4 ctrl, 4 router_gemv1, 5 attn fuse, 6 conv-kv, 7 conv rungrid, 8 qkvr-4row,
9 pf-no-kvq, 10 qsak-lds, 8 also spec=2 runs1). Add:

```rust
const ARM_MMQ_Q5K: u16 = 1 << 11;
// in arms_for():
if k.pf() && mmq_q5k() && mmq_active() && mmq_v5() { a |= ARM_MMQ_Q5K; }
```

Conservative (all prefill visits when the toggle is on) is intentional: a cached CB recorded with the
Q5_K pipe must never replay under the FP32 pipe. Fresh-process A/B is required anyway; in-process sweeps
use `AUX_NO_REPLAY=1` (kernel-kb deadend 2026-11-27, replay caches otherwise measure the first arm).

---

## 3. Selftest matrix, oracle, and KL gate

### 3.1 Matrix addition (`selftest.rs:48`)

Add the dense Q5_K case next to Q4_K:

```rust
(4u32, false, 0u32, 8u32, 4u32),   // fmt 4, dense, RAW=0, RN=8 (TN=128), v5 RM=4
```

No other tuple changes. `v5 = true` and `tk_v5 = 64` follow (Q5_K dense K are multiples of 64; the code
falls back to 32 if not). **Skip the v4 `gemm_mmq` pipes for fmt 4** — `gemm_mmq.comp` has no Q5_K arm
(verified: no `FMT_Q5_K`/`fmt == 4` in that shader), so dispatching it on Q5_K bytes would write garbage
to `y_got`. At selftest.rs:149 and :154:

```rust
let mut pipes: Vec<(&'static str, u64, bool, u32)> = vec![("gemm2", y_ref.addr, false, 16)];
if fmt != 4 { pipes.push(("gemm_mmq", y_got.addr, false, 32)); }
...
if w32 {
    if fmt != 4 { pipes.push(("gemm_mmq", y_w32.addr, true, 32)); }
    if v5 { pipes.push(("gemm_mmq_v5", y_v5w.addr, true, tk_v5)); }
}
```

Correspondingly guard the `y_got` gate (selftest.rs:208-213) and the `y_w32` gate (:233-240) with
`fmt != 4`. Spec word for v5 is unchanged: `[4, 0, 16, 8, tk_v5, 1, 1, 0, 0, 1, 4]`.

**Oracle is `dq.glsl`.** `y_ref` comes from `gemm2`, which decodes fmt 4 through
`dq.glsl:106-120/243-257/381-396`; it is the same decode contract the new arm must reproduce.
Gates (identical to the other v5 dense formats):
- `y_v5` vs `y_ref`: `bad == 0 && rel <= 1.0e-2`;
- `y_v5w` (wave32) vs `y_v5` (wave64): `bad == 0 && rel <= 1.0e-2`;
- print with the existing `gemm_mmq_v5 fmt  4 ... dense RM=4 TK=64` line.

### 3.2 Dedicated byte/invariance fixture (`selftest.rs`, filter `q5k_dot4`)

Mirror `q4_dot4_check` (lines 967-1135) so the decode is pinned independently of GEMM f32 noise:

- Add `q5k_dot4_ref(row, k, qx, dx, xsum) -> f64`: for each 32-block `kb`, `c = kb&7`, `j = c>>1`,
  `hi = c&1`, `off = (kb>>3)*176`; `d/dmin` f16 at `+0/+2`; `(sc, mn) = q4k_scale_min(blk, c)`
  (same 6-bit layout); for `k4 = 0..8`, `l0 = 4*(k4&3)+16*(k4>>2)`, read u32 at
  `blk+48+32*j+l0` and `blk+16+l0`, form
  `qw = ((ql >> (4*hi)) & 0x0F0F0F0F) | (((qh >> c) & 0x01010101) << 4)`, multiply by the
  Q8_1 `qx` word, then `out += dsum as f64 * (d*sc) as f64 * dx[kb] as f64 - (dmin*mn) as f64 * xsum[kb] as f64`.
- Fixture: `(k,m) = (2304,3072), (2304,2304), (3072,1024), (2304,512)`, `rb = k/256*176`; generate
  real 6-bit sc/mn bytes, low nibbles at `+48+32*j+l`, high-bit plane at `+16+l` bit `c`; assert
  `gguf_dequant::dequant(GgmlType::Q5_K, &wb[..rb], &mut oracle)?` equals the first-32 manual decode
  `d0*sc0*(nib | (bit<<4)) - dm0*mn0` within 1e-6 (this is the `q4_dot4_check:1049-1058` pattern).
- XQ bytes: same 40 B Q8_1 block generator as `q4_dot4_check:1063-1092` (`+32` dx, `+36` sum(x)).
- Dispatch `gemm_mmq_v5` with `[4, 0, 16, 8, 64, 1, 1, 0, 0, 1, 4]` and a TK=32 twin
  `[..., 32, ...]`, grid `(rows.div_ceil(64), nb.div_ceil(128), 1)`; gate
  `relL2 < 1e-6, 0 nonfinite` against `q5k_dot4_ref` for both TK values, rows 0..31 and m-32..m.
- Register in `run()`: `if filter.is_empty() || filter == "q5k_dot4" { fails += q5k_dot4_check(...)?; }`.

**Decode invariance guarantee:** `Wi` bytes are integers `0..31` reconstructed from exactly the same
`+48` nibble and `+16` bit-plane bytes as `dq.glsl`/`gguf_dequant`; `Ws = d*sc`; `Wm = -dmin*mn`;
`Xsum = sum(x)` from the same Q8_1 block as `mmv7_q5_q6_dot4`. Therefore every staged term is identical
to the dq.glsl oracle term; the only possible difference is f32 accumulation order (bounded by the 1e-2
matrix gate and the 1e-6 fixture gate), and no format-specific rounding or bias is introduced.

### 3.3 Engine-level gates before default-on

1. `cherry-inkling2-vulkan selftest` (empty filter) — 0 FAIL including `gemm_mmq fmt  4` and `q5k_dot4`.
2. `cherry-inkling2-vulkan spec-check --widths 0,1,3,7` — 0 mismatches; paired arms must be separate
   processes (or `AUX_NO_REPLAY=1`) so replay bit 11 cannot mask a divergence.
3. Paired `forward /mnt/dura/models/inkling2/ref/short.tokens <out>` with `CHERRY_MMQ_Q5K=0` vs `=1`;
   G2 gate from `engine/SPEC.md:224`: mean KL <= 2x reference self-noise, top-1 >= 96 %, NLL delta <= 0.02,
   0 non-finite. Only after all three green may the toggle default flip to 1.
4. Speed A/B: paired `bench-ram`/prefill chunks with cold rotating pools (`AUX_NO_REPLAY=1`), report
   ms/chunk and % of the Q5_K share; keep opt-in until a measured win is recorded.

### 3.4 Kernel-KB (ground rule 0)

Add `bespoke-infer/kernel-kb/records/2026-12-01_pf-q5k-v5_attempt01.md` with the full header
(`task/platform/stage/state/action/compiled/correct/tolerance/latency_ms/speedup_vs_baseline/verifier/verdict`),
one `index.md` line, and a `deadends.md` line if rejected. Record the LDS/VGPR numbers and both gate results;
do not claim a speedup without a measured baseline.
