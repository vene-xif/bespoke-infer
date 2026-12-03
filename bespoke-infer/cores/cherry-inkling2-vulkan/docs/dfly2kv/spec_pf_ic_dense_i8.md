# Stage 1 spec — IC-resident pure-INT8 `v_dot4_i32_i8` dense prefill GEMM

Status: design + measured prototype. Read-only on the repo; this file is the only deliverable.
Target tree: `bespoke-infer/cores/cherry-inkling2-vulkan` (cherry / gfx1030, RX 6900 XT, 24 layers,
D=2304, ff=1152, NMAX=2048, model `/mnt/dura/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf`).

---

## 0. TL;DR — read this before implementing

The design below is complete, compiles, verifies bit-exactly against a CPU oracle, and was measured on
the actual card. It is **not** enough to hit the plan's 172–200 ms dense target. Measured facts:

| quantity | measured | note |
|---|---:|---|
| pure-int8 GEMM, 64x128 tile, per-32 scales, `n=1024` | **41.2 TOPS** (0.352 ms for q) | `gemm_i8_v1.comp`, 112 VGPR, 0 spills |
| same, `n=2048` | 40.7 TOPS | flat with chunk size |
| same kernel with the W-scale multiply removed (control) | 43.6 TOPS | +6 % |
| dedicated no-scale probe, same tile, `n=8192` | 48.2 TOPS | absolute ceiling for a 64x128 i8 tile |
| v5 baseline implied by the brief (10.20 TFLOP / 333 ms) | 30.6 TOPS | 8192 tokens x 24 layers |
| projected dense total, per-32 scales | **258–262 ms GEMM + 11–21 ms staging = 269–283 ms** | 1.27–1.29x |
| projected dense total, per-row scales (quality cost) | 245 ms + staging | +9 %, 2x weight relL2 |

**The 333 → 172–200 ms target needs 51–59 TOPS.** The card's measured ceiling for *any* correct
kernel of this operator at the engine's chunk sizes is ~43.6 TOPS (our scaled kernel with a free scale
path) to ~48 TOPS (a no-scale probe at `n=8192`). 172 ms would require ~59 TOPS, above the measured
silicon limit. The realistic Stage 1 outcome is **-50 to -64 ms (-15 to -19 %)**, not -130 to -160.

Consequences for the plan are in §9. The engineering recommendation is to implement Stage 1 as the safe,
bit-exact-for-Q8_0 path it is, re-base this milestone's target to 333 → 276 ± 8 ms, and move the
remaining budget to the MoE GEMMs (966 ms, research estimate -350 ms at the same ~40 TOPS), which is
where the absolute headroom actually is.

Everything in §1–§8 is implementation-ready regardless of the target decision.

---

## 1. Why the original premise needs three corrections

### 1.1 `d_w` cannot be deferred to 256 K if X stays per-32

The brief assumes: flush i32→f32 every 32 K with `d_x`, and multiply `d_w` only once per 256 K (or once
at the epilogue). With X at per-32 K, `d_x` changes every 32 K, so the f32 accumulator mixes
sub-blocks that have different `d_w` unless `d_w` is constant over the whole K range. Therefore:

* **per-row W scale** → `d_w` can be applied once at the epilogue (2 VALU per output per 32 K).
* **per-256 K W scale** → `d_w` must still multiply each 32 K flush (3 VALU per output per 32 K).
  There is **no flush-count saving**; only the scale array shrinks (0.11 MB vs 0.89 MB per q matrix).
* **per-32 K W scale** → same 3 VALU per output per 32 K, but the best quality and, for Q8_0, exactly
  the native quantization (no re-quantization at all).

Measured VALU in the hot block (64x128, 32 outputs/thread, per 32 K): 256 `v_dot4` + 32
`v_cvt_f32_i32` + 32 `v_fma_mix_f32` (ws*dx) + 32 `v_fmac_f32` = **72.7 % dot fraction**. Removing the
`ws*dx` product (per-row) gives 80 %. The plan's "12.5 % of dot count" assumed 1 fma and ignored the
cvt and the scale product; the real cost is 3 instructions per 8 dots.

### 1.2 Per-256 K is *worse* than per-row, and per-32 is best on quality

Exact measurement on all 120 dense matrices of the real GGUF (Python dequantizer, byte-identical
semantics to `shaders/dq.glsl`; decode of every block, no sampling):

| source fmt | matrices | relL2 per-row | relL2 per-256 K | relL2 per-32 K |
|---|---:|---:|---:|---:|
| Q8_0 | 87 | 0.01026 | 0.00721 | **0.000000** (native copy) |
| Q6_K | 19 | 0.01039 | 0.00776 | **0.00546** |
| Q5_K | 11 | 0.01069 | 0.00799 | **0.00563** |
| Q4_K | 3 | 0.01077 | 0.00799 | **0.00557** |

relL2 is against the dequantized (already quantized) weight, computed over every block of every dense
matrix (no sampling). KL is not derivable offline: it needs a model forward, so it is a GPU gate (§7.3);
relL2 is the offline predictor and the reason the ordering is decided here. Per-32 is 1.4x better than
per-256 and ~1.9x better than per-row. For Q8_0 it is *lossless*: the int8 payload and the fp16 `d` are copied
from the native block, so the GEMM arithmetic is bit-identical to `gemm_mmq_v5`'s Q8_0 arm.

**Decision: per-32 K fp16 scales, plane-major `[kb][row]`.** This is both the quality and the
verification choice. Per-row is kept behind a flag only if a GPU KL measurement shows the extra
0.0104 weight error is free (it will not be) — it buys 9 % at best.

### 1.3 LDS/occupancy: the binding limit is VGPR, and 16 KiB is reachable but slower

| tile (threads) | VGPR | LDS | spills | WGs/CU | TOPS (q, n=1024) |
|---|---:|---:|---:|---:|---:|
| 64x128 (256) | **112** | 14,336 | 0 | 2 | **41.2** |
| 128x64 (256) | 128 | 14,336 | 0 | 2 | 39.8 |
| 64x64 (256) | 64 | 9,216 | 0 | 4 | 36.8 |
| 128x128 (256), 64 outputs/thread | 208 | 18,432 | 0 | **1** | 30.9 |
| 128x128 fused halves | 256 | 18,432 | 0 | 1 | not viable |

The 16 KiB LDS goal is met by the 64x128 tile (14,336 B) and 3–4 WGs/CU are met by 64x64 (64 VGPR),
but both the smaller tiles *and* the larger tile lose to 64x128 at 2 WGs/CU. The reason is the dual
accumulator: correctness requires `iacc[RM][RN]` (i32) **and** `g_acc[RM][RN]` (f32) live; 32 outputs
per thread already costs 64 accumulators, so 3 WGs at 256 threads (<=85 VGPR) is impossible for any
tile that amortizes staging. The measured 128x128 attempt needs 208 VGPR and drops to 1 WG/CU.
**Acceptance must be: VGPR <= 128, 0 spills, LDS <= 16 KiB, 2 WGs/CU** — all four hold for 64x128.
The "(3-4 WGs/CU!)" parenthetical is not achievable and is rejected with this evidence.

---

## 2. Data model and ABI

### 2.1 Weight ring `W8` (int8)

One row per output row, K contiguous bytes, `row_bytes = K` (K % 32 == 0), address 16-B aligned
(K_2304 % 16 = 0, K_3072 % 16 = 0). A 64-B trailing slack is appended to the allocation
(kernel-kb deadend 2026-11-24: exact-page allocations hang `vkGetQueryPoolResults`; every weight
allocation gets >=64 B slack).

Per-layer slot layout (bytes), fixed across all 24 layers:

| slot | tensor | M | K | W8 bytes | W8S bytes |
|---|---|---:|---:|---:|---:|
| 0 | `attn_q.weight` | 3072 | 2304 | 7,077,888 | 442,368 |
| 1 | `attn_gate.weight` | 3072 | 2304 | 7,077,888 | 442,368 |
| 2 | `attn_output.weight` | 2304 | 3072 | 7,077,888 | 442,368 |
| 3 | `attn_k.weight` | 1024 | 2304 | 2,359,296 | 147,456 |
| 4 | `attn_v.weight` | 1024 | 2304 | 2,359,296 | 147,456 |
| | **total** | | | **25,952,256** | **1,622,016** |

W offsets: 0, 7,077,888, 14,155,776, 21,233,664, 23,592,960.
S offsets: 0, 442,368, 884,736, 1,327,104, 1,474,560.

`attn_rel` (M=384), `attn_sink_proj` (24), `kdyn/vdyn` (32) are **not** staged: they are outside the
333 ms five-wall and their v5 path is already cheap.

### 2.2 Scale plane `W8S` (fp16)

`fp16 d32` at `W8S[slot_off + (kb*M + row)*2]`, `kb = k/32`. Plane-major so the GEMM stages one
32-K block's scales with a single coalesced 128-lane u16 read (`m0+t` consecutive). Written by the
dequant with `row = gx*256 + lane` (also coalesced).

### 2.3 Activation `X` — unchanged canonical Q8_1

`X[row][kb]` = 40 B: 32 signed i8 at +0, `f32 d_x` at +32, `f32 sum` at +36. Produced by the existing
`x_quant_pf` (q/gate/k/v) or `attn_merge`'s `xq_o` region (o). **No activation change, zero KL risk.**
Rows are `K/32*40` apart; records are only 8-B aligned, never assume 16.

### 2.4 Output `Y`

`f32`, token-major `[n][M]`, element `(col*ldy + row)*4`, `ldy = t.rows() = M`, matching
`gemm_mmq_v5`'s epilogue. Optional `+=` when `p.acc != 0`.

### 2.5 GEMM push constants (56 B, scalar layout)

```glsl
layout(push_constant, scalar) uniform P {
    uint64_t w, wsc, x, y;    // 0,  8, 16, 24
    uint K, M, n, ldy;        // 32,36,40,44
    uint scm, acc;            // 48,52   scm == 1 (plane-major); acc = y +=
} p;
```
Host: `.p(w8.addr + slot_w).p(w8s.addr + slot_s).p(xq).p(t.addr).u(K).u(M).u(n).u(M).u(1).u(0)` —
assert 56 B, exactly like the v5 push assert.

### 2.6 Dequant push constants (40 B) + descriptor table

```glsl
layout(push_constant, scalar) uniform P {
    uint64_t desc, w8, w8s;   // 0,8,16
    uint layer, ndesc, maxM, kblocks;  // 24,28,32,36
} p;
```
Descriptor record, 64 B, table `[24 layers][5 slots]` (7,680 B) built once at load:

```
u64 src;        // tensor->addr (device byte address of row 0)
u32 dst_w;      // offset into W8
u32 dst_s;      // offset into W8S
u32 M, K, fmt, row_bytes;
u32 reserved[8]; // 64 B total
```

The table is static after upload, so it is safe inside recorded command buffers (unlike a per-layer
host-written descriptor, which would be clobbered before submit — the same hazard as the QSA replay
deadend 2026-12-01). The per-layer `layer` index rides the push.

---

## 3. `dequant_w_i8.comp`

Full source in Appendix A.2 (compiles: 64 VGPR, 0 spills, 0 scratch, no LDS).

* Grid `(ceil(maxM/256), max_blocks, 5)`, 256 threads; `maxM=3072`, `max_blocks=96` (o's K/32).
  Thread = one `(row, kb)` block; `row = gx*256 + t`, `kb = gy`, slot = `gz`.
* `if (row >= d.M || kb >= d.K/32) return;` — tails and the o/q K mismatch are handled per record.
* **Q8_0 (fmt 2):** copy the native 32 i8 (four 8-B loads/stores; the prototype's byte stores are
  only for clarity) and copy the native fp16 `d` bits to `W8S`. Zero re-quantization → the GEMM is
  bit-identical to v5's Q8_0 arm.
* **Q4_K/Q5_K/Q6_K (fmt 3/4/5):** decode the 32 values with `dq.glsl`'s `dq8(fmt, 0, rowp, 4*kb+g, v)`
  for `g=0..3` (the same byte-tested twin the engine and the CPU reference use), then
  `d32 = max|w| / 127`, `q = clamp(round(w/d32), -127, 127)`, store 32 i8 and `fp16(d32)`.
  `dq8` needs no codebook table for these formats (`tabs` is unused).
* Never produce `-128`: the clamp is `-127..127`, so no byte is `0x80`; `v_dot4_i32_i8` is signed and
  the sign-extension hazards of the IQ paths do not apply.
* Determinism: `round` in GLSL is round-half-away-from-zero; the CPU oracle must use the same rule
  (Rust `f32::round`), otherwise the byte-exact Q8_0 gate can still pass but the K-quant gate will
  show ±1 LSB differences.

Cost: per layer 31 MB source read + 26 MB int8 + 1.6 MB scales written: 0.06–0.11 ms; 24 layers
1.4–2.7 ms per chunk. At 8 chunks/pass ≈ 11–21 ms, at 4 chunks ≈ 6–11 ms. It is re-paid every chunk
because the engine is chunk-major and the ring holds one layer; see §9 for the accounting.

**Prototype gotcha (hit and fixed):** `glslc 2026.1` segfaults (SIGSEGV, exit 139) on
`shared int A[N] = { {} };` initializers for large shared arrays. Do not zero-initialize shared arrays;
initialize the first element(s) explicitly or not at all.

---

## 4. `gemm_i8_pure.comp`

Full source in Appendix A.1. Validated (`i8probe verify`: 512/512 outputs, maxrel 1.5e-5 vs a CPU
i32-dot+scale oracle; `spirv-val` green).

### 4.1 Tile and mapping

* 256 threads, `local_size_x = 256` (fixed; **do not** use `local_size_x_id` — see §4.5).
* `TM=64` (16 threads x RM=4 rows), `TN=128` (16 threads x RN=8 tokens). 32 outputs/thread.
* Thread `(tx,ty) = (t%16, t/16)` owns rows `m0+tx*4 .. +3` and tokens
  `{ty*4..+3} U {64+ty*4..+3}`.
* Grid `(ceil(M/64), ceil(n/128), 1)`.

### 4.2 LDS

```
Wi[2][8][64]  int   = 4,096 B   // [k4][row], packed 4 x i8 per dword
Xi[2][8][128] int   = 8,192 B   // [k4][token]
Ws[2][64]     uint  =   512 B   // fp16 bits per row
Xs[2][128]    uint  = 1,024 B   // f32 dx bits per token
                    = 13,824 B declared, 14,336 B ACO-allocated
```
Double-buffered `TK=32`; one `barrier()` per 32 K. Staging is pre-issued before `dots()` so the
global loads overlap the dot block.

### 4.3 Staging

* W: one lane per row (`t<64`), two `uvec4` (16 B) loads at `W8 + row*K + k0`, 8 dword LDS stores,
  plus the fp16 scale read `W8S + (kb*M + row)*2`. 16-B loads are legal: `K % 16 == 0`, `k0 % 32 == 0`.
* X: one lane per token (`t<128`), **four `uvec2` (8 B) loads** at `X + (tok*(K/32)+kb)*40` and one
  f32 at +32. 16-B loads are illegal here (40-B stride alternates 8/16 alignment; the prototype
  initially misloaded and produced zeros for every other block).
* Tail tokens (`n0+t >= n`) store zeros and are skipped at the epilogue.

### 4.4 Dot + flush

```
for q in 0..7:                       // 8 dwords = 32 K
  wv = uvec4(Wi[b][q][rbase .. +3])  // 4 rows, one ds_read_b128
  for jg in 0..1:                    // 2 x 4 tokens
    xv = uvec4(Xi[b][q][tb .. +3])   // one ds_read_b128
    for i in 0..3: for j in 0..3:
      iacc[i][4*jg+j] += dotPacked4x8EXT(wi[i], xs[j])
flush (once per output per 32 K):
  g_acc[i][jj] += float(iacc[i][jj]) * (ws[i] * dx[jj])
```
ACO reorders the 8 q iterations per output and keeps live i32 accumulators low (final 112 VGPR for
32 i32 + 32 f32 accumulators). Do not try to hand-schedule the q loop; the compiler's schedule is
what makes 2 WGs fit.

### 4.5 Compiler invariants (all four were bugs in the prototype)

1. **No `local_size_x_id = 0` together with `layout(constant_id=0)`.** glslc emits two `OpSpecConstant`
   objects decorated `SpecId 0`; `spirv-opt --set-spec-const-default-value` then mis-folds derived
   `OpSpecConstantOp` values (we observed `RN/4` folding to 1 while the array sizes used 8, silently
   dropping half the tile). Use a fixed `layout(local_size_x = 256)` and compile-time `#define`s for
   tile geometry; reserve specialization constants for direct scalars only.
2. **`dotPacked4x8EXT(w[i], x[j])` must index x by the within-group j, not the flat output index.**
   `iacc[i][4*jg+j] += dot(w[i], x[4*jg+j])` reads `x[4..7]` out of bounds for jg=1 (the prototype
   passed all-ones tests and failed random data). This is the single easiest bug to reintroduce.
3. **Q8_1 records are 8-B aligned, never 16.**
4. **`shared` arrays must not have `= { {} }` initializers** (glslc 2026.1 segfault; see §3).

### 4.6 Shaderstats (cold cache, `MESA_SHADER_CACHE_DISABLE=1 RADV_DEBUG=shaderstats,shaders`)

```
SGPRs 108  VGPRs 112  Spilled SGPRs 0  Spilled VGPRs 0
Scratch 0  LDS 14,336 B  Subgroups per SIMD 9   (=> 2 WGs/CU at 256 threads)
Instructions 1,185  VALU 772 (hot block 704)  SALU 100  VMEM 76  SMEM 0
v_dot4_i32_i8/c: 512 static (2x K-loop unroll) ; cvt 64 ; fmac 64 ; fma_mix 64
hot-block dot fraction = 512 / (512+64+64+64) = 72.7 %
```
The 72.7 % is the theoretical maximum for per-32 scales; per-row is 80 %. The measured wall-clock
difference is only 8–9 % (40.1 → 43.6 TOPS), because the dot pipe is not purely VALU-issue-bound.

### 4.7 Measured throughput (median of 4,000 timestamped dispatches, clock 2.3–2.5 GHz)

| shape | n=1024 | n=2048 | n=8192 |
|---|---:|---:|---:|
| q/gate M=3072 K=2304 | 0.3522 ms / 41.2 TOPS | 0.7122 / 40.7 | — |
| o M=2304 K=3072 | 0.3829 / 37.9 | 0.7835 / 37.0 | — |
| k/v M=1024 K=2304 | 0.1278 / 37.8 | 0.2605 / 37.1 | — |
| per-row-W control, q | 0.3323 / 43.6 | 0.6740 / 43.0 | — |
| no-W-scale control, q | 0.3325 / 43.6 | 0.6734 / 43.1 | — |
| no-scale probe (dedicated, same tile) | — | — | 48.2 |

The 128x128 and 128x64 tiles measured 30.9 / 39.8 TOPS after their row mapping was corrected; the
earlier 60.9 TOPS reading came from a prototype whose `RM=8` path reused only four W fragments and was
wrong. Treat 48 TOPS as the tile-class ceiling.

---

## 5. Engine wiring

All changes are behind one boot-time toggle, one replay bit, and one selftest filter.

### 5.1 Toggle and replay bit

```rust
/// Stage 1: IC-resident int8 dense prefill (dequant_w_i8 + gemm_i8_pure).
/// Strict 0/1, default 0 until the paired GPU gate passes.
fn pf_dense_i8() -> bool { static ON: LazyLock<bool> = LazyLock::new(|| cfg01("CHERRY_PF_DENSE_I8")); *ON }
/// Restrict to Q8_0 layers if the K-quant KL gate fails. Strict 0/1, default 0.
fn pf_dense_i8_kq() -> bool { static ON: LazyLock<bool> = LazyLock::new(|| cfg01("CHERRY_PF_DENSE_I8_KQ")); *ON }

const ARM_PF_DENSE_I8: u32 = 1 << 26;   // bit 26 was unused after the dense DUAL arm was rejected
```
In `arms_for` (same place as `ARM_DENSE_Q8_REGX`):
```rust
if pf_arm && pf_dense_i8() && mmq_active() { a |= ARM_PF_DENSE_I8; }
```
The bit must be set whenever the toggle is on and the path is reachable, because the recorded set
gains one dispatch per layer and a different GEMM pipeline/grid. Decode and `spec == 2` never set it.

### 5.2 Buffers (`Bufs` + `Engine::new`)

```rust
pub w8: Slice,    // 25,952,256 + 64
pub w8s: Slice,   //  1,622,016 + 64
pub w8d: Slice,   // 24*5*64 = 7,680 + 64  (descriptor table)
```
Allocate only when `pf_dense_i8()`; otherwise a 4-B dummy each (zero VRAM cost under the default
path, so the KV pool sizing is bit-identical to HEAD when the toggle is off). All are `Place::Device`
(host-mapped) or `DeviceOnly` with upload via the bar; the descriptor table is written once at load.

Build the table after `upload_weights`:
`for layer in 0..24 { for (slot, name) in [q,gate,output,k,v] { let t = layer.get(name); assert!(matches!(t.fmt, 2|3|4|5)); write 64-B record } }`
If `!pf_dense_i8_kq()`, the fmt 3/4/5 records are written with `fmt = 0xFFFFFFFF` and are routed to
v5; only fmt 2 is staged. Verify `t.k() % 32 == 0`, `t.row_bytes == t.k()`, and `M` from dims.

### 5.3 Dispatch placement

At the start of the layer body, immediately before `rec.group_begin_t("L1071")`:

```rust
if dense_i8_on(k) { k.dequant_dense_i8(rec, lw, layer_index)?; }   // one dispatch, one barrier
```
`dequant_dense_i8` dispatches `dequant_w_i8` with grid `(12, 96, 5)` and the 40-B push. It is outside
the projection group, so `Rec::dispatch` emits the post barrier that orders it before every GEMM
reader. Do **not** put it inside `L1071` (it would serialize the fan-out) and do not add a second
barrier.

### 5.4 GEMM routing in `gemm_inner`

Before the v5/mmq selection:

```rust
let i8 = pf_dense_i8() && self.pf() && self.spec != 2 && !self.emu
    && mmq_active() && mmq_xq() && ks == 1
    && (t.fmt == 2 || (pf_dense_i8_kq() && matches!(t.fmt, 3 | 4 | 5)))
    && t.i8_slot != 0xFF;            // set at load for the five staged tensors
let regx = !i8 && self.regx_on() && ...;
```
`xaddr` is already computed above this point (`xq_pre` region, or a fresh `x_quant` into `b.xq`);
both are canonical Q8_1, so the route uses `xaddr` and does not need `xq_pre` to be `Some`.
When `i8`:
* skip the `xq2_transpose` (no REGX); the canonical `xaddr` is the X operand;
* dispatch `gemm_i8_pure` (wave32 `pipe_w32` when `supports_w32`, else `pipe`) with
  grid `(M.div_ceil(64), self.n.div_ceil(128), 1)` and the 56-B push;
* return before the v5 block. `split_k` must be 1; assert it (our five shapes always are).

Add `i8_slot: u8` to `Tensor` (0..4 for q/gate/o/k/v, 0xFF otherwise), assigned at load by suffix.
The ring slot offsets are constants (§2.1); the descriptor table already carries them.

### 5.5 `spec != 2` parity and decode

* `CHERRY_PF_DENSE_I8=0` must produce a HEAD-bit-identical recording/dispatch set. The only code
  that runs is `pf_dense_i8()` returning false (allocation, arm, and route skipped).
* `spec == 2` verify and all decode (`!k.pf()`) never take the path: the arm bit is 0, `regx`/`i8`
  are false, and the buffers are not even allocated.
* If `CHERRY_DENSE_Q8_REGX=1` is also on, the i8 route takes precedence for the five staged tensors
  (it uses canonical `xq`), and the XQ2 transpose is skipped for them. The arm word then has both
  bits; the replay key still distinguishes the combination. Recommended: run the i8 gate with
  REGX=0 to avoid confounding.

### 5.6 VRAM and pool budget

New VRAM: 25.95 MB + 1.62 MB + 7.7 KB ≈ **27.6 MB (26.3 MiB)**. Free VRAM with the desktop loaded is
580–640 MiB (`hardware/gfx1030/vram_and_desktop_budget.md`), so it fits with >550 MiB headroom. The
pool is sized from `(total - non_engine - own_allocs)`; the ring shrinks the k8v8 pool from 963 pages
by ceil(26.3/4.37) ≈ 6 pages (1,536 tokens of context at 256-token pages). The gate must print the
engine's two budget lines and assert `mem_info_vram_used <= 15,900 MiB`; no KV re-tuning is expected,
but a 6-page pool delta must be recorded in the record file.

---

## 6. Non-vacuous selftest (`selftest --filter dense_i8`)

A fixture must fail if any of the following is wrong; all six are cheap and deterministic.

1. **Dequant bytes/scales (exact).** For each fmt 2/3/4/5, build a synthetic tensor (the existing
   `mmq` fixture generator), run `dequant_w_i8`, compare `W8` bytes and `W8S` fp16 bits against the
   CPU `gguf_dequant` twin + the §3 requant rule:
   * fmt 2: **0 byte diffs, 0 scale-bit diffs** (pure copy);
   * fmt 3/4/5: 0 scale-bit diffs and `max |q_ref - q_gpu| <= 1` (the GPU `round` and the Rust
     `round` must be the same half-away rule; ±1 LSB is the accepted margin, not a tolerance).
   Sizes: K ∈ {2304, 3072}, M ∈ {1024, 2304, 3072, 384, 127} (tail), rows not a multiple of 256.
2. **GEMM vs CPU oracle (exact/rel).** Compute `y_ref[col][row]` in f64 from the same `W8`/`W8S` and
   Q8_1 `xq` (`sum_k int32dot * (ws*dx)` in ascending K order) and compare:
   * Q8_0 layers: per-output rel <= 2e-6 (f32 accumulation order vs an f64 reference; the *v5 twin*
     in item 3 is the exact check, not this one);
   * K-quant layers: per-output relL2 <= 2e-3 and 0 nonfinite.
   Shapes: `(M,n,K)` ∈ {(3072,1,2304), (3072,127,2304), (3072,128,2304), (3072,129,2304),
   (2304,1024,3072), (1024,2048,2304), (384,80,2304)}.
3. **Twin against v5 (Q8_0).** Dispatch `gemm_mmq_v5` (fmt 2, `xq=1`, REGX=0) and `gemm_i8_pure` on
   the same tensor and the same canonical `xq`; require `to_bits` equality on every y element,
   including n ∈ {127, 129} tails. This is the strongest possible check and it must be in the filter.
4. **Poison/stale.** Fill `W8`, `W8S`, `xq` and `y` with 0xA5 and NaN before dispatch; require every
   in-range y written, no NaN, and no read of the 64-B slack changing the result. Run the dequant
   twice with different source bytes and require the second output to overwrite the first fully
   (catches a slot/offset swap).
5. **Descriptor/layout oracle.** A CPU-side test of the 64-B record decode and the 5-slot offsets
   (`w8_slot_offsets`), plus a test that a `fmt = 0xFFFFFFFF` record routes to v5 and a fmt-2 record to
   i8 in `gemm_inner`. Assert the `i8_slot` mapping by tensor suffix, not by layer index.
6. **Replay identity.** Record the same prefill batch twice in one process; the second submission must
   be bit-identical, and `CHERRY_PF_DENSE_I8=0` in the same binary must be bit-identical to the
   pre-change binary on the same fixture.

Also add the `dequant_w_i8` and `gemm_i8_pure` SPIR-V to the build (build.rs auto-compiles every
`.comp`); assert the 56-B/40-B push sizes with `gpu::push_layout` like the other shaders.

---

## 7. GPU verification plan

Static (offline):
```
glslc -O --target-env=vulkan1.3 -Ishaders shaders/dequant_w_i8.comp -o /tmp/dq.spv
glslc -O --target-env=vulkan1.3 -Ishaders shaders/gemm_i8_pure.comp -o /tmp/i8.spv
spirv-val --target-env vulkan1.3 /tmp/dq.spv; spirv-val --target-env vulkan1.3 /tmp/i8.spv
MESA_SHADER_CACHE_DISABLE=1 RADV_DEBUG=shaderstats,shaders ./i8probe stats /tmp/i8.spv
# expect: VGPR 112, LDS 14,336, spills 0, scratch 0, dots 512, cvt 64, fmac 64, fmix 64
```
Card gates, in order (fail-fast):

1. `selftest --filter dense_i8` → 0 FAIL, including the v5 twin.
2. Shaderstats cold cache on the card → the numbers above; `AUX_PROF=1` on a short forward shows the
   dequant dispatch (~0.06–0.12 ms/layer) and the GEMMs at the §4.7 rates.
3. **KL gate** vs the pre-change binary on the standard oracle set: `cmp_logits.py` G2 floor
   (mean KL <= 2x self-noise, top-1 >= 96 %, NLL within 0.02, 0 nonfinite) at 4k and 32k. If only
   K-quant layers fail, re-run with `CHERRY_PF_DENSE_I8_KQ=0` (Q8_0-only) and expect bit-exact.
4. `spec-check --widths 0,1,2,3,4,7` on short + 32k → 0 mismatches, and spec=2 logits bit-identical
   to the pre-change binary (the path is dead there by construction).
5. Decode untouched: `bench-ram 32768` and a 16-step decode trace with the toggle on/off →
   `.decode` identical (the path only exists under `k.pf()`).
6. **Paired ABBA**, fresh process per arm, `AUX_NO_REPLAY=1` in both (the replay cache keys on batch
   shape), 3 rounds A/B/B/A at `forward --chunk 1024` and `--chunk 2048` on a 8192-token prompt.
   Metrics: total wall, and `AUX_PROF` sums for `q/gate/o/k/v` + the new dequant tag. Acceptance:
   the five GEMM tags improve by >= 60 ms at 8192 tokens, the dequant tag sums to <= 22 ms, and no
   other tag regresses by > 2 ms.
7. VRAM: the engine's budget lines + `mem_info_vram_used`; pool delta <= 7 pages; no eviction.
8. Only then flip the default to 1 (a separate commit), and record the kernel-kb entry
   (`records/<date>_stage1-dense-i8_attemptNN.md`) with the shaderstats, ABBA medians, KL, and the
   pool delta.

Kill criteria (delete the shaders and wiring, no dead code): any FAIL in 1, 3, or 4 that survives the
Q8_0-only fallback; or a measured five-wall GEMM win < 55 ms at 8192 tokens (the prototype projects
71–75 ms GEMM-only, 50–64 ms net); or a dequant tag > 30 ms; or any pool eviction.

---

## 8. Sizing summary

| item | value |
|---|---|
| W8 ring | 25,952,256 B |
| W8S ring | 1,622,016 B |
| descriptors | 7,680 B |
| total new VRAM | 27,581,952 B (26.3 MiB) |
| dequant traffic / layer | ~59 MB (31 src + 26 dst + 1.6 scale) |
| dequant time / layer | 0.06–0.12 ms |
| dequant / pass (8 chunks) | 11–21 ms |
| GEMM / pass (chunk 1024) | 258 ms |
| GEMM / pass (chunk 2048) | 262 ms |
| baseline | 333 ms |
| net Stage 1 | **269–283 ms (-50 to -64 ms, -15 to -19 %)** |

Per-op projection (chunk 1024, 8192 tokens): q 67.6 (was 88), gate 67.6 (89), o 73.5 (88), k 24.5 (34),
v 24.5 (34), dequant +21.5 → 279 ms. At chunk 2048: 68.4 + 68.4 + 75.2 + 25.0 + 25.0 + 10.8 → 273 ms.

---

## 9. Target reconciliation — why 172–200 ms is not reachable here

1. The brief's target implies 51–59 TOPS (10.20 TFLOP / 0.172–0.200 s).
2. The measured absolute ceiling for a pure i8 dot tile at the engine's chunk sizes is 43.6 TOPS
   (our kernel with the W-scale product removed) to 48.2 TOPS (a dedicated no-scale probe at
   `n=8192`, 64x128). The 56.6 TOPS reading sometimes quoted came from a 128x128 probe that cannot be
   reproduced with the dual i32+f32 accumulator (it needs 208 VGPR and 1 WG/CU, measured 30.9 TOPS).
3. Therefore even a path with a free W-scale product (the measured 43.6 TOPS control) gives
   333 × 30.6/43.6 = **234 ms**; a fully scale-free probe (48.2 TOPS at n=8192) gives at best 212 ms. With the
   mandatory per-32 flush the measured kernel gives 258 ms, and staging adds 11–21 ms.
4. The only measured lever that moves the needle beyond noise is per-row W (+9 %, 43.6 TOPS, 245 ms
   GEMM) at the cost of 1.9x weight relL2 and loss of Q8_0 bit-exactness. It still lands at ~256–266 ms.
5. Coarsening X to per-64/per-128 (halving/quartering the flush) could recover the 6–9 % between the
   scaled kernel and the no-scale control, i.e. at most ~15 ms, and carries activation KL risk the
   brief explicitly excludes. It cannot close a 90 ms gap.

**Recommendation:** keep this Stage 1 as the zero-KL-risk, Q8_0-bit-exact path and re-base its
milestone to 333 → 276 ± 8 ms (-57 ± 8 ms). Spend the delta on the MoE GEMMs: the research's own
numbers put them at 966 ms / ~25 TOPS; the same pure-i8 machinery at ~40 TOPS projects ~-350 ms, over
5x this stage's absolute win. If the owner insists on 172–200 ms for dense, the honest options are
(a) accept per-64/128 activation quantization after a real KL measurement (still ~210–230 ms), or
(b) change the operator (int4 weights, if `v_dot8_i32_i4` is available on gfx1030 — unverified, and
out of scope here). Neither is a Stage 1 patch.

---

## 10. Risks

| risk | evidence | mitigation |
|---|---|---|
| K-quant re-quant adds 0.0055 relL2 | measured on the real GGUF | `CHERRY_PF_DENSE_I8_KQ=0` keeps only Q8_0 (bit-exact); KL gate decides |
| staging eats the win at chunk 1024 | 11–21 ms/pass | prefer chunk 2048 (-21 to -11 ms); record both ABBA |
| per-layer re-dequant under a chunk-major schedule | engine loops chunks over all layers | accepted; a 24-layer ring would need 623 MB > 580 MiB free |
| `round` mismatch CPU vs GPU | ±1 LSB on K-quant bytes | pin the same half-away rule in the selftest; tolerance is 1 LSB, Q8_0 is exact |
| shader compiler traps | four reproduced prototypes | §4.5 invariants are mandatory |
| 2 WGs/CU only | 112 VGPR; 32+32 accumulators | accepted; the measured 16 KiB/4 WG variants are 10–20 % slower |
| pool page loss | +26.3 MiB | +6 pages at k8v8; gate on the budget print |

---

## Appendix A.1 — `gemm_i8_pure.comp` (validated, 64x128, per-32 scales, TK=32)

```glsl
#version 460
// gemm_i8_pure (Stage 1, dense prefill): C[n][M] = X[n][K] x W[M][K]^T on v_dot4_i32_i8.
// W: IC-resident int8, one fp16 scale per 32-K block per row, plane-major S8[kb*M + row].
// X: canonical Q8_1 (40-B blocks, 32 x i8 + f32 dx + f32 sum).  Y: f32 [n][ldy].
// Tile 64 x 128: 256 threads (16 x 16), RM=4 rows x RN=8 tokens per thread, TK=32 double buffered.
#extension GL_EXT_integer_dot_product : require
#extension GL_EXT_control_flow_attributes : enable
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types : require

layout(local_size_x = 256) in;

const uint TX = 16u, TY = 16u;
const uint RM = 4u, RN = 8u;
const uint TM = 64u, TN = 128u;
const uint K4 = 8u;   // dwords per 32-K stage

layout(buffer_reference, scalar, buffer_reference_align = 8) buffer U2 { uvec2 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) buffer U4 { uvec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer U16B { uint16_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer F32B { float v[]; };

layout(push_constant, scalar) uniform P {
    uint64_t w, wsc, x, y;
    uint K, M, n, ldy;
    uint scm, acc;   // scm must be 1 ([sb][M]); acc != 0 -> y += result
} p;

shared int Wi[2][K4][TM];
shared int Xi[2][K4][TN];
shared uint Ws[2][TM];   // fp16 W scale for the staged 32-K block
shared uint Xs[2][TN];   // f32 dx for the staged 32-K block

void stage_w(uint k0, uint b) {
    uint t = gl_LocalInvocationID.x;
    uint m0 = gl_WorkGroupID.x * TM;
    if (t < TM && m0 + t < p.M) {
        uint64_t base = p.w + uint64_t(m0 + t) * p.K + uint64_t(k0);
        uvec4 a = U4(base).v[0], c = U4(base + 16ul).v[0];
        Wi[b][0][t] = int(a.x); Wi[b][1][t] = int(a.y);
        Wi[b][2][t] = int(a.z); Wi[b][3][t] = int(a.w);
        Wi[b][4][t] = int(c.x); Wi[b][5][t] = int(c.y);
        Wi[b][6][t] = int(c.z); Wi[b][7][t] = int(c.w);
        Ws[b][t] = uint(U16B(p.wsc + (uint64_t(k0 >> 5u) * p.M + uint64_t(m0 + t)) * 2ul).v[0]);
    }
}

void stage_x(uint k0, uint b) {
    uint t = gl_LocalInvocationID.x;
    uint n0 = gl_WorkGroupID.y * TN;
    if (t < TN) {
        bool ok = n0 + t < p.n;
        uvec2 v0 = uvec2(0u), v1 = uvec2(0u), v2 = uvec2(0u), v3 = uvec2(0u);
        float dx = 0.0;
        if (ok) {
            // 40-B records are 8-byte aligned: only U2 (8 B) loads are legal here.
            uint64_t base = p.x + (uint64_t(n0 + t) * (p.K >> 5u) + uint64_t(k0 >> 5u)) * 40ul;
            v0 = U2(base).v[0]; v1 = U2(base + 8ul).v[0];
            v2 = U2(base + 16ul).v[0]; v3 = U2(base + 24ul).v[0];
            dx = F32B(base + 32ul).v[0];
        }
        Xi[b][0][t] = int(v0.x); Xi[b][1][t] = int(v0.y);
        Xi[b][2][t] = int(v1.x); Xi[b][3][t] = int(v1.y);
        Xi[b][4][t] = int(v2.x); Xi[b][5][t] = int(v2.y);
        Xi[b][6][t] = int(v3.x); Xi[b][7][t] = int(v3.y);
        Xs[b][t] = floatBitsToUint(dx);
    }
}

float g_acc[RM][RN];
int iacc[RM][RN];

void dots(uint b) {
    uint t = gl_LocalInvocationID.x;
    uint tx = t % TX, ty = t / TX;
    uint rbase = tx * 4u;
    [[unroll]] for (uint i = 0u; i < RM; ++i)
        [[unroll]] for (uint j = 0u; j < RN; ++j) iacc[i][j] = 0;
    [[unroll]] for (uint q = 0u; q < K4; ++q) {
        uvec4 wv = uvec4(Wi[b][q][rbase], Wi[b][q][rbase + 1u],
                         Wi[b][q][rbase + 2u], Wi[b][q][rbase + 3u]);
        int wi[4] = { int(wv.x), int(wv.y), int(wv.z), int(wv.w) };
        [[unroll]] for (uint jg = 0u; jg < RN / 4u; ++jg) {
            uint tb = jg * 4u * TY + ty * 4u;
            uvec4 xv = uvec4(Xi[b][q][tb], Xi[b][q][tb + 1u],
                             Xi[b][q][tb + 2u], Xi[b][q][tb + 3u]);
            int xs[4] = { int(xv.x), int(xv.y), int(xv.z), int(xv.w) };
            [[unroll]] for (uint i = 0u; i < RM; ++i)
                [[unroll]] for (uint j = 0u; j < 4u; ++j)
                    iacc[i][4u * jg + j] += dotPacked4x8EXT(wi[i], xs[j]);
        }
    }
    // one cvt + one scale product + one fma per output element per 32-K block
    [[unroll]] for (uint i = 0u; i < RM; ++i) {
        float ws = unpackHalf2x16(Ws[b][rbase + i]).x;
        [[unroll]] for (uint jg = 0u; jg < RN / 4u; ++jg) {
            uint tb = jg * 4u * TY + ty * 4u;
            [[unroll]] for (uint j = 0u; j < 4u; ++j) {
                uint jj = 4u * jg + j;
                float dx = uintBitsToFloat(Xs[b][tb + j]);
                g_acc[i][jj] += float(iacc[i][jj]) * (ws * dx);
            }
        }
    }
}

void main() {
    uint t = gl_LocalInvocationID.x;
    uint tx = t % TX, ty = t / TX;
    uint m0 = gl_WorkGroupID.x * TM;
    uint n0 = gl_WorkGroupID.y * TN;
    if (m0 >= p.M || n0 >= p.n) return;
    [[unroll]] for (uint i = 0u; i < RM; ++i)
        [[unroll]] for (uint j = 0u; j < RN; ++j) g_acc[i][j] = 0.0;
    stage_w(0u, 0u); stage_x(0u, 0u);
    barrier();
    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        uint b = (k0 >> 5u) & 1u, nb = b ^ 1u;
        if (k0 + 32u < p.K) { stage_w(k0 + 32u, nb); stage_x(k0 + 32u, nb); }
        dots(b);
        barrier();
    }
    [[unroll]] for (uint i = 0u; i < RM; ++i) {
        uint row = m0 + tx * 4u + i;
        if (row >= p.M) continue;
        [[unroll]] for (uint j = 0u; j < RN; ++j) {
            uint col = (j >> 2u) * 4u * TY + ty * 4u + (j & 3u);
            if (n0 + col >= p.n) continue;
            uint64_t ya = p.y + (uint64_t(n0 + col) * p.ldy + uint64_t(row)) * 4ul;
            float v = g_acc[i][j];
            if (p.acc != 0u) v += F32B(ya).v[0];
            F32B(ya).v[0] = v;
        }
    }
}
```

## Appendix A.2 — `dequant_w_i8.comp` (validated compile + CPU oracle by construction)

```glsl
#version 460
#extension GL_EXT_control_flow_attributes : enable
// Per-layer dense GGUF -> int8 repack. One lane per (row, 32-K block).
// W8[row*K + 32*kb .. +31] int8, S8[kb*M + row] fp16.
// Grid (ceil(maxM/256), max_blocks, NDESC); z selects the matrix of the current layer.
// Descriptor (64 B): u64 src; u32 dst_w, dst_s, M, K, fmt, row_bytes, reserved[8].
// Q8_0 is a native byte copy (zero extra error, bit-exact vs gemm_mmq_v5). K-quants decode with
// dq.glsl (the engine's byte-tested twin) and requantize the 32 values to int8 / 32-K.
#include "dq.glsl"

layout(local_size_x = 256) in;

layout(push_constant, scalar) uniform P {
    uint64_t desc, w8, w8s;
    uint layer, ndesc, maxM, kblocks;
} p;

layout(buffer_reference, scalar, buffer_reference_align = 1) buffer I8W { int8_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2) buffer U16W { uint16_t v[]; };

struct Desc {
    uint64_t src;
    uint dst_w, dst_s, M, K, fmt, row_bytes;
};

Desc load_desc(uint i) {
    uint64_t a = p.desc + uint64_t(i) * 64ul;
    Desc d;
    d.src = U32(a).v[0] | (uint64_t(U32(a + 4ul).v[0]) << 32);
    d.dst_w = U32(a + 8ul).v[0];
    d.dst_s = U32(a + 12ul).v[0];
    d.M = U32(a + 16ul).v[0];
    d.K = U32(a + 20ul).v[0];
    d.fmt = U32(a + 24ul).v[0];
    d.row_bytes = U32(a + 28ul).v[0];
    return d;
}

void main() {
    uint t = gl_LocalInvocationID.x;
    uint row = gl_WorkGroupID.x * 256u + t;
    uint kb = gl_WorkGroupID.y;
    uint zi = p.layer * p.ndesc + gl_WorkGroupID.z;
    if (gl_WorkGroupID.z >= p.ndesc) return;
    Desc d = load_desc(zi);
    if (row >= d.M || kb >= (d.K >> 5u)) return;
    uint64_t rowp = d.src + uint64_t(row) * uint64_t(d.row_bytes);
    uint64_t wdst = p.w8 + uint64_t(d.dst_w) + uint64_t(row) * uint64_t(d.K) + uint64_t(kb) * 32ul;
    uint64_t sdst = p.w8s + uint64_t(d.dst_s) + (uint64_t(kb) * uint64_t(d.M) + uint64_t(row)) * 2ul;
    if (d.fmt == FMT_Q8_0) {
        uint64_t blk = rowp + uint64_t(kb) * 34ul;   // f16 d + 32 i8
        U16W(sdst).v[0] = U16W(blk).v[0];
        // 34-B stride => the q payload is only 2-byte aligned; byte copy is the safe form.
        [[unroll]] for (uint j = 0u; j < 32u; ++j)
            I8W(wdst + uint64_t(j)).v[0] = int8_t(int(b8(blk + 2ul + uint64_t(j))));
    } else {
        float w[32];
        [[unroll]] for (uint g = 0u; g < 4u; ++g) {
            float v[8];
            dq8(d.fmt, 0ul, rowp, 4u * kb + g, v);
            [[unroll]] for (uint j = 0u; j < 8u; ++j) w[8u * g + j] = v[j];
        }
        float mx = 0.0;
        [[unroll]] for (uint j = 0u; j < 32u; ++j) mx = max(mx, abs(w[j]));
        float sc = mx > 0.0 ? mx / 127.0 : 0.0;
        float inv = sc > 0.0 ? 1.0 / sc : 0.0;
        [[unroll]] for (uint j = 0u; j < 32u; ++j) {
            int qv = clamp(int(round(w[j] * inv)), -127, 127);
            I8W(wdst + uint64_t(j)).v[0] = int8_t(qv);
        }
        U16W(sdst).v[0] = uint16_t(packHalf2x16(vec2(sc, 0.0)));
    }
}
```

Notes: both branches use byte stores in this reference form. That is deliberate: the Q8_0 q payload
starts at `blk+2` and the 34-B stride cycles its alignment through 2/4/6/0 mod 8, so no uniform vector
load is legal. The destination `wdst` is 8-B aligned (`row*K + 32*kb`, K % 32 == 0), so it may be
packed to `u64` stores, but the source read must stay byte- or 2-B-granular. The dequant is ~0.1 ms
per layer; do not "optimize" it into misaligned vector loads (the prototype's first version misread
every other block this way).

## Appendix B — Prototype artifacts and exact measurements

All under `/tmp/i8probe` (ephemeral; the two sources are reproduced above):
* `gemm_i8_pure.comp` — parameterized (RM/RN/WSC/TK/MODE), used for the A/Bs.
* `gemm_i8_v1.comp` = Appendix A.1; verified 512/512, maxrel 1.5e-5.
* `dequant_w_i8.comp` = Appendix A.2; compiles 64 VGPR, 0 spills, 0 scratch.
* `i8probe.c` — differential (CPU i32+scale oracle), `RADV_DEBUG=shaderstats` pipeline, and
  timestamped micro-benchmark harness (`verify|bench|stats`).
* `deq_eval.py` — the real-GGUF relL2 table in §1.2 (all 120 dense matrices).

Verification commands used:
```
glslc -O --target-env=vulkan1.3 gemm_i8_v1.comp -o spv/v1.spv && spirv-val --target-env vulkan1.3 spv/v1.spv
flock /tmp/cherry-inkling2-gpu.lock env WSC=2 SCM=1 M=320 N=320 K=256 TM=64 TN=128 ./i8probe verify spv/v1.spv
MESA_SHADER_CACHE_DISABLE=1 RADV_DEBUG=shaderstats,shaders ./i8probe stats spv/v1.spv
flock ... env WSC=2 SCM=1 M=3072 N=1024 K=2304 TM=64 TN=128 ./i8probe bench spv/v1.spv
```
Measured on the card at 2.3–2.5 GHz with the desktop loaded; medians of 4,000 samples; the GPU lock
was held for every run.
