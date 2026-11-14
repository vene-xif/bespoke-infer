# Hyper-connection weights: lossless packing (wtype 5, "hcpk13")

2026-11-14, forked session. Status: measured + designed + code paths verified against the tree at `6f225ab` + format verified bit-exact on all
298 HC tensors (numpy mirror); **engine change not implemented**. WORKPLAN: D.S.W0c.

## Why

HC runs twice per layer (attention and MoE sides) + the final mixer + the MTP layer's: every forward reads every HC
matrix once — **1.32 GB of f16 weights per forward**, comparable to the routed experts. The fused HC kernels run at
~70 % of bandwidth single-row (~10 µs for ~6.5 MB), so bytes are the lever. Today: HC ≈ 3.0 ms per round (Strata
≈ 4.2; ours already cheaper).

## Measurements (read-only, checkpoint `Qwen3.8-Flash-Next-exl3-3.18bpw_h6_ng8`)

- 398 HC tensors, **all F16**: `input_mix_weight_down` [320, 10240] ×100, `input_mix_weight_up` [10240, 320] ×100,
  `block_inject_weight` [4, 10240] ×98, `hc_norm` [10240] ×100 (1-D, not packed). 2-D total 1.32 GB.
- **All 659,374,080 HC values are exactly representable in bf16**: the model ships in bf16 and the EXL3 conversion
  stored these as f16, so the low 3 f16 mantissa bits are always 0 (verified exhaustively; 807k f16 subnormals, also
  exact in bf16). Information content ≤ 13 bits per value.
- In the bf16 domain (105M values, 7 layers): exponent entropy 2.90 bits; 84 exact zeros. Exponent spread within
  groups of 32: **every group ≤ 31** (4-bit offsets would need an exception path for 0.22 % of groups; groups of 8 /
  16 also need exceptions at 4 bits).
- **Format check (2026-11-14):** a numpy mirror of the packer and of the `load_w8` decode below, run over **all 298
  2-D HC tensors**: every tensor packs (no fallback: all values bf16-exact, all 32-group spreads ≤ 30) and decodes to
  the same f32 bits as the f16 original; size **82.81 %**.
- Ideal entropy-coded size: 1 + 7 + 2.9 ≈ 10.9 bits (68 %) — variable-length, not worth the GEMV complexity.

## Format: wtype 5, 13.25 bits per value (82.8 %), no exception path

For a tensor [out, in] with `in % 32 == 0`, N = out · in, as one byte buffer of four planes:

| Plane | Offset | Size | Content (element i = row · in + col) |
|---|---|---|---|
| S | 0 | N | `sign << 7 \| m7` (m7 = the 7 bf16 mantissa bits = f16 mantissa >> 3) |
| L | N | N / 2 | low 4 bits of the exponent offset; element i in nibble (i & 1) of byte i / 2 |
| H | 1.5 N | N / 8 | bit 4 of the offset; element i in bit (i & 7) of byte i / 8 |
| B | 1.625 N | N / 32 | per 32-group base = min bf16 exponent of the group's non-zero values (0 for an all-zero group) |

Offset = bf16 exponent − base (0..30); **offset 31 = ±0** (sign kept in S). The packer requires every group's spread
≤ 30 and every value exactly bf16-representable; any tensor that fails stays plain f16 (wtype 0) — no partial packing.
Total 53 N / 32 bytes (+1 pad byte if odd; `Dense.data` is `CudaSlice<u16>`). Alignment: N is a multiple of 32, so
S (8-byte loads at i = row · in + 8v), L (4-byte loads at N + i/2) and the byte planes are aligned.

**Exactness:** the decode returns the exact bf16 bits of the original f16 value, i.e. the same f32 that
`__half22float2` produces today (the value is representable in both) → every FMA sees identical inputs →
**bit-identical outputs** on every path. No KL run needed beyond the fingerprint gate.

## Code paths (verified, file:line at `6f225ab`)

Engine: `bespoke-infer/cores/vene-flashnext-cuda/engine`.

| Path | Where | Loads weights via | Change |
|---|---|---|---|
| Loader | `src/flashnext.rs` ~2017–2060 (dense insert; `BESPOKE_HC_Q8` int8 options live here) | — | pack HC 2-D tensors at load → `Dense { wtype: 5 }` |
| Decode fused HC, single row | `hc_down_inj` (`kernels/flashnext.cu` ~2839), `hc_up_mix` (~2872); host `gated_residual_fused` | `load_w8` | covered by the `load_w8` branch |
| Decode fused HC, verify rows | `hc_down_inj_rows` (~5508), `hc_up_mix_rows` (~5551), `*_rows2` (opt-in); host `gated_residual_rows_fused` (`src/flashnext.rs` ~1193–1260) | `load_w8` | covered |
| Unfused HC / MTP HC / final mixer | host `gemv()` (`src/flashnext.rs` ~2428): its `k.gemv_rows` handle is bound to the **`gemv_rows_v`** kernel (line ~1894), not the scalar `gemv_rows` | `load_w8` | covered (gemv requires in % 8 == 0: 10240 / 320 ✓) |
| Prefill, ≤ 8 rows | `dense_rows` → `gemv_t` (`src/prefill.rs` ~281) → `gemv_rows_vt*` | `load_w8` | covered |
| Prefill, > 8 rows | `dense_rows` (`src/prefill.rs` ~287: `ensure!(matches!(w.wtype, 0 \| 2 \| 3))`, then `w.wtype >= 2` selects the v2 branch) → `dense_gemm3` / `dense_gemm2` (raw f16 via MMA fragments); `hc_upmix` fused prefill kernel (`src/prefill.rs` ~362, requires wtype 0 \| 3, else falls back to `dense_rows`) | raw f16 | **decode to an f16 scratch** before the GEMM (below) |
| `ldw` (scalar loader) | `kernels/flashnext.cu:71` — norms, conv weights, 1-D | scalar f16 / bf16 | no HC 2-D tensor reaches it; add a `__trap()` for wtype 5 as a guard |

Callers of `load_w8` already pass the tensor's true `out` (the int8 / int4 types use `out · in` to find their scales),
so `N = out · in` inside `load_w8` is correct for wtype 5 (`block_inject_weight`: out = n_inj = 4 ✓; `hc_up_mix*`:
out = hc · h ✓ — check once in the harness).

## Implementation sketch

**1. Packer (Rust, at load; CPU, ~1–2 s for 1.32 GB with rayon).** In the loader, before the `BESPOKE_HC_Q8`
branches (an explicit `BESPOKE_HC_Q8` keeps priority):

```rust
/// HC f16 weights of bf16 origin → wtype 5 planes (S, L, H, B); None if any value is not exactly bf16 or a 32-group
/// spans more than 30 exponents (the tensor then stays f16).
fn pack_hc13(f16: &[u16], out: usize, inp: usize) -> Option<Vec<u16>> {
    let n = out * inp;
    if inp % 32 != 0 { return None; }
    let mut b = vec![0u8; n * 53 / 32 + 1];
    let (sp, lp, hp, bp) = (0, n, n + n / 2, n + n / 2 + n / 8);
    for g in 0..n / 32 {
        let mut bf = [0u16; 32];
        for k in 0..32 {
            let v = half::f16::from_bits(f16[g * 32 + k]).to_f32();
            let u = (v.to_bits() >> 16) as u16;
            if half::bf16::from_bits(u).to_f32().to_bits() != v.to_bits() { return None; }
            bf[k] = u;
        }
        let nz = |u: u16| u & 0x7fff != 0;
        let exps = bf.iter().filter(|&&u| nz(u)).map(|&u| ((u >> 7) & 0xff) as u32);
        let (lo, hi) = exps.fold((255, 0), |(l, h), e| (l.min(e), h.max(e)));
        let base = if lo == 255 { 0 } else { lo };
        if lo != 255 && hi - base > 30 { return None; }
        b[bp + g] = base as u8;
        for k in 0..32 {
            let (i, u) = (g * 32 + k, bf[k]);
            let off = if nz(u) { ((u >> 7) & 0xff) as u32 - base } else { 31 };
            b[sp + i] = (((u >> 8) & 0x80) | (u & 0x7f)) as u8;
            b[lp + i / 2] |= ((off & 15) as u8) << (4 * (i & 1));
            b[hp + i / 8] |= (((off >> 4) & 1) as u8) << (i & 7);
        }
    }
    Some(b.chunks(2).map(|c| u16::from_le_bytes([c[0], *c.get(1).unwrap_or(&0)])).collect())
}
```

Loader hook: `if hc_pack_on() && name.contains("hyper_connection") && shape.len() == 2 && wtype == 0 { if let
Some(w) = pack_hc13(&data, shape[0], shape[1]) { dense.insert(name, Dense { data: s.clone_htod(&w)?, wtype: 5, shape
}); continue; } }` with `hc_pack_on()` = `BESPOKE_HC_PACK != "0"` (default on once gated). Log the packed / fallback
count once.

**2. `load_w8` branch (`kernels/flashnext.cu` ~1062), first in the function:**

```cuda
if (wtype == 5)
{
    // HC f16 weights of bf16 origin, packed losslessly (cuda LOG L-1xx): S = sign<<7 | 7-bit mantissa, 5-bit exponent
    // offset (L low nibble + H bit) from a per-32 base, offset 31 = ±0. Same f32 as the f16 path, bit for bit.
    const uint8_t* b = (const uint8_t*) w;
    const size_t N = (size_t) out * in, i = (size_t) row * in + (size_t) v * 8;
    const uint2 s = *(const uint2*) (b + i);
    const uint32_t lo = *(const uint32_t*) (b + N + i / 2);
    const uint32_t hi = b[N + N / 2 + i / 8];
    const uint32_t base = b[N + N / 2 + N / 8 + i / 32];
    const uint8_t* sb = (const uint8_t*) &s;
#pragma unroll
    for (int k = 0; k < 8; ++k)
    {
        const uint32_t off = ((lo >> (4 * k)) & 15u) | (((hi >> k) & 1u) << 4), sm = sb[k];
        const uint32_t bits = ((sm & 0x80u) << 8) | (off == 31u ? 0u : ((base + off) << 7) | (sm & 0x7fu));
        o[k] = __uint_as_float(bits << 16);
    }
    return;
}
```

(Cost: 4 loads + ~6 integer ops per value vs 1 uint4 load + ½ cvt for f16; the HC kernels are memory-bound with idle
issue slots — confirm in the harness.) Guard in `ldw`: `if (wtype == 5) __trap();`.

**3. Prefill > 8 rows:** a decode kernel and a scratch copy per call (the GEMMs read raw f16 fragments):

```cuda
// One thread per 8 values: wtype 5 → f16 (exact: every value is f16-representable).
extern "C" __global__ void hcpk_to_f16(const void* __restrict__ w, uint4* __restrict__ out, int rows, int in)
{
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x, nv = (size_t) rows * in / 8;
    if (idx >= nv) return;
    int row = idx / (in / 8), v = idx % (in / 8);
    float f[8];
    load_w8(w, 5, row, in, rows, v, f);
    half2 h[4] = {__floats2half2_rn(f[0], f[1]), __floats2half2_rn(f[2], f[3]), __floats2half2_rn(f[4], f[5]), __floats2half2_rn(f[6], f[7])};
    out[idx] = *reinterpret_cast<uint4*>(h);
}
```

In `dense_rows` (`src/prefill.rs` ~281): after the `t <= 8` early return, if `w.wtype == 5` decode into
`tmp::<u16>(out · in)` and run the rest on a temporary `Dense { wtype: 0 }` view (refactor the body into
`dense_rows_w(&Dense, …)`). The `hc_upmix` branch already falls back to `dense_rows` for wtype ∉ {0, 3}. Cost: one
extra 6.5 MB write + read per HC matrix per prefill pass (~30 µs × ~200 per pass of thousands of tokens: < 0.5 %).
Alternatively key the decoded copy per layer for the whole pass.

**4. Not affected:** checkpoints / KV / prompt cache (dense weights are not exported); `hc_norm` (1-D) stays f16;
`BESPOKE_HC_Q8` (lossy int8, opt-in) unchanged and takes priority.

## Gates and measurement

1. Unit: decode(pack(x)) == x bit for bit for every HC tensor at load (debug env: compare `hcpk_to_f16` output with the
   source f16 for all 398 tensors once).
2. kd.sh greedy fingerprints identical (8k / 32k) + prefill md5 identical (bit-identical by construction).
3. nsys HC category per round (expect ≈ −17 % of ~3.0 ms ≈ **−0.3 … −0.5 ms per round**) and sampled `ks.sh` ms per
   token; VRAM −230 MB (≈ +110 expert-cache slots).
4. LOG entry, decisions.jsonl.

## Extensions (same wtype, after the gate)

- **Verified 2026-11-14:** `mlp.gate.weight` (router, [512, 2560] ×48 = 126 MB + MTP 2.6 MB), `ple.key_proj` (52 MB),
  `ple.value_proj` (13 MB), `linear_attn.in_proj_a/b` (18 MB), `shared_expert_gate` — all bf16-exact, all 32-group
  spreads ≤ 30 → the same packer / decode apply (WORKPLAN D.S.W0d). Check each consumer loads via `load_w8`.
- Multi-row HC kernels at single-row cost (verify rows: 15.7–16.5 µs vs ~10 µs single-row for the same bytes) — a
  separate kernel item (D.2 lesson: harness + ceilings first); composes with packing.
