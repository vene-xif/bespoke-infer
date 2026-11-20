//! CPU tier for GGUF experts (WORKPLAN G.S; Strata's `--pcie-frac` design: a miss computed on the CPU instead of
//! copied over PCIe). Weights read in place from the engine's pinned expert store ([gate rows][up rows][down rows]);
//! activations int8 per 32 values with an f32 scale (as the GPU's gq kernels); 32 weights at a time unpacked into
//! signed int8 in an AVX2 register (IQ4 codebooks by pshufb, IQ2_S / IQ3_XXS grids + sign masks, Q2_0 by bits) and
//! dotted by AVX-VNNI vpdpbusd (u8 × s8 via the sign trick). Types: IQ2_S, IQ3_XXS, IQ4_NL, IQ4_XS, Q2_0.

use crate::SpinPool;
use bespoke_sdk_weights::gguf_tables::{IQ2S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS, KVALUES_IQ4NL};
use std::arch::x86_64::*;

pub const T_IQ2_S: u32 = 22;
pub const T_IQ3_XXS: u32 = 18;
pub const T_IQ4_NL: u32 = 20;
pub const T_IQ4_XS: u32 = 23;
pub const T_Q2_0: u32 = 42;

pub fn supported(ty: u32) -> bool {
    matches!(ty, T_IQ2_S | T_IQ3_XXS | T_IQ4_NL | T_IQ4_XS | T_Q2_0)
}

/// One expert in the store: base address of [gate][up][down], types and row bytes.
#[derive(Clone, Copy)]
pub struct GgExp {
    pub base: *const u8,
    pub ty_gu: u32,
    pub ty_dn: u32,
    pub gu_rb: usize,
    pub dn_rb: usize,
    pub gate_bytes: usize,
}
unsafe impl Send for GgExp {}
unsafe impl Sync for GgExp {}

/// A unit of work: one expert over some of the post's input rows; outputs to slots `qs` (row-major h floats each).
pub struct Job {
    pub e: GgExp,
    pub rows: Vec<usize>,
    pub qs: Vec<usize>,
}


/// f16 at p → f32 (F16C).
#[inline]
#[target_feature(enable = "avx2,f16c")]
unsafe fn h16(p: *const u8) -> f32 {
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(u16::from_le_bytes([*p, *p.add(1)]) as i32)))
}

static G_IQ2S: [u64; 1024] = IQ2S_GRID;
static G_IQ3XXS: [u32; 256] = IQ3XXS_GRID;
static G_KV4: [i8; 16] = KVALUES_IQ4NL;

/// Biased unsigned IQ4_NL codebook (`KVALUES_IQ4NL[i] + 128`, values in `[1..241]`): lets `vpdpbusd` dot directly
/// against signed `x_i8` with zero `vpsignb` on weights or activations, correcting once per 32-block by `-128 * sum(x)`.
static G_KV4_U8: [u8; 16] = {
    let mut t = [0u8; 16];
    let mut i = 0;
    while i < 16 {
        t[i] = (KVALUES_IQ4NL[i] as i32 + 128) as u8;
        i += 1;
    }
    t
};

/// 16 KiB signed IQ3_XXS codebook `[sign_nibble * 256 + grid_byte]` -> 4 packed signed `i8` weights in `[-62, 62]`.
/// Collapses `vpgatherdd` + `vpgatherdq` into 1 `vpgatherdd` and eliminates per-row `vpsignb` when dotted against
/// unsigned `x_u8 = x_i8 + 128` (`2 * 255 * 62 = 31,620 <= 32,767`, zero `vpmaddubsw` saturation).
static SIGNED_IQ3XXS: [u32; 4096] = {
    let mut t = [0u32; 4096];
    let mut sn = 0usize;
    while sn < 16 {
        let mut g = 0usize;
        while g < 256 {
            let gw = IQ3XXS_GRID[g];
            let mut out = 0u32;
            let mut k = 0usize;
            while k < 4 {
                let mag = ((gw >> (8 * k)) & 0xff) as i32;
                let v = if ((sn >> k) & 1) != 0 { -mag } else { mag };
                out |= ((v as i8) as u8 as u32) << (8 * k);
                k += 1;
            }
            t[sn * 256 + g] = out;
            g += 1;
        }
        sn += 1;
    }
    t
};

/// 2 KiB sign table for IQ2_S: sign byte `s` -> 8 bytes of `0xFF` (bit set) / `0x01` (bit clear) for `vpsignb`.
static SIGNS_8: [u64; 256] = {
    let mut t = [0u64; 256];
    let mut s = 0usize;
    while s < 256 {
        let mut r = 0u64;
        let mut k = 0usize;
        while k < 8 {
            r |= (if ((s >> k) & 1) != 0 { 0xFFu64 } else { 0x01u64 }) << (8 * k);
            k += 1;
        }
        t[s] = r;
        s += 1;
    }
    t
};

/// u8 × s8 dot products accumulated into 8 i32 lanes (`vpdpbusd`, AVX-VNNI, VEX-encoded; by intrinsic: LLVM has no
/// equivalent pair to split it into).
#[inline]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn dpbusd_acc(acc: __m256i, u: __m256i, s: __m256i) -> __m256i {
    _mm256_dpbusd_avx_epi32(acc, u, s)
}

/// i16 × i16 pair products accumulated into 8 i32 lanes (`vpdpwssd`, AVX-VNNI, VEX-encoded) — by asm!, deliberately:
/// LLVM lowers the intrinsic to vpmaddwd + vpaddd (two port 0/1 uops instead of one, on the ports the dot products
/// are bound by) and then hoists the super-block's gathers ahead of the arithmetic with spills; GCC keeps Strata's
/// loop as written (measured: IQ3_XXS gate / up rows).
#[inline]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn dpwssd_acc(acc: __m256i, a: __m256i, b: __m256i) -> __m256i {
    let mut acc = acc;
    std::arch::asm!("{{vex}} vpdpwssd {acc}, {a}, {b}", acc = inout(ymm_reg) acc, a = in(ymm_reg) a, b = in(ymm_reg) b,
                    options(pure, nomem, nostack));
    acc
}

/// IQ2_S scale byte → the int16 scale vector of its 32-value half for maddubs pairs: lanes 0-7 = 2·(b & 15) + 1
/// (values 0-15), 8-15 = 2·(b >> 4) + 1 (Strata's ScaleVecs table: one load instead of a shift / set chain).
static S16_IQ2S: [[i16; 16]; 256] = {
    let mut t = [[0i16; 16]; 256];
    let mut b = 0;
    while b < 256 {
        let mut l = 0;
        while l < 8 {
            t[b][l] = (2 * (b & 15) + 1) as i16;
            t[b][l + 8] = (2 * (b >> 4) + 1) as i16;
            l += 1;
        }
        b += 1;
    }
    t
};

/// ksigns_iq2xs index (7 bits) → the vpsignb source of its 8 values: byte k = 0xFF where bit k of the sign byte is set,
/// else 0x01 (Strata's EvenSigns / ggml's keven_signs_q2xs).
static EVEN_SIGNS: [u64; 128] = {
    let mut t = [0u64; 128];
    let mut i = 0;
    while i < 128 {
        let s = KSIGNS_IQ2XS[i] as u64;
        let mut r = 0u64;
        let mut k = 0;
        while k < 8 {
            r |= (if (s >> k) & 1 == 1 { 0xFFu64 } else { 0x01u64 }) << (8 * k);
            k += 1;
        }
        t[i] = r;
        i += 1;
    }
    t
};

/// Four sign bytes (one per 8 values: s0 → values 0-7 … s3 → 24-31) → byte masks 0x00 / 0xFF for 32 values, by
/// broadcast + shuffle + bit test (no table lookups).
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn sign_mask32(s4: u32) -> __m256i {
    let v = _mm256_set1_epi32(s4 as i32);
    let sel = _mm256_set_epi64x(0x0303030303030303, 0x0202020202020202, 0x0101010101010101, 0x0000000000000000);
    let b = _mm256_shuffle_epi8(v, sel);
    let bits = _mm256_set1_epi64x(0x8040201008040201u64 as i64);
    _mm256_cmpeq_epi8(_mm256_and_si256(b, bits), bits)
}

#[inline]
unsafe fn rd32(p: *const u8) -> u32 {
    std::ptr::read_unaligned(p as *const u32)
}

/// 32 IQ4 nibbles (16 bytes: low nibbles = values 0-15, high = 16-31) → signed int8 codebook values.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn iq4_32(q: *const u8) -> __m256i {
    let raw = _mm_loadu_si128(q as *const __m128i);
    let m4 = _mm_set1_epi8(15);
    let tab = _mm_loadu_si128(G_KV4.as_ptr() as *const __m128i);
    let lo = _mm_shuffle_epi8(tab, _mm_and_si128(raw, m4));
    let hi = _mm_shuffle_epi8(tab, _mm_and_si128(_mm_srli_epi16(raw, 4), m4));
    _mm256_set_m128i(hi, lo)
}

/// Sub-block `ib` (32 values) of a 256-value super-block at `b` (IQ2_S / IQ3_XXS / IQ4_XS): unsigned magnitudes `u`,
/// a sign source `sg` (x · sign(sg) by vpsignb) and the integer scale per i16 lane of a maddubs result (lanes 0-7 =
/// values 0-15).
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn unpack_sb<const TY: u32, const G: bool>(b: *const u8, ib: usize, ones: __m256i) -> (__m256i, __m256i, __m256i) {
    let one = _mm256_set1_epi8(1);
    match TY {
        T_IQ2_S => {
            let qh = *b.add(66 + ib) as usize;
            let qs = b.add(2 + 4 * ib);
            let g0 = *G_IQ2S.get_unchecked(*qs as usize | ((qh << 8) & 0x300));
            let g1 = *G_IQ2S.get_unchecked(*qs.add(1) as usize | ((qh << 6) & 0x300));
            let g2 = *G_IQ2S.get_unchecked(*qs.add(2) as usize | ((qh << 4) & 0x300));
            let g3 = *G_IQ2S.get_unchecked(*qs.add(3) as usize | ((qh << 2) & 0x300));
            let u = _mm256_set_epi64x(g3 as i64, g2 as i64, g1 as i64, g0 as i64);
            let sg = _mm256_or_si256(sign_mask32(rd32(b.add(34 + 4 * ib))), one);
            (u, sg, _mm256_loadu_si256(S16_IQ2S.get_unchecked(*b.add(74 + ib) as usize).as_ptr() as *const __m256i))
        }
        T_IQ3_XXS if G => {
            // Strata's gathered decode (iq_avx2.cpp Fmt32<118>): the eight grid words by one vpgatherdd, the four
            // even-sign masks by one vpgatherdq — the same words in the same lanes as the scalar decode below
            let aux = rd32(b.add(66 + 4 * ib));
            let qs = b.add(2 + 8 * ib);
            // masked gathers with an opaque all-ones mask (`ones`, loaded once per row): the gather clobbers its mask,
            // and LLVM re-creates a constant one with vpcmpeqd (a port 0/1 uop, the ports the dot products need) before
            // every gather; from a register it is a vmovdqa, which the renamer eliminates (GCC's code for Strata)
            let z = _mm256_setzero_si256();
            let u = _mm256_mask_i32gather_epi32::<4>(z, G_IQ3XXS.as_ptr() as *const i32, _mm256_cvtepu8_epi32(_mm_loadl_epi64(qs as *const __m128i)), ones);
            let idx = _mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32(aux as i32), _mm_setr_epi32(0, 7, 14, 21)), _mm_set1_epi32(127));
            let sg = _mm256_mask_i32gather_epi64::<8>(z, EVEN_SIGNS.as_ptr() as *const i64, idx, ones);
            (u, sg, _mm256_set1_epi16(2 * (aux >> 28) as i16 + 1))
        }
        T_IQ3_XXS => {
            let aux = rd32(b.add(66 + 4 * ib));
            let qs = b.add(2 + 8 * ib);
            let g = |j: usize| *G_IQ3XXS.get_unchecked(*qs.add(j) as usize) as i32;
            let u = _mm256_set_epi32(g(7), g(6), g(5), g(4), g(3), g(2), g(1), g(0));
            let es = |j: u32| *EVEN_SIGNS.get_unchecked(((aux >> (7 * j)) & 127) as usize) as i64;
            let sg = _mm256_set_epi64x(es(3), es(2), es(1), es(0));
            (u, sg, _mm256_set1_epi16(2 * (aux >> 28) as i16 + 1))
        }
        T_IQ4_XS => {
            let shv = u16::from_le_bytes([*b.add(2), *b.add(3)]) as i32;
            let ls = ((*b.add(4 + ib / 2) as i32 >> (4 * (ib % 2))) & 15) | (((shv >> (2 * ib)) & 3) << 4);
            let w = iq4_32(b.add(8 + 16 * ib));
            (_mm256_sign_epi8(w, w), w, _mm256_set1_epi16((ls - 32) as i16))
        }
        _ => unreachable!(),
    }
}

/// (super-block bytes, scale factor) of the 256-value types: weight = d · factor · int scale · grid value.
fn sb_layout(ty: u32) -> (usize, f32) {
    match ty {
        T_IQ2_S => (82, 0.125),
        T_IQ3_XXS => (98, 0.25),
        T_IQ4_XS => (136, 1.0),
        _ => unreachable!(),
    }
}

/// Activation block size: 256 for the super-block types (Strata's CPU arithmetic: q8_K-like activations, integer sums
/// over the super-block; cuda L-138), 32 for IQ4_NL / Q2_0 (the down projections, K = 640).
pub fn qb_of(ty: u32) -> usize {
    match ty {
        T_IQ2_S | T_IQ3_XXS | T_IQ4_XS => 256,
        _ => 32,
    }
}

/// One quantized activation row: int8 values, one scale per qb values, i32 sums per 32 values (Q2_0's offset).
#[derive(Clone, Copy)]
pub struct XRow {
    pub q: *const i8,
    pub d: *const f32,
    pub s: *const i32,
}
unsafe impl Send for XRow {}
unsafe impl Sync for XRow {}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum_i(v: __m256i) -> i32 {
    let s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b01_00_11_10));
    let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b10_11_00_01));
    _mm_cvtsi128_si32(s)
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum_f(v: __m256) -> f32 {
    let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    _mm_cvtss_f32(s)
}

/// The 256-value super-block types, decode monomorphized per type (and gathered or not): no type dispatch or switch
/// read inside the row loop. Strata's arithmetic: per 32 values and row, maddubs(|w|, x · sign) → i16 pairs,
/// vpdpwssd with the int16 scale vector into i32 over the super-block (even / odd sub-blocks in two chains); one f32
/// FMA per super-block and row (x scale per 256).
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
unsafe fn dot_sb<const N: usize, const TY: u32, const G: bool>(row: *const u8, k: usize, x: &[XRow], acc: &mut [f32]) {
    let (bb, fac) = sb_layout(TY);
    let mut xq = [std::ptr::null::<i8>(); N];
    let mut xd = [std::ptr::null::<f32>(); N];
    for r in 0..N {
        xq[r] = x[r].q;
        xd[r] = x[r].d;
    }
    // Strata's row_dot shape: one 32-value sub-block decoded at a time and applied to every row; integer chains per
    // row (two for a lone row: its 8-step dpwssd chain is otherwise latency-bound), an f32 vector accumulator per row
    // (cvt + FMA per super-block), one horizontal sum per row at the end — not per super-block.
    const fn chains(n: usize) -> usize {
        if n == 1 { 2 } else { 1 }
    }
    let a = chains(N);
    let ones = std::hint::black_box(_mm256_set1_epi32(-1));
    let mut accf = [_mm256_setzero_ps(); N];
    let pfb = pf_bytes();
    for sbk in 0..k / 256 {
        let b = row.add(sbk * bb);
        if pfb > 0 {
            // Strata's rows_ahead: two lines a fixed distance ahead per block, spread over the row (not a burst per row)
            _mm_prefetch(b.add(pfb) as *const i8, _MM_HINT_T0);
            _mm_prefetch(b.add(pfb + 64) as *const i8, _MM_HINT_T0);
        }
        let mut is = [[_mm256_setzero_si256(); 2]; N];
        for ib in 0..8 {
            let (u, sg, sc) = unpack_sb::<TY, G>(b, ib, ones);
            for r in 0..N {
                let xv = _mm256_loadu_si256(xq[r].add(sbk * 256 + ib * 32) as *const __m256i);
                let p = _mm256_maddubs_epi16(u, _mm256_sign_epi8(xv, sg));
                let c = ib % a;
                is[r][c] = dpwssd_acc(is[r][c], p, sc);
            }
        }
        let d = h16(b) * fac;
        for r in 0..N {
            let i = if a == 2 { _mm256_add_epi32(is[r][0], is[r][1]) } else { is[r][0] };
            accf[r] = _mm256_fmadd_ps(_mm256_set1_ps(d * *xd[r].add(sbk)), _mm256_cvtepi32_ps(i), accf[r]);
        }
    }
    for r in 0..N {
        acc[r] += hsum_f(accf[r]);
    }
}

/// acc[r] += row · x_r for N rows; k values (the row's type sets the x layout, see qb_of).
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
unsafe fn dot_n<const N: usize>(ty: u32, row: *const u8, k: usize, x: &[XRow], acc: &mut [f32]) {
    match ty {
        T_IQ2_S => dot_sb::<N, T_IQ2_S, false>(row, k, x, acc),
        T_IQ3_XXS if iq_gather() => dot_sb::<N, T_IQ3_XXS, true>(row, k, x, acc),
        T_IQ3_XXS => dot_sb::<N, T_IQ3_XXS, false>(row, k, x, acc),
        T_IQ4_XS => dot_sb::<N, T_IQ4_XS, false>(row, k, x, acc),
        T_IQ4_NL => {
            // two blocks per step, two accumulator sets (one FMA chain per block was latency-bound)
            let tab = _mm_loadu_si128(G_KV4.as_ptr() as *const __m128i);
            let m4 = _mm_set1_epi8(15);
            let mut a = [_mm256_setzero_ps(); N];
            let mut a2 = [_mm256_setzero_ps(); N];
            let nb = k / 32;
            let mut blk = 0;
            let pfb = pf_bytes();
            while blk + 2 <= nb {
                let b = row.add(blk * 18);
                if pfb > 0 {
                    _mm_prefetch(b.add(pfb) as *const i8, _MM_HINT_T0);
                }
                let r0 = _mm_loadu_si128(b.add(2) as *const __m128i);
                let r1 = _mm_loadu_si128(b.add(20) as *const __m128i);
                let w0 = _mm256_set_m128i(_mm_shuffle_epi8(tab, _mm_and_si128(_mm_srli_epi16(r0, 4), m4)), _mm_shuffle_epi8(tab, _mm_and_si128(r0, m4)));
                let w1 = _mm256_set_m128i(_mm_shuffle_epi8(tab, _mm_and_si128(_mm_srli_epi16(r1, 4), m4)), _mm_shuffle_epi8(tab, _mm_and_si128(r1, m4)));
                let (wa0, wa1) = (_mm256_sign_epi8(w0, w0), _mm256_sign_epi8(w1, w1));
                let (d0, d1) = (h16(b), h16(b.add(18)));
                for r in 0..N {
                    let xp = x[r].q.add(blk * 32);
                    let p0 = dpbusd_acc(_mm256_setzero_si256(), wa0, _mm256_sign_epi8(_mm256_loadu_si256(xp as *const __m256i), w0));
                    let p1 = dpbusd_acc(_mm256_setzero_si256(), wa1, _mm256_sign_epi8(_mm256_loadu_si256(xp.add(32) as *const __m256i), w1));
                    a[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(d0 * *x[r].d.add(blk)), a[r]);
                    a2[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(d1 * *x[r].d.add(blk + 1)), a2[r]);
                }
                blk += 2;
            }
            if blk < nb {
                let b = row.add(blk * 18);
                let w = iq4_32(b.add(2));
                let wa = _mm256_sign_epi8(w, w);
                let d = h16(b);
                for r in 0..N {
                    let xv = _mm256_loadu_si256(x[r].q.add(blk * 32) as *const __m256i);
                    let p = dpbusd_acc(_mm256_setzero_si256(), wa, _mm256_sign_epi8(xv, w));
                    a[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(d * *x[r].d.add(blk)), a[r]);
                }
            }
            for r in 0..N {
                acc[r] += hsum_f(_mm256_add_ps(a[r], a2[r]));
            }
        }
        T_Q2_0 => {
            // value j of a 64-block at byte j/4, bits 2(j%4): each byte replicated to its four positions (pshufb), the
            // four 2-bit fields selected by position; weight q - 1 → dot = Σ q·x − Σ x (sums per 32 values)
            let rep_idx = _mm256_setr_epi8(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7);
            let pos = _mm256_set1_epi32(0xC030_0C03u32 as i32);
            let mul = _mm256_set1_epi32(0x0104_1040);   // per byte: 64 >> (2 · pos) as a multiplier, then >> 6
            let mut a = [_mm256_setzero_ps(); N];
            let mut corr = [0f32; N];
            for blk in 0..k / 64 {
                let b = row.add(blk * 18);
                let d = h16(b);
                for half in 0..2 {
                    let q8 = _mm_loadl_epi64(b.add(2 + 8 * half) as *const __m128i);
                    let v = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(q8), rep_idx);
                    // (v & field) moved to bits 6-7 by an unsigned multiply per byte (maddubs-free: 16-bit lanes)
                    let f = _mm256_and_si256(v, pos);
                    let lo = _mm256_mullo_epi16(_mm256_and_si256(f, _mm256_set1_epi16(0x00FF)), _mm256_and_si256(mul, _mm256_set1_epi16(0x00FF)));
                    let hi = _mm256_mullo_epi16(_mm256_srli_epi16(f, 8), _mm256_srli_epi16(mul, 8));
                    let w = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lo, 6), _mm256_set1_epi16(0x0003)),
                                            _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hi, 6), _mm256_set1_epi16(0x0003)), 8));
                    for r in 0..N {
                        let sb = blk * 2 + half;
                        let xv = _mm256_loadu_si256(x[r].q.add(sb * 32) as *const __m256i);
                        let p = dpbusd_acc(_mm256_setzero_si256(), w, xv);
                        let fsc = d * *x[r].d.add(sb);
                        a[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(fsc), a[r]);
                        corr[r] += fsc * *x[r].s.add(sb) as f32;
                    }
                }
            }
            for r in 0..N {
                acc[r] += hsum_f(a[r]) - corr[r];
            }
        }
        _ => unreachable!("gguf cpu tier: type {ty}"),
    }
}

/// acc[r] += row · x_r for x.len() ≤ 8 rows.
#[inline]
unsafe fn dot_rows(ty: u32, row: *const u8, k: usize, x: &[XRow], acc: &mut [f32]) {
    match x.len() {
        1 => dot_n::<1>(ty, row, k, x, acc),
        2 => dot_n::<2>(ty, row, k, x, acc),
        3 => dot_n::<3>(ty, row, k, x, acc),
        4 => dot_n::<4>(ty, row, k, x, acc),
        5 => dot_n::<5>(ty, row, k, x, acc),
        6 => dot_n::<6>(ty, row, k, x, acc),
        7 => dot_n::<7>(ty, row, k, x, acc),
        8 => dot_n::<8>(ty, row, k, x, acc),
        n => unreachable!("gguf cpu tier: {n} rows"),
    }
}

/// x [k] → int8 [k] (in `ty`'s layout), one scale per qb_of(ty) values (|x| max → 127), sums per 32 values. AVX2:
/// round to nearest even (cvtps2dq), packed as ggml's quantize_row_q8_0.
fn quantize(ty: u32, x: &[f32], q: &mut [i8], d: &mut [f32], s: &mut [i32]) {
    unsafe { quantize_avx2(ty, x, q, d, s) }
}

#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn quantize_avx2(ty: u32, x: &[f32], q: &mut [i8], d: &mut [f32], s: &mut [i32]) {
    let qb = qb_of(ty);
    let absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    let ones = _mm256_set1_epi8(1);
    for b in 0..x.len() / qb {
        let xs = x.as_ptr().add(b * qb);
        let mut m = _mm256_setzero_ps();
        for i in (0..qb).step_by(8) {
            m = _mm256_max_ps(m, _mm256_and_ps(_mm256_loadu_ps(xs.add(i)), absm));
        }
        let amax = hmax(m);
        let sc = amax / 127.0;
        let inv = _mm256_set1_ps(if sc > 0.0 { 1.0 / sc } else { 0.0 });
        d[b] = sc;
        let qo = q.as_mut_ptr().add(b * qb);
        for c in (0..qb).step_by(32) {
            let v = |i: usize| _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xs.add(c + 8 * i)), inv));
            let p = _mm256_packs_epi16(_mm256_packs_epi32(v(0), v(1)), _mm256_packs_epi32(v(2), v(3)));
            let p = _mm256_permutevar8x32_epi32(p, perm);
            _mm256_storeu_si256(qo.add(c) as *mut __m256i, p);
        }
    }
    for (i, o) in s.iter_mut().enumerate().take(x.len() / 32) {
        let v = _mm256_loadu_si256(q.as_ptr().add(32 * i) as *const __m256i);
        *o = hsum_i(dpbusd_acc(_mm256_setzero_si256(), ones, v));
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hmax(v: __m256) -> f32 {
    let s = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    let s = _mm_max_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_max_ss(s, _mm_shuffle_ps(s, s, 1));
    _mm_cvtss_f32(s)
}

/// Four horizontal sums at once: [Σa, Σb, Σc, Σd].
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum4(a: __m256, b: __m256, c: __m256, d: __m256) -> __m128 {
    let ab = _mm256_hadd_ps(a, b);
    let cd = _mm256_hadd_ps(c, d);
    let abcd = _mm256_hadd_ps(ab, cd);
    _mm_add_ps(_mm256_castps256_ps128(abcd), _mm256_extractf128_ps(abcd, 1))
}

/// Four consecutive IQ4_NL rows (row bytes rb) · one activation row (x per 32): y[0..4].
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
unsafe fn dot4_iq4nl(row: *const u8, rb: usize, k: usize, x: &XRow) -> __m128 {
    let tab = _mm_loadu_si128(G_KV4.as_ptr() as *const __m128i);
    let m4 = _mm_set1_epi8(15);
    let mut a = [_mm256_setzero_ps(); 4];
    for blk in 0..k / 32 {
        let xv = _mm256_loadu_si256(x.q.add(blk * 32) as *const __m256i);
        let dx = *x.d.add(blk);
        for (j, aj) in a.iter_mut().enumerate() {
            let b = row.add(j * rb + blk * 18);
            let r0 = _mm_loadu_si128(b.add(2) as *const __m128i);
            let w = _mm256_set_m128i(_mm_shuffle_epi8(tab, _mm_and_si128(_mm_srli_epi16(r0, 4), m4)), _mm_shuffle_epi8(tab, _mm_and_si128(r0, m4)));
            let p = dpbusd_acc(_mm256_setzero_si256(), _mm256_sign_epi8(w, w), _mm256_sign_epi8(xv, w));
            *aj = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(h16(b) * dx), *aj);
        }
    }
    hsum4(a[0], a[1], a[2], a[3])
}

/// Bench hook (cpu_gguf_bench hot mode): gate / up rows 0..nr of one expert for the given activation rows, the
/// kernels only (no pool, no SiLU, no allocation) — compute cost with the weights cache-resident.
pub fn bench_gu_rows(e: &GgExp, x: &[f32], h: usize, nr: usize, iters: usize) -> f64 {
    let t = x.len() / h;
    let qg = qb_of(e.ty_gu);
    let mut xq = vec![0i8; t * h];
    let mut xd = vec![0f32; t * h / qg];
    let mut xs = vec![0i32; t * h / 32];
    for r in 0..t {
        quantize(e.ty_gu, &x[r * h..(r + 1) * h], &mut xq[r * h..(r + 1) * h], &mut xd[r * h / qg..(r + 1) * h / qg],
                 &mut xs[r * h / 32..(r + 1) * h / 32]);
    }
    let xr: Vec<XRow> = (0..t).map(|r| unsafe { XRow { q: xq.as_ptr().add(r * h), d: xd.as_ptr().add(r * h / qg), s: xs.as_ptr().add(r * h / 32) } }).collect();
    let mut sink = 0f32;
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        for n in 0..nr {
            let mut g = [0f32; 8];
            let mut u = [0f32; 8];
            unsafe {
                dot_rows(e.ty_gu, e.base.add(n * e.gu_rb), h, &xr, &mut g[..t]);
                dot_rows(e.ty_gu, e.base.add(e.gate_bytes + n * e.gu_rb), h, &xr, &mut u[..t]);
            }
            sink += g[0] + u[t - 1];
        }
    }
    let ns = t0.elapsed().as_nanos() as f64 / iters as f64;
    std::hint::black_box(sink);
    ns
}

struct Raw<T>(*mut T);
unsafe impl<T> Send for Raw<T> {}
unsafe impl<T> Sync for Raw<T> {}

/// Gate / up rows per work unit (fine units: 80 per expert, so one or two experts still balance over 6 threads).
const GU_UNIT: usize = 8;

/// Every job's expert over its rows of x [t][h]: out[q][h] for each job's output slots. Two pool phases: gate / up
/// (work units of GU_UNIT rows of h), then down (each thread quantizes all of h for itself first: 640 values per row,
/// cheaper than a third barrier). All jobs of a post are one layer's (one type pair).
static SPIN_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// BESPOKE_CPU_FAST=0 (or BESPOKE_AB_FEATURE=oldcpu): fall back to the baseline CPU forward path.
fn fast_cpu() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("BESPOKE_CPU_FAST").as_deref() != Ok("0")) && !crate::ab_feature("oldcpu")
}

/// 64-byte aligned cache-line padded atomic to eliminate false sharing across worker cores.
#[repr(align(64))]
struct PadAtomicUsize(std::sync::atomic::AtomicUsize);
#[repr(align(64))]
struct PadAtomicBool(std::sync::atomic::AtomicBool);

/// 64-byte aligned reusable buffer (avoids per-post heap allocations and guarantees AVX2 loads never cross lines).
struct AlignedVec<T: Copy> {
    ptr: *mut T,
    cap: usize,
}
impl<T: Copy> AlignedVec<T> {
    fn new() -> Self {
        Self { ptr: std::ptr::null_mut(), cap: 0 }
    }
    fn ensure(&mut self, len: usize) -> &mut [T] {
        if len > self.cap {
            let new_cap = len.next_power_of_two().max(64);
            let align = 64usize.max(std::mem::align_of::<T>());
            let new_layout = std::alloc::Layout::from_size_align(new_cap * std::mem::size_of::<T>(), align).unwrap();
            let new_ptr = unsafe { std::alloc::alloc_zeroed(new_layout) as *mut T };
            assert!(!new_ptr.is_null(), "AlignedVec alloc failed");
            if !self.ptr.is_null() {
                let old_layout = std::alloc::Layout::from_size_align(self.cap * std::mem::size_of::<T>(), align).unwrap();
                unsafe { std::alloc::dealloc(self.ptr as *mut u8, old_layout) };
            }
            self.ptr = new_ptr;
            self.cap = new_cap;
        }
        unsafe { std::slice::from_raw_parts_mut(self.ptr, len) }
    }
}
impl<T: Copy> Drop for AlignedVec<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            let align = 64usize.max(std::mem::align_of::<T>());
            let layout = std::alloc::Layout::from_size_align(self.cap * std::mem::size_of::<T>(), align).unwrap();
            unsafe { std::alloc::dealloc(self.ptr as *mut u8, layout) };
        }
    }
}

struct CpuScratch {
    xq: AlignedVec<i8>,
    xu: AlignedVec<u8>,
    xd: AlignedVec<f32>,
    xs: AlignedVec<i32>,
    hb: AlignedVec<f32>,
    hq: AlignedVec<i8>,
    hd: AlignedVec<f32>,
    hs: AlignedVec<i32>,
    starts: Vec<usize>,
    xr: Vec<XRowFast>,
    hr: Vec<XRow>,
    done: Vec<PadAtomicUsize>,
    ready: Vec<PadAtomicBool>,
    gu_ctr: Vec<PadAtomicUsize>,
    dn_ctr: Vec<PadAtomicUsize>,
}
impl CpuScratch {
    fn new() -> Self {
        Self {
            xq: AlignedVec::new(),
            xu: AlignedVec::new(),
            xd: AlignedVec::new(),
            xs: AlignedVec::new(),
            hb: AlignedVec::new(),
            hq: AlignedVec::new(),
            hd: AlignedVec::new(),
            hs: AlignedVec::new(),
            starts: Vec::with_capacity(16),
            xr: Vec::with_capacity(64),
            hr: Vec::with_capacity(64),
            done: Vec::new(),
            ready: Vec::new(),
            gu_ctr: Vec::new(),
            dn_ctr: Vec::new(),
        }
    }
}

thread_local! {
    static CPU_SCRATCH: std::cell::RefCell<CpuScratch> = std::cell::RefCell::new(CpuScratch::new());
}

#[derive(Clone, Copy)]
struct XRowFast {
    q: *const i8,
    u: *const u8, // q ^ 0x80 == (q as i32 + 128) as u8
    d: *const f32,
}
unsafe impl Send for XRowFast {}
unsafe impl Sync for XRowFast {}

/// Fast 8-wide AVX2 FMA `silu(g) * u = g / (1 + exp(-g)) * u` (Cephes degree-5 range-reduced polynomial, <5e-7 rel err).
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_silu_mul_8(g: __m256, u: __m256) -> __m256 {
    let x = _mm256_max_ps(_mm256_min_ps(_mm256_sub_ps(_mm256_setzero_ps(), g), _mm256_set1_ps(88.3762626647949f32)),
                          _mm256_set1_ps(-88.3762626647949f32));
    let log2e = _mm256_set1_ps(1.44269504088896341f32);
    let n = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    // Cody-Waite range reduction: r = x - n * ln(2)
    let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f32), x);
    let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f32), r);
    // Degree-5 minimax polynomial for exp(r) on [-ln2/2, ln2/2]
    let mut p = _mm256_set1_ps(1.9875691500e-4f32);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f32));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f32));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f32));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f32));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f32));
    let r2 = _mm256_mul_ps(r, r);
    let poly = _mm256_fmadd_ps(p, r2, _mm256_add_ps(r, _mm256_set1_ps(1.0f32)));
    // Scale by 2^n via IEEE-754 exponent bits
    let ni = _mm256_cvtps_epi32(n);
    let pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(ni, _mm256_set1_epi32(127)), 23));
    let exp_neg_g = _mm256_mul_ps(poly, pow2n);
    let denom = _mm256_add_ps(_mm256_set1_ps(1.0f32), exp_neg_g);
    _mm256_mul_ps(_mm256_div_ps(g, denom), u)
}

/// Single-pass AVX2 quantization: computes `q` (`i8`), optionally `xu = q ^ 0x80` (`u8 = q + 128`), and optionally
/// per-32 sums `s` in-register (zero second load pass over `q`).
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn quantize_fast_avx2<const NEED_XU: bool, const NEED_SUM: bool>(
    ty: u32, x: &[f32], q: &mut [i8], xu: &mut [u8], d: &mut [f32], s: &mut [i32],
) {
    let qb = qb_of(ty);
    let absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    let xor80 = _mm256_set1_epi8(0x80u8 as i8);
    let ones = _mm256_set1_epi8(1);
    for b in 0..x.len() / qb {
        let xs = x.as_ptr().add(b * qb);
        let mut m = _mm256_setzero_ps();
        for i in (0..qb).step_by(8) {
            m = _mm256_max_ps(m, _mm256_and_ps(_mm256_loadu_ps(xs.add(i)), absm));
        }
        let amax = hmax(m);
        let sc = amax / 127.0;
        let inv = _mm256_set1_ps(if sc > 0.0 { 1.0 / sc } else { 0.0 });
        d[b] = sc;
        let qo = q.as_mut_ptr().add(b * qb);
        let uo = if NEED_XU { xu.as_mut_ptr().add(b * qb) } else { std::ptr::null_mut() };
        for c in (0..qb).step_by(32) {
            let v = |i: usize| _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xs.add(c + 8 * i)), inv));
            let p = _mm256_packs_epi16(_mm256_packs_epi32(v(0), v(1)), _mm256_packs_epi32(v(2), v(3)));
            let p = _mm256_permutevar8x32_epi32(p, perm);
            _mm256_storeu_si256(qo.add(c) as *mut __m256i, p);
            if NEED_XU {
                _mm256_storeu_si256(uo.add(c) as *mut __m256i, _mm256_xor_si256(p, xor80));
            }
            if NEED_SUM {
                *s.get_unchecked_mut((b * qb + c) / 32) = hsum_i(dpbusd_acc(_mm256_setzero_si256(), ones, p));
            }
        }
    }
}

/// 256-bit IQ4_NL nibble unpack into biased unsigned `u8` (`KVALUES_IQ4NL + 128` in `[1..241]`): 1 `vpand` + 1 `vpshufb`.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn iq4_32_u8(q: *const u8, tab_u8: __m256i, m4: __m256i) -> __m256i {
    let raw = _mm_loadu_si128(q as *const __m128i);
    let hi = _mm_srli_epi16(raw, 4);
    let nibs = _mm256_and_si256(_mm256_set_m128i(hi, raw), m4);
    _mm256_shuffle_epi8(tab_u8, nibs)
}

/// 256-bit IQ4_XS nibble unpack into signed `i8` (`KVALUES_IQ4NL`): 1 `vpand` + 1 `vpshufb`.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn iq4_32_fast(q: *const u8, tab_s8: __m256i, m4: __m256i) -> __m256i {
    let raw = _mm_loadu_si128(q as *const __m128i);
    let hi = _mm_srli_epi16(raw, 4);
    let nibs = _mm256_and_si256(_mm256_set_m128i(hi, raw), m4);
    _mm256_shuffle_epi8(tab_s8, nibs)
}

/// Unpack 32 signed IQ3_XXS weights via 1 `vpgatherdd` into the 16 KiB `SIGNED_IQ3XXS` table (zero `vpgatherdq`).
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn unpack_iq3xxs_signed(b: *const u8, ib: usize, ones: __m256i) -> (__m256i, __m256i) {
    let aux = rd32(b.add(66 + 4 * ib));
    let qs = b.add(2 + 8 * ib);
    let g8 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(qs as *const __m128i));
    let s0 = *KSIGNS_IQ2XS.get_unchecked((aux & 127) as usize) as u32;
    let s1 = *KSIGNS_IQ2XS.get_unchecked(((aux >> 7) & 127) as usize) as u32;
    let s2 = *KSIGNS_IQ2XS.get_unchecked(((aux >> 14) & 127) as usize) as u32;
    let s3 = *KSIGNS_IQ2XS.get_unchecked(((aux >> 21) & 127) as usize) as u32;
    let sg4 = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    let sh = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    let sn = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(sg4 as i32), sh), _mm256_set1_epi32(15));
    let idx = _mm256_or_si256(g8, _mm256_slli_epi32(sn, 8));
    let w_s8 = _mm256_mask_i32gather_epi32::<4>(_mm256_setzero_si256(), SIGNED_IQ3XXS.as_ptr() as *const i32, idx, ones);
    (w_s8, _mm256_set1_epi16(2 * (aux >> 28) as i16 + 1))
}

/// Unpack 32 IQ2_S weights using `SIGNS_8` gather (offloads port 5 from `sign_mask32`).
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn unpack_iq2s_fast(b: *const u8, ib: usize, ones: __m256i) -> (__m256i, __m256i, __m256i) {
    let qh = *b.add(66 + ib) as usize;
    let qs = b.add(2 + 4 * ib);
    let g0 = *G_IQ2S.get_unchecked(*qs as usize | ((qh << 8) & 0x300));
    let g1 = *G_IQ2S.get_unchecked(*qs.add(1) as usize | ((qh << 6) & 0x300));
    let g2 = *G_IQ2S.get_unchecked(*qs.add(2) as usize | ((qh << 4) & 0x300));
    let g3 = *G_IQ2S.get_unchecked(*qs.add(3) as usize | ((qh << 2) & 0x300));
    let u = _mm256_set_epi64x(g3 as i64, g2 as i64, g1 as i64, g0 as i64);
    let sidx = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(rd32(b.add(34 + 4 * ib)) as i32));
    let sg = _mm256_mask_i32gather_epi64::<8>(_mm256_setzero_si256(), SIGNS_8.as_ptr() as *const i64, sidx, ones);
    let sc = _mm256_loadu_si256(S16_IQ2S.get_unchecked(*b.add(74 + ib) as usize).as_ptr() as *const __m256i);
    (u, sg, sc)
}

/// 2 weight rows (`r0`, `r1`) × `N` activation rows for super-block types (halves L1d `x` loads competing with gathers).
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
unsafe fn dot2_sb_fast<const N: usize, const TY: u32>(
    row0: *const u8, row1: *const u8, k: usize, xr: &[XRowFast], pfb: usize, out0: &mut [f32; N], out1: &mut [f32; N],
) {
    let (bb, fac) = sb_layout(TY);
    let ones = std::hint::black_box(_mm256_set1_epi32(-1));
    let u128 = _mm256_set1_epi8(128u8 as i8);
    let tab_s8 = _mm256_broadcastsi128_si256(_mm_loadu_si128(G_KV4.as_ptr() as *const __m128i));
    let m4 = _mm256_set1_epi8(15);
    let mut a0 = [_mm256_setzero_ps(); N];
    let mut a1 = [_mm256_setzero_ps(); N];
    for sbk in 0..k / 256 {
        let b0 = row0.add(sbk * bb);
        let b1 = row1.add(sbk * bb);
        if pfb > 0 {
            _mm_prefetch(b0.add(pfb) as *const i8, _MM_HINT_T0);
            _mm_prefetch(b0.add(pfb + 64) as *const i8, _MM_HINT_T0);
            _mm_prefetch(b1.add(pfb) as *const i8, _MM_HINT_T0);
            _mm_prefetch(b1.add(pfb + 64) as *const i8, _MM_HINT_T0);
        }
        let mut i0 = [_mm256_setzero_si256(); N];
        let mut i1 = [_mm256_setzero_si256(); N];
        let mut c0 = _mm256_setzero_si256();
        let mut c1 = _mm256_setzero_si256();
        for ib in 0..8 {
            if TY == T_IQ3_XXS {
                let (w0, sc0) = unpack_iq3xxs_signed(b0, ib, ones);
                let (w1, sc1) = unpack_iq3xxs_signed(b1, ib, ones);
                c0 = dpwssd_acc(c0, _mm256_maddubs_epi16(u128, w0), sc0);
                c1 = dpwssd_acc(c1, _mm256_maddubs_epi16(u128, w1), sc1);
                for r in 0..N {
                    let xv = _mm256_loadu_si256(xr.get_unchecked(r).u.add(sbk * 256 + ib * 32) as *const __m256i);
                    i0[r] = dpwssd_acc(i0[r], _mm256_maddubs_epi16(xv, w0), sc0);
                    i1[r] = dpwssd_acc(i1[r], _mm256_maddubs_epi16(xv, w1), sc1);
                }
            } else if TY == T_IQ2_S {
                let (u0, sg0, sc0) = unpack_iq2s_fast(b0, ib, ones);
                let (u1, sg1, sc1) = unpack_iq2s_fast(b1, ib, ones);
                if N >= 2 {
                    let w0 = _mm256_sign_epi8(u0, sg0);
                    let w1 = _mm256_sign_epi8(u1, sg1);
                    c0 = dpwssd_acc(c0, _mm256_maddubs_epi16(u128, w0), sc0);
                    c1 = dpwssd_acc(c1, _mm256_maddubs_epi16(u128, w1), sc1);
                    for r in 0..N {
                        let xv = _mm256_loadu_si256(xr.get_unchecked(r).u.add(sbk * 256 + ib * 32) as *const __m256i);
                        i0[r] = dpwssd_acc(i0[r], _mm256_maddubs_epi16(xv, w0), sc0);
                        i1[r] = dpwssd_acc(i1[r], _mm256_maddubs_epi16(xv, w1), sc1);
                    }
                } else {
                    let xv = _mm256_loadu_si256(xr.get_unchecked(0).q.add(sbk * 256 + ib * 32) as *const __m256i);
                    i0[0] = dpwssd_acc(i0[0], _mm256_maddubs_epi16(u0, _mm256_sign_epi8(xv, sg0)), sc0);
                    i1[0] = dpwssd_acc(i1[0], _mm256_maddubs_epi16(u1, _mm256_sign_epi8(xv, sg1)), sc1);
                }
            } else {
                // T_IQ4_XS
                let shv0 = u16::from_le_bytes([*b0.add(2), *b0.add(3)]) as i32;
                let ls0 = ((*b0.add(4 + ib / 2) as i32 >> (4 * (ib % 2))) & 15) | (((shv0 >> (2 * ib)) & 3) << 4);
                let w0 = iq4_32_fast(b0.add(8 + 16 * ib), tab_s8, m4);
                let wa0 = _mm256_sign_epi8(w0, w0);
                let sc0 = _mm256_set1_epi16((ls0 - 32) as i16);
                let shv1 = u16::from_le_bytes([*b1.add(2), *b1.add(3)]) as i32;
                let ls1 = ((*b1.add(4 + ib / 2) as i32 >> (4 * (ib % 2))) & 15) | (((shv1 >> (2 * ib)) & 3) << 4);
                let w1 = iq4_32_fast(b1.add(8 + 16 * ib), tab_s8, m4);
                let wa1 = _mm256_sign_epi8(w1, w1);
                let sc1 = _mm256_set1_epi16((ls1 - 32) as i16);
                for r in 0..N {
                    let xv = _mm256_loadu_si256(xr.get_unchecked(r).q.add(sbk * 256 + ib * 32) as *const __m256i);
                    i0[r] = dpwssd_acc(i0[r], _mm256_maddubs_epi16(wa0, _mm256_sign_epi8(xv, w0)), sc0);
                    i1[r] = dpwssd_acc(i1[r], _mm256_maddubs_epi16(wa1, _mm256_sign_epi8(xv, w1)), sc1);
                }
            }
        }
        let d0 = h16(b0) * fac;
        let d1 = h16(b1) * fac;
        let use_corr = TY == T_IQ3_XXS || (TY == T_IQ2_S && N >= 2);
        for r in 0..N {
            let xd = *xr.get_unchecked(r).d.add(sbk);
            let v0 = if use_corr { _mm256_sub_epi32(i0[r], c0) } else { i0[r] };
            let v1 = if use_corr { _mm256_sub_epi32(i1[r], c1) } else { i1[r] };
            a0[r] = _mm256_fmadd_ps(_mm256_set1_ps(d0 * xd), _mm256_cvtepi32_ps(v0), a0[r]);
            a1[r] = _mm256_fmadd_ps(_mm256_set1_ps(d1 * xd), _mm256_cvtepi32_ps(v1), a1[r]);
        }
    }
    for r in 0..N {
        out0[r] = hsum_f(a0[r]);
        out1[r] = hsum_f(a1[r]);
    }
}

/// 1-row IQ4_NL dot over `N` activation rows via biased unsigned `G_KV4_U8` (2 blocks/step, dual FMA chains,
/// 256-bit `vpshufb`, ZERO `vpsignb`, ZERO YMM spills for N <= 4, prefetch every 2 blocks = 36 B).
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
unsafe fn dot1_iq4nl_u8<const N: usize>(row: *const u8, k: usize, xr: &[XRow], pfb: usize, out: &mut [f32; N]) {
    let tab_u8 = _mm256_broadcastsi128_si256(_mm_loadu_si128(G_KV4_U8.as_ptr() as *const __m128i));
    let m4 = _mm256_set1_epi8(15);
    let mut a = [_mm256_setzero_ps(); N];
    let mut a2 = [_mm256_setzero_ps(); N];
    let mut corr = [0f32; N];
    let nb = k / 32;
    let mut blk = 0;
    while blk + 2 <= nb {
        let b = row.add(blk * 18);
        if pfb > 0 {
            _mm_prefetch(b.add(pfb) as *const i8, _MM_HINT_T0);
        }
        let w0 = iq4_32_u8(b.add(2), tab_u8, m4);
        let w1 = iq4_32_u8(b.add(20), tab_u8, m4);
        let (d0, d1) = (h16(b), h16(b.add(18)));
        for r in 0..N {
            let xp = xr.get_unchecked(r).q.add(blk * 32);
            let xv0 = _mm256_loadu_si256(xp as *const __m256i);
            let xv1 = _mm256_loadu_si256(xp.add(32) as *const __m256i);
            let p0 = dpbusd_acc(_mm256_setzero_si256(), w0, xv0);
            let p1 = dpbusd_acc(_mm256_setzero_si256(), w1, xv1);
            let f0 = d0 * *xr.get_unchecked(r).d.add(blk);
            let f1 = d1 * *xr.get_unchecked(r).d.add(blk + 1);
            a[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(f0), a[r]);
            a2[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(f1), a2[r]);
            corr[r] += f0 * (*xr.get_unchecked(r).s.add(blk) as f32) + f1 * (*xr.get_unchecked(r).s.add(blk + 1) as f32);
        }
        blk += 2;
    }
    if blk < nb {
        let b = row.add(blk * 18);
        let w = iq4_32_u8(b.add(2), tab_u8, m4);
        let d = h16(b);
        for r in 0..N {
            let xv = _mm256_loadu_si256(xr.get_unchecked(r).q.add(blk * 32) as *const __m256i);
            let p = dpbusd_acc(_mm256_setzero_si256(), w, xv);
            let f = d * *xr.get_unchecked(r).d.add(blk);
            a[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(f), a[r]);
            corr[r] += f * (*xr.get_unchecked(r).s.add(blk) as f32);
        }
    }
    for r in 0..N {
        out[r] = hsum_f(_mm256_add_ps(a[r], a2[r])) - 128.0f32 * corr[r];
    }
}

/// 2-row L1-resident super-block dot for `N == 1` ONLY (10 YMM total -> zero spills; uses the 2 KB L1d-resident
/// `G_IQ3XXS` + `EVEN_SIGNS`, reading `xv` once for both rows to hide gather latency).
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
unsafe fn dot2_sb_n1<const TY: u32, const G: bool>(
    row0: *const u8, row1: *const u8, k: usize, x: &XRow, pfb: usize,
) -> (f32, f32) {
    let (bb, fac) = sb_layout(TY);
    let ones = std::hint::black_box(_mm256_set1_epi32(-1));
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    for sbk in 0..k / 256 {
        let b0 = row0.add(sbk * bb);
        let b1 = row1.add(sbk * bb);
        if pfb > 0 {
            _mm_prefetch(b0.add(pfb) as *const i8, _MM_HINT_T0);
            _mm_prefetch(b0.add(pfb + 64) as *const i8, _MM_HINT_T0);
            _mm_prefetch(b1.add(pfb) as *const i8, _MM_HINT_T0);
            _mm_prefetch(b1.add(pfb + 64) as *const i8, _MM_HINT_T0);
        }
        let mut i0 = _mm256_setzero_si256();
        let mut i1 = _mm256_setzero_si256();
        for ib in 0..8 {
            let xv = _mm256_loadu_si256(x.q.add(sbk * 256 + ib * 32) as *const __m256i);
            let (u0, sg0, sc0) = unpack_sb::<TY, G>(b0, ib, ones);
            let p0 = _mm256_maddubs_epi16(u0, _mm256_sign_epi8(xv, sg0));
            i0 = dpwssd_acc(i0, p0, sc0);
            let (u1, sg1, sc1) = unpack_sb::<TY, G>(b1, ib, ones);
            let p1 = _mm256_maddubs_epi16(u1, _mm256_sign_epi8(xv, sg1));
            i1 = dpwssd_acc(i1, p1, sc1);
        }
        let xd = *x.d.add(sbk) * fac;
        a0 = _mm256_fmadd_ps(_mm256_set1_ps(h16(b0) * xd), _mm256_cvtepi32_ps(i0), a0);
        a1 = _mm256_fmadd_ps(_mm256_set1_ps(h16(b1) * xd), _mm256_cvtepi32_ps(i1), a1);
    }
    (hsum_f(a0), hsum_f(a1))
}

fn gu_mode() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("BESPOKE_CPU_GU_MODE").ok().and_then(|v| v.parse().ok()).unwrap_or(1))
}

fn dn_mode() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("BESPOKE_CPU_DN_MODE").ok().and_then(|v| v.parse().ok()).unwrap_or(1))
}

/// Monomorphized `#[target_feature]` gate/up chunk: zero out-of-line calls, zero `vzeroupper`, L1d-resident 2 KB
/// tables (no 16 KB L1 thrash, no YMM register spills).
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
unsafe fn gu_chunk_fast<const N: usize, const TY: u32>(
    e: &GgExp, h: usize, inter: usize, s0: usize, n0: usize, n1: usize, xr: &[XRowFast], hp: *mut f32, pfb: usize,
) {
    let cnt = n1 - n0; // multiple of GU_UNIT=8, <= 64
    let mut xplain = [XRow { q: std::ptr::null(), d: std::ptr::null(), s: std::ptr::null() }; N];
    for r in 0..N {
        xplain[r] = XRow { q: xr[r].q, d: xr[r].d, s: std::ptr::null() };
    }
    let up_base = e.base.add(e.gate_bytes);
    let mode = gu_mode();
    let gath = TY == T_IQ3_XXS && iq_gather();
    if mode == 0 {
        // Interleaved gate[j], up[j] — exact baseline order, monomorphized in-line
        let mut g = [0f32; N];
        let mut u = [0f32; N];
        for j in 0..cnt {
            g = [0f32; N];
            u = [0f32; N];
            if gath {
                dot_sb::<N, T_IQ3_XXS, true>(e.base.add((n0 + j) * e.gu_rb), h, &xplain, &mut g);
                dot_sb::<N, T_IQ3_XXS, true>(up_base.add((n0 + j) * e.gu_rb), h, &xplain, &mut u);
            } else {
                dot_sb::<N, TY, false>(e.base.add((n0 + j) * e.gu_rb), h, &xplain, &mut g);
                dot_sb::<N, TY, false>(up_base.add((n0 + j) * e.gu_rb), h, &xplain, &mut u);
            }
            for r in 0..N {
                let gv = g[r];
                *hp.add((s0 + r) * inter + n0 + j) = gv / (1.0 + (-gv).exp()) * u[r];
            }
        }
        return;
    }
    let mut gb = [[0f32; 64]; N];
    let mut ub = [[0f32; 64]; N];
    if mode == 2 && N == 1 {
        let mut j = 0;
        while j + 2 <= cnt {
            let (o0, o1) = if gath {
                dot2_sb_n1::<T_IQ3_XXS, true>(e.base.add((n0 + j) * e.gu_rb), e.base.add((n0 + j + 1) * e.gu_rb), h, &xplain[0], pfb)
            } else {
                dot2_sb_n1::<TY, false>(e.base.add((n0 + j) * e.gu_rb), e.base.add((n0 + j + 1) * e.gu_rb), h, &xplain[0], pfb)
            };
            gb[0][j] = o0;
            gb[0][j + 1] = o1;
            j += 2;
        }
        j = 0;
        while j + 2 <= cnt {
            let (o0, o1) = if gath {
                dot2_sb_n1::<T_IQ3_XXS, true>(up_base.add((n0 + j) * e.gu_rb), up_base.add((n0 + j + 1) * e.gu_rb), h, &xplain[0], pfb)
            } else {
                dot2_sb_n1::<TY, false>(up_base.add((n0 + j) * e.gu_rb), up_base.add((n0 + j + 1) * e.gu_rb), h, &xplain[0], pfb)
            };
            ub[0][j] = o0;
            ub[0][j + 1] = o1;
            j += 2;
        }
    } else {
        for j in 0..cnt {
            let mut o = [0f32; N];
            if gath {
                dot_sb::<N, T_IQ3_XXS, true>(e.base.add((n0 + j) * e.gu_rb), h, &xplain, &mut o);
            } else {
                dot_sb::<N, TY, false>(e.base.add((n0 + j) * e.gu_rb), h, &xplain, &mut o);
            }
            for r in 0..N {
                gb[r][j] = o[r];
            }
        }
        for j in 0..cnt {
            let mut o = [0f32; N];
            if gath {
                dot_sb::<N, T_IQ3_XXS, true>(up_base.add((n0 + j) * e.gu_rb), h, &xplain, &mut o);
            } else {
                dot_sb::<N, TY, false>(up_base.add((n0 + j) * e.gu_rb), h, &xplain, &mut o);
            }
            for r in 0..N {
                ub[r][j] = o[r];
            }
        }
    }
    for r in 0..N {
        let dst = hp.add((s0 + r) * inter + n0);
        let mut i = 0;
        while i + 8 <= cnt {
            let gv = _mm256_loadu_ps(gb[r].as_ptr().add(i));
            let uv = _mm256_loadu_ps(ub[r].as_ptr().add(i));
            _mm256_storeu_ps(dst.add(i), avx2_silu_mul_8(gv, uv));
            i += 8;
        }
    }
}

/// Four consecutive IQ4_NL rows × 1 activation row via biased unsigned `G_KV4_U8` (zero `vpsignb`, 256-bit `vpshufb`,
/// per-2-block prefetch).
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
unsafe fn dot4_iq4nl_u8(row: *const u8, rb: usize, k: usize, x: &XRow, pfb: usize) -> __m128 {
    let tab_u8 = _mm256_broadcastsi128_si256(_mm_loadu_si128(G_KV4_U8.as_ptr() as *const __m128i));
    let m4 = _mm256_set1_epi8(15);
    let mut a = [_mm256_setzero_ps(); 4];
    let mut corr = [0f32; 4];
    for blk in 0..k / 32 {
        let xv = _mm256_loadu_si256(x.q.add(blk * 32) as *const __m256i);
        let dx = *x.d.add(blk);
        let c128 = 128.0f32 * (*x.s.add(blk) as f32) * dx;
        for j in 0..4 {
            let b = row.add(j * rb + blk * 18);
            if pfb > 0 && (blk & 1) == 0 {
                _mm_prefetch(b.add(pfb) as *const i8, _MM_HINT_T0);
            }
            let wu = iq4_32_u8(b.add(2), tab_u8, m4);
            let p = dpbusd_acc(_mm256_setzero_si256(), wu, xv);
            let d = h16(b);
            a[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(d * dx), a[j]);
            corr[j] += d * c128;
        }
    }
    _mm_sub_ps(hsum4(a[0], a[1], a[2], a[3]), _mm_loadu_ps(corr.as_ptr()))
}

/// Two consecutive IQ4_NL rows × `N` activation rows via biased unsigned `G_KV4_U8` (zero `vpsignb`, 256-bit `vpshufb`).
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
unsafe fn dot2_iq4nl_u8<const N: usize>(
    row0: *const u8, row1: *const u8, k: usize, xr: &[XRow], pfb: usize, out0: &mut [f32; N], out1: &mut [f32; N],
) {
    let tab_u8 = _mm256_broadcastsi128_si256(_mm_loadu_si128(G_KV4_U8.as_ptr() as *const __m128i));
    let m4 = _mm256_set1_epi8(15);
    let mut a0 = [_mm256_setzero_ps(); N];
    let mut a1 = [_mm256_setzero_ps(); N];
    let mut c0 = [0f32; N];
    let mut c1 = [0f32; N];
    for blk in 0..k / 32 {
        let b0 = row0.add(blk * 18);
        let b1 = row1.add(blk * 18);
        if pfb > 0 && (blk & 3) == 0 {
            _mm_prefetch(b0.add(pfb) as *const i8, _MM_HINT_T0);
            _mm_prefetch(b1.add(pfb) as *const i8, _MM_HINT_T0);
        }
        let wu0 = iq4_32_u8(b0.add(2), tab_u8, m4);
        let wu1 = iq4_32_u8(b1.add(2), tab_u8, m4);
        let d0 = h16(b0);
        let d1 = h16(b1);
        for r in 0..N {
            let xv = _mm256_loadu_si256(xr.get_unchecked(r).q.add(blk * 32) as *const __m256i);
            let dx = *xr.get_unchecked(r).d.add(blk);
            let s128 = 128.0f32 * (*xr.get_unchecked(r).s.add(blk) as f32) * dx;
            let p0 = dpbusd_acc(_mm256_setzero_si256(), wu0, xv);
            let p1 = dpbusd_acc(_mm256_setzero_si256(), wu1, xv);
            a0[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(d0 * dx), a0[r]);
            a1[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(d1 * dx), a1[r]);
            c0[r] += d0 * s128;
            c1[r] += d1 * s128;
        }
    }
    for r in 0..N {
        out0[r] = hsum_f(a0[r]) - c0[r];
        out1[r] = hsum_f(a1[r]) - c1[r];
    }
}

/// Multiply-free Q2_0 row dot (`N` rows, 2 accumulator chains, 5-uop unpack).
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
unsafe fn dot_q20_fast<const N: usize>(row: *const u8, k: usize, xr: &[XRow], pfb: usize, out: &mut [f32; N]) {
    let m2 = _mm256_set1_epi8(3);
    let mut a0 = [_mm256_setzero_ps(); N];
    let mut a1 = [_mm256_setzero_ps(); N];
    let mut corr = [0f32; N];
    for blk in 0..k / 64 {
        let b = row.add(blk * 18);
        if pfb > 0 && (blk & 3) == 0 {
            _mm_prefetch(b.add(pfb) as *const i8, _MM_HINT_T0);
        }
        let d = h16(b);
        for half in 0..2 {
            // 8 bytes -> 32 2-bit values in order: lane 4j+k gets byte j bits 2k..2k+1
            let q8 = _mm_loadl_epi64(b.add(2 + 8 * half) as *const __m128i);
            let q_lo = _mm256_broadcastq_epi64(q8);
            // Put shifts 0, 2, 4, 6 on 64-bit lanes 0, 1, 2, 3 -> then interleave bytes back to [b0_0,b0_1,b0_2,b0_3,...]
            let s0 = _mm_and_si128(q8, _mm_set1_epi8(3));
            let s1 = _mm_and_si128(_mm_srli_epi16(q8, 2), _mm_set1_epi8(3));
            let s2 = _mm_and_si128(_mm_srli_epi16(q8, 4), _mm_set1_epi8(3));
            let s3 = _mm_and_si128(_mm_srli_epi16(q8, 6), _mm_set1_epi8(3));
            let _ = (q_lo, m2);
            let p01 = _mm_unpacklo_epi8(s0, s1); // [b0_0, b0_1, b1_0, b1_1, ..., b7_0, b7_1]
            let p23 = _mm_unpacklo_epi8(s2, s3); // [b0_2, b0_3, b1_2, b1_3, ..., b7_2, b7_3]
            let lo16 = _mm_unpacklo_epi16(p01, p23); // bytes 0..3 -> 16 vals
            let hi16 = _mm_unpackhi_epi16(p01, p23); // bytes 4..7 -> 16 vals
            let w = _mm256_set_m128i(hi16, lo16);
            let sb = blk * 2 + half;
            for r in 0..N {
                let xv = _mm256_loadu_si256(xr.get_unchecked(r).q.add(sb * 32) as *const __m256i);
                let p = dpbusd_acc(_mm256_setzero_si256(), w, xv);
                let fsc = d * *xr.get_unchecked(r).d.add(sb);
                if half == 0 {
                    a0[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(fsc), a0[r]);
                } else {
                    a1[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(fsc), a1[r]);
                }
                corr[r] += fsc * *xr.get_unchecked(r).s.add(sb) as f32;
            }
        }
    }
    for r in 0..N {
        out[r] = hsum_f(_mm256_add_ps(a0[r], a1[r])) - corr[r];
    }
}

/// Monomorphized `#[target_feature]` down chunk: zero out-of-line calls inside the chunk!
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
unsafe fn dn_chunk_fast<const N: usize, const TY: u32>(
    e: &GgExp, h: usize, inter: usize, n0: usize, n1: usize, hr: &[XRow], qs: &[usize], out: *mut f32, pfb: usize,
) {
    let dn_base = e.base.add(2 * e.gate_bytes);
    let mut n = n0;
    let mode = dn_mode();
    if TY == T_IQ4_NL {
        if mode == 0 {
            while n < n1 {
                let mut y = [0f32; N];
                dot_n::<N>(T_IQ4_NL, dn_base.add(n * e.dn_rb), inter, hr, &mut y);
                for r in 0..N {
                    *out.add(*qs.get_unchecked(r) * h + n) = y[r];
                }
                n += 1;
            }
            return;
        }
        if mode == 2 && N == 1 {
            let q0 = *qs.get_unchecked(0);
            while n + 4 <= n1 {
                let v = dot4_iq4nl_u8(dn_base.add(n * e.dn_rb), e.dn_rb, inter, hr.get_unchecked(0), pfb);
                _mm_storeu_ps(out.add(q0 * h + n), v);
                n += 4;
            }
        }
        while n < n1 {
            let mut o = [0f32; N];
            dot1_iq4nl_u8::<N>(dn_base.add(n * e.dn_rb), inter, hr, pfb, &mut o);
            for r in 0..N {
                *out.add(*qs.get_unchecked(r) * h + n) = o[r];
            }
            n += 1;
        }
    } else if TY == T_Q2_0 {
        while n < n1 {
            let mut o = [0f32; N];
            dot_q20_fast::<N>(dn_base.add(n * e.dn_rb), inter, hr, pfb, &mut o);
            for r in 0..N {
                *out.add(*qs.get_unchecked(r) * h + n) = o[r];
            }
            n += 1;
        }
    } else {
        while n < n1 {
            let mut y = [0f32; 8];
            dot_n::<N>(TY, dn_base.add(n * e.dn_rb), inter, hr, &mut y[..N]);
            for r in 0..N {
                *out.add(*qs.get_unchecked(r) * h + n) = y[r];
            }
            n += 1;
        }
    }
}

macro_rules! dispatch_gu_fast {
    ($k:expr, $ty:expr, $($args:expr),+) => {
        match ($k, $ty) {
            (1, T_IQ2_S) => gu_chunk_fast::<1, T_IQ2_S>($($args),+),
            (2, T_IQ2_S) => gu_chunk_fast::<2, T_IQ2_S>($($args),+),
            (3, T_IQ2_S) => gu_chunk_fast::<3, T_IQ2_S>($($args),+),
            (4, T_IQ2_S) => gu_chunk_fast::<4, T_IQ2_S>($($args),+),
            (5, T_IQ2_S) => gu_chunk_fast::<5, T_IQ2_S>($($args),+),
            (6, T_IQ2_S) => gu_chunk_fast::<6, T_IQ2_S>($($args),+),
            (7, T_IQ2_S) => gu_chunk_fast::<7, T_IQ2_S>($($args),+),
            (8, T_IQ2_S) => gu_chunk_fast::<8, T_IQ2_S>($($args),+),
            (1, T_IQ3_XXS) => gu_chunk_fast::<1, T_IQ3_XXS>($($args),+),
            (2, T_IQ3_XXS) => gu_chunk_fast::<2, T_IQ3_XXS>($($args),+),
            (3, T_IQ3_XXS) => gu_chunk_fast::<3, T_IQ3_XXS>($($args),+),
            (4, T_IQ3_XXS) => gu_chunk_fast::<4, T_IQ3_XXS>($($args),+),
            (5, T_IQ3_XXS) => gu_chunk_fast::<5, T_IQ3_XXS>($($args),+),
            (6, T_IQ3_XXS) => gu_chunk_fast::<6, T_IQ3_XXS>($($args),+),
            (7, T_IQ3_XXS) => gu_chunk_fast::<7, T_IQ3_XXS>($($args),+),
            (8, T_IQ3_XXS) => gu_chunk_fast::<8, T_IQ3_XXS>($($args),+),
            (1, T_IQ4_XS) => gu_chunk_fast::<1, T_IQ4_XS>($($args),+),
            (2, T_IQ4_XS) => gu_chunk_fast::<2, T_IQ4_XS>($($args),+),
            (3, T_IQ4_XS) => gu_chunk_fast::<3, T_IQ4_XS>($($args),+),
            (4, T_IQ4_XS) => gu_chunk_fast::<4, T_IQ4_XS>($($args),+),
            (5, T_IQ4_XS) => gu_chunk_fast::<5, T_IQ4_XS>($($args),+),
            (6, T_IQ4_XS) => gu_chunk_fast::<6, T_IQ4_XS>($($args),+),
            (7, T_IQ4_XS) => gu_chunk_fast::<7, T_IQ4_XS>($($args),+),
            (8, T_IQ4_XS) => gu_chunk_fast::<8, T_IQ4_XS>($($args),+),
            _ => unreachable!("gu_chunk_fast: unsupported k={} ty={}", $k, $ty),
        }
    };
}

macro_rules! dispatch_dn_fast {
    ($k:expr, $ty:expr, $($args:expr),+) => {
        match ($k, $ty) {
            (1, T_IQ4_NL) => dn_chunk_fast::<1, T_IQ4_NL>($($args),+),
            (2, T_IQ4_NL) => dn_chunk_fast::<2, T_IQ4_NL>($($args),+),
            (3, T_IQ4_NL) => dn_chunk_fast::<3, T_IQ4_NL>($($args),+),
            (4, T_IQ4_NL) => dn_chunk_fast::<4, T_IQ4_NL>($($args),+),
            (5, T_IQ4_NL) => dn_chunk_fast::<5, T_IQ4_NL>($($args),+),
            (6, T_IQ4_NL) => dn_chunk_fast::<6, T_IQ4_NL>($($args),+),
            (7, T_IQ4_NL) => dn_chunk_fast::<7, T_IQ4_NL>($($args),+),
            (8, T_IQ4_NL) => dn_chunk_fast::<8, T_IQ4_NL>($($args),+),
            (1, T_Q2_0) => dn_chunk_fast::<1, T_Q2_0>($($args),+),
            (2, T_Q2_0) => dn_chunk_fast::<2, T_Q2_0>($($args),+),
            (3, T_Q2_0) => dn_chunk_fast::<3, T_Q2_0>($($args),+),
            (4, T_Q2_0) => dn_chunk_fast::<4, T_Q2_0>($($args),+),
            (5, T_Q2_0) => dn_chunk_fast::<5, T_Q2_0>($($args),+),
            (6, T_Q2_0) => dn_chunk_fast::<6, T_Q2_0>($($args),+),
            (7, T_Q2_0) => dn_chunk_fast::<7, T_Q2_0>($($args),+),
            (8, T_Q2_0) => dn_chunk_fast::<8, T_Q2_0>($($args),+),
            _ => unreachable!("dn_chunk_fast: unsupported k={} ty={}", $k, $ty),
        }
    };
}

/// Zero-allocation, monomorphized, dynamic non-spinning pipelined CPU forward (Item #3).
fn forward_fast(pool: &SpinPool, jobs: &[Job], x: &[f32], h: usize, inter: usize, out: *mut f32) {
    use std::sync::atomic::Ordering;
    let (ty_gu, ty_dn) = (jobs[0].e.ty_gu, jobs[0].e.ty_dn);
    let tm = phase_stats();
    let t_0 = tm.then(std::time::Instant::now);
    let t = x.len() / h;
    let (qg, qd) = (qb_of(ty_gu), qb_of(ty_dn));
    let nj = jobs.len();
    let nu = inter / GU_UNIT;
    let (gc, dc) = pipe_chunks();
    let pfb = pf_bytes();
    let (gt, dt) = (nu.div_ceil(gc), h.div_ceil(dc));

    // Bitmask of input rows actually referenced by `jobs` (skip quantizing unused rows).
    let mut row_mask = 0u16;
    for job in jobs {
        for &r in &job.rows {
            row_mask |= 1u16 << r;
        }
    }

    CPU_SCRATCH.with(|cell| {
        let mut sc_guard = cell.borrow_mut();
        let sc = &mut *sc_guard;
        let xq = sc.xq.ensure(t * h);
        let xu = sc.xu.ensure(t * h);
        let xd = sc.xd.ensure(t * h / qg);
        let xs = sc.xs.ensure(t * h / 32);
        let need_xu = false;
        for r in 0..t {
            if (row_mask & (1u16 << r)) == 0 {
                continue;
            }
            unsafe {
                if need_xu {
                    quantize_fast_avx2::<true, false>(
                        ty_gu, &x[r * h..(r + 1) * h],
                        &mut xq[r * h..(r + 1) * h], &mut xu[r * h..(r + 1) * h],
                        &mut xd[r * h / qg..(r + 1) * h / qg], &mut xs[r * h / 32..(r + 1) * h / 32],
                    );
                } else {
                    quantize_fast_avx2::<false, false>(
                        ty_gu, &x[r * h..(r + 1) * h],
                        &mut xq[r * h..(r + 1) * h], &mut [],
                        &mut xd[r * h / qg..(r + 1) * h / qg], &mut xs[r * h / 32..(r + 1) * h / 32],
                    );
                }
            }
        }
        sc.starts.clear();
        let mut nh = 0usize;
        for job in jobs {
            sc.starts.push(nh);
            nh += job.rows.len();
        }
        let xq_ptr = xq.as_ptr();
        let xu_ptr = xu.as_ptr();
        let xd_ptr = xd.as_ptr();
        sc.xr.clear();
        for job in jobs {
            for &r in &job.rows {
                sc.xr.push(unsafe {
                    XRowFast { q: xq_ptr.add(r * h), u: xu_ptr.add(r * h), d: xd_ptr.add(r * h / qg) }
                });
            }
        }
        let hb_ptr = sc.hb.ensure(nh * inter).as_mut_ptr();
        let hq_ptr = sc.hq.ensure(nh * inter).as_mut_ptr();
        let hd_ptr = sc.hd.ensure(nh * inter / qd).as_mut_ptr();
        let hs_ptr = sc.hs.ensure(nh * inter / 32).as_mut_ptr();
        sc.hr.clear();
        for c in 0..nh {
            sc.hr.push(unsafe {
                XRow { q: hq_ptr.add(c * inter), d: hd_ptr.add(c * inter / qd), s: hs_ptr.add(c * inter / 32) }
            });
        }
        while sc.done.len() < nj {
            sc.done.push(PadAtomicUsize(std::sync::atomic::AtomicUsize::new(0)));
            sc.ready.push(PadAtomicBool(std::sync::atomic::AtomicBool::new(false)));
            sc.gu_ctr.push(PadAtomicUsize(std::sync::atomic::AtomicUsize::new(0)));
            sc.dn_ctr.push(PadAtomicUsize(std::sync::atomic::AtomicUsize::new(0)));
        }
        for j in 0..nj {
            sc.done[j].0.store(0, Ordering::Relaxed);
            sc.ready[j].0.store(false, Ordering::Relaxed);
            sc.gu_ctr[j].0.store(0, Ordering::Relaxed);
            sc.dn_ctr[j].0.store(0, Ordering::Relaxed);
        }
        let t_1 = tm.then(std::time::Instant::now);
        let (hp, hqp, hdp, hsp, op) = (Raw(hb_ptr), Raw(hq_ptr), Raw(hd_ptr), Raw(hs_ptr), Raw(out));
        let starts: &[usize] = &sc.starts;
        let xr: &[XRowFast] = &sc.xr;
        let hr: &[XRow] = &sc.hr;
        let done: &[PadAtomicUsize] = &sc.done[..nj];
        let ready: &[PadAtomicBool] = &sc.ready[..nj];
        let gu_ctr: &[PadAtomicUsize] = &sc.gu_ctr[..nj];
        let dn_ctr: &[PadAtomicUsize] = &sc.dn_ctr[..nj];

        // Dynamic non-spinning scheduler:
        // 1. If any job `j` is ready AND has unclaimed `dn` chunks, take a `dn(j)` chunk so DRAM-bound down overlaps
        //    with compute-bound gate/up of subsequent jobs (even at `nj == 2`).
        // 2. Otherwise take the next unclaimed `gu` chunk across jobs `0..nj`.
        // 3. Only spin on `ready[j]` once every `gu` chunk of every job has been claimed.
        pool.run(&|_, _| {
            let (hp, hqp, hdp, hsp, op) = (&hp, &hqp, &hdp, &hsp, &op);
            loop {
                // First, prefer any ready `dn` chunk so DRAM-bound `dn(0)` overlaps compute-bound `gu(1)`.
                let mut did_work = false;
                for j in 0..nj {
                    if ready[j].0.load(Ordering::Acquire) {
                        let c = dn_ctr[j].0.fetch_add(1, Ordering::Relaxed);
                        if c < dt {
                            let job = &jobs[j];
                            let (k, s0, e) = (job.rows.len(), starts[j], &job.e);
                            let (n0, n1) = (c * dc, ((c + 1) * dc).min(h));
                            unsafe { dispatch_dn_fast!(k, e.ty_dn, e, h, inter, n0, n1, &hr[s0..s0 + k], &job.qs, op.0, pfb) };
                            did_work = true;
                            break;
                        }
                    }
                }
                if did_work {
                    continue;
                }
                // Next, claim any remaining `gu` chunk across jobs 0..nj.
                for j in 0..nj {
                    let c = gu_ctr[j].0.fetch_add(1, Ordering::Relaxed);
                    if c < gt {
                        let job = &jobs[j];
                        let (k, s0, e) = (job.rows.len(), starts[j], &job.e);
                        let (u0, u1) = (c * gc, ((c + 1) * gc).min(nu));
                        unsafe {
                            dispatch_gu_fast!(k, e.ty_gu, e, h, inter, s0, u0 * GU_UNIT, u1 * GU_UNIT, &xr[s0..s0 + k], hp.0, pfb);
                        }
                        if done[j].0.fetch_add(u1 - u0, Ordering::AcqRel) + (u1 - u0) == nu {
                            for r in s0..s0 + k {
                                unsafe {
                                    let src = std::slice::from_raw_parts(hp.0.add(r * inter), inter);
                                    let qdst = std::slice::from_raw_parts_mut(hqp.0.add(r * inter), inter);
                                    let ddst = std::slice::from_raw_parts_mut(hdp.0.add(r * inter / qd), inter / qd);
                                    let sdst = std::slice::from_raw_parts_mut(hsp.0.add(r * inter / 32), inter / 32);
                                    quantize_fast_avx2::<false, true>(ty_dn, src, qdst, &mut [], ddst, sdst);
                                }
                            }
                            ready[j].0.store(true, Ordering::Release);
                        }
                        did_work = true;
                        break;
                    }
                }
                if did_work {
                    continue;
                }
                // All `gu` chunks of all jobs are claimed; check if any `dn` chunks remain (spin only on finishing job).
                let mut pending = false;
                for j in 0..nj {
                    if dn_ctr[j].0.load(Ordering::Relaxed) < dt {
                        pending = true;
                        break;
                    }
                }
                if !pending {
                    break;
                }
                std::hint::spin_loop();
            }
        });

        if let (Some(t0), Some(t1)) = (t_0, t_1) {
            use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
            static ST: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
            ST[0].fetch_add((t1 - t0).as_nanos() as u64, Relaxed);
            ST[1].fetch_add(t1.elapsed().as_nanos() as u64, Relaxed);
            if ST[2].fetch_add(1, Relaxed) % 256 == 255 {
                let f = |i: usize| ST[i].swap(0, Relaxed) as f64 / 256e3;
                eprintln!("[gguf cpu forward_fast] µs per call: prep {:.1}, pipelined gate/up + down {:.1}", f(0), f(1));
            }
        }
    });
}

pub fn forward(pool: &SpinPool, jobs: &[Job], x: &[f32], h: usize, inter: usize, out: *mut f32) {
    if jobs.is_empty() {
        return;
    }
    let (ty_gu, ty_dn) = (jobs[0].e.ty_gu, jobs[0].e.ty_dn);
    if fast_cpu()
        && pipe()
        && matches!(ty_gu, T_IQ2_S | T_IQ3_XXS | T_IQ4_XS)
        && matches!(ty_dn, T_IQ4_NL | T_Q2_0)
        && pipe_chunks().0 * GU_UNIT <= 64
        && x.len() / h <= 8
    {
        return forward_fast(pool, jobs, x, h, inter, out);
    }
    let tm = phase_stats();
    let t_0 = std::time::Instant::now();
    let t = x.len() / h;
    let (qg, qd) = (qb_of(ty_gu), qb_of(ty_dn));
    let mut xq = vec![0i8; t * h];
    let mut xd = vec![0f32; t * h / qg];
    let mut xs = vec![0i32; t * h / 32];
    for r in 0..t {
        quantize(ty_gu, &x[r * h..(r + 1) * h], &mut xq[r * h..(r + 1) * h], &mut xd[r * h / qg..(r + 1) * h / qg],
                 &mut xs[r * h / 32..(r + 1) * h / 32]);
    }
    let starts: Vec<usize> = jobs.iter().scan(0, |a, j| { let s = *a; *a += j.rows.len(); Some(s) }).collect();
    let nh = starts.last().unwrap() + jobs.last().unwrap().rows.len();
    let mut xr: Vec<XRow> = Vec::with_capacity(nh);
    for job in jobs {
        for &r in &job.rows {
            xr.push(unsafe { XRow { q: xq.as_ptr().add(r * h), d: xd.as_ptr().add(r * h / qg), s: xs.as_ptr().add(r * h / 32) } });
        }
    }
    let mut hb = vec![0f32; nh * inter];
    let hp = Raw(hb.as_mut_ptr());
    let t_1 = std::time::Instant::now();
    let nu = inter / GU_UNIT;
    let n_gu = jobs.len() * nu;
    let pf = pf_rows();
    if pipe() {
        // One pool pass, no barrier between gate / up and down (BESPOKE_CPU_PIPE, default on): tasks are dealt from one
        // counter in the order gu(0), gu(1), dn(0), gu(2), dn(1) … dn(last), so a job's down rows (DRAM-bound) run
        // beside the next job's gate / up rows (compute-bound) instead of after all of them. The participant that
        // finishes a job's last gate / up unit quantizes its h rows once; that job's down tasks wait for it. No deadlock:
        // every gu task of job j is dealt before any dn task of j, and gu tasks never wait.
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        let (gc, dc) = pipe_chunks();
        let nj = jobs.len();
        let (gt, dt) = (nu.div_ceil(gc), h.div_ceil(dc));
        let mut tasks: Vec<(bool, u32, u32)> = Vec::with_capacity(nj * (gt + dt));
        tasks.extend((0..gt).map(|c| (false, 0u32, c as u32)));
        for j in 0..nj {
            if j + 1 < nj {
                tasks.extend((0..gt).map(|c| (false, j as u32 + 1, c as u32)));
            }
            tasks.extend((0..dt).map(|c| (true, j as u32, c as u32)));
        }
        let done: Vec<AtomicUsize> = (0..nj).map(|_| AtomicUsize::new(0)).collect();
        let ready: Vec<AtomicBool> = (0..nj).map(|_| AtomicBool::new(false)).collect();
        let mut hq = vec![0i8; nh * inter];
        let mut hd = vec![0f32; nh * inter / qd];
        let mut hs = vec![0i32; nh * inter / 32];
        let hr: Vec<XRow> = (0..nh)
            .map(|c| unsafe { XRow { q: hq.as_ptr().add(c * inter), d: hd.as_ptr().add(c * inter / qd), s: hs.as_ptr().add(c * inter / 32) } })
            .collect();
        let (hqp, hdp, hsp) = (Raw(hq.as_mut_ptr()), Raw(hd.as_mut_ptr()), Raw(hs.as_mut_ptr()));
        let op = Raw(out);
        let ctr = AtomicUsize::new(0);
        pool.run(&|_, _| {
            let (hp, op, hqp, hdp, hsp) = (&hp, &op, &hqp, &hdp, &hsp);
            loop {
                let ti = ctr.fetch_add(1, Ordering::Relaxed);
                let Some(&(dn, j, c)) = tasks.get(ti) else { break };
                let (j, c) = (j as usize, c as usize);
                let job = &jobs[j];
                let (k, s0, e) = (job.rows.len(), starts[j], &job.e);
                if !dn {
                    let (u0, u1) = (c * gc, ((c + 1) * gc).min(nu));
                    let xs = &xr[s0..s0 + k];
                    for n in u0 * GU_UNIT..u1 * GU_UNIT {
                        let (mut g, mut u) = ([0f32; 8], [0f32; 8]);
                        unsafe {
                            dot_rows(e.ty_gu, e.base.add(n * e.gu_rb), h, xs, &mut g[..k]);
                            dot_rows(e.ty_gu, e.base.add(e.gate_bytes + n * e.gu_rb), h, xs, &mut u[..k]);
                            for r in 0..k {
                                *hp.0.add((s0 + r) * inter + n) = g[r] / (1.0 + (-g[r]).exp()) * u[r];
                            }
                        }
                    }
                    if done[j].fetch_add(u1 - u0, Ordering::AcqRel) + (u1 - u0) == nu {
                        for r in s0..s0 + k {
                            unsafe {
                                let src = std::slice::from_raw_parts(hp.0.add(r * inter), inter);
                                quantize(ty_dn, src, std::slice::from_raw_parts_mut(hqp.0.add(r * inter), inter),
                                         std::slice::from_raw_parts_mut(hdp.0.add(r * inter / qd), inter / qd),
                                         std::slice::from_raw_parts_mut(hsp.0.add(r * inter / 32), inter / 32));
                            }
                        }
                        ready[j].store(true, Ordering::Release);
                    }
                } else {
                    if !ready[j].load(Ordering::Acquire) {
                        // BESPOKE_CPU_PHASES: time a down task spins on its job's gate / up (cuda L-186)
                        let tw = tm.then(std::time::Instant::now);
                        while !ready[j].load(Ordering::Acquire) {
                            std::hint::spin_loop();
                        }
                        if let Some(tw) = tw {
                            SPIN_NS.fetch_add(tw.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        }
                    }
                    let (n0, n1) = (c * dc, ((c + 1) * dc).min(h));
                    let mut n = n0;
                    while n < n1 {
                        unsafe {
                            if k == 1 && e.ty_dn == T_IQ4_NL && n + 4 <= n1 {
                                let mut y4 = [0f32; 4];
                                _mm_storeu_ps(y4.as_mut_ptr(), dot4_iq4nl(e.base.add(2 * e.gate_bytes + n * e.dn_rb), e.dn_rb, inter, &hr[s0]));
                                std::ptr::copy_nonoverlapping(y4.as_ptr(), op.0.add(job.qs[0] * h + n), 4);
                                n += 4;
                                continue;
                            }
                            let mut y = [0f32; 8];
                            dot_rows(e.ty_dn, e.base.add(2 * e.gate_bytes + n * e.dn_rb), inter, &hr[s0..s0 + k], &mut y[..k]);
                            for (r, &q) in job.qs.iter().enumerate() {
                                *op.0.add(q * h + n) = y[r];
                            }
                        }
                        n += 1;
                    }
                }
            }
        });
        if tm {
            use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
            static ST: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
            ST[0].fetch_add((t_1 - t_0).as_nanos() as u64, Relaxed);
            ST[1].fetch_add(t_1.elapsed().as_nanos() as u64, Relaxed);
            if ST[2].fetch_add(1, Relaxed) % 256 == 255 {
                let f = |i: usize| ST[i].swap(0, Relaxed) as f64 / 256e3;
                eprintln!("[gguf cpu forward] µs per call: prep {:.1}, pipelined gate/up + down {:.1}, down tasks spinning on gate / up {:.1} (summed over participants)",
                          f(0), f(1), SPIN_NS.swap(0, Relaxed) as f64 / 256e3);
            }
        }
        return;
    }
    // Strata's pool split (its "tasks/phase"): each phase in more chunks than participants, taken from a counter, so a
    // slow or preempted participant holds up only its last chunk, not a fixed share (BESPOKE_CPU_TASKS = chunks per
    // participant, default 3; 0 = the static split). Same per-output arithmetic either way.
    let ctr = std::sync::atomic::AtomicUsize::new(0);
    pool.run(&|tid, nt| {
        let hp = &hp;
        each_chunk(&ctr, n_gu, tid, nt, &|a, b| for i in a..b {
            let (j, un) = (i / nu, i % nu);
            let job = &jobs[j];
            let k = job.rows.len();
            let s0 = starts[j];
            let xs = &xr[s0..s0 + k];
            let e = &job.e;
            for n in un * GU_UNIT..(un + 1) * GU_UNIT {
                let (mut g, mut u) = ([0f32; 8], [0f32; 8]);
                unsafe {
                    if pf > 0 && n + pf < inter {
                        prefetch(e.base.add((n + pf) * e.gu_rb), e.gu_rb);
                        prefetch(e.base.add(e.gate_bytes + (n + pf) * e.gu_rb), e.gu_rb);
                    }
                    dot_rows(e.ty_gu, e.base.add(n * e.gu_rb), h, xs, &mut g[..k]);
                    dot_rows(e.ty_gu, e.base.add(e.gate_bytes + n * e.gu_rb), h, xs, &mut u[..k]);
                    for c in 0..k {
                        *hp.0.add((s0 + c) * inter + n) = g[c] / (1.0 + (-g[c]).exp()) * u[c];
                    }
                }
            }
        });
    });
    let t_2 = std::time::Instant::now();
    let op = Raw(out);
    let n_dn = jobs.len() * h;
    let ctr = std::sync::atomic::AtomicUsize::new(0);
    pool.run(&|tid, nt| each_chunk(&ctr, n_dn, tid, nt, &|a, b| {
        if a >= b {
            return;
        }
        let op = &op;
        // this thread's quantized h for the jobs it touches
        let (j0, j1) = (a / h, (b - 1) / h);
        let (r0, r1) = (starts[j0], starts[j1] + jobs[j1].rows.len());
        let nrw = r1 - r0;
        let mut hq = vec![0i8; nrw * inter];
        let mut hd = vec![0f32; nrw * inter / qd];
        let mut hs = vec![0i32; nrw * inter / 32];
        for c in 0..nrw {
            let src = unsafe { std::slice::from_raw_parts(hb.as_ptr().add((r0 + c) * inter), inter) };
            quantize(ty_dn, src, &mut hq[c * inter..(c + 1) * inter], &mut hd[c * inter / qd..(c + 1) * inter / qd],
                     &mut hs[c * inter / 32..(c + 1) * inter / 32]);
        }
        let hr: Vec<XRow> = (0..nrw)
            .map(|c| unsafe { XRow { q: hq.as_ptr().add(c * inter), d: hd.as_ptr().add(c * inter / qd), s: hs.as_ptr().add(c * inter / 32) } })
            .collect();
        let mut i = a;
        while i < b {
            let (j, n) = (i / h, i % h);
            let job = &jobs[j];
            let k = job.rows.len();
            let s0 = starts[j] - r0;
            let e = &job.e;
            if k == 1 && e.ty_dn == T_IQ4_NL && n % 4 == 0 && i + 4 <= b && n + 4 <= h {
                let mut y4 = [0f32; 4];
                unsafe {
                    if pf > 0 && n + 4 * pf + 4 <= h {
                        prefetch(e.base.add(2 * e.gate_bytes + (n + 4 * pf) * e.dn_rb), 4 * e.dn_rb);
                    }
                    _mm_storeu_ps(y4.as_mut_ptr(), dot4_iq4nl(e.base.add(2 * e.gate_bytes + n * e.dn_rb), e.dn_rb, inter, &hr[s0]));
                    let o = op.0.add(job.qs[0] * h + n);
                    std::ptr::copy_nonoverlapping(y4.as_ptr(), o, 4);
                }
                i += 4;
                continue;
            }
            i += 1;
            let mut y = [0f32; 8];
            unsafe {
                dot_rows(e.ty_dn, e.base.add(2 * e.gate_bytes + n * e.dn_rb), inter, &hr[s0..s0 + k], &mut y[..k]);
                for (c, &q) in job.qs.iter().enumerate() {
                    *op.0.add(q * h + n) = y[c];
                }
            }
        }
    }));
    if tm {
        use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
        static ST: [AtomicU64; 4] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
        let t_3 = std::time::Instant::now();
        ST[0].fetch_add((t_1 - t_0).as_nanos() as u64, Relaxed);
        ST[1].fetch_add((t_2 - t_1).as_nanos() as u64, Relaxed);
        ST[2].fetch_add((t_3 - t_2).as_nanos() as u64, Relaxed);
        if ST[3].fetch_add(1, Relaxed) % 256 == 255 {
            let f = |i: usize| ST[i].swap(0, Relaxed) as f64 / 256e3;
            eprintln!("[gguf cpu forward] µs per call: prep {:.1}, gate/up {:.1}, down {:.1}", f(0), f(1), f(2));
        }
    }
}

/// BESPOKE_CPU_PIPE=0: the two-phase forward (gate / up for all jobs, barrier, down); default the pipelined pass.
fn pipe() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // in-run A/B (BESPOKE_AB_FEATURE=twophase): arm 1 runs Strata's two-phase split
    *V.get_or_init(|| std::env::var("BESPOKE_CPU_PIPE").as_deref() != Ok("0")) && !crate::ab_feature("twophase")
}

/// Pipelined pass task sizes: BESPOKE_CPU_PIPE_GU gate / up units (GU_UNIT rows each) per task (default 4),
/// BESPOKE_CPU_PIPE_DN down rows per task (default 256).
/// In-run A/B (BESPOKE_AB): arm 1 takes BESPOKE_CPU_PIPE_GU_B / BESPOKE_CPU_PIPE_DN_B where set.
fn pipe_chunks() -> (usize, usize) {
    static V: std::sync::OnceLock<[(usize, usize); 2]> = std::sync::OnceLock::new();
    let v = V.get_or_init(|| {
        let g = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).filter(|&v: &usize| v > 0).unwrap_or(d);
        let a = (g("BESPOKE_CPU_PIPE_GU", 4), g("BESPOKE_CPU_PIPE_DN", 256));
        [a, (g("BESPOKE_CPU_PIPE_GU_B", a.0), g("BESPOKE_CPU_PIPE_DN_B", a.1))]
    });
    v[crate::ab_arm().min(1) as usize]
}

/// BESPOKE_CPU_PF=n: software prefetch n rows ahead at each row's start (gate / up rows; 4n rows for the down) — 0 =
/// off (the default since the per-block prefetch below).
fn pf_rows() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("BESPOKE_CPU_PF").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

/// BESPOKE_CPU_PFB=bytes: per-block prefetch this far ahead inside a row's dot (Strata's STRATA_IQ_PREFETCH, default
/// 2048); 0 = off.
#[inline]
fn pf_bytes() -> usize {
    // [arm 0, arm 1]: arm 1 (BESPOKE_AB) takes BESPOKE_CPU_PFB_B where set
    static V: [std::sync::atomic::AtomicUsize; 2] = [std::sync::atomic::AtomicUsize::new(usize::MAX), std::sync::atomic::AtomicUsize::new(usize::MAX)];
    let a = crate::ab_arm().min(1) as usize;
    let v = V[a].load(std::sync::atomic::Ordering::Relaxed);
    if v != usize::MAX {
        return v;
    }
    let base = std::env::var("BESPOKE_CPU_PFB").ok().and_then(|v| v.parse().ok()).unwrap_or(2048);
    let v = if a == 1 { std::env::var("BESPOKE_CPU_PFB_B").ok().and_then(|v| v.parse().ok()).unwrap_or(base) } else { base };
    V[a].store(v, std::sync::atomic::Ordering::Relaxed);
    v
}

#[inline]
unsafe fn prefetch(p: *const u8, len: usize) {
    let mut o = 0;
    while o < len {
        _mm_prefetch(p.add(o) as *const i8, _MM_HINT_T0);
        o += 64;
    }
}

/// Participant `tid` of `nt`: the chunks of 0..n it takes (`f(a, b)` each) — counter-dealt chunks
/// (BESPOKE_CPU_TASKS per participant), or its static share when that is 0.
fn each_chunk(ctr: &std::sync::atomic::AtomicUsize, n: usize, tid: usize, nt: usize, f: &dyn Fn(usize, usize)) {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let per = *V.get_or_init(|| std::env::var("BESPOKE_CPU_TASKS").ok().and_then(|v| v.parse().ok()).unwrap_or(3));
    if per == 0 {
        return f(n * tid / nt, n * (tid + 1) / nt);
    }
    let t = (per * nt).min(n.max(1));
    loop {
        let c = ctr.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if c >= t {
            return;
        }
        f(n * c / t, n * (c + 1) / t);
    }
}

/// IQ3_XXS super-blocks decoded with gathers (Strata's STRATA_IQ256_GATHER; cuda L-163, same bits); BESPOKE_IQ_GATHER=0:
/// the scalar decode. (Signs by pdep + parity on the scalar ports instead of the second gather measured 9 % slower at
/// one row: the vector ports are the bound, and the expansion costs more of them than the gather.)
fn iq_gather() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("BESPOKE_IQ_GATHER").as_deref() != Ok("0"))
}

/// BESPOKE_CPU_PHASES=1: per-phase times of `forward` (every 256 calls, stderr).
fn phase_stats() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("BESPOKE_CPU_PHASES").is_ok())
}

#[cfg(test)]
mod tests {
    use super::*;
    use bespoke_sdk_weights::gguf::GgmlType;
    use bespoke_sdk_weights::gguf_dequant::dequant;

    fn lcg(s: &mut u64) -> u64 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *s >> 33
    }

    #[test]
    fn avx2_silu_mul_matches_libm() {
        if !crate::has_avx2() {
            return;
        }
        let mut g = [0f32; 8];
        let mut u = [0f32; 8];
        let mut out = [0f32; 8];
        let mut max_rel = 0f32;
        for step in -300..=300 {
            for k in 0..8 {
                g[k] = step as f32 * 0.1 + k as f32 * 0.013;
                u[k] = ((step + k as i32) % 17) as f32 * 0.25 - 2.0;
            }
            unsafe {
                let gv = _mm256_loadu_ps(g.as_ptr());
                let uv = _mm256_loadu_ps(u.as_ptr());
                _mm256_storeu_ps(out.as_mut_ptr(), avx2_silu_mul_8(gv, uv));
            }
            for k in 0..8 {
                let r = g[k] / (1.0 + (-g[k]).exp()) * u[k];
                let err = (out[k] - r).abs() / r.abs().max(1e-5);
                if err > max_rel {
                    max_rel = err;
                }
                assert!(err < 5e-6, "g={} u={} got={} ref={} err={}", g[k], u[k], out[k], r, err);
            }
        }
        eprintln!("avx2_silu_mul_8 max rel err across 4,808 points: {max_rel:.2e}");
    }

    #[test]
    fn spin_pool_lockfree_stress() {
        let pool = SpinPool::new(6);
        let sum = std::sync::atomic::AtomicUsize::new(0);
        let t0 = std::time::Instant::now();
        for it in 0..2000usize {
            let expected = it + 1;
            pool.run(&|tid, nt| {
                assert_eq!(nt, 6);
                sum.fetch_add(tid + expected, std::sync::atomic::Ordering::Relaxed);
            });
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / 2000.0;
        let expected_total: usize = (0..2000).map(|it| 6 * (it + 1) + 15).sum();
        assert_eq!(sum.load(std::sync::atomic::Ordering::Relaxed), expected_total);
        eprintln!("lock-free SpinPool (6 threads): {us:.2} us/dispatch over 2,000 iters");
    }

    /// dot_rows on random blocks vs the reference dequant · (dequantized int8 x): equal to float rounding.
    #[test]
    fn dot_matches_reference() {
        if !crate::has_vnni() {
            return;
        }
        let k = 512;
        for (ty, gt) in [(T_IQ2_S, GgmlType::IQ2_S), (T_IQ3_XXS, GgmlType::IQ3_XXS), (T_IQ4_NL, GgmlType::IQ4_NL), (T_IQ4_XS, GgmlType::IQ4_XS), (T_Q2_0, GgmlType::Q2_0)] {
            let mut s = 7u64 + ty as u64;
            let (be, bb) = gt.block();
            let nb = k / be;
            let mut row = vec![0u8; nb * bb];
            for b in row.iter_mut() {
                *b = lcg(&mut s) as u8;
            }
            // sane f16 scales (bit patterns of ~0.01) at each block's scale fields
            for blk in 0..nb {
                let o = blk * bb + if gt == GgmlType::Q6_K { 208 } else { 0 };
                row[o..o + 2].copy_from_slice(&half::f16::from_f32(0.01).to_bits().to_le_bytes());
            }
            let mut w = vec![0f32; k];
            dequant(gt, &row, &mut w).unwrap();
            let x: Vec<f32> = (0..k).map(|_| (lcg(&mut s) % 2001) as f32 / 1000.0 - 1.0).collect();
            let qb = qb_of(ty);
            let mut xq = vec![0i8; k];
            let mut xd = vec![0f32; k / qb];
            let mut xs = vec![0i32; k / 32];
            quantize(ty, &x, &mut xq, &mut xd, &mut xs);
            let xn: Vec<f32> = (0..k)
                .map(|i| {
                    xq[i] as f32 * xd[i / qb]
                })
                .collect();
            let refv: f32 = (0..k).map(|i| w[i] * xn[i]).sum();
            let mut acc = [0f32; 1];
            unsafe { dot_rows(ty, row.as_ptr(), k, &[XRow { q: xq.as_ptr(), d: xd.as_ptr(), s: xs.as_ptr() }], &mut acc) };
            // multi-row path agrees with the single-row one
            let xr = XRow { q: xq.as_ptr(), d: xd.as_ptr(), s: xs.as_ptr() };
            let mut acc3 = [0f32; 3];
            unsafe { dot_rows(ty, row.as_ptr(), k, &[xr, xr, xr], &mut acc3) };
            assert!((acc3[2] - acc[0]).abs() <= 1e-4 * acc[0].abs().max(1.0), "type {ty}: 3-row {} vs {}", acc3[2], acc[0]);
            assert!((acc[0] - refv).abs() <= 1e-3 * refv.abs().max(1.0), "type {ty}: {} vs {refv}", acc[0]);
        }
    }
}

#[cfg(test)]
mod tests4 {
    use super::*;

    /// dot4_iq4nl == four single-row dots; quantize round-trips within half a step.
    #[test]
    fn dot4_and_quantize() {
        if !crate::has_vnni() {
            return;
        }
        let (k, rb) = (640usize, 640 / 32 * 18);
        let mut st = 3u64;
        let mut rnd = || { st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (st >> 33) as u32 };
        let mut w = vec![0u8; 4 * rb];
        for b in w.iter_mut() { *b = rnd() as u8; }
        for blk in 0..4 * k / 32 { w[blk * 18..blk * 18 + 2].copy_from_slice(&half::f16::from_f32(0.01).to_bits().to_le_bytes()); }
        let x: Vec<f32> = (0..k).map(|_| (rnd() % 2001) as f32 / 1000.0 - 1.0).collect();
        let (mut xq, mut xd, mut xs) = (vec![0i8; k], vec![0f32; k / 32], vec![0i32; k / 32]);
        quantize(T_IQ4_NL, &x, &mut xq, &mut xd, &mut xs);
        for i in 0..k { assert!((xq[i] as f32 * xd[i / 32] - x[i]).abs() <= 0.5001 * xd[i / 32], "quantize {i}"); }
        for i in 0..k / 32 { assert_eq!(xs[i], xq[32 * i..32 * i + 32].iter().map(|&v| v as i32).sum::<i32>()); }
        let xr = XRow { q: xq.as_ptr(), d: xd.as_ptr(), s: xs.as_ptr() };
        let mut y4 = [0f32; 4];
        unsafe { _mm_storeu_ps(y4.as_mut_ptr(), dot4_iq4nl(w.as_ptr(), rb, k, &xr)) };
        for j in 0..4 {
            let mut a = [0f32; 1];
            unsafe { dot_rows(T_IQ4_NL, w.as_ptr().add(j * rb), k, &[xr], &mut a) };
            assert!((a[0] - y4[j]).abs() <= 1e-4 * a[0].abs().max(1.0), "row {j}: {} vs {}", y4[j], a[0]);
        }
    }
}

#[cfg(test)]
mod tests_forward {
    use super::*;
    use bespoke_sdk_weights::gguf::GgmlType;
    use bespoke_sdk_weights::gguf_dequant::dequant;

    /// forward() over 3 jobs (rows {0, 2}, {1}, {0, 1, 2}) of t = 3 input rows vs an f32 reference from dequantized
    /// weights (relative error of the outputs: int8 activations allow ~1 %).
    #[test]
    fn forward_matches_reference() {
        if !crate::has_vnni() {
            return;
        }
        let (h, inter, t) = (2560usize, 640usize, 3usize);
        for (tg, gg, td, gd) in [(T_IQ2_S, GgmlType::IQ2_S, T_IQ4_NL, GgmlType::IQ4_NL), (T_IQ3_XXS, GgmlType::IQ3_XXS, T_IQ4_NL, GgmlType::IQ4_NL),
                                 (T_IQ4_XS, GgmlType::IQ4_XS, T_IQ4_NL, GgmlType::IQ4_NL), (T_IQ2_S, GgmlType::IQ2_S, T_Q2_0, GgmlType::Q2_0)] {
            let (beg, bbg) = gg.block();
            let (bed, bbd) = gd.block();
            let (gu_rb, dn_rb) = (h / beg * bbg, inter / bed * bbd);
            let gate_bytes = gu_rb * inter;
            let mut st = 11u64 + tg as u64;
            let mut rnd = || { st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (st >> 33) as u32 };
            let pool = SpinPool::new(3);
            let mut exps: Vec<Vec<u8>> = vec![];
            for _ in 0..3 {
                let mut b = vec![0u8; 2 * gate_bytes + dn_rb * h];
                for v in b.iter_mut() { *v = rnd() as u8; }
                let dg = half::f16::from_f32(0.002).to_bits().to_le_bytes();
                for o in (0..2 * gate_bytes).step_by(bbg) { b[o..o + 2].copy_from_slice(&dg); }
                for o in (2 * gate_bytes..2 * gate_bytes + dn_rb * h).step_by(bbd) { b[o..o + 2].copy_from_slice(&dg); }
                exps.push(b);
            }
            let x: Vec<f32> = (0..t * h).map(|_| (rnd() % 2001) as f32 / 1000.0 - 1.0).collect();
            let rows = [vec![0usize, 2], vec![1], vec![0, 1, 2]];
            let mut q = 0;
            let jobs: Vec<Job> = (0..3).map(|j| {
                let qs: Vec<usize> = rows[j].iter().map(|_| { q += 1; q - 1 }).collect();
                Job { e: GgExp { base: exps[j].as_ptr(), ty_gu: tg, ty_dn: td, gu_rb, dn_rb, gate_bytes }, rows: rows[j].clone(), qs }
            }).collect();
            let mut out = vec![0f32; q * h];
            forward(&pool, &jobs, &x, h, inter, out.as_mut_ptr());
            // reference
            for (j, job) in jobs.iter().enumerate() {
                let b = &exps[j];
                let mut wg = vec![0f32; inter * h];
                let mut wu = vec![0f32; inter * h];
                let mut wd = vec![0f32; h * inter];
                dequant(gg, &b[..gate_bytes], &mut wg).unwrap();
                dequant(gg, &b[gate_bytes..2 * gate_bytes], &mut wu).unwrap();
                dequant(gd, &b[2 * gate_bytes..], &mut wd).unwrap();
                for (c, &r) in job.rows.iter().enumerate() {
                    let xr = &x[r * h..(r + 1) * h];
                    let hv: Vec<f32> = (0..inter).map(|n| {
                        let g: f32 = (0..h).map(|i| wg[n * h + i] * xr[i]).sum();
                        let u: f32 = (0..h).map(|i| wu[n * h + i] * xr[i]).sum();
                        g / (1.0 + (-g).exp()) * u
                    }).collect();
                    let (mut num, mut den) = (0f64, 0f64);
                    for n in 0..h {
                        let y: f32 = (0..inter).map(|i| wd[n * inter + i] * hv[i]).sum();
                        let o = out[job.qs[c] * h + n];
                        num += ((o - y) as f64).powi(2);
                        den += (y as f64).powi(2);
                    }
                    let rel = (num / den.max(1e-30)).sqrt();
                    eprintln!("types {tg}/{td} job {j} row {r}: relative error {rel:.5}");
                    assert!(rel < 0.03, "types {tg}/{td} job {j} row {r}: relative error {rel:.4}");
                }
            }
        }
    }
}

#[cfg(test)]
mod bench {
    use super::*;

    /// cargo test --release -p bespoke-cpu gguf::bench -- --ignored --nocapture (on VENE)
    #[test]
    #[ignore]
    fn bench_dot_and_forward() {
        if !crate::has_vnni() {
            return;
        }
        let (h, inter) = (2560usize, 640usize);
        let mut s = 1u64;
        let mut rnd = |n: usize| -> Vec<u8> {
            (0..n).map(|_| { s = s.wrapping_mul(6364136223846793005).wrapping_add(1); (s >> 33) as u8 }).collect()
        };
        for (ty, bb, be) in [(T_IQ2_S, 82usize, 256usize), (T_IQ3_XXS, 98, 256), (T_IQ4_XS, 136, 256), (T_IQ4_NL, 18, 32), (T_Q2_0, 18, 64)] {
            let rb = h / be * bb;
            let w = rnd(rb * 256);
            let xq = vec![1i8; h];
            let xd = vec![0.01f32; h / 32];
            let xs = vec![32i32; h / 32];
            let xr = [XRow { q: xq.as_ptr(), d: xd.as_ptr(), s: xs.as_ptr() }];
            let mut acc = [0f32; 1];
            let t0 = std::time::Instant::now();
            for it in 0..20 {
                for r in 0..256 {
                    unsafe { dot_rows(ty, w.as_ptr().add(r * rb), h, &xr, &mut acc) };
                }
                let _ = it;
            }
            let ns = t0.elapsed().as_nanos() as f64 / (20.0 * 256.0 * (h / 32) as f64);
            println!("type {ty}: {ns:.2} ns per 32-value sub-block (single thread, T=1) {}", acc[0]);
        }
        // cold: 64 distinct IQ2_S + IQ4_NL experts (~128 MB, > L3) cycled one per call, 1 row
        {
            let gu_rb = h / 256 * 82;
            let dn_rb = inter / 32 * 18;
            let gate_bytes = gu_rb * inter;
            let ex: Vec<Vec<u8>> = (0..64).map(|_| rnd(2 * gate_bytes + dn_rb * h)).collect();
            let x = vec![0.1f32; h];
            let mut out = vec![0f32; h];
            let th: usize = std::env::var("BESPOKE_GQ_CPU_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(5);
            let pool = SpinPool::new(th);
            for rows in [1usize, 2] {
                let xr = vec![0.1f32; rows * h];
                let mut outr = vec![0f32; rows * h];
                let t0 = std::time::Instant::now();
                for i in 0..256 {
                    let b = &ex[i % 64];
                    let job = Job { e: GgExp { base: b.as_ptr(), ty_gu: T_IQ2_S, ty_dn: T_IQ4_NL, gu_rb, dn_rb, gate_bytes },
                                    rows: (0..rows).collect(), qs: (0..rows).collect() };
                    forward(&pool, std::slice::from_ref(&job), &xr, h, inter, outr.as_mut_ptr());
                }
                println!("cold expert, {rows} row(s), {th} threads: {:.0} us per expert", t0.elapsed().as_secs_f64() * 1e6 / 256.0);
                let b = &ex[0];
                let job = Job { e: GgExp { base: b.as_ptr(), ty_gu: T_IQ2_S, ty_dn: T_IQ4_NL, gu_rb, dn_rb, gate_bytes },
                                rows: (0..rows).collect(), qs: (0..rows).collect() };
                for _ in 0..8 { forward(&pool, std::slice::from_ref(&job), &xr, h, inter, outr.as_mut_ptr()); }
                let t0 = std::time::Instant::now();
                for _ in 0..256 { forward(&pool, std::slice::from_ref(&job), &xr, h, inter, outr.as_mut_ptr()); }
                println!("warm expert, {rows} row(s), {th} threads: {:.0} us per expert", t0.elapsed().as_secs_f64() * 1e6 / 256.0);
                let t0 = std::time::Instant::now();
                for _ in 0..256 { pool.run(&|_, _| {}); }
                println!("empty pool.run: {:.1} us", t0.elapsed().as_secs_f64() * 1e6 / 256.0);
            }
            let _ = (&x, &mut out);
        }
        // raw read bandwidth: 6 threads sum a 2 MB region of a 128 MB pool (cycled), as the cold expert pattern
        for huge in [false, true] {
            let pool_b: &mut [u8] = unsafe {
                let p = libc::mmap(std::ptr::null_mut(), 130 << 20, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0) as *mut u8;
                let p = p.add(p.align_offset(2 << 20));
                if huge { libc::madvise(p as *mut libc::c_void, 128 << 20, libc::MADV_HUGEPAGE); }
                std::slice::from_raw_parts_mut(p, 128 << 20)
            };
            pool_b.fill(1);
            let th: usize = std::env::var("BESPOKE_GQ_CPU_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(6);
            let pool = SpinPool::new(th);
            let sink = std::sync::atomic::AtomicU64::new(0);
            let t0 = std::time::Instant::now();
            for i in 0..256 {
                let base = pool_b.as_ptr() as usize + (i % 64) * (2 << 20);
                pool.run(&|tid, nt| unsafe {
                    let (a, b) = ((2 << 20) * tid / nt / 32 * 32, (2 << 20) * (tid + 1) / nt / 32 * 32);
                    let mut acc = _mm256_setzero_si256();
                    let mut o = a;
                    while o < b {
                        acc = _mm256_add_epi64(acc, _mm256_sad_epu8(_mm256_loadu_si256((base + o) as *const __m256i), _mm256_setzero_si256()));
                        o += 32;
                    }
                    sink.fetch_add(_mm256_extract_epi64(acc, 0) as u64, std::sync::atomic::Ordering::Relaxed);
                });
            }
            let us = t0.elapsed().as_secs_f64() * 1e6 / 256.0;
            println!("raw read 2 MB (huge pages {huge}), {th} threads: {us:.0} us ({:.1} GB/s) {}", 2.097152e6 / us / 1e3, sink.load(std::sync::atomic::Ordering::Relaxed) % 2);
        }
        // forward over 2 IQ2_S + IQ4_NL experts, 1 row, 1 vs 6 threads
        let gu_rb = h / 256 * 82;
        let dn_rb = inter / 32 * 18;
        let gate_bytes = gu_rb * inter;
        let ex: Vec<Vec<u8>> = (0..2).map(|_| rnd(2 * gate_bytes + dn_rb * h)).collect();
        let jobs: Vec<Job> = ex.iter().enumerate().map(|(i, b)| Job {
            e: GgExp { base: b.as_ptr(), ty_gu: T_IQ2_S, ty_dn: T_IQ4_NL, gu_rb, dn_rb, gate_bytes },
            rows: vec![0],
            qs: vec![i],
        }).collect();
        let x = vec![0.1f32; h];
        let mut out = vec![0f32; 2 * h];
        for th in [1usize, 6] {
            let pool = SpinPool::new(th);
            for _ in 0..5 { forward(&pool, &jobs, &x, h, inter, out.as_mut_ptr()); }
            let t0 = std::time::Instant::now();
            for _ in 0..50 { forward(&pool, &jobs, &x, h, inter, out.as_mut_ptr()); }
            println!("forward 2 experts, {th} threads: {:.0} µs per call", t0.elapsed().as_secs_f64() * 1e6 / 50.0);
        }
    }
}
