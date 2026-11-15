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
static G_KSIGNS: [u8; 128] = KSIGNS_IQ2XS;
static G_KV4: [i8; 16] = KVALUES_IQ4NL;

/// u8 × s8 dot products accumulated into 8 i32 lanes (`vpdpbusd`, AVX-VNNI, VEX-encoded).
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn dpbusd_acc(acc: __m256i, u: __m256i, s: __m256i) -> __m256i {
    let mut acc = acc;
    std::arch::asm!("{{vex}} vpdpbusd {acc}, {u}, {s}", acc = inout(ymm_reg) acc, u = in(ymm_reg) u, s = in(ymm_reg) s,
                    options(pure, nomem, nostack));
    acc
}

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
/// a sign source `sg` (x · sign(sg) by vpsignb) and the integer scale per i32 lane (lanes 0-3 = values 0-15).
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn unpack_sb(ty: u32, b: *const u8, ib: usize) -> (__m256i, __m256i, __m256i) {
    let one = _mm256_set1_epi8(1);
    match ty {
        T_IQ2_S => {
            let qh = *b.add(66 + ib) as usize;
            let qs = b.add(2 + 4 * ib);
            let g0 = *G_IQ2S.get_unchecked(*qs as usize | ((qh << 8) & 0x300));
            let g1 = *G_IQ2S.get_unchecked(*qs.add(1) as usize | ((qh << 6) & 0x300));
            let g2 = *G_IQ2S.get_unchecked(*qs.add(2) as usize | ((qh << 4) & 0x300));
            let g3 = *G_IQ2S.get_unchecked(*qs.add(3) as usize | ((qh << 2) & 0x300));
            let u = _mm256_set_epi64x(g3 as i64, g2 as i64, g1 as i64, g0 as i64);
            let sg = _mm256_or_si256(sign_mask32(rd32(b.add(34 + 4 * ib))), one);
            let sc = *b.add(74 + ib) as i32;
            let (s0, s1) = (2 * (sc & 15) + 1, 2 * (sc >> 4) + 1);
            (u, sg, _mm256_set_epi32(s1, s1, s1, s1, s0, s0, s0, s0))
        }
        T_IQ3_XXS => {
            let aux = rd32(b.add(66 + 4 * ib));
            let qs = b.add(2 + 8 * ib);
            let g = |j: usize| *G_IQ3XXS.get_unchecked(*qs.add(j) as usize) as i32;
            let u = _mm256_set_epi32(g(7), g(6), g(5), g(4), g(3), g(2), g(1), g(0));
            let s4 = *G_KSIGNS.get_unchecked((aux & 127) as usize) as u32
                | (*G_KSIGNS.get_unchecked(((aux >> 7) & 127) as usize) as u32) << 8
                | (*G_KSIGNS.get_unchecked(((aux >> 14) & 127) as usize) as u32) << 16
                | (*G_KSIGNS.get_unchecked(((aux >> 21) & 127) as usize) as u32) << 24;
            let sg = _mm256_or_si256(sign_mask32(s4), one);
            (u, sg, _mm256_set1_epi32(2 * (aux >> 28) as i32 + 1))
        }
        T_IQ4_XS => {
            let shv = u16::from_le_bytes([*b.add(2), *b.add(3)]) as i32;
            let ls = ((*b.add(4 + ib / 2) as i32 >> (4 * (ib % 2))) & 15) | (((shv >> (2 * ib)) & 3) << 4);
            let w = iq4_32(b.add(8 + 16 * ib));
            (_mm256_sign_epi8(w, w), w, _mm256_set1_epi32(ls - 32))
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

/// Activation block size for a weight type (the x quantization granularity): 256 for the super-block types (integer
/// accumulation over the super-block), 32 for IQ4_NL, 64 for Q2_0 (whose x is stored stride-4 permuted per 64).
pub fn qb_of(ty: u32) -> usize {
    match ty {
        T_IQ2_S | T_IQ3_XXS | T_IQ4_XS => 256,
        T_IQ4_NL => 32,
        _ => 64,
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

/// acc[r] += row · x_r for N rows; k values (the row's type sets the x layout, see qb_of).
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_n<const N: usize>(ty: u32, row: *const u8, k: usize, x: &[XRow], acc: &mut [f32]) {
    match ty {
        T_IQ2_S | T_IQ3_XXS | T_IQ4_XS => {
            let (bb, fac) = sb_layout(ty);
            let mut out = [0f32; N];
            for sbk in 0..k / 256 {
                let b = row.add(sbk * bb);
                let mut is = [_mm256_setzero_si256(); N];
                for ib in 0..8 {
                    let (u, sg, sc) = unpack_sb(ty, b, ib);
                    for r in 0..N {
                        let xv = _mm256_loadu_si256(x[r].q.add(sbk * 256 + ib * 32) as *const __m256i);
                        let p = dpbusd_acc(_mm256_setzero_si256(), u, _mm256_sign_epi8(xv, sg));
                        is[r] = _mm256_add_epi32(is[r], _mm256_mullo_epi32(p, sc));
                    }
                }
                let d = h16(b) * fac;
                for r in 0..N {
                    out[r] += hsum_i(is[r]) as f32 * d * *x[r].d.add(sbk);
                }
            }
            for r in 0..N {
                acc[r] += out[r];
            }
        }
        T_IQ4_NL => {
            // two blocks per step, two accumulator sets (one FMA chain per block was latency-bound)
            let tab = _mm_loadu_si128(G_KV4.as_ptr() as *const __m128i);
            let m4 = _mm_set1_epi8(15);
            let mut a = [_mm256_setzero_ps(); N];
            let mut a2 = [_mm256_setzero_ps(); N];
            let nb = k / 32;
            let mut blk = 0;
            while blk + 2 <= nb {
                let b = row.add(blk * 18);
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
            // value j of a 64-block at byte j/4, bits 2(j%4): (q >> 0 / 2 / 4 / 6) & 3 = values 4i / 4i+1 / 4i+2 / 4i+3,
            // matching x permuted stride-4 per 64; weight q - 1 → dot = Σ q·x − Σ x.
            let m3 = _mm256_set1_epi8(3);
            let (sh0, sh1) = (_mm256_set_epi64x(2, 2, 0, 0), _mm256_set_epi64x(6, 6, 4, 4));
            let mut a = [_mm256_setzero_ps(); N];
            let mut corr = [0f32; N];
            for blk in 0..k / 64 {
                let b = row.add(blk * 18);
                let v = _mm256_broadcastsi128_si256(_mm_loadu_si128(b.add(2) as *const __m128i));
                let w0 = _mm256_and_si256(_mm256_srlv_epi64(v, sh0), m3);
                let w1 = _mm256_and_si256(_mm256_srlv_epi64(v, sh1), m3);
                let d = h16(b);
                for r in 0..N {
                    let xp = x[r].q.add(blk * 64);
                    let p = dpbusd_acc(_mm256_setzero_si256(), w0, _mm256_loadu_si256(xp as *const __m256i));
                    let p = dpbusd_acc(p, w1, _mm256_loadu_si256(xp.add(32) as *const __m256i));
                    let f = d * *x[r].d.add(blk);
                    a[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(f), a[r]);
                    corr[r] += f * (*x[r].s.add(2 * blk) + *x[r].s.add(2 * blk + 1)) as f32;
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

#[target_feature(enable = "avx2,fma")]
unsafe fn quantize_avx2(ty: u32, x: &[f32], q: &mut [i8], d: &mut [f32], s: &mut [i32]) {
    let qb = qb_of(ty);
    let absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    let ones = _mm256_set1_epi8(1);
    let mut tmp = [0i8; 64];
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
            if ty == T_Q2_0 {
                _mm256_storeu_si256(tmp.as_mut_ptr().add(c % 64) as *mut __m256i, p);
                if c % 64 == 32 {
                    // stride-4 permute of the 64-block
                    let o = qo.add(c - 32);
                    for cl in 0..4 {
                        for i in 0..16 {
                            *o.add(16 * cl + i) = tmp[4 * i + cl];
                        }
                    }
                }
            } else {
                _mm256_storeu_si256(qo.add(c) as *mut __m256i, p);
            }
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
#[target_feature(enable = "avx2,fma,f16c")]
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

struct Raw<T>(*mut T);
unsafe impl<T> Send for Raw<T> {}
unsafe impl<T> Sync for Raw<T> {}

/// Gate / up rows per work unit (fine units: 80 per expert, so one or two experts still balance over 6 threads).
const GU_UNIT: usize = 8;

/// Every job's expert over its rows of x [t][h]: out[q][h] for each job's output slots. Two pool phases: gate / up
/// (work units of GU_UNIT rows of h), then down (each thread quantizes all of h for itself first: 640 values per row,
/// cheaper than a third barrier). All jobs of a post are one layer's (one type pair).
pub fn forward(pool: &SpinPool, jobs: &[Job], x: &[f32], h: usize, inter: usize, out: *mut f32) {
    if jobs.is_empty() {
        return;
    }
    let (ty_gu, ty_dn) = (jobs[0].e.ty_gu, jobs[0].e.ty_dn);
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
    pool.run(&|tid, nt| {
        let (a, b) = (n_gu * tid / nt, n_gu * (tid + 1) / nt);
        let hp = &hp;
        for i in a..b {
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
        }
    });
    let t_2 = std::time::Instant::now();
    let op = Raw(out);
    let n_dn = jobs.len() * h;
    pool.run(&|tid, nt| {
        let (a, b) = (n_dn * tid / nt, n_dn * (tid + 1) / nt);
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
    });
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

/// BESPOKE_CPU_PF=n: software prefetch n rows ahead (gate / up rows; 4n rows for the down) — 0 = off.
fn pf_rows() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("BESPOKE_CPU_PF").ok().and_then(|v| v.parse().ok()).unwrap_or(2))
}

#[inline]
unsafe fn prefetch(p: *const u8, len: usize) {
    let mut o = 0;
    while o < len {
        _mm_prefetch(p.add(o) as *const i8, _MM_HINT_T0);
        o += 64;
    }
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
            // xq in natural order (Q2_0's is stride-4 permuted per 64)
            let xn: Vec<f32> = (0..k)
                .map(|i| {
                    let p = if ty == T_Q2_0 { (i / 64) * 64 + 16 * (i % 4) + (i % 64) / 4 } else { i };
                    xq[p] as f32 * xd[i / qb]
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
