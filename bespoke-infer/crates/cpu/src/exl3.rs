//! EXL3 (mul1 codebook) experts on the CPU, AVX2 (WORKPLAN N.3b; cuda LOG L-037 reopen: "an AVX2 prototype reaches
//! ≤ 0.15 ms per expert"). Strata computes most decode misses on the CPU from the same weights the GPU uses; this is
//! that path for EXL3: the pinned expert store is read in place, nothing is re-encoded.
//!
//! A linear `y = x · W`, `W: [k, n]`, is stored as 16×16 tiles of a circular trellis bitstream (`words` u16 per tile,
//! u16 pairs read as little-endian u32, bits MSB-first). Trellis step p (0..256) is the 16-bit window ending at
//! `end_bit(p)`; its value is f16(byte_sum(w · 0x83DCD12D) · k_inv + bias) (exact in f32 + F16C: checked for all 1,021
//! sums), at tile cell `perm(p)` (exllamav3's tensor-core order). `y = H(H(x ∘ suh) · Ŵ) ∘ svh` with H the normalized
//! 128-point Hadamard per block.
//!
//! Vectorization: the 8 consecutive steps 8t..8t+7 cover rows {r0, r0+1, r0+8, r0+9} (r0 = 2·(t % 4)) × columns
//! {t/4, t/4 + 8}, and their windows lie within 64 bits of the stream, so one 64-bit load and two variable shifts give
//! all 8 states (no gathers). Accumulators per t, reduced over lanes once per output tile.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

pub const MUL1_MULT: u32 = 0x83DC_D12D;

/// One EXL3 linear in memory (host pointers into the expert store, or owned test data).
#[derive(Clone, Copy)]
pub struct Exl3Lin {
    pub trellis: *const u16,
    /// Input / output features.
    pub k: usize,
    pub n: usize,
    /// u16 words per tile: 16·K, or 16·KA + 8 for K = KA + 0.5.
    pub words: usize,
    pub suh: *const half::f16,
    pub svh: *const half::f16,
}

unsafe impl Send for Exl3Lin {}
unsafe impl Sync for Exl3Lin {}

/// Exclusive end bit of step `p` in a tile of `words` u16.
pub const fn end_bit(words: usize, p: usize) -> usize {
    if words % 16 == 0 {
        (p + 1) * (words / 16)
    } else {
        let ka = (words - 8) / 16;
        let bits2 = 2 * ka + 1;
        if p % 2 == 1 { (p + 1) / 2 * bits2 } else { p / 2 * bits2 + ka }
    }
}

/// In-place normalized Hadamard over each 128-block of `v`.
pub fn hadamard128_blocks(v: &mut [f32]) {
    for b in v.chunks_exact_mut(128) {
        let mut h = 1;
        while h < 128 {
            for i in (0..128).step_by(2 * h) {
                for j in i..i + h {
                    let (a, c) = (b[j], b[j + h]);
                    b[j] = a + c;
                    b[j + h] = a - c;
                }
            }
            h *= 2;
        }
        let s = 1.0 / (128f32).sqrt();
        for x in b {
            *x *= s;
        }
    }
}

/// Rotated inputs for `rows` rows of `x` (`rows × k`): H(x ∘ suh), then laid out per (row, input tile, t % 4) as the
/// 8-lane vectors the kernel multiplies with: lanes [x[r0], x[r0+1], x[r0+8], x[r0+9]] twice, r0 = 2·q.
pub fn prepare_x(lin: &Exl3Lin, x: &[f32], rows: usize) -> Vec<f32> {
    let k = lin.k;
    let mut out = vec![0f32; rows * (k / 16) * 4 * 8];
    let mut xr = vec![0f32; k];
    for r in 0..rows {
        for i in 0..k {
            xr[i] = x[r * k + i] * unsafe { *lin.suh.add(i) }.to_f32();
        }
        hadamard128_blocks(&mut xr);
        for kt in 0..k / 16 {
            for q in 0..4 {
                let r0 = 2 * q;
                let lanes = [r0, r0 + 1, r0 + 8, r0 + 9, r0, r0 + 1, r0 + 8, r0 + 9];
                let o = ((r * (k / 16) + kt) * 4 + q) * 8;
                for (j, &rr) in lanes.iter().enumerate() {
                    out[o + j] = xr[kt * 16 + rr];
                }
            }
        }
    }
    out
}

/// `y[r][n] = Σ_k xr[r][k] · Ŵ[k][n]` for output tiles `[nt0, nt1)` (inner basis: no output rotation), `xv` from
/// `prepare_x`, `y` holding `rows × n`. AVX2 + FMA + F16C required (`crate::has_avx2`).
pub fn gemv_inner(lin: &Exl3Lin, xv: &[f32], rows: usize, y: &mut [f32], nt0: usize, nt1: usize) {
    assert!(rows >= 1 && rows <= 8 && xv.len() >= rows * (lin.k / 16) * 32 && y.len() >= rows * lin.n);
    unsafe {
        match rows {
            1 => gemv_t::<1, 8>(lin, xv, y, nt0, nt1),
            2 => gemv_t::<2, 4>(lin, xv, y, nt0, nt1),
            3 => gemv_t::<3, 2>(lin, xv, y, nt0, nt1),
            4 => gemv_t::<4, 2>(lin, xv, y, nt0, nt1),
            5 => gemv_t::<5, 1>(lin, xv, y, nt0, nt1),
            6 => gemv_t::<6, 1>(lin, xv, y, nt0, nt1),
            7 => gemv_t::<7, 1>(lin, xv, y, nt0, nt1),
            _ => gemv_t::<8, 1>(lin, xv, y, nt0, nt1),
        }
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemv_t<const R: usize, const G: usize>(lin: &Exl3Lin, xv: &[f32], y: &mut [f32], nt0: usize, nt1: usize) {
    let _ = G;
    if nt1 <= nt0 {
        return;
    }
    let (kt_n, tn, wd) = (lin.k / 16, lin.n / 16, lin.words);
    let nw = wd / 2;
    let total = wd * 16;
    // Lane shifts (constant per bitrate: 8t is even) and each step group's start bit.
    let e0 = end_bit(wd, 0);
    let sh: [i64; 8] = std::array::from_fn(|j| 48 - (end_bit(wd, j) - e0) as i64);
    let sh_lo = _mm256_set_epi64x(sh[3], sh[2], sh[1], sh[0]);
    let sh_hi = _mm256_set_epi64x(sh[7], sh[6], sh[5], sh[4]);
    let s0: [usize; 32] = std::array::from_fn(|t| (end_bit(wd, 8 * t) + total - 16) % total);
    let m16 = _mm256_set1_epi64x(0xffff);
    let pack = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
    let mul = _mm256_set1_epi32(MUL1_MULT as i32);
    let m8 = _mm256_set1_epi32(0x00ff_00ff);
    let mlo = _mm256_set1_epi32(0xffff);
    let c1024 = _mm256_set1_epi32(1024);
    let k_inv = _mm256_set1_ps(half::f16::from_bits(0x1eee).to_f32());
    let k_bias = _mm256_set1_ps(half::f16::from_bits(0xc931).to_f32());
    let nn = nt1 - nt0;
    // Accumulators [tile][row][t] in memory (L1/L2): the tiles of one input row block are contiguous, so the input
    // tiles go outer and this thread's output tiles inner — sequential reads the prefetcher follows.
    let mut acc = vec![_mm256_setzero_ps(); nn * R * 8];
    let mut buf = vec![0u32; nw + 3];
    let mut chunks = [0u64; 32];
    for kt in 0..kt_n {
        let row_base = lin.trellis.add((kt * tn + nt0) * wd) as *const u32;
        for ni in 0..nn {
            let tile = row_base.add(ni * nw);
            for i in 0..nw {
                buf[i] = std::ptr::read_unaligned(tile.add(i));
            }
            buf[nw] = buf[0];
            buf[nw + 1] = buf[1];
            buf[nw + 2] = buf[2];
            for t in 0..32 {
                let s = s0[t];
                let (i, b) = (s >> 5, (s & 31) as u32);
                let hi = ((buf[i] as u64) << 32) | buf[i + 1] as u64;
                chunks[t] = if b == 0 { hi } else { (hi << b) | (buf[i + 2] >> (32 - b)) as u64 };
            }
            let a0 = acc.as_mut_ptr().add(ni * R * 8);
            // Steps 4c..4c+3 share columns (c, c + 8): their products are summed in registers, one accumulator per c.
            let mut part = [[_mm256_setzero_ps(); 8]; R];
            for t in 0..32 {
                let c = _mm256_set1_epi64x(chunks[t] as i64);
                let a = _mm256_and_si256(_mm256_srlv_epi64(c, sh_lo), m16);
                let bb = _mm256_and_si256(_mm256_srlv_epi64(c, sh_hi), m16);
                let w = _mm256_permutevar8x32_epi32(_mm256_or_si256(a, _mm256_slli_epi64(bb, 32)), pack);
                let p = _mm256_mullo_epi32(w, mul);
                let t1 = _mm256_add_epi32(_mm256_and_si256(p, m8), _mm256_and_si256(_mm256_srli_epi32(p, 8), m8));
                let sum = _mm256_add_epi32(_mm256_and_si256(t1, mlo), _mm256_srli_epi32(t1, 16));
                let f = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(sum, c1024)), k_inv, k_bias);
                let v = _mm256_cvtph_ps(_mm256_cvtps_ph::<0>(f));
                let q = t & 3;
                for r in 0..R {
                    let xo = ((r * kt_n + kt) * 4 + q) * 8;
                    part[r][t >> 2] = _mm256_fmadd_ps(v, _mm256_loadu_ps(xv.as_ptr().add(xo)), part[r][t >> 2]);
                }
            }
            for r in 0..R {
                for c in 0..8 {
                    let ap = a0.add(r * 8 + c);
                    *ap = _mm256_add_ps(*ap, part[r][c]);
                }
            }
        }
    }
    for ni in 0..nn {
        for r in 0..R {
            let mut cols = [0f32; 16];
            for c in 0..8 {
                let mut l = [0f32; 8];
                _mm256_storeu_ps(l.as_mut_ptr(), acc[(ni * R + r) * 8 + c]);
                cols[c] += l[0] + l[1] + l[2] + l[3];
                cols[c + 8] += l[4] + l[5] + l[6] + l[7];
            }
            let o = r * lin.n + (nt0 + ni) * 16;
            y[o..o + 16].copy_from_slice(&cols);
        }
    }
}

// ------------------------------------------------------------------------------------------------ integer path
// (WORKPLAN N.5a, after nasone32/Strata-EXL3-fork's CPU kernel.) A mul1 weight is f16(c1 · (1024 + s) + c0) with
// s = byte_sum(state · 0x83DCD12D) ∈ [0, 1020]; dropping the final f16 rounding, Σ_k w·x = c1 · Σ_k s·x + (1024 c1 + c0)
// · Σ_k x. With x quantized to int8 per 16-input tile, Σ s·x is one VNNI vpdpbusd per 8 steps: the 4 bytes of
// state · M (unsigned) against the step's x replicated in the 4 byte lanes (signed). No float decode, no f16 rounding.

/// Quantized rotated inputs: `xq` per (row, input tile, t % 4) 8 dwords, each the int8 of the lane's x (lanes as in
/// `prepare_x`) replicated in its 4 bytes; `sc` per (row, input tile) the int8 scale; `xs` per row Σ x (the rotated x).
pub struct Xq {
    pub xq: Vec<i8>,
    pub sc: Vec<f32>,
    pub xs: Vec<f32>,
    /// Per row c1 · 510 · (Σ x − Σ x̂): removes the quantization error's part carried by the byte sums' mean 510.
    pub corr: Vec<f32>,
}

pub fn prepare_xq(lin: &Exl3Lin, x: &[f32], rows: usize) -> Xq {
    let k = lin.k;
    let kt_n = k / 16;
    let mut q = Xq { xq: vec![0i8; rows * kt_n * 4 * 32], sc: vec![0f32; rows * kt_n], xs: vec![0f32; rows], corr: vec![0f32; rows] };
    let c1 = half::f16::from_bits(0x1eee).to_f32();
    let mut xr = vec![0f32; k];
    for r in 0..rows {
        for i in 0..k {
            xr[i] = x[r * k + i] * unsafe { *lin.suh.add(i) }.to_f32();
        }
        hadamard128_blocks(&mut xr);
        q.xs[r] = xr.iter().sum();
        for kt in 0..kt_n {
            let blk = &xr[kt * 16..kt * 16 + 16];
            let amax = blk.iter().fold(0f32, |a, &v| a.max(v.abs()));
            let s = if amax > 0.0 { amax / 127.0 } else { 1.0 };
            q.sc[r * kt_n + kt] = s;
            let deq: f32 = blk.iter().map(|&v| (v / s).round().clamp(-127.0, 127.0) * s).sum();
            q.corr[r] += c1 * 510.0 * (blk.iter().sum::<f32>() - deq);
            for qq in 0..4 {
                let r0 = 2 * qq;
                let lanes = [r0, r0 + 1, r0 + 8, r0 + 9, r0, r0 + 1, r0 + 8, r0 + 9];
                let o = ((r * kt_n + kt) * 4 + qq) * 32;
                for (j, &rr) in lanes.iter().enumerate() {
                    let v = (blk[rr] / s).round().clamp(-127.0, 127.0) as i8;
                    for b in 0..4 {
                        q.xq[o + 4 * j + b] = v;
                    }
                }
            }
        }
    }
    q
}

/// The integer twin of `gemv_inner` (inner basis, output tiles [nt0, nt1)). AVX2 + AVX-VNNI (`crate::has_vnni`).
pub fn gemv_inner_q8(lin: &Exl3Lin, x: &Xq, rows: usize, y: &mut [f32], nt0: usize, nt1: usize) {
    assert!(rows >= 1 && rows <= 8 && x.xq.len() >= rows * (lin.k / 16) * 128 && y.len() >= rows * lin.n);
    unsafe {
        match rows {
            1 => gemv_q8_t::<1>(lin, x, y, nt0, nt1),
            2 => gemv_q8_t::<2>(lin, x, y, nt0, nt1),
            3 => gemv_q8_t::<3>(lin, x, y, nt0, nt1),
            4 => gemv_q8_t::<4>(lin, x, y, nt0, nt1),
            5 => gemv_q8_t::<5>(lin, x, y, nt0, nt1),
            6 => gemv_q8_t::<6>(lin, x, y, nt0, nt1),
            7 => gemv_q8_t::<7>(lin, x, y, nt0, nt1),
            _ => gemv_q8_t::<8>(lin, x, y, nt0, nt1),
        }
    }
}

#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn gemv_q8_t<const R: usize>(lin: &Exl3Lin, x: &Xq, y: &mut [f32], nt0: usize, nt1: usize) {
    if nt1 <= nt0 {
        return;
    }
    let (kt_n, tn, wd) = (lin.k / 16, lin.n / 16, lin.words);
    let nw = wd / 2;
    let total = wd * 16;
    let e0 = end_bit(wd, 0);
    let sh: [i64; 8] = std::array::from_fn(|j| 48 - (end_bit(wd, j) - e0) as i64);
    let sh_lo = _mm256_set_epi64x(sh[3], sh[2], sh[1], sh[0]);
    let sh_hi = _mm256_set_epi64x(sh[7], sh[6], sh[5], sh[4]);
    let s0: [usize; 32] = std::array::from_fn(|t| (end_bit(wd, 8 * t) + total - 16) % total);
    let m16 = _mm256_set1_epi64x(0xffff);
    let pack = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
    let mul = _mm256_set1_epi32(MUL1_MULT as i32);
    let c1 = half::f16::from_bits(0x1eee).to_f32();
    let cb = 1024.0 * c1 + half::f16::from_bits(0xc931).to_f32();
    let nn = nt1 - nt0;
    let mut acc = vec![_mm256_setzero_ps(); nn * R * 8];
    let mut buf = vec![0u32; nw + 3];
    let mut chunks = [0u64; 32];
    for kt in 0..kt_n {
        let row_base = lin.trellis.add((kt * tn + nt0) * wd) as *const u32;
        let scl: [__m256; R] = std::array::from_fn(|r| _mm256_set1_ps(x.sc[r * kt_n + kt]));
        for ni in 0..nn {
            let tile = row_base.add(ni * nw);
            for i in 0..nw {
                buf[i] = std::ptr::read_unaligned(tile.add(i));
            }
            buf[nw] = buf[0];
            buf[nw + 1] = buf[1];
            buf[nw + 2] = buf[2];
            for t in 0..32 {
                let s = s0[t];
                let (i, b) = (s >> 5, (s & 31) as u32);
                let hi = ((buf[i] as u64) << 32) | buf[i + 1] as u64;
                chunks[t] = if b == 0 { hi } else { (hi << b) | (buf[i + 2] >> (32 - b)) as u64 };
            }
            let mut part = [[_mm256_setzero_si256(); 8]; R];
            for t in 0..32 {
                let c = _mm256_set1_epi64x(chunks[t] as i64);
                let a = _mm256_and_si256(_mm256_srlv_epi64(c, sh_lo), m16);
                let bb = _mm256_and_si256(_mm256_srlv_epi64(c, sh_hi), m16);
                let w = _mm256_permutevar8x32_epi32(_mm256_or_si256(a, _mm256_slli_epi64(bb, 32)), pack);
                let p = _mm256_mullo_epi32(w, mul);
                let q = t & 3;
                for r in 0..R {
                    let xo = ((r * kt_n + kt) * 4 + q) * 32;
                    let xv = _mm256_loadu_si256(x.xq.as_ptr().add(xo) as *const __m256i);
                    part[r][t >> 2] = _mm256_dpbusd_avx_epi32(part[r][t >> 2], p, xv);
                }
            }
            let a0 = acc.as_mut_ptr().add(ni * R * 8);
            for r in 0..R {
                for c in 0..8 {
                    let ap = a0.add(r * 8 + c);
                    *ap = _mm256_fmadd_ps(_mm256_cvtepi32_ps(part[r][c]), scl[r], *ap);
                }
            }
        }
    }
    for ni in 0..nn {
        for r in 0..R {
            let mut cols = [0f32; 16];
            for c in 0..8 {
                let mut l = [0f32; 8];
                _mm256_storeu_ps(l.as_mut_ptr(), acc[(ni * R + r) * 8 + c]);
                cols[c] += l[0] + l[1] + l[2] + l[3];
                cols[c + 8] += l[4] + l[5] + l[6] + l[7];
            }
            let o = r * lin.n + (nt0 + ni) * 16;
            for j in 0..16 {
                y[o + j] = c1 * cols[j] + cb * x.xs[r] + x.corr[r];
            }
        }
    }
}

// ---- row-based integer kernel for integer rates (N.5a; nasone32/Strata-EXL3-fork's avx2_swz2 method) ----
// A tile row (one input k, 16 output columns) is decoded as two 8-lane half-rows. Under the tensor-core order the
// half-row's states sit exactly K u32 words apart per column, so their first / second window words form one residue
// class mod K: with the tile's words in planar order (word w at 8·(w % K) + w / K, built per tile in registers'
// reach) each is one vpermd of one register, and the window shift is constant per half-row. The 4 product bytes of
// each state times that k's int8 x (one broadcast dword) are one vpdpbusd; accumulators are integer over each
// 128-input block (one int8 scale per block), corrected by −510·Σq (w = c1·(s − 510) + c1·1534 + c0).

/// Quantized rotated inputs for the row kernel: `dup` per (row, k) the int8 x replicated in 4 bytes; per (row, 16-input
/// tile) `sc` the scale and `sq` Σ q (per-16 scales: the kernel converts its integer sums per tile anyway; per-128
/// scales cost measurable accuracy, WORKLOG step 4); per row `xs` Σ x.
pub struct Xq128 {
    pub dup: Vec<i32>,
    pub sc: Vec<f32>,
    pub sq: Vec<i32>,
    pub xs: Vec<f32>,
}

/// Quantize one rotated 128-block (int8, a scale per 16): dup / sc / sq written at the block's place for row r.
/// Returns (Σ q unused, Σ x of the block).
unsafe fn quant_block16(blk: &[f32; 128], k: usize, r: usize, b: usize, dup: *mut i32, sc: *mut f32, sq: *mut i32) -> f32 {
    let kt_n = k / 16;
    let mut fs = 0f32;
    for sub in 0..8 {
        let v16 = &blk[sub * 16..sub * 16 + 16];
        let amax = v16.iter().fold(0f32, |a, &v| a.max(v.abs()));
        let s = if amax > 0.0 { amax / 127.0 } else { 1.0 };
        let inv = 1.0 / s;
        let mut sum = 0i32;
        for (j, &v) in v16.iter().enumerate() {
            let qi = (v * inv).round().clamp(-127.0, 127.0) as i32;
            sum += qi;
            fs += v;
            *dup.add(r * k + b * 128 + sub * 16 + j) = ((qi as u8 as u32) * 0x0101_0101) as i32;
        }
        *sc.add(r * kt_n + b * 8 + sub) = s;
        *sq.add(r * kt_n + b * 8 + sub) = sum;
    }
    fs
}

pub fn prepare_xq128(lin: &Exl3Lin, x: &[f32], rows: usize) -> Xq128 {
    let k = lin.k;
    let (nb, kt_n) = (k / 128, k / 16);
    let mut q = Xq128 { dup: vec![0; rows * k], sc: vec![0.0; rows * kt_n], sq: vec![0; rows * kt_n], xs: vec![0.0; rows] };
    for r in 0..rows {
        for b in 0..nb {
            let mut blk = [0f32; 128];
            for (j, v) in blk.iter_mut().enumerate() {
                *v = x[r * k + b * 128 + j] * unsafe { *lin.suh.add(b * 128 + j) }.to_f32();
            }
            hadamard128_blocks(&mut blk);
            q.xs[r] += unsafe { quant_block16(&blk, k, r, b, q.dup.as_mut_ptr(), q.sc.as_mut_ptr(), q.sq.as_mut_ptr()) };
        }
    }
    q
}

/// `prepare_xq128` with the (row, 128-block) pieces split across `pool` (the per-expert prep was ~30 µs serial).
pub fn prepare_xq128_par(pool: &crate::SpinPool, lin: &Exl3Lin, x: &[f32], rows: usize) -> Xq128 {
    let k = lin.k;
    let (nb, kt_n) = (k / 128, k / 16);
    let mut q = Xq128 { dup: vec![0; rows * k], sc: vec![0.0; rows * kt_n], sq: vec![0; rows * kt_n], xs: vec![0.0; rows] };
    let mut bsum = vec![0f32; rows * nb];
    {
        struct P(*mut i32, *mut f32, *mut i32, *mut f32);
        unsafe impl Sync for P {}
        let pp = P(q.dup.as_mut_ptr(), q.sc.as_mut_ptr(), q.sq.as_mut_ptr(), bsum.as_mut_ptr());
        let total = rows * nb;
        pool.run(&|i, n| {
            let pp = &pp;
            for job in total * i / n..total * (i + 1) / n {
                let (r, b) = (job / nb, job % nb);
                let mut blk = [0f32; 128];
                for (j, v) in blk.iter_mut().enumerate() {
                    *v = x[r * k + b * 128 + j] * unsafe { *lin.suh.add(b * 128 + j) }.to_f32();
                }
                hadamard128_blocks(&mut blk);
                unsafe { *pp.3.add(job) = quant_block16(&blk, k, r, b, pp.0, pp.1, pp.2) };
            }
        });
    }
    for r in 0..rows {
        q.xs[r] = bsum[r * nb..(r + 1) * nb].iter().sum();
    }
    q
}

/// Per half-row (row 0..16, half 0..1): planar register / lane vector of its first and second window words, and the
/// shift. Built from `end_bit` for an integer rate (words % 16 == 0); None if the planar property does not hold.
struct RowPlan {
    ra: [usize; 32],
    rb: [usize; 32],
    la: [[i32; 8]; 32],
    lb: [[i32; 8]; 32],
    sh: [u32; 32],
}

fn row_plan(words: usize) -> Option<RowPlan> {
    if words % 16 != 0 {
        return None;
    }
    let p = row_plan_c(words);
    if p.ok { Some(RowPlan { ra: p.ra, rb: p.rb, la: p.la, lb: p.lb, sh: p.sh }) } else { None }
}

/// `row_plan` as a const fn (evaluated per K at compile time by the kernel).
struct RowPlanC {
    ok: bool,
    ra: [usize; 32],
    rb: [usize; 32],
    la: [[i32; 8]; 32],
    lb: [[i32; 8]; 32],
    sh: [u32; 32],
}

const fn ident(l: &[[i32; 8]; 32]) -> [bool; 32] {
    let mut o = [false; 32];
    let mut i = 0;
    while i < 32 {
        let mut ok = true;
        let mut c = 0;
        while c < 8 {
            if l[i][c] != c as i32 {
                ok = false;
            }
            c += 1;
        }
        o[i] = ok;
        i += 1;
    }
    o
}

const fn row_plan_c(words: usize) -> RowPlanC {
    let kk = words / 16;
    let w32 = words / 2;
    let total = words * 16;
    let mut inv = [0usize; 256];
    let mut t = 0;
    while t < 32 {
        let (r0, c0) = ((t % 4) * 2, t / 4);
        let rr = [r0, r0 + 1, r0 + 8, r0 + 9, r0, r0 + 1, r0 + 8, r0 + 9];
        let cc = [c0, c0, c0, c0, c0 + 8, c0 + 8, c0 + 8, c0 + 8];
        let mut j = 0;
        while j < 8 {
            inv[rr[j] * 16 + cc[j]] = t * 8 + j;
            j += 1;
        }
        t += 1;
    }
    let mut p = RowPlanC { ok: words % 16 == 0 && kk > 0, ra: [0; 32], rb: [0; 32], la: [[0; 8]; 32], lb: [[0; 8]; 32], sh: [0; 32] };
    if !p.ok {
        return p;
    }
    let mut hr = 0;
    while hr < 32 {
        let (row, half) = (hr / 2, hr % 2);
        let mut c = 0;
        while c < 8 {
            let step = inv[row * 16 + half * 8 + c];
            let b1 = end_bit(words, step) + total;
            let b0 = b1 - 16;
            let (wa, wb) = ((b0 / 32) % w32, ((b1 - 1) / 32) % w32);
            let sh = (((b1 - 1) / 32 + 1) * 32 - b1) as u32;
            if c == 0 {
                p.ra[hr] = wa % kk;
                p.rb[hr] = wb % kk;
                p.sh[hr] = sh;
            } else if wa % kk != p.ra[hr] || wb % kk != p.rb[hr] || sh != p.sh[hr] {
                p.ok = false;
            }
            p.la[hr][c] = (wa / kk) as i32;
            p.lb[hr][c] = (wb / kk) as i32;
            c += 1;
        }
        hr += 1;
    }
    p
}

#[allow(dead_code)]
fn row_plan_old(words: usize) -> Option<RowPlan> {
    if words % 16 != 0 {
        return None;
    }
    let kk = words / 16; // K: u32 words per column step; tile = 8K u32
    let w32 = words / 2;
    let total = words * 16;
    // inverse tensor-core permutation: cell (row, col) -> step p
    let mut inv = [0usize; 256];
    for t in 0..32 {
        let (r0, c0) = ((t % 4) * 2, t / 4);
        let cells = [(r0, c0), (r0 + 1, c0), (r0 + 8, c0), (r0 + 9, c0), (r0, c0 + 8), (r0 + 1, c0 + 8), (r0 + 8, c0 + 8), (r0 + 9, c0 + 8)];
        for (j, &(r, c)) in cells.iter().enumerate() {
            inv[r * 16 + c] = t * 8 + j;
        }
    }
    let mut p = RowPlan { ra: [0; 32], rb: [0; 32], la: [[0; 8]; 32], lb: [[0; 8]; 32], sh: [0; 32] };
    for row in 0..16 {
        for half in 0..2 {
            let hr = row * 2 + half;
            for c in 0..8 {
                let step = inv[row * 16 + half * 8 + c];
                let b1 = end_bit(words, step) + total;
                let b0 = b1 - 16;
                let (wa, wb) = ((b0 / 32) % w32, ((b1 - 1) / 32) % w32);
                let sh = (((b1 - 1) / 32 + 1) * 32 - b1) as u32;
                if c == 0 {
                    p.ra[hr] = wa % kk;
                    p.rb[hr] = wb % kk;
                    p.sh[hr] = sh;
                } else if wa % kk != p.ra[hr] || wb % kk != p.rb[hr] || sh != p.sh[hr] {
                    return None;
                }
                p.la[hr][c] = (wa / kk) as i32;
                p.lb[hr][c] = (wb / kk) as i32;
            }
        }
    }
    Some(p)
}

/// Row-kernel GEMV for integer rates (K = words / 16 ≤ 8), inner basis, output tiles [nt0, nt1). AVX2 + AVX-VNNI.
/// Returns false (nothing done) for a half-integer rate.
pub fn gemv_inner_q8r(lin: &Exl3Lin, x: &Xq128, rows: usize, y: &mut [f32], nt0: usize, nt1: usize) -> bool {
    if lin.words % 16 == 8 && std::env::var("BESPOKE_CPU_HB").as_deref() != Ok("0") {
        assert!(rows >= 1 && rows <= 8 && lin.k % 128 == 0 && y.len() >= rows * lin.n);
        macro_rules! by_rows_hb {
            ($w:literal) => {
                match rows {
                    1 => gemv_q8h_t::<$w, 1>(lin, x, y, nt0, nt1),
                    2 => gemv_q8h_t::<$w, 2>(lin, x, y, nt0, nt1),
                    3 => gemv_q8h_t::<$w, 3>(lin, x, y, nt0, nt1),
                    4 => gemv_q8h_t::<$w, 4>(lin, x, y, nt0, nt1),
                    5 => gemv_q8h_t::<$w, 5>(lin, x, y, nt0, nt1),
                    6 => gemv_q8h_t::<$w, 6>(lin, x, y, nt0, nt1),
                    7 => gemv_q8h_t::<$w, 7>(lin, x, y, nt0, nt1),
                    _ => gemv_q8h_t::<$w, 8>(lin, x, y, nt0, nt1),
                }
            };
        }
        unsafe {
            match lin.words {
                24 => by_rows_hb!(24),
                40 => by_rows_hb!(40),
                56 => by_rows_hb!(56),
                72 => by_rows_hb!(72),
                _ => return false,
            }
        }
        return true;
    }
    let Some(plan) = row_plan(lin.words) else { return false };
    assert!(rows >= 1 && rows <= 8 && lin.k % 128 == 0 && y.len() >= rows * lin.n);
    macro_rules! by_rows {
        ($kk:literal) => {
            match rows {
                1 => gemv_q8r_t::<$kk, 1>(lin, &plan, x, y, nt0, nt1),
                2 => gemv_q8r_t::<$kk, 2>(lin, &plan, x, y, nt0, nt1),
                3 => gemv_q8r_t::<$kk, 3>(lin, &plan, x, y, nt0, nt1),
                4 => gemv_q8r_t::<$kk, 4>(lin, &plan, x, y, nt0, nt1),
                5 => gemv_q8r_t::<$kk, 5>(lin, &plan, x, y, nt0, nt1),
                6 => gemv_q8r_t::<$kk, 6>(lin, &plan, x, y, nt0, nt1),
                7 => gemv_q8r_t::<$kk, 7>(lin, &plan, x, y, nt0, nt1),
                _ => gemv_q8r_t::<$kk, 8>(lin, &plan, x, y, nt0, nt1),
            }
        };
    }
    unsafe {
        match lin.words / 16 {
            2 => by_rows!(2),
            3 => by_rows!(3),
            4 => by_rows!(4),
            5 => by_rows!(5),
            6 => by_rows!(6),
            7 => by_rows!(7),
            8 => by_rows!(8),
            _ => return false,
        }
    }
    true
}

#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn gemv_q8r_t<const KK: usize, const R: usize>(lin: &Exl3Lin, _plan: &RowPlan, x: &Xq128, y: &mut [f32], nt0: usize, nt1: usize) {
    let _plan: &RowPlanC = &const { row_plan_c(16 * KK) };
    struct P<const K: usize>;
    impl<const K: usize> P<K> {
        const PLAN: RowPlanC = row_plan_c(16 * K);
        const IDA: [bool; 32] = ident(&Self::PLAN.la);
        const IDB: [bool; 32] = ident(&Self::PLAN.lb);
    }
    #[allow(non_snake_case)]
    let (PLAN, IDA, IDB) = (P::<KK>::PLAN, P::<KK>::IDA, P::<KK>::IDB);
    let (k, kt_n, tn, wd) = (lin.k, lin.k / 16, lin.n / 16, lin.words);
    debug_assert_eq!(wd, 16 * KK);
    let kk = KK;
    let w32 = 8 * KK;
    let _nb = k / 128;
    static PF: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let pf = *PF.get_or_init(|| std::env::var("BESPOKE_CPU_PF").ok().and_then(|v| v.parse().ok()).unwrap_or(6));
    let mul = _mm256_set1_epi32(MUL1_MULT as i32);
    let m16 = _mm256_set1_epi32(0xffff);
    let c1 = half::f16::from_bits(0x1eee).to_f32();
    let cb = 1534.0 * c1 + half::f16::from_bits(0xc931).to_f32();
    // Planar build in registers (no store-forwarding stalls): planar register j, lane l = natural word j + K·l, i.e.
    // natural register (j + K·l) / 8, lane (j + K·l) % 8 — one vpermd per source register, blended by lane.
    let pidx: [[__m256i; KK]; KK] = std::array::from_fn(|j| {
        std::array::from_fn(|src| {
            let v: [i32; 8] = std::array::from_fn(|l| ((j + KK * l) % 8) as i32);
            let _ = src;
            _mm256_loadu_si256(v.as_ptr() as *const __m256i)
        })
    });
    let pmask: [[__m256i; KK]; KK] = std::array::from_fn(|j| {
        std::array::from_fn(|src| {
            let v: [i32; 8] = std::array::from_fn(|l| if (j + KK * l) / 8 == src { -1 } else { 0 });
            _mm256_loadu_si256(v.as_ptr() as *const __m256i)
        })
    });
    // Streaming order (N.5a): input-tile rows outermost, this call's output tiles contiguous within each row, so every
    // read is a sequential run of the native layout (one output tile at a time walked a 3.8 KB k-stride, latency-bound
    // at ~15 GB/s). Per tile the integer sums go once into float accumulators [tile][row][half] (L1); the −510 part of
    // the correction is one constant per row.
    let nn = nt1.saturating_sub(nt0);
    if nn == 0 {
        return;
    }
    let mut accm = vec![_mm256_setzero_ps(); nn * R * 2];
    let rowb = (nn * wd * 2 + 63) / 64; // cache lines per input-tile row of this call
    for kt in 0..kt_n {
        let fsc: [__m256; R] = std::array::from_fn(|r| _mm256_set1_ps(c1 * x.sc[r * kt_n + kt]));
        let row_base = lin.trellis.add((kt * tn + nt0) * wd);
        if kt + 2 < kt_n && pf > 0 {
            let nx = lin.trellis.add(((kt + 2) * tn + nt0) * wd) as *const i8;
            for l in 0..rowb {
                _mm_prefetch::<_MM_HINT_T0>(nx.add(64 * l));
            }
        }
        for ni in 0..nn {
            let tile = row_base.add(ni * wd) as *const __m256i;
            let mut acc = [[_mm256_setzero_si256(); 4]; R];
            let nat: [__m256i; KK] = std::array::from_fn(|i| _mm256_loadu_si256(tile.add(i)));
            let preg: [__m256i; KK] = std::array::from_fn(|j| {
                let mut v = _mm256_setzero_si256();
                for src in 0..KK {
                    let p = _mm256_permutevar8x32_epi32(nat[src], pidx[j][src]);
                    v = _mm256_blendv_epi8(v, p, pmask[j][src]);
                }
                v
            });
            let _ = (kk, w32);
                // All 32 half-rows expanded with literal indices: the const plan folds (register choice, lanes, shift,
                // single-word windows), the tile stays in registers. Even / odd rows accumulate separately (latency).
                macro_rules! hrow {
                    ($row:literal, $half:literal) => {{
                        const HR: usize = $row * 2 + $half;
                        let bw = if PLAN.lb[HR][0] == 0 && PLAN.lb[HR][7] == 7 && IDB[HR] {
                            preg[PLAN.rb[HR]]
                        } else {
                            _mm256_permutevar8x32_epi32(preg[PLAN.rb[HR]], _mm256_loadu_si256(PLAN.lb[HR].as_ptr() as *const __m256i))
                        };
                        let codes = if PLAN.sh[HR] <= 16 {
                            _mm256_and_si256(_mm256_srl_epi32(bw, _mm_cvtsi32_si128(PLAN.sh[HR] as i32)), m16)
                        } else {
                            let a = if IDA[HR] {
                                preg[PLAN.ra[HR]]
                            } else {
                                _mm256_permutevar8x32_epi32(preg[PLAN.ra[HR]], _mm256_loadu_si256(PLAN.la[HR].as_ptr() as *const __m256i))
                            };
                            _mm256_and_si256(
                                _mm256_or_si256(
                                    _mm256_srl_epi32(bw, _mm_cvtsi32_si128(PLAN.sh[HR] as i32)),
                                    _mm256_sll_epi32(a, _mm_cvtsi32_si128(32 - PLAN.sh[HR] as i32)),
                                ),
                                m16,
                            )
                        };
                        let pr = _mm256_mullo_epi32(codes, mul);
                        let kx = kt * 16 + $row;
                        for r in 0..R {
                            let xv = _mm256_set1_epi32(*x.dup.get_unchecked(r * k + kx));
                            acc[r][$half * 2 + ($row & 1)] = _mm256_dpbusd_avx_epi32(acc[r][$half * 2 + ($row & 1)], pr, xv);
                        }
                    }};
                }
                macro_rules! rows {
                    ($($row:literal)*) => { $( hrow!($row, 0); hrow!($row, 1); )* };
                }
                rows!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15);
            for r in 0..R {
                for half in 0..2 {
                    let si = _mm256_add_epi32(acc[r][half * 2], acc[r][half * 2 + 1]);
                    let a = accm.as_mut_ptr().add((ni * R + r) * 2 + half);
                    *a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(si), fsc[r], *a);
                }
            }
        }
    }
    for r in 0..R {
        let mut c510 = 0f32;
        for t in 0..kt_n {
            c510 += x.sc[r * kt_n + t] * x.sq[r * kt_n + t] as f32;
        }
        let off = _mm256_set1_ps(cb * x.xs[r] - c1 * 510.0 * c510);
        for ni in 0..nn {
            let o = r * lin.n + (nt0 + ni) * 16;
            _mm256_storeu_ps(y.as_mut_ptr().add(o), _mm256_add_ps(accm[(ni * R + r) * 2], off));
            _mm256_storeu_ps(y.as_mut_ptr().add(o + 8), _mm256_add_ps(accm[(ni * R + r) * 2 + 1], off));
        }
    }
}

// ---- half-integer rates (K = KA + 0.5; N.5a) ----
// A column step is 32 states = 16·(2KA + 1) bits = (2KA + 1) u16: integral in u16 units though not in u32. Per tile the
// u16 stream is restored to MSB-first order in an L1 buffer (S[j] = u16[j ^ 1]: our u32 words are little-endian pairs
// read MSB-first), with a wrap copy; a half-row's 8 windows then sit at S[j0 + (2KA + 1)·c] with one constant offset
// o = b0 % 16, read by one AVX2 gather of the u32 at u16 index j (little-endian: S[j] | S[j + 1] << 16), a 16-bit
// rotate and a constant shift. The rest is the row kernel's (mullo, vpdpbusd, per-16 scales, −510 correction).

/// Per half-row of a half-integer tile: the u16 index of column 0's window start and the shift (16 − o) & 15.
struct HbPlan {
    ok: bool,
    j0: [i32; 32],
    sh: [i32; 32],
    step: i32,
}

const fn hb_plan(words: usize) -> HbPlan {
    let mut p = HbPlan { ok: words % 16 == 8, j0: [0; 32], sh: [0; 32], step: 0 };
    if !p.ok {
        return p;
    }
    let total = words * 16;
    let step16 = (words - 8) / 8 + 1; // 2KA + 1
    p.step = step16 as i32;
    let mut inv = [0usize; 256];
    let mut t = 0;
    while t < 32 {
        let (r0, c0) = ((t % 4) * 2, t / 4);
        let rr = [r0, r0 + 1, r0 + 8, r0 + 9, r0, r0 + 1, r0 + 8, r0 + 9];
        let cc = [c0, c0, c0, c0, c0 + 8, c0 + 8, c0 + 8, c0 + 8];
        let mut j = 0;
        while j < 8 {
            inv[rr[j] * 16 + cc[j]] = t * 8 + j;
            j += 1;
        }
        t += 1;
    }
    let mut hr = 0;
    while hr < 32 {
        let (row, half) = (hr / 2, hr % 2);
        let mut c = 0;
        while c < 8 {
            let b0 = (end_bit(words, inv[row * 16 + half * 8 + c]) + total - 16) % total;
            let (j, o) = (b0 / 16, b0 % 16);
            if c == 0 {
                p.j0[hr] = j as i32;
                p.sh[hr] = ((16 - o) % 16) as i32;
                // o == 0: the window is S[j] alone = the high half after the rotate, shift 16; encoded as 16
                if o == 0 {
                    p.sh[hr] = 16;
                }
            } else {
                let exp_j = (p.j0[hr] as usize + c * step16) % words;
                let sh_c = if o == 0 { 16 } else { (16 - o) % 16 };
                if j != exp_j || sh_c as i32 != p.sh[hr] {
                    p.ok = false;
                }
            }
            c += 1;
        }
        hr += 1;
    }
    p
}

#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn gemv_q8h_t<const WORDS: usize, const R: usize>(lin: &Exl3Lin, x: &Xq128, y: &mut [f32], nt0: usize, nt1: usize) {
    struct P<const W: usize>;
    impl<const W: usize> P<W> {
        const PLAN: HbPlan = hb_plan(W);
    }
    #[allow(non_snake_case)]
    let PLAN = P::<WORDS>::PLAN;
    let (k, kt_n, tn) = (lin.k, lin.k / 16, lin.n / 16);
    debug_assert!(PLAN.ok && lin.words == WORDS);
    let mul = _mm256_set1_epi32(MUL1_MULT as i32);
    let m16 = _mm256_set1_epi32(0xffff);
    let c1 = half::f16::from_bits(0x1eee).to_f32();
    let cb = 1534.0 * c1 + half::f16::from_bits(0xc931).to_f32();
    let nn = nt1.saturating_sub(nt0);
    if nn == 0 {
        return;
    }
    // S-order buffer: WORDS u16 + wrap (8 more), as u32 for the vector writes
    let mut sbuf = [0u32; 64];
    let jv: [__m256i; 32] = std::array::from_fn(|hr| {
        let v: [i32; 8] = std::array::from_fn(|c| ((PLAN.j0[hr] as usize + c * PLAN.step as usize) % WORDS) as i32);
        _mm256_loadu_si256(v.as_ptr() as *const __m256i)
    });
    let mut accm = vec![_mm256_setzero_ps(); nn * R * 2];
    for kt in 0..kt_n {
        let fsc: [__m256; R] = std::array::from_fn(|r| _mm256_set1_ps(c1 * x.sc[r * kt_n + kt]));
        let row_base = lin.trellis.add((kt * tn + nt0) * WORDS);
        for ni in 0..nn {
            let tile = row_base.add(ni * WORDS) as *const u32;
            // S[j] = u16[j ^ 1] <=> as u32 pairs: rotate each word by 16
            for w in 0..WORDS / 2 {
                sbuf[w] = std::ptr::read_unaligned(tile.add(w)).rotate_left(16);
            }
            for w in 0..4 {
                sbuf[WORDS / 2 + w] = sbuf[w];
            }
            let base = sbuf.as_ptr() as *const i32;
            let mut acc = [[_mm256_setzero_si256(); 4]; R];
            macro_rules! hrow {
                ($row:literal, $half:literal) => {{
                    const HR: usize = $row * 2 + $half;
                    // u32 at u16 index j (scale 2): S[j] | S[j + 1] << 16; rotate -> S[j] << 16 | S[j + 1]
                    let g = _mm256_i32gather_epi32::<2>(base, jv[HR]);
                    let v = _mm256_or_si256(_mm256_slli_epi32::<16>(g), _mm256_srli_epi32::<16>(g));
                    let codes = _mm256_and_si256(_mm256_srl_epi32(v, _mm_cvtsi32_si128(PLAN.sh[HR])), m16);
                    let pr = _mm256_mullo_epi32(codes, mul);
                    let kx = kt * 16 + $row;
                    for r in 0..R {
                        let xv = _mm256_set1_epi32(*x.dup.get_unchecked(r * k + kx));
                        acc[r][$half * 2 + ($row & 1)] = _mm256_dpbusd_avx_epi32(acc[r][$half * 2 + ($row & 1)], pr, xv);
                    }
                }};
            }
            macro_rules! rows {
                ($($row:literal)*) => { $( hrow!($row, 0); hrow!($row, 1); )* };
            }
            rows!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15);
            for r in 0..R {
                for half in 0..2 {
                    let si = _mm256_add_epi32(acc[r][half * 2], acc[r][half * 2 + 1]);
                    let a = accm.as_mut_ptr().add((ni * R + r) * 2 + half);
                    *a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(si), fsc[r], *a);
                }
            }
        }
    }
    for r in 0..R {
        let mut c510 = 0f32;
        for t in 0..kt_n {
            c510 += x.sc[r * kt_n + t] * x.sq[r * kt_n + t] as f32;
        }
        let off = _mm256_set1_ps(cb * x.xs[r] - c1 * 510.0 * c510);
        for ni in 0..nn {
            let o = r * lin.n + (nt0 + ni) * 16;
            _mm256_storeu_ps(y.as_mut_ptr().add(o), _mm256_add_ps(accm[(ni * R + r) * 2], off));
            _mm256_storeu_ps(y.as_mut_ptr().add(o + 8), _mm256_add_ps(accm[(ni * R + r) * 2 + 1], off));
        }
    }
}

/// Output rotation in place: y ← H(y) ∘ svh, per row.
pub fn finish(lin: &Exl3Lin, y: &mut [f32], rows: usize) {
    for r in 0..rows {
        let yr = &mut y[r * lin.n..(r + 1) * lin.n];
        hadamard128_blocks(yr);
        for (i, v) in yr.iter_mut().enumerate() {
            *v *= unsafe { *lin.svh.add(i) }.to_f32();
        }
    }
}

/// One routed expert (gate, up, down) for `rows` rows of `x` (`rows × h`) into `out` (`rows × h`), with `pool`'s
/// threads splitting each projection's output tiles. `scratch` is reused between calls.
pub struct Exl3Expert {
    pub gate: Exl3Lin,
    pub up: Exl3Lin,
    pub down: Exl3Lin,
}

impl Exl3Expert {
    pub fn forward(&self, pool: &crate::SpinPool, x: &[f32], rows: usize, out: &mut [f32]) {
        let (h, f) = (self.gate.k, self.gate.n);
        let xg = prepare_x(&self.gate, x, rows);
        let xu = if self.up.suh == self.gate.suh { None } else { Some(prepare_x(&self.up, x, rows)) };
        let xu = xu.as_deref().unwrap_or(&xg);
        let mut g = vec![0f32; rows * f];
        let mut u = vec![0f32; rows * f];
        let tiles = f / 16;
        {
            let (gp, up) = (SendPtr(g.as_mut_ptr()), SendPtr(u.as_mut_ptr()));
            pool.run(&|i, n| {
                // Gate tiles then up tiles, split evenly across the pool.
                let all = 2 * tiles;
                let (a, b) = (all * i / n, all * (i + 1) / n);
                let (gp, up) = (&gp, &up);
                for (lo, hi, which) in [(a.min(tiles), b.min(tiles), 0), (a.max(tiles) - tiles, b.max(tiles) - tiles, 1)] {
                    if lo < hi {
                        let (lin, xs, yp) = if which == 0 { (&self.gate, &xg[..], gp.0) } else { (&self.up, xu, up.0) };
                        let y = unsafe { std::slice::from_raw_parts_mut(yp, rows * f) };
                        gemv_inner(lin, xs, rows, y, lo, hi);
                    }
                }
            });
        }
        finish(&self.gate, &mut g, rows);
        finish(&self.up, &mut u, rows);
        for (a, &b) in g.iter_mut().zip(&u) {
            *a = *a / (1.0 + (-*a).exp()) * b;
        }
        let xd = prepare_x(&self.down, &g, rows);
        let dt = h / 16;
        {
            let op = SendPtr(out.as_mut_ptr());
            pool.run(&|i, n| {
                let (lo, hi) = (dt * i / n, dt * (i + 1) / n);
                if lo < hi {
                    let y = unsafe { std::slice::from_raw_parts_mut((&op).0, rows * h) };
                    gemv_inner(&self.down, &xd, rows, y, lo, hi);
                }
            });
        }
        finish(&self.down, out, rows);
    }

    /// `forward` on the integer path (int8 activations; N.5a): the row kernel for integer rates, the step kernel for
    /// half-integer ones.
    pub fn forward_q8(&self, pool: &crate::SpinPool, x: &[f32], rows: usize, out: &mut [f32]) {
        let (h, f) = (self.gate.k, self.gate.n);
        let tm = PhaseTimer::new();
        let pg = QPrep::new(pool, &self.gate, x, rows);
        let pu = if self.up.suh == self.gate.suh && self.up.words == self.gate.words { None } else { Some(QPrep::new(pool, &self.up, x, rows)) };
        let pu = pu.as_ref().unwrap_or(&pg);
        tm.mark(0);
        let mut g = vec![0f32; rows * f];
        let mut u = vec![0f32; rows * f];
        let tiles = f / 16;
        {
            let (gp, up) = (SendPtr(g.as_mut_ptr()), SendPtr(u.as_mut_ptr()));
            pool.run(&|i, n| {
                let all = 2 * tiles;
                let (a, b) = (all * i / n, all * (i + 1) / n);
                let (gp, up) = (&gp, &up);
                for (lo, hi, which) in [(a.min(tiles), b.min(tiles), 0), (a.max(tiles) - tiles, b.max(tiles) - tiles, 1)] {
                    if lo < hi {
                        let (lin, xs, yp) = if which == 0 { (&self.gate, &pg, gp.0) } else { (&self.up, pu, up.0) };
                        let y = unsafe { std::slice::from_raw_parts_mut(yp, rows * f) };
                        xs.gemv(lin, rows, y, lo, hi);
                    }
                }
            });
        }
        tm.mark(1);
        finish(&self.gate, &mut g, rows);
        finish(&self.up, &mut u, rows);
        for (a, &b) in g.iter_mut().zip(&u) {
            *a = *a / (1.0 + (-*a).exp()) * b;
        }
        tm.mark(2);
        let pd = QPrep::new(pool, &self.down, &g, rows);
        tm.mark(3);
        let dt = h / 16;
        {
            let op = SendPtr(out.as_mut_ptr());
            pool.run(&|i, n| {
                let (lo, hi) = (dt * i / n, dt * (i + 1) / n);
                if lo < hi {
                    let y = unsafe { std::slice::from_raw_parts_mut((&op).0, rows * h) };
                    pd.gemv(&self.down, rows, y, lo, hi);
                }
            });
        }
        tm.mark(4);
        finish(&self.down, out, rows);
        tm.mark(5);
    }
}

/// BESPOKE_CPU_PHASES=1: mean time per `forward_q8` phase (gate / up prep, gate + up GEMV, rotations + SwiGLU, down
/// prep, down GEMV, down rotation), printed every 4,096 experts.
struct PhaseTimer {
    on: bool,
    t: std::cell::Cell<std::time::Instant>,
}

static PHASES: [std::sync::atomic::AtomicU64; 7] = [const { std::sync::atomic::AtomicU64::new(0) }; 7];

impl PhaseTimer {
    fn new() -> PhaseTimer {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        PhaseTimer { on: *ON.get_or_init(|| std::env::var("BESPOKE_CPU_PHASES").is_ok()), t: std::cell::Cell::new(std::time::Instant::now()) }
    }
    fn mark(&self, i: usize) {
        if !self.on {
            return;
        }
        use std::sync::atomic::Ordering::Relaxed;
        let now = std::time::Instant::now();
        PHASES[i].fetch_add((now - self.t.get()).as_nanos() as u64, Relaxed);
        self.t.set(now);
        if i == 5 && PHASES[6].fetch_add(1, Relaxed) % 4096 == 4095 {
            let v: Vec<String> = (0..6).map(|j| format!("{:.1}", PHASES[j].swap(0, Relaxed) as f64 / 4096e3)).collect();
            PHASES[6].store(0, Relaxed);
            eprintln!("[cpu exl3] µs per expert: prep {} | gate+up {} | rot+swiglu {} | prep down {} | down {} | rot down {}", v[0], v[1], v[2], v[3], v[4], v[5]);
        }
    }
}

/// All of a post's experts at once (N.5a, Strata's organisation: the CPU's throughput comes from many experts per
/// dispatch, not from splitting one expert): x (`rows × h`) is every expert's input; out[e] (`rows × h`) its output.
/// Four pool phases for the whole batch — preps (gate / up of every expert), every gate + up tile, rotations + SwiGLU
/// + down preps (per expert), every down tile, down rotations (per expert) — instead of ~6 barriers per expert.
pub fn forward_q8_batch(pool: &crate::SpinPool, experts: &[&Exl3Expert], x: &[f32], rows: usize, out: &mut [f32]) {
    let ne = experts.len();
    if ne == 0 {
        return;
    }
    let (h, f) = (experts[0].gate.k, experts[0].gate.n);
    // The block-parallel path needs every projection on the row kernel (integer rate, k % 128 == 0); otherwise the
    // per-expert path.
    let hb_on = std::env::var("BESPOKE_CPU_HB").as_deref() != Ok("0");
    let row_ok = |l: &Exl3Lin| (l.words % 16 == 0 || (hb_on && l.words % 16 == 8)) && l.k % 128 == 0 && l.n % 128 == 0;
    if !experts.iter().all(|e| row_ok(&e.gate) && row_ok(&e.up) && row_ok(&e.down)) {
        let mut tmp = vec![0f32; rows * h];
        for (q, e) in experts.iter().enumerate() {
            e.forward_q8(pool, x, rows, &mut tmp);
            out[q * rows * h..(q + 1) * rows * h].copy_from_slice(&tmp);
        }
        return;
    }
    let tm = PhaseTimer::new();
    let (nbh, nbf) = (h / 128, f / 128);
    let c1 = half::f16::from_bits(0x1eee).to_f32();
    let _ = c1;
    // Quantized inputs, written block by block by whichever thread takes the block.
    let mk = |k: usize| Xq128 { dup: vec![0; rows * k], sc: vec![0.0; rows * (k / 16)], sq: vec![0; rows * (k / 16)], xs: vec![0.0; rows] };
    let mut qgu: Vec<Xq128> = (0..2 * ne).map(|_| mk(h)).collect();
    let mut qdn: Vec<Xq128> = (0..ne).map(|_| mk(f)).collect();
    let mut bs_gu = vec![0f32; 2 * ne * rows * nbh]; // per-block Σ x (rows' xs = their sum)
    let mut bs_dn = vec![0f32; ne * rows * nbf];
    struct Raw<T>(*mut T);
    unsafe impl<T> Sync for Raw<T> {}
    unsafe impl<T> Send for Raw<T> {}
    // One 128-block of a projection's prep: x ∘ suh, H128, int8 with its scale; the block's Σ x into `bs`.
    unsafe fn prep_block(lin: &Exl3Lin, xin: *const f32, k: usize, r: usize, b: usize, q: *mut Xq128, bs: *mut f32) {
        let nb = k / 128;
        let mut blk = [0f32; 128];
        for (j, v) in blk.iter_mut().enumerate() {
            let idx = b * 128 + j;
            *v = *xin.add(r * k + idx) * (*lin.suh.add(idx)).to_f32();
        }
        hadamard128_blocks(&mut blk);
        *bs.add(r * nb + b) = quant_block16(&blk, k, r, b, (*q).dup.as_mut_ptr(), (*q).sc.as_mut_ptr(), (*q).sq.as_mut_ptr());
    }
    // phase 1: gate / up preps, jobs (projection, row, block)
    {
        let (qp, bp) = (Raw(qgu.as_mut_ptr()), Raw(bs_gu.as_mut_ptr()));
        let total = 2 * ne * rows * nbh;
        pool.run(&|i, n| {
            let (qp, bp) = (&qp, &bp);
            for job in total * i / n..total * (i + 1) / n {
                let (pj, rb) = (job / (rows * nbh), job % (rows * nbh));
                let (r, b) = (rb / nbh, rb % nbh);
                let ex = experts[pj / 2];
                let lin = if pj % 2 == 0 { &ex.gate } else { &ex.up };
                unsafe { prep_block(lin, x.as_ptr(), h, r, b, qp.0.add(pj), bp.0.add(pj * rows * nbh)) };
            }
        });
        for pj in 0..2 * ne {
            for r in 0..rows {
                qgu[pj].xs[r] = bs_gu[(pj * rows + r) * nbh..(pj * rows + r + 1) * nbh].iter().sum();
            }
        }
    }
    tm.mark(0);
    // phase 2: every gate + up tile of every expert, split evenly
    let tiles = f / 16;
    let mut gu = vec![0f32; ne * 2 * rows * f];
    {
        let gp = SendPtr(gu.as_mut_ptr());
        let total = ne * 2 * tiles;
        let qg = &qgu;
        pool.run(&|i, n| {
            let gp = &gp;
            let (a, b) = (total * i / n, total * (i + 1) / n);
            let mut t = a;
            while t < b {
                let pj = t / tiles;
                let lo = t % tiles;
                let hi = (lo + (b - t)).min(tiles);
                let ex = experts[pj / 2];
                let lin = if pj % 2 == 0 { &ex.gate } else { &ex.up };
                let y = unsafe { std::slice::from_raw_parts_mut(gp.0.add(pj * rows * f), rows * f) };
                assert!(gemv_inner_q8r(lin, &qg[pj], rows, y, lo, hi));
                t += hi - lo;
            }
        });
    }
    tm.mark(1);
    // phase 3: per (expert, row, 128-block of f): gate / up output rotation, SwiGLU, then that block's down prep
    {
        let (gp, qp, bp) = (Raw(gu.as_mut_ptr()), Raw(qdn.as_mut_ptr()), Raw(bs_dn.as_mut_ptr()));
        let total = ne * rows * nbf;
        pool.run(&|i, n| {
            let (gp, qp, bp) = (&gp, &qp, &bp);
            for job in total * i / n..total * (i + 1) / n {
                let (e, rb) = (job / (rows * nbf), job % (rows * nbf));
                let (r, b) = (rb / nbf, rb % nbf);
                let ex = experts[e];
                unsafe {
                    let g = std::slice::from_raw_parts_mut(gp.0.add((2 * e) * rows * f + r * f + b * 128), 128);
                    let u = std::slice::from_raw_parts_mut(gp.0.add((2 * e + 1) * rows * f + r * f + b * 128), 128);
                    hadamard128_blocks(g);
                    hadamard128_blocks(u);
                    for j in 0..128 {
                        let gv = g[j] * (*ex.gate.svh.add(b * 128 + j)).to_f32();
                        let uv = u[j] * (*ex.up.svh.add(b * 128 + j)).to_f32();
                        g[j] = gv / (1.0 + (-gv).exp()) * uv;
                    }
                    prep_block(&ex.down, gp.0.add((2 * e) * rows * f), f, r, b, qp.0.add(e), bp.0.add(e * rows * nbf));
                }
            }
        });
        for e in 0..ne {
            for r in 0..rows {
                qdn[e].xs[r] = bs_dn[(e * rows + r) * nbf..(e * rows + r + 1) * nbf].iter().sum();
            }
        }
    }
    tm.mark(2);
    tm.mark(3);
    // phase 4: every down tile
    let dt = h / 16;
    {
        let op = SendPtr(out.as_mut_ptr());
        let total = ne * dt;
        let qd = &qdn;
        pool.run(&|i, n| {
            let op = &op;
            let (a, b) = (total * i / n, total * (i + 1) / n);
            let mut t = a;
            while t < b {
                let e = t / dt;
                let lo = t % dt;
                let hi = (lo + (b - t)).min(dt);
                let y = unsafe { std::slice::from_raw_parts_mut(op.0.add(e * rows * h), rows * h) };
                assert!(gemv_inner_q8r(&experts[e].down, &qd[e], rows, y, lo, hi));
                t += hi - lo;
            }
        });
    }
    tm.mark(4);
    // phase 5: the down output rotation, per (expert, row, block)
    {
        let op = Raw(out.as_mut_ptr());
        let total = ne * rows * nbh;
        pool.run(&|i, n| {
            let op = &op;
            for job in total * i / n..total * (i + 1) / n {
                let (e, rb) = (job / (rows * nbh), job % (rows * nbh));
                let (r, b) = (rb / nbh, rb % nbh);
                unsafe {
                    let y = std::slice::from_raw_parts_mut(op.0.add(e * rows * h + r * h + b * 128), 128);
                    hadamard128_blocks(y);
                    for (j, v) in y.iter_mut().enumerate() {
                        *v *= (*experts[e].down.svh.add(b * 128 + j)).to_f32();
                    }
                }
            }
        });
    }
    tm.mark(5);
}

/// A projection's quantized input for whichever integer kernel its rate takes.
enum QPrep {
    Row(Xq128),
    Step(Xq),
}

impl QPrep {
    fn new(pool: &crate::SpinPool, lin: &Exl3Lin, x: &[f32], rows: usize) -> QPrep {
        let hb_on = std::env::var("BESPOKE_CPU_HB").as_deref() != Ok("0");
        if (lin.words % 16 == 0 || (hb_on && lin.words % 16 == 8)) && lin.k % 128 == 0 {
            QPrep::Row(if std::env::var("BESPOKE_CPU_PREP_SERIAL").is_ok() { prepare_xq128(lin, x, rows) } else { prepare_xq128_par(pool, lin, x, rows) })
        } else {
            QPrep::Step(prepare_xq(lin, x, rows))
        }
    }
    fn gemv(&self, lin: &Exl3Lin, rows: usize, y: &mut [f32], nt0: usize, nt1: usize) {
        match self {
            QPrep::Row(q) => {
                assert!(gemv_inner_q8r(lin, q, rows, y, nt0, nt1));
            }
            QPrep::Step(q) => gemv_inner_q8(lin, q, rows, y, nt0, nt1),
        }
    }
}

struct SendPtr(*mut f32);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

#[cfg(test)]
mod tests {
    use super::*;
    use half::f16;

    fn rnd(n: usize, seed: u32) -> Vec<u16> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                s as u16
            })
            .collect()
    }

    fn check(words: usize, rows: usize) {
        if !crate::has_avx2() {
            return;
        }
        let (k, n) = (256usize, 128usize);
        let trellis = rnd((k / 16) * (n / 16) * words, 0x1234_5678 ^ words as u32);
        let suh: Vec<f16> = (0..k).map(|i| f16::from_f32(if i % 3 == 0 { -1.0 } else { 1.0 })).collect();
        let svh: Vec<f16> = (0..n).map(|i| f16::from_f32(0.5 + (i % 5) as f32 * 0.1)).collect();
        let lin = Exl3Lin { trellis: trellis.as_ptr(), k, n, words, suh: suh.as_ptr(), svh: svh.as_ptr() };
        let x: Vec<f32> = (0..rows * k).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect();
        let xv = prepare_x(&lin, &x, rows);
        let mut y = vec![0f32; rows * n];
        gemv_inner(&lin, &xv, rows, &mut y, 0, n / 16);
        finish(&lin, &mut y, rows);
        // Reference: the EXL3 crate's linear (reconstructed weight, f64-free f32 matvec).
        let bits = bespoke_exl3::Bits::from_words(words).unwrap();
        let rl = bespoke_exl3::Linear::new(
            std::borrow::Cow::Borrowed(&trellis[..]),
            [k / 16, n / 16, words],
            std::borrow::Cow::Borrowed(&suh[..]),
            std::borrow::Cow::Borrowed(&svh[..]),
            bespoke_exl3::Codebook::Mul1,
        )
        .unwrap();
        let _ = bits;
        let w = rl.weight();
        for r in 0..rows {
            for j in 0..n {
                let refv: f32 = (0..k).map(|i| x[r * k + i] * w[i * n + j]).sum();
                let got = y[r * n + j];
                assert!((got - refv).abs() <= 1e-3 * (1.0 + refv.abs()), "words {words} row {r} col {j}: {got} vs {refv}");
            }
        }
    }

    /// Integer path vs the f32 kernel: relative L2 error of each row (int8 activations, no f16 weight rounding).
    fn check_q8(words: usize, rows: usize) {
        if !crate::has_avx2() || !crate::has_vnni() {
            eprintln!("no AVX-VNNI: integer path not tested");
            return;
        }
        let (k, n) = (512usize, 256usize);
        let trellis = rnd((k / 16) * (n / 16) * words, 0x9e37_79b9 ^ words as u32);
        let suh: Vec<f16> = (0..k).map(|i| f16::from_f32(if i % 3 == 0 { -0.02 } else { 0.03 })).collect();
        let svh: Vec<f16> = (0..n).map(|i| f16::from_f32(0.5 + (i % 5) as f32 * 0.1)).collect();
        let lin = Exl3Lin { trellis: trellis.as_ptr(), k, n, words, suh: suh.as_ptr(), svh: svh.as_ptr() };
        let x: Vec<f32> = (0..rows * k).map(|i| ((i * 7919 % 1013) as f32 - 506.0) / 300.0).collect();
        let (mut y, mut yq) = (vec![0f32; rows * n], vec![0f32; rows * n]);
        gemv_inner(&lin, &prepare_x(&lin, &x, rows), rows, &mut y, 0, n / 16);
        gemv_inner_q8(&lin, &prepare_xq(&lin, &x, rows), rows, &mut yq, 0, n / 16);
        for r in 0..rows {
            let (a, b) = (&y[r * n..(r + 1) * n], &yq[r * n..(r + 1) * n]);
            let num: f32 = a.iter().zip(b).map(|(p, q)| (p - q) * (p - q)).sum();
            let den: f32 = a.iter().map(|p| p * p).sum();
            let rel = (num / den).sqrt();
            assert!(rel < 1e-2, "words {words} rows {rows} row {r}: rel L2 {rel}");
        }
    }

    /// Row kernel (integer rate) vs the f32 kernel.
    fn check_q8r(words: usize, rows: usize) {
        if !crate::has_avx2() || !crate::has_vnni() {
            return;
        }
        let (k, n) = (512usize, 256usize);
        let trellis = rnd((k / 16) * (n / 16) * words, 0x51ed_270b ^ words as u32);
        let suh: Vec<f16> = (0..k).map(|i| f16::from_f32(if i % 3 == 0 { -0.02 } else { 0.03 })).collect();
        let svh: Vec<f16> = (0..n).map(|_| f16::from_f32(1.0)).collect();
        let lin = Exl3Lin { trellis: trellis.as_ptr(), k, n, words, suh: suh.as_ptr(), svh: svh.as_ptr() };
        let x: Vec<f32> = (0..rows * k).map(|i| ((i * 7919 % 1013) as f32 - 506.0) / 300.0).collect();
        let (mut y, mut yq) = (vec![0f32; rows * n], vec![0f32; rows * n]);
        gemv_inner(&lin, &prepare_x(&lin, &x, rows), rows, &mut y, 0, n / 16);
        assert!(gemv_inner_q8r(&lin, &prepare_xq128(&lin, &x, rows), rows, &mut yq, 0, n / 16));
        for r in 0..rows {
            let (a, b) = (&y[r * n..(r + 1) * n], &yq[r * n..(r + 1) * n]);
            let num: f32 = a.iter().zip(b).map(|(p, q)| (p - q) * (p - q)).sum();
            let den: f32 = a.iter().map(|p| p * p).sum();
            let rel = (num / den).sqrt();
            assert!(rel < 1e-2, "q8r words {words} rows {rows} row {r}: rel L2 {rel}");
        }
    }

    #[test]
    fn batch_matches_single() {
        if !crate::has_avx2() || !crate::has_vnni() {
            return;
        }
        let (h, f, words) = (512usize, 256usize, 48usize);
        let mk = |k: usize, n: usize, seed: u32| rnd((k / 16) * (n / 16) * words, seed);
        let data: Vec<[Vec<u16>; 3]> = (0..3).map(|e| [mk(h, f, 11 + e), mk(h, f, 23 + e), mk(f, h, 37 + e)]).collect();
        let sh: Vec<f16> = (0..h).map(|i| f16::from_f32(if i % 3 == 0 { -0.02 } else { 0.03 })).collect();
        let sf: Vec<f16> = (0..f).map(|i| f16::from_f32(if i % 5 == 0 { -0.04 } else { 0.05 })).collect();
        let lin = |t: &Vec<u16>, k: usize, n: usize| {
            let (su, sv) = if k == h { (sh.as_ptr(), sf.as_ptr()) } else { (sf.as_ptr(), sh.as_ptr()) };
            Exl3Lin { trellis: t.as_ptr(), k, n, words, suh: su, svh: sv }
        };
        let ex: Vec<Exl3Expert> = data.iter().map(|d| Exl3Expert { gate: lin(&d[0], h, f), up: lin(&d[1], h, f), down: lin(&d[2], f, h) }).collect();
        let pool = crate::SpinPool::new(3);
        let rows = 2;
        let x: Vec<f32> = (0..rows * h).map(|i| ((i * 7919 % 1013) as f32 - 506.0) / 300.0).collect();
        let refs: Vec<&Exl3Expert> = ex.iter().collect();
        let mut ob = vec![0f32; 3 * rows * h];
        forward_q8_batch(&pool, &refs, &x, rows, &mut ob);
        for (q, e) in ex.iter().enumerate() {
            let mut o = vec![0f32; rows * h];
            e.forward_q8(&pool, &x, rows, &mut o);
            for (a, b) in o.iter().zip(&ob[q * rows * h..(q + 1) * rows * h]) {
                assert!((a - b).abs() <= 1e-3 * (1.0 + a.abs()), "expert {q}: {a} vs {b}");
            }
        }
    }

    #[test]
    fn q8r_matches_f32() {
        check_q8r(48, 1);
        check_q8r(48, 3);
        check_q8r(32, 2);
        check_q8r(64, 1);
        assert!(row_plan(56).is_none());
        // half-integer rates take the gather kernel through the same entry point
        check_q8r(56, 1);
        check_q8r(56, 3);
        check_q8r(40, 2);
    }

    #[test]
    fn q8_matches_f32() {
        check_q8(48, 1);
        check_q8(48, 3);
        check_q8(56, 2);
        check_q8(56, 5);
    }

    #[test]
    fn matches_reference_k3() {
        check(48, 1);
        check(48, 3);
    }

    #[test]
    fn matches_reference_k3_5() {
        check(56, 1);
        check(56, 2);
        check(56, 4);
    }
}
