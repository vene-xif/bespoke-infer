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

/// Sub-block `sb` (32 values) of a row: signed int8 weights + the scales of values 0-15 and 16-31.
#[inline]
#[target_feature(enable = "avx2,f16c")]
unsafe fn unpack32(ty: u32, row: *const u8, sb: usize) -> (__m256i, f32, f32) {
    match ty {
        T_IQ4_NL | T_IQ4_XS => {
            let (q, s) = if ty == T_IQ4_NL {
                let b = row.add(sb * 18);
                (b.add(2), h16(b))
            } else {
                let b = row.add((sb / 8) * 136);
                let ib = sb % 8;
                let shv = u16::from_le_bytes([*b.add(2), *b.add(3)]) as i32;
                let ls = ((*b.add(4 + ib / 2) as i32 >> (4 * (ib % 2))) & 15) | (((shv >> (2 * ib)) & 3) << 4);
                (b.add(8 + 16 * ib), h16(b) * (ls - 32) as f32)
            };
            let raw = _mm_loadu_si128(q as *const __m128i);
            let m4 = _mm_set1_epi8(15);
            let lo = _mm_and_si128(raw, m4);
            let hi = _mm_and_si128(_mm_srli_epi16(raw, 4), m4);
            let tab = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
            let w = _mm256_set_m128i(_mm_shuffle_epi8(tab, hi), _mm_shuffle_epi8(tab, lo));
            (w, s, s)
        }
        T_IQ2_S => {
            let b = row.add((sb / 8) * 82);
            let ib32 = sb % 8;
            let qh = *b.add(66 + ib32) as usize;
            let qs = b.add(2 + 4 * ib32);
            let g0 = IQ2S_GRID[*qs as usize | ((qh << 8) & 0x300)];
            let g1 = IQ2S_GRID[*qs.add(1) as usize | ((qh << 6) & 0x300)];
            let g2 = IQ2S_GRID[*qs.add(2) as usize | ((qh << 4) & 0x300)];
            let g3 = IQ2S_GRID[*qs.add(3) as usize | ((qh << 2) & 0x300)];
            let gw = _mm256_set_epi64x(g3 as i64, g2 as i64, g1 as i64, g0 as i64);
            let sp = b.add(2 + 32 + 4 * ib32);
            let mw = sign_mask32(u32::from_le_bytes([*sp, *sp.add(1), *sp.add(2), *sp.add(3)]));
            let w = _mm256_sub_epi8(_mm256_xor_si256(gw, mw), mw);
            let sc = *b.add(74 + ib32) as i32;
            let d = h16(b);
            (w, d * (0.5 + (sc & 15) as f32) * 0.25, d * (0.5 + (sc >> 4) as f32) * 0.25)
        }
        T_IQ3_XXS => {
            let b = row.add((sb / 8) * 98);
            let ib32 = sb % 8;
            let a = b.add(2 + 64 + 4 * ib32);
            let aux = u32::from_le_bytes([*a, *a.add(1), *a.add(2), *a.add(3)]);
            let qs = b.add(2 + 8 * ib32);
            let mut g = [0i32; 8];
            for (j, gv) in g.iter_mut().enumerate() {
                *gv = IQ3XXS_GRID[*qs.add(j) as usize] as i32;
            }
            let s4 = KSIGNS_IQ2XS[(aux & 127) as usize] as u32
                | (KSIGNS_IQ2XS[((aux >> 7) & 127) as usize] as u32) << 8
                | (KSIGNS_IQ2XS[((aux >> 14) & 127) as usize] as u32) << 16
                | (KSIGNS_IQ2XS[((aux >> 21) & 127) as usize] as u32) << 24;
            let gw = _mm256_set_epi32(g[7], g[6], g[5], g[4], g[3], g[2], g[1], g[0]);
            let mw = sign_mask32(s4);
            let w = _mm256_sub_epi8(_mm256_xor_si256(gw, mw), mw);
            let db = h16(b) * (0.5 + (aux >> 28) as f32) * 0.5;
            (w, db, db)
        }
        T_Q2_0 => {
            let b = row.add((sb / 2) * 18);
            let q = b.add(2 + 8 * (sb % 2));
            let mut v = [0i8; 32];
            for (j, x) in v.iter_mut().enumerate() {
                *x = ((*q.add(j / 4) >> (2 * (j % 4))) & 3) as i8 - 1;
            }
            let d = h16(b);
            (_mm256_loadu_si256(v.as_ptr() as *const __m256i), d, d)
        }
        _ => unreachable!("gguf cpu tier: type {ty}"),
    }
}

/// acc[r] += row · x_r for `nr` rows (xq int8 per row, xd one scale per 32 values).
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_rows(ty: u32, row: *const u8, k: usize, xq: &[*const i8], xd: &[*const f32], acc: &mut [f32]) {
    let nr = xq.len();
    if nr == 1 {
        // One row: four accumulators over consecutive sub-blocks (a single FMA chain was latency-bound).
        let (x0, d0) = (xq[0], xd[0]);
        let mut c = [_mm256_setzero_ps(); 4];
        let nsb = k / 32;
        let mut sb = 0;
        while sb < nsb {
            for (j, cj) in c.iter_mut().enumerate() {
                let b = sb + j;
                if b >= nsb {
                    break;
                }
                let (w, s0, s1) = unpack32(ty, row, b);
                let x = _mm256_loadu_si256(x0.add(b * 32) as *const __m256i);
                let d = crate::dpbusd(_mm256_sign_epi8(w, w), _mm256_sign_epi8(x, w));
                let dx = *d0.add(b);
                let f = _mm256_set_ps(s1 * dx, s1 * dx, s1 * dx, s1 * dx, s0 * dx, s0 * dx, s0 * dx, s0 * dx);
                *cj = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), f, *cj);
            }
            sb += 4;
        }
        let v = _mm256_add_ps(_mm256_add_ps(c[0], c[1]), _mm256_add_ps(c[2], c[3]));
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        acc[0] += _mm_cvtss_f32(s);
        return;
    }
    let mut a = [_mm256_setzero_ps(); 8];
    for sb in 0..k / 32 {
        let (w, s0, s1) = unpack32(ty, row, sb);
        let wabs = _mm256_sign_epi8(w, w);
        let sv = _mm256_set_ps(s1, s1, s1, s1, s0, s0, s0, s0);
        for r in 0..nr {
            let x = _mm256_loadu_si256(xq[r].add(sb * 32) as *const __m256i);
            let d = crate::dpbusd(wabs, _mm256_sign_epi8(x, w));
            let f = _mm256_mul_ps(sv, _mm256_set1_ps(*xd[r].add(sb)));
            a[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), f, a[r]);
        }
    }
    for r in 0..nr {
        let v = a[r];
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        acc[r] += _mm_cvtss_f32(s);
    }
}

/// x [k] → int8 [k] + one scale per 32 values (round to nearest, |x| max → 127).
fn quantize(x: &[f32], q: &mut [i8], d: &mut [f32]) {
    for (b, (qb, db)) in q.chunks_mut(32).zip(d.iter_mut()).enumerate() {
        let xs = &x[b * 32..b * 32 + 32];
        let amax = xs.iter().fold(0f32, |m, v| m.max(v.abs()));
        let s = amax / 127.0;
        *db = s;
        for (o, v) in qb.iter_mut().zip(xs) {
            *o = if s > 0.0 { (v / s).round() as i8 } else { 0 };
        }
    }
}

struct Raw<T>(*mut T);
unsafe impl<T> Send for Raw<T> {}
unsafe impl<T> Sync for Raw<T> {}

/// Every job's expert over its rows of x [t][h]: out[q][h] for each job's output slots. Two pool phases: gate / up
/// (each thread owns 32-aligned row ranges of h, so it also quantizes its own blocks of h: no serial step), then
/// down. Per-job pointer tables are built once (no allocation in the loops).
pub fn forward(pool: &SpinPool, jobs: &[Job], x: &[f32], h: usize, inter: usize, out: *mut f32) {
    if jobs.is_empty() {
        return;
    }
    let t = x.len() / h;
    let mut xq = vec![0i8; t * h];
    let mut xd = vec![0f32; t * h / 32];
    for r in 0..t {
        quantize(&x[r * h..(r + 1) * h], &mut xq[r * h..(r + 1) * h], &mut xd[r * h / 32..(r + 1) * h / 32]);
    }
    let starts: Vec<usize> = jobs.iter().scan(0, |a, j| { let s = *a; *a += j.rows.len(); Some(s) }).collect();
    let nh = starts.last().unwrap() + jobs.last().unwrap().rows.len();
    // Pointer tables: x rows per job (gate / up), h rows per job (down).
    let mut xr = vec![std::ptr::null::<i8>(); nh];
    let mut dr = vec![std::ptr::null::<f32>(); nh];
    for (j, job) in jobs.iter().enumerate() {
        for (c, &r) in job.rows.iter().enumerate() {
            xr[starts[j] + c] = unsafe { xq.as_ptr().add(r * h) };
            dr[starts[j] + c] = unsafe { xd.as_ptr().add(r * h / 32) };
        }
    }
    let mut hb = vec![0f32; nh * inter];
    let mut hq = vec![0i8; nh * inter];
    let mut hd = vec![0f32; nh * inter / 32];
    let (hp, hqp, hdp) = (Raw(hb.as_mut_ptr()), Raw(hq.as_mut_ptr()), Raw(hd.as_mut_ptr()));
    let (xrp, drp) = (Raw(xr.as_mut_ptr()), Raw(dr.as_mut_ptr()));
    // Gate / up: work = (job, 32-row block of h); a thread takes a contiguous range of blocks.
    let nb = inter / 32;
    let n_gu = jobs.len() * nb;
    pool.run(&|tid, nt| {
        let (a, b) = (n_gu * tid / nt, n_gu * (tid + 1) / nt);
        let (hp, hqp, hdp, xrp, drp) = (&hp, &hqp, &hdp, &xrp, &drp);
        for i in a..b {
            let (j, blk) = (i / nb, i % nb);
            let job = &jobs[j];
            let k = job.rows.len();
            let s0 = starts[j];
            unsafe {
                let xr = std::slice::from_raw_parts(xrp.0.add(s0), k);
                let dr = std::slice::from_raw_parts(drp.0.add(s0), k);
                let e = &job.e;
                for n in blk * 32..blk * 32 + 32 {
                    let (mut g, mut u) = ([0f32; 8], [0f32; 8]);
                    dot_rows(e.ty_gu, e.base.add(n * e.gu_rb), h, xr, dr, &mut g[..k]);
                    dot_rows(e.ty_gu, e.base.add(e.gate_bytes + n * e.gu_rb), h, xr, dr, &mut u[..k]);
                    for c in 0..k {
                        *hp.0.add((s0 + c) * inter + n) = g[c] / (1.0 + (-g[c]).exp()) * u[c];
                    }
                }
                // this thread's 32-blocks of h, quantized in place
                for c in 0..k {
                    let row = (s0 + c) * inter + blk * 32;
                    let src = std::slice::from_raw_parts(hp.0.add(row), 32);
                    let qd = std::slice::from_raw_parts_mut(hqp.0.add(row), 32);
                    let dd = std::slice::from_raw_parts_mut(hdp.0.add((s0 + c) * nb + blk), 1);
                    quantize(src, qd, dd);
                }
            }
        }
    });
    // h row pointers (quantized), per job row.
    let mut hr: Vec<*const i8> = (0..nh).map(|i| unsafe { hq.as_ptr().add(i * inter) }).collect();
    let mut hdr: Vec<*const f32> = (0..nh).map(|i| unsafe { hd.as_ptr().add(i * nb) }).collect();
    let (hrp, hdrp) = (Raw(hr.as_mut_ptr()), Raw(hdr.as_mut_ptr()));
    let op = Raw(out);
    let n_dn = jobs.len() * h;
    pool.run(&|tid, nt| {
        let (a, b) = (n_dn * tid / nt, n_dn * (tid + 1) / nt);
        let (op, hrp, hdrp) = (&op, &hrp, &hdrp);
        for i in a..b {
            let (j, n) = (i / h, i % h);
            let job = &jobs[j];
            let k = job.rows.len();
            let s0 = starts[j];
            let mut y = [0f32; 8];
            unsafe {
                let e = &job.e;
                let (hrs, hds) = (std::slice::from_raw_parts(hrp.0.add(s0), k), std::slice::from_raw_parts(hdrp.0.add(s0), k));
                dot_rows(e.ty_dn, e.base.add(2 * e.gate_bytes + n * e.dn_rb), inter, hrs, hds, &mut y[..k]);
                for (c, &q) in job.qs.iter().enumerate() {
                    *op.0.add(q * h + n) = y[c];
                }
            }
        }
    });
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
            let mut xq = vec![0i8; k];
            let mut xd = vec![0f32; k / 32];
            quantize(&x, &mut xq, &mut xd);
            let refv: f32 = (0..k).map(|i| w[i] * xq[i] as f32 * xd[i / 32]).sum();
            let mut acc = [0f32; 1];
            unsafe { dot_rows(ty, row.as_ptr(), k, &[xq.as_ptr()], &[xd.as_ptr()], &mut acc) };
            assert!((acc[0] - refv).abs() <= 1e-3 * refv.abs().max(1.0), "type {ty}: {} vs {refv}", acc[0]);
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
        for (ty, bb, be) in [(T_IQ2_S, 82usize, 256usize), (T_IQ3_XXS, 98, 256), (T_IQ4_NL, 18, 32), (T_Q2_0, 18, 64)] {
            let rb = h / be * bb;
            let w = rnd(rb * 256);
            let xq = vec![1i8; h];
            let xd = vec![0.01f32; h / 32];
            let mut acc = [0f32; 1];
            let t0 = std::time::Instant::now();
            for it in 0..20 {
                for r in 0..256 {
                    unsafe { dot_rows(ty, w.as_ptr().add(r * rb), h, &[xq.as_ptr()], &[xd.as_ptr()], &mut acc) };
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
            }
            let _ = (&x, &mut out);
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
