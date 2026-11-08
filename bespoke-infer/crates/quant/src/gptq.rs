//! GPTQ-style encoding into the Q4L grid (WORKPLAN 3.5, quant LOG L-003): columns (input features) are quantized in
//! order, each column's rounding error pushed onto the not-yet-quantized columns through the inverse Hessian's upper
//! Cholesky factor, so the output error under the calibration inputs is what gets minimized (not the weight error).
//! Q4L scales are per (row, 32-column block): each block's scale is chosen when the GPTQ sweep reaches it, from the
//! already-updated weights.

use bespoke_cpu::{Q4Mat, BLOCK};

/// Upper Cholesky factor U of H⁻¹ (Uᵀ U = H⁻¹) with relative damping `damp` · mean(diag H), f64, n × n row-major.
pub fn hinv_upper(h: &[f32], n: usize, damp: f64) -> Vec<f64> {
    let mut a: Vec<f64> = h.iter().map(|&v| v as f64).collect();
    let mean = (0..n).map(|i| a[i * n + i]).sum::<f64>() / n as f64;
    for i in 0..n {
        // Dead features (never active): unit diagonal, no coupling.
        if a[i * n + i] <= 0.0 {
            for j in 0..n {
                a[i * n + j] = 0.0;
                a[j * n + i] = 0.0;
            }
        }
        a[i * n + i] += damp * mean.max(1e-12);
    }
    // L Lᵀ = A (lower, in place).
    for j in 0..n {
        let mut d = a[j * n + j];
        for k in 0..j {
            d -= a[j * n + k] * a[j * n + k];
        }
        let d = d.max(1e-18).sqrt();
        a[j * n + j] = d;
        for i in j + 1..n {
            let mut v = a[i * n + j];
            for k in 0..j {
                v -= a[i * n + k] * a[j * n + k];
            }
            a[i * n + j] = v / d;
        }
        for k in j + 1..n {
            a[j * n + k] = 0.0;
        }
    }
    // L⁻¹ (lower).
    let mut li = vec![0f64; n * n];
    for i in 0..n {
        li[i * n + i] = 1.0 / a[i * n + i];
        for j in 0..i {
            let mut v = 0.0;
            for k in j..i {
                v -= a[i * n + k] * li[k * n + j];
            }
            li[i * n + j] = v / a[i * n + i];
        }
    }
    // H⁻¹ = L⁻ᵀ L⁻¹.
    let mut hi = vec![0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut v = 0.0;
            for k in i..n {
                v += li[k * n + i] * li[k * n + j];
            }
            hi[i * n + j] = v;
            hi[j * n + i] = v;
        }
    }
    // Upper Cholesky of H⁻¹: U = chol_lower(H⁻¹)ᵀ ... computed directly as Uᵀ U = H⁻¹ via the reversed-order trick:
    // the GPTQ recursion needs U with U[j][j..] rows; take the lower Cholesky L2 of H⁻¹ and transpose.
    let mut l2 = hi;
    for j in 0..n {
        let mut d = l2[j * n + j];
        for k in 0..j {
            d -= l2[j * n + k] * l2[j * n + k];
        }
        let d = d.max(1e-30).sqrt();
        l2[j * n + j] = d;
        for i in j + 1..n {
            let mut v = l2[i * n + j];
            for k in 0..j {
                v -= l2[i * n + k] * l2[j * n + k];
            }
            l2[i * n + j] = v / d;
        }
    }
    // GPTQ uses the *upper* factor of H⁻¹ in the sense Hinv = Uᵀ U with U upper; with the standard implementation
    // (torch.linalg.cholesky(Hinv, upper=True)), U = (lower Cholesky of the reversed matrix)… use the exact form:
    // U = cholesky(H⁻¹, upper) means H⁻¹ = Uᵀ U; for a lower L2 with H⁻¹ = L2 L2ᵀ, U = L2ᵀ satisfies Uᵀ U = L2 L2ᵀ.
    let mut u = vec![0f64; n * n];
    for i in 0..n {
        for j in i..n {
            u[i * n + j] = l2[j * n + i];
        }
    }
    u
}

fn nearest(cb: &[f32; 16], t: f32) -> usize {
    let mut bi = 0;
    let mut be = f32::INFINITY;
    for (i, &c) in cb.iter().enumerate() {
        let e = (c - t).abs();
        if e < be {
            be = e;
            bi = i;
        }
    }
    bi
}

/// Pooled Hessian → correlation C (unit diagonal; dead features isolated).
pub fn correlation(h: &[f32], n: usize) -> Vec<f32> {
    let d: Vec<f64> = (0..n).map(|i| (h[i * n + i] as f64).max(0.0).sqrt()).collect();
    let mut c = vec![0f32; n * n];
    for i in 0..n {
        for j in 0..n {
            c[i * n + j] = if d[i] > 0.0 && d[j] > 0.0 { (h[i * n + j] as f64 / (d[i] * d[j])) as f32 } else if i == j { 1.0 } else { 0.0 };
        }
    }
    c
}

/// Encode `w` (rows × cols, row-major, modified in place) with the inverse-Hessian factor `u` (cols × cols).
pub fn gptq_q4l(w: &mut [f32], rows: usize, cols: usize, u: &[f64], codebook: [i8; 16]) -> Q4Mat {
    gptq_q4l_scaled(w, rows, cols, u, None, codebook)
}

/// As `gptq_q4l` for H = D C D with `u` the factor of C⁻¹ and `dinv` = 1/d (per input feature): the factor of H⁻¹
/// is u with column j divided by d_j (per-expert input scales on a pooled correlation; quant LOG L-004).
pub fn gptq_q4l_scaled(w: &mut [f32], rows: usize, cols: usize, u: &[f64], dinv: Option<&[f32]>, codebook: [i8; 16]) -> Q4Mat {
    let nb = cols / BLOCK;
    let cb: [f32; 16] = codebook.map(|c| c as f32);
    let cmax = cb.iter().fold(0f32, |a, &b| a.max(b.abs()));
    let mut scales = vec![0u16; rows * nb];
    let mut q = vec![0u8; rows * cols];
    let mut d_row = vec![0f32; rows];
    for j in 0..cols {
        if j % BLOCK == 0 {
            // Block scales from the current (error-updated) weights: amax-based, a few candidates by block error.
            let b = j / BLOCK;
            for r in 0..rows {
                let blk = &w[r * cols + j..r * cols + j + BLOCK];
                let amax = blk.iter().fold(0f32, |a, &v| a.max(v.abs()));
                let (mut best, mut be) = (1f32, f32::INFINITY);
                for f in [0.85f32, 0.9, 0.95, 1.0] {
                    let d = if amax > 0.0 { amax / cmax * f } else { 1.0 };
                    let e: f32 = blk.iter().map(|&v| { let x = cb[nearest(&cb, v / d)] * d - v; x * x }).sum();
                    if e < be {
                        be = e;
                        best = d;
                    }
                }
                let hb = half::f16::from_f32(best);
                scales[r * nb + b] = hb.to_bits();
                d_row[r] = hb.to_f32();
            }
        }
        let sc = |k: usize| dinv.map_or(1.0, |d| d[k]);
        let ujj = u[j * cols + j] as f32 * sc(j);
        let urow: Vec<f32> = (j + 1..cols).map(|k| u[j * cols + k] as f32 * sc(k)).collect();
        for r in 0..rows {
            let v = w[r * cols + j];
            let k = nearest(&cb, v / d_row[r]);
            q[r * cols + j] = k as u8;
            let err = (v - cb[k] * d_row[r]) / ujj;
            // Propagate onto the remaining columns of this row.
            let wr = &mut w[r * cols + j + 1..(r + 1) * cols];
            for (x, &uu) in wr.iter_mut().zip(&urow) {
                *x -= err * uu;
            }
        }
    }
    // Pack codes: byte j of a block holds elements j (low) and j + 16 (high).
    let mut codes = vec![0u8; rows * cols / 2];
    for r in 0..rows {
        for b in 0..nb {
            let o = (r * nb + b) * 16;
            for i in 0..16 {
                codes[o + i] = q[r * cols + b * BLOCK + i] | (q[r * cols + b * BLOCK + i + 16] << 4);
            }
        }
    }
    Q4Mat { rows, cols, codebook, scales, codes }
}
