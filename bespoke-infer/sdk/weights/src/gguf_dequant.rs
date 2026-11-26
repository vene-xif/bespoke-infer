//! CPU reference dequantization of GGUF tensor types (WORKPLAN G.2): the correctness reference for the core's GEMV /
//! GEMM kernels. Semantics (including the float operation order) follow ggml's `dequantize_row_*`; tables in
//! `gguf_tables`. Not a fast path.

use crate::gguf::GgmlType;
use crate::gguf_tables::*;
use anyhow::{bail, ensure, Result};
use half::{bf16, f16};

#[inline]
fn h(b: &[u8], o: usize) -> f32 {
    f16::from_bits(u16::from_le_bytes([b[o], b[o + 1]])).to_f32()
}

/// UE4M3 scale as ggml decodes it: half the E4M3 value (kvalues_fp4 holds twice the E2M1 values); 0 and 0x7F are 0.
pub fn ue4m3(x: u8) -> f32 {
    if x == 0 || x == 0x7F {
        return 0.0;
    }
    let e = ((x >> 3) & 0xF) as i32;
    let m = (x & 7) as f32;
    let raw = if e == 0 { m * 2f32.powi(-9) } else { (1.0 + m / 8.0) * 2f32.powi(e - 7) };
    raw * 0.5
}

#[inline]
fn sign(mask_byte: u8, j: usize) -> f32 {
    if mask_byte & KMASK_IQ2XS[j] != 0 {
        -1.0
    } else {
        1.0
    }
}

/// Dequantize `data` (whole blocks of `ty`) into `out` (elements = blocks × block size).
pub fn dequant(ty: GgmlType, data: &[u8], out: &mut [f32]) -> Result<()> {
    let (be, bb) = ty.block();
    ensure!(data.len() % bb == 0 && out.len() == data.len() / bb * be, "dequant {ty:?}: {} bytes vs {} values", data.len(), out.len());
    for (x, y) in data.chunks_exact(bb).zip(out.chunks_exact_mut(be)) {
        block(ty, x, y)?;
    }
    Ok(())
}

/// Dequantize one block.
pub fn block(ty: GgmlType, x: &[u8], y: &mut [f32]) -> Result<()> {
    use GgmlType::*;
    match ty {
        F32 => {
            for (v, c) in y.iter_mut().zip(x.chunks_exact(4)) {
                *v = f32::from_le_bytes(c.try_into().unwrap());
            }
        }
        F16 => {
            for (v, c) in y.iter_mut().zip(x.chunks_exact(2)) {
                *v = f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32();
            }
        }
        BF16 => {
            for (v, c) in y.iter_mut().zip(x.chunks_exact(2)) {
                *v = bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32();
            }
        }
        Q8_0 => {
            let d = h(x, 0);
            for j in 0..32 {
                y[j] = d * (x[2 + j] as i8) as f32;
            }
        }
        Q2_0 => {
            // d @0, qs[16] @2: 2 bits per value, 00 / 01 / 10 / 11 = −1 / 0 / +1 / +2.
            let d = h(x, 0);
            for j in 0..64 {
                let q = (x[2 + j / 4] >> ((j % 4) * 2)) & 3;
                y[j] = (q as i32 - 1) as f32 * d;
            }
        }
        Q4_K | Q5_K => {
            // d @0, dmin @2, scales[12] @4; Q5_K: qh[32] @16, qs[128] @48; Q4_K: qs[128] @16.
            let (d, dmin) = (h(x, 0), h(x, 2));
            let sm = |j: usize| -> (u8, u8) {
                let q = &x[4..16];
                if j < 4 {
                    (q[j] & 63, q[j + 4] & 63)
                } else {
                    ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
                }
            };
            let q5 = ty == Q5_K;
            let qs0 = if q5 { 48 } else { 16 };
            for (n, j) in (0..256).step_by(64).enumerate() {
                let (s1, m1) = sm(2 * n);
                let (s2, m2) = sm(2 * n + 1);
                let (d1, mn1, d2, mn2) = (d * s1 as f32, dmin * m1 as f32, d * s2 as f32, dmin * m2 as f32);
                let (u1, u2) = (1u8 << (2 * n), 2u8 << (2 * n));
                for l in 0..32 {
                    let q = x[qs0 + 32 * n + l];
                    let (hi1, hi2) = if q5 { (if x[16 + l] & u1 != 0 { 16 } else { 0 }, if x[16 + l] & u2 != 0 { 16 } else { 0 }) } else { (0, 0) };
                    y[j + l] = d1 * ((q & 0xF) as i32 + hi1) as f32 - mn1;
                    y[j + 32 + l] = d2 * ((q >> 4) as i32 + hi2) as f32 - mn2;
                }
            }
        }
        Q6_K => {
            // ql[128] @0, qh[64] @128, scales i8[16] @192, d @208.
            let d = h(x, 208);
            for half_ in 0..2 {
                let (ql, qh, sc, yy) = (128 * 0 + 64 * half_, 128 + 32 * half_, 192 + 8 * half_, 128 * half_);
                for l in 0..32 {
                    let is = l / 16;
                    let q1 = ((x[ql + l] & 0xF) | ((x[qh + l] & 3) << 4)) as i32 - 32;
                    let q2 = ((x[ql + l + 32] & 0xF) | (((x[qh + l] >> 2) & 3) << 4)) as i32 - 32;
                    let q3 = ((x[ql + l] >> 4) | (((x[qh + l] >> 4) & 3) << 4)) as i32 - 32;
                    let q4 = ((x[ql + l + 32] >> 4) | (((x[qh + l] >> 6) & 3) << 4)) as i32 - 32;
                    let s = |k: usize| (x[sc + is + k] as i8) as f32;
                    y[yy + l] = d * s(0) * q1 as f32;
                    y[yy + l + 32] = d * s(2) * q2 as f32;
                    y[yy + l + 64] = d * s(4) * q3 as f32;
                    y[yy + l + 96] = d * s(6) * q4 as f32;
                }
            }
        }
        IQ2_XXS => {
            // d @0, qs[32] u16 @2: per 32 values two u32: four grid bytes, then 4 x 7-bit sign indices | 4-bit scale << 28.
            let d = h(x, 0);
            for ib32 in 0..8 {
                let o = 2 + 8 * ib32;
                let a0 = &x[o..o + 4];
                let a1 = u32::from_le_bytes(x[o + 4..o + 8].try_into().unwrap());
                let db = d * (0.5 + (a1 >> 28) as f32) * 0.25;
                for l in 0..4 {
                    let grid = IQ2XXS_GRID[a0[l] as usize].to_le_bytes();
                    let signs = KSIGNS_IQ2XS[((a1 >> (7 * l)) & 127) as usize];
                    for j in 0..8 {
                        y[ib32 * 32 + l * 8 + j] = db * grid[j] as f32 * sign(signs, j);
                    }
                }
            }
        }
        IQ2_XS => {
            // d @0, qs[32] u16 @2 (9-bit grid index | 7-bit sign index << 9), scales[8] @66.
            let d = h(x, 0);
            for ib32 in 0..8 {
                let sc = x[66 + ib32];
                let db = [d * (0.5 + (sc & 0xf) as f32) * 0.25, d * (0.5 + (sc >> 4) as f32) * 0.25];
                for l in 0..4 {
                    let q = u16::from_le_bytes([x[2 + 2 * (4 * ib32 + l)], x[3 + 2 * (4 * ib32 + l)]]);
                    let grid = IQ2XS_GRID[(q & 511) as usize].to_le_bytes();
                    let signs = KSIGNS_IQ2XS[(q >> 9) as usize];
                    for j in 0..8 {
                        y[ib32 * 32 + l * 8 + j] = db[l / 2] * grid[j] as f32 * sign(signs, j);
                    }
                }
            }
        }
        NVFP4 => {
            // d[4] UE4M3 @0, qs[32] @4: sub-block s holds values 16s..16s+15, low nibbles first.
            for s in 0..4 {
                let d = ue4m3(x[s]);
                for j in 0..8 {
                    let q = x[4 + s * 8 + j];
                    y[s * 16 + j] = KVALUES_MXFP4[(q & 15) as usize] as f32 * d;
                    y[s * 16 + j + 8] = KVALUES_MXFP4[(q >> 4) as usize] as f32 * d;
                }
            }
        }
        IQ2_S => {
            // d @0, qs[64] @2 (32 grid low bytes, then 32 sign bytes), qh[8] @66, scales[8] @74.
            let d = h(x, 0);
            for ib32 in 0..8 {
                let sc = x[74 + ib32];
                let db = [d * (0.5 + (sc & 0xF) as f32) * 0.25, d * (0.5 + (sc >> 4) as f32) * 0.25];
                let qh = x[66 + ib32] as usize;
                for l in 0..4 {
                    let dl = db[l / 2];
                    let idx = x[2 + 4 * ib32 + l] as usize | ((qh << (8 - 2 * l)) & 0x300);
                    let g = IQ2S_GRID[idx].to_le_bytes();
                    let sg = x[2 + 32 + 4 * ib32 + l];
                    for j in 0..8 {
                        y[32 * ib32 + 8 * l + j] = dl * g[j] as f32 * sign(sg, j);
                    }
                }
            }
        }
        IQ3_XXS => {
            // d @0, qs[96] @2: 64 grid indices, then 8 u32 of (4 × 7-bit sign indices | 4-bit scale << 28).
            let d = h(x, 0);
            for ib32 in 0..8 {
                let o = 2 + 64 + 4 * ib32;
                let aux = u32::from_le_bytes([x[o], x[o + 1], x[o + 2], x[o + 3]]);
                let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
                for l in 0..4 {
                    let sg = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                    let g1 = IQ3XXS_GRID[x[2 + 8 * ib32 + 2 * l] as usize].to_le_bytes();
                    let g2 = IQ3XXS_GRID[x[2 + 8 * ib32 + 2 * l + 1] as usize].to_le_bytes();
                    for j in 0..4 {
                        y[32 * ib32 + 8 * l + j] = db * g1[j] as f32 * sign(sg, j);
                        y[32 * ib32 + 8 * l + j + 4] = db * g2[j] as f32 * sign(sg, j + 4);
                    }
                }
            }
        }
        IQ3_S => {
            // d @0, qs[64] @2, qh[8] @66, signs[32] @74, scales[4] @106.
            let d = h(x, 0);
            for pair in 0..4 {
                let sc = x[106 + pair];
                for half_ in 0..2 {
                    let ib32 = 2 * pair + half_;
                    let db = d * (1 + 2 * if half_ == 0 { sc & 0xF } else { sc >> 4 } as i32) as f32;
                    let qh = x[66 + ib32] as usize;
                    for l in 0..4 {
                        let q1 = x[2 + 8 * ib32 + 2 * l] as usize | ((qh << (8 - 2 * l)) & 256);
                        let q2 = x[2 + 8 * ib32 + 2 * l + 1] as usize | ((qh << (7 - 2 * l)) & 256);
                        let (g1, g2) = (IQ3S_GRID[q1].to_le_bytes(), IQ3S_GRID[q2].to_le_bytes());
                        let sg = x[74 + 4 * ib32 + l];
                        for j in 0..4 {
                            y[32 * ib32 + 8 * l + j] = db * g1[j] as f32 * sign(sg, j);
                            y[32 * ib32 + 8 * l + j + 4] = db * g2[j] as f32 * sign(sg, j + 4);
                        }
                    }
                }
            }
        }
        IQ4_NL => {
            let d = h(x, 0);
            for j in 0..16 {
                y[j] = d * KVALUES_IQ4NL[(x[2 + j] & 0xF) as usize] as f32;
                y[j + 16] = d * KVALUES_IQ4NL[(x[2 + j] >> 4) as usize] as f32;
            }
        }
        IQ4_XS => {
            // d @0, scales_h u16 @2, scales_l[4] @4, qs[128] @8.
            let d = h(x, 0);
            let sh = u16::from_le_bytes([x[2], x[3]]) as i32;
            for ib in 0..8 {
                let ls = ((x[4 + ib / 2] >> (4 * (ib % 2))) & 0xF) as i32 | (((sh >> (2 * ib)) & 3) << 4);
                let dl = d * (ls - 32) as f32;
                for j in 0..16 {
                    let q = x[8 + 16 * ib + j];
                    y[32 * ib + j] = dl * KVALUES_IQ4NL[(q & 0xF) as usize] as f32;
                    y[32 * ib + j + 16] = dl * KVALUES_IQ4NL[(q >> 4) as usize] as f32;
                }
            }
        }
        _ => bail!("CPU dequant of {ty:?} not implemented"),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f16b(v: f32) -> [u8; 2] {
        f16::from_f32(v).to_bits().to_le_bytes()
    }

    #[test]
    fn q8_0_and_iq4_nl_by_hand() {
        let mut b = f16b(0.5).to_vec();
        b.extend((0..32).map(|j| (j as i8 - 16) as u8));
        let mut y = [0f32; 32];
        block(GgmlType::Q8_0, &b, &mut y).unwrap();
        assert_eq!(y[0], -8.0);
        assert_eq!(y[31], 7.5);
        let mut b = f16b(2.0).to_vec();
        b.extend([0x10u8; 16]);
        block(GgmlType::IQ4_NL, &b, &mut y).unwrap();
        assert_eq!(y[0], 2.0 * KVALUES_IQ4NL[0] as f32);
        assert_eq!(y[16], 2.0 * KVALUES_IQ4NL[1] as f32);
    }

    #[test]
    fn iq_types_magnitudes_come_from_the_grid() {
        // All-zero quants with d = 1: IQ2_S → grid[0] bytes × 0.125 (scale nibble 0 → (0.5) × 0.25), signs +.
        let mut b = f16b(1.0).to_vec();
        b.resize(82, 0);
        let mut y = [0f32; 256];
        block(GgmlType::IQ2_S, &b, &mut y).unwrap();
        let g = IQ2S_GRID[0].to_le_bytes();
        for j in 0..8 {
            assert_eq!(y[j], 0.125 * g[j] as f32);
        }
        let mut b = f16b(1.0).to_vec();
        b.resize(98, 0);
        block(GgmlType::IQ3_XXS, &b, &mut y).unwrap();
        let g = IQ3XXS_GRID[0].to_le_bytes();
        assert_eq!(y[0], 0.25 * g[0] as f32);
        let mut b = f16b(1.0).to_vec();
        b.resize(110, 0);
        block(GgmlType::IQ3_S, &b, &mut y).unwrap();
        let g = IQ3S_GRID[0].to_le_bytes();
        assert_eq!(y[0], g[0] as f32);
    }
}
