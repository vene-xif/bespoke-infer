//! EXL3 weight format, CPU reference.
//!
//! Ported from exllamav3 (MIT, Copyright turboderp): `exllamav3_ext/quant/codebook.cuh` (codebooks),
//! `exl3_dq.cuh` (bitstream windows, integer and half-integer K), `reconstruct.cu` (tile layout) and
//! `modules/quant/exl3.py` + `exl3_lib/quantize.py` (tensor-core permutation, Hadamard sandwich).
//!
//! A linear layer `y = x · W` with `W: [in, out]` is stored as
//! - `trellis`: u16 `[in/16, out/16, 16·K]`, one 16×16 tile per entry, a circular bitstream of 256 trellis steps;
//! - `suh`: f16 `[in]`, `svh`: f16 `[out]` sign/scale vectors;
//! - a codebook marker: `mcg` or `mul1` (a stored multiplier), or none (the plain 3-instruction codebook).
//!
//! With `Ŵ` the decoded inner tiles and `H` the block-diagonal normalized Sylvester Hadamard of size 128:
//! `W = diag(suh) · H · Ŵ · H · diag(svh)`, so `y = H(H(x ∘ suh) · Ŵ) ∘ svh`.

use anyhow::{ensure, Result};
use half::f16;
use std::borrow::Cow;

/// Codebook selector, as exllamav3 numbers them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Codebook {
    /// cb 0: multiply-add + lop3, sum of two halves.
    Plain,
    /// cb 1: `x · 0xCBAC1FED` + lop3, sum of two halves.
    Mcg,
    /// cb 2: `x · 0x83DCD12D`, byte sum, affine to f16. The only codebook that allows half-integer K.
    Mul1,
}

pub const MCG_MULT: u32 = 0xCBAC1FED;
pub const MUL1_MULT: u32 = 0x83DCD12D;

/// `(x & 0x8fff8fff) ^ 0x3b603b60` (lop3 immediate 0x6a), then the two f16 halves added in f16.
fn lop3_sum(x: u32) -> f16 {
    let x = (x & 0x8fff_8fff) ^ 0x3b60_3b60;
    let lo = f16::from_bits(x as u16).to_f64();
    let hi = f16::from_bits((x >> 16) as u16).to_f64();
    // The f64 sum of two f16 values is exact, so one rounding to f16 reproduces __hadd.
    f16::from_f64(lo + hi)
}

/// Decode one 16-bit trellis state to its codebook value.
pub fn decode(cb: Codebook, w: u16) -> f16 {
    let x = w as u32;
    match cb {
        Codebook::Plain => lop3_sum(x.wrapping_mul(89_226_354).wrapping_add(64_248_484)),
        Codebook::Mcg => lop3_sum(x.wrapping_mul(MCG_MULT)),
        Codebook::Mul1 => {
            let p = x.wrapping_mul(MUL1_MULT);
            // __dp4a(p, 0x01010101, 0x6400): unsigned byte sum plus the 1024.0 exponent bias.
            let sum = 0x6400 + (p & 0xff) + ((p >> 8) & 0xff) + ((p >> 16) & 0xff) + (p >> 24);
            let h = f16::from_bits(sum as u16).to_f64();
            let k_inv = f16::from_bits(0x1eee).to_f64();
            let k_bias = f16::from_bits(0xc931).to_f64();
            // __hfma: exact product + add in f64 (11-bit operands), one rounding to f16.
            f16::from_f64(h.mul_add(k_inv, k_bias))
        }
    }
}

/// Bitrate of a tile: integer K in 1..=8, or a half-integer KA + 0.5 (KA in 1..=3, mul1 only).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bits {
    Int(u32),
    Half(u32),
}

impl Bits {
    /// From the trellis' last dimension (u16 words per tile = 16·K).
    pub fn from_words(words: usize) -> Result<Bits> {
        ensure!(words % 8 == 0 && words >= 16, "bad trellis tile width {words}");
        Ok(if words % 16 == 0 {
            let k = (words / 16) as u32;
            ensure!((1..=8).contains(&k), "K={k} out of range");
            Bits::Int(k)
        } else {
            let ka = ((words - 8) / 16) as u32;
            ensure!((1..=3).contains(&ka), "K={ka}.5 out of range");
            Bits::Half(ka)
        })
    }

    pub fn words(self) -> usize {
        match self {
            Bits::Int(k) => 16 * k as usize,
            Bits::Half(ka) => 16 * ka as usize + 8,
        }
    }

    pub fn as_f32(self) -> f32 {
        match self {
            Bits::Int(k) => k as f32,
            Bits::Half(ka) => ka as f32 + 0.5,
        }
    }

    /// Exclusive end bit of trellis step `p` (0..256) in the tile's circular bitstream.
    pub fn end_bit(self, p: usize) -> usize {
        match self {
            Bits::Int(k) => (p + 1) * k as usize,
            Bits::Half(ka) => {
                let ka = ka as usize;
                let bits2 = 2 * ka + 1;
                if p % 2 == 1 {
                    (p + 1) / 2 * bits2
                } else {
                    p / 2 * bits2 + ka
                }
            }
        }
    }
}

/// The 16-bit state of step `p`: the 16 bits ending at `end_bit(p)`, read MSB-first from the tile's u32 words
/// (u16 pairs viewed little-endian, as the CUDA kernels load them), wrapping around the tile.
fn window(tile: &[u16], bits: Bits, p: usize) -> u16 {
    let total = tile.len() * 16;
    let end = bits.end_bit(p) + total; // + one tile so the start never underflows
    let mut w: u32 = 0;
    for i in 0..16 {
        let bit = (end - 16 + i) % total;
        let word = bit / 32;
        let lo = tile[2 * word] as u32;
        let hi = tile[2 * word + 1] as u32;
        let u = lo | (hi << 16);
        w = (w << 1) | ((u >> (31 - bit % 32)) & 1);
    }
    w as u16
}

/// Row-major position inside the 16×16 tile of trellis step `p` (exllamav3 `tensor_core_perm`).
pub fn tensor_core_perm() -> [usize; 256] {
    let mut perm = [0; 256];
    for t in 0..32 {
        let r0 = (t % 4) * 2;
        let (r1, r2, r3) = (r0 + 1, r0 + 8, r0 + 9);
        let c0 = t / 4;
        let c1 = c0 + 8;
        let cells = [r0 * 16 + c0, r1 * 16 + c0, r2 * 16 + c0, r3 * 16 + c0, r0 * 16 + c1, r1 * 16 + c1, r2 * 16 + c1, r3 * 16 + c1];
        perm[t * 8..t * 8 + 8].copy_from_slice(&cells);
    }
    perm
}

/// Decode one packed tile to its 16×16 row-major values (rows = input dim, cols = output dim).
pub fn decode_tile(tile: &[u16], bits: Bits, cb: Codebook, out: &mut [f16; 256]) {
    assert_eq!(tile.len(), bits.words());
    let perm = tensor_core_perm();
    for p in 0..256 {
        out[perm[p]] = decode(cb, window(tile, bits, p));
    }
}

/// All 65,536 codebook values of one codebook, for fast decoding.
pub struct Lut {
    pub codebook: Codebook,
    pub values: Vec<f16>,
}

impl Lut {
    pub fn new(codebook: Codebook) -> Lut {
        Lut { codebook, values: (0..=u16::MAX).map(|w| decode(codebook, w)).collect() }
    }
}

/// The tile's bitstream as u32 words in stream order (MSB = earliest bit), plus one wrapped word.
fn tile_words(tile: &[u16], out: &mut Vec<u32>) {
    out.clear();
    for pair in tile.chunks_exact(2) {
        out.push(pair[0] as u32 | ((pair[1] as u32) << 16));
    }
}

/// Fast equivalent of `window`: 16 bits ending at `end` (exclusive), circular.
fn window_fast(words: &[u32], total_bits: usize, end: usize) -> u16 {
    let start = (end + total_bits - 16) % total_bits;
    let i = start / 32;
    let a = words[i] as u64;
    let b = words[(i + 1) % words.len()] as u64;
    let merged = (a << 32) | b; // 64 stream bits starting at word i
    ((merged >> (48 - start % 32)) & 0xffff) as u16
}

/// Fast tile decode with a codebook LUT. Same result as `decode_tile`.
pub fn decode_tile_lut(tile: &[u16], bits: Bits, lut: &Lut, perm: &[usize; 256], words: &mut Vec<u32>, out: &mut [f16]) {
    tile_words(tile, words);
    let total = tile.len() * 16;
    for p in 0..256 {
        out[perm[p]] = lut.values[window_fast(words, total, bits.end_bit(p) % total) as usize];
    }
}

/// One EXL3 linear layer, borrowed from loaded tensors.
pub struct Linear<'a> {
    pub in_features: usize,
    pub out_features: usize,
    pub bits: Bits,
    pub codebook: Codebook,
    /// `[in/16, out/16, words]` u16.
    pub trellis: Cow<'a, [u16]>,
    pub suh: Cow<'a, [f16]>,
    pub svh: Cow<'a, [f16]>,
}

impl<'a> Linear<'a> {
    pub fn new(
        trellis: Cow<'a, [u16]>,
        trellis_shape: [usize; 3],
        suh: Cow<'a, [f16]>,
        svh: Cow<'a, [f16]>,
        codebook: Codebook,
    ) -> Result<Self> {
        let [kt, nt, words] = trellis_shape;
        let bits = Bits::from_words(words)?;
        ensure!(trellis.len() == kt * nt * words, "trellis length");
        ensure!(suh.len() == kt * 16 && svh.len() == nt * 16, "suh/svh length");
        ensure!(bits.as_f32().fract() == 0.0 || codebook == Codebook::Mul1, "half-integer K needs mul1");
        Ok(Linear { in_features: kt * 16, out_features: nt * 16, bits, codebook, trellis, suh, svh })
    }

    /// The inner (rotated-basis) weight `Ŵ` as f16 `[in, out]`, exactly as exllamav3's `reconstruct`.
    pub fn inner_weight(&self) -> Vec<f16> {
        let (k, n, words) = (self.in_features, self.out_features, self.bits.words());
        let mut w = vec![f16::ZERO; k * n];
        let mut tile = [f16::ZERO; 256];
        for kt in 0..k / 16 {
            for nt in 0..n / 16 {
                let off = (kt * (n / 16) + nt) * words;
                decode_tile(&self.trellis[off..off + words], self.bits, self.codebook, &mut tile);
                for r in 0..16 {
                    let row = (kt * 16 + r) * n + nt * 16;
                    w[row..row + 16].copy_from_slice(&tile[r * 16..r * 16 + 16]);
                }
            }
        }
        w
    }

    /// `inner_weight` via a codebook LUT (the LUT must match this layer's codebook).
    pub fn inner_weight_lut(&self, lut: &Lut) -> Vec<f16> {
        assert_eq!(lut.codebook, self.codebook);
        let (k, n, words) = (self.in_features, self.out_features, self.bits.words());
        let mut w = vec![f16::ZERO; k * n];
        let perm = tensor_core_perm();
        let mut buf = Vec::with_capacity(words / 2);
        let mut tile = [f16::ZERO; 256];
        for kt in 0..k / 16 {
            for nt in 0..n / 16 {
                let off = (kt * (n / 16) + nt) * words;
                decode_tile_lut(&self.trellis[off..off + words], self.bits, lut, &perm, &mut buf, &mut tile);
                for r in 0..16 {
                    let row = (kt * 16 + r) * n + nt * 16;
                    w[row..row + 16].copy_from_slice(&tile[r * 16..r * 16 + 16]);
                }
            }
        }
        w
    }

    /// The original-basis weight `W = diag(suh) H Ŵ H diag(svh)` as f32 `[in, out]`.
    pub fn weight(&self) -> Vec<f32> {
        let (k, n) = (self.in_features, self.out_features);
        let mut w: Vec<f32> = self.inner_weight().iter().map(|x| x.to_f32()).collect();
        // Left: H applied to each 128-row block of every column.
        let mut col = vec![0f32; 128];
        for c in 0..n {
            for b in (0..k).step_by(128) {
                for i in 0..128 {
                    col[i] = w[(b + i) * n + c];
                }
                hadamard128(&mut col);
                for i in 0..128 {
                    w[(b + i) * n + c] = col[i];
                }
            }
        }
        for r in 0..k {
            let s = self.suh[r].to_f32();
            for x in &mut w[r * n..(r + 1) * n] {
                *x *= s;
            }
        }
        // Right: H applied to each 128-column block of every row, then column scales.
        for r in 0..k {
            for b in (0..n).step_by(128) {
                hadamard128(&mut w[r * n + b..r * n + b + 128]);
            }
            for c in 0..n {
                w[r * n + c] *= self.svh[c].to_f32();
            }
        }
        w
    }

    /// Reference `y = x · W` (f32), through the rotated basis like the GPU kernels.
    pub fn matvec(&self, x: &[f32], inner: &[f16]) -> Vec<f32> {
        let (k, n) = (self.in_features, self.out_features);
        assert_eq!(x.len(), k);
        let mut xr: Vec<f32> = x.iter().zip(self.suh.iter()).map(|(a, s)| a * s.to_f32()).collect();
        for b in (0..k).step_by(128) {
            hadamard128(&mut xr[b..b + 128]);
        }
        let mut y = vec![0f32; n];
        for r in 0..k {
            let xv = xr[r];
            for (c, yc) in y.iter_mut().enumerate() {
                *yc += xv * inner[r * n + c].to_f32();
            }
        }
        for b in (0..n).step_by(128) {
            hadamard128(&mut y[b..b + 128]);
        }
        for (yc, s) in y.iter_mut().zip(self.svh.iter()) {
            *yc *= s.to_f32();
        }
        y
    }
}

/// In-place normalized Sylvester Hadamard transform of length 128 (H symmetric, H·H = I).
pub fn hadamard128(v: &mut [f32]) {
    assert_eq!(v.len(), 128);
    let mut h = 1;
    while h < 128 {
        for i in (0..128).step_by(2 * h) {
            for j in i..i + h {
                let (a, b) = (v[j], v[j + h]);
                v[j] = a + b;
                v[j + h] = a - b;
            }
        }
        h *= 2;
    }
    let s = 1.0 / (128f32).sqrt();
    for x in v {
        *x *= s;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_window_matches_bitwise() {
        let tile: Vec<u16> = (0..56u32).map(|i| (i.wrapping_mul(0x9E37) ^ 0x5A5A) as u16).collect(); // K = 3.5
        let bits = Bits::from_words(tile.len()).unwrap();
        let mut words = vec![];
        tile_words(&tile, &mut words);
        for p in 0..256 {
            assert_eq!(window(&tile, bits, p), window_fast(&words, tile.len() * 16, bits.end_bit(p) % (tile.len() * 16)), "p={p}");
        }
        for k in 1..=8u32 {
            let tile: Vec<u16> = (0..16 * k).map(|i| (i.wrapping_mul(40503) ^ 0x1234) as u16).collect();
            tile_words(&tile, &mut words);
            for p in 0..256 {
                let b = Bits::Int(k);
                assert_eq!(window(&tile, b, p), window_fast(&words, tile.len() * 16, b.end_bit(p) % (tile.len() * 16)));
            }
        }
    }

    #[test]
    fn perm_is_a_permutation() {
        let mut p = tensor_core_perm().to_vec();
        p.sort_unstable();
        assert_eq!(p, (0..256).collect::<Vec<_>>());
    }

    #[test]
    fn half_integer_steps_alternate() {
        // K = 2.5: steps alternate 2 and 3 bits, a tile is 640 bits = 40 u16 words.
        let b = Bits::from_words(40).unwrap();
        assert_eq!(b, Bits::Half(2));
        let steps: Vec<usize> = (0..6).map(|p| b.end_bit(p)).collect();
        assert_eq!(steps, vec![2, 5, 7, 10, 12, 15]);
        assert_eq!(b.end_bit(255), 640);
    }

    #[test]
    fn integer_end_bits() {
        assert_eq!(Bits::Int(4).end_bit(0), 4);
        assert_eq!(Bits::Int(4).end_bit(255), 1024);
    }

    #[test]
    fn hadamard_is_involution() {
        let mut v: Vec<f32> = (0..128).map(|i| (i as f32 * 0.37).sin()).collect();
        let orig = v.clone();
        hadamard128(&mut v);
        hadamard128(&mut v);
        for (a, b) in v.iter().zip(&orig) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    #[test]
    fn mul1_codebook_range() {
        // Byte sums span 0..=1020, so values span (1024 - 1534)/147.7 .. (2044 - 1534)/147.7 ≈ -3.45 .. 3.45.
        let mut lo = f32::MAX;
        let mut hi = f32::MIN;
        for w in 0..=u16::MAX {
            let v = decode(Codebook::Mul1, w).to_f32();
            lo = lo.min(v);
            hi = hi.max(v);
        }
        assert!(lo > -3.6 && lo < -3.3 && hi > 3.3 && hi < 3.6, "{lo} {hi}");
    }

    #[test]
    fn window_reads_msb_first_little_endian_pairs() {
        // Tile of K=1: 16 u16 words. Put a recognizable pattern in the first u32 (= u16[1] high, u16[0] low).
        let mut tile = [0u16; 16];
        tile[1] = 0xABCD; // bits 0..16 of the stream
        tile[0] = 0x1234; // bits 16..32
        // Step 15 ends at bit 16: window = bits 0..16 = 0xABCD.
        assert_eq!(window(&tile, Bits::Int(1), 15), 0xABCD);
        // Step 31 ends at bit 32: window = bits 16..32 = 0x1234.
        assert_eq!(window(&tile, Bits::Int(1), 31), 0x1234);
    }
}

/// CPU decode-GEMV over the inner weight (mul1 codebook): y[n] += sum_k x[k] · Ŵ[k][n] for output tiles
/// `[nt0, nt1)`, x already rotated (H(x ∘ suh)). The mul1 value depends only on the byte sum of `w · MUL1_MULT`
/// (0..=1020), so decoding is a multiply, a byte sum and a 1,021-entry table. Bit-exact weights (f16 rounding in the
/// table); f32 accumulation.
pub struct CpuGemv {
    lut: Vec<f32>,
    /// Per trellis step: (start bit in the tile stream, row in tile, column in tile).
    steps: Vec<(u32, u8, u8)>,
    words: usize,
}

impl CpuGemv {
    pub fn new(bits: Bits) -> CpuGemv {
        let k_inv = f16::from_bits(0x1eee).to_f64();
        let k_bias = f16::from_bits(0xc931).to_f64();
        let lut = (0..=1020u32).map(|s| f16::from_f64(((1024 + s) as f64).mul_add(k_inv, k_bias)).to_f32()).collect();
        let perm = tensor_core_perm();
        let words = bits.words();
        let total = words * 16;
        let steps = (0..256)
            .map(|p| {
                let st = (bits.end_bit(p) + total - 16) % total;
                (st as u32, (perm[p] / 16) as u8, (perm[p] % 16) as u8)
            })
            .collect();
        CpuGemv { lut, steps, words }
    }

    pub fn gemv(&self, trellis: &[u16], k: usize, n: usize, x: &[f32], y: &mut [f32], nt0: usize, nt1: usize) {
        let (tk, tn, wd) = (k / 16, n / 16, self.words);
        let mut buf = vec![0u32; wd / 2 + 2];
        for nt in nt0..nt1 {
            let mut acc = [0f32; 16];
            for kt in 0..tk {
                let tile = &trellis[(kt * tn + nt) * wd..(kt * tn + nt + 1) * wd];
                for (i, pair) in tile.chunks_exact(2).enumerate() {
                    buf[i] = pair[0] as u32 | ((pair[1] as u32) << 16);
                }
                let nw = wd / 2;
                buf[nw] = buf[0];
                buf[nw + 1] = buf[1];
                let xs = &x[kt * 16..kt * 16 + 16];
                for &(st, r, c) in &self.steps {
                    let i = (st >> 5) as usize;
                    let merged = ((buf[i] as u64) << 32) | buf[i + 1] as u64;
                    let w = ((merged >> (48 - (st & 31))) & 0xffff) as u32;
                    let p = w.wrapping_mul(MUL1_MULT);
                    let s = (p & 0xff) + ((p >> 8) & 0xff) + ((p >> 16) & 0xff) + (p >> 24);
                    acc[c as usize] += self.lut[s as usize] * xs[r as usize];
                }
            }
            for c in 0..16 {
                y[nt * 16 + c] += acc[c];
            }
        }
    }
}
