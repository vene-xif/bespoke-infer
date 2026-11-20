//! Lossless packing of the PLE n-gram table (bf16, 160 values per row, ~300M rows, 102 GB).
//!
//! Measured on shard 0 (2026-11-14): only 32 distinct exponents, entropy 2.56 bits; the exponent spread inside a row
//! is ≤ 15 for 99.18 % of rows. So a row packs to a fixed 241 bytes (12 bits per value, 75 % of 320):
//!
//! ```text
//! byte 0        base exponent (min exponent of the row); 0xFF = exception row (raw bf16 in the side store)
//! bytes 1..81   160 × 4-bit exponent offsets (exp − base), value 2i in the low nibble of byte 1 + i, 2i+1 high
//! bytes 81..241 160 × (sign << 7 | 7-bit mantissa)
//! ```
//!
//! Exception rows (spread > 15, ~0.8 %) keep base = 0xFF and their 320 raw bytes live in the side store: sorted u64
//! ids followed by the raw rows, binary-searched. Decode is one add and one shift per value, bit-exact.
//!
//! Files in the packed directory: `ngram-pk12.bin` (header + rows), `ngram-pk12-exc.bin` (side store), plus the
//! original `ngram-bf16.json` / `sparse-rows.*` (metadata and individually fetched rows are unchanged).

use anyhow::{ensure, Result};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

pub const ROW_DIM: usize = 160;
pub const RAW_BYTES: usize = ROW_DIM * 2;
pub const ROW_BYTES: usize = 1 + ROW_DIM / 2 + ROW_DIM;
pub const EXC: u8 = 0xFF;
pub const MAGIC: &[u8; 8] = b"BSPKNG12";
/// Header: magic, row count (u64), row dim (u32), row bytes (u32), 8 reserved bytes.
pub const HEADER: usize = 32;

/// Pack one row of bf16 bits; None when the exponent spread exceeds 15 (store raw in the side store).
pub fn encode_row(bits: &[u16; ROW_DIM]) -> Option<[u8; ROW_BYTES]> {
    let (mut lo, mut hi) = (255u16, 0u16);
    for &b in bits {
        let e = (b >> 7) & 0xff;
        lo = lo.min(e);
        hi = hi.max(e);
    }
    if hi - lo > 15 || lo as u8 == EXC {
        return None;
    }
    let mut out = [0u8; ROW_BYTES];
    out[0] = lo as u8;
    for (i, &b) in bits.iter().enumerate() {
        let off = (((b >> 7) & 0xff) - lo) as u8;
        out[1 + i / 2] |= off << (4 * (i & 1));
        out[1 + ROW_DIM / 2 + i] = (((b >> 15) as u8) << 7) | (b & 0x7f) as u8;
    }
    Some(out)
}

/// Unpack a non-exception row to bf16 bits.
pub fn decode_row(row: &[u8], out: &mut [u16; ROW_DIM]) {
    debug_assert!(row.len() == ROW_BYTES && row[0] != EXC);
    let base = row[0] as u16;
    for i in 0..ROW_DIM {
        let off = ((row[1 + i / 2] >> (4 * (i & 1))) & 0xf) as u16;
        let sm = row[1 + ROW_DIM / 2 + i] as u16;
        out[i] = ((sm >> 7) << 15) | ((base + off) << 7) | (sm & 0x7f);
    }
}

pub fn bits_of(raw: &[u8]) -> [u16; ROW_DIM] {
    let mut b = [0u16; ROW_DIM];
    for (i, c) in raw.chunks_exact(2).enumerate() {
        b[i] = u16::from_le_bytes([c[0], c[1]]);
    }
    b
}

/// The hot set (`ngram-hot.bin`, cuda L-161): the rows training text uses most, hottest first, of which the top
/// BESPOKE_NG_HOT_MIB (default and cap 500 MiB, 0 = none) are held in memory, so a fresh prompt's most common rows skip
/// the disk. Lossless: the same packed bytes as `ngram-pk12.bin`.
///
/// ```text
/// header (32 B)  magic BSPKHOT2, table rows (u64), rows in the file (u64), 8 reserved bytes
/// ids            u32 LE per row, hottest first
/// rows           241 bytes per row, same order
/// ```
pub const HOT_MAGIC: &[u8; 8] = b"BSPKHOT2";
pub const HOT_MIB_MAX: u64 = 500;

pub struct HotSet {
    /// ascending, with `rows` in the same order
    ids: Vec<u32>,
    rows: Vec<u8>,
}

impl HotSet {
    pub fn load(path: &Path, n_rows: u64, budget: u64) -> Result<HotSet> {
        let f = File::open(path)?;
        let mut h = [0u8; HEADER];
        f.read_exact_at(&mut h, 0)?;
        ensure!(&h[0..8] == HOT_MAGIC, "{}: bad magic", path.display());
        ensure!(u64::from_le_bytes(h[8..16].try_into().unwrap()) == n_rows, "{}: table row count", path.display());
        let n_file = u64::from_le_bytes(h[16..24].try_into().unwrap());
        let n = n_file.min(budget / (ROW_BYTES as u64 + 4)) as usize;
        let mut raw = vec![0u8; n * 4];
        f.read_exact_at(&mut raw, HEADER as u64)?;
        let ranked: Vec<u32> = raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let mut rrows = vec![0u8; n * ROW_BYTES];
        f.read_exact_at(&mut rrows, HEADER as u64 + n_file * 4)?;
        let mut o: Vec<usize> = (0..n).collect();
        o.sort_unstable_by_key(|&i| ranked[i]);
        let ids: Vec<u32> = o.iter().map(|&i| ranked[i]).collect();
        ensure!(ids.windows(2).all(|w| w[0] < w[1]) && ids.last().map_or(true, |&x| (x as u64) < n_rows), "{}: ids", path.display());
        let mut rows = vec![0u8; n * ROW_BYTES];
        for (k, &i) in o.iter().enumerate() {
            rows[k * ROW_BYTES..(k + 1) * ROW_BYTES].copy_from_slice(&rrows[i * ROW_BYTES..(i + 1) * ROW_BYTES]);
        }
        Ok(HotSet { ids, rows })
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn bytes(&self) -> usize {
        self.rows.len() + self.ids.len() * 4
    }

    fn get(&self, r: u64) -> Option<&[u8]> {
        let r = u32::try_from(r).ok()?;
        let k = self.ids.binary_search(&r).ok()?;
        Some(&self.rows[k * ROW_BYTES..(k + 1) * ROW_BYTES])
    }
}

/// Read access to a packed table (same rows, same bits as the bf16 file).
pub struct PackedTable {
    rows: File,
    n_rows: u64,
    exc_ids: std::sync::Arc<Vec<u64>>,
    exc: File,
    hot: Option<std::sync::Arc<HotSet>>,
}

impl PackedTable {
    pub fn open(dir: &Path) -> Result<PackedTable> {
        Self::open_hot(dir, HOT_MIB_MAX)
    }

    /// `open` with `default_mib` as the hot set's size when BESPOKE_NG_HOT_MIB is unset.
    pub fn open_hot(dir: &Path, default_mib: u64) -> Result<PackedTable> {
        let rows = File::open(dir.join("ngram-pk12.bin"))?;
        let mut h = [0u8; HEADER];
        rows.read_exact_at(&mut h, 0)?;
        ensure!(&h[0..8] == MAGIC, "ngram-pk12.bin: bad magic");
        let n_rows = u64::from_le_bytes(h[8..16].try_into().unwrap());
        ensure!(u32::from_le_bytes(h[16..20].try_into().unwrap()) as usize == ROW_DIM, "row dim");
        ensure!(u32::from_le_bytes(h[20..24].try_into().unwrap()) as usize == ROW_BYTES, "row bytes");
        let exc = File::open(dir.join("ngram-pk12-exc.bin"))?;
        let mut nb = [0u8; 8];
        exc.read_exact_at(&mut nb, 0)?;
        let n_exc = u64::from_le_bytes(nb) as usize;
        let mut ids = vec![0u8; n_exc * 8];
        exc.read_exact_at(&mut ids, 8)?;
        let exc_ids = std::sync::Arc::new(ids.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect());
        let mib = std::env::var("BESPOKE_NG_HOT_MIB").ok().and_then(|v| v.parse().ok()).unwrap_or(default_mib).min(HOT_MIB_MAX);
        let hp = dir.join("ngram-hot.bin");
        let hot = if mib > 0 && hp.exists() {
            let t0 = std::time::Instant::now();
            let h = HotSet::load(&hp, n_rows, mib << 20)?;
            eprintln!("[ngram] hot set: {} rows, {} MiB in memory ({:.1} s)", h.len(), h.bytes() >> 20, t0.elapsed().as_secs_f64());
            Some(std::sync::Arc::new(h))
        } else {
            None
        };
        Ok(PackedTable { rows, n_rows, exc_ids, exc, hot })
    }

    /// Row `r`'s 241 packed bytes: from the hot set when it holds the row, else from the table file.
    fn packed_row(&self, r: u64, b: &mut [u8; ROW_BYTES]) -> std::io::Result<()> {
        if let Some(x) = self.hot.as_ref().and_then(|h| h.get(r)) {
            b.copy_from_slice(x);
            return Ok(());
        }
        self.table_row(r, b)
    }

    /// Row `r`'s bytes from the table file itself (building and verifying the hot set).
    pub fn table_row(&self, r: u64, b: &mut [u8; ROW_BYTES]) -> std::io::Result<()> {
        self.rows.read_exact_at(b, HEADER as u64 + r * ROW_BYTES as u64)
    }

    /// Row `r`'s bytes as `row` reads them (the hot set first).
    pub fn served_row(&self, r: u64, b: &mut [u8; ROW_BYTES]) -> std::io::Result<()> {
        self.packed_row(r, b)
    }

    /// Whether row `r` is in the in-memory hot set.
    pub fn in_hot(&self, r: u64) -> bool {
        self.hot.as_ref().is_some_and(|h| h.get(r).is_some())
    }

    pub fn hot_bytes(&self) -> usize {
        self.hot.as_ref().map_or(0, |h| h.bytes())
    }

    pub fn hot_rows(&self) -> usize {
        self.hot.as_ref().map_or(0, |h| h.len())
    }

    /// A second handle (cloned file descriptors, shared exception index) for reader threads.
    pub fn try_clone(&self) -> Result<PackedTable> {
        Ok(PackedTable { rows: self.rows.try_clone()?, n_rows: self.n_rows, exc_ids: self.exc_ids.clone(), exc: self.exc.try_clone()?, hot: self.hot.clone() })
    }

    /// Read row `r`'s packed bytes and drop them (page-cache warming, as `NgramTable::warm` does for the bf16 file).
    pub fn touch(&self, r: u64) {
        if self.hot.as_ref().is_some_and(|h| h.get(r).is_some()) {
            return;
        }
        let mut b = [0u8; ROW_BYTES];
        let _ = self.table_row(r, &mut b);
    }

    pub fn n_rows(&self) -> u64 {
        self.n_rows
    }

    /// Row `r` as f32 (identical values to reading the bf16 file).
    pub fn row(&self, r: u64) -> Result<Vec<f32>> {
        ensure!(r < self.n_rows, "n-gram row {r} out of range");
        let mut b = [0u8; ROW_BYTES];
        self.packed_row(r, &mut b)?;
        let bits = if b[0] == EXC {
            let i = self.exc_ids.binary_search(&r).map_err(|_| anyhow::anyhow!("n-gram row {r}: exception missing"))?;
            let mut raw = [0u8; RAW_BYTES];
            let base = 8 + 8 * self.exc_ids.len() as u64;
            self.exc.read_exact_at(&mut raw, base + (i * RAW_BYTES) as u64)?;
            bits_of(&raw)
        } else {
            let mut o = [0u16; ROW_DIM];
            decode_row(&b, &mut o);
            o
        };
        Ok(bits.iter().map(|&x| half::bf16::from_bits(x).to_f32()).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rng(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    #[test]
    fn roundtrip_bit_exact() {
        let mut s = 0x9e3779b97f4a7c15u64;
        let (mut packed, mut exc) = (0, 0);
        for _ in 0..20000 {
            let spread = 1 + rng(&mut s) % 20; // some rows exceed 15 → exception
            let base = 100 + (rng(&mut s) % 20) as u16;
            let mut bits = [0u16; ROW_DIM];
            for b in bits.iter_mut() {
                let e = base + (rng(&mut s) % spread) as u16;
                *b = (((rng(&mut s) & 1) as u16) << 15) | (e << 7) | (rng(&mut s) & 0x7f) as u16;
            }
            match encode_row(&bits) {
                Some(row) => {
                    let mut o = [0u16; ROW_DIM];
                    decode_row(&row, &mut o);
                    assert_eq!(o, bits);
                    packed += 1;
                }
                None => {
                    exc += 1;
                }
            }
        }
        assert!(packed > 0 && exc > 0);
    }

    #[test]
    fn zero_and_extremes() {
        let mut bits = [0u16; ROW_DIM]; // all +0.0: exponent 0, spread 0
        let row = encode_row(&bits).unwrap();
        let mut o = [1u16; ROW_DIM];
        decode_row(&row, &mut o);
        assert_eq!(o, bits);
        bits[3] = 0x8000; // −0.0
        bits[7] = 15 << 7 | 0x7f;
        let row = encode_row(&bits).unwrap();
        decode_row(&row, &mut o);
        assert_eq!(o, bits);
        bits[9] = 0x7f80; // +inf: exponent 255 → spread > 15 → exception
        assert!(encode_row(&bits).is_none());
    }
}
