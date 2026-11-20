//! The PLE n-gram table in 4 KiB-aligned Huffman pages (WORKPLAN P0a, quant-study 06 R3p): lossless, ~67.5 % of BF16
//! (pk12: 75.3 %), and a row read is exactly one aligned 4 KiB page — what an O_DIRECT reader wants (P0b).
//!
//! ```text
//! ngram-pg.bin         page 0: header — magic BSPKPG01, rows (u64), rows per page (u32), code lengths (256 × u8)
//!                      page p + 1: rows 19 p .. 19 p + 18:
//!                        [0, 38)      19 × u16 LE: bit offset of row i's exponent codes in the code region
//!                        [38, 3078)   19 × 160 bytes: sign << 7 | mantissa of every value (fixed positions)
//!                        [3078, 4096) exponent codes (canonical Huffman, ≤ 12 bits, MSB first)
//! ngram-pg-spill.bin   pages (u64), spilled pages (u64), bitmap (u64 words, bit p = page p spilled)
//! ngram-pg-side.bin    the spilled pages' rows as raw BF16 (19 × 320 bytes per spilled page, in page order)
//! ```
//! A page whose rows' codes exceed the code region (~0.18 % measured) spills: its rows live in the side file.
use anyhow::{ensure, Result};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

pub const PAGE: usize = 4096;
pub const R: usize = 19;
pub const DIM: usize = 160;
const SM: usize = 2 * R;
const CODES: usize = SM + R * DIM;
pub const CODE_BYTES: usize = PAGE - CODES;
pub const MAX_LEN: usize = 12;
pub const MAGIC: &[u8; 8] = b"BSPKPG01";
pub const RAW_ROW: usize = DIM * 2;

/// A canonical, length-limited (≤ 12 bits) Huffman code over the 256 bf16 exponents.
pub struct Huff {
    pub len: [u8; 256],
    code: [u16; 256],
    /// next 12 bits → symbol | length << 8
    dec: Vec<u16>,
}

impl Huff {
    /// Optimal code lengths ≤ MAX_LEN for the symbol counts (package-merge); symbols with count 0 get no code (length 0).
    pub fn from_counts(counts: &[u64; 256]) -> Huff {
        // items: (weight, per-symbol multiplicity); leaves sorted by weight
        // only the exponents the sample saw get a code; a row with any other spills its page (lossless either way)
        let mut leaves: Vec<(u64, usize)> = counts.iter().enumerate().filter(|(_, &c)| c > 0).map(|(s, &c)| (c, s)).collect();
        if leaves.len() < 2 {
            leaves = (0..2).map(|s| (1, s)).collect();
        }
        let n = leaves.len();
        leaves.sort();
        let leaf_items: Vec<(u64, Vec<u8>)> = leaves
            .iter()
            .map(|&(w, s)| {
                let mut m = vec![0u8; 256];
                m[s] = 1;
                (w, m)
            })
            .collect();
        let mut cur = leaf_items.clone();
        for _ in 1..MAX_LEN {
            // package adjacent pairs, merge them with the leaves by weight
            let pkgs: Vec<(u64, Vec<u8>)> = cur
                .chunks_exact(2)
                .map(|p| (p[0].0 + p[1].0, p[0].1.iter().zip(&p[1].1).map(|(a, b)| a + b).collect()))
                .collect();
            let mut merged = Vec::with_capacity(leaf_items.len() + pkgs.len());
            let (mut a, mut b) = (0, 0);
            while a < leaf_items.len() || b < pkgs.len() {
                if b >= pkgs.len() || (a < leaf_items.len() && leaf_items[a].0 <= pkgs[b].0) {
                    merged.push(leaf_items[a].clone());
                    a += 1;
                } else {
                    merged.push(pkgs[b].clone());
                    b += 1;
                }
            }
            cur = merged;
        }
        let mut len = [0u8; 256];
        for item in cur.iter().take(2 * n - 2) {
            for (s, &m) in item.1.iter().enumerate() {
                len[s] += m;
            }
        }
        Huff::from_lengths(len)
    }

    pub fn from_lengths(len: [u8; 256]) -> Huff {
        // canonical codes: by (length, symbol)
        let mut syms: Vec<usize> = (0..256).filter(|&s| len[s] > 0).collect();
        syms.sort_by_key(|&s| (len[s], s));
        let mut code = [0u16; 256];
        let (mut c, mut prev) = (0u32, len[syms[0]] as u32);
        for (i, &s) in syms.iter().enumerate() {
            let l = len[s] as u32;
            if i > 0 {
                c = (c + 1) << (l - prev);
            }
            code[s] = c as u16;
            prev = l;
        }
        let mut dec = vec![0u16; 1 << MAX_LEN];
        for s in 0..256 {
            let l = len[s] as usize;
            if l == 0 {
                continue;
            }
            let base = (code[s] as usize) << (MAX_LEN - l);
            for k in 0..1usize << (MAX_LEN - l) {
                dec[base + k] = s as u16 | (l as u16) << 8;
            }
        }
        Huff { len, code, dec }
    }
}

struct BitW<'a> {
    buf: &'a mut [u8],
    pos: usize,
}
impl BitW<'_> {
    fn put(&mut self, code: u16, len: usize) -> bool {
        if self.pos + len > self.buf.len() * 8 {
            return false;
        }
        for k in (0..len).rev() {
            if (code >> k) & 1 == 1 {
                self.buf[self.pos >> 3] |= 0x80 >> (self.pos & 7);
            }
            self.pos += 1;
        }
        true
    }
}

/// Encode up to R rows (bf16 bits) into one page; false when the codes do not fit (the page spills).
pub fn encode_page(rows: &[[u16; DIM]], h: &Huff, page: &mut [u8; PAGE]) -> bool {
    debug_assert!(rows.len() <= R);
    page.fill(0);
    let (head, codes) = page.split_at_mut(CODES);
    let mut w = BitW { buf: codes, pos: 0 };
    for (i, row) in rows.iter().enumerate() {
        head[2 * i..2 * i + 2].copy_from_slice(&(w.pos as u16).to_le_bytes());
        for (j, &b) in row.iter().enumerate() {
            head[SM + i * DIM + j] = (((b >> 15) as u8) << 7) | (b & 0x7f) as u8;
            let e = ((b >> 7) & 0xff) as usize;
            if h.len[e] == 0 || !w.put(h.code[e], h.len[e] as usize) {
                return false;
            }
        }
    }
    true
}

/// Row i of an encoded page → bf16 bits.
pub fn decode_row(page: &[u8], i: usize, h: &Huff, out: &mut [u16; DIM]) {
    let pos = u16::from_le_bytes([page[2 * i], page[2 * i + 1]]) as usize;
    decode_bits(&page[SM + i * DIM..SM + (i + 1) * DIM], &page[CODES..], pos, h, out);
}

/// One row from its sign / mantissa bytes and its exponent codes starting at bit `pos` of `codes`.
fn decode_bits(sm: &[u8], codes: &[u8], mut pos: usize, h: &Huff, out: &mut [u16; DIM]) {
    for j in 0..DIM {
        // 12 bits from bit `pos` (zero-filled past the region's end)
        let byte = pos >> 3;
        let mut v = 0u32;
        for k in 0..3 {
            v = v << 8 | codes.get(byte + k).copied().unwrap_or(0) as u32;
        }
        let win = (v >> (12 - (pos & 7))) & 0xfff;
        let d = h.dec[win as usize];
        let (e, l) = ((d & 0xff) as u16, (d >> 8) as usize);
        pos += l;
        let s = sm[j] as u16;
        out[j] = (s >> 7) << 15 | e << 7 | (s & 0x7f);
    }
}

/// One row on its own in the page coding: 160 sign / mantissa bytes, then its exponent codes (MSB first, zero-padded
/// to a byte). None when an exponent has no code (such a row is kept raw).
pub fn encode_row(row: &[u16; DIM], h: &Huff) -> Option<Vec<u8>> {
    let mut v: Vec<u8> = row.iter().map(|&b| (((b >> 15) as u8) << 7) | (b & 0x7f) as u8).collect();
    let mut bits = vec![0u8; DIM * MAX_LEN / 8];
    let mut w = BitW { buf: &mut bits, pos: 0 };
    for &b in row {
        let e = ((b >> 7) & 0xff) as usize;
        if h.len[e] == 0 || !w.put(h.code[e], h.len[e] as usize) {
            return None;
        }
    }
    let n = w.pos.div_ceil(8);
    v.extend_from_slice(&bits[..n]);
    Some(v)
}

/// The in-memory hot set in the page coding (`ngram-pg-hot.bin`, replaces pk12's `ngram-hot.bin`): the rows training
/// text uses most, hottest first in the file; the hottest that fit the budget are loaded.
///
/// ```text
/// header (32 B)  magic BSPKPGH1, table rows (u64), rows in the file (u64), blob bytes (u64)
/// ids            u32 LE per row, hottest first
/// ends           u32 LE per row: end offset of its blob in the blob area; bit 31 set = the blob is raw bf16 (320 B)
/// blobs          encode_row output (or raw bf16), same order
/// ```
pub const HOT_MAGIC: &[u8; 8] = b"BSPKPGH1";

pub struct PgHot {
    /// ascending; `span[k]` = (offset, length, raw) of ids[k]'s blob in `data`
    ids: Vec<u32>,
    span: Vec<(u32, u16, bool)>,
    data: Vec<u8>,
    huff: std::sync::Arc<Huff>,
}

impl PgHot {
    /// Write the hot set for `ranked` ids (hottest first) from the table itself.
    pub fn build(pg: &PagedTable, ranked: &[u32], path: &Path) -> Result<(usize, usize)> {
        use std::io::Write;
        let mut ends = Vec::with_capacity(ranked.len());
        let mut blobs = Vec::new();
        let mut n_raw = 0;
        for &r in ranked {
            let row = pg.row_bits(r as u64)?;
            match encode_row(&row, &pg.huff) {
                Some(b) => {
                    blobs.extend_from_slice(&b);
                    ends.push(blobs.len() as u32);
                }
                None => {
                    for x in row {
                        blobs.extend_from_slice(&x.to_le_bytes());
                    }
                    ends.push(blobs.len() as u32 | 1 << 31);
                    n_raw += 1;
                }
            }
            ensure!(blobs.len() < 1 << 31, "hot set blobs over 2 GiB");
        }
        let tmp = path.with_extension("bin.tmp");
        let mut f = std::io::BufWriter::new(File::create(&tmp)?);
        f.write_all(HOT_MAGIC)?;
        f.write_all(&pg.n_rows.to_le_bytes())?;
        f.write_all(&(ranked.len() as u64).to_le_bytes())?;
        f.write_all(&(blobs.len() as u64).to_le_bytes())?;
        for &r in ranked {
            f.write_all(&r.to_le_bytes())?;
        }
        for &e in &ends {
            f.write_all(&e.to_le_bytes())?;
        }
        f.write_all(&blobs)?;
        f.flush()?;
        drop(f);
        std::fs::rename(&tmp, path)?;
        Ok((ranked.len(), n_raw))
    }

    /// The hottest rows that fit `budget` bytes (blobs + 10 B of index per row).
    pub fn load(path: &Path, pg: &PagedTable, budget: u64) -> Result<PgHot> {
        let f = File::open(path)?;
        let mut h = [0u8; 32];
        f.read_exact_at(&mut h, 0)?;
        ensure!(&h[0..8] == HOT_MAGIC, "{}: bad magic", path.display());
        ensure!(u64::from_le_bytes(h[8..16].try_into().unwrap()) == pg.n_rows, "{}: table row count", path.display());
        let n_file = u64::from_le_bytes(h[16..24].try_into().unwrap()) as usize;
        let mut raw = vec![0u8; n_file * 8];
        f.read_exact_at(&mut raw, 32)?;
        let ranked: Vec<u32> = raw[..n_file * 4].chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let ends: Vec<u32> = raw[n_file * 4..].chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let end = |k: usize| (ends[k] & !(1 << 31)) as u64;
        let mut n = 0;
        while n < n_file && end(n) + 10 * (n as u64 + 1) <= budget {
            n += 1;
        }
        let mut blobs = vec![0u8; if n > 0 { end(n - 1) as usize } else { 0 }];
        f.read_exact_at(&mut blobs, 32 + 8 * n_file as u64)?;
        let mut o: Vec<usize> = (0..n).collect();
        o.sort_unstable_by_key(|&k| ranked[k]);
        let ids: Vec<u32> = o.iter().map(|&k| ranked[k]).collect();
        ensure!(ids.windows(2).all(|w| w[0] < w[1]) && ids.last().map_or(true, |&x| (x as u64) < pg.n_rows), "{}: ids", path.display());
        let span = o
            .iter()
            .map(|&k| {
                let a = if k == 0 { 0 } else { end(k - 1) };
                (a as u32, (end(k) - a) as u16, ends[k] >> 31 == 1)
            })
            .collect();
        Ok(PgHot { ids, span, data: blobs, huff: pg.huff.clone() })
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn bytes(&self) -> usize {
        self.data.len() + self.ids.len() * 10
    }

    pub fn contains(&self, r: u64) -> bool {
        u32::try_from(r).is_ok_and(|r| self.ids.binary_search(&r).is_ok())
    }

    /// Row `r` (bf16 bits) when the hot set holds it.
    pub fn row_bits(&self, r: u64) -> Option<[u16; DIM]> {
        let k = self.ids.binary_search(&u32::try_from(r).ok()?).ok()?;
        let (a, l, raw) = self.span[k];
        let b = &self.data[a as usize..a as usize + l as usize];
        let mut out = [0u16; DIM];
        if raw {
            for (i, c) in b.chunks_exact(2).enumerate() {
                out[i] = u16::from_le_bytes([c[0], c[1]]);
            }
        } else {
            decode_bits(&b[..DIM], &b[DIM..], 0, &self.huff, &mut out);
        }
        Some(out)
    }
}

pub fn bf16_to_f32(b: &[u16; DIM]) -> Vec<f32> {
    b.iter().map(|&x| f32::from_bits((x as u32) << 16)).collect()
}

/// Read access to a paged table.
pub struct PagedTable {
    file: File,
    side: File,
    n_rows: u64,
    huff: std::sync::Arc<Huff>,
    spill: std::sync::Arc<Vec<u64>>,
    /// spilled pages before word w
    rank: std::sync::Arc<Vec<u32>>,
}

impl PagedTable {
    pub fn open(dir: &Path) -> Result<PagedTable> {
        let file = File::open(dir.join("ngram-pg.bin"))?;
        let mut h = [0u8; PAGE];
        file.read_exact_at(&mut h, 0)?;
        ensure!(&h[0..8] == MAGIC, "ngram-pg.bin: bad magic");
        let n_rows = u64::from_le_bytes(h[8..16].try_into().unwrap());
        ensure!(u32::from_le_bytes(h[16..20].try_into().unwrap()) as usize == R, "ngram-pg.bin: rows per page");
        let mut len = [0u8; 256];
        len.copy_from_slice(&h[20..276]);
        let sp = std::fs::read(dir.join("ngram-pg-spill.bin"))?;
        let n_pages = u64::from_le_bytes(sp[0..8].try_into().unwrap());
        ensure!(n_pages == n_rows.div_ceil(R as u64), "ngram-pg-spill.bin: page count");
        let spill: Vec<u64> = sp[16..].chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
        let mut rank = Vec::with_capacity(spill.len() + 1);
        let mut acc = 0u32;
        for w in &spill {
            rank.push(acc);
            acc += w.count_ones();
        }
        Ok(PagedTable {
            file,
            side: File::open(dir.join("ngram-pg-side.bin"))?,
            n_rows,
            huff: std::sync::Arc::new(Huff::from_lengths(len)),
            spill: std::sync::Arc::new(spill),
            rank: std::sync::Arc::new(rank),
        })
    }

    pub fn n_rows(&self) -> u64 {
        self.n_rows
    }

    pub fn try_clone(&self) -> Result<PagedTable> {
        Ok(PagedTable { file: self.file.try_clone()?, side: self.side.try_clone()?, n_rows: self.n_rows, huff: self.huff.clone(),
                        spill: self.spill.clone(), rank: self.rank.clone() })
    }

    /// Index among the spilled pages, when page `p` spilled.
    fn spilled(&self, p: u64) -> Option<u64> {
        let (w, b) = ((p / 64) as usize, p % 64);
        let word = *self.spill.get(w)?;
        ((word >> b) & 1 == 1).then(|| self.rank[w] as u64 + (word & ((1u64 << b) - 1)).count_ones() as u64)
    }

    /// The byte offset of row `r`'s page in ngram-pg.bin (one aligned 4 KiB read), or None when it spilled.
    pub fn page_offset(&self, r: u64) -> Option<u64> {
        let p = r / R as u64;
        self.spilled(p).is_none().then_some((p + 1) * PAGE as u64)
    }

    /// Row `r` (bf16 bits) out of its page's bytes (as read at `page_offset`).
    pub fn row_from_page(&self, page: &[u8], r: u64, out: &mut [u16; DIM]) {
        decode_row(page, (r % R as u64) as usize, &self.huff, out);
    }

    pub fn row_bits(&self, r: u64) -> Result<[u16; DIM]> {
        ensure!(r < self.n_rows, "n-gram row {r} out of range");
        let mut out = [0u16; DIM];
        let p = r / R as u64;
        if let Some(k) = self.spilled(p) {
            let mut b = [0u8; RAW_ROW];
            self.side.read_exact_at(&mut b, (k * R as u64 + r % R as u64) * RAW_ROW as u64)?;
            for (i, c) in b.chunks_exact(2).enumerate() {
                out[i] = u16::from_le_bytes([c[0], c[1]]);
            }
            return Ok(out);
        }
        let mut page = [0u8; PAGE];
        self.file.read_exact_at(&mut page, (p + 1) * PAGE as u64)?;
        self.row_from_page(&page, r, &mut out);
        Ok(out)
    }

    pub fn row(&self, r: u64) -> Result<Vec<f32>> {
        Ok(bf16_to_f32(&self.row_bits(r)?))
    }

    /// Read row `r`'s page and drop it (page-cache warming).
    pub fn touch(&self, r: u64) {
        if let Some(off) = self.page_offset(r) {
            let mut page = [0u8; PAGE];
            let _ = self.file.read_exact_at(&mut page, off);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rng(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }

    #[test]
    fn pages_roundtrip() {
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut counts = [0u64; 256];
        let rows: Vec<[u16; DIM]> = (0..R * 50)
            .map(|_| {
                let mut r = [0u16; DIM];
                for v in r.iter_mut() {
                    // exponents concentrated near 120, a few far ones, random sign / mantissa
                    let e = if rng(&mut s) % 1000 == 0 { (rng(&mut s) % 256) as u16 } else { 118 + (rng(&mut s) % 4) as u16 };
                    *v = ((rng(&mut s) & 1) as u16) << 15 | e << 7 | (rng(&mut s) & 0x7f) as u16;
                }
                r
            })
            .collect();
        for r in &rows {
            for &b in r {
                counts[((b >> 7) & 0xff) as usize] += 1;
            }
        }
        let h = Huff::from_counts(&counts);
        assert!(h.len.iter().all(|&l| l as usize <= MAX_LEN));
        let mut page = [0u8; PAGE];
        let mut fits = 0;
        for chunk in rows.chunks(R) {
            if !encode_page(chunk, &h, &mut page) {
                continue;
            }
            fits += 1;
            for (i, want) in chunk.iter().enumerate() {
                let mut got = [0u16; DIM];
                decode_row(&page, i, &h, &mut got);
                assert_eq!(&got, want);
            }
        }
        assert!(fits > 0);
    }

    #[test]
    fn hot_rows_roundtrip() {
        let mut seed = 7u64;
        let mut c = [0u64; 256];
        let rows: Vec<[u16; DIM]> = (0..50)
            .map(|_| {
                let mut r = [0u16; DIM];
                for x in r.iter_mut() {
                    let e = 112 + (rng(&mut seed) % 16) as u16;
                    *x = ((rng(&mut seed) & 1) as u16) << 15 | e << 7 | (rng(&mut seed) & 0x7f) as u16;
                    c[e as usize] += 1;
                }
                r
            })
            .collect();
        let h = Huff::from_counts(&c);
        for r in &rows {
            let b = encode_row(r, &h).unwrap();
            let mut out = [0u16; DIM];
            decode_bits(&b[..DIM], &b[DIM..], 0, &h, &mut out);
            assert_eq!(&out, r);
        }
        let mut odd = rows[0];
        odd[3] = 200 << 7;
        assert!(encode_row(&odd, &h).is_none());
    }

    #[test]
    fn length_limit() {
        // a very skewed distribution: Huffman would exceed 12 bits
        let mut c = [0u64; 256];
        for (i, x) in c.iter_mut().enumerate() {
            *x = 1u64 << (40 - (i / 8).min(40));
        }
        let h = Huff::from_counts(&c);
        assert!(h.len.iter().all(|&l| l as usize <= MAX_LEN));
        let k: u64 = h.len.iter().map(|&l| 1u64 << (MAX_LEN - l as usize)).sum();
        assert!(k <= 1 << MAX_LEN);
    }
}

#[cfg(test)]
mod efficiency {
    use super::*;
    /// The table's exponent distribution (head sample): the length-limited code stays within 0.15 bit of entropy.
    #[test]
    fn mean_len_skewed() {
        let p = [(119usize, 0.305f64), (120, 0.253), (118, 0.195), (117, 0.104), (116, 0.053), (121, 0.038), (115, 0.026), (114, 0.013)];
        let mut c = [0u64; 256];
        let mut rest = 1.0;
        for &(s, q) in &p {
            c[s] = (q * 1e8) as u64;
            rest -= q;
        }
        for s in 100..114 {
            c[s] = (rest / 14.0 * 1e8) as u64;
        }
        let h = Huff::from_counts(&c);
        let tot: u64 = c.iter().sum();
        let mean: f64 = c.iter().zip(h.len.iter()).map(|(&n, &l)| n as f64 * l as f64).sum::<f64>() / tot as f64;
        let ent: f64 = c.iter().filter(|&&n| n > 0).map(|&n| { let q = n as f64 / tot as f64; -q * q.log2() }).sum();
        assert!(mean < ent + 0.15, "mean {mean:.3} vs entropy {ent:.3}");
    }
}
