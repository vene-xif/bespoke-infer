//! Pack the PLE n-gram table into 4 KiB Huffman pages (WORKPLAN P0a; see `bespoke_model::ngram_pages`).
//!
//! `ngram_pages BF16_DIR OUT_DIR [--rows N]` — builds the exponent code from a sample of BF16_DIR/ngram-bf16.bin, then
//! streams the table, encodes 19 rows per page, verifies every row of every page by decoding it against the source
//! bits before writing, and writes OUT_DIR/ngram-pg.bin, ngram-pg-spill.bin and ngram-pg-side.bin. Source pages are
//! dropped from the page cache after each chunk. Run under `nice -n 19 ionice -c3`, never during a benchmark.
use anyhow::{bail, ensure, Result};
use bespoke_model::ngram_pages::*;
use rayon::prelude::*;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::os::unix::fs::FileExt;
use std::os::unix::io::AsRawFd;
use std::path::PathBuf;

const CHUNK_PAGES: usize = 1 << 14; // 311,296 rows, ~100 MB of source per chunk

fn rows_of(raw: &[u8]) -> Vec<[u16; DIM]> {
    raw.chunks_exact(RAW_ROW)
        .map(|c| {
            let mut r = [0u16; DIM];
            for (i, b) in c.chunks_exact(2).enumerate() {
                r[i] = u16::from_le_bytes([b[0], b[1]]);
            }
            r
        })
        .collect()
}

fn drop_cache(f: &File, off: u64, len: u64) {
    unsafe { libc::posix_fadvise(f.as_raw_fd(), off as i64, len as i64, libc::POSIX_FADV_DONTNEED) };
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 3 {
        bail!("usage: ngram_pages BF16_DIR OUT_DIR [--rows N] | ngram_pages --verify BF16_DIR PG_DIR [N]");
    }
    if a[1] == "--hot" {
        // `--hot PG_DIR OLD_HOT`: the hot set in the pages coding, for the ranked ids of a pk12 hot set (`ngram-hot.bin`,
        // magic BSPKHOT2: header 32 B, then u32 ids hottest first), every row checked against the pages after writing
        let dir = PathBuf::from(&a[2]);
        let pg = PagedTable::open(&dir)?;
        let old = std::fs::read(&a[3])?;
        ensure!(&old[0..8] == b"BSPKHOT2", "{}: not a pk12 hot set", a[3]);
        ensure!(u64::from_le_bytes(old[8..16].try_into()?) == pg.n_rows(), "hot set of another table");
        let n = u64::from_le_bytes(old[16..24].try_into()?) as usize;
        let ranked: Vec<u32> = old[32..32 + 4 * n].chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let out = dir.join("ngram-pg-hot.bin");
        let (rows, raw) = PgHot::build(&pg, &ranked, &out)?;
        let h = PgHot::load(&out, &pg, u64::MAX)?;
        ensure!(h.len() == rows, "reloaded {} of {rows} rows", h.len());
        let bad = ranked.par_iter().filter(|&&r| h.row_bits(r as u64).map_or(true, |b| b != pg.row_bits(r as u64).unwrap())).count();
        println!("hot set: {rows} rows ({raw} raw), {} MiB in memory, {bad} differ from the pages", h.bytes() >> 20);
        ensure!(bad == 0, "hot set verify failed");
        return Ok(());
    }
    if a[1] == "--verify" {
        // `--verify BF16_DIR PG_DIR [N]`: N random rows (default 2M) plus the first rows of every spilled page, read back
        // through NgramTable (the files as written, the hot set disabled) against the BF16 source, bit for bit
        std::env::set_var("BESPOKE_NG_HOT_MIB", "0");
        let src = File::open(PathBuf::from(&a[2]).join("ngram-bf16.bin"))?;
        let tab = bespoke_model::flashnext::NgramTable::open(&PathBuf::from(&a[3]))?;
        let pg = PagedTable::open(&PathBuf::from(&a[3]))?;
        let n: usize = a.get(4).map(|x| x.parse()).transpose()?.unwrap_or(2_000_000);
        let rows = pg.n_rows();
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut ids: Vec<u64> = (0..n).map(|_| { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed % rows }).collect();
        ids.extend((0..rows).step_by(R).filter(|&r| pg.page_offset(r).is_none()).take(100_000));
        ids.push(rows - 1);
        let bad: usize = ids
            .par_iter()
            .map(|&r| -> Result<usize> {
                let mut b = vec![0u8; RAW_ROW];
                src.read_exact_at(&mut b, r * RAW_ROW as u64)?;
                let want: Vec<f32> = b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect();
                let got = tab.row(r)?;
                Ok((got.iter().zip(&want).any(|(x, y)| x.to_bits() != y.to_bits())) as usize)
            })
            .sum::<Result<usize>>()?;
        println!("verify: {} rows checked ({} from spilled pages), {bad} differ", ids.len(), ids.len() - n - 1);
        ensure!(bad == 0, "verify failed");
        return Ok(());
    }
    let (src_dir, out_dir) = (PathBuf::from(&a[1]), PathBuf::from(&a[2]));
    let src = File::open(src_dir.join("ngram-bf16.bin"))?;
    let total = src.metadata()?.len() / RAW_ROW as u64;
    let n_rows = match a.iter().position(|x| x == "--rows") {
        Some(i) => a[i + 1].parse::<u64>()?.min(total),
        None => total,
    };
    let n_pages = n_rows.div_ceil(R as u64);
    eprintln!("[ngram_pages] {n_rows} rows, {n_pages} pages");

    // 1. the exponent code from ~1/32 of the table (every 32nd chunk)
    let t0 = std::time::Instant::now();
    let n_chunks = n_pages.div_ceil(CHUNK_PAGES as u64);
    let sample: Vec<u64> = (0..n_chunks).step_by(32).collect();
    let counts: [u64; 256] = sample
        .par_iter()
        .map(|&ch| -> Result<[u64; 256]> {
            let r0 = ch * (CHUNK_PAGES * R) as u64;
            let n = ((CHUNK_PAGES * R) as u64).min(n_rows - r0) as usize;
            let mut raw = vec![0u8; n * RAW_ROW];
            src.read_exact_at(&mut raw, r0 * RAW_ROW as u64)?;
            drop_cache(&src, r0 * RAW_ROW as u64, raw.len() as u64);
            let mut c = [0u64; 256];
            for row in rows_of(&raw) {
                for b in row {
                    c[((b >> 7) & 0xff) as usize] += 1;
                }
            }
            Ok(c)
        })
        .try_reduce(|| [0u64; 256], |mut x, y| {
            for i in 0..256 {
                x[i] += y[i];
            }
            Ok(x)
        })?;
    let h = Huff::from_counts(&counts);
    let total_sym: u64 = counts.iter().sum();
    let mean_bits = counts.iter().zip(h.len.iter()).map(|(&c, &l)| c as f64 * l as f64).sum::<f64>() / total_sym as f64;
    eprintln!("[ngram_pages] code from {} sampled chunks: {:.3} bits per exponent, max length {} ({:.1} s)", sample.len(), mean_bits,
              h.len.iter().max().unwrap(), t0.elapsed().as_secs_f64());

    // 2. the pages
    std::fs::create_dir_all(&out_dir)?;
    let mut pg = BufWriter::with_capacity(64 << 20, File::create(out_dir.join("ngram-pg.bin.tmp"))?);
    let mut side = BufWriter::with_capacity(16 << 20, File::create(out_dir.join("ngram-pg-side.bin.tmp"))?);
    let mut hdr = [0u8; PAGE];
    hdr[0..8].copy_from_slice(MAGIC);
    hdr[8..16].copy_from_slice(&n_rows.to_le_bytes());
    hdr[16..20].copy_from_slice(&(R as u32).to_le_bytes());
    hdr[20..276].copy_from_slice(&h.len);
    pg.write_all(&hdr)?;
    let mut spill = vec![0u64; (n_pages as usize).div_ceil(64)];
    let mut n_spill = 0u64;
    let t1 = std::time::Instant::now();
    for ch in 0..n_chunks {
        let r0 = ch * (CHUNK_PAGES * R) as u64;
        let n = ((CHUNK_PAGES * R) as u64).min(n_rows - r0) as usize;
        let mut raw = vec![0u8; n * RAW_ROW];
        src.read_exact_at(&mut raw, r0 * RAW_ROW as u64)?;
        drop_cache(&src, r0 * RAW_ROW as u64, raw.len() as u64);
        let rows = rows_of(&raw);
        // encode and verify every page in parallel: Some(page) or None (spills)
        let pages: Vec<Option<Box<[u8; PAGE]>>> = rows
            .par_chunks(R)
            .map(|chunk| -> Result<Option<Box<[u8; PAGE]>>> {
                let mut page = Box::new([0u8; PAGE]);
                if !encode_page(chunk, &h, &mut page) {
                    return Ok(None);
                }
                let mut got = [0u16; DIM];
                for (i, want) in chunk.iter().enumerate() {
                    decode_row(&page[..], i, &h, &mut got);
                    ensure!(&got == want, "page decode mismatch");
                }
                Ok(Some(page))
            })
            .collect::<Result<_>>()?;
        for (k, p) in pages.iter().enumerate() {
            let pi = ch * CHUNK_PAGES as u64 + k as u64;
            match p {
                Some(page) => pg.write_all(&page[..])?,
                None => {
                    // a placeholder page (never read) keeps the pages at fixed offsets; the rows go to the side file
                    pg.write_all(&[0u8; PAGE])?;
                    spill[(pi / 64) as usize] |= 1 << (pi % 64);
                    n_spill += 1;
                    let lo = k * R;
                    let hi = (lo + R).min(rows.len());
                    side.write_all(&raw[lo * RAW_ROW..hi * RAW_ROW])?;
                    side.write_all(&vec![0u8; (R - (hi - lo)) * RAW_ROW])?;
                }
            }
        }
        if ch % 64 == 63 || ch + 1 == n_chunks {
            let done = (ch + 1) as f64 / n_chunks as f64;
            eprintln!("[ngram_pages] {:.1} % ({} spilled pages so far), {:.0} s elapsed, ~{:.0} s left", 100.0 * done, n_spill,
                      t1.elapsed().as_secs_f64(), t1.elapsed().as_secs_f64() * (1.0 / done - 1.0));
        }
    }
    pg.flush()?;
    side.flush()?;
    let mut sp = Vec::with_capacity(16 + spill.len() * 8);
    sp.extend_from_slice(&n_pages.to_le_bytes());
    sp.extend_from_slice(&n_spill.to_le_bytes());
    for w in &spill {
        sp.extend_from_slice(&w.to_le_bytes());
    }
    std::fs::write(out_dir.join("ngram-pg-spill.bin"), &sp)?;
    std::fs::rename(out_dir.join("ngram-pg-side.bin.tmp"), out_dir.join("ngram-pg-side.bin"))?;
    std::fs::rename(out_dir.join("ngram-pg.bin.tmp"), out_dir.join("ngram-pg.bin"))?;
    let bytes = (n_pages + 1) * PAGE as u64 + n_spill * (R * RAW_ROW) as u64;
    eprintln!("[ngram_pages] done: {n_pages} pages, {n_spill} spilled ({:.3} %), {:.2} GB = {:.1} % of BF16, {:.0} s",
              100.0 * n_spill as f64 / n_pages as f64, bytes as f64 / 1e9, 100.0 * bytes as f64 / (n_rows * RAW_ROW as u64) as f64,
              t1.elapsed().as_secs_f64());
    Ok(())
}
