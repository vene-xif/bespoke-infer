//! Pack the PLE n-gram table losslessly (see `bespoke_model::ngram_pack`).
//!
//! `ngram_pack IN_DIR OUT_DIR [--rows N]` — streams `IN_DIR/ngram-bf16.bin` in chunks, writes `OUT_DIR/ngram-pk12.bin`
//! and `OUT_DIR/ngram-pk12-exc.bin`, copies the JSON / sparse-row files, and verifies every packed row by decoding it
//! against the source bits (bit-exact) before writing. Source pages are dropped from the page cache after each chunk
//! (posix_fadvise DONTNEED) so a running engine's cached rows are not evicted wholesale; run under `nice -n 19 ionice
//! -c3` and only when no benchmark is running (the reads compete with the engine's n-gram reads on the same NVMe).
use anyhow::{bail, ensure, Result};
use bespoke_model::ngram_pack::*;
use rayon::prelude::*;
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::os::unix::fs::FileExt;
use std::os::unix::io::AsRawFd;
use std::path::PathBuf;

const CHUNK_ROWS: usize = 1 << 16; // 20 MB of source per chunk

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 3 {
        bail!("usage: ngram_pack IN_DIR OUT_DIR [--rows N] | ngram_pack --verify BF16_DIR PK12_DIR N");
    }
    if a[1] == "--compare-gguf" {
        // `--compare-gguf PK12_DIR GGUF [N]`: the GGUF's IQ4_NL rows (BESPOKE_PLE_GGUF) against the lossless table:
        // relative RMS error and the least-squares scale ratio over N random rows (a layout or scaling mismatch shows).
        use bespoke_model::flashnext::NgramTable;
        let pk = NgramTable::open(&PathBuf::from(&a[2]))?;
        std::env::set_var("BESPOKE_PLE_GGUF", &a[3]);
        let q = NgramTable::open(&PathBuf::from(&a[2]))?;
        let n: usize = a.get(4).map(|x| x.parse()).transpose()?.unwrap_or(20_000);
        let rows = 320_001_536u64;
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let ids: Vec<u64> = (0..n).map(|_| { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed % rows }).collect();
        let (mut e2, mut r2, mut xy) = (0f64, 0f64, 0f64);
        for &id in &ids {
            let (x, y) = (pk.row(id)?, q.row(id)?);
            for (p, q) in x.iter().zip(&y) {
                e2 += ((p - q) as f64).powi(2);
                r2 += (*p as f64).powi(2);
                xy += *p as f64 * *q as f64;
            }
        }
        println!("compare: {n} rows, rel RMS {:.4e}, scale (q·x / x·x) {:.5}", (e2 / r2).sqrt(), xy / r2);
        return Ok(());
    }
    if a[1] == "--hot" {
        // `--hot PK12_DIR IDS`: the hot set (cuda L-161) from IDS (u32 LE row ids, hottest first, tools/ngram_hot.py):
        // PK12_DIR/ngram-hot.bin with those rows' bytes copied from ngram-pk12.bin.
        let dir = PathBuf::from(&a[2]);
        std::env::set_var("BESPOKE_NG_HOT_MIB", "0");
        let tab = PackedTable::open(&dir)?;
        let raw = std::fs::read(&a[3])?;
        let ids: Vec<u32> = raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let mut seen = ids.clone();
        seen.sort_unstable();
        ensure!(seen.windows(2).all(|w| w[0] < w[1]) && seen.last().map_or(true, |&x| (x as u64) < tab.n_rows()), "ids: duplicate / out of range");
        let rows: Vec<[u8; ROW_BYTES]> = ids.par_iter().map(|&r| {
            let mut b = [0u8; ROW_BYTES];
            tab.table_row(r as u64, &mut b).map(|_| b)
        }).collect::<std::io::Result<_>>()?;
        let tmp = dir.join("ngram-hot.bin.tmp");
        let mut w = BufWriter::with_capacity(32 << 20, File::create(&tmp)?);
        let mut h = [0u8; HEADER];
        h[0..8].copy_from_slice(HOT_MAGIC);
        h[8..16].copy_from_slice(&tab.n_rows().to_le_bytes());
        h[16..24].copy_from_slice(&(ids.len() as u64).to_le_bytes());
        w.write_all(&h)?;
        w.write_all(&raw[..ids.len() * 4])?;
        for b in &rows {
            w.write_all(b)?;
        }
        w.into_inner().map_err(|e| e.into_error())?.sync_all()?;
        std::fs::rename(&tmp, dir.join("ngram-hot.bin"))?;
        println!("hot set: {} rows ({:.0} MiB)", ids.len(), (ids.len() * (ROW_BYTES + 4)) as f64 / (1u64 << 20) as f64);
        return Ok(());
    }
    if a[1] == "--hot-verify" {
        // `--hot-verify PK12_DIR [N]`: every hot row plus N random rows, read as the engine serves them (hot set
        // first), must equal the table file's bytes.
        let dir = PathBuf::from(&a[2]);
        let tab = PackedTable::open(&dir)?;
        ensure!(tab.hot_rows() > 0, "no hot set loaded from {}", dir.display());
        let n: usize = a.get(3).map(|x| x.parse()).transpose()?.unwrap_or(1_000_000);
        let rows = tab.n_rows();
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut ids: Vec<u64> = (0..n).map(|_| { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed % rows }).collect();
        let raw = std::fs::read(dir.join("ngram-hot.bin"))?;
        ids.extend(raw[HEADER..HEADER + tab.hot_rows() * 4].chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap()) as u64));
        let bad = ids.par_iter().filter(|&&id| {
            let (mut x, mut y) = ([0u8; ROW_BYTES], [0u8; ROW_BYTES]);
            tab.table_row(id, &mut x).unwrap();
            tab.served_row(id, &mut y).unwrap();
            x != y
        }).count();
        println!("hot-verify: {} rows compared ({} hot), {bad} differ", ids.len(), tab.hot_rows());
        ensure!(bad == 0, "hot rows differ");
        return Ok(());
    }
    if a[1] == "--verify" {
        // The engine's reader on both directories: N random rows (plus row 0 and the last) must be bitwise equal.
        use bespoke_model::flashnext::NgramTable;
        let (raw, pk) = (NgramTable::open(&PathBuf::from(&a[2]))?, NgramTable::open(&PathBuf::from(&a[3]))?);
        ensure!(pk.packed() && !raw.packed(), "--verify: want a bf16 directory, then a pk12 directory");
        let n: usize = a.get(4).map(|x| x.parse()).transpose()?.unwrap_or(100_000);
        let rows = File::open(PathBuf::from(&a[2]).join("ngram-bf16.bin"))?.metadata()?.len() / RAW_BYTES as u64;
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut ids: Vec<u64> = (0..n).map(|_| { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed % rows }).collect();
        ids.extend([0, rows - 1]);
        let bad = ids.par_iter().filter(|&&id| {
            let (x, y) = (raw.row(id).unwrap(), pk.row(id).unwrap());
            x.iter().zip(&y).any(|(p, q)| p.to_bits() != q.to_bits())
        }).count();
        println!("verify: {} rows compared, {bad} differ", ids.len());
        ensure!(bad == 0, "packed rows differ");
        return Ok(());
    }
    let (inp, out) = (PathBuf::from(&a[1]), PathBuf::from(&a[2]));
    let limit: Option<u64> = a.iter().position(|x| x == "--rows").map(|i| a[i + 1].parse()).transpose()?;
    std::fs::create_dir_all(&out)?;
    let src = File::open(inp.join("ngram-bf16.bin"))?;
    let len = src.metadata()?.len();
    ensure!(len % RAW_BYTES as u64 == 0, "source size {len} is not a multiple of {RAW_BYTES}");
    let n_rows = limit.unwrap_or(len / RAW_BYTES as u64).min(len / RAW_BYTES as u64);
    let mut rows_w = BufWriter::with_capacity(32 << 20, File::create(out.join("ngram-pk12.bin"))?);
    let mut h = [0u8; HEADER];
    h[0..8].copy_from_slice(MAGIC);
    h[8..16].copy_from_slice(&n_rows.to_le_bytes());
    h[16..20].copy_from_slice(&(ROW_DIM as u32).to_le_bytes());
    h[20..24].copy_from_slice(&(ROW_BYTES as u32).to_le_bytes());
    rows_w.write_all(&h)?;
    let exc_tmp = out.join("ngram-pk12-exc.raw.tmp");
    let mut exc_w = BufWriter::with_capacity(8 << 20, File::create(&exc_tmp)?);
    let mut exc_ids: Vec<u64> = vec![];
    let mut buf = vec![0u8; CHUNK_ROWS * RAW_BYTES];
    let t0 = std::time::Instant::now();
    let mut r0 = 0u64;
    while r0 < n_rows {
        let n = (CHUNK_ROWS as u64).min(n_rows - r0) as usize;
        let b = &mut buf[..n * RAW_BYTES];
        src.read_exact_at(b, r0 * RAW_BYTES as u64)?;
        unsafe { libc::posix_fadvise(src.as_raw_fd(), (r0 * RAW_BYTES as u64) as i64, (n * RAW_BYTES) as i64, libc::POSIX_FADV_DONTNEED) };
        // Encode + verify in parallel; exception rows come back as None.
        let enc: Vec<Option<[u8; ROW_BYTES]>> = b
            .par_chunks_exact(RAW_BYTES)
            .map(|raw| {
                let bits = bits_of(raw);
                let row = encode_row(&bits)?;
                let mut o = [0u16; ROW_DIM];
                decode_row(&row, &mut o);
                assert_eq!(o, bits, "decode mismatch"); // bit-exact or abort
                Some(row)
            })
            .collect();
        for (i, e) in enc.iter().enumerate() {
            match e {
                Some(row) => rows_w.write_all(row)?,
                None => {
                    let mut row = [0u8; ROW_BYTES];
                    row[0] = EXC;
                    rows_w.write_all(&row)?;
                    exc_ids.push(r0 + i as u64);
                    exc_w.write_all(&b[i * RAW_BYTES..(i + 1) * RAW_BYTES])?;
                }
            }
        }
        r0 += n as u64;
        if (r0 / CHUNK_ROWS as u64) % 64 == 0 || r0 == n_rows {
            let s = t0.elapsed().as_secs_f64();
            eprintln!("[pack] {r0}/{n_rows} rows ({:.1} %), {} exceptions, {:.0} MB/s", 100.0 * r0 as f64 / n_rows as f64,
                      exc_ids.len(), (r0 * RAW_BYTES as u64) as f64 / s / 1e6);
        }
    }
    rows_w.flush()?;
    exc_w.flush()?;
    drop(exc_w);
    // Side store: count, sorted ids (already ascending), raw rows.
    {
        let mut w = BufWriter::with_capacity(8 << 20, File::create(out.join("ngram-pk12-exc.bin"))?);
        w.write_all(&(exc_ids.len() as u64).to_le_bytes())?;
        for id in &exc_ids {
            w.write_all(&id.to_le_bytes())?;
        }
        let mut t = File::open(&exc_tmp)?;
        let mut v = vec![];
        t.read_to_end(&mut v)?;
        w.write_all(&v)?;
        w.flush()?;
    }
    std::fs::remove_file(&exc_tmp)?;
    for f in ["ngram-bf16.json", "sparse-rows.json", "sparse-rows.bin"] {
        if inp.join(f).exists() {
            std::fs::copy(inp.join(f), out.join(f))?;
        }
    }
    // Spot check through the reader: every exception row and a stride of normal rows.
    let pt = PackedTable::open(&out)?;
    let mut raw = [0u8; RAW_BYTES];
    let probe: Vec<u64> = exc_ids.iter().copied().chain((0..n_rows).step_by(9973)).collect();
    for r in probe {
        src.read_exact_at(&mut raw, r * RAW_BYTES as u64)?;
        let want: Vec<f32> = bits_of(&raw).iter().map(|&x| half::bf16::from_bits(x).to_f32()).collect();
        let got = pt.row(r)?;
        ensure!(want.iter().zip(&got).all(|(a, b)| a.to_bits() == b.to_bits()), "reader mismatch at row {r}");
    }
    let packed = std::fs::metadata(out.join("ngram-pk12.bin"))?.len() + std::fs::metadata(out.join("ngram-pk12-exc.bin"))?.len();
    eprintln!("[pack] done: {n_rows} rows, {} exceptions ({:.2} %), {:.2} GB → {:.2} GB ({:.1} %), {:.0} s",
              exc_ids.len(), 100.0 * exc_ids.len() as f64 / n_rows as f64, (n_rows * RAW_BYTES as u64) as f64 / 1e9,
              packed as f64 / 1e9, 100.0 * packed as f64 / (n_rows * RAW_BYTES as u64) as f64, t0.elapsed().as_secs_f64());
    Ok(())
}
