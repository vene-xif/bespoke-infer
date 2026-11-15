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
    if a[1] == "--to-q8" {
        // `--to-q8 SRC_DIR OUT_DIR`: the table as ggml Q8_0 rows (5 blocks of [f16 d, 32 × int8], 170 B a row; d = amax / 127,
        // q = round(x / d)) in OUT_DIR/ngram-q8.bin (24-byte header: magic, rows, row bytes), the JSON / sparse files copied.
        // A 54 GB table that fits in RAM beside the expert store (Strata's Q8_0 option; cuda L-159).
        use bespoke_model::flashnext::NgramTable;
        let (src, out) = (PathBuf::from(&a[2]), PathBuf::from(&a[3]));
        std::fs::create_dir_all(&out)?;
        for f in ["ngram-bf16.json", "sparse-rows.json", "sparse-rows.bin"] {
            if src.join(f).exists() {
                std::fs::copy(src.join(f), out.join(f))?;
            }
        }
        let tab = NgramTable::open(&src)?;
        let n_rows: u64 = 320_001_536;
        let mut w = BufWriter::with_capacity(64 << 20, File::create(out.join("ngram-q8.bin"))?);
        let mut h = [0u8; 24];
        h[0..8].copy_from_slice(b"BSPKQ8\0\0");
        h[8..16].copy_from_slice(&n_rows.to_le_bytes());
        h[16..20].copy_from_slice(&170u32.to_le_bytes());
        w.write_all(&h)?;
        let t0 = std::time::Instant::now();
        let mut r0 = 0u64;
        while r0 < n_rows {
            let n = (CHUNK_ROWS as u64).min(n_rows - r0);
            let blocks: Vec<Vec<u8>> = (r0..r0 + n).into_par_iter().map(|r| {
                let v = tab.row(r).expect("row");
                let mut o = Vec::with_capacity(170);
                for b in v.chunks_exact(32) {
                    let amax = b.iter().fold(0f32, |m, x| m.max(x.abs()));
                    let d = amax / 127.0;
                    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                    o.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
                    o.extend(b.iter().map(|x| (x * id).round().clamp(-127.0, 127.0) as i8 as u8));
                }
                o
            }).collect();
            for b in &blocks {
                w.write_all(b)?;
            }
            r0 += n;
            if r0 % (64 * CHUNK_ROWS as u64) == 0 || r0 == n_rows {
                eprintln!("to-q8: {r0} / {n_rows} rows, {:.0} s", t0.elapsed().as_secs_f64());
            }
        }
        w.flush()?;
        return Ok(());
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
