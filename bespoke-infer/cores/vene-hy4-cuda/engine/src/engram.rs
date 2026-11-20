//! The Engram table on disk (docs/plans/hy4-core.md §2: never loaded into RAM): rows of 96 FP8 values read with
//! O_DIRECT, page by page, on rayon's threads. A row may cross a 4 KiB page boundary; then two pages are read.

use anyhow::{Context, Result};
use rayon::prelude::*;
use std::fs::File;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::Path;

const PAGE: usize = 4096;

pub struct EngramReader {
    file: File,
    base: u64,
    dim: usize,
}

#[repr(align(4096))]
struct Buf([u8; 2 * PAGE]);

thread_local! {
    static BUF: std::cell::RefCell<Box<Buf>> = std::cell::RefCell::new(Box::new(Buf([0; 2 * PAGE])));
}

impl EngramReader {
    pub fn open(path: &Path, base: u64, dim: usize) -> Result<EngramReader> {
        let file = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECT)
            .open(path)
            .with_context(|| format!("Engram table {}", path.display()))?;
        Ok(EngramReader { file, base, dim })
    }

    /// Large batches (a prompt chunk): distinct rows only, in file order, on many threads (the NV2 needs a deep queue:
    /// HY4_EG_THREADS, default 128), then every request copied from its row. Small batches: `read_rows`.
    pub fn read_rows_many(&self, reqs: &[(usize, u64)], host: &mut [u8]) -> Result<()> {
        if reqs.len() < 4096 {
            return self.read_rows(reqs, host);
        }
        let dim = self.dim;
        let mut rows: Vec<u64> = reqs.iter().map(|r| r.1).collect();
        rows.sort_unstable();
        rows.dedup();
        let mut data = vec![0u8; rows.len() * dim];
        let threads: usize = std::env::var("HY4_EG_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(128);
        let next = std::sync::atomic::AtomicUsize::new(0);
        let dp = data.as_mut_ptr() as usize;
        let err = std::sync::Mutex::new(None::<anyhow::Error>);
        std::thread::scope(|sc| {
            for _ in 0..threads.min(rows.len()) {
                sc.spawn(|| {
                    let mut buf = Box::new(Buf([0; 2 * PAGE]));
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= rows.len() {
                            break;
                        }
                        let a = self.base + rows[i] * dim as u64;
                        let p0 = a / PAGE as u64 * PAGE as u64;
                        let within = (a - p0) as usize;
                        let n = if within + dim > PAGE { 2 * PAGE } else { PAGE };
                        let mut got = 0;
                        while got < n {
                            match self.file.read_at(&mut buf.0[got..n], p0 + got as u64) {
                                Ok(r) if r > 0 => got += r,
                                Ok(_) => {
                                    *err.lock().unwrap() = Some(anyhow::anyhow!("Engram table: short read"));
                                    return;
                                }
                                Err(e) => {
                                    *err.lock().unwrap() = Some(e.into());
                                    return;
                                }
                            }
                        }
                        unsafe { std::ptr::copy_nonoverlapping(buf.0.as_ptr().add(within), (dp + i * dim) as *mut u8, dim) };
                    }
                });
            }
        });
        if let Some(e) = err.into_inner().unwrap() {
            return Err(e);
        }
        for &(off, row) in reqs {
            let i = rows.binary_search(&row).unwrap();
            host[off..off + dim].copy_from_slice(&data[i * dim..(i + 1) * dim]);
        }
        Ok(())
    }

    /// For every (destination offset, row): the row's `dim` bytes into host[off ..].
    pub fn read_rows(&self, reqs: &[(usize, u64)], host: &mut [u8]) -> Result<()> {
        let dim = self.dim;
        let hp = host.as_mut_ptr() as usize;
        reqs.par_iter().try_for_each(|&(off, row)| -> Result<()> {
            let a = self.base + row * dim as u64;
            let p0 = a / PAGE as u64 * PAGE as u64;
            let within = (a - p0) as usize;
            let n = if within + dim > PAGE { 2 * PAGE } else { PAGE };
            BUF.with(|b| -> Result<()> {
                let mut b = b.borrow_mut();
                let buf = &mut b.0[..n];
                let mut got = 0;
                while got < n {
                    let r = self.file.read_at(&mut buf[got..], p0 + got as u64)?;
                    anyhow::ensure!(r > 0, "Engram table: short read at {}", p0 + got as u64);
                    got += r;
                }
                // SAFETY: each request writes its own disjoint dim bytes of host
                unsafe { std::ptr::copy_nonoverlapping(buf.as_ptr().add(within), (hp + off) as *mut u8, dim) };
                Ok(())
            })
        })
    }
}
