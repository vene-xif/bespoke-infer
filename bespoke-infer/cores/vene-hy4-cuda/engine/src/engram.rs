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
