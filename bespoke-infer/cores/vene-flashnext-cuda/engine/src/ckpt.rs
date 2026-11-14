//! Pinned prompt-cache storage (W1 step 7): checkpoints exported straight into one page-locked arena allocated at start
//! (`BESPOKE_PCACHE_RAM_MB`, in `CHUNK` pieces) and imported straight from it, by DMA. A fresh heap buffer per export
//! cost ~120 ms of first-touch page faults per 336 MiB (DMA itself ~9 ms), and the cache's clone on import as much
//! again; huge pages stalled on compaction. The byte layout is the one `export_checkpoint` writes, split over chunks.

use anyhow::{ensure, Result};
use cudarc::driver::sys;
use std::sync::{Arc, Mutex};

/// Chunk size of the arena.
pub const CHUNK: usize = 32 << 20;

pub struct PinnedArena {
    base: *mut u8,
    n: usize,
    free: Mutex<Vec<usize>>,
}

unsafe impl Send for PinnedArena {}
unsafe impl Sync for PinnedArena {}

impl PinnedArena {
    /// `bytes` rounded up to whole chunks, page-locked (portable: usable from any context / thread).
    pub fn new(bytes: usize) -> Result<Arc<PinnedArena>> {
        let n = bytes.div_ceil(CHUNK).max(1);
        let mut p: *mut std::ffi::c_void = std::ptr::null_mut();
        let r = unsafe { sys::cuMemHostAlloc(&mut p, n * CHUNK, sys::CU_MEMHOSTALLOC_PORTABLE) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "prompt-cache arena ({} MiB): {r:?}", (n * CHUNK) >> 20);
        Ok(Arc::new(PinnedArena { base: p as *mut u8, n, free: Mutex::new((0..n).rev().collect()) }))
    }

    pub fn bytes(&self) -> usize {
        self.n * CHUNK
    }

    pub fn free_bytes(&self) -> usize {
        self.free.lock().unwrap().len() * CHUNK
    }

    /// A blob of `len` bytes, or None when the arena lacks the chunks.
    pub fn alloc(self: &Arc<Self>, len: usize) -> Option<PinnedBlob> {
        let need = len.div_ceil(CHUNK);
        let mut f = self.free.lock().unwrap();
        if f.len() < need {
            return None;
        }
        let at = f.len() - need;
        let chunks = f.split_off(at);
        Some(PinnedBlob { chunks, len, arena: self.clone() })
    }

    fn chunk_ptr(&self, c: usize) -> *mut u8 {
        unsafe { self.base.add(c * CHUNK) }
    }
}

impl Drop for PinnedArena {
    fn drop(&mut self) {
        unsafe { sys::cuMemFreeHost(self.base as *mut _) };
    }
}

/// One checkpoint in the arena: `len` bytes over `chunks` (in order). Returns its chunks on drop.
pub struct PinnedBlob {
    chunks: Vec<usize>,
    len: usize,
    arena: Arc<PinnedArena>,
}

unsafe impl Send for PinnedBlob {}

impl PinnedBlob {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The bytes as (pointer, length) pieces in order.
    pub fn pieces(&self) -> impl Iterator<Item = (*mut u8, usize)> + '_ {
        let len = self.len;
        self.chunks.iter().enumerate().map(move |(i, &c)| (self.arena.chunk_ptr(c), CHUNK.min(len - i * CHUNK)))
    }

    /// Copy every byte into `w` (disk spill).
    pub fn write_to(&self, w: &mut dyn std::io::Write) -> std::io::Result<()> {
        for (p, n) in self.pieces() {
            w.write_all(unsafe { std::slice::from_raw_parts(p, n) })?;
        }
        Ok(())
    }
}

impl Drop for PinnedBlob {
    fn drop(&mut self) {
        let mut f = self.arena.free.lock().unwrap();
        f.extend(self.chunks.drain(..));
    }
}

/// Sequential writer over a blob: host bytes by memcpy, device sections by DMA straight into the chunks.
pub struct BlobWriter<'a> {
    blob: &'a PinnedBlob,
    off: usize,
}

impl<'a> BlobWriter<'a> {
    pub fn new(blob: &'a PinnedBlob) -> Self {
        BlobWriter { blob, off: 0 }
    }

    fn spans(&self, n: usize) -> Vec<(*mut u8, usize)> {
        let mut out = vec![];
        let (mut off, mut left) = (self.off, n);
        while left > 0 {
            let (c, inside) = (off / CHUNK, off % CHUNK);
            let take = left.min(CHUNK - inside);
            out.push((unsafe { self.blob.arena.chunk_ptr(self.blob.chunks[c]).add(inside) }, take));
            off += take;
            left -= take;
        }
        out
    }

    pub fn bytes(&mut self, b: &[u8]) -> Result<()> {
        ensure!(self.off + b.len() <= self.blob.len, "checkpoint blob overflow");
        let mut done = 0;
        for (p, n) in self.spans(b.len()) {
            unsafe { std::ptr::copy_nonoverlapping(b.as_ptr().add(done), p, n) };
            done += n;
        }
        self.off += b.len();
        Ok(())
    }

    pub fn device(&mut self, dp: u64, n: usize) -> Result<()> {
        ensure!(self.off + n <= self.blob.len, "checkpoint blob overflow");
        let mut done = 0;
        for (p, len) in self.spans(n) {
            // Cut at the KV host copy's registration boundaries (crate::flashnext::pin_split; harmless for device memory).
            for (o, l) in crate::flashnext::pin_split_at(done, len, 1 << 20) {
                let r = unsafe { sys::cuMemcpyDtoH_v2((p as *mut u8).add(o) as *mut _, dp + (done + o) as u64, l) };
                ensure!(r == sys::CUresult::CUDA_SUCCESS, "checkpoint export copy: {r:?}");
            }
            done += len;
        }
        self.off += n;
        Ok(())
    }
}

/// Source of a checkpoint's bytes for import: a contiguous slice (host buffer, disk) or a pinned blob.
pub enum CkSource<'a> {
    Slice(&'a [u8], usize),
    Blob(&'a PinnedBlob, usize),
}

impl<'a> CkSource<'a> {
    pub fn len(&self) -> usize {
        match self {
            CkSource::Slice(s, _) => s.len(),
            CkSource::Blob(b, _) => b.len,
        }
    }

    pub fn off(&self) -> usize {
        match self {
            CkSource::Slice(_, o) | CkSource::Blob(_, o) => *o,
        }
    }

    /// Host pointer pieces covering the next `n` bytes (advancing).
    pub fn take(&mut self, n: usize) -> Result<Vec<(*const u8, usize)>> {
        ensure!(self.off() + n <= self.len(), "checkpoint truncated");
        let out = match self {
            CkSource::Slice(s, o) => {
                let v = vec![(unsafe { s.as_ptr().add(*o) }, n)];
                *o += n;
                v
            }
            CkSource::Blob(b, o) => {
                let mut v = vec![];
                let (mut off, mut left) = (*o, n);
                while left > 0 {
                    let (c, inside) = (off / CHUNK, off % CHUNK);
                    let take = left.min(CHUNK - inside);
                    v.push((unsafe { b.arena.chunk_ptr(b.chunks[c]).add(inside) } as *const u8, take));
                    off += take;
                    left -= take;
                }
                *o += n;
                v
            }
        };
        Ok(out)
    }

    pub fn u64(&mut self) -> Result<u64> {
        let mut b = [0u8; 8];
        let mut i = 0;
        for (p, n) in self.take(8)? {
            unsafe { std::ptr::copy_nonoverlapping(p, b.as_mut_ptr().add(i), n) };
            i += n;
        }
        Ok(u64::from_le_bytes(b))
    }

    /// Whether the bytes are page-locked (DMA straight from them) or pageable (through a bounce buffer).
    pub fn pinned(&self) -> bool {
        matches!(self, CkSource::Blob(..))
    }
}
