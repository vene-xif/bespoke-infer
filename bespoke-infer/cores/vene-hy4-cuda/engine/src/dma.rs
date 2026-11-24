//! The DMA fetch tier (H-020): the adaptive cache's PCIe fetches as copy-engine transfers instead of the zero-copy
//! `hy_fetch` kernel. After a layer's plan, `hy_dma_post` writes its jobs (source in the pinned store, destination slot) to
//! mapped host memory — always, zero jobs included, so the CPU tier can pair it with its own post. A `DmaIssuer` issues
//! them on its own stream, then a 4-byte copy of the post's sequence into a device flag (same stream: after the data);
//! `hy_dma_wait` (where `hy_fetch` ran) spins on the flag. Post (u64 words): [0] sequence (window · 64 + layer), [1]
//! jobs, then (source, destination) per job.
//!
//! H-023: the issuer runs on the CPU tier's own thread (one poller instead of two spinning threads, the copies issued
//! before the layer's CPU experts start); a standalone thread only when the CPU tier is off. Idle threads doze
//! (`bespoke_cpu::idle_wait`).

use crate::dev::Pinned;
use anyhow::{ensure, Result};
use cudarc::driver::{sys, CudaContext};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

pub const POST_WORDS: usize = 2 + 2 * 256;

/// What an issuing thread needs (Send: plain addresses).
#[derive(Clone)]
pub struct DmaCfg {
    pub ctx: Arc<CudaContext>,
    pub post_ptr: usize,
    pub flag: u64,
    /// H-025: the next-layer prefetch channel (its own post and landed flag; the same copy stream, after the layer's
    /// own fetches)
    pub pf_post_ptr: usize,
    pub pf_flag: u64,
    pub pf_on: bool,
    pub store_ptr: usize,
    pub store_dev: u64,
    pub blob: Vec<usize>,
}

pub struct DmaIssuer {
    cfg: DmaCfg,
    s: sys::CUstream,
    seqs: Pinned,
    pub last: u64,
    pub pf_last: u64,
    pub posts: u64,
    pub copies: u64,
}

impl DmaIssuer {
    /// In the issuing thread: binds the context, creates the copy stream.
    pub fn new(cfg: DmaCfg) -> Result<DmaIssuer> {
        cfg.ctx.bind_to_thread()?;
        let mut s: sys::CUstream = std::ptr::null_mut();
        let r = unsafe { sys::cuStreamCreate(&mut s, sys::CUstream_flags::CU_STREAM_NON_BLOCKING as u32) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuStreamCreate: {r:?}");
        Ok(DmaIssuer { cfg, s, seqs: Pinned::new(128 * 4)?, last: 0, pf_last: 0, posts: 0, copies: 0 })
    }
    /// Issue a new post's copies (the fetch channel, then the prefetch channel), if there is one; true when it did.
    pub fn pf_on(&self) -> bool {
        self.cfg.pf_on
    }
    pub fn poll(&mut self) -> bool {
        let a = self.poll_ch(false);
        let b = self.cfg.pf_post_ptr != 0 && self.poll_ch(true);
        a || b
    }
    fn poll_ch(&mut self, pf: bool) -> bool {
        let pw = (if pf { self.cfg.pf_post_ptr } else { self.cfg.post_ptr }) as *const u64;
        let seq = unsafe { std::ptr::read_volatile(pw) };
        if seq == if pf { self.pf_last } else { self.last } {
            return false;
        }
        std::sync::atomic::fence(Ordering::Acquire);
        if pf {
            self.pf_last = seq;
        } else {
            self.last = seq;
        }
        let il = (seq % 64) as usize;
        let nj = unsafe { std::ptr::read_volatile(pw.add(1)) } as usize;
        if nj == 0 {
            return true;
        }
        let b = self.cfg.blob.get(il).copied().unwrap_or(0);
        for j in 0..nj.min((POST_WORDS - 2) / 2) {
            let src = unsafe { std::ptr::read_volatile(pw.add(2 + 2 * j)) };
            let dst = unsafe { std::ptr::read_volatile(pw.add(3 + 2 * j)) };
            let host = (self.cfg.store_ptr as u64 + (src - self.cfg.store_dev)) as *const std::ffi::c_void;
            unsafe { sys::cuMemcpyHtoDAsync_v2(dst, host, b, self.s) };
        }
        let k = (seq % 64) as usize + if pf { 64 } else { 0 };
        let sw = self.seqs.ptr as *mut u32;
        unsafe {
            std::ptr::write_volatile(sw.add(k), seq as u32);
            sys::cuMemcpyHtoDAsync_v2(if pf { self.cfg.pf_flag } else { self.cfg.flag }, sw.add(k) as *const std::ffi::c_void, 4, self.s);
        }
        self.posts += 1;
        self.copies += nj as u64;
        true
    }
}

impl Drop for DmaIssuer {
    fn drop(&mut self) {
        unsafe {
            sys::cuStreamSynchronize(self.s);
            sys::cuStreamDestroy_v2(self.s);
        }
        if self.posts > 0 {
            eprintln!("hy4 dma: {} posts with copies, {} copies", self.posts, self.copies);
        }
    }
}

pub struct DmaTier {
    pub post: Pinned,
    /// device u32: the last sequence whose copies landed
    pub flag: u64,
    /// H-025 prefetch channel
    pub pf_post: Pinned,
    pub pf_flag: u64,
    pub cfg: DmaCfg,
    stop: Arc<AtomicBool>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl DmaTier {
    /// The post buffer and flag; no thread yet (`spawn` for a standalone poller, else the CPU tier takes `cfg`).
    pub fn new(ctx: Arc<CudaContext>, blob: Vec<usize>, store_ptr: usize, store_dev: u64, flag: u64, pf_flag: u64) -> Result<DmaTier> {
        let post = Pinned::new(POST_WORDS * 8)?;
        unsafe { std::ptr::write_bytes(post.ptr, 0, post.len) };
        let pf_post = Pinned::new(POST_WORDS * 8)?;
        unsafe { std::ptr::write_bytes(pf_post.ptr, 0, pf_post.len) };
        let pf_on = crate::model::pf_budget() > 0;
        let cfg = DmaCfg { ctx, post_ptr: post.ptr as usize, flag, pf_post_ptr: pf_post.ptr as usize, pf_flag, pf_on, store_ptr, store_dev, blob };
        Ok(DmaTier { post, flag, pf_post, pf_flag, cfg, stop: Arc::new(AtomicBool::new(false)), worker: None })
    }
    pub fn spawn(&mut self) -> Result<()> {
        let st = self.stop.clone();
        let cfg = self.cfg.clone();
        let (tx, rx) = std::sync::mpsc::channel::<Result<()>>();
        self.worker = Some(std::thread::Builder::new().name("hy4-dma".into()).spawn(move || {
            let mut d = match DmaIssuer::new(cfg) {
                Ok(d) => {
                    let _ = tx.send(Ok(()));
                    d
                }
                Err(e) => {
                    let _ = tx.send(Err(e));
                    return;
                }
            };
            while !st.load(Ordering::Relaxed) {
                if !d.poll() {
                    bespoke_cpu::idle_wait();
                }
            }
        })?);
        rx.recv()??;
        Ok(())
    }
}

impl Drop for DmaTier {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
    }
}
