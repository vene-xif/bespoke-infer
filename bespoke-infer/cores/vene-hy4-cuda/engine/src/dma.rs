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

/// H-026: prefetch copies go out in chunks on their own stream, one at a time and only while the fetch stream is idle,
/// so a layer's own fetches never queue behind whole speculative experts
const PF_CHUNK: usize = 512 << 10;

struct PfJob {
    dst: u64,
    host: u64,
    left: usize,
}

pub struct DmaIssuer {
    cfg: DmaCfg,
    s: sys::CUstream,
    /// the prefetch stream, its queue (jobs of the posts in order, then the flag for each post) and in-flight event
    s2: sys::CUstream,
    q: std::collections::VecDeque<(Vec<PfJob>, u64)>,
    ev: sys::CUevent,
    ev_live: bool,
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
        let mut s2: sys::CUstream = std::ptr::null_mut();
        let r = unsafe { sys::cuStreamCreate(&mut s2, sys::CUstream_flags::CU_STREAM_NON_BLOCKING as u32) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuStreamCreate: {r:?}");
        let mut ev: sys::CUevent = std::ptr::null_mut();
        let r = unsafe { sys::cuEventCreate(&mut ev, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuEventCreate: {r:?}");
        Ok(DmaIssuer { cfg, s, s2, q: Default::default(), ev, ev_live: false, seqs: Pinned::new(128 * 4)?, last: 0, pf_last: 0, posts: 0, copies: 0 })
    }
    /// Issue a new post's copies (the fetch channel, then the prefetch channel), if there is one; true when it did.
    pub fn pf_on(&self) -> bool {
        self.cfg.pf_on
    }
    pub fn poll(&mut self) -> bool {
        let a = self.poll_ch(false);
        let b = self.cfg.pf_post_ptr != 0 && self.poll_ch(true);
        let c = self.pump();
        a || b || c
    }
    /// One prefetch chunk when the fetch stream is idle and the previous chunk landed; a post's flag after its last.
    fn pump(&mut self) -> bool {
        if self.q.is_empty() {
            return false;
        }
        if self.ev_live {
            if unsafe { sys::cuEventQuery(self.ev) } != sys::CUresult::CUDA_SUCCESS {
                return false;
            }
            self.ev_live = false;
        }
        if unsafe { sys::cuStreamQuery(self.s) } != sys::CUresult::CUDA_SUCCESS {
            return false;
        }
        let (jobs, seq) = self.q.front_mut().unwrap();
        while jobs.first().is_some_and(|j| j.left == 0) {
            jobs.remove(0);
        }
        if let Some(j) = jobs.first_mut() {
            let n = j.left.min(PF_CHUNK);
            unsafe { sys::cuMemcpyHtoDAsync_v2(j.dst, j.host as *const std::ffi::c_void, n, self.s2) };
            j.dst += n as u64;
            j.host += n as u64;
            j.left -= n;
        } else {
            let k = (*seq % 64) as usize + 64;
            let sw = self.seqs.ptr as *mut u32;
            unsafe {
                std::ptr::write_volatile(sw.add(k), *seq as u32);
                sys::cuMemcpyHtoDAsync_v2(self.cfg.pf_flag + (*seq % 64) * 4, sw.add(k) as *const std::ffi::c_void, 4, self.s2);
            }
            self.q.pop_front();
        }
        unsafe { sys::cuEventRecord(self.ev, self.s2) };
        self.ev_live = true;
        true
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
            // (prefetch posts with no jobs: hy_pf_wait does not wait for them)
            return true;
        }
        let b = self.cfg.blob.get(il).copied().unwrap_or(0);
        if pf {
            let jobs: Vec<PfJob> = (0..nj.min((POST_WORDS - 2) / 2))
                .map(|j| {
                    let src = unsafe { std::ptr::read_volatile(pw.add(2 + 2 * j)) };
                    let dst = unsafe { std::ptr::read_volatile(pw.add(3 + 2 * j)) };
                    PfJob { dst, host: self.cfg.store_ptr as u64 + (src - self.cfg.store_dev), left: b }
                })
                .collect();
            self.q.push_back((jobs, seq));
            self.posts += 1;
            self.copies += nj as u64;
            return true;
        }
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
            sys::cuStreamSynchronize(self.s2);
            sys::cuStreamDestroy_v2(self.s);
            sys::cuStreamDestroy_v2(self.s2);
            sys::cuEventDestroy_v2(self.ev);
        }
        if self.posts > 0 {
            eprintln!("hy4 dma: {} posts with copies, {} copies", self.posts, self.copies);
        }
    }
}

/// H-026: the DMA thread's own CPU (HY4_DMA_CPU, default 1: core 0's second thread; the main thread stays off it).
/// HY4_DMA_THREAD=0: the CPU tier's thread polls the DMA posts instead (H-023).
pub fn dma_cpu() -> Option<usize> {
    std::env::var("HY4_DMA_CPU").ok().and_then(|v| v.parse().ok()).or(Some(1))
}
pub fn dma_own_thread() -> bool {
    std::env::var("HY4_DMA_THREAD").as_deref() != Ok("0")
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
        let cpu = dma_cpu();
        self.worker = Some(std::thread::Builder::new().name("hy4-dma".into()).spawn(move || {
            if let Some(c) = cpu {
                bespoke_cpu::pin_current_thread(c);
            }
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
