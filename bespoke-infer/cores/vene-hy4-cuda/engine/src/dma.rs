//! The DMA fetch tier (H-020, HY4_DMA=1): the adaptive cache's PCIe fetches as copy-engine transfers instead of the
//! zero-copy `hy_fetch` kernel (~17 GB/s at decode's few-MB-per-layer sizes; the copy engines reach ~24 GB/s). After a
//! layer's plan, `hy_dma_post` writes its jobs (source in the pinned store, destination slot) to mapped host memory; this
//! thread issues them on its own stream, then a 4-byte copy of the post's sequence into a device flag (same stream:
//! after the data); `hy_dma_wait` (where `hy_fetch` ran) spins on the flag. Post (u64 words): [0] sequence (window · 64
//! + layer), [1] jobs, then (source, destination) per job.

use crate::dev::Pinned;
use anyhow::{ensure, Result};
use cudarc::driver::{sys, CudaContext};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

pub struct DmaTier {
    pub post: Pinned,
    /// device u32: the last sequence whose copies landed
    pub flag: u64,
    stop: Arc<AtomicBool>,
    worker: Option<std::thread::JoinHandle<()>>,
}

pub const POST_WORDS: usize = 2 + 2 * 256;

impl DmaTier {
    /// `blob[il]`: bytes per job of layer il; `store` the pinned store (its host and device addresses)
    pub fn start(ctx: Arc<CudaContext>, blob: Vec<usize>, store_ptr: usize, store_dev: u64, flag: u64) -> Result<DmaTier> {
        let post = Pinned::new(POST_WORDS * 8)?;
        unsafe { std::ptr::write_bytes(post.ptr, 0, post.len) };
        let stop = Arc::new(AtomicBool::new(false));
        let st = stop.clone();
        let pp = post.ptr as usize;
        let (tx, rx) = std::sync::mpsc::channel::<Result<()>>();
        let worker = std::thread::Builder::new().name("hy4-dma".into()).spawn(move || {
            let init = (|| -> Result<(sys::CUstream, Pinned)> {
                ctx.bind_to_thread()?;
                let mut s: sys::CUstream = std::ptr::null_mut();
                let r = unsafe { sys::cuStreamCreate(&mut s, sys::CUstream_flags::CU_STREAM_NON_BLOCKING as u32) };
                ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuStreamCreate: {r:?}");
                Ok((s, Pinned::new(64 * 4)?))
            })();
            let (s, seqs) = match init {
                Ok(v) => {
                    let _ = tx.send(Ok(()));
                    v
                }
                Err(e) => {
                    let _ = tx.send(Err(e));
                    return;
                }
            };
            let pw = pp as *const u64;
            let sw = seqs.ptr as *mut u32;
            let mut last = 0u64;
            let (mut posts, mut jobs) = (0u64, 0u64);
            while !st.load(Ordering::Relaxed) {
                let seq = unsafe { std::ptr::read_volatile(pw) };
                if seq == last {
                    std::hint::spin_loop();
                    continue;
                }
                std::sync::atomic::fence(Ordering::Acquire);
                last = seq;
                let il = (seq % 64) as usize;
                let nj = unsafe { std::ptr::read_volatile(pw.add(1)) } as usize;
                let b = blob.get(il).copied().unwrap_or(0);
                for j in 0..nj.min((POST_WORDS - 2) / 2) {
                    let src = unsafe { std::ptr::read_volatile(pw.add(2 + 2 * j)) };
                    let dst = unsafe { std::ptr::read_volatile(pw.add(3 + 2 * j)) };
                    let host = (store_ptr as u64 + (src - store_dev)) as *const std::ffi::c_void;
                    unsafe { sys::cuMemcpyHtoDAsync_v2(dst, host, b, s) };
                }
                let k = (seq % 64) as usize;
                unsafe {
                    std::ptr::write_volatile(sw.add(k), seq as u32);
                    sys::cuMemcpyHtoDAsync_v2(flag, sw.add(k) as *const std::ffi::c_void, 4, s);
                }
                posts += 1;
                jobs += nj as u64;
            }
            unsafe { sys::cuStreamSynchronize(s) };
            unsafe { sys::cuStreamDestroy_v2(s) };
            if posts > 0 {
                eprintln!("hy4 dma tier: {posts} posts, {jobs} copies");
            }
            drop(seqs);
        })?;
        rx.recv()??;
        Ok(DmaTier { post, flag, stop, worker: Some(worker) })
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
