//! Staging of missed experts by DMA (WORKPLAN Phase V.2, Strata's copy-engine path; see
//! docs/research/2026-11-10-strata-decode.md). The verify MoE posts each layer's staged experts into a mapped ring
//! (`dma_post_rows`); this thread spins on the ring, issues one host-to-device copy per expert from the pinned expert
//! store into its staging slot on its own stream, then writes the post's number into `landed` (device memory) behind
//! them; `dma_wait` holds the staged experts' GEMVs until `landed` reaches the post. No SM time is spent copying, and the
//! copies start as soon as the layer's plan exists.

use anyhow::{ensure, Result};
use cudarc::driver::sys;
use cudarc::driver::{CudaContext, CudaSlice, CudaStream, DevicePtr};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// Must match DMA_RING / DMA_MAX / DMA_REC in flashnext.cu.
const RING: usize = 128;
const MAX: usize = 64;
const REC: usize = 2 + 2 * MAX;

pub(crate) struct DmaPump {
    /// Mapped ring (device address for the post kernel).
    pub(crate) ring_dev: u64,
    /// Post counter and the current post's number (device scalars read / written by the kernels).
    pub(crate) ctr: CudaSlice<u32>,
    pub(crate) cur: CudaSlice<u32>,
    /// Written by this thread's DMA stream after a post's copies.
    pub(crate) landed: CudaSlice<u32>,
    ring: *mut u32,
    vals: *mut u32,
    /// Pinned mirror of the engine's staging-slot addresses (stage_tab): slots move (cache borrowing, elastic pool), so
    /// the pump copies to addrs[slot] when set, else stage_dev + slot * slot_bytes.
    addrs: *mut u64,
    stop: Arc<AtomicBool>,
    worker: Option<std::thread::JoinHandle<()>>,
    /// Posts and experts copied (statistics).
    pub(crate) stats: Arc<(std::sync::atomic::AtomicU64, std::sync::atomic::AtomicU64)>,
}

struct SendPtr(*mut u32, *mut u32, *const u8, *mut u64);
const MAX_SLOTS: usize = 4096;
unsafe impl Send for SendPtr {}

impl DmaPump {
    /// `ranges[l][e]` = (byte offset in the pinned store `store_host`, length); `stage_dev` + slot * `slot_bytes` are the
    /// staging slots.
    pub(crate) fn new(ctx: &Arc<CudaContext>, s: &Arc<CudaStream>, store_host: *const u8, ranges: Vec<Vec<(usize, usize)>>,
                      n_exp: usize, stage_dev: u64, slot_bytes: usize) -> Result<DmaPump> {
        let words = 1 + RING * REC;
        let mut p: *mut std::ffi::c_void = std::ptr::null_mut();
        let r = unsafe { sys::cuMemHostAlloc(&mut p, words * 4, sys::CU_MEMHOSTALLOC_DEVICEMAP | sys::CU_MEMHOSTALLOC_PORTABLE) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "dma ring alloc: {r:?}");
        unsafe { std::ptr::write_bytes(p as *mut u8, 0, words * 4) };
        let mut d: sys::CUdeviceptr = 0;
        let r = unsafe { sys::cuMemHostGetDevicePointer_v2(&mut d, p, 0) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "dma ring device pointer: {r:?}");
        // Pinned source of the landed values (one per ring slot: an in-flight 4-byte copy keeps reading its own word).
        let mut v: *mut std::ffi::c_void = std::ptr::null_mut();
        let r = unsafe { sys::cuMemHostAlloc(&mut v, RING * 4, 0) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "dma vals alloc: {r:?}");
        let mut ap: *mut std::ffi::c_void = std::ptr::null_mut();
        let r = unsafe { sys::cuMemHostAlloc(&mut ap, MAX_SLOTS * 8, 0) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "dma addrs alloc: {r:?}");
        unsafe { std::ptr::write_bytes(ap as *mut u8, 0, MAX_SLOTS * 8) };
        let ctr = s.alloc_zeros::<u32>(1)?;
        let cur = s.alloc_zeros::<u32>(1)?;
        let landed = s.alloc_zeros::<u32>(1)?;
        let landed_dev = landed.device_ptr(s).0;
        s.synchronize()?;
        let stop = Arc::new(AtomicBool::new(false));
        let stats = Arc::new((std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)));
        let worker = {
            let (stop, stats, ctx) = (stop.clone(), stats.clone(), ctx.clone());
            let ptrs = SendPtr(p as *mut u32, v as *mut u32, store_host, ap as *mut u64);
            std::thread::Builder::new().name("dma-pump".into()).spawn(move || {
                let ptrs = ptrs;
                let (ring, vals, store, addrs) = (ptrs.0, ptrs.1, ptrs.2, ptrs.3);
                if let Some(&c) = bespoke_cpu::cpu_list_env("BESPOKE_DMA_CPU").first() {
                    bespoke_cpu::pin_current_thread(c);
                }
                if ctx.bind_to_thread().is_err() {
                    eprintln!("[dma] cannot bind the CUDA context; staging by DMA is off");
                    return;
                }
                let Ok(stream) = ctx.new_stream() else {
                    eprintln!("[dma] cannot create the DMA stream");
                    return;
                };
                let cs = stream.cu_stream();
                // BESPOKE_DMA_STATS=1: per post, host issue time and (via events, sampled) DMA time / bytes.
                let dstats = std::env::var("BESPOKE_DMA_STATS").is_ok();
                let mk = || {
                    let mut e: sys::CUevent = std::ptr::null_mut();
                    unsafe { sys::cuEventCreate(&mut e, 0) };
                    e
                };
                let (ev0, ev1) = if dstats { (mk(), mk()) } else { (std::ptr::null_mut(), std::ptr::null_mut()) };
                let mut pending: Option<usize> = None; // bytes of the sampled post in flight
                let (mut n_posts, mut issue_s, mut dma_ms, mut dma_bytes, mut dma_n) = (0u64, 0f64, 0f64, 0usize, 0u64);
                let head = unsafe { &*(ring as *const std::sync::atomic::AtomicU32) };
                let mut last = 0u32;
                // In-run A/B with copy-engine staging in some arms only (BESPOKE_STAGE_DMA_AB=1, feature `dma`): park while
                // the current arm does not use it (checked every 200 us; the arm switches before a window's draft phase),
                // so the other arms run without a spinning thread (calibration plan §2.6).
                let ab_only = std::env::var("BESPOKE_STAGE_DMA_AB").as_deref() == Ok("1");
                while !stop.load(Ordering::Relaxed) {
                    let k = head.load(Ordering::Acquire);
                    if k == last {
                        if ab_only && !bespoke_cpu::ab_feature("dma") {
                            std::thread::sleep(std::time::Duration::from_micros(200));
                        } else {
                            std::hint::spin_loop();
                        }
                        continue;
                    }
                    let mut kk = last;
                    while kk != k {
                        kk = kk.wrapping_add(1);
                        let rec = unsafe { ring.add(1 + (kk as usize % RING) * REC) };
                        let (l, n) = unsafe { (std::ptr::read_volatile(rec) as usize, std::ptr::read_volatile(rec.add(1)) as usize) };
                        let ti = std::time::Instant::now();
                        let sample = dstats && pending.is_none();
                        if sample {
                            unsafe { sys::cuEventRecord(ev0, cs) };
                        }
                        let mut bytes = 0usize;
                        for j in 0..n.min(MAX) {
                            let (key, slot) = unsafe { (std::ptr::read_volatile(rec.add(2 + 2 * j)) as usize,
                                                        std::ptr::read_volatile(rec.add(3 + 2 * j)) as usize) };
                            let (off, len) = ranges[l][key - l * n_exp];
                            bytes += len;
                            let mapped = if slot < MAX_SLOTS { unsafe { std::ptr::read_volatile(addrs.add(slot)) } } else { 0 };
                            let dst = if mapped != 0 { mapped } else { stage_dev + (slot * slot_bytes) as u64 };
                            unsafe { sys::cuMemcpyHtoDAsync_v2(dst, store.add(off) as *const _, len, cs) };
                        }
                        let vp = unsafe { vals.add(kk as usize % RING) };
                        unsafe { std::ptr::write_volatile(vp, kk) };
                        unsafe { sys::cuMemcpyHtoDAsync_v2(landed_dev, vp as *const _, 4, cs) };
                        if dstats {
                            if sample {
                                unsafe { sys::cuEventRecord(ev1, cs) };
                                pending = Some(bytes);
                            }
                            n_posts += 1;
                            issue_s += ti.elapsed().as_secs_f64();
                        }
                        stats.0.fetch_add(1, Ordering::Relaxed);
                        stats.1.fetch_add(n as u64, Ordering::Relaxed);
                    }
                    last = k;
                    if let Some(b) = pending {
                        if unsafe { sys::cuEventQuery(ev1) } == sys::CUresult::CUDA_SUCCESS {
                            let mut ms = 0f32;
                            unsafe { sys::cuEventElapsedTime_v2(&mut ms, ev0, ev1) };
                            dma_ms += ms as f64;
                            dma_bytes += b;
                            dma_n += 1;
                            pending = None;
                            if dma_n % 2048 == 0 {
                                eprintln!("[dma] {n_posts} posts: host issue {:.1} µs/post; sampled {dma_n}: DMA {:.1} µs/post, {:.2} MB/post, {:.1} GB/s",
                                          issue_s * 1e6 / n_posts as f64, dma_ms * 1e3 / dma_n as f64, dma_bytes as f64 / 1e6 / dma_n as f64,
                                          dma_bytes as f64 / (dma_ms * 1e-3) / 1e9);
                            }
                        }
                    }
                }
                let _ = stream.synchronize();
            })?
        };
        eprintln!("[dma] staging by DMA on (host thread + copy engine)");
        Ok(DmaPump { ring_dev: d, ctr, cur, landed, ring: p as *mut u32, vals: v as *mut u32, addrs: ap as *mut u64, stop,
                     worker: Some(worker), stats })
    }

    /// The engine's staging-slot addresses (call after every stage_tab update; no post is in flight then).
    pub(crate) fn set_addrs(&self, a: &[u64]) {
        for (i, &v) in a.iter().take(MAX_SLOTS).enumerate() {
            unsafe { std::ptr::write_volatile(self.addrs.add(i), v) };
        }
        std::sync::atomic::fence(Ordering::SeqCst);
    }
}

impl Drop for DmaPump {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
        let _ = (self.ring, self.vals);
    }
}
