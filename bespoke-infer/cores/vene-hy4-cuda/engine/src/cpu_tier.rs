//! The CPU expert tier (bespoke-infer/cores/vene-hy4-cuda/plans/hy4-core.md P3.3, Strata's `--pcie-frac` design): misses the GPU's plan hands to the
//! CPU are computed from the pinned host store by `bespoke_cpu::gguf` (AVX2 / VNNI int8 dots, the SwiGLU clamp set
//! once), on a dedicated host thread that polls the post buffer (mapped host memory the GPU writes) and answers in the
//! result buffer the GPU's `hy_cpu_wait` polls. Post (u32 words): [0] sequence (window · 64 + layer), [1] jobs,
//! [2] rows, jobs at 16 + 20 j: expert, picks, then (pick q = row · 16 + rank, weight bits) × picks; latent rows f32 at
//! word 4096. Result: y f32 [rows][n_lat] at word 0, the answered sequence at word 65536.

use crate::dev::Pinned;
use anyhow::Result;
use bespoke_cpu::gguf::{forward, GgExp, Job};
use bespoke_cpu::SpinPool;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

#[derive(Clone, Copy)]
pub struct LayerMeta {
    pub base: usize,
    pub blob: usize,
    pub ty_gu: u32,
    pub ty_dn: u32,
    pub gu_rb: usize,
    pub dn_rb: usize,
    pub gate_bytes: usize,
}

pub struct CpuTier {
    pub post: Pinned,
    pub res: Pinned,
    stop: Arc<AtomicBool>,
    worker: Option<std::thread::JoinHandle<()>>,
}

pub const DONE_WORD: usize = 65536;

impl CpuTier {
    /// `dma`: the DMA fetch tier's issuer config — polled on this thread (H-023), its copies issued before a layer's
    /// CPU experts start.
    pub fn start(layers: Vec<Option<LayerMeta>>, n_lat: usize, n_used: usize, threads: usize, dma: Option<crate::dma::DmaCfg>) -> Result<CpuTier> {
        let post = Pinned::new((4096 + 8 * 2048) * 4)?;
        let res = Pinned::new((DONE_WORD + 16) * 4)?;
        unsafe {
            std::ptr::write_bytes(post.ptr, 0, post.len);
            std::ptr::write_bytes(res.ptr, 0, res.len);
        }
        let stop = Arc::new(AtomicBool::new(false));
        let (pp, rp) = (post.ptr as usize, res.ptr as usize);
        let st = stop.clone();
        let (tx, rx) = std::sync::mpsc::channel::<Result<()>>();
        let worker = std::thread::Builder::new()
            .name("hy4-cpu".into())
            .spawn(move || {
                let mut dma = match dma.map(crate::dma::DmaIssuer::new).transpose() {
                    Ok(d) => {
                        let _ = tx.send(Ok(()));
                        d
                    }
                    Err(e) => {
                        let _ = tx.send(Err(e));
                        return;
                    }
                };
                // one participant per physical core, off CPU 0's core (BESPOKE_CPU_PIN overrides): two spinning
                // participants on SMT siblings made the tier 30 % slower in about half the runs (H-013)
                let pins = match bespoke_cpu::cpu_list_env("BESPOKE_CPU_PIN") {
                    p if !p.is_empty() => p,
                    _ => bespoke_cpu::distinct_core_cpus(threads),
                };
                let pool = SpinPool::with_pins(threads, pins);
                let pw = pp as *const u32;
                let rw = rp as *mut u32;
                let mut last = 0u32;
                let (mut posts, mut experts, mut ns) = (0u64, 0u64, 0u128);
                while !st.load(Ordering::Relaxed) {
                    let issued = dma.as_mut().is_some_and(|d| d.poll());
                    let seq = unsafe { std::ptr::read_volatile(pw) };
                    if seq == last {
                        if !issued {
                            bespoke_cpu::idle_wait();
                        }
                        continue;
                    }
                    std::sync::atomic::fence(Ordering::Acquire);
                    last = seq;
                    // the same layer's DMA post comes a few µs after this one (hy_dma_post follows the plan): issue its
                    // copies before the experts take the cores
                    if let Some(d) = dma.as_mut() {
                        let t = std::time::Instant::now();
                        while d.last as u32 != seq && t.elapsed() < std::time::Duration::from_micros(300) {
                            if !d.poll() {
                                std::hint::spin_loop();
                            }
                        }
                        // and the next layer's prefetch post (H-025), right behind: its copies queue before the experts run
                        let rows = unsafe { std::ptr::read_volatile(pw.add(2)) };
                        let nl = (seq % 64) as usize + 1;
                        if d.pf_on() && rows == 1 && layers.get(nl).is_some_and(|m: &Option<LayerMeta>| m.is_some()) {
                            while d.pf_last as u32 != seq + 1 && t.elapsed() < std::time::Duration::from_micros(330) {
                                if !d.poll() {
                                    std::hint::spin_loop();
                                }
                            }
                        }
                    }
                    let il = (seq % 64) as usize;
                    let Some(lm) = layers.get(il).copied().flatten() else { continue };
                    let nj = unsafe { std::ptr::read_volatile(pw.add(1)) } as usize;
                    let nr = unsafe { std::ptr::read_volatile(pw.add(2)) } as usize;
                    let x = unsafe { std::slice::from_raw_parts((pp + 4096 * 4) as *const f32, nr * n_lat) }.to_vec();
                    let mut jobs = Vec::with_capacity(nj);
                    let mut picks: Vec<(usize, f32)> = vec![];
                    for j in 0..nj {
                        let w = unsafe { pw.add(16 + 20 * j) };
                        let e = unsafe { std::ptr::read_volatile(w) } as usize;
                        let np = unsafe { std::ptr::read_volatile(w.add(1)) } as usize;
                        let mut rows = vec![];
                        let mut qs = vec![];
                        for k in 0..np {
                            let q = unsafe { std::ptr::read_volatile(w.add(2 + 2 * k)) } as usize;
                            let wt = f32::from_bits(unsafe { std::ptr::read_volatile(w.add(3 + 2 * k)) });
                            rows.push(q / n_used);
                            qs.push(picks.len());
                            picks.push((q / n_used, wt));
                        }
                        let ge = GgExp { base: (lm.base + e * lm.blob) as *const u8, ty_gu: lm.ty_gu, ty_dn: lm.ty_dn, gu_rb: lm.gu_rb, dn_rb: lm.dn_rb, gate_bytes: lm.gate_bytes };
                        jobs.push(Job { e: ge, rows, qs });
                    }
                    let mut out = vec![0f32; picks.len() * n_lat];
                    let t0 = std::time::Instant::now();
                    forward(&pool, &jobs, &x, n_lat, n_lat, out.as_mut_ptr());
                    ns += t0.elapsed().as_nanos();
                    posts += 1;
                    experts += nj as u64;
                    let y = unsafe { std::slice::from_raw_parts_mut(rw as *mut f32, nr * n_lat) };
                    y.iter_mut().for_each(|v| *v = 0.0);
                    for (i, &(r, wt)) in picks.iter().enumerate() {
                        for (a, b) in y[r * n_lat..(r + 1) * n_lat].iter_mut().zip(&out[i * n_lat..(i + 1) * n_lat]) {
                            *a += wt * b;
                        }
                    }
                    std::sync::atomic::fence(Ordering::Release);
                    unsafe { std::ptr::write_volatile(rw.add(DONE_WORD), seq) };
                }
                if posts > 0 {
                    eprintln!(
                        "hy4 cpu tier: {posts} posts, {experts} experts, {:.1} us per post, {:.1} us per expert",
                        ns as f64 / 1e3 / posts as f64,
                        ns as f64 / 1e3 / experts as f64
                    );
                }
            })?;
        rx.recv()??;
        Ok(CpuTier { post, res, stop, worker: Some(worker) })
    }
}

impl Drop for CpuTier {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
    }
}
