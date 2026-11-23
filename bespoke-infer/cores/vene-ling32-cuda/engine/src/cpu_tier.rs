//! The CPU expert tier (plan P3.1; Hy4's tier and Strata's `--pcie-frac` design): misses the GPU's plan (`hy_plan2`)
//! hands to the CPU are computed from the pinned host store by `bespoke_cpu::gguf` (AVX2 / VNNI int8 dots for Q4_K /
//! Q6_K, Ling's post-SiLU clamp set per layer) on a host thread that polls the post buffer (mapped host memory the GPU
//! writes) and answers in the result buffer `hy_cpu_wait` polls. Post (u32 words): [0] sequence (window · 64 + layer),
//! [1] jobs, [2] rows, jobs at 16 + 20 j: expert, picks, then (pick q = row · n_used + rank, weight bits) × picks; input
//! rows f32 [rows][hidden] at word 4096. Result: y f32 [rows][hidden] at word 0, the answered sequence at DONE_WORD.

use crate::dev::Pinned;
use anyhow::Result;
use bespoke_cpu::gguf::{forward, set_swiglu_limit, set_swiglu_post, GgExp, Job};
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
    /// the layer's routed-expert SwiGLU clamp (0: none)
    pub lim: f32,
}

pub struct CpuTier {
    pub post: Pinned,
    pub res: Pinned,
    stop: Arc<AtomicBool>,
    worker: Option<std::thread::JoinHandle<()>>,
}

pub const DONE_WORD: usize = 65536;

impl CpuTier {
    /// `rows_max` input rows of `hidden` values per post; experts `hidden` → `inter` → `hidden`.
    pub fn start(layers: Vec<Option<LayerMeta>>, hidden: usize, inter: usize, n_used: usize, rows_max: usize, threads: usize) -> Result<CpuTier> {
        anyhow::ensure!(rows_max * hidden <= DONE_WORD, "CPU tier result buffer: {rows_max} x {hidden}");
        let post = Pinned::new((4096 + rows_max * hidden) * 4)?;
        let res = Pinned::new((DONE_WORD + 16) * 4)?;
        unsafe {
            std::ptr::write_bytes(post.ptr, 0, post.len);
            std::ptr::write_bytes(res.ptr, 0, res.len);
        }
        let stop = Arc::new(AtomicBool::new(false));
        let (pp, rp) = (post.ptr as usize, res.ptr as usize);
        let st = stop.clone();
        let worker = std::thread::Builder::new()
            .name("ling-cpu".into())
            .spawn(move || {
                set_swiglu_post(true);
                // one participant per physical core (Hy4 H-013: SMT siblings spinning together cost 30 %)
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
                    let seq = unsafe { std::ptr::read_volatile(pw) };
                    if seq == last {
                        std::hint::spin_loop();
                        continue;
                    }
                    std::sync::atomic::fence(Ordering::Acquire);
                    last = seq;
                    let il = (seq % 64) as usize;
                    let Some(lm) = layers.get(il).copied().flatten() else { continue };
                    let nj = unsafe { std::ptr::read_volatile(pw.add(1)) } as usize;
                    let nr = unsafe { std::ptr::read_volatile(pw.add(2)) } as usize;
                    let x = unsafe { std::slice::from_raw_parts((pp + 4096 * 4) as *const f32, nr * hidden) }.to_vec();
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
                    let mut out = vec![0f32; picks.len() * hidden];
                    let t0 = std::time::Instant::now();
                    set_swiglu_limit(lm.lim);
                    forward(&pool, &jobs, &x, hidden, inter, out.as_mut_ptr());
                    ns += t0.elapsed().as_nanos();
                    posts += 1;
                    experts += nj as u64;
                    let y = unsafe { std::slice::from_raw_parts_mut(rw as *mut f32, nr * hidden) };
                    y.iter_mut().for_each(|v| *v = 0.0);
                    for (i, &(r, wt)) in picks.iter().enumerate() {
                        for (a, b) in y[r * hidden..(r + 1) * hidden].iter_mut().zip(&out[i * hidden..(i + 1) * hidden]) {
                            *a += wt * b;
                        }
                    }
                    std::sync::atomic::fence(Ordering::Release);
                    unsafe { std::ptr::write_volatile(rw.add(DONE_WORD), seq) };
                }
                if posts > 0 {
                    eprintln!("ling cpu tier: {posts} posts, {experts} experts, {:.1} us per post, {:.1} us per expert",
                              ns as f64 / 1e3 / posts as f64, ns as f64 / 1e3 / experts as f64);
                }
            })?;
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
