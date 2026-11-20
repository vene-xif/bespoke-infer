//! GGUF CPU tier (WORKPLAN G.S; Strata's `--pcie-frac` design): up to BESPOKE_GQ_CPU missed experts per layer are
//! computed on the CPU (bespoke_cpu::gguf, weights read in place from the pinned store) while the GPU runs its own
//! experts, instead of being copied over PCIe. Handoff as the EXL3 CPU tier (cpu_tier.rs): `gq_cpu_post` publishes the
//! layer's rows and jobs into mapped host memory and bumps a device sequence; a spinning worker answers; `gq_cpu_gather`
//! waits for the answer and copies the outputs into place.
//! Block (i32 / f32 words): [0] post, [16] done, [31] rows t, [32] jobs n, [64 + 10 j] job j = [key, count, q0 .. q7];
//! x at float 1024 (t × h), outputs at 1024 + 8 h (row q at q · h).

use crate::flashnext::ExpertStore;
use crate::gguf::GgExpertLayer;
use anyhow::{ensure, Result};
use bespoke_cpu::gguf::{GgExp, Job};
use bespoke_model::flashnext::Config;
use cudarc::driver::sys;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::Arc;

/// G.S3 P1 (Strata's prompt CPU share): a prefill task for the worker — jobs over host rows `x` (t × h), outputs into
/// `out` (row q at q · h). flag: 0 idle, 1 posted, 2 done.
pub(crate) struct PfTask {
    pub(crate) jobs: Vec<Job>,
    pub(crate) x: Vec<f32>,
    pub(crate) out: Vec<f32>,
}
pub(crate) struct PfSlot {
    flag: AtomicI32,
    task: std::sync::Mutex<Option<PfTask>>,
}

// the raw pointers are to pinned host memory shared with the worker thread and the GPU
unsafe impl Send for GgCpu {}

pub(crate) struct GgCpu {
    pub(crate) pf: Arc<PfSlot>,
    layers: Vec<Option<GgExpertLayer>>,
    ranges: Vec<Vec<(usize, usize)>>,
    base: usize,
    pub(crate) host_dev: u64,
    pub(crate) seq: cudarc::driver::CudaSlice<u32>,
    /// gq_cpu_wait's copy of the answer's job table (BESPOKE_CPU_WAIT1): [n, 10 n entries]
    pub(crate) dm: cudarc::driver::CudaSlice<i32>,
    /// The in-run A/B arm (bespoke_cpu::ab_arm) in mapped host memory, read by kernels at run time (a captured graph
    /// cannot switch kernels per window): host pointer and device address.
    pub(crate) ab_host: *mut u32,
    pub(crate) ab_dev: u64,
    /// Per layer: may its misses go to the CPU (both expert types supported).
    pub(crate) layer_ok: Vec<bool>,
    stop: Arc<AtomicBool>,
    worker: Option<std::thread::JoinHandle<()>>,
}

struct Ptr(*mut i32);
unsafe impl Send for Ptr {}

fn ty_id(t: bespoke_sdk_weights::gguf::GgmlType) -> u32 {
    use bespoke_sdk_weights::gguf::GgmlType::*;
    match t {
        IQ2_S => 22,
        IQ3_XXS => 18,
        IQ4_NL => 20,
        IQ4_XS => 23,
        Q2_0 => 42,
        _ => 0,
    }
}

/// Doorbell posts (gq_cpu_doorbell right after routing; the worker plans its jobs; BESPOKE_CPU_EARLY=0: the plan-then-post
/// path). Served A/B ×3 2026-11-17 (cuda L-169): same-text seeds −0.13 ms per round (predicted −0.15), within noise;
/// BESPOKE_CPU_EARLY_CHECK=1 found 0 plan mismatches in 30,720 layer posts.
pub(crate) fn cpu_early() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("BESPOKE_CPU_EARLY").as_deref() != Ok("0"))
}

/// BESPOKE_CPU_WAIT1: Strata's one-thread wait for the CPU's answer (gq_cpu_wait) — 0 off, 1 on, 2 = the in-run A/B
/// arm decides (BESPOKE_CPU_WAIT1=ab).
pub(crate) fn cpu_wait1() -> u8 {
    static V: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("BESPOKE_CPU_WAIT1").as_deref() {
        Ok("1") => 1,
        Ok("ab") => 2,
        _ => 0,
    })
}

/// BESPOKE_MOE_PIPE=strata (WORKPLAN A-S): Strata's decode MoE pipeline — its split of a layer's misses (the last
/// (nmiss · pcie_num) >> 8 in routing order staged, every other one on the CPU, no cap; BESPOKE_PCIE_FRAC, default
/// Strata's served 0.35 → 90 / 256), the full-width fetch after the resident experts, the shared expert on its own
/// stream joined before the combine. None: our pipeline.
pub(crate) fn pcie_num() -> Option<i32> {
    static V: std::sync::OnceLock<Option<i32>> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        (std::env::var("BESPOKE_MOE_PIPE").as_deref() == Ok("strata")).then(|| {
            let f: f64 = std::env::var("BESPOKE_PCIE_FRAC").ok().and_then(|v| v.parse().ok()).unwrap_or(0.35);
            ((f * 256.0 + 0.5) as i32).clamp(0, 256)
        })
    })
}

/// The miss split both planners apply: Strata's pipeline's (pcie_num), or BESPOKE_PCIE_SPLIT=f alone — Strata's split
/// (the last (nmiss · f) of a layer's misses over PCIe, the rest on the CPU tier, no cap) on our own pipeline (cuda L-221).
pub(crate) fn split_num() -> Option<i32> {
    static V: std::sync::OnceLock<Option<i32>> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        pcie_num().or_else(|| {
            std::env::var("BESPOKE_PCIE_SPLIT").ok().and_then(|v| v.parse::<f64>().ok()).map(|f| ((f * 256.0 + 0.5) as i32).clamp(0, 256))
        })
    })
}

/// split_num as the current in-run A/B arm sees it: BESPOKE_PCIE_SPLIT through `ab_var` (per-arm overrides of
/// BESPOKE_AB_ARMS), cached per arm; the pipeline's own split (pcie_num) wins as in split_num. Arm 0 = split_num.
pub(crate) fn split_num_arm() -> Option<i32> {
    static V: [std::sync::OnceLock<Option<i32>>; 8] = [const { std::sync::OnceLock::new() }; 8];
    let a = (bespoke_cpu::ab_arm() as usize).min(7);
    if a == 0 || bespoke_cpu::ab_arms().is_none() {
        return split_num();
    }
    *V[a].get_or_init(|| {
        pcie_num().or_else(|| {
            bespoke_cpu::ab_var("BESPOKE_PCIE_SPLIT").and_then(|v| v.parse::<f64>().ok()).map(|f| ((f * 256.0 + 0.5) as i32).clamp(0, 256))
        })
    })
}

/// BESPOKE_PCIE_FRAC_B (measurement): the PCIe share of A/B arm 1 (BESPOKE_AB), in both planners; `ours` = our split
/// (the first BESPOKE_GQ_CPU misses to the CPU, the rest staged) in arm 1, -1 here (SD1: either planner in either arm).
pub(crate) fn pcie_num_b() -> Option<i32> {
    static V: std::sync::OnceLock<Option<i32>> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("BESPOKE_PCIE_FRAC_B").ok()?.as_str() {
        "ours" => Some(-1),
        v => v.parse::<f64>().ok().map(|f| ((f * 256.0 + 0.5) as i32).clamp(0, 256)),
    })
}

/// BESPOKE_GQ_CPU: misses per layer for the CPU tier (0 = off).
pub(crate) fn cpu_cap() -> i32 {
    static V: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("BESPOKE_GQ_CPU").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

impl GgCpu {
    pub(crate) fn start(s: &Arc<cudarc::driver::CudaStream>, store: &ExpertStore, cfg: &Config) -> Result<GgCpu> {
        ensure!(bespoke_cpu::has_avx2() && bespoke_cpu::has_vnni(), "GGUF CPU tier needs AVX2 + AVX-VNNI");
        // BESPOKE_HOST_CPUS=0,1 (Strata's host-core pinning): the engine's own threads (this one and those it starts
        // later) stay off the pool workers' cores, so no worker is preempted mid-barrier.
        if let Ok(v) = std::env::var("BESPOKE_HOST_CPUS") {
            let cpus: Vec<usize> = v.split(',').filter_map(|c| c.trim().parse().ok()).collect();
            if !cpus.is_empty() {
                bespoke_cpu::pin_current_thread_set(&cpus);
            }
        }
        let (h, inter, ne, nr) = (cfg.hidden_size, cfg.moe_intermediate_size, cfg.num_experts, cfg.num_experts_per_tok);
        let words = 1024 + 8 * h + 8 * nr * h + 1024;
        let mut p: *mut std::ffi::c_void = std::ptr::null_mut();
        let r = unsafe { sys::cuMemHostAlloc(&mut p, words * 4, sys::CU_MEMHOSTALLOC_DEVICEMAP | sys::CU_MEMHOSTALLOC_PORTABLE) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuMemHostAlloc: {r:?}");
        unsafe { std::ptr::write_bytes(p as *mut u8, 0, words * 4) };
        let mut d: sys::CUdeviceptr = 0;
        let r = unsafe { sys::cuMemHostGetDevicePointer_v2(&mut d, p, 0) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuMemHostGetDevicePointer: {r:?}");
        let layers: Vec<Option<GgExpertLayer>> = store.gg_layers.clone();
        let layer_ok: Vec<bool> = layers
            .iter()
            .map(|g| g.is_some_and(|g| bespoke_cpu::gguf::supported(ty_id(g.ty_gu)) && bespoke_cpu::gguf::supported(ty_id(g.ty_dn))))
            .collect();
        let ranges: Vec<Vec<(usize, usize)>> = store.ranges.clone();
        let base = store.host as usize;
        let threads: usize = std::env::var("BESPOKE_GQ_CPU_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(6);
        let stop = Arc::new(AtomicBool::new(false));
        let pf = Arc::new(PfSlot { flag: AtomicI32::new(0), task: std::sync::Mutex::new(None) });
        let (layers2, ranges2) = (layers.clone(), ranges.clone());
        let worker = {
            let stop = stop.clone();
            let pf = pf.clone();
            let hp = Ptr(p as *mut i32);
            std::thread::spawn(move || {
                let hp = hp;
                let host = hp.0;
                let pool = bespoke_cpu::SpinPool::new(threads.max(1));
                let post = unsafe { &*(host as *const AtomicI32) };
                let done = unsafe { &*(host.add(16) as *const AtomicI32) };
                let stats = std::env::var("BESPOKE_CPU_STATS").is_ok();
                let fake = std::env::var("BESPOKE_CPU_FAKE").as_deref() == Ok("1");
                let check = std::env::var("BESPOKE_CPU_CHECK").as_deref() == Ok("1");
                let fake_us: u64 = std::env::var("BESPOKE_CPU_FAKE_US").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
                let (mut posts, mut nexp, mut busy) = (0u64, 0u64, 0f64);
                // per window width: [posts, µs, experts, entries] (BESPOKE_CPU_STATS; Strata's [instr pool] lines)
                let mut by_t = [[0f64; 4]; 9];
                // per post µs: plan, job / activation setup, forward, after (BESPOKE_CPU_STATS)
                let mut seg = [0f64; 4];
                let mut last = 0i32;
                let mut jobs: Vec<Job> = Vec::with_capacity(8);
                while !stop.load(Ordering::Relaxed) {
                    let v = post.load(Ordering::Acquire);
                    if v == last {
                        if pf.flag.load(Ordering::Acquire) == 1 {
                            let mut g = pf.task.lock().unwrap();
                            if let Some(t) = g.as_mut() {
                                let outp = t.out.as_mut_ptr();
                                bespoke_cpu::gguf::forward(&pool, &t.jobs, &t.x, h, inter, outp);
                            }
                            drop(g);
                            pf.flag.store(2, Ordering::Release);
                        }
                        std::hint::spin_loop();
                        continue;
                    }
                    last = v;
                    let t0 = stats.then(std::time::Instant::now);
                    unsafe {
                        if std::ptr::read_volatile(host.add(33)) == 1 {
                            // Zero-alloc doorbell planner: skip VRAM hits immediately (eliminating ~85-90% of work and
                            // ~22 heap Vec allocs per post), dedup misses on stack arrays in routing order.
                            let l = std::ptr::read_volatile(host.add(34)) as usize;
                            let nq = (std::ptr::read_volatile(host.add(35)) as usize).min(80);
                            let cap = cpu_cap().max(0) as usize;
                            let mut miss_e = [0usize; 80];
                            let mut miss_qs = [[0i32; 8]; 80];
                            let mut miss_cnt = [0usize; 80];
                            let mut nmiss = 0usize;
                            for q in 0..nq {
                                let w = std::ptr::read_volatile(host.add(900 + q));
                                if ((w >> 16) & 1) == 0 {
                                    continue;
                                }
                                let e = (w & 0xffff) as usize;
                                let mut found = None;
                                for u in 0..nmiss {
                                    if miss_e[u] == e {
                                        found = Some(u);
                                        break;
                                    }
                                }
                                match found {
                                    Some(u) => {
                                        if miss_cnt[u] < 8 {
                                            miss_qs[u][miss_cnt[u]] = q as i32;
                                            miss_cnt[u] += 1;
                                        }
                                    }
                                    None => {
                                        miss_e[nmiss] = e;
                                        miss_qs[nmiss][0] = q as i32;
                                        miss_cnt[nmiss] = 1;
                                        nmiss += 1;
                                    }
                                }
                            }
                            // Strata's split (pcie_num): the first nmiss - ((nmiss · pcie_num) >> 8) misses, no cap
                            let pn_now = match pcie_num_b() {
                                Some(b) if bespoke_cpu::ab_arm() == 1 => (b >= 0).then_some(b),
                                _ => split_num_arm(),
                            };
                            let cap = match pn_now {
                                Some(pn) => nmiss - ((nmiss * pn as usize) >> 8),
                                None => cap,
                            };
                            let n = nmiss.min(cap);
                            for j in 0..n {
                                std::ptr::write_volatile(host.add(64 + 10 * j), (l * ne + miss_e[j]) as i32);
                                let cnt = miss_cnt[j];
                                std::ptr::write_volatile(host.add(65 + 10 * j), cnt as i32);
                                for c in 0..cnt {
                                    std::ptr::write_volatile(host.add(66 + 10 * j + c), miss_qs[j][c]);
                                }
                            }
                            std::ptr::write_volatile(host.add(32), n as i32);
                        }
                        let tp = stats.then(std::time::Instant::now);
                        let t = (std::ptr::read_volatile(host.add(31)) as usize).clamp(1, 8);
                        let n = std::ptr::read_volatile(host.add(32)) as usize;
                        if n == 0 {
                            done.store(v, Ordering::Release);
                            continue;
                        }
                        // Zero-copy read of `x` straight from WB-cached mapped host memory (immutable until `done = v`).
                        let x = std::slice::from_raw_parts(host.add(1024) as *const f32, t * h);
                        jobs.clear();
                        for j in 0..n {
                            let key = std::ptr::read_volatile(host.add(64 + 10 * j)) as usize;
                            let cnt = (std::ptr::read_volatile(host.add(65 + 10 * j)) as usize).min(8);
                            let mut qs = Vec::with_capacity(cnt);
                            let mut rows = Vec::with_capacity(cnt);
                            for c in 0..cnt {
                                let q = std::ptr::read_volatile(host.add(66 + 10 * j + c)) as usize;
                                qs.push(q);
                                rows.push(q / nr);
                            }
                            let (l, e) = (key / ne, key % ne);
                            let g = layers[l].unwrap();
                            let ex = GgExp {
                                base: (base + ranges[l][e].0) as *const u8,
                                ty_gu: ty_id(g.ty_gu),
                                ty_dn: ty_id(g.ty_dn),
                                gu_rb: g.gu_row_bytes,
                                dn_rb: g.dn_row_bytes,
                                gate_bytes: g.gate_bytes,
                            };
                            jobs.push(Job { e: ex, rows, qs });
                        }
                        // BESPOKE_CPU_FAKE=1: timing experiment only — answer without computing (outputs stale).
                        let tx = stats.then(std::time::Instant::now);
                        // BESPOKE_AB_FEATURE=cpufake: arm 1 answers instantly (the CPU tier's share of the round, in-run)
                        if !(fake || bespoke_cpu::ab_feature("cpufake")) {
                            bespoke_cpu::gguf::forward(&pool, &jobs, x, h, inter, (host.add(1024) as *mut f32).add(8 * h));
                        } else if fake_us > 0 {
                            // BESPOKE_CPU_FAKE_US: the fake answer arrives after this many µs per expert (break-even study)
                            let until = t0.unwrap_or_else(std::time::Instant::now) + std::time::Duration::from_micros(fake_us * jobs.len() as u64);
                            while std::time::Instant::now() < until {
                                std::hint::spin_loop();
                            }
                        }
                        // BESPOKE_CPU_CHECK=1 (debug): each job again on its own; report differences from the batched run.
                        if check && jobs.len() > 1 {
                            let outp = (host.add(1024) as *const f32).add(8 * h);
                            for (j, job) in jobs.iter().enumerate() {
                                let mut sc = vec![0f32; 64 * h];
                                let one = Job { e: job.e, rows: job.rows.clone(), qs: job.qs.clone() };
                                bespoke_cpu::gguf::forward(&pool, std::slice::from_ref(&one), x, h, inter, sc.as_mut_ptr());
                                for &q in &job.qs {
                                    let (mut d, mut m) = (0f32, 0f32);
                                    for i in 0..h {
                                        d = d.max((sc[q * h + i] - *outp.add(q * h + i)).abs());
                                        m = m.max(sc[q * h + i].abs());
                                    }
                                    if d > 1e-4 * m.max(1e-6) {
                                        eprintln!("[cpu check] post {posts}: job {j}/{} q {q} rows {:?}: max diff {d} (max {m})", jobs.len(), job.rows);
                                    }
                                }
                            }
                        }
                        done.store(v, Ordering::Release);
                        if let (Some(t0), Some(tp), Some(tx)) = (t0, tp, tx) {
                            posts += 1;
                            nexp += n as u64;
                            busy += t0.elapsed().as_secs_f64();
                            let te = std::time::Instant::now();
                            for (a, d) in seg.iter_mut().zip([tp - t0, tx - tp, te.saturating_duration_since(tx), te - t0]) {
                                *a += d.as_secs_f64() * 1e6;
                            }
                            if posts % 4800 == 0 {
                                let k = posts as f64;
                                eprintln!("[instr cpu] per post µs: plan {:.1}, setup {:.1}, forward + after {:.1}, total {:.1}", seg[0] / k, seg[1] / k, seg[2] / k, seg[3] / k);
                            }
                            let bt = &mut by_t[t.min(8)];
                            bt[0] += 1.0;
                            bt[1] += t0.elapsed().as_secs_f64() * 1e6;
                            bt[2] += n as f64;
                            bt[3] += jobs.iter().map(|j| j.qs.len()).sum::<usize>() as f64;
                            if posts % 4800 == 0 {
                                for (tt, b) in by_t.iter().enumerate() {
                                    if b[0] > 0.0 {
                                        eprintln!("[instr cpu] T{tt}: {} posts, {:.1} µs/post, CPU experts {:.2} (entries {:.2})", b[0], b[1] / b[0], b[2] / b[0], b[3] / b[0]);
                                    }
                                }
                            }
                            if posts % 4096 == 0 {
                                eprintln!("[gguf cpu tier] {posts} posts, {:.2} experts/post, {:.1} µs/post", nexp as f64 / posts as f64,
                                          busy * 1e6 / posts as f64);
                                if pool.busy_ns.iter().any(|b| b.load(Ordering::Relaxed) > 0) {
                                    // BESPOKE_POOL_STATS: per participant (0 = this thread) µs busy / µs late per post
                                    let per: Vec<String> = (0..pool.busy_ns.len()).map(|i| format!("{:.0}/{:.0}",
                                        pool.busy_ns[i].swap(0, Ordering::Relaxed) as f64 / 4096e3, pool.lag_ns[i].swap(0, Ordering::Relaxed) as f64 / 4096e3)).collect();
                                    eprintln!("[gguf cpu tier]   workers busy/late µs per post: {}", per.join(" "));
                                }
                            }
                        }
                    }
                }
                let _ = ne;
            })
        };
        let seq = s.alloc_zeros::<u32>(1)?;
        eprintln!("gguf cpu tier: up to {} misses per layer on {threads} threads ({} of {} layers eligible)", cpu_cap(),
                  layer_ok.iter().filter(|&&b| b).count(), layer_ok.iter().filter(|_| true).count());
        let dm = s.alloc_zeros::<i32>(1 + 80 * 10)?;
        let mut ap: *mut std::ffi::c_void = std::ptr::null_mut();
        let r = unsafe { sys::cuMemHostAlloc(&mut ap, 64, sys::CU_MEMHOSTALLOC_DEVICEMAP | sys::CU_MEMHOSTALLOC_PORTABLE) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuMemHostAlloc: {r:?}");
        unsafe { std::ptr::write_bytes(ap as *mut u8, 0, 64) };
        let mut ad: sys::CUdeviceptr = 0;
        let r = unsafe { sys::cuMemHostGetDevicePointer_v2(&mut ad, ap, 0) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuMemHostGetDevicePointer: {r:?}");
        Ok(GgCpu { pf, layers: layers2, ranges: ranges2, base, host_dev: d, seq, dm, ab_host: ap as *mut u32, ab_dev: ad, layer_ok, stop, worker: Some(worker) })
    }

    /// Expert (l, e) as a CPU job's weights (in the pinned store).
    pub(crate) fn exp(&self, l: usize, e: usize) -> GgExp {
        let g = self.layers[l].unwrap();
        GgExp {
            base: (self.base + self.ranges[l][e].0) as *const u8,
            ty_gu: ty_id(g.ty_gu),
            ty_dn: ty_id(g.ty_dn),
            gu_rb: g.gu_row_bytes,
            dn_rb: g.dn_row_bytes,
            gate_bytes: g.gate_bytes,
        }
    }

    /// Hand a prefill task to the worker (it runs between decode posts).
    pub(crate) fn pf_post(&self, task: PfTask) {
        *self.pf.task.lock().unwrap() = Some(task);
        self.pf.flag.store(1, Ordering::Release);
    }

    /// Wait for the posted prefill task and take it back (outputs in `out`).
    pub(crate) fn pf_wait(&self) -> PfTask {
        while self.pf.flag.load(Ordering::Acquire) != 2 {
            std::hint::spin_loop();
        }
        self.pf.flag.store(0, Ordering::Release);
        self.pf.task.lock().unwrap().take().unwrap()
    }
}

impl Drop for GgCpu {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
    }
}
