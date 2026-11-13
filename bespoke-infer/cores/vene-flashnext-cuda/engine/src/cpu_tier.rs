//! CPU expert tier in the engine (WORKPLAN 3.6b, cuda LOG L-046). Non-resident experts listed in the CPU tier aren't
//! staged over PCIe: `moe_build_desc` gives them phase 2 (no GPU compute), `cpu_post` puts the layer's input row and
//! their ids in mapped host memory, a spinning worker computes them with bespoke-cpu while the GPU runs its own
//! experts, and `cpu_gather` (after the GPU experts) waits for the answer and copies the outputs into place.
//!
//! Host block (i32 / f32 words): [0] post sequence, [16] done sequence, [31] rows T, [32] count, [33..] (slot, cpu id)
//! pairs, floats from 256: the input rows (T × h, room for 8), from 256 + 8h the outputs (count × T × h).

use anyhow::{ensure, Context, Result};
use bespoke_cpu::exl3::{Exl3Expert, Exl3Lin};
use bespoke_cpu::{Expert, Q4Mat, SpinPool};
use cudarc::driver::sys;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

pub(crate) struct CpuTier {
    pub(crate) tab: cudarc::driver::CudaSlice<i32>,
    pub(crate) host_dev: u64,
    pub(crate) seq: cudarc::driver::CudaSlice<u32>,
    stop: Arc<AtomicBool>,
    worker: Option<std::thread::JoinHandle<()>>,
    pub n_experts: usize,
    /// Expert buffers page-locked with cuMemHostRegister (BESPOKE_CPU_TIER_PIN, default on; Phase V.5): unregistered on
    /// drop, before the worker frees them.
    registered: Vec<usize>,
}

struct HostPtr(*mut i32);
unsafe impl Send for HostPtr {}

fn read_q4l(path: &std::path::Path) -> Result<Vec<(usize, Expert)>> {
    let b = std::fs::read(path).with_context(|| format!("{}", path.display()))?;
    ensure!(&b[..4] == b"Q4L1", "{}: not a Q4L1 file", path.display());
    let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
    let n = u32_at(4);
    let mut o = 8;
    let mut out = vec![];
    for _ in 0..n {
        let id = u32_at(o);
        o += 4;
        let mut mats = vec![];
        for _ in 0..3 {
            let (rows, cols) = (u32_at(o), u32_at(o + 4));
            o += 8;
            let mut cb = [0i8; 16];
            for i in 0..16 {
                cb[i] = b[o + i] as i8;
            }
            o += 16;
            let ns = rows * cols / 32;
            let scales: Vec<u16> = (0..ns).map(|i| u16::from_le_bytes([b[o + 2 * i], b[o + 2 * i + 1]])).collect();
            o += 2 * ns;
            let codes = b[o..o + rows * cols / 2].to_vec();
            o += rows * cols / 2;
            mats.push(Q4Mat { rows, cols, codebook: cb, scales, codes });
        }
        let down = mats.pop().unwrap();
        let up = mats.pop().unwrap();
        let gate = mats.pop().unwrap();
        out.push((id, Expert { gate, up, down }));
    }
    Ok(out)
}

/// The tier's experts: a separate Q4L encoding (L-046), or the EXL3 store itself (N.5a: the integer kernel on the
/// GPU's own weights, read in place from the pinned store).
enum Experts {
    Q4(Vec<Expert>),
    Exl3(Vec<Exl3Expert>),
}

unsafe impl Send for Experts {}

impl CpuTier {
    /// BESPOKE_CPU_TIER=exl3 (N.5a): every main-layer expert eligible, computed from the pinned EXL3 store with
    /// bespoke-cpu's integer path (int8 activations; AVX2 + AVX-VNNI). Nothing is copied or re-encoded.
    pub(crate) fn open_exl3(s: &Arc<cudarc::driver::CudaStream>, store: &crate::flashnext::ExpertStore, n_layers_x: usize, n_main: usize,
                            ne: usize, nr: usize, h: usize, threads: usize) -> Result<CpuTier> {
        ensure!(bespoke_cpu::has_avx2() && bespoke_cpu::has_vnni(), "BESPOKE_CPU_TIER=exl3 needs AVX2 + AVX-VNNI");
        let mut tab = vec![-1i32; n_layers_x * ne];
        let mut experts = vec![];
        let host = |d: u64| unsafe { store.host.add((d - store.dev) as usize) };
        let mut skipped = 0usize;
        for l in 0..n_main.min(store.descs.len()) {
            for (e, d3) in store.descs[l].iter().enumerate() {
                // Only experts the row kernels cover: the step kernel (~600 µs) for half-integer experts (16 % of the
                // 3.18 quant) had dragged the CPU's mean from ~120 to ~195 µs.
                // Half-integer rates take the gather kernel (BESPOKE_CPU_HB=0: they stay on the GPU).
                let hb_on = std::env::var("BESPOKE_CPU_HB").as_deref() != Ok("0");
                if d3.iter().any(|d| (d.words % 16 != 0 && !(hb_on && d.words % 16 == 8)) || d.k % 128 != 0 || d.n % 128 != 0) {
                    skipped += 1;
                    continue;
                }
                let lin = |d: &crate::flashnext::Desc| Exl3Lin {
                    trellis: host(d.trellis) as *const u16,
                    k: d.k as usize,
                    n: d.n as usize,
                    words: d.words as usize,
                    suh: host(d.suh) as *const half::f16,
                    svh: host(d.svh) as *const half::f16,
                };
                tab[l * ne + e] = experts.len() as i32;
                experts.push(Exl3Expert { gate: lin(&d3[0]), up: lin(&d3[1]), down: lin(&d3[2]) });
            }
        }
        eprintln!("[cpu tier] exl3: {} experts in place in the pinned store ({skipped} half-integer-rate ones stay on the GPU), {threads} threads",
                  experts.len());
        Self::start(s, tab, Experts::Exl3(experts), nr, h, threads, vec![])
    }

    /// Load `dir/L{l}.q4l` for every main layer present; `threads` CPU threads compute (the worker included).
    pub(crate) fn open(s: &Arc<cudarc::driver::CudaStream>, dir: &std::path::Path, n_layers_x: usize, n_main: usize, ne: usize, nr: usize, h: usize,
                       threads: usize) -> Result<CpuTier> {
        let mut tab = vec![-1i32; n_layers_x * ne];
        let mut experts: Vec<Expert> = vec![];
        for l in 0..n_main {
            let p = dir.join(format!("L{l}.q4l"));
            if !p.exists() {
                continue;
            }
            for (e, ex) in read_q4l(&p)? {
                tab[l * ne + e] = experts.len() as i32;
                experts.push(ex);
            }
        }
        let n_experts = experts.len();
        // Page-lock every expert buffer through the driver (Phase V.5): heap pages are movable, and with RAM this full
        // kcompactd kept migrating them while the CPU computed (TLB shootdowns on every core running a worker: in-place
        // expert time 150 → 400-660 µs in some runs). Driver-pinned (long-term) pages are not migrated.
        let mut registered = vec![];
        if std::env::var("BESPOKE_CPU_TIER_PIN").as_deref() != Ok("0") {
            let t0 = std::time::Instant::now();
            let mut fail = 0usize;
            for ex in &experts {
                for m in [&ex.gate, &ex.up, &ex.down] {
                    for (ptr, len) in [(m.codes.as_ptr() as usize, m.codes.len()), (m.scales.as_ptr() as usize, m.scales.len() * 2)] {
                        let r = unsafe { sys::cuMemHostRegister_v2(ptr as *mut _, len, 0) };
                        if r == sys::CUresult::CUDA_SUCCESS {
                            registered.push(ptr);
                        } else {
                            fail += 1;
                        }
                    }
                }
            }
            eprintln!("[cpu tier] page-locked {} buffers in {:.1} s ({fail} failed)", registered.len(), t0.elapsed().as_secs_f64());
        }
        eprintln!("[cpu tier] {n_experts} experts from {} ({:.1} GB), {threads} threads", dir.display(),
                  experts.iter().map(|e| e.bytes()).sum::<usize>() as f64 / 1e9);
        Self::start(s, tab, Experts::Q4(experts), nr, h, threads, registered)
    }

    fn start(s: &Arc<cudarc::driver::CudaStream>, tab: Vec<i32>, experts: Experts, nr: usize, h: usize, threads: usize,
             registered: Vec<usize>) -> Result<CpuTier> {
        let n_experts = match &experts {
            Experts::Q4(v) => v.len(),
            Experts::Exl3(v) => v.len(),
        };
        let tab_dev = s.clone_htod(&tab)?;
        // outputs for up to 8 rows × nr unique experts of a layer (a verify window with every miss on the CPU)
        let words = 256 + 8 * h + (8 * nr).max(16) * 8 * h;
        let mut p: *mut std::ffi::c_void = std::ptr::null_mut();
        let r = unsafe { sys::cuMemHostAlloc(&mut p, words * 4, sys::CU_MEMHOSTALLOC_DEVICEMAP | sys::CU_MEMHOSTALLOC_PORTABLE) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuMemHostAlloc: {r:?}");
        unsafe { std::ptr::write_bytes(p as *mut u8, 0, words * 4) };
        let mut d: sys::CUdeviceptr = 0;
        let r = unsafe { sys::cuMemHostGetDevicePointer_v2(&mut d, p, 0) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuMemHostGetDevicePointer: {r:?}");
        let seq = s.alloc_zeros::<u32>(1)?;
        let stop = Arc::new(AtomicBool::new(false));
        let worker = {
            let stop = stop.clone();
            let host = HostPtr(p as *mut i32);
            std::thread::spawn(move || {
                let host = host;
                let pool = SpinPool::new(threads.max(1));
                let hp = host.0;
                let post = unsafe { &*(hp as *const std::sync::atomic::AtomicI32) };
                let done = unsafe { &*(hp.add(16) as *const std::sync::atomic::AtomicI32) };
                let mut last = 0i32;
                // BESPOKE_CPU_STATS=1: every 8,192 posts, experts per post and compute time.
                let stats = std::env::var("BESPOKE_CPU_STATS").is_ok();
                // BESPOKE_CPU_REF=1: f32 activations (quality reference, slow).
                let f32_ref = std::env::var("BESPOKE_CPU_REF").is_ok();
                // BESPOKE_CPU_DRY=1 (diagnostic, wrong output): answer zeros at once — the handoff's own cost.
                let dry = std::env::var("BESPOKE_CPU_DRY").is_ok();
                let fwd_old = std::env::var("BESPOKE_CPU_FWD_OLD").is_ok();
                let (mut posts, mut nexp, mut busy) = (0u64, 0u64, 0f64);
                let mut hist = [0u64; 11];
                // Finer stats (BESPOKE_CPU_STATS=1): input read, forward per expert by rows (1..8), output write.
                let (mut t_in, mut t_out) = (0f64, 0f64);
                let mut fw = [(0u64, 0f64); 9];
                while !stop.load(Ordering::Relaxed) {
                    let v = post.load(Ordering::Acquire);
                    if v == last {
                        std::hint::spin_loop();
                        continue;
                    }
                    last = v;
                    let t0 = std::time::Instant::now();
                    let n = unsafe { std::ptr::read_volatile(hp.add(32)) as usize };
                    unsafe {
                        let rows = (std::ptr::read_volatile(hp.add(31)) as usize).clamp(1, 8);
                        let x = std::slice::from_raw_parts(hp.add(256) as *const f32, rows * h).to_vec();
                        // Quantized once per post for all its experts (Phase V.5; BESPOKE_CPU_FWD_OLD=1: per expert).
                        let xq = (!f32_ref && !fwd_old && matches!(experts, Experts::Q4(_))).then(|| bespoke_cpu::Q8Act::quantize(&x, rows, h));
                        let t1 = std::time::Instant::now();
                        t_in += (t1 - t0).as_secs_f64();
                        // EXL3 (N.5a): the post's experts in one batch (four pool phases for all of them).
                        if let (Experts::Exl3(ex), false, false) = (&experts, dry, f32_ref) {
                            let ids: Vec<usize> = (0..n).map(|q| std::ptr::read_volatile(hp.add(34 + 2 * q)) as usize).collect();
                            let refs: Vec<&Exl3Expert> = ids.iter().map(|&id| &ex[id]).collect();
                            let tf = std::time::Instant::now();
                            let outp = std::slice::from_raw_parts_mut((hp.add(256) as *mut f32).add(8 * h), n * rows * h);
                            bespoke_cpu::exl3::forward_q8_batch(&pool, &refs, &x, rows, outp);
                            fw[rows].0 += n as u64;
                            fw[rows].1 += tf.elapsed().as_secs_f64();
                        } else {
                        for q in 0..n {
                            if dry {
                                std::ptr::write_bytes((hp.add(256) as *mut f32).add(8 * h + q * rows * h), 0, rows * h);
                                continue;
                            }
                            let id = std::ptr::read_volatile(hp.add(34 + 2 * q)) as usize;
                            let tf = std::time::Instant::now();
                            let y = match &experts {
                                Experts::Q4(experts) => {
                                    if f32_ref { experts[id].forward_f32(&x, rows) } else { if let Some(q) = &xq { experts[id].forward_q(&pool, q, rows) } else { experts[id].forward(&pool, &x, rows) } }
                                }
                                Experts::Exl3(experts) => {
                                    let mut y = vec![0f32; rows * h];
                                    if f32_ref { experts[id].forward(&pool, &x, rows, &mut y) } else { experts[id].forward_q8(&pool, &x, rows, &mut y) }
                                    y
                                }
                            };
                            let tw = std::time::Instant::now();
                            fw[rows].0 += 1;
                            fw[rows].1 += (tw - tf).as_secs_f64();
                            std::ptr::copy_nonoverlapping(y.as_ptr(), (hp.add(256) as *mut f32).add(8 * h + q * rows * h), rows * h);
                            t_out += tw.elapsed().as_secs_f64();
                        }
                        }
                    }
                    done.store(v, Ordering::Release);
                    if stats {
                        posts += 1;
                        nexp += n as u64;
                        hist[n.min(10)] += 1;
                        busy += t0.elapsed().as_secs_f64();
                        if posts % 8192 == 0 {
                            eprintln!("[cpu tier] {posts} posts, {:.2} experts/post, {:.1} µs busy/post, hist {:?}", nexp as f64 / posts as f64,
                                      busy * 1e6 / posts as f64, &hist[..4]);
                            let by: Vec<String> = (1..9).filter(|&r| fw[r].0 > 0).map(|r| format!("T{r}: {} × {:.0} µs", fw[r].0, fw[r].1 * 1e6 / fw[r].0 as f64)).collect();
                            eprintln!("[cpu tier]   input {:.1} µs/post, output {:.1} µs/expert, forward {}", t_in * 1e6 / posts as f64,
                                      t_out * 1e6 / nexp.max(1) as f64, by.join(", "));
                            if std::env::var("BESPOKE_POOL_STATS").is_ok() {
                                let per: Vec<String> = (0..pool.busy_ns.len())
                                    .map(|i| format!("{}:{:.0}/{:.1}", i, pool.busy_ns[i].load(Ordering::Relaxed) as f64 / 1e3 / nexp.max(1) as f64,
                                                     pool.lag_ns[i].load(Ordering::Relaxed) as f64 / 1e3 / nexp.max(1) as f64))
                                    .collect();
                                eprintln!("[cpu tier]   per thread busy/lag µs per expert: {}", per.join(" "));
                            }
                        }
                    }
                }
            })
        };
        Ok(CpuTier { tab: tab_dev, host_dev: d, seq, stop, worker: Some(worker), n_experts, registered })
    }
}

impl Drop for CpuTier {
    fn drop(&mut self) {
        for &p in &self.registered {
            unsafe { sys::cuMemHostUnregister(p as *mut _) };
        }
        self.stop.store(true, Ordering::Relaxed);
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
    }
}
