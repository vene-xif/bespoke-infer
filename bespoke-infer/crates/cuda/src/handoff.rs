//! GPU ↔ CPU handoff latency probe (WORKPLAN 3.2, cuda LOG L-044): the shape a CPU expert tier needs per layer. The
//! GPU writes an activation row into pinned mapped host memory and raises a flag; a busy-polling CPU thread copies an
//! answer back and raises its own flag; the stream waits on that flag with `cuStreamWaitValue32` (device-side wait on
//! host memory, no host sync) and a kernel reads the answer. Timed as plain launches and as a captured graph.

use crate::{cubins, Gpu};
use anyhow::{ensure, Result};
use cudarc::driver::sys;
use cudarc::driver::{LaunchConfig, PushKernelArg};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;

struct Pinned(*mut u8, usize);
unsafe impl Send for Pinned {}
unsafe impl Sync for Pinned {}

fn host_alloc(bytes: usize) -> Result<(Pinned, u64)> {
    let mut p: *mut std::ffi::c_void = std::ptr::null_mut();
    let r = unsafe { sys::cuMemHostAlloc(&mut p, bytes, sys::CU_MEMHOSTALLOC_DEVICEMAP | sys::CU_MEMHOSTALLOC_PORTABLE) };
    ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuMemHostAlloc: {r:?}");
    unsafe { std::ptr::write_bytes(p as *mut u8, 0, bytes) };
    let mut d: sys::CUdeviceptr = 0;
    let r = unsafe { sys::cuMemHostGetDevicePointer_v2(&mut d, p, 0) };
    ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuMemHostGetDevicePointer: {r:?}");
    Ok((Pinned(p as *mut u8, bytes), d))
}

/// Run `iters` round trips of `n` floats each way; prints µs per round trip for plain launches and a graph.
pub fn probe(gpu: &Gpu, n: usize, iters: usize) -> Result<()> {
    let s = gpu.stream.clone();
    let module = gpu.ctx.load_module(cudarc::nvrtc::Ptx::from_binary(cubins::HANDOFF.to_vec()))?;
    let (kw, kr) = (module.load_function("handoff_write")?, module.load_function("handoff_read")?);
    let (xbuf, xdev) = host_alloc(n * 4)?; // GPU -> CPU payload
    let (ybuf, ydev) = host_alloc(n * 4)?; // CPU -> GPU answer
    let (fbuf, fdev) = host_alloc(256)?; // flags: [0] GPU -> CPU, [16] CPU -> GPU (separate cache lines... 64 B apart)
    let x = s.alloc_zeros::<f32>(n)?;
    let mut y = s.alloc_zeros::<f32>(n)?;
    let stop = Arc::new(AtomicBool::new(false));
    let fl = Arc::new(fbuf);
    let (xb, yb) = (Arc::new(xbuf), Arc::new(ybuf));
    // CPU side: wait for flag[0] to change, "compute" (copy x into y), publish flag[16] = same value.
    let worker = {
        let (stop, fl, xb, yb) = (stop.clone(), fl.clone(), xb.clone(), yb.clone());
        std::thread::spawn(move || {
            let f_in = unsafe { &*(fl.0 as *const AtomicU32) };
            let f_out = unsafe { &*(fl.0.add(64) as *const AtomicU32) };
            let mut seen = 0u32;
            while !stop.load(Ordering::Relaxed) {
                let v = f_in.load(Ordering::Acquire);
                if v == seen {
                    std::hint::spin_loop();
                    continue;
                }
                seen = v;
                unsafe { std::ptr::copy_nonoverlapping(xb.0, yb.0, xb.1) };
                f_out.store(v, Ordering::Release);
            }
        })
    };
    let ni = n as i32;
    let cfg = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
    let round = |v: u32, y: &mut cudarc::driver::CudaSlice<f32>| -> Result<()> {
        let mut b = s.launch_builder(&kw);
        b.arg(&x).arg(&xdev).arg(&fdev).arg(&v).arg(&ni);
        unsafe { b.launch(cfg)? };
        let r = unsafe { sys::cuStreamWaitValue32_v2(s.cu_stream(), fdev + 64, v, sys::CUstreamWaitValue_flags::CU_STREAM_WAIT_VALUE_EQ as u32) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuStreamWaitValue32: {r:?}");
        let mut b = s.launch_builder(&kr);
        b.arg(&ydev).arg(y).arg(&ni);
        unsafe { b.launch(cfg)? };
        Ok(())
    };
    // Plain launches.
    let mut v = 1u32;
    for _ in 0..100 {
        round(v, &mut y)?;
        v += 1;
    }
    s.synchronize()?;
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        round(v, &mut y)?;
        v += 1;
    }
    s.synchronize()?;
    let plain = t0.elapsed().as_secs_f64() / iters as f64;
    // A graph of 48 round trips (one per layer), replayed; each replay needs fresh flag values, so the flags are
    // reset to 0 between replays and the graph uses values 1..=48.
    let layers = 48usize;
    let f_in = unsafe { &*(fl.0 as *const AtomicU32) };
    let f_out = unsafe { &*(fl.0.add(64) as *const AtomicU32) };
    s.synchronize()?;
    f_in.store(0, Ordering::SeqCst);
    f_out.store(0, Ordering::SeqCst);
    // The worker remembers the last value it saw; restart it from 0 by waiting until it has nothing pending.
    s.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)?;
    for l in 0..layers {
        round(1000 + l as u32, &mut y)?;
    }
    let graph = s.end_capture(sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)?;
    let graph = graph.ok_or_else(|| anyhow::anyhow!("empty graph"))?;
    let reps = (iters / layers).max(5);
    let t0 = std::time::Instant::now();
    for _ in 0..reps {
        graph.launch()?;
        s.synchronize()?;
        f_in.store(0, Ordering::SeqCst);
        f_out.store(0, Ordering::SeqCst);
    }
    let per_graph = t0.elapsed().as_secs_f64() / reps as f64;
    stop.store(true, Ordering::Relaxed);
    let _ = worker.join();
    println!(
        "{n} floats each way: plain launches {:.1} µs per round trip; graph of {layers} round trips {:.0} µs ({:.1} µs each)",
        plain * 1e6,
        per_graph * 1e6,
        per_graph * 1e6 / layers as f64
    );
    Ok(())
}
