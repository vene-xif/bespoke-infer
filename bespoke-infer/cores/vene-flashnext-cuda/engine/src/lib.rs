//! CUDA runtime for Bespoke-Infer on `vene` (sm_86). Kernels live in `kernels/*.cu`, compiled to cubins by build.rs.

use anyhow::{Context, Result};
use cudarc::driver::{CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;
use half::f16;
use std::sync::Arc;

pub mod flashnext;
pub mod gguf;
pub(crate) mod gg_cpu;
pub mod handoff;
pub(crate) mod cpu_tier;
pub mod ckpt;
pub(crate) mod dma_pump;
pub mod prefill;
pub mod upload;

pub(crate) mod cubins {
    include!(concat!(env!("OUT_DIR"), "/cubins.rs"));
}

pub struct Gpu {
    pub ctx: Arc<CudaContext>,
    pub stream: Arc<CudaStream>,
    exl3: Arc<CudaModule>,
}

impl Gpu {
    pub fn new(ordinal: usize) -> Result<Gpu> {
        // BESPOKE_CUDA_SCHED=spin|yield|block: how a host thread waits for the GPU (the primary context's flags, set before
        // it is created). CUDA's default (auto) spins with one context, and a spinning host thread holds a core through
        // the whole verify window — the core the CPU expert tier needs for its sixth participant (Strata's dispatch
        // thread computes in its pool instead of spinning). Unset: CUDA's default.
        if let Ok(v) = std::env::var("BESPOKE_CUDA_SCHED") {
            use cudarc::driver::sys;
            let f = match v.as_str() {
                "spin" => sys::CUctx_flags::CU_CTX_SCHED_SPIN,
                "yield" => sys::CUctx_flags::CU_CTX_SCHED_YIELD,
                "block" => sys::CUctx_flags::CU_CTX_SCHED_BLOCKING_SYNC,
                _ => anyhow::bail!("BESPOKE_CUDA_SCHED={v}: spin, yield or block"),
            };
            unsafe {
                anyhow::ensure!(sys::cuInit(0) == sys::CUresult::CUDA_SUCCESS, "cuInit");
                let mut dev: sys::CUdevice = 0;
                anyhow::ensure!(sys::cuDeviceGet(&mut dev, ordinal as i32) == sys::CUresult::CUDA_SUCCESS, "cuDeviceGet");
                let r = sys::cuDevicePrimaryCtxSetFlags_v2(dev, f as u32);
                anyhow::ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuDevicePrimaryCtxSetFlags: {r:?}");
            }
            eprintln!("cuda: host threads wait for the GPU by {v}");
        }
        let ctx = CudaContext::new(ordinal).context("CUDA context")?;
        // SAFETY: we order all work explicitly (one compute stream; any other stream joins through explicit events),
        // so cudarc's per-buffer read/write event tracking is redundant host work on every launch.
        unsafe { ctx.disable_event_tracking() };
        // A created stream (the legacy default stream can't be captured into graphs).
        let stream = ctx.new_stream()?;
        let exl3 = ctx.load_module(Ptx::from_binary(cubins::EXL3.to_vec())).context("loading exl3 cubin")?;
        Ok(Gpu { ctx, stream, exl3 })
    }

    fn func(&self, name: &str) -> Result<CudaFunction> {
        Ok(self.exl3.load_function(name)?)
    }

    /// Decode an EXL3 linear's inner weight Ŵ `[in, out]` on the GPU (plain reference kernel).
    pub fn exl3_reconstruct(&self, lin: &bespoke_exl3::Linear) -> Result<CudaSlice<f16>> {
        let (k, n, words) = (lin.in_features, lin.out_features, lin.bits.words());
        let trellis = self.stream.clone_htod(&lin.trellis[..])?;
        let mut out = self.stream.alloc_zeros::<f16>(k * n)?;
        let (ka, half_k) = match lin.bits {
            bespoke_exl3::Bits::Int(k) => (k as i32, 0i32),
            bespoke_exl3::Bits::Half(ka) => (ka as i32, 1i32),
        };
        let cb: i32 = match lin.codebook {
            bespoke_exl3::Codebook::Plain => 0,
            bespoke_exl3::Codebook::Mcg => 1,
            bespoke_exl3::Codebook::Mul1 => 2,
        };
        let f = self.func("exl3_reconstruct")?;
        let (ki, ni, wi) = (k as i32, n as i32, words as i32);
        let cfg = LaunchConfig { grid_dim: (((k / 16) * (n / 16)) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut b = self.stream.launch_builder(&f);
        b.arg(&trellis).arg(&mut out).arg(&ki).arg(&ni).arg(&wi).arg(&ka).arg(&half_k).arg(&cb);
        // SAFETY: arguments match the kernel signature; buffers sized k*n and (k/16)*(n/16)*words.
        unsafe { b.launch(cfg)? };
        Ok(out)
    }

    /// Reference `y = x · W` for rows of `x`, via the rotated basis like the CPU reference.
    pub fn exl3_matvec(&self, lin: &bespoke_exl3::Linear, inner: &CudaSlice<f16>, xs: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        let (k, n, m) = (lin.in_features, lin.out_features, xs.len());
        let flat: Vec<f32> = xs.iter().flatten().copied().collect();
        let mut x = self.stream.clone_htod(&flat)?;
        let suh = self.stream.clone_htod(&lin.suh[..])?;
        let svh = self.stream.clone_htod(&lin.svh[..])?;
        let had = self.func("hadamard128_f32")?;
        let null: u64 = 0;
        let ki = k as i32;
        {
            let mut b = self.stream.launch_builder(&had);
            b.arg(&mut x).arg(&ki).arg(&suh).arg(&null);
            let cfg = LaunchConfig { grid_dim: ((m * k / 128) as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
            unsafe { b.launch(cfg)? };
        }
        let mut y = self.stream.alloc_zeros::<f32>(m * n)?;
        let gemm = self.func("gemm_f16w_naive")?;
        let (mi, ni) = (m as i32, n as i32);
        {
            let mut b = self.stream.launch_builder(&gemm);
            b.arg(&x).arg(inner).arg(&mut y).arg(&mi).arg(&ki).arg(&ni);
            let cfg = LaunchConfig { grid_dim: ((n as u32).div_ceil(128), m as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
            unsafe { b.launch(cfg)? };
        }
        {
            let mut b = self.stream.launch_builder(&had);
            b.arg(&mut y).arg(&ni).arg(&null).arg(&svh);
            let cfg = LaunchConfig { grid_dim: ((m * n / 128) as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
            unsafe { b.launch(cfg)? };
        }
        let host = self.stream.clone_dtoh(&y)?;
        Ok(host.chunks(n).map(|c| c.to_vec()).collect())
    }
}

/// CUDA profiler capture range (nsys --capture-range=cudaProfilerApi).
pub fn profiler(on: bool) {
    unsafe {
        let _ = if on { cudarc::driver::sys::cuProfilerStart() } else { cudarc::driver::sys::cuProfilerStop() };
    }
}
