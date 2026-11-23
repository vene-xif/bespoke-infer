//! A thin device layer over the CUDA driver: one context, one compute stream, the `ling` cubin, raw allocations
//! (device pointers as `u64`) and kernel launches with plain argument lists. cudarc creates the context and the
//! stream; everything else goes through `cudarc::driver::sys` so buffers are plain addresses the forward pass can
//! offset freely.

use anyhow::{anyhow, ensure, Context, Result};
use cudarc::driver::sys;
use cudarc::driver::{CudaContext, CudaStream};
use std::collections::HashMap;
use std::ffi::{c_void, CString};
use std::sync::{Arc, Mutex};

mod cubins {
    include!(concat!(env!("OUT_DIR"), "/cubins.rs"));
}

/// A kernel argument (pointers are device addresses).
#[derive(Clone, Copy, Debug)]
pub enum A {
    P(u64),
    I(i32),
    L(i64),
    F(f32),
}

pub(crate) fn ck(r: sys::CUresult, what: &str) -> Result<()> {
    ensure!(r == sys::CUresult::CUDA_SUCCESS, "{what}: {r:?}");
    Ok(())
}

pub struct Dev {
    pub ctx: Arc<CudaContext>,
    pub stream: Arc<CudaStream>,
    module: sys::CUmodule,
    funcs: Mutex<HashMap<String, sys::CUfunction>>,
    allocs: Mutex<Vec<u64>>,
    /// bump mode (`bump_begin`): allocations are carved from one region (base, offset); base 0 = a dry run that only
    /// measures (no memory touched)
    bump: Mutex<Option<(u64, usize)>>,
}

// SAFETY: the raw module / function handles are only used through the driver API, which is thread-safe; launches are
// ordered on the one stream.
unsafe impl Send for Dev {}
unsafe impl Sync for Dev {}

impl Dev {
    pub fn new(ordinal: usize) -> Result<Dev> {
        // LING_SCHED=spin|yield|block (default block): how the host thread waits for the GPU. A spinning wait holds a core
        // the CPU expert tier needs (6 cores on VENE).
        let sched = std::env::var("LING_SCHED").unwrap_or_else(|_| "block".into());
        let f = match sched.as_str() {
            "spin" => sys::CUctx_flags::CU_CTX_SCHED_SPIN,
            "yield" => sys::CUctx_flags::CU_CTX_SCHED_YIELD,
            _ => sys::CUctx_flags::CU_CTX_SCHED_BLOCKING_SYNC,
        };
        unsafe {
            ck(sys::cuInit(0), "cuInit")?;
            let mut dev: sys::CUdevice = 0;
            ck(sys::cuDeviceGet(&mut dev, ordinal as i32), "cuDeviceGet")?;
            ck(sys::cuDevicePrimaryCtxSetFlags_v2(dev, f as u32), "cuDevicePrimaryCtxSetFlags")?;
        }
        let ctx = CudaContext::new(ordinal).context("CUDA context")?;
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream()?;
        ctx.bind_to_thread()?;
        let mut module: sys::CUmodule = std::ptr::null_mut();
        ck(unsafe { sys::cuModuleLoadData(&mut module, cubins::LING.as_ptr() as *const c_void) }, "loading the ling cubin")?;
        Ok(Dev { ctx, stream, module, funcs: Mutex::new(HashMap::new()), allocs: Mutex::new(vec![]), bump: Mutex::new(None) })
    }

    pub fn bind(&self) -> Result<()> {
        self.ctx.bind_to_thread()?;
        Ok(())
    }

    pub fn cu_stream(&self) -> sys::CUstream {
        self.stream.cu_stream()
    }

    fn func(&self, name: &str) -> Result<sys::CUfunction> {
        let mut m = self.funcs.lock().unwrap();
        if let Some(&f) = m.get(name) {
            return Ok(f);
        }
        let c = CString::new(name)?;
        let mut f: sys::CUfunction = std::ptr::null_mut();
        ck(unsafe { sys::cuModuleGetFunction(&mut f, self.module, c.as_ptr()) }, &format!("kernel {name}"))?;
        m.insert(name.to_owned(), f);
        Ok(f)
    }

    /// Allow `bytes` of dynamic shared memory for kernel `name` (above 48 KB needs the opt-in).
    pub fn set_smem(&self, name: &str, bytes: u32) -> Result<()> {
        let f = self.func(name)?;
        ck(
            unsafe { sys::cuFuncSetAttribute(f, sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, bytes as i32) },
            &format!("smem opt-in {name}"),
        )
    }

    /// Launch `name` on a given stream (the copy stream's kernels, or the compute stream).
    pub fn launch_on(&self, st: sys::CUstream, name: &str, grid: (u32, u32, u32), block: u32, smem: u32, args: &[A]) -> Result<()> {
        let f = self.func(name)?;
        let mut vals: Vec<[u8; 16]> = args
            .iter()
            .map(|a| {
                let mut b = [0u8; 16];
                match *a {
                    A::P(p) => b[..8].copy_from_slice(&p.to_le_bytes()),
                    A::L(v) => b[..8].copy_from_slice(&v.to_le_bytes()),
                    A::I(v) => b[..4].copy_from_slice(&v.to_le_bytes()),
                    A::F(v) => b[..4].copy_from_slice(&v.to_le_bytes()),
                }
                b
            })
            .collect();
        let mut ptrs: Vec<*mut c_void> = vals.iter_mut().map(|v| v.as_mut_ptr() as *mut c_void).collect();
        let r = unsafe { sys::cuLaunchKernel(f, grid.0, grid.1, grid.2, block, 1, 1, smem, st, ptrs.as_mut_ptr(), std::ptr::null_mut()) };
        ck(r, &format!("launch {name} grid {grid:?} block {block}"))
    }

    /// Launch with one by-value struct argument (raw bytes) among the others: `args` before it, `rest` after it.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_struct(&self, name: &str, grid: (u32, u32, u32), block: u32, smem: u32, args: &[A], st: &[u8], rest: &[A]) -> Result<()> {
        let f = self.func(name)?;
        let enc = |a: &A| {
            let mut b = [0u8; 8];
            match *a {
                A::P(p) => b.copy_from_slice(&p.to_le_bytes()),
                A::L(v) => b.copy_from_slice(&v.to_le_bytes()),
                A::I(v) => b[..4].copy_from_slice(&v.to_le_bytes()),
                A::F(v) => b[..4].copy_from_slice(&v.to_le_bytes()),
            }
            b
        };
        let mut a: Vec<[u8; 8]> = args.iter().map(enc).collect();
        let mut sb: Vec<u8> = st.to_vec();
        let mut r2: Vec<[u8; 8]> = rest.iter().map(enc).collect();
        let mut ptrs: Vec<*mut c_void> = a.iter_mut().map(|v| v.as_mut_ptr() as *mut c_void).collect();
        ptrs.push(sb.as_mut_ptr() as *mut c_void);
        ptrs.extend(r2.iter_mut().map(|v| v.as_mut_ptr() as *mut c_void));
        let r = unsafe { sys::cuLaunchKernel(f, grid.0, grid.1, grid.2, block, 1, 1, smem, self.cu_stream(), ptrs.as_mut_ptr(), std::ptr::null_mut()) };
        ck(r, &format!("launch {name} grid {grid:?} block {block}"))
    }

    /// Launch `name` on the compute stream.
    pub fn launch(&self, name: &str, grid: (u32, u32, u32), block: u32, smem: u32, args: &[A]) -> Result<()> {
        let f = self.func(name)?;
        let mut vals: Vec<[u8; 8]> = args
            .iter()
            .map(|a| {
                let mut b = [0u8; 8];
                match *a {
                    A::P(p) => b.copy_from_slice(&p.to_le_bytes()),
                    A::L(v) => b.copy_from_slice(&v.to_le_bytes()),
                    A::I(v) => b[..4].copy_from_slice(&v.to_le_bytes()),
                    A::F(v) => b[..4].copy_from_slice(&v.to_le_bytes()),
                }
                b
            })
            .collect();
        let mut ptrs: Vec<*mut c_void> = vals.iter_mut().map(|v| v.as_mut_ptr() as *mut c_void).collect();
        let r = unsafe {
            sys::cuLaunchKernel(f, grid.0, grid.1, grid.2, block, 1, 1, smem, self.cu_stream(), ptrs.as_mut_ptr(), std::ptr::null_mut())
        };
        ck(r, &format!("launch {name} grid {grid:?} block {block}"))
    }

    /// Carve the following allocations from the region at `base` (0: dry run, sizes only) until `bump_end`, which returns
    /// the bytes used. alloc_zeroed does not clear in bump mode: the caller clears the region.
    pub fn bump_begin(&self, base: u64) {
        *self.bump.lock().unwrap() = Some((base, 0));
    }
    pub fn bump_end(&self) -> usize {
        self.bump.lock().unwrap().take().map(|(_, o)| o).unwrap_or(0)
    }

    pub fn alloc(&self, bytes: usize) -> Result<u64> {
        if let Some((base, off)) = self.bump.lock().unwrap().as_mut() {
            let p = *base + *off as u64;
            *off += bytes.max(256).div_ceil(256) * 256;
            return Ok(p);
        }
        let mut p: sys::CUdeviceptr = 0;
        ck(unsafe { sys::cuMemAlloc_v2(&mut p, bytes.max(256)) }, &format!("cuMemAlloc {bytes} B"))?;
        self.allocs.lock().unwrap().push(p);
        Ok(p)
    }

    pub fn alloc_zeroed(&self, bytes: usize) -> Result<u64> {
        let bump = self.bump.lock().unwrap().is_some();
        let p = self.alloc(bytes)?;
        if bump {
            return Ok(p);
        }
        self.memset(p, 0, bytes)?;
        Ok(p)
    }

    pub fn memset(&self, p: u64, v: u8, bytes: usize) -> Result<()> {
        ck(unsafe { sys::cuMemsetD8Async(p, v, bytes, self.cu_stream()) }, "cuMemsetD8")
    }

    pub fn htod<T: Copy>(&self, dst: u64, src: &[T]) -> Result<()> {
        let n = std::mem::size_of_val(src);
        if n == 0 {
            return Ok(());
        }
        ck(unsafe { sys::cuMemcpyHtoDAsync_v2(dst, src.as_ptr() as *const c_void, n, self.cu_stream()) }, "cuMemcpyHtoD")?;
        // the source is pageable in general: wait so it may be freed / reused at once
        self.sync()
    }

    /// Asynchronous copy from pinned (page-locked) host memory.
    pub fn htod_pinned(&self, dst: u64, src: *const u8, bytes: usize) -> Result<()> {
        ck(unsafe { sys::cuMemcpyHtoDAsync_v2(dst, src as *const c_void, bytes, self.cu_stream()) }, "cuMemcpyHtoD (pinned)")
    }

    pub fn dtoh<T: Copy + Default>(&self, src: u64, n: usize) -> Result<Vec<T>> {
        let mut v = vec![T::default(); n];
        if n == 0 {
            return Ok(v);
        }
        ck(
            unsafe { sys::cuMemcpyDtoHAsync_v2(v.as_mut_ptr() as *mut c_void, src, n * std::mem::size_of::<T>(), self.cu_stream()) },
            "cuMemcpyDtoH",
        )?;
        self.sync()?;
        Ok(v)
    }

    pub fn dtod(&self, dst: u64, src: u64, bytes: usize) -> Result<()> {
        ck(unsafe { sys::cuMemcpyDtoDAsync_v2(dst, src, bytes, self.cu_stream()) }, "cuMemcpyDtoD")
    }

    pub fn sync(&self) -> Result<()> {
        ck(unsafe { sys::cuStreamSynchronize(self.cu_stream()) }, "cuStreamSynchronize")
    }

    /// A second, non-blocking stream (copies overlapping the compute stream).
    pub fn new_stream(&self) -> Result<sys::CUstream> {
        let mut st: sys::CUstream = std::ptr::null_mut();
        ck(unsafe { sys::cuStreamCreate(&mut st, sys::CUstream_flags::CU_STREAM_NON_BLOCKING as u32) }, "cuStreamCreate")?;
        Ok(st)
    }
    pub fn new_event(&self) -> Result<sys::CUevent> {
        let mut ev: sys::CUevent = std::ptr::null_mut();
        ck(unsafe { sys::cuEventCreate(&mut ev, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32) }, "cuEventCreate")?;
        Ok(ev)
    }
    /// Record `ev` on stream `st` (None: the compute stream).
    pub fn record(&self, ev: sys::CUevent, st: Option<sys::CUstream>) -> Result<()> {
        ck(unsafe { sys::cuEventRecord(ev, st.unwrap_or(self.cu_stream())) }, "cuEventRecord")
    }
    /// Make stream `st` (None: the compute stream) wait for `ev`.
    pub fn wait_event(&self, st: Option<sys::CUstream>, ev: sys::CUevent) -> Result<()> {
        ck(unsafe { sys::cuStreamWaitEvent(st.unwrap_or(self.cu_stream()), ev, 0) }, "cuStreamWaitEvent")
    }
    /// Asynchronous copy from pinned host memory on stream `st`.
    pub fn htod_pinned_on(&self, st: sys::CUstream, dst: u64, src: *const u8, bytes: usize) -> Result<()> {
        ck(unsafe { sys::cuMemcpyHtoDAsync_v2(dst, src as *const c_void, bytes, st) }, "cuMemcpyHtoD (pinned, copy stream)")
    }

    pub fn mem_info(&self) -> Result<(usize, usize)> {
        let (mut free, mut total) = (0usize, 0usize);
        ck(unsafe { sys::cuMemGetInfo_v2(&mut free, &mut total) }, "cuMemGetInfo")?;
        Ok((free, total))
    }
}

impl Drop for Dev {
    fn drop(&mut self) {
        let _ = self.ctx.bind_to_thread();
        for p in self.allocs.lock().unwrap().drain(..) {
            unsafe { sys::cuMemFree_v2(p) };
        }
        unsafe { sys::cuModuleUnload(self.module) };
    }
}

/// Page-locked host memory mapped into the device's address space (zero-copy reads by kernels).
pub struct Pinned {
    pub ptr: *mut u8,
    pub len: usize,
    pub dev: u64,
}
unsafe impl Send for Pinned {}
unsafe impl Sync for Pinned {}

impl Pinned {
    pub fn new(len: usize) -> Result<Pinned> {
        let mut p: *mut c_void = std::ptr::null_mut();
        let r = unsafe { sys::cuMemHostAlloc(&mut p, len.max(64), sys::CU_MEMHOSTALLOC_DEVICEMAP | sys::CU_MEMHOSTALLOC_PORTABLE) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuMemHostAlloc {len} B: {r:?}");
        let mut d: sys::CUdeviceptr = 0;
        let r = unsafe { sys::cuMemHostGetDevicePointer_v2(&mut d, p, 0) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuMemHostGetDevicePointer: {r:?}");
        Ok(Pinned { ptr: p as *mut u8, len, dev: d })
    }
    pub fn slice_mut(&self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for Pinned {
    fn drop(&mut self) {
        unsafe { sys::cuMemFreeHost(self.ptr as *mut c_void) };
    }
}

pub fn err<T>(m: impl Into<String>) -> Result<T> {
    Err(anyhow!(m.into()))
}
