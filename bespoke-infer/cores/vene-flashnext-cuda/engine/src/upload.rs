//! Host → device uploads that don't stall the stream. `clone_htod` from pageable memory synchronizes the stream before
//! the copy starts (CUDA's documented behaviour for pageable H2D), so a host loop that uploads small tables between
//! kernel launches drains the GPU each time (prefill MoE chunk loop: ~0.35 ms idle per chunk, ~530 ms per pf32k, cuda
//! WORKLOG 2026-11-16). HtodRing copies into a page-locked arena and issues a truly asynchronous copy; the arena is
//! reused after `begin` has waited for the previous round's last copy (an event), so in-flight bytes are never
//! overwritten.

use anyhow::{ensure, Result};
use cudarc::driver::{sys, CudaEvent, CudaSlice, CudaStream, DevicePtr, DeviceRepr};
use std::sync::Arc;

pub struct HtodRing {
    ptr: *mut u8,
    cap: usize,
    off: usize,
    last: Option<CudaEvent>,
    /// Arenas outgrown during a round, freed at the next `begin` (their copies have landed by then).
    old: Vec<(*mut u8, usize)>,
}

unsafe impl Send for HtodRing {}

impl HtodRing {
    pub fn new() -> HtodRing {
        HtodRing { ptr: std::ptr::null_mut(), cap: 0, off: 0, last: None, old: vec![] }
    }

    /// Start a round: wait for the previous round's copies, then reuse the arena from the start.
    pub fn begin(&mut self) -> Result<()> {
        if let Some(e) = self.last.take() {
            e.synchronize()?;
        }
        for (p, _) in self.old.drain(..) {
            unsafe { sys::cuMemFreeHost(p as *mut _) };
        }
        self.off = 0;
        Ok(())
    }

    /// `data` into a fresh device buffer on `s`, asynchronously.
    pub fn upload<T: DeviceRepr + Copy>(&mut self, s: &Arc<CudaStream>, data: &[T]) -> Result<CudaSlice<T>> {
        let bytes = std::mem::size_of_val(data);
        let off = self.off.div_ceil(256) * 256;
        if off + bytes > self.cap {
            // grow: the old arena may still be read by queued copies of this round — keep it until `begin`
            if !self.ptr.is_null() {
                self.old.push((self.ptr, self.cap));
            }
            let cap = (2 * self.cap).max(bytes.next_power_of_two()).max(1 << 20);
            let mut p: *mut std::ffi::c_void = std::ptr::null_mut();
            let r = unsafe { sys::cuMemHostAlloc(&mut p, cap, 0) };
            ensure!(r == sys::CUresult::CUDA_SUCCESS, "HtodRing: cuMemHostAlloc {cap}: {r:?}");
            self.ptr = p as *mut u8;
            self.cap = cap;
            self.off = 0;
            return self.upload(s, data);
        }
        let d = unsafe { s.alloc::<T>(data.len().max(1))? };
        if bytes > 0 {
            unsafe {
                std::ptr::copy_nonoverlapping(data.as_ptr() as *const u8, self.ptr.add(off), bytes);
                let (dp, _g) = d.device_ptr(s);
                let r = sys::cuMemcpyHtoDAsync_v2(dp, self.ptr.add(off) as *const _, bytes, s.cu_stream());
                ensure!(r == sys::CUresult::CUDA_SUCCESS, "HtodRing: copy: {r:?}");
            }
        }
        self.off = off + bytes;
        self.last = Some(s.record_event(None)?);
        Ok(d)
    }
}

impl Drop for HtodRing {
    fn drop(&mut self) {
        if let Some(e) = self.last.take() {
            let _ = e.synchronize();
        }
        for (p, _) in self.old.drain(..) {
            unsafe { sys::cuMemFreeHost(p as *mut _) };
        }
        if !self.ptr.is_null() {
            unsafe { sys::cuMemFreeHost(self.ptr as *mut _) };
        }
    }
}
