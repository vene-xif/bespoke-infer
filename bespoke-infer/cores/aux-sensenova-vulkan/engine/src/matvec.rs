//! Batch-1 decode mat-vec: `y[rows] = W[rows][cols] · x[cols]` with W in its original GGUF bytes.
//!
//! Ported from `aux-inkling2-vulkan/engine/shaders/mmv6.comp` (LOG L-015, L-018, L-023): one wave covers 8
//! rows with 8 lanes per row; Q4_K / Q5_K / Q6_K lanes own byte ranges so each field is read once; activations
//! are staged in LDS with a 2-float pad per 32 so the lanes of a row hit different banks. No tuning: inkling's
//! selftest default is 4 waves per workgroup (256 threads, 32 rows per workgroup).
//! IQ4_XS uses the same layout with the IQ4_NL signed codebook (device buffer, staged to LDS once per workgroup).

use crate::gpu::{self, Arena, Gpu, Pipe, Place, Push, Rec, Slice};
use anyhow::Result;
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

/// `FMT_IQ4_XS` in `dq.glsl`.
const IQ4XS_FMT: u32 = 13;
/// Inkling's `dq.glsl` format ids for the five decode types.
pub fn fmt(ty: bespoke_sdk_weights::gguf::GgmlType) -> u32 {
    use bespoke_sdk_weights::gguf::GgmlType::*;
    match ty {
        Q8_0 => 2,
        Q4_K => 3,
        Q5_K => 4,
        Q6_K => 5,
        IQ4_XS => IQ4XS_FMT,
        t => panic!("mat-vec: unsupported tensor type {t:?} (F32 is not part of this kernel)"),
    }
}

/// Waves per workgroup; 8 rows per wave, 64 threads per wave.
const WAVES: u32 = 4;
const ROWS_PER_WG: usize = 8 * WAVES as usize;

/// One weight tensor's view for `record`.
#[derive(Clone, Copy, Debug)]
pub struct TensorRef {
    pub addr: u64,
    pub rows: usize,
    pub cols: usize,
    pub row_bytes: usize,
    pub ty: bespoke_sdk_weights::gguf::GgmlType,
}

/// Pipelines are specialized on `(format, K)` (the shader's `G = K/32` is a constant), so `new` keeps the
/// device and builds a pipeline on first sight of each shape; `Gpu::pipe` caches it from then on.
pub struct MatVec<'a> {
    g: &'a Gpu,
    pipes: RefCell<HashMap<(u32, usize), Arc<Pipe>>>,
    /// Device codebook for the IQ formats; the arena keeps its backing allocation alive.
    tabs: Slice,
    _tabs_arena: Arena,
}

impl<'a> MatVec<'a> {
    pub fn new(g: &'a Gpu) -> Result<MatVec<'a>> {
        let words = crate::tables::words();
        let mut tabs_arena = Arena::new(Place::Device, 0);
        let tabs = tabs_arena.alloc(g, words.len() * 4)?;
        tabs.write(0, &words);
        Ok(MatVec { g, pipes: RefCell::new(HashMap::new()), tabs, _tabs_arena: tabs_arena })
    }
    fn pipe(&self, t: &TensorRef) -> Result<Arc<Pipe>> {
        let key = (fmt(t.ty), t.cols);
        if let Some(p) = self.pipes.borrow().get(&key) {
            return Ok(p.clone());
        }
        check_tensor(t);
        let p = self.g.pipe("mmv6", &gpu::mmv6_spec(key.0, false, t.cols, WAVES))?;
        self.pipes.borrow_mut().insert(key, p.clone());
        Ok(p)
    }

    /// Append one mat-vec dispatch. `x` and `y` are device addresses of single contiguous f32 buffers.
    pub fn record(&self, rec: &mut Rec, w: &TensorRef, x: u64, y: u64) -> Result<()> {
        check_tensor(w);
        let p = self.pipe(w)?;
        let push = Push::new()
            .p(w.addr)
            .p(x)
            .p(y)
            .p(0) // tick: unused (nmul = 0)
            .p(0) // ids: unused (MOE = 0)
            .p(0) // scale: unused (MOE = 0)
            .u(w.row_bytes as u32)
            .u(w.cols as u32)
            .u(w.rows as u32)
            .u(1) // n = batch 1
            .u(w.cols as u32) // ldx
            .u(w.rows as u32) // ldy
            .u(0) // xdiv
            .u(0) // expert_bytes
            .u(0) // b0
            .u(0) // acc
            .f(1.0) // alpha
            .u(0) // nmul
            .p(self.tabs.addr); // IQ4_XS codebook; unused by the other formats
        let wgs = w.rows.div_ceil(ROWS_PER_WG);
        rec.dispatch(self.g, &p, &push, (wgs.min(32768) as u32, wgs.div_ceil(32768) as u32, 1));
        Ok(())
    }
}

fn check_tensor(t: &TensorRef) {
    assert!(t.cols % 256 == 0, "mmv6 needs K a multiple of 256, got {}", t.cols);
    let (values, bytes) = match t.ty {
        bespoke_sdk_weights::gguf::GgmlType::Q8_0 => (32, 34),
        bespoke_sdk_weights::gguf::GgmlType::Q4_K => (256, 144),
        bespoke_sdk_weights::gguf::GgmlType::Q5_K => (256, 176),
        bespoke_sdk_weights::gguf::GgmlType::Q6_K => (256, 210),
        bespoke_sdk_weights::gguf::GgmlType::IQ4_XS => (256, 136),
        _ => panic!("mat-vec: unsupported tensor type {:?}", t.ty),
    };
    assert_eq!(
        t.row_bytes * values,
        t.cols * bytes,
        "unexpected row byte count {} for {:?} with {} cols",
        t.row_bytes,
        t.ty,
        t.cols
    );
}
