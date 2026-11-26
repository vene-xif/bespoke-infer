//! Single-token decode of the dense FFN half of a plain Sensenova layer (physical blocks 0..3), checked against
//! the fork's per-token activation dumps. All scratch is device-local (VRAM bandwidth; the old "GTT is stale"
//! note was a misdiagnosed norm-shader race, LOG L-010).
//!
//! Fork semantics (`sensenova-loop.cpp`): `attn_post_norm = rms_norm(attn_residual, eps) * attn_post_norm.weight`,
//! `ffn_gate`/`ffn_up` are independent 12288-row projections, `ffn_swiglu = silu(gate) * up`,
//! `ffn_out = ffn_down @ swiglu`, `l_out = ffn_out + attn_residual` (cvec is absent).

use crate::gpu::{Arena, Gpu, Pipe, Place, Push, Rec, Slice};
use crate::matvec::MatVec;
use crate::weights::Weights;
use anyhow::Result;
use std::sync::Arc;

const EPS: f32 = 1e-6;
const DIM: usize = 4096;
const FFN: usize = 12288;

/// One token's intermediates in device-local host-visible memory; addresses go into Vulkan push constants.
pub(crate) struct Buf {
    pub(crate) norm_raw: Slice,
    pub(crate) norm: Slice,
    pub(crate) gate: Slice,
    pub(crate) up: Slice,
    pub(crate) swiglu: Slice,
    pub(crate) ffn_out: Slice,
    pub(crate) l_out: Slice,
}

impl Buf {
    fn alloc(g: &Gpu, arena: &mut Arena) -> Result<Buf> {
        let mut b = |n: usize| arena.alloc(g, n * 4);
        Ok(Buf {
            norm_raw: b(DIM)?,
            norm: b(DIM)?,
            gate: b(FFN)?,
            up: b(FFN)?,
            swiglu: b(FFN)?,
            ffn_out: b(DIM)?,
            l_out: b(DIM)?,
        })
    }
}

/// Record-only FFN half; the caller owns the command buffer and the submission (one CB can span many layers).
pub(crate) struct FfnHalf<'a> {
    g: &'a Gpu,
    mv: &'a MatVec<'a>,
    _arena: Arena,
    buf: Buf,
    norm_pipe: Arc<Pipe>,
    swiglu_pipe: Arc<Pipe>,
    add_pipe: Arc<Pipe>,
}

fn tref(w: &Weights, name: &str) -> crate::matvec::TensorRef {
    let t = w.get(name);
    crate::matvec::TensorRef {
        addr: t.addr,
        rows: *t.dims.last().expect("no dims"),
        cols: t.dims[0],
        row_bytes: t.bytes / *t.dims.last().expect("no dims"),
        ty: t.ty,
    }
}

impl<'a> FfnHalf<'a> {
    pub(crate) fn new(g: &'a Gpu, mv: &'a MatVec<'a>) -> Result<FfnHalf<'a>> {
        let mut arena = Arena::new(Place::Device, 0);
        let buf = Buf::alloc(g, &mut arena)?;
        Ok(FfnHalf {
            g,
            mv,
            _arena: arena,
            buf,
            norm_pipe: g.pipe("ffn_norm", &[])?,
            swiglu_pipe: g.pipe("ffn_swiglu", &[])?,
            add_pipe: g.pipe("gdn_add", &[])?,
        })
    }

    pub(crate) fn buf(&self) -> &Buf {
        &self.buf
    }

    /// Append this layer's FFN dispatches; `x` is the device address of one 4096-float attention residual.
    /// Returns `l_out` when `add_residual`, else the bare `ffn_out` (mHC uses the merge instead).
    pub(crate) fn record(&self, rec: &mut Rec, w: &Weights, layer: usize, x: u64, add_residual: bool) -> Result<u64> {
        let p = format!("blk.{}.", Weights::physical_block(layer));
        let wn = w.get(&format!("{p}post_attention_norm.weight"));
        let wg = tref(w, &format!("{p}ffn_gate.weight"));
        let wu = tref(w, &format!("{p}ffn_up.weight"));
        let wd = tref(w, &format!("{p}ffn_down.weight"));

        let np = Push::new().p(x).p(wn.addr).p(self.buf.norm.addr).p(self.buf.norm_raw.addr).f(EPS);
        rec.dispatch(self.g, &self.norm_pipe, &np, (1, 1, 1));
        self.mv.record(rec, &wg, self.buf.norm.addr, self.buf.gate.addr)?;
        self.mv.record(rec, &wu, self.buf.norm.addr, self.buf.up.addr)?;
        let sp = Push::new().p(self.buf.gate.addr).p(self.buf.up.addr).p(self.buf.swiglu.addr).u(FFN as u32);
        rec.dispatch(self.g, &self.swiglu_pipe, &sp, (FFN as u32 / 64, 1, 1));
        self.mv.record(rec, &wd, self.buf.swiglu.addr, self.buf.ffn_out.addr)?;
        if !add_residual {
            return Ok(self.buf.ffn_out.addr);
        }
        let ap = Push::new().p(self.buf.ffn_out.addr).p(x).p(self.buf.l_out.addr).u(DIM as u32);
        rec.dispatch(self.g, &self.add_pipe, &ap, (DIM as u32 / 64, 1, 1));
        Ok(self.buf.l_out.addr)
    }
}
