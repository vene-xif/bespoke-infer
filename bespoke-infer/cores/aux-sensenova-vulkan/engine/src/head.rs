//! Final RMSNorm (`output_norm.weight`) and LM head (`output.weight`, Q4_K) for one decoded token.
//! The norm reuses the audited `ffn_norm` shader with one workgroup per row (LOG L-010); the head is an
//! ordinary `MatVec` over 248320 rows. All scratch is device-local, host-visible, one CB per token.

use crate::gpu::{Arena, Gpu, Pipe, Place, Push, Rec, Slice};
use crate::matvec::MatVec;
use crate::weights::Weights;
use anyhow::Result;
use std::sync::Arc;

const DIM: usize = 4096;
const LOGITS: usize = 248320;
const EPS: f32 = 1e-6;

pub(crate) struct Head<'a> {
    g: &'a Gpu,
    mv: &'a MatVec<'a>,
    _arena: Arena,
    norm: Slice,
    raw: Slice,
    logits: Slice,
    norm_pipe: Arc<Pipe>,
}

impl<'a> Head<'a> {
    pub(crate) fn logits(&self) -> Slice {
        self.logits
    }

    pub(crate) fn new(g: &'a Gpu, mv: &'a MatVec<'a>) -> Result<Head<'a>> {
        let mut arena = Arena::new(Place::Device, 0);
        let norm = arena.alloc(g, DIM * 4)?;
        let raw = arena.alloc(g, DIM * 4)?;
        let logits = arena.alloc(g, LOGITS * 4)?;
        Ok(Head {
            g,
            mv,
            _arena: arena,
            norm,
            raw,
            logits,
            norm_pipe: g.pipe("ffn_norm", &[])?,
        })
    }

    pub(crate) fn norm(&self) -> Slice {
        self.norm
    }

    /// Append `result_norm` then `result_output`; returns the logits slice (valid after the fence).
    pub(crate) fn record(&self, rec: &mut Rec, w: &Weights, x: u64) -> Result<Slice> {
        let wn = w.get("output_norm.weight");
        let wt = w.get("output.weight");
        let rows = *wt.dims.last().expect("output.weight has no dims");
        let cols = wt.dims[0];
        let head = crate::matvec::TensorRef {
            addr: wt.addr,
            rows,
            cols,
            row_bytes: wt.bytes / rows,
            ty: wt.ty,
        };
        let np = Push::new().p(x).p(wn.addr).p(self.norm.addr).p(self.raw.addr).f(EPS);
        rec.dispatch(self.g, &self.norm_pipe, &np, (1, 1, 1));
        self.mv.record(rec, &head, self.norm.addr, self.logits.addr)?;
        Ok(self.logits)
    }
}
