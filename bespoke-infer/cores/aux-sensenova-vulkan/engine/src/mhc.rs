//! SenseNova mHC route / merge for single-token decode of the loop layers. The fork routes a pair of streams
//! through an F32 projection + Sinkhorn 2x2, runs the sublayer on the pre-weighted branch, then merges the
//! sublayer output back into both streams. There is no sublayer residual add inside mHC layers: the merge is it.
//!
//! Router inputs are the two current streams (not a normed hidden state): RMS over both concatenated streams,
//! `w` = [8, 8192] with each row `[4096 weights for a][4096 weights for b]`. Packed output is `[4096 branch,
//! post0, post1, m00, m01, m10, m11]`. Twenty log-space Sinkhorn passes alternate rows then columns.
//! Kind 1 (executions 4 and 28) sets both streams to the incoming hidden state; kind 4 carries them forward.

use crate::gpu::{Gpu, Pipe, Push, Rec, Slice};
use crate::weights::Weights;
use anyhow::Result;
use std::sync::Arc;

pub(crate) const DIM: usize = 4096;
pub(crate) const MERGED: usize = 2 * DIM;

pub(crate) struct Mhc<'a> {
    g: &'a Gpu,
    route: Arc<Pipe>,
    merge: Arc<Pipe>,
    leave: Arc<Pipe>,
}

impl<'a> Mhc<'a> {
    pub(crate) fn new(g: &'a Gpu) -> Result<Mhc<'a>> {
        Ok(Mhc {
            g,
            route: g.pipe("mhc_route", &[])?,
            merge: g.pipe("mhc_merge", &[])?,
            leave: g.pipe("mhc_leave", &[])?,
        })
    }

    /// Append one route. `a` and `b` are device addresses of two 4096-float streams; `packed` is a 4102-float
    /// destination. Weights are `blk.N.mhc_{attn,ffn}.{weight,bias}` (F32, 8192x8 and 8).
    pub(crate) fn route(&self, rec: &mut Rec, w: &Weights, layer: usize, which: &str, a: u64, b: u64, packed: &Slice) -> Result<()> {
        let p = format!("blk.{}.mhc_{}.", Weights::physical_block(layer), which);
        let weight = w.get(&format!("{p}weight"));
        let bias = w.get(&format!("{p}bias"));
        let push = Push::new().p(a).p(b).p(weight.addr).p(bias.addr).p(packed.addr);
        rec.dispatch(self.g, &self.route, &push, (1, 1, 1));
        Ok(())
    }

    /// Append one merge: both updated streams go to `out` (8192 floats, a then b).
    pub(crate) fn merge(&self, rec: &mut Rec, a: u64, b: u64, x: u64, packed: &Slice, out: &Slice) -> Result<()> {
        let push = Push::new().p(a).p(b).p(x).p(packed.addr).p(out.addr);
        rec.dispatch(self.g, &self.merge, &push, ((DIM / 64) as u32, 1, 1));
        Ok(())
    }

    /// Kind 2: the residual leaving the loop is the mean of both streams.
    pub(crate) fn leave(&self, rec: &mut Rec, a: u64, b: u64, dst: &Slice) -> Result<()> {
        let push = Push::new().p(a).p(b).p(dst.addr);
        rec.dispatch(self.g, &self.leave, &push, ((DIM / 64) as u32, 1, 1));
        Ok(())
    }
}
