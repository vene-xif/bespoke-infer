//! Full single-token forward pass of SenseNova-Loop-9B v3: embedding → 56 executions → head.
//!
//! Execution order comes from `refs/graph-names.md` and the fork's `sensenova-loop.cpp`: 0..3 plain, 4..27 mHC
//! (physical blocks 4..27), 28..51 mHC on the same physical blocks (reset both streams from execution 27's
//! stream a), 52..55 plain coda taking stream a of execution 51, then `output_norm` + `output.weight`.
//! Everything for one token is recorded into the caller's single command buffer.

use crate::gpu::{self, Gpu, Rec, Slice};
use crate::layer::Decoder;
use crate::head::Head;
use crate::matvec::MatVec;
use crate::pools::Pools;
use crate::weights::Weights;
use crate::prefill::Prefill;
use anyhow::{ensure, Result};
use bespoke_sdk_weights::gguf::GgmlType;
use bespoke_sdk_weights::gguf_dequant::dequant;

const DIM: usize = 4096;
const EXECUTIONS: usize = 56;
/// Sub-batch rows for `--prefill-all-logits` (must match `prefill::HEAD_SUB`).
pub const PREFILL_HEAD_SUB: usize = 32;

pub struct Model<'a> {
    g: &'a Gpu,
    w: &'a Weights,
    decoder: Decoder<'a>,
    prefill: Prefill<'a>,
    head: Head<'a>,
}

impl<'a> Model<'a> {
    pub fn new(g: &'a Gpu, w: &'a Weights, pools: &'a Pools, mv: &'a MatVec<'a>) -> Result<Model<'a>> {
        Ok(Model {
            g,
            w,
            decoder: Decoder::new(g, w, pools, mv, &[])?,
            prefill: Prefill::new(g, w, pools)?,
            head: Head::new(g, mv)?,
        })
    }

    /// Hang-probe debug map of all per-token scratch buffers.
    pub fn print_map(&self) {
        self.decoder.print_map();
    }

    /// Zero every KV slot and GDN state slot for a new sequence. One submission before the token loop.
    pub fn reset(&self) -> Result<()> {
        let all: Vec<usize> = (0..EXECUTIONS).collect();
        let mut rec = Rec::new(self.g, false)?;
        rec.begin(self.g, false)?;
        self.decoder.reset(&mut rec, &all)?;
        rec.end(self.g)?;
        let f = self.g.fence()?;
        gpu::submit(self.g, self.g.cq, rec.cb, f)?;
        gpu::wait(self.g, f, 0)?;
        unsafe { self.g.device.destroy_fence(f, None) };
        Ok(())
    }
    /// Record one token into `rec`; the caller submits and waits once. Returns the f32 logits slice.
    /// The Q8_0 embedding row is dequantized on the CPU and uploaded, exactly as in `layer-check --part chain`.
    /// W6.4 fix: submit and wait at every execution edge. A single 1,474-dispatch command buffer with real KV/GDN
    /// state intermittently wedged the compute ring past ~8.4k tokens; execution boundaries ran 8,601 clean tokens.
    pub fn forward_token(&self, rec: &mut Rec, token: usize, pos: usize) -> Result<Slice> {
        self.forward_token_range_bounded(rec, token, pos, 0, EXECUTIONS, true, |r, _exec| {
            r.end(self.g)?;
            let f = self.g.fence()?;
            gpu::submit(self.g, self.g.cq, r.cb, f)?;
            gpu::wait(self.g, f, 0)?;
            unsafe { self.g.device.destroy_fence(f, None) };
            let (n, last, marks) = (r.dispatches, r.last, std::mem::take(&mut r.phase_marks));
            r.begin(self.g, false)?;
            r.dispatches = n;
            r.last = last;
            r.phase_marks = marks;
            r.submitted_in_place = true;
            Ok(())
        })?;
        Ok(self.head.logits())
    }

    /// Hang-probe subset: record only executions `[from, to)` (and optionally the head) into `rec`, returning the
    /// last hidden address. Starting inside the mHC loop resets both streams from the embedding for that exec.
    pub fn forward_token_range(&self, rec: &mut Rec, token: usize, pos: usize, from: usize, to: usize, head: bool) -> Result<u64> {
        let (cur, _) = self.token_range(rec, token, pos, from, to, head)?;
        Ok(cur)
    }
    /// Hang-probe only: same subset, but call `boundary` after each execution so the caller can submit and wait
    /// at execution edges (56 submissions per token). Localizes a hang to one execution without changing the
    /// dispatch order inside it.
    pub fn forward_token_range_bounded<F>(
        &self,
        rec: &mut Rec,
        token: usize,
        pos: usize,
        from: usize,
        to: usize,
        head: bool,
        mut boundary: F,
    ) -> Result<u64>
    where
        F: FnMut(&mut Rec, usize) -> Result<()>,
    {
        ensure!(from <= to && to <= EXECUTIONS, "bad execution range {from}..{to}");
        let mut x = vec![0f32; DIM];
        dequant(GgmlType::Q8_0, self.w.embd_row(token)?, &mut x)?;
        self.decoder.embd.write(0, &x);

        let mut cur = self.decoder.embd.addr;
        for exec in from..to {
            rec.set_phase(exec);
            cur = if (4..52).contains(&exec) {
                let reset = if exec == 4 || exec == 28 || exec == from { Some(cur) } else { None };
                self.decoder.decode_mhc_layer(rec, exec, pos, reset)?
            } else {
                self.decoder.decode_layer(rec, exec, pos, cur)?
            };
            boundary(rec, exec)?;
        }
        if head {
            rec.set_phase(EXECUTIONS);
            self.head.record(rec, self.w, cur)?;
            boundary(rec, EXECUTIONS)?;
        }
        Ok(cur)
    }


    fn token_range(
        &self,
        rec: &mut Rec,
        token: usize,
        pos: usize,
        from: usize,
        to: usize,
        head: bool,
    ) -> Result<(u64, Option<Slice>)> {
        ensure!(from <= to && to <= EXECUTIONS, "bad execution range {from}..{to}");
        let mut x = vec![0f32; DIM];
        dequant(GgmlType::Q8_0, self.w.embd_row(token)?, &mut x)?;
        self.decoder.embd.write(0, &x);

        let mut cur = self.decoder.embd.addr;
        for exec in from..to {
            rec.set_phase(exec);
            cur = if (4..52).contains(&exec) {
                // Kind 1 at entries 4 and 28 resets both streams; a probe starting inside the loop also resets.
                let reset = if exec == 4 || exec == 28 || exec == from { Some(cur) } else { None };
                self.decoder.decode_mhc_layer(rec, exec, pos, reset)?
            } else {
                self.decoder.decode_layer(rec, exec, pos, cur)?
            };
        }
        if head {
            rec.set_phase(EXECUTIONS);
            Ok((cur, Some(self.head.record(rec, self.w, cur)?)))
        } else {
            Ok((cur, None))
        }
    }

    /// Batched prefill of `tokens` at `pos0`. All 56 executions run their T rows through GEMMs and the BATCH=1
    /// shaders, leaving KV/GDN/conv/mHC state identical to `tokens.len()` decode steps. `boundary` submits at
    /// every execution edge (W6.4); only the last row's logits are returned.
    pub fn prefill_chunk<F>(&self, rec: &mut Rec, tokens: &[u32], pos0: usize, mut boundary: F) -> Result<Slice>
    where
        F: FnMut(&mut Rec, usize) -> Result<()>,
    {
        ensure!(!tokens.is_empty(), "prefill: empty chunk");
        let t = tokens.len();
        let mut cur = self.prefill.embed(tokens)?;
        for exec in 0..EXECUTIONS {
            rec.set_phase(exec);
            cur = self.prefill.exec(rec, exec, pos0, t, cur)?;
            boundary(rec, exec)?;
        }
        rec.set_phase(EXECUTIONS);
        self.head.record(rec, self.w, cur + ((t - 1) * DIM * 4) as u64)?;
        boundary(rec, EXECUTIONS)?;
        Ok(self.head.logits())
    }

    /// Verification only: run the head for one row of a prefilled chunk; the caller submits and reads it.
    pub fn prefill_head_row(&self, rec: &mut Rec, hidden_base: u64, row: usize) -> Result<Slice> {
        rec.set_phase(EXECUTIONS);
        self.head.record(rec, self.w, hidden_base + (row * DIM * 4) as u64)
    }

    /// Base address of the `[T][4096]` hidden state after a prefill chunk.
    pub fn prefill_final_hidden(&self) -> u64 {
        self.prefill.final_hidden()
    }

    /// Batched head for `--prefill-all-logits`; the caller submits and reads `prefill_head_logits()`.
    pub fn prefill_head_batch(&self, rec: &mut Rec, hidden_base: u64, start: usize, n: usize) -> Result<()> {
        rec.set_phase(EXECUTIONS);
        self.prefill.head_batch(rec, hidden_base, start, n)
    }

    /// Staging slice for the batched head (`[32][248320]` f32).
    pub fn prefill_head_logits(&self) -> Slice {
        self.prefill.head_logits()
    }
}
