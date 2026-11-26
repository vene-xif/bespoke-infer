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
use anyhow::Result;
use bespoke_sdk_weights::gguf::GgmlType;
use bespoke_sdk_weights::gguf_dequant::dequant;

const DIM: usize = 4096;
const EXECUTIONS: usize = 56;

pub struct Model<'a> {
    g: &'a Gpu,
    w: &'a Weights,
    decoder: Decoder<'a>,
    head: Head<'a>,
}

impl<'a> Model<'a> {
    pub fn new(g: &'a Gpu, w: &'a Weights, pools: &'a Pools, mv: &'a MatVec<'a>) -> Result<Model<'a>> {
        Ok(Model {
            g,
            w,
            decoder: Decoder::new(g, w, pools, mv, &[])?,
            head: Head::new(g, mv)?,
        })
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
    pub fn forward_token(&self, rec: &mut Rec, token: usize, pos: usize) -> Result<Slice> {
        let mut x = vec![0f32; DIM];
        dequant(GgmlType::Q8_0, self.w.embd_row(token)?, &mut x)?;
        self.decoder.embd.write(0, &x);

        let mut cur = self.decoder.embd.addr;
        for exec in 0..EXECUTIONS {
            cur = if (4..52).contains(&exec) {
                // Kind 1 at entries 4 and 28 resets both streams; kind 4 carries our own streams.
                let reset = if exec == 4 || exec == 28 { Some(cur) } else { None };
                self.decoder.decode_mhc_layer(rec, exec, pos, reset)?
            } else {
                self.decoder.decode_layer(rec, exec, pos, cur)?
            };
        }
        // Executions 52..55 are plain and consume stream a of 51 (`cur`).
        self.head.record(rec, self.w, cur)
    }
}
