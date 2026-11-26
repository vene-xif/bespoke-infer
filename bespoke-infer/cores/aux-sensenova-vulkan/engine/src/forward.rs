//! Decode CLI: one token at a time through all 56 executions and the head, writing f32 logits
//! `[positions][248320]` in the same layout as `refs/ref/*.f32`, with one command buffer per token.

use crate::gpu::{self, Gpu, Instance, Rec};
use crate::progress::Progress;
use crate::matvec::MatVec;
use crate::model::Model;
use crate::pools::Pools;
use crate::weights::Weights;
use anyhow::{ensure, Result};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

const LOGITS: usize = 248320;

pub fn run(device: &str, model: &Path, tokens: &Path, out: &Path, keep_last: Option<usize>, progress: Option<&Path>) -> Result<()> {
    let bytes = std::fs::read(tokens)?;
    ensure!(!bytes.is_empty() && bytes.len() % 4 == 0, "tokens file must contain u32 LE values");
    let ts: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    let t0 = Instant::now();
    let inst = Instance::new()?;
    let g = Gpu::open(&inst, device, 0)?;
    eprintln!("forward --device {} --model {} --tokens {} ({} tokens) on {}", device, model.display(), tokens.display(), ts.len(), g.name);
    let w = Weights::load(&g, model)?;
    let pools = Pools::alloc(&g, &w, ts.len() as u32, 1)?;
    let mv = MatVec::new(&g)?;
    let m = Model::new(&g, &w, &pools, &mv)?;
    m.reset()?;
    eprintln!("setup: {:.1}s", t0.elapsed().as_secs_f64());
    let mut progress = Progress::open(progress)?;

    let n_out = keep_last.unwrap_or(ts.len()).min(ts.len());
    let mut ring = vec![0f32; n_out * LOGITS];
    let mut ms = Vec::with_capacity(ts.len());
    for (pos, &tok) in ts.iter().enumerate() {
        let token_t = Instant::now();
        let mut rec = Rec::new(&g, false)?;
        rec.begin(&g, false)?;
        let logits = m.forward_token(&mut rec, tok as usize, pos)?;
        rec.end(&g)?;
        progress.begin(pos, tok as usize, t0.elapsed().as_secs_f64(), rec.dispatches, rec.last)?;
        let elapsed_ms = if rec.submitted_in_place {
            token_t.elapsed().as_secs_f64() * 1e3
        } else {
            let gpu_t = Instant::now();
            let fence = g.fence()?;
            gpu::submit(&g, g.cq, rec.cb, fence)?;
            gpu::wait(&g, fence, 0)?;
            unsafe { g.device.destroy_fence(fence, None) };
            gpu_t.elapsed().as_secs_f64() * 1e3
        };
        progress.done(pos, tok as usize, t0.elapsed().as_secs_f64(), elapsed_ms, rec.dispatches, rec.last)?;
        ms.push(elapsed_ms);

        // SAFETY: `logits` is a host-mapped f32 array of LOGITS elements, written by the submitted CB.
        let row = logits.read::<f32>(0, LOGITS);
        let dst = pos % n_out;
        ring[dst * LOGITS..(dst + 1) * LOGITS].copy_from_slice(&row);
    }

    let mut file = BufWriter::new(File::create(out)?);
    let first = ts.len() - n_out;
    for i in 0..n_out {
        let src = (first + i) % n_out;
        // SAFETY: f32 is a 4-byte POD; little-endian on every machine this engine targets.
        let bytes = unsafe {
            std::slice::from_raw_parts(ring[src * LOGITS..].as_ptr() as *const u8, LOGITS * 4)
        };
        file.write_all(bytes)?;
    }
    file.flush()?;

    ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = ms[ms.len() / 2];
    let mean = ms.iter().sum::<f64>() / ms.len() as f64;
    eprintln!(
        "forward: {} tokens, {} logit rows written to {}, ms/token median {:.2}, mean {:.2}, min {:.2}, max {:.2}",
        ts.len(), n_out, out.display(), median, mean, ms[0], ms[ms.len() - 1]
    );
    println!("ms/token median {median:.2}");
    Ok(())
}
