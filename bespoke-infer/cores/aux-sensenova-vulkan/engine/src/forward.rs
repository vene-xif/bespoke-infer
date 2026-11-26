//! Decode CLI: one token at a time through all 56 executions and the head, writing f32 logits
//! `[positions][248320]` in the same layout as `refs/ref/*.f32`, with one command buffer per token.
//! With `--prefill-chunk T > 0`, prompt tokens are processed in T-token batches instead; the decode path is
//! untouched and remains the default (T=0). `--prefill-all-logits` runs the head for every row (slow, for the
//! equivalence gate only).
use crate::model::{Model, PREFILL_HEAD_SUB};
use crate::gpu::{self, Gpu, Instance, Rec};
use crate::progress::Progress;
use crate::matvec::MatVec;
use crate::pools::Pools;
use crate::weights::Weights;
use anyhow::{ensure, Result};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

const LOGITS: usize = 248320;

/// Submit `rec` at an execution edge and wait, preserving dispatch counters and phase marks (W6.4).
fn edge(g: &Gpu, rec: &mut Rec) -> Result<()> {
    rec.end(g)?;
    let f = g.fence()?;
    gpu::submit(g, g.cq, rec.cb, f)?;
    gpu::wait(g, f, 0)?;
    unsafe { g.device.destroy_fence(f, None) };
    let (n, last, marks) = (rec.dispatches, rec.last, std::mem::take(&mut rec.phase_marks));
    rec.begin(g, false)?;
    rec.dispatches = n;
    rec.last = last;
    rec.phase_marks = marks;
    rec.submitted_in_place = true;
    Ok(())
}

pub fn run(
    device: &str,
    model: &Path,
    tokens: &Path,
    out: &Path,
    keep_last: Option<usize>,
    progress: Option<&Path>,
    prefill_chunk: usize,
    prefill_all_logits: bool,
) -> Result<()> {
    ensure!(!prefill_all_logits || prefill_chunk > 0, "--prefill-all-logits needs --prefill-chunk > 0");
    let bytes = std::fs::read(tokens)?;
    ensure!(!bytes.is_empty() && bytes.len() % 4 == 0, "tokens file must contain u32 LE values");
    let ts: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    let t0 = Instant::now();
    let inst = Instance::new()?;
    let g = Gpu::open(&inst, device, 0)?;
    eprintln!("forward --device {} --model {} --tokens {} ({} tokens) on {} (chunk {}{})", device, model.display(), tokens.display(), ts.len(), g.name, prefill_chunk, if prefill_all_logits { ", all logits" } else { "" });
    let w = Weights::load(&g, model)?;
    let pools = Pools::alloc(&g, &w, ts.len() as u32, prefill_chunk.max(1) as u32)?;
    let mv = MatVec::new(&g)?;
    let m = Model::new(&g, &w, &pools, &mv)?;
    m.reset()?;
    eprintln!("setup: {:.1}s", t0.elapsed().as_secs_f64());
    let mut progress = Progress::open(progress)?;

    let n_out = keep_last.unwrap_or(ts.len()).min(ts.len());
    let first = ts.len() - n_out;
    let mut ring = vec![0f32; n_out * LOGITS];
    let mut ms = Vec::new();
    let mut prefill_tokens = 0usize;

    if prefill_chunk == 0 {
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
    } else {
        let mut pos0 = 0usize;
        while pos0 < ts.len() {
            let t = prefill_chunk.min(ts.len() - pos0);
            let chunk_t = Instant::now();
            let mut rec = Rec::new(&g, false)?;
            rec.begin(&g, false)?;
            progress.begin(pos0, ts[pos0] as usize, t0.elapsed().as_secs_f64(), 0, None)?;
            let logits = m.prefill_chunk(&mut rec, &ts[pos0..pos0 + t], pos0, |r, _| edge(&g, r))?;
            let elapsed_ms = chunk_t.elapsed().as_secs_f64() * 1e3;
            let hidden = m.prefill_final_hidden();

            if prefill_all_logits {
                // Batched head: output_norm + output.weight GEMM over HEAD_SUB rows per submission.
                let mut r0 = 0usize;
                while r0 < t {
                    let n = PREFILL_HEAD_SUB.min(t - r0);
                    let mut hr = Rec::new(&g, false)?;
                    hr.begin(&g, false)?;
                    m.prefill_head_batch(&mut hr, hidden, r0, n)?;
                    hr.end(&g)?;
                    let f = g.fence()?;
                    gpu::submit(&g, g.cq, hr.cb, f)?;
                    gpu::wait(&g, f, 0)?;
                    unsafe { g.device.destroy_fence(f, None) };
                    let staged = m.prefill_head_logits();
                    for j in 0..n {
                        let pos = pos0 + r0 + j;
                        if pos >= first {
                            ring[(pos % n_out) * LOGITS..((pos % n_out) + 1) * LOGITS]
                                .copy_from_slice(&staged.read::<f32>(j * LOGITS, LOGITS));
                        }
                    }
                    r0 += n;
                }
            } else {
                let pos = pos0 + t - 1;
                if pos >= first {
                    ring[(pos % n_out) * LOGITS..((pos % n_out) + 1) * LOGITS]
                        .copy_from_slice(&logits.read::<f32>(0, LOGITS));
                }
            }
            progress.done(pos0, ts[pos0] as usize, t0.elapsed().as_secs_f64(), elapsed_ms, rec.dispatches, rec.last)?;
            eprintln!("prefill chunk [{pos0},{}): {t} tokens, {elapsed_ms:.2} ms, {:.2} tok/s", pos0 + t, t as f64 / (elapsed_ms / 1000.0));
            ms.push(elapsed_ms);
            prefill_tokens += t;
            pos0 += t;
        }
    }

    let mut file = BufWriter::new(File::create(out)?);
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
    if prefill_chunk == 0 {
        eprintln!(
            "forward: {} tokens, {} logit rows written to {}, ms/token median {:.2}, mean {:.2}, min {:.2}, max {:.2}",
            ts.len(), n_out, out.display(), median, mean, ms[0], ms[ms.len() - 1]
        );
        println!("ms/token median {median:.2}");
    } else {
        let secs = ms.iter().sum::<f64>() / 1000.0;
        let tps = prefill_tokens as f64 / secs;
        eprintln!(
            "prefill: {} tokens (chunk {}) in {:.2}s = {:.2} tok/s; {:.2} ms/chunk median, {:.2} mean; {} logit rows written to {}",
            prefill_tokens, prefill_chunk, secs, tps, median, mean, n_out, out.display()
        );
        println!("{tps:.2}");
    }
    Ok(())
}
