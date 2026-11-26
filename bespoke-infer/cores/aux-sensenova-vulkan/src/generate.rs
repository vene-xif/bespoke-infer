//! Real text generation through our own forward pass: tokenize a rendered prompt with the SDK tokenizer,
//! decode one token at a time with `Model::forward_token`, sample with the SDK sampler, detokenize and write
//! the raw generated text. No server, no fork code. With `--prefill-chunk T > 0`, the prompt is processed in
//! T-token batches first (`Model::prefill_chunk`) and only generated tokens use the decode path.

use anyhow::{ensure, Context, Result};
use bespoke_aux_sensenova::gpu::{self, Gpu, Instance, Rec};
use bespoke_aux_sensenova::model::Model;
use bespoke_aux_sensenova::pools::Pools;
use bespoke_aux_sensenova::weights::Weights;
use bespoke_aux_sensenova::progress::Progress;
use bespoke_sdk_sample::{sample, SamplerParams};
use bespoke_sdk_tokenize::Tokenizer;
use std::path::Path;
use std::time::Instant;

/// Submit an execution-edge command buffer and wait (W6.4), keeping the recorder usable.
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

#[allow(clippy::too_many_arguments)]
pub fn run(
    device: &str,
    model: &Path,
    prompt_file: &Path,
    tokens: Option<&Path>,
    ctx: Option<usize>,
    tokenizer_dir: Option<&Path>,
    max_tokens: usize,
    temp: f32,
    top_p: f32,
    seed: u64,
    out: &Path,
    progress: Option<&Path>,
    prefill_chunk: usize,
) -> Result<()> {
    ensure!(max_tokens > 0, "generate: --max-tokens must be positive");
    ensure!((0.0..=1.0).contains(&top_p), "generate: --top-p must be in [0, 1]");
    ensure!(temp >= 0.0, "generate: --temp must be non-negative");

    let dir = match tokenizer_dir {
        Some(d) => d.to_path_buf(),
        None => model.parent().context("generate: --model has no parent directory")?.to_path_buf(),
    };
    let tok = Tokenizer::open(&dir).with_context(|| format!("generate: tokenizer in {}", dir.display()))?;
    let prompt_ids = match tokens {
        Some(path) => {
            let bytes = std::fs::read(path).with_context(|| format!("generate: {}", path.display()))?;
            ensure!(!bytes.is_empty() && bytes.len() % 4 == 0, "generate: {} must contain u32 LE values", path.display());
            bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect::<Vec<_>>()
        }
        None => {
            let prompt = std::fs::read_to_string(prompt_file)
                .with_context(|| format!("generate: {}", prompt_file.display()))?;
            tok.encode(&prompt)?
        }
    };
    ensure!(!prompt_ids.is_empty(), "generate: empty prompt");
    let stop = tok.token_id("<|im_end|>").context("generate: no <|im_end|> in the tokenizer")?;

    let t0 = Instant::now();
    let inst = Instance::new()?;
    let g = Gpu::open(&inst, device, 0)?;
    let pool_ctx = ctx.unwrap_or(prompt_ids.len() + max_tokens);
    ensure!(pool_ctx >= prompt_ids.len() + max_tokens, "generate: --ctx {pool_ctx} shorter than prompt + max tokens");
    eprintln!(
        "generate --device {} --model {} --prompt-file {} --tokens {} --ctx {} --max-tokens {} --temp {} --top-p {} --seed {} --prefill-chunk {}",
        device,
        model.display(),
        prompt_file.display(),
        tokens.map(|p| p.display().to_string()).unwrap_or_else(|| "none".into()),
        pool_ctx,
        max_tokens,
        temp,
        top_p,
        seed,
        prefill_chunk
    );
    let w = Weights::load(&g, model)?;
    let pools = Pools::alloc(&g, &w, pool_ctx as u32, prefill_chunk.max(1) as u32)?;
    if let Some((used, budget)) = g.vram_budget() {
        eprintln!(
            "VK_EXT_memory_budget after pools: used {} bytes, driver budget {} bytes, heap free {} bytes / budget free {} bytes",
            used, budget, g.vram_total().saturating_sub(used), budget.saturating_sub(used)
        );
    }
    let mv = bespoke_aux_sensenova::matvec::MatVec::new(&g)?;
    let m = Model::new(&g, &w, &pools, &mv)?;
    m.reset()?;
    eprintln!("setup: {:.1}s, {} prompt tokens", t0.elapsed().as_secs_f64(), prompt_ids.len());
    let mut progress = Progress::open(progress)?;
    let mut params = SamplerParams {
        temperature: temp,
        top_k: 0,
        top_p,
        ..SamplerParams::default()
    };
    params.seed = seed;
    let mut history = prompt_ids.clone();
    let mut generated: Vec<u32> = Vec::with_capacity(max_tokens);
    let mut decode_start = None;
    let prompt_len = prompt_ids.len();

    let prefill_start = Instant::now();
    if prefill_chunk > 0 {
        let mut p = 0usize;
        while p < prompt_len {
            let t = prefill_chunk.min(prompt_len - p);
            let chunk_t = Instant::now();
            let mut rec = Rec::new(&g, false)?;
            rec.begin(&g, false)?;
            progress.begin(p, prompt_ids[p] as usize, t0.elapsed().as_secs_f64(), 0, None)?;
            let logits = m.prefill_chunk(&mut rec, &prompt_ids[p..p + t], p, |r, _| edge(&g, r))?;
            let chunk_ms = chunk_t.elapsed().as_secs_f64() * 1e3;
            if p + t == prompt_len {
                decode_start = Some(Instant::now());
                // Logits for the last prompt position (decode path samples at pos = prompt_len - 1).
                let row = logits.read::<f32>(0, 248320);
                let next = sample(&row, &params, &prompt_ids, (prompt_len - 1) as u64);
                if next != stop {
                    generated.push(next);
                    history.push(next);
                }
            }
            progress.done(p, prompt_ids[p] as usize, t0.elapsed().as_secs_f64(), chunk_ms, rec.dispatches, rec.last)?;
            eprintln!("prefill chunk [{p},{}): {t} tokens, {chunk_ms:.2} ms, {:.2} tok/s", p + t, t as f64 / (chunk_ms / 1000.0));
            p += t;
        }
    }
    let prefill_secs = if prefill_chunk > 0 { prefill_start.elapsed().as_secs_f64() } else { 0.0 };

    let from = if prefill_chunk > 0 { prompt_len } else { 0 };
    for pos in from..prompt_len + max_tokens {
        if generated.len() >= max_tokens {
            break;
        }
        if pos % 512 == 0 {
            eprintln!("  pos {pos}");
        }
        if decode_start.is_none() && (prefill_chunk > 0 || pos + 1 >= prompt_len) {
            decode_start = Some(Instant::now());
        }
        let token_t = Instant::now();
        let mut rec = Rec::new(&g, false)?;
        rec.begin(&g, false)?;
        let logits = m.forward_token(&mut rec, history[pos] as usize, pos)?;
        rec.end(&g)?;
        progress.begin(pos, history[pos] as usize, t0.elapsed().as_secs_f64(), rec.dispatches, rec.last)?;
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
        progress.done(
            pos,
            history[pos] as usize,
            t0.elapsed().as_secs_f64(),
            elapsed_ms,
            rec.dispatches,
            rec.last,
        )?;
        if prefill_chunk == 0 && pos + 1 < prompt_len {
            continue;
        }
        let row = logits.read::<f32>(0, 248320);
        let next = sample(&row, &params, &prompt_ids, pos as u64);
        if next == stop {
            break;
        }
        generated.push(next);
        history.push(next);
    }

    let text = tok.decode(&generated)?;
    std::fs::write(out, text.as_bytes()).with_context(|| format!("generate: {}", out.display()))?;
    let secs = decode_start.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0);
    let tps = if secs > 0.0 { generated.len() as f64 / secs } else { 0.0 };
    eprintln!(
        "generate: {} tokens in {:.2}s = {:.2} tok/s (prompt {} tokens, prefill chunk {}), wrote {}",
        generated.len(),
        secs,
        tps,
        prompt_len,
        prefill_chunk,
        out.display()
    );
    if prefill_chunk > 0 {
        eprintln!(
            "prefill: {} tokens in {:.2}s = {:.2} tok/s (chunk {})",
            prompt_len, prefill_secs, prompt_len as f64 / prefill_secs.max(1e-9), prefill_chunk
        );
    }
    if let Some((used, budget)) = g.vram_budget() {
        eprintln!(
            "VK_EXT_memory_budget after generation: used {} bytes, driver budget {} bytes, heap free {} bytes / budget free {} bytes",
            used, budget, g.vram_total().saturating_sub(used), budget.saturating_sub(used)
        );
    }
    println!("{tps:.2}");
    Ok(())
}
