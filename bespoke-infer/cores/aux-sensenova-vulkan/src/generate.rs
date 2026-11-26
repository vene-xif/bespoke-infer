//! Real text generation through our own forward pass: tokenize a rendered prompt with the SDK tokenizer,
//! decode one token at a time with `Model::forward_token`, sample with the SDK sampler, detokenize and write
//! the raw generated text. No server, no fork code.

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

pub fn run(
    device: &str,
    model: &Path,
    prompt_file: &Path,
    tokenizer_dir: Option<&Path>,
    max_tokens: usize,
    temp: f32,
    top_p: f32,
    seed: u64,
    out: &Path,
    progress: Option<&Path>,
) -> Result<()> {
    ensure!(max_tokens > 0, "generate: --max-tokens must be positive");
    ensure!((0.0..=1.0).contains(&top_p), "generate: --top-p must be in [0, 1]");
    ensure!(temp >= 0.0, "generate: --temp must be non-negative");

    let dir = match tokenizer_dir {
        Some(d) => d.to_path_buf(),
        None => model.parent().context("generate: --model has no parent directory")?.to_path_buf(),
    };
    let tok = Tokenizer::open(&dir).with_context(|| format!("generate: tokenizer in {}", dir.display()))?;
    let prompt = std::fs::read_to_string(prompt_file)
        .with_context(|| format!("generate: {}", prompt_file.display()))?;
    let prompt_ids = tok.encode(&prompt)?;
    ensure!(!prompt_ids.is_empty(), "generate: empty prompt");
    let stop = tok.token_id("<|im_end|>").context("generate: no <|im_end|> in the tokenizer")?;

    let t0 = Instant::now();
    let inst = Instance::new()?;
    let g = Gpu::open(&inst, device, 0)?;
    eprintln!(
        "generate --device {} --model {} --prompt-file {} --max-tokens {} --temp {} --top-p {} --seed {}",
        device,
        model.display(),
        prompt_file.display(),
        max_tokens,
        temp,
        top_p,
        seed
    );
    let w = Weights::load(&g, model)?;
    let pools = Pools::alloc(&g, &w, (prompt_ids.len() + max_tokens) as u32, 1)?;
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

    let progress_every = 512usize;
    for pos in 0..prompt_ids.len() + max_tokens {
        if pos % progress_every == 0 {
            eprintln!("  pos {pos}");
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

        if pos + 1 < prompt_ids.len() {
            continue;
        }
        if decode_start.is_none() {
            decode_start = Some(Instant::now());
        }
        // SAFETY: the logits slice is a host-mapped f32 array written by the submitted CB.
        let row = logits.read::<f32>(0, 248320);
        let next = sample(&row, &params, &prompt_ids, pos as u64);
        if next == stop {
            break;
        }
        generated.push(next);
        history.push(next);
        if generated.len() >= max_tokens {
            break;
        }
    }

    let text = tok.decode(&generated)?;
    std::fs::write(out, text.as_bytes()).with_context(|| format!("generate: {}", out.display()))?;
    let secs = decode_start.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0);
    let tps = if secs > 0.0 { generated.len() as f64 / secs } else { 0.0 };
    eprintln!(
        "generate: {} tokens in {:.2}s = {:.2} tok/s (prompt {} tokens), wrote {}",
        generated.len(),
        secs,
        tps,
        prompt_ids.len(),
        out.display()
    );
    println!("{tps:.2}");
    Ok(())
}
