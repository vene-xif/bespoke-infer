//! vene-ling32-cuda: the Ling-3.2-air core on VENE (bespoke-infer/cores/vene-ling32-cuda/plans/ling32-core.md).
//!
//!   vene-ling32-cuda logits --ids IDS.txt --out OUT.f32
//!       full-vocabulary logits (f32 [n][vocab], little-endian) for every position of a token sequence (whitespace-
//!       separated ids), for KL checks against the quant kit's harness on the same GGUF.
//!   vene-ling32-cuda serve --addr HOST:PORT --name NAME [--max-ctx N]
//!       the core behind bespoke-shell (configs/shell-vene-ling32.toml).
//!   vene-ling32-cuda gen --prompt TEXT [--n N] [--raw]
//!       greedy tokens after a prompt (rendered with the chat template unless --raw).

use anyhow::{Context, Result};
use bespoke_ling32_cuda::model::{Model, Options};
use clap::{Parser, Subcommand};
use std::io::Write;
use std::path::PathBuf;

#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(clap::Args, Clone)]
struct ModelArgs {
    #[arg(long, default_value = "/mnt/barbara/bespoke/models/Ling-3.2-air-Q4_K_M/Ling-3.2-air-Q4_K_M.gguf")]
    gguf: PathBuf,
    #[arg(long, default_value_t = 8192)]
    max_ctx: usize,
    /// routing counts (u32 [layers][experts]) choosing the VRAM-resident experts
    #[arg(long, default_value = "/mnt/chonker/bespoke-data/quant/ling32/calib/profile-calib.u32")]
    profile: Option<PathBuf>,
    /// MB of VRAM left free after placing experts
    #[arg(long, default_value_t = 1536)]
    reserve_mb: usize,
}

struct LingBackend {
    m: Model,
}

impl bespoke_serve::Backend for LingBackend {
    fn reset(&mut self) -> Result<()> {
        self.m.reset()
    }
    fn step(&mut self, token: u32) -> Result<Vec<f32>> {
        self.m.forward(&[token], 1)
    }
    fn tokens(&self) -> &[u32] {
        &self.m.tokens
    }
    fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        anyhow::ensure!(!tokens.is_empty(), "empty prefill");
        self.m.forward(tokens, 1)
    }
    fn snapshot(&mut self) -> Result<()> {
        self.m.snapshot()
    }
    fn checkpoints(&self) -> Vec<usize> {
        self.m.checkpoints()
    }
    fn checkpoint_bytes(&mut self, pos: usize) -> Option<usize> {
        Some(self.m.state_bytes(pos))
    }
    fn export_checkpoint(&mut self, pos: usize) -> Result<Option<Vec<u8>>> {
        Ok(Some(self.m.export_state(pos)?))
    }
    fn import_checkpoint(&mut self, tokens: &[u32], data: &[u8]) -> Result<()> {
        self.m.import_state(tokens, data)
    }
    /// Back to the latest checkpoint inside the common prefix with `prompt` (KDA state copied back), else a reset.
    fn restore(&mut self, prompt: &[u32], max_pos: usize) -> Result<usize> {
        let best = self.m.checkpoints().into_iter()
            .filter(|&p| p <= max_pos && p <= prompt.len() && self.m.tokens.len() >= p && self.m.tokens[..p] == prompt[..p])
            .max();
        if let Some(p) = best {
            self.m.restore_to(p)?;
            return Ok(p);
        }
        self.m.reset()?;
        Ok(0)
    }
}

impl ModelArgs {
    fn load(&self) -> Result<Model> {
        Model::load(&Options { gguf: self.gguf.clone(), max_ctx: self.max_ctx, profile: self.profile.clone().filter(|p| !p.as_os_str().is_empty()), reserve: self.reserve_mb << 20 })
    }
    fn dir(&self) -> PathBuf {
        self.gguf.parent().map(|p| p.to_path_buf()).unwrap_or_default()
    }
}

#[derive(Subcommand)]
enum Cmd {
    Serve {
        #[command(flatten)]
        m: ModelArgs,
        #[arg(long, default_value = "127.0.0.1:8097")]
        addr: String,
        #[arg(long, default_value = "ling-3.2-air")]
        name: String,
        #[arg(long, default_value_t = 65536)]
        max_tokens: usize,
    },
    Logits {
        #[command(flatten)]
        m: ModelArgs,
        #[arg(long)]
        ids: PathBuf,
        #[arg(long)]
        out: PathBuf,
        /// feed one token per forward (the decode path) after the first `--prompt` tokens
        #[arg(long)]
        step: bool,
        /// with --step: tokens prefilled in one call first
        #[arg(long, default_value_t = 1)]
        prompt: usize,
        /// write only the last N rows' logits (0: all)
        #[arg(long, default_value_t = 0)]
        last: usize,
    },
    /// Prefill speed: the ids (whitespace-separated) as one prompt, last-row logits only; repeated `reps` times (reset
    /// between runs).
    Prefill {
        #[command(flatten)]
        m: ModelArgs,
        #[arg(long)]
        ids: PathBuf,
        #[arg(long, default_value_t = 2)]
        reps: usize,
    },
    Gen {
        #[command(flatten)]
        m: ModelArgs,
        #[arg(long)]
        prompt: String,
        #[arg(long, default_value_t = 64)]
        n: usize,
        #[arg(long)]
        raw: bool,
        /// thinking on (the template's enable_thinking)
        #[arg(long)]
        think: bool,
    },
}

fn argmax(v: &[f32]) -> u32 {
    let mut b = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[b] {
            b = i;
        }
    }
    b as u32
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Serve { m, addr, name, max_tokens } => {
            let info = bespoke_serve::contract::CoreInfo {
                name,
                model_dir: m.dir(),
                ctx: m.max_ctx,
                max_tokens,
                default_thinking: true,
                features: serde_json::json!({"tools": true, "thinking": true, "streaming": true, "logprobs": true, "speculation": false,
                                             "tokenize": true, "raw_completion": true, "vision": false}),
                extra: serde_json::json!({"core": "vene-ling32-cuda", "machine": "vene", "quant": "Ling-3.2-air Q4_K_M (bespoke quantkit, BF16 embedding)"}),
            };
            bespoke_serve::contract::run(&addr, info, move |jrx, _progress, ready| {
                let model = m.load()?;
                let mut backend = LingBackend { m: model };
                ready();
                bespoke_serve::server::worker_loop(&mut backend, jrx);
                Ok(())
            })?;
        }
        Cmd::Logits { m, ids, out, step, prompt, last } => {
            let ids: Vec<u32> = std::fs::read_to_string(&ids)?.split_whitespace().map(|s| s.parse()).collect::<Result<_, _>>()?;
            let mut model = m.load()?;
            let t0 = std::time::Instant::now();
            let n = ids.len();
            let keep = if last == 0 { n } else { last.min(n) };
            let v = model.g.vocab;
            let lg = if step {
                let p = prompt.clamp(1, n);
                let first = model.forward(&ids[..p], p.min(keep))?;
                let mut lg = first;
                for (i, &t) in ids[p..].iter().enumerate() {
                    let row = model.forward(&[t], 1)?;
                    if p + i + 1 > n - keep {
                        lg.extend(row);
                    }
                }
                let excess = lg.len() / v - keep;
                lg.drain(..excess * v);
                let cs = model.cache_stats()?;
                eprintln!("expert picks {} missed {} (hit {:.3})", cs[0], cs[3], 1.0 - cs[3] as f64 / cs[0].max(1) as f64);
                lg
            } else {
                model.forward(&ids, keep)?
            };
            eprintln!("{} tokens in {:.2} s", ids.len(), t0.elapsed().as_secs_f64());
            let mut f = std::io::BufWriter::new(std::fs::File::create(&out)?);
            for x in &lg {
                f.write_all(&x.to_le_bytes())?;
            }
        }
        Cmd::Prefill { m, ids, reps } => {
            let ids: Vec<u32> = std::fs::read_to_string(&ids)?.split_whitespace().map(|s| s.parse()).collect::<Result<_, _>>()?;
            let mut model = m.load()?;
            for r in 0..reps {
                model.reset()?;
                let t0 = std::time::Instant::now();
                let lg = model.forward(&ids, 1)?;
                let dt = t0.elapsed().as_secs_f64();
                let mut ix: Vec<usize> = (0..lg.len()).collect();
                ix.sort_by(|&a, &b| lg[b].partial_cmp(&lg[a]).unwrap());
                eprintln!("rep {r}: {} tokens in {:.2} s = {:.0} tok/s (top-1 {} {:.3}, top-2 {} {:.3})", ids.len(), dt, ids.len() as f64 / dt,
                          ix[0], lg[ix[0]], ix[1], lg[ix[1]]);
            }
        }
        Cmd::Gen { m, prompt, n, raw, think } => {
            let dir = m.dir();
            let tok = bespoke_sdk_tokenize::Tokenizer::open(&dir)?;
            let text = if raw {
                prompt
            } else {
                let tpl = bespoke_sdk_tokenize::ChatTemplate::open(&dir, None)?;
                let msgs = serde_json::json!([{"role": "user", "content": prompt}]);
                let mut kw = serde_json::Map::new();
                kw.insert("enable_thinking".into(), serde_json::Value::Bool(think));
                tpl.render(&msgs, None, true, &kw)?
            };
            let ids = tok.encode(&text)?;
            eprintln!("prompt: {} tokens", ids.len());
            let mut model = m.load()?;
            let t0 = std::time::Instant::now();
            let lg = model.forward(&ids, 1)?;
            let tp = t0.elapsed().as_secs_f64();
            let mut next = argmax(&lg);
            let mut gen = vec![next];
            let t1 = std::time::Instant::now();
            for _ in 1..n {
                let lg = model.forward(&[next], 1)?;
                next = argmax(&lg);
                gen.push(next);
                if next == 156895 || next == 156892 {
                    break;
                }
            }
            let td = t1.elapsed().as_secs_f64();
            let cs = model.cache_stats()?;
            if cs[0] > 0 {
                eprintln!("expert picks {} uniques {} missed uniques {} missed picks {} (hit rate {:.3})", cs[0], cs[1], cs[2], cs[3],
                          1.0 - cs[3] as f64 / cs[0] as f64);
            }
            println!("{}", tok.decode(&gen).context("decode")?);
            eprintln!("prefill {:.1} tok/s, decode {:.2} tok/s", ids.len() as f64 / tp, (gen.len() - 1) as f64 / td);
        }
    }
    Ok(())
}
