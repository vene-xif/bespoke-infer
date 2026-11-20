//! Ling-3.0-tiny CPU core for CHERRY (plan `docs/LING-CORE-PLAN.md`).
//! Thin CLI: `info` (verify GGUF + state sizing), `serve` (the SDK contract, for the shell), `gen` (smoke test / bench).

use anyhow::Result;
use bespoke_ling_cpu::{Model, Opts};
use bespoke_sdk_serve::Backend;
use clap::{Parser, Subcommand};
use std::path::PathBuf;

#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Inspect and verify the GGUF tensor map and state memory footprint.
    Info {
        #[arg(long, default_value = "/mnt/dura/models/Ling-3.0-tiny-i-quality.gguf")]
        model: PathBuf,
        #[arg(long, default_value_t = 32_768)]
        ctx: usize,
        #[arg(long, default_value_t = 4)]
        threads: usize,
        #[arg(long, default_value_t = 6)]
        batch_threads: usize,
    },
    /// Serve the core contract (OpenAI-style chat + health / capabilities / metrics).
    Serve {
        #[arg(long, default_value = "/mnt/dura/models/Ling-3.0-tiny-i-quality.gguf")]
        model: PathBuf,
        /// Directory containing `tokenizer.json` and `chat_template.jinja`.
        #[arg(long, default_value = "/mnt/off/30-work/2026-11_bespoke-data/models/Ling-3.0-tiny")]
        tokenizer_dir: PathBuf,
        #[arg(long, default_value = "127.0.0.1:8093")]
        addr: String,
        #[arg(long, default_value = "ling-3.0-tiny")]
        name: String,
        #[arg(long, default_value_t = 32_768)]
        ctx: usize,
        #[arg(long, default_value_t = 4)]
        threads: usize,
        #[arg(long, default_value_t = 6)]
        batch_threads: usize,
        #[arg(long, default_value = "none")]
        effort: String,
    },
    /// Decode one prompt (smoke test / gate / bench).
    Gen {
        #[arg(long, default_value = "/mnt/dura/models/Ling-3.0-tiny-i-quality.gguf")]
        model: PathBuf,
        #[arg(long, default_value = "/mnt/off/30-work/2026-11_bespoke-data/models/Ling-3.0-tiny")]
        tokenizer_dir: PathBuf,
        #[arg(long, default_value = "Hello!")]
        prompt: String,
        #[arg(long, default_value_t = 64)]
        max_tokens: usize,
        #[arg(long, default_value_t = 32_768)]
        ctx: usize,
        #[arg(long, default_value_t = 4)]
        threads: usize,
        #[arg(long, default_value_t = 6)]
        batch_threads: usize,
    },
}

struct CoreBackend {
    model: Model,
}

impl Backend for CoreBackend {
    fn reset(&mut self) -> Result<()> {
        self.model.reset();
        Ok(())
    }
    fn step(&mut self, token: u32) -> Result<Vec<f32>> {
        self.model.step(token)
    }
    fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.model.prefill(tokens)
    }
    fn tokens(&self) -> &[u32] {
        self.model.tokens()
    }
    fn snapshot(&mut self) -> Result<()> {
        self.model.snapshot()
    }
    fn restore(&mut self, prompt: &[u32], max_pos: usize) -> Result<usize> {
        self.model.restore(prompt, max_pos)
    }
    fn checkpoints(&self) -> Vec<usize> {
        self.model.checkpoints()
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Info { model, ctx, threads, batch_threads } => {
            let m = Model::load(&model, Opts { ctx, threads, batch_threads })?;
            println!("{}", m.describe());
        }
        Cmd::Serve { model, tokenizer_dir, addr, name, ctx, threads, batch_threads, effort } => {
            let info = bespoke_sdk_serve::contract::CoreInfo {
                name,
                model_dir: tokenizer_dir,
                ctx,
                max_tokens: ctx,
                default_thinking: effort != "none",
                features: serde_json::json!({
                    "tools": true,
                    "thinking": true,
                    "streaming": true,
                    "logprobs": true,
                    "speculation": false,
                    "tokenize": true,
                    "raw_completion": true,
                    "vision": false
                }),
                extra: serde_json::json!({"core": "cherry-ling-cpu"}),
            };
            let opts = Opts { ctx, threads, batch_threads };
            bespoke_sdk_serve::contract::run(&addr, info, move |jobs, progress, ready| {
                progress("gguf + state", 0.0);
                let m = Model::load(&model, opts)?;
                eprintln!("[ling] {}", m.describe());
                let mut backend = CoreBackend { model: m };
                ready();
                bespoke_sdk_serve::server::worker_loop(&mut backend, jobs);
                Ok(())
            })?;
        }
        Cmd::Gen { model, tokenizer_dir, prompt, max_tokens, ctx, threads, batch_threads } => {
            let tok = bespoke_sdk_tokenize::Tokenizer::open(&tokenizer_dir)?;
            let mut m = Model::load(&model, Opts { ctx, threads, batch_threads })?;
            eprintln!("cherry-ling-cpu: {}", m.describe());
            let ids = tok.encode(&prompt)?;
            let mut logits = m.prefill(&ids)?;
            for _ in 0..max_tokens {
                let next = logits
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(i, _)| i as u32)
                    .unwrap_or(0);
                print!("{}", tok.decode(&[next])?);
                logits = m.step(next)?;
            }
            println!();
        }
    }
    Ok(())
}
