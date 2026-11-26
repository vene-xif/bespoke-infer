//! aux-sensenova-vulkan: tensor inventory, Vulkan probes and SDK-backed text generation for the pinned SenseNova model.
mod generate;

use bespoke_aux_sensenova::inventory;
use anyhow::{bail, ensure, Result};
use std::path::PathBuf;
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(name = "aux-sensenova-vulkan", about = "SenseNova-Loop-9B v3 on one RX 580")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// List every GGUF tensor in markdown and answer the loop-storage / GPU-bytes / quant-type questions.
    Inventory {
        #[arg(long, value_name = "GGUF")]
        model: PathBuf,
        #[arg(long, value_name = "MD")]
        out: PathBuf,
    },
    /// Streaming VRAM read bandwidth of one device.
    MemBw {
        #[arg(long, default_value = "06:00.0")]
        device: String,
    },
    /// fp32 multiply-add throughput; --variant selects fma(), plain multiply-add, GEMM-style MAC, or all.
    FmaPeak {
        #[arg(long, default_value = "06:00.0")]
        device: String,
        #[arg(long, value_parser = ["fma", "mad", "mac"])]
        variant: Option<String>,
    },
    /// Load all decode weights onto one card, print VRAM accounting and verify sampled tensors byte for byte.
    LoadCheck {
        #[arg(long, default_value = "06:00.0")]
        device: String,
        #[arg(long, value_name = "GGUF")]
        model: PathBuf,
        #[arg(long, default_value_t = 10)]
        samples: usize,
    },
    /// Allocate KV/GDN/scratch pools for one slot, print VRAM accounting and verify state zeroing + readback.
    PoolCheck {
        #[arg(long, default_value = "06:00.0")]
        device: String,
        #[arg(long, value_name = "GGUF")]
        model: PathBuf,
        #[arg(long, default_value_t = 65536)]
        ctx: u32,
        #[arg(long, default_value_t = 512)]
        chunk: u32,
    },
    /// Selftest G1: batch-1 decode mat-vec vs CPU dequant reference, timed on the GPU for every distinct shape.
    SelftestMmv {
        #[arg(long, default_value = "06:00.0")]
        device: String,
        #[arg(long, value_name = "GGUF")]
        model: PathBuf,
    },
    /// Selftest GEMM: prefill GEMM vs CPU dequant/f64 dot for every distinct shape; timing at --t tokens.
    SelftestGemm {
        #[arg(long, default_value = "06:00.0")]
        device: String,
        #[arg(long, value_name = "GGUF")]
        model: PathBuf,
        #[arg(long, default_value_t = 512)]
        t: usize,
    },
    /// Compare the single-token GDN attention sublayer against the fork's per-position activation dumps.
    LayerCheck {
        #[arg(long, default_value = "06:00.0")]
        device: String,
        #[arg(long, value_name = "GGUF")]
        model: PathBuf,
        #[arg(long, value_name = "DIR")]
        refs: PathBuf,
        #[arg(long, default_value = "0,1,2")]
        layers: String,
        #[arg(long, default_value = "gdn")]
        part: String,
    },
    /// Decode every token through all 56 executions and the LM head, writing f32 logits [positions][248320].
    Forward {
        #[arg(long, default_value = "06:00.0")]
        device: String,
        #[arg(long, value_name = "GGUF")]
        model: PathBuf,
        #[arg(long, value_name = "U32")]
        tokens: PathBuf,
        #[arg(long, value_name = "F32")]
        out: PathBuf,
        #[arg(long, value_name = "N")]
        keep_last: Option<usize>,
        #[arg(long, value_name = "PATH")]
        progress: Option<PathBuf>,
        #[arg(long, default_value_t = 0, value_name = "T")]
        prefill_chunk: usize,
        #[arg(long)]
        prefill_all_logits: bool,
    },
    /// Generate text from a rendered prompt with our own forward pass and the SDK tokenizer / sampler.
    Generate {
        #[arg(long, default_value = "06:00.0")]
        device: String,
        #[arg(long, value_name = "GGUF")]
        model: PathBuf,
        #[arg(long, value_name = "TXT")]
        prompt_file: PathBuf,
        /// Optional u32 LE token file; replaces tokenization of --prompt-file (still used to decode output).
        #[arg(long, value_name = "U32")]
        tokens: Option<PathBuf>,
        /// KV/GDN pool capacity in tokens; defaults to prompt + max tokens.
        #[arg(long, value_name = "N")]
        ctx: Option<usize>,
        /// Directory holding tokenizer.json (defaults to the model's directory).
        #[arg(long, value_name = "DIR")]
        tokenizer: Option<PathBuf>,
        #[arg(long, default_value_t = 256, value_name = "N")]
        max_tokens: usize,
        #[arg(long, default_value_t = 0.0)]
        temp: f32,
        #[arg(long, default_value_t = 1.0)]
        top_p: f32,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        #[arg(long, value_name = "TXT")]
        out: PathBuf,
        #[arg(long, value_name = "PATH")]
        progress: Option<PathBuf>,
        #[arg(long, default_value_t = 0, value_name = "T")]
        prefill_chunk: usize,
    },
    /// Fast hang repro: one token per position with random KV/GDN state and a bounded fence wait.
    HangProbe {
        #[arg(long, default_value = "06:00.0")]
        device: String,
        #[arg(long, value_name = "GGUF")]
        model: PathBuf,
        #[arg(long, value_name = "P0")]
        pos_from: usize,
        #[arg(long, value_name = "P1")]
        pos_to: usize,
        #[arg(long, default_value_t = 16, value_name = "S")]
        step: usize,
        #[arg(long, value_name = "PATH")]
        log: Option<PathBuf>,
        #[arg(long, value_name = "U32")]
        tokens: Option<PathBuf>,
        #[arg(long, default_value_t = 10_000, value_name = "MS")]
        timeout_ms: u64,
        #[arg(long, default_value_t = 0, value_name = "N")]
        warm: usize,
        #[arg(long, default_value_t = 0, value_name = "N")]
        warm_dispatch: usize,
        #[arg(long, default_value_t = 0, value_name = "N")]
        exec_from: usize,
        #[arg(long, default_value_t = 56, value_name = "N")]
        exec_to: usize,
        #[arg(long)]
        no_head: bool,
        #[arg(long, default_value_t = usize::MAX, value_name = "P")]
        step_from: usize,
        #[arg(long, value_name = "N")]
        ctx: Option<usize>,
        #[arg(long)]
        exec_boundary: bool,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Inventory { model, out } => inventory::run(&model, &out),
        Cmd::MemBw { device } => bespoke_aux_sensenova::probe::membw(&device),
        Cmd::FmaPeak { device, variant } => bespoke_aux_sensenova::probe::fma_peak(&device, variant.as_deref()),
        Cmd::LoadCheck { device, model, samples } => bespoke_aux_sensenova::weights::load_check(&device, &model, samples),
        Cmd::PoolCheck { device, model, ctx, chunk } => bespoke_aux_sensenova::pools::pool_check(&device, &model, ctx, chunk),
        Cmd::SelftestMmv { device, model } => bespoke_aux_sensenova::selftest::run(&device, &model),
        Cmd::SelftestGemm { device, model, t } => bespoke_aux_sensenova::selftest_gemm::run(&device, &model, t),
        Cmd::LayerCheck { device, model, refs, layers, part } => {
            let list = parse_layers(&layers)?;
            match part.as_str() {
                "attn" => bespoke_aux_sensenova::attn::run(&device, &model, &refs, &list, &part),
                "gdn" => bespoke_aux_sensenova::gdn::run(&device, &model, &refs, &list, &part),
                "ffn" | "mhc" | "chain" => bespoke_aux_sensenova::layer::run(&device, &model, &refs, &list, &part),
                _ => bail!("layer-check: unknown part {part} (gdn, attn, ffn, mhc, chain)"),
            }
        }
        Cmd::Forward { device, model, tokens, out, keep_last, progress, prefill_chunk, prefill_all_logits } => {
            bespoke_aux_sensenova::forward::run(&device, &model, &tokens, &out, keep_last, progress.as_deref(), prefill_chunk, prefill_all_logits)
        }
        Cmd::Generate { device, model, prompt_file, tokens, ctx, tokenizer, max_tokens, temp, top_p, seed, out, progress, prefill_chunk } => {
            generate::run(
                &device,
                &model,
                &prompt_file,
                tokens.as_deref(),
                ctx,
                tokenizer.as_deref(),
                max_tokens,
                temp,
                top_p,
                seed,
                &out,
                progress.as_deref(),
                prefill_chunk,
            )
        }
        Cmd::HangProbe { device, model, pos_from, pos_to, step, log, tokens, timeout_ms, warm, warm_dispatch, exec_from, exec_to, no_head, step_from, ctx, exec_boundary } => {
            bespoke_aux_sensenova::hang_probe::run(
                &device, &model, pos_from, pos_to, step, log.as_deref(), timeout_ms,
                warm, warm_dispatch, exec_from, exec_to, !no_head, tokens.as_deref(), step_from, ctx, exec_boundary,
            )
        }
    }
}

/// Accepts comma-separated indices and inclusive ranges (`0-3`).
fn parse_layers(s: &str) -> Result<Vec<usize>> {
    let mut out = vec![];
    for item in s.split(',') {
        let item = item.trim();
        if let Some((a, b)) = item.split_once('-') {
            let a = a.trim().parse::<usize>()?;
            let b = b.trim().parse::<usize>()?;
            ensure!(a <= b, "bad layer range {item}");
            out.extend(a..=b);
        } else {
            out.push(item.parse::<usize>()?);
        }
    }
    Ok(out)
}
