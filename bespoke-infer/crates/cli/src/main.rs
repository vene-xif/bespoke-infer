//! `bespoke`: the factory's command-line entry point (DESIGN §9). Only `eval kl` exists so far.

use anyhow::{ensure, Result};
use bespoke_oracle::{score_case, Inputs, LogitSet, Summary, Vocab};
use clap::{Parser, Subcommand};
use serde_json::json;
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "bespoke", version, about = "Bespoke model-optimization factory")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Run oracles.
    Eval {
        #[command(subcommand)]
        what: Eval,
    },
    /// Run the slow CPU reference forward pass (Flash Next) over cases of a token corpus and write logit files in
    /// the reference-set layout, for scoring with `eval kl`.
    RefForward {
        #[arg(long)]
        model: PathBuf,
        /// Directory with ngram-bf16.bin / ngram-bf16.json (models with an n-gram table only).
        #[arg(long)]
        ngram: Option<PathBuf>,
        #[arg(long)]
        inputs: PathBuf,
        #[arg(long, value_delimiter = ',')]
        cases: Vec<String>,
        #[arg(long)]
        out: PathBuf,
    },
    /// GPU kernel checks against the CPU reference (needs `--features cuda`).
    #[cfg(feature = "cuda")]
    CudaCheck {
        #[arg(long)]
        model: PathBuf,
        /// EXL3 tensor prefixes to check.
        #[arg(long, value_delimiter = ',')]
        tensors: Vec<String>,
    },
    /// Serve the model over the OpenAI API (needs `--features cuda`).
    #[cfg(feature = "cuda")]
    Serve {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        ngram: PathBuf,
        #[arg(long, default_value = "0.0.0.0:8080")]
        addr: String,
        #[arg(long, default_value = "qwen3.8-flash-next")]
        name: String,
        /// Maximum context (tokens).
        #[arg(long, default_value_t = 65536)]
        ctx: usize,
        /// Default reply limit when a request gives none (clamped to the context left).
        #[arg(long, default_value_t = 65536)]
        max_tokens: usize,
        /// Default for chat_template_kwargs.enable_thinking.
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        thinking: bool,
    },
    /// Calibration statistics (WORKPLAN 3.4): prefill a text file in chunks of `chunk` tokens with BESPOKE_STATS=1 and
    /// write per-expert input sums of squares and routed counts to `out` (`Engine::stats_dump`).
    #[cfg(feature = "cuda")]
    GpuStats {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        ngram: PathBuf,
        /// Plain text (UTF-8); split into chunks after tokenization.
        #[arg(long)]
        text: PathBuf,
        #[arg(long, default_value_t = 4096)]
        chunk: usize,
        /// Stop after this many chunks (0: all).
        #[arg(long, default_value_t = 0)]
        max_chunks: usize,
        #[arg(long)]
        out: PathBuf,
    },
    /// GPU ↔ CPU handoff latency probe (WORKPLAN 3.2): `n` floats each way through mapped host memory and stream
    /// memory waits.
    #[cfg(feature = "cuda")]
    CudaHandoffProbe {
        #[arg(long, default_value_t = 2560)]
        n: usize,
        #[arg(long, default_value_t = 4800)]
        iters: usize,
    },
    /// Run as a Strata engine (Strata's server spawns `exe --serve <args>` and drives it over stdin/stdout): lets the
    /// Strata app manage Bespoke as a native engine (WORKPLAN 1.5). Launch through tools/strata-engine.sh.
    #[cfg(feature = "cuda")]
    StrataEngine {
        /// Strata's server passes this first; ignored.
        #[arg(long)]
        serve: bool,
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        ngram: PathBuf,
        #[arg(long, default_value_t = 65536)]
        max_context: usize,
    },
    /// MTP draft quality, teacher-forced: at each position the draft for t+2 (from the step's hidden state and the
    /// true token t+1) vs the main model's own argmax at t+2 (greedy acceptance) and vs the text.
    #[cfg(feature = "cuda")]
    GpuMtpEval {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        ngram: PathBuf,
        #[arg(long)]
        inputs: PathBuf,
        #[arg(long, value_delimiter = ',')]
        cases: Vec<String>,
        /// Score at most this many positions per case.
        #[arg(long, default_value_t = 512)]
        max: usize,
    },
    /// step_multi vs sequential steps: speed for T = 1..5 and logit agreement (needs `--features cuda`).
    #[cfg(feature = "cuda")]
    GpuMultiBench {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        ngram: PathBuf,
        #[arg(long)]
        inputs: PathBuf,
        #[arg(long)]
        case: String,
        /// Tokens prefilled before measuring (decode depth).
        #[arg(long, default_value_t = 64)]
        warm: usize,
        /// Largest T measured.
        #[arg(long, default_value_t = 5)]
        max_t: usize,
    },
    /// Decode speed and expert-cache hit rate at several depths of one case: prefill `depth` tokens, then decode
    /// `n` (needs `--features cuda`).
    #[cfg(feature = "cuda")]
    GpuDepth {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        ngram: PathBuf,
        #[arg(long)]
        inputs: PathBuf,
        #[arg(long)]
        case: String,
        #[arg(long, value_delimiter = ',')]
        depths: Vec<usize>,
        #[arg(long, default_value_t = 256)]
        n: usize,
        /// Rows per step: > 1 decodes the text in chunks with step_multi2 (all-accepted verify cost).
        #[arg(long, default_value_t = 1)]
        rows: usize,
    },
    /// Greedy speculative decoding (MTP drafts, step_multi2 verify, rollback) vs plain greedy decoding: outputs must
    /// match token for token; reports speed and acceptance (needs `--features cuda`, BESPOKE_MTP=1).
    #[cfg(feature = "cuda")]
    /// Mid-pass checkpoint vs segmented prefill + snapshot at the same position: exported states must be byte-identical
    /// (cuda LOG L-055). Needs `--features cuda`.
    GpuCkptCheck {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        ngram: PathBuf,
        #[arg(long)]
        inputs: PathBuf,
        #[arg(long)]
        case: String,
        /// Checkpoint positions (comma-separated, ≤ 2) within the case's tokens.
        #[arg(long)]
        at: String,
    },
    GpuSpecEval {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        ngram: PathBuf,
        #[arg(long)]
        inputs: PathBuf,
        #[arg(long)]
        case: String,
        /// Prompt length taken from the case.
        #[arg(long, default_value_t = 512)]
        prompt: usize,
        #[arg(long, default_value_t = 256)]
        n: usize,
        /// Max drafts per round (T = k + 1 <= 4 keeps the verify bit-identical).
        #[arg(long, default_value_t = 3)]
        k: usize,
        /// Draft only while the MTP's top probability is at least this.
        #[arg(long, default_value_t = 0.5)]
        pmin: f32,
    },
    /// CPU decode-GEMV benchmark on EXL3 tensors (comma-separated, e.g. one expert's gate,up,down), `threads`
    /// threads over output tiles; checks against the reference reconstruction on the first tensor.
    CpuGemvBench {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        tensors: String,
        #[arg(long, default_value_t = 20)]
        iters: usize,
        #[arg(long, default_value_t = 6)]
        threads: usize,
    },
    /// Standalone decode-GEMV probe on one EXL3 tensor (profiler-friendly: no expert store).
    #[cfg(feature = "cuda")]
    CudaGemvProbe {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        tensor: String,
        #[arg(long, default_value = "batch_gemv4")]
        kernel: String,
        #[arg(long, default_value_t = 200)]
        iters: usize,
        #[arg(long, default_value_t = 128)]
        threads: u32,
    },
    /// Prefill primitives vs the decode path on random rows (needs `--features cuda`).
    #[cfg(feature = "cuda")]
    GpuSelftest {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        ngram: PathBuf,
    },
    /// Run the GPU engine token by token over cases and write logit files (needs `--features cuda`).
    #[cfg(feature = "cuda")]
    GpuForward {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        ngram: PathBuf,
        #[arg(long)]
        inputs: PathBuf,
        #[arg(long, value_delimiter = ',')]
        cases: Vec<String>,
        #[arg(long)]
        out: PathBuf,
        /// VRAM budget for cached experts, MiB.
        #[arg(long, default_value_t = 1 << 20)]
        expert_mib: usize,
        /// Run each case through the batched prefill (logits of every row) instead of token-by-token decode steps.
        #[arg(long)]
        prefill: bool,
    },
    /// Render a chat request (OpenAI JSON: messages, tools, chat_template_kwargs) with the model's template; print the
    /// prompt text and token ids as JSON.
    Render {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        request: PathBuf,
    },
    /// Tokenize a text file with the model's tokenizer; print the ids as JSON.
    Tokenize {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        text: PathBuf,
    },
    /// List the n-gram table rows the given cases need (for tools/fetch_ngram_rows.py).
    NgramRows {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        ngram: PathBuf,
        #[arg(long)]
        inputs: PathBuf,
        #[arg(long, value_delimiter = ',')]
        cases: Vec<String>,
    },
    /// Vulkan kernel checks against the CPU reference (needs `--features vulkan`).
    #[cfg(feature = "vulkan")]
    VkCheck {
        #[arg(long)]
        model: PathBuf,
        #[arg(long, value_delimiter = ',')]
        tensors: Vec<String>,
        /// Device name filter.
        #[arg(long, default_value = "6900")]
        device: String,
    },
    /// Vulkan decode engine (qwen3_5_moe): token-by-token forward over oracle cases, logits in the reference format.
    #[cfg(feature = "vulkan")]
    VkForward {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        inputs: PathBuf,
        #[arg(long, value_delimiter = ',')]
        cases: Vec<String>,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value = "6900")]
        device: String,
        /// VRAM budget for experts, GiB (the rest go to GTT host memory). cherry: 12.75 leaves ~0.7 GB for the
        /// desktop + ASR service; 13.0+ makes amdgpu spill to GTT.
        #[arg(long, default_value_t = 12.75)]
        expert_vram_gb: f64,
        #[arg(long, default_value_t = 8192)]
        ctx: usize,
        /// Routing counts JSON ({"counts": [[...]]}, layers x experts): hottest experts go to VRAM.
        #[arg(long)]
        expert_counts: Option<PathBuf>,
        /// Batched prefill up to the first scored position, decode after it.
        #[arg(long)]
        prefill: bool,
        /// Multi-device pipeline: "device:l0-l1:expert_gib,..." (e.g. "580#0:0-17:7.0,580#1:17-40:6.0").
        #[arg(long)]
        stages: Option<String>,
    },
    /// OpenAI server on the Vulkan engine (qwen3_5_moe).
    #[cfg(feature = "vulkan")]
    VkServe {
        #[arg(long)]
        model: PathBuf,
        #[arg(long, default_value = "0.0.0.0:8080")]
        addr: String,
        #[arg(long, default_value = "sage-a1.5")]
        name: String,
        #[arg(long, default_value_t = 16384)]
        ctx: usize,
        /// Default reply limit when a request gives none (clamped to the context left).
        #[arg(long, default_value_t = 65536)]
        max_tokens: usize,
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        thinking: bool,
        #[arg(long, default_value = "6900")]
        device: String,
        /// Expert VRAM budget, GiB (the KV cache for `ctx` also lives in VRAM).
        #[arg(long, default_value_t = 12.25)]
        expert_vram_gb: f64,
        #[arg(long)]
        expert_counts: Option<PathBuf>,
        /// Multi-device pipeline: "device:l0-l1:expert_gib,..." (e.g. "580#0:0-17:7.0,580#1:17-40:6.0").
        #[arg(long)]
        stages: Option<String>,
    },
    /// Vulkan decode engine: greedy generation from prompts (chat-formatted, thinking off); decode speed and
    /// routing counts (for expert placement).
    #[cfg(feature = "vulkan")]
    VkGen {
        #[arg(long)]
        model: PathBuf,
        /// JSON {"prompts": [...]}
        #[arg(long)]
        prompts: PathBuf,
        #[arg(long, default_value_t = 128)]
        tokens: usize,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value = "6900")]
        device: String,
        #[arg(long, default_value_t = 12.75)]
        expert_vram_gb: f64,
        #[arg(long)]
        expert_counts: Option<PathBuf>,
        #[arg(long, default_value_t = 8192)]
        ctx: usize,
        /// Multi-device pipeline: "device:l0-l1:expert_gib,..." (e.g. "580#0:0-17:7.0,580#1:17-40:6.0").
        #[arg(long)]
        stages: Option<String>,
    },
    /// EXL3 gemv shader variants on real tensors (Vulkan).
    #[cfg(feature = "vulkan")]
    VkBench {
        #[arg(long)]
        model: PathBuf,
        /// Batches: tensor prefixes joined by '+', batches separated by spaces.
        #[arg(long, num_args = 1..)]
        batch: Vec<String>,
        #[arg(long, default_value_t = 50)]
        iters: usize,
        #[arg(long, value_delimiter = ',')]
        variants: Vec<String>,
        #[arg(long, default_value = "6900")]
        device: String,
    },
    /// EXL3 tools.
    Exl3 {
        #[command(subcommand)]
        what: Exl3,
    },
}

#[derive(Subcommand)]
enum Exl3 {
    /// Decode the same linear from two checkpoints (e.g. two bitrates of one model) and compare the weights.
    Compare {
        #[arg(long)]
        a: PathBuf,
        #[arg(long)]
        b: PathBuf,
        /// Tensor prefix, e.g. `model.language_model.layers.0.linear_attn.out_proj`.
        #[arg(long)]
        tensor: String,
    },
}

#[derive(Subcommand)]
enum Eval {
    /// Fidelity of candidate logits vs reference logits: KL, top-1, EAR, next-token NLL.
    Kl {
        #[arg(long)]
        reference: PathBuf,
        #[arg(long)]
        candidate: PathBuf,
        /// Token corpus (`all-cases.json`).
        #[arg(long)]
        inputs: PathBuf,
        /// Valid vocabulary (`vocab.json`).
        #[arg(long)]
        vocab: PathBuf,
        /// Only these cases (comma-separated). Default: every case present in both sets.
        #[arg(long, value_delimiter = ',')]
        cases: Option<Vec<String>>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Exl3 { what: Exl3::Compare { a, b, tensor } } => exl3_compare(a, b, tensor),
        #[cfg(feature = "vulkan")]
        Cmd::VkServe { model, addr, name, ctx, max_tokens, thinking, device, expert_vram_gb, expert_counts, stages } => {
            vk_serve(model, addr, name, ctx, max_tokens, thinking, device, expert_vram_gb, expert_counts, stages)
        }
        #[cfg(feature = "vulkan")]
        Cmd::VkBench { model, batch, iters, variants, device } => {
            let ck = bespoke_model::Checkpoint::open(&model)?;
            if batch.first().is_some_and(|b| b == "overhead") {
                return bespoke_vulkan::bench::overhead(&device);
            }
            let b: Vec<Vec<String>> = batch.iter().map(|s| s.split('+').map(String::from).collect()).collect();
            bespoke_vulkan::bench::run(&ck, &device, &b, iters, &variants)
        }
        #[cfg(feature = "vulkan")]
        Cmd::VkGen { model, prompts, tokens, out, device, expert_vram_gb, expert_counts, ctx, stages } => {
            vk_gen(model, prompts, tokens, out, device, expert_vram_gb, expert_counts, ctx, stages)
        }
        #[cfg(feature = "vulkan")]
        Cmd::VkForward { model, inputs, cases, out, device, expert_vram_gb, ctx, expert_counts, prefill, stages } => {
            vk_forward(model, inputs, cases, out, device, expert_vram_gb, ctx, expert_counts, prefill, stages)
        }
        #[cfg(feature = "vulkan")]
        Cmd::VkCheck { model, tensors, device } => {
            let ck = bespoke_model::Checkpoint::open(&model)?;
            let vk = bespoke_vulkan::Vk::new(&device)?;
            let k = vk.kernel(bespoke_vulkan::spirv::EXL3_RECONSTRUCT, 2, 24)?;
            println!("device: {}", vk.name);
            for t in &tensors {
                let lin = ck.exl3(t)?;
                let cpu = lin.inner_weight_lut(&bespoke_exl3::Lut::new(lin.codebook));
                let t0 = std::time::Instant::now();
                let gpu = vk.exl3_reconstruct(&k, &lin)?;
                let dt = t0.elapsed().as_secs_f64();
                let bad = cpu.iter().zip(&gpu).filter(|(a, b)| a.to_bits() != **b).count();
                println!("{t}: [{}x{}] K={} mismatches {bad}/{} ({:.1} ms)", lin.in_features, lin.out_features, lin.bits.as_f32(), cpu.len(), dt * 1e3);
            }
            Ok(())
        }
        #[cfg(feature = "cuda")]
        Cmd::CudaCheck { model, tensors } => cuda_check(model, tensors),
        #[cfg(feature = "cuda")]
        Cmd::Serve { model, ngram, addr, name, ctx, max_tokens, thinking } => serve(model, ngram, addr, name, ctx, max_tokens, thinking),
        #[cfg(feature = "cuda")]
        Cmd::GpuStats { model, ngram, text, chunk, max_chunks, out } => {
            std::env::set_var("BESPOKE_STATS", "1");
            let tok = bespoke_serve::text::Tokenizer::open(&model)?;
            let ids = tok.encode(&std::fs::read_to_string(&text)?)?;
            let ck = bespoke_model::Checkpoint::open(&model)?;
            let cfg = bespoke_model::flashnext::Config::load(&model)?;
            let gpu = bespoke_cuda::Gpu::new(0)?;
            let store = bespoke_cuda::flashnext::ExpertStore::build(&ck, &cfg)?;
            let ngt = bespoke_model::flashnext::NgramTable::open(&ngram)?;
            let mut eng = bespoke_cuda::flashnext::Engine::new(&gpu, &ck, &store, cfg.clone(), ngt, chunk + 64, usize::MAX)?;
            let n = ids.len() / chunk;
            let n = if max_chunks > 0 { n.min(max_chunks) } else { n };
            eprintln!("{} tokens -> {n} chunks of {chunk}", ids.len());
            let t0 = std::time::Instant::now();
            for i in 0..n {
                let toks = &ids[i * chunk..(i + 1) * chunk];
                eng.reset()?;
                let rows = bespoke_model::flashnext::ngram_rows(&cfg, &eng.ngram, toks);
                eng.prefill(toks, &rows)?;
                if (i + 1) % 16 == 0 || i + 1 == n {
                    eng.stats_dump(&out)?;
                    eprintln!("chunk {}/{n}, {:.0} s", i + 1, t0.elapsed().as_secs_f64());
                }
            }
            Ok(())
        }
        #[cfg(feature = "cuda")]
        Cmd::CudaHandoffProbe { n, iters } => bespoke_cuda::handoff::probe(&bespoke_cuda::Gpu::new(0)?, n, iters),
        #[cfg(feature = "cuda")]
        Cmd::StrataEngine { serve: _, model, ngram, max_context } => strata_engine(model, ngram, max_context),
        #[cfg(feature = "cuda")]
        Cmd::GpuMtpEval { model, ngram, inputs, cases, max } => {
            use bespoke_model::flashnext::{ngram_rows, Config, NgramTable};
            let ck = bespoke_model::Checkpoint::open(&model)?;
            let cfg = Config::load(&model)?;
            let gpu = bespoke_cuda::Gpu::new(0)?;
            let store = bespoke_cuda::flashnext::ExpertStore::build(&ck, &cfg)?;
            let inputs = Inputs::open(&inputs)?;
            let max_len = cases.iter().filter_map(|id| inputs.cases.get(id)).map(|c| c.token_ids.len()).max().unwrap_or(1);
            let mut eng = bespoke_cuda::flashnext::Engine::new(&gpu, &ck, &store, cfg.clone(), NgramTable::open(&ngram)?, max_len + 8, usize::MAX)?;
            let argmax = |l: &[f32]| l.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |b, (i, &v)| if v > b.1 { (i, v) } else { b }).0 as u32;
            let (mut tot, mut acc_model, mut acc_text) = (0usize, 0usize, 0usize);
            for id in &cases {
                let case = inputs.cases.get(id).ok_or_else(|| anyhow::anyhow!("case {id} not in inputs"))?;
                eng.reset()?;
                let toks = &case.token_ids;
                let rows = ngram_rows(&cfg, &eng.ngram, toks);
                let n = toks.len().min(max + 2);
                let mut draft: Option<u32> = None;
                let (mut t_main, mut t_mtp) = (0f64, 0f64);
                let (mut ct, mut cm, mut cx) = (0usize, 0usize, 0usize);
                for p in 0..n - 1 {
                    let t0 = std::time::Instant::now();
                    let lg = eng.step(toks[p], &rows[p])?;
                    t_main += t0.elapsed().as_secs_f64();
                    let a = argmax(&lg); // main model's prediction for p+1
                    if let Some(d) = draft.take() {
                        ct += 1;
                        cm += (d == a) as usize;
                        cx += (d == toks[p + 1]) as usize;
                    }
                    let t1 = std::time::Instant::now();
                    let ml = eng.mtp_step(toks[p + 1])?; // draft for p+2
                    t_mtp += t1.elapsed().as_secs_f64();
                    draft = Some(argmax(&ml));
                }
                eprintln!(
                    "[{id}] {ct} drafts: acceptance vs model argmax {:.3}, vs text {:.3}; main {:.1} ms, MTP {:.1} ms per step",
                    cm as f64 / ct.max(1) as f64,
                    cx as f64 / ct.max(1) as f64,
                    t_main * 1e3 / (n - 1) as f64,
                    t_mtp * 1e3 / (n - 1) as f64
                );
                tot += ct;
                acc_model += cm;
                acc_text += cx;
            }
            println!("all: {tot} drafts, acceptance vs model argmax {:.3}, vs text {:.3}", acc_model as f64 / tot.max(1) as f64, acc_text as f64 / tot.max(1) as f64);
            Ok(())
        }
        #[cfg(feature = "cuda")]
        Cmd::GpuMultiBench { model, ngram, inputs, case, warm, max_t } => {
            use bespoke_model::flashnext::{ngram_rows, Config, NgramTable};
            let ck = bespoke_model::Checkpoint::open(&model)?;
            let cfg = Config::load(&model)?;
            let gpu = bespoke_cuda::Gpu::new(0)?;
            let store = bespoke_cuda::flashnext::ExpertStore::build(&ck, &cfg)?;
            let inputs = Inputs::open(&inputs)?;
            let c = inputs.cases.get(&case).ok_or_else(|| anyhow::anyhow!("case {case} not in inputs"))?;
            let toks = &c.token_ids;
            let mut eng = bespoke_cuda::flashnext::Engine::new(&gpu, &ck, &store, cfg.clone(), NgramTable::open(&ngram)?, toks.len() + 8, usize::MAX)?;
            let rows = ngram_rows(&cfg, &eng.ngram, toks);
            let warm = warm.min(toks.len() - 6 * max_t - 1);
            // Two passes over T = 1..5; only the second (warm expert cache, graphs captured) is reported.
            for pass in 0..2 {
            for tt in 1..=max_t {
                // Sequential reference and timing.
                eng.reset()?;
                let _ = eng.prefill(&toks[..warm], &rows[..warm])?;
                let mut seq = vec![];
                let t0 = std::time::Instant::now();
                for i in 0..tt * 6 {
                    seq.push(eng.step(toks[warm + i], &rows[warm + i])?);
                }
                let t_seq = t0.elapsed().as_secs_f64() / (tt * 6) as f64;
                eng.reset()?;
                let _ = eng.prefill(&toks[..warm], &rows[..warm])?;
                let mut mul = vec![];
                let t1 = std::time::Instant::now();
                for g in 0..6 {
                    let a = warm + g * tt;
                    mul.extend(eng.step_multi(&toks[a..a + tt], &rows[a..a + tt])?);
                }
                let t_mul = t1.elapsed().as_secs_f64() / 6.0;
                // Graph-captured variant (first call captures; time the remaining five).
                eng.reset()?;
                let _ = eng.prefill(&toks[..warm], &rows[..warm])?;
                eng.prof_flush()?;
                if let Some(p) = eng.prof.as_mut() {
                    p.clear();
                }
                let mut mul2 = vec![];
                let mut t_m2 = 0f64;
                for g in 0..6 {
                    let a = warm + g * tt;
                    let t2 = std::time::Instant::now();
                    mul2.extend(eng.step_multi2(&toks[a..a + tt], &rows[a..a + tt])?);
                    if g > 0 {
                        t_m2 += t2.elapsed().as_secs_f64();
                    }
                }
                let t_m2 = t_m2 / 5.0;
                eng.prof_flush()?;
                if pass == 1 {
                    if let Some(p) = eng.prof.as_mut() {
                        let v: Vec<String> = p.iter().map(|(k, ms)| format!("{k} {:.1}", ms / 5.0)).collect();
                        println!("  T={tt} step_multi2 phases (ms/call, approx.): {}", v.join(", "));
                    }
                }
                let kl: f64 = seq.iter().zip(&mul).map(|(a, b)| {
                    let lse = |x: &[f32]| { let m = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64; m + x.iter().map(|v| (*v as f64 - m).exp()).sum::<f64>().ln() };
                    let (la, lb) = (lse(a), lse(b));
                    a.iter().zip(b.iter()).map(|(x, y)| { let pa = (*x as f64 - la).exp(); pa * ((*x as f64 - la) - (*y as f64 - lb)) }).sum::<f64>()
                }).sum::<f64>() / seq.len() as f64;
                let kl_of = |m: &Vec<Vec<f32>>| -> f64 {
                    seq.iter().zip(m).map(|(a, b)| {
                        let lse = |x: &[f32]| { let mx = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64; mx + x.iter().map(|v| (*v as f64 - mx).exp()).sum::<f64>().ln() };
                        let (la, lb) = (lse(a), lse(b));
                        a.iter().zip(b.iter()).map(|(x, y)| { let pa = (*x as f64 - la).exp(); pa * ((*x as f64 - la) - (*y as f64 - lb)) }).sum::<f64>()
                    }).sum::<f64>() / seq.len() as f64
                };
                if pass == 1 {
                    println!(
                        "T={tt}: step {:.1} ms/token; step_multi {:.1} ms (KL {kl:.1e}); step_multi2 (graph) {:.1} ms (KL {:.1e}) = {:.2}x a step",
                        t_seq * 1e3, t_mul * 1e3, t_m2 * 1e3, kl_of(&mul2), t_m2 / t_seq
                    );
                }
            }
            }
            Ok(())
        }
        #[cfg(feature = "cuda")]
        Cmd::GpuDepth { model, ngram, inputs, case, depths, n, rows: nrows } => {
            use bespoke_model::flashnext::{ngram_rows, Config, NgramTable};
            let ck = bespoke_model::Checkpoint::open(&model)?;
            let cfg = Config::load(&model)?;
            let gpu = bespoke_cuda::Gpu::new(0)?;
            let store = bespoke_cuda::flashnext::ExpertStore::build(&ck, &cfg)?;
            let inputs = Inputs::open(&inputs)?;
            let c = inputs.cases.get(&case).ok_or_else(|| anyhow::anyhow!("case {case} not in inputs"))?;
            let toks = &c.token_ids;
            let mut eng = bespoke_cuda::flashnext::Engine::new(&gpu, &ck, &store, cfg.clone(), NgramTable::open(&ngram)?, toks.len() + 8, usize::MAX)?;
            let rows = ngram_rows(&cfg, &eng.ngram, toks);
            for pass in 0..2 {
                for &d in &depths {
                    let d = d.min(toks.len() - n - 1);
                    eng.reset()?;
                    let _ = eng.prefill(&toks[..d], &rows[..d])?;
                    eng.prof_flush()?;
                    if let Some(p) = eng.prof.as_mut() {
                        p.clear();
                    }
                    let (h0, m0) = eng.cache_stats();
                    // BESPOKE_CUPROF=1: profiler capture range = the measured decode loop (nsys --capture-range=cudaProfilerApi).
                    let cuprof = pass == 1 && std::env::var("BESPOKE_CUPROF").is_ok();
                    if cuprof {
                        bespoke_cuda::profiler(true);
                    }
                    let t0 = std::time::Instant::now();
                    if nrows <= 1 {
                        for i in d..d + n {
                            eng.step(toks[i], &rows[i])?;
                        }
                    } else {
                        for i in (d..d + n).step_by(nrows) {
                            eng.step_multi2(&toks[i..i + nrows], &rows[i..i + nrows])?;
                        }
                    }
                    let dt = t0.elapsed().as_secs_f64() / n as f64;
                    if cuprof {
                        bespoke_cuda::profiler(false);
                    }
                    let (h1, m1) = eng.cache_stats();
                    let (dh, dm) = (h1 - h0, m1 - m0);
                    if pass == 1 {
                        let ps = eng.pred_stats;
                        eng.prof_flush()?;
                        if let Some(p) = &eng.prof {
                            let tot: f64 = p.values().sum();
                            let v: Vec<String> = p.iter().map(|(k, ms)| format!("{k} {:.2}", ms / n as f64)).collect();
                            println!("  phases (ms/token, sum {:.2}): {}", tot / n as f64, v.join(", "));
                        }
                        if nrows > 1 {
                            println!("  rows {nrows}: {:.1} ms per step_multi2 call", dt * nrows as f64 * 1e3);
                        }
                        println!("depth {d}: [{} slots] {:.1} ms/token ({:.1} t/s), cache hit rate {:.1} %, misses/token {:.1}; next-layer prediction recall {:.3}, of misses {:.3}; experts per layer over 5 tokens {:.1} / 50", eng.cache_slots(), dt * 1e3, 1.0 / dt, 100.0 * dh as f64 / (dh + dm).max(1) as f64, dm as f64 / n as f64, ps[0] as f64 / ps[1].max(1) as f64, ps[2] as f64 / ps[3].max(1) as f64, eng.union_stats[0] as f64 / eng.union_stats[1].max(1) as f64);
                    }
                }
            }
            Ok(())
        }
        #[cfg(feature = "cuda")]
        Cmd::GpuCkptCheck { model, ngram, inputs, case, at } => {
            use bespoke_model::flashnext::{ngram_rows_at, Config, NgramTable};
            let ck = bespoke_model::Checkpoint::open(&model)?;
            let cfg = Config::load(&model)?;
            let gpu = bespoke_cuda::Gpu::new(0)?;
            let store = bespoke_cuda::flashnext::ExpertStore::build(&ck, &cfg)?;
            let inputs = Inputs::open(&inputs)?;
            let toks = inputs.cases.get(&case).ok_or_else(|| anyhow::anyhow!("case {case} not in inputs"))?.token_ids.clone();
            let at: Vec<usize> = at.split(',').map(|v| v.parse()).collect::<Result<_, _>>()?;
            let mut eng = bespoke_cuda::flashnext::Engine::new(&gpu, &ck, &store, cfg.clone(), NgramTable::open(&ngram)?, toks.len() + 16, usize::MAX)?;
            let rows: Vec<Vec<u64>> = (0..toks.len()).map(|i| ngram_rows_at(&cfg, &eng.ngram, &toks, i)).collect();
            eng.reset()?;
            let la = eng.prefill_ckpt(&toks, &rows, &at)?;
            let mid: Vec<Vec<u8>> = at.iter().map(|&a| eng.export_checkpoint(a)).collect::<Result<_>>()?;
            // BESPOKE_CKPT_REF_LEN=L: the reference is a mid-pass checkpoint from a single L-token pass instead of a
            // segmented prefill (isolates the capture from segmentation effects).
            let ref_len: Option<usize> = std::env::var("BESPOKE_CKPT_REF_LEN").ok().and_then(|v| v.parse().ok());
            let mut all_ok = true;
            for (i, &a) in at.iter().enumerate() {
                eng.reset()?;
                match ref_len {
                    Some(lr) => {
                        eng.prefill_ckpt(&toks[..lr], &rows[..lr], &[a])?;
                    }
                    None => {
                        // BESPOKE_CKPT_SEG_OFF=d: segmented reference at a + d (off-by-one probe).
                        let d: isize = std::env::var("BESPOKE_CKPT_SEG_OFF").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
                        let ar = (a as isize + d) as usize;
                        eng.prefill(&toks[..ar], &rows[..ar])?;
                        eng.state_snapshot()?;
                        let mut e = eng.export_checkpoint(ar)?;
                        e[..8].copy_from_slice(&(a as u64).to_le_bytes());
                        let mut m = mid[i].clone();
                        let n0 = u64::from_le_bytes(e[16..24].try_into().unwrap()) as usize;
                        e.truncate(24 + n0);
                        m.truncate(24 + n0);
                        let seg = e;
                        let same = seg == m;
                        let n = n0;
                        let f = |b: &[u8]| b[24..24 + n].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<f32>>();
                        let (x, y) = (f(&seg), f(&m));
                        let (mut sd, mut ss) = (0f64, 0f64);
                        for (u, v) in x.iter().zip(&y) {
                            sd += ((u - v) as f64).powi(2);
                            ss += (*u as f64).powi(2);
                        }
                        println!("mid-pass checkpoint at {a} vs segmented at {ar}: state {}, relative L2 {:.3e}", if same { "IDENTICAL" } else { "differs" }, (sd / ss).sqrt());
                        continue;
                    }
                }
                let seg = eng.export_checkpoint(a)?;
                let same = seg == mid[i];
                let first = seg.iter().zip(&mid[i]).position(|(x, y)| x != y);
                // The state section (after the 16-byte header and its u64 length) as f32: segmented and single-pass
                // prefill round differently (dense GEMM k-splits follow the pass length), so compare values.
                let n = u64::from_le_bytes(seg[16..24].try_into().unwrap()) as usize;
                let f = |b: &[u8]| b[24..24 + n].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<f32>>();
                let (x, y) = (f(&seg), f(&mid[i]));
                let (mut max_abs, mut sum_sq_d, mut sum_sq) = (0f32, 0f64, 0f64);
                for (a, b) in x.iter().zip(&y) {
                    max_abs = max_abs.max((a - b).abs());
                    sum_sq_d += ((a - b) as f64).powi(2);
                    sum_sq += (*a as f64).powi(2);
                }
                let rel = (sum_sq_d / sum_sq.max(1e-30)).sqrt();
                all_ok &= same || rel < 1e-2;
                println!("checkpoint at {a}: {} bytes, {} (first difference at byte {:?}); state: {} floats, max |diff| {max_abs:.3e}, relative L2 {rel:.3e}",
                         seg.len(), if same { "IDENTICAL" } else { "DIFFERENT" }, first, x.len());
            }
            eng.reset()?;
            let lp = eng.prefill(&toks, &rows)?;
            println!("final logits vs plain prefill: {}", if la == lp { "IDENTICAL" } else { "DIFFERENT" });
            // BESPOKE_CKPT_LOGITS=L: do the logits of positions < L depend on the pass length? (prefill_all over L tokens
            // vs over all tokens, mean KL per position, no checkpoints involved)
            if let Some(lr) = std::env::var("BESPOKE_CKPT_LOGITS").ok().and_then(|v| v.parse::<usize>().ok()) {
                eng.reset()?;
                let a = eng.prefill_all(&toks[..lr], &rows[..lr])?;
                eng.reset()?;
                let b = eng.prefill_all(&toks, &rows)?;
                let kl = |p: &[f32], q: &[f32]| -> f64 {
                    let lse = |x: &[f32]| { let m = x.iter().cloned().fold(f32::MIN, f32::max) as f64; m + x.iter().map(|&v| (v as f64 - m).exp()).sum::<f64>().ln() };
                    let (lp, lq) = (lse(p), lse(q));
                    p.iter().zip(q).map(|(&x, &y)| { let px = (x as f64 - lp).exp(); px * ((x as f64 - lp) - (y as f64 - lq)) }).sum()
                };
                let mut tot = 0.0;
                let mut worst = (0usize, 0f64);
                for i in 0..lr {
                    let k = kl(&b[i], &a[i]);
                    tot += k;
                    if k > worst.1 { worst = (i, k); }
                }
                println!("logits of positions < {lr}: pass {lr} vs pass {}: mean KL {:.6}, worst {:.4} at {}; identical rows {}",
                         toks.len(), tot / lr as f64, worst.1, worst.0, (0..lr).filter(|&i| a[i] == b[i]).count());
            }
            println!("{}", if all_ok { "OK" } else { "MISMATCH" });
            Ok(())
        }
        Cmd::GpuSpecEval { model, ngram, inputs, case, prompt, n, k, pmin } => {
            use bespoke_model::flashnext::{ngram_rows_at, Config, NgramTable};
            let ck = bespoke_model::Checkpoint::open(&model)?;
            let cfg = Config::load(&model)?;
            let gpu = bespoke_cuda::Gpu::new(0)?;
            let store = bespoke_cuda::flashnext::ExpertStore::build(&ck, &cfg)?;
            let inputs = Inputs::open(&inputs)?;
            // --case a,b,c: every case in one process (plain and speculative per case, then totals).
            let names: Vec<String> = case.split(',').map(|v| v.to_string()).collect();
            let mut prompts = vec![];
            for nm in &names {
                let c = inputs.cases.get(nm).ok_or_else(|| anyhow::anyhow!("case {nm} not in inputs"))?;
                prompts.push(c.token_ids[..prompt.min(c.token_ids.len())].to_vec());
            }
            let max_p = prompts.iter().map(|p| p.len()).max().unwrap_or(0);
            let mut eng = bespoke_cuda::flashnext::Engine::new(&gpu, &ck, &store, cfg.clone(), NgramTable::open(&ngram)?, max_p + n + 16, usize::MAX)?;
            let argmax = |l: &[f32]| l.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |b, (i, &v)| if v > b.1 { (i, v) } else { b }).0 as u32;
            let rows_for = |eng: &bespoke_cuda::flashnext::Engine, toks: &[u32], from: usize| -> Vec<Vec<u64>> {
                (from..toks.len()).map(|i| ngram_rows_at(&cfg, &eng.ngram, toks, i)).collect()
            };
            let (mut tot_plain, mut tot_spec, mut tot_rounds, mut tot_acc, mut tot_draft) = (0f64, 0f64, 0usize, 0usize, 0usize);
            for (ci, ptoks) in prompts.iter().enumerate() {
            let ptoks = ptoks.clone();
            for pass in 0..2 {
                // Plain greedy. One prefill for both runs (state checkpoint after it): prefill numerics depend on the
                // expert cache's contents (chunked MoE combine order), which differ between the two runs.
                eng.reset()?;
                let r = rows_for(&eng, &ptoks, 0);
                let lg = eng.prefill(&ptoks, &r)?;
                let lg0 = lg.clone();
                eng.state_snapshot()?;
                let p_pos = ptoks.len();
                let mut toks = ptoks.clone();
                let mut x = argmax(&lg);
                let mut plain = vec![x];
                let (ph0, pm0) = eng.cache_stats();
                let t0 = std::time::Instant::now();
                while plain.len() < n {
                    toks.push(x);
                    let r = ngram_rows_at(&cfg, &eng.ngram, &toks, toks.len() - 1);
                    x = argmax(&eng.step(*toks.last().unwrap(), &r)?);
                    plain.push(x);
                }
                let t_plain = t0.elapsed().as_secs_f64();
                let (ph1, pm1) = eng.cache_stats();
                let hit_plain = (ph1 - ph0) as f64 / ((ph1 - ph0) + (pm1 - pm0)).max(1) as f64;
                // Speculative greedy, from the same post-prefill state (BESPOKE_SPEC_REPREFILL=1: prefill again, with
                // the cache as the plain run left it — tests prefill reproducibility too).
                let lg = if std::env::var("BESPOKE_SPEC_REPREFILL").is_ok() {
                    eng.reset()?;
                    let r = rows_for(&eng, &ptoks, 0);
                    eng.prefill(&ptoks, &r)?
                } else {
                    eng.state_restore(p_pos)?;
                    lg0
                };
                let mut toks = ptoks.clone();
                let mut x = argmax(&lg);
                let mut out = vec![x];
                let mut drafts: Vec<u32> = vec![];
                let (mut n_draft, mut n_acc, mut rounds) = (0usize, 0usize, 0usize);
                let (mut t_ver, mut t_mtp, mut t_rb, mut t_rows, mut t_pick) = (0f64, 0f64, 0f64, 0f64, 0f64);
                // BESPOKE_PROF=ev: GPU time per phase over the speculative run (printed per round).
                eng.prof_flush()?;
                if let Some(p) = eng.prof.as_mut() {
                    p.clear();
                }
                // BESPOKE_CUPROF=1: profiler capture range = the measured speculative loop (nsys --capture-range=cudaProfilerApi).
                let cuprof = pass == 1 && ci == 0 && std::env::var("BESPOKE_CUPROF").is_ok();
                if cuprof {
                    bespoke_cuda::profiler(true);
                }
                let t1 = std::time::Instant::now();
                while out.len() < n {
                    rounds += 1;
                    let base = toks.len();
                    let mut rowtoks = vec![x];
                    rowtoks.extend(&drafts);
                    let mut all = toks.clone();
                    all.extend(&rowtoks);
                    let tq = std::time::Instant::now();
                    let r = rows_for(&eng, &all, base);
                    t_rows += tq.elapsed().as_secs_f64();
                    let tv = std::time::Instant::now();
                    let ls = if rowtoks.len() == 1 { vec![eng.step(x, &r[0])?] } else { eng.step_multi2(&rowtoks, &r)? };
                    t_ver += tv.elapsed().as_secs_f64();
                    let tp = std::time::Instant::now();
                    let mut a = 1;
                    let mut next = argmax(&ls[0]);
                    for (j, &d) in drafts.iter().enumerate() {
                        if next != d {
                            break;
                        }
                        out.push(d);
                        n_acc += 1;
                        a += 1;
                        next = argmax(&ls[j + 1]);
                    }
                    t_pick += tp.elapsed().as_secs_f64();
                    let tr = std::time::Instant::now();
                    if rowtoks.len() > 1 {
                        eng.spec_rollback(a)?;
                    }
                    t_rb += tr.elapsed().as_secs_f64();
                    toks.extend(&rowtoks[..a]);
                    out.push(next);
                    x = next;
                    // Next drafts: chained MTP from the last kept row's hidden state and x.
                    drafts.clear();
                    let mut prev = x;
                    let tm = std::time::Instant::now();
                    for i in 0..k {
                        let (tk, p) = eng.mtp_draft(prev, i)?;
                        if p < pmin {
                            break;
                        }
                        prev = tk;
                        drafts.push(prev);
                    }
                    t_mtp += tm.elapsed().as_secs_f64();
                    n_draft += drafts.len();
                }
                out.truncate(n);
                let t_spec = t1.elapsed().as_secs_f64();
                if cuprof {
                    bespoke_cuda::profiler(false);
                }
                eng.prof_flush()?;
                if pass == 1 {
                    if let Some(p) = &eng.prof {
                        let tot: f64 = p.values().sum();
                        let mut v: Vec<(&&str, &f64)> = p.iter().collect();
                        v.sort_by(|a, b| b.1.partial_cmp(a.1).unwrap());
                        let v: Vec<String> = v.iter().map(|(k, ms)| format!("{k} {:.2}", *ms / rounds as f64)).collect();
                        println!("  GPU phases (ms/round, sum {:.2}): {}", tot / rounds as f64, v.join(", "));
                    }
                    let same = out.iter().zip(&plain).take_while(|(a, b)| a == b).count();
                    tot_plain += t_plain;
                    tot_spec += t_spec;
                    tot_rounds += rounds;
                    tot_acc += n_acc;
                    tot_draft += n_draft;
                    print!("{}: ", names[ci]);
                    println!(
                        "plain {:.1} t/s, speculative {:.1} t/s ({:.2}x); {rounds} rounds, {n_draft} drafts, {n_acc} accepted ({:.2}); identical prefix {same}/{n}",
                        n as f64 / t_plain,
                        n as f64 / t_spec,
                        t_plain / t_spec,
                        n_acc as f64 / n_draft.max(1) as f64
                    );
                    println!("  plain decode cache hit rate {:.1} %", 100.0 * hit_plain);
                    println!("  per round: verify {:.1} ms, rollback + MTP fill {:.1} ms, drafting {:.1} ms ({:.1} ms per MTP call), n-gram rows {:.1} ms, host picks {:.1} ms; total {:.1} ms",
                             t_ver * 1e3 / rounds as f64, t_rb * 1e3 / rounds as f64, t_mtp * 1e3 / rounds as f64,
                             t_mtp * 1e3 / (rounds * k).max(1) as f64, t_rows * 1e3 / rounds as f64, t_pick * 1e3 / rounds as f64,
                             t_spec * 1e3 / rounds as f64);
                }
            }
            }
            if names.len() > 1 {
                let toks = (n * names.len()) as f64;
                println!("TOTAL {} cases: plain {:.1} t/s, speculative {:.1} t/s ({:.2}x); {:.2} tokens per round, acceptance {:.2}",
                         names.len(), toks / tot_plain, toks / tot_spec, tot_plain / tot_spec, toks / tot_rounds.max(1) as f64,
                         tot_acc as f64 / tot_draft.max(1) as f64);
            }
            Ok(())
        }
        Cmd::CpuGemvBench { model, tensors, iters, threads } => {
            let ck = bespoke_model::Checkpoint::open(&model)?;
            let lins: Vec<_> = tensors.split(',').map(|t| ck.exl3(t)).collect::<Result<_, _>>()?;
            // Check: CPU gemv vs the reference inner weight on the first tensor.
            let l0 = &lins[0];
            let (k, n) = (l0.in_features, l0.out_features);
            let x: Vec<f32> = (0..k).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect();
            let g = bespoke_exl3::CpuGemv::new(l0.bits);
            let mut y = vec![0f32; n];
            g.gemv(&l0.trellis, k, n, &x, &mut y, 0, n / 16);
            let w = l0.inner_weight();
            let mut maxd = 0f32;
            for c in 0..n {
                let r: f32 = (0..k).map(|i| x[i] * w[i * n + c].to_f32()).sum();
                maxd = maxd.max((r - y[c]).abs() / (r.abs() + 1e-3));
            }
            println!("check vs reference: max rel diff {maxd:.2e}");
            let bytes: usize = lins.iter().map(|l| l.trellis.len() * 2).sum();
            let gs: Vec<_> = lins.iter().map(|l| bespoke_exl3::CpuGemv::new(l.bits)).collect();
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                std::thread::scope(|sc| {
                    for (l, g) in lins.iter().zip(&gs) {
                        let (k, n) = (l.in_features, l.out_features);
                        let tn = n / 16;
                        let per = tn.div_ceil(threads);
                        let xk: Vec<f32> = (0..k).map(|i| (i % 7) as f32 * 0.1).collect();
                        let xk = std::sync::Arc::new(xk);
                        for th in 0..threads {
                            let (a, b) = (th * per, ((th + 1) * per).min(tn));
                            if a >= b {
                                continue;
                            }
                            let xk = xk.clone();
                            sc.spawn(move || {
                                let mut y = vec![0f32; n];
                                g.gemv(&l.trellis, k, n, &xk, &mut y, a, b);
                                std::hint::black_box(&y);
                            });
                        }
                    }
                });
            }
            let dt = t0.elapsed().as_secs_f64() / iters as f64;
            println!("{} tensors, {threads} threads: {:.3} ms per pass ({:.1} GB/s of trellis, {:.2} G weights/s)", lins.len(), dt * 1e3,
                     bytes as f64 / dt / 1e9, lins.iter().map(|l| (l.in_features * l.out_features) as f64).sum::<f64>() / dt / 1e9);
            Ok(())
        }
        #[cfg(feature = "cuda")]
        Cmd::CudaGemvProbe { model, tensor, kernel, iters, threads } => {
            let ck = bespoke_model::Checkpoint::open(&model)?;
            let gpu = bespoke_cuda::Gpu::new(0)?;
            if tensor.contains(',') {
                // Batched v11 (MoE-like): T from BESPOKE_PROBE_T, splits from BESPOKE_PROBE_SPLITS.
                let lins: Vec<_> = tensor.split(',').map(|t| ck.exl3(t)).collect::<Result<_, _>>()?;
                let bytes: usize = lins.iter().map(|l| l.trellis.len() * 2).sum();
                let t: usize = std::env::var("BESPOKE_PROBE_T").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
                let sp: usize = std::env::var("BESPOKE_PROBE_SPLITS").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
                let (us, _) = bespoke_cuda::flashnext::gemv11_batch_probe(&gpu, &lins, iters, t, sp)?;
                println!("{} matrices [{}x{}] T={t} splits={sp}: {us:.1} us ({:.0} GB/s)", lins.len(), lins[0].in_features, lins[0].out_features,
                         bytes as f64 / us / 1e3);
                return Ok(());
            }
            let lin = ck.exl3(&tensor)?;
            let bytes = lin.trellis.len() * 2;
            let (us, g) = bespoke_cuda::flashnext::gemv_probe(&gpu, &lin, &kernel, iters, threads)?;
            println!("{tensor} [{}x{}] {kernel}: {us:.1} us ({:.0} GB/s); gemv alone {g:.1} us ({:.0} GB/s)", lin.in_features, lin.out_features,
                     bytes as f64 / us / 1e3, bytes as f64 / g / 1e3);
            Ok(())
        }
        #[cfg(feature = "cuda")]
        Cmd::GpuSelftest { model, ngram } => {
            let ck = bespoke_model::Checkpoint::open(&model)?;
            let cfg = bespoke_model::flashnext::Config::load(&model)?;
            let gpu = bespoke_cuda::Gpu::new(0)?;
            let store = bespoke_cuda::flashnext::ExpertStore::build(&ck, &cfg)?;
            let ngt = bespoke_model::flashnext::NgramTable::open(&ngram)?;
            let mut eng = bespoke_cuda::flashnext::Engine::new(&gpu, &ck, &store, cfg, ngt, 4096, usize::MAX)?;
            for (name, err) in eng.prefill_selftest()? {
                println!("{err:10.3e}  {name}");
            }
            Ok(())
        }
        #[cfg(feature = "cuda")]
        Cmd::GpuForward { model, ngram, inputs, cases, out, expert_mib, prefill } => gpu_forward(model, ngram, inputs, cases, out, expert_mib, prefill),
        Cmd::Tokenize { model, text } => {
            let tok = bespoke_serve::text::Tokenizer::open(&model)?;
            println!("{}", serde_json::to_string(&tok.encode(&std::fs::read_to_string(&text)?)?)?);
            Ok(())
        }
        Cmd::Render { model, request } => {
            let req: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&request)?)?;
            let tpl = bespoke_serve::text::ChatTemplate::open(&model, None)?;
            let tok = bespoke_serve::text::Tokenizer::open(&model)?;
            let kwargs = req.get("chat_template_kwargs").and_then(|v| v.as_object()).cloned().unwrap_or_default();
            let text = tpl.render(&req["messages"], req.get("tools"), true, &kwargs)?;
            let ids = tok.encode(&text)?;
            println!("{}", serde_json::to_string(&json!({"text": text, "ids": ids}))?);
            Ok(())
        }
        Cmd::NgramRows { model, ngram, inputs, cases } => {
            let cfg = bespoke_model::flashnext::Config::load(&model)?;
            let table = bespoke_model::flashnext::NgramTable::open(&ngram)?;
            let inputs = Inputs::open(&inputs)?;
            let mut rows = std::collections::BTreeSet::new();
            for id in &cases {
                let case = inputs.cases.get(id).ok_or_else(|| anyhow::anyhow!("case {id} not in inputs"))?;
                for r in bespoke_model::flashnext::ngram_rows(&cfg, &table, &case.token_ids) {
                    rows.extend(r);
                }
            }
            for r in rows {
                println!("{r}");
            }
            Ok(())
        }
        Cmd::RefForward { model, ngram, inputs, cases, out } => ref_forward(model, ngram, inputs, cases, out),
        Cmd::Eval { what: Eval::Kl { reference, candidate, inputs, vocab, cases, output } } => {
            eval_kl(reference, candidate, inputs, vocab, cases, output)
        }
    }
}

fn eval_kl(
    reference: PathBuf,
    candidate: PathBuf,
    inputs: PathBuf,
    vocab: PathBuf,
    cases: Option<Vec<String>>,
    output: Option<PathBuf>,
) -> Result<()> {
    let refs = LogitSet::open(&reference, cases.as_deref())?;
    let cands = LogitSet::open(&candidate, cases.as_deref())?;
    let inputs = Inputs::open(&inputs)?;
    let vocab = Vocab::open(&vocab)?;
    let ids: Vec<String> = match cases {
        Some(c) => c,
        None => refs.cases.keys().filter(|k| cands.cases.contains_key(*k)).cloned().collect(),
    };
    ensure!(!ids.is_empty(), "no cases to compare");
    let (mut kl_all, mut ear_all, mut top_all, mut macro_means) = (vec![], vec![], vec![], vec![]);
    let mut out_cases = vec![];
    for id in &ids {
        let input = inputs.cases.get(id).ok_or_else(|| anyhow::anyhow!("case {id} not in inputs"))?;
        let r = refs.cases.get(id).ok_or_else(|| anyhow::anyhow!("case {id} not in reference"))?;
        let c = cands.cases.get(id).ok_or_else(|| anyhow::anyhow!("case {id} not in candidate"))?;
        let s = score_case(input, r, c, &vocab)?;
        eprintln!(
            "{}\tpositions {}\tkl {:.6}\tp99 {:.4}\ttop1 {:.4}\tear {:.5}",
            s.id, s.kld.count, s.kld.mean, s.kld.p99, s.top1_agreement, s.ear.mean
        );
        kl_all.extend(&s.position_kld);
        ear_all.extend(s.rows.iter().map(|r| r.ear));
        top_all.extend(s.rows.iter().map(|r| r.top1));
        if !id.ends_with("_repeat") {
            macro_means.push(s.kld.mean);
        }
        out_cases.push(s);
    }
    let top1 = top_all.iter().filter(|t| **t).count() as f64 / top_all.len() as f64;
    let report = json!({
        "definition": "KL(softmax(reference)||softmax(candidate)), temperature 1, nats; EAR = sum min(p,q)",
        "dtype": "FP64 normalization/accumulation from raw FP32 logits",
        "valid_vocab_size": vocab.ids.len(),
        "vocab_sha256": vocab.sha256,
        "inputs_sha256": inputs.sha256,
        "reference": reference,
        "candidate": candidate,
        "all_rows": Summary::of(&kl_all),
        "all_rows_top1_agreement": top1,
        "all_rows_ear": Summary::of(&ear_all),
        "macro_case_mean_kld": macro_means.iter().sum::<f64>() / macro_means.len() as f64,
        "cases": out_cases,
    });
    let all = Summary::of(&kl_all);
    eprintln!(
        "ALL\tpositions {}\tkl {:.6}\tp99 {:.4}\ttop1 {:.4}\tear {:.5}\tmacro {:.6}",
        all.count,
        all.mean,
        all.p99,
        top1,
        Summary::of(&ear_all).mean,
        report["macro_case_mean_kld"].as_f64().unwrap()
    );
    if let Some(path) = output {
        std::fs::write(path, serde_json::to_string_pretty(&report)? + "\n")?;
    }
    Ok(())
}

fn exl3_compare(a: PathBuf, b: PathBuf, tensor: String) -> Result<()> {
    let ca = bespoke_model::Checkpoint::open(&a)?;
    let cb = bespoke_model::Checkpoint::open(&b)?;
    let la = ca.exl3(&tensor)?;
    let lb = cb.exl3(&tensor)?;
    ensure!(la.in_features == lb.in_features && la.out_features == lb.out_features, "shape mismatch");
    eprintln!(
        "{tensor}: [{} x {}]  a: K={} {:?}  b: K={} {:?}",
        la.in_features,
        la.out_features,
        la.bits.as_f32(),
        la.codebook,
        lb.bits.as_f32(),
        lb.codebook
    );
    let wa = la.weight();
    let wb = lb.weight();
    let (mut dot, mut na, mut nb, mut diff) = (0f64, 0f64, 0f64, 0f64);
    for (x, y) in wa.iter().zip(&wb) {
        let (x, y) = (*x as f64, *y as f64);
        dot += x * y;
        na += x * x;
        nb += y * y;
        diff += (x - y) * (x - y);
    }
    let n = wa.len() as f64;
    let report = json!({
        "tensor": tensor,
        "shape": [la.in_features, la.out_features],
        "bits": [la.bits.as_f32(), lb.bits.as_f32()],
        "cosine": dot / (na.sqrt() * nb.sqrt()),
        "rms_a": (na / n).sqrt(),
        "rms_b": (nb / n).sqrt(),
        "rel_rms_diff": (diff / nb).sqrt(),
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn ref_forward(model: PathBuf, ngram: Option<PathBuf>, inputs: PathBuf, cases: Vec<String>, out: PathBuf) -> Result<()> {
    use bespoke_model::flashnext::{Config, NgramTable, Reference};
    use std::io::Write;
    let ck = bespoke_model::Checkpoint::open(&model)?;
    let cfg = Config::load(&model)?;
    let r = Reference::new(&ck, cfg.clone(), ngram.as_deref().map(NgramTable::open).transpose()?);
    let inputs = Inputs::open(&inputs)?;
    std::fs::create_dir_all(&out)?;
    let mut manifest_cases = vec![];
    for id in &cases {
        let case = inputs.cases.get(id).ok_or_else(|| anyhow::anyhow!("case {id} not in inputs"))?;
        let positions = case.positions();
        let t0 = std::time::Instant::now();
        let mut log = |m: &str| eprintln!("[{id} {:>6.1}s] {m}", t0.elapsed().as_secs_f64());
        let logits = r.forward(&case.token_ids, &mut log)?;
        let mut f = std::io::BufWriter::new(std::fs::File::create(out.join(format!("{id}.f32")))?);
        let mut nonfinite = 0u64;
        for &p in &positions {
            for v in &logits[p] {
                nonfinite += (!v.is_finite()) as u64;
                f.write_all(&v.to_le_bytes())?;
            }
        }
        f.flush()?;
        manifest_cases.push(json!({
            "id": id,
            "logits_file": format!("{id}.f32"),
            "shape": [positions.len(), cfg.vocab_size],
            "nonfinite_count": nonfinite,
            "positions": positions,
        }));
        eprintln!("[{id}] done in {:.1}s, {nonfinite} non-finite", t0.elapsed().as_secs_f64());
        std::fs::write(
            out.join("manifest.json"),
            serde_json::to_string_pretty(&json!({"engine": "bespoke cpu reference", "cases": manifest_cases}))?,
        )?;
    }
    Ok(())
}

#[cfg(feature = "vulkan")]
fn read_counts(p: Option<PathBuf>) -> Result<Option<Vec<Vec<f64>>>> {
    Ok(match p {
        Some(p) => {
            let v: serde_json::Value = serde_json::from_slice(&std::fs::read(&p)?)?;
            Some(serde_json::from_value::<Vec<Vec<f64>>>(v["counts"].clone())?)
        }
        None => None,
    })
}

#[cfg(feature = "vulkan")]
#[allow(clippy::too_many_arguments)]
fn vk_gen(
    model: PathBuf,
    prompts: PathBuf,
    n_tok: usize,
    out: PathBuf,
    device: String,
    vram_gb: f64,
    expert_counts: Option<PathBuf>,
    ctx: usize,
    stages: Option<String>,
) -> Result<()> {
    let ck = bespoke_model::Checkpoint::open(&model)?;
    let cfg = bespoke_model::flashnext::Config::load(&model)?;
    let tok = bespoke_serve::text::Tokenizer::open(&model)?;
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(&prompts)?)?;
    let prompts: Vec<String> = serde_json::from_value(v["prompts"].clone())?;
    let mut eng = bespoke_vulkan::sage::SagePipeline::build(&ck, &cfg, &device, (vram_gb * (1u64 << 30) as f64) as usize, ctx, read_counts(expert_counts)?, stages.as_deref())?;
    eprintln!("[vk] {}", eng.describe());
    std::fs::create_dir_all(&out)?;
    let mut all_times = vec![];
    let mut texts = vec![];
    for (i, p) in prompts.iter().enumerate() {
        let text = format!("<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
        let ids = tok.encode(&text)?;
        eng.reset();
        let mut logits = vec![];
        for &t in &ids {
            logits = eng.step(t)?;
        }
        let mut gen = vec![];
        let mut times = vec![];
        for _ in 0..n_tok {
            let next = logits.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (j, &x)| if x > b.1 { (j, x) } else { b }).0 as u32;
            gen.push(next);
            if next == cfg.eos_token_id || next == 248046 {
                break;
            }
            let ts = std::time::Instant::now();
            logits = eng.step(next)?;
            times.push(ts.elapsed().as_secs_f64());
        }
        let mut s = times.clone();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = s.get(s.len() / 2).copied().unwrap_or(f64::NAN);
        eprintln!("[vk gen {i}] prompt {} tokens, generated {}, decode median {:.1} t/s", ids.len(), gen.len(), 1.0 / med);
        all_times.extend(times);
        texts.push(tok.decode(&gen)?);
    }
    all_times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = all_times[all_times.len() / 2];
    let (route_counts, hit_rate) = eng.route_counts();
    let sel: u64 = route_counts.iter().flatten().sum();
    eprintln!("[vk gen] all: decode median {:.2} ms ({:.1} t/s); VRAM hit rate {:.4}", med * 1e3, 1.0 / med, hit_rate);
    let prof = eng.profile();
    if !prof.is_empty() {
        let steps = sel as f64 / (cfg.num_experts_per_tok * cfg.num_hidden_layers) as f64;
        let tot: f64 = prof.iter().map(|p| p.1).sum();
        eprintln!("[vk gen] GPU {:.2} ms/token (all steps incl. prompt):", tot / steps);
        for (n, ms, c) in &prof {
            eprintln!("    {n:14} {:7.3} ms/token  {:5.1}%  {:6.1} calls/token", ms / steps, 100.0 * ms / tot, *c as f64 / steps);
        }
    }
    std::fs::write(
        out.join("route-counts.json"),
        serde_json::to_string(&json!({"tokens": sel / (cfg.num_experts_per_tok * cfg.num_hidden_layers) as u64, "counts": route_counts}))?,
    )?;
    std::fs::write(out.join("generations.json"), serde_json::to_string_pretty(&json!({"texts": texts}))?)?;
    Ok(())
}

#[cfg(feature = "vulkan")]
#[allow(clippy::too_many_arguments)]
fn vk_forward(
    model: PathBuf,
    inputs: PathBuf,
    cases: Vec<String>,
    out: PathBuf,
    device: String,
    vram_gb: f64,
    ctx: usize,
    expert_counts: Option<PathBuf>,
    prefill: bool,
    stages: Option<String>,
) -> Result<()> {
    use std::io::Write;
    let counts = read_counts(expert_counts)?;
    let ck = bespoke_model::Checkpoint::open(&model)?;
    let cfg = bespoke_model::flashnext::Config::load(&model)?;
    let t0 = std::time::Instant::now();
    let mut eng = bespoke_vulkan::sage::SagePipeline::build(&ck, &cfg, &device, (vram_gb * (1u64 << 30) as f64) as usize, ctx, counts, stages.as_deref())?;
    eprintln!("[vk] loaded in {:.1}s: {}", t0.elapsed().as_secs_f64(), eng.describe());
    let inputs = Inputs::open(&inputs)?;
    std::fs::create_dir_all(&out)?;
    let mut manifest_cases = vec![];
    for id in &cases {
        let case = inputs.cases.get(id).ok_or_else(|| anyhow::anyhow!("case {id} not in inputs"))?;
        let positions = case.positions();
        eng.reset();
        let mut f = std::io::BufWriter::new(std::fs::File::create(out.join(format!("{id}.f32")))?);
        let mut nonfinite = 0u64;
        let mut times = vec![];
        let mut want = positions.iter().peekable();
        let first = positions[0];
        let mut pre: Option<Vec<f32>> = None;
        if prefill {
            let ts = std::time::Instant::now();
            pre = Some(eng.prefill(&case.token_ids[..=first])?);
            let dt = ts.elapsed().as_secs_f64();
            eprintln!("[vk {id}] prefill {} tokens in {:.1} ms ({:.0} t/s)", first + 1, dt * 1e3, (first + 1) as f64 / dt);
        }
        for (p, &t) in case.token_ids.iter().enumerate() {
            if want.peek().is_none() {
                break;
            }
            if prefill && p < first {
                continue;
            }
            let ts = std::time::Instant::now();
            let logits = if prefill && p == first { pre.take().unwrap() } else { eng.step(t)? };
            times.push(ts.elapsed().as_secs_f64());
            if want.peek() == Some(&&p) {
                want.next();
                for v in &logits {
                    nonfinite += (!v.is_finite()) as u64;
                    f.write_all(&v.to_le_bytes())?;
                }
            }
        }
        f.flush()?;
        let mut s = times[times.len().min(3)..].to_vec();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = s.get(s.len() / 2).copied().unwrap_or(f64::NAN);
        eprintln!("[vk {id}] {} steps, median {:.2} ms/token ({:.1} t/s), {} dispatches/token, {nonfinite} non-finite", times.len(), med * 1e3, 1.0 / med, eng.dispatches());
        let prof = eng.profile();
        if !prof.is_empty() {
            let tot: f64 = prof.iter().map(|p| p.1).sum();
            let steps = times.len() as f64;
            eprintln!("[vk {id}] GPU {:.2} ms/token:", tot / steps);
            for (n, ms, c) in &prof {
                eprintln!("    {n:14} {:7.3} ms/token  {:5.1}%  {:6.1} calls/token", ms / steps, 100.0 * ms / tot, *c as f64 / steps);
            }
        }
        manifest_cases.push(json!({
            "id": id, "logits_file": format!("{id}.f32"), "shape": [positions.len(), cfg.vocab_size],
            "nonfinite_count": nonfinite, "positions": positions,
        }));
        std::fs::write(out.join("manifest.json"), serde_json::to_string_pretty(&json!({"engine": "bespoke vulkan sage", "cases": manifest_cases}))?)?;
    }
    let (route_counts, hit_rate) = eng.route_counts();
    let sel: u64 = route_counts.iter().flatten().sum();
    eprintln!("[vk] expert selections {sel}, VRAM hit rate {:.4}", hit_rate);
    std::fs::write(
        out.join("route-counts.json"),
        serde_json::to_string(&json!({"tokens": sel / (cfg.num_experts_per_tok * cfg.num_hidden_layers) as u64, "counts": route_counts}))?,
    )?;
    Ok(())
}

#[cfg(feature = "cuda")]
fn cuda_check(model: PathBuf, tensors: Vec<String>) -> Result<()> {
    let ck = bespoke_model::Checkpoint::open(&model)?;
    let gpu = bespoke_cuda::Gpu::new(0)?;
    for t in &tensors {
        let lin = ck.exl3(t)?;
        let lut = bespoke_exl3::Lut::new(lin.codebook);
        let cpu = lin.inner_weight_lut(&lut);
        let dev = gpu.exl3_reconstruct(&lin)?;
        let gpu_w = gpu.stream.clone_dtoh(&dev)?;
        let mismatches = cpu.iter().zip(&gpu_w).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        // Mat-vec on 3 pseudo-random rows.
        let xs: Vec<Vec<f32>> = (0..3)
            .map(|r| (0..lin.in_features).map(|i| ((i * 7919 + r * 104729) % 1000) as f32 / 500.0 - 1.0).collect())
            .collect();
        let yc = cpu_matvec(&lin, &cpu, &xs);
        let yg = gpu.exl3_matvec(&lin, &dev, &xs)?;
        let (mut num, mut den) = (0f64, 0f64);
        for (a, b) in yc.iter().flatten().zip(yg.iter().flatten()) {
            num += ((a - b) as f64).powi(2);
            den += (*a as f64).powi(2);
        }
        println!(
            "{t}: [{}x{}] K={} reconstruct mismatches {mismatches}/{}  matvec rel err {:.2e}",
            lin.in_features,
            lin.out_features,
            lin.bits.as_f32(),
            cpu.len(),
            (num / den).sqrt()
        );
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn cpu_matvec(lin: &bespoke_exl3::Linear, inner: &[half::f16], xs: &[Vec<f32>]) -> Vec<Vec<f32>> {
    xs.iter().map(|x| lin.matvec(x, inner)).collect()
}

#[cfg(feature = "cuda")]
fn gpu_forward(model: PathBuf, ngram: PathBuf, inputs: PathBuf, cases: Vec<String>, out: PathBuf, expert_mib: usize, prefill: bool) -> Result<()> {
    use bespoke_model::flashnext::{ngram_rows, Config, NgramTable};
    use std::io::Write;
    let ck = bespoke_model::Checkpoint::open(&model)?;
    let cfg = Config::load(&model)?;
    let gpu = bespoke_cuda::Gpu::new(0)?;
    let inputs = Inputs::open(&inputs)?;
    std::fs::create_dir_all(&out)?;
    let t_store = std::time::Instant::now();
    let store = bespoke_cuda::flashnext::ExpertStore::build(&ck, &cfg)?;
    eprintln!("expert store: {:.1} GiB pinned in {:.1}s", store.bytes() as f64 / (1u64 << 30) as f64, t_store.elapsed().as_secs_f64());
    let mut manifest_cases = vec![];
    let max_len = cases.iter().filter_map(|id| inputs.cases.get(id)).map(|c| c.token_ids.len()).max().unwrap_or(1);
    let t0 = std::time::Instant::now();
    // One engine for all cases (state reset between cases; the expert cache stays warm, as in serving).
    let mut eng = bespoke_cuda::flashnext::Engine::new(&gpu, &ck, &store, cfg.clone(), NgramTable::open(&ngram)?, max_len + 8, expert_mib << 20)?;
    eprintln!("engine ready in {:.1}s", t0.elapsed().as_secs_f64());
    for id in &cases {
        let case = inputs.cases.get(id).ok_or_else(|| anyhow::anyhow!("case {id} not in inputs"))?;
        eng.reset()?;
        if let Some(p) = eng.prof.as_mut() {
            p.clear();
        }
        let rows = ngram_rows(&cfg, &eng.ngram, &case.token_ids);
        let positions = case.positions();
        let mut all = vec![];
        let t1 = std::time::Instant::now();
        if prefill {
            // Logits only where scored (the head over every row would dominate the timing).
            let got = eng.prefill_at(&case.token_ids, &rows, &positions)?;
            all = vec![vec![]; case.token_ids.len()];
            for (&p, l) in positions.iter().zip(got) {
                all[p] = l;
            }
        } else {
            for (i, &t) in case.token_ids.iter().enumerate() {
                all.push(eng.step(t, &rows[i])?);
            }
        }
        let secs = t1.elapsed().as_secs_f64();
        let mut f = std::io::BufWriter::new(std::fs::File::create(out.join(format!("{id}.f32")))?);
        let mut nonfinite = 0u64;
        for &p in &positions {
            for v in &all[p] {
                nonfinite += (!v.is_finite()) as u64;
                f.write_all(&v.to_le_bytes())?;
            }
        }
        f.flush()?;
        eprintln!("[{id}] {} tokens in {secs:.1}s ({:.2} t/s), {nonfinite} non-finite", case.token_ids.len(), case.token_ids.len() as f64 / secs);
        let (hits, misses) = eng.cache_stats();
        eprintln!("[{id}] expert cache hit rate {:.1} % ({hits} hits, {misses} misses)", 100.0 * hits as f64 / (hits + misses).max(1) as f64);
        if let Some(p) = &eng.prof {
            let n = case.token_ids.len() as f64;
            let total: f64 = p.values().sum();
            for (k, v) in p {
                eprintln!("  prof {k:>14}: {:8.2} ms/token  {:5.1} %", v / n, 100.0 * v / total);
            }
        }
        manifest_cases.push(json!({"id": id, "logits_file": format!("{id}.f32"), "shape": [positions.len(), cfg.vocab_size],
            "nonfinite_count": nonfinite, "positions": positions}));
        std::fs::write(out.join("manifest.json"), serde_json::to_string_pretty(&json!({"engine": "bespoke gpu (plain kernels)", "cases": manifest_cases}))?)?;
    }
    Ok(())
}

#[cfg(feature = "cuda")]
struct GpuBackend<'a> {
    eng: bespoke_cuda::flashnext::Engine<'a>,
    toks: Vec<u32>,
    /// The MTP drafter has a hidden state to start from (a decode step or verify ran since the last prefill / reset).
    spec_ready: bool,
    /// Rows fed by the last verify.
    last_verify: usize,
    /// Tokens of the verify being drafted (n-gram read-ahead).
    pending: Vec<u32>,
}

#[cfg(feature = "cuda")]
impl bespoke_serve::Backend for GpuBackend<'_> {
    fn reset(&mut self) -> Result<()> {
        self.toks.clear();
        self.spec_ready = false;
        self.eng.reset()
    }
    fn step(&mut self, token: u32) -> Result<Vec<f32>> {
        self.toks.push(token);
        let ids = bespoke_model::flashnext::ngram_rows_at(&self.eng.cfg, &self.eng.ngram, &self.toks, self.toks.len() - 1);
        self.spec_ready = true;
        self.eng.step(token, &ids)
    }
    fn spec_k(&self) -> usize {
        if !self.eng.has_mtp() {
            return 0;
        }
        std::env::var("BESPOKE_SPEC_K").ok().and_then(|v| v.parse().ok()).unwrap_or(2).min(7)
    }
    fn draft(&mut self, last: u32, k: usize) -> Result<Vec<u32>> {
        if !self.spec_ready {
            return Ok(vec![]);
        }
        let pmin: f32 = std::env::var("BESPOKE_SPEC_PMIN").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0);
        let mut out = vec![];
        let mut prev = last;
        for i in 0..k {
            let (t, p) = self.eng.mtp_draft(prev, i)?;
            if p < pmin {
                break;
            }
            out.push(t);
            prev = t;
        }
        Ok(out)
    }
    fn draft_topk(&mut self, prev: u32, offset: usize) -> Result<Option<Vec<(u32, f32)>>> {
        if !self.spec_ready || !self.eng.has_mtp() {
            return Ok(None);
        }
        // The coming verify's row `offset` is `prev`: read its n-gram rows ahead while the GPU drafts.
        if offset == 0 {
            self.pending.clear();
        }
        self.pending.push(prev);
        {
            let mut all = self.toks.clone();
            all.extend_from_slice(&self.pending);
            let ids = bespoke_model::flashnext::ngram_rows_at(&self.eng.cfg, &self.eng.ngram, &all, all.len() - 1);
            self.eng.ngram.prefetch(ids);
        }
        Ok(Some(self.eng.mtp_draft_topk(prev, offset)?))
    }
    fn verify(&mut self, toks: &[u32]) -> Result<Vec<Vec<f32>>> {
        let start = self.toks.len();
        self.toks.extend_from_slice(toks);
        let ids: Vec<Vec<u64>> = (start..self.toks.len())
            .map(|i| bespoke_model::flashnext::ngram_rows_at(&self.eng.cfg, &self.eng.ngram, &self.toks, i))
            .collect();
        self.last_verify = toks.len();
        self.spec_ready = true;
        if toks.len() == 1 {
            return Ok(vec![self.eng.step(toks[0], &ids[0])?]);
        }
        self.eng.step_multi2(toks, &ids)
    }
    fn accept(&mut self, keep: usize) -> Result<()> {
        if self.last_verify > 1 {
            self.eng.spec_rollback(keep)?;
        }
        let drop = self.last_verify - keep;
        self.toks.truncate(self.toks.len() - drop);
        Ok(())
    }
    fn tokens(&self) -> &[u32] {
        &self.toks
    }
    fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        // Short continuations through the decode path in batched steps of up to 8 rows (bit-identical to single
        // steps); longer prompts through the batched prefill.
        let min_pf: usize = std::env::var("BESPOKE_PF_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(32);
        if tokens.len() < min_pf {
            let mut l = vec![];
            for ch in tokens.chunks(8) {
                if ch.len() == 1 {
                    l = self.step(ch[0])?;
                    continue;
                }
                let start = self.toks.len();
                self.toks.extend_from_slice(ch);
                let ids: Vec<Vec<u64>> = (start..self.toks.len())
                    .map(|i| bespoke_model::flashnext::ngram_rows_at(&self.eng.cfg, &self.eng.ngram, &self.toks, i))
                    .collect();
                self.spec_ready = true;
                self.eng.mtp_flush_pend(ch[0])?;
                l = self.eng.step_multi2(ch, &ids)?.pop().unwrap();
                // Keep every row; this also writes the MTP KV of the rows but the last.
                self.eng.spec_rollback(ch.len())?;
            }
            return Ok(l);
        }
        let start = self.toks.len();
        self.toks.extend_from_slice(tokens);
        let ids: Vec<Vec<u64>> = (start..self.toks.len())
            .map(|i| bespoke_model::flashnext::ngram_rows_at(&self.eng.cfg, &self.eng.ngram, &self.toks, i))
            .collect();
        self.spec_ready = false;
        self.eng.prefill(tokens, &ids)
    }
    fn prefill_ckpt(&mut self, tokens: &[u32], at: &[usize]) -> Result<Vec<f32>> {
        // Short inputs: the decode-path default (segments + snapshots). Long: one prefill pass with mid-pass checkpoints.
        let min_pf: usize = std::env::var("BESPOKE_PF_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(32);
        if tokens.len() < min_pf || self.toks.len() != self.eng.pos {
            let p0 = self.toks.len();
            let mut at: Vec<usize> = at.iter().copied().filter(|&a| a > p0 && a <= p0 + tokens.len()).collect();
            at.sort_unstable();
            let (mut i, mut last) = (0usize, vec![]);
            for a in at {
                let j = a - p0;
                if j > i {
                    last = self.prefill(&tokens[i..j])?;
                    i = j;
                }
                self.snapshot()?;
            }
            if i < tokens.len() {
                last = self.prefill(&tokens[i..])?;
            }
            return Ok(last);
        }
        let start = self.toks.len();
        self.toks.extend_from_slice(tokens);
        let ids: Vec<Vec<u64>> = (start..self.toks.len())
            .map(|i| bespoke_model::flashnext::ngram_rows_at(&self.eng.cfg, &self.eng.ngram, &self.toks, i))
            .collect();
        self.spec_ready = false;
        self.eng.prefill_ckpt(tokens, &ids, at)
    }
    fn snapshot(&mut self) -> Result<()> {
        if self.toks.len() == self.eng.pos {
            self.eng.state_snapshot()?;
        }
        Ok(())
    }
    fn checkpoints(&self) -> Vec<usize> {
        self.eng.state_snapshots().into_iter().filter(|&p| p > 0 && p <= self.toks.len()).collect()
    }
    fn export_checkpoint(&mut self, pos: usize) -> Result<Option<Vec<u8>>> {
        Ok(Some(self.eng.export_checkpoint(pos)?))
    }
    fn import_checkpoint(&mut self, tokens: &[u32], data: &[u8]) -> Result<()> {
        let pos = self.eng.import_checkpoint(data)?;
        anyhow::ensure!(pos == tokens.len(), "checkpoint position {pos} != {} tokens", tokens.len());
        self.toks = tokens.to_vec();
        self.spec_ready = false;
        Ok(())
    }
    fn restore(&mut self, prompt: &[u32], max_pos: usize) -> Result<usize> {
        let best = self
            .eng
            .state_snapshots()
            .into_iter()
            .filter(|&p| p > 0 && p <= max_pos && p <= self.toks.len() && self.toks[..p] == prompt[..p])
            .max();
        match best {
            Some(p) => {
                self.eng.state_restore(p)?;
                self.toks.truncate(p);
                self.spec_ready = false;
                Ok(p)
            }
            None => {
                self.toks.clear();
                self.spec_ready = false;
                self.eng.reset()?;
                Ok(0)
            }
        }
    }
}

/// Run the OpenAI server around an engine thread. `engine` builds the backend on its own thread (engines borrow
/// the checkpoint they load), reports readiness, then serves jobs.
#[cfg(any(feature = "cuda", feature = "vulkan"))]
fn start_server<F>(model: &std::path::Path, name: String, addr: String, ctx: usize, max_tokens: usize, thinking: bool, engine: F) -> Result<()>
where
    F: FnOnce(std::sync::mpsc::Receiver<bespoke_serve::server::Job>, &dyn Fn()) -> Result<()> + Send + 'static,
{
    use bespoke_serve::server::{serve, AppState};
    use bespoke_serve::text::{ChatTemplate, Tokenizer};
    let tok = Tokenizer::open(model)?;
    let tpl = ChatTemplate::open(model, None)?;
    let eos_ids: Vec<u32> = ["<|im_end|>", "<|endoftext|>"].iter().filter_map(|t| tok.token_id(t)).collect();
    // Grammar support (constrained decoding) is built while the engine loads; logits width = config vocab_size.
    let grammar_thread = {
        let model = model.to_path_buf();
        let eos = eos_ids.clone();
        std::thread::spawn(move || -> Option<std::sync::Arc<bespoke_serve::constrain::GrammarFactory>> {
            let cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(model.join("config.json")).ok()?).ok()?;
            let nv = cfg.get("text_config").unwrap_or(&cfg).get("vocab_size")?.as_u64()? as usize;
            let bytes = std::fs::read(model.join("tokenizer.json")).ok()?;
            match bespoke_serve::constrain::GrammarFactory::new(&bytes, nv, &eos) {
                Ok(g) => Some(std::sync::Arc::new(g)),
                Err(e) => {
                    eprintln!("[serve] constrained decoding unavailable: {e:#}");
                    None
                }
            }
        })
    };
    let (jtx, jrx) = std::sync::mpsc::channel();
    let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<(), String>>();
    std::thread::spawn(move || {
        let rt = ready_tx.clone();
        let ready = move || {
            let _ = rt.send(Ok(()));
        };
        if let Err(e) = engine(jrx, &ready) {
            let _ = ready_tx.send(Err(format!("{e:#}")));
        }
    });
    ready_rx.recv()?.map_err(|e| anyhow::anyhow!("engine failed to start: {e}"))?;
    let state = std::sync::Arc::new(AppState {
        model_name: name,
        tpl,
        tok,
        jobs: std::sync::Mutex::new(jtx),
        eos_ids,
        defaults: bespoke_serve::sampler::SamplerParams::default(),
        default_max_tokens: max_tokens,
        default_thinking: thinking,
        n_ctx: ctx,
        grammar: grammar_thread.join().ok().flatten(),
    });
    eprintln!("[serve] listening on {addr}");
    tokio::runtime::Runtime::new()?.block_on(serve(state, &addr))
}

#[cfg(feature = "cuda")]
fn serve(model: PathBuf, ngram: PathBuf, addr: String, name: String, ctx: usize, max_tokens: usize, thinking: bool) -> Result<()> {
    let m2 = model.clone();
    start_server(&model, name, addr, ctx, max_tokens, thinking, move |jrx, ready| {
        let ck = bespoke_model::Checkpoint::open(&m2)?;
        let cfg = bespoke_model::flashnext::Config::load(&m2)?;
        let gpu = bespoke_cuda::Gpu::new(0)?;
        let store = bespoke_cuda::flashnext::ExpertStore::build(&ck, &cfg)?;
        let ngt = bespoke_model::flashnext::NgramTable::open(&ngram)?;
        let eng = bespoke_cuda::flashnext::Engine::new(&gpu, &ck, &store, cfg, ngt, ctx, usize::MAX)?;
        let mut backend = GpuBackend { eng, toks: vec![], spec_ready: false, last_verify: 0, pending: vec![] };
        ready();
        bespoke_serve::server::worker_loop(&mut backend, jrx);
        Ok(())
    })
}

/// The Strata engine protocol on stdin/stdout (WORKPLAN 1.5). Everything else this process prints goes to stderr
/// (Strata's server logs it).
#[cfg(feature = "cuda")]
fn strata_engine(model: PathBuf, ngram: PathBuf, ctx: usize) -> Result<()> {
    let tok = bespoke_serve::text::Tokenizer::open(&model)?;
    let eos_ids: Vec<u32> = ["<|im_end|>", "<|endoftext|>"].iter().filter_map(|t| tok.token_id(t)).collect();
    let im_start = tok.token_id("<|im_start|>");
    let ck = bespoke_model::Checkpoint::open(&model)?;
    let cfg = bespoke_model::flashnext::Config::load(&model)?;
    let gpu = bespoke_cuda::Gpu::new(0)?;
    let store = bespoke_cuda::flashnext::ExpertStore::build(&ck, &cfg)?;
    let ngt = bespoke_model::flashnext::NgramTable::open(&ngram)?;
    let eng = bespoke_cuda::flashnext::Engine::new(&gpu, &ck, &store, cfg, ngt, ctx, usize::MAX)?;
    let mut backend = GpuBackend { eng, toks: vec![], spec_ready: false, last_verify: 0, pending: vec![] };
    let spec = bespoke_serve::Backend::spec_k(&backend);
    let info = vec![
        ("engine".to_string(), "bespoke".to_string()),
        ("version".to_string(), env!("CARGO_PKG_VERSION").to_string()),
        ("kv".to_string(), "fp16".to_string()),
        ("spec".to_string(), spec.to_string()),
        ("max_context".to_string(), ctx.to_string()),
    ];
    bespoke_serve::strata::run(&mut backend, &info, ctx, eos_ids, im_start);
    Ok(())
}

#[cfg(feature = "vulkan")]
struct VkBackend<'a> {
    eng: bespoke_vulkan::sage::SagePipeline<'a>,
}

#[cfg(feature = "vulkan")]
impl bespoke_serve::Backend for VkBackend<'_> {
    fn reset(&mut self) -> Result<()> {
        self.eng.reset();
        Ok(())
    }
    fn step(&mut self, token: u32) -> Result<Vec<f32>> {
        self.eng.step(token)
    }
    fn tokens(&self) -> &[u32] {
        self.eng.tokens()
    }
    fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        // Batched prefill (one submission per layer boundary) wins from a few tokens on.
        if tokens.len() < 4 {
            let mut l = vec![];
            for &t in tokens {
                l = self.eng.step(t)?;
            }
            return Ok(l);
        }
        self.eng.prefill(tokens)
    }
    fn snapshot(&mut self) -> Result<()> {
        self.eng.snapshot()
    }
    fn restore(&mut self, prompt: &[u32], max_pos: usize) -> Result<usize> {
        self.eng.restore(prompt, max_pos)
    }
}

#[cfg(feature = "vulkan")]
#[allow(clippy::too_many_arguments)]
fn vk_serve(
    model: PathBuf,
    addr: String,
    name: String,
    ctx: usize,
    max_tokens: usize,
    thinking: bool,
    device: String,
    vram_gb: f64,
    expert_counts: Option<PathBuf>,
    stages: Option<String>,
) -> Result<()> {
    let m2 = model.clone();
    let counts = read_counts(expert_counts)?;
    start_server(&model, name, addr, ctx, max_tokens, thinking, move |jrx, ready| {
        let ck = bespoke_model::Checkpoint::open(&m2)?;
        let cfg = bespoke_model::flashnext::Config::load(&m2)?;
        let eng = bespoke_vulkan::sage::SagePipeline::build(&ck, &cfg, &device, (vram_gb * (1u64 << 30) as f64) as usize, ctx, counts, stages.as_deref())?;
        eprintln!("[vk] {}", eng.describe());
        let mut backend = VkBackend { eng };
        ready();
        bespoke_serve::server::worker_loop(&mut backend, jrx);
        Ok(())
    })
}
