//! `vene-flashnext-cuda`: the Flash Next core for VENE (DESIGN 1b, WORKPLAN P0.2). `serve` is the contract endpoint the
//! shell launches; the rest are the engine's evaluation / profiling tools (and the oracle commands, shared with the
//! `bespoke` CLI). Split from the old `bespoke` CLI on 2026-11-09 (its CUDA commands).

use anyhow::{ensure, Result};
use bespoke_oracle::{score_case, Inputs, LogitSet, Summary, Vocab};
use clap::{Parser, Subcommand};
use serde_json::json;
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "vene-flashnext-cuda", version, about = "Bespoke core: Qwen3.8 Flash Next on VENE (CUDA)")]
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
    CudaCheck {
        #[arg(long)]
        model: PathBuf,
        /// EXL3 tensor prefixes to check.
        #[arg(long, value_delimiter = ',')]
        tensors: Vec<String>,
    },
    /// Serve the model over the OpenAI API (needs `--features cuda`).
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
    CudaHandoffProbe {
        #[arg(long, default_value_t = 2560)]
        n: usize,
        #[arg(long, default_value_t = 4800)]
        iters: usize,
    },
    /// MTP draft quality, teacher-forced: at each position the draft for t+2 (from the step's hidden state and the
    /// true token t+1) vs the main model's own argmax at t+2 (greedy acceptance) and vs the text.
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
        /// Prefill the first `from` tokens, then score (drafter acceptance at depth, WORKPLAN D.S.W13 A1.1).
        #[arg(long, default_value_t = 0)]
        from: usize,
    },
    /// NLL of the true next token by position (WORKPLAN D.S.W13 A2.1): one prefill pass over a long case, logits at
    /// every `stride`-th position, mean NLL per `bin` positions; `--decode N` also steps N tokens after the prefill
    /// at the end and reports their NLL (prefill vs decode path at depth).
    GpuNll {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        ngram: PathBuf,
        #[arg(long)]
        inputs: PathBuf,
        #[arg(long)]
        case: String,
        #[arg(long, default_value_t = 64)]
        stride: usize,
        #[arg(long, default_value_t = 4096)]
        bin: usize,
        #[arg(long, default_value_t = 0)]
        max: usize,
        #[arg(long, default_value_t = 0)]
        decode: usize,
    },
    /// step_multi vs sequential steps: speed for T = 1..5 and logit agreement (needs `--features cuda`).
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
    /// Mid-pass checkpoint check (cuda LOG L-065): prefill a case's prompt (a) to `len - back` tokens, snapshot, the rest;
    /// (b) in one pass with the checkpoint at the same position; compares the exported checkpoints and the last logits.
    /// Draft-head subset for the MTP drafter (cuda LOG L-067, Strata's method): the main head's rows for the token
    /// ids in VOCAB (int32 LE), reconstructed from EXL3 and stored as int8 with an f16 scale per 32 weights; the
    /// engine loads it with BESPOKE_MTP_DHEAD=OUT. File: b"BDH1", u32 n, u32 in, i32 ids[n], i8 q[n*in], f16 s[n*in/32].
    MakeDraftHead {
        #[arg(long)]
        model: PathBuf,
        /// int32 token ids (Strata's draft_vocab.bin); "all" = the whole vocabulary
        #[arg(long)]
        vocab: PathBuf,
        #[arg(long)]
        out: PathBuf,
        /// 8 (int8, "BDH1") or 4 (int4, "BDH4"), f16 scale per 32 weights
        #[arg(long, default_value_t = 8)]
        bits: u32,
    },
    GpuCkptCheck {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        ngram: PathBuf,
        #[arg(long)]
        inputs: PathBuf,
        #[arg(long)]
        case: String,
        #[arg(long, default_value_t = 2000)]
        prompt: usize,
        /// Tokens after the checkpoint.
        #[arg(long, default_value_t = 7)]
        back: usize,
        /// A second, earlier checkpoint this many tokens before the end (0: none).
        #[arg(long, default_value_t = 0)]
        back2: usize,
    },
    /// Greedy speculative decoding (MTP drafts, step_multi2 verify, rollback) vs plain greedy decoding: outputs must
    /// match token for token; reports speed and acceptance (needs `--features cuda`, BESPOKE_MTP=1).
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
    GpuSelftest {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        ngram: PathBuf,
    },
    /// Run the GPU engine token by token over cases and write logit files (needs `--features cuda`).
    /// GEMV harness (decode gap): the decode GEMV shapes on real weights in isolation, with memory / decode ceilings.
    GpuGemvBench {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        ngram: PathBuf,
        #[arg(long, default_value_t = 200)]
        reps: usize,
        #[arg(long, default_value_t = 10)]
        layer: usize,
        #[arg(long, default_value_t = 25)]
        experts: usize,
    },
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
    /// Tokenize a text file and write every n-gram table row id it needs (u64 LE, heads per token in order): input to
    /// tools/ngram_hot.py, which ranks rows for the hot set (cuda L-161).
    NgramIds {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        ngram: PathBuf,
        #[arg(long)]
        text: PathBuf,
        #[arg(long)]
        out: PathBuf,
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
        Cmd::CudaCheck { model, tensors } => cuda_check(model, tensors),
        Cmd::Serve { model, ngram, addr, name, ctx, max_tokens, thinking } => serve(model, ngram, addr, name, ctx, max_tokens, thinking),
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
        Cmd::CudaHandoffProbe { n, iters } => bespoke_cuda::handoff::probe(&bespoke_cuda::Gpu::new(0)?, n, iters),
        Cmd::GpuNll { model, ngram, inputs, case, stride, bin, max, decode } => {
            use bespoke_model::flashnext::{ngram_rows, Config, NgramTable};
            let ck = bespoke_model::Checkpoint::open(&model)?;
            let cfg = Config::load(&model)?;
            let gpu = bespoke_cuda::Gpu::new(0)?;
            let store = bespoke_cuda::flashnext::ExpertStore::build(&ck, &cfg)?;
            let inputs = Inputs::open(&inputs)?;
            let c = inputs.cases.get(&case).ok_or_else(|| anyhow::anyhow!("case {case} not in inputs"))?;
            let n = if max > 0 { c.token_ids.len().min(max) } else { c.token_ids.len() };
            let toks = &c.token_ids[..n];
            let ctx = n + decode + 16;
            let mut eng = bespoke_cuda::flashnext::Engine::new(&gpu, &ck, &store, cfg.clone(), NgramTable::open(&ngram)?, ctx, usize::MAX)?;
            let rows = ngram_rows(&cfg, &eng.ngram, toks);
            let nll = |l: &[f32], t: u32| -> f64 {
                let m = l.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)) as f64;
                let z: f64 = l.iter().map(|&v| (v as f64 - m).exp()).sum();
                m + z.ln() - l[t as usize] as f64
            };
            // Prefill path: the first n - decode tokens in one prefill, logits at every stride-th position.
            let np = n - decode;
            let want: Vec<usize> = (0..np - 1).step_by(stride.max(1)).collect();
            let t0 = std::time::Instant::now();
            let lg = eng.prefill_at(&toks[..np], &rows[..np], &want)?;
            eprintln!("prefill {np} tokens in {:.1} s", t0.elapsed().as_secs_f64());
            let nb = (np + bin - 1) / bin;
            let (mut sum, mut cnt) = (vec![0f64; nb], vec![0usize; nb]);
            for (k, &p) in want.iter().enumerate() {
                let v = nll(&lg[k], toks[p + 1]);
                sum[p / bin] += v;
                cnt[p / bin] += 1;
            }
            println!("case {case}: prefill path, mean NLL of the next token per {bin}-position bin (stride {stride})");
            for b in 0..nb {
                if cnt[b] > 0 {
                    println!("  {:>7}..{:<7} n {:>4}  nll {:.4}", b * bin, ((b + 1) * bin).min(np), cnt[b], sum[b] / cnt[b] as f64);
                }
            }
            if decode > 0 {
                // Prefill vs decode on the same positions (A2): the whole document through one prefill with logits at the
                // last `decode` positions, then a fresh prefill of the first np tokens and those positions decoded.
                let tail: Vec<usize> = (np - 1..n - 1).collect();
                eng.reset()?;
                let lp = eng.prefill_at(&toks[..n], &rows[..n], &tail)?;
                eng.reset()?;
                eng.prefill(&toks[..np - 1], &rows[..np - 1])?;
                let (mut sp, mut sd, mut agree, mut dmax) = (0f64, 0f64, 0usize, 0f64);
                let am = |l: &[f32]| l.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |b, (i, &v)| if v > b.1 { (i, v) } else { b }).0;
                for (k, &p) in tail.iter().enumerate() {
                    let l = eng.step(toks[p], &rows[p])?;
                    let (a, b) = (nll(&lp[k], toks[p + 1]), nll(&l, toks[p + 1]));
                    sp += a;
                    sd += b;
                    dmax = dmax.max((a - b).abs());
                    agree += (am(&lp[k]) == am(&l)) as usize;
                }
                println!("  positions {}..{}: prefill-path NLL {:.4}, decode-path NLL {:.4}, max |diff| {:.4}, argmax agree {}/{}",
                         np - 1, n - 1, sp / decode as f64, sd / decode as f64, dmax, agree, decode);
            }
            Ok(())
        }
        Cmd::GpuMtpEval { model, ngram, inputs, cases, max, from } => {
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
                let n = toks.len().min(from + max + 2);
                ensure!(from + 2 < n, "case {id}: {} tokens, --from {from}", toks.len());
                if from > 0 {
                    // Depth (A1.1): the prefix through the batched prefill; the MTP layer's KV of the prefix comes with it.
                    eng.prefill(&toks[..from], &rows[..from])?;
                }
                let mut draft: Option<u32> = None;
                let (mut t_main, mut t_mtp) = (0f64, 0f64);
                let (mut ct, mut cm, mut cx) = (0usize, 0usize, 0usize);
                for p in from..n - 1 {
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
                    t_main * 1e3 / (n - 1 - from) as f64,
                    t_mtp * 1e3 / (n - 1 - from) as f64
                );
                tot += ct;
                acc_model += cm;
                acc_text += cx;
            }
            println!("all: {tot} drafts, acceptance vs model argmax {:.3}, vs text {:.3}", acc_model as f64 / tot.max(1) as f64, acc_text as f64 / tot.max(1) as f64);
            Ok(())
        }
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
        Cmd::MakeDraftHead { model, vocab, out, bits } => make_draft_head(model, vocab, out, bits),
        Cmd::GpuCkptCheck { model, ngram, inputs, case, prompt, back, back2 } => {
            use bespoke_model::flashnext::{ngram_rows_at, Config, NgramTable};
            let ck = bespoke_model::Checkpoint::open(&model)?;
            let cfg = Config::load(&model)?;
            let gpu = bespoke_cuda::Gpu::new(0)?;
            let store = bespoke_cuda::flashnext::ExpertStore::build(&ck, &cfg)?;
            let inputs = Inputs::open(&inputs)?;
            let c = inputs.cases.get(&case).ok_or_else(|| anyhow::anyhow!("case {case} not in inputs"))?;
            let toks: Vec<u32> = c.token_ids[..prompt.min(c.token_ids.len())].to_vec();
            let mut eng = bespoke_cuda::flashnext::Engine::new(&gpu, &ck, &store, cfg.clone(), NgramTable::open(&ngram)?, toks.len() + 64, usize::MAX)?;
            let ids: Vec<Vec<u64>> = (0..toks.len()).map(|i| ngram_rows_at(&cfg, &eng.ngram, &toks, i)).collect();
            let at = toks.len() - back;
            let at0 = (back2 > back).then(|| toks.len() - back2);
            // (a) segmented
            eng.reset()?;
            let mut prev = 0;
            for c in at0.into_iter().chain([at]) {
                eng.prefill(&toks[prev..c], &ids[prev..c])?;
                eng.state_snapshot()?;
                prev = c;
            }
            let la = eng.prefill(&toks[at..], &ids[at..])?;
            let ea = eng.export_checkpoint(at)?;
            let ea0 = match at0 { Some(c) => Some(eng.export_checkpoint(c)?), None => None };
            // (b) one pass
            eng.reset()?;
            let t0 = std::time::Instant::now();
            let cks: Vec<usize> = at0.into_iter().chain([at]).collect();
            let lb = eng.prefill_ckpt(&toks, &ids, &cks)?;
            let tb = t0.elapsed().as_secs_f64();
            let eb = eng.export_checkpoint(at)?;
            if let (Some(c), Some(a0)) = (at0, ea0) {
                let b0 = eng.export_checkpoint(c)?;
                // Compare the earlier checkpoint's main-model bytes (all but the MTP layer's last row: compared whole here,
                // reported).
                let d = a0.iter().zip(&b0).filter(|(x, y)| x != y).count();
                println!("  earlier checkpoint at {c}: {d} of {} bytes differ", a0.len());
            }
            let same_ck = ea == eb;
            let same_l = la.len() == lb.len() && la.iter().zip(&lb).all(|(x, y)| x.to_bits() == y.to_bits());
            let diff_bytes = ea.iter().zip(&eb).filter(|(x, y)| x != y).count();
            let n_main = cfg.num_hidden_layers;
            let mut main_diff = 0usize;
            // Which sections differ (layout: u64 pos, u64 count, then (u64 len, bytes) per section: state, then k, v, raw
            // keys, block keys per layer).
            {
                let rd = |o: usize| u64::from_le_bytes(ea[o..o + 8].try_into().unwrap()) as usize;
                let nsec = rd(8);
                let mut o = 16;
                for si in 0..nsec {
                    let n = rd(o);
                    o += 8;
                    let d = ea[o..o + n].iter().zip(&eb[o..o + n]).filter(|(x, y)| x != y).count();
                    if si == 0 || (si - 1) / 4 < n_main {
                        main_diff += d;
                    }
                    if d > 0 {
                        let first = ea[o..o + n].iter().zip(&eb[o..o + n]).position(|(x, y)| x != y).unwrap();
                        let name = if si == 0 { "state".to_string() } else { format!("layer {} {}", (si - 1) / 4, ["k", "v", "raw keys", "block keys"][(si - 1) % 4]) };
                        println!("  section {si} ({name}): {d} of {n} bytes differ, first at +{first}");
                    }
                    o += n;
                }
            }
            println!("{case}: checkpoint at {at} of {}: identical checkpoint {same_ck} ({} bytes, {diff_bytes} differ), identical last logits {same_l}; one pass {:.0} ms",
                     toks.len(), ea.len(), tb * 1e3);
            // The MTP draft layer's KV of the last row before the checkpoint is filled when its next token is known: in the
            // segmented run by the small-row path after the first pass, here inside the pass (both valid; drafts only).
            println!("  main model (state + layers 0..{}): {}", n_main - 1, if main_diff == 0 { "identical" } else { "DIFFERS" });
            anyhow::ensure!(main_diff == 0, "mid-pass checkpoint differs from the segmented one in the main model");
            let _ = (same_ck, same_l);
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
                // KV streaming (Phase K): the prefill + plain decode counters.
                if let Some(line) = eng.kv_stats()? {
                    println!("  plain (with prefill) {line}");
                }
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
                    // Token-stream fingerprints (FNV-1a over the ids) to compare runs exactly (Phase K: streamed vs resident).
                    let fnv = |v: &[u32]| v.iter().fold(0xcbf29ce484222325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x100000001b3));
                    println!("  tokens: plain {:016x}, speculative {:016x}", fnv(&plain), fnv(&out));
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
                    if let Some(line) = eng.kv_stats()? {
                        println!("  speculative {line}");
                    }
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
        Cmd::GpuGemvBench { model, ngram, reps, layer, experts } => {
            use bespoke_model::flashnext::{Config, NgramTable};
            let ck = bespoke_model::Checkpoint::open(&model)?;
            let cfg = Config::load(&model)?;
            let gpu = bespoke_cuda::Gpu::new(0)?;
            let store = bespoke_cuda::flashnext::ExpertStore::build(&ck, &cfg)?;
            let mut eng = bespoke_cuda::flashnext::Engine::new(&gpu, &ck, &store, cfg.clone(), NgramTable::open(&ngram)?, 4096, 2usize << 30)?;
            // BESPOKE_GQ_BENCH_T=t (GGUF bundle): the decode expert kernels in isolation (Strata's native_expert_bench twin)
            if std::env::var("BESPOKE_GQ_BENCH_SWEEP").is_ok() {
                return eng.gq_expert_bench_sweep(layer, experts, reps);
            }
            if let Some(t) = std::env::var("BESPOKE_GQ_BENCH_T").ok().and_then(|v| v.parse().ok()) {
                return eng.gq_expert_bench(layer, experts, t, reps);
            }
            eng.gemv_bench(reps, layer, experts)
        }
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
        Cmd::NgramIds { model, ngram, text, out } => {
            let cfg = bespoke_model::flashnext::Config::load(&model)?;
            let table = bespoke_model::flashnext::NgramTable::open(&ngram)?;
            let tok = bespoke_serve::text::Tokenizer::open(&model)?;
            let ids = tok.encode(&std::fs::read_to_string(&text)?)?;
            let rows = bespoke_model::flashnext::ngram_rows(&cfg, &table, &ids);
            let bytes: Vec<u8> = rows.iter().flatten().flat_map(|r| r.to_le_bytes()).collect();
            std::fs::write(&out, bytes)?;
            eprintln!("{} tokens, {} rows", ids.len(), rows.iter().map(|r| r.len()).sum::<usize>());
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

fn make_draft_head(model: PathBuf, vocab: PathBuf, out: PathBuf, bits: u32) -> Result<()> {
    anyhow::ensure!(bits == 8 || bits == 4, "bits: 8 or 4");
    let ck = bespoke_model::Checkpoint::open(&model)?;
    let lin = ck.exl3("lm_head")?;
    let (inp, n) = (lin.in_features, lin.out_features);
    let ids: Vec<i32> = if vocab.as_os_str() == "all" {
        (0..n as i32).collect()
    } else {
        let raw = std::fs::read(&vocab)?;
        anyhow::ensure!(raw.len() % 4 == 0 && !raw.is_empty(), "{}: not an int32 list", vocab.display());
        raw.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    };
    anyhow::ensure!(inp % 32 == 0, "head in = {inp}");
    anyhow::ensure!(ids.iter().all(|&t| t >= 0 && (t as usize) < n), "token id outside the head ({n} rows)");
    let t0 = std::time::Instant::now();
    let w = lin.weight(); // [in, out]
    eprintln!("lm_head {inp} x {n} reconstructed in {:.1} s", t0.elapsed().as_secs_f64());
    let m = ids.len();
    let qmax = if bits == 8 { 127.0f32 } else { 7.0 };
    let mut q = vec![0u8; m * inp * bits as usize / 8];
    let mut sc = vec![0u8; m * inp / 32 * 2];
    let mut col = vec![0f32; inp];
    for (r, &t) in ids.iter().enumerate() {
        for (k, c) in col.iter_mut().enumerate() {
            *c = w[k * n + t as usize];
        }
        for g in 0..inp / 32 {
            let blk = &col[g * 32..(g + 1) * 32];
            let mx = blk.iter().fold(0f32, |a, &v| a.max(v.abs()));
            let s16 = half::f16::from_f32(if mx > 0.0 { mx / qmax } else { 1.0 });
            let sf = s16.to_f32();
            for (i, &v) in blk.iter().enumerate() {
                let qi = (v / sf).round().clamp(-qmax, qmax) as i32;
                let at = r * inp + g * 32 + i;
                if bits == 8 {
                    q[at] = (qi as i8) as u8;
                } else {
                    // two weights a byte, the even index in the low nibble, stored + 8
                    q[at / 2] |= ((qi + 8) as u8) << (4 * (at & 1));
                }
            }
            let at = (r * inp / 32 + g) * 2;
            sc[at..at + 2].copy_from_slice(&s16.to_bits().to_le_bytes());
        }
    }
    let mut f = std::io::BufWriter::new(std::fs::File::create(&out)?);
    use std::io::Write;
    f.write_all(if bits == 8 { b"BDH1" } else { b"BDH4" })?;
    f.write_all(&(m as u32).to_le_bytes())?;
    f.write_all(&(inp as u32).to_le_bytes())?;
    for &t in &ids {
        f.write_all(&t.to_le_bytes())?;
    }
    f.write_all(&q)?;
    f.write_all(&sc)?;
    eprintln!("draft head: {m} of {n} rows, {:.1} MiB -> {}", (q.len() + sc.len()) as f64 / 1048576.0, out.display());
    Ok(())
}

fn cpu_matvec(lin: &bespoke_exl3::Linear, inner: &[half::f16], xs: &[Vec<f32>]) -> Vec<Vec<f32>> {
    xs.iter().map(|x| lin.matvec(x, inner)).collect()
}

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

struct GpuBackend<'a> {
    eng: bespoke_cuda::flashnext::Engine<'a>,
    toks: Vec<u32>,
    /// The MTP drafter has a hidden state to start from (a decode step or verify ran since the last prefill / reset).
    spec_ready: bool,
    /// Rows fed by the last verify.
    last_verify: usize,
    /// Tokens of the verify being drafted (n-gram read-ahead).
    pending: Vec<u32>,
    /// Pinned prompt-cache arena (W1 step 7): exports DMA into it, imports DMA from it. None: heap Vecs.
    arena: Option<std::sync::Arc<bespoke_cuda::ckpt::PinnedArena>>,
}

/// The engine's pinned checkpoint as a prompt-cache blob.
struct EngineBlob(bespoke_cuda::ckpt::PinnedBlob, Vec<usize>);

impl bespoke_serve::CheckpointBlob for EngineBlob {
    fn len(&self) -> usize {
        self.0.len()
    }
    fn write_to(&self, w: &mut dyn std::io::Write) -> std::io::Result<()> {
        self.0.write_to(w)
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn points(&self) -> Vec<usize> {
        self.1.clone()
    }
}

impl GpuBackend<'_> {
    /// The n-gram rows a verify row `tok` (appended after the pending rows) will read, prefetched into the hot set.
    fn prefetch_row(&mut self, tok: u32) {
        self.pending.push(tok);
        let n = self.toks.len();
        self.toks.extend_from_slice(&self.pending);
        let ids = bespoke_model::flashnext::ngram_rows_at(&self.eng.cfg, &self.eng.ngram, &self.toks, self.toks.len() - 1);
        self.toks.truncate(n);
        self.eng.ngram.prefetch(ids);
    }
}

impl bespoke_serve::Backend for GpuBackend<'_> {
    fn reset(&mut self) -> Result<()> {
        self.toks.clear();
        self.spec_ready = false;
        self.eng.reset()
    }
    fn job_report(&mut self) -> Option<String> {
        // P0b: the direct n-gram reader's counters per job
        if let Some(l) = self.eng.ngram.io_stats() {
            eprintln!("{l}");
        }
        // D.S.W13 A5b: the expert-cache profile after every job (BESPOKE_CACHE_PROFILE_OUT).
        if let Ok(p) = std::env::var("BESPOKE_CACHE_PROFILE_OUT") {
            if let Err(e) = self.eng.cache_profile_save(&p) {
                eprintln!("cache profile {p}: {e:#}");
            }
        }
        // KV streaming counters for the job (Phase K, BESPOKE_KV_STATS).
        if std::env::var("BESPOKE_KV_STATS").is_err() {
            return None;
        }
        self.eng.kv_stats().ok().flatten()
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
        // Cut at p < 0.70 (cuda LOG L-068); BESPOKE_SPEC_STRATA=1 (cuda L-167): Strata's draft rule, see sdk/serve spec_strata().
        // 3 drafts (Strata's --spec 4 window; cuda L-180: in-run A/B vs 4 drafts −0.4 % / −1.6 % ms/token at 8k / 32k);
        // in-run A/B BESPOKE_AB_FEATURE=k4: arm 1 drafts up to 4
        let def = if bespoke_cpu::ab_feature("k4") { 4 } else { 3 };
        // per in-run A/B arm (BESPOKE_AB_ARMS) through ab_var
        bespoke_cpu::ab_var("BESPOKE_SPEC_K").and_then(|v| v.parse().ok()).unwrap_or(def).min(7)
    }
    fn draft(&mut self, last: u32, k: usize) -> Result<Vec<u32>> {
        if !self.spec_ready {
            return Ok(vec![]);
        }
        let pmin: f32 = std::env::var("BESPOKE_SPEC_PMIN").ok().and_then(|v| v.parse().ok()).unwrap_or(0.7);
        let mut out = vec![];
        let mut prev = last;
        let strata = bespoke_serve::server::spec_strata();
        self.pending.clear();
        for i in 0..k {
            // cuda L-183: the coming verify's row i is `prev`: read its n-gram rows ahead while the GPU drafts (as
            // draft_topk does on the sampled path; the greedy path read them all after the drafts, on the verify's path)
            self.prefetch_row(prev);
            let (t, p) = self.eng.mtp_draft(prev, i)?;
            if strata {
                // Strata's MtpDrafter::draft: every draft is proposed; the next is drafted only while this one has p >= min-p
                out.push(t);
                prev = t;
                if p < pmin {
                    break;
                }
                continue;
            }
            if p < pmin {
                // SD2b on the greedy path (cuda L-198; BESPOKE_SPEC_PLAST_GREEDY=1): propose the draft, then stop. Off by
                // default: served greedy dec8k +3.5 %, dec32k −2.6 % (identical text) — neutral
                if std::env::var("BESPOKE_SPEC_PLAST_GREEDY").as_deref() == Ok("1") {
                    out.push(t);
                }
                break;
            }
            out.push(t);
            prev = t;
        }
        if let Some(&d) = out.last() {
            self.prefetch_row(d);
        }
        Ok(out)
    }
    fn draft_exact(&mut self, last: u32, n: usize) -> Result<Vec<u32>> {
        if !self.spec_ready {
            return Ok(vec![]);
        }
        let mut out = vec![];
        let mut prev = last;
        self.pending.clear();
        for i in 0..n {
            self.prefetch_row(prev);
            let (t, _) = self.eng.mtp_draft(prev, i)?;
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
            // The history plus the pending rows without cloning it (D.S W1.3: 128 KB per draft at 32k).
            let n = self.toks.len();
            self.toks.extend_from_slice(&self.pending);
            let ids = bespoke_model::flashnext::ngram_rows_at(&self.eng.cfg, &self.eng.ngram, &self.toks, self.toks.len() - 1);
            self.toks.truncate(n);
            self.eng.ngram.prefetch(ids);
        }
        Ok(Some(self.eng.mtp_draft_topk(prev, offset)?))
    }
    fn draft_conf(&mut self) -> Option<f32> {
        self.eng.draft_pfull
    }
    fn draft_end(&mut self, last: u32) {
        // the last draft's n-gram rows (the other rows were read ahead by draft_topk), before the verify launch
        if !self.spec_ready || self.pending.is_empty() {
            return;
        }
        self.pending.push(last);
        let n = self.toks.len();
        self.toks.extend_from_slice(&self.pending);
        let ids = bespoke_model::flashnext::ngram_rows_at(&self.eng.cfg, &self.eng.ngram, &self.toks, self.toks.len() - 1);
        self.toks.truncate(n);
        self.eng.ngram.prefetch(ids);
    }
    fn verify_cands(&mut self, toks: &[u32]) -> Result<Option<Vec<Vec<(u32, f32)>>>> {
        self.eng.cands_mode = true;
        let r = self.verify(toks);
        self.eng.cands_mode = false;
        r?;
        Ok(Some(std::mem::take(&mut self.eng.last_cands)))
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
        let ti = std::time::Instant::now();
        let ids: Vec<Vec<u64>> = (start..self.toks.len())
            .map(|i| bespoke_model::flashnext::ngram_rows_at(&self.eng.cfg, &self.eng.ngram, &self.toks, i))
            .collect();
        if std::env::var("BESPOKE_PF_TIME").is_ok() {
            eprintln!("[prefill {}] n-gram ids {:.1} ms", tokens.len(), ti.elapsed().as_secs_f64() * 1e3);
        }
        self.spec_ready = false;
        self.eng.prefill(tokens, &ids)
    }
    fn prefill_ckpt(&mut self, tokens: &[u32], cks: &[usize]) -> Result<Vec<f32>> {
        // One batched pass with the checkpoints taken mid-pass (cuda LOG L-065) when the whole remainder goes through
        // the batched prefill; short continuations (decode path), more than two checkpoints and BESPOKE_PF_CKPT=0:
        // a pass per segment.
        let min_pf: usize = std::env::var("BESPOKE_PF_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(32);
        if tokens.len() < min_pf || cks.len() > 2 || self.toks.len() != self.eng.pos
            || std::env::var("BESPOKE_PF_CKPT").as_deref() == Ok("0")
        {
            let mut prev = 0;
            for &ck in cks {
                if ck > prev {
                    bespoke_serve::Backend::prefill(self, &tokens[prev..ck])?;
                }
                bespoke_serve::Backend::snapshot(self)?;
                prev = ck;
            }
            return bespoke_serve::Backend::prefill(self, &tokens[prev..]);
        }
        let start = self.toks.len();
        self.toks.extend_from_slice(tokens);
        let ti = std::time::Instant::now();
        let ids: Vec<Vec<u64>> = (start..self.toks.len())
            .map(|i| bespoke_model::flashnext::ngram_rows_at(&self.eng.cfg, &self.eng.ngram, &self.toks, i))
            .collect();
        let tm = std::env::var("BESPOKE_PF_TIME").is_ok();
        if tm {
            eprintln!("[prefill {}] n-gram ids {:.1} ms ({} checkpoints)", tokens.len(), ti.elapsed().as_secs_f64() * 1e3, cks.len());
        }
        self.spec_ready = false;
        let abs: Vec<usize> = cks.iter().map(|&c| self.eng.pos + c).collect();
        let tp = std::time::Instant::now();
        let r = self.eng.prefill_ckpt(tokens, &ids, &abs);
        if tm {
            eprintln!("[prefill {}] prefill_ckpt {:.1} ms", tokens.len(), tp.elapsed().as_secs_f64() * 1e3);
        }
        r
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
    fn checkpoint_bytes(&mut self, pos: usize) -> Option<usize> {
        self.eng.checkpoint_bytes(pos).ok()
    }
    fn export_checkpoint_blob(&mut self, pos: usize) -> Result<Option<Box<dyn bespoke_serve::CheckpointBlob>>> {
        if let Some(a) = self.arena.clone() {
            let points = self.eng.checkpoint_points(pos);
            if let Some(b) = self.eng.export_checkpoint_pinned(pos, &a)? {
                return Ok(Some(Box::new(EngineBlob(b, points))));
            }
            eprintln!("[pcache] pinned arena full ({} MiB free): heap export", a.free_bytes() >> 20);
        }
        Ok(Some(Box::new(self.eng.export_checkpoint(pos)?)))
    }
    fn import_checkpoint_blob(&mut self, tokens: &[u32], blob: &dyn bespoke_serve::CheckpointBlob) -> Result<()> {
        // Resume at tokens.len(): the checkpoint's end or one of its in-prompt points (N.3e).
        let at = tokens.len();
        let pos = if let Some(e) = blob.as_any().downcast_ref::<EngineBlob>() {
            self.eng.import_checkpoint_pinned_at(&e.0, at)?
        } else if let Some(v) = blob.as_any().downcast_ref::<Vec<u8>>() {
            self.eng.import_checkpoint_at(v, at)?
        } else {
            let mut v = Vec::with_capacity(blob.len());
            blob.write_to(&mut v)?;
            self.eng.import_checkpoint_at(&v, at)?
        };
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

/// Run the contract endpoint (sdk/serve `contract::run`) around an engine thread. `engine` builds the backend on its
/// own thread (engines borrow the checkpoint they load), reports readiness, then serves jobs.
fn start_server<F>(model: &std::path::Path, name: String, addr: String, ctx: usize, max_tokens: usize, thinking: bool, engine: F) -> Result<()>
where
    F: FnOnce(std::sync::mpsc::Receiver<bespoke_serve::server::Job>, &dyn Fn()) -> Result<()> + Send + 'static,
{
    let info = bespoke_serve::contract::CoreInfo {
        name,
        model_dir: model.to_path_buf(),
        ctx,
        max_tokens,
        default_thinking: thinking,
        features: serde_json::json!({"tools": true, "thinking": true, "streaming": true, "logprobs": true, "speculation": true,
                                     "tokenize": true, "raw_completion": true, "vision": false}),
        extra: serde_json::json!({}),
    };
    bespoke_serve::contract::run(&addr, info, move |jrx, _progress, ready| engine(jrx, ready))
}

fn serve(model: PathBuf, ngram: PathBuf, addr: String, name: String, ctx: usize, max_tokens: usize, thinking: bool) -> Result<()> {
    let m2 = model.clone();
    start_server(&model, name, addr, ctx, max_tokens, thinking, move |jrx, ready| {
        let ck = bespoke_model::Checkpoint::open(&m2)?;
        let cfg = bespoke_model::flashnext::Config::load(&m2)?;
        let gpu = bespoke_cuda::Gpu::new(0)?;
        let store = bespoke_cuda::flashnext::ExpertStore::build(&ck, &cfg)?;
        let ngt = bespoke_model::flashnext::NgramTable::open(&ngram)?;
        let eng = bespoke_cuda::flashnext::Engine::new(&gpu, &ck, &store, cfg, ngt, ctx, usize::MAX)?;
        // Pinned prompt-cache arena: the cache's RAM budget (BESPOKE_PCACHE_RAM_MB, default 8192) plus 512 MiB for chunk
        // rounding; BESPOKE_PCACHE_PINNED=0 or a zero budget: heap exports.
        let ram_mb: usize = std::env::var("BESPOKE_PCACHE_RAM_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(8192);
        let arena = if ram_mb > 0 && std::env::var("BESPOKE_PCACHE_PINNED").as_deref() != Ok("0") {
            let t0 = std::time::Instant::now();
            let a = bespoke_cuda::ckpt::PinnedArena::new((ram_mb << 20) + (512 << 20))?;
            eprintln!("[pcache] pinned arena {} MiB in {:.1} s", a.bytes() >> 20, t0.elapsed().as_secs_f64());
            Some(a)
        } else {
            None
        };
        let mut backend = GpuBackend { eng, toks: vec![], spec_ready: false, last_verify: 0, pending: vec![], arena };
        ready();
        bespoke_serve::server::worker_loop(&mut backend, jrx);
        Ok(())
    })
}




