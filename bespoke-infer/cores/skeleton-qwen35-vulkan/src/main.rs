//! Skeleton core: Qwen3.5 on Vulkan (DESIGN 1b.3, docs/recipe/PLAYBOOK.md bootstrap milestones).
//! `forward`: run reference cases and write logits in the oracle layout (milestone 2).
//! `check-hidden`: compare per-layer hidden states with a transformers dump (bring-up aid).
//! `generate`: tokenize (raw or chat-templated), prefill, sample (milestone 3).
//! `serve`: the contract endpoint via `bespoke-sdk-serve` (milestone 4).
//! `check-greedy`: SDK tokenizer + chat template vs the reference renderings, and greedy continuations vs the
//! reference's (milestone 3).

mod model;

use anyhow::{bail, Context, Result};
use bespoke_sdk_vk::Vk;
use bespoke_sdk_weights::Checkpoint;
use clap::{Parser, Subcommand};
use serde_json::{json, Value};
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
struct Cli {
    /// Vulkan device name filter.
    #[arg(long, default_value = "")]
    device: String,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Run reference cases token by token and write logits (`manifest.json` + `<case>.f32`).
    Forward {
        #[arg(long)]
        model: PathBuf,
        /// Reference set directory (reads `all-cases.json`).
        #[arg(long)]
        refs: PathBuf,
        /// Comma-separated case ids (default: all).
        #[arg(long)]
        cases: Option<String>,
        #[arg(long)]
        out: PathBuf,
        /// One token per pass (the decode path) instead of batched chunks.
        #[arg(long)]
        step: bool,
    },
    /// Generate from a prompt and print the text as it is produced.
    Generate {
        #[arg(long)]
        model: PathBuf,
        /// The prompt; with --chat it is the user message, rendered with the chat template.
        #[arg(long)]
        prompt: String,
        #[arg(long)]
        chat: bool,
        /// With --chat: enable the template's thinking mode.
        #[arg(long)]
        thinking: bool,
        #[arg(long, default_value_t = 256)]
        max_tokens: usize,
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        #[arg(long, default_value_t = 0)]
        top_k: usize,
        #[arg(long, default_value_t = 1.0)]
        top_p: f32,
        #[arg(long, default_value_t = 0.0)]
        min_p: f32,
        #[arg(long, default_value_t = 0.0)]
        presence_penalty: f32,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        #[arg(long, default_value_t = 4096)]
        ctx: usize,
    },
    /// Serve the shell-core contract (OpenAI-style chat endpoint + health / capabilities / metrics).
    Serve {
        #[arg(long)]
        model: PathBuf,
        #[arg(long, default_value = "127.0.0.1:8090")]
        addr: String,
        #[arg(long, default_value_t = 32768)]
        ctx: usize,
        /// Name clients use for this core.
        #[arg(long, default_value = "qwen3.5-0.8b-skeleton")]
        name: String,
        /// Default reasoning effort (none | low | medium | high).
        #[arg(long, default_value = "medium")]
        effort: String,
    },
    /// Check tokenizer / template against `prompts.json` + the reference set, and greedy continuations.
    CheckGreedy {
        #[arg(long)]
        model: PathBuf,
        /// Reference set directory (all-cases.json, continuations.json).
        #[arg(long)]
        refs: PathBuf,
        /// The prompt spec (refs/qwen35-0.8b/prompts.json in the repo).
        #[arg(long)]
        prompts: PathBuf,
    },
    /// Per-layer max / mean abs error vs `refs/hidden/<case>.f32` (from refs/qwen35-0.8b/dump_hidden.py).
    CheckHidden {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        refs: PathBuf,
        #[arg(long)]
        case: String,
    },
}

fn read_cases(refs: &std::path::Path) -> Result<Vec<(String, Vec<u32>)>> {
    let v: Value = serde_json::from_slice(&std::fs::read(refs.join("all-cases.json")).context("all-cases.json")?)?;
    Ok(v["cases"]
        .as_array()
        .context("cases")?
        .iter()
        .map(|c| (c["id"].as_str().unwrap().to_owned(), c["token_ids"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect()))
        .collect())
}

/// The engine handed to the SDK server: one token in, logits out.
/// The engine behind the SDK server (sdk/serve `Backend`): one sequence, its tokens, one token or a batch at a time.
/// The server reuses a prompt that extends `tokens()` (live sequence; recurrent state can't rewind, so anything else
/// resets).
struct CoreEngine {
    vk: Vk,
    m: model::Model,
    toks: Vec<u32>,
}

impl bespoke_sdk_serve::Backend for CoreEngine {
    fn reset(&mut self) -> Result<()> {
        self.toks.clear();
        self.m.reset();
        Ok(())
    }
    fn step(&mut self, token: u32) -> Result<Vec<f32>> {
        let pos = self.toks.len();
        self.m.step(&self.vk, token, pos)?;
        self.toks.push(token);
        Ok(self.m.logits.read(0, self.m.cfg.vocab))
    }
    fn tokens(&self) -> &[u32] {
        &self.toks
    }
    fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        let pos = self.toks.len();
        self.m.prefill(&self.vk, tokens, pos)?;
        self.toks.extend_from_slice(tokens);
        Ok(self.m.logits.read(0, self.m.cfg.vocab))
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    if let Cmd::Serve { model, addr, ctx, name, effort } = cli.cmd {
        let info = bespoke_sdk_serve::contract::CoreInfo {
            name,
            model_dir: model.clone(),
            ctx,
            max_tokens: 65536,
            default_thinking: effort != "none",
            features: json!({"tools": true, "thinking": true, "streaming": true, "logprobs": true, "speculation": false,
                             "tokenize": true, "raw_completion": true, "vision": false}),
            extra: json!({"core": "skeleton-qwen35-vulkan"}),
        };
        let device = cli.device.clone();
        return bespoke_sdk_serve::contract::run(&addr, info, move |jobs, progress, ready| {
            progress("vulkan device", 0.0);
            let vk = Vk::new(&device)?;
            progress("weights", 0.1);
            let ck = Checkpoint::open(&model)?;
            let m = model::Model::load(&vk, &ck, ctx)?;
            let mut backend = CoreEngine { vk, m, toks: vec![] };
            ready();
            bespoke_sdk_serve::server::worker_loop(&mut backend, jobs);
            Ok(())
        });
    }
    let vk = Vk::new(&cli.device)?;
    eprintln!("device: {}", vk.name);
    match cli.cmd {
        Cmd::Forward { model, refs, cases, out, step } => {
            let want: Option<Vec<String>> = cases.map(|c| c.split(',').map(str::to_owned).collect());
            let cases: Vec<_> = read_cases(&refs)?.into_iter().filter(|(id, _)| want.as_ref().is_none_or(|w| w.contains(id))).collect();
            if cases.is_empty() {
                bail!("no matching cases");
            }
            let ctx = cases.iter().map(|c| c.1.len()).max().unwrap();
            let ck = Checkpoint::open(&model)?;
            let t0 = Instant::now();
            let mut m = model::Model::load(&vk, &ck, ctx)?;
            eprintln!("loaded in {:.1} s (ctx {ctx})", t0.elapsed().as_secs_f64());
            std::fs::create_dir_all(&out)?;
            let vocab = m.cfg.vocab;
            let mut manifest = vec![];
            for (id, ids) in &cases {
                m.reset();
                let mut f = std::io::BufWriter::new(std::fs::File::create(out.join(format!("{id}.f32")))?);
                let t = Instant::now();
                for (i, ch) in ids.chunks(if step { 1 } else { model::LOGIT_ROWS }).enumerate() {
                    let pos0 = i * if step { 1 } else { model::LOGIT_ROWS };
                    m.forward_chunk(&vk, ch, pos0, model::Logits::All)?;
                    let rows: Vec<f32> = m.logits.read(0, ch.len() * vocab);
                    for x in &rows {
                        f.write_all(&x.to_le_bytes())?;
                    }
                }
                f.flush()?;
                let dt = t.elapsed().as_secs_f64();
                eprintln!("{id}: {} tokens, {:.1} s ({:.1} t/s)", ids.len(), dt, ids.len() as f64 / dt);
                manifest.push(json!({"id": id, "logits_file": format!("{id}.f32"), "shape": [ids.len(), vocab],
                    "positions": (0..ids.len()).collect::<Vec<_>>()}));
            }
            let mf = json!({"engine": "skeleton-qwen35-vulkan", "model": model, "cases": manifest});
            std::fs::write(out.join("manifest.json"), serde_json::to_vec_pretty(&mf)?)?;
        }
        Cmd::Generate { model, prompt, chat, thinking, max_tokens, temperature, top_k, top_p, min_p, presence_penalty, seed, ctx } => {
            let tok = bespoke_sdk_tokenize::Tokenizer::open(&model)?;
            let text = if chat {
                let tpl = bespoke_sdk_tokenize::ChatTemplate::open(&model, None)?;
                let mut kw = serde_json::Map::new();
                kw.insert("enable_thinking".into(), Value::Bool(thinking));
                tpl.render(&json!([{"role": "user", "content": prompt}]), None, true, &kw)?
            } else {
                prompt
            };
            let ids = tok.encode(&text)?;
            let stops: Vec<u32> = ["<|im_end|>", "<|endoftext|>"].iter().filter_map(|s| tok.token_id(s)).collect();
            let ck = Checkpoint::open(&model)?;
            let mut m = model::Model::load(&vk, &ck, ctx)?;
            let p = bespoke_sdk_sample::SamplerParams { temperature, top_k, top_p, min_p, presence_penalty, seed, ..Default::default() };
            let t0 = Instant::now();
            m.prefill(&vk, &ids, 0)?;
            let t_prefill = t0.elapsed().as_secs_f64();
            let vocab = m.cfg.vocab;
            let (mut out, mut printed) = (Vec::<u32>::new(), 0usize);
            let t1 = Instant::now();
            let mut stdout = std::io::stdout();
            loop {
                let pos = ids.len() + out.len();
                let next = bespoke_sdk_sample::sample(&m.logits.read(0, vocab), &p, &out, pos as u64);
                if stops.contains(&next) || out.len() >= max_tokens || pos + 1 >= ctx {
                    break;
                }
                out.push(next);
                // Print whole UTF-8 text so far minus what was printed (multi-token characters come out complete).
                let s = tok.decode(&out)?;
                if !s.ends_with('\u{fffd}') {
                    write!(stdout, "{}", &s[printed..])?;
                    stdout.flush()?;
                    printed = s.len();
                }
                m.step(&vk, next, pos)?;
            }
            let t_dec = t1.elapsed().as_secs_f64();
            println!();
            eprintln!("prompt {} tokens in {:.2} s ({:.1} t/s); generated {} in {:.2} s ({:.1} t/s)", ids.len(), t_prefill,
                ids.len() as f64 / t_prefill, out.len(), t_dec, out.len() as f64 / t_dec);
        }
        Cmd::CheckGreedy { model, refs, prompts } => {
            let tok = bespoke_sdk_tokenize::Tokenizer::open(&model)?;
            let tpl = bespoke_sdk_tokenize::ChatTemplate::open(&model, None)?;
            let spec: Value = serde_json::from_slice(&std::fs::read(&prompts)?)?;
            let conts: Value = serde_json::from_slice(&std::fs::read(refs.join("continuations.json"))?)?;
            let cases = read_cases(&refs)?;
            let ck = Checkpoint::open(&model)?;
            let n_new = spec["continuation_tokens"].as_u64().unwrap_or(64) as usize;
            let ctx = cases.iter().map(|c| c.1.len()).max().unwrap() + n_new;
            let mut m = model::Model::load(&vk, &ck, ctx)?;
            let vocab = m.cfg.vocab;
            let greedy = bespoke_sdk_sample::SamplerParams { temperature: 0.0, ..Default::default() };
            let mut all_ok = true;
            for (id, ids) in &cases {
                let c = spec["cases"].as_array().unwrap().iter().find(|c| c["id"] == id.as_str()).context("case in prompts")?;
                // Tokenizer (+ template for chat cases) must reproduce the reference token ids exactly.
                let tok_ok = if c["kind"] == "chat" {
                    let mut kw = serde_json::Map::new();
                    kw.insert("enable_thinking".into(), c.get("enable_thinking").cloned().unwrap_or(Value::Bool(false)));
                    let r = tpl.render(&c["messages"], c.get("tools"), true, &kw)?;
                    tok.encode(&r)? == *ids
                } else if let Some(t) = c["text"].as_str() {
                    tok.encode(t)? == *ids
                } else {
                    let src = std::fs::read_to_string(prompts.parent().unwrap().join(c["long_source"].as_str().unwrap()))?;
                    let e = tok.encode(&src)?;
                    e.len() >= ids.len() && e[..ids.len()] == ids[..]
                };
                m.reset();
                m.prefill(&vk, ids, 0)?;
                let want: Vec<u32> = conts["cases"].as_array().unwrap().iter().find(|x| x["id"] == id.as_str()).unwrap()["greedy_token_ids"]
                    .as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect();
                let mut got = vec![];
                for i in 0..want.len() {
                    let next = bespoke_sdk_sample::sample(&m.logits.read(0, vocab), &greedy, &got, 0);
                    got.push(next);
                    if i + 1 < want.len() {
                        m.step(&vk, next, ids.len() + i)?;
                    }
                }
                let same = got.iter().zip(&want).take_while(|(a, b)| a == b).count();
                all_ok &= tok_ok && same == want.len();
                println!("{id:15} tokenizer/template {}  greedy {same}/{} match", if tok_ok { "ok  " } else { "DIFF" }, want.len());
            }
            println!("{}", if all_ok { "ALL OK" } else { "MISMATCHES (see above)" });
        }
        Cmd::Serve { .. } => unreachable!(),
        Cmd::CheckHidden { model, refs, case } => {
            let ids = read_cases(&refs)?.into_iter().find(|c| c.0 == case).context("case not found")?.1;
            let shape: Value = serde_json::from_slice(&std::fs::read(refs.join("hidden").join(format!("{case}.json")))?)?;
            let n_l = shape["shape"][0].as_u64().unwrap() as usize;
            let raw = std::fs::read(refs.join("hidden").join(format!("{case}.f32")))?;
            let r: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let ck = Checkpoint::open(&model)?;
            let mut m = model::Model::load(&vk, &ck, ids.len())?;
            let h = m.cfg.hidden;
            let np = ids.len();
            // err[l] = (max abs err, sum abs err, sum abs ref) over all positions
            let mut err = vec![(0f32, 0f64, 0f64); n_l];
            for (pos, &tok) in ids.iter().enumerate() {
                m.step(&vk, tok, pos)?;
                let got: Vec<f32> = m.hidden.read(0, n_l * h);
                for (l, e) in err.iter_mut().enumerate() {
                    let rr = &r[(l * np + pos) * h..(l * np + pos + 1) * h];
                    let gg = &got[l * h..(l + 1) * h];
                    for (a, b) in rr.iter().zip(gg) {
                        e.0 = e.0.max((a - b).abs());
                        e.1 += (a - b).abs() as f64;
                        e.2 += a.abs() as f64;
                    }
                }
            }
            for (l, e) in err.iter().enumerate() {
                println!("layer {l:2} ({}): max abs err {:.3e}, mean rel err {:.3e}", if l == 0 { "embed" } else if m.cfg.full_attn[l - 1] { "attn" } else { "gdn " }, e.0, e.1 / e.2);
            }
        }
    }
    Ok(())
}
