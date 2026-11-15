//! Sage A1.5 core for CHERRY (WORKPLAN S.7 shape, plan `docs/SAGE-CORE-PLAN.md`).
//! Thin CLI: `serve` (the SDK contract, for the shell), `gen` (smoke test / gates).
//! The engine, weights and state live in `bespoke-sage-vk`.

use anyhow::{Context, Result};
use bespoke_model::Checkpoint;
use bespoke_sage_vk::{Model, Opts};
use bespoke_sdk_serve::Backend;
use clap::{Parser, Subcommand};
use serde_json::{json, Value};
use std::io::Write;
use std::path::PathBuf;

#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Serve the core contract (OpenAI-style chat + health / capabilities / metrics).
    Serve {
        #[arg(long)]
        model: PathBuf,
        #[arg(long, default_value = "127.0.0.1:8091")]
        addr: String,
        #[arg(long, default_value = "sage-a1.5")]
        name: String,
        #[arg(long, default_value_t = 262_144)]
        ctx: usize,
        #[arg(long, default_value = "6900")]
        device: String,
        #[arg(long, default_value_t = 10.0)]
        expert_gib: f64,
        /// Routing counts JSON ({"counts": [[...]]}, layers x experts).
        #[arg(long)]
        expert_counts: Option<PathBuf>,
        /// Multi-stage placement `device:l0-l1:expert_gib`, comma separated.
        #[arg(long)]
        stages: Option<String>,
        /// Default reasoning effort (none | low | medium | high).
        #[arg(long, default_value = "medium")]
        effort: String,
    },
    /// Greedy decode of one prompt (smoke test / gate / bench).
    Gen {
        #[arg(long)]
        model: PathBuf,
        #[arg(long, default_value = "")]
        prompt: String,
        /// Read the prompt from a file instead (for long-context benchmarks).
        #[arg(long)]
        prompt_file: Option<PathBuf>,
        /// Render the prompt with the chat template as a user message.
        #[arg(long)]
        chat: bool,
        #[arg(long, default_value_t = 128)]
        max_tokens: usize,
        /// Repeat the generation this many times and report the median ms/token.
        #[arg(long, default_value_t = 1)]
        reps: usize,
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        #[arg(long, default_value_t = 32_768)]
        ctx: usize,
        #[arg(long, default_value = "6900")]
        device: String,
        #[arg(long, default_value_t = 10.0)]
        expert_gib: f64,
        #[arg(long)]
        expert_counts: Option<PathBuf>,
        #[arg(long)]
        stages: Option<String>,
    },
    /// Run oracle cases and write logits in the published layout (`manifest.json` + `<case>.f32`).
    Forward {
        #[arg(long)]
        model: PathBuf,
        /// The token corpus (`all-cases.json`).
        #[arg(long)]
        inputs: PathBuf,
        #[arg(long, value_delimiter = ',')]
        cases: Vec<String>,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        ctx: Option<usize>,
        #[arg(long, default_value = "6900")]
        device: String,
        #[arg(long, default_value_t = 10.0)]
        expert_gib: f64,
        #[arg(long)]
        expert_counts: Option<PathBuf>,
        #[arg(long)]
        stages: Option<String>,
    },
    /// Micro-benchmark of the call paths: step, 1-row prefill, 5-row verify.
    Bench {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        inputs: PathBuf,
        #[arg(long, value_delimiter = ',')]
        cases: Vec<String>,
        #[arg(long, default_value_t = 20)]
        iters: usize,
        #[arg(long, default_value = "6900")]
        device: String,
        #[arg(long, default_value_t = 9.0)]
        expert_gib: f64,
        #[arg(long)]
        expert_counts: Option<PathBuf>,
        #[arg(long, default_value_t = 8192)]
        ctx: usize,
        #[arg(long)]
        stages: Option<String>,
    },
    /// Speculative decode with the MTP head: draft, verify, rewind. Reports tokens/s and acceptance.
    Spec {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        inputs: PathBuf,
        #[arg(long, value_delimiter = ',')]
        cases: Vec<String>,
        #[arg(long, default_value_t = 128)]
        max_tokens: usize,
        /// Drafts per round (verify covers k+1 rows, so k ≤ 7).
        #[arg(long, default_value_t = 4)]
        k: usize,
        #[arg(long, default_value_t = 1)]
        reps: usize,
        #[arg(long, default_value = "6900")]
        device: String,
        #[arg(long, default_value_t = 9.0)]
        expert_gib: f64,
        #[arg(long)]
        expert_counts: Option<PathBuf>,
        #[arg(long, default_value_t = 65536)]
        ctx: usize,
        #[arg(long)]
        stages: Option<String>,
    },
    /// Check the verify pass: every row's greedy token against the decode path on the same tokens.
    VerifyCheck {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        inputs: PathBuf,
        #[arg(long, value_delimiter = ',')]
        cases: Vec<String>,
        #[arg(long, default_value = "6900")]
        device: String,
        #[arg(long, default_value_t = 9.0)]
        expert_gib: f64,
        #[arg(long)]
        expert_counts: Option<PathBuf>,
        #[arg(long)]
        stages: Option<String>,
    },
    /// Measure the MTP draft head: top-1 agreement with the main model's actual next token, per position.
    MtpCheck {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        inputs: PathBuf,
        #[arg(long, value_delimiter = ',')]
        cases: Vec<String>,
        #[arg(long, default_value = "6900")]
        device: String,
        #[arg(long, default_value_t = 9.0)]
        expert_gib: f64,
        #[arg(long)]
        expert_counts: Option<PathBuf>,
        #[arg(long)]
        ctx: Option<usize>,
        #[arg(long)]
        stages: Option<String>,
    },
}

fn read_counts(p: Option<PathBuf>) -> Result<Option<Vec<Vec<f64>>>> {
    let Some(p) = p else { return Ok(None) };
    let v: Value = serde_json::from_slice(&std::fs::read(&p).with_context(|| format!("reading {}", p.display()))?)?;
    Ok(Some(serde_json::from_value::<Vec<Vec<f64>>>(v["counts"].clone())?))
}

/// The engine behind the SDK server: one sequence, tokens in, logits out.
struct Core<'a> {
    m: Model<'a>,
    toks: Vec<u32>,
}

impl Backend for Core<'_> {
    fn reset(&mut self) -> Result<()> {
        self.m.reset();
        self.toks.clear();
        Ok(())
    }
    fn job_report(&mut self) -> Option<String> {
        Some(format!("{} dispatches", self.m.dispatches()))
    }
    fn step(&mut self, token: u32) -> Result<Vec<f32>> {
        let logits = self.m.step(token)?;
        self.toks.push(token);
        Ok(logits)
    }
    fn tokens(&self) -> &[u32] {
        &self.toks
    }
    fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        let logits = self.m.prefill(tokens)?;
        self.toks.extend_from_slice(tokens);
        Ok(logits)
    }
    fn snapshot(&mut self) -> Result<()> {
        self.m.snapshot()
    }
    fn restore(&mut self, prompt: &[u32], max_pos: usize) -> Result<usize> {
        let pos = self.m.restore(prompt, max_pos)?;
        self.toks.truncate(pos);
        Ok(pos)
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Serve { model, addr, name, ctx, device, expert_gib, expert_counts, stages, effort } => {
            let counts = read_counts(expert_counts)?;
            let info = bespoke_sdk_serve::contract::CoreInfo {
                name,
                model_dir: model.clone(),
                ctx,
                max_tokens: ctx,
                default_thinking: effort != "none",
                features: json!({"tools": true, "thinking": true, "streaming": true, "logprobs": true,
                                 "speculation": false, "tokenize": true, "raw_completion": true, "vision": false}),
                extra: json!({"core": "cherry-sage-vulkan"}),
            };
            let opts = Opts { device, expert_gib, ctx, counts, stages };
            return bespoke_sdk_serve::contract::run(&addr, info, move |jobs, progress, ready| {
                progress("checkpoint", 0.0);
                let ck = Checkpoint::open(&model)?;
                progress("vulkan device + weights", 0.1);
                let m = Model::load(&ck, &model, opts)?;
                eprintln!("[sage] {}", m.describe());
                let mut backend = Core { m, toks: vec![] };
                ready();
                bespoke_sdk_serve::server::worker_loop(&mut backend, jobs);
                Ok(())
            });
        }
        Cmd::Gen { model, prompt, prompt_file, chat, max_tokens, reps, temperature, seed, ctx, device, expert_gib, expert_counts, stages } => {
            let tok = bespoke_sdk_tokenize::Tokenizer::open(&model)?;
            let prompt = match prompt_file {
                Some(p) => std::fs::read_to_string(&p).with_context(|| format!("reading {}", p.display()))?,
                None => prompt,
            };
            let text = if chat {
                let tpl = bespoke_sdk_tokenize::ChatTemplate::open(&model, None)?;
                tpl.render(&json!([{"role": "user", "content": prompt}]), None, true, &serde_json::Map::new())?
            } else {
                prompt
            };
            let ids = tok.encode(&text)?;
            let ck = Checkpoint::open(&model)?;
            let opts = Opts { device, expert_gib, ctx, counts: read_counts(expert_counts)?, stages };
            let mut m = Model::load(&ck, &model, opts)?;
            eprintln!("[sage] {} ({} dispatches per step)", m.describe(), m.dispatches());
            let p = bespoke_sdk_sample::SamplerParams { temperature, seed, ..Default::default() };
            let mut samples: Vec<f64> = vec![];
            for rep in 0..reps.max(1) {
                m.reset();
                let t0 = std::time::Instant::now();
                let mut logits = m.prefill(&ids)?;
                eprintln!("[sage] rep {rep}: prefill {} tokens in {:.2} s", ids.len(), t0.elapsed().as_secs_f64());
                let (mut out, mut printed) = (Vec::<u32>::new(), 0usize);
                let t1 = std::time::Instant::now();
                let mut stdout = std::io::stdout();
                while out.len() < max_tokens && ids.len() + out.len() + 1 < ctx {
                    let pos = (ids.len() + out.len()) as u64;
                    let next = bespoke_sdk_sample::sample(&logits, &p, &out, pos);
                    if next == m.cfg.eos_token_id {
                        break;
                    }
                    out.push(next);
                    if reps == 1 {
                        let s = tok.decode(&out)?;
                        if !s.ends_with('\u{fffd}') {
                            write!(stdout, "{}", &s[printed..])?;
                            stdout.flush()?;
                            printed = s.len();
                        }
                    }
                    logits = m.step(next)?;
                }
                let ms = 1e3 * t1.elapsed().as_secs_f64() / out.len().max(1) as f64;
                if reps == 1 {
                    println!();
                }
                eprintln!("[sage] rep {rep}: {} tokens, {:.2} ms/token", out.len(), ms);
                samples.push(ms);
            }
            samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med = samples[samples.len() / 2];
            eprintln!("[sage] BENCH median {:.2} ms/token over {} reps = {:.1} t/s", med, samples.len(), 1e3 / med);
            if std::env::var("BESPOKE_PROF").is_ok() {
                eprintln!("[sage] GPU time by pipeline (descending):");
                for (name, ms, n) in m.profile().iter().take(14) {
                    eprintln!("  {name:<20} {ms:9.1} ms  {n:7} dispatches");
                }
            }
        }
        Cmd::Forward { model, inputs, cases, out, ctx, device, expert_gib, expert_counts, stages } => {
            use std::io::Write;
            let inputs = bespoke_oracle::Inputs::open(&inputs)?;
            let ids: Vec<String> = inputs.cases.keys().filter(|id| cases.is_empty() || cases.contains(id)).cloned().collect();
            anyhow::ensure!(!ids.is_empty(), "no matching cases");
            let longest = ids.iter().map(|id| inputs.cases[id].token_ids.len()).max().unwrap_or(0);
            let opts = Opts { device, expert_gib, ctx: ctx.unwrap_or(longest + 8), counts: read_counts(expert_counts)?, stages };
            let ck = Checkpoint::open(&model)?;
            let t0 = std::time::Instant::now();
            let mut m = Model::load(&ck, &model, opts)?;
            eprintln!("[sage] loaded in {:.1} s: {}", t0.elapsed().as_secs_f64(), m.describe());
            std::fs::create_dir_all(&out)?;
            let vocab = m.cfg.vocab_size;
            let mut manifest = vec![];
            for id in &ids {
                let case = &inputs.cases[id];
                let positions = case.positions();
                let t = std::time::Instant::now();
                let mut f = std::io::BufWriter::new(std::fs::File::create(out.join(format!("{id}.f32")))?);
                let (mut nonfinite, mut rows) = (0u64, 0usize);
                m.reset();
                for (p, &tok) in case.token_ids.iter().enumerate() {
                    let logits = m.step(tok)?;
                    if positions.binary_search(&p).is_err() {
                        continue;
                    }
                    nonfinite += logits.iter().filter(|x| !x.is_finite()).count() as u64;
                    for x in &logits {
                        f.write_all(&x.to_le_bytes())?;
                    }
                    rows += 1;
                }
                f.flush()?;
                let dt = t.elapsed().as_secs_f64();
                eprintln!("[sage] {id}: {rows} rows in {dt:.1} s ({:.0} t/s), {nonfinite} non-finite", case.token_ids.len() as f64 / dt);
                manifest.push(json!({"id": id, "logits_file": format!("{id}.f32"), "shape": [rows, vocab],
                    "nonfinite_count": nonfinite, "positions": positions}));
            }
            std::fs::write(out.join("manifest.json"), serde_json::to_vec_pretty(&json!({"engine": "cherry-sage-vulkan", "cases": manifest}))?)?;
        }
        Cmd::Bench { model, inputs, cases, iters, device, expert_gib, expert_counts, ctx, stages } => {
            let inputs = bespoke_oracle::Inputs::open(&inputs)?;
            let id = cases.first().cloned().or_else(|| inputs.cases.keys().next().cloned()).ok_or_else(|| anyhow::anyhow!("no cases"))?;
            let ck = Checkpoint::open(&model)?;
            let opts = Opts { device, expert_gib, ctx, counts: read_counts(expert_counts)?, stages };
            let mut m = Model::load(&ck, &model, opts)?;
            let toks: Vec<u32> = inputs.cases[&id].token_ids.iter().cloned().take(512).collect();
            m.reset();
            let _ = m.prefill(&toks)?;
            let t = toks[0];
            let mut timings = vec![];
            let ts = std::time::Instant::now();
            for _ in 0..iters {
                let _ = m.step(t)?;
            }
            timings.push(("step", ts.elapsed().as_secs_f64() / iters as f64));
            let ts = std::time::Instant::now();
            for _ in 0..iters {
                m.truncate(toks.len());
                let _ = m.prefill(&[t])?;
            }
            timings.push(("prefill 1 row", ts.elapsed().as_secs_f64() / iters as f64));
            let ts = std::time::Instant::now();
            for _ in 0..iters {
                m.truncate(toks.len());
                let _ = m.prefill_verify(&[t, t, t, t, t])?;
            }
            timings.push(("verify 5 rows", ts.elapsed().as_secs_f64() / iters as f64));
            let ts = std::time::Instant::now();
            for _ in 0..iters {
                let _ = m.mtp_step(t, toks.len() - 1)?;
            }
            timings.push(("mtp step", ts.elapsed().as_secs_f64() / iters as f64));
            for (name, s) in timings {
                eprintln!("[sage] bench {name}: {:.2} ms", s * 1e3);
            }
        }
        Cmd::Spec { model, inputs, cases, max_tokens, k, reps, device, expert_gib, expert_counts, ctx, stages } => {
            anyhow::ensure!((1..=7).contains(&k), "k must be 1..=7 (the verify covers k+1 rows)");
            let inputs = bespoke_oracle::Inputs::open(&inputs)?;
            let ids: Vec<String> = inputs.cases.keys().filter(|id| cases.is_empty() || cases.contains(id)).cloned().collect();
            anyhow::ensure!(!ids.is_empty(), "no matching cases");
            let ck = Checkpoint::open(&model)?;
            let opts = Opts { device, expert_gib, ctx, counts: read_counts(expert_counts)?, stages };
            let mut m = Model::load(&ck, &model, opts)?;
            anyhow::ensure!(m.has_mtp(), "checkpoint has no MTP head");
            let argmax = |v: &[f32]| -> u32 {
                v.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |b, (j, &x)| if x > b.1 { (j, x) } else { b }).0 as u32
            };
            for id in &ids {
                let toks = &inputs.cases[id].token_ids;
                for rep in 0..reps {
                    m.reset();
                    let mut logits = m.prefill(toks)?;
                    m.mtp_fill(0, toks.len())?;
                    let mut pos = toks.len();
                    let mut emitted: Vec<u32> = vec![];
                    let (mut acc, mut rounds) = (0usize, 0usize);
                    let (mut t_draft, mut t_save, mut t_verify, mut t_replay) = (0f64, 0f64, 0f64, 0f64);
                    let t0 = std::time::Instant::now();
                    while emitted.len() < max_tokens && pos + k + 1 < ctx {
                        // Draft: t1 is the main model's own next token, the rest come from the head, chained.
                        let t1 = argmax(&logits);
                        let mut drafts = vec![t1];
                        let ts = std::time::Instant::now();
                        let (dl, mut dh) = m.mtp_step_h(t1, pos - 1, None)?;
                        let mut cur = argmax(&dl);
                        drafts.push(cur);
                        for _ in 1..k {
                            let (l2, h2) = m.mtp_step_h(cur, pos, Some(&dh))?;
                            dh = h2;
                            cur = argmax(&l2);
                            drafts.push(cur);
                        }
                        t_draft += ts.elapsed().as_secs_f64();
                        // Verify: one pass over k+1 rows; row i's argmax is the main model's token after drafts[i].
                        let save_pos = pos;
                        let ts = std::time::Instant::now();
                        m.state_save()?;
                        t_save += ts.elapsed().as_secs_f64();
                        let ts = std::time::Instant::now();
                        let (rows, vlog) = m.prefill_verify(&drafts)?;
                        t_verify += ts.elapsed().as_secs_f64();
                        let mut n = 0usize;
                        while n < k && rows[n] == drafts[n + 1] {
                            n += 1;
                        }
                        emitted.extend_from_slice(&drafts[..n + 1]);
                        acc += n;
                        rounds += 1;
                        if n + 1 == drafts.len() {
                            logits = vlog;
                            pos = save_pos + drafts.len();
                            m.mtp_fill(save_pos, drafts.len())?;
                        } else {
                            let ts = std::time::Instant::now();
                            m.state_load()?;
                            m.truncate(save_pos);
                            logits = m.prefill(&drafts[..n + 1])?;
                            pos = save_pos + n + 1;
                            m.mtp_fill(save_pos, n + 1)?;
                            t_replay += ts.elapsed().as_secs_f64();
                        }
                        emitted.truncate(max_tokens);
                    }
                    let el = t0.elapsed().as_secs_f64();
                    eprintln!(
                        "[sage] spec {id} rep {rep}: {} tokens in {:.2} s = {:.1} t/s, {rounds} rounds, acceptance {:.3} of k={k}",
                        emitted.len(),
                        el,
                        emitted.len() as f64 / el,
                        acc as f64 / (rounds * k).max(1) as f64
                    );
                    if std::env::var("BESPOKE_SPEC_TEXT").is_ok() {
                        eprintln!("[sage] first tokens: {:?}", &emitted[..emitted.len().min(24)]);
                    }
                    eprintln!("[sage] breakdown: draft {t_draft:.2}s save {t_save:.2}s verify {t_verify:.2}s replay {t_replay:.2}s");
                }
            }
        }
        Cmd::VerifyCheck { model, inputs, cases, device, expert_gib, expert_counts, stages } => {
            let inputs = bespoke_oracle::Inputs::open(&inputs)?;
            let ids: Vec<String> = inputs.cases.keys().filter(|id| cases.is_empty() || cases.contains(id)).cloned().collect();
            anyhow::ensure!(!ids.is_empty(), "no matching cases");
            let ck = Checkpoint::open(&model)?;
            let opts = Opts { device, expert_gib, ctx: 4096, counts: read_counts(expert_counts)?, stages };
            let mut m = Model::load(&ck, &model, opts)?;
            let argmax = |v: &[f32]| -> u32 {
                v.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |b, (j, &x)| if x > b.1 { (j, x) } else { b }).0 as u32
            };
            let (mut ok, mut tot) = (0usize, 0usize);
            for id in &ids {
                let toks = &inputs.cases[id].token_ids;
                let t = toks.len().min(8);
                m.reset();
                let ver = m.prefill_verify(&toks[..t])?.0;
                m.reset();
                let mut dec = vec![];
                for &tk in &toks[..t] {
                    dec.push(argmax(&m.step(tk)?));
                }
                let same = ver.iter().zip(&dec).filter(|(a, b)| a == b).count();
                eprintln!("[sage] {id}: verify rows {same}/{t} match the decode path (ver {:?} dec {:?})", &ver, &dec);
                ok += same;
                tot += t;
            }
            eprintln!("[sage] verify vs decode: {ok}/{tot} rows identical");
        }
        Cmd::MtpCheck { model, inputs, cases, device, expert_gib, expert_counts, ctx, stages } => {
            let inputs = bespoke_oracle::Inputs::open(&inputs)?;
            let ids: Vec<String> = inputs.cases.keys().filter(|id| cases.is_empty() || cases.contains(id)).cloned().collect();
            anyhow::ensure!(!ids.is_empty(), "no matching cases");
            let longest = ids.iter().map(|id| inputs.cases[id].token_ids.len()).max().unwrap_or(0);
            let ck = Checkpoint::open(&model)?;
            let opts = Opts { device, expert_gib, ctx: ctx.unwrap_or(longest + 8), counts: read_counts(expert_counts)?, stages };
            let mut m = Model::load(&ck, &model, opts)?;
            eprintln!("[sage] {} (MTP head: {})", m.describe(), m.has_mtp());
            anyhow::ensure!(m.has_mtp(), "this checkpoint has no MTP head");
            let (mut agree, mut total) = (0usize, 0usize);
            let mut hits = [0usize; 5];
            let mut hits2 = [0usize; 5];
            for id in &ids {
                let case = &inputs.cases[id];
                m.reset();
                let toks = &case.token_ids;
                let mut logits = m.prefill(&toks[..1])?;
                let (mut a, mut t) = (0usize, 0usize);
                for p in 1..toks.len() - 1 {
                    logits = m.step(toks[p])?;
                    let ml = m.mtp_step(toks[p], p)?;
                    let ml2 = m.mtp_step(toks[p + 1], p)?;
                    let best = ml.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |b, (j, &x)| if x > b.1 { (j, x) } else { b }).0 as u32;
                    let best2 = ml2.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |b, (j, &x)| if x > b.1 { (j, x) } else { b }).0 as u32;
                    for d in 1..=4 {
                        if p + d < toks.len() {
                            if best == toks[p + d] {
                                hits[d] += 1;
                            }
                            if best2 == toks[p + d] {
                                hits2[d] += 1;
                            }
                        }
                    }
                    if std::env::var("BESPOKE_MTP_DEBUG").is_ok() && t < 3 {
                        let mut top: Vec<(usize, f32)> = ml.iter().enumerate().map(|(j, &x)| (j, x)).collect();
                        top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
                        let mut mtop: Vec<(usize, f32)> = logits.iter().enumerate().map(|(j, &x)| (j, x)).collect();
                        mtop.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
                        eprintln!("[mtpdbg] p={p} want={} mtp_top={:?} main_top={:?} mtp_max={:.3} main_max={:.3}",
                            toks[p + 1], &top[..5], &mtop[..3], top[0].1, mtop[0].1);
                    }
                    if best == toks[p + 1] {
                        a += 1;
                    }
                    t += 1;
                }
                let _ = logits;
                eprintln!("[sage] {id}: MTP top-1 {a}/{t}");
                agree += a;
                total += t;
            }
            eprintln!("[sage] MTP top-1 agreement {:.4} ({agree}/{total})", agree as f64 / total.max(1) as f64);
            eprintln!("[sage] offset hits +1..+4: {:?} of {total}", &hits[1..]);
            eprintln!("[sage] offset hits (embed next token) +1..+4: {:?} of {total}", &hits2[1..]);
        }
    }
    Ok(())
}
