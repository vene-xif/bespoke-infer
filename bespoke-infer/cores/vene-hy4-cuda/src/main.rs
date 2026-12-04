//! vene-hy4-cuda: the Hy4-Flash core on VENE (bespoke-infer/cores/vene-hy4-cuda/plans/hy4-core.md).
//!
//!   vene-hy4-cuda kld --gguf DIR --base BASE.kld --ref REF.kld [--chunks N] [--save OUT.kld]
//!       KL divergence against a reference's log-probabilities (llama.cpp --kl-divergence-base layout; Maya's
//!       `--kld-save` writes one): each chunk's first half as the prompt, then windows with every row's logits.
//!   vene-hy4-cuda gen --gguf DIR --prompt TEXT [--n N] [--raw]
//!       greedy tokens after a prompt (rendered with the chat template unless --raw).

use anyhow::{ensure, Context, Result};
use bespoke_hy4_cuda::model::{Model, Options, W};
use clap::{Parser, Subcommand};
use std::io::{Read, Write};
use std::path::PathBuf;

#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(clap::Args, Clone)]
struct ModelArgs {
    /// GGUF shards (files or a directory)
    #[arg(long, default_value = "/mnt/barbara/bespoke/models/Hy4-Flash-Maya-M")]
    gguf: Vec<PathBuf>,
    #[arg(long, default_value_t = 8192)]
    max_ctx: usize,
    /// routing profile (u32 [layers][experts]) choosing the VRAM-resident experts
    #[arg(long)]
    profile: Option<PathBuf>,
    /// MB of VRAM left free after loading
    #[arg(long, default_value_t = 1024)]
    reserve_mb: usize,
    #[arg(long)]
    max_res: Option<usize>,
    /// count routings and add them to this profile file at the end
    #[arg(long)]
    profile_out: Option<PathBuf>,
    /// the DFly2 drafter GGUF (tools/hy4/dfly_gguf.py): speculative decoding in `serve`
    #[arg(long)]
    dfly: Option<PathBuf>,
}

impl ModelArgs {
    fn load(&self) -> Result<Model> {
        let mut m = Model::load(&Options { gguf: self.gguf.clone(), max_ctx: self.max_ctx, profile: self.profile.clone(), reserve: self.reserve_mb << 20, max_res: self.max_res, count_routes: self.profile_out.is_some() })?;
        if let Some(p) = &self.dfly {
            m.load_dfly(p)?;
        }
        Ok(m)
    }
}

#[derive(Subcommand)]
enum Cmd {
    Kld {
        #[command(flatten)]
        m: ModelArgs,
        #[arg(long)]
        base: PathBuf,
        #[arg(long = "ref")]
        reference: Option<PathBuf>,
        #[arg(long, default_value_t = 0)]
        chunks: usize,
        #[arg(long)]
        save: Option<PathBuf>,
    },
    /// Speed on fixed text: the prompt, then a fixed continuation fed one token at a time (teacher-forced), so two
    /// settings see the same tokens and routes. The continuation comes from --tokens (written by a first greedy run).
    Bench {
        #[command(flatten)]
        m: ModelArgs,
        #[arg(long)]
        prompt: String,
        /// the continuation's token ids (one per line); created by greedy decoding when missing
        #[arg(long)]
        tokens: PathBuf,
        #[arg(long, default_value_t = 256)]
        n: usize,
        #[arg(long)]
        raw: bool,
        /// prompt from a file instead (raw text, or a JSON messages array when it ends in .json)
        #[arg(long)]
        prompt_file: Option<PathBuf>,
        /// the prompt as token ids (whitespace-separated), used as is
        #[arg(long)]
        prompt_ids: Option<PathBuf>,
    },
    /// The core's contract endpoint (OpenAI chat API) for bespoke-shell
    Serve {
        #[command(flatten)]
        m: ModelArgs,
        #[arg(long, default_value = "127.0.0.1:8097")]
        addr: String,
        #[arg(long, default_value = "hy4-flash")]
        name: String,
        #[arg(long, default_value_t = 65536)]
        max_tokens: usize,
        /// thinking when a request does not say
        #[arg(long, default_value_t = true)]
        thinking: bool,
    },
    /// Component checks of the prompt path against host references
    Selftest {
        #[command(flatten)]
        m: ModelArgs,
    },
    Gen {
        #[command(flatten)]
        m: ModelArgs,
        #[arg(long)]
        prompt: String,
        #[arg(long, default_value_t = 32)]
        n: usize,
        #[arg(long)]
        raw: bool,
    },
}

fn log_softmax(x: &[f32]) -> Vec<f64> {
    let mx = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let s: f64 = x.iter().map(|&v| ((v as f64) - mx).exp()).sum();
    let l = mx + s.ln();
    x.iter().map(|&v| v as f64 - l).collect()
}

fn argmax(x: &[f32]) -> usize {
    let mut b = 0;
    for i in 1..x.len() {
        if x[i] > x[b] {
            b = i;
        }
    }
    b
}

fn kld(m: &ModelArgs, base: &PathBuf, reference: Option<&PathBuf>, chunks: usize, save: Option<&PathBuf>) -> Result<()> {
    let mut f = std::fs::File::open(base).with_context(|| format!("{}", base.display()))?;
    let mut hd = [0u8; 20];
    f.read_exact(&mut hd)?;
    ensure!(&hd[..8] == b"_logits_", "{}: not a --kl-divergence-base file", base.display());
    let n_ctx = i32::from_le_bytes(hd[8..12].try_into().unwrap()) as usize;
    let n_vocab = i32::from_le_bytes(hd[12..16].try_into().unwrap()) as usize;
    let n_chunk = i32::from_le_bytes(hd[16..20].try_into().unwrap()) as usize;
    let mut tb = vec![0u8; n_chunk * n_ctx * 4];
    f.read_exact(&mut tb)?;
    let tokens: Vec<u32> = tb.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap()) as u32).collect();
    let first = n_ctx / 2;
    let nrow = n_ctx - 1 - first;
    let nv = 2 * n_vocab.div_ceil(2) + 4;
    let chunks = if chunks > 0 { chunks.min(n_chunk) } else { n_chunk };
    let mut rf = match reference {
        Some(r) => {
            let mut rf = std::fs::File::open(r).with_context(|| format!("{}", r.display()))?;
            let mut h2 = [0u8; 20];
            rf.read_exact(&mut h2)?;
            ensure!(h2[8..16] == hd[8..16], "reference geometry differs");
            let rc = i32::from_le_bytes(h2[16..20].try_into().unwrap()) as usize;
            let mut rt = vec![0u8; rc * n_ctx * 4];
            rf.read_exact(&mut rt)?;
            ensure!(rt[..chunks * n_ctx * 4] == tb[..chunks * n_ctx * 4], "reference tokens differ from the base file's");
            Some(rf)
        }
        None => None,
    };
    let mut out = match save {
        Some(p) => {
            let mut o = std::io::BufWriter::new(std::fs::File::create(p)?);
            o.write_all(b"_logits_")?;
            for v in [n_ctx as i32, n_vocab as i32, chunks as i32] {
                o.write_all(&v.to_le_bytes())?;
            }
            o.write_all(&tb[..chunks * n_ctx * 4])?;
            Some(o)
        }
        None => None,
    };
    let mut model = m.load()?;
    ensure!(model.g.n_vocab == n_vocab, "vocabulary {n_vocab}, the model's {}", model.g.n_vocab);
    let (mut kl, mut nll_me, mut nll_ref, mut n, mut same) = (0f64, 0f64, 0f64, 0usize, 0usize);
    let mut kls: Vec<f64> = vec![];
    let mut refrow = vec![0u8; nrow * nv * 2];
    for c in 0..chunks {
        let ids = &tokens[c * n_ctx..(c + 1) * n_ctx];
        if let Some(rf) = rf.as_mut() {
            rf.read_exact(&mut refrow)?;
        }
        let t0 = std::time::Instant::now();
        model.tokens.clear();
        model.forward(&ids[..first], 0, 0)?;
        let t1 = std::time::Instant::now();
        let mut p = first;
        while p < n_ctx - 1 {
            let t = W.min(n_ctx - 1 - p);
            let logits = model.forward(&ids[p..p + t], p, t)?;
            for r in 0..t {
                let row = p + r - first;
                let me = &logits[r * n_vocab..(r + 1) * n_vocab];
                let lp = log_softmax(me);
                let tok = ids[p + r + 1] as usize;
                nll_me -= lp[tok];
                if let Some(o) = out.as_mut() {
                    let (lo, hi) = lp.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)));
                    let sc = ((hi - lo) / 65535.0) as f32;
                    let mn = lo as f32;
                    let mut rowb = Vec::with_capacity(nv * 2);
                    rowb.extend_from_slice(&sc.to_le_bytes());
                    rowb.extend_from_slice(&mn.to_le_bytes());
                    for &v in &lp {
                        let q = ((v - mn as f64) / sc as f64).round().clamp(0.0, 65535.0) as u16;
                        rowb.extend_from_slice(&q.to_le_bytes());
                    }
                    rowb.resize(nv * 2, 0);
                    o.write_all(&rowb)?;
                }
                if rf.is_some() {
                    let rr = &refrow[row * nv * 2..(row + 1) * nv * 2];
                    let scale = f32::from_le_bytes(rr[0..4].try_into().unwrap()) as f64;
                    let minlp = f32::from_le_bytes(rr[4..8].try_into().unwrap()) as f64;
                    let q = |i: usize| u16::from_le_bytes([rr[8 + 2 * i], rr[9 + 2 * i]]) as f64;
                    let mut k = 0f64;
                    let mut ra = 0usize;
                    for i in 0..n_vocab {
                        let lr = minlp + scale * q(i);
                        k += lr.exp() * (lr - lp[i]);
                        if q(i) > q(ra) {
                            ra = i;
                        }
                    }
                    nll_ref -= minlp + scale * q(tok);
                    if std::env::var("HY4_KLD_DUMP").is_ok() {
                        eprintln!("KLROW {c} {} {k:.5} {} {} {}", p + r, argmax(me), ra, ids[p + r]);
                    }
                    kl += k;
                    kls.push(k);
                    same += (argmax(me) == ra) as usize;
                }
                n += 1;
            }
            p += t;
        }
        let t2 = std::time::Instant::now();
        println!(
            "chunk {c}: prompt {first} tokens {:.1} s ({:.0} tok/s), {nrow} scored in {:.1} s; running KL {:.5}, top-1 same {:.2}%, PPL {:.3}",
            (t1 - t0).as_secs_f64(),
            first as f64 / (t1 - t0).as_secs_f64(),
            (t2 - t1).as_secs_f64(),
            if kls.is_empty() { 0.0 } else { kl / kls.len() as f64 },
            if kls.is_empty() { 0.0 } else { 100.0 * same as f64 / kls.len() as f64 },
            (nll_me / n as f64).exp()
        );
        std::io::stdout().flush()?;
    }
    if let Some(p) = &m.profile_out {
        model.save_profile(p)?;
    }
    if !kls.is_empty() {
        kls.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let m = kls.len();
        println!(
            "KLD over {m} positions: mean {:.6}, median {:.6}, p99 {:.6}, max {:.6}",
            kl / m as f64,
            kls[m / 2],
            kls[(m as f64 * 0.99) as usize],
            kls[m - 1]
        );
        println!("top-1 same: {:.3}%; PPL this {:.4}, reference {:.4}", 100.0 * same as f64 / m as f64, (nll_me / n as f64).exp(), (nll_ref / m as f64).exp());
    }
    Ok(())
}

fn gen(m: &ModelArgs, prompt: &str, n: usize, raw: bool) -> Result<()> {
    let dir = m.gguf[0].clone();
    let tok = bespoke_sdk_tokenize::Tokenizer::open(&dir)?;
    let text = if raw {
        prompt.to_owned()
    } else {
        let tpl = bespoke_sdk_tokenize::ChatTemplate::open(&dir, None)?;
        let msgs = serde_json::json!([{"role": "user", "content": prompt}]);
        tpl.render(&msgs, None, true, &serde_json::Map::new())?
    };
    let ids = tok.encode(&text)?;
    eprintln!("prompt: {} tokens", ids.len());
    let mut model = m.load()?;
    let t0 = std::time::Instant::now();
    let mut logits = model.forward(&ids, 0, 1)?;
    let t1 = std::time::Instant::now();
    let mut out = vec![];
    let mut p = ids.len();
    for _ in 0..n {
        let next = argmax(&logits) as u32;
        out.push(next);
        if next == model.g.eos {
            break;
        }
        logits = model.forward(&[next], p, 1)?;
        p += 1;
    }
    let t2 = std::time::Instant::now();
    println!("{}", tok.decode(&out)?);
    eprintln!(
        "prompt {:.2} s ({:.1} tok/s); {} tokens in {:.2} s ({:.2} tok/s)",
        (t1 - t0).as_secs_f64(),
        ids.len() as f64 / (t1 - t0).as_secs_f64(),
        out.len(),
        (t2 - t1).as_secs_f64(),
        out.len() as f64 / (t2 - t1).as_secs_f64()
    );
    Ok(())
}

fn render(dir: &std::path::Path, prompt: &str, raw: bool) -> Result<String> {
    if raw {
        return Ok(prompt.to_owned());
    }
    let tpl = bespoke_sdk_tokenize::ChatTemplate::open(dir, None)?;
    let msgs = serde_json::json!([{"role": "user", "content": prompt}]);
    tpl.render(&msgs, None, true, &serde_json::Map::new())
}

fn bench(m: &ModelArgs, prompt: &str, prompt_file: Option<&PathBuf>, prompt_ids: Option<&PathBuf>, tokens: &PathBuf, n: usize, raw: bool) -> Result<()> {
    let dir = m.gguf[0].clone();
    let tok = bespoke_sdk_tokenize::Tokenizer::open(&dir)?;
    let text = match prompt_file {
        Some(p) if p.extension().is_some_and(|e| e == "json") => {
            let msgs: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(p)?)?;
            let tpl = bespoke_sdk_tokenize::ChatTemplate::open(&dir, None)?;
            tpl.render(&msgs, None, true, &serde_json::Map::new())?
        }
        Some(p) => render(&dir, &std::fs::read_to_string(p)?, raw)?,
        None => render(&dir, prompt, raw)?,
    };
    let ids: Vec<u32> = match prompt_ids {
        Some(p) => std::fs::read_to_string(p)?.split_whitespace().map(|x| x.parse().unwrap()).collect(),
        None => tok.encode(&text)?,
    };
    let mut model = m.load()?;
    let t0 = std::time::Instant::now();
    let mut logits = model.forward(&ids, 0, 1)?;
    let tp = t0.elapsed().as_secs_f64();
    model.plan_stats()?;
    let forced: Option<Vec<u32>> = std::fs::read_to_string(tokens).ok().map(|s| s.lines().filter_map(|l| l.trim().parse().ok()).collect());
    let mut out = vec![];
    let mut p = ids.len();
    let mut times = vec![];
    for i in 0..n {
        let next = match &forced {
            Some(f) if i < f.len() => f[i],
            Some(_) => break,
            None => argmax(&logits) as u32,
        };
        out.push(next);
        let t1 = std::time::Instant::now();
        logits = model.forward(&[next], p, 1)?;
        times.push(t1.elapsed().as_secs_f64());
        p += 1;
    }
    if forced.is_none() {
        std::fs::write(tokens, out.iter().map(|t| format!("{t}\n")).collect::<String>())?;
    }
    let tot: f64 = times.iter().sum();
    let mut st = times.clone();
    st.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "bench: prompt {} tokens {:.2} s ({:.1} tok/s); decode {} tokens {:.2} ms/token mean ({:.2} tok/s), median {:.2} ms",
        ids.len(),
        tp,
        ids.len() as f64 / tp,
        times.len(),
        tot * 1e3 / times.len() as f64,
        times.len() as f64 / tot,
        st[st.len() / 2] * 1e3
    );
    let ps = model.plan_stats()?;
    if ps[0] > 0 {
        println!(
            "bench: decode routes {} hit {:.3} (uniques {}, missed {}, CPU {}, PCIe {}) per token: missed {:.1}, CPU {:.1}, skipped picks {:.1}, prefetched {:.1}",
            ps[0],
            1.0 - ps[3] as f64 / ps[0] as f64,
            ps[1],
            ps[2],
            ps[4],
            ps[2] - ps[4],
            ps[2] as f64 / times.len() as f64,
            ps[4] as f64 / times.len() as f64,
            ps[5] as f64 / times.len() as f64,
            ps[6] as f64 / times.len() as f64
        );
    }
    Ok(())
}

struct Hy4Backend {
    m: Model,
    /// the position the last verify started at
    vp0: usize,
}

impl bespoke_serve::Backend for Hy4Backend {
    fn reset(&mut self) -> Result<()> {
        self.m.tokens.clear();
        Ok(())
    }
    fn step(&mut self, token: u32) -> Result<Vec<f32>> {
        let p = self.m.tokens.len();
        self.m.forward(&[token], p, 1)
    }
    fn tokens(&self) -> &[u32] {
        &self.m.tokens
    }
    fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        let p = self.m.tokens.len();
        if tokens.is_empty() {
            anyhow::bail!("empty prefill");
        }
        self.m.forward(tokens, p, 1)
    }
    fn spec_k(&self) -> usize {
        if self.m.dfly.is_some() {
            std::env::var("HY4_SPEC_K").ok().and_then(|v| v.parse().ok()).unwrap_or(bespoke_hy4_cuda::dfly::NQ - 1).min(bespoke_hy4_cuda::dfly::NQ - 1)
        } else if std::env::var("BESPOKE_LOOKUP").as_deref() == Ok("1") {
            // prompt-lookup drafts only (the serve SDK's suffix drafter): the speculative loop runs, draft_topk offers none
            7
        } else {
            0
        }
    }
    fn draft_topk(&mut self, prev: u32, offset: usize) -> Result<Option<Vec<(u32, f32)>>> {
        if self.m.dfly.is_none() {
            return Ok(None);
        }
        if offset == 0 {
            if !self.m.dfly_ready() {
                return Ok(None);
            }
            self.m.dfly_block(prev)?;
        }
        Ok(Some(self.m.dfly_row(offset + 1, prev)?))
    }
    fn verify(&mut self, toks: &[u32]) -> Result<Vec<Vec<f32>>> {
        let p = self.m.tokens.len();
        self.vp0 = p;
        let nv = self.m.g.n_vocab;
        let l = self.m.forward(toks, p, toks.len())?;
        Ok(l.chunks_exact(nv).map(|c| c.to_vec()).collect())
    }
    fn accept(&mut self, keep: usize) -> Result<()> {
        let n = self.vp0 + keep;
        if n < self.m.tokens.len() {
            anyhow::ensure!(self.m.rollback(n), "rollback to {n} failed");
        }
        Ok(())
    }
    fn restore(&mut self, prompt: &[u32], max_pos: usize) -> Result<usize> {
        let have = &self.m.tokens;
        let mut n = 0;
        while n < have.len() && n < prompt.len() && have[n] == prompt[n] {
            n += 1;
        }
        let n = n.min(max_pos);
        if n > 0 && self.m.rollback(n) {
            return Ok(n);
        }
        self.m.tokens.clear();
        Ok(0)
    }
}

fn serve(m: &ModelArgs, addr: &str, name: &str, max_tokens: usize, thinking: bool) -> Result<()> {
    let info = bespoke_serve::contract::CoreInfo {
        name: name.to_owned(),
        model_dir: m.gguf[0].clone(),
        ctx: m.max_ctx,
        max_tokens,
        default_thinking: thinking,
        features: serde_json::json!({"tools": true, "thinking": true, "streaming": true, "logprobs": true, "speculation": m.dfly.is_some(),
                                     "tokenize": true, "raw_completion": true, "vision": false}),
        extra: serde_json::json!({"core": "vene-hy4-cuda", "machine": "vene", "quant": "Hy4-Flash-Maya-M"}),
    };
    let m = m.clone();
    bespoke_serve::contract::run(addr, info, move |jrx, _progress, ready| {
        let model = m.load()?;
        let mut backend = Hy4Backend { m: model, vp0: 0 };
        ready();
        bespoke_serve::server::worker_loop(&mut backend, jrx);
        Ok(())
    })
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match &cli.cmd {
        Cmd::Kld { m, base, reference, chunks, save } => kld(m, base, reference.as_ref(), *chunks, save.as_ref()),
        Cmd::Gen { m, prompt, n, raw } => gen(m, prompt, *n, *raw),
        Cmd::Selftest { m } => m.load()?.selftest(),
        Cmd::Serve { m, addr, name, max_tokens, thinking } => serve(m, addr, name, *max_tokens, *thinking),
        Cmd::Bench { m, prompt, tokens, n, raw, prompt_file, prompt_ids } => bench(m, prompt, prompt_file.as_ref(), prompt_ids.as_ref(), tokens, *n, *raw),
    }
}
