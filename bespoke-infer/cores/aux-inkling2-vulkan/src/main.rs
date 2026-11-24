//! aux-inkling2-vulkan: forward (oracle logits), bench, serve.

mod serve;

use anyhow::{Context, Result};
use bespoke_aux_inkling2::engine::{Batch, Engine};
use clap::{Parser, Subcommand};
use std::path::PathBuf;

#[derive(Parser)]
struct Cli {
    #[arg(long, default_value = "/home/vene/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf")]
    model: PathBuf,
    /// PCI addresses of card A (x16) and card B (x4)
    #[arg(long, default_value = "06:00.0")]
    card_a: String,
    #[arg(long, default_value = "05:00.0")]
    card_b: String,
    /// KV pool pages per card (default: all free VRAM)
    #[arg(long)]
    pool_pages: Option<usize>,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Timing only: decode steps of `seqs` sequences at a fake depth (KV pages allocated, contents irrelevant).
    BenchDepth {
        #[arg(long, default_value = "0,8192,32768,131072")]
        depths: String,
        #[arg(long, default_value_t = 1)]
        seqs: usize,
        #[arg(long, default_value_t = 16)]
        steps: usize,
    },
    /// State-move check (G4): park / unpark into another slot and checkpoint rollback must not change any logit.
    StateCheck {
        tokens: PathBuf,
        #[arg(long, default_value_t = 300)]
        prompt: usize,
        #[arg(long, default_value_t = 24)]
        steps: usize,
    },
    /// Multi-sequence check (G3): sequences from token files run solo, together in one microbatch, and pipelined in
    /// two; logits must match the solo runs.
    MultiCheck {
        files: Vec<PathBuf>,
        #[arg(long, default_value_t = 96)]
        len: usize,
        #[arg(long, default_value_t = 32)]
        chunk: usize,
    },
    /// Mixed load (server-like): sequence 0 decodes one token per step while sequence 1 prefills `chunk`-row chunks of
    /// a long prompt, the two in separate pipelined microbatches; repeated `reps` times (hang / race hunting).
    MixedCheck {
        decode: PathBuf,
        prompt: PathBuf,
        #[arg(long, default_value_t = 256)]
        chunk: usize,
        #[arg(long, default_value_t = 3)]
        reps: usize,
    },
    /// Batched decode check: two sequences decode together in one microbatch (one row each) for `steps` steps,
    /// repeated `reps` times; per-step logits compared with rep 0 (nondeterminism hunting).
    DecodeCheck {
        a: PathBuf,
        b: PathBuf,
        #[arg(long, default_value_t = 48)]
        steps: usize,
        #[arg(long, default_value_t = 3)]
        reps: usize,
    },
    /// mmv7 determinism stress on one device (identical dispatches compared bitwise).
    Mmv7Stress {
        #[arg(long, default_value = "06:00.0")]
        device: String,
        #[arg(long, default_value_t = 200)]
        reps: usize,
    },
    /// OpenAI-compatible server (sdk/serve) with the multi-sequence worker.
    Serve {
        #[arg(long, default_value = "0.0.0.0:8080")]
        addr: String,
        #[arg(long, default_value = "inkling-2-mini")]
        name: String,
        /// HF directory with tokenizer.json, config.json and the chat template
        #[arg(long, default_value = "/home/vene/models/inkling2/hf")]
        hf: PathBuf,
        /// concurrent sequences (resident slots)
        #[arg(long, default_value_t = 8)]
        slots: usize,
        /// checkpoint / parked-state slots in host memory
        #[arg(long, default_value_t = 24)]
        state_slots: usize,
        /// parked KV pages per card in host memory (2.2 MB each)
        #[arg(long, default_value_t = 2048)]
        host_pages: usize,
        #[arg(long, default_value_t = 32768)]
        max_tokens: usize,
        #[arg(long, default_value_t = 262144)]
        ctx: usize,
        /// KV format: k8v8 (q8_0) or k6v6 / k8v6 (6-bit, Hadamard-rotated; LOG L-012)
        #[arg(long, default_value = "k8v8")]
        kv: String,
    },
    /// Mat-vec bandwidth benchmark on one device.
    BenchMmv {
        #[arg(long, default_value = "06:00.0")]
        device: String,
    },
    /// Grid-barrier test for persistent kernels: `nwg` workgroups, `phases` dependent phases.
    /// Cross-card sync / transfer probe through shared host memory (persistent ping-pong, bulk, host-mediated).
    Xsync,
    GridTest {
        #[arg(long, default_value = "06:00.0")]
        device: String,
        #[arg(long, default_value_t = 36)]
        nwg: u32,
        #[arg(long, default_value_t = 1000)]
        phases: u32,
        #[arg(long, default_value_t = 1048576)]
        n: usize,
    },
    /// Streaming read bandwidth of one device.
    MemBw {
        #[arg(long, default_value = "06:00.0")]
        device: String,
    },
    /// Kernel self-tests against CPU references on one device.
    Selftest {
        #[arg(long, default_value = "06:00.0")]
        device: String,
        #[arg(long, default_value = "")]
        filter: String,
    },
    /// Logits for every position of a token file (u32 LE), written as f32 [positions, vocab_used].
    Forward {
        tokens: PathBuf,
        out: PathBuf,
        #[arg(long, default_value_t = 64)]
        chunk: usize,
        /// only the last position's logits (prefill speed runs)
        #[arg(long)]
        last_only: bool,
        /// all chunks in one pipelined run_many call (consecutive chunks on alternating microbatch slots)
        #[arg(long)]
        pipe: bool,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::BenchDepth { depths, seqs, steps } => {
            let mut e = Engine::new(&cli.model, [&cli.card_a, &cli.card_b], seqs.max(2), cli.pool_pages)?;
            for d in depths.split(',').map(|x| x.trim().parse::<usize>().unwrap()) {
                let pages_per = (d + steps + 1).div_ceil(256);
                anyhow::ensure!(pages_per * seqs <= e.npages(), "depth {d} x {seqs} needs {} pages, pool has {}", pages_per * seqs, e.npages());
                for s in 0..seqs {
                    e.set_pages(s, &((s * pages_per) as u32..((s + 1) * pages_per) as u32).collect::<Vec<_>>());
                    e.reset_res(s)?;
                }
                let mut times = vec![];
                for st in 0..steps {
                    let rows: Vec<(usize, u32, u32)> = (0..seqs).map(|s| (s, (d + st) as u32, 1000 + st as u32)).collect();
                    let t = std::time::Instant::now();
                    if seqs >= 2 {
                        let half = seqs.div_ceil(2);
                        let b0 = Batch { rows: rows[..half].to_vec(), outs: (0..half).collect() };
                        let b1 = Batch { rows: rows[half..].to_vec(), outs: (0..seqs - half).collect() };
                        e.run_many(&[b0, b1])?;
                    } else {
                        e.run(&Batch { rows, outs: vec![0] })?;
                    }
                    times.push(t.elapsed().as_secs_f64() * 1e3);
                }
                times.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let med = times[times.len() / 2];
                eprintln!("depth {d:7}: {seqs} seq: {med:.1} ms per step (median of {steps}), {:.1} tok/s aggregate", seqs as f64 * 1e3 / med);
                if e.prof {
                    let mut v: Vec<_> = e.profile.iter().map(|(k, v)| (*k, *v)).collect();
                    v.sort_by(|a, b| b.1 .0.partial_cmp(&a.1 .0).unwrap());
                    for (k, (ns, c)) in &v {
                        eprintln!("   {k:16} {:8.2} ms/step {c:6}", ns / 1e6 / steps as f64);
                    }
                    let (sum, n): (f64, u64) = v.iter().fold((0.0, 0), |a, (_, (ns, c))| (a.0 + ns, a.1 + *c as u64));
                    eprintln!("   {:16} {:8.2} ms/step {:6} (kernel time, both cards)", "sum", sum / 1e6 / steps as f64, n / steps as u64);
                    e.profile.clear();
                }
            }
        }
        Cmd::StateCheck { tokens, prompt, steps } => {
            use bespoke_aux_inkling2::kv::Kv;
            let raw = std::fs::read(&tokens)?;
            let toks: Vec<u32> = raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            anyhow::ensure!(toks.len() >= prompt + steps);
            let mut e = Engine::new(&cli.model, [&cli.card_a, &cli.card_b], 2, cli.pool_pages)?;
            let mut kv = Kv::new(&mut e, 2, 4, 64)?;
            // feed toks[from..to] to sequence s in chunks, returning the logits of every row
            fn feed(e: &mut Engine, kv: &mut Kv, s: usize, toks: &[u32], from: usize, to: usize, chunk: usize) -> Result<Vec<Vec<f32>>> {
                let mut out = vec![];
                let mut p = from;
                while p < to {
                    let n = chunk.min(to - p);
                    kv.reserve(e, s, p + n)?;
                    let r = kv.seq(s).res.unwrap();
                    let b = Batch { rows: (0..n).map(|i| (r, (p + i) as u32, toks[p + i])).collect(), outs: (0..n).collect() };
                    out.extend(e.run(&b)?);
                    kv.seq_mut(s).tokens.extend_from_slice(&toks[p..p + n]);
                    p += n;
                }
                Ok(out)
            }
            let same = |a: &[Vec<f32>], b: &[Vec<f32>]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits()));
            // reference (chunked like the rollback run: 0..ck, ck..prompt)
            let ck = prompt * 2 / 3;
            let s = kv.new_seq();
            kv.attach(&mut e, s, 0)?;
            feed(&mut e, &mut kv, s, &toks, 0, ck, 64)?;
            feed(&mut e, &mut kv, s, &toks, ck, prompt, 64)?;
            let base = feed(&mut e, &mut kv, s, &toks, prompt, prompt + steps, 1)?;
            kv.drop_seq(s);
            // park / unpark into the other slot
            let s = kv.new_seq();
            kv.attach(&mut e, s, 0)?;
            feed(&mut e, &mut kv, s, &toks, 0, ck, 64)?;
            feed(&mut e, &mut kv, s, &toks, ck, prompt, 64)?;
            anyhow::ensure!(kv.park(&mut e, s)?, "park failed");
            kv.unpark(&mut e, s, 1)?;
            let parked = feed(&mut e, &mut kv, s, &toks, prompt, prompt + steps, 1)?;
            eprintln!("park / unpark (slot 0 -> 1): bit-identical {}", same(&base, &parked));
            kv.drop_seq(s);
            // checkpoint, run on, roll back, re-feed
            let s = kv.new_seq();
            kv.attach(&mut e, s, 0)?;
            feed(&mut e, &mut kv, s, &toks, 0, ck, 64)?;
            kv.checkpoint(&e, s)?;
            feed(&mut e, &mut kv, s, &toks, ck, prompt + steps, 64)?;
            let back = kv.rollback(&mut e, s, ck + 5)?;
            anyhow::ensure!(back == ck, "rolled back to {back}, expected {ck}");
            feed(&mut e, &mut kv, s, &toks, ck, prompt, 64)?;
            let rolled = feed(&mut e, &mut kv, s, &toks, prompt, prompt + steps, 1)?;
            eprintln!("checkpoint at {ck}, rollback, re-feed: bit-identical {}", same(&base, &rolled));
            // fork from the checkpoint into the other slot while the source keeps its pages
            anyhow::ensure!(kv.rollback(&mut e, s, ck)? == ck);
            let f = kv.fork(&mut e, s, ck, 1)?;
            feed(&mut e, &mut kv, f, &toks, ck, prompt, 64)?;
            let forked = feed(&mut e, &mut kv, f, &toks, prompt, prompt + steps, 1)?;
            eprintln!("fork at {ck} (shared {} pages): bit-identical {}", ck / 256, same(&base, &forked));
            // the source continues on its own pages
            let src = feed(&mut e, &mut kv, s, &toks, ck, prompt, 64)?;
            let _ = src;
            let src2 = feed(&mut e, &mut kv, s, &toks, prompt, prompt + steps, 1)?;
            eprintln!("source after the fork: bit-identical {}", same(&base, &src2));
        }
        Cmd::DecodeCheck { a, b, steps, reps } => {
            let rd = |f: &PathBuf| -> Result<Vec<u32>> { Ok(std::fs::read(f)?.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()) };
            let (ta, tb) = (rd(&a)?, rd(&b)?);
            let mut e = Engine::new(&cli.model, [&cli.card_a, &cli.card_b], 2, cli.pool_pages)?;
            e.set_pages(0, &(0..4).collect::<Vec<_>>());
            e.set_pages(1, &(4..8).collect::<Vec<_>>());
            let maxd = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max);
            let mut first: Option<Vec<[Vec<f32>; 2]>> = None;
            // AUX_FILL_ALL=<hex pattern>: refill all slot / scratch buffers before each rep (stale-read hunting)
            let fill = std::env::var("AUX_FILL_ALL").ok().and_then(|v| u32::from_str_radix(v.trim_start_matches("0x"), 16).ok());
            for rep in 0..reps {
                e.reset_res(0)?;
                e.reset_res(1)?;
                if let Some(v) = fill {
                    e.fill_all(v)?;
                }
                let mut lgs = vec![];
                for s in 0..steps {
                    let b = Batch { rows: vec![(0, s as u32, ta[s % ta.len()]), (1, s as u32, tb[s % tb.len()])], outs: vec![0, 1] };
                    let mut lg = e.run(&b)?;
                    let l1 = lg.pop().unwrap();
                    let l0 = lg.pop().unwrap();
                    lgs.push([l0, l1]);
                }
                if let Some(f) = &first {
                    let bad: Vec<String> = f.iter().zip(&lgs).enumerate().filter_map(|(s, (x, y))| {
                        let (d0, d1) = (maxd(&x[0], &y[0]), maxd(&x[1], &y[1]));
                        (d0 > 0.0 || d1 > 0.0).then(|| format!("step {s}: {d0:.3} / {d1:.3}"))
                    }).take(4).collect();
                    eprintln!("rep {rep}: {}", if bad.is_empty() { "identical".to_string() } else { bad.join(", ") });
                } else {
                    first = Some(lgs);
                    eprintln!("rep 0 done");
                }
            }
        }
        Cmd::MixedCheck { decode, prompt, chunk, reps } => {
            let rd = |f: &PathBuf| -> Result<Vec<u32>> { Ok(std::fs::read(f)?.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()) };
            let (dt, pt) = (rd(&decode)?, rd(&prompt)?);
            let mut e = Engine::new(&cli.model, [&cli.card_a, &cli.card_b], 2, cli.pool_pages)?;
            let pp = pt.len().div_ceil(256) as u32;
            e.set_pages(0, &(0..4).collect::<Vec<_>>());
            e.set_pages(1, &(4..4 + pp).collect::<Vec<_>>());
            // per rep: the decoding sequence's logits at every step, then the prefilling sequence's final logits
            let mut first: Option<(Vec<Vec<f32>>, Vec<f32>)> = None;
            let maxd = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            for rep in 0..reps {
                e.reset_res(0)?;
                e.reset_res(1)?;
                let t0 = std::time::Instant::now();
                let (mut p1, mut step) = (0usize, 0usize);
                let (mut dec, mut last) = (vec![], vec![]);
                while p1 < pt.len() {
                    let n = chunk.min(pt.len() - p1);
                    let b0 = Batch { rows: vec![(0, step as u32, dt[step % dt.len()])], outs: vec![0] };
                    let b1 = Batch { rows: (0..n).map(|i| (1, (p1 + i) as u32, pt[p1 + i])).collect(), outs: if p1 + n == pt.len() { vec![n - 1] } else { vec![] } };
                    let lg = e.run_many(&[b0, b1])?;
                    dec.push(lg[0][0].clone());
                    if p1 + n == pt.len() {
                        last = lg[1][0].clone();
                    }
                    p1 += n;
                    step += 1;
                }
                match &first {
                    None => eprintln!("rep 0: {step} steps in {:.1}s", t0.elapsed().as_secs_f64()),
                    Some((d0, l0)) => {
                        let ds: Vec<String> = d0.iter().zip(&dec).map(|(a, b)| format!("{:.2}", maxd(a, b))).collect();
                        eprintln!("rep {rep}: {step} steps in {:.1}s; decode seq per step [{}]; prefill seq final {:.3}", t0.elapsed().as_secs_f64(), ds.join(" "), maxd(l0, &last));
                    }
                }
                if first.is_none() {
                    first = Some((dec, last));
                }
            }
        }
        Cmd::MultiCheck { files, len, chunk } => {
            let seqs: Vec<Vec<u32>> = files
                .iter()
                .map(|f| std::fs::read(f).map(|r| r.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).take(len).collect()))
                .collect::<std::io::Result<_>>()?;
            let ns = seqs.len();
            let mut e = Engine::new(&cli.model, [&cli.card_a, &cli.card_b], ns.max(2), cli.pool_pages)?;
            let ppseq = len.div_ceil(256) as u32;
            for s in 0..ns {
                e.set_pages(s, &(s as u32 * ppseq..(s as u32 + 1) * ppseq).collect::<Vec<_>>());
            }
            let run = |e: &mut Engine, mode: usize| -> Result<Vec<Vec<Vec<f32>>>> {
                for s in 0..ns {
                    e.reset_res(s)?;
                }
                let mut out: Vec<Vec<Vec<f32>>> = vec![vec![]; ns];
                let mk = |s: usize, p0: usize| -> Batch {
                    let ch = &seqs[s][p0..(p0 + chunk).min(seqs[s].len())];
                    Batch { rows: ch.iter().enumerate().map(|(i, &t)| (s, (p0 + i) as u32, t)).collect(), outs: (0..ch.len()).collect() }
                };
                let mut p0 = 0;
                while p0 < len {
                    match mode {
                        0 => {
                            for s in 0..ns {
                                out[s].extend(e.run(&mk(s, p0))?);
                            }
                        }
                        1 => {
                            let mut b = Batch::default();
                            let mut spans = vec![];
                            for s in 0..ns {
                                let x = mk(s, p0);
                                let o = b.rows.len();
                                spans.push((o, x.rows.len()));
                                b.outs.extend(x.outs.iter().map(|r| r + o));
                                b.rows.extend(x.rows);
                            }
                            let lg = e.run(&b)?;
                            let mut k = 0;
                            for (s, &(_, n)) in spans.iter().enumerate() {
                                out[s].extend(lg[k..k + n].iter().cloned());
                                k += n;
                            }
                        }
                        _ => {
                            let bs: Vec<Batch> = (0..ns.min(2)).map(|s| mk(s, p0)).collect();
                            let lg = e.run_many(&bs)?;
                            for (s, l) in lg.into_iter().enumerate() {
                                out[s].extend(l);
                            }
                        }
                    }
                    p0 += chunk;
                }
                Ok(out)
            };
            let solo = run(&mut e, 0)?;
            for (mode, name) in [(1, "one microbatch"), (2, "two pipelined microbatches")] {
                let got = run(&mut e, mode)?;
                for s in 0..ns.min(if mode == 2 { 2 } else { ns }) {
                    let mut maxd = 0f32;
                    let mut ident = true;
                    for (a, b) in solo[s].iter().zip(&got[s]) {
                        for (x, y) in a.iter().zip(b) {
                            maxd = maxd.max((x - y).abs());
                            ident &= x.to_bits() == y.to_bits();
                        }
                    }
                    eprintln!("{name}: seq {s}: {} rows, bit-identical {ident}, max |dlogit| {maxd:.3e}", got[s].len());
                }
            }
        }
        Cmd::Serve { addr, name, hf, slots, state_slots, host_pages, max_tokens, ctx, kv } => {
            std::env::set_var("AUX_KV", &kv);
            let info = bespoke_serve::contract::CoreInfo {
                name,
                model_dir: hf,
                ctx,
                max_tokens,
                default_thinking: true,
                features: serde_json::json!({"tools": true, "thinking": true, "streaming": true, "logprobs": true, "speculation": false,
                                             "tokenize": true, "raw_completion": true, "vision": false}),
                extra: serde_json::json!({"core": "aux-inkling2-vulkan", "machine": "aux1", "quant": "unsloth UD-IQ3_XXS", "slots": slots}),
            };
            let (model, a, b, pool_pages) = (cli.model.clone(), cli.card_a.clone(), cli.card_b.clone(), cli.pool_pages);
            bespoke_serve::contract::run(&addr, info, move |jrx, progress, ready| {
                progress("loading weights", 0.0);
                let mut e = Engine::new(&model, [&a, &b], slots, pool_pages)?;
                progress("host memory", 0.9);
                let mut kv = bespoke_aux_inkling2::kv::Kv::new(&mut e, slots, state_slots, host_pages)?;
                progress("warmup", 0.95);
                serve::warmup(&mut e, &mut kv)?;
                eprintln!("[serve] {} KV pages ({} tokens), {} slots, host: {} state slots, {} pages per card", kv.npages, kv.npages * 256, slots, state_slots, host_pages);
                ready();
                serve::worker(e, kv, jrx, serve::Opts { nres: slots, prefill_with_decode: 256, max_seqs: 64 })
            })?;
        }
        Cmd::BenchMmv { device } => {
            let m = bespoke_aux_inkling2::model::Model::open(&cli.model)?;
            bespoke_aux_inkling2::selftest::bench(&m, &device)?;
        }
        Cmd::Xsync => {
            bespoke_aux_inkling2::selftest::xsync(&cli.card_a, &cli.card_b)?;
        }
        Cmd::GridTest { device, nwg, phases, n } => {
            bespoke_aux_inkling2::selftest::gridtest(&device, nwg, phases, n)?;
        }
        Cmd::Mmv7Stress { device, reps } => {
            let m = bespoke_aux_inkling2::model::Model::open(&cli.model)?;
            bespoke_aux_inkling2::selftest::mmv7_stress(&m, &device, reps)?;
        }
        Cmd::MemBw { device } => {
            bespoke_aux_inkling2::selftest::membw(&device)?;
        }
        Cmd::Selftest { device, filter } => {
            let m = bespoke_aux_inkling2::model::Model::open(&cli.model)?;
            bespoke_aux_inkling2::selftest::run(&m, &device, &filter)?;
        }
        Cmd::Forward { tokens, out, chunk, last_only, pipe } => {
            let raw = std::fs::read(&tokens).context("tokens")?;
            let toks: Vec<u32> = raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            let t0 = std::time::Instant::now();
            let mut e = Engine::new(&cli.model, [&cli.card_a, &cli.card_b], 1, cli.pool_pages)?;
            eprintln!("loaded in {:.1}s, {} KV pages", t0.elapsed().as_secs_f64(), e.npages());
            let pages: Vec<u32> = (0..(toks.len().div_ceil(256)) as u32).collect();
            anyhow::ensure!(pages.len() <= e.npages(), "prompt too long for the pool");
            e.set_pages(0, &pages);
            e.reset_res(0)?;
            let mut f = std::fs::File::create(&out)?;
            use std::io::Write;
            let t1 = std::time::Instant::now();
            let batches: Vec<Batch> = toks
                .chunks(chunk)
                .enumerate()
                .map(|(ci, ch)| {
                    let p0 = ci * chunk;
                    let last = p0 + ch.len() == toks.len();
                    let outs = if last_only { if last { vec![ch.len() - 1] } else { vec![] } } else { (0..ch.len()).collect() };
                    Batch { rows: ch.iter().enumerate().map(|(i, &t)| (0usize, (p0 + i) as u32, t)).collect(), outs }
                })
                .collect();
            let lgs = if pipe { e.run_many(&batches)? } else { batches.iter().map(|b| e.run(b)).collect::<Result<Vec<_>>>()? };
            for row in lgs.into_iter().flatten() {
                let bytes: Vec<u8> = row.iter().flat_map(|v| v.to_le_bytes()).collect();
                f.write_all(&bytes)?;
            }
            eprintln!("{} positions in {:.2}s", toks.len(), t1.elapsed().as_secs_f64());
            if std::env::var("AUX_ITEM_STATS").is_ok() {
                // debugging: tile fill of the last visit's expert work items per card
                let hs = e.host_alloc(1 << 16)?;
                for ci in 0..2 {
                    let (pi, pi2) = (e.cards[ci].bufs.pitems, e.cards[ci].bufs.pitems2);
                    for (nm, it) in [("gate_up", pi), ("down", pi2)] {
                        e.read_back(ci, &it, &hs[ci], (1 << 16).min(it.bytes))?;
                        let h: Vec<u32> = hs[ci].read(0, 4);
                        let v: Vec<u32> = hs[ci].read(0, 4 + 3 * h[0] as usize);
                        let cnt: Vec<u32> = (0..h[0] as usize).map(|i| v[6 + 3 * i]).collect();
                        let used: u32 = cnt.iter().sum();
                        let cap = *cnt.iter().max().unwrap_or(&1);
                        let mut hist = [0u32; 9];
                        for &c in &cnt { hist[((c as usize * 8).div_ceil(cap as usize)).min(8)] += 1; }
                        eprintln!("card {ci} {nm}: {} items, {used} pairs, cap {cap}, fill {:.1}%, eighths {:?}", h[0], 100.0 * used as f64 / (h[0] * cap) as f64, &hist[1..]);
                    }
                }
            }
            if e.prof {
                let mut v: Vec<_> = e.profile.iter().collect();
                v.sort_by(|a, b| b.1 .0.partial_cmp(&a.1 .0).unwrap());
                for (k, (ns, c)) in v.iter().take(30) {
                    eprintln!("{k:16} {:9.2} ms {c:7}", ns / 1e6);
                }
            }
        }
    }
    Ok(())
}
