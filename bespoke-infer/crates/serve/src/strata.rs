//! Strata engine protocol (WORKPLAN 1.5): lets Strata's own server (`serve/server.py --engine strata`) and so the
//! Strata app run Bespoke as a native engine. Strata's server spawns `exe --serve <args>` and talks over
//! stdin/stdout, one line per message (spec in docs/WORKPLAN.md 1.5, from Strata's `StrataEngine`):
//!
//! - engine → server at start: `INFO key=value ...`, then `READY <ctx> stop`;
//! - server → engine: `GEN <max_new> [key=value ...] <id,id,...>`, `STOP`, `QUIT`, `VRAM [mib]`;
//! - engine → server per request: `RESUME <reused>`, `PP <read> <total> <ms> <rate>` (progress and heartbeat),
//!   `T <id>`, `LP <logprob> [id:logprob ...]` (when `logprobs=K`), then `DONE ...` or `ERR <msg>`.
//!
//! Requests run through the same `run_job_cached` as the HTTP server: prefix reuse, the prompt cache and speculative
//! decoding all apply. Batch slots (`BCO` / `BSTOP` / `BYIELD`) and session files (`SAVE` / `RESTORE`) aren't
//! supported (the config doesn't enable them).

use crate::sampler::SamplerParams;
use crate::server::{run_job_cached, Job};
use crate::Backend;
use std::io::{BufRead, Write};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// Line-atomic stdout.
#[derive(Clone)]
struct Out(Arc<Mutex<std::io::Stdout>>);

impl Out {
    fn line(&self, s: &str) {
        let mut o = self.0.lock().unwrap();
        let _ = writeln!(o, "{s}");
        let _ = o.flush();
    }
}

enum Cmd {
    Gen(String),
    Quit,
}

/// A parsed `GEN` line: max_new, sampling, logprobs K, prompt ids.
pub fn parse_gen(line: &str) -> Result<(usize, SamplerParams, usize, Vec<u32>), String> {
    let mut f = line.split_whitespace();
    if f.next() != Some("GEN") {
        return Err("not a GEN line".into());
    }
    let max_new: usize = f.next().and_then(|x| x.parse().ok()).ok_or("GEN: max_new")?;
    // Strata's engine defaults: greedy unless temperature is given; no top-p / min-p / penalties unless given.
    let mut p = SamplerParams { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, ..SamplerParams::default() };
    p.seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0);
    let mut logprobs = 0usize;
    let mut ids = vec![];
    for tok in f {
        if let Some((k, v)) = tok.split_once('=') {
            let fv = || v.parse::<f32>().ok();
            match k {
                "temperature" => p.temperature = fv().unwrap_or(0.0),
                "top_p" => p.top_p = fv().unwrap_or(1.0),
                "top_k" => p.top_k = v.parse().unwrap_or(0),
                "min_p" => p.min_p = fv().unwrap_or(0.0),
                "penalty_repeat" => p.repetition_penalty = fv().unwrap_or(1.0),
                "penalty_freq" => p.frequency_penalty = fv().unwrap_or(0.0),
                "penalty_present" => p.presence_penalty = fv().unwrap_or(0.0),
                "penalty_last_n" => p.penalty_last_n = v.parse().unwrap_or(64),
                "seed" => p.seed = v.parse().unwrap_or(p.seed),
                "logprobs" => logprobs = v.parse().unwrap_or(0),
                _ => {} // tuning / cache hints for Strata's own engine
            }
        } else {
            ids = tok.split(',').filter(|x| !x.is_empty()).map(|x| x.parse::<u32>().map_err(|_| format!("GEN: bad id {x}"))).collect::<Result<_, _>>()?;
        }
    }
    if ids.is_empty() {
        return Err("GEN: empty prompt".into());
    }
    Ok((max_new, p, logprobs, ids))
}

/// Serve the protocol on stdin/stdout until `QUIT` or end of input. `info`: INFO facts (no spaces in values).
pub fn run(backend: &mut dyn Backend, info: &[(String, String)], ctx: usize, eos_ids: Vec<u32>, turn_start_id: Option<u32>) {
    let out = Out(Arc::new(Mutex::new(std::io::stdout())));
    let stop = Arc::new(AtomicBool::new(false));
    let (tx, rx) = std::sync::mpsc::channel::<Cmd>();
    {
        let stop = stop.clone();
        let out = out.clone();
        std::thread::spawn(move || {
            for line in std::io::stdin().lock().lines() {
                let Ok(line) = line else { break };
                let line = line.trim().to_owned();
                if line.starts_with("GEN ") {
                    stop.store(false, Ordering::SeqCst);
                    let _ = tx.send(Cmd::Gen(line));
                } else if line == "STOP" || line.starts_with("STOP ") {
                    stop.store(true, Ordering::SeqCst);
                } else if line == "QUIT" {
                    stop.store(true, Ordering::SeqCst);
                    let _ = tx.send(Cmd::Quit);
                    break;
                } else if line.starts_with("VRAM") {
                    out.line("ERR this engine was not started with elastic VRAM");
                } else if !line.is_empty() {
                    out.line(&format!("ERR unsupported command {}", line.split_whitespace().next().unwrap_or("")));
                }
            }
            let _ = tx.send(Cmd::Quit);
        });
    }
    let facts: Vec<String> = info.iter().map(|(k, v)| format!("{k}={}", v.replace(' ', "_"))).collect();
    out.line(&format!("INFO {}", facts.join(" ")));
    out.line(&format!("READY {ctx} stop"));
    let mut cache = crate::prompt_cache::PromptCache::from_env();
    while let Ok(cmd) = rx.recv() {
        let line = match cmd {
            Cmd::Quit => break,
            Cmd::Gen(l) => l,
        };
        let (max_new, params, logprobs, ids) = match parse_gen(&line) {
            Ok(x) => x,
            Err(e) => {
                out.line(&format!("ERR {e}"));
                continue;
            }
        };
        if ids.len() >= ctx {
            out.line(&format!("ERR prompt of {} tokens exceeds the context ({ctx})", ids.len()));
            continue;
        }
        let max_new = max_new.min(ctx - ids.len());
        // Progress: RESUME / PP when the prompt starts; PP heartbeats every 5 s while it's read.
        let reading = Arc::new(AtomicBool::new(false));
        let (reused_at, total_at) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
        let t_start = std::time::Instant::now();
        let progress: Arc<dyn Fn(usize, usize) + Send + Sync> = {
            let (out, reading, reused_at, total_at) = (out.clone(), reading.clone(), reused_at.clone(), total_at.clone());
            Arc::new(move |read: usize, total: usize| {
                let ms = t_start.elapsed().as_secs_f64() * 1e3;
                if read < total {
                    reused_at.store(read, Ordering::SeqCst);
                    total_at.store(total, Ordering::SeqCst);
                    reading.store(true, Ordering::SeqCst);
                    out.line(&format!("RESUME {read}"));
                    out.line(&format!("PP {read} {total} {ms:.1} 0"));
                } else {
                    reading.store(false, Ordering::SeqCst);
                    let r = reused_at.load(Ordering::SeqCst);
                    let rate = (total.saturating_sub(r)) as f64 / (ms / 1e3).max(1e-9);
                    out.line(&format!("PP {total} {total} {ms:.1} {rate:.1}"));
                }
            })
        };
        let beat = {
            let (out, reading, reused_at, total_at) = (out.clone(), reading.clone(), reused_at.clone(), total_at.clone());
            let done = Arc::new(AtomicBool::new(false));
            let d2 = done.clone();
            let h = std::thread::spawn(move || {
                while !d2.load(Ordering::SeqCst) {
                    std::thread::sleep(std::time::Duration::from_millis(250));
                    if reading.load(Ordering::SeqCst) && t_start.elapsed().as_millis() as u64 % 5000 < 250 {
                        let ms = t_start.elapsed().as_secs_f64() * 1e3;
                        out.line(&format!("PP {} {} {ms:.1} 0", reused_at.load(Ordering::SeqCst), total_at.load(Ordering::SeqCst)));
                    }
                }
            });
            (done, h)
        };
        let (ttx, mut trx) = tokio::sync::mpsc::unbounded_channel();
        let stats = Arc::new(Mutex::new(None));
        let probs: Arc<Mutex<Vec<Vec<(u32, f32)>>>> = Default::default();
        let turn_start = turn_start_id.and_then(|im| ids.iter().rposition(|&t| t == im));
        let prev_turn_start = turn_start_id.and_then(|im| turn_start.and_then(|ts| ids[..ts].iter().rposition(|&t| t == im)));
        let n_prompt = ids.len();
        let job = Job {
            prompt: ids,
            params,
            max_tokens: max_new,
            stop_ids: eos_ids.clone(),
            turn_start,
            prev_turn_start,
            out: ttx,
            stats: stats.clone(),
            constraint: Default::default(),
            n_probs: logprobs,
            probs: probs.clone(),
            progress: Some(progress),
        };
        // Tokens go out as they're produced; STOP closes the channel, which ends generation at the next token.
        let fwd = {
            let (out, stop, probs) = (out.clone(), stop.clone(), probs.clone());
            std::thread::spawn(move || {
                let mut i = 0usize;
                while let Some(m) = trx.blocking_recv() {
                    if stop.load(Ordering::SeqCst) {
                        return (true, i);
                    }
                    let Ok(t) = m else { return (false, i) };
                    out.line(&format!("T {t}"));
                    if logprobs > 0 {
                        let p = probs.lock().unwrap().get(i).cloned().unwrap_or_default();
                        let lp = p.iter().find(|x| x.0 == t).map(|x| x.1).unwrap_or(-1e9);
                        let tops: Vec<String> = p.iter().take(logprobs).map(|(id, l)| format!("{id}:{l:.6}")).collect();
                        out.line(&format!("LP {lp:.6} {}", tops.join(" ")));
                    }
                    i += 1;
                }
                (stop.load(Ordering::SeqCst), i)
            })
        };
        let r = run_job_cached(backend, &job, &mut cache);
        drop(job);
        let (stopped, emitted) = fwd.join().unwrap_or((false, 0));
        beat.0.store(true, Ordering::SeqCst);
        let _ = beat.1.join();
        match r {
            Err(e) => out.line(&format!("ERR {}", format!("{e:#}").replace('\n', " "))),
            Ok(s) => {
                let finish = if stopped { "stop" } else if s.generated >= max_new { "length" } else { "stop" };
                // After a STOP, count only the tokens that went out.
                let mut generated = if stopped { emitted } else { s.generated };
                // Ended on an end-of-reply token: Strata's engine sends it as a T line (its server reads finish from it).
                if !stopped && s.generated < max_new {
                    if let Some(&e) = eos_ids.first() {
                        out.line(&format!("T {e}"));
                        generated += 1;
                    }
                }
                out.line(&format!(
                    "DONE {} {} {:.1} {:.1} {finish} {} {} {} 0 0 0 0 0.0 {} 0",
                    generated, n_prompt, s.prompt_ms, s.predicted_ms, s.draft_accepted, s.draft_n, s.reused_tokens,
                    n_prompt - s.reused_tokens
                ));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gen_line() {
        let (n, p, lp, ids) = parse_gen("GEN 64 temperature=0.6 top_p=0.95 top_k=20 seed=7 logprobs=3 marks=5 1,2,3").unwrap();
        assert_eq!((n, lp, ids), (64, 3, vec![1, 2, 3]));
        assert_eq!((p.temperature, p.top_p, p.top_k, p.seed), (0.6, 0.95, 20, 7));
        let (_, p, _, _) = parse_gen("GEN 8 10,11").unwrap();
        assert_eq!(p.temperature, 0.0); // greedy when temperature is absent
        assert!(parse_gen("GEN 8").is_err());
    }
}
