//! OpenAI-compatible HTTP server (DESIGN §7): `/v1/chat/completions` (incl. streaming, `reasoning_content`,
//! `tool_calls`), `/v1/completions`, `/v1/models`. One worker thread owns the engine; requests queue on it (`wait`
//! policy, DESIGN §4.5c). Prefix caching (M0): a prompt that extends the tokens already consumed only feeds the rest.

use crate::parse::{openai_tool_call, Event, Parser};
use crate::sampler::{sample, SamplerParams};
use crate::text::{ChatTemplate, Tokenizer};
use crate::Backend;
use anyhow::Result;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};
use std::sync::mpsc;
use std::sync::Arc;
use tokio::sync::mpsc as tmpsc;

/// One generation request to the worker.
pub struct Job {
    pub prompt: Vec<u32>,
    pub params: SamplerParams,
    pub max_tokens: usize,
    pub stop_ids: Vec<u32>,
    /// Position of the last turn's start (`<|im_start|>`) in a chat prompt: a state checkpoint is taken there.
    pub turn_start: Option<usize>,
    /// Position of the turn before it (the last user message's `<|im_start|>`): a second checkpoint.
    pub prev_turn_start: Option<usize>,
    /// Generated token ids (or an error) as they are produced; the channel closes at the end.
    pub out: tmpsc::UnboundedSender<Result<u32, String>>,
    /// Filled by run_job before the channel closes (llama.cpp-style `timings` in the response).
    pub stats: std::sync::Arc<std::sync::Mutex<Option<JobStats>>>,
    /// Grammar constraint (response_format / tool_choice), applied to every sampled position (a lazy one from its
    /// trigger on).
    pub constraint: std::sync::Mutex<Option<crate::constrain::Constraint>>,
    /// llama.cpp `n_probs` / OpenAI `logprobs`: record the top-n pre-sampling log-probabilities plus the chosen
    /// token's exact log-prob of each emitted token's position into `probs` (speculation is off for such jobs).
    pub n_probs: usize,
    pub probs: std::sync::Arc<std::sync::Mutex<Vec<TokenProbs>>>,
    /// Called with (reused, total) when the prompt starts being read and (total, total) when it's done (the Strata
    /// engine protocol's RESUME / PP lines).
    pub progress: Option<std::sync::Arc<dyn Fn(usize, usize) + Send + Sync>>,
    /// L-010: inline image bytes (in render order; the k-th belongs to the k-th image placeholder token in
    /// `prompt`). The engine encodes them into embeddings and expands each placeholder to the image's rows.
    pub images: Vec<Vec<u8>>,
}

/// Top-`n` (token, log-probability) of a logit row (log-softmax over the whole row).
/// BESPOKE_SPEC_STRATA=1 (cuda L-167): Strata's draft rule — its --spec N is the verify window (N rows, N - 1 drafts),
/// the first draft always, the next while the one before had p >= --spec-min-p.
/// SD2b (cuda L-192): propose the last computed draft (Strata's rule on our sampled drafts); default on, in-run −3.1 %
/// ms/token. BESPOKE_SPEC_PLAST=0: drop it (the old rule); in-run A/B arm 1 with BESPOKE_AB_FEATURE=plast: on.
fn plast() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if bespoke_cpu::ab_arms().is_some() {
        return bespoke_cpu::ab_var("BESPOKE_SPEC_PLAST").as_deref() != Some("0");
    }
    *V.get_or_init(|| std::env::var("BESPOKE_SPEC_PLAST").as_deref() != Ok("0")) || bespoke_cpu::ab_feature("plast")
}

/// N-arm in-run A/B (BESPOKE_AB_ARMS): the arm of block `blk` — each cycle of n blocks visits every arm once, in an
/// order shuffled per cycle from the request's seed (calibration plan §6.4).
fn ab_arm_of(seed: u64, blk: usize, n: usize) -> usize {
    let cycle = (blk / n) as u64;
    let mut order: Vec<usize> = (0..n).collect();
    let mut x = seed ^ cycle.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0xab_ab_ab;
    for i in (1..n).rev() {
        x ^= x >> 30;
        x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^= x >> 31;
        order.swap(i, (x % (i as u64 + 1)) as usize);
    }
    order[blk % n]
}

pub fn spec_strata() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // in-run A/B (BESPOKE_AB_FEATURE=specstrata): arm 1 drafts by Strata's rule
    *V.get_or_init(|| std::env::var("BESPOKE_SPEC_STRATA").as_deref() == Ok("1")) || bespoke_cpu::ab_feature("specstrata")
}

/// log-probs recorded at one sampling position: the chosen token's exact full-softmax log-prob (a sampled token
/// can be outside the top list) plus the pre-sampling top-`n` list.
#[derive(Clone, Debug)]
pub struct TokenProbs {
    pub chosen: u32,
    pub logprob: f32,
    pub top: Vec<(u32, f32)>,
}

/// Top-`n` (token, log-probability) of a logit row (log-softmax over the whole row).
pub fn top_logprobs(logits: &[f32], n: usize) -> Vec<(u32, f32)> {
    let (lse, mut idx) = lse_sorted(logits, n);
    let n = n.min(idx.len());
    if n == 0 {
        return vec![];
    }
    idx.truncate(n);
    idx.sort_by(|&a, &b| logits[b as usize].total_cmp(&logits[a as usize]));
    idx.into_iter().map(|i| (i, logits[i as usize] - lse)).collect()
}

/// Top list plus the chosen token's log-prob (the OpenAI `logprobs` payload; `top_logprobs` may exclude it).
pub fn token_logprobs(logits: &[f32], n: usize, chosen: u32) -> TokenProbs {
    let (lse, mut idx) = lse_sorted(logits, n);
    let n = n.min(idx.len());
    idx.truncate(n);
    idx.sort_by(|&a, &b| logits[b as usize].total_cmp(&logits[a as usize]));
    let lp = |i: u32| logits[i as usize].max(f32::MIN) - lse;
    TokenProbs { chosen, logprob: lp(chosen), top: idx.into_iter().map(|i| (i, lp(i))).collect() }
}

/// log-sum-exp over the finite entries + the top-`n` (by `total_cmp`) candidate ids (unordered).
fn lse_sorted(logits: &[f32], n: usize) -> (f32, Vec<u32>) {
    let m = logits.iter().copied().filter(|x| x.is_finite()).fold(f32::NEG_INFINITY, f32::max);
    let lse = m + logits.iter().filter(|x| x.is_finite()).map(|&x| ((x - m) as f64).exp()).sum::<f64>().ln() as f32;
    let mut idx: Vec<u32> = (0..logits.len() as u32).filter(|&i| logits[i as usize].is_finite()).collect();
    if n > 0 && n < idx.len() {
        idx.select_nth_unstable_by(n - 1, |&a, &b| logits[b as usize].total_cmp(&logits[a as usize]));
    }
    (lse, idx)
}

/// OpenAI `logprobs` / `top_logprobs` request params (llama.cpp clients send `logprobs` as an int, too).
/// Returns (wanted, top-list size). `logprobs: false` wins over a stray `top_logprobs`.
pub(crate) fn logprobs_request(req: &Value) -> (bool, usize) {
    let lp = req.get("logprobs");
    if lp.and_then(|v| v.as_bool()) == Some(false) {
        return (false, 0);
    }
    let n = req
        .get("top_logprobs")
        .and_then(|v| v.as_u64())
        .or_else(|| lp.and_then(|v| v.as_u64()))
        .unwrap_or(0)
        .min(20) as usize;
    (lp.and_then(|v| v.as_bool()).unwrap_or(n > 0), n)
}

/// One OpenAI logprobs content entry: token piece, its logprob, bytes, top list (with the chosen token
/// appended when the sampled token fell outside it, per OpenAI's "top_logprobs includes the chosen token").
pub(crate) fn lp_entry(tok: &Tokenizer, tp: &TokenProbs, n_top: usize) -> Value {
    let entry = |id: u32, lp: f32| {
        let p = tok.decode(&[id]).unwrap_or_default();
        json!({"token": p, "logprob": lp, "bytes": p.as_bytes()})
    };
    let mut e = entry(tp.chosen, tp.logprob);
    let mut top: Vec<(u32, f32)> = tp.top.iter().take(n_top).copied().collect();
    if n_top > 0 && !top.iter().any(|x| x.0 == tp.chosen) {
        top.push((tp.chosen, tp.logprob));
    }
    e["top_logprobs"] = Value::Array(top.into_iter().map(|(t, l)| entry(t, l)).collect());
    e
}

/// Generation statistics of the last job (for logs / headers).
#[derive(Default, Clone, Debug)]
pub struct JobStats {
    pub prompt_tokens: usize,
    pub reused_tokens: usize,
    pub generated: usize,
    pub prompt_ms: f64,
    pub predicted_ms: f64,
    pub draft_n: usize,
    pub draft_accepted: usize,
}

/// Run jobs on `backend` forever (call on a dedicated thread).
pub fn worker_loop(backend: &mut dyn Backend, jobs: mpsc::Receiver<Job>) {
    let mut cache = crate::prompt_cache::PromptCache::from_env();
    warmup(backend);
    while let Ok(job) = jobs.recv() {
        if let Err(e) = run_job_cached(backend, &job, &mut cache) {
            eprintln!("job failed: {e:?}");
            let _ = job.out.send(Err(format!("{e:#}")));
        }
    }
}

/// Before the first request (BESPOKE_WARMUP=N generated tokens, default 256; 0 = off): one synthetic sampled job
/// through the serving path — a 2,600-token prompt (past the indexer's dense budget, as served prompts are), then N
/// tokens of speculative decode — so verify / draft graph captures, lazy kernel loads and first-use allocations land
/// here instead of in the first request's decode (cuda L-188: ~1 s over its first ~50 windows). The backend is reset after.
fn warmup(backend: &mut dyn Backend) {
    let n: usize = std::env::var("BESPOKE_WARMUP").ok().and_then(|v| v.parse().ok()).unwrap_or(256);
    if n == 0 {
        return;
    }
    let t0 = std::time::Instant::now();
    // a pseudo-random 160-token phrase repeated with variations: mixed draft confidence, so every window width occurs
    let mut x = 0x2545_f491u64;
    let mut rnd = || { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x };
    let phrase: Vec<u32> = (0..160).map(|_| 1000 + (rnd() % 30000) as u32).collect();
    let prompt: Vec<u32> = (0..2600).map(|i| if rnd() % 8 == 0 { 1000 + (rnd() % 30000) as u32 } else { phrase[i % 160] }).collect();
    let (tx, mut rx) = tmpsc::unbounded_channel();
    let job = Job {
        prompt,
        params: SamplerParams { temperature: 1.0, top_k: 20, top_p: 0.95, seed: 7, ..Default::default() },
        max_tokens: n,
        stop_ids: vec![],
        turn_start: None,
        prev_turn_start: None,
        out: tx,
        stats: Default::default(),
        constraint: std::sync::Mutex::new(None),
        n_probs: 0,
        probs: Default::default(),
        progress: None,
        images: vec![],
    };
    let r = run_job(backend, &job);
    drop(job);
    while rx.try_recv().is_ok() {}
    let _ = backend.job_report();
    let r2 = backend.reset();
    match (r, r2) {
        (Ok(st), Ok(())) => eprintln!("[warmup] {} prompt + {} generated tokens in {:.1} s", st.prompt_tokens, st.generated, t0.elapsed().as_secs_f64()),
        (Err(e), _) | (_, Err(e)) => eprintln!("[warmup] failed (serving anyway): {e:#}"),
    }
}

/// Longest common prefix length.
fn lcp(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

pub fn run_job(backend: &mut dyn Backend, job: &Job) -> Result<JobStats> {
    run_job_cached(backend, job, &mut crate::prompt_cache::PromptCache::with_budgets(0, 0, None))
}

pub fn run_job_cached(backend: &mut dyn Backend, job: &Job, cache: &mut crate::prompt_cache::PromptCache) -> Result<JobStats> {
    let t0 = std::time::Instant::now();
    let have = backend.tokens().to_vec();
    // BESPOKE_NO_REUSE=1 (calibration A/Bs, plan §6): every request prefills its whole prompt — no live-prefix reuse, no
    // prompt cache, no checkpoints kept — so each arm of a same-prompt comparison starts from the same state.
    let no_reuse = std::env::var("BESPOKE_NO_REUSE").as_deref() == Ok("1");
    let common = if no_reuse { 0 } else { lcp(&have, &job.prompt) };
    let limit = common.min(job.prompt.len() - 1);
    let checkpoints = if no_reuse { vec![] } else { backend.checkpoints() };
    if std::env::var("BESPOKE_REUSE_DEBUG").is_ok() && common < have.len() && common > 0 {
        // Where the new prompt leaves the live sequence (reply re-rendered differently? N.3e).
        let a = common.saturating_sub(4);
        eprintln!("[reuse] live {} tokens, prompt {}, common {}; live[{a}..] {:?} vs prompt[{a}..] {:?}", have.len(), job.prompt.len(),
                  common, &have[a..(common + 6).min(have.len())], &job.prompt[a..(common + 6).min(job.prompt.len())]);
    }
    let live_reuse = if common == have.len() && common < job.prompt.len() {
        common
    } else {
        checkpoints.iter().copied().filter(|&p| p <= limit).max().unwrap_or(0)
    };
    // Leaving the live conversation before its latest checkpoint: keep that checkpoint in the prompt cache.
    if let Some(h) = checkpoints.iter().copied().max() {
        if common < h && h <= have.len() && !cache.contains(&have[..h]) {
            let te = std::time::Instant::now();
            // Room first (the CUDA core exports into a pinned arena sized like the cache's RAM budget).
            if let Some(need) = backend.checkpoint_bytes(h) {
                cache.make_room(need);
            }
            if let Some(data) = backend.export_checkpoint_blob(h)? {
                let mb = data.len() as f64 / (1 << 20) as f64;
                let tx = te.elapsed().as_secs_f64() * 1e3;
                cache.put_blob(have[..h].to_vec(), data);
                let (n, ram, disk) = cache.stats();
                eprintln!("[pcache] saved {h} tokens ({mb:.0} MiB) in {:.0} ms (export {tx:.0}); {n} entries, RAM {} MiB, disk {} MiB",
                          te.elapsed().as_secs_f64() * 1e3, ram >> 20, disk >> 20);
            }
        }
    }
    let cached = if no_reuse { 0 } else { cache.best(&job.prompt) };
    // Continue from the consumed tokens if the prompt extends them; otherwise load a cached conversation, or roll back
    // to a state checkpoint inside the common prefix (or reset). At least one prompt token is always fed.
    let reuse = if cached > live_reuse {
        let ti = std::time::Instant::now();
        match cache.with_entry(&job.prompt[..cached], |d| backend.import_checkpoint_blob(&job.prompt[..cached], d)) {
            Some(Ok(())) => {
                eprintln!("[pcache] loaded {cached} tokens in {:.0} ms", ti.elapsed().as_secs_f64() * 1e3);
                cached
            }
            other => {
                if let Some(Err(e)) = other {
                    eprintln!("[pcache] load failed ({e:#}); prefilling instead");
                }
                backend.restore(&job.prompt, limit)?
            }
        }
    } else if !no_reuse && common == have.len() && common < job.prompt.len() {
        common
    } else {
        backend.restore(&job.prompt, limit)?
    };
    // Checkpoint at the start of the last turn (the last <|im_start|>): the next request's history diverges there
    // (the assistant's reply is re-rendered by the template).
    if let Some(p) = &job.progress {
        p(reuse, job.prompt.len());
    }
    // Checkpoints at the start of the previous turn (the last user message: a request that edits or replaces it still
    // reuses everything before) and of the last turn (the next request's history diverges there: the assistant's
    // reply is re-rendered by the template). Engines that can take them inside the pass prefill once (W1 step 7).
    let tr = std::time::Instant::now();
    let mut cks: Vec<usize> = vec![];
    if let Some(h0) = job.prev_turn_start.filter(|&h0| h0 > reuse + 256 && Some(h0) < job.turn_start) {
        cks.push(h0);
    }
    if let Some(h) = job.turn_start.filter(|&h| h > reuse && h < job.prompt.len() && cks.last().is_none_or(|&c| h > c)) {
        cks.push(h);
    }
    let mut logits = if cks.is_empty() {
        backend.prefill(&job.prompt[reuse..])?
    } else {
        let rel: Vec<usize> = cks.iter().map(|&c| c - reuse).collect();
        let l = backend.prefill_ckpt(&job.prompt[reuse..], &rel)?;
        if std::env::var("BESPOKE_PF_TIME").is_ok() {
            eprintln!("[job] restore/reset {:.0} ms, prefill of {} tokens with checkpoints at {:?} {:.0} ms",
                      (tr - t0).as_secs_f64() * 1e3, job.prompt.len() - reuse, rel, tr.elapsed().as_secs_f64() * 1e3);
        }
        l
    };
    let t1 = std::time::Instant::now();
    if let Some(p) = &job.progress {
        p(job.prompt.len(), job.prompt.len());
    }
    let mut generated: Vec<u32> = vec![];
    let mut step_s = 0f64;
    let mut k = if job.n_probs > 0 { 0 } else { backend.spec_k() };
    let (mut n_drafted, mut n_accepted) = (0usize, 0usize);
    if k > 0 && job.max_tokens > 0 {
        // Speculative decoding: draft, verify [tok, drafts...] in one step, sample each verified row with the job's
        // sampler (seeded per position, as below). A draft is kept only if it equals the sampled token, so the output
        // is exactly what plain decoding would sample.
        let (mut rounds, mut drafted, mut accepted) = (0usize, 0usize, 0usize);
        let plen = job.prompt.len() as u64;
        let mut cons = job.constraint.lock().unwrap();
        if let Some(c) = cons.as_mut() {
            c.mask(&mut logits)?;
        }
        let mut tok = sample(&logits, &job.params, &generated, plen);
        // Speculative sampling (temperature > 0): drafts drawn from the drafter's filtered distribution q, accepted
        // with probability min(1, p/q), a rejection resampled from max(0, p - q): the output distribution is exactly
        // the sampler's (BESPOKE_SPEC_SAMPLE=0: exact-match acceptance of greedy drafts instead).
        let spec_sample = job.params.temperature > 0.0 && std::env::var("BESPOKE_SPEC_SAMPLE").as_deref() != Ok("0");
        // default 0.85 (cuda L-217: in-run A/B against 0.7 at 8k-256k, 15 of 18 arm pairs faster, −3..−5 % ms/token)
        let mut spec_pmin0: f32 = std::env::var("BESPOKE_SPEC_PMIN").ok().and_then(|v| v.parse().ok()).unwrap_or(0.85);
        // BESPOKE_SPEC_PMIN_DEEP=p (cuda L-202): the cut from BESPOKE_SPEC_PMIN_DEPTH (16,384) tokens of context on — a
        // looser cut paid at 32k (0.6: dec32k −2.4 %) and cost at 8k (+3.7 %). Unset: one cut.
        let spec_pmin_deep: Option<f32> = std::env::var("BESPOKE_SPEC_PMIN_DEEP").ok().and_then(|v| v.parse().ok());
        let pmin_depth: u64 = std::env::var("BESPOKE_SPEC_PMIN_DEPTH").ok().and_then(|v| v.parse().ok()).unwrap_or(16384);
        let mut greedy_drafts = std::env::var("BESPOKE_SPEC_DRAFT").as_deref() == Ok("greedy");
        let ab_pmin: Option<f32> = std::env::var("BESPOKE_AB_PMIN").ok().and_then(|v| v.parse().ok());
        // D.S.W3: BESPOKE_SPEC_RULE=cost keeps drafting while the product of the drafts' gate probabilities stays >=
        // BESPOKE_SPEC_THETA (default 0.36 = (row + draft cost) / ms per token, WORKPLAN D.S.W3); default: the per-draft
        // BESPOKE_SPEC_PMIN cut. Exact either way (only the window length changes).
        // `auto` = the cost rule from BESPOKE_SPEC_DEPTH (24,576) tokens of context on, the pmin cut below. Default `pmin`
        // (L-123: seeded same-text A/B, the cost rule +0.3 ms per token at 32k and equal at 8k; L-122's win was text noise).
        let mut rule = std::env::var("BESPOKE_SPEC_RULE").unwrap_or_else(|_| "pmin".into());
        let rule_depth: u64 = std::env::var("BESPOKE_SPEC_DEPTH").ok().and_then(|v| v.parse().ok()).unwrap_or(24576);
        let theta: f32 = std::env::var("BESPOKE_SPEC_THETA").ok().and_then(|v| v.parse().ok()).unwrap_or(0.36);
        const SALT_D: u64 = 0x5d4a_11c3_9e37_79b9;
        const SALT_A: u64 = 0x2545_f491_4f6c_dd1d;
        const SALT_R: u64 = 0x9e37_79b9_7f4a_7c15;
        // Prompt-lookup drafts (BESPOKE_LOOKUP=1, WORKPLAN N.3c): a lookup window replaces the MTP's when the policy
        // expects more tokens per ms from it; up to BESPOKE_LOOKUP_MAX drafts (verify windows hold 8 rows).
        let lookup_on = std::env::var("BESPOKE_LOOKUP").as_deref() == Ok("1");
        let cands_ok = std::env::var("BESPOKE_CANDS").as_deref() != Ok("0") && crate::sampler::cands_exact(&job.params);
        let lmax: usize = std::env::var("BESPOKE_LOOKUP_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(7).min(7);
        let mut sfx = crate::lookup::SuffixDrafter::new(3, 32);
        let mut pol = crate::lookup::DraftPolicy::default();
        let mut lookup_rounds = 0usize;
        let (mut lk_props, mut lk_len) = (0usize, 0usize);
        if lookup_on {
            sfx.append(&job.prompt);
        }
        let mut dt = DecTiming::default();
        dt.req = (job.prompt.len(), job.params.ab_arm.map(|a| a as i32).unwrap_or(-1), job.params.seed);
        let (mut send_s, mut pre_loop_s, mut loop_s) = (0f64, 0f64, 0f64);
        let ab_period: Option<usize> = std::env::var("BESPOKE_AB").ok().and_then(|v| v.parse().ok()).filter(|&p: &usize| p >= 1);
        let t_cycle: Vec<usize> = std::env::var("BESPOKE_SPEC_T_CYCLE")
            .map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).filter(|&t: &usize| t >= 1).collect())
            .unwrap_or_default();
        // Non-positive logit biases keep the device picks exact (cuda L-183): every token outside a row's top 32 has a
        // logit <= the 32nd's, so with at least one unbiased candidate the biased argmax is among the candidates
        // (the bench and chat clients bias the thinking tags by -100: the host path copied every row's full logits).
        let bias_ok = job.params.logit_bias.iter().all(|&(_, b)| b <= 0.0) && job.params.logit_bias.len() < 32;
        let greedy_dev = cons.is_none()
            && job.params.temperature <= 0.0
            && bias_ok
            && job.params.presence_penalty == 0.0
            && job.params.frequency_penalty == 0.0
            && job.params.repetition_penalty == 1.0
            && std::env::var("BESPOKE_GREEDY_DEV").as_deref() != Ok("0");
        'gen: loop {
            if job.stop_ids.contains(&tok) {
                break;
            }
            if let Some(c) = cons.as_mut() {
                c.commit(tok)?;
            }
            generated.push(tok);
            if lookup_on {
                sfx.append(&[tok]);
            }
            if job.out.send(Ok(tok)).is_err() || generated.len() >= job.max_tokens {
                break;
            }
            let ts = std::time::Instant::now();
            // BESPOKE_AB: the arm for this round's drafts and verify (a request's `bespoke_ab_arm`: that arm throughout)
            if let Some(p) = ab_period.or(job.params.ab_arm.map(|_| 1)) {
                let arm = if let Some(a) = job.params.ab_arm {
                    a
                } else if bespoke_cpu::ab_arms().is_some() {
                    ab_arm_of(job.params.seed, rounds / p, bespoke_cpu::ab_n()) as u8
                } else {
                    ((rounds / p) % 2) as u8
                };
                bespoke_cpu::AB_ARM.store(arm, std::sync::atomic::Ordering::Relaxed);
                dt.cur_arm = (arm as usize).min(7);
                if bespoke_cpu::ab_arms().is_some() {
                    // the arm's own policy settings (calibration plan §2.6)
                    if job.n_probs == 0 {
                        k = backend.spec_k();
                    }
                    spec_pmin0 = bespoke_cpu::ab_var("BESPOKE_SPEC_PMIN").and_then(|v| v.parse().ok()).unwrap_or(0.85);
                    greedy_drafts = bespoke_cpu::ab_var("BESPOKE_SPEC_DRAFT").as_deref() == Some("greedy");
                    rule = bespoke_cpu::ab_var("BESPOKE_SPEC_RULE").unwrap_or_else(|| "pmin".into());
                }
            }
            let conf_full = bespoke_cpu::ab_var("BESPOKE_SPEC_CONF").as_deref() == Some("full");
            let (lk, lm) = if lookup_on { (sfx.propose(lmax), sfx.last_match()) } else { (vec![], 0) };
            if !lk.is_empty() {
                lk_props += 1;
                lk_len += lk.len();
            }
            let use_l = pol.choose(k, lk.len(), lm);
            let acc0 = accepted;
            if spec_sample {
                let mut drafts = vec![];
                let mut qs = vec![];
                // D.S.W3 calibration (BESPOKE_SPEC_CALIB=file): each MTP draft's gate probability (full top-32 estimate).
                let mut gate_ps: Vec<f32> = vec![];
                // the calibration log's two confidence measures per draft (-1: not computed)
                let (mut gate_full, mut gate_32): (Vec<f32>, Vec<f32>) = (vec![], vec![]);
                let mut prev = tok;
                if use_l > 0 {
                    // Lookup drafts are deterministic: q is a point mass, so a draft is accepted with probability p(d).
                    drafts = lk[..use_l].to_vec();
                    qs = drafts.iter().map(|&d| vec![(d, 1.0f64)]).collect();
                    lookup_rounds += 1;
                }
                // Strata's drafts (BESPOKE_SPEC_STRATA, cuda L-167): the draft layer's argmax with its full-softmax probability
                // (MtpDrafter::draft; the backend's greedy `draft` applies its window rule) — q a point mass, so a draft
                // is accepted with probability p(d) against the sampled target, as Strata's exact match of its sample.
                let strata_drafts = spec_strata() && use_l == 0 && k > 0;
                if strata_drafts {
                    drafts = backend.draft(tok, k)?;
                    qs = drafts.iter().map(|&d| vec![(d, 1.0f64)]).collect();
                }
                // BESPOKE_SPEC_T_CYCLE=1,2,3,4,5 (bench only; Strata's STRATA_SPEC_T_CYCLE): every window exactly T rows, T cycling
                // per round — T - 1 drafts, no confidence cut — so one run measures the cost of each verify width
                let forced: Option<usize> = t_cycle.get(rounds % t_cycle.len().max(1)).map(|&t| t.saturating_sub(1).min(k));
                // (a T = 1 window still drafts once and drops it: the draft layer's own context is filled where it drafts)
                let mut stop_after = false;
                for j in 0..if use_l > 0 || strata_drafts { 0 } else { forced.map_or(k, |d| d.max(1)) } {
                    let Some(c) = backend.draft_topk(prev, j)? else { break };
                    if c.is_empty() {
                        break;
                    }
                    // Confidence cut (BESPOKE_SPEC_PMIN): stop once the drafter's top probability (softmax over its
                    // candidates) falls below the threshold — from the first draft on, as Strata's --spec-min-p (a window
                    // may be the verified token alone) and the greedy path (cuda LOG L-068). BESPOKE_SPEC_PMIN_FIRST=0:
                    // the old rule (always one draft).
                    let cut_first = bespoke_cpu::ab_var("BESPOKE_SPEC_PMIN_FIRST").as_deref() != Some("0");
                    // the draft's confidence: top-1 over its 32 candidates (ours; overestimates: the tail is missing from
                    // the denominator) or, BESPOKE_SPEC_CONF=full (per arm), the full softmax of the drafter's head
                    // (Strata's measure; draft-policy-calibration.md factor D)
                    let p32 = {
                        let m = c.iter().map(|x| x.1).fold(f32::NEG_INFINITY, f32::max);
                        let z: f32 = c.iter().map(|x| (x.1 - m).exp()).sum();
                        1.0 / z
                    };
                    let pfull = backend.draft_conf();
                    let pconf = if conf_full { pfull.unwrap_or(p32) } else { p32 };
                    let at = plen + generated.len() as u64;
                    let spec_pmin = match spec_pmin_deep { Some(d) if at >= pmin_depth => d, _ => spec_pmin0 };
                    // in-run A/B (BESPOKE_AB): arm 1's confidence cut (BESPOKE_AB_PMIN), e.g. a tighter cut at depth
                    let spec_pmin = match ab_pmin { Some(p) if bespoke_cpu::ab_arm() == 1 => p, _ => spec_pmin };
                    // BESPOKE_SPEC_PMIN_J0 (per arm): the first draft's own threshold (the calibration's replay found the
                    // best first-draft cut a little below the later drafts')
                    let spec_pmin = if j == 0 {
                        bespoke_cpu::ab_var("BESPOKE_SPEC_PMIN_J0").and_then(|v| v.parse().ok()).unwrap_or(spec_pmin)
                    } else {
                        spec_pmin
                    };
                    if forced.is_some() {
                    } else if rule == "cost" || (rule == "auto" && at >= rule_depth) {
                        let chain: f32 = gate_ps.iter().product::<f32>() * pconf;
                        if chain < theta {
                            break;
                        }
                    } else if spec_strata() {
                        // Strata's rule (src/core/mtp.cpp MtpDrafter::draft, cuda L-167): the first draft always; draft j
                        // only while draft j - 1 had the drafter's top probability >= --spec-min-p
                        if j > 0 && spec_pmin > 0.0 && gate_ps[j - 1] < spec_pmin {
                            break;
                        }
                    } else if (j > 0 || cut_first) && spec_pmin > 0.0 {
                        if pconf < spec_pmin {
                            // SD2b (Strata's MtpDrafter::draft: every computed draft is proposed): propose this draft, then
                            // stop (BESPOKE_SPEC_PLAST=0: drop it)
                            if plast() {
                                stop_after = true;
                            } else {
                                break;
                            }
                        }
                    }
                    gate_ps.push(pconf);
                    gate_full.push(pfull.unwrap_or(-1.0));
                    gate_32.push(p32);
                    // BESPOKE_SPEC_DRAFT=greedy (D.S W1.2, Strata's default): the drafter's argmax, q a point mass —
                    // accepted with probability p(d), a rejection drawn from p without d (the residual below): exact.
                    // The candidates are descending, ties by lower id (argmax_final's rule). Default: q-sampled drafts.
                    // (in-run A/B: arm 1 drafts by argmax with BESPOKE_AB_FEATURE=gdraft)
                    let (d, q) = if greedy_drafts || bespoke_cpu::ab_feature("gdraft") {
                        (c[0].0, vec![(c[0].0, 1.0f64)])
                    } else {
                        let q = crate::sampler::dist_from_cands(&c, &job.params);
                        let dpos = plen + generated.len() as u64 + j as u64;
                        (crate::sampler::draw(&q, crate::sampler::uniform(job.params.seed ^ SALT_D, dpos)), q)
                    };
                    drafts.push(d);
                    qs.push(q);
                    prev = d;
                    if stop_after {
                        break;
                    }
                }
                if let Some(d) = forced {
                    drafts.truncate(d);
                    qs.truncate(d);
                    gate_ps.truncate(d);
                    gate_full.truncate(d);
                    gate_32.truncate(d);
                }
                if let (Some(&last), false) = (drafts.last(), use_l > 0 || strata_drafts) {
                    backend.draft_end(last);
                }
                let mut rows = vec![tok];
                rows.extend(&drafts);
                // Sampling candidates on the device when they determine the distribution exactly (BESPOKE_CANDS=0: off):
                // 32 (token, logit) pairs per row instead of the whole vocabulary.
                // A dormant lazy grammar (tool_choice auto) masks nothing, unless a draft enters it this round.
                let use_c = cands_ok
                    && cons.as_ref().is_none_or(|c| !c.active() && !c.may_enter_on(&drafts));
                let tv0 = std::time::Instant::now();
                let (mut ls, cs) = match if use_c { backend.verify_cands(&rows)? } else { None } {
                    Some(c) => (vec![vec![]; rows.len()], Some(c)),
                    None => (backend.verify(&rows)?, None),
                };
                let tv1 = std::time::Instant::now();
                dt.add(&[(tv0 - ts).as_secs_f64(), (tv1 - tv0).as_secs_f64()], rows.len());
                rounds += 1;
                drafted += drafts.len();
                let mut keep = 1;
                let mut next = None;
                let mut done = false;
                for (j, &d) in drafts.iter().enumerate() {
                    let pos = plen + generated.len() as u64;
                    if let Some(c) = cons.as_mut() {
                        c.mask(&mut ls[j])?;
                    }
                    let pd = match &cs {
                        Some(c) => crate::sampler::dist_cands(&c[j], &job.params),
                        None => crate::sampler::dist(&ls[j], &job.params, &generated),
                    };
                    let u = crate::sampler::uniform(job.params.seed ^ SALT_A, pos);
                    let ur = crate::sampler::uniform(job.params.seed ^ SALT_R, pos);
                    let rej = crate::sampler::spec_accept(&pd, &qs[j], d, u, ur);
                    if rej.is_none() {
                        accepted += 1;
                        keep += 1;
                        if job.stop_ids.contains(&d) {
                            done = true;
                            break;
                        }
                        if let Some(c) = cons.as_mut() {
                            c.commit(d)?;
                        }
                        generated.push(d);
                        if lookup_on {
                            sfx.append(&[d]);
                        }
                        if job.out.send(Ok(d)).is_err() || generated.len() >= job.max_tokens {
                            done = true;
                            break;
                        }
                        continue;
                    }
                    // Rejected: the residual max(0, p - q) draw (sampler::spec_accept; exactness test there).
                    next = rej;
                    break;
                }
                let ta0 = std::time::Instant::now();
                backend.accept(keep)?;
                dt.add_tail((ta0 - tv1).as_secs_f64(), ta0.elapsed().as_secs_f64(), keep, ts.elapsed().as_secs_f64());
                if let (Ok(path), false) = (std::env::var("BESPOKE_SPEC_CALIB"), gate_ps.is_empty()) {
                    // One line per draft: gate probability, draft index, accepted (1 / 0), rows verified, round ms, context
                    // position at the round's start, draft ms, verify ms (draft-policy-calibration.md: the replay's input).
                    use std::io::Write;
                    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
                        let ms = ts.elapsed().as_secs_f64() * 1e3;
                        let at = plen + generated.len() as u64 - (keep as u64 - 1);
                        let (dms, vms) = ((tv0 - ts).as_secs_f64() * 1e3, (tv1 - tv0).as_secs_f64() * 1e3);
                        // columns: confidence used, j, accepted, rows, round ms, position, draft ms, verify ms, top-32 confidence,
                        // full-softmax confidence (-1: not computed), arm
                        let arm = bespoke_cpu::ab_arm();
                        for (j, p) in gate_ps.iter().enumerate() {
                            let _ = writeln!(f, "{p:.5} {j} {} {} {ms:.2} {at} {dms:.3} {vms:.3} {:.5} {:.5} {arm}", (j + 1 < keep) as u8, rows.len(),
                                             gate_32[j], gate_full[j]);
                        }
                    }
                }
                step_s += ts.elapsed().as_secs_f64();
                if lookup_on {
                    pol.observe(use_l > 0, rows.len(), accepted - acc0, drafts.len(), lm, ts.elapsed().as_secs_f64() * 1e3);
                }
                if done {
                    break 'gen;
                }
                tok = match next {
                    Some(t) => t,
                    None => match &cs {
                        Some(c) => crate::sampler::draw(&crate::sampler::dist_cands(&c[keep - 1], &job.params),
                                                        crate::sampler::uniform(job.params.seed, plen + generated.len() as u64)),
                        None => {
                            if let Some(c) = cons.as_mut() {
                                c.mask(&mut ls[keep - 1])?;
                            }
                            sample(&ls[keep - 1], &job.params, &generated, plen + generated.len() as u64)
                        }
                    },
                };
                continue;
            }
            // BESPOKE_SPEC_T_CYCLE on the greedy path too: exactly T - 1 drafts this round (a T = 1 round drafts once and drops it)
            let forced_g: Option<usize> = t_cycle.get(rounds % t_cycle.len().max(1)).map(|&t| t.saturating_sub(1).min(k));
            let drafts = if use_l > 0 {
                lookup_rounds += 1;
                lk[..use_l].to_vec()
            } else if let Some(d) = forced_g {
                let mut v = backend.draft_exact(tok, d.max(1))?;
                v.truncate(d);
                v
            } else {
                backend.draft(tok, k)?
            };
            let mut rows = vec![tok];
            rows.extend(&drafts);
            let tv0 = std::time::Instant::now();
            // Plain greedy (no grammar, bias or penalty): each row's argmax is its device-side top candidate (descending,
            // ties by the lower id — the host argmax's rule), so no full-vocabulary logits cross to the host
            // (BESPOKE_GREEDY_DEV=0: the host path). Strata picks on the device as well.
            // each row: the max of logit + bias over its candidates (descending, ties by the lower id): sample()'s argmax
            let bias = &job.params.logit_bias;
            let pick = |r: &Vec<(u32, f32)>| -> u32 {
                if bias.is_empty() {
                    return r[0].0;
                }
                let mut best = (r[0].0, f32::NEG_INFINITY);
                for &(t, v) in r {
                    let v = v + bias.iter().filter(|b| b.0 == t).map(|b| b.1).sum::<f32>();
                    if v > best.1 || (v == best.1 && t < best.0) {
                        best = (t, v);
                    }
                }
                best.0
            };
            let picks: Option<Vec<u32>> = if greedy_dev { backend.verify_cands(&rows)?.map(|c| c.iter().map(pick).collect()) } else { None };
            let mut ls = if picks.is_some() { vec![] } else { backend.verify(&rows)? };
            let tv1 = std::time::Instant::now();
            dt.add(&[(tv0 - ts).as_secs_f64(), (tv1 - tv0).as_secs_f64()], rows.len());
            rounds += 1;
            drafted += drafts.len();
            let mut keep = 1;
            if let Some(c) = cons.as_mut() {
                c.mask(&mut ls[0])?;
            }
            let mut next = match &picks {
                Some(p) => p[0],
                None => sample(&ls[0], &job.params, &generated, plen + generated.len() as u64),
            };
            let tl0 = std::time::Instant::now();
            pre_loop_s += (tl0 - tv1).as_secs_f64();
            let mut done = false;
            for (j, &d) in drafts.iter().enumerate() {
                if next != d {
                    break;
                }
                accepted += 1;
                keep += 1;
                if job.stop_ids.contains(&d) {
                    done = true;
                    break;
                }
                if let Some(c) = cons.as_mut() {
                    c.commit(d)?;
                }
                generated.push(d);
                if lookup_on {
                    sfx.append(&[d]);
                }
                let tsend = std::time::Instant::now();
                let gone = job.out.send(Ok(d)).is_err();
                send_s += tsend.elapsed().as_secs_f64();
                if gone || generated.len() >= job.max_tokens {
                    done = true;
                    break;
                }
                if let Some(c) = cons.as_mut() {
                    c.mask(&mut ls[j + 1])?;
                }
                next = match &picks {
                    Some(p) => p[j + 1],
                    None => sample(&ls[j + 1], &job.params, &generated, plen + generated.len() as u64),
                };
            }
            let ta0 = std::time::Instant::now();
            loop_s += (ta0 - tl0).as_secs_f64();
            backend.accept(keep)?;
            // BESPOKE_DEC_TIMING on the greedy path too: sample = the host's accept loop (token sends included)
            dt.add_tail((ta0 - tv1).as_secs_f64(), ta0.elapsed().as_secs_f64(), keep, ts.elapsed().as_secs_f64());
            step_s += ts.elapsed().as_secs_f64();
            if lookup_on {
                pol.observe(use_l > 0, rows.len(), accepted - acc0, drafts.len(), lm, ts.elapsed().as_secs_f64() * 1e3);
            }
            if done {
                break 'gen;
            }
            tok = next;
        }
        eprintln!("spec: {rounds} rounds, {drafted} drafts, {accepted} accepted ({:.2} tokens per round), token sends {:.3} ms, pre-loop {:.3} ms, loop {:.3} ms per round{}",
                  generated.len() as f64 / rounds.max(1) as f64, send_s * 1e3 / rounds.max(1) as f64, pre_loop_s * 1e3 / rounds.max(1) as f64,
                  loop_s * 1e3 / rounds.max(1) as f64,
                  if lookup_on { format!("; {lookup_rounds} lookup rounds of {lk_props} proposals (mean {:.1} tokens)", lk_len as f64 / lk_props.max(1) as f64) } else { String::new() });
        n_drafted = drafted;
        n_accepted = accepted;
    }
    let mut cons = job.constraint.lock().unwrap();
    for i in 0..if k > 0 { 0 } else { job.max_tokens } {
        let pos = (job.prompt.len() + i) as u64;
        if let Some(c) = cons.as_mut() {
            c.mask(&mut logits)?;
        }
        let tok = sample(&logits, &job.params, &generated, pos);
        if job.n_probs > 0 {
            job.probs.lock().unwrap().push(token_logprobs(&logits, job.n_probs, tok));
        }
        if job.stop_ids.contains(&tok) {
            break;
        }
        if let Some(c) = cons.as_mut() {
            c.commit(tok)?;
        }
        generated.push(tok);
        if job.out.send(Ok(tok)).is_err() {
            break; // client went away
        }
        if i + 1 == job.max_tokens {
            break;
        }
        let ts = std::time::Instant::now();
        logits = backend.step(tok)?;
        step_s += ts.elapsed().as_secs_f64();
    }
    let t2 = std::time::Instant::now();
    let pf = job.prompt.len() - reuse;
    eprintln!(
        "job: prompt {} (reused {reuse}, prefill {pf} in {:.2}s = {:.1} t/s), generated {} in {:.2}s = {:.1} t/s (engine steps {:.2} ms mean)",
        job.prompt.len(),
        (t1 - t0).as_secs_f64(),
        pf as f64 / (t1 - t0).as_secs_f64().max(1e-9),
        generated.len(),
        (t2 - t1).as_secs_f64(),
        generated.len() as f64 / (t2 - t1).as_secs_f64().max(1e-9),
        step_s * 1e3 / generated.len().saturating_sub(1).max(1) as f64
    );
    if let Some(r) = backend.job_report() {
        eprintln!("{r}");
    }
    let st = JobStats {
        prompt_tokens: job.prompt.len(),
        reused_tokens: reuse,
        generated: generated.len(),
        prompt_ms: (t1 - t0).as_secs_f64() * 1e3,
        predicted_ms: (t2 - t1).as_secs_f64() * 1e3,
        draft_n: n_drafted,
        draft_accepted: n_accepted,
    };
    *job.stats.lock().unwrap() = Some(st.clone());
    // A closed channel means the client went away (the loops above stop at the next token they can't send).
    crate::contract::record(&st, job.out.is_closed());
    Ok(st)
}

pub struct AppState {
    /// L-010: the core serves image inputs (mmproj configured); gates content-part acceptance.
    pub vision: bool,
    pub model_name: String,
    pub tpl: ChatTemplate,
    pub tok: Tokenizer,
    pub jobs: std::sync::Mutex<mpsc::Sender<Job>>,
    pub eos_ids: Vec<u32>,
    pub defaults: SamplerParams,
    pub default_max_tokens: usize,
    pub default_thinking: bool,
    /// Context length (tokens): longer prompts get an OpenAI-style overflow error.
    pub n_ctx: usize,
    /// Constrained decoding (None: grammar support unavailable; constrained requests get a 400).
    pub grammar: Option<std::sync::Arc<crate::constrain::GrammarFactory>>,
    /// Engine load state (`/health`); requests that need the engine get 503 until it is ready.
    pub health: Arc<std::sync::Mutex<crate::contract::Health>>,
    /// `/capabilities` body.
    pub caps: Value,
}

/// 503 unless the engine is ready.
pub(crate) fn not_ready(st: &AppState) -> Option<Response> {
    match &*st.health.lock().unwrap() {
        crate::contract::Health::Ready => None,
        crate::contract::Health::Loading { stage, .. } => Some(err(StatusCode::SERVICE_UNAVAILABLE, format!("core is loading ({stage}); see /health"))),
        crate::contract::Health::Failed(r) => Some(err(StatusCode::SERVICE_UNAVAILABLE, format!("core failed to load: {r}"))),
    }
}

pub fn router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/v1/models", get(models))
        .route("/health", get(health))
        .route("/capabilities", get(capabilities))
        .route("/metrics", get(|| async { Json(crate::contract::metrics_json()) }))
        .route("/props", get(crate::llamacpp::props))
        .route("/tokenize", post(crate::llamacpp::tokenize))
        .route("/detokenize", post(crate::llamacpp::detokenize))
        .route("/apply-template", post(crate::llamacpp::apply_template))
        .route("/completion", post(crate::llamacpp::completion))
        .route("/v1/chat/completions", post(chat))
        .route("/v1/completions", post(completions))
        // axum's default body limit is 2 MiB, which 413s any request carrying a large base64 image (a >1.5 MiB
        // PNG screenshot mid-chat). The chat templates pass bodies straight through, so raise it to 64 MiB.
        .layer(axum::extract::DefaultBodyLimit::max(64 * 1024 * 1024))
        .with_state(state)
}

async fn models(State(st): State<Arc<AppState>>) -> Json<Value> {
    // Context length in the shapes clients look for: llama-server router (`meta.n_ctx`), vLLM (`max_model_len`),
    // OpenRouter-style (`context_length`). Modality advertisement (vLLM-style `supported_*_modalities`) so a
    // client discovering models over `/v1/models` learns the model sees without probing `/capabilities`.
    Json(json!({"object": "list", "data": [{"id": st.model_name, "object": "model", "owned_by": "bespoke", "created": 0,
        "context_length": st.n_ctx, "max_model_len": st.n_ctx, "meta": {"n_ctx": st.n_ctx, "n_ctx_train": st.n_ctx},
        "supported_modalities": if st.vision { ["text", "image"].to_vec() } else { ["text"].to_vec() },
        "modalities": {"vision": st.vision, "audio": false}}]}))
}

async fn health(State(st): State<Arc<AppState>>) -> Response {
    match st.health.lock().unwrap().clone() {
        crate::contract::Health::Loading { stage, progress } => {
            (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"status": "loading", "stage": stage, "progress": progress}))).into_response()
        }
        crate::contract::Health::Ready => Json(json!({"status": "ready"})).into_response(),
        crate::contract::Health::Failed(r) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"status": "failed", "reason": r}))).into_response(),
    }
}

async fn capabilities(State(st): State<Arc<AppState>>) -> Json<Value> {
    Json(st.caps.clone())
}

pub(crate) fn overflow(n_prompt: usize, n_ctx: usize) -> Response {
    (StatusCode::BAD_REQUEST, Json(json!({"error": {"message": crate::request::overflow_message(n_prompt, n_ctx),
        "type": "invalid_request_error", "code": "context_length_exceeded", "param": "messages"}}))).into_response()
}

pub(crate) fn err(code: StatusCode, msg: impl std::fmt::Display) -> Response {
    (code, Json(json!({"error": {"message": msg.to_string(), "type": "invalid_request_error"}}))).into_response()
}

pub(crate) fn params_from(req: &Value, d: &SamplerParams) -> SamplerParams {
    let f = |k: &str, v: f32| req.get(k).and_then(|x| x.as_f64()).map(|x| x as f32).unwrap_or(v);
    SamplerParams {
        temperature: f("temperature", d.temperature),
        top_k: req.get("top_k").and_then(|x| x.as_u64()).map(|x| x as usize).unwrap_or(d.top_k),
        top_p: f("top_p", d.top_p),
        min_p: f("min_p", d.min_p),
        presence_penalty: f("presence_penalty", d.presence_penalty),
        frequency_penalty: f("frequency_penalty", d.frequency_penalty),
        repetition_penalty: f("repetition_penalty", f("repeat_penalty", d.repetition_penalty)),
        penalty_last_n: req.get("repeat_last_n").and_then(|x| x.as_u64()).map(|x| x as usize).unwrap_or(d.penalty_last_n),
        logit_bias: req
            .get("logit_bias")
            .and_then(|v| v.as_object())
            .map(|m| m.iter().filter_map(|(k, v)| Some((k.parse::<u32>().ok()?, v.as_f64()? as f32))).collect())
            .unwrap_or_default(),
        seed: req.get("seed").and_then(|x| x.as_u64()).unwrap_or_else(|| {
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0)
        }),
        ab_arm: req.get("bespoke_ab_arm").and_then(|x| x.as_u64()).map(|x| x.min(7) as u8),
    }
}

pub(crate) fn stop_strings(req: &Value) -> Vec<String> {
    match req.get("stop") {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a.iter().filter_map(|x| x.as_str().map(String::from)).collect(),
        _ => vec![],
    }
}

/// Byte offset of the first stop string in generated text, or None.
fn earliest_stop(text: &str, stops: &[String]) -> Option<usize> {
    stops.iter().filter_map(|s| text.find(s.as_str())).min()
}

pub(crate) fn now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// Submit a job; returns the token receiver.
pub(crate) type StatsSlot = std::sync::Arc<std::sync::Mutex<Option<JobStats>>>;

pub(crate) type ProbsSlot = std::sync::Arc<std::sync::Mutex<Vec<TokenProbs>>>;

pub(crate) fn submit_ext(st: &AppState, prompt: Vec<u32>, params: SamplerParams, max_tokens: usize,
                         constraint: Option<crate::constrain::Constraint>, n_probs: usize, images: Vec<Vec<u8>>)
          -> Result<(tmpsc::UnboundedReceiver<Result<u32, String>>, StatsSlot, ProbsSlot), Response> {
    let (tx, rx) = tmpsc::unbounded_channel();
    // turn markers: Qwen's <|im_start|>; Inkling's non-assistant message starts (a reply is several model messages)
    let marks: Vec<u32> = match st.tok.token_id("<|im_start|>") {
        Some(im) => vec![im],
        None => ["<|message_user|>", "<|message_tool|>", "<|message_system|>"].iter().filter_map(|t| st.tok.token_id(t)).collect(),
    };
    let is_mark = |t: &u32| marks.contains(t);
    let turn_start = if marks.is_empty() { None } else { prompt.iter().rposition(is_mark) };
    let prev_turn_start = turn_start.and_then(|ts| prompt[..ts].iter().rposition(is_mark));
    let stats: StatsSlot = Default::default();
    let job = Job { prompt, params, max_tokens, stop_ids: st.eos_ids.clone(), turn_start, prev_turn_start, out: tx, stats: stats.clone(),
                    constraint: std::sync::Mutex::new(constraint), n_probs, probs: Default::default(), progress: None, images };
    let probs = job.probs.clone();
    st.jobs.lock().unwrap().send(job).map_err(|_| err(StatusCode::SERVICE_UNAVAILABLE, "engine worker stopped"))?;
    Ok((rx, stats, probs))
}

/// llama.cpp-style timings object (the owner's W1-W5 harness reads it).
pub(crate) fn timings_json(s: &Option<JobStats>) -> Value {
    match s {
        Some(s) => json!({
            "prompt_n": s.prompt_tokens - s.reused_tokens, "prompt_ms": s.prompt_ms, "cache_n": s.reused_tokens,
            "predicted_n": s.generated, "predicted_ms": s.predicted_ms,
            "draft_n": s.draft_n, "draft_n_accepted": s.draft_accepted,
            "prompt_per_second": (s.prompt_tokens - s.reused_tokens) as f64 / (s.prompt_ms / 1e3).max(1e-9),
            "predicted_per_second": s.generated as f64 / (s.predicted_ms / 1e3).max(1e-9),
        }),
        None => Value::Null,
    }
}

/// Incremental detokenizer: decodes the whole generated sequence and returns the new complete text.
struct Detok {
    ids: Vec<u32>,
    emitted: usize,
}

impl Detok {
    fn push(&mut self, tok: &Tokenizer, id: u32) -> String {
        self.ids.push(id);
        let text = tok.decode(&self.ids).unwrap_or_default();
        // Hold back an incomplete UTF-8 sequence (decoded as U+FFFD at the end).
        if text.ends_with('\u{FFFD}') || text.len() < self.emitted {
            return String::new();
        }
        let new = text[self.emitted..].to_owned();
        self.emitted = text.len();
        new
    }

    /// Emit the held-back tail at stream/response end, including a trailing partial UTF-8 sequence (U+FFFD).
    fn flush(&mut self, tok: &Tokenizer) -> String {
        let text = tok.decode(&self.ids).unwrap_or_default();
        if text.len() <= self.emitted {
            return String::new();
        }
        let new = text[self.emitted..].to_owned();
        self.emitted = text.len();
        new
    }
}

/// OpenAI usage object, with the reused prefix as cached tokens.
fn usage_json(n_prompt: usize, n_gen: usize, s: &Option<JobStats>) -> Value {
    let cached = s.as_ref().map(|s| s.reused_tokens).unwrap_or(0);
    json!({"prompt_tokens": n_prompt, "completion_tokens": n_gen, "total_tokens": n_prompt + n_gen,
           "prompt_tokens_details": {"cached_tokens": cached}})
}

async fn chat(State(st): State<Arc<AppState>>, Json(req): Json<Value>) -> Response {
    if let Some(r) = not_ready(&st) {
        return r;
    }
    let Some(messages) = req.get("messages") else { return err(StatusCode::BAD_REQUEST, "messages required") };
    let (messages, images) = match crate::request::normalize_messages(messages, st.vision) {
        Ok(m) => m,
        Err(e) => return err(StatusCode::BAD_REQUEST, e),
    };
    let tools = req.get("tools").filter(|t| t.as_array().is_some_and(|a| !a.is_empty()));
    let kwargs = crate::request::thinking_kwargs(&req, st.default_thinking);
    let prompt_text = match st.tpl.render(&messages, tools, true, &kwargs) {
        Ok(t) => t,
        Err(e) => return err(StatusCode::BAD_REQUEST, format!("{e:#}")),
    };
    let in_reasoning = crate::parse::reasoning_open(&prompt_text);
    let prompt = match st.tok.encode(&prompt_text) {
        Ok(p) => p,
        Err(e) => return err(StatusCode::INTERNAL_SERVER_ERROR, e),
    };
    let n_prompt = prompt.len();
    if n_prompt >= st.n_ctx {
        return overflow(n_prompt, st.n_ctx);
    }
    let mut params = params_from(&req, &st.defaults);
    // Constrained decoding: response_format / tool_choice → grammar; tool_choice "none" forbids starting a call.
    let toks = st.grammar.as_ref().map(|g| g.toks.clone()).unwrap_or_default();
    let spec = crate::constrain::Spec {
        toks: toks.clone(),
        in_reasoning,
        response_format: req.get("response_format"),
        tools,
        tool_choice: req.get("tool_choice"),
        parallel_tool_calls: req.get("parallel_tool_calls").and_then(|v| v.as_bool()).unwrap_or(true),
    };
    let constraint = match crate::constrain::grammar(&spec) {
        Ok(None) => None,
        Ok(Some(b)) => match st.grammar.as_ref() {
            Some(g) => match g.constraint(&b.lark) {
                Ok(c) => Some(c.with_lazy(b.lazy)),
                Err(e) => return err(StatusCode::BAD_REQUEST, format!("{e:#}")),
            },
            None => return err(StatusCode::BAD_REQUEST, "constrained decoding is unavailable on this server"),
        },
        Err(e) => return err(StatusCode::BAD_REQUEST, format!("{e:#}")),
    };
    if req.get("tool_choice").and_then(|v| v.as_str()) == Some("none") {
        if let Some(t) = toks.call_start {
            params.logit_bias.push((t, f32::NEG_INFINITY));
        }
        if let Some(t) = toks.hy4.as_ref().and_then(|h| h.one_start) {
            params.logit_bias.push((t, f32::NEG_INFINITY));
        }
        if let Some(t) = toks.inkling.as_ref().and_then(|i| i.invoke_tool) {
            params.logit_bias.push((t, f32::NEG_INFINITY));
        }
    }
    let max_tokens = req.get("max_completion_tokens").or_else(|| req.get("max_tokens")).and_then(|x| x.as_u64()).map(|x| x as usize).unwrap_or(st.default_max_tokens);
    let max_tokens = crate::request::clamp_max_tokens(max_tokens, n_prompt, st.n_ctx);
    let stops = stop_strings(&req);
    let stream = req.get("stream").and_then(|x| x.as_bool()).unwrap_or(false);
    let (want_lp, n_top) = logprobs_request(&req);
    if max_tokens == 0 {
        // a zero-token generation never reaches the engine (no prefill, no sampling)
        let id = format!("chatcmpl-{:x}", rand_id());
        let created = now();
        if stream {
            let want_usage = req.get("stream_options").and_then(|o| o.get("include_usage")).and_then(|v| v.as_bool()).unwrap_or(false);
            let (etx, erx) = tmpsc::unbounded_channel::<Result<SseEvent, std::convert::Infallible>>();
            let fin = json!({
                "id": id, "object": "chat.completion.chunk", "created": created, "model": st.model_name,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]
            });
            let _ = etx.send(Ok(SseEvent::default().data(fin.to_string())));
            if want_usage {
                let u = json!({
                    "id": id, "object": "chat.completion.chunk", "created": created, "model": st.model_name,
                    "choices": [], "usage": usage_json(n_prompt, 0, &None)
                });
                let _ = etx.send(Ok(SseEvent::default().data(u.to_string())));
            }
            let _ = etx.send(Ok(SseEvent::default().data("[DONE]")));
            return Sse::new(tokio_stream::wrappers::UnboundedReceiverStream::new(erx)).keep_alive(KeepAlive::default()).into_response();
        }
        return Json(json!({
            "id": id, "object": "chat.completion", "created": created, "model": st.model_name,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": ""}, "finish_reason": "length"}],
            "usage": usage_json(n_prompt, 0, &None)
        }))
        .into_response();
    }
    // n_probs >= 1 when logprobs are wanted: the worker records a position's probs only for n_probs > 0 jobs
    let (mut rx, stats, probs) = match submit_ext(&st, prompt, params, max_tokens, constraint, if want_lp { n_top.max(1) } else { 0 }, images) {
        Ok(r) => r,
        Err(r) => return r,
    };
    let id = format!("chatcmpl-{:x}", rand_id());
    let created = now();
    let model = st.model_name.clone();
    let tools_owned = tools.cloned();

    if stream {
        let (etx, erx) = tmpsc::unbounded_channel::<Result<SseEvent, std::convert::Infallible>>();
        let st2 = st.clone();
        tokio::spawn(async move {
            let mut parser = Parser::new(in_reasoning, tools_owned.as_ref());
            let mut detok = Detok { ids: vec![], emitted: 0 };
            let mut n_tool = 0usize;
            let mut n_gen = 0usize;
            let mut content_so_far = String::new();
            // logprobs: the worker records a position's probs just before sending its token, so entry n_gen-1
            // is complete when that token arrives; entries ride the next content / tool_call chunk
            let probs2 = probs.clone();
            let lp_pending: std::sync::Mutex<Vec<Value>> = std::sync::Mutex::new(vec![]);
            let chunk = |delta: Value, finish: Option<&str>| {
                let mut choice = json!({"index": 0, "delta": delta, "finish_reason": finish});
                let mut lp = lp_pending.lock().unwrap();
                if !lp.is_empty() {
                    choice["logprobs"] = json!({"content": lp.drain(..).collect::<Vec<Value>>()});
                }
                SseEvent::default().data(
                    json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [choice]})
                        .to_string(),
                )
            };
            let _ = etx.send(Ok(chunk(json!({"role": "assistant", "content": ""}), None)));
            let mut finish = "stop";
            let mut stopped = false;
            let mut emitted_len = 0usize;
            let max_stop_hold = stops.iter().map(|s| s.len().saturating_sub(1)).max().unwrap_or(0);
            let emit = |evs: Vec<Event>, n_tool: &mut usize, content_so_far: &mut String, emitted_len: &mut usize, stopped: &mut bool| {
                for ev in evs {
                    match ev {
                        Event::Reasoning(r) => {
                            if *emitted_len < content_so_far.len() {
                                let _ = etx.send(Ok(chunk(json!({"content": &content_so_far[*emitted_len..]}), None)));
                                *emitted_len = content_so_far.len();
                            }
                            let _ = etx.send(Ok(chunk(json!({"reasoning_content": r}), None)));
                        }
                        Event::Content(c) => {
                            content_so_far.push_str(&c);
                            if let Some(cut) = stops.iter().filter_map(|s| content_so_far.find(s.as_str())).min() {
                                if cut > *emitted_len {
                                    let _ = etx.send(Ok(chunk(json!({"content": &content_so_far[*emitted_len..cut]}), None)));
                                    *emitted_len = cut;
                                }
                                *stopped = true;
                                return;
                            }
                            let mut safe = content_so_far.len().saturating_sub(max_stop_hold);
                            while safe > *emitted_len && !content_so_far.is_char_boundary(safe) {
                                safe -= 1;
                            }
                            if safe > *emitted_len {
                                let _ = etx.send(Ok(chunk(json!({"content": &content_so_far[*emitted_len..safe]}), None)));
                                *emitted_len = safe;
                            }
                        }
                        Event::ToolCall { name, arguments } => {
                            if *emitted_len < content_so_far.len() {
                                let _ = etx.send(Ok(chunk(json!({"content": &content_so_far[*emitted_len..]}), None)));
                                *emitted_len = content_so_far.len();
                            }
                            let call = openai_tool_call(*n_tool, &format!("call_{:x}", rand_id()), &name, &arguments);
                            *n_tool += 1;
                            let _ = etx.send(Ok(chunk(json!({"tool_calls": [call]}), None)));
                        }
                    }
                }
            };
            while let Some(msg) = rx.recv().await {
                // Client gone (the SSE stream was dropped): stop draining, so the worker's next send fails and the
                // job ends within one step (contract: cancellation; this task used to drain to the end).
                if etx.is_closed() {
                    break;
                }
                match msg {
                    Ok(t) => {
                        n_gen += 1;
                        if want_lp {
                            let p = probs2.lock().unwrap();
                            if let Some(tp) = p.get(n_gen - 1) {
                                lp_pending.lock().unwrap().push(lp_entry(&st2.tok, tp, n_top));
                            }
                        }
                        let txt = detok.push(&st2.tok, t);
                        emit(parser.feed(&txt), &mut n_tool, &mut content_so_far, &mut emitted_len, &mut stopped);
                        if stopped {
                            break;
                        }
                    }
                    Err(e) => {
                        let _ = etx.send(Ok(SseEvent::default().data(json!({"error": {"message": e}}).to_string())));
                        return;
                    }
                }
            }
            if !stopped {
                let tail = detok.flush(&st2.tok);
                if !tail.is_empty() {
                    emit(parser.feed(&tail), &mut n_tool, &mut content_so_far, &mut emitted_len, &mut stopped);
                }
            }
            if !stopped {
                emit(parser.finish(), &mut n_tool, &mut content_so_far, &mut emitted_len, &mut stopped);
                if !stopped && emitted_len < content_so_far.len() {
                    let _ = etx.send(Ok(chunk(json!({"content": &content_so_far[emitted_len..]}), None)));
                }
            }
            if n_tool > 0 {
                finish = "tool_calls";
            } else if n_gen >= max_tokens {
                finish = "length";
            }
            let _ = etx.send(Ok(chunk(json!({}), Some(finish))));
            let usage = usage_json(n_prompt, n_gen, &stats.lock().unwrap());
            let timings = timings_json(&stats.lock().unwrap());
            let _ = etx.send(Ok(SseEvent::default().data(
                json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [], "usage": usage,
                       "timings": timings}).to_string(),
            )));
            let _ = etx.send(Ok(SseEvent::default().data("[DONE]")));
        });
        return Sse::new(tokio_stream::wrappers::UnboundedReceiverStream::new(erx)).keep_alive(KeepAlive::default()).into_response();
    }

    // Non-streaming. Feed the parser incrementally so stop strings match assistant content (not reasoning),
    // cancel the worker immediately on a hit, and never parse post-stop tool calls.
    let mut ids = vec![];
    let mut detok = Detok { ids: vec![], emitted: 0 };
    let mut parser = Parser::new(in_reasoning, tools_owned.as_ref());
    let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), vec![]);
    let mut stopped_by_str = false;
    let apply = |evs: Vec<Event>, reasoning: &mut String, content: &mut String, calls: &mut Vec<Value>, stopped: &mut bool| {
        for ev in evs {
            if *stopped {
                break;
            }
            match ev {
                Event::Reasoning(r) => reasoning.push_str(&r),
                Event::Content(c) => {
                    content.push_str(&c);
                    if let Some(cut) = earliest_stop(content, &stops) {
                        content.truncate(cut);
                        *stopped = true;
                        break;
                    }
                }
                Event::ToolCall { name, arguments } => {
                    let n = calls.len();
                    calls.push(openai_tool_call(n, &format!("call_{:x}", rand_id()), &name, &arguments));
                }
            }
        }
    };
    while let Some(msg) = rx.recv().await {
        match msg {
            Ok(t) => {
                ids.push(t);
                let chunk = detok.push(&st.tok, t);
                if !chunk.is_empty() {
                    apply(parser.feed(&chunk), &mut reasoning, &mut content, &mut calls, &mut stopped_by_str);
                    if stopped_by_str {
                        break; // drop rx: the worker ends at its next send
                    }
                }
            }
            Err(e) => return err(StatusCode::INTERNAL_SERVER_ERROR, e),
        }
    }
    drop(rx);
    if !stopped_by_str {
        let tail = detok.flush(&st.tok);
        if !tail.is_empty() {
            apply(parser.feed(&tail), &mut reasoning, &mut content, &mut calls, &mut stopped_by_str);
        }
    }
    if !stopped_by_str {
        apply(parser.finish(), &mut reasoning, &mut content, &mut calls, &mut stopped_by_str);
    }
    let mut finish = if stopped_by_str { "stop" } else if ids.len() >= max_tokens { "length" } else { "stop" };
    let content = content.trim().to_owned();
    let mut msg = json!({"role": "assistant", "content": if content.is_empty() && !calls.is_empty() { Value::Null } else { Value::String(content) }});
    if !reasoning.is_empty() {
        msg["reasoning_content"] = Value::String(reasoning.trim().to_owned());
    }
    if !calls.is_empty() {
        for c in &mut calls {
            c.as_object_mut().unwrap().remove("index");
        }
        msg["tool_calls"] = Value::Array(calls);
        finish = "tool_calls";
    }
    let timings = timings_json(&stats.lock().unwrap());
    let mut choice = json!({"index": 0, "message": msg, "finish_reason": finish});
    if want_lp {
        // one entry per emitted token, plus the EOS that ended generation (capped to ids.len() on stop-string break)
        let p = probs.lock().unwrap();
        let n_lp = if stopped_by_str { ids.len().min(p.len()) } else { p.len().min(ids.len() + 1) };
        choice["logprobs"] = json!({"content": p.iter().take(n_lp).map(|tp| lp_entry(&st.tok, tp, n_top)).collect::<Vec<Value>>(), "refusal": Value::Null});
    }
    Json(json!({
        "id": id, "object": "chat.completion", "created": created, "model": model,
        "choices": [choice],
        "usage": usage_json(n_prompt, ids.len(), &stats.lock().unwrap()),
        "timings": timings
    }))
    .into_response()
}

async fn completions(State(st): State<Arc<AppState>>, Json(req): Json<Value>) -> Response {
    if let Some(r) = not_ready(&st) {
        return r;
    }
    let Some(prompt_text) = req.get("prompt").and_then(|p| p.as_str()) else { return err(StatusCode::BAD_REQUEST, "prompt (string) required") };
    let prompt = match st.tok.encode(prompt_text) {
        Ok(p) => p,
        Err(e) => return err(StatusCode::INTERNAL_SERVER_ERROR, e),
    };
    if prompt.is_empty() {
        // an empty prompt feeds nothing: no prefill row, so the worker could never produce a first token
        return err(StatusCode::BAD_REQUEST, "empty prompt");
    }
    let n_prompt = prompt.len();
    if n_prompt >= st.n_ctx {
        return overflow(n_prompt, st.n_ctx);
    }
    let params = params_from(&req, &st.defaults);
    let max_tokens = req.get("max_tokens").and_then(|x| x.as_u64()).map(|x| x as usize).unwrap_or(16);
    let max_tokens = crate::request::clamp_max_tokens(max_tokens, n_prompt, st.n_ctx);
    let stops = stop_strings(&req);
    let (want_lp, n_top) = logprobs_request(&req);
    if max_tokens == 0 {
        return Json(json!({
            "id": format!("cmpl-{:x}", rand_id()), "object": "text_completion", "created": now(), "model": st.model_name,
            "choices": [{"index": 0, "text": "", "finish_reason": "length"}],
            "usage": usage_json(n_prompt, 0, &None)
        }))
        .into_response();
    }
    let (mut rx, stats, probs) = match submit_ext(&st, prompt, params, max_tokens, None, if want_lp { n_top.max(1) } else { 0 }, Vec::new()) {
        Ok(r) => r,
        Err(r) => return r,
    };
    let mut ids = vec![];
    let mut detok = Detok { ids: vec![], emitted: 0 };
    let mut text = String::new();
    while let Some(msg) = rx.recv().await {
        match msg {
            Ok(t) => {
                ids.push(t);
                text.push_str(&detok.push(&st.tok, t));
                if !stops.is_empty() && earliest_stop(&text, &stops).is_some() {
                    break; // drop rx: the worker ends at its next send
                }
            }
            Err(e) => return err(StatusCode::INTERNAL_SERVER_ERROR, e),
        }
    }
    drop(rx);
    text.push_str(&detok.flush(&st.tok));
    let stopped_by_str = earliest_stop(&text, &stops).is_some();
    let mut finish = if ids.len() >= max_tokens { "length" } else { "stop" };
    if let Some(cut) = earliest_stop(&text, &stops) {
        text.truncate(cut);
        finish = "stop";
    }
    let mut choice = json!({"index": 0, "text": text, "finish_reason": finish});
    if want_lp {
        // llama.cpp / OpenAI text-completion logprobs shape; the entry past the last emitted token is the
        // EOS that ended generation (capped to ids.len() on stop-string break so arrays never diverge)
        let p = probs.lock().unwrap();
        let n_lp = if stopped_by_str { ids.len().min(p.len()) } else { p.len().min(ids.len() + 1) };
        let mut offs: Vec<usize> = Vec::with_capacity(n_lp);
        let mut cur = 0usize;
        for i in 0..ids.len().min(n_lp) {
            offs.push(cur);
            cur = st.tok.decode(&ids[..=i]).unwrap_or_default().len();
        }
        if n_lp > ids.len() {
            offs.push(cur); // the final entry is the EOS recorded when generation ended on a stop token
        }
        let top_maps: Vec<Value> = p
            .iter()
            .take(n_lp)
            .map(|tp| {
                let mut m = serde_json::Map::new();
                let mut push = |id: u32, lp: f32| {
                    m.insert(st.tok.decode(&[id]).unwrap_or_default(), json!(lp));
                };
                for &(t, l) in tp.top.iter().take(n_top) {
                    push(t, l);
                }
                if n_top == 0 || !tp.top.iter().take(n_top).any(|x| x.0 == tp.chosen) {
                    push(tp.chosen, tp.logprob);
                }
                Value::Object(m)
            })
            .collect();
        choice["logprobs"] = json!({
            "tokens": p.iter().take(n_lp).map(|tp| st.tok.decode(&[tp.chosen]).unwrap_or_default()).collect::<Vec<String>>(),
            "token_logprobs": p.iter().take(n_lp).map(|tp| tp.logprob).collect::<Vec<f32>>(),
            "top_logprobs": top_maps,
            "text_offset": offs,
        });
    }
    Json(json!({
        "id": format!("cmpl-{:x}", rand_id()), "object": "text_completion", "created": now(), "model": st.model_name,
        "choices": [choice],
        "usage": usage_json(n_prompt, ids.len(), &stats.lock().unwrap()),
        "timings": timings_json(&stats.lock().unwrap())
    }))
    .into_response()
}

pub(crate) fn rand_id() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static C: AtomicU64 = AtomicU64::new(0);
    crate::sampler::uniform(now(), C.fetch_add(1, Ordering::Relaxed)).to_bits()
}

/// Bind and serve (blocking the current tokio runtime).
pub async fn serve(state: Arc<AppState>, addr: &str) -> Result<()> {
    let listener = tokio::net::TcpListener::bind(addr).await?;
    eprintln!("bespoke serve: listening on http://{addr}");
    axum::serve(listener, router(state)).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A toy backend whose next token is always (last token + 1) mod vocab.
    struct Count {
        toks: Vec<u32>,
        vocab: usize,
    }

    impl Backend for Count {
        fn reset(&mut self) -> Result<()> {
            self.toks.clear();
            Ok(())
        }
        fn step(&mut self, t: u32) -> Result<Vec<f32>> {
            self.toks.push(t);
            let mut l = vec![0f32; self.vocab];
            l[(t as usize + 1) % self.vocab] = 10.0;
            Ok(l)
        }
        fn tokens(&self) -> &[u32] {
            &self.toks
        }
    }

    #[test]
    fn prefix_reuse_and_stop() {
        let mut b = Count { toks: vec![], vocab: 100 };
        let greedy = SamplerParams { temperature: 0.0, ..Default::default() };
        let (tx, mut rx) = tmpsc::unbounded_channel();
        let job = Job { prompt: vec![1, 2, 3], params: greedy.clone(), max_tokens: 10, stop_ids: vec![7], turn_start: None, prev_turn_start: None, out: tx, stats: Default::default(), constraint: Default::default(), n_probs: 0, probs: Default::default(), progress: None, images: vec![] };
        let s = run_job(&mut b, &job).unwrap();
        let mut got = vec![];
        while let Ok(Ok(t)) = rx.try_recv() {
            got.push(t);
        }
        assert_eq!(got, vec![4, 5, 6]); // 7 is a stop id
        assert_eq!(s.reused_tokens, 0);
        // Next prompt extends what was consumed (1,2,3 + generated 4,5,6 stepped): reuse it.
        let (tx, _rx) = tmpsc::unbounded_channel();
        let job = Job { prompt: vec![1, 2, 3, 4, 5, 6, 50], params: greedy, max_tokens: 2, stop_ids: vec![], turn_start: None, prev_turn_start: None, out: tx, stats: Default::default(), constraint: Default::default(), n_probs: 0, probs: Default::default(), progress: None, images: vec![] };
        let s = run_job(&mut b, &job).unwrap();
        assert_eq!(s.reused_tokens, 6);
    }
    use axum::extract::State;
    use axum::Json;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::Mutex;
    use std::time::{Duration, Instant};

    /// Byte-level BPE with no merges: token id == byte value, so tests can hand-pick byte sequences.
    fn toy_tokenizer() -> crate::text::Tokenizer {
        static N: AtomicU64 = AtomicU64::new(0);
        let byte_char = |b: u8| {
            let printable = |x: u8| (33..=126).contains(&x) || (161..=172).contains(&x) || x >= 174;
            if printable(b) { b as char } else { char::from_u32(256 + (0..b).filter(|&x| !printable(x)).count() as u32).unwrap() }
        };
        let mut vocab = serde_json::Map::new();
        for b in 0..=255u8 {
            vocab.insert(byte_char(b).to_string(), json!(b));
        }
        vocab.insert("<unk>".into(), json!(256));
        let spec = json!({
            "version": "1.0",
            "model": {"type": "BPE", "vocab": vocab, "merges": [], "unk_token": "<unk>"},
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
            "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true}
        });
        let dir = std::env::temp_dir().join(format!("bespoke-sdk-serve-tok-{}-{}", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("tokenizer.json");
        std::fs::write(&file, spec.to_string()).unwrap();
        let t = crate::text::Tokenizer::open(&dir).unwrap();
        let _ = std::fs::remove_file(file);
        let _ = std::fs::remove_dir(dir);
        t
    }

    /// State with a worker that emits `tokens` (ids are bytes), records their probs, and reports whether the client
    /// dropped the receiver before it had sent everything.
    fn served(bytes: Vec<u8>, eos_extra: bool) -> (Arc<AppState>, Arc<AtomicBool>, std::thread::JoinHandle<()>) {
        let tokens: Vec<u32> = bytes.into_iter().map(u32::from).collect();
        let (jtx, jrx) = mpsc::channel();
        let cancelled = Arc::new(AtomicBool::new(false));
        let st = Arc::new(AppState {
            vision: false,
            model_name: "test".into(),
            tpl: crate::text::ChatTemplate::from_source("{{ messages[-1].content }}".into()).unwrap(),
            tok: toy_tokenizer(),
            jobs: Mutex::new(jtx),
            eos_ids: vec![],
            defaults: SamplerParams::default(),
            default_max_tokens: 16,
            default_thinking: false,
            n_ctx: 1024,
            grammar: None,
            health: Arc::new(Mutex::new(crate::contract::Health::Ready)),
            caps: json!({}),
        });
        let c = cancelled.clone();
        let h = std::thread::spawn(move || {
            let Ok(job) = jrx.recv() else { return };
            if job.n_probs > 0 {
                let mut p = job.probs.lock().unwrap();
                for &t in &tokens {
                    p.push(TokenProbs { chosen: t, logprob: -0.5, top: vec![(t, -0.5)] });
                }
                if eos_extra {
                    p.push(TokenProbs { chosen: 999, logprob: -0.1, top: vec![(999, -0.1)] });
                }
            }
            for &t in &tokens {
                if job.out.send(Ok(t)).is_err() {
                    break;
                }
            }
            *job.stats.lock().unwrap() = Some(JobStats { prompt_tokens: 1, generated: tokens.len(), ..Default::default() });
            let t0 = Instant::now();
            while !job.out.is_closed() && t0.elapsed() < Duration::from_millis(500) {
                std::thread::sleep(Duration::from_millis(2));
            }
            c.store(job.out.is_closed(), Ordering::SeqCst);
        });
        (st, cancelled, h)
    }

    async fn body(r: Response) -> Value {
        serde_json::from_slice(&axum::body::to_bytes(r.into_body(), usize::MAX).await.unwrap()).unwrap()
    }

    #[test]
    fn detok_flush_emits_held_back_utf8() {
        let tok = toy_tokenizer();
        let mut d = Detok { ids: vec![], emitted: 0 };
        assert_eq!(d.push(&tok, 0xE2), "");
        assert_eq!(d.push(&tok, 0x82), "");
        assert_eq!(d.flush(&tok), "\u{FFFD}");
        assert_eq!(d.flush(&tok), "");
        let mut d = Detok { ids: vec![], emitted: 0 };
        assert_eq!(d.push(&tok, 0xE2), "");
        assert_eq!(d.push(&tok, 0x82), "");
        assert_eq!(d.push(&tok, 0xAC), "€");
        assert_eq!(d.flush(&tok), "");
    }

    #[tokio::test]
    async fn chat_stops_before_post_stop_tool_call() {
        let _d = crate::DialectGuard::set(crate::parse::Dialect::Qwen);
        let (st, cancelled, h) = served(b"aSTOP<tool_call><function=f>x</function></tool_call>".to_vec(), false);
        let v = body(chat(State(st), Json(json!({"messages": [{"role": "user", "content": "a"}], "stop": ["STOP"]}))).await).await;
        assert_eq!(v["choices"][0]["finish_reason"], "stop");
        assert_eq!(v["choices"][0]["message"]["content"], "a");
        assert!(v["choices"][0]["message"].get("tool_calls").is_none());
        assert_eq!(v["usage"]["completion_tokens"], 5); // "aSTOP": no post-stop tokens counted
        h.join().unwrap();
        assert!(cancelled.load(Ordering::SeqCst), "worker kept generating after the stop matched");
    }

    #[tokio::test]
    async fn completion_logprobs_offsets_follow_recorded_entries() {
        let _d = crate::DialectGuard::set(crate::parse::Dialect::Qwen);
        let (st, _, h) = served(b"abcd".to_vec(), false);
        let v = body(completions(State(st), Json(json!({"prompt": "a", "max_tokens": 4, "logprobs": 1}))).await).await;
        assert_eq!(v["choices"][0]["finish_reason"], "length");
        assert_eq!(v["choices"][0]["logprobs"]["tokens"].as_array().unwrap().len(), 4);
        assert_eq!(v["choices"][0]["logprobs"]["text_offset"].as_array().unwrap().len(), 4);
        h.join().unwrap();
        let (st, _, h) = served(b"abc".to_vec(), true);
        let v = body(completions(State(st), Json(json!({"prompt": "a", "max_tokens": 10, "logprobs": 1}))).await).await;
        assert_eq!(v["choices"][0]["finish_reason"], "stop");
        assert_eq!(v["choices"][0]["logprobs"]["tokens"].as_array().unwrap().len(), 4); // 3 + EOS
        assert_eq!(v["choices"][0]["logprobs"]["text_offset"].as_array().unwrap().len(), 4);
        h.join().unwrap();
    }

    #[tokio::test]
    async fn stream_emits_held_back_suffix_before_finish() {
        let _d = crate::DialectGuard::set(crate::parse::Dialect::Qwen);
        let (st, _, h) = served(vec![0xE2, 0x82], false); // incomplete UTF-8: held back by Detok::push
        let r = chat(State(st), Json(json!({"messages": [{"role": "user", "content": "a"}], "stream": true}))).await;
        let bytes = axum::body::to_bytes(r.into_body(), usize::MAX).await.unwrap();
        let s = String::from_utf8_lossy(&bytes).to_string();
        let tail = s.find("\"content\":\"\u{FFFD}\"").unwrap_or_else(|| panic!("no flushed tail: {s}"));
        let fin = s.find("\"finish_reason\":\"stop\"").unwrap();
        assert!(tail < fin, "{s}");
        h.join().unwrap();
    }
}


/// BESPOKE_DEC_TIMING=1 (Strata's STRATA_DECODE_TIMING line): where a request's sampled speculative decode windows spend
/// their time — drafting, the verify step (graph + logits), sampling the rows, the engine's accept (commit + cache
/// update), other — with rows and kept tokens per window; printed when the request's loop ends.
#[derive(Default)]
struct DecTiming {
    w: u64,
    rows: u64,
    kept: u64,
    s: [f64; 5],
    /// per window rows T: [windows, draft s, verify s, total s, kept]
    by_t: [[f64; 5]; 9],
    cur_t: usize,
    /// per window rows T: (window s, verify s) samples, for medians (the first windows after a prefill run on a cold
    /// expert cache and skew the means)
    samples: [Vec<(f64, f64)>; 9],
    cur_v: f64,
    /// BESPOKE_AB: per arm, per window rows T, window seconds (medians per arm)
    ab: [[Vec<f64>; 9]; 8],
    cur_arm: usize,
    /// BESPOKE_AB per arm: [windows, rows, kept tokens, seconds]
    ab_sum: [[f64; 4]; 8],
    cur_rows: usize,
    /// every window in order: (rows, draft s, verify s, total s, kept) for BESPOKE_DEC_TIMING_DUMP
    seq: Vec<(usize, f64, f64, f64, usize)>,
    cur_d: f64,
    /// the request's prompt length, arm and seed: the dump line's key
    req: (usize, i32, u64),
}

impl DecTiming {
    fn add(&mut self, v: &[f64; 2], rows: usize) {
        self.w += 1;
        self.rows += rows as u64;
        self.s[0] += v[0];
        self.s[1] += v[1];
        self.cur_t = rows.min(8);
        self.cur_rows = rows;
        let b = &mut self.by_t[self.cur_t];
        b[0] += 1.0;
        b[1] += v[0];
        b[2] += v[1];
        self.cur_v = v[1];
        self.cur_d = v[0];
    }
    fn add_tail(&mut self, sample: f64, accept: f64, kept: usize, total: f64) {
        self.kept += kept as u64;
        self.s[2] += sample;
        self.s[3] += accept;
        self.s[4] += total;
        let b = &mut self.by_t[self.cur_t];
        b[3] += total;
        b[4] += kept as f64;
        self.samples[self.cur_t].push((total, self.cur_v));
        self.seq.push((self.cur_rows, self.cur_d, self.cur_v, total, kept));
        self.ab[self.cur_arm][self.cur_t].push(total);
        let a = &mut self.ab_sum[self.cur_arm];
        a[0] += 1.0;
        a[1] += self.cur_rows as f64;
        a[2] += kept as f64;
        a[3] += total;
    }
}

impl Drop for DecTiming {
    fn drop(&mut self) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if self.w == 0 || !*ON.get_or_init(|| std::env::var("BESPOKE_DEC_TIMING").is_ok()) {
            return;
        }
        let w = self.w as f64;
        let ms = |x: f64| x * 1e3 / w;
        let other = self.s[4] - self.s[0] - self.s[1] - self.s[2] - self.s[3];
        eprintln!("[decode timing] {} windows, avg T {:.2}, {:.2} tokens/window, {:.2} ms/window = draft {:.2} + verify {:.2} + sample {:.2} \
                   + accept {:.2} + other {:.2}", self.w, self.rows as f64 / w, self.kept as f64 / w, ms(self.s[4]), ms(self.s[0]), ms(self.s[1]),
                  ms(self.s[2]), ms(self.s[3]), ms(other));
        let mut line = String::new();
        for (t, b) in self.by_t.iter().enumerate() {
            if b[0] > 0.0 {
                line += &format!(" T{t}(n={}): window {:.2} = draft {:.2} + verify {:.2}, {:.2} tokens;", b[0] as u64, b[3] * 1e3 / b[0],
                                 b[1] * 1e3 / b[0], b[2] * 1e3 / b[0], b[4] / b[0]);
            }
        }
        eprintln!("[decode timing] per window width (ms):{line}");
        let mut med = String::new();
        for (t, v) in self.samples.iter_mut().enumerate() {
            if v.is_empty() {
                continue;
            }
            let mut w: Vec<f64> = v.iter().map(|x| x.0).collect();
            let mut vf: Vec<f64> = v.iter().map(|x| x.1).collect();
            w.sort_by(|a, b| a.total_cmp(b));
            vf.sort_by(|a, b| a.total_cmp(b));
            med += &format!(" T{t}: window {:.2}, verify {:.2};", w[w.len() / 2] * 1e3, vf[vf.len() / 2] * 1e3);
        }
        eprintln!("[decode timing] per window width, medians (ms):{med}");
        // BESPOKE_DEC_TIMING_DUMP=path: one request per line, appended: {"plen", "arm" (-1: none), "seed", "w": every window
        // as [rows, draft ms, verify ms, total ms, kept]}
        if let Ok(p) = std::env::var("BESPOKE_DEC_TIMING_DUMP") {
            use std::io::Write;
            let l: Vec<String> = self.seq.iter().map(|x| format!("[{},{:.3},{:.3},{:.3},{}]", x.0, x.1 * 1e3, x.2 * 1e3, x.3 * 1e3, x.4)).collect();
            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&p) {
                let _ = writeln!(f, "{{\"plen\": {}, \"arm\": {}, \"seed\": {}, \"w\": [{}]}}", self.req.0, self.req.1, self.req.2, l.join(","));
            }
        }
        if std::env::var("BESPOKE_AB").is_ok() {
            let mut ab = String::new();
            for t in 1..9 {
                let m = |v: &Vec<f64>| -> Option<f64> {
                    let mut w = v.clone();
                    w.sort_by(|a, b| a.total_cmp(b));
                    (!w.is_empty()).then(|| w[w.len() / 2] * 1e3)
                };
                if let (Some(a), Some(b)) = (m(&self.ab[0][t]), m(&self.ab[1][t])) {
                    ab += &format!(" T{t}: arm0 {a:.2} (n={}) arm1 {b:.2} (n={}) {:+.1} %;", self.ab[0][t].len(), self.ab[1][t].len(), (b / a - 1.0) * 100.0);
                }
            }
            let tot = |k: usize| -> (f64, usize) { let v: Vec<f64> = self.ab[k].iter().flatten().copied().collect(); (v.iter().sum::<f64>(), v.len()) };
            let (a, b) = (tot(0), tot(1));
            eprintln!("[decode timing] A/B window medians (ms):{ab} mean window arm0 {:.2} arm1 {:.2}", a.0 * 1e3 / a.1.max(1) as f64, b.0 * 1e3 / b.1.max(1) as f64);
            let arm = |k: usize| -> String {
                let x = &self.ab_sum[k];
                let w = x[0].max(1.0);
                format!("arm{k}: {} windows, {:.2} tokens / window, {:.2} drafts / window, accept {:.3}, {:.2} ms / window, {:.3} ms / token",
                        x[0], x[2] / w, (x[1] - x[0]) / w, (x[2] - x[0]) / (x[1] - x[0]).max(1.0), x[3] * 1e3 / w, x[3] * 1e3 / x[2].max(1.0))
            };
            let n = bespoke_cpu::ab_n().clamp(2, 8);
            let names = bespoke_cpu::ab_names();
            let all: Vec<String> = (0..n).map(|k| {
                let a = arm(k);
                match (bespoke_cpu::ab_arms().is_some(), names.get(k)) {
                    (true, Some(nm)) => a.replacen(&format!("arm{k}:"), &format!("arm{k} {nm}:"), 1),
                    _ => a,
                }
            }).collect();
            eprintln!("[decode timing] A/B per arm: {}", all.join(" | "));
            if bespoke_cpu::ab_arms().is_some() {
                // per window width, each arm's median window vs arm 0's (the cost curves of calibration §5b)
                for t in 1..9 {
                    let m = |v: &Vec<f64>| -> Option<(f64, usize)> {
                        let mut w = v.clone();
                        w.sort_by(|a, b| a.total_cmp(b));
                        (!w.is_empty()).then(|| (w[w.len() / 2] * 1e3, w.len()))
                    };
                    let row: Vec<String> = (0..n).filter_map(|k| m(&self.ab[k][t]).map(|(v, c)| format!("arm{k} {v:.2} (n={c})"))).collect();
                    if !row.is_empty() {
                        eprintln!("[decode timing] A/B T{t} window medians (ms): {}", row.join(", "));
                    }
                }
            }
        }
    }
}
