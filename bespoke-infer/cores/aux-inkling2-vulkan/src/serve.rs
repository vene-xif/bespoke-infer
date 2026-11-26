//! Multi-sequence serving worker (SPEC D4-D7, D9): consumes `sdk/serve` jobs from concurrent HTTP requests and runs
//! up to `nres` of them at once. Each tick forms at most two microbatches (decode rows first, prefill chunks in the
//! remaining budget) that run interleaved across the two cards. Conversations keep their KV between requests:
//! a new prompt reuses the longest cached prefix (rolling back to a checkpoint when it diverges), idle sequences
//! are parked in host memory when resident slots or pool pages run out.

use anyhow::Result;
use bespoke_aux_inkling2::engine::{Batch, Engine, NMAX, NOUT};
use bespoke_aux_inkling2::kv::Kv;
use bespoke_serve::server::{Job, JobStats};
use std::collections::VecDeque;
use std::sync::mpsc::Receiver;
use std::time::Instant;

struct Active {
    job: Job,
    seq: usize,
    /// prompt tokens whose K/V are cached
    fed: usize,
    reused: usize,
    generated: Vec<u32>,
    /// sampled token to feed next (decode phase)
    pending: Option<u32>,
    t0: Instant,
    t1: Option<Instant>,
    done: bool,
}

/// chunks of one prompt per run_many call when nobody is decoding
const PF_CHUNKS: usize = 4;

pub struct Opts {
    pub nres: usize,
    /// prefill rows per tick while other sequences decode (bounds their latency)
    pub prefill_with_decode: usize,
    /// sequences kept (resident + parked + idle) before the least recently used is dropped
    pub max_seqs: usize,
}

fn lcp(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// Work for one sequence in a tick: tokens to feed from position `pos`, logits wanted for the last row.
struct Work {
    act: usize,
    pos: usize,
    toks: Vec<u32>,
    want: bool,
}

/// Compile pipelines, tune shapes and record the replayed command buffers of every row bucket the scheduler uses
/// (prefill chunks, decode microbatches of 1-8 rows, one and two microbatches) before the first request.
pub fn warmup(e: &mut Engine, kv: &mut Kv) -> Result<()> {
    let t0 = Instant::now();
    let seqs: Vec<usize> = (0..2).map(|_| kv.new_seq()).collect();
    for (i, &s) in seqs.iter().enumerate() {
        kv.attach(e, s, i)?;
        kv.reserve(e, s, NMAX + 8)?;
    }
    let mk = |res: usize, p0: usize, n: usize, outs: usize| Batch {
        rows: (0..n).map(|i| (res, (p0 + i) as u32, 1000 + i as u32)).collect(),
        outs: (n - outs..n).collect(),
    };
    // prefill buckets (one and two microbatches), then decode buckets
    let trace = std::env::var("AUX_TRACE").is_ok();
    for &n in &[1024usize, 512, 256, 128, 64, 32, 16] {
        if trace {
            eprintln!("[warmup] prefill {n} x1");
        }
        e.run(&mk(0, 0, n, 1))?;
        if trace {
            eprintln!("[warmup] prefill {n} x2");
        }
        e.run_many(&[mk(0, 0, n, 1), mk(1, 0, n, 1)])?;
    }
    for &n in &[1usize, 2, 4, 8] {
        e.run(&mk(0, 0, n, n))?;
        e.run_many(&[mk(0, 0, n, n), mk(1, 0, n, n)])?;
    }
    for s in seqs {
        kv.drop_seq(s);
    }
    eprintln!("[serve] warmup {:.1}s", t0.elapsed().as_secs_f64());
    Ok(())
}

pub fn worker(mut e: Engine, mut kv: Kv, jobs: Receiver<Job>, o: Opts) -> Result<()> {
    let mut queue: VecDeque<Job> = VecDeque::new();
    let mut active: Vec<Active> = vec![];
    loop {
        // admission
        if active.is_empty() && queue.is_empty() {
            match jobs.recv() {
                Ok(j) => queue.push_back(j),
                Err(_) => return Ok(()),
            }
        }
        while let Ok(j) = jobs.try_recv() {
            queue.push_back(j);
        }
        while active.len() < o.nres {
            let Some(job) = queue.pop_front() else { break };
            match admit(&mut e, &mut kv, &o, job) {
                Ok(a) => active.push(a),
                Err((job, err)) => {
                    eprintln!("[serve] admission failed: {err:#}");
                    let _ = job.out.send(Err(format!("{err:#}")));
                }
            }
        }
        // client went away: stop those
        for a in active.iter_mut() {
            if a.job.out.is_closed() {
                a.done = true;
            }
        }
        finish_done(&mut kv, &mut active);
        if active.is_empty() {
            continue;
        }

        // plan the tick
        let decoding = active.iter().filter(|a| a.pending.is_some()).count();
        let pf_cap = if decoding > 0 { o.prefill_with_decode } else { NMAX };
        let mut works: Vec<Work> = vec![];
        let mut rows = 0usize;
        for (i, a) in active.iter().enumerate() {
            if let Some(t) = a.pending {
                works.push(Work { act: i, pos: kv.seq(a.seq).tokens.len(), toks: vec![t], want: true });
                rows += 1;
            }
        }
        // prefill: one chunk per sequence, the longest-waiting first; with nobody decoding, a long prompt takes up to
        // PF_CHUNKS consecutive chunks (consecutive batches, pipelined across the cards by run_many without draining)
        let max_chunks = if pf_cap < NMAX { 1 } else { PF_CHUNKS };
        let mut budget = (PF_CHUNKS * NMAX).saturating_sub(rows).min(pf_cap * PF_CHUNKS);
        for (i, a) in active.iter().enumerate() {
            if a.pending.is_some() || a.fed >= a.job.prompt.len() || budget == 0 {
                continue;
            }
            let mut pos = a.fed;
            let end = a.job.prompt.len();
            for _ in 0..max_chunks {
                if pos >= end || budget == 0 {
                    break;
                }
                let mut n = (end - pos).min(pf_cap).min(budget).min(NMAX);
                // end chunks at checkpoint positions (turn starts) so the state there can be saved
                let mut at_ck = false;
                for c in [a.job.prev_turn_start, a.job.turn_start].into_iter().flatten() {
                    if c > pos && c <= pos + n {
                        n = c - pos;
                        at_ck = true;
                    }
                }
                let want = pos + n == end;
                works.push(Work { act: i, pos, toks: a.job.prompt[pos..pos + n].to_vec(), want });
                budget -= n;
                pos += n;
                // the checkpoint is saved after the call: no later chunk of this sequence in it
                if at_ck {
                    break;
                }
            }
        }
        if works.is_empty() {
            continue;
        }
        // pages for all new positions
        let mut failed: Vec<usize> = vec![];
        for w in &works {
            let s = active[w.act].seq;
            let need = w.pos + w.toks.len();
            if let Err(err) = reserve_or_park(&mut e, &mut kv, &active, s, need) {
                eprintln!("[serve] {err:#}");
                failed.push(w.act);
            }
        }
        if !failed.is_empty() {
            for &i in &failed {
                let _ = active[i].job.out.send(Err("KV cache full".into()));
                active[i].done = true;
            }
            works.retain(|w| !failed.contains(&w.act));
            finish_done(&mut kv, &mut active);
            continue;
        }
        // microbatches of <= NMAX rows: a sequence's chunks go to strictly increasing batches (run_many keeps earlier
        // batches ahead on every segment, so each chunk sees its predecessor's KV / state); single works (decode rows,
        // one-chunk prompts) go to the least-loaded batch with room. Two batches at least, so the cards overlap.
        let nchunks = |act: usize| works.iter().filter(|x| x.act == act).count();
        let mut mbs: Vec<Vec<usize>> = vec![vec![], vec![]];
        let mut load = vec![0usize; 2];
        let mut last: Vec<(usize, usize)> = vec![];   // (act, batch of its latest chunk)
        for (wi, w) in works.iter().enumerate() {
            let n = w.toks.len();
            let lo = last.iter().find(|p| p.0 == w.act).map_or(0, |p| p.1 + 1);
            let fits = |m: &usize| load[*m] + n <= NMAX;
            let m = if nchunks(w.act) > 1 { (lo..mbs.len()).find(fits) } else { (0..mbs.len()).filter(fits).min_by_key(|&m| load[m]) };
            let m = m.unwrap_or_else(|| {
                mbs.push(vec![]);
                load.push(0);
                mbs.len() - 1
            });
            mbs[m].push(wi);
            load[m] += n;
            match last.iter_mut().find(|p| p.0 == w.act) {
                Some(p) => p.1 = m,
                None => last.push((w.act, m)),
            }
        }
        let mbs: Vec<Vec<usize>> = mbs.into_iter().filter(|v| !v.is_empty()).collect();
        let mut batches = vec![];
        let mut outs_map: Vec<Vec<usize>> = vec![];
        for mb in &mbs {
            let mut b = Batch::default();
            let mut om = vec![];
            for &wi in mb {
                let w = &works[wi];
                let res = kv.seq(active[w.act].seq).res.expect("active sequence not resident");
                for (k, &t) in w.toks.iter().enumerate() {
                    b.rows.push((res, (w.pos + k) as u32, t));
                }
                if w.want {
                    b.outs.push(b.rows.len() - 1);
                    om.push(wi);
                }
            }
            debug_assert!(b.outs.len() <= NOUT);
            batches.push(b);
            outs_map.push(om);
        }
        let logits = match e.run_many(&batches) {
            Ok(l) => l,
            Err(err) => {
                eprintln!("[serve] forward failed: {err:#}");
                for a in active.iter_mut() {
                    let _ = a.job.out.send(Err(format!("engine error: {err:#}")));
                    a.done = true;
                }
                finish_done(&mut kv, &mut active);
                return Err(err);
            }
        };
        // the fed tokens are now cached
        for w in &works {
            let a = &mut active[w.act];
            let s = kv.seq_mut(a.seq);
            debug_assert_eq!(s.tokens.len(), w.pos);
            s.tokens.extend_from_slice(&w.toks);
            if a.pending.is_some() && w.toks.len() == 1 && w.want && a.fed >= a.job.prompt.len() {
                a.pending = None;
            } else {
                a.fed = w.pos + w.toks.len();
            }
        }
        // checkpoints at turn starts and at the end of the prompt
        for w in &works {
            let a = &active[w.act];
            let at = w.pos + w.toks.len();
            let is_ck = [a.job.prev_turn_start, a.job.turn_start].contains(&Some(at)) || (at == a.job.prompt.len() && a.generated.is_empty());
            if is_ck {
                let _ = kv.checkpoint(&e, a.seq);
            }
        }
        // sample
        for (m, om) in outs_map.iter().enumerate() {
            for (k, &wi) in om.iter().enumerate() {
                let ai = works[wi].act;
                let mut lg = logits[m][k].clone();
                let a = &mut active[ai];
                if a.t1.is_none() {
                    a.t1 = Some(Instant::now());
                }
                match sample_next(a, &mut lg) {
                    Ok(Some(t)) => a.pending = Some(t),
                    Ok(None) => a.done = true,
                    Err(err) => {
                        let _ = a.job.out.send(Err(format!("{err:#}")));
                        a.done = true;
                    }
                }
            }
        }
        finish_done(&mut kv, &mut active);
    }
}

/// Sample the next token of `a` from `logits`; Some(token) to continue, None when the job is finished.
fn sample_next(a: &mut Active, logits: &mut [f32]) -> Result<Option<u32>> {
    let job = &a.job;
    let mut cons = job.constraint.lock().unwrap();
    if let Some(c) = cons.as_mut() {
        c.mask(logits)?;
    }
    let pos = (job.prompt.len() + a.generated.len()) as u64;
    let tok = bespoke_serve::sampler::sample(logits, &job.params, &a.generated, pos);
    if job.n_probs > 0 {
        job.probs.lock().unwrap().push(bespoke_serve::server::token_logprobs(logits, job.n_probs, tok));
    }
    if job.stop_ids.contains(&tok) {
        return Ok(None);
    }
    if let Some(c) = cons.as_mut() {
        c.commit(tok)?;
    }
    a.generated.push(tok);
    if job.out.send(Ok(tok)).is_err() || a.generated.len() >= job.max_tokens {
        return Ok(None);
    }
    Ok(Some(tok))
}

fn finish_done(kv: &mut Kv, active: &mut Vec<Active>) {
    let mut i = 0;
    while i < active.len() {
        if !active[i].done {
            i += 1;
            continue;
        }
        let a = active.swap_remove(i);
        let t2 = Instant::now();
        let t1 = a.t1.unwrap_or(t2);
        let st = JobStats {
            prompt_tokens: a.job.prompt.len(),
            reused_tokens: a.reused,
            generated: a.generated.len(),
            prompt_ms: (t1 - a.t0).as_secs_f64() * 1e3,
            predicted_ms: (t2 - t1).as_secs_f64() * 1e3,
            draft_n: 0,
            draft_accepted: 0,
        };
        eprintln!(
            "job: prompt {} (reused {}, prefill {:.2}s = {:.1} t/s), generated {} in {:.2}s = {:.1} t/s",
            st.prompt_tokens,
            st.reused_tokens,
            st.prompt_ms / 1e3,
            (st.prompt_tokens - st.reused_tokens) as f64 * 1e3 / st.prompt_ms.max(1e-9),
            st.generated,
            st.predicted_ms / 1e3,
            st.generated as f64 * 1e3 / st.predicted_ms.max(1e-9)
        );
        *a.job.stats.lock().unwrap() = Some(st.clone());
        bespoke_serve::contract::record(&st, a.job.out.is_closed());
        let s = kv.seq_mut(a.seq);
        s.busy = false;
        s.last_used = Instant::now();
    }
}

/// Pick (or create) the sequence for a job, make it resident and roll it back to the reusable prefix.
fn admit(e: &mut Engine, kv: &mut Kv, o: &Opts, job: Job) -> std::result::Result<Active, (Job, anyhow::Error)> {
    let t0 = Instant::now();
    let limit = job.prompt.len().saturating_sub(1);
    // 1. an idle conversation this prompt extends: continue it
    let mut cont: Option<(usize, usize)> = None;
    // 2. a checkpoint (any sequence, busy or not) at a prefix of this prompt: fork from it
    let mut fork: Option<(usize, usize)> = None;
    // 3. an idle sequence sharing a prefix: take it over (rolling back)
    let mut take: Option<(usize, usize)> = None;
    for (i, s) in kv.seqs.iter().enumerate() {
        let Some(s) = s else { continue };
        let l = lcp(&s.tokens, &job.prompt).min(limit);
        if !s.busy && s.parked.is_none() || !s.busy {
            if l == s.tokens.len() && l >= 16 && cont.is_none_or(|(_, bl)| l > bl) {
                cont = Some((i, l));
            }
            if take.is_none_or(|(_, bl)| l > bl) {
                take = Some((i, l));
            }
        }
        if s.parked.is_none() {
            if let Some(c) = s.ckpts.iter().filter(|c| c.pos <= l && c.pos >= 16).max_by_key(|c| c.pos) {
                if fork.is_none_or(|(_, bp)| c.pos > bp) {
                    fork = Some((i, c.pos));
                }
            }
        }
    }
    let fork_better = match (cont, fork) {
        (Some((_, cl)), Some((_, fp))) => fp > cl,
        (None, Some(_)) => true,
        _ => false,
    };
    if fork_better {
        let (src, pos) = fork.unwrap();
        let r = (|| -> Result<usize> {
            let r = match kv.free_res() {
                Some(r) => r,
                None => {
                    let v = lru_idle(kv, |s| s.res.is_some()).ok_or_else(|| anyhow::anyhow!("no free sequence slot"))?;
                    if !kv.park(e, v)? {
                        kv.drop_seq(v);
                    }
                    kv.free_res().ok_or_else(|| anyhow::anyhow!("no free sequence slot"))?
                }
            };
            kv.fork(e, src, pos, r)
        })();
        match r {
            Ok(seq) => {
                kv.seq_mut(seq).busy = true;
                if let Some(p) = &job.progress {
                    p(pos, job.prompt.len());
                }
                eprintln!("[serve] forked {pos} tokens from sequence {src}");
                return Ok(Active { job, seq, fed: pos, reused: pos, generated: vec![], pending: None, t0, t1: None, done: false });
            }
            Err(err) => eprintln!("[serve] fork failed ({err:#}), falling back"),
        }
    }
    let best = cont.or(take);
    let seq = match best {
        Some((i, l)) if l >= 16 => i,
        _ => {
            // a new sequence; drop the least recently used idle ones beyond the cap
            let live = kv.seqs.iter().filter(|s| s.is_some()).count();
            if live >= o.max_seqs {
                if let Some(v) = lru_idle(kv, |_| true) {
                    kv.drop_seq(v);
                }
            }
            kv.new_seq()
        }
    };
    kv.seq_mut(seq).busy = true;
    let r = (|| -> Result<usize> {
        // resident slot
        if kv.seq(seq).res.is_none() {
            let r = match kv.free_res() {
                Some(r) => r,
                None => {
                    let v = lru_idle(kv, |s| s.res.is_some()).ok_or_else(|| anyhow::anyhow!("no free sequence slot"))?;
                    if !kv.park(e, v)? {
                        kv.drop_seq(v);
                    }
                    kv.free_res().ok_or_else(|| anyhow::anyhow!("no free sequence slot"))?
                }
            };
            if kv.seq(seq).parked.is_some() {
                // pages first: park others if the pool is short
                let need = kv.seq(seq).parked.as_ref().unwrap().pages.len();
                while kv.free_pages.len() < need {
                    let Some(v) = lru_idle(kv, |s| s.res.is_some() && !s.pages.is_empty()) else { break };
                    if !kv.park(e, v)? {
                        kv.drop_seq(v);
                    }
                }
                kv.unpark(e, seq, r)?;
            } else {
                kv.attach(e, seq, r)?;
            }
        }
        // reusable prefix
        let l = lcp(&kv.seq(seq).tokens, &job.prompt).min(limit);
        if l < kv.seq(seq).tokens.len() {
            kv.rollback(e, seq, l)
        } else {
            Ok(l)
        }
    })();
    match r {
        Ok(fed) => {
            if let Some(p) = &job.progress {
                p(fed, job.prompt.len());
            }
            Ok(Active { job, seq, fed, reused: fed, generated: vec![], pending: None, t0, t1: None, done: false })
        }
        Err(err) => {
            kv.seq_mut(seq).busy = false;
            Err((job, err))
        }
    }
}

fn lru_idle(kv: &Kv, f: impl Fn(&bespoke_aux_inkling2::kv::Seq) -> bool) -> Option<usize> {
    kv.seqs
        .iter()
        .enumerate()
        .filter_map(|(i, s)| s.as_ref().map(|s| (i, s)))
        .filter(|(_, s)| !s.busy && f(s))
        .min_by_key(|(_, s)| s.last_used)
        .map(|(i, _)| i)
}

/// Reserve pages for sequence `s` up to `need` positions, parking (or dropping) idle sequences when the pool is short.
fn reserve_or_park(e: &mut Engine, kv: &mut Kv, _active: &[Active], s: usize, need: usize) -> Result<()> {
    loop {
        match kv.reserve(e, s, need) {
            Ok(()) => return Ok(()),
            Err(err) => {
                let Some(v) = lru_idle(kv, |x| !x.pages.is_empty()) else { return Err(err) };
                if kv.seq(v).res.is_some() {
                    if !kv.park(e, v)? {
                        kv.drop_seq(v);
                    }
                } else {
                    kv.drop_seq(v);
                }
            }
        }
    }
}
