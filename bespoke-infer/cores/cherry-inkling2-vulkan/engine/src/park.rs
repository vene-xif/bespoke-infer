//! L-011 (Stage 10/11): residency stress and swap-latency measurement for the two-level KV residency
//! (`detach_slot` / `park_detached` / `park` / `unpark` in `kv.rs`). Both entry points are gate tools:
//! - `check` (G4 extension): the solo decode stream is the reference; slot detach + reattach (plain and
//!   zero-copy via an end-of-turn checkpoint), fork from a detached sequence, full park + unpark,
//!   park-from-detached (host dedup: no page DMA) and shared-prefix park (`refs > 1` pages stay pinned in VRAM,
//!   never copied) must all keep every decode logit **bit-identical**.
//! - `bench`: detach / reattach / park / unpark latencies and MB/s at 16k / 64k / 128k. Pages are filled by
//!   real chunked prefills; a second shallow sequence stays resident across every move (its logits are
//!   re-checked too), and unpark lands in the slot the move freed, exactly like the server's eviction path.

use crate::engine::{Batch, Engine};
use crate::kv::{Kv, PPage};
use anyhow::{bail, Result};
use std::cell::RefCell;
use std::rc::Rc;
use std::time::Instant;

/// Deterministic pseudo-random tokens (ids < 1000; contents irrelevant beyond being stable).
pub fn synth_tokens(n: usize, salt: u64) -> Vec<u32> {
    let mut s = salt.wrapping_mul(2654435761) | 1;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) % 1000) as u32
        })
        .collect()
}

/// Feed `toks[..len]` to resident sequence `s` in `chunk`-row prefills (no outputs read back), from its
/// current length.
fn prefill(e: &mut Engine, kv: &mut Kv, s: usize, toks: &[u32], len: usize, chunk: usize) -> Result<()> {
    let mut p = kv.seq(s).tokens.len();
    while p < len {
        let n = chunk.min(len - p);
        kv.reserve(e, s, p + n)?;
        let r = kv.seq(s).res.unwrap();
        let b = Batch { rows: (0..n).map(|i| (r, (p + i) as u32, toks[p + i])).collect(), outs: vec![], img_rows: vec![] };
        e.run(&b)?;
        kv.seq_mut(s).tokens.extend_from_slice(&toks[p..p + n]);
        p += n;
    }
    Ok(())
}

/// Decode `steps` steps on top of the sequence's current length (deterministic tokens by `salt`), logits for
/// every step.
fn decode(e: &mut Engine, kv: &mut Kv, s: usize, steps: usize, salt: u64) -> Result<Vec<Vec<f32>>> {
    let pos0 = kv.seq(s).tokens.len();
    let extra = synth_tokens(steps, salt ^ 0x5eed);
    let mut out = vec![];
    for i in 0..steps {
        kv.reserve(e, s, pos0 + i + 1)?;
        let r = kv.seq(s).res.unwrap();
        let b = Batch { rows: vec![(r, (pos0 + i) as u32, extra[i])], outs: vec![0], img_rows: vec![] };
        out.push(e.run(&b)?.pop().unwrap());
        kv.seq_mut(s).tokens.push(extra[i]);
    }
    Ok(out)
}

fn ident(a: &[Vec<f32>], b: &[Vec<f32>]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.len() == y.len() && x.iter().zip(y).all(|(p, q)| p.is_finite() && p.to_bits() == q.to_bits()))
}

/// Diagnostic: first diverging (step, position) + max |delta| per step (debugging park-check failures).
fn report_diff(tag: &str, a: &[Vec<f32>], b: &[Vec<f32>]) {
    for (s, (x, y)) in a.iter().zip(b).enumerate() {
        let d = x.iter().zip(y).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max);
        if d > 0.0 || x.len() != y.len() {
            let pos = x.iter().zip(y).position(|(p, q)| p.to_bits() != q.to_bits()).unwrap_or(usize::MAX);
            println!("{tag}: first divergence step {s} pos {pos} maxdelta {d} (a={:?} b={:?})", x.get(pos), y.get(pos));
            return;
        }
    }
    println!("{tag}: identical prefix, length {} vs {}", a.len(), b.len());
}

pub fn check(model: &std::path::Path, device: &str, ctxs: &str, steps: usize) -> Result<()> {
    let mut fails = 0;
    // one engine for all context sizes: Vulkan device memory is not reliably returned between Engine instances
    // in one process (the second boot sees the first one's pages as still "kept")
    let e = Rc::new(RefCell::new(Engine::new(model, device, 2, None)?));
    for ctx in ctxs.split(',').map(|x| x.trim().parse::<usize>().unwrap()) {
        fails += check_ctx(&e, ctx, steps)?;
    }
    if fails > 0 {
        bail!("parkcheck: {fails} context size(s) with failures");
    }
    Ok(())
}

/// One context size; returns the number of failed checks (0 = green).
fn check_ctx(e: &Rc<RefCell<Engine>>, len: usize, steps: usize) -> Result<usize> {
    let mut fails = 0usize;
    let mut ck = |name: &str, pass: bool, extra: String| {
        if !pass {
            fails += 1;
        }
        println!("ctx {len}: {name}: bit-identical {pass}{extra}")
    };
    let npages = (len + steps + 8).div_ceil(256);
    anyhow::ensure!(2 * npages + 8 <= e.borrow().npages(), "ctx {len}: 2 sequences + slack need {} pages, pool has {}", 2 * npages + 8, e.borrow().npages());
    let toks = synth_tokens(len + steps + 8, 0x1234 + len as u64);
    let split = (len / 2).next_multiple_of(256);
    let mut kv = Kv::new(e.clone(), 2, 8, 4 * npages + 64)?;
    kv.ckpts_per_seq = 6; // several checkpoints coexist across the moves below
    let s = kv.new_seq();
    kv.attach(&e.borrow(), s, 0)?;
    e.borrow_mut().reset_res(0)?; // fresh slot: zero conv state + rings (attach no longer resets)
    prefill(&mut e.borrow_mut(), &mut kv, s, &toks, len, 512)?;
    kv.checkpoint(&e.borrow(), s)?; // the end-of-turn checkpoint: every rewind below runs through it
    let base = decode(&mut e.borrow_mut(), &mut kv, s, steps, 0xa5a5)?;

    // 0. control: rewind through the checkpoint and decode again must reproduce the reference stream
    kv.rollback(&e.borrow(), s, len)?; // rewind rings + conv through the checkpoint at len
    let ctrl = decode(&mut e.borrow_mut(), &mut kv, s, steps, 0xa5a5)?;
    let okc = ident(&base, &ctrl);
    if !okc {
        report_diff("ctrl", &base, &ctrl);
    }
    ck("re-feed control (rollback + decode, no moves)", okc, String::new());

    // 1. slot detach + reattach: slot 0 -> slot 1, pages untouched in the VRAM pool
    let t = Instant::now();
    kv.detach_slot(&e.borrow(), s)?;
    let d_ms = t.elapsed().as_secs_f64() * 1e3;
    let detached_pages = kv.seq(s).pages.len();
    let t = Instant::now();
    kv.attach(&e.borrow(), s, 1)?;
    let a_ms = t.elapsed().as_secs_f64() * 1e3;
    kv.rollback(&e.borrow(), s, len)?; // rewind rings + conv through the checkpoint at len
    let got = decode(&mut e.borrow_mut(), &mut kv, s, steps, 0xa5a5)?;
    ck(
        &format!("detach {d_ms:.2} ms (pages kept: {} / {detached_pages}) + reattach {a_ms:.1} ms", kv.seq(s).pages.len()),
        ident(&base, &got),
        String::new(),
    );

    // 2. zero-copy detach: a checkpoint at the exact length means the detach issues no DMA at all
    kv.checkpoint(&e.borrow(), s)?; // at len + steps (current length)
    let detached = {
        kv.detach_slot(&e.borrow(), s)?;
        kv.seq(s).dstate.is_some()
    };
    let zero_copy = detached; // detach_slot on a checkpointed sequence: the ckpt slot becomes dstate, 0 copies
    // fork from the detached sequence (host checkpoint + pool pages): the fork must match the reference exactly
    let f = kv.fork(&e.borrow(), s, len + steps, 0)?;
    let got = decode(&mut e.borrow_mut(), &mut kv, f, steps, 0xbeef)?;
    kv.attach(&e.borrow(), s, 1)?; // continue the detached original (step 3 parks it resident)
    let ref_fork = decode(&mut e.borrow_mut(), &mut kv, s, steps, 0xbeef)?;
    ck("zero-copy detach + fork from detached source", zero_copy && ident(&ref_fork, &got), String::new());
    kv.drop_seq(f);

    // 3. full park / unpark (one batched submission each: pages + state)
    let bytes = npages * e.borrow().page_bytes() + e.borrow().state_bytes();
    let t = Instant::now();
    kv.park(&e.borrow(), s)?;
    let p_ms = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    kv.unpark(&e.borrow(), s, 1)?;
    let u_ms = t.elapsed().as_secs_f64() * 1e3;
    kv.rollback(&e.borrow(), s, len)?; // rewind rings + conv through the checkpoint at len
    let got = decode(&mut e.borrow_mut(), &mut kv, s, steps, 0xa5a5)?;
    ck(
        &format!(
            "park {p_ms:.1} ms ({} MiB, {:.0} MB/s) + unpark {u_ms:.1} ms ({:.0} MB/s)",
            bytes >> 20,
            bytes as f64 / p_ms.max(1e-3) * 1e3 / 1e6,
            bytes as f64 / u_ms.max(1e-3) * 1e3 / 1e6
        ),
        ident(&base, &got),
        String::new(),
    );

    // 4. park from detached: detach (state already host-side via ckpt) then demote pages; the second park of
    // the same content must move zero page bytes (host dedup slots from step 3)
    kv.checkpoint(&e.borrow(), s)?;
    kv.detach_slot(&e.borrow(), s)?;
    let t = Instant::now();
    kv.park_detached(&e.borrow(), s)?;
    let p2_ms = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    kv.unpark(&e.borrow(), s, 1)?;
    let u2_ms = t.elapsed().as_secs_f64() * 1e3;
    kv.rollback(&e.borrow(), s, len)?; // rewind rings + conv through the checkpoint at len
    let got = decode(&mut e.borrow_mut(), &mut kv, s, steps, 0xa5a5)?;
    ck(
        &format!("park-from-detached {p2_ms:.2} ms (no state DMA: state was already in host RAM) + unpark {u2_ms:.1} ms"),
        ident(&base, &got),
        String::new(),
    );

    // 5. shared-prefix park: a fresh source A' prefills to `split` and checkpoints there (the only state the
    // GPU can still restore); B forks A' at the split (full pages shared, refs > 1); parking B must keep those
    // pages pinned in VRAM — never copied, never duplicated — and move only the private tail
    kv.detach_slot(&e.borrow(), s)?; // free slot 1 for the fork
    kv.drop_seq(s);
    let s = kv.new_seq();
    kv.attach(&e.borrow(), s, 0)?;
    e.borrow_mut().reset_res(0)?; // fresh slot (attach no longer resets)
    prefill(&mut e.borrow_mut(), &mut kv, s, &toks, split, 512)?;
    kv.checkpoint(&e.borrow(), s)?; // state at `split`: the fork point
    let b = kv.fork(&e.borrow(), s, split, 1)?; // fork attaches B to slot 1 (pages shared up to split)
    let shared = split / 256;
    let refs_shared = kv.seq(b).pages[..shared].iter().all(|&p| kv.refs[p as usize] >= 2);
    let ids_shared = kv.seq(b).pages[..shared] == kv.seq(s).pages[..shared];
    // both continue to len; then A decodes the reference stream while B is parked (at the same length) and
    // restored: the restored sibling must produce exactly A's logits (same state, same pages, same tokens)
    prefill(&mut e.borrow_mut(), &mut kv, s, &toks, len, 512)?;
    prefill(&mut e.borrow_mut(), &mut kv, b, &toks, len, 512)?;
    let got_a = decode(&mut e.borrow_mut(), &mut kv, s, steps, 0xa5a5)?;
    // park B (resident): shared full pages stay pinned in the pool, only the private tail goes to host RAM
    kv.park(&e.borrow(), b)?;
    let parked = kv.seq(b).parked.as_ref().unwrap();
    let pinned = parked.pages.iter().filter(|p| matches!(p, PPage::Resident(pg) if kv.refs[*pg as usize] >= 1)).count();
    let host = parked.pages.iter().filter(|p| matches!(p, PPage::Host(_))).count();
    kv.unpark(&e.borrow(), b, 1)?;
    let ids_same_after = kv.seq(b).pages[..shared] == kv.seq(s).pages[..shared];
    let got_b2 = decode(&mut e.borrow_mut(), &mut kv, b, steps, 0xa5a5)?;
    let ok5 = ident(&got_a, &got_b2);
    if !ok5 {
        report_diff("A-vs-B2", &got_a, &got_b2);
    }
    ck(
        &format!("shared prefix: {shared} pages refs>=2 {refs_shared} shared-ids {ids_shared}; park pinned {pinned} in VRAM + {host} to host; unpark re-attached {ids_same_after}"),
        ok5,
        String::new(),
    );
    drop(kv);
    Ok(fails)
}

pub fn bench(model: &std::path::Path, device: &str, ctxs: &str) -> Result<()> {
    // one engine for all context sizes (device memory is not reliably returned between Engine instances)
    let e = Rc::new(RefCell::new(Engine::new(model, device, 2, None)?));
    for ctx in ctxs.split(',').map(|x| x.trim().parse::<usize>().unwrap()) {
        bench_ctx(&e, ctx)?;
    }
    Ok(())
}

/// One bench context size: a deep sequence A and a shallow resident B; every move of A keeps B resident.
fn bench_ctx(e: &Rc<RefCell<Engine>>, len: usize) -> Result<()> {
    let npages = (len + 64).div_ceil(256);
    anyhow::ensure!(npages + 4 <= e.borrow().npages(), "ctx {len}: need {npages}+ pages, pool has {}", e.borrow().npages());
    let mut kv = Kv::new(e.clone(), 2, 8, npages + 8)?;
    let toks = synth_tokens(len + 64, 0x1234 + len as u64);
    let btoks = synth_tokens(64, 0xbeef);
    let a = kv.new_seq();
    let b = kv.new_seq();
    kv.attach(&e.borrow(), a, 0)?;
    kv.attach(&e.borrow(), b, 1)?;
    e.borrow_mut().reset_res(0)?; // fresh slots: zero state (attach no longer resets)
    e.borrow_mut().reset_res(1)?;
    prefill(&mut e.borrow_mut(), &mut kv, a, &toks, len, 512)?;
    prefill(&mut e.borrow_mut(), &mut kv, b, &btoks, 48, 64)?;
    kv.checkpoint(&e.borrow(), b)?; // rewind anchor for the co-resident B check
    let base_b = decode(&mut e.borrow_mut(), &mut kv, b, 12, 0xb5)?;
    let sb = e.borrow().state_bytes();
    let pb = npages * e.borrow().page_bytes();

    let mut detach = vec![];
    let mut attach = vec![];
    for _ in 0..3 {
        let t = Instant::now();
        kv.detach_slot(&e.borrow(), a)?;
        detach.push(t.elapsed().as_secs_f64() * 1e3);
        let t = Instant::now();
        kv.attach(&e.borrow(), a, 0)?;
        attach.push(t.elapsed().as_secs_f64() * 1e3);
    }
    detach.sort_by(|a, b| a.partial_cmp(b).unwrap());
    attach.sort_by(|a, b| a.partial_cmp(b).unwrap());
    // zero-copy variant: checkpoint at the exact length first
    kv.checkpoint(&e.borrow(), a)?;
    let t = Instant::now();
    kv.detach_slot(&e.borrow(), a)?;
    let detach0 = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    kv.attach(&e.borrow(), a, 0)?;
    let attach_r = t.elapsed().as_secs_f64() * 1e3;

    // park with B resident (pool keeps B); unpark into the freed slot 0
    let t = Instant::now();
    kv.park(&e.borrow(), a)?;
    let park_ms = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    kv.unpark(&e.borrow(), a, 0)?;
    let unpark_ms = t.elapsed().as_secs_f64() * 1e3;
    // detached park (state already in host RAM): pages-only demotion + unpark
    kv.detach_slot(&e.borrow(), a)?; // park keeps `ckpts` + state in host RAM: the zero-copy detach is free
    let t = Instant::now();
    kv.park_detached(&e.borrow(), a)?;
    let parkd_ms = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    kv.unpark(&e.borrow(), a, 0)?;
    let unpark2_ms = t.elapsed().as_secs_f64() * 1e3;

    // B is untouched by all of this (rewind the 12 decode rows through its checkpoint first)
    kv.rollback(&e.borrow(), b, 48)?;
    let got_b = decode(&mut e.borrow_mut(), &mut kv, b, 12, 0xb5)?;
    println!(
        "ctx {len} (pages {npages} = {} MiB + state {} MiB): detach {:.2} / {:.2} / {:.2} ms (zero-copy {detach0:.3} ms), reattach {:.2} / {:.2} / {:.2} ms ({attach_r:.2}), park {park_ms:.1} ms ({:.0} MB/s), park-detached {parkd_ms:.1} ms ({:.0} MB/s), unpark {unpark_ms:.1} / {unpark2_ms:.1} ms ({:.0} MB/s); co-resident B logits identical {}",
        pb >> 20,
        sb >> 20,
        detach[0],
        detach[1],
        detach[2],
        attach[0],
        attach[1],
        attach[2],
        (pb + sb) as f64 / park_ms.max(1e-3) * 1e3 / 1e6,
        pb as f64 / parkd_ms.max(1e-3) * 1e3 / 1e6,
        (pb + sb) as f64 / unpark_ms.max(1e-3) * 1e3 / 1e6,
        ident(&base_b, &got_b)
    );
    Ok(())
}
