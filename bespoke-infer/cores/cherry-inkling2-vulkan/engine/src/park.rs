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

/// Hybrid-cache overhaul parity (`selftest --filter ckpt`): `Short` (conv-only) and `Full` (trimmed-state)
/// checkpoints coexist on one resident sequence; the cheap rewind must win while eligible, fall away exactly
/// past its slack (same positions then restored through the `Full`), and a detach (zero-copy through the
/// end-of-turn checkpoint) + attach into **another** slot must stay bit-identical too. Env-driven modes
/// (`--qsa`, `--ram-kv`, dense) all have to pass: the test just asserts bit-exactness of every re-feed.
pub fn check_ckpt(model: &std::path::Path, device: &str) -> Result<()> {
    let e = Rc::new(RefCell::new(Engine::new(model, device, 2, None)?));
    let mut fails = 0usize;
    let mut ck = |name: &str, pass: bool, extra: String| {
        if !pass {
            fails += 1;
        }
        println!("ckpt: {name}: bit-identical {pass}{extra}")
    };
    let slack = e.borrow().ring_slack(); // RING - window (1056): the Short rewind ceiling
    let a1 = 2800usize;
    let npages = (a1 + 2 * slack + 2200).div_ceil(256);
    anyhow::ensure!(npages + 8 <= e.borrow().npages(), "pool too small for the ckpt test (need {npages})");
    let toks = synth_tokens(a1, 0xc0cafe);
    let mut kv = Kv::new(e.clone(), 2, 8, 64)?;
    kv.ckpts_per_seq = 6;
    kv.short_per_seq = 8;
    let s = kv.new_seq();
    kv.attach(&e.borrow(), s, 0)?;
    e.borrow_mut().reset_res(0)?; // fresh slot: zero conv state + rings
    prefill(&mut e.borrow_mut(), &mut kv, s, &toks, a1, 512)?;
    kv.checkpoint_short(&e.borrow(), s)?; // S1 at a1 (no Full exists yet)
    anyhow::ensure!(kv.seq(s).ckpts.iter().any(|c| c.pos == a1 && !c.kind.is_full()), "S1 missing");

    // 1. cheap rewind well inside the slack: Short path, re-feed must match
    let d1 = 100usize;
    let base = decode(&mut e.borrow_mut(), &mut kv, s, d1, 0xa1)?;
    anyhow::ensure!(kv.best_rewind(&e.borrow(), s, a1) == Some(a1), "S1 not eligible for a {d1}-step rewind");
    anyhow::ensure!(kv.rollback(&e.borrow(), s, a1)? == a1);
    let got = decode(&mut e.borrow_mut(), &mut kv, s, d1, 0xa1)?;
    if !ident(&base, &got) {
        report_diff("short-d100", &base, &got);
    }
    ck("short rewind d=100 + re-feed", ident(&base, &got), String::new());

    // 2. a `Full` at the current length (it subsumes any `Short` at the same position)
    let p0 = a1 + d1;
    kv.checkpoint(&e.borrow(), s)?;
    anyhow::ensure!(kv.seq(s).ckpts.iter().any(|c| c.pos == p0 && c.kind.is_full()), "F at {p0} missing");
    anyhow::ensure!(!kv.seq(s).ckpts.iter().any(|c| c.pos == p0 && !c.kind.is_full()), "a Short survived the Full at the same pos");

    // 3. beyond the Short slack (d = 1057): the Short must NOT be usable; the `Full` restore must be exact
    let d2 = slack + 1;
    // L-027 parity diagnostics (CHERRY_QSA_VERIFY only): the full-stream kc/kt byte A/B, plus an early
    // probe after the replay's first four steps — exactly when block p0/4, the first block appended
    // AFTER a rewind, completes. Comparing (a) the kt ring rows that pass consumed and (b) that block's
    // kc bytes splits the failure: ring differs ⇒ KT/ring path; ring equal, key differs ⇒ the key kernel
    // saw different inputs; both equal ⇒ the divergence enters only later (select / gather).
    let probe = std::env::var("CHERRY_QSA_VERIFY").is_ok() && e.borrow().qsa_enabled();
    let res = kv.res_of(s).expect("resident");
    let mut kb_probe: Option<crate::engine::QsaSnap> = None;
    let mut kg_probe: Option<crate::engine::QsaSnap> = None;
    let mut kb_front = (0u32, false);
    // `synth_tokens` is a seeded LCG: decode(4) followed by decode(d2-4) emits the exact same stream.
    let base2 = if probe {
        let mut a = decode(&mut e.borrow_mut(), &mut kv, s, 4, 0xb2)?;
        kb_probe = Some(e.borrow().qsa_save_snap(res, p0 + 4)?);
        kb_front = e.borrow().qsa_stream(res);
        a.extend(decode(&mut e.borrow_mut(), &mut kv, s, d2 - 4, 0xb2)?);
        a
    } else {
        decode(&mut e.borrow_mut(), &mut kv, s, d2, 0xb2)?
    };
    let kc_base = if e.borrow().qsa_enabled() {
        Some(e.borrow().qsa_save_snap(res, p0 + d2)?)
    } else {
        None
    };
    anyhow::ensure!(kv.best_rewind(&e.borrow(), s, p0) == Some(p0) || kv.best_rewind(&e.borrow(), s, p0) == Some(a1), "no rewind beyond the slack");
    let back = kv.rollback(&e.borrow(), s, p0)?;
    anyhow::ensure!(back == p0, "the Full at {p0} must win the rewind at depth {d2} (got {back})");
    let mut kg_front = (0u32, false);
    let got2 = if probe {
        let mut a = decode(&mut e.borrow_mut(), &mut kv, s, 4, 0xb2)?;
        kg_probe = Some(e.borrow().qsa_save_snap(res, p0 + 4)?);
        kg_front = e.borrow().qsa_stream(res);
        a.extend(decode(&mut e.borrow_mut(), &mut kv, s, d2 - 4, 0xb2)?);
        a
    } else {
        decode(&mut e.borrow_mut(), &mut kv, s, d2, 0xb2)?
    };
    if std::env::var("CHERRY_QSA_VERIFY").is_ok() {
        let slot = crate::qsa::QSA_NEMBD * 4;
        let blk = crate::qsa::QSA_DIDX * 2;
        if let (Some(kb), Some(kg)) = (&kb_probe, &kg_probe) {
            let b0 = (p0 / crate::qsa::QSA_BLK) * blk;
            // Slot comparability: KT rewrites slot `r & 15` for every appended row before any block
            // straddles it, so slots covering rows [p0, p0+4) (the replay's KT writes) and rows
            // [p0-12, p0) (the restore's writes) are meaningful; slots holding older rows are stale
            // in both streams and legitimately differ.
            let r0 = (p0 - crate::qsa::QSA_TAIL) & 15;
            let mut diff = String::new();
            for sl in r0..crate::qsa::QSA_TAIL as usize {
                if kb.tail[sl * slot..(sl + 1) * slot] != kg.tail[sl * slot..(sl + 1) * slot] {
                    diff.push(' ');
                    diff.push_str(&sl.to_string());
                }
            }
            eprintln!(
                "ckpt: qsa probe@{}: ring{} (slots {}..15 comparable) kc[{}] {} (ref frontier {} armed {}, replay frontier {} armed {})",
                p0 + 4,
                if diff.is_empty() { " equal" } else { " DIFFERS slots" },
                r0,
                p0 / crate::qsa::QSA_BLK,
                if kb.keys[b0..b0 + blk] == kg.keys[b0..b0 + blk] { "equal" } else { "DIFFERS" },
                kb_front.0,
                kb_front.1,
                kg_front.0,
                kg_front.1,
            );
        }
        if let Some(kb) = &kc_base {
            let kg = e.borrow().qsa_save_snap(res, p0 + d2)?;
            let khl = kg.nblk * crate::qsa::QSA_DIDX * 2;
            let tend = crate::qsa::QSA_TAIL * crate::qsa::QSA_NEMBD * 4;
            for (tag, x, y, ls, us) in [
                ("kc", &kb.keys, &kg.keys, khl, crate::qsa::QSA_DIDX * 2),
                ("kt", &kb.tail, &kg.tail, tend, slot),
            ] {
                match x.iter().zip(y.iter()).position(|(a, b)| a != b) {
                    None => eprintln!("ckpt: qsa {tag} identical over the replay ({} B)", x.len()),
                    Some(o) => eprintln!("ckpt: qsa {tag} DIVERGES: layer {} unit {} byte {}", o / ls.max(1), (o % ls.max(1)) / us, o % us),
                }
            }
        }
    }
    if !ident(&base2, &got2) {
        report_diff("full-d1057", &base2, &got2);
    }
    ck("full rewind d=1057 (Short expired) + re-feed", ident(&base2, &got2), String::new());

    // 4. a fresh `Short` taken deep in the sequence (its slack measured from a `Full`-restored base) must
    // rewind bit-exactly on the cheap path
    kv.checkpoint_short(&e.borrow(), s)?; // S3 at p0 + 1057
    let p3 = p0 + d2;
    let base3 = decode(&mut e.borrow_mut(), &mut kv, s, 64, 0xc3)?;
    anyhow::ensure!(kv.rollback(&e.borrow(), s, p3)? == p3, "S3 must rewind to {p3}");
    let got3 = decode(&mut e.borrow_mut(), &mut kv, s, 64, 0xc3)?;
    if !ident(&base3, &got3) {
        report_diff("short-boundary", &base3, &got3);
    }
    ck("short checkpoint at depth boundary + re-feed", ident(&base3, &got3), String::new());

    // 5. zero-copy detach through the end-of-turn `Full` + attach into the *other* slot: every Short dies,
    // the state rides `dstate`, and decoding on the new slot must match the old slot's stream exactly
    let pt = p3 + 64;
    kv.checkpoint(&e.borrow(), s)?; // Full checkpoint at pt (the rollback target after cross-slot attach)
    let ref4 = decode(&mut e.borrow_mut(), &mut kv, s, 64, 0xd4)?;
    kv.checkpoint(&e.borrow(), s)?; // end-of-turn Full at pt + 64: the detach must reuse it (dstate, no DMA)
    anyhow::ensure!(kv.detach_slot(&e.borrow(), s)?, "detach refused");
    anyhow::ensure!(kv.seq(s).dstate.is_some(), "detach lost the state");
    anyhow::ensure!(!kv.seq(s).ckpts.iter().any(|c| !c.kind.is_full()), "a Short survived the detach");
    kv.attach(&e.borrow(), s, 1)?;
    anyhow::ensure!(kv.rollback(&e.borrow(), s, pt)? == pt, "rollback must land on pt={pt}"); // Full restore into the *other* slot
    let got4 = decode(&mut e.borrow_mut(), &mut kv, s, 64, 0xd4)?;
    if !ident(&ref4, &got4) {
        report_diff("detach-attach", &ref4, &got4);
    }
    ck("zero-copy detach + cross-slot attach + re-feed", ident(&ref4, &got4), format!(" (state {} KiB)", e.borrow().state_bytes() / 1024));
    if fails > 0 {
        bail!("ckpt: {fails} parity failure(s)");
    }
    Ok(())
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
