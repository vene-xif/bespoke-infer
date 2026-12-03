//! Multi-sequence serving worker (SPEC D4-D7, D9): consumes `sdk/serve` jobs from concurrent HTTP requests and runs
//! up to `nres` of them at once. Each tick forms microbatches of at most NMAX rows (decode rows first, prefill
//! chunks in the remaining budget) that run in order on the GPU. Conversations keep their KV between requests:
//! a new prompt reuses the longest cached prefix (rolling back to a checkpoint when it diverges), idle sequences
//! are parked in host memory when resident slots or pool pages run out.

use anyhow::Result;
use bespoke_cherry_inkling2::engine::{Batch, Engine, PendingSnap, Spec, NMAX, NOUT};
use bespoke_cherry_inkling2::dspark::DBLOCK;
use bespoke_cherry_inkling2::dspark::{adaptive_mode, adaptive_w_select, AdaptiveMode};
use bespoke_cherry_inkling2::gpu;
use bespoke_cherry_inkling2::kv::Kv;
use bespoke_cherry_inkling2::vision::IMG_TOK;
use bespoke_serve::server::{Job, JobStats};
use std::collections::VecDeque;
use std::sync::mpsc::Receiver;
use std::sync::Arc;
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
    /// L-006: this job runs with speculative decoding attached (candidate path, spec'ed resident slot)
    spec: bool,
    /// Phase 3: per-slot spec state when CHERRY_SPEC_B4=1 + DFly2-KV (the Engine keeps only slot 0).
    spec_state: Option<Spec>,
    /// Phase 3: this slot was attached under the batched opt-in (never hand off, never wipe siblings).
    spec_batched: bool,
    draft_n: usize,
    draft_acc: usize,
    /// L-010: image embedding spans within `job.prompt` (start, length, index into `embs`); positions are absolute
    spans: Vec<(u32, u32, usize)>,
    /// L-010: the tower outputs ([n_img][D] rows) the spans point into
    embs: Vec<Arc<Vec<f32>>>,
}

/// L-022 / NMAX 2048: an `attn_pf` chunk crosses the 10 s compute-ring timeout on a rows x keys
/// budget - with 2048-row chunks the unsplit full-attention scan splits from 24576 keys
/// (ATTN_PF_SPLIT_FROM), and past 24576 we drop to 512-row chunks (with PF_CHUNKS=2 so one
/// run_many submission never exceeds 4096 rows below 24k or 1024 rows above 24k, staying well
/// under the 10 s amdgpu ring TDR all the way through 131k+ context).
const DEEP_PF_FROM: usize = 24576;
/// chunks of one prompt per run_many call when nobody is decoding (2 x 2048 = 4096 rows max/submit)
const PF_CHUNKS: usize = 2;
const DEEP_PF_CHUNK: usize = 512;
/// Phase 3: B<=4 DFly2-KV verify (n = sum(1 + W_i) <= 32).
const SPEC_B4_MAX: usize = 4;

/// L-025 F-C: the debug flags are read once at boot, not scanned on every token / round. `std::env::var` on the
/// hot path takes a lock and walks the environment; these four are the only ones on the worker loop.
fn dbg_top2() -> bool {
    static V: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var("CHERRY_DBG_TOP2").is_ok());
    *V
}
fn dbg_tokens() -> bool {
    static V: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var("CHERRY_DBG_TOKENS").is_ok());
    *V
}
fn dbg_kv() -> bool {
    static V: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var("CHERRY_KV_DEBUG").is_ok());
    *V
}

/// L-025 F-B: finish at most one deferred end-of-turn snapshot and hand it to the KV bookkeeping. The single
/// `Option` slot is the whole staging state machine; no other code may touch the pending DMA destination.
fn finish_dsnap(e: &Engine, kv: &mut Kv, pending: &mut Option<(usize, u64, PendingSnap)>) -> Result<()> {
    if let Some((seq, gen, p)) = pending.take() {
        match e.drafter_snap_finish(p) {
            Ok(sn) => {
                // Sequence may have been evicted (or its slot reused by a new conversation) while the async snapshot was in flight.
                if kv.has_seq_gen(seq, gen) {
                    kv.set_dsnap_end(seq, sn);
                }
            }
            Err(err) => eprintln!("[serve] drafter snapshot finish failed: {err:#}"),
        }
    }
    Ok(())
}

/// Non-blocking variant for the top of the worker tick: if the fence has not signalled, the DMA/copy keeps
/// overlapping this tick's GPU work and the slot is drained later (before any stage user or shutdown).
fn try_finish_dsnap(e: &Engine, kv: &mut Kv, pending: &mut Option<(usize, u64, PendingSnap)>) -> Result<()> {
    if let Some((_, _, p)) = pending.as_ref() {
        if !gpu::fence_done(&e.card.g, p.fence)? {
            return Ok(());
        }
    }
    finish_dsnap(e, kv, pending)
}

pub struct Opts {
    pub nres: usize,
    /// prefill rows per tick while other sequences decode (bounds their latency)
    pub prefill_with_decode: usize,
    /// sequences kept (resident + parked + idle) before the least recently used is dropped
    pub max_seqs: usize,
    /// speculative draft width (0 or no drafter disables speculation; L-006)
    pub spec_w: usize,
    /// L-010: mmproj file (identity for the embedding cache key); None = text-only server
    pub mmproj: Option<std::path::PathBuf>,
    /// Configured client-facing context limit (`--ctx`), advertised to clients by the SDK.
    pub n_ctx: usize,
}

/// L-010: the chat template emits one `<|unused_200054|>` per `content_image` part; the worker expands it into
/// the image's embedding rows (token IMG_TOK, embeddings through Batch.img_rows).
const IMG_PAD: u32 = 200054;

/// Prepared image state of one job (spans reference `job.prompt` positions; embeddings are shared with the batches).
pub(crate) struct Img {
    spans: Vec<(u32, u32, u64)>, // (prompt index, row count, embedding identity key) for kv::Seq
    embs: Vec<Arc<Vec<f32>>>,
}

/// L-015: parse the engine's hex sha256 of the open mmproj (computed once at Mmproj::open) into the
/// embedding cache key bytes. The old code re-read + re-hashed the whole 330 MiB file per image per request.
fn mmproj_hash_hex(hex: &str) -> Result<[u8; 32]> {
    anyhow::ensure!(hex.len() == 64, "bad mmproj hash length {}", hex.len());
    let b = hex.as_bytes();
    let dig = |c: u8| -> Result<u8> {
        match (c as char).to_digit(16) {
            Some(v) if v < 16 => Ok(v as u8),
            _ => anyhow::bail!("bad mmproj hash hex"),
        }
    };
    let mut o = [0u8; 32];
    for i in 0..32 {
        o[i] = dig(b[2 * i])? << 4 | dig(b[2 * i + 1])?;
    }
    Ok(o)
}

/// Encode one image (or load the cached embedding), keyed by the exact bytes + token cap + mmproj identity.
fn image_embedding(e: &mut Engine, bytes: &[u8]) -> Result<(u64, Arc<Vec<f32>>)> {
    use sha2::{Digest, Sha256};
    let timed = std::env::var("CHERRY_VISION_TIME").is_ok();
    let t0 = std::time::Instant::now();
    let mmhash = mmproj_hash_hex(e.vision_mmproj_hash().ok_or_else(|| anyhow::anyhow!("vision mmproj hash unavailable (no mmproj)?"))?)?;
    let mut h = Sha256::new();
    h.update(bytes);
    h.update((e.vision_max_tokens() as u32).to_le_bytes());
    h.update(mmhash);
    let key = u64::from_le_bytes(h.finalize()[..8].try_into().unwrap());
    let thash = t0.elapsed().as_secs_f64() * 1e3;
    let dir = std::path::PathBuf::from(std::env::var("CHERRY_VISION_CACHE").unwrap_or_else(|_| {
        format!("{}/.cache/cherry-inkling2/vision", std::env::var("HOME").unwrap_or_else(|_| "/tmp".into()))
    }));
    let f = dir.join(format!("{key:016x}_{}.f32", bytes.len()));
    let tc = t0.elapsed();
    if let Ok(raw) = std::fs::read(&f) {
        if raw.len() % 4 == 0 {
            let v: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            if timed {
                eprintln!("[vtime] emb cache HIT {}: hash {thash:.1} ms cache-read {:.1} ms", f.display(), t0.elapsed().as_secs_f64() * 1e3 - tc.as_secs_f64() * 1e3);
            }
            return Ok((key, Arc::new(v)));
        }
    }
    let (rgb, w, h) = bespoke_cherry_inkling2::vision::decode_image(bytes)?;
    let te = t0.elapsed();
    let emb = e.vision_encode(&rgb, w, h)?;
    let tenc = t0.elapsed();
    let raw: Vec<u8> = emb.iter().flat_map(|v| v.to_le_bytes()).collect();
    let _ = std::fs::create_dir_all(&dir);
    let tmp = dir.join(format!("{}.tmp{}", f.file_name().unwrap().to_string_lossy(), std::process::id()));
    if std::fs::write(&tmp, &raw).is_ok() {
        let _ = std::fs::rename(&tmp, &f);
    }
    if timed {
        eprintln!(
            "[vtime] emb MISS: hash {thash:.1} ms decode {:.1} ms encode {:.1} ms cache-write {:.1} ms",
            te.as_secs_f64() * 1e3 - tc.as_secs_f64() * 1e3,
            tenc.as_secs_f64() * 1e3 - te.as_secs_f64() * 1e3,
            t0.elapsed().as_secs_f64() * 1e3 - tenc.as_secs_f64() * 1e3,
        );
    }
    Ok((key, Arc::new(emb)))
}

/// Expand every image placeholder in the prompt and attach the embeddings: the k-th image (render order) belongs
/// to the k-th placeholder. The placeholder token is replaced by IMG_TOK rows; turn markers past an expansion
/// shift by the row-count growth (they were computed on the unexpanded prompt).
fn prepare_images(e: &mut Engine, job: &mut Job, mm: Option<&std::path::Path>) -> Result<Img> {
    if job.images.is_empty() {
        return Ok(Img { spans: vec![], embs: vec![] });
    }
    anyhow::ensure!(mm.is_some(), "image parts but this server was started text-only (--no-mmproj)");
    let n_ph = job.prompt.iter().filter(|t| **t == IMG_PAD).count();
    anyhow::ensure!(n_ph == job.images.len(), "the chat template emitted {n_ph} image placeholders for {} images", job.images.len());
    let mut img = Img { spans: vec![], embs: vec![] };
    let mut scan = 0usize;
    for (k, bytes) in job.images.iter().enumerate() {
        let p = scan + job.prompt[scan..].iter().position(|&t| t == IMG_PAD).expect("placeholder scan");
        let (key, emb) = image_embedding(e, bytes)?;
        let n = emb.len() / bespoke_cherry_inkling2::engine::D;
        anyhow::ensure!(n > 0, "image {k} produced no embedding rows");
        for m in [&mut job.turn_start, &mut job.prev_turn_start] {
            if let Some(mm) = m {
                if *mm > p {
                    *mm += n - 1;
                }
            }
        }
        job.prompt.splice(p..p + 1, std::iter::repeat(IMG_TOK).take(n));
        img.spans.push((p as u32, n as u32, key));
        img.embs.push(emb);
        scan = p + n;
    }
    Ok(img)
}

/// L-010: token LCP clamped at mismatched image spans: an image span crossing into the common prefix may be
/// reused only if the other sequence holds the identical span (same rows, same embedding key).
fn lcp_imgs(a: &[u32], asp: &[(u32, u32, u64)], b: &[u32], bsp: &[(u32, u32, u64)]) -> usize {
    let mut l = lcp(a, b);
    loop {
        let mut nl = l;
        for (spans, other) in [(asp, bsp), (bsp, asp)] {
            for s in spans {
                if (s.0 as usize) < nl && !other.contains(s) {
                    nl = nl.min(s.0 as usize);
                }
            }
        }
        if nl == l {
            return l;
        }
        l = nl;
    }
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
pub fn warmup(e: &mut Engine, kv: &mut Kv, spec_w: usize) -> Result<()> {
    let t0 = Instant::now();
    // L-021: a host-resident pool answers only QSA-masked passes. Warmup replays shape buckets at
    // position 0, which would leave the indexer stream at the previous bucket's end; re-arm the slot
    // before each bucket so every shape records the masked path (the VRAM pool keeps the old behaviour).
    let host_pool = e.card.ram.get() != 0 && e.qsa_enabled();
    let rearm = |e: &mut Engine, res: usize| -> Result<()> {
        if host_pool {
            e.reset_res(res)?;
        }
        Ok(())
    };
    let seqs: Vec<usize> = (0..kv.nres.min(2)).map(|_| kv.new_seq()).collect();
    for (i, &s) in seqs.iter().enumerate() {
        kv.attach(e, s, i)?;
        e.reset_res(i)?; // fresh slot: zero state (attach no longer resets)
        kv.reserve(e, s, NMAX + 32)?;
    }
    // 4-slot plain decode: distinct sequences => multi=false, runs1=false, nrun=n, a different
    // replay key from the same-sequence buckets above. Attach one seq per resident slot up to 4.
    let mut warm_seqs = seqs.clone();
    for r in warm_seqs.len()..kv.nres.min(4) {
        let s = kv.new_seq();
        kv.attach(e, s, r)?;
        e.reset_res(r)?;
        kv.reserve(e, s, NMAX + 32)?;
        warm_seqs.push(s);
    }
    let mk = |res: usize, p0: usize, n: usize, outs: usize| Batch {
        rows: (0..n).map(|i| (res, (p0 + i) as u32, 1000 + i as u32)).collect(),
        outs: (n - outs..n).collect(),
        img_rows: vec![],
    };
    // prefill buckets, then decode buckets (a single GPU: one microbatch per call is all warmup needs).
    // Ascending order lets us piggyback mid-depth (pos=256: shallow=false, qsa_chain=false) and
    // deep-QSA (pos=2048: shallow=false, qsa_chain=true) decode + verify + drafter + rewind_armed
    // CB/pipeline warmup directly onto the prefills we already run — zero extra prefill cost.
    let trace = std::env::var("AUX_TRACE").is_ok();
    let warm_depth = |e: &mut Engine, res: usize, mut cur_p: usize, do_draft: bool| -> Result<()> {
        if e.topk {
            e.run_cands(&mk(res, cur_p, 1, 1))?;
        } else {
            e.run(&mk(res, cur_p, 1, 1))?;
        }
        cur_p += 1;
        if e.has_draft() && spec_w > 0 && e.topk {
            let w = spec_w.min(7);
            e.spec_attach(res, cur_p, w, 0, None)?;
            e.run_cands_spec(&mk(res, cur_p, 1, 1), 1)?;
            e.spec_note_pass(1);
            cur_p += 1;
            if do_draft {
                let _ = e.spec_draft_round(1000, cur_p, w)?;
            }
            for wi in 1..=w {
                let drafts = vec![7u32; wi];
                let mut rows = vec![(res, cur_p as u32, 1000u32)];
                rows.extend((0..wi).map(|j| (res, (cur_p + 1 + j) as u32, drafts[j])));
                let outs: Vec<usize> = (0..wi + 1).collect();
                e.run_cands_spec(&Batch { rows, outs, img_rows: vec![] }, 2)?;
                // Accept 0 drafts -> QSA stream rewinds cleanly to cur_p + 1 and arms conv rewind.
                e.spec_after_round(wi + 1, 0)?;
                cur_p += 1;
            }
            // Flush the armed rewind into a plain tick so the ROI #10-C rewind_armed=true CB is cached at boot.
            e.spec_flush_rewind()?;
            e.run_cands(&mk(res, cur_p, 1, 1))?;
            e.spec_off()?;
        }
        Ok(())
    };
    for &n in &[16usize, 32, 64, 128, 256, 512, 1024, 2048] {
        if trace {
            eprintln!("[warmup] prefill {n}");
        }
        rearm(e, 0)?;
        e.run(&mk(0, 0, n, 1))?;
        if n == 256 {
            // shallow=false, qsa_chain=false (conversations between 256 and 1024 tokens)
            warm_depth(e, 0, 256, false)?;
        } else if n == 2048 {
            // shallow=false, qsa_chain=true (+ DFlash-2 drafter pipelines)
            warm_depth(e, 0, 2048, true)?;
        }
    }
    for &n in &[1usize, 2, 4, 8] {
        // the decode buckets run in the same mode the worker will use (L-005: candidate path when enabled)
        rearm(e, 0)?;
        if e.topk {
            e.run_cands(&mk(0, 0, n, n))?;
        } else {
            e.run(&mk(0, 0, n, n))?;
        }
    }
    // Singleton decode buckets: rows n = 2/3/4 round to nb = 2/4/4. `nrun` also rides the replay
    // key, so n = 3 needs its own recording even though it shares the nb = 4 grid bucket.
    for &n in &[2usize, 3, 4] {
        if n > warm_seqs.len() {
            continue; // fewer resident slots than rows: a distinct-seq batch cannot be formed
        }
        let rows: Vec<(usize, u32, u32)> = (0..n)
            .map(|i| (kv.seq(warm_seqs[i]).res.unwrap(), 0, 1000 + i as u32))
            .collect();
        for &(res, _, _) in &rows {
            rearm(e, res)?;
        }
        let batch = Batch { rows, outs: (0..n).collect(), img_rows: vec![] };
        if e.topk {
            e.run_cands(&batch)?;
        } else {
            e.run(&batch)?;
        }
    }
    // L-011: the grouped-expert decode path (mmv7 MOE, default ON) must be compiled + tuned at boot, not on the
    // first multi-agent batch; spec verification takes it too (n = width+1 rows), so it warms with and without
    // the drafter. `CHERRY_MOE7=0` opts out
    if [std::env::var("CHERRY_MOE7"), std::env::var("AUX_MOE7")].iter().flatten().all(|v| v != "0") {
        for &n in &[2usize, 4, 8] {
            rearm(e, 0)?;
            e.run_cands(&mk(0, 0, n, n))?;
        }
    }
    // L-006: the speculative buckets (committed passes with side passes, every draft width, every verify shape)
    if e.has_draft() && spec_w > 0 && e.topk {
        let w = spec_w.min(7);
        let res = kv.seq(seqs[0]).res.unwrap();
        e.spec_attach(res, 0, w, 0, None)?;
        for &n in &[1usize, 2, 4, 8] {
            rearm(e, res)?;
            e.run_cands_spec(&mk(0, 0, n, n), 1)?;
        }
        for wi in 1..=w {
            // dummy round: garbage drafts are fine (the recorded passes are shape-only)
            let drafts = vec![7u32; wi];
            let mut rows = vec![(res, 0u32, 1000u32)];
            rows.extend((0..wi).map(|j| (res, (1 + j) as u32, drafts[j])));
            let outs: Vec<usize> = (0..wi + 1).collect();
            rearm(e, res)?;
            e.run_cands_spec(&Batch { rows, outs, img_rows: vec![] }, 2)?;
        }
        e.spec_after_round(w + 1, 0)?;
        e.spec_flush_rewind()?;
        e.run_cands(&mk(res, 1, 1, 1))?;
        e.spec_off()?;
    }
    for s in warm_seqs {
        kv.drop_seq(s);
    }
    eprintln!("[serve] warmup {:.1}s", t0.elapsed().as_secs_f64());
    Ok(())
}

pub fn worker(e: std::rc::Rc<std::cell::RefCell<Engine>>, mut kv: Kv, jobs: Receiver<Job>, o: Opts) -> Result<()> {
    let mut queue: VecDeque<Job> = VecDeque::new();
    let mut active: Vec<Active> = vec![];
    // CHERRY_SERVE_TIME=1: per-window tick accounting (GPU forward time vs total tick time, decode-row share),
    // for serve-latency debugging (L-012: separates microbatch GPU cost from host/scheduler time)
    let timing = std::env::var("CHERRY_SERVE_TIME").is_ok();
    let mut tw = (0u32, 0usize, 0f64, 0f64, 0usize); // (ticks, rows, gpu_ms, wall_ms, decode ticks)
    let mut b4 = (0u32, 0usize); // Phase 3: batched spec rounds, verify rows
    let mut t_tick = Instant::now();
    // L-025 F-B: at most one in-flight end-of-turn drafter snapshot, owned by this worker.
    let mut pending_dsnap: Option<(usize, u64, PendingSnap)> = None;
    loop {
        try_finish_dsnap(&e.borrow(), &mut kv, &mut pending_dsnap)?;
        // admission
        if active.is_empty() && queue.is_empty() {
            match jobs.recv() {
                Ok(j) => queue.push_back(j),
                Err(_) => {
                    finish_dsnap(&e.borrow(), &mut kv, &mut pending_dsnap)?;
                    return Ok(());
                }
            }
        }
        while let Ok(j) = jobs.try_recv() {
            queue.push_back(j);
        }
        while active.len() < o.nres {
            let Some(mut job) = queue.pop_front() else { break };
            // L-010: encode the job's images (vision tower, disk-cached) and expand the placeholders before admission
            let imgs = match prepare_images(&mut e.borrow_mut(), &mut job, o.mmproj.as_deref()) {
                Ok(v) => v,
                Err(err) => {
                    eprintln!("[serve] image preparation failed: {err:#}");
                    let _ = job.out.send(Err(format!("{err:#}")));
                    continue;
                }
            };
            // Re-validate context bounds after image placeholder expansion (each image adds many rows).
            let max_ctx = (kv.npages * 256).min(bespoke_cherry_inkling2::engine::MAXPAGES * 256).min(o.n_ctx);
            if job.prompt.len() >= max_ctx {
                let err = format!(
                    "prompt ({} tokens after image expansion) exceeds context limit {max_ctx}",
                    job.prompt.len()
                );
                eprintln!("[serve] admission rejected: {err}");
                let _ = job.out.send(Err(err));
                continue;
            }
            job.max_tokens = job.max_tokens.min(max_ctx - job.prompt.len());
            match admit(&mut e.borrow_mut(), &mut kv, &o, job, imgs) {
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
        finish_done(&mut e.borrow_mut(), &mut kv, &mut active, &mut pending_dsnap);
        if active.is_empty() {
            continue;
        }

/// Phase 3: detach one batched DFly2-KV slot without touching any sibling. The only persistent
/// per-slot state is a pending target-conv rewind, flushed here before the slot can be reused.
fn detach_batched(e: &mut Engine, active: &mut Vec<Active>, i: usize) {
    if let Some(sp) = active[i].spec_state.take() {
        if sp.rewind {
            if let Err(err) = e.spec_flush_rewind_for(sp.res, sp.keep) {
                eprintln!("[serve] batched spec rewind flush failed: {err:#}");
            }
        }
    }
    active[i].spec = false;
    active[i].spec_batched = false;
}

/// Flush a pending partial-round conv rewind for every batched slot. Must run BEFORE a spec=1
/// tick rewrites conv_hist (engine.rs conv mode 2) and commits that row's K/V: `conv_rewind.comp`
/// restores into the owning slot only, and the next plain pass would otherwise read poisoned taps.
fn flush_batched_rewinds(e: &mut Engine, active: &mut [Active]) {
    if e.spec_batch() < 2 { return; }
    for a in active.iter_mut() {
        let Some(sp) = a.spec_state.as_mut() else { continue };
        if !sp.rewind { continue; }
        match e.spec_flush_rewind_for(sp.res, sp.keep) {
            Ok(()) => sp.rewind = false,
            Err(err) => eprintln!("[serve] batched spec pre-tick rewind flush failed: {err:#}"),
        }
    }
}

        // L-006: speculation bookkeeping. Solo keeps the original global teardown; Phase 3
        // detaches only the stale slot so a finishing job cannot wipe its siblings' ctl state.
        if e.borrow().spec.is_some() {
            if e.borrow().spec_batch() < 2 {
                let keep_on = active.len() == 1 && active[0].spec && cands_ok(&active[0]);
                if !keep_on {
                    e.borrow_mut().spec_off()?;
                    for a in active.iter_mut() {
                        a.spec = false;
                    }
                }
            } else {
                let bad: Vec<usize> = active.iter().enumerate()
                    .filter(|(_, a)| a.spec_batched && (!cands_ok(a) || kv.seq(a.seq).res.is_none()))
                    .map(|(i, _)| i).collect();
                for i in bad { detach_batched(&mut e.borrow_mut(), &mut active, i); }
                if !active.iter().any(|a| a.spec_batched) {
                    // No batched slot at all (a single job, or every batched slot just finished):
                    // fall back to the solo keep/drop rule. Killing Engine.spec here would leave
                    // `a.spec` set with no mirror, so the slot would never draft again.
                    let keep_on = active.len() == 1 && active[0].spec && cands_ok(&active[0]);
                    if !keep_on {
                        e.borrow_mut().spec_off()?;
                        for a in active.iter_mut() { a.spec = false; }
                    }
                } else if !active.iter().any(|a| a.spec && a.spec_batched) {
                    e.borrow_mut().spec_off()?;
                }
            }
        }
        // attach: a solo job whose whole prompt will run under speculation (the drafter's context KV must cover
        // every committed position; only spec=1 passes inject, so the attach must precede the first prefill chunk)
        // L-014: a prefix-reused turn (multi-turn continuation / takeover-rollback / fork / interleave return)
        // resumes speculation on the reused prefix instead of decoding plain: the drafter's VRAM state is either
        // still hot for exactly this sequence at the reuse depth (same conversation, nothing drafted since),
        // or a host snapshot of it is kept for that position (end-of-turn snapshot or checkpoint-carried one).
        // No snapshot matching the reuse depth (or an image job / logit-constraint job): plain decode as before.
        if e.borrow().spec_batch() < 2 && e.borrow().has_draft() && e.borrow().spec.is_none() && o.spec_w > 0 && active.len() == 1 && e.borrow().topk {
            let a = &active[0];
            // L-039c: the L-010 image veto is lifted - attach is safe for image turns. The drafter is fed
            // purely by the target's tap planes (dspark.rs inject reads d.taps + the tick, never token
            // identities or embeddings), and while attached EVERY committed pass runs run_cands_spec(.., 1)
            // - the prefill chunks carrying img_rows included: tap_cap / d.inject are independent of
            // has_img, image rows are ordinary chronological rows of the tap / drafter-KV streams.
            // Verify buckets carry no images: rounds start at fed >= prompt.len() and build
            // img_rows = vec![] batches, so only drafted text rows are ever verified.
            // fed == reused: nothing of this turn's new prompt has been forwarded yet (mid-prefill attach
            // would leave an injection hole below the fed frontier)
            if a.fed == a.reused && cands_ok(a) && a.reused < e.borrow().draft_ctx() && kv.seq(a.seq).res.is_some() {
                // Always drain any in-flight D2H drafter snapshot before inspecting/restoring d.kv.
                finish_dsnap(&e.borrow(), &mut kv, &mut pending_dsnap)?;
                let (seq, sgen, reused, res) = (a.seq, kv.seq(a.seq).gen, a.reused, kv.seq(a.seq).res.unwrap());
                let fresh = reused == 0 && kv.seq(a.seq).tokens.is_empty();
                // hot: the drafter still holds this exact sequence generation's state at the reuse depth
                if !fresh && e.borrow().drafter_state() == Some((sgen, reused)) {
                    match e.borrow_mut().spec_attach(res, reused, o.spec_w, 0, Some(sgen)) {
                        Ok(()) => {
                            active[0].spec = true;
                            eprintln!("[serve] speculation resumed hot at {reused} tokens (sequence {seq})");
                        }
                        Err(err) => eprintln!("[serve] speculation disabled: {err:#}"),
                    }
                } else if let Some(snap) = kv.dsnap_at(seq, reused) {
                    // keep the `e.borrow()` temp out of the block below (match scrutinees live to its end)
                    let r = e.borrow().drafter_restore(&snap);
                    match r {
                        Ok(()) => {
                            match e.borrow_mut().spec_attach(res, reused, o.spec_w, 0, Some(sgen)) {
                                Ok(()) => {
                                    active[0].spec = true;
                                    eprintln!("[serve] speculation restored from the {reused}-token drafter snapshot (sequence {seq})");
                                }
                                Err(err) => eprintln!("[serve] speculation disabled: {err:#}"),
                            }
                        }
                        Err(err) => eprintln!("[serve] drafter snapshot restore failed: {err:#}"),
                    }
                } else if fresh {
                    e.borrow_mut().spec_attach(res, 0, o.spec_w, 0, Some(sgen))?;
                    active[0].spec = true;
                }
            }
        }
        // Phase 3: attach up to SPEC_B4_MAX slots when the opt-in is on and the drafter is DFly2-KV.
        // Zero draft KV / conv state means four attached slots cost no extra VRAM; ctl is rewritten
        // per slot before each draft, so one drafter instance serves all of them sequentially.
        if e.borrow().spec_batch() >= 2 && e.borrow().has_draft() && o.spec_w > 0 && e.borrow().topk && !active.is_empty() {
            let mut attached = active.iter().filter(|a| a.spec_batched).count();
            for i in 0..active.len() {
                if attached >= SPEC_B4_MAX { break; }
                let eligible = {
                    let a = &active[i];
                    !a.spec && a.fed == a.reused && cands_ok(a)
                        && a.reused < e.borrow().draft_ctx() && kv.seq(a.seq).res.is_some()
                };
                if !eligible { continue; }
                finish_dsnap(&e.borrow(), &mut kv, &mut pending_dsnap)?;
                let (seq, sgen, reused, res) = {
                    let a = &active[i];
                    (a.seq, kv.seq(a.seq).gen, a.reused, kv.seq(a.seq).res.unwrap())
                };
                let fresh = reused == 0 && kv.seq(seq).tokens.is_empty();
                let hot = !fresh && e.borrow().drafter_state() == Some((sgen, reused));
                let snap = kv.dsnap_at(seq, reused);
                let ok = hot || snap.is_some() || fresh;
                if !ok { continue; }
                let restore = if !hot {
                    snap.as_ref().map_or(true, |snap| e.borrow().drafter_restore(snap).is_ok())
                } else { true };
                if !restore { continue; }
                match e.borrow_mut().spec_attach(res, reused, o.spec_w, 0, Some(sgen)) {
                    Ok(()) => {
                        active[i].spec = true;
                        active[i].spec_batched = true;
                        active[i].spec_state = Some(Spec {
                            res, dlen: reused, w: o.spec_w.min(DBLOCK - 1), frow: 0, rewind: false, keep: 0,
                        });
                        attached += 1;
                        eprintln!("[serve] batched speculation attached slot {res} (sequence {seq}, reused {reused})");
                    }
                    Err(err) => eprintln!("[serve] batched speculation attach disabled: {err:#}"),
                }
            }
        }
        // Phase 3: one combined verify for up to four attached DFly2-KV slots. Each slot keeps its
        // own 64-token floor, budget, seal-tile cap and admission-ordered width; rows are grouped
        // by slot (the write_tick run contract) and n = sum(1 + W_i) <= 32.
        if e.borrow().spec_batch() >= 2 && e.borrow().spec.is_some() {
            let kv_cap = (kv.npages * 256).min(bespoke_cherry_inkling2::engine::MAXPAGES * 256).min(o.n_ctx);
            let mut rds: Vec<BRd> = Vec::new();
            for (i, a) in active.iter().enumerate() {
                if !a.spec_batched || !a.spec || a.fed < a.job.prompt.len() { continue; }
                let Some(anchor) = a.pending else { continue };
                let pos0 = kv.seq(a.seq).tokens.len();
                if pos0 < 64 { continue; }
                let Some(sp) = a.spec_state else { continue };
                let room = a.job.max_tokens.saturating_sub(a.generated.len());
                let w = sp.w.min(room.saturating_sub(1))
                    .min(e.borrow().spec_rows_cap(pos0) - 1)
                    .min(kv_cap.saturating_sub(pos0 + 2));
                if w >= 1 && kv.seq(a.seq).res == Some(sp.res) {
                    rds.push(BRd { act: i, res: sp.res, anchor, pos0, w, sp });
                }
            }
            if !rds.is_empty() {
                rds.truncate(SPEC_B4_MAX);
                let mut ready = Vec::with_capacity(rds.len());
                for r in rds {
                    let seq = active[r.act].seq;
                    if let Err(err) = reserve_or_park(&e.borrow(), &mut kv, seq, r.pos0 + r.w + 2) {
                        eprintln!("[serve] batched spec reserve failed: {err:#}");
                        detach_batched(&mut e.borrow_mut(), &mut active, r.act);
                    } else {
                        ready.push(r);
                    }
                }
                if !ready.is_empty() {
                    let rows: usize = ready.iter().map(|r| r.w + 1).sum();
                    let slots = ready.len();
                    assert!(rows <= 32 && slots <= SPEC_B4_MAX);
                    let t_sp = timing.then(Instant::now);
                    let sp_r = batched_round(&mut e.borrow_mut(), &mut kv, &mut active, &ready);
                    if timing {
                        b4.0 += slots as u32;
                        b4.1 += rows;
                        tw.2 += t_sp.unwrap().elapsed().as_secs_f64() * 1e3;
                        tw.3 += t_tick.elapsed().as_secs_f64() * 1e3;
                        if b4.0 >= 50 {
                            eprintln!("[serve] time: {} spec rounds, {} rows, {} slots/round, fwd {:.1} ms/round",
                                b4.0, b4.1, (b4.1 / b4.0 as usize).max(1), tw.2 / b4.0 as f64);
                            b4 = (0, 0);
                            tw.2 = 0.0; tw.3 = 0.0;
                        }
                        t_tick = Instant::now();
                    }
                    match sp_r {
                        Ok(()) => {
                            finish_done(&mut e.borrow_mut(), &mut kv, &mut active, &mut pending_dsnap);
                            continue;
                        }
                        Err(err) => {
                            eprintln!("[serve] batched spec round failed: {err:#}");
                            // Keep the jobs alive: detach only this round's slots and fall through
                            // to a plain tick, as a KVarN straddle / pool refusal recurs until reattach.
                            for r in &ready {
                                let _ = active[r.act].job.out.send(Err(format!("engine error: {err:#}")));
                                detach_batched(&mut e.borrow_mut(), &mut active, r.act);
                            }
                            finish_done(&mut e.borrow_mut(), &mut kv, &mut active, &mut pending_dsnap);
                            continue;
                        }
                    }
                }
            }
        }
        // one speculative round while the attached job decodes: draft w, verify 1+w rows, emit the accepted
        // prefix + the replacement / bonus token. Falls through to the normal tick when the draft context or
        // the remaining token budget is too small (the committed passes keep running spec=1 meanwhile).
        // the drafter needs real context: at sub-64-token depths the chain head's per-step vocab head mat-vec
        // never pays for itself (measured: a 5-token prompt drafts at ~10 % acceptance, net 2.5x slower).
        if e.borrow().spec.is_some()
            && (e.borrow().spec_batch() < 2 || !active.iter().any(|a| a.spec_batched))
            && !active.is_empty()
            && active[0].spec
            && active[0].fed >= active[0].job.prompt.len()
            && kv.seq(active[0].seq).tokens.len() >= 64
        {
            // `if let` scrutinee temporaries live to the end of the block: copying spec out to its own
            // statement is what frees the borrow before the borrow_mut in spec_round (L-012: the first real
            // speculative round under serve panicked here - the gates only ever reach spec via spec-check,
            // which drives the engine directly)
            let sp_now = e.borrow().spec;
            if let (Some(anchor), Some(sp)) = (active[0].pending, sp_now) {
                let pos0 = kv.seq(active[0].seq).tokens.len();
                let room = active[0].job.max_tokens.saturating_sub(active[0].generated.len());
                // L-020a4b: the round must not straddle a KVarN seal tile (a verify row past the boundary
                // reads the exact bf16 tail where the plain stream reads the quantized pool): the cap
                // shrinks the draft width, and a cap of 1 row falls through to the plain tick below.
                let kv_cap = (kv.npages * 256).min(bespoke_cherry_inkling2::engine::MAXPAGES * 256).min(o.n_ctx);
                let w = sp
                    .w
                    .min(room.saturating_sub(1))
                    .min(e.borrow().spec_rows_cap(pos0) - 1)
                    .min(kv_cap.saturating_sub(pos0 + 2));
                if w >= 1 && pos0 + w + 2 <= e.borrow().draft_ctx() && kv.seq(active[0].seq).res == Some(sp.res) {
                    let s = active[0].seq;
                    // the &e.borrow() temp of an `if let` lives to the end of the block: keep it out of the
                    // borrow_mut below (RefCell panic, live smoke 2026-11-26)
                    let res = reserve_or_park(&e.borrow(), &mut kv, s, pos0 + w + 2);
                    if let Err(err) = res {
                        eprintln!("[serve] {err:#}");
                        let _ = active[0].job.out.send(Err("KV cache full".into()));
                        active[0].done = true;
                        finish_done(&mut e.borrow_mut(), &mut kv, &mut active, &mut pending_dsnap);
                        continue;
                    }
                    let t_sp = timing.then(Instant::now);
                    let sp_r = spec_round(&mut e.borrow_mut(), &mut kv, &mut active[0], sp.res, anchor, pos0, w);
                    if timing {
                        tw.0 += 1;
                        tw.1 += w + 1;
                        tw.2 += t_sp.unwrap().elapsed().as_secs_f64() * 1e3;
                        tw.3 += t_tick.elapsed().as_secs_f64() * 1e3;
                        if tw.0 >= 50 {
                            eprintln!("[serve] time: {} spec rounds, fwd {:.1} ms/round, tick-to-fwd {:.1} ms/round", tw.0, tw.2 / tw.0 as f64, tw.3 / tw.0 as f64);
                            tw = (0, 0, 0.0, 0.0, 0);
                        }
                        t_tick = Instant::now();
                    }
                    match sp_r {
                        Ok(()) => {
                            finish_done(&mut e.borrow_mut(), &mut kv, &mut active, &mut pending_dsnap);
                            continue;
                        }
                        Err(err) => {
                            eprintln!("[serve] spec round failed: {err:#}");
                            let _ = active[0].job.out.send(Err(format!("engine error: {err:#}")));
                            active[0].done = true;
                            finish_done(&mut e.borrow_mut(), &mut kv, &mut active, &mut pending_dsnap);
                            continue;
                        }
                    }
                }
            }
        }

        // L-014: a plain tick feeds rows of the attached sequence (the only mid-turn ones are the last-token
        // fallthroughs): apply a pending conv rewind first, else the row's conv taps still hold the rejected
        // draft rows of the last partial verify batch (see engine spec_flush_rewind).
        if e.borrow().spec.is_some() {
            e.borrow_mut().spec_flush_rewind()?;   // solo / primary mirror (DFlash-2 path unchanged)
        }
        flush_batched_rewinds(&mut e.borrow_mut(), &mut active);

        // plan the tick
        let decoding = active.iter().filter(|a| a.pending.is_some()).count();
        let pf_cap = if decoding > 0 { o.prefill_with_decode } else { NMAX };
        let mut works: Vec<Work> = vec![];
        let mut rows_by_act = vec![0usize; active.len()];
        let mut rows = 0usize;
        for (i, a) in active.iter().enumerate() {
            if let Some(t) = a.pending {
                works.push(Work { act: i, pos: kv.seq(a.seq).tokens.len(), toks: vec![t], want: true });
                rows_by_act[i] += 1;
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
                // L-022: recompute frontier per chunk so a 2048-row chunk never straddles past DEEP_PF_FROM.
                let frontier = kv.seq(a.seq).tokens.len() + (pos - a.fed);
                let cap = if frontier >= DEEP_PF_FROM { DEEP_PF_CHUNK.min(pf_cap) } else { pf_cap };
                let mut n = (end - pos).min(cap).min(budget).min(NMAX);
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
                rows_by_act[i] += n;
                budget -= n;
                pos += n;
                // the checkpoint is saved after the call: no later chunk of this sequence in it
                if at_ck {
                    break;
                }
            }
        }
        if works.is_empty() {
            // progress guard: a job that has fed its whole prompt and holds no pending token can never
            // produce work again (only possible for an empty prompt - every non-empty prompt ends its
            // prefill with a sampled row): finish it instead of spinning the tick loop forever
            for a in active.iter_mut() {
                if !a.done && a.pending.is_none() && a.fed >= a.job.prompt.len() {
                    a.done = true;
                }
            }
            finish_done(&mut e.borrow_mut(), &mut kv, &mut active, &mut pending_dsnap);
            continue;
        }
        // pages for all new positions
        let mut failed: Vec<usize> = vec![];
        for w in &works {
            let s = active[w.act].seq;
            let need = w.pos + w.toks.len();
            if let Err(err) = reserve_or_park(&e.borrow(), &mut kv, s, need) {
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
            finish_done(&mut e.borrow_mut(), &mut kv, &mut active, &mut pending_dsnap);
            continue;
        }
        // microbatches of <= NMAX rows: a sequence's chunks go to strictly increasing batches (run_many runs them in
        // order, so each chunk sees its predecessor's KV / state); single works (decode rows, one-chunk prompts) go
        // to the least-loaded batch with room. One batch to start with: a single GPU gains nothing from splitting.
        let nchunks = |act: usize| works.iter().filter(|x| x.act == act).count();
        let mut mbs: Vec<Vec<usize>> = vec![vec![]];
        let mut load = vec![0usize; 1];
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
        let mut last_row: Vec<Option<(usize, usize)>> = vec![None; active.len()]; // (microbatch, row index)
        let mut batches = vec![];
        let mut outs_map: Vec<Vec<usize>> = vec![];
        for (mi, mb) in mbs.iter().enumerate() {
            let mut b = Batch::default();
            let mut om = vec![];
            for &wi in mb {
                let w = &works[wi];
                let res = kv.seq(active[w.act].seq).res.expect("active sequence not resident");
                let a = &active[w.act];
                for (k, &t) in w.toks.iter().enumerate() {
                    let pos = w.pos + k;
                    let ri = b.rows.len();
                    // L-010: image rows carry IMG_TOK; the tower output (span-relative row) is injected
                    if t == IMG_TOK {
                        if let Some(&(s, _, img)) = a.spans.iter().find(|&&(s, n, _)| (s as usize..(s + n) as usize).contains(&pos)) {
                            b.img_rows.push((ri, pos - s as usize, a.embs[img].clone()));
                        }
                    }
                    b.rows.push((res, pos as u32, t));
                }
                last_row[w.act] = Some((mi, b.rows.len() - 1));
                if w.want {
                    b.outs.push(b.rows.len() - 1);
                    om.push(wi);
                }
            }
            debug_assert!(b.outs.len() <= NOUT);
            batches.push(b);
            outs_map.push(om);
        }
        // L-005: when every wanted output row of the tick can be sampled exactly from the device's top-32
        // candidates, run the candidate path (no 800 KB of logits per row over PCIe / through the host)
        let use_cands = e.borrow().topk && (0..batches.len()).all(|m| outs_map[m].iter().all(|&wi| cands_ok(&active[works[wi].act])));
        enum Lg {
            Full(Vec<Vec<Vec<f32>>>),
            Cands(Vec<Vec<Vec<(u32, f32)>>>),
        }
        // an attached sequence's committed passes must carry the drafter side passes: run them with spec=1 (the
        // batches hold only the attached res while attached); a full-logits tick cannot (run() has no inject), so
        // detach first (flushes any pending conv rewind).
        let mut spec_pass = if e.borrow().spec.is_some() && use_cands { 1u8 } else { 0u8 };
        // Phase 3: exact per-slot frow. A slot whose last committed row is in an earlier microbatch
        // has had its d.taps plane-3 row and QSA sel row overwritten by a later microbatch; no draft
        // may read it, so fall back to a plain spec=0 tick (reattached next tick).
        let mut slot_frow: Vec<Option<usize>> = vec![None; active.len()];
        if spec_pass == 1 && e.borrow().spec_batch() >= 2 {
            let final_mb = batches.len().saturating_sub(1);
            let stale = active.iter().enumerate().any(|(i, a)| {
                a.spec_batched && a.spec && rows_by_act[i] > 0
                    && last_row[i].is_some_and(|(m, _)| m != final_mb)
            });
            if stale {
                // Correctness first: plain spec=0 tick; reattach next tick.
                spec_pass = 0;
            } else {
                for i in 0..active.len() {
                    if active[i].spec_batched && active[i].spec && rows_by_act[i] > 0 {
                        slot_frow[i] = b4_plain_frow(last_row[i], final_mb);
                    }
                }
            }
        }
        if e.borrow().spec.is_some() && spec_pass == 0 {
            flush_batched_rewinds(&mut e.borrow_mut(), &mut active);
            e.borrow_mut().spec_off()?;
            for a in active.iter_mut() {
                a.spec = false;
                a.spec_batched = false;
                a.spec_state = None;
            }
        }
        if spec_pass == 1 && e.borrow().spec_batch() < 2 {
            debug_assert!(batches.iter().all(|b| b.rows.iter().all(|r| Some(r.0) == kv.seq(active[works[0].act].seq).res)));
        }
        let t_fwd = timing.then(Instant::now);
        let mut logits = match if use_cands {
            if spec_pass == 1 {
                batches.iter().map(|b| e.borrow_mut().run_cands_spec(b, 1)).collect::<Result<Vec<_>>>().map(Lg::Cands)
            } else {
                e.borrow_mut().run_many_cands(&batches).map(Lg::Cands)
            }
        } else {
            e.borrow_mut().run_many(&batches).map(Lg::Full)
        } {
            Ok(l) => l,
            Err(err) => {
                eprintln!("[serve] forward failed: {err:#}");
                for a in active.iter_mut() {
                    let _ = a.job.out.send(Err(format!("engine error: {err:#}")));
                    a.done = true;
                }
                    finish_done(&mut e.borrow_mut(), &mut kv, &mut active, &mut pending_dsnap);
                    return Err(err);
            }
        };
        if timing {
            tw.0 += 1;
            tw.1 += batches.iter().map(|b| b.rows.len()).sum::<usize>();
            tw.2 += t_fwd.unwrap().elapsed().as_secs_f64() * 1e3;
            tw.3 += t_tick.elapsed().as_secs_f64() * 1e3;
            if tw.0 >= 50 {
                eprintln!("[serve] time: {} fwd, {} rows, fwd {:.1} ms/tick, tick-to-fwd {:.1} ms/tick", tw.0, tw.1, tw.2 / tw.0 as f64, tw.3 / tw.0 as f64);
                tw = (0, 0, 0.0, 0.0, 0);
            }
        }
        t_tick = Instant::now();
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
        if spec_pass == 1 {
            let nrows: usize = batches.iter().map(|b| b.rows.len()).sum();
            if e.borrow().spec_batch() >= 2 && active.iter().any(|a| a.spec_batched && a.spec) {
                // Each slot owns its own tap/sel row; idle slots are left untouched.
                for (i, a) in active.iter_mut().enumerate() {
                    if !a.spec_batched || !a.spec || rows_by_act[i] == 0 { continue; }
                    if let (Some(sp), Some(frow)) = (a.spec_state.as_mut(), slot_frow[i]) {
                        sp.frow = frow;
                        sp.dlen += rows_by_act[i];
                    }
                }
                // Mirror length only; its frow is NOT a draft source in batched mode, so never
                // stamp last_rows-1 onto it (that row belongs to one slot, not the batch).
                e.borrow_mut().spec_note_pass_dlen(nrows);
            } else {
                // Solo / DFlash-2: the last microbatch's final row is the f_rnn source in d.taps.
                let last_rows = batches.last().map_or(nrows, |b| b.rows.len());
                e.borrow_mut().spec_note_pass_batch(nrows, last_rows);
            }
        }
        // checkpoints at turn starts and at the end of the prompt (hybrid-cache overhaul): always the cheap
        // `Short` (conv + sealed + QSA hidden tail: 3.66-4.8 MiB, sub-ms, instant same-slot rewind), plus a
        // `Full` trimmed-state checkpoint at the end of the prompt and at least 2048 positions apart
        for w in &works {
            let a = &active[w.act];
            let at = w.pos + w.toks.len();
            let is_ck = [a.job.prev_turn_start, a.job.turn_start].contains(&Some(at)) || (at == a.job.prompt.len() && a.generated.is_empty());
            if !is_ck || at < 64 {
                continue;
            }
            finish_dsnap(&e.borrow(), &mut kv, &mut pending_dsnap)?;
            let deep = at >= 512
                && (at == a.job.prompt.len() || kv.last_full_pos(a.seq).map_or(true, |p| at - p >= 2048));
            if deep && kv.checkpoint(&e.borrow(), a.seq).unwrap_or(false) {
                continue; // a `Full` at this position subsumes the `Short`
            }
            let _ = kv.checkpoint_short(&e.borrow(), a.seq);
        }
        // sample
        match &mut logits {
            Lg::Full(ls) => {
                for (m, om) in outs_map.iter().enumerate() {
                    for (k, &wi) in om.iter().enumerate() {
                        let ai = works[wi].act;
                        // L-004: take the row instead of cloning it (one 800 KB logits buffer per row and step)
                        let mut lg = std::mem::take(&mut ls[m][k]);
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
            }
            Lg::Cands(cs) => {
                for (m, om) in outs_map.iter().enumerate() {
                    for (k, &wi) in om.iter().enumerate() {
                        let ai = works[wi].act;
                        let cands = std::mem::take(&mut cs[m][k]);
                        let a = &mut active[ai];
                        if a.t1.is_none() {
                            a.t1 = Some(Instant::now());
                        }
                        match sample_next_cands(a, &cands) {
                            Ok(Some(t)) => a.pending = Some(t),
                            Ok(None) => a.done = true,
                            Err(err) => {
                                let _ = a.job.out.send(Err(format!("{err:#}")));
                                a.done = true;
                            }
                        }
                    }
                }
            }
        }
        finish_done(&mut e.borrow_mut(), &mut kv, &mut active, &mut pending_dsnap);
    }
}

/// L-005: whether this job's next token can be sampled exactly from the device's top-32 candidates: no grammar
/// constraint and no logprobs (they need the full row), and either the sampler-sdk's `cands_exact` condition
/// (temperature > 0, top-k, only non-positive biases, no penalties) or greedy with no biases / penalties (then the
/// candidates' first entry is the row's argmax, ties by lower id on both sides).
fn cands_ok(a: &Active) -> bool {
    let job = &a.job;
    let p = &job.params;
    if job.n_probs > 0 || job.constraint.lock().unwrap().is_some() {
        return false;
    }
    if p.temperature <= 0.0 {
        p.logit_bias.is_empty() && p.presence_penalty == 0.0 && p.frequency_penalty == 0.0 && p.repetition_penalty == 1.0
    } else {
        bespoke_serve::sampler::cands_exact(p)
    }
}

/// Sample the next token of `a` from the row's device-reduced top-32 candidates (`cands_ok`);
/// Some(token) to continue, None when the job is finished.
fn sample_next_cands(a: &mut Active, cands: &[(u32, f32)]) -> Result<Option<u32>> {
    let job = &a.job;
    // n_predict=0: prefill still happens, but no token may be emitted.
    if job.max_tokens == 0 {
        return Ok(None);
    }
    let pos = (job.prompt.len() + a.generated.len()) as u64;
    if dbg_top2() {
        let g = if cands.len() > 1 { cands[0].1 - cands[1].1 } else { f32::NAN };
        eprintln!("top2: pos {pos} tok {} gap {g:.6} cand2 {}", cands[0].0, cands.get(1).map_or(0, |c| c.0));
    }
    let tok = if job.params.temperature <= 0.0 {
        cands[0].0
    } else {
        let d = bespoke_serve::sampler::dist_cands(cands, &job.params);
        bespoke_serve::sampler::draw(&d, bespoke_serve::sampler::uniform(job.params.seed, pos))
    };
    if job.stop_ids.contains(&tok) {
        return Ok(None);
    }
    a.generated.push(tok);
    if job.out.send(Ok(tok)).is_err() || a.generated.len() >= job.max_tokens {
        return Ok(None);
    }
    Ok(Some(tok))
}

/// Sample the next token of `a` from `logits`; Some(token) to continue, None when the job is finished.
fn sample_next(a: &mut Active, logits: &mut [f32]) -> Result<Option<u32>> {
    let job = &a.job;
    // n_predict=0: prefill still happens, but no token may be emitted.
    if job.max_tokens == 0 {
        return Ok(None);
    }
    let mut cons = job.constraint.lock().unwrap();
    if let Some(c) = cons.as_mut() {
        c.mask(logits)?;
    }
    let pos = (job.prompt.len() + a.generated.len()) as u64;
    let tok = bespoke_serve::sampler::sample(logits, &job.params, &a.generated, pos);
    if job.n_probs > 0 {
        // recorded before the stop-token check: llama.cpp semantics - the EOS that ends generation also has its
        // distribution reported; `chosen` carries the sampled token so the entry logprob is exact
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct B4RowState { frow: usize, rewind: bool, keep: usize }

/// `frow` indexes absolute verify/tap rows; `keep` indexes the per-run 11-row conv history
/// written by conv.comp mode 2 (`engine/shaders/conv.comp:157-161`). Never mix them.
fn b4_verify_state(row0: usize, accepted: usize, w: usize) -> B4RowState {
    debug_assert!(row0 <= 24, "row0 must be a slot offset (0..=24)");
    debug_assert!(accepted <= w && w < DBLOCK);
    B4RowState { frow: row0 + accepted, rewind: accepted + 1 < w + 1, keep: accepted + 1 }
}

/// A committed plain tick is valid only for the slot whose last row is in the FINAL microbatch:
/// earlier microbatches overwrite d.taps rows 0..n-1 and QSA sel rows 0..n-1.
fn b4_plain_frow(last: Option<(usize /*mb*/, usize /*row*/)>, final_mb: usize) -> Option<usize> {
    last.and_then(|(m, r)| (m == final_mb).then_some(r))
}

/// Phase 3: one ready slot of a batched DFly2-KV round. `sp` is a snapshot of the slot's state
/// before the round; the Engine keeps only its primary slot's Spec.
#[derive(Clone, Copy)]
struct BRd { act: usize, res: usize, anchor: u32, pos0: usize, w: usize, sp: Spec }

/// Host accept loop, shared by solo and batched rounds. `qs` is the selector's up-to-32 proposal
/// distribution (DFly2-KV / DFlash-2); read it right after that slot's draft, before the next slot
/// overwrites the BAR output buffers.
fn accept_cands(a: &Active, cands: &[Vec<(u32, f32)>], w: usize, drafts: &[u32], greedy: bool,
                qs: Option<&Vec<Vec<(u32, f64)>>>) -> (usize, u32) {
    let mut accepted = 0usize;
    let mut final_tok = 0u32;
    if greedy {
        while accepted < w {
            let pick = cands[accepted][0].0;
            if pick == drafts[accepted] { accepted += 1; } else { final_tok = pick; break; }
        }
        if accepted == w { final_tok = cands[w][0].0; }
    } else {
        while accepted < w {
            let gp = (a.job.prompt.len() + a.generated.len() + accepted) as u64;
            let p = bespoke_serve::sampler::dist_cands(&cands[accepted], &a.job.params);
            let u = bespoke_serve::sampler::uniform(a.job.params.seed, gp);
            let ur = bespoke_serve::sampler::uniform(a.job.params.seed, gp + (1u64 << 32));
            let point = [(drafts[accepted], 1.0f64)];
            let q: &[(u32, f64)] = qs.and_then(|v| v.get(accepted).map(|x| x.as_slice())).unwrap_or(&point);
            match bespoke_serve::sampler::spec_accept(&p, q, drafts[accepted], u, ur) {
                None => accepted += 1,
                Some(t) => { final_tok = t; break; }
            }
        }
        if accepted == w {
            let gp = (a.job.prompt.len() + a.generated.len() + accepted) as u64;
            let p = bespoke_serve::sampler::dist_cands(&cands[w], &a.job.params);
            final_tok = bespoke_serve::sampler::draw(&p, bespoke_serve::sampler::uniform(a.job.params.seed, gp));
        }
    }
    (accepted, final_tok)
}

/// Emit / commit tail of a speculative round, shared by the solo and batched paths.
fn spec_round_commit(e: &mut Engine, kv: &mut Kv, a: &mut Active, res: usize, anchor: u32, pos0: usize,
                     row0: usize, w: usize, drafts: &[u32], accepted: usize, final_tok: u32,
                     cands: Option<&[Vec<(u32, f32)>]>, batched: bool) -> Result<()> {
    if a.t1.is_none() { a.t1 = Some(Instant::now()); }
    if let Some(cands) = cands {
        if dbg_top2() {
            for j in 0..=accepted {
                let g = if cands[j].len() > 1 { cands[j][0].1 - cands[j][1].1 } else { f32::NAN };
                eprintln!("top2: pos {} tok {} gap {g:.6} cand2 {}", pos0 + 1 + j, cands[j][0].0, cands.get(j).and_then(|c| c.get(1)).map_or(0, |c| c.0));
            }
        }
    }
    // emit the accepted drafts, then the replacement / bonus (same stop / disconnect / max_tokens
    // semantics as `sample_next_cands`); `k` counts the accepted drafts actually emitted.
    let mut k = 0usize;
    let mut cont = true;
    for j in 0..accepted {
        let t = drafts[j];
        if a.job.stop_ids.contains(&t) { cont = false; break; }
        a.generated.push(t);
        k += 1;
        if a.job.out.send(Ok(t)).is_err() || a.generated.len() >= a.job.max_tokens { cont = false; break; }
    }
    if cont {
        if a.job.stop_ids.contains(&final_tok) {
            cont = false;
        } else {
            a.generated.push(final_tok);
            if a.job.out.send(Ok(final_tok)).is_err() || a.generated.len() >= a.job.max_tokens { cont = false; }
        }
    }
    {
        let s = kv.seq_mut(a.seq);
        debug_assert_eq!(s.tokens.len(), pos0);
        s.tokens.push(anchor);
        s.tokens.extend_from_slice(&drafts[..k]);
    }
    if batched {
        // Zero-state DFly2-KV: keep the worker's per-slot state and the Engine's primary mirror in
        // step, but settle seal / QSA frontier from the explicit positions (no global spec_off).
        if let Some(sp) = a.spec_state.as_mut() {
            let st = b4_verify_state(row0, accepted, w);
            sp.frow = st.frow;                 // absolute verify row: correct here
            sp.dlen = pos0 + accepted + 1;
            sp.rewind = st.rewind;
            sp.keep = st.keep;                 // per-run conv_hist row: accepted + 1, NOT row0 + accepted + 1
        }
        if let Some(sp) = e.spec.as_mut() {
            if sp.res == res {
                sp.frow = row0 + accepted;
                sp.dlen = pos0 + accepted + 1;
                sp.rewind = false; // each batched slot carries its own rewind in ctl[3]/[7]
            }
        }
        // B1: the combined verify wrote sel rows 0..n-1; this slot's accepted row (row0 + accepted)
        // is the only one its next draft may read (the ghost tail belongs to uncommitted positions).
        let srow = e.last_sel_wrote().then_some((row0 + accepted) as u32);
        e.set_sel_row(res, srow);
        e.spec_after_round_at(res, pos0, w + 1, accepted)?;
    } else {
        e.spec_after_round(w + 1, k)?;
    }
    a.draft_n += w;
    a.draft_acc += accepted;
    if cont {
        a.pending = Some(final_tok);
    } else if !batched {
        // ROI #7a: release the deferred-seal flag; keep the partial round's conv rewind so
        // spec_off can flush it before the end-of-turn drafter snapshot.
        e.spec_handoff_stop();
        a.done = true;
    } else {
        a.done = true;
    }
    Ok(())
}

/// Phase 3: B<=4 DFly2-KV rounds. One draft CB per slot (cached, BAR ctl written per slot), then
/// ONE combined verify CB with rows grouped by slot and ascending in position, then per-slot host
/// accept / emit / settle. Never uses the device handoff (one 16-word hand block is solo-only).
fn batched_round(e: &mut Engine, kv: &mut Kv, active: &mut Vec<Active>, rds: &[BRd]) -> Result<()> {
    assert!((2..=SPEC_B4_MAX).contains(&rds.len()) || rds.len() == 1);
    let mut rows = Vec::with_capacity(32);
    let mut slots: Vec<(usize, Vec<u32>, Option<Vec<Vec<(u32, f64)>>>, bool)> = Vec::with_capacity(rds.len());
    let mut offs = Vec::with_capacity(rds.len());
    for r in rds {
        let a = &active[r.act];
        let greedy = a.job.params.temperature <= 0.0;
        // §5.7: selector temperature + 7 uniforms and the anchor id are BAR words read by the
        // recorded draft CB; write them for THIS slot before its draft and read sampled_q back
        // before the next slot overwrites the output buffers.
        let gp = (a.job.prompt.len() + a.generated.len()) as u64;
        let mut draws = [0f32; 7];
        for (i, u) in draws.iter_mut().enumerate() {
            *u = bespoke_serve::sampler::uniform(a.job.params.seed, gp + i as u64) as f32;
        }
        e.set_draft_sampling(a.job.params.temperature, greedy, draws);
        let mut w = r.w;
        let mut drafts = e.spec_draft_for(r.res, r.anchor, r.pos0, r.sp.frow, r.sp.keep, r.sp.rewind, w)?;
        let mode = adaptive_mode();
        if w > 1 && mode != AdaptiveMode::Off {
            if let Some(confs) = e.dflash2_slot_confs(w) {
                w = adaptive_w_select(&confs, w, &mode).min(w);
                drafts.truncate(w);
            }
        }
        let qs = e.draft_sampled_q(w);
        offs.push(rows.len());
        rows.push((r.res, r.pos0 as u32, r.anchor));
        rows.extend((0..w).map(|j| (r.res, (r.pos0 + 1 + j) as u32, drafts[j])));
        slots.push((w, drafts, qs, greedy));
    }
    assert!(rows.len() <= 32 && rows.len() <= 8 * rds.len(), "batched verify rows must be <= 4x8");
    let outs: Vec<usize> = (0..rows.len()).collect();
    let cands = e.run_cands_spec(&Batch { rows, outs, img_rows: vec![] }, 2)?;
    for (j, r) in rds.iter().enumerate() {
        let (w, drafts, qs, greedy) = &slots[j];
        let sc = &cands[offs[j]..offs[j] + w + 1];
        let (accepted, final_tok) = accept_cands(&active[r.act], sc, *w, drafts, *greedy, qs.as_ref());
        spec_round_commit(e, kv, &mut active[r.act], r.res, r.anchor, r.pos0, offs[j], *w, drafts,
                          accepted, final_tok, Some(sc), true)?;
    }
    Ok(())
}

/// L-006: one speculative round of the attached job: draft `w` tokens from the pending `anchor` at position
/// `pos0`, verify them (plus the anchor row) in one target pass, then emit the accepted prefix and the
/// replacement / bonus token. Greedy (temperature 0) accepts on `cands[j][0] == draft_j`; sampled rounds use
/// the sampler's spec_accept coupling (bonus drawn like `sample_next_cands` would). The verify batch commits
/// the anchor plus the accepted drafts as sequence tokens; the pending token becomes the round's last output.
fn spec_round(e: &mut Engine, kv: &mut Kv, a: &mut Active, res: usize, anchor: u32, pos0: usize, w: usize) -> Result<()> {
    let mut w = w;
    let greedy = a.job.params.temperature <= 0.0;
    let sampled_draft = matches!(e.draft_kind(), Some(
        bespoke_cherry_inkling2::dspark::DraftKind::Dflash2 | bespoke_cherry_inkling2::dspark::DraftKind::Dfly2Kv));
    if sampled_draft {
        // §5.7: the selector's sampled walk reads temperature + 7 uniforms from sel_ctl; the recorded CB
        // replays the BAR words written here. Greedy rounds still fill them (uniforms unused).
        let gp = (a.job.prompt.len() + a.generated.len()) as u64;
        let mut draws = [0f32; 7];
        for (i, u) in draws.iter_mut().enumerate() {
            *u = bespoke_serve::sampler::uniform(a.job.params.seed, gp + i as u64) as f32;
        }
        e.set_draft_sampling(a.job.params.temperature, greedy, draws);
    }
    let handoff = e.handoff_on(greedy);
    let (drafts, accepted, final_tok, cands): (Vec<u32>, usize, u32, Option<Vec<Vec<(u32, f32)>>>) = if handoff {
        let r = e.spec_round_begin(anchor, pos0, w)?;
        let h = e.spec_round_end(&r)?;
        (h.drafts, h.acc, h.final_tok, None)
    } else {
        let mut drafts = e.spec_draft_round(anchor, pos0, w)?;
        let mode = adaptive_mode();
        if w > 1 && mode != AdaptiveMode::Off {
            if let Some(confs) = e.dflash2_slot_confs(w) {
                w = adaptive_w_select(&confs, w, &mode).min(w);
                drafts.truncate(w);
            }
        }
        let rows: Vec<_> = std::iter::once((res, pos0 as u32, anchor))
            .chain((0..w).map(|j| (res, (pos0 + 1 + j) as u32, drafts[j]))).collect();
        let cands = e.run_cands_spec(&Batch { rows, outs: (0..w + 1).collect(), img_rows: vec![] }, 2)?;
        let mut accepted = 0usize;
        let mut final_tok = 0u32;
        if greedy {
            while accepted < w {
                let pick = cands[accepted][0].0;
                if pick == drafts[accepted] { accepted += 1; } else { final_tok = pick; break; }
            }
            if accepted == w { final_tok = cands[w][0].0; }
        } else {
            // DFlash-2 / DFly2-KV: q is the selector's up-to-32-candidate distribution; DSpark keeps its point-mass proposal.
            let qs = if sampled_draft { e.draft_sampled_q(w) } else { None };
            while accepted < w {
                let gp = (a.job.prompt.len() + a.generated.len() + accepted) as u64;
                let p = bespoke_serve::sampler::dist_cands(&cands[accepted], &a.job.params);
                let u = bespoke_serve::sampler::uniform(a.job.params.seed, gp);
                let ur = bespoke_serve::sampler::uniform(a.job.params.seed, gp + (1u64 << 32));
                let point = [(drafts[accepted], 1.0f64)];
                let q: &[(u32, f64)] = qs.as_ref().and_then(|v| v.get(accepted).map(|x| x.as_slice())).unwrap_or(&point);
                match bespoke_serve::sampler::spec_accept(&p, q, drafts[accepted], u, ur) {
                    None => accepted += 1,
                    Some(t) => { final_tok = t; break; }
                }
            }
            if accepted == w {
                let gp = (a.job.prompt.len() + a.generated.len() + accepted) as u64;
                let p = bespoke_serve::sampler::dist_cands(&cands[w], &a.job.params);
                final_tok = bespoke_serve::sampler::draw(&p, bespoke_serve::sampler::uniform(a.job.params.seed, gp));
            }
        }
        (drafts, accepted, final_tok, Some(cands))
    };
    spec_round_commit(e, kv, a, res, anchor, pos0, 0, w, &drafts, accepted, final_tok, cands.as_deref(), false)
}

fn finish_done(e: &mut Engine, kv: &mut Kv, active: &mut Vec<Active>, pending: &mut Option<(usize, u64, PendingSnap)>) {
    let mut i = 0;
    while i < active.len() {
        if !active[i].done {
            i += 1;
            continue;
        }
        let a = active.swap_remove(i);
        // L-014: detach speculation **at** job end (was: at the next tick). The flush of a pending conv
        // rewind must land while the sequence still owns its resident slot: a job admitted between the two
        // points can otherwise evict the slot (detach copies the half-committed conv state from the verify
        // batch, then the late rewind kernel restores it into the new owner's state region).
        if a.spec_batched {
            // Zero-state DFly2-KV: detach only this slot; clearing Engine.spec would wipe the
            // siblings' ctl and drop their pending conv rewind. Flush ours while we own the slot.
            if let Some(sp) = a.spec_state.as_ref() {
                if sp.rewind {
                    if let Err(err) = e.spec_flush_rewind_for(sp.res, sp.keep) {
                        eprintln!("[serve] spec detach at job end (rewind) failed: {err:#}");
                    }
                }
            }
        } else if e.spec.is_some() {
            if let Err(err) = e.spec_off() {
                eprintln!("[serve] spec detach at job end failed: {err:#}");
            }
        }
        // L-025 F-B: issue the snapshot without waiting for the DMA; the worker finishes it lazily (before any
        // stage user). Never leave two snapshots in flight: finish an older one before issuing the next.
        if pending.is_some() {
            if let Err(err) = finish_dsnap(e, kv, pending) {
                eprintln!("[serve] drafter snapshot finish failed: {err:#}");
            }
        }
        if let Some((dg, dl)) = e.drafter_state() {
            let s = kv.seq(a.seq);
            if dg == s.gen && dl == s.tokens.len() && dl > 0 {
                let sgen = s.gen;
                match e.drafter_snap_issue(dl) {
                    Ok(Some(p)) => *pending = Some((a.seq, sgen, p)),
                    Ok(None) => {}
                    Err(err) => eprintln!("[serve] drafter snapshot issue failed: {err:#}"),
                }
            }
        }
        let t2 = Instant::now();
        let t1 = a.t1.unwrap_or(t2);
        let st = JobStats {
            prompt_tokens: a.job.prompt.len(),
            reused_tokens: a.reused,
            generated: a.generated.len(),
            prompt_ms: (t1 - a.t0).as_secs_f64() * 1e3,
            predicted_ms: (t2 - t1).as_secs_f64() * 1e3,
            draft_n: a.draft_n,
            draft_accepted: a.draft_acc,
        };
        // token-id trace for A/B-ing the candidate sampling path against the full-logits path (CHERRY_DBG_TOKENS=1)
        if dbg_tokens() {
            let ids: Vec<String> = a.generated.iter().map(|t| t.to_string()).collect();
            eprintln!("dbg-tokens {}", ids.join(","));
        }
        eprintln!(
            "job: prompt {} (reused {}, prefill {:.2}s = {:.1} t/s), generated {} in {:.2}s = {:.1} t/s, drafted {} accepted {}",
            st.prompt_tokens,
            st.reused_tokens,
            st.prompt_ms / 1e3,
            (st.prompt_tokens - st.reused_tokens) as f64 * 1e3 / st.prompt_ms.max(1e-9),
            st.generated,
            st.predicted_ms / 1e3,
            st.generated as f64 * 1e3 / st.predicted_ms.max(1e-9),
            st.draft_n,
            st.draft_accepted
        );
        // L-020a debug: KVarN seal frontier per resident slot after each job
        if dbg_kv() {
            if let Some(r) = kv.seq(a.seq).res {
                let sv = e.card.sealed.read::<u32>(r * 8, 8);
                eprintln!("kvn: seq {} len {} res {r} sealed {:?}", a.seq, kv.seq(a.seq).tokens.len(), sv);
            } else {
                eprintln!("kvn: seq {} len {} not resident", a.seq, kv.seq(a.seq).tokens.len());
            }
        }
        *a.job.stats.lock().unwrap() = Some(st.clone());
        bespoke_serve::contract::record(&st, a.job.out.is_closed());
        let s = kv.seq_mut(a.seq);
        s.busy = false;
        s.last_used = Instant::now();
    }
}

/// Pick (or create) the sequence for a job, make it resident and roll it back to the reusable prefix.
/// `imgs` (L-010) carries the job's prepared image spans (prompt already expanded) and embeddings.
fn admit(e: &mut Engine, kv: &mut Kv, o: &Opts, job: Job, imgs: Img) -> std::result::Result<Active, (Job, anyhow::Error)> {
    let t0 = Instant::now();
    let limit = job.prompt.len().saturating_sub(1);
    // 1. an idle conversation this prompt extends: continue it
    let mut cont: Option<(usize, usize)> = None;
    // 2. a `Full` checkpoint (any sequence, busy or not) at a prefix of this prompt: fork from it
    // (a `Short` checkpoint never forks - it can only rewind the slot it was saved on)
    let mut fork: Option<(usize, usize)> = None;
    // 3. an idle sequence sharing a prefix: take it over (rolling back)
    let mut take: Option<(usize, usize)> = None;
    // L-011: parked and detached sequences are matchable too (unpark-first / fork-works-on-detached);
    // their host checkpoints stay valid across parking
    for (i, s) in kv.seqs.iter().enumerate() {
        let Some(s) = s else { continue };
        let l = lcp_imgs(&s.tokens, &s.spans, &job.prompt, &imgs.spans).min(limit);
        if !s.busy {
            if l == s.tokens.len() && l >= 16 && cont.is_none_or(|(_, bl)| l > bl) {
                cont = Some((i, l));
            }
            if take.is_none_or(|(_, bl)| l > bl) {
                take = Some((i, l));
            }
        }
        if let Some(c) = s.ckpts.iter().filter(|c| c.kind.is_full() && c.pos <= l && c.pos >= 16).max_by_key(|c| c.pos) {
            if fork.is_none_or(|(_, bp)| c.pos > bp) {
                fork = Some((i, c.pos));
            }
        }
    }
    // The in-place path reuses up to its best **eligible** rollback - same-slot `Short` rewinds included:
    // a fork at a shallow checkpoint must never beat an in-place rewind to a deep one (hybrid-cache
    // overhaul: take-vs-fork on the reuse position, not on the presence of a checkpoint).
    let take_reuse = take.map(|(i, l)| {
        let len = kv.seq(i).tokens.len();
        if l >= len {
            l
        } else {
            kv.best_rewind(&*e, i, l).unwrap_or(0)
        }
    });
    let inplace = cont.map(|(_, cl)| cl).max(take_reuse).unwrap_or(0);
    let fork_better = fork.is_some_and(|(_, fp)| fp > inplace);
    if fork_better {
        let (src, pos) = fork.unwrap();
        let r = (|| -> Result<usize> {
            // a parked fork source: checkpoints are host-side, but the pages to share are not -> unpark it
            // into a free slot first (L-011: admit may fork from parked sequences)
            if let Some(pk) = kv.seq(src).parked.as_ref() {
                let need = pk.pages.iter().filter(|p| matches!(p, bespoke_cherry_inkling2::kv::PPage::Host(_))).count();
                while kv.free_pages.len() < need {
                    if evict_one(e, kv, Want::Pages, &[src]).is_none() {
                        break;
                    }
                }
                if kv.free_res().is_none() {
                    evict_one(e, kv, Want::Slot, &[src]);
                }
                let r = kv.free_res().ok_or_else(|| anyhow::anyhow!("no free sequence slot to unpark a fork source"))?;
                kv.unpark(&*e, src, r)?;
            }
            let r = match kv.free_res() {
                Some(r) => r,
                None => {
                    // never evict the fork source: dropping it loses the checkpoint the fork uses
                    evict_one(e, kv, Want::Slot, &[src]).ok_or_else(|| anyhow::anyhow!("no free sequence slot"))?;
                    kv.free_res().ok_or_else(|| anyhow::anyhow!("no free sequence slot"))?
                }
            };
            let d = kv.fork(&*e, src, pos, r)?;
            // full span list (absolute positions): truncate()/fork prune below their points; the clamp guarantees
            // every span the fork covers is identical in both sequences
            kv.seq_mut(d).spans = imgs.spans.clone();
            Ok(d)
        })();
        match r {
            Ok(seq) => {
                kv.seq_mut(seq).busy = true;
                if let Some(p) = &job.progress {
                    p(pos, job.prompt.len());
                }
                eprintln!("[serve] forked {pos} tokens from sequence {src}");
                let spans: Vec<(u32, u32, usize)> = imgs.spans.iter().enumerate().map(|(si, &(st, n, _))| (st, n, si)).collect();
                return Ok(Active { job, seq, fed: pos, reused: pos, generated: vec![], pending: None, t0, t1: None, done: false, spec: false, spec_state: None, spec_batched: false, draft_n: 0, draft_acc: 0, spans, embs: imgs.embs });
            }
            Err(err) => eprintln!("[serve] fork failed ({err:#}), falling back"),
        }
    }
    let best = match (cont, take) {
        // prefer the takeover when its eligible rollback reaches deeper than the plain continuation
        (Some(c), Some(t)) if take_reuse.is_some_and(|tr| tr > c.1) => Some(t),
        (Some(c), _) => Some(c),
        (None, t) => t,
    };
    let seq = match best {
        Some((i, l)) if l >= 16 => i,
        _ => {
            // a new sequence; drop the least recently used idle ones beyond the cap
            let live = kv.seqs.iter().filter(|s| s.is_some()).count();
            if live >= o.max_seqs {
                if let Some(v) = lru_idle(kv, |_| true, &[]) {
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
                    // L-011 C3: the cheapest demotion that frees a slot (detach keeps the pages in VRAM)
                    evict_one(e, kv, Want::Slot, &[seq]).ok_or_else(|| anyhow::anyhow!("no free sequence slot"))?;
                    kv.free_res().ok_or_else(|| anyhow::anyhow!("no free sequence slot"))?
                }
            };
            if kv.seq(seq).parked.is_some() {
                // pages first: demote others while the pool is short (L-011: unpark on demand)
                let need = kv.seq(seq).parked.as_ref().unwrap().pages.iter().filter(|p| matches!(p, bespoke_cherry_inkling2::kv::PPage::Host(_))).count();
                while kv.free_pages.len() < need {
                    if evict_one(e, kv, Want::Pages, &[seq]).is_none() {
                        break;
                    }
                }
                kv.unpark(&*e, seq, r)?;
                eprintln!("[serve] unparked sequence {seq} into slot {r} ({need} page(s) from host RAM)");
            } else {
                // detached: attach restores its rings + conv from the host state slot (L-011 C3, ~6 ms)
                kv.attach(&*e, seq, r)?;
            }
        }
        // a brand-new sequence: zero its slot here so `Kv::rollback` never needs `reset_res` (stays &mut-free)
        if kv.seq(seq).tokens.is_empty() {
            let r = kv.seq(seq).res.expect("admit: sequence must be resident");
            e.reset_res(r)?;
        }
        // reusable prefix (image spans can veto what the token LCP sees as common)
        let l = lcp_imgs(&kv.seq(seq).tokens, &kv.seq(seq).spans, &job.prompt, &imgs.spans).min(limit);
        if l >= kv.seq(seq).tokens.len() {
            return Ok(l);
        }
        let ckpt_ok = kv.seq(seq).tokens.is_empty() || kv.best_rewind(&*e, seq, l).is_some_and(|p| p > 0);
        if ckpt_ok {
            kv.rollback(&*e, seq, l)
        } else {
            // takeover of an idle sequence that diverges before its oldest checkpoint: zero the slot and start
            // fresh (the takeover-reset that `Kv::rollback` intentionally does not do)
            let r = kv.seq(seq).res.expect("admit: sequence must be resident");
            e.reset_res(r)?;
            kv.truncate(&*e, seq, 0)?;
            Ok(0)
        }
    })();
    match r {
        Ok(fed) => {
            // safety clamp: `fed` can never be past the cached prefix (rollback truncated it)
            let fed = fed.min(kv.seq(seq).tokens.len());
            if let Some(p) = &job.progress {
                p(fed, job.prompt.len());
            }
            // the sequence's spans are the job's (absolute prompt positions; those below `fed` matched or are new)
            kv.seq_mut(seq).spans = imgs.spans.clone();
            // spans and embeddings are 1:1 in image order; Active spans reference the embedding by index
            let spans: Vec<(u32, u32, usize)> = imgs.spans.iter().enumerate().map(|(si, &(st, n, _))| (st, n, si)).collect();
            Ok(Active { job, seq, fed, reused: fed, generated: vec![], pending: None, t0, t1: None, done: false, spec: false, spec_state: None, spec_batched: false, draft_n: 0, draft_acc: 0, spans, embs: imgs.embs })
        }
        Err(err) => {
            kv.seq_mut(seq).busy = false;
            Err((job, err))
        }
    }
}

fn lru_idle(kv: &Kv, f: impl Fn(&bespoke_cherry_inkling2::kv::Seq) -> bool, ex: &[usize]) -> Option<usize> {
    kv.seqs
        .iter()
        .enumerate()
        .filter_map(|(i, s)| s.as_ref().map(|s| (i, s)))
        .filter(|(i, s)| !ex.contains(i) && !s.busy && f(s))
        .min_by_key(|(_, s)| s.last_used)
        .map(|(i, _)| i)
}

/// What a freed resource is needed for (L-011 C3 two-level residency).
enum Want {
    /// a free resident slot: detach the LRU resident sequence (its pages stay hot in the VRAM pool, the state
    /// copy is skipped entirely when a checkpoint covers its end, `Kv::detach_slot`)
    Slot,
    /// free pool pages: demote the LRU detached sequence's pages to host RAM (no state DMA; its slot is
    /// already free), else park / drop the LRU holder
    Pages,
}

/// Free one resident slot or some pool pages by demoting the least recently used idle sequence; the cheapest
/// demotion that achieves the goal is taken (detach < park-detached < park < drop). The returned victim id is
/// for logging.
fn evict_one(e: &Engine, kv: &mut Kv, want: Want, ex: &[usize]) -> Option<usize> {
    match want {
        Want::Slot => {
            // level 1: detach keeps the pages in VRAM (~6 ms of state DMA, 0 with an end-of-turn checkpoint)
            let v = lru_idle(kv, |s| s.res.is_some(), ex)?;
            if kv.detach_slot(&*e, v).unwrap_or(false) {
                eprintln!("[serve] detached idle sequence {v} (pages kept in VRAM)");
                return Some(v);
            }
            if !kv.park(&*e, v).ok()? {
                kv.drop_seq(v);
                eprintln!("[serve] dropped idle sequence {v} (no state slot for a park)");
            }
            Some(v)
        }
        Want::Pages => {
            // level 2: a detached sequence's pages go to RAM without touching any slot
            if let Some(v) = lru_idle(kv, |s| s.res.is_none() && s.parked.is_none() && !s.pages.is_empty(), ex) {
                if kv.park_detached(&*e, v).unwrap_or(false) {
                    eprintln!("[serve] parked pages of detached sequence {v} to host RAM");
                    return Some(v);
                }
            }
            // Try parking a resident/detached page holder first before dropping parked conversations
            // (parked sequences hold 0 GPU pool pages; only drop them if host page slots are exhausted).
            if let Some(v) = lru_idle(kv, |s| !s.pages.is_empty(), ex) {
                if kv.park(&*e, v).unwrap_or(false) {
                    return Some(v);
                }
                if let Some(pv) = lru_idle(kv, |s| s.parked.is_some(), ex) {
                    kv.drop_seq(pv);
                    eprintln!("[serve] dropped parked sequence {pv} (host page slots needed)");
                    return Some(pv);
                }
                kv.drop_seq(v);
                return Some(v);
            }
            if let Some(pv) = lru_idle(kv, |s| s.parked.is_some(), ex) {
                kv.drop_seq(pv);
                eprintln!("[serve] dropped parked sequence {pv} (host page slots needed)");
                return Some(pv);
            }
            None
        }
    }
}

/// Reserve pages for sequence `s` up to `need` positions, demoting idle sequences when the pool is short
/// (L-011 C3: detached pages first, no slot / state traffic involved).
fn reserve_or_park(e: &Engine, kv: &mut Kv, s: usize, need: usize) -> Result<()> {
    loop {
        match kv.reserve(e, s, need) {
            Ok(()) => return Ok(()),
            Err(err) => {
                if evict_one(e, kv, Want::Pages, &[s]).is_none() {
                    return Err(err);
                }
            }
        }
    }
}

#[cfg(test)]
mod spec_b4_tests {
    use super::{b4_plain_frow, b4_verify_state};

    /// Partial round -> pre-tick flush at every combined-batch slot offset. The old
    /// `sp.keep = row0 + accepted + 1` fails row0=8/16/24 with an OOB conv_rewind history read.
    #[test]
    fn partial_round_keep_is_per_run_not_verify_row_offset() {
        for row0 in [0usize, 8, 16, 24] {
            for w in [1usize, 3, 7] {
                for accepted in 0..w { // partial only; full rounds do not rewind
                    let st = b4_verify_state(row0, accepted, w);
                    assert_eq!(st.frow, row0 + accepted, "frow must stay an absolute verify row");
                    assert_eq!(st.keep, accepted + 1, "row0 {row0} leaked into conv keep");
                    assert!(st.rewind, "partial round must leave a pending rewind");
                    assert!(st.keep + 2 <= 10, "conv_rewind.comp:34 would read OOB");
                }
                let full = b4_verify_state(row0, w, w);
                assert!(!full.rewind);
                assert_eq!(full.keep, w + 1);
                assert!(full.keep + 2 <= 10);
            }
        }
    }

    /// Plain tick: exact per-slot row only from the final microbatch; idle and stale slots stay
    /// untouched instead of inheriting `last_rows - 1`.
    #[test]
    fn plain_tick_frow_is_final_microbatch_only() {
        assert_eq!(b4_plain_frow(Some((1, 3)), 1), Some(3)); // slot's last row in final mb
        assert_eq!(b4_plain_frow(Some((0, 3)), 1), None);    // overwritten by mb 1 -> fallback
        assert_eq!(b4_plain_frow(None, 1), None);            // idle slot
        assert_eq!(b4_plain_frow(Some((0, 0)), 0), Some(0)); // 4 decode rows, one mb (Gate C)
    }
}
