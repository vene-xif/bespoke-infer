//! Host-side KV bookkeeping (SPEC D4-D6): the elastic page pool (one page id = one pool page), sequence states
//! with their page lists, resident slots (ring set + conv state on the GPU), checkpoints and parked sequences
//! (pages + state in host memory).
//!
//! L-011 (Stage 10/11) residency levels, cheapest first:
//! - **resident**: a resident slot `res` holds rings + conv in VRAM, pages live in the pool.
//! - **detached** (`res = None`, `dstate: Some`): the slot was handed to another sequence; the trimmed state
//!   (`dstate`, possibly a checkpoint at the sequence's length: zero copy) was saved to pageable host RAM and
//!   the full attention pages *stay in the VRAM pool*. Reattach costs one `restore_state_snap`, no page traffic.
//! - **parked**: pages live in host page slots (or stay in the pool, pinned, while `refs > 1`: a shared prefix is
//!   never copied or duplicated, L-011 C4) and the state is a pageable `StateSnap`. Unpark restores pages with one
//!   batched submission and re-attaches pinned shared pages with zero PCIe traffic.
//!
//! Hybrid-cache overhaul: sequence state (checkpoints, `dstate`, parked state, QSA streams) lives in
//! **pageable host RAM** bounded by a **byte budget** (`state_cap`, `CHERRY_STATE_RAM_MIB`), never by fixed
//! pinned slots - a checkpoint is never hard-refused, the budget evicts by a FlashStates-style cost-benefit
//! cascade (`evict_victim`). Two checkpoint kinds: `Full` (window-trimmed rings + conv + live tail + QSA
//! stream: restorable anywhere) and `Short` (conv + sealed + QSA hidden tail: a ~4 MiB same-slot rewind of at
//! most `Engine::ring_slack()` positions, e.g. a mid-turn interrupt).

use crate::engine::{Engine, QsaSnap, ShortSnap, StateSnap, MAXPAGES, PAGE};
use crate::engine::DraftSnap;
use crate::gpu::Slice;
use anyhow::{bail, ensure, Result};
use std::cell::RefCell;
use std::rc::Rc;
use std::time::Instant;

/// L-025 F-A: a checkpoint past this position no longer takes the drafter snapshot. Above ~60k positions the
/// 128 MiB per-snapshot cap already made it `None`; below it a fork resumes plain decode. Env keeps the boundary
/// tunable; it never gates `qsa_snapshot` (a disarmed next batch would fail its arm check on --ram-kv).
fn dsnap_ckpt_max() -> u32 {
    static MAX: std::sync::LazyLock<u32> = std::sync::LazyLock::new(|| {
        std::env::var("CHERRY_DSNAP_CKPT_MAX_TOKENS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8192)
    });
    *MAX
}

/// One sequence's checkpoint inventory for the eviction policy (plain data, unit-testable without a GPU).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvictSeq {
    pub busy: bool,
    /// idle age in microseconds (bigger = LRU)
    pub lru: u64,
    /// checkpoints as `(pos, bytes)`, ascending by pos
    pub ck: Vec<(usize, usize)>,
}

/// Pick the checkpoint the byte budget evicts next, FlashStates-style cost-benefit (the hybrid-cache
/// overhaul's anti-starvation cascade):
/// 1. the oldest **intermediate** checkpoint of the least recently used idle sequence with >= 2 checkpoints
///    (every sequence keeps its latest - detach / park always find their state),
/// 2. else the oldest checkpoint of the idle sequence with the **smallest** checkpoint position (a 20-token
///    helper loses its checkpoint before a 100k-token main session: a deep checkpoint is worth far more RAM),
/// 3. else the asker's own oldest checkpoint (only with >= 2, so its latest survives),
/// 4. else nothing evictable: the budget is exceeded rather than a checkpoint refused or a slot starved.
/// Returns `(seq, ckpt index)` (index 0 = oldest position).
pub fn evict_victim(cands: &[EvictSeq], asker: usize) -> Option<(usize, usize)> {
    if let Some((i, _)) = cands
        .iter()
        .enumerate()
        .filter(|(_, s)| !s.busy && s.ck.len() >= 2)
        .max_by_key(|(_, s)| s.lru)
    {
        return Some((i, 0));
    }
    if let Some((i, _)) = cands
        .iter()
        .enumerate()
        .filter(|(_, s)| !s.busy && !s.ck.is_empty())
        .min_by_key(|(_, s)| (s.ck.last().unwrap().0, std::cmp::Reverse(s.lru)))
    {
        return Some((i, 0));
    }
    if asker != usize::MAX && cands.get(asker).is_some_and(|s| s.ck.len() >= 2) {
        return Some((asker, 0));
    }
    None
}

/// Fixed-size slots carved out of host memory, handed out by index. Chunk allocation is **lazy** (L-011 C1): a
/// chunk is only `host_alloc`-ed when the first slot inside it is taken, so a huge capacity (e.g. 4096 KV pages)
/// costs 0 MiB of resident RAM until it is actually used. The host arena is shared as its own
/// (`Rc<RefCell<Arena>>`), **not** through the engine: a park in flight holds a `&Engine` borrow, and a chunk
/// allocation must not touch (or deadlock on) the engine's `RefCell`.
pub struct HostSlots {
    /// allocated chunks, by chunk index; `None` = not allocated yet
    chunks: Vec<Option<Slice>>,
    per_chunk: usize,
    pub size: usize,
    count: usize,
    free: Vec<usize>,
    /// allocated slots per chunk (so drop / reallocation frees exactly what was touched)
    touched: Vec<usize>,
    arena: Rc<RefCell<crate::gpu::Arena>>,
    /// allocation-only device handle (the arena is shared without the engine's RefCell, see the struct doc)
    g: crate::gpu::Gpu,
}

impl HostSlots {
    /// `eager_first`: allocate chunk 0 now (a pool whose slots are taken under a `&mut Kv` borrow with no
    /// free slot left - the state slots - pays one chunk up front; the big page pool stays fully lazy).
    pub fn new(g: crate::gpu::Gpu, arena: Rc<RefCell<crate::gpu::Arena>>, size: usize, count: usize, eager_first: bool) -> Result<HostSlots> {
        // ~256 MiB chunks (Vulkan allocations are capped at 4 GiB); pages: 96 of 3.25 MiB, states: ~3 per chunk
        let per_chunk = ((256usize << 20) / size).max(1);
        let nchunks = count.div_ceil(per_chunk);
        let mut hs = HostSlots {
            chunks: vec![None; nchunks],
            per_chunk,
            size,
            count,
            free: (0..count).rev().collect(),
            touched: vec![0; nchunks],
            arena,
            g,
        };
        if eager_first {
            hs.chunk(0)?;
        }
        Ok(hs)
    }
    /// Allocate + return the chunk holding slot `c` (once).
    fn chunk(&mut self, c: usize) -> Result<()> {
        if self.chunks[c].is_some() {
            return Ok(());
        }
        let n = self.per_chunk.min(self.count - c * self.per_chunk);
        let slice = self.arena.borrow_mut().alloc(&self.g, self.size * n)?;
        self.chunks[c] = Some(slice);
        Ok(())
    }
    pub fn take(&mut self) -> Option<usize> {
        let i = self.free.pop()?;
        let c = i / self.per_chunk;
        if self.chunk(c).is_err() {
            self.free.push(i);
            self.free.sort_unstable_by(|a, b| b.cmp(a)); // keep the take-in-order invariant (chunk 0 first)
            return None;
        }
        self.touched[c] += 1;
        Some(i)
    }
    pub fn give(&mut self, i: usize) {
        self.touched[i / self.per_chunk] -= 1;
        self.free.push(i);
    }
    /// Slot `i` (the chunk must have been allocated by `take`).
    pub fn slice(&self, i: usize, n: usize) -> Slice {
        assert!(n == 1, "host slots are addressed one at a time");
        let c = self.chunks[i / self.per_chunk].as_ref().expect("host slot in a chunk that was never allocated");
        let o = (i % self.per_chunk) * self.size;
        c.sub(o, self.size)
    }
    pub fn free(&self) -> usize {
        self.free.len()
    }
    /// Slots in allocated chunks (touched RAM, for logging).
    pub fn allocated(&self) -> usize {
        self.chunks.iter().flatten().map(|c| c.bytes).sum()
    }
}

/// What a checkpoint physically holds (hybrid-cache overhaul).
pub enum CkptKind {
    /// A window-trimmed full state (`Engine::save_state_snap`) + the QSA stream: restorable into **any**
    /// resident slot (fork / takeover / unpark) and valid at any rewind depth.
    Full { state: Rc<StateSnap> },
    /// A conv-only rewind checkpoint (`Engine::save_short_snap`): valid **only** while the sequence still
    /// owns `res_slot` and the rewind is short (`Kv::ckpt_eligible`); dropped on detach / park, and never
    /// considered by `fork` (a cross-slot restore needs the full state).
    Short { conv: Vec<u8>, sealed: [u32; 8], qsa_tail: Option<Vec<u8>>, res_slot: usize },
}

impl CkptKind {
    pub fn is_full(&self) -> bool {
        matches!(self, CkptKind::Full { .. })
    }
    /// Pageable bytes (the `sealed` words of a `Short` ride on top: 32 B, counted).
    pub fn bytes(&self) -> usize {
        match self {
            CkptKind::Full { state } => state.byte_len(),
            CkptKind::Short { conv, qsa_tail, .. } => conv.len() + 8 * 4 + qsa_tail.as_ref().map_or(0, |t| t.len()),
        }
    }
    /// The sealed frontiers this checkpoint would restore.
    pub fn sealed(&self) -> &[u32; 8] {
        match self {
            CkptKind::Full { state } => &state.sealed,
            CkptKind::Short { sealed, .. } => sealed,
        }
    }
}

/// One checkpoint of a sequence, in pageable host RAM (byte-budgeted by `Kv::state_used`).
pub struct Ckpt {
    pub pos: usize,
    pub kind: CkptKind,
    /// L-014: the drafter's KV snapshot at this position, if the sequence was speculated at checkpoint time.
    /// A fork / takeover that resumes exactly here can re-attach speculation without re-prefilling.
    pub dsnap: Option<DraftSnap>,
    /// L-021: the QSA indexer stream at this position, so a fork / rollback can re-arm a host-pool slot.
    /// Only `Full` checkpoints carry one (a `Short` rewind restores its `qsa_tail` instead).
    pub qsa: Option<Rc<QsaSnap>>,
}

/// One parked page of a sequence, in page order.
#[derive(Clone, Copy)]
pub enum PPage {
    /// a private copy in a host page slot
    Host(usize),
    /// the pool page stayed in VRAM (shared, `refs > 1` at park time) and is pinned for this sequence (L-011 C4)
    Resident(u32),
}

pub struct Parked {
    /// pages, in the sequence's page order
    pub pages: Vec<PPage>,
    /// trimmed state snapshot in pageable host RAM (moved out of `dstate` or freshly saved by `park`)
    pub state: Rc<StateSnap>,
}

pub struct Seq {
    /// tokens whose K/V are in the cache (positions 0..len)
    pub tokens: Vec<u32>,
    /// L-010: image embedding spans within `tokens` (start, length, embedding identity key). Two sequences may
    /// only share a prefix across a span if both have the identical span (the IMG_TOK tokens themselves are equal
    /// for different images, so the token LCP alone cannot see the difference).
    pub spans: Vec<(u32, u32, u64)>,
    /// pool pages, page i holds positions [256 i, 256 i + 256). Non-empty and in the VRAM pool while detached;
    /// empty while parked.
    pub pages: Vec<u32>,
    pub res: Option<usize>,
    /// L-011 C3: trimmed state snapshot of a detached (page-resident) sequence in pageable host RAM;
    /// `res.is_none() && parked.is_none()` and `pages` non-empty <=> detached.
    pub dstate: Option<Rc<StateSnap>>,
    pub parked: Option<Parked>,
    /// checkpoints kept per sequence
    pub ckpts: Vec<Ckpt>,
    /// L-014: drafter KV snapshot at this sequence's end of turn (`(pos, snap)`): saved when a spec'ed job
    /// finishes with the drafter exactly caught up, moved out of an end-of-length checkpoint by `detach_slot`,
    /// or inherited by a fork from its checkpoint. A continuation whose reused prefix == pos resumes there.
    pub dsnap_end: Option<(usize, DraftSnap)>,
    /// L-021: QSA indexer stream snapshot at `tokens.len()`, saved on detach / park. Restored into the
    /// res slot on attach / unpark so a host-resident pool never needs a dense pass after a state move.
    pub qsa: Option<Rc<QsaSnap>>,
    pub last_used: Instant,
    pub busy: bool,
    /// Monotonic sequence generation ID (prevents ABA index-reuse in async drafter snapshots).
    pub gen: u64,
}

/// The sequence manager: pool pages (VRAM) + host page slots (pinned GTT DMA targets) + the **pageable**
/// state RAM (`state_cap` bytes for checkpoints / `dstate` / parked state / QSA streams, moved through one
/// reusable engine staging buffer). Shared prefix pages stay in the pool: the dedup key is the pool page id
/// (L-011 C4).
pub struct Kv {
    pub free_pages: Vec<u32>,
    /// references per pool page (sequences sharing a prefix share its full pages)
    pub refs: Vec<u16>,
    /// host page slot holding a parked copy of each pool page (dedup), by pool page id
    pub hpage_of: Vec<Option<usize>>,
    /// park / unpark pin count per host page slot
    pub hrefs: Vec<u16>,
    pub npages: usize,
    pub nres: usize,
    pub res_owner: Vec<Option<usize>>,
    pub seqs: Vec<Option<Seq>>,
    pub hpages: HostSlots,
    /// checkpoints kept per sequence (`Full`) and per sequence (`Short`, the cheap same-slot rewind)
    pub ckpts_per_seq: usize,
    pub short_per_seq: usize,
    /// hybrid-cache overhaul: the pageable-RAM budget for all sequence state (checkpoints of both kinds,
    /// `dstate`, parked state, QSA streams). `state_used()` sums the live bytes; saves run the
    /// `evict_victim` cascade first and are **never hard-refused** (bounded by the per-sequence caps).
    pub state_cap: usize,
    /// L-014: host bytes currently held by drafter snapshots (all sequences), and the global cap beyond which
    /// the LRU idle sequence's snapshots are dropped (one conversation's snapshots are ~5-20 MiB).
    pub dsnap_bytes: usize,
    pub dsnap_cap: usize,
    /// L-041: the QSA block-cache epochs, shared with the Engine (Some iff the block cache is on).
    /// `drop_seq` has no `&Engine` to call `qsa_cache_bump` through, so it invalidates the recycled
    /// resident slot (whose slot_id keys the cache tags) through this clone.
    qepoch: Option<std::rc::Rc<crate::engine::QsaEpoch>>,
    next_gen: u64,
}

/// The pageable state budget: `CHERRY_STATE_RAM_MIB` overrides; otherwise a generous default derived from the
/// legacy `--state-slots` argument (which stays accepted for config compatibility): 4 GiB or
/// `state_slots x 200 MiB`, whichever is larger. ~22 full trimmed checkpoints or hundreds of short ones fit
/// while the pinned GTT stays at the single reusable staging buffer.
fn state_cap_from_env(state_slots: usize) -> usize {
    std::env::var("CHERRY_STATE_RAM_MIB")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map(|mib| mib << 20)
        .unwrap_or_else(|| (4096usize << 20).max(state_slots.saturating_mul(200 << 20)))
}

impl Kv {
    pub fn new(e: Rc<RefCell<Engine>>, nres: usize, state_slots: usize, host_pages: usize) -> Result<Kv> {
        let (npages, pb) = (e.borrow().npages(), e.borrow().page_bytes());
        // host page slots stay pinned-GTT (they are the DMA staging targets); state is pageable RAM now
        let (g, arena) = (e.borrow().card.g.clone(), e.borrow().host_arena.clone());
        let hpages = HostSlots::new(g, arena, pb, host_pages, false)?;
        Ok(Kv {
            free_pages: (0..npages as u32).rev().collect(),
            refs: vec![0; npages],
            hpage_of: vec![None; npages],
            hrefs: vec![0; hpages.count],
            npages,
            nres,
            res_owner: vec![None; nres],
            seqs: vec![],
            hpages,
            ckpts_per_seq: 3,
            short_per_seq: 4,
            state_cap: state_cap_from_env(state_slots),
            dsnap_bytes: 0,
            dsnap_cap: std::env::var("CHERRY_DSNAP_TOTAL_MIB").ok().and_then(|v| v.parse().ok()).unwrap_or(1024) << 20,
            // L-041: clone of the engine's shared epoch cells (None = block cache off)
            qepoch: e.borrow().card.qepoch.clone(),
            next_gen: 1,
        })
    }

    fn alloc_page(&mut self) -> Option<u32> {
        let p = self.free_pages.pop()?;
        self.refs[p as usize] = 1;
        // L-011 C4: a host dedup slot is keyed by pool page id and valid only for the content that was parked
        // under it - new content at this id makes it stale (park / unpark of the *same* parked holder keeps the
        // id alive, so shared-prefix dedup across holders is unaffected)
        if let Some(h) = self.hpage_of[p as usize].take() {
            self.unpin(h);
        }
        Some(p)
    }

    fn release(&mut self, p: u32) {
        let r = &mut self.refs[p as usize];
        *r -= 1;
        if *r == 0 {
            // the id goes back to the pool: any parked host copy of it is stale (its dedup pin lets go)
            if let Some(h) = self.hpage_of[p as usize].take() {
                self.unpin(h);
            }
            self.free_pages.push(p);
        }
    }

    /// Pages that would return to the pool if sequence `i` gave up its pages.
    pub fn private_pages(&self, i: usize) -> usize {
        self.seq(i).pages.iter().filter(|&&p| self.refs[p as usize] == 1).count()
    }

    /// The resident slot of sequence `i` (diagnostics / snapshot A/B in the parity selftest).
    pub fn res_of(&self, i: usize) -> Option<usize> {
        self.seq(i).res
    }

    pub fn new_seq(&mut self) -> usize {
        let gen = self.next_gen;
        self.next_gen = self.next_gen.wrapping_add(1);
        let s = Seq { tokens: vec![], spans: vec![], pages: vec![], res: None, dstate: None, parked: None, ckpts: vec![], dsnap_end: None, qsa: None, last_used: Instant::now(), busy: false, gen };
        if let Some(i) = self.seqs.iter().position(|x| x.is_none()) {
            self.seqs[i] = Some(s);
            i
        } else {
            self.seqs.push(Some(s));
            self.seqs.len() - 1
        }
    }

    /// L-021: snapshot a resident sequence's armed QSA stream at `pos`. No snapshot is made for a
    /// disarmed stream (its block keys have a hole) or when the engine has no QSA indexer at all.
    /// The snapshot is pageable RAM (`QsaSnap` `Vec<u8>`s): dropping the last `Rc` frees it - no free list.
    fn qsa_snapshot(&mut self, e: &Engine, i: usize, pos: usize) -> Result<Option<Rc<QsaSnap>>> {
        if !e.qsa_enabled() {
            return Ok(None);
        }
        let Some(r) = self.seq(i).res else { return Ok(None) };
        let (frontier, armed) = e.qsa_stream(r);
        if !armed || (frontier as usize) < pos {
            return Ok(None);
        }
        let reuse = self.seq(i).qsa.clone().filter(|s| s.pos == pos && Rc::strong_count(s) == 2);
        let snap = match reuse {
            Some(s) => s,
            None => Rc::new(e.qsa_save_snap(r, pos)?),
        };
        Ok(Some(snap))
    }

    /// L-021: copy a resident source's indexer stream into a new snapshot at a fork point.
    fn qsa_snapshot_at(&mut self, e: &Engine, src: usize, pos: usize) -> Result<Rc<QsaSnap>> {
        ensure!(e.qsa_enabled(), "QSA fork snapshot requested without --qsa");
        let r = self.seq(src).res.ok_or_else(|| anyhow::anyhow!("no resident QSA source for a fork at {pos}"))?;
        let (frontier, armed) = e.qsa_stream(r);
        ensure!(armed && frontier as usize >= pos, "source QSA stream not armed through {pos} (frontier {frontier})");
        // For non-4-aligned fork points, qsa_k needs raw tail slots [4*(pos/4), pos) in the 16-slot kt ring;
        // once frontier advances past (pos & !3) + QSA_TAIL, those slots have been overwritten.
        ensure!(
            pos % crate::qsa::QSA_BLK == 0 || (frontier as usize) <= (pos & !(crate::qsa::QSA_BLK - 1)) + crate::qsa::QSA_TAIL,
            "source QSA tail wrapped past non-aligned fork point {pos} (frontier {frontier})"
        );
        Ok(Rc::new(e.qsa_save_snap(r, pos)?))
    }

    /// L-021: restore the sequence's snapshot into resident slot `r` (or disarm the slot when the
    /// sequence has a prefix but no saved stream). Call after the state restore has landed.
    fn qsa_restore_seq(&self, e: &Engine, i: usize, r: usize) -> Result<()> {
        let pos = self.seq(i).tokens.len();
        let snap = self.seq(i).qsa.clone().filter(|s| s.pos == pos);
        if let Some(s) = snap {
            e.qsa_restore(r, &s)?;
        } else if e.qsa_enabled() && pos > 0 {
            e.qsa_disarm(r);
            if std::env::var("CHERRY_QSA_LOG").is_ok() {
                eprintln!("qsa: seq {i} attached to res {r} without a snapshot ({pos} tokens) -> disarmed");
            }
        }
        Ok(())
    }

    pub fn has_seq(&self, i: usize) -> bool {
        self.seqs.get(i).is_some_and(Option::is_some)
    }
    pub fn has_seq_gen(&self, i: usize, gen: u64) -> bool {
        self.seqs.get(i).and_then(|s| s.as_ref()).is_some_and(|s| s.gen == gen)
    }
    pub fn seq(&self, i: usize) -> &Seq {
        self.seqs[i].as_ref().unwrap()
    }
    pub fn seq_mut(&mut self, i: usize) -> &mut Seq {
        self.seqs[i].as_mut().unwrap()
    }

    /// Drop a sequence entirely (pages, resident slot, checkpoints, parked copies). The pageable state
    /// snapshots (checkpoints, `dstate`, parked state, QSA streams) are released by `Drop`; the byte budget
    /// is derived from the live snapshots (`state_used`), so nothing else needs to notice.
    pub fn drop_seq(&mut self, i: usize) {
        if let Some(s) = self.seqs[i].take() {
            for &p in s.pages.iter().rev() {
                self.release(p);
            }
            if let Some(r) = s.res {
                self.res_owner[r] = None;
                // L-041: this resident slot's id keys cache tags; the next owner must not inherit
                // the dropped sequence's cells (shared Rc: drop_seq has no Engine borrow)
                if let Some(q) = &self.qepoch {
                    q.bump(r);
                }
            }
            for c in s.ckpts {
                if let Some(d) = c.dsnap {
                    self.dsnap_bytes -= d.bytes.len();
                }
            }
            if let Some((_, d)) = s.dsnap_end {
                self.dsnap_bytes -= d.bytes.len();
            }
            if let Some(p) = s.parked {
                for pp in p.pages {
                    match pp {
                        PPage::Host(h) => self.unpin(h),
                        PPage::Resident(pg) => self.release(pg),
                    }
                }
            }
        }
    }

    /// All `Short` checkpoints of sequence `i` are gone: they are only valid while the sequence holds the
    /// resident slot they were saved from (the SWA ring slack and the conv rewind depend on it).
    fn drop_short_ckpts(&mut self, i: usize) {
        let mut freed_dsnap = 0usize;
        let s = self.seq_mut(i);
        s.ckpts.retain(|c| {
            if matches!(c.kind, CkptKind::Short { .. }) {
                if let Some(d) = &c.dsnap {
                    freed_dsnap += d.bytes.len();
                }
                false
            } else {
                true
            }
        });
        self.dsnap_bytes -= freed_dsnap;
    }

    /// Drop one checkpoint (pageable bytes released by `Drop`; drafter bytes stay accounted).
    fn drop_ckpt(&mut self, i: usize, j: usize) {
        let c = self.seq_mut(i).ckpts.remove(j);
        if let Some(d) = c.dsnap {
            self.dsnap_bytes -= d.bytes.len();
        }
    }

    /// Live pageable bytes: every sequence's checkpoints (both kinds), `dstate`, parked state and QSA
    /// streams. QSA streams are deduplicated by pointer (a `fork` shares its branch-point snapshot `Rc` with
    /// the checkpoint it came from), so a shared snapshot counts once.
    pub fn state_used(&self) -> usize {
        let mut sum = 0usize;
        let mut qsa_ptrs: Vec<*const QsaSnap> = vec![];
        let qsa = |s: &Option<Rc<QsaSnap>>, sum: &mut usize, ptrs: &mut Vec<*const QsaSnap>| {
            if let Some(q) = s {
                let p = Rc::as_ptr(q);
                if !ptrs.contains(&p) {
                    ptrs.push(p);
                    *sum += q.byte_len();
                }
            }
        };
        for s in self.seqs.iter().flatten() {
            for c in &s.ckpts {
                sum += c.kind.bytes();
                qsa(&c.qsa, &mut sum, &mut qsa_ptrs);
            }
            if let Some(d) = &s.dstate {
                sum += d.byte_len();
            }
            if let Some(p) = &s.parked {
                sum += p.state.byte_len();
            }
            qsa(&s.qsa, &mut sum, &mut qsa_ptrs);
        }
        sum
    }

    /// Eviction cascade until the new state fits the budget (**best effort**: a checkpoint is never
    /// hard-refused - the sequence-count caps bound the total anyway). `asker` = the sequence about to save
    /// (its own oldest intermediate checkpoint is the last resort), `usize::MAX` for moves (detach / park).
    fn enforce_state_budget(&mut self, asker: usize) {
        let mut guard = 0usize;
        while self.state_used() > self.state_cap && guard < 4096 {
            guard += 1;
            let freed = match self.evict_step(asker) {
                Some(f) => f,
                None => break,
            };
            if freed == 0 {
                break;
            }
        }
    }

    /// One cascade step over the current state. Returns the freed bytes, or `None` when nothing is evictable.
    fn evict_step(&mut self, asker: usize) -> Option<usize> {
        let base = Instant::now();
        let cands: Vec<EvictSeq> = self
            .seqs
            .iter()
            .map(|s| match s {
                Some(s) => EvictSeq {
                    busy: s.busy,
                    lru: base.saturating_duration_since(s.last_used).as_micros() as u64,
                    ck: s.ckpts.iter().map(|c| (c.pos, c.kind.bytes())).collect(),
                },
                None => EvictSeq { busy: true, lru: 0, ck: vec![] },
            })
            .collect();
        let (i, j) = evict_victim(&cands, asker)?;
        let freed = cands[i].ck[j].1;
        self.drop_ckpt(i, j);
        Some(freed)
    }

    /// The highest `Full` checkpoint position of sequence `i` (the 2048-position spacing of automatic
    /// `Full` checkpoints is judged against this).
    pub fn last_full_pos(&self, i: usize) -> Option<usize> {
        self.seq(i).ckpts.iter().filter(|c| c.kind.is_full()).map(|c| c.pos).max()
    }

    /// Whether checkpoint `c` of sequence `i` can rewind it **right now**.
    ///
    /// `Full` is always eligible (state + QSA stream come from host RAM; pages are the sequence's own).
    /// `Short` needs all of: the sequence still owns the slot the snapshot was taken on (`res_slot` - ring
    /// slack and conv rewind are per-slot), the rewind `d = tokens.len() - c.pos` fits the SWA ring slack
    /// (`Engine::ring_slack`) and the KVarN tail cycle slack, and - with QSA - the slot's indexer stream is
    /// still armed through `c.pos` (a stream that went dense in the meantime left block-key holes; the saved
    /// hidden tail only makes the rewind bit-exact while block appends stayed seamless).
    pub fn ckpt_eligible(&self, e: &Engine, i: usize, c: &Ckpt) -> bool {
        let s = self.seq(i);
        match &c.kind {
            CkptKind::Full { .. } => true,
            CkptKind::Short { sealed, res_slot, .. } => {
                let d = s.tokens.len().saturating_sub(c.pos);
                s.res == Some(*res_slot)
                    && d <= e.ring_slack()
                    && e.tail_rewind_safe(sealed, c.pos, d)
                    && (!e.qsa_enabled() || {
                        let (f, armed) = e.qsa_stream(*res_slot);
                        armed && (f as usize) >= c.pos
                    })
            }
        }
    }

    /// The best checkpoint position `<= pos` that sequence `i` could roll back to **right now** (either
    /// kind, eligibility per `ckpt_eligible`); `None` when only a full reset is possible.
    pub fn best_rewind(&self, e: &Engine, i: usize, pos: usize) -> Option<usize> {
        self.seq(i)
            .ckpts
            .iter()
            .filter(|c| c.pos <= pos && self.ckpt_eligible(e, i, c))
            .max_by_key(|c| c.pos)
            .map(|c| c.pos)
    }

    fn pin(&mut self, h: usize) {
        self.hrefs[h] += 1;
    }
    /// Drop one pin; free the host slot once the last holder lets go. Pins: one "dedup" pin per live
    /// `hpage_of` entry (kept while the pool page id is alive, so a slot serving as the dedup copy survives
    /// unpark of its first owner) + one per parked holder.
    fn unpin(&mut self, h: usize) {
        self.hrefs[h] -= 1;
        if self.hrefs[h] == 0 {
            self.hpages.give(h);
        }
    }

    /// Release the pages beyond position `len` and truncate the token list. A shared page that will receive new
    /// positions (the partial last page) is replaced by a private copy.
    pub fn truncate(&mut self, e: &Engine, i: usize, len: usize) -> Result<()> {
        if std::env::var("CHERRY_KV_DEBUG").is_ok() {
            eprintln!("kv: truncate seq {i} -> {len} (was {}, res {:?})", self.seqs[i].as_ref().unwrap().tokens.len(), self.seqs[i].as_ref().unwrap().res);
        }
        let mut freed_dsnap = 0usize;
        let keep = len.div_ceil(PAGE);
        // Pre-allocate and copy any COW partial page BEFORE mutating tokens/ckpts/pages,
        // so a failed COW allocation can never leave a shortened sequence writing into a shared page.
        let cow_page = if len % PAGE != 0 {
            let last = self.seq(i).pages[keep - 1];
            if self.refs[last as usize] > 1 {
                let np = self.alloc_page().ok_or_else(|| anyhow::anyhow!("KV pool exhausted (copy on write)"))?;
                if let Err(err) = e.copy_page(last, np) {
                    self.free_pages.push(np);
                    return Err(err);
                }
                Some((last, np))
            } else {
                None
            }
        } else {
            None
        };
        let s = self.seqs[i].as_mut().unwrap();
        s.tokens.truncate(len);
        s.spans.retain(|&(st, n, _)| st as usize + n as usize <= len);
        // L-017: the QSA indexer stream resumes at the new length (appends past it get overwritten when
        // the stream revisits those positions; same staleness rule as the L-009 metadata below)
        if let Some(r) = s.res {
            e.qsa_advance(r, len as u32);
            // B1: the truncated positions' sel rows describe tokens that no longer exist
            e.set_sel_row(r, None);
            // L-041: the truncated positions regenerate their pool cells (and the sealed frontiers
            // drop with the snapshot restores that follow): everything cached at the old epoch dies
            e.qsa_cache_bump(r);
        }
        // L-009: sparse block metadata covering positions >= len is stale (their pool cells get rewritten);
        // blocks fully below len hold unchanged tokens
        if let (Some(r), Some(sp)) = (s.res, e.card.sparse.as_ref()) {
            let hi = (len / 32) as u32;
            for slot in 0..8 {
                if sp.meta_end.read::<u32>(r * 8 + slot, 1)[0] > hi {
                    sp.meta_end.write(r * 8 + slot, &[hi]);
                }
            }
        }
        let extra: Vec<u32> = s.pages.drain(keep.min(s.pages.len())..).collect();
        // L-014: checkpoints past the new length (and their drafter / QSA snapshots) die with the positions
        s.ckpts.retain(|c| {
            if c.pos > len {
                freed_dsnap += c.dsnap.as_ref().map_or(0, |d| d.bytes.len());
                false
            } else {
                true
            }
        });
        if s.dsnap_end.as_ref().is_some_and(|(p, _)| *p > len) {
            freed_dsnap += s.dsnap_end.take().unwrap().1.bytes.len();
        }
        // Bump generation on truncate so any pre-truncate async drafter snapshot or hot dseq tag is invalidated.
        let ng = self.next_gen;
        self.next_gen = self.next_gen.wrapping_add(1);
        s.gen = ng;
        self.dsnap_bytes -= freed_dsnap;
        for p in extra.into_iter().rev() {
            self.release(p);
        }
        if let Some((last, np)) = cow_page {
            self.release(last);
            *self.seq_mut(i).pages.last_mut().unwrap() = np;
            if let Some(r) = self.seq(i).res {
                e.set_pages(r, &self.seq(i).pages);
            }
        }
        Ok(())
    }

    /// A new resident sequence (slot `r`) sharing the first `pos` tokens of sequence `src`, from `src`'s checkpoint
    /// at exactly `pos`: full pages are shared, the partial page is copied, ring + conv come from the checkpoint.
    /// `src` may be resident or detached (L-011: a detached source keeps its pages in the pool, so forking a
    /// tool-waiting agent costs one page copy + one state copy, no page traffic).
    pub fn fork(&mut self, e: &Engine, src: usize, pos: usize, r: usize) -> Result<usize> {
        // cross-slot restore needs a `Full` snapshot: `Short` checkpoints never fork
        let state = self
            .seq(src)
            .ckpts
            .iter()
            .find(|c| c.pos == pos && c.kind.is_full())
            .map(|c| match &c.kind {
                CkptKind::Full { state } => state.clone(),
                CkptKind::Short { .. } => unreachable!(),
            })
            // L-011 C3: a detached source's end-of-turn state lives in `dstate` (the snapshot, moved
            // there by `detach_slot`); forking at the detached sequence's length uses it without consuming it
            .or_else(|| {
                if pos == self.seq(src).tokens.len() && self.seq(src).res.is_none() {
                    self.seq(src).dstate.clone()
                } else {
                    None
                }
            })
            .ok_or_else(|| anyhow::anyhow!("no checkpoint at {pos}"))?;
        // L-021: inherit the indexer stream at the branch point. A checkpoint carries its own snapshot;
        // otherwise a resident source can donate one by device copy (no dense pass over a host pool).
        let qsa = self.seq(src).ckpts.iter().find(|c| c.pos == pos).and_then(|c| c.qsa.clone())
            .or_else(|| self.seq(src).qsa.clone().filter(|_| pos == self.seq(src).tokens.len() && self.seq(src).res.is_none()));
        ensure!(self.seq(src).parked.is_none() && !self.seq(src).pages.is_empty(), "fork source {src} is parked or page-less");
        let full = pos / PAGE;
        // Validate / allocate fallible resources BEFORE mutating refs[], free_pages, seqs, or dsnap_bytes.
        if pos % PAGE != 0 {
            ensure!(!self.free_pages.is_empty(), "KV pool exhausted (fork)");
        }
        let qsa = match qsa {
            Some(s) => Some(s),
            None if e.qsa_enabled() => Some(self.qsa_snapshot_at(e, src, pos)?),
            None => None,
        };
        let mut pages: Vec<u32> = self.seq(src).pages[..full].to_vec();
        if pos % PAGE != 0 {
            let sp = self.seq(src).pages[full];
            let np = self.alloc_page().ok_or_else(|| anyhow::anyhow!("KV pool exhausted (fork)"))?;
            if let Err(err) = e.copy_page(sp, np) {
                self.free_pages.push(np);
                return Err(err);
            }
            pages.push(np);
        }
        for &p in &pages[..full] {
            self.refs[p as usize] += 1;
        }
        let tokens = self.seq(src).tokens[..pos].to_vec();
        let d = self.new_seq();
        let spans: Vec<(u32, u32, u64)> = self.seq(src).spans.iter().filter(|&&(st, n, _)| st as usize + n as usize <= pos).cloned().collect();
        // L-014: the fork inherits the drafter snapshot of its branch point (checkpoint-carried, or the
        // source's end-of-turn one when branching at its exact length), so speculation can resume on it.
        let dsnap = self.seq(src).ckpts.iter().find(|c| c.pos == pos).and_then(|c| c.dsnap.clone()).or_else(|| {
            self.seq(src).dsnap_end.clone().filter(|(p, _)| *p == pos).map(|(_, d)| d)
        });
        let dsnap = match dsnap {
            Some(sn) if self.reserve_dsnap(sn.bytes.len()) => Some((pos, sn)),
            _ => None,
        };
        if let Some((_, sn)) = &dsnap {
            self.dsnap_bytes += sn.bytes.len();
        }
        {
            let s = self.seq_mut(d);
            s.tokens = tokens;
            s.spans = spans;
            s.pages = pages;
            s.dsnap_end = dsnap;
            s.qsa = qsa;
        }
        self.attach(e, d, r)?;
        e.restore_state_snap(r, &state)?;
        Ok(d)
    }

    /// Make sure sequence `i` has pages for positions up to `len` (exclusive).
    /// L-041 (invariant 6): appending pages must NEVER bump the cache epoch - the whole design rests
    /// on appends only ever writing cells above the sealed frontier, which no tag can name yet.
    pub fn reserve(&mut self, e: &Engine, i: usize, len: usize) -> Result<()> {
        let need = len.div_ceil(PAGE);
        ensure!(need <= MAXPAGES, "context limit: {len} tokens exceeds {} per sequence", MAXPAGES * PAGE);
        let mut grown = false;
        while self.seq(i).pages.len() < need {
            let p = match self.alloc_page() {
                Some(p) => p,
                None => bail!("KV pool exhausted"),
            };
            self.seq_mut(i).pages.push(p);
            grown = true;
        }
        if grown {
            if let Some(r) = self.seq(i).res {
                e.set_pages(r, &self.seq(i).pages);
            }
        }
        Ok(())
    }

    pub fn free_res(&self) -> Option<usize> {
        self.res_owner.iter().position(|o| o.is_none())
    }

    /// Checkpoint the state of resident sequence `i` at its current length (oldest dropped beyond the cap).
    pub fn checkpoint(&mut self, e: &Engine, i: usize) -> Result<bool> {
        let pos = self.seq(i).tokens.len();
        let r = match self.seq(i).res {
            Some(r) => r,
            None => return Ok(false),
        };
        if self.seq(i).ckpts.iter().any(|c| c.pos == pos && c.kind.is_full()) {
            return Ok(true);
        }
        // A `Full` at `pos` subsumes any `Short` at the same position (and the reverse: see `checkpoint_short`)
        self.drop_ckpts_where(i, |c| c.pos == pos && !c.kind.is_full());
        // Never hard-refused: run the byte-budget eviction cascade first; if the cascade cannot free enough
        // (everything busy / single-checkpoint), the save still goes through - the per-sequence caps and the
        // sequence cap bound the total.
        self.enforce_state_budget(i);
        let state = Rc::new(e.save_state_snap(r, pos)?);
        // L-021: a fork / takeover at this checkpoint re-arms its slot from this snapshot.
        let qsa = self.qsa_snapshot(e, i, pos)?;
        // L-025 F-A: past the depth cap (default 8192) skip the 2.1 KiB/token snapshot entirely; a fork there
        // resumes plain decode, exactly as it already did once the 128 MiB per-snapshot cap kicked in (~60k).
        let dsnap = if pos <= dsnap_ckpt_max() as usize
            && e.spec.map_or(false, |sp| sp.res == r && sp.dlen == pos)
        {
            e.drafter_snap(pos)?
        } else {
            None
        };
        let dsnap = match dsnap {
            Some(sn) if self.reserve_dsnap(sn.bytes.len()) => Some(sn),
            Some(_) => None,
            None => None,
        };
        if let Some(sn) = &dsnap {
            self.dsnap_bytes += sn.bytes.len();
        }
        {
            let s = self.seq_mut(i);
            s.ckpts.push(Ckpt { pos, kind: CkptKind::Full { state }, dsnap, qsa });
            s.ckpts.sort_by_key(|c| c.pos);
        }
        // the per-sequence `Full` cap: drop the oldest `Full` (the newest is always kept)
        let cap = self.ckpts_per_seq;
        while self.seq(i).ckpts.iter().filter(|c| c.kind.is_full()).count() > cap {
            let j = self.seq(i).ckpts.iter().position(|c| c.kind.is_full()).unwrap();
            self.drop_ckpt(i, j);
        }
        Ok(true)
    }

    /// The cheap (`3.66` - `4.8 MiB`, sub-millisecond) conv-only checkpoint at the sequence's current length:
    /// an instant same-slot rewind for at most `Engine::ring_slack()` positions (mid-turn interrupts,
    /// takeovers right after a turn start). Skipped on a disarmed QSA stream (the rewind it enables could
    /// never be bit-exact); superseded by a `Full` checkpoint at the same position.
    pub fn checkpoint_short(&mut self, e: &Engine, i: usize) -> Result<bool> {
        let pos = self.seq(i).tokens.len();
        let Some(r) = self.seq(i).res else { return Ok(false) };
        if self.seq(i).ckpts.iter().any(|c| c.pos == pos) {
            return Ok(true);
        }
        if e.qsa_enabled() {
            let (f, armed) = e.qsa_stream(r);
            if !armed || (f as usize) < pos {
                return Ok(false);
            }
        }
        self.enforce_state_budget(i);
        let snap = e.save_short_snap(r, pos)?;
        // the per-sequence `Short` cap: drop the oldest `Short`
        while self.seq(i).ckpts.iter().filter(|c| !c.kind.is_full()).count() >= self.short_per_seq {
            let j = self.seq(i).ckpts.iter().position(|c| !c.kind.is_full()).unwrap();
            self.drop_ckpt(i, j);
        }
        let s = self.seq_mut(i);
        s.ckpts.push(Ckpt {
            pos,
            kind: CkptKind::Short { conv: snap.conv, sealed: snap.sealed, qsa_tail: snap.qsa_tail, res_slot: r },
            dsnap: None,
            qsa: None,
        });
        s.ckpts.sort_by_key(|c| c.pos);
        Ok(true)
    }

    /// Drop every checkpoint matching `pred`, keeping drafter-byte accounting.
    fn drop_ckpts_where(&mut self, i: usize, pred: impl Fn(&Ckpt) -> bool) {
        let mut freed = 0usize;
        let s = self.seq_mut(i);
        s.ckpts.retain(|c| {
            if pred(c) {
                freed += c.dsnap.as_ref().map_or(0, |d| d.bytes.len());
                false
            } else {
                true
            }
        });
        self.dsnap_bytes -= freed;
    }

    /// L-014: room for a new drafter snapshot of `need` bytes under the global cap, dropping the snapshots of
    /// the least recently used idle sequences first (never the sequence asking). False if the cap cannot free.
    fn reserve_dsnap(&mut self, need: usize) -> bool {
        while self.dsnap_bytes + need > self.dsnap_cap {
            let victim = self
                .seqs
                .iter()
                .enumerate()
                .filter_map(|(i, s)| s.as_ref().map(|s| (i, s)))
                .filter(|(_, s)| !s.busy && (s.dsnap_end.is_some() || s.ckpts.iter().any(|c| c.dsnap.is_some())))
                .min_by_key(|(_, s)| s.last_used)
                .map(|(i, _)| i);
            let Some(v) = victim else { return false };
            let mut freed = 0usize;
            {
                let s = self.seq_mut(v);
                if let Some((_, d)) = s.dsnap_end.take() {
                    freed += d.bytes.len();
                } else if let Some(c) = s.ckpts.iter_mut().find(|c| c.dsnap.is_some()) {
                    freed += c.dsnap.take().unwrap().bytes.len();
                }
            }
            self.dsnap_bytes -= freed;
        }
        true
    }

    /// L-014: the drafter KV snapshot for sequence `i` at exactly position `pos` (the end-of-turn one or a
    /// checkpoint-carried one), if kept.
    pub fn dsnap_at(&self, i: usize, pos: usize) -> Option<DraftSnap> {
        let s = self.seq(i);
        if let Some((p, d)) = &s.dsnap_end {
            if *p == pos {
                return Some(d.clone());
            }
        }
        s.ckpts.iter().find(|c| c.pos == pos).and_then(|c| c.dsnap.clone())
    }

    /// L-014: store the end-of-turn drafter snapshot of sequence `i` (replacing any older one), budgeted by
    /// the global cap.
    pub fn set_dsnap_end(&mut self, i: usize, sn: DraftSnap) {
        let new = sn.bytes.len();
        if !self.reserve_dsnap(new) {
            return;
        }
        if let Some((_, old)) = self.seq_mut(i).dsnap_end.replace((sn.pos, sn)) {
            self.dsnap_bytes -= old.bytes.len();
        }
        self.dsnap_bytes += new;
    }

    /// Roll resident sequence `i` back to the best **eligible** checkpoint at or before `pos` (the hybrid-cache
    /// overhaul: the deepest eligible checkpoint of either kind - a same-slot `Short` rewind is the cheap
    /// path, a `Full` restore works at any depth); returns the new length (0 when there is none). Callers
    /// taking over a **fresh** (empty) sequence must have zeroed their slot themselves (`Engine::reset_res`),
    /// which keeps this whole path `&Engine`-clean for the L-011 park flows.
    pub fn rollback(&mut self, e: &Engine, i: usize, pos: usize) -> Result<usize> {
        let r = self.seq(i).res.expect("rollback of a non-resident sequence");
        if std::env::var("CHERRY_KV_DEBUG").is_ok() {
            let ck = self.best_rewind(e, i, pos);
            eprintln!("kv: rollback seq {i} res {r} pos {pos} len {} ckpt {ck:?}", self.seq(i).tokens.len());
        }
        let best = self
            .seq(i)
            .ckpts
            .iter()
            .enumerate()
            .filter(|(_, c)| c.pos <= pos && self.ckpt_eligible(e, i, c))
            .max_by_key(|(_, c)| c.pos)
            .map(|(_, c)| (c.pos, matches!(c.kind, CkptKind::Short { .. })));
        match best {
            Some((p, short)) if p > 0 => {
                // Truncate (and allocate any COW partial page) before overwriting resident state, so an OOM
                // cannot leave the resident GPU state rolled back while `tokens`/`pages` still reflect the old length.
                self.truncate(e, i, p)?;
                let ck = &self.seq(i).ckpts.iter().find(|c| c.pos == p).expect("checkpoint survived its own truncate");
                if short {
                    // conv-only rewind: rings / tail ring / pool / QSA block keys stay in place, `truncate`
                    // already re-set the QSA frontier to `p` and the sparse `meta_end`; restore `conv` +
                    // `sealed` (+ the straddling-block hidden tail) around it.
                    let CkptKind::Short { conv, sealed, qsa_tail, .. } = &ck.kind else { unreachable!() };
                    e.restore_short_snap(r, &ShortSnap { pos: p, conv: conv.clone(), sealed: *sealed, qsa_tail: qsa_tail.clone() })?;
                    return Ok(p);
                }
                let CkptKind::Full { state } = &ck.kind else { unreachable!() };
                e.restore_state_snap(r, state)?;
                // L-021: restore the indexer keys/tail of the checkpoint we rolled back to, not the
                // stale stream of the longer prefix; there is no dense fallback on a host pool.
                if let Some(s) = ck.qsa.clone() {
                    e.qsa_restore(r, &s)?;
                } else if e.qsa_enabled() {
                    e.qsa_disarm(r);
                }
                Ok(p)
            }
            _ => {
                ensure!(self.seq(i).tokens.is_empty(), "rollback below the oldest checkpoint of a non-fresh sequence");
                self.truncate(e, i, 0)?;
                Ok(0)
            }
        }
    }

    /// Give sequence `i` a resident slot (it must not be parked or already resident). A detached sequence's
    /// rings + conv + live tail are restored from its `dstate` snapshot (L-011 C3); a fresh sequence starts
    /// with zero conv history.
    pub fn attach(&mut self, e: &Engine, i: usize, r: usize) -> Result<()> {
        if std::env::var("CHERRY_KV_DEBUG").is_ok() {
            eprintln!("kv: attach seq {i} len {} -> res {r} (dstate {:?})", self.seq(i).tokens.len(), self.seq(i).dstate.as_ref().map(|s| s.pos));
        }
        ensure!(self.res_owner[r].is_none() && self.seq(i).res.is_none() && self.seq(i).parked.is_none());
        let d = self.seq_mut(i).dstate.take();
        self.res_owner[r] = Some(i);
        self.seq_mut(i).res = Some(r);
        e.set_pages(r, &self.seq(i).pages);
        // L-041: the slot now answers for a different page set (or a recycled slot answers for this
        // sequence): the previous epoch's cells must not match - fork / unpark ride through here too
        e.qsa_cache_bump(r);
        // (a brand-new sequence's zeroing is the caller's job: `Engine::reset_res`)
        // L-009: a (re)attached non-empty sequence owns the pool cells below its length: block metadata for
        // the full blocks below it is valid; anything beyond must be (re)written as the sequence grows
        if let Some(sp) = e.card.sparse.as_ref() {
            let hi = (self.seq(i).tokens.len() / 32) as u32;
            for slot in 0..8 {
                sp.meta_end.write(r * 8 + slot, &[hi]);
            }
        }
        if let Some(state) = d {
            e.restore_state_snap(r, &state)?;
        }
        self.qsa_restore_seq(e, i, r)?;
        Ok(())
    }

    /// L-011 C3 level 1: give up resident slot `res` for sequence `i`, keeping its full-attention pages in the
    /// VRAM pool (detached). The trimmed state goes to a pageable snapshot (`dstate`); if a `Full` checkpoint
    /// already covers the sequence's exact length (the usual end-of-turn case) that snapshot **becomes**
    /// `dstate` and no GPU->host DMA is issued at all. The state move cannot starve (pageable RAM, best-effort
    /// budget), so this only fails on GPU errors. All `Short` checkpoints die with the slot they rode on.
    pub fn detach_slot(&mut self, e: &Engine, i: usize) -> Result<bool> {
        let r = match self.seq(i).res {
            Some(r) => r,
            None => return Ok(true),
        };
        if std::env::var("CHERRY_KV_DEBUG").is_ok() {
            eprintln!("kv: detach seq {i} res {r} len {}", self.seq(i).tokens.len());
        }
        let pos = self.seq(i).tokens.len();
        let state = self.take_end_state(e, i, r)?;
        // L-021: save the indexer stream while the sequence still owns its resident slot.
        let qsa = match self.qsa_snapshot(e, i, pos) { Ok(s) => s, Err(err) => { eprintln!("qsa: snapshot failed on detach: {err:#}"); None } };
        self.seq_mut(i).dstate = Some(state);
        self.seq_mut(i).qsa = qsa;
        self.drop_short_ckpts(i);
        self.seq_mut(i).res = None;
        self.res_owner[r] = None;
        // L-041: the resident slot leaves this sequence's ownership: bump so its cache cells die with
        // the hand-off (attach bumps on the next owner too; belt and braces per the bookkeeping table)
        e.qsa_cache_bump(r);
        Ok(true)
    }

    /// The `Full` snapshot to carry sequence `i`'s end-of-turn state: the checkpoint at the exact length is
    /// moved out of the list zero-copy (its drafter snapshot moves to `dsnap_end`, the end-of-turn resume
    /// point); otherwise the trimmed state is saved from the resident slot right now.
    fn take_end_state(&mut self, e: &Engine, i: usize, r: usize) -> Result<Rc<StateSnap>> {
        if let Some(j) = self.seq(i).ckpts.iter().position(|c| c.pos == self.seq(i).tokens.len() && c.kind.is_full()) {
            let c = self.seq_mut(i).ckpts.remove(j);
            if let Some(d) = c.dsnap {
                if let Some((_, old)) = self.seq_mut(i).dsnap_end.replace((c.pos, d)) {
                    self.dsnap_bytes -= old.bytes.len();
                }
            }
            match c.kind {
                CkptKind::Full { state } => Ok(state),
                CkptKind::Short { .. } => unreachable!(),
            }
        } else {
            self.enforce_state_budget(usize::MAX);
            Ok(Rc::new(e.save_state_snap(r, self.seq(i).tokens.len())?))
        }
    }

    /// Pool pages of sequence `i` a full park would have to copy to host RAM: private (`refs == 1`, so the park
    /// releases them) with no live dedup slot. Shared pages never need a host copy (L-011 C4).
    fn page_host_need(&self, i: usize) -> usize {
        self.seq(i)
            .pages
            .iter()
            .filter(|&&p| self.refs[p as usize] == 1 && self.hpage_of[p as usize].is_none())
            .count()
    }

    /// One park step over the pages of a (resident or detached) sequence whose `pages` list was just taken:
    /// `refs > 1` pages stay in the pool pinned; `refs == 1` pages are copied to host slots when no dedup slot
    /// holds them yet, otherwise the slot is pinned without DMA. Returns the (pool page, host slot) pairs that
    /// still need a device->host copy.
    fn park_pages(&mut self, pages: &[u32], out: &mut Vec<PPage>) -> Result<Vec<(u32, usize)>> {
        let mut need_dma = vec![];
        for &p in pages {
            if self.refs[p as usize] > 1 {
                // shared prefix page: stays in VRAM, pinned for this sequence (never copied or duplicated)
                out.push(PPage::Resident(p));
                continue;
            }
            match self.hpage_of[p as usize] {
                Some(h) => {
                    self.pin(h); // dedup: another park already stored this page's content
                    out.push(PPage::Host(h));
                }
                None => {
                    let h = self.hpages.take().ok_or_else(|| anyhow::anyhow!("host page slots exhausted"))?;
                    self.hpage_of[p as usize] = Some(h);
                    self.pin(h); // dedup pin, released when the pool id dies (see release)
                    self.pin(h); // parked sequence pin, released by unpark / drop_seq
                    need_dma.push((p, h));
                    out.push(PPage::Host(h));
                }
            }
        }
        Ok(need_dma)
    }

    /// L-011 C3 level 2: demote a **detached** sequence's pages from the VRAM pool to host RAM. Its state is
    /// already a pageable snapshot in `dstate`: no state DMA is issued; the snapshot moves to `parked.state`.
    pub fn park_detached(&mut self, e: &Engine, i: usize) -> Result<bool> {
        {
            let s = self.seq(i);
            if s.res.is_some() || s.parked.is_some() || s.dstate.is_none() {
                return Ok(false);
            }
        }
        if self.hpages.free() < self.page_host_need(i) {
            return Ok(false);
        }
        let pages: Vec<u32> = std::mem::take(&mut self.seq_mut(i).pages);
        let st = self.seq_mut(i).dstate.take().unwrap();
        let mut out: Vec<PPage> = vec![];
        let need = self.park_pages(&pages, &mut out)?;
        let regions: Vec<(u32, Slice)> = need.iter().map(|&(p, h)| (p, self.hpages.slice(h, 1))).collect();
        // single batched submission, one fence (L-011 C2)
        e.copy_pages_state(&regions, true)?;
        // pages kept in VRAM as `PPage::Resident` still hold this sequence's reference (that is the pin)
        let privs: Vec<u32> = pages.iter().copied().filter(|&p| self.refs[p as usize] == 1).collect();
        for p in privs {
            self.release(p);
        }
        self.seq_mut(i).parked = Some(Parked { pages: out, state: st });
        Ok(true)
    }

    /// Park resident sequence `i` in host memory: the trimmed state goes to a pageable snapshot (zero-copy
    /// from a `Full` checkpoint at the exact length when one exists), the pages are copied out in **one
    /// batched submission** (L-011 C2) and released. Shared pages (`refs > 1`) are never copied: they stay in
    /// the pool, pinned, and their pool page ids double as the host-side dedup key (L-011 C4). Only host
    /// *page* slots can still refuse a park; the state move cannot starve. All `Short` checkpoints die with
    /// the slot they rode on.
    pub fn park(&mut self, e: &Engine, i: usize) -> Result<bool> {
        let r = match self.seq(i).res {
            Some(r) => r,
            None => {
                if self.seq(i).dstate.is_some() {
                    return self.park_detached(e, i);
                }
                return Ok(true);
            }
        };
        if self.hpages.free() < self.page_host_need(i) {
            return Ok(false);
        }
        let state = self.take_end_state(e, i, r)?;
        // L-021: save the stream after the preconditions pass, while the sequence still owns its slot.
        let qsa = match self.qsa_snapshot(e, i, self.seq(i).tokens.len()) { Ok(s) => s, Err(err) => { eprintln!("qsa: snapshot failed on park: {err:#}"); None } };
        let pages: Vec<u32> = std::mem::take(&mut self.seq_mut(i).pages);
        let mut out: Vec<PPage> = vec![];
        let need = self.park_pages(&pages, &mut out)?;
        let regions: Vec<(u32, Slice)> = need.iter().map(|&(p, h)| (p, self.hpages.slice(h, 1))).collect();
        // one command buffer, one fence for all page regions (L-011 C2); the state was captured above
        e.copy_pages_state(&regions, true)?;
        // `PPage::Resident` pages keep this sequence's reference (the pin); the private ones are released
        let privs: Vec<u32> = pages.iter().copied().filter(|&p| self.refs[p as usize] == 1).collect();
        for p in privs {
            self.release(p);
        }
        self.seq_mut(i).parked = Some(Parked { pages: out, state });
        self.seq_mut(i).qsa = qsa;
        self.drop_short_ckpts(i);
        self.seq_mut(i).res = None;
        self.res_owner[r] = None;
        // L-041: park releases the resident slot (unpark re-attaches through attach's bump anyway)
        e.qsa_cache_bump(r);
        Ok(true)
    }

    /// Bring parked sequence `i` back into resident slot `r`: private pages are restored from host memory in a
    /// single batched submission (L-011 C2), pinned shared pages are re-attached with zero PCIe traffic, and
    /// the pageable state snapshot lands afterwards.
    pub fn unpark(&mut self, e: &Engine, i: usize, r: usize) -> Result<()> {
        let npriv = self
            .seq(i)
            .parked
            .as_ref()
            .expect("unpark of a sequence that is not parked")
            .pages
            .iter()
            .filter(|p| matches!(p, PPage::Host(_)))
            .count();
        ensure!(self.free_pages.len() >= npriv, "KV pool exhausted while restoring a parked sequence");
        let parked = self.seq_mut(i).parked.take().unwrap();
        let mut pages: Vec<u32> = vec![];
        let mut regions: Vec<(u32, Slice)> = vec![];
        let mut hosts: Vec<usize> = vec![];
        for pp in &parked.pages {
            match pp {
                PPage::Resident(p) => pages.push(*p),
                PPage::Host(h) => {
                    let pg = self.alloc_page().unwrap();
                    regions.push((pg, self.hpages.slice(*h, 1)));
                    hosts.push(*h);
                    pages.push(pg);
                }
            }
        }
        self.attach(e, i, r)?;
        self.seq_mut(i).pages = pages;
        e.set_pages(r, self.seq(i).pages.as_slice());
        // one command buffer, one fence (L-011 C2), then the trimmed state on top
        e.copy_pages_state(&regions, false)?;
        e.restore_state_snap(r, &parked.state)?;
        for h in hosts {
            self.unpin(h);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn idle(lru: u64, ck: Vec<(usize, usize)>) -> EvictSeq {
        EvictSeq { busy: false, lru, ck }
    }

    /// The L-014 starvation regression (the hybrid-cache overhaul's anti-starvation cascade): a crowd of tiny
    /// helper sequences must absorb the eviction pressure before a busy main session loses anything, and a
    /// helper never loses its **latest** checkpoint while another still holds two.
    #[test]
    fn evict_victim_never_starves_the_busy_session() {
        // 10 idle helpers, 2 checkpoints each (distinct ages), plus a busy 100k-token main session; the
        // asker is a fresh sequence with no checkpoints of its own
        let mut cands: Vec<EvictSeq> = (0..10)
            .map(|i| idle((i as u64 + 1) * 1_000_000, vec![(20 + i, 4 << 20), (40 + i, 4 << 20)]))
            .collect();
        cands.push(EvictSeq {
            busy: true,
            lru: 0,
            ck: (0..5).map(|k| ((k + 1) * 20_000, 8 << 20)).collect(),
        });
        let asker = cands.len(); // a sequence with nothing to drop: only rules 1 and 2 apply
        let busy = asker - 1;
        let mut taken = vec![0usize; asker];
        let mut drained = 0usize;
        while let Some((i, j)) = evict_victim(&cands, asker) {
            assert!(!cands[i].busy, "cascade evicted from a busy sequence");
            assert!(j < cands[i].ck.len());
            cands[i].ck.remove(j);
            taken[i] += 1;
            drained += 1;
            // intermediates before latest: the first drop of a helper leaves its latest (pos 40 + i) intact
            if i < 10 && taken[i] == 1 {
                assert_eq!(cands[i].ck, vec![(40 + i, 4 << 20)]);
            }
        }
        // rule 1 drains every helper to one checkpoint (LRU first), rule 2 spends the remainders
        // (smallest max pos first) - all 20 helper checkpoints, then nothing left
        assert_eq!(drained, 20);
        assert_eq!(cands[..10].iter().map(|s| s.ck.len()).sum::<usize>(), 0);
        assert_eq!(cands[busy].ck.len(), 5, "the busy session lost a checkpoint");
        // nothing evictable left -> None: the budget is exceeded rather than a needed checkpoint starved
        assert_eq!(evict_victim(&cands, asker), None);
        assert_eq!(evict_victim(&[], usize::MAX), None);
    }

    /// Rule 1 ordering: among sequences with >= 2 checkpoints the **oldest-used** goes first.
    #[test]
    fn evict_victim_picks_the_least_recently_used_helper() {
        let cands = vec![
            idle(10, vec![(50, 1), (60, 1)]),
            idle(999, vec![(30, 1), (31, 1)]), // oldest idle
            idle(500, vec![(40, 1), (41, 1)]),
        ];
        assert_eq!(evict_victim(&cands, usize::MAX), Some((1, 0)));
    }

    /// Rule 2: with no sequence holding >= 2 checkpoints, the one with the **smallest** checkpoint position
    /// loses its last one (a 20-token helper before a 100k-token session), age as tie-break (oldest first).
    #[test]
    fn evict_victim_spends_shallow_checkpoints_first() {
        let cands = vec![
            idle(10, vec![(98_975, 200 << 20)]),
            idle(5, vec![(21_331, 8 << 20)]),
            idle(7, vec![(20, 4 << 20)]),
            idle(9, vec![(20, 4 << 20)]), // same tiny max pos, older than seq 2
        ];
        assert_eq!(evict_victim(&cands, usize::MAX), Some((3, 0)));
        let cands = vec![
            idle(10, vec![(98_975, 200 << 20)]),
            idle(5, vec![(21_331, 8 << 20)]),
        ];
        assert_eq!(evict_victim(&cands, usize::MAX), Some((1, 0)));
    }

    /// Rule 3: the asker's own oldest checkpoint is the **last** resort (only with >= 2, so its latest -
    /// what detach / park roll through - survives), and `usize::MAX` (a move) never self-evicts.
    #[test]
    fn evict_victim_asker_fallback_is_last_and_safe() {
        let cands = vec![
            idle(10, vec![(20, 4 << 20)]),        // single checkpoint: rule 2 takes it first
            EvictSeq { busy: true, lru: 0, ck: vec![(30, 1), (31, 1), (32, 1)] }, // busy asker
        ];
        let mut c2 = cands.clone();
        assert_eq!(evict_victim(&c2, 1), Some((0, 0))); // idle remainder first despite busy asker
        c2[0].ck.clear();
        assert_eq!(evict_victim(&c2, 1), Some((1, 0))); // asker with >= 2 self-evicts its oldest
        assert_eq!(evict_victim(&c2, usize::MAX), None); // a move never touches the busy-only cands
        let single = vec![EvictSeq { busy: true, lru: 0, ck: vec![(30, 1)] }];
        assert_eq!(evict_victim(&single, 0), None); // the asker's only checkpoint is never dropped
    }

    #[test]
    fn ckpt_kind_accounting() {
        let s = StateSnap { pos: 5, n_swa: 5, tail_start: 0, tail_len: 0, sealed: [0; 8], bytes: vec![0u8; 10] };
        let f = CkptKind::Full { state: Rc::new(s) };
        assert!(f.is_full());
        assert_eq!(f.bytes(), 10);
        let k = CkptKind::Short { conv: vec![0u8; 79_872], sealed: [0; 8], qsa_tail: Some(vec![0u8; 1 << 20]), res_slot: 0 };
        assert!(!k.is_full());
        assert_eq!(k.bytes(), 79_872 + 32 + (1 << 20));
        let k2 = CkptKind::Short { conv: vec![0u8; 79_872], sealed: [0; 8], qsa_tail: None, res_slot: 0 };
        assert_eq!(k2.bytes(), 79_872 + 32);
    }
}
