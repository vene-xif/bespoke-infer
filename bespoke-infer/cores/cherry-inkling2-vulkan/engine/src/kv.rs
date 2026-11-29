//! Host-side KV bookkeeping (SPEC D4-D6): the elastic page pool (one page id = one pool page), sequence states
//! with their page lists, resident slots (ring set + conv state on the GPU), checkpoints (ring + conv copies in host
//! memory) and parked sequences (pages + state in host memory).
//!
//! L-011 (Stage 10/11) residency levels, cheapest first:
//! - **resident**: a resident slot `res` holds rings + conv in VRAM, pages live in the pool.
//! - **detached** (`res = None`, `dstate: Some`): the slot was handed to another sequence; the rings + conv were
//!   saved to a host state slot (`dstate`, possibly a checkpoint at the sequence's length: zero copy) and the full
//!   attention pages *stay in the VRAM pool*. Reattach costs one `copy_state` (~6 ms), no page traffic.
//! - **parked**: pages live in host page slots (or stay in the pool, pinned, while `refs > 1`: a shared prefix is
//!   never copied or duplicated, L-011 C4) and the state is in a host slot. Unpark restores pages with one batched
//!   submission and re-attaches pinned shared pages with zero PCIe traffic.

use crate::engine::{Engine, QsaSnap, MAXPAGES, PAGE};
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

pub struct Ckpt {
    pub pos: usize,
    pub slot: usize,
    /// L-014: the drafter's KV snapshot at this position, if the sequence was speculated at checkpoint time.
    /// A fork / takeover that resumes exactly here can re-attach speculation without re-prefilling.
    pub dsnap: Option<DraftSnap>,
    /// L-021: the QSA indexer stream at this position, so a fork / rollback can re-arm a host-pool slot.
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
    pub state: usize,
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
    /// L-011 C3: state slot holding rings + conv of a detached (page-resident) sequence; `res.is_none() &&
    /// parked.is_none()` and `pages` non-empty <=> detached.
    pub dstate: Option<usize>,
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

/// Which pool pages of a parked sequence already have a host copy that stays valid while the pool page id is
/// alive (`refs > 0`, i.e. held by a resident / detached sequence or pinned by another parked one). Dedup key =
/// pool page id: one parked holder stores the copy, everyone else pins the slot (L-011 C4).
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
    pub states: HostSlots,
    pub hpages: HostSlots,
    /// checkpoints kept per sequence
    pub ckpts_per_seq: usize,
    /// L-014: host bytes currently held by drafter snapshots (all sequences), and the global cap beyond which
    /// the LRU idle sequence's snapshots are dropped (one conversation's snapshots are ~5-20 MiB).
    pub dsnap_bytes: usize,
    pub dsnap_cap: usize,
    next_gen: u64,
    /// Recycled QSA snapshot buffers (prevents unbounded bump-only `host_arena` growth).
    qsa_free: Vec<QsaSnap>,
}

impl Kv {
    pub fn new(e: Rc<RefCell<Engine>>, nres: usize, state_slots: usize, host_pages: usize) -> Result<Kv> {
        let (npages, sb, pb) = (e.borrow().npages(), e.borrow().state_bytes(), e.borrow().page_bytes());
        // state slots: one chunk up front (they are taken with no slot left to fall back on); page slots: lazy
        let (g, arena) = (e.borrow().card.g.clone(), e.borrow().host_arena.clone());
        let states = HostSlots::new(g.clone(), arena.clone(), sb, state_slots, true)?;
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
            states,
            hpages,
            ckpts_per_seq: 3,
            dsnap_bytes: 0,
            dsnap_cap: std::env::var("CHERRY_DSNAP_TOTAL_MIB").ok().and_then(|v| v.parse().ok()).unwrap_or(1024) << 20,
            next_gen: 1,
            qsa_free: vec![],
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

    fn recycle_qsa(&mut self, snap: Option<Rc<QsaSnap>>) {
        if let Some(rc) = snap {
            if let Ok(s) = Rc::try_unwrap(rc) {
                self.qsa_free.push(s);
            }
        }
    }

    fn alloc_qsa_snap(&mut self, e: &Engine, pos: usize) -> Result<QsaSnap> {
        let need_nblk = e.card.qsa.as_ref().map_or(0, |q| (pos / crate::qsa::QSA_BLK).min(q.nblk as usize));
        if let Some((idx, _)) = self
            .qsa_free
            .iter()
            .enumerate()
            .filter(|(_, s)| s.cap_nblk >= need_nblk)
            .min_by_key(|(_, s)| s.cap_nblk)
        {
            let mut s = self.qsa_free.swap_remove(idx);
            s.pos = pos;
            s.nblk = need_nblk;
            return Ok(s);
        }
        let mut arena = e.host_arena.borrow_mut();
        e.qsa_alloc_snap(pos, &mut arena)
    }

    /// L-021: snapshot a resident sequence's armed QSA stream at `pos`. No snapshot is made for a
    /// disarmed stream (its block keys have a hole) or when the engine has no QSA indexer at all.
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
            None => Rc::new(self.alloc_qsa_snap(e, pos)?),
        };
        e.qsa_save(r, &snap)?;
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
        let snap = self.alloc_qsa_snap(e, pos)?;
        e.qsa_save(r, &snap)?;
        Ok(Rc::new(snap))
    }

    /// L-021: restore the sequence's snapshot into resident slot `r` (or disarm the slot when the
    /// sequence has a prefix but no saved stream). Call after `copy_state` has landed.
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

    /// Drop a sequence entirely (pages, resident slot, checkpoints, parked copies).
    pub fn drop_seq(&mut self, i: usize) {
        if let Some(s) = self.seqs[i].take() {
            for &p in s.pages.iter().rev() {
                self.release(p);
            }
            if let Some(r) = s.res {
                self.res_owner[r] = None;
            }
            for c in s.ckpts {
                self.states.give(c.slot);
                if let Some(d) = c.dsnap {
                    self.dsnap_bytes -= d.bytes.len();
                }
                self.recycle_qsa(c.qsa);
            }
            self.recycle_qsa(s.qsa);
            if let Some((_, d)) = s.dsnap_end {
                self.dsnap_bytes -= d.bytes.len();
            }
            if let Some(d) = s.dstate {
                self.states.give(d);
            }
            if let Some(p) = s.parked {
                for pp in p.pages {
                    match pp {
                        PPage::Host(h) => self.unpin(h),
                        PPage::Resident(pg) => self.release(pg),
                    }
                }
                self.states.give(p.state);
            }
        }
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
        // L-014: checkpoints past the new length (and their drafter snapshots + host state slots) die with the positions
        let mut freed_slots = vec![];
        let mut freed_qsa = vec![];
        s.ckpts.retain(|c| {
            if c.pos > len {
                freed_dsnap += c.dsnap.as_ref().map_or(0, |d| d.bytes.len());
                freed_slots.push(c.slot);
                if let Some(q) = &c.qsa {
                    freed_qsa.push(q.clone());
                }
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
        for slot in freed_slots {
            self.states.give(slot);
        }
        for q in freed_qsa {
            self.recycle_qsa(Some(q));
        }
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
        let slot = self
            .seq(src)
            .ckpts
            .iter()
            .find(|c| c.pos == pos)
            .map(|c| c.slot)
            // L-011 C3: a detached source's end-of-turn state lives in `dstate` (the checkpoint slot, moved
            // there by `detach_slot`); forking at the detached sequence's length uses it without consuming it
            .or(if pos == self.seq(src).tokens.len() && self.seq(src).res.is_none() { self.seq(src).dstate } else { None })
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
                self.recycle_qsa(qsa);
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
        let h = self.states.slice(slot, 1);
        e.copy_state(r, &h, false)?;
        Ok(d)
    }

    /// Make sure sequence `i` has pages for positions up to `len` (exclusive).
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
        if self.seq(i).ckpts.iter().any(|c| c.pos == pos) {
            return Ok(true);
        }
        // checkpoints must never starve detach/park of state slots: every resident sequence always keeps the
        // budget for one detach, and one park stays possible even when every resident gets detached at once.
        // With no headroom, skip the checkpoint - a takeover below the oldest one resets the slot (admit does it).
        let resident = self.res_owner.iter().filter(|o| o.is_some()).count();
        if self.states.free() <= resident + 1 {
            return Ok(false);
        }
        let slot = match self.states.take() {
            Some(s) => s,
            None => {
                // reuse this sequence's oldest checkpoint slot
                if self.seq(i).ckpts.is_empty() {
                    return Ok(false);
                }
                let c = self.seq_mut(i).ckpts.remove(0);
                if let Some(d) = c.dsnap {
                    self.dsnap_bytes -= d.bytes.len();
                }
                self.recycle_qsa(c.qsa);
                c.slot
            }
        };
        let h = self.states.slice(slot, 1);
        e.copy_state(r, &h, true)?;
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
        let cap = self.ckpts_per_seq;
        {
            let s = self.seq_mut(i);
            s.ckpts.push(Ckpt { pos, slot, dsnap, qsa });
            s.ckpts.sort_by_key(|c| c.pos);
        }
        let mut freed = vec![];
        let mut freed_qsa = vec![];
        let mut drop_dsnap = 0usize;
        while self.seq(i).ckpts.len() > cap {
            let c = self.seq_mut(i).ckpts.remove(0);
            freed.push(c.slot);
            drop_dsnap += c.dsnap.map_or(0, |d| d.bytes.len());
            freed_qsa.push(c.qsa);
        }
        self.dsnap_bytes -= drop_dsnap;
        for f in freed {
            self.states.give(f);
        }
        for q in freed_qsa {
            self.recycle_qsa(q);
        }
        Ok(true)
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

    /// Roll resident sequence `i` back to the latest checkpoint at or before `pos`; returns the new length (0 when
    /// there is none). Callers taking over a **fresh** (empty) sequence must have zeroed its slot themselves
    /// (`Engine::reset_res`), which keeps this whole path `&Engine`-clean for the L-011 park flows.
    pub fn rollback(&mut self, e: &Engine, i: usize, pos: usize) -> Result<usize> {
        let r = self.seq(i).res.expect("rollback of a non-resident sequence");
        if std::env::var("CHERRY_KV_DEBUG").is_ok() {
            let ck = self.seq(i).ckpts.iter().filter(|c| c.pos <= pos).max_by_key(|c| c.pos).map(|c| c.pos);
            eprintln!("kv: rollback seq {i} res {r} pos {pos} len {} ckpt {ck:?}", self.seq(i).tokens.len());
        }
        let best = self.seq(i).ckpts.iter().filter(|c| c.pos <= pos).max_by_key(|c| c.pos)
            .map(|c| (c.pos, c.slot, c.qsa.clone()));
        match best {
            Some((p, slot, qsa)) if p > 0 => {
                // Truncate (and allocate any COW partial page) before overwriting resident state, so an OOM
                // cannot leave the resident GPU state rolled back while `tokens`/`pages` still reflect the old length.
                self.truncate(e, i, p)?;
                let h = self.states.slice(slot, 1);
                e.copy_state(r, &h, false)?;
                // L-021: restore the indexer keys/tail of the checkpoint we rolled back to, not the
                // stale stream of the longer prefix; there is no dense fallback on a host pool.
                if let Some(s) = qsa {
                    e.qsa_restore(r, &s)?;
                } else {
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

    /// Give sequence `i` a resident slot (it must not be parked or already resident). A detached sequence's rings +
    /// conv are restored from its `dstate` host slot (L-011 C3, one `copy_state`); a fresh sequence starts with
    /// zero conv history.
    pub fn attach(&mut self, e: &Engine, i: usize, r: usize) -> Result<()> {
        if std::env::var("CHERRY_KV_DEBUG").is_ok() {
            eprintln!("kv: attach seq {i} len {} -> res {r} (dstate {:?})", self.seq(i).tokens.len(), self.seq(i).dstate);
        }
        ensure!(self.res_owner[r].is_none() && self.seq(i).res.is_none() && self.seq(i).parked.is_none());
        let d = self.seq(i).dstate;
        self.res_owner[r] = Some(i);
        self.seq_mut(i).res = Some(r);
        e.set_pages(r, &self.seq(i).pages);
        // (a brand-new sequence's zeroing is the caller's job: `Engine::reset_res`)
        // L-009: a (re)attached non-empty sequence owns the pool cells below its length: block metadata for
        // the full blocks below it is valid; anything beyond must be (re)written as the sequence grows
        if let Some(sp) = e.card.sparse.as_ref() {
            let hi = (self.seq(i).tokens.len() / 32) as u32;
            for slot in 0..8 {
                sp.meta_end.write(r * 8 + slot, &[hi]);
            }
        }
        if let Some(slot) = d {
            let h = self.states.slice(slot, 1);
            e.copy_state(r, &h, false)?;
            self.seq_mut(i).dstate = None;
            self.states.give(slot);
        }
        self.qsa_restore_seq(e, i, r)?;
        Ok(())
    }

    /// L-011 C3 level 1: give up resident slot `res` for sequence `i`, keeping its full-attention pages in the
    /// VRAM pool (detached). The rings + conv go to a host state slot; if a checkpoint already covers the
    /// sequence's exact length (the usual end-of-turn case) that slot is reused and **no GPU->host DMA is issued
    /// at all**. False when no state slot can be had (caller falls back to a full park).
    pub fn detach_slot(&mut self, e: &Engine, i: usize) -> Result<bool> {
        let r = match self.seq(i).res {
            Some(r) => r,
            None => return Ok(true),
        };
        if std::env::var("CHERRY_KV_DEBUG").is_ok() {
            eprintln!("kv: detach seq {i} res {r} len {}", self.seq(i).tokens.len());
        }
        let pos = self.seq(i).tokens.len();
        let ck = self.seq(i).ckpts.iter().find(|c| c.pos == pos).map(|c| c.slot);
        let slot = match ck.or_else(|| {
            // L-014: checkpoints can starve the state pool under churn - free a slot by dropping one
            // sequence's oldest intermediate checkpoint (each keeps its latest) before giving up
            if self.states.free() == 0 {
                self.prune_ckpt_for_state();
            }
            self.states.take()
        }) {
            Some(s) => s,
            None => {
                // reuse this sequence's oldest checkpoint
                {
                    let s = self.seq_mut(i);
                    if s.ckpts.is_empty() {
                        return Ok(false);
                    }
                }
                let c = self.seq_mut(i).ckpts.remove(0);
                if let Some(d) = c.dsnap {
                    self.dsnap_bytes -= d.bytes.len();
                }
                self.recycle_qsa(c.qsa);
                c.slot
            }
        };
        // L-021: save the indexer stream only after a state slot is secured (so an early Ok(false) never
        // leaks a QsaSnap), while the sequence still owns its resident slot.
        let qsa = match self.qsa_snapshot(e, i, pos) { Ok(s) => s, Err(err) => { eprintln!("qsa: snapshot failed on detach: {err:#}"); None } };
        if ck != Some(slot) {
            let h = self.states.slice(slot, 1);
            e.copy_state(r, &h, true)?; // zero-copy detach: skipped when a checkpoint holds the exact end state
        } else {
            // `slot` was a checkpoint at the current length: it now **is** `dstate` (removed from the list, so
            // the list can never hand a slot out twice once `attach` returns it to the pool). The detach is
            // still zero-copy, and `fork` at this length reads the state straight through `dstate`.
            // L-014: a drafter snapshot riding that checkpoint moves to `dsnap_end` (the end-of-turn resume
            // point) - the detached sequence stays resumable for speculation.
            let moved = self.seq_mut(i).ckpts.iter().position(|c| c.slot == slot && c.pos == pos).map(|ix| self.seq_mut(i).ckpts.remove(ix));
            self.seq_mut(i).ckpts.retain(|c| c.slot != slot);
            if let Some(c) = moved {
                if let Some(d) = c.dsnap {
                    if let Some((_, old)) = self.seq_mut(i).dsnap_end.replace((pos, d)) {
                        self.dsnap_bytes -= old.bytes.len();
                    }
                }
                self.recycle_qsa(c.qsa);
            }
        }
        self.seq_mut(i).dstate = Some(slot);
        let old_qsa = std::mem::replace(&mut self.seq_mut(i).qsa, qsa);
        self.recycle_qsa(old_qsa);
        self.seq_mut(i).res = None;
        self.res_owner[r] = None;
        Ok(true)
    }

    /// L-014 (the `L-011` starvation edge from the storm audit): free one host **state** slot by dropping the
    /// oldest intermediate checkpoint - each sequence keeps its latest - of the least recently used idle
    /// sequence that holds more than one. This keeps detach / park (which need exactly one slot) from
    /// falling through to dropping whole conversations when checkpoints fill the pool.
    pub fn prune_ckpt_for_state(&mut self) -> bool {
        let v = self
            .seqs
            .iter()
            .enumerate()
            .filter_map(|(i, s)| s.as_ref().map(|s| (i, s)))
            .filter(|(_, s)| !s.busy && s.ckpts.len() >= 2)
            .min_by_key(|(_, s)| s.last_used)
            .map(|(i, _)| i);
        match v {
            Some(i) => {
                let c = self.seq_mut(i).ckpts.remove(0);
                self.states.give(c.slot);
                if let Some(d) = c.dsnap {
                    self.dsnap_bytes -= d.bytes.len();
                }
                self.recycle_qsa(c.qsa);
                true
            }
            None => false,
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
    /// already in `dstate`: no `copy_state` is issued; that slot becomes the parked state slot.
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
        e.copy_pages_state(&regions, None, true)?;
        // pages kept in VRAM as `PPage::Resident` still hold this sequence's reference (that is the pin)
        let privs: Vec<u32> = pages.iter().copied().filter(|&p| self.refs[p as usize] == 1).collect();
        for p in privs {
            self.release(p);
        }
        self.seq_mut(i).parked = Some(Parked { pages: out, state: st });
        Ok(true)
    }

    /// Park resident sequence `i` in host memory: pages and state are copied out **in one batched submission**
    /// (L-011 C2) and released. Shared pages (`refs > 1`) are never copied: they stay in the pool, pinned, and
    /// their pool page ids double as the host-side dedup key (L-011 C4).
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
        // L-014: no state slot: free one by dropping an idle sequence's oldest intermediate checkpoint
        // (each keeps its latest) before refusing the park
        if self.states.free() == 0 && !self.prune_ckpt_for_state() {
            return Ok(false);
        }
        let Some(st) = self.states.take() else {
            return Ok(false);
        };
        // L-021: save the stream after preconditions and state-slot acquisition pass.
        let qsa = match self.qsa_snapshot(e, i, self.seq(i).tokens.len()) { Ok(s) => s, Err(err) => { eprintln!("qsa: snapshot failed on park: {err:#}"); None } };
        let pages: Vec<u32> = std::mem::take(&mut self.seq_mut(i).pages);
        let mut out: Vec<PPage> = vec![];
        let need = self.park_pages(&pages, &mut out)?;
        let regions: Vec<(u32, Slice)> = need.iter().map(|&(p, h)| (p, self.hpages.slice(h, 1))).collect();
        let hs = self.states.slice(st, 1);
        // one command buffer, one fence: all page regions + the state regions (L-011 C2)
        e.copy_pages_state(&regions, Some((r, &hs)), true)?;
        // `PPage::Resident` pages keep this sequence's reference (the pin); the private ones are released
        let privs: Vec<u32> = pages.iter().copied().filter(|&p| self.refs[p as usize] == 1).collect();
        for p in privs {
            self.release(p);
        }
        self.seq_mut(i).parked = Some(Parked { pages: out, state: st });
        let old_qsa = std::mem::replace(&mut self.seq_mut(i).qsa, qsa);
        self.recycle_qsa(old_qsa);
        self.seq_mut(i).res = None;
        self.res_owner[r] = None;
        Ok(true)
    }

    /// Bring parked sequence `i` back into resident slot `r`: private pages are restored from host memory in a
    /// single batched submission (L-011 C2), pinned shared pages are re-attached with zero PCIe traffic, and the
    /// state lands in the same submission.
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
        let hs = self.states.slice(parked.state, 1);
        self.attach(e, i, r)?;
        self.seq_mut(i).pages = pages;
        e.set_pages(r, self.seq(i).pages.as_slice());
        // one command buffer, one fence (L-011 C2)
        e.copy_pages_state(&regions, Some((r, &hs)), false)?;
        for h in hosts {
            self.unpin(h);
        }
        self.states.give(parked.state);
        Ok(())
    }
}
