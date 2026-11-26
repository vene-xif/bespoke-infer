//! Host-side KV bookkeeping (SPEC D4-D6): the elastic page pool (one page id = one pool page), sequence states
//! with their page lists, resident slots (ring set + conv state on the GPU), checkpoints (ring + conv copies in host
//! memory) and parked sequences (pages + state in host memory).

use crate::engine::{Engine, MAXPAGES, PAGE};
use crate::gpu::Slice;
use anyhow::{bail, ensure, Result};
use std::time::Instant;

/// Fixed-size slots carved out of host memory, handed out by index; allocated in chunks of at
/// most ~1 GiB (Vulkan allocations are capped at 4 GiB).
pub struct HostSlots {
    chunks: Vec<Slice>,
    per_chunk: usize,
    pub size: usize,
    free: Vec<usize>,
}

impl HostSlots {
    pub fn new(e: &mut Engine, size: usize, count: usize) -> Result<HostSlots> {
        let per_chunk = ((1usize << 30) / size).max(1);
        let mut chunks = vec![];
        let mut left = count;
        while left > 0 {
            let n = left.min(per_chunk);
            chunks.push(e.host_alloc(size * n)?);
            left -= n;
        }
        Ok(HostSlots { chunks, per_chunk, size, free: (0..count).rev().collect() })
    }
    pub fn take(&mut self) -> Option<usize> {
        self.free.pop()
    }
    pub fn give(&mut self, i: usize) {
        self.free.push(i);
    }
    /// Slot `i`.
    pub fn slice(&self, i: usize, n: usize) -> Slice {
        assert!(n == 1, "host slots are addressed one at a time");
        let c = &self.chunks[i / self.per_chunk];
        let o = (i % self.per_chunk) * self.size;
        c.sub(o, self.size)
    }
    pub fn free(&self) -> usize {
        self.free.len()
    }
}

#[derive(Debug)]
pub struct Ckpt {
    pub pos: usize,
    pub slot: usize,
}

pub struct Parked {
    /// host page slots, in the sequence's page order
    pub pages: Vec<usize>,
    pub state: usize,
}

pub struct Seq {
    /// tokens whose K/V are in the cache (positions 0..len)
    pub tokens: Vec<u32>,
    /// L-010: image embedding spans within `tokens` (start, length, embedding identity key). Two sequences may
    /// only share a prefix across a span if both have the identical span (the IMG_TOK tokens themselves are equal
    /// for different images, so the token LCP alone cannot see the difference).
    pub spans: Vec<(u32, u32, u64)>,
    /// pool pages, page i holds positions [256 i, 256 i + 256)
    pub pages: Vec<u32>,
    pub res: Option<usize>,
    pub parked: Option<Parked>,
    pub ckpts: Vec<Ckpt>,
    pub last_used: Instant,
    pub busy: bool,
}

pub struct Kv {
    pub free_pages: Vec<u32>,
    /// references per pool page (sequences sharing a prefix share its full pages)
    pub refs: Vec<u16>,
    pub npages: usize,
    pub nres: usize,
    pub res_owner: Vec<Option<usize>>,
    pub seqs: Vec<Option<Seq>>,
    pub states: HostSlots,
    pub hpages: HostSlots,
    /// checkpoints kept per sequence
    pub ckpts_per_seq: usize,
}

impl Kv {
    pub fn new(e: &mut Engine, nres: usize, state_slots: usize, host_pages: usize) -> Result<Kv> {
        let npages = e.npages();
        let sb = e.state_bytes();
        let states = HostSlots::new(e, sb, state_slots)?;
        let pb = e.page_bytes();
        let hpages = HostSlots::new(e, pb, host_pages)?;
        Ok(Kv {
            free_pages: (0..npages as u32).rev().collect(),
            refs: vec![0; npages],
            npages,
            nres,
            res_owner: vec![None; nres],
            seqs: vec![],
            states,
            hpages,
            ckpts_per_seq: 3,
        })
    }

    fn alloc_page(&mut self) -> Option<u32> {
        let p = self.free_pages.pop()?;
        self.refs[p as usize] = 1;
        Some(p)
    }

    fn release(&mut self, p: u32) {
        let r = &mut self.refs[p as usize];
        *r -= 1;
        if *r == 0 {
            self.free_pages.push(p);
        }
    }

    /// Pages that would return to the pool if sequence `i` gave up its pages.
    pub fn private_pages(&self, i: usize) -> usize {
        self.seq(i).pages.iter().filter(|&&p| self.refs[p as usize] == 1).count()
    }

    pub fn new_seq(&mut self) -> usize {
        let s = Seq { tokens: vec![], spans: vec![], pages: vec![], res: None, parked: None, ckpts: vec![], last_used: Instant::now(), busy: false };
        if let Some(i) = self.seqs.iter().position(|x| x.is_none()) {
            self.seqs[i] = Some(s);
            i
        } else {
            self.seqs.push(Some(s));
            self.seqs.len() - 1
        }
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
            }
            if let Some(p) = s.parked {
                for h in p.pages {
                    self.hpages.give(h);
                }
                self.states.give(p.state);
            }
        }
    }

    /// Release the pages beyond position `len` and truncate the token list. A shared page that will receive new
    /// positions (the partial last page) is replaced by a private copy.
    pub fn truncate(&mut self, e: &Engine, i: usize, len: usize) -> Result<()> {
        let s = self.seqs[i].as_mut().unwrap();
        s.tokens.truncate(len);
        s.spans.retain(|&(st, n, _)| st as usize + n as usize <= len);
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
        let keep = len.div_ceil(PAGE);
        let extra: Vec<u32> = s.pages.drain(keep.min(s.pages.len())..).collect();
        s.ckpts.retain(|c| c.pos <= len);
        for p in extra.into_iter().rev() {
            self.release(p);
        }
        if len % PAGE != 0 {
            let last = *self.seq(i).pages.last().unwrap();
            if self.refs[last as usize] > 1 {
                let np = self.alloc_page().ok_or_else(|| anyhow::anyhow!("KV pool exhausted (copy on write)"))?;
                e.copy_page(last, np)?;
                self.release(last);
                *self.seq_mut(i).pages.last_mut().unwrap() = np;
                if let Some(r) = self.seq(i).res {
                    e.set_pages(r, &self.seq(i).pages);
                }
            }
        }
        Ok(())
    }

    /// A new resident sequence (slot `r`) sharing the first `pos` tokens of sequence `src`, from `src`'s checkpoint
    /// at exactly `pos`: full pages are shared, the partial page is copied, ring + conv come from the checkpoint.
    pub fn fork(&mut self, e: &mut Engine, src: usize, pos: usize, r: usize) -> Result<usize> {
        let slot = self.seq(src).ckpts.iter().find(|c| c.pos == pos).map(|c| c.slot).ok_or_else(|| anyhow::anyhow!("no checkpoint at {pos}"))?;
        ensure!(self.seq(src).parked.is_none() && !self.seq(src).pages.is_empty(), "fork source {src} is not resident");
        let full = pos / PAGE;
        let mut pages: Vec<u32> = self.seq(src).pages[..full].to_vec();
        for &p in &pages {
            self.refs[p as usize] += 1;
        }
        if pos % PAGE != 0 {
            let sp = self.seq(src).pages[full];
            let np = self.alloc_page().ok_or_else(|| anyhow::anyhow!("KV pool exhausted (fork)"))?;
            e.copy_page(sp, np)?;
            pages.push(np);
        }
        let tokens = self.seq(src).tokens[..pos].to_vec();
        let d = self.new_seq();
        let spans: Vec<(u32, u32, u64)> = self.seq(src).spans.iter().filter(|&&(st, n, _)| st as usize + n as usize <= pos).cloned().collect();
        {
            let s = self.seq_mut(d);
            s.tokens = tokens;
            s.spans = spans;
            s.pages = pages;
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

    /// Give sequence `i` a resident slot (it must not be parked). New state starts from zero conv history.
    pub fn attach(&mut self, e: &mut Engine, i: usize, r: usize) -> Result<()> {
        ensure!(self.res_owner[r].is_none() && self.seq(i).res.is_none());
        self.res_owner[r] = Some(i);
        self.seq_mut(i).res = Some(r);
        e.set_pages(r, &self.seq(i).pages);
        if self.seq(i).tokens.is_empty() {
            e.reset_res(r)?;
        }
        // L-009: a (re)attached non-empty sequence owns the pool cells below its length: block metadata for
        // the full blocks below it is valid; anything beyond must be (re)written as the sequence grows
        if let Some(sp) = e.card.sparse.as_ref() {
            let hi = (self.seq(i).tokens.len() / 32) as u32;
            for slot in 0..8 {
                sp.meta_end.write(r * 8 + slot, &[hi]);
            }
        }
        Ok(())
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
        let slot = match self.states.take() {
            Some(s) => s,
            None => {
                // reuse this sequence's oldest checkpoint slot
                let s = self.seq_mut(i);
                if s.ckpts.is_empty() {
                    return Ok(false);
                }
                s.ckpts.remove(0).slot
            }
        };
        let h = self.states.slice(slot, 1);
        e.copy_state(r, &h, true)?;
        let cap = self.ckpts_per_seq;
        let s = self.seq_mut(i);
        s.ckpts.push(Ckpt { pos, slot });
        s.ckpts.sort_by_key(|c| c.pos);
        let mut freed = vec![];
        while s.ckpts.len() > cap {
            freed.push(s.ckpts.remove(0).slot);
        }
        for f in freed {
            self.states.give(f);
        }
        Ok(true)
    }

    /// Roll resident sequence `i` back to the latest checkpoint at or before `pos`; returns the new length (0 after
    /// a reset when there is none).
    pub fn rollback(&mut self, e: &mut Engine, i: usize, pos: usize) -> Result<usize> {
        let r = self.seq(i).res.expect("rollback of a non-resident sequence");
        let best = self.seq(i).ckpts.iter().filter(|c| c.pos <= pos).max_by_key(|c| c.pos).map(|c| (c.pos, c.slot));
        match best {
            Some((p, slot)) if p > 0 => {
                let h = self.states.slice(slot, 1);
                e.copy_state(r, &h, false)?;
                self.truncate(e, i, p)?;
                Ok(p)
            }
            _ => {
                e.reset_res(r)?;
                self.truncate(e, i, 0)?;
                Ok(0)
            }
        }
    }

    /// Park resident sequence `i` in host memory: its pages and state are copied out and released.
    pub fn park(&mut self, e: &mut Engine, i: usize) -> Result<bool> {
        let r = match self.seq(i).res {
            Some(r) => r,
            None => return Ok(true),
        };
        let np = self.seq(i).pages.len();
        if self.hpages.free() < np || self.states.free() == 0 {
            return Ok(false);
        }
        let hp: Vec<usize> = (0..np).map(|_| self.hpages.take().unwrap()).collect();
        let st = self.states.take().unwrap();
        // pages go to host slots one by one (slots need not be contiguous)
        for (k, &h) in hp.iter().enumerate() {
            let hs = self.hpages.slice(h, 1);
            e.copy_pages(&self.seq(i).pages[k..k + 1], &hs, true)?;
        }
        let hs = self.states.slice(st, 1);
        e.copy_state(r, &hs, true)?;
        let s = self.seqs[i].as_mut().unwrap();
        let pages = std::mem::take(&mut s.pages);
        s.parked = Some(Parked { pages: hp, state: st });
        s.res = None;
        self.res_owner[r] = None;
        for p in pages.into_iter().rev() {
            self.release(p);
        }
        Ok(true)
    }

    /// Bring parked sequence `i` back into resident slot `r`.
    pub fn unpark(&mut self, e: &mut Engine, i: usize, r: usize) -> Result<()> {
        let parked = self.seq_mut(i).parked.take().expect("unpark of a sequence that is not parked");
        ensure!(self.free_pages.len() >= parked.pages.len(), "KV pool exhausted while restoring a parked sequence");
        let pages: Vec<u32> = (0..parked.pages.len()).map(|_| self.alloc_page().unwrap()).collect();
        for (k, &h) in parked.pages.iter().enumerate() {
            let hs = self.hpages.slice(h, 1);
            e.copy_pages(&pages[k..k + 1], &hs, false)?;
            self.hpages.give(h);
        }
        self.seq_mut(i).pages = pages;
        self.attach(e, i, r)?;
        let hs = self.states.slice(parked.state, 1);
        e.copy_state(r, &hs, false)?;
        self.states.give(parked.state);
        Ok(())
    }
}
