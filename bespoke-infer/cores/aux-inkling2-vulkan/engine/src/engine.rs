//! The forward pass across the two cards (SPEC D1-D3). A microbatch is a set of rows (tokens) grouped by sequence;
//! it runs as seven segments alternating between the cards. Each card owns the scratch for the segment it is
//! running and, per microbatch slot, the state that persists between its segments (residual blocks, the loop bank,
//! the prelude output). Card-to-card data goes through host memory imported into both devices.

use crate::gpu::{self, Arena, Gpu, Instance, Place, Push, Rec, Slice};
use crate::model::{CardWeights, Hp, Model, Tensor};
use anyhow::{ensure, Result};
use ash::vk;
use std::sync::Arc;

pub const D: usize = 2304;

/// Hadamard-rotate q / k / v heads before the KV quantization (AUX_KV_ROT=1; default on for 6-bit formats)
fn kv_rot() -> bool {
    match std::env::var("AUX_KV_ROT").as_deref() {
        Ok("1") => true,
        Ok("0") => false,
        _ => KvFmt::from_env().k != 8 || KvFmt::from_env().v != 8,
    }
}

fn rot_mask() -> u32 {
    std::env::var("AUX_ROT_MASK").ok().and_then(|v| v.parse().ok()).unwrap_or(if kv_rot() { 7 } else { 0 })
}

/// rows from which projections and experts use the prefill GEMMs instead of mat-vecs (AUX_GEMM_MIN)
/// attn_pf disabled (AUX_NO_ATTN_PF) or the oracle emulation (AUX_EMU): attn2 serves every batch
fn attn_pf_off() -> bool {
    std::env::var("AUX_NO_ATTN_PF").is_ok() || std::env::var("AUX_EMU").is_ok_and(|v| v == "1")
}

/// Timing studies only: AUX_SKIP=ctrl,conv,mix,attn,moe,proj skips those stages (outputs are wrong)
fn skip(what: &str) -> bool {
    std::env::var("AUX_SKIP").is_ok_and(|v| v.split(',').any(|x| x == what))
}

/// Minimum keys per full-attention chunk (decode partials; AUX_CKF overrides)
fn ckf_min() -> usize {
    std::env::var("AUX_CKF").ok().and_then(|v| v.parse().ok()).unwrap_or(512)
}

/// (keys per chunk, chunks) for `n` rows over up to `maxkeys` keys: the partials of all rows fit PART_BYTES
fn attn_chunk(n: usize, maxkeys: usize, min: usize) -> (usize, usize) {
    let nch_max = (PART_BYTES / (n * 8 * 392 * 4)).max(1);
    let ck = maxkeys.div_ceil(nch_max).max(min).next_multiple_of(256);
    (ck, maxkeys.div_ceil(ck))
}

/// gemm2: waves past the item's tokens skip the math (AUX_WSKIP=0: off). The wave-uniform form (scalar branch); the
/// first, lane-derived form coincided with card B hangs, but card B also hangs without it (LOG L-020 / L-022)
fn wskip() -> u32 {
    std::env::var("AUX_WSKIP").map_or(1, |v| (v != "0") as u32)
}

/// AUX_PF_FAM=dense,attn,moe: batches of 2+ rows run those kernel families on the prefill kernels (debugging)
fn pf_fam(f: &str) -> bool {
    std::env::var("AUX_PF_FAM").is_ok_and(|v| v.split(',').any(|x| x == f))
}

fn gemm_min() -> usize {
    std::env::var("AUX_GEMM_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(16)
}

/// mmv3 codebooks in shared memory (1) or through the cache (0); AUX_TLDS overrides (A/B experiments)
fn tlds() -> u32 {
    std::env::var("AUX_TLDS").ok().and_then(|v| v.parse().ok()).unwrap_or(1)
}
/// rows per microbatch
pub const NMAX: usize = 1024;
/// tokens per prefill expert work item (gemm2 tile width: 8 threads x TN / 8 tokens): gate_up is bound by the IQ
/// decode (one per item: wider items), down by the FMAs (narrow items waste fewer on partly filled tiles)
const MOE_TN_GU: u32 = 64;
const MOE_TN_DN: u32 = 64;
/// gemm2 expert tiles: (threads along M (rows = 8x), K step) for gate_up (128 rows: the rows' blocks stay in L1
/// across K steps) and down (256 rows)
const MOE_GU: (u32, u32) = (16, 16);
const MOE_DN: (u32, u32) = (32, 16);
/// gate_up (tokens per item, threads along M, K step), overridable for experiments (AUX_GU=tn,tx,tk)
/// down (tokens per item, threads along M, K step), overridable for experiments (AUX_DN=tn,tx,tk)
fn moe_dn() -> (u32, u32, u32) {
    std::env::var("AUX_DN")
        .ok()
        .and_then(|v| {
            let x: Vec<u32> = v.split(',').filter_map(|a| a.parse().ok()).collect();
            (x.len() == 3).then(|| (x[0], x[1], x[2]))
        })
        .unwrap_or((MOE_TN_DN, MOE_DN.0, MOE_DN.1))
}

fn gu_rm() -> u32 {
    if moe_gu().0 == 32 { std::env::var("AUX_GU_RM").ok().and_then(|v| v.parse().ok()).unwrap_or(8) } else { 8 }
}
fn moe_gu() -> (u32, u32, u32) {
    std::env::var("AUX_GU")
        .ok()
        .and_then(|v| {
            let x: Vec<u32> = v.split(',').filter_map(|a| a.parse().ok()).collect();
            (x.len() == 3).then(|| (x[0], x[1], x[2]))
        })
        .unwrap_or((MOE_TN_GU, MOE_GU.0, MOE_GU.1))
}
/// logit rows per microbatch
pub const NOUT: usize = 64;
/// sequence ring capacity: the 1024 window plus slack for rollback
pub const RING: usize = 1056;
pub const PAGE: usize = 256;
pub const MAXPAGES: usize = 1024;
pub const NMB: usize = 2;
const PART_BYTES: usize = 64 << 20;
const TICK_ROWS: usize = 16;
const ROWD: usize = 8;
const OUTS_OFF: usize = TICK_ROWS + NMAX * ROWD;
const TICK_WORDS: usize = OUTS_OFF + NMAX;
const CONV_C: usize = 6656;

/// KV formats of K and V (8 = q8_0, 6 = 6-bit), from AUX_KV ("k8v8" default, "k8v6", "k6v6")
#[derive(Clone, Copy, Debug)]
pub struct KvFmt {
    pub k: u32,
    pub v: u32,
}

impl KvFmt {
    pub fn from_env() -> KvFmt {
        match std::env::var("AUX_KV").as_deref() {
            Ok("k6v6") => KvFmt { k: 6, v: 6 },
            Ok("k8v6") => KvFmt { k: 8, v: 6 },
            Ok("k6v8") => KvFmt { k: 6, v: 8 },
            _ => KvFmt { k: 8, v: 8 },
        }
    }
    fn db(q: u32) -> usize {
        if q == 8 { 128 } else { 96 }
    }
    /// bytes of a K plane + a V plane with `cap` cells
    pub fn pair_bytes(&self, cap: usize) -> usize {
        cap * 8 * (Self::db(self.k) + 8) + cap * 8 * (Self::db(self.v) + 8)
    }
    pub fn page_bytes(&self) -> usize {
        4 * self.pair_bytes(PAGE)
    }
    pub fn spec(&self) -> [u32; 2] {
        [self.k, self.v]
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Kind {
    Full(usize),
    Swa(usize),
}

/// One slot visit on a card.
#[derive(Clone, Copy, Debug)]
pub struct Visit {
    pub slot: usize,
    pub ip: usize,
    pub pass: usize,
    pub kind: Kind,
    pub conv: usize,
}

/// Loop-control scratch for one control: concat(norm(cur), norm(msg)) [rows][2D], gate [rows][64], gain / forget [rows][D]
#[derive(Clone, Copy)]
pub struct Ctl {
    pub cg: Slice,
    pub cgate: Slice,
    pub cgain: Slice,
    pub cforget: Slice,
}

impl Ctl {
    fn new(s: &mut Arena, g: &Gpu, n: usize) -> Result<Ctl> {
        Ok(Ctl { cg: alloc_f32(s, g, n * 2 * D)?, cgate: alloc_f32(s, g, n * 64)?, cgain: alloc_f32(s, g, n * D)?, cforget: alloc_f32(s, g, n * D)? })
    }
}

/// rows per mmv7 MOE work item (batched decode: an expert's rows decoded once for up to this many routed rows)
const MOE7_ROWS: u32 = 8;

/// batches up to this many rows run the q / k / v loop controls side by side (sets 1-2 of the control scratch)
const CTL_GROUP_ROWS: usize = 64;

/// Convolution input / output options: `acc` adds the output into y (residual); `comb` = (dn, rw, k) makes the input the
/// weighted sum of the k routed expert outputs.
#[derive(Clone, Copy, Default)]
struct ConvIn {
    acc: bool,
    comb: Option<(u64, u64, u32)>,
}

/// K slices of a dense prefill GEMM (slices x rows <= 2048: gsplit = NMAX x 2048): enough row tiles x slices to cover
/// the GPU (>= 32), slices of >= 128 values; bigger tensors have enough tiles of their own
fn split_k(rows: usize, k: usize) -> usize {
    let mut ks = 1;
    while std::env::var("AUX_NO_SPLITK").is_err() && rows * ks * 2 <= 2048 && rows.div_ceil(128) * ks < 32 && k % (16 * ks * 2) == 0 && k / (ks * 2) >= 128 {
        ks *= 2;
    }
    ks
}

pub fn slot_layer(s: usize) -> (usize, usize) {
    if s < 24 {
        (s, 1)
    } else if s < 36 {
        (6 + s - 24, 2)
    } else {
        (6 + s - 36, 3)
    }
}

/// Per-microbatch-slot persistent buffers on a card.
pub struct MbBufs {
    pub tick: Slice,
    /// card A: the logits of this microbatch's output rows (host-readable)
    pub logits: Slice,
    pub emb: Slice,
    pub b: [Slice; 4],
    pub bank_b12: Slice,
    pub bank_out: Slice,
    pub pre_out: Slice,
    pub xa2b: Slice,
    pub xb2a: Slice,
}

pub struct Bufs {
    pub x: Slice,
    pub inp: [Slice; 3],
    pub nrm: [Slice; 3],
    /// depth-mix partial sums [rows][D / 256][60], two buffers (two mixes side by side)
    pub mixp: [Slice; 2],
    pub msgs: Slice,
    /// loop-control scratch: set 0 sized for any batch, sets 1-2 for batches of <= CTL_GROUP_ROWS (the q / k / v
    /// controls then run their stages side by side)
    pub ctl: [Ctl; 3],
    pub q: Slice,
    pub k: Slice,
    pub v: Slice,
    pub r: Slice,
    pub gte: Slice,
    pub sink: Slice,
    pub kdyn: Slice,
    pub vdyn: Slice,
    pub kpre: Slice,
    pub vpre: Slice,
    pub tab: Slice,
    pub bkv: Slice,
    pub part: Slice,
    pub att: Slice,
    pub opre: Slice,
    pub mx: Slice,
    pub xn: Slice,
    pub rlog: Slice,
    pub ids: Slice,
    pub rw: Slice,
    pub gu: Slice,
    pub act: Slice,
    /// expert down outputs [pairs][D]: shares gu's memory (gu is consumed by situ before down writes)
    pub dn: Slice,
    pub hn: Slice,
    pub hg: Slice,
    /// prefill MoE: pairs grouped by expert, GEMM work items (+ indirect dispatch args)
    pub plist: Slice,
    pub pitems: Slice,
    /// the same work items split at MOE_TN_DN tokens (down projection)
    pub pitems2: Slice,
    /// split-K partial sums of small prefill GEMMs [ks][n][M]
    pub gsplit: Slice,
    /// 1.0 x 4096: the per-expert scale of layers that have none (kernels never see a null pointer)
    pub ones: Slice,
    /// dequantization codebooks (shaders/dq.glsl)
    pub tabs: Slice,
}

pub struct Card {
    pub kvf: KvFmt,
    pub page_bytes: usize,
    pub g: Gpu,
    pub w: CardWeights,
    pub scratch: Arena,
    pub bar: Arena,
    pub rb: Arena,
    pub bufs: Bufs,
    pub mb: Vec<MbBufs>,
    pub pool: Slice,
    pub npages: usize,
    pub rings: Slice,
    pub conv: Slice,
    pub pt: Slice,
    pub visits: Vec<Visit>,
    pub nres: usize,
    pub recs: Vec<std::cell::RefCell<Rec>>,
    /// replayed segment command buffers by (segment, microbatch slot, row bucket, output bucket)
    pub cache: std::cell::RefCell<std::collections::HashMap<(usize, usize, usize, usize, bool), Rec>>,
    pub tune: std::cell::RefCell<crate::tune::Tune>,
    pub fences: Vec<vk::Fence>,
}

/// Rows of one microbatch.
#[derive(Clone, Debug, Default)]
pub struct Batch {
    /// per row: (resident index, position, token)
    pub rows: Vec<(usize, u32, u32)>,
    /// rows whose logits are wanted
    pub outs: Vec<usize>,
}

pub struct Engine {
    /// host (GTT) memory per card for checkpoints and parked sequences
    pub host_arena: [Arena; 2],
    /// oracle calibration: emulate llama.cpp CPU attention rounding (AUX_EMU=1)
    pub emu: bool,
    pub dbg: Arc<std::sync::Mutex<String>>,
    pub hp: Hp,
    pub model: Model,
    pub cards: [Card; 2],
    pub prof: bool,
    pub profile: std::collections::BTreeMap<&'static str, (f64, usize)>,
}

fn alloc_f32(a: &mut Arena, g: &Gpu, n: usize) -> Result<Slice> {
    a.alloc(g, n * 4)
}

impl Card {
    fn new(inst: &Arc<Instance>, pci: &str, idx: usize, model: &Model, nres: usize, pool_pages: Option<usize>) -> Result<Card> {
        let g = Gpu::open(inst, pci, idx)?;
        let kvf = KvFmt::from_env();
        // VRAM the driver and others hold before us. A process that just exited (a restart) still shows for a few
        // seconds while amdgpu frees its buffers: wait up to 15 s for the count to drop below 1 GiB.
        let mut base_used = g.vram_sysfs().map_or(0, |(u, _)| u as usize);
        for _ in 0..30 {
            if base_used < 1 << 30 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(500));
            base_used = g.vram_sysfs().map_or(0, |(u, _)| u as usize);
        }
        let hp = &model.hp;
        let layers: Vec<usize> = if idx == 0 { (0..12).collect() } else { (12..24).collect() };
        let globals: Vec<&str> = if idx == 0 {
            vec!["output.weight", "token_embd_norm.weight"]
        } else {
            vec!["output_norm.weight", "output_res_query.weight"]
        };
        let w = model.upload_card(&g, &layers, &globals)?;
        // slot visits of this card, global slot order
        let mut visits = vec![];
        let (mut nf, mut ns, mut nc) = (0, 0, 0);
        for s in 0..48 {
            let (ip, pass) = slot_layer(s);
            if (ip < 12) != (idx == 0) {
                continue;
            }
            let kind = if hp.swa[ip] {
                ns += 1;
                Kind::Swa(ns - 1)
            } else {
                nf += 1;
                Kind::Full(nf - 1)
            };
            nc += 1;
            visits.push(Visit { slot: s, ip, pass, kind, conv: nc - 1 });
        }
        ensure!(nf == 4 && ns == 20 && nc == 24, "card {idx}: unexpected slot split {nf}/{ns}/{nc}");

        let debug = std::env::var("AUX_DEBUG").is_ok_and(|v| v == "1");
        // chunk size 0: every buffer is its own exact-size allocation (no wasted chunk tails)
        let mut scratch = Arena::new(if debug { Place::Device } else { Place::DeviceOnly }, 0);
        let mut bar = Arena::new(Place::Device, 0);
        let mut rb = Arena::new(Place::Readback, 0);
        let n = NMAX;
        let np = NMAX * hp.top_k;
        let s = &mut scratch;
        let gu = alloc_f32(s, &g, np * (2 * hp.ff).max(D))?;
        // the attention output shares q's memory (q is consumed by attention before attn_merge writes att)
        let q = alloc_f32(s, &g, n * 3072)?;
        let bufs = Bufs {
            x: alloc_f32(s, &g, n * D)?,
            inp: {
                let all = alloc_f32(s, &g, 3 * n * D)?;
                [all.sub(0, n * D * 4), all.sub(n * D * 4, n * D * 4), all.sub(2 * n * D * 4, n * D * 4)]
            },
            nrm: [alloc_f32(s, &g, n * D)?, alloc_f32(s, &g, n * D)?, alloc_f32(s, &g, n * D)?],
            mixp: [alloc_f32(s, &g, n * D.div_ceil(256) * 60)?, alloc_f32(s, &g, n * D.div_ceil(256) * 60)?],
            msgs: alloc_f32(s, &g, 4 * n * D)?,
            ctl: [Ctl::new(s, &g, n)?, Ctl::new(s, &g, n.min(CTL_GROUP_ROWS))?, Ctl::new(s, &g, n.min(CTL_GROUP_ROWS))?],
            q,
            k: alloc_f32(s, &g, n * 1024)?,
            v: alloc_f32(s, &g, n * 1024)?,
            r: alloc_f32(s, &g, n * 384)?,
            gte: alloc_f32(s, &g, n * 3072)?,
            sink: alloc_f32(s, &g, n * 24)?,
            kdyn: alloc_f32(s, &g, n * 32)?,
            vdyn: alloc_f32(s, &g, n * 32)?,
            kpre: alloc_f32(s, &g, n * 1024)?,
            vpre: alloc_f32(s, &g, n * 1024)?,
            // relative-bias table for attn2 batches only (prefill batches use attn_pf, which computes the bias inline)
            tab: alloc_f32(s, &g, if attn_pf_off() { n } else { n.min(gemm_min()) } * 24 * (hp.extent + 1))?,
            bkv: s.alloc(&g, kvf.pair_bytes(NMAX))?,
            part: s.alloc(&g, PART_BYTES)?,
            att: q,
            opre: alloc_f32(s, &g, n * D)?,
            mx: alloc_f32(s, &g, n * D)?,
            xn: alloc_f32(s, &g, n * D)?,
            rlog: alloc_f32(s, &g, n * hp.n_exp)?,
            ids: s.alloc(&g, np * 4)?,
            rw: alloc_f32(s, &g, np)?,
            gu,
            dn: gu,
            act: alloc_f32(s, &g, np * hp.ff)?,
            hn: alloc_f32(s, &g, n * D)?,
            hg: alloc_f32(s, &g, NOUT * D)?,
            plist: s.alloc(&g, np * 4)?,
            // items: one per expert plus one per 32 pairs (the narrower split), 3 words each
            pitems: s.alloc(&g, (4 + 3 * (128 + NMAX * 8 / 32)) * 4)?,
            pitems2: s.alloc(&g, (4 + 3 * (128 + NMAX * 8 / 32)) * 4)?,
            gsplit: alloc_f32(s, &g, NMAX * 2048)?,
            tabs: {
                let t = crate::tables::words();
                let o = bar.alloc(&g, t.len() * 4)?;
                o.write(0, &t);
                o
            },
            ones: {
                let o = bar.alloc(&g, 4 * 4096)?;
                o.write(0, &[1.0f32; 4096]);
                o
            },
        };
        let vb = n * D * 4;
        let mut mb = vec![];
        for _ in 0..NMB {
            let tick = bar.alloc(&g, TICK_WORDS * 4)?;
            let emb = if idx == 0 { bar.alloc(&g, vb)? } else { bar.alloc(&g, 256)? };
            let b = [s.alloc(&g, vb)?, s.alloc(&g, vb)?, s.alloc(&g, vb)?, s.alloc(&g, vb)?];
            let bank_b12 = s.alloc(&g, vb)?;
            let bank_out = s.alloc(&g, vb)?;
            let pre_out = s.alloc(&g, vb)?;
            // exchange: per microbatch slot, 3 vectors A->B then 2 vectors B->A, in this card's own CPU-cached system
            // memory; the host copies the rows in use to the other card's copy between segments (run_many). Memory
            // shared by both devices costs either way: imported host memory is revalidated by the kernel on every
            // submission (~14 us per MB), and a dma-buf shared across the devices serializes their work (LOG L-017).
            let xs = rb.alloc(&g, 5 * vb)?;
            let xsl = |off: usize, bytes: usize| -> Slice { xs.sub(off, bytes) };
            let base = 0;
            let logits = if idx == 0 { rb.alloc(&g, NOUT * hp.vocab * 4)? } else { rb.alloc(&g, 256)? };
            mb.push(MbBufs { tick, logits, emb, b, bank_b12, bank_out, pre_out, xa2b: xsl(base, 3 * vb), xb2a: xsl(base + 3 * vb, 2 * vb) });
        }
        let rings = s.alloc(&g, nres * 20 * kvf.pair_bytes(RING))?;
        let conv = s.alloc(&g, 24 * nres * 3 * CONV_C * 4)?;
        let pt = bar.alloc(&g, nres * MAXPAGES * 4)?;
        pt.write(0, &vec![0u32; nres * MAXPAGES]);
        // the pool takes what is left: VRAM minus what the driver used before us, minus our own allocations, minus a
        // reserve. Counted from our allocations, not sysfs: amdgpu places buffers lazily, so sysfs undercounts
        // untouched scratch, and an overcommit makes it evict buffers to system RAM (B sits behind an x4 link).
        let reserve = 512usize << 20;
        let ours = w.arena.allocated + scratch.allocated + bar.allocated;
        eprintln!("{}: weights {} MiB, scratch {} MiB, bar {} MiB", g.name, w.arena.allocated >> 20, scratch.allocated >> 20, bar.allocated >> 20);
        let total = g.vram_total() as usize;
        let page_bytes = kvf.page_bytes();
        let fit = total.saturating_sub(base_used + ours + reserve) / page_bytes;
        let npages = pool_pages.unwrap_or(fit).min(fit).min(0xFFFF_0000 / page_bytes);
        ensure!(npages >= 4, "card {idx}: no VRAM left for the KV pool ({} MiB ours of {} MiB)", ours >> 20, total >> 20);
        let mut pa = Arena::new(Place::DeviceOnly, 0);
        let pool = pa.alloc(&g, npages * page_bytes)?;
        std::mem::forget(pa);
        if let Some((u, t)) = g.vram_sysfs() {
            eprintln!("{}: {} KV pages ({} MiB, {:?}), VRAM {} / {} MiB", g.name, npages, npages * page_bytes >> 20, kvf, u >> 20, t >> 20);
        }
        let mut recs = vec![];
        let mut fences = vec![];
        for _ in 0..NMB {
            let mut r = Rec::new(&g, false)?;
            if debug {
                r.step = Some((g.cq, g.fence()?));
            }
            recs.push(std::cell::RefCell::new(r));
            fences.push(g.fence()?);
        }
        let tune = std::cell::RefCell::new(crate::tune::Tune::load(&g.pci));
        Ok(Card { kvf, page_bytes, g, w, scratch, bar, rb, bufs, mb, pool, npages, rings, conv, pt, visits, nres, recs, fences, tune, cache: Default::default() })
    }
}

/// Dispatch helpers: one place for push-constant layouts (must match the shaders).
pub struct K<'a> {
    pub emu: bool,
    pub c: &'a Card,
    pub hp: &'a Hp,
    pub tick: u64,
    pub n: usize,
    /// some sequence has 2+ rows in this microbatch: it runs the prefill kernels whatever its size (LOG L-019)
    pub multi: bool,
}

impl K<'_> {
    /// Prefill kernels (GEMMs, attn_pf, grouped-expert GEMMs) instead of the decode ones: large batches, and batches in
    /// which a sequence has several rows. The decode attention and dense mat-vecs gave intermittently wrong logits for
    /// multi-row sequences when two microbatches interleave on a card (root cause not found; LOG L-019).
    pub fn pf(&self) -> bool {
        self.n >= gemm_min() || self.multi
    }

    fn g(&self) -> &Gpu {
        &self.c.g
    }

    /// Tuned kernel for a mat-vec shape (times candidates on first use; persisted per card).
    fn choice(&self, t: &Tensor, moe: bool, nb: u32) -> Result<crate::tune::Choice> {
        let key = crate::tune::key(t, moe, nb);
        if let Some(&c) = self.c.tune.borrow().map.get(&key) {
            return Ok(c);
        }
        let c = crate::tune::tune_one(&self.c.g, t, moe, nb, self.c.bufs.tabs.addr, self.c.bufs.ones.addr)?;
        let mut tu = self.c.tune.borrow_mut();
        tu.map.insert(key, c);
        tu.dirty = true;
        Ok(c)
    }

    /// (pipeline, workgroups) for a tuned choice
    /// (pipeline, workgroup grid) for a tuned choice; `pairs` = expert pairs (MoE) or 1
    fn mmv_pipe(&self, t: &Tensor, moe: bool, nb: u32, ch: crate::tune::Choice, pairs: u32) -> Result<(Arc<gpu::Pipe>, (u32, u32, u32))> {
        let m = t.rows();
        let g2 = |wgs: usize| ((wgs.min(32768)) as u32, wgs.div_ceil(32768) as u32, if moe { pairs } else { 1 });
        Ok(if ch == 0 {
            (self.g().pipe("mmv", &[t.fmt, if moe { 1 } else { nb }, moe as u32, self.emu_mode(t.fmt)])?, g2(m))
        } else if ch >= 4000 {
            let (spec, grid) = crate::tune::mmv7_choice(t, nb, ch);
            (self.g().pipe("mmv7", &spec)?, grid)
        } else if ch >= 3000 {
            let (spec, grid) = crate::tune::mmv6_choice(t, moe, ch, pairs);
            (self.g().pipe("mmv6", &spec)?, grid)
        } else if ch >= 100 {
            let (spec, grid) = crate::tune::mmv4_choice(t, moe, ch, pairs);
            (self.g().pipe("mmv4", &spec)?, grid)
        } else {
            let rw = ((t.row_bytes + 7) / 4) as u32;
            (self.g().pipe("mmv3", &[t.fmt, if moe { 1 } else { nb }, moe as u32, ch, rw, tlds(), 0, 0])?, g2(m.div_ceil(ch as usize)))
        })
    }

    /// llama.cpp CPU vec_dot input rounding per weight format (oracle calibration, AUX_EMU=1)
    fn emu_mode(&self, fmt: u32) -> u32 {
        if !self.emu {
            return 0;
        }
        match fmt {
            0 => 0,
            1 => 3,
            2 | 10 | 11 => 2,
            _ => 1,
        }
    }

    pub fn mmv(&self, rec: &mut Rec, t: &Tensor, x: u64, y: u64, acc: bool) -> Result<()> {
        self.mmv_l(rec, t, x, y, acc, "mmv")
    }

    pub fn mmv_l(&self, rec: &mut Rec, t: &Tensor, x: u64, y: u64, acc: bool, label: &'static str) -> Result<()> {
        if (self.pf() || self.n >= 2 && pf_fam("dense")) && !acc && !self.emu && t.k() % 64 == 0 {
            return self.gemm(rec, t, x, y, label);
        }
        rec.tag = Some(label);
        let m = t.rows();
        let kdim = t.k();
        let v2 = !self.emu;
        let mut b0 = 0;
        while b0 < self.n {
            let nb = (self.n - b0).min(16).next_power_of_two() as u32;
            let ch = if v2 { self.choice(t, false, nb)? } else { 0 };
            // mmv4 / mmv6 are batch-1 kernels
            let ch = if (100..4000).contains(&ch) && nb > 1 { 0 } else { ch };
            // debugging: AUX_NO_MMV7 / AUX_NO_MMV3 send those batched choices to mmv
            let ch = if nb > 1 && ((4000..5000).contains(&ch) && std::env::var("AUX_NO_MMV7").is_ok() || (1..100).contains(&ch) && std::env::var("AUX_NO_MMV3").is_ok()) { 0 } else { ch };
            let (p, groups) = self.mmv_pipe(t, false, nb, ch, 1)?;
            let push = Push::new()
                .p(t.addr)
                .p(x)
                .p(y)
                .p(self.tick)
                .p(self.c.bufs.ids.addr)
                .p(self.c.bufs.ones.addr)
                .u(t.row_bytes as u32)
                .u(kdim as u32)
                .u(m as u32)
                .u(self.n as u32)
                .u(kdim as u32)
                .u(m as u32)
                .u(1)
                .u(0)
                .u(b0 as u32)
                .u(acc as u32)
                .f(1.0)
                .u(1)
                .p(self.c.bufs.tabs.addr);
            rec.dispatch(self.g(), &p, &push, groups);
            b0 += 16;
        }
        rec.tag = None;
        Ok(())
    }

    /// Prefill GEMM (dense): y[n][M] = x[n][K] W^T. Tensors with few rows (loop controls, router) would leave most
    /// of the GPU idle on 128-row tiles: they split K over grid z into partial sums (gsplit), then ksum adds them. The
    /// split depends on the tensor shape only, so a row's result does not depend on the batch (G3).
    pub fn gemm(&self, rec: &mut Rec, t: &Tensor, x: u64, y: u64, label: &'static str) -> Result<()> {
        let ks = split_k(t.rows(), t.k());
        ensure!(ks == 1 || ks * NMAX * t.rows() * 4 <= self.c.bufs.gsplit.bytes, "split-K buffer too small");
        let p = self.g().pipe("gemm2", &[t.fmt, 0, 16, 8, 16, ks as u32, 0, 0, 8, wskip()])?;
        let push = Push::new()
            .p(t.addr)
            .p(x)
            .p(if ks > 1 { self.c.bufs.gsplit.addr } else { y })
            .p(self.tick)
            .p(self.c.bufs.plist.addr)
            .p(self.c.bufs.pitems.addr)
            .p(self.c.bufs.ones.addr)
            .p(self.c.bufs.tabs.addr)
            .u(t.row_bytes as u32)
            .u(t.k() as u32)
            .u(t.rows() as u32)
            .u(0)
            .u(t.k() as u32)
            .u(t.rows() as u32)
            .u((self.n * t.rows()) as u32)
            .u(1)
            .u(0);
        rec.tag = Some(label);
        rec.dispatch(self.g(), &p, &push, (t.rows().div_ceil(128) as u32, self.n.div_ceil(128) as u32, ks as u32));
        if ks > 1 {
            // explicit barriers: inside a group of independent dispatches the partial sums must still land before
            // ksum, and gsplit is reused by the next split GEMM
            rec.barrier(self.g());
            let pk = self.g().pipe("ksum", &[])?;
            let total = self.n * t.rows();
            let push = Push::new().p(self.c.bufs.gsplit.addr).p(y).u(total as u32).u(ks as u32);
            rec.dispatch(self.g(), &pk, &push, (total.div_ceil(256) as u32, 1, 1));
            rec.barrier(self.g());
        }
        rec.tag = None;
        Ok(())
    }
    /// Route for batched decode: both item lists split at `cap` rows, `row_tiles` row blocks of mmv7 (32 rows).
    pub fn moe_route_dec(&self, rec: &mut Rec, row_tiles: u32, cap: u32) -> Result<()> {
        let b = &self.c.bufs;
        let p = self.g().pipe("moe_route", &[])?;
        let push = Push::new()
            .p(b.ids.addr)
            .p(b.plist.addr)
            .p(b.pitems.addr)
            .p(self.tick)
            .p(b.pitems2.addr)
            .u(self.hp.top_k as u32)
            .u(self.hp.n_exp as u32)
            .u(row_tiles)
            .u(cap)
            .u(cap)
            .u(row_tiles);
        rec.dispatch(self.g(), &p, &push, (1, 1, 1));
        Ok(())
    }

    /// Batched-decode expert mat-vec (mmv7 MOE): over moe_route_dec's items (`second` = the second list), each
    /// expert's row block decoded once for all its routed rows.
    pub fn mmv7_moe(&self, rec: &mut Rec, t: &Tensor, scale: Option<&Tensor>, x: u64, xdiv: u32, y: u64, second: bool) -> Result<()> {
        let b = &self.c.bufs;
        let items = if second { &b.pitems2 } else { &b.pitems };
        let p = self.g().pipe("mmv7", &[t.fmt, MOE7_ROWS, (t.k() / 32) as u32, 4, 256, 1])?;
        let push = Push::new()
            .p(t.addr)
            .p(x)
            .p(y)
            .p(self.tick)
            .p(b.ids.addr)
            .p(scale.map_or(b.ones.addr, |s| s.addr))
            .u(t.row_bytes as u32)
            .u(t.k() as u32)
            .u(t.rows() as u32)
            .u(0)
            .u(t.k() as u32)
            .u(t.rows() as u32)
            .u(xdiv)
            .u(t.expert_bytes as u32)
            .u(0)
            .u(0)
            .f(1.0)
            .u(0)
            .p(b.tabs.addr)
            .p(b.plist.addr)
            .p(items.addr);
        rec.tag = Some(if xdiv == 1 { "moe_down" } else { "moe_gate_up" });
        rec.dispatch_indirect(self.g(), &p, &push, &items.sub(4, 12));
        rec.tag = None;
        Ok(())
    }

    pub fn moe_route(&self, rec: &mut Rec, row_tiles: u32) -> Result<()> {
        let b = &self.c.bufs;
        let p = self.g().pipe("moe_route", &[])?;
        let push = Push::new()
            .p(b.ids.addr)
            .p(b.plist.addr)
            .p(b.pitems.addr)
            .p(self.tick)
            .p(b.pitems2.addr)
            .u(self.hp.top_k as u32)
            .u(self.hp.n_exp as u32)
            .u(row_tiles)
            .u(moe_gu().0)
            .u(moe_dn().0)
            .u(D.div_ceil(8 * moe_dn().1 as usize) as u32);
        rec.dispatch(self.g(), &p, &push, (1, 1, 1));
        Ok(())
    }

    /// Prefill grouped GEMM over the routed pairs (after moe_route): x row = pair / xdiv, y row = pair.
    pub fn gemm_moe(&self, rec: &mut Rec, t: &Tensor, scale: Option<&Tensor>, x: u64, xdiv: u32, y: u64) -> Result<()> {
        let b = &self.c.bufs;
        // item tiles of 8 tx weight rows x tn tokens (moe_route's row tiles must match)
        let (tn, items, (tx, mut tk)) = if xdiv == 1 { (moe_dn().0, &b.pitems2, (moe_dn().1, moe_dn().2)) } else { (moe_gu().0, &b.pitems, (moe_gu().1, moe_gu().2)) };
        // IQ2 / IQ3 (gate_up): raw superblocks staged in shared memory, decoded from there
        let raw = (6..=9).contains(&t.fmt) && std::env::var("AUX_NO_RAW").is_err();
        if raw {
            tk = std::env::var("AUX_GU_TK").ok().and_then(|v| v.parse().ok()).unwrap_or(tk);
        }
        let ko: u32 = if raw { std::env::var("AUX_GEMM_KO").ok().and_then(|v| v.parse().ok()).unwrap_or(0) } else { 0 };
        // gate_up items of 32 tokens: 16 rows x 4 tokens per thread (same FMA per shared read as 8 x 8)
        let rm: u32 = if tn == 32 && xdiv != 1 { std::env::var("AUX_GU_RM").ok().and_then(|v| v.parse().ok()).unwrap_or(8) } else { 8 };
        let raw = raw && rm == 8;
        let p = self.g().pipe("gemm2", &[t.fmt, 1, tx, tn * tx / 256, tk, 1, raw as u32, ko, rm, wskip()])?;
        let push = Push::new()
            .p(t.addr)
            .p(x)
            .p(y)
            .p(self.tick)
            .p(b.plist.addr)
            .p(items.addr)
            .p(scale.map_or(b.ones.addr, |s| s.addr))
            .p(b.tabs.addr)
            .u(t.row_bytes as u32)
            .u(t.k() as u32)
            .u(t.rows() as u32)
            .u(0)
            .u(t.k() as u32)
            .u(t.rows() as u32)
            .u(t.expert_bytes as u32)
            .u(xdiv)
            .u(0);
        rec.tag = Some(if xdiv == 1 { "gemm_down" } else { "gemm_gate_up" });
        rec.dispatch_indirect(self.g(), &p, &push, &items.sub(4, 12));
        rec.tag = None;
        Ok(())
    }

    /// Expert mat-vec over (row, expert) pairs: x row = pair / xdiv.
    pub fn mmv_moe(&self, rec: &mut Rec, t: &Tensor, scale: Option<&Tensor>, x: u64, xdiv: u32, y: u64) -> Result<()> {
        let m = t.rows();
        let kdim = t.k();
        let pairs = (self.n * self.hp.top_k) as u32;
        let ch = if !self.emu { self.choice(t, true, 1)? } else { 0 };
        let (p, grid) = self.mmv_pipe(t, true, 1, ch, pairs)?;
        let push = Push::new()
            .p(t.addr)
            .p(x)
            .p(y)
            .p(self.tick)
            .p(self.c.bufs.ids.addr)
            .p(scale.map_or(self.c.bufs.ones.addr, |s| s.addr))
            .u(t.row_bytes as u32)
            .u(kdim as u32)
            .u(m as u32)
            .u(pairs)
            .u(kdim as u32)
            .u(m as u32)
            .u(xdiv)
            .u(t.expert_bytes as u32)
            .u(0)
            .u(0)
            .f(1.0)
            .u(self.hp.top_k as u32)
            .p(self.c.bufs.tabs.addr);
        rec.tag = Some(if xdiv == 1 { "moe_down" } else { "moe_gate_up" });
        rec.dispatch(self.g(), &p, &push, grid);
        rec.tag = None;
        Ok(())
    }

    pub fn rmsnorm(&self, rec: &mut Rec, x: u64, y: u64, w: Option<&Tensor>, d: usize) -> Result<()> {
        let p = self.g().pipe("rmsnorm", &[])?;
        let push = Push::new().p(x).p(y).p(w.map_or(self.c.bufs.ones.addr, |t| t.addr)).p(self.tick).u(0).u(d as u32).u(d as u32).u(d as u32).f(self.hp.eps);
        rec.dispatch(self.g(), &p, &push, (self.n as u32, 1, 1));
        Ok(())
    }

    /// mode 0 y = a*sigmoid(b), 1 y = a+b, 2 y = a, 3 y = a*s
    pub fn ew(&self, rec: &mut Rec, mode: u32, a: u64, b: u64, y: u64, d: usize, s: f32) -> Result<()> {
        let p = self.g().pipe("ew", &[])?;
        let b = if b == 0 { a } else { b };
        let push = Push::new().p(a).p(b).p(y).p(self.tick).u(0).u(d as u32).u(d as u32).u(d as u32).u(d as u32).u(mode).f(s);
        rec.dispatch(self.g(), &p, &push, (d.div_ceil(256) as u32, self.n as u32, 1));
        Ok(())
    }

    pub fn copy(&self, rec: &mut Rec, src: &Slice, dst: &Slice, floats_per_row: usize) {
        rec.copy(self.g(), src, dst, self.n * floats_per_row * 4);
    }

    /// Depth mix (mix_a: partial sums per 256-wide slice, mix_b: outputs); `norm` = (gains per query, eps) RMS-norms
    /// each output (the following input norm).
    #[allow(clippy::too_many_arguments)]
    pub fn mix(&self, rec: &mut Rec, states: &[u64], q: u64, nq: usize, dst: u64, ostride: usize, norm: Option<([u64; 3], f32)>) -> Result<()> {
        self.mixes(rec, &[Mix { states, q, nq, dst, ostride, norm }])
    }

    /// Up to two independent depth mixes side by side (one barrier per phase; each its own partial-sum buffer).
    pub fn mixes(&self, rec: &mut Rec, ms: &[Mix]) -> Result<()> {
        if skip("mix") {
            return Ok(());
        }
        ensure!(ms.len() <= 2);
        let slices = D.div_ceil(256) as u32;
        let pa = self.g().pipe("mix_a", &[])?;
        let pb = self.g().pipe("mix_b", &[])?;
        let pushes: Vec<(Push, Push)> = ms
            .iter()
            .enumerate()
            .map(|(i, m)| {
                let st: Vec<u64> = (0..6).map(|j| m.states.get(j).copied().unwrap_or(m.states[0])).collect();
                let part = self.c.bufs.mixp[i].addr;
                let mut a = Push::new();
                for x in &st {
                    a = a.p(*x);
                }
                let a = a.p(m.q).p(part).p(self.tick).u(m.states.len() as u32).u(m.nq as u32).u(D as u32);
                let (nw, eps) = m.norm.unwrap_or(([m.q; 3], 0.0));
                let mut b = Push::new();
                for x in &st {
                    b = b.p(*x);
                }
                let b = b.p(m.q).p(m.dst).p(self.tick).p(part).p(nw[0]).p(nw[1]).p(nw[2]).u(m.states.len() as u32).u(m.nq as u32).u(D as u32).u(m.ostride as u32).f(eps);
                (a, b)
            })
            .collect();
        for m in ms {
            ensure!(m.states.len() <= 6 && m.nq <= 4 && (m.norm.is_none() || m.nq <= 3));
        }
        rec.group_begin_t("L842");
        for (a, _) in &pushes {
            rec.dispatch(self.g(), &pa, a, (self.n as u32, slices, 1));
        }
        rec.group_end(self.g());
        rec.group_begin_t("L847");
        for (_, b) in &pushes {
            rec.dispatch(self.g(), &pb, b, (self.n as u32, slices, 1));
        }
        rec.group_end(self.g());
        Ok(())
    }
}

/// One depth mix (see K::mix).
pub struct Mix<'a> {
    pub states: &'a [u64],
    pub q: u64,
    pub nq: usize,
    pub dst: u64,
    pub ostride: usize,
    pub norm: Option<([u64; 3], f32)>,
}

impl Drop for Engine {
    fn drop(&mut self) {
        for c in &self.cards {
            unsafe {
                let _ = c.g.device.device_wait_idle();
            }
        }
    }
}

impl Engine {
    pub fn new(path: &std::path::Path, pci: [&str; 2], nres: usize, pool_pages: Option<usize>) -> Result<Engine> {
        let model = Model::open(path)?;
        let hp = model.hp.clone();
        let inst = Instance::new()?;
        let a = Card::new(&inst, pci[0], 0, &model, nres, pool_pages)?;
        let b = Card::new(&inst, pci[1], 1, &model, nres, pool_pages)?;
        let prof = std::env::var("AUX_PROF").is_ok_and(|v| v == "1");
        Ok(Engine { host_arena: [Arena::new(Place::Host, 0), Arena::new(Place::Host, 0)], emu: std::env::var("AUX_EMU").is_ok_and(|v| v == "1"), dbg: Default::default(), hp, model, cards: [a, b], prof, profile: Default::default() })
    }

    pub fn page_bytes(&self) -> usize {
        self.cards[0].page_bytes
    }

    pub fn npages(&self) -> usize {
        self.cards[0].npages.min(self.cards[1].npages)
    }

    /// Write the page table of resident sequence `res` on both cards.
    pub fn set_pages(&self, res: usize, pages: &[u32]) {
        for c in &self.cards {
            c.pt.write(res * MAXPAGES, pages);
        }
    }

    /// Zero the conv state of resident index `res` (a new sequence).
    pub fn reset_res(&mut self, res: usize) -> Result<()> {
        for ci in 0..2 {
            let c = &self.cards[ci];
            let g = &c.g;
            let mut rec = Rec::new(g, false)?;
            rec.begin(g, false)?;
            let per = 3 * CONV_C * 4;
            for slot in 0..24 {
                let off = (slot * c.nres + res) * per;
                unsafe { g.device.cmd_fill_buffer(rec.cb, c.conv.buf, (c.conv.off + off) as u64, per as u64, 0) };
            }
            rec.end(g)?;
            let f = g.fence()?;
            gpu::submit(g, g.cq, rec.cb, f)?;
            gpu::wait(g, f, 0)?;
            unsafe {
                g.device.destroy_fence(f, None);
                g.device.free_command_buffers(g.pool, &[rec.cb]);
            }
        }
        Ok(())
    }

    /// Fill the tick block of microbatch slot `m` on both cards and A's embeddings.
    fn write_tick(&mut self, m: usize, b: &Batch) -> Result<()> {
        let n = b.rows.len();
        ensure!(n > 0 && n <= NMAX && b.outs.len() <= NOUT, "batch of {n} rows / {} outputs", b.outs.len());
        let mut w = vec![0u32; TICK_WORDS];
        w[0] = n as u32;
        w[2] = b.outs.len() as u32;
        // rows of a sequence must be contiguous with consecutive positions
        let mut i = 0;
        let mut nseq = 0;
        let mut maxkeys_full = 0usize;
        let mut maxkeys_swa = 0usize;
        while i < n {
            let (res, pos0, _) = b.rows[i];
            let mut j = i;
            while j < n && b.rows[j].0 == res {
                ensure!(b.rows[j].1 == pos0 + (j - i) as u32, "rows of a sequence must have consecutive positions");
                j += 1;
            }
            nseq += 1;
            for r in i..j {
                let pos = b.rows[r].1 as usize;
                maxkeys_full = maxkeys_full.max(pos + 1);
                maxkeys_swa = maxkeys_swa.max((pos + 1).min(self.hp.window));
                let o = TICK_ROWS + r * ROWD;
                w[o] = res as u32;
                w[o + 1] = pos as u32;
                w[o + 2] = pos0;
                w[o + 3] = i as u32;
                w[o + 4] = (j - i) as u32;
                w[o + 7] = res as u32;
            }
            i = j;
        }
        w[1] = nseq;
        for (k, &r) in b.outs.iter().enumerate() {
            w[OUTS_OFF + k] = r as u32;
        }
        // chunks of >= 512 keys for full attention (fewer partials to merge, enough workgroups; attn3 takes up to 1024 keys
        // per chunk, which holds for batches below the prefill threshold at any context), >= 256 for the sliding window
        let chunking = |maxkeys: usize, min: usize| -> (u32, u32) {
            let (ck, nch) = attn_chunk(n, maxkeys, min);
            (ck as u32, nch as u32)
        };
        let (ckf, nchf) = chunking(maxkeys_full, ckf_min());
        let (cks, nchs) = chunking(maxkeys_swa, 256);
        w[4] = ckf;
        w[5] = nchf;
        w[6] = cks;
        w[7] = nchs;
        // indirect dispatch args of the attention kernels (replayed command buffers read the grid from here)
        w[8] = nchf;
        w[9] = 8;
        w[10] = n as u32;
        w[12] = nchs;
        w[13] = 8;
        w[14] = n as u32;
        for c in &self.cards {
            let pt0 = c.pt.addr;
            let mut wc = w.clone();
            for r in 0..n {
                let o = TICK_ROWS + r * ROWD;
                let a = pt0 + (wc[o] as u64) * (MAXPAGES as u64 * 4);
                wc[o + 5] = a as u32;
                wc[o + 6] = (a >> 32) as u32;
            }
            c.mb[m].tick.write(0, &wc);
        }
        // embeddings (host dequant) into A's BAR buffer
        let mut row = vec![0f32; D];
        let emb = &self.cards[0].mb[m].emb;
        for (r, &(_, _, tok)) in b.rows.iter().enumerate() {
            self.model.embed_row(tok, &mut row)?;
            emb.write(r * D, &row);
        }
        Ok(())
    }

    /// Record one slot visit.
    fn visit(&self, k: &K, rec: &mut Rec, m: usize, v: &Visit) -> Result<()> {
        if skip("layer") {
            return Ok(());
        }
        let c = k.c;
        let hp = &self.hp;
        let b = &c.bufs;
        let mbb = &c.mb[m];
        let lw = &c.w.layers[&v.ip];
        *self.dbg.lock().unwrap() = format!("slot {} (layer {} pass {})", v.slot, v.ip, v.pass);
        let full = matches!(v.kind, Kind::Full(_));
        let messages = v.pass > 1;
        let g = &c.g;
        rec.tag = None;
        // residual blocks before this layer (attention input) and after its push (FFN input)
        let blocks_before: Vec<u64> = (0..4).filter(|&j| 6 * j < v.ip).map(|j| mbb.b[j].addr).collect();
        let blocks_after: Vec<u64> = (0..4).filter(|&j| 6 * j <= v.ip).map(|j| mbb.b[j].addr).collect();

        // loop messages: mix(bank = [b12 of the previous pass], previous pass output) with 4 queries (q, k, v, ffn)
        let bank = [mbb.bank_b12.addr, mbb.bank_out.addr];
        let msg_mix = || Mix { states: &bank, q: lw.get("loop_msg_query.weight").addr, nq: 4, dst: b.msgs.addr, ostride: NMAX * D, norm: None };
        let msg = |j: usize| b.msgs.addr + (j * NMAX * D * 4) as u64;

        // attention inputs, RMS-normed: the norm is fused into the depth mix, or into the loop controls on passes 2-3
        let nq = if full { 3 } else { 1 };
        let gains: [u64; 3] = if full {
            [lw.get("attn_q_inp_norm.weight").addr, lw.get("attn_k_inp_norm.weight").addr, lw.get("attn_v_inp_norm.weight").addr]
        } else {
            [lw.get("attn_norm.weight").addr; 3]
        };
        let mut src = [b.x.addr; 3];
        let rq = lw.opt("attn_res_query.weight");
        if messages && rq.is_none() {
            k.mixes(rec, &[msg_mix()])?;
        }
        let astates = [blocks_before.as_slice(), &[b.x.addr]].concat();
        if let Some(rq) = rq {
            let norm = if messages { None } else { Some((gains, hp.eps)) };
            // the loop-message mix (passes 2-3) runs side by side with the attention-input mix
            let am = Mix { states: &astates, q: rq.addr, nq, dst: b.inp[0].addr, ostride: NMAX * D, norm };
            if messages {
                k.mixes(rec, &[msg_mix(), am])?;
            } else {
                k.mixes(rec, &[am])?;
            }
            for j in 0..3 {
                src[j] = b.inp[if full { j } else { 0 }].addr;
            }
        }
        let nrm = if messages {
            // each control reads its input and writes the gated, normed result (inputs are not modified)
            let cs: Vec<_> = (0..3).map(|j| (j, src[j], msg(j), Some((b.nrm[j].addr, gains[j])))).collect();
            self.controls(k, rec, lw, &cs)?;
            [b.nrm[0].addr, b.nrm[1].addr, b.nrm[2].addr]
        } else if rq.is_some() {
            src
        } else {
            let names = if full { ["attn_q_inp_norm.weight", "attn_k_inp_norm.weight", "attn_v_inp_norm.weight"] } else { ["attn_norm.weight"; 3] };
            for j in 0..nq {
                k.rmsnorm(rec, src[j], b.nrm[j].addr, Some(lw.get(names[j])), D)?;
            }
            if full { [b.nrm[0].addr, b.nrm[1].addr, b.nrm[2].addr] } else { [b.nrm[0].addr; 3] }
        };

        if !skip("proj") {
        // projections (independent: one barrier after all)
        rec.group_begin_t("L1071");
        k.mmv_l(rec, lw.get("attn_q.weight"), nrm[0], b.q.addr, false, "q")?;
        k.mmv_l(rec, lw.get("attn_rel.weight"), nrm[0], b.r.addr, false, "rel")?;
        k.mmv_l(rec, lw.get("attn_gate.weight"), nrm[0], b.gte.addr, false, "gate")?;
        k.mmv_l(rec, lw.get("attn_sink_proj.weight"), nrm[0], b.sink.addr, false, "sink")?;
        k.mmv_l(rec, lw.get("attn_k.weight"), nrm[1], b.kpre.addr, false, "k")?;
        k.mmv_l(rec, lw.get("attn_v.weight"), nrm[2], b.vpre.addr, false, "v")?;
        if full {
            k.mmv_l(rec, lw.get("attn_k_conv_proj.weight"), nrm[1], b.kdyn.addr, false, "kdyn")?;
            k.mmv_l(rec, lw.get("attn_v_conv_proj.weight"), nrm[2], b.vdyn.addr, false, "vdyn")?;
        }
        rec.group_end(g);
        }
        // short convolutions on K and V (dynamic taps on full-attention layers): outputs, then state commits
        let cnorm = if full { 1.0 / 3.0 } else { 1.0 / 5f32.sqrt() };
        let modes: &[u32] = if k.n <= CTL_GROUP_ROWS { &[2] } else { &[0, 1] };
        for &mode in modes {
            rec.group_begin_t("L1088");
            self.conv_mode(k, rec, v, b.kpre.addr, b.k.addr, lw.get("attn_k_conv.weight").addr, if full { b.kdyn.addr } else { 0 }, 1024, 0, cnorm, mode, ConvIn::default())?;
            self.conv_mode(k, rec, v, b.vpre.addr, b.v.addr, lw.get("attn_v_conv.weight").addr, if full { b.vdyn.addr } else { 0 }, 1024, 1024, cnorm, mode, ConvIn::default())?;
            rec.group_end(g);
        }

        if !skip("attn") {
        // clip / norm, relative bias table, batch KV, attention
        let p = g.pipe("qkvr", &[])?;
        let push = Push::new()
            .p(b.q.addr)
            .p(b.k.addr)
            .p(b.v.addr)
            .p(b.r.addr)
            .p(lw.get("attn_q_clip.weight").addr)
            .p(lw.get("attn_rel_clip.weight").addr)
            .p(k.tick)
            .u(full as u32)
            .f(hp.qk_clip)
            .f(hp.rel_clip)
            .f(hp.eps)
            .f(hp.log_alpha)
            .f(hp.log_floor)
            .u(self.emu as u32)
            .u(rot_mask());
        rec.dispatch(g, &p, &push, (k.n as u32, 64, 1));
        // prefill batches: attn_pf (tiles of rows, relative bias computed inline); others: attn2 with the bias table
        let pf = (k.pf() || k.n >= 2 && pf_fam("attn")) && !self.emu && !attn_pf_off();
        // the bias table (r, sink) and the batch KV quantization (k, v) are independent: one stage
        rec.group_begin_t("L1117");
        let p = g.pipe("reltab", &[])?;
        let push = Push::new().p(b.r.addr).p(b.sink.addr).p(lw.get("attn_rel_bias.weight").addr).p(b.tab.addr).p(k.tick).u(hp.extent as u32).u(self.emu as u32);
        if !pf {
            rec.dispatch(g, &p, &push, (k.n as u32, (hp.extent as u32 + 1).div_ceil(256), 1));
        }
        let p = g.pipe("kvq", &c.kvf.spec())?;
        let push = Push::new().p(b.k.addr).p(b.v.addr).p(b.bkv.addr).p(k.tick).u(NMAX as u32);
        rec.dispatch(g, &p, &push, (k.n as u32, 1, 1));
        rec.group_end(g);

        let (kind, slot, base, which, window) = match v.kind {
            Kind::Full(i) => (0u32, i as u32, c.pool.addr, 0u32, 0u32),
            Kind::Swa(i) => (1u32, i as u32, c.rings.addr, 1u32, hp.window as u32),
        };
        let p = g.pipe("attn2", &c.kvf.spec())?;
        let push = Push::new()
            .p(b.q.addr)
            .p(b.tab.addr)
            .p(b.bkv.addr)
            .p(base)
            .p(b.part.addr)
            .p(k.tick)
            .u(NMAX as u32)
            .u(kind)
            .u(slot)
            .u(20)
            .u(RING as u32)
            .u(window)
            .u(hp.extent as u32)
            .u(which)
            .f(1.0 / (hp.hd as f32).sqrt());
        // the commit writes cache cells >= each row's base; attention reads cells < base and the batch planes. Ring
        // cells alias every RING positions, so for sliding-window slots only small batches may skip the barrier.
        if kind == 0 || k.n + 1024 <= RING {
            rec.group_begin_t("L1152");
        }
        if pf {
            // prefill: tiles of 21 rows read each key once per tile (attn2 reads it once per row)
            let pp = g.pipe("attn_pf", &c.kvf.spec())?;
            let pushp = Push::new()
                .p(b.q.addr)
                .p(b.r.addr)
                .p(b.bkv.addr)
                .p(base)
                .p(b.part.addr)
                .p(k.tick)
                .p(b.sink.addr)
                .p(lw.get("attn_rel_bias.weight").addr)
                .u(NMAX as u32)
                .u(kind)
                .u(slot)
                .u(20)
                .u(RING as u32)
                .u(window)
                .u(hp.extent as u32)
                .u(which)
                .f(1.0 / (hp.hd as f32).sqrt());
            rec.dispatch(g, &pp, &pushp, (k.n.div_ceil(21) as u32, 8, 1));
        } else if !self.emu && std::env::var("AUX_NO_ATTN3").is_err() {
            // decode: a key per thread, K rows read whole (attn2 splits a key over 16 lanes)
            // shared arrays sized for the largest chunk this batch size can produce at the longest context
            let kmax = attn_chunk(k.n, MAXPAGES * 256, if which == 0 { ckf_min() } else { 256 }).0.next_power_of_two().clamp(256, 1024);
            let sp = c.kvf.spec();
            let p3 = g.pipe("attn3", &[sp[0], sp[1], kmax as u32])?;
            rec.dispatch_indirect(g, &p3, &push, &c.mb[m].tick.sub(if which == 0 { 32 } else { 48 }, 12));
        } else {
            rec.dispatch_indirect(g, &p, &push, &c.mb[m].tick.sub(if which == 0 { 32 } else { 48 }, 12));
        }
        let pc = g.pipe("kv_commit", &c.kvf.spec())?;
        let pushc = Push::new().p(b.bkv.addr).p(base).p(k.tick).u(NMAX as u32).u(kind).u(slot).u(20).u(RING as u32);
        rec.dispatch(g, &pc, &pushc, (k.n as u32, 1, 1));
        rec.group_end(g);
        let p = g.pipe("attn_merge", &[])?;
        let push = Push::new().p(b.part.addr).p(b.att.addr).p(k.tick).p(b.gte.addr).u(window).u(which).u(rot_mask());
        rec.dispatch(g, &p, &push, (k.n as u32, 24, 1));

        }
        // output projection (the gate is applied in attn_merge); post-attention convolution into the residual: the
        // first layer of a block starts a new stream (its input joins the blocks), the others add to it
        k.mmv_l(rec, lw.get("attn_output.weight"), b.att.addr, b.opre.addr, false, "o")?;
        let start = v.ip % hp.block == 0;
        if start {
            k.copy(rec, &b.x, &mbb.b[v.ip / 6], D);
        }
        let ci = ConvIn { acc: !start, comb: None };
        self.conv(k, rec, v, b.opre.addr, b.x.addr, lw.get("attn_post_conv.weight").addr, 0, D, 2048, 1.0 / 5f32.sqrt(), ci)?;

        // MoE
        // FFN input: depth mix, then the loop control (passes 2-3) or directly the norm
        let fnw = lw.get("ffn_norm.weight").addr;
        let fstates = [blocks_after.as_slice(), &[b.x.addr]].concat();
        if messages {
            k.mix(rec, &fstates, lw.get("ffn_res_query.weight").addr, 1, b.mx.addr, NMAX * D, None)?;
            self.controls(k, rec, lw, &[(3, b.mx.addr, msg(3), Some((b.xn.addr, fnw)))])?;
        } else {
            k.mix(rec, &fstates, lw.get("ffn_res_query.weight").addr, 1, b.xn.addr, NMAX * D, Some(([fnw; 3], hp.eps)))?;
        }
        if !skip("moe") {
        k.mmv_l(rec, lw.get("ffn_gate_inp.weight"), b.xn.addr, b.rlog.addr, false, "router")?;
        let p = g.pipe("router", &[])?;
        let push = Push::new()
            .p(b.rlog.addr)
            .p(lw.get("exp_probs_b.bias").addr)
            .p(b.ids.addr)
            .p(b.rw.addr)
            .p(k.tick)
            .u(hp.n_exp as u32)
            .u(hp.top_k as u32)
            .f(hp.wscale)
            .f(1e-20);
        rec.dispatch(g, &p, &push, (k.n as u32, 1, 1));
        let prefill = (k.pf() || k.n >= 2 && pf_fam("moe")) && !self.emu;
        // batched decode (2+ rows): experts grouped by moe_route, each expert decoded once for its rows (mmv7 MOE).
        // Opt-in (AUX_MOE7=1): it gave nondeterministic, sometimes wrong results (G3 dlogit up to 32, KL 0.22 on
        // multi-row batches) although its self-test passes; cause open (LOG L-020)
        let grouped = !prefill && k.n >= 2 && !self.emu && std::env::var("AUX_MOE7").is_ok_and(|v| v == "1");
        let (g_gu, g_dn) = (grouped, grouped);
        if prefill {
            k.moe_route(rec, (D.div_ceil(gu_rm() as usize * moe_gu().1 as usize)) as u32)?;
            k.gemm_moe(rec, lw.get("ffn_gate_up_exps.weight"), lw.opt("ffn_gate_up_exps.scale"), b.xn.addr, hp.top_k as u32, b.gu.addr)?;
        } else if g_gu || g_dn {
            k.moe_route_dec(rec, (2 * hp.ff).div_ceil(32) as u32, MOE7_ROWS)?;
            if g_gu {
                k.mmv7_moe(rec, lw.get("ffn_gate_up_exps.weight"), lw.opt("ffn_gate_up_exps.scale"), b.xn.addr, hp.top_k as u32, b.gu.addr, false)?;
            } else {
                k.mmv_moe(rec, lw.get("ffn_gate_up_exps.weight"), lw.opt("ffn_gate_up_exps.scale"), b.xn.addr, hp.top_k as u32, b.gu.addr)?;
            }
        } else {
            k.mmv_moe(rec, lw.get("ffn_gate_up_exps.weight"), lw.opt("ffn_gate_up_exps.scale"), b.xn.addr, hp.top_k as u32, b.gu.addr)?;
        }
        let p = g.pipe("situ", &[])?;
        let push = Push::new().p(b.gu.addr).p(b.act.addr).p(k.tick).u(hp.ff as u32).u(hp.top_k as u32).f(hp.situ_beta).f(hp.situ_lb);
        rec.dispatch(g, &p, &push, (hp.ff.div_ceil(256) as u32, (k.n * hp.top_k) as u32, 1));
        if prefill {
            k.gemm_moe(rec, lw.get("ffn_down_exps.weight"), lw.opt("ffn_down_exps.scale"), b.act.addr, 1, b.dn.addr)?;
        } else if g_dn {
            k.mmv7_moe(rec, lw.get("ffn_down_exps.weight"), lw.opt("ffn_down_exps.scale"), b.act.addr, 1, b.dn.addr, true)?;
        } else {
            k.mmv_moe(rec, lw.get("ffn_down_exps.weight"), lw.opt("ffn_down_exps.scale"), b.act.addr, 1, b.dn.addr)?;
        }
        }
        // combine the routed outputs inside the post-FFN convolution, which adds into the residual
        let ci = ConvIn { acc: true, comb: Some((b.dn.addr, b.rw.addr, hp.top_k as u32)) };
        self.conv(k, rec, v, b.dn.addr, b.x.addr, lw.get("ffn_post_conv.weight").addr, 0, D, 2048 + D, 1.0 / 5f32.sqrt(), ci)?;
        Ok(())
    }

    /// Loop control gates: each (j, cur, msg, norm) is gate j (0 q, 1 k, 2 v, 3 ffn) on `cur` with message `msg`, in
    /// place, or with `norm` = (out, gain) RMS-normed into `out` (cur unchanged). Small batches run the controls' four
    /// stages side by side (one barrier per stage); larger ones one control after the other with scratch set 0.
    fn controls(&self, k: &K, rec: &mut Rec, lw: &crate::model::Layer, cs: &[(usize, u64, u64, Option<(u64, u64)>)]) -> Result<()> {
        if skip("ctrl") {
            return Ok(());
        }
        if cs.len() > 1 && k.n <= CTL_GROUP_ROWS {
            self.control_stages(k, rec, lw, cs, true)
        } else {
            for c in cs {
                self.control_stages(k, rec, lw, std::slice::from_ref(c), false)?;
            }
            Ok(())
        }
    }

    fn control_stages(&self, k: &K, rec: &mut Rec, lw: &crate::model::Layer, cs: &[(usize, u64, u64, Option<(u64, u64)>)], grouped: bool) -> Result<()> {
        let b = &k.c.bufs;
        let g = &k.c.g;
        let p = g.pipe("ctrl", &[])?;
        let set = |i: usize| -> &Ctl { &b.ctl[if grouped { i } else { 0 }] };
        let name = |j: usize| ["q", "k", "v", "ffn"][j];
        rec.group_begin_t("L1286");
        for (i, &(_, cur, msg, _)) in cs.iter().enumerate() {
            let c = set(i);
            let push = Push::new().p(cur).p(msg).p(c.cg.addr).p(c.cgain.addr).p(c.cforget.addr).p(k.tick).p(cur).p(cur).u(D as u32).u(D as u32).u(D as u32).u(0).f(0.0);
            rec.dispatch(g, &p, &push, (k.n as u32, 1, 1));
        }
        rec.group_end(g);
        rec.group_begin_t("L1293");
        for (i, &(j, ..)) in cs.iter().enumerate() {
            let c = set(i);
            k.mmv_l(rec, lw.get(&format!("loop_{}_ctrl_down.weight", name(j))), c.cg.addr, c.cgate.addr, false, "ctrl_down")?;
        }
        rec.group_end(g);
        // gain and forget side by side only on the decode kernels: grouped GEMMs (no barrier between the two, both
        // reading cgate) gave nondeterministic prefill logits in mixed loads; root cause unknown (LOG L-020)
        let gf_grouped = !k.pf();
        if gf_grouped {
            rec.group_begin_t("L1299d");
        }
        for (i, &(j, ..)) in cs.iter().enumerate() {
            let c = set(i);
            k.mmv_l(rec, lw.get(&format!("loop_{}_ctrl_gain.weight", name(j))), c.cgate.addr, c.cgain.addr, false, "ctrl_gf")?;
            k.mmv_l(rec, lw.get(&format!("loop_{}_ctrl_forget.weight", name(j))), c.cgate.addr, c.cforget.addr, false, "ctrl_gf")?;
        }
        if gf_grouped {
            rec.group_end(g);
        }
        rec.group_begin_t("L1306");
        for (i, &(_, cur, msg, norm)) in cs.iter().enumerate() {
            let c = set(i);
            let (out, w) = norm.unwrap_or((cur, cur));
            let eps = if norm.is_some() { self.hp.eps } else { 0.0 };
            let push = Push::new().p(cur).p(msg).p(c.cg.addr).p(c.cgain.addr).p(c.cforget.addr).p(k.tick).p(out).p(w).u(D as u32).u(D as u32).u(D as u32).u(1).f(eps);
            rec.dispatch(g, &p, &push, (k.n as u32, 1, 1));
        }
        rec.group_end(g);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn conv(&self, k: &K, rec: &mut Rec, v: &Visit, x: u64, y: u64, w: u64, dyn_: u64, ch: usize, coff: usize, norm: f32, ci: ConvIn) -> Result<()> {
        if k.n <= CTL_GROUP_ROWS {
            // small batches: outputs and the state commit in one stage
            return self.conv_mode(k, rec, v, x, y, w, dyn_, ch, coff, norm, 2, ci);
        }
        self.conv_mode(k, rec, v, x, y, w, dyn_, ch, coff, norm, 0, ci)?;
        self.conv_mode(k, rec, v, x, y, w, dyn_, ch, coff, norm, 1, ci)
    }

    #[allow(clippy::too_many_arguments)]
    fn conv_mode(&self, k: &K, rec: &mut Rec, v: &Visit, x: u64, y: u64, w: u64, dyn_: u64, ch: usize, coff: usize, norm: f32, only: u32, ci: ConvIn) -> Result<()> {
        if skip("conv") {
            return Ok(());
        }
        let c = k.c;
        let g = &c.g;
        let p = g.pipe("conv", &[])?;
        let state = c.conv.addr + (v.conv * c.nres * 3 * CONV_C * 4) as u64;
        for mode in only..only + 1 {
            let push = Push::new()
                .p(x)
                .p(y)
                .p(w)
.p(if dyn_ != 0 { dyn_ } else { x })
                .p(state)
                .p(k.tick)
                .u(ch as u32)
                .u(coff as u32)
                .u((3 * CONV_C) as u32)
                .u(ch as u32)
                .u(32)
                .u(if dyn_ != 0 { 128 } else { 0 })
                .u(mode)
                .f(norm)
                .p(ci.comb.map_or(x, |c| c.0))
                .p(ci.comb.map_or(x, |c| c.1))
                .u(ci.acc as u32 | (ci.comb.is_some() as u32) << 1)
                .u(ci.comb.map_or(0, |c| c.2));
            rec.dispatch(g, &p, &push, (ch.div_ceil(256) as u32, k.n as u32, 1));
        }
        Ok(())
    }

    /// Record segment `seg` (1..=7) of microbatch slot `m` into the card's recorder.
    /// The command buffer for segment `seg` of microbatch slot `m` with `n` rows and `nout` logit rows: recorded once
    /// per (row bucket, output bucket) and replayed (every per-tick value comes from the tick block); recorded every
    /// time when profiling or debugging.
    fn segment_cb(&self, seg: usize, m: usize, n: usize, nout: usize, multi: bool) -> Result<vk::CommandBuffer> {
        let ci = if seg % 2 == 1 { 0 } else { 1 };
        let c = &self.cards[ci];
        if self.prof || self.emu || c.recs[m].borrow().step.is_some() || std::env::var("AUX_NO_REPLAY").is_ok() {
            let mut rec = c.recs[m].borrow_mut();
            self.record_into(&mut rec, seg, m, n, nout, multi)?;
            return Ok(rec.cb);
        }
        let nb = n.next_power_of_two().min(NMAX);
        let ob = if nout == 0 { 0 } else { nout.next_power_of_two().min(NOUT) };
        let key = (seg, m, nb, ob, multi);
        if let Some(r) = c.cache.borrow().get(&key) {
            return Ok(r.cb);
        }
        let mut rec = Rec::new(&c.g, false)?;
        self.record_into(&mut rec, seg, m, nb, ob, multi)?;
        let cb = rec.cb;
        c.cache.borrow_mut().insert(key, rec);
        Ok(cb)
    }

    fn record_into(&self, rec: &mut Rec, seg: usize, m: usize, n: usize, nout: usize, multi: bool) -> Result<()> {
        let ci = if seg % 2 == 1 { 0 } else { 1 };
        let c = &self.cards[ci];
        let g = &c.g;
        let k = K { emu: self.emu, c, hp: &self.hp, tick: c.mb[m].tick.addr, n, multi };
        rec.begin(g, self.prof)?;
        if std::env::var("AUX_POISON_SCRATCH").is_ok() {
            // debugging: per-visit scratch must be written before it is read within a visit; NaN-fill it at every
            // segment start so a stale read shows up as NaN even in solo runs
            let bb = &c.bufs;
            let mut ps: Vec<Slice> = vec![bb.x, bb.mixp[0], bb.mixp[1], bb.msgs, bb.q, bb.k, bb.v, bb.r, bb.gte, bb.sink, bb.kdyn, bb.vdyn, bb.kpre, bb.vpre, bb.tab, bb.bkv, bb.part, bb.opre, bb.mx, bb.xn, bb.rlog, bb.rw, bb.gu, bb.act, bb.hn, bb.hg];
            ps.extend(bb.inp);
            ps.extend(bb.nrm);
            for c3 in &bb.ctl {
                ps.extend([c3.cg, c3.cgate, c3.cgain, c3.cforget]);
            }
            ps.extend([bb.att, bb.dn, bb.gsplit, bb.msgs]);
            for sl in ps {
                rec.fill(g, &sl, sl.bytes & !3, 0x7fc00000);
            }
            // index buffers: zeros (a NaN pattern read as a count would launch a huge indirect dispatch)
            for sl in [bb.ids, bb.plist, bb.pitems, bb.pitems2] {
                rec.fill(g, &sl, sl.bytes & !3, 0);
            }
        }
        if rec.step.is_some() {
            *self.dbg.lock().unwrap() = format!("segment {seg}");
            let lab = self.dbg.clone();
            let bb = &c.bufs;
            let watch: Vec<(&'static str, Slice, usize)> = vec![
                ("x", bb.x, D),
                ("q", bb.q, 3072),
                ("k", bb.k, 1024),
                ("v", bb.v, 1024),
                ("att", bb.att, 3072),
                ("xn", bb.xn, D),
                ("hn", bb.hn, D),
                ("inp0", bb.inp[0], D),
            ];
            // AUX_WATCH=x,att,... limits the checked buffers (each check reads them back)
            let watch: Vec<_> = match std::env::var("AUX_WATCH") {
                Ok(w) => watch.into_iter().filter(|(n, _, _)| w.split(',').any(|x| x == *n)).collect(),
                Err(_) => watch,
            };
            let ids = bb.ids;
            let card = ci;
            rec.on_step = Some(Box::new(move |name| {
                for (wn, sl, w) in &watch {
                    if sl.ptr.is_null() {
                        continue;
                    }
                    let v: Vec<f32> = sl.read(0, n * w);
                    if let Some(i) = v.iter().position(|x| !x.is_finite()) {
                        anyhow::bail!("card {card} {} after {name}: {wn}[{}] = {}", lab.lock().unwrap(), i, v[i]);
                    }
                }
                if !ids.ptr.is_null() {
                    let v: Vec<u32> = ids.read(0, n * 8);
                    if let Some(i) = v.iter().position(|&e| e >= 128) {
                        anyhow::bail!("card {card} {} after {name}: expert id {} at {i}", lab.lock().unwrap(), v[i]);
                    }
                }
                if std::env::var("AUX_TRACE").is_ok() {
                    eprintln!("card {card} {} {name}", lab.lock().unwrap());
                }
                if let Ok(path) = std::env::var("AUX_TRACE_FILE") {
                    use std::io::Write;
                    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path)?;
                    writeln!(f, "card {card} {} {name}", lab.lock().unwrap())?;
                    f.sync_data()?;
                }
                Ok(())
            }));
        }
        let b = &c.bufs;
        let mbb = &c.mb[m];
        let vb = NMAX * D * 4;
        let xv = |s: &Slice, i: usize| s.sub(i * vb, vb);
        let visits = |lo: usize, hi: usize| c.visits.iter().filter(move |v| v.slot >= lo && v.slot < hi).copied().collect::<Vec<_>>();
        match seg {
            1 => {
                k.rmsnorm(rec, mbb.emb.addr, b.x.addr, Some(&c.w.globals["token_embd_norm.weight"]), D)?;
                for v in visits(0, 12) {
                    self.visit(&k, rec, m, &v)?;
                    if v.ip == 5 {
                        k.copy(rec, &b.x, &mbb.pre_out, D);
                    }
                }
                k.copy(rec, &b.x, &xv(&mbb.xa2b, 0), D);
                k.copy(rec, &mbb.b[0], &xv(&mbb.xa2b, 1), D);
                k.copy(rec, &mbb.b[1], &xv(&mbb.xa2b, 2), D);
            }
            3 | 5 => {
                k.copy(rec, &xv(&mbb.xb2a, 0), &mbb.bank_b12, D);
                k.copy(rec, &xv(&mbb.xb2a, 1), &mbb.bank_out, D);
                k.copy(rec, &mbb.pre_out, &b.x, D);
                let lo = if seg == 3 { 24 } else { 36 };
                for v in visits(lo, lo + 6) {
                    self.visit(&k, rec, m, &v)?;
                }
                k.copy(rec, &b.x, &xv(&mbb.xa2b, 0), D);
            }
            2 | 4 | 6 => {
                k.copy(rec, &xv(&mbb.xa2b, 0), &b.x, D);
                if seg == 2 {
                    k.copy(rec, &xv(&mbb.xa2b, 1), &mbb.b[0], D);
                    k.copy(rec, &xv(&mbb.xa2b, 2), &mbb.b[1], D);
                }
                let lo = [0, 0, 12, 0, 30, 0, 42][seg];
                for v in visits(lo, lo + 6) {
                    self.visit(&k, rec, m, &v)?;
                }
                if seg < 6 {
                    k.copy(rec, &mbb.b[2], &mbb.bank_b12, D);
                    k.copy(rec, &b.x, &mbb.bank_out, D);
                    k.copy(rec, &mbb.bank_b12, &xv(&mbb.xb2a, 0), D);
                    k.copy(rec, &mbb.bank_out, &xv(&mbb.xb2a, 1), D);
                } else {
                    for v in visits(18, 24) {
                        self.visit(&k, rec, m, &v)?;
                    }
                    let blocks: Vec<u64> = (0..4).map(|j| mbb.b[j].addr).chain([b.x.addr]).collect();
                    let onw = c.w.globals["output_norm.weight"].addr;
                    k.mix(rec, &blocks, c.w.globals["output_res_query.weight"].addr, 1, b.hn.addr, NMAX * D, Some(([onw; 3], self.hp.eps)))?;
                    k.copy(rec, &b.hn, &xv(&mbb.xb2a, 0), D);
                }
            }
            7 => {
                k.copy(rec, &xv(&mbb.xb2a, 0), &b.hn, D);
                if nout > 0 {
                    let p = g.pipe("gather", &[])?;
                    let push = Push::new().p(b.hn.addr).p(b.hg.addr).p(k.tick).u(D as u32).u(OUTS_OFF as u32);
                    rec.dispatch(g, &p, &push, (D.div_ceil(256) as u32, nout as u32, 1));
                    let kh = K { emu: self.emu, c, hp: &self.hp, tick: k.tick, n: nout, multi: false };
                    let head = &c.w.globals["output.weight"];
                    if rec.step.is_some() {
                        eprintln!("head {:x} rows {} rb {} hg {:x} logits {:x} ({} B) nout {nout}", head.addr, head.rows(), head.row_bytes, b.hg.addr, mbb.logits.addr, mbb.logits.bytes);
                    }
                    // the head reads nout rows: a tick-independent count
                    let m_rows = head.rows();
                    let mut b0 = 0;
                    while b0 < nout {
                        let nb = (nout - b0).min(16).next_power_of_two() as u32;
                        let ch = if !self.emu { kh.choice(head, false, nb)? } else { 0 };
                        // batch-1 kernels (mmv4 / mmv6) only for one row; mmv7 is the batched one
                        let ch = if ch >= 100 && !(4000..5000).contains(&ch) && nb > 1 { 0 } else { ch };
                        let (p, hgrid) = kh.mmv_pipe(head, false, nb, ch, 1)?;
                        let push = Push::new()
                            .p(head.addr)
                            .p(b.hg.addr)
                            .p(mbb.logits.addr)
                            .p(k.tick)
                            .p(b.ids.addr)
                            .p(b.ones.addr)
                            .u(head.row_bytes as u32)
                            .u(head.k() as u32)
                            .u(m_rows as u32)
                            .u(nout as u32)
                            .u(D as u32)
                            .u(self.hp.vocab as u32)
                            .u(1)
                            .u(0)
                            .u(b0 as u32)
                            .u(0)
                            .f(1.0)
                            .u(0x8000_0000)
                            .p(b.tabs.addr);
                        rec.tag = Some("head");
                        rec.dispatch(g, &p, &push, hgrid);
                        rec.tag = None;
                        b0 += 16;
                    }
                    let _ = kh;
                    let p = g.pipe("softcap", &[])?;
                    let push = Push::new().p(mbb.logits.addr).p(k.tick).u(self.hp.vocab_used as u32).u(self.hp.vocab as u32).f(self.hp.softcap);
                    rec.dispatch(g, &p, &push, (self.hp.vocab_used.div_ceil(256) as u32, nout as u32, 1));
                }
            }
            _ => unreachable!(),
        }
        rec.end(g)?;
        Ok(())
    }

    /// Run one microbatch through all seven segments and return the logits of its output rows.
    pub fn run(&mut self, batch: &Batch) -> Result<Vec<Vec<f32>>> {
        Ok(self.run_many(std::slice::from_ref(batch))?.pop().unwrap())
    }

    /// Run microbatches interleaved across the cards (SPEC D7): each card alternates between them, so while A runs a
    /// segment of one, B runs a segment of another. Batch i uses microbatch slot i % NMB and starts once batch i - NMB
    /// has finished, so any number of batches (e.g. all the chunks of a long prompt) keep both cards busy without
    /// draining the pipeline between pairs. Returns each one's logits.
    pub fn run_many(&mut self, batches: &[Batch]) -> Result<Vec<Vec<Vec<f32>>>> {
        ensure!(!batches.is_empty(), "no microbatches");
        let nb = batches.len();
        // next[i] = next segment (0 = not started: its slot's tick is not written yet; 1..=7; 8 = done)
        let mut next = vec![0usize; nb];
        let mut out: Vec<Vec<Vec<f32>>> = vec![vec![]; nb];
        let mut running: [Option<usize>; 2] = [None, None];
        // AUX_SEGT=1: host timeline of the segments (record lookup, submit, completion)
        let segt = std::env::var("AUX_SEGT").is_ok();
        let mut seglog: Vec<String> = vec![];
        let mut tsub = [std::time::Instant::now(); 2];
        let t_run = std::time::Instant::now();
        let vocab = self.hp.vocab;
        let used = self.hp.vocab_used;
        loop {
            // start work on idle cards: the earliest batch whose next segment belongs to the card and is not running
            // AUX_SERIAL_CARDS: one card at a time (debugging cross-card races)
            let serial = std::env::var("AUX_SERIAL_CARDS").is_ok();
            for ci in 0..2 {
                if running[ci].is_some() || serial && running.iter().any(|r| r.is_some()) {
                    continue;
                }
                for i in 0..nb {
                    let seg = next[i].max(1);
                    if seg > 7 || (seg % 2 == 1) != (ci == 0) || running.iter().any(|r| *r == Some(i)) {
                        continue;
                    }
                    // a later batch never overtakes an earlier one on the same segment: consecutive chunks of one
                    // sequence may sit in consecutive batches (the later one reads the earlier one's KV / state)
                    if (0..i).any(|e| next[e] <= seg) {
                        continue;
                    }
                    // the slot is free once the batch that used it before has finished
                    if next[i] == 0 && i >= NMB && next[i - NMB] <= 7 {
                        continue;
                    }
                    // AUX_MB_ORDER_CARD=c: on card c, batch i runs only after the earlier ones finished their segments
                    // on that card (debugging: which card's interleaving matters)
                    if let Ok(oc) = std::env::var("AUX_MB_ORDER_CARD") {
                        let oc: usize = oc.parse().unwrap_or(9);
                        let last = if oc == 0 { 7 } else { 6 };
                        if ci == oc && (0..i).any(|e| next[e] <= last) {
                            continue;
                        }
                    }
                    // AUX_MB_SEQUENTIAL: batch i starts only after the earlier ones finished (debugging)
                    if std::env::var("AUX_MB_SEQUENTIAL").is_ok() && (0..i).any(|e| next[e] <= 7) {
                        continue;
                    }
                    let m = i % NMB;
                    if next[i] == 0 {
                        self.write_tick(m, &batches[i])?;
                        next[i] = 1;
                    }
                    let (n, nout) = (batches[i].rows.len(), batches[i].outs.len());
                    let tq = std::time::Instant::now();
                    // a sequence with several rows (below the prefill size): prefill kernels (K::pf)
                    let rows = &batches[i].rows;
                    let multi = rows.windows(2).any(|w| w[0].0 == w[1].0) && std::env::var("AUX_NO_MULTI_PF").is_err();
                    let cb = self.segment_cb(seg, m, n, nout, multi)?;
                    let c = &self.cards[ci];
                    let tr = tq.elapsed();
                    gpu::submit(&c.g, c.g.cq, cb, c.fences[m])?;
                    if segt {
                        seglog.push(format!("{:8.0} us seg {seg} card {ci} batch {i}: get_cb {:.0} us, submit {:.0} us", t_run.elapsed().as_secs_f64() * 1e6, tr.as_secs_f64() * 1e6, (tq.elapsed() - tr).as_secs_f64() * 1e6));
                        tsub[ci] = std::time::Instant::now();
                    }
                    running[ci] = Some(i);
                    break;
                }
            }
            if running.iter().all(|r| r.is_none()) {
                break;
            }
            // wait for whichever finishes first (spin: the hand-off latency is the point)
            let t0 = std::time::Instant::now();
            'w: loop {
                for ci in 0..2 {
                    if let Some(i) = running[ci] {
                        let m = i % NMB;
                        let c = &self.cards[ci];
                        if gpu::fence_done(&c.g, c.fences[m])? {
                            if segt {
                                seglog.push(format!("{:8.0} us   card {ci} done after {:.0} us", t_run.elapsed().as_secs_f64() * 1e6, tsub[ci].elapsed().as_secs_f64() * 1e6));
                            }
                            if self.prof {
                                let mut p = std::mem::take(&mut self.profile);
                                c.recs[m].borrow().profile(&c.g, &mut p)?;
                                self.profile = p;
                            }
                            running[ci] = None;
                            next[i] += 1;
                            if next[i] <= 7 {
                                self.handoff(ci, m, batches[i].rows.len(), next[i] - 1);
                            } else {
                                // done: read the logits before the slot is reused
                                let lg = &self.cards[0].mb[m].logits;
                                out[i] = (0..batches[i].outs.len()).map(|r| lg.read::<f32>(r * vocab, used)).collect();
                            }
                            if let Ok(path) = std::env::var("AUX_DUMP_XCH") {
                                // debugging: the residual rows each segment hands off, tagged (first resident, segment)
                                use std::io::Write;
                                let res = batches[i].rows[0].0;
                                let n = batches[i].rows.len() * D;
                                let src = &self.cards[ci].mb[m];
                                let sl = if ci == 0 { &src.xa2b } else { &src.xb2a };
                                let v: Vec<f32> = sl.read(0, n);
                                let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&path)?;
                                writeln!(f, "res {res} pos {} seg {} sum {:.9e}", batches[i].rows[0].1, next[i] - 1, v.iter().map(|x| *x as f64).sum::<f64>())?;
                            }
                            break 'w;
                        }
                    }
                }
                if t0.elapsed().as_secs() > 100 {
                    anyhow::bail!("segment wait exceeded 100 s");
                }
                std::hint::spin_loop();
            }
        }
        if segt {
            for l in &seglog {
                eprintln!("{l}");
            }
            eprintln!("run_many total {:.0} us", t_run.elapsed().as_secs_f64() * 1e6);
        }
        for c in &self.cards {
            c.tune.borrow_mut().save();
        }
        Ok(out)
    }

    /// Copy what segment `seg` (just finished on card `ci`) wrote to microbatch `m`'s exchange area (the `rows` in use)
    /// to the other card's copy: A writes only xa2b (3 vectors after segment 1, the residual after 3 / 5), B only xb2a
    /// (the bank pair after 2 / 4, the normed head input after 6).
    fn handoff(&self, ci: usize, m: usize, rows: usize, seg: usize) {
        let vb = NMAX * D * 4;
        let n = rows * D * 4;
        let (src, dst) = (&self.cards[ci].mb[m], &self.cards[1 - ci].mb[m]);
        let (s, d, nv) = if ci == 0 { (&src.xa2b, &dst.xa2b, if seg == 1 { 3 } else { 1 }) } else { (&src.xb2a, &dst.xb2a, if seg < 6 { 2 } else { 1 }) };
        for j in 0..nv {
            unsafe { std::ptr::copy_nonoverlapping(s.ptr.add(j * vb), d.ptr.add(j * vb), n) };
        }
    }

    /// Bytes of one resident slot's sequence state (ring set + conv states) per card.
    pub fn state_bytes(&self) -> usize {
        20 * self.cards[0].kvf.pair_bytes(RING) + 24 * 3 * CONV_C * 4
    }

    /// Copy resident slot `res`'s ring set and conv states to (`save`) or from host memory `host[card]`.
    pub fn copy_state(&self, res: usize, host: [&Slice; 2], save: bool) -> Result<()> {
        for ci in 0..2 {
            let c = &self.cards[ci];
            let g = &c.g;
            let rbytes = 20 * c.kvf.pair_bytes(RING);
            let cper = 3 * CONV_C * 4;
            let mut regions = vec![(c.rings.off + res * rbytes, 0usize, rbytes)];
            for slot in 0..24 {
                regions.push((c.conv.off + (slot * c.nres + res) * cper, rbytes + slot * cper, cper));
            }
            let (dev_buf, host_buf) = (c.rings.buf, host[ci].buf);
            ensure!(c.conv.buf == c.rings.buf || true);
            let mut rec = Rec::new(g, false)?;
            rec.begin(g, false)?;
            for (i, (doff, hoff, len)) in regions.into_iter().enumerate() {
                let dbuf = if i == 0 { dev_buf } else { c.conv.buf };
                let r = [vk::BufferCopy::default()
                    .src_offset(if save { doff } else { host[ci].off + hoff } as u64)
                    .dst_offset(if save { host[ci].off + hoff } else { doff } as u64)
                    .size(len as u64)];
                unsafe {
                    if save {
                        g.device.cmd_copy_buffer(rec.cb, dbuf, host_buf, &r)
                    } else {
                        g.device.cmd_copy_buffer(rec.cb, host_buf, dbuf, &r)
                    }
                };
            }
            rec.end(g)?;
            let f = g.fence()?;
            gpu::submit(g, g.cq, rec.cb, f)?;
            gpu::wait(g, f, 0)?;
            unsafe {
                g.device.destroy_fence(f, None);
                g.device.free_command_buffers(g.pool, &[rec.cb]);
            }
        }
        Ok(())
    }

    /// Copy KV pages `pages` (pool page ids) to (`save`) or from consecutive page slots of host memory `host[card]`.
    pub fn copy_pages(&self, pages: &[u32], host: [&Slice; 2], save: bool) -> Result<()> {
        if pages.is_empty() {
            return Ok(());
        }
        for ci in 0..2 {
            let c = &self.cards[ci];
            let g = &c.g;
            let regions: Vec<vk::BufferCopy> = pages
                .iter()
                .enumerate()
                .map(|(i, &pg)| {
                    let pb = c.page_bytes;
                    let d = (c.pool.off + pg as usize * pb) as u64;
                    let h = (host[ci].off + i * pb) as u64;
                    let (s, t) = if save { (d, h) } else { (h, d) };
                    vk::BufferCopy::default().src_offset(s).dst_offset(t).size(pb as u64)
                })
                .collect();
            let mut rec = Rec::new(g, false)?;
            rec.begin(g, false)?;
            unsafe {
                if save {
                    g.device.cmd_copy_buffer(rec.cb, c.pool.buf, host[ci].buf, &regions)
                } else {
                    g.device.cmd_copy_buffer(rec.cb, host[ci].buf, c.pool.buf, &regions)
                }
            };
            rec.end(g)?;
            let f = g.fence()?;
            gpu::submit(g, g.cq, rec.cb, f)?;
            gpu::wait(g, f, 0)?;
            unsafe {
                g.device.destroy_fence(f, None);
                g.device.free_command_buffers(g.pool, &[rec.cb]);
            }
        }
        Ok(())
    }

    /// Copy pool page `src` to page `dst` on both cards (copy-on-write of a shared partial page).
    pub fn copy_page(&self, src: u32, dst: u32) -> Result<()> {
        for c in &self.cards {
            let g = &c.g;
            let r = [vk::BufferCopy::default()
                .src_offset((c.pool.off + src as usize * c.page_bytes) as u64)
                .dst_offset((c.pool.off + dst as usize * c.page_bytes) as u64)
                .size(c.page_bytes as u64)];
            let mut rec = Rec::new(g, false)?;
            rec.begin(g, false)?;
            unsafe { g.device.cmd_copy_buffer(rec.cb, c.pool.buf, c.pool.buf, &r) };
            rec.end(g)?;
            let f = g.fence()?;
            gpu::submit(g, g.cq, rec.cb, f)?;
            gpu::wait(g, f, 0)?;
            unsafe {
                g.device.destroy_fence(f, None);
                g.device.free_command_buffers(g.pool, &[rec.cb]);
            }
        }
        Ok(())
    }

    /// Debugging: fill every per-microbatch-slot buffer and every scratch buffer of both cards with `v` (32-bit
    /// pattern): a later read of memory a step did not write shows up as a dependence on `v`.
    pub fn fill_all(&self, v: u32) -> Result<()> {
        for c in &self.cards {
            let g = &c.g;
            let bb = &c.bufs;
            let mut ps: Vec<Slice> = vec![bb.x, bb.mixp[0], bb.mixp[1], bb.msgs, bb.q, bb.k, bb.v, bb.r, bb.gte, bb.sink, bb.kdyn, bb.vdyn, bb.kpre, bb.vpre, bb.tab, bb.bkv, bb.part, bb.opre, bb.mx, bb.xn, bb.rlog, bb.rw, bb.gu, bb.act, bb.hn, bb.hg, bb.gsplit];
            ps.extend(bb.inp);
            ps.extend(bb.nrm);
            for c3 in &bb.ctl {
                ps.extend([c3.cg, c3.cgate, c3.cgain, c3.cforget]);
            }
            for m in &c.mb {
                ps.extend(m.b);
                ps.extend([m.bank_b12, m.bank_out, m.pre_out]);
            }
            let mut rec = Rec::new(g, false)?;
            rec.begin(g, false)?;
            for sl in ps {
                rec.fill(g, &sl, sl.bytes & !3, v);
            }
            for sl in [bb.ids, bb.plist, bb.pitems, bb.pitems2] {
                rec.fill(g, &sl, sl.bytes & !3, 0);
            }
            rec.end(g)?;
            let f = g.fence()?;
            gpu::submit(g, g.cq, rec.cb, f)?;
            gpu::wait(g, f, 0)?;
            unsafe {
                g.device.destroy_fence(f, None);
                g.device.free_command_buffers(g.pool, &[rec.cb]);
            }
        }
        Ok(())
    }

    /// Debugging: copy `bytes` of a device slice of card `ci` into `host` (a host_alloc slice of that card).
    pub fn read_back(&self, ci: usize, src: &Slice, host: &Slice, bytes: usize) -> Result<()> {
        let g = &self.cards[ci].g;
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        rec.copy(g, src, host, bytes);
        rec.host_barrier(g);
        rec.end(g)?;
        let f = g.fence()?;
        gpu::submit(g, g.cq, rec.cb, f)?;
        gpu::wait(g, f, 0)?;
        unsafe {
            g.device.destroy_fence(f, None);
            g.device.free_command_buffers(g.pool, &[rec.cb]);
        }
        Ok(())
    }

    /// Host memory (GTT) for saved state / pages: one slice per card.
    pub fn host_alloc(&mut self, bytes: usize) -> Result<[Slice; 2]> {
        let a = self.host_arena[0].alloc(&self.cards[0].g, bytes)?;
        let b = self.host_arena[1].alloc(&self.cards[1].g, bytes)?;
        Ok([a, b])
    }
}
