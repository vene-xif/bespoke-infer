//! DSpark speculative drafter (LOG L-006): loads a `dflash`-arch drafter GGUF for the Inkling 2 target and runs
//! one draft round per decode step: a 3-layer bidirectional block over 8 rows (anchor + mask features from the
//! target's captured taps), then the Markov chain head for the W drafts. The target verifies 1+W rows in one
//! pass; acceptance is lossless (the token stream is bit-identical to W=0).
//!
//! Structure (mirrors llama.cpp `src/models/dflash.cpp` graph_inkling2):
//! - context injection (after every committed forward): per draft layer, the 4-tap softmax mix + RMS-norm
//!   (dflare_norm) -> attn_k_ctx/attn_v_ctx -> per-head norm + rope -> the drafter's own q8_0 KV (ring for SWA
//!   layers, linear up to `dctx`); plus f_rnn = mix row 3 + dspark_norm from the last committed row's taps.
//! - block forward: anchors = host-side rmsnorm(tok_embd[anchor])*tok_norm at cur row 0, mask_embd at rows 1..7;
//!   attn (non-causal over ctx + all 8 block keys), FFN, final norm (output_norm).
//! - chain (steps 1..W): joint = [state, markov_w1[prev], cur[i], f_rnn]; fc + bias; gate/cand/latent chunks;
//!   state = cand + gate*(state-cand); h_corr = cur[i] + hidden_out*latent + bias; logits = W_out * h_corr
//!   (linear head: softcap is monotone, only the argmax is used); prev = first-max over ids < vocab_used
//!   (exact topk.comp order).

use crate::engine::{Card, K, D, NMAX, TOPK};
use crate::gpu::{Arena, Gpu, Place, Push, Rec, Slice};
use anyhow::{bail, ensure, Context, Result};
use bespoke_sdk_weights::gguf::Gguf;
use std::collections::HashMap;

use crate::model::{fmt_of, Tensor};

pub const DBLOCK: usize = 8; // draft block rows
pub const DRANK: usize = 256; // markov rank
pub const DFF: usize = 9216; // draft FFN width

/// spec_ctl words (u32, BAR; kernels read via GU32; the host writes before every submit).
pub const SPEC_ANCHOR: usize = 0;
pub const SPEC_FROW: usize = 1;
pub const SPEC_POS0: usize = 2;
pub const SPEC_REWIND: usize = 3;
pub const SPEC_KEEP: usize = 4;
pub const SPEC_NCH_FULL: usize = 5;
pub const SPEC_NCH_SWA: usize = 6;
/// L-014: the resident slot the guarded conv rewind (word 3/4) belongs to (conv_rewind.comp restores only it)
pub const SPEC_SLOT: usize = 7;
pub const SPEC_WORDS: usize = 16;

#[derive(Clone, Debug)]
pub struct DraftHp {
    pub n_layer: usize,
    pub ff: usize,
    pub rank: usize,
    pub block: usize,
    pub vocab: usize,
    pub vocab_used: usize,
    pub swa: Vec<bool>,
    pub window: usize,
    pub eps: f32,
    pub target_layers: Vec<usize>,
    /// 2DSD drafter (LOG L-006 6B): 5 full-attention layers, fc+hidden_norm fusion of 5 taps, vanilla Markov
    /// head (markov_w2 bias) instead of the RNN chain. Detected from the GGUF key `dflash.variant == "2dsd"`.
    pub two_dsd: bool,
}

/// One drafter instance. Buffers live in the card's arenas (allocated before the KV pool is sized).
pub struct Draft {
    pub hp: DraftHp,
    pub warena: Arena,
    /// markov_w1 (the [vocab][rank] token embedding of the chain) stays in host memory: the chain reads
    /// rank*2 bytes per step, PCIe is not on the critical path. Held only to keep the allocation alive.
    #[allow(dead_code)]
    hostarena: Arena,
    pub w: HashMap<String, Tensor>,
    // capture / rollback / control
    pub taps: Slice, // [planes][NMAX][D] f32, device (4 planes stock: 3 taps + hn; 5 for 2DSD)
    pub conv_hist: Slice, // [48][nres][11][CONV_C] f32, device
    pub ctl: Slice, // SPEC_WORDS u32, BAR
    pub dtick: Slice, // block tick (BAR): [0]=8, words 8..10 / 12..14: attn_a indirect grids
    pub otick: Slice, // chain tick (BAR): [0]=1, [2]=1
    pub dids: Slice, // draft ids readback [8][32] u32
    pub tap_slots: Vec<usize>, // capture points: tap i = pre-visit copy of x at target slot tap_slots[i]
    pub tapcat: Option<Slice>, // 2DSD only: [NMAX][5][D] f32, raw tap concatenation fed to fc.weight
    pub fuse: [[f32; 4]; 4], // softmaxed dspark_fuse rows (0..2 layers, 3 = f_rnn)
    // block scratch [DBLOCK rows]
    pub cur: Slice, // [8][D] (BAR: the host writes row 0 = the anchor embedding)
    xn: Slice,
    q: Slice,
    k: Slice,
    v: Slice,
    opre: Slice,
    gu: Slice, // [8][ff]
    gup: Slice,
    act: Slice,
    // injection scratch [NMAX rows]
    xn_ctx: Slice,
    kc: Slice, // [NMAX][1024]
    vc: Slice,
    // drafter KV (q8_0): per layer, K plane then V plane of [slot][8 heads][136 B]
    pub kv: Vec<Option<Slice>>,
    pub dctx: usize, // committed-position capacity of the linear plane
    part: Slice, // attn partials [512 chunks][8 kvh][24 pairs][130]
    state: Slice,
    frnn: Slice,
    joint_in: Slice,
    joint_out: Slice,
    latent: Slice,
    corr: Slice,
    hcorr: Slice, // [8][D]
    pub dids_dev: Slice,
    dids_val: Slice,
}

/// q8_0 KV: 4 blocks x (2 B f16 scale + 32 B i8) per 128-dim head = 136 B; 8 heads = 1088 B per position and plane.
pub const KV_POS: usize = 8 * 136;
/// chunks of the attention stage A (dspark_attn.comp: 256 keys), max chunks for the partial buffer
pub const ACHUNK: usize = 512;

impl Draft {
    /// Allocate the drafter inside the card's arenas. `non_engine` / `ours` are the pool-sizing numbers from
    /// Card::new at the point of the call; the drafter claims its share of the remaining VRAM (keeping the
    /// >= 1024-page KV floor) for its own context KV, up to `ACHUNK`*256 committed positions.
    pub fn new(
        g: &Gpu,
        scratch: &mut Arena,
        bar: &mut Arena,
        rb: &mut Arena,
        path: &std::path::Path,
        nres: usize,
        non_engine: usize,
        ours: usize,
        page_bytes: usize,
    ) -> Result<Draft> {
        let (scratch0, bar0) = (scratch.allocated, bar.allocated);
        let gguf = Gguf::open_path(path)?;
        ensure!(gguf.arch().unwrap_or("") == "dflash", "drafter is not a dflash GGUF (arch {:?})", gguf.arch());
        let gk = |s: &str| format!("dflash.{s}");
        let u = |s: &str| gguf.meta_u64(&gk(s)).map(|v| v as usize).with_context(|| format!("GGUF key {}", gk(s)));
        let f = |s: &str| gguf.meta_f64(&gk(s)).map(|v| v as f32).with_context(|| format!("GGUF key {}", gk(s)));
        let arr_u = |s: &str| -> Result<Vec<u64>> {
            match gguf.meta.get(&gk(s)) {
                Some(bespoke_sdk_weights::gguf::Meta::Arr(v)) => Ok(v.iter().map(|m| m.as_u64().unwrap_or(0)).collect()),
                Some(m) => Ok(vec![m.as_u64().unwrap_or(0)]),
                None => bail!("GGUF key {}", gk(s)),
            }
        };
        let swa = match gguf.meta.get(&gk("attention.sliding_window_pattern")) {
            Some(bespoke_sdk_weights::gguf::Meta::Arr(v)) => v.iter().map(|m| matches!(m, bespoke_sdk_weights::gguf::Meta::Bool(true))).collect(),
            _ => bail!("sliding_window_pattern"),
        };
        let two_dsd = matches!(gguf.meta.get("dflash.variant"), Some(bespoke_sdk_weights::gguf::Meta::Str(s)) if s == "2dsd");
        let hp = DraftHp {
            n_layer: u("block_count")?,
            ff: u("feed_forward_length")?,
            rank: u("dspark.markov_rank")?,
            block: u("block_size")?,
            vocab: u("vocab_size")?,
            vocab_used: u("vocab_size_unpadded")?,
            swa,
            window: u("attention.sliding_window")?,
            eps: f("attention.layer_norm_rms_epsilon")?,
            target_layers: arr_u("target_layers")?.iter().map(|v| *v as usize).collect(),
            two_dsd,
        };
        if two_dsd {
            ensure!(
                hp.n_layer == 5 && hp.ff == DFF && hp.rank == DRANK && hp.block == DBLOCK && hp.vocab == 201024 && hp.vocab_used == 200058
                    && hp.window == 1024 && hp.target_layers.len() == 5 && hp.swa.iter().all(|s| !s),
                "unexpected 2DSD drafter shape {hp:?}"
            );
        } else {
            ensure!(
                hp.n_layer == 3 && hp.ff == DFF && hp.rank == DRANK && hp.block == DBLOCK && hp.vocab == 201024 && hp.vocab_used == 200058
                    && hp.window == 1024 && hp.target_layers.len() == 4,
                "unexpected drafter shape {hp:?}"
            );
        }
        // tap capture points: target_layers index chronological visits (0..47). The GGUF stores visit numbers;
        // engine slots renumber the core passes (visit 23 -> slot 29, 41 -> 47). Stock CHERRY_TAPS overrides
        // raw slot ids (convention B: 5,23,41).
        let v2s = |t: usize| -> usize {
            match t {
                0..=17 => t,
                18..=29 => 24 + (t - 18),
                30..=41 => 36 + (t - 30),
                42..=47 => 18 + (t - 42),
                _ => t,
            }
        };
        let tap_slots: Vec<usize> = match std::env::var("CHERRY_TAPS") {
            Ok(v) => {
                let s: Vec<usize> = v.split(',').map(|x| x.trim().parse().unwrap_or(usize::MAX)).collect();
                ensure!(!s.iter().any(|&x| x >= 48), "CHERRY_TAPS slot ids must be < 48");
                s
            }
            // stock's target_layers has a 4th entry (visit 48 = final norm) that is not a tap slot
            Err(_) => hp.target_layers.iter().take(if two_dsd { 5 } else { 3 }).map(|&t| v2s(t)).collect(),
        };
        ensure!(tap_slots.len() == if two_dsd { 5 } else { 3 }, "tap_slots count {} for two_dsd {two_dsd}", tap_slots.len());
        // softmaxed feature-mixture weights (host-side, once; stock only)
        let mut fuse = [[0.0f32; 4]; 4];
        if !two_dsd {
            let fz = gguf.bytes("dspark_fuse.weight")?;
            for r in 0..4 {
                let w: Vec<f32> = (0..4).map(|i| f32::from_le_bytes(fz[(r * 16 + i * 4)..(r * 16 + i * 4 + 4)].try_into().unwrap())).collect();
                let m = w.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let e: Vec<f32> = w.iter().map(|x| (x - m).exp()).collect();
                let z: f32 = e.iter().sum();
                fuse[r] = [e[0] / z, e[1] / z, e[2] / z, e[3] / z];
            }
        }

        // weights: everything on-device except markov_w1
        let mut names: Vec<String> = gguf.tensors.keys().cloned().collect();
        names.sort();
        let mut plan = crate::gpu::Plan::new();
        let mut hplan = crate::gpu::Plan::new();
        for n in &names {
            let info = gguf.info(n)?;
            if *n == "markov_w1.weight" {
                hplan.add(info.nbytes + 64);
            } else {
                plan.add(info.nbytes + 64);
            }
        }
        let mut warena = Arena::new(Place::Device, 0);
        let slices = plan.commit(g, &mut warena)?;
        let mut hostarena = Arena::new(Place::Host, 0);
        let hslices = hplan.commit(g, &mut hostarena)?;
        let mut w = HashMap::new();
        let mut si = 0usize;
        let mut hi = 0usize;
        for n in &names {
            let info = gguf.info(n)?.clone();
            let data = gguf.bytes(n)?;
            let s = if *n == "markov_w1.weight" {
                let s = hslices[hi];
                hi += 1;
                s
            } else {
                let s = slices[si];
                si += 1;
                s
            };
            s.write(0, data);
            let t = Tensor { addr: s.addr, ty: info.ty, fmt: fmt_of(info.ty)?, dims: info.dims.clone(), row_bytes: info.row_bytes(), expert_bytes: 0 };
            w.insert(n.clone(), t);
        }
        if two_dsd {
            for need in ["mask_embd.weight", "output_norm.weight", "hidden_norm.weight", "fc.weight", "markov_w1.weight", "markov_w2.weight"] {
                ensure!(w.contains_key(need), "drafter GGUF lacks {need}");
            }
            for il in 0..5 {
                for need in ["attn_norm", "ffn_norm", "attn_q_norm", "attn_k_norm"] {
                    ensure!(w.contains_key(&format!("blk.{il}.{need}.weight")), "drafter GGUF lacks blk.{il}.{need}.weight");
                }
            }
        } else {
            for need in ["mask_embd.weight", "output_norm.weight", "dspark_norm.weight", "joint_proj.bias", "dspark_hidden_out.bias", "markov_w1.weight"] {
                ensure!(w.contains_key(need), "drafter GGUF lacks {need}");
            }
            for il in 0..3 {
                for need in ["attn_norm", "dflare_norm", "ffn_norm", "attn_q_norm", "attn_k_norm", "attn_k_ctx_norm"] {
                    ensure!(w.contains_key(&format!("blk.{il}.{need}.weight")), "drafter GGUF lacks blk.{il}.{need}.weight");
                }
            }
        }

        let f32 = |a: &mut Arena, g: &Gpu, n: usize| -> Result<Slice> { a.alloc(g, n * 4) };
        let taps = f32(scratch, g, if two_dsd { 5 } else { 4 } * NMAX * D)?;
        let tapcat = if two_dsd { Some(f32(scratch, g, NMAX * 5 * D)?) } else { None };
        let conv_hist = f32(scratch, g, 48 * nres * 11 * crate::engine::CONV_C)?;
        let ctl = bar.alloc(g, SPEC_WORDS * 4)?;
        ctl.write(0, &vec![0u32; SPEC_WORDS]);
        let dtick = bar.alloc(g, crate::engine::TICK_WORDS * 4)?;
        dtick.write(0, &vec![0u32; crate::engine::TICK_WORDS]);
        let otick = bar.alloc(g, crate::engine::TICK_WORDS * 4)?;
        otick.write(0, &vec![0u32; crate::engine::TICK_WORDS]);
        let dids = rb.alloc(g, DBLOCK * TOPK * 4)?;
        let cur = bar.alloc(g, DBLOCK * D * 4)?; // host writes the anchor row (f32 [8][D])
        let xn = f32(scratch, g, DBLOCK * D)?;
        let q = f32(scratch, g, DBLOCK * 3072)?;
        let k = f32(scratch, g, DBLOCK * 1024)?;
        let v = f32(scratch, g, DBLOCK * 1024)?;
        let opre = f32(scratch, g, DBLOCK * D)?;
        let gu = f32(scratch, g, DBLOCK * DFF)?;
        let gup = f32(scratch, g, DBLOCK * DFF)?;
        let act = f32(scratch, g, DBLOCK * DFF)?;
        let xn_ctx = f32(scratch, g, NMAX * D)?;
        let kc = f32(scratch, g, NMAX * 1024)?;
        let vc = f32(scratch, g, NMAX * 1024)?;
        let part = f32(scratch, g, 513 * 8 * 24 * 130)?;
        let state = f32(scratch, g, DRANK)?;
        let frnn = f32(scratch, g, D)?;
        let joint_in = f32(scratch, g, 2 * DRANK + 2 * D)?;
        let joint_out = f32(scratch, g, 4 * DRANK)?;
        let latent = f32(scratch, g, DRANK)?;
        let corr = f32(scratch, g, D)?;
        let hcorr = f32(scratch, g, DBLOCK * D)?;
        let dids_dev = scratch.alloc(g, DBLOCK * TOPK * 4)?;
        let dids_val = scratch.alloc(g, DBLOCK * TOPK * 4)?;
        // own context KV: SWA layers are 1056-cell rings; the full layer is linear [dctx]
        let avail = (g.vram_total() as usize).saturating_sub(non_engine + ours + warena.allocated + (scratch.allocated - scratch0) + (bar.allocated - bar0));
        let n_ring = hp.swa.iter().filter(|s| **s).count();
        let n_lin = hp.swa.iter().filter(|s| !**s).count();
        let ring_bytes = n_ring * 2 * crate::engine::RING * KV_POS;
        let budget = avail.saturating_sub(1024 * page_bytes).saturating_sub(ring_bytes);
        let dctx = (budget / (2 * KV_POS * n_lin.max(1))).min(ACHUNK * 256);
        // stock (3 layers, 1 linear plane) always lands >= 131072; 2DSD's five linear planes share the same
        // budget, so on 16 GiB cards the window shrinks to a few thousand positions (serve falls back to plain
        // decode past it). Anything under 4096 positions is not worth drafting for.
        let min_dctx = if two_dsd { 4096 } else { 16384 };
        ensure!(dctx >= min_dctx, "not enough VRAM for a useful drafter KV window ({} MiB left, need >= {} positions; total {} non_engine {} ours {} scratch+{} bar+{} page {}) ", budget >> 20, min_dctx, g.vram_total() >> 20, non_engine >> 20, ours >> 20, (scratch.allocated - scratch0) >> 20, (bar.allocated - bar0) >> 20, page_bytes);
        let mut kv: Vec<Option<Slice>> = vec![None; hp.n_layer];
        for il in 0..hp.n_layer {
            let cap = if hp.swa[il] { crate::engine::RING } else { dctx };
            kv[il] = Some(scratch.alloc(g, 2 * cap * KV_POS)?);
        }
        eprintln!("{}: drafter KV: {n_lin} linear layer(s) x {} positions ({} MiB), rings {} MiB", g.name, dctx, (n_lin * 2 * dctx * KV_POS) >> 20, ring_bytes >> 20);
        Ok(Draft {
            hp,
            warena,
            hostarena,
            w,
            taps,
            conv_hist,
            ctl,
            dtick,
            otick,
            dids,
            tap_slots,
            tapcat,
            fuse,
            cur,
            xn,
            q,
            k,
            v,
            opre,
            gu,
            gup,
            act,
            xn_ctx,
            kc,
            vc,
            kv,
            dctx,
            part,
            state,
            frnn,
            joint_in,
            joint_out,
            latent,
            corr,
            hcorr,
            dids_dev,
            dids_val,
        })
    }

    /// Tensor by (short) name: bare names resolve to `<name>.weight` (`.bias` fallback), like llama.cpp's lookup.
    #[inline]
    fn w(&self, n: &str) -> &Tensor {
        match self.w.get(n) {
            Some(t) => t,
            None => match self.w.get(&format!("{n}.weight")).or_else(|| self.w.get(&format!("{n}.bias"))) {
                Some(t) => t,
                None => panic!("drafter lacks {n}"),
            },
        }
    }
    #[inline]
    fn blk(&self, il: usize, s: &str) -> &Tensor {
        self.w(&format!("blk.{il}.{s}"))
    }
    #[inline]
    fn kvk(&self, il: usize) -> u64 {
        self.kv[il].as_ref().expect("draft KV allocated").addr
    }
    #[inline]
    fn kvv(&self, il: usize) -> u64 {
        let s = self.kv[il].as_ref().unwrap();
        let cap = if self.hp.swa[il] { crate::engine::RING } else { self.dctx };
        s.addr + (cap * KV_POS) as u64
    }

    /// The guarded conv rewind (spec_ctl[3]): prepended to every speculative pass of the spec'ed sequence so a
    /// partially accepted verify batch is rolled back before the next conv read.
    pub fn rewind(&self, c: &Card, rec: &mut Rec, g: &Gpu) -> Result<()> {
        let p = g.pipe("conv_rewind", &[])?;
        let push = Push::new().p(c.conv.addr).p(self.conv_hist.addr).p(self.ctl.addr).u(crate::engine::CONV_C as u32).u(c.nres as u32);
        rec.dispatch(g, &p, &push, ((3 * crate::engine::CONV_C * c.nres).div_ceil(256) as u32, 48, 1));
        Ok(())
    }

    /// A command buffer holding only the guarded conv rewind (for the flush on detach).
    pub fn record_rewind(&self, c: &Card, rec: &mut Rec) -> Result<()> {
        self.rewind(c, rec, &c.g)
    }

    /// Context-KV injection for the rows of the just-recorded pass (taps already captured): per draft layer the
    /// tap mix + k_ctx/v_ctx GEMMs + norm/rope/quantize write-out; `frnn` also refreshes f_rnn from ctl.frow.
    pub fn inject(&self, k: &K, rec: &mut Rec, frnn: bool) -> Result<()> {
        let c = k.c;
        let g = &c.g;
        if self.hp.two_dsd {
            // 2DSD (L-006 6B): ctx row = rmsnorm(fc(concat of the 5 raw taps), hidden_norm), then per layer the
            // layer's own k_proj/v_proj + k_norm + rope -> the layer's q8_0 KV plane (no f_rnn, no per-layer mix).
            let pm = g.pipe("dspark_mix", &[2])?;
            let push = Push::new()
                .p(self.taps.addr).p(0).p(self.tapcat.as_ref().unwrap().addr).p(k.tick).p(self.ctl.addr)
                .u(NMAX as u32).u(D as u32).f(0.).f(0.).f(0.).f(0.).f(self.hp.eps);
            rec.dispatch(g, &pm, &push, (k.n as u32, 1, 1));
            k.mmv(rec, self.w("fc.weight"), self.tapcat.as_ref().unwrap().addr, self.xn_ctx.addr, false)?;
            k.rmsnorm(rec, self.xn_ctx.addr, self.xn_ctx.addr, Some(self.w("hidden_norm.weight")), D)?;
            for il in 0..self.hp.n_layer {
                k.mmv(rec, self.blk(il, "attn_k.weight"), self.xn_ctx.addr, self.kc.addr, false)?;
                k.mmv(rec, self.blk(il, "attn_v.weight"), self.xn_ctx.addr, self.vc.addr, false)?;
                let dcap = if self.hp.swa[il] { crate::engine::RING } else { self.dctx };
                let pk = g.pipe("dspark_nrq", &[0])?;
                let push = Push::new()
                    .p(self.kc.addr).p(self.blk(il, "attn_k_norm.weight").addr).p(self.kvk(il))
                    .p(k.tick).p(self.ctl.addr).u(self.hp.swa[il] as u32).u(crate::engine::RING as u32).u(1024).u(dcap as u32).f(self.hp.eps);
                rec.dispatch(g, &pk, &push, (k.n as u32, 8, 1));
                let pv = g.pipe("dspark_nrq", &[1])?;
                let push = Push::new().p(self.vc.addr).p(self.vc.addr).p(self.kvv(il)).p(k.tick).p(self.ctl.addr).u(self.hp.swa[il] as u32).u(crate::engine::RING as u32).u(1024).u(dcap as u32).f(self.hp.eps);
                rec.dispatch(g, &pv, &push, (k.n as u32, 8, 1));
            }
            return Ok(());
        }
        for il in 0..3 {
            let f = self.fuse[il];
            let pm = g.pipe("dspark_mix", &[0])?;
            let push = Push::new()
                .p(self.taps.addr)
                .p(self.blk(il, "dflare_norm.weight").addr)
                .p(self.xn_ctx.addr)
                .p(k.tick)
                .p(self.ctl.addr)
                .u(NMAX as u32)
                .u(D as u32)
                .f(f[0])
                .f(f[1])
                .f(f[2])
                .f(f[3])
                .f(self.hp.eps);
            rec.dispatch(g, &pm, &push, (k.n as u32, 1, 1));
            k.mmv(rec, self.blk(il, "attn_k_ctx.weight"), self.xn_ctx.addr, self.kc.addr, false)?;
            k.mmv(rec, self.blk(il, "attn_v_ctx.weight"), self.xn_ctx.addr, self.vc.addr, false)?;
            let dcap = if self.hp.swa[il] { crate::engine::RING } else { self.dctx };
            let pk = g.pipe("dspark_nrq", &[0])?;
            let push = Push::new()
                .p(self.kc.addr)
                .p(self.blk(il, "attn_k_ctx_norm.weight").addr)
                .p(self.kvk(il))
                .p(k.tick)
                .p(self.ctl.addr)
                .u(self.hp.swa[il] as u32)
                .u(crate::engine::RING as u32)
                .u(1024)
                .u(dcap as u32)
                .f(self.hp.eps);
            rec.dispatch(g, &pk, &push, (k.n as u32, 8, 1));
            let pv = g.pipe("dspark_nrq", &[1])?;
            let push = Push::new().p(self.vc.addr).p(self.vc.addr).p(self.kvv(il)).p(k.tick).p(self.ctl.addr).u(self.hp.swa[il] as u32).u(crate::engine::RING as u32).u(1024).u(dcap as u32).f(self.hp.eps);
            rec.dispatch(g, &pv, &push, (k.n as u32, 8, 1));
        }
        if frnn {
            let f = self.fuse[3];
            let pm = g.pipe("dspark_mix", &[1])?;
            let push = Push::new()
                .p(self.taps.addr)
                .p(self.w("dspark_norm.weight").addr)
                .p(self.frnn.addr)
                .p(k.tick)
                .p(self.ctl.addr)
                .u(NMAX as u32)
                .u(D as u32)
                .f(f[0])
                .f(f[1])
                .f(f[2])
                .f(f[3])
                .f(self.hp.eps);
            rec.dispatch(g, &pm, &push, (1, 1, 1));
        }
        Ok(())
    }

    /// Record one full draft round: block forward over 8 rows + the W-step Markov chain; the W draft tokens land
    /// in the `dids` readback slice (row i = draft for position pos0+i+1). All dynamic values (anchor, pos0,
    /// f_rnn row, chunk counts, rewind) come from spec_ctl / the ticks, written by the host before the submit.
    pub fn record(&self, c: &Card, hp: &crate::model::Hp, emu: bool, rec: &mut Rec, w: usize, dev: bool) -> Result<()> {
        // temporary stage-split knob (L-006 debug): record only groups [a, b)
        let a: u32 = std::env::var("CHERRY_DRAFT_FROM").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let b: u32 = std::env::var("CHERRY_DRAFT_TO").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
        self.record_range(c, hp, emu, rec, w, a, b, dev)
    }

    /// Record the draft pass; groups: 0 rewind, 1 prep (chain0 / mask / f_rnn mix), 2 layer0 pre-qkv,
    /// 3 layer0 norm-rope + attention, 4 layer0 output + FFN, 5 layers 1..2 + final norm, 6 chain steps, 7 readback copy.
    pub fn record_range(&self, c: &Card, hp: &crate::model::Hp, emu: bool, rec: &mut Rec, w: usize, a: u32, b: u32, dev: bool) -> Result<()> {
        let g = &c.g;
        let k8 = K { emu, c, hp, tick: self.dtick.addr, n: DBLOCK, multi: false, spec: 0, maxkeys: (0, 0), sparse: false, qsa: false, qsa_chain: false, qsa_union: false, arms: 0, runs1: true };
        let ko = K { emu, c, hp, tick: self.otick.addr, n: 1, multi: false, spec: 0, maxkeys: (0, 0), sparse: false, qsa: false, qsa_chain: false, qsa_union: false, arms: 0, runs1: true };
        if dev && a <= 1 && 1 < b {
            // H0: anchor row = gain * rmsnorm(dequant(token_embd[ctl.anchor])) -> cur[0].
            // Written before the chain consumes cur; no host embed_row / scalar rmsnorm round-trip.
            let tab = c.emb_tab.as_ref().expect("handoff needs the pinned embedding table");
            let hp0 = g.pipe("dspark_handoff", &[0])?;
            let push = Push::new()
                .p(tab.addr).p(self.cur.addr).p(c.w.globals["token_embd_norm.weight"].addr)
                .p(0).p(self.dids_dev.addr).p(self.ctl.addr).p(0).p(0).p(self.dtick.addr)
                .u(self.hp.vocab_used as u32).u(c.emb_row_bytes as u32).u(self.dctx as u32)
                .f(self.hp.eps);
            assert_eq!(push.0.len(), 88, "dspark_handoff H0 push layout");
            rec.dispatch(g, &hp0, &push, (1, 1, 1));
        }
        if a <= 0 && 0 < b {
            self.rewind(c, rec, g)?;
        }
        if a <= 1 && 1 < b {
            // prep: state = 0, prev (dids_dev row 0) = anchor; mask rows 1..7; f_rnn mix (frow from ctl; stock only)
            self.chain(rec, g, 0, 0)?;
            self.chain(rec, g, 4, 0)?;
            if !self.hp.two_dsd {
                let f = self.fuse[3];
                let pm = g.pipe("dspark_mix", &[1])?;
                let push = Push::new().p(self.taps.addr).p(self.w("dspark_norm.weight").addr).p(self.frnn.addr).p(self.dtick.addr).p(self.ctl.addr).u(NMAX as u32).u(D as u32).f(f[0]).f(f[1]).f(f[2]).f(f[3]).f(self.hp.eps);
                rec.dispatch(g, &pm, &push, (1, 1, 1));
            }
        }
        for il in 0..self.hp.n_layer {
            let last = il + 1 == self.hp.n_layer;
            if a <= 2 && 2 < b {
                k8.rmsnorm(rec, self.cur.addr, self.xn.addr, Some(self.blk(il, "attn_norm")), D)?;
                k8.mmv(rec, self.blk(il, "attn_q.weight"), self.xn.addr, self.q.addr, false)?;
                k8.mmv(rec, self.blk(il, "attn_k.weight"), self.xn.addr, self.k.addr, false)?;
                k8.mmv(rec, self.blk(il, "attn_v.weight"), self.xn.addr, self.v.addr, false)?;
            }
            if a <= 3 && 3 < b {
                let pn = g.pipe("dspark_nr", &[])?;
                let push = Push::new().p(self.q.addr).p(self.blk(il, "attn_q_norm.weight").addr).p(self.ctl.addr).u(3072).f(self.hp.eps);
                rec.dispatch(g, &pn, &push, (DBLOCK as u32, 24, 1));
                let push = Push::new().p(self.k.addr).p(self.blk(il, "attn_k_norm.weight").addr).p(self.ctl.addr).u(1024).f(self.hp.eps);
                rec.dispatch(g, &pn, &push, (DBLOCK as u32, 8, 1));
                let pa = g.pipe("dspark_attn", &[crate::engine::dspark_f16s()])?;
                let scale = 1.0f32 / (128.0f32).sqrt();
                let push = Push::new().p(self.q.addr).p(self.kvk(il)).p(self.kvv(il)).p(self.k.addr).p(self.v.addr).p(self.part.addr).p(self.ctl.addr).u(self.hp.swa[il] as u32).u(self.hp.swa[il] as u32).u(crate::engine::RING as u32).f(scale);
                if self.hp.swa[il] {
                    rec.dispatch_indirect(g, &pa, &push, &self.dtick.sub(48, 12));
                } else {
                    rec.dispatch_indirect(g, &pa, &push, &self.dtick.sub(32, 12));
                }
            }
            if a <= 4 && 4 < b {
                let pb = g.pipe("dspark_merge", &[])?;
                let push = Push::new().p(self.part.addr).p(self.q.addr).p(self.ctl.addr).u(self.hp.swa[il] as u32);
                rec.dispatch(g, &pb, &push, (DBLOCK as u32, 24, 1));
                k8.mmv(rec, self.blk(il, "attn_output.weight"), self.q.addr, self.opre.addr, false)?;
                k8.ew(rec, 1, self.cur.addr, self.opre.addr, self.cur.addr, D, 1.0)?;
                k8.rmsnorm(rec, self.cur.addr, self.xn.addr, Some(self.blk(il, "ffn_norm")), D)?;
                k8.mmv(rec, self.blk(il, "ffn_gate.weight"), self.xn.addr, self.gu.addr, false)?;
                k8.mmv(rec, self.blk(il, "ffn_up.weight"), self.xn.addr, self.gup.addr, false)?;
                let pg = g.pipe("dspark_act", &[])?;
                let push = Push::new().p(self.gu.addr).p(self.gup.addr).p(self.act.addr).u(DFF as u32);
                rec.dispatch(g, &pg, &push, ((DFF / 256) as u32, DBLOCK as u32, 1));
                k8.mmv(rec, self.blk(il, "ffn_down.weight"), self.act.addr, self.xn.addr, false)?;
                k8.ew(rec, 1, self.cur.addr, self.xn.addr, self.cur.addr, D, 1.0)?;
            }
            if last && a <= 5 && 5 < b {
                k8.rmsnorm(rec, self.cur.addr, self.cur.addr, Some(self.w("output_norm.weight")), D)?;
            }
        }
        if a <= 6 && 6 < b && self.hp.two_dsd {
            // vanilla Markov head (2DSD): logits_s = head . hidden[s] + markov_w2 . markov_w1[prev]; prev is the
            // chain's running argmax (dids_dev row s-2, or the anchor written by mode 0 at step 1).
            let vocab = c.w.globals["output.weight"].rows();
            for s in 1..=w {
                self.chain(rec, g, 5, s)?; // emb = markov_w1[prev] -> corr
                ko.mmv(rec, &c.w.globals["output.weight"], self.cur.addr + (s * D * 4) as u64, c.mb[0].logits_dev.addr + ((s - 1) * vocab) as u64 * 4, false)?;
                let pb = g.pipe("dspark_bias", &[])?;
                let push = Push::new().p(c.mb[0].logits_dev.addr + ((s - 1) * vocab) as u64 * 4).p(self.w("markov_w2.weight").addr).p(self.corr.addr).p(0).p(0).p(0).p(self.otick.addr).u(self.hp.vocab_used as u32);
                rec.dispatch(g, &pb, &push, ((self.hp.vocab_used / 256 + 1) as u32, 1, 1));
                let pv = c.bufs.topk_p.addr;
                let pi = pv + (crate::engine::NOUT * crate::engine::TOPK_WGS as usize * TOPK * 4) as u64;
                let p0 = g.pipe("topk", &[0])?;
                let push0 = Push::new().p(c.mb[0].logits_dev.addr + ((s - 1) * vocab) as u64 * 4).p(pv).p(pi).p(0).p(0).p(self.otick.addr).u(self.hp.vocab_used as u32).u(crate::engine::TOPK_WGS);
                rec.dispatch(g, &p0, &push0, (crate::engine::TOPK_WGS, 1, 1));
                let p1 = g.pipe("topk", &[1])?;
                let push1 = Push::new().p(0).p(pv).p(pi).p(self.dids_val.addr + ((s - 1) * TOPK) as u64 * 4).p(self.dids_dev.addr + ((s - 1) * TOPK) as u64 * 4).p(self.otick.addr).u(0).u(crate::engine::TOPK_WGS);
                rec.dispatch(g, &p1, &push1, (1, 1, 1));
            }
        }
        if a <= 6 && 6 < b && !self.hp.two_dsd {
            // chain steps 1..W: prev = dids_dev[s-1]; logits row s-1; ids -> dids_dev[s-1]
            let vocab = c.w.globals["output.weight"].rows();
            for s in 1..=w {
                self.chain(rec, g, 1, s)?;
                ko.mmv(rec, self.w("joint_proj.weight"), self.joint_in.addr, self.joint_out.addr, false)?;
                self.chain(rec, g, 2, s)?;
                ko.mmv(rec, self.w("dspark_hidden_out.weight"), self.latent.addr, self.corr.addr, false)?;
                self.chain(rec, g, 3, s)?;
                ko.mmv(rec, &c.w.globals["output.weight"], self.hcorr.addr + (s * D * 4) as u64, c.mb[0].logits_dev.addr + ((s - 1) * vocab) as u64 * 4, false)?;
                let pv = c.bufs.topk_p.addr;
                let pi = pv + (crate::engine::NOUT * crate::engine::TOPK_WGS as usize * TOPK * 4) as u64;
                let p0 = g.pipe("topk", &[0])?;
                let push0 = Push::new().p(c.mb[0].logits_dev.addr + ((s - 1) * vocab) as u64 * 4).p(pv).p(pi).p(0).p(0).p(self.otick.addr).u(self.hp.vocab_used as u32).u(crate::engine::TOPK_WGS);
                rec.dispatch(g, &p0, &push0, (crate::engine::TOPK_WGS, 1, 1));
                let p1 = g.pipe("topk", &[1])?;
                let push1 = Push::new().p(0).p(pv).p(pi).p(self.dids_val.addr + ((s - 1) * TOPK) as u64 * 4).p(self.dids_dev.addr + ((s - 1) * TOPK) as u64 * 4).p(self.otick.addr).u(0).u(crate::engine::TOPK_WGS);
                rec.dispatch(g, &p1, &push1, (1, 1, 1));
            }
        }
        if a <= 7 && 7 < b {
            rec.copy(g, &self.dids_dev, &self.dids, DBLOCK * TOPK * 4);
        }
        Ok(())
    }


    /// One chain stage (MODE spec const), grid per mode.
    fn chain(&self, rec: &mut Rec, g: &Gpu, mode: u32, step: usize) -> Result<()> {
        let p = g.pipe("dspark_chain", &[mode])?;
        let prev = if step <= 1 { self.dids_dev.addr } else { self.dids_dev.addr + ((step - 2) * TOPK) as u64 * 4 };
        let push = Push::new()
            .p(self.state.addr)
            .p(prev)
            .p(self.w("markov_w1.weight").addr)
            .p(self.cur.addr)
            .p(self.frnn.addr)
            .p(match mode {
                1 => self.joint_in.addr,
                2 => self.joint_out.addr,
                4 => self.w("mask_embd.weight").addr,
                _ => self.joint_in.addr,
            })
            .p(self.latent.addr)
            .p(self.corr.addr)
            .p(self.hcorr.addr)
            .p(self.ctl.addr)
            .p(self.w.get("joint_proj.bias").map_or(self.frnn.addr, |t| t.addr))
            .p(self.w.get("dspark_hidden_out.bias").map_or(self.frnn.addr, |t| t.addr))
            .u(D as u32)
            .u(DRANK as u32)
            .u(step as u32);
        let grid = match mode {
            0 | 1 | 2 | 5 => (1, 1, 1),
            3 => (D.div_ceil(256) as u32, 1, 1),
            _ => (7, D.div_ceil(256) as u32, 1), // mode 4: mask rows 1..7
        };
        rec.dispatch(g, &p, &push, grid);
        Ok(())
    }
}
