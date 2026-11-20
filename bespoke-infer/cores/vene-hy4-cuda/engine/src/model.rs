//! The Hy4-Flash model on one GPU: weights (dense in VRAM, routed experts in a pinned host store with a VRAM-resident
//! subset), caches, and the forward pass over a window of tokens (docs/plans/hy4-core.md P1).
//!
//! Token path (a window of T <= W rows at consecutive positions): every GEMV over int8 activations (gguf.cu's gq
//! kernels, Maya's numerics); F32 weights (router, indexer) by an f32 GEMV. The prompt is fed through the same windows
//! (P1: correctness first; the GEMM prompt path is P1.5).

use crate::dev::{Dev, Pinned, A};
use crate::engram::EngramReader;
use crate::geo::Geo;
use anyhow::{bail, ensure, Context, Result};
use bespoke_sdk_weights::gguf::{GgmlType, Gguf};
use rayon::prelude::*;
use std::path::PathBuf;

/// The token path's widest window (gq_gemv takes up to 8 rows).
pub const W: usize = 8;

#[derive(Clone, Copy, Debug)]
pub struct Mat {
    pub w: u64,
    pub ty: GgmlType,
    /// inputs (row length) and outputs (rows)
    pub k: usize,
    pub n: usize,
    pub row_bytes: usize,
}

fn suffix(ty: GgmlType) -> Result<&'static str> {
    Ok(match ty {
        GgmlType::Q8_0 => "q8_0",
        GgmlType::IQ3_XXS => "iq3_xxs",
        GgmlType::IQ4_XS => "iq4_xs",
        t => bail!("no Hy4 kernels for {t:?}"),
    })
}

struct Layer {
    il: usize,
    h: usize,
    swa: bool,
    ix: bool,
    dense: bool,
    base: f32,
    eg: Option<usize>,
    attn_norm: u64,
    ffn_norm: u64,
    post_attn: u64,
    post_ffn: u64,
    q_a_norm: u64,
    kv_a_norm: u64,
    sinks: u64,
    q_a: Mat,
    q_b: Mat,
    kv_a: Mat,
    k_b: Mat,
    v_b: Mat,
    wo: Mat,
    gate: Mat,
    hca: [u64; 3],
    hcf: [u64; 3],
    // indexer
    ix_q_b: Option<Mat>,
    ix_k: Option<Mat>,
    ix_val: Option<Mat>,
    ix_gate: Option<Mat>,
    ix_proj: Option<Mat>,
    ix_k_norm: u64,
    ix_ape: u64,
    ix_pnorm: u64,
    // Engram
    eg_kv: Option<Mat>,
    eg_kv_b: u64,
    eg_gate: u64,
    eg_lookup: u64,
    eg_gamma: u64,
    eg_hcs: u64,
    // FFN
    ffn_gate: Option<Mat>,
    ffn_up: Option<Mat>,
    ffn_down: Option<Mat>,
    router: Option<Mat>,
    router_b: u64,
    rdown: Option<Mat>,
    rup: Option<Mat>,
    sh_gate: Option<Mat>,
    sh_up: Option<Mat>,
    sh_down: Option<Mat>,
    // routed experts: blob = [gate rows | up rows (gate_bytes on) | down rows (down_off on)]
    tg: GgmlType,
    td: GgmlType,
    g_row: usize,
    d_row: usize,
    gate_bytes: usize,
    down_off: usize,
    blob: usize,
    host_off: usize,
    slot: u64,
    vram: u64,
    n_res: usize,
    // caches
    kv: u64,
    ring: usize,
    ivg: u64,
    pooled: u64,
}

/// Activation scratch (device addresses).
struct Scratch {
    x: u64,
    post: u64,
    part: u64,
    xa: u64,
    qa: u64,
    qr: u64,
    q: u64,
    qcat: u64,
    kvr: u64,
    o: u64,
    ob: u64,
    g: u64,
    y: u64,
    y2: u64,
    xf: u64,
    gu: u64,
    hd: u64,
    rl: u64,
    ids: u64,
    rw: u64,
    lat: u64,
    latout: u64,
    hbuf: u64,
    yd: u64,
    xq: u64,
    xd: u64,
    ue: u64,
    uq: u64,
    un: u64,
    addr: u64,
    nu: u64,
    rec_u: u64,
    ws: u64,
    pos: u64,
    lo: u64,
    nk: u64,
    keys: u64,
    knk: u64,
    iq: u64,
    ik: u64,
    ivt: u64,
    wt: u64,
    score: u64,
    eg_rows: u64,
    eg_valid: u64,
    eg_r: u64,
    eg_kvo: u64,
    hcur: u64,
    logits: u64,
}

pub struct Options {
    pub gguf: Vec<PathBuf>,
    pub max_ctx: usize,
    /// a routing profile (u32 [layers][experts]): the most routed experts are kept in VRAM
    pub profile: Option<PathBuf>,
    /// VRAM to leave free after loading (bytes)
    pub reserve: usize,
    /// cap on resident experts per layer (None: as many as fit)
    pub max_res: Option<usize>,
}

pub struct Model {
    pub dev: Dev,
    pub g: Geo,
    layers: Vec<Layer>,
    s: Scratch,
    tok_embd: Vec<u8>,
    tok_row: usize,
    out: Mat,
    out_norm: u64,
    out_hc: [u64; 3],
    store: Pinned,
    engram: EngramReader,
    eg_host: Pinned,
    pub max_ctx: usize,
    ix_ring: usize,
    swa_ring: usize,
    npool_ld: usize,
    kv_rb: usize,
    /// the sequence so far (Engram's n-grams look back two tokens)
    pub tokens: Vec<u32>,
    pub stats: Stats,
}

#[derive(Default, Debug, Clone)]
pub struct Stats {
    pub experts_res: usize,
    pub experts_all: usize,
    pub vram_free_mb: usize,
}

fn mat(dev: &Dev, gg: &Gguf, name: &str, k: usize, n: usize) -> Result<Mat> {
    let t = gg.info(name)?;
    ensure!(t.dims[0] == k && t.dims.iter().skip(1).product::<usize>() == n, "{name}: dims {:?}, want {k} x {n}", t.dims);
    let b = gg.bytes(name)?;
    let w = dev.alloc(b.len())?;
    dev.htod(w, b)?;
    Ok(Mat { w, ty: t.ty, k, n, row_bytes: t.row_bytes() })
}
fn f32v(dev: &Dev, gg: &Gguf, name: &str, n: usize) -> Result<u64> {
    let t = gg.info(name)?;
    ensure!(t.ty == GgmlType::F32 && t.elements() == n, "{name}: {:?} {:?}, want F32 x {n}", t.ty, t.dims);
    let b = gg.bytes(name)?;
    let p = dev.alloc(b.len())?;
    dev.htod(p, b)?;
    Ok(p)
}

fn al256(b: usize) -> usize {
    b.div_ceil(256) * 256
}

impl Model {
    pub fn load(o: &Options) -> Result<Model> {
        let t0 = std::time::Instant::now();
        let gg = Gguf::open(&o.gguf)?;
        let mut g = Geo::from_gguf(&gg)?;
        let dev = Dev::new(0)?;
        let e = g.n_embd;
        let hc = g.hc;
        // the Engram table (shard 2): its file and offset
        let tab = gg.info("per_layer_token_embd.weight")?.clone();
        ensure!(tab.dims[0] == g.engram.dim, "Engram table rows of {} (want {})", tab.dims[0], g.engram.dim);
        g.engram.rows = tab.dims[1] as u64;
        let engram = EngramReader::open(&gg.paths[tab.shard], tab.offset as u64, g.engram.dim)?;
        // the token embedding stays on the host (a row per token)
        let te = gg.info("token_embd.weight")?;
        ensure!(te.ty == GgmlType::Q8_0, "token_embd: {:?}", te.ty);
        let tok_row = te.row_bytes();
        let tok_embd = gg.bytes("token_embd.weight")?.to_vec();
        let out = mat(&dev, &gg, "output.weight", e, g.n_vocab)?;
        let out_norm = f32v(&dev, &gg, "output_norm.weight", e)?;
        let out_hc = [
            f32v(&dev, &gg, "output_hc_fn.weight", hc * hc * e)?,
            f32v(&dev, &gg, "output_hc_base.weight", hc)?,
            f32v(&dev, &gg, "output_hc_scale.weight", 1)?,
        ];
        let max_ctx = o.max_ctx;
        let kv_rb = g.kv_q8_bytes();
        let ix_ring = 16384usize;
        let swa_ring = 16384usize;
        let npool_ld = max_ctx / g.ix_kpool + 1;
        // pinned expert store: every routed expert's blob, layer after layer
        let mut layers = Vec::with_capacity(g.n_layer);
        let mut host_total = 0usize;
        for il in 0..g.n_layer {
            let p = format!("blk.{il}.");
            let h = g.heads[il];
            let swa = g.swa[il];
            let ix = !swa && g.indexer[il];
            ensure!(swa || ix, "layer {il}: full attention without an indexer");
            let dense = il < g.n_dense_lead;
            let (km, vm, nope) = (g.k_mla, g.v_mla, g.nope());
            let m = |n: &str, k, nn| mat(&dev, &gg, &format!("{p}{n}"), k, nn);
            let fv = |n: &str, nn| f32v(&dev, &gg, &format!("{p}{n}"), nn);
            let eg = g.engram.module_of(il);
            let mut l = Layer {
                il,
                h,
                swa,
                ix,
                dense,
                base: if swa { g.rope_base_swa } else { g.rope_base },
                eg,
                attn_norm: fv("attn_norm.weight", e)?,
                ffn_norm: fv("ffn_norm.weight", e)?,
                post_attn: fv("post_attention_norm.weight", e)?,
                post_ffn: fv("post_ffw_norm.weight", e)?,
                q_a_norm: fv("attn_q_a_norm.weight", g.q_lora)?,
                kv_a_norm: fv("attn_kv_a_norm.weight", g.kv_lora)?,
                sinks: fv("attn_sinks.weight", h)?,
                q_a: m("attn_q_a.weight", e, g.q_lora)?,
                q_b: m("attn_q_b.weight", g.q_lora, h * km)?,
                kv_a: m("attn_kv_a_mqa.weight", e, g.kv_row())?,
                k_b: m("attn_k_b.weight", nope, g.kv_lora * h)?,
                v_b: m("attn_v_b.weight", g.kv_lora, vm * h)?,
                wo: m("attn_output.weight", h * vm, e)?,
                gate: m("attn_gate.weight", e, h * vm)?,
                hca: [fv("hc_attn_fn.weight", 2 * hc * hc * e)?, fv("hc_attn_base.weight", 2 * hc)?, fv("hc_attn_scale.weight", 2)?],
                hcf: [fv("hc_ffn_fn.weight", 2 * hc * hc * e)?, fv("hc_ffn_base.weight", 2 * hc)?, fv("hc_ffn_scale.weight", 2)?],
                ix_q_b: None,
                ix_k: None,
                ix_val: None,
                ix_gate: None,
                ix_proj: None,
                ix_k_norm: 0,
                ix_ape: 0,
                ix_pnorm: 0,
                eg_kv: None,
                eg_kv_b: 0,
                eg_gate: 0,
                eg_lookup: 0,
                eg_gamma: 0,
                eg_hcs: 0,
                ffn_gate: None,
                ffn_up: None,
                ffn_down: None,
                router: None,
                router_b: 0,
                rdown: None,
                rup: None,
                sh_gate: None,
                sh_up: None,
                sh_down: None,
                tg: GgmlType::F32,
                td: GgmlType::F32,
                g_row: 0,
                d_row: 0,
                gate_bytes: 0,
                down_off: 0,
                blob: 0,
                host_off: 0,
                slot: 0,
                vram: 0,
                n_res: 0,
                kv: 0,
                ring: 0,
                ivg: 0,
                pooled: 0,
            };
            if ix {
                let (d, ih) = (g.ix_dim, g.ix_heads);
                l.ix_q_b = Some(m("indexer.attn_q_b.weight", g.q_lora, ih * d)?);
                l.ix_k = Some(m("indexer.attn_k.weight", e, d)?);
                l.ix_val = Some(m("indexer_compressor_value.weight", d, d)?);
                l.ix_gate = Some(m("indexer_compressor_gate.weight", d, d)?);
                l.ix_proj = Some(m("indexer.proj.weight", e, ih)?);
                l.ix_k_norm = fv("indexer.k_norm.weight", d)?;
                l.ix_ape = fv("indexer_compressor_ape.weight", d * g.ix_kpool)?;
                l.ix_pnorm = fv("indexer_compressor_norm.weight", d)?;
            }
            if eg.is_some() {
                let cols = g.engram.cols() * g.engram.dim;
                l.eg_kv = Some(m("engram_kv.weight", cols, e * (hc + 1))?);
                l.eg_kv_b = fv("engram_kv_b.weight", e * (hc + 1))?;
                l.eg_gate = fv("engram_gate.weight", e * hc)?;
                l.eg_lookup = fv("engram_lookup_norm.weight", cols)?;
                l.eg_gamma = fv("engram_pre_gamma.weight", e)?;
                l.eg_hcs = fv("engram_hc_scale.weight", e * hc)?;
            }
            if dense {
                l.ffn_gate = Some(m("ffn_gate.weight", e, g.n_ff)?);
                l.ffn_up = Some(m("ffn_up.weight", e, g.n_ff)?);
                l.ffn_down = Some(m("ffn_down.weight", g.n_ff, e)?);
            } else {
                let (lat, ff) = (g.n_lat, g.n_ff_exp);
                l.router = Some(m("ffn_gate_inp.weight", e, g.n_expert)?);
                l.router_b = fv("exp_probs_b.bias", g.n_expert)?;
                l.rdown = Some(m("ffn_routed_down.weight", e, lat)?);
                l.rup = Some(m("ffn_routed_up.weight", lat, e)?);
                l.sh_gate = Some(m("ffn_gate_shexp.weight", e, ff)?);
                l.sh_up = Some(m("ffn_up_shexp.weight", e, ff)?);
                l.sh_down = Some(m("ffn_down_shexp.weight", ff, e)?);
                let tg = gg.info(&format!("{p}ffn_gate_exps.weight"))?;
                let tu = gg.info(&format!("{p}ffn_up_exps.weight"))?;
                let td = gg.info(&format!("{p}ffn_down_exps.weight"))?;
                ensure!(tg.ty == tu.ty, "layer {il}: gate {:?} / up {:?}", tg.ty, tu.ty);
                ensure!(tg.dims == vec![lat, ff, g.n_expert] && td.dims == vec![ff, lat, g.n_expert], "layer {il}: expert dims");
                suffix(tg.ty)?;
                suffix(td.ty)?;
                l.tg = tg.ty;
                l.td = td.ty;
                l.g_row = tg.row_bytes();
                l.d_row = td.row_bytes();
                l.gate_bytes = al256(l.g_row * ff);
                l.down_off = 2 * l.gate_bytes;
                l.blob = al256(l.down_off + l.d_row * lat);
                l.host_off = host_total;
                host_total += l.blob * g.n_expert;
            }
            // caches
            if swa {
                l.ring = swa_ring;
                l.kv = dev.alloc_zeroed(swa_ring * kv_rb)?;
            } else {
                l.ring = 0;
                l.kv = dev.alloc_zeroed(max_ctx * kv_rb)?;
                l.ivg = dev.alloc_zeroed(ix_ring * 2 * g.ix_dim * 2)?;
                l.pooled = dev.alloc_zeroed((max_ctx / g.ix_kpool + 1) * g.ix_dim * 2)?;
            }
            layers.push(l);
        }
        eprintln!("hy4: dense weights and caches loaded in {:.1} s; expert store {:.1} GB", t0.elapsed().as_secs_f64(), host_total as f64 / 1e9);
        // the expert store: page-locked, zero-copy readable by the kernels
        let store = Pinned::new(host_total).context("pinned expert store")?;
        {
            let t1 = std::time::Instant::now();
            let base = store.ptr as usize;
            let jobs: Vec<(usize, usize, usize)> =
                layers.iter().filter(|l| !l.dense).flat_map(|l| (0..g.n_expert).map(move |x| (l.il, x, 0))).collect();
            let lay: Vec<(usize, usize, usize, usize, usize)> = layers.iter().map(|l| (l.host_off, l.blob, l.gate_bytes, l.down_off, l.il)).collect();
            jobs.par_iter().try_for_each(|&(il, x, _)| -> Result<()> {
                let (off, blob, gb, doff, _) = lay[il];
                let dst = (base + off + x * blob) as *mut u8;
                let p = format!("blk.{il}.");
                let gs = gg.expert_bytes(&format!("{p}ffn_gate_exps.weight"), x)?;
                let us = gg.expert_bytes(&format!("{p}ffn_up_exps.weight"), x)?;
                let ds = gg.expert_bytes(&format!("{p}ffn_down_exps.weight"), x)?;
                unsafe {
                    std::ptr::copy_nonoverlapping(gs.as_ptr(), dst, gs.len());
                    std::ptr::copy_nonoverlapping(us.as_ptr(), dst.add(gb), us.len());
                    std::ptr::copy_nonoverlapping(ds.as_ptr(), dst.add(doff), ds.len());
                }
                Ok(())
            })?;
            eprintln!("hy4: expert store filled in {:.1} s", t1.elapsed().as_secs_f64());
        }
        // scratch
        let s = Self::scratch(&dev, &g, max_ctx, npool_ld)?;
        let cols = g.engram.cols() * g.engram.dim;
        let eg_host = Pinned::new(g.engram.layers.len() * W * cols + W * 4)?;
        let mut m = Model {
            dev,
            g,
            layers,
            s,
            tok_embd,
            tok_row,
            out,
            out_norm,
            out_hc,
            store,
            engram,
            eg_host,
            max_ctx,
            ix_ring,
            swa_ring,
            npool_ld,
            kv_rb,
            tokens: vec![],
            stats: Stats::default(),
        };
        m.place_experts(o)?;
        eprintln!("hy4: loaded in {:.1} s ({} of {} routed experts in VRAM, {} MB free)", t0.elapsed().as_secs_f64(), m.stats.experts_res, m.stats.experts_all, m.stats.vram_free_mb);
        Ok(m)
    }

    fn scratch(dev: &Dev, g: &Geo, max_ctx: usize, npool_ld: usize) -> Result<Scratch> {
        let (e, hc, w) = (g.n_embd, g.hc, W);
        let hmax = *g.heads.iter().max().unwrap();
        let hv = hmax * g.v_mla;
        let nq = w * g.n_used;
        let maxk = g.ix_top_k + g.ix_kpool;
        let kc = 32usize;
        let nchunk = maxk.div_ceil(kc);
        let f = |n: usize| dev.alloc_zeroed(n * 4);
        let xq_ints = (w * hv.max(g.n_ff)).max(hmax * w * g.kv_lora).max(nq * g.n_ff_exp) / 4 + 64;
        let _ = max_ctx;
        Ok(Scratch {
            x: f(w * hc * e)?,
            post: f(w * hc)?,
            part: f(w * 24 * 17)?,
            xa: f(w * e)?,
            qa: f(w * g.q_lora)?,
            qr: f(w * g.q_lora)?,
            q: f(w * hmax * g.k_mla)?,
            qcat: f(w * hmax * g.kv_row())?,
            kvr: f(w * g.kv_row())?,
            o: f(w * hmax * g.kv_lora)?,
            ob: f(w * hv)?,
            g: f(w * hv)?,
            y: f(w * e)?,
            y2: f(w * e)?,
            xf: f(w * e)?,
            gu: f(2 * w * g.n_ff)?,
            hd: f(w * g.n_ff)?,
            rl: f(w * g.n_expert)?,
            ids: f(nq)?,
            rw: f(nq)?,
            lat: f(w * g.n_lat)?,
            latout: f(w * g.n_lat)?,
            hbuf: f(nq * g.n_ff_exp)?,
            yd: f(nq * g.n_lat)?,
            xq: f(xq_ints)?,
            xd: f(xq_ints / 8 + 64)?,
            ue: f(nq)?,
            uq: f(nq * 8)?,
            un: f(nq)?,
            addr: dev.alloc_zeroed(nq * 8)?,
            nu: f(4)?,
            rec_u: {
                let p = dev.alloc(nq * 4)?;
                dev.memset(p, 0xff, nq * 4)?;
                p
            },
            ws: f(w * hmax * nchunk * 514)?,
            pos: f(w)?,
            lo: f(w)?,
            nk: f(w)?,
            keys: f(w * maxk)?,
            knk: f(w)?,
            iq: f(w * g.ix_heads * g.ix_dim)?,
            ik: f(w * g.ix_dim)?,
            ivt: f(w * 2 * g.ix_dim)?,
            wt: f(w * g.ix_heads)?,
            score: f(w * npool_ld)?,
            eg_rows: dev.alloc_zeroed(g.engram.layers.len() * w * g.engram.cols() * g.engram.dim)?,
            eg_valid: f(w)?,
            eg_r: f(w * g.engram.cols() * g.engram.dim)?,
            eg_kvo: f(w * (hc + 1) * e)?,
            hcur: f(w * e)?,
            logits: f(w * g.n_vocab)?,
        })
    }

    /// Choose and upload the VRAM-resident experts: the most routed by the profile (else the lowest ids), as many per
    /// layer as fit in the free VRAM less the reserve, split evenly over the MoE layers.
    fn place_experts(&mut self, o: &Options) -> Result<()> {
        let g = &self.g;
        let prof: Option<Vec<u32>> = match &o.profile {
            Some(p) => {
                let b = std::fs::read(p).with_context(|| format!("{}", p.display()))?;
                Some(b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
            }
            None => None,
        };
        let (free, _) = self.dev.mem_info()?;
        let budget = free.saturating_sub(o.reserve);
        let moe: Vec<usize> = (0..g.n_layer).filter(|&i| !self.layers[i].dense).collect();
        let per_set: usize = moe.iter().map(|&i| self.layers[i].blob).sum();
        let mut n = (budget / per_set).min(g.n_expert);
        if let Some(c) = o.max_res {
            n = n.min(c);
        }
        let ne = g.n_expert;
        for &il in &moe {
            let mut order: Vec<usize> = (0..ne).collect();
            if let Some(pc) = &prof {
                if pc.len() >= (il + 1) * ne {
                    let c = &pc[il * ne..(il + 1) * ne];
                    order.sort_by(|&a, &b| c[b].cmp(&c[a]).then(a.cmp(&b)));
                }
            }
            let mut res: Vec<usize> = order[..n].to_vec();
            res.sort();
            let mut slot = vec![-1i32; ne];
            for (s, &x) in res.iter().enumerate() {
                slot[x] = s as i32;
            }
            let l = &mut self.layers[il];
            l.n_res = n;
            l.slot = self.dev.alloc(ne * 4)?;
            self.dev.htod(l.slot, &slot)?;
            l.vram = self.dev.alloc(n.max(1) * l.blob)?;
            for (s, &x) in res.iter().enumerate() {
                let src = unsafe { self.store.ptr.add(l.host_off + x * l.blob) };
                self.dev.htod_pinned(l.vram + (s * l.blob) as u64, src, l.blob)?;
            }
        }
        self.dev.sync()?;
        self.stats.experts_res = n * moe.len();
        self.stats.experts_all = ne * moe.len();
        self.stats.vram_free_mb = self.dev.mem_info()?.0 >> 20;
        Ok(())
    }

    // ------------------------------------------------------------------------------------------ launch helpers
    fn mm(&self, m: &Mat, x: u64, ldx: usize, t: usize, y: u64, ldy: usize, alpha: f32) -> Result<()> {
        let d = &self.dev;
        match m.ty {
            GgmlType::F32 => {
                if m.n >= 128 && m.k % 128 == 0 && ldx % 4 == 0 {
                    d.launch(
                        "hy_gemv_f32",
                        ((m.n as u32).div_ceil(8), (t as u32).div_ceil(8), 1),
                        256,
                        0,
                        &[A::P(m.w), A::L(m.k as i64), A::I(m.k as i32), A::I(m.n as i32), A::P(x), A::L(ldx as i64), A::I(t as i32), A::P(y), A::L(ldy as i64), A::F(alpha)],
                    )
                } else {
                    d.launch(
                        "hy_gemv_rows_f32",
                        (m.n as u32, t as u32, 1),
                        256,
                        0,
                        &[A::P(m.w), A::L(m.k as i64), A::I(m.k as i32), A::P(x), A::L(ldx as i64), A::P(y), A::L(ldy as i64), A::F(alpha)],
                    )
                }
            }
            ty => {
                ensure!(t <= 8, "a GEMV of {t} rows (8 at most)");
                ensure!(alpha == 1.0, "alpha on a quantized GEMV");
                self.quant(x, ldx, t, m.k)?;
                let l = if m.k >= 2048 { 16u32 } else { 8 };
                d.launch(
                    &format!("gq_gemv_{}", suffix(ty)?),
                    ((m.n as u32).div_ceil(256 / l), 1, 1),
                    256,
                    0,
                    &[A::P(m.w), A::L(m.row_bytes as i64), A::I(m.k as i32), A::I(m.n as i32), A::P(self.s.xq), A::P(self.s.xd), A::P(y), A::L(ldy as i64), A::I(t as i32)],
                )
            }
        }
    }
    /// int8 rows of x (t rows of k, ldx apart) into xq / xd
    fn quant(&self, x: u64, ldx: usize, t: usize, k: usize) -> Result<()> {
        let blocks = (t * k / 32) as u32;
        if ldx == k {
            self.dev.launch("gq_quant", (blocks.div_ceil(8), 1, 1), 256, 0, &[A::P(x), A::I(k as i32), A::I(t as i32), A::P(self.s.xq), A::P(self.s.xd)])
        } else {
            self.dev.launch(
                "hy_quant_heads",
                (blocks.div_ceil(8), 1, 1),
                256,
                0,
                &[A::P(x), A::L(ldx as i64), A::L(0), A::I(t as i32), A::I(1), A::I(k as i32), A::P(self.s.xq), A::P(self.s.xd)],
            )
        }
    }
    /// per-head GEMV of a 3D Q8_0 weight [h][n][k]: x row (h, t) at t ldt + h ldh; y[t ldyt + h ldyh + n]
    #[allow(clippy::too_many_arguments)]
    fn mm_heads(&self, m: &Mat, h: usize, n: usize, x: u64, ldt: usize, ldh: usize, t: usize, y: u64, ldyt: usize, ldyh: usize) -> Result<()> {
        ensure!(m.ty == GgmlType::Q8_0, "per-head weights in {:?}", m.ty);
        let k = m.k;
        let blocks = (t * h * k / 32) as u32;
        self.dev.launch(
            "hy_quant_heads",
            (blocks.div_ceil(8), 1, 1),
            256,
            0,
            &[A::P(x), A::L(ldt as i64), A::L(ldh as i64), A::I(t as i32), A::I(h as i32), A::I(k as i32), A::P(self.s.xq), A::P(self.s.xd)],
        )?;
        self.dev.launch(
            "hy_heads_q8",
            ((n as u32).div_ceil(32), h as u32, 1),
            256,
            0,
            &[A::P(m.w), A::L(m.row_bytes as i64), A::I(k as i32), A::I(n as i32), A::P(self.s.xq), A::P(self.s.xd), A::I(t as i32), A::P(y), A::L(ldyt as i64), A::L(ldyh as i64)],
        )
    }
    fn rmsnorm(&self, x: u64, ldx: usize, rows: usize, n: usize, w: u64, eps: f32, y: u64, ldy: usize) -> Result<()> {
        self.dev.launch("hy_rmsnorm", (rows as u32, 1, 1), 256, 0, &[A::P(x), A::L(ldx as i64), A::I(n as i32), A::P(w), A::F(eps), A::P(y), A::L(ldy as i64)])
    }
    fn hc_pre(&self, t: usize, hcw: &[u64; 3], norm: u64, cur: u64) -> Result<()> {
        let (e, hc, g) = (self.g.n_embd, self.g.hc, &self.g);
        self.dev.launch("hy_hc_part", (24, t as u32, 1), 256, 0, &[A::P(self.s.x), A::I((hc * e) as i32), A::I((2 * hc) as i32), A::P(hcw[0]), A::P(self.s.part)])?;
        self.dev.launch(
            "hy_hc_fin",
            (t as u32, 1, 1),
            512,
            0,
            &[A::P(self.s.x), A::I(hc as i32), A::I(e as i32), A::I(0), A::P(self.s.part), A::P(hcw[2]), A::P(hcw[1]), A::F(g.eps), A::F(g.hc_eps), A::F(g.hc_mag), A::P(cur), A::P(self.s.post), A::P(norm), A::F(g.eps)],
        )
    }
    fn hc_post(&self, t: usize, w: u64) -> Result<()> {
        let (e, hc) = (self.g.n_embd, self.g.hc);
        self.dev.launch("hy_hc_post_norm", (12, t as u32, 1), 256, 0, &[A::P(self.s.x), A::I(hc as i32), A::I(e as i32), A::P(self.s.y), A::P(self.s.post), A::P(w), A::F(self.g.eps)])
    }
    fn ew(&self, name: &str, n: usize, args: &[A]) -> Result<()> {
        self.dev.launch(name, ((n as u32).div_ceil(256), 1, 1), 256, 0, args)
    }

    // ------------------------------------------------------------------------------------------ forward
    /// Run `ids` at positions `p0 ..` (the caches hold every position before p0) and return the logits of the last
    /// `want` rows (want <= ids.len()). Windows of W rows.
    pub fn forward(&mut self, ids: &[u32], p0: usize, want: usize) -> Result<Vec<f32>> {
        ensure!(p0 + ids.len() <= self.max_ctx, "context {} past the maximum {}", p0 + ids.len(), self.max_ctx);
        ensure!(p0 <= self.tokens.len(), "position {p0} past the sequence ({})", self.tokens.len());
        self.tokens.truncate(p0);
        self.tokens.extend_from_slice(ids);
        let mut out = Vec::with_capacity(want * self.g.n_vocab);
        let n = ids.len();
        let mut i = 0;
        while i < n {
            let t = (n - i).min(W);
            // the rows of this window among the wanted ones
            let first_want = n - want;
            let w0 = first_want.max(i);
            let wn = (i + t).saturating_sub(w0);
            self.window(p0 + i, t, wn)?;
            if wn > 0 {
                let v: Vec<f32> = self.dev.dtoh(self.s.logits + ((t - wn) * self.g.n_vocab * 4) as u64, wn * self.g.n_vocab)?;
                out.extend_from_slice(&v);
            }
            i += t;
        }
        Ok(out)
    }

    /// The window of t tokens at positions p0 .. p0 + t - 1 (self.tokens holds them); logits of its last `want` rows into
    /// s.logits rows t - want ..
    fn window(&mut self, p0: usize, t: usize, want: usize) -> Result<()> {
        let g = self.g.clone();
        let (e, hc) = (g.n_embd, g.hc);
        let d = &self.dev;
        d.bind()?;
        // embeddings (host rows) into every stream
        {
            let mut x = vec![0f32; t * e];
            for r in 0..t {
                let id = self.tokens[p0 + r] as usize;
                ensure!(id < g.n_vocab, "token {id} outside the vocabulary");
                let row = &self.tok_embd[id * self.tok_row..(id + 1) * self.tok_row];
                for b in 0..e / 32 {
                    let blk = &row[b * 34..b * 34 + 34];
                    let dd = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                    for j in 0..32 {
                        x[r * e + b * 32 + j] = dd * blk[2 + j] as i8 as f32;
                    }
                }
            }
            let mut xs = vec![0f32; t * hc * e];
            for r in 0..t {
                for s in 0..hc {
                    xs[(r * hc + s) * e..(r * hc + s + 1) * e].copy_from_slice(&x[r * e..(r + 1) * e]);
                }
            }
            d.htod(self.s.x, &xs)?;
        }
        // positions
        let pos: Vec<i32> = (0..t).map(|r| (p0 + r) as i32).collect();
        let lo: Vec<i32> = pos.iter().map(|&p| (p - g.n_swa as i32 + 1).max(0)).collect();
        let nk: Vec<i32> = pos.iter().zip(&lo).map(|(&p, &l)| p - l + 1).collect();
        d.htod(self.s.pos, &pos)?;
        d.htod(self.s.lo, &lo)?;
        d.htod(self.s.nk, &nk)?;
        // Engram rows of every module (the host reads the table; the device gets [module][t][cols][dim] + valid)
        let cols = g.engram.cols();
        let dim = g.engram.dim;
        let nmod = g.engram.layers.len();
        {
            let mut reqs: Vec<(usize, u64)> = Vec::with_capacity(nmod * t * cols);
            let mut valid = vec![0f32; t];
            let mut rows = vec![0u64; cols];
            for m in 0..nmod {
                for r in 0..t {
                    let ok = g.engram.rows_of(m, &self.tokens, p0 + r, &mut rows);
                    if m == 0 {
                        valid[r] = if ok { 1.0 } else { 0.0 };
                    }
                    for (c, &row) in rows.iter().enumerate() {
                        reqs.push((((m * W + r) * cols + c) * dim, row));
                    }
                }
            }
            let host = self.eg_host.slice_mut();
            self.engram.read_rows(&reqs, host)?;
            for m in 0..nmod {
                d.htod_pinned(self.s.eg_rows + (m * W * cols * dim) as u64, unsafe { self.eg_host.ptr.add(m * W * cols * dim) }, t * cols * dim)?;
            }
            d.htod(self.s.eg_valid, &valid)?;
        }
        for il in 0..g.n_layer {
            if let Some(m) = self.layers[il].eg {
                self.engram_layer(il, m, t)?;
            }
            self.attention(il, p0, t)?;
            self.ffn(il, t)?;
        }
        // the head
        if want > 0 {
            let s = &self.s;
            d.launch("hy_hc_part", (24, t as u32, 1), 256, 0, &[A::P(s.x), A::I((hc * e) as i32), A::I(hc as i32), A::P(self.out_hc[0]), A::P(s.part)])?;
            d.launch(
                "hy_hc_fin",
                (t as u32, 1, 1),
                512,
                0,
                &[A::P(s.x), A::I(hc as i32), A::I(e as i32), A::I(1), A::P(s.part), A::P(self.out_hc[2]), A::P(self.out_hc[1]), A::F(g.eps), A::F(g.hc_eps), A::F(1.0), A::P(s.hcur), A::P(0), A::P(0), A::F(0.0)],
            )?;
            self.rmsnorm(s.hcur, e, t, e, self.out_norm, g.eps, s.hcur, e)?;
            let r0 = t - want;
            let out = self.out;
            self.mm(&out, s.hcur + (r0 * e * 4) as u64, e, want, s.logits + (r0 * g.n_vocab * 4) as u64, g.n_vocab, 1.0)?;
        }
        d.sync()
    }

    fn engram_layer(&self, il: usize, m: usize, t: usize) -> Result<()> {
        let (g, s, l) = (&self.g, &self.s, &self.layers[il]);
        let (cols, dim, e, hc) = (g.engram.cols(), g.engram.dim, g.n_embd, g.hc);
        let eps = 1.1920929e-07f32;
        self.dev.launch(
            "hy_engram_rows",
            (cols as u32, t as u32, 1),
            dim.div_ceil(32) as u32 * 32,
            0,
            &[A::P(s.eg_rows + (m * W * cols * dim) as u64), A::P(s.eg_valid), A::I(cols as i32), A::I(dim as i32), A::P(l.eg_lookup), A::F(eps), A::P(s.eg_r)],
        )?;
        let kv = l.eg_kv.unwrap();
        self.mm(&kv, s.eg_r, cols * dim, t, s.eg_kvo, (hc + 1) * e, 1.0)?;
        self.dev.launch(
            "hy_engram_mix",
            (t as u32, 1, 1),
            512,
            0,
            &[A::P(s.x), A::P(s.eg_kvo), A::P(l.eg_kv_b), A::I(hc as i32), A::I(e as i32), A::P(l.eg_gate), A::P(l.eg_gamma), A::P(l.eg_hcs), A::P(s.eg_valid), A::F(eps)],
        )
    }

    fn attention(&self, il: usize, p0: usize, t: usize) -> Result<()> {
        let (g, s, l, d) = (&self.g, &self.s, &self.layers[il], &self.dev);
        let (e, h, km, kl, r, kr, vm) = (g.n_embd, l.h, g.k_mla, g.kv_lora, g.rope, g.kv_row(), g.v_mla);
        let nope = g.nope();
        self.hc_pre(t, &l.hca, l.attn_norm, s.xa)?;
        self.mm(&l.q_a, s.xa, e, t, s.qa, g.q_lora, 1.0)?;
        self.mm(&l.kv_a, s.xa, e, t, s.kvr, kr, 1.0)?;
        self.mm(&l.gate, s.xa, e, t, s.g, h * vm, 1.0)?;
        if l.ix {
            self.mm(l.ix_k.as_ref().unwrap(), s.xa, e, t, s.ik, g.ix_dim, 1.0)?;
        }
        self.rmsnorm(s.qa, g.q_lora, t, g.q_lora, l.q_a_norm, g.eps, s.qr, g.q_lora)?;
        self.mm(&l.q_b, s.qr, g.q_lora, t, s.q, h * km, 1.0)?;
        d.launch(
            "hy_kv_store_q8",
            (t as u32, 1, 1),
            256,
            0,
            &[A::P(s.kvr), A::I(kl as i32), A::I(r as i32), A::P(l.kv_a_norm), A::F(g.eps), A::P(s.pos), A::F(l.base), A::P(l.kv), A::I(l.ring as i32), A::I(self.kv_rb as i32)],
        )?;
        // q_pe roped in place; q_nope into the latent space per head (k_b); both side by side in qcat [t][h][576]
        d.launch(
            "hy_rope",
            (((h * r / 2) as u32).div_ceil(256), t as u32, 1),
            256,
            0,
            &[A::P(s.q), A::I(h as i32), A::L(km as i64), A::L((h * km) as i64), A::I(nope as i32), A::I(r as i32), A::P(s.pos), A::F(l.base)],
        )?;
        self.mm_heads(&l.k_b, h, kl, s.q, h * km, km, t, s.qcat, h * kr, kr)?;
        self.ew("hy_copy_cols", t * h * r, &[A::P(s.q + (nope * 4) as u64), A::L(km as i64), A::P(s.qcat + (kl * 4) as u64), A::L(kr as i64), A::I(r as i32), A::L((t * h * r) as i64)])?;
        let scale = 1.0 / (km as f32).sqrt();
        let maxk = g.ix_top_k + g.ix_kpool;
        let kc = 32usize;
        if l.ix {
            let (dd, ih, kp) = (g.ix_dim, g.ix_heads, g.ix_kpool);
            self.mm(l.ix_q_b.as_ref().unwrap(), s.qr, g.q_lora, t, s.iq, ih * dd, 1.0)?;
            d.launch(
                "hy_rope",
                (((ih * r / 2) as u32).div_ceil(256), t as u32, 1),
                256,
                0,
                &[A::P(s.iq), A::I(ih as i32), A::L(dd as i64), A::L((ih * dd) as i64), A::I((dd - r) as i32), A::I(r as i32), A::P(s.pos), A::F(l.base)],
            )?;
            self.rmsnorm(s.ik, dd, t, dd, l.ix_k_norm, g.eps, s.ik, dd)?;
            self.mm(l.ix_val.as_ref().unwrap(), s.ik, dd, t, s.ivt, 2 * dd, 1.0)?;
            self.mm(l.ix_gate.as_ref().unwrap(), s.ik, dd, t, s.ivt + (dd * 4) as u64, 2 * dd, 1.0)?;
            d.launch("hy_store_rows_h", (1, t as u32, 1), 256, 0, &[A::P(s.ivt), A::I((2 * dd) as i32), A::P(l.ivg), A::I(self.ix_ring as i32), A::P(s.pos)])?;
            let last = p0 + t - 1;
            let (g0, g1) = (p0 / kp, (last + 1) / kp);
            if g1 > g0 {
                d.launch(
                    "hy_ix_pool",
                    ((g1 - g0) as u32, 1, 1),
                    dd as u32,
                    0,
                    &[A::P(l.ivg), A::I(self.ix_ring as i32), A::I(g0 as i32), A::I(kp as i32), A::I(dd as i32), A::P(l.ix_ape), A::P(l.ix_pnorm), A::F(g.eps), A::I(r as i32), A::F(l.base), A::P(l.pooled)],
                )?;
            }
            self.mm(l.ix_proj.as_ref().unwrap(), s.xa, e, t, s.wt, ih, 1.0 / ((dd * ih) as f32).sqrt())?;
            let n_pool = last / kp;
            let top = g.ix_top_k / kp - 1;
            if n_pool > 0 {
                d.launch(
                    "hy_ix_score",
                    ((n_pool as u32).div_ceil(256), t as u32, 1),
                    256,
                    ((ih * dd + ih) * 4) as u32,
                    &[A::P(s.iq), A::P(s.wt), A::I(ih as i32), A::I(dd as i32), A::P(l.pooled), A::P(s.pos), A::I(kp as i32), A::I(n_pool as i32), A::P(s.score), A::L(self.npool_ld as i64)],
                )?;
            }
            d.launch(
                "hy_ix_select",
                (t as u32, 1, 1),
                1024,
                0,
                &[A::P(s.score), A::L(self.npool_ld as i64), A::P(s.pos), A::I(kp as i32), A::I(top as i32), A::P(s.keys), A::I(maxk as i32), A::P(s.knk)],
            )?;
            let nchunk = maxk.div_ceil(kc);
            d.launch(
                "hy_attn",
                (nchunk as u32, (h as u32).div_ceil(8), t as u32),
                256,
                0,
                &[A::P(s.qcat), A::I(h as i32), A::P(l.kv), A::I(0), A::P(s.keys), A::I(maxk as i32), A::P(0), A::P(s.knk), A::F(scale), A::I(nchunk as i32), A::I(kc as i32), A::P(s.ws), A::I(self.kv_rb as i32)],
            )?;
            d.launch("hy_attn_combine", (h as u32, t as u32, 1), 512, 0, &[A::I(h as i32), A::I(nchunk as i32), A::I(kc as i32), A::P(s.knk), A::P(l.sinks), A::P(s.ws), A::P(s.o)])?;
        } else {
            let nchunk = g.n_swa.div_ceil(kc);
            d.launch(
                "hy_attn",
                (nchunk as u32, (h as u32).div_ceil(8), t as u32),
                256,
                0,
                &[A::P(s.qcat), A::I(h as i32), A::P(l.kv), A::I(l.ring as i32), A::P(0), A::I(0), A::P(s.lo), A::P(s.nk), A::F(scale), A::I(nchunk as i32), A::I(kc as i32), A::P(s.ws), A::I(self.kv_rb as i32)],
            )?;
            d.launch("hy_attn_combine", (h as u32, t as u32, 1), 512, 0, &[A::I(h as i32), A::I(nchunk as i32), A::I(kc as i32), A::P(s.nk), A::P(l.sinks), A::P(s.ws), A::P(s.o)])?;
        }
        self.mm_heads(&l.v_b, h, vm, s.o, h * kl, kl, t, s.ob, h * vm, vm)?;
        self.ew("hy_sigmoid_mul", t * h * vm, &[A::P(s.ob), A::P(s.g), A::L((t * h * vm) as i64)])?;
        self.mm(&l.wo, s.ob, h * vm, t, s.y, e, 1.0)?;
        self.hc_post(t, l.post_attn)
    }

    fn ffn(&self, il: usize, t: usize) -> Result<()> {
        let (g, s, l, d) = (&self.g, &self.s, &self.layers[il], &self.dev);
        let e = g.n_embd;
        self.hc_pre(t, &l.hcf, l.ffn_norm, s.xf)?;
        if l.dense {
            let ff = g.n_ff;
            self.mm(l.ffn_gate.as_ref().unwrap(), s.xf, e, t, s.gu, ff, 1.0)?;
            self.mm(l.ffn_up.as_ref().unwrap(), s.xf, e, t, s.gu + (t * ff * 4) as u64, ff, 1.0)?;
            self.ew("hy_swiglu", t * ff, &[A::P(s.gu), A::P(s.gu + (t * ff * 4) as u64), A::L(ff as i64), A::I(ff as i32), A::P(s.hd), A::L(ff as i64), A::L((t * ff) as i64)])?;
            self.mm(l.ffn_down.as_ref().unwrap(), s.hd, ff, t, s.y, e, 1.0)?;
        } else {
            let (lat, ff, nu, ne) = (g.n_lat, g.n_ff_exp, g.n_used, g.n_expert);
            self.mm(l.router.as_ref().unwrap(), s.xf, e, t, s.rl, ne, 1.0)?;
            d.launch(
                "hy_router",
                (t as u32, 1, 1),
                512,
                0,
                &[A::P(s.rl), A::I(ne as i32), A::P(l.router_b), A::I(nu as i32), A::I(g.w_norm as i32), A::F(g.w_scale), A::P(s.ids), A::P(s.rw)],
            )?;
            self.mm(l.rdown.as_ref().unwrap(), s.xf, e, t, s.lat, lat, 1.0)?;
            // routed experts: plan (unique experts, their blobs), gate / up (+ clamp), down, weighted sum
            let nq = t * nu;
            d.memset(s.un, 0, nq * 4)?;
            d.launch(
                "hy_plan",
                (1, 1, 1),
                128,
                0,
                &[A::P(s.ids), A::I(nq as i32), A::P(l.slot), A::P(l.vram), A::P(self.store.dev + l.host_off as u64), A::L(l.blob as i64), A::P(s.ue), A::P(s.uq), A::P(s.un), A::P(s.addr), A::P(s.nu)],
            )?;
            self.quant(s.lat, lat, t, lat)?;
            let mq = match t {
                1 => 1,
                2 => 2,
                3 | 4 => 4,
                _ => 8,
            };
            let lim = g.limit[il];
            d.launch(
                &format!("hy_moe_gu_{}_{mq}", suffix(l.tg)?),
                ((ff as u32).div_ceil(32), nq as u32, 1),
                256,
                0,
                &[A::P(s.xq), A::P(s.xd), A::P(s.uq), A::P(s.un), A::P(s.addr), A::I(nu as i32), A::L(l.gate_bytes as i64), A::L(l.g_row as i64), A::I(lat as i32), A::I(ff as i32), A::F(lim), A::P(s.hbuf)],
            )?;
            self.quant(s.hbuf, ff, nq, ff)?;
            d.launch(
                &format!("gq_moe_dn_{}_{mq}", suffix(l.td)?),
                ((lat as u32).div_ceil(32), nq as u32, 1),
                256,
                0,
                &[A::P(s.xq), A::P(s.xd), A::P(s.uq), A::P(s.un), A::P(s.addr), A::L(l.down_off as i64), A::L(l.d_row as i64), A::I(ff as i32), A::I(lat as i32), A::P(s.yd), A::P(s.rec_u), A::I(2)],
            )?;
            d.launch("hy_moe_sum", ((lat as u32).div_ceil(256), t as u32, 1), 256, 0, &[A::P(s.yd), A::I(nu as i32), A::I(lat as i32), A::P(s.rw), A::P(s.latout)])?;
            self.mm(l.rup.as_ref().unwrap(), s.latout, lat, t, s.y, e, 1.0)?;
            // the shared expert
            self.mm(l.sh_gate.as_ref().unwrap(), s.xf, e, t, s.gu, ff, 1.0)?;
            self.mm(l.sh_up.as_ref().unwrap(), s.xf, e, t, s.gu + (t * ff * 4) as u64, ff, 1.0)?;
            self.ew("hy_swiglu", t * ff, &[A::P(s.gu), A::P(s.gu + (t * ff * 4) as u64), A::L(ff as i64), A::I(ff as i32), A::P(s.hd), A::L(ff as i64), A::L((t * ff) as i64)])?;
            self.mm(l.sh_down.as_ref().unwrap(), s.hd, ff, t, s.y2, e, 1.0)?;
            self.ew("hy_add", t * e, &[A::P(s.y), A::P(s.y2), A::L((t * e) as i64)])?;
        }
        self.hc_post(t, l.post_ffn)
    }
}
