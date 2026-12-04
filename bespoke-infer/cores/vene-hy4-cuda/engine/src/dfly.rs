//! The DFly2 drafter (bespoke-infer/cores/vene-hy4-cuda/plans/hy4-core.md P4; vLLM `hy_v4/nvidia/dfly.py`, `dfly_speculator.py`, `dfly_inputs.py`).
//!
//! Five pre-norm layers (gated MLA with sinks and a post-projection norm, a dense SwiGLU FFN), no KV cache of their own:
//! draft layer i attends to target sparse layer `target[i]`'s latent cache at the positions that layer's indexer picked
//! for the source row (the last accepted row), plus the causal query block, whose latents it writes into that cache at
//! the query positions (the verify overwrites them). One round: a query block of 1 + 5 rows at positions anchor ..
//! anchor + 5 (anchor = the source row's position + 1): row 0 the bonus token's embedding fused with the target's final
//! hidden state at the source row, rows 1-5 the mask token. Then per draft k = 1 .. 5: hidden_correction(hidden[k],
//! embed(previous token)) → the target's head.
//!
//! The target's side (model.rs): every token-path window keeps its rows' final hidden states (`hid`) and, for the
//! target layers, their indexer picks (`snap`, `snk`); `src` says which window they belong to.

use crate::dev::A;
use crate::model::{Mat, Model, W};
use anyhow::{ensure, Context, Result};
use bespoke_sdk_weights::gguf::{GgmlType, Gguf};
use std::path::Path;

pub const NQ: usize = 6;

pub(crate) struct DLayer {
    pub(crate) attn_norm: u64,
    pub(crate) ffn_norm: u64,
    pub(crate) q_a_norm: u64,
    pub(crate) kv_a_norm: u64,
    pub(crate) sinks: u64,
    pub(crate) post: u64,
    pub(crate) q_a: Mat,
    pub(crate) q_b: Mat,
    pub(crate) kv_a: Mat,
    pub(crate) gate: Mat,
    pub(crate) wo: Mat,
    pub(crate) k_b: Mat,
    pub(crate) v_b: Mat,
    pub(crate) f_gate: Mat,
    pub(crate) f_up: Mat,
    pub(crate) f_down: Mat,
}

pub struct Dfly {
    pub(crate) layers: Vec<DLayer>,
    /// target layer of each draft layer (its latent cache and indexer picks)
    pub target: Vec<usize>,
    pub mask: u32,
    pub(crate) final_norm: u64,
    pub(crate) enorm: u64,
    pub(crate) hnorm: u64,
    pub(crate) fgate: u64,
    pub(crate) eh: Mat,
    pub(crate) c_hnorm: u64,
    pub(crate) c_enorm: u64,
    pub(crate) c_gate: Mat,
    pub(crate) c_up: Mat,
    pub(crate) c_down: Mat,
    pub(crate) ff: usize,
    /// the target's side: final hidden rows of the last token-path window [W][E]; indexer picks of the target layers
    /// [layers][W][maxk] and their counts [layers][W]
    pub(crate) hid: u64,
    pub(crate) snap: u64,
    pub(crate) snk: u64,
    pub(crate) maxk: usize,
    /// the last token-path window (p0, rows); None after a prompt-path pass or a reset
    pub src: Option<(usize, usize)>,
    /// the round's query block: hidden states [NQ][E] (after the final norm), its anchor
    pub(crate) hb: u64,
    pub(crate) anchor: usize,
    // scratch
    pub(crate) h: u64,
    pub(crate) xn: u64,
    pub(crate) cat: u64,
    pub(crate) tmp: u64,
    pub(crate) emb: u64,
    pub(crate) pos: u64,
    pub(crate) keys: u64,
    pub(crate) nk: u64,
    pub(crate) ldk: usize,
    pub(crate) cv: u64,
    pub(crate) ci: u64,
    pub(crate) top: u64,
}

fn mat(m: &Model, gg: &Gguf, name: &str, k: usize, n: usize) -> Result<Mat> {
    let t = gg.info(name)?;
    ensure!(t.dims[0] == k && t.dims.iter().skip(1).product::<usize>() == n, "{name}: dims {:?}, want {k} x {n}", t.dims);
    ensure!(t.ty == GgmlType::Q8_0, "{name}: {:?}", t.ty);
    let b = gg.bytes(name)?;
    let w = m.dev.alloc(b.len())?;
    m.dev.htod(w, b)?;
    Ok(Mat { w, ty: t.ty, k, n, row_bytes: t.row_bytes() })
}
fn f32v(m: &Model, gg: &Gguf, name: &str, n: usize) -> Result<u64> {
    let t = gg.info(name)?;
    ensure!(t.ty == GgmlType::F32 && t.elements() == n, "{name}: {:?} {:?}, want F32 x {n}", t.ty, t.dims);
    let b = gg.bytes(name)?;
    let p = m.dev.alloc(b.len())?;
    m.dev.htod(p, b)?;
    Ok(p)
}

impl Dfly {
    pub fn load(m: &Model, path: &Path) -> Result<Dfly> {
        let gg = Gguf::open(&[path.to_path_buf()]).with_context(|| format!("DFly GGUF {}", path.display()))?;
        let g = &m.g;
        let (e, h, km, vm, kl, nope) = (g.n_embd, 32usize, g.k_mla, g.v_mla, g.kv_lora, g.nope());
        let nl = gg.meta_u64("hy_v4_dfly.block_count").context("block_count")? as usize;
        let target: Vec<usize> = match gg.meta.get("hy_v4_dfly.target_layers") {
            Some(bespoke_sdk_weights::gguf::Meta::Arr(v)) => v.iter().map(|x| x.as_u64().unwrap_or(0) as usize).collect(),
            _ => anyhow::bail!("hy_v4_dfly.target_layers missing"),
        };
        ensure!(target.len() == nl, "{} target layers for {nl} draft layers", target.len());
        for &tl in &target {
            ensure!(tl < g.n_layer && !g.swa[tl] && g.indexer[tl] && g.heads[tl] == h, "DFly target layer {tl} is not a 32-head sparse layer");
        }
        let mask = gg.meta_u64("hy_v4_dfly.mask_token_id").context("mask_token_id")? as u32;
        let ff = gg.info("dfly.0.ffn_gate.weight")?.dims[1];
        let mut layers = Vec::with_capacity(nl);
        for i in 0..nl {
            let p = format!("dfly.{i}.");
            let mm = |n: &str, k, nn| mat(m, &gg, &format!("{p}{n}"), k, nn);
            let fv = |n: &str, nn| f32v(m, &gg, &format!("{p}{n}"), nn);
            layers.push(DLayer {
                attn_norm: fv("attn_norm.weight", e)?,
                ffn_norm: fv("ffn_norm.weight", e)?,
                q_a_norm: fv("attn_q_a_norm.weight", g.q_lora)?,
                kv_a_norm: fv("attn_kv_a_norm.weight", kl)?,
                sinks: fv("attn_sinks.weight", h)?,
                post: fv("post_attention_norm.weight", e)?,
                q_a: mm("attn_q_a.weight", e, g.q_lora)?,
                q_b: mm("attn_q_b.weight", g.q_lora, h * km)?,
                kv_a: mm("attn_kv_a_mqa.weight", e, g.kv_row())?,
                gate: mm("attn_gate.weight", e, h * vm)?,
                wo: mm("attn_output.weight", h * vm, e)?,
                k_b: mm("attn_k_b.weight", nope, kl * h)?,
                v_b: mm("attn_v_b.weight", kl, vm * h)?,
                f_gate: mm("ffn_gate.weight", e, ff)?,
                f_up: mm("ffn_up.weight", e, ff)?,
                f_down: mm("ffn_down.weight", ff, e)?,
            });
        }
        let f = |n: usize| m.dev.alloc_zeroed(n * 4);
        let maxk = g.ix_top_k + g.ix_kpool;
        let ldk = (maxk + NQ).div_ceil(16) * 16;
        let gparts = 64usize;
        let d = Dfly {
            target,
            mask,
            final_norm: f32v(m, &gg, "dfly.final_norm.weight", e)?,
            enorm: f32v(m, &gg, "dfly.fusion.enorm.weight", e)?,
            hnorm: f32v(m, &gg, "dfly.fusion.hnorm.weight", e)?,
            fgate: f32v(m, &gg, "dfly.fusion.gate.weight", e)?,
            eh: mat(m, &gg, "dfly.fusion.eh_proj.weight", 2 * e, e)?,
            c_hnorm: f32v(m, &gg, "dfly.corr.hidden_norm.weight", e)?,
            c_enorm: f32v(m, &gg, "dfly.corr.embed_norm.weight", e)?,
            c_gate: mat(m, &gg, "dfly.corr.gate.weight", 2 * e, e)?,
            c_up: mat(m, &gg, "dfly.corr.up.weight", 2 * e, e)?,
            c_down: mat(m, &gg, "dfly.corr.down.weight", e, e)?,
            ff,
            hid: f(W * e)?,
            snap: f(nl * W * maxk)?,
            snk: f(nl * W)?,
            maxk,
            src: None,
            hb: f(NQ * e)?,
            anchor: 0,
            h: f(NQ * e)?,
            xn: f(NQ * e)?,
            cat: f(NQ * 2 * e)?,
            tmp: f(NQ * e.max(2 * ff))?,
            emb: f(NQ * e)?,
            pos: f(NQ)?,
            keys: f(NQ * ldk)?,
            nk: f(NQ)?,
            ldk,
            cv: f(gparts * 32)?,
            ci: f(gparts * 32)?,
            top: f(64)?,
            layers,
        };
        eprintln!("hy4: DFly2 drafter: {nl} layers -> target layers {:?}, FFN {ff}, mask token {mask}", d.target);
        Ok(d)
    }
}

impl Model {
    /// The target's side of a token-path window of t rows: the final hidden rows (s.hcur, after the head's norm) and,
    /// at each DFly target layer, its indexer picks (called from attention()).
    pub(crate) fn dfly_keep_keys(&self, il: usize, t: usize) -> Result<()> {
        let Some(df) = self.dfly.as_ref() else { return Ok(()) };
        let Some(i) = df.target.iter().position(|&x| x == il) else { return Ok(()) };
        let mk = df.maxk;
        let n = t * mk;
        self.dev.launch("hy_copy_u32", ((n as u32).div_ceil(256).min(1024), 1, 1), 256, 0, &[A::P(self.s.keys), A::P(df.snap + (i * W * mk * 4) as u64), A::L(n as i64)])?;
        self.dev.launch("hy_copy_u32", (1, 1, 1), 256, 0, &[A::P(self.s.knk), A::P(df.snk + (i * W * 4) as u64), A::L(t as i64)])
    }
    pub(crate) fn dfly_keep_hidden(&self, t: usize) -> Result<()> {
        let Some(df) = self.dfly.as_ref() else { return Ok(()) };
        let n = t * self.g.n_embd;
        self.dev.launch("hy_copy_u32", ((n as u32).div_ceil(256).min(1024), 1, 1), 256, 0, &[A::P(self.s.hcur), A::P(df.hid), A::L(n as i64)])
    }

    fn embed_rows(&self, ids: &[u32], dst: u64) -> Result<()> {
        let e = self.g.n_embd;
        let mut xs = vec![0f32; ids.len() * e];
        for (r, &id) in ids.iter().enumerate() {
            let row = &self.tok_embd[id as usize * self.tok_row..(id as usize + 1) * self.tok_row];
            for b in 0..e / 32 {
                let blk = &row[b * 34..b * 34 + 34];
                let dd = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                for j in 0..32 {
                    xs[r * e + b * 32 + j] = dd * blk[2 + j] as i8 as f32;
                }
            }
        }
        self.dev.htod(dst, &xs)
    }

    /// Whether a round can start now: the last pass was a token-path window holding the sequence's last row.
    pub fn dfly_ready(&self) -> bool {
        match (self.dfly.as_ref(), self.tokens.len()) {
            (Some(df), n) if n > 0 => matches!(df.src, Some((p0, t)) if n - 1 >= p0 && n - 1 < p0 + t),
            _ => false,
        }
    }

    /// The round's query block for `bonus` (the token to be fed next, at position tokens.len()): its hidden states
    /// into df.hb. Requires dfly_ready().
    pub fn dfly_block(&mut self, bonus: u32) -> Result<()> {
        ensure!(self.dfly_ready(), "DFly: no source row");
        let g = self.g.clone();
        let (e, h, km, kl, r, kr, vm) = (g.n_embd, 32usize, g.k_mla, g.kv_lora, g.rope, g.kv_row(), g.v_mla);
        let nope = g.nope();
        let n = self.tokens.len();
        let anchor = n;
        ensure!(anchor + NQ <= self.max_ctx, "DFly: query block past the context");
        let (p0, _) = self.dfly.as_ref().unwrap().src.unwrap();
        let srow = n - 1 - p0;
        let mut ids = vec![bonus];
        ids.extend(std::iter::repeat_n(self.dfly.as_ref().unwrap().mask, NQ - 1));
        let df = self.dfly.as_ref().unwrap();
        self.dev.bind()?;
        self.embed_rows(&ids, df.h)?;
        let posv: Vec<i32> = (0..NQ).map(|i| (anchor + i) as i32).collect();
        self.dev.htod(df.pos, &posv)?;
        let d = &self.dev;
        let s = &self.s;
        // fusion (row 0): h0 += gate * eh_proj([enorm(e0), hnorm(hidden[srow])])
        self.rmsnorm(df.h, e, 1, e, df.enorm, g.eps, df.cat, 2 * e)?;
        self.rmsnorm(df.hid + (srow * e * 4) as u64, e, 1, e, df.hnorm, g.eps, df.cat + (e * 4) as u64, 2 * e)?;
        self.mm(&df.eh, df.cat, 2 * e, 1, df.tmp, e, 1.0)?;
        d.launch("hy_mul_add", ((e as u32).div_ceil(256), 1, 1), 256, 0, &[A::P(df.h), A::P(df.tmp), A::P(df.fgate), A::I(e as i32), A::L(e as i64)])?;
        let t = NQ;
        let scale = 1.0 / (km as f32).sqrt();
        let kc = 32usize;
        let nchunk = (df.maxk + NQ).div_ceil(kc);
        for (i, l) in df.layers.iter().enumerate() {
            let tl = &self.layers[df.target[i]];
            self.rmsnorm(df.h, e, t, e, l.attn_norm, g.eps, df.xn, e)?;
            self.mm(&l.q_a, df.xn, e, t, s.qa, g.q_lora, 1.0)?;
            self.mm(&l.kv_a, df.xn, e, t, s.kvr, kr, 1.0)?;
            self.mm(&l.gate, df.xn, e, t, s.g, h * vm, 1.0)?;
            self.rmsnorm(s.qa, g.q_lora, t, g.q_lora, l.q_a_norm, g.eps, s.qr, g.q_lora)?;
            self.mm(&l.q_b, s.qr, g.q_lora, t, s.q, h * km, 1.0)?;
            // the query block's latents into the target layer's cache at anchor ..
            d.launch(
                "hy_kv_store_q8",
                (t as u32, 1, 1),
                256,
                0,
                &[A::P(s.kvr), A::I(kl as i32), A::I(r as i32), A::P(l.kv_a_norm), A::F(g.eps), A::P(df.pos), A::F(tl.base), A::P(tl.kv), A::I(tl.ring as i32), A::I(self.kv_rb as i32)],
            )?;
            d.launch(
                "hy_rope",
                (((h * r / 2) as u32).div_ceil(256), t as u32, 1),
                256,
                0,
                &[A::P(s.q), A::I(h as i32), A::L(km as i64), A::L((h * km) as i64), A::I(nope as i32), A::I(r as i32), A::P(df.pos), A::F(tl.base)],
            )?;
            self.mm_heads(&l.k_b, h, kl, s.q, h * km, km, t, s.qcat, h * kr, kr)?;
            self.ew("hy_copy_cols", t * h * r, &[A::P(s.q + (nope * 4) as u64), A::L(km as i64), A::P(s.qcat + (kl * 4) as u64), A::L(kr as i64), A::I(r as i32), A::L((t * h * r) as i64)])?;
            d.launch(
                "hy_dfly_keys",
                (t as u32, 1, 1),
                256,
                0,
                &[A::P(df.snap + (i * W * df.maxk * 4) as u64), A::I(df.maxk as i32), A::P(df.snk + (i * W * 4) as u64), A::I(srow as i32), A::I(anchor as i32), A::P(df.keys), A::I(df.ldk as i32), A::P(df.nk)],
            )?;
            d.launch(
                "hy_attn",
                (nchunk as u32, (h as u32).div_ceil(8), t as u32),
                256,
                0,
                &[A::P(s.qcat), A::I(h as i32), A::P(tl.kv), A::I(0), A::P(df.keys), A::I(df.ldk as i32), A::P(0), A::P(df.nk), A::F(scale), A::I(nchunk as i32), A::I(kc as i32), A::P(s.ws), A::I(self.kv_rb as i32)],
            )?;
            d.launch("hy_attn_combine", (h as u32, t as u32, 1), 512, 0, &[A::I(h as i32), A::I(nchunk as i32), A::I(kc as i32), A::P(df.nk), A::P(l.sinks), A::P(s.ws), A::P(s.o)])?;
            self.mm_heads(&l.v_b, h, vm, s.o, h * kl, kl, t, s.ob, h * vm, vm)?;
            self.ew("hy_sigmoid_mul", t * h * vm, &[A::P(s.ob), A::P(s.g), A::L((t * h * vm) as i64)])?;
            self.mm(&l.wo, s.ob, h * vm, t, s.y, e, 1.0)?;
            self.rmsnorm(s.y, e, t, e, l.post, g.eps, s.y, e)?;
            self.ew("hy_add", t * e, &[A::P(df.h), A::P(s.y), A::L((t * e) as i64)])?;
            // dense SwiGLU FFN
            self.rmsnorm(df.h, e, t, e, l.ffn_norm, g.eps, df.xn, e)?;
            let ff = df.ff;
            self.mm(&l.f_gate, df.xn, e, t, s.gu, ff, 1.0)?;
            self.mm(&l.f_up, df.xn, e, t, s.gu + (t * ff * 4) as u64, ff, 1.0)?;
            self.ew("hy_swiglu", t * ff, &[A::P(s.gu), A::P(s.gu + (t * ff * 4) as u64), A::L(ff as i64), A::I(ff as i32), A::P(s.hd), A::L(ff as i64), A::L((t * ff) as i64)])?;
            self.mm(&l.f_down, s.hd, ff, t, s.y, e, 1.0)?;
            self.ew("hy_add", t * e, &[A::P(df.h), A::P(s.y), A::L((t * e) as i64)])?;
        }
        self.rmsnorm(df.h, e, t, e, df.final_norm, g.eps, df.hb, e)?;
        self.dfly.as_mut().unwrap().anchor = anchor;
        Ok(())
    }

    /// Draft k (1 ..= 5) of the round: hidden_correction(hb[k], embed(prev)) → the target head → top-32 (id, logit),
    /// descending.
    pub fn dfly_row(&mut self, k: usize, prev: u32) -> Result<Vec<(u32, f32)>> {
        ensure!((1..NQ).contains(&k), "DFly draft {k}");
        let g = self.g.clone();
        let e = g.n_embd;
        let df = self.dfly.as_ref().unwrap();
        let d = &self.dev;
        d.bind()?;
        self.embed_rows(&[prev], df.emb)?;
        let hk = df.hb + (k * e * 4) as u64;
        self.rmsnorm(hk, e, 1, e, df.c_hnorm, g.eps, df.cat, 2 * e)?;
        self.rmsnorm(df.emb, e, 1, e, df.c_enorm, g.eps, df.cat + (e * 4) as u64, 2 * e)?;
        self.mm(&df.c_gate, df.cat, 2 * e, 1, df.tmp, e, 1.0)?;
        self.mm(&df.c_up, df.cat, 2 * e, 1, df.tmp + (e * 4) as u64, e, 1.0)?;
        self.ew("hy_swiglu", e, &[A::P(df.tmp), A::P(df.tmp + (e * 4) as u64), A::L(e as i64), A::I(e as i32), A::P(df.xn), A::L(e as i64), A::L(e as i64)])?;
        self.mm(&df.c_down, df.xn, e, 1, df.emb, e, 1.0)?;
        self.ew("hy_add", e, &[A::P(df.emb), A::P(hk), A::L(e as i64)])?;
        let out = &self.out;
        self.mm(out, df.emb, e, 1, self.s.logits, g.n_vocab, 1.0)?;
        let gp = 64u32;
        d.launch("hy_top32_part", (gp, 1, 1), 256, 0, &[A::P(self.s.logits), A::I(g.n_vocab as i32), A::P(df.cv), A::P(df.ci)])?;
        d.launch("hy_top32_merge", (1, 1, 1), 1024, 0, &[A::P(df.cv), A::P(df.ci), A::I((gp * 32) as i32), A::P(df.top)])?;
        let v: Vec<i32> = d.dtoh(df.top, 64)?;
        Ok((0..32).map(|j| (v[j] as u32, f32::from_bits(v[32 + j] as u32))).collect())
    }
}
