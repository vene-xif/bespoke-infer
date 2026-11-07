//! Decode engine for `qwen3_5_moe_text` (Sage A1.5 / Qwen3.6-35B-A3B) on one RDNA2 GPU (cherry's RX 6900 XT).
//!
//! One command buffer per token, all dispatches separated by compute barriers. Weights: every non-expert tensor in
//! VRAM (ReBAR-mapped, filled by memcpy); experts in VRAM up to a budget and in GTT host memory beyond it (read
//! zero-copy over PCIe). The router writes the per-token EXL3 descriptor batches on the GPU from per-layer
//! templates, so the host never waits on routing. Embedding rows are read on the host from the mmapped checkpoint.

use crate::rt::{Arena, Pipe, Place, Push, Rec, Slice};
use crate::{spirv, Vk};
use anyhow::{ensure, Context, Result};
use bespoke_exl3::{Bits, Codebook, Linear};
use bespoke_model::flashnext::Config;
use bespoke_model::Checkpoint;

const P: &str = "model.language_model";
const DESC_BYTES: usize = 64;
const SG: u32 = 32;

struct Pipes {
    rot_in: Pipe,
    gemv: Pipe,
    rot_out: Pipe,
    rmsnorm: Pipe,
    dense: Pipe,
    conv4: Pipe,
    gdn: Pipe,
    attn_prep: Pipe,
    attn_partial: Pipe,
    attn_merge: Pipe,
    route: Pipe,
    gu_out: Pipe,
    moe_out: Pipe,
}

/// Input of a batched EXL3 call: rows of `x`, optionally (1+w)-RMS-normalized on the fly (norm weight, and where
/// to store the normalized row for other consumers).
#[derive(Clone, Copy)]
struct In {
    x: u64,
    stride: usize,
    norm: Option<(u64, u64)>,
}

/// Epilogue of a batched EXL3 call.
#[derive(Clone, Copy)]
enum Out {
    Write { y: u64, stride: usize },
    Add { y: u64, stride: usize },
    /// MoE gate/up: act[j] = silu(gate_j) * up_j, `rows` = k + 1.
    GuAct { act: u64, rows: usize },
    /// MoE down: h += Σ w_j y_j + sigmoid(sg) y_shared.
    Moe { h: u64, wts: u64, sg: u64, k: usize },
}

/// A batch of EXL3 linears sharing one input/output buffer pair.
#[derive(Clone, Copy)]
struct Batch {
    desc: u64,
    n: usize,
    k_max: usize,
    n_max: usize,
}

enum Mixer {
    Gdn { inp: Batch, ab_w: Slice, conv_w: Slice, conv_state: Slice, s: Slice, a_log: Slice, dt_bias: Slice, norm_w: Slice, out: Batch },
    Attn { qkv: Batch, qn: Slice, kn: Slice, kc: Slice, vc: Slice, o: Batch },
}

struct Layer {
    in_norm: Slice,
    post_norm: Slice,
    mixer: Mixer,
    router_w: Slice, // [n_experts + 1, hidden]: router rows, then the shared-expert gate row
    tmpl: Slice,     // [(n_experts + 1) * 3] descriptors
}

pub struct SageEngine<'a> {
    pub vk: Vk,
    dev: Arena,
    host: Arena,
    rb: Arena,
    pub cfg: Config,
    ck: &'a Checkpoint,
    pipes: Pipes,
    layers: Vec<Layer>,
    final_norm: Slice,
    head: Batch,
    // activations
    h: Slice,
    xn: Slice,
    y: Slice,
    conv: Slice,
    ab: Slice,
    mix: Slice,
    q: Slice,
    gate: Slice,
    pm: Slice,
    pl: Slice,
    pacc: Slice,
    rope: Slice,
    rlog: Slice,
    gu_desc: Slice,
    dn_desc: Slice,
    wts: Slice,
    idx: Slice,
    act: Slice,
    xr: Slice,
    part: Slice,
    logits: Slice,
    rec: Rec,
    pub max_ctx: usize,
    pub tokens: Vec<u32>,
    pub expert_vram: usize,
    pub expert_host: usize,
    /// Routing counts [layer][expert] over every step, and how many selections hit VRAM-resident experts.
    pub route_counts: Vec<Vec<u64>>,
    pub route_hits: u64,
    resident: Vec<Vec<bool>>,
}

/// "tag.suffix" as a &'static str, interned (profiling labels only).
fn leak_tag(tag: &str, suffix: &str) -> &'static str {
    use std::collections::HashMap;
    use std::sync::Mutex;
    static TAGS: Mutex<Option<HashMap<String, &'static str>>> = Mutex::new(None);
    let key = format!("{tag}.{suffix}");
    let mut g = TAGS.lock().unwrap();
    let m = g.get_or_insert_with(HashMap::new);
    if let Some(s) = m.get(&key) {
        return s;
    }
    let s: &'static str = Box::leak(key.clone().into_boxed_str());
    m.insert(key, s);
    s
}

fn desc_bytes(trellis: u64, suh: u64, svh: u64, lin: &Linear, xrow: i32, yrow: i32) -> [u8; DESC_BYTES] {
    let (ka, half_k) = match lin.bits {
        Bits::Int(k) => (k as i32, 0),
        Bits::Half(ka) => (ka as i32, 1),
    };
    let cb = match lin.codebook {
        Codebook::Plain => 0,
        Codebook::Mcg => 1,
        Codebook::Mul1 => 2,
    };
    let mut b = [0u8; DESC_BYTES];
    b[0..8].copy_from_slice(&trellis.to_le_bytes());
    b[8..16].copy_from_slice(&suh.to_le_bytes());
    b[16..24].copy_from_slice(&svh.to_le_bytes());
    let ints = [lin.in_features as i32, lin.out_features as i32, lin.bits.words() as i32, ka, half_k, cb, xrow, yrow, 0, 0];
    for (i, v) in ints.iter().enumerate() {
        b[24 + 4 * i..28 + 4 * i].copy_from_slice(&v.to_le_bytes());
    }
    b
}

impl<'a> SageEngine<'a> {
    /// Load `ck` onto the device matching `gpu`. `expert_vram_bytes` caps the experts kept in VRAM; the rest go to GTT.
    /// `counts[l][e]` (routing frequencies, optional) picks which experts go to VRAM: hottest first, across layers.
    pub fn new(ck: &'a Checkpoint, cfg: Config, gpu: &str, expert_vram_bytes: usize, max_ctx: usize, counts: Option<Vec<Vec<f64>>>) -> Result<Self> {
        ensure!(cfg.is_qwen35(), "SageEngine needs qwen3_5_moe_text, got {}", cfg.model_type);
        ensure!(cfg.num_attention_heads == 8 * cfg.num_key_value_heads, "attention kernel assumes 8 q heads per kv head");
        ensure!(cfg.head_dim == 256 && cfg.linear_key_head_dim == 128 && cfg.linear_value_head_dim == 128, "head dims");
        ensure!(cfg.linear_conv_kernel_dim == 4 && cfg.num_experts <= 256 && cfg.num_experts_per_tok <= 15, "shape");
        let vk = Vk::new(gpu)?;
        let p = |name: &'static str, spv: &[u8], push: u32| vk.pipe(name, spv, push, SG);
        let pipes = Pipes {
            rot_in: p("rot_in", spirv::EXL3_ROT_IN, 64)?,
            gemv: p("gemv", spirv::EXL3_GEMV5, 40)?,
            rot_out: p("rot_out", spirv::EXL3_ROT_OUT, 48)?,
            rmsnorm: p("rmsnorm", spirv::RMSNORM, 48)?,
            dense: p("dense", spirv::DENSE_GEMV, 32)?,
            conv4: p("conv4", spirv::CONV4, 40)?,
            gdn: p("gdn", spirv::GDN, 80)?,
            attn_prep: p("attn_prep", spirv::ATTN_PREP, 112)?,
            attn_partial: p("attn_partial", spirv::ATTN_PARTIAL, 64)?,
            attn_merge: p("attn_merge", spirv::ATTN_MERGE, 48)?,
            route: p("route", spirv::ROUTE, 56)?,
            gu_out: p("gu_out", spirv::GU_OUT, 48)?,
            moe_out: p("moe_out", spirv::MOE_OUT, 64)?,
        };
        let mut dev = Arena::new(Place::Device, 1 << 30);
        let mut host = Arena::new(Place::Host, 1 << 30);
        let mut rb = Arena::new(Place::Readback, 16 << 20);
        let hid = cfg.hidden_size;
        let ne = cfg.num_experts;
        let k = cfg.num_experts_per_tok;
        let inter = cfg.moe_intermediate_size;

        let f32_dev = |dev: &mut Arena, vk: &Vk, name: &str| -> Result<Slice> {
            let (v, _) = ck.f32s(name).with_context(|| name.to_string())?;
            let s = dev.alloc(vk, v.len() * 4)?;
            s.write(0, &v);
            Ok(s)
        };
        // EXL3 linear → (trellis, suh, svh) in `arena`; returns the descriptor bytes.
        let lin_up = |arena: &mut Arena, vk: &Vk, prefix: &str, xrow: i32, yrow: i32| -> Result<[u8; DESC_BYTES]> {
            let lin = ck.exl3(prefix).with_context(|| prefix.to_string())?;
            let t = arena.alloc(vk, lin.trellis.len() * 2)?;
            t.write(0, &lin.trellis[..]);
            let su = arena.alloc(vk, lin.suh.len() * 2)?;
            su.write(0, &lin.suh[..]);
            let sv = arena.alloc(vk, lin.svh.len() * 2)?;
            sv.write(0, &lin.svh[..]);
            Ok(desc_bytes(t.addr, su.addr, sv.addr, &lin, xrow, yrow))
        };
        let batch = |dev: &mut Arena, vk: &Vk, items: &[([u8; DESC_BYTES], usize, usize)]| -> Result<Batch> {
            let s = dev.alloc(vk, items.len() * DESC_BYTES)?;
            for (i, (b, _, _)) in items.iter().enumerate() {
                s.write_bytes(i * DESC_BYTES, b);
            }
            Ok(Batch {
                desc: s.addr,
                n: items.len(),
                k_max: items.iter().map(|x| x.1).max().unwrap(),
                n_max: items.iter().map(|x| x.2).max().unwrap(),
            })
        };

        let (nk, nv) = (cfg.linear_num_key_heads, cfg.linear_num_value_heads);
        let (kd, vd) = (nk * 128, nv * 128);
        let (nh, nkv, hd) = (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim);
        let expert_bytes = {
            let l = ck.exl3(&format!("{P}.layers.0.mlp.experts.0.gate_proj"))?;
            3 * (l.trellis.len() * 2 + 4096 + 1024).next_multiple_of(256)
        };
        let n_vram = expert_vram_bytes / expert_bytes;
        // resident[l][e]: hottest (layer, expert) pairs by count; without counts, the first n per layer.
        let resident: Vec<Vec<bool>> = match &counts {
            Some(c) => {
                ensure!(c.len() == cfg.num_hidden_layers && c.iter().all(|r| r.len() == ne), "expert counts shape");
                let mut all: Vec<(f64, usize, usize)> =
                    (0..cfg.num_hidden_layers).flat_map(|l| (0..ne).map(move |e| (l, e))).map(|(l, e)| (c[l][e], l, e)).collect();
                all.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then((a.1, a.2).cmp(&(b.1, b.2))));
                let mut r = vec![vec![false; ne]; cfg.num_hidden_layers];
                for &(_, l, e) in all.iter().take(n_vram) {
                    r[l][e] = true;
                }
                r
            }
            None => {
                let per = (n_vram / cfg.num_hidden_layers).min(ne);
                (0..cfg.num_hidden_layers).map(|_| (0..ne).map(|e| e < per).collect()).collect()
            }
        };
        let mut layers = vec![];
        let (mut expert_vram, mut expert_host) = (0, 0);
        for l in 0..cfg.num_hidden_layers {
            let lp = format!("{P}.layers.{l}");
            let in_norm = f32_dev(&mut dev, &vk, &format!("{lp}.input_layernorm.weight"))?;
            let post_norm = f32_dev(&mut dev, &vk, &format!("{lp}.post_attention_layernorm.weight"))?;
            let mixer = if cfg.layer_types[l] == "full_attention" {
                let ap = format!("{lp}.self_attn");
                let q = lin_up(&mut dev, &vk, &format!("{ap}.q_proj"), 0, 0)?;
                let kk = lin_up(&mut dev, &vk, &format!("{ap}.k_proj"), 0, 1)?;
                let v = lin_up(&mut dev, &vk, &format!("{ap}.v_proj"), 0, 2)?;
                let qkv = batch(&mut dev, &vk, &[(q, hid, nh * 2 * hd), (kk, hid, nkv * hd), (v, hid, nkv * hd)])?;
                let o = lin_up(&mut dev, &vk, &format!("{ap}.o_proj"), 0, 0)?;
                let o = batch(&mut dev, &vk, &[(o, nh * hd, hid)])?;
                let kc = dev.alloc(&vk, max_ctx * nkv * hd * 4)?;
                let vc = dev.alloc(&vk, max_ctx * nkv * hd * 4)?;
                Mixer::Attn {
                    qkv,
                    qn: f32_dev(&mut dev, &vk, &format!("{ap}.q_norm.weight"))?,
                    kn: f32_dev(&mut dev, &vk, &format!("{ap}.k_norm.weight"))?,
                    kc,
                    vc,
                    o,
                }
            } else {
                let gp = format!("{lp}.linear_attn");
                let qkv = lin_up(&mut dev, &vk, &format!("{gp}.in_proj_qkv"), 0, 0)?;
                let z = lin_up(&mut dev, &vk, &format!("{gp}.in_proj_z"), 0, 1)?;
                let inp = batch(&mut dev, &vk, &[(qkv, hid, 2 * kd + vd), (z, hid, vd)])?;
                let out = lin_up(&mut dev, &vk, &format!("{gp}.out_proj"), 0, 0)?;
                let out = batch(&mut dev, &vk, &[(out, vd, hid)])?;
                let (b, _) = ck.f32s(&format!("{gp}.in_proj_b.weight"))?;
                let (a, _) = ck.f32s(&format!("{gp}.in_proj_a.weight"))?;
                let ab_w = dev.alloc(&vk, (a.len() + b.len()) * 4)?;
                ab_w.write(0, &b);
                ab_w.write(b.len(), &a);
                let conv_state = dev.alloc(&vk, (2 * kd + vd) * 3 * 4)?;
                let s = dev.alloc(&vk, nv * 128 * 128 * 4)?;
                Mixer::Gdn {
                    inp,
                    ab_w,
                    conv_w: f32_dev(&mut dev, &vk, &format!("{gp}.conv1d.weight"))?,
                    conv_state,
                    s,
                    a_log: f32_dev(&mut dev, &vk, &format!("{gp}.A_log"))?,
                    dt_bias: f32_dev(&mut dev, &vk, &format!("{gp}.dt_bias"))?,
                    norm_w: f32_dev(&mut dev, &vk, &format!("{gp}.norm.weight"))?,
                    out,
                }
            };
            let mp = format!("{lp}.mlp");
            let (rw, _) = ck.f32s(&format!("{mp}.gate.weight"))?;
            let (sw, _) = ck.f32s(&format!("{mp}.shared_expert_gate.weight"))?;
            let router_w = dev.alloc(&vk, (rw.len() + sw.len()) * 4)?;
            router_w.write(0, &rw);
            router_w.write(rw.len(), &sw);
            let tmpl = dev.alloc(&vk, (ne + 1) * 3 * DESC_BYTES)?;
            for e in 0..=ne {
                let ep = if e < ne { format!("{mp}.experts.{e}") } else { format!("{mp}.shared_expert") };
                let in_vram = e == ne || resident[l][e];
                let arena = if in_vram { &mut dev } else { &mut host };
                for (j, proj) in ["gate_proj", "up_proj", "down_proj"].iter().enumerate() {
                    let d = lin_up(arena, &vk, &format!("{ep}.{proj}"), 0, 0)?;
                    tmpl.write_bytes((e * 3 + j) * DESC_BYTES, &d);
                }
                if e < ne {
                    if in_vram { expert_vram += 1 } else { expert_host += 1 }
                }
            }
            layers.push(Layer { in_norm, post_norm, mixer, router_w, tmpl });
            eprintln!("[sage] layer {l} loaded (vram {:.2} GiB, host {:.2} GiB)", dev.used() as f64 / (1u64 << 30) as f64, host.used() as f64 / (1u64 << 30) as f64);
        }
        let final_norm = f32_dev(&mut dev, &vk, &format!("{P}.norm.weight"))?;
        let hd_ = lin_up(&mut dev, &vk, "lm_head", 0, 0)?;
        let head = batch(&mut dev, &vk, &[(hd_, hid, cfg.vocab_size)])?;

        let f = |dev: &mut Arena, n: usize| dev.alloc(&vk, n * 4);
        let ych = (2 * kd + vd).max(nh * 2 * hd);
        let nch = max_ctx.div_ceil(64);
        let e = Self {
            h: f(&mut dev, hid)?,
            xn: f(&mut dev, hid)?,
            y: f(&mut dev, ych * 3)?,
            conv: f(&mut dev, 2 * kd + vd)?,
            ab: f(&mut dev, 2 * nv)?,
            mix: f(&mut dev, vd.max(nh * hd))?,
            q: f(&mut dev, nh * hd)?,
            gate: f(&mut dev, nh * hd)?,
            pm: f(&mut dev, nh * nch)?,
            pl: f(&mut dev, nh * nch)?,
            pacc: f(&mut dev, nh * nch * hd)?,
            rope: f(&mut dev, hd)?,
            rlog: f(&mut dev, ne + 1)?,
            gu_desc: dev.alloc(&vk, (2 * k + 2) * DESC_BYTES)?,
            dn_desc: dev.alloc(&vk, (k + 1) * DESC_BYTES)?,
            wts: f(&mut dev, 16)?,
            idx: f(&mut dev, 16 * cfg.num_hidden_layers)?,
            act: f(&mut dev, (k + 1) * inter)?,
            xr: f(&mut dev, 1 << 16)?,
            part: f(&mut dev, 1 << 22)?,
            logits: rb.alloc(&vk, cfg.vocab_size * 4)?,
            rec: Rec::new(&vk)?,
            vk,
            dev,
            host,
            rb,
            ck,
            pipes,
            layers,
            final_norm,
            head,
            cfg: cfg.clone(),
            max_ctx,
            tokens: vec![],
            expert_vram,
            expert_host,
            route_counts: vec![vec![0; ne]; cfg.num_hidden_layers],
            route_hits: 0,
            resident,
        };
        Ok(e)
    }

    pub fn reset(&mut self) {
        for l in &self.layers {
            if let Mixer::Gdn { conv_state, s, .. } = &l.mixer {
                conv_state.zero();
                s.zero();
            }
        }
        self.tokens.clear();
    }

    /// Batched EXL3: rotate inputs (optionally normalizing), mat-vec, rotate outputs into the epilogue.
    fn exl3(&mut self, tag: &'static str, b: Batch, inp: In, out: Out) {
        let eps = self.cfg.rms_norm_eps as f32;
        let (tag_in, tag_out) = if self.rec.profiling() { (leak_tag(tag, "in"), leak_tag(tag, "out")) } else { ("", "") };
        let (v, pp, r) = (&self.vk, &self.pipes, &mut self.rec);
        if r.profiling() {
            r.tag = Some(tag_in);
        }
        let (nw, xn, norm) = match inp.norm {
            Some((w, xn)) => (w, xn, 1),
            None => (0, 0, 0),
        };
        r.dispatch(
            v,
            &pp.rot_in,
            &Push::new().ptr(b.desc).ptr(inp.x).ptr(self.xr.addr).ptr(nw).ptr(xn).i(inp.stride as i32).i(b.k_max as i32).i(norm).f(eps),
            ((b.k_max / 128) as u32, b.n as u32, 1),
        );
        let tiles_n = b.n_max / 16;
        let tiles_k = b.k_max / 16;
        let groups = tiles_n * b.n;
        let splits = (2048 / groups.max(1)).clamp(1, (tiles_k / 4).max(1)).min(16);
        assert!(b.n * splits * b.n_max <= self.part.bytes / 4);
        r.tag = Some(tag);
        r.dispatch(
            v,
            &pp.gemv,
            &Push::new().ptr(b.desc).ptr(self.xr.addr).ptr(self.part.addr).i(b.k_max as i32).i(b.n_max as i32).i(splits as i32),
            (tiles_n as u32, b.n as u32, splits as u32),
        );
        r.tag = if r.profiling() { Some(tag_out) } else { None };
        let (part, ps, sp) = (self.part.addr, b.n_max as i32, splits as i32);
        match out {
            Out::Write { y, stride } | Out::Add { y, stride } => {
                let add = matches!(out, Out::Add { .. }) as i32;
                r.dispatch(v, &pp.rot_out, &Push::new().ptr(b.desc).ptr(part).ptr(y).i(ps).i(sp).i(stride as i32).i(add), ((b.n_max / 128) as u32, b.n as u32, 1));
            }
            Out::GuAct { act, rows } => {
                r.dispatch(v, &pp.gu_out, &Push::new().ptr(b.desc).ptr(part).ptr(act).i(ps).i(sp).i(rows as i32), ((b.n_max / 128) as u32, rows as u32, 1));
            }
            Out::Moe { h, wts, sg, k } => {
                r.dispatch(v, &pp.moe_out, &Push::new().ptr(b.desc).ptr(part).ptr(h).ptr(wts).ptr(sg).i(ps).i(sp).i(k as i32), ((b.n_max / 128) as u32, 1, 1));
            }
        }
        r.tag = None;
    }

    fn rmsnorm(&mut self, x: u64, y: u64, w: u64, n_groups: usize, group: usize, plus1: bool, wmod: usize) {
        let eps = self.cfg.rms_norm_eps as f32;
        self.rec.dispatch(
            &self.vk,
            &self.pipes.rmsnorm,
            &Push::new().ptr(x).ptr(y).ptr(w).i(group as i32).f(eps).i(plus1 as i32).i(wmod as i32),
            (n_groups as u32, 1, 1),
        );
    }

    fn dense(&mut self, w: u64, x: u64, y: u64, n_out: usize, n_in: usize) {
        self.rec.dispatch(&self.vk, &self.pipes.dense, &Push::new().ptr(w).ptr(x).ptr(y).i(n_out as i32).i(n_in as i32), (n_out.div_ceil(8) as u32, 1, 1));
    }


    /// Consume `token` at the next position; return the logits for the following one.
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>> {
        let pos = self.tokens.len();
        ensure!(pos < self.max_ctx, "context full ({})", self.max_ctx);
        let c = self.cfg.clone();
        let hid = c.hidden_size;
        let emb = self.ck.row_f32(&format!("{P}.embed_tokens.weight"), token as usize)?;
        self.h.write(0, &emb);
        // Partial RoPE cos/sin for this position, f64 on the host.
        let rot = (c.head_dim as f64 * c.rope_parameters.partial_rotary_factor) as usize;
        let half = rot / 2;
        let mut cs = vec![0f32; rot];
        for i in 0..half {
            let inv = 1.0 / c.rope_parameters.rope_theta.powf((2 * i) as f64 / rot as f64);
            let a = pos as f64 * inv;
            cs[i] = a.cos() as f32;
            cs[half + i] = a.sin() as f32;
        }
        self.rope.write(0, &cs);

        let (nk, nv) = (c.linear_num_key_heads, c.linear_num_value_heads);
        let (kd, vd) = (nk * 128, nv * 128);
        let (nh, nkv, hd) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
        let ych = (2 * kd + vd).max(nh * 2 * hd);
        let (ne, k, inter) = (c.num_experts, c.num_experts_per_tok, c.moe_intermediate_size);
        self.rec.begin(&self.vk)?;
        for l in 0..self.layers.len() {
            let (in_norm, post_norm, router_w, tmpl) = {
                let ly = &self.layers[l];
                (ly.in_norm.addr, ly.post_norm.addr, ly.router_w.addr, ly.tmpl.addr)
            };
            let (h, xn, y) = (self.h.addr, self.xn.addr, self.y.addr);
            let normed = In { x: h, stride: hid, norm: Some((in_norm, xn)) };
            match &self.layers[l].mixer {
                Mixer::Gdn { inp, ab_w, conv_w, conv_state, s, a_log, dt_bias, norm_w, out } => {
                    let (inp, out) = (*inp, *out);
                    let (ab_w, conv_w, conv_state, s, a_log, dt_bias, norm_w) =
                        (ab_w.addr, conv_w.addr, conv_state.addr, s.addr, a_log.addr, dt_bias.addr, norm_w.addr);
                    self.exl3("gemv_gdn_in", inp, normed, Out::Write { y, stride: ych });
                    self.dense(ab_w, xn, self.ab.addr, 2 * nv, hid);
                    let ch = 2 * kd + vd;
                    self.rec.dispatch(
                        &self.vk,
                        &self.pipes.conv4,
                        &Push::new().ptr(y).ptr(conv_state).ptr(conv_w).ptr(self.conv.addr).i(ch as i32),
                        (ch.div_ceil(256) as u32, 1, 1),
                    );
                    let silu = (c.output_gate_type == "silu") as i32;
                    self.rec.dispatch(
                        &self.vk,
                        &self.pipes.gdn,
                        &Push::new()
                            .ptr(self.conv.addr)
                            .ptr(self.ab.addr)
                            .ptr(y + (ych * 4) as u64)
                            .ptr(s)
                            .ptr(a_log)
                            .ptr(dt_bias)
                            .ptr(norm_w)
                            .ptr(self.mix.addr)
                            .i(nk as i32)
                            .i(nv as i32)
                            .f(c.rms_norm_eps as f32)
                            .i(silu),
                        (nv as u32, 1, 1),
                    );
                    self.exl3("gemv_gdn_out", out, In { x: self.mix.addr, stride: vd, norm: None }, Out::Add { y: h, stride: hid });
                }
                Mixer::Attn { qkv, qn, kn, kc, vc, o } => {
                    let (qkv, o) = (*qkv, *o);
                    let (qn, kn, kc, vc) = (qn.addr, kn.addr, kc.addr, vc.addr);
                    self.exl3("gemv_attn_qkv", qkv, normed, Out::Write { y, stride: ych });
                    self.rec.dispatch(
                        &self.vk,
                        &self.pipes.attn_prep,
                        &Push::new()
                            .ptr(y)
                            .ptr(y + (ych * 4) as u64)
                            .ptr(y + (2 * ych * 4) as u64)
                            .ptr(qn)
                            .ptr(kn)
                            .ptr(self.q.addr)
                            .ptr(self.gate.addr)
                            .ptr(kc)
                            .ptr(vc)
                            .ptr(self.rope.addr)
                            .i(nh as i32)
                            .i(nkv as i32)
                            .i(hd as i32)
                            .i(rot as i32)
                            .i(pos as i32)
                            .f(c.rms_norm_eps as f32),
                        ((nh + nkv) as u32, 1, 1),
                    );
                    let n = pos + 1;
                    let scale = 1.0 / (hd as f32).sqrt();
                    self.rec.dispatch(
                        &self.vk,
                        &self.pipes.attn_partial,
                        &Push::new()
                            .ptr(self.q.addr)
                            .ptr(kc)
                            .ptr(vc)
                            .ptr(self.pm.addr)
                            .ptr(self.pl.addr)
                            .ptr(self.pacc.addr)
                            .i(nh as i32)
                            .i(nkv as i32)
                            .i(n as i32)
                            .f(scale),
                        (n.div_ceil(64) as u32, nkv as u32, 1),
                    );
                    self.rec.dispatch(
                        &self.vk,
                        &self.pipes.attn_merge,
                        &Push::new().ptr(self.pm.addr).ptr(self.pl.addr).ptr(self.pacc.addr).ptr(self.gate.addr).ptr(self.mix.addr).i(n as i32),
                        (nh as u32, 1, 1),
                    );
                    self.exl3("gemv_attn_o", o, In { x: self.mix.addr, stride: nh * hd, norm: None }, Out::Add { y: h, stride: hid });
                }
            }
            // MoE
            self.rmsnorm(h, xn, post_norm, 1, hid, true, 0);
            self.dense(router_w, xn, self.rlog.addr, ne + 1, hid);
            self.rec.dispatch(
                &self.vk,
                &self.pipes.route,
                &Push::new()
                    .ptr(self.rlog.addr)
                    .ptr(tmpl)
                    .ptr(self.gu_desc.addr)
                    .ptr(self.dn_desc.addr)
                    .ptr(self.wts.addr)
                    .ptr(self.idx.addr + (l * 16 * 4) as u64)
                    .i(ne as i32)
                    .i(k as i32),
                (1, 1, 1),
            );
            let gu = Batch { desc: self.gu_desc.addr, n: 2 * k + 2, k_max: hid, n_max: inter };
            self.exl3("gemv_moe_gu", gu, In { x: xn, stride: hid, norm: None }, Out::GuAct { act: self.act.addr, rows: k + 1 });
            let dn = Batch { desc: self.dn_desc.addr, n: k + 1, k_max: inter, n_max: hid };
            let sg = self.rlog.addr + (ne * 4) as u64;
            self.exl3("gemv_moe_dn", dn, In { x: self.act.addr, stride: inter, norm: None }, Out::Moe { h, wts: self.wts.addr, sg, k });
        }
        let (h, xn, fnorm, head) = (self.h.addr, self.xn.addr, self.final_norm.addr, self.head);
        self.exl3("gemv_head", head, In { x: h, stride: hid, norm: Some((fnorm, xn)) }, Out::Write { y: self.logits.addr, stride: c.vocab_size });
        self.rec.run(&self.vk)?;
        self.tokens.push(token);
        let ids: Vec<i32> = self.idx.read(0, 16 * self.layers.len());
        for l in 0..self.layers.len() {
            for &e in &ids[l * 16..l * 16 + k] {
                self.route_counts[l][e as usize] += 1;
                self.route_hits += self.resident[l][e as usize] as u64;
            }
        }
        Ok(self.logits.read::<f32>(0, c.vocab_size))
    }

    /// Accumulated GPU time per pipeline (BESPOKE_PROF=1): (name, total ms, count).
    pub fn profile(&self) -> Vec<(&'static str, f64, usize)> {
        let mut v: Vec<_> = self.rec.prof_ns.iter().map(|(k, (ns, n))| (*k, ns / 1e6, *n)).collect();
        v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        v
    }

    pub fn dispatches(&self) -> usize {
        self.rec.dispatches
    }
}

impl Drop for SageEngine<'_> {
    fn drop(&mut self) {
        unsafe {
            let _ = self.vk.device.device_wait_idle();
        }
        self.dev.free_all(&self.vk);
        self.host.free_all(&self.vk);
        self.rb.free_all(&self.vk);
    }
}
