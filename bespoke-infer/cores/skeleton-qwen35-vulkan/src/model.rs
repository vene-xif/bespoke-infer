//! Qwen3.5 text model wired from SDK baseline blocks: weights on the GPU, per-sequence state (DeltaNet conv +
//! recurrent state, attention KV), and `forward_chunk` over up to CHUNK tokens (prefill batches; decode is one row).

use anyhow::{ensure, Result};
use bespoke_sdk_vk::{Arena, Blocks, Place, Rec, Slice, Vk};
use bespoke_sdk_weights::Checkpoint;
use half::f16;

/// Tokens per forward pass (prefill chunk); scratch is sized for it.
pub const CHUNK: usize = 256;
/// Rows of logits a pass can return at once (`Logits::All`; reference checks).
pub const LOGIT_ROWS: usize = 64;

/// Which logits a pass computes.
#[derive(Clone, Copy, PartialEq)]
pub enum Logits {
    /// Only the last row's (into logits row 0).
    Last,
    /// Every row's (rows <= LOGIT_ROWS).
    All,
}

pub struct Cfg {
    pub hidden: usize,
    pub layers: usize,
    pub vocab: usize,
    pub ffn: usize,
    pub eps: f32,
    pub full_attn: Vec<bool>,
    // attention
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rot: usize,
    pub theta: f64,
    // Gated DeltaNet
    pub lk_heads: usize,
    pub lv_heads: usize,
    pub dk: usize,
    pub dv: usize,
    pub conv_k: usize,
}

impl Cfg {
    pub fn from(ck: &Checkpoint) -> Result<Cfg> {
        let t = ck.text_config();
        let layers = ck.cfg_usize("num_hidden_layers")?;
        let types = t["layer_types"].as_array().map(|a| a.iter().map(|x| x.as_str() == Some("full_attention")).collect::<Vec<_>>());
        let full_attn = match types {
            Some(v) => v,
            None => {
                let k = ck.cfg_usize("full_attention_interval")?;
                (0..layers).map(|i| (i + 1) % k == 0).collect()
            }
        };
        ensure!(full_attn.len() == layers, "layer_types length");
        let head_dim = ck.cfg_usize("head_dim")?;
        let rp = &t["rope_parameters"];
        let partial = rp["partial_rotary_factor"].as_f64().unwrap_or(1.0);
        let theta = rp["rope_theta"].as_f64().unwrap_or(10000.0);
        Ok(Cfg {
            hidden: ck.cfg_usize("hidden_size")?,
            layers,
            vocab: ck.cfg_usize("vocab_size")?,
            ffn: ck.cfg_usize("intermediate_size")?,
            eps: ck.cfg_f64("rms_norm_eps")? as f32,
            full_attn,
            heads: ck.cfg_usize("num_attention_heads")?,
            kv_heads: ck.cfg_usize("num_key_value_heads")?,
            head_dim,
            rot: (head_dim as f64 * partial) as usize,
            theta,
            lk_heads: ck.cfg_usize("linear_num_key_heads")?,
            lv_heads: ck.cfg_usize("linear_num_value_heads")?,
            dk: ck.cfg_usize("linear_key_head_dim")?,
            dv: ck.cfg_usize("linear_value_head_dim")?,
            conv_k: ck.cfg_usize("linear_conv_kernel_dim")?,
        })
    }
    fn conv_dim(&self) -> usize {
        2 * self.lk_heads * self.dk + self.lv_heads * self.dv
    }
}

enum Mixer {
    Gdn { qkv: Slice, z: Slice, a: Slice, b: Slice, conv: Slice, a_log: Slice, dt_bias: Slice, norm: Slice, out: Slice },
    Attn { q: Slice, k: Slice, v: Slice, q_norm: Slice, k_norm: Slice, o: Slice },
}

struct Layer {
    in_norm: Slice,
    post_norm: Slice,
    gate: Slice,
    up: Slice,
    down: Slice,
    mixer: Mixer,
}

/// Per-layer sequence state.
enum State {
    Gdn { conv: Slice, s: Slice },
    Attn { kc: Slice, vc: Slice },
}

struct Scratch {
    tokens: Slice,
    x: Slice,
    xn: Slice,
    tmp: Slice,
    qkv: Slice,
    conv_out: Slice,
    z: Slice,
    a: Slice,
    b: Slice,
    g: Slice,
    beta: Slice,
    core: Slice,
    qg: Slice,
    q: Slice,
    gate: Slice,
    k: Slice,
    v: Slice,
    attn: Slice,
    attn_part: Slice,
    cs: Slice,
    ffn_g: Slice,
    ffn_u: Slice,
}

pub struct Model {
    pub cfg: Cfg,
    pub ctx: usize,
    blocks: Blocks,
    rec: Rec,
    _weights: Arena,
    _work: Arena,
    _readback: Arena,
    embed: Slice,
    final_norm: Slice,
    layers: Vec<Layer>,
    state: Vec<State>,
    s: Scratch,
    pub logits: Slice,
    /// Hidden state after each layer for the last row of the last pass: [layers + 1, hidden] (0 = embedding).
    pub hidden: Slice,
    inv_freq: Vec<f32>,
}

fn up16(v: &Vk, a: &mut Arena, ck: &Checkpoint, name: &str) -> Result<Slice> {
    let (_, d) = ck.f16(name)?;
    let s = a.alloc(v, d.len() * 2)?;
    s.write::<f16>(0, &d);
    Ok(s)
}

fn up32(v: &Vk, a: &mut Arena, ck: &Checkpoint, name: &str) -> Result<Slice> {
    let (_, d) = ck.f32(name)?;
    let s = a.alloc(v, d.len() * 4)?;
    s.write::<f32>(0, &d);
    Ok(s)
}

impl Model {
    pub fn load(v: &Vk, ck: &Checkpoint, ctx: usize) -> Result<Model> {
        let cfg = Cfg::from(ck)?;
        let mut w = Arena::new(Place::Device, 256 << 20);
        let p = "model.language_model.";
        let embed = up16(v, &mut w, ck, &format!("{p}embed_tokens.weight"))?;
        let final_norm = up32(v, &mut w, ck, &format!("{p}norm.weight"))?;
        let mut layers = vec![];
        for l in 0..cfg.layers {
            let lp = format!("{p}layers.{l}.");
            let mixer = if cfg.full_attn[l] {
                let a = format!("{lp}self_attn.");
                Mixer::Attn {
                    q: up16(v, &mut w, ck, &format!("{a}q_proj.weight"))?,
                    k: up16(v, &mut w, ck, &format!("{a}k_proj.weight"))?,
                    v: up16(v, &mut w, ck, &format!("{a}v_proj.weight"))?,
                    q_norm: up32(v, &mut w, ck, &format!("{a}q_norm.weight"))?,
                    k_norm: up32(v, &mut w, ck, &format!("{a}k_norm.weight"))?,
                    o: up16(v, &mut w, ck, &format!("{a}o_proj.weight"))?,
                }
            } else {
                let a = format!("{lp}linear_attn.");
                Mixer::Gdn {
                    qkv: up16(v, &mut w, ck, &format!("{a}in_proj_qkv.weight"))?,
                    z: up16(v, &mut w, ck, &format!("{a}in_proj_z.weight"))?,
                    a: up16(v, &mut w, ck, &format!("{a}in_proj_a.weight"))?,
                    b: up16(v, &mut w, ck, &format!("{a}in_proj_b.weight"))?,
                    conv: up16(v, &mut w, ck, &format!("{a}conv1d.weight"))?,
                    a_log: up32(v, &mut w, ck, &format!("{a}A_log"))?,
                    dt_bias: up32(v, &mut w, ck, &format!("{a}dt_bias"))?,
                    norm: up32(v, &mut w, ck, &format!("{a}norm.weight"))?,
                    out: up16(v, &mut w, ck, &format!("{a}out_proj.weight"))?,
                }
            };
            layers.push(Layer {
                in_norm: up32(v, &mut w, ck, &format!("{lp}input_layernorm.weight"))?,
                post_norm: up32(v, &mut w, ck, &format!("{lp}post_attention_layernorm.weight"))?,
                gate: up16(v, &mut w, ck, &format!("{lp}mlp.gate_proj.weight"))?,
                up: up16(v, &mut w, ck, &format!("{lp}mlp.up_proj.weight"))?,
                down: up16(v, &mut w, ck, &format!("{lp}mlp.down_proj.weight"))?,
                mixer,
            });
        }

        let mut work = Arena::new(Place::Device, 64 << 20);
        let c = &cfg;
        let f = |work: &mut Arena, n: usize| work.alloc(v, n * 4);
        let mut state = vec![];
        for l in 0..c.layers {
            state.push(if c.full_attn[l] {
                let n = c.kv_heads * ctx * c.head_dim * 2;
                State::Attn { kc: work.alloc(v, n)?, vc: work.alloc(v, n)? }
            } else {
                State::Gdn { conv: f(&mut work, c.conv_dim() * (c.conv_k - 1))?, s: f(&mut work, c.lv_heads * c.dk * c.dv)? }
            });
        }
        let n = CHUNK;
        let s = Scratch {
            tokens: work.alloc(v, n * 4)?,
            x: f(&mut work, n * c.hidden)?,
            xn: f(&mut work, n * c.hidden)?,
            tmp: f(&mut work, n * c.hidden)?,
            qkv: f(&mut work, n * c.conv_dim())?,
            conv_out: f(&mut work, n * c.conv_dim())?,
            z: f(&mut work, n * c.lv_heads * c.dv)?,
            a: f(&mut work, n * c.lv_heads)?,
            b: f(&mut work, n * c.lv_heads)?,
            g: f(&mut work, n * c.lv_heads)?,
            beta: f(&mut work, n * c.lv_heads)?,
            core: f(&mut work, n * c.lv_heads * c.dv)?,
            qg: f(&mut work, n * c.heads * c.head_dim * 2)?,
            q: f(&mut work, n * c.heads * c.head_dim)?,
            gate: f(&mut work, n * c.heads * c.head_dim)?,
            k: f(&mut work, n * c.kv_heads * c.head_dim)?,
            v: f(&mut work, n * c.kv_heads * c.head_dim)?,
            attn: f(&mut work, n * c.heads * c.head_dim)?,
            attn_part: f(&mut work, Blocks::attn_scratch_elems(c.heads, c.head_dim, ctx))?,
            cs: f(&mut work, n * c.rot)?,
            ffn_g: f(&mut work, n * c.ffn)?,
            ffn_u: f(&mut work, n * c.ffn)?,
        };
        let mut rb = Arena::new(Place::Readback, 8 << 20);
        let logits = rb.alloc(v, LOGIT_ROWS * c.vocab * 4)?;
        let hidden = rb.alloc(v, (c.layers + 1) * c.hidden * 4)?;
        // inv_freq exactly as the reference: 1 / theta^(arange(0, rot, 2) / rot), in f32.
        let inv_freq = (0..c.rot / 2).map(|i| 1.0 / (c.theta as f32).powf((2 * i) as f32 / c.rot as f32)).collect();
        let m = Model {
            blocks: Blocks::new(v)?,
            rec: Rec::new(v)?,
            embed,
            final_norm,
            layers,
            state,
            s,
            logits,
            hidden,
            inv_freq,
            ctx,
            cfg,
            _weights: w,
            _work: work,
            _readback: rb,
        };
        m.reset();
        Ok(m)
    }

    /// Start a new sequence: zero the recurrent and conv states (KV beyond `pos` is never read).
    pub fn reset(&self) {
        for st in &self.state {
            if let State::Gdn { conv, s } = st {
                conv.zero();
                s.zero();
            }
        }
    }

    /// Run one token at position `pos`; logits row 0 = its logits.
    pub fn step(&mut self, v: &Vk, token: u32, pos: usize) -> Result<()> {
        self.forward_chunk(v, &[token], pos, Logits::Last)
    }

    /// Run `tokens` from position `pos0` in chunks; logits row 0 = the last token's logits.
    pub fn prefill(&mut self, v: &Vk, tokens: &[u32], pos0: usize) -> Result<()> {
        for (i, ch) in tokens.chunks(CHUNK).enumerate() {
            self.forward_chunk(v, ch, pos0 + i * CHUNK, Logits::Last)?;
        }
        Ok(())
    }

    /// One pass over up to CHUNK tokens at positions pos0.. (rows = tokens.len()).
    pub fn forward_chunk(&mut self, v: &Vk, tokens: &[u32], pos0: usize, which: Logits) -> Result<()> {
        let rows = tokens.len();
        ensure!(rows >= 1 && rows <= CHUNK, "chunk of {rows} tokens");
        ensure!(which == Logits::Last || rows <= LOGIT_ROWS, "all-logits pass over {rows} > {LOGIT_ROWS} rows");
        ensure!(pos0 + rows <= self.ctx, "positions up to {} beyond context {}", pos0 + rows, self.ctx);
        let c = &self.cfg;
        let s = &self.s;
        let b = &self.blocks;
        let h = c.hidden;
        // cos / sin per row: f32 angle as the reference computes it.
        let half_ = c.rot / 2;
        let mut cs = vec![0f32; rows * c.rot];
        for r in 0..rows {
            for i in 0..half_ {
                let ang = (pos0 + r) as f32 * self.inv_freq[i];
                cs[r * c.rot + i] = (ang as f64).cos() as f32;
                cs[r * c.rot + half_ + i] = (ang as f64).sin() as f32;
            }
        }
        s.cs.write(0, &cs);
        s.tokens.write(0, tokens);
        let last = (rows - 1) * h;

        let r = &mut self.rec;
        r.begin(v)?;
        b.embed(r, v, self.embed.addr, s.tokens.addr, s.x.addr, h, rows);
        b.copy2d(r, v, s.x.addr, self.hidden.addr, 1, h, 0, last, 0, 0);
        for (l, (ly, st)) in self.layers.iter().zip(&self.state).enumerate() {
            b.rmsnorm(r, v, s.x.addr, s.xn.addr, ly.in_norm.addr, rows, h, c.eps, true, h, None);
            match (&ly.mixer, st) {
                (Mixer::Gdn { qkv, z, a, b: bw, conv, a_log, dt_bias, norm, out }, State::Gdn { conv: cst, s: sst }) => {
                    let cd = c.conv_dim();
                    let vd = c.lv_heads * c.dv;
                    b.matmul(r, v, qkv.addr, s.xn.addr, s.qkv.addr, cd, h, rows, false);
                    b.matmul(r, v, z.addr, s.xn.addr, s.z.addr, vd, h, rows, false);
                    b.matmul(r, v, a.addr, s.xn.addr, s.a.addr, c.lv_heads, h, rows, false);
                    b.matmul(r, v, bw.addr, s.xn.addr, s.b.addr, c.lv_heads, h, rows, false);
                    b.conv_step(r, v, s.qkv.addr, cst.addr, conv.addr, s.conv_out.addr, cd, c.conv_k, true, rows);
                    b.gdn_gates(r, v, s.a.addr, s.b.addr, a_log.addr, dt_bias.addr, s.g.addr, s.beta.addr, c.lv_heads, rows);
                    b.gdn_step(r, v, s.conv_out.addr, s.g.addr, s.beta.addr, sst.addr, s.core.addr, c.lk_heads, c.lv_heads, c.dk, c.dv, rows);
                    b.rmsnorm(r, v, s.core.addr, s.core.addr, norm.addr, rows * c.lv_heads, c.dv, c.eps, false, c.dv, Some(s.z.addr));
                    b.matmul(r, v, out.addr, s.core.addr, s.tmp.addr, h, vd, rows, false);
                }
                (Mixer::Attn { q, k, v: vw, q_norm, k_norm, o }, State::Attn { kc, vc }) => {
                    let (hd, nh, nkv) = (c.head_dim, c.heads, c.kv_heads);
                    b.matmul(r, v, q.addr, s.xn.addr, s.qg.addr, nh * hd * 2, h, rows, false);
                    // q_proj rows are per head [q (hd) | gate (hd)].
                    b.copy2d(r, v, s.qg.addr, s.q.addr, rows * nh, hd, 2 * hd, 0, hd, 0);
                    b.copy2d(r, v, s.qg.addr, s.gate.addr, rows * nh, hd, 2 * hd, hd, hd, 0);
                    b.matmul(r, v, k.addr, s.xn.addr, s.k.addr, nkv * hd, h, rows, false);
                    b.matmul(r, v, vw.addr, s.xn.addr, s.v.addr, nkv * hd, h, rows, false);
                    b.rmsnorm(r, v, s.q.addr, s.q.addr, q_norm.addr, rows * nh, hd, c.eps, true, hd, None);
                    b.rmsnorm(r, v, s.k.addr, s.k.addr, k_norm.addr, rows * nkv, hd, c.eps, true, hd, None);
                    b.rope(r, v, s.q.addr, s.cs.addr, nh, hd, c.rot, rows);
                    b.rope(r, v, s.k.addr, s.cs.addr, nkv, hd, c.rot, rows);
                    b.kv_store(r, v, s.k.addr, s.v.addr, kc.addr, vc.addr, nkv, hd, self.ctx, pos0, rows);
                    b.attn(r, v, s.q.addr, kc.addr, vc.addr, s.attn.addr, s.attn_part.addr, nh, nkv, hd, self.ctx, pos0, rows, (hd as f32).powf(-0.5));
                    b.mul_sigmoid(r, v, s.gate.addr, s.attn.addr, rows * nh * hd);
                    b.matmul(r, v, o.addr, s.attn.addr, s.tmp.addr, h, nh * hd, rows, false);
                }
                _ => unreachable!("layer {l}: mixer / state mismatch"),
            }
            b.add(r, v, s.tmp.addr, s.x.addr, rows * h);
            b.rmsnorm(r, v, s.x.addr, s.xn.addr, ly.post_norm.addr, rows, h, c.eps, true, h, None);
            b.matmul(r, v, ly.gate.addr, s.xn.addr, s.ffn_g.addr, c.ffn, h, rows, false);
            b.matmul(r, v, ly.up.addr, s.xn.addr, s.ffn_u.addr, c.ffn, h, rows, false);
            b.swiglu(r, v, s.ffn_g.addr, s.ffn_u.addr, rows * c.ffn);
            b.matmul(r, v, ly.down.addr, s.ffn_u.addr, s.tmp.addr, h, c.ffn, rows, false);
            b.add(r, v, s.tmp.addr, s.x.addr, rows * h);
            b.copy2d(r, v, s.x.addr, self.hidden.addr, 1, h, 0, last, 0, (l + 1) * h);
        }
        // Tied embeddings: the LM head is the embedding table.
        match which {
            Logits::Last => {
                b.rmsnorm(r, v, s.x.at::<f32>(last), s.xn.addr, self.final_norm.addr, 1, h, c.eps, true, h, None);
                b.gemv(r, v, self.embed.addr, s.xn.addr, self.logits.addr, c.vocab, h, false);
            }
            Logits::All => {
                b.rmsnorm(r, v, s.x.addr, s.xn.addr, self.final_norm.addr, rows, h, c.eps, true, h, None);
                b.gemm(r, v, self.embed.addr, s.xn.addr, self.logits.addr, c.vocab, h, rows, false);
            }
        }
        r.run(v)?;
        Ok(())
    }
}
