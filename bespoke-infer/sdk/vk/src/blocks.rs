//! Baseline blocks (DESIGN 1b.3): one method per generic op, shape-configured, recorded into a [`Rec`]. Pointers are
//! device addresses ([`Slice::addr`] / [`Slice::at`]). Correct before fast: single-row (decode-style) kernels, f32
//! activations and accumulation, f16 weights and KV. Cores chain these; specialised versions live in cores until
//! they generalise.

use crate::device::Vk;
use crate::rt::{Pipe, Push, Rec};
use crate::spirv;
use anyhow::{anyhow, Result};

const PUSH: u32 = 128;

pub struct Blocks {
    embed: Pipe,
    rmsnorm: Pipe,
    gemv: Pipe,
    rope: Pipe,
    kv_store: Pipe,
    attn_decode: Pipe,
    conv_step: Pipe,
    gdn_gates: Pipe,
    gdn_step: Pipe,
    eltwise: Pipe,
    copy2d: Pipe,
}

fn groups(n: usize, per: usize) -> (u32, u32, u32) {
    (n.div_ceil(per) as u32, 1, 1)
}

impl Blocks {
    pub fn new(v: &Vk) -> Result<Blocks> {
        let gcn = v.subgroup_size == 64;
        let p = |name: &'static str| -> Result<Pipe> {
            let spv = spirv::get(name, gcn).ok_or_else(|| anyhow!("no shader {name}"))?;
            v.pipe(name, spv, PUSH, v.subgroup_size)
        };
        Ok(Blocks {
            embed: p("embed")?,
            rmsnorm: p("rmsnorm")?,
            gemv: p("gemv")?,
            rope: p("rope")?,
            kv_store: p("kv_store")?,
            attn_decode: p("attn_decode")?,
            conv_step: p("conv_step")?,
            gdn_gates: p("gdn_gates")?,
            gdn_step: p("gdn_step")?,
            eltwise: p("eltwise")?,
            copy2d: p("copy2d")?,
        })
    }

    /// y[0..dim) = f32(table[token]); table f16 [vocab, dim].
    pub fn embed(&self, r: &mut Rec, v: &Vk, table: u64, token: u32, y: u64, dim: usize) {
        r.dispatch(v, &self.embed, &Push::new().ptr(table).ptr(y).i(dim as i32).u(token), groups(dim, 256));
    }

    /// RMSNorm over `n_groups` groups of `group` elements. `plus1`: weight is 1 + w (zero-centred). `wmod` > 0: w is
    /// indexed within the group (per-head norms). `gate`: Some(z) multiplies by silu(z) after the norm.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm(&self, r: &mut Rec, v: &Vk, x: u64, y: u64, w: u64, n_groups: usize, group: usize, eps: f32, plus1: bool, wmod: usize, gate: Option<u64>) {
        let push = Push::new()
            .ptr(x)
            .ptr(y)
            .ptr(w)
            .ptr(gate.unwrap_or(0))
            .i(group as i32)
            .f(eps)
            .i(plus1 as i32)
            .i(wmod as i32)
            .i(gate.is_some() as i32);
        r.dispatch(v, &self.rmsnorm, &push, (n_groups as u32, 1, 1));
    }

    /// y[n] (+)= W[n, :] . x; W f16 row-major [n, k].
    #[allow(clippy::too_many_arguments)]
    pub fn gemv(&self, r: &mut Rec, v: &Vk, w: u64, x: u64, y: u64, n: usize, k: usize, accumulate: bool) {
        r.dispatch(v, &self.gemv, &Push::new().ptr(w).ptr(x).ptr(y).i(n as i32).i(k as i32).i(accumulate as i32), groups(n, 8));
    }

    /// NeoX RoPE in place on the first `rot` dims of each head; `cs` = [cos; sin] (rot/2 each) for this position.
    pub fn rope(&self, r: &mut Rec, v: &Vk, x: u64, cs: u64, heads: usize, head_dim: usize, rot: usize) {
        let push = Push::new().ptr(x).ptr(cs).i(heads as i32).i(head_dim as i32).i(rot as i32);
        r.dispatch(v, &self.rope, &push, groups(heads * rot / 2, 256));
    }

    /// Store K, V (f32 [kv_heads, head_dim]) at `pos` into f16 caches [kv_heads, ctx, head_dim].
    #[allow(clippy::too_many_arguments)]
    pub fn kv_store(&self, r: &mut Rec, v: &Vk, k: u64, val: u64, kc: u64, vc: u64, kv_heads: usize, head_dim: usize, ctx: usize, pos: usize) {
        let push = Push::new().ptr(k).ptr(val).ptr(kc).ptr(vc).i(kv_heads as i32).i(head_dim as i32).i(ctx as i32).i(pos as i32);
        r.dispatch(v, &self.kv_store, &push, groups(kv_heads * head_dim, 256));
    }

    /// Causal single-query GQA attention over positions [0, n_kv); `scores` scratch f32 [heads, ctx].
    #[allow(clippy::too_many_arguments)]
    pub fn attn_decode(&self, r: &mut Rec, v: &Vk, q: u64, kc: u64, vc: u64, scores: u64, out: u64, heads: usize, kv_heads: usize, head_dim: usize, ctx: usize, n_kv: usize, scale: f32) {
        let push = Push::new()
            .ptr(q)
            .ptr(kc)
            .ptr(vc)
            .ptr(scores)
            .ptr(out)
            .i(heads as i32)
            .i(kv_heads as i32)
            .i(head_dim as i32)
            .i(ctx as i32)
            .i(n_kv as i32)
            .f(scale);
        r.dispatch(v, &self.attn_decode, &push, (heads as u32, 1, 1));
    }

    /// One causal depthwise-conv step; state f32 [channels, kernel-1], w f16 [channels, kernel]; `silu` activation.
    #[allow(clippy::too_many_arguments)]
    pub fn conv_step(&self, r: &mut Rec, v: &Vk, x: u64, state: u64, w: u64, y: u64, channels: usize, kernel: usize, silu: bool) {
        let push = Push::new().ptr(x).ptr(state).ptr(w).ptr(y).i(channels as i32).i(kernel as i32).i(silu as i32);
        r.dispatch(v, &self.conv_step, &push, groups(channels, 256));
    }

    /// Gated DeltaNet gates: g = -exp(a_log) * softplus(a + dt_bias), beta = sigmoid(b).
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_gates(&self, r: &mut Rec, v: &Vk, a: u64, b: u64, a_log: u64, dt_bias: u64, g: u64, beta: u64, heads: usize) {
        let push = Push::new().ptr(a).ptr(b).ptr(a_log).ptr(dt_bias).ptr(g).ptr(beta).i(heads as i32);
        r.dispatch(v, &self.gdn_gates, &push, groups(heads, 64));
    }

    /// One gated-delta-rule step (l2-normalised q / k); qkv = [q | k | v], state f32 [v_heads, dk, dv].
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_step(&self, r: &mut Rec, v: &Vk, qkv: u64, g: u64, beta: u64, state: u64, out: u64, k_heads: usize, v_heads: usize, dk: usize, dv: usize) {
        let push = Push::new().ptr(qkv).ptr(g).ptr(beta).ptr(state).ptr(out).i(k_heads as i32).i(v_heads as i32).i(dk as i32).i(dv as i32);
        r.dispatch(v, &self.gdn_step, &push, (v_heads as u32, 1, 1));
    }

    /// y += x.
    pub fn add(&self, r: &mut Rec, v: &Vk, x: u64, y: u64, n: usize) {
        r.dispatch(v, &self.eltwise, &Push::new().ptr(x).ptr(y).i(n as i32).i(0), groups(n, 256));
    }

    /// up = silu(gate) * up (SwiGLU).
    pub fn swiglu(&self, r: &mut Rec, v: &Vk, gate: u64, up: u64, n: usize) {
        r.dispatch(v, &self.eltwise, &Push::new().ptr(gate).ptr(up).i(n as i32).i(1), groups(n, 256));
    }

    /// y *= sigmoid(gate).
    pub fn mul_sigmoid(&self, r: &mut Rec, v: &Vk, gate: u64, y: u64, n: usize) {
        r.dispatch(v, &self.eltwise, &Push::new().ptr(gate).ptr(y).i(n as i32).i(2), groups(n, 256));
    }

    /// Strided copy: y[r*ys + yo + c] = x[r*xs + xo + c] for r < rows, c < cols (f32 elements).
    #[allow(clippy::too_many_arguments)]
    pub fn copy2d(&self, r: &mut Rec, v: &Vk, x: u64, y: u64, rows: usize, cols: usize, xs: usize, xo: usize, ys: usize, yo: usize) {
        let push = Push::new().ptr(x).ptr(y).i(rows as i32).i(cols as i32).i(xs as i32).i(xo as i32).i(ys as i32).i(yo as i32);
        r.dispatch(v, &self.copy2d, &push, groups(rows * cols, 256));
    }
}
