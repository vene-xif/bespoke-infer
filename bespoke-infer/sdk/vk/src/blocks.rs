//! Baseline blocks (DESIGN 1b.3): one method per generic op, shape-configured, recorded into a [`Rec`]. Pointers are
//! device addresses ([`Slice::addr`] / [`Slice::at`]). Correct before fast: f32 activations and accumulation, f16
//! weights and KV. Ops take `rows` (tokens processed together: prefill chunks; decode is rows = 1); recurrent ops
//! (conv, gated delta rule) walk their rows in order. Cores chain these; specialised versions live in cores until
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
    attn: Pipe,
    attn_split: Pipe,
    attn_combine: Pipe,
    gemm: Pipe,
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
            attn: p("attn")?,
            attn_split: p("attn_split")?,
            attn_combine: p("attn_combine")?,
            gemm: p("gemm")?,
            conv_step: p("conv_step")?,
            gdn_gates: p("gdn_gates")?,
            gdn_step: p("gdn_step")?,
            eltwise: p("eltwise")?,
            copy2d: p("copy2d")?,
        })
    }

    /// y[r] = f32(table[tokens[r]]) for r < rows; table f16 [vocab, dim], tokens u32 [rows].
    #[allow(clippy::too_many_arguments)]
    pub fn embed(&self, r: &mut Rec, v: &Vk, table: u64, tokens: u64, y: u64, dim: usize, rows: usize) {
        r.dispatch(v, &self.embed, &Push::new().ptr(table).ptr(tokens).ptr(y).i(dim as i32).i(rows as i32), groups(rows * dim, 256));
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

    /// Y[t, :] (+)= W . X[t, :] for t < rows; W f16 row-major [n, k], X [rows, k], Y [rows, n].
    #[allow(clippy::too_many_arguments)]
    pub fn gemm(&self, r: &mut Rec, v: &Vk, w: u64, x: u64, y: u64, n: usize, k: usize, rows: usize, accumulate: bool) {
        let push = Push::new().ptr(w).ptr(x).ptr(y).i(n as i32).i(k as i32).i(rows as i32).i(accumulate as i32);
        r.dispatch(v, &self.gemm, &push, (n.div_ceil(8) as u32, rows.div_ceil(16) as u32, 1));
    }

    /// Matrix product picking the kernel by row count (gemv for one row).
    #[allow(clippy::too_many_arguments)]
    pub fn matmul(&self, r: &mut Rec, v: &Vk, w: u64, x: u64, y: u64, n: usize, k: usize, rows: usize, accumulate: bool) {
        if rows == 1 {
            self.gemv(r, v, w, x, y, n, k, accumulate)
        } else {
            self.gemm(r, v, w, x, y, n, k, rows, accumulate)
        }
    }

    /// NeoX RoPE in place on the first `rot` dims of each head; x [rows, heads, head_dim]; `cs` [rows, rot] = per row
    /// [cos; sin] (rot/2 each) for that row's position.
    #[allow(clippy::too_many_arguments)]
    pub fn rope(&self, r: &mut Rec, v: &Vk, x: u64, cs: u64, heads: usize, head_dim: usize, rot: usize, rows: usize) {
        let push = Push::new().ptr(x).ptr(cs).i(heads as i32).i(head_dim as i32).i(rot as i32).i(rows as i32);
        r.dispatch(v, &self.rope, &push, groups(rows * heads * rot / 2, 256));
    }

    /// Store K, V rows (f32 [rows, kv_heads, head_dim]) at positions pos0.. into f16 caches [kv_heads, ctx, head_dim].
    #[allow(clippy::too_many_arguments)]
    pub fn kv_store(&self, r: &mut Rec, v: &Vk, k: u64, val: u64, kc: u64, vc: u64, kv_heads: usize, head_dim: usize, ctx: usize, pos0: usize, rows: usize) {
        let push = Push::new().ptr(k).ptr(val).ptr(kc).ptr(vc).i(kv_heads as i32).i(head_dim as i32).i(ctx as i32).i(pos0 as i32).i(rows as i32);
        r.dispatch(v, &self.kv_store, &push, groups(rows * kv_heads * head_dim, 256));
    }

    /// Partial-result scratch (f32 elements) `attn` needs for one-row (decode) calls: heads * ceil(ctx/256) * (D + 2).
    pub fn attn_scratch_elems(heads: usize, head_dim: usize, ctx: usize) -> usize {
        heads * ctx.div_ceil(256) * (head_dim + 2)
    }

    /// Causal GQA attention (online softmax): query row r at position pos0 + r attends to [0, pos0 + r].
    /// q / out f32 [rows, heads, head_dim]; caches f16 [kv_heads, ctx, head_dim]. Several rows: tiled kernel (16 rows
    /// share each K / V block). One row (decode): split over keys in blocks of 256 + a combine pass (flash-decoding),
    /// using `part` (see `attn_scratch_elems`).
    #[allow(clippy::too_many_arguments)]
    pub fn attn(&self, r: &mut Rec, v: &Vk, q: u64, kc: u64, vc: u64, out: u64, part: u64, heads: usize, kv_heads: usize, head_dim: usize, ctx: usize, pos0: usize, rows: usize, scale: f32) {
        if rows == 1 {
            let n_kv = pos0 + 1;
            let splits = n_kv.div_ceil(256);
            let push = Push::new()
                .ptr(q)
                .ptr(kc)
                .ptr(vc)
                .ptr(part)
                .i(heads as i32)
                .i(kv_heads as i32)
                .i(head_dim as i32)
                .i(ctx as i32)
                .i(n_kv as i32)
                .f(scale)
                .i(splits as i32);
            r.dispatch(v, &self.attn_split, &push, (heads as u32, splits as u32, 1));
            let push = Push::new().ptr(part).ptr(out).i(head_dim as i32).i(splits as i32);
            r.dispatch(v, &self.attn_combine, &push, (heads as u32, 1, 1));
            return;
        }
        let push = Push::new()
            .ptr(q)
            .ptr(kc)
            .ptr(vc)
            .ptr(out)
            .i(heads as i32)
            .i(kv_heads as i32)
            .i(head_dim as i32)
            .i(ctx as i32)
            .i(pos0 as i32)
            .f(scale)
            .i(rows as i32);
        r.dispatch(v, &self.attn, &push, (heads as u32, rows.div_ceil(16) as u32, 1));
    }

    /// Causal depthwise conv over `rows` steps in order; x / y [rows, channels], state f32 [channels, kernel-1],
    /// w f16 [channels, kernel]; `silu` activation.
    #[allow(clippy::too_many_arguments)]
    pub fn conv_step(&self, r: &mut Rec, v: &Vk, x: u64, state: u64, w: u64, y: u64, channels: usize, kernel: usize, silu: bool, rows: usize) {
        let push = Push::new().ptr(x).ptr(state).ptr(w).ptr(y).i(channels as i32).i(kernel as i32).i(silu as i32).i(rows as i32);
        r.dispatch(v, &self.conv_step, &push, groups(channels, 256));
    }

    /// Gated DeltaNet gates over rows: g = -exp(a_log) * softplus(a + dt_bias), beta = sigmoid(b); a, b, g, beta
    /// [rows, heads].
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_gates(&self, r: &mut Rec, v: &Vk, a: u64, b: u64, a_log: u64, dt_bias: u64, g: u64, beta: u64, heads: usize, rows: usize) {
        let push = Push::new().ptr(a).ptr(b).ptr(a_log).ptr(dt_bias).ptr(g).ptr(beta).i(heads as i32).i(rows as i32);
        r.dispatch(v, &self.gdn_gates, &push, groups(rows * heads, 64));
    }

    /// Gated delta rule over `rows` tokens in order (l2-normalised q / k); qkv [rows, q | k | v], g / beta
    /// [rows, v_heads], state f32 [v_heads, dk, dv], out [rows, v_heads * dv].
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_step(&self, r: &mut Rec, v: &Vk, qkv: u64, g: u64, beta: u64, state: u64, out: u64, k_heads: usize, v_heads: usize, dk: usize, dv: usize, rows: usize) {
        let push = Push::new().ptr(qkv).ptr(g).ptr(beta).ptr(state).ptr(out).i(k_heads as i32).i(v_heads as i32).i(dk as i32).i(dv as i32).i(rows as i32);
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
