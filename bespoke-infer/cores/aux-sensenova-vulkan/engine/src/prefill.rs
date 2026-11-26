//! Batched prefill of a chunk of T prompt tokens through all 56 executions and the head, with the same math as
//! `Model::forward_token`. Projections use the W7.1 GEMM (`Gemm::record`, X/Y token-major f32); every other stage
//! uses the decode shader with `BATCH=1` specialization and one workgroup per (row, token). Recurrent GDN conv/state
//! advances t=0..T-1 inside one dispatch, so the state left behind is exactly T decode steps' worth.
//!
//! Nothing here changes the decode pipelines: adding trailing push fields and `BATCH=0` defaults keeps every decode
//! shader's offsets and math intact (LOG L-014 precedent, L-015).

use crate::attn::hadamard;
use crate::gemm::Gemm;
use crate::gpu::{Arena, Gpu, Place, Pipe, Push, Rec, Slice};
use crate::matvec::TensorRef;
use crate::pools::{KvKind, Pools};
use crate::weights::Weights;
use anyhow::{ensure, Result};
use std::sync::Arc;

const DIM: usize = 4096;
const PROJ: usize = 8192;
const FFN: usize = 12288;
const AH: usize = 16;          // q heads
const KH: usize = 4;           // kv heads
const HEAD: usize = 256;
const VH: usize = 32;          // GDN value heads
const KKH: usize = 16;         // GDN key heads
const STATE: usize = VH * 128 * 128;
const EPS: f32 = 1e-6;
const EXECUTIONS: usize = 56;
/// Sub-batch size for `--prefill-all-logits`: keeps the logits staging slice at ~32 MiB.
const HEAD_SUB: usize = 32;

/// Device scratch for one prefill chunk. Every buffer is `[T][width]` f32; `at(t)` is the row address.
#[derive(Clone, Copy)]
struct Buf {
    a_norm: Slice, a_qkv: Slice, a_q: Slice, a_gate: Slice, a_k: Slice, a_v: Slice,
    a_qnorm: Slice, a_qnorm_raw: Slice, a_knorm: Slice, a_knorm_raw: Slice,
    a_qrope: Slice, a_krope: Slice, a_qrot: Slice, a_krot: Slice, a_vrot: Slice,
    a_attn_rot: Slice, a_attn: Slice, a_gate_sig: Slice, a_gated: Slice,
    a_lin: Slice, a_res: Slice,
    g_norm: Slice, g_qkv: Slice, g_z: Slice,
    g_alpha: Slice, g_beta: Slice, g_sp: Slice, g_gate: Slice, g_bsig: Slice,
    g_conv_raw: Slice, g_conv_silu: Slice,
    g_qnorm: Slice, g_knorm: Slice, g_attn: Slice,
    g_gnorm: Slice, g_gnorm_raw: Slice, g_final: Slice, g_lin: Slice, g_res: Slice,
    f_norm: Slice, f_norm_raw: Slice, f_gate: Slice, f_up: Slice, f_swiglu: Slice,
    f_out: Slice,
    hidden: [Slice; 2], stream_a: Slice, stream_b: Slice,
    packed: [Slice; 2], branch: [Slice; 2], merged: Slice, leave: Slice,
    head_norm: Slice, head_raw: Slice, head_logits: Slice,
}

fn tref(w: &Weights, name: &str) -> TensorRef {
    let t = w.get(name);
    TensorRef {
        addr: t.addr,
        rows: *t.dims.last().expect("no dims"),
        cols: t.dims[0],
        row_bytes: t.bytes / *t.dims.last().expect("no dims"),
        ty: t.ty,
    }
}


pub struct Prefill<'a> {
    g: &'a Gpu,
    w: &'a Weights,
    pools: &'a Pools,
    gemm: Gemm<'a>,
    _arena: Arena,
    buf: Buf,
    _h_arena: Arena,
    h256s: Slice,
    h64s: Slice,
    norm4096: Arc<Pipe>,     // gdn_norm [4096], BATCH=1
    norm128: Arc<Pipe>,      // gdn_norm [128],  BATCH=1
    attn_norm: Arc<Pipe>,
    ffn_norm: Arc<Pipe>,
    split: Arc<Pipe>,
    qknorm: Arc<Pipe>,
    rope_q: Arc<Pipe>,
    rope_k: Arc<Pipe>,
    had256: Arc<Pipe>,
    had64: Arc<Pipe>,
    kvq: Arc<Pipe>,
    decode: Arc<Pipe>,
    attn_gate: Arc<Pipe>,
    attn_add: Arc<Pipe>,
    gates: Arc<Pipe>,
    step_decode: Arc<Pipe>,
    conv_decode: Arc<Pipe>,
    gdn_add: Arc<Pipe>,
    swiglu: Arc<Pipe>,
    route_decode: Arc<Pipe>,
    merge_decode: Arc<Pipe>,
    leave_decode: Arc<Pipe>,
    copy_decode: Arc<Pipe>,
}

impl<'a> Prefill<'a> {
    pub fn new(g: &'a Gpu, w: &'a Weights, pools: &'a Pools) -> Result<Prefill<'a>> {
        let t = pools.chunk as usize;
        let mut arena = Arena::new(Place::Device, 0);
        let mut b = |width: usize| arena.alloc(g, t * width * 4);
        let buf = Buf {
            a_norm: b(DIM)?, a_qkv: b(PROJ)?, a_q: b(DIM)?, a_gate: b(DIM)?,
            a_k: b(KH * HEAD)?, a_v: b(KH * HEAD)?,
            a_qnorm: b(DIM)?, a_qnorm_raw: b(DIM)?, a_knorm: b(KH * HEAD)?, a_knorm_raw: b(KH * HEAD)?,
            a_qrope: b(DIM)?, a_krope: b(KH * HEAD)?, a_qrot: b(DIM)?, a_krot: b(KH * HEAD)?,
            a_vrot: b(KH * HEAD)?, a_attn_rot: b(DIM)?, a_attn: b(DIM)?,
            a_gate_sig: b(DIM)?, a_gated: b(DIM)?, a_lin: b(DIM)?, a_res: b(DIM)?,
            g_norm: b(DIM)?, g_qkv: b(PROJ)?, g_z: b(DIM)?,
            g_alpha: b(VH)?, g_beta: b(VH)?, g_sp: b(VH)?, g_gate: b(VH)?, g_bsig: b(VH)?,
            g_conv_raw: b(PROJ)?, g_conv_silu: b(PROJ)?,
            g_qnorm: b(PROJ)?, g_knorm: b(PROJ)?, g_attn: b(VH * 128)?,
            g_gnorm: b(VH * 128)?, g_gnorm_raw: b(VH * 128)?, g_final: b(DIM)?,
            g_lin: b(DIM)?, g_res: b(DIM)?,
            f_norm: b(DIM)?, f_norm_raw: b(DIM)?, f_gate: b(FFN)?, f_up: b(FFN)?,
            f_swiglu: b(FFN)?, f_out: b(DIM)?,
            hidden: [b(DIM)?, b(DIM)?],
            stream_a: b(DIM)?, stream_b: b(DIM)?,
            packed: [b(4102)?, b(4102)?], branch: [b(DIM)?, b(DIM)?], merged: b(2 * DIM)?, leave: b(DIM)?,
            head_norm: b(DIM)?,
            head_raw: b(DIM)?,
            head_logits: arena.alloc(g, HEAD_SUB * 248320 * 4)?,
        };
        let mut h_arena = Arena::new(Place::Device, 0);
        let h256 = hadamard(256);
        let h64 = hadamard(64);
        let h256s = h_arena.alloc(g, h256.len() * 4)?;
        let h64s = h_arena.alloc(g, h64.len() * 4)?;
        h256s.write(0, &h256);
        h64s.write(0, &h64);
        Ok(Prefill {
            g, w, pools,
            gemm: Gemm::new(g)?,
            _arena: arena,
            buf,
            _h_arena: h_arena,
            h256s, h64s,
            norm4096: g.pipe("gdn_norm", &[4096, 1])?,
            norm128: g.pipe("gdn_norm", &[128, 1])?,
            attn_norm: g.pipe("attn_norm", &[1])?,
            ffn_norm: g.pipe("ffn_norm", &[])?,
            split: g.pipe("attn_split", &[1])?,
            qknorm: g.pipe("attn_qknorm", &[256, 1])?,
            rope_q: g.pipe("attn_rope", &[16, 1])?,
            rope_k: g.pipe("attn_rope", &[4, 1])?,
            had256: g.pipe("attn_hadamard", &[256, 1])?,
            had64: g.pipe("attn_hadamard", &[64, 1])?,
            kvq: g.pipe("attn_kvq", &[1])?,
            decode: g.pipe("attn_decode", &[1])?,
            attn_gate: g.pipe("attn_gate", &[1])?,
            attn_add: g.pipe("attn_add", &[1])?,
            gates: g.pipe("gdn_gates", &[1])?,
            step_decode: g.pipe("gdn_step", &[])?,
            conv_decode: g.pipe("gdn_conv", &[])?,
            gdn_add: g.pipe("gdn_add", &[1])?,
            swiglu: g.pipe("ffn_swiglu", &[1])?,
            route_decode: g.pipe("mhc_route", &[])?,
            merge_decode: g.pipe("mhc_merge", &[])?,
            leave_decode: g.pipe("mhc_leave", &[])?,
            copy_decode: g.pipe("copy_rows", &[])?,
        })
    }

    /// Upload T dequantized embedding rows into hidden[0]; returns its address.
    pub fn embed(&self, tokens: &[u32]) -> Result<u64> {
        ensure!(tokens.len() <= self.pools.chunk as usize, "chunk longer than pool chunk");
        use bespoke_sdk_weights::gguf::GgmlType;
        use bespoke_sdk_weights::gguf_dequant::dequant;
        for (t, &tok) in tokens.iter().enumerate() {
            let mut x = vec![0f32; DIM];
            dequant(GgmlType::Q8_0, self.w.embd_row(tok as usize)?, &mut x)?;
            self.buf.hidden[0].write(t * DIM, &x);
        }
        Ok(self.buf.hidden[0].addr)
    }

    /// Full-attention half. Returns `a_res` when `add_residual`, else the bare sublayer output (`a_lin`).
    fn attn(&self, rec: &mut Rec, layer: usize, pos0: usize, t: usize, x: u64, add_residual: bool) -> Result<u64> {
        let b = &self.buf;
        let p = format!("blk.{}.", Weights::physical_block(layer));
        let wnorm = self.w.get(&format!("{p}attn_norm.weight"));
        let wq = tref(self.w, &format!("{p}attn_q.weight"));
        let wk = tref(self.w, &format!("{p}attn_k.weight"));
        let wv = tref(self.w, &format!("{p}attn_v.weight"));
        let wqnorm = self.w.get(&format!("{p}attn_q_norm.weight"));
        let wknorm = self.w.get(&format!("{p}attn_k_norm.weight"));
        let wo = tref(self.w, &format!("{p}attn_output.weight"));
        let (_, k_off) = self.pools.kv_offset(layer, KvKind::K, 0)?;
        let (_, v_off) = self.pools.kv_offset(layer, KvKind::V, 0)?;
        let kpool = self.pools.kv[0].at(k_off);
        let vpool = self.pools.kv[1].at(v_off);

        let np = Push::new().p(x).p(wnorm.addr).p(b.a_norm.addr).f(EPS).u(0).u(1);
        rec.dispatch(self.g, &self.attn_norm, &np, (1, t as u32, 1));
        self.gemm.record(rec, &wq, b.a_norm.addr, b.a_qkv.addr, t)?;
        self.gemm.record(rec, &wk, b.a_norm.addr, b.a_k.addr, t)?;
        self.gemm.record(rec, &wv, b.a_norm.addr, b.a_v.addr, t)?;
        let sp = Push::new().p(b.a_qkv.addr).p(b.a_q.addr).p(b.a_gate.addr).u(0).u(1);
        rec.dispatch(self.g, &self.split, &sp, (DIM as u32 / 64, t as u32, 1));

        let qnp = Push::new().p(b.a_q.addr).p(wqnorm.addr).p(b.a_qnorm.addr).p(b.a_qnorm_raw.addr)
            .f(EPS).u(0).u(AH as u32).u(1);
        rec.dispatch(self.g, &self.qknorm, &qnp, (AH as u32, t as u32, 1));
        let knp = Push::new().p(b.a_k.addr).p(wknorm.addr).p(b.a_knorm.addr).p(b.a_knorm_raw.addr)
            .f(EPS).u(0).u(KH as u32).u(1);
        rec.dispatch(self.g, &self.qknorm, &knp, (KH as u32, t as u32, 1));

        let theta = 1e7f64.powf(-2.0 / 64.0) as f32;
        let rp = Push::new().p(b.a_qnorm.addr).p(b.a_qrope.addr).u(pos0 as u32)
            .f(0.5).f(1.0).f(1.0).f(theta).f(14.0).f(22.0).u(0).u(1);
        rec.dispatch(self.g, &self.rope_q, &rp, (AH as u32, t as u32, 1));
        let kr = Push::new().p(b.a_knorm.addr).p(b.a_krope.addr).u(pos0 as u32)
            .f(0.5).f(1.0).f(1.0).f(theta).f(14.0).f(22.0).u(0).u(1);
        rec.dispatch(self.g, &self.rope_k, &kr, (KH as u32, t as u32, 1));

        let qh = Push::new().p(b.a_qrope.addr).p(self.h256s.addr).p(b.a_qrot.addr).u(0).u(1);
        rec.dispatch(self.g, &self.had256, &qh, (AH as u32, t as u32, 1));
        let kh = Push::new().p(b.a_krope.addr).p(self.h256s.addr).p(b.a_krot.addr).u(0).u(1);
        rec.dispatch(self.g, &self.had256, &kh, (KH as u32, t as u32, 1));
        let vh = Push::new().p(b.a_v.addr).p(self.h64s.addr).p(b.a_vrot.addr).u(0).u(1);
        rec.dispatch(self.g, &self.had64, &vh, (KH as u32, t as u32, 1));

        let kp = Push::new().p(b.a_krot.addr).p(b.a_vrot.addr).p(kpool).p(vpool).u(pos0 as u32).u(0).u(1);
        rec.dispatch(self.g, &self.kvq, &kp, (1, t as u32, 1));
        let ap = Push::new().p(b.a_qrot.addr).p(kpool).p(vpool).p(b.a_attn_rot.addr)
            .u(pos0 as u32).f(1.0 / AH as f32).u(0).u(1);
        rec.dispatch(self.g, &self.decode, &ap, (AH as u32, t as u32, 1));
        let ah = Push::new().p(b.a_attn_rot.addr).p(self.h64s.addr).p(b.a_attn.addr).u(0).u(1);
        rec.dispatch(self.g, &self.had64, &ah, (AH as u32, t as u32, 1));

        let gp = Push::new().p(b.a_gate.addr).p(b.a_attn.addr).p(b.a_gate_sig.addr).p(b.a_gated.addr).u(0).u(1);
        rec.dispatch(self.g, &self.attn_gate, &gp, (DIM as u32 / 64, t as u32, 1));
        self.gemm.record(rec, &wo, b.a_gated.addr, b.a_lin.addr, t)?;
        if !add_residual {
            return Ok(b.a_lin.addr);
        }
        let rp = Push::new().p(b.a_lin.addr).p(x).p(b.a_res.addr).u(0).u(1);
        rec.dispatch(self.g, &self.attn_add, &rp, (DIM as u32 / 64, t as u32, 1));
        Ok(b.a_res.addr)
    }

    /// GDN half. Conv and gated-delta state advance t=0..T-1 in shader loops (same order as decode).
    fn gdn(&self, rec: &mut Rec, layer: usize, t: usize, x: u64, add_residual: bool) -> Result<u64> {
        let b = &self.buf;
        let p = format!("blk.{}.", Weights::physical_block(layer));
        let wnorm = self.w.get(&format!("{p}attn_norm.weight"));
        let wqkv = tref(self.w, &format!("{p}attn_qkv.weight"));
        let wz = tref(self.w, &format!("{p}attn_gate.weight"));
        let wbeta = tref(self.w, &format!("{p}ssm_beta.weight"));
        let walpha = tref(self.w, &format!("{p}ssm_alpha.weight"));
        let wconv = self.w.get(&format!("{p}ssm_conv1d.weight"));
        let wdt = self.w.get(&format!("{p}ssm_dt.bias"));
        let wa = self.w.get(&format!("{p}ssm_a"));
        let wsnorm = self.w.get(&format!("{p}ssm_norm.weight"));
        let wsout = tref(self.w, &format!("{p}ssm_out.weight"));
        let slot = self.pools.gdn_slot(layer)?;
        let state = self.pools.gdn_state.sub(slot * STATE * 4, STATE * 4);
        let conv = self.pools.gdn_conv.sub(slot * self.pools.conv_bytes, self.pools.conv_bytes);

        let norm = Push::new().p(x).p(wnorm.addr).p(b.g_norm.addr).p(0).f(EPS).u(1).u(1).u(0).p(0).p(0).u(0);
        rec.dispatch(self.g, &self.norm4096, &norm, (t as u32, 1, 1));
        self.gemm.record(rec, &wqkv, b.g_norm.addr, b.g_qkv.addr, t)?;
        self.gemm.record(rec, &wz, b.g_norm.addr, b.g_z.addr, t)?;
        self.gemm.record(rec, &walpha, b.g_norm.addr, b.g_alpha.addr, t)?;
        self.gemm.record(rec, &wbeta, b.g_norm.addr, b.g_beta.addr, t)?;

        let gp = Push::new().p(b.g_alpha.addr).p(b.g_beta.addr).p(wdt.addr).p(wa.addr)
            .p(b.g_sp.addr).p(b.g_gate.addr).p(b.g_bsig.addr).u(VH as u32).u(VH as u32);
        rec.dispatch(self.g, &self.gates, &gp, (1, t as u32, 1));

        // Conv state and delta-rule state are recurrent: one decode-style dispatch per token, in order.
        for ti in 0..t {
            let off = ti * PROJ * 4;
            let cp = Push::new().p(conv.addr).p(b.g_qkv.at(off)).p(wconv.addr)
                .p(b.g_conv_raw.at(off)).p(b.g_conv_silu.at(off)).u(PROJ as u32);
            rec.dispatch(self.g, &self.conv_decode, &cp, (PROJ as u32 / 64, 1, 1));
        }
        // q and k start at word 0 / 2048 of the 8192-wide conv output: 64 rows of 128 per token.
        for (src, dst) in [(b.g_conv_silu.addr, b.g_qnorm.addr), (b.g_conv_silu.at(2048 * 4), b.g_knorm.addr)] {
            let np = Push::new().p(src).p(0).p(dst).p(0).f(EPS).u(0).u(0).u(0).p(0).p(0).u(64);
            rec.dispatch(self.g, &self.norm128, &np, (KKH as u32, t as u32, 1));
        }

        for ti in 0..t {
            let sp = Push::new().p(state.addr).p(b.g_qnorm.at(ti * PROJ * 4))
                .p(b.g_knorm.at(ti * PROJ * 4))
                .p(b.g_conv_silu.at(ti * PROJ * 4 + 4096 * 4))
                .p(b.g_gate.at(ti * VH * 4)).p(b.g_bsig.at(ti * VH * 4))
                .p(b.g_attn.at(ti * DIM * 4));
            rec.dispatch(self.g, &self.step_decode, &sp, (VH as u32 * 128 / 64, 1, 1));
        }

        let np = Push::new().p(b.g_attn.addr).p(wsnorm.addr).p(b.g_gnorm.addr).p(b.g_z.addr)
            .f(EPS).u(1).u(1).u(1).p(b.g_final.addr).p(b.g_gnorm_raw.addr).u(VH as u32);
        rec.dispatch(self.g, &self.norm128, &np, (VH as u32, t as u32, 1));
        self.gemm.record(rec, &wsout, b.g_final.addr, b.g_lin.addr, t)?;
        if !add_residual {
            return Ok(b.g_lin.addr);
        }
        let ap = Push::new().p(b.g_lin.addr).p(x).p(b.g_res.addr).u(DIM as u32).u(DIM as u32);
        rec.dispatch(self.g, &self.gdn_add, &ap, (DIM as u32 / 64, t as u32, 1));
        Ok(b.g_res.addr)
    }

    /// Dense FFN half. Returns `hidden` (with residual) or bare `f_out` (mHC merge consumes it).
    fn ffn(&self, rec: &mut Rec, layer: usize, t: usize, x: u64, dst: Slice, add_residual: bool) -> Result<u64> {
        let b = &self.buf;
        let p = format!("blk.{}.", Weights::physical_block(layer));
        let wn = self.w.get(&format!("{p}post_attention_norm.weight"));
        let wg = tref(self.w, &format!("{p}ffn_gate.weight"));
        let wu = tref(self.w, &format!("{p}ffn_up.weight"));
        let wd = tref(self.w, &format!("{p}ffn_down.weight"));

        let np = Push::new().p(x).p(wn.addr).p(b.f_norm.addr).p(b.f_norm_raw.addr).f(EPS);
        rec.dispatch(self.g, &self.ffn_norm, &np, (t as u32, 1, 1));
        self.gemm.record(rec, &wg, b.f_norm.addr, b.f_gate.addr, t)?;
        self.gemm.record(rec, &wu, b.f_norm.addr, b.f_up.addr, t)?;
        let sp = Push::new().p(b.f_gate.addr).p(b.f_up.addr).p(b.f_swiglu.addr).u(FFN as u32).u(FFN as u32);
        rec.dispatch(self.g, &self.swiglu, &sp, (FFN as u32 / 64, t as u32, 1));
        self.gemm.record(rec, &wd, b.f_swiglu.addr, b.f_out.addr, t)?;
        if !add_residual {
            return Ok(b.f_out.addr);
        }
        let ap = Push::new().p(b.f_out.addr).p(x).p(dst.addr).u(DIM as u32).u(DIM as u32);
        rec.dispatch(self.g, &self.gdn_add, &ap, (DIM as u32 / 64, t as u32, 1));
        Ok(dst.addr)
    }


    /// One mHC execution: route → bare sublayer → merge, twice, with kind 2 averaging both streams.
    fn mhc_layer(&self, rec: &mut Rec, layer: usize, pos0: usize, t: usize, x: u64, reset: bool) -> Result<u64> {
        let b = &self.buf;
        // Route/merge are recurrent through the two streams, so they run token by token with the decode
        // pipelines. The wrapped sublayers are independent per token and run as one batched call each.
        for ti in 0..t {
            let so = ti * DIM * 4;
            let po = ti * 4102 * 4;
            let (sa, sb) = (b.stream_a.at(so), b.stream_b.at(so));
            if reset {
                for dst in [sa, sb] {
                    let cp = Push::new().p(x + so as u64).p(dst).u(DIM as u32).u(DIM as u32).u(DIM as u32);
                    rec.dispatch(self.g, &self.copy_decode, &cp, (DIM as u32 / 64, 1, 1));
                }
            }
            let p = format!("blk.{}.mhc_attn.", Weights::physical_block(layer));
            let rp = Push::new().p(sa).p(sb).p(self.w.get(&format!("{p}weight")).addr)
                .p(self.w.get(&format!("{p}bias")).addr).p(b.packed[0].at(po));
            rec.dispatch(self.g, &self.route_decode, &rp, (1, 1, 1));
            let cp = Push::new().p(b.packed[0].at(po)).p(b.branch[0].at(so))
                .u(DIM as u32).u(DIM as u32).u(DIM as u32);
            rec.dispatch(self.g, &self.copy_decode, &cp, (DIM as u32 / 64, 1, 1));
        }
        let sub_a = if self.pools.gdn_slot(layer).is_ok() {
            self.gdn(rec, layer, t, b.branch[0].addr, false)?
        } else {
            self.attn(rec, layer, pos0, t, b.branch[0].addr, false)?
        };
        for ti in 0..t {
            let so = ti * DIM * 4;
            let (sa, sb) = (b.stream_a.at(so), b.stream_b.at(so));
            let mp = Push::new().p(sa).p(sb).p(sub_a + so as u64)
                .p(b.packed[0].at(ti * 4102 * 4)).p(b.merged.at(ti * 2 * DIM * 4));
            rec.dispatch(self.g, &self.merge_decode, &mp, (DIM as u32 / 64, 1, 1));
            for (src, dst) in [(b.merged.at(ti * 2 * DIM * 4), sa), (b.merged.at(ti * 2 * DIM * 4 + DIM * 4), sb)] {
                let cp = Push::new().p(src).p(dst).u(DIM as u32).u(DIM as u32).u(DIM as u32);
                rec.dispatch(self.g, &self.copy_decode, &cp, (DIM as u32 / 64, 1, 1));
            }
        }
        for ti in 0..t {
            let so = ti * DIM * 4;
            let p = format!("blk.{}.mhc_ffn.", Weights::physical_block(layer));
            let rp = Push::new().p(b.stream_a.at(so)).p(b.stream_b.at(so))
                .p(self.w.get(&format!("{p}weight")).addr).p(self.w.get(&format!("{p}bias")).addr)
                .p(b.packed[1].at(ti * 4102 * 4));
            rec.dispatch(self.g, &self.route_decode, &rp, (1, 1, 1));
            let cp = Push::new().p(b.packed[1].at(ti * 4102 * 4)).p(b.branch[1].at(so))
                .u(DIM as u32).u(DIM as u32).u(DIM as u32);
            rec.dispatch(self.g, &self.copy_decode, &cp, (DIM as u32 / 64, 1, 1));
        }
        let sub_b = self.ffn(rec, layer, t, b.branch[1].addr, b.hidden[1], false)?;
        for ti in 0..t {
            let so = ti * DIM * 4;
            let (sa, sb) = (b.stream_a.at(so), b.stream_b.at(so));
            let mp = Push::new().p(sa).p(sb).p(sub_b + so as u64)
                .p(b.packed[1].at(ti * 4102 * 4)).p(b.merged.at(ti * 2 * DIM * 4));
            rec.dispatch(self.g, &self.merge_decode, &mp, (DIM as u32 / 64, 1, 1));
            for (src, dst) in [(b.merged.at(ti * 2 * DIM * 4), sa), (b.merged.at(ti * 2 * DIM * 4 + DIM * 4), sb)] {
                let cp = Push::new().p(src).p(dst).u(DIM as u32).u(DIM as u32).u(DIM as u32);
                rec.dispatch(self.g, &self.copy_decode, &cp, (DIM as u32 / 64, 1, 1));
            }
            if layer == 27 || layer == 51 {
                let lp = Push::new().p(sa).p(sb).p(b.leave.at(so));
                rec.dispatch(self.g, &self.leave_decode, &lp, (DIM as u32 / 64, 1, 1));
            }
        }
        if layer == 27 || layer == 51 { Ok(b.leave.addr) } else { Ok(b.stream_a.addr) }
    }

    /// Batch one execution. `x` is `[T][4096]`; returns the next `[T][4096]`.
    pub fn exec(&self, rec: &mut Rec, exec: usize, pos0: usize, t: usize, x: u64) -> Result<u64> {
        ensure!(t > 0 && t <= self.pools.chunk as usize, "bad prefill T {t}");
        let out = self.buf.hidden[exec % 2];
        if (4..52).contains(&exec) {
            self.mhc_layer(rec, exec, pos0, t, x, exec == 4 || exec == 28)
        } else {
            let residual = if self.pools.gdn_slot(exec).is_ok() {
                self.gdn(rec, exec, t, x, true)?
            } else {
                self.attn(rec, exec, pos0, t, x, true)?
            };
            self.ffn(rec, exec, t, residual, out, true)
        }
    }

    /// Final hidden address (`[T][4096]`) after all executions.
    pub fn final_hidden(&self) -> u64 {
        self.buf.hidden[(EXECUTIONS - 1) % 2].addr
    }

    /// Host-visible staging slice for batched head logits (`[HEAD_SUB][248320]`).
    pub fn head_logits(&self) -> Slice {
        self.buf.head_logits
    }

    /// Record `output_norm` + `output.weight` GEMM for rows `[start, start+n)` of a prefilled chunk.
    pub fn head_batch(&self, rec: &mut Rec, hidden_base: u64, start: usize, n: usize) -> Result<()> {
        ensure!(n > 0 && n <= HEAD_SUB, "bad head sub-batch {n}");
        let wn = self.w.get("output_norm.weight");
        let wt = tref(self.w, "output.weight");
        let np = Push::new().p(hidden_base + (start * DIM * 4) as u64).p(wn.addr)
            .p(self.buf.head_norm.addr).p(self.buf.head_raw.addr).f(EPS);
        rec.dispatch(self.g, &self.ffn_norm, &np, (n as u32, 1, 1));
        self.gemm.record(rec, &wt, self.buf.head_norm.addr, self.buf.head_logits.addr, n)
    }

}
