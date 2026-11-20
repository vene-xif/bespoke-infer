//! Batched prefill for Flash Next (kernels in `kernels/prefill.cu`): a ubatch of T tokens goes through every layer
//! at once. Same math as the decode step (checked against it); tensor-core GEMMs where the decode path uses GEMVs.

use crate::flashnext::{cfg1, dget, tmp, Desc, Engine, Exl3Dev, P};
use anyhow::{anyhow, ensure, Result};
use cudarc::driver::{CudaFunction, CudaModule, CudaSlice, DevicePtr, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;
use std::sync::Arc;
use std::collections::HashMap;

#[derive(Clone)]
pub struct PrefillKernels {
    _module: Arc<CudaModule>,
    rot_in: CudaFunction,
    rot_out: CudaFunction,
    gemm: CudaFunction,
    dense: CudaFunction,
    dense_f32: CudaFunction,
    dense2: CudaFunction,
    /// dense_gemm2 on bf16 weights (wtype 1, WORKPLAN Q2: router / gates exactly as stored).
    dense2_bf: CudaFunction,
    gdn2: CudaFunction,
    gdn_prep: CudaFunction,
    gdn_seq3: CudaFunction,
    gdnc_prep: CudaFunction,
    gdnc_scan: CudaFunction,
    attn2: CudaFunction,
    /// Tiled tensor-core attention (cuda LOG L-052): default; BESPOKE_PF_ATTN=3 / 2 / 1 for the per-row kernels.
    attn_tile: Option<CudaFunction>,
    attn_tile_cq: Option<CudaFunction>,
    attn_bitmap: CudaFunction,
    gdn_norm: CudaFunction,
    dense_reduce: CudaFunction,
    hc_mix: CudaFunction,
    hc_reduce_dn: CudaFunction,
    hc_inject: CudaFunction,
    hc_inject_norm: CudaFunction,
    attn_q8: CudaFunction,
    conv4_par: CudaFunction,
    conv4_state: CudaFunction,
    hc_norm16: CudaFunction,
    hc_norm16_v: CudaFunction,
    hs_absmax: CudaFunction,
    conv4: CudaFunction,
    gdn: CudaFunction,
    attn_prep: CudaFunction,
    /// RoPE angle table per row (cuda LOG L-056); unused with BESPOKE_PF_ROPE_TAB=0.
    rope_cs: CudaFunction,
    attn: CudaFunction,
    qsa_rows: CudaFunction,
    qsa_blocks: CudaFunction,
    qsa_score: CudaFunction,
    qsa_score_tc: CudaFunction,
    qsa_select: CudaFunction,
    route: CudaFunction,
    route_w: CudaFunction,
    rot_in_g: CudaFunction,
    rot_out_g: CudaFunction,
    /// Elements per rotation block: 512 for the warp kernels (`*_w`, 4 chunks of 128 per block; default), 128 for the
    /// shared-memory originals (BESPOKE_ROT_W=0). Bit-identical results (cuda LOG L-048).
    rot_span: usize,
    gemm_g: CudaFunction,
    swiglu: CudaFunction,
    gu_chain: Option<CudaFunction>,
    combine: CudaFunction,
    ple_gate: CudaFunction,
    ple_conv: CudaFunction,
    combine_chunk: CudaFunction,
    combine_csr: CudaFunction,
    stats_sq: CudaFunction,
    hess: CudaFunction,
    add_shared: CudaFunction,
    /// EXL3 GEMM v2 (mma, weights decoded into fragments; flashnext module). BESPOKE_PF_GEMM=1: the old one.
    gemm2: Option<CudaFunction>,
    gemm2_t128: Option<CudaFunction>,
    gemm3: Option<CudaFunction>,
    gemm2_g: Option<CudaFunction>,
    gemm2_gu: Option<CudaFunction>,
    /// The grouped expert GEMMs are the 8-warp ones (BESPOKE_PF_GRP8, L-096): 128 columns a block.
    grp8: bool,
    dense3: Option<CudaFunction>,
    dense3h: Option<CudaFunction>,
    /// SD6: dense_gemm3h pipelined (f16 weights)
    dense3hp: Option<CudaFunction>,
    /// SD6: dense3hp with the HC inject GEMM on the same x tiles
    dense3hpi: Option<CudaFunction>,
    /// SD6: the 128-token-tile variants (dense_gemm3hp2, _inj)
    dense3hp2: Option<(CudaFunction, CudaFunction)>,
    hc_upmix: Option<CudaFunction>,
}

/// L-211: staging copies alive at once during a pass — the current layer's and, with the prefetch (K.2b), the next
/// streamed layer's. Counted once before; the f16 copy's size hid it until the records-only staging.
fn kv_stage_copies() -> usize {
    if std::env::var("BESPOKE_KV_PREFETCH").as_deref() == Ok("0") { 1 } else { 2 }
}

/// The per-layer f16 weight copies' budget (prefill.rs w16; BESPOKE_PF_W16_MIB, default 28: a layer's two HCs, 26.4 MB).
fn pf_w16_budget() -> usize {
    std::env::var("BESPOKE_PF_W16_MIB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(28) << 20
}

/// SD7: gdnc_scan's fused gated-norm arguments (device pointers; out null = write oraw).
struct GdnNorm {
    z: u64,
    nw: u64,
    wtype: i32,
    eps: f32,
    out: u64,
    out_h: u64,
    inv: u64,
}

/// gdnc_scan's dynamic shared memory (kernels/prefill.cu GDNC_SMEM) and the chunked scan's super-block (tokens).
const GDNC_SMEM: u32 = 2 * (4 * 32 * 136) * 2 + 2 * 32 * 16 + 32 * 132 * 4 + 4 * 32 * 40 * 2 + 8 * 32 * 4;
const GDNC_SB: usize = 2048;

impl PrefillKernels {
    pub fn load(ctx: &Arc<cudarc::driver::CudaContext>) -> Result<PrefillKernels> {
        let m = ctx.load_module(Ptx::from_binary(crate::cubins::PREFILL.to_vec()))?;
        crate::flashnext::rope_yarn_set(&m, &ctx.default_stream())?;
        crate::flashnext::kvq8_set(&m, &ctx.default_stream())?;
        let f = |n: &str| m.load_function(n);
        let gdn = f("gdn_seq")?;
        // The GDN scan keeps a 128 x 128 f32 state (64 KiB) in shared memory.
        gdn.set_attribute(cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 65536)?;
        let (combine_chunk, add_shared) = (f("moe_combine_chunk")?, f("moe_add_shared")?);
        let combine_csr = f("moe_combine_csr")?;
        let stats_sq = f("moe_stats_sq")?;
        let hess = f("hess_accum")?;
        let gemm3 = if std::env::var("BESPOKE_PF_GEMM").as_deref() == Ok("1") {
            None
        } else {
            let fm = ctx.load_module(Ptx::from_binary(crate::cubins::FLASHNEXT.to_vec()))?;
            Some(fm.load_function("exl3_gemm3")?)
        };
        let (gemm2, gemm2_g, gemm2_gu, (dense3, dense3h, dense3hp, dense3hpi, dense3hp2), grp8, hc_upmix) = if std::env::var("BESPOKE_PF_GEMM").as_deref() == Ok("1") {
            (None, None, None, (None, None, None, None, None), false, None)
        } else {
            let fm = ctx.load_module(Ptx::from_binary(crate::cubins::FLASHNEXT.to_vec()))?;
            // BESPOKE_PF_H16ACC=1 (N.3f): the dense EXL3 GEMM accumulates each 64-k slab in f16 (2x mma rate).
            // BESPOKE_PF_G2LB=1 (L-082): the f32 kernel capped at 64 registers, 8 blocks per SM.
            let g2name = if std::env::var("BESPOKE_PF_H16ACC").as_deref() == Ok("1") {
                "exl3_gemm2h"
            } else if std::env::var("BESPOKE_PF_G2LB").as_deref() == Ok("1") {
                "exl3_gemm2_lb8"
            } else {
                "exl3_gemm2"
            };
            // L-087: the dense GEMM stages its trellis words in shared memory (default; −3.8 %, identical); the
            // grouped expert GEMMs lose occupancy that way (+4–5 %) and keep the register prefetch.
            // BESPOKE_PF_G2SW=0 off, =all also the grouped kernels.
            let swv = std::env::var("BESPOKE_PF_G2SW").ok();
            let sw = g2name == "exl3_gemm2" && swv.as_deref() != Some("0");
            // L-095: the staged-word dense kernel with 8 warps a block (default; BESPOKE_PF_G2W8=0 the 4-warp one).
            let w8 = sw && std::env::var("BESPOKE_PF_G2W8").as_deref() != Ok("0");
            let g2name = if w8 { "exl3_gemm2_sw8" } else if sw { "exl3_gemm2_sw" } else { g2name };
            let hx = if g2name == "exl3_gemm2h" { "h" } else if sw && swv.as_deref() == Some("all") { "_sw" } else { "" };
            let grp8 = hx.is_empty() && std::env::var("BESPOKE_PF_GRP8").as_deref() != Ok("0");
            let hx = if grp8 { "8" } else { hx };
            (Some(fm.load_function(g2name)?), Some(fm.load_function(&format!("exl3_gemm2_grouped{hx}"))?),
             Some(fm.load_function(&format!("exl3_gemm2_grouped_gu{hx}"))?), (Some(fm.load_function("dense_gemm3")?), Some(fm.load_function("dense_gemm3h")?), Some(fm.load_function("dense_gemm3hp")?), Some(fm.load_function("dense_gemm3hp_inj")?),
              Some((fm.load_function("dense_gemm3hp2")?, fm.load_function("dense_gemm3hp2_inj")?))), grp8,
             // L-098: the HC up projection fused with the mix (default; BESPOKE_PF_UPMIX=0 off).
             (std::env::var("BESPOKE_PF_UPMIX").as_deref() != Ok("0")).then(|| fm.load_function("hc_upmix")).transpose()?)
        };
        let rot_w = std::env::var("BESPOKE_ROT_W").as_deref() != Ok("0");
        let rw = |name: &str| if rot_w { format!("{name}_w") } else { name.to_owned() };
        Ok(PrefillKernels {
            rot_span: if rot_w { 512 } else { 128 },
            combine_chunk,
            combine_csr,
            stats_sq,
            hess,
            add_shared,
            gemm2,
            gemm2_t128: if std::env::var("BESPOKE_PF_G2T").as_deref() == Ok("128") {
                let fm = ctx.load_module(Ptx::from_binary(crate::cubins::FLASHNEXT.to_vec()))?;
                Some(fm.load_function("exl3_gemm2_sw4t")?)
            } else {
                None
            },
            gemm3,
            gemm2_g,
            gemm2_gu,
            grp8,
            dense3,
            dense3h,
            dense3hp,
            dense3hpi,
            dense3hp2,
            hc_upmix,
            rot_in: f(&rw("rot_rows_in"))?,
            rot_out: f(&rw("rot_rows_out"))?,
            gemm: f("exl3_gemm")?,
            dense: f("dense_gemm")?,
            dense_f32: f("dense_gemm_f32")?,
            dense2: f("dense_gemm2")?,
            dense2_bf: f("dense_gemm2_bf")?,
            gdn2: f("gdn_seq2")?,
            gdn_prep: f("gdn_prep")?,
            gdn_seq3: f("gdn_seq3")?,
            // Strata's gdn_tc_prep: the chunk's Gram products on the tensor cores (BESPOKE_PF_GDN_TC=0: the FFMA form)
            gdnc_prep: f(if std::env::var("BESPOKE_PF_GDN_TC").as_deref() == Ok("0") { "gdnc_prep" } else { "gdnc_prep_tc" })?,
            gdnc_scan: {
                let g = f("gdnc_scan")?;
                // 2 x k / q images + scalars, v, T / P (kernels/prefill.cu GDNC_SMEM).
                g.set_attribute(cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, GDNC_SMEM as i32)?;
                g
            },
            attn2: f(if std::env::var("BESPOKE_PF_ATTN").as_deref() == Ok("2") { "attn_rows2" } else { "attn_rows3" })?,
            attn_tile: if matches!(std::env::var("BESPOKE_PF_ATTN").as_deref(), Ok("3") | Ok("2") | Ok("1")) { None } else { Some(f("attn_tile")?) },
            // Union-compacted key walk for the selected (sparse) rows (cuda LOG L-097), default on; BESPOKE_PF_ATTN_CQ=0: windows.
            attn_tile_cq: if std::env::var("BESPOKE_PF_ATTN_CQ").as_deref() == Ok("0") { None } else { Some(f("attn_tile_cq")?) },
            attn_bitmap: f("attn_bitmap")?,
            gdn_norm: f("gdn_norm_rows")?,
            dense_reduce: f("dense_reduce")?,
            hc_mix: f("hc_mix_rows")?,
            hc_reduce_dn: f("hc_reduce_dn")?,
            hc_inject: f("hc_inject_rows")?,
            hc_inject_norm: f("hc_inject_norm_rows")?,
            // attn_q8b: the int8 codes to f16 by byte permute + subtract (same values; BESPOKE_PF_ATTN_Q8B=0: attn_q8)
            attn_q8: f(if std::env::var("BESPOKE_PF_ATTN_Q8B").as_deref() == Ok("0") { "attn_q8" } else { "attn_q8b" })?,
            hc_norm16: f("hc_norm16_rows")?,
            hc_norm16_v: f("hc_norm16_v")?,
            hs_absmax: f("hs_absmax")?,
            conv4: f("conv4_seq")?,
            conv4_par: f("conv4_par")?,
            conv4_state: f("conv4_state")?,
            gdn,
            attn_prep: f("attn_prep_rows")?,
            rope_cs: f("rope_cs_rows")?,
            attn: f("attn_rows")?,
            qsa_rows: f("qsa_rows")?,
            qsa_blocks: f("qsa_blocks")?,
            qsa_score: f("qsa_score_rows")?,
            qsa_score_tc: f("qsa_score_tc")?,
            qsa_select: match std::env::var("BESPOKE_QSA_SEL").as_deref() {
                Ok("1") => f("qsa_select_rows")?,
                Ok("2") => ctx.load_module(Ptx::from_binary(crate::cubins::FLASHNEXT.to_vec()))?.load_function("qsa_select_rows2")?,
                _ => ctx.load_module(Ptx::from_binary(crate::cubins::FLASHNEXT.to_vec()))?.load_function("qsa_select_rows3")?,
            },
            route: f("route_rows")?,
            route_w: f("route_rows_w")?,
            rot_in_g: f(&rw("rot_rows_in_g"))?,
            rot_out_g: f(&rw("rot_rows_out_g"))?,
            gemm_g: f("exl3_gemm_grouped")?,
            swiglu: f("swiglu_flat")?,
            gu_chain: if rot_w { Some(f("gu_swiglu_rot_g_w")?) } else { None },
            combine: f("moe_combine_rows")?,
            ple_gate: f("ple_gate_rows")?,
            ple_conv: f("ple_conv_seq")?,
            _module: m,
        })
    }
}

fn g3(x: usize, y: usize, z: usize, threads: u32, smem: u32) -> LaunchConfig {
    LaunchConfig { grid_dim: (x as u32, y as u32, z as u32), block_dim: (threads, 1, 1), shared_mem_bytes: smem }
}

fn g2(x: usize, y: usize, threads: u32, smem: u32) -> LaunchConfig {
    LaunchConfig { grid_dim: (x as u32, y as u32, 1), block_dim: (threads, 1, 1), shared_mem_bytes: smem }
}

fn flat(n: usize) -> LaunchConfig {
    LaunchConfig { grid_dim: ((n as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }
}

/// Work item of the grouped GEMM (matches `struct Work`).
#[repr(C)]
#[derive(Clone, Copy)]
struct Work {
    desc: i32,
    row0: i32,
    rows: i32,
    pad: i32,
}

fn bytes<T: Copy>(v: &[T]) -> Vec<u8> {
    let n = std::mem::size_of_val(v);
    // SAFETY: plain-data repr(C) structs / ints.
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, n) }.to_vec()
}

impl<'a> Engine<'a> {
    /// y[T, n] = x[T, k] · W for one dense EXL3 linear (tensor cores).
    fn exl3_rows(&self, name: &str, x: &CudaSlice<f32>, t: usize) -> Result<CudaSlice<f32>> {
        // Few rows (speculative verify): the multi-row decode GEMV reads each weight once without 64-row tiles.
        if t <= 8 && std::env::var("BESPOKE_SMALL_T").as_deref() != Ok("0") {
            return self.lin_rows(name, x, t);
        }
        if let Some(g) = self.gg_lin.get(name) {
            return self.gg_rows_gemm(name, g, x, t);
        }
        let pk = self.prefill_k.clone().expect("prefill kernels");
        let s = self.gpu.stream.clone();
        let lin: &Exl3Dev = self.exl3.get(name).ok_or_else(|| anyhow!("exl3 {name} not loaded"))?;
        let (k, n) = (lin.k, lin.n);
        let mut xr = tmp::<half::f16>(&s, t * k)?;
        let (ki, ni, ti) = (k as i32, n as i32, t as i32);
        let null: u64 = 0;
        {
            let mut b = s.launch_builder(&pk.rot_in);
            b.arg(x).arg(&ki).arg(&null).arg(&lin.suh).arg(&mut xr).arg(&ki);
            unsafe { b.launch(g2(k.div_ceil(pk.rot_span), t, 128, 0))? };
        }
        let i = self.exl3_idx[name];
        let sz = std::mem::size_of::<Desc>();
        let d = self.exl3_desc.slice(i * sz..(i + 1) * sz);
        let mut y = tmp::<f32>(&s, t * n)?;
        {
            // BESPOKE_PF_GEMM3=1 (L-050 reopen): shared-decode GEMM v3 for passes of at least 256 rows.
            if let (Some(g3), true) = (pk.gemm3.as_ref(), t >= 256 && std::env::var("BESPOKE_PF_GEMM3").as_deref() == Ok("1")) {
                let mut b = s.launch_builder(g3);
                b.arg(&d).arg(&xr).arg(&mut y).arg(&ti);
                unsafe { b.launch(g2(n.div_ceil(32), t.div_ceil(256), 256, 0))? };
            } else if let Some(k) = pk.gemm2_t128.as_ref() {
                let mut b = s.launch_builder(k);
                b.arg(&d).arg(&xr).arg(&mut y).arg(&ti);
                unsafe { b.launch(g2(n.div_ceil(64), t.div_ceil(128), 128, 0))? };
            } else {
                let mut b = s.launch_builder(pk.gemm2.as_ref().unwrap_or(&pk.gemm));
                b.arg(&d).arg(&xr).arg(&mut y).arg(&ti);
                let w8 = pk.gemm2.is_some() && std::env::var("BESPOKE_PF_G2W8").as_deref() != Ok("0") && std::env::var("BESPOKE_PF_G2SW").as_deref() != Ok("0")
                    && std::env::var("BESPOKE_PF_H16ACC").as_deref() != Ok("1");
                let cfg = if w8 { g2(n.div_ceil(128), t.div_ceil(64), 256, 0) } else { g2(n.div_ceil(64), t.div_ceil(64), 128, 0) };
                unsafe { b.launch(cfg)? };
            }
        }
        {
            let mut b = s.launch_builder(&pk.rot_out);
            b.arg(&mut y).arg(&ni).arg(&lin.svh);
            unsafe { b.launch(g2(n.div_ceil(pk.rot_span), t, 128, 0))? };
        }
        Ok(y)
    }

    /// y[T, out] = x[T, in] · W^T for a dense f16 weight (tensor cores).
    fn dense_rows(&self, name: &str, x: &CudaSlice<f32>, t: usize) -> Result<CudaSlice<f32>> {
        if t <= 8 && std::env::var("BESPOKE_SMALL_T").as_deref() != Ok("0") {
            return self.gemv_t(name, x, t);
        }
        self.dense_rows_w(name, dget(&self.dense, name)?, x, t)
    }

    /// `w0`'s f16 scratch copy when prefill reads it that way (pf_f16), kept for the layer's other micro-batches (SD6: the
    /// HC weights were converted once per micro-batch; cleared with pf_wcache; BESPOKE_PF_W16_MIB budget, default 28 =
    /// a layer's two HCs, counted in the pass's pool reserve; 0 = off). Same values.
    pub(crate) fn w16(&self, name: &str, w0: &crate::flashnext::Dense) -> Result<Option<std::rc::Rc<crate::flashnext::Dense>>> {
        if !Self::pf_f16(name, w0) {
            return Ok(None);
        }
        let budget = pf_w16_budget();
        let mut c = self.pf_w16.borrow_mut();
        if let Some(d) = c.0.get(name) {
            return Ok(Some(d.clone()));
        }
        let d = std::rc::Rc::new(self.w5_f16(w0)?);
        let bytes = d.data.len() * 2;
        if c.1 + bytes <= budget {
            c.0.insert(name.to_string(), d.clone());
            c.1 += bytes;
        }
        Ok(Some(d))
    }

    /// The GGUF weight `name` dequantized to f16 in the pass's weight cache (BESPOKE_PF_WCACHE_MIB, default 160; cleared
    /// per layer and before the MoE); false when it does not fit.
    fn gg_wcache(&self, name: &str, g: &crate::gguf::GgTensor) -> Result<bool> {
        use cudarc::driver::DevicePtr;
        let s = self.gpu.stream.clone();
        let k = self.gg_k.as_ref().ok_or_else(|| anyhow!("GGUF kernels not loaded"))?;
        let wbytes = g.n * g.k * 2;
        let budget = std::env::var("BESPOKE_PF_WCACHE_MIB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(160) << 20;
        let mut wc = self.pf_wcache.borrow_mut();
        if !wc.0.contains_key(name) && wc.1 + wbytes <= budget {
            let mut w = tmp::<u16>(&s, g.n * g.k)?;
            let src = g.data.device_ptr(&s).0;
            let (rb, ki) = (g.row_bytes as i64, g.k as i32);
            let mut b = s.launch_builder(&k.deq_f16[&g.ty]);
            b.arg(&src).arg(&rb).arg(&ki).arg(&mut w);
            unsafe { b.launch(LaunchConfig { grid_dim: (g.n as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 })? };
            wc.0.insert(name.to_string(), w);
            wc.1 += wbytes;
        }
        Ok(wc.0.contains_key(name))
    }

    /// Several GGUF linears over the same rows in one gg_hgemm2fm launch (cuda L-144; bit-identical to one call each):
    /// None when any is not on the cached f16 path (the caller then runs them one by one). BESPOKE_PF_HGM=0: off.
    pub(crate) fn gg_rows_gemm_multi(&self, names: &[String], x: &CudaSlice<f32>, t: usize) -> Result<Option<Vec<CudaSlice<f32>>>> {
        use cudarc::driver::DevicePtr;
        if names.len() > 4 || t < 256 || t > hgemm_max_rows() || std::env::var("BESPOKE_PF_HGM").as_deref() == Ok("0")
            || std::env::var("BESPOKE_PF_HGEMM").as_deref() == Ok("0") {
            return Ok(None);
        }
        let Some(k) = self.gg_k.as_ref() else { return Ok(None) };
        let mut gs: Vec<&crate::gguf::GgTensor> = vec![];
        for n in names {
            let Some(g) = self.gg_lin.get(n) else { return Ok(None) };
            if g.in_perm.is_some() || g.k % 32 != 0 || !k.deq_f16.contains_key(&g.ty) || gs.first().is_some_and(|g0| g0.k != g.k) {
                return Ok(None);
            }
            gs.push(g);
        }
        for (n, g) in names.iter().zip(&gs) {
            if !self.gg_wcache(n, g)? {
                return Ok(None);
            }
        }
        let s = self.gpu.stream.clone();
        let kk = gs[0].k;
        let ys: Vec<CudaSlice<f32>> = gs.iter().map(|g| tmp::<f32>(&s, t * g.n)).collect::<Result<_>>()?;
        let wc = self.pf_wcache.borrow();
        if hg4_on() {
            let segs: Vec<(u64, u64, usize, usize, usize)> = names.iter().zip(&gs).zip(&ys)
                .map(|((n, g), y)| (wc.0[n.as_str()].device_ptr(&s).0, y.device_ptr(&s).0, g.n, g.n, 0)).collect();
            drop(wc);
            self.hg4_rows(x, kk, t, &segs)?;
            return Ok(Some(ys));
        }
        let tc = hg_tc(t);
        let mut t0 = 0;
        while t0 < t {
            let m = tc.min(t - t0);
            let mut sg = HgSegs { s: [HgSeg { w: 0, y: 0, n: 0, tile0: 0 }; 4], ns: names.len() as i32, _pad: 0 };
            let mut tiles = 0;
            for (i, (n, g)) in names.iter().zip(&gs).enumerate() {
                sg.s[i] = HgSeg { w: wc.0[n.as_str()].device_ptr(&s).0, y: ys[i].device_ptr(&s).0 + (t0 * g.n * 4) as u64, n: g.n as i32, tile0: tiles };
                tiles += g.n.div_ceil(256) as i32;
            }
            let xs = x.slice(t0 * kk..(t0 + m) * kk);
            let (mi, ki) = (m as i32, kk as i32);
            let mut b = s.launch_builder(&k.hgemm_fm);
            b.arg(&xs).arg(&sg).arg(&mi).arg(&ki);
            unsafe { b.launch(LaunchConfig { grid_dim: (tiles as u32, m.div_ceil(128) as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 92160 })? };
            t0 += m;
        }
        drop(wc);
        Ok(Some(ys))
    }

    /// gg_hgemm4 over the `t` rows of f32 `x` [t, k] for up to 4 f16 weights sharing x — segments (weight pointer,
    /// output pointer at row 0, n, ldy, column offset). x goes to f16 per chunk of at most BESPOKE_PF_HG4_ROWS rows
    /// (default 4,096: the scratch stays inside the serving margin), the rounding gg_hgemm2f does in its loads.
    fn hg4_rows(&self, x: &CudaSlice<f32>, k: usize, t: usize, segs: &[(u64, u64, usize, usize, usize)]) -> Result<()> {
        self.hg4_rows_t(x, k, t, segs, false)
    }

    /// The f16 copy of x already in the reader's input permutation (kind 2), when a producer wrote one.
    fn x16_perm(&self, x: &CudaSlice<f32>, n: usize) -> Option<u64> {
        if !self.pf_x16_on.get() {
            return None;
        }
        let s = &self.gpu.stream;
        let xp = x.device_ptr(s).0;
        self.pf_x16.borrow().iter().find(|e| e.0 == xp && e.1 == n && e.2 == 2).map(|e| e.3.device_ptr(s).0)
    }

    /// hg4_rows over bf16 weights (`bf`: x rounded to bf16, bf16 MMA) or f16 ones.
    fn hg4_rows_t(&self, x: &CudaSlice<f32>, k: usize, t: usize, segs: &[(u64, u64, usize, usize, usize)], bf: bool) -> Result<()> {
        self.hg4_rows_p(x, k, t, segs, bf, None)
    }

    /// hg4_rows_t with the f16 input given (`pre`: device address of t × k halves) instead of converted from x.
    fn hg4_rows_p(&self, x: &CudaSlice<f32>, k: usize, t: usize, segs: &[(u64, u64, usize, usize, usize)], bf: bool, pre_in: Option<u64>) -> Result<()> {
        let s = self.gpu.stream.clone();
        let gk = self.gg_k.as_ref().ok_or_else(|| anyhow!("GGUF kernels not loaded"))?;
        ensure!(!segs.is_empty() && segs.len() <= 4 && k % 32 == 0, "hg4_rows: {} segments, k {k}", segs.len());
        let rows: usize = std::env::var("BESPOKE_PF_HG4_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(4096);
        let tc = hg_tc(t).min(rows.max(128));
        let p: i32 = std::env::var("BESPOKE_PF_HG4_P").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
        // SD3a: the producer's f16 / bf16 copy of x when it wrote one (same rounding), else a conversion per chunk
        let pre: Option<u64> = if pre_in.is_some() { pre_in } else if !self.pf_x16_on.get() { None } else {
            let xp = x.device_ptr(&s).0;
            self.pf_x16.borrow().iter().find(|e| e.0 == xp && e.1 == t * k && e.2 == bf as u8).map(|e| e.3.device_ptr(&s).0)
        };
        let mut x16 = tmp::<u16>(&s, if pre.is_some() { 1 } else { tc * k })?;
        let mut t0 = 0;
        while t0 < t {
            let m = tc.min(t - t0);
            let x16p: u64 = if let Some(base) = pre {
                base + (t0 * k * 2) as u64
            } else {
                let xs = x.slice(t0 * k..(t0 + m) * k);
                let n = (m * k) as i64;
                let mut b = s.launch_builder(if bf { &gk.to_bf16 } else { &gk.to_f16 });
                b.arg(&xs).arg(&n).arg(&mut x16);
                unsafe { b.launch(LaunchConfig { grid_dim: ((m * k).div_ceil(256) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })? };
                x16.device_ptr(&s).0
            };
            // hg7 (cuda L-164): 128x256x4. BESPOKE_PF_HG7=rule: 128x128x3 (two blocks per SM) unless long K or short M — wins
            // in isolation on wide-N shapes, not resolvable served; =0: gg_hgemm4. All three give the same outputs.
            let hg7v = std::env::var("BESPOKE_PF_HG7").unwrap_or_default();
            let hg7 = hg7v != "0";
            // narrow outputs (every segment <= 128 columns, e.g. the GDN in_proj_a / _b, 48 each) on the 128-wide tiles:
            // half the wasted columns per block, same outputs (BESPOKE_PF_HG_NARROW=0: 256)
            let narrow = segs.iter().all(|sg| sg.2 <= 128) && std::env::var("BESPOKE_PF_HG_NARROW").as_deref() != Ok("0");
            // fill (cuda L-200): launches of fewer than 1,024 256-wide blocks → the 128-wide tiles (two blocks an SM; e.g.
            // out_proj N = 2,560 over 1,024 rows: 80 → 160 blocks); same outputs. Two 4k prompts: hg7 733 ms at 256 →
            // 630 (< 164 blocks) → 602 (< 700); BESPOKE_PF_HG_FILL=N blocks, 0: off
            let b256: usize = m.div_ceil(128) * segs.iter().map(|sg| sg.2.div_ceil(256)).sum::<usize>();
            let fill_lim: usize = std::env::var("BESPOKE_PF_HG_FILL").ok().and_then(|v| v.parse().ok()).unwrap_or(1024);
            let fill = b256 < fill_lim;
            let bn = if narrow || fill || (hg7v == "rule" && !(k >= 4096 || m < 1024)) { 128 } else { 256 };
            let mut sg = Hg4Segs { s: [Hg4Seg { w: 0, y: 0, n: 0, tile0: 0, ldy: 0, n_off: 0 }; 4], ns: segs.len() as i32, _pad: 0 };
            let mut tiles = 0i32;
            for (i, &(w, y, n, ldy, n_off)) in segs.iter().enumerate() {
                sg.s[i] = Hg4Seg { w, y: y + (t0 * ldy * 4) as u64, n: n as i32, tile0: tiles, ldy: ldy as i32, n_off: n_off as i32 };
                tiles += n.div_ceil(bn) as i32;
            }
            let (mi, ki) = (m as i32, k as i32);
            let (f, threads, smem) = match (hg7 || bf, bn) {
                (true, 256) if bf => (&gk.hg7bf_256, 256, 98304),
                (true, _) if bf => (&gk.hg7bf_128, 128, 49152),
                (false, _) => (&gk.hgemm4, 256, 98304),
                (true, 256) => (&gk.hg7_256, 256, 98304),
                _ => (&gk.hg7_128, 128, 49152),
            };
            let mut b = s.launch_builder(f);
            b.arg(&x16p).arg(&sg).arg(&mi).arg(&ki).arg(&tiles).arg(&p);
            unsafe { b.launch(LaunchConfig { grid_dim: ((m.div_ceil(128) * tiles as usize) as u32, 1, 1), block_dim: (threads, 1, 1), shared_mem_bytes: smem })? };
            t0 += m;
        }
        Ok(())
    }

    /// Softmax top-k of the router logits [t][n]: route_rows_w (one warp per token, bit-identical; n = 512, k <= 32;
    /// BESPOKE_PF_ROUTE_W=0: route_rows, a 512-thread block per token).
    #[allow(clippy::too_many_arguments)]
    fn route_launch(pk: &PrefillKernels, s: &Arc<cudarc::driver::CudaStream>, logits: &CudaSlice<f32>, n: i32, k: i32, t: usize,
                    idx: &mut CudaSlice<i32>, wts: &mut CudaSlice<f32>) -> Result<()> {
        if n == 512 && k <= 32 && std::env::var("BESPOKE_PF_ROUTE_W").as_deref() != Ok("0") {
            let ti = t as i32;
            let mut b = s.launch_builder(&pk.route_w);
            b.arg(logits).arg(&ti).arg(&k).arg(idx).arg(wts);
            unsafe { b.launch(LaunchConfig { grid_dim: (t.div_ceil(8) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })? };
        } else {
            let mut b = s.launch_builder(&pk.route);
            b.arg(logits).arg(&n).arg(&k).arg(idx).arg(wts);
            unsafe { b.launch(g2(t, 1, 512, 0))? };
        }
        Ok(())
    }

    /// Phase G: a GGUF linear over t > 8 rows (prefill): the weight dequantized to an f16 scratch, then the dense GEMM
    /// (input permuted first when the tensor asks for it).
    pub(crate) fn gg_rows_gemm(&self, name: &str, g: &crate::gguf::GgTensor, x: &CudaSlice<f32>, t: usize) -> Result<CudaSlice<f32>> {
        let s = self.gpu.stream.clone();
        let k = self.gg_k.as_ref().ok_or_else(|| anyhow!("GGUF kernels not loaded"))?;
        // SD3a: the producer's permuted f16 copy of x (GDN out_proj): neither gg_perm nor the conversion
        let hg_ok = t >= 256 && t <= hgemm_max_rows() && g.k % 32 == 0 && std::env::var("BESPOKE_PF_HGEMM").as_deref() != Ok("0") && k.deq_f16.contains_key(&g.ty);
        let pre16 = if g.in_perm.is_some() && hg_ok { self.x16_perm(x, t * g.k) } else { None };
        let xp = match &g.in_perm {
            Some(_) if pre16.is_some() => None,
            Some(p) => {
                let mut xp = tmp::<f32>(&s, t * g.k)?;
                let (ni, ti) = (g.k as i32, t as i32);
                let mut b = s.launch_builder(&k.perm);
                b.arg(x).arg(p).arg(&ni).arg(&ti).arg(&mut xp);
                unsafe { b.launch(LaunchConfig { grid_dim: ((t * g.k).div_ceil(256) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })? };
                Some(xp)
            }
            None => None,
        };
        let xin = xp.as_ref().unwrap_or(x);
        // G.S3 P1: the quantized weight read in place by the grouped GEMM (tiles decoded in shared memory; the matrix as
        // one "expert", tokens in 128-row tiles): no f16 dequant pass. BESPOKE_PF_DENSE_Q=0: the f16 slab path below.
        // G.S3 P1: many rows — weights dequantized once per 64 MB slab, x converted to f16 once, gg_hgemm (128 × 128 tiles,
        // cp.async, ldmatrix) writing the slab's columns in place. BESPOKE_PF_HGEMM=0: off.
        if t >= 256 && t <= hgemm_max_rows() && g.k % 32 == 0 && std::env::var("BESPOKE_PF_HGEMM").as_deref() != Ok("0") && k.deq_f16.contains_key(&g.ty) {
            use cudarc::driver::DevicePtr;
            // one launch over all rows (x is read as f32 in place; the old 1,024-token chunks starved narrow outputs of
            // blocks: 640 columns × 1,024 rows = 24 blocks; cuda L-144). BESPOKE_PF_HG_TC: chunk rows.
            #[allow(non_snake_case)]
            let TC: usize = hg_tc(t);
            let mut y = tmp::<f32>(&s, t * g.n)?;
            let slab = ((16usize << 20) / (2 * g.k)).max(128) / 128 * 128;   // 16 MB: the peak must stay inside the serving margin
            // the whole matrix dequantized once per layer of the pass when it fits the cache budget (BESPOKE_PF_WCACHE_MIB,
            // default 160): every micro-batch reuses it; otherwise per 16 MB slab per call
            let cached = self.gg_wcache(name, g)?;
            let slab = if cached { g.n } else { slab };
            let mut n0 = 0;
            while n0 < g.n {
                let nc = slab.min(g.n - n0);
                let wslab;
                let wc_ref = self.pf_wcache.borrow();
                let w: &CudaSlice<u16> = if cached {
                    &wc_ref.0[name]
                } else {
                    let mut w = tmp::<u16>(&s, nc * g.k)?;
                    let src = g.data.device_ptr(&s).0 + (n0 * g.row_bytes) as u64;
                    let (rb, ki) = (g.row_bytes as i64, g.k as i32);
                    let mut b = s.launch_builder(&k.deq_f16[&g.ty]);
                    b.arg(&src).arg(&rb).arg(&ki).arg(&mut w);
                    unsafe { b.launch(LaunchConfig { grid_dim: (nc as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 })? };
                    wslab = w;
                    &wslab
                };
                if hg4_on() || pre16.is_some() {
                    let yp = y.device_ptr(&s).0;
                    self.hg4_rows_p(xin, g.k, t, &[(w.device_ptr(&s).0, yp, nc, g.n, n0)], false, pre16)?;
                    n0 += nc;
                    continue;
                }
                let mut t0 = 0;
                while t0 < t {
                    let tc = TC.min(t - t0);
                    // f32 x read and converted inside the GEMM (gg_hgemm2f)
                    let xs = xin.slice(t0 * g.k..(t0 + tc) * g.k);
                    let mut ys = y.slice_mut(t0 * g.n..(t0 + tc) * g.n);
                    let (mi, nci, ki, ldy, n0i) = (tc as i32, nc as i32, g.k as i32, g.n as i32, n0 as i32);
                    let mut b = s.launch_builder(&k.hgemm_f);
                    b.arg(&xs).arg(w).arg(&mut ys).arg(&mi).arg(&nci).arg(&ki).arg(&ldy).arg(&n0i);
                    unsafe { b.launch(LaunchConfig { grid_dim: (nc.div_ceil(256) as u32, tc.div_ceil(128) as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 92160 })? };
                    t0 += tc;
                }
                n0 += nc;
            }
            return Ok(y);
        }
        if std::env::var("BESPOKE_PF_DENSE_Q").as_deref() != Ok("0") && g.n % 64 == 0 && g.k % 64 == 0 {
            if let Some(f) = k.moe_gemm2.get(&g.ty) {
                use cudarc::driver::DevicePtr;
                let base = g.data.device_ptr(&s).0;
                let items: Vec<u32> = (0..t).step_by(128)
                    .flat_map(|m0| [base as u32, (base >> 32) as u32, m0 as u32, (t - m0).min(128) as u32]).collect();
                let work = s.clone_htod(&items)?;
                let mut y = tmp::<f32>(&s, t * g.n)?;
                let (ni, ki, rb) = (g.n as i32, g.k as i32, g.row_bytes as i64);
                let mut b = s.launch_builder(f);
                b.arg(&work).arg(xin).arg(&mut y).arg(&ni).arg(&ki).arg(&rb);
                unsafe { b.launch(LaunchConfig { grid_dim: ((g.n / 64) as u32, t.div_ceil(128) as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })? };
                return Ok(y);
            }
        }
        // Slabs of output rows bound the f16 scratch (the head: 248,320 rows would need 1.27 GB at once).
        let slab = ((64usize << 20) / (2 * g.k)).max(64) / 64 * 64;
        let mut y = if g.n > slab { Some(tmp::<f32>(&s, t * g.n)?) } else { None };
        let mut n0 = 0;
        while n0 < g.n {
            let nc = slab.min(g.n - n0);
            let mut w = tmp::<u16>(&s, nc * g.k)?;
            {
                use cudarc::driver::DevicePtr;
                let src = g.data.device_ptr(&s).0 + (n0 * g.row_bytes) as u64;
                let (rb, ki) = (g.row_bytes as i64, g.k as i32);
                let mut b = s.launch_builder(&k.deq_f16[&g.ty]);
                b.arg(&src).arg(&rb).arg(&ki).arg(&mut w);
                unsafe { b.launch(LaunchConfig { grid_dim: (nc as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 })? };
            }
            let d = crate::flashnext::Dense { data: w, wtype: 0, shape: vec![nc, g.k] };
            let yc = self.dense_rows_w(name, &d, xin, t)?;
            let Some(yy) = y.as_mut() else { return Ok(yc) };
            let (ti, nci, ni, n0i) = (t as i32, nc as i32, g.n as i32, n0 as i32);
            let mut b = s.launch_builder(&k.copy_cols);
            b.arg(&yc).arg(&ti).arg(&nci).arg(yy).arg(&ni).arg(&n0i);
            unsafe { b.launch(flat(t * nc))? };
            n0 += nc;
        }
        Ok(y.unwrap())
    }

    /// dense_rows with the weight given (name for messages only).
    fn dense_rows_w(&self, name: &str, w0: &crate::flashnext::Dense, x: &CudaSlice<f32>, t: usize) -> Result<CudaSlice<f32>> {
        let pk = self.prefill_k.clone().expect("prefill kernels");
        let s = self.gpu.stream.clone();
        // Packed weights (wtype 5, W0c / W0d) decoded to an f16 scratch for the GEMMs (same values).
        let wd = self.w16(name, w0)?;
        let w = wd.as_deref().unwrap_or(w0);
        ensure!(matches!(w.wtype, 0..=3), "{name}: prefill dense GEMM expects f16, bf16 or int8 weights");
        let (out, inp) = (w.shape[0], w.shape.iter().skip(1).product::<usize>());
        let mut y = tmp::<f32>(&s, t * out)?;
        let (ti, oi, ii) = (t as i32, out as i32, inp as i32);
        // G.S3 P1: f16 weights over many rows → gg_hgemm (x to f16 in 1,024-row chunks; per-row results independent of t).
        // (only wide outputs: the checkpoint's narrow matrices — HC down 320, router 512 — fill the GPU only with split-K)
        if w.wtype == 0 && t >= 256 && out >= 2048 && inp % 32 == 0 && std::env::var("BESPOKE_PF_HGEMM").as_deref() != Ok("0") {
            if hg4_on() && self.gg_k.is_some() {
                use cudarc::driver::DevicePtr;
                let (wp, yp) = (w.data.device_ptr(&s).0, y.device_ptr(&s).0);
                self.hg4_rows(x, inp, t, &[(wp, yp, out, out, 0)])?;
                return Ok(y);
            }
            if let Some(k) = self.gg_k.as_ref() {
                #[allow(non_snake_case)]
                let TC: usize = hg_tc(t);
                let mut t0 = 0;
                while t0 < t {
                    let tc = TC.min(t - t0);
                    let xs = x.slice(t0 * inp..(t0 + tc) * inp);
                    let mut ys = y.slice_mut(t0 * out..(t0 + tc) * out);
                    let (mi, ni, ki, ldy, n0i) = (tc as i32, out as i32, inp as i32, out as i32, 0i32);
                    let mut b = s.launch_builder(&k.hgemm_f);
                    b.arg(&xs).arg(&w.data).arg(&mut ys).arg(&mi).arg(&ni).arg(&ki).arg(&ldy).arg(&n0i);
                    unsafe { b.launch(LaunchConfig { grid_dim: (out.div_ceil(256) as u32, tc.div_ceil(128) as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 92160 })? };
                    t0 += tc;
                }
                return Ok(y);
            }
        }
        // v2 (coalesced weights, split-K, deterministic reduce) unless BESPOKE_PF_DENSE=v1 / f32.
        let mode = std::env::var("BESPOKE_PF_DENSE").unwrap_or_default();
        if (mode != "v1" && mode != "f32") || w.wtype >= 1 {
            // The split depends on the weight shape only (blocks counted at 1,024 rows, the prefill micro-batch), so a row's
            // result doesn't depend on the pass length (cuda LOG L-064; the last micro-batch used to split differently).
            let blocks = out.div_ceil(64) * 16;
            // Split-K up to ~`target` blocks in all (BESPOKE_PF_DENSE_TARGET, default 492 = 6 per SM, cuda LOG L-061; ncu: the hc-mix
            // projection [1,024 × 10,240 → 320] ran 160 blocks at 16 % achieved occupancy with 164).
            let target: usize = std::env::var("BESPOKE_PF_DENSE_TARGET").ok().and_then(|v| v.parse().ok()).unwrap_or(492);
            let ksplit = (target / blocks.max(1)).clamp(1, (inp / 512).max(1)).min(16);
            // One split: the GEMM writes y directly (dense_reduce was a copy; cuda LOG L-098). BESPOKE_PF_DENSE_COPY=1 keeps it.
            let direct = ksplit == 1 && std::env::var("BESPOKE_PF_DENSE_COPY").as_deref() != Ok("1");
            let mut part = if direct { tmp::<f32>(&s, 1)? } else { tmp::<f32>(&s, ksplit * t * out)? };
            let ks = ksplit as i32;
            let dst = if direct { &mut y } else { &mut part };
            // Q2 / B4: bf16 weights over many rows on the hg7 tile GEMM (bf16 MMA; BESPOKE_PF_BF_HG=0: dense_gemm2_bf).
            // SD3 (cuda L-193): BESPOKE_PF_BF_HG_MIN_N=N sends bf16 outputs narrower than N (the GDN in_proj_ab, N = 96, per
            // 1,024-row micro-batch: 8 hg7 blocks on 82 SMs, 274 ms per pf32k) to the split-K kernel below; default 0 (off:
            // fresh pf32k 13.9-14.0 s → 14.2-14.3 s at 128, KL 0.1533 → 0.1532)
            let min_n: usize = std::env::var("BESPOKE_PF_BF_HG_MIN_N").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
            if w.wtype == 1 && t >= 256 && inp % 32 == 0 && self.gg_k.is_some() && std::env::var("BESPOKE_PF_BF_HG").as_deref() != Ok("0")
                && std::env::var("BESPOKE_PF_BF16X").as_deref() != Ok("0") && out >= min_n
            {
                use cudarc::driver::DevicePtr;
                let (wp, yp) = (w.data.device_ptr(&s).0, y.device_ptr(&s).0);
                self.hg4_rows_t(x, inp, t, &[(wp, yp, out, out, 0)], true)?;
                return Ok(y);
            }
            match (&pk.dense3, w.wtype) {
                (_, 1) => {
                    // BESPOKE_PF_BF16X=0: f16 activations (bf16 weights converted per element, exact except f16
                    // underflow of the tiniest values) instead of bf16 MMA (bf16-rounded activations, the reference's).
                    let f16x = std::env::var("BESPOKE_PF_BF16X").as_deref() == Ok("0");
                    let mut b = s.launch_builder(if f16x { &pk.dense2 } else { &pk.dense2_bf });
                    b.arg(&w.data).arg(x).arg(dst).arg(&ti).arg(&oi).arg(&ii).arg(&ks).arg(&w.wtype);
                    unsafe { b.launch(g3(out.div_ceil(64), t.div_ceil(64), ksplit, 128, 0))? };
                }
                (Some(d3), 0 | 3) if inp % 32 == 0 || w.wtype == 0 => {
                    let mut b = s.launch_builder(d3);
                    b.arg(&w.data).arg(x).arg(dst).arg(&ti).arg(&oi).arg(&ii).arg(&ks).arg(&w.wtype);
                    unsafe { b.launch(g3(out.div_ceil(64), t.div_ceil(64), ksplit, 128, 0))? };
                }
                _ => {
                    let mut b = s.launch_builder(&pk.dense2);
                    b.arg(&w.data).arg(x).arg(dst).arg(&ti).arg(&oi).arg(&ii).arg(&ks).arg(&w.wtype);
                    unsafe { b.launch(g3(out.div_ceil(64), t.div_ceil(64), ksplit, 128, 0))? };
                }
            }
            if direct {
                return Ok(y);
            }
            let n = (t * out) as i32;
            let mut b = s.launch_builder(&pk.dense_reduce);
            b.arg(&part).arg(&mut y).arg(&n).arg(&ks);
            unsafe { b.launch(flat(t * out))? };
            return Ok(y);
        }
        // f16 activations on tensor cores by default (closer to the BF16 references, which exllamav3 computed with f16
        // activations: 10 wiki2 cases KL 0.0739 vs 0.0766 with f32, cuda LOG L-005); BESPOKE_PF_DENSE=f32 for CUDA cores.
        let f16 = !std::env::var("BESPOKE_PF_DENSE").is_ok_and(|v| v == "f32");
        let mut b = s.launch_builder(if f16 { &pk.dense } else { &pk.dense_f32 });
        b.arg(&w.data).arg(x).arg(&mut y).arg(&ti).arg(&oi).arg(&ii);
        unsafe { b.launch(g2(out.div_ceil(64), t.div_ceil(64), if f16 { 128 } else { 256 }, 0))? };
        Ok(y)
    }

    fn rmsnorm_rows(&self, x: &CudaSlice<f32>, w: &str, group: usize, groups: usize) -> Result<CudaSlice<f32>> {
        self.rmsnorm_pub(x, w, group, groups)
    }

    fn gated_residual_rows(&self, p: &str, hs: &CudaSlice<f32>, t: usize, combine: bool) -> Result<(CudaSlice<f32>, Option<CudaSlice<f32>>)> {
        // Verify rows: fused kernels, bit-identical per row to the single-row path (BESPOKE_HC_FUSE=0: unfused).
        if t <= 8 && std::env::var("BESPOKE_HC_FUSE").as_deref() != Ok("0") {
            return self.gated_residual_rows_fused(p, hs, t, combine);
        }
        let (h, hc) = (self.cfg.hidden_size, self.cfg.hc_count);
        let normed = self.rmsnorm_t(hs, &format!("{p}.hc_norm.weight"), h, hc * t, crate::flashnext::HC_NORM_THREADS)?;
        self.gated_residual_rows_normed(p, normed, t, combine)
    }

    /// The previous sublayer's inject fused with this gated residual's norm (cuda L-143): hs += out · 2 sigmoid(inj / hc)
    /// and its rmsnorm in one pass (`src`: read the residual from there and write hs fresh), then the gated residual on
    /// the normed rows. Bit-identical to inject_rows + gated_residual_rows.
    fn inject_gated_rows(&self, hs: &mut CudaSlice<f32>, src: Option<&CudaSlice<f32>>, out: &CudaSlice<f32>, inj: &CudaSlice<f32>, p: &str,
                         t: usize, combine: bool) -> Result<(CudaSlice<f32>, Option<CudaSlice<f32>>)> {
        let pk = self.prefill_k.clone().expect("prefill kernels");
        let (h, hc) = (self.cfg.hidden_size, self.cfg.hc_count);
        let w = crate::flashnext::dget(&self.dense, &format!("{p}.hc_norm.weight"))?;
        let mut normed = tmp::<f32>(&self.gpu.stream, t * hc * h)?;
        let (hi, hci, eps) = (h as i32, hc as i32, self.cfg.rms_norm_eps as f32);
        let srcp: u64 = match src {
            Some(x) => { use cudarc::driver::DevicePtr; x.device_ptr(&self.gpu.stream).0 }
            None => 0,
        };
        let mut b = self.gpu.stream.launch_builder(&pk.hc_inject_norm);
        b.arg(hs).arg(&srcp).arg(out).arg(inj).arg(&hi).arg(&hci).arg(&w.data).arg(&w.wtype).arg(&eps).arg(&mut normed);
        unsafe { b.launch(LaunchConfig { grid_dim: ((t * hc) as u32, 1, 1), block_dim: (crate::flashnext::HC_NORM_THREADS, 1, 1), shared_mem_bytes: 0 })? };
        self.gated_residual_rows_normed(p, normed, t, combine)
    }

    fn gated_residual_rows_normed(&self, p: &str, normed: CudaSlice<f32>, t: usize, combine: bool) -> Result<(CudaSlice<f32>, Option<CudaSlice<f32>>)> {
        let pk = self.prefill_k.clone().expect("prefill kernels");
        let s = self.gpu.stream.clone();
        let (h, hc) = (self.cfg.hidden_size, self.cfg.hc_count);
        let mut down = self.dense_rows(&format!("{p}.input_mix_weight_down.weight"), &normed, t)?;
        let (len, div) = (down.len(), hc as f32);
        let n = len as i32;
        let silu = self.k_silu_div();
        {
            let mut b = s.launch_builder(&silu);
            b.arg(&mut down).arg(&n).arg(&div);
            unsafe { b.launch(flat(len))? };
        }
        let mut mixed = tmp::<f32>(&s, t * h)?;
        let (hi, hci, ti) = (h as i32, hc as i32, t as i32);
        let wup0 = dget(&self.dense, &format!("{p}.input_mix_weight_up.weight"))?;
        let wupd = self.w16(&format!("{p}.input_mix_weight_up.weight"), wup0)?;
        let wup = wupd.as_deref().unwrap_or(wup0);
        let win = wup.shape.iter().skip(1).product::<usize>();
        // hc_upmix2 (ldmatrix / cp.async tiles of 128 tokens; bit-identical) for f16 weights over many rows (BESPOKE_PF_UPMIX2=0: off)
        if let (Some(gk), true) = (self.gg_k.as_ref(), hc == 4 && h % 32 == 0 && win % 32 == 0 && wup.wtype == 0 && wup.shape[0] == hc * h
            && t >= 256 && std::env::var("BESPOKE_PF_UPMIX2").as_deref() != Ok("0"))
        {
            let ini = win as i32;
            let mut b = s.launch_builder(&gk.hc_upmix2);
            b.arg(&wup.data).arg(&down).arg(&normed).arg(&mut mixed).arg(&ti).arg(&hi).arg(&ini);
            unsafe { b.launch(LaunchConfig { grid_dim: ((h / 32) as u32, t.div_ceil(128) as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 67584 })? };
        } else if let (Some(k), true) = (pk.hc_upmix.as_ref(), hc == 4 && h % 16 == 0 && win % 16 == 0 && matches!(wup.wtype, 0 | 3)
            && (wup.wtype == 0 || win % 32 == 0) && wup.shape[0] == hc * h)
        {
            let (ini, wt) = (win as i32, wup.wtype);
            let mut b = s.launch_builder(k);
            b.arg(&wup.data).arg(&down).arg(&normed).arg(&mut mixed).arg(&ti).arg(&hi).arg(&ini).arg(&wt);
            unsafe { b.launch(g2(h / 16, t.div_ceil(64), 128, 0))? };
        } else {
            let up = self.dense_rows(&format!("{p}.input_mix_weight_up.weight"), &down, t)?;
            let mut b = s.launch_builder(&pk.hc_mix);
            b.arg(&normed).arg(&up).arg(&mut mixed).arg(&hi).arg(&hci).arg(&ti);
            unsafe { b.launch(flat(t * h))? };
        }
        let inj = if combine { Some(self.dense_rows(&format!("{p}.block_inject_weight.weight"), &normed, t)?) } else { None };
        Ok((mixed, inj))
    }

    /// dense_rows_w's split-K path (dense_gemm3) for f16 rows: same blocks, split and order (bit-identical to the f32
    /// rows rounded inside dense_gemm3). None when that path does not apply (the caller falls back).
    fn dense_rows_h(&self, name: &str, x: &CudaSlice<u16>, t: usize) -> Result<Option<CudaSlice<f32>>> {
        let pk = self.prefill_k.clone().expect("prefill kernels");
        let s = self.gpu.stream.clone();
        let w0 = dget(&self.dense, name)?;
        let wd = self.w16(name, w0)?;
        let w = wd.as_deref().unwrap_or(w0);
        let (out, inp) = (w.shape[0], w.shape.iter().skip(1).product::<usize>());
        let mode = std::env::var("BESPOKE_PF_DENSE").unwrap_or_default();
        let Some(d3) = pk.dense3h.as_ref() else { return Ok(None) };
        if (mode == "v1" || mode == "f32") || !matches!(w.wtype, 0 | 3) || !(inp % 32 == 0 || w.wtype == 0) || (w.wtype == 0 && t >= 256 && out >= 2048) {
            return Ok(None);
        }
        let mut y = tmp::<f32>(&s, t * out)?;
        let (ti, oi, ii) = (t as i32, out as i32, inp as i32);
        let blocks = out.div_ceil(64) * 16;
        // the HC projections: ~328 blocks (ksplit 4 for the down GEMM; cuda L-201: 140 → 116 ms per 8k of prompt vs 492,
        // KL 0.1485 → 0.1516); BESPOKE_PF_DENSE_TARGET overrides
        let target: usize = std::env::var("BESPOKE_PF_DENSE_TARGET").ok().and_then(|v| v.parse().ok()).unwrap_or(328);
        let ksplit = (target / blocks.max(1)).clamp(1, (inp / 512).max(1)).min(16);
        let direct = ksplit == 1 && std::env::var("BESPOKE_PF_DENSE_COPY").as_deref() != Ok("1");
        let mut part = if direct { tmp::<f32>(&s, 1)? } else { tmp::<f32>(&s, ksplit * t * out)? };
        let ks = ksplit as i32;
        {
            let dst = if direct { &mut y } else { &mut part };
            // SD6 (cuda L-197): f16 weights through the pipelined kernel (bit-identical; BESPOKE_PF_DENSE3HP=0: off)
            let dp = pk.dense3hp.as_ref().filter(|_| w.wtype == 0 && inp % 8 == 0 && std::env::var("BESPOKE_PF_DENSE3HP").as_deref() != Ok("0"));
            // 128-token tiles (same split; bit-identical; BESPOKE_PF_DENSE_M128=0: off)
            let d2 = dp.and(pk.dense3hp2.as_ref()).filter(|_| Self::m128());
            let mut b = s.launch_builder(d2.map(|k| &k.0).or(dp).unwrap_or(d3));
            b.arg(&w.data).arg(x).arg(dst).arg(&ti).arg(&oi).arg(&ii).arg(&ks).arg(&w.wtype);
            let (mt, th) = if d2.is_some() { (128, 256) } else { (64, 128) };
            unsafe { b.launch(g3(out.div_ceil(64), t.div_ceil(mt), ksplit, th, 0))? };
        }
        if !direct {
            let n = (t * out) as i32;
            let mut b = s.launch_builder(&pk.dense_reduce);
            b.arg(&part).arg(&mut y).arg(&n).arg(&ks);
            unsafe { b.launch(flat(t * out))? };
        }
        Ok(Some(y))
    }

    fn m128() -> bool {
        std::env::var("BESPOKE_PF_DENSE_M128").as_deref() != Ok("0")
    }

    /// The GDN in_proj_b / _a (bf16, 48 columns each) as two segments of one hg7bf launch (dense_rows_w's bf16 hg path,
    /// the same tiles: same outputs). None when that path would not apply. BESPOKE_PF_GDN_AB1=0: off.
    fn gdn_ab_rows(&self, p: &str, x: &CudaSlice<f32>, t: usize) -> Result<Option<(CudaSlice<f32>, CudaSlice<f32>)>> {
        self.bf_pair_rows(&format!("{p}.in_proj_b.weight"), &format!("{p}.in_proj_a.weight"), x, t)
    }

    /// Two bf16 linears over the same rows as two segments of one hg7bf launch (x converted once; dense_rows_w's bf16 hg
    /// path, the same tiles: same outputs). None when that path would not apply. BESPOKE_PF_GDN_AB1=0: off.
    fn bf_pair_rows(&self, nb: &str, na: &str, x: &CudaSlice<f32>, t: usize) -> Result<Option<(CudaSlice<f32>, CudaSlice<f32>)>> {
        use cudarc::driver::DevicePtr;
        let s = self.gpu.stream.clone();
        let (pb, pa, ob, oa, inp, wtype_b, wtype_a, f16_any) = if let (Some(wb), Some(wa)) = (self.dense.get(nb), self.dense.get(na)) {
            let inp = wb.shape.iter().skip(1).product::<usize>();
            if wa.shape.iter().skip(1).product::<usize>() != inp {
                return Ok(None);
            }
            (wb.data.device_ptr(&s).0, wa.data.device_ptr(&s).0, wb.shape[0], wa.shape[0], inp, wb.wtype, wa.wtype, Self::pf_f16(nb, wb) || Self::pf_f16(na, wa))
        } else if nb.ends_with(".mlp.gate.weight") && na.ends_with(".mlp.shared_expert_gate.weight") {
            let sgn = nb.replace(".mlp.gate.weight", ".mlp.gate_sg.weight");
            let Some(w) = self.dense.get(&sgn) else { return Ok(None) };
            let inp = w.shape.iter().skip(1).product::<usize>();
            let ob = w.shape[0].saturating_sub(1);
            let base = w.data.device_ptr(&s).0;
            (base, base + (ob * inp * 2) as u64, ob, 1usize, inp, w.wtype, w.wtype, Self::pf_f16(&sgn, w))
        } else {
            return Ok(None);
        };
        let min_n: usize = std::env::var("BESPOKE_PF_BF_HG_MIN_N").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let mode = std::env::var("BESPOKE_PF_DENSE").unwrap_or_default();
        if std::env::var("BESPOKE_PF_GDN_AB1").as_deref() == Ok("0") || t < 256 || t <= 8 || wtype_b != 1 || wtype_a != 1
            || inp % 32 != 0 || self.gg_k.is_none() || mode == "v1" || mode == "f32"
            || std::env::var("BESPOKE_PF_BF_HG").as_deref() == Ok("0") || std::env::var("BESPOKE_PF_BF16X").as_deref() == Ok("0")
            || ob < min_n || oa < min_n || f16_any {
            return Ok(None);
        }
        let yb = tmp::<f32>(&s, t * ob)?;
        let ya = tmp::<f32>(&s, t * oa)?;
        let segs = [(pb, yb.device_ptr(&s).0, ob, ob, 0), (pa, ya.device_ptr(&s).0, oa, oa, 0)];
        self.hg4_rows_t(x, inp, t, &segs, true)?;
        Ok(Some((yb, ya)))
    }

    /// cuda L-205: the HC down (320) and inject (4) projections as one N = 324 split-K GEMM on hg7's 128 x 128 x 3 tiles
    /// (CUTLASS's sm80 multistage design; the inject rows ride in the third tile's padding, so the f16 rows are read once),
    /// then hc_reduce_dn: the splits summed in order, silu(x / div) on the down columns. Returns (down after silu, inj).
    /// BESPOKE_PF_HC_G7=0: off; BESPOKE_PF_HC_G7_KS: the split (default 6: one wave at 1,024 rows; 6 is the old split).
    fn hc_g7_rows(&self, p: &str, ndn: &str, nij: &str, x: &CudaSlice<u16>, t: usize, div: f32)
                  -> Result<Option<(CudaSlice<f32>, CudaSlice<f32>)>> {
        use cudarc::driver::DevicePtr;
        let pk = self.prefill_k.clone().expect("prefill kernels");
        let Some(gk) = self.gg_k.as_ref() else { return Ok(None) };
        if std::env::var("BESPOKE_PF_HC_G7").as_deref() == Ok("0") || t < 256 {
            return Ok(None);
        }
        let (wd0, wi0) = (dget(&self.dense, ndn)?, dget(&self.dense, nij)?);
        let (nd, ni, k) = (wd0.shape[0], wi0.shape[0], wd0.shape.iter().skip(1).product::<usize>());
        if k % 32 != 0 || wi0.shape.iter().skip(1).product::<usize>() != k || nd + ni > 384 || nd < 129 {
            return Ok(None);
        }
        let s = self.gpu.stream.clone();
        // the concatenated f16 weight [nd + ni][k], kept for the layer's micro-batches (pf_w16, same budget)
        let key = format!("{p}.hc_dn_inj16");
        let cached = self.pf_w16.borrow().0.get(&key).cloned();
        let wc = match cached {
            Some(w) => w,
            None => {
                let f16 = |name: &str, w0: &crate::flashnext::Dense| -> Result<Option<crate::flashnext::Dense>> {
                    Ok(if Self::pf_f16(name, w0) { Some(self.w5_f16(w0)?) } else { None })
                };
                let (dd, di) = (f16(ndn, wd0)?, f16(nij, wi0)?);
                let (wd, wi) = (dd.as_ref().unwrap_or(wd0), di.as_ref().unwrap_or(wi0));
                if wd.wtype != 0 || wi.wtype != 0 {
                    return Ok(None);
                }
                let mut buf = tmp::<u16>(&s, (nd + ni) * k)?;
                s.memcpy_dtod(&wd.data.slice(..nd * k), &mut buf.slice_mut(..nd * k))?;
                s.memcpy_dtod(&wi.data.slice(..ni * k), &mut buf.slice_mut(nd * k..(nd + ni) * k))?;
                let w = std::rc::Rc::new(crate::flashnext::Dense { data: buf, wtype: 0, shape: vec![nd + ni, k] });
                let mut c = self.pf_w16.borrow_mut();
                let bytes = (nd + ni) * k * 2;
                if c.1 + bytes <= pf_w16_budget() {
                    c.0.insert(key, w.clone());
                    c.1 += bytes;
                }
                w
            }
        };
        let n = nd + ni;
        let ks: usize = std::env::var("BESPOKE_PF_HC_G7_KS").ok().and_then(|v| v.parse().ok()).unwrap_or(6);
        let part = tmp::<f32>(&s, ks * t * n)?;
        let tiles = n.div_ceil(128);
        let mut sg = Hg4Segs { s: [Hg4Seg { w: 0, y: 0, n: 0, tile0: 0, ldy: 0, n_off: 0 }; 4], ns: 1, _pad: 0 };
        sg.s[0] = Hg4Seg { w: wc.data.device_ptr(&s).0, y: part.device_ptr(&s).0, n: n as i32, tile0: 0, ldy: n as i32, n_off: 0 };
        let pp: i32 = std::env::var("BESPOKE_PF_HG4_P").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
        let (ksi, zs, ti, ki, tiles_i) = (ks as i32, (t * n) as i64, t as i32, k as i32, tiles as i32);
        let xp = x.device_ptr(&s).0;
        {
            let mut b = s.launch_builder(&gk.hg7s);
            b.arg(&xp).arg(&sg).arg(&ti).arg(&ki).arg(&tiles_i).arg(&pp).arg(&ksi).arg(&zs);
            unsafe { b.launch(LaunchConfig { grid_dim: ((t.div_ceil(128) * tiles) as u32, ks as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 49152 })? };
        }
        let mut down = tmp::<f32>(&s, t * nd)?;
        let mut inj = tmp::<f32>(&s, t * ni)?;
        {
            let (ndi, ldi) = (nd as i32, n as i32);
            let mut b = s.launch_builder(&pk.hc_reduce_dn);
            b.arg(&part).arg(&ksi).arg(&ti).arg(&ndi).arg(&ldi).arg(&div).arg(&mut down).arg(&mut inj);
            unsafe { b.launch(flat(t * n))? };
        }
        Ok(Some((down, inj)))
    }

    /// SD6: the HC down and inject projections in one pass over the f16 rows (dense_gemm3hp_inj: the inject's split-K
    /// follows the down's: KL 0.1533 → 0.1561 for −5 % of the GEMM; opt-in BESPOKE_PF_HC_INJ=1). None when not applicable.
    fn dense_rows_h_inj(&self, dn: &str, ij: &str, x: &CudaSlice<u16>, t: usize) -> Result<Option<(CudaSlice<f32>, CudaSlice<f32>)>> {
        let pk = self.prefill_k.clone().expect("prefill kernels");
        let Some(k) = pk.dense3hpi.as_ref() else { return Ok(None) };
        if std::env::var("BESPOKE_PF_HC_INJ").as_deref() != Ok("1") || std::env::var("BESPOKE_PF_DENSE3HP").as_deref() == Ok("0")
            || !std::env::var("BESPOKE_PF_DENSE").unwrap_or_default().is_empty() {
            return Ok(None);
        }
        let s = self.gpu.stream.clone();
        let f16w = |name: &str| -> Result<(Option<std::rc::Rc<crate::flashnext::Dense>>, &crate::flashnext::Dense)> {
            let w0 = dget(&self.dense, name)?;
            Ok((self.w16(name, w0)?, w0))
        };
        let (wdd, wd0) = f16w(dn)?;
        let (wid, wi0) = f16w(ij)?;
        let (wd, wi) = (wdd.as_deref().unwrap_or(wd0), wid.as_deref().unwrap_or(wi0));
        let (out, inp) = (wd.shape[0], wd.shape.iter().skip(1).product::<usize>());
        if wd.wtype != 0 || wi.wtype != 0 || wi.shape[0] != 4 || wi.shape.iter().skip(1).product::<usize>() != inp || inp % 8 != 0 || out >= 2048 {
            return Ok(None);
        }
        let blocks = out.div_ceil(64) * 16;
        let target: usize = std::env::var("BESPOKE_PF_DENSE_TARGET").ok().and_then(|v| v.parse().ok()).unwrap_or(328);
        let ksplit = (target / blocks.max(1)).clamp(1, (inp / 512).max(1)).min(16);
        let mut y = tmp::<f32>(&s, t * out)?;
        let mut yi = tmp::<f32>(&s, t * 4)?;
        let mut part = tmp::<f32>(&s, ksplit * t * out)?;
        let mut parti = tmp::<f32>(&s, ksplit * t * 4)?;
        let (ti, oi, ii, ks) = (t as i32, out as i32, inp as i32, ksplit as i32);
        {
            let d2 = pk.dense3hp2.as_ref().filter(|_| Self::m128());
            let mut b = s.launch_builder(d2.map(|k| &k.1).unwrap_or(k));
            b.arg(&wd.data).arg(x).arg(&mut part).arg(&ti).arg(&oi).arg(&ii).arg(&ks).arg(&wi.data).arg(&mut parti);
            let (mt, th) = if d2.is_some() { (128, 256) } else { (64, 128) };
            unsafe { b.launch(g3(out.div_ceil(64), t.div_ceil(mt), ksplit, th, 0))? };
        }
        for (pp, yy, n) in [(&part, &mut y, t * out), (&parti, &mut yi, t * 4)] {
            let ni = n as i32;
            let mut b = s.launch_builder(&pk.dense_reduce);
            b.arg(pp).arg(yy).arg(&ni).arg(&ks);
            unsafe { b.launch(flat(n))? };
        }
        Ok(Some((y, yi)))
    }

    /// The hyper-connection read with f16 normalized rows (cuda L-148, Strata's gr_write_norm_rs / gr_mix_r): norm (after
    /// the inject when `out` is given) → row scales + f16 rows, down and inject GEMMs on the f16 rows, the up-mix
    /// recomputing the normalized values from hs. Bit-identical to the f32-row path. None: not applicable (fall back
    /// before anything ran). BESPOKE_PF_HC16=0: off.
    fn hc16_rows(&self, p: &str, hs: &mut CudaSlice<f32>, out_inj: Option<(&CudaSlice<f32>, &CudaSlice<f32>)>, t: usize)
                 -> Result<Option<(CudaSlice<f32>, Option<CudaSlice<f32>>)>> {
        if t < 256 || std::env::var("BESPOKE_PF_HC16").as_deref() == Ok("0") {
            return Ok(None);
        }
        let pk = self.prefill_k.clone().expect("prefill kernels");
        let Some(gk) = self.gg_k.as_ref() else { return Ok(None) };
        let (h, hc) = (self.cfg.hidden_size, self.cfg.hc_count);
        let wn = dget(&self.dense, &format!("{p}.hc_norm.weight"))?;
        let wup0 = dget(&self.dense, &format!("{p}.input_mix_weight_up.weight"))?;
        let wdn = dget(&self.dense, &format!("{p}.input_mix_weight_down.weight"))?;
        let wij = dget(&self.dense, &format!("{p}.block_inject_weight.weight"))?;
        let ok_w = |w: &crate::flashnext::Dense| matches!(w.wtype, 0 | 3 | 5) || Self::pf_f16(p, w);
        if pk.dense3h.is_none() || !matches!(wn.wtype, 0 | 1) || !ok_w(wdn) || !ok_w(wij) || hc != 4 || h % 32 != 0 {
            return Ok(None);
        }
        let wupd = self.w16(&format!("{p}.input_mix_weight_up.weight"), wup0)?;
        let wup = wupd.as_deref().unwrap_or(wup0);
        let win = wup.shape.iter().skip(1).product::<usize>();
        if !(wup.wtype == 0 && win % 32 == 0 && wup.shape[0] == hc * h) {
            return Ok(None);
        }
        let s = self.gpu.stream.clone();
        let mut rs = tmp::<f32>(&s, t * hc)?;
        let mut xn = tmp::<u16>(&s, t * hc * h)?;
        {
            let (hi, hci, eps) = (h as i32, hc as i32, self.cfg.rms_norm_eps as f32);
            let null: u64 = 0;
            // HC2 (cuda L-207): one float4 per thread in registers, h / 4 threads (BESPOKE_PF_HCNORM_V=0: hc_norm16_rows)
            let v = h % 4 == 0 && h / 4 <= 1024 && std::env::var("BESPOKE_PF_HCNORM_V").as_deref() != Ok("0");
            let mut b = s.launch_builder(if v { &pk.hc_norm16_v } else { &pk.hc_norm16 });
            b.arg(&mut *hs).arg(&null);
            match out_inj {
                Some((o, i)) => { b.arg(o).arg(i); }
                None => { b.arg(&null).arg(&null); }
            }
            b.arg(&hi).arg(&hci).arg(&wn.data).arg(&wn.wtype).arg(&eps).arg(&mut rs).arg(&mut xn);
            let threads = if v { (h / 4) as u32 } else { crate::flashnext::HC_NORM_THREADS };
            unsafe { b.launch(LaunchConfig { grid_dim: ((t * hc) as u32, 1, 1), block_dim: (threads, 1, 1), shared_mem_bytes: 0 })? };
        }
        if std::env::var("BESPOKE_PF_HS_RANGE").as_deref() == Ok("1") {
            // HC3 range check: max |hs| after the inject (the values a norm-folded GEMM would read raw)
            let mut m = s.alloc_zeros::<u32>(1)?;
            let n = (t * hc * h) as i64;
            let mut b = s.launch_builder(&pk.hs_absmax);
            b.arg(&*hs).arg(&n).arg(&mut m);
            unsafe { b.launch(LaunchConfig { grid_dim: (256, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })? };
            let v = s.clone_dtoh(&m)?;
            eprintln!("[hs range] {p} t {t} max |hs| {:.1}", f32::from_bits(v[0]));
        }
        let (ndn, nij) = (format!("{p}.input_mix_weight_down.weight"), format!("{p}.block_inject_weight.weight"));
        let g7 = self.hc_g7_rows(p, &ndn, &nij, &xn, t, hc as f32)?;
        let silu_done = g7.is_some();
        let (mut down, inj0) = match g7 {
            Some((d, i)) => (d, Some(i)),
            None => match self.dense_rows_h_inj(&ndn, &nij, &xn, t)? {
                Some((d, i)) => (d, Some(i)),
                None => match self.dense_rows_h(&ndn, &xn, t)? {
                    Some(d) => (d, None),
                    None => anyhow::bail!("{p}: hc16 down projection not on the split-K path"),
                },
            },
        };
        let (len, div) = (down.len(), hc as f32);
        let n = len as i32;
        if !silu_done {
            let silu = self.k_silu_div();
            let mut b = s.launch_builder(&silu);
            b.arg(&mut down).arg(&n).arg(&div);
            unsafe { b.launch(flat(len))? };
        }
        let mut mixed = tmp::<f32>(&s, t * h)?;
        {
            let (hi, ti, ini) = (h as i32, t as i32, win as i32);
            // SD3a: the projections' f16 / bf16 copies written here (inside a prefill micro-batch; BESPOKE_PF_X16=0: off)
            let x16 = self.pf_x16_on.get() && std::env::var("BESPOKE_PF_X16").as_deref() != Ok("0");
            let (mh, mb) = if x16 { (Some(tmp::<u16>(&s, t * h)?), Some(tmp::<u16>(&s, t * h)?)) } else { (None, None) };
            let null: u64 = 0;
            let (mhp, mbp) = (mh.as_ref().map_or(null, |b| b.device_ptr(&s).0), mb.as_ref().map_or(null, |b| b.device_ptr(&s).0));
            // HC1 (cuda L-206): token tiles fastest, w_up read ~once (BESPOKE_PF_UPMIX_RASTER=0: column blocks fastest)
            let tf = std::env::var("BESPOKE_PF_UPMIX_RASTER").as_deref() != Ok("0");
            let mut b = s.launch_builder(if tf { &gk.hc_upmix2rt } else { &gk.hc_upmix2r });
            b.arg(&wup.data).arg(&down).arg(&*hs).arg(&rs).arg(&wn.data).arg(&wn.wtype).arg(&mut mixed).arg(&ti).arg(&hi).arg(&ini)
                .arg(&mhp).arg(&mbp);
            let grid = if tf { (t.div_ceil(128) as u32, (h / 32) as u32, 1) } else { ((h / 32) as u32, t.div_ceil(128) as u32, 1) };
            // 40,960 B: the GEMM's double-buffered tiles; the sliced epilogue needs 16,896 (SD6: two blocks per SM)
            unsafe { b.launch(LaunchConfig { grid_dim: grid, block_dim: (256, 1, 1), shared_mem_bytes: 40960 })? };
            if let (Some(mh), Some(mb)) = (mh, mb) {
                let src = mixed.device_ptr(&s).0;
                let mut c = self.pf_x16.borrow_mut();
                c.push((src, t * h, 0, mh));
                c.push((src, t * h, 1, mb));
            }
        }
        let inj = match inj0 {
            Some(i) => i,
            None => match self.dense_rows_h(&nij, &xn, t)? {
                Some(i) => i,
                None => anyhow::bail!("{p}: hc16 inject projection not on the split-K path"),
            },
        };
        Ok(Some((mixed, Some(inj))))
    }

    fn inject_rows(&self, hs: &mut CudaSlice<f32>, out: &CudaSlice<f32>, inj: &CudaSlice<f32>, t: usize) -> Result<()> {
        let pk = self.prefill_k.clone().expect("prefill kernels");
        let (h, hc) = (self.cfg.hidden_size as i32, self.cfg.hc_count as i32);
        let ti = t as i32;
        let mut b = self.gpu.stream.launch_builder(&pk.hc_inject);
        b.arg(hs).arg(out).arg(inj).arg(&h).arg(&hc).arg(&ti);
        unsafe { b.launch(flat(t * (h * hc) as usize))? };
        Ok(())
    }

    /// Prefill `tokens` (row i's n-gram table ids in `ngram_ids[i]`) in ubatches; returns the logits after the last
    /// token. Continues from the current position (prefix already consumed).
    /// Prefill primitives on T pseudo-random rows vs the decode path row by row: relative RMS error per check.
    pub fn prefill_selftest(&mut self) -> Result<Vec<(String, f64)>> {
        let c = self.cfg.clone();
        let s = self.gpu.stream.clone();
        let t = 5usize;
        let rows = |n: usize| -> Vec<f32> { (0..t * n).map(|i| (((i * 7919 + 13) % 2003) as f32 / 1001.5 - 1.0) * 0.5).collect() };
        let rel = |a: &[f32], b: &[f32]| -> f64 {
            let (mut num, mut den) = (0f64, 0f64);
            for (x, y) in a.iter().zip(b) {
                num += ((x - y) as f64).powi(2);
                den += (*y as f64).powi(2);
            }
            (num / den.max(1e-30)).sqrt()
        };
        let mut out = vec![];
        let l0 = format!("{P}.layers.0");
        let attn_l = c.layer_types.iter().position(|t| t == "full_attention").unwrap_or(3);
        // EXL3 rows (head, a GDN projection, an attention projection).
        for name in ["lm_head".to_string(), format!("{l0}.linear_attn.in_proj_qkv"), format!("{P}.layers.{attn_l}.self_attn.o_proj")] {
            let lin = &self.exl3[&name];
            let (k, n) = (lin.k, lin.n);
            let x = rows(k);
            let xd = s.clone_htod(&x)?;
            let yb = s.clone_dtoh(&self.exl3_rows(&name, &xd, t)?)?;
            let mut yr = vec![];
            for r in 0..t {
                let xr = s.clone_htod(&x[r * k..(r + 1) * k])?;
                yr.extend(s.clone_dtoh(&self.lin_pub(&name, &xr)?)?);
            }
            out.push((format!("exl3_rows {name} [{k}x{n}]"), rel(&yb, &yr)));
        }
        // Multi-row decode GEMV (speculative verify), T = 2 / 5.
        for tt in [2usize, 5] {
            let name = format!("{l0}.linear_attn.in_proj_qkv");
            let k = self.exl3[&name].k;
            let x: Vec<f32> = (0..tt * k).map(|i| (((i * 7919 + 13) % 2003) as f32 / 1001.5 - 1.0) * 0.5).collect();
            let xd = s.clone_htod(&x)?;
            let yb = s.clone_dtoh(&self.lin_rows(&name, &xd, tt)?)?;
            let mut yr = vec![];
            for r in 0..tt {
                let xr = s.clone_htod(&x[r * k..(r + 1) * k])?;
                yr.extend(s.clone_dtoh(&self.lin_pub(&name, &xr)?)?);
            }
            out.push((format!("lin_rows T={tt} {name}"), rel(&yb, &yr)));
        }
        // Decode GEMV bandwidth on real tensors (100 back-to-back calls, synchronized).
        if std::env::var("BESPOKE_GEMV_BENCH").is_ok() {
            let attn_l2 = attn_l;
            for name in [
                format!("{P}.layers.{attn_l2}.self_attn.q_proj"),
                format!("{l0}.linear_attn.in_proj_qkv"),
                format!("{l0}.linear_attn.out_proj"),
                format!("{l0}.mlp.shared_expert.gate_proj"),
                "lm_head".to_string(),
            ] {
                let lin = &self.exl3[&name];
                let (k, n) = (lin.k, lin.n);
                let bytes = lin.trellis.len() * 2;
                let x = s.clone_htod(&vec![0.01f32; k])?;
                for _ in 0..3 {
                    let _ = self.lin_pub(&name, &x)?;
                }
                s.synchronize()?;
                let t0 = std::time::Instant::now();
                for _ in 0..100 {
                    let _ = self.lin_pub(&name, &x)?;
                }
                s.synchronize()?;
                let dt = t0.elapsed().as_secs_f64() / 100.0;
                out.push((format!("gemv {name} [{k}x{n}] {:.1} us, {:.0} GB/s", dt * 1e6, bytes as f64 / dt / 1e9), 0.0));
            }
        }
        // Dense rows (hyper-connection mixing weight).
        let dn = format!("{l0}.attn_hyper_connection.input_mix_weight_down.weight");
        {
            let w = dget(&self.dense, &dn)?;
            let inp = w.shape.iter().skip(1).product::<usize>();
            let x = rows(inp);
            let xd = s.clone_htod(&x)?;
            let yb = s.clone_dtoh(&self.dense_rows(&dn, &xd, t)?)?;
            let mut yr = vec![];
            for r in 0..t {
                let xr = s.clone_htod(&x[r * inp..(r + 1) * inp])?;
                yr.extend(s.clone_dtoh(&self.gemv_pub(&dn, &xr)?)?);
            }
            out.push((format!("dense_rows {dn} {:?}", w.shape), rel(&yb, &yr)));
        }
        // Gated residual (final mixer, no combine; layer 0 attention HC with combine).
        let (h, hc) = (c.hidden_size, c.hc_count);
        for (p, combine) in [(format!("{P}.hyper_connection_mixer"), false), (format!("{l0}.attn_hyper_connection"), true)] {
            let x = rows(hc * h);
            let xd = s.clone_htod(&x)?;
            let (mb, ib) = self.gated_residual_rows(&p, &xd, t, combine)?;
            let mb = s.clone_dtoh(&mb)?;
            let (mut mr, mut ir) = (vec![], vec![]);
            for r in 0..t {
                let xr = s.clone_htod(&x[r * hc * h..(r + 1) * hc * h])?;
                let (m, i) = self.gated_residual_pub(&p, &xr, combine)?;
                mr.extend(s.clone_dtoh(&m)?);
                if let Some(i) = i {
                    ir.extend(s.clone_dtoh(&i)?);
                }
            }
            out.push((format!("gated_residual_rows {p} (mixed)"), rel(&mb, &mr)));
            if let Some(ib) = ib {
                let ib = s.clone_dtoh(&ib)?;
                out.push((format!("gated_residual_rows {p} (inject, {} vs {})", ib.len(), ir.len()), rel(&ib, &ir)));
            }
        }
        Ok(out)
    }

    pub fn prefill(&mut self, tokens: &[u32], ngram_ids: &[Vec<u64>]) -> Result<Vec<f32>> {
        let ta = std::time::Instant::now();
        self.flush_cache()?;
        let tb = std::time::Instant::now();
        self.gdn_settle()?;
        if std::env::var("BESPOKE_PF_TIME").is_ok() {
            eprintln!("[prefill {}] flush_cache {:.1} ms, gdn_settle {:.1} ms", tokens.len(), (tb - ta).as_secs_f64() * 1e3, tb.elapsed().as_secs_f64() * 1e3);
        }
        Ok(self.prefill_impl(tokens, ngram_ids, false)?.pop().unwrap_or_default())
    }

    /// As `prefill`, also taking a state checkpoint at absolute position `ck` (self.pos <= ck <= self.pos + tokens) in
    /// the same pass (cuda LOG L-065): the stateful kernels write the state as they cross that row, so no second pass
    /// for the tokens after it. Equal to prefilling up to `ck`, snapshotting and prefilling the rest (prefill is
    /// independent of the pass length since L-064).
    pub fn prefill_ckpt(&mut self, tokens: &[u32], ngram_ids: &[Vec<u64>], cks: &[usize]) -> Result<Vec<f32>> {
        self.flush_cache()?;
        self.gdn_settle()?;
        ensure!(cks.len() <= 2, "at most two checkpoints per prefill");
        for &ck in cks {
            ensure!(ck >= self.pos && ck <= self.pos + tokens.len(), "checkpoint {ck} outside the prefill");
        }
        ensure!(std::env::var("BESPOKE_PF_GDN").as_deref() != Ok("1"), "mid-pass checkpoints need the gdn_seq2 scan");
        let s = self.gpu.stream.clone();
        let t_sh = std::time::Instant::now();
        let lens: Vec<usize> = self.state_bufs().iter().map(|b| b.len()).collect();
        self.pf_ck.clear();
        for &ck in cks {
            let mut shadows = vec![];
            for &n in &lens {
                shadows.push(s.alloc_zeros::<f32>(n)?);
            }
            self.pf_ck.push((ck, shadows));
        }
        let ta = std::time::Instant::now();
        let r = self.prefill(tokens, ngram_ids);
        let tb = std::time::Instant::now();
        let cps = std::mem::take(&mut self.pf_ck);
        let l = r?;
        for (ck, shadows) in cps {
            let ptrs: Vec<(u64, usize)> = shadows.iter().map(|b| (b.device_ptr(&s).0, b.len() * 4)).collect();
            self.snapshot_from(ck, ptrs)?;
        }
        if std::env::var("BESPOKE_PF_TIME").is_ok() {
            eprintln!("[prefill {}] checkpoint shadows {:.1} ms, prefill {:.1} ms, snapshots {:.1} ms", tokens.len(),
                      (ta - t_sh).as_secs_f64() * 1e3, (tb - ta).as_secs_f64() * 1e3, tb.elapsed().as_secs_f64() * 1e3);
        }
        Ok(l)
    }

    /// (local row, shadow pointer) for checkpoint `which` (0 / 1) of a stateful kernel over `t` rows starting at
    /// `self.pf_row_abs`, writing state buffer number `idx` (state_bufs order); (-1, 0) when not in this launch.
    fn ck_args(&self, which: usize, idx: usize, t: usize) -> (i32, u64) {
        match self.pf_ck.get(which) {
            Some((ck, sh)) if *ck >= self.pf_row_abs && *ck <= self.pf_row_abs + t => {
                ((*ck - self.pf_row_abs) as i32, sh[idx].device_ptr(&self.gpu.stream).0)
            }
            _ => (-1, 0),
        }
    }

    /// Index of layer l's conv (which 0) or recurrent state (which 1) in state_bufs order.
    fn state_idx(&self, l: usize, which: u8) -> usize {
        let mut i = 0;
        for (j, st) in self.layers.iter().enumerate() {
            if st.conv.is_some() {
                if j == l && which == 0 {
                    return i;
                }
                i += 1;
            }
            if st.s.is_some() {
                if j == l && which == 1 {
                    return i;
                }
                i += 1;
            }
        }
        i // the PLE history comes after every layer's buffers
    }

    /// As `prefill`, but logits for every position (testing against references).
    pub fn prefill_all(&mut self, tokens: &[u32], ngram_ids: &[Vec<u64>]) -> Result<Vec<Vec<f32>>> {
        self.flush_cache()?;
        self.gdn_settle()?;
        self.prefill_impl(tokens, ngram_ids, true)
    }

    /// As `prefill`, but logits only at `want` (positions within `tokens`, ascending), in that order.
    pub fn prefill_at(&mut self, tokens: &[u32], ngram_ids: &[Vec<u64>], want: &[usize]) -> Result<Vec<Vec<f32>>> {
        self.flush_cache()?;
        self.gdn_settle()?;
        self.pf_want = Some(want.to_vec());
        let r = self.prefill_impl(tokens, ngram_ids, true);
        self.pf_want = None;
        r
    }

    fn prefill_impl(&mut self, tokens: &[u32], ngram_ids: &[Vec<u64>], all: bool) -> Result<Vec<Vec<f32>>> {
        if self.cache.strata {
            self.flush_cache()?;
            self.cache_land()?;
        }
        let tq = std::time::Instant::now();
        self.stage_stats_report(", before a prefill");
        ensure!(!tokens.is_empty() && tokens.len() == ngram_ids.len(), "prefill: bad input");
        ensure!(self.pos + tokens.len() <= self.max_ctx, "context full");
        self.ensure_kv_inner(self.pos + tokens.len(), false)?;
        if std::env::var("BESPOKE_PF_TIME").is_ok() {
            eprintln!("[prefill {}] stage report + ensure_kv {:.1} ms", tokens.len(), tq.elapsed().as_secs_f64() * 1e3);
        }
        // The elastic expert slots give their VRAM back for the prefill's temporaries, and return after it.
        let tm = std::env::var("BESPOKE_PF_TIME").is_ok();
        let t0 = std::time::Instant::now();
        // Strata policy: the residents before the prompt, most used first (put back after it, as Strata refills lent slots)
        let held: Vec<(usize, usize)> = if self.cache.strata {
            let ne = self.cfg.num_experts;
            let mut v: Vec<(usize, usize)> = self.cache.map.keys().copied().collect();
            v.sort_by(|a, b| self.cache.usage[b.0 * ne + b.1].total_cmp(&self.cache.usage[a.0 * ne + a.1]).then(a.cmp(b)));
            v
        } else {
            vec![]
        };
        // Our policy: the residents (and scores) before the prompt, re-admitted after it (Strata's lent-slot refill;
        // BESPOKE_PF_HELD=0: refill on demand during decode, as before)
        let held2: Vec<((usize, usize), f64)> = if !self.cache.strata && std::env::var("BESPOKE_PF_HELD").as_deref() != Ok("0") {
            self.cache.held()
        } else {
            vec![]
        };
        self.elastic_shrink()?;
        let t1 = std::time::Instant::now();
        // BESPOKE_CUPROF_PREFILL=N: profiler capture range = the first prefill of at least N tokens (nsys
        // --capture-range=cudaProfilerApi --capture-range-end=stop-shutdown).
        let prof = std::env::var("BESPOKE_CUPROF_PREFILL").ok().and_then(|v| v.parse::<usize>().ok()).is_some_and(|n| tokens.len() >= n);
        if prof {
            self.gpu.stream.synchronize()?;
            crate::profiler(true);
        }
        let r = self.prefill_impl_inner(tokens, ngram_ids, all);
        { let mut wc = self.pf_wcache.borrow_mut(); wc.0.clear(); wc.1 = 0; let mut w16 = self.pf_w16.borrow_mut(); w16.0.clear(); w16.1 = 0; }   // no dequantized weights held into decode
        *self.pf_qsa.borrow_mut() = None;   // L-210: nor the pass's score scratch
        if prof {
            self.gpu.stream.synchronize()?;
            crate::profiler(false);
        }
        let t2 = std::time::Instant::now();
        // Chunks a long prompt borrowed come back (empty) while the startup margin stays free (cuda LOG L-041).
        if self.cache.base_present() < self.cache.n_base {
            self.gpu.stream.synchronize()?;
            // The pass's freed buffers go back to the device first (neon #6.1): measured before the trim, free VRAM left
            // released sized chunks unrestored and elastic_grow (which trims) handed the room out as uniform slots.
            // BESPOKE_PF_TRIM=0: the old order.
            if std::env::var("BESPOKE_PF_TRIM").as_deref() != Ok("0") {
                trim_mem_pool();
            }
            let margin = std::env::var("BESPOKE_MARGIN_MIB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1536) << 20;
            let n = self.cache.restore_chunks(self.gpu, margin)?;
            if tm && n > 0 {
                eprintln!("[prefill] restored {n} expert-cache slots");
            }
        }
        self.elastic_grow()?;
        if self.cache.strata {
            let tr = std::time::Instant::now();
            let ne = self.cfg.num_experts;
            // sized slots: lent chunks are carved back (a chunk release meanwhile may have uploaded their uniform carving)
            if !self.cache.slot_layer.is_empty() {
                self.gpu.stream.memcpy_htod(&self.cache.slot_host, &mut self.cache.slot_tab)?;
            }
            let mut n = self.cache.admit_keys(self.gpu, self.store, &held, &mut self.resid_host, ne)?;
            n += self.cache.fill_ranked(self.gpu, self.store, &mut self.resid_host, ne)?;
            if n > 0 {
                self.gpu.stream.memcpy_htod(&self.resid_host, &mut self.resid_dev)?;
                if tm {
                    self.gpu.stream.synchronize()?;
                    eprintln!("[prefill {}] Strata policy: {n} lent expert-cache slots refilled in {:.0} ms", tokens.len(), tr.elapsed().as_secs_f64() * 1e3);
                }
            }
        }
        if !held2.is_empty() {
            let tr = std::time::Instant::now();
            let ne = self.cfg.num_experts;
            let n = self.cache.admit_scored(self.gpu, self.store, &held2, &mut self.resid_host, ne)?;
            if n > 0 {
                self.gpu.stream.memcpy_htod(&self.resid_host, &mut self.resid_dev)?;
                if tm {
                    self.gpu.stream.synchronize()?;
                    eprintln!("[prefill {}] {n} lent expert-cache slots refilled with their residents in {:.0} ms", tokens.len(), tr.elapsed().as_secs_f64() * 1e3);
                }
            }
        }
        // Refill the slots the prompt emptied with the best evicted experts (BESPOKE_PF_REFILL=1; neutral, cuda LOG L-093).
        if std::env::var("BESPOKE_PF_REFILL").as_deref() == Ok("1") {
            let tr = std::time::Instant::now();
            let (ne, nl) = (self.cfg.num_experts, self.cfg.num_hidden_layers);
            let n = self.cache.refill(self.gpu, self.store, &mut self.resid_host, ne, nl)?;
            if n > 0 {
                self.gpu.stream.memcpy_htod(&self.resid_host, &mut self.resid_dev)?;
                if std::env::var("BESPOKE_PF_TIME").is_ok() {
                    self.gpu.stream.synchronize()?;
                    eprintln!("[prefill {}] refilled {n} expert-cache slots in {:.0} ms", tokens.len(), tr.elapsed().as_secs_f64() * 1e3);
                }
            }
        }
        if tm {
            eprintln!("[prefill {}] elastic shrink {:.0} ms, passes {:.0} ms, elastic grow {:.0} ms", tokens.len(),
                      (t1 - t0).as_secs_f64() * 1e3, (t2 - t1).as_secs_f64() * 1e3, t2.elapsed().as_secs_f64() * 1e3);
        }
        // The stage-stats window after a prompt times decode rounds only.
        if let Some(st) = self.stage_stats.as_mut() {
            st.2 = std::time::Instant::now();
        }
        r
    }

    fn prefill_impl_inner(&mut self, tokens: &[u32], ngram_ids: &[Vec<u64>], all: bool) -> Result<Vec<Vec<f32>>> {
        // Layer-major passes (default): every layer over up to BESPOKE_PF_PASS tokens before the next, so each
        // non-resident expert crosses PCIe once per pass instead of once per micro-batch. BESPOKE_PF_PASS=0: the old
        // token-major micro-batches.
        // Default pass size follows the VRAM margin kept beside the expert cache (a 4,096-token pass needs ~3 GB;
        // the default 1.5 GB margin keeps ~650 more expert slots for decode, cuda LOG L-013).
        let margin: usize = std::env::var("BESPOKE_MARGIN_MIB").ok().and_then(|v| v.parse().ok()).unwrap_or(1536);
        // MoE combine per expert chunk (no t * nr * h buffer) lets a pass cover most prompts: each non-resident expert
        // then crosses PCIe once per prompt.
        let mut pass: usize = std::env::var("BESPOKE_PF_PASS").ok().and_then(|v| v.parse().ok()).unwrap_or(16384);
        let _ = margin;
        // C1 (2026-11-16): prompts ending past BESPOKE_PF_DEEP (131,072) prefill in BESPOKE_PF_PASS_DEEP-token passes
        // (default 16,384 since L-211, after the L-210 scratch fix: 256k +7.7 %; was 8,192): free VRAM drifts down over deep 16k passes (the stream-ordered pool's reservation grows with
        // the depth-sized temporaries) and the 200k prompt's pass at 147,456 ran out of memory; with 8k passes the
        // 200k prompt prefills (2,042 tok/s) and decodes. Pass length doesn't change the result (L-064).
        let deep: usize = std::env::var("BESPOKE_PF_DEEP").ok().and_then(|v| v.parse().ok()).unwrap_or(131072);
        if self.pos + tokens.len() > deep {
            pass = pass.min(std::env::var("BESPOKE_PF_PASS_DEEP").ok().and_then(|v| v.parse().ok()).unwrap_or(16384));
        }
        // A requested pass size (BESPOKE_PF_PASS) is fitted to VRAM and borrows like the default; BESPOKE_PF_PASS_FORCE=1
        // takes it as is.
        if pass > 0 && std::env::var("BESPOKE_PF_PASS_FORCE").is_err() {
            // Fit the pass to free VRAM (activations ~80 KB per token beside a 600 MB reserve; free includes the
            // mempool's spare reservation).
            let (free, _) = cudarc::driver::result::mem_get_info()?;
            let mut spare = 0usize;
            unsafe {
                let mut pool: cudarc::driver::sys::CUmemoryPool = std::ptr::null_mut();
                if cudarc::driver::sys::cuDeviceGetMemPool(&mut pool, 0) == cudarc::driver::sys::CUresult::CUDA_SUCCESS {
                    let (mut res, mut used) = (0u64, 0u64);
                    let a = cudarc::driver::sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT;
                    let b = cudarc::driver::sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_CURRENT;
                    if cudarc::driver::sys::cuMemPoolGetAttribute(pool, a, &mut res as *mut u64 as *mut _) == cudarc::driver::sys::CUresult::CUDA_SUCCESS
                        && cudarc::driver::sys::cuMemPoolGetAttribute(pool, b, &mut used as *mut u64 as *mut _) == cudarc::driver::sys::CUresult::CUDA_SUCCESS
                    {
                        spare = res.saturating_sub(used) as usize;
                    }
                }
            }
            // KV streaming (Phase K): one layer's staging copy up to the prompt's end lives beside the pass (it grows with
            // depth, not with the pass: ~2 KiB per cell for K and V; the W5 64k OOM, L-105).
            let kv_stage = if self.layers.iter().any(|st| st.kvs.is_some()) {
                (self.pos + tokens.len()).div_ceil(crate::flashnext::KVP) * crate::flashnext::KVP
                    * self.kv_stage_cell_bytes(self.rec_only_ok() && self.pos + tokens.len() > 2 * self.cfg.indexer_budget) * kv_stage_copies()
            } else {
                0
            };
            // reserve BESPOKE_PF_FIT_RESERVE_MIB (default 800; was 600: 16k passes ran out of memory now and then with the
            // desktop's own VRAM use on VENE, cuda L-190)
            let fit_res: usize = std::env::var("BESPOKE_PF_FIT_RESERVE_MIB").ok().and_then(|v| v.parse().ok()).unwrap_or(800);
            let mut fit = (free + spare).saturating_sub((fit_res << 20) + kv_stage) / (80 << 10);
            // A long prompt borrows expert-cache chunks for bigger passes (each pass streams every non-resident
            // expert once, ~1 s): down to half the base slots (cuda LOG L-041). BESPOKE_PF_BORROW=0 turns it off.
            let desired = pass.min(tokens.len());
            if fit < desired && std::env::var("BESPOKE_PF_BORROW").as_deref() != Ok("0") {
                let n_exp = self.cfg.num_experts;
                let floor = self.cache.n_base * std::env::var("BESPOKE_PF_BORROW_FLOOR_PCT").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(50) / 100;
                self.gpu.stream.synchronize()?;
                let got = self.cache.release_chunks(self.gpu, (desired - fit) * (80 << 10), floor, &mut self.resid_host, n_exp)?;
                self.gpu.stream.memcpy_htod(&self.cache.stage_addrs(), &mut self.stage_tab_dev)?;
                if let Some(d) = self.dma.as_ref() { d.set_addrs(&self.cache.stage_addrs()); }
                self.gpu.stream.memcpy_htod(&self.resid_host, &mut self.resid_dev)?;
                fit += got / (80 << 10);
                if std::env::var("BESPOKE_PF_TIME").is_ok() {
                    eprintln!("[prefill {}] borrowed {} MiB of expert cache: pass {} tokens", tokens.len(), got >> 20, fit.min(desired));
                }
            }
            pass = pass.min(fit.max(1024));
        }
        if pass > 0 {
            // In-prompt checkpoints every BESPOKE_PCACHE_EVERY fresh tokens (default 16,384; 0 = off; Strata's
            // --prompt-cache-every, WORKPLAN N.3e): passes end at those boundaries (prefill is pass-length independent,
            // L-064) and the state is snapshotted there, so a later prompt sharing only a prefix can resume inside.
            let every: usize = std::env::var("BESPOKE_PCACHE_EVERY").ok().and_then(|v| v.parse().ok()).unwrap_or(16384);
            let mut out = vec![];
            let mut i = 0;
            // The next pass's n-gram rows are read into the page cache while this pass computes (BESPOKE_PF_WARM=0
            // off): cold rows are random NVMe reads, ~1.2 s per 16k tokens, that stalled the GPU between passes.
            let warm_on = std::env::var("BESPOKE_PF_WARM").as_deref() != Ok("0") && !self.cfg.ple_layer_ids.is_empty();
            let mut warming: Option<std::thread::JoinHandle<()>> = None;
            // WORKPLAN B6 (cuda L-190): the first pass's n-gram gather is exposed (the next passes' are read while the
            // previous one computes): a 16k-row first pass stalled at the PLE layer ~0.9 s for its rows. A long prompt's
            // first pass can be cut to BESPOKE_PF_FIRST rows (default 0 = off: the extra pass cost more than it hid,
            // fresh pf32k 14.0 → 14.7 s at 4,096).
            let first: usize = std::env::var("BESPOKE_PF_FIRST").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
            let first = if warm_on && first > 0 && tokens.len() > 2 * first && pass > first { first } else { usize::MAX };
            while i < tokens.len() {
                let mut t = pass.min(tokens.len() - i);
                if i == 0 {
                    t = t.min(first);
                }
                if every > 0 {
                    t = t.min((i / every + 1) * every - i);
                }
                let last = i + t == tokens.len();
                if let Some(h) = warming.take() {
                    let tj = std::time::Instant::now();
                    let _ = h.join();
                    if std::env::var("BESPOKE_PF_TIME").is_ok() {
                        eprintln!("[prefill] warm join {:.1} ms", tj.elapsed().as_secs_f64() * 1e3);
                    }
                }
                if warm_on && !last {
                    // Started by prefill_pass once this pass's own rows are gathered (no contention with them).
                    let j = i + t;
                    let mut t2 = pass.min(tokens.len() - j);
                    if every > 0 {
                        t2 = t2.min((j / every + 1) * every - j);
                    }
                    if std::env::var("BESPOKE_PF_NG_NEXT").as_deref() != Ok("0") {
                        self.pf_next_ids = Some(ngram_ids[j..j + t2].to_vec());
                    } else {
                        self.pf_warm_next = Some(ngram_ids[j..j + t2].iter().flatten().copied().collect());
                    }
                }
                self.pf_off = i;
                // BESPOKE_PF_MEM=1: the pass's peak device-pool use (stream-ordered allocations) beside free VRAM.
                let mem = std::env::var("BESPOKE_PF_MEM").is_ok();
                let mut pool: cudarc::driver::sys::CUmemoryPool = std::ptr::null_mut();
                let free0 = if mem {
                    unsafe {
                        cudarc::driver::sys::cuDeviceGetMemPool(&mut pool, 0);
                        let mut z = 0u64;
                        let a = cudarc::driver::sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_HIGH;
                        cudarc::driver::sys::cuMemPoolSetAttribute(pool, a, &mut z as *mut u64 as *mut _);
                    }
                    cudarc::driver::result::mem_get_info()?.0
                } else {
                    0
                };
                out.extend(self.prefill_pass(&tokens[i..i + t], &ngram_ids[i..i + t], if all { 2 } else if last { 1 } else { 0 })?);
                warming = self.pf_warming.take().or(warming);
                if mem {
                    let mut high = 0u64;
                    unsafe {
                        let a = cudarc::driver::sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_HIGH;
                        cudarc::driver::sys::cuMemPoolGetAttribute(pool, a, &mut high as *mut u64 as *mut _);
                    }
                    eprintln!("[prefill pass {t}] pool peak {} MiB, free before {} MiB", high >> 20, free0 >> 20);
                }
                i += t;
                if every > 0 && !last && i % every == 0 {
                    self.state_snapshot()?;
                }
            }
            return Ok(out);
        }
        let ub: usize = std::env::var("BESPOKE_UBATCH").ok().and_then(|v| v.parse().ok()).unwrap_or(1024);
        let mut out = vec![];
        let mut i = 0;
        while i < tokens.len() {
            let t = ub.min(tokens.len() - i);
            let last_ub = i + t == tokens.len();
            out.extend(self.prefill_ubatch(&tokens[i..i + t], &ngram_ids[i..i + t], if all { 2 } else if last_ub { 1 } else { 0 })?);
            i += t;
        }
        Ok(out)
    }

    /// Batched decode step (speculative verify, SPEC "Batched decode step"): consume T <= 8 tokens at pos .. pos+T-1
    /// and return T logit rows. Row-batched mixers / HC / head; the MoE runs per row through the decode path
    /// (GPU routing, no host sync).
    pub fn step_multi(&mut self, tokens: &[u32], ngram_ids: &[Vec<u64>]) -> Result<Vec<Vec<f32>>> {
        self.cache_land()?;
        let c = self.cfg.clone();
        let (h, hc, t) = (c.hidden_size, c.hc_count, tokens.len());
        ensure!((1..=8).contains(&t) && ngram_ids.len() == t, "step_multi: 1..=8 tokens");
        ensure!(self.pos + t <= self.max_ctx, "context full");
        self.ensure_kv(self.pos + t)?;
        let s = self.gpu.stream.clone();
        let t_start = std::time::Instant::now();
        let p0 = self.pos;
        let row = hc * h;
        let mut emb = Vec::with_capacity(t * row);
        for &tok in tokens {
            let e = self.ck.row_f32(&format!("{P}.embed_tokens.weight"), tok as usize)?;
            for _ in 0..hc {
                emb.extend_from_slice(&e);
            }
        }
        let mut hs = s.clone_htod(&emb)?;
        s.memset_zeros(&mut self.stage_ctr)?;
        for l in 0..crate::flashnext::debug_layers(c.num_hidden_layers) {
            if c.ple_layer_ids.contains(&(l + 1)) {
                self.ple_rows(l, &mut hs, ngram_ids)?;
            }
            let attn = c.layer_types[l] == "full_attention";
            let (mixed, inj) = self.gated_residual_rows(&format!("{P}.layers.{l}.attn_hyper_connection"), &hs, t, true)?;
            let out = if attn { self.attn_rows(l, &mixed, t, p0, false)? } else { self.gdn_rows(l, &mixed, t)? };
            self.inject_rows(&mut hs, &out, inj.as_ref().unwrap(), t)?;
            let (mixed, inj) = self.gated_residual_rows(&format!("{P}.layers.{l}.mlp_hyper_connection"), &hs, t, true)?;
            let mut out = tmp::<f32>(&s, t * h)?;
            for r in 0..t {
                let mut xr = tmp::<f32>(&s, h)?;
                s.memcpy_dtod(&mixed.slice(r * h..(r + 1) * h), &mut xr)?;
                let y = self.moe_pub(l, &xr)?;
                s.memcpy_dtod(&y, &mut out.slice_mut(r * h..(r + 1) * h))?;
            }
            self.inject_rows(&mut hs, &out, inj.as_ref().unwrap(), t)?;
        }
        self.pos += t;
        if std::env::var("BESPOKE_MULTI_TIME").is_ok() {
            let enq = t_start.elapsed().as_secs_f64();
            s.synchronize()?;
            eprintln!("[step_multi T={t}] host enqueue {:.1} ms, GPU done at {:.1} ms", enq * 1e3, t_start.elapsed().as_secs_f64() * 1e3);
        }
        s.memcpy_dtod(&hs.slice((t - 1) * row..t * row), &mut self.last_hs)?;
        let (mixed, _) = self.gated_residual_rows(&format!("{P}.hyper_connection_mixer"), &hs, t, false)?;
        let lg = s.clone_dtoh(&self.lin_rows("lm_head", &mixed, t)?)?;
        Ok(lg.chunks(c.vocab_size).map(|r| r.to_vec()).collect())
    }

    /// Batched decode step, graph-captured per (T, QSA bucket): same math as `step_multi`, built from the decode
    /// kernels (positions come from the per-row scalars on the device) so a graph replays at any position.
    pub fn step_multi2(&mut self, tokens: &[u32], ngram_ids: &[Vec<u64>]) -> Result<Vec<Vec<f32>>> {
        let hzp = std::time::Instant::now();
        self.flush_cache()?;
        self.cache_land()?;
        self.gdn_settle()?;
        let t_pre = hzp.elapsed();
        let c = self.cfg.clone();
        let (h, hc, t) = (c.hidden_size, c.hc_count, tokens.len());
        ensure!((1..=8).contains(&t) && ngram_ids.len() == t, "step_multi2: 1..=8 tokens");
        ensure!(self.pos + t <= self.max_ctx, "context full");
        self.ensure_kv(self.pos + t)?;
        let s = self.gpu.stream.clone();
        let p0 = self.pos;
        let ratio = c.indexer_compress_ratio;
        let hz0 = std::time::Instant::now();
        let mut t_emb = std::time::Duration::ZERO;
        // Strata's PLE flag (default since cuda L-183: bit-identical, in-run ~1 %; BESPOKE_PLE_FLAG=0 / feature noplef: off): with graphs, the n-gram rows are read after the launch while the
        // graph runs the layers before the PLE layer (ple_wait holds it there); otherwise first, as before.
        let graphs_pre = self.prof.is_none() && std::env::var("BESPOKE_GRAPH").as_deref() != Ok("0")
            && (p0 + 1 <= c.indexer_budget) == (p0 + t <= c.indexer_budget);
        let defer = graphs_pre && !c.ple_layer_ids.is_empty()
            && std::env::var("BESPOKE_PLE_FLAG").as_deref() != Ok("0") && !bespoke_cpu::ab_feature("noplef");
        self.ple_defer = defer;
        if defer {
            self.ple_ctr = self.ple_ctr.wrapping_add(1);
        }
        // Every row's n-gram rows in one parallel batch (D.S W1.1: sequential reads were ~1.1 ms per verify).
        let tn = std::time::Instant::now();
        let all_ids: Vec<u64> = ngram_ids.iter().flatten().copied().collect();
        let mut ng_rows = if defer { vec![].into_iter() } else { self.ngram.rows(&all_ids)?.into_iter() };
        let mut t_ng = tn.elapsed();
        for (r, &tok) in tokens.iter().enumerate() {
            let ta = std::time::Instant::now();
            let emb = if self.emb_tab == 0 { self.ck.row_f32(&format!("{P}.embed_tokens.weight"), tok as usize)? } else { vec![] };
            let tb = std::time::Instant::now();
            let mut ng = Vec::with_capacity(c.ple_embed_dim);
            if !defer {
                for _ in &ngram_ids[r] {
                    ng.extend(ng_rows.next().unwrap());
                }
            }
            t_emb += tb - ta;
            let n_vis = p0 + r + 1;
            let dense = n_vis <= c.indexer_budget;
            let nb = n_vis / ratio;
            let n_sel = if dense { n_vis } else { c.indexer_budget + (n_vis - nb * ratio) };
            let prm = [(p0 + r) as i32, n_vis as i32, n_sel as i32, nb as i32, n_sel.div_ceil(64) as i32, if r == 0 { self.ple_ctr } else { 0 }, 0, tok as i32];
            unsafe {
                if self.emb_tab == 0 {
                    for st in 0..hc {
                        std::ptr::copy_nonoverlapping(emb.as_ptr(), self.emb_m_host.add((r * hc + st) * h), h);
                    }
                }
                std::ptr::copy_nonoverlapping(ng.as_ptr(), self.ng_m_host.add(r * c.ple_embed_dim), ng.len());
                std::ptr::copy_nonoverlapping(prm.as_ptr(), self.prm_m_host.add(r * 8), 8);
            }
        }
        self.spec_buffers()?;
        let hz1 = std::time::Instant::now();
        let first_dense = p0 + 1 <= c.indexer_budget;
        let last_dense = p0 + t <= c.indexer_budget;
        let graphs_on = self.prof.is_none() && std::env::var("BESPOKE_GRAPH").as_deref() != Ok("0") && first_dense == last_dense;
        // one graph set per in-run A/B arm (BESPOKE_AB): capture-time choices follow the arm
        let key = (t, (!first_dense) as usize + 2 * bespoke_cpu::ab_arm() as usize);
        if graphs_on {
            if !self.graphs_m.contains_key(&key) {
                if crate::flashnext::vram_log_on() {
                    crate::flashnext::vram_log(&format!("verify graph capture ({t} rows, pos {p0})"));
                }
                if std::env::var("BESPOKE_AB").is_ok() {
                    eprintln!("[ab] verify graph capture t {t} key {key:?} arm {}", bespoke_cpu::ab_arm());
                }
                self.copy_tail.borrow_mut().take();
                s.begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
                let r = self.step_body_multi(t, p0);
                let _ = self.join_copy();
                let g = s.end_capture(cudarc::driver::sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)?;
                r?;
                self.graphs_m.insert(key, g.ok_or_else(|| anyhow!("empty graph"))?);
            }
            self.graphs_m[&key].launch()?;
            if defer {
                // the rows while the graph runs, then the flag (after the rows are visible: release ordering)
                let tn = std::time::Instant::now();
                let rows = match self.ngram.rows(&all_ids) {
                    Ok(r) => r,
                    Err(e) => {
                        // never leave the graph spinning: raise the flag, then fail
                        unsafe { std::ptr::write_volatile(self.ple_flag, self.ple_ctr) };
                        let _ = s.synchronize();
                        return Err(e);
                    }
                };
                let mut it = rows.into_iter();
                for r in 0..t {
                    let mut ng = Vec::with_capacity(c.ple_embed_dim);
                    for _ in &ngram_ids[r] {
                        ng.extend(it.next().unwrap());
                    }
                    unsafe { std::ptr::copy_nonoverlapping(ng.as_ptr(), self.ng_m_host.add(r * c.ple_embed_dim), ng.len()) };
                }
                std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                unsafe { std::ptr::write_volatile(self.ple_flag, self.ple_ctr) };
                std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                t_ng = tn.elapsed();
            }
        } else {
            self.step_body_multi(t, p0)?;
        }
        let hz2 = std::time::Instant::now();
        // D.S.W11 G1: the verify left the recurrent state as it was; spec_rollback (or gdn_settle) commits the kept rows.
        if Self::gdn_commit_on() {
            self.gdn_pending = Some(t);
        }
        self.pos += t;
        self.spec_last = (p0, t);
        self.spec_toks = tokens.to_vec();
        s.synchronize()?;
        let hz3 = std::time::Instant::now();
        let lg = if self.cands_mode && Self::cands_graph_on() && self.cands_dev != 0 {
            let h = unsafe { std::slice::from_raw_parts(self.cands_host as *const i32, t * 64) };
            let h: Vec<i32> = h.iter().map(|x| unsafe { std::ptr::read_volatile(x) }).collect();
            self.last_cands = Self::parse_cands(&h, t);
            vec![]
        } else if self.cands_mode {
            self.last_cands = self.topk_rows(&self.logits_m_dev, t)?;
            vec![]
        } else {
            s.clone_dtoh(&self.logits_m_dev.slice(0..t * c.vocab_size))?
        };
        let hz4 = std::time::Instant::now();
        self.route_rows = tokens.len();
        self.cache_update_deferred()?;
        self.route_rows = 1;
        if std::env::var("BESPOKE_HOST_TIME").is_ok() {
            use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
            static N: AtomicU64 = AtomicU64::new(0);
            static A: [AtomicU64; 8] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0),
                                        AtomicU64::new(0), AtomicU64::new(0)];
            for (i, d) in [hz1 - hz0, hz2 - hz1, hz3 - hz2, hz4 - hz3, t_emb, t_ng, t_pre, hz4.elapsed()].iter().enumerate() {
                A[i].fetch_add(d.as_nanos() as u64, Relaxed);
            }
            // experts staged over PCIe in this verify (the planner's slot counter, all layers)
            static ST: AtomicU64 = AtomicU64::new(0);
            if let Ok(v) = s.clone_dtoh(&self.stage_ctr) {
                ST.fetch_add(v[0].max(0) as u64, Relaxed);
            }
            if N.load(Relaxed) % 64 == 63 {
                eprintln!("[step_multi2] PCIe-staged experts per verify {:.2} ({:.3} per layer)", ST.load(Relaxed) as f64 / 64.0,
                          ST.swap(0, Relaxed) as f64 / 64.0 / c.num_hidden_layers as f64);
            }
            if N.fetch_add(1, Relaxed) % 64 == 63 {
                let f = |i: usize| A[i].swap(0, Relaxed) as f64 / 64e6;
                eprintln!("[step_multi2] flush/land/settle {:.2} ms, host prep {:.2} ms (embedding {:.2}, n-gram rows {:.2}, {} ids per row), launch {:.2} ms, GPU wait {:.2} ms, logits copy {:.2} ms, cache update {:.2} ms",
                          f(6), f(0), f(4), f(5), ngram_ids[0].len(), f(1), f(2), f(3), f(7));
            }
        }
        if self.cands_mode {
            return Ok(vec![vec![]; t]);
        }
        Ok(lg.chunks(c.vocab_size).map(|r| r.to_vec()).collect())
    }

    /// Allocate the rollback buffers once (outside graph capture).
    fn spec_buffers(&mut self) -> Result<()> {
        let c = self.cfg.clone();
        let s = self.gpu.stream.clone();
        if self.cands_host == 0 {
            // the verify graph's candidates in mapped host memory (cuda L-185)
            let mut p: *mut std::ffi::c_void = std::ptr::null_mut();
            let r = unsafe { cudarc::driver::sys::cuMemHostAlloc(&mut p, 8 * 64 * 4, cudarc::driver::sys::CU_MEMHOSTALLOC_DEVICEMAP) };
            ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "cuMemHostAlloc (candidates): {r:?}");
            let mut d: cudarc::driver::sys::CUdeviceptr = 0;
            let r = unsafe { cudarc::driver::sys::cuMemHostGetDevicePointer_v2(&mut d, p, 0) };
            ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "cuMemHostGetDevicePointer (candidates): {r:?}");
            self.cands_host = p as usize;
            self.cands_dev = d;
        }
        if Self::gdn_commit_on() {
            // D.S.W11 G1: per-row terms at 8-row capacity (layer-major) and the per-GDN-layer state pointer tables,
            // instead of the snapshot (113 MB) and the per-layer rollback inputs.
            if self.g_terms.is_some() {
                return Ok(());
            }
            use cudarc::driver::DevicePtr;
            let (nk, nv, dk, dv) = (c.linear_num_key_heads, c.linear_num_value_heads, c.linear_key_head_dim, c.linear_value_head_dim);
            let ch = 2 * nk * dk + nv * dv;
            let gls: Vec<usize> = (0..c.num_hidden_layers).filter(|&l| c.layer_types[l] != "full_attention").collect();
            let n = gls.len() * 8;
            self.g_terms = Some([
                s.alloc_zeros::<f32>(n * nv)?,
                s.alloc_zeros::<f32>(n * nk * dk)?,
                s.alloc_zeros::<f32>(n * nv * dv)?,
                s.alloc_zeros::<f32>(n * ch)?,
                s.alloc_zeros::<f32>(8 * c.hc_count * c.hidden_size)?,
            ]);
            let sp: Vec<u64> = gls.iter().map(|&l| self.layers[l].s.as_ref().unwrap().device_ptr(&s).0).collect();
            let cp: Vec<u64> = gls.iter().map(|&l| self.layers[l].conv.as_ref().unwrap().device_ptr(&s).0).collect();
            self.g_ptrs = Some((s.clone_htod(&sp)?, s.clone_htod(&cp)?));
            return Ok(());
        }
        if self.spec_snap.is_some() {
            return Ok(());
        }
        let n: usize = self.state_bufs().iter().map(|b| b.len()).sum();
        self.spec_snap = Some(s.alloc_zeros::<f32>(n)?);
        self.spec_ple_hs = Some(s.alloc_zeros::<f32>(8 * c.hc_count * c.hidden_size)?);
        let (nk, nv) = (c.linear_num_key_heads, c.linear_num_value_heads);
        let nq = 2 * nk * c.linear_key_head_dim + nv * c.linear_value_head_dim;
        let nz = nv * c.linear_value_head_dim;
        for l in 0..c.num_hidden_layers {
            if c.layer_types[l] != "full_attention" {
                self.spec_gdn_in.insert(l, s.alloc_zeros::<f32>(8 * (nq + nz + 2 * nv))?);
            }
        }
        Ok(())
    }

    /// Keep only the first `keep` rows of the last step_multi2: restore the recurrent state from before it and
    /// replay the kept rows through the GDN / PLE recurrences (no weights). Attention KV beyond is overwritten later.
    pub fn spec_rollback(&mut self, keep: usize) -> Result<()> {
        let (p0, t) = self.spec_last;
        ensure!(self.pos == p0 + t && keep >= 1 && keep <= t, "spec_rollback: no matching step_multi2");
        // The MTP layer's KV for the kept rows but the last (whose next token is not known yet: the next MTP call).
        if keep > 1 {
            let row = self.cfg.hc_count * self.cfg.hidden_size;
            let hs = self.hs_m_dev.clone();
            let toks = self.spec_toks[1..keep].to_vec();
            self.mtp_kv_rows(&hs.slice(0..(keep - 1) * row), &toks, p0)?;
        }
        if Self::gdn_commit_on() {
            // D.S.W11 G1: commit the kept rows (also keep == t); one graph per kept-row count.
            let graphs_on = self.prof.is_none() && std::env::var("BESPOKE_GRAPH").as_deref() != Ok("0");
            let s = self.gpu.stream.clone();
            let row = self.cfg.hc_count * self.cfg.hidden_size;
            if graphs_on {
                let key = (0usize, keep);
                if !self.graphs_rb.contains_key(&key) {
                    self.copy_tail.borrow_mut().take();
                    s.begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
                    let r = self.gdn_commit_launch(keep).and_then(|_| {
                        s.memcpy_dtod(&self.hs_m_dev.slice((keep - 1) * row..keep * row), &mut self.last_hs)?;
                        Ok(())
                    });
                    let _ = self.join_copy();
                    let g = s.end_capture(cudarc::driver::sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)?;
                    r?;
                    self.graphs_rb.insert(key, g.ok_or_else(|| anyhow!("empty graph"))?);
                }
                self.graphs_rb[&key].launch()?;
            } else {
                self.gdn_commit_launch(keep)?;
                s.memcpy_dtod(&self.hs_m_dev.slice((keep - 1) * row..keep * row), &mut self.last_hs)?;
            }
            self.gdn_pending = None;
            self.pos = p0 + keep;
            self.spec_last = (p0, keep);
            return self.flush_or_defer();
        }
        if keep == t {
            return self.flush_or_defer();
        }
        // The restore + replay has no position-dependent arguments: one graph per (rows, kept rows) removes ~150 eager
        // launches and copies per rejected round from the host's clock (L-112). Same kernels in the same order.
        let graphs_on = self.prof.is_none() && std::env::var("BESPOKE_GRAPH").as_deref() != Ok("0")
            && std::env::var("BESPOKE_RB_GRAPH").as_deref() != Ok("0");
        if graphs_on {
            let s = self.gpu.stream.clone();
            let key = (t, keep);
            if !self.graphs_rb.contains_key(&key) {
                self.copy_tail.borrow_mut().take();
                s.begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
                let r = self.spec_rollback_body(keep);
                let _ = self.join_copy();
                let g = s.end_capture(cudarc::driver::sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)?;
                r?;
                self.graphs_rb.insert(key, g.ok_or_else(|| anyhow!("empty graph"))?);
            }
            self.graphs_rb[&key].launch()?;
        } else {
            self.spec_rollback_body(keep)?;
        }
        self.pos = p0 + keep;
        self.spec_last = (p0, keep);
        // The deferred cache update runs on the host while the GPU executes the rollback.
        self.flush_or_defer()
    }

    /// cuda L-183: a verify's deferred cache update (cache_apply: Strata's adaptation decisions, copies queued) left
    /// pending at accept and run while the GPU computes the next round's first draft (mtp_run), off the round's host
    /// path; every other entry (step, prefill, the next verify) still flushes first. Nothing the draft reads changes:
    /// the cache's tables land at the next window start. BESPOKE_FLUSH_LATE=0 / feature flushearly: flush at accept.
    pub(crate) fn flush_late() -> bool {
        static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *V.get_or_init(|| std::env::var("BESPOKE_FLUSH_LATE").as_deref() != Ok("0")) && !bespoke_cpu::ab_feature("flushearly")
    }

    fn flush_or_defer(&mut self) -> Result<()> {
        if Self::flush_late() && self.has_mtp() {
            return Ok(());
        }
        self.flush_cache()
    }

    /// spec_rollback's device work: restore the recurrent state, replay the kept rows, copy the last kept hidden state.
    fn spec_rollback_body(&mut self, keep: usize) -> Result<()> {
        let c = self.cfg.clone();
        let (h, hc) = (c.hidden_size, c.hc_count);
        let row = hc * h;
        let s = self.gpu.stream.clone();
        use cudarc::driver::DevicePtr;
        {
            let snap = self.spec_snap.take().unwrap();
            let mut off = 0usize;
            let ptrs: Vec<(u64, usize)> = self.state_bufs().iter().map(|b| (b.device_ptr(&s).0, b.len())).collect();
            for (dp, n) in ptrs {
                let src = snap.device_ptr(&s).0 + (off * 4) as u64;
                let r = unsafe { cudarc::driver::sys::cuMemcpyDtoDAsync_v2(dp, src, n * 4, s.cu_stream()) };
                ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "restore: {r:?}");
                off += n;
            }
            self.spec_snap = Some(snap);
        }
        let (nk, nv) = (c.linear_num_key_heads, c.linear_num_value_heads);
        let nq = 2 * nk * c.linear_key_head_dim + nv * c.linear_value_head_dim;
        let nz = nv * c.linear_value_head_dim;
        let nb = nv;
        for l in 0..c.num_hidden_layers {
            if c.ple_layer_ids.contains(&(l + 1)) {
                let ph = self.spec_ple_hs.take().unwrap();
                for r in 0..keep {
                    let mut hr = tmp::<f32>(&s, row)?;
                    s.memcpy_dtod(&ph.slice(r * row..(r + 1) * row), &mut hr)?;
                    let mut ng = tmp::<f32>(&s, c.ple_embed_dim)?;
                    s.memcpy_dtod(&self.ng_m_dev.slice(r * c.ple_embed_dim..(r + 1) * c.ple_embed_dim), &mut ng)?;
                    self.ple_core(l, &mut hr, &ng)?;
                }
                self.spec_ple_hs = Some(ph);
            }
            if c.layer_types[l] != "full_attention" {
                let gi = self.spec_gdn_in.remove(&l).unwrap();
                let (oz, oa, ob) = (8 * nq, 8 * nq + 8 * nz, 8 * nq + 8 * nz + 8 * nb);
                if Self::gdn_rows_on() {
                    // The kept rows in one launch pair (same kernels as the verify and plain decode, L-114).
                    let _ = self.gdn_core_rows(l, &gi.slice(0..keep * nq), &gi.slice(oz..oz + keep * nz), &gi.slice(oa..oa + keep * nb),
                                               &gi.slice(ob..ob + keep * nb), keep)?;
                } else {
                    for r in 0..keep {
                        let _ = self.gdn_core(
                            l,
                            &gi.slice(r * nq..(r + 1) * nq),
                            &gi.slice(oz + r * nz..oz + (r + 1) * nz),
                            &gi.slice(oa + r * nb..oa + (r + 1) * nb),
                            &gi.slice(ob + r * nb..ob + (r + 1) * nb),
                        )?;
                    }
                }
                self.spec_gdn_in.insert(l, gi);
            }
        }
        // The kept rows' last hidden state is the MTP input.
        s.memcpy_dtod(&self.hs_m_dev.slice((keep - 1) * row..keep * row), &mut self.last_hs)?;
        Ok(())
    }

    fn step_body_multi(&mut self, t: usize, p0: usize) -> Result<()> {
        let c = self.cfg.clone();
        let (h, hc) = (c.hidden_size, c.hc_count);
        let s = self.gpu.stream.clone();
        let row = hc * h;
        use cudarc::driver::DevicePtr;
        let cp = |dst: u64, src: *const std::ffi::c_void, bytes: usize| -> Result<()> {
            let r = unsafe { cudarc::driver::sys::cuMemcpyHtoDAsync_v2(dst, src, bytes, s.cu_stream()) };
            ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "staging copy: {r:?}");
            Ok(())
        };
        cp(self.prm_m_dev.device_ptr(&s).0, self.prm_m_host as *const _, 8 * 8 * 4)?;
        self.emb_stage_into(&s, self.prm_m_dev.device_ptr(&s).0, self.emb_m_dev.device_ptr(&s).0, self.emb_m_host, t, c.hc_count)?;
        if !self.ple_defer {
            cp(self.ng_m_dev.device_ptr(&s).0, self.ng_m_host as *const _, t * c.ple_embed_dim * 4)?;
        }
        s.memset_zeros(&mut self.stage_ctr)?;
        // Recurrent state before this step (for speculation rollback; not needed with D.S.W11 G1's commit).
        let commit = Self::gdn_commit_on();
        if !commit {
            let mut snap = self.spec_snap.take().unwrap();
            let mut off = 0usize;
            let ptrs: Vec<(u64, usize)> = self.state_bufs().iter().map(|b| (b.device_ptr(&s).0, b.len())).collect();
            for (dp, n) in ptrs {
                let dst = snap.device_ptr(&s).0 + (off * 4) as u64;
                let r = unsafe { cudarc::driver::sys::cuMemcpyDtoDAsync_v2(dst, dp, n * 4, s.cu_stream()) };
                ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "snapshot: {r:?}");
                off += n;
            }
            let _ = &mut snap;
            self.spec_snap = Some(snap);
        }
        let mut hs = tmp::<f32>(&s, t * row)?;
        s.memcpy_dtod(&self.emb_m_dev.slice(0..t * row), &mut hs)?;
        let prm_base = self.prm_m_dev.device_ptr(&s).0;
        self.mark("m_setup")?;
        if let Some(m) = self.mix_ts.as_mut() {
            m.i = 0;
        }
        self.mts("start")?;
        for l in 0..crate::flashnext::debug_layers(c.num_hidden_layers) {
            let qsa = c.layer_types[l] == "full_attention";
            if c.ple_layer_ids.contains(&(l + 1)) {
                if self.ple_defer {
                    // Strata's PLE flag: wait here (not before the embedding) for the host's n-gram rows, then copy them
                    let (fl, pb) = (self.ple_flag_dev, prm_base);
                    let mut b = s.launch_builder(&self.k.ple_wait);
                    b.arg(&fl).arg(&pb);
                    unsafe { b.launch(cudarc::driver::LaunchConfig { grid_dim: (1, 1, 1), block_dim: (1, 1, 1), shared_mem_bytes: 0 })? };
                    cp(self.ng_m_dev.device_ptr(&s).0, self.ng_m_host as *const _, t * c.ple_embed_dim * 4)?;
                }
                if !commit {
                    let mut ph = self.spec_ple_hs.take().unwrap();
                    s.memcpy_dtod(&hs, &mut ph.slice_mut(0..t * row))?;
                    self.spec_ple_hs = Some(ph);
                }
                // cuda L-183: all rows at once (ple_core_rows; BESPOKE_PLE_ROWS=0 or feature plerow: row by row)
                if commit && t > 1 && std::env::var("BESPOKE_PLE_ROWS").as_deref() != Ok("0") && !bespoke_cpu::ab_feature("plerow") {
                    let mut ng = tmp::<f32>(&s, t * c.ple_embed_dim)?;
                    s.memcpy_dtod(&self.ng_m_dev.slice(0..t * c.ple_embed_dim), &mut ng)?;
                    self.ple_core_rows(l, &mut hs, &ng, t)?;
                } else {
                    for r in 0..t {
                        let mut hr = tmp::<f32>(&s, row)?;
                        s.memcpy_dtod(&hs.slice(r * row..(r + 1) * row), &mut hr)?;
                        let mut ng = tmp::<f32>(&s, c.ple_embed_dim)?;
                        s.memcpy_dtod(&self.ng_m_dev.slice(r * c.ple_embed_dim..(r + 1) * c.ple_embed_dim), &mut ng)?;
                        self.ple_core_m(l, &mut hr, &ng, if commit { Some(r) } else { None })?;
                        s.memcpy_dtod(&hr, &mut hs.slice_mut(r * row..(r + 1) * row))?;
                    }
                }
            }
            self.mark("m_ple")?;
            self.mts("ple")?;
            let attn = c.layer_types[l] == "full_attention";
            let (mixed, inj) = self.gated_residual_rows(&format!("{P}.layers.{l}.attn_hyper_connection"), &hs, t, true)?;
            self.mark("m_hc")?;
            self.mts(if qsa { "Q hc0 norm+down" } else { "G hc0 norm+down" })?;
            let out = if attn {
                let p = format!("{P}.layers.{l}.self_attn");
                // Strata's side mixer (BESPOKE_QSA_BRANCH / A/B feature qsabranch): the indexer (its projection, each row's
                // index key / query, block scores, top-k) on a branch of the graph beside the q / k / v projections and
                // the K / V append; joined before the selected pages are resolved. The selection buffer comes from the main
                // stream (freed there, after its readers); the branch's own temporaries live and die on the branch.
                let branch = crate::flashnext::qsa_branch_on() && (p0 + 1 <= c.indexer_budget) == (p0 + t <= c.indexer_budget);
                let (q_raw, k_raw, v_raw, qk, pre) = if branch {
                    let max_sel = c.indexer_budget + c.indexer_compress_ratio;
                    let mut sel = tmp::<i32>(&s, t * max_sel)?;
                    let ms = self.mix_stream.clone();
                    let e0 = s.record_event(None)?;
                    ms.wait(&e0)?;
                    *self.st_over.borrow_mut() = Some(ms.clone());
                    let qk = self.lins(&[format!("{p}.indexer.index_qk_proj")], &mixed, t);
                    *self.st_over.borrow_mut() = None;
                    let qk = qk?.pop().unwrap();
                    self.qsa_index_select(l, &qk, t, prm_base, p0, &mut sel, &ms)?;
                    // everything on the branch (the projection's free included) before the join's event
                    drop(qk);
                    let e1 = ms.record_event(None)?;
                    let mut pr = self.lins(&[format!("{p}.q_proj"), format!("{p}.k_proj"), format!("{p}.v_proj")], &mixed, t)?;
                    let (v_raw, k_raw, q_raw) = (pr.pop().unwrap(), pr.pop().unwrap(), pr.pop().unwrap());
                    (q_raw, k_raw, v_raw, None, Some((sel, e1)))
                } else {
                    let mut pr = self.lins(&[format!("{p}.q_proj"), format!("{p}.k_proj"), format!("{p}.v_proj"), format!("{p}.indexer.index_qk_proj")], &mixed, t)?;
                    let (qk, v_raw, k_raw, q_raw) = (pr.pop().unwrap(), pr.pop().unwrap(), pr.pop().unwrap(), pr.pop().unwrap());
                    (q_raw, k_raw, v_raw, Some(qk), None)
                };
                self.mts("Q q/k/v/idx proj")?;
                let (nq, nk, ni) = (q_raw.len() / t, k_raw.len() / t, qk.as_ref().map(|x| x.len() / t).unwrap_or(0));
                let na = c.num_attention_heads * c.head_dim;
                let att = if let Some(att) = self.attention_rows_core(l, &q_raw, &k_raw, &v_raw, qk.as_ref(), t, prm_base, p0, pre)? {
                    att
                } else {
                let mut att = tmp::<f32>(&s, t * na)?;
                for r in 0..t {
                    let a = self.attention_core(
                        l,
                        &q_raw.slice(r * nq..(r + 1) * nq),
                        &k_raw.slice(r * nk..(r + 1) * nk),
                        &v_raw.slice(r * nk..(r + 1) * nk),
                        &qk.as_ref().ok_or_else(|| anyhow!("BESPOKE_QSA_BRANCH needs the rows attention path"))?.slice(r * ni..(r + 1) * ni),
                        prm_base + (r * 8 * 4) as u64,
                        p0 + r,
                    )?;
                    s.memcpy_dtod(&a, &mut att.slice_mut(r * na..(r + 1) * na))?;
                }
                att
                };
                self.mts("Q attention core")?;
                let o = self.lin_rows(&format!("{p}.o_proj"), &att, t)?;
                self.mts("Q out-proj")?;
                o
            } else {
                let p = format!("{P}.layers.{l}.linear_attn");
                // D.S.W11 G2 (with the G1 verify): qkv and z in one count-2 launch sequence.
                let qz = if commit && self.dense.contains_key(&format!("{p}.in_proj_ab.weight")) { self.lin_qz(l, &mixed, t)? } else { None };
                let abn = format!("{p}.in_proj_ab.weight");
                // cuda L-185 (Strata's side mixer, SIDE_MIXER=2 on sm_86): the a / b gates on one side stream and the z
                // projection on another, beside qkv (z is read only after the recurrence); each output the in-line
                // launch's. Opt-in (BESPOKE_GDN_SIDE=1 / feature gdnside): token-exact but no gain in-run on the 3090
                // (two memory-bound projections side by side), cuda L-185.
                let side = commit && qz.is_none() && self.dense.contains_key(&abn)
                    && (std::env::var("BESPOKE_GDN_SIDE").as_deref() == Ok("1") || bespoke_cpu::ab_feature("gdnside"));
                let mut side_ab: Option<CudaSlice<f32>> = None;
                let (sa, sb) = (self.mix_stream.clone(), self.sh_stream.clone());
                let (qkv, z) = if qz.is_some() {
                    (tmp::<f32>(&s, 1)?, tmp::<f32>(&s, 1)?)
                } else if side {
                    let ev = s.record_event(None)?;
                    sa.wait(&ev)?;
                    sb.wait(&ev)?;
                    *self.st_over.borrow_mut() = Some(sa.clone());
                    let ab = self.gemv_t(&abn, &mixed, t);
                    *self.st_over.borrow_mut() = Some(sb.clone());
                    let zr = self.lins(&[format!("{p}.in_proj_z")], &mixed, t);
                    *self.st_over.borrow_mut() = None;
                    side_ab = Some(ab?);
                    let z = zr?.pop().unwrap();
                    let qkv = self.lins(&[format!("{p}.in_proj_qkv")], &mixed, t)?.pop().unwrap();
                    let (ea, eb) = (sa.record_event(None)?, sb.record_event(None)?);
                    s.wait(&ea)?;
                    s.wait(&eb)?;
                    (qkv, z)
                } else {
                    {
                        let mut pr = self.lins(&[format!("{p}.in_proj_qkv"), format!("{p}.in_proj_z")], &mixed, t)?;
                        let z = pr.pop().unwrap();
                        (pr.pop().unwrap(), z)
                    }
                };
                self.mts("G qkv/z proj")?;
                // D.S.W11 G2 with the G1 verify: one GEMV over the merged in_proj_ab rows, a / b read at row stride 2·nv.
                if commit && self.dense.contains_key(&abn) {
                    let nv = c.linear_num_value_heads;
                    let ab = match side_ab.take() {
                        Some(ab) => ab,
                        None => self.gemv_t(&abn, &mixed, t)?,
                    };
                    self.mts("G ab proj")?;
                    let outs = match qz.as_ref() {
                        // qkv rows contiguous at [0, t·nq), z rows at stride nq after them.
                        Some((y, nq)) => self.gdn_core_rows_m(l, &y.slice(0..t * nq), &y.slice(t * nq..), &ab.slice(..), &ab.slice(nv..), t, true, 2 * nv, *nq)?,
                        None => self.gdn_core_rows_m(l, &qkv.slice(..), &z.slice(..), &ab.slice(..), &ab.slice(nv..), t, true, 2 * nv, 0)?,
                    };
                    self.mts("G conv+rec core")?;
                    if side {
                        // the branches' buffers are freed on their streams after the core read them, then they rejoin
                        let ev = s.record_event(None)?;
                        sa.wait(&ev)?;
                        sb.wait(&ev)?;
                        drop((ab, z));
                        let (ea, eb) = (sa.record_event(None)?, sb.record_event(None)?);
                        s.wait(&ea)?;
                        s.wait(&eb)?;
                    }
                    let o = self.lin_rows(&format!("{p}.out_proj"), &outs, t)?;
                    self.mts("G out-proj")?;
                    self.mark("m_gdn")?;
                    self.inject_rows(&mut hs, &o, inj.as_ref().unwrap(), t)?;
                    self.mts("G hc0 up")?;
                    let (mixed2, inj2) = self.gated_residual_rows(&format!("{P}.layers.{l}.mlp_hyper_connection"), &hs, t, true)?;
                    self.mark("m_hc")?;
                    self.mts("G hc1 norm+down")?;
                    // As the common tail below (t >= 2 in a verify; BESPOKE_MOE_MULTI=0 keeps the per-row MoE).
                    let mo = if t > 1 && std::env::var("BESPOKE_MOE_MULTI").as_deref() != Ok("0") {
                        self.moe_multi(l, &mixed2, t)?
                    } else {
                        let mut mo = tmp::<f32>(&s, t * h)?;
                        for r in 0..t {
                            let mut xr = tmp::<f32>(&s, h)?;
                            s.memcpy_dtod(&mixed2.slice(r * h..(r + 1) * h), &mut xr)?;
                            let y = self.moe_pub(l, &xr)?;
                            s.memcpy_dtod(&y, &mut mo.slice_mut(r * h..(r + 1) * h))?;
                        }
                        mo
                    };
                    self.mts("G moe")?;
                    self.inject_rows(&mut hs, &mo, inj2.as_ref().unwrap(), t)?;
                    self.mts("G hc1 up")?;
                    self.mark("m_moe")?;
                    continue;
                }
                let bb = self.gemv_t(&format!("{p}.in_proj_b.weight"), &mixed, t)?;
                let a = self.gemv_t(&format!("{p}.in_proj_a.weight"), &mixed, t)?;
                let (nq, nz, nb) = (qkv.len() / t, z.len() / t, bb.len() / t);
                if !commit {
                    let mut gi = self.spec_gdn_in.remove(&l).unwrap();
                    let (oz, oa, ob) = (8 * nq, 8 * nq + 8 * nz, 8 * nq + 8 * nz + 8 * nb);
                    s.memcpy_dtod(&qkv, &mut gi.slice_mut(0..t * nq))?;
                    s.memcpy_dtod(&z, &mut gi.slice_mut(oz..oz + t * nz))?;
                    s.memcpy_dtod(&a, &mut gi.slice_mut(oa..oa + t * nb))?;
                    s.memcpy_dtod(&bb, &mut gi.slice_mut(ob..ob + t * nb))?;
                    self.spec_gdn_in.insert(l, gi);
                }
                // All rows in two launches, state in registers; the single-row path runs the same kernels (L-114).
                let outs = if Self::gdn_rows_on() {
                    self.gdn_core_rows_m(l, &qkv.slice(..), &z.slice(..), &a.slice(..), &bb.slice(..), t, commit, 0, 0)?
                } else {
                    let mut outs = tmp::<f32>(&s, t * nz)?;
                    for r in 0..t {
                        let o = self.gdn_core(
                            l,
                            &qkv.slice(r * nq..(r + 1) * nq),
                            &z.slice(r * nz..(r + 1) * nz),
                            &a.slice(r * nb..(r + 1) * nb),
                            &bb.slice(r * nb..(r + 1) * nb),
                        )?;
                        s.memcpy_dtod(&o, &mut outs.slice_mut(r * nz..(r + 1) * nz))?;
                    }
                    outs
                };
                self.lin_rows(&format!("{p}.out_proj"), &outs, t)?
            };
            self.mark(if attn { "m_attn" } else { "m_gdn" })?;
            self.inject_rows(&mut hs, &out, inj.as_ref().unwrap(), t)?;
            self.mts(if qsa { "Q hc0 up" } else { "G hc0 up" })?;
            let (mixed, inj) = self.gated_residual_rows(&format!("{P}.layers.{l}.mlp_hyper_connection"), &hs, t, true)?;
            self.mark("m_hc")?;
            self.mts(if qsa { "Q hc1 norm+down" } else { "G hc1 norm+down" })?;
            let mo = if t > 1 && std::env::var("BESPOKE_MOE_MULTI").as_deref() != Ok("0") {
                self.moe_multi(l, &mixed, t)?
            } else {
                let mut mo = tmp::<f32>(&s, t * h)?;
                for r in 0..t {
                    let mut xr = tmp::<f32>(&s, h)?;
                    s.memcpy_dtod(&mixed.slice(r * h..(r + 1) * h), &mut xr)?;
                    let y = self.moe_pub(l, &xr)?;
                    s.memcpy_dtod(&y, &mut mo.slice_mut(r * h..(r + 1) * h))?;
                }
                mo
            };
            self.mts(if qsa { "Q moe" } else { "G moe" })?;
            self.inject_rows(&mut hs, &mo, inj.as_ref().unwrap(), t)?;
            self.mts(if qsa { "Q hc1 up" } else { "G hc1 up" })?;
            self.mark("m_moe")?;
        }
        s.memcpy_dtod(&hs, &mut self.hs_m_dev.slice_mut(0..t * row))?;
        s.memcpy_dtod(&hs.slice((t - 1) * row..t * row), &mut self.last_hs)?;
        let (mixed, _) = self.gated_residual_rows(&format!("{P}.hyper_connection_mixer"), &hs, t, false)?;
        self.mts("head hc")?;
        let lg = self.lin_rows("lm_head", &mixed, t)?;
        s.memcpy_dtod(&lg, &mut self.logits_m_dev.slice_mut(0..t * c.vocab_size))?;
        if Self::cands_graph_on() && self.cands_dev != 0 {
            // WORKPLAN P1a: the rows' top-32 candidates in the graph, into mapped host memory
            self.topk_rows_into(&s, &lg, t, self.cands_dev)?;
        }
        self.mts("head lm")?;
        Ok(())
    }

    /// One layer-major pass over `tokens` (logits: 0 none, 1 last row, 2 every row). The mixers run in micro-batches
    /// of BESPOKE_UBATCH tokens (recurrent / KV state in order); the MoE of each layer runs once over the whole pass.
    fn prefill_pass(&mut self, tokens: &[u32], ngram_ids: &[Vec<u64>], logits: u8) -> Result<Vec<Vec<f32>>> {
        // KV streaming (Phase K): one staging copy per layer for the whole pass, dropped when the pass ends.
        self.kv_pf_end = self.pos + tokens.len();
        // L-211: a pass that starts past the indexer budget runs every micro-batch on the int8 sparse path, which reads
        // only the KV records: no f16 staging copy and no per-pass dequantization of the prefix
        self.pf_rec_only.set(self.rec_only_ok() && self.pos >= self.cfg.indexer_budget);
        if crate::flashnext::vram_log_on() {
            crate::flashnext::vram_log(&format!("prefill pass start (pos {}, {} tokens)", self.pos, tokens.len()));
        }
        let r = self.prefill_pass_inner(tokens, ngram_ids, logits);
        self.kv_pf_done();
        self.pf_rec_only.set(false);
        if crate::flashnext::vram_log_on() {
            crate::flashnext::vram_log(&format!("prefill pass end (pos {}){}", self.pos, if r.is_err() { " FAILED" } else { "" }));
        }
        r
    }

    /// L-211: records-only staging is possible (q8 KV with q8-record VRAM pages, the int8 prefill attention; the pass
    /// start decides the rest). BESPOKE_KV_STAGE_F16=1: always the f16 copy.
    fn rec_only_ok(&self) -> bool {
        let c = &self.cfg;
        crate::flashnext::kv_q8() && self.kv_vram8_on() && std::env::var("BESPOKE_PF_ATTN_Q8").as_deref() != Ok("0")
            && std::env::var("BESPOKE_KV_STAGE_F16").as_deref() != Ok("1")
            && c.num_attention_heads == 12 * c.num_key_value_heads && c.head_dim == 256
    }

    /// Bytes per KV cell of a pass's staging copy (K and V): records only (L-211) or f16 + records.
    fn kv_stage_cell_bytes(&self, rec_only: bool) -> usize {
        let c = &self.cfg;
        let rec = if crate::flashnext::kv_q8() { crate::flashnext::kvq_rec(c) } else { 0 };
        if rec_only { rec * 2 } else { (c.num_key_value_heads * c.head_dim * 2 + rec) * 2 }
    }

    fn prefill_pass_inner(&mut self, tokens: &[u32], ngram_ids: &[Vec<u64>], logits: u8) -> Result<Vec<Vec<f32>>> {
        let c = self.cfg.clone();
        let (h, hc, t) = (c.hidden_size, c.hc_count, tokens.len());
        let s = self.gpu.stream.clone();
        let p0 = self.pos;
        let ub: usize = std::env::var("BESPOKE_UBATCH").ok().and_then(|v| v.parse().ok()).unwrap_or(1024);
        let row = hc * h;
        // BESPOKE_PF_TIME=total: only the whole prefill is timed (no per-layer syncs, which stall the GPU between layers).
        let tm = std::env::var("BESPOKE_PF_TIME").is_ok_and(|v| v != "total");
        // Pool / borrowing lines also with BESPOKE_PF_TIME=total (no syncs involved).
        let tinfo = std::env::var("BESPOKE_PF_TIME").is_ok();
        let t_start = std::time::Instant::now();
        // GGUF: the embedding rows gathered on the device from the pinned GGUF table (as decode does; cuda L-141) instead
        // of host rows from the checkpoint replicated per stream and copied (~300 MB for 8k tokens). BESPOKE_PF_EMB_DEV=0: host.
        let mut hs = if self.gg_emb.is_some() && std::env::var("BESPOKE_PF_EMB_DEV").as_deref() != Ok("0") {
            use cudarc::driver::DevicePtr;
            let mut prm = vec![0i32; t * 8];
            for (r, &tok) in tokens.iter().enumerate() {
                prm[8 * r + 7] = tok as i32;
            }
            let prm_d = s.clone_htod(&prm)?;
            let ta = std::time::Instant::now();
            let hs = tmp::<f32>(&s, t * row)?;
            if tinfo {
                eprintln!("[prefill pass {t}] hs alloc {:.1} ms ({} MiB)", ta.elapsed().as_secs_f64() * 1e3, (t * row * 4) >> 20);
            }
            self.gg_emb_into(&s, prm_d.device_ptr(&s).0, hs.device_ptr(&s).0, t, hc)?;
            hs
        } else {
            let mut emb = Vec::with_capacity(t * row);
            for &tok in tokens {
                let e = self.ck.row_f32(&format!("{P}.embed_tokens.weight"), tok as usize)?;
                for _ in 0..hc {
                    emb.extend_from_slice(&e);
                }
            }
            s.clone_htod(&emb)?
        };
        // The previous pass's last row gets its MTP KV now that its next token (this pass's first) is known.
        if let Some((hrow, pp)) = self.mtp_pend.take() {
            self.mtp_kv_rows(&hrow.slice(..), &tokens[..1], pp)?;
        }
        let t_emb = t_start.elapsed().as_secs_f64();
        let (mut t_mix, mut t_moe) = (0f64, 0f64);
        let mut mixed_all = tmp::<f32>(&s, t * h)?;
        let mut inj_all = tmp::<f32>(&s, t * hc)?;
        // The pass's n-gram rows, gathered once (every PLE layer reads the same rows).
        let tg = std::time::Instant::now();
        // On a thread from here (Strata reads a chunk's PLE rows while the GPU runs; cuda L-143): the first PLE layer
        // joins it, so the rows' reads overlap the layers before it. BESPOKE_PF_NG_ASYNC=0: gathered here.
        let mut ng_job = None;
        let mut ng_all = None;
        if !c.ple_layer_ids.is_empty() {
            // the rows gathered during the previous pass (Strata's second buffer), when they are this pass's
            if let Some((k, h)) = self.pf_next_rows.take() {
                if ngram_ids.first() == Some(&k) {
                    ng_job = Some(h);
                } else {
                    let _ = h.join();
                }
            }
            let handle = if ng_job.is_some() { None } else if std::env::var("BESPOKE_PF_NG_ASYNC").as_deref() != Ok("0") { self.ngram.try_clone() } else { None };
            if ng_job.is_some() {
            } else if let Some(tab) = handle {
                let (ids, d) = (ngram_ids.to_vec(), c.ple_embed_dim);
                ng_job = Some(std::thread::spawn(move || gather_ngram_rows(&tab, d, &ids)));
            } else {
                ng_all = Some(s.clone_htod(&self.gather_ngram(ngram_ids)?)?);
            }
        }
        let n_ng: usize = ngram_ids.iter().map(|r| r.len()).sum();
        let mut ng_ready = |eng: &mut Self, ng_all: &mut Option<CudaSlice<f32>>| -> Result<()> {
            if let Some(h) = ng_job.take() {
                let tw = std::time::Instant::now();
                let rows = h.join().map_err(|_| anyhow!("n-gram gather thread panicked"))??;
                *ng_all = Some(eng.gpu.stream.clone_htod(&rows)?);
                if tinfo {
                    eprintln!("[prefill pass {t}] n-gram rows ready at {:.0} ms ({n_ng} rows; waited {:.0} ms)",
                              tg.elapsed().as_secs_f64() * 1e3, tw.elapsed().as_secs_f64() * 1e3);
                }
            }
            if let Some(ids) = eng.pf_warm_next.take() {
                let nt: usize = std::env::var("BESPOKE_NG_WARM_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(32);
                eng.pf_warming = Some(eng.ngram.warm(ids, nt));
            }
            // the next pass's rows into the second buffer while this pass computes (Strata's double buffering)
            if let Some(ids) = eng.pf_next_ids.take() {
                if let Some(tab) = eng.ngram.try_clone() {
                    let (k, d) = (ids[0].clone(), eng.cfg.ple_embed_dim);
                    eng.pf_next_rows = Some((k, std::thread::spawn(move || gather_ngram_rows(&tab, d, &ids))));
                }
            }
            Ok(())
        };
        if ng_all.is_some() || c.ple_layer_ids.is_empty() {
            ng_ready(self, &mut ng_all)?;
            if tinfo && ng_all.is_some() {
                eprintln!("[prefill pass {t}] n-gram rows gathered in {:.0} ms ({n_ng} rows)", tg.elapsed().as_secs_f64() * 1e3);
            }
        }
        // Prefill expert pool (long passes: nearly every expert of a layer is used): as many slots as the largest
        // per-layer non-resident count, within free VRAM minus a reserve (BESPOKE_PF_POOL_RESERVE_MIB overrides).
        let ne = c.num_experts;
        let nl = c.num_hidden_layers;
        let mut max_missing = (0..nl).map(|l| (0..ne).filter(|&e| self.resid_host[l * ne + e] < 0).count()).max().unwrap_or(0);
        // Reserve for what the pass still allocates (mixer micro-batches, MoE chunk buffers, per-token MoE outputs /
        // router logits). Measured with BESPOKE_PF_MEM (pool off, 8k prompt): ~300 MB + ~59 KB per token (cuda LOG
        // L-041); 320 MB + 64 KB per token. The old 450 MB + 16 KB per token ran a 16k-token pass out of memory.
        // KV streaming (C1, 2026-11-16): the layer's staging copy up to the pass's end is allocated after the pool, and grows
        // with depth (~3.1 KB per cell with q8 records: ~460 MB at 147k) — left out, the first pass past 131,072 of a
        // 200k prompt ran out of memory in the shared expert's output (BESPOKE_VRAM_LOG named prefill.rs gg_rows_gemm).
        let kv_stage = if self.layers.iter().any(|st| st.kvs.is_some()) {
            self.kv_pf_end.max(p0 + t).div_ceil(crate::flashnext::KVP) * crate::flashnext::KVP
                * self.kv_stage_cell_bytes(self.pf_rec_only.get()) * kv_stage_copies()
        } else {
            0
        };
        // The QSA block scores of an attention micro-batch (ub rows × context / ratio floats) grow with depth too (~200 MB
        // at 200k; the 200k prompt's last pass ran out of memory there once the staging copy was counted).
        let qsa_scores = if p0 + t > c.indexer_budget { ub.min(t) * (p0 + t) / c.indexer_compress_ratio.max(1) * 4 } else { 0 };
        // L-210: one scratch for the pass's block scores, sized for its deepest micro-batch and allocated here (before
        // the pool is sized from free VRAM, so it is counted there): every attention layer and micro-batch reuses it.
        // Allocated per micro-batch, each a little larger, the freed blocks were too small to reuse and the pool's
        // reservation grew ~2 GB within a 256k pass (gate g11: out of memory at 254k). BESPOKE_PF_QSA_SCRATCH=0: off.
        let qsa_pre = qsa_scores > 0 && std::env::var("BESPOKE_PF_QSA_SCRATCH").as_deref() != Ok("0");
        *self.pf_qsa.borrow_mut() = if qsa_pre { Some(tmp::<f32>(&s, qsa_scores / 4)?) } else { None };
        // the MoE chunk buffers beyond the 8,192-row chunk the 320 MB base was sized for (down output f32 and the f16
        // activation per row; L-214)
        let moe_rows = |r: usize| r.min(t * c.num_experts_per_tok);
        let moe_extra = (moe_rows(pf_group_rows()).saturating_sub(moe_rows(8192))) * (c.hidden_size * 4 + c.moe_intermediate_size * 2);
        let reserve: usize = std::env::var("BESPOKE_PF_POOL_RESERVE_MIB").ok().and_then(|v| v.parse::<usize>().ok()).map(|m| m << 20)
            .unwrap_or((320 << 20) + t * 64 * 1024 + kv_stage + if qsa_pre { 0 } else { qsa_scores } + pf_w16_budget() + moe_extra);
        // The pool is a plain synchronous allocation outside the stream-ordered memory pool (cuda LOG L-057): from the
        // stream-ordered pool, right after the elastic slots' stream-ordered free, part of it was not mapped when the
        // copy stream's pool copies reached it (Xid 31, copy-engine PDE fault). Both streams are drained and the
        // stream-ordered pool trimmed first, so its spare memory (e.g. the elastic slots freed just before) is back with
        // the device and the pool is sized from the real free memory, leaving `reserve` for the pass's temporaries.
        // BESPOKE_PF_POOL_MIN: smallest pass that streams its non-resident experts through the pool (default 1,024).
        let pool_min: usize = std::env::var("BESPOKE_PF_POOL_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(1024);
        let use_pool = t >= pool_min && std::env::var("BESPOKE_PF_POOL").as_deref() != Ok("0");
        let pool_n = if use_pool {
            s.synchronize()?;
            self.copy.synchronize()?;
            trim_mem_pool();
            let (free, _) = cudarc::driver::result::mem_get_info()?;
            (free.saturating_sub(reserve) / self.cache.slot_bytes).min(max_missing)
        } else {
            0
        };
        if tinfo {
            eprintln!("[prefill pass {t}] expert pool {pool_n} slots (largest per-layer non-resident count {max_missing})");
        }
        let pool_buf = if pool_n > 0 { Some(RawDevBuf::alloc(pool_n * self.cache.slot_bytes)?) } else { None };
        if tinfo {
            eprintln!("[prefill pass {t}] pool ready at {:.0} ms (embedding {:.0} ms)", t_start.elapsed().as_secs_f64() * 1e3, t_emb * 1e3);
        }
        let pool_base = pool_buf.as_ref().map(|b| b.ptr).unwrap_or(0);
        crate::flashnext::dbg_va("prefill pool", pool_base, pool_n * self.cache.slot_bytes);
        // Short of BESPOKE_PF_POOL_SLOTS (default 448: a layer's whole non-resident set in serving) pool slots: borrow the cache's lowest-score slots for the pass
        // (their experts are evicted; the slots come back empty and refill during decode).
        let want: usize = if t >= pool_min && std::env::var("BESPOKE_PF_POOL").as_deref() != Ok("0") {
            std::env::var("BESPOKE_PF_POOL_SLOTS").ok().and_then(|v| v.parse().ok()).unwrap_or(448)
        } else {
            0
        };
        let borrowed = if want > pool_n {
            let b = self.cache.borrow_lowest(want - pool_n, &mut self.resid_host, ne);
            s.memcpy_htod(&self.resid_host, &mut self.resid_dev)?;
            max_missing = (0..nl).map(|l| (0..ne).filter(|&e| self.resid_host[l * ne + e] < 0).count()).max().unwrap_or(0);
            b
        } else {
            vec![]
        };
        let mut pool_addr: Vec<u64> = (0..pool_n).map(|i| pool_base + (i * self.cache.slot_bytes) as u64).collect();
        pool_addr.extend(borrowed.iter().map(|&sl| self.cache.slot_host[sl]));
        for &sl in &borrowed {
            crate::flashnext::dbg_va(&format!("borrowed slot {sl} (base {})", self.cache.n_base), self.cache.slot_host[sl], self.cache.slot_bytes);
        }
        pool_addr.truncate(max_missing);
        let pool_total = pool_addr.len();
        if tinfo {
            eprintln!("[prefill pass {t}] pool: {pool_n} allocated + {} borrowed cache slots", borrowed.len());
        }
        // The previous layer's MoE output while its inject into hs waits for this layer's first norm (cuda L-149).
        let mut pend: Option<CudaSlice<f32>> = None;
        let n_layers = crate::flashnext::debug_layers(c.num_hidden_layers);
        for l in 0..n_layers {
            { let mut wc = self.pf_wcache.borrow_mut(); wc.0.clear(); wc.1 = 0; let mut w16 = self.pf_w16.borrow_mut(); w16.0.clear(); w16.1 = 0; }
            let attn = c.layer_types[l] == "full_attention";
            if pool_total > 0 {
                // The previous layer's MoE has read the pool once the main stream gets here; copy this layer's
                // non-resident experts in on the copy stream while the mixers run.
                let free_ev = s.record_event(None)?;
                self.copy.wait(&free_ev)?;
                let mut map = HashMap::new();
                for (i, e) in (0..ne).filter(|&e| self.resid_host[l * ne + e] < 0).take(pool_total).enumerate() {
                    let (off, len) = self.store.ranges[l][e];
                    let src = unsafe { self.store.host.add(off) } as *const std::ffi::c_void;
                    crate::flashnext::dbg_copy("pf-pool", "copy", pool_addr[i], len);
                    let r = unsafe { cudarc::driver::sys::cuMemcpyHtoDAsync_v2(pool_addr[i], src, len, self.copy.cu_stream()) };
                    ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "prefill pool copy: {r:?}");
                    map.insert(e, pool_addr[i] as usize);
                }
                let ev = self.copy.record_event(None)?;
                self.pf_pool = Some((pool_base, map, ev));
            }
            // KV streaming (K.2b): the next attention layer's prefix, behind this layer's pool copies.
            self.kv_prefetch(l, p0)?;
            let tl = std::time::Instant::now();
            let mut i = 0;
            while i < t {
                let n = ub.min(t - i);
                self.pf_row_abs = p0 + i;
                // SD3a: producer-written f16 / bf16 copies, valid for this micro-batch's buffers only
                self.pf_x16.borrow_mut().clear();
                self.pf_x16_on.set(true);
                // The micro-batch's residual rows worked on in place in hs (cuda L-147: copying them out and back was ~94 MB
                // of device copies per micro-batch, ~0.33 s per pf32k). BESPOKE_PF_HS_ALIAS=0: a copy as before.
                let alias = std::env::var("BESPOKE_PF_HS_ALIAS").as_deref() != Ok("0");
                let mut hc_rows = if alias {
                    use cudarc::driver::DevicePtr;
                    HsAlias::new(&s, hs.device_ptr(&s).0 + (i * row * 4) as u64, n * row)
                } else {
                    let mut r = tmp::<f32>(&s, n * row)?;
                    s.memcpy_dtod(&hs.slice(i * row..(i + n) * row), &mut r)?;
                    HsAlias::owned(r)
                };
                if c.ple_layer_ids.contains(&(l + 1)) {
                    if ng_all.is_none() {
                        ng_ready(self, &mut ng_all)?;
                    }
                    let d = c.ple_embed_dim;
                    let mut eu = tmp::<f32>(&s, n * d)?;
                    s.memcpy_dtod(&ng_all.as_ref().unwrap().slice(i * d..(i + n) * d), &mut eu)?;
                    self.ple_rows_dev(l, &mut hc_rows, &eu, n)?;
                }
                let pa = format!("{P}.layers.{l}.attn_hyper_connection");
                // the previous layer's pending inject for these rows (its MoE output, its mlp inject logits in inj_all)
                let pin = pend.as_ref().map(|po| {
                    use cudarc::driver::DevicePtr;
                    (HsAlias::new(&s, po.device_ptr(&s).0 + (i * h * 4) as u64, n * h),
                     HsAlias::new(&s, inj_all.device_ptr(&s).0 + (i * hc * 4) as u64, n * hc))
                });
                let (mixed, inj) = match self.hc16_rows(&pa, &mut hc_rows, pin.as_ref().map(|(o, j)| (&**o, &**j)), n)? {
                    Some(r) => r,
                    None => {
                        if let Some((o, j)) = pin.as_ref() {
                            self.inject_rows(&mut hc_rows, o, j, n)?;
                        }
                        self.gated_residual_rows(&pa, &hc_rows, n, true)?
                    }
                };
                drop(pin);
                let out = if attn { self.attn_rows(l, &mixed, n, p0 + i, false)? } else { self.gdn_rows(l, &mixed, n)? };
                // (n ≤ 8 keeps the verify-row fused residual, bit-identical to decode)
                let pm = format!("{P}.layers.{l}.mlp_hyper_connection");
                let h16 = self.hc16_rows(&pm, &mut hc_rows, Some((&out, inj.as_ref().unwrap())), n)?;
                let (mixed, inj) = if let Some(r) = h16 {
                    r
                } else if n > 8 && std::env::var("BESPOKE_PF_INJNORM").as_deref() != Ok("0") {
                    self.inject_gated_rows(&mut hc_rows, None, &out, inj.as_ref().unwrap(), &format!("{P}.layers.{l}.mlp_hyper_connection"), n, true)?
                } else {
                    self.inject_rows(&mut hc_rows, &out, inj.as_ref().unwrap(), n)?;
                    self.gated_residual_rows(&format!("{P}.layers.{l}.mlp_hyper_connection"), &hc_rows, n, true)?
                };
                s.memcpy_dtod(&mixed, &mut mixed_all.slice_mut(i * h..(i + n) * h))?;
                s.memcpy_dtod(inj.as_ref().unwrap(), &mut inj_all.slice_mut(i * hc..(i + n) * hc))?;
                if !alias {
                    s.memcpy_dtod(&*hc_rows, &mut hs.slice_mut(i * row..(i + n) * row))?;
                }
                self.pf_x16_on.set(false);
                self.pf_x16.borrow_mut().clear();
                drop(hc_rows);
                i += n;
            }
            // The previous layer's MoE output was consumed by every micro-batch's first inject above: drop it before
            // this layer's MoE allocates its chunk buffers (~160 MiB saved at peak on 16k passes).
            drop(pend.take());
            if ng_all.is_some() && c.ple_layer_ids.iter().all(|&id| id <= l + 1) {
                ng_all = None;
            }
            if tm {
                s.synchronize()?;
                t_mix += tl.elapsed().as_secs_f64();
            }
            let tm0 = std::time::Instant::now();
            if std::env::var("BESPOKE_PF_POOL_SYNC").is_ok() {
                self.copy.synchronize()?;
                s.synchronize()?;
            }
            let out = self.moe_rows(l, &mixed_all, t)?;
            self.pf_pool = None;
            // The inject into hs runs inside the next layer's first norm per micro-batch (cuda L-149: one pass over hs
            // less per layer) unless the next layer starts with a PLE block or this is the last layer.
            // BESPOKE_PF_INJ_NEXT=0: here.
            if l + 1 < n_layers && !c.ple_layer_ids.contains(&(l + 2)) && std::env::var("BESPOKE_PF_INJ_NEXT").as_deref() != Ok("0") {
                pend = Some(out);
            } else {
                self.inject_rows(&mut hs, &out, &inj_all, t)?;
                drop(pend.take());
            }
            if tm {
                s.synchronize()?;
                t_moe += tm0.elapsed().as_secs_f64();
            }
        }
        // The copy stream may still be filling pool slots: a layer waits for its copies only when it reads a pooled
        // expert. The main stream waits for all of them before the pool is freed or borrowed slots return (a late
        // copy into the freed pool was Xid 31 after elastic_grow trimmed the memory pool, cuda LOG L-057).
        if pool_total > 0 {
            let ev = self.copy.record_event(None)?;
            s.wait(&ev)?;
        }
        // Free the pool before the head (logits rows can be large); borrowed cache slots return empty.
        if !borrowed.is_empty() {
            s.synchronize()?;
            self.cache.give_back(&borrowed);
        }
        drop(pool_buf); // synchronizes the context before freeing
        if tm {
            eprintln!("[prefill pass {t}] embed + n-gram host {:.0} ms, mixers {:.0} ms, MoE {:.0} ms", t_emb * 1e3, t_mix * 1e3, t_moe * 1e3);
        }
        let t_mtp = std::time::Instant::now();
        if self.layers.len() > c.num_hidden_layers {
            // MTP KV for rows 0 .. t-1 (next tokens known); the last row waits for its next token.
            self.mtp_kv_rows(&hs.slice(0..(t - 1) * row), &tokens[1..], p0)?;
            let mut last = tmp::<f32>(&s, row)?;
            s.memcpy_dtod(&hs.slice((t - 1) * row..t * row), &mut last)?;
            self.mtp_pend = Some((last, p0 + t - 1));
        }
        if tm {
            s.synchronize()?;
            eprintln!("[prefill pass {t}] MTP KV fill {:.0} ms", t_mtp.elapsed().as_secs_f64() * 1e3);
        }
        self.pos += t;
        match logits {
            0 => Ok(vec![]),
            1 => {
                let last = hs.slice((t - 1) * row..t * row);
                let mut lastc = tmp::<f32>(&s, row)?;
                s.memcpy_dtod(&last, &mut lastc)?;
                let (mixed, _) = self.gated_residual_pub(&format!("{P}.hyper_connection_mixer"), &lastc, false)?;
                let lg = self.lin_pub("lm_head", &mixed)?;
                Ok(vec![s.clone_dtoh(&lg)?])
            }
            _ if self.pf_want.is_some() => {
                // Only the wanted rows: gather them, then mixer + head on the compact rows.
                let off = self.pf_off;
                let want: Vec<usize> = self.pf_want.as_ref().unwrap().iter().filter(|&&p| p >= off && p < off + t).map(|&p| p - off).collect();
                let mut all = vec![];
                // Head rows in chunks of 256 (a 1,024-row chunk is ~1 GB of f32 logits).
                for chunk in want.chunks(ub.min(256)) {
                    let mut rows_c = tmp::<f32>(&s, chunk.len() * row)?;
                    for (k, &r) in chunk.iter().enumerate() {
                        s.memcpy_dtod(&hs.slice(r * row..(r + 1) * row), &mut rows_c.slice_mut(k * row..(k + 1) * row))?;
                    }
                    let (mixed, _) = self.gated_residual_rows(&format!("{P}.hyper_connection_mixer"), &rows_c, chunk.len(), false)?;
                    let lg = s.clone_dtoh(&self.exl3_rows("lm_head", &mixed, chunk.len())?)?;
                    all.extend(lg.chunks(c.vocab_size).map(|r| r.to_vec()));
                }
                Ok(all)
            }
            _ => {
                let mut all = Vec::with_capacity(t);
                let mut i = 0;
                while i < t {
                    let n = ub.min(256).min(t - i);
                    let mut rows_c = tmp::<f32>(&s, n * row)?;
                    s.memcpy_dtod(&hs.slice(i * row..(i + n) * row), &mut rows_c)?;
                    let (mixed, _) = self.gated_residual_rows(&format!("{P}.hyper_connection_mixer"), &rows_c, n, false)?;
                    let lg = s.clone_dtoh(&self.exl3_rows("lm_head", &mixed, n)?)?;
                    all.extend(lg.chunks(c.vocab_size).map(|r| r.to_vec()));
                    i += n;
                }
                Ok(all)
            }
        }
    }

    /// logits: 0 none, 1 last row, 2 every row.
    fn prefill_ubatch(&mut self, tokens: &[u32], ngram_ids: &[Vec<u64>], logits: u8) -> Result<Vec<Vec<f32>>> {
        let c = self.cfg.clone();
        let (h, hc, t) = (c.hidden_size, c.hc_count, tokens.len());
        let s = self.gpu.stream.clone();
        let p0 = self.pos;
        // Embeddings, repeated into the 4 streams.
        let mut emb = Vec::with_capacity(t * hc * h);
        for &tok in tokens {
            let e = self.ck.row_f32(&format!("{P}.embed_tokens.weight"), tok as usize)?;
            for _ in 0..hc {
                emb.extend_from_slice(&e);
            }
        }
        let mut hs = s.clone_htod(&emb)?;
        for l in 0..crate::flashnext::debug_layers(c.num_hidden_layers) {
            if c.ple_layer_ids.contains(&(l + 1)) {
                self.ple_rows(l, &mut hs, ngram_ids)?;
            }
            let attn = c.layer_types[l] == "full_attention";
            let (mixed, inj) = self.gated_residual_rows(&format!("{P}.layers.{l}.attn_hyper_connection"), &hs, t, true)?;
            let out = if attn { self.attn_rows(l, &mixed, t, p0, false)? } else { self.gdn_rows(l, &mixed, t)? };
            self.inject_rows(&mut hs, &out, inj.as_ref().unwrap(), t)?;
            let (mixed, inj) = self.gated_residual_rows(&format!("{P}.layers.{l}.mlp_hyper_connection"), &hs, t, true)?;
            let out = self.moe_rows(l, &mixed, t)?;
            self.inject_rows(&mut hs, &out, inj.as_ref().unwrap(), t)?;
        }
        self.pos += t;
        match logits {
            0 => Ok(vec![]),
            1 => {
                // Head on the last row only.
                let last = hs.slice((t - 1) * hc * h..t * hc * h);
                let mut lastc = tmp::<f32>(&s, hc * h)?;
                s.memcpy_dtod(&last, &mut lastc)?;
                let (mixed, _) = self.gated_residual_pub(&format!("{P}.hyper_connection_mixer"), &lastc, false)?;
                let lg = self.lin_pub("lm_head", &mixed)?;
                Ok(vec![s.clone_dtoh(&lg)?])
            }
            _ => {
                let (mixed, _) = self.gated_residual_rows(&format!("{P}.hyper_connection_mixer"), &hs, t, false)?;
                let lg = self.exl3_rows("lm_head", &mixed, t)?;
                let all = s.clone_dtoh(&lg)?;
                Ok(all.chunks(c.vocab_size).map(|r| r.to_vec()).collect())
            }
        }
    }

    /// The n-gram table rows of `ids` (per token, concatenated), read with 6 threads (each row is a pread through
    /// the filesystem; one at a time they dominated the PLE blocks when the table is not in the page cache).
    fn gather_ngram(&self, ids: &[Vec<u64>]) -> Result<Vec<f32>> {
        gather_ngram_rows(&self.ngram, self.cfg.ple_embed_dim, ids)
    }

    fn ple_rows(&mut self, l: usize, hs: &mut CudaSlice<f32>, ids: &[Vec<u64>]) -> Result<()> {
        let e = self.gather_ngram(ids)?;
        let e = self.gpu.stream.clone_htod(&e)?;
        self.ple_rows_dev(l, hs, &e, ids.len())
    }
}

/// gg_hgemm2fm's segment table (kernels/gguf.cu HgSeg / HgSegs), passed by value.
#[repr(C)]
#[derive(Clone, Copy)]
struct HgSeg {
    w: u64,
    y: u64,
    n: i32,
    tile0: i32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct HgSegs {
    s: [HgSeg; 4],
    ns: i32,
    _pad: i32,
}
unsafe impl cudarc::driver::DeviceRepr for HgSegs {}

/// A device range of another allocation used as a CudaSlice (never freed: leaked on drop), or an owned slice.
struct HsAlias {
    s: Option<CudaSlice<f32>>,
    alias: bool,
}
impl HsAlias {
    fn new(st: &std::sync::Arc<cudarc::driver::CudaStream>, ptr: u64, len: usize) -> HsAlias {
        // SAFETY: `ptr .. ptr + 4 len` lies inside a live allocation that outlives this alias (the caller's hs).
        HsAlias { s: Some(unsafe { st.upgrade_device_ptr::<f32>(ptr, len) }), alias: true }
    }
    fn owned(x: CudaSlice<f32>) -> HsAlias {
        HsAlias { s: Some(x), alias: false }
    }
}
impl std::ops::Deref for HsAlias {
    type Target = CudaSlice<f32>;
    fn deref(&self) -> &CudaSlice<f32> {
        self.s.as_ref().unwrap()
    }
}
impl std::ops::DerefMut for HsAlias {
    fn deref_mut(&mut self) -> &mut CudaSlice<f32> {
        self.s.as_mut().unwrap()
    }
}
impl Drop for HsAlias {
    fn drop(&mut self) {
        if let Some(x) = self.s.take() {
            if self.alias {
                x.leak();
            }
        }
    }
}

/// gg_hgemm4's segment table (kernels/gguf.cu Hg4Seg / Hg4Segs), passed by value.
#[repr(C)]
#[derive(Clone, Copy)]
struct Hg4Seg {
    w: u64,
    y: u64,
    n: i32,
    tile0: i32,
    ldy: i32,
    n_off: i32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Hg4Segs {
    s: [Hg4Seg; 4],
    ns: i32,
    _pad: i32,
}
unsafe impl cudarc::driver::DeviceRepr for Hg4Segs {}

/// gg_hgemm4 on (cuda L-146) unless BESPOKE_PF_HG4=0 (then gg_hgemm2f / 2fm).
fn hg4_on() -> bool {
    std::env::var("BESPOKE_PF_HG4").as_deref() != Ok("0")
}

/// Rows per gg_hgemm2f launch (BESPOKE_PF_HG_TC; default: all rows).
#[allow(non_snake_case)]
fn hg_tc(t: usize) -> usize {
    std::env::var("BESPOKE_PF_HG_TC").ok().and_then(|v| v.parse().ok()).filter(|&v: &usize| v > 0).unwrap_or(t).min(t.max(1))
}

/// The n-gram table rows of `ids` (per token, concatenated), the distinct rows read on many threads.
pub(crate) fn gather_ngram_rows(ng: &bespoke_model::flashnext::NgramTable, d: usize, ids: &[Vec<u64>]) -> Result<Vec<f32>> {
    {
        // Cold rows are random 241-byte reads, so throughput is set by how many are in flight: read each distinct
        // row once (prompts repeat n-grams), in file order, on many threads (BESPOKE_NG_THREADS, default 256; 32 → 256
        // in flight: cold 8k gather 565 → 307 ms, cuda L-145), then scatter. 6 threads of per-token reads ran ~20K rows/s
        // on ntfs-3g and ~45K rows/s on native NVMe (WORKLOG 0.2).
        let flat: Vec<u64> = ids.iter().flatten().copied().collect();
        let mut uniq = flat.clone();
        uniq.sort_unstable();
        uniq.dedup();
        let row_dim = ng.row_dim;
        debug_assert!(ids.iter().all(|r| r.len() * row_dim == d));
        let mut rows = vec![0f32; uniq.len() * row_dim];
        if ng.direct() {
            // P0b: the distinct rows as one request to the direct reader (pages deduplicated, read in file order)
            let tr = std::time::Instant::now();
            let got = ng.rows(&uniq)?;
            let tc = std::time::Instant::now();
            for (i, v) in got.into_iter().enumerate() {
                rows[i * row_dim..(i + 1) * row_dim].copy_from_slice(&v);
            }
            if std::env::var("BESPOKE_PF_TIME").is_ok() {
                eprintln!("[ngram gather] {} rows ({} distinct): rows() {:.0} ms, copy {:.0} ms", flat.len(), uniq.len(),
                          (tc - tr).as_secs_f64() * 1e3, tc.elapsed().as_secs_f64() * 1e3);
            }
        } else {
        let nt: usize = std::env::var("BESPOKE_NG_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(256);
        let per = uniq.len().div_ceil(nt).max(1);
        std::thread::scope(|sc| -> Result<()> {
            let mut hs = vec![];
            for (chunk_ids, chunk_r) in uniq.chunks(per).zip(rows.chunks_mut(per * row_dim)) {
                hs.push(sc.spawn(move || -> Result<()> {
                    for (i, &id) in chunk_ids.iter().enumerate() {
                        let v = ng.row(id)?;
                        chunk_r[i * row_dim..(i + 1) * row_dim].copy_from_slice(&v);
                    }
                    Ok(())
                }));
            }
            for h in hs {
                h.join().map_err(|_| anyhow!("n-gram gather thread panicked"))??;
            }
            Ok(())
        })?;
        }
        let mut e = vec![0f32; flat.len() * row_dim];
        for (o, id) in flat.iter().enumerate() {
            let u = uniq.binary_search(id).expect("id in uniq");
            e[o * row_dim..(o + 1) * row_dim].copy_from_slice(&rows[u * row_dim..(u + 1) * row_dim]);
        }
        Ok(e)
    }
}

impl<'a> Engine<'a> {

    /// The PLE block over t rows from their n-gram table rows already on the device (`e` [t][ple_embed_dim]).
    fn ple_rows_dev(&mut self, l: usize, hs: &mut CudaSlice<f32>, e: &CudaSlice<f32>, t: usize) -> Result<()> {
        let pk = self.prefill_k.clone().expect("prefill kernels");
        let c = self.cfg.clone();
        let (h, hc) = (c.hidden_size, c.hc_count);
        let p = format!("{P}.layers.{l}.ple");
        let s = self.gpu.stream.clone();
        // key / value over the same rows: one launch, one conversion of e (same outputs; BESPOKE_PF_GDN_AB1=0: two calls)
        let (nk, nv) = (format!("{p}.key_proj.weight"), format!("{p}.value_proj.weight"));
        let (key, value) = match self.bf_pair_rows(&nk, &nv, e, t)? {
            Some(v) => v,
            None => (self.dense_rows(&nk, e, t)?, self.dense_rows(&nv, e, t)?),
        };
        let keyn = self.rmsnorm_rows(&key, &format!("{p}.norm_key.weight"), h, hc * t)?;
        let qn = self.rmsnorm_rows(hs, &format!("{p}.norm_query.weight"), h, hc * t)?;
        let mut gv = tmp::<f32>(&s, t * hc * h)?;
        let (hi, hci) = (h as i32, hc as i32);
        {
            let mut b = s.launch_builder(&pk.ple_gate);
            b.arg(&keyn).arg(&qn).arg(&value).arg(&mut gv).arg(&hi).arg(&hci);
            unsafe { b.launch(g2(hc, t, 256, 0))? };
        }
        let gvn = self.rmsnorm_rows(&gv, &format!("{p}.norm_conv.weight"), h, hc * t)?;
        let w = dget(&self.dense, &format!("{p}.conv1d.weight"))?;
        let mut out = tmp::<f32>(&s, t * hc * h)?;
        let (ch, ti) = ((h * hc) as i32, t as i32);
        let pi = self.state_idx(usize::MAX, 2);
        let ((ck, shp), (ck2, shp2)) = (self.ck_args(0, pi, t), self.ck_args(1, pi, t));
        {
            let mut b = s.launch_builder(&pk.ple_conv);
            b.arg(&gvn).arg(&gv).arg(&mut self.ple_hist).arg(&w.data).arg(&w.wtype).arg(&mut out).arg(&ch).arg(&ti).arg(&ck).arg(&shp).arg(&ck2).arg(&shp2);
            unsafe { b.launch(flat(h * hc))? };
        }
        let n = (t * h * hc) as i32;
        let add = self.k_add();
        let mut b = s.launch_builder(&add);
        b.arg(hs).arg(&out).arg(&n);
        unsafe { b.launch(flat(t * h * hc))? };
        Ok(())
    }

    fn gdn_rows(&mut self, l: usize, x: &CudaSlice<f32>, t: usize) -> Result<CudaSlice<f32>> {
        let pk = self.prefill_k.clone().expect("prefill kernels");
        let c = self.cfg.clone();
        let p = format!("{P}.layers.{l}.linear_attn");
        let s = self.gpu.stream.clone();
        let names = [format!("{p}.in_proj_qkv"), format!("{p}.in_proj_z")];
        let (qkv, z) = match self.gg_rows_gemm_multi(&names, x, t)? {
            Some(mut v) => {
                let z = v.pop().unwrap();
                (v.pop().unwrap(), z)
            }
            None => (self.exl3_rows(&names[0], x, t)?, self.exl3_rows(&names[1], x, t)?),
        };
        let (bb, a) = match self.gdn_ab_rows(&p, x, t)? {
            Some(v) => v,
            None => (self.dense_rows(&format!("{p}.in_proj_b.weight"), x, t)?, self.dense_rows(&format!("{p}.in_proj_a.weight"), x, t)?),
        };
        let ch = qkv.len() / t;
        let mut conv = tmp::<f32>(&s, t * ch)?;
        let cw = dget(&self.dense, &format!("{p}.conv1d.weight"))?;
        let (chi, ti) = (ch as i32, t as i32);
        let (ic, is) = (self.state_idx(l, 0), self.state_idx(l, 1));
        let ((ck_c, sh_c), (ck_c2, sh_c2)) = (self.ck_args(0, ic, t), self.ck_args(1, ic, t));
        let ((ck_s, sh_s), (ck_s2, sh_s2)) = (self.ck_args(0, is, t), self.ck_args(1, is, t));
        // conv4_par + conv4_state (cuda L-152: parallel over time, identical outputs) unless BESPOKE_PF_CONV_PAR=0.
        if std::env::var("BESPOKE_PF_CONV_PAR").as_deref() != Ok("0") {
            let st = &mut self.layers[l];
            {
                let mut b = s.launch_builder(&pk.conv4_par);
                b.arg(&qkv).arg(st.conv.as_ref().unwrap()).arg(&cw.data).arg(&cw.wtype).arg(&mut conv).arg(&chi).arg(&ti);
                unsafe { b.launch(g2(ch.div_ceil(256), t.div_ceil(16), 256, 0))? };
            }
            let mut b = s.launch_builder(&pk.conv4_state);
            b.arg(&qkv).arg(st.conv.as_mut().unwrap()).arg(&chi).arg(&ti).arg(&ck_c).arg(&sh_c).arg(&ck_c2).arg(&sh_c2);
            unsafe { b.launch(flat(ch))? };
        } else {
            let st = &mut self.layers[l];
            let mut b = s.launch_builder(&pk.conv4);
            b.arg(&qkv).arg(st.conv.as_mut().unwrap()).arg(&cw.data).arg(&cw.wtype).arg(&mut conv).arg(&chi).arg(&ti).arg(&ck_c).arg(&sh_c).arg(&ck_c2).arg(&sh_c2);
            unsafe { b.launch(flat(ch))? };
        }
        let vd = c.linear_num_value_heads * c.linear_value_head_dim;
        let mut out = tmp::<f32>(&s, t * vd)?;
        let a_log = dget(&self.dense, &format!("{p}.A_log"))?;
        let dt = dget(&self.dense, &format!("{p}.dt_bias"))?;
        let nw = dget(&self.dense, &format!("{p}.norm.weight"))?;
        let a_wt = a_log.wtype;
        let (nk, nv, eps) = (c.linear_num_key_heads as i32, c.linear_num_value_heads as i32, c.rms_norm_eps as f32);
        if std::env::var("BESPOKE_PF_GDN").as_deref() == Ok("1") {
            let st = &mut self.layers[l];
            let mut b = s.launch_builder(&pk.gdn);
            b.arg(&conv).arg(&chi).arg(&a).arg(&bb).arg(&z).arg(st.s.as_mut().unwrap()).arg(&a_log.data).arg(&dt.data).arg(&nw.data)
                .arg(&a_log.wtype).arg(&mut out).arg(&nk).arg(&nv).arg(&eps).arg(&ti);
            unsafe { b.launch(g2(c.linear_num_value_heads, 1, 128, 65536))? };
        } else {
            // Column-parallel scan (registers), then the gated RMSNorm per (row, head).
            let mut oraw = tmp::<f32>(&s, t * vd)?;
            // Chunked tensor-core scan (L-085, default from 128 tokens; BESPOKE_PF_GDNC=0 off, =1 at any length).
            let gdnc = match std::env::var("BESPOKE_PF_GDNC").as_deref() {
                Ok("0") => false,
                Ok("1") => true,
                _ => t >= 128 && std::env::var("BESPOKE_PF_GDN3").as_deref() != Ok("1"),
            };
            // SD7: the gated norm inside gdnc_scan (Strata's order, KL-gated; f16 out_h only when given; BESPOKE_PF_GDN_NORMF=0: off)
            let normf = gdnc && std::env::var("BESPOKE_PF_GDN_NORMF").as_deref() != Ok("0");
            let nwp = dget(&self.dense, &format!("{p}.norm.weight"))?.data.device_ptr(&s).0;
            let inv = self.gg_lin.get(&format!("{p}.out_proj")).and_then(|g| g.in_perm_inv.as_ref())
                .filter(|_| self.pf_x16_on.get() && hg4_on() && t >= 256 && std::env::var("BESPOKE_PF_X16").as_deref() != Ok("0"))
                .map(|v| v.device_ptr(&s).0);
            let out_h = if inv.is_some() { Some(tmp::<u16>(&s, t * vd)?) } else { None };
            let (ohp, invp, nci): (u64, u64, i32) = (out_h.as_ref().map_or(0, |b| b.device_ptr(&s).0), inv.unwrap_or(0), vd as i32);
            let norm = normf.then(|| GdnNorm { z: z.device_ptr(&s).0, nw: nwp, wtype: a_wt, eps, out: out.device_ptr(&s).0, out_h: ohp, inv: invp });
            if gdnc {
                self.gdnc(l, &conv, ch, &a, &bb, t, &mut oraw, [(ck_s, sh_s), (ck_s2, sh_s2)], norm)?;
            } else if std::env::var("BESPOKE_PF_GDN3").as_deref() == Ok("1") {
                // v3 (N.3f): normalization / beta / decay for all tokens first, then the barrier-free recurrence.
                let (nkk, nvv) = (c.linear_num_key_heads, c.linear_num_value_heads);
                let mut qn = tmp::<f32>(&s, t * nkk * 128)?;
                let mut kn = tmp::<f32>(&s, t * nkk * 128)?;
                let mut beta = tmp::<f32>(&s, t * nvv)?;
                let mut decay = tmp::<f32>(&s, t * nvv)?;
                {
                    let mut b = s.launch_builder(&pk.gdn_prep);
                    b.arg(&conv).arg(&chi).arg(&a).arg(&bb).arg(&a_log.data).arg(&dt.data).arg(&a_log.wtype)
                        .arg(&mut qn).arg(&mut kn).arg(&mut beta).arg(&mut decay).arg(&nk).arg(&nv);
                    unsafe { b.launch(g2(t, nkk + nvv, 128, 0))? };
                }
                let st = &mut self.layers[l];
                let mut b = s.launch_builder(&pk.gdn_seq3);
                b.arg(&conv).arg(&chi).arg(&qn).arg(&kn).arg(&beta).arg(&decay).arg(st.s.as_mut().unwrap())
                    .arg(&mut oraw).arg(&nk).arg(&nv).arg(&ti).arg(&ck_s).arg(&sh_s).arg(&ck_s2).arg(&sh_s2);
                unsafe { b.launch(g2(c.linear_num_value_heads, 4, 128, 0))? };
            } else {
                let st = &mut self.layers[l];
                let mut b = s.launch_builder(&pk.gdn2);
                b.arg(&conv).arg(&chi).arg(&a).arg(&bb).arg(st.s.as_mut().unwrap()).arg(&a_log.data).arg(&dt.data).arg(&a_log.wtype)
                    .arg(&mut oraw).arg(&nk).arg(&nv).arg(&ti).arg(&ck_s).arg(&sh_s).arg(&ck_s2).arg(&sh_s2);
                unsafe { b.launch(g2(c.linear_num_value_heads, 4, 128, 0))? };
            }
            // SD3a: the out projection's permuted f16 input written here too (inside a micro-batch, the hg path only)
            if !normf {
                let nw = dget(&self.dense, &format!("{p}.norm.weight"))?;
                let mut b = s.launch_builder(&pk.gdn_norm);
                b.arg(&oraw).arg(&z).arg(&nw.data).arg(&a_wt).arg(&mut out).arg(&eps).arg(&ohp).arg(&invp).arg(&nci);
                unsafe { b.launch(g2(t * c.linear_num_value_heads, 1, 128, 0))? };
            }
            if let Some(oh) = out_h {
                let src = out.device_ptr(&s).0;
                self.pf_x16.borrow_mut().push((src, t * vd, 2, oh));
            }
        }
        self.exl3_rows(&format!("{p}.out_proj"), &out, t)
    }

    /// Chunked tensor-core GDN scan (L-085, kernels gdnc_prep / gdnc_scan): super-blocks of GDNC_SB tokens, a prep
    /// and a scan launch each; the call splits at the checkpoint positions `cks` (token index in this call, -1 none)
    /// so the scan that ends there also writes the state to that snapshot.
    #[allow(clippy::too_many_arguments)]
    fn gdnc(&mut self, l: usize, conv: &CudaSlice<f32>, ch: usize, a: &CudaSlice<f32>, bb: &CudaSlice<f32>, t: usize,
            oraw: &mut CudaSlice<f32>, cks: [(i32, u64); 2], norm: Option<GdnNorm>) -> Result<()> {
        let pk = self.prefill_k.clone().expect("prefill kernels");
        let c = self.cfg.clone();
        let p = format!("{P}.layers.{l}.linear_attn");
        let s = self.gpu.stream.clone();
        let a_log = dget(&self.dense, &format!("{p}.A_log"))?;
        let dt = dget(&self.dense, &format!("{p}.dt_bias"))?;
        let (nk, nv) = (c.linear_num_key_heads, c.linear_num_value_heads);
        let nsb = GDNC_SB.min(t.max(1)).div_ceil(32);
        let mut kq = tmp::<u16>(&s, nsb * nk * 4 * 32 * 128)?;
        let mut tp = tmp::<u16>(&s, nsb * nv * 4 * 32 * 32)?;
        let mut sc = tmp::<f32>(&s, nsb * nv * 32 * 4)?;
        // Segment ends: the checkpoints inside [0, t], then t.
        let mut ends: Vec<(usize, u64)> = cks.iter().filter(|(k, _)| *k >= 0 && *k as usize <= t).map(|&(k, p)| (k as usize, p)).collect();
        ends.sort();
        let (chi, nki, nvi, ti) = (ch as i32, nk as i32, nv as i32, t as i32);
        let mut pos = 0usize;
        let mut segs: Vec<(usize, usize, u64)> = vec![];
        for (e, p) in ends {
            segs.push((pos, e, p));
            pos = e;
        }
        if pos < t || segs.is_empty() {
            segs.push((pos, t, 0));
        }
        for (b0, b1, snap) in segs {
            let mut t0 = b0;
            loop {
                let n = GDNC_SB.min(b1 - t0);
                let nch = n.div_ceil(32);
                let last = t0 + n >= b1;
                let (t0i, nchi) = (t0 as i32, nch as i32);
                // Tokens past this super-block count as past the end for the prep (zero-padded chunk tails).
                let tend = (t0 + n) as i32;
                if nch > 0 {
                    let mut b = s.launch_builder(&pk.gdnc_prep);
                    b.arg(conv).arg(&chi).arg(a).arg(bb).arg(&a_log.data).arg(&dt.data).arg(&a_log.wtype).arg(&nki).arg(&nvi)
                        .arg(&t0i).arg(&tend).arg(&mut kq).arg(&mut tp).arg(&mut sc);
                    unsafe { b.launch(g2(nch, nk, 256, 0))? };
                }
                let snap_p: u64 = if last { snap } else { 0 };
                let st = &mut self.layers[l];
                let mut b = s.launch_builder(&pk.gdnc_scan);
                b.arg(conv).arg(&chi).arg(&nki).arg(&nvi).arg(&t0i).arg(&nchi).arg(&tend).arg(&kq).arg(&tp).arg(&sc)
                    .arg(st.s.as_mut().unwrap()).arg(&snap_p).arg(&mut *oraw);
                let n0 = GdnNorm { z: 0, nw: 0, wtype: 0, eps: 0.0, out: 0, out_h: 0, inv: 0 };
                let g = norm.as_ref().unwrap_or(&n0);
                b.arg(&g.z).arg(&g.nw).arg(&g.wtype).arg(&g.eps).arg(&g.out).arg(&g.out_h).arg(&g.inv);
                unsafe { b.launch(cudarc::driver::LaunchConfig { grid_dim: (nv as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: GDNC_SMEM })? };
                t0 += n;
                if last {
                    break;
                }
            }
        }
        let _ = ti;
        Ok(())
    }

    /// The MTP layer's K / V (and indexer keys) at positions p0 .. p0 + n for main-model hidden rows `hs` [n][hc*h]
    /// and their next tokens: input branches + attention hyper-connection + attention (output unused). Keeps the
    /// draft layer's attention context complete (prompt rows, accepted verify rows). No-op without the MTP layer.
    /// Fill the MTP KV of the prefill's last row (waiting for its next token) now that `next` is known.
    pub fn mtp_flush_pend(&mut self, next: u32) -> Result<()> {
        if let Some((hrow, pp)) = self.mtp_pend.take() {
            self.mtp_kv_rows(&hrow.slice(..), &[next], pp)?;
        }
        Ok(())
    }

    pub(crate) fn mtp_kv_rows(&mut self, hs: &cudarc::driver::CudaView<f32>, next: &[u32], p0: usize) -> Result<()> {
        let c = self.cfg.clone();
        let lm = c.num_hidden_layers;
        if self.layers.len() <= lm || next.is_empty() || std::env::var("BESPOKE_MTP_FILL").as_deref() == Ok("0") {
            return Ok(());
        }
        let (h, hc) = (c.hidden_size, c.hc_count);
        let row = hc * h;
        let s = self.gpu.stream.clone();
        let ub: usize = std::env::var("BESPOKE_UBATCH").ok().and_then(|v| v.parse().ok()).unwrap_or(1024);
        // KV streaming (Phase K): the MTP layer's rows share one staging copy (unless a pass already sized one).
        let own_pf = self.kv_pf_end == 0;
        if own_pf {
            self.kv_pf_end = p0 + next.len();
        }
        let r = self.mtp_kv_rows_inner(hs, next, p0, ub, row);
        if own_pf {
            self.kv_pf_done();
        }
        r
    }

    fn mtp_kv_rows_inner(&mut self, hs: &cudarc::driver::CudaView<f32>, next: &[u32], p0: usize, ub: usize, row: usize) -> Result<()> {
        let c = self.cfg.clone();
        let lm = c.num_hidden_layers;
        let (h, hc) = (c.hidden_size, c.hc_count);
        let s = self.gpu.stream.clone();
        let mut i = 0;
        while i < next.len() {
            let n = ub.min(next.len() - i);
            let mut emb = Vec::with_capacity(n * h);
            for &tok in &next[i..i + n] {
                emb.extend(self.ck.row_f32(&format!("{P}.embed_tokens.weight"), tok as usize)?);
            }
            let e = s.clone_htod(&emb)?;
            let en = self.rmsnorm_rows(&e, "mtp.pre_fc_norm_embedding.weight", h, n)?;
            let e2 = self.exl3_rows("mtp.fc_embedding", &en, n)?;
            let mut hr = tmp::<f32>(&s, n * row)?;
            s.memcpy_dtod(&hs.slice(i * row..(i + n) * row), &mut hr)?;
            let hn = self.rmsnorm_rows(&hr, "mtp.pre_fc_norm_hidden.weight", row, n)?;
            let mut rs = self.exl3_rows("mtp.fc_hidden", &hn, n * hc)?;
            {
                let (hi, hci, ni) = (h as i32, hc as i32, n as i32);
                let f = self.k_add_bcast();
                let mut b = s.launch_builder(&f);
                b.arg(&mut rs).arg(&e2).arg(&hi).arg(&hci).arg(&ni);
                unsafe { b.launch(cfg1(n * row, 256))? };
            }
            let (mixed, _) = self.gated_residual_rows("mtp.layers.0.attn_hyper_connection", &rs, n, true)?;
            let _ = self.attn_rows(lm, &mixed, n, p0 + i, true)?;
            i += n;
        }
        Ok(())
    }

    /// `kv_only`: append this pass's K / V and indexer keys, skip the attention and output projection (the caller
    /// discards them: the MTP layer's KV rows); a streamed layer then stages only the touched pages, not the prefix.
    fn attn_rows(&mut self, l: usize, x: &CudaSlice<f32>, t: usize, p0: usize, kv_only: bool) -> Result<CudaSlice<f32>> {
        let pk = self.prefill_k.clone().expect("prefill kernels");
        let c = self.cfg.clone();
        let p = format!("{}.self_attn", crate::flashnext::layer_name(&c, l));
        let s = self.gpu.stream.clone();
        let (nh, nkv, hd) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
        let rot = (hd as f64 * c.rope_parameters.partial_rotary_factor) as i32;
        let theta = c.rope_parameters.rope_theta as f32;
        let eps = c.rms_norm_eps as f32;
        let names = [format!("{p}.q_proj"), format!("{p}.k_proj"), format!("{p}.v_proj"), format!("{p}.indexer.index_qk_proj")];
        let (q_raw, k_raw, v_raw, qk_ix) = match self.gg_rows_gemm_multi(&names, x, t)? {
            Some(mut v) => {
                let qk = v.pop().unwrap();
                let vv = v.pop().unwrap();
                let kk = v.pop().unwrap();
                (v.pop().unwrap(), kk, vv, qk)
            }
            None => (self.exl3_rows(&names[0], x, t)?, self.exl3_rows(&names[1], x, t)?, self.exl3_rows(&names[2], x, t)?,
                     self.exl3_rows(&names[3], x, t)?),
        };
        // KV streaming (Phase K, Strata's staging pool): a streamed layer's pass appends into and reads a full-layer
        // identity copy staged in from the host copy; its cells are published back after the attention.
        let kv_stage = self.kv_stage_in(l, p0, t, kv_only)?;
        let (kptr, vptr): (u64, u64) = {
            use cudarc::driver::DevicePtr;
            match kv_stage {
                Some(p) => p,
                None => {
                    let st = &self.layers[l];
                    (st.kcache.as_ref().unwrap().device_ptr(&s).0, st.vcache.as_ref().unwrap().device_ptr(&s).0)
                }
            }
        };
        let mut q = tmp::<f32>(&s, t * nh * hd)?;
        let mut gate = tmp::<f32>(&s, t * nh * hd)?;
        let qn = dget(&self.dense, &format!("{p}.q_norm.weight"))?;
        let kn = dget(&self.dense, &format!("{p}.k_norm.weight"))?;
        let (nhi, nkvi, hdi, p0i) = (nh as i32, nkv as i32, hd as i32, p0 as i32);
        {
            // RoPE angles once per row (bit-identical; the per-element double pow / sin / cos cost ~10 ms per layer at 8k).
            let cs_tab = if std::env::var("BESPOKE_PF_ROPE_TAB").as_deref() != Ok("0") {
                let half_r = (rot / 2) as usize;
                let mut tab = tmp::<f32>(&s, (t * half_r * 2).max(1))?;
                let ti = t as i32;
                let mut b = s.launch_builder(&pk.rope_cs);
                b.arg(&mut tab).arg(&ti).arg(&p0i).arg(&rot).arg(&theta);
                unsafe { b.launch(flat(t * half_r))? };
                Some(tab)
            } else {
                None
            };
            let null: u64 = 0;
            // q8 KV: the staging copy's records for the host copy (WORKPLAN Q.2); zeros otherwise.
            let (krec, vrec) = self.kv_stage_rec(l);
            let mut b = s.launch_builder(&pk.attn_prep);
            b.arg(&q_raw).arg(&k_raw).arg(&v_raw).arg(&qn.data).arg(&kn.data).arg(&qn.wtype).arg(&mut q).arg(&mut gate)
                .arg(&kptr).arg(&vptr).arg(&nhi).arg(&nkvi).arg(&hdi).arg(&rot).arg(&p0i)
                .arg(&theta).arg(&eps);
            match cs_tab.as_ref() {
                Some(tab) => b.arg(tab),
                None => b.arg(&null),
            };
            b.arg(&krec).arg(&vrec);
            unsafe { b.launch(g2(nh + nkv, t, hd as u32, 0))? };
        }
        // Indexer: raw keys + queries for the rows, block keys for blocks completed in this ubatch.
        let (ih, ihd, ratio) = (c.indexer_n_heads, c.indexer_head_dim, c.indexer_compress_ratio);
        let irot = (ihd as f64 * c.rope_parameters.partial_rotary_factor) as i32;
        let iqn = dget(&self.dense, &format!("{p}.indexer.q_layernorm.weight"))?;
        let ikn = dget(&self.dense, &format!("{p}.indexer.k_layernorm.weight"))?;
        let mut iq = tmp::<f32>(&s, t * ih * ihd)?;
        let (ihi, ihdi, ratioi) = (ih as i32, ihd as i32, ratio as i32);
        {
            let raw = self.raw_keys_ptr(l);
            let st = &mut self.layers[l];
            let mut b = s.launch_builder(&pk.qsa_rows);
            b.arg(&qk_ix).arg(&raw).arg(&mut iq).arg(&iqn.data).arg(&iqn.wtype).arg(&ihi).arg(&ihdi)
                .arg(&irot).arg(&p0i).arg(&theta).arg(&eps);
            unsafe { b.launch(g2(t, 1, ihd as u32, 0))? };
        }
        let (b0, b1) = (p0 / ratio, (p0 + t) / ratio);
        if b1 > b0 {
            // The raw keys by pointer: a CudaSlice clone here copied the layer's whole raw-key buffer every call.
            let raw = self.raw_keys_ptr(l);
            let st = &mut self.layers[l];
            let b0i = b0 as i32;
            let mut b = s.launch_builder(&pk.qsa_blocks);
            b.arg(&raw).arg(st.block_keys.as_mut().unwrap()).arg(&ikn.data).arg(&ikn.wtype).arg(&ihdi).arg(&ratioi).arg(&irot).arg(&b0i)
                .arg(&theta).arg(&eps);
            unsafe { b.launch(g2(b1 - b0, 1, ihd as u32, 0))? };
        }
        if kv_only {
            // K / V and indexer keys appended; the caller discards the attention (the MTP layer's KV rows).
            self.kv_publish(l, p0, t)?;
            return tmp::<f32>(&s, 1);
        }
        let budget = c.indexer_budget;
        let sparse = p0 + t > budget;
        ensure!(!(self.pf_rec_only.get() && kv_stage.is_some() && !sparse), "L-211: a records-only pass reached the dense attention path");
        let sel_stride = budget + ratio;
        let mut att = tmp::<f32>(&s, t * nh * hd)?;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let null: u64 = 0;
        let ssi = sel_stride as i32;
        if sparse {
            let nb_max = (p0 + t) / ratio;
            let need = t * nb_max.max(1);
            let pre = self.pf_qsa.borrow_mut().take().filter(|b| b.len() >= need);
            let mut scores = match pre {
                Some(b) => b,
                None => tmp::<f32>(&s, need)?,
            };
            let nbi = nb_max as i32;
            {
                let st = &self.layers[l];
                // Tensor-core block scores (cuda LOG L-075), default on; BESPOKE_PF_QSA_TC=0: the warp-per-block kernel.
                if std::env::var("BESPOKE_PF_QSA_TC").as_deref() != Ok("0") && ihd == 128 {
                    let ti = t as i32;
                    let mut b = s.launch_builder(&pk.qsa_score_tc);
                    b.arg(&iq).arg(st.block_keys.as_ref().unwrap()).arg(&mut scores).arg(&nbi).arg(&ihi).arg(&ihdi).arg(&ratioi).arg(&p0i).arg(&ti);
                    unsafe { b.launch(g2(nb_max.div_ceil(64).max(1), t.div_ceil(64), 128, 0))? };
                } else {
                    let mut b = s.launch_builder(&pk.qsa_score);
                    b.arg(&iq).arg(st.block_keys.as_ref().unwrap()).arg(&mut scores).arg(&nbi).arg(&ihi).arg(&ihdi).arg(&ratioi).arg(&p0i);
                    unsafe { b.launch(g2(nb_max.div_ceil(8).max(1), t, 256, 0))? };
                }
            }
            let mut sel = tmp::<i32>(&s, t * sel_stride)?;
            let mut n_sel = tmp::<i32>(&s, t)?;
            let (kk, bi) = ((budget / ratio) as i32, budget as i32);
            {
                let mut b = s.launch_builder(&pk.qsa_select);
                b.arg(&scores).arg(&nbi).arg(&kk).arg(&ratioi).arg(&p0i).arg(&bi).arg(&mut sel).arg(&ssi).arg(&mut n_sel);
                unsafe { b.launch(g2(t, 1, 1024, 0))? };
            }
            // L-210: the scratch back for the next layer / micro-batch (stream-ordered reuse; its last reader is above)
            if self.pf_qsa.borrow().is_none() && std::env::var("BESPOKE_PF_QSA_SCRATCH").as_deref() != Ok("0") {
                *self.pf_qsa.borrow_mut() = Some(scores);
            }
            // int8 attention on the q8 records (cuda L-154, Strata's prompt_attn_i8v3 method): per row over its own
            // selection, no f16 copy needed. BESPOKE_PF_ATTN_Q8=0: the f16 tile kernel.
            let (krec, vrec) = self.kv_stage_rec(l);
            if krec != 0 && nh == 12 * nkv && hd == 256 && std::env::var("BESPOKE_PF_ATTN_Q8").as_deref() != Ok("0") {
                let mut b = s.launch_builder(&pk.attn_q8);
                b.arg(&q).arg(&gate).arg(&krec).arg(&vrec).arg(&sel).arg(&ssi).arg(&n_sel)
                    .arg(&mut att).arg(&nhi).arg(&nkvi).arg(&p0i).arg(&scale);
                unsafe { b.launch(g2(t, nkv, 128, 0))? };
                self.kv_publish(l, p0, t)?;
                return self.exl3_rows(&format!("{p}.o_proj"), &att, t);
            }
            if let (Some(k), true) = (pk.attn_tile.as_ref(), nh == 12 * nkv && hd == 256) {
                // Selections as per-row bitmaps (bit k = key k), then the tiled kernel.
                let words = (p0 + t).div_ceil(32);
                let mut bm = s.alloc_zeros::<u32>(t * words)?;
                let wi = words as i32;
                {
                    let mut b = s.launch_builder(&pk.attn_bitmap);
                    b.arg(&sel).arg(&ssi).arg(&n_sel).arg(&mut bm).arg(&wi);
                    unsafe { b.launch(g2(t, 1, 256, 0))? };
                }
                if std::env::var("BESPOKE_PF_ATTN_STATS").is_ok() {
                    // per-row selected keys vs the 4-token tile's union (the CQ kernel's key walk)
                    let h = s.clone_dtoh(&bm)?;
                    let (mut rows, mut uni) = (0u64, 0u64);
                    for tile in 0..t.div_ceil(4) {
                        for wd in 0..words {
                            let mut u = 0u32;
                            for qi in 0..4.min(t - tile * 4) {
                                let v = h[(tile * 4 + qi) * words + wd];
                                rows += v.count_ones() as u64;
                                u |= v;
                            }
                            uni += u.count_ones() as u64;
                        }
                    }
                    eprintln!("[attn stats] layer {l} p0 {p0} t {t}: {:.0} keys per row, {:.0} per 4-token union ({:.2}x a row)",
                              rows as f64 / t as f64, uni as f64 / t.div_ceil(4) as f64, uni as f64 * 4.0 / rows as f64);
                }
                let ti = t as i32;
                let mut b = s.launch_builder(pk.attn_tile_cq.as_ref().unwrap_or(k));
                b.arg(&q).arg(&gate).arg(&kptr).arg(&vptr).arg(&bm).arg(&wi)
                    .arg(&mut att).arg(&ti).arg(&nhi).arg(&nkvi).arg(&p0i).arg(&scale);
                unsafe { b.launch(g2(t.div_ceil(4), nkv, 256, 0))? };
                self.kv_publish(l, p0, t)?;
                return self.exl3_rows(&format!("{p}.o_proj"), &att, t);
            }
            let old = std::env::var("BESPOKE_PF_ATTN").as_deref() == Ok("1");
            let mut b = s.launch_builder(if old { &pk.attn } else { &pk.attn2 });
            b.arg(&q).arg(&gate).arg(&kptr).arg(&vptr).arg(&sel).arg(&ssi).arg(&n_sel)
                .arg(&mut att).arg(&nhi).arg(&nkvi).arg(&hdi).arg(&p0i).arg(&scale);
            unsafe { b.launch(if old { g2(nh, t, hd as u32, 0) } else { g2(t, nkv, 256, 0) })? };
        } else {
            if let (Some(k), true) = (pk.attn_tile.as_ref(), nh == 12 * nkv && hd == 256) {
                let (ti, zero) = (t as i32, 0i32);
                let mut b = s.launch_builder(k);
                b.arg(&q).arg(&gate).arg(&kptr).arg(&vptr).arg(&null).arg(&zero)
                    .arg(&mut att).arg(&ti).arg(&nhi).arg(&nkvi).arg(&p0i).arg(&scale);
                unsafe { b.launch(g2(t.div_ceil(4), nkv, 256, 0))? };
                self.kv_publish(l, p0, t)?;
                return self.exl3_rows(&format!("{p}.o_proj"), &att, t);
            }
            let old = std::env::var("BESPOKE_PF_ATTN").as_deref() == Ok("1");
            let mut b = s.launch_builder(if old { &pk.attn } else { &pk.attn2 });
            b.arg(&q).arg(&gate).arg(&kptr).arg(&vptr).arg(&null).arg(&ssi).arg(&null)
                .arg(&mut att).arg(&nhi).arg(&nkvi).arg(&hdi).arg(&p0i).arg(&scale);
            unsafe { b.launch(if old { g2(nh, t, hd as u32, 0) } else { g2(t, nkv, 256, 0) })? };
        }
        self.kv_publish(l, p0, t)?;
        self.exl3_rows(&format!("{p}.o_proj"), &att, t)
    }

    fn moe_rows(&mut self, l: usize, x: &CudaSlice<f32>, t: usize) -> Result<CudaSlice<f32>> {
        if self.store.gg_layers.get(l).is_some_and(|g| g.is_some()) {
            return self.moe_rows_gg(l, x, t);
        }
        let pk = self.prefill_k.clone().expect("prefill kernels");
        let c = self.cfg.clone();
        let p = format!("{P}.layers.{l}.mlp");
        let s = self.gpu.stream.clone();
        let (h, inter, nr) = (c.hidden_size, c.moe_intermediate_size, c.num_experts_per_tok);
        let logits = self.dense_rows(&format!("{p}.gate.weight"), x, t)?;
        let mut idx = tmp::<i32>(&s, t * nr)?;
        let mut wts = tmp::<f32>(&s, t * nr)?;
        let (n, k) = (c.num_experts as i32, nr as i32);
        Self::route_launch(&pk, &s, &logits, n, k, t, &mut idx, &mut wts)?;
        drop(logits);
        // BESPOKE_PF_SHARED_EARLY=1 (N.3f): the shared expert (independent of the routing) is launched before the
        // routing's host round trip, so the GPU computes it while the host plans the chunks; added at the end as before.
        let early = std::env::var("BESPOKE_PF_SHARED_EARLY").as_deref() == Ok("1");
        let shared_pre = if early { Some(self.shared_rows(&p, x, t)?) } else { None };
        let idx_h = s.clone_dtoh(&idx)?;
        // Assignments grouped by expert (ascending), in token order within an expert.
        let mut by_e: Vec<Vec<(usize, usize)>> = vec![vec![]; c.num_experts];
        for (i, &e) in idx_h.iter().enumerate() {
            by_e[e as usize].push((i / nr, i % nr));
        }
        let used: Vec<usize> = (0..c.num_experts).filter(|&e| !by_e[e].is_empty()).collect();
        if let Some((_, _, cnt)) = self.stats.as_mut() {
            for (e, v) in by_e.iter().enumerate() {
                cnt[l * c.num_experts + e] += v.len() as u64;
            }
        }
        if let Some((hg, _, rows_n)) = self.hess.as_mut() {
            let h = c.hidden_size;
            let mut hv = hg.slice_mut(l * h * h..(l + 1) * h * h);
            let (ti, hi) = (t as i32, h as i32);
            let mut b = s.launch_builder(&pk.hess);
            b.arg(x).arg(&ti).arg(&hi).arg(&mut hv);
            unsafe { b.launch(LaunchConfig { grid_dim: ((h / 32) as u32, (h / 32) as u32, 1), block_dim: (32, 8, 1), shared_mem_bytes: 0 })? };
            rows_n[l] += t as u64;
        }
        if self.route_trace.is_some() {
            let counts: Vec<u32> = by_e.iter().map(|v| v.len() as u32).collect();
            self.trace(2, l as u8, &counts, true);
        }
        // Resident experts first (no copy), then the rest in chunks through the staging pool.
        let resident: Vec<usize> = used.iter().copied().filter(|&e| self.resid_host[l * c.num_experts + e] >= 0).collect();
        // Non-resident experts already copied into the prefill pool during this layer's mixers, and the rest.
        let pool = self.pf_pool.take();
        let in_pool = |e: usize| pool.as_ref().is_some_and(|p| p.1.contains_key(&e));
        let pooled: Vec<usize> = used.iter().copied().filter(|&e| self.resid_host[l * c.num_experts + e] < 0 && in_pool(e)).collect();
        let missing: Vec<usize> = used.iter().copied().filter(|&e| self.resid_host[l * c.num_experts + e] < 0 && !in_pool(e)).collect();
        if let Some(p) = &pool {
            // BESPOKE_PF_TIME: pre-copied experts no token of the pass routes to (SlenderEngine / upstream PR #4283's
            // routed streaming question for us).
            if std::env::var("BESPOKE_PF_TIME").is_ok() {
                use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
                static C: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
                let unrouted = p.1.keys().filter(|&&e| by_e[e].is_empty()).count();
                C[0].fetch_add(p.1.len() as u64, Relaxed);
                C[1].fetch_add(unrouted as u64, Relaxed);
                if C[2].fetch_add(1, Relaxed) % 48 == 47 {
                    let (a, u) = (C[0].swap(0, Relaxed), C[1].swap(0, Relaxed));
                    eprintln!("[prefill pass {t}] pool copies {a}, unrouted {u} ({:.1} %), missing staged later {}", 100.0 * u as f64 / a.max(1) as f64, missing.len());
                }
            }
        }
        if let Some(p) = &pool {
            if !pooled.is_empty() {
                s.wait(&p.2)?;
            }
        }
        let a_total = t * nr;
        let mut slot_of = vec![0i32; a_total]; // (token, rank) -> assignment row
        let mut row = 0usize;
        // Staged experts go through two halves of the staging pool: the copy stream fills one half while the compute
        // stream works on the other (events both ways), so PCIe copies overlap compute.
        let half_slots = (self.n_stage / 2).max(1);
        // Resident experts in chunks too (bounds the per-chunk buffers: rows of a chunk ~ its experts' share of t * nr).
        // Chunks of at most half_slots experts and BESPOKE_PF_CHUNK_ROWS assignment rows (default 4,096: bounds the
        // per-chunk buffers, ~40 KB per row, whatever the prompt length or expert popularity).
        let max_rows: usize = std::env::var("BESPOKE_PF_CHUNK_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(4096);
        let split = |list: &[usize]| -> Vec<Vec<usize>> {
            let mut out: Vec<Vec<usize>> = vec![];
            let (mut cur, mut rows) = (vec![], 0usize);
            for &e in list {
                let r = by_e[e].len();
                if !cur.is_empty() && (cur.len() >= half_slots || rows + r > max_rows) {
                    out.push(std::mem::take(&mut cur));
                    rows = 0;
                }
                cur.push(e);
                rows += r;
            }
            if !cur.is_empty() {
                out.push(cur);
            }
            out
        };
        // Chunks follow expert ids, whatever is resident (BESPOKE_PF_CHUNK_BY_RESIDENCY=1: the old resident-first
        // order): the combine order then depends on the routing only, so a prompt prefills to the same logits
        // whatever the expert cache holds. A chunk mixes resident, pooled and staged experts.
        let by_res = std::env::var("BESPOKE_PF_CHUNK_BY_RESIDENCY").as_deref() == Ok("1");
        let mut chunks: Vec<(Vec<usize>, bool)> = if by_res {
            let mut v: Vec<(Vec<usize>, bool)> = split(&resident).into_iter().map(|c| (c, false)).collect();
            v.extend(split(&pooled).into_iter().map(|c| (c, false)));
            v
        } else {
            vec![]
        };
        let staged_list: &[usize] = if by_res { &missing } else { &used };
        for ch in split(staged_list) {
            chunks.push((ch, true));
        }
        {
            let mut rr = 0usize;
            for (experts, _) in &chunks {
                for &e in experts {
                    for &(tt, rank) in &by_e[e] {
                        slot_of[tt * nr + rank] = rr as i32;
                        rr += 1;
                    }
                }
            }
        }
        let slot_d = s.clone_htod(&slot_of)?;
        let (ki, ti) = (nr as i32, t as i32);
        let mut out = s.alloc_zeros::<f32>(t * h)?;
        let sz = std::mem::size_of::<Desc>();
        // All chunks' metadata (descriptors, row lists, work items) built first and uploaded in one copy (was 8 small
        // synchronous uploads per chunk, the GPU idling between them).
        struct ChunkPlan {
            staged: bool,
            half: usize,
            copies: Vec<(u64, usize, usize)>, // (dst, host offset, bytes)
            r0: usize,
            na: usize,
            n_work: usize,
            off: [usize; 13], // descs, tok, dg, du, dd, wg, wu, wd, ent_row, ent_w, seg_tok, seg_off, eid
            nseg: usize,
        }
        let mut meta: Vec<u8> = vec![];
        let push = |meta: &mut Vec<u8>, b: &[u8]| -> usize {
            while meta.len() % 256 != 0 {
                meta.push(0);
            }
            let o = meta.len();
            meta.extend_from_slice(b);
            o
        };
        let mut plans: Vec<ChunkPlan> = vec![];
        let mut k_plan = 0usize;
        let mut max_na = 0usize;
        for (experts, chunk_may_stage) in &chunks {
            if experts.is_empty() {
                continue;
            }
            let needs_copy = |e: usize| self.resid_host[l * c.num_experts + e] < 0 && !in_pool(e);
            let staged = *chunk_may_stage && experts.iter().any(|&e| needs_copy(e));
            let half = k_plan % 2;
            let mut descs: Vec<Desc> = vec![Desc::default(); 3 * experts.len()];
            let mut copies = vec![];
            let mut si = 0usize;
            for (ei, &e) in experts.iter().enumerate() {
                let (off, len) = self.store.ranges[l][e];
                let to = if staged && needs_copy(e) {
                    // The staging index's current slot (D.S.W10 M4: staging slots move into the cache).
                    let dst = self.cache.slot_host[self.cache.stage_slots[half * half_slots + si]];
                    si += 1;
                    copies.push((dst, off, len));
                    dst
                } else if self.resid_host[l * c.num_experts + e] >= 0 {
                    self.cache.slot_host[self.resid_host[l * c.num_experts + e] as usize]
                } else {
                    pool.as_ref().unwrap().1[&e] as u64
                };
                let from = self.store.dev + off as u64;
                for (pi, d) in self.store.descs[l][e].iter().enumerate() {
                    let mut d = *d;
                    d.trellis = d.trellis - from + to;
                    d.suh = d.suh - from + to;
                    d.svh = d.svh - from + to;
                    descs[pi * experts.len() + ei] = d;
                }
            }
            if staged {
                k_plan += 1;
            }
            let r0 = row;
            let (mut tok, mut dsel_g, mut work) = (vec![], vec![], vec![]);
            let mut ents: Vec<(i32, i32, i32)> = vec![]; // (token, rank, chunk-local row) for moe_combine_csr
            for (ei, &e) in experts.iter().enumerate() {
                let start = row;
                for &(tt, rank) in &by_e[e] {
                    ents.push((tt as i32, rank as i32, (row - r0) as i32));
                    tok.push(tt as i32);
                    dsel_g.push(ei as i32);
                    row += 1;
                }
                let mut r = start;
                while r < row {
                    let n = (row - r).min(64);
                    work.push(Work { desc: ei as i32, row0: (r - r0) as i32, rows: n as i32, pad: 0 });
                    r += n;
                }
            }
            let ne = experts.len() as i32;
            let du: Vec<i32> = dsel_g.iter().map(|d| d + ne).collect();
            let dd: Vec<i32> = dsel_g.iter().map(|d| d + 2 * ne).collect();
            let wu: Vec<Work> = work.iter().map(|w| Work { desc: w.desc + ne, ..*w }).collect();
            let wd: Vec<Work> = work.iter().map(|w| Work { desc: w.desc + 2 * ne, ..*w }).collect();
            // Per token in chunk-local row order = ascending expert id (rows are grouped by expert), so with chunks in
            // expert-id order every token sums its experts in expert-id order whatever the chunk partition (cuda LOG
            // L-064: rank order inside a chunk made prefill depend on the pass length). BESPOKE_PF_COMBINE_ORDER=rank:
            // the old order.
            if std::env::var("BESPOKE_PF_COMBINE_ORDER").as_deref() == Ok("rank") {
                ents.sort_unstable();
            } else {
                ents.sort_unstable_by_key(|x| (x.0, x.2));
            }
            let ent_row: Vec<i32> = ents.iter().map(|x| x.2).collect();
            let ent_w: Vec<i32> = ents.iter().map(|x| x.0 * nr as i32 + x.1).collect();
            let (mut seg_tok, mut seg_off): (Vec<i32>, Vec<i32>) = (vec![], vec![]);
            for (i, x) in ents.iter().enumerate() {
                if seg_tok.last() != Some(&x.0) {
                    seg_tok.push(x.0);
                    seg_off.push(i as i32);
                }
            }
            seg_off.push(ents.len() as i32);
            let off = [
                push(&mut meta, &bytes(&descs)),
                push(&mut meta, &bytes(&tok)),
                push(&mut meta, &bytes(&dsel_g)),
                push(&mut meta, &bytes(&du)),
                push(&mut meta, &bytes(&dd)),
                push(&mut meta, &bytes(&work)),
                push(&mut meta, &bytes(&wu)),
                push(&mut meta, &bytes(&wd)),
                push(&mut meta, &bytes(&ent_row)),
                push(&mut meta, &bytes(&ent_w)),
                push(&mut meta, &bytes(&seg_tok)),
                push(&mut meta, &bytes(&seg_off)),
                push(&mut meta, &bytes(&experts.iter().map(|&e| e as i32).collect::<Vec<i32>>())),
            ];
            max_na = max_na.max(row - r0);
            plans.push(ChunkPlan { staged, half, copies, r0, na: row - r0, n_work: work.len(), off, nseg: seg_tok.len() });
        }
        let ident: Vec<i32> = (0..max_na.max(1) as i32).collect();
        let ident_off = push(&mut meta, &bytes(&ident));
        let meta_d = s.clone_htod(&meta)?;
        let mbase = meta_d.device_ptr(&s).0;
        let ident_d = mbase + ident_off as u64;
        let mut done: [Option<cudarc::driver::CudaEvent>; 2] = [None, None];
        for pl in &plans {
            if pl.staged {
                if let Some(ev) = &done[pl.half] {
                    self.copy.wait(ev)?;
                }
                for &(dst, off, len) in &pl.copies {
                    let src = unsafe { self.store.host.add(off) } as *const std::ffi::c_void;
                    crate::flashnext::dbg_copy("pf-stage", "copy", dst, len);
                    let r = unsafe { cudarc::driver::sys::cuMemcpyHtoDAsync_v2(dst, src, len, self.copy.cu_stream()) };
                    ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "prefill expert copy: {r:?}");
                }
                let copied = self.copy.record_event(None)?;
                s.wait(&copied)?;
            }
            let a = |i: usize| mbase + pl.off[i] as u64;
            let (dev_descs, tok_d, dg_d, du_d, dd_d, wg_d, wu_d, wd_d) = (a(0), a(1), a(2), a(3), a(4), a(5), a(6), a(7));
            let (na, r0) = (pl.na, pl.r0);
            let hi = h as i32;
            let ii = inter as i32;
            let mut ys = vec![];
            // Gate / up rotations + SwiGLU + down input rotation in one kernel (L-063) when nothing needs the activations
            // (calibration stats / Hessians); BESPOKE_PF_GU_CHAIN=0: separate kernels.
            let chain = pk.gu_chain.is_some() && self.stats.is_none() && self.hess.is_none()
                && std::env::var("BESPOKE_PF_GU_CHAIN").as_deref() != Ok("0");
            let mut xr_down: Option<CudaSlice<half::f16>> = None;
            // Gate + up in one GEMM launch (L-062; BESPOKE_PF_GU_FUSE=0: two launches).
            if let (Some(gu), true) = (pk.gemm2_gu.as_ref(), std::env::var("BESPOKE_PF_GU_FUSE").as_deref() != Ok("0")) {
                let mut xrs = vec![];
                for dsel in [dg_d, du_d] {
                    let mut xr = tmp::<half::f16>(&s, na * h)?;
                    let mut b = s.launch_builder(&pk.rot_in_g);
                    b.arg(x).arg(&hi).arg(&tok_d).arg(&dev_descs).arg(&dsel).arg(&mut xr).arg(&hi);
                    unsafe { b.launch(g2(h.div_ceil(pk.rot_span), na, 128, 0))? };
                    xrs.push(xr);
                }
                let mut yg = tmp::<f32>(&s, na * inter)?;
                let mut yu = tmp::<f32>(&s, na * inter)?;
                let (cw, th) = if pk.grp8 { (128, 256) } else { (64, 128) };
                let nblk = (inter / cw) as i32;
                {
                    let mut b = s.launch_builder(gu);
                    b.arg(&dev_descs).arg(&wg_d).arg(&wu_d).arg(&xrs[0]).arg(&xrs[1]).arg(&mut yg).arg(&mut yu).arg(&nblk);
                    unsafe { b.launch(g2(2 * (inter / cw), pl.n_work, th, 0))? };
                }
                if chain {
                    let mut xr = tmp::<half::f16>(&s, na * inter)?;
                    let mut b = s.launch_builder(pk.gu_chain.as_ref().unwrap());
                    b.arg(&yg).arg(&yu).arg(&ii).arg(&dev_descs).arg(&dg_d).arg(&du_d).arg(&dd_d).arg(&mut xr);
                    unsafe { b.launch(g2(inter.div_ceil(pk.rot_span), na, 128, 0))? };
                    xr_down = Some(xr);
                } else {
                    for (dsel, y) in [(dg_d, &mut yg), (du_d, &mut yu)] {
                        let mut b = s.launch_builder(&pk.rot_out_g);
                        b.arg(y).arg(&ii).arg(&dev_descs).arg(&dsel);
                        unsafe { b.launch(g2(inter.div_ceil(pk.rot_span), na, 128, 0))? };
                    }
                }
                ys.push(yg);
                ys.push(yu);
            }
            for (dsel, wk) in if ys.is_empty() { vec![(dg_d, wg_d), (du_d, wu_d)] } else { vec![] } {
                let mut xr = tmp::<half::f16>(&s, na * h)?;
                {
                    let mut b = s.launch_builder(&pk.rot_in_g);
                    b.arg(x).arg(&hi).arg(&tok_d).arg(&dev_descs).arg(&dsel).arg(&mut xr).arg(&hi);
                    unsafe { b.launch(g2(h.div_ceil(pk.rot_span), na, 128, 0))? };
                }
                let mut y = tmp::<f32>(&s, na * inter)?;
                {
                    let mut b = s.launch_builder(pk.gemm2_g.as_ref().unwrap_or(&pk.gemm_g));
                    b.arg(&dev_descs).arg(&wk).arg(&xr).arg(&mut y);
                    let (cw, th) = if pk.grp8 && pk.gemm2_g.is_some() { (128, 256) } else { (64, 128) };
                    unsafe { b.launch(g2(inter / cw, pl.n_work, th, 0))? };
                }
                {
                    let mut b = s.launch_builder(&pk.rot_out_g);
                    b.arg(&mut y).arg(&ii).arg(&dev_descs).arg(&dsel);
                    unsafe { b.launch(g2(inter.div_ceil(pk.rot_span), na, 128, 0))? };
                }
                ys.push(y);
            }
            let xr = match xr_down.take() {
                Some(xr) => xr,
                None => {
                    let mut act = tmp::<f32>(&s, na * inter)?;
                let nn = na * inter;
                {
                    let mut b = s.launch_builder(&pk.swiglu);
                    b.arg(&ys[0]).arg(&ys[1]).arg(&mut act).arg(&nn);
                    unsafe { b.launch(flat(nn))? };
                }
                if let Some((_, hd, _)) = self.hess.as_mut() {
                    let mut hv = hd.slice_mut(l * inter * inter..(l + 1) * inter * inter);
                    let (nai, ii_) = (na as i32, inter as i32);
                    let mut b = s.launch_builder(&pk.hess);
                    b.arg(&act).arg(&nai).arg(&ii_).arg(&mut hv);
                    unsafe { b.launch(LaunchConfig { grid_dim: ((inter / 32) as u32, (inter / 32) as u32, 1), block_dim: (32, 8, 1), shared_mem_bytes: 0 })? };
                }
                if let Some((gu_acc, dn_acc, _)) = self.stats.as_mut() {
                    let (eid, hi_, ii_) = (a(12), h as i32, inter as i32);
                    let null: u64 = 0;
                    let mut gv = gu_acc.slice_mut(l * c.num_experts * h..(l + 1) * c.num_experts * h);
                    let mut b = s.launch_builder(&pk.stats_sq);
                    b.arg(x).arg(&tok_d).arg(&dg_d).arg(&eid).arg(&mut gv).arg(&hi_);
                    unsafe { b.launch(g2(h / 128, na, 128, 0))? };
                    let mut dv = dn_acc.slice_mut(l * c.num_experts * inter..(l + 1) * c.num_experts * inter);
                    let mut b = s.launch_builder(&pk.stats_sq);
                    b.arg(&act).arg(&null).arg(&dg_d).arg(&eid).arg(&mut dv).arg(&ii_);
                    unsafe { b.launch(g2(inter / 128, na, 128, 0))? };
                }
                // Down: rows of `act` are local 0..na; gather is the identity.
                let mut xr = tmp::<half::f16>(&s, na * inter)?;
                {
                    let mut b = s.launch_builder(&pk.rot_in_g);
                    b.arg(&act).arg(&ii).arg(&ident_d).arg(&dev_descs).arg(&dd_d).arg(&mut xr).arg(&ii);
                    unsafe { b.launch(g2(inter.div_ceil(pk.rot_span), na, 128, 0))? };
                }
                    xr
                }
            };
            let mut ydv = tmp::<f32>(&s, na * h)?;
            {
                let mut b = s.launch_builder(pk.gemm2_g.as_ref().unwrap_or(&pk.gemm_g));
                b.arg(&dev_descs).arg(&wd_d).arg(&xr).arg(&mut ydv);
                let (cw, th) = if pk.grp8 && pk.gemm2_g.is_some() { (128, 256) } else { (64, 128) };
                unsafe { b.launch(g2(h / cw, pl.n_work, th, 0))? };
            }
            {
                let mut b = s.launch_builder(&pk.rot_out_g);
                b.arg(&mut ydv).arg(&hi).arg(&dev_descs).arg(&dd_d);
                unsafe { b.launch(g2(h.div_ceil(pk.rot_span), na, 128, 0))? };
            }
            if std::env::var("BESPOKE_PF_COMBINE").as_deref() == Ok("scan") {
                // This chunk's expert outputs straight into `out` (no t * nr * h buffer): scans every token.
                let (r0i, r1i) = (r0 as i32, (r0 + na) as i32);
                let mut b = s.launch_builder(&pk.combine_chunk);
                b.arg(&ydv).arg(&slot_d).arg(&wts).arg(&mut out).arg(&ki).arg(&hi).arg(&ti).arg(&r0i).arg(&r1i);
                unsafe { b.launch(flat(t * h))? };
            } else if pl.nseg > 0 {
                // Only this chunk's rows, per token in rank order (bit-identical to the scan, cuda LOG L-042).
                let (er, ew, sgt, sgo) = (a(8), a(9), a(10), a(11));
                let mut b = s.launch_builder(&pk.combine_csr);
                b.arg(&ydv).arg(&er).arg(&ew).arg(&sgt).arg(&sgo).arg(&wts).arg(&mut out).arg(&hi);
                unsafe { b.launch(g2(h.div_ceil(128), pl.nseg, 128, 0))? };
            }
            if pl.staged {
                // This half's weights are no longer read once the compute stream gets here.
                done[pl.half] = Some(s.record_event(None)?);
            }
        }
        let _ = sz;
        drop(meta_d);
        // The next layer's copies must not overwrite staging still being read by this layer.
        let tail = s.record_event(None)?;
        self.copy.wait(&tail)?;
        ensure!(row == a_total, "MoE prefill: {row} assignment rows, expected {a_total}");
        // Shared expert over all rows, its gate, and the deterministic combine.
        let (ysh, gl) = match shared_pre {
            Some(v) => v,
            None => self.shared_rows(&p, x, t)?,
        };
        let _ = inter;
        {
            let hi = h as i32;
            let mut b = s.launch_builder(&pk.add_shared);
            b.arg(&ysh).arg(&gl).arg(&mut out).arg(&hi).arg(&ti);
            unsafe { b.launch(flat(t * h))? };
        }
        Ok(out)
    }
}

impl Engine<'_> {
    /// Phase G: the prefill MoE of a GGUF layer over t rows. Per used expert (ascending id): its gate + up and down
    /// weights dequantized to f16 scratch (from its cache slot, this layer's prefill pool, or the pinned store), its rows
    /// gathered, one dense GEMM over [gate; up], swiglu, the down GEMM, a weighted scatter-add (a token is in at most one
    /// row per expert; experts in order: deterministic, independent of the cache); then the shared expert.
    fn moe_rows_gg(&mut self, l: usize, x: &CudaSlice<f32>, t: usize) -> Result<CudaSlice<f32>> {
        // the layer's mixers are done: their cached f16 weights make room for the MoE's buffers
        { let mut wc = self.pf_wcache.borrow_mut(); wc.0.clear(); wc.1 = 0; let mut w16 = self.pf_w16.borrow_mut(); w16.0.clear(); w16.1 = 0; }
        let pk = self.prefill_k.clone().expect("prefill kernels");
        let c = self.cfg.clone();
        let p = format!("{P}.layers.{l}.mlp");
        let s = self.gpu.stream.clone();
        let (h, inter, nr, ne) = (c.hidden_size, c.moe_intermediate_size, c.num_experts_per_tok, c.num_experts);
        let gl = self.store.gg_layers[l].unwrap();
        // per-chunk tables through pinned memory (BESPOKE_PF_PINNED_UP=0: clone_htod, a stream sync per upload)
        let pinned_up = std::env::var("BESPOKE_PF_PINNED_UP").as_deref() != Ok("0");
        if pinned_up {
            self.pf_up.borrow_mut().begin()?;
        }
        fn up_impl<T: cudarc::driver::DeviceRepr + Copy>(ring: &std::cell::RefCell<crate::upload::HtodRing>, on: bool,
                                                         s: &std::sync::Arc<cudarc::driver::CudaStream>, v: &[T]) -> Result<CudaSlice<T>> {
            if on { ring.borrow_mut().upload(s, v) } else { Ok(s.clone_htod(v)?) }
        }
        macro_rules! up { ($s:expr, $v:expr) => { up_impl(&self.pf_up, pinned_up, $s, $v) }; }
        // the router and the shared expert's gate (both bf16, same rows): one launch, one conversion of x (same
        // outputs; the gate is taken by shared_rows; BESPOKE_PF_GDN_AB1=0: two calls)
        *self.pf_gl.borrow_mut() = None;
        let logits = match self.bf_pair_rows(&format!("{p}.gate.weight"), &format!("{p}.shared_expert_gate.weight"), x, t)? {
            Some((lg, gl)) => {
                *self.pf_gl.borrow_mut() = Some(gl);
                lg
            }
            None => {
                let gn = format!("{p}.gate.weight");
                if self.dense.contains_key(&gn) {
                    self.dense_rows(&gn, x, t)?
                } else {
                    let sg_all = self.dense_rows(&format!("{p}.gate_sg.weight"), x, t)?;
                    let mut lg = tmp::<f32>(&s, t * ne)?;
                    let mut gl = tmp::<f32>(&s, t)?;
                    let (nei, ti) = (ne as i32, t as i32);
                    let k = self.gg_k.as_ref().unwrap();
                    let mut b = s.launch_builder(&k.split_gate_sg);
                    b.arg(&sg_all).arg(&nei).arg(&ti).arg(&mut lg).arg(&mut gl);
                    unsafe { b.launch(cfg1(t * (ne + 1), 256))? };
                    *self.pf_gl.borrow_mut() = Some(gl);
                    lg
                }
            }
        };
        let mut idx = tmp::<i32>(&s, t * nr)?;
        let mut wts = tmp::<f32>(&s, t * nr)?;
        let (n, k) = (ne as i32, nr as i32);
        Self::route_launch(&pk, &s, &logits, n, k, t, &mut idx, &mut wts)?;
        drop(logits);
        // The shared expert (independent of the routing) is queued before the routing's host round trip, so the GPU
        // computes it while the host plans the chunks (cuda L-158: ~1.5 ms of idle GPU per layer at 16k rows); still
        // added last. BESPOKE_PF_SHARED_EARLY=1: early (default: at the end).
        let routed = s.record_event(None)?;
        // (opt-in: holding its t × h output through the MoE ran 16k-row passes out of memory in serving, cuda L-159)
        let shared_pre = if std::env::var("BESPOKE_PF_SHARED_EARLY").as_deref() == Ok("1") { Some(self.shared_rows(&p, x, t)?) } else { None };
        // the routing comes back on the copy stream (right after the router), not behind the shared expert's GEMMs
        let idx_h = if shared_pre.is_some() {
            self.copy.wait(&routed)?;
            self.copy.clone_dtoh(&idx)?
        } else {
            s.clone_dtoh(&idx)?
        };
        // BESPOKE_ROUTE_DUMP=<file> (debug): every prompt token's routed experts per layer, in Strata's STRATA_DBG_FEAT record
        // format ([layer, pos, rows, 0] i32, rows · k u16 ids, rows · k bf16 weights — zeros here), for routing comparisons
        if let Ok(path) = std::env::var("BESPOKE_ROUTE_DUMP") {
            use std::io::Write;
            let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path)?;
            let mut b: Vec<u8> = vec![];
            for v in [l as i32, self.pos as i32, t as i32, 0] {
                b.extend_from_slice(&v.to_le_bytes());
            }
            for &e in &idx_h {
                b.extend_from_slice(&(e as u16).to_le_bytes());
            }
            b.extend(std::iter::repeat_n(0u8, 2 * idx_h.len()));
            f.write_all(&b)?;
        }
        let mut by_e: Vec<Vec<(i32, i32)>> = vec![vec![]; ne];
        for (i, &e) in idx_h.iter().enumerate() {
            by_e[e as usize].push(((i / nr) as i32, i as i32));
        }
        let used: Vec<usize> = (0..ne).filter(|&e| !by_e[e].is_empty()).collect();
        // All experts' row lists in one upload: rows then weight indices, expert by expert.
        let mut rows_all: Vec<i32> = vec![];
        let mut widx_all: Vec<i32> = vec![];
        let mut span = vec![(0usize, 0usize); ne];
        for &e in &used {
            span[e] = (rows_all.len(), by_e[e].len());
            rows_all.extend(by_e[e].iter().map(|r| r.0));
            widx_all.extend(by_e[e].iter().map(|r| r.1));
        }
        let rows_d = up!(&s, &rows_all)?;
        let widx_d = up!(&s, &widx_all)?;
        let pool = self.pf_pool.take();
        if let Some(pl) = &pool {
            s.wait(&pl.2)?;
        }
        let mut out = s.alloc_zeros::<f32>(t * h)?;
        let k = self.gg_k.as_ref().unwrap();
        let (hi, ii) = (h as i32, inter as i32);
        // G.S3 P1 (Strata's grouped expert GEMM): one gather, one gate+up GEMM, one SwiGLU, one down GEMM and one
        // per-token combine over every used expert (BESPOKE_PF_GROUPED=0: the per-expert loop below).
        let grouped = std::env::var("BESPOKE_PF_GROUPED").as_deref() != Ok("0")
            && k.moe_gemm3.contains_key(&gl.ty_gu) && k.moe_gemm3.contains_key(&gl.ty_dn) && h % 128 == 0 && (2 * inter) % 128 == 0;
        if grouped {
            // experts in chunks of at most BESPOKE_PF_GROUP_ROWS gathered rows (pf_group_rows, default 32,768)
            let max_rows: usize = pf_group_rows();
            // ... and at most BESPOKE_PF_GROUP_STAGED (default 128) experts needing a staging slot (neither resident nor in
            // the pool): the staging scratch stays bounded (~200 MB) whatever the pass
            let max_staged: usize = std::env::var("BESPOKE_PF_GROUP_STAGED").ok().and_then(|v| v.parse().ok()).unwrap_or(128);
            // Strata's prompt CPU share (cuda L-139): in a short pass (< BESPOKE_PF_CPU_MAX tokens, default 3,072) the CPU
            // tier's workers compute a share (BESPOKE_PF_CPU_FRAC, default 0.45) of the layer's experts that would otherwise
            // cross PCIe, fewest rows first, as one task while the GPU copies and computes the rest; their contributions
            // are added after the GPU experts' (deterministic for a given cache state, as the share itself).
            let cpu_max: usize = std::env::var("BESPOKE_PF_CPU_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(3072);
            let cpu_frac: f64 = std::env::var("BESPOKE_PF_CPU_FRAC").ok().and_then(|v| v.parse().ok()).unwrap_or(0.45);
            let mut cpu_e: Vec<usize> = vec![];
            let mut cpu_rows: Vec<usize> = vec![];   // global gathered rows of the CPU experts, compact order
            if let Some(gc) = self.gg_cpu.as_ref().filter(|gc| gc.layer_ok[l] && t < cpu_max && cpu_frac > 0.0) {
                let mut cand: Vec<usize> = used.iter().copied()
                    .filter(|&e| self.resid_host[l * ne + e] < 0 && !pool.as_ref().is_some_and(|pl| pl.1.contains_key(&e)))
                    .collect();
                let n_cpu = ((cand.len() as f64) * cpu_frac).round() as usize;
                cand.sort_by_key(|&e| (span[e].1, e));
                cpu_e = cand.into_iter().take(n_cpu).collect();
                cpu_e.sort();
                if !cpu_e.is_empty() {
                    let xh = s.clone_dtoh(x)?;
                    let mut jobs = vec![];
                    for &e in &cpu_e {
                        let (o, n) = span[e];
                        let mut j0 = 0;
                        while j0 < n {
                            let j1 = (j0 + 8).min(n);
                            jobs.push(bespoke_cpu::gguf::Job {
                                e: gc.exp(l, e),
                                rows: (j0..j1).map(|j| rows_all[o + j] as usize).collect(),
                                qs: (j0..j1).map(|j| cpu_rows.len() + j).collect(),
                            });
                            j0 = j1;
                        }
                        cpu_rows.extend(o..o + n);
                    }
                    gc.pf_post(crate::gg_cpu::PfTask { jobs, x: xh, out: vec![0f32; cpu_rows.len() * h] });
                }
            }
            // the layer input once in f16: the gate / up GEMMs gather their rows from it through the chunk's token list
            let mut x16 = tmp::<u16>(&s, t * h)?;
            {
                let nn = (t * h) as i64;
                let mut b = s.launch_builder(&k.to_f16);
                b.arg(x).arg(&nn).arg(&mut x16);
                unsafe { b.launch(flat(t * h))? };
            }
            let mut chunks: Vec<Vec<usize>> = vec![vec![]];
            let (mut nrows, mut nst) = (0, 0);
            for &e in used.iter().filter(|e| cpu_e.binary_search(e).is_err()) {
                let staged = self.resid_host[l * ne + e] < 0 && !pool.as_ref().is_some_and(|pl| pl.1.contains_key(&e));
                if nrows > 0 && (nrows + span[e].1 > max_rows || (staged && nst >= max_staged)) {
                    chunks.push(vec![]);
                    nrows = 0;
                    nst = 0;
                }
                chunks.last_mut().unwrap().push(e);
                nrows += span[e].1;
                nst += staged as usize;
            }
            // L-214: the chunk buffers (down output, activation) at one size for every chunk and layer of the pass, so the
            // stream-ordered pool hands back the block it just freed (per-chunk sizes fragmented it: 320 MB allocations
            // needed a pool trim at 32k-row chunks)
            let rt_cap = chunks.iter().map(|ch| ch.iter().map(|&e| span[e].1).sum::<usize>()).max().unwrap_or(0).max(max_rows.min(t * nr));
            for ch in &chunks {
                // the chunk's rows, compact (its experts need not be adjacent in the gathered order: CPU experts are out)
                let rt: usize = ch.iter().map(|&e| span[e].1).sum();
                let mut loc: HashMap<usize, usize> = HashMap::new();
                let mut ch_tok: Vec<i32> = Vec::with_capacity(rt);
                let mut ch_widx: Vec<i32> = Vec::with_capacity(rt);
                for &e in ch {
                    let (o, n) = span[e];
                    loc.insert(e, ch_tok.len());
                    ch_tok.extend_from_slice(&rows_all[o..o + n]);
                    ch_widx.extend_from_slice(&widx_all[o..o + n]);
                }
                let (ch_tok_d, ch_widx_d) = (up!(&s, &ch_tok)?, up!(&s, &ch_widx)?);
                let mut wgu: Vec<u64> = vec![];
                let mut wdn: Vec<u64> = vec![];
                let mut r0s: Vec<i32> = vec![];
                let mut rns: Vec<i32> = vec![];
                // experts neither resident nor in the prefill pool: one bulk H2D copy each into chunk scratch first (the
                // GEMM's small decode loads would each cross PCIe from the mapped store)
                let mut zc: Vec<usize> = ch.iter().copied()
                    .filter(|&e| self.resid_host[l * ne + e] < 0 && !pool.as_ref().is_some_and(|pl| pl.1.contains_key(&e)))
                    .collect();
                zc.retain(|e| cpu_e.binary_search(e).is_err());
                let sb = self.cache.slot_bytes;
                let scratch = tmp::<u8>(&s, zc.len().max(1) * sb)?;
                let sbase = scratch.device_ptr(&s).0;
                let mut zaddr = HashMap::new();
                // the copies run on the copy stream while the resident experts' gate / up GEMM runs (cuda L-141)
                let alloc_ev = s.record_event(None)?;
                self.copy.wait(&alloc_ev)?;
                for (i, &e) in zc.iter().enumerate() {
                    let (off, len) = self.store.ranges[l][e];
                    let dst = sbase + (i * sb) as u64;
                    let r = unsafe { cudarc::driver::sys::cuMemcpyHtoDAsync_v2(dst, self.store.host.add(off) as *const std::ffi::c_void, len, self.copy.cu_stream()) };
                    ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "grouped prefill staging copy: {r:?}");
                    zaddr.insert(e, dst);
                }
                let staged_ev = self.copy.record_event(None)?;
                // work items in four groups: resident big / small, then staged big / small
                let mut items: [Vec<(u64, u64, i32, i32)>; 4] = [vec![], vec![], vec![], vec![]];
                for &e in ch {
                    if cpu_e.binary_search(&e).is_ok() {
                        continue;
                    }
                    let key = l * ne + e;
                    let base: u64 = if self.resid_host[key] >= 0 {
                        self.cache.slot_host[self.resid_host[key] as usize]
                    } else if let Some(a) = pool.as_ref().and_then(|pl| pl.1.get(&e)) {
                        *a as u64
                    } else {
                        zaddr[&e]
                    };
                    let db = match &self.gg_dn[l] {
                        Some(d) => d.device_ptr(&s).0 + (e * gl.dn_row_bytes * h) as u64,
                        None => base + 2 * gl.gate_bytes as u64,
                    };
                    let (o, n) = span[e];
                    // experts with >= 64 rows: 128-row tiles for gg_moe_gemm3 (listed first), the rest 64-row tiles (gemmh)
                    let big = n >= 64;
                    let step = if big { 128 } else { 64 };
                    let grp = (if zaddr.contains_key(&e) { 2 } else { 0 }) + (!big) as usize;
                    let mut m = 0;
                    while m < n {
                        items[grp].push((base, db, (loc[&e] + m) as i32, (n - m).min(step) as i32));
                        m += step;
                    }
                }
                let cnt: Vec<u32> = items.iter().map(|v| v.len() as u32).collect();
                let offs: Vec<u32> = cnt.iter().scan(0, |a, &c| { let o = *a; *a += c; Some(o) }).collect();
                for &(a, d, r0, rn) in items.iter().flatten() {
                    wgu.push(a);
                    wdn.push(d);
                    r0s.push(r0);
                    rns.push(rn);
                }
                // GgWork records: {u64 w, i32 row0, i32 rows} = 4 u32 words each
                let pack = |w: &[u64]| -> Vec<u32> {
                    w.iter().zip(r0s.iter().zip(&rns)).flat_map(|(&a, (&r0, &rn))| [a as u32, (a >> 32) as u32, r0 as u32, rn as u32]).collect()
                };
                let (work_gu, work_dn) = (up!(&s, &pack(&wgu))?, up!(&s, &pack(&wdn))?);
                let _nw = wgu.len() as u32;
                // one grouped launch per tile kind: gg_moe_gemm2 over the big items, gg_moe_gemm over the rest
                let launch = |b_fn: &CudaFunction, work: &CudaSlice<u32>, off: u32, n_items: u32, xin: &CudaSlice<f32>, yout: &mut CudaSlice<f32>,
                              nn: usize, kk: usize, rb: i64, threads: u32| -> Result<()> {
                    if n_items == 0 {
                        return Ok(());
                    }
                    let w = work.slice((off as usize) * 4..);
                    let (ni, ki) = (nn as i32, kk as i32);
                    let mut b = s.launch_builder(b_fn);
                    b.arg(&w).arg(xin).arg(yout).arg(&ni).arg(&ki).arg(&rb);
                    unsafe { b.launch(LaunchConfig { grid_dim: ((nn / 64) as u32, n_items, 1), block_dim: (threads, 1, 1), shared_mem_bytes: 0 })? };
                    Ok(())
                };
                let rti = rt as i32;
                let rows_c = &ch_tok_d;
                let _ = rows_c;
                let launch_h = |b_fn: &CudaFunction, work: &CudaSlice<u32>, off: u32, n_items: u32, xin: &CudaSlice<u16>, yout: &mut CudaSlice<f32>,
                                nn: usize, kk: usize, rb: i64, threads: u32, bn: usize| -> Result<()> {
                    if n_items == 0 {
                        return Ok(());
                    }
                    let w = work.slice((off as usize) * 4..);
                    let (ni, ki) = (nn as i32, kk as i32);
                    let mut b = s.launch_builder(b_fn);
                    b.arg(&w).arg(xin).arg(yout).arg(&ni).arg(&ki).arg(&rb);
                    unsafe { b.launch(LaunchConfig { grid_dim: ((nn / bn) as u32, n_items, 1), block_dim: (threads, 1, 1), shared_mem_bytes: 0 })? };
                    Ok(())
                };
                let _ = &launch;
                // expert-gemm.md step 1: the 128-row items on gg_moe_hg8 (persistent, one block per SM; identical outputs).
                // Gate / up and down by default (BESPOKE_PF_MOE_HG8=0: gemm3g for gate / up; BESPOKE_PF_MOE_HG8_DN=0: gemm3 for
                // down). LOG L-212.
                // Only from BESPOKE_PF_MOE_HG8_MIN tokens a pass (default 2,048): one block per SM is under-filled by short
                // passes (turn512 −5 %).
                let hg8_min: usize = std::env::var("BESPOKE_PF_MOE_HG8_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(2048);
                let hg8 = std::env::var("BESPOKE_PF_MOE_HG8").as_deref() != Ok("0") && k.moe_hg8.contains_key(&gl.ty_gu) && k.sms > 0 && t >= hg8_min;
                let hg8_dn = std::env::var("BESPOKE_PF_MOE_HG8_DN").as_deref() != Ok("0") && k.moe_hg8.contains_key(&gl.ty_dn) && k.sms > 0 && t >= hg8_min;
                // yout: the f32 output, or (fz = inter > 0) the f16 SwiGLU activation [rows][inter] (fused epilogue)
                let hg8_launch = |f: &CudaFunction, work: &CudaSlice<u32>, off: u32, n_items: u32, xin: &CudaSlice<u16>, yout: u64,
                                  nn: usize, kk: usize, rb: i64, gidx: Option<&CudaSlice<i32>>, fz: i32| -> Result<()> {
                    if n_items == 0 {
                        return Ok(());
                    }
                    let w = work.slice((off as usize) * 4..);
                    let (ni, ni32, ki) = (n_items as i32, nn as i32, kk as i32);
                    let units = n_items as usize * (nn / 128);
                    let null: u64 = 0;
                    let mut b = s.launch_builder(f);
                    b.arg(&w).arg(&ni).arg(xin).arg(&yout).arg(&ni32).arg(&ki).arg(&rb);
                    match gidx { Some(gx) => { b.arg(gx); } None => { b.arg(&null); } }
                    b.arg(&fz);
                    unsafe { b.launch(LaunchConfig { grid_dim: ((units as u32).min(k.sms), 1, 1), block_dim: (256, 1, 1),
                                                     shared_mem_bytes: crate::gguf::HG8_SMEM as u32 })? };
                    Ok(())
                };
                let mut act = tmp::<u16>(&s, rt_cap * inter)?;
                // expert-gemm.md step 2: SwiGLU in hg8's gate / up epilogue (identical); the small items keep gate / up in
                // f32 and a SwiGLU over their rows only. BESPOKE_PF_MOE_HG8_SWIGLU=0: off.
                let fuse = hg8 && std::env::var("BESPOKE_PF_MOE_HG8_SWIGLU").as_deref() != Ok("0");
                // fused: the f32 gate / up buffer holds the small items' rows only, packed (step 3: room for larger chunks);
                // work_guc = the items with those compact rows (the big items' entries unused)
                let mut r0c: Vec<i32> = r0s.clone();
                let mut small_rows = 0usize;
                if fuse {
                    for g in [1usize, 3] {
                        for idx in offs[g] as usize..(offs[g] + cnt[g]) as usize {
                            r0c[idx] = small_rows as i32;
                            small_rows += rns[idx] as usize;
                        }
                    }
                }
                // (the small items' gemmhg gathers its x rows through gidx[row0 + r]: a compact token list to match)
                let (work_guc, tok_c) = if fuse {
                    let v: Vec<u32> = wgu.iter().zip(r0c.iter().zip(&rns)).flat_map(|(&a, (&r0, &rn))| [a as u32, (a >> 32) as u32, r0 as u32, rn as u32]).collect();
                    let mut tc: Vec<i32> = Vec::with_capacity(small_rows.max(1));
                    for g in [1usize, 3] {
                        for idx in offs[g] as usize..(offs[g] + cnt[g]) as usize {
                            let (r0, rn) = (r0s[idx] as usize, rns[idx] as usize);
                            tc.extend_from_slice(&ch_tok[r0..r0 + rn]);
                        }
                    }
                    if tc.is_empty() {
                        tc.push(0);
                    }
                    (Some(up!(&s, &v)?), Some(up!(&s, &tc)?))
                } else {
                    (None, None)
                };
                let mut gu = tmp::<f32>(&s, if fuse { small_rows.max(1) } else { rt } * 2 * inter)?;
                for g in 0..4 {
                    if g == 2 {
                        s.wait(&staged_ev)?;
                    }
                    if cnt[g] == 0 {
                        continue;
                    }
                    // x rows gathered on the fly from x16 through the chunk's token list (no gathered copy)
                    let (n2, rb) = ((2 * inter) as i32, gl.gu_row_bytes as i64);
                    if g % 2 == 0 && hg8 {
                        let (yp, fz) = if fuse { (act.device_ptr(&s).0, ii) } else { (gu.device_ptr(&s).0, 0) };
                        hg8_launch(&k.moe_hg8[&gl.ty_gu], &work_gu, offs[g], cnt[g], &x16, yp, 2 * inter, h, rb, Some(&ch_tok_d), fz)?;
                        continue;
                    }
                    let (f, th, bn) = if g % 2 == 0 { (&k.moe_gemm3g[&gl.ty_gu], 256, 128) } else { (&k.moe_gemmhg[&gl.ty_gu], 128, 64) };
                    let w = work_guc.as_ref().unwrap_or(&work_gu).slice((offs[g] as usize) * 4..);
                    let mut b = s.launch_builder(f);
                    b.arg(&w).arg(&x16).arg(&mut gu).arg(&n2).arg(&hi).arg(&rb).arg(tok_c.as_ref().unwrap_or(&ch_tok_d));
                    unsafe { b.launch(LaunchConfig { grid_dim: ((2 * inter / bn) as u32, cnt[g], 1), block_dim: (th, 1, 1), shared_mem_bytes: 0 })? };
                }
                if fuse {
                    for g in [1usize, 3] {
                        if cnt[g] == 0 {
                            continue;
                        }
                        let w = work_gu.slice((offs[g] as usize) * 4..);
                        let wc = work_guc.as_ref().unwrap().slice((offs[g] as usize) * 4..);
                        let mut b = s.launch_builder(&k.swiglu_items);
                        b.arg(&wc).arg(&w).arg(&gu).arg(&ii).arg(&mut act);
                        unsafe { b.launch(LaunchConfig { grid_dim: (cnt[g], 1, 1), block_dim: (128, 4, 1), shared_mem_bytes: 0 })? };
                    }
                } else {
                    let mut b = s.launch_builder(&k.swiglu_h);
                    b.arg(&gu).arg(&rti).arg(&ii).arg(&mut act);
                    unsafe { b.launch(flat(rt * inter))? };
                }
                drop(gu);
                let mut ye = tmp::<f32>(&s, rt_cap * h)?;
                for g in 0..4 {
                    if g % 2 == 0 && hg8_dn {
                        hg8_launch(&k.moe_hg8[&gl.ty_dn], &work_dn, offs[g], cnt[g], &act, ye.device_ptr(&s).0, h, inter, gl.dn_row_bytes as i64, None, 0)?;
                        continue;
                    }
                    let (f, th, bn) = if g % 2 == 0 { (&k.moe_gemm3[&gl.ty_dn], 256, 128) } else { (&k.moe_gemmh[&gl.ty_dn], 128, 64) };
                    launch_h(f, &work_dn, offs[g], cnt[g], &act, &mut ye, h, inter, gl.dn_row_bytes as i64, th, bn)?;
                }
                // the chunk's touched tokens only (first-touch order) with their rows in the same order as the full table
                // (cuda L-147: the t × nr table per chunk cost host time and a combine over every token). BESPOKE_PF_COMBL=0: off.
                if h % 4 == 0 && nr <= 16 && std::env::var("BESPOKE_PF_COMBL").as_deref() != Ok("0") {
                    let mut slot = vec![-1i32; t];
                    let mut toks: Vec<i32> = Vec::new();
                    let mut rows_c: Vec<i32> = Vec::new();
                    let mut fill_c: Vec<u8> = Vec::new();
                    for &e in ch {
                        let (o, n) = span[e];
                        let le = loc[&e];
                        for j in 0..n {
                            let tt = rows_all[o + j] as usize;
                            let si = if slot[tt] < 0 {
                                slot[tt] = toks.len() as i32;
                                toks.push(tt as i32);
                                rows_c.extend(std::iter::repeat(-1).take(nr));
                                fill_c.push(0);
                                toks.len() - 1
                            } else {
                                slot[tt] as usize
                            };
                            rows_c[si * nr + fill_c[si] as usize] = (le + j) as i32;
                            fill_c[si] += 1;
                        }
                    }
                    if !toks.is_empty() {
                        let nt = toks.len();
                        toks.extend_from_slice(&rows_c);
                        let td = up!(&s, &toks)?;
                        let (ki, widx_c) = (nr as i32, &ch_widx_d);
                        let (tl, tr) = (td.slice(..nt), td.slice(nt..));
                        let mut b = s.launch_builder(&k.combine_tok4l);
                        b.arg(&ye).arg(&tl).arg(&tr).arg(widx_c).arg(&wts).arg(&ki).arg(&hi).arg(&mut out);
                        unsafe { b.launch(LaunchConfig { grid_dim: (nt as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })? };
                    }
                    continue;
                }
                // token t's rows of this chunk in ascending expert order; weights indexed by the global row
                let mut tok_rows = vec![-1i32; t * nr];
                let mut fill = vec![0usize; t];
                for &e in ch {
                    let (o, n) = span[e];
                    for j in 0..n {
                        let tt = rows_all[o + j] as usize;
                        tok_rows[tt * nr + fill[tt]] = (loc[&e] + j) as i32;
                        fill[tt] += 1;
                    }
                }
                let tok_d = up!(&s, &tok_rows)?;
                let widx_c = &ch_widx_d;
                if h % 4 == 0 && nr <= 16 {
                    let ki = nr as i32;
                    let mut b = s.launch_builder(&k.combine_tok4);
                    b.arg(&ye).arg(&tok_d).arg(widx_c).arg(&wts).arg(&ki).arg(&hi).arg(&mut out);
                    unsafe { b.launch(LaunchConfig { grid_dim: (t as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })? };
                } else {
                    let (ti, ki) = (t as i32, nr as i32);
                    let mut b = s.launch_builder(&k.combine_tok);
                    b.arg(&ye).arg(&tok_d).arg(widx_c).arg(&wts).arg(&ti).arg(&ki).arg(&hi).arg(&mut out);
                    unsafe { b.launch(flat(t * h))? };
                }
            }
            if !cpu_e.is_empty() {
            let task = self.gg_cpu.as_ref().unwrap().pf_wait();
            let nc = cpu_rows.len();
            let ycpu = up!(&s, &task.out)?;
            let widx_c: Vec<i32> = cpu_rows.iter().map(|&r| widx_all[r]).collect();
            let widx_cd = up!(&s, &widx_c)?;
            let mut tok_rows = vec![-1i32; t * nr];
            let mut fill = vec![0usize; t];
            for (c, &r) in cpu_rows.iter().enumerate() {
                let tt = rows_all[r] as usize;
                tok_rows[tt * nr + fill[tt]] = c as i32;
                fill[tt] += 1;
            }
            let tok_d = up!(&s, &tok_rows)?;
            let ki = nr as i32;
            let mut b = s.launch_builder(&k.combine_tok4);
            b.arg(&ycpu).arg(&tok_d).arg(&widx_cd).arg(&wts).arg(&ki).arg(&hi).arg(&mut out);
            unsafe { b.launch(LaunchConfig { grid_dim: (t as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })? };
            let _ = nc;
            }
        }
        for &e in if grouped { &[][..] } else { &used[..] } {
            let key = l * ne + e;
            let base: u64 = if self.resid_host[key] >= 0 {
                self.cache.slot_host[self.resid_host[key] as usize]
            } else if let Some(a) = pool.as_ref().and_then(|pl| pl.1.get(&e)) {
                *a as u64
            } else {
                self.store.dev + self.store.ranges[l][e].0 as u64
            };
            let mut wgu = tmp::<u16>(&s, 2 * inter * h)?;
            let mut wd = tmp::<u16>(&s, h * inter)?;
            {
                let rb = gl.gu_row_bytes as i64;
                let mut b = s.launch_builder(&k.deq_f16[&gl.ty_gu]);
                b.arg(&base).arg(&rb).arg(&hi).arg(&mut wgu);
                unsafe { b.launch(g2(2 * inter, 1, 128, 0))? };
                let db = match &self.gg_dn[l] {
                    Some(d) => d.device_ptr(&s).0 + (e * gl.dn_row_bytes * h) as u64,
                    None => base + 2 * gl.gate_bytes as u64,
                };
                let rb = gl.dn_row_bytes as i64;
                let mut b = s.launch_builder(&k.deq_f16[&gl.ty_dn]);
                b.arg(&db).arg(&rb).arg(&ii).arg(&mut wd);
                unsafe { b.launch(g2(h, 1, 128, 0))? };
            }
            let (o, ne_rows) = span[e];
            let rows = rows_d.slice(o..o + ne_rows);
            let widx = widx_d.slice(o..o + ne_rows);
            let mut xe = tmp::<f32>(&s, ne_rows * h)?;
            let nri = ne_rows as i32;
            {
                let mut b = s.launch_builder(&k.gather_rows);
                b.arg(x).arg(&rows).arg(&nri).arg(&hi).arg(&mut xe);
                unsafe { b.launch(flat(ne_rows * h))? };
            }
            let dgu = crate::flashnext::Dense { data: wgu, wtype: 0, shape: vec![2 * inter, h] };
            let gu = self.dense_rows_w("gguf expert gate+up", &dgu, &xe, ne_rows)?;
            let mut act = tmp::<f32>(&s, ne_rows * inter)?;
            {
                let mut b = s.launch_builder(&k.swiglu_gu);
                b.arg(&gu).arg(&nri).arg(&ii).arg(&mut act);
                unsafe { b.launch(flat(ne_rows * inter))? };
            }
            let dd = crate::flashnext::Dense { data: wd, wtype: 0, shape: vec![h, inter] };
            let ye = self.dense_rows_w("gguf expert down", &dd, &act, ne_rows)?;
            {
                let mut b = s.launch_builder(&k.scatter_add);
                b.arg(&ye).arg(&rows).arg(&widx).arg(&wts).arg(&nri).arg(&hi).arg(&mut out);
                unsafe { b.launch(flat(ne_rows * h))? };
            }
        }
        // The next layer's pool copies must not overwrite what this layer read.
        let tail = s.record_event(None)?;
        self.copy.wait(&tail)?;
        drop(pool);
        let (ysh, glg) = match shared_pre {
            Some(v) => v,
            None => self.shared_rows(&p, x, t)?,
        };
        {
            let ti = t as i32;
            let mut b = s.launch_builder(&pk.add_shared);
            b.arg(&ysh).arg(&glg).arg(&mut out).arg(&hi).arg(&ti);
            unsafe { b.launch(flat(t * h))? };
        }
        Ok(out)
    }

    /// The shared expert's output and its gate logits over `t` rows of layer prefix `p` (`…mlp`).
    fn shared_rows(&mut self, p: &str, x: &CudaSlice<f32>, t: usize) -> Result<(CudaSlice<f32>, CudaSlice<f32>)> {
        let pk = self.prefill_k.clone().expect("prefill kernels");
        let s = self.gpu.stream.clone();
        let inter = self.cfg.moe_intermediate_size;
        let names = [format!("{p}.shared_expert.gate_proj"), format!("{p}.shared_expert.up_proj")];
        let (sg, su) = match self.gg_rows_gemm_multi(&names, x, t)? {
            Some(mut v) => {
                let u = v.pop().unwrap();
                (v.pop().unwrap(), u)
            }
            None => (self.exl3_rows(&names[0], x, t)?, self.exl3_rows(&names[1], x, t)?),
        };
        let mut sa = tmp::<f32>(&s, t * inter)?;
        let nn = t * inter;
        {
            let mut b = s.launch_builder(&pk.swiglu);
            b.arg(&sg).arg(&su).arg(&mut sa).arg(&nn);
            unsafe { b.launch(flat(nn))? };
        }
        let ysh = self.exl3_rows(&format!("{p}.shared_expert.down_proj"), &sa, t)?;
        let pre = self.pf_gl.borrow_mut().take();
        let gl = match pre {
            Some(g) => g,
            None => self.dense_rows(&format!("{p}.shared_expert_gate.weight"), x, t)?,
        };
        Ok((ysh, gl))
    }
}

/// Device memory from `cuMemAlloc` (outside the stream-ordered pool); the context is synchronized before it is freed,
/// so no copy on any stream can still target it (cuda LOG L-057).
struct RawDevBuf {
    ptr: u64,
}

impl RawDevBuf {
    fn alloc(bytes: usize) -> Result<RawDevBuf> {
        let mut p: cudarc::driver::sys::CUdeviceptr = 0;
        let r = unsafe { cudarc::driver::sys::cuMemAlloc_v2(&mut p, bytes) };
        ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "prefill pool alloc ({bytes} bytes): {r:?}");
        crate::flashnext::dbg_va("prefill pool (cuMemAlloc)", p, bytes);
        Ok(RawDevBuf { ptr: p })
    }
}

impl Drop for RawDevBuf {
    fn drop(&mut self) {
        unsafe {
            cudarc::driver::sys::cuCtxSynchronize();
            cudarc::driver::sys::cuMemFree_v2(self.ptr);
        }
    }
}

/// Return the stream-ordered pool's unused memory to the device (the caller has synchronized).
pub(crate) fn trim_mem_pool() {
    unsafe {
        let mut pool: cudarc::driver::sys::CUmemoryPool = std::ptr::null_mut();
        let mut dev: cudarc::driver::sys::CUdevice = 0;
        cudarc::driver::sys::cuCtxGetDevice(&mut dev);
        if cudarc::driver::sys::cuDeviceGetDefaultMemPool(&mut pool, dev) == cudarc::driver::sys::CUresult::CUDA_SUCCESS {
            cudarc::driver::sys::cuMemPoolTrimTo(pool, 0);
        }
    }
}

/// BESPOKE_PF_HGEMM_MAX: largest pass (rows) for the f16 dense GEMM path (default 4,096; larger passes keep the
/// quantized-tile path — serving VRAM is tight during long prefills).
fn hgemm_max_rows() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("BESPOKE_PF_HGEMM_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(1 << 20))
}

/// Rows a grouped-MoE chunk holds at most (BESPOKE_PF_GROUP_ROWS, default 32,768: fewer chunks, so each token's output
/// row is read and rewritten by the combine fewer times; L-214).
pub(crate) fn pf_group_rows() -> usize {
    std::env::var("BESPOKE_PF_GROUP_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(32768)
}
