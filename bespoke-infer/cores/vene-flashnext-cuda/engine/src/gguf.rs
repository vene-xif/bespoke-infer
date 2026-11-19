//! GGUF weights in the VENE core (WORKPLAN Phase G; tensor map: engine SPEC.md "GGUF weights"). With
//! `BESPOKE_GGUF=<file or dir>` the main model's weights come from a llama.cpp `qwen4exp` GGUF instead of the EXL3
//! checkpoint (config, tokenizer, n-gram table and the MTP layer still come from the checkpoint):
//! - quantized linears (and the BF16 indexer projection) → `GgTensor`, run by the `gguf.cu` GEMVs through `lin`;
//! - small BF16 / F32 / F16 tensors → the existing `Dense` map under the HF names (norm weights shifted back by −1,
//!   `ssm_a` = −exp(A_log) mapped back to A_log, GDN V heads un-tiled);
//! - routed experts → the pinned expert store ([gate rows][up rows][down rows] per expert), run by `gg_moe_*`.

use crate::flashnext::{layer_name, Dense, P};
use anyhow::{anyhow, bail, ensure, Context, Result};
use bespoke_model::flashnext::Config;
use bespoke_sdk_weights::gguf::{GgmlType, Gguf};
use cudarc::driver::{CudaFunction, CudaModule, CudaSlice, CudaStream};
use half::{bf16, f16};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;

/// `BESPOKE_GGUF`: the GGUF file(s) / directory to load, if set.
/// G.S: the expert kernels' row capacity for a call of t rows (kernels/gguf.cu `MQ`).
/// BESPOKE_GQ_CHUNK=c (2 or 4): windows wider than c run the fused gate / up and down experts on the chunked c-row
/// kernels (`_c`: an expert's rows c at a time; decode experts hold ~1.5 rows and the 8-row kernel's registers cost
/// occupancy). None: the bucket kernels (gq_mq).
pub fn gq_chunk(t: usize) -> Option<usize> {
    static C: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    // default 4 (Strata's GRP_NC; cuda L-176: in-run A/B T5 −2.5 % / −5.8 %); BESPOKE_GQ_CHUNK=0 off
    let c = *C.get_or_init(|| std::env::var("BESPOKE_GQ_CHUNK").ok().and_then(|v| v.parse().ok()).filter(|&c: &usize| c == 0 || c == 2 || c == 4).unwrap_or(4));
    // BESPOKE_AB_FEATURE=chunk4: arm 1 walks rows 4 at a time (Strata's GRP_NC)
    let c = if bespoke_cpu::ab_feature("chunk4") { 4 } else { c };
    (c > 0 && t > c).then_some(c)
}

pub fn gq_mq(t: usize) -> usize {
    match t {
        1 => 1,
        2 => 2,
        3 | 4 => 4,
        _ => 8,
    }
}

/// G.S: rows per 256-thread block of the gq kernels (kernels/gguf.cu `gq_lanes`: 16 lanes per row for K >= 2048, else 8).
pub fn gq_rows_per_block(k: usize) -> usize {
    if k >= 2048 { 16 } else { 32 }
}

/// G.S: int8-activation GEMVs (BESPOKE_GQ=0: the f32 correctness-first kernels).
/// A5.1: Q6_K linears (decode / verify, 1..8 rows) through Strata's MMVQ with q8_1 activations (BESPOKE_MMVQ=1).
pub fn mmvq_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("BESPOKE_MMVQ").as_deref() == Ok("1"))
}

pub fn gq_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("BESPOKE_GQ").as_deref() != Ok("0"))
}

fn gq_allowed(hf: &str) -> bool {
    !std::env::var("BESPOKE_GQ_SKIP").unwrap_or_default().split(',').any(|p| !p.is_empty() && hf.contains(p))
}

pub fn gguf_paths() -> Option<Vec<PathBuf>> {
    std::env::var("BESPOKE_GGUF").ok().filter(|s| !s.is_empty()).map(|s| s.split(',').map(PathBuf::from).collect())
}

/// BESPOKE_GGUF_MTP_EXPERTS=1 (with BESPOKE_GGUF_MTP): the MTP layer's routed and shared experts from the MTP GGUF as
/// well (e.g. Strata's drafter, tools/strata_mtp_gguf.py: Q2_0 experts), run by the GGUF expert kernels.
pub fn mtp_gguf_experts() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("BESPOKE_GGUF_MTP").is_ok() && std::env::var("BESPOKE_GGUF_MTP_EXPERTS").as_deref() == Ok("1"))
}

/// The MTP GGUF (BESPOKE_GGUF_MTP) when its experts are used.
pub fn open_mtp_experts() -> Result<Option<Gguf>> {
    if !mtp_gguf_experts() {
        return Ok(None);
    }
    let p = std::env::var("BESPOKE_GGUF_MTP")?;
    Ok(Some(Gguf::open(&[std::path::PathBuf::from(p)])?))
}

pub fn open() -> Result<Option<Gguf>> {
    let Some(p) = gguf_paths() else { return Ok(None) };
    let g = Gguf::open(&p)?;
    ensure!(g.arch() == Some("qwen4exp"), "GGUF architecture {:?}, want qwen4exp", g.arch());
    Ok(Some(g))
}

/// Kernel-name suffix of a type the `gguf.cu` kernels implement.
pub fn suffix(ty: GgmlType) -> Result<&'static str> {
    use GgmlType::*;
    Ok(match ty {
        BF16 => "bf16",
        Q8_0 => "q8_0",
        Q2_0 => "q2_0",
        Q4_K => "q4_k",
        Q5_K => "q5_k",
        Q6_K => "q6_k",
        IQ2_S => "iq2_s",
        IQ3_XXS => "iq3_xxs",
        IQ3_S => "iq3_s",
        IQ4_NL => "iq4_nl",
        IQ4_XS => "iq4_xs",
        t => bail!("no GGUF kernels for {t:?}"),
    })
}

/// gg_moe_hg8's dynamic shared memory: 4 ring slots of {x, w} 128 × 32 f16, the codebook and the staged raw block
/// groups (at most 99 KB: IQ2_S 97,280 B, IQ3_XXS 94,336 B)
pub const HG8_SMEM: usize = 101_376;

const TYPES: [GgmlType; 11] = [
    GgmlType::BF16,
    GgmlType::Q8_0,
    GgmlType::Q2_0,
    GgmlType::Q4_K,
    GgmlType::Q5_K,
    GgmlType::Q6_K,
    GgmlType::IQ2_S,
    GgmlType::IQ3_XXS,
    GgmlType::IQ3_S,
    GgmlType::IQ4_NL,
    GgmlType::IQ4_XS,
];

pub struct GgKernels {
    pub gemv: HashMap<GgmlType, CudaFunction>,
    pub gu: HashMap<GgmlType, CudaFunction>,
    pub dn: HashMap<GgmlType, CudaFunction>,
    pub deq: HashMap<GgmlType, CudaFunction>,
    pub deq_f16: HashMap<GgmlType, CudaFunction>,
    pub emb: HashMap<GgmlType, CudaFunction>,
    pub perm: CudaFunction,
    pub swiglu: CudaFunction,
    pub combine_rows: CudaFunction,
    pub gather_rows: CudaFunction,
    pub swiglu_gu: CudaFunction,
    pub scatter_add: CudaFunction,
    pub copy_cols: CudaFunction,
    /// G.S int8-activation (MMVQ-method) GEMVs and the activation quantizer.
    pub gq: HashMap<GgmlType, CudaFunction>,
    pub gq_quant: CudaFunction,
    /// A5.1 (BESPOKE_MMVQ=1): Strata's Q6_K decode MMVQ (mmvq_q6k_c1..8, L-156) and its q8_1 activation quantizer.
    pub mmvq_q6k: Vec<CudaFunction>,
    pub q81_quant: CudaFunction,
    /// (type, row capacity 1 / 2 / 4 / 8) → kernel.
    pub gq_gu: HashMap<(GgmlType, usize), CudaFunction>,
    /// Fused gate / up + SwiGLU + int8 quantization of h (512 threads, K = 2,560), by (type, row capacity).
    pub gq_guq: HashMap<(GgmlType, usize), CudaFunction>,
    /// G.S3 P1: grouped expert GEMM (prefill) by weight type, and the per-token combine.
    pub moe_gemm: HashMap<GgmlType, CudaFunction>,
    pub moe_gemm2: HashMap<GgmlType, CudaFunction>,
    /// cuda L-140: grouped GEMMs on f16 gathered rows — gemm3 (128 × 128 tiles, ldmatrix) and gemmh (64 × 64).
    pub moe_gemm3: HashMap<GgmlType, CudaFunction>,
    pub moe_gemmh: HashMap<GgmlType, CudaFunction>,
    /// cuda L-142: the same with x rows gathered on the fly through a row-index table
    pub moe_gemm3g: HashMap<GgmlType, CudaFunction>,
    pub moe_gemmhg: HashMap<GgmlType, CudaFunction>,
    /// expert-gemm.md step 1: hg8m (hg7's mainloop, warp-specialized decode, persistent), by weight type; SM count
    pub moe_hg8: HashMap<GgmlType, CudaFunction>,
    pub sms: u32,
    pub gather_h: CudaFunction,
    pub swiglu_h: CudaFunction,
    pub swiglu_items: CudaFunction,
    pub combine_tok: CudaFunction,
    pub combine_tok4: CudaFunction,
    /// G.S3 P1: f16 tensor-core GEMM (prefill dense projections) and the f32 → f16 conversion of its input.
    pub hgemm: CudaFunction,
    pub to_f16: CudaFunction,
    pub hgemm_f: CudaFunction,
    pub hgemm_fm: CudaFunction,
    pub hgemm4: CudaFunction,
    pub hg7_256: CudaFunction,
    pub hg7_128: CudaFunction,
    /// cuda L-205: split-K hg7 128x128x3 (the HC down + inject GEMM)
    pub hg7s: CudaFunction,
    /// bf16 variants (WORKPLAN Q2 / B4: the exact router / gate GEMMs of prefill) and the activation conversion.
    pub hg7bf_256: CudaFunction,
    pub hg7bf_128: CudaFunction,
    pub to_bf16: CudaFunction,
    pub combine_tok4l: CudaFunction,
    pub hc_upmix2: CudaFunction,
    pub hc_upmix2r: CudaFunction,
    /// HC1 (cuda L-206): token tiles fastest, conflict-free A stores
    pub hc_upmix2rt: CudaFunction,
    pub stage_part: CudaFunction,
    pub addr_mapped: CudaFunction,
    /// cuda L-141 + NT specialization: (type, lanes_key 16/32/116/132, nt 1/2/4/8).
    pub gq2: HashMap<(GgmlType, usize, usize), CudaFunction>,
    pub gq_dn: HashMap<(GgmlType, usize), CudaFunction>,
    pub gq_uniq: CudaFunction,
    pub gq_plan: CudaFunction,
    pub gq_uplan: CudaFunction,
    pub route_plan: CudaFunction,
    pub x_to_host: CudaFunction,
    pub gq_dn_static: CudaFunction,
    pub cpu_post: CudaFunction,
    pub cpu_doorbell: CudaFunction,
    pub fetch_full: CudaFunction,
    /// chunked fused gate / up and down kernels, (type, c) for c in {2, 4} (BESPOKE_GQ_CHUNK)
    pub gq_guq_c: HashMap<(GgmlType, usize), CudaFunction>,
    pub gq_dn_c: HashMap<(GgmlType, usize), CudaFunction>,
    pub cpu_gather: CudaFunction,
    pub cpu_wait: CudaFunction,
}

impl GgKernels {
    pub fn load(m: &Arc<CudaModule>) -> Result<GgKernels> {
        let mut k = GgKernels {
            gemv: HashMap::new(),
            gu: HashMap::new(),
            dn: HashMap::new(),
            deq: HashMap::new(),
            deq_f16: HashMap::new(),
            emb: HashMap::new(),
            perm: m.load_function("gg_perm")?,
            swiglu: m.load_function("gg_swiglu")?,
            combine_rows: m.load_function("gg_combine_rows")?,
            gather_rows: m.load_function("gg_gather_rows")?,
            swiglu_gu: m.load_function("gg_swiglu_gu")?,
            scatter_add: m.load_function("gg_scatter_add")?,
            copy_cols: m.load_function("gg_copy_cols")?,
            gq: HashMap::new(),
            gq_quant: m.load_function("gq_quant")?,
            mmvq_q6k: (1..=8).map(|c| m.load_function(&format!("mmvq_q6k_c{c}"))).collect::<Result<Vec<_>, _>>()?,
            q81_quant: m.load_function("mm_q81_quant")?,
            gq_gu: HashMap::new(),
            gq_guq: HashMap::new(),
            gq_guq_c: HashMap::new(),
            gq_dn_c: HashMap::new(),
            moe_gemm: HashMap::new(),
            moe_gemm2: HashMap::new(),
            moe_gemm3: HashMap::new(),
            gq2: HashMap::new(),
            moe_gemmh: HashMap::new(),
            moe_gemm3g: HashMap::new(),
            moe_gemmhg: HashMap::new(),
            moe_hg8: HashMap::new(),
            // the current context's device (0 if the query fails: gg_moe_hg8 then stays off)
            sms: unsafe {
                use cudarc::driver::sys as cs;
                let (mut d, mut v) = (0, 0);
                if cs::cuCtxGetDevice(&mut d) == cs::CUresult::CUDA_SUCCESS
                    && cs::cuDeviceGetAttribute(&mut v, cs::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, d) == cs::CUresult::CUDA_SUCCESS { v as u32 } else { 0 }
            },
            gather_h: m.load_function("gg_gather_rows_h")?,
            swiglu_h: m.load_function("gg_swiglu_gu_h")?,
            swiglu_items: m.load_function("gg_swiglu_items")?,
            combine_tok: m.load_function("gg_combine_tok")?,
            combine_tok4: m.load_function("gg_combine_tok4")?,
            hgemm: {
                // gg_hgemm2: 128 × 256 tiles, 3 stages (92,160 bytes of dynamic shared memory)
                let f = m.load_function("gg_hgemm2")?;
                f.set_attribute(cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 92160)?;
                f
            },
            to_f16: m.load_function("gg_f32_to_f16")?,
            stage_part: m.load_function("gq_stage_part")?,
            addr_mapped: m.load_function("gq_addr_mapped")?,
            hc_upmix2r: {
                let f = m.load_function("hc_upmix2r")?;
                f.set_attribute(cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 67584)?;
                f
            },
            hc_upmix2rt: {
                let f = m.load_function("hc_upmix2rt")?;
                f.set_attribute(cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 67584)?;
                f
            },
            hc_upmix2: {
                let f = m.load_function("hc_upmix2")?;
                f.set_attribute(cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 67584)?;
                f
            },
            hgemm_f: {
                let f = m.load_function("gg_hgemm2f")?;
                f.set_attribute(cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 92160)?;
                f
            },
            hgemm_fm: {
                let f = m.load_function("gg_hgemm2fm")?;
                f.set_attribute(cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 92160)?;
                f
            },
            combine_tok4l: m.load_function("gg_combine_tok4l")?,
            hgemm4: {
                let f = m.load_function("gg_hgemm4")?;
                f.set_attribute(cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 98304)?;
                f
            },
            hg7_256: {
                let f = m.load_function("gg_hg7_256")?;
                f.set_attribute(cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 98304)?;
                f
            },
            hg7s: {
                let f = m.load_function("gg_hg7s_128_3")?;
                f.set_attribute(cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 49152)?;
                f
            },
            hg7_128: {
                let f = m.load_function("gg_hg7_128")?;
                f.set_attribute(cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 49152)?;
                f
            },
            hg7bf_256: {
                let f = m.load_function("gg_hg7bf_256")?;
                f.set_attribute(cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 98304)?;
                f
            },
            hg7bf_128: {
                let f = m.load_function("gg_hg7bf_128")?;
                f.set_attribute(cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 49152)?;
                f
            },
            to_bf16: m.load_function("gg_f32_to_bf16")?,
            gq_dn: HashMap::new(),
            gq_uniq: m.load_function("gq_uniq")?,
            gq_plan: m.load_function("gq_plan")?,
            // gq_uplan2 (parallel dedup, identical outputs) unless BESPOKE_GQ_UPLAN2=0
            gq_uplan: m.load_function(if std::env::var("BESPOKE_GQ_UPLAN2").as_deref() == Ok("0") { "gq_uplan" } else { "gq_uplan2" })?,
            route_plan: m.load_function("gq_route_plan")?,
            x_to_host: m.load_function("gq_x_to_host")?,
            gq_dn_static: m.load_function("gq_dn_static")?,
            cpu_post: m.load_function("gq_cpu_post")?,
            cpu_doorbell: m.load_function("gq_cpu_doorbell")?,
            fetch_full: m.load_function("gq_fetch_full")?,
            cpu_gather: m.load_function("gq_cpu_gather")?,
            cpu_wait: m.load_function("gq_cpu_wait")?,
        };
        for t in [GgmlType::Q8_0, GgmlType::Q2_0, GgmlType::Q6_K, GgmlType::IQ2_S, GgmlType::IQ3_XXS, GgmlType::IQ4_NL, GgmlType::IQ4_XS] {
            k.moe_gemm.insert(t, m.load_function(&format!("gg_moe_gemm_{}", suffix(t)?))?);
            k.moe_gemm2.insert(t, m.load_function(&format!("gg_moe_gemm2_{}", suffix(t)?))?);
            k.moe_gemm3.insert(t, m.load_function(&format!("gg_moe_gemm3_{}", suffix(t)?))?);
            k.moe_gemmh.insert(t, m.load_function(&format!("gg_moe_gemmh_{}", suffix(t)?))?);
            k.moe_gemm3g.insert(t, m.load_function(&format!("gg_moe_gemm3g_{}", suffix(t)?))?);
            k.moe_gemmhg.insert(t, m.load_function(&format!("gg_moe_gemmhg_{}", suffix(t)?))?);
            if matches!(t, GgmlType::IQ2_S | GgmlType::IQ3_XXS | GgmlType::IQ4_XS | GgmlType::IQ4_NL | GgmlType::Q2_0) {
                let f = m.load_function(&format!("gg_moe_hg8_{}", suffix(t)?))?;
                f.set_attribute(cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, HG8_SMEM as i32)?;
                k.moe_hg8.insert(t, f);
            }
            k.gq.insert(t, m.load_function(&format!("gq_gemv_{}", suffix(t)?))?);
            for mq in [1usize, 2, 4, 8] {
                k.gq_gu.insert((t, mq), m.load_function(&format!("gq_moe_gu_{}_{mq}", suffix(t)?))?);
                k.gq_dn.insert((t, mq), m.load_function(&format!("gq_moe_dn_{}_{mq}", suffix(t)?))?);
                if matches!(t, GgmlType::IQ2_S | GgmlType::IQ3_XXS | GgmlType::IQ4_XS | GgmlType::IQ4_NL | GgmlType::Q2_0) {
                    // only the 1- / 2-row variants: capped at 3 blocks per SM the 4- / 8-row ones spill (216-680 bytes)
                    // (default on: deterministic bench +0.6 %, 3 reps; BESPOKE_GQ_LB3=0: off)
                    let lb3 = if mq <= 2 && std::env::var("BESPOKE_GQ_LB3").as_deref() != Ok("0") { "_lb3" } else { "" };
                    let g = if t == GgmlType::IQ3_XXS && std::env::var("BESPOKE_GQ_IQ3_GLOBAL").as_deref() == Ok("1") { "_g" } else { "" };
                    k.gq_guq.insert((t, mq), m.load_function(&format!("gq_moe_guq_{}_{mq}{lb3}{g}", suffix(t)?))?);
                    if mq == 2 || mq == 4 {
                        k.gq_guq_c.insert((t, mq), m.load_function(&format!("gq_moe_guq_{}_{mq}_c", suffix(t)?))?);
                        k.gq_dn_c.insert((t, mq), m.load_function(&format!("gq_moe_dn_{}_{mq}_c", suffix(t)?))?);
                    }
                }
            }
        }
        for t in [GgmlType::Q6_K, GgmlType::Q8_0] {
            // lanes 16 / 32 with R = 2; 116 / 132: the same lanes with R = 1 (cuda L-150), specialized for nt in {1, 2, 4, 8}
            for l in [16usize, 32, 116, 132] {
                for (nt, sfx) in [(1usize, "_t1"), (2, "_t2"), (4, "_t4"), (8, "")] {
                    k.gq2.insert((t, l, nt), m.load_function(&format!("gq_gemv2_{}_{l}{sfx}", suffix(t)?))?);
                }
            }
        }
        for t in TYPES {
            let s = suffix(t)?;
            k.gemv.insert(t, m.load_function(&format!("gg_gemv_{s}"))?);
            k.gu.insert(t, m.load_function(&format!("gg_moe_gu_{s}"))?);
            k.dn.insert(t, m.load_function(&format!("gg_moe_dn_{s}"))?);
            k.deq.insert(t, m.load_function(&format!("gg_deq_rows_{s}"))?);
            k.deq_f16.insert(t, m.load_function(&format!("gg_deq_f16_{s}"))?);
            k.emb.insert(t, m.load_function(&format!("gg_emb_{s}"))?);
        }
        Ok(k)
    }
}

/// A quantized (or BF16) linear on the device: `n` rows of `k` inputs in its GGUF type.
pub struct GgTensor {
    pub data: CudaSlice<u8>,
    pub ty: GgmlType,
    pub k: usize,
    pub n: usize,
    pub row_bytes: usize,
    /// The input in the converter's order: x'[i] = x[perm[i]] before the GEMV (GDN out_proj).
    pub in_perm: Option<CudaSlice<i32>>,
    /// Its inverse (SD3a: a producer writes the permuted f16 input directly).
    pub in_perm_inv: Option<CudaSlice<i32>>,
    /// G.S: run with int8 activations (BESPOKE_GQ_SKIP=substr,… keeps matching linears on the f32 path).
    pub gq: bool,
}

/// Routed experts of one layer in the store: types and byte layout of [gate rows][up rows][down rows].
#[derive(Clone, Copy, Debug)]
pub struct GgExpertLayer {
    pub ty_gu: GgmlType,
    pub ty_dn: GgmlType,
    pub gu_row_bytes: usize,
    pub dn_row_bytes: usize,
    /// Bytes of the gate (= up) block; up starts at gate_bytes, down at 2 · gate_bytes.
    pub gate_bytes: usize,
}

/// Tiled → grouped V-head index map of the converter (`_reorder_v_heads`): tiled position t holds grouped position
/// perm[t], for nv = nk · nvk heads of hd values.
pub fn v_tile_perm(nk: usize, nvk: usize, hd: usize) -> Vec<usize> {
    let mut p = vec![0; nk * nvk * hd];
    for v in 0..nvk {
        for k in 0..nk {
            for d in 0..hd {
                p[(v * nk + k) * hd + d] = (k * nvk + v) * hd + d;
            }
        }
    }
    p
}

/// Rows [base, base + perm.len()) of a row-major byte matrix put back in grouped order: new[base + perm[t]] = old[base + t].
fn untile_rows(data: &mut [u8], row_bytes: usize, base: usize, perm: &[usize]) {
    let old = data[base * row_bytes..(base + perm.len()) * row_bytes].to_vec();
    for (t, &g) in perm.iter().enumerate() {
        data[(base + g) * row_bytes..(base + g + 1) * row_bytes].copy_from_slice(&old[t * row_bytes..(t + 1) * row_bytes]);
    }
}

fn f32s(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g.info(name)?;
    let b = g.bytes(name)?;
    Ok(match t.ty {
        GgmlType::F32 => b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
        GgmlType::F16 => b.chunks_exact(2).map(|c| f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()).collect(),
        GgmlType::BF16 => b.chunks_exact(2).map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()).collect(),
        // Quantized small tensors (unsloth stores the HC / PLE matrices as Q8_0): the CPU reference dequant.
        t => {
            let mut v = vec![0f32; g.info(name)?.elements()];
            bespoke_sdk_weights::gguf_dequant::dequant(t, b, &mut v).with_context(|| name.to_owned())?;
            v
        }
    })
}

/// f32 → bf16 words; refuses values bf16 can't hold exactly unless `lossy` (all of the model's small tensors are bf16
/// originally, so a mismatch means a mapping bug).
fn to_bf16(name: &str, v: &[f32], lossy: bool) -> Result<Vec<u16>> {
    let mut out = Vec::with_capacity(v.len());
    for &x in v {
        let b = bf16::from_f32(x);
        ensure!(lossy || b.to_f32() == x, "{name}: {x} is not bf16-exact (mapping bug?)");
        out.push(b.to_bits());
    }
    Ok(out)
}

pub struct GgLoad {
    pub dense: HashMap<String, Dense>,
    pub lin: HashMap<String, GgTensor>,
    /// HF names (and EXL3 prefixes) the GGUF provides: the checkpoint's copies are not uploaded.
    pub covers: HashSet<String>,
    /// Embedding table: raw GGUF bytes in pinned, device-mapped memory (device address, type, row bytes).
    pub emb: (u64, GgmlType, usize),
}

/// Load every non-expert tensor of the main model (layers 0 .. num_hidden_layers) from the GGUF. `wtype_of(hf)`: the
/// dtype the EXL3 checkpoint stores that tensor in (0 f16, 1 bf16): the GGUF copy is stored the same way, so every
/// kernel sees what it sees on the EXL3 path (f32 → f16 rounds like exllamav3's bf16 → f16 conversion did).
pub fn load(g: &Gguf, cfg: &Config, s: &Arc<CudaStream>, wtype_of: &dyn Fn(&str) -> Option<i32>) -> Result<GgLoad> {
    let mut out = GgLoad { dense: HashMap::new(), lin: HashMap::new(), covers: HashSet::new(), emb: (0, GgmlType::F32, 0) };
    let layers: Vec<(usize, String, bool)> =
        (0..cfg.num_hidden_layers).map(|l| (l, layer_name(cfg, l), cfg.layer_types[l] == "full_attention")).collect();
    load_into(g, cfg, s, wtype_of, &layers, true, &mut out)?;
    Ok(out)
}

/// The MTP layer's non-expert tensors from unsloth's MTP GGUF (BESPOKE_GGUF_MTP; `blk.48` + `nextn.*`) into `out`: the
/// layer as a full-attention layer named mtp.layers.0, nextn.eh_proj split by input halves into fc_embedding /
/// fc_hidden (embedding half first; BESPOKE_MTP_EH_SWAP=1 swaps), enorm / hnorm / hc_head_* as the MTP norms and mixer.
/// The MTP experts stay the checkpoint's.
pub fn load_mtp(g: &Gguf, cfg: &Config, s: &Arc<CudaStream>, wtype_of: &dyn Fn(&str) -> Option<i32>, out: &mut GgLoad) -> Result<()> {
    let l = cfg.num_hidden_layers;
    load_into(g, cfg, s, wtype_of, &[(l, "mtp.layers.0".to_string(), true)], false, out)
}

fn load_into(g: &Gguf, cfg: &Config, s: &Arc<CudaStream>, wtype_of: &dyn Fn(&str) -> Option<i32>, layers: &[(usize, String, bool)],
             head: bool, out: &mut GgLoad) -> Result<()> {
    let (nk, nv, hdv, hdk) = (cfg.linear_num_key_heads, cfg.linear_num_value_heads, cfg.linear_value_head_dim, cfg.linear_key_head_dim);
    let nvk = nv / nk;
    // Dense tensor from floats (bf16, shape as the HF tensor).
    // Strict bf16-exactness (a mapping check) unless the file quantizes the small matrices (unsloth: Q8_0 HC / PLE).
    let lossy_ok = !matches!(g.info(&format!("blk.{}.hc_attn_up.weight", layers[0].0))?.ty, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16);
    // WORKPLAN Q2 (owner: the router is never rounded): every float tensor whose values are bf16-exact (after the norm
    // shift: llama.cpp stores Qwen norms as 1 + w) is stored as bf16, bit-exact — the router, shared-expert gate, GDN
    // in_proj_a / b, conv1d, dt_bias / A_log, all norm vectors. Measured 2026-11-16: all of the file's F32 tensors are.
    // Exceptions keep the checkpoint's dtype: the hyper-connection tensors (Q3) and tensors the file itself quantizes
    // (PLE key / value Q8_0). A non-exact value elsewhere is a mapping bug and fails the load.
    // BESPOKE_EXACT_FLOATS=0: the old storage (the checkpoint's dtype, f16 rounding) for A/B.
    let exact_on = std::env::var("BESPOKE_EXACT_FLOATS").as_deref() != Ok("0");
    // WORKPLAN Q3: the HC down / up projections run from the file's own Q8_0 bytes as wtype 3 (int8 rows, then one f16
    // scale per 32 weights — Q8_0's numbers exactly, re-laid out), their norm and inject exact bf16 (as Q2).
    // BESPOKE_GG_HC_Q8=0: the old 16-bit dequantized copies.
    let hc_q8 = exact_on && std::env::var("BESPOKE_GG_HC_Q8").as_deref() != Ok("0")
        && g.info(&format!("blk.{}.hc_attn_up.weight", layers[0].0))?.ty == GgmlType::Q8_0;
    let mut dense_f = |out: &mut GgLoad, hf: &str, v: Vec<f32>, shape: Vec<usize>, shift: f32| -> Result<()> {
        let v: Vec<f32> = v.iter().map(|x| x - shift).collect();
        let keep = (hf.contains("hyper_connection") && !hc_q8) || hf.ends_with(".ple.key_proj.weight") || hf.ends_with(".ple.value_proj.weight");
        let wt = if exact_on && !keep { 1 } else { wtype_of(hf).unwrap_or(1) };
        // Values from a quantized GGUF tensor needn't be bf16-exact: round (lossy) in that case.
        let w = if wt == 0 { v.iter().map(|&x| f16::from_f32(x).to_bits()).collect() } else { to_bf16(hf, &v, lossy_ok && (keep || !exact_on))? };
        ensure!(w.len() == shape.iter().product::<usize>(), "{hf}: {} values for shape {shape:?}", w.len());
        out.dense.insert(hf.to_owned(), Dense { data: s.clone_htod(&w)?, wtype: wt, shape });
        out.covers.insert(hf.to_owned());
        Ok(())
    };
    // Q3: a Q8_0 matrix [out, in] as wtype 3; falls back to dense_f when the file's tensor isn't Q8_0.
    let hc_mat = |out: &mut GgLoad, dense_f: &mut dyn FnMut(&mut GgLoad, &str, Vec<f32>, Vec<usize>, f32) -> Result<()>, hf: &str, gn: &str,
                  shape: Vec<usize>| -> Result<()> {
        let t = g.info(gn)?;
        if !hc_q8 || t.ty != GgmlType::Q8_0 {
            return dense_f(out, hf, f32s(g, gn)?, shape, 0.0);
        }
        let (o, i) = (shape[0], shape[1]);
        ensure!(t.elements() == o * i && i % 32 == 0, "{gn}: {} values for shape {shape:?}", t.elements());
        let b = g.bytes(gn)?;
        let ng = o * i / 32;
        ensure!(b.len() == ng * 34, "{gn}: {} bytes, expected {}", b.len(), ng * 34);
        let mut bytes = vec![0u8; o * i + ng * 2];
        for k in 0..ng {
            let blk = &b[k * 34..(k + 1) * 34];
            bytes[o * i + k * 2..o * i + k * 2 + 2].copy_from_slice(&blk[..2]);
            bytes[k * 32..(k + 1) * 32].copy_from_slice(&blk[2..]);
        }
        let words: Vec<u16> = bytes.chunks(2).map(|c| u16::from_le_bytes([c[0], *c.get(1).unwrap_or(&0)])).collect();
        out.dense.insert(hf.to_owned(), Dense { data: s.clone_htod(&words)?, wtype: 3, shape });
        out.covers.insert(hf.to_owned());
        Ok(())
    };
    // Quantized / BF16 linear (rows optionally un-tiled).
    let lin = |out: &mut GgLoad, hf: &str, gn: &str, untile: Option<(usize, &[usize])>, in_perm: Option<&[usize]>| -> Result<()> {
        let t = g.info(gn)?.clone();
        ensure!(t.dims.len() == 2, "{gn}: dims {:?}", t.dims);
        suffix(t.ty).with_context(|| gn.to_owned())?;
        let mut data = g.bytes(gn)?.to_vec();
        if let Some((base, p)) = untile {
            untile_rows(&mut data, t.row_bytes(), base, p);
        }
        let (in_perm, in_perm_inv) = match in_perm {
            Some(p) => {
                let mut inv = vec![0i32; p.len()];
                for (i, &x) in p.iter().enumerate() {
                    inv[x] = i as i32;
                }
                (Some(s.clone_htod(&p.iter().map(|&x| x as i32).collect::<Vec<i32>>())?), Some(s.clone_htod(&inv)?))
            }
            None => (None, None),
        };
        out.lin.insert(hf.to_owned(), GgTensor { data: s.clone_htod(&data)?, ty: t.ty, k: t.dims[0], n: t.dims[1], row_bytes: t.row_bytes(), in_perm, in_perm_inv, gq: gq_allowed(hf) });
        out.covers.insert(format!("{hf}.trellis"));
        out.covers.insert(hf.to_owned());
        Ok(())
    };
    let pv = v_tile_perm(nk, nvk, hdv);
    let p1 = v_tile_perm(nk, nvk, 1);
    let hc_names = [("attn_hyper_connection", "hc_attn"), ("mlp_hyper_connection", "hc_ffn")];
    for (l, hl, full) in layers {
        let (l, full) = (*l, *full);
        let b = format!("blk.{l}");
        let hl = hl.clone();
        for (hf, gg) in hc_names {
            let h = format!("{hl}.{hf}");
            let n = cfg.hidden_size * cfg.hc_count;
            dense_f(out, &format!("{h}.hc_norm.weight"), f32s(g, &format!("{b}.{gg}_norm.weight"))?, vec![n], 1.0)?;
            hc_mat(out, &mut dense_f, &format!("{h}.input_mix_weight_down.weight"), &format!("{b}.{gg}_down.weight"), vec![cfg.hc_lowrank, n])?;
            hc_mat(out, &mut dense_f, &format!("{h}.input_mix_weight_up.weight"), &format!("{b}.{gg}_up.weight"), vec![n, cfg.hc_lowrank])?;
            let inj = f32s(g, &format!("{b}.{gg}_inject.weight"))?;
            dense_f(out, &format!("{h}.block_inject_weight.weight"), inj, vec![cfg.hc_count, n], 0.0)?;
        }
        // MoE router, shared expert.
        let m = format!("{hl}.mlp");
        dense_f(out, &format!("{m}.gate.weight"), f32s(g, &format!("{b}.ffn_gate_inp.weight"))?, vec![cfg.num_experts, cfg.hidden_size], 0.0)?;
        dense_f(out, &format!("{m}.shared_expert_gate.weight"), f32s(g, &format!("{b}.ffn_gate_inp_shexp.weight"))?, vec![1, cfg.hidden_size], 0.0)?;
        // (the MTP layer's shared expert runs with its routed experts through the checkpoint's EXL3 descriptors, unless
        // they come from the MTP GGUF too: mtp_gguf_experts)
        if l < cfg.num_hidden_layers || mtp_gguf_experts() {
            lin(out, &format!("{m}.shared_expert.gate_proj"), &format!("{b}.ffn_gate_shexp.weight"), None, None)?;
            lin(out, &format!("{m}.shared_expert.up_proj"), &format!("{b}.ffn_up_shexp.weight"), None, None)?;
            lin(out, &format!("{m}.shared_expert.down_proj"), &format!("{b}.ffn_down_shexp.weight"), None, None)?;
        }
        if full {
            let a = format!("{hl}.self_attn");
            for (hf, gg) in [("q_proj", "attn_q"), ("k_proj", "attn_k"), ("v_proj", "attn_v"), ("o_proj", "attn_output")] {
                lin(out, &format!("{a}.{hf}"), &format!("{b}.{gg}.weight"), None, None)?;
            }
            dense_f(out, &format!("{a}.q_norm.weight"), f32s(g, &format!("{b}.attn_q_norm.weight"))?, vec![cfg.head_dim], 1.0)?;
            dense_f(out, &format!("{a}.k_norm.weight"), f32s(g, &format!("{b}.attn_k_norm.weight"))?, vec![cfg.head_dim], 1.0)?;
            let ihd = cfg.indexer_head_dim;
            dense_f(out, &format!("{a}.indexer.q_layernorm.weight"), f32s(g, &format!("{b}.indexer.q_norm.weight"))?, vec![ihd], 1.0)?;
            dense_f(out, &format!("{a}.indexer.k_layernorm.weight"), f32s(g, &format!("{b}.indexer.k_norm.weight"))?, vec![ihd], 1.0)?;
            // index_qk_proj = [q rows; k rows] (the converter split it).
            let (qi, ki) = (g.info(&format!("{b}.indexer.q_proj.weight"))?.clone(), g.info(&format!("{b}.indexer.k_proj.weight"))?.clone());
            ensure!(qi.ty == GgmlType::BF16 && ki.ty == GgmlType::BF16 && qi.dims[0] == ki.dims[0], "{b}.indexer projections: {:?} / {:?}", qi.ty, ki.ty);
            let mut data = g.bytes(&qi.name)?.to_vec();
            data.extend_from_slice(g.bytes(&ki.name)?);
            let hf = format!("{a}.indexer.index_qk_proj");
            out.lin.insert(hf.clone(), GgTensor { data: s.clone_htod(&data)?, ty: GgmlType::BF16, k: qi.dims[0], n: qi.dims[1] + ki.dims[1], row_bytes: qi.row_bytes(), in_perm: None, in_perm_inv: None, gq: gq_allowed(&hf) });
            out.covers.insert(format!("{hf}.trellis"));
        } else {
            let a = format!("{hl}.linear_attn");
            let (qd, kd) = (nk * hdk, nk * hdk);
            lin(out, &format!("{a}.in_proj_qkv"), &format!("{b}.attn_qkv.weight"), Some((qd + kd, &pv)), None)?;
            lin(out, &format!("{a}.in_proj_z"), &format!("{b}.attn_gate.weight"), Some((0, &pv)), None)?;
            lin(out, &format!("{a}.out_proj"), &format!("{b}.ssm_out.weight"), None, Some(&pv))?;
            let untile_f = |v: Vec<f32>, per: usize, base: usize, p: &[usize]| -> Vec<f32> {
                let mut o = v.clone();
                for (t, &gi) in p.iter().enumerate() {
                    o[(base + gi) * per..(base + gi + 1) * per].copy_from_slice(&v[(base + t) * per..(base + t + 1) * per]);
                }
                o
            };
            let al = untile_f(f32s(g, &format!("{b}.ssm_alpha.weight"))?, cfg.hidden_size, 0, &p1);
            dense_f(out, &format!("{a}.in_proj_a.weight"), al, vec![nv, cfg.hidden_size], 0.0)?;
            let be = untile_f(f32s(g, &format!("{b}.ssm_beta.weight"))?, cfg.hidden_size, 0, &p1);
            dense_f(out, &format!("{a}.in_proj_b.weight"), be, vec![nv, cfg.hidden_size], 0.0)?;
            // ssm_a = −exp(A_log) in f32: back to A_log (bf16 originally; checked exact after rounding).
            let sa = untile_f(f32s(g, &format!("{b}.ssm_a"))?, 1, 0, &p1);
            let alog: Vec<f32> = sa.iter().map(|&x| bf16::from_f32((-x).ln()).to_f32()).collect();
            dense_f(out, &format!("{a}.A_log"), alog, vec![nv], 0.0)?;
            let dt = untile_f(f32s(g, &format!("{b}.ssm_dt.bias"))?, 1, 0, &p1);
            dense_f(out, &format!("{a}.dt_bias"), dt, vec![nv], 0.0)?;
            let cv = untile_f(f32s(g, &format!("{b}.ssm_conv1d.weight"))?, cfg.linear_conv_kernel_dim, 2 * nk * hdk, &pv);
            let ch = 2 * nk * hdk + nv * hdv;
            dense_f(out, &format!("{a}.conv1d.weight"), cv, vec![ch, 1, cfg.linear_conv_kernel_dim], 0.0)?;
            dense_f(out, &format!("{a}.norm.weight"), f32s(g, &format!("{b}.ssm_norm.weight"))?, vec![hdv], 0.0)?;
        }
        if g.tensors.contains_key(&format!("{b}.nextn.eh_proj.weight")) {
            let h = cfg.hidden_size;
            let n = h * cfg.hc_count;
            dense_f(out, "mtp.pre_fc_norm_embedding.weight", f32s(g, &format!("{b}.nextn.enorm.weight"))?, vec![h], 1.0)?;
            dense_f(out, "mtp.pre_fc_norm_hidden.weight", f32s(g, &format!("{b}.nextn.hnorm.weight"))?, vec![n], 1.0)?;
            let mx = "mtp.hyper_connection_mixer";
            dense_f(out, &format!("{mx}.hc_norm.weight"), f32s(g, &format!("{b}.nextn.hc_head_norm.weight"))?, vec![n], 1.0)?;
            hc_mat(out, &mut dense_f, &format!("{mx}.input_mix_weight_down.weight"), &format!("{b}.nextn.hc_head_down.weight"), vec![cfg.hc_lowrank, n])?;
            hc_mat(out, &mut dense_f, &format!("{mx}.input_mix_weight_up.weight"), &format!("{b}.nextn.hc_head_up.weight"), vec![n, cfg.hc_lowrank])?;
            let t = g.info(&format!("{b}.nextn.eh_proj.weight"))?.clone();
            ensure!(t.dims == vec![2 * h, h], "nextn.eh_proj dims {:?}", t.dims);
            let (be, bb) = t.ty.block();
            let half = h / be * bb;
            let data = g.bytes(&t.name)?;
            let swap = std::env::var("BESPOKE_MTP_EH_SWAP").as_deref() == Ok("1");
            for (i, hf) in ["mtp.fc_embedding", "mtp.fc_hidden"].iter().enumerate() {
                let part = if swap { 1 - i } else { i };
                let mut v = Vec::with_capacity(h * half);
                for r in 0..h {
                    v.extend_from_slice(&data[r * 2 * half + part * half..r * 2 * half + (part + 1) * half]);
                }
                out.lin.insert(hf.to_string(), GgTensor { data: s.clone_htod(&v)?, ty: t.ty, k: h, n: h, row_bytes: half, in_perm: None, in_perm_inv: None, gq: gq_allowed(hf) });
                out.covers.insert(format!("{hf}.trellis"));
                out.covers.insert(hf.to_string());
            }
        }
        if (l < cfg.num_hidden_layers && cfg.ple_layer_ids.contains(&(l + 1))) || g.tensors.contains_key(&format!("{b}.ple_key.weight")) {
            let p = format!("{hl}.ple");
            let n = cfg.hidden_size * cfg.hc_count;
            dense_f(out, &format!("{p}.key_proj.weight"), f32s(g, &format!("{b}.ple_key.weight"))?, vec![n, cfg.hidden_size], 0.0)?;
            dense_f(out, &format!("{p}.value_proj.weight"), f32s(g, &format!("{b}.ple_value.weight"))?, vec![cfg.hidden_size, cfg.hidden_size], 0.0)?;
            dense_f(out, &format!("{p}.conv1d.weight"), f32s(g, &format!("{b}.ple_conv1d.weight"))?, vec![n, 1, cfg.ple_conv_kernel_size], 0.0)?;
            for nm in ["norm_key", "norm_query", "norm_conv"] {
                dense_f(out, &format!("{p}.{nm}.weight"), f32s(g, &format!("{b}.ple_{nm}.weight"))?, vec![n], 1.0)?;
            }
        }
    }
    if !head {
        return Ok(());
    }
    // Final mixer, head, embeddings.
    let n = cfg.hidden_size * cfg.hc_count;
    let mx = format!("{P}.hyper_connection_mixer");
    dense_f(out, &format!("{mx}.hc_norm.weight"), f32s(g, "output_hc_norm.weight")?, vec![n], 1.0)?;
    hc_mat(out, &mut dense_f, &format!("{mx}.input_mix_weight_down.weight"), "output_hc_down.weight", vec![cfg.hc_lowrank, n])?;
    hc_mat(out, &mut dense_f, &format!("{mx}.input_mix_weight_up.weight"), "output_hc_up.weight", vec![n, cfg.hc_lowrank])?;
    lin(out, "lm_head", "output.weight", None, None)?;
    let te = g.info("token_embd.weight")?.clone();
    suffix(te.ty)?;
    let bytes = g.bytes("token_embd.weight")?;
    let mut p: *mut std::ffi::c_void = std::ptr::null_mut();
    let r = unsafe { cudarc::driver::sys::cuMemHostAlloc(&mut p, bytes.len(), 0x01 | 0x02) };
    ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "GGUF embedding pin: {r:?}");
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), p as *mut u8, bytes.len()) };
    let mut d: cudarc::driver::sys::CUdeviceptr = 0;
    let r = unsafe { cudarc::driver::sys::cuMemHostGetDevicePointer_v2(&mut d, p, 0) };
    ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "GGUF embedding map: {r:?}");
    out.emb = (d, te.ty, te.row_bytes());
    out.covers.insert(format!("{P}.embed_tokens.weight"));
    Ok(())
}

/// The routed experts of layer `l`: types and layout, checked against the config.
pub fn expert_layer(g: &Gguf, cfg: &Config, l: usize) -> Result<GgExpertLayer> {
    let b = format!("blk.{l}");
    let (gt, ut, dt) = (g.info(&format!("{b}.ffn_gate_exps.weight"))?, g.info(&format!("{b}.ffn_up_exps.weight"))?, g.info(&format!("{b}.ffn_down_exps.weight"))?);
    ensure!(gt.ty == ut.ty, "{b}: gate {:?} vs up {:?}", gt.ty, ut.ty);
    ensure!(gt.dims == vec![cfg.hidden_size, cfg.moe_intermediate_size, cfg.num_experts], "{b}.ffn_gate_exps dims {:?}", gt.dims);
    ensure!(dt.dims == vec![cfg.moe_intermediate_size, cfg.hidden_size, cfg.num_experts], "{b}.ffn_down_exps dims {:?}", dt.dims);
    suffix(gt.ty)?;
    suffix(dt.ty)?;
    Ok(GgExpertLayer {
        ty_gu: gt.ty,
        ty_dn: dt.ty,
        gu_row_bytes: gt.row_bytes(),
        dn_row_bytes: dt.row_bytes(),
        gate_bytes: gt.row_bytes() * cfg.moe_intermediate_size,
    })
}

/// Expert e of layer l: gate, up and down bytes (each `out` rows, contiguous).
pub fn expert_parts<'g>(g: &'g Gguf, l: usize, e: usize) -> Result<[&'g [u8]; 3]> {
    let b = format!("blk.{l}");
    Ok([
        g.expert_bytes(&format!("{b}.ffn_gate_exps.weight"), e)?,
        g.expert_bytes(&format!("{b}.ffn_up_exps.weight"), e)?,
        g.expert_bytes(&format!("{b}.ffn_down_exps.weight"), e)?,
    ])
}

pub fn missing(what: &str) -> anyhow::Error {
    anyhow!("GGUF: {what}")
}
