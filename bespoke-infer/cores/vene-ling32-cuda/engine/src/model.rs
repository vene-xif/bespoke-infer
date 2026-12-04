//! Ling-3.2-air on one GPU (bespoke-infer/cores/vene-ling32-cuda/plans/ling32-core.md P2): dense weights in VRAM, routed experts in a pinned host store
//! read in place (zero-copy) unless a VRAM slot holds them, KDA states and MLA latent caches, and the forward pass over
//! windows of up to W tokens at consecutive positions. P2 is the correctness path: float activations through the shared
//! K-quant GEMVs (gg_gemv_*), the prompt through the same windows.

use crate::cpu_tier::{CpuTier, LayerMeta, DONE_WORD};
use crate::dev::{Dev, Pinned, A};
use anyhow::{bail, ensure, Context, Result};
use bespoke_sdk_weights::gguf::{GgmlType, Gguf};
use rayon::prelude::*;
use std::path::PathBuf;

/// The widest window (the shared GEMVs and expert kernels take up to 8 rows).
pub const W: usize = 8;
const LAT_ROW: usize = 672; // q8 latent row: 512 int8 + 16 f16 scales + 64 f16 rope
/// ling_fa's dynamic shared memory: Q and K tiles 64 x 200 halves, V 64 x 136
const LFA_SMEM: usize = (2 * 64 * 200 + 64 * 136) * 2;
/// ling_fa2's: two stages of K (64 x 200) + V (64 x 136) halves
const LFA2_SMEM: usize = 2 * (64 * 200 + 64 * 136) * 2;
/// gg_hgemm2's: 3 stages of (128 + 256) x 40 halves
const HG2_SMEM: usize = 3 * (128 + 256) * 40 * 2;
/// lg_gemm2_q4_k's: sA + sB (2 x 128 x 40 halves each) + raw (2 x 128 x 144 bytes)
const LG2_SMEM: usize = 2 * 128 * 40 * 2 * 2 + 2 * 128 * 144;

#[derive(Clone, Copy, Debug)]
pub struct Mat {
    pub w: u64,
    pub ty: GgmlType,
    pub k: usize,
    pub n: usize,
    pub row_bytes: usize,
}

fn suffix(ty: GgmlType) -> Result<&'static str> {
    Ok(match ty {
        GgmlType::Q4_K => "q4_k",
        GgmlType::Q6_K => "q6_k",
        GgmlType::Q8_0 => "q8_0",
        GgmlType::BF16 => "bf16",
        t => bail!("no Ling kernels for {t:?}"),
    })
}

/// Geometry and constants from the GGUF's `ling32.config_json` (inclusionAI's config.json).
#[derive(Clone, Debug)]
pub struct Geo {
    pub n_layer: usize,
    pub hidden: usize,
    pub vocab: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub group: usize,
    pub dense_ff: usize,
    pub first_dense: usize,
    pub n_exp: usize,
    pub n_used: usize,
    pub expert_ff: usize,
    pub n_group: usize,
    pub topk_group: usize,
    pub route_scale: f32,
    pub eps: f32,
    pub rope_base: f32,
    pub exp_lim: Vec<f32>,
    pub sh_lim: Vec<f32>,
}

impl Geo {
    fn from_gguf(gg: &Gguf) -> Result<Geo> {
        let s = gg.meta.get("ling32.config_json").and_then(|m| m.as_str()).context("GGUF has no ling32.config_json")?;
        let v: serde_json::Value = serde_json::from_str(s)?;
        let t = &v["text_config"];
        let u = |k: &str| t[k].as_u64().with_context(|| format!("config text_config.{k}")).map(|x| x as usize);
        let f = |k: &str| t[k].as_f64().with_context(|| format!("config text_config.{k}")).map(|x| x as f32);
        let n_layer = u("num_hidden_layers")?;
        let lims = |k: &str| -> Vec<f32> {
            (0..n_layer).map(|i| t[k].get(i).and_then(|x| x.as_f64()).unwrap_or(0.0) as f32).collect()
        };
        let g = Geo {
            n_layer,
            hidden: u("hidden_size")?,
            vocab: u("vocab_size")?,
            heads: u("num_attention_heads")?,
            head_dim: u("head_dim")?,
            group: u("layer_group_size")?,
            dense_ff: u("intermediate_size")?,
            first_dense: u("first_k_dense_replace")?,
            n_exp: u("num_experts")?,
            n_used: u("num_experts_per_tok")?,
            expert_ff: u("moe_intermediate_size")?,
            n_group: u("n_group")?,
            topk_group: u("topk_group")?,
            route_scale: f("routed_scaling_factor")?,
            eps: f("rms_norm_eps")?,
            rope_base: f("rope_theta")?,
            exp_lim: lims("expert_swiglu_limit_list"),
            sh_lim: lims("share_expert_swiglu_limit_list"),
        };
        ensure!(g.heads * g.head_dim == 4096 && g.head_dim == 128, "KDA geometry {} x {}", g.heads, g.head_dim);
        ensure!(g.n_exp == 512 && g.n_used <= 8, "experts {} top-{}", g.n_exp, g.n_used);
        ensure!(t["kv_lora_rank"].as_u64() == Some(512) && t["qk_rope_head_dim"].as_u64() == Some(64), "MLA geometry");
        Ok(g)
    }
    /// MLA on every `group`-th layer (5, 11, …, 41), KDA elsewhere (inclusionAI's attention_layer_type).
    pub fn is_mla(&self, i: usize) -> bool {
        (i + 1) % self.group == 0 || i >= self.n_layer / self.group * self.group
    }
}

pub(crate) struct Kda {
    q: Mat,
    k: Mat,
    v: Mat,
    f: Mat,
    g: Mat,
    b: Mat,
    o: Mat,
    conv: [u64; 3],
    a_log: u64,
    dt_bias: u64,
    o_norm: u64,
    /// state [heads][128][128] f32, conv tails [3 (q, k, v)][3][4096] f32
    state: u64,
    tails: u64,
}

pub(crate) struct Mla {
    /// kv_b as stored (the prompt path decompresses key blocks with it)
    kv_b: Mat,
    q: Mat,
    kv_a: Mat,
    kv_norm: u64,
    gate: Mat,
    dense: Mat,
    wk: u64,
    wv: u64,
    cache: u64,
}

pub(crate) struct Moe {
    router: u64,
    bias: u64,
    sh_g: Mat,
    sh_u: Mat,
    sh_d: Mat,
    tg: GgmlType,
    td: GgmlType,
    g_row: usize,
    d_row: usize,
    gate_bytes: usize,
    down_off: usize,
    blob: usize,
    host: u64,
    /// slot[e] >= 0: expert e's blob in VRAM slot s; -1: read from the host store in place
    slot: u64,
    /// VRAM slots (n_res blobs) of the resident experts
    vram: u64,
    n_res: usize,
    /// host offset of this layer's blobs in the store (bytes)
    store_off: usize,
    /// the adaptive cache (Hy4's hy_plan2): owner[slot], score[expert] (decayed routing frequency), stamp[slot]
    owner: u64,
    score: u64,
    stamp: u64,
}

pub(crate) enum Ffn {
    Dense { g: Mat, u: Mat, d: Mat },
    Moe(Moe),
}

pub(crate) enum Attn {
    Kda(Kda),
    Mla(Mla),
}

pub(crate) struct Layer {
    attn_norm: u64,
    ffn_norm: u64,
    attn: Attn,
    ffn: Ffn,
    exp_lim: f32,
    sh_lim: f32,
}

#[derive(Clone, Copy)]
struct Scratch {
    x: u64,
    xn: u64,
    ids: u64,
    pos: u64,
    lo: u64,
    nk: u64,
    sinks: u64,
    // KDA
    q: u64,
    k: u64,
    v: u64,
    f: u64,
    g: u64,
    qc: u64,
    kc: u64,
    vc: u64,
    bl: u64,
    beta: u64,
    o: u64,
    on: u64,
    ao: u64,
    // MLA
    mq: u64,
    kv: u64,
    gl: u64,
    qcat: u64,
    lat: u64,
    ws: u64,
    mo: u64,
    // FFN
    fg: u64,
    fu: u64,
    fh: u64,
    y: u64,
    rl: u64,
    rid: u64,
    rw: u64,
    ue: u64,
    uq: u64,
    un: u64,
    addr: u64,
    nu: u64,
    hbuf: u64,
    yd: u64,
    logits: u64,
    // int8 activations (gq): xq [W][K/4] + xd [W][K/32] for the current input, hq / hd for the experts' hidden rows
    xq: u64,
    xd: u64,
    hq: u64,
    hd: u64,
}

pub struct Options {
    pub gguf: PathBuf,
    pub max_ctx: usize,
    /// routing counts (u32 [layers][experts], e.g. the quant kit's routes from a calibration set): the most routed
    /// experts are copied into VRAM
    pub profile: Option<PathBuf>,
    /// VRAM left free after placing the resident experts (bytes)
    pub reserve: usize,
}

/// The prompt path's buffers (plan P3.2): chunks of up to `c` tokens run layer by layer through f16 tensor-core GEMMs.
struct Pf {
    c: usize,
    x: u64,
    xn: u64,
    y: u64,
    xh: u64,
    q: u64,
    k: u64,
    v: u64,
    f: u64,
    g: u64,
    bl: u64,
    beta: u64,
    mq: u64,
    kv: u64,
    gl: u64,
    mo: u64,
    fg: u64,
    fu: u64,
    rl: u64,
    rid: u64,
    rw: u64,
    cnt: u64,
    off: u64,
    cur: u64,
    slot: u64,
    tok: u64,
    gu: u64,
    hh: u64,
    yd: u64,
    pos: u64,
    nk: u64,
    work: u64,
    work_dn: u64,
    max_items: usize,
    /// the expert staging ring: `ring` group slots of `group` blobs (max blob each), filled by DMA on the copy stream in
    /// a fixed order (every non-resident expert of every MoE layer), up to the whole ring ahead of the compute stream
    stage: u64,
    group: usize,
    ring: usize,
    stage_blob: usize,
    copy: cudarc::driver::sys::CUstream,
    /// per ring slot: copied (copy stream → compute), freed (compute → copy stream)
    ev_copied: Vec<cudarc::driver::sys::CUevent>,
    ev_freed: Vec<cudarc::driver::sys::CUevent>,
    /// MLA prompt attention: key blocks of `kb` keys decompressed from the latent cache
    kb: usize,
    lat16: u64,
    rope16: u64,
    kvf: u64,
    kv16: u64,
    /// f16 copy of the current dense weight matrix (gg_hgemm2 path, LING_PF_HG=0: lg_dense)
    wh: u64,
    hg: bool,
}

/// The adaptive expert cache's shared state (LING_ADAPT=0: the static resident set, misses read in place).
struct Adapt {
    decay: f32,
    /// the window counter slots are stamped with
    win: u64,
    stage: u64,
    n_stage: usize,
    jobs: u64,
    njobs: u64,
    /// hy_plan2 counters (u32): picks, uniques, missed uniques, missed picks, CPU uniques, skipped picks
    pst: u64,
    /// the CPU tier (LING_CPU=0: off): PCIe takes floor(misses · pcie_milli / 1000), the CPU the rest (at most cpu_cap)
    cpu: Option<CpuTier>,
    cpu_n: u64,
    pcie_milli: i32,
    cpu_cap: i32,
}

pub struct Model {
    /// the prompt path (LING_PF=0: prompts through the token windows); prompts of at least pf_min tokens take it
    pf: Option<Pf>,
    pub pf_min: usize,
    /// int8-activation GEMVs (LING_GQ=0: the float path)
    pub gq: bool,
    adapt: Option<Adapt>,
    pub dev: Dev,
    pub g: Geo,
    layers: Vec<Layer>,
    s: Scratch,
    out: Mat,
    out_norm: u64,
    embd: Pinned,
    _store: Pinned,
    /// the expert store's host address (pinned)
    store_ptr: *const u8,
    pub max_ctx: usize,
    /// positions filled so far
    pub n_past: usize,
    /// the sequence so far (n_past tokens)
    pub tokens: Vec<u32>,
    /// state checkpoints of the current sequence: (position, VRAM copy of every KDA layer's state + conv tails); the
    /// MLA latent cache needs no copy (rows past the position are rewritten). At most MAX_SNAPS, buffers reused.
    snaps: Vec<(usize, u64)>,
    snap_pool: Vec<u64>,
    snap_alloc: usize,
    ws_chunks: usize,
}

/// Copy the most routed experts (by the profile's counts, ranked over all layers) into VRAM until all but `reserve`
/// bytes are used; set each layer's slot table.
fn place_resident(dev: &Dev, g: &Geo, layers: &mut [Layer], store: &Pinned, profile: &std::path::Path, reserve: usize) -> Result<()> {
    let raw = std::fs::read(profile).with_context(|| format!("reading {}", profile.display()))?;
    let counts: Vec<u32> = raw.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    ensure!(counts.len() >= g.n_layer * g.n_exp, "profile {}: {} counts, want {} x {}", profile.display(), counts.len(), g.n_layer, g.n_exp);
    let (free, _) = dev.mem_info()?;
    let budget = free.saturating_sub(reserve);
    let mut cand: Vec<(u32, usize, usize)> = vec![];
    for (i, l) in layers.iter().enumerate() {
        if matches!(l.ffn, Ffn::Moe(_)) {
            for e in 0..g.n_exp {
                cand.push((counts[i * g.n_exp + e], i, e));
            }
        }
    }
    cand.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    let mut chosen: Vec<Vec<usize>> = vec![vec![]; layers.len()];
    let mut used = 0usize;
    for &(_, i, e) in &cand {
        let Ffn::Moe(m) = &layers[i].ffn else { unreachable!() };
        if used + m.blob > budget {
            continue;
        }
        used += m.blob;
        chosen[i].push(e);
    }
    let mut n_all = 0;
    for (i, l) in layers.iter_mut().enumerate() {
        let Ffn::Moe(m) = &mut l.ffn else { continue };
        let es = &chosen[i];
        if es.is_empty() {
            continue;
        }
        m.vram = dev.alloc(es.len() * m.blob)?;
        m.n_res = es.len();
        let mut slot = vec![-1i32; g.n_exp];
        for (s, &e) in es.iter().enumerate() {
            slot[e] = s as i32;
            dev.htod_pinned(m.vram + (s * m.blob) as u64, unsafe { store.ptr.add(m.store_off + e * m.blob) }, m.blob)?;
        }
        dev.htod(m.slot, &slot)?;
        n_all += es.len();
    }
    dev.sync()?;
    eprintln!("resident experts: {n_all} of {} ({:.1} %), {:.2} GB VRAM", cand.len(), 100.0 * n_all as f64 / cand.len() as f64, used as f64 / 1e9);
    Ok(())
}

/// The adaptive cache's per-layer state: owners from the resident set, scores warm-started from the profile (a total of
/// 50 per layer, as Hy4), stamps zero.
fn init_adapt(dev: &Dev, g: &Geo, layers: &mut [Layer], profile: Option<&std::path::Path>) -> Result<()> {
    let counts: Option<Vec<u32>> = match profile {
        Some(p) => Some(std::fs::read(p)?.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()),
        None => None,
    };
    for (i, l) in layers.iter_mut().enumerate() {
        let Ffn::Moe(m) = &mut l.ffn else { continue };
        let slot: Vec<i32> = dev.dtoh(m.slot, g.n_exp)?;
        let mut owner = vec![-1i32; m.n_res.max(1)];
        for (e, &s) in slot.iter().enumerate() {
            if s >= 0 {
                owner[s as usize] = e as i32;
            }
        }
        let mut sc = vec![0f32; g.n_exp];
        if let Some(c) = &counts {
            let c = &c[i * g.n_exp..(i + 1) * g.n_exp];
            let tot: f64 = c.iter().map(|&v| v as f64).sum::<f64>().max(1.0);
            for e in 0..g.n_exp {
                sc[e] = (c[e] as f64 / tot * 50.0) as f32;
            }
        }
        m.owner = dev.alloc(owner.len() * 4)?;
        dev.htod(m.owner, &owner)?;
        m.score = dev.alloc(g.n_exp * 4)?;
        dev.htod(m.score, &sc)?;
        m.stamp = dev.alloc_zeroed(m.n_res.max(1) * 4)?;
    }
    dev.sync()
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

impl Model {
    pub fn load(o: &Options) -> Result<Model> {
        let t0 = std::time::Instant::now();
        let gg = Gguf::open(std::slice::from_ref(&o.gguf))?;
        ensure!(gg.arch() == Some("ling32"), "not a ling32 GGUF: {:?}", gg.arch());
        if let Some(gate) = gg.meta.get("ling32.kda_gate").and_then(|m| m.as_str()) {
            ensure!(gate == "softplus", "GGUF KDA gate {gate}: this core implements the softplus gate (plan D7)");
        }
        let g = Geo::from_gguf(&gg)?;
        let dev = Dev::new(0)?;
        let (h, d) = (g.hidden, g.heads * g.head_dim);
        let pfx = |i: usize| format!("model.layers.{i}.");

        // the routed-expert store: one pinned region, per layer E blobs [gate | up | down]
        let mut plan = vec![];
        let mut total = 0usize;
        for i in g.first_dense..g.n_layer {
            let p = pfx(i);
            let tg = gg.info(&format!("{p}mlp.experts.gate_proj.weight"))?;
            let tu = gg.info(&format!("{p}mlp.experts.up_proj.weight"))?;
            let td = gg.info(&format!("{p}mlp.experts.down_proj.weight"))?;
            ensure!(tg.ty == tu.ty, "layer {i}: gate {:?} / up {:?}", tg.ty, tu.ty);
            ensure!(tg.dims == vec![h, g.expert_ff, g.n_exp] && td.dims == vec![g.expert_ff, h, g.n_exp], "layer {i}: expert dims");
            let gate_bytes = tg.row_bytes() * g.expert_ff;
            let blob = 2 * gate_bytes + td.row_bytes() * h;
            plan.push((i, total, blob, gate_bytes, tg.ty, td.ty, tg.row_bytes(), td.row_bytes()));
            total += blob * g.n_exp;
        }
        eprintln!("expert store: {:.2} GB pinned", total as f64 / 1e9);
        let store = Pinned::new(total)?;
        {
            let base = store.ptr as usize;
            plan.par_iter().try_for_each(|&(i, off, blob, gate_bytes, ..)| -> Result<()> {
                let p = pfx(i);
                for e in 0..g.n_exp {
                    let dst = unsafe { std::slice::from_raw_parts_mut((base + off + e * blob) as *mut u8, blob) };
                    dst[..gate_bytes].copy_from_slice(gg.expert_bytes(&format!("{p}mlp.experts.gate_proj.weight"), e)?);
                    dst[gate_bytes..2 * gate_bytes].copy_from_slice(gg.expert_bytes(&format!("{p}mlp.experts.up_proj.weight"), e)?);
                    dst[2 * gate_bytes..].copy_from_slice(gg.expert_bytes(&format!("{p}mlp.experts.down_proj.weight"), e)?);
                }
                Ok(())
            })?;
        }
        eprintln!("experts loaded in {:.1} s", t0.elapsed().as_secs_f64());

        // the embedding: BF16 rows, pinned and device-mapped (a row lookup reads one row over PCIe)
        let et = gg.info("model.word_embeddings.weight")?;
        ensure!(et.ty == GgmlType::BF16 && et.dims == vec![h, g.vocab], "embedding {:?} {:?}", et.ty, et.dims);
        let embd = Pinned::new(et.nbytes)?;
        embd.slice_mut()[..et.nbytes].copy_from_slice(gg.bytes("model.word_embeddings.weight")?);

        let mut layers = Vec::with_capacity(g.n_layer);
        let mut store_iter = plan.iter();
        for i in 0..g.n_layer {
            let p = pfx(i);
            let attn = if g.is_mla(i) {
                // kv_b dequantized to f32 and split per head into key / value matrices
                let kvb = mat(&dev, &gg, &format!("{p}attention.kv_b_proj.weight"), 512, g.heads * 256)?;
                let tmp = dev.alloc(g.heads * 256 * 512 * 4)?;
                dev.launch(&format!("gg_deq_rows_{}", suffix(kvb.ty)?), ((g.heads * 256) as u32, 1, 1), 64, 0,
                           &[A::P(kvb.w), A::L(kvb.row_bytes as i64), A::I(512), A::P(tmp)])?;
                let wk = dev.alloc(g.heads * 128 * 512 * 4)?;
                let wv = dev.alloc(g.heads * 128 * 512 * 4)?;
                dev.launch("ling_split_kvb", (1024, 1, 1), 256, 0, &[A::P(tmp), A::I(g.heads as i32), A::P(wk), A::P(wv)])?;
                Attn::Mla(Mla {
                    kv_b: kvb,
                    q: mat(&dev, &gg, &format!("{p}attention.q_proj.weight"), h, g.heads * 192)?,
                    kv_a: mat(&dev, &gg, &format!("{p}attention.kv_a_proj_with_mqa.weight"), h, 576)?,
                    kv_norm: f32v(&dev, &gg, &format!("{p}attention.kv_a_layernorm.weight"), 512)?,
                    gate: mat(&dev, &gg, &format!("{p}attention.g_proj.weight"), h, g.heads)?,
                    dense: mat(&dev, &gg, &format!("{p}attention.dense.weight"), d, h)?,
                    wk,
                    wv,
                    cache: dev.alloc(o.max_ctx * LAT_ROW)?,
                })
            } else {
                let conv = |n: &str| f32v(&dev, &gg, &format!("{p}attention.{n}_conv1d.weight"), d * 4);
                Attn::Kda(Kda {
                    q: mat(&dev, &gg, &format!("{p}attention.q_proj.weight"), h, d)?,
                    k: mat(&dev, &gg, &format!("{p}attention.k_proj.weight"), h, d)?,
                    v: mat(&dev, &gg, &format!("{p}attention.v_proj.weight"), h, d)?,
                    f: mat(&dev, &gg, &format!("{p}attention.f_proj.weight"), h, d)?,
                    g: mat(&dev, &gg, &format!("{p}attention.g_proj.weight"), h, d)?,
                    b: mat(&dev, &gg, &format!("{p}attention.b_proj.weight"), h, g.heads)?,
                    o: mat(&dev, &gg, &format!("{p}attention.o_proj.weight"), d, h)?,
                    conv: [conv("q")?, conv("k")?, conv("v")?],
                    a_log: f32v(&dev, &gg, &format!("{p}attention.A_log"), g.heads)?,
                    dt_bias: f32v(&dev, &gg, &format!("{p}attention.dt_bias"), d)?,
                    o_norm: f32v(&dev, &gg, &format!("{p}attention.o_norm.weight"), g.head_dim)?,
                    state: dev.alloc_zeroed(g.heads * 128 * 128 * 4)?,
                    tails: dev.alloc_zeroed(3 * 3 * d * 4)?,
                })
            };
            let ffn = if i < g.first_dense {
                Ffn::Dense {
                    g: mat(&dev, &gg, &format!("{p}mlp.gate_proj.weight"), h, g.dense_ff)?,
                    u: mat(&dev, &gg, &format!("{p}mlp.up_proj.weight"), h, g.dense_ff)?,
                    d: mat(&dev, &gg, &format!("{p}mlp.down_proj.weight"), g.dense_ff, h)?,
                }
            } else {
                let &(li, off, blob, gate_bytes, tg, td, g_row, d_row) = store_iter.next().unwrap();
                ensure!(li == i);
                let slot = dev.alloc(g.n_exp * 4)?;
                dev.memset(slot, 0xff, g.n_exp * 4)?;
                Ffn::Moe(Moe {
                    router: f32v(&dev, &gg, &format!("{p}mlp.gate.weight"), g.n_exp * h)?,
                    bias: f32v(&dev, &gg, &format!("{p}mlp.gate.expert_bias"), g.n_exp)?,
                    sh_g: mat(&dev, &gg, &format!("{p}mlp.shared_experts.gate_proj.weight"), h, g.expert_ff)?,
                    sh_u: mat(&dev, &gg, &format!("{p}mlp.shared_experts.up_proj.weight"), h, g.expert_ff)?,
                    sh_d: mat(&dev, &gg, &format!("{p}mlp.shared_experts.down_proj.weight"), g.expert_ff, h)?,
                    tg,
                    td,
                    g_row,
                    d_row,
                    gate_bytes,
                    down_off: 2 * gate_bytes,
                    blob,
                    host: store.dev + off as u64,
                    slot,
                    vram: 0,
                    n_res: 0,
                    store_off: off,
                    owner: 0,
                    score: 0,
                    stamp: 0,
                })
            };
            layers.push(Layer {
                attn_norm: f32v(&dev, &gg, &format!("{p}input_layernorm.weight"), h)?,
                ffn_norm: f32v(&dev, &gg, &format!("{p}post_attention_layernorm.weight"), h)?,
                attn,
                ffn,
                exp_lim: g.exp_lim[i],
                sh_lim: g.sh_lim[i],
            });
        }
        let out = mat(&dev, &gg, "lm_head.weight", h, g.vocab)?;
        let out_norm = f32v(&dev, &gg, "model.norm.weight", h)?;

        let ws_chunks = 64;
        let f = |n: usize| dev.alloc(n * 4);
        let s = Scratch {
            x: f(W * h)?,
            xn: f(W * h)?,
            ids: f(W)?,
            pos: f(W)?,
            lo: dev.alloc_zeroed(W * 4)?,
            nk: f(W)?,
            sinks: f(g.heads)?,
            q: f(W * d)?,
            k: f(W * d)?,
            v: f(W * d)?,
            f: f(W * d)?,
            g: f(W * d)?,
            qc: f(W * d)?,
            kc: f(W * d)?,
            vc: f(W * d)?,
            bl: f(W * g.heads)?,
            beta: f(W * g.heads)?,
            o: f(W * d)?,
            on: f(W * d)?,
            ao: f(W * h)?,
            mq: f(W * g.heads * 192)?,
            kv: f(W * 576)?,
            gl: f(W * g.heads)?,
            qcat: f(W * g.heads * 576)?,
            lat: f(W * g.heads * 512)?,
            ws: f(W * g.heads * ws_chunks * 514)?,
            mo: f(W * g.heads * 128)?,
            fg: f(W * g.dense_ff)?,
            fu: f(W * g.dense_ff)?,
            fh: f(W * g.dense_ff)?,
            y: f(W * h)?,
            rl: f(W * g.n_exp)?,
            rid: f(W * 8)?,
            rw: f(W * 8)?,
            ue: f(W * 8)?,
            uq: f(W * 8 * 8)?,
            un: f(W * 8)?,
            addr: dev.alloc(W * 8 * 8)?,
            nu: f(1)?,
            hbuf: f(W * 8 * g.expert_ff)?,
            yd: f(W * 8 * h)?,
            logits: f(W * g.vocab)?,
            xq: f(W * g.dense_ff / 4)?,
            xd: f(W * g.dense_ff / 32)?,
            hq: f(W * 8 * g.expert_ff / 4)?,
            hd: f(W * 8 * g.expert_ff / 32)?,
        };
        dev.launch("ling_fill", (1, 1, 1), 64, 0, &[A::P(s.sinks), A::I(g.heads as i32), A::F(f32::NEG_INFINITY)])?;
        dev.set_smem("ling_fa", LFA_SMEM as u32)?;
        dev.set_smem("ling_fa2", LFA2_SMEM as u32)?;
        dev.set_smem("gg_hgemm2", HG2_SMEM as u32)?;
        dev.set_smem("lg_gemm2_q4_k", LG2_SMEM as u32)?;
        dev.sync()?;
        let adapt = if std::env::var("LING_ADAPT").as_deref() != Ok("0") {
            let n_stage: usize = std::env::var("LING_STAGE").ok().and_then(|v| v.parse().ok()).unwrap_or(64);
            let maxblob = layers.iter().filter_map(|l| if let Ffn::Moe(m) = &l.ffn { Some(m.blob) } else { None }).max().unwrap_or(0);
            Some(Adapt {
                decay: std::env::var("LING_DECAY").ok().and_then(|v| v.parse().ok()).unwrap_or(0.95),
                win: dev.alloc_zeroed(64)?,
                stage: dev.alloc(n_stage * maxblob)?,
                n_stage,
                jobs: dev.alloc_zeroed(2 * W * g.n_used * 8)?,
                njobs: dev.alloc_zeroed(64)?,
                pst: dev.alloc_zeroed(64)?,
                cpu: None,
                cpu_n: dev.alloc_zeroed(64)?,
                pcie_milli: std::env::var("LING_PCIE_FRAC").ok().and_then(|v| v.parse::<f64>().ok()).map(|f| (f * 1000.0) as i32).unwrap_or(500),
                cpu_cap: std::env::var("LING_CPU_CAP").ok().and_then(|v| v.parse().ok()).unwrap_or(8),
            })
        } else {
            None
        };
        // the prompt path's buffers come before the resident experts (they take what is left)
        let pf = if std::env::var("LING_PF").as_deref() != Ok("0") {
            let c: usize = std::env::var("LING_PF_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(2048);
            let group: usize = std::env::var("LING_PF_GROUP").ok().and_then(|v| v.parse().ok()).unwrap_or(32);
            let ring: usize = std::env::var("LING_PF_RING").ok().and_then(|v| v.parse().ok()).unwrap_or(12);
            let kb: usize = std::env::var("LING_PF_KB").ok().and_then(|v| v.parse().ok()).unwrap_or(4096);
            let maxblob = layers.iter().filter_map(|l| if let Ffn::Moe(m) = &l.ffn { Some(m.blob) } else { None }).max().unwrap_or(0);
            let nq = c * g.n_used;
            let max_items = nq / 128 + g.n_exp + 1;
            let f = |n: usize| dev.alloc(n * 4);
            Some(Pf {
                c,
                x: f(c * h)?,
                xn: f(c * h)?,
                y: f(c * h)?,
                xh: dev.alloc(c * g.dense_ff.max(d) * 2)?,
                q: f(c * d)?,
                k: f(c * d)?,
                v: f(c * d)?,
                f: f(c * d)?,
                g: f(c * d)?,
                bl: f(c * g.heads)?,
                beta: f(c * g.heads)?,
                mq: f(c * g.heads * 192)?,
                kv: f(c * 576)?,
                gl: f(c * g.heads)?,
                mo: f(c * g.heads * 128)?,
                fg: f(c * g.dense_ff)?,
                fu: f(c * g.dense_ff)?,
                rl: f(c * g.n_exp)?,
                rid: f(nq)?,
                rw: f(nq)?,
                cnt: f(g.n_exp)?,
                off: f(g.n_exp)?,
                cur: f(g.n_exp)?,
                slot: f(nq)?,
                tok: f(nq)?,
                gu: f(nq * 2 * g.expert_ff)?,
                hh: dev.alloc(nq * g.expert_ff * 2)?,
                yd: f(nq * h)?,
                pos: f(c)?,
                nk: f(c)?,
                work: dev.alloc(max_items * 16)?,
                work_dn: dev.alloc(max_items * 16)?,
                max_items,
                stage: dev.alloc(ring * group * maxblob)?,
                group,
                ring,
                stage_blob: maxblob,
                copy: dev.new_stream()?,
                ev_copied: (0..ring).map(|_| dev.new_event()).collect::<Result<_>>()?,
                ev_freed: (0..ring).map(|_| dev.new_event()).collect::<Result<_>>()?,
                kb,
                lat16: dev.alloc(kb * 512 * 2)?,
                rope16: dev.alloc(kb * 64 * 2)?,
                kvf: dev.alloc(kb * g.heads * 256 * 4)?,
                kv16: dev.alloc(kb * g.heads * 256 * 2)?,
                wh: dev.alloc(g.dense_ff.max(g.heads * 256).max(d) * h.max(d) * 2)?,
                hg: std::env::var("LING_PF_HG").as_deref() != Ok("0"),
            })
        } else {
            None
        };
        if let Some(prof) = &o.profile {
            place_resident(&dev, &g, &mut layers, &store, prof, o.reserve)?;
        }
        let mut adapt = adapt;
        if let Some(ad) = adapt.as_mut() {
            init_adapt(&dev, &g, &mut layers, o.profile.as_deref())?;
            if std::env::var("LING_CPU").as_deref() != Ok("0") {
                let id = |t: GgmlType| -> u32 {
                    match t {
                        GgmlType::Q4_K => bespoke_cpu::gguf::T_Q4_K,
                        GgmlType::Q6_K => bespoke_cpu::gguf::T_Q6_K,
                        _ => 0,
                    }
                };
                let metas: Vec<Option<LayerMeta>> = layers
                    .iter()
                    .map(|l| match &l.ffn {
                        Ffn::Moe(m) => Some(LayerMeta {
                            base: store.ptr as usize + m.store_off,
                            blob: m.blob,
                            ty_gu: id(m.tg),
                            ty_dn: id(m.td),
                            gu_rb: m.g_row,
                            dn_rb: m.d_row,
                            gate_bytes: m.gate_bytes,
                            lim: l.exp_lim,
                        }),
                        Ffn::Dense { .. } => None,
                    })
                    .collect();
                ensure!(metas.iter().flatten().all(|m| m.ty_gu != 0 && m.ty_dn != 0), "CPU tier: expert types");
                let threads = std::env::var("LING_CPU_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(5);
                ad.cpu = Some(CpuTier::start(metas, g.hidden, g.expert_ff, g.n_used, W, threads)?);
            }
        }
        let (free, _) = dev.mem_info()?;
        eprintln!("loaded in {:.1} s, {} MB VRAM free", t0.elapsed().as_secs_f64(), free >> 20);
        Ok(Model { pf, pf_min: std::env::var("LING_PF_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(384), gq: std::env::var("LING_GQ").as_deref() != Ok("0"), adapt, dev, g, layers, s, out, out_norm, embd, store_ptr: store.ptr as *const u8, _store: store, max_ctx: o.max_ctx, n_past: 0, tokens: vec![], snaps: vec![], snap_pool: vec![], snap_alloc: 0, ws_chunks })
    }

    fn snap_layer_bytes(&self) -> (usize, usize) {
        let d = self.g.heads * self.g.head_dim;
        (self.g.heads * 128 * 128 * 4, 3 * 3 * d * 4)
    }
    fn snap_bytes(&self) -> usize {
        let (a, b) = self.snap_layer_bytes();
        let n = self.layers.iter().filter(|l| matches!(l.attn, Attn::Kda(_))).count();
        n * (a + b)
    }
    /// Copy (to: true) the KDA states / tails into buffer `buf`, or back from it.
    fn snap_copy(&self, buf: u64, to: bool) -> Result<()> {
        let (a, b) = self.snap_layer_bytes();
        let mut off = 0u64;
        for l in &self.layers {
            if let Attn::Kda(k) = &l.attn {
                if to {
                    self.dev.dtod(buf + off, k.state, a)?;
                    self.dev.dtod(buf + off + a as u64, k.tails, b)?;
                } else {
                    self.dev.dtod(k.state, buf + off, a)?;
                    self.dev.dtod(k.tails, buf + off + a as u64, b)?;
                }
                off += (a + b) as u64;
            }
        }
        Ok(())
    }
    /// Checkpoint the state at the current position (the oldest checkpoint's buffer is reused past MAX_SNAPS).
    pub fn snapshot(&mut self) -> Result<()> {
        const MAX_SNAPS: usize = 3;
        if self.n_past == 0 || self.snaps.iter().any(|&(p, _)| p == self.n_past) {
            return Ok(());
        }
        let buf = if let Some(b) = self.snap_pool.pop() {
            b
        } else if self.snap_alloc < MAX_SNAPS {
            self.snap_alloc += 1;
            self.dev.alloc(self.snap_bytes())?
        } else {
            self.snaps.remove(0).1
        };
        self.snap_copy(buf, true)?;
        self.snaps.push((self.n_past, buf));
        Ok(())
    }
    pub fn checkpoints(&self) -> Vec<usize> {
        self.snaps.iter().map(|&(p, _)| p).collect()
    }
    /// Return to checkpoint `pos` (must exist): states copied back, the sequence cut to pos, later checkpoints dropped.
    pub fn restore_to(&mut self, pos: usize) -> Result<()> {
        let buf = self.snaps.iter().find(|&&(p, _)| p == pos).map(|&(_, b)| b).context("no checkpoint at that position")?;
        self.snap_copy(buf, false)?;
        self.n_past = pos;
        self.tokens.truncate(pos);
        let (keep, drop): (Vec<_>, Vec<_>) = self.snaps.drain(..).partition(|&(p, _)| p <= pos);
        self.snaps = keep;
        self.snap_pool.extend(drop.into_iter().map(|(_, b)| b));
        self.dev.sync()
    }

    /// The sequence state at checkpoint `pos` as bytes (the prompt cache parks it in host RAM): the KDA snapshot, then
    /// every MLA layer's latent rows [0, pos).
    pub fn export_state(&self, pos: usize) -> Result<Vec<u8>> {
        let buf = self.snaps.iter().find(|&&(p, _)| p == pos).map(|&(_, b)| b).context("no checkpoint at that position")?;
        let mut out: Vec<u8> = self.dev.dtoh(buf, self.snap_bytes())?;
        for l in &self.layers {
            if let Attn::Mla(m) = &l.attn {
                out.extend(self.dev.dtoh::<u8>(m.cache, pos * LAT_ROW)?);
            }
        }
        Ok(out)
    }
    pub fn state_bytes(&self, pos: usize) -> usize {
        self.snap_bytes() + self.layers.iter().filter(|l| matches!(l.attn, Attn::Mla(_))).count() * pos * LAT_ROW
    }
    /// Load a state written by `export_state`; the sequence becomes `tokens`, with a checkpoint at its end.
    pub fn import_state(&mut self, tokens: &[u32], data: &[u8]) -> Result<()> {
        let pos = tokens.len();
        let n_mla = self.layers.iter().filter(|l| matches!(l.attn, Attn::Mla(_))).count();
        let sb = self.snap_bytes();
        ensure!(data.len() == sb + n_mla * pos * LAT_ROW, "checkpoint size {} for {pos} tokens", data.len());
        ensure!(pos <= self.max_ctx, "checkpoint of {pos} tokens > context {}", self.max_ctx);
        self.reset()?;
        let (a, b) = self.snap_layer_bytes();
        let mut off = 0;
        for l in &self.layers {
            if let Attn::Kda(k) = &l.attn {
                self.dev.htod(k.state, &data[off..off + a])?;
                self.dev.htod(k.tails, &data[off + a..off + a + b])?;
                off += a + b;
            }
        }
        for l in &self.layers {
            if let Attn::Mla(m) = &l.attn {
                self.dev.htod(m.cache, &data[off..off + pos * LAT_ROW])?;
                off += pos * LAT_ROW;
            }
        }
        self.n_past = pos;
        self.tokens = tokens.to_vec();
        self.snapshot()
    }

    /// hy_plan2's counters since the last call (picks, uniques, missed uniques, missed picks), reset after.
    pub fn cache_stats(&self) -> Result<[u32; 4]> {
        let Some(ad) = &self.adapt else { return Ok([0; 4]) };
        let v: Vec<u32> = self.dev.dtoh(ad.pst, 6)?;
        self.dev.memset(ad.pst, 0, 64)?;
        Ok([v[0], v[1], v[2], v[3]])
    }

    /// Forget the sequence (states and caches are overwritten from position 0).
    pub fn reset(&mut self) -> Result<()> {
        let d = self.g.heads * self.g.head_dim;
        for l in &self.layers {
            if let Attn::Kda(k) = &l.attn {
                self.dev.memset(k.state, 0, self.g.heads * 128 * 128 * 4)?;
                self.dev.memset(k.tails, 0, 3 * 3 * d * 4)?;
            }
        }
        self.n_past = 0;
        self.tokens.clear();
        self.snap_pool.extend(self.snaps.drain(..).map(|(_, b)| b));
        self.dev.sync()
    }

    fn gemv(&self, m: &Mat, x: u64, xs: usize, y: u64, ys: usize, t: usize) -> Result<()> {
        self.dev.launch(&format!("gg_gemv_{}", suffix(m.ty)?), (m.n.div_ceil(8) as u32, 1, 1), 256, 0,
                        &[A::P(m.w), A::L(m.row_bytes as i64), A::I(m.k as i32), A::I(m.n as i32), A::P(x), A::L(xs as i64),
                          A::P(y), A::L(ys as i64), A::I(t as i32)])
    }

    /// Quantize x [t][k] into the int8 scratch (gq) when the int8 path is on.
    fn prep(&self, x: u64, k: usize, t: usize) -> Result<()> {
        if !self.gq {
            return Ok(());
        }
        let nb = k / 32 * t;
        self.dev.launch("gq_quant", (nb.div_ceil(8) as u32, 1, 1), 256, 0, &[A::P(x), A::I(k as i32), A::I(t as i32), A::P(self.s.xq), A::P(self.s.xd)])
    }

    /// y = m . x for t rows; with gq the input must have been prep()ed (x is then unused).
    fn lin(&self, m: &Mat, x: u64, y: u64, ys: usize, t: usize) -> Result<()> {
        if !self.gq {
            return self.gemv(m, x, m.k, y, ys, t);
        }
        let l = if m.k >= 2048 { 16 } else { 8 };
        self.dev.launch(&format!("lq_gemv_{}", suffix(m.ty)?), (m.n.div_ceil(256 / l) as u32, 1, 1), 256, 0,
                        &[A::P(m.w), A::L(m.row_bytes as i64), A::I(m.k as i32), A::I(m.n as i32), A::P(self.s.xq), A::P(self.s.xd),
                          A::P(y), A::L(ys as i64), A::I(t as i32)])
    }

    /// The prompt path's expert GEMM for a weight type (LING_LG2=0: lg_gemm for every type) and its dynamic smem.
    fn expert_gemm(&self, ty: GgmlType) -> Result<(String, u32)> {
        if ty == GgmlType::Q4_K && std::env::var("LING_LG2").as_deref() != Ok("0") {
            return Ok(("lg_gemm2_q4_k".into(), LG2_SMEM as u32));
        }
        Ok((format!("lg_gemm_{}", suffix(ty)?), 0))
    }

    /// LING_KDA=1: the first step kernel (no prefetch); 3: the column-split kernel (experimental); default the prefetching one
    fn kda_kernel(&self) -> (&'static str, u32) {
        match std::env::var("LING_KDA").as_deref() {
            Ok("1") => ("ling_kda_step", 1),
            Ok("3") => ("ling_kda_step3", 4),   // experimental, unvalidated
            _ => ("ling_kda_step2", 1),
        }
    }

    fn rmsnorm(&self, x: u64, w: u64, n: usize, y: u64, t: usize) -> Result<()> {
        self.dev.launch("hy_rmsnorm", (t as u32, 1, 1), 256, 0,
                        &[A::P(x), A::L(n as i64), A::I(n as i32), A::P(w), A::F(self.g.eps), A::P(y), A::L(n as i64)])
    }

    fn add(&self, y: u64, x: u64, n: usize) -> Result<()> {
        self.dev.launch("hy_add", (n.div_ceil(256) as u32, 1, 1), 256, 0, &[A::P(y), A::P(x), A::L(n as i64)])
    }

    fn swiglu(&self, gp: u64, up: u64, n: usize, lim: f32, hp: u64) -> Result<()> {
        self.dev.launch("ling_swiglu", (n.div_ceil(256) as u32, 1, 1), 256, 0, &[A::P(gp), A::P(up), A::L(n as i64), A::F(lim), A::P(hp)])
    }

    fn kda(&self, k: &Kda, t: usize) -> Result<()> {
        let s = &self.s;
        let (h, d, nh) = (self.g.hidden, self.g.heads * self.g.head_dim, self.g.heads);
        self.prep(s.xn, h, t)?;
        self.lin(&k.q, s.xn, s.q, d, t)?;
        self.lin(&k.k, s.xn, s.k, d, t)?;
        self.lin(&k.v, s.xn, s.v, d, t)?;
        self.lin(&k.f, s.xn, s.f, d, t)?;
        self.lin(&k.g, s.xn, s.g, d, t)?;
        self.lin(&k.b, s.xn, s.bl, nh, t)?;
        for (j, (src, dst)) in [(s.q, s.qc), (s.k, s.kc), (s.v, s.vc)].into_iter().enumerate() {
            self.dev.launch("ling_conv_silu", (d.div_ceil(256) as u32, 1, 1), 256, 0,
                            &[A::P(src), A::I(t as i32), A::I(d as i32), A::P(k.conv[j]), A::P(k.tails + (j * 3 * d * 4) as u64), A::P(dst)])?;
        }
        self.dev.launch("ling_sigmoid", ((t * nh).div_ceil(256) as u32, 1, 1), 256, 0, &[A::P(s.bl), A::I((t * nh) as i32), A::P(s.beta)])?;
        self.dev.launch(self.kda_kernel().0, (nh as u32, self.kda_kernel().1, 1), 256, 0,
                        &[A::P(s.qc), A::P(s.kc), A::P(s.vc), A::P(s.f), A::P(s.beta), A::P(k.a_log), A::P(k.dt_bias), A::I(t as i32),
                          A::I(nh as i32), A::P(k.state), A::P(s.o)])?;
        self.dev.launch("ling_gated_norm", (nh as u32, t as u32, 1), 128, 0,
                        &[A::P(s.o), A::P(s.g), A::P(k.o_norm), A::I(self.g.head_dim as i32), A::F(self.g.eps), A::P(s.on)])?;
        self.prep(s.on, d, t)?;
        self.lin(&k.o, s.on, s.ao, h, t)
    }

    fn mla(&self, m: &Mla, t: usize, pmax: usize) -> Result<()> {
        let s = &self.s;
        let (h, nh) = (self.g.hidden, self.g.heads);
        self.prep(s.xn, h, t)?;
        self.lin(&m.q, s.xn, s.mq, nh * 192, t)?;
        self.lin(&m.kv_a, s.xn, s.kv, 576, t)?;
        self.lin(&m.gate, s.xn, s.gl, nh, t)?;
        self.dev.launch("hy_kv_store_q8", (t as u32, 1, 1), 256, 0,
                        &[A::P(s.kv), A::I(512), A::I(64), A::P(m.kv_norm), A::F(self.g.eps), A::P(s.pos), A::F(self.g.rope_base),
                          A::P(m.cache), A::I(0), A::I(LAT_ROW as i32)])?;
        self.dev.launch("ling_mla_qabs", (nh as u32, t as u32, 1), 512, 0,
                        &[A::P(s.mq), A::P(m.wk), A::I(nh as i32), A::P(s.pos), A::F(self.g.rope_base), A::P(s.qcat)])?;
        let n = pmax + 1;
        let nchunk = n.div_ceil(256).clamp(1, self.ws_chunks);
        let kc = n.div_ceil(nchunk).div_ceil(32) * 32;
        let nchunk = n.div_ceil(kc);
        let scale = 1.0 / (192f32).sqrt();
        self.dev.launch("hy_attn", (nchunk as u32, nh.div_ceil(8) as u32, t as u32), 256, 0,
                        &[A::P(s.qcat), A::I(nh as i32), A::P(m.cache), A::I(0), A::P(0), A::I(0), A::P(s.lo), A::P(s.nk), A::F(scale),
                          A::I(nchunk as i32), A::I(kc as i32), A::P(s.ws), A::I(LAT_ROW as i32)])?;
        self.dev.launch("hy_attn_combine", (nh as u32, t as u32, 1), 512, 0,
                        &[A::I(nh as i32), A::I(nchunk as i32), A::I(kc as i32), A::P(s.nk), A::P(s.sinks), A::P(s.ws), A::P(s.lat)])?;
        self.dev.launch("ling_mla_vout", (nh as u32, t as u32, 1), 128, 0,
                        &[A::P(s.lat), A::P(m.wv), A::P(s.gl), A::I(nh as i32), A::P(s.mo)])?;
        self.prep(s.mo, nh * 128, t)?;
        self.lin(&m.dense, s.mo, s.ao, h, t)
    }

    fn moe(&self, m: &Moe, il: usize, t: usize, exp_lim: f32, sh_lim: f32) -> Result<()> {
        let s = &self.s;
        let g = &self.g;
        let h = g.hidden;
        let nr = g.n_used;
        let nq = t * nr;
        self.dev.launch("ling_gemv_f32", (g.n_exp.div_ceil(8) as u32, 1, 1), 256, 0,
                        &[A::P(m.router), A::I(h as i32), A::I(g.n_exp as i32), A::P(s.xn), A::I(t as i32), A::P(s.rl)])?;
        self.dev.launch("ling_route", (t as u32, 1, 1), 512, 0,
                        &[A::P(s.rl), A::P(m.bias), A::I(g.n_group as i32), A::I(g.topk_group as i32), A::I(nr as i32), A::F(g.route_scale),
                          A::P(s.rid), A::P(s.rw)])?;
        self.dev.memset(s.un, 0, W * 8 * 4)?;
        if let Some(ad) = &self.adapt {
            self.dev.launch("hy_plan2", (1, 1, 1), 512, 0,
                            &[A::P(s.rid), A::I(nq as i32), A::I(t as i32), A::P(m.slot), A::P(m.owner), A::P(m.score), A::P(m.stamp),
                              A::P(ad.win), A::I(m.n_res as i32), A::F(ad.decay), A::P(m.vram), A::P(ad.stage), A::P(m.host),
                              A::L(m.blob as i64), A::P(s.ue), A::P(s.uq), A::P(s.un), A::P(s.addr), A::P(ad.jobs), A::P(ad.njobs),
                              A::I(g.n_exp as i32), A::I(ad.n_stage as i32), A::I(ad.pcie_milli), A::I(ad.cpu_cap),
                              A::P(ad.cpu.as_ref().map(|c| c.post.dev).unwrap_or(0)), A::P(s.rw), A::P(s.xn),
                              A::I(h as i32), A::P(if ad.cpu.is_some() { ad.cpu_n } else { ad.njobs + 16 }), A::I(il as i32), A::P(ad.pst),
                              A::I(m.n_res as i32), A::P(0), A::F(0.0)])?;
            self.dev.launch("hy_fetch", (32, nq as u32, 1), 256, 0, &[A::P(ad.jobs), A::P(ad.njobs), A::L(m.blob as i64)])?;
        } else {
            self.dev.launch("hy_plan", (1, 1, 1), 128, 0,
                            &[A::P(s.rid), A::I(nq as i32), A::P(m.slot), A::P(m.vram), A::P(m.host), A::L(m.blob as i64), A::P(s.ue), A::P(s.uq),
                              A::P(s.un), A::P(s.addr), A::P(s.nu), A::I(m.n_res as i32), A::P(0)])?;
        }
        if self.gq {
            self.prep(s.xn, h, t)?;
            self.dev.launch(&format!("lq_moe_gu_{}", suffix(m.tg)?), (g.expert_ff.div_ceil(16) as u32, nq as u32, 1), 256, 0,
                            &[A::P(s.xq), A::P(s.xd), A::P(s.uq), A::P(s.un), A::P(s.addr), A::I(nr as i32), A::L(m.gate_bytes as i64),
                              A::L(m.g_row as i64), A::I(h as i32), A::I(g.expert_ff as i32), A::F(exp_lim), A::P(s.hbuf)])?;
            let nb = g.expert_ff / 32 * nq;
            self.dev.launch("gq_quant", (nb.div_ceil(8) as u32, 1, 1), 256, 0,
                            &[A::P(s.hbuf), A::I(g.expert_ff as i32), A::I(nq as i32), A::P(s.hq), A::P(s.hd)])?;
            self.dev.launch(&format!("lq_moe_dn_{}", suffix(m.td)?), (h.div_ceil(32) as u32, nq as u32, 1), 256, 0,
                            &[A::P(s.hq), A::P(s.hd), A::P(s.uq), A::P(s.un), A::P(s.addr), A::L(m.down_off as i64), A::L(m.d_row as i64),
                              A::I(g.expert_ff as i32), A::I(h as i32), A::P(s.yd)])?;
        } else {
            self.dev.launch(&format!("ling_moe_gu_f_{}", suffix(m.tg)?), (g.expert_ff.div_ceil(8) as u32, nq as u32, 1), 256, 0,
                            &[A::P(s.xn), A::P(s.uq), A::P(s.un), A::P(s.addr), A::I(nr as i32), A::L(m.gate_bytes as i64), A::L(m.g_row as i64),
                              A::I(h as i32), A::I(g.expert_ff as i32), A::F(exp_lim), A::P(s.hbuf)])?;
            self.dev.launch(&format!("hy_moe_dn_f_{}", suffix(m.td)?), (h.div_ceil(8) as u32, nq as u32, 1), 256, 0,
                            &[A::P(s.hbuf), A::P(s.uq), A::P(s.un), A::P(s.addr), A::L(m.down_off as i64), A::L(m.d_row as i64),
                              A::I(g.expert_ff as i32), A::I(h as i32), A::P(s.yd)])?;
        }
        self.dev.launch("hy_moe_sum", (h.div_ceil(256) as u32, t as u32, 1), 256, 0,
                        &[A::P(s.yd), A::I(nr as i32), A::I(h as i32), A::P(s.rw), A::P(s.y)])?;
        if let Some((ad, c)) = self.adapt.as_ref().and_then(|ad| ad.cpu.as_ref().map(|c| (ad, c))) {
            self.dev.launch("hy_cpu_wait", (((t * h) as u32).div_ceil(256).min(64), 1, 1), 256, 0,
                            &[A::P(ad.cpu_n), A::P(c.res.dev + (DONE_WORD * 4) as u64), A::P(ad.win), A::I(il as i32), A::P(c.res.dev),
                              A::P(s.y), A::I((t * h) as i32)])?;
        }
        // shared expert
        self.prep(s.xn, h, t)?;
        self.lin(&m.sh_g, s.xn, s.fg, g.expert_ff, t)?;
        self.lin(&m.sh_u, s.xn, s.fu, g.expert_ff, t)?;
        self.swiglu(s.fg, s.fu, t * g.expert_ff, sh_lim, s.fh)?;
        self.prep(s.fh, g.expert_ff, t)?;
        self.lin(&m.sh_d, s.fh, s.ao, h, t)?;
        self.add(s.y, s.ao, t * h)
    }

    /// Run `ids` at positions n_past.. (appending to the sequence); returns the logits of the last `want` tokens
    /// ([want][vocab]).
    pub fn forward(&mut self, ids: &[u32], want: usize) -> Result<Vec<f32>> {
        ensure!(self.n_past + ids.len() <= self.max_ctx, "context {} + {} > {}", self.n_past, ids.len(), self.max_ctx);
        ensure!(want <= ids.len());
        self.tokens.extend_from_slice(ids);
        if self.pf.is_some() && ids.len() >= self.pf_min {
            let c = self.pf.as_ref().unwrap().c;
            let mut out = vec![];
            let first_wanted = ids.len() - want;
            let mut i0 = 0;
            while i0 < ids.len() {
                let n = (ids.len() - i0).min(c);
                let w = (i0 + n).saturating_sub(first_wanted.max(i0));
                out.extend(self.prefill_chunk(&ids[i0..i0 + n], w)?);
                i0 += n;
            }
            return Ok(out);
        }
        let (h, v) = (self.g.hidden, self.g.vocab);
        let mut out = Vec::with_capacity(want * v);
        let first_wanted = ids.len() - want;
        for (wi, win) in ids.chunks(W).enumerate() {
            let t = win.len();
            let p0 = self.n_past;
            let pos: Vec<i32> = (0..t).map(|i| (p0 + i) as i32).collect();
            let nk: Vec<i32> = pos.iter().map(|p| p + 1).collect();
            let idv: Vec<i32> = win.iter().map(|&x| x as i32).collect();
            let s = self.s;
            self.dev.htod(s.ids, &idv)?;
            self.dev.htod(s.pos, &pos)?;
            self.dev.htod(s.nk, &nk)?;
            if let Some(ad) = &self.adapt {
                self.dev.launch("hy_tick", (1, 1, 1), 1, 0, &[A::P(ad.win)])?;
            }
            self.dev.launch("ling_embed_bf16", (h.div_ceil(256) as u32, t as u32, 1), 256, 0,
                            &[A::P(self.embd.dev), A::P(s.ids), A::I(h as i32), A::P(s.x)])?;
            for (il, l) in self.layers.iter().enumerate() {
                self.rmsnorm(s.x, l.attn_norm, h, s.xn, t)?;
                match &l.attn {
                    Attn::Kda(k) => self.kda(k, t)?,
                    Attn::Mla(m) => self.mla(m, t, p0 + t - 1)?,
                }
                self.add(s.x, s.ao, t * h)?;
                self.rmsnorm(s.x, l.ffn_norm, h, s.xn, t)?;
                match &l.ffn {
                    Ffn::Dense { g, u, d } => {
                        let ff = self.g.dense_ff;
                        self.prep(s.xn, h, t)?;
                        self.lin(g, s.xn, s.fg, ff, t)?;
                        self.lin(u, s.xn, s.fu, ff, t)?;
                        self.swiglu(s.fg, s.fu, t * ff, 0.0, s.fh)?;
                        self.prep(s.fh, ff, t)?;
                        self.lin(d, s.fh, s.y, h, t)?;
                    }
                    Ffn::Moe(m) => self.moe(m, il, t, l.exp_lim, l.sh_lim)?,
                }
                self.add(s.x, s.y, t * h)?;
            }
            self.n_past += t;
            // logits for the wanted rows of this window
            let w0 = wi * W;
            let lo = first_wanted.max(w0);
            if lo < w0 + t {
                let r0 = lo - w0;
                let nrow = t - r0;
                self.rmsnorm(s.x + (r0 * h * 4) as u64, self.out_norm, h, s.xn, nrow)?;
                self.prep(s.xn, h, nrow)?;
                self.lin(&self.out, s.xn, s.logits, v, nrow)?;
                out.extend(self.dev.dtoh::<f32>(s.logits, nrow * v)?);
            }
        }
        self.dev.sync()?;
        Ok(out)
    }
}

/// The prompt path's copy pump: the chunk's groups of non-resident experts (layer, experts) in copy order; group k uses
/// ring slot k % ring. Copies are enqueued `ring` groups ahead of the compute that frees them (a stream may only wait on
/// an event record that was already enqueued).
struct Pump {
    groups: Vec<(usize, Vec<usize>)>,
    /// next group to enqueue a copy for / next group the compute consumes
    next_copy: usize,
    next_use: usize,
}

/// Rows of an f16 GEMM work list: items of up to 128 rows over one weight matrix.
#[repr(C)]
#[derive(Clone, Copy)]
struct GgWork {
    w: u64,
    row0: i32,
    rows: i32,
}
fn as_bytes<T: Copy>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

impl Model {
    /// y [rows][m.n] f32 = xh [rows][m.k] f16 . m (tensor-core GEMM, K-quant tiles dequantized in shared memory)
    fn gemm(&self, m: &Mat, xh: u64, rows: usize, y: u64) -> Result<()> {
        let pf = self.pf.as_ref().unwrap();
        if pf.hg {
            // the matrix dequantized to f16 once, then the tuned f16 GEMM (Flash Next's gg_hgemm2)
            self.dev.launch(&format!("gg_deq_f16_{}", suffix(m.ty)?), (m.n as u32, 1, 1), 64, 0,
                            &[A::P(m.w), A::L(m.row_bytes as i64), A::I(m.k as i32), A::P(pf.wh)])?;
            return self.dev.launch("gg_hgemm2", (m.n.div_ceil(256) as u32, rows.div_ceil(128) as u32, 1), 256, HG2_SMEM as u32,
                                   &[A::P(xh), A::P(pf.wh), A::P(y), A::I(rows as i32), A::I(m.n as i32), A::I(m.k as i32), A::I(m.n as i32), A::I(0)]);
        }
        self.dev.launch(&format!("lg_dense_{}", suffix(m.ty)?), (m.n.div_ceil(128) as u32, rows.div_ceil(128) as u32, 1), 256, 0,
                        &[A::P(m.w), A::P(xh), A::P(y), A::I(m.n as i32), A::I(m.k as i32), A::L(m.row_bytes as i64), A::I(rows as i32)])
    }

    fn to_f16(&self, x: u64, n: usize, y: u64) -> Result<()> {
        self.dev.launch("ling_to_f16", (n.div_ceil(256) as u32, 1, 1), 256, 0, &[A::P(x), A::L(n as i64), A::P(y)])
    }

    /// One prompt chunk (appended at n_past): every layer over all rows; the logits of the last `want` rows.
    fn prefill_chunk(&mut self, ids: &[u32], want: usize) -> Result<Vec<f32>> {
        let g = self.g.clone();
        let (h, d, nh, ff) = (g.hidden, g.heads * g.head_dim, g.heads, g.dense_ff);
        let c = ids.len();
        let p0 = self.n_past;
        let (pfx, pfxn, pfy, xh) = {
            let pf = self.pf.as_ref().unwrap();
            ensure!(c <= pf.c);
            (pf.x, pf.xn, pf.y, pf.xh)
        };
        let pos: Vec<i32> = (0..c).map(|i| (p0 + i) as i32).collect();
        let nk: Vec<i32> = pos.iter().map(|p| p + 1).collect();
        let idv: Vec<i32> = ids.iter().map(|&x| x as i32).collect();
        {
            let pf = self.pf.as_ref().unwrap();
            self.dev.htod(pf.pos, &pos)?;
            self.dev.htod(pf.nk, &nk)?;
            self.dev.htod(pf.rid, &idv)?;   // (the ids, briefly: rid is free until routing)
            self.dev.launch("ling_embed_bf16", (h.div_ceil(256) as u32, c as u32, 1), 256, 0,
                            &[A::P(self.embd.dev), A::P(pf.rid), A::I(h as i32), A::P(pfx)])?;
        }
        if let Some(ad) = &self.adapt {
            self.dev.launch("hy_tick", (1, 1, 1), 1, 0, &[A::P(ad.win)])?;
        }
        // the copy pump: every non-resident expert of every MoE layer, in (layer, expert) order, groups of pf.group
        let mut pump = {
            let pf = self.pf.as_ref().unwrap();
            let mut groups = vec![];
            for (il, l) in self.layers.iter().enumerate() {
                if let Ffn::Moe(m) = &l.ffn {
                    let slot: Vec<i32> = self.dev.dtoh(m.slot, g.n_exp)?;
                    let nonres: Vec<usize> = (0..g.n_exp).filter(|&e| slot[e] < 0).collect();
                    for ch in nonres.chunks(pf.group) {
                        groups.push((il, ch.to_vec()));
                    }
                }
            }
            Pump { groups, next_copy: 0, next_use: 0 }
        };
        // the ring is free (all earlier work is ordered before this point on the compute stream)
        for k in 0..self.pf.as_ref().unwrap().ring {
            self.dev.record(self.pf.as_ref().unwrap().ev_freed[k], None)?;
        }
        while pump.next_copy < pump.groups.len() && pump.next_copy < self.pf.as_ref().unwrap().ring {
            self.pump_copy(&mut pump)?;
        }
        for il in 0..self.layers.len() {
            let l = &self.layers[il];
            let pf = self.pf.as_ref().unwrap();
            self.rmsnorm(pfx, l.attn_norm, h, pfxn, c)?;
            self.to_f16(pfxn, c * h, xh)?;
            match &l.attn {
                Attn::Kda(k) => {
                    self.gemm(&k.q, xh, c, pf.q)?;
                    self.gemm(&k.k, xh, c, pf.k)?;
                    self.gemm(&k.v, xh, c, pf.v)?;
                    self.gemm(&k.f, xh, c, pf.f)?;
                    self.gemm(&k.g, xh, c, pf.g)?;
                    self.gemm(&k.b, xh, c, pf.bl)?;
                    // conv in parallel over (row, channel) into o / on scratch (q -> mo region is too small: use fg / fu / gu),
                    // then the tails, then back over the raw projections
                    for (j, x) in [pf.q, pf.k, pf.v].into_iter().enumerate() {
                        let tail = k.tails + (j * 3 * d * 4) as u64;
                        self.dev.launch("ling_conv_par", ((c * d).div_ceil(256) as u32, 1, 1), 256, 0,
                                        &[A::P(x), A::I(c as i32), A::I(d as i32), A::P(k.conv[j]), A::P(tail), A::P(pf.gu)])?;
                        self.dev.launch("ling_conv_tail", (d.div_ceil(256) as u32, 1, 1), 256, 0,
                                        &[A::P(x), A::I(c as i32), A::I(d as i32), A::P(tail)])?;
                        self.dev.dtod(x, pf.gu, c * d * 4)?;
                    }
                    self.dev.launch("ling_sigmoid", ((c * nh).div_ceil(256) as u32, 1, 1), 256, 0, &[A::P(pf.bl), A::I((c * nh) as i32), A::P(pf.beta)])?;
                    // o written over f (each row's f is read before its o is written)
                    self.dev.launch(self.kda_kernel().0, (nh as u32, self.kda_kernel().1, 1), 256, 0,
                                    &[A::P(pf.q), A::P(pf.k), A::P(pf.v), A::P(pf.f), A::P(pf.beta), A::P(k.a_log), A::P(k.dt_bias), A::I(c as i32),
                                      A::I(nh as i32), A::P(k.state), A::P(pf.f)])?;
                    self.dev.launch("ling_gated_norm", (nh as u32, c as u32, 1), 128, 0,
                                    &[A::P(pf.f), A::P(pf.g), A::P(k.o_norm), A::I(g.head_dim as i32), A::F(g.eps), A::P(pf.q)])?;
                    self.to_f16(pf.q, c * d, xh)?;
                    self.gemm(&k.o, xh, c, pfy)?;
                }
                Attn::Mla(m) => {
                    self.gemm(&m.q, xh, c, pf.mq)?;
                    self.gemm(&m.kv_a, xh, c, pf.kv)?;
                    self.gemm(&m.gate, xh, c, pf.gl)?;
                    self.dev.launch("hy_kv_store_q8", (c as u32, 1, 1), 256, 0,
                                    &[A::P(pf.kv), A::I(512), A::I(64), A::P(m.kv_norm), A::F(g.eps), A::P(pf.pos), A::F(g.rope_base),
                                      A::P(m.cache), A::I(0), A::I(LAT_ROW as i32)])?;
                    // causal flash attention over key blocks decompressed from the latent cache (O / M / L in q / bl / beta)
                    let scale = 1.0 / (192f32).sqrt();
                    self.dev.launch("ling_q_f16", (nh as u32, c as u32, 1), 96, 0,
                                    &[A::P(pf.mq), A::I(nh as i32), A::P(pf.pos), A::F(g.rope_base), A::P(xh)])?;
                    let nkeys = p0 + c;
                    let mut kb0 = 0;
                    while kb0 < nkeys {
                        let nkb = (nkeys - kb0).min(pf.kb);
                        self.dev.launch("ling_lat_f16", (nkb as u32, 1, 1), 256, 0,
                                        &[A::P(m.cache), A::I(LAT_ROW as i32), A::I(kb0 as i32), A::P(pf.lat16), A::P(pf.rope16)])?;
                        self.gemm(&m.kv_b, pf.lat16, nkb, pf.kvf)?;
                        self.to_f16(pf.kvf, nkb * nh * 256, pf.kv16)?;
                        let (fa, qt, thr, sm) = if std::env::var("LING_FA").as_deref() == Ok("1") { ("ling_fa", 64, 128, LFA_SMEM) } else { ("ling_fa2", 128, 256, LFA2_SMEM) };
                        self.dev.launch(fa, (c.div_ceil(qt) as u32, nh as u32, 1), thr, sm as u32,
                                        &[A::P(xh), A::P(pf.kv16), A::P(pf.rope16), A::I(c as i32), A::I(nh as i32), A::I(p0 as i32),
                                          A::I(kb0 as i32), A::I(nkb as i32), A::F(scale), A::P(pf.q), A::P(pf.bl), A::P(pf.beta),
                                          A::I((kb0 == 0) as i32)])?;
                        kb0 += nkb;
                    }
                    self.dev.launch("ling_fa_fin", ((c * nh * 128).div_ceil(256) as u32, 1, 1), 256, 0,
                                    &[A::P(pf.q), A::P(pf.beta), A::P(pf.gl), A::I(nh as i32), A::L((c * nh * 128) as i64), A::P(pf.mo)])?;
                    self.to_f16(pf.mo, c * nh * 128, xh)?;
                    self.gemm(&m.dense, xh, c, pfy)?;
                }
            }
            self.add(pfx, pfy, c * h)?;
            self.rmsnorm(pfx, l.ffn_norm, h, pfxn, c)?;
            self.to_f16(pfxn, c * h, xh)?;
            match &l.ffn {
                Ffn::Dense { g: wg, u: wu, d: wd } => {
                    self.gemm(wg, xh, c, pf.fg)?;
                    self.gemm(wu, xh, c, pf.fu)?;
                    self.swiglu(pf.fg, pf.fu, c * ff, 0.0, pf.fg)?;
                    self.to_f16(pf.fg, c * ff, xh)?;
                    self.gemm(wd, xh, c, pfy)?;
                }
                Ffn::Moe(m) => self.prefill_moe(m, il, c, l.exp_lim, l.sh_lim, &mut pump)?,
            }
            self.add(pfx, pfy, c * h)?;
        }
        self.n_past += c;
        // logits of the wanted rows, 8 at a time through the token path's head
        let mut out = Vec::with_capacity(want * g.vocab);
        let s = self.s;
        for r0 in (c - want..c).step_by(W) {
            let t = (c - r0).min(W);
            self.rmsnorm(pfx + (r0 * h * 4) as u64, self.out_norm, h, s.xn, t)?;
            self.prep(s.xn, h, t)?;
            self.lin(&self.out, s.xn, s.logits, g.vocab, t)?;
            out.extend(self.dev.dtoh::<f32>(s.logits, t * g.vocab)?);
        }
        self.dev.sync()?;
        Ok(out)
    }

    /// The MoE layer over a prompt chunk: routing, picks sorted by expert, per-expert GEMMs (gate + up as one 2 ff-row
    /// matrix, then down) reading each expert from its VRAM slot or in place from the host store, the weighted combine,
    /// and the shared expert. Output in pf.y.
    /// Enqueue the next pump group's copies (after the compute that last used its ring slot).
    fn pump_copy(&self, pump: &mut Pump) -> Result<()> {
        let pf = self.pf.as_ref().unwrap();
        let k = pump.next_copy;
        let rs = k % pf.ring;
        let (il, ref es) = pump.groups[k];
        let Ffn::Moe(m) = &self.layers[il].ffn else { unreachable!() };
        self.dev.wait_event(Some(pf.copy), pf.ev_freed[rs])?;
        for (j, &e) in es.iter().enumerate() {
            let src = unsafe { self.store_ptr.add(m.store_off + e * m.blob) };
            self.dev.htod_pinned_on(pf.copy, pf.stage + ((rs * pf.group + j) * pf.stage_blob) as u64, src, m.blob)?;
        }
        self.dev.record(pf.ev_copied[rs], Some(pf.copy))?;
        pump.next_copy += 1;
        Ok(())
    }

    fn prefill_moe(&self, m: &Moe, il: usize, c: usize, exp_lim: f32, sh_lim: f32, pump: &mut Pump) -> Result<()> {
        let g = &self.g;
        let pf = self.pf.as_ref().unwrap();
        let (h, eff, nr) = (g.hidden, g.expert_ff, g.n_used);
        let nq = c * nr;
        self.dev.launch("hy_sgemm", ((g.n_exp as u32).div_ceil(64), (c as u32).div_ceil(64), 1), 256, 0,
                        &[A::P(pf.xn), A::L(h as i64), A::P(m.router), A::L(h as i64), A::P(pf.rl), A::L(g.n_exp as i64), A::I(c as i32),
                          A::I(g.n_exp as i32), A::I(h as i32), A::F(1.0)])?;
        self.dev.launch("ling_route", (c as u32, 1, 1), 512, 0,
                        &[A::P(pf.rl), A::P(m.bias), A::I(g.n_group as i32), A::I(g.topk_group as i32), A::I(nr as i32), A::F(g.route_scale),
                          A::P(pf.rid), A::P(pf.rw)])?;
        self.dev.memset(pf.cnt, 0, g.n_exp * 4)?;
        self.dev.launch("ling_pick_count", ((nq as u32).div_ceil(256), 1, 1), 256, 0, &[A::P(pf.rid), A::I(nq as i32), A::P(pf.cnt)])?;
        let cnt: Vec<i32> = self.dev.dtoh(pf.cnt, g.n_exp)?;
        let slot_of: Vec<i32> = self.dev.dtoh(m.slot, g.n_exp)?;
        // items: the resident experts first (one batch), then each of this layer's pump groups (one batch each)
        let mut off = vec![0i32; g.n_exp];
        let mut acc = 0;
        for e in 0..g.n_exp {
            off[e] = acc;
            acc += cnt[e];
        }
        let (mut gu_items, mut dn_items) = (vec![], vec![]);
        let push = |e: usize, base: u64, gu_items: &mut Vec<GgWork>, dn_items: &mut Vec<GgWork>| {
            let mut r = 0;
            while r < cnt[e] {
                let rows = (cnt[e] - r).min(128);
                gu_items.push(GgWork { w: base, row0: off[e] + r, rows });
                dn_items.push(GgWork { w: base + m.down_off as u64, row0: off[e] + r, rows });
                r += rows;
            }
        };
        let mut batches: Vec<(usize, usize, Option<usize>)> = vec![]; // (first item, items, pump group)
        let i0 = gu_items.len();
        for e in 0..g.n_exp {
            if slot_of[e] >= 0 && cnt[e] > 0 {
                push(e, m.vram + (slot_of[e] as usize * m.blob) as u64, &mut gu_items, &mut dn_items);
            }
        }
        batches.push((i0, gu_items.len() - i0, None));
        let mut k = pump.next_use;
        while k < pump.groups.len() && pump.groups[k].0 == il {
            let i0 = gu_items.len();
            let rs = k % pf.ring;
            for (j, &e) in pump.groups[k].1.iter().enumerate() {
                ensure!(slot_of[e] < 0, "layer {il}: expert {e} became resident during the prompt");
                if cnt[e] > 0 {
                    push(e, pf.stage + ((rs * pf.group + j) * pf.stage_blob) as u64, &mut gu_items, &mut dn_items);
                }
            }
            batches.push((i0, gu_items.len() - i0, Some(k)));
            k += 1;
        }
        ensure!(gu_items.len() <= pf.max_items, "{} work items", gu_items.len());
        self.dev.htod(pf.off, &off)?;
        self.dev.memset(pf.cur, 0, g.n_exp * 4)?;
        self.dev.launch("ling_pick_scatter", ((nq as u32).div_ceil(256), 1, 1), 256, 0,
                        &[A::P(pf.rid), A::I(nq as i32), A::I(nr as i32), A::P(pf.off), A::P(pf.cur), A::P(pf.slot), A::P(pf.tok)])?;
        self.dev.htod(pf.work, as_bytes(&gu_items))?;
        self.dev.htod(pf.work_dn, as_bytes(&dn_items))?;
        for (i0, ni, grp) in batches {
            if let Some(kk) = grp {
                self.dev.wait_event(None, pf.ev_copied[kk % pf.ring])?;
            }
            if ni > 0 {
                let (kg, smg) = self.expert_gemm(m.tg)?;
                self.dev.launch(&kg, ((2 * eff).div_ceil(128) as u32, ni as u32, 1), 256, smg,
                                &[A::P(pf.work + (i0 * 16) as u64), A::P(pf.xh), A::P(pf.gu), A::I((2 * eff) as i32), A::I(h as i32),
                                  A::L(m.g_row as i64), A::P(pf.tok)])?;
                self.dev.launch("ling_swiglu_items", (96, ni as u32, 1), 256, 0,
                                &[A::P(pf.work + (i0 * 16) as u64), A::P(pf.gu), A::I(eff as i32), A::F(exp_lim), A::P(pf.hh)])?;
                let (kd, smd) = self.expert_gemm(m.td)?;
                self.dev.launch(&kd, (h.div_ceil(128) as u32, ni as u32, 1), 256, smd,
                                &[A::P(pf.work_dn + (i0 * 16) as u64), A::P(pf.hh), A::P(pf.yd), A::I(h as i32), A::I(eff as i32),
                                  A::L(m.d_row as i64), A::P(0)])?;
            }
            if let Some(kk) = grp {
                self.dev.record(pf.ev_freed[kk % pf.ring], None)?;
                pump.next_use = kk + 1;
                // the slot is free once this group's downs ran: enqueue the copy that reuses it
                if pump.next_copy < pump.groups.len() {
                    self.pump_copy(pump)?;
                }
            }
        }
        self.dev.launch("ling_combine", (h.div_ceil(256) as u32, c as u32, 1), 256, 0,
                        &[A::P(pf.yd), A::P(pf.slot), A::P(pf.rw), A::I(nr as i32), A::I(h as i32), A::P(pf.y), A::I(0)])?;
        // the shared expert (xh still holds the normed input)
        self.gemm(&m.sh_g, pf.xh, c, pf.fg)?;
        self.gemm(&m.sh_u, pf.xh, c, pf.fu)?;
        self.swiglu(pf.fg, pf.fu, c * eff, sh_lim, pf.fg)?;
        self.to_f16(pf.fg, c * eff, pf.xh)?;
        self.gemm(&m.sh_d, pf.xh, c, pf.fu)?;
        self.add(pf.y, pf.fu, c * h)
    }
}
