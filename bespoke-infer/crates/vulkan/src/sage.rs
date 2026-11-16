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

struct Pipes {
    rot_in: Pipe,
    gemv: Pipe,
    rot_out: Pipe,
    dense: Pipe,
    conv4: Pipe,
    gdn: Pipe,
    attn_prep: Pipe,
    attn_partial: Pipe,
    attn_merge: Pipe,
    rmsnorm: Pipe,
    argmax: Pipe,
    sp_meta: Pipe,
    sp_score: Pipe,
    sp_topk: Pipe,
    sp_partial: Pipe,
    sp_tail: Pipe,
    route: Pipe,
    gu_out: Pipe,
    moe_out: Pipe,
    p_rot_in: Pipe,
    p_gemm: Pipe,
    p_gemv_rows: Pipe,
    p_rot_out: Pipe,
    p_dense: Pipe,
    p_conv: Pipe,
    p_gdn: Pipe,
    p_attn_prep: Pipe,
    p_attn: Pipe,
    p_attn_qt: Pipe,
    p_combine: Pipe,
    p_build: Pipe,
    embed: Pipe,
    copy: Pipe,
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
    Attn { qkv: Batch, qn: Slice, kn: Slice, kc: Slice, vc: Slice, vs: Slice, o: Batch, sp: Option<SpMeta> },
}

/// Sparse-attention page statistics for one layer (JunkInfer attn_meta layout, dim-major f16 pairs).
struct SpMeta {
    mu: Slice,
    vr: Slice,
    vm: Slice,
    cn: Slice,
    pages: usize,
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
    _ck: &'a Checkpoint,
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
    /// KV slots actually allocated (<= max_ctx). Kept separate from `max_ctx` so that a large declared context does
    /// not force a multi-gigabyte eager KV allocation, which would evict experts to host memory. Expert weights read
    /// over PCIe cost ~42x what the same bytes cost in VRAM, so KV capacity is the single most expensive thing to
    /// over-allocate during prefill.
    kv_cap: usize,
    pub tokens: Vec<u32>,
    pub expert_vram: usize,
    pub expert_host: usize,
    /// Routing counts [layer][expert] over every step, and how many selections hit VRAM-resident experts.
    pub route_counts: Vec<Vec<u64>>,
    pub route_hits: u64,
    resident: Vec<Vec<bool>>,
    /// Per-(layer, expert) use counts that ordered the placement (empty: index order).
    counts: Vec<Vec<f64>>,
    pf: Option<PrefillBufs>,
    /// Micro-batch size chosen once at first prefill (see `ubatch`).
    pf_u: Option<usize>,
    /// BF16 embedding table in host memory (GTT), gathered on the GPU; token ids for the gather.
    embed: Slice,
    ids: Slice,
    /// Recurrent-state checkpoints in GTT: (position, tokens up to it, slot). At most `MAX_SNAPSHOTS`, oldest reused.
    snaps: Vec<(usize, Slice)>,
    pub spec: StageSpec,
    /// Hidden rows out of a stage without the head (readback).
    hout: Slice,
    /// MTP draft head (last stage only; `None` when the checkpoint has no `mtp.*` tensors).
    mtp: Option<Mtp>,
    /// Set to the row count for one verify pass: the prefill path then writes every row's logits and its argmax.
    verify_rows: usize,
    verify_logits: Slice,
    verify_out: Slice,
    /// VRAM slot holding the GDN state for speculation rewinds.
    sstate: Option<Slice>,
    /// Sparse decode: per-page scores, the selection list, and the budget knobs (SAGE_SPARSE_* env).
    sp_score: Slice,
    sp_sel: Slice,
    sp_on: bool,
    sp_stage: usize,
    sp_tail_on: bool,
    sp_frac: f32,
    sp_min: usize,
    /// Keep at least this many keys regardless of the fraction (JunkInfer's `JI_SPARSE` floor, 64k by default). Below
    /// that context the sparse path selects every page, so it costs nothing in quality.
    sp_min_keys: usize,
    sp_sink: usize,
    sp_recent: usize,
    mtp_in: Slice,
    mtp_y: Slice,
    mtp_qkv: Slice,
    mtp_logits: Slice,
}

/// MTP draft head (`mtp.*`): fc over [RMSNorm(h); RMSNorm(embed(x))], then one attention + MoE layer, then the head.
struct Mtp {
    fc: Batch,
    qkv: Batch,
    o: Batch,
    pre_e: Slice,
    pre_h: Slice,
    in_norm: Slice,
    post_norm: Slice,
    norm: Slice,
    qn: Slice,
    kn: Slice,
    kc: Slice,
    vc: Slice,
    vs: Slice,
    router_w: Slice,
    tmpl: Slice,
}

/// What a pipeline stage holds.
#[derive(Clone, Debug)]
pub struct StageSpec {
    pub layers: std::ops::Range<usize>,
    pub embed: bool,
    pub head: bool,
}

const MAX_SNAPSHOTS: usize = 4;

/// Prefill scratch for micro-batches of `u` tokens (allocated on first use).
struct PrefillBufs {
    u: usize,
    h: Slice,
    xr: Slice,
    yraw: Slice,
    y: Slice,
    conv: Slice,
    ab: Slice,
    mix: Slice,
    q: Slice,
    gate: Slice,
    rope: Slice,
    rlog: Slice,
    act: Slice,
    down: Slice,
    rows: Slice,
    wts: Slice,
    combined_counts: Slice,
    maps: Slice,
    works: Slice,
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
    /// Whole model on one device.
    pub fn new(ck: &'a Checkpoint, cfg: Config, gpu: &str, expert_vram_bytes: usize, max_ctx: usize, counts: Option<Vec<Vec<f64>>>) -> Result<Self> {
        let all = StageSpec { layers: 0..cfg.num_hidden_layers, embed: true, head: true };
        Self::new_stage(ck, cfg, gpu, expert_vram_bytes, max_ctx, counts, all)
    }

    /// One pipeline stage: `spec.layers` of the model, with the embedding and / or the head. `counts[l][e]`
    /// (routing frequencies over all layers, optional) picks which of the stage's experts go to VRAM: hottest
    /// first, across its layers.
    pub fn new_stage(
        ck: &'a Checkpoint,
        cfg: Config,
        gpu: &str,
        expert_vram_bytes: usize,
        max_ctx: usize,
        counts: Option<Vec<Vec<f64>>>,
        spec: StageSpec,
    ) -> Result<Self> {
        ensure!(spec.layers.end <= cfg.num_hidden_layers && !spec.layers.is_empty(), "stage layers {:?}", spec.layers);
        let nl = spec.layers.len();
        let counts = counts.map(|c| c[spec.layers.clone()].to_vec());
        ensure!(cfg.is_qwen35(), "SageEngine needs qwen3_5_moe_text, got {}", cfg.model_type);
        ensure!(cfg.num_attention_heads == 8 * cfg.num_key_value_heads, "attention kernel assumes 8 q heads per kv head");
        ensure!(cfg.head_dim == 256 && cfg.linear_key_head_dim == 128 && cfg.linear_value_head_dim == 128, "head dims");
        ensure!(cfg.linear_conv_kernel_dim == 4 && cfg.num_experts <= 256 && cfg.num_experts % 32 == 0 && cfg.num_experts_per_tok < 16, "shape");
        let vk = Vk::new(gpu)?;
        // Physical KV capacity. SAGE_KV_CAP bounds it below `max_ctx`; the logical context limit is unchanged, and a
        // sequence that would exceed the capacity is rejected with a clear message rather than corrupting the cache.
        let kv_cap = std::env::var("SAGE_KV_CAP")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|v| v.clamp(4096, max_ctx))
            .unwrap_or_else(|| max_ctx.min(8192));
        let gcn = vk.subgroup_size == 64;
        let sgsz = vk.subgroup_size;
        let p = |name: &'static str, file: &str, push: u32| {
            let spv = spirv::get(file, gcn).ok_or_else(|| anyhow::anyhow!("shader {file} not built"))?;
            vk.pipe(name, spv, push, sgsz)
        };
        let pipes = Pipes {
            rot_in: p("rot_in", "exl3_rot_in", 64)?,
            gemv: p("gemv", "exl3_gemv", 40)?,
            rot_out: p("rot_out", "exl3_rot_out", 48)?,
            dense: p("dense", "dense_gemv", 48)?,
            conv4: p("conv4", "conv4", 40)?,
            gdn: p("gdn", "gdn", 80)?,
            attn_prep: p("attn_prep", "attn_prep", 112)?,
            attn_partial: p("attn_partial", "attn_partial", 72)?,
            attn_merge: p("attn_merge", "attn_merge", 52)?,
            rmsnorm: p("rmsnorm", "rmsnorm", 40)?,
            argmax: p("argmax", "argmax", 20)?,
            sp_meta: p("sp_meta", "sp_meta", 72)?,
            sp_score: p("sp_score", "sp_score", 64)?,
            sp_topk: p("sp_topk", "sp_topk", 40)?,
            sp_partial: p("sp_partial", "sp_partial", 88)?,
            sp_tail: p("sp_tail", "sp_tail", 96)?,
            route: p("route", "route", 60)?,
            gu_out: p("gu_out", "gu_out", 48)?,
            moe_out: p("moe_out", "moe_out", 64)?,
            p_rot_in: p("p_rot_in", "p_rot_in", 64)?,
            p_gemm: p("p_gemm", "p_gemm", 48)?,
            p_gemv_rows: p("p_gemv_rows", "p_gemv_rows", 48)?,
            p_rot_out: p("p_rot_out", "p_rot_out", 48)?,
            p_dense: p("p_dense", "p_dense", 64)?,
            p_conv: p("p_conv", "p_conv_seq", 48)?,
            p_gdn: p("p_gdn", "p_gdn_seq", 96)?,
            p_attn_prep: p("p_attn_prep", "p_attn_prep", 120)?,
            p_attn: p("p_attn", "p_attn", 64)?,
            p_attn_qt: p("p_attn_qt", "p_attn_qt", 68)?,
            p_combine: p("p_combine", "p_combine", 48)?,
            p_build: p("p_build", "p_build", 64)?,
            embed: p("embed", "embed", 32)?,
            copy: p("copy", "copy", 24)?,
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
                ensure!(c.len() == nl && c.iter().all(|r| r.len() == ne), "expert counts shape");
                let mut all: Vec<(f64, usize, usize)> =
                    (0..nl).flat_map(|l| (0..ne).map(move |e| (l, e))).map(|(l, e)| (c[l][e], l, e)).collect();
                all.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then((a.1, a.2).cmp(&(b.1, b.2))));
                let mut r = vec![vec![false; ne]; nl];
                for &(_, l, e) in all.iter().take(n_vram) {
                    r[l][e] = true;
                }
                r
            }
            None => {
                let per = (n_vram / nl).min(ne);
                (0..nl).map(|_| (0..ne).map(|e| e < per).collect()).collect()
            }
        };
        let sparse_on = std::env::var("SAGE_SPARSE").map(|v| v != "0").unwrap_or(false);
        let mut layers = vec![];
        for l in spec.layers.clone() {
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
                // KV cache (stage S4): K f16 (2 bytes/dim), V int8 (1 byte/dim) with one f32 scale per 32 dims.
                let kc = dev.alloc(&vk, kv_cap * nkv * hd * 2)?;
                let vc = dev.alloc(&vk, kv_cap * nkv * hd)?;
                let vs = dev.alloc(&vk, kv_cap * nkv * (hd / 32) * 4)?;
                let sp = if sparse_on {
                    let pages = kv_cap.div_ceil(32);
                    Some(SpMeta {
                        mu: dev.alloc(&vk, 128 * pages * 4)?,
                        vr: dev.alloc(&vk, 128 * pages * 4)?,
                        vm: dev.alloc(&vk, 128 * pages * 4)?,
                        cn: dev.alloc(&vk, pages * 4)?,
                        pages,
                    })
                } else {
                    None
                };
                Mixer::Attn {
                    qkv,
                    qn: f32_dev(&mut dev, &vk, &format!("{ap}.q_norm.weight"))?,
                    kn: f32_dev(&mut dev, &vk, &format!("{ap}.k_norm.weight"))?,
                    kc,
                    vc,
                    vs,
                    o,
                    sp,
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
                let ab: Vec<half::f16> = b.iter().chain(&a).map(|&v| half::f16::from_f32(v)).collect();
                let ab_w = dev.alloc(&vk, ab.len() * 2)?;
                ab_w.write(0, &ab);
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
            let rws: Vec<half::f16> = rw.iter().chain(&sw).map(|&v| half::f16::from_f32(v)).collect();
            let router_w = dev.alloc(&vk, rws.len() * 2)?;
            router_w.write(0, &rws);
            // Shared expert now; routed experts after every dense weight and buffer (load_experts), so that if VRAM
            // runs short it is experts, not the dense path, that end up somewhere slow.
            let tmpl = dev.alloc(&vk, (ne + 1) * 3 * DESC_BYTES)?;
            for (j, proj) in ["gate_proj", "up_proj", "down_proj"].iter().enumerate() {
                let d = lin_up(&mut dev, &vk, &format!("{mp}.shared_expert.{proj}"), 0, 0)?;
                tmpl.write_bytes((ne * 3 + j) * DESC_BYTES, &d);
            }
            layers.push(Layer { in_norm, post_norm, mixer, router_w, tmpl });
        }
        // MTP draft head: only the stage that owns the head drafts, and only when the checkpoint has the tensors.
        let mtp = if spec.head && ck.tensor("mtp.fc.mul1").is_ok() {
            let (rw, _) = ck.f32s("mtp.layers.0.mlp.gate.weight")?;
            let (sw, _) = ck.f32s("mtp.layers.0.mlp.shared_expert_gate.weight")?;
            let rws: Vec<half::f16> = rw.iter().chain(&sw).map(|&v| half::f16::from_f32(v)).collect();
            let router_w = dev.alloc(&vk, rws.len() * 2)?;
            router_w.write(0, &rws);
            let tmpl = dev.alloc(&vk, (ne + 1) * 3 * DESC_BYTES)?;
            for (j, proj) in ["gate_proj", "up_proj", "down_proj"].iter().enumerate() {
                let d = lin_up(&mut dev, &vk, &format!("mtp.layers.0.mlp.shared_expert.{proj}"), 0, 0)?;
                tmpl.write_bytes((ne * 3 + j) * DESC_BYTES, &d);
            }
            // The 256 MTP experts follow the same admission rule as the main ones: VRAM while the heap allows.
            let margin = 512u64 << 20;
            for e_ in 0..ne {
                let room = match vk.device_heap_usage() {
                    Some((used, budget)) => used + margin * 4 < budget,
                    None => true,
                };
                let arena = if room { &mut dev } else { &mut host };
                for (j, proj) in ["gate_proj", "up_proj", "down_proj"].iter().enumerate() {
                    let lin = ck.exl3(&format!("mtp.layers.0.mlp.experts.{e_}.{proj}"))?;
                    let t = arena.alloc(&vk, lin.trellis.len() * 2)?;
                    t.write(0, &lin.trellis[..]);
                    let su = arena.alloc(&vk, lin.suh.len() * 2)?;
                    su.write(0, &lin.suh[..]);
                    let sv = arena.alloc(&vk, lin.svh.len() * 2)?;
                    sv.write(0, &lin.svh[..]);
                    tmpl.write_bytes((e_ * 3 + j) * DESC_BYTES, &desc_bytes(t.addr, su.addr, sv.addr, &lin, 0, 0));
                }
            }
            let a = "mtp.layers.0.self_attn";
            let q = lin_up(&mut dev, &vk, &format!("{a}.q_proj"), 0, 0)?;
            let kk = lin_up(&mut dev, &vk, &format!("{a}.k_proj"), 0, 1)?;
            let vv = lin_up(&mut dev, &vk, &format!("{a}.v_proj"), 0, 2)?;
            let mqkv = batch(&mut dev, &vk, &[(q, hid, nh * 2 * hd), (kk, hid, nkv * hd), (vv, hid, nkv * hd)])?;
            let mo_lin = lin_up(&mut dev, &vk, &format!("{a}.o_proj"), 0, 0)?;
            let mo = batch(&mut dev, &vk, &[(mo_lin, nh * hd, hid)])?;
            let fc_lin = lin_up(&mut dev, &vk, "mtp.fc", 0, 0)?;
            let mfc = batch(&mut dev, &vk, &[(fc_lin, 2 * hid, hid)])?;
            Some(Mtp {
                fc: mfc,
                qkv: mqkv,
                o: mo,
                pre_e: f32_dev(&mut dev, &vk, "mtp.pre_fc_norm_embedding.weight")?,
                pre_h: f32_dev(&mut dev, &vk, "mtp.pre_fc_norm_hidden.weight")?,
                in_norm: f32_dev(&mut dev, &vk, "mtp.layers.0.input_layernorm.weight")?,
                post_norm: f32_dev(&mut dev, &vk, "mtp.layers.0.post_attention_layernorm.weight")?,
                norm: f32_dev(&mut dev, &vk, "mtp.norm.weight")?,
                qn: f32_dev(&mut dev, &vk, &format!("{a}.q_norm.weight"))?,
                kn: f32_dev(&mut dev, &vk, &format!("{a}.k_norm.weight"))?,
                kc: dev.alloc(&vk, kv_cap * nkv * hd * 2)?,
                vc: dev.alloc(&vk, kv_cap * nkv * hd)?,
                vs: dev.alloc(&vk, kv_cap * nkv * (hd / 32) * 4)?,
                router_w,
                tmpl,
            })
        } else {
            None
        };
        let mtp_in = dev.alloc(&vk, 2 * hid * 4)?;
        let mtp_y = dev.alloc(&vk, hid * 4)?;
        let mtp_qkv = dev.alloc(&vk, 3 * (nh * 2 * hd).max(2 * nkv * hd) * 4)?;
        let mtp_logits = rb.alloc(&vk, cfg.vocab_size * 4)?;
        let verify_logits = dev.alloc(&vk, 8 * cfg.vocab_size * 4)?;
        let verify_out = rb.alloc(&vk, 8 * 4)?;
        let sp_score = dev.alloc(&vk, (nkv * kv_cap.div_ceil(32) * 16).max(16) * 4)?;
        let sp_sel = dev.alloc(&vk, (nkv * (kv_cap.div_ceil(32) + 1)).max(8) * 4)?;
        let final_norm = f32_dev(&mut dev, &vk, &format!("{P}.norm.weight"))?;
        let embed = if spec.embed {
            let et = ck.tensor(&format!("{P}.embed_tokens.weight"))?;
            ensure!(et.dtype() == safetensors::Dtype::BF16 && et.shape() == [cfg.vocab_size, hid], "embedding {:?} {:?}", et.dtype(), et.shape());
            let embed = host.alloc(&vk, et.data().len())?;
            embed.write_bytes(0, et.data());
            embed
        } else {
            host.alloc(&vk, 16)?
        };
        let ids = dev.alloc(&vk, 4 * 4096)?;
        ids.zero();
        let head = if spec.head {
            let hd_ = lin_up(&mut dev, &vk, "lm_head", 0, 0)?;
            batch(&mut dev, &vk, &[(hd_, hid, cfg.vocab_size)])?
        } else {
            Batch { desc: 0, n: 0, k_max: 0, n_max: 0 }
        };
        let hout = rb.alloc(&vk, 4096 * hid * 4)?;

        let f = |dev: &mut Arena, n: usize| dev.alloc(&vk, n * 4);
        let ych = (2 * kd + vd).max(nh * 2 * hd);
        let sp_pages = kv_cap.div_ceil(32);
        // Sparse decode keeps one partial per selected page (plus tail batches), which outgrows the dense 64-key chunks.
        let nch = kv_cap.div_ceil(64).max(if sparse_on { sp_pages + sp_pages.div_ceil(256) } else { 0 });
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
            idx: {
                let s = f(&mut dev, 16 * cfg.num_hidden_layers)?;
                s.zero();
                s
            },
            act: f(&mut dev, (k + 1) * inter)?,
            xr: f(&mut dev, 1 << 16)?,
            part: f(&mut dev, 1 << 22)?,
            logits: rb.alloc(&vk, cfg.vocab_size * 4)?,
            rec: Rec::new(&vk)?,
            vk,
            dev,
            host,
            rb,
            _ck: ck,
            pipes,
            layers,
            final_norm,
            head,
            cfg: cfg.clone(),
            kv_cap,
            max_ctx,
            tokens: vec![],
            expert_vram: 0,
            expert_host: 0,
            route_counts: vec![vec![0; ne]; nl],
            route_hits: 0,
            resident,
            counts: counts.clone().unwrap_or_default(),
            pf: None,
            pf_u: None,
            embed,
            ids,
            snaps: vec![],
            spec,
            hout,
            mtp,
            mtp_in,
            mtp_y,
            mtp_qkv,
            mtp_logits,
            verify_rows: 0,
            verify_logits,
            verify_out,
            sstate: None,
            sp_score,
            sp_sel,
            sp_on: sparse_on,
            sp_stage: std::env::var("SAGE_SP_STAGE").ok().and_then(|v| v.parse().ok()).unwrap_or(9),
            sp_tail_on: std::env::var("SAGE_SP_TAIL").map(|v| v != "0").unwrap_or(false),
            sp_frac: std::env::var("SAGE_SP_FRAC").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0),
            sp_min: std::env::var("SAGE_SP_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(0),
            sp_min_keys: std::env::var("SAGE_SP_MIN_KEYS").ok().and_then(|v| v.parse().ok()).unwrap_or(65_536),
            sp_sink: std::env::var("SAGE_SP_SINK").ok().and_then(|v| v.parse().ok()).unwrap_or(1),
            sp_recent: std::env::var("SAGE_SP_RECENT").ok().and_then(|v| v.parse().ok()).unwrap_or(4),
        };
        let mut e = e;
        e.load_experts()?;
        e.check_vram();
        Ok(e)
    }

    /// Routed experts of every layer: VRAM-resident ones first (hottest placement from `resident`), then the rest
    /// in host memory.
    fn load_experts(&mut self) -> Result<()> {
        let ne = self.cfg.num_experts;
        // Hottest first: when the device heap runs short mid-load, the experts that fall to host memory are the
        // coldest ones. `expert_vram_bytes` is an upper bound, not a demand — silently over-subscribing the heap makes
        // the driver page buffers to system memory and every read of them costs PCIe.
        let mut order: Vec<(usize, usize)> = (0..self.layers.len()).flat_map(|li| (0..ne).map(move |e| (li, e))).collect();
        if self.counts.is_empty() {
            order.sort_by_key(|(li, e)| (*li, *e));
        } else {
            order.sort_by(|a, b| self.counts[a.0][a.1].partial_cmp(&self.counts[b.0][b.1]).unwrap().reverse().then(a.cmp(b)));
        }
        let margin = 512u64 << 20;
        for (li, e) in order {
            let l = self.spec.layers.start + li;
            let room = match self.vk.device_heap_usage() {
                Some((used, budget)) => used + margin < budget,
                None => self.resident[li][e],
            };
            let pass_vram = self.resident[li][e] && room;
            for (j, proj) in ["gate_proj", "up_proj", "down_proj"].iter().enumerate() {
                let lin = self._ck.exl3(&format!("{P}.layers.{l}.mlp.experts.{e}.{proj}"))?;
                let arena = if pass_vram { &mut self.dev } else { &mut self.host };
                let t = arena.alloc(&self.vk, lin.trellis.len() * 2)?;
                t.write(0, &lin.trellis[..]);
                let su = arena.alloc(&self.vk, lin.suh.len() * 2)?;
                su.write(0, &lin.suh[..]);
                let sv = arena.alloc(&self.vk, lin.svh.len() * 2)?;
                sv.write(0, &lin.svh[..]);
                self.layers[li].tmpl.write_bytes((e * 3 + j) * DESC_BYTES, &desc_bytes(t.addr, su.addr, sv.addr, &lin, 0, 0));
            }
            if pass_vram {
                self.expert_vram += 1;
            } else {
                self.expert_host += 1;
            }
        }
        Ok(())
    }

    /// Warn when the device heap is over its budget (the kernel driver then moves buffers to system memory
    /// silently, and reads from them run at PCIe speed).
    fn check_vram(&self) {
        if let Some((usage, budget)) = self.vk.device_heap_usage() {
            let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
            eprintln!("[sage] {}: VRAM {:.2} / {:.2} GiB (budget)", self.vk.name, gib(usage), gib(budget));
            if usage > budget {
                eprintln!("[sage] WARNING: VRAM over budget on {} — lower the expert budget", self.vk.name);
            }
        }
    }

    /// Record a copy of `n` floats (u32 words) src → dst.
    fn copy_rows(&mut self, src: u64, dst: u64, n: usize) {
        let groups = (n as u32).div_ceil(256);
        self.rec.dispatch(&self.vk, &self.pipes.copy, &Push::new().ptr(src).ptr(dst).u(n as u32), (groups.min(65535), groups.div_ceil(65535), 1));
    }

    /// Recurrent state (conv + GDN state of every linear-attention layer) as (address, bytes) pieces.
    fn state_pieces(&self) -> Vec<(u64, usize)> {
        let mut v = vec![];
        for l in &self.layers {
            if let Mixer::Gdn { conv_state, s, .. } = &l.mixer {
                v.push((conv_state.addr, conv_state.bytes));
                v.push((s.addr, s.bytes));
            }
        }
        v
    }

    fn copy_pieces(&mut self, slot: u64, to_slot: bool) -> Result<()> {
        let pieces = self.state_pieces();
        self.rec.begin(&self.vk)?;
        let mut off = 0u64;
        for (a, b) in pieces {
            let n = (b / 4) as u32;
            let (src, dst) = if to_slot { (a, slot + off) } else { (slot + off, a) };
            let groups = n.div_ceil(256);
            self.rec.dispatch(&self.vk, &self.pipes.copy, &Push::new().ptr(src).ptr(dst).u(n), (groups.min(65535), groups.div_ceil(65535), 1));
            off += b as u64;
        }
        self.rec.run(&self.vk)
    }

    /// Checkpoint the recurrent state at the current position (attention KV needs none: positions are kept).
    pub fn snapshot(&mut self) -> Result<()> {
        let pos = self.tokens.len();
        if self.snaps.iter().any(|(p, _)| *p == pos) {
            return Ok(());
        }
        let bytes: usize = self.state_pieces().iter().map(|p| p.1).sum();
        let slot = if self.snaps.len() < MAX_SNAPSHOTS {
            self.host.alloc(&self.vk, bytes)?
        } else {
            self.snaps.remove(0).1
        };
        self.copy_pieces(slot.addr, true)?;
        self.snaps.push((pos, slot));
        Ok(())
    }

    /// Snapshot positions currently held (the prompt cache's key).
    pub fn snap_positions(&self) -> Vec<usize> {
        self.snaps.iter().map(|(p, _)| *p).collect()
    }

    /// The recurrent-state bytes of the snapshot at `pos`, for the shell's prompt cache.
    pub fn export_snap(&self, pos: usize) -> Option<Vec<u8>> {
        let (_, s) = self.snaps.iter().find(|(p, _)| *p == pos)?;
        // SAFETY: the slot is host-visible memory this arena owns, `bytes` long, and is not written here.
        Some(unsafe { std::slice::from_raw_parts(s.ptr, s.bytes) }.to_vec())
    }

    /// Install a snapshot at `pos` from bytes written by `export_snap` (same model, same layer shapes).
    pub fn import_snap(&mut self, pos: usize, data: &[u8]) -> Result<()> {
        self.snaps.retain(|(p, _)| *p != pos);
        let slot = self.host.alloc(&self.vk, data.len())?;
        ensure!(slot.bytes == data.len(), "state slot {} != {} bytes", slot.bytes, data.len());
        slot.write_bytes(0, data);
        self.snaps.push((pos, slot));
        self.snaps.sort_by_key(|(p, _)| *p);
        Ok(())
    }

    /// Drop every sequence-state snapshot.
    pub fn clear_snaps(&mut self) {
        self.snaps.clear();
    }

    /// Restore the latest checkpoint at a position <= `max_pos` whose tokens are a prefix of `prompt`; returns the
    /// position consumed (0: nothing usable, the engine is reset).
    pub fn restore(&mut self, prompt: &[u32], max_pos: usize) -> Result<usize> {
        let best = self
            .snaps
            .iter()
            .enumerate()
            .filter(|(_, (p, _))| *p <= max_pos && *p <= self.tokens.len() && self.tokens[..*p] == prompt[..*p])
            .max_by_key(|(_, (p, _))| *p)
            .map(|(i, (p, s))| (i, *p, *s));
        match best {
            Some((_, p, slot)) if p > 0 => {
                self.copy_pieces(slot.addr, false)?;
                self.tokens.truncate(p);
                // Snapshots beyond p describe a different continuation now.
                self.snaps.retain(|(q, _)| *q <= p);
                Ok(p)
            }
            _ => {
                self.reset();
                Ok(0)
            }
        }
    }

    pub fn reset(&mut self) {
        for l in &self.layers {
            if let Mixer::Gdn { conv_state, s, .. } = &l.mixer {
                conv_state.zero();
                s.zero();
            }
        }
        self.tokens.clear();
        self.snaps.clear(); // the KV cache is about to be overwritten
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


    /// f16 dense mat-vec; `norm` = (1+w) RMSNorm weights applied to x on the fly.
    fn dense(&mut self, w: u64, x: u64, y: u64, n_out: usize, n_in: usize, norm: Option<u64>) {
        let eps = self.cfg.rms_norm_eps as f32;
        self.rec.dispatch(
            &self.vk,
            &self.pipes.dense,
            &Push::new().ptr(w).ptr(x).ptr(y).ptr(norm.unwrap_or(0)).i(n_out as i32).i(n_in as i32).i(norm.is_some() as i32).f(eps),
            (n_out.div_ceil(8) as u32, 1, 1),
        );
    }


    /// Consume `token` at the next position; return the logits for the following one.
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>> {
        self.step_stage(token, None)
    }

    /// One decode step of this stage: input = the embedding of `token` (first stage) or `hidden` from the previous
    /// stage; output = logits (last stage) or the hidden state.
    /// Grow the KV cache so it holds at least `need` slots. The cache is allocated small and grown to what the
    /// sequence actually reaches, because a 262k eager allocation costs 4.19 GB and evicts experts to host memory,
    /// where reads run at 12.4 GB/s instead of 519 GB/s. Old buffers are left to the arena (bump allocator, no
    /// per-slice free): growth jumps straight to the size needed, so at most one previous generation is stranded.
    fn kv_grow(&mut self, need: usize) -> Result<()> {
        if need <= self.kv_cap {
            return Ok(());
        }
        let cap = need.next_power_of_two().min(self.max_ctx);
        ensure!(cap >= need, "sequence needs {need} KV slots but max_ctx is {}", self.max_ctx);
        let (nkv, hd) = (self.cfg.num_key_value_heads, self.cfg.head_dim);
        let live = self.tokens.len().min(self.kv_cap);
        // Refuse before allocating rather than blocking in the driver: growing KV competes with expert weights that
        // are already resident, and vkAllocateMemory can wait forever instead of returning an error.
        {
            let n_attn = self.layers.iter().filter(|l| matches!(&l.mixer, Mixer::Attn { .. })).count();
            let want = n_attn as u64
                * (cap as u64 * nkv as u64 * hd as u64 * 2
                    + cap as u64 * nkv as u64 * hd as u64
                    + cap as u64 * nkv as u64 * (hd as u64 / 32) * 4);
            if let Some((used, budget)) = self.vk.device_heap_usage() {
                let free = budget.saturating_sub(used);
                ensure!(want <= free,
                    "growing the KV cache to {cap} slots needs {} MB but only {} MB of VRAM is free; lower --expert-gib or set SAGE_KV_CAP",
                    want >> 20, free >> 20);
            }
        }
        {
            let SageEngine { dev, vk, layers, .. } = self;
            let attn: Vec<usize> = (0..layers.len())
                .filter(|&l| matches!(&layers[l].mixer, Mixer::Attn { .. }))
                .collect();
            for l in attn {
                let (ok, ov, os) = match &layers[l].mixer {
                    Mixer::Attn { kc, vc, vs, .. } => (*kc, *vc, *vs),
                    Mixer::Gdn { .. } => unreachable!(),
                };
                let nk = dev.alloc(vk, cap * nkv * hd * 2).context("growing KV cache (K)")?;
                let nv = dev.alloc(vk, cap * nkv * hd).context("growing KV cache (V)")?;
                let ns = dev.alloc(vk, cap * nkv * (hd / 32) * 4).context("growing KV cache (scales)")?;
                if live > 0 {
                    nk.write_bytes(0, &ok.read::<u8>(0, live * nkv * hd * 2));
                    nv.write_bytes(0, &ov.read::<u8>(0, live * nkv * hd));
                    ns.write_bytes(0, &os.read::<u8>(0, live * nkv * (hd / 32) * 4));
                }
                if let Mixer::Attn { kc, vc, vs, .. } = &mut layers[l].mixer {
                    *kc = nk; *vc = nv; *vs = ns;
                }
            }
        }
        self.kv_cap = cap;
        Ok(())
    }

    pub fn step_stage(&mut self, token: u32, hidden: Option<&[f32]>) -> Result<Vec<f32>> {
        let pos = self.tokens.len();
        ensure!(pos < self.max_ctx, "context full ({})", self.max_ctx);
        self.kv_grow(pos + 1)?;
        ensure!(pos < self.kv_cap, "KV capacity {} reached; raise SAGE_KV_CAP", self.kv_cap);
        let c = self.cfg.clone();
        let hid = c.hidden_size;
        self.ids.write(0, &[token as i32]);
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
        if !self.spec.embed {
            let x = hidden.ok_or_else(|| anyhow::anyhow!("stage without embedding needs the hidden input"))?;
            self.h.write(0, &x[..hid]);
        }
        self.rec.begin(&self.vk)?;
        if self.spec.embed {
            self.rec.dispatch(&self.vk, &self.pipes.embed, &Push::new().ptr(self.embed.addr).ptr(self.ids.addr).ptr(self.h.addr).i(hid as i32), ((hid / 256) as u32, 1, 1));
        }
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
                    self.dense(ab_w, xn, self.ab.addr, 2 * nv, hid, None);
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
                Mixer::Attn { qkv, qn, kn, kc, vc, vs, o, sp } => {
                    let spv = sp.as_ref().map(|s| (s.mu.addr, s.vr.addr, s.vm.addr, s.cn.addr, s.pages));
                    let (qkv, o) = (*qkv, *o);
                    let (qn, kn, kc, vc) = (qn.addr, kn.addr, kc.addr, vc.addr);
                    let vs = vs.addr;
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
                            .ptr(vs)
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
                    let slots = spv.and_then(|t| self.sparse_attn(t, kc, vc, vs, n, nkv, nh, hd, scale));
                    if slots.is_none() {
                        self.rec.dispatch(
                            &self.vk,
                            &self.pipes.attn_partial,
                            &Push::new()
                                .ptr(self.q.addr)
                                .ptr(kc)
                                .ptr(vc)
                                .ptr(vs)
                                .ptr(self.pm.addr)
                                .ptr(self.pl.addr)
                                .ptr(self.pacc.addr)
                                .i(nh as i32)
                                .i(nkv as i32)
                                .i(n as i32)
                                .f(scale),
                            (n.div_ceil(64) as u32, nkv as u32, 1),
                        );
                    }
                    self.rec.dispatch(
                        &self.vk,
                        &self.pipes.attn_merge,
                        &Push::new().ptr(self.pm.addr).ptr(self.pl.addr).ptr(self.pacc.addr).ptr(self.gate.addr).ptr(self.mix.addr)
                            .i(n as i32).i(slots.unwrap_or(n.div_ceil(64)) as i32),
                        (nh as u32, 1, 1),
                    );
                    self.exl3("gemv_attn_o", o, In { x: self.mix.addr, stride: nh * hd, norm: None }, Out::Add { y: h, stride: hid });
                }
            }
            // MoE
            self.dense(router_w, h, self.rlog.addr, ne + 1, hid, Some(post_norm));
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
                    .i(k as i32)
                    .i(1),
                (1, 1, 1),
            );
            let gu = Batch { desc: self.gu_desc.addr, n: 2 * k + 2, k_max: hid, n_max: inter };
            self.exl3("gemv_moe_gu", gu, In { x: h, stride: hid, norm: Some((post_norm, xn)) }, Out::GuAct { act: self.act.addr, rows: k + 1 });
            let dn = Batch { desc: self.dn_desc.addr, n: k + 1, k_max: inter, n_max: hid };
            let sg = self.rlog.addr + (ne * 4) as u64;
            self.exl3("gemv_moe_dn", dn, In { x: self.act.addr, stride: inter, norm: None }, Out::Moe { h, wts: self.wts.addr, sg, k });
        }
        let (h, xn, fnorm, head) = (self.h.addr, self.xn.addr, self.final_norm.addr, self.head);
        if self.spec.head {
            self.exl3("gemv_head", head, In { x: h, stride: hid, norm: Some((fnorm, xn)) }, Out::Write { y: self.logits.addr, stride: c.vocab_size });
        } else {
            self.copy_rows(h, self.hout.addr, hid);
        }
        self.rec.run(&self.vk)?;
        self.tokens.push(token);
        let ids: Vec<i32> = self.idx.read(0, 16 * self.layers.len());
        for l in 0..self.layers.len() {
            let n_exp = self.route_counts[l].len();
            for &e in &ids[l * 16..l * 16 + k] {
                // Expert ids come back from the GPU. Never trust them as indices: an id that was not written (the
                // router writes k per layer, the buffer holds 16) or a negative value cast to usize used to panic
                // here, or worse, corrupt a neighbour's counts.
                let ei = e as usize;
                if ei >= n_exp {
                    continue;
                }
                self.route_counts[l][ei] += 1;
                self.route_hits += self.resident[l][ei] as u64;
            }
        }
        if !self.spec.head {
            return Ok(self.hout.read::<f32>(0, hid));
        }
        if let Ok(path) = std::env::var("BESPOKE_SP_DUMP") {
            if pos == 33 {
                let pm = self.pm.read::<f32>(0, 16);
                let pl = self.pl.read::<f32>(0, 16);
                let acc = self.pacc.read::<f32>(0, 8);
                let mix = self.mix.read::<f32>(0, 64);
                let mut out = format!("pm={pm:?}\npl={pl:?}\nacc={acc:?}\n");
                out.push_str(&format!("mix={mix:?}\n"));
                std::fs::write(path, out).ok();
            }
        }
        Ok(self.logits.read::<f32>(0, c.vocab_size))
    }

    /// One MTP draft step: `tok` was consumed by the main model at `pos` (so `self.h` holds h_pos). Returns the head's
    /// logits for the next token. The MTP layer keeps its own KV, so call this at every position you intend to draft at.
    pub fn mtp_step(&mut self, tok: u32, pos: usize) -> Result<Vec<f32>> {
        self.mtp_step_h(tok, pos, None).map(|(l, _)| l)
    }

    /// As `mtp_step`, but with an explicit input hidden (chained drafts feed the head's own output back) and the head's
    /// output hidden returned alongside the logits.
    pub fn mtp_step_h(&mut self, tok: u32, pos: usize, hidden: Option<&[f32]>) -> Result<(Vec<f32>, Vec<f32>)> {
        if let Some(hv) = hidden {
            let hid = self.cfg.hidden_size;
            self.h.write(0, &hv[..hid]);
        }
        self.mtp_step_at(tok, pos, None)
    }

    /// Bring the head's KV level with positions `pos0 .. pos0+rows` of the last prefill: row `r` of the prefill hidden
    /// buffer is the h at position `pos0 + r`. Without this the head attends over a hole and drafts degrade.
    pub fn mtp_fill(&mut self, pos0: usize, rows: usize) -> Result<()> {
        if self.mtp.is_none() {
            return Ok(());
        }
        let hid = self.cfg.hidden_size;
        let base = self.pf.as_ref().map(|p| p.h.addr).ok_or_else(|| anyhow::anyhow!("mtp_fill: no prefill buffer"))?;
        for r in 0..rows {
            let tok = self.tokens[pos0 + r];
            self.mtp_step_at(tok, pos0 + r, Some(base + (r * hid * 4) as u64))?;
        }
        Ok(())
    }

    fn mtp_step_at(&mut self, tok: u32, pos: usize, hsrc: Option<u64>) -> Result<(Vec<f32>, Vec<f32>)> {
        ensure!(pos < self.max_ctx, "context full ({})", self.max_ctx);
        ensure!(pos < self.kv_cap, "KV capacity {} reached; raise SAGE_KV_CAP", self.kv_cap);
        let c = self.cfg.clone();
        let (hid, ne, k, inter) = (c.hidden_size, c.num_experts, c.num_experts_per_tok, c.moe_intermediate_size);
        let (nh, nkv, hd) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
        let rot = (hd as f64 * c.rope_parameters.partial_rotary_factor) as usize;
        let eps = c.rms_norm_eps as f32;
        let (fc, o, qkv) = {
            let m = self.mtp.as_ref().ok_or_else(|| anyhow::anyhow!("this checkpoint has no MTP head"))?;
            (m.fc, m.o, m.qkv)
        };
        let (pre_e, pre_h, in_norm, post_norm, norm_w, qn, kn, kc, vc, vs, router_w, tmpl) = {
            let m = self.mtp.as_ref().unwrap();
            (m.pre_e.addr, m.pre_h.addr, m.in_norm.addr, m.post_norm.addr, m.norm.addr, m.qn.addr, m.kn.addr,
             m.kc.addr, m.vc.addr, m.vs.addr, m.router_w.addr, m.tmpl.addr)
        };
        let head = self.head;
        // RoPE for this position.
        let half = rot / 2;
        let mut cs = vec![0f32; rot];
        for i in 0..half {
            let inv = 1.0 / c.rope_parameters.rope_theta.powf((2 * i) as f64 / rot as f64);
            let a = pos as f64 * inv;
            cs[i] = a.cos() as f32;
            cs[half + i] = a.sin() as f32;
        }
        self.rope.write(0, &cs);
        self.ids.write(0, &[tok as i32]);
        let (in2, y, qfull) = (self.mtp_in.addr, self.mtp_y.addr, self.mtp_qkv.addr);
        // The batch writes each projection into its own row of `ych` floats (desc yrow 0, 1, 2).
        let ych = (nh * 2 * hd).max(2 * nkv * hd);
        let kv_off = (ych * 4) as u64;
        let vv_off = (2 * ych * 4) as u64;
        self.rec.begin(&self.vk)?;
        // 1. fc input = [RMSNorm(h, pre_h); RMSNorm(embed(tok), pre_e)] (BESPOKE_MTP_FLIP=1 swaps the halves).
        let flip = std::env::var("BESPOKE_MTP_FLIP").is_ok();
        let h_off = if flip { (hid * 4) as u64 } else { 0 };
        let e_off = if flip { 0 } else { (hid * 4) as u64 };
        self.rec.dispatch(&self.vk, &self.pipes.rmsnorm,
            &Push::new().ptr(hsrc.unwrap_or(self.h.addr)).ptr(in2 + h_off).ptr(pre_h).i(hid as i32).f(eps).i(1).i(0), (1, 1, 1));
        self.rec.dispatch(&self.vk, &self.pipes.embed,
            &Push::new().ptr(self.embed.addr).ptr(self.ids.addr).ptr(in2 + e_off).i(hid as i32),
            (((hid as u32) / 256).max(1), 1, 1));
        self.rec.dispatch(&self.vk, &self.pipes.rmsnorm,
            &Push::new().ptr(in2 + e_off).ptr(in2 + e_off).ptr(pre_e).i(hid as i32).f(eps).i(1).i(0),
            (1, 1, 1));
        // 2. fc: 2*hidden -> hidden.
        self.exl3("gemv_mtp_fc", fc, In { x: in2, stride: 2 * hid, norm: None }, Out::Write { y, stride: hid });
        // 3. one attention layer.
        self.exl3("gemv_mtp_qkv", qkv, In { x: y, stride: hid, norm: Some((in_norm, self.xn.addr)) }, Out::Write { y: qfull, stride: (nh * 2 * hd).max(2 * nkv * hd) });
        let ych = (nh * 2 * hd).max(2 * nkv * hd);
        self.rec.dispatch(&self.vk, &self.pipes.attn_prep, &Push::new()
            .ptr(qfull).ptr(qfull + kv_off).ptr(qfull + vv_off).ptr(qn).ptr(kn).ptr(self.q.addr).ptr(self.gate.addr)
            .ptr(kc).ptr(vc).ptr(self.rope.addr).ptr(vs)
            .i(nh as i32).i(nkv as i32).i(hd as i32).i(rot as i32).i(pos as i32).f(eps), ((nh + nkv) as u32, 1, 1));
        let n = pos + 1;
        let scale = 1.0 / (hd as f32).sqrt();
        self.rec.dispatch(&self.vk, &self.pipes.attn_partial, &Push::new()
            .ptr(self.q.addr).ptr(kc).ptr(vc).ptr(vs).ptr(self.pm.addr).ptr(self.pl.addr).ptr(self.pacc.addr)
            .i(nh as i32).i(nkv as i32).i(n as i32).f(scale), (n.div_ceil(64) as u32, nkv as u32, 1));
        self.rec.dispatch(&self.vk, &self.pipes.attn_merge, &Push::new()
            .ptr(self.pm.addr).ptr(self.pl.addr).ptr(self.pacc.addr).ptr(self.gate.addr).ptr(self.mix.addr)
            .i(n as i32).i(n.div_ceil(64) as i32),
            (nh as u32, 1, 1));
        self.exl3("gemv_mtp_o", o, In { x: self.mix.addr, stride: nh * hd, norm: None }, Out::Add { y, stride: hid });
        let _ = ych;
        // 4. MoE (256 experts + shared expert, the same descriptor path as the main layers).
        self.dense(router_w, y, self.rlog.addr, ne + 1, hid, Some(post_norm));
        self.rec.dispatch(&self.vk, &self.pipes.route, &Push::new()
            .ptr(self.rlog.addr).ptr(tmpl).ptr(self.gu_desc.addr).ptr(self.dn_desc.addr).ptr(self.wts.addr)
            .ptr(self.idx.addr).i(ne as i32).i(k as i32).i(1), (1, 1, 1));
        let gu = Batch { desc: self.gu_desc.addr, n: 2 * k + 2, k_max: hid, n_max: inter };
        self.exl3("gemv_mtp_gu", gu, In { x: y, stride: hid, norm: Some((post_norm, self.xn.addr)) }, Out::GuAct { act: self.act.addr, rows: k + 1 });
        let dn = Batch { desc: self.dn_desc.addr, n: k + 1, k_max: inter, n_max: hid };
        let sg = self.rlog.addr + (ne * 4) as u64;
        self.exl3("gemv_mtp_dn", dn, In { x: self.act.addr, stride: inter, norm: None }, Out::Moe { h: y, wts: self.wts.addr, sg, k });
        // 5. Norm + head.
        self.exl3("gemv_mtp_head", head, In { x: y, stride: hid, norm: Some((norm_w, self.xn.addr)) }, Out::Write { y: self.mtp_logits.addr, stride: c.vocab_size });
        self.rec.run(&self.vk)?;
        let logits = self.mtp_logits.read::<f32>(0, c.vocab_size);
        let hout = self.mtp_y.read::<f32>(0, hid);
        Ok((logits, hout))
    }

    /// True when this stage carries an MTP head.
    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// Sparse decode attention for one layer: refresh the page that just completed, score every page, select, run the
    /// exact pass over the selected pages and add the mean-V tail for the rest. Returns the merge's partial count.
    #[allow(clippy::too_many_arguments)]
    fn sparse_attn(&mut self, sp: (u64, u64, u64, u64, usize), kc: u64, vc: u64, vs: u64,
                   n: usize, nkv: usize, nh: usize, hd: usize, scale: f32) -> Option<usize> {
        let _ = hd;
        if !self.sp_on {
            return None;
        }
        let (mu, vr, vm, cn, pages) = sp;
        let npages = n.div_ceil(32).min(pages);
        // The selection kernel keeps its page keys in static shared memory: 2048 pages = 64k keys.
        if npages == 0 || npages > 2048 {
            return None;
        }
        // 1. Statistics for the page this position just completed (one workgroup, 32 cells).
        if n % 32 == 0 {
            self.rec.dispatch(&self.vk, &self.pipes.sp_meta, &Push::new()
                .ptr(kc).ptr(vc).ptr(vs).ptr(mu).ptr(vr).ptr(vm).ptr(cn)
                .i(nkv as i32).i(n as i32).i(pages as i32).i((npages - 1) as i32), (1, nkv as u32, 1));
        }
        if self.sp_stage <= 1 {
            return None;   // bisection: statistics only
        }
        if std::env::var("BESPOKE_SP_DEBUG").is_ok() {
            let sel = self.sp_sel.read::<u32>(0, 5);
            eprintln!("[spdbg] npages={npages} prev_count={:?} prev_pages={:?}", sel[0], &sel[1..]);
        }
        let forced = self.sp_sink + self.sp_recent;
        let floor_pages = self.sp_min_keys.div_ceil(32).max(self.sp_min);
        let nsel = sp_nsel(npages, pages, self.sp_frac, floor_pages, forced);
        let budget = nsel.saturating_sub(forced);
        // 2. Page log-mass estimate per query head.
        self.rec.dispatch(&self.vk, &self.pipes.sp_score, &Push::new()
            .ptr(self.q.addr).ptr(mu).ptr(vr).ptr(cn).ptr(self.sp_score.addr)
            .i(nkv as i32).i(n as i32).i(pages as i32).f(scale).f(0.5),
            (npages.div_ceil(64) as u32, nkv as u32, 1));
        // 3. Selection: the budget's best pages plus the forced sink and recent pages.
        self.rec.dispatch(&self.vk, &self.pipes.sp_topk, &Push::new()
            .ptr(self.sp_score.addr).ptr(self.sp_sel.addr)
            .i(nkv as i32).i(npages as i32).i(pages as i32).i(budget as i32)
            .i(self.sp_sink as i32).i(self.sp_recent as i32), (nkv as u32, 1, 1));
        if self.sp_stage <= 3 {
            return None;   // bisection: statistics + scoring + selection
        }
        // 4. Exact attention over the selected pages.
        // The mean-V tail is still faulty (11 permission faults); off by default until it is fixed. Without it the
        // selected pages are exact and the dropped ones are simply not read.
        let nbatch = if self.sp_tail_on { npages.div_ceil(256) } else { 0 };
        let nch = nsel + nbatch;
        self.rec.dispatch(&self.vk, &self.pipes.sp_partial, &Push::new()
            .ptr(self.q.addr).ptr(kc).ptr(vc).ptr(vs).ptr(self.pm.addr).ptr(self.pl.addr).ptr(self.pacc.addr)
            .ptr(self.sp_sel.addr)
            .i(nh as i32).i(nkv as i32).i(n as i32).i(nch as i32).i(pages as i32).f(scale),
            (nsel as u32, nkv as u32, 1));
        if !self.sp_tail_on || self.sp_stage <= 4 {
            return Some(nch);   // exact pass only: no tail slots were reserved
        }
        // 5. Mean-V tail over the dropped pages, one partial per 256-page batch.
        self.rec.dispatch(&self.vk, &self.pipes.sp_tail, &Push::new()
            .ptr(mu).ptr(vr).ptr(cn).ptr(self.sp_score.addr).ptr(self.sp_sel.addr).ptr(vm)
            .ptr(self.pm.addr).ptr(self.pl.addr).ptr(self.pacc.addr)
            .i(nkv as i32).i(n as i32).i(pages as i32).i(nch as i32).i(nsel as i32).i(nsel as i32),
            (nbatch as u32, nkv as u32, 1));
        Some(nch)
    }

    /// Consume `tokens` (T ≤ 8) on the prefill path and return each row's greedy token — one verify pass.
    /// The caller owns the rollback: the sequence advances by `tokens.len()` regardless of what is accepted.
    pub fn prefill_verify(&mut self, tokens: &[u32]) -> Result<(Vec<u32>, Vec<f32>)> {
        ensure!(!tokens.is_empty() && tokens.len() <= 8, "verify pass of {} rows", tokens.len());
        ensure!(self.tokens.len() + tokens.len() <= self.max_ctx, "context full ({})", self.max_ctx);
        ensure!(self.tokens.len() + tokens.len() <= self.kv_cap, "KV capacity {} reached; raise SAGE_KV_CAP", self.kv_cap);
        let t_n = tokens.len();
        let vocab = self.cfg.vocab_size;
        self.verify_rows = t_n;
        let r = self.prefill_stage(tokens, None).map(|_| ());
        self.verify_rows = 0;
        r?;
        let rows = self.verify_out.read::<i32>(0, t_n).into_iter().map(|x| x as u32).collect();
        let last = self.verify_logits.read::<f32>((t_n - 1) * vocab, vocab);
        Ok((rows, last))
    }

    /// Save the recurrent (GDN) state into a VRAM slot — the speculation loop rewinds with this.
    pub fn state_save(&mut self) -> Result<()> {
        if self.sstate.is_none() {
            let bytes: usize = self.state_pieces().iter().map(|p| p.1).sum();
            self.sstate = Some(self.host.alloc(&self.vk, bytes)?);
        }
        let slot = self.sstate.as_ref().map(|s| s.addr).unwrap_or(0);
        self.copy_pieces(slot, true)
    }

    /// Reload the state saved by `state_save`.
    pub fn state_load(&mut self) -> Result<()> {
        let slot = self.sstate.as_ref().ok_or_else(|| anyhow::anyhow!("state_load without state_save"))?.addr;
        self.copy_pieces(slot, false)
    }

    /// Drop everything after `pos` from the sequence bookkeeping (the KV rows are simply rewritten).
    pub fn truncate(&mut self, pos: usize) {
        self.tokens.truncate(pos);
        self.snaps.retain(|(p, _)| *p <= pos);
    }

    /// Accumulated GPU time per pipeline (BESPOKE_PROF=1): (name, total ms, count).
    pub fn profile(&self) -> Vec<(&'static str, f64, usize)> {
        let mut v: Vec<_> = self.rec.prof_ns.iter().map(|(k, (ns, n))| (*k, ns / 1e6, *n)).collect();
        v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        v
    }

    // ---------------------------------------------------------------- batched prefill

    fn pf_bufs(&mut self, u: usize) -> Result<()> {
        if self.pf.as_ref().is_some_and(|b| b.u == u) {
            return Ok(());
        }
        let c = &self.cfg;
        let (hid, k, inter) = (c.hidden_size, c.num_experts_per_tok, c.moe_intermediate_size);
        let slots = u * (k + 1);
        let (kd, vd) = (c.linear_num_key_heads * 128, c.linear_num_value_heads * 128);
        let (nh, hd) = (c.num_attention_heads, c.head_dim);
        let ych = (2 * kd + vd).max(nh * 2 * hd);
        let rot = (hd as f64 * c.rope_parameters.partial_rotary_factor) as usize;
        let v = &self.vk;
        let d = &mut self.dev;
        let f = |d: &mut Arena, n: usize| d.alloc(v, n * 4);
        let b = PrefillBufs {
            u,
            h: f(d, u * hid)?,
            xr: f(d, (2 * slots * hid).max(u * vd.max(nh * hd)).max(3 * u * hid))?,
            yraw: f(d, (3 * u * ych).max(2 * slots * inter).max(slots * hid))?,
            y: f(d, 3 * u * ych)?,
            conv: f(d, u * (2 * kd + vd))?,
            ab: f(d, u * 2 * c.linear_num_value_heads)?,
            mix: f(d, u * vd.max(nh * hd))?,
            q: f(d, u * nh * hd)?,
            gate: f(d, u * nh * hd)?,
            rope: f(d, u * rot)?,
            rlog: self.rb.alloc(v, u * (c.num_experts + 1) * 4)?,
            act: f(d, slots * inter)?,
            down: f(d, slots * hid)?,
            rows: f(d, slots)?,
            wts: f(d, slots)?,
            combined_counts: f(d, 2 * (c.num_experts + 1))?,
            maps: d.alloc(v, 64 * u.max(64) * 16)?,
            works: d.alloc(v, (3 * slots / 8 + 4 * (c.num_experts + 1) + 16 * u / 32 + 64) * 16)?,
        };
        self.pf = Some(b);
        Ok(())
    }

    /// Consume `tokens` (appended to the sequence) with batched GEMMs; return the logits after the last one.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        ensure!(!tokens.is_empty(), "empty prefill");
        ensure!(self.tokens.len() + tokens.len() <= self.max_ctx, "context full ({})", self.max_ctx);
        ensure!(self.tokens.len() + tokens.len() <= self.kv_cap, "KV capacity {} reached; raise SAGE_KV_CAP", self.kv_cap);
        let u = self.ubatch_of();
        let mut out = vec![];
        for chunk in tokens.chunks(u) {
            out = self.prefill_stage(chunk, None)?;
        }
        Ok(out)
    }

    /// Bytes of prefill activation buffers for micro-batch `u`. Mirrors `pf_bufs`; the `slots = u * (k + 1)` terms
    /// dominate, so this grows roughly linearly with `u`.
    fn pf_bytes(c: &Config, u: usize) -> u64 {
        let (hid, k, inter) = (c.hidden_size, c.num_experts_per_tok, c.moe_intermediate_size);
        let slots = u * (k + 1);
        let (kd, vd) = (c.linear_num_key_heads * 128, c.linear_num_value_heads * 128);
        let (nh, hd) = (c.num_attention_heads, c.head_dim);
        let ych = (2 * kd + vd).max(nh * 2 * hd);
        let rot = (hd as f64 * c.rope_parameters.partial_rotary_factor) as usize;
        let e = |n: usize| n as u64 * 4;
        e(u * hid)
            + e((2 * slots * hid).max(u * vd.max(nh * hd)).max(3 * u * hid))
            + e((3 * u * ych).max(2 * slots * inter).max(slots * hid))
            + e(3 * u * ych)
            + e(u * (2 * kd + vd))
            + e(u * 2 * c.linear_num_value_heads)
            + e(u * vd.max(nh * hd))
            + e(u * nh * hd)
            + e(u * nh * hd)
            + e(u * rot)
            + e(u * (c.num_experts + 1))
            + e(slots * inter)
            + e(slots * hid)
            + e(slots)
            + e(slots)
            + (64 * u.max(64) * 16) as u64
            + (((3 * slots / 8 + 4 * (c.num_experts + 1) + 16 * u / 32 + 64) * 16) as u64)
    }

    /// Prefill micro-batch rows, chosen from the VRAM actually free at load time.
    ///
    /// Bigger is better up to a point: host-resident experts are read over PCIe on every ubatch, so 2048 amortises that
    /// traffic 8x better than 256 did (19.38 s -> 10.94 s on a 7,183-token model card). Past the point where the
    /// activation buffers stop fitting, the driver silently pages them to system memory and prefill collapses: 3072 at
    /// a 262k cache costs 16.76 s against 7.00 s at 2048, and 4096 at 8k costs 8.52 s against 5.29 s at 3584.
    ///
    /// The shape of the cliff does not follow the VRAM arithmetic, so the default is the fixed 2048 measured safe in
    /// every configuration tried (8k and 262k, 7-11 GiB of experts). Selecting the size from free VRAM was implemented
    /// and rejected: at 8k with 11 GiB of experts it clears 4096 through the budget check and then runs at 8.52 s
    /// against 5.29 s, so the accounting is not a reliable predictor. 3584 is 9 % faster at short context and remains
    /// available through BESPOKE_UBATCH for anyone who has measured their own configuration.
    /// Cached micro-batch size. It must be computed once: allocating the buffers changes the free-VRAM reading, so
    /// recomputing after `pf_bufs` would return a smaller value than the chunk already handed in.
    fn ubatch_of(&mut self) -> usize {
        if let Some(u) = self.pf_u {
            return u;
        }
        let u = Self::ubatch(&self.vk, &self.cfg);
        self.pf_u = Some(u);
        u
    }

    pub fn ubatch(vk: &Vk, c: &Config) -> usize {
        const RESERVE: u64 = 384 << 20;
        let cands = std::env::var("BESPOKE_UBATCH")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|v| vec![v.min(8192)])
            .unwrap_or_else(|| vec![2048]);
        let _ = (vk, c);
        let free = match vk.device_heap_usage() {
            Some((used, budget)) => budget.saturating_sub(used),
            None => return *cands.first().unwrap_or(&2048),
        };
        for &u in &cands {
            if Self::pf_bytes(c, u) + RESERVE <= free {
                return u;
            }
        }
        *cands.last().unwrap_or(&256)
    }

    /// One prefill micro-batch of this stage (`toks.len() <= ubatch()`): input = embeddings (first stage) or the
    /// previous stage's hidden rows; output = logits after the last token (last stage) or the hidden rows.
    pub fn prefill_stage(&mut self, toks: &[u32], hidden: Option<&[f32]>) -> Result<Vec<f32>> {
        let u = self.ubatch_of();
        ensure!(!toks.is_empty() && toks.len() <= u, "prefill chunk of {} (ubatch {u})", toks.len());
        ensure!(self.tokens.len() + toks.len() <= self.max_ctx, "context full ({})", self.max_ctx);
        self.kv_grow(self.tokens.len() + toks.len())?;
        self.pf_bufs(u)?;
        let hid = self.cfg.hidden_size;
        if !self.spec.embed {
            let x = hidden.ok_or_else(|| anyhow::anyhow!("stage without embedding needs the hidden input"))?;
            self.pf.as_ref().unwrap().h.write(0, &x[..toks.len() * hid]);
        }
        self.prefill_ubatch(toks)?;
        if self.spec.head {
            Ok(self.logits.read::<f32>(0, self.cfg.vocab_size))
        } else {
            Ok(self.hout.read::<f32>(0, toks.len() * hid))
        }
    }

    fn prefill_ubatch(&mut self, toks: &[u32]) -> Result<()> {
        let c = self.cfg.clone();
        let t_n = toks.len();
        let pos0 = self.tokens.len();
        let pf = self.pf.take().unwrap();
        let r = self.prefill_ubatch_inner(&pf, &c, toks, pos0);
        self.pf = Some(pf);
        r?;
        self.tokens.extend_from_slice(toks);
        let _ = t_n;
        let n = self.tokens.len();
        self.sp_refresh_all(n)?;
        Ok(())
    }

    /// (Re)build the sparse page statistics for every complete page up to `n` keys, for every attention layer.
    fn sp_refresh_all(&mut self, n: usize) -> Result<()> {
        if !self.sp_on {
            return Ok(());
        }
        let nkv = self.cfg.num_key_value_heads;
        let pages_max = self.max_ctx.div_ceil(32);
        let npages = (n / 32).min(pages_max);
        if npages == 0 {
            return Ok(());
        }
        let specs: Vec<(u64, u64, u64, u64, u64, u64, u64)> = self
            .layers
            .iter()
            .filter_map(|l| match &l.mixer {
                Mixer::Attn { kc, vc, vs, sp: Some(s), .. } => {
                    Some((kc.addr, vc.addr, vs.addr, s.mu.addr, s.vr.addr, s.vm.addr, s.cn.addr))
                }
                _ => None,
            })
            .collect();
        for (kc, vc, vs, mu, vr, vm, cn) in specs {
            self.rec.dispatch(&self.vk, &self.pipes.sp_meta, &Push::new()
                .ptr(kc).ptr(vc).ptr(vs).ptr(mu).ptr(vr).ptr(vm).ptr(cn)
                .i(nkv as i32).i(n as i32).i(pages_max as i32).i(0),
                (npages as u32, nkv as u32, 1));
        }
        Ok(())
    }

    fn prefill_ubatch_inner(&mut self, pf: &PrefillBufs, c: &Config, toks: &[u32], pos0: usize) -> Result<()> {
        let t_n = toks.len();
        let u = pf.u;
        let hid = c.hidden_size;
        let (ne, k, inter) = (c.num_experts, c.num_experts_per_tok, c.moe_intermediate_size);
        let (nk, nv) = (c.linear_num_key_heads, c.linear_num_value_heads);
        let (kd, vd) = (nk * 128, nv * 128);
        let (nh, nkv, hd) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
        let ych = (2 * kd + vd).max(nh * 2 * hd);
        let eps = c.rms_norm_eps as f32;
        let rot = (hd as f64 * c.rope_parameters.partial_rotary_factor) as usize;
        let tm = std::env::var("BESPOKE_PF_TIME").is_ok();
        let t_start = std::time::Instant::now();
        let (mut t_run, mut t_rec) = (0f64, 0f64);
        // Embeddings and RoPE table.
        ensure!(t_n * 4 <= self.ids.bytes, "ubatch larger than the id buffer");
        let tids: Vec<i32> = toks.iter().map(|&t| t as i32).collect();
        self.ids.write(0, &tids);
        let half = rot / 2;
        let mut cs = vec![0f32; t_n * rot];
        for t in 0..t_n {
            for i in 0..half {
                let a = (pos0 + t) as f64 / c.rope_parameters.rope_theta.powf((2 * i) as f64 / rot as f64);
                cs[t * rot + i] = a.cos() as f32;
                cs[t * rot + half + i] = a.sin() as f32;
            }
        }
        pf.rope.write(0, &cs);

        // Map / work arenas, refilled per submission.
        let mut maps: Vec<[i32; 4]> = vec![];
        let mut works: Vec<[i32; 4]> = vec![];
        let fl = |x: &Slice, i: usize| x.addr + (i * 4) as u64;
        let n_layers = self.layers.len();
        let t_emb = t_start.elapsed().as_secs_f64();
        // Granular per-layer timing (BESPOKE_GRANULAR=1). Accumulated per chunk and printed at chunk end.
        let mut t_first_fence = 0.0f64;
        let mut t_host_between = 0.0f64;
        let mut t_moe_fence = 0.0f64;
        let mut t_mixer = 0.0f64;
        for l in 0..=n_layers {
            let t_l = std::time::Instant::now();
            self.rec.begin(&self.vk)?;
            if l == 0 && self.spec.embed {
                self.rec.dispatch(&self.vk, &self.pipes.embed, &Push::new().ptr(self.embed.addr).ptr(self.ids.addr).ptr(pf.h.addr).i(hid as i32), ((hid / 256) as u32, t_n as u32, 1));
            }
            maps.clear();
            works.clear();
            // Push a map / work list, returning its address. Written to the host-visible arena before submission.
            macro_rules! map {
                ($v:expr) => {{
                    let off = maps.len();
                    maps.extend($v);
                    (pf.maps.addr + (off * 16) as u64, maps.len() - off)
                }};
            }
            macro_rules! work {
                ($v:expr) => {{
                    let off = works.len();
                    works.extend($v);
                    (pf.works.addr + (off * 16) as u64, works.len() - off)
                }};
            }
            // MoE GEMM kernel: the LDS-tiled GEMM by default; BESPOKE_PF_MOE=gemv restores the old 8-row gemv path.
            // Measured on the 7,183-token model card: gemv 9.87 s, gemm 7.95 s prefill, so the gemv path is now opt-in.
            let moe_rows = std::env::var("BESPOKE_PF_MOE").map(|v| v == "gemv").unwrap_or(false);
            // Rows per work item. This MUST NOT exceed GEMM_ROWS in p_gemm.comp: the shader computes rows
            // rg*RPT .. +RPT-1 of its tile, so a bigger chunk leaves the tail of every chunk silently unwritten —
            // which costs nothing visibly and halves the measured prefill time. Both builders use it for that reason.
            let mr = if moe_rows { 8 } else { std::env::var("BESPOKE_PF_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(64).min(64) };
            let chunks = |desc: i32, row0: usize, n: usize| -> Vec<[i32; 4]> {
                (0..n.div_ceil(mr)).map(|i| [desc, (row0 + i * mr) as i32, (n - i * mr).min(mr) as i32, 0]).collect()
            };
            let chunks8 = |desc: i32, row0: usize, n: usize| -> Vec<[i32; 4]> {
                (0..n.div_ceil(mr)).map(|i| [desc, (row0 + i * mr) as i32, (n - i * mr).min(mr) as i32, 0]).collect()
            };
            // ---- MoE of layer l-1 (routing from the previous submission's router logits)
            let mut _th_opt: Option<std::time::Instant> = None;
            if l > 0 {
                let lp = l - 1;
                let (tmpl, post_norm) = (self.layers[lp].tmpl.addr, self.layers[lp].post_norm.addr);
                // GPU routing: route.comp (the decode router, extended to one workgroup per token) does the
                // softmax, the top-k with lowest-id ties, the renormalisation and the shared-expert gate, and
                // writes idx and wts per token. The host only groups rows by expert, exactly as before, so the
                // MoE GEMM descriptors are unchanged. This replaces a 44 MB per-layer readback - 1.77 GB per
                // 43k-token pass, ~145 s at the measured 12.4 GB/s GTT rate - with 3.1 MB per layer.
                pf.combined_counts.write(0, &vec![0i32; 2 * (ne + 1)]);
                self.rec.dispatch(&self.vk, &self.pipes.route, &Push::new()
                    .ptr(pf.rlog.addr).ptr(tmpl).ptr(self.gu_desc.addr).ptr(pf.combined_counts.addr)
                    .ptr(pf.wts.addr).ptr(pf.rows.addr).i(ne as i32).i(k as i32).i(0), (t_n as u32, 1, 1));
                // Submit route.comp, read back counts + ids.
                self.rec.run(&self.vk)?;
                self.rec.begin(&self.vk)?;
                let orig_counts: Vec<i32> = pf.combined_counts.read(0, ne + 1);
                let (v, pp, rec) = (&self.vk, &self.pipes, &mut self.rec);
                rec.tag = if rec.profiling() { Some("p_moe") } else { None };
                // Submit before the readback: Slice::read does not flush the recorder, and route.comp was just
                // recorded into the current command buffer. Without this the host reads the buffer's previous
                // contents - all zeros on the first pass - and routes every token to no expert at all.
                let _tff = std::time::Instant::now();
                self.rec.run(&self.vk)?;
                t_first_fence += _tff.elapsed().as_secs_f64();
                // Reopen: Rec::run ends the command buffer and Rec::begin owns the reset, so the rest of this
                // layer's kernels (the MoE of layer lp) must record into a fresh buffer or the next Rec::run
                // calls vkEndCommandBuffer on an already-ended one and the driver faults.
                self.rec.begin(&self.vk)?;
                _th_opt = Some(std::time::Instant::now());
                let ids: Vec<i32> = pf.rows.read(0, t_n * (k + 1));
                let ws: Vec<f32> = pf.wts.read(0, t_n * (k + 1));
                if std::env::var("BESPOKE_DBG_ROUTE").is_ok() && lp == 0 {
                    eprintln!("[dbg] t_n={} ne={} k={} ids[0..12]={:?} ws[0..12]={:?}", t_n, ne, k, &ids[..12.min(ids.len())], &ws[..12.min(ws.len())]);
                }
                let mut by_e: Vec<Vec<(usize, usize, f32)>> = vec![vec![]; ne + 1];
                for t in 0..t_n {
                    let base = t * (k + 1);
                    for sl in 0..k {
                        let e = ids[base + sl] as usize;
                        if e < ne {   // never index with an unvalidated GPU id
                            by_e[e].push((t, sl, ws[base + sl]));
                            self.route_counts[lp][e] += 1;
                            self.route_hits += self.resident[lp][e] as u64;
                        }
                    }
                    by_e[ne].push((t, k, ws[base + k]));
                }
                let slots = t_n * (k + 1);
                // Rows grouped by expert: gate rows r, up rows slots + r.
                let mut rin = vec![];
                let mut gu_out = vec![];
                let mut dn = vec![];
                let mut wk_gu = vec![];
                let mut wk_dn = vec![];
                let mut rows = vec![0i32; slots];
                let mut wts = vec![0f32; slots];
                let mut r = 0usize;
                for (e, users) in by_e.iter().enumerate() {
                    if users.is_empty() {
                        continue;
                    }
                    let (dg, du, dd) = ((e * 3) as i32, (e * 3 + 1) as i32, (e * 3 + 2) as i32);
                    for (i, &(t, sl, w)) in users.iter().enumerate() {
                        let rr = r + i;
                        rin.push([dg, t as i32, rr as i32, 0]);
                        rin.push([du, t as i32, (slots + rr) as i32, 0]);
                        gu_out.push([dg, rr as i32, rr as i32, (slots + rr) as i32]);
                        dn.push([dd, rr as i32, rr as i32, 0]);
                        rows[t * (k + 1) + sl] = rr as i32;
                        wts[t * (k + 1) + sl] = w;
                    }
                    wk_gu.extend(chunks8(dg, r, users.len()));
                    wk_gu.extend(chunks8(du, slots + r, users.len()));
                    wk_dn.extend(chunks8(dd, r, users.len()));
                    r += users.len();
                }
                pf.rows.write(0, &rows);
                pf.wts.write(0, &wts);
                let (m_in, n_in) = map!(rin);
                let (m_gu, n_gu) = map!(gu_out);
                let (m_dn, n_dn) = map!(dn);
                let (w_gu, nw_gu) = work!(wk_gu);
                let (w_dn, nw_dn) = work!(wk_dn);
                let (v, pp, rec) = (&self.vk, &self.pipes, &mut self.rec);
                rec.tag = if rec.profiling() { Some("p_moe") } else { None };
                rec.dispatch(v, &pp.p_rot_in, &Push::new().ptr(tmpl).ptr(m_in).ptr(pf.h.addr).ptr(pf.xr.addr).ptr(post_norm).i(hid as i32).i(hid as i32).i(1).f(eps), ((hid / 128) as u32, n_in as u32, 1));
                rec.tag = if rec.profiling() { Some("p_moe_gemm_gu") } else { None };
                if moe_rows {
                    rec.dispatch(v, &pp.p_gemv_rows, &Push::new().ptr(tmpl).ptr(w_gu).ptr(pf.xr.addr).ptr(pf.yraw.addr).i(hid as i32).i(inter as i32), ((inter / 16) as u32, nw_gu as u32, 1));
                } else {
                    rec.dispatch(v, &pp.p_gemm, &Push::new().ptr(tmpl).ptr(w_gu).ptr(pf.xr.addr).ptr(pf.yraw.addr).i(hid as i32).i(inter as i32), (inter.div_ceil(64) as u32, nw_gu as u32, 1));
                }
                rec.tag = if rec.profiling() { Some("p_moe") } else { None };
                rec.dispatch(v, &pp.p_rot_out, &Push::new().ptr(tmpl).ptr(m_gu).ptr(pf.yraw.addr).ptr(pf.act.addr).i(inter as i32).i(inter as i32).i(2), ((inter / 128) as u32, n_gu as u32, 1));
                rec.dispatch(v, &pp.p_rot_in, &Push::new().ptr(tmpl).ptr(m_dn).ptr(pf.act.addr).ptr(pf.xr.addr).ptr(0).i(inter as i32).i(inter as i32).i(0).f(eps), ((inter / 128) as u32, n_dn as u32, 1));
                rec.tag = if rec.profiling() { Some("p_moe_gemm_dn") } else { None };
                if moe_rows {
                    rec.dispatch(v, &pp.p_gemv_rows, &Push::new().ptr(tmpl).ptr(w_dn).ptr(pf.xr.addr).ptr(pf.yraw.addr).i(inter as i32).i(hid as i32), ((hid / 16) as u32, nw_dn as u32, 1));
                } else {
                    rec.dispatch(v, &pp.p_gemm, &Push::new().ptr(tmpl).ptr(w_dn).ptr(pf.xr.addr).ptr(pf.yraw.addr).i(inter as i32).i(hid as i32), (hid.div_ceil(64) as u32, nw_dn as u32, 1));
                }
                rec.tag = if rec.profiling() { Some("p_moe") } else { None };
                rec.dispatch(v, &pp.p_rot_out, &Push::new().ptr(tmpl).ptr(m_dn).ptr(pf.yraw.addr).ptr(pf.down.addr).i(hid as i32).i(hid as i32).i(0), ((hid / 128) as u32, n_dn as u32, 1));
                rec.dispatch(v, &pp.p_combine, &Push::new().ptr(pf.h.addr).ptr(pf.down.addr).ptr(pf.rows.addr).ptr(pf.wts.addr).i((k + 1) as i32).i(hid as i32), (t_n as u32, 1, 1));
                rec.tag = None;
            }
            if l == n_layers {
                if self.spec.head {
                    let head = self.head;
                    let (fnorm, xn) = (self.final_norm.addr, self.xn.addr);
                    if self.verify_rows > 0 {
                        // Verify pass: every row's logits, then one argmax per row.
                        let base = self.verify_logits.addr;
                        for r in 0..t_n {
                            self.exl3("gemv_head", head, In { x: fl(&pf.h, r * hid), stride: hid, norm: Some((fnorm, xn)) }, Out::Write { y: base + (r * c.vocab_size * 4) as u64, stride: c.vocab_size });
                        }
                        self.rec.dispatch(&self.vk, &self.pipes.argmax, &Push::new().ptr(base).ptr(self.verify_out.addr).i(c.vocab_size as i32), (t_n as u32, 1, 1));
                    } else {
                        // Final norm + head on the last row (decode path).
                        self.exl3("gemv_head", head, In { x: fl(&pf.h, (t_n - 1) * hid), stride: hid, norm: Some((fnorm, xn)) }, Out::Write { y: self.logits.addr, stride: c.vocab_size });
                    }
                } else {
                    self.copy_rows(pf.h.addr, self.hout.addr, t_n * hid);
                }
            } else {
                let _tm = std::time::Instant::now();
                // ---- mixer of layer l
                let in_norm = self.layers[l].in_norm.addr;
                let ident = |nd: usize| -> Vec<[i32; 4]> { (0..nd).flat_map(|j| (0..t_n).map(move |t| [j as i32, t as i32, (j * u + t) as i32, 0])).collect() };
                let ident_out = |nd: usize| -> Vec<[i32; 4]> { (0..nd).flat_map(|j| (0..t_n).map(move |t| [j as i32, (j * u + t) as i32, (j * u + t) as i32, 0])).collect() };
                let wk_all = |nd: usize| -> Vec<[i32; 4]> { (0..nd).flat_map(|j| chunks(j as i32, j * u, t_n)).collect() };
                let one_in: Vec<[i32; 4]> = (0..t_n).map(|t| [0, t as i32, t as i32, 0]).collect();
                match &self.layers[l].mixer {
                    Mixer::Gdn { inp, ab_w, conv_w, conv_state, s, a_log, dt_bias, norm_w, out } => {
                        let (inp, out) = (*inp, *out);
                        let (ab_w, conv_w, conv_state, s, a_log, dt_bias, norm_w) = (ab_w.addr, conv_w.addr, conv_state.addr, s.addr, a_log.addr, dt_bias.addr, norm_w.addr);
                        let (mi, ni) = map!(ident(2));
                        let (mo, no) = map!(ident_out(2));
                        let (wi, nwi) = work!(wk_all(2));
                        let (m1, n1) = map!(one_in.clone());
                        let (w1, nw1) = work!(chunks(0, 0, t_n));
                        let (v, pp, rec) = (&self.vk, &self.pipes, &mut self.rec);
                        rec.dispatch(v, &pp.p_rot_in, &Push::new().ptr(inp.desc).ptr(mi).ptr(pf.h.addr).ptr(pf.xr.addr).ptr(in_norm).i(hid as i32).i(hid as i32).i(1).f(eps), ((hid / 128) as u32, ni as u32, 1));
                        rec.dispatch(v, &pp.p_gemm, &Push::new().ptr(inp.desc).ptr(wi).ptr(pf.xr.addr).ptr(pf.yraw.addr).i(hid as i32).i(ych as i32), (inp.n_max.div_ceil(64) as u32, nwi as u32, 1));
                        rec.dispatch(v, &pp.p_rot_out, &Push::new().ptr(inp.desc).ptr(mo).ptr(pf.yraw.addr).ptr(pf.y.addr).i(ych as i32).i(ych as i32).i(0), ((inp.n_max / 128) as u32, no as u32, 1));
                        rec.dispatch(v, &pp.p_dense, &Push::new().ptr(ab_w).ptr(pf.h.addr).ptr(pf.ab.addr).ptr(in_norm).i((2 * nv) as i32).i(hid as i32).i(1).f(eps).i((2 * nv) as i32), ((2 * nv).div_ceil(8) as u32, t_n as u32, 1));
                        let ch = 2 * kd + vd;
                        rec.dispatch(v, &pp.p_conv, &Push::new().ptr(pf.y.addr).ptr(conv_state).ptr(conv_w).ptr(pf.conv.addr).i(ch as i32).i(t_n as i32).i(ych as i32), (ch.div_ceil(256) as u32, 1, 1));
                        let silu = (c.output_gate_type == "silu") as i32;
                        rec.dispatch(
                            v,
                            &pp.p_gdn,
                            &Push::new().ptr(pf.conv.addr).ptr(pf.ab.addr).ptr(fl(&pf.y, u * ych)).ptr(s).ptr(a_log).ptr(dt_bias).ptr(norm_w).ptr(pf.mix.addr)
                                .i(nk as i32).i(nv as i32).f(eps).i(silu).i(t_n as i32).i(ych as i32),
                            (nv as u32, 1, 1),
                        );
                        rec.dispatch(v, &pp.p_rot_in, &Push::new().ptr(out.desc).ptr(m1).ptr(pf.mix.addr).ptr(pf.xr.addr).ptr(0).i(vd as i32).i(vd as i32).i(0).f(eps), ((vd / 128) as u32, n1 as u32, 1));
                        rec.dispatch(v, &pp.p_gemm, &Push::new().ptr(out.desc).ptr(w1).ptr(pf.xr.addr).ptr(pf.yraw.addr).i(vd as i32).i(hid as i32), (hid.div_ceil(64) as u32, nw1 as u32, 1));
                        rec.dispatch(v, &pp.p_rot_out, &Push::new().ptr(out.desc).ptr(m1).ptr(pf.yraw.addr).ptr(pf.h.addr).i(hid as i32).i(hid as i32).i(1), ((hid / 128) as u32, n1 as u32, 1));
                    }
                    Mixer::Attn { qkv, qn, kn, kc, vc, vs, o, .. } => {
                        let (qkv, o) = (*qkv, *o);
                        let (qn, kn, kc, vc) = (qn.addr, kn.addr, kc.addr, vc.addr);
                        let vs = vs.addr;
                        let (mi, ni) = map!(ident(3));
                        let (mo, no) = map!(ident_out(3));
                        let (wi, nwi) = work!(wk_all(3));
                        let (m1, n1) = map!(one_in.clone());
                        let (w1, nw1) = work!(chunks(0, 0, t_n));
                        let (v, pp, rec) = (&self.vk, &self.pipes, &mut self.rec);
                        rec.dispatch(v, &pp.p_rot_in, &Push::new().ptr(qkv.desc).ptr(mi).ptr(pf.h.addr).ptr(pf.xr.addr).ptr(in_norm).i(hid as i32).i(hid as i32).i(1).f(eps), ((hid / 128) as u32, ni as u32, 1));
                        rec.dispatch(v, &pp.p_gemm, &Push::new().ptr(qkv.desc).ptr(wi).ptr(pf.xr.addr).ptr(pf.yraw.addr).i(hid as i32).i(ych as i32), (qkv.n_max.div_ceil(64) as u32, nwi as u32, 1));
                        rec.dispatch(v, &pp.p_rot_out, &Push::new().ptr(qkv.desc).ptr(mo).ptr(pf.yraw.addr).ptr(pf.y.addr).i(ych as i32).i(ych as i32).i(0), ((qkv.n_max / 128) as u32, no as u32, 1));
                        rec.dispatch(
                            v,
                            &pp.p_attn_prep,
                            &Push::new().ptr(pf.y.addr).ptr(fl(&pf.y, u * ych)).ptr(fl(&pf.y, 2 * u * ych)).ptr(qn).ptr(kn).ptr(pf.q.addr).ptr(pf.gate.addr).ptr(kc).ptr(vc).ptr(pf.rope.addr).ptr(vs)
                                .i(nh as i32).i(nkv as i32).i(hd as i32).i(rot as i32).i(pos0 as i32).f(eps).i(ych as i32),
                            ((nh + nkv) as u32, t_n as u32, 1),
                        );
                        let scale = 1.0 / (hd as f32).sqrt();
                        // BESPOKE_ATTN_R=2|4: the row-tiled kernel (p_attn_qt) stages q once and K/V per chunk in
                        // shared memory so R rows reuse them, dividing the O(n^2) K/V traffic by R. Default 0 = the
                        // one-row-per-workgroup p_attn, unchanged.
                        let ar: usize = std::env::var("BESPOKE_ATTN_R").ok().and_then(|x| x.parse().ok()).unwrap_or(0);
                        if ar >= 2 {
                            let r = ar.min(4);
                            rec.dispatch(v, &pp.p_attn_qt, &Push::new().ptr(pf.q.addr).ptr(kc).ptr(vc).ptr(vs).ptr(pf.gate.addr).ptr(pf.mix.addr).i(nh as i32).i(nkv as i32).i(pos0 as i32).f(scale).i(r as i32), (t_n.div_ceil(r) as u32, nkv as u32, 1));
                        } else {
                            rec.dispatch(v, &pp.p_attn, &Push::new().ptr(pf.q.addr).ptr(kc).ptr(vc).ptr(vs).ptr(pf.gate.addr).ptr(pf.mix.addr).i(nh as i32).i(nkv as i32).i(pos0 as i32).f(scale), (t_n as u32, nkv as u32, 1));
                        }
                        let od = nh * hd;
                        rec.dispatch(v, &pp.p_rot_in, &Push::new().ptr(o.desc).ptr(m1).ptr(pf.mix.addr).ptr(pf.xr.addr).ptr(0).i(od as i32).i(od as i32).i(0).f(eps), ((od / 128) as u32, n1 as u32, 1));
                        rec.dispatch(v, &pp.p_gemm, &Push::new().ptr(o.desc).ptr(w1).ptr(pf.xr.addr).ptr(pf.yraw.addr).i(od as i32).i(hid as i32), (hid.div_ceil(64) as u32, nw1 as u32, 1));
                        rec.dispatch(v, &pp.p_rot_out, &Push::new().ptr(o.desc).ptr(m1).ptr(pf.yraw.addr).ptr(pf.h.addr).i(hid as i32).i(hid as i32).i(1), ((hid / 128) as u32, n1 as u32, 1));
                    }
                }
                t_mixer += _tm.elapsed().as_secs_f64();
                // Router logits for the host (next submission routes them).
                let (router_w, post_norm) = (self.layers[l].router_w.addr, self.layers[l].post_norm.addr);
                self.rec.dispatch(
                    &self.vk,
                    &self.pipes.p_dense,
                    &Push::new().ptr(router_w).ptr(pf.h.addr).ptr(pf.rlog.addr).ptr(post_norm).i((ne + 1) as i32).i(hid as i32).i(1).f(eps).i((ne + 1) as i32),
                    ((ne + 1).div_ceil(8) as u32, t_n as u32, 1),
                );
            }
            if let Some(th) = _th_opt { t_host_between += th.elapsed().as_secs_f64(); }
            ensure!(maps.len() * 16 <= pf.maps.bytes && works.len() * 16 <= pf.works.bytes, "prefill map arena too small");
            let mb: Vec<i32> = maps.iter().flatten().copied().collect();
            pf.maps.write(0, &mb);
            let wb: Vec<i32> = works.iter().flatten().copied().collect();
            pf.works.write(0, &wb);
            t_rec += t_l.elapsed().as_secs_f64();
            let t_r = std::time::Instant::now();
            self.rec.run(&self.vk)?;
            t_moe_fence += t_r.elapsed().as_secs_f64();
            t_run += t_r.elapsed().as_secs_f64();
        }
        if tm {
            eprintln!("[prefill {t_n}] embed {:.1} ms, host record/route {:.1} ms, GPU wait {:.1} ms", t_emb * 1e3, t_rec * 1e3, t_run * 1e3);
        }
        if std::env::var("BESPOKE_GRANULAR").is_ok() {
            eprintln!("[granular {t_n}] first_fence={:.1}ms host_between={:.1}ms moe_fence={:.1}ms mixer={:.1}ms total={:.1}ms", t_first_fence*1e3, t_host_between*1e3, t_moe_fence*1e3, t_mixer*1e3, (t_first_fence+t_host_between+t_moe_fence+t_mixer)*1e3);
        }
        Ok(())
    }

    pub fn dispatches(&self) -> usize {
        self.rec.dispatches
    }
}

/// Stages on several devices run one after the other per token / micro-batch, passing the hidden state through the
/// host (one hand-off per stage boundary).
pub struct SagePipeline<'a> {
    pub stages: Vec<SageEngine<'a>>,
}

impl<'a> SagePipeline<'a> {
    /// Build from "device:l0-l1:expert_gib" specs (comma-separated), or one stage on `device` holding everything.
    pub fn build(
        ck: &'a Checkpoint,
        cfg: &Config,
        device: &str,
        expert_vram_bytes: usize,
        max_ctx: usize,
        counts: Option<Vec<Vec<f64>>>,
        stages: Option<&str>,
    ) -> Result<Self> {
        let Some(spec) = stages else {
            return Ok(SagePipeline { stages: vec![SageEngine::new(ck, cfg.clone(), device, expert_vram_bytes, max_ctx, counts)?] });
        };
        let parts: Vec<&str> = spec.split(',').collect();
        let mut out = vec![];
        let mut next = 0;
        for (i, part) in parts.iter().enumerate() {
            let f: Vec<&str> = part.split(':').collect();
            ensure!(f.len() == 3, "stage spec {part:?}: want device:l0-l1:expert_gib");
            let (a, b) = f[1].split_once('-').ok_or_else(|| anyhow::anyhow!("layers {:?}: want l0-l1", f[1]))?;
            let (a, b): (usize, usize) = (a.parse()?, b.parse()?);
            ensure!(a == next, "stage {i} starts at layer {a}, expected {next}");
            next = b;
            let gib: f64 = f[2].parse()?;
            let sp = StageSpec { layers: a..b, embed: i == 0, head: i + 1 == parts.len() };
            out.push(SageEngine::new_stage(ck, cfg.clone(), f[0], (gib * (1u64 << 30) as f64) as usize, max_ctx, counts.clone(), sp)?);
        }
        ensure!(next == cfg.num_hidden_layers, "stages cover layers 0..{next} of {}", cfg.num_hidden_layers);
        Ok(SagePipeline { stages: out })
    }

    pub fn describe(&self) -> String {
        self.stages
            .iter()
            .map(|s| format!("{} layers {:?}: experts {} VRAM / {} host", s.vk.name, s.spec.layers, s.expert_vram, s.expert_host))
            .collect::<Vec<_>>()
            .join("; ")
    }

    pub fn dispatches(&self) -> usize {
        self.stages.iter().map(|s| s.dispatches()).sum()
    }

    /// Routing counts of all layers (stages concatenated) and the VRAM hit rate.
    pub fn route_counts(&self) -> (Vec<Vec<u64>>, f64) {
        let c: Vec<Vec<u64>> = self.stages.iter().flat_map(|s| s.route_counts.clone()).collect();
        let sel: u64 = c.iter().flatten().sum();
        let hits: u64 = self.stages.iter().map(|s| s.route_hits).sum();
        (c, hits as f64 / sel.max(1) as f64)
    }

    pub fn profile(&self) -> Vec<(&'static str, f64, usize)> {
        let mut m: std::collections::BTreeMap<&'static str, (f64, usize)> = Default::default();
        for s in &self.stages {
            for (n, ms, c) in s.profile() {
                let e = m.entry(n).or_default();
                e.0 += ms;
                e.1 += c;
            }
        }
        let mut v: Vec<_> = m.into_iter().map(|(n, (ms, c))| (n, ms, c)).collect();
        v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        v
    }

    pub fn tokens(&self) -> &[u32] {
        &self.stages[0].tokens
    }

    /// The last stage carries an MTP draft head.
    pub fn has_mtp(&self) -> bool {
        self.stages.last().is_some_and(|s| s.has_mtp())
    }

    /// One MTP draft step at `pos` (after the main model consumed `tok` there).
    pub fn mtp_step(&mut self, tok: u32, pos: usize) -> Result<Vec<f32>> {
        self.stages.last_mut().ok_or_else(|| anyhow::anyhow!("empty pipeline"))?.mtp_step(tok, pos)
    }

    /// One verify pass over T ≤ 8 rows: each row's greedy token (single-stage pipelines; see `prefill_verify`).
    pub fn prefill_verify(&mut self, tokens: &[u32]) -> Result<(Vec<u32>, Vec<f32>)> {
        self.stages.last_mut().ok_or_else(|| anyhow::anyhow!("empty pipeline"))?.prefill_verify(tokens)
    }

    /// Bring the MTP head's KV level with positions `pos0 .. pos0+rows` of the last prefill.
    pub fn mtp_fill(&mut self, pos0: usize, rows: usize) -> Result<()> {
        self.stages.last_mut().ok_or_else(|| anyhow::anyhow!("empty pipeline"))?.mtp_fill(pos0, rows)
    }

    /// Chained draft step: the head's logits and its own output hidden.
    pub fn mtp_step_h(&mut self, tok: u32, pos: usize, hidden: Option<&[f32]>) -> Result<(Vec<f32>, Vec<f32>)> {
        self.stages.last_mut().ok_or_else(|| anyhow::anyhow!("empty pipeline"))?.mtp_step_h(tok, pos, hidden)
    }

    /// Save / reload the recurrent state (speculation rewind).
    pub fn state_save(&mut self) -> Result<()> {
        for s in &mut self.stages {
            s.state_save()?;
        }
        Ok(())
    }

    pub fn state_load(&mut self) -> Result<()> {
        for s in &mut self.stages {
            s.state_load()?;
        }
        Ok(())
    }

    pub fn truncate(&mut self, pos: usize) {
        for s in &mut self.stages {
            s.truncate(pos);
        }
    }

    /// Positions with a snapshot of the recurrent state (the prompt cache's keys).
    pub fn snap_positions(&self) -> Vec<usize> {
        self.stages[0].snap_positions()
    }

    /// Serialize every stage's snapshot at `pos`: u64 stage count, then (u64 length, bytes) per stage.
    pub fn export_snap(&self, pos: usize) -> Option<Vec<u8>> {
        let parts: Vec<Vec<u8>> = self.stages.iter().map(|s| s.export_snap(pos)).collect::<Option<_>>()?;
        let mut out = Vec::with_capacity(8 + parts.iter().map(|p| p.len() + 8).sum::<usize>());
        out.extend_from_slice(&(parts.len() as u64).to_le_bytes());
        for p in parts {
            out.extend_from_slice(&(p.len() as u64).to_le_bytes());
            out.extend_from_slice(&p);
        }
        Some(out)
    }

    /// Install a snapshot written by `export_snap` at `pos`. Callers then `restore(prompt, pos)` to load it.
    pub fn import_snap(&mut self, pos: usize, data: &[u8]) -> Result<()> {
        ensure!(data.len() >= 8, "snapshot header");
        let n = u64::from_le_bytes(data[..8].try_into().unwrap()) as usize;
        ensure!(n == self.stages.len(), "snapshot covers {n} stages, this build has {}", self.stages.len());
        let mut off = 8usize;
        for s in &mut self.stages {
            ensure!(off + 8 <= data.len(), "snapshot truncated");
            let len = u64::from_le_bytes(data[off..off + 8].try_into().unwrap()) as usize;
            off += 8;
            ensure!(off + len <= data.len(), "snapshot truncated");
            s.import_snap(pos, &data[off..off + len])?;
            off += len;
        }
        Ok(())
    }

    /// Drop every snapshot (a new conversation replaces the cache's keys).
    pub fn clear_snaps(&mut self) {
        for s in &mut self.stages {
            s.clear_snaps();
        }
    }

    pub fn reset(&mut self) {
        for s in &mut self.stages {
            s.reset();
        }
    }

    pub fn step(&mut self, token: u32) -> Result<Vec<f32>> {
        let mut x = self.stages[0].step_stage(token, None)?;
        for s in &mut self.stages[1..] {
            x = s.step_stage(token, Some(&x))?;
        }
        Ok(x)
    }

    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        let mut out = vec![];
        let u = self.stages[0].ubatch_of();
        for chunk in tokens.chunks(u) {
            let mut x = self.stages[0].prefill_stage(chunk, None)?;
            for s in &mut self.stages[1..] {
                x = s.prefill_stage(chunk, Some(&x))?;
            }
            out = x;
        }
        Ok(out)
    }

    pub fn snapshot(&mut self) -> Result<()> {
        for s in &mut self.stages {
            s.snapshot()?;
        }
        Ok(())
    }

    pub fn restore(&mut self, prompt: &[u32], max_pos: usize) -> Result<usize> {
        let p = self.stages[0].restore(prompt, max_pos)?;
        for s in &mut self.stages[1..] {
            let q = s.restore(prompt, p)?;
            ensure!(q == p, "stages restored to different positions ({p} vs {q})");
        }
        Ok(p)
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

/// Selected page count for one decode step: the fraction budget (floored at `min`), plus the forced sink and recent
/// pages, capped at the number of pages that exist. Pure so it can be tested without a device.
pub(crate) fn sp_nsel(npages: usize, pages: usize, frac: f32, min: usize, forced: usize) -> usize {
    let budget = ((npages as f32 * frac) as usize).max(min).min(pages);
    (budget + forced).min(npages)
}

#[cfg(test)]
mod sparse_tests {
    use super::sp_nsel;

    #[test]
    fn full_budget_selects_every_page() {
        assert_eq!(sp_nsel(129, 8192, 1.0, 0, 5), 129);
        assert_eq!(sp_nsel(1, 8192, 1.0, 0, 5), 1);
    }

    #[test]
    fn half_budget_adds_the_forced_pages() {
        assert_eq!(sp_nsel(129, 8192, 0.5, 0, 5), 69);
        assert_eq!(sp_nsel(4096, 8192, 0.5, 0, 5), 2053);
    }

    #[test]
    fn key_floor_keeps_everything_below_64k_tokens() {
        // JunkInfer's JI_SPARSE floor: 65,536 keys = 2048 pages, so any context under that selects every page and the
        // fraction never bites. At 4,104 tokens (129 pages) with a 0.5 fraction the floor must still win.
        let floor = 65_536usize.div_ceil(32);
        assert_eq!(sp_nsel(129, 8192, 0.5, floor, 5), 129);
        assert_eq!(sp_nsel(4096, 8192, 0.5, floor, 5), 2048 + 5);
    }

    #[test]
    fn forced_pages_cover_short_contexts() {
        // The sink + recent window alone already covers everything, which is why the budget knob does nothing
        // below ~160 tokens.
        assert_eq!(sp_nsel(3, 8192, 0.1, 0, 5), 3);
        assert_eq!(sp_nsel(1, 8192, 0.0, 0, 5), 1);
    }

    #[test]
    fn budget_respects_the_floor_and_the_page_cap() {
        assert_eq!(sp_nsel(100, 8192, 0.0, 32, 0), 32);
        assert_eq!(sp_nsel(100, 64, 1.0, 0, 0), 64);
    }
}
