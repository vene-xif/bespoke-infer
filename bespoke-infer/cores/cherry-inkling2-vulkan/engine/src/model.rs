//! Inkling 2 Mini (`inkling2_loop`) hyperparameters and weights: the GGUF is mmapped, each card receives the
//! tensors of the physical layers it owns (card A: 0-11 + head, card B: 12-23) in their GGUF block layout, the
//! token embeddings stay in host memory.

use crate::gpu::{Arena, Gpu, Place, Plan};
use anyhow::{bail, ensure, Context, Result};
use bespoke_sdk_weights::gguf::{GgmlType, Gguf};
use std::collections::HashMap;
use std::path::Path;

#[derive(Clone, Debug)]
pub struct Hp {
    pub n_embd: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_kv: usize,
    pub hd: usize,
    pub n_exp: usize,
    pub top_k: usize,
    pub ff: usize,
    pub swa: Vec<bool>,
    pub window: usize,
    pub n_rel: usize,
    pub extent: usize,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub eps: f32,
    pub log_alpha: f32,
    pub log_floor: f32,
    pub softcap: f32,
    pub wscale: f32,
    pub situ_beta: f32,
    pub situ_lb: f32,
    pub block: usize,
    pub core_start: usize,
    pub core_end: usize,
    pub passes: usize,
    pub rank: usize,
    pub vocab: usize,
    pub vocab_used: usize,
}

impl Hp {
    pub fn from_gguf(g: &Gguf) -> Result<Hp> {
        let arch = g.arch().unwrap_or("");
        ensure!(arch == "inkling2_loop", "expected an inkling2_loop GGUF (unsloth Mainline_Support layout), got {arch:?}");
        let k = |s: &str| format!("inkling2_loop.{s}");
        let u = |s: &str| g.meta_u64(&k(s)).with_context(|| format!("GGUF key {}", k(s))).map(|v| v as usize);
        let f = |s: &str| g.meta_f64(&k(s)).with_context(|| format!("GGUF key {}", k(s))).map(|v| v as f32);
        let arr_u = |s: &str| -> Result<Vec<u64>> {
            match g.meta.get(&k(s)) {
                Some(bespoke_sdk_weights::gguf::Meta::Arr(v)) => Ok(v.iter().map(|m| m.as_u64().unwrap_or(0)).collect()),
                Some(m) => Ok(vec![m.as_u64().unwrap_or(0)]),
                None => bail!("GGUF key {}", k(s)),
            }
        };
        let n_layer = u("block_count")?;
        let swa = match g.meta.get(&k("attention.sliding_window_pattern")) {
            Some(bespoke_sdk_weights::gguf::Meta::Arr(v)) => v.iter().map(|m| matches!(m, bespoke_sdk_weights::gguf::Meta::Bool(true))).collect(),
            _ => bail!("sliding_window_pattern"),
        };
        let heads = arr_u("attention.head_count")?;
        let kvs = arr_u("attention.head_count_kv")?;
        let hp = Hp {
            n_embd: u("embedding_length")?,
            n_layer,
            n_head: heads[0] as usize,
            n_kv: kvs[0] as usize,
            hd: u("attention.key_length")?,
            n_exp: u("expert_count")?,
            top_k: u("expert_used_count")?,
            ff: u("expert_feed_forward_length")?,
            swa,
            window: u("attention.sliding_window")?,
            n_rel: u("attention.relative_length")?,
            extent: u("attention.relative_extent")?,
            qk_clip: f("attention.qk_clip")?,
            rel_clip: f("attention.relative_clip")?,
            eps: f("attention.layer_norm_rms_epsilon")?,
            log_alpha: f("attention.log_scale_alpha")?,
            log_floor: u("attention.log_scale_floor")? as f32,
            softcap: f("final_logit_softcapping")?,
            wscale: f("expert_weights_scale")?,
            situ_beta: f("activation.situ_beta")?,
            situ_lb: f("activation.situ_linear_beta")?,
            block: u("attn_res.block_size")?,
            core_start: u("loop.start")?,
            core_end: u("loop.end")?,
            passes: u("loop.count")?,
            rank: u("loop.gate_rank")?,
            vocab: u("vocab_size")?,
            vocab_used: u("vocab_size_unpadded")?,
        };
        // the engine is compiled for this exact shape (SPEC Scope)
        ensure!(
            hp.n_embd == 2304 && hp.n_layer == 24 && hp.n_head == 24 && hp.n_kv == 8 && hp.hd == 128 && hp.n_exp == 128 && hp.top_k == 8
                && hp.ff == 1152 && hp.window == 1024 && hp.n_rel == 16 && hp.extent == 1024 && hp.block == 6 && hp.core_start == 6
                && hp.core_end == 18 && hp.passes == 3 && hp.rank == 64,
            "unexpected Inkling 2 Mini shape: {hp:?}"
        );
        Ok(hp)
    }
}

/// ggml type -> shader format id (dq.glsl).
pub fn fmt_of(ty: GgmlType) -> Result<u32> {
    use GgmlType::*;
    Ok(match ty {
        F32 => 0,
        BF16 => 1,
        Q8_0 => 2,
        Q4_K => 3,
        Q5_K => 4,
        Q6_K => 5,
        IQ2_XXS => 6,
        IQ2_XS => 7,
        IQ2_S => 8,
        IQ3_XXS => 9,
        IQ4_NL => 10,
        NVFP4 => 11,
        F16 => 12,
        t => bail!("unsupported tensor type {t:?}"),
    })
}

/// Expert-local byte offsets of the SoA planes of a repacked `ffn_gate_up_exps` tensor (`d` is always at 0).
/// Appended to the mmv6 / dedup / prefill pushes as `soa_a, soa_b, soa_c`; the shaders read the planes with
/// `U64v` (8-byte aligned `uvec2`) / `U32` / `U16` loads instead of the 2-byte-granular canonical helpers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Soa {
    pub a: u32,
    pub b: u32,
    pub c: u32,
}

#[derive(Clone, Debug)]
pub struct Tensor {
    pub addr: u64,
    pub ty: GgmlType,
    pub fmt: u32,
    pub dims: Vec<usize>,
    /// canonical GGUF row bytes (`98*SB`, `82*SB`, ...): prefill LDS sizing and every legacy formula keep it
    pub row_bytes: usize,
    /// bytes of one expert (stacked expert tensors); for a repacked tensor this is the SoA expert size, which the
    /// production shapes keep exactly equal to the canonical one (`soa_plan` refuses anything else)
    pub expert_bytes: usize,
    /// SoA plane offsets; `Some` only for a repacked `ffn_gate_up_exps` tensor
    pub soa: Option<Soa>,
}

impl Tensor {
    pub fn k(&self) -> usize {
        self.dims[0]
    }
    pub fn rows(&self) -> usize {
        self.dims.get(1).copied().unwrap_or(1)
    }
    /// Shader specialization flag: 1 = the tensor's bytes are in the SoA plane layout.
    pub fn soa_flag(&self) -> u32 {
        self.soa.is_some() as u32
    }
}

/// Load-time SoA repack of `ffn_gate_up_exps` (IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS). Default OFF
/// (`CHERRY_GATE_UP_SOA=1` opts in): bit-identical 70/70 selftest and +6% in IC-resident single-expert
/// microbench, but on full 48-layer GDDR6-streaming decode the 3-plane split is +0.1–0.2 ms/step slower
/// (17.3 vs 17.2 ms W=0, 26.1 vs 25.9 ms W=3) and +1.3s slower to load (6.4s vs 5.1s).
pub fn gate_up_soa_on() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        // AUX_EMU=1 calibrates against llama.cpp through the canonical-byte emulation kernels (mmv choice 0),
        // which have no SoA decode path: keep the upload canonical there
        if std::env::var("AUX_EMU").is_ok_and(|v| v == "1") {
            return false;
        }
        std::env::var("CHERRY_GATE_UP_SOA").is_ok_and(|v| v == "1")
    });
    *ON
}

/// GGML block bytes per 256 weights of the four affected formats.
pub fn ggml_block_bytes(fmt: u32) -> Option<usize> {
    match fmt {
        6 => Some(66),
        7 => Some(74),
        8 => Some(82),
        9 => Some(98),
        _ => None,
    }
}

fn align32(x: usize) -> usize {
    (x + 31) & !31
}

/// Expert-local `(a, b, c, total)` SoA plane offsets for `rows` x `k` weights of `fmt`; `None` outside the four
/// formats or when `k` is not a whole number of 256-weight superblocks. `c` is reserved (0: all four formats fit
/// in the `d` + A (+ B) planes).
pub fn soa_layout(fmt: u32, rows: usize, k: usize) -> Option<(usize, usize, usize, usize)> {
    ggml_block_bytes(fmt)?;
    if k == 0 || k % 256 != 0 {
        return None;
    }
    let sb = k / 256;
    let d = rows * sb * 2;
    let a = align32(d);
    let (b, end) = match fmt {
        9 => (0, a + rows * sb * 96),
        8 => {
            let b = align32(a + rows * sb * 64);
            (b, b + rows * sb * 16)
        }
        7 => {
            let b = align32(a + rows * sb * 64);
            (b, b + rows * sb * 8)
        }
        _ => (0, a + rows * sb * 64),
    };
    Some((a, b, 0, align32(end)))
}

/// Plane offsets and expert size of a repackable tensor (`dims` = `[K, rows, experts]`). Only shapes whose SoA
/// expert size is EXACTLY the canonical one are accepted: `expert_bytes` is also the split-K partial-sum stride
/// (`gemm2.comp` / `gemm_mmq*.comp` z-slice), so a padded expert would move y rows.
pub fn soa_plan(fmt: u32, dims: &[usize]) -> Option<(Soa, usize)> {
    if dims.len() != 3 {
        return None;
    }
    let (k, rows) = (dims[0], dims[1]);
    let (a, b, c, total) = soa_layout(fmt, rows, k)?;
    let canonical = ggml_block_bytes(fmt)? * (k / 256) * rows;
    (total == canonical).then_some((Soa { a: a as u32, b: b as u32, c: c as u32 }, total))
}

/// Byte-copy one expert's superblocks into the planes (no value is retyped, no scale folded: dequant is exactly
/// the canonical math at new addresses).
fn repack_expert(fmt: u32, src: &[u8], dst: &mut [u8], rows: usize, sb: usize, a: usize, b: usize) {
    let n = rows * sb;
    for i in 0..n {
        match fmt {
            9 => {
                let p = &src[i * 98..i * 98 + 98];
                dst[i * 2..i * 2 + 2].copy_from_slice(&p[0..2]);
                let q = a + i * 96;
                dst[q..q + 64].copy_from_slice(&p[2..66]); // qs[64]
                dst[q + 64..q + 96].copy_from_slice(&p[66..98]); // aux[8]
            }
            8 => {
                let p = &src[i * 82..i * 82 + 82];
                dst[i * 2..i * 2 + 2].copy_from_slice(&p[0..2]);
                let q = a + i * 64;
                for g in 0..8 {
                    // [qs 4B][sign 4B] per group, group `g` at +8g
                    dst[q + 8 * g..q + 8 * g + 4].copy_from_slice(&p[2 + 4 * g..6 + 4 * g]);
                    dst[q + 8 * g + 4..q + 8 * g + 8].copy_from_slice(&p[34 + 4 * g..38 + 4 * g]);
                    dst[b + i * 16 + 2 * g] = p[66 + g]; // qh
                    dst[b + i * 16 + 2 * g + 1] = p[74 + g]; // sc
                }
            }
            7 => {
                let p = &src[i * 74..i * 74 + 74];
                dst[i * 2..i * 2 + 2].copy_from_slice(&p[0..2]);
                dst[a + i * 64..a + i * 64 + 64].copy_from_slice(&p[2..66]); // qs[32] u16
                dst[b + i * 8..b + i * 8 + 8].copy_from_slice(&p[66..74]); // scales[8]
            }
            6 => {
                let p = &src[i * 66..i * 66 + 66];
                dst[i * 2..i * 2 + 2].copy_from_slice(&p[0..2]);
                dst[a + i * 64..a + i * 64 + 64].copy_from_slice(&p[2..66]); // 8 x [grid 4B][aux 4B]
            }
            _ => unreachable!(),
        }
    }
}

/// Repack every expert of a `[K, rows, experts]` gate_up tensor. `None` when the shape is not exactly repackable
/// (the caller then uploads the canonical bytes and dispatches the canonical kernels).
pub fn soa_repack(fmt: u32, dims: &[usize], src: &[u8]) -> Option<(Soa, Vec<u8>, usize)> {
    let (soa, total) = soa_plan(fmt, dims)?;
    let rows = dims[1];
    let nexp = dims[2];
    let sb = dims[0] / 256;
    if src.len() != total * nexp {
        return None;
    }
    let mut out = vec![0u8; total * nexp];
    for e in 0..nexp {
        repack_expert(fmt, &src[e * total..(e + 1) * total], &mut out[e * total..(e + 1) * total], rows, sb, soa.a as usize, soa.b as usize);
    }
    Some((soa, out, total))
}

/// Tensors of one physical layer, by name suffix ("attn_q.weight").
#[derive(Default)]
pub struct Layer {
    pub t: HashMap<String, Tensor>,
}

impl Layer {
    pub fn get(&self, s: &str) -> &Tensor {
        self.t.get(s).unwrap_or_else(|| panic!("missing tensor {s}"))
    }
    pub fn opt(&self, s: &str) -> Option<&Tensor> {
        self.t.get(s)
    }
}

/// The weights one card holds.
pub struct CardWeights {
    pub arena: Arena,
    pub layers: HashMap<usize, Layer>,
    pub globals: HashMap<String, Tensor>,
    pub bytes: usize,
}

pub struct Model {
    pub hp: Hp,
    pub gguf: Gguf,
}

impl Model {
    pub fn open(path: &Path) -> Result<Model> {
        let gguf = Gguf::open_path(path)?;
        let hp = Hp::from_gguf(&gguf)?;
        Ok(Model { hp, gguf })
    }

    /// Upload physical layers `layers` (and `globals` by full name) to card `g`, packed without waste.
    pub fn upload_card(&self, g: &Gpu, layers: &[usize], globals: &[&str]) -> Result<CardWeights> {
        let mut names: Vec<(Option<usize>, String)> = vec![];
        let mut all: Vec<&String> = self.gguf.tensors.keys().collect();
        all.sort();
        for &il in layers {
            let pre = format!("blk.{il}.");
            let before = names.len();
            names.extend(all.iter().filter(|n| n.starts_with(&pre)).map(|n| (Some(il), n.to_string())));
            ensure!(names.len() > before, "no tensors for layer {il}");
        }
        names.extend(globals.iter().map(|n| (None, n.to_string())));
        // SoA repack decisions are made per tensor name BEFORE the plan is committed: a repacked expert keeps the
        // canonical byte count, but the plan must still size the tensor from the repack, not from `nbytes`.
        let soa_of = |n: &str| -> Option<(Soa, usize)> {
            if !n.ends_with(".ffn_gate_up_exps.weight") || !gate_up_soa_on() {
                return None;
            }
            let info = self.gguf.info(n).ok()?;
            soa_plan(fmt_of(info.ty).ok()?, &info.dims)
        };
        let mut plan = Plan::new();
        for (_, n) in &names {
            let info = self.gguf.info(n)?;
            // 64 bytes of slack: the staged mat-vecs load whole 16-byte quads past a row's end
            let bytes = match soa_of(n) {
                Some((_, eb)) => eb * info.dims[2],
                None => info.nbytes,
            };
            plan.add(bytes + 64);
        }
        let mut arena = Arena::new(Place::Device, 0);
        let slices = plan.commit(g, &mut arena)?;
        let mut out = CardWeights { arena: Arena::new(Place::Device, 0), layers: HashMap::new(), globals: HashMap::new(), bytes: 0 };
        for ((il, n), s) in names.iter().zip(slices) {
            let info = self.gguf.info(n)?.clone();
            let data = self.gguf.bytes(n)?;
            let fmt = fmt_of(info.ty)?;
            let row_bytes = info.row_bytes();
            let mut expert_bytes = if info.dims.len() == 3 { row_bytes * info.dims[1] } else { 0 };
            let mut soa = None;
            // per-expert streaming keeps the repack scratch at one expert (<= 2.04 MiB)
            let repacked = if soa_of(n).is_some() { soa_repack(fmt, &info.dims, data) } else { None };
            match repacked {
                Some((sp, bytes, eb)) => {
                    let nexp = info.dims[2];
                    ensure!(bytes.len() == nexp * eb, "{n}: repacked {} bytes != {nexp} x {eb}", bytes.len());
                    for e in 0..nexp {
                        s.sub(e * eb, eb).write(0, &bytes[e * eb..(e + 1) * eb]);
                    }
                    expert_bytes = eb;
                    soa = Some(sp);
                    out.bytes += bytes.len();
                }
                None => {
                    s.write(0, data);
                    out.bytes += data.len();
                }
            }
            let t = Tensor { addr: s.addr, ty: info.ty, fmt, dims: info.dims.clone(), row_bytes, expert_bytes, soa };
            match il {
                Some(il) => {
                    let pre = format!("blk.{il}.");
                    out.layers.entry(*il).or_default().t.insert(n[pre.len()..].to_string(), t);
                }
                None => {
                    out.globals.insert(n.clone(), t);
                }
            }
        }
        out.arena = arena;
        Ok(out)
    }

    /// Dequantized embedding row of `token` (host).
    pub fn embed_row(&self, token: u32, out: &mut [f32]) -> Result<()> {
        let info = self.gguf.info("token_embd.weight")?;
        ensure!((token as usize) < info.dims[1], "token {token} out of range");
        let rb = info.row_bytes();
        let all = self.gguf.bytes("token_embd.weight")?;
        let row = &all[token as usize * rb..(token as usize + 1) * rb];
        bespoke_sdk_weights::gguf_dequant::dequant(info.ty, row, out)
    }
}
