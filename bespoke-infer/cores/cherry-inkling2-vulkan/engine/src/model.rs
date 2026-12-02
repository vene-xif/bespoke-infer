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

/// SoA layout kinds carried in `Soa.c` and in the `SOA` specialization word. Row-major SoA (shipped) is 1;
/// block-major BSOA (fmt 6/7/8/9 gate_up, `CHERRY_GU_BSOA=1`) is 2. 0 means canonical GGUF bytes.
pub const SOA_ROW: u32 = 1;
pub const SOA_BLOCK: u32 = 2;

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
    /// Shader specialization layout kind: 0 canonical, 1 row-major SoA, 2 block-major BSOA.
    pub fn soa_flag(&self) -> u32 {
        self.soa.map_or(0, |s| s.c)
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
/// formats or when `k` is not a whole number of 256-weight superblocks. `c` is 0 here (unused by `soa_layout`'s
/// callers); `soa_plan` stamps `SOA_ROW` into the pushed flag.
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
    let (a, b, _, total) = soa_layout(fmt, rows, k)?;
    let canonical = ggml_block_bytes(fmt)? * (k / 256) * rows;
    (total == canonical).then_some((Soa { a: a as u32, b: b as u32, c: SOA_ROW }, total))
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

/// Expert-local tile64 BSOA (block-major) plane offsets for fmt 6/7/8/9 gate_up. `T = rows / 64`, `rt = row % 64`:
/// `d [tile][sb][64]` u16, `qs [tile][sb*8+ib][2][64]` (u16 for fmt 6, u32 otherwise), `extra [tile][sb*8+ib][64]`
/// (u32 fmt 6/9, u8 fmt 7, u16 fmt 8). The three planes tile the canonical expert exactly (no padding:
/// `expert_bytes` is also the split-K y stride); only the base offsets move, so plane sizes and VRAM are unchanged.
pub fn soa_layout_block(fmt: u32, rows: usize, k: usize) -> Option<(usize, usize, usize)> {
    ggml_block_bytes(fmt)?;
    if k == 0 || k % 256 != 0 {
        return None;
    }
    let sb = k / 256;
    let d = rows * sb * 2;
    let a = align32(d);
    let (qs, extra) = match fmt {
        6 => (rows * sb * 32, rows * sb * 32), // q two u16 per half, aux u32
        7 => (rows * sb * 64, rows * sb * 8),  // q two u32 per half, aux u8
        8 => (rows * sb * 64, rows * sb * 16), // q two u32 per half, aux u16
        9 => (rows * sb * 64, rows * sb * 32), // fmt 9 keeps row-major d
        _ => return None,
    };
    let b = a + qs;
    Some((a, b, b + extra))
}

/// BSOA plan for a `[K, rows, experts]` gate_up tensor. Stamps `SOA_BLOCK` into the pushed layout kind.
/// `rows % 64 == 0` is a hard requirement of the tile64 planes (the boot gate already checks `ff % 64 == 0`).
pub fn soa_plan_b(fmt: u32, dims: &[usize]) -> Option<(Soa, usize)> {
    if dims.len() != 3 || dims[1] % 64 != 0 {
        return None;
    }
    let (k, rows) = (dims[0], dims[1]);
    let (a, b, total) = soa_layout_block(fmt, rows, k)?;
    let canonical = ggml_block_bytes(fmt)? * (k / 256) * rows;
    (total == canonical).then_some((Soa { a: a as u32, b: b as u32, c: SOA_BLOCK }, total))
}

/// Byte-exact canonical -> BSOA permutation of one expert, dispatched by quant format.
fn repack_expert_bsoa(fmt: u32, src: &[u8], dst: &mut [u8], rows: usize, sb: usize, a: usize, b: usize) {
    match fmt {
        9 => repack_expert_bsoa_fmt9(src, dst, rows, sb, a, b),
        6 | 7 | 8 => repack_expert_bsoa_iq2(fmt, src, dst, rows, sb, a, b),
        _ => unreachable!(),
    }
}

/// fmt 9: `d` is `[tile][sb][64]`, qs dwords `[tile][bi][half][64]`, aux dwords `[tile][bi][64]`,
/// with `tile = row / 64`, `rt = row % 64`, `bi = sb * 8 + ib`. Every source byte lands once.
fn repack_expert_bsoa_fmt9(src: &[u8], dst: &mut [u8], rows: usize, sb: usize, a: usize, b: usize) {
    for row in 0..rows {
        let (tile, rt) = (row / 64, row % 64);
        for s in 0..sb {
            let p = &src[(row * sb + s) * 98..(row * sb + s) * 98 + 98];
            dst[((tile * sb + s) * 64 + rt) * 2..][..2].copy_from_slice(&p[0..2]);
            for ib in 0..8 {
                let bi = s * 8 + ib;
                for h in 0..2 {
                    let di = a + (((tile * sb * 8 + bi) * 2 + h) * 64 + rt) * 4;
                    dst[di..di + 4].copy_from_slice(&p[2 + 8 * ib + h * 4..6 + 8 * ib + h * 4]);
                }
                let di = b + ((tile * sb * 8 + bi) * 64 + rt) * 4;
                dst[di..di + 4].copy_from_slice(&p[66 + 4 * ib..70 + 4 * ib]);
            }
        }
    }
}

/// IQ2 (fmt 6/7/8): same tile64 planes as fmt 9, with per-format q / extra field widths.
fn repack_expert_bsoa_iq2(fmt: u32, src: &[u8], dst: &mut [u8], rows: usize, sb: usize, a: usize, b: usize) {
    let bb = ggml_block_bytes(fmt).unwrap();
    for row in 0..rows {
        let (tile, rt) = (row / 64, row % 64);
        for s in 0..sb {
            let p = &src[(row * sb + s) * bb..(row * sb + s) * bb + bb];
            dst[((tile * sb + s) * 64 + rt) * 2..][..2].copy_from_slice(&p[0..2]);
            for ib in 0..8usize {
                let bi = s * 8 + ib;
                let plane = (tile * sb * 8 + bi) * 64 + rt;       // [tile][bi][row] extra plane
                let qplane = (tile * sb * 8 + bi) * 128 + rt;      // [tile][bi][2][row] q plane
                match fmt {
                    6 => {
                        for h in 0..2 {
                            let q = a + (qplane + h * 64) * 2;
                            dst[q..q + 2].copy_from_slice(&p[2 + 8 * ib + 2 * h..4 + 8 * ib + 2 * h]);
                        }
                        let x = b + plane * 4;
                        dst[x..x + 4].copy_from_slice(&p[2 + 8 * ib + 4..2 + 8 * ib + 8]);
                    }
                    7 => {
                        for h in 0..2 {
                            let q = a + (qplane + h * 64) * 4;
                            dst[q..q + 4].copy_from_slice(&p[2 + 8 * ib + 4 * h..6 + 8 * ib + 4 * h]);
                        }
                        dst[b + plane] = p[66 + ib];
                    }
                    8 => {
                        for h in 0..2 {
                            let q = a + (qplane + h * 64) * 4;
                            dst[q..q + 2].copy_from_slice(&p[2 + 4 * ib + 2 * h..4 + 4 * ib + 2 * h]);
                            dst[q + 2..q + 4].copy_from_slice(&p[34 + 4 * ib + 2 * h..36 + 4 * ib + 2 * h]);
                        }
                        let x = b + plane * 2;
                        dst[x] = p[66 + ib];
                        dst[x + 1] = p[74 + ib];
                    }
                    _ => unreachable!(),
                }
            }
        }
    }
}

/// Repack every expert of a fmt 6/7/8/9 gate_up tensor into the block-major layout.
pub fn soa_repack_b(fmt: u32, dims: &[usize], src: &[u8]) -> Option<(Soa, Vec<u8>, usize)> {
    let (soa, total) = soa_plan_b(fmt, dims)?;
    let (rows, nexp) = (dims[1], dims[2]);
    let sb = dims[0] / 256;
    if src.len() != total * nexp {
        return None;
    }
    let mut out = vec![0u8; total * nexp];
    for e in 0..nexp {
        repack_expert_bsoa(fmt, &src[e * total..(e + 1) * total], &mut out[e * total..(e + 1) * total], rows, sb, soa.a as usize, soa.b as usize);
    }
    Some((soa, out, total))
}

/// `CHERRY_GU_BSOA`: strict 0/1, default 0. In-place block-major repack of fmt 6/7/8/9 gate_up.
pub fn gate_up_bsoa_on() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        // No canonical-byte emulation path exists for a layout override: refuse instead of reading plane bytes
        // with canonical readers.
        if std::env::var("AUX_EMU").is_ok_and(|v| v == "1") {
            panic!("CHERRY_GU_BSOA=1 has no canonical-byte emulation path (AUX_EMU=1)");
        }
        parse_gu_bsoa(std::env::var("CHERRY_GU_BSOA").ok().as_deref())
    });
    *ON
}

/// Pure env parser, factored out so the strict default/0/1 contract is unit-testable without touching the
/// process-frozen toggle.
fn parse_gu_bsoa(v: Option<&str>) -> bool {
    match v {
        None => false,
        Some(x) => match x.trim() {
            "0" => false,
            "1" => true,
            other => panic!("CHERRY_GU_BSOA must be 0 or 1 (got {other})"),
        },
    }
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

    /// Per-tensor upload layout decision (fail-closed for an armed but non-repackable IQ2/IQ3 gate_up).
    /// `CHERRY_GU_BSOA=1` overrides `CHERRY_GATE_UP_SOA` for fmt 6/7/8/9; without it those formats keep
    /// following the shipped row-major toggle. The BSOA permutation is IN-PLACE: one tensor, no twin,
    /// zero extra VRAM; decode reads it with `mmv6` `SOA=2` through `group_dot_bsoa`.
    fn layout_of(&self, n: &str) -> Result<Option<(Soa, usize)>> {
        if !n.ends_with(".ffn_gate_up_exps.weight") {
            return Ok(None);
        }
        let info = self.gguf.info(n)?;
        let fmt = fmt_of(info.ty)?;
        if !gate_up_bsoa_on() && !gate_up_soa_on() {
            return Ok(None);
        }
        if gate_up_bsoa_on() && matches!(fmt, 6 | 7 | 8 | 9) {
            let r = soa_plan_b(fmt, &info.dims)
                .ok_or_else(|| anyhow::anyhow!("CHERRY_GU_BSOA: {n} is not exactly BSOA-repackable"))?;
            return Ok(Some(r));
        }
        Ok(soa_plan(fmt, &info.dims))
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
        // Layout decisions are made per tensor name BEFORE the plan is committed: a repacked expert keeps the
        // canonical byte count, but the plan must still size the tensor from the repack, not from `nbytes`.
        let mut plan = Plan::new();
        for (_, n) in &names {
            let info = self.gguf.info(n)?;
            // 64 bytes of slack: the staged mat-vecs load whole 16-byte quads past a row's end
            let bytes = match self.layout_of(n)? {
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
            // In-place byte permutation: one whole tensor of repack scratch (~260 MiB host for gate_up),
            // uploaded one 2.04 MiB expert at a time. VRAM stays at `eb * nexp + 64` with `eb == canonical`.
            let repacked = match self.layout_of(n)? {
                Some((sp, _)) if sp.c == SOA_BLOCK => soa_repack_b(fmt, &info.dims, data),
                Some(_) => soa_repack(fmt, &info.dims, data),
                None => None,
            };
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

#[cfg(test)]
mod soa_tests {
    use super::*;
    use crate::gpu::Push;

    #[test]
    fn bsoa_plan_matches_production_shape() {
        let (soa, total) = soa_plan_b(9, &[2304, 2304, 128]).unwrap();
        assert_eq!(soa, Soa { a: 41472, b: 1368576, c: SOA_BLOCK });
        assert_eq!(total, 2032128);
        assert_eq!(soa.c, SOA_BLOCK);
    }

    #[test]
    fn bsoa_repack_is_a_permutation() {
        let (k, rows, nexp) = (256usize, 64usize, 1usize);
        let mut src = vec![0u8; 98 * (k / 256) * rows * nexp];
        for (i, b) in src.iter_mut().enumerate() {
            *b = ((i * 37 + (i >> 3) * 11) & 255) as u8;
        }
        let (soa, out, total) = soa_repack_b(9, &[k, rows, nexp], &src).unwrap();
        assert_eq!(total, src.len());
        assert_eq!(soa.c, SOA_BLOCK);
        let mut a = src.clone();
        let mut b = out.clone();
        a.sort_unstable();
        b.sort_unstable();
        assert_eq!(a, b, "BSOA repack must preserve the canonical byte multiset");
    }

    #[test]
    fn bsoa_plan_rejects_padded_and_wrong_format_shapes() {
        // rows must be a multiple of 64 (tile64 planes); padded totals are refused too.
        assert!(soa_plan_b(9, &[256, 8, 1]).is_none());
        assert!(soa_plan_b(9, &[256, 16, 1]).is_none());
        assert!(soa_plan_b(9, &[258, 64, 1]).is_none());
        assert!(soa_plan_b(5, &[256, 64, 1]).is_none());
        assert!(soa_plan_b(9, &[255, 64, 1]).is_none());
        assert!(soa_plan_b(9, &[256, 64]).is_none());
    }

    #[test]
    fn bsoa_plan_matches_all_iq2_production_shapes() {
        for (fmt, b, total) in [(6u32, 705_024usize, 1_368_576usize), (7, 1_368_576, 1_534_464), (8, 1_368_576, 1_700_352)] {
            let (soa, t) = soa_plan_b(fmt, &[2304, 2304, 128]).unwrap();
            assert_eq!(soa, Soa { a: 41472, b: b as u32, c: SOA_BLOCK }, "fmt {fmt}");
            assert_eq!(t, total, "fmt {fmt}");
        }
    }

    #[test]
    fn bsoa_iq2_repack_is_a_permutation() {
        for fmt in [6u32, 7, 8] {
            let (k, rows, nexp) = (256usize, 64usize, 1usize);
            let bb = ggml_block_bytes(fmt).unwrap();
            let mut src = vec![0u8; bb * (k / 256) * rows * nexp];
            for (i, v) in src.iter_mut().enumerate() {
                *v = ((i * 37 + (i >> 3) * 11) & 255) as u8;
            }
            let (soa, out, total) = soa_repack_b(fmt, &[k, rows, nexp], &src).unwrap();
            assert_eq!(total, src.len());
            assert_eq!(soa.c, SOA_BLOCK);
            let mut a = src.clone();
            let mut b = out.clone();
            a.sort_unstable();
            b.sort_unstable();
            assert_eq!(a, b, "fmt {fmt}: BSOA repack must preserve the canonical byte multiset");
        }
    }

    #[test]
    fn bsoa_planes_are_tile64_for_all_formats() {
        let (k, rows, sb) = (512usize, 128usize, 2usize); // two 64-row tiles, two superblocks
        for fmt in [6u32, 7, 8, 9] {
            let bb = ggml_block_bytes(fmt).unwrap();
            let mut src = vec![0u8; bb * sb * rows];
            for (i, v) in src.iter_mut().enumerate() {
                *v = ((i * 29 + (i >> 4) * 7) & 255) as u8;
            }
            let (soa, out, total) = soa_repack_b(fmt, &[k, rows, 1], &src).unwrap();
            assert_eq!(total, src.len(), "fmt {fmt}");
            for row in [0usize, 63, 64, 127] {
                let (tile, rt) = (row / 64, row % 64);
                for s in 0..sb {
                    let p = &src[(row * sb + s) * bb..(row * sb + s) * bb + bb];
                    let d = ((tile * sb + s) * 64 + rt) * 2;
                    assert_eq!(&out[d..d + 2], &p[0..2], "fmt {fmt} row{row} s{s}: d plane");
                    for ib in [0usize, 7] {
                        let bi = s * 8 + ib;
                        let plane = (tile * sb * 8 + bi) * 64 + rt;
                        let qplane = (tile * sb * 8 + bi) * 128 + rt;
                        match fmt {
                            6 => {
                                for h in 0..2 {
                                    let q = soa.a as usize + (qplane + h * 64) * 2;
                                    assert_eq!(&out[q..q + 2], &p[2 + 8 * ib + 2 * h..4 + 8 * ib + 2 * h], "fmt 6 q");
                                }
                                let x = soa.b as usize + plane * 4;
                                assert_eq!(&out[x..x + 4], &p[2 + 8 * ib + 4..2 + 8 * ib + 8], "fmt 6 aux");
                            }
                            7 => {
                                for h in 0..2 {
                                    let q = soa.a as usize + (qplane + h * 64) * 4;
                                    assert_eq!(&out[q..q + 4], &p[2 + 8 * ib + 4 * h..6 + 8 * ib + 4 * h], "fmt 7 q");
                                }
                                assert_eq!(out[soa.b as usize + plane], p[66 + ib], "fmt 7 aux");
                            }
                            8 => {
                                for h in 0..2 {
                                    let q = soa.a as usize + (qplane + h * 64) * 4;
                                    assert_eq!(&out[q..q + 2], &p[2 + 4 * ib + 2 * h..4 + 4 * ib + 2 * h], "fmt 8 q");
                                    assert_eq!(&out[q + 2..q + 4], &p[34 + 4 * ib + 2 * h..36 + 4 * ib + 2 * h], "fmt 8 signs");
                                }
                                let x = soa.b as usize + plane * 2;
                                assert_eq!(&out[x..x + 2], &[p[66 + ib], p[74 + ib]], "fmt 8 aux");
                            }
                            _ => {
                                for h in 0..2 {
                                    let q = soa.a as usize + (qplane + h * 64) * 4;
                                    assert_eq!(&out[q..q + 4], &p[2 + 8 * ib + h * 4..6 + 8 * ib + h * 4], "fmt 9 q");
                                }
                                let x = soa.b as usize + plane * 4;
                                assert_eq!(&out[x..x + 4], &p[66 + 4 * ib..70 + 4 * ib], "fmt 9 aux");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn push_soa_writes_the_same_three_words_for_both_layout_kinds() {
        let row = Push::new().soa(Some(Soa { a: 41472, b: 1368576, c: SOA_ROW })).0;
        let block = Push::new().soa(Some(Soa { a: 41472, b: 1368576, c: SOA_BLOCK })).0;
        assert_eq!(row.len(), 12);
        assert_eq!(&row[..8], &block[..8]);
        assert_eq!(&row[8..], &SOA_ROW.to_le_bytes());
        assert_eq!(&block[8..], &SOA_BLOCK.to_le_bytes());
    }

    #[test]
    fn bsoa_env_is_strict_zero_one_default_zero() {
        assert!(!parse_gu_bsoa(None));
        assert!(!parse_gu_bsoa(Some(" 0 ")));
        assert!(parse_gu_bsoa(Some("1")));
    }

    #[test]
    #[should_panic(expected = "CHERRY_GU_BSOA must be 0 or 1")]
    fn bsoa_env_rejects_two() {
        parse_gu_bsoa(Some("2"));
    }
}
