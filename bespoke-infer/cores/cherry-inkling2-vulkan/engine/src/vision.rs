//! L-010: RAM-resident vision tower (mmproj-Inkling-2-Mini-Q8_0.gguf, `clip`/`inkling2v` arch) for the cherry
//! engine. The ViT (23 blocks, 1024-dim, 16 heads, erf-GELU MLP + layerscales, CLS token, 2D axial RoPE, 2x2
//! patch merge, [4096->4096->2304] MLP projector) runs on the GPU; its 330 MiB of weights live in pinned host
//! RAM and stream block-by-block into two reused scratch slots, so NO VRAM is held between images. All device
//! scratch is carved from buffers the text engine already allocated (vision runs only while no text pass is in
//! flight on the single worker thread).
//!
//! Reference implementation: llama.cpp fork tools/mtmd (models/inkling2v.cpp, mtmd-graph.cpp build_vit /
//! build_rope_2d / build_patch_merge_permute, mtmd-image.cpp inkling2v preprocessor). Parity is gated in the
//! selftest against goldens dumped from that reference (engine/tests/vision/*.f32).

use crate::engine::{Bufs, D};
use crate::gpu::{self, Gpu, HostMem, Push, Rec, Slice};
use anyhow::{ensure, Result};
use ash::vk;
use bespoke_sdk_weights::gguf::{GgmlType, Gguf, Meta};
use std::path::Path;

/// Batch-row sentinel: a row whose "token" is this runs off a staged image embedding instead of the text table.
pub const IMG_TOK: u32 = 0xFFFF_FFFF;

const PATCH: usize = 20; // patch size (px)
const MERGE: usize = 2; // spatial merge factor
const SIDE: usize = 32; // learned position table side (SIDE^2 = 1024 positions)
const D_VIT: usize = 1024; // ViT embedding width
const FFN: usize = 4096; // ViT MLP width
const HEADS: usize = 16;
const HD: usize = 64; // head dims (2 rope halves of 32)
// L-015: the attention runs with a single key chunk (CK spec = np_max + 1, see Vision::new): at the token cap
// the old CK = 4096 split the max image (np_max + 1 = 4097 rows) into a full + a 1-key chunk, doubling the
// attention WGs for one extra key and forcing the oa/om plane + merge pass. Single-chunk attention writes its
// output in place over the roped Q (like the text engine's att = q alias), which drops the plane buffers too.
// L-015: GEMM occupancy. The ViT GEMMs are M = output-feature side (1024 / 4096 rows) and N = token rows;
// with the old 256-row chunking the 1024-feature GEMMs ran 8 x 2 = 16 workgroups on an 80-CU card. The
// residual (cur), the attention keys/values, the LN output (x), and the roped queries (q, which doubles as
// the attention output) are now fully resident ([np_max + 1][1024] = 16 MiB each), so the stem / QKV / O GEMMs
// run over all rows at once (8 x 32 = 256 workgroups). Only the MLP keeps row chunking (mid [RQ][4096]):
// cur|k|v|x|p fit the 72 MiB gu scratch; q|mid fit the 36 MiB MoE act scratch (idle during vision encodes).
const RQ: usize = 1024; // ViT MLP row chunk

/// Vision hparams (clip.vision.* metadata).
#[derive(Clone, Copy, Debug)]
pub struct Vp {
    pub d: usize,
    pub ffn: usize,
    pub heads: usize,
    pub n_blk: usize,
    pub eps: f32,
    pub merge: usize,
    pub lm_d: usize,
    pub max_tokens: usize, // merged image tokens per image (hard cap: scratch sizing)
}

/// Pinned-host mmproj: the whole tower repacked into a streaming-friendly layout, imported to the GPU once.
///
/// Layout: [stem | 23 blocks | mm.1 | mm.2]. Blocks are one fixed-stride region so the streaming path copies
/// whole blocks (host -> slot) with a single command each. Weight rows carry 64 B of slack so the gemm2 tile
/// loader may over-read the last block of a row (same contract as the text model's packer).
pub struct Mmproj {
    pub hp: Vp,
    /// owns the pinned mapping behind `slice` (kept alive; never otherwise read)
    #[allow(dead_code)]
    host: HostMem,
    pub slice: Slice, // host memory as seen by the GPU (GTT import)
    // byte offsets into the host region
    o_cls: usize,
    o_clspos: usize,
    o_lnw: usize,
    o_lnb: usize,
    o_patch: usize,
    o_posemb: usize,
    o_blk: usize,
    blk_bytes: usize,
    o_mm: usize,
    mm_bytes: usize,
    pub hash: String, // file content hash (embedding cache key component)
}

// gemm2 padding: F32 rows are padded to a 1280-float stride (superblock over-reads stay inside the row); Q8_0
// rows get +64 B. Biases / norms / layerscales are raw F32 arrays.
const PATCH_STRIDE_F: usize = 1280;
const ROW_Q8_1K: usize = 1024 / 32 * 34 + 64; // 1152
const ROW_Q8_4K: usize = 4096 / 32 * 34 + 64; // 4416

/// Per-block byte layout inside the streaming slot (offsets fixed; stride blk_bytes).
#[derive(Clone, Copy)]
struct BlkOff {
    q_w: usize,
    k_w: usize,
    v_w: usize,
    o_w: usize,
    up_w: usize,
    dn_w: usize,
    q_b: usize,
    k_b: usize,
    v_b: usize,
    o_b: usize,
    ln1w: usize,
    ln1b: usize,
    ln2w: usize,
    ln2b: usize,
    ls1: usize,
    ls2: usize,
    fb_u: usize,
    fb_d: usize,
}

const BO: BlkOff = BlkOff {
    q_w: 0,
    k_w: 1_180_160,
    v_w: 2_360_320,
    o_w: 3_540_480,
    up_w: 4_720_640,
    dn_w: 9_439_232,
    q_b: 13_961_216,
    k_b: 13_965_312,
    v_b: 13_969_408,
    o_b: 13_973_504,
    ln1w: 13_977_600,
    ln1b: 13_981_696,
    ln2w: 13_985_792,
    ln2b: 13_989_888,
    ls1: 13_993_984,
    ls2: 13_998_080,
    fb_u: 14_002_176,
    fb_d: 14_018_560,
};
const BLK_BYTES: usize = 14_022_656; // incl. the ffn_down bias

fn f32_bytes(n: usize) -> usize {
    n * 4
}

impl Mmproj {
    pub fn open(g: &Gpu, path: &Path) -> Result<Mmproj> {
        let gg = Gguf::open_path(path)?;
        ensure!(gg.arch() == Some("clip"), "{}: not a clip mmproj", path.display());
        ensure!(
            gg.meta.get("clip.vision.projector_type").and_then(Meta::as_str) == Some("inkling2v"),
            "{}: projector_type {:?} (want inkling2v)",
            path.display(),
            gg.meta.get("clip.vision.projector_type").and_then(Meta::as_str)
        );
        let gp = |k: &str| -> Result<usize> {
            gg.meta_u64(k).map(|v| v as usize).ok_or_else(|| anyhow::anyhow!("{k} missing"))
        };
        let hp = Vp {
            d: gp("clip.vision.embedding_length")?,
            ffn: gp("clip.vision.feed_forward_length")?,
            heads: gp("clip.vision.attention.head_count")?,
            n_blk: gp("clip.vision.block_count")?,
            eps: gg.meta_f64("clip.vision.attention.layer_norm_epsilon").unwrap_or(1e-5) as f32,
            merge: gp("clip.vision.spatial_merge_size").unwrap_or(2),
            lm_d: gp("clip.vision.projection_dim")?,
            max_tokens: std::env::var("CHERRY_VISION_MAX_TOKENS").ok().and_then(|v| v.parse().ok()).unwrap_or(1024),
        };
        ensure!(hp.d == D_VIT && hp.ffn == FFN && hp.heads == HEADS && hp.merge == MERGE, "vision hparams {hp:?}: this engine build handles 1024/4096/16/2");
        ensure!(hp.lm_d == D, "projection_dim {} != model D {D}", hp.lm_d);
        ensure!(gg.meta_u64("clip.vision.patch_size") == Some(PATCH as u64), "patch_size must be {PATCH}");

        // host region: stem | blocks | mm
        let mut off = 0usize;
        let mut at = |n: usize| {
            let o = off;
            off = (off + n + 255) & !255;
            o
        };
        let o_cls = at(f32_bytes(D_VIT));
        let o_clspos = at(f32_bytes(D_VIT));
        let o_lnw = at(f32_bytes(D_VIT));
        let o_lnb = at(f32_bytes(D_VIT));
        let o_patch = at(1024 * PATCH_STRIDE_F * 4);
        let o_posemb = at(f32_bytes(SIDE * SIDE * D_VIT));
        let o_blk = at(BLK_BYTES * hp.n_blk);
        let w_up = 4096 * ROW_Q8_4K; // mm.1 [4096 rows][4096 K]
        let w_mm2 = 2304 * ROW_Q8_4K;
        let o_mm = at(w_up + w_mm2);
        let mm_bytes = w_up + w_mm2;
        let host = HostMem::new(off)?;
        let slice = g.import_host(host.ptr, host.bytes)?;

        let mut m = Mmproj {
            hp,
            host,
            slice,
            o_cls,
            o_clspos,
            o_lnw,
            o_lnb,
            o_patch,
            o_posemb,
            o_blk,
            blk_bytes: BLK_BYTES,
            o_mm,
            mm_bytes,
            hash: String::new(),
        };
        m.pack(&gg)?;
        m.hash = hash_file(path)?;
        Ok(m)
    }

    /// Copy / repack every tensor into the streaming layout (rows padded; F32 passes through).
    fn pack(&mut self, gg: &Gguf) -> Result<()> {
        let dst = self.slice; // host-visible: writes land in the pinned region
        let f32t = |name: &str, off: usize, n: usize| -> Result<()> {
            let t = gg.info(name)?;
            ensure!(t.ty == GgmlType::F32 && t.elements() == n, "{name}: want F32 {n} elements, got {:?} {:?}", t.ty, t.dims);
            dst.write(off, gg.bytes(name)?); // off is a byte offset; data is u8 -> element index = byte index
            Ok(())
        };
        // stem
        f32t("v.class_embd", self.o_cls, D_VIT)?;
        f32t("v.class_position_embd.weight", self.o_clspos, D_VIT)?;
        f32t("v.pre_ln.weight", self.o_lnw, D_VIT)?;
        f32t("v.pre_ln.bias", self.o_lnb, D_VIT)?;
        // patch_embd [20,20,3,1024]: ggml flattens to K = 1200 contiguous, 1024 rows; conv column order is
        // (kx, ky, c) which equals the raw row order only for ne = [20,20,3]: check the expected order in the
        // golden test (selftest), so raw copy is correct iff dims match.
        {
            let t = gg.info("v.patch_embd.weight")?;
            ensure!(t.ty == GgmlType::F32 && t.dims == vec![PATCH, PATCH, 3, 1024], "patch_embd dims {:?}", t.dims);
            let src = gg.bytes("v.patch_embd.weight")?;
            for r in 0..1024 {
                dst.write(self.o_patch + r * PATCH_STRIDE_F * 4, &src[r * 1200 * 4..(r + 1) * 1200 * 4]);
            }
        }
        f32t("v.position_embd.weight", self.o_posemb, SIDE * SIDE * D_VIT)?;
        // blocks
        for il in 0..self.hp.n_blk {
            let b = self.o_blk + il * self.blk_bytes;
            let wq8 = |name: &str, off: usize, rows: usize, k: usize| -> Result<()> {
                let t = gg.info(name)?;
                ensure!(t.ty == GgmlType::Q8_0 && t.dims == vec![k, rows], "{name}: want Q8_0 [{k},{rows}], got {:?} {:?}", t.ty, t.dims);
                let src = gg.bytes(name)?;
                let rb = k / 32 * 34; // gguf row bytes (packed, no slack)
                let stride = if k == 4096 { ROW_Q8_4K } else { ROW_Q8_1K };
                for r in 0..rows {
                    dst.write(b + off + r * stride, &src[r * rb..(r + 1) * rb]);
                }
                Ok(())
            };
            let n = format!("v.blk.{il}.");
            wq8(&format!("{n}attn_q.weight"), BO.q_w, 1024, 1024)?;
            wq8(&format!("{n}attn_k.weight"), BO.k_w, 1024, 1024)?;
            wq8(&format!("{n}attn_v.weight"), BO.v_w, 1024, 1024)?;
            wq8(&format!("{n}attn_out.weight"), BO.o_w, 1024, 1024)?;
            wq8(&format!("{n}ffn_up.weight"), BO.up_w, 4096, 1024)?;
            wq8(&format!("{n}ffn_down.weight"), BO.dn_w, 1024, 4096)?;
            for (name, off, ne) in [
                ("attn_q.bias", BO.q_b, 1024),
                ("attn_k.bias", BO.k_b, 1024),
                ("attn_v.bias", BO.v_b, 1024),
                ("attn_out.bias", BO.o_b, 1024),
                ("ln1.weight", BO.ln1w, 1024),
                ("ln1.bias", BO.ln1b, 1024),
                ("ln2.weight", BO.ln2w, 1024),
                ("ln2.bias", BO.ln2b, 1024),
                ("ls1.weight", BO.ls1, 1024),
                ("ls2.weight", BO.ls2, 1024),
                ("ffn_up.bias", BO.fb_u, 4096),
                ("ffn_down.bias", BO.fb_d, 1024),
            ] {
                f32t(&format!("{n}{name}"), b + off, ne)?;
            }
        }
        // projector
        for (name, off, rows) in [("mm.1.weight", 0, 4096usize), ("mm.2.weight", 4096 * ROW_Q8_4K, 2304)] {
            let t = gg.info(name)?;
            ensure!(t.ty == GgmlType::Q8_0 && t.dims == vec![4096, rows], "{name}: dims {:?}", t.dims);
            let src = gg.bytes(name)?;
            for r in 0..rows {
                dst.write(self.o_mm + off + r * ROW_Q8_4K, &src[r * 4352..(r + 1) * 4352]);
            }
        }
        Ok(())
    }

    fn a(&self, off: usize) -> u64 {
        self.slice.at(off)
    }
}

/// SHA-256 of the mmproj file (cheap one-off; embedding cache key component).
fn hash_file(p: &Path) -> Result<String> {
    use sha2::{Digest, Sha256};
    let b = std::fs::read(p)?;
    let h = Sha256::digest(&b);
    Ok(h.iter().map(|v| format!("{v:02x}")).collect())
}

/// Device scratch windows for one vision encode, carved from buffers the text engine already owns (gu / act /
/// part / logits-readback). All sizes fixed at startup by hp.max_tokens. L-015: cur / k / v / x and q (which is
/// also the attention output, the text engine's att = q alias) are fully resident; only the MLP and the
/// patchifier run over RQ-row chunks (p [RQ][1216], mid [RQ][4096]).
pub struct VScratch {
    slots: Slice, // 2 block slots (stride blk_bytes) + the mm pair overlay region
    slot_stride: usize,
    p: Slice,   // patchified rows [RQ][1216] (stem only)
    q: Slice,   // roped queries = attention output [np_max + 1][1024] (in act)
    k: Slice,   // attention keys [np_max + 1][1024]
    v: Slice,   // attention values [np_max + 1][1024]
    mid: Slice, // up/gelu [RQ][4096], then the merged 4096-dim rows [n_img][4096]
    x: Slice,   // LN output / o-proj + down-proj target / ln2 [np_max + 1][1024]
    cur: Slice, // residual stream [np_max + 1][1024]
    merged: Slice, // the 2x2-merged rows [n_img][4096] (in part, so mid can stay gelu-sized... same size; kept separate)
    fin: Slice, // [n_img][lm_d] F32 (device)
    rb: Slice,  // readback mirror of fin
    /// owns the pinned mappings behind the staging slices (kept alive; never otherwise read)
    #[allow(dead_code)]
    host_img: HostMem, // normalized pixels staging (imported)
    host_img_sl: Slice,
    #[allow(dead_code)]
    host_pe: HostMem, // interpolated position table staging (imported)
    host_pe_sl: Slice,
}

impl VScratch {
    fn new(g: &Gpu, bufs: &Bufs, logits: &Slice, hp: &Vp) -> Result<VScratch> {
        let np_max = hp.max_tokens * 4;
        let row = |sl: &Slice, off: usize, bytes: usize| -> Result<Slice> {
            ensure!(off + bytes <= sl.bytes, "vision scratch overflow: {off} + {bytes} > {}", sl.bytes);
            Ok(sl.sub(off, bytes))
        };
        // L-015: full-row residency (see the RQ comment): gu holds cur | k | v | x | p (the MLP chunks run out
        // of q | mid carved from the MoE act buffer, idle while vision runs).
        let mut o = 0usize;
        let mut take = |bytes: usize| -> Result<Slice> {
            let s = row(&bufs.gu, o, bytes)?;
            o += bytes;
            Ok(s)
        };
        let cur = take(f32_bytes((np_max + 1) * D_VIT))?;
        let k = take(f32_bytes((np_max + 1) * D_VIT))?;
        let v = take(f32_bytes((np_max + 1) * D_VIT))?;
        let x = take(f32_bytes((np_max + 1) * D_VIT))?;
        let p = take(f32_bytes(RQ * 1216))?;
        ensure!(o <= bufs.gu.bytes, "vision needs {} bytes of gu, have {}", o, bufs.gu.bytes);
        let mut ao = 0usize;
        let mut atake = |bytes: usize| -> Result<Slice> {
            let s = row(&bufs.act, ao, bytes)?;
            ao += bytes;
            Ok(s)
        };
        let q = atake(f32_bytes((np_max + 1) * D_VIT))?; // also the attention output (written in place)
        let mid = atake(f32_bytes(RQ * FFN))?;
        ensure!(ao <= bufs.act.bytes, "vision needs {} bytes of act, have {}", ao, bufs.act.bytes);
        // part: slot area (2 blocks or the mm pair, whichever is larger) | merged | fin
        let slot_stride = BLK_BYTES;
        let slot_area = (2 * slot_stride).max(4096 * ROW_Q8_4K + 2304 * ROW_Q8_4K);
        let slots = row(&bufs.part, 0, slot_area)?;
        let merged = row(&bufs.part, slot_area, f32_bytes(hp.max_tokens * FFN))?;
        let fin = row(&bufs.part, slot_area + merged.bytes, f32_bytes(hp.max_tokens * hp.lm_d))?;
        // rb: the logits readback buffer's head (text logits are dead once the text pass completed;
        // vision encodes only run between passes on the single worker thread)
        let rb = logits.sub(0, fin.bytes);
        ensure!(rb.bytes == fin.bytes, "logits readback too small for vision");
        // host staging: pixels (max aligned area) + position table rows
        let max_px = np_max * PATCH * PATCH / (MERGE * MERGE) * (MERGE * MERGE); // np patches * 400 px/patch
        let hi = HostMem::new(max_px * 3 * 4)?;
        let host_img_sl = g.import_host(hi.ptr, hi.bytes)?;
        let hpe = HostMem::new(f32_bytes((np_max + 1) * D_VIT))?;
        let host_pe_sl = g.import_host(hpe.ptr, hpe.bytes)?;
        Ok(VScratch {
            slots,
            slot_stride,
            p,
            q,
            k,
            v,
            mid,
            x,
            cur,
            merged,
            fin,
            rb,
            host_img: hi,
            host_img_sl,
            host_pe: hpe,
            host_pe_sl,
        })
    }
}

/// Decode an image (png / jpeg / webp) to RGB8, honouring the EXIF orientation.
pub fn decode_image(bytes: &[u8]) -> Result<(Vec<u8>, usize, usize)> {
    let mut dec = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| anyhow::anyhow!("image decode: {e}"))?
        .into_decoder()
        .map_err(|e| anyhow::anyhow!("image decode: {e}"))?;
    use image::ImageDecoder as _;
    let orient = dec.orientation().unwrap_or(image::metadata::Orientation::NoTransforms);
    let mut img = image::DynamicImage::from_decoder(dec).map_err(|e| anyhow::anyhow!("image decode: {e}"))?;
    img.apply_orientation(orient);
    let rgb = img.to_rgb8();
    let (w, h) = rgb.dimensions();
    Ok((rgb.into_raw(), w as usize, h as usize))
}

/// Aspect-preserving fit into max_px pixels with both sides a multiple of 40 (mtmd_calc_size_preserved_ratio).
fn fit_size(w: usize, h: usize, max_px: usize) -> (usize, usize) {
    let al = |v: usize| v.div_ceil(40) * 40;
    if al(w) * al(h) <= max_px {
        return (al(w), al(h));
    }
    let scale = ((w * h) as f64 / max_px as f64).sqrt();
    let mut bw = (w as f64 / scale) as usize;
    let mut bh = (h as f64 / scale) as usize;
    loop {
        let (aw, ah) = (al(bw.max(40)), al(bh.max(40)));
        if aw * ah <= max_px {
            return (aw, ah);
        }
        if aw > 40 {
            bw = bw.saturating_sub(40);
        } else if ah > 40 {
            bh = bh.saturating_sub(40);
        } else {
            break;
        }
    }
    (al(40), al(40))
}

/// mtmd inkling2v preprocessing: pad the aligned canvas with pre-normalize -1.0 (mtmd-image.cpp
/// mtmd_image_preprocessor_inkling2v), then normalize everything ((x - mean*255) / (std*255), = (x - 127.5) /
/// 127.5 here) — so the pad region ends at (-1 - 127.5) / 127.5, NOT -1.0.
/// Returns (HWC normalized floats for the ALIGNED canvas, aligned w, aligned h); the input is resized with
/// plain bilinear first when the aligned canvas would exceed the token cap.
pub fn preprocess(rgb: &[u8], w: usize, h: usize, hp: &Vp) -> Result<(Vec<f32>, usize, usize)> {
    let max_px = hp.max_tokens * 4 * PATCH * PATCH; // np * 400
    let (aw, ah) = fit_size(w, h, max_px);
    // pre-normalize pad value -1.0, normalized like every other pixel
    let mut out = vec![(-1.0f32 - 127.5) / 127.5; aw * ah * 3];
    if aw == al(w) && ah == al(h) {
        // no resize, just padding (w / h may sit inside the aligned canvas - the rest keeps the pad value):
        // one fused u8 -> normalized pass (the old code round-tripped the whole image through an intermediate
        // f32 buffer; u8 -> f32 is exact so the values are bit-identical)
        for y in 0..h {
            for x in 0..w {
                for c in 0..3 {
                    out[(y * aw + x) * 3 + c] = (rgb[(y * w + x) * 3 + c] as f32 - 127.5) / 127.5;
                }
            }
        }
        return Ok((out, aw, ah));
    }
    // L-015: bilinear resize fused with the normalize pass (plain bilinear, no antialias; pixel centres,
    // align_corners = false). The per-axis tap index / weight tables are hoisted out of the pixel loop and
    // the u8 taps are converted on the fly; the per-pixel arithmetic (tap values, the same mul/add chain,
    // then - 127.5 / 127.5) is bit-identical to the old resize_bilinear + normalize.
    let mut xt = vec![(0usize, 0usize, 0f32); aw]; // (x0, x1, dx)
    for x in 0..aw {
        let sx = ((x as f32 + 0.5) * w as f32 / aw as f32 - 0.5).clamp(0.0, (w - 1) as f32);
        let x0 = sx.floor() as usize;
        xt[x] = (x0, (x0 + 1).min(w - 1), sx - x0 as f32);
    }
    for y in 0..ah {
        let sy = ((y as f32 + 0.5) * h as f32 / ah as f32 - 0.5).clamp(0.0, (h - 1) as f32);
        let y0 = sy.floor() as usize;
        let dy = sy - y0 as f32;
        let (r0, r1) = (y0 * w * 3, (y0 + 1).min(h - 1) * w * 3);
        for x in 0..aw {
            let (x0, x1, dx) = xt[x];
            for c in 0..3 {
                let a = rgb[r0 + x0 * 3 + c] as f32;
                let b = rgb[r0 + x1 * 3 + c] as f32;
                let cc = rgb[r1 + x0 * 3 + c] as f32;
                let d = rgb[r1 + x1 * 3 + c] as f32;
                let v = a * (1. - dx) * (1. - dy) + b * dx * (1. - dy) + cc * (1. - dx) * dy + d * dx * dy;
                out[(y * aw + x) * 3 + c] = (v - 127.5) / 127.5;
            }
        }
    }
    Ok((out, aw, ah))
}

const fn al(v: usize) -> usize {
    v.div_ceil(40) * 40
}

/// Bilinearly re-sample the SIDE x SIDE learned position table into the patch grid (ggml upscale,
/// align_corners = false, no antialias). row-major [yp][xp][d] output, xp fastest.
fn interp_posemb(table: &[f32], npw: usize, nph: usize, out: &mut [f32]) {
    for y in 0..nph {
        let sy = ((y as f32 + 0.5) * SIDE as f32 / nph as f32 - 0.5).clamp(0.0, (SIDE - 1) as f32);
        let y0 = sy.floor() as usize;
        let dy = sy - y0 as f32;
        let y1 = (y0 + 1).min(SIDE - 1);
        for x in 0..npw {
            let sx = ((x as f32 + 0.5) * SIDE as f32 / npw as f32 - 0.5).clamp(0.0, (SIDE - 1) as f32);
            let x0 = sx.floor() as usize;
            let dx = sx - x0 as f32;
            let x1 = (x0 + 1).min(SIDE - 1);
            let o = (y * npw + x) * D_VIT;
            for d in 0..D_VIT {
                let a = table[(y0 * SIDE + x0) * D_VIT + d];
                let b = table[(y0 * SIDE + x1) * D_VIT + d];
                let c = table[(y1 * SIDE + x0) * D_VIT + d];
                let e = table[(y1 * SIDE + x1) * D_VIT + d];
                out[o + d] = a * (1. - dx) * (1. - dy) + b * dx * (1. - dy) + c * (1. - dx) * dy + e * dx * dy;
            }
        }
    }
}

/// One vision forward pass. Owned by the Card; run only while no text pass is in flight.
pub struct Vision {
    pub mm: Mmproj,
    sc: VScratch,
    gemm_f32: std::sync::Arc<gpu::Pipe>,
    gemm_q8: std::sync::Arc<gpu::Pipe>,
    t_patch: std::sync::Arc<gpu::Pipe>,
    t_norm: std::sync::Arc<gpu::Pipe>,
    t_rope: std::sync::Arc<gpu::Pipe>,
    t_attn: std::sync::Arc<gpu::Pipe>,
    t_unshuffle: std::sync::Arc<gpu::Pipe>,
    t_ew1024: [std::sync::Arc<gpu::Pipe>; 3], // D=1024 modes 0..2
    t_ew4096: std::sync::Arc<gpu::Pipe>,      // D=4096 mode 1
    t_ew5: std::sync::Arc<gpu::Pipe>,         // posemb add (D=1024 mode 5)
    t_ew6: std::sync::Arc<gpu::Pipe>,         // copy (D=1024 mode 6): CLS row
    stream: bool,
}

// dense, TK=16, KS=1, waveskip on; the L-020a5 FP16 staging constant is appended at build time

impl Vision {
    pub fn new(g: &Gpu, bufs: &Bufs, logits: &Slice, mm: Mmproj) -> Result<Vision> {
        let hp = mm.hp;
        let sc = VScratch::new(g, bufs, logits, &hp)?;
        let mut gs = vec![0u32, 0, 16, 8, 16, 1, 0, 0, 8, 1, crate::engine::gemm2_f16()];
        gs[0] = 0; // F32
        let gemm_f32 = g.pipe("gemm2", &gs)?;
        gs[0] = 2; // Q8_0
        let gemm_q8 = g.pipe("gemm2", &gs)?;
        // L-015: single-chunk attention (CK = the largest possible row count): no key-chunk split at any image
        // size, so vit_attn writes its output in place over the roped Q and the oa/om planes + merge pass go away.
        let attn_ck = (hp.max_tokens * MERGE * MERGE + 1) as u32;
        Ok(Vision {
            mm,
            sc,
            gemm_f32,
            gemm_q8,
            t_patch: g.pipe("vit_patch", &[])?,
            t_norm: g.pipe("vit_norm", &[1024])?,
            t_rope: g.pipe("vit_rope2d", &[])?,
            t_attn: g.pipe("vit_attn", &[attn_ck])?,
            t_unshuffle: g.pipe("vit_unshuffle", &[])?,
            t_ew1024: [g.pipe("vit_ew", &[1024, 0])?, g.pipe("vit_ew", &[1024, 1])?, g.pipe("vit_ew", &[1024, 2])?],
            t_ew4096: g.pipe("vit_ew", &[4096, 1])?,
            t_ew5: g.pipe("vit_ew", &[1024, 5])?,
            t_ew6: g.pipe("vit_ew", &[1024, 6])?,
            stream: std::env::var("CHERRY_VISION_STREAM").map_or(true, |v| v != "0"),
        })
    }

    /// Stream mode: block copies on the transfer queue, one slot ahead of the compute that consumes them.
    /// Each iteration: copy(il+1) [waits for the fence of compute il-1, which last read slot^1] then compute il.
    #[allow(clippy::too_many_arguments)]
    fn gemm(r: &mut Rec, g: &Gpu, pipe: &gpu::Pipe, w: u64, row_bytes: usize, x: &Slice, ldx: usize, y: &Slice, ldy: usize, k: usize, m: usize, n: usize) -> Result<()> {
        let push = Push::new()
            .p(w)
            .p(x.addr)
            .p(y.addr)
            .p(0)
            .p(0)
            .p(0)
            .p(0)
            .p(0)
            .u(row_bytes as u32)
            .u(k as u32)
            .u(m as u32)
            .u(n as u32)
            .u(ldx as u32)
            .u(ldy as u32)
            .u(0)
            .u(0)
            .u(0);
        if std::env::var("CHERRY_VISION_DEBUG").is_ok() {
            eprintln!(
                "dbg gemm#{w:x} x={:x} y={:x} rb={row_bytes} k={k} m={m} n={n} ldx={ldx} ldy={ldy} grid=({},{},1)",
                x.addr,
                y.addr,
                ((m + 127) / 128),
                ((n + 127) / 128),
            );
        }
        r.dispatch(g, pipe, &push, (((m + 127) / 128) as u32, ((n + 127) / 128) as u32, 1));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn ew(r: &mut Rec, g: &Gpu, pipe: &gpu::Pipe, d: usize, x: &Slice, bias: u64, ls: u64, acc: &Slice, p2: &Slice, y: &Slice, rows: usize) -> Result<()> {
        let push = Push::new().p(x.addr).p(bias).p(ls).p(acc.addr).p(p2.addr).p(y.addr);
        r.dispatch(g, pipe, &push, ((rows * d / 1024).max(1) as u32, 1, 1));
        Ok(())
    }

    fn norm(r: &mut Rec, g: &Gpu, pipe: &gpu::Pipe, x: &Slice, w: u64, b: u64, y: &Slice, rows: usize, eps: f32) -> Result<()> {
        let push = Push::new().p(x.addr).p(w).p(b).p(y.addr).f(eps);
        r.dispatch(g, pipe, &push, (rows as u32, 1, 1));
        Ok(())
    }

    /// Full encode. Returns the [n_img][lm_d] embeddings in token order (x-fastest merged rows).
    pub fn encode(&mut self, g: &Gpu, rgb: &[u8], w: usize, h: usize) -> Result<Vec<f32>> {
        let t0 = std::time::Instant::now();
        // L-015 breakdown: CHERRY_VISION_TIME=1 phase totals (pipeline untouched), =2 additionally fences
        // each ViT stage (A ln1+kv+rope / B attention+o / C MLP) so GPU-side stage costs become measurable,
        // =3 additionally times the raw per-block host->device weight stream on the transfer queue.
        let vtime: u32 = std::env::var("CHERRY_VISION_TIME").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let sync_stage = vtime >= 2;
        let mut t_host = (0f64, 0f64, 0f64); // preprocess, posemb/staging, host-side stream waits
        let mut t_stage = (0f64, 0f64, 0f64); // per-block stage A / B / C GPU time (sync_stage only)
        if let Ok(p) = std::env::var("CHERRY_VISION_MMDUMP") {
            let raw = unsafe { std::slice::from_raw_parts(self.mm.host.ptr, self.mm.host.bytes) };
            std::fs::write(&p, raw).map_err(|e| anyhow::anyhow!("mmdump: {e}"))?;
            eprintln!("dbg mmdump {} MiB @ {}", raw.len() >> 20, p);
            eprintln!(
                "dbg offs cls={} clspos={} lnw={} lnb={} patch={} posemb={} blk={} mm={} blkbytes={} slotstride={} mm_bytes={}",
                self.mm.o_cls, self.mm.o_clspos, self.mm.o_lnw, self.mm.o_lnb, self.mm.o_patch, self.mm.o_posemb,
                self.mm.o_blk, self.mm.o_mm, self.mm.blk_bytes, self.sc.slot_stride, self.mm.mm_bytes
            );
        }
        if std::env::var("CHERRY_VISION_DEBUG").is_ok() {
            for (nm, off, n) in [
                ("cls", 0usize, D_VIT),
                ("clspos", D_VIT, D_VIT),
                ("lnw", self.mm.o_lnw, D_VIT),
                ("lnb", self.mm.o_lnb, D_VIT),
                ("patchw0", self.mm.o_patch, 16),
                ("patchw1023", self.mm.o_patch + 1023 * PATCH_STRIDE_F * 4, 16),
            ] {
                let d = self.mm.slice.read::<f32>(off / 4, n);
                let nn = d.iter().filter(|x| !x.is_finite()).count();
                eprintln!("dbg mm {nm}: {nn} nonfinite/{n} first={:?}", &d[..4.min(n)]);
            }
        }
        let tp = std::time::Instant::now();
        let (img, aw, ah) = preprocess(rgb, w, h, &self.mm.hp)?;
        if vtime >= 1 {
            t_host.0 = tp.elapsed().as_secs_f64() * 1e3;
        }
        let npw = aw / PATCH;
        let nph = ah / PATCH;
        let np = npw * nph;
        let nq = np + 1;
        let n_img = np / 4;
        ensure!(np <= self.mm.hp.max_tokens * 4, "vision grid {np} patches over the cap");
        // host staging: pixels + position table (CLS row first)
        let th = std::time::Instant::now();
        self.sc.host_img_sl.write(0, &img);
        if std::env::var("CHERRY_VISION_DEBUG").is_ok() {
            let rt6 = self.sc.host_img_sl.read::<f32>(0, 6);
            eprintln!("dbg img cpu={:?} gpu={:?} aw={aw} ah={ah} npw={npw} nph={nph}", &img[..6.min(img.len())], rt6);
        }
        let mut pe = vec![0f32; nq * D_VIT];
        {
            let mut stage = vec![0f32; np * D_VIT];
            let cls = self.mm.slice.read::<f32>(self.mm.o_cls / 4, D_VIT);
            let clspos = self.mm.slice.read::<f32>(self.mm.o_clspos / 4, D_VIT);
            for d in 0..D_VIT {
                pe[d] = cls[d] + clspos[d];
            }
            if npw == SIDE && nph == SIDE {
                let t = self.mm.slice.read::<f32>(self.mm.o_posemb / 4, SIDE * SIDE * D_VIT);
                stage.copy_from_slice(&t);
            } else {
                let t = self.mm.slice.read::<f32>(self.mm.o_posemb / 4, SIDE * SIDE * D_VIT);
                interp_posemb(&t, npw, nph, &mut stage);
            }
            pe[D_VIT..].copy_from_slice(&stage);
        }
        self.sc.host_pe_sl.write(0, &pe);
        if vtime >= 1 {
            t_host.1 = th.elapsed().as_secs_f64() * 1e3;
        }

        let mm = &self.mm;
        let sc = &self.sc;
        let n_blk = mm.hp.n_blk;
        let dbg_il: usize = std::env::var("CHERRY_VISION_DBUIL").ok().and_then(|s| s.parse().ok()).unwrap_or(0);

        // Raw host->device weight stream, fenced per block (profile-only, CHERRY_VISION_TIME=3).
        if vtime >= 3 {
            let mut rc = Rec::new(g, true)?;
            let fc = g.fence()?;
            let tcopy = std::time::Instant::now();
            for il in 0..n_blk {
                rc.begin(g, false)?;
                copy_blk(g, mm, sc, &mut rc, il, il & 1)?;
                rc.end(g)?;
                gpu::submit(g, g.tq, rc.cb, fc)?;
                gpu::wait(g, fc, 0)?;
            }
            let tot = tcopy.elapsed().as_secs_f64() * 1e3;
            eprintln!("vtime copy: {tot:.1} ms for {n_blk} x {:.1} MiB = {:.0} MiB/s", mm.blk_bytes as f64 / (1 << 20) as f64, (n_blk * mm.blk_bytes) as f64 / (tot / 1e3) / (1 << 20) as f64);
            unsafe {
                g.device.destroy_fence(fc, None);
                g.device.free_command_buffers(g.tpool, &[rc.cb]);
            }
        }

        // Streaming hand-off: block il+1's copy (transfer ring, into slot (il+1)&1) is submitted while block il
        // computes on the compute ring. Two host fence waits enforce the slot ping-pong without device-side
        // cross-queue dependencies: before a copy starts, the compute that last READ that slot (il-1) is done
        // (wait fqs[il-1]); before a compute command buffer is submitted, its block's copy is done.
        // L-015: the copy fences ping-pong by slot parity. The old single reused fence made the wait at the
        // top of the compute submission wait for the copy submitted ONE ROUND TOO LATE (block il+1's copy,
        // just started) instead of block il's (submitted last round, long landed while compute ran) - the
        // whole 39 ms weight stream serialized against compute. Parity fences give the copy a full block of
        // compute time to overlap; the measured host wait drops to ~0.
        let mut rt2 = [Rec::new(g, true)?, Rec::new(g, true)?];
        let ft2 = [g.fence()?, g.fence()?]; // completion of the last copy INTO each slot
        let mut fqs: Vec<vk::Fence> = Vec::with_capacity(n_blk);
        let mut cbs = vec![rt2[0].cb, rt2[1].cb];
        if self.stream {
            rt2[0].begin(g, false)?;
            copy_blk(g, mm, sc, &mut rt2[0], 0, 0)?;
            rt2[0].end(g)?;
            gpu::submit(g, g.tq, rt2[0].cb, ft2[0])?;
            gpu::wait(g, ft2[0], 0)?; // block 0 is needed by the very first compute; later copies overlap
        }

        // Stem (patchify) and the MLP run over RQ-row chunks; everything else is full-row (see the RQ comment).
        let nz = 1u32; // single key chunk (attention pipe CK = np_max + 1): output in place over q, no planes/merge
        let nch = nq.div_ceil(RQ);
        let rc_last = RQ.min(nq - (nch - 1) * RQ);
        let rb0 = f32_bytes(D_VIT);
        for il in 0..n_blk {
            let slot = il & 1;
            let tw = if vtime >= 1 { Some(std::time::Instant::now()) } else { None };
            if self.stream && il + 1 < n_blk {
                let dst = slot ^ 1;
                if il >= 1 {
                    gpu::wait(g, fqs[il - 1], 0)?;
                }
                // Wait for the previous copy on rt2[dst] before resetting/reusing it (Vulkan CB lifetime).
                if il >= 2 {
                    gpu::wait(g, ft2[dst], 0)?;
                }
                rt2[dst].begin(g, false)?;
                copy_blk(g, mm, sc, &mut rt2[dst], il + 1, dst)?;
                rt2[dst].end(g)?;
                gpu::submit(g, g.tq, rt2[dst].cb, ft2[dst])?;
            }
            let mut rq = Rec::new(g, false)?;
            rq.begin(g, false)?;
            if self.stream {
                if il >= 1 {
                    gpu::wait(g, ft2[slot], 0)?; // the copy of THIS block (submitted last round) landed
                }
            } else {
                // The slot copy must NOT be in the same submission as the gemms that read the slot with
                // scalar loads: ACO scalar cache lines go stale across dispatches (common.glsl note;
                // QTEST with an early-flushed copy is exact, same-submission reads are not).
                let mut rc0 = Rec::new(g, false)?;
                rc0.begin(g, false)?;
                copy_blk(g, mm, sc, &mut rc0, il, slot)?;
                rc0.end(g)?;
                let fw = g.fence()?;
                gpu::submit(g, g.cq, rc0.cb, fw)?;
                gpu::wait(g, fw, 0)?;
                fqs.push(fw);
                cbs.push(rc0.cb);
            }
            if let Some(tw) = tw {
                t_host.2 += tw.elapsed().as_secs_f64() * 1e3;
            }
            let s = sc.slots.at(slot * sc.slot_stride);
            let bo = |o: usize| s + o as u64;
            let mut tseg = std::time::Instant::now();
            // stage A: il 0 stem (patchify -> patch gemm -> + posemb -> pre-LN, RQ-row chunks) + ln1 over ALL
            // rows + K/V GEMMs + k/v rope over all rows (cur / k / v / x are fully resident - L-015)
            if il == 0 {
                for c in 0..nch {
                    let r0 = c * RQ;
                    let rc = RQ.min(nq - r0);
                    let cur_c = sc.cur.sub(r0 * rb0, rc * rb0);
                    if c == 0 {
                        // CLS row = class_embd + class_position_embd (staged already summed in host)
                        let p2 = sc.host_pe_sl.sub(0, rb0);
                        Vision::ew(&mut rq, g, &self.t_ew6, D_VIT, &sc.x, 0, 0, &sc.x, &p2, &sc.x, 1)?;
                    }
                    let p0 = r0.saturating_sub(1); // the patch feeding row r0 starts one earlier when r0 > 0
                    let rp = if c == 0 { rc - 1 } else { rc };
                    let push = Push::new().p(sc.host_img_sl.addr).p(sc.p.addr).u(npw as u32).u(aw as u32).u(p0 as u32);
                    rq.dispatch(g, &self.t_patch, &push, (rp as u32, 1, 1));
                    if std::env::var("CHERRY_VISION_DEBUG").is_ok() {
                        self.flush_rq(g, &mut rq)?;
                        self.dump1(g, "stem_img", &sc.host_img_sl, 40 * 40 * 3)?;
                        self.dump1(g, "stem_p", &sc.p, rp * 1216)?;
                    }
                    // patch rows -> token rows [r0 .. r0 + rc): CLS occupies global row 0, so the first chunk
                    // writes x at row 1; later chunks index x locally (local row = r0-relative)
                    let (xs, pe_s) = if c == 0 {
                        (sc.x.sub(rb0, rp * rb0), sc.host_pe_sl.sub(rb0, rp * rb0))
                    } else {
                        (sc.x.sub(0, rp * rb0), sc.host_pe_sl.sub(r0 * rb0, rp * rb0))
                    };
                    Vision::gemm(&mut rq, g, &self.gemm_f32, mm.a(mm.o_patch), PATCH_STRIDE_F * 4, &sc.p, 1216, &xs, D_VIT, 1200, D_VIT, rp)?;
                    Vision::ew(&mut rq, g, &self.t_ew5, D_VIT, &xs, 0, 0, &xs, &pe_s, &xs, rp)?;
                    if std::env::var("CHERRY_VISION_DEBUG").is_ok() {
                        self.flush_rq(g, &mut rq)?;
                        self.dump1(g, "stem_conv", &xs, rp * D_VIT)?;
                        self.dump1(g, "stem_x", &sc.x, rc * D_VIT)?;
                    }
                    Vision::norm(&mut rq, g, &self.t_norm, &sc.x, mm.a(mm.o_lnw), mm.a(mm.o_lnb), &cur_c, rc, mm.hp.eps)?;
                }
            }
            Vision::norm(&mut rq, g, &self.t_norm, &sc.cur, bo(BO.ln1w), bo(BO.ln1b), &sc.x, nq, mm.hp.eps)?;
            Vision::gemm(&mut rq, g, &self.gemm_q8, bo(BO.k_w), ROW_Q8_1K, &sc.x, D_VIT, &sc.k, D_VIT, 1024, 1024, nq)?;
            Vision::gemm(&mut rq, g, &self.gemm_q8, bo(BO.v_w), ROW_Q8_1K, &sc.x, D_VIT, &sc.v, D_VIT, 1024, 1024, nq)?;
            {
                // rope for k/v in place over all rows; q is roped in place in stage B.
                let push = Push::new().p(0).p(0).p(0)
                    .p(sc.k.addr).p(bo(BO.k_b)).p(sc.k.addr)
                    .p(sc.v.addr).p(bo(BO.v_b)).p(sc.v.addr)
                    .u(npw as u32).u(0u32).u(0u32);
                rq.dispatch(g, &self.t_rope, &push, (nq as u32, 1, 1));
            }
            if sync_stage {
                // profile-only stage fence: end + submit + wait, then re-open for the next stage
                rq.end(g)?;
                let fq = g.fence()?;
                gpu::submit(g, g.cq, rq.cb, fq)?;
                gpu::wait(g, fq, 0)?;
                fqs.push(fq);
                cbs.push(rq.cb);
                t_stage.0 += tseg.elapsed().as_secs_f64() * 1e3;
                rq = Rec::new(g, false)?;
                rq.begin(g, false)?;
                tseg = std::time::Instant::now();
            }
            if std::env::var("CHERRY_VISION_DEBUG").is_ok() && dbg_il == il {
                // commit the stage so the dump CB observes it, then continue recording on a fresh CB
                rq.end(g)?;
                let fq = g.fence()?;
                gpu::submit(g, g.cq, rq.cb, fq)?;
                gpu::wait(g, fq, 0)?;
                fqs.push(fq);
                cbs.push(rq.cb);
                rq = Rec::new(g, false)?;
                rq.begin(g, false)?;
                self.dbg_dump(g, &format!("A{il}"), nq, rc_last)?;
            }
            // stage B: Q GEMM over all rows (ln1 output is fully resident from stage A - no re-norm), 2D RoPE
            // in place, single-chunk attention writing its output in place over the roped Q (the att = q
            // alias), O GEMM into x (the ln1 values in x are spent by the Q GEMM), residual + layerscale -> cur.
            Vision::gemm(&mut rq, g, &self.gemm_q8, bo(BO.q_w), ROW_Q8_1K, &sc.x, D_VIT, &sc.q, D_VIT, 1024, 1024, nq)?;
            {
                let push = Push::new().p(sc.q.addr).p(bo(BO.q_b)).p(sc.q.addr)
                    .p(0).p(0).p(0).p(0).p(0).p(0)
                    .u(npw as u32).u(0u32).u(0u32);
                rq.dispatch(g, &self.t_rope, &push, (nq as u32, 1, 1));
            }
            let push = Push::new().p(sc.q.addr).p(sc.k.addr).p(sc.v.addr).p(sc.q.addr).p(0).p(0).u(nq as u32).u(nq as u32).u(nz).f(1.0 / (HD as f32).sqrt());
            rq.dispatch(g, &self.t_attn, &push, (((nq + 31) / 32) as u32, HEADS as u32, nz));
            Vision::gemm(&mut rq, g, &self.gemm_q8, bo(BO.o_w), ROW_Q8_1K, &sc.q, D_VIT, &sc.x, D_VIT, 1024, 1024, nq)?;
            Vision::ew(&mut rq, g, &self.t_ew1024[2], D_VIT, &sc.x, bo(BO.o_b), bo(BO.ls1), &sc.cur, &sc.x, &sc.x, nq)?;
            if std::env::var("CHERRY_VISION_CHUNKDBG").is_ok() && il == dbg_il {
                self.flush_rq(g, &mut rq)?;
                self.dump1(g, "cur", &sc.cur, nq * D_VIT)?;
                self.dump1(g, "o", &sc.x, nq * D_VIT)?;
                self.dump1(g, "att", &sc.q, nq * D_VIT)?;
                rq.begin(g, false)?;
            }
            if std::env::var("CHERRY_VISION_DEBUG").is_ok() && dbg_il == il {
                rq.end(g)?;
                let fq = g.fence()?;
                gpu::submit(g, g.cq, rq.cb, fq)?;
                gpu::wait(g, fq, 0)?;
                fqs.push(fq);
                cbs.push(rq.cb);
                rq = Rec::new(g, false)?;
                rq.begin(g, false)?;
                self.dbg_dump(g, &format!("B{il}"), nq, rc_last)?;
            }
            if sync_stage {
                rq.end(g)?;
                let fq = g.fence()?;
                gpu::submit(g, g.cq, rq.cb, fq)?;
                gpu::wait(g, fq, 0)?;
                fqs.push(fq);
                cbs.push(rq.cb);
                t_stage.1 += tseg.elapsed().as_secs_f64() * 1e3;
                rq = Rec::new(g, false)?;
                rq.begin(g, false)?;
                tseg = std::time::Instant::now();
            }
            // stage C: ln2 + MLP (erf-GELU) + residual/layerscale
            for c in 0..nch {
                let r0 = c * RQ;
                let rc = RQ.min(nq - r0);
                let cur_c = sc.cur.sub(r0 * rb0, rc * rb0);
                Vision::norm(&mut rq, g, &self.t_norm, &cur_c, bo(BO.ln2w), bo(BO.ln2b), &sc.x, rc, mm.hp.eps)?;
                Vision::gemm(&mut rq, g, &self.gemm_q8, bo(BO.up_w), ROW_Q8_1K, &sc.x, D_VIT, &sc.mid, FFN, 1024, FFN, rc)?;
                Vision::ew(&mut rq, g, &self.t_ew4096, FFN, &sc.mid, bo(BO.fb_u), 0, &sc.mid, &sc.x, &sc.mid, rc)?;
                Vision::gemm(&mut rq, g, &self.gemm_q8, bo(BO.dn_w), ROW_Q8_4K, &sc.mid, FFN, &sc.x, D_VIT, 4096, 1024, rc)?;
                Vision::ew(&mut rq, g, &self.t_ew1024[2], D_VIT, &sc.x, bo(BO.fb_d), bo(BO.ls2), &cur_c, &sc.x, &sc.x, rc)?;
            }
            rq.end(g)?;
            let fq = g.fence()?;
            gpu::submit(g, g.cq, rq.cb, fq)?;
            cbs.push(rq.cb);
            fqs.push(fq);
            if sync_stage {
                gpu::wait(g, fq, 0)?;
                t_stage.2 += tseg.elapsed().as_secs_f64() * 1e3;
            } else if !self.stream {
                gpu::wait(g, fq, 0)?;
            }
        }
        let tblk = std::time::Instant::now();
        // projector (all slots free): copy the mm pair into the slot area, merge + two gemms -> fin -> rb
        let mut rq = Rec::new(g, false)?;
        rq.begin(g, false)?;
        let src = mm.slice.sub(mm.o_mm, mm.mm_bytes);
        rq.copy(g, &src, &sc.slots.sub(0, mm.mm_bytes), mm.mm_bytes);
        let push = Push::new().p(sc.cur.addr).p(sc.merged.addr).u(npw as u32);
        rq.dispatch(g, &self.t_unshuffle, &push, ((n_img * 4) as u32, 1, 1)) ;
        let lm_d = mm.hp.lm_d;
        for m0 in (0..n_img).step_by(RQ) {
            let rm = RQ.min(n_img - m0);
            let rows = sc.merged.sub(m0 * f32_bytes(FFN), rm * f32_bytes(FFN));
            if std::env::var("CHERRY_VISION_DEBUG").is_ok() && m0 == 0 {
                self.flush_rq(g, &mut rq)?;
                self.dump1(g, "pj_merged", &sc.merged, n_img * FFN)?;
                rq.begin(g, false)?;
            }
            Vision::gemm(&mut rq, g, &self.gemm_q8, sc.slots.at(0), ROW_Q8_4K, &rows, FFN, &sc.mid, FFN, 4096, 4096, rm)?;
            Vision::ew(&mut rq, g, &self.t_ew4096, FFN, &sc.mid, 0, 0, &sc.mid, &sc.x, &sc.mid, rm)?;
            if std::env::var("CHERRY_VISION_DEBUG").is_ok() && m0 == 0 {
                self.flush_rq(g, &mut rq)?;
                self.dump1(g, "pj_gelu", &sc.mid, rm * FFN)?;
                rq.begin(g, false)?;
            }
            let out = sc.fin.sub(m0 * f32_bytes(lm_d), rm * f32_bytes(lm_d));
            Vision::gemm(&mut rq, g, &self.gemm_q8, sc.slots.at(4096 * ROW_Q8_4K), ROW_Q8_4K, &sc.mid, FFN, &out, lm_d, 4096, lm_d, rm)?;
        }
        rq.copy(g, &sc.fin, &sc.rb, f32_bytes(n_img * lm_d));
        rq.end(g)?;
        let f = g.fence()?;
        gpu::submit(g, g.cq, rq.cb, f)?;
        cbs.push(rq.cb);
        gpu::wait(g, f, 1_000_000)?; // the whole ring is done: every block fence has signalled
        let out = sc.rb.read::<f32>(0, n_img * mm.hp.lm_d);
        unsafe {
            for fq in fqs {
                g.device.destroy_fence(fq, None);
            }
            for fq in ft2 {
                g.device.destroy_fence(fq, None);
            }
            g.device.destroy_fence(f, None);
            g.device.free_command_buffers(g.tpool, &[rt2[0].cb, rt2[1].cb]);
            g.device.free_command_buffers(g.pool, &cbs[2..]);
        }
        if vtime >= 1 {
            let tproj = tblk.elapsed().as_secs_f64() * 1e3;
            let total = t0.elapsed().as_secs_f64() * 1e3;
            eprintln!(
                "vtime {aw}x{ah} {n_img} tok [stream {}]: total {total:.1} ms | preproc {:.1} stagehost {:.1} (of which streamwait {:.1}) proj+readback {tproj:.1}",
                self.stream, t_host.0, t_host.1, t_host.2
            );
            if vtime >= 2 {
                eprintln!(
                    "vtime stages (fenced GPU, {n_blk} blocks): A {:.1} ms  B {:.1} ms  C {:.1} ms",
                    t_stage.0, t_stage.1, t_stage.2
                );
            }
        }
        Ok(out)
    }
}

impl Vision {
    /// Debug (CHERRY_VISION_DEBUG): copy the stage buffers back and report non-finite counts.
    /// single-buffer synchronous dump (debug: pin down WHEN values change)
    /// Flush the pending record queue (submit + wait) and re-open it. Debug-only: fences/CBs leak.
    fn flush_rq(&self, g: &Gpu, rq: &mut Rec) -> Result<()> {
        rq.end(g)?;
        let fw = g.fence()?;
        gpu::submit(g, g.cq, rq.cb, fw)?;
        gpu::wait(g, fw, 0)?;
        unsafe { g.device.free_command_buffers(g.pool, &[rq.cb]) };
        *rq = Rec::new(g, false)?;
        rq.begin(g, false)?;
        Ok(())
    }

    fn dump1(&self, g: &Gpu, tag: &str, sl: &gpu::Slice, floats: usize) -> Result<()> {
        if std::env::var("CHERRY_VISION_DEBUG").is_err() {
            return Ok(());
        }
        let bytes = (floats * 4).min(sl.bytes).min(self.sc.rb.bytes);
        let mut rd = Rec::new(g, false)?;
        rd.begin(g, false)?;
        rd.copy(g, sl, &self.sc.rb.sub(0, bytes), bytes);
        rd.end(g)?;
        let fr = g.fence()?;
        gpu::submit(g, g.cq, rd.cb, fr)?;
        gpu::wait(g, fr, 5_000_000)?;
        let d: Vec<f32> = self.sc.rb.read(0, bytes / 4);
        if let Ok(dir) = std::env::var("CHERRY_VISION_FILES") {
            let b: Vec<u8> = d.iter().flat_map(|f| f.to_le_bytes()).collect();
            let _ = std::fs::write(format!("{dir}/{tag}.f32"), &b);
        }
        unsafe { g.device.destroy_fence(fr, None); g.device.free_command_buffers(g.pool, &[rd.cb]) };
        Ok(())
    }

    fn dbg_dump(&self, g: &Gpu, tag: &str, nq: usize, rc: usize) -> Result<()> {
        let sc = &self.sc;
        for (nm, sl, n) in [("cur", &sc.cur, nq), ("x", &sc.x, rc), ("q", &sc.q, nq), ("k", &sc.k, nq), ("v", &sc.v, nq), ("p", &sc.p, rc), ("mid", &sc.mid, rc), ("slot", &sc.slots, 2), ("vw", &sc.slots.sub(BO.v_w, 2_359_296), 64), ("vb", &sc.slots.sub(BO.v_b, 4096), 1)] {
            let bytes = ((n * D_VIT * 4).min(sl.bytes)).min(sc.rb.bytes);
            let mut rd = Rec::new(g, false)?;
            rd.begin(g, false)?;
            rd.copy(g, sl, &sc.rb.sub(0, bytes), bytes);
            rd.end(g)?;
            let fr = g.fence()?;
            gpu::submit(g, g.cq, rd.cb, fr)?;
            gpu::wait(g, fr, 5_000_000)?;
            let d = sc.rb.read::<f32>(0, bytes / 4);
            if let Ok(dir) = std::env::var("CHERRY_VISION_FILES") {
                let p = format!("{dir}/{tag}_{nm}.f32");
                let b: Vec<u8> = d.iter().flat_map(|f| f.to_le_bytes()).collect();
                let _ = std::fs::write(&p, &b);
            }
            let nn: Vec<usize> = d.iter().enumerate().filter(|(_, x)| !x.is_finite()).map(|(i, _)| i).collect();
            eprintln!(
                "dbg {tag} {nm}: {} nonfinite/{} firstnan={:?} vals={:?}",
                nn.len(),
                d.len(),
                &nn[..nn.len().min(6)],
                &d[..d.len().min(3)]
            );
            if nm == "slot" {
                let w: Vec<u32> = d.iter().take(3072).map(|f| f.to_bits()).collect();
                eprintln!("dbg slot u32={w:?}");
            }
            if nm == "vw" || nm == "vb" {
                let bytes: Vec<u8> = d.iter().flat_map(|f| f.to_le_bytes()).collect();
                std::fs::write(format!("/tmp/vdump/slot_{nm}.bin"), &bytes).ok();
            }
            unsafe { g.device.destroy_fence(fr, None); g.device.free_command_buffers(g.pool, &[rd.cb]) };
        }
        Ok(())
    }
}

/// One block of packed weights, pinned host -> slot.
fn copy_blk(g: &Gpu, mm: &Mmproj, sc: &VScratch, r: &mut Rec, il: usize, slot: usize) -> Result<()> {
    let src = mm.slice.sub(mm.o_blk + il * mm.blk_bytes, mm.blk_bytes);
    let dst = sc.slots.sub(slot * sc.slot_stride, mm.blk_bytes);
    r.copy(g, &src, &dst, mm.blk_bytes);
    Ok(())
}
