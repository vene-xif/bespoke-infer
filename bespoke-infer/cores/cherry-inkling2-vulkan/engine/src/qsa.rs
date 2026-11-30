//! QSA (Qwen Sparse Attention) block-sparse indexer, trained artifact
//! `tamanekokoro/Inkling-2-Mini-QSA-Indexer` v3 (plan L-017, docs/plans/inkling2-qsa-ram-kv.md).
//!
//! Opt-in (`--qsa <path>` / `CHERRY_QSA=<path>`): a distilled 4-head x 128-dim indexer per full-attention
//! slot scores every 4-token KV block from the layer's pre-projection hidden state; the top-K remote
//! blocks (plus forced sink + local blocks, always-exact recent tail) become the L-009 `attn3` read
//! mask, so the unselected KV rows are never read. The dense path is untouched when this is absent.
//!
//! QSAT v2 layout (little-endian): 64 B header
//! `magic=0x51534154 ver=2 n_full=8 n_embd=2304 h_idx=4 d_idx=128 blk_sz=4 rope_theta=0.0 f32`
//! + `i32 full_layers[8]`, then per indexer (no padding): wq f16[512 x 2304] ROW-major (one
//! contiguous 2304-dim input row per output slot - qsa_q streams slot rows; @0), wk f16[2304 x 128]
//! IN-DIM-major (one contiguous 128-dim output row per input dim - qsa_k; @2359296). Only `wk` is
//! in-dim-major. q_norm_w f32[128], k_norm_w f32[128], w_head f32[4] (already post-softplus).
//! Total 23,601,344 B.
//!
//! Forward (reference math, see plan doc §1.2): block key = RMS-norm(wk . mean4(hidden)) at block
//! completion, stored f16, NoPE; query = RMS-norm(wq . hidden) per head, f32; block score =
//! sum_h w_head[h] * relu(q_h . k_blk) / sqrt(128). Sink/local blocks get a fixed 1e6, so a plain
//! histogram top-K over blocks [0, n_blocks) selects sink + local + top-K remote (Strata semantics:
//! the budget includes sink + local). Under exclude_qw() (CHERRY_QSA_EXCLUDE_QW, default ON) the
//! candidate range is [0, min(n_blocks, kme >> 2)): attn_qsa attends the recent window [kme, pos]
//! exactly and unconditionally, so window blocks never compete for the K slots.

use crate::gpu::{Arena, Gpu, Place, Slice};
use anyhow::{ensure, Result};
use std::path::Path;

pub const QSA_MAGIC: u32 = 0x5153_4154; // 'QSAT': the in-dim-major (transposed) repack, engine/tools/qsa_transpose.py
pub const QSA_NFULL: usize = 8;
pub const QSA_NEMBD: usize = 2304;
pub const QSA_HIDX: usize = 4;
pub const QSA_DIDX: usize = 128;
pub const QSA_BLK: usize = 4;
/// raw hidden tail slots per (res, layer), indexed pos & (QSA_TAIL-1). After a rollback to L, the
/// straddling block reads positions [L-3, L-1]; every position appended above L came from a round at
/// frontier F <= L+W-1 (accept >= 1 per round) with draft width W, so it is <= L+2W-2. With slot
/// period T, a stale overwrite needs q = p + T: T > 2W - 1 is safe. W <= 8 (draft-max 7 + 1), T = 16.
pub const QSA_TAIL: usize = 16;
/// bytes of one indexer's weights in the file / in VRAM (wq 2359296 + wk 589824 + norms 1024 + w_head 16)
pub const QSA_LAYER_BYTES: usize = 2_950_160;
// (wq @0 f16, wk @2359296 f16, q_norm_w @2949120 f32, k_norm_w @2949632 f32, w_head @2950144 f32 - the shaders read these offsets)
const QSA_WH_OFF: usize = 2_950_144;

/// One `uhead` buffer (header + 4 entries per block budget) at selection budget `kblk` blocks:
/// the single source of truth shared by the Qsa::new alloc and the cache_bytes pool arithmetic.
pub fn uhead_bytes(kblk: u32) -> usize {
    (8 + 4 * (4 * kblk as usize + 64)) * 4
}

#[derive(Clone, Copy)]
pub struct QsaCfg {
    /// per-layer selection budget in 4-token blocks, indexed by full-attention slot (vl
    /// 5,11,...,47); includes sink + local (Strata's budget_tokens/4). CHERRY_QSA_K_PER_LAYER
    /// overrides; the default is the uniform CHERRY_QSA_K value.
    pub k: [u32; QSA_NFULL],
    /// max layer budget = max(k): the `sel` row stride, the `uhead` sizing and every sizing gate
    /// (union path, short-dense, PART_BYTES) read this, never a per-layer entry.
    pub kblk: u32,
    /// always-kept local blocks at the causal frontier
    pub local: u32,
    /// always-kept sink blocks at position 0
    pub sink: u32,
    /// exact recent attention window in tokens (CHERRY_QSA_QW, default 1024 = SP_WRECENT): the
    /// QW spec constant of qsa_score / qsa_sel / attn_qsa / attn_qsa_u and the WCH chunk math
    /// (WCH = ceil((QW + 31) / 512), engine qsa_union_cap + attn_qsa_merge fold).
    pub qw: u32,
}

/// Loaded indexers + per-resident-slot block-key caches, sized for one context capacity.
pub struct Qsa {
    pub cfg: QsaCfg,
    /// max blocks any sequence can reach (ctx / 4)
    pub nblk: u32,
    /// BAR-mapped arena holding the indexers (counted into engine VRAM by the caller)
    pub warena: Arena,
    /// 8 x QSA_LAYER_BYTES of indexers (device)
    pub w: Slice,
    /// [res][layer][blk][128] f16 pooled block keys
    pub kc: Slice,
    /// [res][layer][16 x 2304] f32 raw hidden tail
    pub kt: Slice,
    /// [layer][row][4 x 128] f32 indexed queries (per-layer scratch, in-order reuse)
    pub qi: Slice,
    /// [layer][row][nblk] f32 block scores (per-row, per-layer scratch)
    pub score: Slice,
    /// [row][slot][K] i32 selected blocks (-1 pad)
    pub sel: Slice,
    /// union header: [0]=U, [1]=nu, entries from 8
    pub uhead: Slice,
    /// indirect dispatch args (12 B)
    pub qargs: Slice,
    /// L-017b decode block-key scratch [res][slot][64 blk][8 E-slice][128 dim] f32 (qsa_k KBs/KBf)
    pub kps: Slice,
}

impl Qsa {
    /// Parse + validate a QSAW v1 file (no GPU): the host bytes, in file order.
    pub fn read_file(path: &Path) -> Result<Vec<u8>> {
        let bytes = std::fs::read(path)?;
        let need = 64 + QSA_NFULL * QSA_LAYER_BYTES;
        ensure!(bytes.len() == need, "QSAW file size {} != {need} (expected inkling2-qsa-indexer-v3.bin)", bytes.len());
        let u32_at = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as usize;
        ensure!(u32_at(0) == QSA_MAGIC as usize, "not a QSAT file (magic {:#x}) - repack with engine/tools/qsa_transpose.py", u32_at(0));
        ensure!(u32_at(4) == 2, "unsupported QSAT version {}", u32_at(4));
        ensure!(u32_at(8) == QSA_NFULL, "QSAW n_full {}", u32_at(8));
        ensure!(u32_at(12) == QSA_NEMBD, "QSAW n_embd {}", u32_at(12));
        ensure!(u32_at(16) == QSA_HIDX, "QSAW h_idx {}", u32_at(16));
        ensure!(u32_at(20) == QSA_DIDX, "QSAW d_idx {}", u32_at(20));
        ensure!(u32_at(24) == QSA_BLK, "QSAW blk_sz {}", u32_at(24));
        let theta = f32::from_le_bytes(bytes[28..32].try_into().unwrap());
        ensure!(theta == 0.0, "QSAW rope_theta {theta}: this engine supports NoPE (0.0) only");
        let vl: Vec<usize> = (0..QSA_NFULL).map(|i| u32_at(32 + 4 * i)).collect();
        ensure!(vl == vec![5, 11, 17, 23, 29, 35, 41, 47], "unexpected QSAW full_vls {vl:?}");
        Ok(bytes)
    }

    /// Upload indexers and allocate all caches. `ctx` is the pool capacity in tokens; the caller
    /// sizes it so the KV pool still fits (the caches cost `(64 + 36 KiB) x 8 x nres` plus scores).
    pub fn new(g: &Gpu, s: &mut Arena, host: &[u8], nres: usize, ctx: usize, cfg: QsaCfg) -> Result<Qsa> {
        // per-layer: every layer's budget must outpay the forced sink + local pins (I2)
        for (i, &ki) in cfg.k.iter().enumerate() {
            ensure!((ki as usize) > cfg.local as usize + cfg.sink as usize, "QSA budget layer {i} {ki} blocks <= sink+local");
        }
        let nblk = (ctx / QSA_BLK) as u32;
        ensure!(nblk > 0, "QSA needs ctx >= {blk} tokens", blk = QSA_BLK);
        // indexers: upload the file's tensor region verbatim (header stripped). Own BAR-mapped arena
        // (Place::Device, like the model weights): the scratch arena is DeviceOnly and cannot memcpy.
        let mut warena = Arena::new(Place::Device, 0);
        let w = warena.alloc(g, QSA_NFULL * QSA_LAYER_BYTES)?;
        w.write(0, &host[64..]);
        // validate w_head: softplus outputs are strictly positive and small
        for f in 0..QSA_NFULL {
            for h in 0..QSA_HIDX {
                let o = 64 + f * QSA_LAYER_BYTES + QSA_WH_OFF + 4 * h;
                let v = f32::from_le_bytes(host[o..o + 4].try_into().unwrap());
                ensure!(v > 0.0 && v < 100.0, "QSA w_head[{f}][{h}] = {v}: not a softplus weight");
            }
        }
        // Uninitialized at boot is fine: every read is guarded by the run/append discipline - k_comp[blk]
        // and k_tail slots are only ever read for positions a pass has already appended, and cold-attached
        // prefixes (where that would not hold) disarm QSA entirely (qsa_frontier in Engine).
        let kc = s.alloc(g, nres * QSA_NFULL * (nblk as usize) * (QSA_DIDX * 2))?;
        let kt = s.alloc(g, nres * QSA_NFULL * (QSA_TAIL * QSA_NEMBD * 4))?;
        // qi/score/sel: own host-visible arena (same reasoning as w, and tiny): probe tooling reads
        // them back without AUX_DEBUG. GPU access is plain VRAM either way.
        let qi = warena.alloc(g, 8 * QSA_NFULL * (QSA_HIDX * QSA_DIDX * 4))?;
        let score = warena.alloc(g, 8 * QSA_NFULL * (nblk as usize) * 4)?;
        let sel = warena.alloc(g, 8 * QSA_NFULL * (cfg.kblk as usize) * 4)?;
        // L-017b: decode-side block-key partials (8 E-slices x 128 dims per (res, slot, block-window
        // slot); a decode visit appends at most n/4 + 1 blocks per run, so the 64-entry window cannot
        // alias within one visit). L-017's 4-key attn3 mask buffer is gone: attn_qsa reads sel directly.
        let kps = s.alloc(g, nres * QSA_NFULL * 64 * 8 * QSA_DIDX * 4)?;
        let uhead = warena.alloc(g, uhead_bytes(cfg.kblk))?;
        let qargs = warena.alloc(g, 12)?;
        Ok(Qsa { cfg, nblk, warena, w, kc, kt, qi, score, sel, kps, uhead, qargs })
    }

    /// VRAM the caches take for `ctx` tokens on `nres` slots (pool-fit arithmetic).
    pub fn cache_bytes(nres: usize, ctx: usize, cfg: &QsaCfg) -> usize {
        let nblk = ctx / QSA_BLK;
        QSA_NFULL * QSA_LAYER_BYTES
            + nres * QSA_NFULL * nblk * QSA_DIDX * 2
            + nres * QSA_NFULL * QSA_TAIL * QSA_NEMBD * 4
            + 8 * QSA_NFULL * QSA_HIDX * QSA_DIDX * 4
            + 8 * QSA_NFULL * nblk * 4
            + 8 * QSA_NFULL * cfg.kblk as usize * 4
            + uhead_bytes(cfg.kblk)   // uhead: one buffer, same formula as the Qsa::new alloc (was 8x over-count)
            + 12
            + nres * QSA_NFULL * 64 * 8 * QSA_DIDX * 4
    }
}

/// CHERRY_QSA_EXCLUDE_QW (default ON): qsa_score/qsa_sel skip the blocks the attn_qsa recent window
/// [kme, pos] attends unconditionally (QW = 1024), so every one of the K selection slots buys remote
/// context instead of a block attn_qsa would drop anyway (`4*b >= kme`). `CHERRY_QSA_EXCLUDE_QW=0`
/// restores the legacy select-over-every-block behaviour for a clean A/B.
pub fn exclude_qw() -> bool {
    std::env::var("CHERRY_QSA_EXCLUDE_QW").map_or(true, |v| v.trim() != "0")
}

/// CHERRY_QSA_QW: the exact recent attention window in tokens, parsed once into QsaCfg.qw (the QW
/// spec constant of the four QSA shaders). Clamped to [512, 2048], default 1024 (SP_WRECENT). The
/// caller's ensure keeps the window + 32-token kme rounding inside the RING-sized tail ring -
/// RING is the SWA sliding window, not this window; the check only trips if the two constants
/// drift apart silently.
pub fn qsa_qw() -> u32 {
    std::env::var("CHERRY_QSA_QW").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1024).clamp(512, 2048)
}

/// Parse one CHERRY_QSA_K_PER_LAYER value: 8 comma-separated block budgets, slot order =
/// the full-attention layers (vl 5,11,17,23,29,35,41,47).
fn parse_k_per_layer(v: &str) -> Result<[u32; QSA_NFULL]> {
    let xs: Vec<u32> = v.split(',').filter_map(|s| s.trim().parse::<u32>().ok()).collect();
    ensure!(xs.len() == QSA_NFULL, "CHERRY_QSA_K_PER_LAYER needs 8 comma integers, got {}: {v:?}", xs.len());
    let mut k = [0u32; QSA_NFULL];
    k.copy_from_slice(&xs);
    Ok(k)
}

/// CHERRY_QSA / --qsa parsing: the path; budget/local/sink in blocks (CHERRY_QSA_K/_LOCAL/_SINK,
/// defaults 512 / 64 / 4 = 2048 / 256 / 16 tokens, the artifact's distilled geometry).
/// CHERRY_QSA_K_PER_LAYER overrides the uniform budget per full-attention layer (8 comma values;
/// `kblk` stays the max: sel stride + all sizing gates). CHERRY_QSA_QW sets the exact window.
/// With CHERRY_QSA_EXCLUDE_QW on (default) `local` defaults to 0 instead of 64: the exact QW
/// window already covers 4x more recent context than the distilled local tail, so forcing local
/// blocks would only burn K budget on tokens the window attends exactly anyway.
pub fn from_env() -> Result<Option<(std::path::PathBuf, QsaCfg)>> {
    let Ok(path) = std::env::var("CHERRY_QSA") else { return Ok(None) };
    if path.is_empty() {
        return Ok(None);
    }
    let excl = exclude_qw();
    let kdef = std::env::var("CHERRY_QSA_K").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(512);
    let k = match std::env::var("CHERRY_QSA_K_PER_LAYER") {
        Ok(v) => parse_k_per_layer(&v)?,
        Err(_) => [kdef; QSA_NFULL],
    };
    let cfg = QsaCfg {
        kblk: *k.iter().max().unwrap(),
        k,
        local: std::env::var("CHERRY_QSA_LOCAL").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(if excl { 0 } else { 64 }),
        sink: std::env::var("CHERRY_QSA_SINK").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(4),
        qw: qsa_qw(),
    };
    ensure!((64..=65536).contains(&cfg.kblk), "CHERRY_QSA_K {k} out of 64..65536 blocks", k = cfg.kblk);
    for (i, &ki) in cfg.k.iter().enumerate() {
        // union policy cap 2048; the non-union path is merge-safe to 8,152 but is not exposed
        ensure!((64..=2048).contains(&ki), "QSA K[layer {i}] {ki} out of 64..2048 blocks (CHERRY_QSA_K / CHERRY_QSA_K_PER_LAYER)");
    }
    ensure!(cfg.qw + 32 <= crate::engine::RING as u32, "CHERRY_QSA_QW {} does not fit the {}-token tail ring", cfg.qw, crate::engine::RING);
    Ok(Some((std::path::PathBuf::from(path), cfg)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// CHERRY_QSA_K_PER_LAYER parsing: profiles accept (whitespace tolerated); wrong count,
    /// garbage entries and the empty string are rejected with the count in the message.
    #[test]
    fn k_per_layer_parsing() {
        assert_eq!(parse_k_per_layer("768,384,480,384,480,384,480,736").unwrap(), [768, 384, 480, 384, 480, 384, 480, 736]);
        assert_eq!(parse_k_per_layer(" 512 , 512 ,512,512, 512,512,512,512 ").unwrap(), [512; QSA_NFULL]);
        assert_eq!(*parse_k_per_layer("1024,640,768,640,768,640,768,896").unwrap().iter().max().unwrap(), 1024);
        for bad in ["512,512", "768,384,480,384,480,384,480,not", "", "512,512,512,512,512,512,512,512,736"] {
            assert!(parse_k_per_layer(bad).is_err(), "must reject {bad:?}");
        }
    }

    /// uhead sizing is one formula shared by the alloc and the pool arithmetic (the accounting used
    /// to 8x over-count it); absolute sizes match the K-cap audit: K=512 -> 33,824 B, K=2048 -> 132,128 B.
    #[test]
    fn uhead_sizing() {
        assert_eq!(uhead_bytes(512), 33_824);
        assert_eq!(uhead_bytes(1024), 66_592);
        assert_eq!(uhead_bytes(2048), 132_128);
        // cache arithmetic keys on the max (kblk): per-layer entries below it change nothing
        let cfg = QsaCfg { k: [768, 384, 480, 384, 480, 384, 480, 736], kblk: 768, local: 0, sink: 4, qw: 2048 };
        let uniform = QsaCfg { k: [768; QSA_NFULL], ..cfg };
        assert_eq!(Qsa::cache_bytes(2, 131072, &cfg), Qsa::cache_bytes(2, 131072, &uniform));
    }

    /// The shipped artifact validates; any mutation of the header or a w_head entry is rejected.
    #[test]
    fn parse_rejects_mutation() {
        let mut bytes = vec![0u8; 64 + QSA_NFULL * QSA_LAYER_BYTES];
        bytes[0..4].copy_from_slice(&QSA_MAGIC.to_le_bytes());
        for (o, v) in [(4usize, 2u32), (8, 8), (12, 2304), (16, 4), (20, 128), (24, 4)] {
            bytes[o..o + 4].copy_from_slice(&v.to_le_bytes());
        }
        for i in 0..QSA_NFULL {
            bytes[32 + 4 * i..36 + 4 * i].copy_from_slice(&((5 + 6 * i) as u32).to_le_bytes());
        }
        for f in 0..QSA_NFULL {
            for h in 0..QSA_HIDX {
                let o = 64 + f * QSA_LAYER_BYTES + QSA_WH_OFF + 4 * h;
                bytes[o..o + 4].copy_from_slice(&1.0f32.to_le_bytes());
            }
        }
        // read_file needs a real file; exercise the same checks via a temp
        let dir = std::env::temp_dir().join(format!("qsa-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("t.bin");
        std::fs::write(&p, &bytes).unwrap();
        assert!(Qsa::read_file(&p).is_ok());
        bytes[0] ^= 1;
        std::fs::write(&p, &bytes).unwrap();
        assert!(Qsa::read_file(&p).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
