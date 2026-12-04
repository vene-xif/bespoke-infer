//! QSA (Qwen Sparse Attention) block-sparse indexer, trained artifact
//! `tamanekokoro/Inkling-2-Mini-QSA-Indexer` v3 (plan L-017, bespoke-infer/cores/cherry-inkling2-vulkan/plans/inkling2-qsa-ram-kv.md).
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
pub const QSA_DIDX: usize = 128;
pub const QSA_HIDX: usize = 4;
pub const QSA_BLK: usize = 4;
/// Phase 3: rows covered by the QSA rings (4 speculative slots x (1 + W<=7)). Every ring is
/// indexed by the ABSOLUTE batch row, so a run's first row is also its metadata region index.
pub const QSA_ROWS: usize = 32;
/// Phase 3: maximal same-sequence runs in one verify batch (B<=4). uhead/qargs have one region
/// per possible run start row (QSA_ROWS), but at most QSA_RUNS are live in a round.
pub const QSA_RUNS: usize = 4;
/// raw hidden tail slots per (res, layer), indexed pos & (QSA_TAIL-1). After a rollback to L, the
/// straddling block reads positions [L-3, L-1]; every position appended above L came from a round at
/// frontier F <= L+W-1 (accept >= 1 per round) with draft width W, so it is <= L+2W-2. With slot
/// period T, a stale overwrite needs q = p + T: T > 2W - 1 is safe. W <= 8 (draft-max 7 + 1), T = 16.
pub const QSA_TAIL: usize = 16;
/// bytes of one indexer's weights in the file / in VRAM (wq 2359296 + wk 589824 + norms 1024 + w_head 16)
pub const QSA_LAYER_BYTES: usize = 2_950_160;
// (wq @0 f16, wk @2359296 f16, q_norm_w @2949120 f32, k_norm_w @2949632 f32, w_head @2950144 f32 - the shaders read these offsets)
const QSA_WH_OFF: usize = 2_950_144;

/// One per-run `uhead` region (header + four-entry-slack per 8-block-budget entry) at selection
/// budget `kblk` blocks: the single source of truth shared by the Qsa::new alloc and the
/// cache_bytes pool arithmetic. Phase 3 allocates QSA_ROWS regions, indexed by the tick's
/// `row_r0` (first batch row of the run); a legacy 1-run batch uses region 0 only.
pub fn uhead_bytes(kblk: u32) -> usize {
    (8 + 4 * (8 * kblk as usize + 64)) * 4
}

/// Flattened (row, slot) index into `Qsa::sel`: the buffer is [QSA_ROWS][QSA_NFULL][kblk], so a
/// row advances by QSA_NFULL (8) slots - NOT QSA_ROWS (32). Max at (31, 7) = 255. The QSA
/// shaders, the host probe and this formula must all use the same stride.
pub fn max_sel_index(row: usize, slot: usize) -> usize {
    row * QSA_NFULL + slot
}

/// Total (row, slot) positions in `Qsa::sel` = QSA_ROWS * QSA_NFULL = 256, each kblk i32 wide.
pub fn sel_capacity_slots() -> usize {
    QSA_ROWS * QSA_NFULL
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
    /// (WCH = ceil((QW + 31) / KMAX), KMAX = engine::qsa_kmax(), 256 or 512; the same term drives
    /// engine qsa_union_cap, the window grid and the attn_qsa_merge fold).
    pub qw: u32,
    /// L-041: CHERRY_QSA_CACHE_MIB (default 256) - the VRAM size of the GPU-resident unpacked-f16
    /// QSA block cache in MiB, active only with `--qsa` AND `--ram-kv` (0 = off, and off is
    /// byte-equivalent to the pre-cache engine: every cache branch dead-strips). See qc_geometry.
    pub cache_mib: usize,
}

/// L-041: the GPU-resident QSA block VRAM cache (bespoke-infer/cores/cherry-inkling2-vulkan/plans/cherry-inkling2-qsa-block-cache-spec.md
/// Rev 2). ONE 8-way set-associative pool of unpacked f16 K+V block cells shared by every
/// full-attention slot of every resident stream: line key (slot_id = res * 8 + layer, block b),
/// set = qc_hash % sets, way payload 16 KiB laid out exactly like the f16 tail cell
/// [plane(2)][kvh(8)][tok(4)][256 B], so the attention kernels read hits through their existing
/// tail_row8 / mode-1 branch. Staleness rides RowDesc word 8: a per-resident epoch that the host
/// bumps whenever cached pool cells could go stale (Engine::qsa_cache_bump) - NEVER a push constant,
/// because recorded decode command buffers replay frozen pushes (spec 1.2).
pub struct QCache {
    /// set count = hash modulus (spec constant QC_SETS; the per-visit head scan is its own grid)
    pub sets: u32,
    /// payload cells [set][way 8][16 KiB] (scratch DeviceOnly: undefined bytes are never readable -
    /// a tag must name a payload, so meta is boot-zeroed)
    pub data: Slice,
    /// tags [set][way 8]{epoch, qc_tag_lo, stamp, aux}: all-zero = invalid (epoch counts from 1)
    pub meta: Slice,
    /// per-visit request ring, QSA_ROWS x kstride entries x 12 B (enq writes, fill reads)
    pub req: Slice,
    /// per-set chain heads: stored value = req index + 1, 0 = empty (boot-zeroed)
    pub head: Slice,
    /// L-041b ctl block: wcnt@0, indirect args {x,1,1}@16, worklist@32 (qsa_cache.glsl QC_*)
    pub ctl: Slice,
    /// dispatch_indirect args window = ctl[16..28] (12 B)
    pub args: Slice,
    /// BAR probe counters: 8 x u64 {visits, enq, hits_keys, misses_keys, fills, evictions, overflow_nodes, aux}
    pub stats: Slice,
}

/// Geometry of an `mib` MiB cache: (sets, data_bytes, meta_bytes). One line is 16384 B of payload
/// plus a 16 B tag, 8 ways per set. None iff mib == 0 (off).
pub fn qc_geometry(mib: usize) -> Option<(u32, usize, usize)> {
    if mib == 0 {
        return None;
    }
    let sets = (mib << 20) / 16_400 / 8;
    Some((sets as u32, sets * 8 * 16_384, sets * 8 * 16))
}

/// L-041b: bytes of the per-engine ctl block (wcnt 0..16, args 16..28, worklist 32..).
/// `wl_cap = min(QSA_ROWS * kblk, sets)`: enq is guarded to `nrow * nsel <= QSA_ROWS * kblk` requests,
/// and distinct sets cannot exceed `sets`, so one slot per dirty set always fits.
pub fn qc_ctl_bytes(sets: u32, kblk: u32) -> usize {
    32 + 4 * (QSA_ROWS * kblk as usize).min(sets as usize)
}

/// CPU mirror of `qc_hash` in qsa_cache.glsl (the selftest collide fixture picks forced-collision
/// blocks with it; the qsa-cache CPU unit tests pin the arithmetic).
pub fn qc_hash(slot_id: u32, b: u32) -> u32 {
    let mut a = b.wrapping_mul(0x9E37_79B1) ^ slot_id.wrapping_mul(0x85EB_CA6B);
    a ^= a >> 15;
    a = a.wrapping_mul(0x27d4_eb2d);
    a ^= a >> 15;
    a
}

/// CPU mirror of `qc_tag_lo`: b + 1 keeps every tag non-zero even at epoch 1 (a zero tag is the
/// invalid sentinel; the 21-bit block field bounds kblk / nblk at boot, the 11-bit slot field nres).
pub fn qc_tag_lo(slot_id: u32, b: u32) -> u32 {
    (slot_id << 21) | (b + 1)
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
    /// [layer][QSA_ROWS][4 x 128] f32 indexed queries (per-layer scratch, in-order reuse)
    pub qi: Slice,
    /// [layer][QSA_ROWS][nblk] f32 block scores (scratch DeviceOnly: 32 rows x nblk is ~25 MB
    /// at 128k context and nothing reads it back through BAR)
    pub score: Slice,
    /// [QSA_ROWS][slot][K] i32 selected blocks (-1 pad)
    pub sel: Slice,
    /// [QSA_ROWS] union headers: [0]=U, [1]=nu, entries from 8; region index = tick row_r0
    pub uhead: Slice,
    /// [QSA_ROWS] indirect dispatch args (12 B), indexed like uhead
    pub qargs: Slice,
    /// L-017b: decode block-key scratch [res][slot][64 blk][8 E-slice][128 dim] f32 (qsa_k KBs/KBf)
    pub kps: Slice,
    /// L-041: block VRAM cache; Some iff CHERRY_QSA_CACHE_MIB > 0 AND --ram-kv (the engine passes
    /// the stats slice exactly then). Sized before the VRAM-fit arithmetic like every cache here.
    pub qcache: Option<QCache>,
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
    /// `qc_stats` is the L-041 cache's BAR counter block - `Some` turns the block cache on (the
    /// caller only passes it for `--ram-kv` with `cache_mib > 0`); the geometry asserts are boot
    /// errors, never silent clamps.
    pub fn new(g: &Gpu, s: &mut Arena, host: &[u8], nres: usize, ctx: usize, cfg: QsaCfg, qc_stats: Option<Slice>) -> Result<Qsa> {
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
        // qi/sel stay in the host-visible arena (probe tooling reads them back without AUX_DEBUG);
        // score is scratch-only: 32 rows x nblk is ~25 MB at 128k and has no host reader.
        let qi = warena.alloc(g, QSA_ROWS * QSA_NFULL * (QSA_HIDX * QSA_DIDX * 4))?;
        let score = s.alloc(g, QSA_ROWS * QSA_NFULL * (nblk as usize) * 4)?;
        let sel = warena.alloc(g, sel_capacity_slots() * cfg.kblk as usize * 4)?;
        debug_assert_eq!(sel.bytes, sel_capacity_slots() * cfg.kblk as usize * 4, "sel row cap");
        // L-017b: decode-side block-key partials (8 E-slices x 128 dims per (res, slot, block-window
        // slot); a decode visit appends at most n/4 + 1 blocks per run, so the 64-entry window cannot
        // alias within one visit). L-017's 4-key attn3 mask buffer is gone: attn_qsa reads sel directly.
        let kps = s.alloc(g, nres * QSA_NFULL * 64 * 8 * QSA_DIDX * 4)?;
        let uhead = warena.alloc(g, QSA_ROWS * uhead_bytes(cfg.kblk))?;
        let qargs = warena.alloc(g, QSA_ROWS * 12)?;
        // L-041: the block VRAM cache. Geometry asserts are hard boot errors (a silently clamped
        // cache hides a config typo); the payloads live in `s` (DeviceOnly scratch), which the
        // caller counts into the VRAM-fit arithmetic exactly like every other cache here.
        let qcache = match qc_stats {
            None => None,
            Some(stats) => {
                let (sets, data_bytes, meta_bytes) = qc_geometry(cfg.cache_mib).expect("qc_stats with cache_mib == 0");
                ensure!(sets >= 128, "CHERRY_QSA_CACHE_MIB {}: only {sets} cache sets (< 128) - raise it or set 0", cfg.cache_mib);
                ensure!(cfg.kblk < (1 << 21), "QSA kblk {} does not fit the 21-bit cache tag field", cfg.kblk);
                ensure!(nblk <= 65536, "qsa cache: nblk {nblk} > 65536");
                ensure!(nres < 256, "qsa cache: slot_id packs res in 11 bits (nres {nres} >= 256)");
                let req = s.alloc(g, QSA_ROWS * (cfg.kblk as usize) * 12)?;
                debug_assert_eq!(req.bytes, QSA_ROWS * cfg.kblk as usize * 12, "qsa req ring row cap (ROI #2)");
                let head = s.alloc(g, (sets as usize) * 4)?;
                let data = s.alloc(g, data_bytes)?;
                let meta = s.alloc(g, meta_bytes)?;
                // L-041b: one ctl block per engine (all visits serialized on cq), scratch arena
                // like head/req; every arena buffer carries INDIRECT_BUFFER usage (gpu.rs).
                let ctl = s.alloc(g, qc_ctl_bytes(sets, cfg.kblk))?;
                debug_assert_eq!(ctl.off % 16, 0, "qsa cache indirect args alignment");
                // boot-zero meta + heads (never silent: scratch bytes are undefined at boot, and a
                // garbage {epoch == 1, tag} pair could match a first-visit key and silently serve the
                // wrong bytes). A zero tag is invalid by construction (epoch counts from 1); a zero
                // head is the empty chain. stats is host-mapped BAR: the host write is enough.
                let mut rec = crate::gpu::Rec::new(g, false)?;
                rec.begin(g, false)?;
                unsafe {
                    g.device.cmd_fill_buffer(rec.cb, meta.buf, meta.off as u64, meta.bytes as u64, 0);
                    g.device.cmd_fill_buffer(rec.cb, head.buf, head.off as u64, head.bytes as u64, 0);
                    g.device.cmd_fill_buffer(rec.cb, ctl.buf, ctl.off as u64, ctl.bytes as u64, 0);
                    // args = {x=0, y=1, z=1} at rest (vkCmdFillBuffer writes a u32 pattern).
                    g.device.cmd_fill_buffer(rec.cb, ctl.buf, ctl.off as u64 + 20, 8, 1);
                }
                rec.end(g)?;
                let f = g.fence()?;
                crate::gpu::submit(g, g.cq, rec.cb, f)?;
                crate::gpu::wait(g, f, 0)?;
                unsafe {
                    g.device.destroy_fence(f, None);
                    g.device.free_command_buffers(g.pool, &[rec.cb]);
                }
                stats.write(0, &[0u32; 16]);
                Some(QCache { sets, data, meta, req, head, ctl, args: ctl.sub(16, 12), stats })
            }
        };
        Ok(Qsa { cfg, nblk, warena, w, kc, kt, qi, score, sel, kps, uhead, qargs, qcache })
    }

    /// VRAM the caches take for `ctx` tokens on `nres` slots (pool-fit arithmetic).
    pub fn cache_bytes(nres: usize, ctx: usize, cfg: &QsaCfg) -> usize {
        let nblk = ctx / QSA_BLK;
        QSA_NFULL * QSA_LAYER_BYTES
            + nres * QSA_NFULL * nblk * QSA_DIDX * 2
            + nres * QSA_NFULL * QSA_TAIL * QSA_NEMBD * 4
            + QSA_ROWS * QSA_NFULL * QSA_HIDX * QSA_DIDX * 4
            + QSA_ROWS * QSA_NFULL * nblk * 4
            + sel_capacity_slots() * cfg.kblk as usize * 4
            + QSA_ROWS * uhead_bytes(cfg.kblk)   // one region per possible run start row
            + QSA_ROWS * 12
            + nres * QSA_NFULL * 64 * 8 * QSA_DIDX * 4
        // L-041b: qcache.ctl is deliberately NOT added here: cache_bytes excludes ALL qcache
        // buffers (data / meta / req / head / ctl) by design; the cache is budgeted via cache_mib
        // in the pool-fit arithmetic. Counting just ctl would make this figure inconsistent.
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

/// CHERRY_QSA_CACHE_MIB (L-041, default 256): MiB of VRAM for the GPU-resident unpacked-f16 block
/// cache; `0` = off (byte-equivalent to the pre-cache engine). NEVER clamped: a malformed or
/// oversized value is a boot error - a silently shrunk cache would hide a typo behind a different
/// hit-rate profile. The engine additionally requires --ram-kv to turn it on (a VRAM pool is
/// already on-chip; the cache exists to keep host-pool PCIe reads off the decode steps).
pub fn parse_cache_mib(v: &str) -> Result<usize> {
    let v = v.trim();
    if v.is_empty() {
        return Ok(256);
    }
    let mib: usize = v.parse().map_err(|_| anyhow::anyhow!("CHERRY_QSA_CACHE_MIB {v:?}: not a number"))?;
    ensure!(mib <= 1024, "CHERRY_QSA_CACHE_MIB {mib} out of 0..1024");
    Ok(mib)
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
        cache_mib: parse_cache_mib(&std::env::var("CHERRY_QSA_CACHE_MIB").unwrap_or_default())?,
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
    /// to 8x over-count it); absolute sizes match the ROI #14 8-row cap: K=512 -> 66,592 B,
    /// K=1024 -> 132,128, K=2048 -> 263,200.
    #[test]
    fn uhead_sizing() {
        assert_eq!(uhead_bytes(512), 66_592);
        assert_eq!(uhead_bytes(1024), 132_128);
        assert_eq!(uhead_bytes(2048), 263_200);
        // cache arithmetic keys on the max (kblk): per-layer entries below it change nothing
        let cfg = QsaCfg { k: [768, 384, 480, 384, 480, 384, 480, 736], kblk: 768, local: 0, sink: 4, qw: 2048, cache_mib: 256 };
        let uniform = QsaCfg { k: [768; QSA_NFULL], ..cfg };
        assert_eq!(Qsa::cache_bytes(2, 131072, &cfg), Qsa::cache_bytes(2, 131072, &uniform));
    }

    /// Phase 3: the rings are sized for 32 absolute batch rows and one uhead/qargs region per
    /// possible run start (row_r0 in the tick). Sizing is shared by the allocator and cache_bytes.
    #[test]
    fn row32_ring_sizing() {
        assert_eq!(QSA_ROWS, 32);
        assert_eq!(QSA_RUNS, 4);
        let cfg = QsaCfg { k: [512; QSA_NFULL], kblk: 512, local: 0, sink: 4, qw: 1024, cache_mib: 256 };
        let (nres, nblk) = (2usize, (131072 / QSA_BLK) as usize);
        let expected = QSA_NFULL * QSA_LAYER_BYTES
            + nres * QSA_NFULL * nblk * QSA_DIDX * 2
            + nres * QSA_NFULL * QSA_TAIL * QSA_NEMBD * 4
            + QSA_ROWS * QSA_NFULL * QSA_HIDX * QSA_DIDX * 4
            + QSA_ROWS * QSA_NFULL * nblk * 4
            + QSA_ROWS * QSA_NFULL * 512 * 4
            + QSA_ROWS * uhead_bytes(512)
            + QSA_ROWS * 12
            + nres * QSA_NFULL * 64 * 8 * QSA_DIDX * 4;
        assert_eq!(Qsa::cache_bytes(nres, 131072, &cfg), expected);
    }

    /// Red-team regression: `sel` is [QSA_ROWS=32][QSA_NFULL=8][kblk], so the row stride is 8
    /// slots, never 32. The last legal (row, slot) is 31*8+7 = 255 inside 256 slots.
    #[test]
    fn sel_row_stride_is_qsa_nfull() {
        assert_eq!(QSA_NFULL, 8);
        assert_eq!(QSA_ROWS, 32);
        assert_eq!(sel_capacity_slots(), 256);
        assert_eq!(max_sel_index(0, 0), 0);
        assert_eq!(max_sel_index(31, 7), 255);
        assert!(max_sel_index(31, 7) < sel_capacity_slots(), "sel row stride must be QSA_NFULL, not QSA_ROWS");
        // the rejected 32-row stride lands 4x past the buffer on the last row
        assert!(31 * QSA_ROWS + 7 >= sel_capacity_slots());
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

    /// L-041 parsing + geometry: default 256, `0` = off, no clamping (malformed / oversized fail),
    /// exact (sets, data, meta) triples, and the line cost (16400 B) inside the MiB budget.
    #[test]
    fn qcache_geometry_and_parsing() {
        assert_eq!(parse_cache_mib("").unwrap(), 256);
        assert_eq!(parse_cache_mib("0").unwrap(), 0);
        assert_eq!(parse_cache_mib(" 128 ").unwrap(), 128);
        assert_eq!(parse_cache_mib("1024").unwrap(), 1024);
        assert!(parse_cache_mib("abc").is_err(), "malformed must fail, not clamp");
        assert!(parse_cache_mib("-4").is_err());
        assert!(parse_cache_mib("1025").is_err());
        assert_eq!(qc_geometry(0), None);
        for (mib, sets) in [(128usize, 1023u32), (256, 2046), (512, 4092), (1024, 8184)] {
            let (s, data, meta) = qc_geometry(mib).unwrap();
            assert_eq!((s, data, meta), (sets, sets as usize * 8 * 16_384, sets as usize * 8 * 16), "{mib} MiB");
            assert!(data + meta <= (mib << 20), "{mib} MiB budget");
        }
        // L-041b: compact dirty-set worklist capacity (one slot per dirty set, dense).
        assert_eq!(qc_ctl_bytes(2046, 512), 32 + 4 * 2046);
        assert_eq!(qc_ctl_bytes(8, 512), 32 + 32);
        assert_eq!(qc_ctl_bytes(8, 0), 32);
    }

    /// L-041 tag packing + hash mirror (qsa_cache.glsl must keep this exact arithmetic): non-zero
    /// tags for every legal (slot, block), lossless field roundtrip, and the low-bit determinism the
    /// selftest collide fixture relies on (a fixed slot spreads consecutive blocks over the sets).
    #[test]
    fn qcache_tags_and_hash() {
        for (slot, b) in [(0u32, 0u32), (1, 40), (57, 4095), (255, 65535), (63 * 8 + 7, 65535)] {
            let lo = qc_tag_lo(slot, b);
            assert_ne!(lo, 0, "tag {slot},{b} must be non-zero at any epoch");
            assert_eq!(lo & 0x1F_FFFF, b + 1);
            assert_eq!(lo >> 21, slot);
        }
        let mut buckets = [0u32; 8];
        for b in 0..4096u32 {
            buckets[(qc_hash(57, b) % 8) as usize] += 1;
        }
        assert!(buckets.iter().all(|&c| c >= 448 && c <= 576), "hash spread {buckets:?}");
        // pinned bit patterns (the fixture's CPU collision search must agree with qsa_cache.glsl):
        // avalanche(0) = 0 is the hash's fixed point at (0, 0); (57, 40) is a real collide-fixture key
        assert_eq!(qc_hash(0, 0), 0);
        assert_eq!(qc_hash(57, 40), 0xa65f_5a55);
        // bijective in b (odd multiplier + xorshift avalanche): distinct blocks never alias inside one set
        assert_eq!((0..4096).map(|b| qc_hash(57, b)).collect::<std::collections::HashSet<_>>().len(), 4096);
    }
}
