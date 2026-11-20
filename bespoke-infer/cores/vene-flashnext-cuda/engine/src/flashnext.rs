//! Flash Next on the GPU, first (plain, correct) engine: one token per step, every op a simple kernel, experts
//! uploaded on demand into a bounded VRAM cache. Checked against the CPU reference (bespoke-model::flashnext).

use crate::{cubins, Gpu};
use anyhow::{anyhow, ensure, Result};
use bespoke_exl3::{Bits, Codebook, Linear};
use bespoke_model::flashnext::{Config, NgramTable};
use bespoke_model::Checkpoint;
use cudarc::driver::{CudaFunction, CudaModule, CudaSlice, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;
use half::f16;
use safetensors::Dtype;
use std::collections::HashMap;
use std::sync::Arc;

pub(crate) const P: &str = "model.language_model";

/// A small dense tensor on the device in its stored 16-bit format.
pub(crate) struct Dense {
    pub(crate) data: CudaSlice<u16>,
    pub(crate) wtype: i32, // 0 f16, 1 bf16, 2 int8 per row (f32 row scales appended), 3 int8 per 32, 4 int4, 5 packed (W0c)
    pub(crate) shape: Vec<usize>,
}

pub(crate) struct Exl3Dev {
    pub(crate) trellis: CudaSlice<u16>,
    pub(crate) suh: CudaSlice<f16>,
    pub(crate) svh: CudaSlice<f16>,
    pub(crate) k: usize,
    pub(crate) n: usize,
    pub(crate) words: i32,
    pub(crate) ka: i32,
    pub(crate) half_k: i32,
    pub(crate) cb: i32,
}

/// Descriptors per layer in the MoE ring: gate + up (2 × 11) and down (11), with room to spare.
const MOE_SLOT_DESCS: usize = 40;

/// Device-side descriptor of one EXL3 linear (matches `struct Exl3Desc` in flashnext.cu).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct Desc {
    pub(crate) trellis: u64,
    pub(crate) suh: u64,
    pub(crate) svh: u64,
    pub(crate) k: i32,
    pub(crate) n: i32,
    pub(crate) words: i32,
    pub(crate) ka: i32,
    pub(crate) half_k: i32,
    pub(crate) cb: i32,
    pub(crate) phase: i32,
    pub(crate) pad: i32,
}

/// Every routed expert's EXL3 tensors in one pinned, device-mapped host allocation: the GPU reads them over PCIe
/// (zero-copy) without staging copies.
pub struct ExpertStore {
    pub(crate) host: *mut u8,
    pub(crate) dev: u64,
    pub(crate) bytes: usize,
    /// [layer][expert][proj: gate, up, down]
    pub(crate) descs: Vec<Vec<[Desc; 3]>>,
    /// [layer][expert]: (byte offset, length) of the expert's three projections, contiguous in the store.
    pub(crate) ranges: Vec<Vec<(usize, usize)>>,
    /// Largest expert range (slot size of the VRAM cache).
    pub max_expert_bytes: usize,
    /// WORKPLAN Phase G: per layer, Some = its experts come from the GGUF ([gate][up][down] rows in the range).
    pub(crate) gg_layers: Vec<Option<crate::gguf::GgExpertLayer>>,
    /// G.S1: per layer, true = an oversized GGUF layer whose down matrices live statically in VRAM (Engine::gg_dn); its
    /// ranges cover gate + up only, so the cache slot is sized by the other layers.
    pub(crate) gg_dn_static: Vec<bool>,
}

unsafe impl Send for ExpertStore {}
unsafe impl Sync for ExpertStore {}

impl Drop for ExpertStore {
    fn drop(&mut self) {
        unsafe { cudarc::driver::sys::cuMemFreeHost(self.host as *mut _) };
    }
}

/// BESPOKE_LAUNCH_TIME=1: mean host time of graph launches per kind, printed every 256 launches.
fn launch_timed(kind: usize, g: &cudarc::driver::CudaGraph) -> Result<()> {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("BESPOKE_LAUNCH_TIME").is_ok()) {
        g.launch()?;
        return Ok(());
    }
    static N: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
    static T: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
    let t0 = std::time::Instant::now();
    g.launch()?;
    T[kind].fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
    if N[kind].fetch_add(1, Relaxed) % 256 == 255 {
        eprintln!("[launch] {} graph: {:.3} ms mean host time per launch (256)", ["step", "mtp"][kind], T[kind].swap(0, Relaxed) as f64 / 256e6);
    }
    Ok(())
}

impl ExpertStore {
    pub fn build(ck: &Checkpoint, cfg: &Config) -> Result<ExpertStore> {
        use rayon::prelude::*;
        let projs = ["gate_proj", "up_proj", "down_proj"];
        // Layout pass.
        let mut items = vec![]; // (layer, expert, proj, name)
        let nlx = n_layers_x(ck, cfg);
        // Phase G: the main layers' experts from the GGUF (BESPOKE_GGUF), the MTP layer's from the checkpoint.
        let gg = crate::gguf::open()?;
        // BESPOKE_GGUF_MTP_EXPERTS=1: the MTP layer's experts from the MTP GGUF
        let gm = crate::gguf::open_mtp_experts()?;
        let gg_layers: Vec<Option<crate::gguf::GgExpertLayer>> = (0..nlx)
            .map(|l| match (&gg, &gm) {
                (Some(g), _) if l < cfg.num_hidden_layers => crate::gguf::expert_layer(g, cfg, l).map(Some),
                (Some(_), Some(m)) if l == cfg.num_hidden_layers => crate::gguf::expert_layer(m, cfg, l).map(Some),
                _ => Ok(None),
            })
            .collect::<Result<_>>()?;
        for l in 0..nlx {
            if gg_layers[l].is_some() {
                continue;
            }
            let ln = layer_name(cfg, l);
            for e in 0..cfg.num_experts {
                for (pi, pn) in projs.iter().enumerate() {
                    items.push((l, e, pi, format!("{ln}.mlp.experts.{e}.{pn}")));
                }
            }
        }
        let mut offs = vec![];
        let mut total = 0usize;
        let align = |x: usize| x.div_ceil(256) * 256;
        // GGUF experts first: [gate rows][up rows][down rows] per expert, each expert 256-aligned.
        let mut gg_offs = vec![vec![0usize; cfg.num_experts]; nlx];
        for l in 0..nlx {
            if let Some(gl) = gg_layers[l] {
                let len = 2 * gl.gate_bytes + gl.dn_row_bytes * cfg.hidden_size;
                for e in 0..cfg.num_experts {
                    gg_offs[l][e] = total;
                    total = align(total + len);
                }
            }
        }
        for (_, _, _, name) in &items {
            let lin = ck.exl3(name)?;
            let t = total;
            let su = align(t + lin.trellis.len() * 2);
            let sv = align(su + lin.suh.len() * 2);
            total = align(sv + lin.svh.len() * 2);
            offs.push((t, su, sv));
        }
        // Pinned memory can't be swapped: refuse rather than push the box into thrashing (e.g. a second engine).
        let avail = std::fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|m| m.lines().find(|l| l.starts_with("MemAvailable:")).and_then(|l| l.split_whitespace().nth(1)?.parse::<usize>().ok()))
            .map(|kb| kb * 1024)
            .unwrap_or(usize::MAX);
        let reserve = 12usize << 30;
        ensure!(
            avail > total + reserve,
            "expert store needs {:.1} GiB pinned but only {:.1} GiB is available (another engine running?)",
            total as f64 / (1u64 << 30) as f64,
            avail as f64 / (1u64 << 30) as f64
        );
        let mut host: *mut std::ffi::c_void = std::ptr::null_mut();
        let flags = cudarc::driver::sys::CU_MEMHOSTALLOC_PORTABLE | cudarc::driver::sys::CU_MEMHOSTALLOC_DEVICEMAP;
        let r = unsafe { cudarc::driver::sys::cuMemHostAlloc(&mut host, total, flags) };
        ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "cuMemHostAlloc({total}) failed: {r:?}");
        let mut dev: u64 = 0;
        let r = unsafe { cudarc::driver::sys::cuMemHostGetDevicePointer_v2(&mut dev, host, 0) };
        ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "cuMemHostGetDevicePointer failed: {r:?}");
        let base = host as usize;
        // Copy pass, in parallel (disjoint regions).
        items.par_iter().zip(&offs).try_for_each(|((_, _, _, name), &(t, su, sv))| -> Result<()> {
            let lin = ck.exl3(name)?;
            unsafe {
                std::ptr::copy_nonoverlapping(lin.trellis.as_ptr() as *const u8, (base + t) as *mut u8, lin.trellis.len() * 2);
                std::ptr::copy_nonoverlapping(lin.suh.as_ptr() as *const u8, (base + su) as *mut u8, lin.suh.len() * 2);
                std::ptr::copy_nonoverlapping(lin.svh.as_ptr() as *const u8, (base + sv) as *mut u8, lin.svh.len() * 2);
            }
            Ok(())
        })?;
        if let Some(g) = &gg {
            let jobs: Vec<(usize, usize)> = (0..nlx).filter(|&l| gg_layers[l].is_some()).flat_map(|l| (0..cfg.num_experts).map(move |e| (l, e))).collect();
            jobs.par_iter().try_for_each(|&(l, e)| -> Result<()> {
                let src = if l == cfg.num_hidden_layers { gm.as_ref().unwrap_or(g) } else { g };
                let parts = crate::gguf::expert_parts(src, l, e)?;
                let mut o = base + gg_offs[l][e];
                for p in parts {
                    unsafe { std::ptr::copy_nonoverlapping(p.as_ptr(), o as *mut u8, p.len()) };
                    o += p.len();
                }
                Ok(())
            })?;
        }
        let mut descs = vec![vec![[Desc::default(); 3]; cfg.num_experts]; nlx];
        for ((l, e, pi, name), &(t, su, sv)) in items.iter().zip(&offs) {
            let lin = ck.exl3(name)?;
            let (ka, half_k) = bits_args(lin.bits);
            descs[*l][*e][*pi] = Desc {
                trellis: dev + t as u64,
                suh: dev + su as u64,
                svh: dev + sv as u64,
                k: lin.in_features as i32,
                n: lin.out_features as i32,
                words: lin.bits.words() as i32,
                ka,
                half_k,
                cb: cb_arg(lin.codebook),
                phase: 0,
                pad: 0,
            };
        }
        let mut ranges = vec![vec![(0usize, 0usize); cfg.num_experts]; nlx];
        // G.S1: the slot size S maximizing the cache's slot count (budget B − static downs) / S, where every GGUF layer
        // whose expert exceeds S keeps its down matrices statically in VRAM (its gate + up must fit S). B: an estimate of
        // the cache budget (BESPOKE_GG_DN_BUDGET_MIB, default 16 GiB). BESPOKE_GG_DN_STATIC=0: off.
        let gg_len = |gl: &crate::gguf::GgExpertLayer| 2 * gl.gate_bytes + gl.dn_row_bytes * cfg.hidden_size;
        let static_on = crate::gguf::gq_on() && std::env::var("BESPOKE_GG_DN_STATIC").as_deref() != Ok("0");
        let bud: f64 = std::env::var("BESPOKE_GG_DN_BUDGET_MIB").ok().and_then(|v| v.parse().ok()).unwrap_or(16384.0) * 1048576.0;
        let ggl: Vec<crate::gguf::GgExpertLayer> = gg_layers.iter().flatten().copied().collect();
        let best_s = if static_on && !ggl.is_empty() {
            let mut cands: Vec<usize> = ggl.iter().flat_map(|g| [gg_len(g), 2 * g.gate_bytes]).collect();
            cands.sort();
            cands.dedup();
            let max_gu = ggl.iter().map(|g| 2 * g.gate_bytes).max().unwrap();
            let slots = |sz: usize| {
                let st: usize = ggl.iter().filter(|g| gg_len(g) > sz).map(|g| g.dn_row_bytes * cfg.hidden_size * cfg.num_experts).sum();
                (bud - st as f64) / sz as f64
            };
            cands.into_iter().filter(|&sz| sz >= max_gu).max_by(|&a, &b| slots(a).total_cmp(&slots(b))).unwrap()
        } else {
            usize::MAX
        };
        let gg_dn_static: Vec<bool> = gg_layers.iter().map(|g| g.is_some_and(|g| gg_len(&g) > best_s)).collect();
        let mut max_expert_bytes = 0;
        let mut item_base = 0usize;
        for l in 0..nlx {
            if let Some(gl) = gg_layers[l] {
                let len = if gg_dn_static[l] { 2 * gl.gate_bytes } else { 2 * gl.gate_bytes + gl.dn_row_bytes * cfg.hidden_size };
                for e in 0..cfg.num_experts {
                    ranges[l][e] = (gg_offs[l][e], len);
                    max_expert_bytes = max_expert_bytes.max(len);
                }
                continue;
            }
            for e in 0..cfg.num_experts {
                let i = item_base + e * 3;
                let start = offs[i].0;
                let end = if i + 3 < offs.len() { offs[i + 3].0 } else { total };
                ranges[l][e] = (start, end - start);
                max_expert_bytes = max_expert_bytes.max(end - start);
            }
            item_base += cfg.num_experts * 3;
        }
        if gg.is_some() {
            eprintln!("expert store: {} GGUF layers, {:.1} GiB pinned, slot {:.2} MiB, static downs in layers {:?}",
                      gg_layers.iter().flatten().count(), total as f64 / (1u64 << 30) as f64, max_expert_bytes as f64 / 1048576.0,
                      (0..nlx).filter(|&l| gg_dn_static[l]).collect::<Vec<_>>());
        }
        Ok(ExpertStore { host: host as *mut u8, dev, bytes: total, descs, ranges, max_expert_bytes, gg_layers, gg_dn_static })
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

fn admit_staged() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // GGUF with the f32 kernels stages nothing (admissions by H2D copies); the gq expert path stages its misses.
    *V.get_or_init(|| std::env::var("BESPOKE_ADMIT_STAGED").as_deref() == Ok("1") && (crate::gguf::gguf_paths().is_none() || crate::gguf::gq_on()))
}

/// BESPOKE_CPU_FRAC=f (cuda LOG L-060): balanced CPU / PCIe split of each layer's misses (the CPU takes
/// min(cap, round(f · misses)) CPU-tier ones, fewest rows first); unset: the first `cap` CPU-tier misses (L-046).
pub(crate) fn cpu_frac_milli() -> &'static i32 {
    static V: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    // BESPOKE_CPU_FORCE=1 (2000): every CPU-tier expert on the CPU, resident or not (Q4L quality, WORKPLAN step 4).
    if std::env::var("BESPOKE_CPU_FORCE").as_deref() == Ok("1") {
        return V.get_or_init(|| 2000);
    }
    // BESPOKE_PCIE_FRAC=f (Strata's --pcie-frac, cuda L-165): PCIe takes floor(f · misses), the CPU the rest (up to the cap)
    if let Some(f) = std::env::var("BESPOKE_PCIE_FRAC").ok().and_then(|v| v.parse::<f64>().ok()) {
        return V.get_or_init(|| 10000 + (f.clamp(0.0, 1.0) * 1000.0).round() as i32);
    }
    V.get_or_init(|| std::env::var("BESPOKE_CPU_FRAC").ok().and_then(|v| v.parse::<f64>().ok()).map(|f| (f * 1000.0).round() as i32).unwrap_or(-1))
}

/// Pinned bounce buffer size for checkpoint export / import.
const XFER: usize = 32 << 20;

/// BESPOKE_DBG_VA=1: print device ranges allocated / freed at run time (debugging copy-engine MMU faults, Xid 31).
pub(crate) fn dbg_va(what: &str, base: u64, bytes: usize) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| std::env::var("BESPOKE_DBG_VA").is_ok()) {
        eprintln!("[va] {what} 0x{base:x}..0x{:x} ({} MiB)", base + bytes as u64, bytes >> 20);
    }
}

/// BESPOKE_DBG_VA=1: log one raw async copy's destination range (Xid 31 hunt, cuda LOG L-057).
pub(crate) fn dbg_copy(site: &str, stream: &str, dst: u64, len: usize) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| std::env::var("BESPOKE_DBG_VA").is_ok()) {
        eprintln!("[cp] {site} {stream} 0x{dst:x}..0x{:x}", dst + len as u64);
    }
}

/// VRAM expert cache: fixed-size slots, decayed-frequency eviction (each use adds 1, scores decay by 0.98 per
/// token). Scores are kept in a time-invariant unit (a use at token t adds 0.98^-t), so the eviction order never
/// changes as time passes and the minimum is found in O(log n).
pub(crate) struct ExpertCache {
    /// Base slots live in chunks of `per_chunk` slots (BESPOKE_CACHE_CHUNK, default 128 ≈ 300 MB), so a long prefill
    /// or a growing KV cache can take whole chunks back (`release_chunks`) and the cache regrows afterwards
    /// (`restore_chunks`). A released chunk's slots are neither free nor mapped.
    pub(crate) chunks: Vec<Option<CudaSlice<u8>>>,
    pub(crate) per_chunk: usize,
    pub(crate) slot_bytes: usize,
    /// Slot -> device address (base pool, then the elastic pool), mirrored on the device for the kernels.
    pub(crate) slot_host: Vec<u64>,
    pub(crate) slot_tab: CudaSlice<u64>,
    /// Base slots; the elastic pool (VRAM lent between prefills) holds slots base .. base + n_elastic.
    pub(crate) n_base: usize,
    pub(crate) elastic: Option<CudaSlice<u8>>,
    pub(crate) free: Vec<usize>,
    /// (layer, expert) -> (slot, reference score)
    pub(crate) map: HashMap<(usize, usize), (usize, f64)>,
    /// resident experts ordered by reference score
    pub(crate) order: std::collections::BTreeSet<(OrdF64, (usize, usize))>,
    /// reference scores of non-resident experts (history survives eviction)
    pub(crate) hist: HashMap<(usize, usize), f64>,
    /// Score decay per cache update (BESPOKE_DECAY, default 0.98, cuda LOG L-058; a verify round is one update) and the renormalization period that keeps
    /// decay^-period finite in f64.
    decay: f64,
    period: usize,
    /// Decay clock: +1 per update, monotonic across requests (the sequence position resets with every prompt and
    /// jumps by T on verify steps; as the clock it froze admissions after a reset, cuda LOG L-025).
    clock: usize,
    /// Max admissions (DMA copies) per token (BESPOKE_ADMIT, default 64).
    pub(crate) admit: usize,
    pub hits: u64,
    pub misses: u64,
    /// Admissions by source (BESPOKE_STAGE_STATS, N.5a): from this step's staging slots / from the host store.
    pub adm_d2d: u64,
    pub adm_h2d: u64,
    /// (layer, factor): that layer's uses add `factor` times the score (the MTP draft layer, BESPOKE_MTP_BOOST: its
    /// experts are updated once per round, against every row for the main layers; cuda LOG L-043).
    pub(crate) boost: Option<(usize, f64)>,
    /// Staging set (D.S.W10 M4): staging index -> slot. The staging allocation's slots sit after the elastic range
    /// (`stage_base` ..); with `relabel`, admitting a staged expert makes its staging slot resident and the displaced
    /// slot (free or victim) becomes that staging index — no copy.
    pub(crate) stage_slots: Vec<usize>,
    pub(crate) stage_base: usize,
    pub(crate) relabel: bool,
    /// Strata's adaptive tier (BESPOKE_ADAPT=1, cuda L-166; its --adapt-swaps / --adapt-min-gain): after an update, up to
    /// `adapt_swaps` of the most-used non-resident experts replace the least-used residents of their layer when their
    /// decayed score beats the victim's by `adapt_gain` (and is at least `adapt_min`). The victim leaves the residency
    /// table at once (the CPU / PCIe serve it meanwhile); the newcomer is copied from the pinned store on `adapt_stream`
    /// (after the work already queued on the main stream, which may still read the victim's slot) and becomes resident
    /// when the copy has landed. One round in flight at a time; every slot-moving path settles it first.
    pub(crate) adapt_stream: Option<std::sync::Arc<cudarc::driver::CudaStream>>,
    adapt_ev: [cudarc::driver::sys::CUevent; 2],
    /// (key, slot) copies in flight
    pending: Vec<((usize, usize), usize)>,
    adapt_swaps: usize,
    adapt_min: f64,
    adapt_gain: f64,
    pub swaps: u64,
    /// BESPOKE_CACHE_POLICY=strata (WORKPLAN A-S; Strata's decode cache, generate.cpp `adapt` / expert_source.cpp's
    /// usage count): the slots are filled in the rank order of Strata's profile (`rank`, BESPOKE_CACHE_STRP), nothing
    /// is admitted, and the adaptive tier alone moves experts: `usage` gains 1 per routed entry (every row of a verify,
    /// rejected ones too) and is multiplied by `adapt_decay` (BESPOKE_ADAPT_DECAY, Strata's --adapt-decay 0.97) after
    /// each round. A prompt's borrowed slots are given their experts back afterwards (Strata's lent-slot refill).
    pub(crate) strata: bool,
    pub(crate) usage: Vec<f32>,
    pub(crate) rank: Vec<(usize, usize)>,
    /// main layers (the adaptive tier's range; the MTP layer is pinned)
    pub(crate) n_main: usize,
    adapt_decay: f32,
    /// Strata policy: the host residency table changed since the last upload (it goes up at the next window's
    /// launch, after the round's copies have landed: an upload behind them on the copy engine held the draft up)
    pub(crate) resid_dirty: bool,
    /// when the round in flight was queued (BESPOKE_HOST_TIME's landing report)
    adapt_t0: Option<std::time::Instant>,
    /// Base chunk c holds the slots chunk_lo[c] .. chunk_lo[c + 1], `chunk_bytes[c]` bytes; base slot s sits at
    /// `slot_off[s]` in its chunk. Uniform slots unless `relayout_sized` carved the chunks per layer.
    pub(crate) chunk_lo: Vec<usize>,
    pub(crate) chunk_bytes: Vec<usize>,
    pub(crate) slot_off: Vec<usize>,
    /// Strata's sized slots (its `open_sized`; WORKPLAN A-S): the layer a base slot is sized for, -1 for any layer
    /// (uniform slots: the elastic pool, a cache that was never carved). Empty when not carved.
    pub(crate) slot_layer: Vec<i32>,
    /// base chunks lent whole to a prompt's pool, carved uniform meanwhile (`borrow_lowest` with sized slots)
    lent: Vec<usize>,
}
unsafe impl Send for ExpertCache {}

/// The expert cache's residency and scores at one moment (BESPOKE_NO_REUSE=1: every request starts from it, so the
/// arms of a same-prompt A/B see the same residents, hence the same GPU / CPU-tier split and the same numerics).
pub(crate) struct CacheSnap {
    free: Vec<usize>,
    map: HashMap<(usize, usize), (usize, f64)>,
    order: std::collections::BTreeSet<(OrdF64, (usize, usize))>,
    hist: HashMap<(usize, usize), f64>,
    clock: usize,
    usage: Vec<f32>,
    stage_slots: Vec<usize>,
    chunks: Vec<bool>,
    resid: Vec<i32>,
}

#[derive(Clone, Copy, PartialEq, PartialOrd)]
struct OrdF64(f64);
impl Eq for OrdF64 {}
impl Ord for OrdF64 {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.0.partial_cmp(&o.0).unwrap()
    }
}

impl ExpertCache {
    fn new(gpu: &Gpu, slot_bytes: usize, budget: usize) -> Result<ExpertCache> {
        use cudarc::driver::DevicePtr;
        let slots = budget / slot_bytes;
        ensure!(slots > 32, "expert cache budget too small: {slots} slots");
        let per_chunk: usize = std::env::var("BESPOKE_CACHE_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(128).max(1);
        let mut chunks = vec![];
        // Room for up to 4,096 elastic slots in the address table.
        let mut slot_host: Vec<u64> = vec![0; slots + 4096];
        for c in 0..slots.div_ceil(per_chunk) {
            let n = per_chunk.min(slots - c * per_chunk);
            let buf = gpu.stream.alloc_zeros::<u8>(n * slot_bytes)?;
            let base = buf.device_ptr(&gpu.stream).0;
            dbg_va("cache chunk", base, n * slot_bytes);
            for i in 0..n {
                slot_host[c * per_chunk + i] = base + (i * slot_bytes) as u64;
            }
            chunks.push(Some(buf));
        }
        let slot_tab = gpu.stream.clone_htod(&slot_host)?;
        let nch = chunks.len();
        let chunk_lo: Vec<usize> = (0..=nch).map(|c| (c * per_chunk).min(slots)).collect();
        let chunk_bytes: Vec<usize> = (0..nch).map(|c| (chunk_lo[c + 1] - chunk_lo[c]) * slot_bytes).collect();
        let slot_off: Vec<usize> = (0..slots).map(|i| (i % per_chunk) * slot_bytes).collect();
        Ok(ExpertCache {
            chunk_lo,
            chunk_bytes,
            slot_off,
            slot_layer: vec![],
            lent: vec![],
            chunks,
            per_chunk,
            slot_bytes,
            slot_host,
            slot_tab,
            n_base: slots,
            elastic: None,
            free: (0..slots).rev().collect(),
            map: HashMap::new(),
            order: Default::default(),
            hist: HashMap::new(),
            admit: std::env::var("BESPOKE_ADMIT").ok().and_then(|v| v.parse().ok()).unwrap_or(64),
            clock: 0,
            decay: std::env::var("BESPOKE_DECAY").ok().and_then(|v| v.parse().ok()).unwrap_or(0.98),
            period: {
                let d: f64 = std::env::var("BESPOKE_DECAY").ok().and_then(|v| v.parse().ok()).unwrap_or(0.98);
                ((250.0 * std::f64::consts::LN_10 / -d.ln()) as usize).clamp(64, 16384)
            },
            hits: 0,
            misses: 0,
            adm_d2d: 0,
            adm_h2d: 0,
            boost: None,
            stage_slots: vec![],
            stage_base: slots + 4096,
            relabel: false,
            adapt_stream: None,
            adapt_ev: [std::ptr::null_mut(); 2],
            pending: vec![],
            adapt_swaps: std::env::var("BESPOKE_ADAPT_SWAPS").ok().and_then(|v| v.parse().ok()).unwrap_or(160),
            adapt_min: std::env::var("BESPOKE_ADAPT_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(2.0),
            adapt_gain: std::env::var("BESPOKE_ADAPT_GAIN").ok().and_then(|v| v.parse().ok()).unwrap_or(1.5),
            swaps: 0,
            strata: std::env::var("BESPOKE_CACHE_POLICY").as_deref() == Ok("strata"),
            usage: vec![],
            rank: vec![],
            n_main: 0,
            adapt_decay: std::env::var("BESPOKE_ADAPT_DECAY").ok().and_then(|v| v.parse().ok()).unwrap_or(0.97),
            resid_dirty: false,
            adapt_t0: None,
        })
    }

    /// BESPOKE_ADAPT=1: the adaptive tier on its own low-priority stream.
    /// Snapshot for `restore_snap` (None while the cache is empty — before the engine's warm-up filled it — or an
    /// elastic pool or a lent chunk exists: not a resting state).
    pub(crate) fn snap(&mut self, resid: &mut [i32], n_exp: usize) -> Result<Option<CacheSnap>> {
        self.settle(true, resid, n_exp)?;
        if self.map.is_empty() || self.elastic.is_some() || !self.lent.is_empty() {
            return Ok(None);
        }
        Ok(Some(CacheSnap { free: self.free.clone(), map: self.map.clone(), order: self.order.clone(), hist: self.hist.clone(),
                            clock: self.clock, usage: self.usage.clone(), stage_slots: self.stage_slots.clone(),
                            chunks: self.chunks.iter().map(|c| c.is_some()).collect(), resid: resid.to_vec() }))
    }

    /// Back to `sn`: released chunks re-allocated, the snapshot's residency, scores and staging set restored, and every
    /// resident's bytes copied again from the host store (relabelling and admissions moved experts between slots).
    /// Slot addresses are the current ones (a re-allocated chunk sits elsewhere). Returns why not, changing nothing,
    /// when the snapshot's chunks cannot all be brought back or the cache is not at rest.
    pub(crate) fn restore_snap(&mut self, gpu: &Gpu, store: &ExpertStore, sn: &CacheSnap, resid: &mut [i32], n_exp: usize) -> Result<Option<String>> {
        self.settle(true, resid, n_exp)?;
        if self.elastic.is_some() {
            self.shrink(gpu, resid, n_exp)?;
        }
        if !self.lent.is_empty() {
            return Ok(Some(format!("{} chunks lent", self.lent.len())));
        }
        gpu.stream.synchronize()?;
        crate::prefill::trim_mem_pool();
        // the engine's own margin (prefill's chunk restore)
        let margin = std::env::var("BESPOKE_MARGIN_MIB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1536) << 20;
        self.restore_chunks(gpu, margin)?;
        let missing = self.chunks.iter().zip(&sn.chunks).filter(|(c, &want)| want && c.is_none()).count();
        if missing > 0 {
            return Ok(Some(format!("{missing} of the snapshot's chunks stay released")));
        }
        gpu.stream.synchronize()?;
        self.free = sn.free.clone();
        self.map = sn.map.clone();
        self.order = sn.order.clone();
        self.hist = sn.hist.clone();
        self.clock = sn.clock;
        self.usage = sn.usage.clone();
        self.stage_slots = sn.stage_slots.clone();
        self.resid_dirty = false;
        resid.copy_from_slice(&sn.resid);
        for (&key, &(slot, _)) in self.map.iter() {
            let (off, len) = store.ranges[key.0][key.1];
            let src = unsafe { store.host.add(off) } as *const std::ffi::c_void;
            let r = unsafe { cudarc::driver::sys::cuMemcpyHtoDAsync_v2(self.slot_host[slot], src, len, gpu.stream.cu_stream()) };
            ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "snapshot restore copy failed: {r:?}");
        }
        gpu.stream.memcpy_htod(&self.slot_host, &mut self.slot_tab)?;
        gpu.stream.synchronize()?;
        Ok(None)
    }

    pub(crate) fn enable_adapt(&mut self, gpu: &Gpu) -> Result<()> {
        use cudarc::driver::sys;
        let (least, _greatest) = cudarc::driver::result::stream::get_priority_range()?;
        self.adapt_stream = Some(gpu.ctx.new_stream_with_priority(least)?);
        for e in self.adapt_ev.iter_mut() {
            let r = unsafe { sys::cuEventCreate(e, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32) };
            ensure!(r == sys::CUresult::CUDA_SUCCESS, "adapt event: {r:?}");
        }
        Ok(())
    }

    /// The adaptive tier's copies in flight: when they have landed (or `wait`: once they have), their experts become
    /// resident. Returns whether nothing is in flight any more.
    fn settle(&mut self, wait: bool, resid: &mut [i32], n_exp: usize) -> Result<bool> {
        use cudarc::driver::sys;
        if self.pending.is_empty() {
            return Ok(true);
        }
        let r = unsafe { if wait { sys::cuEventSynchronize(self.adapt_ev[1]) } else { sys::cuEventQuery(self.adapt_ev[1]) } };
        if r == sys::CUresult::CUDA_ERROR_NOT_READY {
            return Ok(false);
        }
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "adapt copies: {r:?}");
        for (key, slot) in std::mem::take(&mut self.pending) {
            // the score kept growing in the history while the copy flew
            let sc = self.hist.remove(&key).unwrap_or(0.0);
            self.order.insert((OrdF64(sc), key));
            self.map.insert(key, (slot, sc));
            resid[key.0 * n_exp + key.1] = slot as i32;
        }
        Ok(true)
    }

    /// One adaptive round (see `adapt_stream`); `gain` is the current update's score unit.
    fn adapt_round(&mut self, gpu: &Gpu, store: &ExpertStore, gain: f64, resid: &mut [i32], n_exp: usize) -> Result<()> {
        if self.adapt_stream.is_none() || !self.pending.is_empty() {
            return Ok(());
        }
        let n_l = store.ranges.len();
        let (min, margin) = (self.adapt_min * gain, self.adapt_gain * gain);
        let mut cand: Vec<Vec<(f64, usize)>> = vec![vec![]; n_l];
        for (&(l, e), &sc) in self.hist.iter() {
            if sc >= min && l < n_l {
                cand[l].push((sc, e));
            }
        }
        let mut vict: Vec<Vec<(f64, usize)>> = vec![vec![]; n_l];
        for (&(l, e), &(_, sc)) in self.map.iter() {
            if l < n_l && !cand[l].is_empty() {
                vict[l].push((sc, e));
            }
        }
        let mut swaps: Vec<(f64, usize, usize, usize)> = vec![];
        for l in 0..n_l {
            if cand[l].is_empty() || vict[l].is_empty() {
                continue;
            }
            cand[l].sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
            vict[l].sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
            for (c, v) in cand[l].iter().zip(vict[l].iter()) {
                if c.0 < v.0 + margin {
                    break;
                }
                swaps.push((c.0 - v.0, l, c.1, v.1));
            }
        }
        if swaps.is_empty() {
            return Ok(());
        }
        swaps.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        swaps.truncate(self.adapt_swaps);
        self.adapt_copy(gpu, store, &swaps, resid, n_exp)
    }

    /// Strata's adaptive round (generate.cpp `adapt`), over `usage`: per main layer, the non-resident experts with
    /// usage ≥ 2.0 (BESPOKE_ADAPT_MIN), most used first, against the residents, least used first, pairwise while
    /// the candidate leads by `adapt_gain`; the largest gains first, at most `adapt_swaps`; then usage × decay.
    fn adapt_strata(&mut self, gpu: &Gpu, store: &ExpertStore, resid: &mut [i32], n_exp: usize) -> Result<()> {
        if self.adapt_stream.is_none() || !self.pending.is_empty() {
            return Ok(());
        }
        let (min, margin) = (self.adapt_min as f32, self.adapt_gain as f32);
        let mut swaps: Vec<(f64, usize, usize, usize)> = vec![];
        let (mut cand, mut vict): (Vec<(f32, usize)>, Vec<(f32, usize)>) = (vec![], vec![]);
        for l in 0..self.n_main {
            cand.clear();
            vict.clear();
            let u = &self.usage[l * n_exp..(l + 1) * n_exp];
            for e in 0..n_exp {
                if resid[l * n_exp + e] < 0 {
                    if u[e] >= min {
                        cand.push((u[e], e));
                    }
                } else {
                    vict.push((u[e], e));
                }
            }
            if cand.is_empty() || vict.is_empty() {
                continue;
            }
            cand.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
            vict.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
            for (c, v) in cand.iter().zip(vict.iter()) {
                if c.0 < v.0 + margin {
                    break;
                }
                swaps.push(((c.0 - v.0) as f64, l, c.1, v.1));
            }
        }
        swaps.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        swaps.truncate(self.adapt_swaps);
        self.adapt_copy(gpu, store, &swaps, resid, n_exp)?;
        for v in self.usage.iter_mut() {
            *v *= self.adapt_decay;
        }
        Ok(())
    }

    /// A free slot for an expert of `layer`: with sized slots one carved for that layer, else a uniform one (-1).
    fn take_free(&mut self, layer: usize) -> Option<usize> {
        if self.slot_layer.is_empty() {
            return self.free.pop();
        }
        let lay = |s: usize| self.slot_layer.get(s).copied().unwrap_or(-1);
        let i = self.free.iter().rposition(|&s| lay(s) == layer as i32).or_else(|| self.free.iter().rposition(|&s| lay(s) < 0))?;
        Some(self.free.swap_remove(i))
    }

    /// Strata's sized slots (`ExpertCache::open_sized`): carve the base chunks into slots of each layer's expert size
    /// (`size[l]`), one per entry of `order` (the layers of the experts the cache will hold, in fill order), chunk
    /// after chunk; an entry that does not fit a chunk's rest goes to the next chunk. Only on an empty cache (startup,
    /// before the staging set is used).
    pub(crate) fn relayout_sized(&mut self, gpu: &Gpu, size: &[usize], order: &[usize]) -> Result<usize> {
        use cudarc::driver::DevicePtr;
        ensure!(self.map.is_empty() && self.pending.is_empty() && self.elastic.is_none(), "relayout_sized: the cache is in use");
        let stage: Vec<u64> = self.stage_slots.iter().map(|&s| self.slot_host[s]).collect();
        let (mut host, mut off, mut lay, mut lo) = (vec![], vec![], vec![], vec![0usize]);
        let mut it = order.iter().copied().peekable();
        for c in 0..self.chunks.len() {
            let base = self.chunks[c].as_ref().map(|b| b.device_ptr(&gpu.stream).0).ok_or_else(|| anyhow!("relayout_sized: chunk {c} released"))?;
            let mut used = 0usize;
            loop {
                let (l, sz) = match it.peek() {
                    Some(&l) => (l as i32, size[l].div_ceil(256) * 256),
                    None => (-1, self.slot_bytes),
                };
                if used + sz > self.chunk_bytes[c] {
                    break;
                }
                host.push(base + used as u64);
                off.push(used);
                lay.push(l);
                used += sz;
                it.next();
            }
            lo.push(host.len());
        }
        let n = host.len();
        self.n_base = n;
        self.chunk_lo = lo;
        self.slot_off = off;
        lay.resize(n + 4096, -1);
        self.slot_layer = lay;
        host.resize(n + 4096, 0);
        self.stage_base = n + 4096;
        self.stage_slots = (self.stage_base..self.stage_base + stage.len()).collect();
        host.extend_from_slice(&stage);
        self.slot_host = host;
        self.free = (0..n).rev().collect();
        self.slot_tab = gpu.stream.clone_htod(&self.slot_host)?;
        Ok(n)
    }

    /// Strata policy: fill the free slots with the profile's ranked experts not resident yet, in rank order.
    pub(crate) fn fill_ranked(&mut self, gpu: &Gpu, store: &ExpertStore, resid: &mut [i32], n_exp: usize) -> Result<usize> {
        let rank = std::mem::take(&mut self.rank);
        let n = self.admit_keys(gpu, store, &rank, resid, n_exp);
        self.rank = rank;
        n
    }

    /// Admit `keys` (in order, the resident ones skipped) into free slots by HtoD copies on the main stream.
    pub(crate) fn admit_keys(&mut self, gpu: &Gpu, store: &ExpertStore, keys: &[(usize, usize)], resid: &mut [i32], n_exp: usize) -> Result<usize> {
        let k: Vec<((usize, usize), f64)> = keys.iter().map(|&k| (k, 0.0)).collect();
        self.admit_scored(gpu, store, &k, resid, n_exp)
    }

    /// The residents before a prompt (with their scores), as many as fit into free slots again, highest first.
    pub(crate) fn held(&self) -> Vec<((usize, usize), f64)> {
        let mut v: Vec<((usize, usize), f64)> = self.map.iter().map(|(&k, &(_, sc))| (k, sc)).collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        v
    }

    /// `admit_keys` with each expert's score kept (our policy evicts by score).
    pub(crate) fn admit_scored(&mut self, gpu: &Gpu, store: &ExpertStore, keys: &[((usize, usize), f64)], resid: &mut [i32], n_exp: usize) -> Result<usize> {
        self.settle(true, resid, n_exp)?;
        let mut n = 0;
        for &(key, sc) in keys {
            if self.map.contains_key(&key) {
                continue;
            }
            let Some(slot) = self.take_free(key.0) else {
                if self.slot_layer.is_empty() { break } else { continue }
            };
            self.hist.remove(&key);
            self.order.insert((OrdF64(sc), key));
            self.map.insert(key, (slot, sc));
            resid[key.0 * n_exp + key.1] = slot as i32;
            let (off, len) = store.ranges[key.0][key.1];
            let src = unsafe { store.host.add(off) } as *const std::ffi::c_void;
            let r = unsafe { cudarc::driver::sys::cuMemcpyHtoDAsync_v2(self.slot_host[slot], src, len, gpu.stream.cu_stream()) };
            ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "fill copy failed: {r:?}");
            n += 1;
        }
        Ok(n)
    }

    /// Queue the swaps (score gain, layer, in, out) on the adaptive stream.
    fn adapt_copy(&mut self, gpu: &Gpu, store: &ExpertStore, swaps: &[(f64, usize, usize, usize)], resid: &mut [i32], n_exp: usize) -> Result<()> {
        use cudarc::driver::sys;
        let Some(st) = self.adapt_stream.clone() else { return Ok(()) };
        if swaps.is_empty() {
            return Ok(());
        }
        // the copies start after everything queued on the main stream so far (it may still read the victims' slots)
        unsafe {
            let r = sys::cuEventRecord(self.adapt_ev[0], gpu.stream.cu_stream());
            ensure!(r == sys::CUresult::CUDA_SUCCESS, "adapt fence: {r:?}");
            let r = sys::cuStreamWaitEvent(st.cu_stream(), self.adapt_ev[0], 0);
            ensure!(r == sys::CUresult::CUDA_SUCCESS, "adapt wait: {r:?}");
        }
        for &(_, l, ein, eout) in swaps {
            let vkey = (l, eout);
            let Some((slot, vsc)) = self.map.remove(&vkey) else { continue };
            self.order.remove(&(OrdF64(vsc), vkey));
            self.hist.insert(vkey, vsc);
            resid[l * n_exp + eout] = -1;
            let (off, len) = store.ranges[l][ein];
            let dst = self.slot_host[slot];
            dbg_copy("adapt-h2d", "adapt", dst, len);
            let src = unsafe { store.host.add(off) } as *const std::ffi::c_void;
            let r = unsafe { sys::cuMemcpyHtoDAsync_v2(dst, src, len, st.cu_stream()) };
            ensure!(r == sys::CUresult::CUDA_SUCCESS, "adapt copy: {r:?}");
            self.pending.push(((l, ein), slot));
        }
        self.swaps += self.pending.len() as u64;
        self.adapt_t0 = Some(std::time::Instant::now());
        let r = unsafe { sys::cuEventRecord(self.adapt_ev[1], st.cu_stream()) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "adapt record: {r:?}");
        Ok(())
    }

    /// Add the staging allocation's `n` slots (at `base`) to the slot table as the initial staging set.
    pub(crate) fn attach_stage(&mut self, gpu: &Gpu, base: u64, n: usize, relabel: bool) -> Result<()> {
        ensure!(self.slot_host.len() == self.stage_base, "staging set attached twice");
        for i in 0..n {
            self.slot_host.push(base + (i * self.slot_bytes) as u64);
        }
        self.stage_slots = (self.stage_base..self.stage_base + n).collect();
        self.slot_tab = gpu.stream.clone_htod(&self.slot_host)?;
        self.relabel = relabel;
        Ok(())
    }

    /// Device addresses of the staging indices (uploaded to the kernels' stage table).
    pub(crate) fn stage_addrs(&self) -> Vec<u64> {
        self.stage_slots.iter().map(|&s| self.slot_host[s]).collect()
    }

    /// Move every staging index whose slot satisfies `gone` to another slot (a free one, else the lowest-score
    /// resident outside `gone`; its expert is evicted, score kept): before a chunk or the elastic pool is freed.
    fn move_stage_out(&mut self, gone: &dyn Fn(usize) -> bool, resid: &mut [i32], n_exp: usize) -> Result<()> {
        for ss in 0..self.stage_slots.len() {
            if !gone(self.stage_slots[ss]) {
                continue;
            }
            let repl = if let Some(i) = self.free.iter().position(|&f| !gone(f)) {
                self.free.swap_remove(i)
            } else {
                let Some(&(sc, key)) = self.order.iter().find(|(sc, k)| sc.0.is_finite() && !gone(self.map[k].0)) else {
                    anyhow::bail!("no slot to move staging index {ss} to")
                };
                self.order.remove(&(sc, key));
                let (slot, score) = self.map.remove(&key).unwrap();
                self.hist.insert(key, score);
                resid[key.0 * n_exp + key.1] = -1;
                slot
            };
            self.stage_slots[ss] = repl;
        }
        Ok(())
    }

    pub fn slots(&self) -> usize {
        self.free.len() + self.map.len()
    }

    /// Lend `slots` extra slots in a new elastic pool (no-op if one exists).
    fn grow(&mut self, gpu: &Gpu, slots: usize) -> Result<usize> {
        use cudarc::driver::DevicePtr;
        let slots = slots.min(4096);
        if self.elastic.is_some() || slots < 16 {
            return Ok(0);
        }
        let pool = gpu.stream.alloc_zeros::<u8>(slots * self.slot_bytes)?;
        let base = pool.device_ptr(&gpu.stream).0;
        dbg_va("elastic alloc", base, slots * self.slot_bytes);
        for i in 0..slots {
            self.slot_host[self.n_base + i] = base + (i * self.slot_bytes) as u64;
            self.free.push(self.n_base + i);
        }
        gpu.stream.memcpy_htod(&self.slot_host, &mut self.slot_tab)?;
        self.elastic = Some(pool);
        Ok(slots)
    }

    /// Take the elastic pool back: its residents are evicted (their scores stay in the history), the pool freed.
    /// Evict the `n` lowest-score residents (base slots only) and hand their slots out (prefill pool); they are
    /// returned empty with `give_back`.
    pub(crate) fn borrow_lowest(&mut self, n: usize, resid: &mut [i32], n_exp: usize) -> Vec<usize> {
        let _ = self.settle(true, resid, n_exp);
        if !self.slot_layer.is_empty() {
            return self.borrow_chunks(n, resid, n_exp);
        }
        let mut out: Vec<usize> = self.free.iter().copied().filter(|&s| s < self.n_base).take(n).collect();
        self.free.retain(|s| !out.contains(s));
        while out.len() < n {
            let Some(&(sc, key)) = self.order.iter().next() else { break };
            self.order.remove(&(sc, key));
            let (slot, score) = self.map.remove(&key).unwrap();
            self.hist.insert(key, score);
            resid[key.0 * n_exp + key.1] = -1;
            out.push(slot);
        }
        out
    }

    /// After a prompt (N.5, Strata's "lent slots refilled" / SlenderEngine's parallel refill): fill every free slot
    /// with the highest-scoring non-resident experts (the ones the prompt evicted keep their scores in `hist`), by
    /// HtoD copies on the main stream, so decode does not start with the borrowed part of the cache empty.
    /// Returns the number of experts admitted.
    pub(crate) fn refill(&mut self, gpu: &Gpu, store: &ExpertStore, resid: &mut [i32], n_exp: usize, n_layers: usize) -> Result<usize> {
        self.settle(true, resid, n_exp)?;
        if self.free.is_empty() {
            return Ok(0);
        }
        let mut cand: Vec<(f64, (usize, usize))> =
            self.hist.iter().filter(|(k, _)| k.0 < n_layers && !self.map.contains_key(k)).map(|(k, &v)| (v, *k)).collect();
        cand.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut n = 0;
        for (sc, key) in cand {
            let Some(slot) = self.free.pop() else { break };
            self.hist.remove(&key);
            self.order.insert((OrdF64(sc), key));
            self.map.insert(key, (slot, sc));
            resid[key.0 * n_exp + key.1] = slot as i32;
            let (off, len) = store.ranges[key.0][key.1];
            let src = unsafe { store.host.add(off) } as *const std::ffi::c_void;
            let r = unsafe { cudarc::driver::sys::cuMemcpyHtoDAsync_v2(self.slot_host[slot], src, len, gpu.stream.cu_stream()) };
            ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "refill copy failed: {r:?}");
            n += 1;
        }
        Ok(n)
    }

    /// Sized slots: lend whole base chunks from the last one down (none holding pinned experts), their residents
    /// evicted, each carved into uniform slots meanwhile (Strata lends the arena's last slots to its prompt path); a
    /// uniform free slot (elastic) goes first.
    fn borrow_chunks(&mut self, n: usize, resid: &mut [i32], n_exp: usize) -> Vec<usize> {
        let lay = |c: &Self, s: usize| c.slot_layer.get(s).copied().unwrap_or(-1);
        let mut out: Vec<usize> = self.free.iter().copied().filter(|&s| lay(self, s) < 0 && s < self.n_base + 4096).take(n).collect();
        self.free.retain(|s| !out.contains(s));
        for c in (0..self.chunks.len()).rev() {
            if out.len() >= n {
                break;
            }
            let (lo, hi) = (self.chunk_lo[c], self.chunk_lo[c + 1]);
            if self.chunks[c].is_none() || hi == lo {
                continue;
            }
            // a chunk's first slot sits at offset 0
            let base = self.slot_host[lo];
            if self.lent.contains(&c) || self.map.values().any(|v| v.0 >= lo && v.0 < hi && v.1.is_infinite()) {
                continue;
            }
            let gone: Vec<((usize, usize), (usize, f64))> = self.map.iter().filter(|(_, v)| v.0 >= lo && v.0 < hi).map(|(k, v)| (*k, *v)).collect();
            for (key, (_, sc)) in gone {
                self.map.remove(&key);
                self.order.remove(&(OrdF64(sc), key));
                self.hist.insert(key, sc);
                resid[key.0 * n_exp + key.1] = -1;
            }
            self.free.retain(|&s| s < lo || s >= hi);
            let k = (self.chunk_bytes[c] / self.slot_bytes).min(hi - lo).min(n - out.len());
            for j in 0..k {
                self.slot_host[lo + j] = base + (j * self.slot_bytes) as u64;
                out.push(lo + j);
            }
            self.lent.push(c);
        }
        out
    }

    pub(crate) fn give_back(&mut self, slots: &[usize]) {
        if self.slot_layer.is_empty() {
            self.free.extend_from_slice(slots);
            return;
        }
        let in_lent = |c: &Self, s: usize| c.lent.iter().any(|&k| s >= c.chunk_lo[k] && s < c.chunk_lo[k + 1]);
        let other: Vec<usize> = slots.iter().copied().filter(|&s| !in_lent(self, s)).collect();
        self.free.extend_from_slice(&other);
        for c in std::mem::take(&mut self.lent) {
            let lo = self.chunk_lo[c];
            if self.chunks[c].is_none() || self.chunk_lo[c + 1] == lo {
                continue;
            }
            let base = self.slot_host[lo];
            for sl in lo..self.chunk_lo[c + 1] {
                self.slot_host[sl] = base + self.slot_off[sl] as u64;
                self.free.push(sl);
            }
        }
    }

    /// Base slots currently backed by memory.
    pub(crate) fn base_present(&self) -> usize {
        self.chunks.iter().enumerate().filter(|(_, c)| c.is_some()).map(|(c, _)| self.chunk_lo[c + 1] - self.chunk_lo[c]).sum()
    }

    /// Free whole base chunks until `want` bytes are released or only `floor` base slots remain: the chunks whose
    /// residents have the lowest total score go first; their residents are evicted (scores kept in the history).
    /// Returns the bytes released. Call with no copies in flight into these slots (the caller synchronizes).
    /// Make every expert of `layer` resident for good (BESPOKE_MTP_PIN, the MTP draft layer; Strata's drafter keeps all
    /// its experts in dedicated VRAM, cuda LOG L-066): admitted now with an infinite score, so eviction never picks
    /// them and `release_chunks` never gives their chunks away. Returns the number of slots taken.
    pub(crate) fn pin_layer(&mut self, gpu: &Gpu, store: &ExpertStore, layer: usize, resid: &mut [i32], n_exp: usize) -> Result<usize> {
        self.settle(true, resid, n_exp)?;
        let mut n = 0;
        for e in 0..store.ranges[layer].len() {
            let key = (layer, e);
            if self.map.contains_key(&key) {
                continue;
            }
            let Some(slot) = self.take_free(layer) else { anyhow::bail!("no free slot to pin layer {layer} expert {e}") };
            self.order.insert((OrdF64(f64::INFINITY), key));
            self.map.insert(key, (slot, f64::INFINITY));
            self.hist.remove(&key);
            resid[layer * n_exp + e] = slot as i32;
            let (off, len) = store.ranges[layer][e];
            let src = unsafe { store.host.add(off) } as *const std::ffi::c_void;
            let r = unsafe { cudarc::driver::sys::cuMemcpyHtoDAsync_v2(self.slot_host[slot], src, len, gpu.stream.cu_stream()) };
            ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "pin copy failed: {r:?}");
            n += 1;
        }
        gpu.stream.synchronize()?;
        Ok(n)
    }

    pub(crate) fn release_chunks(&mut self, gpu: &Gpu, want: usize, floor: usize, resid: &mut [i32], n_exp: usize) -> Result<usize> {
        self.settle(true, resid, n_exp)?;
        let mut score = vec![0f64; self.chunks.len()];
        for (_, &(slot, sc)) in self.map.iter() {
            if slot < self.n_base {
                score[self.chunk_lo.partition_point(|&lo| lo <= slot) - 1] += sc;
            }
        }
        let mut order: Vec<usize> = (0..self.chunks.len()).filter(|&c| self.chunks[c].is_some()).collect();
        order.sort_by(|&a, &b| score[a].total_cmp(&score[b]));
        let mut released = 0usize;
        for c in order {
            if score[c].is_infinite() {
                continue; // holds pinned experts (pin_layer)
            }
            let (lo, hi) = (self.chunk_lo[c], self.chunk_lo[c + 1]);
            let n = hi - lo;
            if released >= want || self.base_present().saturating_sub(n) < floor || self.lent.contains(&c) {
                break;
            }
            self.move_stage_out(&|x| x >= lo && x < hi, resid, n_exp)?;
            let gone: Vec<((usize, usize), (usize, f64))> =
                self.map.iter().filter(|(_, v)| v.0 >= lo && v.0 < hi).map(|(k, v)| (*k, *v)).collect();
            for (key, (_, sc)) in gone {
                self.map.remove(&key);
                self.order.remove(&(OrdF64(sc), key));
                self.hist.insert(key, sc);
                resid[key.0 * n_exp + key.1] = -1;
            }
            self.free.retain(|&s| s < lo || s >= hi);
            for s in lo..hi {
                self.slot_host[s] = 0;
            }
            if let Some(b) = self.chunks[c].as_ref() {
                use cudarc::driver::DevicePtr;
                dbg_va("cache chunk release", b.device_ptr(&gpu.stream).0, b.len());
            }
            self.chunks[c] = None;
            released += self.chunk_bytes[c];
        }
        if released > 0 {
            gpu.stream.synchronize()?;
            gpu.stream.memcpy_htod(&self.slot_host, &mut self.slot_tab)?;
            gpu.stream.synchronize()?;
        }
        Ok(released)
    }

    /// Re-allocate released base chunks while at least `keep_free` bytes of VRAM stay free; their slots come back
    /// empty. Returns the slots restored.
    pub(crate) fn restore_chunks(&mut self, gpu: &Gpu, keep_free: usize) -> Result<usize> {
        use cudarc::driver::DevicePtr;
        let mut restored = 0usize;
        for c in 0..self.chunks.len() {
            if self.chunks[c].is_some() {
                continue;
            }
            let (lo, hi) = (self.chunk_lo[c], self.chunk_lo[c + 1]);
            let n = hi - lo;
            let (free, _) = cudarc::driver::result::mem_get_info()?;
            if free < keep_free + self.chunk_bytes[c] {
                break;
            }
            let Ok(buf) = gpu.stream.alloc_zeros::<u8>(self.chunk_bytes[c]) else { break };
            let base = buf.device_ptr(&gpu.stream).0;
            dbg_va("cache chunk restore", base, self.chunk_bytes[c]);
            for sl in lo..hi {
                self.slot_host[sl] = base + self.slot_off[sl] as u64;
                self.free.push(sl);
            }
            self.chunks[c] = Some(buf);
            restored += n;
        }
        if restored > 0 {
            gpu.stream.memcpy_htod(&self.slot_host, &mut self.slot_tab)?;
        }
        Ok(restored)
    }

    fn shrink(&mut self, gpu: &Gpu, resid: &mut [i32], n_exp: usize) -> Result<()> {
        self.settle(true, resid, n_exp)?;
        if self.elastic.is_none() {
            return Ok(());
        }
        let nb = self.n_base;
        let el = |x: usize| x >= nb && x < nb + 4096;
        self.move_stage_out(&el, resid, n_exp)?;
        let gone: Vec<((usize, usize), (usize, f64))> = self.map.iter().filter(|(_, v)| el(v.0)).map(|(k, v)| (*k, *v)).collect();
        for (key, (_, sc)) in gone {
            self.map.remove(&key);
            self.order.remove(&(OrdF64(sc), key));
            self.hist.insert(key, sc);
            resid[key.0 * n_exp + key.1] = -1;
        }
        self.free.retain(|&s| !el(s));
        gpu.stream.synchronize()?;
        if let Some(p) = self.elastic.as_ref() {
            use cudarc::driver::DevicePtr;
            dbg_va("elastic free", p.device_ptr(&gpu.stream).0, p.len());
        }
        self.elastic = None;
        Ok(())
    }

    /// After a token: account hits / misses of its routing (`routes[l]` = experts used in layer l), admit the misses
    /// (async copies into slots, evicting the lowest decayed score), and refresh the device residency table.
    fn update(
        &mut self,
        gpu: &Gpu,
        store: &ExpertStore,
        routes: &[Vec<i32>],
        _pos: usize,
        resid: &mut [i32],
        staged: &HashMap<(usize, usize), usize>,
    ) -> Result<()> {
        if self.strata {
            let n_exp = store.descs[0].len();
            // Copies land only at a window's start (`cache_land`, Strata's apply_pending): a round still in flight
            // then makes adapt_strata return at once (no new round, no decay), as Strata's adapt() does.
            if self.usage.len() < routes.len() * n_exp {
                self.usage.resize(routes.len() * n_exp, 0.0);
            }
            for (l, es) in routes.iter().enumerate() {
                let mut seen: Vec<i32> = Vec::with_capacity(es.len());
                for &e in es {
                    if e < 0 || e as usize >= n_exp {
                        continue;
                    }
                    self.usage[l * n_exp + e as usize] += 1.0;
                    if !seen.contains(&e) {
                        seen.push(e);
                        if resid[l * n_exp + e as usize] >= 0 { self.hits += 1 } else { self.misses += 1 }
                    }
                }
            }
            self.resid_dirty = true;
            return self.adapt_strata(gpu, store, resid, n_exp);
        }
        self.clock += 1;
        let token = self.clock;
        let (d, per) = (self.decay, self.period);
        let gain = (1.0f64 / d).powi((token % per) as i32);
        if token % per == 0 && token > 0 {
            let f = d.powi(per as i32);
            for v in self.map.values_mut() {
                v.1 *= f;
            }
            for v in self.hist.values_mut() {
                *v *= f;
            }
            self.order = self.map.iter().map(|(k, v)| (OrdF64(v.1), *k)).collect();
        }
        let n_exp = store.descs[0].len();
        self.settle(false, resid, n_exp)?;
        let used: std::collections::HashSet<(usize, usize)> =
            routes.iter().enumerate().flat_map(|(l, es)| es.iter().map(move |&e| (l, e as usize))).collect();
        // Phase 1: hits refresh their score; misses gain score in the history and become candidates. Each (layer, expert)
        // counts once per update: substituted routes (BESPOKE_MTP_TOPK / BESPOKE_MTP_SKIP) repeat an expert, and a key
        // admitted twice left a stale entry in `order` (a later eviction panicked on the missing map entry).
        let mut cand: Vec<(f64, (usize, usize))> = vec![];
        let mut seen: std::collections::HashSet<(usize, usize)> = std::collections::HashSet::with_capacity(used.len());
        for (l, es) in routes.iter().enumerate() {
            for &e in es {
                let key = (l, e as usize);
                if !seen.insert(key) {
                    continue;
                }
                let gain = match self.boost {
                    Some((bl, f)) if bl == l => gain * f,
                    _ => gain,
                };
                if let Some(&(slot, sc)) = self.map.get(&key) {
                    self.hits += 1;
                    self.order.remove(&(OrdF64(sc), key));
                    self.order.insert((OrdF64(sc + gain), key));
                    self.map.insert(key, (slot, sc + gain));
                } else {
                    self.misses += 1;
                    let ns = self.hist.get(&key).copied().unwrap_or(0.0) + gain;
                    self.hist.insert(key, ns);
                    // BESPOKE_ADMIT_STAGED=1 (L-060): only experts staged this step enter the cache (device-to-device);
                    // CPU-computed misses would need a PCIe copy each.
                    if (!admit_staged() || staged.contains_key(&key)) && !self.pending.iter().any(|p| p.0 == key) {
                        cand.push((ns, key));
                    }
                }
            }
        }
        // Phase 2: admit at most `admit` candidates, best first, each only if it beats the weakest resident.
        cand.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        for (ns, key) in cand.into_iter().take(self.admit) {
            let slot = match self.free.pop() {
                Some(s) => s,
                None => {
                    let Some(&victim) = self.order.iter().find(|(_, k)| !used.contains(k)) else { break };
                    if victim.0 .0 >= ns {
                        break;
                    }
                    self.order.remove(&victim);
                    let (vslot, vsc) = self.map.remove(&victim.1).unwrap();
                    self.hist.insert(victim.1, vsc);
                    resid[victim.1 .0 * n_exp + victim.1 .1] = -1;
                    vslot
                }
            };
            // M4: a staged expert keeps its staging slot (relabelled resident); the slot just obtained becomes that
            // staging index. Same bytes, no copy.
            let ss = staged.get(&key).copied();
            let (slot, relabelled) = match ss {
                Some(ss) if self.relabel => {
                    let new = self.stage_slots[ss];
                    self.stage_slots[ss] = slot;
                    (new, true)
                }
                _ => (slot, false),
            };
            self.hist.remove(&key);
            self.order.insert((OrdF64(ns), key));
            self.map.insert(key, (slot, ns));
            resid[key.0 * n_exp + key.1] = slot as i32;
            if relabelled {
                self.adm_d2d += 1;
                continue;
            }
            let (off, len) = store.ranges[key.0][key.1];
            let dst = self.slot_host[slot];
            dbg_copy(if staged.contains_key(&key) { "admit-d2d" } else { "admit-h2d" }, "main", dst, len);
            if staged.contains_key(&key) {
                self.adm_d2d += 1;
            } else {
                self.adm_h2d += 1;
            }
            let r = if let Some(&ss) = staged.get(&key) {
                // Already in VRAM from this token's staging: device-to-device.
                unsafe { cudarc::driver::sys::cuMemcpyDtoDAsync_v2(dst, self.slot_host[self.stage_slots[ss]], len, gpu.stream.cu_stream()) }
            } else {
                let src = unsafe { store.host.add(off) } as *const std::ffi::c_void;
                unsafe { cudarc::driver::sys::cuMemcpyHtoDAsync_v2(dst, src, len, gpu.stream.cu_stream()) }
            };
            ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "expert copy failed: {r:?}");
        }
        self.adapt_round(gpu, store, gain, resid, n_exp)?;
        Ok(())
    }
}

fn bits_args(b: Bits) -> (i32, i32) {
    match b {
        Bits::Int(k) => (k as i32, 0),
        Bits::Half(ka) => (ka as i32, 1),
    }
}

fn cb_arg(c: Codebook) -> i32 {
    match c {
        Codebook::Plain => 0,
        Codebook::Mcg => 1,
        Codebook::Mul1 => 2,
    }
}

fn desc_of(gpu: &Gpu, d: &Exl3Dev) -> Desc {
    use cudarc::driver::DevicePtr;
    let s = &gpu.stream;
    Desc {
        trellis: d.trellis.device_ptr(s).0,
        suh: d.suh.device_ptr(s).0,
        svh: d.svh.device_ptr(s).0,
        k: d.k as i32,
        n: d.n as i32,
        words: d.words,
        ka: d.ka,
        half_k: d.half_k,
        cb: d.cb,
        phase: 0,
        pad: 0,
    }
}

fn desc_bytes(ds: &[Desc]) -> Vec<u8> {
    let mut v = Vec::with_capacity(ds.len() * std::mem::size_of::<Desc>());
    for d in ds {
        // SAFETY: Desc is repr(C) plain data.
        v.extend_from_slice(unsafe { std::slice::from_raw_parts(d as *const Desc as *const u8, std::mem::size_of::<Desc>()) });
    }
    v
}

/// BESPOKE_LAYER_TS state (Strata's STRATA_VERIFY_PROFILE stages, for side-by-side reports): per MoE layer, GPU timer
/// stamps on the main stream at LTS_N points ([layer][point][t, staging counter]); a stage's time is the gap to the
/// previous point. Reported per window size and overall as ms per verify window, every `every` windows.
pub(crate) struct LayerTs {
    pub(crate) buf: CudaSlice<u64>,
    pub(crate) every: u64,
    pub(crate) steps: u64,
    /// [rows][stage] ns summed, [rows] windows, [rows] layers with staging
    sum: Vec<[f64; LTS_N]>,
    win: Vec<u64>,
    staged: Vec<u64>,
    /// [rows][staged?] (layers, ns of the resident-expert stage, ns of the shared expert): the hits stage split by whether
    /// a staging copy ran beside it
    split: Vec<[[f64; 3]; 2]>,
    /// [rows] (ns between a layer's combine and the next layer's MoE start, summed; ns from the first layer's MoE
    /// start to the last layer's combine)
    body: Vec<[f64; 2]>,
    /// the last window's per-layer (resident-expert stage ns, staged?) and, per [rows][staged?], (ns, hit experts, layers):
    /// the stage's cost per distinct resident expert (staged layers route to more distinct experts)
    last_hits: Vec<(f64, bool)>,
    per_exp: Vec<[[f64; 3]; 2]>,
    /// the model's layers (the MTP draft layer, index n_main, stamps too but is not part of a verify window)
    n_main: usize,
    /// Strata's decode-timing units, summed over multi-row windows' layers: [VRAM hit entries, CPU experts, CPU
    /// entries, PCIe experts, PCIe entries], and the layer-windows counted
    pub(crate) cnt: [f64; 6],
    pub(crate) cnt_lw: f64,
}

/// Stamp points: 0 MoE start (router GEMV), 1 after route + plan + CPU post, 2 after the resident experts (phase 0,
/// with x's quantization), 3 after the shared expert, 4 after the wait for the staged gate / up copy, 5 after the
/// staged experts (phase 1, with the down copy's wait), 6 after the CPU gather, 7 after the combine.
pub(crate) const LTS_N: usize = 8;
const LTS_NAMES: [&str; LTS_N] = ["-", "router+plan+post", "VRAM hits (+quant)", "shared", "waitB (gu copy)", "PCIe grp (+dn wait)",
                                  "waitCPU+copy", "combine"];
/// BESPOKE_MOE_PIPE=strata: the points are Strata's stages (its STRATA_VERIFY_PROFILE names)
const LTS_NAMES_S: [&str; LTS_N] = ["-", "router+plan+bell", "VRAM hits (+quant)", "fetch", "shared", "PCIe grp", "waitCPU+copy",
                                    "combine"];

impl LayerTs {
    pub(crate) fn new(s: &Arc<cudarc::driver::CudaStream>, nl: usize, n_main: usize, every: u64) -> Result<LayerTs> {
        Ok(LayerTs { buf: s.alloc_zeros::<u64>(2 * LTS_N * (nl + 1))?, every, steps: 0, sum: vec![[0.0; LTS_N]; 9], win: vec![0; 9],
                     staged: vec![0; 9], split: vec![[[0.0; 3]; 2]; 9], body: vec![[0.0; 2]; 9], last_hits: vec![], per_exp: vec![[[0.0; 3]; 2]; 9], n_main, cnt: [0.0; 6], cnt_lw: 0.0 })
    }

    /// Read and clear the stamps after a verify window of `rows` rows; report every `every` windows.
    fn collect(&mut self, s: &Arc<cudarc::driver::CudaStream>, rows: usize) -> Result<()> {
        let v = s.clone_dtoh(&self.buf)?;
        s.memset_zeros(&mut self.buf)?;
        let r = rows.min(8);
        {
            // between layers (attention / GDN halves, HC) and the whole layer stack's span
            let ls: Vec<&[u64]> = v.chunks(2 * LTS_N).take(self.n_main).collect();
            let (mut first, mut last) = (0u64, 0u64);
            for (a, b) in ls.iter().zip(ls.iter().skip(1)) {
                let (end, start) = (a[2 * (LTS_N - 1)], b[0]);
                if end > 0 && start > end {
                    self.body[r][0] += (start - end) as f64;
                }
            }
            if let (Some(a), Some(b)) = (ls.iter().find(|m| m[0] > 0), ls.iter().rev().find(|m| m[2 * (LTS_N - 1)] > 0)) {
                first = a[0];
                last = b[2 * (LTS_N - 1)];
            }
            if last > first && first > 0 {
                self.body[r][1] += (last - first) as f64;
            }
        }
        self.last_hits.clear();
        for m in v.chunks(2 * LTS_N).take(self.n_main) {
            let st = m[2 * (LTS_N - 1) + 1] > m[1];
            self.last_hits.push((if m[2] > 0 && m[4] > m[2] { (m[4] - m[2]) as f64 } else { -1.0 }, st));
            if m[0] == 0 {
                continue;
            }
            let mut prev = m[0];
            for p in 1..LTS_N {
                let t = m[2 * p];
                if t == 0 || t < prev {
                    continue;
                }
                self.sum[r][p] += (t - prev) as f64;
                prev = t;
            }
            let st = m[2 * (LTS_N - 1) + 1] > m[1];
            if st {
                self.staged[r] += 1;
            }
            if m[2] > 0 && m[4] > m[2] && m[6] > m[4] {
                let x = &mut self.split[r][st as usize];
                x[0] += 1.0;
                x[1] += (m[4] - m[2]) as f64;
                x[2] += (m[6] - m[4]) as f64;
            }
        }
        self.win[r] += 1;
        self.steps += 1;
        if self.steps % self.every == 0 {
            let line = |sum: &[f64; LTS_N], w: u64| -> String {
                let mut o = String::new();
                let mut tot = 0.0;
                for p in 1..LTS_N {
                    tot += sum[p];
                    let names = if crate::gg_cpu::pcie_num().is_some() { &LTS_NAMES_S } else { &LTS_NAMES };
                    o += &format!(" {} {:.2}", names[p], sum[p] / 1e6 / w as f64);
                }
                o + &format!(" | MoE total {:.2} ms/window", tot / 1e6 / w as f64)
            };
            let w: u64 = self.win.iter().sum();
            let mut all = [0f64; LTS_N];
            for rr in 0..9 {
                for p in 0..LTS_N {
                    all[p] += self.sum[rr][p];
                }
            }
            eprintln!("[layer ts] {w} windows (ms/window):{}", line(&all, w));
            for rr in 1..9 {
                if self.win[rr] > 0 {
                    eprintln!("[layer ts]   T{rr} (n={}, {:.1} staged layers/window):{}", self.win[rr],
                              self.staged[rr] as f64 / self.win[rr] as f64, line(&self.sum[rr], self.win[rr]));
                    eprintln!("[layer ts]     layer stack {:.2} ms/window (first MoE start .. last combine), of it between MoEs {:.2}",
                              self.body[rr][1] / 1e6 / self.win[rr] as f64, self.body[rr][0] / 1e6 / self.win[rr] as f64);
                    let pe = &self.per_exp[rr];
                    let f = |x: &[f64; 3]| if x[1] > 0.0 { (x[0] / x[1] / 1e3, x[1] / x[2].max(1.0)) } else { (0.0, 0.0) };
                    let (a, b) = (f(&pe[0]), f(&pe[1]));
                    eprintln!("[layer ts]     resident-expert stage per distinct hit expert, unstaged / staged: {:.2} / {:.2} µs \
                               ({:.1} / {:.1} hit experts per layer)", a.0, b.0, a.1, b.1);
                    let sp = &self.split[rr];
                    let per = |x: &[f64; 3], i: usize| if x[0] > 0.0 { x[i] / x[0] / 1e3 } else { 0.0 };
                    eprintln!("[layer ts]     per layer, unstaged / staged: VRAM hits {:.1} / {:.1} µs, shared {:.1} / {:.1} µs",
                              per(&sp[0], 1), per(&sp[1], 1), per(&sp[0], 2), per(&sp[1], 2));
                }
            }
            if self.cnt_lw > 0.0 {
                let c = self.cnt.map(|x| x / self.cnt_lw);
                eprintln!("[layer ts]   per layer-window (multi-row windows): CPU experts {:.2} ({:.2} entries), VRAM hits {:.2} \
                           entries ({:.2} experts), PCIe {:.2} ({:.2} entries)", c[1], c[2], c[0], c[5], c[3], c[4]);
            }
            self.cnt = [0.0; 6];
            self.cnt_lw = 0.0;
            self.sum.iter_mut().for_each(|x| *x = [0.0; LTS_N]);
            self.win.iter_mut().for_each(|x| *x = 0);
            self.staged.iter_mut().for_each(|x| *x = 0);
            self.split.iter_mut().for_each(|x| *x = [[0.0; 3]; 2]);
            self.body.iter_mut().for_each(|x| *x = [0.0; 2]);
            self.per_exp.iter_mut().for_each(|x| *x = [[0.0; 3]; 2]);
        }
        Ok(())
    }
}

/// BESPOKE_MIX_TS=N (measurement, WORKPLAN A-S7): a sequential log of GPU timer stamps through a verify window's
/// whole layer stack (`Engine::mts`, multi-row windows), each named at the graph's capture; the time since the
/// previous stamp goes to the stamp's name, per window width — Strata's STRATA_VERIFY_PROFILE stages outside the MoE
/// (GDN[...] / QSA[...] mixer parts, hc0 / hc1, head). Reported every N windows.
pub(crate) struct MixTs {
    pub(crate) buf: CudaSlice<u64>,
    pub(crate) names: Vec<&'static str>,
    pub(crate) i: usize,
    every: u64,
    steps: u64,
    /// [rows] per name (ns summed), [rows] windows
    sum: Vec<Vec<f64>>,
    win: Vec<u64>,
}
pub(crate) const MTS_N: usize = 2048;

impl MixTs {
    fn collect(&mut self, s: &Arc<cudarc::driver::CudaStream>, rows: usize) -> Result<()> {
        let v = s.clone_dtoh(&self.buf)?;
        s.memset_zeros(&mut self.buf)?;
        let n = self.names.len().min(MTS_N);
        if n < 2 || v[0] == 0 {
            return Ok(());
        }
        let r = rows.min(8);
        let mut uniq: Vec<&'static str> = vec![];
        for &nm in &self.names[..n] {
            if !uniq.contains(&nm) {
                uniq.push(nm);
            }
        }
        for x in self.sum.iter_mut() {
            x.resize(uniq.len(), 0.0);
        }
        let mut prev = v[0];
        for i in 1..n {
            let t = v[2 * i];
            if t == 0 || t < prev {
                continue;
            }
            let k = uniq.iter().position(|&u| u == self.names[i]).unwrap();
            self.sum[r][k] += (t - prev) as f64;
            prev = t;
        }
        self.win[r] += 1;
        self.steps += 1;
        if self.steps % self.every == 0 {
            for rr in 1..9 {
                let w = self.win[rr];
                if w == 0 {
                    continue;
                }
                let tot: f64 = self.sum[rr].iter().sum();
                let parts: Vec<String> = uniq.iter().zip(&self.sum[rr]).map(|(nm, x)| format!("{nm} {:.3}", x / 1e6 / w as f64)).collect();
                eprintln!("[mix ts] T{rr} (n={w}): {} | total {:.2} ms/window", parts.join(", "), tot / 1e6 / w as f64);
            }
            self.sum.iter_mut().for_each(|x| x.iter_mut().for_each(|y| *y = 0.0));
            self.win.iter_mut().for_each(|x| *x = 0);
        }
        Ok(())
    }
}

/// A stamp at point `p` of layer `l` on stream `s` (BESPOKE_LAYER_TS).
fn lts_mark(ts: &mut Option<LayerTs>, k: &Kernels, ctr: &CudaSlice<i32>, s: &Arc<cudarc::driver::CudaStream>, l: usize, p: usize) -> Result<()> {
    if let Some(ts) = ts.as_mut() {
        let slot = (l * LTS_N + p) as i32;
        let mut b = s.launch_builder(&k.ts_mark);
        b.arg(&mut ts.buf).arg(&slot).arg(ctr);
        unsafe { b.launch(grid(1, 1, 0))? };
    }
    Ok(())
}

pub(crate) struct Kernels {
    gemv_rows: CudaFunction,
    gemv_q4: CudaFunction,
    exl3_gemv: CudaFunction,
    had128: CudaFunction,
    rmsnorm: CudaFunction,
    hc_mix: CudaFunction,
    hc_inject_norm: CudaFunction,
    pub(crate) add_bcast: CudaFunction,
    hc_down_inj: CudaFunction,
    pub(crate) ple_wait: CudaFunction,
    pub(crate) ts_mark: CudaFunction,
    hc_up_mix: CudaFunction,
    pub(crate) hc_down_inj_rows: CudaFunction,
    pub(crate) hc_up_mix_rows: CudaFunction,
    /// Decode gap D.2 (BESPOKE_HC_ROWS2=1; rejected, cuda LOG L-107: slower).
    pub(crate) hc_down_inj_rows2: CudaFunction,
    pub(crate) hc_up_mix_rows2: CudaFunction,
    hc_inject: CudaFunction,
    silu_div: CudaFunction,
    swiglu: CudaFunction,
    axpy_gated: CudaFunction,
    add: CudaFunction,
    conv4: CudaFunction,
    conv4_rows: CudaFunction,
    gdn_rows: CudaFunction,
    gdn_commit: CudaFunction,
    ple_conv_v: CudaFunction,
    ple_commit: CudaFunction,
    gdn: CudaFunction,
    attn_prep: CudaFunction,
    attn_decode: CudaFunction,
    qsa_index: CudaFunction,
    qsa_select: CudaFunction,
    route: CudaFunction,
    route_warp: CudaFunction,
    route_skip: CudaFunction,
    route_cut: CudaFunction,
    cpu_post: CudaFunction,
    cpu_gather: CudaFunction,
    cpu_post_rows: CudaFunction,
    cpu_gather_rows: CudaFunction,
    ple_gate: CudaFunction,
    ple_conv: CudaFunction,
    b_rot_in: CudaFunction,
    /// GEMV v11 path (default): rot_in_xb writes x in the mma fragment layout, batch_gemv11 reads it; T rows per call.
    v11: bool,
    rot_in_xb: CudaFunction,
    gemv11: CudaFunction,
    /// batch_gemv15 for the expert gate+up shape (L-110); gemv11 holds batch_gemv16 by default. Both bit-identical to v11.
    gemv_gu: CudaFunction,
    /// v11 GEMV with the output rotation fused (decode gap step 1).
    gemv11o: CudaFunction,
    moe_mid: CudaFunction,
    argmax_prob: CudaFunction,
    argmax_part: CudaFunction,
    argmax_final: CudaFunction,
    topk32_part: CudaFunction,
    topk32_merge: CudaFunction,
    pub(crate) draft_publish: CudaFunction,
    topk32: CudaFunction,
    b_gemv: CudaFunction,
    b_rot_out: CudaFunction,
    b_gemv_rows: CudaFunction,
    b_gemv_f: CudaFunction,
    /// Compile-time-T instantiations (index T - 1).
    b_gemv_rows_t: Vec<CudaFunction>,
    gemv_vt: CudaFunction,
    attn_partial_gqa: CudaFunction,
    attn_partial_gqa2: CudaFunction,
    attn_merge_ch: CudaFunction,
    swiglu_rows: CudaFunction,
    combine_rows2: CudaFunction,
    /// Compile-time-T instantiations for T = 2..8 (index T - 2).
    gemv_vt_t: Vec<CudaFunction>,
    moe_swiglu: CudaFunction,
    moe_combine: CudaFunction,
    moe_desc: CudaFunction,
    moe_desc_uniq: CudaFunction,
    p1_scatter: CudaFunction,
    rot_in_rows: CudaFunction,
    rot_out_rows: CudaFunction,
    swiglu_uniq: CudaFunction,
    combine_uniq: CudaFunction,
    gemv9_rows: Vec<CudaFunction>,
    moe_stage: CudaFunction,
    dma_post_rows: CudaFunction,
    dma_wait: CudaFunction,
    attn_partial: CudaFunction,
    attn_merge: CudaFunction,
    qsa_score: CudaFunction,
    /// Verify-row variants (L-083): one launch for all rows.
    attn_prep_r: CudaFunction,
    // KV streaming (Phase K)
    pub(crate) kv_resolve: CudaFunction,
    seq_sel: CudaFunction,
    pub(crate) kv_copy: CudaFunction,
    pub(crate) emb_gather: CudaFunction,
    pub(crate) hc_down_inj_v3: CudaFunction,
    pub(crate) hc_up_mix_v3: CudaFunction,
    pub(crate) w5_to_f16: CudaFunction,
    pub(crate) kv_copy_q8: CudaFunction,
    pub(crate) kv_deq_rows: CudaFunction,
    pub(crate) kv_reset: CudaFunction,
    pub(crate) kv_publish: CudaFunction,
    pub(crate) kv_publish_rec: CudaFunction,
    qsa_score_r: CudaFunction,
    qsa_index2_r: CudaFunction,
    ab_spin: CudaFunction,
    topk32_part_rows: CudaFunction,
    topk32_merge_rows: CudaFunction,
    ple_gate_rows: CudaFunction,
    ple_conv_rows: CudaFunction,
    qsa_score_g: CudaFunction,
    qsa_select2_r: CudaFunction,
    attn_partial_gqa_r: CudaFunction,
    attn_partial_gqa3: CudaFunction,
    attn_partial_gqa3_r: CudaFunction,
    attn_merge_r: CudaFunction,
}

pub(crate) struct LayerState {
    // GDN
    pub(crate) conv: Option<CudaSlice<f32>>,
    pub(crate) s: Option<CudaSlice<f32>>,
    // attention
    pub(crate) kcache: Option<CudaSlice<f16>>,
    pub(crate) vcache: Option<CudaSlice<f16>>,
    pub(crate) raw_keys: Option<CudaSlice<f32>>,
    pub(crate) block_keys: Option<CudaSlice<f32>>,
    /// KV streaming (Phase K): kcache / vcache are then the VRAM page pool, the authoritative copy is on the host.
    pub(crate) kvs: Option<KvStream>,
}

/// Cells per KV streaming page: one indexer block (Phase K; the config's indexer_compress_ratio must match).
pub(crate) const KVP: usize = 4;
/// Ints of the device control block at the head of a streamed layer's map (kernels/flashnext.cu KV_CTL).
pub(crate) const KV_CTL: usize = 32;

/// q8 KV (WORKPLAN Q.2): a prefill staging copy's VRAM records of K and V (cell c at (c - from) * rec), None for fp16.
pub(crate) type KvRecs = Option<(CudaSlice<u8>, CudaSlice<u8>)>;

/// qsa_score_g grid: 4 CTAs of 8 warps per SM on the 3090 (82 SMs), striding over the live blocks.
const QSA_G_CTAS: usize = 328;

/// KV streaming state of one attention layer (Phase K, Strata's method; kernels/flashnext.cu "KV streaming"): the
/// authoritative K / V in pinned, device-mapped host memory (identity layout [cell][kv head][hd] f16, `cells`
/// positions); the layer's kcache / vcache hold `n_slots` pages of KVP cells; `map` = [ctl][page table][slot block]
/// [stamp][ref][miss block][miss slot] (i32).
pub(crate) struct KvStream {
    pub(crate) host_k: *mut u8,
    pub(crate) host_v: *mut u8,
    pub(crate) dev_k: u64,
    pub(crate) dev_v: u64,
    /// Indexer raw keys (f32 [cell][ihd]) in pinned, device-mapped RAM too (K.4): written every token, read only when
    /// a block completes; they took 512 B / cell / layer of VRAM (3.3 GiB at 512k).
    pub(crate) host_raw: *mut u8,
    pub(crate) dev_raw: u64,
    pub(crate) cells: usize,
    /// Cells of the host copy page-locked so far (pinned on demand as the context grows, `kv_host_ensure`): the rest
    /// of the reservation holds no physical memory, so a 512k context costs no RAM until it is used.
    pub(crate) reg_cells: usize,
    /// Registered ranges (pointer) to unregister on drop; empty when the copy was pinned whole (fallback).
    pub(crate) regs: Vec<*mut u8>,
    /// Bytes per cell of the K (= V) and raw-key arrays, and the reservation sizes.
    pub(crate) kv_cell: usize,
    pub(crate) raw_cell: usize,
    pub(crate) map: CudaSlice<i32>,
    pub(crate) n_blocks: usize,
    pub(crate) n_slots: usize,
    /// Prefill (host-side): bytes staged in from the host copy, bytes published back, passes.
    pub(crate) pf_in: u64,
    pub(crate) pf_out: u64,
    pub(crate) pf_passes: u64,
}

impl Drop for KvStream {
    fn drop(&mut self) {
        unsafe {
            for &p in &self.regs {
                cudarc::driver::sys::cuMemHostUnregister(p as *mut _);
            }
            for (p, per) in [(self.host_k, self.kv_cell), (self.host_v, self.kv_cell), (self.host_raw, self.raw_cell)] {
                std::alloc::dealloc(p, kv_layout(self.cells * per));
            }
        }
    }
}

/// RoPE scaling constants for the kernels' `g_rope` (Strata's --rope-scaling / --rope-scale / --yarn-* knobs, ggml
/// rope_yarn): BESPOKE_ROPE_SCALING=yarn|none, BESPOKE_ROPE_SCALE (factor, default 2), BESPOKE_YARN_ORIG_CTX (default
/// 262,144, the model's native context), BESPOKE_YARN_EXT_FACTOR (default 1), BESPOKE_YARN_ATTN_FACTOR (1),
/// BESPOKE_YARN_BETA_FAST / _SLOW (32 / 1). Layout of `struct RopeYarn`: i32 on, then six f32.
pub(crate) fn rope_yarn_bytes() -> Result<Vec<u8>> {
    let f = |k: &str, d: f32| -> Result<f32> {
        match std::env::var(k) {
            Ok(v) => v.parse::<f32>().map_err(|_| anyhow!("{k}={v}: not a number")),
            Err(_) => Ok(d),
        }
    };
    let on = match std::env::var("BESPOKE_ROPE_SCALING").as_deref() {
        Ok("yarn") => true,
        Ok("none") | Err(_) => false,
        Ok(v) => anyhow::bail!("BESPOKE_ROPE_SCALING={v}: yarn or none"),
    };
    let factor = f("BESPOKE_ROPE_SCALE", 2.0)?;
    let (ext, attn, bf, bs, orig) = (f("BESPOKE_YARN_EXT_FACTOR", 1.0)?, f("BESPOKE_YARN_ATTN_FACTOR", 1.0)?,
        f("BESPOKE_YARN_BETA_FAST", 32.0)?, f("BESPOKE_YARN_BETA_SLOW", 1.0)?, f("BESPOKE_YARN_ORIG_CTX", 262144.0)?);
    if on {
        ensure!(factor.is_finite() && factor >= 1.0 && ext >= 0.0 && attn > 0.0 && bf > 0.0 && bs > 0.0 && orig >= 1.0,
            "invalid YaRN knobs (factor >= 1, ext >= 0, attn > 0, betas > 0, orig ctx >= 1)");
    }
    let mut b = Vec::with_capacity(28);
    b.extend((on as i32).to_le_bytes());
    for x in [1.0 / factor, ext, attn, bf, bs, orig] {
        b.extend(x.to_le_bytes());
    }
    Ok(b)
}

/// Write the RoPE scaling constants into a loaded kernel module (before any graph is captured).
pub(crate) fn rope_yarn_set(m: &Arc<cudarc::driver::CudaModule>, s: &Arc<cudarc::driver::CudaStream>) -> Result<()> {
    let b = rope_yarn_bytes()?;
    let mut g = m.get_global("g_rope", s)?;
    ensure!(g.len() == b.len(), "g_rope is {} bytes, expected {}", g.len(), b.len());
    s.memcpy_htod(&b, &mut g)?;
    s.synchronize()?;
    Ok(())
}

/// BESPOKE_ROUTER_DUMP=<file> (WORKPLAN Q2 gate): per GGUF-path MoE call, the router input rows and our router logits,
/// appended as records [u32 layer, u32 rows, u32 hidden, u32 experts, f32 x[rows][hidden], f32 logits[rows][experts]];
/// tools/router_check.py recomputes the router in f64 from the file's weights and compares the top-k sets. Stops after
/// BESPOKE_ROUTER_DUMP_MAX rows (default 50,000 layer-rows).
fn router_dump(s: &Arc<cudarc::driver::CudaStream>, l: usize, x: &CudaSlice<f32>, logits: &CudaSlice<f32>, t: usize) -> Result<()> {
    use std::io::Write;
    use std::sync::atomic::{AtomicUsize, Ordering};
    static PATH: std::sync::OnceLock<Option<(String, usize)>> = std::sync::OnceLock::new();
    static ROWS: AtomicUsize = AtomicUsize::new(0);
    let Some((path, max)) = PATH.get_or_init(|| {
        std::env::var("BESPOKE_ROUTER_DUMP").ok().map(|p| (p, std::env::var("BESPOKE_ROUTER_DUMP_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(50_000)))
    }) else { return Ok(()) };
    if ROWS.fetch_add(t, Ordering::Relaxed) >= *max {
        return Ok(());
    }
    let (xv, lv): (Vec<f32>, Vec<f32>) = (s.clone_dtoh(x)?, s.clone_dtoh(logits)?);
    let (h, e) = (xv.len() / t, lv.len() / t);
    let mut f = std::io::BufWriter::new(std::fs::OpenOptions::new().create(true).append(true).open(path)?);
    for v in [l, t, h, e] {
        f.write_all(&(v as u32).to_le_bytes())?;
    }
    for v in xv.iter().take(t * h).chain(lv.iter().take(t * e)) {
        f.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

/// The HC down + inject kernels' packed weight type (kernels/flashnext.cu hc_wt): down's type, inject's type + 1 above.
fn hc_wtype(wd: &Dense, wi: Option<&Dense>) -> i32 {
    wd.wtype | wi.map_or(0, |wi| (wi.wtype + 1) << 8)
}

/// Dense 2-D weights packed as wtype 5 (D.S.W0c / W0d): every consumer reads them through load_w8 (decode) or the
/// prefill GEMMs' f16 scratch (dense_rows / hc_upmix).
fn pack13_name(name: &str) -> bool {
    name.contains("hyper_connection")
        || name.ends_with(".mlp.gate.weight")
        || name.ends_with(".ple.key_proj.weight")
        || name.ends_with(".ple.value_proj.weight")
        || name.ends_with(".in_proj_a.weight")
        || name.ends_with(".in_proj_b.weight")
        || name.ends_with(".shared_expert_gate.weight")
}

/// f16 / bf16 (wtype 0 / 1) weights of bf16 values -> wtype 5 planes (S, L, H, B; docs/quant-study/03); None when a
/// value is not exactly bf16, a 32-group spans more than 30 exponents or in % 32 != 0 (the tensor then stays as is).
fn pack13(src: &[u16], wtype: i32, out: usize, inp: usize) -> Option<Vec<u16>> {
    let n = out * inp;
    if inp % 32 != 0 || n == 0 {
        return None;
    }
    let mut b = vec![0u8; n * 53 / 32 + 1];
    let (sp, lp, hp, bp) = (0, n, n + n / 2, n + n / 2 + n / 8);
    for g in 0..n / 32 {
        let mut bf = [0u16; 32];
        for k in 0..32 {
            let x = src[g * 32 + k];
            let u = if wtype == 1 {
                x
            } else {
                let v = half::f16::from_bits(x).to_f32();
                let u = (v.to_bits() >> 16) as u16;
                if half::bf16::from_bits(u).to_f32().to_bits() != v.to_bits() {
                    return None;
                }
                u
            };
            // NaN / inf would not round-trip through the offset scheme.
            if (u >> 7) & 0xff == 0xff {
                return None;
            }
            bf[k] = u;
        }
        let nz = |u: u16| u & 0x7fff != 0;
        let (lo, hi) = bf.iter().filter(|&&u| nz(u)).map(|&u| ((u >> 7) & 0xff) as u32).fold((255u32, 0u32), |(l, h), e| (l.min(e), h.max(e)));
        let base = if lo == 255 { 0 } else { lo };
        if lo != 255 && hi - base > 30 {
            return None;
        }
        // A bf16 subnormal has exponent 0: offset from base 0 is fine; the decode rebuilds the same bits.
        b[bp + g] = base as u8;
        for k in 0..32 {
            let (i, u) = (g * 32 + k, bf[k]);
            let off = if nz(u) { ((u >> 7) & 0xff) as u32 - base } else { 31 };
            b[sp + i] = (((u >> 8) & 0x80) | (u & 0x7f)) as u8;
            b[lp + i / 2] |= ((off & 15) as u8) << (4 * (i & 1));
            b[hp + i / 8] |= (((off >> 4) & 1) as u8) << (i & 7);
        }
    }
    // Self-check: decode every value back (same rule as load_w8) and compare with the source's f32 bits.
    for i in 0..n {
        let (sm, base) = (b[sp + i] as u32, b[bp + i / 32] as u32);
        let off = ((b[lp + i / 2] as u32 >> (4 * (i & 1))) & 15) | (((b[hp + i / 8] as u32 >> (i & 7)) & 1) << 4);
        let bits = ((sm & 0x80) << 8) | if off == 31 { 0 } else { ((base + off) << 7) | (sm & 0x7f) };
        let want = if wtype == 1 { half::bf16::from_bits(src[i]).to_f32() } else { half::f16::from_bits(src[i]).to_f32() };
        if f32::from_bits(bits << 16).to_bits() != want.to_bits() {
            return None;
        }
    }
    Some(b.chunks(2).map(|c| u16::from_le_bytes([c[0], *c.get(1).unwrap_or(&0)])).collect())
}

/// q8 KV cache (WORKPLAN Q.2, Strata's kv_q8 format): default on; BESPOKE_KV_Q8=0: fp16 K / V.
pub(crate) fn kv_q8() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("BESPOKE_KV_Q8").as_deref() != Ok("0"))
}

/// SD4 (cuda L-194): a streamed layer's VRAM page pool holds the q8 records instead of fp16 x' (default with the q8 KV;
/// BESPOKE_KV_VRAM_Q8=0: fp16 pages): ~52 % of the bytes (+185 expert slots), attention reads the same values.
pub(crate) fn kv_vram8() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| kv_q8() && std::env::var("BESPOKE_KV_VRAM_Q8").as_deref() != Ok("0"))
}

/// Write g_kvv8 (the page pool's format) into the decode module.
pub(crate) fn kvv8_set(m: &Arc<cudarc::driver::CudaModule>, s: &Arc<cudarc::driver::CudaStream>, on: bool) -> Result<()> {
    let b = (on as i32).to_le_bytes();
    let mut g = m.get_global("g_kvv8", s)?;
    ensure!(g.len() == 4, "g_kvv8 is {} bytes", g.len());
    s.memcpy_htod(&b, &mut g)?;
    s.synchronize()?;
    Ok(())
}

/// Bytes of one cell's q8 record of K (= V): nkv * hd codes + nkv * hd / 64 fp16 scales.
pub(crate) fn kvq_rec(cfg: &Config) -> usize {
    let kvp = cfg.num_key_value_heads * cfg.head_dim;
    kvp + kvp / 64 * 2
}

/// D.S.W13 A7 / neon #2.1b: store QSA block keys in fp16 (default on since L-237; BESPOKE_QSA_F16=0: f32): halves
/// block_keys VRAM (~192 MiB freed at 256k = ~92 extra elastic expert slots) and halves qsa_score_* DRAM bandwidth.
pub(crate) fn qsa_f16() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("BESPOKE_QSA_F16").as_deref() != Ok("0"))
}

/// Number of `f32` words needed to hold `cap / ratio * ihd` block-key elements (2 bytes each when `qsa_f16()`, else 4).
pub(crate) fn bk_words(cap: usize, ratio: usize, ihd: usize) -> usize {
    let n = cap / ratio * ihd;
    if qsa_f16() { n.div_ceil(2) + 1 } else { n + 1 }
}

/// Write the q8-KV switch (`g_kvq8`) and the fp16 block-key switch (`g_qsaf16`) into a loaded kernel module (before
/// any graph is captured).
pub(crate) fn kvq8_set(m: &Arc<cudarc::driver::CudaModule>, s: &Arc<cudarc::driver::CudaStream>) -> Result<()> {
    let b = (kv_q8() as i32).to_le_bytes();
    let mut g = m.get_global("g_kvq8", s)?;
    ensure!(g.len() == 4, "g_kvq8 is {} bytes", g.len());
    s.memcpy_htod(&b, &mut g)?;
    let f = (qsa_f16() as i32).to_le_bytes();
    let mut g = m.get_global("g_qsaf16", s)?;
    s.memcpy_htod(&f, &mut g)?;
    s.synchronize()?;
    Ok(())
}

/// KV host copies are page-locked in chunks registered separately (`KvStream::ensure_pinned`), every boundary at a
/// multiple of 65,536 cells, i.e. a multiple of 32 MiB of both the K / V (1 KiB / cell) and raw-key (512 B / cell)
/// arrays. One async copy may not span two registrations (CUDA_ERROR_INVALID_VALUE), so host-copy transfers are cut
/// at 32 MiB multiples of their offset in the array: (offset into the piece, length) of `[off, off + n)`.
pub(crate) const KV_PIN_SPLIT: usize = 32 << 20;
pub(crate) fn pin_split(off: usize, n: usize) -> Vec<(usize, usize)> {
    pin_split_at(off, n, KV_PIN_SPLIT)
}
/// As `pin_split` with cuts at multiples of `chunk` (q8 records: 65,536 cells x 528 B = 33 MiB; any array: 1 MiB).
pub(crate) fn pin_split_at(off: usize, n: usize, chunk: usize) -> Vec<(usize, usize)> {
    let mut v = vec![];
    let mut a = off;
    while a < off + n {
        let b = ((a / chunk + 1) * chunk).min(off + n);
        v.push((a - off, b - a));
        a = b;
    }
    v
}

fn kv_layout(bytes: usize) -> std::alloc::Layout {
    std::alloc::Layout::from_size_align(bytes.max(1), 2 << 20).unwrap()
}

/// Reserve (not touch) host memory for a KV host copy: a large allocation maps fresh anonymous pages, which hold no
/// physical memory until written or page-locked.
fn kv_reserve(bytes: usize) -> Result<*mut u8> {
    let p = unsafe { std::alloc::alloc(kv_layout(bytes)) };
    ensure!(!p.is_null(), "KV host copy: cannot reserve {} MiB", bytes >> 20);
    Ok(p)
}

/// Page-lock and device-map `len` bytes at `p`; returns the device pointer.
fn kv_register(p: *mut u8, len: usize) -> Result<u64> {
    use cudarc::driver::sys;
    let r = unsafe { sys::cuMemHostRegister_v2(p as *mut _, len, sys::CU_MEMHOSTREGISTER_DEVICEMAP | sys::CU_MEMHOSTREGISTER_PORTABLE) };
    ensure!(r == sys::CUresult::CUDA_SUCCESS, "KV host copy: cuMemHostRegister ({} MiB) {r:?}", len >> 20);
    let mut d: sys::CUdeviceptr = 0;
    let r = unsafe { sys::cuMemHostGetDevicePointer_v2(&mut d, p as *mut _, 0) };
    ensure!(r == sys::CUresult::CUDA_SUCCESS, "KV host copy: cuMemHostGetDevicePointer {r:?}");
    Ok(d)
}

impl KvStream {
    /// A host copy of `cells` cells: reserved whole, page-locked for the first `first` cells. On-demand pinning needs
    /// the device address of registered memory to equal its host address (UVA, the usual Linux case), so one
    /// contiguous range keeps working as later chunks are registered; otherwise the whole copy is pinned now.
    fn reserve(cells: usize, first: usize, kv_cell: usize, raw_cell: usize, map: CudaSlice<i32>, n_blocks: usize, n_slots: usize) -> Result<KvStream> {
        let (host_k, host_v, host_raw) = (kv_reserve(cells * kv_cell)?, kv_reserve(cells * kv_cell)?, kv_reserve(cells * raw_cell)?);
        let mut kv = KvStream {
            host_k, host_v, host_raw, dev_k: 0, dev_v: 0, dev_raw: 0, cells, reg_cells: 0, regs: vec![], kv_cell, raw_cell,
            map, n_blocks, n_slots, pf_in: 0, pf_out: 0, pf_passes: 0,
        };
        let on_demand = std::env::var("BESPOKE_KV_PIN_ALL").is_err();
        let first = first.div_ceil(65536) * 65536;
        let d = kv_register(host_k, first.min(cells) * kv_cell)?;
        kv.regs.push(host_k);
        if on_demand && d == host_k as u64 {
            kv.dev_k = d;
            kv.dev_v = kv_register(host_v, first.min(cells) * kv_cell)?;
            kv.regs.push(host_v);
            kv.dev_raw = kv_register(host_raw, first.min(cells) * raw_cell)?;
            kv.regs.push(host_raw);
            ensure!(kv.dev_v == host_v as u64 && kv.dev_raw == host_raw as u64, "KV host copy: device addresses differ");
            kv.reg_cells = first.min(cells);
        } else {
            unsafe { cudarc::driver::sys::cuMemHostUnregister(host_k as *mut _) };
            kv.regs.clear();
            kv.dev_k = kv_register(host_k, cells * kv_cell)?;
            kv.dev_v = kv_register(host_v, cells * kv_cell)?;
            kv.dev_raw = kv_register(host_raw, cells * raw_cell)?;
            kv.regs = vec![host_k, host_v, host_raw];
            kv.reg_cells = cells;
        }
        Ok(kv)
    }

    /// Page-lock the host copy up to `need` cells (chunks of at least 64k cells, doubling; whole pages).
    fn ensure_pinned(&mut self, need: usize) -> Result<()> {
        if need <= self.reg_cells {
            return Ok(());
        }
        let to = need.max(self.reg_cells * 2).div_ceil(65536).saturating_mul(65536).min(self.cells);
        let from = self.reg_cells;
        let t0 = std::time::Instant::now();
        for (base, per) in [(self.host_k, self.kv_cell), (self.host_v, self.kv_cell), (self.host_raw, self.raw_cell)] {
            let p = unsafe { base.add(from * per) };
            let d = kv_register(p, (to - from) * per)?;
            ensure!(d == p as u64, "KV host copy: device address differs for a later chunk");
            self.regs.push(p);
        }
        self.reg_cells = to;
        if std::env::var("BESPOKE_KV_STATS").is_ok() {
            eprintln!("[kv] host copy pinned {from} -> {to} cells (+{:.0} MiB for this layer) in {:.0} ms",
                ((to - from) * (2 * self.kv_cell + self.raw_cell)) as f64 / 1048576.0, t0.elapsed().as_secs_f64() * 1e3);
        }
        Ok(())
    }
}

/// MTP layer on (BESPOKE_MTP=1 and the checkpoint has one): it becomes layer index `num_hidden_layers`.
pub fn mtp_enabled(ck: &Checkpoint, cfg: &Config) -> bool {
    std::env::var("BESPOKE_MTP").is_ok_and(|v| v == "1") && ck.contains("mtp.fc_hidden.trellis") && cfg.num_hidden_layers > 0
}

/// Layers with weights in the engine: the main stack, plus the MTP layer when enabled.
pub fn n_layers_x(ck: &Checkpoint, cfg: &Config) -> usize {
    cfg.num_hidden_layers + mtp_enabled(ck, cfg) as usize
}

/// Tensor prefix of layer `l` (the MTP layer is `mtp.layers.0`).
pub fn layer_name(cfg: &Config, l: usize) -> String {
    if l < cfg.num_hidden_layers { format!("{P}.layers.{l}") } else { "mtp.layers.0".to_string() }
}

/// Whether layer `l` is full attention (the MTP layer is).
pub fn is_attn(cfg: &Config, l: usize) -> bool {
    l >= cfg.num_hidden_layers || cfg.layer_types[l] == "full_attention"
}

/// Debug: only the first `BESPOKE_LAYERS` layers (decode and prefill alike), for bisecting a mismatch.
pub(crate) fn debug_layers(n: usize) -> usize {
    std::env::var("BESPOKE_LAYERS").ok().and_then(|v| v.parse().ok()).map_or(n, |m: usize| m.min(n))
}

pub struct Engine<'a> {
    pub(crate) prefill_k: Option<crate::prefill::PrefillKernels>,
    /// prefill_at: positions whose logits are wanted, and the current pass's offset.
    pub(crate) pf_want: Option<Vec<usize>>,
    pub(crate) pf_off: usize,
    /// G.S3 P1: this layer's GGUF dense weights dequantized to f16 once for all of a prefill pass's micro-batches
    /// (cleared at each layer of the pass; bytes held in .1).
    pub(crate) pf_wcache: std::cell::RefCell<(HashMap<String, CudaSlice<u16>>, usize)>,
    /// SD6: prefill's f16 copies of packed / HC weights for the layer (prefill.rs w16)
    pub(crate) pf_w16: std::cell::RefCell<(HashMap<String, std::rc::Rc<Dense>>, usize)>,
    /// prefill MoE: the shared expert's gate computed with the router (prefill.rs moe_rows_gg / shared_rows)
    pub(crate) pf_gl: std::cell::RefCell<Option<CudaSlice<f32>>>,
    /// SD3a: within one prefill micro-batch, f16 / bf16 copies of f32 activations their producer wrote:
    /// (f32 buffer address, its length, kind: 0 f16, 1 bf16, 2 f16 in the reader's input permutation, the copy). Off
    /// outside the micro-batch loop (`pf_x16_on`).
    pub(crate) pf_x16: std::cell::RefCell<Vec<(u64, usize, u8, CudaSlice<u16>)>>,
    pub(crate) pf_x16_on: std::cell::Cell<bool>,
    /// C1 / L-210: the pass's QSA block-score scratch, allocated once at the pass's deepest size (prefill.rs attn_rows)
    pub(crate) pf_qsa: std::cell::RefCell<Option<CudaSlice<f32>>>,
    /// L-211: this prefill pass stages KV records only (no f16 copy; the int8 sparse attention reads the records)
    pub(crate) pf_rec_only: std::cell::Cell<bool>,
    pub(crate) gpu: &'a Gpu,
    /// Copy stream for staging misses (overlaps the main stream's compute of ready experts).
    pub(crate) copy: Arc<cudarc::driver::CudaStream>,
    /// Strata's shared-expert fork (verify.cpp sh_fork): the decode MoE's shared expert on its own stream, joined before
    /// the combine. `st_over` redirects the GGUF GEMV helpers to it while the branch is recorded.
    pub(crate) sh_stream: Arc<cudarc::driver::CudaStream>,
    /// the QSA indexer's branch (BESPOKE_QSA_BRANCH)
    pub(crate) mix_stream: Arc<cudarc::driver::CudaStream>,
    pub(crate) st_over: std::cell::RefCell<Option<Arc<cudarc::driver::CudaStream>>>,
    /// Pinned uploads for the prefill MoE's per-chunk tables (no stream sync per upload; upload.rs).
    pub(crate) pf_up: std::cell::RefCell<crate::upload::HtodRing>,
    /// BESPOKE_GQ_MAPPED: the copy stream's last staging copy, joined once before the step ends (not per layer).
    pub(crate) copy_tail: std::cell::RefCell<Option<cudarc::driver::CudaEvent>>,
    pub(crate) store: &'a ExpertStore,
    pub(crate) _module: Arc<CudaModule>,
    pub(crate) k: Kernels,
    pub(crate) ck: &'a Checkpoint,
    pub cfg: Config,
    pub ngram: NgramTable,
    pub(crate) dense: HashMap<String, Dense>,
    pub(crate) exl3: HashMap<String, Exl3Dev>,
    /// Device copy of every dense EXL3 descriptor, and each tensor's index in it.
    pub(crate) exl3_desc: CudaSlice<u8>,
    /// D.S.W11 G2: [in_proj_qkv, in_proj_z] descriptor pairs per GDN layer.
    pub(crate) qz_desc: HashMap<usize, CudaSlice<u8>>,
    pub(crate) exl3_idx: HashMap<String, usize>,
    /// Per-layer MoE descriptor tables, built on the device each token.
    pub(crate) moe_dev: CudaSlice<u8>,
    /// Device copies: store descriptors [L*E*3], their store-relative range offsets [L*E], shared-expert descriptors
    /// [L*3], the residency table [L*E] (slot or -1) and its host mirror (pinned), routing records [L*nr].
    pub(crate) sdesc_dev: CudaSlice<u8>,
    pub(crate) range_dev: CudaSlice<u64>,
    pub(crate) shared_dev: CudaSlice<u8>,
    pub(crate) resid_dev: CudaSlice<i32>,
    pub(crate) resid_host: Vec<i32>,
    pub(crate) route_idx: CudaSlice<i32>,
    /// BESPOKE_LAYER_TS[=N] (measurement): per MoE layer, GPU timer marks at the router and after the combine (with the
    /// staging counter) → span distributions per (rows, staged) without a profiler, reported every N verify steps.
    pub(crate) layer_ts: Option<LayerTs>,
    /// BESPOKE_MIX_TS[=N]: see `MixTs`
    pub(crate) mix_ts: Option<MixTs>,
    /// BESPOKE_CPU_EARLY_CHECK=1 (debug): [plan mismatches, layers checked] of the doorbell posts' CPU plans against
    /// gq_uplan2's, reported every verify step's cache collect when non-zero.
    pub(crate) early_check: Option<CudaSlice<u32>>,
    /// Multi-row steps: every row's routing / staging record per layer ([nl][8 * nr]); `route_rows` rows valid.
    pub(crate) route_all: CudaSlice<i32>,
    pub(crate) rec_all: CudaSlice<i32>,
    pub(crate) route_rows: usize,
    /// BESPOKE_ROUTE_TRACE=<file>: routing trace (WORKPLAN 2.2). Records: u8 kind (0 = a decoded / verified row: every
    /// main layer's experts; 1 = a draft: the MTP layer's experts; 2 = a prefill pass: one layer's per-expert row
    /// counts), u8 layer count or layer, u16 entry count, then u16 entries (kind 2: u32 counts).
    pub(crate) route_trace: Option<std::io::BufWriter<std::fs::File>>,
    /// BESPOKE_STAGE_STATS[=N] (N.5a, W13 A5): per-round cache counters [hits, misses, staged, adm d2d, adm h2d, rows,
    /// rounds], reported as means every N rounds (default 64) and at every prefill (partial window), with the window's
    /// wall time per round.
    pub(crate) stage_stats: Option<([u64; 7], u64, std::time::Instant)>,
    /// BESPOKE_STATS=1: calibration statistics from prefill (WORKPLAN 3.4): per (layer, expert) sums of squares of the
    /// gate/up input features [L][E][H], of the down input features [L][E][I], and routed row counts [L][E].
    pub stats: Option<(CudaSlice<f32>, CudaSlice<f32>, Vec<u64>)>,
    /// BESPOKE_HESS=1 (with stats): pooled per-layer Hessians: gate/up input X^T X [L][H][H] over the layer's MoE input
    /// rows (each token once), down input [L][I][I] over routed SwiGLU rows, and token rows per layer (cuda LOG L-047).
    pub hess: Option<(CudaSlice<f32>, CudaSlice<f32>, Vec<u64>)>,
    /// BESPOKE_CPU_TIER=<dir of L*.q4l>: non-resident experts listed there are computed on the CPU in single-row
    /// decode (WORKPLAN 3.6b, cuda LOG L-046). BESPOKE_CPU_THREADS (default 6).
    pub(crate) cpu_tier: Option<crate::cpu_tier::CpuTier>,
    /// BESPOKE_STAGE_DMA=1 (Phase V.2): verify-window misses staged by DMA from a host thread instead of `moe_stage`.
    pub(crate) dma: Option<crate::dma_pump::DmaPump>,
    /// Prefetch study (BESPOKE_PREFETCH_EVAL=1): layer l+1's experts predicted from layer l's MoE input, and the
    /// running (predicted ∩ actual, actual, predicted ∩ actual misses, actual misses) counts.
    pub(crate) pred_idx: CudaSlice<i32>,
    pred_w: CudaSlice<f32>,
    pub pred_stats: [u64; 4],
    /// Routing history (last 4 tokens per main layer) and (Σ union size over 5 consecutive tokens, windows).
    route_hist: std::collections::VecDeque<Vec<i32>>,
    pub union_stats: [u64; 2],
    pub(crate) route_w: CudaSlice<f32>,
    /// Staging for misses: slots in VRAM, a per-token counter, and per-(layer, rank) records (slot / -1 / -2).
    pub(crate) stage: CudaSlice<u8>,
    /// Staging index -> device address (D.S.W10 M4), read by the descriptor builders and moe_stage.
    pub(crate) stage_tab_dev: CudaSlice<u64>,
    /// BESPOKE_NO_REUSE=1: the expert cache at the first reset; every later reset restores it (CacheSnap).
    pub(crate) cache_snap: Option<CacheSnap>,
    /// BESPOKE_NO_REUSE=1: the elastic pool's fixed size per prompt length (slots)
    pub(crate) elastic_fix: HashMap<usize, usize>,
    pub(crate) n_stage: usize,
    pub(crate) stage_ctr: CudaSlice<i32>,
    pub(crate) stage_rec: CudaSlice<i32>,
    pub(crate) range_len_dev: CudaSlice<u64>,
    pub(crate) cache: ExpertCache,
    /// Per-token scalars read by kernels [pos, n_vis, n_sel, n_blocks, n_chunks, ..] (device), and pinned staging for
    /// them, the embedding row (4 streams) and the n-gram rows: inputs of a captured step come from fixed addresses.
    pub(crate) prm_dev: CudaSlice<i32>,
    prm_host: *mut i32,
    /// KV streaming (Phase K) prefill timers when BESPOKE_KV_STATS is set: (start, end, kind 0 = stage-in, 1 = publish).
    pub(crate) kv_tm: Vec<(cudarc::driver::CudaEvent, cudarc::driver::CudaEvent, u8)>,
    /// Arrival counters of batch_gemv11o (256 descriptors x 2,048 output chunks; each launch leaves them zero).
    gemv_cnt: CudaSlice<i32>,
    /// KV streaming report state: device counters at the last report, per streamed layer, and prefill ms so far.
    pub(crate) kv_last: Vec<[u64; 8]>,
    /// KV streaming, prefill (Phase K): the live staging copy (layer, cells written into it, capacity, first cell held,
    /// K, V; device pointers are offset so cell c sits at c * kvp whatever the first cell) and the
    /// running pass's end cell (sizes the copy for the whole pass, so a layer's prefix is staged in once per pass).
    pub(crate) kv_pf: Option<(usize, usize, usize, usize, CudaSlice<f16>, CudaSlice<f16>, KvRecs)>,
    pub(crate) kv_pf_end: usize,
    /// KV streaming prefetch (K.2b, Strata's kv_prefetch_after): the next attention layer's staging copy being filled
    /// on the copy stream (layer, p0, capacity, K, V, ready event).
    pub(crate) kv_pre: Option<(usize, usize, usize, CudaSlice<f16>, CudaSlice<f16>, KvRecs, cudarc::driver::CudaEvent)>,
    emb_host: *mut f32,
    emb_dev: CudaSlice<f32>,
    ng_host: *mut f32,
    ng_dev: CudaSlice<f32>,
    logits_dev: CudaSlice<f32>,
    /// The last decode step's final 4-stream hidden state (input of the MTP layer).
    pub(crate) last_hs: CudaSlice<f32>,
    /// Host copy of the dense EXL3 descriptors (multi-row calls replicate them per row).
    exl3_desc_host: Vec<Desc>,
    exl3_rep: CudaSlice<u8>,
    /// step_multi2 staging (pinned host + device, 8 rows): embeddings, n-gram rows, per-row scalars; outputs.
    pub(crate) emb_m_host: *mut f32,
    pub(crate) ng_m_host: *mut f32,
    pub(crate) prm_m_host: *mut i32,
    /// Strata's PLE flag (BESPOKE_PLE_FLAG, default on with graphs): mapped host flag, its device address, the round number.
    pub(crate) ple_flag: *mut i32,
    pub(crate) ple_flag_dev: u64,
    pub(crate) ple_ctr: i32,
    pub(crate) ple_defer: bool,
    pub(crate) emb_m_dev: CudaSlice<f32>,
    pub(crate) ng_m_dev: CudaSlice<f32>,
    pub(crate) prm_m_dev: CudaSlice<i32>,
    pub(crate) logits_m_dev: CudaSlice<f32>,
    /// cuda L-185 (WORKPLAN P1a): the verify graph's top-32 candidates per row ([8][64] i32: ids, then value bits),
    /// written by the graph into mapped host memory (host pointer, device pointer); 0 until spec_buffers.
    pub(crate) cands_host: usize,
    pub(crate) cands_dev: u64,
    pub(crate) hs_m_dev: CudaSlice<f32>,
    pub(crate) graphs_m: HashMap<(usize, usize), cudarc::driver::CudaGraph>,
    /// Speculation rollback (state restore + GDN / PLE replay) per (rows, kept rows), captured (L-112).
    pub(crate) graphs_rb: HashMap<(usize, usize), cudarc::driver::CudaGraph>,
    /// A verify's expert-cache update waiting for `flush_cache` (routes, staged, rows, read start).
    #[allow(clippy::type_complexity)]
    pub(crate) cache_pending: Option<(Vec<Vec<i32>>, HashMap<(usize, usize), usize>, usize, std::time::Instant)>,
    /// Speculation rollback: recurrent state before the last step_multi2 (device copy), that step's per-row GDN
    /// inputs per layer ([qkv | z | a | b] at 8-row capacity) and PLE inputs (hidden rows), its start and length.
    pub(crate) spec_snap: Option<CudaSlice<f32>>,
    pub(crate) spec_gdn_in: HashMap<usize, CudaSlice<f32>>,
    pub(crate) spec_ple_hs: Option<CudaSlice<f32>>,
    pub(crate) spec_last: (usize, usize),
    /// Verify without state writes (D.S.W11 G1, BESPOKE_GDN_COMMIT=1): per-row terms recorded by the verify
    /// (layer-major at 8-row capacity: decay [nv], normalised keys [nk·dk], deltas [nv·dv], conv inputs [ch]; PLE inputs
    /// [8][hc·h]), the device tables of S / conv-state pointers per GDN layer, and the rows of a verify not yet
    /// committed (`gdn_settle` commits them all before anything else reads the state).
    pub(crate) g_terms: Option<[CudaSlice<f32>; 5]>,
    pub(crate) g_ptrs: Option<(CudaSlice<u64>, CudaSlice<u64>)>,
    pub(crate) gdn_pending: Option<usize>,
    /// Tokens of the last step_multi2 (MTP KV fill of the kept rows).
    pub(crate) spec_toks: Vec<u32>,
    /// Prefill pass boundary: the last row's hidden state and position, whose MTP KV waits for the next token.
    pub(crate) mtp_pend: Option<(CudaSlice<f32>, usize)>,
    /// Prefill expert pool: (base pointer, this layer's expert -> device address, copies-done event). A layer's
    /// non-resident experts are copied in while its mixers run (prefill_pass), the MoE then reads them in place.
    pub(crate) pf_pool: Option<(u64, HashMap<usize, usize>, cudarc::driver::CudaEvent)>,
    /// Captured decode steps: [dense attention, QSA attention].
    /// decode-step graphs: (dense, sparse) × in-run A/B arm (capture-time choices such as the miss split follow the arm)
    graphs: [Option<cudarc::driver::CudaGraph>; 16],
    /// MTP draft graphs per (attention bucket, pick mode): mode 0 both picks (old kernels), 1 argmax only, 2 top-32 only
    /// (BESPOKE_PICK2=1: two-phase pick kernels, only the one the caller reads).
    /// [bucket + 6 · in-run A/B arm]
    graphs_mtp: [Option<cudarc::driver::CudaGraph>; 64],
    pub(crate) mtp_mode: usize,
    /// The last sampled draft step's top-1 probability under the full softmax of the draft head (Strata's confidence
    /// measure), when computed (mode 3: BESPOKE_SPEC_CONF=full per arm, or BESPOKE_SPEC_CALIB set); None otherwise.
    pub draft_pfull: Option<f32>,
    /// Sampling candidates instead of full logits (BESPOKE_CANDS, N.3): step / step_multi2 put each row's top-32
    /// (id, logit) here and return empty logit rows.
    pub cands_mode: bool,
    pub last_cands: Vec<Vec<(u32, f32)>>,
    mtp_pick_i: CudaSlice<i32>,
    mtp_pick_f: CudaSlice<f32>,
    /// Pinned [pick id, pick prob bits]: both read with one sync per draft (D.S.W1 4a).
    pick_host: *mut u32,
    /// D.S.W0b: the embedding table in pinned, device-mapped host memory (device address, bf16 = 1 / f16 = 0); 0 when off
    /// (BESPOKE_EMB_GPU=0): the host converts and stages the row as before.
    pub(crate) emb_tab: u64,
    pub(crate) emb_bf16: i32,
    /// WORKPLAN Phase G (BESPOKE_GGUF): GGUF kernels, linears by HF name, embedding (type, row bytes; table in emb_tab),
    /// per-(layer, expert) store offsets for the expert kernels.
    pub(crate) gg_k: Option<crate::gguf::GgKernels>,
    pub(crate) gg_lin: HashMap<String, crate::gguf::GgTensor>,
    pub(crate) gg_emb: Option<(bespoke_sdk_weights::gguf::GgmlType, usize)>,
    pub(crate) gg_range: Option<CudaSlice<u64>>,
    /// G.S1: per layer, the static VRAM down matrices of an oversized GGUF layer (expert e at e · dn_row_bytes · hidden).
    pub(crate) gg_dn: Vec<Option<CudaSlice<u8>>>,
    /// moe_gg_rows: the routing weights of the current call (a field so the route launch's borrow ends early).
    pub(crate) gg_wts: Option<CudaSlice<f32>>,
    /// G.S GGUF CPU tier (BESPOKE_GQ_CPU = misses per layer on the CPU).
    pub(crate) gg_cpu: Option<crate::gg_cpu::GgCpu>,
    mtp_tk_ids: CudaSlice<i32>,
    mtp_tk_vals: CudaSlice<f32>,
    /// SD2a: the draft's mapped top-32 + sequence word (host / device pointers), the device counter, the last seen value
    pub(crate) dpub_host: usize,
    pub(crate) dpub_dev: u64,
    dpub_ctr: CudaSlice<u32>,
    dpub_want: u32,
    pub(crate) layers: Vec<LayerState>,
    pub(crate) ple_hist: CudaSlice<f32>,
    /// Recurrent-state checkpoints in pinned host memory: (position, buffer, bytes).
    snaps: Vec<(usize, *mut u8, usize)>,
    /// Draft-head subset's token ids (BESPOKE_MTP_DHEAD, cuda LOG L-067): greedy drafts are picked over the rows of
    /// the dense weight "mtp.draft_head" and mapped back through this table.
    dvocab: Option<Vec<i32>>,
    /// The next prefill pass's n-gram row ids, warmed into the page cache once this pass gathered its own (N.3f).
    pub(crate) pf_warm_next: Option<Vec<u64>>,
    pub(crate) pf_warming: Option<std::thread::JoinHandle<()>>,
    /// Strata's double-buffered PLE rows (cuda L-159): the next pass's n-gram ids, and the gather of their rows started
    /// during this pass (keyed by the pass's first row of ids).
    pub(crate) pf_next_ids: Option<Vec<Vec<u64>>>,
    pub(crate) pf_next_rows: Option<(Vec<u64>, std::thread::JoinHandle<Result<Vec<f32>>>)>,
    /// Mid-pass checkpoint during a prefill (cuda LOG L-065): the absolute position and device shadows of the state
    /// buffers (in `state_bufs` order) that the stateful prefill kernels write when they cross that row.
    pub(crate) pf_ck: Vec<(usize, Vec<CudaSlice<f32>>)>,
    /// Absolute position of the current prefill micro-batch's first row.
    pub(crate) pf_row_abs: usize,
    /// Pinned bounce buffer (XFER bytes, allocated on first use) for checkpoint export / import: pageable copies ran
    /// at ~2.5 GB/s (W1 step 7).
    xfer: *mut u8,
    /// BESPOKE_HOST_TIME: seconds in DMA copies / CPU copies of the last export or import.
    xfer_t: (f64, f64),
    pub(crate) max_ctx: usize,
    /// Positions the attention KV buffers currently hold (<= max_ctx).
    pub(crate) kv_cap: usize,
    pub pos: usize,
    /// Per-category wall time (ms) when BESPOKE_PROF is set: synchronizes at category boundaries.
    pub prof: Option<std::collections::BTreeMap<&'static str, f64>>,
    pub(crate) prof_t: std::time::Instant,
    /// BESPOKE_PROF=ev: marks record timed events instead of synchronizing (GPU time per phase, no drains).
    pub(crate) prof_ev: Option<std::cell::RefCell<(Option<cudarc::driver::CudaEvent>, Vec<(&'static str, cudarc::driver::CudaEvent)>)>>,
}

/// Threads per stream in every hyper-connection RMSNorm (fixes its reduction order across paths).
pub(crate) const HC_NORM_THREADS: u32 = 1024;

pub(crate) fn cfg1(n: usize, threads: u32) -> LaunchConfig {
    LaunchConfig { grid_dim: ((n as u32).div_ceil(threads), 1, 1), block_dim: (threads, 1, 1), shared_mem_bytes: 0 }
}

/// Router top-k on `route_warp` (Strata's one warp per row; route_topk2's outputs bit for bit): 512 experts, k <= 16,
/// unless BESPOKE_ROUTE is set (1: route_topk, 2: route_topk2) or the in-run A/B's arm 0 under
/// BESPOKE_AB_FEATURE=routewarp.
fn route_warp_on(n: i32, k: i32) -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *V.get_or_init(|| std::env::var("BESPOKE_ROUTE").is_err());
    let ab = std::env::var("BESPOKE_AB_FEATURE").is_ok_and(|v| v.split(',').any(|x| x == "routewarp"));
    n == 512 && k <= 16 && on && (!ab || bespoke_cpu::ab_feature("routewarp"))
}

/// Strata's side mixer for the QSA layers (BESPOKE_QSA_BRANCH=1, or arm 1 of BESPOKE_AB_FEATURE=qsabranch).
pub(crate) fn qsa_branch_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("BESPOKE_QSA_BRANCH").as_deref() == Ok("1")) || bespoke_cpu::ab_feature("qsabranch")
}

/// The MTP draft layer's attention (BESPOKE_MTP_DENSE, default 32768; 0: the main layers' sparse selection): dense over
/// the last N cells it has seen, as Strata's drafter (core/mtp.hpp, window 32768). Drafts only; verify decides tokens.
fn mtp_dense_window() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    // BESPOKE_AB_FEATURE=mtpsparse: arm 1 drafts with the sparse selection
    if bespoke_cpu::ab_feature("mtpsparse") {
        return 0;
    }
    // BESPOKE_AB_FEATURE=mtpwb: arm 1 uses BESPOKE_MTP_DENSE_B cells
    if bespoke_cpu::ab_feature("mtpwb") {
        static B: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        return *B.get_or_init(|| std::env::var("BESPOKE_MTP_DENSE_B").ok().and_then(|v| v.parse().ok()).unwrap_or(32704));
    }
    *V.get_or_init(|| std::env::var("BESPOKE_MTP_DENSE").ok().and_then(|v| v.parse().ok()).unwrap_or(32768))
}

fn grid(blocks: usize, threads: u32, smem: u32) -> LaunchConfig {
    LaunchConfig { grid_dim: (blocks as u32, 1, 1), block_dim: (threads, 1, 1), shared_mem_bytes: smem }
}

impl<'a> Engine<'a> {
    pub(crate) fn rmsnorm_pub(&self, x: &CudaSlice<f32>, w: &str, group: usize, groups: usize) -> Result<CudaSlice<f32>> {
        self.rmsnorm(x, w, group, groups)
    }

    pub(crate) fn gated_residual_pub(&self, p: &str, hs: &CudaSlice<f32>, combine: bool) -> Result<(CudaSlice<f32>, Option<CudaSlice<f32>>)> {
        self.gated_residual(p, hs, combine)
    }

    pub(crate) fn moe_pub(&mut self, l: usize, x: &CudaSlice<f32>) -> Result<CudaSlice<f32>> {
        self.moe(l, x)
    }

    pub(crate) fn gemv_pub(&self, name: &str, x: &CudaSlice<f32>) -> Result<CudaSlice<f32>> {
        self.gemv(name, x)
    }

    pub(crate) fn lin_pub(&self, name: &str, x: &CudaSlice<f32>) -> Result<CudaSlice<f32>> {
        self.lin(name, x)
    }

    pub(crate) fn k_silu_div(&self) -> CudaFunction {
        self.k.silu_div.clone()
    }

    pub(crate) fn k_add(&self) -> CudaFunction {
        self.k.add.clone()
    }

    /// Fused gated residual over t <= 8 rows (verify): bit-identical per row to `gated_residual_fused`.
    /// D.S.W0e: HC down / inject + up-mix v3 for `t` rows (1..8) from the normed streams; one kernel family for every T
    /// (BESPOKE_HC_V3=1 until gated; summation order differs from v1 -> KL gate).
    pub(crate) fn hc_v3(&self, p: &str, normed: &CudaSlice<f32>, t: usize, combine: bool) -> Result<(CudaSlice<f32>, Option<CudaSlice<f32>>)> {
        use cudarc::driver::DevicePtr;
        let (h, hc) = (self.cfg.hidden_size, self.cfg.hc_count);
        let s = &self.gpu.stream;
        let wd = self.d(&format!("{p}.input_mix_weight_down.weight"))?;
        let wu = self.d(&format!("{p}.input_mix_weight_up.weight"))?;
        let (n_down, inp) = (wd.shape[0], wd.shape[1]);
        ensure!(hc == 4 && n_down <= 512 && (1..=8).contains(&t), "{p}: HC v3 assumes hc 4, rank <= 512, 1..8 rows");
        let mut down = tmp::<f32>(s, t * n_down)?;
        let mut inj = if combine { Some(tmp::<f32>(s, t * hc)?) } else { None };
        let null = 0u64;
        let ni = if combine { hc } else { 0 };
        let rows = n_down + ni;
        let (hr, ks) = (2usize, 5usize);
        let groups = rows.div_ceil(hr);
        let mut part = tmp::<f32>(s, ks * t * rows)?;
        // Counters: the last 1,024 ints of gemv_cnt (zero; every last block resets its own).
        let cnt = self.gemv_cnt.device_ptr(s).0 + ((256 * 2048 - 1024) * 4) as u64;
        ensure!(groups <= 1024, "{p}: HC v3 counter space");
        {
            let wi = if combine { Some(self.d(&format!("{p}.block_inject_weight.weight"))?) } else { None };
            let (ii, nd, nii, div, ti) = (inp as i32, n_down as i32, ni as i32, hc as f32, t as i32);
            let mut b = s.launch_builder(&self.k.hc_down_inj_v3);
            b.arg(&wd.data);
            match wi {
                Some(wi) => { b.arg(&wi.data); }
                None => { b.arg(&null); }
            }
            let wtp = hc_wtype(wd, wi);
            b.arg(&wtp).arg(normed).arg(&mut down);
            match inj.as_mut() {
                Some(v) => { b.arg(v); }
                None => { b.arg(&null); }
            }
            b.arg(&ii).arg(&nd).arg(&nii).arg(&div).arg(&ti).arg(&mut part).arg(&cnt);
            unsafe { b.launch(LaunchConfig { grid_dim: (groups as u32, ks as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })? };
        }
        let mut mixed = tmp::<f32>(s, t * h)?;
        {
            let (ii, hi, hci, ti) = (n_down as i32, h as i32, hc as i32, t as i32);
            let mut b = s.launch_builder(&self.k.hc_up_mix_v3);
            b.arg(&wu.data).arg(&wu.wtype).arg(&down).arg(normed).arg(&mut mixed).arg(&ii).arg(&hi).arg(&hci).arg(&ti);
            unsafe { b.launch(grid(h.div_ceil(8), 256, 0))? };
        }
        Ok((mixed, inj))
    }

    /// Rejected (L-118: different numerics and +1 ms per round); kept opt-in for the ledger.
    pub(crate) fn hc_v3_on() -> bool {
        static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *V.get_or_init(|| std::env::var("BESPOKE_HC_V3").as_deref() == Ok("1"))
    }

    pub(crate) fn gated_residual_rows_fused(&self, p: &str, hs: &CudaSlice<f32>, t: usize, combine: bool) -> Result<(CudaSlice<f32>, Option<CudaSlice<f32>>)> {
        let (h, hc) = (self.cfg.hidden_size, self.cfg.hc_count);
        let s = &self.gpu.stream;
        let normed = self.rmsnorm_t(hs, &format!("{p}.hc_norm.weight"), h, hc * t, HC_NORM_THREADS)?;
        if Self::hc_v3_on() {
            return self.hc_v3(p, &normed, t, combine);
        }
        let wd = self.d(&format!("{p}.input_mix_weight_down.weight"))?;
        let wu = self.d(&format!("{p}.input_mix_weight_up.weight"))?;
        let (n_down, inp) = (wd.shape[0], wd.shape[1]);
        let mut down = tmp::<f32>(s, t * n_down)?;
        let mut inj = if combine { Some(tmp::<f32>(s, t * hc)?) } else { None };
        let null = 0u64;
        {
            let wi = if combine { Some(self.d(&format!("{p}.block_inject_weight.weight"))?) } else { None };
            let (ii, nd, ni, div, ti) = (inp as i32, n_down as i32, if combine { hc as i32 } else { 0 }, hc as f32, t as i32);
            let v2 = std::env::var("BESPOKE_HC_ROWS2").as_deref() == Ok("1");
            let mut b = s.launch_builder(if v2 { &self.k.hc_down_inj_rows2 } else { &self.k.hc_down_inj_rows });
            b.arg(&wd.data);
            match wi {
                Some(wi) => { b.arg(&wi.data); }
                None => { b.arg(&null); }
            }
            let wtp = hc_wtype(wd, wi);
            b.arg(&wtp).arg(&normed).arg(&mut down);
            match inj.as_mut() {
                Some(v) => { b.arg(v); }
                None => { b.arg(&null); }
            }
            b.arg(&ii).arg(&nd).arg(&ni).arg(&div).arg(&ti);
            let rows = n_down + ni as usize;
            unsafe { b.launch(grid(if v2 { rows.div_ceil(4) } else { rows }, 256, 0))? };
        }
        let mut mixed = tmp::<f32>(s, t * h)?;
        {
            let (ii, hi, hci, ti) = (n_down as i32, h as i32, hc as i32, t as i32);
            let v2 = std::env::var("BESPOKE_HC_ROWS2").as_deref() == Ok("1") && hc <= 4;
            let mut b = s.launch_builder(if v2 { &self.k.hc_up_mix_rows2 } else { &self.k.hc_up_mix_rows });
            b.arg(&wu.data).arg(&wu.wtype).arg(&down).arg(&normed).arg(&mut mixed).arg(&ii).arg(&hi).arg(&hci).arg(&ti);
            unsafe { b.launch(grid(h.div_ceil(8), 256, 0))? };
        }
        Ok((mixed, inj))
    }

    pub(crate) fn k_add_bcast(&self) -> CudaFunction {
        self.k.add_bcast.clone()
    }

    /// Forget the sequence (state, KV, n-gram conv history); keeps weights and the expert cache.
    /// Grow the attention KV / indexer-key buffers to hold `need` positions (doubling, capped at max_ctx): elastic
    /// expert slots are released first, contents copied, captured graphs dropped (they hold the old pointers).
    pub fn ensure_kv(&mut self, need: usize) -> Result<()> {
        self.ensure_kv_inner(need, true)
    }

    pub(crate) fn ensure_kv_inner(&mut self, need: usize, allow_regrow: bool) -> Result<()> {
        // KV streaming: the host copy is page-locked on demand (a verify window's margin included).
        for st in &mut self.layers {
            if let Some(kv) = st.kvs.as_mut() {
                kv.ensure_pinned((need + 4096).min(kv.cells))?;
            }
        }
        if need <= self.kv_cap {
            return Ok(());
        }
        ensure!(need <= self.max_ctx, "context full");
        let c = self.cfg.clone();
        let ratio = c.indexer_compress_ratio;
        // Headroom past `need` (BESPOKE_KV_HEADROOM positions, default 2,048; cuda L-189): a prompt ending just under a
        // doubling (32,574 → 32,768) grew again ~200 tokens into its decode — every graph re-captured and the elastic
        // expert slots shrunk for the rest of the request. The growing buffers are the indexer keys (KV streams).
        let room: usize = std::env::var("BESPOKE_KV_HEADROOM").ok().and_then(|v| v.parse().ok()).unwrap_or(2048);
        let new_cap = (need + room).max(self.kv_cap * 2).min(self.max_ctx).div_ceil(ratio) * ratio;
        // a decode-time growth (the elastic pool is out; prefill passes allow_regrow = false) lends it again afterwards
        // (neon #6.2: the rest of the reply ran without it). BESPOKE_KV_REGROW=0: not regrown.
        let regrow = allow_regrow && self.cache.elastic.is_some() && std::env::var("BESPOKE_KV_REGROW").as_deref() != Ok("0");
        self.elastic_shrink()?;
        let s = self.gpu.stream.clone();
        let (old, kvp, ihd) = (self.kv_cap, c.num_key_value_heads * c.head_dim, c.indexer_head_dim);
        // The new buffers sit beside the old ones while copying: free expert-cache chunks if VRAM is short (cuda LOG
        // L-041). The cache keeps at least a quarter of its base slots.
        {
            let kv_layers = self.layers.iter().filter(|st| st.kcache.is_some()).count();
            // Streamed layers (Phase K) keep a fixed VRAM page pool: only the indexer keys grow.
            let streamed = self.layers.iter().any(|st| st.kvs.is_some());
            let bk_b = if qsa_f16() { 2 } else { 4 };
            let per_pos = kv_layers * (if streamed { 0 } else { 2 * kvp * 2 + ihd * 4 } + ihd * bk_b / ratio + 4);
            let want = new_cap * per_pos + (768 << 20);
            s.synchronize()?;
            let (free, _) = cudarc::driver::result::mem_get_info()?;
            if free < want {
                let n_exp = self.cfg.num_experts;
                let floor = self.cache.n_base / 4;
                let got = self.cache.release_chunks(self.gpu, want - free, floor, &mut self.resid_host, n_exp)?;
                self.gpu.stream.memcpy_htod(&self.cache.stage_addrs(), &mut self.stage_tab_dev)?;
                if let Some(d) = self.dma.as_ref() { d.set_addrs(&self.cache.stage_addrs()); }
                s.memcpy_htod(&self.resid_host, &mut self.resid_dev)?;
                eprintln!("[kv] released {} MiB of expert cache for KV growth to {new_cap}", got >> 20);
            }
        }
        fn grow<T: cudarc::driver::DeviceRepr + cudarc::driver::ValidAsZeroBits>(
            s: &Arc<cudarc::driver::CudaStream>, b: &mut Option<CudaSlice<T>>, old_n: usize, new_n: usize,
        ) -> Result<()> {
            if let Some(o) = b.as_ref() {
                let mut nb = s.alloc_zeros::<T>(new_n)?;
                {
                    use cudarc::driver::DevicePtr;
                    dbg_va("kv old (freed)", o.device_ptr(s).0, o.len() * std::mem::size_of::<T>());
                    dbg_va("kv new", nb.device_ptr(s).0, new_n * std::mem::size_of::<T>());
                }
                s.memcpy_dtod(&o.slice(0..old_n.min(o.len())), &mut nb.slice_mut(0..old_n.min(o.len())))?;
                *b = Some(nb);
            }
            Ok(())
        }
        for st in &mut self.layers {
            if st.kvs.is_none() {
                grow(&s, &mut st.kcache, old * kvp, new_cap * kvp)?;
                grow(&s, &mut st.vcache, old * kvp, new_cap * kvp)?;
            }
            grow(&s, &mut st.raw_keys, old * ihd, new_cap * ihd)?;
            grow(&s, &mut st.block_keys, bk_words(old, ratio, ihd), bk_words(new_cap, ratio, ihd))?;
        }
        s.synchronize()?;
        self.graphs = std::array::from_fn(|_| None);
        self.graphs_m.clear();
        self.graphs_rb.clear();
        self.graphs_mtp = std::array::from_fn(|_| None);
        eprintln!("[kv] attention KV grown {} -> {} positions", old, new_cap);
        self.kv_cap = new_cap;
        if regrow {
            self.elastic_grow()?;
        }
        Ok(())
    }

    /// The MTP draft layer is loaded (BESPOKE_MTP=1).
    pub fn has_mtp(&self) -> bool {
        self.layers.len() > self.cfg.num_hidden_layers
    }

    pub fn reset(&mut self) -> Result<()> {
        self.flush_cache()?;
        if std::env::var("BESPOKE_NO_REUSE").as_deref() == Ok("1") {
            let ne = self.cfg.num_experts;
            // the elastic pool comes back first (as at every prefill's start): snapshots hold the base cache only
            self.elastic_shrink()?;
            match self.cache_snap.take() {
                None => {
                    self.cache_snap = self.cache.snap(&mut self.resid_host, ne)?;
                    if let Some(sn) = &self.cache_snap {
                        eprintln!("[noreuse] expert cache snapshot taken ({} residents)", sn.map.len());
                    }
                }
                Some(sn) => {
                    let t = std::time::Instant::now();
                    let why = self.cache.restore_snap(self.gpu, self.store, &sn, &mut self.resid_host, ne)?;
                    self.gpu.stream.memcpy_htod(&self.resid_host, &mut self.resid_dev)?;
                    self.gpu.stream.memcpy_htod(&self.cache.stage_addrs(), &mut self.stage_tab_dev)?;
                    if let Some(w) = why {
                        // The memory layout moved on (a deeper prompt grew the KV cache, which keeps chunks): the
                        // state now is the new common start (depth_points primes each depth, so this is its first arm).
                        self.cache_snap = self.cache.snap(&mut self.resid_host, ne)?;
                        eprintln!("[noreuse] expert cache re-snapshot ({w}): {} residents",
                                  self.cache_snap.as_ref().map(|x| x.map.len()).unwrap_or(0));
                    } else {
                        eprintln!("[noreuse] expert cache restore complete ({} residents, {:.0} ms)", self.cache.map.len(),
                                  t.elapsed().as_secs_f64() * 1e3);
                        self.cache_snap = Some(sn);
                    }
                }
            }
        }
        self.gdn_pending = None;
        let s = self.gpu.stream.clone();
        for st in &mut self.layers {
            for buf in [&mut st.conv, &mut st.s, &mut st.raw_keys, &mut st.block_keys].into_iter().flatten() {
                s.memset_zeros(buf)?;
            }
            for buf in [&mut st.kcache, &mut st.vcache].into_iter().flatten() {
                s.memset_zeros(buf)?;
            }
        }
        // KV streaming (Phase K): report the finished sequence, then nothing resident (the host copy is not cleared:
        // nothing reads a cell before the new sequence has written it).
        if std::env::var("BESPOKE_KV_STATS").is_ok() {
            if let Some(line) = self.kv_stats()? {
                eprintln!("{line}");
            }
        }
        for st in &mut self.layers {
            if let Some(kv) = st.kvs.as_mut() {
                let (nb, ns) = (kv.n_blocks as i32, kv.n_slots as i32);
                let mut b = s.launch_builder(&self.k.kv_reset);
                b.arg(&mut kv.map).arg(&nb).arg(&ns);
                unsafe { b.launch(grid(128, 256, 0))? };
                (kv.pf_in, kv.pf_out, kv.pf_passes) = (0, 0, 0);
            }
        }
        // Device counters and host totals restart together, so the next report counts from zero.
        self.kv_last.clear();
        self.kv_tm.clear();
        self.kv_pf_done();
        s.memset_zeros(&mut self.ple_hist)?;
        self.pos = 0;
        self.mtp_pend = None;
        // The KV cache is about to be overwritten: checkpoints no longer describe it (buffers are kept for reuse).
        for snap in &mut self.snaps {
            snap.0 = usize::MAX;
        }
        let _ = self.n_stage;
        Ok(())
    }

    /// Write the calibration statistics (BESPOKE_STATS=1) to `dir`: `gu_sq.f32` [L][E][H], `dn_sq.f32` [L][E][I]
    /// (little-endian f32 sums of squares), `counts.json` ([L][E] routed rows, plus the dims).
    pub fn stats_dump(&self, dir: &std::path::Path) -> Result<()> {
        let Some((gu, dn, cnt)) = self.stats.as_ref() else { anyhow::bail!("statistics are off (BESPOKE_STATS=1)") };
        std::fs::create_dir_all(dir)?;
        let s = self.gpu.stream.clone();
        let to_bytes = |v: Vec<f32>| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        std::fs::write(dir.join("gu_sq.f32"), to_bytes(s.clone_dtoh(gu)?))?;
        std::fs::write(dir.join("dn_sq.f32"), to_bytes(s.clone_dtoh(dn)?))?;
        let c = &self.cfg;
        let j = serde_json::json!({"layers": c.num_hidden_layers, "experts": c.num_experts, "hidden": c.hidden_size,
            "inter": c.moe_intermediate_size, "counts": cnt});
        std::fs::write(dir.join("counts.json"), serde_json::to_vec(&j)?)?;
        if let Some((hg, hd, rows)) = self.hess.as_ref() {
            std::fs::write(dir.join("hess_gu.f32"), to_bytes(s.clone_dtoh(hg)?))?;
            std::fs::write(dir.join("hess_dn.f32"), to_bytes(s.clone_dtoh(hd)?))?;
            std::fs::write(dir.join("hess_rows.json"), serde_json::to_vec(rows)?)?;
        }
        Ok(())
    }

    /// Append one routing-trace record (see `route_trace`).
    pub(crate) fn trace(&mut self, kind: u8, tag: u8, entries: &[u32], wide: bool) {
        use std::io::Write;
        if let Some(w) = self.route_trace.as_mut() {
            let mut b: Vec<u8> = vec![kind, tag];
            b.extend_from_slice(&(entries.len() as u16).to_le_bytes());
            for &e in entries {
                if wide {
                    b.extend_from_slice(&e.to_le_bytes());
                } else {
                    b.extend_from_slice(&(e as u16).to_le_bytes());
                }
            }
            let _ = w.write_all(&b);
            let _ = w.flush();
        }
    }

    /// Device buffers holding recurrent state (GDN conv + S per linear-attention layer, PLE history).
    pub(crate) fn state_bufs(&mut self) -> Vec<&mut CudaSlice<f32>> {
        let mut v: Vec<&mut CudaSlice<f32>> = vec![];
        for st in &mut self.layers {
            if let Some(b) = st.conv.as_mut() {
                v.push(b);
            }
            if let Some(b) = st.s.as_mut() {
                v.push(b);
            }
        }
        v.push(&mut self.ple_hist);
        v
    }

    /// Checkpoint the recurrent state at the current position into pinned host memory (≤ BESPOKE_SNAPS slots, oldest
    /// reused); returns the slot. Attention KV needs no copy: it is positional.
    pub fn state_snapshot(&mut self) -> Result<usize> {
        use cudarc::driver::DevicePtr;
        self.gdn_settle()?;
        let s = self.gpu.stream.clone();
        let ptrs: Vec<(u64, usize)> = self.state_bufs().iter().map(|b| (b.device_ptr(&s).0, b.len() * 4)).collect();
        let pos = self.pos;
        self.snapshot_from(pos, ptrs)
    }

    /// A checkpoint at `pos` from device buffers laid out like `state_bufs` (the live state, or mid-pass shadows).
    pub(crate) fn snapshot_from(&mut self, pos: usize, ptrs: Vec<(u64, usize)>) -> Result<usize> {
        if let Some(i) = self.snaps.iter().position(|x| x.0 == pos) {
            return Ok(i);
        }
        let s = self.gpu.stream.clone();
        let bytes: usize = ptrs.iter().map(|p| p.1).sum();
        // BESPOKE_SNAPS slots (default 8: turn starts plus in-prompt checkpoints of a long prompt, N.3e).
        let cap: usize = std::env::var("BESPOKE_SNAPS").ok().and_then(|v| v.parse().ok()).unwrap_or(8).max(2);
        let slot = if self.snaps.len() < cap {
            let mut p: *mut std::ffi::c_void = std::ptr::null_mut();
            let r = unsafe { cudarc::driver::sys::cuMemHostAlloc(&mut p, bytes, 0) };
            ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "snapshot alloc: {r:?}");
            self.snaps.push((pos, p as *mut u8, bytes));
            self.snaps.len() - 1
        } else {
            let old = self.snaps.remove(0);
            self.snaps.push((pos, old.1, old.2));
            self.snaps.len() - 1
        };
        let host = self.snaps[slot].1;
        let mut off = 0usize;
        for (dp, n) in ptrs {
            let r = unsafe { cudarc::driver::sys::cuMemcpyDtoHAsync_v2(host.add(off) as *mut _, dp, n, s.cu_stream()) };
            ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "snapshot copy: {r:?}");
            off += n;
        }
        s.synchronize()?;
        Ok(slot)
    }

    /// Positions of the checkpoints.
    pub fn state_snapshots(&self) -> Vec<usize> {
        self.snaps.iter().map(|x| x.0).collect()
    }

    /// Restore the checkpoint at `pos`; drops later checkpoints (they describe another continuation now).
    pub fn state_restore(&mut self, pos: usize) -> Result<()> {
        use cudarc::driver::DevicePtr;
        self.gdn_pending = None;
        let i = self.snaps.iter().position(|x| x.0 == pos).ok_or_else(|| anyhow!("no checkpoint at {pos}"))?;
        let s = self.gpu.stream.clone();
        let host = self.snaps[i].1;
        let mut off = 0usize;
        let ptrs: Vec<(u64, usize)> = self.state_bufs().iter().map(|b| (b.device_ptr(&s).0, b.len() * 4)).collect();
        for (dp, n) in ptrs {
            let r = unsafe { cudarc::driver::sys::cuMemcpyHtoDAsync_v2(dp, host.add(off) as *const _, n, s.cu_stream()) };
            ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "restore copy: {r:?}");
            off += n;
        }
        s.synchronize()?;
        self.pos = pos;
        self.snaps.retain(|x| x.0 <= pos);
        Ok(())
    }

    /// Serialize the sequence state at checkpoint `pos` (WORKPLAN 1.2, multi-conversation prompt cache): the recurrent
    /// state saved by `state_snapshot` plus every layer's attention KV / indexer keys for positions `[0, pos)`. Valid
    /// while positions `< pos` haven't been overwritten (i.e. until the next reset / divergent prefill). Layout: u64
    /// pos, u64 section count, then (u64 byte length, bytes) per section: state, then k, v, raw keys, block keys per
    /// layer.
    fn xfer_buf(&mut self) -> Result<*mut u8> {
        if self.xfer.is_null() {
            let mut p: *mut std::ffi::c_void = std::ptr::null_mut();
            let r = unsafe { cudarc::driver::sys::cuMemHostAlloc(&mut p, XFER, 0) };
            ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "xfer alloc: {r:?}");
            self.xfer = p as *mut u8;
        }
        Ok(self.xfer)
    }

    /// Device → host through the pinned bounce buffer.
    fn d2h(&mut self, dst: *mut u8, src: u64, n: usize) -> Result<()> {
        let buf = self.xfer_buf()?;
        let mut off = 0;
        while off < n {
            let len = XFER.min(n - off);
            let t0 = std::time::Instant::now();
            let r = unsafe { cudarc::driver::sys::cuMemcpyDtoH_v2(buf as *mut _, src + off as u64, len) };
            ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "d2h: {r:?}");
            let t1 = std::time::Instant::now();
            unsafe { std::ptr::copy_nonoverlapping(buf, dst.add(off), len) };
            self.xfer_t.0 += (t1 - t0).as_secs_f64();
            self.xfer_t.1 += t1.elapsed().as_secs_f64();
            off += len;
        }
        Ok(())
    }

    /// Host → device through the pinned bounce buffer.
    fn h2d(&mut self, dst: u64, src: *const u8, n: usize) -> Result<()> {
        let buf = self.xfer_buf()?;
        let mut off = 0;
        while off < n {
            let len = XFER.min(n - off);
            let t0 = std::time::Instant::now();
            unsafe { std::ptr::copy_nonoverlapping(src.add(off), buf, len) };
            let t1 = std::time::Instant::now();
            let r = unsafe { cudarc::driver::sys::cuMemcpyHtoD_v2(dst + off as u64, buf as *const _, len) };
            ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "h2d: {r:?}");
            self.xfer_t.1 += (t1 - t0).as_secs_f64();
            self.xfer_t.0 += t1.elapsed().as_secs_f64();
            off += len;
        }
        Ok(())
    }

    /// The checkpoint at `pos`: recurrent-state snapshot (pinned host) and the device sections (k, v, raw keys, block keys
    /// per layer; None = absent), after the stream has finished.
    fn checkpoint_layout(&mut self, pos: usize) -> Result<(*const u8, usize, Vec<Option<(u64, usize)>>)> {
        use cudarc::driver::DevicePtr;
        let i = self.snaps.iter().position(|x| x.0 == pos).ok_or_else(|| anyhow!("no checkpoint at {pos}"))?;
        let (snap_ptr, snap_bytes) = (self.snaps[i].1 as *const u8, self.snaps[i].2);
        let c = self.cfg.clone();
        let (kvp, ihd, ratio) = (c.num_key_value_heads * c.head_dim, c.indexer_head_dim, c.indexer_compress_ratio);
        let s = self.gpu.stream.clone();
        s.synchronize()?;
        let mut secs: Vec<Option<(u64, usize)>> = vec![];
        for st in &self.layers {
            // KV streaming (Phase K): a streamed layer's K / V sections are its host copy (device-mapped, same identity
            // layout), so checkpoints move freely between streamed and resident engines.
            if let Some(kv) = st.kvs.as_ref() {
                // q8 KV: the records (kv_cell bytes per cell; WORKPLAN Q.2).
                secs.push(Some((kv.dev_k, pos * kv.kv_cell)));
                secs.push(Some((kv.dev_v, pos * kv.kv_cell)));
            } else {
                secs.push(st.kcache.as_ref().map(|b| (b.device_ptr(&s).0, pos * kvp * 2)));
                secs.push(st.vcache.as_ref().map(|b| (b.device_ptr(&s).0, pos * kvp * 2)));
            }
            match st.kvs.as_ref() {
                Some(kv) => secs.push(Some((kv.dev_raw, pos * ihd * 4))),
                None => secs.push(st.raw_keys.as_ref().map(|b| (b.device_ptr(&s).0, pos * ihd * 4))),
            }
            let bk_b = if qsa_f16() { 2 } else { 4 };
            secs.push(st.block_keys.as_ref().map(|b| (b.device_ptr(&s).0, (pos / ratio * ihd * bk_b).min(b.len() * 4))));
        }
        Ok((snap_ptr, snap_bytes, secs))
    }

    /// Earlier state snapshots stored with the checkpoint at `pos` (in-prompt checkpoints, N.3e): (position, host
    /// pointer, bytes), ascending. Their KV is a prefix of the checkpoint's, so one export serves every one of them.
    fn extra_states(&self, pos: usize) -> Vec<(usize, *const u8, usize)> {
        let mut v: Vec<(usize, *const u8, usize)> =
            self.snaps.iter().filter(|x| x.0 > 0 && x.0 < pos).map(|x| (x.0, x.1 as *const u8, x.2)).collect();
        v.sort_by_key(|x| x.0);
        v
    }

    /// Positions a checkpoint exported at `pos` can resume from (its extra states, then `pos`).
    pub fn checkpoint_points(&self, pos: usize) -> Vec<usize> {
        let mut v: Vec<usize> = self.extra_states(pos).iter().map(|x| x.0).collect();
        v.push(pos);
        v
    }

    fn trailer_bytes(&self, pos: usize) -> usize {
        8 + self.extra_states(pos).iter().map(|x| 16 + x.2).sum::<usize>()
    }

    /// Bytes of the checkpoint at `pos` once exported.
    pub fn checkpoint_bytes(&mut self, pos: usize) -> Result<usize> {
        let (_, snap_bytes, secs) = self.checkpoint_layout(pos)?;
        Ok(24 + snap_bytes + secs.iter().map(|x| 8 + x.map_or(0, |y| y.1)).sum::<usize>() + self.trailer_bytes(pos))
    }

    /// Serialize the sequence state at checkpoint `pos` (WORKPLAN 1.2, multi-conversation prompt cache): the recurrent
    /// state saved by `state_snapshot` plus every layer's attention KV / indexer keys for positions `[0, pos)`. Valid
    /// while positions `< pos` haven't been overwritten (i.e. until the next reset / divergent prefill). Layout: u64
    /// pos, u64 section count, then (u64 byte length, bytes) per section: state, then k, v, raw keys, block keys per
    /// layer. (Heap copy; the serve path uses `export_checkpoint_pinned`.)
    pub fn export_checkpoint(&mut self, pos: usize) -> Result<Vec<u8>> {
        self.flush_cache()?;
        self.gdn_settle()?;
        let (snap_ptr, snap_bytes, secs) = self.checkpoint_layout(pos)?;
        self.xfer_t = (0.0, 0.0);
        let total = 24 + snap_bytes + secs.iter().map(|x| 8 + x.map_or(0, |y| y.1)).sum::<usize>() + self.trailer_bytes(pos);
        let mut out: Vec<u8> = Vec::with_capacity(total);
        out.extend_from_slice(&(pos as u64).to_le_bytes());
        out.extend_from_slice(&((1 + 4 * self.layers.len()) as u64).to_le_bytes());
        out.extend_from_slice(&(snap_bytes as u64).to_le_bytes());
        out.extend_from_slice(unsafe { std::slice::from_raw_parts(snap_ptr, snap_bytes) });
        for sec in secs {
            match sec {
                None => out.extend_from_slice(&0u64.to_le_bytes()),
                Some((dp, n)) => {
                    out.extend_from_slice(&(n as u64).to_le_bytes());
                    let at = out.len();
                    if n > 0 {
                        // SAFETY: capacity reserved above; the copy writes all n bytes before set_len exposes them.
                        let dst = unsafe { out.as_mut_ptr().add(at) };
                        self.d2h(dst, dp, n)?;
                        unsafe { out.set_len(at + n) };
                    }
                }
            }
        }
        // Trailer: u64 count, then (u64 position, u64 bytes, state) per earlier snapshot (N.3e).
        let extra = self.extra_states(pos);
        out.extend_from_slice(&(extra.len() as u64).to_le_bytes());
        for (p, ptr, n) in extra {
            out.extend_from_slice(&(p as u64).to_le_bytes());
            out.extend_from_slice(&(n as u64).to_le_bytes());
            out.extend_from_slice(unsafe { std::slice::from_raw_parts(ptr, n) });
        }
        Ok(out)
    }

    /// The same bytes straight into the pinned prompt-cache arena by DMA (W1 step 7); None when it lacks room.
    pub fn export_checkpoint_pinned(&mut self, pos: usize, arena: &std::sync::Arc<crate::ckpt::PinnedArena>)
        -> Result<Option<crate::ckpt::PinnedBlob>> {
        self.flush_cache()?;
        self.gdn_settle()?;
        let (snap_ptr, snap_bytes, secs) = self.checkpoint_layout(pos)?;
        let total = 24 + snap_bytes + secs.iter().map(|x| 8 + x.map_or(0, |y| y.1)).sum::<usize>() + self.trailer_bytes(pos);
        let Some(blob) = arena.alloc(total) else { return Ok(None) };
        let t0 = std::time::Instant::now();
        {
            let mut w = crate::ckpt::BlobWriter::new(&blob);
            w.bytes(&(pos as u64).to_le_bytes())?;
            w.bytes(&((1 + 4 * self.layers.len()) as u64).to_le_bytes())?;
            w.bytes(&(snap_bytes as u64).to_le_bytes())?;
            w.bytes(unsafe { std::slice::from_raw_parts(snap_ptr, snap_bytes) })?;
            for sec in secs {
                match sec {
                    None => w.bytes(&0u64.to_le_bytes())?,
                    Some((dp, n)) => {
                        w.bytes(&(n as u64).to_le_bytes())?;
                        if n > 0 {
                            w.device(dp, n)?;
                        }
                    }
                }
            }
            let extra = self.extra_states(pos);
            w.bytes(&(extra.len() as u64).to_le_bytes())?;
            for (p, ptr, n) in extra {
                w.bytes(&(p as u64).to_le_bytes())?;
                w.bytes(&(n as u64).to_le_bytes())?;
                w.bytes(unsafe { std::slice::from_raw_parts(ptr, n) })?;
            }
        }
        if std::env::var("BESPOKE_HOST_TIME").is_ok() {
            eprintln!("[export] {} MiB pinned in {:.1} ms", total >> 20, t0.elapsed().as_secs_f64() * 1e3);
        }
        Ok(Some(blob))
    }

    /// Load a state written by `export_checkpoint`.
    pub fn import_checkpoint(&mut self, data: &[u8]) -> Result<usize> {
        self.flush_cache()?;
        self.gdn_pending = None;
        self.import_from(crate::ckpt::CkSource::Slice(data, 0), None)
    }

    /// Load a state from the pinned arena (DMA straight from it).
    pub fn import_checkpoint_pinned(&mut self, blob: &crate::ckpt::PinnedBlob) -> Result<usize> {
        self.flush_cache()?;
        self.gdn_pending = None;
        self.import_from(crate::ckpt::CkSource::Blob(blob, 0), None)
    }

    /// As `import_checkpoint` / `_pinned`, resuming at `target` (one of the checkpoint's points, N.3e): that position's
    /// state and the first `target` positions of the KV.
    pub fn import_checkpoint_at(&mut self, data: &[u8], target: usize) -> Result<usize> {
        self.flush_cache()?;
        self.gdn_pending = None;
        self.import_from(crate::ckpt::CkSource::Slice(data, 0), Some(target))
    }

    pub fn import_checkpoint_pinned_at(&mut self, blob: &crate::ckpt::PinnedBlob, target: usize) -> Result<usize> {
        self.flush_cache()?;
        self.gdn_pending = None;
        self.import_from(crate::ckpt::CkSource::Blob(blob, 0), Some(target))
    }

    fn import_from(&mut self, mut src: crate::ckpt::CkSource, target: Option<usize>) -> Result<usize> {
        use cudarc::driver::DevicePtr;
        let t0 = std::time::Instant::now();
        let total = src.len();
        let pos = src.u64()? as usize;
        let nsec = src.u64()? as usize;
        ensure!(nsec == 1 + 4 * self.layers.len(), "checkpoint has {nsec} sections, engine expects {}", 1 + 4 * self.layers.len());
        self.ensure_kv(pos + 1)?;
        self.reset()?;
        let s = self.gpu.stream.clone();
        // Bytes of src to device address dp: straight from pinned chunks, else through the bounce buffer.
        let pinned = src.pinned();
        let mut put = |eng: &mut Self, src: &mut crate::ckpt::CkSource, dp: u64, n: usize| -> Result<()> {
            let mut done = 0u64;
            for (p, len) in src.take(n)? {
                // Cut at the KV host copy's registration boundaries (harmless for device sections).
                for (o, l) in pin_split_at(done as usize, len, 1 << 20) {
                    let (d, q) = (dp + done + o as u64, unsafe { p.add(o) });
                    if pinned {
                        let r = unsafe { cudarc::driver::sys::cuMemcpyHtoD_v2(d, q as *const _, l) };
                        ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "checkpoint import copy: {r:?}");
                    } else {
                        eng.h2d(d, q, l)?;
                    }
                }
                done += len as u64;
            }
            Ok(())
        };
        let tgt = target.unwrap_or(pos);
        ensure!(tgt <= pos, "checkpoint target {tgt} past its end {pos}");
        // Recurrent state (skipped when resuming at an earlier point: that state is in the trailer).
        let n = src.u64()? as usize;
        let ptrs: Vec<(u64, usize)> = self.state_bufs().iter().map(|b| (b.device_ptr(&s).0, b.len() * 4)).collect();
        ensure!(ptrs.iter().map(|x| x.1).sum::<usize>() == n, "checkpoint state size mismatch");
        if tgt == pos {
            for &(dp, len) in &ptrs {
                put(self, &mut src, dp, len)?;
            }
        } else {
            src.take(n)?;
        }
        let c = self.cfg.clone();
        let (kvp, ihd, ratio) = (c.num_key_value_heads * c.head_dim, c.indexer_head_dim, c.indexer_compress_ratio);
        // Bytes of section i (k, v, raw keys, block keys per layer) that cover positions [0, tgt).
        // Bytes per cell of each layer's K / V section: q8 records for streamed layers (WORKPLAN Q.2), else fp16.
        let kv_cell: Vec<usize> = self.layers.iter().map(|st| st.kvs.as_ref().map(|kv| kv.kv_cell).unwrap_or(kvp * 2)).collect();
        let bk_b = if qsa_f16() { 2 } else { 4 };
        let want = |i: usize, n: usize| -> usize {
            match i % 4 {
                0 | 1 => (tgt * kv_cell[i / 4]).min(n),
                2 => (tgt * ihd * 4).min(n),
                _ => (tgt / ratio * ihd * bk_b).min(n),
            }
        };
        let mut dsts: Vec<Option<(u64, usize)>> = vec![];
        for st in &self.layers {
            // Streamed layers (Phase K) import into the host copy; reset() above left no page resident.
            if let Some(kv) = st.kvs.as_ref() {
                dsts.push(Some((kv.dev_k, kv.cells * kv.kv_cell)));
                dsts.push(Some((kv.dev_v, kv.cells * kv.kv_cell)));
            } else {
                dsts.push(st.kcache.as_ref().map(|b| (b.device_ptr(&s).0, b.len() * 2)));
                dsts.push(st.vcache.as_ref().map(|b| (b.device_ptr(&s).0, b.len() * 2)));
            }
            match st.kvs.as_ref() {
                Some(kv) => dsts.push(Some((kv.dev_raw, kv.cells * ihd * 4))),
                None => dsts.push(st.raw_keys.as_ref().map(|b| (b.device_ptr(&s).0, b.len() * 4))),
            }
            dsts.push(st.block_keys.as_ref().map(|b| (b.device_ptr(&s).0, b.len() * 4)));
        }
        for (i, d) in dsts.into_iter().enumerate() {
            let n = src.u64()? as usize;
            if n > 0 {
                let (dp, cap) = d.ok_or_else(|| anyhow!("checkpoint has data for a section this engine lacks"))?;
                ensure!(n <= cap, "checkpoint section larger than the buffer");
                let m = want(i, n);
                if m > 0 {
                    put(self, &mut src, dp, m)?;
                }
                if m < n {
                    src.take(n - m)?;
                }
            }
        }
        if tgt != pos {
            // The trailer's state for tgt (exports from before N.3e have no trailer: no earlier points).
            ensure!(src.off() + 8 <= src.len(), "checkpoint has no state at {tgt}");
            let ne = src.u64()? as usize;
            let mut found = false;
            for _ in 0..ne {
                let (p, nb) = (src.u64()? as usize, src.u64()? as usize);
                if p == tgt && !found {
                    ensure!(nb == n, "checkpoint state size mismatch at {p}");
                    for &(dp, len) in &ptrs {
                        put(self, &mut src, dp, len)?;
                    }
                    found = true;
                } else {
                    src.take(nb)?;
                }
            }
            ensure!(found, "checkpoint has no state at {tgt}");
        }
        let pos = tgt;
        self.pos = pos;
        self.state_snapshot()?;
        if std::env::var("BESPOKE_HOST_TIME").is_ok() {
            eprintln!("[import] {} MiB ({}) in {:.1} ms", total >> 20, if pinned { "pinned" } else { "pageable" },
                      t0.elapsed().as_secs_f64() * 1e3);
        }
        Ok(pos)
    }

    /// Lend free VRAM (minus a reserve for decode temporaries) to the expert cache until the next prefill.
    pub fn elastic_grow(&mut self) -> Result<()> {
        if std::env::var("BESPOKE_ELASTIC").as_deref() == Ok("0") {
            return Ok(());
        }
        let s = self.gpu.stream.clone();
        s.synchronize()?;
        // No copy may still target memory freed into the pool before it is trimmed (unmapped).
        self.copy.synchronize()?;
        unsafe {
            let mut pool: cudarc::driver::sys::CUmemoryPool = std::ptr::null_mut();
            let mut dev: cudarc::driver::sys::CUdevice = 0;
            cudarc::driver::sys::cuCtxGetDevice(&mut dev);
            if cudarc::driver::sys::cuDeviceGetDefaultMemPool(&mut pool, dev) == cudarc::driver::sys::CUresult::CUDA_SUCCESS {
                cudarc::driver::sys::cuMemPoolTrimTo(pool, 0);
            }
        }
        let (free, _) = cudarc::driver::result::mem_get_info()?;
        let reserve = std::env::var("BESPOKE_ELASTIC_RESERVE_MIB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(512) << 20;
        let mut n = free.saturating_sub(reserve) / self.cache.slot_bytes;
        if std::env::var("BESPOKE_NO_REUSE").as_deref() == Ok("1") {
            // Same-text A/Bs: the lent pool's size follows free VRAM, which drifts between requests (the desktop's own
            // use), and a different size admits different experts during decode — different CPU-tier / GPU numerics,
            // different text. So it is fixed per prompt length: the first request's size less a margin
            // (BESPOKE_NOREUSE_ELASTIC_MARGIN slots, default 128: free VRAM fell ~220 MiB over four 128k requests).
            let margin: usize = std::env::var("BESPOKE_NOREUSE_ELASTIC_MARGIN").ok().and_then(|v| v.parse().ok()).unwrap_or(128);
            let fixed = *self.elastic_fix.entry(self.pos).or_insert(n.saturating_sub(margin));
            if n < fixed {
                eprintln!("[noreuse] elastic pool SHORT: {n} slots free for the fixed {fixed} (text may differ)");
            }
            n = n.min(fixed);
        }
        self.cache.grow(self.gpu, n)?;
        if std::env::var("BESPOKE_NO_REUSE").as_deref() == Ok("1") {
            // decode's starting state, for same-text A/B checks: residency fingerprint and the lent pool's size
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            self.resid_host.iter().map(|&r| r >= 0).collect::<Vec<bool>>().hash(&mut h);
            let mut sc: Vec<((usize, usize), u64)> = self.cache.map.iter().map(|(&k, &(_, v))| (k, v.to_bits())).collect();
            sc.sort();
            let mut h2 = std::collections::hash_map::DefaultHasher::new();
            sc.hash(&mut h2);
            eprintln!("[noreuse] decode start: pos {}, {} residents (set {:016x}, scores {:016x}), elastic {} slots, {} MiB free",
                      self.pos, self.cache.map.len(), h.finish(), h2.finish(), n, free >> 20);
        }
        Ok(())
    }

    /// Return the lent VRAM (before a prefill).
    pub fn elastic_shrink(&mut self) -> Result<()> {
        let ne = self.cfg.num_experts;
        self.cache.shrink(self.gpu, &mut self.resid_host, ne)?;
        self.gpu.stream.memcpy_htod(&self.cache.stage_addrs(), &mut self.stage_tab_dev)?;
        if let Some(d) = self.dma.as_ref() { d.set_addrs(&self.cache.stage_addrs()); }
        let s = self.gpu.stream.clone();
        s.memcpy_htod(&self.resid_host, &mut self.resid_dev)?;
        Ok(())
    }

    /// D.S.W13 A5b: write the cache's current decayed scores (residents and history) as a profile for
    /// BESPOKE_CACHE_PROFILE (`layer expert score` per line, best first).
    pub fn cache_profile_save(&self, path: &str) -> Result<()> {
        let mut v: Vec<((usize, usize), f64)> = self.cache.map.iter().map(|(k, v)| (*k, v.1)).chain(self.cache.hist.iter().map(|(k, v)| (*k, *v))).collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        let text: String = v.iter().filter(|x| x.1 > 0.0).map(|((l, e), sc)| format!("{l} {e} {sc:.6e}\n")).collect();
        let tmp = format!("{path}.tmp");
        std::fs::write(&tmp, text)?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn cache_slots(&self) -> usize {
        self.cache.slots()
    }

    pub fn cache_stats(&self) -> (u64, u64) {
        (self.cache.hits, self.cache.misses)
    }

    pub fn new(
        gpu: &'a Gpu,
        ck: &'a Checkpoint,
        store: &'a ExpertStore,
        cfg: Config,
        ngram: NgramTable,
        max_ctx: usize,
        expert_budget: usize,
    ) -> Result<Self> {
        // BESPOKE_HOST_CPU=c: pin the engine's (calling) thread to logical CPU c (Phase V.5 thread placement).
        if let Some(&c) = bespoke_cpu::cpu_list_env("BESPOKE_HOST_CPU").first() {
            bespoke_cpu::pin_current_thread(c);
        }
        let module = gpu.ctx.load_module(Ptx::from_binary(cubins::FLASHNEXT.to_vec()))?;
        rope_yarn_set(&module, &gpu.stream)?;
        kvq8_set(&module, &gpu.stream)?;
        if std::env::var("BESPOKE_ROPE_SCALING").as_deref() == Ok("yarn") {
            eprintln!("rope: YaRN ×{} (orig ctx {}), static (every position)",
                std::env::var("BESPOKE_ROPE_SCALE").unwrap_or("2".into()), std::env::var("BESPOKE_YARN_ORIG_CTX").unwrap_or("262144".into()));
        }
        let f = |n: &str| module.load_function(n);
        let k = Kernels {
            gemv_rows: f("gemv_rows_v")?,
            gemv_q4: f("gemv_q4_rows")?,
            exl3_gemv: f("exl3_gemv_plain")?,
            had128: f("had128")?,
            rmsnorm: f("rmsnorm_1p_g")?,
            hc_mix: f("hc_mix")?,
            hc_inject_norm: f("hc_inject_norm")?,
            add_bcast: f("add_bcast_streams")?,
            hc_down_inj: f("hc_down_inj")?,
            ple_wait: f("ple_wait")?,
            ts_mark: f("ts_mark")?,
            hc_up_mix: f("hc_up_mix")?,
            hc_down_inj_rows: f("hc_down_inj_rows")?,
            hc_up_mix_rows: f("hc_up_mix_rows")?,
            hc_down_inj_rows2: f("hc_down_inj_rows2")?,
            hc_up_mix_rows2: f("hc_up_mix_rows2")?,
            hc_inject: f("hc_inject")?,
            silu_div: f("silu_div")?,
            swiglu: f("swiglu")?,
            axpy_gated: f("axpy_gated")?,
            add: f("add_inplace")?,
            conv4: f("conv4_step")?,
            conv4_rows: f("conv4_rows")?,
            gdn_rows: f("gdn_rows")?,
            gdn_commit: f("gdn_commit")?,
            ple_conv_v: f("ple_conv_v")?,
            ple_commit: f("ple_commit")?,
            gdn: f("gdn_step")?,
            attn_prep: f("attn_prep")?,
            attn_decode: f("attn_decode")?,
            qsa_index: f(if Self::qsa_index_old() { "qsa_index" } else { "qsa_index2" })?,
            qsa_select: f(match std::env::var("BESPOKE_QSA_SEL").as_deref() {
                Ok("1") => "qsa_select",
                Ok("2") => "qsa_select2",
                _ => "qsa_select3",
            })?,
            route: f(if std::env::var("BESPOKE_ROUTE").as_deref() == Ok("1") { "route_topk" } else { "route_topk2" })?,
            route_warp: f("route_warp")?,
            route_skip: f("route_skip_missing")?,
            route_cut: f("route_cut")?,
            cpu_post: f("cpu_post")?,
            cpu_gather: f("cpu_gather")?,
            cpu_post_rows: f("cpu_post_rows")?,
            cpu_gather_rows: f("cpu_gather_rows")?,
            ple_gate: f("ple_gate")?,
            ple_conv: f("ple_conv")?,
            b_rot_in: f("batch_rot_in")?,
            v11: std::env::var("BESPOKE_GEMV").is_err(),
            // One warp per 128-chunk (bit-identical, no gain, L-111): opt-in BESPOKE_ROT_W=1.
            rot_in_xb: f(if Self::rot_w() { "rot_in_xb_w" } else { "rot_in_xb" })?,
            // Decode gap: the loop-overhead-cut body (bit-identical; BESPOKE_GEMV12=0: the original).
            // batch_gemv12 (loop-overhead cut, bit-identical) is slower in the GEMV harness (L-108): opt-in BESPOKE_GEMV12=1.
            // GEMV harness winners per shape (L-110, bit-identical): batch_gemv16 everywhere, batch_gemv15 for the expert
            // gate+up shape. BESPOKE_GEMV_V11=1: the previous batch_gemv11 everywhere; BESPOKE_GEMV12=1: batch_gemv12.
            gemv11: f(match (std::env::var("BESPOKE_GEMV12").as_deref() == Ok("1"), std::env::var("BESPOKE_GEMV_V11").as_deref() == Ok("1")) {
                (true, _) => "batch_gemv12",
                (_, true) => "batch_gemv11",
                _ => "batch_gemv16",
            })?,
            gemv_gu: f(if std::env::var("BESPOKE_GEMV_V11").as_deref() == Ok("1") { "batch_gemv11" } else { "batch_gemv15" })?,
            gemv11o: f("batch_gemv11o")?,
            moe_mid: f("moe_mid")?,
            argmax_prob: f("argmax_prob")?,
            argmax_part: f("argmax_part")?,
            argmax_final: f("argmax_final")?,
            topk32_part: f("topk32_part")?,
            topk32_merge: f("topk32_merge")?,
            draft_publish: f("draft_publish")?,
            topk32: f("topk32_vocab")?,
            b_gemv: f(match std::env::var("BESPOKE_GEMV").as_deref() {
                Ok("3") => "batch_gemv3",
                Ok("4") => "batch_gemv4",
                Ok("5") => "batch_gemv5",
                Ok("9w") => "batch_gemv9w",
                _ => "batch_gemv9",
            })?,
            b_rot_out: f("batch_rot_out")?,
            b_gemv_rows: f("batch_gemv4_rows")?,
            b_gemv_f: f("batch_gemv4f")?,
            b_gemv_rows_t: (1..=8).map(|n| f(&format!("batch_gemv4_rows_{n}"))).collect::<std::result::Result<Vec<_>, _>>()?,
            gemv_vt: f("gemv_rows_vt")?,
            attn_partial_gqa: f("attn_partial_gqa")?,
            attn_partial_gqa2: f("attn_partial_gqa2")?,
            attn_merge_ch: f("attn_merge_ch")?,
            swiglu_rows: f("moe_swiglu_rows")?,
            combine_rows2: f("moe_combine_rows2")?,
            gemv_vt_t: (2..=8).map(|n| f(&format!("gemv_rows_vt_{n}"))).collect::<std::result::Result<Vec<_>, _>>()?,
            moe_swiglu: f("moe_swiglu")?,
            moe_combine: f("moe_combine")?,
            moe_desc: f("moe_build_desc")?,
            moe_desc_uniq: f("moe_desc_uniq")?,
            p1_scatter: f("p1_scatter")?,
            rot_in_rows: f("rot_in_rows")?,
            rot_out_rows: f(if Self::rot_w() { "rot_out_rows_w" } else { "rot_out_rows" })?,
            swiglu_uniq: f("swiglu_uniq")?,
            combine_uniq: f("combine_uniq")?,
            gemv9_rows: (1..=8).map(|n| f(&format!("batch_gemv9_rows_{n}"))).collect::<std::result::Result<Vec<_>, _>>()?,
            moe_stage: f("moe_stage")?,
            dma_post_rows: f("dma_post_rows")?,
            dma_wait: f("dma_wait")?,
            attn_partial: f("attn_partial")?,
            attn_merge: f("attn_merge")?,
            qsa_score: f("qsa_score")?,
            attn_prep_r: f("attn_prep_r")?,
            kv_resolve: f("kv_resolve")?,
            seq_sel: f("seq_sel")?,
            kv_copy: f("kv_copy")?,
            emb_gather: f("emb_gather")?,
            hc_down_inj_v3: f("hc_down_inj_v3")?,
            hc_up_mix_v3: f("hc_up_mix_v3")?,
            w5_to_f16: f("w5_to_f16")?,
            kv_copy_q8: f("kv_copy_q8")?,
            kv_deq_rows: f("kv_deq_rows")?,
            kv_reset: f("kv_reset")?,
            kv_publish: f("kv_publish")?,
            kv_publish_rec: f("kv_publish_rec")?,
            qsa_score_r: f("qsa_score_r")?,
            qsa_index2_r: f("qsa_index2_r")?,
            ab_spin: f("ab_spin")?,
            topk32_part_rows: f("topk32_part_rows")?,
            topk32_merge_rows: f("topk32_merge_rows")?,
            ple_gate_rows: f("ple_gate_rows")?,
            ple_conv_rows: f("ple_conv_rows")?,
            qsa_score_g: f("qsa_score_g")?,
            qsa_select2_r: f(if std::env::var("BESPOKE_QSA_SEL").as_deref() == Ok("2") { "qsa_select2_r" } else { "qsa_select3_r" })?,
            attn_partial_gqa_r: f("attn_partial_gqa_r")?,
            attn_partial_gqa3: f("attn_partial_gqa3")?,
            attn_partial_gqa3_r: f("attn_partial_gqa3_r")?,
            attn_merge_r: f("attn_merge_r")?,
        };
        let s = &gpu.stream;
        let mut dense = HashMap::new();
        let mut exl3 = HashMap::new();
        // Phase G: the main model's non-expert tensors from the GGUF (the checkpoint's copies of them are skipped).
        let ggl = match crate::gguf::open()? {
            Some(g) => {
                let t0 = std::time::Instant::now();
                let wtype_of = |n: &str| ck.tensor(n).ok().and_then(|t| match t.dtype() {
                    Dtype::F16 => Some(0),
                    Dtype::BF16 => Some(1),
                    _ => None,
                });
                let mut l = crate::gguf::load(&g, &cfg, s, &wtype_of)?;
                // BESPOKE_GGUF_MTP: the MTP layer's dense tensors from unsloth's Q8_0 MTP GGUF (experts stay the checkpoint's).
                if let Ok(mp) = std::env::var("BESPOKE_GGUF_MTP") {
                    let gm = bespoke_sdk_weights::gguf::Gguf::open(&[std::path::PathBuf::from(&mp)])?;
                    crate::gguf::load_mtp(&gm, &cfg, s, &wtype_of, &mut l)?;
                    eprintln!("gguf: MTP dense tensors from {mp}");
                }
                eprintln!("gguf: {} linears, {} dense tensors, embedding {:?} ({:.1} s)", l.lin.len(), l.dense.len(), l.emb.1, t0.elapsed().as_secs_f64());
                Some(l)
            }
            None => None,
        };
        let gg_covers = |n: &str| ggl.as_ref().is_some_and(|l| l.covers.contains(n));
        // Every non-expert tensor goes to the device once.
        let mut packed = (0usize, 0usize, 0usize, 0usize);
        let mut names: Vec<String> = ck.names().cloned().collect();
        names.sort();
        for name in &names {
            if gg_covers(name) || name.strip_suffix(".trellis").is_some_and(|p| gg_covers(p)) {
                continue;
            }
            if ggl.is_some() && (name.ends_with(".suh") || name.ends_with(".svh") || name.ends_with(".mul1") || name.ends_with(".mcg"))
                && gg_covers(&format!("{}.trellis", name.rsplit_once('.').unwrap().0))
            {
                continue;
            }
            if name.contains(".mlp.experts.") || name == &format!("{P}.embed_tokens.weight") || name.contains(".visual.") || (name.starts_with("mtp") && !mtp_enabled(ck, &cfg)) {
                continue;
            }
            if let Some(prefix) = name.strip_suffix(".trellis") {
                exl3.insert(prefix.to_owned(), upload_exl3(gpu, &ck.exl3(prefix)?)?);
                continue;
            }
            if name.ends_with(".suh") || name.ends_with(".svh") || name.ends_with(".mul1") || name.ends_with(".mcg") {
                continue;
            }
            let t = ck.tensor(name)?;
            let wtype = match t.dtype() {
                Dtype::F16 => 0,
                Dtype::BF16 => 1,
                _ => continue, // int buffers etc.
            };
            let (data, shape) = (ck_u16(ck, name)?, t.shape().to_vec());
            // Hyper-connection mixing matrices in int8 per row (BESPOKE_HC_Q8=1): half the bytes per token and in VRAM.
            if std::env::var("BESPOKE_HC_Q8").as_deref() == Ok("1") && name.contains("hyper_connection") && shape.len() == 2 && shape[1] % 8 == 0 {
                let (out, inp) = (shape[0], shape[1]);
                let tof = |u: u16| -> f32 { if wtype == 0 { half::f16::from_bits(u).to_f32() } else { half::bf16::from_bits(u).to_f32() } };
                let mut bytes = vec![0u8; out * inp + out * 4];
                for r in 0..out {
                    let row = &data[r * inp..(r + 1) * inp];
                    let mx = row.iter().map(|&u| tof(u).abs()).fold(0f32, f32::max);
                    let sc = if mx > 0.0 { mx / 127.0 } else { 1.0 };
                    for (i, &u) in row.iter().enumerate() {
                        bytes[r * inp + i] = ((tof(u) / sc).round().clamp(-127.0, 127.0) as i8) as u8;
                    }
                    bytes[out * inp + r * 4..out * inp + r * 4 + 4].copy_from_slice(&sc.to_le_bytes());
                }
                let words: Vec<u16> = bytes.chunks(2).map(|c| u16::from_le_bytes([c[0], *c.get(1).unwrap_or(&0)])).collect();
                dense.insert(name.clone(), Dense { data: s.clone_htod(&words)?, wtype: 2, shape });
                continue;
            }
            // BESPOKE_HC_Q8=g: int8 with an f16 scale per 32 weights (wtype 3).
            if std::env::var("BESPOKE_HC_Q8").as_deref() == Ok("g") && name.contains("hyper_connection") && shape.len() == 2 && shape[1] % 32 == 0 {
                let (out, inp) = (shape[0], shape[1]);
                let tof = |u: u16| -> f32 { if wtype == 0 { half::f16::from_bits(u).to_f32() } else { half::bf16::from_bits(u).to_f32() } };
                let ng = out * inp / 32;
                let mut bytes = vec![0u8; out * inp + ng * 2];
                for g in 0..ng {
                    let blk = &data[g * 32..(g + 1) * 32];
                    let mx = blk.iter().map(|&u| tof(u).abs()).fold(0f32, f32::max);
                    let sc = half::f16::from_f32(if mx > 0.0 { mx / 127.0 } else { 1.0 });
                    let scf = sc.to_f32();
                    for (i, &u) in blk.iter().enumerate() {
                        bytes[g * 32 + i] = ((tof(u) / scf).round().clamp(-127.0, 127.0) as i8) as u8;
                    }
                    bytes[out * inp + g * 2..out * inp + g * 2 + 2].copy_from_slice(&sc.to_bits().to_le_bytes());
                }
                let words: Vec<u16> = bytes.chunks(2).map(|c| u16::from_le_bytes([c[0], *c.get(1).unwrap_or(&0)])).collect();
                dense.insert(name.clone(), Dense { data: s.clone_htod(&words)?, wtype: 3, shape });
                continue;
            }
            // Lossless packing (wtype 5, WORKPLAN D.S.W0c / W0d): the hyper-connection matrices, the routers, the PLE
            // projections, the GDN a / b gates and the shared-expert gates hold bf16 values; 13.25 bits instead of 16,
            // bit-identical. Opt-in (BESPOKE_HC_PACK=1): gated 2026-11-14, identical fingerprints, −250 MB VRAM, but
            // decode ~0.3 ms per round slower (the HC kernels are latency-bound); re-measure after W0e.
            if wtype == 0 && shape.len() == 2 && pack13_name(name) && std::env::var("BESPOKE_HC_PACK").as_deref() == Ok("1") {
                if let Some(w) = pack13(&data, wtype, shape[0], shape[1]) {
                    packed.0 += 1;
                    packed.1 += data.len() * 2;
                    packed.2 += w.len() * 2;
                    dense.insert(name.clone(), Dense { data: s.clone_htod(&w)?, wtype: 5, shape });
                    continue;
                }
                packed.3 += 1;
            }
            dense.insert(name.clone(), Dense { data: s.clone_htod(&data)?, wtype, shape });
        }
        let (gg_lin, gg_emb_t) = match ggl {
            Some(l) => {
                dense.extend(l.dense);
                (l.lin, Some(l.emb))
            }
            None => (HashMap::new(), None),
        };
        // D.S.W11 G2: in_proj_a + in_proj_b of each GDN layer concatenated (rows a then b) for one decode / verify GEMV;
        // prefill keeps the separate tensors (unchanged GEMM shapes). BESPOKE_GDN_AB=0: off.
        if std::env::var("BESPOKE_GDN_AB").as_deref() != Ok("0") {
            let names: Vec<String> = dense.keys().filter(|n| n.ends_with(".in_proj_a.weight")).cloned().collect();
            for an in names {
                let bn = an.replace(".in_proj_a.weight", ".in_proj_b.weight");
                let (Some(da), Some(db)) = (dense.get(&an), dense.get(&bn)) else { continue };
                if !matches!(da.wtype, 0 | 1) || db.wtype != da.wtype || da.shape != db.shape || da.shape.len() != 2 {
                    continue;
                }
                let (out, inp) = (da.shape[0], da.shape[1]);
                let mut m = s.alloc_zeros::<u16>(2 * out * inp)?;
                s.memcpy_dtod(&da.data, &mut m.slice_mut(0..out * inp))?;
                s.memcpy_dtod(&db.data, &mut m.slice_mut(out * inp..2 * out * inp))?;
                let wtype = da.wtype;
                dense.insert(an.replace(".in_proj_a.weight", ".in_proj_ab.weight"), Dense { data: m, wtype, shape: vec![2 * out, inp] });
            }
        }
        // D.S.W10 M3 / neon #5: the router and the shared-expert gate of each MoE layer concatenated (512 + 1 rows,
        // f16 / bf16) for one GEMV; in GGUF gq mode both moe_gq and prefill read gate_sg directly, so dropping the
        // 48 main-layer separate tensors frees ~120 MiB VRAM (~58 extra resident expert slots at every depth).
        // BESPOKE_ROUTER_SG=0: off; BESPOKE_GQ_GATE_SG=0: keep separate tensors for moe_gq.
        let drop_sep_gate = !gg_lin.is_empty() && crate::gguf::gq_on() && std::env::var("BESPOKE_GQ_GATE_SG").as_deref() != Ok("0");
        if std::env::var("BESPOKE_ROUTER_SG").as_deref() != Ok("0") {
            let names: Vec<String> = dense.keys().filter(|n| n.ends_with(".mlp.gate.weight")).cloned().collect();
            let main_pfx = format!("{P}.layers.");
            for gn in names {
                let sn = gn.replace(".mlp.gate.weight", ".mlp.shared_expert_gate.weight");
                let (Some(dg), Some(dsg)) = (dense.get(&gn), dense.get(&sn)) else { continue };
                if !matches!(dg.wtype, 0 | 1) || dsg.wtype != dg.wtype || dg.shape.len() != 2 || dsg.shape.len() != 2 || dg.shape[1] != dsg.shape[1] {
                    continue;
                }
                let (o1, o2, inp) = (dg.shape[0], dsg.shape[0], dg.shape[1]);
                let mut m = s.alloc_zeros::<u16>((o1 + o2) * inp)?;
                s.memcpy_dtod(&dg.data, &mut m.slice_mut(0..o1 * inp))?;
                s.memcpy_dtod(&dsg.data, &mut m.slice_mut(o1 * inp..(o1 + o2) * inp))?;
                let wtype = dg.wtype;
                dense.insert(gn.replace(".mlp.gate.weight", ".mlp.gate_sg.weight"), Dense { data: m, wtype, shape: vec![o1 + o2, inp] });
                if drop_sep_gate && gn.starts_with(&main_pfx) {
                    dense.remove(&gn);
                    dense.remove(&sn);
                }
            }
        }
        if packed.0 + packed.3 > 0 {
            eprintln!("dense packing (wtype 5): {} tensors {:.0} -> {:.0} MiB, {} left as is", packed.0, packed.1 as f64 / 1048576.0,
                      packed.2 as f64 / 1048576.0, packed.3);
        }
        let mut dvocab = None;
        if mtp_enabled(ck, &cfg) {
            if let Ok(path) = std::env::var("BESPOKE_MTP_DHEAD") {
                let raw = std::fs::read(&path)?;
                // BDH1: int8, BDH4: int4 (L-086), f16 scale per 32 weights.
                ensure!(raw.len() >= 12 && (&raw[..4] == b"BDH1" || &raw[..4] == b"BDH4"), "{path}: not a draft head");
                let q4 = &raw[..4] == b"BDH4";
                let m = u32::from_le_bytes(raw[4..8].try_into().unwrap()) as usize;
                let inp = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
                let qb = if q4 { m * inp / 2 } else { m * inp };
                ensure!(inp == cfg.hidden_size && raw.len() == 12 + 4 * m + qb + m * inp / 32 * 2, "{path}: size");
                let ids: Vec<i32> = raw[12..12 + 4 * m].chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                let bytes = &raw[12 + 4 * m..];
                let words: Vec<u16> = bytes.chunks(2).map(|c| u16::from_le_bytes([c[0], *c.get(1).unwrap_or(&0)])).collect();
                dense.insert("mtp.draft_head".into(), Dense { data: s.clone_htod(&words)?, wtype: if q4 { 4 } else { 3 }, shape: vec![m, inp] });
                eprintln!("mtp: draft head over {m} tokens ({:.1} MiB)", bytes.len() as f64 / 1048576.0);
                dvocab = Some(ids);
            }
        }
        let mut layers = vec![];
        let nlx = n_layers_x(ck, &cfg);
        // Attention KV / indexer keys sized for kv_cap positions (grown on demand up to max_ctx, `ensure_kv`): unused
        // context does not take VRAM from the expert cache.
        let kv_init: usize = std::env::var("BESPOKE_KV_INIT").ok().and_then(|v| v.parse().ok()).unwrap_or(16384);
        let ratio = cfg.indexer_compress_ratio;
        let kv_cap = kv_init.min(max_ctx).div_ceil(ratio) * ratio;
        // KV streaming (Phase K, Strata's --kv-resident): BESPOKE_KV_RESIDENT=N cells of each attention layer stay in
        // VRAM (a page cache), the whole K / V in pinned RAM; 0 / unset: everything in VRAM. A context of N cells or
        // fewer is not streamed. The pool holds at least the distinct pages of an 8-row verify window and the resolve
        // block's 1,024 slots.
        let kv_res: usize = std::env::var("BESPOKE_KV_RESIDENT").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let kv_stream = kv_res > 0 && max_ctx > kv_res;
        let kvp = cfg.num_key_value_heads * cfg.head_dim;
        let vram8 = kv_stream && kv_vram8();
        kvv8_set(&module, &gpu.stream, vram8)?;
        if vram8 {
            eprintln!("[kv] VRAM page pools hold q8 records ({} B per cell instead of {})", kvq_rec(&cfg), kvp * 2);
        }
        let (kv_slots, kv_cells) = if kv_stream {
            ensure!(ratio == KVP, "KV streaming pages are {KVP} cells; indexer_compress_ratio is {ratio}");
            ensure!(max_ctx < 1 << 24, "KV streaming needs a finite max context");
            let max_sel = cfg.indexer_budget + ratio;
            (kv_res.div_ceil(KVP).max(1024).max(8 * (max_sel / KVP + 2)), max_ctx.div_ceil(KVP) * KVP)
        } else {
            (0, 0)
        };
        for l in 0..nlx {
            let attn = is_attn(&cfg, l);
            let ch = 2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim + cfg.linear_num_value_heads * cfg.linear_value_head_dim;
            let max_ctx = kv_cap;
            // cuda L-185 (WORKPLAN P2): the MTP draft layer reads a dense window of mtp_dense_window() cells; Strata's
            // drafter keeps a ring of window + 4 · max_t + 64 cells. A pool of exactly the window overflowed past 32k
            // (whole-pool resolves, evictions, masked pages): the draft layer's pool holds the window plus that slack.
            let kv_slots = if l >= cfg.num_hidden_layers && mtp_dense_window() > 0 {
                kv_slots.max((mtp_dense_window() + 4 * 8 + 64).div_ceil(KVP) + 64)
            } else {
                kv_slots
            };
            let kv = if vram8 { (kv_slots * KVP * kvq_rec(&cfg)).div_ceil(2) } else if kv_stream { kv_slots * KVP * kvp } else { max_ctx * kvp };
            let kvs = if attn && kv_stream {
                let n_blocks = kv_cells / KVP;
                let map = s.alloc_zeros::<i32>(KV_CTL + n_blocks + 5 * kv_slots)?;
                // Pinned on demand from the first 64k cells (or kv_cap); grown by ensure_kv.
                // q8 KV: the host copy holds per-cell records (WORKPLAN Q.2).
                let kv_cell = if kv_q8() { kvq_rec(&cfg) } else { kvp * 2 };
                Some(KvStream::reserve(kv_cells, kv_cap.max(65536), kv_cell, cfg.indexer_head_dim * 4, map, n_blocks, kv_slots)?)
            } else {
                None
            };
            layers.push(LayerState {
                kvs,
                conv: (!attn).then(|| s.alloc_zeros::<f32>(ch * 3)).transpose()?,
                s: (!attn)
                    .then(|| s.alloc_zeros::<f32>(cfg.linear_num_value_heads * cfg.linear_key_head_dim * cfg.linear_value_head_dim))
                    .transpose()?,
                kcache: attn.then(|| s.alloc_zeros::<f16>(kv)).transpose()?,
                vcache: attn.then(|| s.alloc_zeros::<f16>(kv)).transpose()?,
                // Streamed layers keep their raw keys in RAM (KvStream::host_raw).
                raw_keys: (attn && !kv_stream).then(|| s.alloc_zeros::<f32>(max_ctx * cfg.indexer_head_dim)).transpose()?,
                block_keys: attn.then(|| s.alloc_zeros::<f32>(bk_words(max_ctx, cfg.indexer_compress_ratio, cfg.indexer_head_dim))).transpose()?,
            });
        }
        if kv_stream {
            for st in &mut layers {
                if let Some(kv) = st.kvs.as_mut() {
                    let (nb, ns) = (kv.n_blocks as i32, kv.n_slots as i32);
                    let mut b = s.launch_builder(&k.kv_reset);
                    b.arg(&mut kv.map).arg(&nb).arg(&ns);
                    unsafe { b.launch(grid(128, 256, 0))? };
                }
            }
            let n = layers.iter().filter(|st| st.kvs.is_some()).count();
            let page = KVP * kvp * 2 * 2;
            eprintln!(
                "[kv] streaming {n} attention layers: {} cells resident each ({} pages, {:.0} MiB VRAM in all), host copy {} cells ({:.2} GiB reserved in all, incl. indexer raw keys; pinned as the context grows)",
                kv_slots * KVP,
                kv_slots,
                (n * kv_slots * page) as f64 / 1048576.0,
                kv_cells,
                (n * kv_cells * (kvp * 2 * 2 + cfg.indexer_head_dim * 4)) as f64 / (1u64 << 30) as f64
            );
        }
        // G.S1: static downs of oversized GGUF layers (before the cache takes what is left).
        let gg_dn: Vec<Option<CudaSlice<u8>>> = (0..store.gg_layers.len())
            .map(|l| -> Result<Option<CudaSlice<u8>>> {
                if !store.gg_dn_static[l] {
                    return Ok(None);
                }
                let gl = store.gg_layers[l].unwrap();
                let db = gl.dn_row_bytes * cfg.hidden_size;
                let mut v = vec![0u8; db * cfg.num_experts];
                for e in 0..cfg.num_experts {
                    let src = unsafe { std::slice::from_raw_parts(store.host.add(store.ranges[l][e].0 + 2 * gl.gate_bytes), db) };
                    v[e * db..(e + 1) * db].copy_from_slice(src);
                }
                Ok(Some(s.clone_htod(&v)?))
            })
            .collect::<Result<_>>()?;
        // Expert cache: whatever VRAM is left after weights and state, minus a margin.
        let (free, _) = cudarc::driver::result::mem_get_info()?;
        let margin = std::env::var("BESPOKE_MARGIN_MIB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1536) << 20;
        // GGUF (G.S): verify windows dedup into ~25+ unique experts per layer; 160 staging slots per step overflowed into
        // zero-copy reads (cuda L-130): 320 by default there.
        let n_stage: usize = std::env::var("BESPOKE_N_STAGE").ok().and_then(|v| v.parse().ok())
            .unwrap_or(if store.gg_layers.iter().any(|g| g.is_some()) { 320 } else { 160 });
        let stage = s.alloc_zeros::<u8>(n_stage * store.max_expert_bytes)?;
        let stage_ptr = {
            use cudarc::driver::DevicePtr;
            stage.device_ptr(&s).0
        };
        {
            use cudarc::driver::DevicePtr;
            dbg_va("stage", stage.device_ptr(&s).0, n_stage * store.max_expert_bytes);
        }
        let budget = expert_budget.min(free.saturating_sub(margin + n_stage * store.max_expert_bytes));
        let mut cache = ExpertCache::new(gpu, store.max_expert_bytes, budget)?;
        if std::env::var("BESPOKE_ADAPT").as_deref() == Ok("1") || cache.strata {
            cache.enable_adapt(gpu)?;
        }
        // D.S.W10 M4: admissions relabel staging slots instead of copying them (BESPOKE_STAGE_RELABEL=0: copies; off with
        // the DMA pump, which addresses the staging allocation directly).
        let relabel = std::env::var("BESPOKE_STAGE_RELABEL").as_deref() != Ok("0") && std::env::var("BESPOKE_STAGE_DMA").as_deref() != Ok("1");
        cache.attach_stage(gpu, stage_ptr, n_stage, relabel)?;
        let stage_tab_dev = s.clone_htod(&cache.stage_addrs())?;
        if mtp_enabled(ck, &cfg) {
            let f: f64 = std::env::var("BESPOKE_MTP_BOOST").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0);
            if f != 1.0 {
                cache.boost = Some((cfg.num_hidden_layers, f));
            }
        }
        eprintln!("expert cache: {} slots of {:.2} MiB ({:.1} GiB)", cache.slots(), store.max_expert_bytes as f64 / 1048576.0, (cache.slots() * store.max_expert_bytes) as f64 / (1u64 << 30) as f64);
        let ple_hist = s.alloc_zeros::<f32>(cfg.hc_count * cfg.hidden_size * (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size)?;
        if std::env::var("BESPOKE_GEMV").as_deref() != Ok("3") {
            let all_mul1 = exl3.values().all(|d| d.cb == 2)
                && store.descs.iter().zip(&store.gg_layers).filter(|(_, g)| g.is_none()).flat_map(|(d, _)| d.iter().flatten()).all(|d| d.cb == 2);
            ensure!(all_mul1, "the default GEMV (v9) needs mul1-codebook weights everywhere; set BESPOKE_GEMV=3");
        }
        let mut names: Vec<&String> = exl3.keys().collect();
        names.sort();
        let all: Vec<Desc> = names.iter().map(|n| desc_of(gpu, &exl3[*n])).collect();
        let exl3_idx: HashMap<String, usize> = names.iter().enumerate().map(|(i, n)| ((*n).clone(), i)).collect();
        let exl3_desc = s.clone_htod(&desc_bytes(&all))?;
        let exl3_desc_host = all.clone();
        // Each dense descriptor replicated 8 times (multi-row calls take the first T copies).
        let rep: Vec<Desc> = all.iter().flat_map(|d| std::iter::repeat_n(*d, 8)).collect();
        let exl3_rep = s.clone_htod(&desc_bytes(&rep))?;
        // D.S.W11 G2: per GDN layer a 2-entry table [in_proj_qkv, in_proj_z] for one count-2 launch (same splits).
        let mut qz_desc = HashMap::new();
        for l in 0..cfg.num_hidden_layers {
            let p = format!("{}.linear_attn", layer_name(&cfg, l));
            let (qn, zn) = (format!("{p}.in_proj_qkv"), format!("{p}.in_proj_z"));
            if let (Some(&iq), Some(&iz)) = (exl3_idx.get(&qn), exl3_idx.get(&zn)) {
                qz_desc.insert(l, s.clone_htod(&desc_bytes(&[exl3_desc_host[iq], exl3_desc_host[iz]]))?);
            }
        }
        let moe_slot = MOE_SLOT_DESCS * std::mem::size_of::<Desc>();
        let moe_dev = s.alloc_zeros::<u8>(moe_slot * nlx)?;
        let (nl, ne) = (nlx, cfg.num_experts);
        let sdesc: Vec<Desc> = store.descs.iter().flatten().flat_map(|d| d.iter().copied()).collect();
        let sdesc_dev = s.clone_htod(&desc_bytes(&sdesc))?;
        let ranges: Vec<u64> = store.ranges.iter().flatten().map(|r| r.0 as u64).collect();
        let range_dev = s.clone_htod(&ranges)?;
        let mut shared = vec![];
        for l in 0..nl {
            for pn in ["gate_proj", "up_proj", "down_proj"] {
                let n = format!("{}.mlp.shared_expert.{pn}", layer_name(&cfg, l));
                // GGUF layers run their shared expert through `lin` (moe_gg): placeholder descriptor.
                if store.gg_layers.get(l).is_some_and(|g| g.is_some()) {
                    shared.push(Desc::default());
                    continue;
                }
                shared.push(desc_of(gpu, exl3.get(&n).ok_or_else(|| anyhow!("{n} not loaded"))?));
            }
        }
        let shared_dev = s.clone_htod(&desc_bytes(&shared))?;
        let mut resid_host = vec![-1i32; nl * ne];
        if mtp_enabled(ck, &cfg) && std::env::var("BESPOKE_MTP_PIN").as_deref() == Ok("1") {
            let n = cache.pin_layer(gpu, &store, cfg.num_hidden_layers, &mut resid_host, ne)?;
            eprintln!("expert cache: MTP layer pinned, {n} slots ({:.0} MiB)", (n * store.max_expert_bytes) as f64 / 1048576.0);
        }
        // D.S.W13 A5b: preload the expert cache from a decode profile (BESPOKE_CACHE_PROFILE, lines `layer expert
        // score`, written by BESPOKE_CACHE_PROFILE_OUT): the cold first reply otherwise runs ~48 rounds at 2–10× round
        // time (cuda LOG L-124). Scores enter the history scaled to ≤ 1 (about one hit), so live use overrides them.
        if let Ok(path) = std::env::var("BESPOKE_CACHE_PROFILE") {
            let t0 = std::time::Instant::now();
            let text = std::fs::read_to_string(&path).map_err(|e| anyhow!("cache profile {path}: {e}"))?;
            let rows: Vec<(usize, usize, f64)> = text.lines().filter_map(|l: &str| {
                let mut it = l.split_whitespace();
                Some((it.next()?.parse().ok()?, it.next()?.parse().ok()?, it.next()?.parse().ok()?))
            }).filter(|r: &(usize, usize, f64)| r.0 < nl && r.1 < ne && r.2 > 0.0).collect();
            let top = rows.iter().map(|r| r.2).fold(0.0f64, f64::max);
            for &(l, e, sc) in &rows {
                if resid_host[l * ne + e] < 0 {
                    cache.hist.insert((l, e), sc / top);
                }
            }
            let n = cache.refill(gpu, &store, &mut resid_host, ne, nl)?;
            s.synchronize()?;
            eprintln!("expert cache: preloaded {n} of {} profiled experts from {path} in {:.0} ms", rows.len(), t0.elapsed().as_secs_f64() * 1e3);
        }
        // WORKPLAN A-S: Strata's cache policy - the MTP layer pinned (Strata's drafter keeps its experts resident apart
        // from the cache), the rest filled in the rank order of Strata's profile (STRP v1: header u32 version, layers,
        // experts, slots, ranked; then (u16 layer, u16 expert) pairs, hottest first).
        if cache.strata {
            let t0 = std::time::Instant::now();
            let path = std::env::var("BESPOKE_CACHE_STRP").map_err(|_| anyhow!("BESPOKE_CACHE_POLICY=strata needs BESPOKE_CACHE_STRP"))?;
            let b = std::fs::read(&path).map_err(|e| anyhow!("strata profile {path}: {e}"))?;
            let u = |i: usize| u32::from_le_bytes(b[4 + 4 * i..8 + 4 * i].try_into().unwrap()) as usize;
            ensure!(b.len() >= 24 && &b[..4] == b"STRP" && u(0) == 1, "strata profile {path}: not an STRP v1 file");
            ensure!(u(1) == cfg.num_hidden_layers && u(2) == ne, "strata profile {path}: {}x{} for a {}x{} model", u(1), u(2), cfg.num_hidden_layers, ne);
            let n = u(4);
            ensure!(b.len() >= 24 + 4 * n, "strata profile {path}: truncated");
            let p16 = |i: usize| u16::from_le_bytes([b[i], b[i + 1]]) as usize;
            cache.rank = (0..n).map(|i| (p16(24 + 4 * i), p16(26 + 4 * i))).filter(|&(l, e)| l < cfg.num_hidden_layers && e < ne).collect();
            cache.n_main = cfg.num_hidden_layers;
            cache.usage = vec![0.0; nl * ne];
            let mtp = mtp_enabled(ck, &cfg);
            // Strata's sized slots (BESPOKE_CACHE_SIZED=0: uniform): each slot carved to its layer's expert size, in
            // fill order (the pinned MTP layer, then the profile's rank order)
            if std::env::var("BESPOKE_CACHE_SIZED").as_deref() != Ok("0") && cache.map.is_empty() {
                let size: Vec<usize> = store.ranges.iter().map(|r| r.iter().map(|x| x.1).max().unwrap_or(0)).collect();
                let order: Vec<usize> = (0..if mtp { ne } else { 0 }).map(|_| cfg.num_hidden_layers).chain(cache.rank.iter().map(|r| r.0)).collect();
                let (before, n) = (cache.n_base, cache.relayout_sized(gpu, &size, &order)?);
                eprintln!("expert cache: sized slots, {before} -> {n} slots in the same {:.1} GiB", cache.chunk_bytes.iter().sum::<usize>() as f64 / (1u64 << 30) as f64);
            } else {
                eprintln!("expert cache: sized slots skipped (BESPOKE_CACHE_SIZED {:?}, {} entries already mapped)", std::env::var("BESPOKE_CACHE_SIZED").ok(), cache.map.len());
            }
            if mtp && resid_host[cfg.num_hidden_layers * ne..].iter().any(|&r| r < 0) {
                cache.pin_layer(gpu, &store, cfg.num_hidden_layers, &mut resid_host, ne)?;
            }
            let k = cache.fill_ranked(gpu, &store, &mut resid_host, ne)?;
            s.synchronize()?;
            eprintln!("expert cache: Strata policy, {k} experts filled from {n} ranked in {path} ({:.0} ms)", t0.elapsed().as_secs_f64() * 1e3);
        }
        let resid_dev = s.clone_htod(&resid_host)?;
        let route_idx = s.alloc_zeros::<i32>(nl * cfg.num_experts_per_tok)?;
        let route_all = s.alloc_zeros::<i32>(nl * 8 * cfg.num_experts_per_tok)?;
        let rec_all = s.alloc_zeros::<i32>(nl * 8 * cfg.num_experts_per_tok)?;
        let pred_idx = s.alloc_zeros::<i32>(nl * cfg.num_experts_per_tok)?;
        let pred_w = s.alloc_zeros::<f32>(nl * cfg.num_experts_per_tok)?;
        let route_w = s.alloc_zeros::<f32>(nl * cfg.num_experts_per_tok)?;
        let lens: Vec<u64> = store.ranges.iter().flatten().map(|r| r.1 as u64).collect();
        let range_len_dev = s.clone_htod(&lens)?;
        let stage_ctr = s.alloc_zeros::<i32>(1)?;
        let stage_rec = s.alloc_zeros::<i32>(nl * cfg.num_experts_per_tok)?;
        let pin = |bytes: usize| -> Result<*mut std::ffi::c_void> {
            let mut p: *mut std::ffi::c_void = std::ptr::null_mut();
            let r = unsafe { cudarc::driver::sys::cuMemHostAlloc(&mut p, bytes, 0) };
            ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "pinned staging: {r:?}");
            Ok(p)
        };
        // D.S.W0b: embedding table pinned + device-mapped (1.27 GB host RAM, no VRAM), gathered on the device.
        let (emb_tab, emb_bf16) = if let Some((d, _, _)) = gg_emb_t {
            (d, -1)
        } else if std::env::var("BESPOKE_EMB_GPU").as_deref() != Ok("0") {
            let t = ck.tensor(&format!("{P}.embed_tokens.weight"))?;
            let bf = match t.dtype() {
                Dtype::BF16 => 1,
                Dtype::F16 => 0,
                d => anyhow::bail!("embedding dtype {d:?}"),
            };
            let bytes = t.data();
            let mut p: *mut std::ffi::c_void = std::ptr::null_mut();
            let r = unsafe { cudarc::driver::sys::cuMemHostAlloc(&mut p, bytes.len(), 0x01 | 0x02) };
            ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "embedding table pin: {r:?}");
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), p as *mut u8, bytes.len()) };
            let mut d: cudarc::driver::sys::CUdeviceptr = 0;
            let r = unsafe { cudarc::driver::sys::cuMemHostGetDevicePointer_v2(&mut d, p, 0) };
            ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "embedding table map: {r:?}");
            (d, bf)
        } else {
            (0u64, 0i32)
        };
        let prm_host = pin(64)? as *mut i32;
        let emb_host = pin(cfg.hc_count * cfg.hidden_size * 4)? as *mut f32;
        let ng_host = pin(cfg.ple_embed_dim * 4)? as *mut f32;
        let prm_dev = s.alloc_zeros::<i32>(16)?;
        let emb_dev = s.alloc_zeros::<f32>(cfg.hc_count * cfg.hidden_size)?;
        let ng_dev = s.alloc_zeros::<f32>(cfg.ple_embed_dim)?;
        let logits_dev = s.alloc_zeros::<f32>(cfg.vocab_size)?;
        let emb_m_host = pin(8 * cfg.hc_count * cfg.hidden_size * 4)? as *mut f32;
        let ng_m_host = pin(8 * cfg.ple_embed_dim.max(1) * 4)? as *mut f32;
        let prm_m_host = pin(8 * 8 * 4)? as *mut i32;
        let (ple_flag, ple_flag_dev) = {
            let mut p: *mut std::ffi::c_void = std::ptr::null_mut();
            let r = unsafe { cudarc::driver::sys::cuMemHostAlloc(&mut p, 64, cudarc::driver::sys::CU_MEMHOSTALLOC_DEVICEMAP | cudarc::driver::sys::CU_MEMHOSTALLOC_PORTABLE) };
            ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "PLE flag: {r:?}");
            unsafe { std::ptr::write_volatile(p as *mut i32, 0) };
            let mut d: cudarc::driver::sys::CUdeviceptr = 0;
            let r = unsafe { cudarc::driver::sys::cuMemHostGetDevicePointer_v2(&mut d, p, 0) };
            ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "PLE flag device pointer: {r:?}");
            (p as *mut i32, d)
        };
        let emb_m_dev = s.alloc_zeros::<f32>(8 * cfg.hc_count * cfg.hidden_size)?;
        let ng_m_dev = s.alloc_zeros::<f32>(8 * cfg.ple_embed_dim.max(1))?;
        let prm_m_dev = s.alloc_zeros::<i32>(8 * 8)?;
        let logits_m_dev = s.alloc_zeros::<f32>(8 * cfg.vocab_size)?;
        let hs_m_dev = s.alloc_zeros::<f32>(8 * cfg.hc_count * cfg.hidden_size)?;
        let last_hs = s.alloc_zeros::<f32>(cfg.hc_count * cfg.hidden_size)?;
        Ok(Engine {
            prm_dev,
            prm_host,
            kv_tm: vec![],
            kv_last: vec![],
            gemv_cnt: gpu.stream.alloc_zeros::<i32>(256 * 2048)?,
            kv_pf: None,
            kv_pf_end: 0,
            kv_pre: None,
            emb_host,
            emb_dev,
            ng_host,
            ng_dev,
            logits_dev,
            last_hs,
            snaps: vec![],
            dvocab,
            pf_warm_next: None,
            pf_warming: None,
            pf_next_ids: None,
            pf_next_rows: None,
            pf_ck: vec![],
            pf_row_abs: 0,
            xfer: std::ptr::null_mut(),
            xfer_t: (0.0, 0.0),
            exl3_desc_host,
            exl3_rep,
            emb_m_host,
            ng_m_host,
            prm_m_host,
            ple_flag,
            ple_flag_dev,
            ple_ctr: 0,
            ple_defer: false,
            emb_m_dev,
            ng_m_dev,
            prm_m_dev,
            logits_m_dev,
            cands_host: 0,
            cands_dev: 0,
            hs_m_dev,
            graphs_m: HashMap::new(),
            graphs_rb: HashMap::new(),
            cache_pending: None,
            spec_snap: None,
            spec_gdn_in: HashMap::new(),
            spec_ple_hs: None,
            g_terms: None,
            g_ptrs: None,
            gdn_pending: None,
            spec_last: (0, 0),
            spec_toks: vec![],
            mtp_pend: None,
            pf_pool: None,
            graphs: std::array::from_fn(|_| None),
            graphs_mtp: std::array::from_fn(|_| None),
            mtp_mode: 0,
            draft_pfull: None,
            cands_mode: false,
            last_cands: vec![],
            mtp_pick_i: s.alloc_zeros::<i32>(1)?,
            mtp_pick_f: s.alloc_zeros::<f32>(1)?,
            pick_host: pin(8)? as *mut u32,
            emb_tab,
            emb_bf16,
            gg_k: if gg_emb_t.is_some() {
                let m = gpu.ctx.load_module(Ptx::from_binary(cubins::GGUF.to_vec()))?;
                Some(crate::gguf::GgKernels::load(&m)?)
            } else {
                None
            },
            gg_lin,
            gg_wts: None,
            gg_cpu: if store.gg_layers.iter().any(|x| x.is_some()) && crate::gguf::gq_on() && crate::gg_cpu::cpu_cap() > 0 {
                Some(crate::gg_cpu::GgCpu::start(&s, store, &cfg)?)
            } else {
                None
            },
            gg_emb: gg_emb_t.map(|(_, t, rb)| (t, rb)),
            gg_dn,
            gg_range: if store.gg_layers.iter().any(|x| x.is_some()) {
                let offs: Vec<u64> = store.ranges.iter().flat_map(|r| r.iter().map(|&(o, _)| o as u64)).collect();
                Some(s.clone_htod(&offs)?)
            } else {
                None
            },
            mtp_tk_ids: s.alloc_zeros::<i32>(32)?,
            mtp_tk_vals: s.alloc_zeros::<f32>(32)?,
            dpub_host: 0,
            dpub_dev: 0,
            dpub_ctr: s.alloc_zeros::<u32>(1)?,
            dpub_want: 0,
            prefill_k: Some(crate::prefill::PrefillKernels::load(&gpu.ctx)?),
            pf_want: None,
            pf_off: 0,
            pf_wcache: std::cell::RefCell::new((HashMap::new(), 0)),
            pf_w16: std::cell::RefCell::new((HashMap::new(), 0)),
            pf_gl: std::cell::RefCell::new(None),
            pf_x16: std::cell::RefCell::new(Vec::new()),
            pf_x16_on: std::cell::Cell::new(false),
            pf_qsa: std::cell::RefCell::new(None),
            pf_rec_only: std::cell::Cell::new(false),
            gpu,
            // BESPOKE_COPY_PRIORITY=1 (G.S): the staging-copy stream at the highest priority, so its blocks start as soon as
            // it is launched instead of queueing behind the main stream's kernels (phase 1 waits for it).
            copy: if std::env::var("BESPOKE_COPY_PRIORITY").as_deref() == Ok("1") {
                let (_least, greatest) = cudarc::driver::result::stream::get_priority_range()?;
                gpu.ctx.new_stream_with_priority(greatest)?
            } else {
                gpu.ctx.new_stream()?
            },
            sh_stream: gpu.ctx.new_stream()?,
            mix_stream: gpu.ctx.new_stream()?,
            st_over: std::cell::RefCell::new(None),
            pf_up: std::cell::RefCell::new(crate::upload::HtodRing::new()),
            copy_tail: std::cell::RefCell::new(None),
            store,
            exl3_desc,
            qz_desc,
            stage_tab_dev,
            cache_snap: None,
            elastic_fix: HashMap::new(),
            exl3_idx,
            moe_dev,
            sdesc_dev,
            range_dev,
            shared_dev,
            resid_dev,
            resid_host,
            route_idx,
            early_check: if std::env::var("BESPOKE_CPU_EARLY_CHECK").as_deref() == Ok("1") { Some(s.alloc_zeros::<u32>(2)?) } else { None },
            mix_ts: match std::env::var("BESPOKE_MIX_TS") {
                Ok(v) => Some(MixTs { buf: s.alloc_zeros::<u64>(2 * MTS_N)?, names: vec![], i: 0, every: v.parse().unwrap_or(256).max(1),
                                      steps: 0, sum: vec![vec![]; 9], win: vec![0; 9] }),
                Err(_) => None,
            },
            layer_ts: match std::env::var("BESPOKE_LAYER_TS") {
                Ok(v) => Some(LayerTs::new(&s, nl, cfg.num_hidden_layers, v.parse().unwrap_or(256).max(1))?),
                Err(_) => None,
            },
            route_all,
            rec_all,
            route_rows: 1,
            hess: if std::env::var("BESPOKE_HESS").as_deref() == Ok("1") {
                let (nl, h, i) = (cfg.num_hidden_layers, cfg.hidden_size, cfg.moe_intermediate_size);
                Some((s.alloc_zeros::<f32>(nl * h * h)?, s.alloc_zeros::<f32>(nl * i * i)?, vec![0u64; nl]))
            } else {
                None
            },
            dma: if std::env::var("BESPOKE_STAGE_DMA").as_deref() == Ok("1") {
                let d = crate::dma_pump::DmaPump::new(&gpu.ctx, &gpu.stream, store.host, store.ranges.clone(), cfg.num_experts, stage_ptr,
                                                      store.max_expert_bytes)?;
                d.set_addrs(&cache.stage_addrs());
                Some(d)
            } else {
                None
            },
            cpu_tier: match std::env::var("BESPOKE_CPU_TIER") {
                // BESPOKE_MAIN_CPUS=0,1 (N.5a): keep the engine's thread off the CPU tier's cores (BESPOKE_CPU_PIN), so a
                // spinning host thread never shares a core with a pool worker (each barrier waits for the slowest).
                _ if {
                    let m = bespoke_cpu::cpu_list_env("BESPOKE_MAIN_CPUS");
                    if !m.is_empty() && !bespoke_cpu::pin_current_thread_set(&m) {
                        eprintln!("BESPOKE_MAIN_CPUS: affinity not set");
                    }
                    false
                } => None,
                Ok(dir) if dir == "exl3" => Some(crate::cpu_tier::CpuTier::open_exl3(
                    &gpu.stream, store, n_layers_x(ck, &cfg), cfg.num_hidden_layers, cfg.num_experts, cfg.num_experts_per_tok, cfg.hidden_size,
                    std::env::var("BESPOKE_CPU_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(6),
                )?),
                Ok(dir) if !dir.is_empty() => Some(crate::cpu_tier::CpuTier::open(
                    &gpu.stream, std::path::Path::new(&dir), n_layers_x(ck, &cfg), cfg.num_hidden_layers, cfg.num_experts,
                    cfg.num_experts_per_tok, cfg.hidden_size,
                    std::env::var("BESPOKE_CPU_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(6),
                )?),
                _ => None,
            },
            stats: if std::env::var("BESPOKE_STATS").as_deref() == Ok("1") {
                let (nl, ne) = (cfg.num_hidden_layers, cfg.num_experts);
                Some((s.alloc_zeros::<f32>(nl * ne * cfg.hidden_size)?, s.alloc_zeros::<f32>(nl * ne * cfg.moe_intermediate_size)?, vec![0u64; nl * ne]))
            } else {
                None
            },
            stage_stats: std::env::var("BESPOKE_STAGE_STATS").ok().map(|v| ([0; 7], v.parse().unwrap_or(64).max(1), std::time::Instant::now())),
            route_trace: std::env::var("BESPOKE_ROUTE_TRACE").ok().and_then(|p| std::fs::OpenOptions::new().create(true).append(true).open(p).ok()).map(std::io::BufWriter::new),
            pred_idx,
            pred_w,
            pred_stats: [0; 4],
            route_hist: Default::default(),
            union_stats: [0; 2],
            route_w,
            stage,
            n_stage,
            stage_ctr,
            stage_rec,
            range_len_dev,
            _module: module,
            k,
            ck,
            cfg,
            ngram,
            dense,
            exl3,
            cache,
            layers,
            ple_hist,
            max_ctx,
            kv_cap,
            pos: 0,
            prof: std::env::var("BESPOKE_PROF").ok().map(|_| Default::default()),
            prof_t: std::time::Instant::now(),
            prof_ev: (std::env::var("BESPOKE_PROF").as_deref() == Ok("ev")).then(|| std::cell::RefCell::new((None, vec![]))),
        })
    }

    /// Charge the time since the last mark to `cat` (no-op unless profiling).
    /// BESPOKE_MIX_TS: the next stamp of the window's sequence, named `cat` (the names are taken at the first capture;
    /// every capture runs the same sequence).
    pub(crate) fn mts(&mut self, cat: &'static str) -> Result<()> {
        let Some(m) = self.mix_ts.as_mut() else { return Ok(()) };
        let slot = m.i;
        m.i += 1;
        if slot >= MTS_N {
            return Ok(());
        }
        if m.names.len() <= slot {
            m.names.push(cat);
        }
        let s = self.gpu.stream.clone();
        let sl = slot as i32;
        let mut b = s.launch_builder(&self.k.ts_mark);
        b.arg(&mut m.buf).arg(&sl).arg(&self.stage_ctr);
        unsafe { b.launch(grid(1, 1, 0))? };
        Ok(())
    }

    pub(crate) fn mark(&mut self, cat: &'static str) -> Result<()> {
        if self.prof_ev.is_some() {
            self.mark_ev(cat)?;
            if self.prof_ev.as_ref().unwrap().borrow().1.len() >= 512 {
                self.prof_flush()?;
            }
            return Ok(());
        }
        if self.prof.is_some() {
            self.gpu.stream.synchronize()?;
            let now = std::time::Instant::now();
            let dt = (now - self.prof_t).as_secs_f64() * 1e3;
            *self.prof.as_mut().unwrap().entry(cat).or_default() += dt;
            self.prof_t = now;
        }
        Ok(())
    }

    /// Event-mode mark usable from `&self` code (flushed by the next `mark`).
    pub(crate) fn mark_ev(&self, cat: &'static str) -> Result<()> {
        if let Some(c) = self.prof_ev.as_ref() {
            let e = self.gpu.stream.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?;
            c.borrow_mut().1.push((cat, e));
        }
        Ok(())
    }

    /// Fold pending profiling events into `prof` (event mode).
    pub fn prof_flush(&mut self) -> Result<()> {
        let Some(cell) = self.prof_ev.as_ref() else { return Ok(()) };
        let mut guard = cell.borrow_mut();
        let (last, evs) = &mut *guard;
        let prof = self.prof.get_or_insert_with(Default::default);
        for (cat, e) in evs.drain(..) {
            if let Some(l) = last.as_ref() {
                *prof.entry(cat).or_default() += l.elapsed_ms(&e)? as f64;
            }
            *last = Some(e);
        }
        Ok(())
    }

    fn d(&self, name: &str) -> Result<&Dense> {
        self.dense.get(name).ok_or_else(|| anyhow!("dense tensor {name} not loaded"))
    }

    /// y = W · x for a torch-layout dense weight.
    fn gemv(&self, name: &str, x: &CudaSlice<f32>) -> Result<CudaSlice<f32>> {
        let st = self.st();
        let w = self.d(name)?;
        let (out, inp) = (w.shape[0], w.shape.iter().skip(1).product::<usize>());
        let mut y = tmp::<f32>(&st, out)?;
        if w.wtype == 4 && inp % 32 == 0 && inp <= 4096 && std::env::var("BESPOKE_Q4_GEMV").as_deref() != Ok("0") {
            // int4 draft head (L-086): 16-byte loads, 4 rows a warp; 8 blocks a SM worth of warps.
            let (o, i) = (out as i32, inp as i32);
            let mut b = st.launch_builder(&self.k.gemv_q4);
            b.arg(&w.data).arg(x).arg(&mut y).arg(&o).arg(&i);
            let blocks = (82 * 8).min(out.div_ceil(32));
            unsafe { b.launch(grid(blocks, 256, ((inp / 32) * 33 * 4) as u32))? };
            return Ok(y);
        }
        ensure!(inp % 8 == 0, "{name}: in = {inp} not a multiple of 8");
        let (o, i) = (out as i32, inp as i32);
        // Few long rows: a block per row. Many rows: a warp per row.
        let whole: i32 = (out < 1024) as i32;
        let mut b = st.launch_builder(&self.k.gemv_rows);
        b.arg(&w.data).arg(&w.wtype).arg(x).arg(&mut y).arg(&o).arg(&i).arg(&whole);
        let blocks = if whole == 1 { out } else { out.div_ceil(8) };
        unsafe { b.launch(grid(blocks, 256, 0))? };
        Ok(y)
    }

    /// y[j] = W_j · x_j for `count` EXL3 linears of equal shape (descriptors on the device), x_j = x + j*x_stride.
    fn exl3_batch(&self, descs: &cudarc::driver::CudaView<u8>, count: usize, k: usize, n: usize, x: &CudaSlice<f32>, x_stride: usize) -> Result<CudaSlice<f32>> {
        if Self::fuse_rot() {
            let splits = self.exl3_splits(count, k, n);
            let mut part = tmp::<f32>(&self.gpu.stream, count * splits as usize * n)?;
            self.exl3_gemv_fused(descs, count, k, n, x, x_stride, 1, &mut part, splits, -1)?;
            return self.exl3_stage_out(descs, count, n, &part, splits);
        }
        let mut xr = tmp::<f32>(&self.gpu.stream, count * k)?;
        let (splits, mut part) = self.exl3_stage_in(descs, count, k, n, x, x_stride, &mut xr, -1)?;
        let mut y = tmp::<f32>(&self.gpu.stream, count * n)?;
        if self.gemv11_out(descs, count, n, &xr, &mut part, splits, -1, 1, &mut y)? {
            return Ok(y);
        }
        self.exl3_stage_gemv(descs, count, k, n, &xr, &mut part, splits, -1)?;
        self.exl3_stage_out_into(descs, count, n, &part, splits, &mut y, -1)?;
        Ok(y)
    }

    fn exl3_splits(&self, count: usize, k: usize, n: usize) -> i32 {
        let base = (n / 16) * count;
        // Target ~656 blocks (8 per SM); BESPOKE_SPLIT_TARGET overrides (kernel-shape experiments).
        let target: usize = std::env::var("BESPOKE_SPLIT_TARGET").ok().and_then(|v| v.parse().ok()).unwrap_or(656);
        let sp = (target.div_ceil(base)).clamp(1, (k / 16 / 4).max(1));
        // The fused-rotation GEMV splits on 128-block boundaries.
        (if Self::fuse_rot() { sp.min((k / 128).max(1)) } else { sp }) as i32
    }

    /// Expert GEMV k-splits override (experiment): BESPOKE_MOE_SPLITS.
    fn moe_splits() -> Option<i32> {
        std::env::var("BESPOKE_MOE_SPLITS").ok().and_then(|v| v.parse().ok())
    }

    /// D.S.W13 A3: decode / verify QSA scores in one pass over the block keys on a fixed grid (qsa_score_g;
    /// BESPOKE_QSA_G=1 until gated; otherwise the per-row kernels with kv_cap-sized grids).
    fn qsa_g() -> bool {
        // SD8: in-run arm 1 with BESPOKE_AB_FEATURE=qsag (capture-time choice: graphs are keyed by the arm)
        std::env::var("BESPOKE_QSA_G").as_deref() == Ok("1") || bespoke_cpu::ab_feature("qsag")
    }

    /// qsa_index v1 (heads in sequence, angles per head): BESPOKE_QSA_INDEX=1.
    fn qsa_index_old() -> bool {
        std::env::var("BESPOKE_QSA_INDEX").as_deref() == Ok("1")
    }

    /// MoE middle fused (gate / up rot_out + swiglu + down rot_in; v11 only). BESPOKE_MID_FUSE=0 off.
    /// Compacted phase 1 capacity per layer (D.S.W10 M1): BESPOKE_P1_MAX (default 8) with BESPOKE_P1_COMPACT=1; else
    /// the full-grid phase-1 launches.
    pub(crate) fn p1_max() -> usize {
        static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *V.get_or_init(|| {
            // Opt-in since the batch gate (L-117: exact, no measurable gain): BESPOKE_P1_COMPACT=1.
            if std::env::var("BESPOKE_P1_COMPACT").as_deref() != Ok("1") {
                return 0;
            }
            std::env::var("BESPOKE_P1_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(8).min(64)
        })
    }

    fn mid_fuse() -> bool {
        std::env::var("BESPOKE_MID_FUSE").as_deref() != Ok("0")
    }

    /// Input rotation fused into the GEMV: off by default (slower: every workgroup redoes the rotation; LOG L-017).
    fn fuse_rot() -> bool {
        std::env::var("BESPOKE_FUSE_ROT").as_deref() == Ok("1")
    }

    /// Fused input rotation + GEMV (batch_gemv4f): x rows are raw (x + (j / xdiv) * x_stride).
    #[allow(clippy::too_many_arguments)]
    fn exl3_gemv_fused(&self, descs: &cudarc::driver::CudaView<u8>, count: usize, k: usize, n: usize, x: &CudaSlice<f32>, x_stride: usize,
                       xdiv: usize, part: &mut CudaSlice<f32>, splits: i32, phase: i32) -> Result<()> {
        let s = &self.gpu.stream;
        let (xs, xd, ni) = (x_stride as i32, xdiv as i32, n as i32);
        let blocks_k = k / 128;
        let smem = (blocks_k.div_ceil(splits as usize) * 128 * 4) as u32;
        let mut b = s.launch_builder(&self.k.b_gemv_f);
        b.arg(descs).arg(x).arg(&xs).arg(&xd).arg(part).arg(&ni).arg(&splits).arg(&phase);
        let threads = if std::env::var("BESPOKE_GEMV").as_deref() == Ok("9w") { 256 } else { 128 };
        let cfg = LaunchConfig { grid_dim: ((n / 16) as u32, count as u32, splits as u32), block_dim: (threads, 1, 1), shared_mem_bytes: smem };
        unsafe { b.launch(cfg)? };
        Ok(())
    }

    /// Input rotation for entries of `phase` (-1: all); returns the split count and a partials buffer.
    #[allow(clippy::too_many_arguments)]
    fn exl3_stage_in(&self, descs: &cudarc::driver::CudaView<u8>, count: usize, k: usize, n: usize, x: &CudaSlice<f32>, x_stride: usize,
                     xr: &mut CudaSlice<f32>, phase: i32) -> Result<(i32, CudaSlice<f32>)> {
        let s = &self.gpu.stream;
        let (xs, ki) = (x_stride as i32, k as i32);
        let one = 1i32;
        if self.k.v11 {
            let zero = 0i32;
            let mut b = s.launch_builder(&self.k.rot_in_xb);
            b.arg(descs).arg(x).arg(&zero).arg(&xs).arg(&one).arg(xr).arg(&phase).arg(&one);
            let cfg = LaunchConfig { grid_dim: ((k / 128) as u32, count as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
            unsafe { b.launch(Self::rot_cfg(cfg))? };
        } else {
            let mut b = s.launch_builder(&self.k.b_rot_in);
            b.arg(descs).arg(x).arg(&xs).arg(xr).arg(&ki).arg(&phase).arg(&one);
            let cfg = LaunchConfig { grid_dim: ((k / 128) as u32, count as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
            unsafe { b.launch(cfg)? };
        }
        let splits = self.exl3_splits(count, k, n);
        Ok((splits, tmp::<f32>(s, count * splits as usize * n)?))
    }

    /// v11 GEMV with the output rotation fused into its last blocks (batch_gemv11o): y[j * T + r] = svh ∘ H128(sum of
    /// splits), bit-identical to gemv11 + batch_rot_out / rot_out_rows, one launch instead of two. false = not taken
    /// (pre-v11 kernels, > 256 descriptors, n % 128 != 0, or BESPOKE_GEMV_OUT=0): the caller runs the two kernels.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemv11_out(&self, descs: &cudarc::driver::CudaView<u8>, count: usize, n: usize, xr: &CudaSlice<f32>,
                             part: &mut CudaSlice<f32>, splits: i32, phase: i32, t: usize, y: &mut CudaSlice<f32>) -> Result<bool> {
        use cudarc::driver::DevicePtr;
        // Off by default (cuda LOG L-106: bit-identical but 2–3 % slower per round); BESPOKE_GEMV_OUT=1 on.
        if !self.k.v11 || count > 256 || n % 128 != 0 || std::env::var("BESPOKE_GEMV_OUT").as_deref() != Ok("1") {
            return Ok(false);
        }
        let s = &self.gpu.stream;
        let (ni, ti) = (n as i32, t as i32);
        let cnt = self.gemv_cnt.device_ptr(s).0;
        let mut b = s.launch_builder(&self.k.gemv11o);
        b.arg(descs).arg(xr).arg(part).arg(&ni).arg(&splits).arg(&phase).arg(&ti).arg(y).arg(&ni).arg(&cnt);
        let cfg = LaunchConfig { grid_dim: ((n / 16) as u32, count as u32, splits as u32), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        unsafe { b.launch(cfg)? };
        Ok(true)
    }

    /// Warp-per-chunk rotation kernels (rot_in_xb_w / rot_out_rows_w: 32-thread blocks, same grid). Bit-identical but no
    /// measurable gain end to end (L-111): opt-in BESPOKE_ROT_W=1.
    fn rot_w() -> bool {
        std::env::var("BESPOKE_ROT_W").as_deref() == Ok("1")
    }

    /// A rotation kernel's launch config: 32 threads per block for the warp-per-chunk kernels.
    fn rot_cfg(mut c: LaunchConfig) -> LaunchConfig {
        if Self::rot_w() {
            c.block_dim.0 = 32;
        }
        c
    }

    /// The v11-family GEMV for a launch shape (L-110): batch_gemv15 for the expert gate+up shape (several tensors, k >= 4n),
    /// batch_gemv16 otherwise. All bit-identical.
    fn gemv_k(&self, count: usize, k: usize, n: usize) -> &CudaFunction {
        if count > 1 && k >= 4 * n { &self.k.gemv_gu } else { &self.k.gemv11 }
    }

    #[allow(clippy::too_many_arguments)]
    fn exl3_stage_gemv(&self, descs: &cudarc::driver::CudaView<u8>, count: usize, k: usize, n: usize, xr: &CudaSlice<f32>,
                       part: &mut CudaSlice<f32>, splits: i32, phase: i32) -> Result<()> {
        let s = &self.gpu.stream;
        let (ki, ni) = (k as i32, n as i32);
        if self.k.v11 {
            let one = 1i32;
            let mut b = s.launch_builder(self.gemv_k(count, k, n));
            b.arg(descs).arg(xr).arg(part).arg(&ni).arg(&splits).arg(&phase).arg(&one);
            let cfg = LaunchConfig { grid_dim: ((n / 16) as u32, count as u32, splits as u32), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
            unsafe { b.launch(cfg)? };
            return Ok(());
        }
        let smem = ((k / 16).div_ceil(splits as usize) * 16 * 4) as u32;
        let mut b = s.launch_builder(&self.k.b_gemv);
        b.arg(descs).arg(xr).arg(&ki).arg(part).arg(&ni).arg(&splits).arg(&phase);
        let threads = if std::env::var("BESPOKE_GEMV").as_deref() == Ok("9w") { 256 } else { 128 };
        let cfg = LaunchConfig { grid_dim: ((n / 16) as u32, count as u32, splits as u32), block_dim: (threads, 1, 1), shared_mem_bytes: smem };
        unsafe { b.launch(cfg)? };
        Ok(())
    }

    fn exl3_stage_out(&self, descs: &cudarc::driver::CudaView<u8>, count: usize, n: usize, part: &CudaSlice<f32>, splits: i32) -> Result<CudaSlice<f32>> {
        let mut y = tmp::<f32>(&self.gpu.stream, count * n)?;
        self.exl3_stage_out_into(descs, count, n, part, splits, &mut y, -1)?;
        Ok(y)
    }

    #[allow(clippy::too_many_arguments)]
    fn exl3_stage_out_into(&self, descs: &cudarc::driver::CudaView<u8>, count: usize, n: usize, part: &CudaSlice<f32>, splits: i32,
                           y: &mut CudaSlice<f32>, phase: i32) -> Result<()> {
        let s = &self.gpu.stream;
        let ni = n as i32;
        let mut b = s.launch_builder(&self.k.b_rot_out);
        b.arg(descs).arg(part).arg(&ni).arg(&splits).arg(y).arg(&ni).arg(&phase);
        let cfg = LaunchConfig { grid_dim: ((n / 128) as u32, count as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        unsafe { b.launch(cfg)? };
        Ok(())
    }

    /// Dense y[r] = W · x[r] for T <= 8 rows (f32 activations, weights read once).
    /// A packed (wtype 5) dense weight decoded to an f16 scratch copy (the prefill GEMMs read raw f16; exact); also
    /// the HC's wtype 3 / bf16 weights (WORKPLAN Q3: prefill reads the values the old f16 copies held).
    pub(crate) fn w5_f16(&self, w: &Dense) -> Result<Dense> {
        let s = &self.gpu.stream;
        let (out, inp) = (w.shape[0], w.shape.iter().skip(1).product::<usize>());
        let mut d = tmp::<u16>(s, out * inp)?;
        let (o, i) = (out as i32, inp as i32);
        let mut b = s.launch_builder(&self.k.w5_to_f16);
        b.arg(&w.data).arg(&mut d).arg(&o).arg(&i).arg(&w.wtype);
        unsafe { b.launch(grid((out * inp / 8).div_ceil(256), 256, 0))? };
        Ok(Dense { data: d, wtype: 0, shape: w.shape.clone() })
    }

    /// Prefill reads this weight through an f16 scratch copy: packed (5), or an HC weight not stored as f16 (Q3).
    pub(crate) fn pf_f16(name: &str, w: &Dense) -> bool {
        w.wtype == 5 || (name.contains("hyper_connection") && matches!(w.wtype, 1 | 3) && std::env::var("BESPOKE_PF_HC_F16").as_deref() != Ok("0"))
    }

    pub(crate) fn gemv_t(&self, name: &str, x: &CudaSlice<f32>, t: usize) -> Result<CudaSlice<f32>> {
        let st = self.st();
        let w = self.d(name)?;
        let (out, inp) = (w.shape[0], w.shape.iter().skip(1).product::<usize>());
        ensure!(inp % 8 == 0 && (1..=8).contains(&t), "{name}: gemv_t shape");
        if t == 1 {
            return self.gemv(name, x);
        }
        let mut y = tmp::<f32>(&st, t * out)?;
        let (o, i) = (out as i32, inp as i32);
        let whole: i32 = (out < 1024) as i32;
        let mut b = st.launch_builder(&self.k.gemv_vt_t[t - 2]);
        b.arg(&w.data).arg(&w.wtype).arg(x).arg(&mut y).arg(&o).arg(&i).arg(&whole);
        let blocks = if whole == 1 { out } else { out.div_ceil(8) };
        unsafe { b.launch(grid(blocks, 256, 0))? };
        Ok(y)
    }

    /// y[r] = W · x[r] for T <= 8 rows of x ([T][k]): weights read and decoded once for all rows.
    pub(crate) fn lin_rows(&self, name: &str, x: &CudaSlice<f32>, t: usize) -> Result<CudaSlice<f32>> {
        ensure!((1..=8).contains(&t), "lin_rows: 1..=8 rows, got {t}");
        if t == 1 {
            return self.lin(name, x);
        }
        if let Some(g) = self.gg_lin.get(name) {
            return self.gg_apply(g, x, t);
        }
        let s = &self.gpu.stream;
        let lin = self.exl3.get(name).ok_or_else(|| anyhow!("exl3 {name} not loaded"))?;
        let (k, n) = (lin.k, lin.n);
        let sz = std::mem::size_of::<Desc>();
        let i = self.exl3_idx[name];
        let repv = self.exl3_rep.slice(i * 8 * sz..(i * 8 + t) * sz);
        let mut xr = tmp::<f32>(s, t * k)?;
        if self.k.v11 {
            // One descriptor, T rows: same kernels and splits as the single-row path (bit-identical per row).
            let d1 = self.exl3_desc.slice(i * sz..(i + 1) * sz);
            let (ki, ni, ph, one, zero, ti) = (k as i32, n as i32, -1i32, 1i32, 0i32, t as i32);
            {
                let mut b = s.launch_builder(&self.k.rot_in_xb);
                b.arg(&d1).arg(x).arg(&ki).arg(&zero).arg(&one).arg(&mut xr).arg(&ph).arg(&ti);
                unsafe { b.launch(Self::rot_cfg(LaunchConfig { grid_dim: ((k / 128) as u32, t as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 }))? };
            }
            let splits = self.exl3_splits(1, k, n);
            let mut part = tmp::<f32>(s, t * splits as usize * n)?;
            let mut y = tmp::<f32>(s, t * n)?;
            if self.gemv11_out(&d1, 1, n, &xr, &mut part, splits, -1, t, &mut y)? {
                return Ok(y);
            }
            {
                let mut b = s.launch_builder(&self.k.gemv11);
                b.arg(&d1).arg(&xr).arg(&mut part).arg(&ni).arg(&splits).arg(&ph).arg(&ti);
                unsafe { b.launch(LaunchConfig { grid_dim: ((n / 16) as u32, 1, splits as u32), block_dim: (128, 1, 1), shared_mem_bytes: 0 })? };
            }
            self.exl3_stage_out_into(&repv, t, n, &part, splits, &mut y, -1)?;
            return Ok(y);
        }
        {
            let (xs, ki, ph, one) = (k as i32, k as i32, -1i32, 1i32);
            let mut b = s.launch_builder(&self.k.b_rot_in);
            b.arg(&repv).arg(x).arg(&xs).arg(&mut xr).arg(&ki).arg(&ph).arg(&one);
            let cfg = LaunchConfig { grid_dim: ((k / 128) as u32, t as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
            unsafe { b.launch(cfg)? };
        }
        // Splits: the single-row choice, raised until T rows of the k-range fit in 44 KB of shared memory (static arrays take the rest of 48).
        let tiles_k = k / 16;
        let mut splits = self.exl3_splits(1, k, n) as usize;
        while t * tiles_k.div_ceil(splits) * 16 * 4 > 44 * 1024 && splits < tiles_k {
            splits += 1;
        }
        let span = tiles_k.div_ceil(splits) * 16;
        let mut part = tmp::<f32>(s, t * splits * n)?;
        {
            let (xs, ni, sp) = (k as i32, n as i32, splits as i32);
            let mut b = s.launch_builder(&self.k.b_gemv_rows_t[t - 1]);
            b.arg(&repv).arg(&xr).arg(&xs).arg(&mut part).arg(&ni).arg(&sp);
            let cfg = LaunchConfig { grid_dim: ((n / 16) as u32, 1, splits as u32), block_dim: (128, 1, 1), shared_mem_bytes: (t * span * 4) as u32 };
            unsafe { b.launch(cfg)? };
        }
        let mut y = tmp::<f32>(s, t * n)?;
        self.exl3_stage_out_into(&repv, t, n, &part, splits as i32, &mut y, -1)?;
        Ok(y)
    }

    fn exl3_apply(&self, name: &str, lin: &Exl3Dev, x: &CudaSlice<f32>) -> Result<CudaSlice<f32>> {
        let i = self.exl3_idx[name];
        let sz = std::mem::size_of::<Desc>();
        let d = self.exl3_desc.slice(i * sz..(i + 1) * sz);
        self.exl3_batch(&d, 1, lin.k, lin.n, x, 0)
    }

    #[allow(dead_code)]
    fn exl3_apply_plain(&self, lin: &Exl3Dev, x: &CudaSlice<f32>) -> Result<CudaSlice<f32>> {
        let s = &self.gpu.stream;
        let mut xr = tmp::<f32>(&self.gpu.stream, lin.k)?;
        s.memcpy_dtod(x, &mut xr)?;
        let null: u64 = 0;
        {
            let mut b = s.launch_builder(&self.k.had128);
            b.arg(&mut xr).arg(&lin.suh).arg(&null);
            unsafe { b.launch(grid(lin.k / 128, 128, 0))? };
        }
        let mut y = tmp::<f32>(&self.gpu.stream, lin.n)?;
        let (ki, ni) = (lin.k as i32, lin.n as i32);
        {
            let mut b = s.launch_builder(&self.k.exl3_gemv);
            b.arg(&lin.trellis).arg(&xr).arg(&mut y).arg(&ki).arg(&ni).arg(&lin.words).arg(&lin.ka).arg(&lin.half_k).arg(&lin.cb);
            unsafe { b.launch(grid(lin.n / 16, 256, 0))? };
        }
        {
            let mut b = s.launch_builder(&self.k.had128);
            b.arg(&mut y).arg(&null).arg(&lin.svh);
            unsafe { b.launch(grid(lin.n / 128, 128, 0))? };
        }
        Ok(y)
    }

    /// D.S.W11 G2: `in_proj_qkv` and `in_proj_z` of GDN layer `l` for `t` rows in one count-2 launch sequence (rot_in_xb,
    /// GEMV, rot_out_rows) with each tensor's single-row splits — bit-identical per tensor to `lin` / `lin_rows`.
    /// Returns y [2][t][n_qkv] (z rows at stride n_qkv) and n_qkv, or None when not applicable (BESPOKE_GDN_QZ=0).
    pub(crate) fn lin_qz(&self, l: usize, x: &CudaSlice<f32>, t: usize) -> Result<Option<(CudaSlice<f32>, usize)>> {
        if !self.k.v11 || Self::fuse_rot() || std::env::var("BESPOKE_GDN_QZ").as_deref() == Ok("0") || std::env::var("BESPOKE_GEMV_OUT").as_deref() == Ok("1") {
            return Ok(None);
        }
        let Some(d2) = self.qz_desc.get(&l) else { return Ok(None) };
        let p = format!("{}.linear_attn", layer_name(&self.cfg, l));
        let (lq, lz) = (&self.exl3[&format!("{p}.in_proj_qkv")], &self.exl3[&format!("{p}.in_proj_z")]);
        let (k, nq, nz) = (lq.k, lq.n, lz.n);
        let splits = self.exl3_splits(1, k, nq);
        if lz.k != k || nz > nq || self.exl3_splits(1, k, nz) != splits || nq % 128 != 0 || nz % 128 != 0 {
            return Ok(None);
        }
        let s = &self.gpu.stream;
        let d2 = d2.slice(..);
        let mut xr = tmp::<f32>(s, 2 * t * k)?;
        let (ki, ni, ph, one, zero, ti, ph0) = (k as i32, nq as i32, -1i32, 1i32, 0i32, t as i32, 0i32);
        {
            let mut b = s.launch_builder(&self.k.rot_in_xb);
            b.arg(&d2).arg(x).arg(&ki).arg(&zero).arg(&one).arg(&mut xr).arg(&ph).arg(&ti);
            unsafe { b.launch(Self::rot_cfg(LaunchConfig { grid_dim: ((k / 128) as u32, 2 * t as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 }))? };
        }
        let mut part = tmp::<f32>(s, 2 * t * splits as usize * nq)?;
        {
            let mut b = s.launch_builder(self.gemv_k(1, k, nq));
            b.arg(&d2).arg(&xr).arg(&mut part).arg(&ni).arg(&splits).arg(&ph).arg(&ti);
            unsafe { b.launch(LaunchConfig { grid_dim: ((nq / 16) as u32, 2, splits as u32), block_dim: (128, 1, 1), shared_mem_bytes: 0 })? };
        }
        let mut y = tmp::<f32>(s, 2 * t * nq)?;
        {
            let mut b = s.launch_builder(&self.k.rot_out_rows);
            b.arg(&d2).arg(&part).arg(&ni).arg(&splits).arg(&mut y).arg(&ni).arg(&ph0).arg(&ti);
            unsafe { b.launch(Self::rot_cfg(LaunchConfig { grid_dim: ((nq / 128) as u32, 2 * t as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 }))? };
        }
        Ok(Some((y, nq)))
    }

    fn lin(&self, name: &str, x: &CudaSlice<f32>) -> Result<CudaSlice<f32>> {
        if let Some(t) = self.gg_lin.get(name) {
            return self.gg_apply(t, x, 1);
        }
        let l = self.exl3.get(name).ok_or_else(|| anyhow!("exl3 {name} not loaded"))?;
        self.exl3_apply(name, l, x)
    }

    fn rmsnorm(&self, x: &CudaSlice<f32>, w: &str, group: usize, groups: usize) -> Result<CudaSlice<f32>> {
        self.rmsnorm_t(x, w, group, groups, 256)
    }

    /// Threads per group = the reduction order; every hyper-connection norm uses HC_NORM_THREADS (T = 1, rows, prefill alike).
    pub(crate) fn rmsnorm_t(&self, x: &CudaSlice<f32>, w: &str, group: usize, groups: usize, threads: u32) -> Result<CudaSlice<f32>> {
        let w = self.d(w)?;
        let mut y = tmp::<f32>(&self.gpu.stream, group * groups)?;
        // Weight groups: the weight covers `wgroups` groups and repeats over rows (prefill: groups = rows * wgroups).
        let wgroups = (w.shape.iter().product::<usize>() / group).max(1) as i32;
        let (g, eps) = (group as i32, self.cfg.rms_norm_eps as f32);
        let mut b = self.gpu.stream.launch_builder(&self.k.rmsnorm);
        b.arg(x).arg(&mut y).arg(&w.data).arg(&w.wtype).arg(&g).arg(&eps).arg(&wgroups);
        unsafe { b.launch(grid(groups, threads, 0))? };
        Ok(y)
    }

    /// Gated residual: returns (sublayer input [h], inject logits [hc] if combine).
    fn gated_residual(&self, p: &str, hs: &CudaSlice<f32>, combine: bool) -> Result<(CudaSlice<f32>, Option<CudaSlice<f32>>)> {
        let (h, hc) = (self.cfg.hidden_size, self.cfg.hc_count);
        let normed = self.rmsnorm_t(hs, &format!("{p}.hc_norm.weight"), h, hc, HC_NORM_THREADS)?;
        let mut down = self.gemv(&format!("{p}.input_mix_weight_down.weight"), &normed)?;
        let (len, div) = (down.len(), hc as f32);
        let n = len as i32;
        {
            let mut b = self.gpu.stream.launch_builder(&self.k.silu_div);
            b.arg(&mut down).arg(&n).arg(&div);
            unsafe { b.launch(cfg1(len, 256))? };
        }
        let up = self.gemv(&format!("{p}.input_mix_weight_up.weight"), &down)?;
        let mut mixed = tmp::<f32>(&self.gpu.stream, h)?;
        let (hi, hci) = (h as i32, hc as i32);
        {
            let mut b = self.gpu.stream.launch_builder(&self.k.hc_mix);
            b.arg(&normed).arg(&up).arg(&mut mixed).arg(&hi).arg(&hci);
            unsafe { b.launch(cfg1(h, 256))? };
        }
        let inj = if combine { Some(self.gemv(&format!("{p}.block_inject_weight.weight"), &normed)?) } else { None };
        Ok((mixed, inj))
    }

    /// Fused gated residual (3 kernels): optionally applies the pending inject of the previous sublayer to `hs`
    /// first. Bit-identical to `inject` + `gated_residual`. BESPOKE_HC_FUSE=0 falls back to the unfused chain.
    fn gated_residual_fused(&self, p: &str, hs: &mut CudaSlice<f32>, pending: Option<(&CudaSlice<f32>, &CudaSlice<f32>)>,
                            combine: bool) -> Result<(CudaSlice<f32>, Option<CudaSlice<f32>>)> {
        if std::env::var("BESPOKE_HC_FUSE").as_deref() == Ok("0") {
            if let Some((out, inj)) = pending {
                self.inject(hs, out, inj)?;
            }
            return self.gated_residual(p, hs, combine);
        }
        let (h, hc) = (self.cfg.hidden_size, self.cfg.hc_count);
        let s = &self.gpu.stream;
        let (hi, hci, eps) = (h as i32, hc as i32, self.cfg.rms_norm_eps as f32);
        let nw = self.d(&format!("{p}.hc_norm.weight"))?;
        let mut normed = tmp::<f32>(s, h * hc)?;
        {
            let mut b = s.launch_builder(&self.k.hc_inject_norm);
            let null = 0u64;
            b.arg(&mut *hs);
            match pending {
                Some((out, inj)) => { b.arg(out).arg(inj); }
                None => { b.arg(&null).arg(&null); }
            }
            b.arg(&nw.data).arg(&nw.wtype).arg(&normed).arg(&hi).arg(&hci).arg(&eps);
            unsafe { b.launch(grid(hc, HC_NORM_THREADS, 0))? };
        }
        self.mark_ev("hc_norm")?;
        if Self::hc_v3_on() {
            let r = self.hc_v3(p, &normed, 1, combine)?;
            self.mark_ev("hc_up")?;
            return Ok(r);
        }
        let wd = self.d(&format!("{p}.input_mix_weight_down.weight"))?;
        let wu = self.d(&format!("{p}.input_mix_weight_up.weight"))?;
        let (n_down, inp) = (wd.shape[0], wd.shape[1]);
        ensure!(hc <= 4 && n_down <= 512, "{p}: fused HC kernels assume hc <= 4 and a rank <= 512");
        let mut down = tmp::<f32>(s, n_down)?;
        let mut inj = if combine { Some(tmp::<f32>(s, hc)?) } else { None };
        {
            let wi = if combine { Some(self.d(&format!("{p}.block_inject_weight.weight"))?) } else { None };
            let (ii, nd, ni, div) = (inp as i32, n_down as i32, if combine { hc as i32 } else { 0 }, hc as f32);
            let null = 0u64;
            let mut b = s.launch_builder(&self.k.hc_down_inj);
            b.arg(&wd.data);
            match wi {
                Some(wi) => { b.arg(&wi.data); }
                None => { b.arg(&null); }
            }
            let wtp = hc_wtype(wd, wi);
            b.arg(&wtp).arg(&normed).arg(&mut down);
            match inj.as_mut() {
                Some(v) => { b.arg(v); }
                None => { b.arg(&null); }
            }
            b.arg(&ii).arg(&nd).arg(&ni).arg(&div);
            unsafe { b.launch(grid(n_down + ni as usize, 256, 0))? };
        }
        self.mark_ev("hc_down")?;
        let mut mixed = tmp::<f32>(s, h)?;
        {
            let ii = n_down as i32;
            let mut b = s.launch_builder(&self.k.hc_up_mix);
            b.arg(&wu.data).arg(&wu.wtype).arg(&down).arg(&normed).arg(&mut mixed).arg(&ii).arg(&hi).arg(&hci);
            unsafe { b.launch(grid(h.div_ceil(8), 256, 0))? };
        }
        self.mark_ev("hc_up")?;
        Ok((mixed, inj))
    }

    fn inject(&self, hs: &mut CudaSlice<f32>, out: &CudaSlice<f32>, inj: &CudaSlice<f32>) -> Result<()> {
        let (h, hc) = (self.cfg.hidden_size as i32, self.cfg.hc_count as i32);
        let mut b = self.gpu.stream.launch_builder(&self.k.hc_inject);
        b.arg(hs).arg(out).arg(inj).arg(&h).arg(&hc);
        unsafe { b.launch(cfg1((h * hc) as usize, 256))? };
        Ok(())
    }

    /// One decode step: consume `token` at position `self.pos`, with its n-gram table rows, and return logits.
    pub fn step(&mut self, token: u32, ngram_ids: &[u64]) -> Result<Vec<f32>> {
        self.flush_cache()?;
        self.cache_land()?;
        self.gdn_settle()?;
        ensure!(self.pos < self.max_ctx, "context full");
        self.ensure_kv(self.pos + 1)?;
        let c = self.cfg.clone();
        let (h, hc) = (c.hidden_size, c.hc_count);
        let s = self.gpu.stream.clone();
        // Host side: stage this token's inputs and scalars in pinned memory (the embedding row only without W0b).
        let emb = if self.emb_tab == 0 { self.ck.row_f32(&format!("{P}.embed_tokens.weight"), token as usize)? } else { vec![] };
        let mut ng = Vec::with_capacity(c.ple_embed_dim);
        for &id in ngram_ids {
            ng.extend(self.ngram.row(id)?);
        }
        let ratio = c.indexer_compress_ratio;
        let n_vis = self.pos + 1;
        let dense = n_vis <= c.indexer_budget;
        let nb = n_vis / ratio;
        let n_sel = if dense { n_vis } else { c.indexer_budget + (n_vis - nb * ratio) };
        let prm = [self.pos as i32, n_vis as i32, n_sel as i32, nb as i32, n_sel.div_ceil(64) as i32, 0, 0, token as i32];
        unsafe {
            if self.emb_tab == 0 {
                for s_ in 0..hc {
                    std::ptr::copy_nonoverlapping(emb.as_ptr(), self.emb_host.add(s_ * h), h);
                }
            }
            std::ptr::copy_nonoverlapping(ng.as_ptr(), self.ng_host, ng.len());
            std::ptr::copy_nonoverlapping(prm.as_ptr(), self.prm_host, prm.len());
        }
        let graphs_on = self.prof.is_none() && std::env::var("BESPOKE_GRAPH").as_deref() != Ok("0");
        let bucket = (!dense) as usize + 2 * (bespoke_cpu::ab_arm() as usize).min(7);
        if graphs_on {
            if self.graphs[bucket].is_none() {
                if vram_log_on() {
                    vram_log(&format!("decode graph capture (bucket {bucket}, pos {})", self.pos));
                }
                self.copy_tail.borrow_mut().take();
                s.begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
                let r = self.step_body();
                let _ = self.join_copy();
                let g = s.end_capture(cudarc::driver::sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)?;
                r?;
                self.graphs[bucket] = Some(g.ok_or_else(|| anyhow!("empty graph"))?);
            }
            launch_timed(0, self.graphs[bucket].as_ref().unwrap())?;
        } else {
            self.step_body()?;
        }
        self.pos += 1;
        let out = if self.cands_mode {
            self.last_cands = self.topk_rows(&self.logits_dev, 1)?;
            vec![]
        } else {
            s.clone_dtoh(&self.logits_dev)?
        };
        self.mark("head")?;
        self.cache_update_main()?;
        self.mark("cache_update")?;
        Ok(out)
    }

    fn ple(&mut self, l: usize, hs: &mut CudaSlice<f32>, ids: &[u64]) -> Result<()> {
        let _ = ids; // rows were staged into ng_dev by step()
        let e = self.ng_dev.clone();
        self.ple_core(l, hs, &e)
    }

    /// The n-gram (PLE) block for one row, from that row's staged table rows `e` [ple_embed_dim].
    pub(crate) fn ple_core(&mut self, l: usize, hs: &mut CudaSlice<f32>, e: &CudaSlice<f32>) -> Result<()> {
        self.ple_core_m(l, hs, e, None)
    }

    /// `ple_core`; `row = Some(r)` (verify row r with D.S.W11 G1 on): the conv history is read as [history, verify rows
    /// before r] and not written, row r's conv input goes to the PLE term buffer for `ple_commit`.
    pub(crate) fn ple_core_m(&mut self, l: usize, hs: &mut CudaSlice<f32>, e: &CudaSlice<f32>, row: Option<usize>) -> Result<()> {
        let c = self.cfg.clone();
        let (h, hc) = (c.hidden_size, c.hc_count);
        let p = format!("{P}.layers.{l}.ple");
        let s = self.gpu.stream.clone();
        let key = self.gemv(&format!("{p}.key_proj.weight"), &e)?;
        let value = self.gemv(&format!("{p}.value_proj.weight"), &e)?;
        let keyn = self.rmsnorm(&key, &format!("{p}.norm_key.weight"), h, hc)?;
        let qn = self.rmsnorm(hs, &format!("{p}.norm_query.weight"), h, hc)?;
        let mut gv = tmp::<f32>(&self.gpu.stream, h * hc)?;
        let hi = h as i32;
        {
            let mut b = s.launch_builder(&self.k.ple_gate);
            b.arg(&keyn).arg(&qn).arg(&value).arg(&mut gv).arg(&hi);
            unsafe { b.launch(grid(hc, 256, 0))? };
        }
        let gvn = self.rmsnorm(&gv, &format!("{p}.norm_conv.weight"), h, hc)?;
        let w = dget(&self.dense, &format!("{p}.conv1d.weight"))?;
        let mut out = tmp::<f32>(&self.gpu.stream, h * hc)?;
        let ch = (h * hc) as i32;
        if Self::gdn_commit_on() {
            use cudarc::driver::DevicePtr;
            let rows: u64 = match row {
                Some(_) => self.g_terms.as_ref().ok_or_else(|| anyhow!("ple verify: term buffers missing"))?[4].device_ptr(&s).0,
                None => 0,
            };
            let r = row.unwrap_or(0) as i32;
            let mut b = s.launch_builder(&self.k.ple_conv_v);
            b.arg(&gvn).arg(&gv).arg(&mut self.ple_hist).arg(&rows).arg(&r).arg(&w.data).arg(&w.wtype).arg(&mut out).arg(&ch);
            unsafe { b.launch(cfg1(h * hc, 256))? };
        } else {
            let mut b = s.launch_builder(&self.k.ple_conv);
            b.arg(&gvn).arg(&gv).arg(&mut self.ple_hist).arg(&w.data).arg(&w.wtype).arg(&mut out).arg(&ch);
            unsafe { b.launch(cfg1(h * hc, 256))? };
        }
        let n = ch;
        let mut b = s.launch_builder(&self.k.add);
        b.arg(hs).arg(&out).arg(&n);
        unsafe { b.launch(cfg1(h * hc, 256))? };
        Ok(())
    }

    /// cuda L-183: ple_core_m for all t verify rows at once (commit path): projections over the rows (gemv_t), norms
    /// over t · hc groups, ple_gate_rows, ple_conv_rows, one add — the per-row arithmetic of t ple_core_m calls.
    /// hs [t][hc · h] updated in place, e [t][ple_embed_dim].
    pub(crate) fn ple_core_rows(&mut self, l: usize, hs: &mut CudaSlice<f32>, e: &CudaSlice<f32>, t: usize) -> Result<()> {
        use cudarc::driver::DevicePtr;
        let c = self.cfg.clone();
        let (h, hc) = (c.hidden_size, c.hc_count);
        let p = format!("{P}.layers.{l}.ple");
        let s = self.gpu.stream.clone();
        let key = self.gemv_t(&format!("{p}.key_proj.weight"), e, t)?;
        let value = self.gemv_t(&format!("{p}.value_proj.weight"), e, t)?;
        let keyn = self.rmsnorm(&key, &format!("{p}.norm_key.weight"), h, t * hc)?;
        let qn = self.rmsnorm(hs, &format!("{p}.norm_query.weight"), h, t * hc)?;
        let mut gv = tmp::<f32>(&s, t * h * hc)?;
        let hi = h as i32;
        {
            let mut b = s.launch_builder(&self.k.ple_gate_rows);
            b.arg(&keyn).arg(&qn).arg(&value).arg(&mut gv).arg(&hi);
            unsafe { b.launch(LaunchConfig { grid_dim: (hc as u32, t as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })? };
        }
        let gvn = self.rmsnorm(&gv, &format!("{p}.norm_conv.weight"), h, t * hc)?;
        let w = dget(&self.dense, &format!("{p}.conv1d.weight"))?;
        let mut out = tmp::<f32>(&s, t * h * hc)?;
        let ch = (h * hc) as i32;
        let rows = self.g_terms.as_ref().ok_or_else(|| anyhow!("ple verify: term buffers missing"))?[4].device_ptr(&s).0;
        let ti = t as i32;
        {
            let mut b = s.launch_builder(&self.k.ple_conv_rows);
            b.arg(&gvn).arg(&gv).arg(&self.ple_hist).arg(&rows).arg(&ti).arg(&w.data).arg(&w.wtype).arg(&mut out).arg(&ch);
            unsafe { b.launch(cfg1(t * h * hc, 256))? };
        }
        let n = (t * h * hc) as i32;
        let mut b = s.launch_builder(&self.k.add);
        b.arg(hs).arg(&out).arg(&n);
        unsafe { b.launch(cfg1(t * h * hc, 256))? };
        Ok(())
    }

    fn gdn(&mut self, l: usize, x: &CudaSlice<f32>) -> Result<CudaSlice<f32>> {
        let p = format!("{P}.layers.{l}.linear_attn");
        let nv = self.cfg.linear_num_value_heads;
        // D.S.W11 G2: in_proj_a + in_proj_b as one GEMV over the merged rows (a, then b; per-row arithmetic unchanged).
        let abn = format!("{p}.in_proj_ab.weight");
        let ab = if self.dense.contains_key(&abn) { Some(self.gemv(&abn, x)?) } else { None };
        let (a_sep, b_sep) = if ab.is_none() {
            (Some(self.gemv(&format!("{p}.in_proj_a.weight"), x)?), Some(self.gemv(&format!("{p}.in_proj_b.weight"), x)?))
        } else {
            (None, None)
        };
        let (av, bv) = match (&ab, &a_sep, &b_sep) {
            (Some(ab), _, _) => (ab.slice(0..nv), ab.slice(nv..2 * nv)),
            (None, Some(a), Some(b)) => (a.slice(..), b.slice(..)),
            _ => unreachable!(),
        };
        // D.S.W11 G2: qkv and z in one count-2 launch sequence (views into its output, no copies).
        let out = match self.lin_qz(l, x, 1)? {
            Some((y, nq)) => {
                let nz = self.exl3[&format!("{p}.in_proj_z")].n;
                self.gdn_core(l, &y.slice(0..nq), &y.slice(nq..nq + nz), &av, &bv)?
            }
            None => {
                let mut pr = self.lins(&[format!("{p}.in_proj_qkv"), format!("{p}.in_proj_z")], x, 1)?;
                let (z, qkv) = (pr.pop().unwrap(), pr.pop().unwrap());
                self.gdn_core(l, &qkv.slice(..), &z.slice(..), &av, &bv)?
            }
        };
        self.lin(&format!("{p}.out_proj"), &out)
    }

    /// One GDN recurrent step after the projections (conv state and S updated in place); returns the gated output.
    pub(crate) fn gdn_core(
        &mut self,
        l: usize,
        qkv: &cudarc::driver::CudaView<f32>,
        z: &cudarc::driver::CudaView<f32>,
        a: &cudarc::driver::CudaView<f32>,
        bb: &cudarc::driver::CudaView<f32>,
    ) -> Result<CudaSlice<f32>> {
        // One kernel family for 1 and T rows (L-114): plain decode, rollback replay and the verify all run the same
        // compiled arithmetic, so speculative output equals plain decoding by construction.
        if Self::gdn_rows_on() {
            return self.gdn_core_rows(l, qkv, z, a, bb, 1);
        }
        let c = self.cfg.clone();
        let p = format!("{P}.layers.{l}.linear_attn");
        let s = self.gpu.stream.clone();
        let ch = qkv.len();
        let mut conv = tmp::<f32>(&self.gpu.stream, ch)?;
        let cw = dget(&self.dense, &format!("{p}.conv1d.weight"))?;
        let st = &mut self.layers[l];
        let chi = ch as i32;
        {
            let mut b = s.launch_builder(&self.k.conv4);
            b.arg(qkv).arg(st.conv.as_mut().unwrap()).arg(&cw.data).arg(&cw.wtype).arg(&mut conv).arg(&chi);
            unsafe { b.launch(cfg1(ch, 256))? };
        }
        let vd = c.linear_num_value_heads * c.linear_value_head_dim;
        let mut out = tmp::<f32>(&self.gpu.stream, vd)?;
        let a_log = dget(&self.dense, &format!("{p}.A_log"))?;
        let dt = dget(&self.dense, &format!("{p}.dt_bias"))?;
        let nw = dget(&self.dense, &format!("{p}.norm.weight"))?;
        ensure!(a_log.wtype == dt.wtype && dt.wtype == nw.wtype, "GDN parameter dtypes differ");
        let (nk, nv, eps) = (c.linear_num_key_heads as i32, c.linear_num_value_heads as i32, c.rms_norm_eps as f32);
        {
            let st = &mut self.layers[l];
            let mut b = s.launch_builder(&self.k.gdn);
            b.arg(&conv).arg(a).arg(bb).arg(z).arg(st.s.as_mut().unwrap()).arg(&a_log.data).arg(&dt.data).arg(&nw.data)
                .arg(&a_log.wtype).arg(&mut out).arg(&nk).arg(&nv).arg(&eps);
            unsafe { b.launch(grid(c.linear_num_value_heads, 128, 0))? };
        }
        Ok(out)
    }

    /// GDN through conv4_rows / gdn_rows for every row count — verify, plain decode, rollback replay (L-114). Default
    /// on since its gate (L-116: KL identical, speculative == plain, −0.3 … −0.8 ms per round); BESPOKE_GDN_ROWS=0: off.
    pub(crate) fn gdn_rows_on() -> bool {
        static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *V.get_or_init(|| std::env::var("BESPOKE_GDN_ROWS").as_deref() != Ok("0"))
    }

    /// D.S.W11 G1: every GDN layer's S / conv state and the PLE history advanced by the first `keep` rows of the
    /// pending verify (gdn_commit + ple_commit; capturable).
    pub(crate) fn gdn_commit_launch(&mut self, keep: usize) -> Result<()> {
        use cudarc::driver::DevicePtr;
        let c = self.cfg.clone();
        let s = self.gpu.stream.clone();
        let (sp, cp) = self.g_ptrs.as_ref().ok_or_else(|| anyhow!("gdn commit: pointer tables missing"))?;
        let g = self.g_terms.as_ref().ok_or_else(|| anyhow!("gdn commit: term buffers missing"))?;
        let ngl = sp.len();
        let ch = 2 * c.linear_num_key_heads * c.linear_key_head_dim + c.linear_num_value_heads * c.linear_value_head_dim;
        let (nk, nv, chi, cap, kp) = (c.linear_num_key_heads as i32, c.linear_num_value_heads as i32, ch as i32, 8i32, keep as i32);
        {
            let mut b = s.launch_builder(&self.k.gdn_commit);
            b.arg(sp).arg(cp).arg(&g[0]).arg(&g[1]).arg(&g[2]).arg(&g[3]).arg(&nk).arg(&nv).arg(&chi).arg(&cap).arg(&kp);
            unsafe { b.launch(LaunchConfig { grid_dim: (nv as u32, ngl as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 })? };
        }
        let pch = (c.hc_count * c.hidden_size) as i32;
        let rows = g[4].device_ptr(&s).0;
        let mut b = s.launch_builder(&self.k.ple_commit);
        b.arg(&mut self.ple_hist).arg(&rows).arg(&pch).arg(&kp);
        unsafe { b.launch(cfg1(pch as usize, 256))? };
        Ok(())
    }

    /// D.S.W11 G1: a verify not yet committed (the backend did not call accept) is committed whole before anything
    /// else reads or replaces the recurrent state.
    pub(crate) fn gdn_settle(&mut self) -> Result<()> {
        if let Some(t) = self.gdn_pending.take() {
            self.gdn_commit_launch(t)?;
        }
        Ok(())
    }

    /// Verify without recurrent-state writes + one commit kernel (D.S.W11 G1; needs the GDN rows family). Default on
    /// since its gate (L-118: fingerprints identical, −0.8 … −1.4 ms per round); BESPOKE_GDN_COMMIT=0: snapshot + replay.
    pub(crate) fn gdn_commit_on() -> bool {
        static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *V.get_or_init(|| Self::gdn_rows_on() && std::env::var("BESPOKE_GDN_COMMIT").as_deref() != Ok("0"))
    }

    /// `gdn_core` for `t` rows in two launches (conv4_rows, gdn_rows; bit-identical to `t` gdn_core calls): qkv [t][ch],
    /// z [t][nv*dv], a / bb [t][nv]; returns out [t][nv*dv].
    pub(crate) fn gdn_core_rows(&mut self, l: usize, qkv: &cudarc::driver::CudaView<f32>, z: &cudarc::driver::CudaView<f32>,
                                a: &cudarc::driver::CudaView<f32>, bb: &cudarc::driver::CudaView<f32>, t: usize) -> Result<CudaSlice<f32>> {
        self.gdn_core_rows_m(l, qkv, z, a, bb, t, false, 0, 0)
    }

    /// `gdn_core_rows`; with `verify` (D.S.W11 G1) the conv state and S are not written and the rows' terms go to
    /// `g_terms` for `gdn_commit` (same kernels, same arithmetic).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gdn_core_rows_m(&mut self, l: usize, qkv: &cudarc::driver::CudaView<f32>, z: &cudarc::driver::CudaView<f32>,
                                  a: &cudarc::driver::CudaView<f32>, bb: &cudarc::driver::CudaView<f32>, t: usize,
                                  verify: bool, ab_stride: usize, z_stride: usize) -> Result<CudaSlice<f32>> {
        let c = self.cfg.clone();
        let p = format!("{P}.layers.{l}.linear_attn");
        let s = self.gpu.stream.clone();
        let ch = qkv.len() / t;
        let mut conv = tmp::<f32>(&self.gpu.stream, t * ch)?;
        let cw = dget(&self.dense, &format!("{p}.conv1d.weight"))?;
        let (chi, ti) = (ch as i32, t as i32);
        // Term pointers of this layer (verify mode) or null.
        let tp: [u64; 4] = if verify {
            use cudarc::driver::DevicePtr;
            let gl = self.cfg.layer_types[..l].iter().filter(|x| *x != "full_attention").count();
            let (nk, nv, dk, dv) = (c.linear_num_key_heads, c.linear_num_value_heads, c.linear_key_head_dim, c.linear_value_head_dim);
            let g = self.g_terms.as_ref().ok_or_else(|| anyhow!("gdn verify: term buffers missing"))?;
            let at = |i: usize, per: usize| g[i].device_ptr(&s).0 + (gl * 8 * per * 4) as u64;
            [at(0, nv), at(1, nk * dk), at(2, nv * dv), at(3, ch)]
        } else {
            [0; 4]
        };
        {
            let st = &mut self.layers[l];
            let mut b = s.launch_builder(&self.k.conv4_rows);
            b.arg(qkv).arg(st.conv.as_mut().unwrap()).arg(&cw.data).arg(&cw.wtype).arg(&mut conv).arg(&chi).arg(&ti).arg(&tp[3]);
            unsafe { b.launch(cfg1(ch, 256))? };
        }
        let vd = c.linear_num_value_heads * c.linear_value_head_dim;
        let mut out = tmp::<f32>(&self.gpu.stream, t * vd)?;
        let a_log = dget(&self.dense, &format!("{p}.A_log"))?;
        let dt = dget(&self.dense, &format!("{p}.dt_bias"))?;
        let nw = dget(&self.dense, &format!("{p}.norm.weight"))?;
        ensure!(a_log.wtype == dt.wtype && dt.wtype == nw.wtype, "GDN parameter dtypes differ");
        let (nk, nv, eps) = (c.linear_num_key_heads as i32, c.linear_num_value_heads as i32, c.rms_norm_eps as f32);
        {
            let (abst, zst) = (ab_stride as i32, z_stride as i32);
            let st = &mut self.layers[l];
            let mut b = s.launch_builder(&self.k.gdn_rows);
            b.arg(&conv).arg(&chi).arg(a).arg(bb).arg(z).arg(st.s.as_mut().unwrap()).arg(&a_log.data).arg(&dt.data).arg(&nw.data)
                .arg(&a_log.wtype).arg(&mut out).arg(&nk).arg(&nv).arg(&eps).arg(&ti).arg(&tp[0]).arg(&tp[1]).arg(&tp[2]).arg(&abst).arg(&zst);
            unsafe { b.launch(grid(c.linear_num_value_heads, 128, 0))? };
        }
        Ok(out)
    }

    /// The device work of one decode step (captured into a graph when enabled): inputs from the pinned staging
    /// buffers, logits into `logits_dev`.
    fn step_body(&mut self) -> Result<()> {
        let c = self.cfg.clone();
        let s = self.gpu.stream.clone();
        use cudarc::driver::DevicePtr;
        let cp = |dst: u64, src: *const std::ffi::c_void, bytes: usize| -> Result<()> {
            let r = unsafe { cudarc::driver::sys::cuMemcpyHtoDAsync_v2(dst, src, bytes, s.cu_stream()) };
            ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "staging copy: {r:?}");
            Ok(())
        };
        cp(self.prm_dev.device_ptr(&s).0, self.prm_host as *const _, 64)?;
        self.emb_stage_into(&s, self.prm_dev.device_ptr(&s).0, self.emb_dev.device_ptr(&s).0, self.emb_host, 1, self.cfg.hc_count)?;
        cp(self.ng_dev.device_ptr(&s).0, self.ng_host as *const _, self.ng_dev.len() * 4)?;
        s.memset_zeros(&mut self.stage_ctr)?;
        self.mark("other")?;
        let mut hs = tmp::<f32>(&s, self.emb_dev.len())?;
        s.memcpy_dtod(&self.emb_dev, &mut hs)?;
        self.mark("embed")?;
        // The MoE inject of layer l is applied by layer l+1's first gated residual (fused), or before a PLE block.
        let mut pending: Option<(CudaSlice<f32>, CudaSlice<f32>)> = None;
        for l in 0..debug_layers(c.num_hidden_layers) {
            if c.ple_layer_ids.contains(&(l + 1)) {
                if let Some((out, inj)) = pending.take() {
                    self.inject(&mut hs, &out, &inj)?;
                }
                self.ple(l, &mut hs, &[])?;
                self.mark("ple")?;
            }
            let attn = c.layer_types[l] == "full_attention";
            let pend = pending.as_ref().map(|(o, i)| (o, i));
            let (mixed, inj) = self.gated_residual_fused(&format!("{P}.layers.{l}.attn_hyper_connection"), &mut hs, pend, true)?;
            self.mark("hc")?;
            let out = if attn { self.attention(l, &mixed)? } else { self.gdn(l, &mixed)? };
            self.mark(if attn { "attn" } else { "gdn" })?;
            let inj = inj.unwrap();
            let (mixed, inj2) = self.gated_residual_fused(&format!("{P}.layers.{l}.mlp_hyper_connection"), &mut hs, Some((&out, &inj)), true)?;
            self.mark("hc")?;
            let out = self.moe(l, &mixed)?;
            pending = Some((out, inj2.unwrap()));
            self.mark("moe")?;
        }
        if let Some((out, inj)) = pending.take() {
            self.inject(&mut hs, &out, &inj)?;
        }
        s.memcpy_dtod(&hs, &mut self.last_hs)?;
        let (mixed, _) = self.gated_residual(&format!("{P}.hyper_connection_mixer"), &hs, false)?;
        let logits = self.lin("lm_head", &mixed)?;
        s.memcpy_dtod(&logits, &mut self.logits_dev)?;
        Ok(())
    }

    /// Between tokens: routing record of the main layers -> cache admissions (async copies) -> residency table for
    /// the next token. (Multi-row steps record the last row's routing per layer.)
    pub(crate) fn cache_update_main(&mut self) -> Result<()> {
        let (routes, staged, t, h0) = self.cache_collect()?;
        self.cache_apply(routes, staged, t, h0)
    }

    /// After a verify: read its routes now; apply the cache update later (`flush_cache`), right after the rollback is
    /// launched, so the host bookkeeping overlaps the rollback's GPU work (D.S W1.1). Only staging conflicts with the
    /// admissions (they copy from this step's staging slots): every path that stages flushes first. BESPOKE_DEFER_CACHE=0:
    /// immediately.
    pub(crate) fn cache_update_deferred(&mut self) -> Result<()> {
        if std::env::var("BESPOKE_DEFER_CACHE").as_deref() == Ok("0") {
            return self.cache_update_main();
        }
        self.flush_cache()?;
        self.cache_pending = Some(self.cache_collect()?);
        Ok(())
    }

    /// Strata cache policy, before a verify window: the adaptive round's copies that have landed become resident and
    /// the residency table goes up. Strata on sm_86 (its nv_defaults table: STRATA_ADAPT_NOWAIT=1) does not wait for
    /// copies still in flight (`apply_pending(false)`; no new round starts until they land); BESPOKE_ADAPT_WAIT=1
    /// waits (its `apply_pending(true)`, the other cards' default).
    pub(crate) fn cache_land(&mut self) -> Result<()> {
        // the in-run A/B arm for kernels that read it at run time (BESPOKE_AB)
        if let Some(g) = self.gg_cpu.as_ref() {
            unsafe { std::ptr::write_volatile(g.ab_host, bespoke_cpu::ab_arm() as u32) };
        }
        let r = self.cache_land_inner();
        // BESPOKE_RESID_CHECK=1 (debug): the device residency table the window will read vs the host's
        if std::env::var("BESPOKE_RESID_CHECK").as_deref() == Ok("1") {
            let dv = self.gpu.stream.clone_dtoh(&self.resid_dev)?;
            let bad = dv.iter().zip(&self.resid_host).filter(|(a, b)| a != b).count();
            let res_d = dv.iter().filter(|&&x| x >= 0).count();
            let res_h = self.resid_host.iter().filter(|&&x| x >= 0).count();
            use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
            static N: AtomicU64 = AtomicU64::new(0);
            if N.fetch_add(1, Relaxed) % 50 == 0 {
                eprintln!("[resid check] {bad} entries differ; resident device {res_d} host {res_h}; pending {} dirty {}", self.cache.pending.len(), self.cache.resid_dirty);
            }
        }
        r
    }

    fn cache_land_inner(&mut self) -> Result<()> {
        if !self.cache.strata || (self.cache.pending.is_empty() && !self.cache.resid_dirty) {
            return Ok(());
        }
        let ne = self.cfg.num_experts;
        let wait = std::env::var("BESPOKE_ADAPT_WAIT").as_deref() == Ok("1");
        let (tw, np, age) = (std::time::Instant::now(), self.cache.pending.len(), self.cache.adapt_t0);
        let landed = self.cache.settle(wait, &mut self.resid_host, ne)?;
        if landed {
            self.cache.adapt_t0 = None;
        }
        if !landed && !self.cache.resid_dirty {
            return Ok(());
        }
        if std::env::var("BESPOKE_HOST_TIME").is_ok() && np > 0 {
            use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
            static A: [AtomicU64; 4] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
            A[0].fetch_add(tw.elapsed().as_nanos() as u64, Relaxed);
            A[1].fetch_add(age.map(|a| (tw - a).as_nanos() as u64).unwrap_or(0), Relaxed);
            A[2].fetch_add(np as u64, Relaxed);
            if A[3].fetch_add(1, Relaxed) % 64 == 63 {
                let f = |i: usize| A[i].swap(0, Relaxed) as f64 / 64e6;
                eprintln!("[adapt land] {:.1} copies per round, queued {:.2} ms before the window, then waited {:.2} ms (mean of 64 windows with copies in flight)",
                          A[2].swap(0, Relaxed) as f64 / 64.0, f(1), f(0));
            }
        }
        self.gpu.stream.memcpy_htod(&self.resid_host, &mut self.resid_dev)?;
        self.cache.resid_dirty = false;
        Ok(())
    }

    /// Apply a deferred cache update (no-op when none is pending).
    pub(crate) fn flush_cache(&mut self) -> Result<()> {
        match self.cache_pending.take() {
            Some((routes, staged, t, h0)) => self.cache_apply(routes, staged, t, h0),
            None => Ok(()),
        }
    }

    #[allow(clippy::type_complexity)]
    /// D.S.W10 M3: verify rounds write routing / staging records only into route_all / rec_all (not route_idx /
    /// stage_rec); off when a debug consumer reads the single-row copies (route trace, prefetch eval) or with
    /// BESPOKE_CACHE_ALLROWS=0 / BESPOKE_REC_DIRECT=0.
    pub(crate) fn rec_direct(&self) -> bool {
        self.route_trace.is_none()
            && std::env::var("BESPOKE_PREFETCH_EVAL").is_err()
            && std::env::var("BESPOKE_CACHE_ALLROWS").as_deref() != Ok("0")
            && std::env::var("BESPOKE_REC_DIRECT").as_deref() != Ok("0")
    }

    /// BESPOKE_INSTR_ROUTES=<file> (debug): a multi-row window's routing in Strata's STRATA_INSTR_ROUTES records (the parity
    /// instrumentation of its expert_source.cpp) — per layer [layer, rows] i32, rows · k u16 ids, rows · k u8 classes (0 VRAM,
    /// 1 PCIe, 2 CPU) against the residency table the step used.
    fn instr_routes(&self, all: &[i32], rec: &[i32], t: usize) -> Result<()> {
        let Ok(path) = std::env::var("BESPOKE_INSTR_ROUTES") else { return Ok(()) };
        use std::io::Write;
        let (nr, ne) = (self.cfg.num_experts_per_tok, self.cfg.num_experts);
        let mut b: Vec<u8> = vec![];
        for l in 0..self.cfg.num_hidden_layers {
            b.extend_from_slice(&(l as i32).to_le_bytes());
            b.extend_from_slice(&(t as i32).to_le_bytes());
            for q in 0..t * nr {
                b.extend_from_slice(&(all[l * 8 * nr + q] as u16).to_le_bytes());
            }
            for q in 0..t * nr {
                let (e, r) = (all[l * 8 * nr + q], rec[l * 8 * nr + q]);
                b.push(if e >= 0 && self.resid_host[l * ne + e as usize] >= 0 { 0 } else if r >= 0 { 1 } else { 2 });
            }
        }
        std::fs::OpenOptions::new().create(true).append(true).open(path)?.write_all(&b)?;
        Ok(())
    }

    fn cache_collect(&mut self) -> Result<(Vec<Vec<i32>>, HashMap<(usize, usize), usize>, usize, std::time::Instant)> {
        let c = self.cfg.clone();
        let s = self.gpu.stream.clone();
        let nr = c.num_experts_per_tok;
        let h0 = std::time::Instant::now();
        if self.route_rows >= 1 {
            let rows = self.route_rows;
            if let Some(ts) = self.layer_ts.as_mut() {
                ts.collect(&s, rows)?;
            }
            if let Some(m) = self.mix_ts.as_mut() {
                m.collect(&s, rows)?;
            }
        }
        if let Some(e) = self.early_check.as_ref() {
            static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 64 == 63 {
                let v = s.clone_dtoh(e)?;
                eprintln!("[cpu early check] {} of {} layer posts had a CPU plan different from gq_uplan2's", v[0], v[1]);
            }
        }
        if self.route_rows > 1 && self.route_rows <= 8 && self.rec_direct() {
            // A verify round (M3): every row's experts and staging records from route_all / rec_all only.
            let t = self.route_rows;
            let (all, rec) = (s.clone_dtoh(&self.route_all)?, s.clone_dtoh(&self.rec_all)?);
            self.instr_routes(&all, &rec, t)?;
            let mut routes: Vec<Vec<i32>> = vec![vec![]; self.layers.len()];
            let mut staged: HashMap<(usize, usize), usize> = HashMap::new();
            let ne = c.num_experts;
            for l in 0..c.num_hidden_layers {
                let mut es: Vec<i32> = vec![];
                // BESPOKE_LAYER_TS: entries / experts by where they ran, against the residency table this step used
                let (mut hit_e, mut cpu_e, mut pcie_e, mut cpu_x, mut pcie_x, mut hit_x): (f64, f64, f64, Vec<i32>, Vec<i32>, Vec<i32>) = (0.0, 0.0, 0.0, vec![], vec![], vec![]);
                for q in 0..t * nr {
                    let (e, r) = (all[l * 8 * nr + q], rec[l * 8 * nr + q]);
                    // Strata policy: every entry (its usage counts routed entries)
                    if self.cache.strata || !es.contains(&e) {
                        es.push(e);
                    }
                    if r >= 0 {
                        staged.insert((l, e as usize), r as usize);
                    }
                    if self.layer_ts.is_some() && e >= 0 {
                        if self.resid_host[l * ne + e as usize] >= 0 {
                            hit_e += 1.0;
                            if !hit_x.contains(&e) { hit_x.push(e); }
                        } else if r >= 0 {
                            pcie_e += 1.0;
                            if !pcie_x.contains(&e) { pcie_x.push(e); }
                        } else {
                            cpu_e += 1.0;
                            if !cpu_x.contains(&e) { cpu_x.push(e); }
                        }
                    }
                }
                if let Some(ts) = self.layer_ts.as_mut() {
                    if let Some(&(ns, st)) = ts.last_hits.get(l) {
                        if ns > 0.0 {
                            let x = &mut ts.per_exp[t.min(8)][st as usize];
                            x[0] += ns;
                            x[1] += hit_x.len() as f64;
                            x[2] += 1.0;
                        }
                    }
                    for (a, v) in ts.cnt.iter_mut().zip([hit_e, cpu_x.len() as f64, cpu_e, pcie_x.len() as f64, pcie_e, hit_x.len() as f64]) {
                        *a += v;
                    }
                    ts.cnt_lw += 1.0;
                }
                routes[l] = es;
            }
            return Ok((routes, staged, t, h0));
        }
        let routes_flat = s.clone_dtoh(&self.route_idx)?;
        let mut routes: Vec<Vec<i32>> = routes_flat.chunks(nr).map(|c| c.to_vec()).collect();
        // The MTP layer (if any) did not run in this step: its routing slot is stale.
        for r in routes.iter_mut().skip(c.num_hidden_layers) {
            r.clear();
        }
        if std::env::var("BESPOKE_PREFETCH_EVAL").is_ok() {
            // Expert union over the last 5 tokens, per main layer (how much a 5-row verify could share).
            let cur: Vec<i32> = routes_flat[..c.num_hidden_layers * nr].to_vec();
            if self.route_hist.len() == 4 {
                for l in 0..c.num_hidden_layers {
                    let mut u: std::collections::HashSet<i32> = cur[l * nr..(l + 1) * nr].iter().copied().collect();
                    for h in &self.route_hist {
                        u.extend(h[l * nr..(l + 1) * nr].iter().copied());
                    }
                    self.union_stats[0] += u.len() as u64;
                    self.union_stats[1] += 1;
                }
                self.route_hist.pop_front();
            }
            self.route_hist.push_back(cur);
            let pred = s.clone_dtoh(&self.pred_idx)?;
            let ne = c.num_experts;
            for l in 1..c.num_hidden_layers {
                let pset: std::collections::HashSet<i32> = pred[l * nr..(l + 1) * nr].iter().copied().collect();
                for &e in &routes_flat[l * nr..(l + 1) * nr] {
                    let hit = pset.contains(&e) as u64;
                    self.pred_stats[0] += hit;
                    self.pred_stats[1] += 1;
                    if self.resid_host[l * ne + e as usize] < 0 {
                        self.pred_stats[2] += hit;
                        self.pred_stats[3] += 1;
                    }
                }
            }
        }
        let recs = s.clone_dtoh(&self.stage_rec)?;
        let mut staged: HashMap<(usize, usize), usize> = recs
            .iter()
            .enumerate()
            .filter(|(i, r)| **r >= 0 && i / nr < c.num_hidden_layers)
            .map(|(i, r)| ((i / nr, routes_flat[i] as usize), *r as usize))
            .collect();
        // Multi-row step (BESPOKE_CACHE_ALLROWS=0: last row only): every row's experts, once each per layer.
        let t = self.route_rows;
        if self.route_trace.is_some() {
            let nl = c.num_hidden_layers;
            if t > 1 && t <= 8 {
                let all = s.clone_dtoh(&self.route_all)?;
                for q in 0..t {
                    let e: Vec<u32> = (0..nl).flat_map(|l| (0..nr).map(move |j| (l, j))).map(|(l, j)| all[l * 8 * nr + q * nr + j] as u32).collect();
                    self.trace(0, nl as u8, &e, false);
                }
            } else {
                let e: Vec<u32> = routes_flat[..nl * nr].iter().map(|&x| x as u32).collect();
                self.trace(0, nl as u8, &e, false);
            }
        }
        if t > 1 && t <= 8 && std::env::var("BESPOKE_CACHE_ALLROWS").as_deref() != Ok("0") {
            let all = s.clone_dtoh(&self.route_all)?;
            let rec = s.clone_dtoh(&self.rec_all)?;
            let ne = c.num_experts;
            self.instr_routes(&all, &rec, t)?;
            for l in 0..c.num_hidden_layers {
                let mut es: Vec<i32> = vec![];
                // BESPOKE_LAYER_TS: entries / experts by where they ran, against the residency table this step used
                let (mut hit_e, mut cpu_e, mut pcie_e, mut cpu_x, mut pcie_x, mut hit_x): (f64, f64, f64, Vec<i32>, Vec<i32>, Vec<i32>) = (0.0, 0.0, 0.0, vec![], vec![], vec![]);
                for q in 0..t * nr {
                    let (e, r) = (all[l * 8 * nr + q], rec[l * 8 * nr + q]);
                    // Strata policy: every entry (its usage counts routed entries)
                    if self.cache.strata || !es.contains(&e) {
                        es.push(e);
                    }
                    if r >= 0 {
                        staged.insert((l, e as usize), r as usize);
                    }
                    if self.layer_ts.is_some() && e >= 0 {
                        if self.resid_host[l * ne + e as usize] >= 0 {
                            hit_e += 1.0;
                        } else if r >= 0 {
                            pcie_e += 1.0;
                            if !pcie_x.contains(&e) { pcie_x.push(e); }
                        } else {
                            cpu_e += 1.0;
                            if !cpu_x.contains(&e) { cpu_x.push(e); }
                        }
                    }
                }
                if let Some(ts) = self.layer_ts.as_mut() {
                    for (a, v) in ts.cnt.iter_mut().zip([hit_e, cpu_x.len() as f64, cpu_e, pcie_x.len() as f64, pcie_e]) {
                        *a += v;
                    }
                    ts.cnt_lw += 1.0;
                }
                routes[l] = es;
            }
        }
        Ok((routes, staged, t, h0))
    }

    /// Prints and clears the stage-stats window (BESPOKE_STAGE_STATS); `tag` marks a partial window.
    pub(crate) fn stage_stats_report(&mut self, tag: &str) {
        let Some(st) = self.stage_stats.as_mut() else { return };
        let v: Vec<f64> = st.0.iter().map(|&a| a as f64).collect();
        let n = v[6];
        if n > 0.0 {
            eprintln!("[stage stats] per round: rows {:.2}, hits {:.1}, misses {:.1} (staged {:.1}), admitted d2d {:.1} h2d {:.1}, {:.1} ms (mean of {n}{tag}), adapt swaps {}",
                      v[5] / n, v[0] / n, v[1] / n, v[2] / n, v[3] / n, v[4] / n, st.2.elapsed().as_secs_f64() * 1e3 / n, self.cache.swaps);
        }
        st.0 = [0; 7];
        st.2 = std::time::Instant::now();
    }

    fn cache_apply(&mut self, routes: Vec<Vec<i32>>, staged: HashMap<(usize, usize), usize>, t: usize, h0: std::time::Instant) -> Result<()> {
        let s = self.gpu.stream.clone();
        let ht = std::env::var("BESPOKE_HOST_TIME").is_ok();
        // The admission cap is per token: a t-row step admits up to t times as many.
        let h1 = std::time::Instant::now();
        let admit = self.cache.admit;
        self.cache.admit = admit * t.max(1);
        let stats0 = (self.cache.hits, self.cache.misses, self.cache.adm_d2d, self.cache.adm_h2d, staged.len());
        let r = self.cache.update(self.gpu, self.store, &routes, self.pos, &mut self.resid_host, &staged);
        if self.stage_stats.is_some() {
            // N.5a: per verify round, distinct (layer, expert) hits / misses, misses staged this round (the rest ran
            // from host memory or the CPU), admissions by source.
            let d = [self.cache.hits - stats0.0, self.cache.misses - stats0.1, stats0.4 as u64, self.cache.adm_d2d - stats0.2,
                     self.cache.adm_h2d - stats0.3, t as u64, 1];
            let st = self.stage_stats.as_mut().unwrap();
            for (a, v) in st.0.iter_mut().zip(d) {
                *a += v;
            }
            if st.0[6] >= st.1 {
                self.stage_stats_report("");
            }
        }
        self.cache.admit = admit;
        r?;
        let h2 = std::time::Instant::now();
        if !self.cache.strata {
            s.memcpy_htod(&self.resid_host, &mut self.resid_dev)?;
        }
        if self.cache.relabel {
            s.memcpy_htod(&self.cache.stage_addrs(), &mut self.stage_tab_dev)?;
            if let Some(d) = self.dma.as_ref() { d.set_addrs(&self.cache.stage_addrs()); }
        }
        if ht {
            use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
            static N: AtomicU64 = AtomicU64::new(0);
            static A: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
            let h3 = std::time::Instant::now();
            for (i, d) in [h1 - h0, h2 - h1, h3 - h2].iter().enumerate() {
                A[i].fetch_add(d.as_nanos() as u64, Relaxed);
            }
            if N.fetch_add(1, Relaxed) % 64 == 63 {
                let f = |i: usize| A[i].swap(0, Relaxed) as f64 / 64e6;
                eprintln!("[cache update] reads {:.2} ms, update {:.2} ms, resid upload {:.2} ms (mean of 64)", f(0), f(1), f(2));
            }
        }
        Ok(())
    }

    /// MTP draft after a decode step: from the step's final hidden state and the next token (the one just sampled,
    /// at position pos), logits for the token after it. The MTP layer appends its own K/V at the step's position.
    pub fn mtp_step(&mut self, next_token: u32) -> Result<Vec<f32>> {
        self.mtp_step_off(next_token, 0)
    }

    /// MTP draft at position pos - 1 + `offset` (offset > 0: chained drafts — each call leaves the MTP layer's
    /// output hidden state in `last_hs` for the next one).
    pub fn mtp_step_off(&mut self, next_token: u32, offset: usize) -> Result<Vec<f32>> {
        self.mtp_run(next_token, offset, false)
    }

    /// Greedy MTP draft: (argmax token, its probability), picked on the device (no logits copy).
    pub fn mtp_draft(&mut self, next_token: u32, offset: usize) -> Result<(u32, f32)> {
        self.mtp_mode = if Self::pick2() { 1 } else { 0 };
        let r = self.mtp_run(next_token, offset, true)?;
        Ok((r[0] as u32, r[1]))
    }

    /// SD2a: drafts publish their top-32 to mapped memory and the host spins on it (BESPOKE_DRAFT_SPIN=1; default off:
    /// served neutral, the round is GPU-bound — draft −0.16 ms, accept +0.27 ms per window, cuda L-192).
    fn draft_spin() -> bool {
        static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *V.get_or_init(|| std::env::var("BESPOKE_DRAFT_SPIN").as_deref() == Ok("1"))
    }

    /// The mapped draft buffer (65 words), allocated once outside any capture.
    fn draft_pub_alloc(&mut self) -> Result<()> {
        if self.dpub_host != 0 || !Self::draft_spin() {
            return Ok(());
        }
        let mut p: *mut std::ffi::c_void = std::ptr::null_mut();
        let r = unsafe { cudarc::driver::sys::cuMemHostAlloc(&mut p, 65 * 4, cudarc::driver::sys::CU_MEMHOSTALLOC_DEVICEMAP) };
        ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "cuMemHostAlloc (draft): {r:?}");
        unsafe { std::ptr::write_bytes(p as *mut u8, 0, 65 * 4) };
        let mut d: cudarc::driver::sys::CUdeviceptr = 0;
        let r = unsafe { cudarc::driver::sys::cuMemHostGetDevicePointer_v2(&mut d, p, 0) };
        ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "cuMemHostGetDevicePointer (draft): {r:?}");
        self.dpub_host = p as usize;
        self.dpub_dev = d;
        Ok(())
    }

    fn draft_publish_launch(&mut self) -> Result<()> {
        if self.dpub_dev == 0 {
            return Ok(());
        }
        let s = self.gpu.stream.clone();
        let out = self.dpub_dev;
        let mut b = s.launch_builder(&self.k.draft_publish);
        b.arg(&self.mtp_tk_ids).arg(&self.mtp_tk_vals).arg(&mut self.dpub_ctr).arg(&out);
        unsafe { b.launch(grid(1, 64, 0))? };
        Ok(())
    }

    /// MTP draft's top-32 (token, logit) pairs, descending (approximate top-k; for sampled drafts).
    pub fn mtp_draft_topk(&mut self, next_token: u32, offset: usize) -> Result<Vec<(u32, f32)>> {
        let t0 = std::time::Instant::now();
        // mode 3 (draft-policy-calibration.md, factor D): the top-32 and the full-softmax top-1 probability
        let full = bespoke_cpu::ab_var("BESPOKE_SPEC_CONF").as_deref() == Some("full") || std::env::var("BESPOKE_SPEC_CALIB").is_ok();
        self.mtp_mode = if Self::pick2() { if full { 3 } else { 2 } } else { 0 };
        let r = self.mtp_run(next_token, offset, true)?;
        self.draft_pfull = if r.len() == 2 { Some(r[1]) } else { None };
        let t1 = std::time::Instant::now();
        if self.dpub_dev != 0 {
            // spin on the sequence word (Strata's MtpDrafter: cpu pause, a stream query every 1,024 spins)
            let want = self.dpub_want;
            let seq = self.dpub_host as *const u32;
            let mut spins = 0u32;
            let mut ok = true;
            while unsafe { std::ptr::read_volatile(seq) } != want {
                std::hint::spin_loop();
                spins = spins.wrapping_add(1);
                if spins & 1023 == 0 {
                    let r = unsafe { cudarc::driver::sys::cuStreamQuery(self.gpu.stream.cu_stream()) };
                    if r != cudarc::driver::sys::CUresult::CUDA_ERROR_NOT_READY && unsafe { std::ptr::read_volatile(seq) } != want {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
                let w = unsafe { std::slice::from_raw_parts(self.dpub_host as *const u32, 65) };
                return Ok((0..32)
                    .map(|j| (w[1 + j] as i32, f32::from_bits(w[33 + j])))
                    .filter(|(i, _)| *i >= 0 && *i != 0x7fffffff)
                    .map(|(i, v)| (self.dmap(i) as u32, v))
                    .collect());
            }
            // the publish did not arrive (no graph ran it): resynchronize the counter, then the copy path
            self.gpu.stream.synchronize()?;
            self.dpub_want = unsafe { std::ptr::read_volatile(seq) };
        }
        let s = self.gpu.stream.clone();
        // Both 32-entry rows with one sync (D.S W1.3).
        let (mut ids, mut vals) = (vec![0i32; 32], vec![0f32; 32]);
        unsafe {
            use cudarc::driver::DevicePtr;
            let st = s.cu_stream();
            for (dst, src, n) in [(ids.as_mut_ptr() as *mut std::ffi::c_void, self.mtp_tk_ids.device_ptr(&s).0, 128usize),
                                  (vals.as_mut_ptr() as *mut std::ffi::c_void, self.mtp_tk_vals.device_ptr(&s).0, 128usize)] {
                let rc = cudarc::driver::sys::cuMemcpyDtoHAsync_v2(dst, src, n, st);
                ensure!(rc == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "top-k copy: {rc:?}");
            }
        }
        s.synchronize()?;
        if std::env::var("BESPOKE_HOST_TIME").is_ok() {
            use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
            static N: AtomicU64 = AtomicU64::new(0);
            static A: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
            A[0].fetch_add((t1 - t0).as_nanos() as u64, Relaxed);
            A[1].fetch_add(t1.elapsed().as_nanos() as u64, Relaxed);
            if N.fetch_add(1, Relaxed) % 256 == 255 {
                let f = |i: usize| A[i].swap(0, Relaxed) as f64 / 256e6;
                eprintln!("[mtp draft] run {:.2} ms, top-k copy {:.2} ms (mean of 256; run includes graph + bookkeeping at offset 0)", f(0), f(1));
            }
        }
        Ok(ids.into_iter().zip(vals).filter(|(i, _)| *i >= 0 && *i != 0x7fffffff).map(|(i, v)| (self.dmap(i) as u32, v)).collect())
    }

    /// Each of `t` logit rows' top-32 (id, logit), descending (ties: lower id): two-phase kernels with 8 candidates per
    /// thread, then 32 ids + logits per row copied to the host instead of the whole vocabulary.
    /// cuda L-185: the verify graph computes the candidates itself (BESPOKE_CANDS_GRAPH=0: after the graph, topk_rows).
    pub(crate) fn cands_graph_on() -> bool {
        static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *V.get_or_init(|| std::env::var("BESPOKE_CANDS_GRAPH").as_deref() != Ok("0"))
    }

    /// topk_rows' two launches for `t` rows of `lg`, writing [t][64] (ids, value bits) at device pointer `out`.
    pub(crate) fn topk_rows_into(&self, s: &Arc<cudarc::driver::CudaStream>, lg: &CudaSlice<f32>, t: usize, out: u64) -> Result<()> {
        const G: usize = 64;
        let (n, m) = (self.cfg.vocab_size as i32, (G * 32) as i32);
        let (mut cv, mut ci) = (tmp::<f32>(s, t * G * 32)?, tmp::<i32>(s, t * G * 32)?);
        let mut b = s.launch_builder(&self.k.topk32_part_rows);
        b.arg(lg).arg(&n).arg(&mut cv).arg(&mut ci);
        unsafe { b.launch(LaunchConfig { grid_dim: (G as u32, t as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 })? };
        let mut b = s.launch_builder(&self.k.topk32_merge_rows);
        b.arg(&cv).arg(&ci).arg(&m).arg(&out);
        unsafe { b.launch(grid(t, 1024, 0))? };
        Ok(())
    }

    /// Rows of [t][64] (ids, value bits) as topk_rows returns them.
    pub(crate) fn parse_cands(h: &[i32], t: usize) -> Vec<Vec<(u32, f32)>> {
        (0..t)
            .map(|r| (0..32).filter(|&j| h[r * 64 + j] >= 0 && h[r * 64 + j] != 0x7fffffff)
                .map(|j| (h[r * 64 + j] as u32, f32::from_bits(h[r * 64 + 32 + j] as u32))).collect())
            .collect()
    }

    pub(crate) fn topk_rows(&self, lg: &CudaSlice<f32>, t: usize) -> Result<Vec<Vec<(u32, f32)>>> {
        let s = self.gpu.stream.clone();
        let v = self.cfg.vocab_size;
        const G: usize = 64;
        let (n, m) = (v as i32, (G * 32) as i32);
        // cuda L-183: all rows in two launches and one copy (BESPOKE_TOPK_ROWS=0: per-row launches, two copies)
        if std::env::var("BESPOKE_TOPK_ROWS").as_deref() != Ok("0") {
            let (mut cv, mut ci) = (tmp::<f32>(&s, t * G * 32)?, tmp::<i32>(&s, t * G * 32)?);
            let mut out = tmp::<i32>(&s, t * 64)?;
            let mut b = s.launch_builder(&self.k.topk32_part_rows);
            b.arg(lg).arg(&n).arg(&mut cv).arg(&mut ci);
            unsafe { b.launch(LaunchConfig { grid_dim: (G as u32, t as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 })? };
            let mut b = s.launch_builder(&self.k.topk32_merge_rows);
            b.arg(&cv).arg(&ci).arg(&m).arg(&mut out);
            unsafe { b.launch(grid(t, 1024, 0))? };
            let h = s.clone_dtoh(&out)?;
            return Ok((0..t)
                .map(|r| (0..32).filter(|&j| h[r * 64 + j] >= 0 && h[r * 64 + j] != 0x7fffffff)
                    .map(|j| (h[r * 64 + j] as u32, f32::from_bits(h[r * 64 + 32 + j] as u32))).collect())
                .collect());
        }
        let (mut ids, mut vals) = (tmp::<i32>(&s, t * 32)?, tmp::<f32>(&s, t * 32)?);
        let (mut cv, mut ci) = (tmp::<f32>(&s, G * 32)?, tmp::<i32>(&s, G * 32)?);
        for r in 0..t {
            let row = lg.slice(r * v..(r + 1) * v);
            let mut b = s.launch_builder(&self.k.topk32_part);
            b.arg(&row).arg(&n).arg(&mut cv).arg(&mut ci);
            unsafe { b.launch(grid(G, 128, 0))? };
            let mut oi = ids.slice_mut(r * 32..(r + 1) * 32);
            let mut ov = vals.slice_mut(r * 32..(r + 1) * 32);
            let mut b = s.launch_builder(&self.k.topk32_merge);
            b.arg(&cv).arg(&ci).arg(&m).arg(&mut oi).arg(&mut ov);
            unsafe { b.launch(grid(1, 1024, 0))? };
        }
        let (ih, vh) = (s.clone_dtoh(&ids)?, s.clone_dtoh(&vals)?);
        Ok((0..t)
            .map(|r| (0..32).filter(|&j| ih[r * 32 + j] >= 0 && ih[r * 32 + j] != 0x7fffffff).map(|j| (ih[r * 32 + j] as u32, vh[r * 32 + j])).collect())
            .collect())
    }

    /// Two-phase draft picks computing only the pick the caller reads (cuda LOG L-077; default on, BESPOKE_PICK2=0 off).
    fn pick2() -> bool {
        static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *V.get_or_init(|| std::env::var("BESPOKE_PICK2").as_deref() != Ok("0"))
    }

    /// Token embeddings into `out` ([rows][hc][h] f32): gathered on the device from the token ids at prm[8 r + 7]
    /// (D.S.W0b), else the host-staged rows copied in (capturable either way).
    pub(crate) fn emb_stage_into(&self, s: &Arc<cudarc::driver::CudaStream>, prm: u64, out: u64, host: *const f32, rows: usize, hc: usize) -> Result<()> {
        let h = self.cfg.hidden_size;
        if self.gg_emb.is_some() {
            return self.gg_emb_into(s, prm, out, rows, hc);
        }
        if self.emb_tab != 0 {
            let (hi, hci) = (h as i32, hc as i32);
            let mut b = s.launch_builder(&self.k.emb_gather);
            b.arg(&self.emb_tab).arg(&self.emb_bf16).arg(&prm).arg(&hi).arg(&hci).arg(&out);
            unsafe { b.launch(grid(rows, 256, 0))? };
            return Ok(());
        }
        let r = unsafe { cudarc::driver::sys::cuMemcpyHtoDAsync_v2(out, host as *const _, rows * hc * h * 4, s.cu_stream()) };
        ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "embedding staging copy: {r:?}");
        Ok(())
    }

    /// The MTP pick (index, probability): two async copies into pinned memory, one sync (D.S.W1 4a; was two
    /// blocking copies per draft).
    fn read_pick(&self) -> Result<(i32, f32)> {
        use cudarc::driver::DevicePtr;
        let s = &self.gpu.stream;
        unsafe {
            for (k, src) in [(0usize, self.mtp_pick_i.device_ptr(s).0), (1, self.mtp_pick_f.device_ptr(s).0)] {
                let r = cudarc::driver::sys::cuMemcpyDtoHAsync_v2(self.pick_host.add(k) as *mut _, src, 4, s.cu_stream());
                ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "pick copy: {r:?}");
            }
        }
        s.synchronize()?;
        let (i, f) = unsafe { (*self.pick_host as i32, f32::from_bits(*self.pick_host.add(1))) };
        Ok((i, f))
    }

    /// A greedy draft's pick index → token id (identity without a draft-head subset).
    fn dmap(&self, i: i32) -> i32 {
        // in-run A/B (BESPOKE_AB_FEATURE=fullhead): arm 1 drafts over the whole vocabulary (lm_head)
        if bespoke_cpu::ab_feature("fullhead") {
            return i;
        }
        match &self.dvocab {
            Some(v) if i >= 0 && (i as usize) < v.len() => v[i as usize],
            _ => i,
        }
    }

    fn mtp_run(&mut self, next_token: u32, offset: usize, greedy_only: bool) -> Result<Vec<f32>> {
        self.flush_cache()?;
        // SD2a: the mapped draft buffer exists before any draft graph is captured; every run that publishes (all modes
        // but the greedy pick alone) advances the sequence the host waits for
        self.draft_pub_alloc()?;
        if self.dpub_dev != 0 && greedy_only && (self.mtp_mode != 1 || !Self::pick2()) {
            self.dpub_want = self.dpub_want.wrapping_add(1);
        }
        let c = self.cfg.clone();
        let lm = c.num_hidden_layers;
        ensure!(self.layers.len() > lm, "MTP layer not loaded (BESPOKE_MTP=1)");
        ensure!(self.pos > 0, "MTP needs a decode step first");
        let h = c.hidden_size;
        let s = self.gpu.stream.clone();
        let p = self.pos - 1 + offset;
        ensure!(p < self.max_ctx, "context full");
        self.ensure_kv(p + 1)?;
        // Per-position scalars for the MTP layer's attention (same rules as the step at p), staged in pinned memory
        // with the token's embedding row (copied in by the body, so the body can be graph-captured).
        let ratio = c.indexer_compress_ratio;
        let n_vis = p + 1;
        let mw = mtp_dense_window();
        let dense = mw == 0 && n_vis <= c.indexer_budget;
        let nb = n_vis / ratio;
        let n_sel = if mw > 0 { n_vis.min(mw) } else if dense { n_vis } else { c.indexer_budget + (n_vis - nb * ratio) };
        let prm = [p as i32, n_vis as i32, n_sel as i32, nb as i32, n_sel.div_ceil(64) as i32, 0, 0, next_token as i32];
        let emb = if self.emb_tab == 0 { self.ck.row_f32(&format!("{P}.embed_tokens.weight"), next_token as usize)? } else { vec![0f32; h] };
        unsafe {
            std::ptr::copy_nonoverlapping(emb.as_ptr(), self.emb_host, h);
            std::ptr::copy_nonoverlapping(prm.as_ptr(), self.prm_host, prm.len());
        }
        let saved_pos = self.pos;
        self.pos = p;
        let graphs_on = greedy_only && self.prof.is_none() && std::env::var("BESPOKE_GRAPH").as_deref() != Ok("0");
        let r = if graphs_on {
            let bucket = (!dense) as usize + 2 * self.mtp_mode + 8 * (bespoke_cpu::ab_arm() as usize).min(7);
            let res = (|| -> Result<()> {
                if self.graphs_mtp[bucket].is_none() {
                    if vram_log_on() {
                        vram_log(&format!("draft graph capture (bucket {bucket})"));
                    }
                    self.copy_tail.borrow_mut().take();
                    s.begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
                    let r = self.mtp_body(true);
                    let _ = self.join_copy();
                    let g = s.end_capture(cudarc::driver::sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)?;
                    r?;
                    self.graphs_mtp[bucket] = Some(g.ok_or_else(|| anyhow!("empty graph"))?);
                }
                launch_timed(1, self.graphs_mtp[bucket].as_ref().unwrap())?;
                Ok(())
            })();
            res.and_then(|_| {
                // the previous verify's cache update, on the host while the GPU drafts (cuda L-183)
                if Self::flush_late() {
                    self.flush_cache()?;
                }
                // Top-32 only (pick2 mode 2): the pick is not computed, nothing to read (D.S W1.3).
                if self.mtp_mode == 2 && Self::pick2() {
                    return Ok(vec![]);
                }
                let (i, f) = self.read_pick()?;
                Ok(vec![self.dmap(i) as f32, f])
            })
        } else {
            self.mtp_body(greedy_only).and_then(|lg| match lg {
                Some(lg) => Ok(s.clone_dtoh(&lg)?),
                None => {
                    let (i, f) = (s.clone_dtoh(&self.mtp_pick_i)?[0], s.clone_dtoh(&self.mtp_pick_f)?[0]);
                    Ok(vec![self.dmap(i) as f32, f])
                }
            })
        };
        self.pos = saved_pos;
        let logits = r?;
        // BESPOKE_HOST_TIME: the draft graph's own GPU wait, apart from the bookkeeping below (whose first read would
        // otherwise absorb it in the top-k path)
        let ht = std::env::var("BESPOKE_HOST_TIME").is_ok();
        if ht && offset == 0 {
            use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
            static N: AtomicU64 = AtomicU64::new(0);
            static A: AtomicU64 = AtomicU64::new(0);
            let tw = std::time::Instant::now();
            s.synchronize()?;
            A.fetch_add(tw.elapsed().as_nanos() as u64, Relaxed);
            if N.fetch_add(1, Relaxed) % 256 == 255 {
                eprintln!("[mtp draft] first draft's GPU wait {:.2} ms (mean of 256)", A.swap(0, Relaxed) as f64 / 256e6);
            }
        }
        let tb = std::time::Instant::now();
        // Expert cache bookkeeping for the MTP layer (first draft of a round only: chained drafts reuse it; none with
        // the Strata policy, which pins the layer).
        if offset == 0 && !self.cache.strata {
            let nr = c.num_experts_per_tok;
            let routes_flat = s.clone_dtoh(&self.route_idx)?;
            let recs = s.clone_dtoh(&self.stage_rec)?;
            let mut routes: Vec<Vec<i32>> = vec![vec![]; self.layers.len()];
            routes[lm] = routes_flat[lm * nr..(lm + 1) * nr].to_vec();
            if self.route_trace.is_some() {
                let e: Vec<u32> = routes[lm].iter().map(|&x| x as u32).collect();
                self.trace(1, lm as u8, &e, false);
            }
            let staged: HashMap<(usize, usize), usize> = (0..nr)
                .filter(|&j| recs[lm * nr + j] >= 0)
                .map(|j| ((lm, routes_flat[lm * nr + j] as usize), recs[lm * nr + j] as usize))
                .collect();
            self.cache.update(self.gpu, self.store, &routes, self.pos, &mut self.resid_host, &staged)?;
            s.memcpy_htod(&self.resid_host, &mut self.resid_dev)?;
            if self.cache.relabel {
                s.memcpy_htod(&self.cache.stage_addrs(), &mut self.stage_tab_dev)?;
                if let Some(d) = self.dma.as_ref() { d.set_addrs(&self.cache.stage_addrs()); }
            }
            if std::env::var("BESPOKE_HOST_TIME").is_ok() {
                use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
                static N: AtomicU64 = AtomicU64::new(0);
                static A: AtomicU64 = AtomicU64::new(0);
                A.fetch_add(tb.elapsed().as_nanos() as u64, Relaxed);
                if N.fetch_add(1, Relaxed) % 256 == 255 {
                    eprintln!("[mtp draft] bookkeeping {:.2} ms (mean of 256)", A.swap(0, Relaxed) as f64 / 256e6);
                }
            }
        }
        Ok(logits)
    }

    /// The MTP layer on (embedding row in emb_host, scalars in prm_host, main hidden in last_hs): writes its output
    /// hidden to last_hs; greedy: the pick into mtp_pick_i / mtp_pick_f (returns None), else the device logits.
    fn mtp_body(&mut self, greedy: bool) -> Result<Option<CudaSlice<f32>>> {
        let c = self.cfg.clone();
        let lm = c.num_hidden_layers;
        let (h, hc) = (c.hidden_size, c.hc_count);
        let s = self.gpu.stream.clone();
        use cudarc::driver::DevicePtr;
        let cp = |dst: u64, src: *const std::ffi::c_void, bytes: usize| -> Result<()> {
            let r = unsafe { cudarc::driver::sys::cuMemcpyHtoDAsync_v2(dst, src, bytes, s.cu_stream()) };
            ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "staging copy: {r:?}");
            Ok(())
        };
        cp(self.prm_dev.device_ptr(&s).0, self.prm_host as *const _, 64)?;
        self.emb_stage_into(&s, self.prm_dev.device_ptr(&s).0, self.emb_dev.device_ptr(&s).0, self.emb_host, 1, 1)?;
        s.memset_zeros(&mut self.stage_ctr)?;
        let mut e = tmp::<f32>(&s, h)?;
        s.memcpy_dtod(&self.emb_dev.slice(0..h), &mut e)?;
        let en = self.rmsnorm(&e, "mtp.pre_fc_norm_embedding.weight", h, 1)?;
        let e2 = self.lin("mtp.fc_embedding", &en)?;
        // One RMS over all 4 streams (default), or one per stream (BESPOKE_MTP_HNORM=stream).
        let hn = if std::env::var("BESPOKE_MTP_HNORM").as_deref() == Ok("stream") {
            self.rmsnorm(&self.last_hs, "mtp.pre_fc_norm_hidden.weight", h, hc)?
        } else {
            self.rmsnorm(&self.last_hs, "mtp.pre_fc_norm_hidden.weight", hc * h, 1)?
        };
        // fc_hidden on every stream at once (T = hc rows), then the embedding branch added to each.
        let mut rs = self.lin_rows("mtp.fc_hidden", &hn, hc)?;
        {
            let (hi, hci, one) = (h as i32, hc as i32, 1i32);
            let mut b = s.launch_builder(&self.k.add_bcast);
            b.arg(&mut rs).arg(&e2).arg(&hi).arg(&hci).arg(&one);
            unsafe { b.launch(cfg1(hc * h, 256))? };
        }
        let (mixed, inj) = self.gated_residual_fused("mtp.layers.0.attn_hyper_connection", &mut rs, None, true)?;
        let out = self.attention(lm, &mixed)?;
        let (mixed, inj) = self.gated_residual_fused("mtp.layers.0.mlp_hyper_connection", &mut rs, Some((&out, inj.as_ref().unwrap())), true)?;
        let out = self.moe(lm, &mixed)?;
        let (mixed, _) = self.gated_residual_fused("mtp.hyper_connection_mixer", &mut rs, Some((&out, inj.as_ref().unwrap())), false)?;
        s.memcpy_dtod(&rs, &mut self.last_hs)?;
        // Greedy drafts over the draft-head subset when one is loaded (indices mapped back in mtp_run / topk).
        let dh = greedy && self.dvocab.is_some() && !bespoke_cpu::ab_feature("fullhead");
        let lg = if dh { self.gemv("mtp.draft_head", &mixed)? } else { self.lin("lm_head", &mixed)? };
        if !greedy {
            return Ok(Some(lg));
        }
        let n = lg.len() as i32;
        if Self::pick2() {
            // Two-phase picks (N.3a), only the one the caller reads (mode 1: argmax + prob, mode 2: top-32).
            const G: usize = 64;
            let gi = G as i32;
            if self.mtp_mode != 2 {
                let (mut pm, mut ps, mut pi) = (tmp::<f32>(&s, G)?, tmp::<f32>(&s, G)?, tmp::<i32>(&s, G)?);
                let mut b = s.launch_builder(&self.k.argmax_part);
                b.arg(&lg).arg(&n).arg(&mut pm).arg(&mut ps).arg(&mut pi);
                unsafe { b.launch(grid(G, 256, 0))? };
                let mut b = s.launch_builder(&self.k.argmax_final);
                b.arg(&pm).arg(&ps).arg(&pi).arg(&gi).arg(&mut self.mtp_pick_i).arg(&mut self.mtp_pick_f);
                unsafe { b.launch(grid(1, 32, 0))? };
            }
            if self.mtp_mode != 1 {
                let (mut cv, mut ci) = (tmp::<f32>(&s, G * 32)?, tmp::<i32>(&s, G * 32)?);
                let mut b = s.launch_builder(&self.k.topk32_part);
                b.arg(&lg).arg(&n).arg(&mut cv).arg(&mut ci);
                unsafe { b.launch(grid(G, 256, 0))? };
                let m = (G * 32) as i32;
                let mut b = s.launch_builder(&self.k.topk32_merge);
                b.arg(&cv).arg(&ci).arg(&m).arg(&mut self.mtp_tk_ids).arg(&mut self.mtp_tk_vals);
                unsafe { b.launch(grid(1, 1024, 0))? };
                self.draft_publish_launch()?;
            }
            return Ok(None);
        }
        let mut b = s.launch_builder(&self.k.argmax_prob);
        b.arg(&lg).arg(&n).arg(&mut self.mtp_pick_i).arg(&mut self.mtp_pick_f);
        unsafe { b.launch(grid(1, 1024, 0))? };
        // Top-32 logits too (speculative sampling's draft distribution).
        let mut b = s.launch_builder(&self.k.topk32);
        b.arg(&lg).arg(&n).arg(&mut self.mtp_tk_ids).arg(&mut self.mtp_tk_vals);
        unsafe { b.launch(grid(1, 1024, 0))? };
        self.draft_publish_launch()?;
        Ok(None)
    }

    fn attention(&mut self, l: usize, x: &CudaSlice<f32>) -> Result<CudaSlice<f32>> {
        let c = self.cfg.clone();
        let p = format!("{}.self_attn", layer_name(&c, l));
        // Neon #5: MTP with dense sliding window (mw > 0) never reads QSA indexer outputs — skip index_qk_proj + qsa_index.
        let skip_ix = l == c.num_hidden_layers && mtp_dense_window() > 0 && std::env::var("BESPOKE_MTP_SKIP_IX").as_deref() != Ok("0");
        let (q_raw, k_raw, v_raw, qk_ix) = if skip_ix {
            let mut pr = self.lins(&[format!("{p}.q_proj"), format!("{p}.k_proj"), format!("{p}.v_proj")], x, 1)?;
            let (v, k, q) = (pr.pop().unwrap(), pr.pop().unwrap(), pr.pop().unwrap());
            (q, k, v, None)
        } else {
            let mut pr = self.lins(&[format!("{p}.q_proj"), format!("{p}.k_proj"), format!("{p}.v_proj"), format!("{p}.indexer.index_qk_proj")], x, 1)?;
            let (ix, v, k, q) = (pr.pop().unwrap(), pr.pop().unwrap(), pr.pop().unwrap(), pr.pop().unwrap());
            (q, k, v, Some(ix))
        };
        self.mark_ev("a_proj")?;
        use cudarc::driver::DevicePtr;
        let prm = self.prm_dev.device_ptr(&self.gpu.stream).0;
        let ix_v = match qk_ix.as_ref() {
            Some(b) => b.slice(..),
            None => q_raw.slice(0..0),
        };
        let att = self.attention_core(l, &q_raw.slice(..), &k_raw.slice(..), &v_raw.slice(..), &ix_v, prm, self.pos)?;
        let o = self.lin(&format!("{p}.o_proj"), &att)?;
        self.mark_ev("a_oproj")?;
        Ok(o)
    }

    /// Attention of one row after the projections: q_raw [nh * 2 * hd], k_raw / v_raw [nkv * hd], qk_ix (indexer);
    /// `prm` = device pointer to the row's scalars [pos, n_vis, n_sel, nb, nch], `pos` its position (host side,
    /// for the dense / QSA choice). Returns the gated attention output [nh * hd].
    #[allow(clippy::too_many_arguments)]
    /// KV streaming (Phase K): make every page the selections of `nrows` rows name resident in layer `l`'s pool
    /// (kv_resolve, then kv_copy from the host copy) and return the selections remapped to physical rows for the
    /// unchanged attention kernels; None when the layer is not streamed. `sel` None = the dense branch (positions
    /// 0 .. n-1); rows at stride `max_sel`, row r's count at prm[8 r + 2]. Capturable (counts read on the device).
    pub(crate) fn kv_resolve(&mut self, l: usize, sel: Option<&CudaSlice<i32>>, prm: u64, nrows: usize, max_sel: usize) -> Result<Option<CudaSlice<i32>>> {
        use cudarc::driver::DevicePtr;
        let s = self.gpu.stream.clone();
        let Some(kv) = self.layers[l].kvs.as_ref() else { return Ok(None) };
        let (map, nb, ns, dk, dv) = (kv.map.device_ptr(&s).0, kv.n_blocks as i32, kv.n_slots as i32, kv.dev_k, kv.dev_v);
        let st = &self.layers[l];
        let (sk, sv) = (st.kcache.as_ref().unwrap().device_ptr(&s).0, st.vcache.as_ref().unwrap().device_ptr(&s).0);
        let mut out = tmp::<i32>(&s, nrows.max(1) * max_sel)?;
        let selp: u64 = sel.map(|x| x.device_ptr(&s).0).unwrap_or(0);
        let (stri, nri) = (max_sel as i32, nrows as i32);
        {
            let mut b = s.launch_builder(&self.k.kv_resolve);
            b.arg(&map).arg(&nb).arg(&ns).arg(&selp).arg(&stri).arg(&prm).arg(&nri).arg(&mut out);
            unsafe { b.launch(grid(1, 1024, 0))? };
        }
        self.mark_ev("kv_resolve")?;
        if kv_q8() {
            // q8 records dequantized into the pool (WORKPLAN Q.2).
            let (nkv, hd) = (self.cfg.num_key_value_heads as i32, self.cfg.head_dim as i32);
            let mut b = s.launch_builder(&self.k.kv_copy_q8);
            b.arg(&map).arg(&nb).arg(&ns).arg(&dk).arg(&dv).arg(&sk).arg(&sv).arg(&nkv).arg(&hd);
            unsafe { b.launch(grid(96, 128, 0))? };
        } else {
            let blk = (KVP * self.cfg.num_key_value_heads * self.cfg.head_dim) as i32;
            let mut b = s.launch_builder(&self.k.kv_copy);
            b.arg(&map).arg(&nb).arg(&ns).arg(&dk).arg(&dv).arg(&sk).arg(&sv).arg(&blk);
            unsafe { b.launch(grid(96, 128, 0))? };
        }
        self.mark_ev("kv_copy")?;
        Ok(Some(out))
    }

    /// KV streaming, prefill (Phase K, Strata's staging pool): device pointers (K, V) of a full-layer identity copy of
    /// layer `l`'s K / V that a pass of `t` rows at p0 appends into and reads; None when the layer is not streamed.
    /// The copy lives for the whole prefill pass (`kv_pf_end`): consecutive micro-batches of a layer reuse it, so the
    /// prefix [0, p0) is staged in from the host copy once per layer per pass (DMA on the main stream). Pair every call
    /// with `kv_publish`.
    pub(crate) fn kv_stage_in(&mut self, l: usize, p0: usize, t: usize, kv_only: bool) -> Result<Option<(u64, u64)>> {
        use cudarc::driver::DevicePtr;
        let s = self.gpu.stream.clone();
        let kvp = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let Some(kv) = self.layers[l].kvs.as_ref() else { return Ok(None) };
        ensure!(p0 + t <= kv.cells, "context full: the KV host copy holds {} cells", kv.cells);
        // kv_only (no attention reads the prefix): the copy holds only the pages the rows touch.
        let from = if kv_only { p0 / KVP * KVP } else { 0 };
        let base = |k: &CudaSlice<f16>, f: usize| k.device_ptr(&s).0 - (f * kvp * 2) as u64;
        let ro = self.pf_rec_only.get();
        if let Some((ll, end, cap, f, k, v, _)) = self.kv_pf.as_ref() {
            if *ll == l && *end == p0 && p0 + t <= *cap && *f <= from {
                return Ok(Some(if ro { (0, 0) } else { (base(k, *f), base(v, *f)) }));
            }
        }
        // A prefetch for this layer and pass (K.2b): the main stream waits for it (the exposed part is timed).
        if !kv_only && matches!(self.kv_pre.as_ref(), Some(pre) if pre.0 == l && pre.1 == p0 && p0 + t <= pre.2) {
            let (_, _, cap, k, v, recs, ready) = self.kv_pre.take().unwrap();
            let timed = std::env::var("BESPOKE_KV_STATS").is_ok();
            let e0 = if timed { Some(s.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?) } else { None };
            s.wait(&ready)?;
            if let Some(e0) = e0 {
                let e1 = s.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?;
                self.kv_tm.push((e0, e1, 3));
            }
            let ptrs = if ro { (0, 0) } else { (k.device_ptr(&s).0, v.device_ptr(&s).0) };
            if let (Some((rk, rv)), false) = (recs.as_ref(), ro) {
                self.kv_deq(rk.device_ptr(&s).0, rv.device_ptr(&s).0, ptrs.0, ptrs.1, 0, p0)?;
            }
            self.kv_pf = Some((l, p0, cap, 0, k, v, recs));
            return Ok(Some(ptrs));
        }
        self.kv_pf = None;
        let (hk, hv) = (kv.host_k, kv.host_v);
        let cap = (p0 + t).max(self.kv_pf_end).min(kv.cells).div_ceil(KVP) * KVP;
        // L-211: a records-only pass keeps no f16 copy (1-element placeholders; the pointers handed out are null)
        let nf = if ro { 1 } else { (cap - from) * kvp };
        let k = tmp::<f16>(&s, nf)?;
        let v = tmp::<f16>(&s, nf)?;
        let timed = std::env::var("BESPOKE_KV_STATS").is_ok();
        let e0 = if timed { Some(s.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?) } else { None };
        let rec = kv.kv_cell;
        let recs: KvRecs = if kv_q8() { Some((tmp::<u8>(&s, (cap - from) * rec)?, tmp::<u8>(&s, (cap - from) * rec)?)) } else { None };
        if let (Some((rk, rv)), true) = (recs.as_ref(), p0 > from) {
            // q8 (WORKPLAN Q.2): the prefix's records by DMA, dequantized into the staging copy.
            let n = (p0 - from) * rec;
            for (d, h) in [(rk.device_ptr(&s).0, hk), (rv.device_ptr(&s).0, hv)] {
                for (o, len) in pin_split_at(from * rec, n, 65536 * rec) {
                    let r = unsafe { cudarc::driver::sys::cuMemcpyHtoDAsync_v2(d + o as u64, h.add(from * rec + o) as *const _, len, s.cu_stream()) };
                    ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "KV stage-in (q8): {r:?}");
                }
            }
            let fr = (from * rec) as u64;
            if !ro {
                self.kv_deq(rk.device_ptr(&s).0 - fr, rv.device_ptr(&s).0 - fr, base(&k, from), base(&v, from), from, p0)?;
            }
        } else if p0 > from {
            let n = (p0 - from) * kvp * 2;
            for (d, h) in [(k.device_ptr(&s).0, hk), (v.device_ptr(&s).0, hv)] {
                for (o, len) in pin_split(from * kvp * 2, n) {
                    let r = unsafe { cudarc::driver::sys::cuMemcpyHtoDAsync_v2(d + o as u64, h.add(from * kvp * 2 + o) as *const _, len, s.cu_stream()) };
                    ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "KV stage-in: {r:?}");
                }
            }
        }
        if let Some(e0) = e0 {
            let e1 = s.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?;
            self.kv_tm.push((e0, e1, 0));
        }
        let per = if recs.is_some() { rec } else { kvp * 2 };
        let kvs = self.layers[l].kvs.as_mut().unwrap();
        kvs.pf_in += (2 * (p0 - from) * per) as u64;
        kvs.pf_passes += 1;
        let ptrs = if ro { (0, 0) } else { (base(&k, from), base(&v, from)) };
        self.kv_pf = Some((l, p0, cap, from, k, v, recs));
        Ok(Some(ptrs))
    }

    /// Dequantize q8 records of cells [c0, c1) into fp16 rows (base pointers: cell c at c * rec / c * kvp * 2).
    fn kv_deq(&self, rk: u64, rv: u64, k: u64, v: u64, c0: usize, c1: usize) -> Result<()> {
        if c1 <= c0 {
            return Ok(());
        }
        let s = &self.gpu.stream;
        let (nkv, hd) = (self.cfg.num_key_value_heads as i32, self.cfg.head_dim as i32);
        let (a, b_) = (c0 as i64, c1 as i64);
        let mut b = s.launch_builder(&self.k.kv_deq_rows);
        b.arg(&rk).arg(&rv).arg(&k).arg(&v).arg(&a).arg(&b_).arg(&nkv).arg(&hd);
        unsafe { b.launch(grid(((c1 - c0) * self.cfg.num_key_value_heads * self.cfg.head_dim).div_ceil(256).min(82 * 16), 256, 0))? };
        Ok(())
    }

    /// q8 KV: device record base pointers (K, V; cell c at c * rec) of layer `l`'s live staging copy for attn_prep_rows;
    /// (0, 0) when none (fp16, or the layer is not streamed).
    pub(crate) fn kv_stage_rec(&self, l: usize) -> (u64, u64) {
        use cudarc::driver::DevicePtr;
        let s = &self.gpu.stream;
        match self.kv_pf.as_ref() {
            Some((ll, _, _, f, _, _, Some((rk, rv)))) if *ll == l => {
                let o = (*f * self.layers[l].kvs.as_ref().map(|kv| kv.kv_cell).unwrap_or(0)) as u64;
                (rk.device_ptr(s).0 - o, rv.device_ptr(s).0 - o)
            }
            _ => (0, 0),
        }
    }

    /// KV streaming prefetch (K.2b, Strata's kv_prefetch_after), called at the start of each layer of a prefill pass
    /// at p0 after that layer's expert-pool copies are queued: the next streamed attention layer at or after `l`
    /// gets its staging copy with the prefix [0, p0) by DMA on the copy stream, so it lands during the layers in
    /// between instead of stalling the main stream at the attention. One staging copy in VRAM at a time (the live
    /// copy of an earlier layer, whose attention is done, is dropped first). BESPOKE_KV_PREFETCH=0: off.
    pub(crate) fn kv_prefetch(&mut self, l: usize, p0: usize) -> Result<()> {
        use cudarc::driver::DevicePtr;
        if p0 == 0 || self.kv_pre.is_some() || std::env::var("BESPOKE_KV_PREFETCH").as_deref() == Ok("0") {
            return Ok(());
        }
        let n_main = self.cfg.num_hidden_layers;
        let Some(la) = (l..n_main).find(|&x| self.layers[x].kvs.is_some()) else { return Ok(()) };
        if matches!(self.kv_pf.as_ref(), Some(pf) if pf.0 == la) {
            return Ok(());
        }
        self.kv_pf = None;
        let s = self.gpu.stream.clone();
        let kvp = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let kv = self.layers[la].kvs.as_ref().unwrap();
        let (hk, hv, rec) = (kv.host_k, kv.host_v, kv.kv_cell);
        let cap = p0.max(self.kv_pf_end).min(kv.cells).div_ceil(KVP) * KVP;
        let nf = if self.pf_rec_only.get() && kv_q8() { 1 } else { cap * kvp };   // L-211
        let k = tmp::<f16>(&s, nf)?;
        let v = tmp::<f16>(&s, nf)?;
        let recs: KvRecs = if kv_q8() { Some((tmp::<u8>(&s, cap * rec)?, tmp::<u8>(&s, cap * rec)?)) } else { None };
        // The copy stream writes the buffers only after the main stream has them (stream-ordered allocation).
        let have = s.record_event(None)?;
        self.copy.wait(&have)?;
        let timed = std::env::var("BESPOKE_KV_STATS").is_ok();
        let flags = Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT);
        let e0 = if timed { Some(self.copy.record_event(flags)?) } else { None };
        // q8 (WORKPLAN Q.2): the records; kv_stage_in dequantizes them on the main stream when it takes the copy.
        let (n, dsts, chunk) = match recs.as_ref() {
            Some((rk, rv)) => (p0 * rec, [rk.device_ptr(&s).0, rv.device_ptr(&s).0], 65536 * rec),
            None => (p0 * kvp * 2, [k.device_ptr(&s).0, v.device_ptr(&s).0], KV_PIN_SPLIT),
        };
        for (d, h) in [(dsts[0], hk), (dsts[1], hv)] {
            for (o, len) in pin_split_at(0, n, chunk) {
                let r = unsafe { cudarc::driver::sys::cuMemcpyHtoDAsync_v2(d + o as u64, h.add(o) as *const _, len, self.copy.cu_stream()) };
                ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "KV prefetch: {r:?}");
            }
        }
        if let Some(e0) = e0 {
            let e1 = self.copy.record_event(flags)?;
            self.kv_tm.push((e0, e1, 2));
        }
        let ready = self.copy.record_event(None)?;
        let kvs = self.layers[la].kvs.as_mut().unwrap();
        kvs.pf_in += (2 * n) as u64;
        kvs.pf_passes += 1;
        self.kv_pre = Some((la, p0, cap, k, v, recs, ready));
        Ok(())
    }

    /// KV streaming, prefill: the cells [p0, p0 + t) a pass just wrote into the staging copy go to the host copy (DMA)
    /// and the resident pool pages of [p0, p0 + t) are refreshed from it (kv_publish), so no slot goes stale.
    pub(crate) fn kv_publish(&mut self, l: usize, p0: usize, t: usize) -> Result<()> {
        use cudarc::driver::DevicePtr;
        let s = self.gpu.stream.clone();
        let kvp = self.cfg.num_key_value_heads * self.cfg.head_dim;
        // Offset base pointers (cell c at c * kvp), as kv_stage_in hands them out.
        let (stk, stv) = match self.kv_pf.as_ref() {
            Some((ll, _, _, f, k, v, _)) if *ll == l && self.layers[l].kvs.is_some() => {
                let o = (*f * kvp * 2) as u64;
                (k.device_ptr(&s).0 - o, v.device_ptr(&s).0 - o)
            }
            _ => return Ok(()),
        };
        let kv = self.layers[l].kvs.as_ref().unwrap();
        let (hk, hv, map, nb) = (kv.host_k, kv.host_v, kv.map.device_ptr(&s).0, kv.n_blocks as i32);
        let st = &self.layers[l];
        let (sk, sv) = (st.kcache.as_ref().unwrap().device_ptr(&s).0, st.vcache.as_ref().unwrap().device_ptr(&s).0);
        let timed = std::env::var("BESPOKE_KV_STATS").is_ok();
        let e0 = if timed { Some(s.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?) } else { None };
        let (rkb, rvb) = self.kv_stage_rec(l);
        let rec = self.layers[l].kvs.as_ref().unwrap().kv_cell;
        // q8 (WORKPLAN Q.2): the cells' records go to the host copy; the staging copy holds x' for the pool pages.
        let (off, n, srcs, chunk) = if rkb != 0 { (p0 * rec, t * rec, [rkb, rvb], 65536 * rec) } else { (p0 * kvp * 2, t * kvp * 2, [stk, stv], KV_PIN_SPLIT) };
        for (h, d) in [(hk, srcs[0]), (hv, srcs[1])] {
            for (o, len) in pin_split_at(off, n, chunk) {
                let r = unsafe { cudarc::driver::sys::cuMemcpyDtoHAsync_v2(h.add(off + o) as *mut _, d + (off + o) as u64, len, s.cu_stream()) };
                ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "KV publish: {r:?}");
            }
        }
        let (b0, b1) = (p0 / KVP, (p0 + t).div_ceil(KVP));
        if self.kv_vram8_on() {
            // SD4: the pool pages get the pass's records (same codes / scales the host copy gets)
            ensure!(rkb != 0 && rec % 16 == 0, "q8-record KV pages need the prefill's record buffers");
            let f: i64 = match self.kv_pf.as_ref() {
                Some((_, _, _, f, _, _, _)) => *f as i64,
                None => 0,
            };
            let (b0i, reci) = (b0 as i32, rec as i32);
            let (hk0, hv0) = { let kv = self.layers[l].kvs.as_ref().unwrap(); (kv.dev_k, kv.dev_v) };
            let mut b = s.launch_builder(&self.k.kv_publish_rec);
            b.arg(&map).arg(&nb).arg(&rkb).arg(&rvb).arg(&hk0).arg(&hv0).arg(&f).arg(&sk).arg(&sv).arg(&b0i).arg(&reci);
            unsafe { b.launch(grid(b1 - b0, 128, 0))? };
        } else {
            let (b0i, blk) = (b0 as i32, (KVP * kvp) as i32);
            let mut b = s.launch_builder(&self.k.kv_publish);
            b.arg(&map).arg(&nb).arg(&stk).arg(&stv).arg(&sk).arg(&sv).arg(&b0i).arg(&blk);
            unsafe { b.launch(grid(b1 - b0, 128, 0))? };
        }
        if let Some(e0) = e0 {
            let e1 = s.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?;
            self.kv_tm.push((e0, e1, 1));
        }
        self.layers[l].kvs.as_mut().unwrap().pf_out += (2 * n) as u64;
        if let Some(pf) = self.kv_pf.as_mut() {
            pf.1 = p0 + t;
        }
        Ok(())
    }

    /// Drop the prefill staging copy (end of a pass: its VRAM goes back before decoding).
    pub(crate) fn kv_pf_done(&mut self) {
        self.kv_pf = None;
        self.kv_pre = None;
        self.kv_pf_end = 0;
    }

    /// Device address of layer `l`'s indexer raw keys: the RAM copy when streamed (K.4), else the VRAM buffer.
    pub(crate) fn raw_keys_ptr(&self, l: usize) -> u64 {
        use cudarc::driver::DevicePtr;
        match self.layers[l].kvs.as_ref() {
            Some(kv) => kv.dev_raw,
            None => self.layers[l].raw_keys.as_ref().unwrap().device_ptr(&self.gpu.stream).0,
        }
    }

    /// Streamed-append arguments of layer `l` for attn_prep / attn_prep_r: (page table, host K, host V), zeros when the
    /// layer keeps all its KV in VRAM.
    pub(crate) fn kv_append_args(&self, l: usize) -> (u64, u64, u64) {
        use cudarc::driver::DevicePtr;
        match self.layers[l].kvs.as_ref() {
            Some(kv) => (kv.map.device_ptr(&self.gpu.stream).0 + (KV_CTL * 4) as u64, kv.dev_k, kv.dev_v),
            None => (0, 0, 0),
        }
    }

    /// KV streaming report (Phase K), since the last report: decode resolves (calls, page lookups, misses = pages
    /// copied from RAM, hit rate, evictions, max misses in one call, overflow) and prefill (MB staged in / published,
    /// slot refreshes, DMA ms), summed over the streamed layers; BESPOKE_KV_STATS=2 adds one line per layer. None when
    /// nothing is streamed or nothing happened.
    pub fn kv_stats(&mut self) -> Result<Option<String>> {
        let s = self.gpu.stream.clone();
        if !self.layers.iter().any(|st| st.kvs.is_some()) {
            return Ok(None);
        }
        s.synchronize()?;
        // ms by kind: 0 stage-in on the main stream, 1 publish, 2 prefetch on the copy stream, 3 main-stream wait for it
        let mut ms_k = [0f64; 4];
        for (a, b, kind) in self.kv_tm.drain(..) {
            ms_k[kind as usize] += a.elapsed_ms(&b)? as f64;
        }
        let (stage_ms, pub_ms) = (ms_k[0], ms_k[1]);
        let page = (KVP * self.cfg.num_key_value_heads * self.cfg.head_dim * 2 * 2) as f64;
        let per_layer = std::env::var("BESPOKE_KV_STATS").as_deref() == Ok("2");
        let n_l = self.layers.len();
        if self.kv_last.len() != n_l {
            self.kv_last = vec![[0u64; 8]; n_l];
        }
        let mut tot = [0u64; 8];
        let (mut max_call, mut lines) = (0u64, String::new());
        for l in 0..n_l {
            let Some(kv) = self.layers[l].kvs.as_ref() else { continue };
            let ctl = s.clone_dtoh(&kv.map.slice(0..KV_CTL))?;
            let u = |i: usize| (ctl[i] as u32 as u64) | ((ctl[i + 1] as u32 as u64) << 32);
            // [misses, lookups, calls, evictions, refreshes, overflow, prefill in, prefill out]
            let cur = [u(8), u(10), u(12), u(14), u(16), ctl[3] as u64, kv.pf_in, kv.pf_out];
            let mut d = [0u64; 8];
            for i in 0..8 {
                d[i] = cur[i].saturating_sub(self.kv_last[l][i]);
                tot[i] += d[i];
            }
            self.kv_last[l] = cur;
            max_call = max_call.max(ctl[4] as u64);
            if per_layer && d[2] + d[6] + d[7] > 0 {
                lines += &format!(
                    "\n  [kv] layer {l}: calls {}, lookups {}, misses {} ({:.2} %), evictions {}, refreshes {}, overflow {}",
                    d[2], d[1], d[0], 100.0 * d[0] as f64 / d[1].max(1) as f64, d[3], d[4], d[5]
                );
            }
        }
        if tot[2] + tot[6] + tot[7] == 0 {
            return Ok(None);
        }
        let pinned: usize = self.layers.iter().filter_map(|st| st.kvs.as_ref()).map(|kv| kv.reg_cells * (2 * kv.kv_cell + kv.raw_cell)).sum();
        Ok(Some(format!(
            "[kv] decode: {} resolves, {} page lookups, {} misses (hit {:.2} %, {:.1} per resolve, max {} in one), {:.1} MB copied from RAM, {} evictions, overflow {}; prefill: {:.1} MB staged in ({:.1} ms blocking + {:.1} ms prefetched on the copy stream, {:.1} ms of it waited for), {:.1} MB published ({:.1} ms), {} slot refreshes; host copy pinned {:.2} GiB{}",
            tot[2],
            tot[1],
            tot[0],
            100.0 * (1.0 - tot[0] as f64 / tot[1].max(1) as f64),
            tot[0] as f64 / tot[2].max(1) as f64,
            max_call,
            tot[0] as f64 * page / 1e6,
            tot[3],
            tot[5],
            tot[6] as f64 / 1e6,
            stage_ms,
            ms_k[2],
            ms_k[3],
            tot[7] as f64 / 1e6,
            pub_ms,
            tot[4],
            pinned as f64 / (1u64 << 30) as f64,
            lines
        )))
    }

    pub(crate) fn attention_core(
        &mut self,
        l: usize,
        q_raw: &cudarc::driver::CudaView<f32>,
        k_raw: &cudarc::driver::CudaView<f32>,
        v_raw: &cudarc::driver::CudaView<f32>,
        qk_ix: &cudarc::driver::CudaView<f32>,
        prm: u64,
        pos: usize,
    ) -> Result<CudaSlice<f32>> {
        let c = self.cfg.clone();
        let p = format!("{}.self_attn", layer_name(&c, l));
        let s = self.gpu.stream.clone();
        let (nh, nkv, hd) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
        let rot = (hd as f64 * c.rope_parameters.partial_rotary_factor) as i32;
        let theta = c.rope_parameters.rope_theta as f32;
        let eps = c.rms_norm_eps as f32;
        let mut q = tmp::<f32>(&self.gpu.stream, nh * hd)?;
        let mut gate = tmp::<f32>(&self.gpu.stream, nh * hd)?;
        let qn = dget(&self.dense, &format!("{p}.q_norm.weight"))?;
        let kn = dget(&self.dense, &format!("{p}.k_norm.weight"))?;
        let (nhi, nkvi, hdi) = (nh as i32, nkv as i32, hd as i32);
        {
            let (kvpt, hk, hv) = self.kv_append_args(l);
            let st = &mut self.layers[l];
            let mut b = s.launch_builder(&self.k.attn_prep);
            b.arg(q_raw).arg(k_raw).arg(v_raw).arg(&qn.data).arg(&kn.data).arg(&qn.wtype).arg(&mut q).arg(&mut gate)
                .arg(st.kcache.as_mut().unwrap()).arg(st.vcache.as_mut().unwrap()).arg(&nhi).arg(&nkvi).arg(&hdi)
                .arg(&rot).arg(&prm).arg(&theta).arg(&eps).arg(&kvpt).arg(&hk).arg(&hv);
            unsafe { b.launch(grid(nh + nkv, hd as u32, (hd * 4) as u32))? };
        }
        // the MTP draft layer: Strata's dense window (mtp_dense_window), the cells as an explicit selection
        let mw = if l == c.num_hidden_layers { mtp_dense_window() } else { 0 };
        // QSA indexer: maintained for all QSA layers; skipped for MTP when mw > 0 (dense window never reads raw/block keys).
        let (ih, ihd, ratio) = (c.indexer_n_heads, c.indexer_head_dim, c.indexer_compress_ratio);
        let (ihi, ihdi, ratioi) = (ih as i32, ihd as i32, ratio as i32);
        let mut iq = if mw > 0 && qk_ix.is_empty() {
            None
        } else {
            let mut iq = tmp::<f32>(&self.gpu.stream, ih * ihd)?;
            let iqn = dget(&self.dense, &format!("{p}.indexer.q_layernorm.weight"))?;
            let ikn = dget(&self.dense, &format!("{p}.indexer.k_layernorm.weight"))?;
            let irot = (ihd as f64 * c.rope_parameters.partial_rotary_factor) as i32;
            {
                let raw = self.raw_keys_ptr(l);
                let st = &mut self.layers[l];
                let mut b = s.launch_builder(&self.k.qsa_index);
                b.arg(qk_ix).arg(&raw).arg(st.block_keys.as_mut().unwrap()).arg(&iqn.data).arg(&ikn.data)
                    .arg(&iqn.wtype).arg(&mut iq).arg(&ihi).arg(&ihdi).arg(&ratioi).arg(&irot).arg(&prm).arg(&theta).arg(&eps);
                let cfg = if Self::qsa_index_old() { grid(1, ihd as u32, ((ih + 1) * ihd * 4) as u32) } else { grid(1, (ih * ihd) as u32, 0) };
                unsafe { b.launch(cfg)? };
            }
            Some(iq)
        };
        self.mark_ev("a_prep_index")?;
        let n_vis = pos + 1;
        let dense = mw == 0 && n_vis <= c.indexer_budget;
        let max_sel = if mw > 0 { mw } else { c.indexer_budget + ratio };
        let mut sel = tmp::<i32>(&self.gpu.stream, max_sel)?;
        if mw > 0 {
            let mwi = mw as i32;
            let mut b = s.launch_builder(&self.k.seq_sel);
            b.arg(&mut sel).arg(&prm).arg(&mwi);
            unsafe { b.launch(grid(mw.div_ceil(256).min(128), 256, 0))? };
        } else if !dense {
            let iq = iq.as_mut().unwrap();
            // Grids sized for the whole context; kernels read the live counts from the params buffer.
            let nb_max = self.kv_cap / ratio;
            let mut scores = tmp::<f32>(&self.gpu.stream, nb_max.max(1))?;
            {
                let st = &self.layers[l];
                if Self::qsa_g() {
                    let (nb_maxi, one) = (nb_max as i32, 1i32);
                    let mut b = s.launch_builder(&self.k.qsa_score_g);
                    b.arg(&*iq).arg(st.block_keys.as_ref().unwrap()).arg(&mut scores).arg(&prm).arg(&ihi).arg(&ihdi).arg(&nb_maxi).arg(&one);
                    unsafe { b.launch(grid(QSA_G_CTAS.min(nb_max.div_ceil(8)).max(1), 256, 0))? };
                } else {
                    let mut b = s.launch_builder(&self.k.qsa_score);
                    b.arg(&*iq).arg(st.block_keys.as_ref().unwrap()).arg(&mut scores).arg(&prm).arg(&ihi).arg(&ihdi);
                    unsafe { b.launch(grid(nb_max.div_ceil(8).max(1), 256, 0))? };
                }
            }
            let mut n_sel_dev = tmp::<i32>(&self.gpu.stream, 1)?;
            let kk = (c.indexer_budget / ratio) as i32;
            let mut b = s.launch_builder(&self.k.qsa_select);
            b.arg(&scores).arg(&prm).arg(&kk).arg(&ratioi).arg(&mut sel).arg(&mut n_sel_dev);
            unsafe { b.launch(grid(1, 1024, 0))? };
        }
        self.mark_ev("a_qsa")?;
        // KV streaming (Phase K): the selected pages made resident, the selection remapped to slot rows.
        let sel_phys = self.kv_resolve(l, if dense { None } else { Some(&sel) }, prm, 1, max_sel)?;
        // BESPOKE_ATTN_V2=1 (N.3d): 32-key chunks and one butterfly reduction for all heads (attn_partial_gqa2).
        let v2 = std::env::var("BESPOKE_ATTN_V2").as_deref() == Ok("1") && hd == 256 && nh / nkv <= 12 && !self.kv_vram8_on();
        let chunk = if v2 { 32 } else { 64 };
        let nch_max = max_sel.div_ceil(chunk);
        let mut pm = tmp::<f32>(&self.gpu.stream, nh * nch_max)?;
        let mut pl = tmp::<f32>(&self.gpu.stream, nh * nch_max)?;
        let mut pacc = tmp::<f32>(&self.gpu.stream, nh * nch_max * hd)?;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let null: u64 = 0;
        {
            // GQA-shared partials (K / V read once per kv head) unless BESPOKE_ATTN_GQA=0.
            let gqa = std::env::var("BESPOKE_ATTN_GQA").as_deref() != Ok("0") && hd == 256 && nh / nkv <= 12;
            let st = &self.layers[l];
            // BESPOKE_ATTN_V3=1 (L-091): Strata's chunk-kernel method, same layout as attn_partial_gqa.
            // SD4: only attn_partial_gqa3 reads q8-record pages
            let v3 = gqa && !v2 && (Self::attn_v3() || self.kv_vram8_on());
            ensure!(!self.kv_vram8_on() || v3, "q8-record KV pages need attn_partial_gqa3 (hd 256, G <= 12)");
            let mut b = s.launch_builder(if v2 {
                &self.k.attn_partial_gqa2
            } else if v3 {
                &self.k.attn_partial_gqa3
            } else if gqa {
                &self.k.attn_partial_gqa
            } else {
                &self.k.attn_partial
            });
            b.arg(&q).arg(st.kcache.as_ref().unwrap()).arg(st.vcache.as_ref().unwrap());
            if let Some(sp) = sel_phys.as_ref() {
                b.arg(sp);
            } else if dense {
                b.arg(&null);
            } else {
                b.arg(&sel);
            }
            b.arg(&prm).arg(&mut pm).arg(&mut pl).arg(&mut pacc).arg(&nhi).arg(&nkvi).arg(&hdi).arg(&scale);
            let gx = if gqa || v2 { nkv } else { nh };
            let cfg = LaunchConfig { grid_dim: (gx as u32, nch_max as u32, 1), block_dim: (hd as u32, 1, 1), shared_mem_bytes: 0 };
            unsafe { b.launch(cfg)? };
        }
        let mut att = tmp::<f32>(&self.gpu.stream, nh * hd)?;
        let nchs = nch_max as i32;
        if v2 {
            let ch = chunk as i32;
            let mut b = s.launch_builder(&self.k.attn_merge_ch);
            b.arg(&pm).arg(&pl).arg(&pacc).arg(&gate).arg(&mut att).arg(&nchs).arg(&prm).arg(&hdi).arg(&ch);
            unsafe { b.launch(grid(nh, hd as u32, 0))? };
        } else {
            let mut b = s.launch_builder(&self.k.attn_merge);
            b.arg(&pm).arg(&pl).arg(&pacc).arg(&gate).arg(&mut att).arg(&nchs).arg(&prm).arg(&hdi);
            unsafe { b.launch(grid(nh, hd as u32, 0))? };
        }
        self.mark_ev("a_core")?;
        let _ = &p;
        Ok(att)
    }

    /// `attention_core` for `t` consecutive rows at positions p0.. in one launch per kernel (cuda LOG L-083): the
    /// indexer runs per row (a completing block reads the raw keys of earlier rows), everything else batched with the
    /// row as an extra grid dimension, the same arithmetic per row. `prm` = row 0's scalars, 8 ints per row. Returns
    /// None (caller loops `attention_core`) unless every row takes the same dense / QSA branch with the default
    /// kernels (GQA partials, qsa_select2).
    #[allow(clippy::too_many_arguments)]
        /// The QSA indexer of a verify window (each row's index key / query, then block scores and the top-k selection into
    /// `sel`, rows at stride indexer_budget + ratio) on stream `ms`: the main stream, or Strata's side-mixer branch
    /// (BESPOKE_QSA_BRANCH) beside the q / k / v projections.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qsa_index_select(&mut self, l: usize, qk_ix: &CudaSlice<f32>, t: usize, prm: u64, p0: usize, sel: &mut CudaSlice<i32>,
                                   ms: &Arc<cudarc::driver::CudaStream>) -> Result<()> {
        let c = self.cfg.clone();
        let p = format!("{}.self_attn", layer_name(&c, l));
        let theta = c.rope_parameters.rope_theta as f32;
        let eps = c.rms_norm_eps as f32;
        let dense = p0 + 1 <= c.indexer_budget;
        let (ih, ihd, ratio) = (c.indexer_n_heads, c.indexer_head_dim, c.indexer_compress_ratio);
        let ni = qk_ix.len() / t;
        let mut iq = tmp::<f32>(ms, t * ih * ihd)?;
        let iqn = dget(&self.dense, &format!("{p}.indexer.q_layernorm.weight"))?;
        let ikn = dget(&self.dense, &format!("{p}.indexer.k_layernorm.weight"))?;
        let irot = (ihd as f64 * c.rope_parameters.partial_rotary_factor) as i32;
        let (ihi, ihdi, ratioi) = (ih as i32, ihd as i32, ratio as i32);
        let raw = self.raw_keys_ptr(l);
        // all rows in one launch (qsa_index2_r, bit-identical); BESPOKE_QSA_INDEX_R=0 or BESPOKE_AB_FEATURE=ixrow (arm 1):
        // one launch per row
        let ix_r = t > 1 && !Self::qsa_index_old() && std::env::var("BESPOKE_QSA_INDEX_R").as_deref() != Ok("0") && !bespoke_cpu::ab_feature("ixrow");
        if ix_r {
            let st = &mut self.layers[l];
            let nii = ni as i32;
            let mut b = ms.launch_builder(&self.k.qsa_index2_r);
            b.arg(qk_ix).arg(&nii).arg(&raw).arg(st.block_keys.as_mut().unwrap())
                .arg(&iqn.data).arg(&ikn.data).arg(&iqn.wtype).arg(&mut iq).arg(&ihi).arg(&ihdi).arg(&ratioi).arg(&irot)
                .arg(&prm).arg(&theta).arg(&eps);
            unsafe { b.launch(grid(t, (ih * ihd) as u32, 0))? };
        }
        for r in 0..if ix_r { 0 } else { t } {
            let st = &mut self.layers[l];
            let prm_r = prm + (r * 8 * 4) as u64;
            let mut iq_r = iq.slice_mut(r * ih * ihd..(r + 1) * ih * ihd);
            let qk_r = qk_ix.slice(r * ni..(r + 1) * ni);
            let mut b = ms.launch_builder(&self.k.qsa_index);
            b.arg(&qk_r).arg(&raw).arg(st.block_keys.as_mut().unwrap())
                .arg(&iqn.data).arg(&ikn.data).arg(&iqn.wtype).arg(&mut iq_r).arg(&ihi).arg(&ihdi).arg(&ratioi).arg(&irot)
                .arg(&prm_r).arg(&theta).arg(&eps);
            let cfg = if Self::qsa_index_old() { grid(1, ihd as u32, ((ih + 1) * ihd * 4) as u32) } else { grid(1, (ih * ihd) as u32, 0) };
            unsafe { b.launch(cfg)? };
        }
        let max_sel = c.indexer_budget + ratio;
                let max_seli = max_sel as i32;
        if !dense {
            let nb_max = self.kv_cap / ratio;
            let nb_maxi = nb_max as i32;
            let mut scores = tmp::<f32>(ms, t * nb_max.max(1))?;
            {
                let st = &self.layers[l];
                if Self::qsa_g() && t <= 8 {
                    let ti = t as i32;
                    let mut b = ms.launch_builder(&self.k.qsa_score_g);
                    b.arg(&iq).arg(st.block_keys.as_ref().unwrap()).arg(&mut scores).arg(&prm).arg(&ihi).arg(&ihdi).arg(&nb_maxi).arg(&ti);
                    unsafe { b.launch(grid(QSA_G_CTAS.min(nb_max.div_ceil(8)).max(1), 256, 0))? };
                } else {
                    let mut b = ms.launch_builder(&self.k.qsa_score_r);
                    b.arg(&iq).arg(st.block_keys.as_ref().unwrap()).arg(&mut scores).arg(&prm).arg(&ihi).arg(&ihdi).arg(&nb_maxi);
                    let cfg = LaunchConfig { grid_dim: (nb_max.div_ceil(8).max(1) as u32, t as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                    unsafe { b.launch(cfg)? };
                }
            }
            let mut n_sel_dev = tmp::<i32>(ms, t)?;
            let kk = (c.indexer_budget / ratio) as i32;
            let mut b = ms.launch_builder(&self.k.qsa_select2_r);
            b.arg(&scores).arg(&nb_maxi).arg(&prm).arg(&kk).arg(&ratioi).arg(&mut *sel).arg(&max_seli).arg(&mut n_sel_dev);
            unsafe { b.launch(grid(t, 1024, 0))? };
        }
        Ok(())
    }

    pub(crate) fn attention_rows_core(
        &mut self,
        l: usize,
        q_raw: &CudaSlice<f32>,
        k_raw: &CudaSlice<f32>,
        v_raw: &CudaSlice<f32>,
        qk_ix: Option<&CudaSlice<f32>>,
        t: usize,
        prm: u64,
        p0: usize,
        pre_sel: Option<(CudaSlice<i32>, cudarc::driver::CudaEvent)>,
    ) -> Result<Option<CudaSlice<f32>>> {
        let c = self.cfg.clone();
        let (nh, nkv, hd) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
        let dense = p0 + 1 <= c.indexer_budget;
        if std::env::var("BESPOKE_ATTN_ROWS").as_deref() == Ok("0")
            || dense != (p0 + t <= c.indexer_budget)
            || !(hd == 256 && nh / nkv <= 12)
            || std::env::var("BESPOKE_ATTN_V2").as_deref() == Ok("1")
            || std::env::var("BESPOKE_ATTN_GQA").as_deref() == Ok("0")
            || std::env::var("BESPOKE_QSA_SEL").as_deref() == Ok("1")
        {
            return Ok(None);
        }
        let p = format!("{}.self_attn", layer_name(&c, l));
        let s = self.gpu.stream.clone();
        let rot = (hd as f64 * c.rope_parameters.partial_rotary_factor) as i32;
        let theta = c.rope_parameters.rope_theta as f32;
        let eps = c.rms_norm_eps as f32;
        let mut q = tmp::<f32>(&s, t * nh * hd)?;
        let mut gate = tmp::<f32>(&s, t * nh * hd)?;
        let qn = dget(&self.dense, &format!("{p}.q_norm.weight"))?;
        let kn = dget(&self.dense, &format!("{p}.k_norm.weight"))?;
        let (nhi, nkvi, hdi) = (nh as i32, nkv as i32, hd as i32);
        {
            let (kvpt, hk, hv) = self.kv_append_args(l);
            let st = &mut self.layers[l];
            let mut b = s.launch_builder(&self.k.attn_prep_r);
            b.arg(q_raw).arg(k_raw).arg(v_raw).arg(&qn.data).arg(&kn.data).arg(&qn.wtype).arg(&mut q).arg(&mut gate)
                .arg(st.kcache.as_mut().unwrap()).arg(st.vcache.as_mut().unwrap()).arg(&nhi).arg(&nkvi).arg(&hdi)
                .arg(&rot).arg(&prm).arg(&theta).arg(&eps).arg(&kvpt).arg(&hk).arg(&hv);
            let cfg = LaunchConfig { grid_dim: ((nh + nkv) as u32, t as u32, 1), block_dim: (hd as u32, 1, 1), shared_mem_bytes: (hd * 4) as u32 };
            unsafe { b.launch(cfg)? };
        }
        let ratio = c.indexer_compress_ratio;
        let max_sel = c.indexer_budget + ratio;
        let dense = p0 + 1 <= c.indexer_budget;
        let sel = match pre_sel {
            Some((sel, ev)) => {
                s.wait(&ev)?;
                sel
            }
            None => {
                let mut sel = tmp::<i32>(&s, t * max_sel)?;
                self.qsa_index_select(l, qk_ix.unwrap(), t, prm, p0, &mut sel, &s)?;
                sel
            }
        };
        let max_seli = max_sel as i32;
        // KV streaming (Phase K): every row's selected pages resident, the selections remapped to slot rows.
        let sel_phys = self.kv_resolve(l, if dense { None } else { Some(&sel) }, prm, t, max_sel)?;
        let nch_max = max_sel.div_ceil(64);
        let mut pm = tmp::<f32>(&s, t * nh * nch_max)?;
        let mut pl = tmp::<f32>(&s, t * nh * nch_max)?;
        let mut pacc = tmp::<f32>(&s, t * nh * nch_max * hd)?;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let null: u64 = 0;
        {
            let st = &self.layers[l];
            let mut b = s.launch_builder(if Self::attn_v3() || self.kv_vram8_on() { &self.k.attn_partial_gqa3_r } else { &self.k.attn_partial_gqa_r });
            b.arg(&q).arg(st.kcache.as_ref().unwrap()).arg(st.vcache.as_ref().unwrap());
            if let Some(sp) = sel_phys.as_ref() {
                b.arg(sp);
            } else if dense {
                b.arg(&null);
            } else {
                b.arg(&sel);
            }
            b.arg(&max_seli).arg(&prm).arg(&mut pm).arg(&mut pl).arg(&mut pacc).arg(&nhi).arg(&nkvi).arg(&hdi).arg(&scale);
            let cfg = LaunchConfig { grid_dim: (nkv as u32, nch_max as u32, t as u32), block_dim: (hd as u32, 1, 1), shared_mem_bytes: 0 };
            unsafe { b.launch(cfg)? };
        }
        let mut att = tmp::<f32>(&s, t * nh * hd)?;
        let nchs = nch_max as i32;
        let mut b = s.launch_builder(&self.k.attn_merge_r);
        b.arg(&pm).arg(&pl).arg(&pacc).arg(&gate).arg(&mut att).arg(&nchs).arg(&prm).arg(&hdi);
        let cfg = LaunchConfig { grid_dim: (nh as u32, t as u32, 1), block_dim: (hd as u32, 1, 1), shared_mem_bytes: 0 };
        unsafe { b.launch(cfg)? };
        Ok(Some(att))
    }

    /// MoE for T rows in one batch (verify step): GPU routing per row, one descriptor build (staging slots shared),
    /// one staging launch, batched gate / up / down GEMVs (descriptors pick their row with a divisor), row combine.
    /// The layer's routing record (cache bookkeeping) gets the last row.
    /// Multi-row MoE with expert dedup: each distinct expert of the layer (and the shared one) is read once and applied
    /// to all `t` rows. Bit-identical per row to `moe_multi` / sequential steps. BESPOKE_MOE_DEDUP=0 off.
    /// SD4: this engine's streamed pools hold q8 records.
    pub(crate) fn kv_vram8_on(&self) -> bool {
        kv_vram8() && self.layers.iter().any(|st| st.kvs.is_some())
    }

    fn attn_v3() -> bool {
        static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        // default on since cuda L-157 (deep32k greedy +2-3 %, identical tokens); BESPOKE_ATTN_V3=0: attn_partial_gqa
        *V.get_or_init(|| std::env::var("BESPOKE_ATTN_V3").as_deref() != Ok("0"))
    }

    pub(crate) fn moe_multi_dedup(&mut self, l: usize, x: &CudaSlice<f32>, t: usize) -> Result<CudaSlice<f32>> {
        use cudarc::driver::DevicePtr;
        let c = self.cfg.clone();
        let p = format!("{}.mlp", layer_name(&c, l));
        let s = self.gpu.stream.clone();
        let nr = c.num_experts_per_tok;
        let u = t * nr + 1;
        let (h, inter) = (c.hidden_size, c.moe_intermediate_size);
        ensure!(t <= 8 && u <= 128, "dedup MoE: t <= 8");
        // CPU tier (main layers; BESPOKE_CPU_ROWS=0 keeps verify on the GPU).
        let cpu_on = l < c.num_hidden_layers && self.cpu_tier.is_some() && std::env::var("BESPOKE_CPU_ROWS").as_deref() != Ok("0");
        // D.S.W10 M3: router and shared-expert gate in one GEMV over the merged rows (512 + 1; per-row arithmetic unchanged).
        let sgn = format!("{p}.gate_sg.weight");
        let merged = self.dense.contains_key(&sgn);
        let logits = if merged { self.gemv_t(&sgn, x, t)? } else { self.gemv_t(&format!("{p}.gate.weight"), x, t)? };
        let ld: i32 = if merged { c.num_experts as i32 + 1 } else { 0 };
        let (n, k) = (c.num_experts as i32, nr as i32);
        let idx = tmp::<i32>(&s, t * nr)?;
        let mut wts = tmp::<f32>(&s, t * nr)?;
        let rec = tmp::<i32>(&s, t * nr)?;
        // D.S.W10 M3: the routing / staging records straight into this layer's route_all / rec_all rows (no D2D copies).
        let direct = self.rec_direct();
        let (idx_p, rec_p): (u64, u64) = if direct {
            let o = (l * 8 * nr * 4) as u64;
            (self.route_all.device_ptr(&s).0 + o, self.rec_all.device_ptr(&s).0 + o)
        } else {
            (idx.device_ptr(&s).0, rec.device_ptr(&s).0)
        };
        {
            let rw = route_warp_on(n, k);
            let rows_rw = t as i32;
            let mut b = s.launch_builder(if rw { &self.k.route_warp } else { &self.k.route });
            b.arg(&logits).arg(&n).arg(&k).arg(&idx_p).arg(&mut wts).arg(&ld);
            if rw {
                b.arg(&rows_rw);
            }
            unsafe { b.launch(if rw { grid((t as usize).div_ceil(8), 256, 0) } else { grid(t, 512, 0) })? };
        }
        let sz = std::mem::size_of::<Desc>();
        let mut gu = tmp::<u8>(&s, 2 * u * sz)?;
        let mut dn = tmp::<u8>(&s, u * sz)?;
        let mut pos = tmp::<i32>(&s, t * nr)?;
        let mut uid = tmp::<i32>(&s, u)?;
        let mut urec = tmp::<i32>(&s, u)?;
        // Compacted phase 1 (D.S.W10 M1): at most P1 staged experts per layer, phase 1 on P1-entry tables.
        let p1 = if self.k.v11 && Self::mid_fuse() && std::env::var("BESPOKE_GEMV_OUT").as_deref() != Ok("1") { Self::p1_max() } else { 0 };
        let mut gu1 = tmp::<u8>(&s, (2 * p1).max(1) * sz)?;
        let mut dn1 = tmp::<u8>(&s, p1.max(1) * sz)?;
        let mut p1j = tmp::<i32>(&s, p1.max(1))?;
        {
            let shared = self.shared_dev.slice(l * 3 * sz..(l + 1) * 3 * sz);
            let (store_dev, slot_bytes) = (self.store.dev, self.cache.slot_bytes as u64);
            let (li, nexp, nri, ti) = (l as i32, c.num_experts as i32, nr as i32, t as i32);
            let n_stage = self.n_stage as i32;
            let cpu_tab: u64 = if cpu_on { self.cpu_tier.as_ref().unwrap().tab.device_ptr(&s).0 } else { 0 };
            let cpu_cap: i32 = std::env::var("BESPOKE_CPU_CAP").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
            let mut b = s.launch_builder(&self.k.moe_desc_uniq);
            b.arg(&idx_p).arg(&self.resid_dev).arg(&self.sdesc_dev).arg(&self.range_dev).arg(&store_dev).arg(&self.cache.slot_tab)
                .arg(&slot_bytes).arg(&shared).arg(&li).arg(&nexp).arg(&nri).arg(&ti).arg(&mut gu).arg(&mut dn).arg(&mut pos)
                .arg(&rec_p).arg(&mut uid).arg(&mut urec).arg(&mut self.stage_ctr).arg(&n_stage).arg(&self.stage_tab_dev)
                .arg(&cpu_tab).arg(&cpu_cap).arg(cpu_frac_milli());
            let p1i = p1 as i32;
            b.arg(&p1i).arg(&mut gu1).arg(&mut dn1).arg(&mut p1j);
            unsafe { b.launch(LaunchConfig { grid_dim: (1, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 })? };
        }
        if cpu_on {
            let ct = self.cpu_tier.as_mut().unwrap();
            let (li, nexp, numax, ti, hi) = (l as i32, c.num_experts as i32, (u - 1) as i32, t as i32, h as i32);
            let host = ct.host_dev;
            let mut b = s.launch_builder(&self.k.cpu_post_rows);
            b.arg(&urec).arg(&uid).arg(&ct.tab).arg(x).arg(&host).arg(&mut ct.seq).arg(&li).arg(&nexp).arg(&numax).arg(&ti).arg(&hi);
            unsafe { b.launch(grid(1, 256, 0))? };
        }
        self.mark_ev("u_route_desc")?;
        // Staging: by DMA from a host thread (Phase V.2, BESPOKE_STAGE_DMA=1) or by the moe_stage copy kernel.
        let staged = if let Some(dp) = self.dma.as_mut() {
            let (li, nexp, numax) = (l as i32, c.num_experts as i32, (u - 1) as i32);
            let ring = dp.ring_dev;
            let mut b = s.launch_builder(&self.k.dma_post_rows);
            b.arg(&uid).arg(&urec).arg(&numax).arg(&li).arg(&nexp).arg(&ring).arg(&mut dp.ctr).arg(&mut dp.cur);
            unsafe { b.launch(grid(1, 32, 0))? };
            None
        } else {
            let ready = s.record_event(None)?;
            self.copy.wait(&ready)?;
            {
                let (store_dev, slot_bytes) = (self.store.dev, self.cache.slot_bytes as u64);
                let (li, nexp) = (l as i32, c.num_experts as i32);
                let mut b = self.copy.launch_builder(&self.k.moe_stage);
                b.arg(&uid).arg(&urec).arg(&self.range_dev).arg(&self.range_len_dev).arg(&store_dev).arg(&self.stage_tab_dev).arg(&slot_bytes).arg(&li).arg(&nexp);
                let blocks: u32 = std::env::var("BESPOKE_STAGE_BLOCKS").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
                let cfg = LaunchConfig { grid_dim: (blocks, (u - 1) as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                if std::env::var("BESPOKE_STAGE_SKIP").as_deref() != Ok("1") {
                    unsafe { b.launch(cfg)? };
                }
            }
            Some(self.copy.record_event(None)?)
        };
        let gu_v = gu.slice(..);
        let dn_v = dn.slice(..);
        let mut xr = tmp::<f32>(&s, 2 * u * t * h)?;
        let mut y = tmp::<f32>(&s, 2 * u * t * inter)?;
        let mut a = tmp::<f32>(&s, u * t * inter)?;
        let mut ar = tmp::<f32>(&s, u * t * inter)?;
        let mut yd = tmp::<f32>(&s, u * t * h)?;
        // The single-row path's split choice (identical per-row arithmetic).
        let gsplits = Self::moe_splits().unwrap_or(self.exl3_splits(2 * (nr + 1), h, inter));
        let dsplits = Self::moe_splits().unwrap_or(self.exl3_splits(nr + 1, inter, h));
        let mut gpart = tmp::<f32>(&s, 2 * u * t * gsplits as usize * inter)?;
        let mut dpart = tmp::<f32>(&s, u * t * dsplits as usize * h)?;
        let (ui, ii, ti, hi) = (u as i32, inter as i32, t as i32, h as i32);
        let rows_cfg = |k_or_n: usize, count: usize| LaunchConfig { grid_dim: ((k_or_n / 128) as u32, count as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let v11 = self.k.v11;
        let gemv = |descs: &cudarc::driver::CudaView<u8>, count: usize, k: usize, n: usize, xr: &CudaSlice<f32>, part: &mut CudaSlice<f32>,
                    splits: i32, phase: i32| -> Result<()> {
            let (ki, ni) = (k as i32, n as i32);
            if v11 {
                let ti = t as i32;
                let mut b = s.launch_builder(self.gemv_k(count, k, n));
                b.arg(descs).arg(xr).arg(part).arg(&ni).arg(&splits).arg(&phase).arg(&ti);
                let cfg = LaunchConfig { grid_dim: ((n / 16) as u32, count as u32, splits as u32), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
                unsafe { b.launch(cfg)? };
                return Ok(());
            }
            let smem = ((k / 16).div_ceil(splits as usize) * 8 * 4 * t) as u32;
            let mut b = s.launch_builder(&self.k.gemv9_rows[t - 1]);
            b.arg(descs).arg(xr).arg(&ki).arg(part).arg(&ni).arg(&splits).arg(&phase);
            let cfg = LaunchConfig { grid_dim: ((n / 16) as u32, count as u32, splits as u32), block_dim: (128, 1, 1), shared_mem_bytes: smem };
            unsafe { b.launch(cfg)? };
            Ok(())
        };
        for phase in [0i32, 1] {
            if phase == 1 && p1 > 0 {
                // Compacted phase 1: the same kernels, splits and per-expert arithmetic on the P1-entry tables, then the
                // down outputs scattered into their slots' rows (bit-identical to the full-grid launches).
                self.mark_ev("u_p0")?;
                match &staged {
                    Some(ev) => s.wait(ev)?,
                    None => {
                        let dp = self.dma.as_ref().unwrap();
                        let mut b = s.launch_builder(&self.k.dma_wait);
                        b.arg(&dp.landed).arg(&dp.cur);
                        unsafe { b.launch(grid(1, 32, 0))? };
                    }
                }
                self.mark_ev("u_wait")?;
                let (g1, d1) = (gu1.slice(..), dn1.slice(..));
                let mut xr1 = tmp::<f32>(&s, 2 * p1 * t * h)?;
                let mut gp1 = tmp::<f32>(&s, 2 * p1 * t * gsplits as usize * inter)?;
                let mut ar1 = tmp::<f32>(&s, p1 * t * inter)?;
                let mut dp1 = tmp::<f32>(&s, p1 * t * dsplits as usize * h)?;
                let mut yd1 = tmp::<f32>(&s, p1 * t * h)?;
                let p1i = p1 as i32;
                {
                    let (sr, sm, one) = (h as i32, 0i32, 1i32);
                    let mut b = s.launch_builder(&self.k.rot_in_xb);
                    b.arg(&g1).arg(x).arg(&sr).arg(&sm).arg(&one).arg(&mut xr1).arg(&phase).arg(&ti);
                    unsafe { b.launch(Self::rot_cfg(rows_cfg(h, 2 * p1 * t)))? };
                }
                self.mark_ev("v_gu_rot_in_p1")?;
                gemv(&g1, 2 * p1, h, inter, &xr1, &mut gp1, gsplits, phase)?;
                self.mark_ev("v_gu_gemv_p1")?;
                {
                    let mut b = s.launch_builder(&self.k.moe_mid);
                    b.arg(&g1).arg(&d1).arg(&gp1).arg(&gsplits).arg(&mut ar1).arg(&phase).arg(&ti).arg(&p1i);
                    unsafe { b.launch(rows_cfg(inter, p1 * t))? };
                }
                self.mark_ev("v_mid_p1")?;
                gemv(&d1, p1, inter, h, &ar1, &mut dp1, dsplits, phase)?;
                self.mark_ev("v_dn_gemv_p1")?;
                {
                    let mut b = s.launch_builder(&self.k.rot_out_rows);
                    b.arg(&d1).arg(&dp1).arg(&hi).arg(&dsplits).arg(&mut yd1).arg(&hi).arg(&phase).arg(&ti);
                    unsafe { b.launch(Self::rot_cfg(rows_cfg(h, p1 * t)))? };
                }
                {
                    let mut b = s.launch_builder(&self.k.p1_scatter);
                    b.arg(&yd1).arg(&mut yd).arg(&p1j).arg(&ti).arg(&hi);
                    unsafe { b.launch(grid(p1 * t, 256, 0))? };
                }
                self.mark_ev("v_dn_rot_out_p1")?;
                continue;
            }
            if phase == 1 {
                self.mark_ev("u_p0")?;
                match &staged {
                    Some(ev) => s.wait(ev)?,
                    None => {
                        let dp = self.dma.as_ref().unwrap();
                        let mut b = s.launch_builder(&self.k.dma_wait);
                        b.arg(&dp.landed).arg(&dp.cur);
                        unsafe { b.launch(grid(1, 32, 0))? };
                    }
                }
                self.mark_ev("u_wait")?;
            }
            {
                let (sr, sm) = (h as i32, 0i32);
                if v11 {
                    let one = 1i32;
                    let mut b = s.launch_builder(&self.k.rot_in_xb);
                    b.arg(&gu_v).arg(x).arg(&sr).arg(&sm).arg(&one).arg(&mut xr).arg(&phase).arg(&ti);
                    unsafe { b.launch(Self::rot_cfg(rows_cfg(h, 2 * u * t)))? };
                } else {
                    let mut b = s.launch_builder(&self.k.rot_in_rows);
                    b.arg(&gu_v).arg(x).arg(&sr).arg(&sm).arg(&mut xr).arg(&hi).arg(&phase).arg(&ti);
                    unsafe { b.launch(rows_cfg(h, 2 * u * t))? };
                }
            }
            self.mark_ev(if phase == 0 { "v_gu_rot_in" } else { "v_gu_rot_in_p1" })?;
            gemv(&gu_v, 2 * u, h, inter, &xr, &mut gpart, gsplits, phase)?;
            self.mark_ev(if phase == 0 { "v_gu_gemv" } else { "v_gu_gemv_p1" })?;
            if v11 && Self::mid_fuse() {
                let mut b = s.launch_builder(&self.k.moe_mid);
                b.arg(&gu_v).arg(&dn_v).arg(&gpart).arg(&gsplits).arg(&mut ar).arg(&phase).arg(&ti).arg(&ui);
                unsafe { b.launch(rows_cfg(inter, u * t))? };
                self.mark_ev(if phase == 0 { "v_mid" } else { "v_mid_p1" })?;
                if !self.gemv11_out(&dn_v, u, h, &ar, &mut dpart, dsplits, phase, t, &mut yd)? {
                    gemv(&dn_v, u, inter, h, &ar, &mut dpart, dsplits, phase)?;
                    self.mark_ev(if phase == 0 { "v_dn_gemv" } else { "v_dn_gemv_p1" })?;
                    let mut b = s.launch_builder(&self.k.rot_out_rows);
                    b.arg(&dn_v).arg(&dpart).arg(&hi).arg(&dsplits).arg(&mut yd).arg(&hi).arg(&phase).arg(&ti);
                    unsafe { b.launch(Self::rot_cfg(rows_cfg(h, u * t)))? };
                }
                self.mark_ev(if phase == 0 { "v_dn_rot_out" } else { "v_dn_rot_out_p1" })?;
                continue;
            }
            {
                let mut b = s.launch_builder(&self.k.rot_out_rows);
                b.arg(&gu_v).arg(&gpart).arg(&ii).arg(&gsplits).arg(&mut y).arg(&ii).arg(&phase).arg(&ti);
                unsafe { b.launch(Self::rot_cfg(rows_cfg(inter, 2 * u * t)))? };
            }
            self.mark_ev(if phase == 0 { "v_gu_rot_out" } else { "v_gu_rot_out_p1" })?;
            {
                let mut b = s.launch_builder(&self.k.swiglu_uniq);
                b.arg(&y).arg(&mut a).arg(&ui).arg(&ii).arg(&ti).arg(&gu_v).arg(&phase);
                unsafe { b.launch(cfg1(u * t * inter, 256))? };
            }
            self.mark_ev(if phase == 0 { "v_swiglu" } else { "v_swiglu_p1" })?;
            {
                let (sr, sm) = (inter as i32, (t * inter) as i32);
                if v11 {
                    let one = 1i32;
                    let mut b = s.launch_builder(&self.k.rot_in_xb);
                    b.arg(&dn_v).arg(&a).arg(&sr).arg(&sm).arg(&one).arg(&mut ar).arg(&phase).arg(&ti);
                    unsafe { b.launch(Self::rot_cfg(rows_cfg(inter, u * t)))? };
                } else {
                    let mut b = s.launch_builder(&self.k.rot_in_rows);
                    b.arg(&dn_v).arg(&a).arg(&sr).arg(&sm).arg(&mut ar).arg(&ii).arg(&phase).arg(&ti);
                    unsafe { b.launch(rows_cfg(inter, u * t))? };
                }
            }
            self.mark_ev(if phase == 0 { "v_dn_rot_in" } else { "v_dn_rot_in_p1" })?;
            gemv(&dn_v, u, inter, h, &ar, &mut dpart, dsplits, phase)?;
            self.mark_ev(if phase == 0 { "v_dn_gemv" } else { "v_dn_gemv_p1" })?;
            {
                let mut b = s.launch_builder(&self.k.rot_out_rows);
                b.arg(&dn_v).arg(&dpart).arg(&hi).arg(&dsplits).arg(&mut yd).arg(&hi).arg(&phase).arg(&ti);
                unsafe { b.launch(Self::rot_cfg(rows_cfg(h, u * t)))? };
            }
            self.mark_ev(if phase == 0 { "v_dn_rot_out" } else { "v_dn_rot_out_p1" })?;
        }
        self.mark_ev("u_p1")?;
        let g_sep = if merged { None } else { Some(self.gemv_t(&format!("{p}.shared_expert_gate.weight"), x, t)?) };
        let gv = match &g_sep {
            Some(g) => g.slice(..),
            None => logits.slice(c.num_experts..),
        };
        if cpu_on {
            let ct = self.cpu_tier.as_ref().unwrap();
            let host = ct.host_dev;
            let (ti, hi) = (t as i32, h as i32);
            let mut b = s.launch_builder(&self.k.cpu_gather_rows);
            b.arg(&host).arg(&ct.seq).arg(&mut yd).arg(&ti).arg(&hi);
            unsafe { b.launch(grid(16, 256, 0))? };
        }
        let mut out = tmp::<f32>(&s, t * h)?;
        {
            let nri = nr as i32;
            let mut b = s.launch_builder(&self.k.combine_uniq);
            b.arg(&yd).arg(&wts).arg(&gv).arg(&pos).arg(&mut out).arg(&nri).arg(&hi).arg(&ti).arg(&ui).arg(&ld);
            unsafe { b.launch(cfg1(t * h, 256))? };
        }
        if direct {
            return Ok(out);
        }
        s.memcpy_dtod(&idx.slice((t - 1) * nr..t * nr), &mut self.route_idx.slice_mut(l * nr..(l + 1) * nr))?;
        s.memcpy_dtod(&rec.slice((t - 1) * nr..t * nr), &mut self.stage_rec.slice_mut(l * nr..(l + 1) * nr))?;
        if t <= 8 {
            s.memcpy_dtod(&idx, &mut self.route_all.slice_mut(l * 8 * nr..l * 8 * nr + t * nr))?;
            s.memcpy_dtod(&rec, &mut self.rec_all.slice_mut(l * 8 * nr..l * 8 * nr + t * nr))?;
        }
        Ok(out)
    }

    pub(crate) fn moe_multi(&mut self, l: usize, x: &CudaSlice<f32>, t: usize) -> Result<CudaSlice<f32>> {
        if self.store.gg_layers.get(l).is_some_and(|g| g.is_some()) {
            return self.moe_gg_rows(l, x, t);
        }
        let c = self.cfg.clone();
        if t >= 2 && std::env::var("BESPOKE_MOE_DEDUP").as_deref() != Ok("0") {
            return self.moe_multi_dedup(l, x, t);
        }
        let p = format!("{}.mlp", layer_name(&c, l));
        let s = self.gpu.stream.clone();
        let nr = c.num_experts_per_tok;
        let ne = nr + 1;
        let (h, inter) = (c.hidden_size, c.moe_intermediate_size);
        let logits = self.gemv_t(&format!("{p}.gate.weight"), x, t)?;
        let (n, k) = (c.num_experts as i32, nr as i32);
        let mut idx = tmp::<i32>(&s, t * nr)?;
        let mut wts = tmp::<f32>(&s, t * nr)?;
        {
            let rw = route_warp_on(n, k);
            let rows_rw = t as i32;
            let mut b = s.launch_builder(if rw { &self.k.route_warp } else { &self.k.route });
            b.arg(&logits).arg(&n).arg(&k).arg(&mut idx).arg(&mut wts).arg(&0i32);
            if rw {
                b.arg(&rows_rw);
            }
            unsafe { b.launch(if rw { grid((t as usize).div_ceil(8), 256, 0) } else { grid(t, 512, 0) })? };
        }
        let sz = std::mem::size_of::<Desc>();
        let mut gu = tmp::<u8>(&s, t * 2 * ne * sz)?;
        let mut dn = tmp::<u8>(&s, t * ne * sz)?;
        let mut rec = tmp::<i32>(&s, t * nr)?;
        {
            let shared = self.shared_dev.slice(l * 3 * sz..(l + 1) * 3 * sz);
            let (store_dev, slot_bytes) = (self.store.dev, self.cache.slot_bytes as u64);
            let (li, nexp, nri) = (l as i32, c.num_experts as i32, nr as i32);
            let n_stage = self.n_stage as i32;
            let cpu_tab: u64 = 0; // multi-row MoE: no CPU tier yet
            let cpu_cap: i32 = 0;
            let mut b = s.launch_builder(&self.k.moe_desc);
            b.arg(&idx).arg(&self.resid_dev).arg(&self.sdesc_dev).arg(&self.range_dev).arg(&store_dev).arg(&self.cache.slot_tab)
                .arg(&slot_bytes).arg(&shared).arg(&li).arg(&nexp).arg(&nri).arg(&mut gu).arg(&mut dn)
                .arg(&mut self.stage_ctr).arg(&n_stage).arg(&self.stage_tab_dev).arg(&mut rec).arg(&cpu_tab).arg(&cpu_cap).arg(cpu_frac_milli());
            unsafe { b.launch(grid(t, 32, 0))? };
        }
        let ready = s.record_event(None)?;
        self.copy.wait(&ready)?;
        {
            let (store_dev, slot_bytes) = (self.store.dev, self.cache.slot_bytes as u64);
            let (li, nexp) = (l as i32, c.num_experts as i32);
            let mut b = self.copy.launch_builder(&self.k.moe_stage);
            b.arg(&idx).arg(&rec).arg(&self.range_dev).arg(&self.range_len_dev).arg(&store_dev).arg(&self.stage_tab_dev).arg(&slot_bytes).arg(&li).arg(&nexp);
            let blocks: u32 = std::env::var("BESPOKE_STAGE_BLOCKS").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
            let cfg = LaunchConfig { grid_dim: (blocks, (t * nr) as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            // BESPOKE_STAGE_SKIP=1: timing experiment only (misses compute on stale stage data).
            if std::env::var("BESPOKE_STAGE_SKIP").as_deref() != Ok("1") {
                unsafe { b.launch(cfg)? };
            }
        }
        let staged = self.copy.record_event(None)?;
        let gu_v = gu.slice(..);
        let dn_v = dn.slice(..);
        let mut xr = tmp::<f32>(&s, t * 2 * ne * h)?;
        let mut y = tmp::<f32>(&s, t * 2 * ne * inter)?;
        let mut a = tmp::<f32>(&s, t * ne * inter)?;
        let mut ar = tmp::<f32>(&s, t * ne * inter)?;
        let mut yd = tmp::<f32>(&s, t * ne * h)?;
        let gsplits = self.exl3_splits(2 * ne * t, h, inter);
        let dsplits = self.exl3_splits(ne * t, inter, h);
        let mut gpart = tmp::<f32>(&s, t * 2 * ne * gsplits as usize * inter)?;
        let mut dpart = tmp::<f32>(&s, t * ne * dsplits as usize * h)?;
        let (nei, ii, ti, hi) = (ne as i32, inter as i32, t as i32, h as i32);
        for phase in [0i32, 1] {
            if phase == 1 {
                s.wait(&staged)?;
            }
            if Self::fuse_rot() {
                self.exl3_gemv_fused(&gu_v, 2 * ne * t, h, inter, x, h, 2 * ne, &mut gpart, gsplits, phase)?;
            } else {
                {
                    let (xs, ki, xdiv) = (h as i32, h as i32, (2 * ne) as i32);
                    let cfg = LaunchConfig { grid_dim: ((h / 128) as u32, (t * 2 * ne) as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
                    if self.k.v11 {
                        let (zero, one) = (0i32, 1i32);
                        let mut b = s.launch_builder(&self.k.rot_in_xb);
                        b.arg(&gu_v).arg(x).arg(&zero).arg(&xs).arg(&xdiv).arg(&mut xr).arg(&phase).arg(&one);
                        unsafe { b.launch(Self::rot_cfg(cfg))? };
                    } else {
                        let mut b = s.launch_builder(&self.k.b_rot_in);
                        b.arg(&gu_v).arg(x).arg(&xs).arg(&mut xr).arg(&ki).arg(&phase).arg(&xdiv);
                        unsafe { b.launch(cfg)? };
                    }
                }
                self.exl3_stage_gemv(&gu_v, 2 * ne * t, h, inter, &xr, &mut gpart, gsplits, phase)?;
            }
            self.exl3_stage_out_into(&gu_v, 2 * ne * t, inter, &gpart, gsplits, &mut y, phase)?;
            {
                let mut b = s.launch_builder(&self.k.swiglu_rows);
                b.arg(&y).arg(&mut a).arg(&nei).arg(&ii).arg(&ti).arg(&gu_v).arg(&phase);
                unsafe { b.launch(cfg1(t * ne * inter, 256))? };
            }
            if Self::fuse_rot() {
                self.exl3_gemv_fused(&dn_v, ne * t, inter, h, &a, inter, 1, &mut dpart, dsplits, phase)?;
            } else {
                let _ = self.exl3_stage_in(&dn_v, ne * t, inter, h, &a, inter, &mut ar, phase)?;
                self.exl3_stage_gemv(&dn_v, ne * t, inter, h, &ar, &mut dpart, dsplits, phase)?;
            }
            self.exl3_stage_out_into(&dn_v, ne * t, h, &dpart, dsplits, &mut yd, phase)?;
        }
        let g = self.gemv_t(&format!("{p}.shared_expert_gate.weight"), x, t)?;
        let mut out = tmp::<f32>(&s, t * h)?;
        {
            let nri = nr as i32;
            let mut b = s.launch_builder(&self.k.combine_rows2);
            b.arg(&yd).arg(&wts).arg(&g).arg(&mut out).arg(&nri).arg(&hi).arg(&ti);
            unsafe { b.launch(cfg1(t * h, 256))? };
        }
        // Cache bookkeeping: the last row's routing / staging record for this layer.
        s.memcpy_dtod(&idx.slice((t - 1) * nr..t * nr), &mut self.route_idx.slice_mut(l * nr..(l + 1) * nr))?;
        s.memcpy_dtod(&rec.slice((t - 1) * nr..t * nr), &mut self.stage_rec.slice_mut(l * nr..(l + 1) * nr))?;
        if t <= 8 {
            s.memcpy_dtod(&idx, &mut self.route_all.slice_mut(l * 8 * nr..l * 8 * nr + t * nr))?;
            s.memcpy_dtod(&rec, &mut self.rec_all.slice_mut(l * 8 * nr..l * 8 * nr + t * nr))?;
        }
        Ok(out)
    }

    fn moe(&mut self, l: usize, x: &CudaSlice<f32>) -> Result<CudaSlice<f32>> {
        if self.store.gg_layers.get(l).is_some_and(|g| g.is_some()) {
            return self.moe_gg(l, x);
        }
        let c = self.cfg.clone();
        let p = format!("{}.mlp", layer_name(&c, l));
        let s = self.gpu.stream.clone();
        let nr = c.num_experts_per_tok;
        let ne = nr + 1;
        let (h, inter) = (c.hidden_size, c.moe_intermediate_size);
        let logits = self.gemv(&format!("{p}.gate.weight"), x)?;
        let (n, k) = (c.num_experts as i32, nr as i32);
        {
            let mut idx = self.route_idx.slice_mut(l * nr..(l + 1) * nr);
            let mut wts = self.route_w.slice_mut(l * nr..(l + 1) * nr);
            let rw = route_warp_on(n, k);
            let rows_rw = 1 as i32;
            let mut b = s.launch_builder(if rw { &self.k.route_warp } else { &self.k.route });
            b.arg(&logits).arg(&n).arg(&k).arg(&mut idx).arg(&mut wts).arg(&0i32);
            if rw {
                b.arg(&rows_rw);
            }
            unsafe { b.launch(if rw { grid((1 as usize).div_ceil(8), 256, 0) } else { grid(1, 512, 0) })? };
        }
        // D.S.W7: BESPOKE_MTP_TOPK=m — the draft layer uses only its m highest-weight experts (drafts change, outputs
        // stay exact: verify decides).
        if l >= c.num_hidden_layers {
            if let Some(m) = std::env::var("BESPOKE_MTP_TOPK").ok().and_then(|v| v.parse::<i32>().ok()).filter(|&m| m >= 1 && m < k) {
                let mut idx = self.route_idx.slice_mut(l * nr..(l + 1) * nr);
                let mut wts = self.route_w.slice_mut(l * nr..(l + 1) * nr);
                let mut b = s.launch_builder(&self.k.route_cut);
                b.arg(&mut idx).arg(&mut wts).arg(&k).arg(&m);
                unsafe { b.launch(grid(1, 32, 0))? };
            }
        }
        // BESPOKE_MTP_SKIP=1: the draft layer never waits for PCIe (REJECTED by default: acceptance drops, cuda LOG L-043).
        if l >= c.num_hidden_layers && std::env::var("BESPOKE_MTP_SKIP").as_deref() == Ok("1") {
            let mut idx = self.route_idx.slice_mut(l * nr..(l + 1) * nr);
            let mut wts = self.route_w.slice_mut(l * nr..(l + 1) * nr);
            let (li, nexp) = (l as i32, c.num_experts as i32);
            let mut b = s.launch_builder(&self.k.route_skip);
            b.arg(&mut idx).arg(&mut wts).arg(&self.resid_dev).arg(&li).arg(&nexp).arg(&k);
            unsafe { b.launch(grid(1, 32, 0))? };
        }
        self.mark("moe_route")?;
        if l + 1 < c.num_hidden_layers && std::env::var("BESPOKE_PREFETCH_EVAL").is_ok() {
            let lg2 = self.gemv(&format!("{}.mlp.gate.weight", layer_name(&c, l + 1)), x)?;
            let mut idx = self.pred_idx.slice_mut((l + 1) * nr..(l + 2) * nr);
            let mut wts = self.pred_w.slice_mut((l + 1) * nr..(l + 2) * nr);
            let rw = route_warp_on(n, k);
            let rows_rw = 1 as i32;
            let mut b = s.launch_builder(if rw { &self.k.route_warp } else { &self.k.route });
            b.arg(&lg2).arg(&n).arg(&k).arg(&mut idx).arg(&mut wts).arg(&0i32);
            if rw {
                b.arg(&rows_rw);
            }
            unsafe { b.launch(if rw { grid((1 as usize).div_ceil(8), 256, 0) } else { grid(1, 512, 0) })? };
        }
        let sz = std::mem::size_of::<Desc>();
        let slot = MOE_SLOT_DESCS * sz;
        let gu_off = l * slot;
        let dn_off = gu_off + 2 * ne * sz;
        {
            let idx = self.route_idx.slice(l * nr..(l + 1) * nr);
            let shared = self.shared_dev.slice(l * 3 * sz..(l + 1) * 3 * sz);
            let (mut gu, mut dn) = self.moe_dev.split_at_mut(dn_off);
            let mut gu = gu.slice_mut(gu_off..dn_off);
            let mut dn = dn.slice_mut(0..ne * sz);
            let (store_dev, slot_bytes) = (self.store.dev, self.cache.slot_bytes as u64);
            let (li, nexp, nri) = (l as i32, c.num_experts as i32, nr as i32);
            use cudarc::driver::DevicePtr;
            let n_stage = self.n_stage as i32;
            let mut rec = self.stage_rec.slice_mut(l * nr..(l + 1) * nr);
            // CPU tier (main layers, single row): its experts get phase 2 instead of staging.
            let cpu_tab: u64 = if l < c.num_hidden_layers { self.cpu_tier.as_ref().map(|ct| ct.tab.device_ptr(&s).0).unwrap_or(0) } else { 0 };
            let cpu_cap: i32 = std::env::var("BESPOKE_CPU_CAP").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
            let mut b = s.launch_builder(&self.k.moe_desc);
            b.arg(&idx).arg(&self.resid_dev).arg(&self.sdesc_dev).arg(&self.range_dev).arg(&store_dev).arg(&self.cache.slot_tab)
                .arg(&slot_bytes).arg(&shared).arg(&li).arg(&nexp).arg(&nri).arg(&mut gu).arg(&mut dn)
                .arg(&mut self.stage_ctr).arg(&n_stage).arg(&self.stage_tab_dev).arg(&mut rec).arg(&cpu_tab).arg(&cpu_cap).arg(cpu_frac_milli());
            unsafe { b.launch(grid(1, 32, 0))? };
        }
        let cpu_on = l < c.num_hidden_layers && self.cpu_tier.is_some();
        if cpu_on {
            let ct = self.cpu_tier.as_mut().unwrap();
            let idx = self.route_idx.slice(l * nr..(l + 1) * nr);
            let rec = self.stage_rec.slice(l * nr..(l + 1) * nr);
            let (li, nexp, nri, hi) = (l as i32, c.num_experts as i32, nr as i32, h as i32);
            let host = ct.host_dev;
            let mut b = s.launch_builder(&self.k.cpu_post);
            b.arg(&rec).arg(&idx).arg(&ct.tab).arg(x).arg(&host).arg(&mut ct.seq).arg(&li).arg(&nexp).arg(&nri).arg(&hi);
            unsafe { b.launch(grid(1, 256, 0))? };
        }
        // Misses are copied on the copy stream while the main stream computes the ready experts (phase 0).
        let ready = s.record_event(None)?;
        self.copy.wait(&ready)?;
        {
            let idx = self.route_idx.slice(l * nr..(l + 1) * nr);
            let rec = self.stage_rec.slice(l * nr..(l + 1) * nr);
            let (store_dev, slot_bytes) = (self.store.dev, self.cache.slot_bytes as u64);
            let (li, nexp) = (l as i32, c.num_experts as i32);
            let mut b = self.copy.launch_builder(&self.k.moe_stage);
            b.arg(&idx).arg(&rec).arg(&self.range_dev).arg(&self.range_len_dev).arg(&store_dev).arg(&self.stage_tab_dev).arg(&slot_bytes).arg(&li).arg(&nexp);
            let blocks: u32 = std::env::var("BESPOKE_STAGE_BLOCKS").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
            let cfg = LaunchConfig { grid_dim: (blocks, nr as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            if std::env::var("BESPOKE_STAGE_SKIP").as_deref() != Ok("1") {
                unsafe { b.launch(cfg)? };
            }
        }
        let staged = self.copy.record_event(None)?;
        let gu_dev = self.moe_dev.slice(gu_off..gu_off + 2 * ne * sz);
        let dn_dev = self.moe_dev.slice(dn_off..dn_off + ne * sz);
        let (nei, ii, hi) = (ne as i32, inter as i32, h as i32);
        let mut xr = tmp::<f32>(&self.gpu.stream, 2 * ne * h)?;
        let mut y = tmp::<f32>(&self.gpu.stream, 2 * ne * inter)?;
        let mut a = tmp::<f32>(&self.gpu.stream, ne * inter)?;
        let mut ar = tmp::<f32>(&self.gpu.stream, ne * inter)?;
        let mut yd = tmp::<f32>(&self.gpu.stream, ne * h)?;
        let gsplits = Self::moe_splits().unwrap_or(self.exl3_splits(2 * ne, h, inter));
        let dsplits = Self::moe_splits().unwrap_or(self.exl3_splits(ne, inter, h));
        let mut gpart = tmp::<f32>(&self.gpu.stream, 2 * ne * gsplits as usize * inter)?;
        let mut dpart = tmp::<f32>(&self.gpu.stream, ne * dsplits as usize * h)?;
        // Phase 0 (ready experts + shared) runs while the misses are copied; phase 1 after the copy.
        for phase in [0i32, 1] {
            if phase == 1 {
                self.mark_ev("moe_p0")?;
                s.wait(&staged)?;
                self.mark_ev("moe_wait")?;
            }
            if Self::fuse_rot() {
                self.exl3_gemv_fused(&gu_dev, 2 * ne, h, inter, x, 0, 1, &mut gpart, gsplits, phase)?;
            } else {
                let _ = self.exl3_stage_in(&gu_dev, 2 * ne, h, inter, x, 0, &mut xr, phase)?;
                self.mark_ev("x_gu_rot_in")?;
                self.exl3_stage_gemv(&gu_dev, 2 * ne, h, inter, &xr, &mut gpart, gsplits, phase)?;
                self.mark_ev("x_gu_gemv")?;
            }
            if self.k.v11 && !Self::fuse_rot() && Self::mid_fuse() {
                // gate / up rot_out + swiglu + down rot_in in one kernel.
                let (one, nes) = (1i32, ne as i32);
                let mut b = s.launch_builder(&self.k.moe_mid);
                b.arg(&gu_dev).arg(&dn_dev).arg(&gpart).arg(&gsplits).arg(&mut ar).arg(&phase).arg(&one).arg(&nes);
                unsafe { b.launch(LaunchConfig { grid_dim: ((inter / 128) as u32, ne as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 })? };
                self.mark_ev("x_mid")?;
                if !self.gemv11_out(&dn_dev, ne, h, &ar, &mut dpart, dsplits, phase, 1, &mut yd)? {
                    self.exl3_stage_gemv(&dn_dev, ne, inter, h, &ar, &mut dpart, dsplits, phase)?;
                    self.mark_ev("x_dn_gemv")?;
                    self.exl3_stage_out_into(&dn_dev, ne, h, &dpart, dsplits, &mut yd, phase)?;
                }
                self.mark_ev("x_dn_rot_out")?;
                continue;
            }
            self.exl3_stage_out_into(&gu_dev, 2 * ne, inter, &gpart, gsplits, &mut y, phase)?;
            self.mark_ev("x_gu_rot_out")?;
            {
                let mut b = s.launch_builder(&self.k.moe_swiglu);
                b.arg(&y).arg(&mut a).arg(&nei).arg(&ii).arg(&gu_dev).arg(&phase);
                unsafe { b.launch(cfg1(ne * inter, 256))? };
            }
            self.mark_ev("x_swiglu")?;
            if Self::fuse_rot() {
                self.exl3_gemv_fused(&dn_dev, ne, inter, h, &a, inter, 1, &mut dpart, dsplits, phase)?;
            } else {
                let _ = self.exl3_stage_in(&dn_dev, ne, inter, h, &a, inter, &mut ar, phase)?;
                self.mark_ev("x_dn_rot_in")?;
                self.exl3_stage_gemv(&dn_dev, ne, inter, h, &ar, &mut dpart, dsplits, phase)?;
                self.mark_ev("x_dn_gemv")?;
            }
            self.exl3_stage_out_into(&dn_dev, ne, h, &dpart, dsplits, &mut yd, phase)?;
            self.mark_ev("x_dn_rot_out")?;
        }
        self.mark_ev("moe_p1")?;
        drop(gu_dev);
        drop(dn_dev);
        let g = self.gemv(&format!("{p}.shared_expert_gate.weight"), x)?;
        if cpu_on {
            // The CPU tier's outputs into their rows of yd (waits for the worker's answer).
            let ct = self.cpu_tier.as_ref().unwrap();
            let host = ct.host_dev;
            let (nri, hi) = (nr as i32, h as i32);
            let mut b = s.launch_builder(&self.k.cpu_gather);
            b.arg(&host).arg(&ct.seq).arg(&mut yd).arg(&nri).arg(&hi);
            unsafe { b.launch(grid(8, 256, 0))? };
        }
        let mut out = tmp::<f32>(&self.gpu.stream, h)?;
        let nri = nr as i32;
        {
            let wts = self.route_w.slice(l * nr..(l + 1) * nr);
            let mut b = s.launch_builder(&self.k.moe_combine);
            b.arg(&yd).arg(&wts).arg(&g).arg(&mut out).arg(&nri).arg(&hi);
            unsafe { b.launch(cfg1(h, 256))? };
        }
        Ok(out)
    }

}

/// An uninitialized device buffer from the stream-ordered pool (every temporary here is fully written before use).
#[track_caller]
pub(crate) fn tmp<T: cudarc::driver::DeviceRepr>(stream: &Arc<cudarc::driver::CudaStream>, n: usize) -> Result<CudaSlice<T>> {
    let at = std::panic::Location::caller();
    // SAFETY: callers write every element before reading it.
    let first = unsafe { stream.alloc::<T>(n) };
    // L-210: on an out-of-memory error, drain the stream so its stream-ordered frees complete, trim the pool's free
    // blocks back to the device and retry once (freed depth-sized temporaries are often slightly too small to reuse).
    // Not while the stream is capturing a graph (no synchronize there). BESPOKE_TMP_RETRY=0: off.
    let first = match first {
        Err(_) if std::env::var("BESPOKE_TMP_RETRY").as_deref() != Ok("0") && !stream_capturing(stream) && stream.synchronize().is_ok() => {
            trim_default_pool();
            let r = unsafe { stream.alloc::<T>(n) };
            if vram_log_on() {
                vram_log(&format!("alloc retry after a pool trim ({} MiB at {}:{}): {}", (n * std::mem::size_of::<T>()) as f64 / 1048576.0,
                                  at.file(), at.line(), if r.is_ok() { "ok" } else { "failed" }));
            }
            r
        }
        r => r,
    };
    match first {
        Ok(v) => Ok(v),
        Err(e) => {
            // WORKPLAN S2: an OOM names its buffer.
            if vram_log_on() {
                vram_log(&format!("ALLOC FAILED {} MiB at {}:{}", (n * std::mem::size_of::<T>()) as f64 / 1048576.0, at.file(), at.line()));
            }
            Err(anyhow!("device alloc of {} bytes at {}:{}: {e}", n * std::mem::size_of::<T>(), at.file(), at.line()))
        }
    }
}

fn stream_capturing(stream: &Arc<cudarc::driver::CudaStream>) -> bool {
    let mut st = cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
    unsafe { cudarc::driver::sys::cuStreamIsCapturing(stream.cu_stream(), &mut st) };
    st != cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
}

/// The device's default stream-ordered pool trimmed to its in-use blocks.
pub(crate) fn trim_default_pool() {
    unsafe {
        let mut pool: cudarc::driver::sys::CUmemoryPool = std::ptr::null_mut();
        let mut dev: cudarc::driver::sys::CUdevice = 0;
        cudarc::driver::sys::cuCtxGetDevice(&mut dev);
        if cudarc::driver::sys::cuDeviceGetDefaultMemPool(&mut pool, dev) == cudarc::driver::sys::CUresult::CUDA_SUCCESS {
            cudarc::driver::sys::cuMemPoolTrimTo(pool, 0);
        }
    }
}

/// BESPOKE_VRAM_LOG=1 (WORKPLAN S2): free / used VRAM at prefill start / end, before each graph capture and on any
/// failed `tmp` allocation (with its size and call site).
pub(crate) fn vram_log_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("BESPOKE_VRAM_LOG").as_deref() == Ok("1"))
}

pub(crate) fn vram_log(site: &str) {
    if let Ok((free, total)) = cudarc::driver::result::mem_get_info() {
        eprintln!("[vram] {site}: free {} MiB, used {} MiB", free >> 20, (total - free) >> 20);
    }
}

pub(crate) fn dget<'m>(dense: &'m HashMap<String, Dense>, name: &str) -> Result<&'m Dense> {
    dense.get(name).ok_or_else(|| anyhow!("dense tensor {name} not loaded"))
}

fn ck_u16(ck: &Checkpoint, name: &str) -> Result<Vec<u16>> {
    let t = ck.tensor(name)?;
    let b = t.data();
    Ok(b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
}

fn upload_exl3(gpu: &Gpu, lin: &Linear) -> Result<Exl3Dev> {
    let s = &gpu.stream;
    let (ka, half_k) = bits_args(lin.bits);
    let cb = cb_arg(lin.codebook);
    Ok(Exl3Dev {
        trellis: s.clone_htod(&lin.trellis[..])?,
        suh: s.clone_htod(&lin.suh[..])?,
        svh: s.clone_htod(&lin.svh[..])?,
        k: lin.in_features,
        n: lin.out_features,
        words: lin.bits.words() as i32,
        ka,
        half_k,
        cb,
    })
}

/// Standalone decode-GEMV probe (one EXL3 tensor, no expert store): rot_in + GEMV (`kernel`) + rot_out, `iters`
/// times; returns µs per call. Small enough to run under a profiler.
/// Returns (µs per rot_in + gemv + rot_out, µs per back-to-back gemv launch alone).
pub fn gemv_probe(gpu: &Gpu, lin: &Linear, kernel: &str, iters: usize, threads: u32) -> Result<(f64, f64)> {
    let s = gpu.stream.clone();
    let module = gpu.ctx.load_module(Ptx::from_binary(cubins::FLASHNEXT.to_vec()))?;
    let (rot_in, gemv, rot_out) = (module.load_function("batch_rot_in")?, module.load_function(kernel)?, module.load_function("batch_rot_out")?);
    let d = upload_exl3(gpu, lin)?;
    let desc = s.clone_htod(&desc_bytes(&[desc_of(gpu, &d)]))?;
    let (k, n) = (d.k, d.n);
    if kernel == "batch_gemv11" {
        // rot_in_xb (T rows) + v11; T from BESPOKE_PROBE_T.
        let t: usize = std::env::var("BESPOKE_PROBE_T").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
        let rot_xb = module.load_function("rot_in_xb")?;
        let base = n / 16;
        let target: usize = std::env::var("BESPOKE_SPLIT_TARGET").ok().and_then(|v| v.parse().ok()).unwrap_or(656);
        let splits = (target.div_ceil(base)).clamp(1, (k / 16 / 4).max(1));
        let x = s.clone_htod(&vec![0.01f32; k * t])?;
        let mut xb = s.alloc_zeros::<u32>(k / 2 * t)?;
        let mut part = s.alloc_zeros::<f32>(splits * n * t)?;
        let (ki, sp, ph, ti, one, zero) = (k as i32, splits as i32, -1i32, t as i32, 1i32, 0i32);
        let mut g = |xb: &CudaSlice<u32>, part: &mut CudaSlice<f32>| -> Result<()> {
            let mut b = s.launch_builder(&gemv);
            let ni = n as i32;
            b.arg(&desc).arg(xb).arg(part).arg(&ni).arg(&sp).arg(&ph).arg(&ti);
            unsafe { b.launch(LaunchConfig { grid_dim: ((n / 16) as u32, 1, splits as u32), block_dim: (threads, 1, 1), shared_mem_bytes: 0 })? };
            Ok(())
        };
        let mut full = |xb: &mut CudaSlice<u32>, part: &mut CudaSlice<f32>| -> Result<()> {
            let mut b = s.launch_builder(&rot_xb);
            b.arg(&desc).arg(&x).arg(&ki).arg(&zero).arg(&one).arg(&mut *xb).arg(&ph).arg(&ti);
            unsafe { b.launch(LaunchConfig { grid_dim: ((k / 128) as u32, t as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 })? };
            g(xb, part)
        };
        for _ in 0..3 {
            full(&mut xb, &mut part)?;
        }
        s.synchronize()?;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            full(&mut xb, &mut part)?;
        }
        s.synchronize()?;
        let f = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            g(&xb, &mut part)?;
        }
        s.synchronize()?;
        return Ok((f, t0.elapsed().as_secs_f64() * 1e6 / iters as f64));
    }
    let x = s.clone_htod(&vec![0.01f32; k])?;
    let base = n / 16;
    let target: usize = std::env::var("BESPOKE_SPLIT_TARGET").ok().and_then(|v| v.parse().ok()).unwrap_or(656);
    let splits = (target.div_ceil(base)).clamp(1, (k / 16 / 4).max(1));
    let mut xr = s.alloc_zeros::<f32>(k)?;
    let mut part = s.alloc_zeros::<f32>(splits * n)?;
    let mut y = s.alloc_zeros::<f32>(n)?;
    let (ki, ni, sp, zero, one, ph) = (k as i32, n as i32, splits as i32, 0i32, 1i32, -1i32);
    // "batch_gemv9_rows_T": one matrix applied to T rows (x / partials sized for T, phase 0).
    let v10 = kernel.starts_with("batch_gemv10");
    let rows_t: usize = if v10 {
        std::env::var("BESPOKE_PROBE_T").ok().and_then(|v| v.parse().ok()).unwrap_or(1)
    } else {
        kernel.strip_prefix("batch_gemv9_rows_").and_then(|v| v.parse().ok()).unwrap_or(0)
    };
    let t_arg = rows_t as i32;
    let smem = if rows_t > 0 { ((k / 16).div_ceil(splits) * 8 * 4 * rows_t) as u32 } else { ((k / 16).div_ceil(splits) * 16 * 4) as u32 };
    let xr_rows = s.alloc_zeros::<f32>(k * rows_t.max(1))?;
    let part_rows = s.alloc_zeros::<f32>(splits * n * rows_t.max(1))?;
    let part_rows_ptr = { use cudarc::driver::DevicePtr; part_rows.device_ptr(&s).0 };
    let ph0 = 0i32;
    let gemv_only = |xr: &CudaSlice<f32>, part: &mut CudaSlice<f32>| -> Result<()> {
        let mut b = s.launch_builder(&gemv);
        if rows_t > 0 {
            b.arg(&desc).arg(&xr_rows).arg(&ki).arg(&part_rows_ptr).arg(&ni).arg(&sp).arg(&ph0);
            if v10 {
                b.arg(&t_arg);
            }
            let _ = (xr, part);
        } else {
            b.arg(&desc).arg(xr).arg(&ki).arg(part).arg(&ni).arg(&sp).arg(&ph);
        }
        unsafe { b.launch(LaunchConfig { grid_dim: ((n / 16) as u32, 1, splits as u32), block_dim: (threads, 1, 1), shared_mem_bytes: smem })? };
        Ok(())
    };
    let run = |xr: &mut CudaSlice<f32>, part: &mut CudaSlice<f32>, y: &mut CudaSlice<f32>| -> Result<()> {
        let mut b = s.launch_builder(&rot_in);
        b.arg(&desc).arg(&x).arg(&zero).arg(&mut *xr).arg(&ki).arg(&ph).arg(&one);
        unsafe { b.launch(LaunchConfig { grid_dim: ((k / 128) as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 })? };
        gemv_only(xr, part)?;
        let mut b = s.launch_builder(&rot_out);
        b.arg(&desc).arg(&*part).arg(&ni).arg(&sp).arg(&mut *y).arg(&ni).arg(&ph);
        unsafe { b.launch(LaunchConfig { grid_dim: ((n / 128) as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 })? };
        Ok(())
    };
    for _ in 0..3 {
        run(&mut xr, &mut part, &mut y)?;
    }
    s.synchronize()?;
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        run(&mut xr, &mut part, &mut y)?;
    }
    s.synchronize()?;
    let full = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        gemv_only(&xr, &mut part)?;
    }
    s.synchronize()?;
    Ok((full, t0.elapsed().as_secs_f64() * 1e6 / iters as f64))
}

/// Batched v11 probe: `lins` (equal shapes, e.g. several experts of a layer) in one launch, T rows each, like the MoE.
/// Returns µs per launch of the GEMV alone and the split count used.
pub fn gemv11_batch_probe(gpu: &Gpu, lins: &[Linear], iters: usize, t: usize, splits: usize) -> Result<(f64, usize)> {
    let s = gpu.stream.clone();
    let module = gpu.ctx.load_module(Ptx::from_binary(cubins::FLASHNEXT.to_vec()))?;
    let (rot_xb, gemv) = (module.load_function("rot_in_xb")?, module.load_function("batch_gemv11")?);
    let devs: Vec<Exl3Dev> = lins.iter().map(|l| upload_exl3(gpu, l)).collect::<Result<_>>()?;
    let descs: Vec<Desc> = devs.iter().map(|d| desc_of(gpu, d)).collect();
    let desc = s.clone_htod(&desc_bytes(&descs))?;
    let (k, n, count) = (devs[0].k, devs[0].n, devs.len());
    let x = s.clone_htod(&vec![0.01f32; k * t])?;
    let mut xb = s.alloc_zeros::<u32>(count * t * k / 2)?;
    let mut part = s.alloc_zeros::<f32>(count * t * splits * n)?;
    let (ki, sp, ph, ti, one, zero, ni) = (k as i32, splits as i32, -1i32, t as i32, 1i32, 0i32, n as i32);
    {
        let mut b = s.launch_builder(&rot_xb);
        b.arg(&desc).arg(&x).arg(&ki).arg(&zero).arg(&one).arg(&mut xb).arg(&ph).arg(&ti);
        unsafe { b.launch(LaunchConfig { grid_dim: ((k / 128) as u32, (count * t) as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 })? };
    }
    let mut g = || -> Result<()> {
        let mut b = s.launch_builder(&gemv);
        b.arg(&desc).arg(&xb).arg(&mut part).arg(&ni).arg(&sp).arg(&ph).arg(&ti);
        unsafe { b.launch(LaunchConfig { grid_dim: ((n / 16) as u32, count as u32, splits as u32), block_dim: (128, 1, 1), shared_mem_bytes: 0 })? };
        Ok(())
    };
    for _ in 0..5 {
        g()?;
    }
    s.synchronize()?;
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        g()?;
    }
    s.synchronize()?;
    Ok((t0.elapsed().as_secs_f64() * 1e6 / iters as f64, splits))
}

// ------------------------------------------------------------------------------------------------ GEMV harness (Phase D)
impl<'a> Engine<'a> {
    /// GEMV harness (decode gap, WORKPLAN D): the decode GEMV shapes on real weights in isolation — routed experts of
    /// `layer` copied to VRAM (gate / up: 2U matrices 2560 -> 640, down: U matrices 640 -> 2560) and one dense tensor
    /// per distinct (k, n) shape, at T = 1 and 3 rows — timing batch_gemv11, batch_gemv12 and the two ceiling kernels
    /// (load-only: the memory ceiling of the access pattern; decode-only: decode + mma with no DRAM traffic), with a
    /// bitwise 11 vs 12 check. Prints µs, GB/s of trellis bytes and the percentage of each ceiling.
    /// Isolated decode expert kernels on real GGUF rows (the counterpart of Strata's native_expert_bench): `g` experts
    /// of layer `l` copied to VRAM, `t` tokens per expert (rows of an 8-token window), fused gate/up + down in one phase,
    /// `iters` timed calls. Prints µs per call and GB/s over the experts' bytes.
    /// BESPOKE_GQ_BENCH_SWEEP=1: layers l and l + 1, windows of 1..=5 rows, 1..=min(t, 3) rows per expert.
    pub fn gq_expert_bench_sweep(&mut self, l: usize, g: usize, iters: usize) -> Result<()> {
        for ll in [l, l + 1] {
            for t in 1..=5 {
                for r in 1..=t.min(3) {
                    self.gq_expert_bench_r(ll, g, t, iters, Some(r))?;
                }
            }
        }
        Ok(())
    }

    pub fn gq_expert_bench(&mut self, l: usize, g: usize, t: usize, iters: usize) -> Result<()> {
        self.gq_expert_bench_r(l, g, t, iters, None)
    }

    fn gq_expert_bench_r(&mut self, l: usize, g: usize, t: usize, iters: usize, r_over: Option<usize>) -> Result<()> {
        use cudarc::driver::DevicePtr;
        let c = self.cfg.clone();
        let (h, inter, nr) = (c.hidden_size, c.moe_intermediate_size, c.num_experts_per_tok);
        let gl = self.store.gg_layers[l].ok_or_else(|| anyhow!("layer {l}: not a GGUF expert layer"))?;
        ensure!(g >= 1 && g <= 128 && (1..=8).contains(&t), "1..=128 experts, 1..=8 tokens");
        let s = self.gpu.stream.clone();
        let k = self.gg_k.as_ref().unwrap();
        let mq = crate::gguf::gq_mq(t);
        let slot = self.store.ranges[l].iter().map(|r| r.1).max().unwrap();
        let mut buf = s.alloc_zeros::<u8>(g * slot)?;
        let mut addr = vec![0u64; g];
        let mut bytes = 0usize;
        for u in 0..g {
            let e = (u * 37 + 11) % c.num_experts;   // spread over the layer's experts
            let (off, len) = self.store.ranges[l][e];
            let host = unsafe { std::slice::from_raw_parts(self.store.host.add(off), len) };
            s.memcpy_htod(host, &mut buf.slice_mut(u * slot..u * slot + len))?;
            addr[u] = buf.device_ptr(&s).0 + (u * slot) as u64;
            bytes += len;
        }
        // q = row * nr + slot of the row's routing; entry j of expert u: row (u + j) % 8 (distinct tokens of a window).
        // BESPOKE_GQ_BENCH_R=r: each expert has r of the window's rows (decode: ~1.5 at T5 — Strata's route stats), the
        // kernel still the t-row window's (MQ bucket); default r = t (every expert has every row).
        let r: usize = r_over.or_else(|| std::env::var("BESPOKE_GQ_BENCH_R").ok().and_then(|v| v.parse().ok())).unwrap_or(t).clamp(1, t);
        let rows = 8usize;
        let mut uq = vec![0i32; g * 8];
        for u in 0..g {
            for j in 0..r {
                uq[u * 8 + j] = (((u + j) % rows) * nr + (u % nr)) as i32;
            }
        }
        let uq_d = s.clone_htod(&uq)?;
        let un_d = s.clone_htod(&vec![r as i32; g])?;
        let addr_d = s.clone_htod(&addr)?;
        let rec_d = s.clone_htod(&vec![-1i32; g])?;
        let x: Vec<f32> = (0..rows * h).map(|i| ((i * 2654435761usize) % 1000) as f32 / 500.0 - 1.0).collect();
        let x_d = s.clone_htod(&x)?;
        let (xq, xd) = self.gq_quantize(&x_d, h, rows)?;
        let nq = rows * nr;
        let mut hq = s.alloc_zeros::<i32>(nq * inter / 4)?;
        let mut hd = s.alloc_zeros::<f32>(nq * inter / 32)?;
        let mut yd = s.alloc_zeros::<f32>(nq * h)?;
        let (nri, hi, ii, ph) = (nr as i32, h as i32, inter as i32, 2i32);
        let (gb, rb, db, doff) = (gl.gate_bytes as i64, gl.gu_row_bytes as i64, gl.dn_row_bytes as i64, (2 * gl.gate_bytes) as i64);
        let (f_gu, f_dn) = match crate::gguf::gq_chunk(t) {
            Some(c) => (&k.gq_guq_c[&(gl.ty_gu, c)], &k.gq_dn_c[&(gl.ty_dn, c)]),
            None => (&k.gq_guq[&(gl.ty_gu, mq)], &k.gq_dn[&(gl.ty_dn, mq)]),
        };
        let mut run = |only_gu: bool| -> Result<()> {
            let mut b = s.launch_builder(f_gu);
            b.arg(&xq).arg(&xd).arg(&uq_d).arg(&un_d).arg(&addr_d).arg(&nri).arg(&gb).arg(&rb).arg(&hi).arg(&ii).arg(&mut hq).arg(&mut hd).arg(&rec_d).arg(&ph);
            unsafe { b.launch(LaunchConfig { grid_dim: ((inter / 32) as u32, g as u32, 1), block_dim: (512, 1, 1), shared_mem_bytes: 0 })? };
            if !only_gu {
                let mut b = s.launch_builder(f_dn);
                b.arg(&hq).arg(&hd).arg(&uq_d).arg(&un_d).arg(&addr_d).arg(&doff).arg(&db).arg(&ii).arg(&hi).arg(&mut yd).arg(&rec_d).arg(&ph);
                unsafe { b.launch(LaunchConfig { grid_dim: (h.div_ceil(crate::gguf::gq_rows_per_block(inter)) as u32, g as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })? };
            }
            Ok(())
        };
        for only_gu in [false, true] {
            for _ in 0..10 { run(only_gu)?; }
            s.synchronize()?;
            let e0 = s.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?;
            for _ in 0..iters { run(only_gu)?; }
            let e1 = s.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?;
            e1.synchronize()?;
            let us = e0.elapsed_ms(&e1)? as f64 * 1e3 / iters as f64;
            let b = if only_gu { 2 * g * gl.gate_bytes } else { bytes };
            println!("layer {l} ({:?} gate/up, {:?} down): {g} experts, window {t} rows, {r} per expert, {}: {us:.1} us per call, {:.0} GB/s",
                     gl.ty_gu, gl.ty_dn, if only_gu { "gate/up only" } else { "gate/up + down" }, b as f64 / us / 1e3);
        }
        Ok(())
    }

    pub fn gemv_bench(&mut self, reps: usize, layer: usize, n_exp: usize) -> Result<()> {
        use cudarc::driver::DevicePtr;
        let s = self.gpu.stream.clone();
        let m = self.gpu.ctx.load_module(Ptx::from_binary(cubins::FLASHNEXT.to_vec()))?;
        let kern = [("gemv11", m.load_function("batch_gemv11")?), ("gemv13", m.load_function("batch_gemv13")?),
                    ("ceil_load", m.load_function("gemv_ceil_load")?), ("ceil_decode", m.load_function("gemv_ceil_decode")?)];
        // Cache-honest (KERNEL-TUNING.md step 4): every case is a list of descriptor sets of the same shape, one per
        // layer, used in turn by successive repetitions, so the working set is many times the 6 MB L2.
        let mut cases: Vec<(String, Vec<Vec<Desc>>, usize, usize)> = vec![];
        let n_l = self.store.ranges.len();
        let layers: Vec<usize> = (0..8).map(|i| (layer + i * 6) % n_l).collect();
        let mut keep = vec![];
        let (mut gu_sets, mut dn_sets) = (vec![], vec![]);
        for &l in &layers {
            let ranges = &self.store.ranges[l];
            let total: usize = ranges.iter().take(n_exp).map(|r| r.1).sum();
            let mut ebuf = s.alloc_zeros::<u8>(total.max(1))?;
            let edev = ebuf.device_ptr(&s).0;
            let (mut gate, mut up, mut down) = (vec![], vec![], vec![]);
            let mut at = 0usize;
            for e in 0..n_exp {
                let (off, len) = ranges[e];
                let src = unsafe { std::slice::from_raw_parts(self.store.host.add(off), len) };
                s.memcpy_htod(src, &mut ebuf.slice_mut(at..at + len))?;
                let (from, to) = (self.store.dev + off as u64, edev + at as u64);
                let mut d3 = self.store.descs[l][e];
                for d in d3.iter_mut() {
                    d.trellis = d.trellis - from + to;
                    d.suh = d.suh - from + to;
                    d.svh = d.svh - from + to;
                    d.phase = 0;
                }
                gate.push(d3[0]);
                up.push(d3[1]);
                down.push(d3[2]);
                at += len;
            }
            gate.extend(up);
            gu_sets.push(gate);
            dn_sets.push(down);
            keep.push(ebuf);
        }
        let (k_gu, n_gu, k_dn, n_dn) = (gu_sets[0][0].k as usize, gu_sets[0][0].n as usize, dn_sets[0][0].k as usize, dn_sets[0][0].n as usize);
        cases.push((format!("experts gate+up x{} ({k_gu}->{n_gu}), {} layers", gu_sets[0].len(), gu_sets.len()), gu_sets, k_gu, n_gu));
        cases.push((format!("experts down x{} ({k_dn}->{n_dn}), {} layers", dn_sets[0].len(), dn_sets.len()), dn_sets, k_dn, n_dn));
        // Dense: one case per (name with the layer number removed, shape), rotating over every layer's tensor.
        let mut names: Vec<&String> = self.exl3.keys().collect();
        names.sort();
        let mut groups: Vec<(String, usize, usize, Vec<Desc>)> = vec![];
        for nm in names {
            let lin = &self.exl3[nm];
            if lin.k % 128 != 0 || lin.n % 128 != 0 {
                continue;
            }
            let key: String = nm.split('.').map(|p| if p.chars().all(|c| c.is_ascii_digit()) { "*" } else { p }).collect::<Vec<_>>().join(".");
            let mut d = self.exl3_desc_host[self.exl3_idx[nm]];
            d.phase = 0;
            match groups.iter_mut().find(|g| g.0 == key && g.1 == lin.k && g.2 == lin.n) {
                Some(g) => g.3.push(d),
                None => groups.push((key, lin.k, lin.n, vec![d])),
            }
        }
        let mut seen = std::collections::HashSet::new();
        for (key, k, n, ds) in groups {
            if !seen.insert((k, n)) {
                continue;
            }
            let label = format!("dense {key} ({k}->{n}), {} tensors", ds.len());
            cases.push((label, ds.into_iter().map(|d| vec![d]).collect(), k, n));
        }
        let stream_k = m.load_function("gemv_ceil_stream")?;
        let mut sink = s.alloc_zeros::<u32>(1)?;
        println!("{:<74} {:>2} {:>8} {:>8} {:>8} {:>8} {:>8} {:>6} {:>6} {:>6} {:>6}  check",
                 "case", "T", "g11 us", "g13 us", "load us", "dec us", "strm us", "GB/s", "%load", "%dec", "%strm");
        let flags = Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT);
        for (name, sets, k, n) in &cases {
            for t in [1usize, 3] {
                if *n > 100_000 && t > 1 {
                    continue;
                }
                let count = sets[0].len();
                let dds: Vec<CudaSlice<u8>> = sets.iter().map(|ds| s.clone_htod(&desc_bytes(ds))).collect::<Result<_, _>>()?;
                let tiles_k = k / 16;
                let xw = count * tiles_k * t * 8;
                let xh: Vec<u32> = (0..xw).map(|i| 0x2c00_2c00u32 ^ ((i as u32).wrapping_mul(2654435761) & 0x03ff_03ff)).collect();
                let xb = s.clone_htod(&xh)?;
                let splits = self.exl3_splits(count, *k, *n);
                let plen = count * t * splits as usize * n;
                let mut times = [0f64; 4];
                let mut outs: Vec<Vec<f32>> = vec![];
                let mut check = String::from("ok");
                for (ki, (_, f)) in kern.iter().enumerate() {
                    let mut part = s.alloc_zeros::<f32>(plen)?;
                    let (ni, ph, ti) = (*n as i32, -1i32, t as i32);
                    let cfg = LaunchConfig { grid_dim: ((n / 16) as u32, count as u32, splits as u32), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
                    let run = |part: &mut CudaSlice<f32>, set: usize| -> Result<()> {
                        let mut b = s.launch_builder(f);
                        b.arg(&dds[set]).arg(&xb).arg(part).arg(&ni).arg(&splits).arg(&ph).arg(&ti);
                        unsafe { b.launch(cfg)? };
                        Ok(())
                    };
                    if ki < 2 {
                        // Negative control: NaN bits everywhere, then one run on set 0 must overwrite every element.
                        s.clone_htod(&vec![f32::from_bits(0xffff_ffff); plen]).map(|v| part = v)?;
                        run(&mut part, 0)?;
                        let o = s.clone_dtoh(&part)?;
                        let missed = o.iter().filter(|x| x.to_bits() == 0xffff_ffff).count();
                        if missed > 0 {
                            check = format!("{} unwritten by {}", missed, kern[ki].0);
                        }
                        outs.push(o);
                    }
                    for i in 0..5 {
                        run(&mut part, i % dds.len())?;
                    }
                    let e0 = s.record_event(flags)?;
                    for i in 0..reps {
                        run(&mut part, i % dds.len())?;
                    }
                    let e1 = s.record_event(flags)?;
                    s.synchronize()?;
                    times[ki] = e0.elapsed_ms(&e1)? as f64 * 1e3 / reps as f64;
                }
                if check == "ok" && !outs[0].iter().zip(&outs[1]).all(|(a, b)| a.to_bits() == b.to_bits()) {
                    check = "DIFFERENT".into();
                } else if check == "ok" {
                    check = "identical".into();
                }
                let bytes: f64 = sets[0].iter().map(|d| (d.k as f64 / 16.0) * (d.n as f64 / 16.0) * d.words as f64 * 2.0).sum();
                // Hardware ceiling: contiguous reads of the same byte count, rotating over as many distinct slices as
                // the case has sets (same cache behaviour).
                let n16 = (bytes as usize).div_ceil(16);
                let ns = sets.len();
                let sbuf = s.alloc_zeros::<u8>(n16 * 16 * ns)?;
                let sbase = sbuf.device_ptr(&s).0;
                let t_stream = {
                    let n16u = n16 as u64;
                    let run = |sink: &mut CudaSlice<u32>, i: usize| -> Result<()> {
                        let p = sbase + (i % ns * n16 * 16) as u64;
                        let mut b = s.launch_builder(&stream_k);
                        b.arg(&p).arg(&n16u).arg(sink);
                        unsafe { b.launch(grid(82 * 8, 256, 0))? };
                        Ok(())
                    };
                    for i in 0..5 {
                        run(&mut sink, i)?;
                    }
                    let e0 = s.record_event(flags)?;
                    for i in 0..reps {
                        run(&mut sink, i)?;
                    }
                    let e1 = s.record_event(flags)?;
                    s.synchronize()?;
                    e0.elapsed_ms(&e1)? as f64 * 1e3 / reps as f64
                };
                let best = times[0].min(times[1]);
                println!("{:<74} {:>2} {:>8.1} {:>8.1} {:>8.1} {:>8.1} {:>8.1} {:>6.0} {:>5.0}% {:>5.0}% {:>5.0}%  {}",
                         name, t, times[0], times[1], times[2], times[3], t_stream, bytes / best / 1e3, 100.0 * times[2] / best,
                         100.0 * times[3] / best, 100.0 * t_stream / best, check);
            }
        }
        // Bracket variants (L-109): the load-only bracket split into its costs, and prefetch depth, on the same grid.
        let brs = ["gemv11", "gemv_ceil_load", "gemv_br_nox", "gemv_ceil_decode", "gemv_br_g14",
                   "gemv_br_g15", "gemv_br_g16r2", "gemv_br_g16r4", "gemv_br_g16r8"];
        let brf: Vec<CudaFunction> = brs.iter().map(|n| m.load_function(if *n == "gemv11" { "batch_gemv11" } else { n })).collect::<Result<_, _>>()?;
        println!("\nbracket variants, us (load = x + weights, nox = weights only, 8 = 8 tiles in flight per warp; g12pdN = gemv12 with N in flight)");
        println!("{:<72} T {:>3} {}", "case", "spl", brs.iter().map(|n| format!("{:>9}", n.trim_start_matches("gemv_").trim_start_matches("batch_").trim_start_matches("br_").trim_start_matches("ceil_"))).collect::<Vec<_>>().join(""));
        for (name, sets, k, n) in &cases {
          for t in [1usize, 3] {
            if *n > 100_000 && t > 1 {
                continue;
            }
            let count = sets[0].len();
            let dds: Vec<CudaSlice<u8>> = sets.iter().map(|ds| s.clone_htod(&desc_bytes(ds))).collect::<Result<_, _>>()?;
            let tiles_k = k / 16;
            let xh: Vec<u32> = (0..count * tiles_k * 8 * t).map(|i| 0x2c00_2c00u32 ^ ((i as u32).wrapping_mul(2654435761) & 0x03ff_03ff)).collect();
            let xb = s.clone_htod(&xh)?;
            let splits = std::env::var("BESPOKE_BENCH_SPLITS").ok().and_then(|v| v.parse::<i32>().ok()).unwrap_or(self.exl3_splits(count, *k, *n));
            let mut part = s.alloc_zeros::<f32>(count * t * splits as usize * n)?;
            let (ni, ph, ti) = (*n as i32, -1i32, t as i32);
            // Dynamic shared memory per variant: gemv14's x slab, gemv16's ring (4 warps x stages x nwords), else none.
            let maxw = sets.iter().flatten().map(|d| d.words as usize / 2).max().unwrap_or(0);
            let smem = |nm: &str| -> u32 {
                if nm.contains("_g14") {
                    (tiles_k.div_ceil(splits as usize) * 32 * t) as u32
                } else if let Some(r) = nm.strip_prefix("gemv_br_g16r") {
                    (4 * r.parse::<usize>().unwrap() * maxw * 4) as u32
                } else {
                    0
                }
            };
            let cfgs: Vec<LaunchConfig> = brs.iter().map(|nm| LaunchConfig { grid_dim: ((n / 16) as u32, count as u32, splits as u32), block_dim: (128, 1, 1), shared_mem_bytes: smem(nm) }).collect();
            let mut line = format!("{:<72} {} {:>3}", name, t, splits);
            let mut refo: Option<Vec<f32>> = None;
            let mut ident = String::new();
            let mut best = vec![f64::MAX; brf.len()];
            for (bi, f) in brf.iter().enumerate() {
                if bi == 0 || brs[bi].contains("_g1") {
                    // Bitwise identity with gemv11 on set 0, with the NaN negative control.
                    part = s.clone_htod(&vec![f32::from_bits(0xffff_ffff); count * t * splits as usize * n])?;
                    let mut b = s.launch_builder(f);
                    b.arg(&dds[0]).arg(&xb).arg(&mut part).arg(&ni).arg(&splits).arg(&ph).arg(&ti);
                    unsafe { b.launch(cfgs[bi])? };
                    let o = s.clone_dtoh(&part)?;
                    match &refo {
                        None => refo = Some(o),
                        Some(r) => {
                            if o.iter().any(|x| x.to_bits() == 0xffff_ffff) || !o.iter().zip(r).all(|(a, b)| a.to_bits() == b.to_bits()) {
                                ident += &format!(" {}:DIFF", brs[bi]);
                            }
                        }
                    }
                }
            }
            // Timing: three interleaved passes over all variants (the first variant of a row measured inflated when timed
            // once), best pass per variant.
            for _pass in 0..3 {
                for (bi, f) in brf.iter().enumerate() {
                    let mut run = |i: usize| -> Result<()> {
                        let mut b = s.launch_builder(f);
                        b.arg(&dds[i % dds.len()]).arg(&xb).arg(&mut part).arg(&ni).arg(&splits).arg(&ph).arg(&ti);
                        unsafe { b.launch(cfgs[bi])? };
                        Ok(())
                    };
                    for i in 0..5 {
                        run(i)?;
                    }
                    let e0 = s.record_event(flags)?;
                    for i in 0..reps {
                        run(i)?;
                    }
                    let e1 = s.record_event(flags)?;
                    s.synchronize()?;
                    best[bi] = best[bi].min(e0.elapsed_ms(&e1)? as f64 * 1e3 / reps as f64);
                }
            }
            for t in &best {
                line += &format!(" {:>8.1}", t);
            }
            println!("{line} {}", if ident.is_empty() { "identical" } else { &ident });
          }
        }
        // Layout / assignment probes (KERNEL-TUNING step 5): GB/s of reading the same trellis bytes four ways.
        println!("\nload-pattern probes (GB/s of trellis bytes; P0 today, P1 4 n-tiles per warp, P2 = P1 with 16-byte loads, P3 repacked [nt][kt] streams)");
        let pats: Vec<CudaFunction> = (0..4).map(|p| m.load_function(&format!("gemv_pat{p}"))).collect::<Result<_, _>>()?;
        for (name, sets, k, n) in &cases {
            let count = sets[0].len();
            let dds: Vec<CudaSlice<u8>> = sets.iter().map(|ds| s.clone_htod(&desc_bytes(ds))).collect::<Result<_, _>>()?;
            let bytes: f64 = sets[0].iter().map(|d| (d.k as f64 / 16.0) * (d.n as f64 / 16.0) * d.words as f64 * 2.0).sum();
            let mut line = format!("{:<74}", name);
            for (p, f) in pats.iter().enumerate() {
                let gx = if p == 1 || p == 2 { n / 64 } else { n / 16 };
                let cfg = LaunchConfig { grid_dim: (gx as u32, count as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
                let run = |i: usize, sink: &mut CudaSlice<u32>| -> Result<()> {
                    let mut b = s.launch_builder(f);
                    b.arg(&dds[i % dds.len()]).arg(sink);
                    unsafe { b.launch(cfg)? };
                    Ok(())
                };
                for i in 0..5 {
                    run(i, &mut sink)?;
                }
                let e0 = s.record_event(flags)?;
                for i in 0..reps {
                    run(i, &mut sink)?;
                }
                let e1 = s.record_event(flags)?;
                s.synchronize()?;
                let us = e0.elapsed_ms(&e1)? as f64 * 1e3 / reps as f64;
                line += &format!("  P{p} {:>4.0}", bytes / us / 1e3);
            }
            println!("{line}");
        }
        drop(keep);
        Ok(())
    }
}

/// WORKPLAN Phase G: GGUF weights (BESPOKE_GGUF) — linears, routed experts, embeddings.
impl<'a> Engine<'a> {
    /// Join the copy stream's outstanding staging copies (BESPOKE_GQ_MAPPED) into the main stream: before a captured
    /// graph ends, every forked stream must rejoin.
    pub(crate) fn join_copy(&self) -> Result<()> {
        if let Some(ev) = self.copy_tail.borrow_mut().take() {
            self.gpu.stream.wait(&ev)?;
        }
        Ok(())
    }

    /// The stream GGUF GEMV helpers launch on: the main stream, or a branch's while one is recorded (`st_over`).
    pub(crate) fn st(&self) -> Arc<cudarc::driver::CudaStream> {
        self.st_over.borrow().clone().unwrap_or_else(|| self.gpu.stream.clone())
    }

    /// y = W · x for `rows` rows of a GGUF linear (input permuted first when the tensor asks for it).
    /// One gq GEMV over `rows` quantized rows: the two-rows-per-lane-group kernels where they measured faster (cuda
    /// L-141: K >= 4,096 → 32 lanes; >= 3 rows and >= 4,096 outputs → 16 lanes, bit-identical), else gq_gemv.
    pub(crate) fn gq_gemv_launch(&self, t: &crate::gguf::GgTensor, f: &cudarc::driver::CudaFunction, xq: &CudaSlice<i32>,
                                 xd: &CudaSlice<f32>, y: &mut CudaSlice<f32>, rows: usize) -> Result<()> {
        let s_own = self.st();
        let s = &s_own;
        let k = self.gg_k.as_ref().unwrap();
        let (rb, ki, ni, ys, ti) = (t.row_bytes as i64, t.k as i32, t.n as i32, t.n as i64, rows as i32);
        let v2 = std::env::var("BESPOKE_GQ_GEMV2").as_deref() != Ok("0");
        let lanes = if t.k >= 4096 { 32 } else if rows >= 3 && t.n >= 4096 { 16 } else { 0 };
        if v2 && lanes > 0 && t.k % 32 == 0 {
            // R = 1 (twice the blocks, same arithmetic; cuda L-150) except 16 lanes at >= 5 rows on <= 10,240 outputs, where
            // R = 2's halved x traffic still wins. BESPOKE_GQ_GEMV2_R=2: always R = 2.
            let r1 = std::env::var("BESPOKE_GQ_GEMV2_R").as_deref() != Ok("2") && !(lanes == 16 && rows >= 5 && t.n <= 10240);
            if let Some(f2) = k.gq2.get(&(t.ty, if r1 { lanes + 100 } else { lanes })) {
                let per = 256 / lanes * if r1 { 1 } else { 2 };
                let mut b = s.launch_builder(f2);
                b.arg(&t.data).arg(&rb).arg(&ki).arg(&ni).arg(xq).arg(xd).arg(y).arg(&ys).arg(&ti);
                unsafe { b.launch(grid(t.n.div_ceil(per), 256, 0))? };
                return Ok(());
            }
        }
        let mut b = s.launch_builder(f);
        b.arg(&t.data).arg(&rb).arg(&ki).arg(&ni).arg(xq).arg(xd).arg(y).arg(&ys).arg(&ti);
        unsafe { b.launch(grid(t.n.div_ceil(crate::gguf::gq_rows_per_block(t.k)), 256, 0))? };
        Ok(())
    }

    /// A5.1: x [rows][k] → q8_1 blocks (36 bytes per 32 values) for mmvq_q6k.
    pub(crate) fn q81_quantize(&self, x: &CudaSlice<f32>, k: usize, rows: usize) -> Result<CudaSlice<u8>> {
        let s_own = self.st();
        let s = &s_own;
        let kk = self.gg_k.as_ref().unwrap();
        let n = rows * k;
        let mut q = tmp::<u8>(s, n / 32 * 36)?;
        let ni = n as i32;
        let mut b = s.launch_builder(&kk.q81_quant);
        b.arg(x).arg(&ni).arg(&mut q);
        unsafe { b.launch(grid(n.div_ceil(256), 256, 0))? };
        Ok(q)
    }

    /// A5.1: a Q6_K linear over 1..8 rows through mmvq_q6k (2 rows per block, 128 threads).
    pub(crate) fn mmvq_launch(&self, t: &crate::gguf::GgTensor, xq: &CudaSlice<u8>, y: &mut CudaSlice<f32>, rows: usize) -> Result<()> {
        let s_own = self.st();
        let s = &s_own;
        let kk = self.gg_k.as_ref().unwrap();
        let (rb, ys, ki, ni) = (t.row_bytes as i64, t.n as i64, t.k as i32, t.n as i32);
        let mut b = s.launch_builder(&kk.mmvq_q6k[rows - 1]);
        b.arg(&t.data).arg(&rb).arg(xq).arg(y).arg(&ys).arg(&ki).arg(&ni);
        // 4 warps as threadIdx.y (the kernel's tid = 32 y + x, cross-warp sums by y)
        unsafe { b.launch(cudarc::driver::LaunchConfig { grid_dim: (t.n.div_ceil(2) as u32, 1, 1), block_dim: (32, 4, 1), shared_mem_bytes: 0 })? };
        Ok(())
    }

    fn mmvq_ok(t: &crate::gguf::GgTensor) -> bool {
        crate::gguf::mmvq_on() && t.ty == bespoke_sdk_weights::gguf::GgmlType::Q6_K && t.in_perm.is_none() && t.k % 256 == 0
    }

    pub(crate) fn gg_apply(&self, t: &crate::gguf::GgTensor, x: &CudaSlice<f32>, rows: usize) -> Result<CudaSlice<f32>> {
        let s_own = self.st();
        let s = &s_own;
        let k = self.gg_k.as_ref().ok_or_else(|| anyhow!("GGUF kernels not loaded"))?;
        ensure!(rows >= 1 && rows <= 8, "GGUF GEMV: {rows} rows (1..8)");
        let mut xp_store = None;
        if let Some(p) = &t.in_perm {
            let mut xp = tmp::<f32>(s, rows * t.k)?;
            let (ni, ti) = (t.k as i32, rows as i32);
            let mut b = s.launch_builder(&k.perm);
            b.arg(x).arg(p).arg(&ni).arg(&ti).arg(&mut xp);
            unsafe { b.launch(cfg1(rows * t.k, 256))? };
            xp_store = Some(xp);
        }
        let xin = xp_store.as_ref().unwrap_or(x);
        let mut y = tmp::<f32>(s, rows * t.n)?;
        if Self::mmvq_ok(t) {
            let q = self.q81_quantize(xin, t.k, rows)?;
            self.mmvq_launch(t, &q, &mut y, rows)?;
            return Ok(y);
        }
        if crate::gguf::gq_on() && t.gq {
            if let Some(f) = k.gq.get(&t.ty) {
                let (xq, xd) = self.gq_quantize(xin, t.k, rows)?;
                self.gq_gemv_launch(t, f, &xq, &xd, &mut y, rows)?;
                return Ok(y);
            }
        }
        let (rb, ki, ni, xs, ys, ti) = (t.row_bytes as i64, t.k as i32, t.n as i32, t.k as i64, t.n as i64, rows as i32);
        let mut b = s.launch_builder(&k.gemv[&t.ty]);
        b.arg(&t.data).arg(&rb).arg(&ki).arg(&ni).arg(xin).arg(&xs).arg(&mut y).arg(&ys).arg(&ti);
        unsafe { b.launch(grid(t.n.div_ceil(8), 256, 0))? };
        Ok(y)
    }

    /// G.S: several linears on the same input (q / k / v / indexer, GDN qkv / z, shared gate / up): the int8 input is
    /// quantized once for every gq-eligible (non-MMVQ) GGUF linear among them; others go through MMVQ or lin / lin_rows.
    pub(crate) fn lins(&self, names: &[String], x: &CudaSlice<f32>, rows: usize) -> Result<Vec<CudaSlice<f32>>> {
        self.lins_with_q(names, x, rows, None)
    }

    /// As `lins`, optionally reusing a pre-quantized `(xq, xd, k)` pair (neon #5: avoids 48 duplicate `gq_quant`
    /// launches/round between routed and shared experts in `moe_gq`). Also skips `gq_quantize` for `mmvq_ok` tensors.
    pub(crate) fn lins_with_q(
        &self,
        names: &[String],
        x: &CudaSlice<f32>,
        rows: usize,
        pre_q: Option<(&CudaSlice<i32>, &CudaSlice<f32>, usize)>,
    ) -> Result<Vec<CudaSlice<f32>>> {
        let k = self.gg_k.as_ref();
        let gq_of = |n: &String| -> Option<&crate::gguf::GgTensor> {
            let t = self.gg_lin.get(n)?;
            (crate::gguf::gq_on() && t.gq && !Self::mmvq_ok(t) && t.in_perm.is_none() && k?.gq.contains_key(&t.ty)).then_some(t)
        };
        let shared_k = names.iter().filter_map(gq_of).map(|t| t.k).next();
        let owned_q = match shared_k {
            Some(kk) if names.iter().filter_map(gq_of).all(|t| t.k == kk) => {
                if pre_q.is_some_and(|(_, _, pk)| pk == kk) {
                    None
                } else {
                    Some(self.gq_quantize(x, kk, rows)?)
                }
            }
            _ => None,
        };
        let q: Option<(&CudaSlice<i32>, &CudaSlice<f32>)> = match (&owned_q, pre_q, shared_k) {
            (Some((xq, xd)), _, _) => Some((xq, xd)),
            (None, Some((xq, xd, pk)), Some(kk)) if pk == kk && names.iter().filter_map(gq_of).all(|t| t.k == kk) => Some((xq, xd)),
            _ => None,
        };
        let s_own = self.st();
        let s = &s_own;
        // A5.1: the q8_1 image of x once for every Q6_K linear among them (Strata's QDEDUP)
        let q81 = match names.iter().filter_map(|n| self.gg_lin.get(n)).find(|t| Self::mmvq_ok(t)) {
            Some(t) => Some((t.k, self.q81_quantize(x, t.k, rows)?)),
            None => None,
        };
        names
            .iter()
            .map(|n| {
                if let Some(t) = self.gg_lin.get(n) {
                    if Self::mmvq_ok(t) && q81.as_ref().is_some_and(|(kk, _)| *kk == t.k) {
                        let mut y = tmp::<f32>(s, rows * t.n)?;
                        self.mmvq_launch(t, &q81.as_ref().unwrap().1, &mut y, rows)?;
                        return Ok(y);
                    }
                }
                match (gq_of(n), q) {
                    (Some(t), Some((xq, xd))) => {
                        let mut y = tmp::<f32>(s, rows * t.n)?;
                        self.gq_gemv_launch(t, &k.unwrap().gq[&t.ty], xq, xd, &mut y, rows)?;
                        Ok(y)
                    }
                    _ => if rows == 1 { self.lin(n, x) } else { self.lin_rows(n, x, rows) },
                }
            })
            .collect()
    }

    /// G.S: `rows` rows of x [rows][k] → int8 (xq, packed 4 per int) + one f32 scale per 32 values (xd).
    pub(crate) fn gq_quantize(&self, x: &CudaSlice<f32>, k: usize, rows: usize) -> Result<(CudaSlice<i32>, CudaSlice<f32>)> {
        let s_own = self.st();
        let s = &s_own;
        let kk = self.gg_k.as_ref().unwrap();
        ensure!(k % 32 == 0, "gq_quantize: k = {k}");
        let mut xq = tmp::<i32>(s, rows * k / 4)?;
        let mut xd = tmp::<f32>(s, rows * k / 32)?;
        let (ki, ti) = (k as i32, rows as i32);
        let mut b = s.launch_builder(&kk.gq_quant);
        b.arg(x).arg(&ki).arg(&ti).arg(&mut xq).arg(&mut xd);
        unsafe { b.launch(grid((rows * k / 32).div_ceil(8), 256, 0))? };
        Ok((xq, xd))
    }

    /// The MoE block of GGUF layer `l` for one row: router → top-k → expert gate/up and down GEMVs (each expert read
    /// from its cache slot or the pinned store) → shared expert → weighted combine (`moe_combine`).
    pub(crate) fn moe_gg(&mut self, l: usize, x: &CudaSlice<f32>) -> Result<CudaSlice<f32>> {
        if crate::gguf::gq_on() && self.gg_k.as_ref().unwrap().gq_gu.contains_key(&(self.store.gg_layers[l].unwrap().ty_gu, 1))
            && self.gg_k.as_ref().unwrap().gq_dn.contains_key(&(self.store.gg_layers[l].unwrap().ty_dn, 1))
        {
            return self.moe_gq(l, x, 1);
        }
        ensure!(self.gg_dn[l].is_none(), "layer {l}: static downs need the gq kernels");
        use cudarc::driver::DevicePtr;
        let c = self.cfg.clone();
        let p = format!("{}.mlp", layer_name(&c, l));
        let s = self.gpu.stream.clone();
        let nr = c.num_experts_per_tok;
        let (h, inter) = (c.hidden_size, c.moe_intermediate_size);
        let gl = self.store.gg_layers[l].ok_or_else(|| anyhow!("layer {l}: no GGUF experts"))?;
        let logits = self.gemv(&format!("{p}.gate.weight"), x)?;
        let (n, kk) = (c.num_experts as i32, nr as i32);
        {
            let mut idx = self.route_idx.slice_mut(l * nr..(l + 1) * nr);
            let mut wts = self.route_w.slice_mut(l * nr..(l + 1) * nr);
            let rw = route_warp_on(n, kk);
            let rows_rw = 1 as i32;
            let mut b = s.launch_builder(if rw { &self.k.route_warp } else { &self.k.route });
            b.arg(&logits).arg(&n).arg(&kk).arg(&mut idx).arg(&mut wts).arg(&0i32);
            if rw {
                b.arg(&rows_rw);
            }
            unsafe { b.launch(if rw { grid((1 as usize).div_ceil(8), 256, 0) } else { grid(1, 512, 0) })? };
        }
        // Nothing is staged on this path: records -1 (the cache admits by host-to-device copies).
        {
            let ptr = self.stage_rec.slice(l * nr..(l + 1) * nr).device_ptr(&s).0;
            let r = unsafe { cudarc::driver::sys::cuMemsetD32Async(ptr, 0xFFFF_FFFF, nr, s.cu_stream()) };
            ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "stage_rec reset: {r:?}");
        }
        self.mark("moe_route")?;
        let k = self.gg_k.as_ref().unwrap();
        let range = self.gg_range.as_ref().unwrap();
        let mut hbuf = tmp::<f32>(&s, nr * inter)?;
        let mut yd = tmp::<f32>(&s, (nr + 1) * h)?;
        let (li, nexp, nri, hi, ii) = (l as i32, c.num_experts as i32, nr as i32, h as i32, inter as i32);
        let store = self.store.dev;
        {
            let idx = self.route_idx.slice(l * nr..(l + 1) * nr);
            let (gb, rb, xs) = (gl.gate_bytes as i64, gl.gu_row_bytes as i64, 0i64);
            let mut b = s.launch_builder(&k.gu[&gl.ty_gu]);
            b.arg(x).arg(&xs).arg(&idx).arg(&self.resid_dev).arg(&self.cache.slot_tab).arg(&store).arg(range).arg(&li).arg(&nexp)
                .arg(&nri).arg(&gb).arg(&rb).arg(&hi).arg(&ii).arg(&mut hbuf);
            let cfg = LaunchConfig { grid_dim: (inter.div_ceil(8) as u32, nr as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            unsafe { b.launch(cfg)? };
        }
        {
            let idx = self.route_idx.slice(l * nr..(l + 1) * nr);
            let (doff, rb) = ((2 * gl.gate_bytes) as i64, gl.dn_row_bytes as i64);
            let mut ydv = yd.slice_mut(0..nr * h);
            let mut b = s.launch_builder(&k.dn[&gl.ty_dn]);
            b.arg(&hbuf).arg(&idx).arg(&self.resid_dev).arg(&self.cache.slot_tab).arg(&store).arg(range).arg(&li).arg(&nexp)
                .arg(&doff).arg(&rb).arg(&ii).arg(&hi).arg(&mut ydv);
            let cfg = LaunchConfig { grid_dim: (h.div_ceil(8) as u32, nr as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            unsafe { b.launch(cfg)? };
        }
        self.mark("moe_experts")?;
        // Shared expert (dense GGUF linears), into row nr of yd.
        let sh = format!("{p}.shared_expert");
        let (g1, u1) = (self.lin(&format!("{sh}.gate_proj"), x)?, self.lin(&format!("{sh}.up_proj"), x)?);
        let mut act = tmp::<f32>(&s, g1.len())?;
        {
            let ni = g1.len() as i32;
            let k = self.gg_k.as_ref().unwrap();
            let mut b = s.launch_builder(&k.swiglu);
            b.arg(&g1).arg(&u1).arg(&ni).arg(&mut act);
            unsafe { b.launch(cfg1(g1.len(), 256))? };
        }
        let d1 = self.lin(&format!("{sh}.down_proj"), &act)?;
        s.memcpy_dtod(&d1, &mut yd.slice_mut(nr * h..(nr + 1) * h))?;
        let g = self.gemv(&format!("{p}.shared_expert_gate.weight"), x)?;
        let mut out = tmp::<f32>(&s, h)?;
        {
            let wts = self.route_w.slice(l * nr..(l + 1) * nr);
            let mut b = s.launch_builder(&self.k.moe_combine);
            b.arg(&yd).arg(&wts).arg(&g).arg(&mut out).arg(&nri).arg(&hi);
            unsafe { b.launch(cfg1(h, 256))? };
        }
        self.mark("moe")?;
        Ok(out)
    }

    /// The MoE block of GGUF layer `l` for t <= 8 rows (verify): every row's routing into route_all (records −1:
    /// nothing staged), the last row's into route_idx / stage_rec, then the expert kernels over t · nr (row, rank)
    /// pairs, the shared expert over the t rows and a per-row combine.
    pub(crate) fn moe_gg_rows(&mut self, l: usize, x: &CudaSlice<f32>, t: usize) -> Result<CudaSlice<f32>> {
        use cudarc::driver::DevicePtr;
        if t == 1 {
            return self.moe_gg(l, x);
        }
        ensure!(t <= 8, "moe_gg_rows: {t} rows");
        if crate::gguf::gq_on() && self.gg_k.as_ref().unwrap().gq_gu.contains_key(&(self.store.gg_layers[l].unwrap().ty_gu, 1))
            && self.gg_k.as_ref().unwrap().gq_dn.contains_key(&(self.store.gg_layers[l].unwrap().ty_dn, 1))
        {
            return self.moe_gq(l, x, t);
        }
        ensure!(self.gg_dn[l].is_none(), "layer {l}: static downs need the gq kernels");
        let c = self.cfg.clone();
        let p = format!("{}.mlp", layer_name(&c, l));
        let s = self.gpu.stream.clone();
        let nr = c.num_experts_per_tok;
        let (h, inter) = (c.hidden_size, c.moe_intermediate_size);
        let gl = self.store.gg_layers[l].ok_or_else(|| anyhow!("layer {l}: no GGUF experts"))?;
        let logits = self.gemv_t(&format!("{p}.gate.weight"), x, t)?;
        let (n, kk) = (c.num_experts as i32, nr as i32);
        let base = l * 8 * nr;
        {
            let mut idx = self.route_all.slice_mut(base..base + t * nr);
            let mut wts = tmp::<f32>(&s, t * nr)?;
            let rw = route_warp_on(n, kk);
            let rows_rw = t as i32;
            let mut b = s.launch_builder(if rw { &self.k.route_warp } else { &self.k.route });
            b.arg(&logits).arg(&n).arg(&kk).arg(&mut idx).arg(&mut wts).arg(&0i32);
            if rw {
                b.arg(&rows_rw);
            }
            unsafe { b.launch(if rw { grid((t as usize).div_ceil(8), 256, 0) } else { grid(t, 512, 0) })? };
            self.gg_wts = Some(wts);
        }
        for (buf, off, len) in [(self.rec_all.slice(base..base + t * nr).device_ptr(&s).0, 0, t * nr),
                                (self.stage_rec.slice(l * nr..(l + 1) * nr).device_ptr(&s).0, 0, nr)] {
            let r = unsafe { cudarc::driver::sys::cuMemsetD32Async(buf + off, 0xFFFF_FFFF, len, s.cu_stream()) };
            ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "record reset: {r:?}");
        }
        {
            let (src, mut dst) = (self.route_all.slice(base + (t - 1) * nr..base + t * nr), self.route_idx.slice_mut(l * nr..(l + 1) * nr));
            s.memcpy_dtod(&src, &mut dst)?;
        }
        self.mark("moe_route")?;
        let wts = self.gg_wts.take().unwrap();
        let k = self.gg_k.as_ref().unwrap();
        let range = self.gg_range.as_ref().unwrap();
        let mut hbuf = tmp::<f32>(&s, t * nr * inter)?;
        let mut yd = tmp::<f32>(&s, t * nr * h)?;
        let (li, nexp, nri, hi, ii, ti) = (l as i32, c.num_experts as i32, nr as i32, h as i32, inter as i32, t as i32);
        let store = self.store.dev;
        {
            let idx = self.route_all.slice(base..base + t * nr);
            let (gb, rb, xs) = (gl.gate_bytes as i64, gl.gu_row_bytes as i64, h as i64);
            let mut b = s.launch_builder(&k.gu[&gl.ty_gu]);
            b.arg(x).arg(&xs).arg(&idx).arg(&self.resid_dev).arg(&self.cache.slot_tab).arg(&store).arg(range).arg(&li).arg(&nexp)
                .arg(&nri).arg(&gb).arg(&rb).arg(&hi).arg(&ii).arg(&mut hbuf);
            let cfg = LaunchConfig { grid_dim: (inter.div_ceil(8) as u32, (t * nr) as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            unsafe { b.launch(cfg)? };
        }
        {
            let idx = self.route_all.slice(base..base + t * nr);
            let (doff, rb) = ((2 * gl.gate_bytes) as i64, gl.dn_row_bytes as i64);
            let mut b = s.launch_builder(&k.dn[&gl.ty_dn]);
            b.arg(&hbuf).arg(&idx).arg(&self.resid_dev).arg(&self.cache.slot_tab).arg(&store).arg(range).arg(&li).arg(&nexp)
                .arg(&doff).arg(&rb).arg(&ii).arg(&hi).arg(&mut yd);
            let cfg = LaunchConfig { grid_dim: (h.div_ceil(8) as u32, (t * nr) as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            unsafe { b.launch(cfg)? };
        }
        self.mark("moe_experts")?;
        let sh = format!("{p}.shared_expert");
        let (g1, u1) = (self.lin_rows(&format!("{sh}.gate_proj"), x, t)?, self.lin_rows(&format!("{sh}.up_proj"), x, t)?);
        let mut act = tmp::<f32>(&s, g1.len())?;
        {
            let ni = g1.len() as i32;
            let k = self.gg_k.as_ref().unwrap();
            let mut b = s.launch_builder(&k.swiglu);
            b.arg(&g1).arg(&u1).arg(&ni).arg(&mut act);
            unsafe { b.launch(cfg1(g1.len(), 256))? };
        }
        let d1 = self.lin_rows(&format!("{sh}.down_proj"), &act, t)?;
        let sg = self.gemv_t(&format!("{p}.shared_expert_gate.weight"), x, t)?;
        let mut out = tmp::<f32>(&s, t * h)?;
        {
            let (one, zero) = (1i32, 0i32);
            let k = self.gg_k.as_ref().unwrap();
            let mut b = s.launch_builder(&k.combine_rows);
            b.arg(&yd).arg(&wts).arg(&sg).arg(&d1).arg(&nri).arg(&hi).arg(&ti).arg(&mut out).arg(&one).arg(&zero);
            unsafe { b.launch(cfg1(t * h, 256))? };
        }
        self.mark("moe")?;
        Ok(out)
    }

    /// G.S: the MoE block of a GGUF layer for t <= 8 rows, Strata's structure: route → unique experts (each computed
    /// once for all its rows) → plan (cache slot / staging slot + records for relabel admission / zero-copy when the
    /// staging set is full) → moe_stage copies → int8-activation gate/up and down GEMVs → shared expert → combine.
    pub(crate) fn moe_gq(&mut self, l: usize, x: &CudaSlice<f32>, t: usize) -> Result<CudaSlice<f32>> {
        use cudarc::driver::DevicePtr;
        let c = self.cfg.clone();
        let p = format!("{}.mlp", layer_name(&c, l));
        let s = self.gpu.stream.clone();
        let nr = c.num_experts_per_tok;
        let nq = t * nr;
        let (h, inter) = (c.hidden_size, c.moe_intermediate_size);
        let gl = self.store.gg_layers[l].unwrap();
        lts_mark(&mut self.layer_ts, &self.k, &self.stage_ctr, &s, l, 0)?;
        self.mts("M pre")?;
        // cuda L-185 (WORKPLAN P4): the CPU tier's input rows go to the mapped host block on a side stream beside the
        // router GEMV; the fused head then only rings the doorbell. Opt-in (BESPOKE_X_SIDE=1 / feature xside): in-run
        // neutral to 1-3 % slower at 32k (cuda L-185).
        let x_side = {
            let (n0, k0) = (c.num_experts as i32, nr as i32);
            route_warp_on(n0, k0) && t <= 8 && std::env::var("BESPOKE_GQ_UPLAN2").as_deref() != Ok("0")
                && std::env::var("BESPOKE_ROUTE_CHECK").as_deref() != Ok("1") && std::env::var("BESPOKE_ROUTE_PLAN").as_deref() != Ok("0")
                && !bespoke_cpu::ab_feature("rpsplit")
                && crate::gg_cpu::cpu_early() && matches!(&self.gg_cpu, Some(g) if g.layer_ok[l])
                && (std::env::var("BESPOKE_X_SIDE").as_deref() == Ok("1") || bespoke_cpu::ab_feature("xside"))
        };
        let x_ev = if x_side {
            let ms = self.mix_stream.clone();
            let ev = s.record_event(None)?;
            ms.wait(&ev)?;
            let g = self.gg_cpu.as_ref().unwrap();
            let n4 = (t * h / 4) as i32;
            let mut b = ms.launch_builder(&self.gg_k.as_ref().unwrap().x_to_host);
            b.arg(x).arg(&n4).arg(&g.host_dev);
            unsafe { b.launch(grid((t * h / 4).div_ceil(256).min(40), 256, 0))? };
            Some(ms.record_event(None)?)
        } else {
            None
        };
        let sgn = format!("{p}.gate_sg.weight");
        let merged_sg = self.dense.contains_key(&sgn) && std::env::var("BESPOKE_GQ_GATE_SG").as_deref() != Ok("0");
        let logits = if merged_sg { self.gemv_t(&sgn, x, t)? } else { self.gemv_t(&format!("{p}.gate.weight"), x, t)? };
        let ld_sg: i32 = if merged_sg { c.num_experts as i32 + 1 } else { 0 };
        self.mts("R gemv")?;
        if !merged_sg {
            router_dump(&s, l, x, &logits, t)?;
        }
        let (n, kk) = (c.num_experts as i32, nr as i32);
        let base = l * 8 * nr;
        let mut wts = tmp::<f32>(&s, nq)?;
        // cuda L-182: route → last-row record → doorbell → plan → last-row record in one launch (gq_route_plan, bit-identical);
        // BESPOKE_ROUTE_PLAN=0 or BESPOKE_AB_FEATURE=rpsplit (arm 1): the five separate nodes
        let fused_rp = route_warp_on(n, kk) && t <= 8 && std::env::var("BESPOKE_GQ_UPLAN2").as_deref() != Ok("0")
            && std::env::var("BESPOKE_ROUTE_CHECK").as_deref() != Ok("1") && std::env::var("BESPOKE_ROUTE_PLAN").as_deref() != Ok("0")
            && !bespoke_cpu::ab_feature("rpsplit");
        if !fused_rp {
            let mut idx = self.route_all.slice_mut(base..base + nq);
            let rw = route_warp_on(n, kk);
            let rows_rw = t as i32;
            let mut b = s.launch_builder(if rw { &self.k.route_warp } else { &self.k.route });
            b.arg(&logits).arg(&n).arg(&kk).arg(&mut idx).arg(&mut wts).arg(&ld_sg);
            if rw {
                b.arg(&rows_rw);
            }
            unsafe { b.launch(if rw { grid((t as usize).div_ceil(8), 256, 0) } else { grid(t, 512, 0) })? };
            // BESPOKE_ROUTE_CHECK=1 (debug, no graphs: BESPOKE_GRAPH=0): route_topk2 on the same logits, outputs compared
            if rw && std::env::var("BESPOKE_ROUTE_CHECK").as_deref() == Ok("1") {
                let mut i2 = tmp::<i32>(&s, nq)?;
                let mut w2 = tmp::<f32>(&s, nq)?;
                let mut b = s.launch_builder(&self.k.route);
                b.arg(&logits).arg(&n).arg(&kk).arg(&mut i2).arg(&mut w2).arg(&ld_sg);
                unsafe { b.launch(grid(t, 512, 0))? };
                let (a, bb) = (s.clone_dtoh(&idx)?, s.clone_dtoh(&i2)?);
                let (wa, wb) = (s.clone_dtoh(&wts)?, s.clone_dtoh(&w2)?);
                let bad = a.iter().zip(&bb).filter(|(x, y)| x != y).count() + wa.iter().zip(&wb).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
                static N: AtomicU64 = AtomicU64::new(0);
                static B: AtomicU64 = AtomicU64::new(0);
                B.fetch_add(bad as u64, Relaxed);
                if N.fetch_add(1, Relaxed) % 2048 == 2047 {
                    eprintln!("[route check] 2048 layer calls: {} differing ids / weights", B.swap(0, Relaxed));
                }
            }
        }
        // The last row's routing / staging record into route_idx / stage_rec: only read by single-row steps' cache update
        // and debug consumers (verify rounds read route_all / rec_all, rec_direct). BESPOKE_MOE_LASTROW=0 skips the two
        // graph memcpy nodes in verify rounds: served A/B ×3 2026-11-17 dec8k 10.83 vs 10.81, dec32k 11.96 vs 11.66 ms/token
        // (no gain; kept as the default).
        let last_row = t == 1 || !self.rec_direct() || std::env::var("BESPOKE_MOE_LASTROW").as_deref() != Ok("0");
        if last_row && !fused_rp {
            let (src, mut dst) = (self.route_all.slice(base + (t - 1) * nr..base + t * nr), self.route_idx.slice_mut(l * nr..(l + 1) * nr));
            s.memcpy_dtod(&src, &mut dst)?;
        }
        self.mark("moe_route")?;
        self.mts("R topk")?;
        let early = crate::gg_cpu::cpu_early() && matches!(&self.gg_cpu, Some(c) if c.layer_ok[l]);
        let c_ne = c.num_experts;
        if early && !fused_rp {
            let c = self.gg_cpu.as_ref().unwrap();
            let k = self.gg_k.as_ref().unwrap();
            let (ti, hi2, li2, nqi2, ne2) = (t as i32, h as i32, l as i32, nq as i32, c_ne as i32);
            let idx = self.route_all.slice(base..base + nq);
            let mut b = s.launch_builder(&k.cpu_doorbell);
            b.arg(&idx).arg(&nqi2).arg(x).arg(&ti).arg(&hi2).arg(&li2).arg(&self.resid_dev).arg(&ne2).arg(&c.host_dev).arg(&c.seq);
            unsafe { b.launch(grid(1, 256, 0))? };
        }
        self.mts("R bell")?;
        let k = self.gg_k.as_ref().unwrap();
        let mut ue = tmp::<i32>(&s, nq)?;
        let mut uq = tmp::<i32>(&s, nq * 8)?;
        let mut un = tmp::<i32>(&s, nq)?;
        let ucount = tmp::<i32>(&s, 1)?;
        let nqi = nq as i32;
        let mut addr = tmp::<u64>(&s, nq)?;
        let mut rec_u = tmp::<i32>(&s, nq)?;
        let cpu_cap: i32 = match &self.gg_cpu {
            Some(c) if c.layer_ok[l] => crate::gg_cpu::cpu_cap(),
            _ => 0,
        };
        let store = self.store.dev;
        let (li, nexp, nst) = (l as i32, c.num_experts as i32, self.n_stage as i32);
        // WORKPLAN A-S (BESPOKE_MOE_PIPE=strata): Strata's split in the planner (pcie_num >= 0), the full-width fetch on the
        // main stream after the resident experts, the shared expert on its own stream joined before the combine
        // (BESPOKE_MOE_SERIAL=1: in line, as Strata's STRATA_VERIFY_PROFILE runs it, for stage-by-stage comparison)
        let pn: i32 = crate::gg_cpu::pcie_num().unwrap_or(-1);
        // the planners' split: the pipeline's, or BESPOKE_PCIE_SPLIT on our pipeline (cuda L-221)
        let psplit: i32 = crate::gg_cpu::split_num_arm().unwrap_or(-1);
        let (abp, pnb): (u64, i32) = match (crate::gg_cpu::pcie_num_b(), self.gg_cpu.as_ref()) {
            (Some(b), Some(g)) => (g.ab_dev, b),
            _ => (0, psplit),
        };
        // SD1: the pipe follows the arm's planner (captured per arm: verify / draft graphs are keyed by the arm)
        let strata = if abp != 0 && bespoke_cpu::ab_arm() == 1 { pnb >= 0 } else { pn >= 0 };
        // SD1 (Strata's kPcieGroupRows = 4): the staged experts' kernels as this many block rows striding over them
        // (BESPOKE_PCIE_GROUP_ROWS; default 0 = one row per unique expert: the striding build broke spec = plain on dbench,
        // 31/384, cause open)
        let pg_rows: usize = std::env::var("BESPOKE_PCIE_GROUP_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        if fused_rp {
            let (host, seq): (u64, u64) = match (&self.gg_cpu, early) {
                (Some(c), true) => (c.host_dev, c.seq.device_ptr(&s).0),
                _ => (0, 0),
            };
            let last_idx: u64 = if last_row { self.route_idx.device_ptr(&s).0 + (l * nr * 4) as u64 } else { 0 };
            let last_rec: u64 = if last_row { self.stage_rec.device_ptr(&s).0 + (l * nr * 4) as u64 } else { 0 };
            let (ti, hi2, li) = (t as i32, h as i32, l as i32);
            let xp: u64 = if let Some(ev) = x_ev.as_ref() {
                s.wait(ev)?;
                0
            } else {
                x.device_ptr(&s).0
            };
            let mut idx = self.route_all.slice_mut(base..base + nq);
            let mut rec = self.rec_all.slice_mut(base..base + nq);
            let range = self.gg_range.as_ref().unwrap();
            let mut b = s.launch_builder(&k.route_plan);
            b.arg(&logits).arg(&n).arg(&kk).arg(&mut idx).arg(&mut wts).arg(&ld_sg).arg(&ti).arg(&last_idx)
                .arg(&xp).arg(&hi2).arg(&li).arg(&self.resid_dev).arg(&host).arg(&seq)
                .arg(&self.cache.slot_tab).arg(&self.stage_tab_dev).arg(&mut self.stage_ctr).arg(&nst).arg(&store).arg(range).arg(&nexp)
                .arg(&mut ue).arg(&mut uq).arg(&mut un).arg(&mut addr).arg(&mut rec_u).arg(&mut rec)
                .arg(&cpu_cap).arg(&psplit).arg(&abp).arg(&pnb).arg(&last_rec);
            unsafe { b.launch(grid(1, 256, 0))? };
        } else {
            let idx = self.route_all.slice(base..base + nq);
            let mut rec = self.rec_all.slice_mut(base..base + nq);
            let range = self.gg_range.as_ref().unwrap();
            let mut b = s.launch_builder(&k.gq_uplan);
            b.arg(&idx).arg(&nqi).arg(&self.resid_dev).arg(&self.cache.slot_tab).arg(&self.stage_tab_dev).arg(&mut self.stage_ctr)
                .arg(&nst).arg(&store).arg(range).arg(&li).arg(&nexp).arg(&mut ue).arg(&mut uq).arg(&mut un).arg(&mut addr)
                .arg(&mut rec_u).arg(&mut rec).arg(&cpu_cap).arg(&psplit).arg(&abp).arg(&pnb);
            unsafe { b.launch(grid(1, 128, 0))? };
        }
        self.mts("R plan")?;
        if last_row && !fused_rp {
            let (src, mut dst) = (self.rec_all.slice(base + (t - 1) * nr..base + t * nr), self.stage_rec.slice_mut(l * nr..(l + 1) * nr));
            s.memcpy_dtod(&src, &mut dst)?;
        }
        // CPU tier: post this layer's rows and CPU jobs now, so the host works while the GPU stages and computes (doorbell
        // posts went out before the plan).
        if cpu_cap > 0 && !early {
            let c = self.gg_cpu.as_ref().unwrap();
            let k = self.gg_k.as_ref().unwrap();
            let (ti, hi2) = (t as i32, h as i32);
            let mut b = s.launch_builder(&k.cpu_post);
            b.arg(&ue).arg(&uq).arg(&un).arg(&rec_u).arg(&nqi).arg(x).arg(&ti).arg(&hi2).arg(&li).arg(&nexp).arg(&c.host_dev).arg(&c.seq);
            unsafe { b.launch(grid(1, 256, 0))? };
        }
        lts_mark(&mut self.layer_ts, &self.k, &self.stage_ctr, &s, l, 1)?;
        if bespoke_cpu::ab_feature("spinctl") {
            // A/B harness positive control: 20 µs on the main stream per MoE layer (arm 1 only)
            let ns: u64 = std::env::var("BESPOKE_SPINCTL_NS").ok().and_then(|v| v.parse().ok()).unwrap_or(20_000);
            let mut b = s.launch_builder(&self.k.ab_spin);
            b.arg(&ns);
            unsafe { b.launch(grid(1, 1, 0))? };
        }
        // Misses copied on the copy stream (EXL3 path's overlap): phase 0 (experts not being staged) and the shared
        // expert run meanwhile on the main stream; phase 1 after the copy. BESPOKE_GQ_OVERLAP=0: copy on the main stream.
        let overlap = std::env::var("BESPOKE_GQ_OVERLAP").as_deref() != Ok("0");
        // BESPOKE_GQ_NOSTAGE=1: timing experiment only — misses are not copied (their experts compute on stale bytes).
        // BESPOKE_AB_FEATURE=nostage: the same in arm 1 (the miss copies' share of the round, in-run)
        let nostage_x = std::env::var("BESPOKE_GQ_NOSTAGE").as_deref() == Ok("1") || bespoke_cpu::ab_feature("nostage");
        // BESPOKE_GQ_SPLIT_STAGE=0: one copy per staged expert (the gate / up event is then the full copy's)
        let split_stage = overlap && std::env::var("BESPOKE_GQ_SPLIT_STAGE").as_deref() != Ok("0");
        let mut gu_copied: Option<cudarc::driver::CudaEvent> = None;
        // Copy-engine staging (BESPOKE_STAGE_DMA=1, the EXL3 path's dma_pump, Strata's DMA share): the layer's staged
        // experts are posted to the pump thread, which copies them with cuMemcpyHtoDAsync (no SMs, ~23 GB/s); phase 1
        // waits for its landed counter. The zero-copy stage kernel ran ~6 GB/s and its wait sat on the critical path of
        // half the layers (S5 trace: 392 vs 158 us from routing to the CPU gather).
        // BESPOKE_STAGE_DMA_AB=1 (with BESPOKE_STAGE_DMA=1): copy-engine staging in A/B arm 1 only (feature `dma`)
        let dma_on = self.dma.is_some() && !nostage_x
            && (std::env::var("BESPOKE_STAGE_DMA_AB").as_deref() != Ok("1") || bespoke_cpu::ab_feature("dma"));
        // BESPOKE_GQ_STAGE_AT: when the split stage copy starts — 0 right after the plan (beside the resident experts and
        // the shared expert), 1 after the resident experts (beside the shared expert), 2 after the shared expert (Strata's
        // order: its PCIe share is fetched after the VRAM hits). Stamps: resident experts cost 44-55 % more per expert in
        // layers with a stage copy beside them (cuda L-169).
        let stage_at: u8 = std::env::var("BESPOKE_GQ_STAGE_AT").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        // BESPOKE_AB_FEATURE=stage0: Strata's split, but the copy starts after the plan on the copy stream (beside the
        // resident experts) instead of after them on the main stream
        let defer = (strata || stage_at > 0) && split_stage && !dma_on && !nostage_x && !bespoke_cpu::ab_feature("stage0");
        let stage_now = |this: &Self| -> Result<(cudarc::driver::CudaEvent, cudarc::driver::CudaEvent)> {
            let ev = s.record_event(None)?;
            this.copy.wait(&ev)?;
            let cs = this.copy.clone();
            let sb: u32 = std::env::var("BESPOKE_STAGE_BLOCKS").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
            let k = this.gg_k.as_ref().unwrap();
            let st = this.store.dev;
            let (lo, mid, hi) = (0u64, (2 * gl.gate_bytes) as u64, u64::MAX);
            let mut gu = None;
            for (a, bnd) in [(lo, mid), (mid, hi)] {
                let mut b = cs.launch_builder(&k.stage_part);
                b.arg(&ue).arg(&rec_u).arg(&this.range_dev).arg(&this.range_len_dev).arg(&st).arg(&this.stage_tab_dev).arg(&li).arg(&nexp)
                    .arg(&a).arg(&bnd);
                unsafe { b.launch(LaunchConfig { grid_dim: (sb, nq as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })? };
                if a == 0 {
                    gu = Some(cs.record_event(None)?);
                }
            }
            Ok((gu.unwrap(), cs.record_event(None)?))
        };
        if defer {
            // the copy is launched later (stage_now below)
        } else if dma_on {
            let dp = self.dma.as_mut().unwrap();
            let ring = dp.ring_dev;
            let mut b = s.launch_builder(&self.k.dma_post_rows);
            b.arg(&ue).arg(&rec_u).arg(&nqi).arg(&li).arg(&nexp).arg(&ring).arg(&mut dp.ctr).arg(&mut dp.cur);
            unsafe { b.launch(grid(1, 32, 0))? };
        } else if !nostage_x {
            let slot_bytes = self.cache.slot_bytes as u64;
            let cs = if overlap {
                let ev = s.record_event(None)?;
                self.copy.wait(&ev)?;
                self.copy.clone()
            } else {
                s.clone()
            };
            // BESPOKE_STAGE_BLOCKS: blocks per staged expert (default 4: PCIe stays saturated and the concurrent expert
            // kernels keep their SMs; 16 cost 4-5 % served, cuda L-134).
            let sb: u32 = std::env::var("BESPOKE_STAGE_BLOCKS").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
            if split_stage {
                // gate + up bytes first (their own event), then the down rows (cuda L-141)
                let k = self.gg_k.as_ref().unwrap();
                let st = self.store.dev;
                let (lo, mid, hi) = (0u64, (2 * gl.gate_bytes) as u64, u64::MAX);
                for (a, bnd) in [(lo, mid), (mid, hi)] {
                    let mut b = cs.launch_builder(&k.stage_part);
                    b.arg(&ue).arg(&rec_u).arg(&self.range_dev).arg(&self.range_len_dev).arg(&st).arg(&self.stage_tab_dev).arg(&li).arg(&nexp)
                        .arg(&a).arg(&bnd);
                    unsafe { b.launch(LaunchConfig { grid_dim: (sb, nq as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })? };
                    if a == 0 {
                        gu_copied = Some(cs.record_event(None)?);
                    }
                }
            } else {
                let mut b = cs.launch_builder(&self.k.moe_stage);
                b.arg(&ue).arg(&rec_u).arg(&self.range_dev).arg(&self.range_len_dev).arg(&store).arg(&self.stage_tab_dev).arg(&slot_bytes)
                    .arg(&li).arg(&nexp);
                unsafe { b.launch(LaunchConfig { grid_dim: (sb, nq as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })? };
            }
        }
        let nostage = nostage_x;
        let copied = if overlap && !nostage && !dma_on && !defer { Some(self.copy.record_event(None)?) } else { None };
        // BESPOKE_GQ_MAPPED=1 (Strata's mapped PCIe share): phase 1 reads the staged experts from the mapped store, so it
        // does not wait for the copy; the copy still lands in the staging slots for admission (the graph completes —
        // copy stream included — before the cache update admits them).
        // REJECTED 2026-11-16 (KB parity-hunting): served dec8k 13.8 vs 11.4-12.0 ms, dec32k 14.8-15.2 vs 11.7-12.8 — the
        // expert kernels' small loads over PCIe are far slower than copying first; without the CPU tier it faulted
        // (illegal address). Disabled; the code stays for the record.
        let mapped = false && std::env::var("BESPOKE_GQ_MAPPED").as_deref() == Ok("1") && !dma_on && copied.is_some();
        if mapped {
            let k = self.gg_k.as_ref().unwrap();
            let st = self.store.dev;
            let mut b = s.launch_builder(&k.addr_mapped);
            b.arg(&ue).arg(&rec_u).arg(&mut addr).arg(&self.range_dev).arg(&st).arg(&li).arg(&nexp).arg(&nqi);
            unsafe { b.launch(grid(nq.div_ceil(128), 128, 0))? };
        }
        if mapped {
            *self.copy_tail.borrow_mut() = Some(self.copy.record_event(None)?);
        }
        let mut copied = if mapped { None } else { copied };
        let mut gu_copied = if mapped { None } else { gu_copied };
        self.mark("moe_stage")?;
        let (xq, xd) = self.gq_quantize(x, h, t)?;
        // G.S1: an oversized layer's downs are static in VRAM: per unique expert, its down address there.
        let dn_addr = match &self.gg_dn[l] {
            Some(d) => {
                let mut da = tmp::<u64>(&s, nq)?;
                let (base, db) = (d.device_ptr(&s).0, (gl.dn_row_bytes * h) as i64);
                let k = self.gg_k.as_ref().unwrap();
                let mut b = s.launch_builder(&k.gq_dn_static);
                b.arg(&ue).arg(&addr).arg(&nqi).arg(&base).arg(&db).arg(&mut da);
                unsafe { b.launch(grid(1, 128, 0))? };
                Some(da)
            }
            None => None,
        };
        let mut hbuf = tmp::<f32>(&s, nq * inter)?;
        let (nri, hi, ii) = (nr as i32, h as i32, inter as i32);
        // Fused gate / up + SwiGLU + quantize (Strata's native_gu_swiglu design; BESPOKE_GQ_FUSE=0: separate kernels).
        let fuse = h == 2560 && inter % 32 == 0 && std::env::var("BESPOKE_GQ_FUSE").as_deref() != Ok("0")
            && self.gg_k.as_ref().unwrap().gq_guq.contains_key(&(gl.ty_gu, crate::gguf::gq_mq(t)));
        let mut hq_f = tmp::<i32>(&s, if fuse { nq * inter / 4 } else { 1 })?;
        let mut hd_f = tmp::<f32>(&s, if fuse { nq * inter / 32 } else { 1 })?;
        let guq = |this: &Self, hq: &mut CudaSlice<i32>, hd: &mut CudaSlice<f32>, phase: i32| -> Result<()> {
            let k = this.gg_k.as_ref().unwrap();
            let (gb, rb) = (gl.gate_bytes as i64, gl.gu_row_bytes as i64);
            let f = match crate::gguf::gq_chunk(t) {
                Some(c) => &k.gq_guq_c[&(gl.ty_gu, c)],
                None => &k.gq_guq[&(gl.ty_gu, crate::gguf::gq_mq(t))],
            };
            let mut b = s.launch_builder(f);
            b.arg(&xq).arg(&xd).arg(&uq).arg(&un).arg(&addr).arg(&nri).arg(&gb).arg(&rb).arg(&hi).arg(&ii).arg(hq).arg(hd).arg(&rec_u).arg(&phase);
            let gy = if phase >= 16 { pg_rows.min(nq) } else { nq };
            unsafe { b.launch(LaunchConfig { grid_dim: ((inter / 32) as u32, gy as u32, 1), block_dim: (512, 1, 1), shared_mem_bytes: 0 })? };
            Ok(())
        };
        let gu = |this: &Self, hbuf: &mut CudaSlice<f32>, phase: i32| -> Result<()> {
            let k = this.gg_k.as_ref().unwrap();
            let (gb, rb) = (gl.gate_bytes as i64, gl.gu_row_bytes as i64);
            let mut b = s.launch_builder(&k.gq_gu[&(gl.ty_gu, crate::gguf::gq_mq(t))]);
            b.arg(&xq).arg(&xd).arg(&uq).arg(&un).arg(&addr).arg(&nri).arg(&gb).arg(&rb).arg(&hi).arg(&ii).arg(hbuf).arg(&rec_u).arg(&phase);
            let gy = if phase >= 16 { pg_rows.min(nq) } else { nq };
            unsafe { b.launch(LaunchConfig { grid_dim: (inter.div_ceil(crate::gguf::gq_rows_per_block(h)) as u32, gy as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })? };
            Ok(())
        };
        let mut yd = tmp::<f32>(&s, nq * h)?;
        let dn = |this: &Self, hbuf: &CudaSlice<f32>, fq: Option<(&CudaSlice<i32>, &CudaSlice<f32>)>, yd: &mut CudaSlice<f32>, phase: i32| -> Result<()> {
            let qd;
            let (hq, hd) = match fq {
                Some(p) => p,
                None => {
                    qd = this.gq_quantize(hbuf, inter, nq)?;
                    (&qd.0, &qd.1)
                }
            };
            let k = this.gg_k.as_ref().unwrap();
            let (doff, rb) = (if dn_addr.is_some() { 0 } else { (2 * gl.gate_bytes) as i64 }, gl.dn_row_bytes as i64);
            let f = match crate::gguf::gq_chunk(t) {
                Some(c) => &k.gq_dn_c[&(gl.ty_dn, c)],
                None => &k.gq_dn[&(gl.ty_dn, crate::gguf::gq_mq(t))],
            };
            let mut b = s.launch_builder(f);
            b.arg(hq).arg(hd).arg(&uq).arg(&un).arg(dn_addr.as_ref().unwrap_or(&addr)).arg(&doff).arg(&rb).arg(&ii).arg(&hi).arg(yd).arg(&rec_u).arg(&phase);
            let gy = if phase >= 16 { pg_rows.min(nq) } else { nq };
            unsafe { b.launch(LaunchConfig { grid_dim: (h.div_ceil(crate::gguf::gq_rows_per_block(inter)) as u32, gy as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })? };
            Ok(())
        };
        let sh = format!("{p}.shared_expert");
        // Strata's shared-expert fork (verify.cpp sh_fork, default on CUDA): the shared expert on its own stream while the
        // routed experts' phase 0 runs; joined before phase 1 / the combine. Its buffers are freed on that stream only
        // after the combine (re-join below), so no free races its reader inside the graph. Opt-in (BESPOKE_SH_FORK=1):
        // deterministic greedy bench 2026-11-16 (gpu-spec-eval 8k, 5 reps) 70.3-71.2 t/s with it vs 73.4-73.8 without.
        let shn = [format!("{sh}.gate_proj"), format!("{sh}.up_proj"), format!("{sh}.down_proj")];
        let fork = (std::env::var("BESPOKE_SH_FORK").as_deref() == Ok("1")
            || (strata && std::env::var("BESPOKE_MOE_SERIAL").as_deref() != Ok("1") && !bespoke_cpu::ab_feature("serial")))
            && shn.iter().all(|n| self.gg_lin.contains_key(n));
        let ss = if fork { self.sh_stream.clone() } else { s.clone() };
        if fork {
            let ev = s.record_event(None)?;
            ss.wait(&ev)?;
        }
        // Phase 0 (experts not being staged): gate / up and their down projection both run inside the copy's window.
        if fuse {
            guq(self, &mut hq_f, &mut hd_f, if overlap { 0 } else { 2 })?;
            dn(self, &hbuf, Some((&hq_f, &hd_f)), &mut yd, if overlap { 0 } else { 2 })?;
        } else {
            gu(self, &mut hbuf, if overlap { 0 } else { 2 })?;
            dn(self, &hbuf, None, &mut yd, if overlap { 0 } else { 2 })?;
        }
        lts_mark(&mut self.layer_ts, &self.k, &self.stage_ctr, &s, l, 2)?;
        if strata && defer {
            // Strata's fetch_blobs: the whole grid copies the staged experts, on the main stream, after the resident ones
            let k = self.gg_k.as_ref().unwrap();
            let st = self.store.dev;
            let mut b = s.launch_builder(&k.fetch_full);
            b.arg(&ue).arg(&rec_u).arg(&nqi).arg(&self.range_dev).arg(&self.range_len_dev).arg(&st).arg(&self.stage_tab_dev).arg(&li).arg(&nexp);
            unsafe { b.launch(LaunchConfig { grid_dim: (384, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })? };
            lts_mark(&mut self.layer_ts, &self.k, &self.stage_ctr, &s, l, 3)?;
        }
        if defer && stage_at == 1 && !strata {
            let (g, c) = stage_now(self)?;
            gu_copied = Some(g);
            copied = Some(c);
        }
        if fork {
            *self.st_over.borrow_mut() = Some(ss.clone());
        }
        let shared = (|| -> Result<_> {
            let mut gu2 = self.lins_with_q(&shn[..2], x, t, Some((&xq, &xd, h)))?;
            let (u1, g1) = (gu2.pop().unwrap(), gu2.pop().unwrap());
            let mut act = tmp::<f32>(&ss, g1.len())?;
            {
                let ni = g1.len() as i32;
                let k = self.gg_k.as_ref().unwrap();
                let mut b = ss.launch_builder(&k.swiglu);
                b.arg(&g1).arg(&u1).arg(&ni).arg(&mut act);
                unsafe { b.launch(cfg1(g1.len(), 256))? };
            }
            let d1 = self.lin_rows(&shn[2], &act, t)?;
            let sg = if merged_sg { None } else { Some(self.gemv_t(&format!("{p}.shared_expert_gate.weight"), x, t)?) };
            Ok((d1, sg, vec![g1, u1, act]))
        })();
        *self.st_over.borrow_mut() = None;
        let (d1, sg, sh_tmp) = shared?;
        if fork && !strata {
            let ev = ss.record_event(None)?;
            s.wait(&ev)?;
        }
        if defer && stage_at >= 2 && !strata {
            let (g, c) = stage_now(self)?;
            gu_copied = Some(g);
            copied = Some(c);
        }
        if !strata {
            lts_mark(&mut self.layer_ts, &self.k, &self.stage_ctr, &s, l, 3)?;
        } else {
            lts_mark(&mut self.layer_ts, &self.k, &self.stage_ctr, &s, l, 4)?;   // after the shared expert (serial mode)
        }
        if strata && defer {
            // the staged experts (landed by the fetch above, same stream): pg_rows block rows striding over them
            let ph1 = if pg_rows > 0 { ((nq as i32) << 4) | 1 } else { 1 };
            if fuse {
                guq(self, &mut hq_f, &mut hd_f, ph1)?;
                dn(self, &hbuf, Some((&hq_f, &hd_f)), &mut yd, ph1)?;
            } else {
                gu(self, &mut hbuf, ph1)?;
                dn(self, &hbuf, None, &mut yd, ph1)?;
            }
        } else if dma_on {
            // the pump has landed this layer's post (dma_wait spins on its counter), then the staged experts
            {
                let dp = self.dma.as_ref().unwrap();
                let mut b = s.launch_builder(&self.k.dma_wait);
                b.arg(&dp.landed).arg(&dp.cur);
                unsafe { b.launch(grid(1, 32, 0))? };
            }
            if fuse {
                guq(self, &mut hq_f, &mut hd_f, 1)?;
                dn(self, &hbuf, Some((&hq_f, &hd_f)), &mut yd, 1)?;
            } else {
                gu(self, &mut hbuf, 1)?;
                dn(self, &hbuf, None, &mut yd, 1)?;
            }
        } else if mapped {
            // staged experts straight from the mapped store: no wait
            if fuse {
                guq(self, &mut hq_f, &mut hd_f, 1)?;
                dn(self, &hbuf, Some((&hq_f, &hd_f)), &mut yd, 1)?;
            } else {
                gu(self, &mut hbuf, 1)?;
                dn(self, &hbuf, None, &mut yd, 1)?;
            }
        } else if let Some(ev) = copied {
            if let Some(g) = gu_copied.as_ref().filter(|_| fuse) {
                s.wait(g)?;
                lts_mark(&mut self.layer_ts, &self.k, &self.stage_ctr, &s, l, 4)?;
                guq(self, &mut hq_f, &mut hd_f, 1)?;
                s.wait(&ev)?;
                dn(self, &hbuf, Some((&hq_f, &hd_f)), &mut yd, 1)?;
            } else if fuse {
                s.wait(&ev)?;
                guq(self, &mut hq_f, &mut hd_f, 1)?;
                dn(self, &hbuf, Some((&hq_f, &hd_f)), &mut yd, 1)?;
            } else {
                s.wait(&ev)?;
                gu(self, &mut hbuf, 1)?;
                dn(self, &hbuf, None, &mut yd, 1)?;
            }
        }
        lts_mark(&mut self.layer_ts, &self.k, &self.stage_ctr, &s, l, 5)?;
        if cpu_cap > 0 {
            let c = self.gg_cpu.as_ref().unwrap();
            let k = self.gg_k.as_ref().unwrap();
            let hi2 = h as i32;
            let wait_always = early as i32;
            let (nqi3, li3, ne3) = (nq as i32, l as i32, c_ne as i32);
            let chk: u64 = match (&self.early_check, early) {
                (Some(e), true) => e.device_ptr(&s).0,
                _ => 0,
            };
            let w1 = crate::gg_cpu::cpu_wait1();
            let dmp: u64 = if early && w1 > 0 { c.dm.device_ptr(&s).0 } else { 0 };
            if dmp != 0 {
                let abp: u64 = if w1 == 2 { c.ab_dev } else { 0 };
                let mut b = s.launch_builder(&k.cpu_wait);
                b.arg(&c.host_dev).arg(&c.seq).arg(&dmp).arg(&abp);
                unsafe { b.launch(grid(1, 256, 0))? };
            }
            let mut b = s.launch_builder(&k.cpu_gather);
            b.arg(&c.host_dev).arg(&c.seq).arg(&mut yd).arg(&hi2).arg(&wait_always).arg(&ue).arg(&rec_u).arg(&nqi3).arg(&li3)
                .arg(&ne3).arg(&chk).arg(&dmp);
            unsafe { b.launch(grid(8, 256, 0))? };
        }
        lts_mark(&mut self.layer_ts, &self.k, &self.stage_ctr, &s, l, 6)?;
        self.mark("moe_experts")?;
        let _ = ucount.device_ptr(&s);
        if fork && strata {
            // Strata joins the shared expert's stream just before the combine
            let ev = ss.record_event(None)?;
            s.wait(&ev)?;
        }
        let mut out = tmp::<f32>(&s, t * h)?;
        {
            let ti = t as i32;
            let (sg_buf, sg_stride, sg_off) = if merged_sg {
                (&logits, c.num_experts as i32 + 1, c.num_experts as i32)
            } else {
                (sg.as_ref().unwrap(), 1i32, 0i32)
            };
            let k = self.gg_k.as_ref().unwrap();
            let mut b = s.launch_builder(&k.combine_rows);
            b.arg(&yd).arg(&wts).arg(sg_buf).arg(&d1).arg(&nri).arg(&hi).arg(&ti).arg(&mut out).arg(&sg_stride).arg(&sg_off);
            unsafe { b.launch(cfg1(t * h, 256))? };
        }
        lts_mark(&mut self.layer_ts, &self.k, &self.stage_ctr, &s, l, 7)?;
        if fork {
            // the branch's buffers are freed on its stream after the combine read them, then the branch rejoins
            let ev = s.record_event(None)?;
            ss.wait(&ev)?;
            drop((d1, sg, sh_tmp));
            let ev = ss.record_event(None)?;
            s.wait(&ev)?;
        }
        self.mark("moe")?;
        Ok(out)
    }

    /// Embedding rows from the GGUF table (dequantized on the device; prm[8 r + 7] = token of row r).
    pub(crate) fn gg_emb_into(&self, s: &Arc<cudarc::driver::CudaStream>, prm: u64, out: u64, rows: usize, hc: usize) -> Result<()> {
        let (ty, rb) = self.gg_emb.unwrap();
        let k = self.gg_k.as_ref().unwrap();
        let (rbi, hi, hci) = (rb as i64, self.cfg.hidden_size as i32, hc as i32);
        let mut b = s.launch_builder(&k.emb[&ty]);
        b.arg(&self.emb_tab).arg(&rbi).arg(&prm).arg(&hi).arg(&hci).arg(&out);
        unsafe { b.launch(grid(rows, 256, 0))? };
        Ok(())
    }
}
