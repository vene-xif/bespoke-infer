//! Qwen3.8-Flash-Next (`qwen4_exp`) CPU reference forward pass (M0-PLAN O3′).
//!
//! Slow and plain on purpose: f32 activations, f64 where reductions are long, layer-major over a whole case so each
//! expert is decoded at most once per layer. Ported from the transformers reference
//! `models/qwen4_exp/modeling_qwen4_exp.py` (Apache-2.0); see M0-PLAN §1 for the model summary.

use crate::Checkpoint;
use anyhow::{ensure, Context, Result};
use bespoke_exl3::{Codebook, Linear, Lut};
use half::{bf16, f16};
use rayon::prelude::*;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

const P: &str = "model.language_model";

fn one() -> usize {
    1
}

fn silu_gate() -> String {
    "silu".into()
}

/// Text config of the supported architectures: `qwen4_exp_text` (Flash Next) and `qwen3_5_moe_text` (Qwen3.6 MoE /
/// Sage). Flash-only fields default to "absent".
#[derive(Debug, Deserialize, Clone)]
pub struct Config {
    #[serde(default)]
    pub model_type: String,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub layer_types: Vec<String>,
    #[serde(default = "one")]
    pub hc_count: usize,
    #[serde(default)]
    pub hc_lowrank: usize,
    pub rms_norm_eps: f64,
    pub head_dim: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    #[serde(default)]
    pub indexer_budget: usize,
    #[serde(default)]
    pub indexer_compress_ratio: usize,
    #[serde(default)]
    pub indexer_head_dim: usize,
    #[serde(default)]
    pub indexer_n_heads: usize,
    #[serde(default)]
    pub indexer_kv_heads: usize,
    pub linear_conv_kernel_dim: usize,
    pub linear_key_head_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_value_head_dim: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub vocab_size: usize,
    pub eos_token_id: u32,
    #[serde(default)]
    pub ngram_size: usize,
    #[serde(default)]
    pub heads_per_ngram: usize,
    #[serde(default)]
    pub ple_embed_dim: usize,
    #[serde(default)]
    pub ple_conv_kernel_size: usize,
    #[serde(default)]
    pub ple_layer_ids: Vec<usize>,
    pub rope_parameters: RopeParams,
    #[serde(default = "silu_gate")]
    pub output_gate_type: String,
}

#[derive(Debug, Deserialize, Clone)]
pub struct RopeParams {
    pub rope_theta: f64,
    pub partial_rotary_factor: f64,
}

impl Config {
    pub fn load(model_dir: &Path) -> Result<Config> {
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(model_dir.join("config.json"))?)?;
        let t = v.get("text_config").unwrap_or(&v).clone();
        let c: Config = serde_json::from_value(t).context("text_config")?;
        ensure!(matches!(c.output_gate_type.as_str(), "sigmoid" | "silu"), "GDN output gate {}", c.output_gate_type);
        Ok(c)
    }

    pub fn is_qwen35(&self) -> bool {
        self.model_type == "qwen3_5_moe_text"
    }
}

/// The n-gram (PLE) embedding table as one raw BF16 file `[rows, 160]` (tools/fetch_ngram_table.py) plus its
/// hash buffers.
pub struct NgramTable {
    file: NgSrc,
    /// Rows fetched individually (tools/fetch_ngram_rows.py), used where the main file isn't complete yet.
    sparse: std::sync::Arc<BTreeMap<u64, Vec<f32>>>,
    /// Byte ranges of the main file that are complete.
    complete: Vec<(u64, u64)>,
    pub row_dim: usize,
    pub head_vocab_sizes: Vec<u64>,
    pub head_offsets: Vec<u64>,
    pub layer_multipliers: Vec<u64>,
    /// Rows read ahead by `prefetch` (background threads), taken by `row`.
    ahead: std::sync::Arc<std::sync::Mutex<std::collections::HashMap<u64, Vec<f32>>>>,
    /// WORKPLAN P0b: the paged table's direct reader (BESPOKE_NGRAM_IO=legacy: buffered reads as before).
    reader: Option<std::sync::Arc<crate::ngram_reader::Reader>>,
    /// cuda L-222: the hot-row warm-ahead worker (one thread, pinned to BESPOKE_NGRAM_IO_CPUS), started on first use.
    warm: std::sync::Arc<std::sync::OnceLock<Option<std::sync::mpsc::Sender<Vec<u64>>>>>,
}

/// Where the table's rows are read from: the raw bf16 file, or its lossless pk12 packing (`crate::ngram_pack`,
/// D.S.W0a: 241 instead of 320 bytes per row, the same f32 values).
enum NgSrc {
    Raw(File),
    Packed(crate::ngram_pack::PackedTable),
    /// A GGUF's `per_layer_token_embd.weight` (IQ4_NL [160, rows]: 90 bytes per row) at this byte offset — the GGUF
    /// quant's own table, as Strata reads it (`--ple-gguf`; cuda L-143): 28.8 GB, stays in the page cache.
    Iq4(std::sync::Arc<memmap2::Mmap>, u64),
    /// 4 KiB-aligned Huffman pages (`crate::ngram_pages`, WORKPLAN P0a: 67.4 % of BF16, one aligned page per row),
    /// with the hot set in the same coding in front (`ngram-pg-hot.bin`, when present).
    Pages(crate::ngram_pages::PagedTable, Option<std::sync::Arc<crate::ngram_pages::PgHot>>),
}

const IQ4_ROW: usize = 90;

impl NgSrc {
    fn try_clone(&self) -> Option<NgSrc> {
        match self {
            NgSrc::Raw(f) => f.try_clone().ok().map(NgSrc::Raw),
            NgSrc::Packed(p) => p.try_clone().ok().map(NgSrc::Packed),
            NgSrc::Iq4(m, o) => Some(NgSrc::Iq4(m.clone(), *o)),
            NgSrc::Pages(p, k) => Some(NgSrc::Pages(p.try_clone().ok()?, k.clone())),
        }
    }

    fn read(&self, id: u64, dim: usize) -> Result<Vec<f32>> {
        match self {
            NgSrc::Raw(f) => {
                let mut b = vec![0u8; dim * 2];
                f.read_exact_at(&mut b, id * (dim as u64) * 2)?;
                Ok(b.chunks_exact(2).map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect())
            }
            NgSrc::Packed(p) => p.row(id),
            NgSrc::Pages(p, k) => match k.as_ref().and_then(|k| k.row_bits(id)) {
                Some(b) => Ok(crate::ngram_pages::bf16_to_f32(&b)),
                None => p.row(id),
            },
            NgSrc::Iq4(m, o) => {
                debug_assert_eq!(dim, 160);
                let a = (*o + id * IQ4_ROW as u64) as usize;
                ensure!(a + IQ4_ROW <= m.len(), "n-gram row {id} out of range");
                let mut y = vec![0f32; dim];
                bespoke_sdk_weights::gguf_dequant::dequant(bespoke_sdk_weights::gguf::GgmlType::IQ4_NL, &m[a..a + IQ4_ROW], &mut y)?;
                Ok(y)
            }

        }
    }

    fn touch(&self, id: u64, dim: usize) {
        match self {
            NgSrc::Raw(f) => {
                let mut b = vec![0u8; dim * 2];
                let _ = f.read_exact_at(&mut b, id * (dim as u64) * 2);
            }
            NgSrc::Packed(p) => p.touch(id),
            NgSrc::Pages(p, k) => if !k.as_ref().is_some_and(|k| k.contains(id)) { p.touch(id) },
            NgSrc::Iq4(m, o) => {
                let a = (*o + id * IQ4_ROW as u64) as usize;
                if a + IQ4_ROW <= m.len() {
                    std::hint::black_box(m[a] ^ m[a + IQ4_ROW - 1]);
                }
            }

        }
    }
}

impl NgramTable {
    /// Whether rows come from a lossless packing (pk12 or the Huffman pages).
    pub fn packed(&self) -> bool {
        matches!(self.file, NgSrc::Packed(_) | NgSrc::Pages(..))
    }

    pub fn open(dir: &Path) -> Result<NgramTable> {
        let man: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("ngram-bf16.json"))?)?;
        let buf = |name: &str| -> Result<Vec<u64>> {
            let b = &man["buffers"][name];
            ensure!(b["dtype"] == "I64", "{name}: {}", b["dtype"]);
            let bytes: Vec<u8> = (0..b["hex"].as_str().unwrap().len() / 2)
                .map(|i| u8::from_str_radix(&b["hex"].as_str().unwrap()[2 * i..2 * i + 2], 16).unwrap())
                .collect();
            Ok(bytes.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap()) as u64).collect())
        };
        let complete = man["parts"]
            .as_object()
            .map(|parts| {
                parts.values().map(|p| (p["offset"].as_u64().unwrap(), p["offset"].as_u64().unwrap() + p["bytes"].as_u64().unwrap())).collect()
            })
            .unwrap_or_default();
        let mut sparse = BTreeMap::new();
        if let Ok(idx) = std::fs::read_to_string(dir.join("sparse-rows.json")) {
            let ids: Vec<u64> = serde_json::from_str(&idx)?;
            let data = std::fs::read(dir.join("sparse-rows.bin"))?;
            ensure!(data.len() == ids.len() * 320, "sparse-rows.bin size");
            for (i, id) in ids.iter().enumerate() {
                let row = data[i * 320..(i + 1) * 320].chunks_exact(2).map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect();
                sparse.insert(*id, row);
            }
        }
        let mut reader = None;
        // BESPOKE_PLE_GGUF: a GGUF's own IQ4_NL table (cuda L-143); else the pk12 packing when the directory has one
        // (D.S.W0a), else the bf16 file. (The hash buffers come from the directory in every case.)
        let file = if let Some(p) = std::env::var_os("BESPOKE_PLE_GGUF") {
            let g = bespoke_sdk_weights::gguf::Gguf::open_path(Path::new(&p))?;
            let t = g.info("per_layer_token_embd.weight")?;
            ensure!(t.ty == bespoke_sdk_weights::gguf::GgmlType::IQ4_NL && t.dims[0] == 160 && t.row_bytes() == IQ4_ROW,
                    "{}: per_layer_token_embd.weight is {:?} {:?}, expected IQ4_NL [160, rows]", p.to_string_lossy(), t.ty, t.dims);
            // mapped (rows are memory reads, no syscall each); random access, no read-ahead
            let f = File::open(&g.paths[t.shard])?;
            // SAFETY: model files are read-only inputs, not modified while mapped.
            let m = unsafe { memmap2::Mmap::map(&f)? };
            let _ = m.advise(memmap2::Advice::Random);
            NgSrc::Iq4(std::sync::Arc::new(m), t.offset as u64)
        } else if dir.join("ngram-pg.bin").exists() && std::env::var("BESPOKE_NGRAM_FMT").as_deref() != Ok("pk12") {
            // WORKPLAN P0a: the Huffman pages, their hot set in front (BESPOKE_NGRAM_FMT=pk12: the pk12 table, if present)
            let pg = crate::ngram_pages::PagedTable::open(dir)?;
            eprintln!("[ngram] Huffman pages: {} rows", pg.n_rows());
            // P0b: with the direct reader the 500 MiB budget is split: hot set 480 MiB + row cache 20 MiB by default
            // (BESPOKE_NG_HOT_MIB, BESPOKE_NGRAM_CACHE_MB; the cache gets at most what the hot set leaves)
            let direct = std::env::var("BESPOKE_NGRAM_IO").as_deref() != Ok("legacy");
            let max = crate::ngram_pack::HOT_MIB_MAX;
            let mib = std::env::var("BESPOKE_NG_HOT_MIB").ok().and_then(|v| v.parse().ok()).unwrap_or(if direct { 480 } else { max }).min(max);
            let hp = dir.join("ngram-pg-hot.bin");
            let k = if mib > 0 && hp.exists() {
                let t0 = std::time::Instant::now();
                let h = crate::ngram_pages::PgHot::load(&hp, &pg, mib << 20)?;
                eprintln!("[ngram] hot set (pages coding): {} rows, {} MiB in memory ({:.1} s)", h.len(), h.bytes() >> 20, t0.elapsed().as_secs_f64());
                Some(std::sync::Arc::new(h))
            } else {
                None
            };
            if direct {
                let hot_mib = k.as_ref().map_or(0, |h| h.bytes().div_ceil(1 << 20));
                let left = (max as usize).saturating_sub(hot_mib);
                let mib = std::env::var("BESPOKE_NGRAM_CACHE_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(20usize).min(left);
                match crate::ngram_reader::Reader::open(dir, pg.try_clone()?, mib) {
                    Ok(r) => reader = Some(std::sync::Arc::new(r)),
                    Err(e) => eprintln!("[ngram io] direct reader unavailable ({e:#}); buffered reads"),
                }
            }
            NgSrc::Pages(pg, k)
        } else if dir.join("ngram-pk12.bin").exists() {
            NgSrc::Packed(crate::ngram_pack::PackedTable::open(dir)?)
        } else {
            NgSrc::Raw(File::open(dir.join("ngram-bf16.bin"))?)
        };
        let t = NgramTable {
            file,
            sparse: std::sync::Arc::new(sparse),
            complete,
            row_dim: 160,
            head_vocab_sizes: buf("ngram_heads_vocab_sizes")?,
            head_offsets: buf("ngram_heads_offsets")?,
            layer_multipliers: buf("layer_multipliers")?,
            ahead: Default::default(),
            warm: Default::default(),
            reader,
        };
        Ok(t)
    }

    /// An independent handle on the same table (same file / mapping, shared read-ahead cache), e.g. for a prefill
    /// pass's gather on another thread while the GPU starts (cuda L-143).
    pub fn try_clone(&self) -> Option<NgramTable> {
        Some(NgramTable {
            file: self.file.try_clone()?,
            sparse: self.sparse.clone(),
            complete: self.complete.clone(),
            row_dim: self.row_dim,
            head_vocab_sizes: self.head_vocab_sizes.clone(),
            head_offsets: self.head_offsets.clone(),
            layer_multipliers: self.layer_multipliers.clone(),
            ahead: self.ahead.clone(),
            warm: self.warm.clone(),
            reader: self.reader.clone(),
        })
    }

    /// Whether rows come through the direct reader (P0b).
    pub fn direct(&self) -> bool {
        self.reader.is_some()
    }

    /// The direct reader's counters since the last call (None without it).
    pub fn io_stats(&self) -> Option<String> {
        self.reader.as_ref().map(|r| r.stats_line())
    }

    /// Ids the reader must read: not sparse-fetched, not in the hot set.
    fn cold(&self, r: u64) -> bool {
        !self.sparse.contains_key(&r) && !matches!(&self.file, NgSrc::Pages(_, Some(k)) if k.contains(r))
    }

    /// Read rows `ids` on a background thread into the read-ahead cache (e.g. a speculative step's rows while the GPU
    /// drafts): with the table behind a slow filesystem, `row` then finds them ready.
    pub fn prefetch(&self, ids: Vec<u64>) {
        if let Some(rd) = &self.reader {
            let (cold, warm): (Vec<u64>, Vec<u64>) = ids.into_iter().partition(|&r| self.cold(r));
            rd.prefetch(&cold);
            // The hot / sparse rows decoded ahead too (a verify's rows() decoded them after the graph launch, while the
            // GPU waited at the PLE layer: cuda L-216); `rows` takes them from the read-ahead cache. Same values;
            // BESPOKE_NGRAM_WARM_AHEAD=0: off. cuda L-222: on one persistent worker pinned to the n-gram I/O cores — a
            // thread spawned here inherited the decode thread's single host core (BESPOKE_HOST_CPUS) and competed with it.
            if !warm.is_empty() && std::env::var("BESPOKE_NGRAM_WARM_AHEAD").as_deref() != Ok("0") {
                let tx = self.warm.get_or_init(|| {
                    let file = self.file.try_clone()?;
                    let (ahead, dim, sparse) = (self.ahead.clone(), self.row_dim, self.sparse.clone());
                    let cpus = crate::ngram_reader::cpus_from(&std::env::var("BESPOKE_NGRAM_IO_CPUS").unwrap_or_default());
                    let (tx, rx) = std::sync::mpsc::channel::<Vec<u64>>();
                    std::thread::Builder::new().name("ngram-warm".into()).spawn(move || {
                        if !cpus.is_empty() {
                            crate::ngram_reader::pin(&cpus);
                        }
                        for ids in rx {
                            let got: Vec<(u64, Vec<f32>)> = ids.into_iter().filter_map(|id| {
                                let v = match sparse.get(&id) { Some(v) => v.clone(), None => file.read(id, dim).ok()? };
                                Some((id, v))
                            }).collect();
                            let mut a = ahead.lock().unwrap();
                            if a.len() > 4096 {
                                a.clear();
                            }
                            a.extend(got);
                        }
                    }).ok()?;
                    Some(tx)
                });
                if let Some(tx) = tx {
                    let _ = tx.send(warm);
                }
            }
            return;
        }
        let Some(file) = self.file.try_clone() else { return };
        let (ahead, dim) = (self.ahead.clone(), self.row_dim);
        let sparse_hit: Vec<bool> = ids.iter().map(|r| self.sparse.contains_key(r)).collect();
        std::thread::spawn(move || {
            // The ids in parallel: an NVMe serves concurrent reads at about the latency of one (D.S W1.1).
            let todo: Vec<u64> = {
                let a = ahead.lock().unwrap();
                ids.into_iter().zip(sparse_hit).filter(|(id, sp)| !sp && !a.contains_key(id)).map(|(id, _)| id).collect()
            };
            let got: Vec<(u64, Vec<f32>)> = todo.into_par_iter().filter_map(|id| Some((id, file.read(id, dim).ok()?))).collect();
            let mut a = ahead.lock().unwrap();
            if a.len() > 4096 {
                a.clear();
            }
            a.extend(got);
        });
    }

    /// Read rows `ids` (distinct, file order) on `threads` background threads and discard them: the page cache keeps
    /// them, so a later `row` of these ids is a memory copy (a prefill's next pass while this one computes, N.3f).
    pub fn warm(&self, mut ids: Vec<u64>, threads: usize) -> std::thread::JoinHandle<()> {
        if self.reader.is_some() {
            // no page cache to warm with direct reads (prefill reads the next pass's rows ahead instead)
            return std::thread::spawn(|| {});
        }
        ids.sort_unstable();
        ids.dedup();
        ids.retain(|r| !self.sparse.contains_key(r));
        let files: Vec<NgSrc> = (0..threads.max(1)).filter_map(|_| self.file.try_clone()).collect();
        let dim = self.row_dim;
        std::thread::spawn(move || {
            let per = ids.len().div_ceil(files.len().max(1)).max(1);
            std::thread::scope(|sc| {
                for (f, ch) in files.iter().zip(ids.chunks(per)) {
                    sc.spawn(move || {
                        for &id in ch {
                            f.touch(id, dim);
                        }
                    });
                }
            });
        })
    }

    /// `row` of every id, the reads not already in memory issued in parallel (same bytes as `row` one by one).
    pub fn rows(&self, ids: &[u64]) -> Result<Vec<Vec<f32>>> {
        if let Some(rd) = &self.reader {
            // hot / sparse rows from memory, the rest in one request (pages deduplicated, read in parallel)
            let t0 = std::time::Instant::now();
            let cold: Vec<usize> = (0..ids.len()).filter(|&i| self.cold(ids[i])).collect();
            let t1 = std::time::Instant::now();
            let got = rd.fetch(&cold.iter().map(|&i| ids[i]).collect::<Vec<_>>())?;
            let t2 = std::time::Instant::now();
            let mut out: Vec<Option<Vec<f32>>> = vec![None; ids.len()];
            for (&i, b) in cold.iter().zip(&got) {
                out[i] = Some(crate::ngram_pages::bf16_to_f32(b));
            }
            {
                let mut a = self.ahead.lock().unwrap();
                for (i, o) in out.iter_mut().enumerate() {
                    if o.is_none() {
                        *o = a.remove(&ids[i]);
                    }
                }
            }
            for (i, o) in out.iter_mut().enumerate() {
                if o.is_none() {
                    *o = Some(match self.sparse.get(&ids[i]) {
                        Some(v) => v.clone(),
                        None => self.file.read(ids[i], self.row_dim)?,
                    });
                }
            }
            if ids.len() > 4096 && std::env::var("BESPOKE_PF_TIME").is_ok() {
                eprintln!("[ngram rows] {} rows, {} cold: classify {:.0} ms, fetch + decode cold {:.0} ms, hot / convert {:.0} ms",
                          ids.len(), cold.len(), (t1 - t0).as_secs_f64() * 1e3, (t2 - t1).as_secs_f64() * 1e3, t2.elapsed().as_secs_f64() * 1e3);
            }
            return Ok(out.into_iter().map(|v| v.unwrap()).collect());
        }
        let mut out: Vec<Option<Vec<f32>>> = Vec::with_capacity(ids.len());
        {
            let mut a = self.ahead.lock().unwrap();
            for r in ids {
                out.push(self.sparse.get(r).cloned().or_else(|| a.remove(r)));
            }
        }
        let miss: Vec<usize> = (0..ids.len()).filter(|&i| out[i].is_none()).collect();
        let got: Vec<Result<Vec<f32>>> = miss.par_iter().map(|&i| self.row(ids[i])).collect();
        for (i, v) in miss.into_iter().zip(got) {
            out[i] = Some(v?);
        }
        Ok(out.into_iter().map(|v| v.unwrap()).collect())
    }

    pub fn row(&self, r: u64) -> Result<Vec<f32>> {
        if let Some(v) = self.sparse.get(&r) {
            return Ok(v.clone());
        }
        if self.reader.is_some() {
            return Ok(self.rows(&[r])?.pop().unwrap());
        }
        if let Some(v) = self.ahead.lock().unwrap().remove(&r) {
            return Ok(v);
        }
        if let NgSrc::Raw(_) = self.file {
            let off = r * (self.row_dim as u64) * 2;
            ensure!(
                self.complete.iter().any(|(a, b)| *a <= off && off + 320 <= *b),
                "n-gram row {r} is not downloaded yet (fetch it with tools/fetch_ngram_rows.py)"
            );
        }
        self.file.read(r, self.row_dim)
    }
}

// ---------------------------------------------------------------- math helpers

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

/// Qwen "zero-centred" RMSNorm, `x / rms(x) · (1 + w)`, over groups of `group` elements.
fn rmsnorm_1p(x: &[f32], w: &[f32], group: usize, eps: f64) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    for (g, (xs, os)) in x.chunks(group).zip(out.chunks_mut(group)).enumerate() {
        let ms = xs.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / group as f64;
        let r = 1.0 / (ms + eps).sqrt();
        for i in 0..group {
            os[i] = (xs[i] as f64 * r) as f32 * (1.0 + w[g * group + i]);
        }
    }
    out
}

fn rmsnorm_plain(x: &[f32], w: &[f32], eps: f64) -> Vec<f32> {
    let ms = x.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / x.len() as f64;
    let r = 1.0 / (ms + eps).sqrt();
    x.iter().zip(w).map(|(v, w)| (*v as f64 * r) as f32 * w).collect()
}

fn l2norm(x: &mut [f32]) {
    let s = x.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>();
    let r = (1.0 / (s + 1e-6).sqrt()) as f32;
    for v in x {
        *v *= r;
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (*x as f64) * (*y as f64)).sum::<f64>() as f32
}

/// `y[t] = W · x[t]` for a torch-layout dense weight `W: [out, in]`.
fn linear_rows(xs: &[Vec<f32>], w: &[f32], out: usize, inp: usize) -> Vec<Vec<f32>> {
    xs.par_iter().map(|x| (0..out).map(|o| dot(&w[o * inp..(o + 1) * inp], x)).collect()).collect()
}

/// EXL3 linear on a batch of rows, through the rotated basis: `y = H(H(x∘suh)·Ŵ)∘svh`.
fn exl3_rows(lin: &Linear, lut: &Lut, xs: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let inner = lin.inner_weight_lut(lut);
    exl3_rows_inner(lin, &inner, xs)
}

fn exl3_rows_inner(lin: &Linear, inner: &[f16], xs: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let (k, n) = (lin.in_features, lin.out_features);
    let rot: Vec<Vec<f32>> = xs
        .iter()
        .map(|x| {
            let mut r: Vec<f32> = x.iter().zip(lin.suh.iter()).map(|(a, s)| a * s.to_f32()).collect();
            for b in (0..k).step_by(128) {
                bespoke_exl3::hadamard128(&mut r[b..b + 128]);
            }
            r
        })
        .collect();
    // Columns in parallel; f64 accumulation over k.
    const CB: usize = 128;
    let blocks: Vec<Vec<Vec<f32>>> = (0..n / CB)
        .into_par_iter()
        .map(|cb| {
            let mut acc = vec![vec![0f64; CB]; rot.len()];
            let mut wrow = [0f32; CB];
            for kk in 0..k {
                let base = kk * n + cb * CB;
                for (j, w) in inner[base..base + CB].iter().enumerate() {
                    wrow[j] = w.to_f32();
                }
                for (t, r) in rot.iter().enumerate() {
                    let xv = r[kk] as f64;
                    if xv != 0.0 {
                        for j in 0..CB {
                            acc[t][j] += xv * wrow[j] as f64;
                        }
                    }
                }
            }
            acc.into_iter().map(|a| a.into_iter().map(|v| v as f32).collect()).collect()
        })
        .collect();
    (0..rot.len())
        .map(|t| {
            let mut y = vec![0f32; n];
            for (cb, blk) in blocks.iter().enumerate() {
                y[cb * CB..(cb + 1) * CB].copy_from_slice(&blk[t]);
            }
            for b in (0..n).step_by(128) {
                bespoke_exl3::hadamard128(&mut y[b..b + 128]);
            }
            for (yc, s) in y.iter_mut().zip(lin.svh.iter()) {
                *yc *= s.to_f32();
            }
            y
        })
        .collect()
}

/// RoPE on the first `rot` dims with transformers' `rotate_half` layout (text positions: all M-RoPE axes equal).
fn rope(x: &mut [f32], pos: usize, rot: usize, theta: f64) {
    let half = rot / 2;
    for i in 0..half {
        let inv = 1.0 / theta.powf((2 * i) as f64 / rot as f64);
        let a = pos as f64 * inv;
        let (s, c) = (a.sin() as f32, a.cos() as f32);
        let (x1, x2) = (x[i], x[i + half]);
        x[i] = x1 * c - x2 * s;
        x[i + half] = x2 * c + x1 * s;
    }
}

// ---------------------------------------------------------------- the model

pub struct Reference<'a> {
    pub ck: &'a Checkpoint,
    pub cfg: Config,
    pub ngram: Option<NgramTable>,
    luts: BTreeMap<u8, Lut>,
}

fn cb_key(c: Codebook) -> u8 {
    match c {
        Codebook::Plain => 0,
        Codebook::Mcg => 1,
        Codebook::Mul1 => 2,
    }
}

impl<'a> Reference<'a> {
    pub fn new(ck: &'a Checkpoint, cfg: Config, ngram: Option<NgramTable>) -> Reference<'a> {
        let luts = [Codebook::Plain, Codebook::Mcg, Codebook::Mul1].into_iter().map(|c| (cb_key(c), Lut::new(c))).collect();
        Reference { ck, cfg, ngram, luts }
    }

    fn lut(&self, c: Codebook) -> &Lut {
        &self.luts[&cb_key(c)]
    }

    fn exl3(&self, name: &str, xs: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        let lin = self.ck.exl3(name)?;
        Ok(exl3_rows(&lin, self.lut(lin.codebook), xs))
    }

    fn dense(&self, name: &str, xs: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        let (w, shape) = self.ck.f32s(name)?;
        ensure!(shape.len() == 2, "{name}: {shape:?}");
        Ok(linear_rows(xs, &w, shape[0], shape[1]))
    }

    fn vec(&self, name: &str) -> Result<Vec<f32>> {
        Ok(self.ck.f32s(name)?.0)
    }

    /// Logits for every position of `tokens` (row i = after consuming token i).
    pub fn forward(&self, tokens: &[u32], log: &mut dyn FnMut(&str)) -> Result<Vec<Vec<f32>>> {
        if self.cfg.is_qwen35() {
            return self.forward_qwen35(tokens, log);
        }
        let c = &self.cfg;
        let (h, hc) = (c.hidden_size, c.hc_count);
        // Embedding, repeated into the hyper-connection streams.
        let mut hs: Vec<Vec<f32>> = tokens
            .iter()
            .map(|&t| {
                let e = self.ck.row_f32(&format!("{P}.embed_tokens.weight"), t as usize)?;
                Ok(e.repeat(hc))
            })
            .collect::<Result<_>>()?;
        for l in 0..c.num_hidden_layers {
            if c.ple_layer_ids.contains(&(l + 1)) {
                let add = self.ple(l, tokens, &hs)?;
                for (x, a) in hs.iter_mut().zip(&add) {
                    for (v, d) in x.iter_mut().zip(a) {
                        *v += d;
                    }
                }
            }
            let is_attn = c.layer_types[l] == "full_attention";
            // Token mixer.
            let (mixed, inject) = self.gated_residual(&format!("{P}.layers.{l}.attn_hyper_connection"), &hs, true)?;
            let out = if is_attn { self.attention(l, &mixed)? } else { self.gdn(l, &mixed)? };
            inject_into(&mut hs, &out, &inject.unwrap(), h);
            // MoE.
            let (mixed, inject) = self.gated_residual(&format!("{P}.layers.{l}.mlp_hyper_connection"), &hs, true)?;
            let out = self.moe(l, &mixed)?;
            inject_into(&mut hs, &out, &inject.unwrap(), h);
            log(&format!("layer {l} ({}) done", if is_attn { "attn" } else { "gdn" }));
        }
        let (mixed, _) = self.gated_residual(&format!("{P}.hyper_connection_mixer"), &hs, false)?;
        let logits = self.exl3("lm_head", &mixed)?;
        Ok(logits)
    }

    /// Qwen3.5-MoE (Qwen3.6 35B-A3B, Sage): pre-norm residual blocks, final norm.
    fn forward_qwen35(&self, tokens: &[u32], log: &mut dyn FnMut(&str)) -> Result<Vec<Vec<f32>>> {
        let c = &self.cfg;
        let h = c.hidden_size;
        let mut hs: Vec<Vec<f32>> =
            tokens.iter().map(|&t| self.ck.row_f32(&format!("{P}.embed_tokens.weight"), t as usize)).collect::<Result<_>>()?;
        for l in 0..c.num_hidden_layers {
            let attn = c.layer_types[l] == "full_attention";
            let w = self.vec(&format!("{P}.layers.{l}.input_layernorm.weight"))?;
            let normed: Vec<Vec<f32>> = hs.iter().map(|x| rmsnorm_1p(x, &w, h, c.rms_norm_eps)).collect();
            let out = if attn { self.attention(l, &normed)? } else { self.gdn(l, &normed)? };
            add_rows(&mut hs, &out);
            let w = self.vec(&format!("{P}.layers.{l}.post_attention_layernorm.weight"))?;
            let normed: Vec<Vec<f32>> = hs.iter().map(|x| rmsnorm_1p(x, &w, h, c.rms_norm_eps)).collect();
            let out = self.moe(l, &normed)?;
            add_rows(&mut hs, &out);
            log(&format!("layer {l} ({}) done", if attn { "attn" } else { "gdn" }));
        }
        let w = self.vec(&format!("{P}.norm.weight"))?;
        let normed: Vec<Vec<f32>> = hs.iter().map(|x| rmsnorm_1p(x, &w, h, c.rms_norm_eps)).collect();
        self.exl3("lm_head", &normed)
    }

    /// Qwen4ExpTextGatedResidual: sublayer input (mean of gated, normed streams) and per-stream inject weights.
    fn gated_residual(&self, p: &str, hs: &[Vec<f32>], combine: bool) -> Result<(Vec<Vec<f32>>, Option<Vec<Vec<f32>>>)> {
        let c = &self.cfg;
        let (h, hc) = (c.hidden_size, c.hc_count);
        let norm_w = self.vec(&format!("{p}.hc_norm.weight"))?;
        let normed: Vec<Vec<f32>> = hs.par_iter().map(|x| rmsnorm_1p(x, &norm_w, h, c.rms_norm_eps)).collect();
        let down = self.dense(&format!("{p}.input_mix_weight_down.weight"), &normed)?;
        let down: Vec<Vec<f32>> = down.into_iter().map(|v| v.into_iter().map(|x| silu(x / hc as f32)).collect()).collect();
        let up = self.dense(&format!("{p}.input_mix_weight_up.weight"), &down)?;
        let mixed = normed
            .iter()
            .zip(&up)
            .map(|(n, u)| {
                (0..h).map(|i| (0..hc).map(|s| sigmoid(u[s * h + i]) * n[s * h + i]).sum::<f32>() / hc as f32).collect()
            })
            .collect();
        let inject = if combine {
            let w = self.dense(&format!("{p}.block_inject_weight.weight"), &normed)?;
            Some(w.into_iter().map(|v| v.into_iter().map(|x| 2.0 * sigmoid(x / hc as f32)).collect()).collect())
        } else {
            None
        };
        Ok((mixed, inject))
    }

    // ------------------------------------------------ PLE / n-gram

    /// Row ids of the n-gram table for every position (heads in order: 2-grams, then 3-grams).
    pub fn ngram_rows(&self, tokens: &[u32]) -> Vec<Vec<u64>> {
        ngram_rows(&self.cfg, self.ngram.as_ref().expect("n-gram table"), tokens)
    }

    fn ple(&self, l: usize, tokens: &[u32], hs: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        let c = &self.cfg;
        let (h, hc) = (c.hidden_size, c.hc_count);
        let p = format!("{P}.layers.{l}.ple");
        let embeds: Vec<Vec<f32>> = self
            .ngram_rows(tokens)
            .iter()
            .map(|ids| {
                let mut e = Vec::with_capacity(c.ple_embed_dim);
                for &id in ids {
                    e.extend(self.ngram.as_ref().expect("n-gram table").row(id)?);
                }
                Ok(e)
            })
            .collect::<Result<_>>()?;
        self.ple_rest(&p, h, hc, tokens.len(), &embeds, hs)
    }

    fn ple_rest(&self, p: &str, h: usize, hc: usize, n_tok: usize, embeds: &[Vec<f32>], hs: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        let c = &self.cfg;
        let nk = self.vec(&format!("{p}.norm_key.weight"))?;
        let nq = self.vec(&format!("{p}.norm_query.weight"))?;
        let nc = self.vec(&format!("{p}.norm_conv.weight"))?;
        let keys = self.dense(&format!("{p}.key_proj.weight"), embeds)?;
        let values = self.dense(&format!("{p}.value_proj.weight"), embeds)?;
        let mut gated = vec![];
        let mut gated_normed = vec![];
        for t in 0..n_tok {
            let kn = rmsnorm_1p(&keys[t], &nk, h, c.rms_norm_eps);
            let qn = rmsnorm_1p(&hs[t], &nq, h, c.rms_norm_eps);
            let mut gv = vec![0f32; hc * h];
            for s in 0..hc {
                let g = dot(&kn[s * h..(s + 1) * h], &qn[s * h..(s + 1) * h]) / (h as f32).sqrt();
                let g = g.abs().max(1e-6).sqrt() * g.signum();
                let sg = sigmoid(g);
                for i in 0..h {
                    gv[s * h + i] = sg * values[t][i];
                }
            }
            gated_normed.push(rmsnorm_1p(&gv, &nc, h, c.rms_norm_eps));
            gated.push(gv);
        }
        // Dilated causal depthwise conv (kernel k, dilation = ngram_size), then SiLU.
        let (cw, _) = self.ck.f32s(&format!("{p}.conv1d.weight"))?;
        let (k, dil) = (c.ple_conv_kernel_size, c.ngram_size);
        let out = (0..n_tok)
            .map(|t| {
                (0..hc * h)
                    .map(|ch| {
                        let mut acc = 0f32;
                        for j in 0..k {
                            let back = (k - 1 - j) * dil;
                            if t >= back {
                                acc += cw[ch * k + j] * gated_normed[t - back][ch];
                            }
                        }
                        gated[t][ch] + silu(acc)
                    })
                    .collect()
            })
            .collect();
        Ok(out)
    }

    // ------------------------------------------------ Gated DeltaNet

    fn gdn(&self, l: usize, xs: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        let c = &self.cfg;
        let p = format!("{P}.layers.{l}.linear_attn");
        let (nk, nv, dk, dv) = (c.linear_num_key_heads, c.linear_num_value_heads, c.linear_key_head_dim, c.linear_value_head_dim);
        let (kd, vd) = (nk * dk, nv * dv);
        let qkv = self.exl3(&format!("{p}.in_proj_qkv"), xs)?;
        let z = self.exl3(&format!("{p}.in_proj_z"), xs)?;
        let b = self.dense(&format!("{p}.in_proj_b.weight"), xs)?;
        let a = self.dense(&format!("{p}.in_proj_a.weight"), xs)?;
        let (cw, _) = self.ck.f32s(&format!("{p}.conv1d.weight"))?;
        let a_log = self.vec(&format!("{p}.A_log"))?;
        let dt_bias = self.vec(&format!("{p}.dt_bias"))?;
        let norm_w = self.vec(&format!("{p}.norm.weight"))?;
        let k = c.linear_conv_kernel_dim;
        let ch = 2 * kd + vd;
        let rep = nv / nk;
        let mut state = vec![0f32; nv * dk * dv]; // [head][dk][dv]
        let mut outs = vec![];
        for t in 0..xs.len() {
            // Causal depthwise conv over the mixed qkv channels, SiLU.
            let conv: Vec<f32> = (0..ch)
                .map(|cc| {
                    let mut acc = 0f32;
                    for j in 0..k {
                        let back = k - 1 - j;
                        if t >= back {
                            acc += cw[cc * k + j] * qkv[t - back][cc];
                        }
                    }
                    silu(acc)
                })
                .collect();
            let (q_all, rest) = conv.split_at(kd);
            let (k_all, v_all) = rest.split_at(kd);
            let mut core = vec![0f32; vd];
            state.par_chunks_mut(dk * dv).zip(core.par_chunks_mut(dv)).enumerate().for_each(|(hv, (st, out))| {
                let hk = hv / rep;
                let mut q = q_all[hk * dk..(hk + 1) * dk].to_vec();
                let mut kk = k_all[hk * dk..(hk + 1) * dk].to_vec();
                l2norm(&mut q);
                l2norm(&mut kk);
                let qs = 1.0 / (dk as f32).sqrt();
                for x in &mut q {
                    *x *= qs;
                }
                let v = &v_all[hv * dv..(hv + 1) * dv];
                let beta = sigmoid(b[t][hv]);
                let g = -a_log[hv].exp() * softplus(a[t][hv] + dt_bias[hv]);
                let decay = g.exp();
                for s in st.iter_mut() {
                    *s *= decay;
                }
                // kv_mem[j] = sum_i S[i][j] k[i]
                let mut delta = vec![0f32; dv];
                for j in 0..dv {
                    let mut m = 0f64;
                    for i in 0..dk {
                        m += st[i * dv + j] as f64 * kk[i] as f64;
                    }
                    delta[j] = (v[j] - m as f32) * beta;
                }
                for i in 0..dk {
                    for j in 0..dv {
                        st[i * dv + j] += kk[i] * delta[j];
                    }
                }
                for j in 0..dv {
                    let mut o = 0f64;
                    for i in 0..dk {
                        o += st[i * dv + j] as f64 * q[i] as f64;
                    }
                    out[j] = o as f32;
                }
            });
            // Gated RMSNorm per value head (sigmoid gate), then out_proj below.
            let mut normed = vec![0f32; vd];
            for hv in 0..nv {
                let n = rmsnorm_plain(&core[hv * dv..(hv + 1) * dv], &norm_w, c.rms_norm_eps);
                for j in 0..dv {
                    let zz = z[t][hv * dv + j];
                    normed[hv * dv + j] = n[j] * if c.output_gate_type == "silu" { silu(zz) } else { sigmoid(zz) };
                }
            }
            outs.push(normed);
        }
        self.exl3(&format!("{p}.out_proj"), &outs)
    }

    // ------------------------------------------------ QSA attention

    fn attention(&self, l: usize, xs: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        let c = &self.cfg;
        let p = format!("{P}.layers.{l}.self_attn");
        let (nh, nkv, hd) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
        let rot = (hd as f64 * c.rope_parameters.partial_rotary_factor) as usize;
        let theta = c.rope_parameters.rope_theta;
        let qg = self.exl3(&format!("{p}.q_proj"), xs)?;
        let kp = self.exl3(&format!("{p}.k_proj"), xs)?;
        let vp = self.exl3(&format!("{p}.v_proj"), xs)?;
        let qn_w = self.vec(&format!("{p}.q_norm.weight"))?;
        let kn_w = self.vec(&format!("{p}.k_norm.weight"))?;
        let t_len = xs.len();
        let mut qs = vec![]; // [t][head][hd]
        let mut gates = vec![];
        let mut ks = vec![];
        let mut vs = vec![];
        for t in 0..t_len {
            let mut q = vec![0f32; nh * hd];
            let mut g = vec![0f32; nh * hd];
            for hh in 0..nh {
                let base = hh * 2 * hd;
                let mut qh = rmsnorm_1p(&qg[t][base..base + hd], &qn_w, hd, c.rms_norm_eps);
                rope(&mut qh, t, rot, theta);
                q[hh * hd..(hh + 1) * hd].copy_from_slice(&qh);
                g[hh * hd..(hh + 1) * hd].copy_from_slice(&qg[t][base + hd..base + 2 * hd]);
            }
            let mut k = vec![0f32; nkv * hd];
            for kh in 0..nkv {
                let mut kv = rmsnorm_1p(&kp[t][kh * hd..(kh + 1) * hd], &kn_w, hd, c.rms_norm_eps);
                rope(&mut kv, t, rot, theta);
                k[kh * hd..(kh + 1) * hd].copy_from_slice(&kv);
            }
            qs.push(q);
            gates.push(g);
            ks.push(k);
            vs.push(vp[t].clone());
        }
        let selected = self.qsa_select(l, xs)?;
        let scale = 1.0 / (hd as f64).sqrt();
        let group = nh / nkv;
        let outs: Vec<Vec<f32>> = (0..t_len)
            .into_par_iter()
            .map(|t| {
                let sel = &selected[t];
                let mut out = vec![0f32; nh * hd];
                for hh in 0..nh {
                    let kh = hh / group;
                    let q = &qs[t][hh * hd..(hh + 1) * hd];
                    let scores: Vec<f64> =
                        sel.iter().map(|&j| dot(q, &ks[j][kh * hd..(kh + 1) * hd]) as f64 * scale).collect();
                    let mx = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    let ws: Vec<f64> = scores.iter().map(|s| (s - mx).exp()).collect();
                    let z: f64 = ws.iter().sum();
                    for d in 0..hd {
                        let mut acc = 0f64;
                        for (w, &j) in ws.iter().zip(sel) {
                            acc += w * vs[j][kh * hd + d] as f64;
                        }
                        out[hh * hd + d] = (acc / z) as f32 * sigmoid(gates[t][hh * hd + d]);
                    }
                }
                out
            })
            .collect();
        self.exl3(&format!("{p}.o_proj"), &outs)
    }

    /// Token indices each query attends to: top `budget/ratio` blocks of `ratio` tokens by the indexer, plus the
    /// incomplete tail block. With ≤ budget visible tokens every block is selected (dense).
    fn qsa_select(&self, l: usize, xs: &[Vec<f32>]) -> Result<Vec<Vec<usize>>> {
        let c = &self.cfg;
        let t_len = xs.len();
        if c.indexer_budget == 0 || t_len <= c.indexer_budget {
            // Every complete block is selected and the tail is always included: dense causal attention.
            return Ok((0..t_len).map(|t| (0..=t).collect()).collect());
        }
        let ratio = c.indexer_compress_ratio;
        let block_topk = c.indexer_budget / ratio;
        let p = format!("{P}.layers.{l}.self_attn.indexer");
        let (ih, ihd) = (c.indexer_n_heads, c.indexer_head_dim);
        ensure!(c.indexer_kv_heads == 1, "one indexer kv head");
        let rot = (ihd as f64 * c.rope_parameters.partial_rotary_factor) as usize;
        let theta = c.rope_parameters.rope_theta;
        let qk = self.exl3(&format!("{p}.index_qk_proj"), xs)?;
        let qn_w = self.vec(&format!("{p}.q_layernorm.weight"))?;
        let kn_w = self.vec(&format!("{p}.k_layernorm.weight"))?;
        let qs: Vec<Vec<f32>> = (0..t_len)
            .map(|t| {
                let mut q = vec![];
                for hh in 0..ih {
                    let mut qh = rmsnorm_1p(&qk[t][hh * ihd..(hh + 1) * ihd], &qn_w, ihd, c.rms_norm_eps);
                    rope(&mut qh, t, rot, theta);
                    q.extend(qh);
                }
                q
            })
            .collect();
        let raw_k: Vec<&[f32]> = (0..t_len).map(|t| &qk[t][ih * ihd..(ih + 1) * ihd]).collect();
        // Block keys: mean of the block's raw keys, RMSNorm, RoPE at the block's first position.
        let n_blocks = t_len / ratio;
        let block_keys: Vec<Vec<f32>> = (0..n_blocks)
            .map(|b| {
                let mut m = vec![0f32; ihd];
                for t in b * ratio..(b + 1) * ratio {
                    for d in 0..ihd {
                        m[d] += raw_k[t][d];
                    }
                }
                for d in &mut m {
                    *d /= ratio as f32;
                }
                let mut k = rmsnorm_1p(&m, &kn_w, ihd, c.rms_norm_eps);
                rope(&mut k, b * ratio, rot, theta);
                k
            })
            .collect();
        let scale = 1.0 / (ihd as f32).sqrt();
        Ok((0..t_len)
            .into_par_iter()
            .map(|t| {
                let complete = (t + 1) / ratio;
                let mut sel = vec![];
                if complete > 0 {
                    let mut scored: Vec<(f32, usize)> = (0..complete)
                        .map(|b| {
                            let s: f32 = (0..ih).map(|hh| dot(&qs[t][hh * ihd..(hh + 1) * ihd], &block_keys[b]).max(0.0)).sum();
                            (s * scale, b)
                        })
                        .collect();
                    // torch.topk: highest scores; ties broken towards the lower index here (see SPEC risk note).
                    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
                    let mut blocks: Vec<usize> = scored.iter().take(block_topk.min(complete)).map(|x| x.1).collect();
                    blocks.sort_unstable();
                    for b in blocks {
                        sel.extend(b * ratio..(b + 1) * ratio);
                    }
                }
                sel.extend(complete * ratio..=t);
                sel
            })
            .collect())
    }

    // ------------------------------------------------ MoE

    fn moe(&self, l: usize, xs: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        let c = &self.cfg;
        let p = format!("{P}.layers.{l}.mlp");
        let logits = self.dense(&format!("{p}.gate.weight"), xs)?;
        let mut routes: Vec<Vec<(usize, f32)>> = vec![];
        for lg in &logits {
            let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let ex: Vec<f64> = lg.iter().map(|v| ((v - mx) as f64).exp()).collect();
            let z: f64 = ex.iter().sum();
            let mut idx: Vec<usize> = (0..c.num_experts).collect();
            idx.sort_by(|&a, &b| ex[b].partial_cmp(&ex[a]).unwrap().then(a.cmp(&b)));
            let top: Vec<usize> = idx[..c.num_experts_per_tok].to_vec();
            let s: f64 = top.iter().map(|&e| ex[e] / z).sum();
            routes.push(top.iter().map(|&e| (e, (ex[e] / z / s) as f32)).collect());
        }
        let mut out = vec![vec![0f32; c.hidden_size]; xs.len()];
        // Group tokens by expert so each expert is decoded once.
        let mut by_expert: BTreeMap<usize, Vec<(usize, f32)>> = BTreeMap::new();
        for (t, r) in routes.iter().enumerate() {
            for &(e, w) in r {
                by_expert.entry(e).or_default().push((t, w));
            }
        }
        for (e, users) in &by_expert {
            let rows: Vec<Vec<f32>> = users.iter().map(|(t, _)| xs[*t].clone()).collect();
            let y = self.swiglu(&format!("{p}.experts.{e}"), &rows)?;
            for ((t, w), yy) in users.iter().zip(y) {
                for (o, v) in out[*t].iter_mut().zip(yy) {
                    *o += w * v;
                }
            }
        }
        let shared = self.swiglu(&format!("{p}.shared_expert"), xs)?;
        let sg = self.dense(&format!("{p}.shared_expert_gate.weight"), xs)?;
        for t in 0..xs.len() {
            let g = sigmoid(sg[t][0]);
            for (o, v) in out[t].iter_mut().zip(&shared[t]) {
                *o += g * v;
            }
        }
        Ok(out)
    }

    fn swiglu(&self, p: &str, xs: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        let g = self.exl3(&format!("{p}.gate_proj"), xs)?;
        let u = self.exl3(&format!("{p}.up_proj"), xs)?;
        let a: Vec<Vec<f32>> = g.iter().zip(&u).map(|(g, u)| g.iter().zip(u).map(|(a, b)| silu(*a) * b).collect()).collect();
        self.exl3(&format!("{p}.down_proj"), &a)
    }
}

/// N-gram table rows of every position. History: `ngram_size - 1` EOS tokens before the sequence, shifts don't cross
/// an EOS (segments), ids = (t₀·m₀ ⊕ t₋₁·m₁ ⊕ …) mod the head's prime + the head's offset.
pub fn ngram_rows(c: &Config, table: &NgramTable, tokens: &[u32]) -> Vec<Vec<u64>> {
    let n_ctx = c.ngram_size - 1;
    let eos = c.eos_token_id as u64;
    let hist: Vec<u64> = std::iter::repeat_n(eos, n_ctx).chain(tokens.iter().map(|&t| t as u64)).collect();
    // Segment start: one past the last EOS strictly before each position.
    let mut seg_start = vec![0usize; hist.len()];
    let mut last_eos: isize = -1;
    for (i, &t) in hist.iter().enumerate() {
        seg_start[i] = (last_eos + 1) as usize;
        if t == eos {
            last_eos = i as isize;
        }
    }
    let shifted = |i: usize, s: usize| -> u64 {
        if s == 0 {
            return hist[i];
        }
        if i >= s && i - seg_start[i] >= s { hist[i - s] } else { eos }
    };
    let m = &table.layer_multipliers;
    (n_ctx..hist.len())
        .map(|i| {
            let mut ids = Vec::with_capacity(n_ctx * c.heads_per_ngram);
            for ng in 2..=c.ngram_size {
                let mut mixed = shifted(i, 0).wrapping_mul(m[0]);
                for pos in 1..ng {
                    mixed ^= shifted(i, pos).wrapping_mul(m[pos]);
                }
                for hd in 0..c.heads_per_ngram {
                    let head = (ng - 2) * c.heads_per_ngram + hd;
                    ids.push(mixed % table.head_vocab_sizes[head] + table.head_offsets[head]);
                }
            }
            ids
        })
        .collect()
}

/// N-gram table rows of position `i` of `tokens` only (same rule as `ngram_rows`, without rescanning the sequence).
pub fn ngram_rows_at(c: &Config, table: &NgramTable, tokens: &[u32], i: usize) -> Vec<u64> {
    let eos = c.eos_token_id as u64;
    let n_ctx = c.ngram_size - 1;
    // Token at shift s from position i, or EOS when it would cross an EOS (segment start) or the sequence start,
    // which the reference pads with n_ctx EOS tokens.
    let shifted = |s: usize| -> u64 {
        if s == 0 {
            return tokens[i] as u64;
        }
        if s > i {
            return eos;
        }
        // Any EOS strictly before i within the last s positions starts a new segment.
        if (i - s..i).any(|j| tokens[j] as u64 == eos) {
            // The shifted token itself may be that EOS only if no later EOS intervenes; matches the reference:
            // valid iff i - segment_start >= s, segment_start = last EOS before i + 1.
            let last = (i - s..i).rev().find(|&j| tokens[j] as u64 == eos).unwrap();
            if i - (last + 1) >= s { tokens[i - s] as u64 } else { eos }
        } else {
            tokens[i - s] as u64
        }
    };
    let _ = n_ctx;
    let m = &table.layer_multipliers;
    let mut ids = Vec::with_capacity((c.ngram_size - 1) * c.heads_per_ngram);
    for ng in 2..=c.ngram_size {
        let mut mixed = shifted(0).wrapping_mul(m[0]);
        for pos in 1..ng {
            mixed ^= shifted(pos).wrapping_mul(m[pos]);
        }
        for hd in 0..c.heads_per_ngram {
            let head = (ng - 2) * c.heads_per_ngram + hd;
            ids.push(mixed % table.head_vocab_sizes[head] + table.head_offsets[head]);
        }
    }
    ids
}

fn add_rows(hs: &mut [Vec<f32>], out: &[Vec<f32>]) {
    for (x, o) in hs.iter_mut().zip(out) {
        for (v, d) in x.iter_mut().zip(o) {
            *v += d;
        }
    }
}

fn inject_into(hs: &mut [Vec<f32>], out: &[Vec<f32>], inject: &[Vec<f32>], h: usize) {
    for ((x, o), w) in hs.iter_mut().zip(out).zip(inject) {
        for (s, ws) in w.iter().enumerate() {
            for i in 0..h {
                x[s * h + i] += o[i] * ws;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> Config {
        serde_json::from_value(serde_json::json!({
            "hidden_size": 2560, "num_hidden_layers": 1, "layer_types": ["linear_attention"], "hc_count": 4, "hc_lowrank": 320,
            "rms_norm_eps": 1e-6, "head_dim": 256, "num_attention_heads": 24, "num_key_value_heads": 2, "indexer_budget": 2048,
            "indexer_compress_ratio": 4, "indexer_head_dim": 128, "indexer_n_heads": 4, "indexer_kv_heads": 1,
            "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_num_key_heads": 16, "linear_num_value_heads": 48,
            "linear_value_head_dim": 128, "num_experts": 512, "num_experts_per_tok": 10, "moe_intermediate_size": 640,
            "vocab_size": 248320, "eos_token_id": 9, "ngram_size": 3, "heads_per_ngram": 8, "ple_embed_dim": 2560,
            "ple_conv_kernel_size": 4, "ple_layer_ids": [2], "rope_parameters": {"rope_theta": 1e7, "partial_rotary_factor": 0.25},
            "output_gate_type": "sigmoid"
        }))
        .unwrap()
    }

    #[test]
    fn incremental_ngram_ids_match_full() {
        let c = cfg();
        let t = NgramTable {
            file: NgSrc::Raw(File::open("/dev/null").unwrap()),
            sparse: std::sync::Arc::new(BTreeMap::new()),
            complete: vec![],
            row_dim: 160,
            head_vocab_sizes: (0..16).map(|h| 20_000_003 + 2 * h as u64).collect(),
            head_offsets: (0..16).map(|h| h as u64 * 20_000_100).collect(),
            layer_multipliers: vec![12_345_678_901, 98_765_432_109, 55_555_555_555],
            ahead: Default::default(),
            reader: None,
            warm: Default::default(),
        };
        // EOS (9) in a few places, including at the start and twice in a row.
        let toks: Vec<u32> = vec![9, 5, 7, 9, 9, 3, 4, 8, 9, 1, 2, 6, 6, 9, 0, 11];
        let full = ngram_rows(&c, &t, &toks);
        for i in 0..toks.len() {
            assert_eq!(ngram_rows_at(&c, &t, &toks, i), full[i], "position {i}");
        }
    }
}
