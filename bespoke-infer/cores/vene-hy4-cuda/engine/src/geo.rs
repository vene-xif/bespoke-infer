//! Hy4-Flash geometry from the GGUF metadata (`hy_v4_flash.*`, bespoke-infer/cores/vene-hy4-cuda/plans/hy4-core.md §1.2).

use anyhow::{anyhow, ensure, Result};
use bespoke_sdk_weights::gguf::{Gguf, Meta};

#[derive(Clone, Debug)]
pub struct Engram {
    /// the layers with an Engram module, in module order
    pub layers: Vec<usize>,
    pub ngram: usize,
    pub heads: usize,
    pub dim: usize,
    /// [modules][ngram]
    pub mult: Vec<u64>,
    /// [modules][cols]: each column's hash modulus (a prime) and row offset
    pub primes: Vec<u64>,
    pub offsets: Vec<u64>,
    /// token id → compressed id (negative: the token takes no lookups)
    pub token_map: Vec<i64>,
    /// the compressed id of the pad token (positions before the start, or a dead token)
    pub pad: u64,
    /// the table's rows (96 FP8 values each)
    pub rows: u64,
}

impl Engram {
    pub fn cols(&self) -> usize {
        (self.ngram - 1) * self.heads
    }
    pub fn module_of(&self, il: usize) -> Option<usize> {
        self.layers.iter().position(|&l| l == il)
    }
    /// The table rows of the token at `p` for module `e` (its `cols` columns), `toks` the sequence. None: the token
    /// takes no lookups (its rows count as zero).
    pub fn rows_of(&self, e: usize, toks: &[u32], p: usize, out: &mut [u64]) -> bool {
        let cid = |t: u32| -> i64 { self.token_map.get(t as usize).copied().unwrap_or(-1) };
        let n = self.ngram;
        let c0 = cid(toks[p]);
        let dead = c0 < 0;
        let mut t = [0u64; 8];
        t[0] = if dead { self.pad } else { c0 as u64 };
        for s in 1..n {
            let c = if p < s { -1 } else { cid(toks[p - s]) };
            t[s] = if c < 0 { self.pad } else { c as u64 };
        }
        let cols = self.cols();
        let mult = &self.mult[e * n..(e + 1) * n];
        let primes = &self.primes[e * cols..(e + 1) * cols];
        let offs = &self.offsets[e * cols..(e + 1) * cols];
        let mut rolling = t[0].wrapping_mul(mult[0]);
        for o in 1..n {
            rolling ^= t[o].wrapping_mul(mult[o]);
            for h in 0..self.heads {
                let col = (o - 1) * self.heads + h;
                out[col] = rolling % primes[col] + offs[col];
            }
        }
        !dead
    }
}

#[derive(Clone, Debug)]
pub struct Geo {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_vocab: usize,
    pub n_ff: usize,
    pub n_dense_lead: usize,
    pub n_expert: usize,
    pub n_used: usize,
    pub n_ff_exp: usize,
    pub n_lat: usize,
    pub w_scale: f32,
    pub w_norm: bool,
    pub limit: Vec<f32>,
    pub eps: f32,
    pub q_lora: usize,
    pub kv_lora: usize,
    pub k_mla: usize,
    pub v_mla: usize,
    pub rope: usize,
    pub rope_base: f32,
    pub rope_base_swa: f32,
    pub n_swa: usize,
    pub heads: Vec<usize>,
    pub swa: Vec<bool>,
    pub indexer: Vec<bool>,
    pub ix_heads: usize,
    pub ix_dim: usize,
    pub ix_top_k: usize,
    pub ix_kpool: usize,
    pub hc: usize,
    pub hc_eps: f32,
    pub hc_mag: f32,
    pub bos: u32,
    pub eos: u32,
    pub engram: Engram,
}

fn arr(g: &Gguf, k: &str) -> Result<Vec<Meta>> {
    match g.meta.get(k) {
        Some(Meta::Arr(v)) => Ok(v.clone()),
        _ => Err(anyhow!("GGUF metadata {k}: missing or not an array")),
    }
}
fn u(g: &Gguf, k: &str) -> Result<usize> {
    g.meta_u64(k).map(|v| v as usize).ok_or_else(|| anyhow!("GGUF metadata {k} missing"))
}
fn f(g: &Gguf, k: &str) -> Result<f32> {
    g.meta_f64(k).map(|v| v as f32).ok_or_else(|| anyhow!("GGUF metadata {k} missing"))
}
fn bools(v: &[Meta]) -> Vec<bool> {
    v.iter().map(|m| matches!(m, Meta::Bool(true)) || m.as_u64() == Some(1)).collect()
}
fn ints(v: &[Meta]) -> Vec<i64> {
    v.iter().map(|m| m.as_u64().map(|x| x as i64).or_else(|| if let Meta::I64(x) = m { Some(*x) } else { None }).unwrap_or(-1)).collect()
}

impl Geo {
    pub fn from_gguf(g: &Gguf) -> Result<Geo> {
        ensure!(g.arch() == Some("hy_v4_flash"), "GGUF architecture {:?}, want hy_v4_flash", g.arch());
        let p = "hy_v4_flash.";
        let k = |s: &str| format!("{p}{s}");
        let n_layer = u(g, &k("block_count"))?;
        let heads: Vec<usize> = ints(&arr(g, &k("attention.head_count"))?).into_iter().map(|x| x as usize).collect();
        let swa = bools(&arr(g, &k("attention.sliding_window_pattern"))?);
        let indexer = bools(&arr(g, &k("attention.indexer.types"))?);
        let limit: Vec<f32> = arr(g, &k("swiglu_clamp_exp"))?.iter().map(|m| m.as_f64().unwrap_or(0.0) as f32).collect();
        let token_map = ints(&arr(g, &k("engram.token_map"))?);
        let pad_tok = u(g, &k("engram.pad_token_id"))?;
        let pad = token_map[pad_tok];
        ensure!(pad >= 0, "Engram pad token {pad_tok} has no compressed id");
        let engram = Engram {
            layers: ints(&arr(g, &k("ple.layers"))?).into_iter().map(|x| x as usize).collect(),
            ngram: u(g, &k("ple.ngram_size"))?,
            heads: u(g, &k("ple.heads_per_ngram"))?,
            dim: u(g, &k("embedding_length_per_layer_input"))?,
            mult: ints(&arr(g, &k("ple.layer_multipliers"))?).into_iter().map(|x| x as u64).collect(),
            primes: ints(&arr(g, &k("ple.head_vocab_sizes"))?).into_iter().map(|x| x as u64).collect(),
            offsets: ints(&arr(g, &k("ple.head_offsets"))?).into_iter().map(|x| x as u64).collect(),
            token_map,
            pad: pad as u64,
            rows: 0,
        };
        let geo = Geo {
            n_layer,
            n_embd: u(g, &k("embedding_length"))?,
            n_vocab: u(g, &k("vocab_size"))?,
            n_ff: u(g, &k("feed_forward_length"))?,
            n_dense_lead: u(g, &k("leading_dense_block_count"))?,
            n_expert: u(g, &k("expert_count"))?,
            n_used: u(g, &k("expert_used_count"))?,
            n_ff_exp: u(g, &k("expert_feed_forward_length"))?,
            n_lat: u(g, &k("expert_latent_length"))?,
            w_scale: f(g, &k("expert_weights_scale"))?,
            w_norm: matches!(g.meta.get(&k("expert_weights_norm")), Some(Meta::Bool(true))),
            limit,
            eps: f(g, &k("attention.layer_norm_rms_epsilon"))?,
            q_lora: u(g, &k("attention.q_lora_rank"))?,
            kv_lora: u(g, &k("attention.kv_lora_rank"))?,
            k_mla: u(g, &k("attention.key_length_mla"))?,
            v_mla: u(g, &k("attention.value_length_mla"))?,
            rope: u(g, &k("rope.dimension_count"))?,
            rope_base: f(g, &k("rope.freq_base"))?,
            rope_base_swa: f(g, &k("rope.freq_base_swa"))?,
            n_swa: u(g, &k("attention.sliding_window"))?,
            heads,
            swa,
            indexer,
            ix_heads: u(g, &k("attention.indexer.head_count"))?,
            ix_dim: u(g, &k("attention.indexer.key_length"))?,
            ix_top_k: u(g, &k("attention.indexer.top_k"))?,
            ix_kpool: u(g, &k("attention.indexer.kpool"))?,
            hc: u(g, &k("hyper_connection.count"))?,
            hc_eps: f(g, &k("hyper_connection.epsilon"))?,
            hc_mag: f(g, &k("hyper_connection.magnitude"))?,
            bos: u(g, "tokenizer.ggml.bos_token_id")? as u32,
            eos: u(g, "tokenizer.ggml.eos_token_id")? as u32,
            engram,
        };
        ensure!(geo.heads.len() >= n_layer && geo.swa.len() >= n_layer && geo.indexer.len() >= n_layer, "per-layer arrays too short");
        ensure!(geo.kv_lora == 512 && geo.rope == 64, "the attention kernels take kv_lora 512 + rope 64");
        ensure!(geo.hc <= 8 && geo.n_used <= 16 && geo.ix_heads <= 16, "geometry outside the kernels' limits");
        Ok(geo)
    }
    pub fn nope(&self) -> usize {
        self.k_mla - self.rope
    }
    pub fn kv_row(&self) -> usize {
        self.kv_lora + self.rope
    }
    /// bytes of a q8 latent cache row (int8 latent, F16 scales, F16 rotated part, padded to 16)
    pub fn kv_q8_bytes(&self) -> usize {
        (self.kv_lora + self.kv_lora / 16 + 2 * self.rope + 15) / 16 * 16
    }
}

/// The Engram gate's key / query RMSNorm eps. Tencent's reference (vLLM hy_v4_flash engram.py) builds them as
/// nn.RMSNorm without an eps, so they take the activation dtype's machine eps: BF16's 0.0078125 in the BF16 release; the
/// lookup and value norms set FP32's explicitly. Default BF16's (H-015: KL vs the BF16 base 0.958 -> 0.454; Maya, with
/// FP32's, 0.965); HY4_ENGRAM_EPS_QK overrides.
/// The Engram value norm's eps (`unified_rmsnorm`): FP32's machine eps by default (vLLM); Tencent's eager reference
/// (transformers PR 50903, bare `nn.RMSNorm` on BF16 activations) implies BF16's, 0.0078125.
pub fn engram_eps_v() -> f32 {
    static V: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("HY4_ENGRAM_EPS_V").ok().and_then(|v| v.parse().ok()).unwrap_or(1.1920929e-07))
}
pub fn engram_eps_qk() -> f32 {
    static V: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    // FP32's machine eps (H-018: KL against an independent BF16 reference 0.545 vs 1.416 with BF16's 0.0078125, H-015's
    // choice, which was only measured against a llama.cpp base patched the same way)
    *V.get_or_init(|| std::env::var("HY4_ENGRAM_EPS_QK").ok().and_then(|v| v.parse().ok()).unwrap_or(1.1920929e-07))
}
