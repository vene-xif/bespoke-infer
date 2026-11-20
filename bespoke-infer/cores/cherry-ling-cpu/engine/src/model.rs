//! `Model`: one Ling-3.0-tiny (`bailingmoe3`) sequence on CPU (CHERRY Ryzen 5 5500, AVX2).
//! Skeleton for `docs/LING-CORE-PLAN.md`: loads and validates the `i-quality` GGUF metadata and tensor map,
//! sizes KDA conv/recurrent state and MLA latent KV cache, and defines the `Backend`-compatible interface.

use anyhow::{bail, ensure, Result};
use bespoke_sdk_weights::gguf::Gguf;
use std::path::Path;

/// Attention block type for each of the 24 layers in `bailingmoe3`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerKind {
    /// Kimi Delta Attention (linear attention, 18 layers: all except 3, 7, 11, 15, 19, 23).
    Kda,
    /// Multi-head Latent Attention (6 layers: 3, 7, 11, 15, 19, 23).
    Mla,
}

/// Architecture hyperparameters verified from the `bailingmoe3` GGUF header.
#[derive(Clone, Debug)]
pub struct Config {
    pub n_layers: usize,
    pub hidden: usize,
    pub dense_inter: usize,
    pub n_heads: usize,
    pub kda_head_dim: usize,
    pub conv_kernel: usize,
    pub kda_lower_bound: f32,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub rope_dim: usize,
    pub qk_nope_dim: usize,
    pub v_head_dim: usize,
    pub n_experts: usize,
    pub n_experts_used: usize,
    pub n_expert_groups: usize,
    pub n_expert_groups_used: usize,
    pub moe_inter: usize,
    pub shared_inter: usize,
    pub routed_scale: f32,
    pub rms_eps: f32,
    pub rope_theta: f32,
    pub vocab_size: usize,
    pub max_ctx: usize,
    pub layers: Vec<LayerKind>,
}

impl Config {
    pub fn from_gguf(g: &Gguf) -> Result<Config> {
        let arch = g.arch().unwrap_or("");
        ensure!(arch == "bailingmoe3", "expected GGUF architecture bailingmoe3, got {arch:?}");
        let u = |k: &str, d: usize| g.meta_u64(k).map(|v| v as usize).unwrap_or(d);
        let f = |k: &str, d: f32| g.meta_f64(k).map(|v| v as f32).unwrap_or(d);

        let n_layers = u("bailingmoe3.block_count", 24);
        let mut layers = Vec::with_capacity(n_layers);
        for il in 0..n_layers {
            // In bailingmoe3, layers 3, 7, 11, 15, 19, 23 have full MLA attention; the rest are KDA.
            let is_mla = g.tensors.contains_key(&format!("blk.{il}.attn_kv_a_mqa.weight"));
            layers.push(if is_mla { LayerKind::Mla } else { LayerKind::Kda });
        }

        let kv_lora_rank = u("bailingmoe3.attention.kv_lora_rank", 512);
        let rope_dim = u("bailingmoe3.rope.dimension_count", 64);
        let key_len_mla = u("bailingmoe3.attention.key_length_mla", 192);

        Ok(Config {
            n_layers,
            hidden: u("bailingmoe3.embedding_length", 1536),
            dense_inter: u("bailingmoe3.feed_forward_length", 4608),
            n_heads: u("bailingmoe3.attention.head_count", 16),
            kda_head_dim: u("bailingmoe3.kda.head_dim", 128),
            conv_kernel: u("bailingmoe3.ssm.conv_kernel", 4),
            kda_lower_bound: f("bailingmoe3.kda.gate_lower_bound", -5.0),
            q_lora_rank: u("bailingmoe3.attention.q_lora_rank", 256),
            kv_lora_rank,
            rope_dim,
            qk_nope_dim: key_len_mla.saturating_sub(rope_dim),
            v_head_dim: u("bailingmoe3.attention.value_length_mla", 128),
            n_experts: u("bailingmoe3.expert_count", 128),
            n_experts_used: u("bailingmoe3.expert_used_count", 8),
            n_expert_groups: u("bailingmoe3.expert_group_count", 8),
            n_expert_groups_used: u("bailingmoe3.expert_group_used_count", 4),
            moe_inter: u("bailingmoe3.expert_feed_forward_length", 512),
            shared_inter: u("bailingmoe3.expert_shared_feed_forward_length", 512),
            routed_scale: f("bailingmoe3.expert_weights_scale", 2.5),
            rms_eps: f("bailingmoe3.attention.layer_norm_rms_epsilon", 1e-6),
            rope_theta: f("bailingmoe3.rope.freq_base", 6_000_000.0),
            vocab_size: u("bailingmoe3.vocab_size", 157_184),
            max_ctx: u("bailingmoe3.context_length", 131_072),
            layers,
        })
    }

    pub fn n_kda_layers(&self) -> usize {
        self.layers.iter().filter(|&&k| k == LayerKind::Kda).count()
    }

    pub fn n_mla_layers(&self) -> usize {
        self.layers.iter().filter(|&&k| k == LayerKind::Mla).count()
    }

    /// Cached latent floats per token per MLA layer (`kv_lora_rank + rope_dim = 576`).
    pub fn mla_latent_dim(&self) -> usize {
        self.kv_lora_rank + self.rope_dim
    }
}

/// Engine runtime options.
#[derive(Clone, Debug)]
pub struct Opts {
    /// Context length in tokens (default 32,768 for Milestone 1).
    pub ctx: usize,
    /// Decode thread count (default 4 on Ryzen 5 5500; bandwidth-saturated).
    pub threads: usize,
    /// Prefill / batch thread count (default 6 physical cores on Ryzen 5 5500).
    pub batch_threads: usize,
}

impl Default for Opts {
    fn default() -> Self {
        Opts { ctx: 32_768, threads: 4, batch_threads: 6 }
    }
}

/// Per-KDA-layer recurrent and short-conv state.
#[derive(Clone)]
pub struct KdaLayerState {
    /// Short conv history `(conv_kernel - 1) * 3 * (n_heads * kda_head_dim)` for `q, k, v`.
    pub conv: Vec<f32>,
    /// Recurrent state `n_heads * kda_head_dim * kda_head_dim` fp32 (`16 * 128 * 128 = 1 MiB`).
    pub s: Vec<f32>,
}

/// Per-MLA-layer compressed KV cache (`[ctx][kv_lora_rank + rope_dim]` f16 bits).
#[derive(Clone)]
pub struct MlaLayerCache {
    pub latent_f16: Vec<u16>,
}

/// A saved recurrent checkpoint at a token boundary (`pos`).
#[derive(Clone)]
struct Snapshot {
    pos: usize,
    tokens: Vec<u32>,
    kda: Vec<KdaLayerState>,
}

pub struct Model {
    pub gguf: Gguf,
    pub cfg: Config,
    pub opts: Opts,
    tokens: Vec<u32>,
    kda: Vec<KdaLayerState>,
    mla: Vec<MlaLayerCache>,
    snaps: Vec<Snapshot>,
}

impl Model {
    pub fn load(path: &Path, opts: Opts) -> Result<Model> {
        let gguf = Gguf::open_path(path)?;
        let cfg = Config::from_gguf(&gguf)?;
        Self::verify_tensors(&gguf, &cfg)?;

        let qkv_dim = cfg.n_heads * cfg.kda_head_dim;
        let conv_len = (cfg.conv_kernel.saturating_sub(1)) * 3 * qkv_dim;
        let s_len = cfg.n_heads * cfg.kda_head_dim * cfg.kda_head_dim;
        let latent_dim = cfg.mla_latent_dim();

        let mut kda = Vec::with_capacity(cfg.n_kda_layers());
        let mut mla = Vec::with_capacity(cfg.n_mla_layers());
        for &kind in &cfg.layers {
            match kind {
                LayerKind::Kda => kda.push(KdaLayerState {
                    conv: vec![0.0; conv_len],
                    s: vec![0.0; s_len],
                }),
                LayerKind::Mla => mla.push(MlaLayerCache {
                    latent_f16: vec![0u16; opts.ctx * latent_dim],
                }),
            }
        }

        Ok(Model { gguf, cfg, opts, tokens: Vec::new(), kda, mla, snaps: Vec::new() })
    }

    fn verify_tensors(g: &Gguf, cfg: &Config) -> Result<()> {
        for name in ["token_embd.weight", "output_norm.weight", "output.weight"] {
            g.info(name)?;
        }
        for il in 0..cfg.n_layers {
            g.info(&format!("blk.{il}.attn_norm.weight"))?;
            g.info(&format!("blk.{il}.attn_output.weight"))?;
            g.info(&format!("blk.{il}.ffn_norm.weight"))?;
            match cfg.layers[il] {
                LayerKind::Kda => {
                    for s in [
                        "attn_q.weight",
                        "attn_k.weight",
                        "attn_v.weight",
                        "ssm_f_a.weight",
                        "ssm_g_a.weight",
                        "ssm_beta.weight",
                        "ssm_a",
                        "ssm_dt.bias",
                        "ssm_conv1d_q.weight",
                        "ssm_conv1d_k.weight",
                        "ssm_conv1d_v.weight",
                        "ssm_norm.weight",
                    ] {
                        g.info(&format!("blk.{il}.{s}"))?;
                    }
                }
                LayerKind::Mla => {
                    for s in [
                        "attn_q_a.weight",
                        "attn_q_a_norm.weight",
                        "attn_q_b.weight",
                        "attn_kv_a_mqa.weight",
                        "attn_kv_a_norm.weight",
                        "attn_k_b.weight",
                        "attn_v_b.weight",
                        "attn_gate.weight",
                    ] {
                        g.info(&format!("blk.{il}.{s}"))?;
                    }
                }
            }
            if il == 0 {
                for s in ["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"] {
                    g.info(&format!("blk.0.{s}"))?;
                }
            } else {
                for s in [
                    "ffn_gate_inp.weight",
                    "exp_probs_b.bias",
                    "ffn_gate_exps.weight",
                    "ffn_up_exps.weight",
                    "ffn_down_exps.weight",
                    "ffn_gate_shexp.weight",
                    "ffn_up_shexp.weight",
                    "ffn_down_shexp.weight",
                ] {
                    g.info(&format!("blk.{il}.{s}"))?;
                }
            }
        }
        Ok(())
    }

    pub fn describe(&self) -> String {
        let kda_mb = (self.kda.iter().map(|s| (s.conv.len() + s.s.len()) * 4).sum::<usize>()) as f64 / (1024.0 * 1024.0);
        let mla_mb = (self.mla.iter().map(|c| c.latent_f16.len() * 2).sum::<usize>()) as f64 / (1024.0 * 1024.0);
        format!(
            "bailingmoe3: {}L ({} KDA + {} MLA), hidden={}, experts={}/top-{}+1, vocab={}, ctx={} (KDA state {:.1} MiB, MLA cache {:.1} MiB), threads={}/{}",
            self.cfg.n_layers,
            self.cfg.n_kda_layers(),
            self.cfg.n_mla_layers(),
            self.cfg.hidden,
            self.cfg.n_experts,
            self.cfg.n_experts_used,
            self.cfg.vocab_size,
            self.opts.ctx,
            kda_mb,
            mla_mb,
            self.opts.threads,
            self.opts.batch_threads,
        )
    }

    pub fn reset(&mut self) {
        self.tokens.clear();
        self.snaps.clear();
        for s in &mut self.kda {
            s.conv.fill(0.0);
            s.s.fill(0.0);
        }
    }

    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    pub fn step(&mut self, _token: u32) -> Result<Vec<f32>> {
        bail!("bespoke-ling-cpu: step() forward pass not yet implemented (Step 2 of docs/LING-CORE-PLAN.md)")
    }

    pub fn prefill(&mut self, _tokens: &[u32]) -> Result<Vec<f32>> {
        bail!("bespoke-ling-cpu: prefill() forward pass not yet implemented (Step 2 of docs/LING-CORE-PLAN.md)")
    }

    pub fn snapshot(&mut self) -> Result<()> {
        let pos = self.tokens.len();
        if self.snaps.last().is_some_and(|s| s.pos == pos) {
            return Ok(());
        }
        self.snaps.push(Snapshot { pos, tokens: self.tokens.clone(), kda: self.kda.clone() });
        Ok(())
    }

    pub fn checkpoints(&self) -> Vec<usize> {
        self.snaps.iter().map(|s| s.pos).collect()
    }

    pub fn restore(&mut self, prompt: &[u32], max_pos: usize) -> Result<usize> {
        if let Some(idx) = self
            .snaps
            .iter()
            .rposition(|s| s.pos <= max_pos && prompt.len() >= s.pos && prompt[..s.pos] == s.tokens[..])
        {
            let snap = self.snaps[idx].clone();
            self.tokens = snap.tokens;
            self.kda = snap.kda;
            self.snaps.truncate(idx + 1);
            return Ok(snap.pos);
        }
        self.reset();
        Ok(0)
    }
}
