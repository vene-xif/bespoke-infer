//! `Model`: one Sage sequence on one Vulkan device. Load, step, prefill, snapshot / restore.
//!
//! Settings are generic inference settings, never model-specific names (owner's rule for launchers).

use anyhow::Result;
use bespoke_model::flashnext::Config;
use bespoke_model::Checkpoint;
use bespoke_vulkan::sage::SagePipeline;
use std::path::Path;

/// Load and residency settings.
#[derive(Clone, Debug)]
pub struct Opts {
    /// Vulkan device name filter (`6900`, `580`, `580#1` for the second identical card).
    pub device: String,
    /// Expert bytes kept in VRAM, GiB. The rest of the experts stay in host memory and are read zero-copy.
    pub expert_gib: f64,
    /// Context length in tokens.
    pub ctx: usize,
    /// Routing counts (layers x experts): the hottest experts take the VRAM slots first.
    pub counts: Option<Vec<Vec<f64>>>,
    /// Multi-stage placement `device:l0-l1:expert_gib`, comma separated. None = one device holds everything.
    pub stages: Option<String>,
}

impl Default for Opts {
    fn default() -> Self {
        Opts { device: String::new(), expert_gib: 10.0, ctx: 65_536, counts: None, stages: None }
    }
}

/// A Sage A1.5 model resident on one device (or a pipeline of stages), with one live sequence.
pub struct Model<'a> {
    pub cfg: Config,
    eng: SagePipeline<'a>,
}

impl<'a> Model<'a> {
    /// Load the checkpoint directory `dir`; `ck` must outlive the model (the pipeline borrows it).
    pub fn load(ck: &'a Checkpoint, dir: &Path, o: Opts) -> Result<Model<'a>> {
        let cfg = Config::load(dir)?;
        let expert_bytes = (o.expert_gib * (1u64 << 30) as f64) as usize;
        let eng = SagePipeline::build(ck, &cfg, &o.device, expert_bytes, o.ctx, o.counts, o.stages.as_deref())?;
        Ok(Model { cfg, eng })
    }

    /// One line per stage: device, layer range, experts VRAM / host.
    pub fn describe(&self) -> String {
        self.eng.describe()
    }

    /// Dispatches per decode step (the last token's command buffer).
    pub fn dispatches(&self) -> usize {
        self.eng.dispatches()
    }

    /// Per-pipeline GPU time `(name, ms, dispatches)`, descending. Populated when `BESPOKE_PROF=1`.
    pub fn profile(&self) -> Vec<(&'static str, f64, usize)> {
        self.eng.profile()
    }

    pub fn reset(&mut self) {
        self.eng.reset();
    }

    pub fn tokens(&self) -> &[u32] {
        self.eng.tokens()
    }

    /// Consume one token at the next position; returns its logits.
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>> {
        self.eng.step(token)
    }

    /// Consume `tokens` with the prefill path; returns the last row's logits.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.eng.prefill(tokens)
    }

    /// Checkpoint the recurrent state at the current position.
    pub fn snapshot(&mut self) -> Result<()> {
        self.eng.snapshot()
    }

    /// The last stage carries an MTP draft head.
    pub fn has_mtp(&self) -> bool {
        self.eng.has_mtp()
    }

    /// One MTP draft step at `pos`: logits for the next token, from the head plus its own KV.
    pub fn mtp_step(&mut self, tok: u32, pos: usize) -> Result<Vec<f32>> {
        self.eng.mtp_step(tok, pos)
    }

    /// One verify pass over T ≤ 8 rows: each row's greedy token, plus the last row's logits.
    pub fn prefill_verify(&mut self, tokens: &[u32]) -> Result<(Vec<u32>, Vec<f32>)> {
        self.eng.prefill_verify(tokens)
    }

    /// Bring the MTP head's KV level with positions `pos0 .. pos0+rows` of the last prefill.
    pub fn mtp_fill(&mut self, pos0: usize, rows: usize) -> Result<()> {
        self.eng.mtp_fill(pos0, rows)
    }

    /// Chained draft step: the head's logits and its own output hidden.
    pub fn mtp_step_h(&mut self, tok: u32, pos: usize, hidden: Option<&[f32]>) -> Result<(Vec<f32>, Vec<f32>)> {
        self.eng.mtp_step_h(tok, pos, hidden)
    }

    /// Save / reload the recurrent state (speculation rewind).
    pub fn state_save(&mut self) -> Result<()> {
        self.eng.state_save()
    }

    pub fn state_load(&mut self) -> Result<()> {
        self.eng.state_load()
    }

    pub fn truncate(&mut self, pos: usize) {
        self.eng.truncate(pos)
    }

    /// Roll back to the newest checkpoint at a position <= `max_pos` that prefixes `prompt`.
    pub fn restore(&mut self, prompt: &[u32], max_pos: usize) -> Result<usize> {
        self.eng.restore(prompt, max_pos)
    }
}
