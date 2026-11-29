//! Core SDK, serving side: the core end of the shell ↔ core contract (DESIGN 1b.1). A core implements [`Backend`]
//! (one sequence, token by token; everything else optional with defaults) and calls [`contract::run`]. This crate
//! provides the canonical OpenAI chat endpoint (plus `/v1/completions` and the llama.cpp extras), `/health` with the
//! loading stage, `/capabilities`, `/metrics`, cancellation on client disconnect, the speculative decoding loop, the
//! multi-conversation prompt cache, constrained decoding (llguidance) and output parsing (reasoning, tool calls).
//! Client dialects are the shell's job; requests here are the canonical subset (lenient).
//! Merged from the old `crates/serve` (P0.1, 2026-11-09).

pub mod constrain;
pub mod contract;
pub mod llamacpp;
pub mod lookup;
pub mod parse;
pub mod prompt_cache;
pub mod request;
pub mod server;

/// Sampling (CPU sampler) and text (tokenizer, chat template) are the SDK crates.
pub use bespoke_sdk_sample as sampler;
pub use bespoke_sdk_tokenize as text;

/// What the server needs from an inference engine: one sequence, token by token (M0).
/// A saved checkpoint's bytes, possibly in backend-owned memory (W1 step 7: the CUDA core keeps them in a pinned
/// arena it DMAs to and from). The prompt cache stores, spills (`write_to`) and hands them back for import.
pub trait CheckpointBlob: Send {
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Every byte, in order (disk spill, contiguous fallback).
    fn write_to(&self, w: &mut dyn std::io::Write) -> std::io::Result<()>;
    fn as_any(&self) -> &dyn std::any::Any;
    /// Positions this checkpoint can resume from (in-prompt checkpoints, N.3e); empty = only its own end.
    fn points(&self) -> Vec<usize> {
        vec![]
    }
}

impl CheckpointBlob for Vec<u8> {
    fn len(&self) -> usize {
        Vec::len(self)
    }
    fn write_to(&self, w: &mut dyn std::io::Write) -> std::io::Result<()> {
        w.write_all(self)
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

pub trait Backend {
    /// Forget the sequence.
    fn reset(&mut self) -> anyhow::Result<()>;
    /// Engine-specific counters for the job just finished, printed under its `job:` line (e.g. KV streaming).
    fn job_report(&mut self) -> Option<String> {
        None
    }
    /// Consume `token` at the next position; return logits for the following position.
    fn step(&mut self, token: u32) -> anyhow::Result<Vec<f32>>;
    /// Tokens consumed so far (the cached prefix).
    fn tokens(&self) -> &[u32];
    /// Checkpoint the state at the current position (engines with recurrent layers; default: unsupported).
    fn snapshot(&mut self) -> anyhow::Result<()> {
        Ok(())
    }
    /// Roll back to the latest checkpoint at a position <= `max_pos` that is a prefix of `prompt`; return that
    /// position, or 0 after a reset when there is none. Default: reset.
    fn restore(&mut self, _prompt: &[u32], _max_pos: usize) -> anyhow::Result<usize> {
        self.reset()?;
        Ok(0)
    }
    /// Positions of the engine's state checkpoints for the current sequence (multi-conversation prompt cache).
    fn checkpoints(&self) -> Vec<usize> {
        vec![]
    }
    /// Serialize the sequence state at checkpoint `pos` (a prefix of `tokens()`); None when unsupported.
    fn export_checkpoint(&mut self, _pos: usize) -> anyhow::Result<Option<Vec<u8>>> {
        Ok(None)
    }
    /// Load a state written by `export_checkpoint`; the sequence becomes `tokens` (its length is the state's position).
    fn import_checkpoint(&mut self, _tokens: &[u32], _data: &[u8]) -> anyhow::Result<()> {
        anyhow::bail!("checkpoint import not supported")
    }
    /// Prefill `tokens` with state checkpoints after the first `cks[i]` of them (ascending); returns the last row's
    /// logits. Default: prefill to each checkpoint, snapshot, then the rest (one pass per segment). Engines that can
    /// checkpoint mid-pass override it (one pass, W1 step 7).
    fn prefill_ckpt(&mut self, tokens: &[u32], cks: &[usize]) -> anyhow::Result<Vec<f32>> {
        let mut prev = 0;
        for &ck in cks {
            if ck > prev {
                self.prefill(&tokens[prev..ck])?;
            }
            self.snapshot()?;
            prev = ck;
        }
        self.prefill(&tokens[prev..])
    }
    /// Bytes `export_checkpoint_blob(pos)` will produce, when known (the cache makes room first).
    fn checkpoint_bytes(&mut self, _pos: usize) -> Option<usize> {
        None
    }
    /// As `export_checkpoint`, into storage the backend chooses (e.g. pinned memory it can DMA to). Default: a Vec.
    fn export_checkpoint_blob(&mut self, pos: usize) -> anyhow::Result<Option<Box<dyn CheckpointBlob>>> {
        Ok(self.export_checkpoint(pos)?.map(|v| Box::new(v) as Box<dyn CheckpointBlob>))
    }
    /// As `import_checkpoint`, from any blob (a backend recognises its own by downcasting). Default: contiguous bytes.
    fn import_checkpoint_blob(&mut self, tokens: &[u32], blob: &dyn CheckpointBlob) -> anyhow::Result<()> {
        if let Some(v) = blob.as_any().downcast_ref::<Vec<u8>>() {
            return self.import_checkpoint(tokens, v);
        }
        let mut v = Vec::with_capacity(blob.len());
        blob.write_to(&mut v)?;
        self.import_checkpoint(tokens, &v)
    }
    /// Speculative decoding: max drafts per round (0: not supported, the default).
    fn spec_k(&self) -> usize {
        0
    }
    /// Draft up to `k` tokens to follow `last` (the next token to be fed). May return fewer (or none).
    fn draft(&mut self, _last: u32, _k: usize) -> anyhow::Result<Vec<u32>> {
        Ok(vec![])
    }
    /// Exactly `n` greedy drafts, no confidence cut (BESPOKE_SPEC_T_CYCLE benches on the greedy path).
    fn draft_exact(&mut self, last: u32, n: usize) -> anyhow::Result<Vec<u32>> {
        self.draft(last, n)
    }
    /// One draft's candidate logits (top-k (token, logit) pairs) to follow `prev`, `offset` drafts into the chain;
    /// None when drafting is unavailable right now. Used for speculative sampling (temperature > 0).
    fn draft_topk(&mut self, _prev: u32, _offset: usize) -> anyhow::Result<Option<Vec<(u32, f32)>>> {
        Ok(None)
    }
    /// The last `draft_topk` step's top-1 probability under the full softmax of the drafter's head (Strata's
    /// confidence measure), when the backend computed it; None: only the top-32 estimate is available.
    fn draft_conf(&mut self) -> Option<f32> {
        None
    }
    /// The draft chain ended with `last` (a verify row no `draft_topk` call was given): read its inputs ahead.
    fn draft_end(&mut self, _last: u32) {}
    /// Feed `toks` as one batched step; logits after each of them.
    fn verify(&mut self, toks: &[u32]) -> anyhow::Result<Vec<Vec<f32>>> {
        toks.iter().map(|&t| self.step(t)).collect()
    }
    /// As `verify`, returning each row's top-32 (token, logit) pairs, descending, instead of the full logits (sampling
    /// candidates computed on the device, N.3); None: unsupported (the caller falls back to `verify`).
    fn verify_cands(&mut self, _toks: &[u32]) -> anyhow::Result<Option<Vec<Vec<(u32, f32)>>>> {
        Ok(None)
    }
    /// Keep only the first `keep` tokens of the last `verify`.
    fn accept(&mut self, _keep: usize) -> anyhow::Result<()> {
        Ok(())
    }
    /// Consume several tokens; return logits after the last. Engines override this with a batched prefill.
    fn prefill(&mut self, tokens: &[u32]) -> anyhow::Result<Vec<f32>> {
        let mut l = vec![];
        for &t in tokens {
            l = self.step(t)?;
        }
        Ok(l)
    }
}

#[cfg(test)]
/// Serializes tests that change the process-wide parser dialect, and restores it on drop.
pub(crate) struct DialectGuard {
    _old: crate::parse::Dialect,
    _lock: std::sync::MutexGuard<'static, ()>,
}

#[cfg(test)]
impl DialectGuard {
    pub(crate) fn set(d: crate::parse::Dialect) -> Self {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let held = LOCK.lock().unwrap();
        let old = crate::parse::dialect();
        crate::parse::set_dialect(d);
        Self { _old: old, _lock: held }
    }
}

#[cfg(test)]
impl Drop for DialectGuard {
    fn drop(&mut self) {
        crate::parse::set_dialect(self._old);
    }
}
