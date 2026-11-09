//! Core SDK, serving side: the core end of the shell ↔ core contract (DESIGN 1b.1). A core implements [`Backend`]
//! (one sequence, token by token; everything else optional with defaults) and calls [`contract::run`]. This crate
//! provides the canonical OpenAI chat endpoint (plus `/v1/completions` and the llama.cpp extras), `/health` with the
//! loading stage, `/capabilities`, `/metrics`, cancellation on client disconnect, the speculative decoding loop, the
//! multi-conversation prompt cache, constrained decoding (llguidance), output parsing (reasoning, tool calls) and the
//! Strata engine protocol. Client dialects are the shell's job; requests here are the canonical subset (lenient).
//! Merged from the old `crates/serve` (P0.1, 2026-11-09).

pub mod constrain;
pub mod contract;
pub mod llamacpp;
pub mod parse;
pub mod prompt_cache;
pub mod request;
pub mod server;
pub mod strata;

/// Sampling (CPU sampler) and text (tokenizer, chat template) are the SDK crates.
pub use bespoke_sdk_sample as sampler;
pub use bespoke_sdk_tokenize as text;

/// What the server needs from an inference engine: one sequence, token by token (M0).
pub trait Backend {
    /// Forget the sequence.
    fn reset(&mut self) -> anyhow::Result<()>;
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
    /// Speculative decoding: max drafts per round (0: not supported, the default).
    fn spec_k(&self) -> usize {
        0
    }
    /// Draft up to `k` tokens to follow `last` (the next token to be fed). May return fewer (or none).
    fn draft(&mut self, _last: u32, _k: usize) -> anyhow::Result<Vec<u32>> {
        Ok(vec![])
    }
    /// One draft's candidate logits (top-k (token, logit) pairs) to follow `prev`, `offset` drafts into the chain;
    /// None when drafting is unavailable right now. Used for speculative sampling (temperature > 0).
    fn draft_topk(&mut self, _prev: u32, _offset: usize) -> anyhow::Result<Option<Vec<(u32, f32)>>> {
        Ok(None)
    }
    /// Feed `toks` as one batched step; logits after each of them.
    fn verify(&mut self, toks: &[u32]) -> anyhow::Result<Vec<Vec<f32>>> {
        toks.iter().map(|&t| self.step(t)).collect()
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
