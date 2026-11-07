//! Serving layer of Bespoke-Infer: text (tokenizer, chat template), output parsing (reasoning, tool calls), sampling,
//! and the OpenAI-compatible server (DESIGN §7). Backend-independent: engines plug in through [`Backend`].

pub mod parse;
pub mod sampler;
pub mod server;
pub mod text;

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
    /// Consume several tokens; return logits after the last. Engines override this with a batched prefill.
    fn prefill(&mut self, tokens: &[u32]) -> anyhow::Result<Vec<f32>> {
        let mut l = vec![];
        for &t in tokens {
            l = self.step(t)?;
        }
        Ok(l)
    }
}
