//! Tokenizer and chat template, matching Hugging Face `apply_chat_template` semantics (jinja2 with
//! `trim_blocks` / `lstrip_blocks`, `raise_exception`, `tojson`, Python string methods).

use anyhow::{anyhow, Context, Result};
use serde_json::Value;
use std::path::Path;

pub struct Tokenizer {
    inner: tokenizers::Tokenizer,
}

impl Tokenizer {
    pub fn open(model_dir: &Path) -> Result<Tokenizer> {
        let inner = tokenizers::Tokenizer::from_file(model_dir.join("tokenizer.json")).map_err(|e| anyhow!("tokenizer.json: {e}"))?;
        Ok(Tokenizer { inner })
    }

    /// Encode rendered chat text. Special tokens in the text (e.g. `<|im_start|>`) map to their ids; no BOS is added.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        Ok(self.inner.encode(text, false).map_err(|e| anyhow!("encode: {e}"))?.get_ids().to_vec())
    }

    /// Decode ids to text, keeping special tokens (the output parser needs `<think>`, `<tool_call>`).
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.inner.decode(ids, false).map_err(|e| anyhow!("decode: {e}"))
    }

    pub fn token_id(&self, s: &str) -> Option<u32> {
        self.inner.token_to_id(s)
    }
}

/// The model's chat template (or an override file).
pub struct ChatTemplate {
    env: minijinja::Environment<'static>,
    /// The template source (served by `/props`).
    pub source: String,
}

fn raise_exception(msg: String) -> std::result::Result<String, minijinja::Error> {
    Err(minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, msg))
}

impl ChatTemplate {
    /// Load `chat_template.jinja` from the model directory, or `chat_template` from tokenizer_config.json, or an
    /// explicit override file.
    pub fn open(model_dir: &Path, override_file: Option<&Path>) -> Result<ChatTemplate> {
        let src = match override_file {
            Some(f) => std::fs::read_to_string(f).with_context(|| format!("{}", f.display()))?,
            None => match std::fs::read_to_string(model_dir.join("chat_template.jinja")) {
                Ok(s) => s,
                Err(_) => {
                    let cfg: Value = serde_json::from_str(&std::fs::read_to_string(model_dir.join("tokenizer_config.json"))?)?;
                    cfg["chat_template"].as_str().ok_or_else(|| anyhow!("no chat template"))?.to_owned()
                }
            },
        };
        Self::from_source(src)
    }

    pub fn from_source(src: String) -> Result<ChatTemplate> {
        let mut env = minijinja::Environment::new();
        env.set_syntax(
            minijinja::syntax::SyntaxConfig::builder().trim_blocks(true).lstrip_blocks(true).build().map_err(|e| anyhow!("{e}"))?,
        );
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function("raise_exception", raise_exception);
        env.add_template_owned("chat", src.clone()).map_err(|e| anyhow!("chat template: {e}"))?;
        Ok(ChatTemplate { env, source: src })
    }

    /// Render `messages` (OpenAI format) with optional `tools` and extra template kwargs
    /// (`enable_thinking`, `reasoning_effort`, ...).
    pub fn render(&self, messages: &Value, tools: Option<&Value>, add_generation_prompt: bool, kwargs: &serde_json::Map<String, Value>) -> Result<String> {
        let mut ctx = serde_json::Map::new();
        ctx.insert("messages".into(), messages.clone());
        if let Some(t) = tools {
            ctx.insert("tools".into(), t.clone());
        }
        ctx.insert("add_generation_prompt".into(), Value::Bool(add_generation_prompt));
        for (k, v) in kwargs {
            ctx.insert(k.clone(), v.clone());
        }
        let t = self.env.get_template("chat").map_err(|e| anyhow!("{e}"))?;
        t.render(minijinja::Value::from(minijinja::value::Serde(&ctx))).map_err(|e| anyhow!("rendering chat template: {e:#}"))
    }
}
