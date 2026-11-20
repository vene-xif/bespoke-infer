//! Tokenizer and chat template, matching Hugging Face `apply_chat_template` semantics (jinja2 with
//! `trim_blocks` / `lstrip_blocks`, `raise_exception`, `tojson`, Python string methods).
//! Moved from the old server (`crates/serve/src/text.rs`).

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

/// HF's `tojson`: `json.dumps(x, ensure_ascii=False, indent=indent)`, i.e. `", "` / `": "` separators (or Python's
/// indented layout) and no HTML escaping. minijinja's built-in escapes `'`, `<`, `>`, `&` as `\u00XX`, which changes
/// the tokens of tool schemas compared to what the model saw in training.
fn hf_tojson(value: minijinja::Value, kwargs: minijinja::value::Kwargs) -> std::result::Result<minijinja::Value, minijinja::Error> {
    let indent: Option<usize> = kwargs.get("indent")?;
    // ensure_ascii (Hy4's template passes False): output is never ASCII-escaped here, so it is accepted and ignored
    let _ensure_ascii: Option<bool> = kwargs.get("ensure_ascii")?;
    kwargs.assert_all_used()?;
    let v = serde_json::to_value(&value).map_err(|e| minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, e.to_string()))?;
    let s = match indent {
        Some(n) => {
            let ind = " ".repeat(n);
            let mut buf = Vec::new();
            let mut ser = serde_json::Serializer::with_formatter(&mut buf, serde_json::ser::PrettyFormatter::with_indent(ind.as_bytes()));
            serde::Serialize::serialize(&v, &mut ser).map_err(|e| minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, e.to_string()))?;
            String::from_utf8(buf).unwrap()
        }
        None => py_json(&v),
    };
    Ok(minijinja::Value::from_safe_string(s))
}

/// Python's default `json.dumps` layout (separators `", "` and `": "`), non-ASCII kept as is.
fn py_json(v: &Value) -> String {
    match v {
        Value::Array(a) => format!("[{}]", a.iter().map(py_json).collect::<Vec<_>>().join(", ")),
        Value::Object(o) => format!("{{{}}}", o.iter().map(|(k, v)| format!("{}: {}", Value::String(k.clone()), py_json(v))).collect::<Vec<_>>().join(", ")),
        other => other.to_string(),
    }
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
        env.add_filter("tojson", hf_tojson);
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

#[cfg(test)]
mod tojson_tests {
    #[test]
    fn matches_python_json_dumps() {
        let t = super::ChatTemplate::from_source("{{ x | tojson }}|{{ x | tojson(indent=2) }}".into()).unwrap();
        let mut kw = serde_json::Map::new();
        kw.insert("x".into(), serde_json::json!({"d": "user's <b> & ł", "n": [1, 2.5, null, true]}));
        let out = t.render(&serde_json::json!([]), None, false, &kw).unwrap();
        // python3 -c 'import json; print(json.dumps(x, ensure_ascii=False))'
        assert_eq!(out.split('|').next().unwrap(), r#"{"d": "user's <b> & ł", "n": [1, 2.5, null, true]}"#);
        assert_eq!(out.split('|').nth(1).unwrap(), "{\n  \"d\": \"user's <b> & ł\",\n  \"n\": [\n    1,\n    2.5,\n    null,\n    true\n  ]\n}");
    }
}
