//! Request normalization for the OpenAI-compatible endpoints (docs/MVP.md gap list 1.1): roles and content
//! parts the chat template doesn't know, thinking controls from the many client dialects, context limits.

use serde_json::{Map, Value};

/// Map client-only roles onto the template's (`developer` → `system`) and reject content the text-only
/// engine can't take (image / video / audio parts). Returns the messages to render.
pub fn normalize_messages(messages: &Value) -> Result<Value, String> {
    let Some(list) = messages.as_array() else { return Err("messages must be an array".into()) };
    let mut out = Vec::with_capacity(list.len());
    for m in list {
        let mut m = m.clone();
        if m.get("role").and_then(|r| r.as_str()) == Some("developer") {
            m["role"] = Value::String("system".into());
        }
        // OpenAI clients send tool-call arguments as a JSON string; the template iterates them as a mapping.
        if let Some(calls) = m.get_mut("tool_calls").and_then(|c| c.as_array_mut()) {
            for c in calls {
                let f = if c.get("function").is_some() { c.get_mut("function").unwrap() } else { c };
                if let Some(Value::String(a)) = f.get("arguments") {
                    let parsed = if a.trim().is_empty() {
                        Some(Value::Object(Map::new()))
                    } else {
                        serde_json::from_str::<Value>(a).ok().filter(|v| v.is_object())
                    };
                    if let Some(v) = parsed {
                        f["arguments"] = v;
                    }
                }
            }
        }
        if let Some(parts) = m.get("content").and_then(|c| c.as_array()) {
            for p in parts {
                let ty = p.get("type").and_then(|t| t.as_str()).unwrap_or("");
                let media = matches!(ty, "image" | "image_url" | "input_image" | "video" | "video_url" | "input_audio" | "audio")
                    || p.get("image_url").is_some()
                    || p.get("image").is_some()
                    || p.get("video").is_some();
                if media {
                    return Err("this model is served text-only: image, video and audio inputs are not supported".into());
                }
            }
        }
        out.push(m);
    }
    Ok(Value::Array(out))
}

/// The template's reasoning effort for a client value: `low`, `medium`, or `xhigh` (the template's top level).
/// `None` for values that turn thinking off.
fn template_effort(v: &str) -> Option<Option<&'static str>> {
    match v.trim().to_ascii_lowercase().as_str() {
        "none" | "off" | "disabled" | "false" => Some(None),
        "minimal" | "low" => Some(Some("low")),
        "medium" | "auto" | "default" => Some(Some("medium")),
        "high" | "max" | "xhigh" | "maximum" => Some(Some("xhigh")),
        _ => None,
    }
}

/// Template kwargs for thinking, from every dialect clients use: `chat_template_kwargs.{enable_thinking,
/// reasoning_effort}`, top-level `enable_thinking` (Qwen), `reasoning_effort` (OpenAI), `reasoning.effort` /
/// `reasoning.enabled` (OpenRouter-style) and `thinking.type` (Anthropic / DeepSeek-style). Explicit
/// `chat_template_kwargs` win. Unknown effort words are dropped (the template's default applies) instead of
/// letting the template raise.
pub fn thinking_kwargs(req: &Value, default_thinking: bool) -> Map<String, Value> {
    let mut kw = req.get("chat_template_kwargs").and_then(|v| v.as_object()).cloned().unwrap_or_default();
    let effort_word = kw
        .get("reasoning_effort")
        .and_then(|v| v.as_str())
        .or_else(|| req.get("reasoning_effort").and_then(|v| v.as_str()))
        .or_else(|| req.get("reasoning").and_then(|r| r.get("effort")).and_then(|v| v.as_str()))
        .map(str::to_owned);
    let effort = effort_word.as_deref().and_then(template_effort);
    let enabled = kw
        .get("enable_thinking")
        .and_then(|v| v.as_bool())
        .or_else(|| req.get("enable_thinking").and_then(|v| v.as_bool()))
        .or_else(|| req.get("reasoning").and_then(|r| r.get("enabled")).and_then(|v| v.as_bool()))
        .or_else(|| req.get("thinking").and_then(|t| t.get("type")).and_then(|v| v.as_str()).map(|t| t != "disabled"))
        .or_else(|| effort.map(|e| e.is_some()))
        .unwrap_or(default_thinking);
    kw.insert("enable_thinking".into(), Value::Bool(enabled));
    if crate::parse::dialect() == crate::parse::Dialect::Hy4 {
        // Hy4's template takes reasoning_effort high | max | no_think only (thinks at one level or not at all)
        let e = if !enabled { "no_think" } else if effort_word.as_deref() == Some("max") { "max" } else { "high" };
        kw.insert("reasoning_effort".into(), Value::String(e.into()));
        return kw;
    }
    if crate::parse::dialect() == crate::parse::Dialect::Inkling {
        // Inkling's template: reasoning_effort none | minimal | low | medium | high | xhigh | max (or a number)
        let ok = ["none", "minimal", "low", "medium", "high", "xhigh", "max"];
        match effort_word.as_deref() {
            _ if !enabled => {
                kw.insert("reasoning_effort".into(), Value::String("none".into()));
            }
            Some(w) if ok.contains(&w) => {
                kw.insert("reasoning_effort".into(), Value::String(w.into()));
            }
            _ => {
                kw.remove("reasoning_effort");
            }
        }
        return kw;
    }
    match effort {
        Some(Some(e)) if enabled => {
            kw.insert("reasoning_effort".into(), Value::String(e.into()));
        }
        _ => {
            kw.remove("reasoning_effort");
        }
    }
    kw
}

/// OpenAI-style context overflow message (Pi's overflow detector matches "exceeds model's maximum context
/// length (N)").
pub fn overflow_message(n_prompt: usize, n_ctx: usize) -> String {
    format!("Input length ({n_prompt}) exceeds model's maximum context length ({n_ctx}).")
}

/// Tokens a request may generate: the client's limit, clamped to what's left of the context. A few slots stay free
/// for the speculative verify rows that run ahead of the last accepted token.
pub fn clamp_max_tokens(requested: usize, n_prompt: usize, n_ctx: usize) -> usize {
    const SPEC_MARGIN: usize = 8;
    requested.min(n_ctx.saturating_sub(n_prompt + SPEC_MARGIN))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn developer_becomes_system_and_images_are_refused() {
        let m = normalize_messages(&json!([{"role": "developer", "content": "be brief"}, {"role": "user", "content": [{"type": "text", "text": "hi"}]}])).unwrap();
        assert_eq!(m[0]["role"], "system");
        assert_eq!(m[1]["content"][0]["text"], "hi");
        let m = normalize_messages(&json!([{"role": "assistant", "content": null, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{\"x\": 1}"}},
            {"id": "c2", "type": "function", "function": {"name": "g", "arguments": ""}}]}])).unwrap();
        assert_eq!(m[0]["tool_calls"][0]["function"]["arguments"]["x"], 1);
        assert!(m[0]["tool_calls"][1]["function"]["arguments"].is_object());
        let e = normalize_messages(&json!([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:"}}]}]));
        assert!(e.unwrap_err().contains("text-only"));
    }

    #[test]
    fn thinking_dialects() {
        // Strata's agent: chat_template_kwargs with "high" (the template only knows xhigh/medium/low).
        let k = thinking_kwargs(&json!({"chat_template_kwargs": {"enable_thinking": true, "reasoning_effort": "high"}}), true);
        assert_eq!(k["enable_thinking"], true);
        assert_eq!(k["reasoning_effort"], "xhigh");
        // OpenAI top-level effort none → off.
        let k = thinking_kwargs(&json!({"reasoning_effort": "none"}), true);
        assert_eq!(k["enable_thinking"], false);
        assert!(!k.contains_key("reasoning_effort"));
        // Qwen top-level enable_thinking.
        let k = thinking_kwargs(&json!({"enable_thinking": false}), true);
        assert_eq!(k["enable_thinking"], false);
        // OpenRouter-style reasoning object.
        let k = thinking_kwargs(&json!({"reasoning": {"effort": "low"}}), false);
        assert_eq!(k["enable_thinking"], true);
        assert_eq!(k["reasoning_effort"], "low");
        // Unknown word: dropped, default thinking.
        let k = thinking_kwargs(&json!({"reasoning_effort": "turbo"}), true);
        assert_eq!(k["enable_thinking"], true);
        assert!(!k.contains_key("reasoning_effort"));
        // Explicit kwargs off wins over a top-level effort.
        let k = thinking_kwargs(&json!({"chat_template_kwargs": {"enable_thinking": false}, "reasoning_effort": "high"}), true);
        assert_eq!(k["enable_thinking"], false);
    }

    #[test]
    fn overflow_and_clamp() {
        assert_eq!(overflow_message(70000, 65536), "Input length (70000) exceeds model's maximum context length (65536).");
        assert_eq!(clamp_max_tokens(5000, 1000, 65536), 5000);
        assert_eq!(clamp_max_tokens(5000, 65000, 65536), 528);
        assert_eq!(clamp_max_tokens(5000, 65535, 65536), 0);
    }
}
