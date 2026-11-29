//! Request normalization for the OpenAI-compatible endpoints (docs/MVP.md gap list 1.1): roles and content
//! parts the chat template doesn't know, thinking controls from the many client dialects, context limits.

use serde_json::{Map, Value};

/// Map client-only roles onto the template's (`developer` → `system`), extract inline images (in message/part
/// order — the order the chat template renders `content_image` parts, so the k-th extracted image belongs to the
/// k-th placeholder the template emits) and reject other media (video / audio) or images when `vision` is off.
/// Returns the messages to render plus the decoded image bytes.
pub fn normalize_messages(messages: &Value, vision: bool) -> Result<(Value, Vec<Vec<u8>>), String> {
    let Some(list) = messages.as_array() else { return Err("messages must be an array".into()) };
    let mut out = Vec::with_capacity(list.len());
    let mut images: Vec<Vec<u8>> = vec![];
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
                        Value::Object(Map::new())
                    } else {
                        let v = serde_json::from_str::<Value>(a).ok().and_then(|v| match v {
                            Value::Object(_) => Some(v),
                            // Unwrap double-encoded JSON strings from clients/histories.
                            Value::String(inner) => serde_json::from_str::<Value>(&inner).ok().filter(|v| v.is_object()),
                            _ => None,
                        });
                        v.unwrap_or_else(|| {
                            // Never leave a String for strict templates (e.g. Inkling's chat_template.jinja):
                            // preserve malformed/truncated historical arguments as {"_raw": ...}.
                            let mut m = Map::new();
                            m.insert("_raw".into(), Value::String(a.clone()));
                            Value::Object(m)
                        })
                    };
                    f["arguments"] = parsed;
                }
            }
        }
        if let Some(parts) = m.get("content").and_then(|c| c.as_array()) {
            for p in parts {
                let ty = p.get("type").and_then(|t| t.as_str()).unwrap_or("");
                let image = matches!(ty, "image" | "image_url" | "input_image")
                    || p.get("image_url").is_some()
                    || p.get("image").is_some();
                if image {
                    if !vision {
                        return Err("this model is served text-only: image inputs are not supported".into());
                    }
                    images.push(extract_image(p)?);
                } else if matches!(ty, "video" | "video_url" | "input_audio" | "audio") || p.get("video").is_some() {
                    return Err("video and audio inputs are not supported".into());
                }
            }
        }
        out.push(m);
    }
    Ok((Value::Array(out), images))
}

/// The bytes of an inline image part: an `image_url.url` data URL (chat dialect: `{"image_url": {"url": …}}`;
/// Responses dialect: `image_url` as a bare string). Remote URLs are not fetched (local-first server).
fn extract_image(p: &Value) -> Result<Vec<u8>, String> {
    let url = p
        .pointer("/image_url/url")
        .or_else(|| p.get("image_url"))
        .or_else(|| p.get("image"))
        .and_then(|v| v.as_str())
        .ok_or_else(|| "image part has no inline data URL (remote URLs are not fetched)".to_string())?;
    let rest = url.strip_prefix("data:").ok_or_else(|| format!("image URL must be a data URL: {}", url.chars().take(40).collect::<String>()))?;
    let (meta, b64) = rest.split_once(',').ok_or("malformed data URL")?;
    if !meta.starts_with("image/") {
        return Err(format!("data URL is not an image: {meta}"));
    }
    if !meta.ends_with(";base64") && !meta.ends_with(";BASE64") {
        return Err("data URL must be base64-encoded".into());
    }
    use base64::Engine as _;
    // clients occasionally send whitespace inside long payloads; the standard alphabet tolerates none of it
    let compact: String = b64.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    base64::engine::general_purpose::STANDARD
        .decode(&compact)
        .map_err(|e| format!("base64 image payload: {e}"))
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
        .map(|s| s.trim().to_ascii_lowercase());
    // Inkling's template also takes a numeric effort (a token budget): keep the JSON number when thinking is on.
    let effort_number = kw
        .get("reasoning_effort")
        .or_else(|| req.get("reasoning_effort"))
        .or_else(|| req.get("reasoning").and_then(|r| r.get("effort")))
        .filter(|v| v.is_number())
        .cloned();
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
            _ => match effort_number {
                Some(v) => {
                    kw.insert("reasoning_effort".into(), v);
                }
                None => {
                    kw.remove("reasoning_effort");
                }
            },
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
        let (m, imgs) = normalize_messages(&json!([{"role": "developer", "content": "be brief"}, {"role": "user", "content": [{"type": "text", "text": "hi"}]}]), true).unwrap();
        assert!(imgs.is_empty());
        assert_eq!(m[0]["role"], "system");
        assert_eq!(m[1]["content"][0]["text"], "hi");
        let (m, _) = normalize_messages(&json!([{"role": "assistant", "content": null, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{\"x\": 1}"}},
            {"id": "c2", "type": "function", "function": {"name": "g", "arguments": ""}}]}]), true).unwrap();
        assert_eq!(m[0]["tool_calls"][0]["function"]["arguments"]["x"], 1);
        assert!(m[0]["tool_calls"][1]["function"]["arguments"].is_object());
        let e = normalize_messages(&json!([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:"}}]}]), false);
        assert!(e.unwrap_err().contains("text-only"));
        let e = normalize_messages(&json!([{"role": "user", "content": [{"type": "audio"}]}]), true);
        assert!(e.unwrap_err().contains("audio"));
    }

    #[test]
    fn inline_images_extract_in_order() {
        use base64::Engine as _;
        let b64 = base64::engine::general_purpose::STANDARD.encode(b"PNG-bytes");
        let (m, imgs) = normalize_messages(
            &json!([
                {"role": "user", "content": [{"type": "text", "text": "look"}, {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{b64}")}}]},
                {"role": "user", "content": [{"type": "input_image", "image_url": format!("data:image/jpeg;base64,{b64}")}]}
            ]),
            true,
        )
        .unwrap();
        assert_eq!(imgs.len(), 2);
        assert_eq!(imgs[0], b"PNG-bytes");
        assert_eq!(m[0]["content"][1]["type"], "image_url");
        let e = normalize_messages(&json!([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://x/y.png"}}]}]), true);
        assert!(e.unwrap_err().contains("data URL"));
    }

    #[test]
    fn thinking_kwargs_inkling_normalizes_and_keeps_numeric_effort() {
        let _d = crate::DialectGuard::set(crate::parse::Dialect::Inkling);
        let k = thinking_kwargs(&json!({"reasoning_effort": "  HIGH  "}), true);
        assert_eq!(k["enable_thinking"], true);
        assert_eq!(k["reasoning_effort"], "high");
        let k = thinking_kwargs(&json!({"chat_template_kwargs": {"reasoning_effort": 128}}), true);
        assert_eq!(k["enable_thinking"], true);
        assert_eq!(k["reasoning_effort"], 128);
        let k = thinking_kwargs(&json!({"reasoning": {"effort": 0.5}}), true);
        assert_eq!(k["reasoning_effort"], 0.5);
        let k = thinking_kwargs(&json!({"reasoning_effort": 7}), false);
        assert_eq!(k["enable_thinking"], false);
        assert_eq!(k["reasoning_effort"], "none");
    }

    #[test]
    fn thinking_dialects() {
        let _d = crate::DialectGuard::set(crate::parse::Dialect::Qwen);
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
