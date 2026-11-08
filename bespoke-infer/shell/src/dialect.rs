//! Client dialects → the canonical strict OpenAI subset cores implement (DESIGN 1b.1). Thinking controls from every
//! dialect become `reasoning_effort` (none | low | medium | high); `developer` → `system`; `max_completion_tokens` →
//! `max_tokens`. Content the core may not support (images, ...) passes through: the core rejects by capability.
//! Mappings cribbed from the old server (crates/serve/src/request.rs).

use serde_json::Value;

/// Effort word → canonical level; None = not a recognised word.
fn effort_level(v: &str) -> Option<&'static str> {
    match v.trim().to_ascii_lowercase().as_str() {
        "none" | "off" | "disabled" | "false" => Some("none"),
        "minimal" | "low" => Some("low"),
        "medium" | "auto" | "default" => Some("medium"),
        "high" | "max" | "xhigh" | "maximum" => Some("high"),
        _ => None,
    }
}

/// Normalise `req` in place; returns the dialect fields that were rewritten (for the request log).
pub fn normalize(req: &mut Value, default_effort: &str) -> Vec<&'static str> {
    let mut seen = vec![];
    let Some(o) = req.as_object_mut() else { return seen };

    // Thinking: explicit template kwargs, Qwen's top-level flag, OpenAI effort, OpenRouter-style reasoning object,
    // Anthropic / DeepSeek-style thinking object. An explicit effort word wins over on / off flags.
    let mut kw = o.get("chat_template_kwargs").and_then(Value::as_object).cloned().unwrap_or_default();
    let word = kw
        .remove("reasoning_effort")
        .and_then(|v| v.as_str().map(str::to_owned))
        .inspect(|_| seen.push("chat_template_kwargs.reasoning_effort"))
        .or_else(|| o.get("reasoning_effort").and_then(Value::as_str).map(str::to_owned))
        .or_else(|| o.get("reasoning").and_then(|r| r.get("effort")).and_then(Value::as_str).map(str::to_owned).inspect(|_| seen.push("reasoning.effort")));
    let flag = kw
        .remove("enable_thinking")
        .and_then(|v| v.as_bool())
        .inspect(|_| seen.push("chat_template_kwargs.enable_thinking"))
        .or_else(|| o.get("enable_thinking").and_then(Value::as_bool).inspect(|_| seen.push("enable_thinking")))
        .or_else(|| o.get("reasoning").and_then(|r| r.get("enabled")).and_then(Value::as_bool).inspect(|_| seen.push("reasoning.enabled")))
        .or_else(|| o.get("thinking").and_then(|t| t.get("type")).and_then(Value::as_str).map(|t| t != "disabled").inspect(|_| seen.push("thinking.type")));
    let level = match (word.as_deref().and_then(effort_level), flag) {
        (Some(l), Some(false)) if l != "none" => "none",
        (Some(l), _) => l,
        (None, Some(false)) => "none",
        (None, _) => default_effort_level(default_effort),
    };
    for k in ["enable_thinking", "reasoning", "thinking"] {
        o.remove(k);
    }
    o.insert("reasoning_effort".into(), Value::String(level.into()));
    if kw.is_empty() {
        o.remove("chat_template_kwargs");
    } else {
        o.insert("chat_template_kwargs".into(), Value::Object(kw));
    }

    if let Some(v) = o.remove("max_completion_tokens") {
        seen.push("max_completion_tokens");
        o.entry("max_tokens").or_insert(v);
    }
    if let Some(Value::Array(msgs)) = o.get_mut("messages") {
        for m in msgs {
            if m.get("role").and_then(Value::as_str) == Some("developer") {
                m["role"] = Value::String("system".into());
                if !seen.contains(&"developer") {
                    seen.push("developer");
                }
            }
        }
    }
    seen
}

fn default_effort_level(d: &str) -> &'static str {
    effort_level(d).unwrap_or("medium")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn n(v: Value) -> Value {
        let mut v = v;
        normalize(&mut v, "medium");
        v
    }

    #[test]
    fn thinking_dialects() {
        assert_eq!(n(json!({}))["reasoning_effort"], "medium");
        assert_eq!(n(json!({"reasoning_effort": "high"}))["reasoning_effort"], "high");
        assert_eq!(n(json!({"reasoning_effort": "minimal"}))["reasoning_effort"], "low");
        assert_eq!(n(json!({"chat_template_kwargs": {"enable_thinking": false}}))["reasoning_effort"], "none");
        assert_eq!(n(json!({"enable_thinking": false}))["reasoning_effort"], "none");
        assert_eq!(n(json!({"reasoning": {"effort": "low"}}))["reasoning_effort"], "low");
        assert_eq!(n(json!({"thinking": {"type": "disabled"}}))["reasoning_effort"], "none");
        assert_eq!(n(json!({"thinking": {"type": "enabled"}}))["reasoning_effort"], "medium");
        let v = n(json!({"chat_template_kwargs": {"enable_thinking": true, "custom": 1}}));
        assert_eq!(v["chat_template_kwargs"], json!({"custom": 1}));
        assert!(v.get("thinking").is_none());
    }

    #[test]
    fn roles_and_limits() {
        let v = n(json!({"messages": [{"role": "developer", "content": "x"}], "max_completion_tokens": 5}));
        assert_eq!(v["messages"][0]["role"], "system");
        assert_eq!(v["max_tokens"], 5);
    }
}
