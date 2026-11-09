//! Constrained decoding (WORKPLAN 1.3): `response_format` (JSON object / JSON schema) and `tool_choice`
//! (`required`, a named function) become a Lark grammar for llguidance; its token mask is applied to the logits before
//! every sample (host-side for now; GPU-side masks come with WORKPLAN 2.4). Speculative decoding needs nothing special:
//! each verified row is masked with the grammar state after the rows before it, and drafts the mask rules out are
//! simply rejected.
//!
//! Tool calls use the model's Qwen3-Coder XML format (as rendered by its chat template):
//! `<tool_call>\n<function=NAME>\n<parameter=P>\nVALUE\n</parameter>\n...</function>\n</tool_call>`, string values
//! raw, other values JSON. When the prompt ends inside `<think>`, the grammar first lets the model reason freely up to
//! `</think>`.

use anyhow::{anyhow, Result};
use llguidance::api::TopLevelGrammar;
use llguidance::{Matcher, ParserFactory};
use serde_json::Value;
use std::sync::Arc;

/// Built once per server (the token trie over the vocabulary takes a moment).
pub struct GrammarFactory {
    factory: ParserFactory,
    /// Added tokens the grammars refer to by id (`</think>`, `<tool_call>`, `</tool_call>` are single added tokens;
    /// llguidance doesn't match them as text).
    pub toks: SpecialToks,
}

/// Grammar pieces for the model's added tokens: `<[id]>` when the token exists, the literal text otherwise.
#[derive(Clone, Debug, Default)]
pub struct SpecialToks {
    pub think_end: Option<u32>,
    pub call_start: Option<u32>,
    pub call_end: Option<u32>,
}

impl SpecialToks {
    fn piece(id: Option<u32>, text: &str) -> String {
        match id {
            Some(i) => format!("<[{i}]>"),
            None => lit(text),
        }
    }
}

impl GrammarFactory {
    /// `tokenizer_json`: the model's tokenizer.json bytes; `n_vocab`: logits width; `eos`: ids that end a reply.
    pub fn new(tokenizer_json: &[u8], n_vocab: usize, eos: &[u32]) -> Result<GrammarFactory> {
        let mut bt = toktrie_hf_tokenizers::ByteTokenizer::from_json_bytes(tokenizer_json)?;
        bt.set_eos_tokens(eos);
        let env = bt.into_tok_env(Some(n_vocab))?;
        let mut factory = ParserFactory::new_simple(&env)?;
        factory.set_stderr_log_level(0);
        let j: Value = serde_json::from_slice(tokenizer_json)?;
        let added = |t: &str| {
            j["added_tokens"].as_array().and_then(|a| a.iter().find(|x| x["content"] == t)).and_then(|x| x["id"].as_u64()).map(|x| x as u32)
        };
        let toks = SpecialToks { think_end: added("</think>"), call_start: added("<tool_call>"), call_end: added("</tool_call>") };
        Ok(GrammarFactory { factory, toks })
    }

    pub fn constraint(&self, lark: &str) -> Result<Constraint> {
        let parser = self.factory.create_parser(TopLevelGrammar::from_lark(lark.to_owned()))?;
        let m = Matcher::new(Ok(parser));
        if let Some(e) = m.get_error() {
            return Err(anyhow!("grammar: {e}"));
        }
        Ok(Constraint { m })
    }
}

/// One request's grammar state.
pub struct Constraint {
    m: Matcher,
}

impl Constraint {
    /// Set every token the grammar doesn't allow next to -inf.
    pub fn mask(&mut self, logits: &mut [f32]) -> Result<()> {
        let v = self.m.compute_mask_or_eos().map_err(|e| anyhow!("grammar mask: {e}"))?;
        for (i, l) in logits.iter_mut().enumerate() {
            if !v.is_allowed(i as u32) {
                *l = f32::NEG_INFINITY;
            }
        }
        Ok(())
    }

    /// Advance the grammar by an emitted token.
    pub fn commit(&mut self, tok: u32) -> Result<()> {
        self.m.consume_token(tok).map_err(|e| anyhow!("grammar: token {tok} rejected: {e}"))
    }
}

/// What a request asks to constrain.
pub struct Spec<'a> {
    pub toks: SpecialToks,
    pub in_reasoning: bool,
    pub response_format: Option<&'a Value>,
    pub tools: Option<&'a Value>,
    pub tool_choice: Option<&'a Value>,
    pub parallel_tool_calls: bool,
}

fn lit(s: &str) -> String {
    serde_json::to_string(s).unwrap()
}

/// JSON schema of a `response_format`, or None for plain text.
fn response_schema(rf: &Value) -> Result<Option<Value>> {
    match rf.get("type").and_then(|t| t.as_str()) {
        None | Some("text") => Ok(None),
        Some("json_object") => Ok(Some(serde_json::json!({"type": "object"}))),
        Some("json_schema") => {
            let js = rf.get("json_schema").ok_or_else(|| anyhow!("response_format.json_schema missing"))?;
            Ok(Some(js.get("schema").cloned().unwrap_or_else(|| serde_json::json!({"type": "object"}))))
        }
        Some(t) => Err(anyhow!("unsupported response_format type {t}")),
    }
}

fn is_string_schema(s: &Value) -> bool {
    match s.get("type") {
        Some(Value::String(t)) => t == "string",
        Some(Value::Array(a)) => a.iter().all(|t| t == "string"),
        _ => s.get("enum").and_then(|e| e.as_array()).is_some_and(|e| !e.is_empty() && e.iter().all(|v| v.is_string())),
    }
}

/// Lark rules for one tool's call; returns the call rule's name.
fn tool_rules(i: usize, tool: &Value, toks: &SpecialToks, rules: &mut Vec<String>) -> Result<String> {
    let f = tool.get("function").unwrap_or(tool);
    let name = f.get("name").and_then(|n| n.as_str()).ok_or_else(|| anyhow!("tool without a name"))?;
    let params = f.get("parameters");
    let props = params.and_then(|p| p.get("properties")).and_then(|p| p.as_object());
    let required: Vec<&str> = params
        .and_then(|p| p.get("required"))
        .and_then(|r| r.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_str()).collect())
        .unwrap_or_default();
    let mut body = vec![];
    match props {
        Some(props) if !props.is_empty() => {
            for (j, (p, schema)) in props.iter().enumerate() {
                let head = lit(&format!("<parameter={p}>\n"));
                let rule = format!("p_{i}_{j}");
                if let Some(e) = schema.get("enum").and_then(|e| e.as_array()).filter(|_| is_string_schema(schema)) {
                    let alts: Vec<String> = e.iter().filter_map(|v| v.as_str()).map(|s| lit(&format!("{s}\n</parameter>\n"))).collect();
                    rules.push(format!("{rule}: {head} ({})", alts.join(" | ")));
                } else if is_string_schema(schema) {
                    rules.push(format!("{rule}: {head} v_{i}_{j}"));
                    rules.push(format!("v_{i}_{j}[lazy]: /(.|\\n)*\\n<\\/parameter>\\n/"));
                } else {
                    rules.push(format!("{rule}: {head} j_{i}_{j} {}", lit("\n</parameter>\n")));
                    rules.push(format!("j_{i}_{j}: %json {}", serde_json::to_string(schema)?));
                }
                body.push(if required.contains(&p.as_str()) { rule } else { format!("{rule}?") });
            }
        }
        _ => {
            // No schema: any parameters, raw values.
            rules.push(format!("pa_{i}: \"<parameter=\" /[A-Za-z0-9_.\\-]+/ \">\\n\" va_{i}"));
            rules.push(format!("va_{i}[lazy]: /(.|\\n)*\\n<\\/parameter>\\n/"));
            body.push(format!("pa_{i}*"));
        }
    }
    let rule = format!("call_{i}");
    rules.push(format!(
        "{rule}: {} {} {} {} {}",
        SpecialToks::piece(toks.call_start, "<tool_call>"),
        lit(&format!("\n<function={name}>\n")),
        body.join(" "),
        lit("</function>\n"),
        SpecialToks::piece(toks.call_end, "</tool_call>")
    ));
    Ok(rule)
}

/// The Lark grammar for a request, or None when nothing is constrained (`tool_choice` auto/none and no
/// `response_format`).
pub fn grammar(spec: &Spec) -> Result<Option<String>> {
    let schema = match spec.response_format {
        Some(rf) => response_schema(rf)?,
        None => None,
    };
    let tools: Vec<&Value> = spec.tools.and_then(|t| t.as_array()).map(|a| a.iter().collect()).unwrap_or_default();
    // tool_choice: "auto" (default) / "none" / "required" / {"type":"function","function":{"name":..}}.
    let (force_calls, only): (bool, Option<String>) = match spec.tool_choice {
        Some(Value::String(s)) if s == "required" || s == "any" => (true, None),
        Some(Value::Object(o)) => {
            let n = o.get("function").and_then(|f| f.get("name")).or_else(|| o.get("name")).and_then(|n| n.as_str());
            match n {
                Some(n) => (true, Some(n.to_owned())),
                None => (false, None),
            }
        }
        _ => (false, None),
    };
    if !force_calls && schema.is_none() {
        return Ok(None);
    }
    let mut rules: Vec<String> = vec![];
    let mut alts: Vec<String> = vec![];
    if force_calls {
        let chosen: Vec<(usize, &Value)> = tools
            .iter()
            .enumerate()
            .filter(|(_, t)| {
                only.as_ref().is_none_or(|n| t.get("function").unwrap_or(t).get("name").and_then(|x| x.as_str()) == Some(n.as_str()))
            })
            .map(|(i, t)| (i, *t))
            .collect();
        if chosen.is_empty() {
            return Err(anyhow!("tool_choice names a function that isn't in tools (or tools is empty)"));
        }
        let mut calls = vec![];
        for (i, t) in chosen {
            calls.push(tool_rules(i, t, &spec.toks, &mut rules)?);
        }
        rules.push(format!("call: {}", calls.join(" | ")));
        if spec.parallel_tool_calls && only.is_none() {
            rules.push("calls: call (\"\\n\" call)*".into());
        } else {
            rules.push("calls: call".into());
        }
        alts.push("calls".into());
    } else if let Some(s) = schema {
        rules.push(format!("json_body: %json {}", serde_json::to_string(&s)?));
        alts.push("json_body".into());
    }
    let body = alts.join(" | ");
    let start = if spec.in_reasoning {
        rules.push("think_text: /(.|\\n)*/".into());
        rules.push("ws: /[ \\t\\r\\n]*/".into());
        format!("start: think_text {} ws ({body})", SpecialToks::piece(spec.toks.think_end, "</think>"))
    } else {
        format!("start: {body}")
    };
    let mut g = vec![start];
    g.extend(rules);
    Ok(Some(g.join("\n") + "\n"))
}

pub type SharedFactory = Arc<GrammarFactory>;

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn spec<'a>(rf: Option<&'a Value>, tools: Option<&'a Value>, tc: Option<&'a Value>, think: bool) -> Spec<'a> {
        Spec { toks: SpecialToks::default(), in_reasoning: think, response_format: rf, tools, tool_choice: tc, parallel_tool_calls: true }
    }

    #[test]
    fn grammar_shapes() {
        assert!(grammar(&spec(None, None, None, true)).unwrap().is_none());
        let rf = json!({"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object", "properties": {"a": {"type": "integer"}}}}});
        let g = grammar(&spec(Some(&rf), None, None, true)).unwrap().unwrap();
        assert!(g.starts_with("start: think_text \"</think>\" ws (json_body)"), "{g}");
        let tools = json!([{"type": "function", "function": {"name": "read", "parameters": {"type": "object",
            "properties": {"path": {"type": "string"}, "lines": {"type": "integer"}}, "required": ["path"]}}}]);
        let tc = json!("required");
        let g = grammar(&spec(None, Some(&tools), Some(&tc), false)).unwrap().unwrap();
        assert!(g.contains("p_0_0 p_0_1?"), "{g}");
        let named = json!({"type": "function", "function": {"name": "nope"}});
        assert!(grammar(&spec(None, Some(&tools), Some(&named), false)).is_err());
    }

    /// End to end with the real tokenizer (set BESPOKE_TEST_TOKENIZER to a tokenizer.json): grammars compile and a
    /// well-formed reply passes token by token.
    #[test]
    fn real_tokenizer() {
        let Ok(path) = std::env::var("BESPOKE_TEST_TOKENIZER") else { return };
        let bytes = std::fs::read(&path).unwrap();
        let f = GrammarFactory::new(&bytes, 248320, &[248046, 248044]).unwrap();
        let tk = tokenizers::Tokenizer::from_bytes(&bytes).unwrap();
        let tools = json!([{"type": "function", "function": {"name": "read", "parameters": {"type": "object",
            "properties": {"path": {"type": "string"}, "lines": {"type": "integer"}}, "required": ["path"]}}}]);
        let tc = json!("required");
        let mut sp = spec(None, Some(&tools), Some(&tc), true);
        sp.toks = f.toks.clone();
        let g = grammar(&sp).unwrap().unwrap();
        let mut c = f.constraint(&g).unwrap();
        let reply = "Let me look.\n</think>\n\n<tool_call>\n<function=read>\n<parameter=path>\nsrc/main.rs\n</parameter>\n<parameter=lines>\n40\n</parameter>\n</function>\n</tool_call>";
        let ids = tk.encode(reply, false).unwrap().get_ids().to_vec();
        let mut l = vec![0f32; 248320];
        for &t in &ids {
            l.iter_mut().for_each(|x| *x = 0.0);
            c.mask(&mut l).unwrap();
            assert!(l[t as usize].is_finite(), "token {t} ({:?}) masked", tk.decode(&[t], false));
            c.commit(t).unwrap();
        }
        // After the call only the end of the reply is allowed.
        l.iter_mut().for_each(|x| *x = 0.0);
        c.mask(&mut l).unwrap();
        assert!(l[248046].is_finite());
        // EOS ids plus "\n" (a parallel call may follow).
        assert!(l.iter().filter(|x| x.is_finite()).count() <= 3, "only EOS / newline after a complete call");
        // JSON object response.
        let rf = json!({"type": "json_object"});
        let g = grammar(&spec(Some(&rf), None, None, false)).unwrap().unwrap();
        let mut c = f.constraint(&g).unwrap();
        for &t in tk.encode("{\"a\": 1}", false).unwrap().get_ids() {
            l.iter_mut().for_each(|x| *x = 0.0);
            c.mask(&mut l).unwrap();
            assert!(l[t as usize].is_finite());
            c.commit(t).unwrap();
        }
    }
}
