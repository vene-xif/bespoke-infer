//! Constrained decoding (WORKPLAN 1.3): `response_format` (JSON object / JSON schema) and `tool_choice`
//! (`required`, a named function, and `auto` lazily) become a Lark grammar for llguidance; its token mask is applied to the logits before
//! every sample (host-side for now; GPU-side masks come with WORKPLAN 2.4). Speculative decoding needs nothing special:
//! each verified row is masked with the grammar state after the rows before it, and drafts the mask rules out are
//! simply rejected.
//!
//! Tool calls use the model's Qwen3-Coder XML format (as rendered by its chat template):
//! `<tool_call>\n<function=NAME>\n<parameter=P>\nVALUE\n</parameter>\n...</function>\n</tool_call>`, string values
//! raw, other values JSON. When the prompt ends inside `<think>`, the grammar first lets the model reason freely up to
//! `</think>`.
//!
//! `tool_choice: auto` (with tools, no `response_format`) is *lazy* (llama.cpp's lazy-grammar idea, WORKPLAN Q1): the
//! constraint stays dormant — no mask, no cost — through free text and reasoning, and is entered when the model emits
//! the `<tool_call>` token after reasoning; from there only well-formed calls of the declared tools (then the end of
//! the reply) are allowed.

use anyhow::{anyhow, Result};
use llguidance::api::TopLevelGrammar;
use llguidance::{Matcher, ParserFactory};
use serde_json::{json, Value};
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
    /// the token that starts tool calls (Qwen `<tool_call>`, Hy4 the list wrapper `<tool_calls:opensource>`): the lazy
    /// grammar's trigger and what `tool_choice: none` bans
    pub call_start: Option<u32>,
    pub call_end: Option<u32>,
    /// Hy4 markup (`hy4` set): one call `<tool_call:opensource>` … `</tool_call:opensource>`, arguments as
    /// `<arg_key:opensource>`k`</arg_key:opensource><arg_value:opensource>`v`</arg_value:opensource>`
    pub hy4: Option<Hy4Toks>,
    /// Ling markup (`ling` set): `<tool_call>NAME` (`\n<arg_key>`k`</arg_key>\n<arg_value>`v`</arg_value>`)* `\n</tool_call>`
    /// (GLM-4.7 style, as Ling's chat template renders calls; the markers are single added tokens)
    pub ling: Option<LingToks>,
    /// Inkling markup (`inkling` set): a reply is message bodies each opened by a content-kind marker
    /// (`<|content_thinking|>`, `<|content_text|>`, `<|content_invoke_tool_json|>`) and closed by
    /// `<|end_message|>`. `parse::feed_inkling` discards output outside those markers, so a grammar that
    /// doesn't emit the envelope produces an empty reply (LOG L-013: `response_format` JSON came back empty).
    pub inkling: Option<InklingToks>,
}

#[derive(Clone, Debug, Default)]
pub struct LingToks {
    pub key_start: Option<u32>,
    pub key_end: Option<u32>,
    pub val_start: Option<u32>,
    pub val_end: Option<u32>,
}

#[derive(Clone, Debug, Default)]
pub struct InklingToks {
    pub content_text: Option<u32>,
    pub content_thinking: Option<u32>,
    pub invoke_tool: Option<u32>,
    pub end_message: Option<u32>,
}

#[derive(Clone, Debug, Default)]
pub struct Hy4Toks {
    pub one_start: Option<u32>,
    pub one_end: Option<u32>,
    pub key_start: Option<u32>,
    pub key_end: Option<u32>,
    pub val_start: Option<u32>,
    pub val_end: Option<u32>,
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
        let toks = if added("</think:opensource>").is_some() {
            SpecialToks {
                think_end: added("</think:opensource>"),
                call_start: added("<tool_calls:opensource>"),
                call_end: added("</tool_calls:opensource>"),
                hy4: Some(Hy4Toks {
                    one_start: added("<tool_call:opensource>"),
                    one_end: added("</tool_call:opensource>"),
                    key_start: added("<arg_key:opensource>"),
                    key_end: added("</arg_key:opensource>"),
                    val_start: added("<arg_value:opensource>"),
                    val_end: added("</arg_value:opensource>"),
                }),
                ling: None,
                inkling: None,
            }
        } else if added("<arg_key>").is_some() && added("<|role_end|>").is_some() {
            SpecialToks {
                think_end: added("</think>"),
                call_start: added("<tool_call>"),
                call_end: added("</tool_call>"),
                hy4: None,
                ling: Some(LingToks { key_start: added("<arg_key>"), key_end: added("</arg_key>"), val_start: added("<arg_value>"), val_end: added("</arg_value>") }),
                inkling: None,
            }
        } else if added("<|content_thinking|>").is_some() {
            // Inkling (Mainline_Support vocab): the parser discards output outside the content-marker
            // envelope, so grammars for this dialect must emit it (InklingToks below)
            SpecialToks {
                think_end: None,
                call_start: None,
                call_end: None,
                hy4: None,
                ling: None,
                inkling: Some(InklingToks {
                    content_text: added("<|content_text|>"),
                    content_thinking: added("<|content_thinking|>"),
                    invoke_tool: added("<|content_invoke_tool_json|>"),
                    end_message: added("<|end_message|>"),
                }),
            }
        } else {
            SpecialToks { think_end: added("</think>"), call_start: added("<tool_call>"), call_end: added("</tool_call>"), hy4: None, ling: None, inkling: None }
        };
        Ok(GrammarFactory { factory, toks })
    }

    pub fn constraint(&self, lark: &str) -> Result<Constraint> {
        let parser = self.factory.create_parser(TopLevelGrammar::from_lark(lark.to_owned()))?;
        let m = Matcher::new(Ok(parser));
        if let Some(e) = m.get_error() {
            return Err(anyhow!("grammar: {e}"));
        }
        Ok(Constraint { m, lazy: None })
    }
}

/// Entry point of a lazy grammar: the grammar starts at `trigger` (`<tool_call>`), which arms only after `think_end`
/// when the prompt ends inside reasoning.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lazy {
    pub trigger: u32,
    pub think_end: Option<u32>,
}

/// A grammar for a request: Lark source, and the trigger when it is lazy.
#[derive(Debug)]
pub struct Built {
    pub lark: String,
    pub lazy: Option<Lazy>,
}

/// One request's grammar state.
pub struct Constraint {
    m: Matcher,
    /// Dormant lazy grammar (None once entered, or for an eager grammar).
    lazy: Option<Lazy>,
}

impl Constraint {
    /// Make the grammar lazy (see the module doc).
    pub fn with_lazy(mut self, lazy: Option<Lazy>) -> Self {
        self.lazy = lazy;
        self
    }

    /// Whether masks apply now (false while a lazy grammar is dormant).
    pub fn active(&self) -> bool {
        self.lazy.is_none()
    }

    /// Whether committing `tok` would enter the grammar (so the following positions need masks).
    pub fn enters_on(&self, tok: u32) -> bool {
        self.lazy.is_some_and(|l| l.think_end.is_none() && tok == l.trigger)
    }

    /// Set every token the grammar doesn't allow next to -inf.
    pub fn mask(&mut self, logits: &mut [f32]) -> Result<()> {
        if self.lazy.is_some() {
            return Ok(());
        }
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
        if let Some(l) = self.lazy.as_mut() {
            if l.think_end.is_some_and(|t| t == tok) {
                l.think_end = None;
            } else if l.think_end.is_none() && tok == l.trigger {
                self.lazy = None;
            } else {
                return Ok(());
            }
            if self.lazy.is_some() {
                return Ok(());
            }
        }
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

/// Hy4's call for one tool: `<tool_call:opensource>NAME` (`<arg_key>`k`</arg_key><arg_value>`v`</arg_value>`)*
/// `</tool_call:opensource>` (every marker a single added token).
fn tool_rules_hy4(i: usize, tool: &Value, h: &Hy4Toks, rules: &mut Vec<String>) -> Result<String> {
    let f = tool.get("function").unwrap_or(tool);
    let name = f.get("name").and_then(|n| n.as_str()).ok_or_else(|| anyhow!("tool without a name"))?;
    let params = f.get("parameters");
    let props = params.and_then(|p| p.get("properties")).and_then(|p| p.as_object());
    let required: Vec<&str> = params
        .and_then(|p| p.get("required"))
        .and_then(|r| r.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_str()).collect())
        .unwrap_or_default();
    let (ks, ke, vs, ve) = (
        SpecialToks::piece(h.key_start, "<arg_key:opensource>"),
        SpecialToks::piece(h.key_end, "</arg_key:opensource>"),
        SpecialToks::piece(h.val_start, "<arg_value:opensource>"),
        SpecialToks::piece(h.val_end, "</arg_value:opensource>"),
    );
    let mut body = vec![];
    match props {
        Some(props) if !props.is_empty() => {
            for (j, (p, schema)) in props.iter().enumerate() {
                let head = format!("{ks} {} {ke} {vs}", lit(p));
                let rule = format!("p_{i}_{j}");
                if let Some(e) = schema.get("enum").and_then(|e| e.as_array()).filter(|_| is_string_schema(schema)) {
                    let alts: Vec<String> = e.iter().filter_map(|v| v.as_str()).map(lit).collect();
                    rules.push(format!("{rule}: {head} ({}) {ve}", alts.join(" | ")));
                } else if is_string_schema(schema) {
                    rules.push(format!("{rule}: {head} v_{i}_{j} {ve}"));
                    rules.push(format!("v_{i}_{j}: /(.|\\n)*/"));
                } else {
                    rules.push(format!("{rule}: {head} j_{i}_{j} {ve}"));
                    rules.push(format!("j_{i}_{j}: %json {}", serde_json::to_string(schema)?));
                }
                body.push(if required.contains(&p.as_str()) { rule } else { format!("{rule}?") });
            }
        }
        _ => {
            rules.push(format!("pa_{i}: {ks} /[A-Za-z0-9_.\\-]+/ {ke} {vs} va_{i} {ve}"));
            rules.push(format!("va_{i}: /(.|\\n)*/"));
            body.push(format!("pa_{i}*"));
        }
    }
    let rule = format!("call_{i}");
    rules.push(format!(
        "{rule}: {} {} {} {}",
        SpecialToks::piece(h.one_start, "<tool_call:opensource>"),
        lit(name),
        body.join(" "),
        SpecialToks::piece(h.one_end, "</tool_call:opensource>")
    ));
    Ok(rule)
}

/// Ling's call for one tool: `<tool_call>NAME` (ws `<arg_key>`k`</arg_key>` ws `<arg_value>`v`</arg_value>`)* ws
/// `</tool_call>` — the template writes "\n" where `ws` is (any whitespace allowed, so the grammar does not force it).
fn tool_rules_ling(i: usize, tool: &Value, toks: &SpecialToks, l: &LingToks, rules: &mut Vec<String>) -> Result<String> {
    let f = tool.get("function").unwrap_or(tool);
    let name = f.get("name").and_then(|n| n.as_str()).ok_or_else(|| anyhow!("tool without a name"))?;
    let params = f.get("parameters");
    let props = params.and_then(|p| p.get("properties")).and_then(|p| p.as_object());
    let required: Vec<&str> = params
        .and_then(|p| p.get("required"))
        .and_then(|r| r.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_str()).collect())
        .unwrap_or_default();
    let (ks, ke, vs, ve) = (
        SpecialToks::piece(l.key_start, "<arg_key>"),
        SpecialToks::piece(l.key_end, "</arg_key>"),
        SpecialToks::piece(l.val_start, "<arg_value>"),
        SpecialToks::piece(l.val_end, "</arg_value>"),
    );
    if !rules.iter().any(|r| r.starts_with("lws:")) {
        rules.push("lws: /[ \\t\\r\\n]*/".into());
    }
    let mut body = vec![];
    match props {
        Some(props) if !props.is_empty() => {
            for (j, (p, schema)) in props.iter().enumerate() {
                let head = format!("lws {ks} {} {ke} lws {vs}", lit(p));
                let rule = format!("p_{i}_{j}");
                if let Some(e) = schema.get("enum").and_then(|e| e.as_array()).filter(|_| is_string_schema(schema)) {
                    let alts: Vec<String> = e.iter().filter_map(|v| v.as_str()).map(lit).collect();
                    rules.push(format!("{rule}: {head} ({}) {ve}", alts.join(" | ")));
                } else if is_string_schema(schema) {
                    rules.push(format!("{rule}: {head} v_{i}_{j} {ve}"));
                    rules.push(format!("v_{i}_{j}: /(.|\\n)*/"));
                } else {
                    rules.push(format!("{rule}: {head} j_{i}_{j} {ve}"));
                    rules.push(format!("j_{i}_{j}: %json {}", serde_json::to_string(schema)?));
                }
                body.push(if required.contains(&p.as_str()) { rule } else { format!("{rule}?") });
            }
        }
        _ => {
            rules.push(format!("pa_{i}: lws {ks} /[A-Za-z0-9_.\\-]+/ {ke} lws {vs} va_{i} {ve}"));
            rules.push(format!("va_{i}: /(.|\\n)*/"));
            body.push(format!("pa_{i}*"));
        }
    }
    let rule = format!("call_{i}");
    rules.push(format!(
        "{rule}: {} {} {} lws {}",
        SpecialToks::piece(toks.call_start, "<tool_call>"),
        lit(name),
        body.join(" "),
        SpecialToks::piece(toks.call_end, "</tool_call>")
    ));
    Ok(rule)
}

/// Lark rules for one tool's call; returns the call rule's name.
fn tool_rules(i: usize, tool: &Value, toks: &SpecialToks, rules: &mut Vec<String>) -> Result<String> {
    if let Some(h) = &toks.hy4 {
        return tool_rules_hy4(i, tool, h, rules);
    }
    if let Some(l) = &toks.ling {
        return tool_rules_ling(i, tool, toks, l, rules);
    }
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

/// The grammar for a request, or None when nothing is constrained (`tool_choice` none, auto without tools, or a
/// model without a `<tool_call>` token; no `response_format`).
pub fn grammar(spec: &Spec) -> Result<Option<Built>> {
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
    let auto = !force_calls
        && schema.is_none()
        && !tools.is_empty()
        && spec.tool_choice.is_none_or(|t| t.as_str() == Some("auto") || t.is_object());
    let lazy = match (auto, spec.toks.call_start) {
        (true, Some(trigger)) => Some(Lazy { trigger, think_end: if spec.in_reasoning { spec.toks.think_end } else { None } }),
        _ => None,
    };
    if !force_calls && schema.is_none() && lazy.is_none() {
        return Ok(None);
    }
    let mut rules: Vec<String> = vec![];
    let mut alts: Vec<String> = vec![];
    if force_calls || lazy.is_some() {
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
        if let Some(ink) = spec.toks.inkling.as_ref() {
            // Inkling call envelope (parse_tool_inkling's shape): the invoke marker, then the JSON object
            // {"name": <one of the chosen tools>, "args": <that tool's schema>}, then end_message
            for (i, t) in chosen {
                let f = t.get("function").unwrap_or(t);
                let name = f.get("name").and_then(|x| x.as_str()).ok_or_else(|| anyhow!("tool {i} has no name"))?;
                let env = json!({"type": "object", "properties": {"name": {"enum": [name]}, "args": f.get("parameters").cloned().unwrap_or_else(|| json!({}))}, "required": ["name", "args"]});
                let rule = format!("call_{i}");
                rules.push(format!(
                    "{rule}: {} %json {} {}",
                    SpecialToks::piece(ink.invoke_tool, "<|content_invoke_tool_json|>"),
                    serde_json::to_string(&env)?,
                    SpecialToks::piece(ink.end_message, "<|end_message|>")
                ));
                calls.push(rule);
            }
            rules.push(format!("call: {}", calls.join(" | ")));
            // every call carries its own envelope: parallel calls are consecutive envelopes, no separator
            rules.push(if spec.parallel_tool_calls && only.is_none() { "calls: call call*".into() } else { "calls: call".into() });
        } else {
            for (i, t) in chosen {
                calls.push(tool_rules(i, t, &spec.toks, &mut rules)?);
            }
            rules.push(format!("call: {}", calls.join(" | ")));
        }
        if spec.toks.inkling.is_none() {
            // (the Inkling branch above already wrote its own envelope-carrying `calls:` rule)
            if spec.toks.hy4.is_some() {
                // the list wrapper around the calls
                let (s0, s1) = (SpecialToks::piece(spec.toks.call_start, "<tool_calls:opensource>"), SpecialToks::piece(spec.toks.call_end, "</tool_calls:opensource>"));
                if spec.parallel_tool_calls && only.is_none() {
                    rules.push(format!("calls: {s0} call+ {s1}"));
                } else {
                    rules.push(format!("calls: {s0} call {s1}"));
                }
            } else if spec.toks.ling.is_some() {
                // Ling: calls one after another, newline-separated (the template); whitespace not forced
                if spec.parallel_tool_calls && only.is_none() {
                    rules.push("calls: call (lws call)*".into());
                } else {
                    rules.push("calls: call".into());
                }
            } else if spec.parallel_tool_calls && only.is_none() {
                rules.push("calls: call (\"\\n\" call)*".into());
            } else {
                rules.push("calls: call".into());
            }
        }
        alts.push("calls".into());
    } else if let Some(s) = schema {
        rules.push(format!("json_body: %json {}", serde_json::to_string(&s)?));
        match spec.toks.inkling.as_ref() {
            // Inkling: the parser only surfaces text inside a content-marker envelope, so the grammar emits one
            Some(ink) => {
                rules.push(format!("json_msg: {} json_body {}", SpecialToks::piece(ink.content_text, "<|content_text|>"), SpecialToks::piece(ink.end_message, "<|end_message|>")));
                alts.push("json_msg".into());
            }
            None => alts.push("json_body".into()),
        }
    }
    let body = alts.join(" | ");
    let start = if lazy.is_some() {
        // Entered at `<tool_call>`, after any reasoning and text: the calls are the rest of the reply.
        format!("start: {body}")
    } else if spec.in_reasoning {
        rules.push("think_text: /(.|\\n)*/".into());
        // Hy4's template puts nothing between the reasoning and the answer; an unbounded gap lets a model that would
        // rather answer than call spin on newlines until max_tokens.
        if spec.toks.hy4.is_some() {
            rules.push("ws: /[ \\n]{0,2}/".into());
        } else {
            rules.push("ws: /[ \\t\\r\\n]*/".into());
        }
        let te = if spec.toks.hy4.is_some() { "</think:opensource>" } else { "</think>" };
        format!("start: think_text {} ws ({body})", SpecialToks::piece(spec.toks.think_end, te))
    } else {
        format!("start: {body}")
    };
    let mut g = vec![start];
    g.extend(rules);
    Ok(Some(Built { lark: g.join("\n") + "\n", lazy }))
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
    fn ling_tool_grammar() {
        let tools = json!([{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object",
            "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}}]);
        let mut sp = spec(None, Some(&tools), None, true);
        sp.toks = SpecialToks { think_end: Some(156904), call_start: Some(156896), call_end: Some(156897), hy4: None,
                                ling: Some(LingToks { key_start: Some(156905), key_end: Some(156906), val_start: Some(156907), val_end: Some(156908) }), inkling: None };
        let b = grammar(&sp).unwrap().unwrap();
        assert!(b.lazy.is_some(), "auto with tools is lazy");
        assert!(!b.lark.contains("<function="), "no Qwen3-Coder markup for Ling:\n{}", b.lark);
        assert!(b.lark.contains("<[156896]> \"get_weather\""), "{}", b.lark);
        assert!(b.lark.contains("lws <[156905]> \"city\" <[156906]> lws <[156907]>"), "{}", b.lark);
        assert!(b.lark.contains("calls: call (lws call)*"), "{}", b.lark);
    }

    #[test]
    fn grammar_shapes() {
        assert!(grammar(&spec(None, None, None, true)).unwrap().is_none());
        let rf = json!({"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object", "properties": {"a": {"type": "integer"}}}}});
        let g = grammar(&spec(Some(&rf), None, None, true)).unwrap().unwrap().lark;
        assert!(g.starts_with("start: think_text \"</think>\" ws (json_body)"), "{g}");
        let tools = json!([{"type": "function", "function": {"name": "read", "parameters": {"type": "object",
            "properties": {"path": {"type": "string"}, "lines": {"type": "integer"}}, "required": ["path"]}}}]);
        let tc = json!("required");
        let g = grammar(&spec(None, Some(&tools), Some(&tc), false)).unwrap().unwrap().lark;
        assert!(g.contains("p_0_0 p_0_1?"), "{g}");
        let named = json!({"type": "function", "function": {"name": "nope"}});
        assert!(grammar(&spec(None, Some(&tools), Some(&named), false)).is_err());
        // auto: lazy, only with a <tool_call> token; "none" stays unconstrained.
        assert!(grammar(&spec(None, Some(&tools), None, true)).unwrap().is_none());
        let mut sp = spec(None, Some(&tools), None, true);
        sp.toks = SpecialToks { think_end: Some(7), call_start: Some(8), call_end: Some(9), hy4: None, ling: None, inkling: None };
        let b = grammar(&sp).unwrap().unwrap();
        assert_eq!(b.lazy, Some(Lazy { trigger: 8, think_end: Some(7) }));
        assert!(b.lark.starts_with("start: calls\n"), "{}", b.lark);
        let none = json!("none");
        sp.tool_choice = Some(&none);
        assert!(grammar(&sp).unwrap().is_none());
    }

    // Inkling: `parse::feed_inkling` discards output outside the content-marker envelope, so every grammar
    // must emit it (L-013: `response_format` JSON was masked raw and the parser dropped it -> empty replies).
    #[test]
    fn inkling_grammars_carry_the_envelope() {
        let toks = SpecialToks {
            inkling: Some(InklingToks { content_text: Some(200004), content_thinking: Some(200008), invoke_tool: Some(200049), end_message: Some(200010) }),
            ..Default::default()
        };
        let rf = json!({"type": "json_object"});
        let b = grammar(&Spec { toks: toks.clone(), in_reasoning: false, response_format: Some(&rf), tools: None, tool_choice: None, parallel_tool_calls: true }).unwrap().unwrap();
        assert!(b.lark.contains("json_msg: <[200004]> json_body <[200010]>"), "{}", b.lark);
        assert!(b.lark.starts_with("start: json_msg"), "{}", b.lark);
        let tools = json!([{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object",
            "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]);
        let tc = json!("required");
        let b = grammar(&Spec { toks: toks.clone(), in_reasoning: false, response_format: None, tools: Some(&tools), tool_choice: Some(&tc), parallel_tool_calls: true }).unwrap().unwrap();
        assert!(b.lark.contains("<[200049]> %json"), "{}", b.lark);
        assert!(b.lark.contains("<[200010]>"), "{}", b.lark);
        assert!(b.lark.contains("get_weather"), "{}", b.lark);
        assert!(b.lark.contains("calls: call call*"), "{}", b.lark);
        // auto without a trigger token stays unconstrained (the model calls in its native envelope, free-form)
        assert!(grammar(&Spec { toks, in_reasoning: false, response_format: None, tools: Some(&tools), tool_choice: None, parallel_tool_calls: true }).unwrap().is_none());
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
        let g = grammar(&sp).unwrap().unwrap().lark;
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
        // tool_choice auto: dormant through reasoning and text (anything goes, even a stray JSON brace), entered at
        // <tool_call>; a malformed call is masked.
        let mut sp = spec(None, Some(&tools), None, true);
        sp.toks = f.toks.clone();
        let b = grammar(&sp).unwrap().unwrap();
        let mut c = f.constraint(&b.lark).unwrap().with_lazy(b.lazy);
        let text = "I'll read <tool_call> it.\n</think>\n\nSure { let me look.\n\n";
        let call = "<tool_call>\n<function=read>\n<parameter=path>\nsrc/main.rs\n</parameter>\n</function>\n</tool_call>";
        for &t in tk.encode(text, false).unwrap().get_ids() {
            assert!(!c.active());
            l.iter_mut().for_each(|x| *x = 0.0);
            c.mask(&mut l).unwrap();
            assert!(l.iter().all(|x| x.is_finite()));
            c.commit(t).unwrap();
        }
        let ids = tk.encode(call, false).unwrap().get_ids().to_vec();
        assert!(c.enters_on(ids[0]));
        for &t in &ids {
            l.iter_mut().for_each(|x| *x = 0.0);
            c.mask(&mut l).unwrap();
            assert!(l[t as usize].is_finite(), "token {t} ({:?}) masked", tk.decode(&[t], false));
            c.commit(t).unwrap();
            assert!(c.active());
        }
        l.iter_mut().for_each(|x| *x = 0.0);
        c.mask(&mut l).unwrap();
        assert!(l[248046].is_finite());
        // An unknown function name is masked right after the opener.
        let mut c = f.constraint(&b.lark).unwrap().with_lazy(b.lazy);
        for &t in tk.encode("ok\n</think>\n\n", false).unwrap().get_ids() {
            c.commit(t).unwrap();
        }
        let bad = tk.encode("<tool_call>\n<function=write>", false).unwrap().get_ids().to_vec();
        let mut blocked = false;
        for &t in &bad {
            l.iter_mut().for_each(|x| *x = 0.0);
            c.mask(&mut l).unwrap();
            if !l[t as usize].is_finite() {
                blocked = true;
                break;
            }
            c.commit(t).unwrap();
        }
        assert!(blocked, "an undeclared tool must be masked");
        // JSON object response.
        let rf = json!({"type": "json_object"});
        let g = grammar(&spec(Some(&rf), None, None, false)).unwrap().unwrap().lark;
        let mut c = f.constraint(&g).unwrap();
        for &t in tk.encode("{\"a\": 1}", false).unwrap().get_ids() {
            l.iter_mut().for_each(|x| *x = 0.0);
            c.mask(&mut l).unwrap();
            assert!(l[t as usize].is_finite());
            c.commit(t).unwrap();
        }
    }

    /// Hy4 markup with the real tokenizer (BESPOKE_TEST_TOKENIZER_HY4): a required call passes token by token.
    #[test]
    fn real_tokenizer_hy4() {
        let Ok(path) = std::env::var("BESPOKE_TEST_TOKENIZER_HY4") else { return };
        let bytes = std::fs::read(&path).unwrap();
        let tk = tokenizers::Tokenizer::from_bytes(&bytes).unwrap();
        let nv = tk.get_vocab_size(true);
        let f = GrammarFactory::new(&bytes, nv, &[120025, 120008]).unwrap();
        assert!(f.toks.hy4.is_some());
        let tools = json!([{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object",
            "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}}]);
        let tc = json!("required");
        let mut sp = spec(None, Some(&tools), Some(&tc), true);
        sp.toks = f.toks.clone();
        let g = grammar(&sp).unwrap().unwrap().lark;
        let mut c = f.constraint(&g).unwrap();
        let reply = "Weather lookup.</think:opensource><tool_calls:opensource><tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Paris</arg_value:opensource><arg_key:opensource>days</arg_key:opensource><arg_value:opensource>3</arg_value:opensource></tool_call:opensource></tool_calls:opensource>";
        let ids = tk.encode(reply, false).unwrap().get_ids().to_vec();
        let mut l = vec![0f32; nv];
        for &t in &ids {
            l.iter_mut().for_each(|x| *x = 0.0);
            c.mask(&mut l).unwrap();
            assert!(l[t as usize].is_finite(), "token {t} ({:?}) masked", tk.decode(&[t], false));
            c.commit(t).unwrap();
        }
    }
}