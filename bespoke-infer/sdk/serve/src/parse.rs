//! Output parsing for Qwen-style models: `<think>…</think>` → reasoning, Qwen3-Coder XML tool calls
//! (`<tool_call><function=NAME><parameter=P>value</parameter>…</function></tool_call>`) → OpenAI `tool_calls`.
//! Incremental: feed decoded text as it is generated; it emits content / reasoning deltas and finished tool calls.
//! Moved from the old server (`crates/serve/src/parse.rs`).

use serde_json::{json, Value};

#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    Reasoning(String),
    Content(String),
    ToolCall { name: String, arguments: Value },
}

#[derive(Debug, PartialEq)]
enum Mode {
    Reasoning,
    Content,
    Tool,
}

pub struct Parser {
    d: Dialect,
    mode: Mode,
    buf: String,
    tool: String,
    /// Tool schemas by name: parameter types decide JSON-decoding of values.
    schemas: std::collections::HashMap<String, Value>,
}

const THINK_END: &str = "</think>";
const TOOL_START: &str = "<tool_call>";
const TOOL_END: &str = "</tool_call>";

/// The model family's output markup. Qwen (the default): `<think>`, Qwen3-Coder XML calls. Hy4 (Tencent Hy4-Flash):
/// `<think:opensource>`, `<tool_calls:opensource><tool_call:opensource>NAME<arg_key:opensource>k</arg_key:opensource>
/// <arg_value:opensource>v</arg_value:opensource></tool_call:opensource></tool_calls:opensource>`. Chosen once per
/// process by `contract::run` from the tokenizer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Dialect {
    Qwen,
    Hy4,
    /// Thinking Machines Inkling 2: messages `<|message_model|>[name]<|content_KIND|>...<|end_message|>` with KIND
    /// thinking / text / invoke_tool_json (`{"name": ..., "args": {...}}`), ended by `<|content_model_end_sampling|>`.
    Inkling,
}
static DIALECT: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
pub fn set_dialect(d: Dialect) {
    DIALECT.store(d as u8, std::sync::atomic::Ordering::Relaxed);
}
pub fn dialect() -> Dialect {
    match DIALECT.load(std::sync::atomic::Ordering::Relaxed) {
        1 => Dialect::Hy4,
        2 => Dialect::Inkling,
        _ => Dialect::Qwen,
    }
}
/// The rendered prompt ends inside an open reasoning block (thinking enabled).
pub fn reasoning_open(prompt: &str) -> bool {
    match dialect() {
        Dialect::Qwen => prompt.ends_with("<think>\n"),
        Dialect::Hy4 => prompt.ends_with("<think:opensource>"),
        Dialect::Inkling => false,
    }
}
const HY4_THINK_END: &str = "</think:opensource>";
const HY4_TOOL_START: &str = "<tool_call:opensource>";
const HY4_TOOL_END: &str = "</tool_call:opensource>";
const HY4_WRAP: [&str; 2] = ["<tool_calls:opensource>", "</tool_calls:opensource>"];

impl Parser {
    /// `in_reasoning`: the prompt ended inside `<think>` (thinking enabled).
    pub fn new(in_reasoning: bool, tools: Option<&Value>) -> Parser {
        let mut schemas = std::collections::HashMap::new();
        if let Some(Value::Array(ts)) = tools {
            for t in ts {
                let f = t.get("function").unwrap_or(t);
                if let Some(n) = f.get("name").and_then(|v| v.as_str()) {
                    schemas.insert(n.to_owned(), f.get("parameters").cloned().unwrap_or(Value::Null));
                }
            }
        }
        let d = dialect();
        let tool = if d == Dialect::Inkling { "\u{1}outside".to_owned() } else { String::new() };
        Parser { d, mode: if in_reasoning { Mode::Reasoning } else { Mode::Content }, buf: String::new(), tool, schemas }
    }

    /// A parser for a given dialect (tests; the server uses the process's).
    pub fn with_dialect(d: Dialect, in_reasoning: bool, tools: Option<&Value>) -> Parser {
        let mut p = Parser::new(in_reasoning, tools);
        p.d = d;
        if d == Dialect::Inkling {
            p.tool = "\u{1}outside".into();
        }
        p
    }

    fn marks(&self) -> (&'static str, &'static str, &'static str) {
        match self.d {
            Dialect::Qwen | Dialect::Inkling => (THINK_END, TOOL_START, TOOL_END),
            Dialect::Hy4 => (HY4_THINK_END, HY4_TOOL_START, HY4_TOOL_END),
        }
    }

    /// Content text without the Hy4 call-list wrappers (they carry no content).
    fn strip_wrap(&self, c: String) -> String {
        if self.d == Dialect::Hy4 {
            HY4_WRAP.iter().fold(c, |a, w| a.replace(w, ""))
        } else {
            c
        }
    }

    /// Feed newly generated text; returns events that are certain (text that might be the start of a tag is held).
    pub fn feed(&mut self, text: &str) -> Vec<Event> {
        if self.d == Dialect::Inkling {
            return self.feed_inkling(text);
        }
        let (te, ts, tend) = self.marks();
        self.buf.push_str(text);
        let mut out = vec![];
        loop {
            match self.mode {
                Mode::Reasoning => {
                    if let Some(i) = self.buf.find(te) {
                        let r = self.buf[..i].to_owned();
                        if !r.is_empty() {
                            out.push(Event::Reasoning(r));
                        }
                        self.buf = self.buf[i + te.len()..].trim_start_matches('\n').to_owned();
                        self.mode = Mode::Content;
                        continue;
                    }
                    let keep = partial_suffix(&self.buf, te);
                    let emit = self.buf[..self.buf.len() - keep].to_owned();
                    if !emit.is_empty() {
                        out.push(Event::Reasoning(emit));
                    }
                    self.buf = self.buf[self.buf.len() - keep..].to_owned();
                    break;
                }
                Mode::Content => {
                    if let Some(i) = self.buf.find(ts) {
                        let c = self.strip_wrap(self.buf[..i].to_owned());
                        if !c.trim().is_empty() {
                            out.push(Event::Content(c));
                        }
                        self.buf = self.buf[i + ts.len()..].to_owned();
                        self.mode = Mode::Tool;
                        self.tool.clear();
                        continue;
                    }
                    let keep = partial_suffix(&self.buf, ts).max(if self.d == Dialect::Hy4 { HY4_WRAP.iter().map(|w| partial_suffix(&self.buf, w)).max().unwrap_or(0) } else { 0 });
                    let emit = self.strip_wrap(self.buf[..self.buf.len() - keep].to_owned());
                    if !emit.is_empty() {
                        out.push(Event::Content(emit));
                    }
                    self.buf = self.buf[self.buf.len() - keep..].to_owned();
                    break;
                }
                Mode::Tool => {
                    if let Some(i) = self.buf.find(tend) {
                        self.tool.push_str(&self.buf[..i]);
                        self.buf = self.buf[i + tend.len()..].to_owned();
                        if let Some(ev) = self.parse_tool() {
                            out.push(ev);
                        }
                        self.mode = Mode::Content;
                        continue;
                    }
                    let keep = partial_suffix(&self.buf, tend);
                    self.tool.push_str(&self.buf[..self.buf.len() - keep]);
                    self.buf = self.buf[self.buf.len() - keep..].to_owned();
                    break;
                }
            }
        }
        out
    }

    /// Inkling: route each message's body by its content kind; text outside messages (role names) is dropped.
    fn feed_inkling(&mut self, text: &str) -> Vec<Event> {
        const MSG: &str = "<|message_model|>";
        const THINK: &str = "<|content_thinking|>";
        const TEXT: &str = "<|content_text|>";
        const TOOL: &str = "<|content_invoke_tool_json|>";
        const END: &str = "<|end_message|>";
        const STOP: &str = "<|content_model_end_sampling|>";
        self.buf.push_str(text);
        let mut out = vec![];
        loop {
            match self.mode {
                Mode::Content if self.tool == "\u{1}outside" || self.tool.is_empty() && !self.inkling_in_body() => {
                    // between messages: wait for a content marker
                    let mut best: Option<(usize, &str)> = None;
                    for m in [THINK, TEXT, TOOL] {
                        if let Some(i) = self.buf.find(m) {
                            if best.is_none_or(|(b, _)| i < b) {
                                best = Some((i, m));
                            }
                        }
                    }
                    match best {
                        Some((i, m)) => {
                            self.buf = self.buf[i + m.len()..].to_owned();
                            self.tool.clear();
                            self.mode = match m {
                                THINK => Mode::Reasoning,
                                TOOL => Mode::Tool,
                                _ => Mode::Content,
                            };
                            if m == TEXT {
                                self.tool = "\u{2}body".into();
                            }
                            continue;
                        }
                        None => {
                            // keep only what could still begin a marker
                            let keep = [THINK, TEXT, TOOL, MSG, STOP].iter().map(|m| partial_suffix(&self.buf, m)).max().unwrap_or(0);
                            self.buf = self.buf[self.buf.len() - keep..].to_owned();
                            self.tool = "\u{1}outside".into();
                            break;
                        }
                    }
                }
                Mode::Reasoning | Mode::Content => {
                    if let Some(i) = self.buf.find(END) {
                        let body = self.buf[..i].to_owned();
                        if !body.is_empty() {
                            out.push(if self.mode == Mode::Reasoning { Event::Reasoning(body) } else { Event::Content(body) });
                        }
                        self.buf = self.buf[i + END.len()..].to_owned();
                        self.mode = Mode::Content;
                        self.tool = "\u{1}outside".into();
                        continue;
                    }
                    let keep = partial_suffix(&self.buf, END);
                    let emit = self.buf[..self.buf.len() - keep].to_owned();
                    if !emit.is_empty() {
                        out.push(if self.mode == Mode::Reasoning { Event::Reasoning(emit) } else { Event::Content(emit) });
                    }
                    self.buf = self.buf[self.buf.len() - keep..].to_owned();
                    break;
                }
                Mode::Tool => {
                    if let Some(i) = self.buf.find(END) {
                        self.tool.push_str(&self.buf[..i]);
                        self.buf = self.buf[i + END.len()..].to_owned();
                        if let Some(ev) = self.parse_tool_inkling() {
                            out.push(ev);
                        }
                        self.mode = Mode::Content;
                        self.tool = "\u{1}outside".into();
                        continue;
                    }
                    let keep = partial_suffix(&self.buf, END);
                    self.tool.push_str(&self.buf[..self.buf.len() - keep]);
                    self.buf = self.buf[self.buf.len() - keep..].to_owned();
                    break;
                }
            }
        }
        out
    }

    fn inkling_in_body(&self) -> bool {
        self.tool == "\u{2}body"
    }

    fn parse_tool_inkling(&self) -> Option<Event> {
        let v: Value = serde_json::from_str(self.tool.trim()).ok()?;
        let name = v.get("name")?.as_str()?.to_owned();
        let arguments = v.get("args").or_else(|| v.get("arguments")).cloned().unwrap_or(json!({}));
        Some(Event::ToolCall { name, arguments })
    }

    /// End of generation: flush held text. An unterminated tool call is parsed if complete enough.
    pub fn finish(&mut self) -> Vec<Event> {
        if self.d == Dialect::Inkling {
            let rest = std::mem::take(&mut self.buf);
            let rest = rest.replace("<|content_model_end_sampling|>", "");
            return match self.mode {
                Mode::Reasoning if !rest.is_empty() => vec![Event::Reasoning(rest)],
                Mode::Tool => {
                    self.tool.push_str(&rest);
                    self.parse_tool_inkling().into_iter().collect()
                }
                Mode::Content if self.inkling_in_body() && !rest.is_empty() => vec![Event::Content(rest)],
                _ => vec![],
            };
        }
        let (_, ts, _) = self.marks();
        let mut out = vec![];
        let rest = std::mem::take(&mut self.buf);
        match self.mode {
            Mode::Reasoning => {
                if !rest.is_empty() {
                    out.push(Event::Reasoning(rest));
                }
            }
            Mode::Content => {
                let rest = self.strip_wrap(rest);
                if !rest.is_empty() {
                    out.push(Event::Content(rest));
                }
            }
            Mode::Tool => {
                self.tool.push_str(&rest);
                if let Some(ev) = self.parse_tool() {
                    out.push(ev);
                } else {
                    out.push(Event::Content(format!("{ts}{}", self.tool)));
                }
            }
        }
        out
    }

    fn parse_tool(&self) -> Option<Event> {
        if self.d == Dialect::Hy4 {
            return self.parse_tool_hy4();
        }
        let body = self.tool.as_str();
        let fs = body.find("<function=")?;
        let rest = &body[fs + "<function=".len()..];
        let ne = rest.find('>')?;
        let name = rest[..ne].trim().to_owned();
        let mut args = serde_json::Map::new();
        let mut cur = &rest[ne + 1..];
        while let Some(ps) = cur.find("<parameter=") {
            let after = &cur[ps + "<parameter=".len()..];
            let pe = after.find('>')?;
            let pname = after[..pe].trim().to_owned();
            let val_start = &after[pe + 1..];
            let ve = val_start.find("</parameter>").unwrap_or(val_start.len());
            let mut raw = &val_start[..ve];
            // The template writes "\n" after the opening tag and before the closing one.
            raw = raw.strip_prefix('\n').unwrap_or(raw);
            raw = raw.strip_suffix('\n').unwrap_or(raw);
            args.insert(pname.clone(), self.typed(&name, &pname, raw));
            cur = &val_start[(ve + "</parameter>".len()).min(val_start.len())..];
        }
        Some(Event::ToolCall { name, arguments: Value::Object(args) })
    }

    fn parse_tool_hy4(&self) -> Option<Event> {
        const K0: &str = "<arg_key:opensource>";
        const K1: &str = "</arg_key:opensource>";
        const V0: &str = "<arg_value:opensource>";
        const V1: &str = "</arg_value:opensource>";
        let body = self.tool.as_str();
        let ne = body.find(K0).unwrap_or(body.len());
        let name = body[..ne].trim().to_owned();
        if name.is_empty() {
            return None;
        }
        let mut args = serde_json::Map::new();
        let mut cur = &body[ne..];
        while let Some(ks) = cur.find(K0) {
            let after = &cur[ks + K0.len()..];
            let ke = after.find(K1)?;
            let key = after[..ke].trim().to_owned();
            let rest = &after[ke + K1.len()..];
            let vs = rest.find(V0)?;
            let val = &rest[vs + V0.len()..];
            let ve = val.find(V1).unwrap_or(val.len());
            args.insert(key.clone(), self.typed(&name, &key, &val[..ve]));
            cur = &val[(ve + V1.len()).min(val.len())..];
        }
        Some(Event::ToolCall { name, arguments: Value::Object(args) })
    }

    /// Convert a raw parameter string by the tool schema's type (strings stay strings).
    fn typed(&self, tool: &str, param: &str, raw: &str) -> Value {
        let ty = self.schemas.get(tool).and_then(|s| s.pointer(&format!("/properties/{param}/type"))).and_then(|t| t.as_str());
        match ty {
            Some("string") | None => {
                if ty.is_none() {
                    // Unknown schema: take JSON if it parses as a non-string value, else the raw text.
                    if let Ok(v) = serde_json::from_str::<Value>(raw) {
                        if !v.is_string() {
                            return v;
                        }
                    }
                }
                Value::String(raw.to_owned())
            }
            Some(_) => serde_json::from_str(raw.trim()).unwrap_or_else(|_| Value::String(raw.to_owned())),
        }
    }
}

/// Length of the longest suffix of `s` that is a proper prefix of `tag` (text that may still become the tag).
fn partial_suffix(s: &str, tag: &str) -> usize {
    let max = tag.len().saturating_sub(1).min(s.len());
    for n in (1..=max).rev() {
        if s.is_char_boundary(s.len() - n) && tag.starts_with(&s[s.len() - n..]) {
            return n;
        }
    }
    0
}

/// OpenAI `tool_calls` entry for a parsed call.
pub fn openai_tool_call(index: usize, id: &str, name: &str, arguments: &Value) -> Value {
    json!({"index": index, "id": id, "type": "function", "function": {"name": name, "arguments": arguments.to_string()}})
}

#[cfg(test)]
mod tests {
    #[test]
    fn inkling_messages() {
        let mut p = super::Parser::with_dialect(super::Dialect::Inkling, false, None);
        let text = "<|message_model|><|content_thinking|>Hmm, weather.<|end_message|><|message_model|><|content_text|>Checking.<|end_message|><|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\",\"days\":3}}<|end_message|><|content_model_end_sampling|>";
        let mut ev = vec![];
        for ch in text.as_bytes().chunks(7) {
            ev.extend(p.feed(std::str::from_utf8(ch).unwrap()));
        }
        ev.extend(p.finish());
        let mut merged: Vec<super::Event> = vec![];
        for e in ev {
            match (merged.last_mut(), &e) {
                (Some(super::Event::Reasoning(a)), super::Event::Reasoning(b)) => a.push_str(b),
                (Some(super::Event::Content(a)), super::Event::Content(b)) => a.push_str(b),
                _ => merged.push(e),
            }
        }
        assert_eq!(merged, vec![
            super::Event::Reasoning("Hmm, weather.".into()),
            super::Event::Content("Checking.".into()),
            super::Event::ToolCall { name: "get_weather".into(), arguments: serde_json::json!({"city": "Paris", "days": 3}) },
        ]);
    }

    #[test]
    fn hy4_reasoning_and_tool_call() {
        let mut p = super::Parser::with_dialect(super::Dialect::Hy4, true, None);
        let mut ev = p.feed("Let me check.</think:opensource>Sure.<tool_calls:opensource><tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Paris</arg_value:opensource><arg_key:opensource>days</arg_key:opensource><arg_value:opensource>3</arg_value:opensource></tool_call:opensource></tool_calls:opensource>");
        ev.extend(p.finish());
        assert_eq!(ev[0], super::Event::Reasoning("Let me check.".into()));
        assert_eq!(ev[1], super::Event::Content("Sure.".into()));
        assert_eq!(ev[2], super::Event::ToolCall { name: "get_weather".into(), arguments: serde_json::json!({"city": "Paris", "days": 3}) });
        assert_eq!(ev.len(), 3, "{ev:?}");
    }

    use super::*;

    fn run(p: &mut Parser, chunks: &[&str]) -> Vec<Event> {
        let mut v = vec![];
        for c in chunks {
            v.extend(p.feed(c));
        }
        v.extend(p.finish());
        // Merge adjacent text events for comparison.
        let mut out: Vec<Event> = vec![];
        for e in v {
            match (out.last_mut(), &e) {
                (Some(Event::Reasoning(a)), Event::Reasoning(b)) => a.push_str(b),
                (Some(Event::Content(a)), Event::Content(b)) => a.push_str(b),
                _ => out.push(e),
            }
        }
        out
    }

    #[test]
    fn reasoning_then_content_split_across_chunks() {
        let mut p = Parser::new(true, None);
        let ev = run(&mut p, &["Let me th", "ink.</th", "ink>\n\nThe answer is 4."]);
        assert_eq!(ev, vec![Event::Reasoning("Let me think.".into()), Event::Content("The answer is 4.".into())]);
    }

    #[test]
    fn xml_tool_call_with_typed_args() {
        let tools = json!([{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object",
            "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}}]);
        let mut p = Parser::new(false, Some(&tools));
        let text = "Checking.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>";
        let ev = run(&mut p, &[&text[..20], &text[20..47], &text[47..]]);
        assert_eq!(ev[0], Event::Content("Checking.\n\n".into()));
        assert_eq!(ev[1], Event::ToolCall { name: "get_weather".into(), arguments: json!({"city": "Paris", "days": 3}) });
        assert_eq!(ev.len(), 2);
    }

    #[test]
    fn multiline_string_parameter_kept_verbatim() {
        let mut p = Parser::new(false, None);
        let text = "<tool_call>\n<function=write>\n<parameter=text>\nline 1\nline 2\n</parameter>\n</function>\n</tool_call>";
        let ev = run(&mut p, &[text]);
        assert_eq!(ev, vec![Event::ToolCall { name: "write".into(), arguments: json!({"text": "line 1\nline 2"}) }]);
    }
}
