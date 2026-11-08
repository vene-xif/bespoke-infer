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
    mode: Mode,
    buf: String,
    tool: String,
    /// Tool schemas by name: parameter types decide JSON-decoding of values.
    schemas: std::collections::HashMap<String, Value>,
}

const THINK_END: &str = "</think>";
const TOOL_START: &str = "<tool_call>";
const TOOL_END: &str = "</tool_call>";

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
        Parser { mode: if in_reasoning { Mode::Reasoning } else { Mode::Content }, buf: String::new(), tool: String::new(), schemas }
    }

    /// Feed newly generated text; returns events that are certain (text that might be the start of a tag is held).
    pub fn feed(&mut self, text: &str) -> Vec<Event> {
        self.buf.push_str(text);
        let mut out = vec![];
        loop {
            match self.mode {
                Mode::Reasoning => {
                    if let Some(i) = self.buf.find(THINK_END) {
                        let r = self.buf[..i].to_owned();
                        if !r.is_empty() {
                            out.push(Event::Reasoning(r));
                        }
                        self.buf = self.buf[i + THINK_END.len()..].trim_start_matches('\n').to_owned();
                        self.mode = Mode::Content;
                        continue;
                    }
                    let keep = partial_suffix(&self.buf, THINK_END);
                    let emit = self.buf[..self.buf.len() - keep].to_owned();
                    if !emit.is_empty() {
                        out.push(Event::Reasoning(emit));
                    }
                    self.buf = self.buf[self.buf.len() - keep..].to_owned();
                    break;
                }
                Mode::Content => {
                    if let Some(i) = self.buf.find(TOOL_START) {
                        let c = self.buf[..i].to_owned();
                        if !c.trim().is_empty() {
                            out.push(Event::Content(c));
                        }
                        self.buf = self.buf[i + TOOL_START.len()..].to_owned();
                        self.mode = Mode::Tool;
                        self.tool.clear();
                        continue;
                    }
                    let keep = partial_suffix(&self.buf, TOOL_START);
                    let emit = self.buf[..self.buf.len() - keep].to_owned();
                    if !emit.is_empty() {
                        out.push(Event::Content(emit));
                    }
                    self.buf = self.buf[self.buf.len() - keep..].to_owned();
                    break;
                }
                Mode::Tool => {
                    if let Some(i) = self.buf.find(TOOL_END) {
                        self.tool.push_str(&self.buf[..i]);
                        self.buf = self.buf[i + TOOL_END.len()..].to_owned();
                        if let Some(ev) = self.parse_tool() {
                            out.push(ev);
                        }
                        self.mode = Mode::Content;
                        continue;
                    }
                    let keep = partial_suffix(&self.buf, TOOL_END);
                    self.tool.push_str(&self.buf[..self.buf.len() - keep]);
                    self.buf = self.buf[self.buf.len() - keep..].to_owned();
                    break;
                }
            }
        }
        out
    }

    /// End of generation: flush held text. An unterminated tool call is parsed if complete enough.
    pub fn finish(&mut self) -> Vec<Event> {
        let mut out = vec![];
        let rest = std::mem::take(&mut self.buf);
        match self.mode {
            Mode::Reasoning => {
                if !rest.is_empty() {
                    out.push(Event::Reasoning(rest));
                }
            }
            Mode::Content => {
                if !rest.is_empty() {
                    out.push(Event::Content(rest));
                }
            }
            Mode::Tool => {
                self.tool.push_str(&rest);
                if let Some(ev) = self.parse_tool() {
                    out.push(ev);
                } else {
                    out.push(Event::Content(format!("{TOOL_START}{}", self.tool)));
                }
            }
        }
        out
    }

    fn parse_tool(&self) -> Option<Event> {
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
