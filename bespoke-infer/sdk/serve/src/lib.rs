//! The core side of the shell ↔ core contract (DESIGN 1b.1), v0. A core implements [`Engine`] (one token in, logits
//! out; `prefill` defaults to looping `step`) and calls [`run`]. This crate serves:
//!
//! - `POST /v1/chat/completions`: the canonical strict OpenAI subset (the shell normalises client dialects). Streaming
//!   and not; `reasoning_content` and `tool_calls` parsed from the output; thinking via canonical `reasoning_effort`
//!   (`none` | `low` | `medium` | `high`, default medium) → template kwargs `enable_thinking` + `reasoning_effort`.
//!   Requests needing a capability the core lacks are rejected (400), never emulated.
//! - `GET /health` (`loading` with stage + progress / `ready` / `failed`), `GET /capabilities`, `GET /metrics`,
//!   `GET /v1/models`.
//! - Cancellation: a closed client connection stops generation within one step.
//!
//! One slot for now: requests queue on a single worker thread that owns the engine (created on that thread, so
//! engines needn't be `Send`). Every response carries the required metric set (`usage` + llama.cpp-style `timings`).

pub mod parse;

use anyhow::Result;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use bespoke_sdk_sample::{sample, SamplerParams};
use bespoke_sdk_tokenize::{ChatTemplate, Tokenizer};
use parse::{openai_tool_call, Event, Parser};
use serde_json::{json, Map, Value};
use std::path::PathBuf;
use std::sync::{mpsc, Arc, Mutex};
use std::time::Instant;
use tokio::sync::mpsc as tmpsc;

pub const CONTRACT_VERSION: u32 = 1;

/// What a core implements.
pub trait Engine {
    /// Context length (positions) the engine was loaded for.
    fn ctx(&self) -> usize;
    /// Start a new sequence.
    fn reset(&mut self);
    /// Run one token at absolute position `pos`; returns the logits row.
    fn step(&mut self, token: u32, pos: usize) -> Result<Vec<f32>>;
    /// Run `tokens` from position `start`; returns the last row's logits. Override with a batched path.
    fn prefill(&mut self, tokens: &[u32], start: usize) -> Result<Vec<f32>> {
        let mut last = vec![];
        for (i, &t) in tokens.iter().enumerate() {
            last = self.step(t, start + i)?;
        }
        Ok(last)
    }
}

/// Static facts about the core, known before the engine loads.
pub struct Info {
    /// Name clients use (`model` in responses, `/v1/models`).
    pub model: String,
    /// HF model directory (tokenizer.json, chat template).
    pub model_dir: PathBuf,
    pub ctx: usize,
    /// Reasoning effort when the request doesn't say (owner: medium).
    pub default_effort: String,
    /// Token strings that end generation (e.g. `<|im_end|>`).
    pub stop_tokens: Vec<String>,
    /// Sampler defaults (the model's generation config).
    pub sampler: SamplerParams,
    /// Free-form namespaced extras for `/capabilities` (core name, machine, ...).
    pub extra: Value,
}

#[derive(Clone)]
enum Health {
    Loading { stage: String, progress: f32 },
    Ready,
    Failed(String),
}

#[derive(Clone, Debug, Default)]
struct Timings {
    prompt_n: usize,
    /// Prompt tokens reused from the live sequence (not recomputed).
    cache_n: usize,
    prompt_ms: f64,
    predicted_n: usize,
    predicted_ms: f64,
}

impl Timings {
    fn json(&self) -> Value {
        json!({
            "prompt_n": self.prompt_n, "prompt_ms": self.prompt_ms,
            "prompt_per_second": if self.prompt_ms > 0.0 { self.prompt_n as f64 * 1e3 / self.prompt_ms } else { 0.0 },
            "predicted_n": self.predicted_n, "predicted_ms": self.predicted_ms,
            "predicted_per_second": if self.predicted_ms > 0.0 { self.predicted_n as f64 * 1e3 / self.predicted_ms } else { 0.0 },
            "cache_n": self.cache_n,
        })
    }
}

enum Out {
    Token(u32),
    Done { timings: Timings, finish: &'static str },
    Err(String),
}

struct Job {
    prompt: Vec<u32>,
    params: SamplerParams,
    max_tokens: usize,
    stops: Vec<u32>,
    out: tmpsc::UnboundedSender<Out>,
}

#[derive(Default)]
struct Metrics {
    requests: u64,
    cancelled: u64,
    prompt_tokens: u64,
    generated_tokens: u64,
    last: Option<Timings>,
}

struct AppState {
    info: Info,
    tok: Tokenizer,
    tpl: ChatTemplate,
    stop_ids: Vec<u32>,
    health: Arc<Mutex<Health>>,
    metrics: Arc<Mutex<Metrics>>,
    jobs: Mutex<mpsc::Sender<Job>>,
}

type Loader = Box<dyn FnOnce(&dyn Fn(&str, f32)) -> Result<Box<dyn Engine>> + Send>;

/// Serve the contract on `addr` (e.g. `127.0.0.1:8090`). `load` runs on the worker thread and may report progress
/// as (stage, fraction); `/health` says `loading` until it returns.
pub fn run(addr: &str, info: Info, load: Loader) -> Result<()> {
    let tok = Tokenizer::open(&info.model_dir)?;
    let tpl = ChatTemplate::open(&info.model_dir, None)?;
    let stop_ids = info.stop_tokens.iter().filter_map(|s| tok.token_id(s)).collect();
    let health = Arc::new(Mutex::new(Health::Loading { stage: "starting".into(), progress: 0.0 }));
    let metrics = Arc::new(Mutex::new(Metrics::default()));
    let (tx, rx) = mpsc::channel::<Job>();
    {
        let health = health.clone();
        let metrics = metrics.clone();
        std::thread::spawn(move || {
            let h2 = health.clone();
            let progress = move |stage: &str, p: f32| *h2.lock().unwrap() = Health::Loading { stage: stage.into(), progress: p };
            let mut engine = match load(&progress) {
                Ok(e) => e,
                Err(e) => {
                    eprintln!("load failed: {e:#}");
                    *health.lock().unwrap() = Health::Failed(format!("{e:#}"));
                    return;
                }
            };
            *health.lock().unwrap() = Health::Ready;
            eprintln!("ready");
            let mut live = Live::default();
            while let Ok(job) = rx.recv() {
                match run_job(engine.as_mut(), &job, &mut live) {
                    Ok((t, finish)) => {
                        let mut m = metrics.lock().unwrap();
                        m.requests += 1;
                        m.cancelled += (finish == "cancelled") as u64;
                        m.prompt_tokens += t.prompt_n as u64;
                        m.generated_tokens += t.predicted_n as u64;
                        m.last = Some(t.clone());
                        let _ = job.out.send(Out::Done { timings: t, finish });
                    }
                    Err(e) => {
                        live = Live::default();
                        eprintln!("job failed: {e:#}");
                        let _ = job.out.send(Out::Err(format!("{e:#}")));
                    }
                }
            }
        });
    }
    let st = Arc::new(AppState { info, tok, tpl, stop_ids, health, metrics, jobs: Mutex::new(tx) });
    let app = Router::new()
        .route("/v1/chat/completions", post(chat))
        .route("/health", get(health_h))
        .route("/capabilities", get(capabilities))
        .route("/metrics", get(metrics_h))
        .route("/v1/models", get(models))
        .with_state(st);
    let rt = tokio::runtime::Runtime::new()?;
    rt.block_on(async {
        let listener = tokio::net::TcpListener::bind(addr).await?;
        eprintln!("listening on {addr}");
        axum::serve(listener, app).await?;
        Ok(())
    })
}

/// The engine's live sequence: tokens whose effect is in its state, and the logits after the last of them.
#[derive(Default)]
struct Live {
    tokens: Vec<u32>,
    logits: Vec<f32>,
}

/// Generate until a stop token, the token limit, or the client going away (the receiver closing). A prompt that
/// extends the live sequence only feeds the new tokens (agent turns: system + history + new message); anything else
/// resets (recurrent state can't rewind). The VRAM hot tier of the cache split (DESIGN 1b.1).
fn run_job(e: &mut dyn Engine, job: &Job, live: &mut Live) -> Result<(Timings, &'static str)> {
    let t0 = Instant::now();
    let n = job.prompt.len();
    let extends = n >= live.tokens.len() && job.prompt[..live.tokens.len()] == live.tokens[..];
    let reuse = if !live.tokens.is_empty() && extends && (n > live.tokens.len() || !live.logits.is_empty()) {
        live.tokens.len()
    } else {
        0
    };
    let mut logits = if reuse == n {
        std::mem::take(&mut live.logits)
    } else {
        if reuse == 0 {
            e.reset();
        }
        live.tokens.truncate(reuse);
        live.logits.clear();
        e.prefill(&job.prompt[reuse..], reuse)?
    };
    live.tokens = job.prompt.clone();
    let mut t = Timings { prompt_n: n, cache_n: reuse, prompt_ms: t0.elapsed().as_secs_f64() * 1e3, ..Default::default() };
    let t1 = Instant::now();
    let mut gen: Vec<u32> = vec![];
    let finish = loop {
        if job.out.is_closed() {
            break "cancelled";
        }
        let pos = n + gen.len();
        let next = sample(&logits, &job.params, &gen, pos as u64);
        if job.stops.contains(&next) {
            break "stop";
        }
        gen.push(next);
        let _ = job.out.send(Out::Token(next));
        if gen.len() >= job.max_tokens || pos + 1 >= e.ctx() {
            break "length";
        }
        logits = e.step(next, pos)?;
        live.tokens.push(next);
    };
    live.logits = logits;
    t.predicted_n = gen.len();
    t.predicted_ms = t1.elapsed().as_secs_f64() * 1e3;
    Ok((t, finish))
}

fn err(code: StatusCode, msg: impl Into<String>) -> Response {
    (code, Json(json!({"error": {"message": msg.into(), "type": "invalid_request_error"}}))).into_response()
}

async fn health_h(State(st): State<Arc<AppState>>) -> Response {
    let h = st.health.lock().unwrap().clone();
    match h {
        Health::Loading { stage, progress } => (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"status": "loading", "stage": stage, "progress": progress}))).into_response(),
        Health::Ready => Json(json!({"status": "ready"})).into_response(),
        Health::Failed(r) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"status": "failed", "reason": r}))).into_response(),
    }
}

async fn capabilities(State(st): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({
        "contract": CONTRACT_VERSION,
        "model": st.info.model,
        "ctx": st.info.ctx,
        "slots": 1,
        "features": {"tools": true, "thinking": true, "streaming": true, "logprobs": false, "grammar": false,
                     "vision": false, "tokenize": false, "raw_completion": false, "speculation": false},
        "extra": st.info.extra,
    }))
}

async fn metrics_h(State(st): State<Arc<AppState>>) -> Json<Value> {
    let m = st.metrics.lock().unwrap();
    Json(json!({
        "requests": m.requests, "cancelled": m.cancelled,
        "prompt_tokens_total": m.prompt_tokens, "generated_tokens_total": m.generated_tokens,
        "last": m.last.as_ref().map(Timings::json),
        "extra": {},
    }))
}

async fn models(State(st): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({"object": "list", "data": [{"id": st.info.model, "object": "model", "owned_by": "bespoke"}]}))
}

/// Canonical messages → template input: content as text (a string, or text parts joined; anything else is a
/// capability we don't have), and tool-call `arguments` (a JSON string in the OpenAI format) parsed into the mapping
/// chat templates iterate (moved from the old server's request.rs).
fn text_content(messages: &Value) -> Result<Value, String> {
    let mut out = vec![];
    for m in messages.as_array().ok_or("messages must be an array")? {
        let mut m = m.clone();
        if let Some(calls) = m.get_mut("tool_calls").and_then(Value::as_array_mut) {
            for c in calls {
                let f = if c.get("function").is_some() { c.get_mut("function").unwrap() } else { c };
                if let Some(Value::String(a)) = f.get("arguments") {
                    let parsed = if a.trim().is_empty() { Some(Value::Object(Map::new())) } else { serde_json::from_str::<Value>(a).ok().filter(Value::is_object) };
                    if let Some(v) = parsed {
                        f["arguments"] = v;
                    }
                }
            }
        }
        if let Some(Value::Array(parts)) = m.get("content") {
            let mut s = String::new();
            for p in parts {
                match p.get("type").and_then(Value::as_str) {
                    Some("text") => s.push_str(p.get("text").and_then(Value::as_str).unwrap_or("")),
                    Some(t) => return Err(format!("capability not supported: content part type {t:?} (vision)")),
                    None => return Err("content part without type".into()),
                }
            }
            m["content"] = Value::String(s);
        }
        out.push(m);
    }
    Ok(Value::Array(out))
}

fn f(req: &Value, k: &str) -> Option<f64> {
    req.get(k).and_then(Value::as_f64)
}

async fn chat(State(st): State<Arc<AppState>>, Json(req): Json<Value>) -> Response {
    if !matches!(*st.health.lock().unwrap(), Health::Ready) {
        return err(StatusCode::SERVICE_UNAVAILABLE, "core is not ready (see /health)");
    }
    // Capabilities this core doesn't have: reject, never emulate (DESIGN 1b.1).
    if req.get("response_format").and_then(|r| r.get("type")).and_then(Value::as_str).is_some_and(|t| t != "text") {
        return err(StatusCode::BAD_REQUEST, "capability not supported: grammar (response_format)");
    }
    if req.get("logprobs").and_then(Value::as_bool) == Some(true) {
        return err(StatusCode::BAD_REQUEST, "capability not supported: logprobs");
    }
    if let Some(tc) = req.get("tool_choice") {
        if !matches!(tc.as_str(), Some("auto") | Some("none")) {
            return err(StatusCode::BAD_REQUEST, "capability not supported: forced tool_choice (needs grammar)");
        }
    }
    if req.get("n").and_then(Value::as_u64).is_some_and(|n| n > 1) {
        return err(StatusCode::BAD_REQUEST, "capability not supported: n > 1");
    }
    let messages = match req.get("messages").map(text_content) {
        Some(Ok(m)) => m,
        Some(Err(e)) => return err(StatusCode::BAD_REQUEST, e),
        None => return err(StatusCode::BAD_REQUEST, "missing messages"),
    };
    let tools = req.get("tools").filter(|t| t.as_array().is_some_and(|a| !a.is_empty())).cloned();
    let tools = if req.get("tool_choice").and_then(Value::as_str) == Some("none") { None } else { tools };
    // Canonical thinking control: reasoning_effort (the shell maps every client dialect onto it). Template kwargs:
    // enable_thinking = effort != none, plus the level for templates that use one. Explicit chat_template_kwargs win.
    let effort = req.get("reasoning_effort").and_then(Value::as_str).unwrap_or(&st.info.default_effort).to_owned();
    if !matches!(effort.as_str(), "none" | "low" | "medium" | "high") {
        return err(StatusCode::BAD_REQUEST, format!("reasoning_effort must be none, low, medium or high (got {effort:?})"));
    }
    let mut kwargs: Map<String, Value> = req.get("chat_template_kwargs").and_then(Value::as_object).cloned().unwrap_or_default();
    kwargs.entry("enable_thinking").or_insert(Value::Bool(effort != "none"));
    if effort != "none" {
        kwargs.entry("reasoning_effort").or_insert(Value::String(effort));
    }
    let prompt_text = match st.tpl.render(&messages, tools.as_ref(), true, &kwargs) {
        Ok(p) => p,
        Err(e) => return err(StatusCode::BAD_REQUEST, format!("{e:#}")),
    };
    let in_reasoning = prompt_text.ends_with("<think>\n");
    let prompt = match st.tok.encode(&prompt_text) {
        Ok(p) => p,
        Err(e) => return err(StatusCode::BAD_REQUEST, format!("{e:#}")),
    };
    let ctx = st.info.ctx;
    if prompt.len() >= ctx {
        return err(StatusCode::BAD_REQUEST, format!("Input length ({}) exceeds model's maximum context length ({ctx}).", prompt.len()));
    }
    let requested = req.get("max_completion_tokens").or(req.get("max_tokens")).and_then(Value::as_u64).unwrap_or(65536) as usize;
    let max_tokens = requested.min(ctx - prompt.len());
    let d = &st.info.sampler;
    let params = SamplerParams {
        temperature: f(&req, "temperature").map(|v| v as f32).unwrap_or(d.temperature),
        top_k: req.get("top_k").and_then(Value::as_u64).map(|v| v as usize).unwrap_or(d.top_k),
        top_p: f(&req, "top_p").map(|v| v as f32).unwrap_or(d.top_p),
        min_p: f(&req, "min_p").map(|v| v as f32).unwrap_or(d.min_p),
        presence_penalty: f(&req, "presence_penalty").map(|v| v as f32).unwrap_or(d.presence_penalty),
        frequency_penalty: f(&req, "frequency_penalty").map(|v| v as f32).unwrap_or(d.frequency_penalty),
        repetition_penalty: f(&req, "repetition_penalty").map(|v| v as f32).unwrap_or(d.repetition_penalty),
        seed: req.get("seed").and_then(Value::as_u64).unwrap_or(d.seed),
        ..d.clone()
    };
    let stop_strings: Vec<String> = match req.get("stop") {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a.iter().filter_map(|s| s.as_str().map(str::to_owned)).collect(),
        _ => vec![],
    };
    let (otx, orx) = tmpsc::unbounded_channel();
    let n_prompt = prompt.len();
    let job = Job { prompt, params, max_tokens, stops: st.stop_ids.clone(), out: otx };
    if st.jobs.lock().unwrap().send(job).is_err() {
        return err(StatusCode::INTERNAL_SERVER_ERROR, "engine worker is gone");
    }
    let id = format!("chatcmpl-{}", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos());
    let gen = Gen { st: st.clone(), rx: orx, parser: Parser::new(in_reasoning, tools.as_ref()), ids: vec![], printed: 0, stop_strings, n_prompt };
    if req.get("stream").and_then(Value::as_bool) == Some(true) {
        stream_response(gen, id).await
    } else {
        full_response(gen, id).await
    }
}

/// Turns worker tokens into parser events (UTF-8-safe incremental decode, stop strings).
struct Gen {
    st: Arc<AppState>,
    rx: tmpsc::UnboundedReceiver<Out>,
    parser: Parser,
    ids: Vec<u32>,
    printed: usize,
    stop_strings: Vec<String>,
    n_prompt: usize,
}

enum Step {
    Events(Vec<Event>),
    /// (events, timings, finish reason)
    End(Vec<Event>, Timings, &'static str),
    Error(String),
}

impl Gen {
    async fn next(&mut self) -> Step {
        match self.rx.recv().await {
            Some(Out::Token(t)) => {
                self.ids.push(t);
                let s = match self.st.tok.decode(&self.ids) {
                    Ok(s) => s,
                    Err(e) => return Step::Error(format!("{e:#}")),
                };
                if s.ends_with('\u{fffd}') {
                    return Step::Events(vec![]);
                }
                // Stop strings: cut the text there and end (closing the receiver cancels the worker).
                if let Some(cut) = self.stop_strings.iter().filter_map(|x| s[self.printed.min(s.len())..].find(x.as_str()).map(|i| self.printed + i)).min() {
                    let mut ev = self.parser.feed(&s[self.printed..cut]);
                    ev.extend(self.parser.finish());
                    self.rx.close();
                    let t = Timings { prompt_n: self.n_prompt, predicted_n: self.ids.len(), ..Default::default() };
                    return Step::End(ev, t, "stop");
                }
                let ev = self.parser.feed(&s[self.printed..]);
                self.printed = s.len();
                Step::Events(ev)
            }
            Some(Out::Done { timings, finish }) => Step::End(self.parser.finish(), timings, finish),
            Some(Out::Err(e)) => Step::Error(e),
            None => Step::Error("engine worker closed the stream".into()),
        }
    }
}

fn usage(t: &Timings) -> Value {
    json!({"prompt_tokens": t.prompt_n, "completion_tokens": t.predicted_n, "total_tokens": t.prompt_n + t.predicted_n,
           "prompt_tokens_details": {"cached_tokens": t.cache_n}})
}

async fn full_response(mut g: Gen, id: String) -> Response {
    let (mut content, mut reasoning, mut calls) = (String::new(), String::new(), vec![]);
    let push = |ev: Vec<Event>, content: &mut String, reasoning: &mut String, calls: &mut Vec<Value>| {
        for e in ev {
            match e {
                Event::Content(s) => content.push_str(&s),
                Event::Reasoning(s) => reasoning.push_str(&s),
                Event::ToolCall { name, arguments } => {
                    let i = calls.len();
                    calls.push(openai_tool_call(i, &format!("call_{i}"), &name, &arguments));
                }
            }
        }
    };
    loop {
        match g.next().await {
            Step::Events(ev) => push(ev, &mut content, &mut reasoning, &mut calls),
            Step::End(ev, t, finish) => {
                push(ev, &mut content, &mut reasoning, &mut calls);
                let finish = if !calls.is_empty() && finish == "stop" { "tool_calls" } else { finish };
                let mut msg = json!({"role": "assistant", "content": content});
                if !reasoning.is_empty() {
                    msg["reasoning_content"] = Value::String(reasoning);
                }
                if !calls.is_empty() {
                    for c in &mut calls {
                        c.as_object_mut().unwrap().remove("index");
                    }
                    msg["tool_calls"] = Value::Array(calls);
                }
                return Json(json!({
                    "id": id, "object": "chat.completion", "model": g.st.info.model,
                    "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                    "usage": usage(&t), "timings": t.json(),
                }))
                .into_response();
            }
            Step::Error(e) => return err(StatusCode::INTERNAL_SERVER_ERROR, e),
        }
    }
}

async fn stream_response(mut g: Gen, id: String) -> Response {
    let (tx, rx) = tmpsc::unbounded_channel::<Result<SseEvent, std::convert::Infallible>>();
    let model = g.st.info.model.clone();
    tokio::spawn(async move {
        let chunk = |delta: Value, finish: Option<&str>| {
            json!({"id": id, "object": "chat.completion.chunk", "model": model,
                   "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
        };
        let send = |v: Value| tx.send(Ok(SseEvent::default().data(v.to_string()))).is_ok();
        if !send(chunk(json!({"role": "assistant", "content": ""}), None)) {
            return;
        }
        let mut n_calls = 0;
        let mut emit = |ev: Vec<Event>| -> bool {
            for e in ev {
                let d = match e {
                    Event::Content(s) => json!({"content": s}),
                    Event::Reasoning(s) => json!({"reasoning_content": s}),
                    Event::ToolCall { name, arguments } => {
                        n_calls += 1;
                        json!({"tool_calls": [openai_tool_call(n_calls - 1, &format!("call_{}", n_calls - 1), &name, &arguments)]})
                    }
                };
                if !send(chunk(d, None)) {
                    return false;
                }
            }
            true
        };
        loop {
            match g.next().await {
                // A failed send means the client went away: returning drops `g` (and its receiver), which stops
                // the worker within one step.
                Step::Events(ev) => {
                    if !emit(ev) {
                        return;
                    }
                }
                Step::End(ev, t, finish) => {
                    if !emit(ev) {
                        return;
                    }
                    let finish = if n_calls > 0 && finish == "stop" { "tool_calls" } else { finish };
                    let mut last = chunk(json!({}), Some(finish));
                    last["usage"] = usage(&t);
                    last["timings"] = t.json();
                    send(last);
                    let _ = tx.send(Ok(SseEvent::default().data("[DONE]")));
                    return;
                }
                Step::Error(e) => {
                    send(json!({"error": {"message": e}}));
                    return;
                }
            }
        }
    });
    Sse::new(tokio_stream::wrappers::UnboundedReceiverStream::new(rx)).keep_alive(KeepAlive::default()).into_response()
}
