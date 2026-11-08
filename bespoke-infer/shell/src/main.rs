//! bespoke-shell v0 (DESIGN 1b, WORKPLAN S.5): the fixed serving layer. Reads one TOML config, starts cores on
//! demand (one at a time), normalises client dialects to the canonical contract, proxies `/v1/chat/completions`
//! (streaming passed through byte for byte; a client disconnect closes the core connection, which cancels), serves a
//! small admin API, and writes a JSON-lines request log.
//!
//! Usage: bespoke-shell <config.toml>

mod config;
mod cores;
mod dialect;

use anyhow::Result;
use axum::body::Body;
use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use bytes::Bytes;
use cores::{Cores, Lease};
use serde_json::{json, Value};
use std::io::Write;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

struct App {
    cores: Cores,
    log_dir: std::path::PathBuf,
    keys: Vec<String>,
    default_effort: String,
    log: Mutex<std::fs::File>,
    requests: AtomicU64,
    failed: AtomicU64,
}

fn err(code: StatusCode, msg: impl Into<String>) -> Response {
    (code, Json(json!({"error": {"message": msg.into(), "type": "invalid_request_error"}}))).into_response()
}

fn authorized(app: &App, h: &HeaderMap) -> bool {
    app.keys.is_empty()
        || h.get("authorization").and_then(|v| v.to_str().ok()).and_then(|v| v.strip_prefix("Bearer ")).is_some_and(|k| app.keys.iter().any(|x| x == k))
}

fn now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs_f64()
}

fn main() -> Result<()> {
    let path = std::env::args().nth(1).ok_or_else(|| anyhow::anyhow!("usage: bespoke-shell <config.toml>"))?;
    let cfg = config::Config::load(std::path::Path::new(&path))?;
    std::fs::create_dir_all(&cfg.shell.log_dir)?;
    let log = std::fs::OpenOptions::new().create(true).append(true).open(cfg.shell.log_dir.join("requests.jsonl"))?;
    let addr = format!("{}:{}", cfg.shell.host, cfg.shell.port);
    let app = Arc::new(App {
        cores: Cores::new(cfg.cores, cfg.shell.log_dir.clone()),
        log_dir: cfg.shell.log_dir.clone(),
        keys: cfg.shell.api_keys,
        default_effort: cfg.shell.default_effort,
        log: Mutex::new(log),
        requests: AtomicU64::new(0),
        failed: AtomicU64::new(0),
    });
    let router = Router::new()
        .route("/v1/chat/completions", post(chat))
        .route("/v1/models", get(models))
        .route("/health", get(|| async { Json(json!({"status": "ok"})) }))
        .route("/", get(|| async { axum::response::Html(include_str!("../ui/index.html")) }))
        .route("/admin/requests", get(admin_requests))
        .route("/admin/cores/{name}/capabilities", get(admin_capabilities))
        .route("/admin/cores/{name}/log", get(admin_log))
        .route("/admin/cores", get(admin_cores))
        .route("/admin/cores/{name}/load", post(admin_load))
        .route("/admin/cores/{name}/unload", post(admin_unload))
        .route("/admin/cores/{name}/health", get(admin_health))
        .route("/admin/metrics", get(admin_metrics))
        .with_state(app.clone());
    tokio::runtime::Runtime::new()?.block_on(async {
        let listener = tokio::net::TcpListener::bind(&addr).await?;
        eprintln!("bespoke-shell listening on {addr}");
        // On SIGTERM / SIGINT: stop accepting, then stop the active core (a killed shell must not leave an orphaned
        // core holding RAM / VRAM; one engine at a time).
        let shutdown = async {
            let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).expect("SIGTERM handler");
            tokio::select! {
                _ = term.recv() => {}
                _ = tokio::signal::ctrl_c() => {}
            }
            eprintln!("shutting down");
        };
        axum::serve(listener, router).with_graceful_shutdown(shutdown).await?;
        app.cores.stop_all().await;
        Ok(())
    })
}

async fn models(State(app): State<Arc<App>>) -> Json<Value> {
    let data: Vec<Value> = app.cores.cfg.iter().map(|c| json!({"id": c.name, "object": "model", "owned_by": "bespoke"})).collect();
    Json(json!({"object": "list", "data": data}))
}

async fn chat(State(app): State<Arc<App>>, headers: HeaderMap, Json(mut req): Json<Value>) -> Response {
    if !authorized(&app, &headers) {
        return err(StatusCode::UNAUTHORIZED, "missing or wrong API key");
    }
    app.requests.fetch_add(1, Ordering::Relaxed);
    let name = match app.cores.resolve(req.get("model").and_then(Value::as_str)) {
        Ok(n) => n,
        Err(e) => return err(StatusCode::NOT_FOUND, format!("{e:#}")),
    };
    let dialect = dialect::normalize(&mut req, &app.default_effort);
    let stream = req.get("stream").and_then(Value::as_bool) == Some(true);
    let t0 = Instant::now();
    let lease = match app.cores.acquire(&name).await {
        Ok(l) => l,
        Err(e) => {
            app.failed.fetch_add(1, Ordering::Relaxed);
            return err(StatusCode::SERVICE_UNAVAILABLE, format!("core {name}: {e:#}"));
        }
    };
    let url = lease.as_ref().unwrap().url("/v1/chat/completions");
    let resp = match app.cores.http.post(url).json(&req).send().await {
        Ok(r) => r,
        Err(e) => {
            app.failed.fetch_add(1, Ordering::Relaxed);
            return err(StatusCode::BAD_GATEWAY, format!("core {name} unreachable: {e}"));
        }
    };
    let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    let ctype = resp.headers().get("content-type").and_then(|v| v.to_str().ok()).unwrap_or("application/json").to_owned();
    let entry = json!({"ts": now(), "core": name, "stream": stream, "dialect": dialect, "status": status.as_u16(),
                       "wait_ms": t0.elapsed().as_secs_f64() * 1e3});
    let body = LogStream { inner: Box::pin(resp.bytes_stream()), tail: vec![], done: false, entry, t0, app: app.clone(), _lease: lease };
    Response::builder().status(status).header("content-type", ctype).body(Body::from_stream(body)).unwrap()
}

/// The core's response body, passed through unchanged. Holds the core lease for the response's lifetime; on drop
/// (end of body, or the client going away) writes the request-log line with the usage / timings found at the end.
struct LogStream {
    inner: Pin<Box<dyn futures_core::Stream<Item = reqwest::Result<Bytes>> + Send>>,
    tail: Vec<u8>,
    done: bool,
    entry: Value,
    t0: Instant,
    app: Arc<App>,
    _lease: Lease,
}

impl futures_core::Stream for LogStream {
    type Item = reqwest::Result<Bytes>;
    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let p = self.inner.as_mut().poll_next(cx);
        match &p {
            Poll::Ready(Some(Ok(b))) => {
                self.tail.extend_from_slice(b);
                let n = self.tail.len();
                if n > 32768 {
                    self.tail.drain(..n - 16384);
                }
            }
            Poll::Ready(None) => self.done = true,
            _ => {}
        }
        p
    }
}

impl Drop for LogStream {
    fn drop(&mut self) {
        let mut e = std::mem::take(&mut self.entry);
        e["ms"] = json!(self.t0.elapsed().as_secs_f64() * 1e3);
        e["completed"] = json!(self.done);
        // The last JSON object carrying usage: the whole body (non-stream) or the final SSE chunk.
        let text = String::from_utf8_lossy(&self.tail);
        let found = text
            .lines()
            .rev()
            .map(|l| l.strip_prefix("data: ").unwrap_or(l))
            .filter_map(|l| serde_json::from_str::<Value>(l).ok())
            .find(|v| v.get("usage").is_some() || v.get("error").is_some());
        if let Some(v) = found {
            for k in ["usage", "timings", "error"] {
                if let Some(x) = v.get(k) {
                    e[k] = x.clone();
                }
            }
            if let Some(f) = v.pointer("/choices/0/finish_reason") {
                e["finish"] = f.clone();
            }
        }
        if let Ok(mut f) = self.app.log.lock() {
            let _ = writeln!(f, "{e}");
        }
    }
}

async fn admin_cores(State(app): State<Arc<App>>, h: HeaderMap) -> Response {
    if !authorized(&app, &h) {
        return err(StatusCode::UNAUTHORIZED, "missing or wrong API key");
    }
    Json(json!({"cores": app.cores.states(), "active": app.cores.active_now().map(|a| a.0)})).into_response()
}

async fn admin_load(State(app): State<Arc<App>>, h: HeaderMap, Path(name): Path<String>) -> Response {
    if !authorized(&app, &h) {
        return err(StatusCode::UNAUTHORIZED, "missing or wrong API key");
    }
    if !app.cores.cfg.iter().any(|c| c.name == name) {
        return err(StatusCode::NOT_FOUND, format!("no core {name}"));
    }
    match app.cores.acquire(&name).await {
        Ok(_) => Json(json!({"name": name, "state": "ready"})).into_response(),
        Err(e) => err(StatusCode::SERVICE_UNAVAILABLE, format!("{e:#}")),
    }
}

async fn admin_unload(State(app): State<Arc<App>>, h: HeaderMap, Path(name): Path<String>) -> Response {
    if !authorized(&app, &h) {
        return err(StatusCode::UNAUTHORIZED, "missing or wrong API key");
    }
    Json(json!({"name": name, "unloaded": app.cores.unload(&name).await})).into_response()
}

async fn proxy_get(app: &App, name: &str, path: &str) -> Value {
    match app.cores.active_now() {
        Some((n, port)) if n == name => match app.cores.http.get(format!("http://127.0.0.1:{port}{path}")).send().await {
            Ok(r) => r.json::<Value>().await.unwrap_or(Value::Null),
            Err(e) => json!({"error": e.to_string()}),
        },
        _ => json!({"status": "not running"}),
    }
}

async fn admin_health(State(app): State<Arc<App>>, h: HeaderMap, Path(name): Path<String>) -> Response {
    if !authorized(&app, &h) {
        return err(StatusCode::UNAUTHORIZED, "missing or wrong API key");
    }
    Json(proxy_get(&app, &name, "/health").await).into_response()
}

async fn admin_metrics(State(app): State<Arc<App>>, h: HeaderMap) -> Response {
    if !authorized(&app, &h) {
        return err(StatusCode::UNAUTHORIZED, "missing or wrong API key");
    }
    let core = match app.cores.active_now() {
        Some((n, _)) => json!({"name": n, "metrics": proxy_get(&app, &n, "/metrics").await}),
        None => Value::Null,
    };
    Json(json!({"shell": {"requests": app.requests.load(Ordering::Relaxed), "failed": app.failed.load(Ordering::Relaxed)}, "core": core})).into_response()
}

/// Last `n` lines of a file (whole file read; logs are size-limited in practice for v0).
fn tail_lines(path: &std::path::Path, n: usize) -> Vec<String> {
    let text = std::fs::read_to_string(path).unwrap_or_default();
    let lines: Vec<&str> = text.lines().collect();
    lines[lines.len().saturating_sub(n)..].iter().map(|s| s.to_string()).collect()
}

#[derive(serde::Deserialize)]
struct TailQ {
    n: Option<usize>,
}

async fn admin_requests(State(app): State<Arc<App>>, h: HeaderMap, q: axum::extract::Query<TailQ>) -> Response {
    if !authorized(&app, &h) {
        return err(StatusCode::UNAUTHORIZED, "missing or wrong API key");
    }
    let rows: Vec<Value> = tail_lines(&app.log_dir.join("requests.jsonl"), q.n.unwrap_or(50)).iter().filter_map(|l| serde_json::from_str(l).ok()).rev().collect();
    Json(json!({"requests": rows})).into_response()
}

async fn admin_capabilities(State(app): State<Arc<App>>, h: HeaderMap, Path(name): Path<String>) -> Response {
    if !authorized(&app, &h) {
        return err(StatusCode::UNAUTHORIZED, "missing or wrong API key");
    }
    Json(proxy_get(&app, &name, "/capabilities").await).into_response()
}

async fn admin_log(State(app): State<Arc<App>>, h: HeaderMap, Path(name): Path<String>, q: axum::extract::Query<TailQ>) -> Response {
    if !authorized(&app, &h) {
        return err(StatusCode::UNAUTHORIZED, "missing or wrong API key");
    }
    if !app.cores.cfg.iter().any(|c| c.name == name) {
        return err(StatusCode::NOT_FOUND, format!("no core {name}"));
    }
    Json(json!({"lines": tail_lines(&app.log_dir.join(format!("core-{name}.log")), q.n.unwrap_or(200))})).into_response()
}
