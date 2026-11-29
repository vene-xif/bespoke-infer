//! The core's process: bind the contract endpoint at once, load the engine on its own thread (reporting the stage on
//! `/health`), then serve jobs (DESIGN 1b.1: `/health` loading / ready / failed, `/capabilities`, `/metrics`; a core
//! that fails to load stays up reporting `failed` so the shell can show why).

use crate::server::{AppState, Job, JobStats};
use crate::text::{ChatTemplate, Tokenizer};
use anyhow::Result;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

pub const CONTRACT_VERSION: u32 = 1;

/// Load state for `/health`.
#[derive(Clone, Debug)]
pub enum Health {
    Loading { stage: String, progress: f32 },
    Ready,
    Failed(String),
}

/// Counters for `/metrics` (required set; core-specific extras go in `extra`).
#[derive(Default, Clone, Debug)]
pub struct Metrics {
    pub requests: u64,
    pub cancelled: u64,
    pub prompt_tokens: u64,
    pub reused_tokens: u64,
    pub generated_tokens: u64,
    pub last: Option<JobStats>,
}

static METRICS: Mutex<Option<Metrics>> = Mutex::new(None);

/// Record a finished job (called by the job loop).
pub fn record(st: &JobStats, cancelled: bool) {
    let mut g = METRICS.lock().unwrap();
    let m = g.get_or_insert_with(Metrics::default);
    m.requests += 1;
    m.cancelled += cancelled as u64;
    m.prompt_tokens += st.prompt_tokens as u64;
    m.reused_tokens += st.reused_tokens as u64;
    m.generated_tokens += st.generated as u64;
    m.last = Some(st.clone());
}

pub fn metrics_json() -> Value {
    let m = METRICS.lock().unwrap().clone().unwrap_or_default();
    let last = m.last.map(|s| {
        json!({"prompt_n": s.prompt_tokens, "cache_n": s.reused_tokens, "prompt_ms": s.prompt_ms,
               "prompt_per_second": (s.prompt_tokens - s.reused_tokens) as f64 * 1e3 / s.prompt_ms.max(1e-9),
               "predicted_n": s.generated, "predicted_ms": s.predicted_ms,
               "predicted_per_second": s.generated as f64 * 1e3 / s.predicted_ms.max(1e-9),
               "draft_n": s.draft_n, "draft_n_accepted": s.draft_accepted})
    });
    json!({"requests": m.requests, "cancelled": m.cancelled, "prompt_tokens_total": m.prompt_tokens,
           "reused_tokens_total": m.reused_tokens, "generated_tokens_total": m.generated_tokens, "last": last, "extra": {}})
}

/// What a core declares about itself.
pub struct CoreInfo {
    /// Name clients use (`model`).
    pub name: String,
    /// HF model directory (tokenizer.json, chat template, config.json).
    pub model_dir: PathBuf,
    pub ctx: usize,
    /// Reply limit when the request has none (owner: 65536; clamped to the context left).
    pub max_tokens: usize,
    /// Thinking when the request doesn't say (owner: reasoning effort medium → on).
    pub default_thinking: bool,
    /// Feature flags for `/capabilities` (tools, thinking, grammar, logprobs, speculation, tokenize, raw_completion, …).
    pub features: Value,
    /// Free-form core facts (core name, machine, quant, …).
    pub extra: Value,
}

/// Bind `addr`, then run `engine` on its own thread: it builds the backend (reporting `progress(stage, fraction)`),
/// calls `ready()`, then serves jobs from the receiver until it closes (e.g. `server::worker_loop`). Blocks.
pub fn run<F>(addr: &str, info: CoreInfo, engine: F) -> Result<()>
where
    F: FnOnce(std::sync::mpsc::Receiver<Job>, &dyn Fn(&str, f32), &dyn Fn()) -> Result<()> + Send + 'static,
{
    run_with_defaults(addr, info, crate::sampler::SamplerParams::default(), engine)
}

/// Like [`run`], with core-specific default sampling parameters (used when a request omits them).
pub fn run_with_defaults<F>(addr: &str, info: CoreInfo, defaults: crate::sampler::SamplerParams, engine: F) -> Result<()>
where
    F: FnOnce(std::sync::mpsc::Receiver<Job>, &dyn Fn(&str, f32), &dyn Fn()) -> Result<()> + Send + 'static,
{
    let tok = Tokenizer::open(&info.model_dir)?;
    let tpl = ChatTemplate::open(&info.model_dir, None)?;
    // EOS markers: Ling-3.2's <|role_end|>; Inkling's <|content_model_end_sampling|>; other models use ChatML/Hy4 markers.
    let eos_ids: Vec<u32> = ["<|im_end|>", "<|endoftext|>", "<｜hy_end:opensource｜>", "<｜hy_EOT｜>", "<|role_end|>", "<|content_model_end_sampling|>"].iter().filter_map(|t| tok.token_id(t)).collect();
    if tok.token_id("<think:opensource>").is_some() {
        crate::parse::set_dialect(crate::parse::Dialect::Hy4);
    } else if tok.token_id("<|role_end|>").is_some() && tok.token_id("<arg_key>").is_some() {
        crate::parse::set_dialect(crate::parse::Dialect::Ling);
    }
    if tok.token_id("<|content_thinking|>").is_some() {
        crate::parse::set_dialect(crate::parse::Dialect::Inkling);
    }
    let health = Arc::new(Mutex::new(Health::Loading { stage: "starting".into(), progress: 0.0 }));
    // Grammar support (constrained decoding) is built while the engine loads; logits width = config vocab_size.
    let grammar_thread = {
        let model = info.model_dir.clone();
        let eos = eos_ids.clone();
        std::thread::spawn(move || -> Option<Arc<crate::constrain::GrammarFactory>> {
            let cfg: Value = serde_json::from_str(&std::fs::read_to_string(model.join("config.json")).ok()?).ok()?;
            let nv = cfg.get("text_config").unwrap_or(&cfg).get("vocab_size")?.as_u64()? as usize;
            let bytes = std::fs::read(model.join("tokenizer.json")).ok()?;
            match crate::constrain::GrammarFactory::new(&bytes, nv, &eos) {
                Ok(g) => Some(Arc::new(g)),
                Err(e) => {
                    eprintln!("[serve] constrained decoding unavailable: {e:#}");
                    None
                }
            }
        })
    };
    let (jtx, jrx) = std::sync::mpsc::channel();
    {
        let health = health.clone();
        std::thread::spawn(move || {
            let h1 = health.clone();
            let progress = move |stage: &str, p: f32| *h1.lock().unwrap() = Health::Loading { stage: stage.into(), progress: p };
            let h2 = health.clone();
            let ready = move || {
                *h2.lock().unwrap() = Health::Ready;
                eprintln!("[serve] ready");
            };
            // a panicking worker thread would otherwise leave Health::Ready forever (clients then get a
            // confusing "engine worker stopped" 500 on every request): surface it as a failed core (503)
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| engine(jrx, &progress, &ready)));
            match r {
                Ok(Ok(())) => {}
                Ok(Err(e)) => {
                    eprintln!("[serve] engine failed: {e:#}");
                    *health.lock().unwrap() = Health::Failed(format!("{e:#}"));
                }
                Err(_) => {
                    eprintln!("[serve] engine worker panicked - marking the core failed");
                    *health.lock().unwrap() = Health::Failed("core worker panicked".into());
                }
            }
        });
    }
    let grammar = grammar_thread.join().ok().flatten();
    let mut features = info.features.clone();
    if let Some(o) = features.as_object_mut() {
        o.insert("grammar".into(), Value::Bool(grammar.is_some()));
    }
    let slots = info.extra.get("slots").and_then(|v| v.as_u64()).unwrap_or(1);
    let caps = json!({"contract": CONTRACT_VERSION, "model": info.name, "ctx": info.ctx, "slots": slots, "features": features,
                      "extra": info.extra});
    let vision = features.get("vision").and_then(|v| v.as_bool()).unwrap_or(false);
    let state = Arc::new(AppState {
        vision,
        model_name: info.name,
        tpl,
        tok,
        jobs: Mutex::new(jtx),
        eos_ids,
        defaults,
        default_max_tokens: info.max_tokens,
        default_thinking: info.default_thinking,
        n_ctx: info.ctx,
        grammar,
        health,
        caps,
    });
    tokio::runtime::Runtime::new()?.block_on(crate::server::serve(state, addr))
}
