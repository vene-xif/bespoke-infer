//! llama-server native endpoints some clients use (WORKPLAN 1.4): Pi's classifier (`models.classify()` on local
//! models) calls `/tokenize`, `/apply-template` and `/completion` with `n_probs`; its `/llama` extension and chat UIs
//! read `/props`. Shapes follow llama.cpp's server.

use crate::server::{err, now, overflow, params_from, stop_strings, submit_ext, timings_json, AppState};
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};
use std::sync::Arc;

pub async fn props(State(st): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({
        "chat_template": st.tpl.source,
        "default_generation_settings": {"n_ctx": st.n_ctx, "params": {"temperature": st.defaults.temperature,
            "top_k": st.defaults.top_k, "top_p": st.defaults.top_p, "min_p": st.defaults.min_p}},
        "n_ctx": st.n_ctx,
        "total_slots": 1,
        "model_alias": st.model_name,
        "model_path": st.model_name,
        "modalities": {"vision": st.vision, "audio": false},
        "build_info": format!("bespoke {}", env!("CARGO_PKG_VERSION")),
        "models_autoload": false,
    }))
}

fn piece(st: &AppState, id: u32) -> String {
    st.tok.decode(&[id]).unwrap_or_default()
}

pub async fn tokenize(State(st): State<Arc<AppState>>, Json(req): Json<Value>) -> Response {
    let Some(content) = req.get("content").and_then(|c| c.as_str()) else { return err(StatusCode::BAD_REQUEST, "content required") };
    let ids = match st.tok.encode(content) {
        Ok(i) => i,
        Err(e) => return err(StatusCode::BAD_REQUEST, e),
    };
    let with_pieces = req.get("with_pieces").and_then(|v| v.as_bool()).unwrap_or(false);
    let tokens: Vec<Value> = if with_pieces {
        ids.iter().map(|&i| json!({"id": i, "piece": piece(&st, i)})).collect()
    } else {
        ids.iter().map(|&i| json!(i)).collect()
    };
    Json(json!({"tokens": tokens})).into_response()
}

pub async fn detokenize(State(st): State<Arc<AppState>>, Json(req): Json<Value>) -> Response {
    let ids: Vec<u32> = req
        .get("tokens")
        .and_then(|t| t.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_u64().map(|v| v as u32)).collect())
        .unwrap_or_default();
    match st.tok.decode(&ids) {
        Ok(content) => Json(json!({"content": content})).into_response(),
        Err(e) => err(StatusCode::BAD_REQUEST, e),
    }
}

pub async fn apply_template(State(st): State<Arc<AppState>>, Json(req): Json<Value>) -> Response {
    let Some(messages) = req.get("messages") else { return err(StatusCode::BAD_REQUEST, "messages required") };
    let (messages, images) = match crate::request::normalize_messages(messages, st.vision) {
        Ok(m) => m,
        Err(e) => return err(StatusCode::BAD_REQUEST, e),
    };
    let _ = &images;
    let tools = req.get("tools").filter(|t| t.as_array().is_some_and(|a| !a.is_empty()));
    let kwargs = crate::request::thinking_kwargs(&req, st.default_thinking);
    match st.tpl.render(&messages, tools, true, &kwargs) {
        Ok(prompt) => Json(json!({"prompt": prompt})).into_response(),
        Err(e) => err(StatusCode::BAD_REQUEST, format!("{e:#}")),
    }
}

/// llama.cpp `/completion`: `prompt` (string or token ids), `n_predict`, `n_probs` (pre-sampling top log-probs per
/// generated token, as `completion_probabilities`), the usual sampling fields. Not streamed.
pub async fn completion(State(st): State<Arc<AppState>>, Json(req): Json<Value>) -> Response {
    if let Some(r) = crate::server::not_ready(&st) {
        return r;
    }
    let prompt: Vec<u32> = match req.get("prompt") {
        Some(Value::String(s)) => match st.tok.encode(s) {
            Ok(p) => p,
            Err(e) => return err(StatusCode::BAD_REQUEST, e),
        },
        Some(Value::Array(a)) => a.iter().filter_map(|x| x.as_u64().map(|v| v as u32)).collect(),
        _ => return err(StatusCode::BAD_REQUEST, "prompt (string or token array) required"),
    };
    if prompt.is_empty() {
        return err(StatusCode::BAD_REQUEST, "empty prompt");
    }
    if prompt.len() >= st.n_ctx {
        return overflow(prompt.len(), st.n_ctx);
    }
    if req.get("stream").and_then(|v| v.as_bool()) == Some(true) {
        return err(StatusCode::BAD_REQUEST, "streaming /completion is not supported; use /v1/chat/completions");
    }
    let params = params_from(&req, &st.defaults);
    let n_predict = req.get("n_predict").or_else(|| req.get("max_tokens")).and_then(|x| x.as_i64()).unwrap_or(-1);
    let n_predict = if n_predict < 0 { st.default_max_tokens } else { n_predict as usize };
    let max_tokens = crate::request::clamp_max_tokens(n_predict, prompt.len(), st.n_ctx);
    let n_probs = req.get("n_probs").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
    let n_prompt = prompt.len();
    let stops = stop_strings(&req);
    let (mut rx, stats, probs) = match submit_ext(&st, prompt, params, max_tokens, None, n_probs, Vec::new()) {
        Ok(r) => r,
        Err(r) => return r,
    };
    let mut ids = vec![];
    while let Some(msg) = rx.recv().await {
        match msg {
            Ok(t) => ids.push(t),
            Err(e) => return err(StatusCode::INTERNAL_SERVER_ERROR, e),
        }
    }
    let mut content = st.tok.decode(&ids).unwrap_or_default();
    let mut stop_type = if ids.len() >= max_tokens { "limit" } else { "eos" };
    if let Some(cut) = stops.iter().filter_map(|s| content.find(s.as_str())).min() {
        content.truncate(cut);
        stop_type = "word";
    }
    let probs = probs.lock().unwrap().clone();
    let entry = |id: u32, lp: f32| {
        let p = piece(&st, id);
        json!({"id": id, "token": p, "bytes": p.as_bytes(), "logprob": lp})
    };
    // One entry per generated position (an EOS that ended generation still has its distribution recorded).
    let completion_probabilities: Vec<Value> = probs
        .iter()
        .enumerate()
        .map(|(i, top)| {
            let id = ids.get(i).copied().or_else(|| st.eos_ids.first().copied()).unwrap_or(0);
            let lp = top.iter().find(|x| x.0 == id).map(|x| x.1).unwrap_or(f32::NEG_INFINITY);
            let mut e = entry(id, if lp.is_finite() { lp } else { -1e9 });
            e["top_logprobs"] = Value::Array(top.iter().map(|&(t, l)| entry(t, l)).collect());
            e
        })
        .collect();
    let s = stats.lock().unwrap().clone();
    Json(json!({
        "index": 0, "content": content, "tokens": ids, "id_slot": 0, "stop": true, "model": st.model_name,
        "tokens_predicted": ids.len(), "tokens_evaluated": n_prompt, "stop_type": stop_type,
        "tokens_cached": s.as_ref().map(|x| x.reused_tokens).unwrap_or(0),
        "timings": timings_json(&s), "created": now(),
        "completion_probabilities": completion_probabilities,
    }))
    .into_response()
}
