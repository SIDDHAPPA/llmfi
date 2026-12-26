//! OpenAI-compatible HTTP API. One engine thread serves requests in order from a bounded queue.

use crate::engine::{Engine, Finish, Params, Timing};
use crate::mem;
use crate::tokenizer::{Message, Tokenizer};
use anyhow::{Context, Result};
use axum::extract::rejection::JsonRejection;
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::{header, StatusCode};
use axum::middleware::{self, Next};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::{stream, StreamExt};
use serde::Deserialize;
use serde_json::{json, Value};
use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;

const QUEUE: usize = 32;

enum Update {
    Text(String),
    Done(Finish, Timing),
    Failed(String),
}

struct Job {
    prompt: Vec<u32>,
    params: Params,
    tx: mpsc::UnboundedSender<Update>,
}

#[derive(Clone)]
struct App {
    jobs: mpsc::Sender<Job>,
    tok: Arc<Tokenizer>,
    model_id: Arc<str>,
    key: Option<Arc<str>>,
    ctx: usize,
    info: Arc<Value>,
    last: Arc<Mutex<Value>>,
    ids: Arc<AtomicU64>,
}

pub struct Config {
    pub addr: SocketAddr,
    pub model_id: String,
    pub api_key: Option<String>,
}

pub fn serve(mut engine: Engine, cfg: Config) -> Result<()> {
    let (jobs, mut rx) = mpsc::channel::<Job>(QUEUE);
    let last = Arc::new(Mutex::new(Value::Null));
    let app = App {
        jobs,
        tok: engine.tok.clone(),
        model_id: cfg.model_id.into(),
        key: cfg.api_key.map(Into::into),
        ctx: engine.model.ctx(),
        info: Arc::new(json!({
            "parameters": engine.model.parameters,
            "context": engine.model.ctx(),
            "threads": engine.model.threads(),
            "memory_plan": engine.model.plan,
        })),
        last: last.clone(),
        ids: Arc::new(AtomicU64::new(1)),
    };
    std::thread::Builder::new().name("engine".into()).spawn(move || {
        while let Some(Job { prompt, params, tx }) = rx.blocking_recv() {
            if tx.is_closed() {
                continue;
            }
            let alive = || !tx.is_closed();
            let r = engine.generate(&prompt, &params, &alive, &mut |s| tx.send(Update::Text(s.into())).is_ok());
            let c = &engine.model.cache;
            match r {
                Ok((finish, t)) => {
                    *last.lock().unwrap() = json!({
                        "timing": t, "totals": c.stats, "experts_in_ram": c.resident(),
                        "expert_cache_bytes": c.used(), "expert_cache_limit": c.cap(),
                    });
                    let _ = tx.send(Update::Done(finish, t));
                }
                Err(e) => {
                    eprintln!("generation failed: {e:#}");
                    let _ = tx.send(Update::Failed("generation failed; see the server log".into()));
                }
            }
        }
    })?;

    let routes = Router::new()
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat))
        .route("/v1/completions", post(completions))
        .route("/stats", get(stats))
        .route_layer(middleware::from_fn_with_state(app.clone(), auth))
        .route("/", get(page))
        .route("/health", get(|| async { Json(json!({"status": "ok"})) }))
        .layer(DefaultBodyLimit::max(8 << 20))
        .with_state(app);
    tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build()?.block_on(async {
        let l = tokio::net::TcpListener::bind(cfg.addr).await.with_context(|| format!("cannot listen on {}", cfg.addr))?;
        let addr = l.local_addr()?;
        eprintln!("ready: http://{addr}/v1");
        eprintln!("chat in the browser: http://{addr}");
        tokio::select! {
            r = axum::serve(l, routes) => r?,
            _ = tokio::signal::ctrl_c() => {}
        }
        Ok(())
    })
}

/// The chat page. It holds no secrets, so it needs no key; its requests to the API do.
async fn page() -> impl IntoResponse {
    let policy = "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; \
                  base-uri 'none'; form-action 'none'; frame-ancestors 'none'";
    ([(header::CONTENT_SECURITY_POLICY, policy)], Html(include_str!("chat.html")))
}

struct ApiError(StatusCode, String);

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let kind = if self.0.is_client_error() { "invalid_request_error" } else { "server_error" };
        (self.0, Json(json!({"error": {"message": self.1, "type": kind}}))).into_response()
    }
}

fn bad(m: impl Into<String>) -> ApiError {
    ApiError(StatusCode::BAD_REQUEST, m.into())
}

async fn auth(State(app): State<App>, req: Request, next: Next) -> Response {
    if let Some(key) = &app.key {
        let given = req.headers().get(header::AUTHORIZATION).and_then(|h| h.to_str().ok());
        let given = given.and_then(|h| h.strip_prefix("Bearer ")).unwrap_or("");
        // Compare without stopping at the first difference.
        let same = given.len() == key.len() && given.bytes().zip(key.bytes()).fold(0, |d, (a, b)| d | (a ^ b)) == 0;
        if !same {
            return ApiError(StatusCode::UNAUTHORIZED, "missing or wrong API key".into()).into_response();
        }
    }
    next.run(req).await
}

async fn models(State(app): State<App>) -> Json<Value> {
    Json(json!({"object": "list", "data": [{"id": &*app.model_id, "object": "model", "owned_by": "llmfi"}]}))
}

async fn stats(State(app): State<App>) -> Json<Value> {
    let (now, peak) = mem::usage();
    Json(json!({
        "model": &*app.model_id, "engine": &*app.info,
        "process_memory_bytes": now, "process_memory_peak_bytes": peak,
        "last_request": *app.last.lock().unwrap(),
    }))
}

#[derive(Deserialize)]
#[serde(untagged)]
enum OneOrMany {
    One(String),
    Many(Vec<String>),
}

#[derive(Deserialize)]
struct Common {
    max_tokens: Option<usize>,
    max_completion_tokens: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    seed: Option<i64>,
    stop: Option<OneOrMany>,
    #[serde(default)]
    stream: bool,
    n: Option<usize>,
    stream_options: Option<StreamOptions>,
}

#[derive(Deserialize)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}

#[derive(Deserialize)]
struct ChatRequest {
    messages: Vec<ChatMessage>,
    tools: Option<Vec<Value>>,
    #[serde(flatten)]
    common: Common,
}

#[derive(Deserialize)]
struct ChatMessage {
    role: String,
    content: Option<Content>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Content {
    Text(String),
    Parts(Vec<Value>),
}

#[derive(Deserialize)]
struct CompletionRequest {
    prompt: String,
    #[serde(flatten)]
    common: Common,
}

impl Common {
    fn params(&self) -> Result<Params, ApiError> {
        let range = |name: &str, v: Option<f32>, default: f32, lo: f32, hi: f32| match v.unwrap_or(default) {
            v if (lo..=hi).contains(&v) => Ok(v),
            _ => Err(bad(format!("{name} must be between {lo} and {hi}"))),
        };
        if self.n.unwrap_or(1) != 1 {
            return Err(bad("only n=1 is supported"));
        }
        let stop = match &self.stop {
            None => vec![],
            Some(OneOrMany::One(s)) => vec![s.clone()],
            Some(OneOrMany::Many(v)) => v.clone(),
        };
        if stop.len() > 16 || stop.iter().any(|s| s.is_empty() || s.len() > 1000) {
            return Err(bad("stop takes up to 16 non-empty strings"));
        }
        let now = || SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
        Ok(Params {
            max_tokens: self.max_completion_tokens.or(self.max_tokens).unwrap_or(usize::MAX),
            // Defaults recommended for Qwen3 instruct models.
            temperature: range("temperature", self.temperature, 0.7, 0.0, 2.0)?,
            top_p: range("top_p", self.top_p, 0.8, 0.0, 1.0)?,
            top_k: self.top_k.unwrap_or(20),
            presence_penalty: range("presence_penalty", self.presence_penalty, 0.0, -2.0, 2.0)?,
            frequency_penalty: range("frequency_penalty", self.frequency_penalty, 0.0, -2.0, 2.0)?,
            seed: self.seed.map_or_else(now, |s| s as u64),
            stop,
        })
    }
}

async fn chat(
    State(app): State<App>,
    body: Result<Json<ChatRequest>, JsonRejection>,
) -> Result<Response, ApiError> {
    let Json(req) = body.map_err(|e| ApiError(e.status(), e.body_text()))?;
    if req.tools.is_some_and(|t| !t.is_empty()) {
        return Err(bad("tools are not supported"));
    }
    if req.messages.is_empty() {
        return Err(bad("messages must not be empty"));
    }
    let mut messages = vec![];
    for m in req.messages {
        let role = match m.role.as_str() {
            "system" | "developer" => "system",
            "user" => "user",
            "assistant" => "assistant",
            r => return Err(bad(format!("unsupported role {r:?}"))),
        };
        let content = match m.content {
            None => String::new(),
            Some(Content::Text(t)) => t,
            Some(Content::Parts(p)) => {
                let texts: Option<Vec<&str>> =
                    p.iter().map(|p| if p["type"] == "text" { p["text"].as_str() } else { None }).collect();
                texts.ok_or_else(|| bad("only text content is supported"))?.concat()
            }
        };
        messages.push(Message { role: role.into(), content });
    }
    let prompt = app.tok.chat(&messages);
    respond(app, prompt, req.common, true).await
}

async fn completions(
    State(app): State<App>,
    body: Result<Json<CompletionRequest>, JsonRejection>,
) -> Result<Response, ApiError> {
    let Json(req) = body.map_err(|e| ApiError(e.status(), e.body_text()))?;
    let mut prompt = vec![];
    app.tok.encode_with_special(&req.prompt, &mut prompt);
    respond(app, prompt, req.common, false).await
}

async fn respond(app: App, prompt: Vec<u32>, common: Common, chat: bool) -> Result<Response, ApiError> {
    let params = common.params()?;
    if prompt.is_empty() {
        return Err(bad("prompt must not be empty"));
    }
    if prompt.len() >= app.ctx {
        return Err(bad(format!("prompt has {} tokens but the context is {}", prompt.len(), app.ctx)));
    }
    let (tx, mut rx) = mpsc::unbounded_channel();
    app.jobs.try_send(Job { prompt, params, tx }).map_err(|e| match e {
        mpsc::error::TrySendError::Full(_) => ApiError(StatusCode::SERVICE_UNAVAILABLE, "queue is full; retry later".into()),
        _ => ApiError(StatusCode::INTERNAL_SERVER_ERROR, "engine stopped".into()),
    })?;

    let created = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let id = format!("{}-{created}-{}", if chat { "chatcmpl" } else { "cmpl" }, app.ids.fetch_add(1, Relaxed));
    let object = match (chat, common.stream) {
        (true, true) => "chat.completion.chunk",
        (true, false) => "chat.completion",
        _ => "text_completion",
    };
    let envelope = json!({"id": id, "object": object, "created": created, "model": &*app.model_id});

    if !common.stream {
        let mut text = String::new();
        loop {
            match rx.recv().await {
                Some(Update::Text(t)) => text.push_str(&t),
                Some(Update::Done(f, t)) => {
                    let mut r = envelope;
                    r["choices"] = if chat {
                        json!([{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": reason(f)}])
                    } else {
                        json!([{"index": 0, "text": text, "finish_reason": reason(f)}])
                    };
                    r["usage"] = usage(&t);
                    r["timing"] = json!(t);
                    return Ok(Json(r).into_response());
                }
                Some(Update::Failed(m)) => return Err(ApiError(StatusCode::INTERNAL_SERVER_ERROR, m)),
                None => return Err(ApiError(StatusCode::INTERNAL_SERVER_ERROR, "engine stopped".into())),
            }
        }
    }

    let with_usage = common.stream_options.is_some_and(|o| o.include_usage);
    let chunk = move |delta: Value, finish: Option<&str>| {
        let mut r = envelope.clone();
        let field = if chat { "delta" } else { "text" };
        r["choices"] = json!([{"index": 0, field: delta, "finish_reason": finish}]);
        r
    };
    let first = chat.then(|| chunk(json!({"role": "assistant", "content": ""}), None).to_string());
    let updates = UnboundedReceiverStream::new(rx).flat_map(move |u| stream::iter(match u {
        Update::Text(t) => vec![chunk(if chat { json!({"content": t}) } else { json!(t) }, None).to_string()],
        Update::Failed(m) => vec![json!({"error": {"message": m, "type": "server_error"}}).to_string()],
        Update::Done(f, t) => {
            let mut v = vec![chunk(if chat { json!({}) } else { json!("") }, Some(reason(f))).to_string()];
            if with_usage {
                let mut r = chunk(Value::Null, None);
                r["choices"] = json!([]);
                r["usage"] = usage(&t);
                v.push(r.to_string());
            }
            v.push("[DONE]".into());
            v
        }
    }));
    let events = stream::iter(first).chain(updates).map(|d| Ok::<_, Infallible>(Event::default().data(d)));
    Ok(Sse::new(events).keep_alive(KeepAlive::default()).into_response())
}

fn reason(f: Finish) -> &'static str {
    if f == Finish::Length { "length" } else { "stop" }
}

fn usage(t: &Timing) -> Value {
    json!({
        "prompt_tokens": t.prompt_tokens, "completion_tokens": t.completion_tokens,
        "total_tokens": t.prompt_tokens + t.completion_tokens,
        "prompt_tokens_details": {"cached_tokens": t.cached_tokens},
    })
}
