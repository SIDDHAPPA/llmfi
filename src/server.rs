//! OpenAI-compatible HTTP API. One engine thread takes requests from a bounded queue and works on
//! several at a time.

use crate::engine::{Engine, Finish, Job, Params, Timing, Update};
use crate::mem;
use crate::tokenizer::{Format, Tokenizer};
use crate::tools::{Parser, Piece};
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
use serde_json::{json, Map, Value};
use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;

const QUEUE: usize = 32;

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
            "sessions": engine.model.sessions(),
            "memory_plan": engine.model.plan,
        })),
        last: last.clone(),
        ids: Arc::new(AtomicU64::new(1)),
    };
    std::thread::Builder::new().name("engine".into()).spawn(move || {
        loop {
            // Sleep only when there is nothing to do. Requests beyond the next few stay in the channel, which is bounded.
            if engine.waiting() + engine.running() == 0 {
                let Some(job) = rx.blocking_recv() else { return };
                engine.submit(job);
            }
            while engine.waiting() < engine.model.sessions() {
                let Ok(job) = rx.try_recv() else { break };
                engine.submit(job);
            }
            engine.step();
            if let Some(t) = engine.last.take() {
                let c = &engine.model.cache;
                *last.lock().unwrap() = json!({
                    "timing": t, "totals": c.stats, "experts_in_ram": c.resident(),
                    "expert_cache_bytes": c.used(), "expert_cache_limit": c.cap(),
                });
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
    tool_choice: Option<Value>,
    parallel_tool_calls: Option<bool>,
    reasoning_effort: Option<String>,
    /// More variables for the model's chat template, such as `enable_thinking`.
    chat_template_kwargs: Option<Map<String, Value>>,
    #[serde(flatten)]
    common: Common,
}

#[derive(Deserialize)]
struct ChatMessage {
    role: String,
    content: Option<Content>,
    reasoning_content: Option<String>,
    tool_calls: Option<Vec<Value>>,
    tool_call_id: Option<String>,
    name: Option<String>,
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
            // Defaults recommended for Qwen3 instruct models, and reasonable for others.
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
    let (prompt, tools, common) = chat_prompt(&app.tok, req)?;
    respond(app, prompt, common, true, tools).await
}

/// Token ids that a chat request, given as JSON, is turned into.
pub fn inspect_chat(tok: &Tokenizer, request: &str) -> Result<Vec<u32>> {
    let (prompt, ..) = chat_prompt(tok, serde_json::from_str(request)?).map_err(|e| anyhow::anyhow!(e.1))?;
    Ok(prompt)
}

fn chat_prompt(tok: &Tokenizer, req: ChatRequest) -> Result<(Vec<u32>, Option<Tools>, Common), ApiError> {
    if req.messages.is_empty() {
        return Err(bad("messages must not be empty"));
    }
    let mut messages = vec![];
    for m in req.messages {
        let role = match m.role.as_str() {
            "system" | "developer" => "system",
            "user" => "user",
            "assistant" => "assistant",
            "tool" => "tool",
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
        let calls = m.tool_calls.unwrap_or_default().iter().map(past_call).collect::<Option<_>>();
        let calls = calls.ok_or_else(|| bad("tool_calls need a function with a name and JSON arguments"))?;
        let calls: Vec<Value> = calls;
        let mut message = json!({"role": role, "content": content});
        if !calls.is_empty() {
            message["tool_calls"] = json!(calls);
        }
        for (k, v) in [("tool_call_id", m.tool_call_id), ("name", m.name)] {
            v.into_iter().for_each(|v| message[k] = json!(v));
        }
        if let Some(t) = m.reasoning_content {
            // gpt-oss refuses messages with both an answer and thoughts; it only needs those before calls.
            match tok.format {
                Format::Harmony if calls.is_empty() || !content.is_empty() => {}
                Format::Harmony => message["thinking"] = json!(t),
                _ => message["reasoning_content"] = json!(t),
            }
        }
        messages.push(message);
    }
    let tools = Tools::new(tok, req.tools.unwrap_or_default(), req.tool_choice, req.parallel_tool_calls)?;
    let mut more = req.chat_template_kwargs.unwrap_or_default();
    if let Some(e) = req.reasoning_effort {
        more.insert("reasoning_effort".into(), json!(e));
    }
    let list = tools.as_ref().map_or(&[][..], |t| &t.list);
    let mut prompt = tok.chat(&messages, list, more).map_err(|e| bad(e.to_string()))?;
    if let Some(t) = &tools {
        tok.encode_with_special(&t.start, &mut prompt);
    }
    Ok((prompt, tools, req.common))
}

/// A call in an earlier assistant message, with its arguments as an object.
fn past_call(c: &Value) -> Option<Value> {
    let f = c.get("function")?;
    let arguments = match f.get("arguments")? {
        Value::String(s) if s.trim().is_empty() => json!({}),
        Value::String(s) => serde_json::from_str(s).ok()?,
        v => v.clone(),
    };
    let name = f.get("name")?.as_str()?;
    Some(json!({"id": c["id"], "type": "function", "function": {"name": name, "arguments": arguments}}))
}

struct Tools {
    list: Vec<Value>,
    /// What the answer has to begin with, to force a call.
    start: String,
    one_call: bool,
}

impl Tools {
    fn new(tok: &Tokenizer, tools: Vec<Value>, choice: Option<Value>, parallel: Option<bool>) -> Result<Option<Self>, ApiError> {
        let name = |t: &Value| t["function"]["name"].as_str().map(str::to_string);
        let names: Vec<String> = tools
            .iter()
            .map(|t| name(t).filter(|n| t["type"] == "function" && !n.is_empty()))
            .collect::<Option<_>>()
            .ok_or_else(|| bad("every tool must have the type \"function\" and a function name"))?;
        let mut one_call = parallel == Some(false);
        let choice = choice.unwrap_or(Value::Null);
        let start = match (choice.as_str(), name(&choice)) {
            (Some("none"), _) => return Ok(None),
            (Some("auto"), _) => String::new(),
            _ if choice.is_null() => String::new(),
            (Some("required"), _) if !names.is_empty() => match tok.format {
                Format::Harmony => "<|channel|>commentary to=functions.".into(),
                _ => "<tool_call>\n{\"name\": \"".into(),
            },
            (None, Some(n)) if names.contains(&n) => {
                one_call = true;
                match tok.format {
                    Format::Harmony => format!("<|channel|>commentary to=functions.{n} <|constrain|>json<|message|>"),
                    _ => format!("<tool_call>\n{{\"name\": {}, \"arguments\": ", json!(n)),
                }
            }
            _ => return Err(bad("tool_choice must be none, auto, required or one of the tools")),
        };
        if tools.is_empty() {
            return Ok(None);
        }
        if tok.format == Format::Plain {
            return Err(bad("tools are supported only for models that use the Qwen or gpt-oss call format"));
        }
        Ok(Some(Self { list: tools, start, one_call }))
    }
}

/// Turns the engine's text into message parts, and counts the calls.
struct Answer {
    parser: Option<Parser>,
    calls: usize,
    id: String,
}

impl Answer {
    fn pieces(&mut self, new: Vec<Piece>) -> Vec<Part> {
        new.into_iter()
            .map(|p| match p {
                Piece::Text(t) => Part::Text(t),
                Piece::Thought(t) => Part::Thought(t),
                Piece::Call { name, arguments } => {
                    self.calls += 1;
                    let id = format!("call_{}_{}", self.id, self.calls);
                    Part::Call(json!({"id": id, "type": "function", "function": {"name": name, "arguments": arguments}}))
                }
            })
            .collect()
    }
    fn push(&mut self, t: String) -> Vec<Part> {
        match &mut self.parser {
            None => vec![Part::Text(t)],
            Some(p) => {
                let new = p.push(&t);
                self.pieces(new)
            }
        }
    }
    fn finish(&mut self) -> Vec<Part> {
        let new = self.parser.as_mut().map(|p| p.finish()).unwrap_or_default();
        self.pieces(new)
    }
    fn reason(&self, f: Finish) -> &'static str {
        match f {
            Finish::Length => "length",
            _ if self.calls > 0 => "tool_calls",
            _ => "stop",
        }
    }
}

enum Part {
    Text(String),
    Thought(String),
    Call(Value),
}

async fn completions(
    State(app): State<App>,
    body: Result<Json<CompletionRequest>, JsonRejection>,
) -> Result<Response, ApiError> {
    let Json(req) = body.map_err(|e| ApiError(e.status(), e.body_text()))?;
    if req.prompt.is_empty() {
        return Err(bad("prompt must not be empty"));
    }
    let prompt = app.tok.prompt(&req.prompt);
    respond(app, prompt, req.common, false, None).await
}

async fn respond(app: App, prompt: Vec<u32>, common: Common, chat: bool, tools: Option<Tools>) -> Result<Response, ApiError> {
    let mut params = common.params()?;
    if tools.as_ref().is_some_and(|t| t.one_call) {
        params.stop.push("</tool_call>".into());
    }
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
    let number = format!("{created}-{}", app.ids.fetch_add(1, Relaxed));
    let id = format!("{}-{number}", if chat { "chatcmpl" } else { "cmpl" });
    let format = app.tok.format;
    let start = tools.map(|t| t.start).or((chat && format == Format::Harmony).then(String::new));
    let mut answer = Answer { parser: start.map(|s| Parser::new(format, &s)), calls: 0, id: number };
    let object = match (chat, common.stream) {
        (true, true) => "chat.completion.chunk",
        (true, false) => "chat.completion",
        _ => "text_completion",
    };
    let envelope = json!({"id": id, "object": object, "created": created, "model": &*app.model_id});

    if !common.stream {
        let (mut text, mut thought, mut calls) = (String::new(), String::new(), vec![]);
        let mut add = |parts: Vec<Part>| {
            for p in parts {
                match p {
                    Part::Text(t) => text.push_str(&t),
                    Part::Thought(t) => thought.push_str(&t),
                    Part::Call(c) => calls.push(c),
                }
            }
        };
        loop {
            match rx.recv().await {
                Some(Update::Text(t)) => add(answer.push(t)),
                Some(Update::Done(f, t)) => {
                    add(answer.finish());
                    let mut r = envelope;
                    r["choices"] = if chat {
                        let mut m = json!({"role": "assistant", "content": text});
                        if !thought.is_empty() {
                            m["reasoning_content"] = json!(thought);
                        }
                        if !calls.is_empty() {
                            m["tool_calls"] = json!(calls);
                            if text.is_empty() {
                                m["content"] = Value::Null;
                            }
                        }
                        json!([{"index": 0, "message": m, "finish_reason": answer.reason(f)}])
                    } else {
                        json!([{"index": 0, "text": text, "finish_reason": answer.reason(f)}])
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
    let updates = UnboundedReceiverStream::new(rx).flat_map(move |u| {
        let mut sent = 0;
        let mut send = |parts: Vec<Part>, before: usize| -> Vec<String> {
            let one = |p| match p {
                Part::Text(t) => chunk(if chat { json!({"content": t}) } else { json!(t) }, None).to_string(),
                Part::Thought(t) => chunk(json!({"reasoning_content": t}), None).to_string(),
                Part::Call(mut c) => {
                    c["index"] = json!(before + sent);
                    sent += 1;
                    chunk(json!({"tool_calls": [c]}), None).to_string()
                }
            };
            parts.into_iter().map(one).collect()
        };
        let before = answer.calls;
        stream::iter(match u {
            Update::Text(t) => send(answer.push(t), before),
            Update::Failed(m) => vec![json!({"error": {"message": m, "type": "server_error"}}).to_string()],
            Update::Done(f, t) => {
                let mut v = send(answer.finish(), before);
                v.push(chunk(if chat { json!({}) } else { json!("") }, Some(answer.reason(f))).to_string());
                if with_usage {
                    let mut r = chunk(Value::Null, None);
                    r["choices"] = json!([]);
                    r["usage"] = usage(&t);
                    v.push(r.to_string());
                }
                v.push("[DONE]".into());
                v
            }
        })
    });
    let events = stream::iter(first).chain(updates).map(|d| Ok::<_, Infallible>(Event::default().data(d)));
    Ok(Sse::new(events).keep_alive(KeepAlive::default()).into_response())
}

fn usage(t: &Timing) -> Value {
    json!({
        "prompt_tokens": t.prompt_tokens, "completion_tokens": t.completion_tokens,
        "total_tokens": t.prompt_tokens + t.completion_tokens,
        "prompt_tokens_details": {"cached_tokens": t.cached_tokens},
    })
}
