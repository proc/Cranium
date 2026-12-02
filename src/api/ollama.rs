//! Ollama-compatible `/api/chat`, `/api/generate`, `/api/embed`.
//! Requests are translated to llama-server's OpenAI endpoints and the
//! streamed results converted back to Ollama's NDJSON format.

use super::target::{Target, ThinkSplitter};
use super::{ApiError, ApiResult, Body as JBody, S, ndjson_line, now_rfc3339, sse};
use crate::config::parse_keep_alive;
use crate::runner::LoadOpts;
use crate::stats::{self, Track};
use crate::store::Manifest;
use axum::Json;
use axum::body::Body;
use axum::extract::State;
use axum::response::{IntoResponse, Response};
use futures::{Stream, StreamExt};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use std::time::{Duration, Instant};

/// Options that affect loading rather than sampling.
const LOAD_OPTIONS: &[&str] = &[
    "num_ctx",
    "num_gpu",
    "num_thread",
    "num_batch",
    "main_gpu",
    "use_mmap",
    "use_mlock",
    "numa",
    "low_vram",
    "f16_kv",
    "vocab_only",
    "logits_all",
    "num_gqa",
];

#[derive(Deserialize, Default)]
pub struct ChatReq {
    pub model: String,
    /// Cranium extension: also stream `cranium_progress` events (prompt processing %).
    #[serde(default)]
    pub cranium_progress: bool,
    #[serde(default)]
    pub messages: Vec<Value>,
    pub tools: Option<Value>,
    pub format: Option<Value>,
    pub options: Option<Map<String, Value>>,
    pub stream: Option<bool>,
    pub keep_alive: Option<Value>,
    pub think: Option<Value>,
}

#[derive(Deserialize, Default)]
pub struct GenerateReq {
    pub model: String,
    #[serde(default)]
    pub prompt: String,
    pub suffix: Option<String>,
    pub system: Option<String>,
    #[serde(default)]
    pub images: Vec<String>,
    #[serde(default)]
    pub raw: bool,
    pub format: Option<Value>,
    pub options: Option<Map<String, Value>>,
    pub stream: Option<bool>,
    pub keep_alive: Option<Value>,
    pub think: Option<Value>,
}

/// Normalised upstream events.
enum Ev {
    Delta {
        content: String,
        thinking: String,
    },
    /// Prompt processing progress (llama.cpp `return_progress`).
    Progress {
        processed: u64,
        total: u64,
        cache: u64,
    },
    Done(Done),
}

#[derive(Default)]
struct Done {
    reason: String,
    tool_calls: Vec<Value>,
    prompt_n: u64,
    prompt_ms: f64,
    gen_n: u64,
    gen_ms: f64,
}

fn load_opts(
    options: Option<&Map<String, Value>>,
    keep_alive: Option<&Value>,
    embedding: bool,
) -> LoadOpts {
    LoadOpts {
        images: false,
        num_ctx: options
            .and_then(|o| o.get("num_ctx"))
            .and_then(Value::as_u64)
            .map(|n| n as u32),
        keep_alive: keep_alive.and_then(parse_keep_alive),
        embedding,
    }
}

/// Merge model defaults with request options and map to llama-server fields.
fn sampling(m: &Manifest, req: Option<&Map<String, Value>>, body: &mut Map<String, Value>) {
    let mut opts = m.params.options.clone();
    if let Some(r) = req {
        opts.extend(r.clone());
    }
    for (k, v) in opts {
        if LOAD_OPTIONS.contains(&k.as_str()) {
            continue;
        }
        match k.as_str() {
            "num_predict" => {
                if v.as_i64().is_some_and(|n| n > 0) {
                    body.insert("max_tokens".into(), v);
                }
            }
            "num_keep" => {
                body.insert("n_keep".into(), v);
            }
            _ => {
                body.insert(k, v);
            }
        }
    }
}

fn apply_format(format: Option<&Value>, body: &mut Map<String, Value>) {
    match format {
        Some(Value::String(s)) if s == "json" => {
            body.insert("response_format".into(), json!({ "type": "json_object" }));
        }
        Some(schema @ Value::Object(_)) => {
            body.insert(
                "response_format".into(),
                json!({ "type": "json_schema", "json_schema": { "schema": schema } }),
            );
        }
        _ => {}
    }
}

fn apply_think(think: Option<&Value>, body: &mut Map<String, Value>, local: bool) {
    match think {
        Some(Value::Bool(b)) => {
            body.insert(
                "chat_template_kwargs".into(),
                json!({ "enable_thinking": b }),
            );
            if !b && local {
                body.insert("reasoning_budget".into(), json!(0));
            }
            if !local {
                // Ollama's OpenAI endpoint and others use OpenAI's knob.
                body.insert("think".into(), json!(b));
            }
        }
        Some(Value::String(level)) => {
            body.insert("reasoning_effort".into(), json!(level));
            body.insert(
                "chat_template_kwargs".into(),
                json!({ "reasoning_effort": level }),
            );
        }
        _ => {}
    }
}

fn image_url(b64: &str) -> String {
    if b64.starts_with("data:") {
        return b64.to_string();
    }
    let mime = match &b64.get(..4) {
        Some("/9j/") => "image/jpeg",
        Some("R0lG") => "image/gif",
        Some("UklG") => "image/webp",
        _ => "image/png",
    };
    format!("data:{mime};base64,{b64}")
}

/// Ollama message → OpenAI message.
fn convert_message(msg: &Value) -> Value {
    let mut out = msg.as_object().cloned().unwrap_or_default();
    if let Some(images) = out
        .shift_remove("images")
        .and_then(|v| v.as_array().cloned())
        .filter(|a| !a.is_empty())
    {
        let text = out
            .get("content")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let mut parts = vec![json!({ "type": "text", "text": text })];
        for img in images.iter().filter_map(Value::as_str) {
            parts.push(json!({ "type": "image_url", "image_url": { "url": image_url(img) } }));
        }
        out.insert("content".into(), Value::Array(parts));
    }
    if let Some(thinking) = out.shift_remove("thinking") {
        out.insert("reasoning_content".into(), thinking);
    }
    if let Some(Value::Array(calls)) = out.get_mut("tool_calls") {
        for (i, c) in calls.iter_mut().enumerate() {
            if let Some(f) = c.get_mut("function")
                && let Some(args) = f.get("arguments").filter(|a| !a.is_string()).cloned()
            {
                f["arguments"] = json!(args.to_string());
            }
            if c.get("id").is_none() {
                c["id"] = json!(format!("call_{i}"));
            }
            if c.get("type").is_none() {
                c["type"] = json!("function");
            }
        }
    }
    if let Some(name) = out.shift_remove("tool_name") {
        out.entry("name").or_insert(name);
    }
    Value::Object(out)
}

fn with_system(m: &Manifest, mut messages: Vec<Value>) -> Vec<Value> {
    if let Some(sys) = &m.params.system
        && !messages.iter().any(|x| x["role"] == "system")
    {
        messages.insert(0, json!({ "role": "system", "content": sys }));
    }
    messages
}

/// POST to llama-server and normalise the SSE stream into [`Ev`]s.
async fn upstream(
    http: &reqwest::Client,
    target: &Target,
    path: &str,
    mut body: Value,
) -> ApiResult<impl Stream<Item = anyhow::Result<Ev>> + Send + use<>> {
    let sent = Instant::now();
    target.add_sampling_defaults(&mut body);
    let resp = target.post(http, path).json(&body).send().await?;
    if !resp.status().is_success() {
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        let msg = serde_json::from_str::<Value>(&text)
            .ok()
            .and_then(|v| {
                v["error"]["message"]
                    .as_str()
                    .or(v["error"].as_str())
                    .or(v["detail"].as_str())
                    .map(str::to_string)
            })
            .unwrap_or(text);
        let msg = if target.is_local() {
            msg
        } else {
            format!("{}: {msg}", target.name())
        };
        return Err(ApiError(
            axum::http::StatusCode::from_u16(status.as_u16()).unwrap_or_default(),
            msg,
        ));
    }
    let mut events = Box::pin(sse::events(resp));
    Ok(async_stream::try_stream! {
        let mut done = Done::default();
        // tool call accumulators: (id, name, args)
        let mut calls: Vec<(String, String, String)> = vec![];
        let mut think = ThinkSplitter::default();
        let mut native_reasoning = false;
        let mut first_token: Option<Instant> = None;
        let mut have_timings = false;
        let mut content_started = false;
        let mut usage_prompt: Option<u64> = None;
        while let Some(ev) = events.next().await {
            let ev = ev?;
            if let Some(p) = ev.get("prompt_progress").filter(|p| p.is_object()) {
                let n = |k: &str| p[k].as_u64().unwrap_or(0);
                yield Ev::Progress { processed: n("processed"), total: n("total"), cache: n("cache") };
            }
            if let Some(choice) = ev["choices"].get(0) {
                let delta = &choice["delta"];
                let raw = delta["content"].as_str().or(choice["text"].as_str()).unwrap_or("");
                // llama.cpp/LM Studio: reasoning_content; Ollama/vLLM-style: reasoning.
                let mut thinking = delta["reasoning_content"].as_str().or(delta["reasoning"].as_str()).unwrap_or("").to_string();
                native_reasoning |= !thinking.is_empty();
                let content = if native_reasoning {
                    raw.to_string()
                } else {
                    let (c, t) = think.push(raw);
                    thinking.push_str(&t);
                    c
                };
                // Drop the blank lines models put between their thinking and the answer.
                let content = if content_started { content } else { content.trim_start().to_string() };
                content_started |= !content.is_empty();
                if first_token.is_none() && (!raw.is_empty() || !thinking.is_empty()) {
                    first_token = Some(Instant::now());
                }
                if let Some(tcs) = delta["tool_calls"].as_array() {
                    for tc in tcs {
                        let idx = tc["index"].as_u64().unwrap_or(calls.len() as u64) as usize;
                        while calls.len() <= idx {
                            calls.push(Default::default());
                        }
                        let c = &mut calls[idx];
                        if let Some(id) = tc["id"].as_str() { c.0 = id.to_string(); }
                        if let Some(n) = tc["function"]["name"].as_str() { c.1.push_str(n); }
                        if let Some(a) = tc["function"]["arguments"].as_str() { c.2.push_str(a); }
                    }
                }
                if let Some(r) = choice["finish_reason"].as_str() {
                    done.reason = r.to_string();
                }
                if !content.is_empty() || !thinking.is_empty() {
                    yield Ev::Delta { content, thinking };
                }
            }
            if let Some(t) = ev.get("timings").filter(|t| t.is_object()) {
                have_timings = true;
                done.prompt_n = t["cache_n"].as_u64().unwrap_or(0) + t["prompt_n"].as_u64().unwrap_or(0);
                done.prompt_ms = t["prompt_ms"].as_f64().unwrap_or(0.0);
                done.gen_n = t["predicted_n"].as_u64().unwrap_or(0);
                done.gen_ms = t["predicted_ms"].as_f64().unwrap_or(0.0);
            }
            // Total prompt size from usage (llama.cpp's timings count only the
            // uncached part); generated count from whichever is present.
            if let Some(u) = ev.get("usage").filter(|u| u.is_object()) {
                usage_prompt = u["prompt_tokens"].as_u64().or(usage_prompt);
                if !have_timings {
                    done.gen_n = u["completion_tokens"].as_u64().unwrap_or(done.gen_n);
                }
            }
        }
        if let Some(p) = usage_prompt {
            done.prompt_n = p;
        }
        let (c, t) = think.finish();
        if !c.is_empty() || !t.is_empty() {
            yield Ev::Delta { content: c, thinking: t };
        }
        if !have_timings {
            // Remote servers rarely report timings; measure them ourselves.
            let first = first_token.unwrap_or_else(Instant::now);
            done.prompt_ms = first.duration_since(sent).as_secs_f64() * 1e3;
            done.gen_ms = first.elapsed().as_secs_f64() * 1e3;
        }
        done.tool_calls = calls
            .into_iter()
            .map(|(id, name, args)| {
                let args: Value = serde_json::from_str(&args).unwrap_or(Value::String(args));
                json!({ "id": id, "function": { "name": name, "arguments": args } })
            })
            .collect();
        yield Ev::Done(done);
    })
}

fn done_fields(d: &Done, started: Instant, load: Duration) -> Map<String, Value> {
    let ns = |ms: f64| (ms * 1e6) as u64;
    let reason = match d.reason.as_str() {
        "length" => "length",
        _ => "stop",
    };
    let mut m = Map::new();
    m.insert("done".into(), json!(true));
    m.insert("done_reason".into(), json!(reason));
    m.insert(
        "total_duration".into(),
        json!(started.elapsed().as_nanos() as u64),
    );
    m.insert("load_duration".into(), json!(load.as_nanos() as u64));
    m.insert("prompt_eval_count".into(), json!(d.prompt_n));
    m.insert("prompt_eval_duration".into(), json!(ns(d.prompt_ms)));
    m.insert("eval_count".into(), json!(d.gen_n));
    m.insert("eval_duration".into(), json!(ns(d.gen_ms)));
    m
}

fn ndjson_response(s: impl Stream<Item = Value> + Send + 'static) -> Response {
    let body = s.map(|v| Ok::<_, std::convert::Infallible>(ndjson_line(&v)));
    Response::builder()
        .header("content-type", "application/x-ndjson")
        .body(Body::from_stream(body))
        .unwrap()
}

/// Shared driver for chat & generate: `field` is `message` or `response`.
async fn run(
    s: &super::AppState,
    target: Target,
    path: &str,
    body: Value,
    stream: bool,
    chat: bool,
    started: Instant,
    load: Duration,
    track: Track,
    progress: bool,
) -> ApiResult {
    let model = target.name().to_string();
    track.model(&model);
    track.queued(target.lease().map(|l| l.parallel));
    track.request(&body);
    let events = upstream(&s.http, &target, path, body).await?;
    let mk = move |content: &str, thinking: &str, tool_calls: &[Value]| -> Map<String, Value> {
        let mut m = Map::new();
        m.insert("model".into(), json!(model));
        m.insert("created_at".into(), json!(now_rfc3339()));
        if chat {
            let mut msg = json!({ "role": "assistant", "content": content });
            if !thinking.is_empty() {
                msg["thinking"] = json!(thinking);
            }
            if !tool_calls.is_empty() {
                msg["tool_calls"] = json!(tool_calls);
            }
            m.insert("message".into(), msg);
        } else {
            m.insert("response".into(), json!(content));
            if !thinking.is_empty() {
                m.insert("thinking".into(), json!(thinking));
            }
        }
        m
    };

    if stream {
        let out = async_stream::stream! {
            let _target = target; // keep a local model pinned until the stream ends
            futures::pin_mut!(events);
            while let Some(ev) = events.next().await {
                match ev {
                    Ok(Ev::Progress { processed, total, cache }) => {
                        track.progress(processed.max(cache), total);
                        if progress {
                            let mut m = mk("", "", &[]);
                            m.insert("done".into(), json!(false));
                            m.insert("cranium_progress".into(), json!({ "processed": processed.max(cache), "total": total, "cache": cache }));
                            yield Value::Object(m);
                        }
                    }
                    Ok(Ev::Delta { content, thinking }) => {
                        track.output(&content, &thinking);
                        let mut m = mk(&content, &thinking, &[]);
                        m.insert("done".into(), json!(false));
                        yield Value::Object(m);
                    }
                    Ok(Ev::Done(d)) => {
                        track.reply("", "", &d.tool_calls);
                        if !d.tool_calls.is_empty() {
                            let mut m = mk("", "", &d.tool_calls);
                            m.insert("done".into(), json!(false));
                            yield Value::Object(m);
                        }
                        let mut m = mk("", "", &[]);
                        m.extend(done_fields(&d, started, load));
                        track.ok(finished(&d));
                        yield Value::Object(m);
                    }
                    Err(e) => {
                        track.fail(format!("{e:#}"));
                        yield json!({ "error": format!("{e:#}") });
                    }
                }
            }
        };
        return Ok(ndjson_response(out));
    }

    let (mut content, mut thinking) = (String::new(), String::new());
    futures::pin_mut!(events);
    while let Some(ev) = events.next().await {
        match ev.map_err(ApiError::from)? {
            Ev::Progress {
                processed,
                total,
                cache,
            } => track.progress(processed.max(cache), total),
            Ev::Delta {
                content: c,
                thinking: t,
            } => {
                track.output(&c, &t);
                content.push_str(&c);
                thinking.push_str(&t);
            }
            Ev::Done(d) => {
                track.reply("", "", &d.tool_calls);
                let mut m = mk(&content, &thinking, &d.tool_calls);
                m.extend(done_fields(&d, started, load));
                track.ok(finished(&d));
                drop(target);
                return Ok(Json(Value::Object(m)).into_response());
            }
        }
    }
    Err(ApiError(
        axum::http::StatusCode::BAD_GATEWAY,
        "upstream stream ended unexpectedly".into(),
    ))
}

fn finished(d: &Done) -> stats::Done {
    stats::Done {
        prompt_tokens: d.prompt_n,
        gen_tokens: d.gen_n,
        gen_ms: (d.gen_ms > 0.0).then_some(d.gen_ms),
    }
}

/// Record a failure for requests that error before streaming starts.
fn tracked<T>(t: &Track, r: ApiResult<T>) -> ApiResult<T> {
    if let Err(e) = &r {
        t.fail(e.1.clone());
    }
    r
}

/// Handle "load only" / "unload" requests (empty prompt).
async fn load_or_unload(
    s: &super::AppState,
    model: &str,
    keep_alive: Option<&Value>,
    chat: bool,
) -> ApiResult {
    let unload = keep_alive.and_then(parse_keep_alive) == Some(Some(Duration::ZERO));
    let name = if crate::remote::is_remote(model) {
        // oMLX and Ollama can load/unload on request; other servers just get started.
        if unload {
            s.unload_remote(model).await?;
        } else {
            s.load_remote(model).await?;
        }
        model.to_string()
    } else {
        let m = s.runner.store().resolve(model)?;
        if unload {
            s.runner.unload(&m.name);
        } else {
            // Embedding models load in embedding mode, as they'll be used.
            let embedding = m.details.embedding;
            drop(s.target(&m.name, load_opts(None, keep_alive, embedding)).await?);
        }
        m.name
    };
    let reason = if unload { "unload" } else { "load" };
    let mut v =
        json!({ "model": name, "created_at": now_rfc3339(), "done": true, "done_reason": reason });
    if chat {
        v["message"] = json!({ "role": "assistant", "content": "" });
    } else {
        v["response"] = json!("");
    }
    Ok(Json(v).into_response())
}

pub async fn chat(State(s): S, JBody(req): JBody<ChatReq>) -> ApiResult {
    if req.messages.is_empty() {
        return load_or_unload(&s, &req.model, req.keep_alive.as_ref(), true).await;
    }
    let t = s.stats.track(&req.model, "/api/chat");
    tracked(&t, chat_impl(&s, req, t.clone()).await)
}

async fn chat_impl(s: &super::AppState, req: ChatReq, track: Track) -> ApiResult {
    let started = Instant::now();
    let opts = LoadOpts {
        images: super::has_images(&req.messages),
        ..load_opts(req.options.as_ref(), req.keep_alive.as_ref(), false)
    };
    let target = s.target(&req.model, opts).await?;
    let load = started.elapsed();
    let m = target.manifest();

    let messages: Vec<Value> = with_system(m, req.messages.clone())
        .iter()
        .map(convert_message)
        .collect();
    let mut body = Map::new();
    body.insert("model".into(), json!(target.model_id()));
    body.insert("messages".into(), json!(messages));
    body.insert("stream".into(), json!(true));
    body.insert("stream_options".into(), json!({ "include_usage": true }));
    if let Some(t) = &req.tools
        && t.as_array().is_some_and(|a| !a.is_empty())
    {
        body.insert("tools".into(), t.clone());
    }
    sampling(m, req.options.as_ref(), &mut body);
    apply_format(req.format.as_ref(), &mut body);
    apply_think(req.think.as_ref(), &mut body, target.is_local());
    if target.lease().is_some_and(|l| l.engine == "llama.cpp") {
        body.insert("return_progress".into(), json!(true));
    }
    let progress = req.cranium_progress;

    run(
        s,
        target,
        "/chat/completions",
        Value::Object(body),
        req.stream.unwrap_or(true),
        true,
        started,
        load,
        track,
        progress,
    )
    .await
}

pub async fn generate(State(s): S, JBody(req): JBody<GenerateReq>) -> ApiResult {
    if req.prompt.is_empty() && req.suffix.is_none() {
        return load_or_unload(&s, &req.model, req.keep_alive.as_ref(), false).await;
    }
    let t = s.stats.track(&req.model, "/api/generate");
    tracked(&t, generate_impl(&s, req, t.clone()).await)
}

async fn generate_impl(s: &super::AppState, req: GenerateReq, track: Track) -> ApiResult {
    let started = Instant::now();
    let opts = LoadOpts {
        images: !req.images.is_empty(),
        ..load_opts(req.options.as_ref(), req.keep_alive.as_ref(), false)
    };
    let target = s.target(&req.model, opts).await?;
    let load = started.elapsed();
    let m = target.manifest();

    let mut body = Map::new();
    body.insert("model".into(), json!(target.model_id()));
    body.insert("stream".into(), json!(true));
    sampling(m, req.options.as_ref(), &mut body);
    apply_format(req.format.as_ref(), &mut body);

    let path = if req.raw || req.suffix.is_some() {
        if let Some(suffix) = &req.suffix {
            let Target::Local(lease) = target else {
                return Err(ApiError::bad(
                    "fill-in-the-middle (suffix) needs a llama.cpp model",
                ));
            };
            // Fill-in-the-middle via llama-server's /infill.
            body.insert("input_prefix".into(), json!(req.prompt));
            body.insert("input_suffix".into(), json!(suffix));
            return infill(
                s,
                lease,
                Value::Object(body),
                req.stream.unwrap_or(true),
                started,
                load,
                track,
            )
            .await;
        }
        body.insert("prompt".into(), json!(req.prompt));
        "/completions"
    } else {
        let mut msg = json!({ "role": "user", "content": req.prompt, "images": req.images });
        let mut messages = vec![];
        if let Some(sys) = req.system.as_ref().or(m.params.system.as_ref()) {
            messages.push(json!({ "role": "system", "content": sys }));
        }
        msg = convert_message(&msg);
        messages.push(msg);
        body.insert("messages".into(), json!(messages));
        body.insert("stream_options".into(), json!({ "include_usage": true }));
        apply_think(req.think.as_ref(), &mut body, target.is_local());
        "/chat/completions"
    };
    if target.lease().is_some_and(|l| l.engine == "llama.cpp") {
        body.insert("return_progress".into(), json!(true));
    }
    run(
        s,
        target,
        path,
        Value::Object(body),
        req.stream.unwrap_or(true),
        false,
        started,
        load,
        track,
        false,
    )
    .await
}

/// llama-server's native /infill streams `{content, stop, timings}` objects.
async fn infill(
    s: &super::AppState,
    lease: crate::runner::Lease,
    body: Value,
    stream: bool,
    started: Instant,
    load: Duration,
    track: Track,
) -> ApiResult {
    track.model(&lease.manifest.name);
    track.queued(Some(lease.parallel));
    track.request(&body);
    let resp = s
        .http
        .post(format!("{}/infill", lease.base_url()))
        .json(&body)
        .send()
        .await?
        .error_for_status()?;
    let model = lease.manifest.name.clone();
    let events = sse::events(resp);
    let out = async_stream::stream! {
        let _lease = lease;
        futures::pin_mut!(events);
        while let Some(ev) = events.next().await {
            match ev {
                Ok(v) => {
                    track.output(v["content"].as_str().unwrap_or(""), "");
                    let mut o = json!({ "model": model, "created_at": now_rfc3339(), "response": v["content"].as_str().unwrap_or("") , "done": false });
                    if v["stop"].as_bool() == Some(true) {
                        let t = &v["timings"];
                        let d = Done {
                            reason: if v["stop_type"] == "limit" { "length".into() } else { "stop".into() },
                            prompt_n: t["prompt_n"].as_u64().unwrap_or(0),
                            prompt_ms: t["prompt_ms"].as_f64().unwrap_or(0.0),
                            gen_n: t["predicted_n"].as_u64().unwrap_or(0),
                            gen_ms: t["predicted_ms"].as_f64().unwrap_or(0.0),
                            ..Default::default()
                        };
                        o.as_object_mut().unwrap().extend(done_fields(&d, started, load));
                        track.ok(finished(&d));
                    }
                    yield o;
                }
                Err(e) => {
                    track.fail(format!("{e:#}"));
                    yield json!({ "error": format!("{e:#}") });
                }
            }
        }
    };
    if stream {
        return Ok(ndjson_response(out));
    }
    let all: Vec<Value> = out.collect().await;
    let mut last = all.last().cloned().unwrap_or(json!({}));
    let text: String = all.iter().filter_map(|v| v["response"].as_str()).collect();
    last["response"] = json!(text);
    Ok(Json(last).into_response())
}

#[derive(Deserialize)]
pub struct EmbedReq {
    model: String,
    input: Value,
    options: Option<Map<String, Value>>,
    keep_alive: Option<Value>,
    truncate: Option<bool>,
}

async fn embed_inner(
    s: &super::AppState,
    req: &EmbedReq,
    endpoint: &str,
) -> ApiResult<(String, Vec<Value>, u64, Instant, Duration)> {
    let t = s.stats.track(&req.model, endpoint);
    let r = embed_impl(s, req).await;
    match &r {
        Ok((model, _, tokens, ..)) => {
            t.model(model);
            t.ok(stats::Done {
                prompt_tokens: *tokens,
                ..Default::default()
            });
        }
        Err(e) => t.fail(e.1.clone()),
    }
    r
}

async fn embed_impl(
    s: &super::AppState,
    req: &EmbedReq,
) -> ApiResult<(String, Vec<Value>, u64, Instant, Duration)> {
    let started = Instant::now();
    let target = s
        .target(
            &req.model,
            load_opts(req.options.as_ref(), req.keep_alive.as_ref(), true),
        )
        .await?;
    let load = started.elapsed();
    let mut body =
        json!({ "model": target.model_id(), "input": req.input, "encoding_format": "float" });
    if req.truncate == Some(false) {
        body["truncate"] = json!(false);
    }
    let resp = target
        .post(&s.http, "/embeddings")
        .json(&body)
        .send()
        .await?;
    if !resp.status().is_success() {
        let msg = resp.text().await.unwrap_or_default();
        return Err(ApiError(axum::http::StatusCode::BAD_GATEWAY, msg));
    }
    let v: Value = resp.json().await?;
    let embs = v["data"]
        .as_array()
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .map(|d| d["embedding"].clone())
        .collect();
    let tokens = v["usage"]["prompt_tokens"].as_u64().unwrap_or(0);
    Ok((target.name().to_string(), embs, tokens, started, load))
}

pub async fn embed(State(s): S, JBody(req): JBody<EmbedReq>) -> ApiResult<Json<Value>> {
    let (model, embs, tokens, started, load) = embed_inner(&s, &req, "/api/embed").await?;
    Ok(Json(json!({
        "model": model,
        "embeddings": embs,
        "total_duration": started.elapsed().as_nanos() as u64,
        "load_duration": load.as_nanos() as u64,
        "prompt_eval_count": tokens,
    })))
}

#[derive(Deserialize)]
pub struct LegacyEmbedReq {
    model: String,
    prompt: String,
    options: Option<Map<String, Value>>,
    keep_alive: Option<Value>,
}

pub async fn embeddings_legacy(
    State(s): S,
    JBody(req): JBody<LegacyEmbedReq>,
) -> ApiResult<Json<Value>> {
    let r = EmbedReq {
        model: req.model,
        input: json!(req.prompt),
        options: req.options,
        keep_alive: req.keep_alive,
        truncate: None,
    };
    let (_, embs, ..) = embed_inner(&s, &r, "/api/embeddings").await?;
    Ok(Json(
        json!({ "embedding": embs.into_iter().next().unwrap_or(json!([])) }),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn message_conversion() {
        let m = convert_message(&json!({
            "role": "assistant", "content": "", "thinking": "hmm",
            "tool_calls": [{ "function": { "name": "f", "arguments": { "x": 1 } } }]
        }));
        assert_eq!(m["reasoning_content"], "hmm");
        assert_eq!(m["tool_calls"][0]["function"]["arguments"], "{\"x\":1}");
        assert_eq!(m["tool_calls"][0]["type"], "function");

        let m =
            convert_message(&json!({ "role": "user", "content": "what", "images": ["iVBORw0"] }));
        assert_eq!(
            m["content"][1]["image_url"]["url"],
            "data:image/png;base64,iVBORw0"
        );
    }

    #[test]
    fn option_mapping() {
        let mut man: Manifest = serde_json::from_value(json!({
            "name": "x", "source": "", "files": ["/x"], "size": 0, "digest": "", "created_at": "2025-01-01T00:00:00Z"
        }))
        .unwrap();
        man.params.options.insert("temperature".into(), json!(0.1));
        let req: Map<String, Value> =
            serde_json::from_value(json!({ "num_predict": 5, "num_ctx": 4096, "top_k": 3 }))
                .unwrap();
        let mut body = Map::new();
        sampling(&man, Some(&req), &mut body);
        assert_eq!(body["max_tokens"], 5);
        assert_eq!(body["temperature"], 0.1);
        assert_eq!(body["top_k"], 3);
        assert!(!body.contains_key("num_ctx"));
    }
}
