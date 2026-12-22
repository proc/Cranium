//! HTTP API: Ollama-compatible (`/api/*`), OpenAI-compatible (`/v1/*`),
//! plus a few Cranium extras (`/api/logs`, `/api/unload`, `/api/search`).

mod ollama;
mod openai;
pub(crate) mod sse;
pub mod target;

use crate::config::Config;
use crate::hf::{Hub, Progress};
use crate::runner::Runner;
use crate::store::{self, Manifest, ModelParams};
use axum::body::Body as AxBody;
use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use std::sync::Arc;

pub struct AppState {
    pub runner: Arc<Runner>,
    pub hub: Arc<Hub>,
    /// Model downloads (persistent, resumable).
    pub downloads: Arc<crate::downloads::Downloads>,
    pub http: reqwest::Client,
    /// Connected servers; rebuilt when settings change.
    pub servers: std::sync::RwLock<Arc<crate::remote::Servers>>,
    /// Last llama.cpp update check.
    pub llama_update: std::sync::Mutex<Option<Value>>,
    /// `llama-server --version` per binary path (it spawns a process).
    pub llama_versions: std::sync::Mutex<std::collections::HashMap<std::path::PathBuf, String>>,
    /// Remote access (public listener, tunnels, dynamic DNS).
    pub public: crate::public::PublicService,
    /// Request statistics (in flight, completed, throughput).
    pub stats: Arc<crate::stats::Stats>,
    /// Settings as last saved (sources/servers apply live; engine settings on restart).
    pub live: std::sync::RwLock<Config>,
    /// Imported Ollama models llama.cpp couldn't load; served by Ollama instead.
    pub ollama_fallback: std::sync::Mutex<std::collections::HashSet<String>>,
    /// Imported MLX models served by their app (LM Studio/oMLX) because mlx-lm couldn't.
    pub app_fallback: std::sync::Mutex<std::collections::HashSet<String>>,
}

pub type S = State<Arc<AppState>>;

/// Inference endpoints in Ollama's API (shared by the local and public listeners).
pub fn ollama_routes() -> Router<Arc<AppState>> {
    Router::new()
        .route("/api/chat", post(ollama::chat))
        .route("/api/generate", post(ollama::generate))
        .route("/api/embed", post(ollama::embed))
        .route("/api/embeddings", post(ollama::embeddings_legacy))
}

/// Inference endpoints in OpenAI's API (shared by the local and public listeners).
pub fn openai_routes() -> Router<Arc<AppState>> {
    Router::new()
        .route("/v1/models", get(openai::models))
        .route("/v1/models/{*id}", get(openai::model))
        .route("/v1/chat/completions", post(openai::proxy))
        .route("/v1/completions", post(openai::proxy))
        .route("/v1/responses", post(openai::proxy))
        .route("/v1/embeddings", post(openai::proxy))
        .route("/v1/rerank", post(openai::proxy))
}

/// Every route of the local API, without listener-specific layers (also
/// served to signed-in browsers on the remote-access listener).
pub fn routes() -> Router<Arc<AppState>> {
    Router::new()
        .route("/", get(|| async { "Cranium is running" }))
        .route("/api/version", get(version))
        .route("/api/tags", get(tags))
        .route("/api/ps", get(ps))
        .route("/api/show", post(show))
        .route("/api/pull", post(pull))
        .route("/api/delete", delete(remove))
        .route("/api/copy", post(copy))
        .route("/api/create", post(create))
        .route("/api/unload", post(unload))
        .route("/api/logs", get(logs))
        .route("/api/search", get(search))
        .merge(ollama_routes())
        .merge(openai_routes())
        .route("/api/public", get(public_status))
        .route("/api/public/keys", post(create_key))
        .route("/api/public/keys/{id}", delete(delete_key))
        .route("/api/models/settings", post(save_model_settings))
        .route("/api/models/plan", post(preview_plan))
        .route("/api/variants", get(variants))
        .route("/api/hf/explore", get(hf_explore))
        .route("/api/downloads", get(downloads_list).post(downloads_add))
        .route("/api/downloads/pause", post(downloads_pause))
        .route("/api/downloads/remove", post(downloads_remove))
        .route("/api/downloads/clear", post(downloads_clear))
        .route("/api/memory", get(memory))
        .route("/api/kv-cache", get(kv_cache).delete(kv_cache_clear))
        .route("/api/hf/model", get(hf_model))
        .route("/api/config", get(get_config).put(put_config))
        .route("/api/sources", get(sources))
        .route("/api/sources/sync", post(sync_sources))
        .route("/api/servers/start", post(start_server))
        .route("/api/runtime/mlx", post(install_mlx))
        .route("/api/runtime/llama", get(llama_status))
        .route("/api/runtime/llama/check", post(llama_check_now))
        .route("/api/runtime/llama/install", post(llama_install))
        .route("/api/runtime/llama/activate", post(llama_activate))
        .route("/api/runtime/llama/{id}", delete(llama_remove))
        .route("/api/stats", get(stats_snapshot))
        .route("/api/stats/reset", post(stats_reset))
        .route("/api/stats/requests/{id}", get(stats_request))
        .route("/metrics", get(metrics))
        .route("/api/chats", get(chats_load).put(chats_save))
        .route("/api/public/password", post(set_password))
        .merge(crate::bench::routes())
}

pub fn router(state: Arc<AppState>) -> Router {
    routes()
        .merge(crate::bench::local_routes())
        .layer(axum::extract::DefaultBodyLimit::max(256 << 20))
        .layer(tower_http::cors::CorsLayer::very_permissive())
        .with_state(state)
}

/// A running Cranium server. Dropping it does not stop it; call [`Server::stop`].
pub struct Server {
    pub addr: std::net::SocketAddr,
    pub runner: Arc<Runner>,
    state: Arc<AppState>,
    shutdown: Option<tokio::sync::oneshot::Sender<()>>,
    task: tokio::task::JoinHandle<()>,
}

impl Server {
    /// Stop accepting requests and unload every model.
    pub async fn stop(mut self) {
        if let Some(tx) = self.shutdown.take() {
            let _ = tx.send(());
        }
        // Kill model processes first so nothing is left behind even if the
        // rest of shutdown is cut short.
        self.runner.shutdown();
        // Graceful shutdown waits for every open connection (streams, SSE,
        // keep-alives) to close; don't let a client hold quitting hostage.
        if tokio::time::timeout(std::time::Duration::from_secs(2), &mut self.task)
            .await
            .is_err()
        {
            self.task.abort();
        }
        self.state.public.stop().await;
    }
}

/// Bind and start serving in the background (used by the CLI daemon and the desktop app).
pub async fn start(cfg: Config) -> anyhow::Result<Server> {
    // Models and tunnels a killed Cranium left running would hold GPU memory
    // and ports this one needs.
    let reaped = tokio::task::spawn_blocking(crate::process::reap_leftovers).await.unwrap_or(0);
    if reaped > 0 {
        tracing::info!("stopped {reaped} process(es) left running by an earlier Cranium");
    }
    let store = store::Store::open()?;
    let hub = Arc::new(Hub::new(&cfg)?);
    let runner = Runner::new(cfg.clone(), store.clone());
    let state = Arc::new(AppState {
        downloads: crate::downloads::Downloads::start(hub.clone(), runner.clone()),
        hub,
        http: reqwest::Client::builder()
            .pool_idle_timeout(std::time::Duration::from_secs(30))
            .build()?,
        servers: std::sync::RwLock::new(Arc::new(crate::remote::Servers::new(&cfg))),
        live: std::sync::RwLock::new(cfg.clone()),
        stats: Arc::new(crate::stats::Stats::default()),
        public: Default::default(),
        llama_update: Default::default(),
        llama_versions: Default::default(),
        ollama_fallback: Default::default(),
        app_fallback: Default::default(),
        runner,
    });
    // Pick up models from Ollama / LM Studio in the background.
    {
        let cfg = cfg.clone();
        tokio::task::spawn_blocking(move || match crate::sources::sync(&store, &cfg) {
            Ok(r) if !r.added.is_empty() || !r.removed.is_empty() => {
                tracing::info!(
                    "imported {} model(s), removed {}",
                    r.added.len(),
                    r.removed.len()
                )
            }
            Ok(_) => {}
            Err(e) => tracing::warn!("import scan failed: {e:#}"),
        });
    }
    let addr = cfg.host.trim_start_matches("http://").to_string();
    let listener = tokio::net::TcpListener::bind(&addr).await.map_err(|e| {
        anyhow::anyhow!("cannot listen on {addr}: {e} (is Cranium already running?)")
    })?;
    let addr = listener.local_addr()?;
    tracing::info!(
        "Cranium {} listening on http://{addr}",
        env!("CARGO_PKG_VERSION")
    );
    let runner = state.runner.clone();
    let state2 = state.clone();
    // Check for llama.cpp updates now and every 6 hours.
    {
        let st = state.clone();
        tokio::spawn(async move {
            loop {
                let _ = llama_check(&st, true).await;
                tokio::time::sleep(std::time::Duration::from_secs(6 * 3600)).await;
            }
        });
    }
    // Remote access (if enabled) comes up in the background.
    {
        let st = state.clone();
        let cfg = cfg.clone();
        tokio::spawn(async move { st.public.apply(st.clone(), &cfg).await });
    }
    let (tx, rx) = tokio::sync::oneshot::channel::<()>();
    let task = tokio::spawn(async move {
        let r = axum::serve(listener, router(state))
            .with_graceful_shutdown(async {
                let _ = rx.await;
            })
            .await;
        if let Err(e) = r {
            tracing::error!("server error: {e}");
        }
    });
    Ok(Server {
        state: state2,
        addr,
        runner,
        shutdown: Some(tx),
        task,
    })
}

/// Run in the foreground until Ctrl-C / SIGTERM.
pub async fn serve(cfg: Config) -> anyhow::Result<()> {
    cfg.llama_server_bin()?; // fail fast with a helpful message
    let server = start(cfg).await?;
    let ctrl_c = tokio::signal::ctrl_c();
    #[cfg(unix)]
    {
        let mut term =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).unwrap();
        tokio::select! { _ = ctrl_c => {}, _ = term.recv() => {} }
    }
    #[cfg(not(unix))]
    let _ = ctrl_c.await;
    tracing::info!("shutting down");
    server.stop().await;
    Ok(())
}

// ---------- errors ----------

pub struct ApiError(pub StatusCode, pub String);

impl ApiError {
    pub fn bad(msg: impl Into<String>) -> Self {
        ApiError(StatusCode::BAD_REQUEST, msg.into())
    }
}

impl From<anyhow::Error> for ApiError {
    fn from(e: anyhow::Error) -> Self {
        let code = if store::is_not_found(&e) {
            StatusCode::NOT_FOUND
        } else {
            StatusCode::INTERNAL_SERVER_ERROR
        };
        ApiError(code, format!("{e:#}"))
    }
}

impl From<reqwest::Error> for ApiError {
    fn from(e: reqwest::Error) -> Self {
        ApiError(
            StatusCode::BAD_GATEWAY,
            format!("upstream llama-server error: {e}"),
        )
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.0, Json(json!({ "error": self.1 }))).into_response()
    }
}

pub type ApiResult<T = Response> = Result<T, ApiError>;

// ---------- helpers ----------

/// Like `Json<T>`, but ignores Content-Type (Ollama clients often omit it).
pub struct Body<T>(pub T);

impl<T: serde::de::DeserializeOwned, St: Send + Sync> axum::extract::FromRequest<St> for Body<T> {
    type Rejection = ApiError;
    async fn from_request(req: axum::extract::Request, state: &St) -> Result<Self, ApiError> {
        let bytes = bytes::Bytes::from_request(req, state)
            .await
            .map_err(|e| ApiError::bad(e.to_string()))?;
        let raw: &[u8] = if bytes.iter().all(u8::is_ascii_whitespace) {
            b"{}"
        } else {
            &bytes
        };
        serde_json::from_slice(raw)
            .map(Body)
            .map_err(|e| ApiError::bad(format!("invalid request: {e}")))
    }
}

#[derive(Deserialize)]
pub struct NameReq {
    pub model: Option<String>,
    name: Option<String>,
    #[serde(default)]
    verbose: bool,
}

impl NameReq {
    fn get(&self) -> ApiResult<&str> {
        self.model
            .as_deref()
            .or(self.name.as_deref())
            .ok_or_else(|| ApiError::bad("missing 'model'"))
    }
}

pub fn ndjson_line(v: &Value) -> bytes::Bytes {
    let mut s = serde_json::to_vec(v).unwrap();
    s.push(b'\n');
    s.into()
}

pub fn now_rfc3339() -> String {
    chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Nanos, true)
}

/// Where a model comes from, for grouping in UIs.
pub fn source_of(m: &Manifest) -> String {
    match m.source.split_once(':') {
        Some(("hf", _)) => "huggingface".into(),
        Some(("ollama", _)) => "ollama".into(),
        Some(("lmstudio", _)) => "lmstudio".into(),
        Some(("omlx", _)) => "omlx".into(),
        Some(("server", id)) => format!("server:{id}"),
        _ => "local".into(),
    }
}

pub fn tag_json(m: &Manifest) -> Value {
    let family = m.details.architecture.clone().unwrap_or_default();
    json!({
        "name": m.name,
        "model": m.name,
        "modified_at": m.created_at.to_rfc3339(),
        "size": m.size,
        "digest": m.digest,
        "details": {
            "parent_model": "",
            "format": m.format,
            "family": family,
            "families": [family],
            "parameter_size": m.details.parameter_size.clone().unwrap_or_default(),
            "quantization_level": m.details.quantization.clone().unwrap_or_default(),
        },
        "cranium": {
            "source": source_of(m),
            "embedding": m.details.embedding,
            "vision": m.details.vision,
            "context_length": m.details.context_length,
        }
    })
}

pub fn remote_tag_json(r: &crate::remote::RemoteModel) -> Value {
    let family = r.architecture.clone().unwrap_or_default();
    json!({
        "name": r.name,
        "model": r.name,
        "modified_at": chrono::Utc::now().to_rfc3339(),
        "size": r.size.unwrap_or(0),
        "digest": "",
        "details": {
            "parent_model": "",
            "format": r.format.clone().unwrap_or_else(|| "remote".into()),
            "family": family,
            "families": [family],
            "parameter_size": r.parameter_size.clone().unwrap_or_default(),
            "quantization_level": r.quantization.clone().unwrap_or_default(),
        },
        "cranium": {
            "source": format!("server:{}", r.server),
            "server_name": r.server_name,
            "remote_id": r.id,
            "embedding": r.embedding,
            "speech": r.speech,
            "vision": r.vision,
            "tools": r.tools,
            "context_length": r.context_length,
            "manages_memory": r.manages_memory,
        }
    })
}

pub fn capabilities(m: &Manifest, template: Option<&str>) -> Vec<&'static str> {
    if m.details.embedding {
        return vec!["embedding"];
    }
    let mut c = vec!["completion"];
    if let Some(t) = template {
        if t.contains("tools") {
            c.push("tools");
        }
        if t.contains("<think>") || t.contains("enable_thinking") || t.contains("reasoning") {
            c.push("thinking");
        }
    }
    if m.details.vision {
        c.push("vision");
    }
    c
}

// ---------- management endpoints ----------

async fn version() -> Json<Value> {
    Json(json!({ "version": env!("CARGO_PKG_VERSION"), "name": "cranium" }))
}

pub async fn tags(State(s): S) -> ApiResult<Json<Value>> {
    let mut models: Vec<Value> = s.runner.store().list()?.iter().map(tag_json).collect();
    models.extend(s.remote_models().await.iter().map(remote_tag_json));
    Ok(Json(json!({ "models": models })))
}

async fn ps(State(s): S) -> ApiResult<Json<Value>> {
    let now = chrono::Utc::now();
    let models: Vec<Value> = s
        .runner
        .running()
        .into_iter()
        .map(|r| {
            let mut v = serde_json::to_value(&r).unwrap();
            v["expires_at"] = match r.expires_in_secs {
                Some(secs) => json!((now + chrono::Duration::seconds(secs)).to_rfc3339()),
                None => json!("forever"),
            };
            v["size_vram"] = json!(r.size);
            v
        })
        .collect();
    let mut models = models;
    models.extend(remote_running(&s).await);
    Ok(Json(json!({ "models": models })))
}

/// Models that connected servers (oMLX, Ollama) have in memory, shaped like ours.
async fn remote_running(s: &AppState) -> Vec<Value> {
    let servers = s.servers();
    let futs = servers
        .configs()
        .iter()
        .filter(|c| c.enabled && crate::remote::Servers::manages_memory(c))
        .map(|c| {
            let servers = servers.clone();
            async move { (c.clone(), servers.loaded(c).await) }
        });
    let mut out = vec![];
    for (c, list) in futures::future::join_all(futs).await {
        for l in list {
            let name = format!("@{}/{}", c.id, l.id);
            out.push(json!({
                "name": name,
                "model": name,
                "state": if l.loading { "loading" } else { "ready" },
                "engine": "server",
                "server_name": c.name,
                "size": l.size.unwrap_or(0),
                "size_vram": l.size.unwrap_or(0),
                "context_length": 0,
                "parallel": 0,
                "embedding": false,
                "pid": null,
                "port": 0,
                "active_requests": 0,
                "uptime_secs": 0,
                "expires_in_secs": null,
                "expires_at": "forever",
                "digest": "",
            }));
        }
    }
    out
}

pub async fn show(State(s): S, Body(req): Body<NameReq>) -> ApiResult<Json<Value>> {
    let name = req.get()?;
    if crate::remote::is_remote(name) {
        // Include server copies hidden from the list because Cranium runs the
        // same files itself: older chats may still name them.
        let all = s.servers().all_models().await;
        let r = all
            .iter()
            .find(|r| r.name == name)
            .ok_or_else(|| ApiError(StatusCode::NOT_FOUND, format!("model '{name}' not found")))?;
        let mut caps = vec![];
        if r.embedding {
            caps.push("embedding");
        } else if !r.speech {
            caps.push("completion");
            if r.tools {
                caps.push("tools");
            }
            if r.vision {
                caps.push("vision");
            }
        }
        let t = remote_tag_json(r);
        return Ok(Json(json!({
            "license": "", "modelfile": "", "parameters": "", "template": "", "system": "",
            "details": t["details"],
            "model_info": { "general.architecture": r.architecture },
            "capabilities": caps,
            "cranium": {
                "name": r.name, "source": format!("server:{}", r.server), "server_name": r.server_name,
                "remote_id": r.id, "files": [], "mmproj": null, "size": r.size.unwrap_or(0),
                "context_length": r.context_length, "loaded_context_length": r.loaded_context_length, "params": {}, "defaults": {},
            }
        })));
    }
    let m = s.runner.store().resolve(name)?;
    let info = m.gguf()?;
    let template = info.chat_template().map(str::to_string);
    let params: Vec<String> = m
        .params
        .options
        .iter()
        .map(|(k, v)| format!("{k} {v}"))
        .collect();
    let mut model_info = info.summary_json();
    if !req.verbose
        && let Some(o) = model_info.as_object_mut()
    {
        o.retain(|k, _| !k.starts_with("tokenizer."));
    }
    Ok(Json(json!({
        "license": info.get_str("general.license").unwrap_or_default(),
        "modelfile": "",
        "parameters": params.join("\n"),
        "template": template.clone().unwrap_or_default(),
        "system": m.params.system.clone().unwrap_or_default(),
        "details": tag_json(&m)["details"],
        "model_info": model_info,
        "capabilities": capabilities(&m, template.as_deref()),
        "modified_at": m.created_at.to_rfc3339(),
        "cranium": {
            "name": m.name,
            "source": m.source,
            "origin": source_of(&m),
            // What loading it now would look like (context window, KV cache, memory).
            "plan": s.runner.plan_for(&m, &crate::runner::LoadOpts::default(), m.details.embedding),
            "memory_budget": s.runner.budget(),
            "files": m.files,
            "mmproj": m.mmproj,
            "size": m.size,
            "context_length": m.details.context_length,
            "loaded_context_length": s.runner.served_ctx(&m),
            "params": m.params,
            "defaults": m.defaults.clone().unwrap_or_default(),
        }
    })))
}

#[derive(Deserialize)]
struct PullReq {
    model: Option<String>,
    name: Option<String>,
    stream: Option<bool>,
}

async fn pull(State(s): S, Body(req): Body<PullReq>) -> ApiResult {
    let name = req
        .model
        .or(req.name)
        .ok_or_else(|| ApiError::bad("missing 'model'"))?;
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<Value>();
    let st = s.clone();
    let task = tokio::spawn(async move {
        let tx2 = tx.clone();
        let res = st.hub.pull(st.runner.store(), &name, move |p: Progress| {
            let _ = tx2.send(serde_json::to_value(p).unwrap());
        });
        if let Err(e) = res.await {
            let _ = tx.send(json!({ "error": format!("{e:#}") }));
        }
    });
    if req.stream == Some(false) {
        let mut last = json!({ "status": "success" });
        while let Some(v) = rx.recv().await {
            if v.get("error").is_some() {
                return Err(ApiError(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    v["error"].as_str().unwrap_or("").into(),
                ));
            }
            last = v;
        }
        let _ = task.await;
        return Ok(Json(last).into_response());
    }
    // If the client disconnects, the stream is dropped and the download aborted
    // (it resumes from the .partial file next time).
    struct AbortOnDrop(tokio::task::JoinHandle<()>);
    impl Drop for AbortOnDrop {
        fn drop(&mut self) {
            self.0.abort();
        }
    }
    let guard = AbortOnDrop(task);
    let stream = async_stream::stream! {
        let _guard = guard;
        while let Some(v) = rx.recv().await {
            yield Ok::<_, std::convert::Infallible>(ndjson_line(&v));
        }
    };
    Ok(Response::builder()
        .header("content-type", "application/x-ndjson")
        .body(AxBody::from_stream(stream))
        .unwrap())
}

async fn remove(State(s): S, Body(req): Body<NameReq>) -> ApiResult {
    let name = req.get()?;
    if crate::remote::is_remote(name) {
        return Err(ApiError::bad(
            "this model belongs to a connected server; remove it there",
        ));
    }
    let m = s.runner.store().resolve(name)?;
    s.runner.unload(&m.name);
    if crate::sources::is_imported(&m) {
        // Never delete another app's files: just hide it from Cranium.
        s.runner.store().forget(&m.name)?;
        crate::sources::hide(&m.name)?;
    } else {
        s.runner.store().remove(&m.name)?;
    }
    Ok(StatusCode::OK.into_response())
}

#[derive(Deserialize)]
struct CopyReq {
    source: String,
    destination: String,
}

async fn copy(State(s): S, Body(req): Body<CopyReq>) -> ApiResult {
    s.runner.store().copy(&req.source, &req.destination)?;
    Ok(StatusCode::OK.into_response())
}

/// Create a model variant: `{model, from | path, system, num_ctx, options/parameters, extra_args}`.
#[derive(Deserialize)]
struct CreateReq {
    model: String,
    from: Option<String>,
    path: Option<String>,
    mmproj: Option<String>,
    system: Option<String>,
    num_ctx: Option<u32>,
    #[serde(alias = "parameters")]
    options: Option<Map<String, Value>>,
    extra_args: Option<Vec<String>>,
}

async fn create(State(s): S, Body(req): Body<CreateReq>) -> ApiResult<Json<Value>> {
    let store = s.runner.store();
    let apply = |p: &mut ModelParams| {
        if req.system.is_some() {
            p.system = req.system.clone();
        }
        if req.num_ctx.is_some() {
            p.num_ctx = req.num_ctx;
        }
        if let Some(o) = &req.options {
            p.options.extend(o.clone());
        }
        if let Some(a) = &req.extra_args {
            p.extra_args = a.clone();
        }
    };
    let m = match (&req.from, &req.path) {
        (Some(from), None) => {
            let mut m = store.resolve(from)?;
            m.derive(&req.model);
            apply(&mut m.params);
            store.save(&m)?;
            m
        }
        (None, Some(path)) => {
            let mut p = ModelParams::default();
            apply(&mut p);
            store.import(
                &req.model,
                path.as_ref(),
                req.mmproj.as_deref().map(std::path::Path::new),
                p,
            )?
        }
        _ => return Err(ApiError::bad("specify exactly one of 'from' or 'path'")),
    };
    Ok(Json(json!({ "status": "success", "model": tag_json(&m) })))
}

async fn unload(State(s): S, Body(req): Body<NameReq>) -> ApiResult<Json<Value>> {
    let name = req.get()?;
    if crate::remote::is_remote(name) {
        let was = s.unload_remote(name).await?;
        return Ok(Json(json!({ "unloaded": was })));
    }
    let was = s.runner.unload(name);
    Ok(Json(json!({ "unloaded": was })))
}

#[derive(Deserialize)]
struct LogsQ {
    model: String,
    lines: Option<usize>,
}

async fn logs(State(s): S, Query(q): Query<LogsQ>) -> ApiResult<Json<Value>> {
    Ok(Json(
        json!({ "lines": s.runner.logs(&q.model, q.lines.unwrap_or(100))? }),
    ))
}

#[derive(Deserialize)]
struct SearchQ {
    q: String,
    limit: Option<usize>,
}

async fn search(State(s): S, Query(q): Query<SearchQ>) -> ApiResult<Json<Value>> {
    let hits = s.hub.search(&q.q, q.limit.unwrap_or(20)).await?;
    Ok(Json(json!({ "results": hits })))
}

#[derive(Deserialize)]
struct VariantsQ {
    repo: String,
}

/// Quantisations available in a Hugging Face repo, marking ones already
/// installed, with how each would run on this machine.
async fn variants(State(s): S, Query(q): Query<VariantsQ>) -> ApiResult<Json<Value>> {
    let repo = store::strip_tag(&store::normalize(&q.repo)).to_string();
    let listing = s.hub.listing(&repo, "main").await?;
    let installed: Vec<String> = s
        .runner
        .store()
        .list()?
        .into_iter()
        .map(|m| m.name.to_lowercase())
        .collect();
    let projector = listing.projectors.iter().map(|p| p.size).min().unwrap_or(0);
    let default = crate::hf::default_tag(&listing.variants).map(str::to_string);
    // Every quant shares the architecture: read one header to size the KV cache.
    let header = match listing.format {
        "gguf" => {
            let probe = listing
                .variants
                .iter()
                .find(|v| Some(&v.tag) == default.as_ref())
                .or(listing.variants.first());
            match probe {
                Some(v) => s.hub.remote_header(&repo, "main", &v.files[0]).await.ok(),
                None => None,
            }
        }
        _ => None,
    };
    let (mlx_arch, mlx_runs) = if listing.format == "mlx" {
        let arch = s.hub.model_type(&repo, "main").await;
        let runs = arch
            .as_deref()
            .and_then(|a| crate::mlx::any_supports(s.runner.config(), a));
        (arch, runs)
    } else {
        (None, None)
    };
    let budget = s.runner.free_budget(None);
    let list: Vec<Value> = listing
        .variants
        .iter()
        .map(|v| {
            let name = if listing.format == "mlx" {
                repo.clone()
            } else {
                format!("{repo}:{}", v.tag)
            };
            let weights = v.size + projector;
            let plan = (listing.format == "gguf")
                .then(|| s.runner.plan_remote(header.as_deref(), weights));
            let need = plan.as_ref().map_or(weights + weights / 10 + (1 << 30), |p| p.total_bytes());
            json!({
                "name": name,
                "tag": v.tag,
                "size": v.size,
                "files": v.files,
                "installed": installed.contains(&name.to_lowercase()),
                "default": listing.format == "mlx" || default.as_deref() == Some(v.tag.as_str()),
                "bits": crate::hf::bits_per_weight(&v.tag, v.size, header.as_deref()),
                "memory": need,
                "fits": need <= budget,
                "plan": plan.map(|p| json!({ "ctx": p.ctx, "cache_type": p.cache_type, "kv_bytes": p.kv_bytes, "reason": p.reason })),
            })
        })
        .collect();
    let arch = header.as_ref().map(|h| {
        let a = h.architecture().unwrap_or_default();
        json!({
            "architecture": a,
            "context_length": h.context_length(),
            "layers": h.get_u64(&format!("{a}.block_count")),
            "experts": h.get_u64(&format!("{a}.expert_count")),
            "experts_used": h.get_u64(&format!("{a}.expert_used_count")),
            "name": h.get_str("general.name"),
            "size_label": h.get_str("general.size_label"),
            "license": h.get_str("general.license"),
            "kv": crate::plan::kv_shape(h).map(|k| k.bytes(1, 2.0)),
        })
    });
    Ok(Json(json!({
        "repo": repo,
        "format": listing.format,
        "variants": list,
        "vision": !listing.projectors.is_empty(),
        "projector_size": projector,
        "budget": budget,
        "total_memory": s.runner.total_memory(),
        "gpu": s.runner.memory_info().kind,
        "mlx_supported": cfg!(all(target_os = "macos", target_arch = "aarch64")),
        "mlx_arch": mlx_arch,
        "mlx_runs": mlx_runs,
        "header": arch,
    })))
}

async fn downloads_list(State(s): S) -> Json<Value> {
    Json(json!({ "downloads": s.downloads.list() }))
}

/// Start (or resume) a download; it continues even if this request ends.
async fn downloads_add(State(s): S, Body(req): Body<NameReq>) -> ApiResult<Json<Value>> {
    let name = req.get()?.to_string();
    if name.split('/').count() < 2 || crate::remote::is_remote(&name) {
        return Err(ApiError::bad(
            "expected a Hugging Face repo like owner/repo[:QUANT]",
        ));
    }
    Ok(Json(json!(s.downloads.add(&name))))
}

async fn downloads_pause(State(s): S, Body(req): Body<NameReq>) -> ApiResult<Json<Value>> {
    s.downloads.pause(req.get()?);
    Ok(Json(json!({})))
}

async fn downloads_remove(State(s): S, Body(req): Body<NameReq>) -> ApiResult<Json<Value>> {
    s.downloads.remove(req.get()?);
    Ok(Json(json!({})))
}

async fn downloads_clear(State(s): S) -> Json<Value> {
    s.downloads.clear_finished();
    Json(json!({}))
}

/// GPU memory: what models can use, what's in use, and the devices.
async fn memory(State(s): S) -> ApiResult<Json<Value>> {
    let r = s.runner.clone();
    let info = tokio::task::spawn_blocking(move || r.memory_info())
        .await
        .map_err(|e| ApiError::bad(&e.to_string()))?;
    Ok(Json(json!(info)))
}

/// The paged KV cache on disk (MLX models): usage, limit and whether it's on.
async fn kv_cache(State(s): S) -> ApiResult<Json<Value>> {
    let cfg = s.live.read().unwrap().clone();
    let v = tokio::task::spawn_blocking(move || {
        let usage = crate::kvcache::usage();
        json!({
            "supported": crate::mlx::SUPPORTED,
            "enabled": cfg.kv_ssd_cache,
            "dir": crate::kvcache::dir(),
            "limit_bytes": crate::kvcache::limit_bytes(&cfg),
            "automatic": cfg.kv_ssd_cache_gb <= 0.0,
            "bytes": usage.bytes,
            "pages": usage.pages,
            "models": usage.models,
        })
    })
    .await
    .map_err(|e| ApiError::bad(&e.to_string()))?;
    Ok(Json(v))
}

async fn kv_cache_clear(State(_): S) -> ApiResult<Json<Value>> {
    tokio::task::spawn_blocking(crate::kvcache::clear)
        .await
        .map_err(|e| ApiError::bad(&e.to_string()))?
        .map_err(anyhow::Error::from)?;
    Ok(Json(json!({ "status": "cleared" })))
}

async fn hf_explore(State(s): S, Query(q): Query<crate::hf::ExploreQ>) -> ApiResult<Json<Value>> {
    let page = s.hub.explore(&q).await?;
    Ok(Json(serde_json::to_value(page).unwrap()))
}

async fn hf_model(State(s): S, Query(q): Query<VariantsQ>) -> ApiResult<Json<Value>> {
    let repo = store::strip_tag(&store::normalize(&q.repo)).to_string();
    Ok(Json(s.hub.model_info(&repo).await?))
}

async fn get_config(State(s): S) -> ApiResult<Json<Value>> {
    let live = s.live.read().unwrap().clone();
    let mut v = serde_json::to_value(&live).map_err(anyhow::Error::from)?;
    if v["hf_token"].is_string() {
        v["hf_token"] = json!("********");
    }
    // Show detected servers too, so they can be edited; keys are redacted.
    v["servers"] = json!(crate::remote::effective(&live));
    if let Some(list) = v["servers"].as_array_mut() {
        for srv in list {
            if srv["api_key"].as_str().is_some_and(|k| !k.is_empty()) {
                srv["api_key"] = json!("********");
            }
        }
    }
    // Remote-access secrets never leave the engine; keys are managed via /api/public/keys.
    for k in ["dyndns_token", "cloudflare_tunnel_token"] {
        if v["public"][k].as_str().is_some_and(|t| !t.is_empty()) {
            v["public"][k] = json!("********");
        }
    }
    if let Some(p) = v["public"].as_object_mut() {
        p.remove("web_password_hash");
    }
    if let Some(keys) = v["public"]["keys"].as_array_mut() {
        for k in keys {
            if let Some(o) = k.as_object_mut() {
                o.remove("hash");
            }
        }
    }
    v["llama_server_resolved"] = json!(live.llama_server_bin().ok());
    v["home"] = json!(crate::config::home());
    let mlx_bin = crate::mlx::server_bin(&live);
    v["mlx"] = json!({
        "supported": crate::mlx::SUPPORTED,
        "server": mlx_bin,
        "version": mlx_bin.as_deref().and_then(crate::mlx::version),
        "vlm_version": crate::mlx::vlm_server_bin(&live).as_deref().and_then(crate::mlx::vlm_version),
    });
    v["system_memory"] = json!(s.runner.memory_info().system);
    v["memory"] = json!(s.runner.memory_info());
    v["install_hint"] = json!(crate::config::install_hint());
    v["models_dir"] = json!(crate::config::models_dir());
    Ok(Json(v))
}

/// Save settings to ~/.cranium/config.json. Model sources and servers apply
/// immediately; engine settings (port, llama-server, ...) on next start.
async fn put_config(State(s): S, Body(mut v): Body<Value>) -> ApiResult<Json<Value>> {
    let old = s.live.read().unwrap().clone();
    if let Some(o) = v.as_object_mut() {
        for k in [
            "mlx",
            "llama_server_resolved",
            "home",
            "models_dir",
            "system_memory",
            "memory",
            "install_hint",
        ] {
            o.remove(k);
        }
        if o.get("hf_token").and_then(Value::as_str) == Some("********") {
            o.insert("hf_token".into(), json!(old.hf_token));
        }
        if o.get("hf_token").and_then(Value::as_str) == Some("") {
            o.insert("hf_token".into(), Value::Null);
        }
        // Restore redacted server keys.
        let old_servers = crate::remote::effective(&old);
        if let Some(Value::Array(list)) = o.get_mut("servers") {
            for srv in list {
                if srv["api_key"].as_str() == Some("********") {
                    let id = srv["id"].as_str().unwrap_or_default();
                    srv["api_key"] = json!(
                        old_servers
                            .iter()
                            .find(|x| x.id == id)
                            .and_then(|x| x.api_key.clone())
                    );
                }
                if srv["api_key"].as_str() == Some("") {
                    srv["api_key"] = Value::Null;
                }
            }
        }
    }
    if let Some(p) = v.get_mut("public").and_then(Value::as_object_mut) {
        for k in ["dyndns_token", "cloudflare_tunnel_token"] {
            match p.get(k).and_then(Value::as_str) {
                Some("********") => {
                    let old_v = serde_json::to_value(&old.public).unwrap_or_default();
                    p.insert(k.into(), old_v[k].clone());
                }
                Some("") => {
                    p.insert(k.into(), Value::Null);
                }
                _ => {}
            }
        }
        // Keys are only changed through /api/public/keys, the password through /api/public/password.
        p.insert(
            "keys".into(),
            serde_json::to_value(&old.public.keys).unwrap_or_default(),
        );
        p.insert("web_password_hash".into(), json!(old.public.web_password_hash));
    }
    let mut cfg: Config =
        serde_json::from_value(v).map_err(|e| ApiError::bad(format!("invalid config: {e}")))?;
    crate::remote::prune_defaults(&mut cfg);
    cfg.save()?;

    // Apply sources/servers now.
    *s.servers.write().unwrap() = Arc::new(crate::remote::Servers::new(&cfg));
    *s.live.write().unwrap() = cfg.clone();
    // Restart remote access if its transport settings changed.
    {
        let st = s.clone();
        let cfg = cfg.clone();
        tokio::spawn(async move { st.public.apply(st.clone(), &cfg).await });
    }
    let store = s.runner.store().clone();
    let cfg2 = cfg.clone();
    let report = tokio::task::spawn_blocking(move || crate::sources::sync(&store, &cfg2))
        .await
        .map_err(|e| anyhow::anyhow!(e))??;

    let engine_keys = |c: &Config| {
        json!([
            c.host,
            c.llama_server,
            c.keep_alive_secs,
            c.max_loaded_models,
            c.default_ctx,
            c.gpu_layers,
            c.parallel,
            c.flash_attn,
            c.cache_prompt,
            c.cache_reuse,
            c.kv_ssd_cache,
            c.kv_ssd_cache_gb,
            c.trust_remote_code,
            c.extra_args,
            c.hf_token
        ])
    };
    let restart_required = engine_keys(&old) != engine_keys(&cfg);
    Ok(Json(
        json!({ "status": "saved", "restart_required": restart_required, "sync": report }),
    ))
}

async fn sources(State(s): S) -> ApiResult<Json<Value>> {
    let cfg = s.live.read().unwrap().clone();
    let store = s.runner.store().clone();
    let imports = tokio::task::spawn_blocking(move || {
        // A dry count of what each folder holds (cheap: no GGUF parsing for existing ones).
        crate::sources::sync(&store, &cfg).map(|r| r.sources)
    })
    .await
    .map_err(|e| anyhow::anyhow!(e))??;
    let mut servers = s.servers().status().await;
    // Count only what each server adds (models Cranium runs directly are hidden).
    let visible = s.remote_models().await;
    for st in &mut servers {
        if st.cfg.enabled {
            st.models = visible.iter().filter(|m| m.server == st.cfg.id).count();
        }
    }
    Ok(Json(json!({ "imports": imports, "servers": servers })))
}

async fn sync_sources(State(s): S) -> ApiResult<Json<Value>> {
    let cfg = s.live.read().unwrap().clone();
    let store = s.runner.store().clone();
    let report = tokio::task::spawn_blocking(move || crate::sources::sync(&store, &cfg))
        .await
        .map_err(|e| anyhow::anyhow!(e))??;
    for srv in s.servers().configs() {
        s.servers().invalidate(&srv.id);
    }
    Ok(Json(
        serde_json::to_value(report).map_err(anyhow::Error::from)?,
    ))
}

#[derive(Deserialize)]
struct StartReq {
    id: String,
}

async fn start_server(State(s): S, Body(req): Body<StartReq>) -> ApiResult<Json<Value>> {
    s.servers().start(&req.id).await?;
    Ok(Json(json!({ "status": "running" })))
}

/// Install or upgrade the MLX runtime; streams progress lines as NDJSON.
async fn install_mlx(State(s): S) -> ApiResult {
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<Value>();
    let st = s.clone();
    tokio::task::spawn_blocking(move || {
        let tx2 = tx.clone();
        match crate::mlx::install(|l| {
            let _ = tx2.send(json!({ "status": l }));
        }) {
            Ok(bin) => {
                // Models that fell back to LM Studio / oMLX can now run directly again,
                // and models only mlx-vlm can run get imported.
                st.app_fallback.lock().unwrap().clear();
                let cfg = st.live.read().unwrap().clone();
                let _ = crate::sources::sync(&st.runner.store(), &cfg);
                let _ = tx.send(json!({ "status": "success", "server": bin, "done": true }));
            }
            Err(e) => {
                let _ = tx.send(json!({ "error": format!("{e:#}") }));
            }
        }
    });
    let stream = async_stream::stream! {
        while let Some(v) = rx.recv().await {
            yield Ok::<_, std::convert::Infallible>(ndjson_line(&v));
        }
    };
    Ok(Response::builder()
        .header("content-type", "application/x-ndjson")
        .body(AxBody::from_stream(stream))
        .unwrap())
}

#[derive(Deserialize)]
struct StatsQ {
    recent: Option<usize>,
}

async fn stats_snapshot(State(s): S, Query(q): Query<StatsQ>) -> Json<crate::stats::Snapshot> {
    Json(s.stats.snapshot(q.recent.unwrap_or(50)))
}

async fn stats_request(
    State(s): S,
    axum::extract::Path(id): axum::extract::Path<u64>,
) -> ApiResult<Json<crate::stats::RequestContents>> {
    s.stats.contents(id).map(Json).ok_or_else(|| {
        ApiError(
            StatusCode::NOT_FOUND,
            "this request's contents are no longer kept".into(),
        )
    })
}

async fn stats_reset(State(s): S) -> Json<Value> {
    s.stats.reset();
    Json(json!({ "status": "reset" }))
}

/// Prometheus scrape endpoint.
async fn metrics(State(s): S) -> Response {
    let body = crate::stats::prometheus(&s.stats.snapshot(0), &s.runner.running());
    Response::builder()
        .header("content-type", "text/plain; version=0.0.4")
        .body(AxBody::from(body))
        .unwrap()
}

// ---------- remote access ----------

async fn public_status(State(s): S) -> Json<Value> {
    let live = s.live.read().unwrap().clone();
    let keys: Vec<Value> = live
        .public
        .keys
        .iter()
        .map(|k| json!({ "id": k.id, "name": k.name, "prefix": k.prefix, "created_at": k.created_at }))
        .collect();
    Json(json!({
        "status": s.public.status(),
        "port": live.public.port,
        "keys": keys,
        "web_password_set": live.public.web_password_hash.is_some(),
        "tailscale": crate::config::which("tailscale").is_some(),
        "cloudflared": crate::config::which("cloudflared").is_some(),
    }))
}

#[derive(Deserialize)]
struct NewKey {
    name: String,
}

/// Create an API key. The plaintext key is returned once and never stored.
async fn create_key(State(s): S, Body(req): Body<NewKey>) -> ApiResult<Json<Value>> {
    if req.name.trim().is_empty() {
        return Err(ApiError::bad(
            "give the key a name (e.g. who or what will use it)",
        ));
    }
    let (plain, key) = crate::public::new_key(&req.name)?;
    let mut cfg = s.live.read().unwrap().clone();
    cfg.public.keys.push(key.clone());
    cfg.save()?;
    *s.live.write().unwrap() = cfg;
    Ok(Json(
        json!({ "id": key.id, "name": key.name, "prefix": key.prefix, "key": plain }),
    ))
}

async fn delete_key(
    State(s): S,
    axum::extract::Path(id): axum::extract::Path<String>,
) -> ApiResult<Json<Value>> {
    let mut cfg = s.live.read().unwrap().clone();
    let before = cfg.public.keys.len();
    cfg.public.keys.retain(|k| k.id != id);
    if cfg.public.keys.len() == before {
        return Err(ApiError(StatusCode::NOT_FOUND, "no such key".into()));
    }
    cfg.save()?;
    *s.live.write().unwrap() = cfg;
    Ok(Json(json!({ "status": "revoked" })))
}

#[derive(Deserialize)]
struct PasswordReq {
    /// Empty or missing turns web sign-in off.
    #[serde(default)]
    password: Option<String>,
}

/// Set or remove the web UI password. Either way, every browser is signed out.
async fn set_password(State(s): S, Body(req): Body<PasswordReq>) -> ApiResult<Json<Value>> {
    let pw = req.password.unwrap_or_default();
    let hash = if pw.is_empty() {
        None
    } else {
        if pw.chars().count() < crate::web::MIN_PASSWORD_LEN {
            return Err(ApiError::bad(format!(
                "use at least {} characters",
                crate::web::MIN_PASSWORD_LEN
            )));
        }
        Some(
            tokio::task::spawn_blocking(move || crate::web::hash_password(&pw))
                .await
                .map_err(|e| anyhow::anyhow!(e))??,
        )
    };
    let mut cfg = s.live.read().unwrap().clone();
    cfg.public.web_password_hash = hash;
    cfg.save()?;
    let set = cfg.public.web_password_hash.is_some();
    *s.live.write().unwrap() = cfg;
    s.public.sessions.clear();
    Ok(Json(json!({ "web_password_set": set })))
}

// ---------- chats (the web UI's storage; the desktop app reads the same file) ----------

fn chats_path() -> std::path::PathBuf {
    crate::config::home().join("chats.json")
}

async fn chats_load() -> ApiResult {
    let body = match tokio::fs::read_to_string(chats_path()).await {
        Ok(s) => s,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => "[]".into(),
        Err(e) => return Err(anyhow::Error::from(e).into()),
    };
    Ok(Response::builder()
        .header("content-type", "application/json")
        .body(AxBody::from(body))
        .unwrap())
}

async fn chats_save(body: bytes::Bytes) -> ApiResult<Json<Value>> {
    serde_json::from_slice::<Vec<Value>>(&body)
        .map_err(|e| ApiError::bad(format!("chats must be a JSON array: {e}")))?;
    let p = chats_path();
    let tmp = p.with_extension("json.tmp");
    tokio::fs::create_dir_all(p.parent().unwrap())
        .await
        .map_err(anyhow::Error::from)?;
    tokio::fs::write(&tmp, &body).await.map_err(anyhow::Error::from)?;
    tokio::fs::rename(tmp, p).await.map_err(anyhow::Error::from)?;
    Ok(Json(json!({ "status": "saved" })))
}

// ---------- per-model settings ----------

#[derive(Deserialize)]
struct ModelSettingsReq {
    model: String,
    #[serde(default)]
    num_ctx: Option<u32>,
    #[serde(default)]
    system: Option<String>,
    #[serde(default)]
    thinking: Option<bool>,
    #[serde(default)]
    options: Map<String, Value>,
    #[serde(default)]
    extra_args: Vec<String>,
    #[serde(default)]
    load: crate::store::LoadSettings,
}

/// Replace a model's saved settings. A loaded model picks them up on its
/// next request (it's reloaded automatically).
async fn save_model_settings(
    State(s): S,
    Body(req): Body<ModelSettingsReq>,
) -> ApiResult<Json<Value>> {
    if crate::remote::is_remote(&req.model) {
        return Err(ApiError::bad(
            "settings for server models are managed by that server",
        ));
    }
    req.load
        .validate()
        .map_err(|e| ApiError::bad(format!("{e:#}")))?;
    let store = s.runner.store();
    let mut m = store.resolve(&req.model)?;
    m.params.num_ctx = req.num_ctx.filter(|n| *n > 0);
    m.params.system = req.system.filter(|t| !t.trim().is_empty());
    m.params.thinking = req.thinking;
    m.params.options = req
        .options
        .into_iter()
        .filter(|(_, v)| !v.is_null())
        .collect();
    m.params.extra_args = req
        .extra_args
        .into_iter()
        .filter(|a| !a.trim().is_empty())
        .collect();
    m.params.load = req.load;
    store.save(&m)?;
    let loaded = s
        .runner
        .running()
        .iter()
        .any(|r| r.name == m.name && r.state == "ready");
    Ok(Json(json!({
        "params": m.params,
        "plan": s.runner.plan_for(&m, &crate::runner::LoadOpts::default(), m.details.embedding),
        "loaded": loaded,
    })))
}

#[derive(Deserialize)]
struct PlanReq {
    model: String,
    #[serde(default)]
    num_ctx: Option<u32>,
    #[serde(default)]
    load: crate::store::LoadSettings,
}

/// What loading the model would look like with these (unsaved) settings.
async fn preview_plan(State(s): S, Body(req): Body<PlanReq>) -> ApiResult<Json<Value>> {
    let mut m = s.runner.store().resolve(&req.model)?;
    m.params.num_ctx = req.num_ctx.filter(|n| *n > 0);
    m.params.load = req.load;
    let problem = m.params.load.validate().err().map(|e| format!("{e:#}"));
    Ok(Json(json!({
        "plan": s.runner.plan_for(&m, &crate::runner::LoadOpts::default(), m.details.embedding),
        "memory_budget": s.runner.budget(),
        "problem": problem,
    })))
}

// ---------- Cranium-managed llama.cpp ----------

impl AppState {
    async fn llama_version(&self, path: &std::path::Path) -> Option<String> {
        if let Some(v) = self.llama_versions.lock().unwrap().get(path) {
            return Some(v.clone());
        }
        let v = crate::llamacpp::probe_version(path).await.ok()?;
        self.llama_versions
            .lock()
            .unwrap()
            .insert(path.to_path_buf(), v.clone());
        Some(v)
    }
}

/// Compare the active build with the channel's newest; optionally auto-install.
async fn llama_check(s: &Arc<AppState>, background: bool) -> anyhow::Result<Value> {
    let cfg = s.live.read().unwrap().clone();
    let backend = crate::llamacpp::backend_for(&cfg);
    let current = crate::llamacpp::current();
    let result = crate::llamacpp::resolve(&cfg.llama_repo, &cfg.llama_channel, &backend).await;
    let info = match &result {
        Ok(av) => {
            json!({
                "available": crate::llamacpp::is_update(av, current.as_ref()),
                "repo": av.repo,
                "build": av.build,
                "release": av.release,
                "channel": av.channel,
                "backend": av.backend,
                "size": av.asset.size + av.extra.as_ref().map_or(0, |e| e.size),
                "checked_at": chrono::Utc::now(),
            })
        }
        Err(e) => json!({ "error": format!("{e:#}"), "checked_at": chrono::Utc::now() }),
    };
    *s.llama_update.lock().unwrap() = Some(info.clone());
    // Auto-update only replaces an existing managed install.
    if background
        && cfg.llama_auto_update
        && current.is_some()
        && info["available"] == true
        && let Ok(av) = result
    {
        tracing::info!("auto-updating llama.cpp to {}", av.build);
        if crate::llamacpp::install(&av, |_| {}).await.is_ok() {
            s.runner.unload_idle_engine("llama.cpp");
            return Box::pin(llama_check(s, false)).await;
        }
    }
    Ok(info)
}

async fn llama_status(State(s): S) -> ApiResult<Json<Value>> {
    let cfg = s.live.read().unwrap().clone();
    let current = crate::llamacpp::current();
    let system = crate::config::which("llama-server");
    let active = cfg.llama_server_bin().ok();
    let source = match (&cfg.llama_server, &active, &current) {
        (Some(_), _, _) => "custom",
        (None, Some(a), Some(c)) if *a == c.server_path() => "managed",
        (None, Some(_), _) => "system",
        _ => "none",
    };
    let active_version = match &active {
        Some(p) => s.llama_version(p).await,
        None => None,
    };
    let system_version = match &system {
        Some(p) => s.llama_version(p).await,
        None => None,
    };
    Ok(Json(json!({
        "active": { "source": source, "path": active, "version": active_version },
        "current": current,
        "installed": crate::llamacpp::installed(),
        "system": system.map(|p| json!({ "path": p, "version": system_version })),
        "settings": {
            "source": cfg.llama_source,
            "repo": cfg.llama_repo,
            "channel": cfg.llama_channel,
            "backend": cfg.llama_backend,
            "auto_update": cfg.llama_auto_update,
        },
        "backends": crate::llamacpp::backends(),
        "repos": crate::llamacpp::REPOS.iter().map(|(id, path)| json!({ "id": id, "github": path })).collect::<Vec<_>>(),
        "auto_backend": crate::llamacpp::auto_backend(),
        "update": s.llama_update.lock().unwrap().clone(),
    })))
}

async fn llama_check_now(State(s): S) -> ApiResult<Json<Value>> {
    Ok(Json(llama_check(&s, false).await?))
}

#[derive(Deserialize, Default)]
struct LlamaInstallReq {
    /// A build like `b12816`; default = newest on the configured channel.
    #[serde(default)]
    build: Option<String>,
}

/// Install (or update to) a build; streams progress as NDJSON.
async fn llama_install(State(s): S, Body(req): Body<LlamaInstallReq>) -> ApiResult {
    let cfg = s.live.read().unwrap().clone();
    let backend = crate::llamacpp::backend_for(&cfg);
    let target = req.build.unwrap_or_else(|| cfg.llama_channel.clone());
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<Value>();
    let st = s.clone();
    tokio::spawn(async move {
        let tx2 = tx.clone();
        let run = async {
            let av = crate::llamacpp::resolve(&cfg.llama_repo, &target, &backend).await?;
            let _ = tx2.send(
                json!({ "status": format!("installing llama.cpp {} ({})", av.build, av.backend) }),
            );
            crate::llamacpp::install(&av, |p| {
                let _ = tx2.send(serde_json::to_value(p).unwrap());
            })
            .await
        };
        match run.await {
            Ok(inst) => {
                let n = st.runner.unload_idle_engine("llama.cpp");
                let _ = llama_check(&st, false).await;
                let _ = tx.send(json!({ "status": "success", "done": true, "installed": inst, "restarted_models": n }));
            }
            Err(e) => {
                let _ = tx.send(json!({ "error": format!("{e:#}") }));
            }
        }
    });
    let stream = async_stream::stream! {
        while let Some(v) = rx.recv().await {
            yield Ok::<_, std::convert::Infallible>(ndjson_line(&v));
        }
    };
    Ok(Response::builder()
        .header("content-type", "application/x-ndjson")
        .body(AxBody::from_stream(stream))
        .unwrap())
}

#[derive(Deserialize)]
struct LlamaActivateReq {
    id: String,
}

async fn llama_activate(State(s): S, Body(req): Body<LlamaActivateReq>) -> ApiResult<Json<Value>> {
    let i = crate::llamacpp::activate(&req.id).map_err(|e| ApiError::bad(format!("{e:#}")))?;
    let n = s.runner.unload_idle_engine("llama.cpp");
    let _ = llama_check(&s, false).await;
    Ok(Json(json!({ "active": i, "restarted_models": n })))
}

async fn llama_remove(
    State(_s): S,
    axum::extract::Path(id): axum::extract::Path<String>,
) -> ApiResult<Json<Value>> {
    crate::llamacpp::remove(&id).map_err(|e| ApiError::bad(format!("{e:#}")))?;
    Ok(Json(json!({ "status": "removed" })))
}

/// Does any message carry an image (Ollama `images`, or OpenAI image content parts)?
pub(crate) fn has_images(messages: &[Value]) -> bool {
    messages.iter().any(|m| {
        m["images"].as_array().is_some_and(|a| !a.is_empty())
            || m["content"].as_array().is_some_and(|parts| {
                parts.iter().any(|p| {
                    matches!(
                        p["type"].as_str(),
                        Some("image_url" | "input_image" | "image")
                    )
                })
            })
    })
}

#[cfg(test)]
mod image_tests {
    use super::has_images;
    use serde_json::json;

    #[test]
    fn detects_ollama_and_openai_images() {
        assert!(!has_images(&[json!({"role": "user", "content": "hi"})]));
        assert!(!has_images(&[json!({"role": "user", "content": "hi", "images": []})]));
        assert!(has_images(&[json!({"role": "user", "content": "x", "images": ["iVBOR"]})]));
        assert!(has_images(&[json!({"role": "user", "content": [
            {"type": "text", "text": "x"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}
        ]})]));
        assert!(!has_images(&[json!({"role": "user", "content": [{"type": "text", "text": "x"}]})]));
    }
}
