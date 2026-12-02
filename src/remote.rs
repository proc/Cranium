//! Connected inference servers (oMLX, LM Studio, Ollama, anything
//! OpenAI-compatible). Their models appear as `@<server>/<model>` and
//! requests are proxied to them. A server that isn't running is started on
//! demand when it has a start command.

use crate::config::{Config, which};
use anyhow::{Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const CACHE_TTL: Duration = Duration::from_secs(15);
const START_TIMEOUT: Duration = Duration::from_secs(120);

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ServerCfg {
    /// Short id used in model names: `@<id>/<model>`.
    pub id: String,
    /// Display name.
    pub name: String,
    /// OpenAI-compatible base URL, usually ending in `/v1`.
    pub url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key: Option<String>,
    /// Command that starts the server when it isn't running.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub start_command: Vec<String>,
    #[serde(default = "yes")]
    pub enabled: bool,
    /// `omlx`, `lmstudio`, `ollama` or `openai` (generic).
    #[serde(default = "openai")]
    pub kind: String,
    /// True for servers Cranium found by itself (not saved unless edited).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub detected: bool,
}

fn yes() -> bool {
    true
}
fn openai() -> String {
    "openai".into()
}

impl ServerCfg {
    pub fn v1(&self) -> String {
        let u = self.url.trim_end_matches('/');
        if u.ends_with("/v1") {
            u.to_string()
        } else {
            format!("{u}/v1")
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct RemoteModel {
    /// Full Cranium name: `@server/model-id`.
    pub name: String,
    pub server: String,
    pub server_name: String,
    /// The id the server knows it by.
    pub id: String,
    pub size: Option<u64>,
    pub architecture: Option<String>,
    pub parameter_size: Option<String>,
    pub quantization: Option<String>,
    pub context_length: Option<u64>,
    /// The window the server has it loaded with right now (LM Studio), when known.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub loaded_context_length: Option<u64>,
    pub format: Option<String>,
    pub vision: bool,
    pub tools: bool,
    pub embedding: bool,
    /// Text-to-speech and similar: not usable for chat.
    pub speech: bool,
    /// Folder relative to the app's model directory, when known (LM Studio).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    /// The model's folder on disk, when known.
    #[serde(skip)]
    pub dir: Option<PathBuf>,
    /// Cranium can load/unload it on the server.
    pub manages_memory: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct ServerStatus {
    #[serde(flatten)]
    pub cfg: ServerCfg,
    pub online: bool,
    pub models: usize,
    pub error: Option<String>,
    pub can_start: bool,
}

struct Cached {
    at: Instant,
    online: bool,
    error: Option<String>,
    models: Vec<RemoteModel>,
}

pub struct Servers {
    list: Vec<ServerCfg>,
    http: reqwest::Client,
    cache: Mutex<HashMap<String, Cached>>,
    starting: Mutex<HashMap<String, Arc<tokio::sync::Mutex<()>>>>,
}

/// Name → (server id, model id) for `@server/model`.
pub fn split(name: &str) -> Option<(&str, &str)> {
    name.strip_prefix('@')?.split_once('/')
}

pub fn is_remote(name: &str) -> bool {
    name.starts_with('@')
}

impl Servers {
    pub fn new(cfg: &Config) -> Self {
        Self {
            list: effective(cfg),
            http: reqwest::Client::builder()
                .connect_timeout(Duration::from_secs(3))
                .build()
                .unwrap(),
            cache: Mutex::new(HashMap::new()),
            starting: Mutex::new(HashMap::new()),
        }
    }

    pub fn configs(&self) -> &[ServerCfg] {
        &self.list
    }

    pub fn get(&self, id: &str) -> Option<&ServerCfg> {
        self.list.iter().find(|s| s.id.eq_ignore_ascii_case(id))
    }

    pub fn auth(&self, s: &ServerCfg, rb: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match &s.api_key {
            Some(k) if !k.is_empty() => rb.bearer_auth(k),
            _ => rb,
        }
    }

    /// Ask the server for its model list. Ok(None) = not reachable.
    async fn probe(&self, s: &ServerCfg) -> Result<Option<Vec<String>>> {
        let rb = self
            .http
            .get(format!("{}/models", s.v1()))
            .timeout(Duration::from_secs(4));
        let resp = match self.auth(s, rb).send().await {
            Ok(r) => r,
            Err(e) if e.is_connect() || e.is_timeout() => return Ok(None),
            Err(e) => return Err(e.into()),
        };
        match resp.status().as_u16() {
            200 => {}
            401 | 403 => bail!(
                "{} needs an API key (add it in Settings → Connected servers)",
                s.name
            ),
            c => bail!("{} returned HTTP {c}", s.name),
        }
        let v: Value = resp.json().await?;
        let ids = v["data"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|m| m["id"].as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();
        Ok(Some(ids))
    }

    /// Models of one server, from the live API when it's up, else from its files on disk.
    pub async fn models(&self, s: &ServerCfg) -> (Vec<RemoteModel>, bool, Option<String>) {
        if let Some(c) = self.cache.lock().unwrap().get(&s.id)
            && c.at.elapsed() < CACHE_TTL
        {
            return (c.models.clone(), c.online, c.error.clone());
        }
        let catalog = offline_catalog(s).await;
        let (online, error, mut models) = match self.probe(s).await {
            Ok(Some(ids)) => {
                let models = ids
                    .into_iter()
                    .map(|id| {
                        // Enrich with what we know from disk, matching on the last path segment.
                        let hit = catalog.iter().find(|c| same_model(&c.id, &id)).cloned();
                        let mut m = hit.unwrap_or_else(|| bare(s, &id));
                        m.id = id.clone();
                        m.name = format!("@{}/{}", s.id, id);
                        m
                    })
                    .collect();
                (true, None, models)
            }
            Ok(None) => (false, None, catalog),
            Err(e) => (false, Some(format!("{e:#}")), catalog),
        };
        if online && s.kind == "lmstudio" {
            self.lmstudio_loaded(s, &mut models).await;
        }
        models.sort_by_key(|a| a.id.to_lowercase());
        self.cache.lock().unwrap().insert(
            s.id.clone(),
            Cached {
                at: Instant::now(),
                online,
                error: error.clone(),
                models: models.clone(),
            },
        );
        (models, online, error)
    }

    /// LM Studio's own API says which models are loaded and with what context
    /// window; its OpenAI-style list doesn't. Best effort: older versions lack it.
    async fn lmstudio_loaded(&self, s: &ServerCfg, models: &mut [RemoteModel]) {
        let root = s.v1();
        let root = root.trim_end_matches("/v1");
        let rb = self
            .http
            .get(format!("{root}/api/v0/models"))
            .timeout(Duration::from_secs(3));
        let Ok(resp) = self.auth(s, rb).send().await else { return };
        let Ok(v) = resp.json::<Value>().await else { return };
        for e in v["data"].as_array().into_iter().flatten() {
            let Some(id) = e["id"].as_str() else { continue };
            let loaded = e["state"].as_str().is_none_or(|st| st == "loaded");
            for m in models.iter_mut().filter(|m| m.id == id || same_model(&m.id, id)) {
                if m.context_length.is_none() {
                    m.context_length = e["max_context_length"].as_u64();
                }
                if loaded {
                    m.loaded_context_length = e["loaded_context_length"].as_u64();
                }
            }
        }
    }

    pub async fn all_models(&self) -> Vec<RemoteModel> {
        let futs = self
            .list
            .iter()
            .filter(|s| s.enabled)
            .map(|s| self.models(s));
        futures::future::join_all(futs)
            .await
            .into_iter()
            .flat_map(|(m, ..)| m)
            .collect()
    }

    pub async fn status(&self) -> Vec<ServerStatus> {
        let futs = self.list.iter().map(|s| async move {
            let (models, online, error) = if s.enabled {
                self.models(s).await
            } else {
                (vec![], false, None)
            };
            ServerStatus {
                cfg: redact(s),
                online,
                models: models.len(),
                error,
                can_start: !s.start_command.is_empty(),
            }
        });
        futures::future::join_all(futs).await
    }

    pub fn invalidate(&self, id: &str) {
        self.cache.lock().unwrap().remove(id);
    }

    /// Resolve `@server/model` to a running server and the id it uses for the model.
    pub async fn resolve(&self, name: &str) -> Result<(ServerCfg, String)> {
        let (sid, mid) = split(name).ok_or_else(|| anyhow!("not a server model: {name}"))?;
        let s = self
            .get(sid)
            .ok_or_else(|| anyhow!("no connected server named '{sid}'"))?
            .clone();
        if !s.enabled {
            bail!("{} is disabled in Settings", s.name);
        }
        let ids = self.ensure_up(&s).await?;
        // The server's own id wins; fall back to fuzzy matching (catalog ids may differ).
        let id = ids
            .iter()
            .find(|i| *i == mid)
            .or_else(|| ids.iter().find(|i| i.eq_ignore_ascii_case(mid)))
            .or_else(|| ids.iter().find(|i| same_model(i, mid)))
            .cloned()
            .unwrap_or_else(|| mid.to_string());
        Ok((s, id))
    }

    /// Make sure the server answers, starting it if we know how. Returns its model ids.
    pub async fn ensure_up(&self, s: &ServerCfg) -> Result<Vec<String>> {
        if let Some(ids) = self.probe(s).await? {
            return Ok(ids);
        }
        if s.start_command.is_empty() {
            bail!(
                "{} isn't running at {} (start it, or add a start command in Settings)",
                s.name,
                s.url
            );
        }
        let lock = self
            .starting
            .lock()
            .unwrap()
            .entry(s.id.clone())
            .or_default()
            .clone();
        let _g = lock.lock().await;
        if let Some(ids) = self.probe(s).await? {
            return Ok(ids);
        }
        tracing::info!("starting {}: {}", s.name, s.start_command.join(" "));
        spawn_detached(&s.start_command).map_err(|e| anyhow!("couldn't start {}: {e}", s.name))?;
        let t0 = Instant::now();
        while t0.elapsed() < START_TIMEOUT {
            tokio::time::sleep(Duration::from_millis(500)).await;
            if let Some(ids) = self.probe(s).await? {
                self.invalidate(&s.id);
                tracing::info!("{} is up after {:.1}s", s.name, t0.elapsed().as_secs_f32());
                return Ok(ids);
            }
        }
        bail!(
            "{} didn't come up within {}s",
            s.name,
            START_TIMEOUT.as_secs()
        )
    }

    /// Whether Cranium can load/unload this server's models and see what's loaded.
    pub fn manages_memory(s: &ServerCfg) -> bool {
        matches!(s.kind.as_str(), "omlx" | "ollama" | "lmstudio")
    }

    /// Load a model into the server's memory (blocks until it's ready).
    pub async fn load_model(&self, s: &ServerCfg, id: &str) -> Result<()> {
        let root = s.v1();
        let root = root.trim_end_matches("/v1");
        let rb = match s.kind.as_str() {
            "omlx" => self
                .http
                .post(format!("{root}/v1/models/{}/load", seg(id))),
            "ollama" => self
                .http
                .post(format!("{root}/api/generate"))
                .json(&serde_json::json!({ "model": id })),
            "lmstudio" => self
                .http
                .post(format!("{root}/api/v1/models/load"))
                .json(&serde_json::json!({ "model": id })),
            // Anything else loads a model on first use: send it one token's worth of work.
            _ => self.http.post(format!("{}/chat/completions", s.v1())).json(&serde_json::json!({
                "model": id,
                "messages": [{ "role": "user", "content": "hi" }],
                "max_tokens": 1,
            })),
        };
        let resp = self
            .auth(s, rb.timeout(Duration::from_secs(600)))
            .send()
            .await?;
        check(s, resp).await.map(|_| ())
    }

    /// Free a model's memory on the server. Ok(false) = it wasn't loaded.
    pub async fn unload_model(&self, s: &ServerCfg, id: &str) -> Result<bool> {
        let root = s.v1();
        let root = root.trim_end_matches("/v1");
        if s.kind == "lmstudio" {
            // LM Studio unloads by instance; a model can have several.
            let instances: Vec<String> = self
                .lmstudio_models(s)
                .await
                .iter()
                .filter(|m| m["key"].as_str() == Some(id))
                .flat_map(|m| m["loaded_instances"].as_array().cloned().unwrap_or_default())
                .filter_map(|i| i["id"].as_str().map(str::to_string))
                .collect();
            for inst in &instances {
                let rb = self
                    .http
                    .post(format!("{root}/api/v1/models/unload"))
                    .json(&serde_json::json!({ "instance_id": inst }))
                    .timeout(Duration::from_secs(60));
                let resp = self.auth(s, rb).send().await?;
                if resp.status().as_u16() != 404 {
                    check(s, resp).await?;
                }
            }
            return Ok(!instances.is_empty());
        }
        let rb = match s.kind.as_str() {
            "omlx" => self
                .http
                .post(format!("{root}/v1/models/{}/unload", seg(id))),
            "ollama" => self
                .http
                .post(format!("{root}/api/generate"))
                .json(&serde_json::json!({ "model": id, "keep_alive": 0 })),
            _ => bail!("{} manages its own memory", s.name),
        };
        let resp = match self.auth(s, rb.timeout(Duration::from_secs(60))).send().await {
            Ok(r) => r,
            // Not running, so nothing is loaded.
            Err(e) if e.is_connect() => return Ok(false),
            Err(e) => return Err(e.into()),
        };
        if matches!(resp.status().as_u16(), 400 | 404) {
            return Ok(false);
        }
        check(s, resp).await.map(|_| true)
    }

    /// LM Studio's native model list (`/api/v1/models`), with loaded instances.
    /// Empty if it isn't running or is too old to have this API.
    async fn lmstudio_models(&self, s: &ServerCfg) -> Vec<Value> {
        let root = s.v1();
        let root = root.trim_end_matches("/v1");
        let rb = self
            .http
            .get(format!("{root}/api/v1/models"))
            .timeout(Duration::from_secs(2));
        let Ok(resp) = self.auth(s, rb).send().await else {
            return vec![];
        };
        if !resp.status().is_success() {
            return vec![];
        }
        resp.json::<Value>()
            .await
            .ok()
            .and_then(|v| v["models"].as_array().cloned())
            .unwrap_or_default()
    }

    /// Models the server has in memory right now (empty if it's not running).
    pub async fn loaded(&self, s: &ServerCfg) -> Vec<LoadedRemote> {
        let root = s.v1();
        let root = root.trim_end_matches("/v1");
        if s.kind == "lmstudio" {
            return self
                .lmstudio_models(s)
                .await
                .iter()
                .filter(|m| m["loaded_instances"].as_array().is_some_and(|a| !a.is_empty()))
                .filter_map(|m| {
                    Some(LoadedRemote {
                        id: m["key"].as_str()?.to_string(),
                        loading: false,
                        size: m["size_bytes"].as_u64(),
                    })
                })
                .collect();
        }
        let url = match s.kind.as_str() {
            "omlx" => format!("{root}/v1/models/status"),
            "ollama" => format!("{root}/api/ps"),
            _ => return vec![],
        };
        let rb = self.http.get(url).timeout(Duration::from_secs(2));
        let Ok(resp) = self.auth(s, rb).send().await else {
            return vec![];
        };
        if !resp.status().is_success() {
            return vec![];
        }
        let Ok(v) = resp.json::<Value>().await else {
            return vec![];
        };
        parse_loaded(&v)
    }

    pub async fn start(&self, id: &str) -> Result<()> {
        let s = self
            .get(id)
            .ok_or_else(|| anyhow!("no server '{id}'"))?
            .clone();
        self.ensure_up(&s).await.map(|_| ())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct LoadedRemote {
    pub id: String,
    /// Still loading.
    pub loading: bool,
    /// Memory it uses, when the server says.
    pub size: Option<u64>,
}

/// Read a "what's loaded" answer: oMLX's `/v1/models/status` or Ollama's `/api/ps`.
/// Lenient about field names, since these APIs aren't formally specified.
fn parse_loaded(v: &Value) -> Vec<LoadedRemote> {
    let list = ["models", "data"]
        .iter()
        .find_map(|k| v[*k].as_array())
        .or(v.as_array());
    let mut out = vec![];
    for m in list.into_iter().flatten() {
        let Some(id) = ["id", "model_id", "name", "model"]
            .iter()
            .find_map(|k| m[*k].as_str())
        else {
            continue;
        };
        let status = ["status", "state"]
            .iter()
            .find_map(|k| m[*k].as_str())
            .unwrap_or("")
            .to_lowercase();
        let loading = status == "loading";
        // Ollama's /api/ps lists only loaded models and has no status field.
        let loaded = m["loaded"].as_bool().or(m["is_loaded"].as_bool()).unwrap_or(
            matches!(status.as_str(), "loaded" | "ready" | "active" | "running")
                || (status.is_empty() && m.get("size_vram").is_some()),
        );
        if !loaded && !loading {
            continue;
        }
        let size = [
            "memory_bytes",
            "memory",
            "estimated_size",
            "estimated_memory",
            "size_vram",
            "size",
        ]
        .iter()
        .find_map(|k| m[*k].as_u64());
        out.push(LoadedRemote {
            id: id.to_string(),
            loading,
            size,
        });
    }
    out
}

/// Turn an error response into a readable message.
async fn check(s: &ServerCfg, resp: reqwest::Response) -> Result<Value> {
    let code = resp.status();
    let v: Value = resp.json().await.unwrap_or(Value::Null);
    if code.is_success() {
        return Ok(v);
    }
    let msg = v["error"]["message"]
        .as_str()
        .or(v["error"].as_str())
        .or(v["detail"].as_str())
        .map(str::to_string)
        .unwrap_or_else(|| format!("HTTP {}", code.as_u16()));
    bail!("{}: {msg}", s.name)
}

/// Percent-encode one URL path segment (model ids may contain `/`).
fn seg(s: &str) -> String {
    let mut out = String::new();
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || b"-._~".contains(&b) {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// Don't leak keys through the status API.
fn redact(s: &ServerCfg) -> ServerCfg {
    let mut s = s.clone();
    if s.api_key.as_deref().is_some_and(|k| !k.is_empty()) {
        s.api_key = Some("********".into());
    }
    s
}

fn bare(s: &ServerCfg, id: &str) -> RemoteModel {
    let lower = id.to_lowercase();
    RemoteModel {
        name: format!("@{}/{}", s.id, id),
        server: s.id.clone(),
        server_name: s.name.clone(),
        id: id.to_string(),
        size: None,
        architecture: None,
        parameter_size: None,
        quantization: None,
        context_length: None,
        loaded_context_length: None,
        format: None,
        vision: false,
        tools: false,
        embedding: lower.contains("embed") || lower.contains("rerank"),
        speech: lower.contains("tts") || lower.contains("whisper"),
        path: None,
        dir: None,
        manages_memory: Servers::manages_memory(s),
    }
}

fn same_model(a: &str, b: &str) -> bool {
    let last = |s: &str| s.rsplit('/').next().unwrap_or(s).to_lowercase();
    a.eq_ignore_ascii_case(b) || last(a) == last(b)
}

fn spawn_detached(cmd: &[String]) -> std::io::Result<()> {
    crate::process::detached(&cmd[0])
        .args(&cmd[1..])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .map(|_| ())
}

// ---------- detection ----------

/// Drop saved entries that are identical to what detection would produce, so
/// detected servers keep following their defaults until the user edits them.
pub fn prune_defaults(cfg: &mut Config) {
    let detected = detect(cfg);
    cfg.servers
        .retain(|s| !(s.detected && detected.iter().any(|d| d == s)));
}

/// Configured servers plus auto-detected ones (configured entries win by id).
pub fn effective(cfg: &Config) -> Vec<ServerCfg> {
    let mut out = cfg.servers.clone();
    if cfg.autodetect_servers {
        for d in detect(cfg) {
            if !out.iter().any(|s| s.id == d.id) {
                out.push(d);
            }
        }
    }
    out
}

pub fn detect(cfg: &Config) -> Vec<ServerCfg> {
    let mut v = vec![];
    let home = dirs::home_dir().unwrap_or_default();

    let omlx = [home.join(".omlx/bin/omlx")]
        .into_iter()
        .find(|p| p.is_file())
        .or_else(|| which("omlx"));
    if let Some(bin) = omlx {
        let port = omlx_settings()
            .and_then(|s| s["server"]["port"].as_u64())
            .unwrap_or(8000);
        v.push(ServerCfg {
            id: "omlx".into(),
            name: "oMLX".into(),
            url: format!("http://127.0.0.1:{port}/v1"),
            api_key: None,
            start_command: vec![bin.display().to_string(), "start".into()],
            enabled: true,
            kind: "omlx".into(),
            detected: true,
        });
    }

    let lms_name = if cfg!(windows) { "lms.exe" } else { "lms" };
    let lms = [
        home.join(".lmstudio/bin").join(lms_name),
        home.join(".cache/lm-studio/bin").join(lms_name),
    ]
    .into_iter()
    .find(|p| p.is_file())
    .or_else(|| which("lms"));
    if let Some(bin) = lms {
        // The port is user-configurable; `lms` reports it even while stopped.
        let port = lmstudio_port(&bin);
        v.push(ServerCfg {
            id: "lmstudio".into(),
            name: "LM Studio".into(),
            url: format!("http://127.0.0.1:{port}/v1"),
            api_key: None,
            start_command: vec![bin.display().to_string(), "server".into(), "start".into()],
            // Models Cranium runs itself are hidden from the server's list.
            enabled: true,
            kind: "lmstudio".into(),
            detected: true,
        });
    }

    if let Some(bin) = which("ollama") {
        v.push(ServerCfg {
            id: "ollama".into(),
            name: "Ollama".into(),
            url: "http://127.0.0.1:11434/v1".into(),
            api_key: None,
            start_command: vec![bin.display().to_string(), "serve".into()],
            // Ollama's GGUFs are already imported and run by llama.cpp; the
            // server is only needed for models llama.cpp can't load.
            enabled: !cfg.import_ollama,
            kind: "ollama".into(),
            detected: true,
        });
    }
    v
}

fn omlx_settings() -> Option<Value> {
    let p = dirs::home_dir()?.join(".omlx/settings.json");
    serde_json::from_str(&std::fs::read_to_string(p).ok()?).ok()
}

// ---------- offline catalogs ----------

/// What a server would offer, read from disk, so models are listed (and the
/// server can be started on demand) even while it's not running.
async fn offline_catalog(s: &ServerCfg) -> Vec<RemoteModel> {
    let s2 = s.clone();
    tokio::task::spawn_blocking(move || match s2.kind.as_str() {
        "omlx" => omlx_catalog(&s2),
        "lmstudio" => lmstudio_catalog(&s2),
        "ollama" => ollama_catalog(&s2),
        _ => vec![],
    })
    .await
    .unwrap_or_default()
}

fn omlx_catalog(s: &ServerCfg) -> Vec<RemoteModel> {
    let mut out = vec![];
    for root in crate::sources::omlx_dirs() {
        for dir in crate::sources::omlx_model_folders(&root) {
            // oMLX names a model by its folder (no org), so the name stays the
            // same whether or not the server is running.
            let Some(id) = dir.file_name().map(|n| n.to_string_lossy().into_owned()) else {
                continue;
            };
            let mut m = from_hf_dir(s, &id, &dir);
            m.dir = Some(dir);
            out.push(m);
        }
    }
    out
}

/// Describe a Hugging Face-style model folder (config.json + safetensors).
fn from_hf_dir(s: &ServerCfg, id: &str, dir: &std::path::Path) -> RemoteModel {
    let mut m = bare(s, id);
    let cfg: Value = std::fs::read_to_string(dir.join("config.json"))
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_default();
    let text = if cfg["text_config"].is_object() {
        &cfg["text_config"]
    } else {
        &cfg
    };
    m.architecture = cfg["model_type"]
        .as_str()
        .or(text["model_type"].as_str())
        .map(str::to_string);
    m.context_length = crate::sources::hf_context_length(text);
    m.vision = cfg["vision_config"].is_object();
    if let Some(q) = cfg.get("quantization").or(cfg.get("quantization_config"))
        && let Some(bits) = q["bits"].as_u64()
    {
        m.quantization = Some(format!("{bits}-bit"));
    }
    m.format = Some("mlx".into());
    m.size = std::fs::read_dir(dir).ok().map(|r| {
        r.flatten()
            .filter(|e| e.path().extension().is_some_and(|x| x == "safetensors"))
            .filter_map(|e| e.metadata().ok())
            .map(|md| md.len())
            .sum()
    });
    let lower = id.to_lowercase();
    // Speech models (TTS) aren't chat models.
    let arch = m.architecture.clone().unwrap_or_default().to_lowercase();
    if lower.contains("tts")
        || lower.contains("chatterbox")
        || lower.contains("zonos")
        || arch.contains("tts")
    {
        m.speech = true;
    }
    m
}

fn lmstudio_catalog(s: &ServerCfg) -> Vec<RemoteModel> {
    let Some(bin) = s.start_command.first() else {
        return vec![];
    };
    let out = crate::process::command(bin)
        .args(["ls", "--json"])
        .stdin(std::process::Stdio::null())
        .output();
    let Ok(out) = out else { return vec![] };
    let list: Vec<Value> = serde_json::from_slice(&out.stdout).unwrap_or_default();
    list.iter()
        .filter_map(|m| {
            let id = m["modelKey"].as_str()?;
            let mut r = bare(s, id);
            r.size = m["sizeBytes"].as_u64();
            r.architecture = m["architecture"].as_str().map(str::to_string);
            r.parameter_size = m["paramsString"].as_str().map(str::to_string);
            r.quantization = m["quantization"]["name"].as_str().map(str::to_string);
            r.context_length = m["maxContextLength"].as_u64();
            r.format = m["format"].as_str().map(str::to_string);
            r.vision = m["vision"].as_bool().unwrap_or(false);
            r.tools = m["trainedForToolUse"].as_bool().unwrap_or(false);
            r.embedding = m["type"].as_str() == Some("embedding");
            r.path = m["path"].as_str().map(str::to_string);
            r.dir = r
                .path
                .as_ref()
                .and_then(|p| crate::sources::lmstudio_dir().map(|d| d.join(p)));
            Some(r)
        })
        .collect()
}

fn ollama_catalog(s: &ServerCfg) -> Vec<RemoteModel> {
    let Some(root) = crate::sources::ollama_dir() else {
        return vec![];
    };
    let manifests = root.join("manifests/registry.ollama.ai/library");
    let mut out = vec![];
    for m in std::fs::read_dir(&manifests)
        .into_iter()
        .flatten()
        .flatten()
    {
        for t in std::fs::read_dir(m.path()).into_iter().flatten().flatten() {
            let id = format!(
                "{}:{}",
                m.file_name().to_string_lossy(),
                t.file_name().to_string_lossy()
            );
            out.push(bare(s, &id));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn naming() {
        assert_eq!(
            split("@omlx/mlx-community/Foo"),
            Some(("omlx", "mlx-community/Foo"))
        );
        assert_eq!(split("ollama/foo:1b"), None);
        assert!(same_model("mlx-community/Inkling-2-Mini", "Inkling-2-Mini"));
        assert!(!same_model("a/x", "a/y"));
        let s = ServerCfg {
            id: "x".into(),
            name: "X".into(),
            url: "http://h:1/".into(),
            api_key: None,
            start_command: vec![],
            enabled: true,
            kind: "openai".into(),
            detected: false,
        };
        assert_eq!(s.v1(), "http://h:1/v1");
    }
}

/// LM Studio's configured server port, via `lms server status --json`.
/// Cached for a few minutes: detection runs often and this spawns a process.
fn lmstudio_port(bin: &std::path::Path) -> u64 {
    static CACHE: std::sync::Mutex<Option<(Instant, u64)>> = std::sync::Mutex::new(None);
    if let Some((at, port)) = *CACHE.lock().unwrap()
        && at.elapsed() < Duration::from_secs(300)
    {
        return port;
    }
    let port = crate::process::command(bin)
        .args(["server", "status", "--json"])
        .stdin(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .output()
        .ok()
        .and_then(|o| serde_json::from_slice::<Value>(&o.stdout).ok())
        .and_then(|v| v["port"].as_u64())
        .unwrap_or(1234);
    *CACHE.lock().unwrap() = Some((Instant::now(), port));
    port
}

#[cfg(test)]
mod loaded_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_omlx_and_ollama_status() {
        let omlx = json!({ "models": [
            { "id": "A", "loaded": true, "estimated_size": 100 },
            { "id": "B", "loaded": false },
            { "id": "C", "status": "loading" },
        ]});
        let got = parse_loaded(&omlx);
        assert_eq!(got.len(), 2);
        assert_eq!(got[0], LoadedRemote { id: "A".into(), loading: false, size: Some(100) });
        assert!(got[1].loading);

        let ollama = json!({ "models": [{ "name": "qwen3:8b", "model": "qwen3:8b", "size_vram": 5 }] });
        assert_eq!(parse_loaded(&ollama)[0].size, Some(5));
        assert_eq!(seg("org/m 1"), "org%2Fm%201");
    }
}
