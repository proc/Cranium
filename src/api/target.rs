//! Where a request goes: a local llama-server (via a [`Lease`]) or a
//! connected remote server. Both speak the OpenAI API under `/v1`.

use serde_json::Value;
use super::AppState;
use crate::remote::{self, ServerCfg};
use crate::runner::{Lease, LoadOpts};
use crate::store::{Details, Manifest, ModelParams};

pub enum Target {
    Local(Lease),
    Remote {
        server: ServerCfg,
        id: String,
        manifest: Box<Manifest>,
    },
}

impl Target {
    pub fn manifest(&self) -> &Manifest {
        match self {
            Target::Local(l) => &l.manifest,
            Target::Remote { manifest, .. } => manifest,
        }
    }

    pub fn name(&self) -> &str {
        &self.manifest().name
    }

    /// The `model` value the backend expects.
    pub fn model_id(&self) -> &str {
        match self {
            Target::Local(l) => &l.model_id,
            Target::Remote { id, .. } => id,
        }
    }

    pub fn is_local(&self) -> bool {
        matches!(self, Target::Local(_))
    }

    pub fn lease(&self) -> Option<&Lease> {
        match self {
            Target::Local(l) => Some(l),
            Target::Remote { .. } => None,
        }
    }

    /// mlx-vlm has no sampling flags: put the model's defaults into the request
    /// wherever the client (or the model's own settings) left them unset.
    pub fn add_sampling_defaults(&self, body: &mut Value) {
        let (Target::Local(l), Some(obj)) = (self, body.as_object_mut()) else {
            return;
        };
        if let Some(on) = l.manifest.params.thinking {
            default_thinking(obj, on, l.engine == "llama.cpp");
        }
        if l.engine != "mlx-vlm" {
            return;
        }
        for (k, v) in crate::mlx::sampling_defaults(l.manifest.primary()) {
            if obj.get(k).is_none_or(Value::is_null) {
                obj.insert(k.into(), v);
            }
        }
        // mlx-vlm's default seed is a fixed 0, so every reply to the same prompt would be
        // identical. A fresh seed per request, unless the client chose one.
        if obj.get("seed").is_none_or(Value::is_null) {
            let mut b = [0u8; 4];
            if getrandom::fill(&mut b).is_ok() {
                obj.insert("seed".into(), (u32::from_le_bytes(b) >> 1).into());
            }
        }
    }

    /// POST to an OpenAI-style path relative to `/v1` (e.g. `/chat/completions`).
    pub fn post(&self, http: &reqwest::Client, path: &str) -> reqwest::RequestBuilder {
        match self {
            Target::Local(l) => http.post(format!("{}/v1{path}", l.base_url())),
            Target::Remote { server, .. } => {
                let rb = http.post(format!("{}{path}", server.v1()));
                match &server.api_key {
                    Some(k) if !k.is_empty() => rb.bearer_auth(k),
                    _ => rb,
                }
            }
        }
    }
}

impl AppState {
    pub fn servers(&self) -> std::sync::Arc<remote::Servers> {
        self.servers.read().unwrap().clone()
    }

    /// Load a server model into that server's memory (starting the server if needed).
    pub async fn load_remote(&self, name: &str) -> anyhow::Result<()> {
        let servers = self.servers();
        let (server, id) = servers.resolve(name).await?;
        if remote::Servers::manages_memory(&server) {
            servers.load_model(&server, &id).await?;
        }
        Ok(())
    }

    /// Free a server model's memory. Never starts the server.
    pub async fn unload_remote(&self, name: &str) -> anyhow::Result<bool> {
        let servers = self.servers();
        let (sid, mid) = remote::split(name).ok_or_else(|| anyhow::anyhow!("not a server model: {name}"))?;
        let server = servers
            .get(sid)
            .ok_or_else(|| anyhow::anyhow!("no connected server named '{sid}'"))?
            .clone();
        servers.unload_model(&server, mid).await
    }

    /// Resolve a model name to something we can send requests to, loading or
    /// starting it as needed.
    pub async fn target(&self, name: &str, opts: LoadOpts) -> anyhow::Result<Target> {
        if remote::is_remote(name) {
            let servers = self.servers();
            let (server, id) = servers.resolve(name).await?;
            let manifest = Manifest {
                name: format!("@{}/{}", server.id, id),
                source: format!("server:{}", server.id),
                files: vec![],
                mmproj: None,
                size: 0,
                digest: String::new(),
                created_at: chrono::Utc::now(),
                params: ModelParams::default(),
                defaults: None,
                details: Details::default(),
                format: "remote".into(),
            };
            return Ok(Target::Remote {
                server,
                id,
                manifest: Box::new(manifest),
            });
        }
        let manifest = self.runner.store().resolve(name)?;
        let ollama_id = manifest.source.strip_prefix("ollama:").map(str::to_string);
        if let Some(id) = &ollama_id
            && self
                .ollama_fallback
                .lock()
                .unwrap()
                .contains(&manifest.name)
        {
            return self.via_ollama(manifest, id).await;
        }
        // MLX models imported from LM Studio / oMLX can fall back to that app's server.
        let app = manifest
            .is_mlx()
            .then(|| {
                ["lmstudio", "omlx"]
                    .into_iter()
                    .find(|a| manifest.source.starts_with(&format!("{a}:")))
            })
            .flatten();
        if let Some(app) = app
            && self.app_fallback.lock().unwrap().contains(&manifest.name)
        {
            return self.via_app(app, manifest).await;
        }
        // An image chat on a model mlx-lm runs: it switches to mlx-vlm. If mlx-vlm
        // can't load these files, image chats (only) go to the app's server.
        let image_switch = self.runner.image_switch(&manifest, opts.images);
        if let Some(app) = app
            && image_switch
            && self.runner.vlm_failed(&manifest.name)
        {
            return self.via_app(app, manifest).await;
        }
        match self.runner.acquire(&manifest.name, opts).await {
            Ok(lease) => Ok(Target::Local(lease)),
            // No MLX runtime yet, or mlx-lm can't load it: the app's own server can.
            Err(e) if app.is_some() => {
                let app = app.unwrap();
                tracing::info!("{}: {e:#}; using {app}'s server instead", manifest.name);
                // Remember only real load failures; a missing runtime can be installed.
                let load_failed =
                    e.to_string().contains("exited while loading") && !image_switch;
                match self.via_app(app, manifest.clone()).await {
                    Ok(t) => {
                        if load_failed {
                            self.app_fallback.lock().unwrap().insert(manifest.name);
                        }
                        Ok(t)
                    }
                    Err(e2) => Err(anyhow::anyhow!(
                        "{e:#}\n\nTried {app}'s own server instead: {e2:#}"
                    )),
                }
            }
            // Some Ollama models use Ollama-specific GGUF variants that upstream
            // llama.cpp can't load. Hand those to Ollama itself.
            Err(e) if ollama_id.is_some() && e.to_string().contains("exited while loading") => {
                tracing::info!(
                    "{} can't run on llama.cpp; using the Ollama server instead",
                    manifest.name
                );
                let id = ollama_id.unwrap();
                match self.via_ollama(manifest.clone(), &id).await {
                    Ok(t) => {
                        self.ollama_fallback.lock().unwrap().insert(manifest.name);
                        Ok(t)
                    }
                    Err(e2) => Err(e.context(format!("llama.cpp can't load this Ollama model, and Ollama itself failed too: {e2:#}"))),
                }
            }
            Err(e) => Err(e),
        }
    }

    /// Serve an imported MLX model through its app's server (`lmstudio` or `omlx`).
    async fn via_app(&self, kind: &str, manifest: Manifest) -> anyhow::Result<Target> {
        let live = self.live.read().unwrap().clone();
        // Configured entries (which may carry an API key) win over detected defaults.
        let server = live
            .servers
            .iter()
            .cloned()
            .chain(remote::detect(&live))
            .find(|s| s.kind == kind)
            .ok_or_else(|| anyhow::anyhow!("{kind} isn't installed"))?;
        let ids = self.servers().ensure_up(&server).await?;
        // Map our folder to the server's model id via its catalog (by real path).
        let real = manifest.primary().canonicalize().ok();
        let (models, ..) = self.servers().models(&server).await;
        let folder = manifest
            .primary()
            .file_name()
            .map(|n| n.to_string_lossy().to_lowercase())
            .unwrap_or_default();
        let id = models
            .iter()
            .find(|m| real.is_some() && m.dir.as_ref().and_then(|d| d.canonicalize().ok()) == real)
            .map(|m| m.id.clone())
            .or_else(|| {
                ids.iter()
                    .find(|i| i.to_lowercase().ends_with(&folder))
                    .cloned()
            })
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "{} doesn't know {}",
                    server.name,
                    manifest.primary().display()
                )
            })?;
        Ok(Target::Remote {
            server,
            id,
            manifest: Box::new(manifest),
        })
    }

    /// Server models, minus ones Cranium runs directly from the same files.
    pub async fn remote_models(&self) -> Vec<remote::RemoteModel> {
        let direct: std::collections::HashSet<std::path::PathBuf> = self
            .runner
            .store()
            .list()
            .unwrap_or_default()
            .iter()
            .filter(|m| crate::sources::is_imported(m))
            .filter_map(|m| m.primary().canonicalize().ok())
            .collect();
        self.servers()
            .all_models()
            .await
            .into_iter()
            .filter(|r| {
                !r.dir
                    .as_ref()
                    .and_then(|d| d.canonicalize().ok())
                    .is_some_and(|d| direct.contains(&d))
            })
            .collect()
    }

    async fn via_ollama(&self, manifest: Manifest, id: &str) -> anyhow::Result<Target> {
        let live = self.live.read().unwrap().clone();
        // Use the Ollama server even if it isn't enabled as a model source.
        let server = remote::detect(&live)
            .into_iter()
            .chain(live.servers.iter().cloned())
            .find(|s| s.kind == "ollama")
            .ok_or_else(|| anyhow::anyhow!("Ollama isn't installed"))?;
        self.servers().ensure_up(&server).await?;
        Ok(Target::Remote {
            server,
            id: id.to_string(),
            manifest: Box::new(manifest),
        })
    }
}

/// Splits `<think>…</think>` out of streamed content, for servers that don't
/// separate reasoning themselves. Handles tags split across chunks.
#[derive(Default)]
pub struct ThinkSplitter {
    state: State,
    buf: String,
}

#[derive(Default, PartialEq)]
enum State {
    #[default]
    Start,
    Thinking,
    Content,
}

const OPEN: &str = "<think>";
const CLOSE: &str = "</think>";

impl ThinkSplitter {
    /// Returns (content, thinking) to emit for this chunk.
    pub fn push(&mut self, chunk: &str) -> (String, String) {
        if self.state == State::Content {
            return (chunk.to_string(), String::new());
        }
        self.buf.push_str(chunk);
        let (mut content, mut thinking) = (String::new(), String::new());
        loop {
            match self.state {
                State::Start => {
                    let t = self.buf.trim_start();
                    if t.starts_with(OPEN) {
                        self.buf = t[OPEN.len()..].to_string();
                        self.state = State::Thinking;
                    } else if OPEN.starts_with(t) {
                        return (content, thinking); // might still become "<think>"
                    } else {
                        self.state = State::Content;
                        content.push_str(&std::mem::take(&mut self.buf));
                        return (content, thinking);
                    }
                }
                State::Thinking => {
                    if let Some(i) = self.buf.find(CLOSE) {
                        thinking.push_str(&self.buf[..i]);
                        let rest = self.buf[i + CLOSE.len()..].trim_start().to_string();
                        self.buf.clear();
                        self.state = State::Content;
                        content.push_str(&rest);
                        return (content, thinking);
                    }
                    // Keep a tail that could be the start of "</think>".
                    let keep = (1..CLOSE.len())
                        .rev()
                        .find(|&n| self.buf.ends_with(&CLOSE[..n]))
                        .unwrap_or(0);
                    let cut = self.buf.len() - keep;
                    thinking.push_str(&self.buf[..cut]);
                    self.buf.drain(..cut);
                    return (content, thinking);
                }
                State::Content => {
                    content.push_str(&std::mem::take(&mut self.buf));
                    return (content, thinking);
                }
            }
        }
    }

    /// Flush anything held back at end of stream.
    pub fn finish(&mut self) -> (String, String) {
        let rest = std::mem::take(&mut self.buf);
        match self.state {
            State::Thinking => (String::new(), rest),
            _ => (rest, String::new()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(chunks: &[&str]) -> (String, String) {
        let mut s = ThinkSplitter::default();
        let (mut c, mut t) = (String::new(), String::new());
        for ch in chunks {
            let (a, b) = s.push(ch);
            c += &a;
            t += &b;
        }
        let (a, b) = s.finish();
        (c + &a, t + &b)
    }

    #[test]
    fn splits_think_tags() {
        assert_eq!(
            run(&["<thi", "nk>hmm ", "ok</th", "ink>\n\nHello"]),
            ("Hello".into(), "hmm ok".into())
        );
        assert_eq!(run(&["Hello ", "world"]), ("Hello world".into(), "".into()));
        assert_eq!(run(&["<", "b>bold</b>"]), ("<b>bold</b>".into(), "".into()));
        assert_eq!(
            run(&["<think>never closed"]),
            ("".into(), "never closed".into())
        );
    }
}

/// The model's thinking setting, for a chat request that doesn't choose
/// itself (`enable_thinking`, a reasoning effort or budget, `think`).
fn default_thinking(obj: &mut serde_json::Map<String, Value>, on: bool, llama: bool) {
    if !obj.contains_key("messages") && !obj.contains_key("input") {
        return; // raw-prompt completions: no chat template
    }
    let chose = obj
        .get("chat_template_kwargs")
        .is_some_and(|k| k.get("enable_thinking").is_some())
        || ["reasoning_effort", "reasoning_budget", "think", "reasoning"]
            .iter()
            .any(|k| obj.get(*k).is_some_and(|v| !v.is_null()));
    if chose {
        return;
    }
    let kwargs = obj
        .entry("chat_template_kwargs")
        .or_insert_with(|| serde_json::json!({}));
    if !kwargs.is_object() {
        *kwargs = serde_json::json!({});
    }
    kwargs["enable_thinking"] = Value::Bool(on);
    // Templates that ignore `enable_thinking`: llama.cpp also stops the
    // reasoning itself.
    if !on && llama {
        obj.insert("reasoning_budget".into(), 0.into());
    }
}

#[cfg(test)]
mod thinking_tests {
    use serde_json::json;

    fn run(mut v: serde_json::Value, on: bool) -> serde_json::Value {
        super::default_thinking(v.as_object_mut().unwrap(), on, true);
        v
    }

    #[test]
    fn defaults_only_when_unchosen() {
        let v = run(json!({"messages": [], "chat_template_kwargs": {"x": 1}}), false);
        assert_eq!(v["chat_template_kwargs"], json!({"x": 1, "enable_thinking": false}));
        assert_eq!(v["reasoning_budget"], 0);
        let v = run(json!({"messages": []}), true);
        assert_eq!(v["chat_template_kwargs"]["enable_thinking"], true);
        assert!(v.get("reasoning_budget").is_none());
        let asked = json!({"messages": [], "chat_template_kwargs": {"enable_thinking": true}});
        assert_eq!(run(asked.clone(), false), asked);
        let effort = json!({"messages": [], "reasoning_effort": "high"});
        assert_eq!(run(effort.clone(), false), effort);
        let raw = json!({"prompt": "hi"});
        assert_eq!(run(raw.clone(), false), raw);
    }
}
