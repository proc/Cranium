//! Remote access: serve the inference API to the internet, safely.
//!
//! A separate *public listener* serves only inference endpoints (never model
//! management or settings). Every request needs an API key; keys are stored
//! hashed and each one is rate-limited. Reachability, in order of preference:
//!
//! * `tailscale`  – Tailscale Funnel (stable https://<machine>.ts.net URL, no router setup)
//! * `cloudflare` – Cloudflare Tunnel (quick random URL, or your own hostname with a token)
//! * `dyndns`     – classic dynamic DNS (DuckDNS / Cloudflare DNS) + router port
//!                  forward (UPnP when available) + Let's Encrypt HTTPS
//! * `listener`   – just the authenticated listener, for your own reverse proxy

use crate::api::AppState;
use crate::config::Config;
use anyhow::{Context, Result, anyhow, bail};
use axum::Router;
use axum::extract::{Request, State};
use axum::http::StatusCode;
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, BufReader};

// ---------- configuration ----------

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PublicCfg {
    pub enabled: bool,
    /// `tailscale`, `cloudflare`, `dyndns` or `listener`.
    pub mode: String,
    /// Local port of the public listener.
    pub port: u16,
    /// `listener` mode: address to bind (127.0.0.1 behind a local proxy, 0.0.0.0 for LAN).
    pub bind: String,
    /// Tailscale Funnel HTTPS port (443, 8443 or 10000).
    pub tailscale_https_port: u16,
    /// Cloudflare named tunnel token; empty = quick tunnel with a random URL.
    pub cloudflare_tunnel_token: Option<String>,
    /// Public hostname of the named Cloudflare tunnel.
    pub cloudflare_hostname: Option<String>,
    /// `duckdns` or `cloudflare`.
    pub dyndns_provider: String,
    /// e.g. `mybox.duckdns.org`.
    pub dyndns_hostname: String,
    /// DuckDNS token or Cloudflare API token (Zone.DNS edit).
    pub dyndns_token: Option<String>,
    /// Ask the router to forward port 443 here (UPnP).
    pub upnp: bool,
    /// Optional contact for Let's Encrypt expiry notices.
    pub acme_email: Option<String>,
    pub rate_limit_per_min: u32,
    pub max_concurrent_per_key: u32,
    pub keys: Vec<ApiKey>,
    /// Argon2 hash of the web UI password; `None` = web sign-in disabled.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub web_password_hash: Option<String>,
}

impl Default for PublicCfg {
    fn default() -> Self {
        Self {
            enabled: false,
            mode: "tailscale".into(),
            port: 11436,
            bind: "127.0.0.1".into(),
            tailscale_https_port: 8443,
            cloudflare_tunnel_token: None,
            cloudflare_hostname: None,
            dyndns_provider: "duckdns".into(),
            dyndns_hostname: String::new(),
            dyndns_token: None,
            upnp: true,
            acme_email: None,
            rate_limit_per_min: 60,
            max_concurrent_per_key: 4,
            keys: vec![],
            web_password_hash: None,
        }
    }
}

impl PublicCfg {
    /// Settings that require restarting the listener/tunnel when changed
    /// (keys and limits apply live).
    fn transport(&self) -> Value {
        json!([
            self.enabled,
            self.mode,
            self.port,
            self.bind,
            self.tailscale_https_port,
            self.cloudflare_tunnel_token,
            self.cloudflare_hostname,
            self.dyndns_provider,
            self.dyndns_hostname,
            self.dyndns_token,
            self.upnp,
            self.acme_email
        ])
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApiKey {
    pub id: String,
    pub name: String,
    /// First characters of the key, for recognising it.
    pub prefix: String,
    /// SHA-256 of the full key (the key itself is never stored).
    pub hash: String,
    pub created_at: chrono::DateTime<chrono::Utc>,
}

fn hash_key(key: &str) -> String {
    hex::encode(Sha256::digest(key.as_bytes()))
}

/// A new random key `crn_…` and its stored form.
pub fn new_key(name: &str) -> Result<(String, ApiKey)> {
    let mut b = [0u8; 24];
    getrandom::fill(&mut b).map_err(|e| anyhow!("no secure randomness: {e}"))?;
    let key = format!("crn_{}", hex::encode(b));
    let mut idb = [0u8; 6];
    getrandom::fill(&mut idb).map_err(|e| anyhow!("{e}"))?;
    let k = ApiKey {
        id: hex::encode(idb),
        name: name
            .trim()
            .chars()
            .take(60)
            .collect::<String>()
            .trim()
            .to_string(),
        prefix: key[..12].to_string(),
        hash: hash_key(&key),
        created_at: chrono::Utc::now(),
    };
    Ok((key, k))
}

// ---------- the public router ----------

/// Inference-only routes. Management (pull, delete, config, logs, servers,
/// runtimes, ...) is deliberately absent.
pub fn router(state: Arc<AppState>) -> Router {
    use crate::api::{ollama_routes, openai_routes};
    Router::new()
        .route("/", get(|| async { "Cranium API" }))
        .route(
            "/api/version",
            get(|| async { axum::Json(json!({ "version": env!("CARGO_PKG_VERSION") })) }),
        )
        .route("/api/tags", get(crate::api::tags))
        .route("/api/show", post(show_public))
        .merge(ollama_routes())
        .merge(openai_routes())
        // route_layer: only real routes are authenticated and counted;
        // anything else is a plain 404 that never reaches a handler.
        .route_layer(axum::middleware::from_fn_with_state(state.clone(), guard))
        .layer(axum::extract::DefaultBodyLimit::max(32 << 20))
        .with_state(state)
}

/// `/api/show` without local file paths.
async fn show_public(
    s: crate::api::S,
    body: crate::api::Body<crate::api::NameReq>,
) -> crate::api::ApiResult<axum::Json<Value>> {
    let axum::Json(mut v) = crate::api::show(s, body).await?;
    if let Some(c) = v.get_mut("cranium").and_then(Value::as_object_mut) {
        for k in ["files", "mmproj", "source", "plan", "memory_budget"] {
            c.remove(k);
        }
    }
    Ok(axum::Json(v))
}

#[derive(Default)]
pub struct Limiter {
    /// key id → (window start, requests in window, in flight)
    slots: Mutex<HashMap<String, (Instant, u32, u32)>>,
}

struct Permit {
    limiter: Arc<Limiter>,
    id: String,
}

impl Drop for Permit {
    fn drop(&mut self) {
        if let Some(e) = self.limiter.slots.lock().unwrap().get_mut(&self.id) {
            e.2 = e.2.saturating_sub(1);
        }
    }
}

impl Limiter {
    fn take(
        self: &Arc<Self>,
        id: &str,
        per_min: u32,
        max_conc: u32,
    ) -> std::result::Result<Permit, (StatusCode, String, u64)> {
        let mut m = self.slots.lock().unwrap();
        let e = m.entry(id.to_string()).or_insert((Instant::now(), 0, 0));
        if e.0.elapsed() >= Duration::from_secs(60) {
            *e = (Instant::now(), 0, e.2);
        }
        if per_min > 0 && e.1 >= per_min {
            let wait = 60u64.saturating_sub(e.0.elapsed().as_secs()).max(1);
            return Err((
                StatusCode::TOO_MANY_REQUESTS,
                format!("rate limit: {per_min} requests per minute"),
                wait,
            ));
        }
        if max_conc > 0 && e.2 >= max_conc {
            return Err((
                StatusCode::TOO_MANY_REQUESTS,
                format!("too many concurrent requests (max {max_conc})"),
                1,
            ));
        }
        e.1 += 1;
        e.2 += 1;
        Ok(Permit {
            limiter: self.clone(),
            id: id.to_string(),
        })
    }
}

fn deny(code: StatusCode, msg: &str) -> Response {
    let mut r = (
        code,
        axum::Json(json!({ "error": { "message": msg, "type": "authentication_error" } })),
    )
        .into_response();
    if code == StatusCode::UNAUTHORIZED {
        r.headers_mut()
            .insert("www-authenticate", "Bearer".parse().unwrap());
    }
    r
}

/// Authentication + rate limiting for every public request.
async fn guard(State(s): State<Arc<AppState>>, req: Request, next: Next) -> Response {
    if req.uri().path() == "/" {
        return next.run(req).await; // bare health check
    }
    let h = req.headers();
    let presented = h
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| {
            v.strip_prefix("Bearer ")
                .or_else(|| v.strip_prefix("bearer "))
        })
        .or_else(|| h.get("x-api-key").and_then(|v| v.to_str().ok()))
        .map(str::trim)
        .unwrap_or("");
    if presented.is_empty() {
        return deny(
            StatusCode::UNAUTHORIZED,
            "API key required: send `Authorization: Bearer <key>`",
        );
    }
    let (key, per_min, max_conc) = {
        let live = s.live.read().unwrap();
        let p = &live.public;
        let hash = hash_key(presented);
        let k = p.keys.iter().find(|k| k.hash == hash).cloned();
        (k, p.rate_limit_per_min, p.max_concurrent_per_key)
    };
    let Some(key) = key else {
        tracing::warn!("public API: rejected an invalid key");
        return deny(StatusCode::UNAUTHORIZED, "invalid API key");
    };
    let permit = match s.public.limiter.take(&key.id, per_min, max_conc) {
        Ok(p) => p,
        Err((code, msg, retry)) => {
            let mut r = deny(code, &msg);
            r.headers_mut()
                .insert("retry-after", retry.to_string().parse().unwrap());
            return r;
        }
    };
    // Attribute the request to the key in statistics, and hold the
    // concurrency slot until the (possibly streaming) response is done.
    let resp = crate::stats::CLIENT
        .scope(key.name.clone(), next.run(req))
        .await;
    let (parts, body) = resp.into_parts();
    let stream = async_stream::stream! {
        let _permit = permit;
        let mut body = body.into_data_stream();
        use futures::StreamExt;
        while let Some(chunk) = body.next().await {
            yield chunk;
        }
    };
    Response::from_parts(parts, axum::body::Body::from_stream(stream))
}

// ---------- runtime: listener + reachability ----------

#[derive(Debug, Clone, Serialize, Default)]
pub struct Status {
    /// `off`, `starting`, `online`, `action_required` or `error`.
    pub state: String,
    pub mode: String,
    /// The public base URL clients should use.
    pub url: Option<String>,
    pub detail: Option<String>,
    /// A page the user must visit (e.g. to enable Funnel).
    pub action_url: Option<String>,
    pub public_ip: Option<String>,
    pub notes: Vec<String>,
}

struct Running {
    shutdown: Option<tokio::sync::oneshot::Sender<()>>,
    tls_handle: Option<axum_server::Handle<SocketAddr>>,
    children: Vec<tokio::process::Child>,
    /// Stops the children at next launch if Cranium dies without stopping them.
    tracked: Vec<crate::process::Tracked>,
    tasks: Vec<tokio::task::JoinHandle<()>>,
    upnp: Option<(igd_next::aio::Gateway<igd_next::aio::tokio::Tokio>, u16)>,
}

#[derive(Default)]
pub struct PublicService {
    pub limiter: Arc<Limiter>,
    /// Signed-in web UI sessions.
    pub sessions: crate::web::Sessions,
    status: Arc<Mutex<Status>>,
    running: tokio::sync::Mutex<Option<Running>>,
    applied: Mutex<Option<Value>>,
}

impl PublicService {
    pub fn status(&self) -> Status {
        let mut s = self.status.lock().unwrap().clone();
        if s.state.is_empty() {
            s.state = "off".into();
        }
        s
    }

    fn set(&self, f: impl FnOnce(&mut Status)) {
        f(&mut self.status.lock().unwrap());
    }

    /// Start, restart or stop to match the configuration. Key/limit changes
    /// don't restart anything (they're read per request).
    pub async fn apply(&self, state: Arc<AppState>, cfg: &Config) {
        let want = cfg.public.transport();
        if self.applied.lock().unwrap().as_ref() == Some(&want) {
            return;
        }
        self.stop().await;
        *self.applied.lock().unwrap() = Some(want);
        if !cfg.public.enabled {
            *self.status.lock().unwrap() = Status {
                state: "off".into(),
                ..Default::default()
            };
            return;
        }
        let p = cfg.public.clone();
        *self.status.lock().unwrap() = Status {
            state: "starting".into(),
            mode: p.mode.clone(),
            ..Default::default()
        };
        if let Err(e) = self.start(state, &p).await {
            tracing::warn!("remote access failed: {e:#}");
            self.set(|s| {
                s.state = "error".into();
                s.detail = Some(format!("{e:#}"));
            });
            self.stop().await;
        }
    }

    pub async fn stop(&self) {
        if let Some(mut r) = self.running.lock().await.take() {
            if let Some(tx) = r.shutdown.take() {
                let _ = tx.send(());
            }
            if let Some(h) = r.tls_handle.take() {
                h.graceful_shutdown(Some(Duration::from_secs(5)));
            }
            for t in r.tasks.drain(..) {
                t.abort();
            }
            for mut c in r.children.drain(..) {
                let _ = c.start_kill();
                let _ = tokio::time::timeout(Duration::from_secs(5), c.wait()).await;
            }
            r.tracked.clear();
            if let Some((gw, port)) = r.upnp.take() {
                let _ = gw
                    .remove_port(igd_next::PortMappingProtocol::TCP, port)
                    .await;
            }
        }
        *self.applied.lock().unwrap() = None;
    }

    async fn start(&self, state: Arc<AppState>, p: &PublicCfg) -> Result<()> {
        let mut run = Running {
            shutdown: None,
            tls_handle: None,
            children: vec![],
            tracked: vec![],
            tasks: vec![],
            upnp: None,
        };
        let app = crate::web::router(state.clone());

        if p.mode == "dyndns" {
            self.start_dyndns(app, p, &mut run).await?;
        } else {
            // Plain HTTP on loopback (tunnels terminate TLS) or the chosen bind address.
            let bind = if p.mode == "listener" {
                p.bind.clone()
            } else {
                "127.0.0.1".into()
            };
            let addr: SocketAddr = format!("{bind}:{}", p.port)
                .parse()
                .context("invalid bind address")?;
            let listener = tokio::net::TcpListener::bind(addr)
                .await
                .with_context(|| format!("can't listen on {addr}"))?;
            let (tx, rx) = tokio::sync::oneshot::channel::<()>();
            run.shutdown = Some(tx);
            run.tasks.push(tokio::spawn(async move {
                let _ = axum::serve(listener, app)
                    .with_graceful_shutdown(async {
                        let _ = rx.await;
                    })
                    .await;
            }));
            tracing::info!("public API listener on http://{addr}");
            match p.mode.as_str() {
                "tailscale" => self.start_tailscale(p, &mut run).await?,
                "cloudflare" => self.start_cloudflare(p, &mut run).await?,
                "listener" => {
                    let url = format!(
                        "http://{}:{}",
                        if bind == "0.0.0.0" {
                            "<this-machine>".into()
                        } else {
                            bind.clone()
                        },
                        p.port
                    );
                    self.set(|s| {
                        s.state = "online".into();
                        s.url = Some(url);
                        s.notes.push("Plain HTTP: put an HTTPS reverse proxy in front before exposing it to the internet.".into());
                    });
                }
                m => bail!("unknown remote access mode '{m}'"),
            }
        }
        *self.running.lock().await = Some(run);
        Ok(())
    }

    // ----- Tailscale Funnel -----

    async fn start_tailscale(&self, p: &PublicCfg, run: &mut Running) -> Result<()> {
        let bin = crate::config::which("tailscale")
            .context("Tailscale isn't installed (https://tailscale.com/download)")?;
        let st = crate::process::tokio_command(&bin)
            .args(["status", "--json"])
            .output()
            .await?;
        let v: Value =
            serde_json::from_slice(&st.stdout).context("Tailscale isn't running or logged in")?;
        if v["BackendState"] != "Running" {
            bail!(
                "Tailscale is {} — log in and connect first",
                v["BackendState"].as_str().unwrap_or("not running")
            );
        }
        let host = v["Self"]["DNSName"]
            .as_str()
            .unwrap_or_default()
            .trim_end_matches('.')
            .to_string();
        if host.is_empty() {
            bail!("Tailscale MagicDNS is off; enable it in the Tailscale admin console");
        }
        let port = p.tailscale_https_port;
        if ![443, 8443, 10000].contains(&port) {
            bail!("Funnel only supports HTTPS ports 443, 8443 and 10000");
        }
        // Foreground mode: Funnel stops (and cleans up) when this process ends,
        // and other Funnel routes the user has are left alone.
        let mut child = crate::process::tokio_command(&bin)
            .args([
                "funnel",
                &format!("--https={port}"),
                &format!("http://127.0.0.1:{}", p.port),
            ])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .context("starting tailscale funnel")?;
        let url = if port == 443 {
            format!("https://{host}")
        } else {
            format!("https://{host}:{port}")
        };
        self.watch_output(&mut child, run, None);
        run.tracked.extend(crate::process::track(child.id()));
        run.children.push(child);
        // Give it a moment to fail fast (e.g. Funnel not allowed for this node).
        tokio::time::sleep(Duration::from_secs(3)).await;
        let exited = run
            .children
            .last_mut()
            .and_then(|c| c.try_wait().ok().flatten())
            .is_some();
        let needs_action = self.status().action_url.is_some();
        self.set(|s| {
            s.url = Some(url);
            if needs_action {
                s.state = "action_required".into();
                s.detail = Some("Tailscale needs you to allow Funnel for this device.".into());
            } else if exited {
                s.state = "error".into();
                s.detail
                    .get_or_insert_with(|| "tailscale funnel exited".into());
            } else {
                s.state = "online".into();
            }
        });
        Ok(())
    }

    // ----- Cloudflare Tunnel -----

    async fn start_cloudflare(&self, p: &PublicCfg, run: &mut Running) -> Result<()> {
        let bin = crate::config::which("cloudflared")
            .context("cloudflared isn't installed (`brew install cloudflared`, or see developers.cloudflare.com)")?;
        let named = p
            .cloudflare_tunnel_token
            .as_deref()
            .filter(|t| !t.is_empty());
        let mut cmd = crate::process::tokio_command(&bin);
        cmd.args(["tunnel", "--no-autoupdate"]);
        match named {
            Some(token) => {
                cmd.args(["run", "--token", token]);
            }
            None => {
                cmd.args(["--url", &format!("http://127.0.0.1:{}", p.port)]);
            }
        }
        let mut child = cmd
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .context("starting cloudflared")?;
        let (tx, rx) = tokio::sync::oneshot::channel::<String>();
        self.watch_output(
            &mut child,
            run,
            if named.is_none() { Some(tx) } else { None },
        );
        run.tracked.extend(crate::process::track(child.id()));
        run.children.push(child);
        if let Some(host) = named.and(p.cloudflare_hostname.clone()) {
            self.set(|s| {
                s.state = "online".into();
                s.url = Some(format!("https://{}", host.trim_start_matches("https://")));
                s.notes.push(format!(
                    "In the Cloudflare dashboard, route this tunnel to http://127.0.0.1:{}",
                    p.port
                ));
            });
            return Ok(());
        }
        match tokio::time::timeout(Duration::from_secs(30), rx).await {
            Ok(Ok(url)) => {
                self.set(|s| {
                    s.state = "online".into();
                    s.url = Some(url);
                    s.notes.push("Quick tunnels get a new random URL each time. Add a tunnel token for a fixed hostname.".into());
                });
                Ok(())
            }
            _ => bail!(
                "cloudflared didn't report a URL: {}",
                self.status().detail.unwrap_or_default()
            ),
        }
    }

    /// Stream a child's output into the status (errors, login links, URLs).
    fn watch_output(
        &self,
        child: &mut tokio::process::Child,
        run: &mut Running,
        url_tx: Option<tokio::sync::oneshot::Sender<String>>,
    ) {
        let status = self.status.clone();
        let url_tx = Arc::new(Mutex::new(url_tx));
        for pipe in [
            child
                .stdout
                .take()
                .map(|p| Box::new(p) as Box<dyn tokio::io::AsyncRead + Unpin + Send>),
            child
                .stderr
                .take()
                .map(|p| Box::new(p) as Box<dyn tokio::io::AsyncRead + Unpin + Send>),
        ]
        .into_iter()
        .flatten()
        {
            let status = status.clone();
            let url_tx = url_tx.clone();
            run.tasks.push(tokio::spawn(async move {
                let mut lines = BufReader::new(pipe).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    tracing::debug!("remote access: {line}");
                    if let Some(u) = find_url(&line, ".trycloudflare.com")
                        && let Some(tx) = url_tx.lock().unwrap().take()
                    {
                        let _ = tx.send(u);
                    }
                    let lower = line.to_lowercase();
                    let mut s = status.lock().unwrap();
                    if let Some(u) = find_url(&line, "login.tailscale.com") {
                        s.action_url = Some(u);
                        s.state = "action_required".into();
                    } else if lower.contains("listener already exists") {
                        s.detail = Some(
                            "That Funnel port is already in use by another `tailscale funnel` or `tailscale serve` \
                             (often one left running by an earlier Cranium). Stop it, or pick a different HTTPS port."
                                .into(),
                        );
                    } else if lower.contains("error")
                        || lower.contains("not enabled")
                        || lower.contains("failed")
                    {
                        s.detail = Some(line.trim().chars().take(300).collect());
                    }
                }
            }));
        }
    }

    // ----- dynamic DNS + HTTPS -----

    async fn start_dyndns(&self, app: Router, p: &PublicCfg, run: &mut Running) -> Result<()> {
        let host = p
            .dyndns_hostname
            .trim()
            .trim_start_matches("https://")
            .trim_end_matches('/')
            .to_string();
        if host.is_empty() || !host.contains('.') {
            bail!("set a hostname, e.g. mybox.duckdns.org");
        }
        let token = p
            .dyndns_token
            .clone()
            .filter(|t| !t.is_empty())
            .context("set your DNS provider token")?;
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(15))
            .build()?;

        // 1. Router: forward external 443 → our port (best effort).
        let local_ip = local_ip().context("can't determine this machine's LAN address")?;
        if p.upnp {
            match upnp_forward(local_ip, p.port).await {
                Ok((gw, wan_ip)) => {
                    if is_cgnat_or_private(&wan_ip) {
                        self.set(|s| s.notes.push(format!(
                            "Your router's internet address ({wan_ip}) isn't public — you're behind carrier-grade NAT, so incoming connections can't reach you. Use Tailscale or Cloudflare instead."
                        )));
                    }
                    self.set(|s| s.notes.push("Router port 443 forwarded automatically (UPnP).".into()));
                    run.upnp = Some((gw, 443));
                }
                Err(e) => self.set(|s| s.notes.push(format!(
                    "Couldn't set up port forwarding automatically ({e}). In your router, forward TCP port 443 to {local_ip}:{}.",
                    p.port
                ))),
            }
        } else {
            self.set(|s| {
                s.notes.push(format!(
                    "Forward TCP port 443 on your router to {local_ip}:{}.",
                    p.port
                ))
            });
        }

        // 2. DNS: point the hostname at our public IP now, then keep it updated.
        let ip = public_ip(&http).await?;
        update_dns(&http, &p.dyndns_provider, &host, &token, &ip).await?;
        self.set(|s| s.public_ip = Some(ip.clone()));
        let (provider, host2, status) =
            (p.dyndns_provider.clone(), host.clone(), self.status.clone());
        run.tasks.push(tokio::spawn(async move {
            let mut last = ip;
            loop {
                tokio::time::sleep(Duration::from_secs(300)).await;
                match public_ip(&http).await {
                    Ok(ip) if ip != last => {
                        match update_dns(&http, &provider, &host2, &token, &ip).await {
                            Ok(()) => {
                                tracing::info!("dynamic DNS: {host2} → {ip}");
                                status.lock().unwrap().public_ip = Some(ip.clone());
                                last = ip;
                            }
                            Err(e) => {
                                status.lock().unwrap().detail =
                                    Some(format!("DNS update failed: {e:#}"))
                            }
                        }
                    }
                    Ok(_) => {}
                    Err(e) => tracing::warn!("dynamic DNS: can't get public IP: {e:#}"),
                }
            }
        }));

        // 3. HTTPS with a Let's Encrypt certificate (TLS-ALPN-01 on the same port).
        let mut acme = rustls_acme::AcmeConfig::new([host.clone()])
            .contact(
                p.acme_email
                    .iter()
                    .filter(|e| !e.is_empty())
                    .map(|e| format!("mailto:{e}")),
            )
            .cache(rustls_acme::caches::DirCache::new(
                crate::config::home().join("acme"),
            ))
            .directory_lets_encrypt(true)
            .state();
        let acceptor = acme.axum_acceptor(acme.default_rustls_config());
        let status = self.status.clone();
        run.tasks.push(tokio::spawn(async move {
            use futures::StreamExt;
            while let Some(ev) = acme.next().await {
                match ev {
                    Ok(ok) => tracing::info!("certificate: {ok:?}"),
                    Err(e) => {
                        tracing::warn!("certificate error: {e:?}");
                        status.lock().unwrap().detail = Some(format!(
                            "Certificate not issued yet: {e}. Check that port 443 reaches this machine."
                        ));
                    }
                }
            }
        }));
        let handle = axum_server::Handle::new();
        let addr: SocketAddr = format!("0.0.0.0:{}", p.port).parse()?;
        let server = axum_server::bind(addr)
            .acceptor(acceptor)
            .handle(handle.clone());
        run.tasks.push(tokio::spawn(async move {
            if let Err(e) = server.serve(app.into_make_service()).await {
                tracing::warn!("public HTTPS listener stopped: {e}");
            }
        }));
        run.tls_handle = Some(handle);
        self.set(|s| {
            s.state = "online".into();
            s.url = Some(format!("https://{host}"));
        });
        Ok(())
    }
}

fn find_url(line: &str, needle: &str) -> Option<String> {
    let start = line.find("https://")?;
    let url: String = line[start..]
        .chars()
        .take_while(|c| !c.is_whitespace() && *c != '|' && *c != '"')
        .collect();
    url.contains(needle).then_some(url)
}

async fn public_ip(http: &reqwest::Client) -> Result<String> {
    for url in [
        "https://api.ipify.org",
        "https://ifconfig.me/ip",
        "https://icanhazip.com",
    ] {
        if let Ok(r) = http.get(url).send().await
            && let Ok(t) = r.text().await
        {
            let ip = t.trim().to_string();
            if ip.parse::<std::net::IpAddr>().is_ok() {
                return Ok(ip);
            }
        }
    }
    bail!("couldn't determine your public IP address")
}

async fn update_dns(
    http: &reqwest::Client,
    provider: &str,
    host: &str,
    token: &str,
    ip: &str,
) -> Result<()> {
    match provider {
        "duckdns" => {
            let sub = host
                .strip_suffix(".duckdns.org")
                .context("DuckDNS hostnames end in .duckdns.org")?;
            let r = http
                .get("https://www.duckdns.org/update")
                .query(&[("domains", sub), ("token", token), ("ip", ip)])
                .send()
                .await?
                .text()
                .await?;
            if r.trim() != "OK" {
                bail!("DuckDNS rejected the update (check the subdomain and token)");
            }
            Ok(())
        }
        "cloudflare" => {
            let api = "https://api.cloudflare.com/client/v4";
            // Find the zone: try mybox.example.com, then example.com, ...
            let labels: Vec<&str> = host.split('.').collect();
            let mut zone_id = None;
            for i in 0..labels.len().saturating_sub(1) {
                let name = labels[i..].join(".");
                let v: Value = http
                    .get(format!("{api}/zones"))
                    .query(&[("name", &name)])
                    .bearer_auth(token)
                    .send()
                    .await?
                    .json()
                    .await?;
                if let Some(id) = v["result"].get(0).and_then(|z| z["id"].as_str()) {
                    zone_id = Some(id.to_string());
                    break;
                }
                if v["success"] == false && i == 0 {
                    bail!("Cloudflare rejected the token: {}", v["errors"]);
                }
            }
            let zone = zone_id.with_context(|| format!("no Cloudflare zone found for {host}"))?;
            let kind = if ip.contains(':') { "AAAA" } else { "A" };
            let v: Value = http
                .get(format!("{api}/zones/{zone}/dns_records"))
                .query(&[("type", kind), ("name", host)])
                .bearer_auth(token)
                .send()
                .await?
                .json()
                .await?;
            // Not proxied: Let's Encrypt must reach this machine directly.
            let record =
                json!({ "type": kind, "name": host, "content": ip, "ttl": 120, "proxied": false });
            let resp: Value = match v["result"].get(0).and_then(|r| r["id"].as_str()) {
                Some(id) => {
                    http.put(format!("{api}/zones/{zone}/dns_records/{id}"))
                        .bearer_auth(token)
                        .json(&record)
                        .send()
                        .await?
                        .json()
                        .await?
                }
                None => {
                    http.post(format!("{api}/zones/{zone}/dns_records"))
                        .bearer_auth(token)
                        .json(&record)
                        .send()
                        .await?
                        .json()
                        .await?
                }
            };
            if resp["success"] != true {
                bail!("Cloudflare DNS update failed: {}", resp["errors"]);
            }
            Ok(())
        }
        other => bail!("unknown DNS provider '{other}'"),
    }
}

/// This machine's LAN address (the one used to reach the internet).
fn local_ip() -> Option<std::net::IpAddr> {
    let s = std::net::UdpSocket::bind("0.0.0.0:0").ok()?;
    s.connect("8.8.8.8:80").ok()?; // no packets are sent for UDP connect
    s.local_addr().ok().map(|a| a.ip())
}

async fn upnp_forward(
    local: std::net::IpAddr,
    port: u16,
) -> Result<(igd_next::aio::Gateway<igd_next::aio::tokio::Tokio>, String)> {
    let gw = igd_next::aio::tokio::search_gateway({
        let mut o = igd_next::SearchOptions::default();
        o.timeout = Some(Duration::from_secs(3));
        o
    })
    .await
    .map_err(|e| anyhow!("no UPnP router found ({e})"))?;
    let wan = gw
        .get_external_ip()
        .await
        .map_err(|e| anyhow!("{e}"))?
        .to_string();
    gw.add_port(
        igd_next::PortMappingProtocol::TCP,
        443,
        SocketAddr::new(local, port),
        0,
        "Cranium API",
    )
    .await
    .map_err(|e| anyhow!("router refused the mapping ({e})"))?;
    Ok((gw, wan))
}

fn is_cgnat_or_private(ip: &str) -> bool {
    match ip.parse::<std::net::IpAddr>() {
        Ok(std::net::IpAddr::V4(v4)) => {
            let o = v4.octets();
            v4.is_private() || v4.is_loopback() || (o[0] == 100 && (64..128).contains(&o[1]))
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_and_limits() {
        let (key, k) = new_key("laptop").unwrap();
        assert!(key.starts_with("crn_") && key.len() == 52);
        assert_eq!(k.hash, hash_key(&key));
        assert!(key.starts_with(&k.prefix));
        let l = Arc::new(Limiter::default());
        let a = l.take("k", 2, 1).unwrap();
        assert!(l.take("k", 2, 1).is_err(), "concurrency cap");
        drop(a);
        let _b = l.take("k", 2, 5).unwrap();
        assert_eq!(
            l.take("k", 2, 5).err().map(|e| e.0),
            Some(StatusCode::TOO_MANY_REQUESTS)
        );
    }

    /// Building the ACME TLS config must not panic (e.g. ambiguous rustls crypto provider).
    #[tokio::test]
    async fn acme_config_builds() {
        let dir = std::env::temp_dir().join(format!("cranium-acme-{}", std::process::id()));
        let acme = rustls_acme::AcmeConfig::new(["example.invalid"])
            .cache(rustls_acme::caches::DirCache::new(dir.clone()))
            .directory_lets_encrypt(false)
            .state();
        let _acceptor = acme.axum_acceptor(acme.default_rustls_config());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn helpers() {
        assert!(is_cgnat_or_private("100.72.1.2"));
        assert!(is_cgnat_or_private("192.168.1.1"));
        assert!(!is_cgnat_or_private("81.2.69.160"));
        assert_eq!(
            find_url(
                "INF |  https://quiet-river-1234.trycloudflare.com  |",
                ".trycloudflare.com"
            )
            .as_deref(),
            Some("https://quiet-river-1234.trycloudflare.com")
        );
    }
}
