//! Command-line client.

use anyhow::{Context, Result, anyhow, bail};
use cranium::config::{self, Config};
use cranium::hf::{Hub, Progress};
use cranium::store::{self, ModelParams, Store};
use futures::StreamExt;
use indicatif::{MultiProgress, ProgressBar, ProgressStyle};
use serde_json::{Map, Value, json};
use std::collections::HashMap;
use std::io::{IsTerminal, Read, Write};
use std::path::PathBuf;
use std::time::Duration;

// ---------- formatting ----------

pub fn human_size(b: u64) -> String {
    let units = ["B", "KB", "MB", "GB", "TB"];
    let mut v = b as f64;
    let mut i = 0;
    // Binary units, matching how the OS and GPU tools report memory.
    while v >= 1024.0 && i < units.len() - 1 {
        v /= 1024.0;
        i += 1;
    }
    if i == 0 {
        format!("{b} B")
    } else {
        format!("{v:.1} {}", units[i])
    }
}

fn ago(t: chrono::DateTime<chrono::Utc>) -> String {
    let s = (chrono::Utc::now() - t).num_seconds().max(0);
    match s {
        0..60 => "just now".into(),
        60..3600 => format!("{} minutes ago", s / 60),
        3600..86400 => format!("{} hours ago", s / 3600),
        _ => format!("{} days ago", s / 86400),
    }
}

fn table(rows: Vec<Vec<String>>) {
    let n = rows.iter().map(Vec::len).max().unwrap_or(0);
    let widths: Vec<usize> = (0..n)
        .map(|c| {
            rows.iter()
                .filter_map(|r| r.get(c))
                .map(|s| s.chars().count())
                .max()
                .unwrap_or(0)
        })
        .collect();
    for r in rows {
        let line: Vec<String> = r
            .iter()
            .enumerate()
            .map(|(i, s)| format!("{s:<w$}", w = widths[i]))
            .collect();
        println!("{}", line.join("   ").trim_end());
    }
}

struct Style {
    tty: bool,
}
impl Style {
    fn dim(&self, s: &str) -> String {
        if self.tty {
            format!("\x1b[2m{s}\x1b[0m")
        } else {
            s.to_string()
        }
    }
    fn bold(&self, s: &str) -> String {
        if self.tty {
            format!("\x1b[1m{s}\x1b[0m")
        } else {
            s.to_string()
        }
    }
}

// ---------- daemon client ----------

struct Client {
    base: String,
    http: reqwest::Client,
}

impl Client {
    fn new(cfg: &Config) -> Self {
        Self {
            base: cfg.base_url(),
            http: reqwest::Client::new(),
        }
    }

    async fn alive(&self) -> bool {
        self.http
            .get(format!("{}/api/version", self.base))
            .timeout(Duration::from_secs(1))
            .send()
            .await
            .is_ok_and(|r| r.status().is_success())
    }

    /// Make sure a daemon is running, starting one in the background if needed.
    async fn ensure(&self) -> Result<()> {
        if self.alive().await {
            return Ok(());
        }
        let exe = std::env::current_exe()?;
        let log_dir = config::home().join("logs");
        std::fs::create_dir_all(&log_dir)?;
        let log = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(log_dir.join("server.log"))?;
        // Its own process group (survives Ctrl-C here) and no console window.
        cranium::process::detached(exe)
            .arg("serve")
            .stdin(std::process::Stdio::null())
            .stdout(log.try_clone()?)
            .stderr(log)
            .spawn()
            .context("starting cranium daemon")?;
        for _ in 0..100 {
            tokio::time::sleep(Duration::from_millis(100)).await;
            if self.alive().await {
                return Ok(());
            }
        }
        bail!(
            "cranium daemon did not start; see {}",
            log_dir.join("server.log").display()
        )
    }

    async fn get(&self, path: &str) -> Result<Value> {
        let r = self.http.get(format!("{}{path}", self.base)).send().await?;
        Self::check(r).await?.json().await.map_err(Into::into)
    }

    async fn post(&self, path: &str, body: &Value) -> Result<reqwest::Response> {
        let r = self
            .http
            .post(format!("{}{path}", self.base))
            .json(body)
            .send()
            .await?;
        Self::check(r).await
    }

    async fn check(r: reqwest::Response) -> Result<reqwest::Response> {
        if r.status().is_success() {
            return Ok(r);
        }
        let text = r.text().await.unwrap_or_default();
        let msg = serde_json::from_str::<Value>(&text)
            .ok()
            .and_then(|v| v["error"].as_str().map(str::to_string))
            .unwrap_or(text);
        Err(anyhow!(msg))
    }
}

/// Iterate NDJSON lines from a streaming response.
fn ndjson(resp: reqwest::Response) -> impl futures::Stream<Item = Result<Value>> {
    async_stream::try_stream! {
        let mut buf = Vec::new();
        let mut body = resp.bytes_stream();
        while let Some(chunk) = body.next().await {
            buf.extend_from_slice(&chunk?);
            while let Some(pos) = buf.iter().position(|&b| b == b'\n') {
                let line: Vec<u8> = buf.drain(..=pos).collect();
                if line.iter().all(u8::is_ascii_whitespace) { continue; }
                let v: Value = serde_json::from_slice(&line)?;
                if let Some(e) = v.get("error").and_then(Value::as_str) {
                    Err(anyhow!(e.to_string()))?;
                }
                yield v;
            }
        }
    }
}

// ---------- pull / search ----------

pub async fn pull(cfg: &Config, model: &str, list: bool) -> Result<()> {
    let hub = Hub::new(cfg)?;
    if list {
        let name = store::normalize(model);
        let repo = store::strip_tag(&name);
        let (variants, proj) = hub.variants(repo, "main").await?;
        let mut rows = vec![vec!["TAG".into(), "SIZE".into(), "FILES".into()]];
        for v in variants {
            rows.push(vec![
                format!("{repo}:{}", v.tag),
                human_size(v.size),
                v.files.join(", "),
            ]);
        }
        table(rows);
        if !proj.is_empty() {
            println!(
                "\nvision projector available ({}); it is downloaded automatically",
                proj[0].files[0]
            );
        }
        return Ok(());
    }
    let store = Store::open()?;
    let m = pull_with_progress(&hub, &store, model).await?;
    println!("pulled {} ({})", m.name, human_size(m.size));
    Ok(())
}

async fn pull_with_progress(hub: &Hub, store: &Store, model: &str) -> Result<store::Manifest> {
    let mp = MultiProgress::new();
    let style = ProgressStyle::with_template(
        "{msg} {bar:30.cyan/blue} {bytes:>9}/{total_bytes:<9} {bytes_per_sec:>11} {eta:>4}",
    )
    .unwrap()
    .progress_chars("█▉▊▋▌▍▎▏ ");
    let mut bars: HashMap<String, ProgressBar> = HashMap::new();
    let status = mp.add(ProgressBar::new_spinner());
    status.enable_steady_tick(Duration::from_millis(100));
    let res = hub
        .pull(store, model, |p| match p {
            Progress::Status { status: s } => status.set_message(s),
            Progress::Download {
                status: s,
                digest,
                total,
                completed,
            } => {
                let bar = bars.entry(digest).or_insert_with(|| {
                    let b = mp.insert_before(&status, ProgressBar::new(total));
                    b.set_style(style.clone());
                    b.set_message(s);
                    b
                });
                bar.set_position(completed);
                if completed >= total {
                    bar.finish();
                }
            }
        })
        .await;
    status.finish_and_clear();
    res
}

pub async fn search(cfg: &Config, query: &str, limit: usize) -> Result<()> {
    let hits = Hub::new(cfg)?.search(query, limit).await?;
    if hits.is_empty() {
        println!("no GGUF models found for '{query}'");
        return Ok(());
    }
    let mut rows = vec![vec!["MODEL".into(), "DOWNLOADS".into(), "LIKES".into()]];
    for h in hits {
        rows.push(vec![h.id, h.downloads.to_string(), h.likes.to_string()]);
    }
    table(rows);
    println!("\nlist quantisations with `cranium pull --list <model>`");
    Ok(())
}

// ---------- local management ----------

pub fn list(cfg: &Config) -> Result<()> {
    let store = Store::open()?;
    if let Err(e) = cranium::sources::sync(&store, cfg) {
        tracing::warn!("import scan failed: {e:#}");
    }
    let models = store.list()?;
    let mut rows = vec![vec![
        "NAME".into(),
        "ID".into(),
        "SIZE".into(),
        "PARAMS".into(),
        "QUANT".into(),
        "CTX".into(),
        "MODIFIED".into(),
    ]];
    for m in models {
        let mut name = m.name.clone();
        if m.details.vision {
            name.push_str(" 👁");
        }
        if m.details.embedding {
            name.push_str(" (embed)");
        }
        rows.push(vec![
            name,
            m.short_digest().to_string(),
            human_size(m.size),
            m.details.parameter_size.clone().unwrap_or("-".into()),
            m.details.quantization.clone().unwrap_or("-".into()),
            m.details
                .context_length
                .map_or("-".into(), |c| format!("{}k", c / 1024)),
            ago(m.created_at),
        ]);
    }
    table(rows);
    Ok(())
}

pub async fn ps(cfg: &Config) -> Result<()> {
    let c = Client::new(cfg);
    let mut rows = vec![vec![
        "NAME".into(),
        "SIZE".into(),
        "CONTEXT".into(),
        "ACTIVE".into(),
        "PID".into(),
        "UNTIL".into(),
    ]];
    if c.alive().await {
        let v = c.get("/api/ps").await?;
        for m in v["models"].as_array().cloned().unwrap_or_default() {
            let until = match m["expires_in_secs"].as_i64() {
                None => "forever".into(),
                Some(s) if m["active_requests"].as_u64().unwrap_or(0) > 0 => {
                    format!("busy (then {})", fmt_secs(s))
                }
                Some(s) => format!("{} from now", fmt_secs(s)),
            };
            let mut name = m["name"].as_str().unwrap_or("").to_string();
            if m["embedding"].as_bool() == Some(true) {
                name.push_str(" (embed)");
            }
            rows.push(vec![
                name,
                human_size(m["size"].as_u64().unwrap_or(0)),
                format!("{} × {}", m["context_length"], m["parallel"]),
                m["active_requests"].to_string(),
                m["pid"].to_string(),
                until,
            ]);
        }
    }
    table(rows);
    Ok(())
}

fn fmt_secs(s: i64) -> String {
    if s >= 3600 {
        format!("{}h{}m", s / 3600, (s % 3600) / 60)
    } else if s >= 60 {
        format!("{}m{}s", s / 60, s % 60)
    } else {
        format!("{s}s")
    }
}

pub fn show(model: &str, template: bool, metadata: bool, as_json: bool) -> Result<()> {
    let store = Store::open()?;
    let m = store.resolve(model)?;
    let info = m.gguf()?;
    if template {
        println!("{}", info.chat_template().unwrap_or("(no chat template)"));
        return Ok(());
    }
    if as_json || metadata {
        let v = if metadata {
            info.summary_json()
        } else {
            serde_json::to_value(&m)?
        };
        println!("{}", serde_json::to_string_pretty(&v)?);
        return Ok(());
    }
    let caps = cranium::api::capabilities(&m, info.chat_template());
    let d = &m.details;
    let row = |k: &str, v: String| println!("    {k:<18}{v}");
    println!("  Model");
    row("name", m.name.clone());
    row("architecture", d.architecture.clone().unwrap_or("-".into()));
    if let Some(p) = &d.parameter_size {
        row("parameters", p.clone());
    }
    row("quantization", d.quantization.clone().unwrap_or("-".into()));
    if let Some(c) = d.context_length {
        row("context length", c.to_string());
    }
    if let Some(e) = info.arch_key("embedding_length") {
        row("embedding length", e.to_string());
    }
    if let Some(n) = info.arch_key("block_count") {
        row("layers", n.to_string());
    }
    if let Some(e) = info.arch_key("expert_count") {
        row(
            "experts",
            format!(
                "{} ({} active)",
                e,
                info.arch_key("expert_used_count")
                    .cloned()
                    .unwrap_or(json!("?"))
            ),
        );
    }
    row("size", human_size(m.size));
    row("source", m.source.clone());
    println!("\n  Capabilities");
    for c in caps {
        println!("    {c}");
    }
    if m.params.system.is_some()
        || !m.params.options.is_empty()
        || m.params.num_ctx.is_some()
        || !m.params.extra_args.is_empty()
    {
        println!("\n  Parameters");
        if let Some(c) = m.params.num_ctx {
            row("num_ctx", c.to_string());
        }
        for (k, v) in &m.params.options {
            row(k, v.to_string());
        }
        if !m.params.extra_args.is_empty() {
            row("llama-server args", m.params.extra_args.join(" "));
        }
        if let Some(s) = &m.params.system {
            println!("\n  System\n    {}", s.replace('\n', "\n    "));
        }
    }
    if let Some(l) = info.get_str("general.license") {
        println!("\n  License\n    {l}");
    }
    Ok(())
}

pub async fn rm(cfg: &Config, models: &[String]) -> Result<()> {
    let store = Store::open()?;
    let c = Client::new(cfg);
    let daemon = c.alive().await;
    for name in models {
        let m = store.resolve(name)?;
        if daemon {
            let _ = c.post("/api/unload", &json!({ "model": m.name })).await;
        }
        if cranium::sources::is_imported(&m) {
            store.forget(&m.name)?;
            cranium::sources::hide(&m.name)?;
            println!(
                "hid '{}' (its files belong to {} and were left alone)",
                m.name,
                m.source.split(':').next().unwrap_or("another app")
            );
        } else {
            store.remove(&m.name)?;
            println!("deleted '{}'", m.name);
        }
    }
    Ok(())
}

pub fn cp(src: &str, dst: &str) -> Result<()> {
    let m = Store::open()?.copy(src, dst)?;
    println!("copied '{src}' to '{}'", m.name);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn create(
    name: &str,
    file: Option<PathBuf>,
    from: Option<String>,
    mmproj: Option<PathBuf>,
    system: Option<String>,
    ctx: Option<u32>,
    params: Vec<String>,
    args: Vec<String>,
) -> Result<()> {
    let store = Store::open()?;
    let mut options = Map::new();
    for p in params {
        let (k, v) = p
            .split_once('=')
            .ok_or_else(|| anyhow!("--param expects key=value, got '{p}'"))?;
        let val = serde_json::from_str(v).unwrap_or_else(|_| json!(v));
        let val = if k == "stop" && val.is_string() {
            json!([val])
        } else {
            val
        };
        options.insert(k.to_string(), val);
    }
    let m = match (file, from) {
        (Some(f), None) => store.import(
            name,
            &f,
            mmproj.as_deref(),
            ModelParams {
                num_ctx: ctx,
                system,
                options,
                extra_args: args,
                thinking: None,
                load: Default::default(),
            },
        )?,
        (None, Some(base)) => {
            let mut m = store.resolve(&base)?;
            m.derive(name);
            if system.is_some() {
                m.params.system = system;
            }
            if ctx.is_some() {
                m.params.num_ctx = ctx;
            }
            if let Some(mm) = mmproj {
                m.mmproj = Some(mm.canonicalize()?);
                m.details.vision = true;
            }
            m.params.options.extend(options);
            if !args.is_empty() {
                m.params.extra_args = args;
            }
            store.save(&m)?;
            m
        }
        _ => bail!("pass either --file <path.gguf> or --from <model>"),
    };
    println!("created '{}'", m.name);
    Ok(())
}

pub async fn stop(cfg: &Config, model: &str) -> Result<()> {
    let c = Client::new(cfg);
    if !c.alive().await {
        bail!("cranium daemon is not running");
    }
    let v: Value = c
        .post("/api/unload", &json!({ "model": model }))
        .await?
        .json()
        .await?;
    if v["unloaded"].as_bool() == Some(true) {
        println!("stopped '{model}'");
    } else {
        println!("'{model}' was not loaded");
    }
    Ok(())
}

pub async fn logs(cfg: &Config, model: &str, lines: usize) -> Result<()> {
    let c = Client::new(cfg);
    let out: Vec<String> = if c.alive().await {
        let name = urlencode(model);
        let v = c
            .get(&format!("/api/logs?model={name}&lines={lines}"))
            .await?;
        serde_json::from_value(v["lines"].clone())?
    } else {
        let m = Store::open()?.resolve(model)?;
        let p = config::home()
            .join("logs")
            .join(format!("{}.log", m.name.replace(['/', ':'], "_")));
        let s =
            std::fs::read_to_string(&p).with_context(|| format!("no logs at {}", p.display()))?;
        let all: Vec<String> = s.lines().map(str::to_string).collect();
        all[all.len().saturating_sub(lines)..].to_vec()
    };
    for l in out {
        println!("{l}");
    }
    Ok(())
}

fn urlencode(s: &str) -> String {
    s.bytes()
        .map(|b| {
            if b.is_ascii_alphanumeric() || b"-_.~".contains(&b) {
                (b as char).to_string()
            } else {
                format!("%{b:02X}")
            }
        })
        .collect()
}

// ---------- interactive chat ----------

pub struct RunArgs {
    pub model: String,
    pub prompt: String,
    pub think: Option<String>,
    pub hide_thinking: bool,
    pub verbose: bool,
    pub system: Option<String>,
    pub images: Vec<PathBuf>,
    pub ctx: Option<u32>,
    pub keep_alive: Option<String>,
    pub json: bool,
}

struct Session {
    model: String,
    messages: Vec<Value>,
    options: Map<String, Value>,
    think: Option<Value>,
    hide_thinking: bool,
    verbose: bool,
    keep_alive: Option<String>,
    format: Option<Value>,
    pending_images: Vec<String>,
}

pub async fn run(cfg: &Config, a: RunArgs) -> Result<()> {
    let store = Store::open()?;
    let _ = cranium::sources::sync(&store, cfg);
    let model = match store.resolve(&a.model) {
        _ if cranium::remote::is_remote(&a.model) => a.model.clone(),
        Ok(m) => m.name,
        Err(e) if store::is_not_found(&e) && store::normalize(&a.model).contains('/') => {
            eprintln!("pulling {}...", a.model);
            pull_with_progress(&Hub::new(cfg)?, &store, &a.model)
                .await?
                .name
        }
        Err(e) => return Err(e),
    };
    let client = Client::new(cfg);
    client.ensure().await?;

    let mut s = Session {
        model,
        messages: vec![],
        options: Map::new(),
        think: a.think.as_deref().map(parse_think),
        hide_thinking: a.hide_thinking,
        verbose: a.verbose,
        keep_alive: a.keep_alive,
        format: a.json.then(|| json!("json")),
        pending_images: vec![],
    };
    if let Some(c) = a.ctx {
        s.options.insert("num_ctx".into(), json!(c));
    }
    if let Some(sys) = a.system {
        s.messages.push(json!({ "role": "system", "content": sys }));
    }
    for img in &a.images {
        s.pending_images.push(load_image(img)?);
    }

    let mut prompt = a.prompt;
    if !std::io::stdin().is_terminal() {
        let piped = read_piped_stdin(!prompt.is_empty());
        if !piped.trim().is_empty() {
            prompt = if prompt.is_empty() {
                piped
            } else {
                format!("{prompt}\n\n{piped}")
            };
        }
    }
    if !prompt.is_empty() {
        return send(&client, &mut s, prompt).await;
    }

    // Preload while the user types.
    let preload = {
        let c = Client {
            base: client.base.clone(),
            http: client.http.clone(),
        };
        let body = json!({ "model": s.model, "messages": [], "keep_alive": s.keep_alive, "options": s.options });
        tokio::spawn(async move { c.post("/api/chat", &body).await.map(|_| ()) })
    };

    let st = Style {
        tty: std::io::stdout().is_terminal(),
    };
    println!(
        "{}",
        st.dim(&format!(
            "Chatting with {}. Type /? for help, /bye to exit.",
            s.model
        ))
    );
    let mut rl = rustyline::DefaultEditor::new()?;
    let history = config::home().join("history");
    let _ = rl.load_history(&history);
    let mut preload = Some(preload);

    loop {
        let line = match tokio::task::block_in_place(|| rl.readline(">>> ")) {
            Ok(l) => l,
            Err(rustyline::error::ReadlineError::Interrupted) => continue,
            Err(rustyline::error::ReadlineError::Eof) => break,
            Err(e) => return Err(e.into()),
        };
        let mut text = line.clone();
        if line.trim_start().starts_with("\"\"\"") {
            text = line.trim_start().trim_start_matches("\"\"\"").to_string();
            if !text.trim_end().ends_with("\"\"\"") {
                loop {
                    match tokio::task::block_in_place(|| rl.readline("... ")) {
                        Ok(l) => {
                            text.push('\n');
                            text.push_str(&l);
                            if l.trim_end().ends_with("\"\"\"") {
                                break;
                            }
                        }
                        Err(_) => break,
                    }
                }
            }
            text = text.trim_end().trim_end_matches("\"\"\"").to_string();
        }
        if text.trim().is_empty() {
            continue;
        }
        let _ = rl.add_history_entry(line.as_str());
        if text.trim_start().starts_with('/') {
            match command(&mut s, text.trim(), &st, &store) {
                Ok(true) => break,
                Ok(false) => continue,
                Err(e) => {
                    eprintln!("{e:#}");
                    continue;
                }
            }
        }
        if let Some(p) = preload.take()
            && let Ok(Err(e)) = p.await
        {
            eprintln!("Error loading model: {e:#}");
        }
        if let Err(e) = send(&client, &mut s, text).await {
            eprintln!("Error: {e:#}");
        }
    }
    let _ = rl.save_history(&history);
    Ok(())
}

/// Read piped stdin. When a prompt was already given on the command line,
/// only wait briefly for data so an idle-but-open stdin can't hang us.
fn read_piped_stdin(have_prompt: bool) -> String {
    let (tx, rx) = std::sync::mpsc::channel::<Option<String>>();
    std::thread::spawn(move || {
        let mut stdin = std::io::stdin();
        let mut first = [0u8; 8192];
        let n = stdin.read(&mut first).unwrap_or(0);
        if n == 0 {
            let _ = tx.send(Some(String::new()));
            return;
        }
        let _ = tx.send(None); // data is flowing
        let mut rest = Vec::new();
        let _ = stdin.read_to_end(&mut rest);
        let mut all = first[..n].to_vec();
        all.extend(rest);
        let _ = tx.send(Some(String::from_utf8_lossy(&all).into_owned()));
    });
    let first = if have_prompt {
        rx.recv_timeout(Duration::from_millis(300)).ok()
    } else {
        rx.recv().ok()
    };
    match first {
        Some(Some(s)) => s,
        Some(None) => rx.recv().ok().flatten().unwrap_or_default(),
        None => String::new(),
    }
}

fn parse_think(v: &str) -> Value {
    match v {
        "true" | "on" | "yes" => json!(true),
        "false" | "off" | "no" => json!(false),
        level => json!(level),
    }
}

fn load_image(p: &PathBuf) -> Result<String> {
    use base64_lite::encode;
    let bytes = std::fs::read(p).with_context(|| format!("reading image {}", p.display()))?;
    Ok(encode(&bytes))
}

/// Returns Ok(true) to exit.
fn command(s: &mut Session, cmd: &str, st: &Style, store: &Store) -> Result<bool> {
    let mut parts = cmd.splitn(3, ' ');
    let head = parts.next().unwrap_or("");
    let a1 = parts.next().unwrap_or("");
    let rest = parts.next().unwrap_or("");
    match head {
        "/bye" | "/exit" | "/quit" => return Ok(true),
        "/?" | "/help" => println!(
            "{}",
            st.dim(
                "  /set system <text>     set the system prompt\n  \
                 /set think [on|off|low|medium|high]\n  \
                 /set <option> <value>  e.g. /set temperature 0.7, /set num_ctx 16384\n  \
                 /set verbose | quiet   toggle timing stats\n  \
                 /set json | text       constrain output to JSON or not\n  \
                 /image <path>          attach an image to the next message\n  \
                 /load <model>          switch model (keeps the conversation)\n  \
                 /clear                 forget the conversation\n  \
                 /show                  model info and current settings\n  \
                 /bye                   exit\n  \
                 \"\"\" ... \"\"\"            multi-line input"
            )
        ),
        "/clear" => {
            s.messages.retain(|m| m["role"] == "system");
            println!("{}", st.dim("cleared conversation"));
        }
        "/image" => {
            let path = cmd.trim_start_matches("/image").trim();
            s.pending_images.push(load_image(&PathBuf::from(path))?);
            println!("{}", st.dim(&format!("attached {path}")));
        }
        "/load" => {
            let m = store.resolve(a1)?;
            s.model = m.name;
            println!("{}", st.dim(&format!("switched to {}", s.model)));
        }
        "/show" => {
            println!("model: {}", s.model);
            println!(
                "think: {}",
                s.think.as_ref().map_or("default".into(), Value::to_string)
            );
            println!("options: {}", Value::Object(s.options.clone()));
            if let Some(sys) = s.messages.iter().find(|m| m["role"] == "system") {
                println!("system: {}", sys["content"].as_str().unwrap_or(""));
            }
            println!("messages: {}", s.messages.len());
        }
        "/set" => match a1 {
            "system" => {
                let sys = rest.trim().trim_matches('"');
                s.messages.retain(|m| m["role"] != "system");
                s.messages
                    .insert(0, json!({ "role": "system", "content": sys }));
                println!("{}", st.dim("set system prompt"));
            }
            "think" => {
                s.think = Some(parse_think(if rest.is_empty() {
                    "on"
                } else {
                    rest.trim()
                }));
                println!(
                    "{}",
                    st.dim(&format!("think = {}", s.think.as_ref().unwrap()))
                );
            }
            "nothink" => s.think = Some(json!(false)),
            "verbose" => s.verbose = true,
            "quiet" => s.verbose = false,
            "json" => s.format = Some(json!("json")),
            "text" => s.format = None,
            "hidethinking" => s.hide_thinking = true,
            "showthinking" => s.hide_thinking = false,
            "" => bail!("usage: /set <option> <value>"),
            key => {
                let v: Value =
                    serde_json::from_str(rest.trim()).unwrap_or_else(|_| json!(rest.trim()));
                s.options.insert(key.to_string(), v.clone());
                println!("{}", st.dim(&format!("set {key} = {v}")));
            }
        },
        other => eprintln!("unknown command {other}; try /?"),
    }
    Ok(false)
}

async fn send(client: &Client, s: &mut Session, text: String) -> Result<()> {
    let st = Style {
        tty: std::io::stdout().is_terminal(),
    };
    let mut msg = json!({ "role": "user", "content": text });
    if !s.pending_images.is_empty() {
        msg["images"] = json!(std::mem::take(&mut s.pending_images));
    }
    s.messages.push(msg);
    let mut body =
        json!({ "model": s.model, "messages": s.messages, "stream": true, "options": s.options });
    if let Some(t) = &s.think {
        body["think"] = t.clone();
    }
    if let Some(k) = &s.keep_alive {
        body["keep_alive"] = json!(k);
    }
    if let Some(f) = &s.format {
        body["format"] = f.clone();
    }

    let spinner = if st.tty {
        let sp = ProgressBar::new_spinner();
        sp.enable_steady_tick(Duration::from_millis(80));
        Some(sp)
    } else {
        None
    };
    let resp = match client.post("/api/chat", &body).await {
        Ok(r) => r,
        Err(e) => {
            if let Some(sp) = spinner {
                sp.finish_and_clear();
            }
            s.messages.pop();
            return Err(e);
        }
    };
    let mut stream = Box::pin(ndjson(resp));
    let mut spinner = spinner;
    let (mut content, mut thinking) = (String::new(), String::new());
    let mut in_thinking = false;
    let mut last: Option<Value> = None;
    let mut out = std::io::stdout();

    let result: Result<()> = async {
        loop {
            let next = tokio::select! {
                n = stream.next() => n,
                _ = tokio::signal::ctrl_c() => { println!(); eprintln!("{}", st.dim("(interrupted)")); break; }
            };
            let Some(v) = next else { break };
            let v = v?;
            if let Some(sp) = spinner.take() {
                sp.finish_and_clear();
            }
            let m = &v["message"];
            if let Some(t) = m["thinking"].as_str().filter(|t| !t.is_empty()) {
                thinking.push_str(t);
                if !s.hide_thinking {
                    if !in_thinking {
                        print!("{}", st.dim("Thinking...\n"));
                        in_thinking = true;
                    }
                    print!("{}", st.dim(t));
                }
            }
            if let Some(c) = m["content"].as_str().filter(|c| !c.is_empty()) {
                if in_thinking {
                    print!("{}", st.dim("\n...done thinking.\n\n"));
                    in_thinking = false;
                }
                content.push_str(c);
                print!("{c}");
            }
            if let Some(calls) = m["tool_calls"].as_array() {
                for c in calls {
                    println!("{}", st.bold(&format!("[tool call] {}({})", c["function"]["name"].as_str().unwrap_or("?"), c["function"]["arguments"])));
                }
            }
            out.flush().ok();
            if v["done"].as_bool() == Some(true) {
                last = Some(v);
            }
        }
        Ok(())
    }
    .await;
    if let Some(sp) = spinner {
        sp.finish_and_clear();
    }
    if !content.ends_with('\n') {
        println!();
    }
    println!();
    result?;

    let mut reply = json!({ "role": "assistant", "content": content });
    if !thinking.is_empty() {
        reply["thinking"] = json!(thinking);
    }
    s.messages.push(reply);

    if s.verbose
        && let Some(d) = last
    {
        let ns = |k: &str| d[k].as_u64().unwrap_or(0) as f64;
        let rate = |n: f64, dur: f64| if dur > 0.0 { n / (dur / 1e9) } else { 0.0 };
        eprintln!(
                "{}",
                st.dim(&format!(
                    "total {:.2}s · load {:.2}s · prompt {} tok @ {:.1} tok/s · gen {} tok @ {:.1} tok/s",
                    ns("total_duration") / 1e9,
                    ns("load_duration") / 1e9,
                    ns("prompt_eval_count"),
                    rate(ns("prompt_eval_count"), ns("prompt_eval_duration")),
                    ns("eval_count"),
                    rate(ns("eval_count"), ns("eval_duration")),
                ))
            );
    }
    Ok(())
}

/// Minimal base64 encoder so we don't need another dependency.
mod base64_lite {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    pub fn encode(input: &[u8]) -> String {
        let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
        for c in input.chunks(3) {
            let b = [c[0], *c.get(1).unwrap_or(&0), *c.get(2).unwrap_or(&0)];
            let n = (b[0] as u32) << 16 | (b[1] as u32) << 8 | b[2] as u32;
            for i in 0..4 {
                if i <= c.len() {
                    out.push(T[(n >> (18 - 6 * i) & 63) as usize] as char);
                } else {
                    out.push('=');
                }
            }
        }
        out
    }

    #[test]
    fn known() {
        assert_eq!(encode(b"Man"), "TWFu");
        assert_eq!(encode(b"Ma"), "TWE=");
        assert_eq!(encode(b"M"), "TQ==");
    }
}

pub fn setup(runtime: &str) -> Result<()> {
    match runtime {
        "mlx" => {
            let bin = cranium::mlx::install(|l| println!("{l}"))?;
            println!("MLX runtime ready: {}", bin.display());
            Ok(())
        }
        other => bail!("unknown runtime '{other}' (available: mlx)"),
    }
}

/// `cranium cache [clear]` — MLX models' prompt caches: the paged one on disk
/// and, through a running daemon, the ones loaded models keep in RAM.
pub async fn cache(cfg: &Config, action: Option<&str>) -> Result<()> {
    use cranium::kvcache;
    match action {
        None | Some("show") => {
            let u = kvcache::usage();
            println!(
                "{} in {} pages (limit {}{}){}",
                human_size(u.bytes),
                u.pages,
                human_size(kvcache::limit_bytes(cfg)),
                if cfg.kv_ssd_cache_gb > 0.0 { "" } else { ", automatic" },
                if cfg.kv_ssd_cache { "" } else { " — turned off" },
            );
            for m in &u.models {
                println!("  {:>10}  {}", human_size(m.bytes), m.model);
            }
            println!("{}", kvcache::dir().display());
            let c = Client::new(cfg);
            if c.alive().await {
                if let Ok(v) = c.get("/api/kv-cache").await {
                    for m in v["ram"].as_array().into_iter().flatten() {
                        println!(
                            "in RAM: {:>10}  {} ({} prompts)",
                            human_size(m["bytes"].as_u64().unwrap_or(0)),
                            m["model"].as_str().unwrap_or("?"),
                            m["sequences"].as_u64().unwrap_or(0),
                        );
                    }
                }
            }
            Ok(())
        }
        Some("clear") => {
            let u = kvcache::usage();
            let c = Client::new(cfg);
            if c.alive().await {
                // The daemon also empties loaded models' RAM caches.
                let r = c.http.delete(format!("{}/api/kv-cache", c.base)).send().await?;
                let v: Value = Client::check(r).await?.json().await?;
                println!(
                    "removed {} on disk ({} pages) and {} in RAM",
                    human_size(u.bytes),
                    u.pages,
                    human_size(v["ram_bytes"].as_u64().unwrap_or(0)),
                );
                for name in v["not_cleared"].as_array().into_iter().flatten() {
                    eprintln!("couldn't clear the RAM cache of {} (reload it to)", name.as_str().unwrap_or("?"));
                }
            } else {
                kvcache::clear()?;
                println!("removed {} ({} pages)", human_size(u.bytes), u.pages);
            }
            Ok(())
        }
        Some(other) => bail!("unknown action '{other}' (use: cranium cache [clear])"),
    }
}

/// `cranium set MODEL key=value ...` — change a model's saved settings.
/// Keys: num_ctx, system, any load setting (cache_type_k, ubatch_size, ...)
/// or any sampling option (temperature, top_p, ...). `key=` clears it.
pub fn set(model: &str, pairs: &[String]) -> Result<()> {
    let store = Store::open()?;
    let mut m = store.resolve(model)?;
    let mut load = serde_json::to_value(&m.params.load)?;
    let load_keys: Vec<String> = serde_json::to_value(cranium::store::LoadSettings {
        cache_type_k: Some(String::new()),
        cache_type_v: Some(String::new()),
        flash_attn: Some(String::new()),
        gpu_layers: Some(0),
        n_cpu_moe: Some(0),
        load_mode: Some(String::new()),
        swa_full: Some(false),
        cache_prompt: Some(false),
        cache_reuse: Some(0),
        speculative: Some(String::new()),
        spec_draft_max: Some(0),
        batch_size: Some(0),
        ubatch_size: Some(0),
        threads: Some(0),
        threads_batch: Some(0),
        parallel: Some(0),
        keep_alive_secs: Some(0),
        rope_scaling: Some(String::new()),
        rope_freq_base: Some(0.0),
        rope_freq_scale: Some(0.0),
        yarn_orig_ctx: Some(0),
        mlx_kv_bits: Some(0),
        mlx_prefill_step: Some(0),
        mlx_max_tokens: Some(0),
    })?
    .as_object()
    .map(|o| o.keys().cloned().collect())
    .unwrap_or_default();
    for p in pairs {
        let (k, v) = p
            .split_once('=')
            .ok_or_else(|| anyhow!("expected key=value, got '{p}'"))?;
        let val: Option<Value> =
            (!v.is_empty()).then(|| serde_json::from_str(v).unwrap_or_else(|_| json!(v)));
        match k {
            "num_ctx" | "ctx" => m.params.num_ctx = val.and_then(|v| v.as_u64()).map(|n| n as u32),
            "system" => {
                m.params.system = val.map(|v| {
                    v.as_str()
                        .map(str::to_string)
                        .unwrap_or_else(|| v.to_string())
                })
            }
            "kv" | "cache_type" => {
                load["cache_type_k"] = val.clone().unwrap_or(Value::Null);
                load["cache_type_v"] = val.unwrap_or(Value::Null);
            }
            k if load_keys.iter().any(|x| x == k) => load[k] = val.unwrap_or(Value::Null),
            k => match val {
                Some(v) => {
                    m.params.options.insert(k.to_string(), v);
                }
                None => {
                    m.params.options.remove(k);
                }
            },
        }
    }
    let load: cranium::store::LoadSettings = serde_json::from_value(load)?;
    load.validate()?;
    m.params.load = load;
    store.save(&m)?;
    println!("{}", serde_json::to_string_pretty(&m.params)?);
    println!("saved; the model reloads with these settings on its next use");
    Ok(())
}

// ---------- Cranium's llama.cpp ----------

pub async fn update(
    cfg: &Config,
    check: bool,
    channel: Option<String>,
    build: Option<String>,
    repo: Option<String>,
) -> Result<()> {
    use cranium::llamacpp as lc;
    let backend = lc::backend_for(cfg);
    let target = build
        .or(channel)
        .unwrap_or_else(|| cfg.llama_channel.clone());
    // Choosing a source on the command line makes it the saved choice, so
    // update checks follow it.
    if let Some(r) = &repo
        && r != &cfg.llama_repo
        && !check
    {
        let mut c2 = cfg.clone();
        c2.llama_repo = r.clone();
        c2.save()?;
    }
    let repo = repo.unwrap_or_else(|| cfg.llama_repo.clone());
    let av = lc::resolve(&repo, &target, &backend).await?;
    let current = lc::current();
    let label = av
        .release
        .as_ref()
        .map(|r| format!("{} ({r})", av.build))
        .unwrap_or_else(|| av.build.clone());
    if check {
        match &current {
            Some(c) => println!("installed: {} ({}), {}", c.build, c.backend, c.version),
            None => println!(
                "installed: none (using {})",
                cfg.llama_server_bin()
                    .map(|p| p.display().to_string())
                    .unwrap_or("nothing".into())
            ),
        }
        if lc::is_update(&av, current.as_ref()) {
            println!("available: {label} — run `cranium update` to install");
        } else {
            println!("up to date ({label} is the newest on {})", av.channel);
        }
        return Ok(());
    }
    let broken = match &current {
        Some(c) => !lc::sees_gpu(&c.server_path(), &c.backend).await,
        None => false,
    };
    if !lc::is_update(&av, current.as_ref()) && !broken {
        println!("already on {label}");
        return Ok(());
    }
    println!("installing {} llama.cpp {label} for {backend}…", av.repo);
    let bar = ProgressBar::new(av.asset.size);
    bar.set_style(
        ProgressStyle::with_template(
            "{msg} {bar:30.cyan/blue} {bytes:>9}/{total_bytes:<9} {bytes_per_sec:>11}",
        )
        .unwrap(),
    );
    let inst = lc::install(&av, |p| {
        if let (Some(t), Some(c)) = (p.total, p.completed) {
            bar.set_length(t);
            bar.set_position(c);
            bar.set_message("downloading");
        } else {
            bar.suspend(|| println!("  {}", p.status));
        }
    })
    .await?;
    bar.finish_and_clear();
    println!("installed {} — {}", inst.id, inst.version);
    notify_daemon(cfg, &inst.id).await;
    Ok(())
}

/// Let a running daemon restart idle models on the new version.
async fn notify_daemon(cfg: &Config, id: &str) {
    let c = Client::new(cfg);
    if c.alive().await {
        let _ = c
            .post("/api/runtime/llama/activate", &json!({ "id": id }))
            .await;
    }
}

pub async fn runtime(cfg: &Config, action: Option<&str>, id: Option<&str>) -> Result<()> {
    use cranium::llamacpp as lc;
    match action {
        None | Some("list") => {
            let current = lc::current().map(|c| c.id);
            let mut rows = vec![vec![
                "".to_string(),
                "ID".into(),
                "BUILD".into(),
                "BACKEND".into(),
                "VERSION".into(),
                "INSTALLED".into(),
            ]];
            for i in lc::installed() {
                rows.push(vec![
                    if Some(&i.id) == current.as_ref() {
                        "*".into()
                    } else {
                        "".into()
                    },
                    i.id.clone(),
                    i.build.clone(),
                    i.backend.clone(),
                    i.version.clone(),
                    ago(i.installed_at),
                ]);
            }
            table(rows);
            println!(
                "\nactive llama-server: {}",
                cfg.llama_server_bin()
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|e| e.to_string())
            );
            Ok(())
        }
        Some("use") => {
            let id = id.ok_or_else(|| anyhow!("usage: cranium runtime use <id>"))?;
            let i = lc::activate(id)?;
            println!("now using {} ({})", i.id, i.version);
            notify_daemon(cfg, &i.id).await;
            Ok(())
        }
        Some("remove") => {
            let id = id.ok_or_else(|| anyhow!("usage: cranium runtime remove <id>"))?;
            lc::remove(id)?;
            println!("removed {id}");
            Ok(())
        }
        Some(other) => bail!("unknown action '{other}' (list, use, remove)"),
    }
}
