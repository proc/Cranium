//! Hugging Face integration: search, list quantisations, resumable +
//! checksum-verified downloads (including split GGUFs and vision projectors).

use crate::config::Config;
use crate::gguf;
use crate::store::{self, Details, Manifest, ModelParams, Store};
use anyhow::{Context, Result, anyhow, bail};
use futures::StreamExt;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

const HF: &str = "https://huggingface.co";

/// One lock per destination file, so two pulls of the same model never
/// append to the same `.partial` concurrently. The second waits, then
/// finds the file complete (or resumes it).
static FILE_LOCKS: LazyLock<std::sync::Mutex<HashMap<PathBuf, Arc<tokio::sync::Mutex<()>>>>> =
    LazyLock::new(Default::default);
/// Quant preference when the user doesn't pick one.
const PREFERRED: &[&str] = &[
    "Q4_K_M",
    "UD-Q4_K_XL",
    "Q4_K_XL",
    "Q4_K_S",
    "IQ4_XS",
    "Q4_0",
    "MXFP4",
    "Q5_K_M",
    "Q6_K",
    "Q8_0",
    "F16",
    "BF16",
];

#[derive(Debug, Clone, Deserialize)]
struct TreeEntry {
    #[serde(rename = "type")]
    kind: String,
    path: String,
    #[serde(default)]
    size: u64,
    lfs: Option<Lfs>,
}

#[derive(Debug, Clone, Deserialize)]
struct Lfs {
    oid: String,
    size: u64,
}

#[derive(Debug, Clone)]
struct RemoteFile {
    path: String,
    size: u64,
    sha256: Option<String>,
}

/// One downloadable quantisation (possibly several split files).
#[derive(Debug, Clone, Serialize)]
pub struct Variant {
    pub tag: String,
    pub files: Vec<String>,
    pub size: u64,
    #[serde(skip)]
    remote: Vec<RemoteFile>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
pub enum Progress {
    Status {
        status: String,
    },
    Download {
        status: String,
        digest: String,
        total: u64,
        completed: u64,
    },
}

impl Progress {
    fn status(s: impl Into<String>) -> Self {
        Progress::Status { status: s.into() }
    }
}

pub struct Hub {
    http: reqwest::Client,
    token: Option<String>,
    /// GGUF headers read from remote files, by `repo/path`.
    headers: std::sync::Mutex<HashMap<String, Arc<gguf::GgufInfo>>>,
}

impl Hub {
    pub fn new(cfg: &Config) -> Result<Self> {
        let http = reqwest::Client::builder()
            .user_agent(concat!("cranium/", env!("CARGO_PKG_VERSION")))
            .connect_timeout(std::time::Duration::from_secs(20))
            .build()?;
        Ok(Self {
            http,
            token: cfg.hf_token.clone(),
            headers: Default::default(),
        })
    }

    fn get(&self, url: &str) -> reqwest::RequestBuilder {
        let r = self.http.get(url);
        match &self.token {
            Some(t) => r.bearer_auth(t),
            None => r,
        }
    }

    pub async fn search(&self, query: &str, limit: usize) -> Result<Vec<SearchHit>> {
        let url = format!("{HF}/api/models");
        let hits: Vec<SearchHit> = self
            .get(&url)
            .query(&[
                ("search", query),
                ("filter", "gguf"),
                ("sort", "downloads"),
                ("limit", &limit.to_string()),
            ])
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;
        Ok(hits)
    }

    async fn tree(&self, repo: &str, rev: &str) -> Result<Vec<TreeEntry>> {
        let url = format!("{HF}/api/models/{repo}/tree/{rev}?recursive=true");
        let resp = self.get(&url).send().await?;
        match resp.status().as_u16() {
            200 => Ok(resp.json().await?),
            // Hugging Face answers 401 for repos that don't exist, too.
            401 | 403 => bail!(
                "{repo} was not found, or it's private or gated. If it's gated, accept its license on huggingface.co and add your token in Settings"
            ),
            404 => bail!("repository {repo} not found on Hugging Face"),
            s => bail!("Hugging Face returned HTTP {s} for {repo}"),
        }
    }

    /// All GGUF quantisations in a repo, plus available mmproj files.
    pub async fn variants(&self, repo: &str, rev: &str) -> Result<(Vec<Variant>, Vec<Variant>)> {
        let l = self.listing(repo, rev).await?;
        if l.format != "gguf" {
            bail!("{repo} contains no .gguf files");
        }
        Ok((l.variants, l.projectors))
    }

    /// What a repo offers: GGUF quantisations (+ vision projectors), or a
    /// single MLX checkpoint (config.json + safetensors).
    pub async fn listing(&self, repo: &str, rev: &str) -> Result<Listing> {
        let files: Vec<RemoteFile> = self
            .tree(repo, rev)
            .await?
            .into_iter()
            .filter(|e| e.kind == "file")
            .map(|e| RemoteFile {
                size: e.lfs.as_ref().map_or(e.size, |l| l.size),
                sha256: e.lfs.map(|l| l.oid),
                path: e.path,
            })
            .collect();
        let (ggufs, others): (Vec<_>, Vec<_>) =
            files.into_iter().partition(|f| f.path.ends_with(".gguf"));
        if !ggufs.is_empty() {
            let (mmproj, weights): (Vec<_>, Vec<_>) = ggufs.into_iter().partition(|f| {
                let base = basename(&f.path).to_lowercase();
                base.contains("mmproj") || base.contains("projector")
            });
            return Ok(Listing {
                format: "gguf",
                variants: drop_auxiliary(group(weights)),
                projectors: group(mmproj),
            });
        }
        // MLX: a Hugging Face-style folder at the repo root.
        let root: Vec<RemoteFile> = others
            .into_iter()
            .filter(|f| !f.path.contains('/') && mlx_file_wanted(&f.path))
            .collect();
        let has_config = root.iter().any(|f| f.path == "config.json");
        let weights: u64 = root
            .iter()
            .filter(|f| f.path.ends_with(".safetensors"))
            .map(|f| f.size)
            .sum();
        if has_config && weights > 0 {
            let bits = mlx_bits(repo);
            return Ok(Listing {
                format: "mlx",
                variants: vec![Variant {
                    tag: bits.unwrap_or_else(|| "MLX".into()),
                    files: root.iter().map(|f| f.path.clone()).collect(),
                    size: root.iter().map(|f| f.size).sum(),
                    remote: root,
                }],
                projectors: vec![],
            });
        }
        bail!("{repo} has no GGUF files or MLX weights Cranium can run")
    }

    /// `model_type` from a repo's config.json (MLX checkpoints).
    pub async fn model_type(&self, repo: &str, rev: &str) -> Option<String> {
        let v: serde_json::Value = self
            .get(&format!("{HF}/{repo}/raw/{rev}/config.json"))
            .send()
            .await
            .ok()?
            .error_for_status()
            .ok()?
            .json()
            .await
            .ok()?;
        v["model_type"]
            .as_str()
            .or(v["text_config"]["model_type"].as_str())
            .map(str::to_string)
    }

    /// The GGUF header (metadata only) of a remote file, read from its first
    /// few megabytes. Enough to size the KV cache before downloading.
    pub async fn remote_header(
        &self,
        repo: &str,
        rev: &str,
        path: &str,
    ) -> Result<Arc<gguf::GgufInfo>> {
        let key = format!("{repo}@{rev}/{path}");
        if let Some(h) = self.headers.lock().unwrap().get(&key) {
            return Ok(h.clone());
        }
        const SPAN: usize = 6 << 20;
        let url = format!("{HF}/{repo}/resolve/{rev}/{path}");
        let resp = self
            .get(&url)
            .header(reqwest::header::RANGE, format!("bytes=0-{}", SPAN - 1))
            .send()
            .await?
            .error_for_status()?;
        let mut buf = Vec::with_capacity(SPAN);
        let mut stream = resp.bytes_stream();
        while let Some(chunk) = stream.next().await {
            buf.extend_from_slice(&chunk?);
            if buf.len() >= SPAN {
                break;
            }
        }
        let info = Arc::new(gguf::read_partial(&buf)?);
        self.headers.lock().unwrap().insert(key, info.clone());
        Ok(info)
    }

    /// Browse Hugging Face: search with filters, sorting and paging.
    pub async fn explore(&self, o: &ExploreQ) -> Result<ExplorePage> {
        let mut q: Vec<(String, String)> = vec![];
        let format = if o.format.as_deref() == Some("mlx") {
            "mlx"
        } else {
            "gguf"
        };
        q.push(("filter".into(), format.into()));
        if let Some(t) = o.q.as_deref().map(str::trim).filter(|t| !t.is_empty()) {
            q.push(("search".into(), t.into()));
        }
        if let Some(t) = o.task.as_deref().filter(|t| !t.is_empty()) {
            q.push(("pipeline_tag".into(), t.into()));
        }
        if let Some(a) = o.author.as_deref().filter(|a| !a.is_empty()) {
            q.push(("author".into(), a.into()));
        }
        if let Some(b) = o.base.as_deref().filter(|b| !b.is_empty()) {
            q.push(("filter".into(), format!("base_model:quantized:{b}")));
        }
        let sort = match o.sort.as_deref() {
            Some("downloads") => "downloads",
            Some("likes") => "likes",
            Some("updated") => "lastModified",
            Some("created") => "createdAt",
            _ => "trendingScore",
        };
        q.push(("sort".into(), sort.into()));
        q.push(("direction".into(), "-1".into()));
        q.push((
            "limit".into(),
            o.limit.unwrap_or(30).clamp(1, 100).to_string(),
        ));
        if let Some(c) = o.cursor.as_deref().filter(|c| !c.is_empty()) {
            q.push(("cursor".into(), c.into()));
        }
        for e in EXPAND {
            q.push(("expand[]".into(), (*e).into()));
        }
        let resp = self
            .get(&format!("{HF}/api/models"))
            .query(&q)
            .send()
            .await?
            .error_for_status()?;
        let next = resp
            .headers()
            .get(reqwest::header::LINK)
            .and_then(|v| v.to_str().ok())
            .and_then(next_cursor);
        let raw: Vec<serde_json::Value> = resp.json().await?;
        Ok(ExplorePage {
            results: raw.iter().map(|v| summarize(v, format)).collect(),
            next,
        })
    }

    /// Everything about one repo for its detail page: stats, metadata and
    /// the model card.
    pub async fn model_info(&self, repo: &str) -> Result<serde_json::Value> {
        let mut q: Vec<(&str, &str)> = EXPAND.iter().map(|e| ("expand[]", *e)).collect();
        q.push(("expand[]", "library_name"));
        let resp = self
            .get(&format!("{HF}/api/models/{repo}"))
            .query(&q)
            .send()
            .await?;
        match resp.status().as_u16() {
            200 => {}
            401 | 403 => bail!("{repo} is private or gated"),
            404 => bail!("repository {repo} not found on Hugging Face"),
            s => bail!("Hugging Face returned HTTP {s} for {repo}"),
        }
        let raw: serde_json::Value = resp.json().await?;
        let format = if raw["tags"]
            .as_array()
            .is_some_and(|t| t.iter().any(|t| t == "gguf"))
        {
            "gguf"
        } else {
            "mlx"
        };
        let mut v = summarize(&raw, format);
        let card = self
            .get(&format!("{HF}/{repo}/raw/main/README.md"))
            .send()
            .await
            .ok()
            .filter(|r| r.status().is_success());
        if let Some(r) = card
            && let Ok(text) = r.text().await
        {
            v["card"] = serde_json::Value::String(strip_front_matter(&text, 400_000));
        }
        v["chat_template"] = serde_json::json!(raw["gguf"]["chat_template"].is_string());
        Ok(v)
    }

    /// Download `owner/repo[:TAG]` into the store and write its manifest.
    pub async fn pull(
        &self,
        store: &Store,
        name: &str,
        mut on: impl FnMut(Progress),
    ) -> Result<Manifest> {
        let name = store::normalize(name);
        let (repo_part, want_tag) = match name.rsplit_once(':') {
            Some((r, t)) => (r.to_string(), Some(t.to_string())),
            None => (name.clone(), None),
        };
        let (repo, rev) = match repo_part.split_once('@') {
            Some((r, v)) => (r.to_string(), v.to_string()),
            None => (repo_part.clone(), "main".to_string()),
        };
        if repo.split('/').count() != 2 {
            bail!("expected a Hugging Face repo like `owner/repo[:QUANT]`, got '{name}'");
        }

        on(Progress::status("pulling manifest"));
        let listing = self.listing(&repo, &rev).await?;
        if listing.format == "mlx" {
            return self
                .pull_mlx(store, &repo, &rev, &listing.variants[0], on)
                .await;
        }
        let (variants, projectors) = (listing.variants, listing.projectors);
        let variant = pick(&variants, want_tag.as_deref()).ok_or_else(|| {
            anyhow!(
                "no quantisation matching '{}' in {repo}. Available: {}",
                want_tag.as_deref().unwrap_or("?"),
                variants
                    .iter()
                    .map(|v| v.tag.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })?;
        let projector = pick_projector(&projectors);

        let dest_dir = store.models_dir().join(&repo);
        let mut local = vec![];
        for f in &variant.remote {
            local.push(self.download(&repo, &rev, f, &dest_dir, &mut on).await?);
        }
        let mmproj = match projector {
            Some(p) => Some(
                self.download(&repo, &rev, &p.remote[0], &dest_dir, &mut on)
                    .await?,
            ),
            None => None,
        };

        on(Progress::status("verifying model"));
        let info = gguf::read(&local[0])?;
        let digest = match &variant.remote[0].sha256 {
            Some(d) => d.clone(),
            None => store::sha256_file(&local[0])?,
        };
        let tag = want_tag.unwrap_or_else(|| variant.tag.clone());
        let full_name = if rev == "main" {
            format!("{repo}:{tag}")
        } else {
            format!("{repo}@{rev}:{tag}")
        };
        let m = Manifest {
            name: full_name,
            source: format!("hf:{repo}@{rev}"),
            details: Details::from_gguf(&info, mmproj.is_some()),
            files: local,
            mmproj,
            size: variant.size + projector.map_or(0, |p| p.size),
            digest,
            created_at: chrono::Utc::now(),
            params: ModelParams::default(),
            defaults: None,
            format: "gguf".into(),
        };
        on(Progress::status("writing manifest"));
        store.save(&m)?;
        on(Progress::status("success"));
        Ok(m)
    }

    /// Download an MLX checkpoint folder; it runs on mlx-lm.
    async fn pull_mlx(
        &self,
        store: &Store,
        repo: &str,
        rev: &str,
        v: &Variant,
        mut on: impl FnMut(Progress),
    ) -> Result<Manifest> {
        if !cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            bail!(
                "{repo} is an MLX model; MLX runs only on Apple Silicon Macs. Look for a GGUF version instead"
            );
        }
        let dest_dir = store.models_dir().join(repo);
        // Small files first so a bad repo fails fast.
        let mut files = v.remote.clone();
        files.sort_by_key(|f| f.size);
        for f in &files {
            self.download(repo, rev, f, &dest_dir, &mut on).await?;
        }
        on(Progress::status("verifying model"));
        let mut info = crate::sources::mlx_info(&dest_dir).ok_or_else(|| {
            anyhow!("{repo} doesn't look like an MLX model (config.json or weights missing)")
        })?;
        if let Ok(cfg) = crate::config::Config::load() {
            info.details.vision = crate::mlx::takes_images(
                &cfg,
                info.details.vision,
                info.details.architecture.as_deref(),
            );
        } else {
            info.details.vision = false;
        }
        let name = if rev == "main" {
            repo.to_string()
        } else {
            format!("{repo}@{rev}")
        };
        let digest = files
            .iter()
            .rev()
            .find_map(|f| f.sha256.clone())
            .unwrap_or_else(|| hex::encode(Sha256::digest(name.as_bytes())));
        let m = Manifest {
            name,
            source: format!("hf:{repo}@{rev}"),
            details: info.details,
            files: vec![dest_dir],
            mmproj: None,
            size: v.size,
            digest,
            created_at: chrono::Utc::now(),
            params: ModelParams::default(),
            defaults: None,
            format: "mlx".into(),
        };
        on(Progress::status("writing manifest"));
        store.save(&m)?;
        on(Progress::status("success"));
        Ok(m)
    }

    async fn download(
        &self,
        repo: &str,
        rev: &str,
        f: &RemoteFile,
        dest_dir: &Path,
        on: &mut impl FnMut(Progress),
    ) -> Result<PathBuf> {
        let dest = dest_dir.join(basename(&f.path));
        let lock = FILE_LOCKS
            .lock()
            .unwrap()
            .entry(dest.clone())
            .or_default()
            .clone();
        if lock.try_lock().is_err() {
            on(Progress::status(
                "waiting for another download of this file",
            ));
        }
        let _guard = lock.lock().await;
        let digest = f
            .sha256
            .clone()
            .unwrap_or_else(|| format!("{repo}/{}", f.path));
        let label = format!("pulling {}", &digest[..digest.len().min(12)]);
        let report = |on: &mut dyn FnMut(Progress), done: u64| {
            on(Progress::Download {
                status: label.clone(),
                digest: format!("sha256:{digest}"),
                total: f.size,
                completed: done,
            })
        };

        if dest.exists() && dest.metadata()?.len() == f.size {
            report(on, f.size);
            return Ok(dest);
        }
        tokio::fs::create_dir_all(dest_dir).await?;
        let partial = dest.with_file_name(format!("{}.partial", basename(&f.path)));

        // Resume: re-hash what we already have.
        let mut hasher = Sha256::new();
        let mut have = 0u64;
        if let Ok(mut existing) = tokio::fs::File::open(&partial).await {
            let mut buf = vec![0u8; 1 << 20];
            loop {
                let n = existing.read(&mut buf).await?;
                if n == 0 {
                    break;
                }
                hasher.update(&buf[..n]);
                have += n as u64;
            }
        }
        if have > f.size {
            tokio::fs::remove_file(&partial).await?;
            hasher = Sha256::new();
            have = 0;
        }

        let url = format!("{HF}/{repo}/resolve/{rev}/{}", f.path);
        let mut attempts = 0;
        while have < f.size {
            attempts += 1;
            let mut req = self.get(&url);
            if have > 0 {
                req = req.header(reqwest::header::RANGE, format!("bytes={have}-"));
            }
            let result: Result<()> = async {
                let resp = req.send().await?.error_for_status()?;
                if have > 0 && resp.status() != reqwest::StatusCode::PARTIAL_CONTENT {
                    bail!("server ignored range request");
                }
                let mut out = tokio::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&partial)
                    .await?;
                let mut stream = resp.bytes_stream();
                let mut last = std::time::Instant::now();
                while let Some(chunk) = stream.next().await {
                    let chunk = chunk?;
                    if have + chunk.len() as u64 > f.size {
                        bail!("received more data than expected");
                    }
                    hasher.update(&chunk);
                    out.write_all(&chunk).await?;
                    have += chunk.len() as u64;
                    if last.elapsed().as_millis() > 100 {
                        report(on, have);
                        last = std::time::Instant::now();
                    }
                }
                out.flush().await?;
                Ok(())
            }
            .await;
            match result {
                Ok(()) => {}
                Err(e) if attempts < 5 => {
                    on(Progress::status(format!("retrying download ({e})")));
                    tokio::time::sleep(std::time::Duration::from_secs(attempts)).await;
                    // Range ignored or partial file inconsistent: restart from scratch.
                    if e.to_string().contains("range") || e.to_string().contains("more data") {
                        let _ = tokio::fs::remove_file(&partial).await;
                        hasher = Sha256::new();
                        have = 0;
                    }
                }
                Err(e) => return Err(e).with_context(|| format!("downloading {}", f.path)),
            }
        }
        report(on, have);

        let got = hex::encode(hasher.finalize());
        if let Some(want) = &f.sha256
            && &got != want
        {
            let _ = tokio::fs::remove_file(&partial).await;
            bail!(
                "checksum mismatch for {} (expected {want}, got {got})",
                f.path
            );
        }
        tokio::fs::rename(&partial, &dest).await?;
        Ok(dest)
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SearchHit {
    pub id: String,
    #[serde(default)]
    pub downloads: u64,
    #[serde(default)]
    pub likes: u64,
}

/// What a repo offers (see [`Hub::listing`]).
pub struct Listing {
    /// `gguf` or `mlx`.
    pub format: &'static str,
    pub variants: Vec<Variant>,
    pub projectors: Vec<Variant>,
}

#[derive(Debug, Default, Deserialize)]
pub struct ExploreQ {
    pub q: Option<String>,
    /// `gguf` (default) or `mlx`.
    pub format: Option<String>,
    /// trending (default), downloads, likes, updated, created.
    pub sort: Option<String>,
    /// Hugging Face pipeline tag, e.g. `image-text-to-text`.
    pub task: Option<String>,
    pub author: Option<String>,
    /// Only quantisations of this base model.
    pub base: Option<String>,
    pub cursor: Option<String>,
    pub limit: Option<usize>,
}

#[derive(Debug, Serialize)]
pub struct ExplorePage {
    pub results: Vec<serde_json::Value>,
    /// Pass back as `cursor` for the next page.
    pub next: Option<String>,
}

const EXPAND: &[&str] = &[
    "downloads",
    "likes",
    "trendingScore",
    "pipeline_tag",
    "lastModified",
    "createdAt",
    "gated",
    "gguf",
    "tags",
    "cardData",
];

/// Files of an MLX repo worth downloading (weights, config, tokenizer).
fn mlx_file_wanted(p: &str) -> bool {
    let l = p.to_lowercase();
    let skip_ext = [
        ".png", ".jpg", ".jpeg", ".gif", ".webp", ".mp4", ".pdf", ".bin", ".pth", ".pt", ".onnx",
        ".h5", ".msgpack", ".ot",
    ];
    !l.starts_with('.')
        && !skip_ext.iter().any(|e| l.ends_with(e))
        && l != "readme.md"
        && !l.starts_with("license")
}

/// "mlx-community/Qwen3-8B-4bit" → "4-bit".
fn mlx_bits(repo: &str) -> Option<String> {
    let l = repo.to_lowercase();
    for b in ["2", "3", "4", "5", "6", "8"] {
        if l.contains(&format!("{b}bit")) || l.contains(&format!("{b}-bit")) {
            return Some(format!("{b}-bit"));
        }
    }
    ["bf16", "fp16", "mxfp4", "dwq"]
        .iter()
        .find(|t| l.contains(*t))
        .map(|t| t.to_uppercase())
}

/// The `cursor` of a `Link: <...>; rel="next"` header.
fn next_cursor(link: &str) -> Option<String> {
    let part = link.split(',').find(|p| p.contains("rel=\"next\""))?;
    let url = part.split_once('<')?.1.split_once('>')?.0;
    reqwest::Url::parse(url)
        .ok()?
        .query_pairs()
        .find(|(k, _)| k == "cursor")
        .map(|(_, v)| v.into_owned())
}

fn strip_front_matter(text: &str, max: usize) -> String {
    let t = text.trim_start_matches('\u{feff}');
    let body = t
        .strip_prefix("---")
        .and_then(|rest| rest.split_once("\n---"))
        .map(|(_, b)| b.trim_start_matches(|c| c != '\n').trim_start())
        .unwrap_or(t);
    let mut end = body.len().min(max);
    while !body.is_char_boundary(end) {
        end -= 1;
    }
    body[..end].to_string()
}

/// A compact, UI-friendly view of one Hugging Face model.
fn summarize(v: &serde_json::Value, format: &str) -> serde_json::Value {
    use serde_json::{Value, json};
    let id = v["id"].as_str().unwrap_or_default();
    let card = &v["cardData"];
    let tags: Vec<String> = v["tags"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(Value::as_str)
                .map(str::to_lowercase)
                .collect()
        })
        .unwrap_or_default();
    let has = |t: &str| tags.iter().any(|x| x == t);
    let task = v["pipeline_tag"]
        .as_str()
        .or(card["pipeline_tag"].as_str())
        .unwrap_or_default();
    let lid = id.to_lowercase();
    let mut flags = vec![];
    if task == "image-text-to-text" || has("vision") || has("multimodal") || lid.contains("-vl") {
        flags.push("vision");
    }
    if ["feature-extraction", "sentence-similarity"].contains(&task) || lid.contains("embed") {
        flags.push("embedding");
    }
    if lid.contains("coder") || lid.contains("code") || has("code") {
        flags.push("code");
    }
    if has("reasoning") || has("thinking") || lid.contains("thinking") || lid.contains("-r1") {
        flags.push("reasoning");
    }
    if has("moe") || has("mixture-of-experts") || crate::sources::is_moe_label(id) {
        flags.push("moe");
    }
    if task == "text-to-speech" || task == "automatic-speech-recognition" || lid.contains("tts") {
        flags.push("audio");
    }
    let base = match &card["base_model"] {
        Value::String(s) => Some(s.clone()),
        Value::Array(a) => a.first().and_then(Value::as_str).map(str::to_string),
        _ => None,
    };
    let gated = match &v["gated"] {
        Value::Bool(b) => *b,
        Value::String(_) => true,
        _ => false,
    };
    let name = id.rsplit('/').next().unwrap_or(id);
    json!({
        "id": id,
        "author": id.split('/').next().unwrap_or_default(),
        "format": format,
        "downloads": v["downloads"].as_u64().unwrap_or(0),
        "likes": v["likes"].as_u64().unwrap_or(0),
        "trending": v["trendingScore"].as_f64().unwrap_or(0.0),
        "task": task,
        "flags": flags,
        "gated": gated,
        "last_modified": v["lastModified"],
        "created_at": v["createdAt"],
        "params": v["gguf"]["total"].as_u64(),
        "size_label": crate::sources::param_label(name),
        "architecture": v["gguf"]["architecture"].as_str(),
        "context_length": v["gguf"]["context_length"].as_u64(),
        "license": card["license"].as_str().or(card["license_name"].as_str()),
        "base_model": base,
        "languages": card["language"],
        "library": v["library_name"],
    })
}

fn basename(p: &str) -> &str {
    p.rsplit('/').next().unwrap_or(p)
}

fn group(files: Vec<RemoteFile>) -> Vec<Variant> {
    use std::collections::BTreeMap;
    let mut groups: BTreeMap<String, Vec<RemoteFile>> = BTreeMap::new();
    for f in files {
        let key = match store::parse_split(basename(&f.path)) {
            Some((prefix, _)) => {
                let dir = f.path.rsplit_once('/').map_or("", |(d, _)| d);
                format!("{dir}/{prefix}")
            }
            None => f.path.clone(),
        };
        groups.entry(key).or_default().push(f);
    }
    let mut out: Vec<Variant> = groups
        .into_iter()
        .map(|(key, mut remote)| {
            remote.sort_by(|a, b| a.path.cmp(&b.path));
            Variant {
                tag: quant_label(&key)
                    .unwrap_or_else(|| basename(&key).trim_end_matches(".gguf").to_string()),
                files: remote.iter().map(|r| r.path.clone()).collect(),
                size: remote.iter().map(|r| r.size).sum(),
                remote,
            }
        })
        .collect();
    // Some repos publish the same quant both whole and split; keep the one with fewest files.
    out.sort_by(|a, b| a.tag.cmp(&b.tag).then(a.files.len().cmp(&b.files.len())));
    out.dedup_by(|b, a| a.tag == b.tag);
    out.sort_by_key(|v| v.size);
    out
}

/// "Model-UD-Q4_K_M-00001-of-00002.gguf" → "model": the file name without
/// quant label and split suffix.
fn stem(path: &str) -> String {
    let base = basename(path).trim_end_matches(".gguf");
    let base = store::parse_split(&format!("{base}.gguf"))
        .map(|(p, _)| p.trim_end_matches(".gguf").to_string())
        .unwrap_or_else(|| base.to_string());
    let mut s = base.to_lowercase();
    if let Some(q) = quant_label(path) {
        s = s.replace(&q.to_lowercase(), "");
    }
    s.trim_matches(|c: char| c == '-' || c == '.' || c == '_')
        .to_string()
}

/// Drop helper models published next to the real ones: speculative-decoding
/// drafters ("dspark-…", "…-draft"), importance matrices, and other small
/// files whose name doesn't match the repo's main model.
fn drop_auxiliary(variants: Vec<Variant>) -> Vec<Variant> {
    let aux = |v: &Variant| {
        let n = basename(&v.files[0]).to_lowercase();
        ["dspark", "draft", "imatrix", "eagle"]
            .iter()
            .any(|k| n.contains(k))
    };
    let main: Vec<&Variant> = variants.iter().filter(|v| !aux(v)).collect();
    if main.is_empty() {
        return variants;
    }
    let mut counts: HashMap<String, usize> = HashMap::new();
    for v in &main {
        *counts.entry(stem(&v.files[0])).or_default() += 1;
    }
    let dominant = counts
        .into_iter()
        .max_by_key(|(_, n)| *n)
        .map(|(s, _)| s)
        .unwrap_or_default();
    let mut sizes: Vec<u64> = main
        .iter()
        .filter(|v| stem(&v.files[0]) == dominant)
        .map(|v| v.size)
        .collect();
    sizes.sort();
    let median = sizes.get(sizes.len() / 2).copied().unwrap_or(0);
    variants
        .into_iter()
        .filter(|v| !aux(v) && (stem(&v.files[0]) == dominant || v.size * 4 >= median))
        .collect()
}

/// Extract a quant label like `Q4_K_M`, `IQ4_XS`, `UD-Q4_K_XL`, `BF16` from a path.
pub fn quant_label(path: &str) -> Option<String> {
    let stem = basename(path).trim_end_matches(".gguf");
    let toks: Vec<&str> = stem.split(['-', '.']).collect();
    for (i, t) in toks.iter().enumerate().rev() {
        if is_quant(t) {
            let t = t.to_uppercase();
            if i > 0 && toks[i - 1].eq_ignore_ascii_case("ud") {
                return Some(format!("UD-{t}"));
            }
            return Some(t);
        }
    }
    // Quant may live in a directory name instead (e.g. `Q4_K_M/model-00001-of-00002`).
    path.split('/')
        .rev()
        .skip(1)
        .find(|d| is_quant(d))
        .map(|d| d.to_uppercase())
}

fn is_quant(t: &str) -> bool {
    let u = t.to_uppercase();
    let rest = ["IQ", "TQ", "Q", "BF", "FP", "F", "MXFP"]
        .iter()
        .find_map(|p| u.strip_prefix(p));
    match rest {
        Some(r) => {
            r.chars().next().is_some_and(|c| c.is_ascii_digit())
                && r.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
                && r.len() <= 8
        }
        None => false,
    }
}

/// Approximate bits per weight of a quantisation: measured from the file
/// size when the parameter count is known, else the nominal value.
pub fn bits_per_weight(tag: &str, size: u64, info: Option<&gguf::GgufInfo>) -> Option<f64> {
    let params = info.and_then(|i| i.get_u64("general.parameter_count"));
    if let Some(p) = params.filter(|p| *p > 0) {
        return Some(((size as f64 * 8.0 / p as f64) * 100.0).round() / 100.0);
    }
    let t = tag.to_uppercase();
    let t = t.trim_start_matches("UD-");
    let table: &[(&str, f64)] = &[
        ("IQ1_S", 1.56),
        ("IQ1_M", 1.75),
        ("IQ2_XXS", 2.06),
        ("IQ2_XS", 2.31),
        ("IQ2_S", 2.5),
        ("IQ2_M", 2.7),
        ("Q2_K", 2.96),
        ("IQ3_XXS", 3.06),
        ("IQ3_XS", 3.3),
        ("IQ3_S", 3.44),
        ("IQ3_M", 3.66),
        ("Q3_K_S", 3.41),
        ("Q3_K_M", 3.74),
        ("Q3_K_L", 4.03),
        ("IQ4_XS", 4.25),
        ("IQ4_NL", 4.5),
        ("Q4_0", 4.5),
        ("Q4_K_S", 4.37),
        ("Q4_K_M", 4.58),
        ("MXFP4", 4.25),
        ("Q4_1", 5.0),
        ("Q5_K_S", 5.21),
        ("Q5_K_M", 5.33),
        ("Q5_0", 5.5),
        ("Q6_K", 6.56),
        ("Q8_0", 8.5),
        ("F16", 16.0),
        ("BF16", 16.0),
        ("FP16", 16.0),
        ("F32", 32.0),
    ];
    table
        .iter()
        .find(|(k, _)| t.starts_with(k))
        .map(|(_, b)| *b)
}

/// The tag `pull` would choose when none is given.
pub fn default_tag(variants: &[Variant]) -> Option<&str> {
    pick(variants, None).map(|v| v.tag.as_str())
}

fn pick<'a>(variants: &'a [Variant], tag: Option<&str>) -> Option<&'a Variant> {
    match tag {
        Some(t) => {
            let t = t.to_uppercase();
            variants
                .iter()
                .find(|v| v.tag.to_uppercase() == t)
                .or_else(|| {
                    variants.iter().find(|v| {
                        v.tag.to_uppercase().ends_with(&t) || v.files[0].to_uppercase().contains(&t)
                    })
                })
        }
        None => PREFERRED
            .iter()
            .find_map(|p| variants.iter().find(|v| v.tag.eq_ignore_ascii_case(p)))
            .or_else(|| (variants.len() == 1).then(|| &variants[0]))
            // Fall back to the smallest variant that isn't a 1/2-bit quant.
            .or_else(|| {
                variants.iter().find(|v| {
                    !v.tag.starts_with("IQ1")
                        && !v.tag.starts_with("IQ2")
                        && !v.tag.starts_with("Q2")
                })
            })
            .or_else(|| variants.first()),
    }
}

fn pick_projector(p: &[Variant]) -> Option<&Variant> {
    ["F16", "BF16", "Q8_0", "F32"]
        .iter()
        .find_map(|t| p.iter().find(|v| v.files[0].to_uppercase().contains(t)))
        .or_else(|| p.first())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rf(p: &str, size: u64) -> RemoteFile {
        RemoteFile {
            path: p.into(),
            size,
            sha256: None,
        }
    }

    #[test]
    fn labels() {
        assert_eq!(
            quant_label("Qwen3-8B-Q4_K_M.gguf").as_deref(),
            Some("Q4_K_M")
        );
        assert_eq!(
            quant_label("Qwen3-8B-UD-Q4_K_XL.gguf").as_deref(),
            Some("UD-Q4_K_XL")
        );
        assert_eq!(quant_label("model.IQ4_XS.gguf").as_deref(), Some("IQ4_XS"));
        assert_eq!(
            quant_label("nomic-embed-text-v1.5.f16.gguf").as_deref(),
            Some("F16")
        );
        assert_eq!(
            quant_label("Q8_0/big-00001-of-00002.gguf").as_deref(),
            Some("Q8_0")
        );
        assert_eq!(quant_label("m-fp16.gguf").as_deref(), Some("FP16"));
        assert_eq!(
            quant_label("gpt-oss-20b-mxfp4.gguf").as_deref(),
            Some("MXFP4")
        );
    }

    #[test]
    fn grouping_and_picking() {
        let v = group(vec![
            rf("m-Q8_0.gguf", 8),
            rf("m-Q4_K_M.gguf", 4),
            rf("m-F16-00001-of-00002.gguf", 8),
            rf("m-F16-00002-of-00002.gguf", 8),
        ]);
        assert_eq!(v.len(), 3);
        let dup = group(vec![
            rf("m-Q8_0.gguf", 8),
            rf("m-Q8_0-00001-of-00002.gguf", 4),
            rf("m-Q8_0-00002-of-00002.gguf", 4),
        ]);
        assert_eq!(dup.len(), 1);
        assert_eq!(dup[0].files.len(), 1);
        let f16 = v.iter().find(|x| x.tag == "F16").unwrap();
        assert_eq!(f16.size, 16);
        assert_eq!(f16.files.len(), 2);
        assert_eq!(pick(&v, None).unwrap().tag, "Q4_K_M");
        assert_eq!(pick(&v, Some("q8_0")).unwrap().tag, "Q8_0");
        assert!(pick(&v, Some("Q3_K_S")).is_none());
    }

    #[test]
    fn auxiliary_models_are_hidden() {
        let v = drop_auxiliary(group(vec![
            rf("M-UD-Q4_K_M.gguf", 16_000),
            rf("M-UD-Q8_K_XL.gguf", 22_000),
            rf("M-UD-IQ1_S.gguf", 7_700),
            rf("dspark-M-Q8_0.gguf", 500),
            rf("dspark-M-Q8_0_Old.gguf", 400),
            rf("other-Q4_0.gguf", 300),
        ]));
        let tags: Vec<&str> = v.iter().map(|v| v.tag.as_str()).collect();
        assert_eq!(tags, ["UD-IQ1_S", "UD-Q4_K_M", "UD-Q8_K_XL"]);
        // Different names but similar sizes stay (e.g. renamed uploads).
        let w = drop_auxiliary(group(vec![
            rf("a-Q4_K_M.gguf", 100),
            rf("b-Q8_0.gguf", 180),
        ]));
        assert_eq!(w.len(), 2);
    }
}
