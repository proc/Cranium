#![allow(non_snake_case)]
//! Cranium's own copy of llama.cpp: official prebuilt releases from
//! github.com/ggml-org/llama.cpp, installed under `~/.cranium/llama.cpp/`.
//!
//! llama.cpp publishes numbered builds (`b12816`, several a day) with binaries
//! for every platform/backend, plus stable releases (`v1.1.0`) that point at
//! one of those builds via `nightly-tag.txt`. Cranium follows either the
//! `stable` or the `latest` channel, verifies downloads against GitHub's
//! SHA-256 digests, test-runs the binary before switching, and keeps the
//! previous version for rollback.

use crate::config::{Config, home, which};
use anyhow::{Context, Result, anyhow, bail};
use futures::StreamExt;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Duration;
use tokio::io::AsyncWriteExt;

/// Where builds come from: `official` (ggml-org) or `unsloth` (unslothai's
/// fork: upstream builds plus their patch sets, tagged `b12776-mix-<hash>`).
pub const REPOS: &[(&str, &str)] = &[
    ("official", "ggml-org/llama.cpp"),
    ("unsloth", "unslothai/llama.cpp"),
];

fn repo_path(repo: &str) -> &'static str {
    REPOS
        .iter()
        .find(|(id, _)| *id == repo)
        .map_or("ggml-org/llama.cpp", |(_, p)| p)
}
fn api(repo: &str) -> String {
    format!("https://api.github.com/repos/{}", repo_path(repo))
}
fn dl(repo: &str) -> String {
    format!("https://github.com/{}/releases/download", repo_path(repo))
}
const SERVER: &str = if cfg!(windows) {
    "llama-server.exe"
} else {
    "llama-server"
};
/// Installed versions kept (current + rollback).
const KEEP: usize = 2;

pub fn root() -> PathBuf {
    home().join("llama.cpp")
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Installed {
    /// Folder name under `root()`, e.g. `b12774-metal`.
    pub id: String,
    pub build: String,
    pub backend: String,
    /// `official` or `unsloth`.
    #[serde(default = "official")]
    pub repo: String,
    /// The release file it came from.
    pub asset: String,
    /// Path of llama-server relative to the install folder.
    pub server: PathBuf,
    pub version: String,
    pub installed_at: chrono::DateTime<chrono::Utc>,
}

impl Installed {
    pub fn server_path(&self) -> PathBuf {
        root().join(&self.id).join(&self.server)
    }
    /// Numeric build number for ordering (`b12774` → 12774).
    pub fn number(&self) -> u64 {
        build_number(&self.build)
    }
}

fn official() -> String {
    "official".into()
}

/// Upstream build number of a tag: `b12774` / `b12776-mix-ef2df21` → 12774 / 12776.
pub fn build_number(build: &str) -> u64 {
    build
        .trim_start_matches('b')
        .split(|c: char| !c.is_ascii_digit())
        .next()
        .and_then(|n| n.parse().ok())
        .unwrap_or(0)
}

/// All installed versions, newest first.
pub fn installed() -> Vec<Installed> {
    let mut v: Vec<Installed> = std::fs::read_dir(root())
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| std::fs::read_to_string(e.path().join("cranium.json")).ok())
        .filter_map(|s| serde_json::from_str(&s).ok())
        .filter(|i: &Installed| i.server_path().is_file())
        .collect();
    v.sort_by(|a, b| {
        b.number()
            .cmp(&a.number())
            .then(b.installed_at.cmp(&a.installed_at))
    });
    v
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct Current {
    id: String,
    /// What was active before, kept for rollback.
    #[serde(default)]
    previous: Option<String>,
}

/// The active managed install, if any.
pub fn current() -> Option<Installed> {
    let c: Current =
        serde_json::from_str(&std::fs::read_to_string(root().join("current.json")).ok()?).ok()?;
    installed().into_iter().find(|i| i.id == c.id)
}

pub fn activate(id: &str) -> Result<Installed> {
    let i = installed()
        .into_iter()
        .find(|i| i.id == id)
        .with_context(|| format!("llama.cpp {id} isn't installed"))?;
    std::fs::create_dir_all(root())?;
    let tmp = root().join("current.json.tmp");
    let previous = current().map(|c| c.id).filter(|p| p != id);
    std::fs::write(
        &tmp,
        serde_json::to_vec(&Current {
            id: id.to_string(),
            previous,
        })?,
    )?;
    std::fs::rename(tmp, root().join("current.json"))?;
    Ok(i)
}

pub fn remove(id: &str) -> Result<()> {
    if current().is_some_and(|c| c.id == id) {
        bail!("{id} is the active version; switch to another first");
    }
    let dir = root().join(id);
    if !dir.join("cranium.json").is_file() {
        bail!("llama.cpp {id} isn't installed");
    }
    std::fs::remove_dir_all(dir)?;
    Ok(())
}

/// Remove old installs: keep the active version and the one that was active
/// before it (for rollback).
fn prune() {
    let c: Current = std::fs::read_to_string(root().join("current.json"))
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default();
    let mut keep: Vec<String> = vec![c.id.clone()];
    keep.extend(c.previous.clone());
    // Nothing recorded as previous (older installs): keep the newest other one.
    if keep.len() < KEEP
        && let Some(other) = installed().into_iter().find(|i| i.id != c.id)
    {
        keep.push(other.id);
    }
    for i in installed() {
        if !keep.contains(&i.id) {
            let _ = std::fs::remove_dir_all(root().join(&i.id));
        }
    }
}

// ---------- platforms & backends ----------

/// Backends offered on this platform (first = best default candidate order).
pub fn backends() -> Vec<&'static str> {
    if cfg!(target_os = "macos") {
        vec!["metal"]
    } else if cfg!(windows) {
        vec!["cuda-12", "cuda-13", "vulkan", "cpu", "rocm", "sycl"]
    } else {
        vec!["cuda-12", "cuda-13", "vulkan", "cpu", "rocm"]
    }
}

/// Pick a backend for this machine when set to `auto`.
pub fn auto_backend() -> &'static str {
    if cfg!(target_os = "macos") {
        "metal"
    } else if which("nvidia-smi").is_some() {
        "cuda-12"
    } else if cfg!(windows)
        || which("vulkaninfo").is_some()
        || std::path::Path::new("/usr/share/vulkan/icd.d").is_dir()
    {
        "vulkan"
    } else {
        "cpu"
    }
}

pub fn backend_for(cfg: &Config) -> String {
    match cfg.llama_backend.as_str() {
        "" | "auto" => auto_backend().to_string(),
        b => b.to_string(),
    }
}

fn arch() -> &'static str {
    if cfg!(target_arch = "aarch64") {
        "arm64"
    } else {
        "x64"
    }
}

/// Unsloth's Windows/Linux files: `app-<tag>-<windows|linux>-<arch>-<variant>.<ext>`;
/// macOS files use the official naming.
pub fn unsloth_asset_matches(name: &str, tag: &str, backend: &str) -> bool {
    if cfg!(target_os = "macos") {
        return asset_matches(name, tag, backend);
    }
    let os = if cfg!(windows) { "windows" } else { "linux" };
    let Some(rest) = name.strip_prefix(&format!("app-{tag}-{os}-{}-", arch())) else {
        return false;
    };
    let variant = rest.trim_end_matches(".tar.gz").trim_end_matches(".zip");
    match backend {
        "cpu" => variant == "cpu",
        "vulkan" => variant == "vulkan",
        // "portable" covers the widest range of GPUs. On Windows it does not
        // include the CUDA runtime; see `official_cudart`.
        "cuda-12" => variant == "cuda12-portable",
        "cuda-13" => variant == "cuda13-portable",
        _ => false,
    }
}

/// Does a release asset name (`llama-b123-bin-<platform>.<ext>`) fit this OS/arch/backend?
pub fn asset_matches(name: &str, build: &str, backend: &str) -> bool {
    let Some(rest) = name.strip_prefix(&format!("llama-{build}-bin-")) else {
        return false;
    };
    let rest = rest.trim_end_matches(".tar.gz").trim_end_matches(".zip");
    let arch = arch();
    if cfg!(target_os = "macos") {
        return rest == format!("macos-{arch}");
    }
    let os = if cfg!(windows) { "win-" } else { "ubuntu-" };
    let Some(mid) = rest.strip_prefix(os).and_then(|r| r.strip_suffix(arch)) else {
        return false;
    };
    let mid = mid.trim_end_matches('-');
    match backend {
        "cpu" => mid == "cpu" || mid.is_empty(),
        "cuda-12" => mid.starts_with("cuda-12."),
        "cuda-13" => mid.starts_with("cuda-13."),
        "vulkan" => mid == "vulkan",
        "rocm" => mid.starts_with("rocm-"),
        "sycl" => mid == "sycl" || mid == "sycl-fp16",
        _ => false,
    }
}

// ---------- releases ----------

#[derive(Debug, Clone, Deserialize)]
struct GhRelease {
    tag_name: String,
    #[serde(default)]
    prerelease: bool,
    #[serde(default)]
    assets: Vec<GhAsset>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct GhAsset {
    pub name: String,
    pub size: u64,
    #[serde(default)]
    pub digest: Option<String>,
    /// Set when the file lives in a different release than the build itself.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub browser_download_url: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Available {
    pub repo: String,
    pub build: String,
    pub channel: String,
    pub backend: String,
    pub asset: GhAsset,
    /// Extra runtime files some backends need (CUDA runtime on Windows/Linux).
    pub extra: Option<GhAsset>,
    /// Stable release name (e.g. `v1.1.0`) when on the stable channel.
    pub release: Option<String>,
}

fn client() -> Result<reqwest::Client> {
    let mut headers = reqwest::header::HeaderMap::new();
    // Optional: a GitHub token raises the API limit (60 requests/hour anonymously).
    if let Some(t) = std::env::var("GITHUB_TOKEN")
        .ok()
        .or_else(|| std::env::var("GH_TOKEN").ok())
        .filter(|t| !t.is_empty())
        && let Ok(v) = format!("Bearer {t}").parse()
    {
        headers.insert(reqwest::header::AUTHORIZATION, v);
    }
    Ok(reqwest::Client::builder()
        .default_headers(headers)
        .user_agent(concat!("cranium/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(Duration::from_secs(15))
        .build()?)
}

async fn gh<T: serde::de::DeserializeOwned>(http: &reqwest::Client, url: &str) -> Result<T> {
    let r = http
        .get(url)
        .header("accept", "application/vnd.github+json")
        .send()
        .await?;
    if r.status() == reqwest::StatusCode::FORBIDDEN || r.status().as_u16() == 429 {
        bail!(
            "GitHub's API limit was reached (60 requests/hour without a token); try again later, or set GITHUB_TOKEN"
        );
    }
    Ok(r.error_for_status()?.json().await?)
}

/// The newest build on `channel` ("stable" or "latest") that has a binary for `backend`.
pub async fn resolve(repo: &str, channel: &str, backend: &str) -> Result<Available> {
    let http = client()?;
    if repo == "unsloth" {
        return resolve_unsloth(&http, channel, backend).await;
    }
    let (API, DL) = (api(repo), dl(repo));
    let (build, release) = match channel {
        b if b.starts_with('b') && b[1..].chars().all(|c| c.is_ascii_digit()) => {
            (b.to_string(), None)
        }
        "latest" => {
            let list: Vec<GhRelease> = gh(&http, &format!("{API}/releases?per_page=15")).await?;
            // The newest build may still be uploading assets: take the first that has ours.
            let r = list
                .iter()
                .filter(|r| r.tag_name.starts_with('b'))
                .find(|r| {
                    r.assets
                        .iter()
                        .any(|a| asset_matches(&a.name, &r.tag_name, backend))
                })
                .ok_or_else(|| {
                    anyhow!("no recent llama.cpp build has a {backend} binary for this platform")
                })?;
            (r.tag_name.clone(), None)
        }
        _ => {
            let r: GhRelease = gh(&http, &format!("{API}/releases/latest")).await?;
            let tag = if r.tag_name.starts_with('b') {
                r.tag_name.clone()
            } else {
                // Stable releases point at a build via nightly-tag.txt.
                let t = http
                    .get(format!("{DL}/{}/nightly-tag.txt", r.tag_name))
                    .send()
                    .await?
                    .error_for_status()?
                    .text()
                    .await?;
                t.trim().to_string()
            };
            (tag, Some(r.tag_name))
        }
    };
    let rel: GhRelease = gh(&http, &format!("{API}/releases/tags/{build}")).await?;
    let asset = rel
        .assets
        .iter()
        .find(|a| asset_matches(&a.name, &build, backend))
        .cloned()
        .ok_or_else(|| anyhow!("llama.cpp {build} has no {backend} binary for this platform"))?;
    // CUDA builds need the CUDA runtime DLLs/libs, published separately.
    let extra = if backend.starts_with("cuda") {
        let cuda = asset
            .name
            .split("-bin-")
            .nth(1)
            .unwrap_or("")
            .trim_end_matches(".zip")
            .trim_end_matches(".tar.gz")
            .to_string();
        rel.assets
            .iter()
            .find(|a| a.name.starts_with("cudart-") && a.name.contains(&cuda))
            .cloned()
    } else {
        None
    };
    let _ = rel.prerelease;
    Ok(Available {
        repo: repo.into(),
        build,
        channel: channel.into(),
        backend: backend.into(),
        asset,
        extra,
        release,
    })
}

/// Unsloth publishes one release per patch set (`b12776-mix-<hash>`); every
/// release is a "stable" mix of an approved upstream build, so channels map
/// to the newest release (or a specific tag).
async fn resolve_unsloth(
    http: &reqwest::Client,
    channel: &str,
    backend: &str,
) -> Result<Available> {
    let API = api("unsloth");
    let rel: GhRelease = if channel.starts_with('b') {
        gh(http, &format!("{API}/releases/tags/{channel}")).await?
    } else {
        let list: Vec<GhRelease> = gh(http, &format!("{API}/releases?per_page=10")).await?;
        list.into_iter()
            .filter(|r| !r.prerelease)
            .find(|r| {
                r.assets
                    .iter()
                    .any(|a| unsloth_asset_matches(&a.name, &r.tag_name, backend))
            })
            .ok_or_else(|| {
                anyhow!(
                    "no recent Unsloth llama.cpp release has a {backend} build for this platform"
                )
            })?
    };
    let asset = rel
        .assets
        .iter()
        .find(|a| unsloth_asset_matches(&a.name, &rel.tag_name, backend))
        .cloned()
        .ok_or_else(|| {
            anyhow!(
                "Unsloth llama.cpp {} has no {backend} build for this platform",
                rel.tag_name
            )
        })?;
    let extra = if cfg!(windows) && backend.starts_with("cuda") {
        Some(official_cudart(http, build_number(&rel.tag_name), backend).await?)
    } else {
        None
    };
    Ok(Available {
        repo: "unsloth".into(),
        build: rel.tag_name.clone(),
        channel: channel.into(),
        backend: backend.into(),
        asset,
        extra,
        release: Some(format!("upstream b{}", build_number(&rel.tag_name))),
    })
}

/// Unsloth's Windows CUDA bundles leave out cudart/cuBLAS (Unsloth Studio gets
/// them from PyTorch's wheels); without them llama.cpp silently runs on the
/// CPU. Take the runtime from the official release of the same upstream
/// build, or the newest one, as official CUDA builds do.
async fn official_cudart(http: &reqwest::Client, build: u64, backend: &str) -> Result<GhAsset> {
    let API = api("official");
    // `cuda-13` → `cudart-llama-bin-win-cuda-13.5-x64.zip`
    let wanted = |a: &GhAsset| {
        a.name.starts_with("cudart-")
            && a.name.contains(&format!("-win-{backend}."))
            && a.name.ends_with(&format!("-{}.zip", arch()))
    };
    let mut tried = vec![];
    for url in [
        format!("{API}/releases/tags/b{build}"),
        format!("{API}/releases/latest"),
    ] {
        let Ok(rel) = gh::<GhRelease>(http, &url).await else {
            continue;
        };
        if let Some(a) = rel.assets.iter().find(|a| wanted(a)) {
            let mut a = a.clone();
            a.browser_download_url =
                Some(format!("{}/{}/{}", dl("official"), rel.tag_name, a.name));
            return Ok(a);
        }
        tried.push(rel.tag_name);
    }
    bail!(
        "couldn't find the {backend} runtime (cudart) for Unsloth's build in llama.cpp releases {}; \
         without it llama.cpp would run on the CPU only",
        tried.join(", ")
    )
}

/// Is `av` newer than what's installed for the same source and backend?
pub fn is_update(av: &Available, current: Option<&Installed>) -> bool {
    match current {
        Some(c) if c.repo == av.repo && c.backend == av.backend => {
            build_number(&av.build) > c.number()
                || (av.repo == "unsloth"
                    && av.build != c.build
                    && build_number(&av.build) >= c.number())
        }
        // Different source/backend selected (or nothing installed): offer it.
        _ => true,
    }
}

// ---------- install ----------

#[derive(Debug, Clone, Serialize)]
pub struct Progress {
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completed: Option<u64>,
}

fn status(s: impl Into<String>) -> Progress {
    Progress {
        status: s.into(),
        total: None,
        completed: None,
    }
}

/// Download, verify, unpack, test and activate a build.
pub async fn install(av: &Available, mut on: impl FnMut(Progress)) -> Result<Installed> {
    let id = if av.repo == "official" {
        format!("{}-{}", av.build, av.backend)
    } else {
        format!("{}-{}-{}", av.repo, av.build, av.backend)
    };
    let dir = root().join(&id);
    if let Some(i) = installed().into_iter().find(|i| i.id == id) {
        if sees_gpu(&i.server_path(), &av.backend).await {
            on(status(format!("{id} is already installed")));
            let i2 = activate(&i.id)?;
            on(status("success"));
            return Ok(i2);
        }
        // E.g. an Unsloth CUDA build installed before Cranium added its runtime.
        on(status(format!("{id} can't use the GPU; reinstalling")));
    }
    let staging = root().join(format!(".{id}.partial"));
    let _ = std::fs::remove_dir_all(&staging);
    std::fs::create_dir_all(&staging)?;
    let http = client()?;

    for a in std::iter::once(&av.asset).chain(av.extra.iter()) {
        let file = root().join(format!(".{}", a.name));
        let url = a
            .browser_download_url
            .clone()
            .unwrap_or_else(|| format!("{}/{}/{}", dl(&av.repo), av.build, a.name));
        download(
            &http,
            &url,
            &file,
            a,
            &mut on,
        )
        .await?;
        on(status(format!("unpacking {}", a.name)));
        let (file2, staging2, name) = (file.clone(), staging.clone(), a.name.clone());
        tokio::task::spawn_blocking(move || extract(&file2, &staging2, &name)).await??;
        let _ = std::fs::remove_file(&file);
    }

    // Find llama-server (archives keep a top-level folder) and put any extra
    // runtime libraries (CUDA) next to it.
    let server = find_file(&staging, SERVER)
        .with_context(|| format!("{SERVER} not found in {}", av.asset.name))?;
    let bin_dir = server.parent().unwrap().to_path_buf();
    if av.extra.is_some() {
        for f in walk_files(&staging) {
            if f.parent() != Some(bin_dir.as_path()) {
                let _ = std::fs::rename(&f, bin_dir.join(f.file_name().unwrap()));
            }
        }
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        for f in walk_files(&bin_dir) {
            if let Ok(m) = f.metadata()
                && m.permissions().mode() & 0o111 == 0
                && f.file_name()
                    .is_some_and(|n| n.to_string_lossy().starts_with("llama-"))
            {
                let _ = std::fs::set_permissions(&f, std::fs::Permissions::from_mode(0o755));
            }
        }
    }

    on(status("checking the new llama-server runs"));
    let version = probe_version(&server)
        .await
        .with_context(|| format!("{} didn't start on this machine", av.asset.name))?;
    if !sees_gpu(&server, &av.backend).await {
        let _ = std::fs::remove_dir_all(&staging);
        bail!(
            "{} runs, but its {} backend found no GPU (missing driver or runtime libraries?), \
             so models would run on the CPU only. Try another backend.",
            av.asset.name,
            av.backend
        );
    }

    let rel = server.strip_prefix(&staging).unwrap().to_path_buf();
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::rename(&staging, &dir)?;
    let inst = Installed {
        id: id.clone(),
        build: av.build.clone(),
        backend: av.backend.clone(),
        repo: av.repo.clone(),
        asset: av.asset.name.clone(),
        server: rel,
        version,
        installed_at: chrono::Utc::now(),
    };
    std::fs::write(dir.join("cranium.json"), serde_json::to_vec_pretty(&inst)?)?;
    activate(&id)?;
    prune();
    on(status("success"));
    Ok(inst)
}

async fn download(
    http: &reqwest::Client,
    url: &str,
    dest: &Path,
    a: &GhAsset,
    on: &mut impl FnMut(Progress),
) -> Result<()> {
    on(Progress {
        status: format!("downloading {}", a.name),
        total: Some(a.size),
        completed: Some(0),
    });
    let resp = http.get(url).send().await?.error_for_status()?;
    let mut out = tokio::fs::File::create(dest).await?;
    let mut hasher = Sha256::new();
    let mut done = 0u64;
    let mut last = std::time::Instant::now();
    let mut body = resp.bytes_stream();
    while let Some(chunk) = body.next().await {
        let chunk = chunk?;
        hasher.update(&chunk);
        out.write_all(&chunk).await?;
        done += chunk.len() as u64;
        if last.elapsed() > Duration::from_millis(150) {
            on(Progress {
                status: format!("downloading {}", a.name),
                total: Some(a.size),
                completed: Some(done),
            });
            last = std::time::Instant::now();
        }
    }
    out.flush().await?;
    on(Progress {
        status: format!("downloading {}", a.name),
        total: Some(a.size),
        completed: Some(done),
    });
    let got = hex::encode(hasher.finalize());
    match a.digest.as_deref().and_then(|d| d.strip_prefix("sha256:")) {
        Some(want) if want != got => {
            let _ = tokio::fs::remove_file(dest).await;
            bail!(
                "checksum mismatch for {} — the download was corrupted or tampered with",
                a.name
            )
        }
        Some(_) => on(status(format!("verified {} (sha256)", a.name))),
        None => on(status(format!(
            "{} has no published checksum; verified it runs instead",
            a.name
        ))),
    }
    Ok(())
}

fn extract(file: &Path, into: &Path, name: &str) -> Result<()> {
    let f = std::fs::File::open(file)?;
    if name.ends_with(".zip") {
        let mut z = zip::ZipArchive::new(f)?;
        for i in 0..z.len() {
            let mut e = z.by_index(i)?;
            let Some(rel) = e.enclosed_name() else {
                continue;
            }; // rejects ../ paths
            let out = into.join(rel);
            if e.is_dir() {
                std::fs::create_dir_all(&out)?;
                continue;
            }
            if let Some(p) = out.parent() {
                std::fs::create_dir_all(p)?;
            }
            let mut w = std::fs::File::create(&out)?;
            std::io::copy(&mut e, &mut w)?;
        }
    } else {
        let mut t = tar::Archive::new(flate2::read::GzDecoder::new(f));
        t.set_preserve_permissions(true);
        // `unpack` refuses entries that escape the target directory.
        t.unpack(into)?;
    }
    Ok(())
}

fn walk_files(dir: &Path) -> Vec<PathBuf> {
    let mut out = vec![];
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).into_iter().flatten().flatten() {
            let p = e.path();
            match e.file_type() {
                Ok(t) if t.is_dir() => stack.push(p),
                Ok(_) => out.push(p),
                Err(_) => {}
            }
        }
    }
    out
}

fn find_file(dir: &Path, name: &str) -> Option<PathBuf> {
    let mut hits: Vec<PathBuf> = walk_files(dir)
        .into_iter()
        .filter(|p| p.file_name().is_some_and(|n| n == name))
        .collect();
    hits.sort_by_key(|p| p.components().count());
    hits.into_iter().next()
}

/// `llama-server --version` → "1.1.0-dev (build 12774, commit 171527522)".
pub async fn probe_version(bin: &Path) -> Result<String> {
    let out = tokio::time::timeout(
        Duration::from_secs(20),
        crate::process::tokio_command(bin)
            .arg("--version")
            .stdin(std::process::Stdio::null())
            .output(),
    )
    .await
    .context("timed out")??;
    let text =
        String::from_utf8_lossy(&out.stderr).into_owned() + &String::from_utf8_lossy(&out.stdout);
    let line = text
        .lines()
        .find(|l| l.starts_with("version:"))
        .map(|l| l.trim_start_matches("version:").trim().to_string());
    match line {
        Some(v) if out.status.success() => Ok(v),
        _ => bail!(
            "{}",
            text.lines().rev().take(3).collect::<Vec<_>>().join(" | ")
        ),
    }
}

/// Does a GPU build actually reach a GPU? A backend whose libraries fail to
/// load (e.g. CUDA without cudart) leaves llama.cpp quietly on the CPU.
/// CPU builds, and probes that can't run at all, count as fine.
pub async fn sees_gpu(bin: &Path, backend: &str) -> bool {
    if backend == "cpu" {
        return true;
    }
    let bin = bin.to_path_buf();
    tokio::task::spawn_blocking(move || crate::gpu::probe(&bin))
        .await
        .ok()
        .flatten()
        .is_none_or(|d| !d.is_empty())
}

/// Build number from a `--version` string ("… (build 12774, …)").
pub fn version_build(v: &str) -> Option<u64> {
    v.split("build ")
        .nth(1)?
        .split(|c: char| !c.is_ascii_digit())
        .next()?
        .parse()
        .ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn asset_matching() {
        let b = "b12816";
        if cfg!(target_os = "macos") {
            let a = format!("llama-{b}-bin-macos-{}.tar.gz", arch());
            assert!(asset_matches(&a, b, "metal"));
            assert!(!asset_matches(
                "llama-b12816-bin-win-cpu-x64.zip",
                b,
                "metal"
            ));
        }
        assert!(!asset_matches(
            "cudart-llama-bin-win-cuda-12.4-x64.zip",
            b,
            "cuda-12"
        ));
        assert!(
            !asset_matches("llama-b12815-bin-macos-arm64.tar.gz", b, "metal"),
            "wrong build"
        );
        assert_eq!(build_number("b12774"), 12774);
        assert_eq!(build_number("b12776-mix-ef2df21"), 12776);
        if !cfg!(target_os = "macos") {
            let os = if cfg!(windows) { "windows" } else { "linux" };
            let ext = if cfg!(windows) { "zip" } else { "tar.gz" };
            let t = "b12776-mix-ef2df21";
            assert!(unsloth_asset_matches(
                &format!("app-{t}-{os}-{}-vulkan.{ext}", arch()),
                t,
                "vulkan"
            ));
            assert!(unsloth_asset_matches(
                &format!("app-{t}-{os}-{}-cuda12-portable.{ext}", arch()),
                t,
                "cuda-12"
            ));
            assert!(!unsloth_asset_matches(
                &format!("app-{t}-{os}-{}-cuda12-older.{ext}", arch()),
                t,
                "cuda-12"
            ));
        } else {
            assert!(unsloth_asset_matches(
                &format!("llama-b12776-mix-ef2df21-bin-macos-{}.tar.gz", arch()),
                "b12776-mix-ef2df21",
                "metal"
            ));
        }
        assert_eq!(
            version_build("1.1.0-dev (build 12774, commit 171527522)"),
            Some(12774)
        );
    }
}

/// Speculative decoding types a llama-server binary supports (from its
/// `--help`), cached per binary.
pub fn spec_types(bin: &Path) -> Vec<String> {
    static CACHE: std::sync::LazyLock<
        std::sync::Mutex<HashMap<(PathBuf, Option<std::time::SystemTime>), Vec<String>>>,
    > = std::sync::LazyLock::new(Default::default);
    let key = (
        bin.to_path_buf(),
        std::fs::metadata(bin).and_then(|m| m.modified()).ok(),
    );
    if let Some(v) = CACHE.lock().unwrap().get(&key) {
        return v.clone();
    }
    let types = crate::process::command(bin)
        .arg("--help")
        .output()
        .map(|o| parse_spec_types(&String::from_utf8_lossy(&o.stdout)))
        .unwrap_or_default();
    CACHE.lock().unwrap().insert(key, types.clone());
    types
}

/// Does this llama-server accept `flag` (per its `--help`)? Cached per binary.
pub fn has_flag(bin: &Path, flag: &str) -> bool {
    static CACHE: std::sync::LazyLock<
        std::sync::Mutex<HashMap<(PathBuf, Option<std::time::SystemTime>), std::sync::Arc<str>>>,
    > = std::sync::LazyLock::new(Default::default);
    let key = (
        bin.to_path_buf(),
        std::fs::metadata(bin).and_then(|m| m.modified()).ok(),
    );
    let cached = CACHE.lock().unwrap().get(&key).cloned();
    let help = cached.unwrap_or_else(|| {
        let text: std::sync::Arc<str> = crate::process::command(bin)
            .arg("--help")
            .output()
            .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
            .unwrap_or_default()
            .into();
        CACHE.lock().unwrap().insert(key, text.clone());
        text
    });
    help_has_flag(&help, flag)
}

/// `flag` appears as an option name in `--help` output (not just in prose).
fn help_has_flag(help: &str, flag: &str) -> bool {
    help.lines().any(|l| {
        let l = l.trim_start();
        l.starts_with('-')
            && l.split("  ")
                .next()
                .unwrap_or("")
                .split([',', ' '])
                .any(|w| w == flag)
    })
}

/// Flags for llama-server's prompt cache: `--cache-prompt`/`--no-cache-prompt`
/// and `--cache-reuse N`. `supports` says whether the build has a flag; flags
/// the user already passes themselves (`user_args`) are left to them.
pub fn prompt_cache_args(
    cache_prompt: bool,
    cache_reuse: u32,
    supports: impl Fn(&str) -> bool,
    user_args: &[&str],
) -> Vec<String> {
    let user = |names: &[&str]| user_args.iter().any(|a| names.contains(a));
    let mut out = vec![];
    let user_prompt = user(&["--cache-prompt", "--no-cache-prompt"]);
    if !user_prompt {
        let flag = if cache_prompt { "--cache-prompt" } else { "--no-cache-prompt" };
        if supports(flag) {
            out.push(flag.to_string());
        }
    }
    // Reuse works on the prompt cache, so it's pointless (and rejected) without it.
    let cache_on = cache_prompt && !user_args.contains(&"--no-cache-prompt");
    if cache_on && cache_reuse > 0 && !user(&["--cache-reuse"]) && supports("--cache-reuse") {
        out.extend(["--cache-reuse".to_string(), cache_reuse.to_string()]);
    }
    out
}

fn parse_spec_types(help: &str) -> Vec<String> {
    help.lines()
        .find_map(|l| l.trim_start().strip_prefix("--spec-type "))
        .map(|rest| {
            rest.split_whitespace()
                .next()
                .unwrap_or("")
                .split(',')
                .map(str::to_string)
                .filter(|s| !s.is_empty())
                .collect()
        })
        .unwrap_or_default()
}

#[cfg(test)]
mod spec_tests {
    #[test]
    fn spec_types_from_help() {
        let help = "--spec-draft-model, -md FNAME\n--spec-type none,draft-simple,draft-mtp,ngram-mod,ngram-cache\n        comma-separated list\n";
        let t = super::parse_spec_types(help);
        assert!(t.contains(&"draft-mtp".to_string()));
        assert!(t.contains(&"ngram-mod".to_string()));
        assert!(super::parse_spec_types("--port N").is_empty());

        let help = "--cache-prompt, --no-cache-prompt       whether to enable prompt caching (default: enabled)\n\
                    --cache-reuse N                         min chunk size, requires --fake-flag\n\
                    -cram, --cache-ram N|auto               set the maximum cache size\n";
        for f in ["--cache-prompt", "--no-cache-prompt", "--cache-reuse", "-cram", "--cache-ram"] {
            assert!(super::help_has_flag(help, f), "{f}");
        }
        assert!(!super::help_has_flag(help, "--fake-flag"));
        assert!(!super::help_has_flag(help, "--cache"));

        let all = |_: &str| true;
        let args = super::prompt_cache_args;
        assert_eq!(args(true, 256, all, &[]), ["--cache-prompt", "--cache-reuse", "256"]);
        assert_eq!(args(true, 0, all, &[]), ["--cache-prompt"]);
        assert_eq!(args(false, 256, all, &[]), ["--no-cache-prompt"]);
        // The user's own flags win.
        assert_eq!(args(true, 256, all, &["--cache-reuse", "64"]), ["--cache-prompt"]);
        assert!(args(true, 256, all, &["--no-cache-prompt"]).is_empty());
        assert_eq!(args(false, 256, all, &["--cache-prompt"]), Vec::<String>::new());
        // Old builds without the flags.
        assert_eq!(
            super::prompt_cache_args(true, 256, |f| f == "--cache-reuse", &[]),
            ["--cache-reuse", "256"]
        );
        assert!(super::prompt_cache_args(true, 256, |_| false, &[]).is_empty());
    }
}
