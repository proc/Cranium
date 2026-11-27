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
use std::path::{Path, PathBuf};
use std::time::Duration;
use tokio::io::AsyncWriteExt;

const API: &str = "https://api.github.com/repos/ggml-org/llama.cpp";
const DL: &str = "https://github.com/ggml-org/llama.cpp/releases/download";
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

pub fn build_number(build: &str) -> u64 {
    build.trim_start_matches('b').parse().unwrap_or(0)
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
    std::fs::write(&tmp, serde_json::to_vec(&Current { id: id.to_string() })?)?;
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

/// Remove old installs, keeping the active one and the newest others up to KEEP.
fn prune() {
    let active = current().map(|c| c.id);
    let mut kept = 0;
    for i in installed() {
        if Some(&i.id) == active.as_ref() || kept < KEEP - 1 {
            if Some(&i.id) != active.as_ref() {
                kept += 1;
            }
            continue;
        }
        let _ = std::fs::remove_dir_all(root().join(&i.id));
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
}

#[derive(Debug, Clone, Serialize)]
pub struct Available {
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
    Ok(reqwest::Client::builder()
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
        bail!("GitHub rate limit reached; try again in a few minutes");
    }
    Ok(r.error_for_status()?.json().await?)
}

/// The newest build on `channel` ("stable" or "latest") that has a binary for `backend`.
pub async fn resolve(channel: &str, backend: &str) -> Result<Available> {
    let http = client()?;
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
        build,
        channel: channel.into(),
        backend: backend.into(),
        asset,
        extra,
        release,
    })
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
    let id = format!("{}-{}", av.build, av.backend);
    let dir = root().join(&id);
    if let Some(i) = installed().into_iter().find(|i| i.id == id) {
        on(status(format!("{id} is already installed")));
        let i2 = activate(&i.id)?;
        on(status("success"));
        return Ok(i2);
    }
    let staging = root().join(format!(".{id}.partial"));
    let _ = std::fs::remove_dir_all(&staging);
    std::fs::create_dir_all(&staging)?;
    let http = client()?;

    for a in std::iter::once(&av.asset).chain(av.extra.iter()) {
        let file = root().join(format!(".{}", a.name));
        download(
            &http,
            &format!("{DL}/{}/{}", av.build, a.name),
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

    let rel = server.strip_prefix(&staging).unwrap().to_path_buf();
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::rename(&staging, &dir)?;
    let inst = Installed {
        id: id.clone(),
        build: av.build.clone(),
        backend: av.backend.clone(),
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
        assert_eq!(
            version_build("1.1.0-dev (build 12774, commit 171527522)"),
            Some(12774)
        );
    }
}
