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
            401 | 403 => bail!(
                "access to {repo} denied; it may be gated. Accept its license on huggingface.co and set HF_TOKEN"
            ),
            404 => bail!("repository {repo} not found on Hugging Face"),
            s => bail!("Hugging Face returned HTTP {s} for {repo}"),
        }
    }

    /// All GGUF quantisations in a repo, plus available mmproj files.
    pub async fn variants(&self, repo: &str, rev: &str) -> Result<(Vec<Variant>, Vec<Variant>)> {
        let files: Vec<RemoteFile> = self
            .tree(repo, rev)
            .await?
            .into_iter()
            .filter(|e| e.kind == "file" && e.path.ends_with(".gguf"))
            .map(|e| RemoteFile {
                size: e.lfs.as_ref().map_or(e.size, |l| l.size),
                sha256: e.lfs.map(|l| l.oid),
                path: e.path,
            })
            .collect();
        if files.is_empty() {
            bail!("{repo} contains no .gguf files");
        }
        let (mmproj, weights): (Vec<_>, Vec<_>) = files.into_iter().partition(|f| {
            let base = basename(&f.path).to_lowercase();
            base.contains("mmproj") || base.contains("projector")
        });
        Ok((group(weights), group(mmproj)))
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
        let (variants, projectors) = self.variants(&repo, &rev).await?;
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
            format: "gguf".into(),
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
        let partial = dest.with_extension("gguf.partial");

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
}
