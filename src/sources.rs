//! Use models other apps already downloaded, without copying them.
//!
//! * **Ollama** stores GGUF blobs under `~/.ollama/models/blobs`, described by
//!   OCI-style manifests. Each becomes `ollama/<name>:<tag>`, with Ollama's
//!   default parameters and system prompt carried over.
//! * **LM Studio** keeps plain `.gguf` files under its models folder. Each
//!   becomes `lmstudio/<publisher>/<file>`.
//!
//! Imported manifests point at the original files. Removing one in Cranium
//! hides it; the files are never touched.

use crate::config::Config;
use crate::gguf;
use crate::store::{self, Details, Manifest, ModelParams, Store};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

pub const OLLAMA: &str = "ollama";
pub const LMSTUDIO: &str = "lmstudio";
pub const OMLX: &str = "omlx";

/// Source prefixes of imported (not owned) models.
const IMPORTED: [&str; 3] = ["ollama:", "lmstudio:", "omlx:"];

#[derive(Debug, Default, Serialize)]
pub struct SyncReport {
    pub added: Vec<String>,
    pub removed: Vec<String>,
    pub sources: Vec<SourceInfo>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SourceInfo {
    pub id: &'static str,
    pub name: &'static str,
    pub path: Option<PathBuf>,
    pub enabled: bool,
    pub found: usize,
    /// Models in that folder llama.cpp can't run (e.g. MLX safetensors).
    pub skipped: usize,
}

struct Found {
    name: String,
    source: String,
    files: Vec<PathBuf>,
    mmproj: Option<PathBuf>,
    digest: String,
    params: ModelParams,
    /// `gguf` or `mlx`.
    format: &'static str,
}

/// A Hugging Face config's context window. Most use `max_position_embeddings`;
/// some (Inkling) only give `model_max_length`.
pub fn hf_context_length(text: &Value) -> Option<u64> {
    ["max_position_embeddings", "model_max_length", "max_sequence_length", "seq_length"]
        .iter()
        .find_map(|k| text[*k].as_u64())
}

pub fn ollama_dir() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("OLLAMA_MODELS") {
        return Some(PathBuf::from(p));
    }
    let p = dirs::home_dir()?.join(".ollama").join("models");
    p.is_dir().then_some(p)
}

pub fn lmstudio_dir() -> Option<PathBuf> {
    let home = dirs::home_dir()?;
    // Newer LM Studio records the folder in ~/.lmstudio/settings.json.
    for settings in [
        home.join(".lmstudio/settings.json"),
        home.join(".cache/lm-studio/settings.json"),
    ] {
        if let Ok(s) = std::fs::read_to_string(&settings)
            && let Ok(v) = serde_json::from_str::<Value>(&s)
            && let Some(p) = v.get("downloadsFolder").and_then(Value::as_str)
        {
            let p = PathBuf::from(p);
            if p.is_dir() {
                return Some(p);
            }
        }
    }
    [
        home.join(".lmstudio/models"),
        home.join(".cache/lm-studio/models"),
    ]
    .into_iter()
    .find(|p| p.is_dir())
}

/// Bring imported manifests in line with what's on disk.
pub fn sync(store: &Store, cfg: &Config) -> Result<SyncReport> {
    let hidden = hidden();
    let mut report = SyncReport::default();
    let mut found: Vec<Found> = vec![];

    let od = ollama_dir();
    let (mut n, mut skipped) = (0, 0);
    if cfg.import_ollama
        && let Some(dir) = &od
    {
        for f in scan_ollama(dir) {
            match f {
                Some(f) => {
                    n += 1;
                    found.push(f);
                }
                None => skipped += 1,
            }
        }
    }
    report.sources.push(SourceInfo {
        id: OLLAMA,
        name: "Ollama",
        path: od,
        enabled: cfg.import_ollama,
        found: n,
        skipped,
    });

    let ld = lmstudio_dir();
    let (mut n, mut skipped) = (0, 0);
    if cfg.import_lmstudio
        && let Some(dir) = &ld
    {
        let (models, other) = scan_lmstudio(dir, cfg);
        n = models.len();
        skipped = other;
        found.extend(models);
    }
    report.sources.push(SourceInfo {
        id: LMSTUDIO,
        name: "LM Studio",
        path: ld.clone(),
        enabled: cfg.import_lmstudio,
        found: n,
        skipped,
    });

    let od = omlx_dirs();
    let (mut n, mut skipped) = (0, 0);
    if cfg.import_omlx && crate::mlx::SUPPORTED && !od.is_empty() {
        // Folders that are really LM Studio's (oMLX often symlinks them) are imported once, as LM Studio models.
        let lms_root = if cfg.import_lmstudio {
            ld.as_ref().and_then(|d| d.canonicalize().ok())
        } else {
            None
        };
        let (models, other) = scan_omlx(&od, lms_root.as_deref(), cfg);
        n = models.len();
        skipped = other;
        found.extend(models);
    }
    report.sources.push(SourceInfo {
        id: OMLX,
        name: "oMLX",
        path: od.first().cloned(),
        enabled: cfg.import_omlx,
        found: n,
        skipped,
    });

    let existing = store.list()?;
    let wanted: HashSet<&str> = found.iter().map(|f| f.name.as_str()).collect();

    // Drop imports whose files are gone (or whose source was switched off).
    for m in &existing {
        let imported = is_imported(m);
        if imported && !wanted.contains(m.name.as_str()) {
            store.forget(&m.name)?;
            report.removed.push(m.name.clone());
        }
    }

    for f in found {
        if hidden.contains(&f.name) {
            continue;
        }
        // Unchanged → keep (preserves any customisation the user made).
        if let Some(m) = existing
            .iter()
            .find(|m| m.name == f.name && m.digest == f.digest)
        {
            // Imported before we remembered what the model came with.
            if m.defaults.is_none() && !f.params.is_empty() {
                let mut m = m.clone();
                m.defaults = Some(f.params.clone());
                let _ = store.save(&m);
            }
            continue;
        }
        let (details, size) = if f.format == "mlx" {
            match mlx_info(&f.files[0]) {
                Some(mut i) => {
                    i.details.vision = crate::mlx::takes_images(
                        cfg,
                        i.details.vision,
                        i.details.architecture.as_deref(),
                    );
                    (i.details, i.size)
                }
                None => continue,
            }
        } else {
            let info = match gguf::read(&f.files[0]) {
                Ok(i) => i,
                Err(e) => {
                    tracing::debug!("skipping {}: {e}", f.name);
                    continue;
                }
            };
            let size = f
                .files
                .iter()
                .chain(f.mmproj.iter())
                .filter_map(|p| p.metadata().ok())
                .map(|m| m.len())
                .sum();
            (Details::from_gguf(&info, f.mmproj.is_some()), size)
        };
        let created_at = f.files[0]
            .metadata()
            .and_then(|m| m.modified())
            .map(chrono::DateTime::<chrono::Utc>::from)
            .unwrap_or_else(|_| chrono::Utc::now());
        let m = Manifest {
            name: f.name.clone(),
            source: f.source,
            details,
            format: f.format.into(),
            files: f.files,
            mmproj: f.mmproj,
            size,
            digest: f.digest,
            created_at,
            defaults: (!f.params.is_empty()).then(|| f.params.clone()),
            params: f.params,
        };
        if let Err(e) = store.save(&m) {
            tracing::warn!("could not import {}: {e}", m.name);
            continue;
        }
        report.added.push(m.name);
    }
    refresh_mlx_vision(store, cfg);
    Ok(report)
}

/// Image input for MLX models follows the runtime (mlx-vlm yes, mlx-lm no), which can
/// change after a model was added, e.g. when mlx-vlm gets installed.
fn refresh_mlx_vision(store: &Store, cfg: &Config) {
    for mut m in store.list().unwrap_or_default() {
        if !m.is_mlx() {
            continue;
        }
        let tower = m.files.first().is_some_and(|d| crate::mlx::has_vision_tower(d));
        let v = crate::mlx::takes_images(cfg, tower, m.details.architecture.as_deref());
        if v != m.details.vision {
            m.details.vision = v;
            let _ = store.save(&m);
        }
    }
}

// ---------- Ollama ----------

#[derive(Deserialize)]
struct OllamaManifest {
    layers: Vec<OllamaLayer>,
}

#[derive(Deserialize)]
struct OllamaLayer {
    #[serde(rename = "mediaType")]
    media_type: String,
    digest: String,
}

/// `Some(model)` for runnable GGUF models, `None` for ones we can't use.
fn scan_ollama(root: &Path) -> Vec<Option<Found>> {
    let manifests = root.join("manifests");
    let mut out = vec![];
    // manifests/<registry>/<namespace>/<model>/<tag>
    for path in walk(&manifests, 4) {
        let Ok(rel) = path.strip_prefix(&manifests) else {
            continue;
        };
        let parts: Vec<String> = rel
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect();
        if parts.len() != 4 {
            continue;
        }
        let (registry, namespace, model, tag) = (&parts[0], &parts[1], &parts[2], &parts[3]);
        let Some(m) = std::fs::read_to_string(&path)
            .ok()
            .and_then(|s| serde_json::from_str::<OllamaManifest>(&s).ok())
        else {
            continue;
        };
        let blob = |d: &str| root.join("blobs").join(d.replace(':', "-"));
        let Some(weights) = m
            .layers
            .iter()
            .find(|l| l.media_type == "application/vnd.ollama.image.model")
        else {
            out.push(None); // e.g. cloud-only or adapter-only manifests
            continue;
        };
        let file = blob(&weights.digest);
        if !is_gguf(&file) {
            out.push(None);
            continue;
        }
        let mmproj = m
            .layers
            .iter()
            .find(|l| l.media_type == "application/vnd.ollama.image.projector")
            .map(|l| blob(&l.digest))
            .filter(|p| is_gguf(p));

        let mut params = ModelParams::default();
        for l in &m.layers {
            let read = || std::fs::read_to_string(blob(&l.digest)).ok();
            match l.media_type.as_str() {
                "application/vnd.ollama.image.params" => {
                    if let Some(Value::Object(o)) =
                        read().and_then(|s| serde_json::from_str(&s).ok())
                    {
                        params.options = ollama_params(o, &mut params.num_ctx);
                    }
                }
                "application/vnd.ollama.image.system" => {
                    params.system = read().filter(|s| !s.trim().is_empty())
                }
                _ => {}
            }
        }

        let short = if registry == "registry.ollama.ai" && namespace == "library" {
            format!("{model}:{tag}")
        } else if registry == "registry.ollama.ai" {
            format!("{namespace}/{model}:{tag}")
        } else {
            format!("{registry}/{namespace}/{model}:{tag}")
        };
        let name = sanitize(&format!("{OLLAMA}/{short}"));
        out.push(Some(Found {
            source: format!("ollama:{short}"),
            digest: weights.digest.trim_start_matches("sha256:").to_string(),
            files: vec![file],
            mmproj,
            params,
            name,
            format: "gguf",
        }));
    }
    out
}

/// Ollama's params use the same option names as ours; `num_ctx` becomes a load setting.
fn ollama_params(mut o: Map<String, Value>, num_ctx: &mut Option<u32>) -> Map<String, Value> {
    if let Some(n) = o.remove("num_ctx").and_then(|v| v.as_u64()) {
        *num_ctx = Some(n as u32);
    }
    o
}

// ---------- LM Studio ----------

fn scan_lmstudio(root: &Path, cfg: &Config) -> (Vec<Found>, usize) {
    let mut out = vec![];
    let mut other_dirs: HashSet<PathBuf> = HashSet::new();
    let files = walk(root, 4);
    for f in &files {
        let fname = f.file_name().and_then(|s| s.to_str()).unwrap_or_default();
        if fname.ends_with(".safetensors")
            && let Some(d) = f.parent()
        {
            other_dirs.insert(d.to_path_buf()); // MLX / safetensors model: needs LM Studio's server
        }
        if !fname.ends_with(".gguf") {
            continue;
        }
        let lower = fname.to_lowercase();
        if lower.contains("mmproj") || lower.contains("projector") {
            continue;
        }
        // Only the first part of split models.
        let files = match store::parse_split(fname) {
            Some(_) if !fname.contains("-00001-of-") => continue,
            Some(_) => match store::split_siblings(f) {
                Ok(parts) => parts,
                Err(_) => continue,
            },
            None => vec![f.clone()],
        };
        let dir = f.parent().unwrap_or(root);
        let mmproj = std::fs::read_dir(dir).ok().and_then(|rd| {
            rd.flatten().map(|e| e.path()).find(|p| {
                let n = p
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or_default()
                    .to_lowercase();
                n.ends_with(".gguf") && (n.contains("mmproj") || n.contains("projector"))
            })
        });
        let rel = f.strip_prefix(root).unwrap_or(f);
        let publisher = rel
            .iter()
            .next()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default();
        let stem = match store::parse_split(fname) {
            Some((prefix, _)) => prefix.to_string(),
            None => fname.trim_end_matches(".gguf").to_string(),
        };
        let meta = f.metadata().ok();
        let mut h = Sha256::new();
        h.update(f.to_string_lossy().as_bytes());
        h.update(meta.as_ref().map_or(0, |m| m.len()).to_le_bytes());
        if let Some(t) = meta
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        {
            h.update(t.as_secs().to_le_bytes());
        }
        out.push(Found {
            name: sanitize(&format!("{LMSTUDIO}/{publisher}/{stem}")),
            source: format!("lmstudio:{}", f.display()),
            files,
            mmproj,
            digest: hex::encode(h.finalize()),
            params: ModelParams::default(),
            format: "gguf",
        });
    }

    // MLX models (folders of safetensors) run directly with mlx-lm on Apple Silicon.
    let mut skipped = 0;
    for dir in other_dirs {
        match mlx_found(LMSTUDIO, root, &dir, cfg) {
            Some(f) => out.push(f),
            None => skipped += 1, // left to LM Studio's own server
        }
    }
    (out, skipped)
}

/// An MLX folder Cranium can run itself (chat model, architecture supported).
fn mlx_found(app: &str, root: &Path, dir: &Path, cfg: &Config) -> Option<Found> {
    if !crate::mlx::SUPPORTED {
        return None;
    }
    let info = mlx_info(dir).filter(|i| i.chat)?;
    if let Some(arch) = &info.details.architecture
        && crate::mlx::any_supports(cfg, arch) == Some(false)
    {
        return None; // e.g. a brand-new architecture: the app's own server handles it
    }
    let rel = dir
        .strip_prefix(root)
        .unwrap_or(dir)
        .to_string_lossy()
        .replace('\\', "/");
    let mut h = Sha256::new();
    h.update(dir.to_string_lossy().as_bytes());
    h.update(info.size.to_le_bytes());
    if let Some(t) = dir
        .join("config.json")
        .metadata()
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
    {
        h.update(t.as_secs().to_le_bytes());
    }
    Some(Found {
        name: sanitize(&format!("{app}/{rel}")),
        source: format!("{app}:{}", dir.display()),
        files: vec![dir.to_path_buf()],
        mmproj: None,
        digest: hex::encode(h.finalize()),
        params: ModelParams::default(),
        format: "mlx",
    })
}

// ---------- oMLX ----------

/// oMLX's model folders (from its settings, else the default).
pub fn omlx_dirs() -> Vec<PathBuf> {
    let Some(home) = dirs::home_dir() else {
        return vec![];
    };
    let settings: Value = std::fs::read_to_string(home.join(".omlx/settings.json"))
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default();
    let mut dirs: Vec<PathBuf> = settings["model"]["model_dirs"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|d| d.as_str().map(PathBuf::from))
                .collect()
        })
        .unwrap_or_default();
    if dirs.is_empty() {
        dirs.push(home.join(".omlx/models"));
    }
    dirs.retain(|d| d.is_dir());
    dirs
}

/// Model folders under an oMLX root: `<root>/<org>/<model>` or `<root>/<model>`.
pub fn omlx_model_folders(root: &Path) -> Vec<PathBuf> {
    let mut out = vec![];
    for e in std::fs::read_dir(root).into_iter().flatten().flatten() {
        let p = e.path();
        if !p.is_dir() {
            continue; // also skips dangling symlinks
        }
        if p.join("config.json").is_file() {
            out.push(p);
        } else {
            for q in std::fs::read_dir(&p).into_iter().flatten().flatten() {
                let q = q.path();
                if q.join("config.json").is_file() {
                    out.push(q);
                }
            }
        }
    }
    out.sort();
    out
}

fn scan_omlx(roots: &[PathBuf], lmstudio_root: Option<&Path>, cfg: &Config) -> (Vec<Found>, usize) {
    let (mut out, mut skipped) = (vec![], 0);
    for root in roots {
        for dir in omlx_model_folders(root) {
            if let (Some(lms), Ok(real)) = (lmstudio_root, dir.canonicalize())
                && real.starts_with(lms)
            {
                continue; // same files as an LM Studio model
            }
            match mlx_found(OMLX, root, &dir, cfg) {
                Some(f) => out.push(f),
                None => skipped += 1,
            }
        }
    }
    (out, skipped)
}

pub struct MlxInfo {
    pub details: Details,
    pub size: u64,
    /// A text-generation model (not TTS, embeddings, ...).
    pub chat: bool,
}

/// Describe a Hugging Face-style MLX folder (config.json + *.safetensors).
pub fn mlx_info(dir: &Path) -> Option<MlxInfo> {
    let cfg: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).ok()?).ok()?;
    let size: u64 = std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .filter(|e| e.path().extension().is_some_and(|x| x == "safetensors"))
        .filter_map(|e| e.metadata().ok())
        .map(|m| m.len())
        .sum();
    if size == 0 {
        return None;
    }
    let text = if cfg["text_config"].is_object() {
        &cfg["text_config"]
    } else {
        &cfg
    };
    let arch = cfg["model_type"]
        .as_str()
        .or(text["model_type"].as_str())
        .map(str::to_string);
    let archs: Vec<&str> = cfg["architectures"]
        .as_array()
        .map(|a| a.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let name = dir
        .file_name()
        .map(|n| n.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    let speech = name.contains("tts") || arch.as_deref().is_some_and(|a| a.contains("tts"));
    let chat = !speech
        && archs
            .iter()
            .any(|a| a.ends_with("ForCausalLM") || a.ends_with("ForConditionalGeneration"));
    let quantization = cfg
        .get("quantization")
        .or(cfg.get("quantization_config"))
        .and_then(|q| q["bits"].as_u64())
        .map(|b| format!("{b}-bit"));
    let details = Details {
        architecture: arch,
        parameter_size: param_label(&dir.file_name()?.to_string_lossy()),
        quantization,
        context_length: hf_context_length(text),
        embedding: false,
        // The checkpoint has a vision tower. Whether images work depends on the runtime:
        // callers gate this with `mlx::takes_images` (mlx-lm is text-only).
        vision: cfg["vision_config"].is_object(),
    };
    Some(MlxInfo {
        details,
        size,
        chat,
    })
}

/// "Qwen3.8-35B-A3B-Distill" → "35B-A3B"; "Llama-3.2-3B-Instruct" → "3B".
/// "Qwen3-30B-A3B" style names: a mixture-of-experts model.
pub fn is_moe_label(name: &str) -> bool {
    param_label(name.rsplit('/').next().unwrap_or(name)).is_some_and(|p| p.contains("-A"))
        || name.to_lowercase().contains("moe")
}

pub fn param_label(name: &str) -> Option<String> {
    let toks: Vec<&str> = name.split(['-', '_']).collect();
    let is_size = |t: &str| {
        let t = t.to_uppercase();
        let (num, unit) = t.split_at(t.len().saturating_sub(1));
        (unit == "B" || unit == "M")
            && !num.is_empty()
            && num.chars().all(|c| c.is_ascii_digit() || c == '.')
    };
    let i = toks.iter().position(|t| is_size(t))?;
    let mut label = toks[i].to_uppercase();
    if let Some(next) = toks.get(i + 1) {
        let n = next.to_uppercase();
        if n.starts_with('A') && is_size(&n[1..]) {
            label = format!("{label}-{n}");
        }
    }
    Some(label)
}

// ---------- helpers ----------

fn is_gguf(p: &Path) -> bool {
    use std::io::Read;
    let mut b = [0u8; 4];
    std::fs::File::open(p)
        .and_then(|mut f| f.read_exact(&mut b))
        .is_ok()
        && &b == b"GGUF"
}

/// Files up to `depth` directories below `root` (not following symlinked dirs).
fn walk(root: &Path, depth: usize) -> Vec<PathBuf> {
    let mut out = vec![];
    let mut stack = vec![(root.to_path_buf(), 0)];
    while let Some((dir, d)) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for e in rd.flatten() {
            let Ok(ft) = e.file_type() else { continue };
            let name = e.file_name();
            if name.to_string_lossy().starts_with('.') {
                continue;
            }
            if ft.is_dir() {
                if d + 1 < depth {
                    stack.push((e.path(), d + 1));
                }
            } else {
                out.push(e.path());
            }
        }
    }
    out.sort();
    out
}

/// Make a name acceptable to the store (`[A-Za-z0-9-_./:+]`).
fn sanitize(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || "-_./:+".contains(c) {
                c
            } else {
                '-'
            }
        })
        .collect()
}

// ---------- hidden imports ----------

fn hidden_path() -> PathBuf {
    crate::config::home().join("hidden.json")
}

pub fn hidden() -> HashSet<String> {
    std::fs::read_to_string(hidden_path())
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

/// Remember that the user removed an imported model so sync doesn't bring it back.
pub fn hide(name: &str) -> Result<()> {
    let mut h = hidden();
    h.insert(name.to_string());
    std::fs::write(hidden_path(), serde_json::to_vec_pretty(&h)?)?;
    Ok(())
}

pub fn is_imported(m: &Manifest) -> bool {
    IMPORTED.iter().any(|p| m.source.starts_with(p))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn param_labels() {
        assert_eq!(
            param_label("Qwen3.8-35B-A3B-Distill-oQ8").as_deref(),
            Some("35B-A3B")
        );
        assert_eq!(
            param_label("Llama-3.2-3B-Instruct-4bit").as_deref(),
            Some("3B")
        );
        assert_eq!(param_label("chatterbox-turbo"), None);
    }

    #[test]
    fn scans_fake_ollama_and_lmstudio() {
        let root = std::env::temp_dir().join(format!("cranium-src-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        // Ollama layout
        let o = root.join("ollama");
        let mdir = o.join("manifests/registry.ollama.ai/library/tiny");
        std::fs::create_dir_all(&mdir).unwrap();
        std::fs::create_dir_all(o.join("blobs")).unwrap();
        std::fs::write(o.join("blobs/sha256-aaa"), b"GGUFxxxx").unwrap();
        std::fs::write(
            o.join("blobs/sha256-ppp"),
            br#"{"temperature":0.2,"num_ctx":4096,"stop":["<end>"]}"#,
        )
        .unwrap();
        std::fs::write(o.join("blobs/sha256-sss"), b"Be brief.").unwrap();
        std::fs::write(
            mdir.join("1b"),
            br#"{"layers":[
                {"mediaType":"application/vnd.ollama.image.model","digest":"sha256:aaa"},
                {"mediaType":"application/vnd.ollama.image.params","digest":"sha256:ppp"},
                {"mediaType":"application/vnd.ollama.image.system","digest":"sha256:sss"}]}"#,
        )
        .unwrap();
        let found: Vec<Found> = scan_ollama(&o).into_iter().flatten().collect();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].name, "ollama/tiny:1b");
        assert_eq!(found[0].digest, "aaa");
        assert_eq!(found[0].params.num_ctx, Some(4096));
        assert_eq!(found[0].params.options["temperature"], 0.2);
        assert_eq!(found[0].params.system.as_deref(), Some("Be brief."));

        // LM Studio layout: one GGUF, one split GGUF, one MLX model
        let l = root.join("lms");
        std::fs::create_dir_all(l.join("pub/repo-GGUF")).unwrap();
        std::fs::write(l.join("pub/repo-GGUF/model-Q4_K_M.gguf"), b"GGUF").unwrap();
        std::fs::write(l.join("pub/repo-GGUF/mmproj-F16.gguf"), b"GGUF").unwrap();
        std::fs::create_dir_all(l.join("pub/big-GGUF")).unwrap();
        std::fs::write(l.join("pub/big-GGUF/big-00001-of-00002.gguf"), b"GGUF").unwrap();
        std::fs::write(l.join("pub/big-GGUF/big-00002-of-00002.gguf"), b"GGUF").unwrap();
        std::fs::create_dir_all(l.join("pub/mlx-model")).unwrap();
        std::fs::write(l.join("pub/mlx-model/model.safetensors"), b"x").unwrap();
        let (found, other) = scan_lmstudio(&l, &Config::default());
        assert_eq!(other, 1);
        let mut names: Vec<_> = found.iter().map(|f| f.name.as_str()).collect();
        names.sort();
        assert_eq!(names, ["lmstudio/pub/big", "lmstudio/pub/model-Q4_K_M"]);
        let small = found.iter().find(|f| f.name.ends_with("Q4_K_M")).unwrap();
        assert!(small.mmproj.is_some());
        let big = found.iter().find(|f| f.name.ends_with("big")).unwrap();
        assert_eq!(big.files.len(), 2);
        std::fs::remove_dir_all(root).ok();
    }
}
