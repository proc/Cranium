//! On-disk model registry.
//!
//! Layout under `~/.cranium`:
//!   models/<owner>/<repo>/<file>.gguf   – weights (shared between tags)
//!   manifests/<encoded-name>.json       – one per named model
//!
//! A model name looks like `owner/repo:TAG` (Hugging Face) or any local
//! alias such as `mychat` created with `cranium create`.

use crate::config;
use crate::gguf;
use anyhow::{Context, Result, bail};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ModelParams {
    /// Default context size for this model (overrides the global default).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num_ctx: Option<u32>,
    /// System prompt injected when a chat has none.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system: Option<String>,
    /// Thinking for requests that don't choose: `false` turns it off (fast
    /// short answers from a reasoning model), `true` on; unset = the model's own default.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking: Option<bool>,
    /// Default sampling options (temperature, top_p, ...), Ollama option names.
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub options: Map<String, Value>,
    /// Extra llama-server flags for this model only.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_args: Vec<String>,
    /// How the model is loaded and run (unset = automatic / global default).
    #[serde(default, skip_serializing_if = "LoadSettings::is_default")]
    pub load: LoadSettings,
}

impl ModelParams {
    /// Nothing set at all.
    pub fn is_empty(&self) -> bool {
        self.num_ctx.is_none()
            && self.system.is_none()
            && self.thinking.is_none()
            && self.options.is_empty()
            && self.extra_args.is_empty()
            && self.load.is_default()
    }
}

/// Per-model engine settings. Every field is optional; `None` means
/// "automatic" (Cranium decides) or "use the global setting".
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct LoadSettings {
    // --- memory ---
    /// KV cache type for keys (f16, bf16, q8_0, q5_1, q5_0, q4_1, q4_0, iq4_nl, f32).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_type_k: Option<String>,
    /// KV cache type for values (quantised V needs flash attention).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_type_v: Option<String>,
    /// `on`, `off` or `auto`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub flash_attn: Option<String>,
    /// Layers offloaded to the GPU.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_layers: Option<i32>,
    /// Keep the MoE expert weights of the first N layers on the CPU.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n_cpu_moe: Option<u32>,
    /// `auto`, `mmap`, `mlock`, `mmap+mlock`, `none` or `dio`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub load_mode: Option<String>,
    /// Full-size cache for sliding-window layers (uses more memory).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub swa_full: Option<bool>,
    /// Keep the processed prompt between requests (--cache-prompt).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_prompt: Option<bool>,
    /// Smallest chunk to reuse from the prompt cache by shifting it
    /// (--cache-reuse). 0 = off.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_reuse: Option<u32>,
    /// Speculative decoding: `auto`, `mtp`, `ngram` or `off`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speculative: Option<String>,
    /// Tokens drafted per step (--spec-draft-n-max).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spec_draft_max: Option<u32>,
    // --- performance ---
    /// Logical batch size (-b).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub batch_size: Option<u32>,
    /// Physical micro-batch size (-ub).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ubatch_size: Option<u32>,
    /// Threads for generation (-t).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub threads: Option<i32>,
    /// Threads for prompt processing (-tb).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub threads_batch: Option<i32>,
    /// Parallel request slots (-np).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parallel: Option<u32>,
    /// Seconds to stay loaded when idle (-1 = forever).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub keep_alive_secs: Option<i64>,
    // --- context extension ---
    /// `none`, `linear` or `yarn`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rope_scaling: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rope_freq_base: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rope_freq_scale: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub yarn_orig_ctx: Option<u32>,
    // --- MLX models ---
    /// Quantise the KV cache to this many bits (4 or 8).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mlx_kv_bits: Option<u32>,
    /// Prompt tokens processed per step.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mlx_prefill_step: Option<u32>,
    /// Default cap on generated tokens.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mlx_max_tokens: Option<u32>,
}

impl LoadSettings {
    pub fn is_default(&self) -> bool {
        self == &Self::default()
    }

    /// Check values before they reach llama-server / mlx-lm.
    pub fn validate(&self) -> Result<()> {
        for t in [&self.cache_type_k, &self.cache_type_v]
            .into_iter()
            .flatten()
        {
            if !crate::plan::CACHE_TYPES.contains(&t.as_str()) {
                bail!(
                    "unknown KV cache type '{t}' (use one of {})",
                    crate::plan::CACHE_TYPES.join(", ")
                );
            }
        }
        if let Some(f) = &self.flash_attn
            && !["on", "off", "auto"].contains(&f.as_str())
        {
            bail!("flash attention must be on, off or auto");
        }
        if self.flash_attn.as_deref() == Some("off")
            && self
                .cache_type_v
                .as_deref()
                .is_some_and(|v| !["f16", "bf16", "f32"].contains(&v))
        {
            bail!("a quantised V cache needs flash attention (set it to on or auto)");
        }
        if let Some(m) = &self.load_mode
            && !["auto", "none", "mmap", "mlock", "mmap+mlock", "dio"].contains(&m.as_str())
        {
            bail!("load mode must be auto, none, mmap, mlock, mmap+mlock or dio");
        }
        if let Some(r) = &self.rope_scaling
            && !["none", "linear", "yarn"].contains(&r.as_str())
        {
            bail!("RoPE scaling must be none, linear or yarn");
        }
        if let (Some(b), Some(ub)) = (self.batch_size, self.ubatch_size)
            && ub > b
        {
            bail!("micro-batch size can't exceed the batch size");
        }
        if let Some(s) = &self.speculative
            && !["auto", "mtp", "ngram", "off"].contains(&s.as_str())
        {
            bail!("speculative decoding must be auto, mtp, ngram or off");
        }
        if self.spec_draft_max.is_some_and(|n| !(1..=16).contains(&n)) {
            bail!("draft tokens must be between 1 and 16");
        }
        if self.mlx_kv_bits.is_some_and(|b| ![4, 8].contains(&b)) {
            bail!("MLX KV cache bits must be 4 or 8");
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Manifest {
    pub name: String,
    /// `hf:owner/repo@revision` or `file:/abs/path`.
    pub source: String,
    /// GGUF parts; the first one is passed to `-m`.
    pub files: Vec<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mmproj: Option<PathBuf>,
    pub size: u64,
    /// sha256 of the first file (from HF LFS metadata, or computed).
    pub digest: String,
    pub created_at: DateTime<Utc>,
    #[serde(default)]
    pub params: ModelParams,
    /// The settings the model came with (e.g. an Ollama model's parameters
    /// and system prompt), so "back to default" can restore them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub defaults: Option<ModelParams>,
    /// `gguf` (llama.cpp) or `mlx` (a Hugging Face-style folder run by mlx-lm).
    #[serde(default = "gguf_format", skip_serializing_if = "is_gguf")]
    pub format: String,
    /// Cached bits of GGUF metadata so `list` is fast.
    #[serde(default)]
    pub details: Details,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Details {
    pub architecture: Option<String>,
    pub parameter_size: Option<String>,
    pub quantization: Option<String>,
    pub context_length: Option<u64>,
    #[serde(default)]
    pub embedding: bool,
    #[serde(default)]
    pub vision: bool,
}

impl Details {
    pub fn from_gguf(info: &gguf::GgufInfo, has_mmproj: bool) -> Self {
        Self {
            architecture: info.architecture().map(str::to_string),
            parameter_size: info.parameter_label(),
            quantization: info.file_type().map(str::to_string),
            context_length: info.context_length(),
            embedding: info.is_embedding_model(),
            vision: has_mmproj,
        }
    }
}

fn gguf_format() -> String {
    "gguf".into()
}
fn is_gguf(f: &String) -> bool {
    f == "gguf"
}

impl Manifest {
    pub fn is_mlx(&self) -> bool {
        self.format == "mlx"
    }

    /// Turn this into a new model called `name` (a copy or variant). Variants of
    /// imported models stop being "imports", so folder re-scans leave them alone.
    pub fn derive(&mut self, name: &str) {
        let name = normalize(name);
        if name != self.name
            && ["ollama:", "lmstudio:", "omlx:"]
                .iter()
                .any(|p| self.source.starts_with(p))
        {
            self.source = format!("variant:{}", self.source);
        }
        self.name = name;
        self.created_at = Utc::now();
    }

    pub fn primary(&self) -> &Path {
        &self.files[0]
    }
    pub fn short_digest(&self) -> &str {
        &self.digest[..self.digest.len().min(12)]
    }
    /// Model metadata. For MLX folders it's synthesised from config.json and
    /// the chat template, using GGUF key names so callers don't care.
    pub fn gguf(&self) -> Result<gguf::GgufInfo> {
        if self.is_mlx() {
            return Ok(mlx_metadata(self.primary(), &self.details));
        }
        gguf::read(self.primary())
    }
}

fn mlx_metadata(dir: &Path, d: &Details) -> gguf::GgufInfo {
    use serde_json::json;
    let read_json = |f: &str| -> Value {
        std::fs::read_to_string(dir.join(f))
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok())
            .unwrap_or_default()
    };
    let cfg = read_json("config.json");
    let text = if cfg["text_config"].is_object() {
        cfg["text_config"].clone()
    } else {
        cfg.clone()
    };
    let arch = d.architecture.clone().unwrap_or_else(|| "unknown".into());
    let mut m = Map::new();
    m.insert("general.architecture".into(), json!(arch));
    m.insert("general.format".into(), json!("mlx"));
    if let Some(p) = &d.parameter_size {
        m.insert("general.size_label".into(), json!(p));
    }
    if let Some(q) = &d.quantization {
        m.insert("general.quantization".into(), json!(q));
    }
    for (ours, theirs) in [
        ("context_length", "max_position_embeddings"),
        ("block_count", "num_hidden_layers"),
        ("embedding_length", "hidden_size"),
        ("attention.head_count", "num_attention_heads"),
        ("attention.head_count_kv", "num_key_value_heads"),
        ("expert_count", "num_experts"),
        ("expert_used_count", "num_experts_per_tok"),
        ("vocab_size", "vocab_size"),
    ] {
        if let Some(v) = text.get(theirs).filter(|v| !v.is_null()) {
            m.insert(format!("{arch}.{ours}"), v.clone());
        }
    }
    let template = std::fs::read_to_string(dir.join("chat_template.jinja"))
        .ok()
        .or_else(|| {
            read_json("tokenizer_config.json")["chat_template"]
                .as_str()
                .map(str::to_string)
        });
    if let Some(t) = template {
        m.insert("tokenizer.chat_template".into(), json!(t));
    }
    gguf::GgufInfo {
        version: 0,
        tensor_count: 0,
        metadata: m,
    }
}

#[derive(Clone)]
pub struct Store {
    root: PathBuf,
    models: PathBuf,
}

impl Store {
    pub fn open() -> Result<Self> {
        let root = config::home();
        let models = config::models_dir();
        std::fs::create_dir_all(root.join("manifests"))?;
        std::fs::create_dir_all(&models)?;
        Ok(Self { root, models })
    }

    pub fn models_dir(&self) -> &Path {
        &self.models
    }

    fn manifest_path(&self, name: &str) -> PathBuf {
        self.root
            .join("manifests")
            .join(format!("{}.json", encode_name(name)))
    }

    pub fn list(&self) -> Result<Vec<Manifest>> {
        let mut out = vec![];
        for e in std::fs::read_dir(self.root.join("manifests"))? {
            let p = e?.path();
            if p.extension().is_some_and(|x| x == "json") {
                match std::fs::read_to_string(&p)
                    .map_err(anyhow::Error::from)
                    .and_then(|s| Ok(serde_json::from_str::<Manifest>(&s)?))
                {
                    Ok(m) => out.push(m),
                    Err(e) => tracing::warn!("skipping bad manifest {}: {e}", p.display()),
                }
            }
        }
        out.sort_by(|a, b| b.created_at.cmp(&a.created_at));
        Ok(out)
    }

    pub fn save(&self, m: &Manifest) -> Result<()> {
        validate_name(&m.name)?;
        let p = self.manifest_path(&m.name);
        let tmp = p.with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_vec_pretty(m)?)?;
        std::fs::rename(tmp, p)?;
        Ok(())
    }

    /// Resolve a user-supplied name. Accepts exact names, case-insensitive
    /// matches, `hf.co/` prefixes, a repo without tag (if only one tag is
    /// pulled), or just the repo's short name (if unambiguous).
    pub fn resolve(&self, query: &str) -> Result<Manifest> {
        let q = normalize(query);
        let all = self.list()?;
        if let Some(m) = all.iter().find(|m| m.name == q) {
            return Ok(m.clone());
        }
        let ql = q.to_lowercase();
        let tiers: [&dyn Fn(&Manifest) -> bool; 4] = [
            &|m| m.name.to_lowercase() == ql,
            &|m| strip_tag(&m.name).to_lowercase() == ql,
            &|m| short_name(&m.name).to_lowercase() == ql,
            &|m| strip_tag(short_name(&m.name)).to_lowercase() == ql,
        ];
        for tier in tiers {
            let hits: Vec<_> = all.iter().filter(|m| tier(m)).collect();
            match hits.len() {
                0 => continue,
                1 => return Ok(hits[0].clone()),
                _ => bail!(
                    "'{query}' is ambiguous; did you mean one of: {}",
                    hits.iter()
                        .map(|m| m.name.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            }
        }
        Err(anyhow::Error::new(NotFound(format!(
            "model '{query}' not found, try `cranium pull {query}`"
        ))))
    }

    /// Remove a manifest, and any weight files no other manifest references.
    pub fn remove(&self, query: &str) -> Result<Manifest> {
        let m = self.resolve(query)?;
        std::fs::remove_file(self.manifest_path(&m.name))?;
        let still_used: std::collections::HashSet<PathBuf> = self
            .list()?
            .into_iter()
            .flat_map(|o| o.files.into_iter().chain(o.mmproj))
            .collect();
        for f in m.files.iter().chain(m.mmproj.iter()) {
            if f.starts_with(&self.models) && !still_used.contains(f) {
                if f.is_dir() {
                    // An MLX checkpoint folder we downloaded.
                    let _ = std::fs::remove_dir_all(f);
                } else {
                    let _ = std::fs::remove_file(f);
                }
                // tidy empty dirs
                let mut d = f.parent();
                while let Some(dir) = d {
                    if dir == self.models || std::fs::remove_dir(dir).is_err() {
                        break;
                    }
                    d = dir.parent();
                }
            }
        }
        Ok(m)
    }

    /// Delete just the manifest (never the weights). Used for imported models.
    pub fn forget(&self, name: &str) -> Result<()> {
        let p = self.manifest_path(name);
        if p.exists() {
            std::fs::remove_file(p)?;
        }
        Ok(())
    }

    pub fn copy(&self, src: &str, dst: &str) -> Result<Manifest> {
        let mut m = self.resolve(src)?;
        m.derive(dst);
        self.save(&m)?;
        Ok(m)
    }

    /// Register a local GGUF file (not copied) under `name`.
    pub fn import(
        &self,
        name: &str,
        path: &Path,
        mmproj: Option<&Path>,
        params: ModelParams,
    ) -> Result<Manifest> {
        let path = path
            .canonicalize()
            .with_context(|| format!("{}", path.display()))?;
        let info = gguf::read(&path)?;
        let files = split_siblings(&path)?;
        let size = files
            .iter()
            .map(|f| f.metadata().map(|m| m.len()).unwrap_or(0))
            .sum();
        let digest = sha256_file(&path)?;
        let mmproj = mmproj.map(|p| p.canonicalize()).transpose()?;
        let m = Manifest {
            name: normalize(name),
            source: format!("file:{}", path.display()),
            details: Details::from_gguf(&info, mmproj.is_some()),
            files,
            mmproj,
            size,
            digest,
            created_at: Utc::now(),
            params,
            defaults: None,
            format: "gguf".into(),
        };
        self.save(&m)?;
        Ok(m)
    }
}

/// Marker so the API layer can map "not found" to HTTP 404.
#[derive(Debug)]
pub struct NotFound(String);
impl std::fmt::Display for NotFound {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for NotFound {}

pub fn is_not_found(e: &anyhow::Error) -> bool {
    e.downcast_ref::<NotFound>().is_some()
}

pub fn normalize(name: &str) -> String {
    let n = name.trim();
    let n = n
        .strip_prefix("https://")
        .or_else(|| n.strip_prefix("http://"))
        .unwrap_or(n);
    let n = n
        .strip_prefix("hf.co/")
        .or_else(|| n.strip_prefix("huggingface.co/"))
        .unwrap_or(n);
    n.to_string()
}

pub fn strip_tag(name: &str) -> &str {
    name.rsplit_once(':').map_or(name, |(a, _)| a)
}

pub fn short_name(name: &str) -> &str {
    name.rsplit_once('/').map_or(name, |(_, b)| b)
}

fn validate_name(name: &str) -> Result<()> {
    if name.is_empty()
        || name.len() > 200
        || name.starts_with(['/', '.', ':'])
        || name.contains("..")
        || !name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "-_./:+".contains(c))
    {
        bail!("invalid model name '{name}'");
    }
    Ok(())
}

fn encode_name(name: &str) -> String {
    name.replace('/', "--").replace(':', "@")
}

/// For `foo-00001-of-00003.gguf` return all parts in order; otherwise just the file.
pub fn split_siblings(path: &Path) -> Result<Vec<PathBuf>> {
    let fname = path
        .file_name()
        .and_then(|f| f.to_str())
        .unwrap_or_default();
    if let Some((prefix, total)) = parse_split(fname) {
        let dir = path.parent().unwrap_or(Path::new("."));
        let parts: Vec<PathBuf> = (1..=total)
            .map(|i| dir.join(format!("{prefix}-{i:05}-of-{total:05}.gguf")))
            .collect();
        if let Some(missing) = parts.iter().find(|p| !p.exists()) {
            bail!("missing split part {}", missing.display());
        }
        return Ok(parts);
    }
    Ok(vec![path.to_path_buf()])
}

/// `name-00001-of-00003.gguf` → ("name", 3)
pub fn parse_split(fname: &str) -> Option<(&str, u32)> {
    let stem = fname.strip_suffix(".gguf")?;
    let (rest, total) = stem.rsplit_once("-of-")?;
    let (prefix, idx) = rest.rsplit_once('-')?;
    if idx.len() != 5 || total.len() != 5 {
        return None;
    }
    idx.parse::<u32>().ok()?;
    Some((prefix, total.parse().ok()?))
}

pub fn sha256_file(path: &Path) -> Result<String> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(hex::encode(h.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names() {
        assert_eq!(normalize("hf.co/a/b:Q4_K_M"), "a/b:Q4_K_M");
        assert_eq!(normalize("https://huggingface.co/a/b"), "a/b");
        assert_eq!(strip_tag("a/b:Q4"), "a/b");
        assert_eq!(short_name("a/b:Q4"), "b:Q4");
        assert!(validate_name("Qwen/Qwen3-8B-GGUF:Q4_K_M").is_ok());
        assert!(validate_name("../evil").is_err());
        assert!(validate_name("a b").is_err());
    }

    #[test]
    fn splits() {
        assert_eq!(
            parse_split("big-model-Q4_K_M-00002-of-00004.gguf"),
            Some(("big-model-Q4_K_M", 4))
        );
        assert_eq!(parse_split("model-Q4_K_M.gguf"), None);
    }
}
