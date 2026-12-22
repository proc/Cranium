//! Runtime configuration: paths, defaults and the optional `config.json`.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::time::Duration;

pub const DEFAULT_HOST: &str = "127.0.0.1:11435";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    /// Address the Cranium daemon listens on.
    pub host: String,
    /// Path to the `llama-server` binary. Looked up on PATH when unset.
    pub llama_server: Option<PathBuf>,
    /// Path to `mlx_lm.server` (for MLX models on Apple Silicon). Auto-detected when unset.
    pub mlx_server: Option<PathBuf>,
    /// Path to `mlx_vlm.server` (MLX architectures mlx-lm lacks). Auto-detected when unset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mlx_vlm_server: Option<PathBuf>,
    /// Which llama.cpp to use: `auto` (Cranium's own if installed, else the
    /// system's), `managed` or `system`. An explicit `llama_server` path wins.
    pub llama_source: String,
    /// Where Cranium's llama.cpp comes from: `official` (ggml-org) or `unsloth`.
    pub llama_repo: String,
    /// Update channel for Cranium's llama.cpp: `stable` or `latest`.
    pub llama_channel: String,
    /// Build flavour: `auto`, `metal`, `cuda-12`, `cuda-13`, `vulkan`, `cpu`, `rocm`, `sycl`.
    pub llama_backend: String,
    /// Install updates automatically when a new build appears on the channel.
    pub llama_auto_update: bool,
    /// How long an idle model stays loaded, in seconds. 0 = unload right away, -1 = forever.
    pub keep_alive_secs: i64,
    /// Max number of models resident at once. Oldest idle one is evicted first.
    pub max_loaded_models: usize,
    /// Context window for models without their own setting. 0 = automatic (fit to memory).
    pub default_ctx: u32,
    /// Upper bound for automatic context windows.
    pub max_auto_ctx: u32,
    /// Layers to offload to the GPU. 999 = automatic (llama.cpp fits them to free VRAM).
    pub gpu_layers: i32,
    /// Parallel decoding slots per llama-server instance.
    pub parallel: u32,
    /// Flash attention: "on", "off" or "auto".
    pub flash_attn: String,
    /// Speculative decoding for llama.cpp models: "auto" (the model's MTP
    /// heads when it has them), "mtp", "ngram" or "off".
    #[serde(default = "default_speculative")]
    pub speculative: String,
    /// Extra flags passed verbatim to every llama-server instance.
    pub extra_args: Vec<String>,
    /// llama.cpp models keep each slot's processed prompt, so a request that
    /// starts the same way only processes what's new (`--cache-prompt`).
    pub cache_prompt: bool,
    /// llama.cpp models also reuse cached chunks that moved (e.g. after an
    /// earlier message was dropped or edited) by shifting them, when at least
    /// this many tokens match (`--cache-reuse`). 0 = off.
    pub cache_reuse: u32,
    /// Keep MLX models' KV caches on disk in pages, so a prompt seen before
    /// (even before a restart) isn't processed again.
    pub kv_ssd_cache: bool,
    /// Size limit of that cache in GiB. 0 = automatic (from free disk space).
    pub kv_ssd_cache_gb: f64,
    /// Let MLX models that ship their own Python code (an `auto_map` in their
    /// configs, e.g. a custom tokenizer) run it: passes `--trust-remote-code`.
    pub trust_remote_code: bool,
    /// Hugging Face token for gated repos (also read from HF_TOKEN).
    pub hf_token: Option<String>,
    /// Use GGUF models already downloaded by Ollama (run with llama.cpp, not copied).
    pub import_ollama: bool,
    /// Use models already downloaded by LM Studio (GGUF via llama.cpp, MLX via mlx-lm; not copied).
    pub import_lmstudio: bool,
    /// Use MLX models in oMLX's model folders directly (Apple Silicon).
    pub import_omlx: bool,
    /// Detect oMLX / LM Studio / Ollama servers automatically.
    pub autodetect_servers: bool,
    /// Other inference servers whose models show up in Cranium as `@id/model`.
    pub servers: Vec<crate::remote::ServerCfg>,
    /// Serving the API to the internet.
    pub public: crate::public::PublicCfg,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            host: DEFAULT_HOST.into(),
            llama_server: None,
            mlx_server: None,
            mlx_vlm_server: None,
            llama_source: "auto".into(),
            llama_repo: "official".into(),
            llama_channel: "stable".into(),
            llama_backend: "auto".into(),
            llama_auto_update: false,
            keep_alive_secs: 300,
            max_loaded_models: 3,
            default_ctx: 0,
            max_auto_ctx: 131072,
            gpu_layers: 999,
            parallel: 2,
            flash_attn: "auto".into(),
            speculative: default_speculative(),
            extra_args: vec![],
            cache_prompt: true,
            cache_reuse: 256,
            kv_ssd_cache: true,
            kv_ssd_cache_gb: 0.0,
            trust_remote_code: true,
            hf_token: None,
            import_ollama: true,
            import_lmstudio: true,
            import_omlx: true,
            autodetect_servers: true,
            servers: vec![],
            public: Default::default(),
        }
    }
}

impl Config {
    pub fn load() -> Result<Self> {
        let path = home().join("config.json");
        let mut cfg: Config = if path.exists() {
            let raw = std::fs::read_to_string(&path)?;
            serde_json::from_str(&raw).with_context(|| format!("parsing {}", path.display()))?
        } else {
            Config::default()
        };
        if let Ok(h) = std::env::var("CRANIUM_HOST") {
            cfg.host = h;
        }
        if let Ok(p) = std::env::var("CRANIUM_LLAMA_SERVER") {
            cfg.llama_server = Some(p.into());
        }
        if cfg.hf_token.is_none() {
            cfg.hf_token = std::env::var("HF_TOKEN").ok().or_else(read_hf_cli_token);
        }
        Ok(cfg)
    }

    pub fn save(&self) -> Result<()> {
        let dir = home();
        std::fs::create_dir_all(&dir)?;
        std::fs::write(dir.join("config.json"), serde_json::to_vec_pretty(self)?)?;
        Ok(())
    }

    pub fn keep_alive(&self) -> Option<Duration> {
        parse_keep_alive_secs(self.keep_alive_secs)
    }

    pub fn llama_server_bin(&self) -> Result<PathBuf> {
        if let Some(p) = &self.llama_server {
            return Ok(p.clone());
        }
        if self.llama_source != "system"
            && let Some(i) = crate::llamacpp::current()
        {
            return Ok(i.server_path());
        }
        if self.llama_source == "managed" {
            anyhow::bail!(
                "Cranium's llama.cpp isn't installed yet: Settings → Engine → Install, or run `cranium update`"
            );
        }
        which("llama-server").with_context(|| {
            format!(
                "llama-server not found on PATH. Install llama.cpp (`{}`) \
                 or set `llama_server` in ~/.cranium/config.json / CRANIUM_LLAMA_SERVER",
                install_hint()
            )
        })
    }

    pub fn base_url(&self) -> String {
        let h = &self.host;
        if h.starts_with("http") {
            h.clone()
        } else {
            format!("http://{h}")
        }
    }
}

/// `None` means keep forever.
pub fn parse_keep_alive_secs(s: i64) -> Option<Duration> {
    if s < 0 {
        None
    } else {
        Some(Duration::from_secs(s as u64))
    }
}

/// Parse Ollama-style keep_alive values: `"5m"`, `"1h"`, `"30s"`, `300`, `-1`, `"0"`.
pub fn parse_keep_alive(v: &serde_json::Value) -> Option<Option<Duration>> {
    match v {
        serde_json::Value::Number(n) => n.as_f64().map(|f| parse_keep_alive_secs(f as i64)),
        serde_json::Value::String(s) => {
            let s = s.trim();
            if let Ok(n) = s.parse::<i64>() {
                return Some(parse_keep_alive_secs(n));
            }
            let (num, unit) = s.split_at(s.find(|c: char| c.is_alphabetic())?);
            let n: f64 = num.parse().ok()?;
            if n < 0.0 {
                return Some(None);
            }
            let mult = match unit {
                "ms" => 0.001,
                "s" => 1.0,
                "m" => 60.0,
                "h" => 3600.0,
                _ => return None,
            };
            Some(Some(Duration::from_secs_f64(n * mult)))
        }
        _ => None,
    }
}

pub fn home() -> PathBuf {
    if let Ok(p) = std::env::var("CRANIUM_HOME") {
        return PathBuf::from(p);
    }
    dirs::home_dir()
        .expect("no home directory")
        .join(".cranium")
}

pub fn models_dir() -> PathBuf {
    if let Ok(p) = std::env::var("CRANIUM_MODELS") {
        return PathBuf::from(p);
    }
    home().join("models")
}

pub fn which(bin: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    let name = if cfg!(windows) {
        format!("{bin}.exe")
    } else {
        bin.to_string()
    };
    let mut dirs: Vec<PathBuf> = std::env::split_paths(&path).collect();
    if cfg!(target_os = "macos") {
        dirs.extend(["/opt/homebrew/bin".into(), "/usr/local/bin".into()]);
    } else if cfg!(target_os = "linux") {
        dirs.push("/usr/local/bin".into());
    } else if cfg!(windows) {
        // winget installs llama.cpp under the user's WinGet packages/links folders.
        if let Some(local) = std::env::var_os("LOCALAPPDATA") {
            let links = PathBuf::from(&local)
                .join("Microsoft")
                .join("WinGet")
                .join("Links");
            dirs.push(links);
            let pkgs = PathBuf::from(&local)
                .join("Microsoft")
                .join("WinGet")
                .join("Packages");
            if let Ok(rd) = std::fs::read_dir(&pkgs) {
                dirs.extend(rd.flatten().map(|e| e.path()).filter(|p| {
                    p.file_name()
                        .is_some_and(|n| n.to_string_lossy().to_lowercase().contains("llama"))
                }));
            }
        }
    }
    dirs.into_iter()
        .map(|d| d.join(&name))
        .find(|p| p.is_file())
}

/// How to install llama.cpp on this platform.
pub fn install_hint() -> &'static str {
    if cfg!(windows) {
        "winget install llama.cpp"
    } else if cfg!(target_os = "macos") {
        "brew install llama.cpp"
    } else {
        "brew install llama.cpp (or build it from github.com/ggml-org/llama.cpp)"
    }
}

fn read_hf_cli_token() -> Option<String> {
    let p = dirs::home_dir()?.join(".cache/huggingface/token");
    std::fs::read_to_string(p)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn keep_alive_parsing() {
        assert_eq!(
            parse_keep_alive(&json!("5m")),
            Some(Some(Duration::from_secs(300)))
        );
        assert_eq!(
            parse_keep_alive(&json!(10)),
            Some(Some(Duration::from_secs(10)))
        );
        assert_eq!(parse_keep_alive(&json!(-1)), Some(None));
        assert_eq!(parse_keep_alive(&json!("-1m")), Some(None));
        assert_eq!(parse_keep_alive(&json!("0")), Some(Some(Duration::ZERO)));
        assert_eq!(parse_keep_alive(&json!("bogus")), None);
    }
}

fn default_speculative() -> String {
    "auto".into()
}
