//! MLX runtime: Apple's `mlx-lm` server, for MLX models (Hugging Face-style
//! folders of safetensors) on Apple Silicon. Cranium keeps a private copy in
//! `~/.cranium/mlx` so it never touches the system Python.

use crate::config::{Config, home, which};
use anyhow::{Context, Result, bail};
use std::path::{Path, PathBuf};

/// MLX only runs on Apple Silicon Macs.
pub const SUPPORTED: bool = cfg!(all(target_os = "macos", target_arch = "aarch64"));

pub fn venv() -> PathBuf {
    home().join("mlx")
}

/// The `mlx_lm.server` to use: configured path, Cranium's private venv, then PATH.
pub fn server_bin(cfg: &Config) -> Option<PathBuf> {
    if !SUPPORTED {
        return None;
    }
    if let Some(p) = &cfg.mlx_server {
        return p.is_file().then(|| p.clone());
    }
    let private = venv().join("bin/mlx_lm.server");
    if private.is_file() {
        return Some(private);
    }
    which("mlx_lm.server")
}

/// Installed mlx-lm version, if any (reads the package metadata, no Python needed).
pub fn version(bin: &Path) -> Option<String> {
    dist_version(bin, "mlx_lm-")
}

/// Install (or upgrade) the MLX runtime: mlx-lm, plus mlx-vlm for
/// architectures mlx-lm lacks. Each gets its own venv so their pinned
/// dependencies can't break each other. `log` gets progress lines.
pub fn install(mut log: impl FnMut(&str)) -> Result<PathBuf> {
    let lm = install_pkg(&venv(), "mlx-lm", "mlx_lm.server", &mut log)?;
    log(&format!("installed mlx-lm {}", version(&lm).unwrap_or_default()));
    install_model_code_deps(&venv(), &mut log);
    // mlx-vlm is optional: a failure here leaves mlx-lm working.
    match install_pkg(&vlm_venv(), "mlx-vlm", "mlx_vlm.server", &mut log) {
        Ok(vlm) => {
            log(&format!(
                "installed mlx-vlm {}",
                vlm_version(&vlm).unwrap_or_default()
            ));
            install_model_code_deps(&vlm_venv(), &mut log);
        }
        Err(e) => log(&format!("mlx-vlm couldn't be installed ({e:#}); mlx-lm still works")),
    }
    Ok(lm)
}

/// Packages that models' own code (see `needs_remote_code`) commonly imports
/// but mlx-lm/mlx-vlm don't depend on, e.g. Qwen4's tokenizer.
const MODEL_CODE_DEPS: &[&str] = &["tiktoken", "xgrammar"];

/// Best effort: a model that needs one of these then fails with pip's hint.
fn install_model_code_deps(dir: &Path, log: &mut dyn FnMut(&str)) {
    for pkg in MODEL_CODE_DEPS {
        let mut cmd = match which("uv") {
            Some(uv) => {
                let mut c = crate::process::command(&uv);
                c.args(["pip", "install", "-q", "--python"]).arg(dir.join("bin/python"));
                c
            }
            None => {
                let mut c = crate::process::command(dir.join("bin/pip"));
                c.args(["install", "-q"]);
                c
            }
        };
        match cmd.arg(pkg).output() {
            Ok(o) if o.status.success() => {}
            _ => log(&format!("{pkg} couldn't be installed; models whose code needs it won't load")),
        }
    }
}

fn install_pkg(dir: &Path, pkg: &str, bin_name: &str, log: &mut dyn FnMut(&str)) -> Result<PathBuf> {
    if !SUPPORTED {
        bail!("MLX needs an Apple Silicon Mac");
    }
    let run = |cmd: &mut std::process::Command, log: &mut dyn FnMut(&str)| -> Result<()> {
        let out = cmd
            .output()
            .with_context(|| format!("running {:?}", cmd.get_program()))?;
        let text = String::from_utf8_lossy(&out.stderr).into_owned()
            + &String::from_utf8_lossy(&out.stdout);
        for l in text.lines().filter(|l| !l.trim().is_empty()).take(20) {
            log(l);
        }
        if !out.status.success() {
            bail!("{:?} failed", cmd.get_program());
        }
        Ok(())
    };
    if let Some(uv) = which("uv") {
        if !dir.join("bin/python").is_file() {
            log(&format!("creating environment for {pkg} with uv…"));
            run(
                crate::process::command(&uv)
                    .args(["venv", "-q", "--python", "3.12"])
                    .arg(dir),
                log,
            )?;
        }
        log(&format!("installing {pkg}…"));
        run(
            crate::process::command(&uv)
                .args(["pip", "install", "-q", "--upgrade", "--python"])
                .arg(dir.join("bin/python"))
                .arg(pkg),
            log,
        )?;
    } else {
        let py = which("python3")
            .context("Python 3 is required to install MLX (or install uv: `brew install uv`)")?;
        if !dir.join("bin/python").is_file() {
            log(&format!("creating environment for {pkg}…"));
            run(
                crate::process::command(&py).args(["-m", "venv"]).arg(dir),
                log,
            )?;
        }
        log(&format!("installing {pkg}…"));
        run(
            crate::process::command(dir.join("bin/pip")).args(["install", "-q", "--upgrade", pkg]),
            log,
        )?;
    }
    let bin = dir.join("bin").join(bin_name);
    if !bin.is_file() {
        bail!("{pkg} installed but {} is missing", bin.display());
    }
    Ok(bin)
}

// ---------- mlx-vlm ----------

/// mlx-vlm runs architectures mlx-lm doesn't have yet (Inkling 2, most
/// vision-language models). Its own venv: `~/.cranium/mlx-vlm`.
const VLM_LAUNCHER: &str = include_str!("mlx_vlm_launcher.py");

/// How to start `mlx_vlm.server` at `server_bin` through Cranium's launcher
/// (interpreter, launcher script), which lets models with their own Python chat
/// renderer use it. None when the server's Python can't be found (the stock
/// server runs).
pub fn vlm_launch(server_bin: &Path) -> Option<(PathBuf, PathBuf)> {
    let python = crate::kvcache::python_of(server_bin)?;
    let script = home().join("mlx_vlm_launcher.py");
    if std::fs::read_to_string(&script).ok().as_deref() != Some(VLM_LAUNCHER) {
        std::fs::write(&script, VLM_LAUNCHER).ok()?;
    }
    Some((python, script))
}

pub fn vlm_venv() -> PathBuf {
    home().join("mlx-vlm")
}

pub fn vlm_server_bin(cfg: &Config) -> Option<PathBuf> {
    if !SUPPORTED {
        return None;
    }
    if let Some(p) = &cfg.mlx_vlm_server {
        return p.is_file().then(|| p.clone());
    }
    let private = vlm_venv().join("bin/mlx_vlm.server");
    if private.is_file() {
        return Some(private);
    }
    which("mlx_vlm.server")
}

pub fn vlm_version(bin: &Path) -> Option<String> {
    dist_version(bin, "mlx_vlm-")
}

/// Does the installed mlx-vlm implement `model_type`? It keeps one folder per
/// architecture, plus a table of aliases (`"inkling2_loop": "inkling2"`).
pub fn vlm_supports(cfg: &Config, model_type: &str) -> Option<bool> {
    let pkg = site_packages(&vlm_server_bin(cfg)?)?.join("mlx_vlm");
    if !pkg.is_dir() {
        return None;
    }
    let base = model_type.strip_suffix("_text").unwrap_or(model_type);
    if pkg.join("models").join(base).is_dir() {
        return Some(true);
    }
    let utils = std::fs::read_to_string(pkg.join("utils.py")).unwrap_or_default();
    let alias = format!("\"{base}\":");
    let target = utils
        .lines()
        .find(|l| l.trim_start().starts_with(&alias))
        .and_then(|l| l.split(':').nth(1))
        .map(|t| t.trim().trim_matches(|c| c == '"' || c == ',' || c == ' ').to_string());
    Some(target.is_some_and(|t| pkg.join("models").join(t).is_dir()))
}

/// Which MLX runtime runs a model of this architecture: mlx-lm when it can
/// (faster, sampling defaults), else mlx-vlm. None = neither (as far as we know).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Runtime {
    Lm,
    Vlm,
}

pub fn runtime_for(cfg: &Config, model_type: Option<&str>) -> Option<Runtime> {
    let Some(t) = model_type else {
        return Some(Runtime::Lm);
    };
    match supports(cfg, t) {
        Some(true) => return Some(Runtime::Lm),
        None if vlm_server_bin(cfg).is_none() => return Some(Runtime::Lm), // unknown: try mlx-lm
        _ => {}
    }
    (vlm_supports(cfg, t) == Some(true)).then_some(Runtime::Vlm)
}

/// Does this MLX folder take image input here? Only when it has a vision tower
/// (`vision_config`) and runs on mlx-vlm; mlx-lm is text-only.
pub fn takes_images(cfg: &Config, has_vision_tower: bool, model_type: Option<&str>) -> bool {
    // Even when mlx-lm runs it, a chat with an image switches it to mlx-vlm.
    has_vision_tower && model_type.is_some_and(|t| vlm_supports(cfg, t) == Some(true))
}

/// The runtime for a request: mlx-lm when it can (faster, sampling defaults), but
/// mlx-vlm when the request carries images and the model can see.
pub fn runtime_for_request(
    cfg: &Config,
    dir: &Path,
    model_type: Option<&str>,
    images: bool,
) -> Option<Runtime> {
    let base = runtime_for(cfg, model_type);
    if images && base == Some(Runtime::Lm) && takes_images(cfg, has_vision_tower(dir), model_type) {
        return Some(Runtime::Vlm);
    }
    base
}

/// The checkpoint has a vision tower (`vision_config` in config.json).
pub fn has_vision_tower(dir: &Path) -> bool {
    std::fs::read_to_string(dir.join("config.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .is_some_and(|c| c["vision_config"].is_object())
}

/// Can mlx-lm or mlx-vlm run `model_type`? None = can't tell (neither installed).
pub fn any_supports(cfg: &Config, model_type: &str) -> Option<bool> {
    match (supports(cfg, model_type), vlm_supports(cfg, model_type)) {
        (Some(true), _) | (_, Some(true)) => Some(true),
        (None, None) => None,
        _ => Some(false),
    }
}

/// The `site-packages` next to a venv's `bin/<tool>`.
fn site_packages(bin: &Path) -> Option<PathBuf> {
    let lib = bin.parent()?.parent()?.join("lib");
    std::fs::read_dir(lib)
        .ok()?
        .flatten()
        .map(|py| py.path().join("site-packages"))
        .find(|p| p.is_dir())
}

fn dist_version(bin: &Path, prefix: &str) -> Option<String> {
    for e in std::fs::read_dir(site_packages(bin)?).ok()?.flatten() {
        let n = e.file_name().to_string_lossy().into_owned();
        if let Some(v) = n.strip_prefix(prefix).and_then(|r| r.strip_suffix(".dist-info")) {
            return Some(v.to_string());
        }
    }
    None
}

/// Default sampling for an MLX model, from its generation_config.json.
pub fn sampling_args(model_dir: &Path) -> Vec<String> {
    sampling_defaults(model_dir)
        .into_iter()
        .flat_map(|(k, v)| {
            let flag = match k {
                "temperature" => "--temp",
                "top_p" => "--top-p",
                _ => "--top-k",
            };
            [flag.to_string(), v.to_string()]
        })
        .collect()
}

/// The model's sampling defaults from its `generation_config.json`, as OpenAI request
/// fields. mlx-lm takes them as flags; mlx-vlm has none, so they go in each request.
///
/// Only what the model sets is used; anything it leaves out keeps the Hugging Face
/// default (no top-p or top-k filtering), as mlx-lm and mlx-vlm themselves do:
/// - `do_sample: false` → greedy (temperature 0).
/// - Any sampling setting → its values, with temperature 1.0 if it names none.
/// - No sampling settings at all → 0.7 / 0.95, rather than both runtimes' greedy
///   default, which gives the same reply to the same prompt every time.
pub fn sampling_defaults(model_dir: &Path) -> Vec<(&'static str, serde_json::Value)> {
    use serde_json::json;
    let gc: serde_json::Value = std::fs::read_to_string(model_dir.join("generation_config.json"))
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default();
    if gc["do_sample"] == json!(false) {
        return vec![("temperature", json!(0.0))];
    }
    let temp = gc["temperature"].as_f64();
    let top_p = gc["top_p"].as_f64();
    let top_k = gc["top_k"].as_u64();
    if temp.is_none() && top_p.is_none() && top_k.is_none() && gc["do_sample"] != json!(true) {
        return vec![("temperature", json!(0.7)), ("top_p", json!(0.95))];
    }
    let mut out = vec![("temperature", json!(temp.unwrap_or(1.0)))];
    if let Some(p) = top_p {
        out.push(("top_p", json!(p)));
    }
    if let Some(k) = top_k {
        out.push(("top_k", json!(k)));
    }
    out
}

/// Does the installed mlx-lm implement `model_type`? `None` when that can't be
/// told (runtime not installed, or installed somewhere with an unknown layout).
pub fn supports(cfg: &Config, model_type: &str) -> Option<bool> {
    let bin = server_bin(cfg)?;
    let lib = bin.parent()?.parent()?.join("lib");
    for py in std::fs::read_dir(lib).ok()?.flatten() {
        let models = py.path().join("site-packages/mlx_lm/models");
        if models.is_dir() {
            return Some(models.join(format!("{model_type}.py")).is_file());
        }
    }
    None
}

/// Does this MLX folder ship its own Python code? Transformers loads it only
/// with `trust_remote_code`; configs that need it name it in an `auto_map`.
pub fn needs_remote_code(model_dir: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(model_dir) else {
        return false;
    };
    entries.flatten().any(|e| {
        let p = e.path();
        p.extension().is_some_and(|x| x == "json")
            && std::fs::read_to_string(&p)
                .ok()
                .filter(|s| s.contains("\"auto_map\""))
                .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
                .is_some_and(|v| v.get("auto_map").is_some_and(|m| m.is_object()))
    })
}

#[cfg(test)]
mod sampling_tests {
    use super::*;

    #[test]
    fn detects_remote_code() {
        let dir = std::env::temp_dir().join(format!("cranium-rc-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), r#"{"model_type":"qwen3"}"#).unwrap();
        assert!(!needs_remote_code(&dir));
        // Nested mentions don't count; only a top-level auto_map does.
        std::fs::write(dir.join("notes.json"), r#"{"x":{"auto_map":{}}}"#).unwrap();
        assert!(!needs_remote_code(&dir));
        std::fs::write(
            dir.join("tokenizer_config.json"),
            r#"{"auto_map":{"AutoTokenizer":["tokenization_x.XTokenizer",null]}}"#,
        )
        .unwrap();
        assert!(needs_remote_code(&dir));
        assert!(!needs_remote_code(&dir.join("missing")));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn defaults_from_generation_config() {
        let dir = std::env::temp_dir().join(format!("cranium-gc-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        use serde_json::json;
        let gc = |s: &str| {
            std::fs::write(dir.join("generation_config.json"), s).unwrap();
            sampling_defaults(&dir)
        };
        // No generation_config.json, or one without sampling settings: the fallback.
        let fallback = vec![("temperature", json!(0.7)), ("top_p", json!(0.95))];
        assert_eq!(sampling_defaults(&dir), fallback);
        assert_eq!(gc(r#"{"eos_token_id":2}"#), fallback);
        // Only what the model sets (Inkling: temperature alone, top_p left unfiltered).
        assert_eq!(gc(r#"{"do_sample":true,"temperature":1.0}"#), vec![("temperature", json!(1.0))]);
        assert_eq!(gc(r#"{"do_sample":true}"#), vec![("temperature", json!(1.0))]);
        assert_eq!(gc(r#"{"top_k":20}"#), vec![("temperature", json!(1.0)), ("top_k", json!(20))]);
        assert_eq!(gc(r#"{"do_sample":false,"temperature":0.6}"#), vec![("temperature", json!(0.0))]);
        gc(r#"{"temperature":1.0,"top_p":0.8,"top_k":20}"#);
        assert_eq!(sampling_args(&dir), ["--temp", "1.0", "--top-p", "0.8", "--top-k", "20"]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
