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
    let lib = bin.parent()?.parent()?.join("lib");
    for py in std::fs::read_dir(lib).ok()?.flatten() {
        let sp = py.path().join("site-packages");
        for e in std::fs::read_dir(sp).ok()?.flatten() {
            let n = e.file_name().to_string_lossy().into_owned();
            if let Some(v) = n
                .strip_prefix("mlx_lm-")
                .and_then(|r| r.strip_suffix(".dist-info"))
            {
                return Some(v.to_string());
            }
        }
    }
    None
}

/// Install (or upgrade) mlx-lm into Cranium's private venv. `log` gets progress lines.
pub fn install(mut log: impl FnMut(&str)) -> Result<PathBuf> {
    if !SUPPORTED {
        bail!("MLX needs an Apple Silicon Mac");
    }
    let dir = venv();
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
        log("creating environment with uv…");
        if !dir.join("bin/python").is_file() {
            run(
                std::process::Command::new(&uv)
                    .args(["venv", "-q", "--python", "3.12"])
                    .arg(&dir),
                &mut log,
            )?;
        }
        log("installing mlx-lm…");
        run(
            std::process::Command::new(&uv)
                .args(["pip", "install", "-q", "--upgrade", "--python"])
                .arg(dir.join("bin/python"))
                .arg("mlx-lm"),
            &mut log,
        )?;
    } else {
        let py = which("python3")
            .context("Python 3 is required to install MLX (or install uv: `brew install uv`)")?;
        log("creating environment…");
        if !dir.join("bin/python").is_file() {
            run(
                std::process::Command::new(&py)
                    .args(["-m", "venv"])
                    .arg(&dir),
                &mut log,
            )?;
        }
        log("installing mlx-lm…");
        run(
            std::process::Command::new(dir.join("bin/pip")).args([
                "install",
                "-q",
                "--upgrade",
                "mlx-lm",
            ]),
            &mut log,
        )?;
    }
    let bin = dir.join("bin/mlx_lm.server");
    if !bin.is_file() {
        bail!("mlx-lm installed but {} is missing", bin.display());
    }
    log(&format!(
        "installed mlx-lm {}",
        version(&bin).unwrap_or_default()
    ));
    Ok(bin)
}

/// Default sampling for an MLX model, from its generation_config.json.
pub fn sampling_args(model_dir: &Path) -> Vec<String> {
    let gc: serde_json::Value = std::fs::read_to_string(model_dir.join("generation_config.json"))
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default();
    let mut args = vec![];
    let num = |k: &str, d: f64| gc[k].as_f64().unwrap_or(d);
    args.extend(["--temp".into(), num("temperature", 0.7).to_string()]);
    args.extend(["--top-p".into(), num("top_p", 0.95).to_string()]);
    if let Some(k) = gc["top_k"].as_u64() {
        args.extend(["--top-k".into(), k.to_string()]);
    }
    args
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
