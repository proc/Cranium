//! Paged KV cache on disk for MLX models.
//!
//! mlx-lm keeps the KV caches of recent prompts in RAM only. Cranium starts
//! `mlx_lm.server` through a small launcher (`mlx_paged_cache.py`) that adds a
//! cold tier: caches are cut into fixed-size pages named by a chained hash of
//! their tokens, written to `~/.cranium/kv-cache` after every request, and read
//! back when a prompt's prefix is on disk but no longer in RAM (after the model
//! unloads, Cranium restarts, or other conversations pushed it out). Hybrid
//! models (recurrent or sliding-window layers beside the KV ones) also get a
//! small checkpoint file per cached prompt for the state that can't be paged.
//!
//! This module owns the Rust side: where the pages live, how big the folder
//! may grow, how to launch the server with it, and usage/clearing for the UI.

use crate::config::{Config, home};
use serde::Serialize;
use std::path::{Path, PathBuf};

/// The launcher, written next to the pages so the venv's Python can run it.
const LAUNCHER: &str = include_str!("mlx_paged_cache.py");

const GIB: u64 = 1 << 30;

pub fn dir() -> PathBuf {
    if let Ok(p) = std::env::var("CRANIUM_KV_CACHE") {
        return PathBuf::from(p);
    }
    home().join("kv-cache")
}

/// How a model server should be started to get the paged cache.
pub struct Launch {
    pub python: PathBuf,
    pub script: PathBuf,
    pub env: Vec<(String, String)>,
}

/// The launch recipe for `mlx_lm.server` at `server_bin`, or None when the
/// server's Python can't be found (the stock server runs). The launcher is
/// used even with the disk cache off, so the RAM prompt cache can be cleared.
pub fn launch(cfg: &Config, server_bin: &Path) -> Option<Launch> {
    let python = python_of(server_bin)?;
    let d = dir();
    std::fs::create_dir_all(&d).ok()?;
    let script = d.join("mlx_paged_cache.py");
    if std::fs::read_to_string(&script).ok().as_deref() != Some(LAUNCHER) {
        std::fs::write(&script, LAUNCHER).ok()?;
    }
    let env = if cfg.kv_ssd_cache {
        vec![
            ("CRANIUM_KV_DIR".into(), d.display().to_string()),
            ("CRANIUM_KV_MAX_BYTES".into(), limit_bytes(cfg).to_string()),
        ]
    } else {
        vec![]
    };
    Some(Launch { python, script, env })
}

/// Path on a running mlx-lm server (started through the launcher) that reports
/// its in-RAM prompt cache (`GET`) or empties it (`DELETE`).
pub const CONTROL_PATH: &str = "/cranium/prompt-cache";

/// The interpreter a console script runs on: its shebang, else `python` beside it.
pub(crate) fn python_of(script: &Path) -> Option<PathBuf> {
    use std::io::{BufRead, BufReader};
    let mut first = String::new();
    BufReader::new(std::fs::File::open(script).ok()?)
        .read_line(&mut first)
        .ok()?;
    if let Some(p) = first.trim().strip_prefix("#!") {
        // `#!/path/python` (a venv), not `#!/usr/bin/env python3`.
        let p = PathBuf::from(p.trim());
        if p.is_file() && p.file_name().is_some_and(|n| n != "env") {
            return Some(p);
        }
    }
    let beside = script.parent()?.join("python");
    beside.is_file().then_some(beside)
}

/// The size limit in bytes: the configured one, or automatic: a fifth of the
/// space the cache could have (free disk plus what it already uses), between
/// 2 and 32 GiB.
pub fn limit_bytes(cfg: &Config) -> u64 {
    if cfg.kv_ssd_cache_gb > 0.0 {
        return (cfg.kv_ssd_cache_gb * GIB as f64) as u64;
    }
    auto_limit(disk_free(&dir()), usage().bytes)
}

fn auto_limit(free: Option<u64>, used: u64) -> u64 {
    match free {
        Some(free) => ((free + used) / 5).clamp(2 * GIB, 32 * GIB),
        None => 16 * GIB,
    }
}

/// Free bytes on the volume holding `path` (`df`; MLX only runs on macOS).
fn disk_free(path: &Path) -> Option<u64> {
    let existing = path.ancestors().find(|p| p.exists())?;
    let out = crate::process::command("df")
        .arg("-k")
        .arg(existing)
        .output()
        .ok()?;
    parse_df(&String::from_utf8_lossy(&out.stdout))
}

/// Available bytes from `df -k` output (4th column of the last line, in KiB).
fn parse_df(out: &str) -> Option<u64> {
    let line = out.lines().rfind(|l| !l.trim().is_empty())?;
    let cols: Vec<&str> = line.split_whitespace().collect();
    // The device name can contain spaces; count from the numeric columns.
    let first_num = cols.iter().position(|c| c.parse::<u64>().is_ok())?;
    cols.get(first_num + 2)?.parse::<u64>().ok().map(|k| k * 1024)
}

#[derive(Debug, Default, Serialize)]
pub struct ModelUsage {
    /// The model folder these pages belong to.
    pub model: String,
    pub bytes: u64,
    pub pages: u64,
}

#[derive(Debug, Default, Serialize)]
pub struct Usage {
    pub bytes: u64,
    pub pages: u64,
    pub models: Vec<ModelUsage>,
}

/// What's on disk, per model (one folder per model fingerprint).
pub fn usage() -> Usage {
    usage_in(&dir())
}

fn usage_in(dir: &Path) -> Usage {
    let mut u = Usage::default();
    for fp in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let fp = fp.path();
        if !fp.is_dir() {
            continue;
        }
        let model = std::fs::read_to_string(fp.join("model.json"))
            .ok()
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
            .and_then(|v| v["model"][0].as_str().map(str::to_string))
            .unwrap_or_else(|| "unknown".into());
        let mut m = ModelUsage { model, bytes: 0, pages: 0 };
        for shard in std::fs::read_dir(&fp).into_iter().flatten().flatten() {
            for page in std::fs::read_dir(shard.path()).into_iter().flatten().flatten() {
                let name = page.file_name();
                let name = name.to_string_lossy();
                if !name.ends_with(".safetensors") || name.contains(".tmp.") {
                    continue;
                }
                m.bytes += page.metadata().map(|md| md.len()).unwrap_or(0);
                // Checkpoints (`*.tail.safetensors`) take space but aren't pages.
                if !name.contains(".tail.") {
                    m.pages += 1;
                }
            }
        }
        u.bytes += m.bytes;
        u.pages += m.pages;
        if m.bytes > 0 {
            u.models.push(m);
        }
    }
    u.models.sort_by(|a, b| b.bytes.cmp(&a.bytes));
    u
}

/// Delete every page. Running models notice and carry on with their RAM caches.
pub fn clear() -> std::io::Result<()> {
    clear_in(&dir())
}

fn clear_in(dir: &Path) -> std::io::Result<()> {
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let p = e.path();
        if p.is_dir() {
            std::fs::remove_dir_all(&p)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn automatic_limit() {
        assert_eq!(auto_limit(None, 0), 16 * GIB);
        assert_eq!(auto_limit(Some(GIB), 0), 2 * GIB);
        assert_eq!(auto_limit(Some(50 * GIB), 0), 10 * GIB);
        // What the cache already holds counts as available to it.
        assert_eq!(auto_limit(Some(40 * GIB), 10 * GIB), 10 * GIB);
        assert_eq!(auto_limit(Some(900 * GIB), 0), 32 * GIB);
    }

    #[test]
    fn df_output() {
        let out = "Filesystem   1024-blocks      Used Available Capacity iused ifree %iused  Mounted on\n\
                   /dev/disk3s5   971350180 868000000  58700000    94% 5100000 591000000    1%   /System/Volumes/Data\n";
        assert_eq!(parse_df(out), Some(58_700_000 * 1024));
        assert_eq!(parse_df(""), None);
    }

    #[test]
    fn usage_and_clear() {
        let d = std::env::temp_dir().join(format!("cranium-kv-{}", std::process::id()));
        let shard = d.join("abcd").join("0f");
        std::fs::create_dir_all(&shard).unwrap();
        std::fs::write(d.join("abcd/model.json"), r#"{"model":["/models/qwen",null,null]}"#).unwrap();
        std::fs::write(shard.join("0f11.safetensors"), [0u8; 100]).unwrap();
        std::fs::write(shard.join("0f22.safetensors"), [0u8; 50]).unwrap();
        std::fs::write(shard.join("0f33.123.tmp.safetensors"), [0u8; 7]).unwrap();
        std::fs::write(shard.join("0f22-3-aa.tail.safetensors"), [0u8; 10]).unwrap();
        std::fs::write(d.join("mlx_paged_cache.py"), "x").unwrap();
        let u = usage_in(&d);
        assert_eq!((u.bytes, u.pages), (160, 2));
        assert_eq!(u.models[0].model, "/models/qwen");
        clear_in(&d).unwrap();
        assert_eq!(usage_in(&d).pages, 0);
        assert!(d.join("mlx_paged_cache.py").exists(), "the launcher stays");
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn finds_the_venv_python() {
        let d = std::env::temp_dir().join(format!("cranium-kvpy-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let py = d.join("python");
        std::fs::write(&py, "").unwrap();
        let script = d.join("mlx_lm.server");
        std::fs::write(&script, format!("#!{}\nimport sys\n", py.display())).unwrap();
        assert_eq!(python_of(&script), Some(py.clone()));
        // `env` shebangs fall back to the interpreter beside the script.
        std::fs::write(&script, "#!/usr/bin/env python3\n").unwrap();
        assert_eq!(python_of(&script), Some(py));
        std::fs::remove_dir_all(&d).unwrap();
    }
}
