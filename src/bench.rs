//! Benchmarks: dataset rows from Hugging Face (cached on disk), saved runs,
//! and a Python runner that executes model-written code against test cases.

use crate::api::{ApiError, ApiResult, S};
use axum::body::Body as AxBody;
use axum::extract::{Path, Query, State};
use axum::http::StatusCode;
use axum::response::Response;
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use crate::api::AppState;

const DATASETS: &str = "https://datasets-server.huggingface.co";

fn dir() -> PathBuf {
    crate::config::home().join("bench")
}

/// Routes the app and signed-in browsers can use.
pub fn routes() -> Router<Arc<AppState>> {
    Router::new()
        .route("/api/bench/hf/{what}", get(hf))
        .route("/api/bench/runs", get(runs_list))
        .route("/api/bench/runs/{id}", axum::routing::put(run_save).delete(run_delete))
}

/// Routes only the local (loopback) listener serves: running code.
pub fn local_routes() -> Router<Arc<AppState>> {
    Router::new().route("/api/bench/python", post(python))
}

// ---------- dataset rows ----------

#[derive(Deserialize)]
struct HfQ {
    dataset: String,
    #[serde(default)]
    config: Option<String>,
    #[serde(default)]
    split: Option<String>,
    #[serde(default)]
    offset: Option<u64>,
    #[serde(default)]
    length: Option<u64>,
}

fn safe(s: &str) -> bool {
    !s.is_empty() && s.len() < 200 && s.chars().all(|c| c.is_ascii_alphanumeric() || "-_./".contains(c)) && !s.contains("..")
}

/// `rows` or `size` from the datasets server. Rows don't change, so pages are
/// kept on disk and later runs (and offline runs) read them from there.
async fn hf(State(s): S, Path(what): Path<String>, Query(q): Query<HfQ>) -> ApiResult {
    if what != "rows" && what != "size" {
        return Err(ApiError(StatusCode::NOT_FOUND, "unknown".into()));
    }
    let mut params: Vec<(&str, String)> = vec![("dataset", q.dataset.clone())];
    if !safe(&q.dataset) {
        return Err(ApiError::bad("bad dataset name"));
    }
    if what == "rows" {
        let (Some(config), Some(split)) = (&q.config, &q.split) else {
            return Err(ApiError::bad("config and split are required"));
        };
        if config.len() > 200 || split.len() > 200 {
            return Err(ApiError::bad("bad config or split"));
        }
        params.push(("config", config.clone()));
        params.push(("split", split.clone()));
        params.push(("offset", q.offset.unwrap_or(0).to_string()));
        params.push(("length", q.length.unwrap_or(100).clamp(1, 100).to_string()));
    }
    let key = hex::encode(Sha256::digest(format!("{what}?{params:?}").as_bytes()));
    let path = dir().join("cache").join(format!("{key}.json"));
    if let Ok(body) = tokio::fs::read(&path).await {
        return Ok(json_response(body));
    }

    let url = format!("{DATASETS}/{what}");
    // The datasets server rate-limits: two requests at a time, and back off.
    static GATE: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(2);
    let _permit = GATE.acquire().await.map_err(anyhow::Error::from)?;
    let mut wait = Duration::from_secs(2);
    let mut last = String::new();
    for _ in 0..6 {
        let r = s
            .http
            .get(&url)
            .query(&params)
            .header("user-agent", concat!("cranium/", env!("CARGO_PKG_VERSION")))
            .timeout(Duration::from_secs(60))
            .send()
            .await;
        let mut pause = wait;
        match r {
            Ok(r) if r.status().is_success() => {
                let body = r.bytes().await.map_err(anyhow::Error::from)?;
                let _ = tokio::fs::create_dir_all(path.parent().unwrap()).await;
                let tmp = path.with_extension("tmp");
                if tokio::fs::write(&tmp, &body).await.is_ok() {
                    let _ = tokio::fs::rename(&tmp, &path).await;
                }
                return Ok(json_response(body.to_vec()));
            }
            Ok(r) if r.status().as_u16() == 429 || r.status().is_server_error() => {
                if let Some(secs) = r
                    .headers()
                    .get("retry-after")
                    .and_then(|v| v.to_str().ok())
                    .and_then(|v| v.trim().parse::<u64>().ok())
                {
                    pause = Duration::from_secs(secs.clamp(1, 60));
                }
                last = format!("Hugging Face datasets server: {} (tried 6 times; try again in a minute)", r.status());
            }
            Ok(r) => {
                let status = r.status();
                let text = r.text().await.unwrap_or_default();
                let msg = serde_json::from_str::<Value>(&text)
                    .ok()
                    .and_then(|v| v["error"].as_str().map(String::from))
                    .unwrap_or(text);
                return Err(ApiError(StatusCode::BAD_GATEWAY, format!("{} ({status}): {msg}", q.dataset)));
            }
            Err(e) => last = format!("couldn't reach the Hugging Face datasets server: {e}"),
        }
        tokio::time::sleep(pause).await;
        wait = (wait * 2).min(Duration::from_secs(30));
    }
    Err(ApiError(StatusCode::BAD_GATEWAY, last))
}

fn json_response(body: Vec<u8>) -> Response {
    Response::builder()
        .header("content-type", "application/json")
        .body(AxBody::from(body))
        .unwrap()
}

// ---------- saved runs ----------

fn run_path(id: &str) -> Result<PathBuf, ApiError> {
    if id.is_empty() || id.len() > 64 || !id.chars().all(|c| c.is_ascii_alphanumeric()) {
        return Err(ApiError::bad("bad run id"));
    }
    Ok(dir().join("runs").join(format!("{id}.json")))
}

async fn runs_list() -> ApiResult {
    let mut runs: Vec<Value> = Vec::new();
    if let Ok(mut rd) = tokio::fs::read_dir(dir().join("runs")).await {
        while let Ok(Some(e)) = rd.next_entry().await {
            if e.path().extension().is_some_and(|x| x == "json")
                && let Ok(b) = tokio::fs::read(e.path()).await
                && let Ok(v) = serde_json::from_slice::<Value>(&b)
            {
                runs.push(v);
            }
        }
    }
    runs.sort_by(|a, b| b["started"].as_f64().unwrap_or(0.0).total_cmp(&a["started"].as_f64().unwrap_or(0.0)));
    Ok(json_response(serde_json::to_vec(&runs).unwrap()))
}

async fn run_save(Path(id): Path<String>, body: bytes::Bytes) -> ApiResult<Json<Value>> {
    serde_json::from_slice::<serde_json::Map<String, Value>>(&body).map_err(|e| ApiError::bad(format!("a run must be a JSON object: {e}")))?;
    let p = run_path(&id)?;
    tokio::fs::create_dir_all(p.parent().unwrap()).await.map_err(anyhow::Error::from)?;
    let tmp = p.with_extension("json.tmp");
    tokio::fs::write(&tmp, &body).await.map_err(anyhow::Error::from)?;
    tokio::fs::rename(tmp, p).await.map_err(anyhow::Error::from)?;
    Ok(Json(json!({ "status": "saved" })))
}

async fn run_delete(Path(id): Path<String>) -> ApiResult<Json<Value>> {
    match tokio::fs::remove_file(run_path(&id)?).await {
        Ok(()) => Ok(Json(json!({ "status": "deleted" }))),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Json(json!({ "status": "deleted" }))),
        Err(e) => Err(anyhow::Error::from(e).into()),
    }
}

// ---------- running Python ----------

#[derive(Deserialize)]
struct PyReq {
    code: String,
    #[serde(default)]
    stdin: Option<String>,
    #[serde(default)]
    timeout_ms: Option<u64>,
}

/// Run before the program, as HumanEval's harness does: keep model-written
/// code from deleting files, starting processes or eating all the memory.
/// It's a guard against accidents, not a security boundary.
const GUARD: &str = r#"
def __cranium_guard():
    import builtins, os, shutil, subprocess, sys, faulthandler
    try:
        import resource
        lim = 4 * 1024 ** 3
        for r in (resource.RLIMIT_AS, resource.RLIMIT_DATA):
            try: resource.setrlimit(r, (lim, lim))
            except Exception: pass
    except ImportError:
        pass
    faulthandler.disable()
    os.environ["OMP_NUM_THREADS"] = "1"
    for name in ["kill", "system", "putenv", "remove", "removedirs", "rmdir", "fchdir", "setuid", "fork", "forkpty",
                 "killpg", "rename", "renames", "truncate", "replace", "unlink", "fchmod", "fchown", "chmod", "chown",
                 "chroot", "lchown", "lchmod", "chdir", "execv", "execve", "execvp", "spawnv", "spawnve", "popen"]:
        if hasattr(os, name): setattr(os, name, None)
    shutil.rmtree = None; shutil.move = None; shutil.chown = None
    subprocess.Popen = None
    builtins.help = None
    for m in ["ipdb", "joblib", "resource", "psutil", "tkinter"]:
        sys.modules[m] = None
__cranium_guard()
del __cranium_guard
"#;

/// The real interpreter behind `python3` on PATH. Version-manager shims
/// (pyenv, asdf) need their environment, which the runs don't get.
async fn interpreter() -> Option<PathBuf> {
    static PY: tokio::sync::OnceCell<Option<PathBuf>> = tokio::sync::OnceCell::const_new();
    PY.get_or_init(|| async {
        let shim = crate::config::which(if cfg!(windows) { "python" } else { "python3" })?;
        let out = crate::process::tokio_command(&shim)
            .args(["-c", "import sys; print(sys.executable)"])
            .output()
            .await
            .ok()?;
        let exe = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim());
        Some(if out.status.success() && exe.is_file() { exe } else { shim })
    })
    .await
    .clone()
}

async fn python(Body(q): crate::api::Body<PyReq>) -> ApiResult<Json<Value>> {
    let py = interpreter()
        .await
        .ok_or_else(|| ApiError::bad("Python 3 is needed to run the code benchmarks. Install it (e.g. `brew install python`) and try again."))?;
    let work = std::env::temp_dir().join(format!("cranium-bench-{}", hex::encode(rand_bytes())));
    tokio::fs::create_dir_all(&work).await.map_err(anyhow::Error::from)?;
    let file = work.join("main.py");
    tokio::fs::write(&file, format!("{GUARD}\n{}", q.code)).await.map_err(anyhow::Error::from)?;

    let mut cmd = crate::process::tokio_command(&py);
    cmd.arg("-I")
        .arg(&file)
        .current_dir(&work)
        .env_clear()
        .env("PYTHONHASHSEED", "0")
        .env("PYTHONIOENCODING", "utf-8")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);
    if let Some(p) = std::env::var_os("PATH") {
        cmd.env("PATH", p);
    }
    let started = std::time::Instant::now();
    let mut child = cmd.spawn().map_err(|e| ApiError::bad(format!("couldn't start Python: {e}")))?;
    if let Some(mut si) = child.stdin.take() {
        let input = q.stdin.unwrap_or_default();
        tokio::spawn(async move {
            use tokio::io::AsyncWriteExt;
            let _ = si.write_all(input.as_bytes()).await;
        });
    }
    let timeout = Duration::from_millis(q.timeout_ms.unwrap_or(10_000).clamp(100, 120_000));
    let out = tokio::time::timeout(timeout, child.wait_with_output()).await;
    let _ = tokio::fs::remove_dir_all(&work).await;
    let ms = started.elapsed().as_millis() as u64;
    match out {
        Err(_) => Ok(Json(json!({ "ok": false, "timed_out": true, "stdout": "", "stderr": "", "ms": ms }))),
        Ok(Err(e)) => Err(anyhow::Error::from(e).into()),
        Ok(Ok(o)) => Ok(Json(json!({
            "ok": o.status.success(),
            "timed_out": false,
            "code": o.status.code(),
            "stdout": tail(&o.stdout, 4000),
            "stderr": tail(&o.stderr, 2000),
            "ms": ms,
        }))),
    }
}

use crate::api::Body;

fn tail(b: &[u8], n: usize) -> String {
    let s = String::from_utf8_lossy(b);
    if s.len() <= n {
        return s.into_owned();
    }
    let mut i = s.len() - n;
    while !s.is_char_boundary(i) {
        i += 1;
    }
    format!("…{}", &s[i..])
}

fn rand_bytes() -> [u8; 8] {
    let mut b = [0u8; 8];
    let _ = getrandom::fill(&mut b);
    b
}
