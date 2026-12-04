//! Benchmarks: datasets from Hugging Face (cached on disk), saved runs,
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

const HF: &str = "https://huggingface.co";
/// Files up to this size are downloaded whole; bigger ones column by column.
const WHOLE_FILE: u64 = 48 << 20;

fn dir() -> PathBuf {
    crate::config::home().join("bench")
}

/// Routes the app and signed-in browsers can use.
pub fn routes() -> Router<Arc<AppState>> {
    Router::new()
        .route("/api/bench/hf/splits", get(splits))
        .route("/api/bench/hf/table", get(table))
        .route("/api/bench/runs", get(runs_list))
        .route("/api/bench/runs/{id}", axum::routing::put(run_save).delete(run_delete))
}

/// Routes only the local (loopback) listener serves: running code.
pub fn local_routes() -> Router<Arc<AppState>> {
    Router::new().route("/api/bench/python", post(python))
}

// ---------- datasets ----------
//
// Hugging Face converts every dataset to Parquet. Reading those files from
// its CDN takes one request per file (or per column for huge files), where
// the datasets server's row API takes one per page and is rate-limited
// hard. Each table is converted to JSON once and kept on disk.

#[derive(Deserialize)]
struct TableQ {
    dataset: String,
    #[serde(default)]
    config: Option<String>,
    #[serde(default)]
    split: Option<String>,
    /// Comma-separated top-level columns to keep; all when empty.
    #[serde(default)]
    columns: Option<String>,
}

fn safe(s: &str) -> bool {
    !s.is_empty() && s.len() < 200 && s.chars().all(|c| c.is_ascii_alphanumeric() || "-_./".contains(c)) && !s.contains("..")
}

fn cache_path(kind: &str, key: &str) -> PathBuf {
    dir().join("cache").join(format!("{kind}-{}.json", hex::encode(Sha256::digest(key.as_bytes()))))
}

async fn write_cache(path: &std::path::Path, body: &[u8]) {
    let _ = tokio::fs::create_dir_all(path.parent().unwrap()).await;
    let tmp = path.with_extension("tmp");
    if tokio::fs::write(&tmp, body).await.is_ok() {
        let _ = tokio::fs::rename(&tmp, path).await;
    }
}

fn hf_get(s: &AppState, url: &str) -> reqwest::RequestBuilder {
    let r = s.http.get(url).header("user-agent", concat!("cranium/", env!("CARGO_PKG_VERSION")));
    // reqwest drops the token when a redirect leaves huggingface.co (the CDN).
    match s.live.read().unwrap().hf_token.clone().filter(|t| !t.is_empty()) {
        Some(t) => r.bearer_auth(t),
        None => r,
    }
}

fn upstream(dataset: &str, status: reqwest::StatusCode) -> ApiError {
    let msg = if status.as_u16() == 429 {
        "Hugging Face is rate-limiting this connection. Wait a few minutes, or add a Hugging Face token in Settings for a higher limit.".to_string()
    } else if status.as_u16() == 401 || status.as_u16() == 404 {
        format!("{dataset} isn't available on Hugging Face ({status}).")
    } else {
        format!("Hugging Face returned {status} for {dataset}.")
    };
    ApiError(StatusCode::BAD_GATEWAY, msg)
}

/// `{config: {split: [parquet urls]}}` for a dataset.
async fn parquet_index(s: &AppState, dataset: &str) -> Result<Value, ApiError> {
    if !safe(dataset) {
        return Err(ApiError::bad("bad dataset name"));
    }
    let path = cache_path("splits", dataset);
    if let Ok(b) = tokio::fs::read(&path).await
        && let Ok(v) = serde_json::from_slice::<Value>(&b)
    {
        return Ok(v);
    }
    let r = hf_get(s, &format!("{HF}/api/datasets/{dataset}/parquet"))
        .timeout(Duration::from_secs(60))
        .send()
        .await
        .map_err(|e| ApiError(StatusCode::BAD_GATEWAY, format!("couldn't reach Hugging Face: {e}")))?;
    if !r.status().is_success() {
        return Err(upstream(dataset, r.status()));
    }
    let body = r.bytes().await.map_err(anyhow::Error::from)?;
    let v: Value = serde_json::from_slice(&body).map_err(|e| ApiError(StatusCode::BAD_GATEWAY, format!("unexpected answer from Hugging Face: {e}")))?;
    write_cache(&path, &body).await;
    Ok(v)
}

/// Configs and splits, with the number of Parquet files of each.
async fn splits(State(s): S, Query(q): Query<TableQ>) -> ApiResult<Json<Value>> {
    let idx = parquet_index(&s, &q.dataset).await?;
    let mut out = serde_json::Map::new();
    for (config, sp) in idx.as_object().into_iter().flatten() {
        let mut m = serde_json::Map::new();
        for (split, files) in sp.as_object().into_iter().flatten() {
            m.insert(split.clone(), json!(files.as_array().map_or(0, |a| a.len())));
        }
        out.insert(config.clone(), Value::Object(m));
    }
    Ok(Json(Value::Object(out)))
}

/// Every row of one config/split, as a JSON array.
async fn table(State(s): S, Query(q): Query<TableQ>) -> ApiResult {
    let (Some(config), Some(split)) = (q.config.as_deref(), q.split.as_deref()) else {
        return Err(ApiError::bad("config and split are required"));
    };
    let columns: Vec<String> = q.columns.as_deref().unwrap_or("").split(',').map(str::trim).filter(|c| !c.is_empty()).map(String::from).collect();
    let path = cache_path("table", &format!("{}|{config}|{split}|{}", q.dataset, columns.join(",")));
    if let Ok(body) = tokio::fs::read(&path).await {
        return Ok(json_response(body));
    }
    let idx = parquet_index(&s, &q.dataset).await?;
    let urls: Vec<String> = idx[config][split]
        .as_array()
        .ok_or_else(|| ApiError::bad(format!("{} has no {config}/{split}", q.dataset)))?
        .iter()
        .filter_map(|u| u.as_str().map(String::from))
        .collect();

    // Big tables come in several files; a couple of downloads at a time.
    static GATE: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(4);
    let _permit = GATE.acquire().await.map_err(anyhow::Error::from)?;
    let mut rows: Vec<Value> = Vec::new();
    for url in urls {
        rows.extend(read_parquet(&s, &q.dataset, &url, &columns).await?);
    }
    let body = serde_json::to_vec(&rows).map_err(anyhow::Error::from)?;
    write_cache(&path, &body).await;
    Ok(json_response(body))
}

/// The rows of one Parquet file, keeping only `columns` (all when empty).
async fn read_parquet(s: &AppState, dataset: &str, url: &str, columns: &[String]) -> Result<Vec<Value>, ApiError> {
    // Follow the redirects to the CDN once and learn the size from a 1-byte range.
    let r = hf_get(s, url)
        .header(reqwest::header::RANGE, "bytes=0-0")
        .timeout(Duration::from_secs(60))
        .send()
        .await
        .map_err(|e| ApiError(StatusCode::BAD_GATEWAY, format!("couldn't reach Hugging Face: {e}")))?;
    if !r.status().is_success() {
        return Err(upstream(dataset, r.status()));
    }
    let len = r
        .headers()
        .get(reqwest::header::CONTENT_RANGE)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.rsplit('/').next())
        .and_then(|v| v.parse::<u64>().ok())
        .ok_or_else(|| ApiError(StatusCode::BAD_GATEWAY, "Hugging Face didn't say how big the file is".into()))?;
    let file = RemoteFile {
        url: r.url().to_string(),
        len,
        http: s.http.clone(),
        rt: tokio::runtime::Handle::current(),
        cache: Default::default(),
    };
    let columns = columns.to_vec();
    tokio::task::spawn_blocking(move || -> anyhow::Result<Vec<Value>> {
        if len <= WHOLE_FILE {
            let all = file.fetch(0, len)?;
            rows_of(all, &columns, |_| Ok(()))
        } else {
            let file = Arc::new(file);
            let f2 = file.clone();
            rows_of(ArcFile(file), &columns, move |ranges| f2.prefetch(ranges))
        }
    })
    .await
    .map_err(anyhow::Error::from)?
    .map_err(|e| ApiError(StatusCode::BAD_GATEWAY, format!("reading {dataset}: {e:#}")))
}

/// Decode rows, projecting to `columns`. `prefetch` gets the byte ranges of
/// the column chunks that will be read, before any is.
fn rows_of<R: parquet::file::reader::ChunkReader + 'static>(
    reader: R,
    columns: &[String],
    prefetch: impl FnOnce(Vec<(u64, u64)>) -> anyhow::Result<()>,
) -> anyhow::Result<Vec<Value>> {
    use parquet::file::reader::{FileReader, SerializedFileReader};
    use parquet::schema::types::Type;
    let file = SerializedFileReader::new(reader)?;
    let meta = file.metadata();
    let root = meta.file_metadata().schema();
    let keep = |name: &str| columns.is_empty() || columns.iter().any(|c| c == name);
    let fields: Vec<_> = root.get_fields().iter().filter(|f| keep(f.name())).cloned().collect();
    let mut ranges = Vec::new();
    for rg in meta.row_groups() {
        for c in rg.columns() {
            if keep(c.column_path().parts()[0].as_str()) {
                let (start, len) = c.byte_range();
                ranges.push((start, len));
            }
        }
    }
    prefetch(ranges)?;
    let projection = Type::group_type_builder(root.name()).with_fields(fields).build()?;
    let mut out = Vec::with_capacity(meta.file_metadata().num_rows().max(0) as usize);
    for row in file.get_row_iter(Some(projection))? {
        out.push(row?.to_json_value());
    }
    Ok(out)
}

/// A file on the CDN, read with range requests and kept in memory by range.
struct RemoteFile {
    url: String,
    len: u64,
    http: reqwest::Client,
    rt: tokio::runtime::Handle,
    cache: std::sync::Mutex<Vec<(u64, bytes::Bytes)>>,
}

impl RemoteFile {
    fn fetch(&self, start: u64, len: u64) -> anyhow::Result<bytes::Bytes> {
        use anyhow::Context;
        let end = (start + len).min(self.len);
        if end <= start {
            return Ok(bytes::Bytes::new());
        }
        let mut wait = Duration::from_secs(1);
        let mut tries = 0;
        loop {
            let res = self.rt.block_on(async {
                let r = self
                    .http
                    .get(&self.url)
                    .header(reqwest::header::RANGE, format!("bytes={start}-{}", end - 1))
                    .timeout(Duration::from_secs(300))
                    .send()
                    .await?
                    .error_for_status()?;
                r.bytes().await
            });
            match res {
                Ok(b) if b.len() as u64 == end - start => return Ok(b),
                Ok(b) if start == 0 && b.len() as u64 == self.len => return Ok(b.slice(..(end as usize))),
                Ok(b) => anyhow::bail!("expected {} bytes, got {}", end - start, b.len()),
                Err(e) if tries < 3 => {
                    tracing::debug!("benchmark data: retrying a range ({e})");
                    std::thread::sleep(wait);
                    wait *= 3;
                    tries += 1;
                }
                Err(e) => return Err(e).context("downloading dataset file"),
            }
        }
    }

    /// Fetch ranges (merged when close together) into the cache.
    fn prefetch(&self, mut ranges: Vec<(u64, u64)>) -> anyhow::Result<()> {
        ranges.sort();
        let mut merged: Vec<(u64, u64)> = Vec::new();
        for (s, l) in ranges {
            match merged.last_mut() {
                Some((ms, ml)) if s <= *ms + *ml + (1 << 20) => *ml = (*ml).max(s + l - *ms),
                _ => merged.push((s, l)),
            }
        }
        for (s, l) in merged {
            let b = self.fetch(s, l)?;
            self.cache.lock().unwrap().push((s, b));
        }
        Ok(())
    }

    fn cached(&self, start: u64, len: u64) -> Option<bytes::Bytes> {
        let c = self.cache.lock().unwrap();
        c.iter().find_map(|(s, b)| {
            let end = s + b.len() as u64;
            (start >= *s && start + len <= end).then(|| b.slice((start - s) as usize..(start - s + len) as usize))
        })
    }
}

/// `ChunkReader` for a shared `RemoteFile`.
struct ArcFile(Arc<RemoteFile>);

impl parquet::file::reader::Length for ArcFile {
    fn len(&self) -> u64 {
        self.0.len
    }
}

impl parquet::file::reader::ChunkReader for ArcFile {
    type T = bytes::buf::Reader<bytes::Bytes>;

    fn get_read(&self, start: u64) -> parquet::errors::Result<Self::T> {
        use bytes::Buf;
        // Readers are used for page headers and the footer; serve the rest of
        // the cached range that holds `start`, or fetch a megabyte.
        let hit = {
            let c = self.0.cache.lock().unwrap();
            c.iter().find_map(|(s, b)| {
                let end = s + b.len() as u64;
                (start >= *s && start < end).then(|| b.slice((start - s) as usize..))
            })
        };
        let b = match hit {
            Some(b) => b,
            None => {
                let b = self.0.fetch(start, 1 << 20).map_err(|e| parquet::errors::ParquetError::External(e.into()))?;
                self.0.cache.lock().unwrap().push((start, b.clone()));
                b
            }
        };
        Ok(b.reader())
    }

    fn get_bytes(&self, start: u64, length: usize) -> parquet::errors::Result<bytes::Bytes> {
        if let Some(b) = self.0.cached(start, length as u64) {
            return Ok(b);
        }
        let b = self.0.fetch(start, length as u64).map_err(|e| parquet::errors::ParquetError::External(e.into()))?;
        self.0.cache.lock().unwrap().push((start, b.clone()));
        Ok(b)
    }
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
