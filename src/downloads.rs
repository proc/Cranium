//! Model downloads that run in the engine, not in whatever window started
//! them. The queue is saved to `~/.cranium/downloads.json`: unfinished
//! downloads pick up where they left off when Cranium starts again, and a
//! dropped connection is retried with backoff. Files resume from their
//! `.partial` (see [`crate::hf`]), so nothing is downloaded twice.

use crate::hf::{Hub, Progress};
use crate::runner::Runner;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// How many downloads run at once; the rest wait their turn.
const CONCURRENT: usize = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum State {
    Queued,
    Downloading,
    /// Waiting to retry after an error.
    Retrying,
    Paused,
    Failed,
    Done,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Job {
    pub name: String,
    pub state: State,
    /// What's happening, e.g. "pulling manifest", "verifying model".
    pub status: String,
    pub total: u64,
    pub completed: u64,
    #[serde(default)]
    pub bytes_per_sec: f64,
    pub error: Option<String>,
    /// Failed attempts in a row (resets on progress).
    #[serde(default)]
    pub attempts: u32,
    /// Seconds until the next retry, while `Retrying`.
    #[serde(skip_deserializing)]
    pub retry_in: Option<u64>,
    pub added_at: chrono::DateTime<chrono::Utc>,
    pub finished_at: Option<chrono::DateTime<chrono::Utc>>,
}

struct Entry {
    job: Job,
    task: Option<tokio::task::AbortHandle>,
    retry_at: Option<Instant>,
    /// Per-file progress (`digest` → (total, completed)).
    parts: HashMap<String, (u64, u64)>,
    rate: (Instant, u64),
}

pub struct Downloads {
    entries: Mutex<Vec<Entry>>,
    hub: Arc<Hub>,
    runner: Arc<Runner>,
}

fn path() -> std::path::PathBuf {
    crate::config::home().join("downloads.json")
}

impl Downloads {
    /// Load the saved queue and resume anything unfinished.
    pub fn start(hub: Arc<Hub>, runner: Arc<Runner>) -> Arc<Self> {
        let saved: Vec<Job> = std::fs::read_to_string(path())
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default();
        let entries = saved
            .into_iter()
            .map(|mut job| {
                if matches!(
                    job.state,
                    State::Downloading | State::Retrying | State::Queued
                ) {
                    job.state = State::Queued;
                    job.status = "waiting to resume".into();
                }
                job.bytes_per_sec = 0.0;
                Entry {
                    job,
                    task: None,
                    retry_at: None,
                    parts: HashMap::new(),
                    rate: (Instant::now(), 0),
                }
            })
            .collect();
        let d = Arc::new(Self {
            entries: Mutex::new(entries),
            hub,
            runner,
        });
        let weak = Arc::downgrade(&d);
        tokio::spawn(async move {
            let mut n = 0u64;
            loop {
                match weak.upgrade() {
                    Some(d) => {
                        d.tick();
                        // Keep the saved progress roughly current.
                        n += 1;
                        if n % 5 == 0 && d.list().iter().any(|j| j.state == State::Downloading) {
                            d.save();
                        }
                    }
                    None => break,
                }
                tokio::time::sleep(Duration::from_secs(1)).await;
            }
        });
        d
    }

    pub fn list(&self) -> Vec<Job> {
        let now = Instant::now();
        self.entries
            .lock()
            .unwrap()
            .iter()
            .map(|e| {
                let mut j = e.job.clone();
                j.retry_in = e
                    .retry_at
                    .map(|t| t.saturating_duration_since(now).as_secs());
                j
            })
            .collect()
    }

    /// Queue a download (or resume a paused/failed one).
    pub fn add(self: &Arc<Self>, name: &str) -> Job {
        let name = crate::store::normalize(name);
        let mut es = self.entries.lock().unwrap();
        match es.iter_mut().find(|e| e.job.name == name) {
            Some(e) => {
                if !matches!(e.job.state, State::Downloading | State::Queued) {
                    e.job.state = State::Queued;
                    e.job.status = "queued".into();
                    e.job.error = None;
                    e.job.attempts = 0;
                    e.job.finished_at = None;
                    e.retry_at = None;
                }
            }
            None => es.push(Entry {
                job: Job {
                    name: name.clone(),
                    state: State::Queued,
                    status: "queued".into(),
                    total: 0,
                    completed: 0,
                    bytes_per_sec: 0.0,
                    error: None,
                    attempts: 0,
                    retry_in: None,
                    added_at: chrono::Utc::now(),
                    finished_at: None,
                },
                task: None,
                retry_at: None,
                parts: HashMap::new(),
                rate: (Instant::now(), 0),
            }),
        }
        let job = es.iter().find(|e| e.job.name == name).unwrap().job.clone();
        drop(es);
        self.save();
        self.tick();
        job
    }

    /// Stop for now; the partial file is kept and it won't resume on its own.
    pub fn pause(self: &Arc<Self>, name: &str) {
        self.update(name, |e| {
            if let Some(t) = e.task.take() {
                t.abort();
            }
            if e.job.state != State::Done {
                e.job.state = State::Paused;
                e.job.status = "paused".into();
                e.job.bytes_per_sec = 0.0;
                e.retry_at = None;
            }
        });
        self.save();
        self.tick();
    }

    /// Forget a download. Unfinished ones are cancelled and their partial
    /// files deleted.
    pub fn remove(self: &Arc<Self>, name: &str) {
        let removed = {
            let mut es = self.entries.lock().unwrap();
            let i = es.iter().position(|e| e.job.name == name);
            i.map(|i| es.remove(i))
        };
        if let Some(mut e) = removed {
            if let Some(t) = e.task.take() {
                t.abort();
            }
            if e.job.state != State::Done {
                self.delete_partials(&e.job.name);
            }
        }
        self.save();
        self.tick();
    }

    /// Remove finished downloads from the list.
    pub fn clear_finished(&self) {
        self.entries
            .lock()
            .unwrap()
            .retain(|e| e.job.state != State::Done);
        self.save();
    }

    fn delete_partials(&self, name: &str) {
        let repo = crate::store::strip_tag(name)
            .split('@')
            .next()
            .unwrap_or("");
        if repo.split('/').count() != 2 {
            return;
        }
        let dir = self.runner.store().models_dir().join(repo);
        for f in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
            if f.file_name().to_string_lossy().ends_with(".partial") {
                let _ = std::fs::remove_file(f.path());
            }
        }
        let _ = std::fs::remove_dir(&dir); // only if now empty
    }

    fn update(&self, name: &str, f: impl FnOnce(&mut Entry)) {
        if let Some(e) = self
            .entries
            .lock()
            .unwrap()
            .iter_mut()
            .find(|e| e.job.name == name)
        {
            f(e);
        }
    }

    fn save(&self) {
        let jobs: Vec<Job> = self
            .entries
            .lock()
            .unwrap()
            .iter()
            .map(|e| e.job.clone())
            .collect();
        let p = path();
        let tmp = p.with_extension("json.tmp");
        if let Ok(data) = serde_json::to_vec_pretty(&jobs)
            && std::fs::write(&tmp, data).is_ok()
        {
            let _ = std::fs::rename(tmp, p);
        }
    }

    /// Start queued downloads (and due retries) while there's room.
    fn tick(self: &Arc<Self>) {
        let now = Instant::now();
        let mut start = vec![];
        {
            let mut es = self.entries.lock().unwrap();
            for e in es.iter_mut() {
                if e.job.state == State::Retrying && e.retry_at.is_some_and(|t| t <= now) {
                    e.job.state = State::Queued;
                    e.retry_at = None;
                }
            }
            let mut running = es
                .iter()
                .filter(|e| e.job.state == State::Downloading)
                .count();
            for e in es.iter_mut() {
                if running >= CONCURRENT {
                    break;
                }
                if e.job.state == State::Queued {
                    e.job.state = State::Downloading;
                    e.job.status = "starting".into();
                    e.parts.clear();
                    e.rate = (Instant::now(), u64::MAX);
                    start.push(e.job.name.clone());
                    running += 1;
                }
            }
        }
        for name in start {
            self.spawn(name);
        }
    }

    fn spawn(self: &Arc<Self>, name: String) {
        let d = self.clone();
        let n = name.clone();
        let handle = tokio::spawn(async move {
            let d2 = d.clone();
            let n2 = n.clone();
            let res = d
                .hub
                .pull(d.runner.store(), &n, move |p| d2.progress(&n2, p))
                .await;
            d.finish(&n, res.map(|_| ()));
        });
        self.update(&name, |e| e.task = Some(handle.abort_handle()));
    }

    fn progress(&self, name: &str, p: Progress) {
        self.update(name, |e| match p {
            Progress::Status { status } => {
                if status != "success" {
                    e.job.status = status;
                }
            }
            Progress::Download {
                digest,
                total,
                completed,
                ..
            } => {
                e.parts.insert(digest, (total, completed));
                let total: u64 = e.parts.values().map(|p| p.0).sum();
                let done: u64 = e.parts.values().map(|p| p.1).sum();
                let (t0, b0) = e.rate;
                let dt = t0.elapsed().as_secs_f64();
                if b0 == u64::MAX {
                    // First report: a resumed download starts part-way.
                    e.rate = (Instant::now(), done);
                } else if dt >= 0.7 {
                    let inst = done.saturating_sub(b0) as f64 / dt;
                    e.job.bytes_per_sec = if e.job.bytes_per_sec > 0.0 {
                        e.job.bytes_per_sec * 0.6 + inst * 0.4
                    } else {
                        inst
                    };
                    e.rate = (Instant::now(), done);
                }
                if done > e.job.completed {
                    e.job.attempts = 0; // making progress again
                }
                // Totals grow as each file starts; never report going backwards.
                e.job.total = e.job.total.max(total);
                e.job.completed = done;
                e.job.status = "downloading".into();
                e.job.error = None;
            }
        });
    }

    fn finish(self: &Arc<Self>, name: &str, res: anyhow::Result<()>) {
        self.update(name, |e| {
            e.task = None;
            e.job.bytes_per_sec = 0.0;
            match res {
                Ok(()) => {
                    e.job.state = State::Done;
                    e.job.status = "done".into();
                    e.job.completed = e.job.total;
                    e.job.error = None;
                    e.job.finished_at = Some(chrono::Utc::now());
                }
                Err(err) => {
                    let msg = format!("{err:#}");
                    e.job.error = Some(msg.clone());
                    if permanent(&msg) {
                        e.job.state = State::Failed;
                        e.job.status = "failed".into();
                        e.job.finished_at = Some(chrono::Utc::now());
                    } else {
                        // Network trouble: try again, backing off up to 5 minutes.
                        e.job.attempts += 1;
                        let wait = (5u64 << e.job.attempts.min(6)).min(300);
                        e.job.state = State::Retrying;
                        e.job.status = "connection lost — will retry".into();
                        e.retry_at = Some(Instant::now() + Duration::from_secs(wait));
                        tracing::warn!("download {name} failed, retrying in {wait}s: {msg}");
                    }
                }
            }
        });
        self.save();
        self.tick();
    }
}

/// Errors retrying won't fix.
fn permanent(msg: &str) -> bool {
    let m = msg.to_lowercase();
    [
        "not found",
        "denied",
        "gated",
        "private",
        "no quantisation matching",
        "no gguf",
        "no .gguf",
        "contains no",
        "runs only on apple silicon",
        "doesn't look like an mlx model",
        "expected a hugging face repo",
        "invalid model name",
        "no space left",
    ]
    .iter()
    .any(|k| m.contains(k))
}

#[cfg(test)]
mod tests {
    #[test]
    fn classifies_errors() {
        assert!(super::permanent("repository a/b not found on Hugging Face"));
        assert!(super::permanent("access to x denied; it may be gated"));
        assert!(!super::permanent(
            "downloading m.gguf: error decoding response body: connection reset"
        ));
        assert!(!super::permanent("error sending request: dns error"));
    }
}
