//! Request statistics: what's in flight, what finished, how fast.
//!
//! Every API request gets a [`Track`]. It follows the request through
//! loading → generating → done/failed/cancelled. Dropping the last handle
//! without finishing (e.g. the client disconnected mid-stream) records the
//! request as cancelled. All data is in memory and resets on restart.

use chrono::{DateTime, Utc};
use serde::Serialize;
use serde_json::Value;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

tokio::task_local! {
    /// Name of the API key a public request came in with (set by the public listener).
    pub static CLIENT: String;
}

const RECENT: usize = 200;
/// Finished requests whose contents (prompt and reply) are kept.
const KEEP_CONTENTS: usize = 50;
/// Longest single string kept from a request or reply.
const MAX_TEXT: usize = 256 * 1024;
const BUCKET_SECS: i64 = 10;
/// One hour of 10-second buckets.
const BUCKETS: usize = 360;

#[derive(Debug, Clone, Default, Serialize)]
pub struct Counters {
    pub requests: u64,
    pub ok: u64,
    pub errors: u64,
    pub cancelled: u64,
    pub prompt_tokens: u64,
    pub gen_tokens: u64,
    /// Time spent generating (for token-weighted tok/s).
    pub gen_ms: f64,
    pub ttft_ms_sum: f64,
    pub ttft_n: u64,
}

impl Counters {
    fn add(&mut self, r: &Record) {
        self.requests += 1;
        match r.status {
            Status::Ok => self.ok += 1,
            Status::Error => self.errors += 1,
            Status::Cancelled => self.cancelled += 1,
        }
        self.prompt_tokens += r.prompt_tokens;
        self.gen_tokens += r.gen_tokens;
        self.gen_ms += r.gen_ms;
        if let Some(t) = r.ttft_ms {
            self.ttft_ms_sum += t;
            self.ttft_n += 1;
        }
    }
    pub fn tok_per_sec(&self) -> Option<f64> {
        (self.gen_ms > 0.0).then(|| self.gen_tokens as f64 / (self.gen_ms / 1000.0))
    }
    pub fn avg_ttft_ms(&self) -> Option<f64> {
        (self.ttft_n > 0).then(|| self.ttft_ms_sum / self.ttft_n as f64)
    }
}

#[derive(Debug, Clone, Copy, Serialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum Status {
    Ok,
    Error,
    Cancelled,
}

#[derive(Debug, Clone, Serialize)]
pub struct Record {
    pub id: u64,
    pub model: String,
    /// API key name for public requests; None = local.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub client: Option<String>,
    pub endpoint: String,
    pub status: Status,
    pub started_at: DateTime<Utc>,
    pub duration_ms: f64,
    pub ttft_ms: Option<f64>,
    pub prompt_tokens: u64,
    pub gen_tokens: u64,
    pub gen_ms: f64,
    pub tok_per_sec: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Bucket {
    /// Unix seconds at the start of the bucket.
    pub t: i64,
    pub requests: u64,
    pub errors: u64,
    pub prompt_tokens: u64,
    pub gen_tokens: u64,
    pub gen_ms: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct InFlight {
    pub id: u64,
    pub model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub client: Option<String>,
    pub endpoint: String,
    /// `loading` (model), `queued` (waiting for a slot), `processing` (reading
    /// the prompt) or `generating`.
    pub phase: &'static str,
    /// Prompt processing progress 0–100, when the backend reports it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub progress_pct: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<u64>,
    pub started_at: DateTime<Utc>,
    pub elapsed_ms: f64,
    /// Streamed chunks so far (≈ tokens).
    pub gen_tokens: u64,
    pub tok_per_sec: Option<f64>,
}

struct Live {
    model: String,
    client: Option<String>,
    endpoint: String,
    started: Instant,
    started_at: DateTime<Utc>,
    first_token: Option<Instant>,
    chunks: u64,
    phase: &'static str,
    /// (processed, total) prompt tokens.
    progress: Option<(u64, u64)>,
    /// The model's parallel slots; `None` when unknown (remote server).
    slots: Option<u32>,
}

/// What a request asked and what the model has answered so far.
#[derive(Debug, Clone, Default, Serialize)]
pub struct Contents {
    /// The request as sent to the model (images replaced by placeholders).
    pub request: Option<Value>,
    pub content: String,
    pub reasoning: String,
    pub tool_calls: Vec<Value>,
    /// Some text was cut to keep memory bounded.
    pub truncated: bool,
}

impl Contents {
    fn push(&mut self, content: &str, reasoning: &str) {
        for (dst, src) in [(&mut self.content, content), (&mut self.reasoning, reasoning)] {
            if dst.len() + src.len() <= MAX_TEXT {
                dst.push_str(src);
            } else if !src.is_empty() {
                self.truncated = true;
            }
        }
    }
}

/// Drop image data and cut very long strings so a request stays small.
fn slim(v: &mut Value, truncated: &mut bool) {
    match v {
        Value::String(s) if s.len() > 4096 && (s.starts_with("data:") || looks_base64(s)) => {
            let kind = if s.starts_with("data:image") || !s.starts_with("data:") { "image" } else { "file" };
            *s = format!("[{kind} · {} KB]", s.len() * 3 / 4 / 1024);
        }
        Value::String(s) if s.len() > MAX_TEXT => {
            let mut cut = MAX_TEXT;
            while !s.is_char_boundary(cut) {
                cut -= 1;
            }
            let rest = s.len() - cut;
            s.truncate(cut);
            s.push_str(&format!("… [{rest} more bytes]"));
            *truncated = true;
        }
        Value::Array(a) => a.iter_mut().for_each(|x| slim(x, truncated)),
        Value::Object(o) => o.values_mut().for_each(|x| slim(x, truncated)),
        _ => {}
    }
}

fn looks_base64(s: &str) -> bool {
    s.bytes().take(512).all(|b| b.is_ascii_alphanumeric() || b == b'+' || b == b'/' || b == b'=')
}

#[derive(Debug, Clone, Serialize)]
pub struct RequestContents {
    pub id: u64,
    pub model: String,
    pub endpoint: String,
    /// Still running (the reply may grow).
    pub live: bool,
    #[serde(flatten)]
    pub contents: Contents,
}

#[derive(Default)]
struct Inner {
    live: HashMap<u64, Live>,
    contents: HashMap<u64, Contents>,
    /// Finished requests with contents, oldest first.
    kept: VecDeque<u64>,
    totals: Counters,
    models: HashMap<String, Counters>,
    endpoints: HashMap<String, Counters>,
    recent: VecDeque<Record>,
    buckets: VecDeque<Bucket>,
}

pub struct Stats {
    started: Instant,
    next: AtomicU64,
    inner: Mutex<Inner>,
}

impl Default for Stats {
    fn default() -> Self {
        Self {
            started: Instant::now(),
            next: AtomicU64::new(1),
            inner: Mutex::default(),
        }
    }
}

/// Outcome details when a request finishes.
#[derive(Debug, Default)]
pub struct Done {
    pub prompt_tokens: u64,
    pub gen_tokens: u64,
    /// Generation time as reported by the backend, if any.
    pub gen_ms: Option<f64>,
}

/// Time to first token for a reply that wasn't streamed, from the backend's own
/// generation time: everything before generation (load, queue, prompt) plus one
/// token's worth of generating.
fn ttft_from_timings(duration_ms: f64, gen_ms: Option<f64>, gen_tokens: u64) -> Option<f64> {
    let g = gen_ms.filter(|ms| *ms > 0.0 && gen_tokens > 0)?;
    Some((duration_ms - g + g / gen_tokens as f64).max(0.0))
}

/// Are all of `l`'s model's slots held by requests that reached it first?
fn waiting_for_slot(live: &HashMap<u64, Live>, l: &Live) -> bool {
    let Some(slots) = l.slots else {
        return false;
    };
    let ahead = live
        .values()
        .filter(|o| o.model == l.model && o.phase != "loading" && o.started < l.started)
        .count();
    ahead >= slots as usize
}

impl Stats {
    /// A request's prompt and reply, while it runs and for a while after.
    pub fn contents(&self, id: u64) -> Option<RequestContents> {
        let g = self.inner.lock().unwrap();
        let c = g.contents.get(&id)?.clone();
        if let Some(l) = g.live.get(&id) {
            return Some(RequestContents { id, model: l.model.clone(), endpoint: l.endpoint.clone(), live: true, contents: c });
        }
        let r = g.recent.iter().find(|r| r.id == id)?;
        Some(RequestContents { id, model: r.model.clone(), endpoint: r.endpoint.clone(), live: false, contents: c })
    }

    pub fn track(self: &Arc<Self>, model: &str, endpoint: &str) -> Track {
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        self.inner.lock().unwrap().live.insert(
            id,
            Live {
                model: model.to_string(),
                client: CLIENT.try_with(|c| c.clone()).ok(),
                endpoint: endpoint.to_string(),
                started: Instant::now(),
                started_at: Utc::now(),
                first_token: None,
                chunks: 0,
                phase: "loading",
                progress: None,
                slots: None,
            },
        );
        Track(Arc::new(TrackInner {
            stats: self.clone(),
            id,
            finished: Mutex::new(false),
        }))
    }

    fn finish(&self, id: u64, status: Status, done: Done, error: Option<String>) {
        let mut g = self.inner.lock().unwrap();
        let Some(live) = g.live.remove(&id) else {
            return;
        };
        if g.contents.contains_key(&id) {
            g.kept.push_back(id);
            while g.kept.len() > KEEP_CONTENTS {
                let old = g.kept.pop_front().unwrap();
                g.contents.remove(&old);
            }
        }
        let now = Instant::now();
        let duration_ms = (now - live.started).as_secs_f64() * 1e3;
        let ttft_ms = live
            .first_token
            .map(|t| (t - live.started).as_secs_f64() * 1e3)
            .or_else(|| ttft_from_timings(duration_ms, done.gen_ms, done.gen_tokens));
        // Prefer the backend's own generation time; else measure from first token.
        let gen_ms = done
            .gen_ms
            .filter(|ms| *ms > 0.0)
            .or_else(|| live.first_token.map(|t| (now - t).as_secs_f64() * 1e3))
            .unwrap_or(0.0);
        let gen_tokens = if done.gen_tokens > 0 {
            done.gen_tokens
        } else {
            live.chunks
        };
        let r = Record {
            id,
            model: live.model,
            client: live.client,
            endpoint: live.endpoint,
            status,
            started_at: live.started_at,
            duration_ms,
            ttft_ms,
            prompt_tokens: done.prompt_tokens,
            gen_tokens,
            gen_ms,
            tok_per_sec: (gen_ms > 0.0 && gen_tokens > 0)
                .then(|| gen_tokens as f64 / (gen_ms / 1000.0)),
            error,
        };
        g.totals.add(&r);
        g.models.entry(r.model.clone()).or_default().add(&r);
        g.endpoints.entry(r.endpoint.clone()).or_default().add(&r);
        // Time buckets.
        let t = Utc::now().timestamp() / BUCKET_SECS * BUCKET_SECS;
        if g.buckets.back().is_none_or(|b| b.t != t) {
            g.buckets.push_back(Bucket {
                t,
                ..Default::default()
            });
            while g.buckets.len() > BUCKETS {
                g.buckets.pop_front();
            }
        }
        let b = g.buckets.back_mut().unwrap();
        b.requests += 1;
        b.errors += (r.status == Status::Error) as u64;
        b.prompt_tokens += r.prompt_tokens;
        b.gen_tokens += r.gen_tokens;
        b.gen_ms += r.gen_ms;
        g.recent.push_front(r);
        g.recent.truncate(RECENT);
    }

    pub fn reset(&self) {
        let mut g = self.inner.lock().unwrap();
        let live = std::mem::take(&mut g.live);
        let mut contents = std::mem::take(&mut g.contents);
        contents.retain(|id, _| live.contains_key(id));
        *g = Inner {
            live,
            contents,
            ..Default::default()
        };
    }

    pub fn snapshot(&self, recent: usize) -> Snapshot {
        let g = self.inner.lock().unwrap();
        let now = Instant::now();
        let mut inflight: Vec<InFlight> =
            g.live
                .iter()
                .map(|(id, l)| {
                    let gen_s = l.first_token.map(|t| (now - t).as_secs_f64());
                    // Non-streaming requests report nothing until they finish,
                        // so "queued" is only true when every slot is taken by
                        // a request that got to the model earlier.
                        let phase = if l.first_token.is_some() {
                            "generating"
                        } else if l.phase == "queued" && !waiting_for_slot(&g.live, l) {
                            "processing"
                        } else {
                            l.phase
                        };
                    InFlight {
                        id: *id,
                        model: l.model.clone(),
                        client: l.client.clone(),
                        endpoint: l.endpoint.clone(),
                        phase,
                        progress_pct: l.progress.filter(|_| l.first_token.is_none()).map(
                            |(p, t)| {
                                if t > 0 {
                                    (p as f64 / t as f64 * 100.0).min(100.0)
                                } else {
                                    0.0
                                }
                            },
                        ),
                        prompt_tokens: l.progress.map(|(_, t)| t),
                        started_at: l.started_at,
                        elapsed_ms: (now - l.started).as_secs_f64() * 1e3,
                        gen_tokens: l.chunks,
                        tok_per_sec: gen_s.filter(|s| *s > 0.2).map(|s| l.chunks as f64 / s),
                    }
                })
                .collect();
        inflight.sort_by_key(|f| f.id);

        // Latency percentiles over recent completed requests.
        let mut lat: Vec<f64> = g
            .recent
            .iter()
            .filter(|r| r.status == Status::Ok)
            .map(|r| r.duration_ms)
            .collect();
        lat.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let pct =
            |p: f64| (!lat.is_empty()).then(|| lat[((lat.len() - 1) as f64 * p).round() as usize]);

        let cutoff = Utc::now().timestamp() - 300;
        let last5: u64 = g
            .buckets
            .iter()
            .filter(|b| b.t >= cutoff)
            .map(|b| b.requests)
            .sum();

        let summarize = |m: &HashMap<String, Counters>| {
            let mut v: Vec<Named> = m
                .iter()
                .map(|(k, c)| Named {
                    name: k.clone(),
                    tok_per_sec: c.tok_per_sec(),
                    avg_ttft_ms: c.avg_ttft_ms(),
                    inflight: g
                        .live
                        .values()
                        .filter(|l| &l.model == k || &l.endpoint == k)
                        .count(),
                    counters: c.clone(),
                })
                .collect();
            v.sort_by(|a, b| b.counters.requests.cmp(&a.counters.requests));
            v
        };

        Snapshot {
            uptime_secs: self.started.elapsed().as_secs(),
            inflight,
            totals: Totals {
                tok_per_sec: g.totals.tok_per_sec(),
                avg_ttft_ms: g.totals.avg_ttft_ms(),
                p50_latency_ms: pct(0.5),
                p95_latency_ms: pct(0.95),
                requests_per_min: last5 as f64 / 5.0,
                counters: g.totals.clone(),
            },
            models: summarize(&g.models),
            endpoints: summarize(&g.endpoints),
            timeline: g.buckets.iter().cloned().collect(),
            bucket_secs: BUCKET_SECS,
            recent: g.recent.iter().take(recent).cloned().collect(),
        }
    }
}

#[derive(Serialize)]
pub struct Named {
    pub name: String,
    #[serde(flatten)]
    pub counters: Counters,
    pub tok_per_sec: Option<f64>,
    pub avg_ttft_ms: Option<f64>,
    pub inflight: usize,
}

#[derive(Serialize)]
pub struct Totals {
    #[serde(flatten)]
    pub counters: Counters,
    pub tok_per_sec: Option<f64>,
    pub avg_ttft_ms: Option<f64>,
    pub p50_latency_ms: Option<f64>,
    pub p95_latency_ms: Option<f64>,
    pub requests_per_min: f64,
}

#[derive(Serialize)]
pub struct Snapshot {
    pub uptime_secs: u64,
    pub inflight: Vec<InFlight>,
    pub totals: Totals,
    pub models: Vec<Named>,
    pub endpoints: Vec<Named>,
    pub timeline: Vec<Bucket>,
    pub bucket_secs: i64,
    pub recent: Vec<Record>,
}

/// Handle for one request. Cheap to clone; the request is recorded as
/// cancelled if every handle is dropped before `ok`/`fail`.
#[derive(Clone)]
pub struct Track(Arc<TrackInner>);

struct TrackInner {
    stats: Arc<Stats>,
    id: u64,
    finished: Mutex<bool>,
}

impl Track {
    /// A chunk of output arrived (first one marks time-to-first-token).
    pub fn chunk(&self) {
        let mut g = self.0.stats.inner.lock().unwrap();
        if let Some(l) = g.live.get_mut(&self.0.id) {
            l.first_token.get_or_insert_with(Instant::now);
            l.chunks += 1;
        }
    }

    /// The model is loaded and the request has been handed to it. It's
    /// shown as waiting for a slot only while more requests are ahead of it
    /// than the model has `slots` (see `snapshot`).
    pub fn queued(&self, slots: Option<u32>) {
        if let Some(l) = self.0.stats.inner.lock().unwrap().live.get_mut(&self.0.id) {
            l.phase = "queued";
            l.slots = slots;
        }
    }

    /// The request body as it goes to the model.
    pub fn request(&self, body: &Value) {
        let mut body = body.clone();
        let mut truncated = false;
        slim(&mut body, &mut truncated);
        let mut g = self.0.stats.inner.lock().unwrap();
        if g.live.contains_key(&self.0.id) {
            let c = g.contents.entry(self.0.id).or_default();
            c.request = Some(body);
            c.truncated |= truncated;
        }
    }

    /// Generated text arrived (a streamed chunk): counts as a token too.
    pub fn output(&self, content: &str, reasoning: &str) {
        let mut g = self.0.stats.inner.lock().unwrap();
        let Some(l) = g.live.get_mut(&self.0.id) else {
            return;
        };
        l.first_token.get_or_insert_with(Instant::now);
        l.chunks += 1;
        g.contents.entry(self.0.id).or_default().push(content, reasoning);
    }

    /// The whole reply at once (non-streaming), or tool calls at the end.
    pub fn reply(&self, content: &str, reasoning: &str, tool_calls: &[Value]) {
        let mut g = self.0.stats.inner.lock().unwrap();
        if !g.live.contains_key(&self.0.id) {
            return;
        }
        let c = g.contents.entry(self.0.id).or_default();
        c.push(content, reasoning);
        c.tool_calls.extend(tool_calls.iter().cloned());
    }

    /// Prompt processing progress from the backend.
    pub fn progress(&self, processed: u64, total: u64) {
        if let Some(l) = self.0.stats.inner.lock().unwrap().live.get_mut(&self.0.id) {
            l.phase = "processing";
            l.progress = Some((processed, total));
        }
    }

    /// Rename the model once it's resolved (requests may use short names).
    pub fn model(&self, name: &str) {
        if let Some(l) = self.0.stats.inner.lock().unwrap().live.get_mut(&self.0.id) {
            l.model = name.to_string();
        }
    }

    fn take(&self) -> bool {
        let mut f = self.0.finished.lock().unwrap();
        !std::mem::replace(&mut *f, true)
    }

    pub fn ok(&self, done: Done) {
        if self.take() {
            self.0.stats.finish(self.0.id, Status::Ok, done, None);
        }
    }

    pub fn fail(&self, error: impl Into<String>) {
        if self.take() {
            self.0.stats.finish(
                self.0.id,
                Status::Error,
                Done::default(),
                Some(error.into()),
            );
        }
    }
}

impl Drop for TrackInner {
    fn drop(&mut self) {
        if !*self.finished.lock().unwrap() {
            self.stats
                .finish(self.id, Status::Cancelled, Done::default(), None);
        }
    }
}

/// Prometheus text format.
pub fn prometheus(s: &Snapshot, loaded: &[crate::runner::RunningModel]) -> String {
    use std::fmt::Write;
    let esc = |v: &str| v.replace('\\', "\\\\").replace('"', "\\\"");
    let mut o = String::new();
    let _ = writeln!(
        o,
        "# HELP cranium_requests_in_flight Requests currently being served.\n# TYPE cranium_requests_in_flight gauge"
    );
    let _ = writeln!(o, "cranium_requests_in_flight {}", s.inflight.len());
    let _ = writeln!(
        o,
        "# HELP cranium_requests_total Completed requests by model and outcome.\n# TYPE cranium_requests_total counter"
    );
    for m in &s.models {
        for (status, n) in [
            ("ok", m.counters.ok),
            ("error", m.counters.errors),
            ("cancelled", m.counters.cancelled),
        ] {
            let _ = writeln!(
                o,
                "cranium_requests_total{{model=\"{}\",status=\"{status}\"}} {n}",
                esc(&m.name)
            );
        }
    }
    let _ = writeln!(
        o,
        "# HELP cranium_tokens_total Tokens processed by model.\n# TYPE cranium_tokens_total counter"
    );
    for m in &s.models {
        let _ = writeln!(
            o,
            "cranium_tokens_total{{model=\"{}\",kind=\"prompt\"}} {}",
            esc(&m.name),
            m.counters.prompt_tokens
        );
        let _ = writeln!(
            o,
            "cranium_tokens_total{{model=\"{}\",kind=\"generated\"}} {}",
            esc(&m.name),
            m.counters.gen_tokens
        );
    }
    let _ = writeln!(
        o,
        "# HELP cranium_generation_seconds_total Time spent generating tokens.\n# TYPE cranium_generation_seconds_total counter"
    );
    for m in &s.models {
        let _ = writeln!(
            o,
            "cranium_generation_seconds_total{{model=\"{}\"}} {:.3}",
            esc(&m.name),
            m.counters.gen_ms / 1000.0
        );
    }
    let _ = writeln!(
        o,
        "# HELP cranium_model_memory_bytes Estimated memory of loaded models.\n# TYPE cranium_model_memory_bytes gauge"
    );
    for r in loaded {
        let _ = writeln!(
            o,
            "cranium_model_memory_bytes{{model=\"{}\",engine=\"{}\"}} {}",
            esc(&r.name),
            r.engine,
            r.size
        );
    }
    let _ = writeln!(
        o,
        "# HELP cranium_uptime_seconds Engine uptime.\n# TYPE cranium_uptime_seconds counter\ncranium_uptime_seconds {}",
        s.uptime_secs
    );
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn queued_only_when_slots_are_full() {
        let s = Arc::new(Stats::default());
        let phase = |id: u64| {
            s.snapshot(10).inflight.iter().find(|f| f.id == id).unwrap().phase
        };
        let a = s.track("m", "/v1/chat/completions");
        std::thread::sleep(std::time::Duration::from_millis(2));
        let b = s.track("m", "/v1/chat/completions");
        std::thread::sleep(std::time::Duration::from_millis(2));
        let c = s.track("m", "/v1/chat/completions");
        for t in [&a, &b, &c] {
            t.queued(Some(2));
        }
        let ids = |t: &Track| t.0.id;
        // Two slots: the first two are being worked on, the third waits.
        assert_eq!(phase(ids(&a)), "processing");
        assert_eq!(phase(ids(&b)), "processing");
        assert_eq!(phase(ids(&c)), "queued");
        a.ok(Done::default());
        assert_eq!(phase(ids(&c)), "processing");
        // A remote server's slots are unknown: don't claim it's queued.
        let r = s.track("r", "/v1/chat/completions");
        r.queued(None);
        assert_eq!(phase(ids(&r)), "processing");
    }

    #[test]
    fn keeps_contents() {
        let s = Arc::new(Stats::default());
        let a = s.track("m", "/v1/chat/completions");
        let img = format!("data:image/png;base64,{}", "A".repeat(10_000));
        a.request(&serde_json::json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}, {"image_url": {"url": img}}]}]}));
        a.output("Hel", "think");
        a.output("lo", "");
        let c = s.contents(a.0.id).unwrap();
        assert!(c.live);
        assert_eq!((c.contents.content.as_str(), c.contents.reasoning.as_str()), ("Hello", "think"));
        let req = c.contents.request.unwrap().to_string();
        assert!(req.contains("\"hi\"") && req.contains("[image · 7 KB]") && !req.contains("AAAA"));
        a.ok(Done::default());
        assert!(!s.contents(a.0.id).unwrap().live);
        // Only the most recent finished requests keep their contents.
        for _ in 0..KEEP_CONTENTS {
            let t = s.track("m", "/api/chat");
            t.output("x", "");
            t.ok(Done::default());
        }
        assert!(s.contents(a.0.id).is_none());
    }

    #[test]
    fn lifecycle() {
        let s = Arc::new(Stats::default());
        let a = s.track("m", "/api/chat");
        a.chunk();
        a.chunk();
        assert_eq!(s.snapshot(10).inflight[0].phase, "generating");
        a.ok(Done {
            prompt_tokens: 5,
            gen_tokens: 20,
            gen_ms: Some(1000.0),
        });
        let b = s.track("m", "/v1/chat/completions");
        b.fail("boom");
        {
            let _c = s.track("m", "/api/chat"); // dropped unfinished → cancelled
        }
        let snap = s.snapshot(10);
        assert!(snap.inflight.is_empty());
        let t = &snap.totals.counters;
        assert_eq!((t.requests, t.ok, t.errors, t.cancelled), (3, 1, 1, 1));
        assert_eq!(snap.totals.tok_per_sec, Some(20.0));
        assert_eq!(snap.models[0].counters.requests, 3);
        assert_eq!(snap.recent[0].status, Status::Cancelled);
        assert!(
            prometheus(&snap, &[]).contains("cranium_requests_total{model=\"m\",status=\"ok\"} 1")
        );
    }
}

#[cfg(test)]
mod ttft_tests {
    use super::ttft_from_timings;

    #[test]
    fn derives_ttft_from_generation_time() {
        // 1000 ms in all, 600 ms generating 10 tokens: 400 ms before, + 60 ms first token.
        assert_eq!(ttft_from_timings(1000.0, Some(600.0), 10), Some(460.0));
        assert_eq!(ttft_from_timings(1000.0, None, 10), None);
        assert_eq!(ttft_from_timings(1000.0, Some(600.0), 0), None);
        assert_eq!(ttft_from_timings(100.0, Some(600.0), 1), Some(100.0));
    }
}
