//! OpenAI-compatible endpoints. Requests are routed to the right
//! llama-server by their `model` field and proxied byte-for-byte, so every
//! llama-server extension (grammars, tools, logprobs, ...) keeps working.

use super::{ApiError, ApiResult, S};
use crate::runner::LoadOpts;
use crate::stats::{self, Track};
use axum::Json;
use axum::body::{Body, Bytes};
use axum::extract::{Path, State};
use axum::http::{StatusCode, Uri};
use axum::response::Response;
use futures::StreamExt;
use serde_json::{Value, json};

fn model_json(m: &crate::store::Manifest, runner: &crate::runner::Runner) -> Value {
    // What a chat request actually gets; `meta.context_length` is the model's maximum.
    let served = runner.served_ctx(m);
    json!({
        "id": m.name,
        "loaded_context_length": served,
        "object": "model",
        "created": m.created_at.timestamp(),
        "owned_by": m.source.strip_prefix("hf:").and_then(|r| r.split('/').next()).unwrap_or("local"),
        "meta": {
            "size": m.size,
            "architecture": m.details.architecture,
            "quantization": m.details.quantization,
            "context_length": m.details.context_length,
            "loaded_context_length": served,
        }
    })
}

fn remote_json(r: &crate::remote::RemoteModel) -> Value {
    json!({
        "id": r.name,
        "loaded_context_length": r.loaded_context_length,
        "object": "model",
        "created": 0,
        "owned_by": r.server_name,
        "meta": {
            "size": r.size,
            "architecture": r.architecture,
            "quantization": r.quantization,
            "context_length": r.context_length,
            "loaded_context_length": r.loaded_context_length,
            "server": r.server,
        }
    })
}

pub async fn models(State(s): S) -> ApiResult<Json<Value>> {
    let mut data: Vec<Value> = s.runner.store().list()?.iter().map(|m| model_json(m, &s.runner)).collect();
    data.extend(s.remote_models().await.iter().map(remote_json));
    Ok(Json(json!({ "object": "list", "data": data })))
}

pub async fn model(State(s): S, Path(id): Path<String>) -> ApiResult<Json<Value>> {
    if crate::remote::is_remote(&id) {
        let all = s.remote_models().await;
        let r = all
            .iter()
            .find(|r| r.name == id)
            .ok_or_else(|| ApiError(StatusCode::NOT_FOUND, format!("model '{id}' not found")))?;
        return Ok(Json(remote_json(r)));
    }
    Ok(Json(model_json(&s.runner.store().resolve(&id)?, &s.runner)))
}

pub async fn proxy(State(s): S, uri: Uri, body: Bytes) -> ApiResult {
    let model_hint = serde_json::from_slice::<Value>(&body)
        .ok()
        .and_then(|v| v["model"].as_str().map(str::to_string))
        .unwrap_or_else(|| "(default)".into());
    let track = s.stats.track(&model_hint, uri.path());
    let r = proxy_impl(&s, uri, body, track.clone()).await;
    if let Err(e) = &r {
        track.fail(e.1.clone());
    }
    r
}

async fn proxy_impl(s: &super::AppState, uri: Uri, body: Bytes, track: Track) -> ApiResult {
    let mut v: Value =
        serde_json::from_slice(&body).map_err(|e| ApiError::bad(format!("invalid JSON: {e}")))?;
    let path = uri.path().to_string();
    let model = match v.get("model").and_then(Value::as_str) {
        Some(m) => m.to_string(),
        None => {
            // Be forgiving: if exactly one model is loaded (or installed), use it.
            let running = s.runner.running();
            let installed = s.runner.store().list()?;
            match (running.as_slice(), installed.as_slice()) {
                ([r], _) => r.name.clone(),
                (_, [m]) => m.name.clone(),
                _ => return Err(ApiError::bad("missing 'model'")),
            }
        }
    };
    let embedding = path.ends_with("/embeddings");
    let ctx = v.get("num_ctx").and_then(Value::as_u64).map(|n| n as u32);
    let target = s
        .target(
            &model,
            LoadOpts {
                embedding,
                num_ctx: ctx,
                keep_alive: None,
            },
        )
        .await?;
    track.model(target.name());
    track.queued();

    let m = target.manifest();
    if path.ends_with("/chat/completions")
        && let (Some(sys), Some(msgs)) = (
            &m.params.system,
            v.get_mut("messages").and_then(Value::as_array_mut),
        )
        && !msgs
            .iter()
            .any(|x| x["role"] == "system" || x["role"] == "developer")
    {
        msgs.insert(0, json!({ "role": "system", "content": sys }));
    }
    if let Some(obj) = v.as_object_mut() {
        for (k, val) in &m.params.options {
            let key = if k == "num_predict" {
                "max_tokens"
            } else {
                k.as_str()
            };
            obj.entry(key.to_string()).or_insert(val.clone());
        }
        obj.remove("num_ctx");
        obj.insert("model".into(), json!(target.model_id()));
    }

    // Prompt-processing progress from llama.cpp: used for live status, and
    // only passed on to the client if it asked for it itself.
    let streaming = v.get("stream").and_then(Value::as_bool) == Some(true);
    let client_wants_progress = v.get("return_progress").and_then(Value::as_bool) == Some(true);
    let strip_progress = streaming
        && !client_wants_progress
        && target.lease().is_some_and(|l| l.engine == "llama.cpp")
        && (path.ends_with("/chat/completions") || path.ends_with("/completions"));
    if strip_progress && let Some(obj) = v.as_object_mut() {
        obj.insert("return_progress".into(), json!(true));
    }

    let rel = path.strip_prefix("/v1").unwrap_or(&path);
    let upstream = target
        .post(&s.http, rel)
        .header("content-type", "application/json")
        .body(serde_json::to_vec(&v).unwrap())
        .send()
        .await?;
    let status =
        StatusCode::from_u16(upstream.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    let ctype = upstream.headers().get("content-type").cloned();
    let failed = !status.is_success();
    let sse = ctype
        .as_ref()
        .and_then(|c| c.to_str().ok())
        .is_some_and(|c| c.contains("event-stream"));
    let stream = async_stream::stream! {
        let _target = target;
        let mut body = upstream.bytes_stream();
        // Keep the end of the response: that's where usage/timings live.
        let mut tail: Vec<u8> = Vec::new();
        let mut buf: Vec<u8> = Vec::new();
        while let Some(chunk) = body.next().await {
            let c = match chunk {
                Ok(c) => c,
                Err(e) => {
                    track.fail(e.to_string());
                    yield Err(std::io::Error::other(e));
                    break;
                }
            };
            tail.extend_from_slice(&c);
            if tail.len() > 64 * 1024 {
                tail.drain(..tail.len() - 16 * 1024);
            }
            if !sse {
                yield Ok(c);
                continue;
            }
            // Go through complete SSE lines: count tokens, record progress,
            // and drop the progress field the client didn't ask for.
            buf.extend_from_slice(&c);
            let mut out: Vec<u8> = Vec::with_capacity(c.len());
            while let Some(pos) = buf.iter().position(|&b| b == b'\n') {
                let mut line: Vec<u8> = buf.drain(..=pos).collect();
                if let Some(data) = line.strip_prefix(b"data:")
                    && let Ok(mut ev) = serde_json::from_slice::<Value>(data.trim_ascii())
                {
                    if let Some(p) = ev.get("prompt_progress").filter(|p| p.is_object()) {
                        let n = |k: &str| p[k].as_u64().unwrap_or(0);
                        track.progress(n("processed").max(n("cache")), n("total"));
                        if strip_progress && let Some(o) = ev.as_object_mut() {
                            o.remove("prompt_progress");
                            line = format!("data: {ev}\n").into_bytes();
                        }
                    }
                    if carries_token(&ev) {
                        track.chunk();
                    }
                }
                out.extend_from_slice(&line);
            }
            if !out.is_empty() {
                yield Ok(Bytes::from(out));
            }
        }
        if !buf.is_empty() {
            yield Ok(Bytes::from(std::mem::take(&mut buf)));
        }
        let text = String::from_utf8_lossy(&tail);
        if failed {
            track.fail(format!("HTTP {}: {}", status.as_u16(), text.chars().take(300).collect::<String>()));
        } else {
            track.ok(usage_from(&text));
        }
    };
    let mut resp = Response::builder().status(status);
    if let Some(ct) = ctype {
        resp = resp.header("content-type", ct);
    }
    Ok(resp.body(Body::from_stream(stream)).unwrap())
}

/// Does this stream event carry generated output (text, reasoning or a tool call)?
fn carries_token(ev: &Value) -> bool {
    let Some(c) = ev["choices"].get(0) else {
        return false;
    };
    let d = &c["delta"];
    let nonempty = |v: &Value| v.as_str().is_some_and(|s| !s.is_empty());
    nonempty(&d["content"])
        || nonempty(&d["reasoning_content"])
        || nonempty(&d["reasoning"])
        || nonempty(&c["text"])
        || d["tool_calls"].is_array()
}

/// The last JSON object value of `"key": {...}` in `text`.
fn last_object(text: &str, key: &str) -> Option<Value> {
    let pat = format!("\"{key}\"");
    let at = text.rfind(&pat)?;
    let start = at + text[at..].find('{')?;
    let (mut depth, mut in_str, mut esc) = (0i32, false, false);
    for (i, ch) in text[start..].char_indices() {
        match ch {
            _ if esc => esc = false,
            '\\' if in_str => esc = true,
            '"' => in_str = !in_str,
            '{' if !in_str => depth += 1,
            '}' if !in_str => {
                depth -= 1;
                if depth == 0 {
                    return serde_json::from_str(&text[start..=start + i]).ok();
                }
            }
            _ => {}
        }
    }
    None
}

/// Token counts from llama.cpp `timings` or OpenAI `usage`, whichever is present.
fn usage_from(text: &str) -> stats::Done {
    let usage = last_object(text, "usage");
    if let Some(t) = last_object(text, "timings") {
        return stats::Done {
            // usage has the full prompt size; timings only the uncached part.
            prompt_tokens: usage
                .as_ref()
                .and_then(|u| u["prompt_tokens"].as_u64())
                // llama.cpp: cached + newly processed prompt tokens.
                .unwrap_or_else(|| {
                    t["cache_n"].as_u64().unwrap_or(0) + t["prompt_n"].as_u64().unwrap_or(0)
                }),
            gen_tokens: t["predicted_n"].as_u64().unwrap_or(0),
            gen_ms: t["predicted_ms"].as_f64(),
        };
    }
    match usage {
        Some(u) => stats::Done {
            prompt_tokens: u["prompt_tokens"].as_u64().unwrap_or(0),
            gen_tokens: u["completion_tokens"].as_u64().unwrap_or(0),
            gen_ms: None,
        },
        None => stats::Done::default(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_detection() {
        assert!(!carries_token(
            &serde_json::json!({"choices":[{"delta":{"role":"assistant","content":null}}],"prompt_progress":{}})
        ));
        assert!(carries_token(
            &serde_json::json!({"choices":[{"delta":{"content":"hi"}}]})
        ));
        assert!(carries_token(
            &serde_json::json!({"choices":[{"text":"x"}]})
        ));
    }

    #[test]
    fn usage_parsing() {
        let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"}\"}}]}\n\ndata: {\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":3},\"timings\":{\"cache_n\":0,\"prompt_n\":7,\"predicted_n\":3,\"predicted_ms\":30.0}}\n\ndata: [DONE]";
        let d = usage_from(sse);
        assert_eq!(
            (d.prompt_tokens, d.gen_tokens, d.gen_ms),
            (7, 3, Some(30.0))
        );
        let plain = r#"{"usage":{"prompt_tokens":4,"completion_tokens":9}}"#;
        assert_eq!(usage_from(plain).gen_tokens, 9);
        // Without usage, cached + new prompt tokens from timings.
        let cached =
            r#"{"timings":{"cache_n":15,"prompt_n":1,"predicted_n":5,"predicted_ms":21.7}}"#;
        assert_eq!(usage_from(cached).prompt_tokens, 16);
    }
}
