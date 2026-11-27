//! Tiny Server-Sent-Events decoder for llama-server's streaming responses.

use bytes::{Buf, BytesMut};
use futures::{Stream, StreamExt};
use serde_json::Value;

/// Yields each `data:` payload parsed as JSON. Stops at `[DONE]`.
pub fn events(resp: reqwest::Response) -> impl Stream<Item = anyhow::Result<Value>> + Send {
    async_stream::try_stream! {
        let mut buf = BytesMut::new();
        let mut body = resp.bytes_stream();
        'outer: while let Some(chunk) = body.next().await {
            buf.extend_from_slice(&chunk?);
            while let Some(pos) = buf.iter().position(|&b| b == b'\n') {
                let line = buf.split_to(pos);
                buf.advance(1);
                let line = String::from_utf8_lossy(&line);
                let line = line.trim_end_matches('\r');
                let Some(data) = line.strip_prefix("data:") else { continue };
                let data = data.trim_start();
                if data == "[DONE]" {
                    break 'outer;
                }
                if data.is_empty() {
                    continue;
                }
                let v: Value = serde_json::from_str(data)?;
                if let Some(err) = v.get("error") {
                    let msg = err.get("message").and_then(Value::as_str).map(str::to_string).unwrap_or_else(|| err.to_string());
                    if msg.contains("Compute error") {
                        Err(anyhow::anyhow!("the model ran out of GPU memory on this request; it will restart with a smaller context window — please try again"))?;
                    }
                    Err(anyhow::anyhow!("llama-server: {msg}"))?;
                }
                yield v;
            }
        }
    }
}
