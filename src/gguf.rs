//! Minimal GGUF header reader. Pulls out metadata key/values (skipping the
//! huge token arrays) so we can show architecture, context length, chat
//! template, quantisation etc. without loading the model.

use anyhow::{Result, bail};
use serde::Serialize;
use serde_json::{Map, Value, json};
use std::io::{BufReader, Read};
use std::path::Path;

const MAGIC: &[u8; 4] = b"GGUF";
/// Arrays longer than this are summarised instead of materialised.
const MAX_ARRAY: u64 = 64;

#[derive(Debug, Clone, Serialize, Default)]
pub struct GgufInfo {
    pub version: u32,
    pub tensor_count: u64,
    pub metadata: Map<String, Value>,
}

impl GgufInfo {
    pub fn get_str(&self, k: &str) -> Option<&str> {
        self.metadata.get(k)?.as_str()
    }
    pub fn get_u64(&self, k: &str) -> Option<u64> {
        self.metadata.get(k)?.as_u64()
    }
    pub fn architecture(&self) -> Option<&str> {
        self.get_str("general.architecture")
    }
    pub fn arch_key(&self, suffix: &str) -> Option<&Value> {
        self.metadata
            .get(&format!("{}.{suffix}", self.architecture()?))
    }
    pub fn context_length(&self) -> Option<u64> {
        self.arch_key("context_length")?.as_u64()
    }
    pub fn chat_template(&self) -> Option<&str> {
        self.get_str("tokenizer.chat_template")
    }
    pub fn file_type(&self) -> Option<&'static str> {
        self.get_u64("general.file_type").map(file_type_name)
    }
    pub fn is_embedding_model(&self) -> bool {
        matches!(
            self.architecture(),
            Some(
                "bert"
                    | "nomic-bert"
                    | "nomic-bert-moe"
                    | "jina-bert-v2"
                    | "jina-bert-v3"
                    | "modern-bert"
                    | "t5encoder"
            )
        ) || self.get_str("general.type") == Some("embedding")
    }
    pub fn parameter_label(&self) -> Option<String> {
        self.get_str("general.size_label").map(str::to_string)
    }

    /// Compact JSON for API responses: everything except bulky tokenizer data.
    pub fn summary_json(&self) -> Value {
        let mut m = Map::new();
        for (k, v) in &self.metadata {
            if k.starts_with("tokenizer.ggml.") && !k.ends_with("model") && !k.ends_with("_id") {
                continue;
            }
            if k == "tokenizer.chat_template" {
                continue;
            }
            m.insert(k.clone(), v.clone());
        }
        Value::Object(m)
    }
}

pub fn read(path: &Path) -> Result<GgufInfo> {
    let f = std::fs::File::open(path)?;
    parse(BufReader::with_capacity(1 << 16, f), false)
        .map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))
}

/// Parse the header of a GGUF file that may be cut short (the first few MB
/// of a remote file): keys up to the cut are returned.
pub fn read_partial(bytes: &[u8]) -> Result<GgufInfo> {
    parse(bytes, true)
}

fn parse<R: Read>(mut r: R, lenient: bool) -> Result<GgufInfo> {
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != MAGIC {
        bail!("not a GGUF file");
    }
    let version = u32(&mut r)?;
    if !(2..=3).contains(&version) {
        bail!("unsupported GGUF version {version}");
    }
    let tensor_count = u64(&mut r)?;
    let kv_count = u64(&mut r)?;
    let mut metadata = Map::new();
    for _ in 0..kv_count {
        let kv = (|| -> Result<(String, Value)> {
            let key = string(&mut r)?;
            let ty = u32(&mut r)?;
            Ok((key, value(&mut r, ty)?))
        })();
        match kv {
            Ok((k, v)) => {
                metadata.insert(k, v);
            }
            Err(_) if lenient => break,
            Err(e) => return Err(e),
        }
    }
    Ok(GgufInfo {
        version,
        tensor_count,
        metadata,
    })
}

fn value<R: Read>(r: &mut R, ty: u32) -> Result<Value> {
    Ok(match ty {
        0 => json!(bytes::<1, _>(r)?[0]),
        1 => json!(bytes::<1, _>(r)?[0] as i8),
        2 => json!(u16::from_le_bytes(bytes(r)?)),
        3 => json!(i16::from_le_bytes(bytes(r)?)),
        4 => json!(u32(r)?),
        5 => json!(i32::from_le_bytes(bytes(r)?)),
        6 => json!(f32::from_le_bytes(bytes(r)?)),
        7 => json!(bytes::<1, _>(r)?[0] != 0),
        8 => json!(string(r)?),
        9 => {
            let inner = u32(r)?;
            let n = u64(r)?;
            if n > MAX_ARRAY {
                for _ in 0..n {
                    skip(r, inner)?;
                }
                json!({ "type": type_name(inner), "len": n })
            } else {
                let mut v = Vec::with_capacity(n as usize);
                for _ in 0..n {
                    v.push(value(r, inner)?);
                }
                Value::Array(v)
            }
        }
        10 => json!(u64(r)?),
        11 => json!(i64::from_le_bytes(bytes(r)?)),
        12 => json!(f64::from_le_bytes(bytes(r)?)),
        _ => bail!("unknown GGUF value type {ty}"),
    })
}

fn skip<R: Read>(r: &mut R, ty: u32) -> Result<()> {
    let n = match ty {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        10..=12 => 8,
        8 => u64(r)?,
        9 => {
            let inner = u32(r)?;
            let n = u64(r)?;
            for _ in 0..n {
                skip(r, inner)?;
            }
            return Ok(());
        }
        _ => bail!("unknown GGUF value type {ty}"),
    };
    std::io::copy(&mut r.take(n), &mut std::io::sink())?;
    Ok(())
}

fn type_name(t: u32) -> &'static str {
    [
        "u8", "i8", "u16", "i16", "u32", "i32", "f32", "bool", "string", "array", "u64", "i64",
        "f64",
    ]
    .get(t as usize)
    .copied()
    .unwrap_or("?")
}

fn bytes<const N: usize, R: Read>(r: &mut R) -> Result<[u8; N]> {
    let mut b = [0u8; N];
    r.read_exact(&mut b)?;
    Ok(b)
}
fn u32<R: Read>(r: &mut R) -> Result<u32> {
    Ok(u32::from_le_bytes(bytes(r)?))
}
fn u64<R: Read>(r: &mut R) -> Result<u64> {
    Ok(u64::from_le_bytes(bytes(r)?))
}
fn string<R: Read>(r: &mut R) -> Result<String> {
    let n = u64(r)?;
    if n > 64 << 20 {
        bail!("GGUF string too long ({n} bytes)");
    }
    let mut buf = vec![0u8; n as usize];
    r.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

pub fn file_type_name(t: u64) -> &'static str {
    match t {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        19 => "IQ2_XXS",
        20 => "IQ2_XS",
        21 => "Q2_K_S",
        22 => "IQ3_XS",
        23 => "IQ3_XXS",
        24 => "IQ1_S",
        25 => "IQ4_NL",
        26 => "IQ3_S",
        27 => "IQ3_M",
        28 => "IQ2_S",
        29 => "IQ2_M",
        30 => "IQ4_XS",
        31 => "IQ1_M",
        32 => "BF16",
        36 => "TQ1_0",
        37 => "TQ2_0",
        38 => "MXFP4",
        _ => "unknown",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn put_str(b: &mut Vec<u8>, s: &str) {
        b.extend((s.len() as u64).to_le_bytes());
        b.extend(s.as_bytes());
    }

    #[test]
    fn parses_synthetic_header() {
        let mut b = Vec::new();
        b.extend(b"GGUF");
        b.extend(3u32.to_le_bytes());
        b.extend(0u64.to_le_bytes()); // tensors
        b.extend(4u64.to_le_bytes()); // kvs
        put_str(&mut b, "general.architecture");
        b.extend(8u32.to_le_bytes());
        put_str(&mut b, "llama");
        put_str(&mut b, "llama.context_length");
        b.extend(4u32.to_le_bytes());
        b.extend(4096u32.to_le_bytes());
        put_str(&mut b, "general.file_type");
        b.extend(4u32.to_le_bytes());
        b.extend(15u32.to_le_bytes());
        put_str(&mut b, "tokenizer.ggml.tokens");
        b.extend(9u32.to_le_bytes());
        b.extend(8u32.to_le_bytes());
        b.extend(100u64.to_le_bytes());
        for i in 0..100 {
            put_str(&mut b, &format!("t{i}"));
        }
        let dir = std::env::temp_dir().join(format!("cranium-gguf-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("t.gguf");
        std::fs::File::create(&p).unwrap().write_all(&b).unwrap();
        let info = read(&p).unwrap();
        assert_eq!(info.architecture(), Some("llama"));
        assert_eq!(info.context_length(), Some(4096));
        assert_eq!(info.file_type(), Some("Q4_K_M"));
        assert_eq!(info.metadata["tokenizer.ggml.tokens"]["len"], 100);
        std::fs::remove_dir_all(dir).ok();
    }
}
