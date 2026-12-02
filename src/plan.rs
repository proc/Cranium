//! Automatic load settings: pick a context window (and KV-cache precision)
//! from the model's architecture and the memory available.
//!
//! KV-cache cost per token is derived from GGUF metadata, counting only layers
//! that actually keep a full-length cache:
//! * grouped-query attention (`head_count_kv`, possibly per-layer),
//! * hybrid models whose recurrent/linear-attention layers have no KV cache,
//! * sliding-window layers, which only keep `sliding_window` tokens.

use crate::gguf::GgufInfo;
use serde::Serialize;
use serde_json::Value;

/// Bytes per element for each cache type llama.cpp supports that we use.
const F16: f64 = 2.0;
const Q8_0: f64 = 34.0 / 32.0;
/// Compute buffers and runtime overhead on top of weights + KV.
const OVERHEAD_FIXED: u64 = 512 << 20;
/// Memory left unused after weights, KV and overhead, like llama.cpp's
/// default `--fit-target`, plus room for other programs (the desktop
/// compositor, browsers) to grow: on Windows, a full card makes the driver
/// spill into system RAM and prompt processing all but stops.
/// Idle models are evicted to make room for others.
const MARGIN: u64 = 1536 << 20;
/// MTP drafting's own compute buffers (draft logits and hidden states);
/// measured about 0.7 GB on Qwen3.8-27B.
const MTP_OVERHEAD: u64 = 768 << 20;
/// Below this, try an 8-bit KV cache to get a usefully large window.
const Q8_THRESHOLD: u32 = 32768;
const MIN_CTX: u32 = 2048;
/// llama.cpp's default micro-batch (`-ub`).
pub const DEFAULT_UBATCH: u32 = 512;
/// Micro-batches up to this size fit in the fixed overhead above (measured).
const COVERED_UBATCH: u32 = 1024;

/// Extra compute-buffer memory for a micro-batch larger than the overhead covers.
/// Each token in a micro-batch needs its output logits (`n_vocab` floats) and
/// activations on the GPU: measured 888 MiB going from 1024 to 2048 on a
/// 201k-vocab model, where this estimates 929 MiB.
fn ubatch_overhead(info: Option<&GgufInfo>, ubatch: u32) -> u64 {
    let extra = ubatch.saturating_sub(COVERED_UBATCH) as u64;
    if extra == 0 {
        return 0;
    }
    let arch = info.and_then(|i| i.architecture()).unwrap_or("");
    let num = |k: &str| info.and_then(|i| i.get_u64(k));
    let vocab = num(&format!("{arch}.vocab_size"))
        .or_else(|| {
            info?.metadata.get("tokenizer.ggml.tokens").and_then(|t| {
                t.get("len")
                    .and_then(Value::as_u64)
                    .or_else(|| t.as_array().map(|a| a.len() as u64))
            })
        })
        .unwrap_or(152_064);
    let embd = num(&format!("{arch}.embedding_length")).unwrap_or(4096);
    extra * (4 * vocab + 64 * embd)
}

#[derive(Debug, Clone, Copy, Default, Serialize, PartialEq)]
pub struct KvShape {
    /// K+V elements per token over full-attention layers.
    pub full_per_token: u64,
    /// K+V elements per token over sliding-window layers.
    pub swa_per_token: u64,
    /// Sliding window size (tokens) for those layers.
    pub window: u64,
    /// K+V elements per token over MTP (`nextn`) layers, which only get a
    /// KV cache when MTP speculative decoding is on.
    pub mtp_per_token: u64,
    /// Parallel sequences (slots); sliding layers keep a window for each.
    pub seqs: u64,
    /// Micro-batch size; sliding layers keep one extra batch of cells.
    pub ubatch: u64,
}

impl KvShape {
    pub fn bytes(&self, ctx: u32, per_elem: f64) -> u64 {
        let ctx = ctx as u64;
        // llama.cpp keeps `window × sequences + ubatch` cells per sliding
        // layer (unified cache).
        let swa_cells = if self.window > 0 {
            self.window * self.seqs.max(1) + self.ubatch.max(DEFAULT_UBATCH as u64)
        } else {
            1
        };
        let elems = self.full_per_token * ctx + self.swa_per_token * ctx.min(swa_cells);
        (elems as f64 * per_elem) as u64
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Plan {
    pub ctx: u32,
    /// KV cache type, e.g. `f16`, `q8_0`, or `q8_0/q4_0` when K and V differ.
    pub cache_type: String,
    /// The cache type was chosen automatically (vs. set in the model's settings).
    pub cache_auto: bool,
    pub kv_bytes: u64,
    pub weights_bytes: u64,
    /// Chosen automatically (vs. set by the request/model/config).
    pub auto: bool,
    pub model_max: u32,
    /// Human-readable explanation, shown in the UI.
    pub reason: String,
    /// Compute buffers and runtime overhead (including MTP drafting's).
    pub overhead_bytes: u64,
}

impl Plan {
    pub fn total_bytes(&self) -> u64 {
        self.weights_bytes + self.kv_bytes + self.overhead_bytes
    }
}

fn overhead(weights: u64) -> u64 {
    OVERHEAD_FIXED + weights / 33
}

/// Hybrid/sliding patterns llama.cpp applies but GGUF doesn't spell out:
/// for these architectures 1 in N layers is full attention, the rest sliding.
fn swa_pattern(arch: &str) -> Option<u64> {
    match arch {
        "gemma3" | "gemma3n" => Some(6),
        "gemma2" => Some(2),
        "cohere2" => Some(4),
        _ => None,
    }
}

/// Sliding flags for "every Nth layer is full attention".
fn every(n: u64, layers: u64) -> Vec<bool> {
    (0..layers).map(|i| (i + 1) % n != 0).collect()
}

pub fn kv_shape(info: &GgufInfo) -> Option<KvShape> {
    let arch = info.architecture()?.to_string();
    let get = |k: &str| info.metadata.get(&format!("{arch}.{k}"));
    let num = |k: &str| get(k).and_then(Value::as_u64);
    let layers = num("block_count")?;
    let heads = num("attention.head_count").filter(|h| *h > 0);
    let embd = num("embedding_length");
    let head_dim = |which: &str| num(which).or_else(|| Some(embd? / heads?));
    let kdim = head_dim("attention.key_length")?;
    let vdim = head_dim("attention.value_length").unwrap_or(kdim);

    // Per-layer KV head counts (0 = no KV cache, e.g. recurrent layers).
    let kv_heads: Vec<u64> = match get("attention.head_count_kv") {
        Some(Value::Array(a)) => a.iter().map(|v| v.as_u64().unwrap_or(0)).collect(),
        Some(v) => vec![v.as_u64().unwrap_or(heads.unwrap_or(1)); layers as usize],
        None => vec![heads.unwrap_or(1); layers as usize],
    };
    // Qwen3-Next style: only every Nth layer is full attention.
    let full_every = num("full_attention_interval").filter(|n| *n > 0);
    // MTP layers are the last `nextn_predict_layers` blocks.
    let first_mtp = layers.saturating_sub(num("nextn_predict_layers").unwrap_or(0));

    let window = num("attention.sliding_window").unwrap_or(0);
    // Which layers slide: a per-layer bool array (true = sliding) when the
    // GGUF has one, else 1 in N full layers (stored or known per arch).
    let swa_layers: Option<Vec<bool>> = match get("attention.sliding_window_pattern") {
        _ if window == 0 => None,
        Some(Value::Array(a)) => Some(a.iter().map(|v| v.as_bool().unwrap_or(false)).collect()),
        Some(v) => v.as_u64().filter(|n| *n > 0).or_else(|| swa_pattern(&arch)).map(|n| every(n, layers)),
        None => swa_pattern(&arch).map(|n| every(n, layers)),
    };

    let mut shape = KvShape {
        window,
        seqs: 2,
        ..Default::default()
    };
    for (i, &h) in kv_heads.iter().enumerate() {
        if h == 0 {
            continue;
        }
        let i = i as u64;
        if i >= first_mtp {
            shape.mtp_per_token += h * (kdim + vdim);
            continue;
        }
        if let Some(n) = full_every
            && (i + 1) % n != 0
        {
            continue; // linear-attention layer: fixed-size state, no KV growth
        }
        let elems = h * (kdim + vdim);
        if swa_layers.as_ref().is_some_and(|l| l.get(i as usize) == Some(&true)) {
            shape.swa_per_token += elems;
        } else {
            shape.full_per_token += elems;
        }
    }
    (shape.full_per_token + shape.swa_per_token > 0).then_some(shape)
}

/// Largest "nice" context ≤ `n`: a multiple of 4096 from 4096 up, else of 1024.
fn round_ctx(n: u64) -> u32 {
    let n = n.min(u32::MAX as u64) as u32;
    if n >= 4096 {
        n / 4096 * 4096
    } else {
        (n / 1024 * 1024).max(MIN_CTX)
    }
}

#[derive(Clone)]
pub struct Inputs<'a> {
    pub info: Option<&'a GgufInfo>,
    pub weights: u64,
    pub model_max: u32,
    /// Memory Cranium may use for models in total.
    pub budget: u64,
    /// Explicit context (request, model setting or configured default).
    pub requested: Option<u32>,
    /// Upper bound for automatic contexts.
    pub auto_max: u32,
    /// Whether a quantised KV cache may be used (needs flash attention).
    pub allow_q8: bool,
    /// Explicit K and V cache types from the model's settings.
    pub kv_types: Option<(String, String)>,
    /// MTP speculative decoding will be on: its draft layers get a KV cache
    /// and compute buffers of their own.
    pub mtp: bool,
    /// Parallel slots the model will run with.
    pub parallel: u32,
    /// Micro-batch size (`-ub`); 0 = llama.cpp's default.
    pub ubatch: u32,
}

/// Bytes per element of a llama.cpp KV cache type.
pub fn cache_type_bytes(t: &str) -> f64 {
    match t {
        "f32" => 4.0,
        "f16" | "bf16" => 2.0,
        "f8_e4m3" => 1.0,
        "q8_0" => 34.0 / 32.0,
        "q5_1" => 24.0 / 32.0,
        "q5_0" => 22.0 / 32.0,
        "q4_1" => 20.0 / 32.0,
        "q4_0" | "iq4_nl" => 18.0 / 32.0,
        _ => 2.0,
    }
}

pub const CACHE_TYPES: &[&str] = &[
    "f16", "bf16", "q8_0", "q5_1", "q5_0", "q4_1", "q4_0", "iq4_nl", "f32",
];

pub fn plan(i: Inputs) -> Plan {
    let model_max = i.model_max.max(MIN_CTX);
    let shape = i.info.and_then(kv_shape).map(|mut s| {
        s.seqs = i.parallel.max(1) as u64;
        s.ubatch = i.ubatch.max(DEFAULT_UBATCH) as u64;
        if i.mtp {
            s.full_per_token += s.mtp_per_token;
        }
        s
    });
    let kv = |ctx: u32, per: f64| shape.map(|s| s.bytes(ctx, per)).unwrap_or(0);
    let overhead = overhead(i.weights)
        + ubatch_overhead(i.info, i.ubatch)
        + if i.mtp { MTP_OVERHEAD } else { 0 };
    let mut p = Plan {
        ctx: 0,
        cache_type: "f16".into(),
        cache_auto: true,
        kv_bytes: 0,
        weights_bytes: i.weights,
        auto: i.requested.is_none(),
        model_max,
        reason: String::new(),
        overhead_bytes: overhead,
    };
    let free = i.budget.saturating_sub(i.weights + overhead);
    // Explicit cache types: use them as-is (no automatic switching).
    let forced = i.kv_types.as_ref().map(|(k, v)| {
        let label = if k == v {
            k.clone()
        } else {
            format!("{k}/{v}")
        };
        (label, (cache_type_bytes(k) + cache_type_bytes(v)) / 2.0)
    });

    if let Some(req) = i.requested {
        p.ctx = req.clamp(256, model_max);
        if let Some((label, per)) = &forced {
            p.cache_type = label.clone();
            p.cache_auto = false;
            p.kv_bytes = kv(p.ctx, *per);
            p.reason = format!("{} tokens, as configured ({label} KV cache)", p.ctx);
            return p;
        }
        // Respect the size; use an 8-bit cache only if f16 wouldn't fit.
        if i.allow_q8 && kv(p.ctx, F16) > free && kv(p.ctx, Q8_0) <= free {
            p.cache_type = "q8_0".into();
        }
        p.kv_bytes = kv(p.ctx, if p.cache_type == "q8_0" { Q8_0 } else { F16 });
        p.reason = format!("{} tokens, as configured", p.ctx);
        return p;
    }

    let Some(shape) = shape else {
        // Unknown architecture: fall back to a safe default.
        p.ctx = 8192.min(model_max);
        p.reason = "8192 tokens (couldn't size the KV cache for this architecture)".into();
        return p;
    };
    let kv_budget = free.saturating_sub(MARGIN);
    let cap = model_max.min(i.auto_max.max(MIN_CTX));
    let fit = |per: f64| -> u32 {
        // Largest ctx with shape.bytes(ctx) <= kv_budget (bytes grow monotonically).
        let (mut lo, mut hi) = (0u64, cap as u64);
        while lo < hi {
            let mid = (lo + hi).div_ceil(2);
            if shape.bytes(mid as u32, per) <= kv_budget {
                lo = mid
            } else {
                hi = mid - 1
            }
        }
        if lo >= cap as u64 { cap } else { round_ctx(lo) }
    };

    let (ctx, cache, per) = if let Some((label, per)) = &forced {
        (fit(*per), label.clone(), *per)
    } else {
        let f16 = fit(F16);
        if f16 < cap.min(Q8_THRESHOLD) && i.allow_q8 {
            let q8 = fit(Q8_0);
            if q8 > f16 {
                (q8, "q8_0".to_string(), Q8_0)
            } else {
                (f16, "f16".to_string(), F16)
            }
        } else {
            (f16, "f16".to_string(), F16)
        }
    };
    p.ctx = ctx.max(MIN_CTX.min(model_max));
    p.cache_auto = forced.is_none();
    p.kv_bytes = shape.bytes(p.ctx, per);
    let cache_label = cache.clone();
    p.cache_type = cache;
    let gb = |b: u64| b as f64 / (1u64 << 30) as f64;
    p.reason = if p.ctx >= model_max {
        format!(
            "model maximum ({} tokens), {:.1} GB KV cache",
            p.ctx,
            gb(p.kv_bytes)
        )
    } else if p.ctx >= cap {
        format!(
            "{} tokens (auto limit), {:.1} GB KV cache",
            p.ctx,
            gb(p.kv_bytes)
        )
    } else {
        format!(
            "{} tokens fit in memory ({:.1} GB {} KV cache)",
            p.ctx,
            gb(p.kv_bytes),
            match cache_label.as_str() {
                "q8_0" => "8-bit".to_string(),
                other => other.to_string(),
            }
        )
    };
    p
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Map, json};

    fn info(arch: &str, kv: Value) -> GgufInfo {
        let mut m = Map::new();
        m.insert("general.architecture".into(), json!(arch));
        for (k, v) in kv.as_object().unwrap() {
            m.insert(format!("{arch}.{k}"), v.clone());
        }
        GgufInfo {
            version: 3,
            tensor_count: 0,
            metadata: m,
        }
    }

    #[test]
    fn bigger_ubatch_costs_memory() {
        let i = info("inkling2", json!({"vocab_size": 201024, "embedding_length": 2304}));
        assert_eq!(ubatch_overhead(Some(&i), 0), 0);
        assert_eq!(ubatch_overhead(Some(&i), 1024), 0);
        // Measured 888 MiB between 1024 and 2048.
        let step = ubatch_overhead(Some(&i), 2048) - ubatch_overhead(Some(&i), 1024);
        assert!((888 << 20..1024 << 20).contains(&step), "{step}");
    }

    #[test]
    fn gqa_shape() {
        // qwen3-coder 30B: 48 layers × 4 KV heads × (128+128)
        let i = info(
            "qwen3moe",
            json!({"block_count": 48, "attention.head_count": 32, "attention.head_count_kv": 4, "attention.key_length": 128, "attention.value_length": 128}),
        );
        let s = kv_shape(&i).unwrap();
        assert_eq!(s.full_per_token, 48 * 4 * 256);
        // 96 KiB per token in f16
        assert_eq!(s.bytes(1, F16), 98304);
    }

    #[test]
    fn head_dim_from_embedding() {
        // Qwen2.5-0.5B: no key_length → 896/14 = 64
        let i = info(
            "qwen2",
            json!({"block_count": 24, "attention.head_count": 14, "attention.head_count_kv": 2, "embedding_length": 896}),
        );
        assert_eq!(kv_shape(&i).unwrap().full_per_token, 24 * 2 * 128);
    }

    #[test]
    fn sliding_window_and_hybrid() {
        let g = info(
            "gemma3",
            json!({"block_count": 62, "attention.head_count": 32, "attention.head_count_kv": 16, "attention.key_length": 128, "attention.value_length": 128, "attention.sliding_window": 1024}),
        );
        let s = kv_shape(&g).unwrap();
        assert_eq!(s.full_per_token, 10 * 16 * 256); // layers 6,12,...,60
        assert_eq!(s.swa_per_token, 52 * 16 * 256);
        // Sliding layers stop growing past the window.
        assert_eq!(
            s.bytes(100_000, 1.0) - s.bytes(50_000, 1.0),
            s.full_per_token * 50_000
        );

        // Per-layer pattern array (inkling2): 1 in 6 layers full.
        let mut pat = vec![true; 48];
        for i in (5..48).step_by(6) {
            pat[i] = false;
        }
        let k = info(
            "inkling2",
            json!({"block_count": 48, "attention.head_count": 24, "attention.head_count_kv": 8, "attention.key_length": 128, "attention.value_length": 128, "attention.sliding_window": 1024, "attention.sliding_window_pattern": pat}),
        );
        let s = kv_shape(&k).unwrap();
        assert_eq!(s.full_per_token, 8 * 8 * 256);
        assert_eq!(s.swa_per_token, 40 * 8 * 256);

        let h = info(
            "qwen3next",
            json!({"block_count": 48, "attention.head_count": 16, "attention.head_count_kv": 2, "attention.key_length": 256, "attention.value_length": 256, "full_attention_interval": 4}),
        );
        assert_eq!(kv_shape(&h).unwrap().full_per_token, 12 * 2 * 512);

        let arr = info(
            "lfm2",
            json!({"block_count": 4, "attention.head_count": 8, "attention.head_count_kv": [0, 2, 0, 2], "attention.key_length": 64, "attention.value_length": 64}),
        );
        assert_eq!(kv_shape(&arr).unwrap().full_per_token, 2 * 2 * 128);
    }

    #[test]
    fn mtp_layers() {
        // Qwen3.8-27B: 64 layers (every 4th full attention) + 1 MTP layer.
        let q = info(
            "qwen35",
            json!({"block_count": 65, "attention.head_count": 24, "attention.head_count_kv": 4, "attention.key_length": 256, "attention.value_length": 256, "full_attention_interval": 4, "nextn_predict_layers": 1}),
        );
        let s = kv_shape(&q).unwrap();
        assert_eq!(s.full_per_token, 16 * 4 * 512);
        assert_eq!(s.mtp_per_token, 4 * 512);

        let gb = 1u64 << 30;
        let base = Inputs {
            info: Some(&q),
            weights: 15 * gb,
            model_max: 262144,
            budget: 22 * gb,
            requested: None,
            auto_max: 262144,
            allow_q8: true,
            kv_types: Some(("q8_0".into(), "q8_0".into())),
            mtp: false,
            parallel: 2,
            ubatch: 0,
        };
        let off = plan(base.clone());
        let on = plan(Inputs { mtp: true, ..base });
        // MTP's KV cache and buffers come out of the window, and everything
        // still fits with the margin to spare.
        assert!(on.ctx < off.ctx, "{on:?} vs {off:?}");
        assert!(on.total_bytes() + MARGIN <= 22 * gb, "{on:?}");
        assert_eq!(on.overhead_bytes, off.overhead_bytes + MTP_OVERHEAD);
    }

    #[test]
    fn plans() {
        let i = info(
            "qwen3moe",
            json!({"block_count": 48, "attention.head_count": 32, "attention.head_count_kv": 4, "attention.key_length": 128, "attention.value_length": 128}),
        );
        let gb = 1u64 << 30;
        let base = Inputs {
            info: Some(&i),
            weights: 18 * gb,
            model_max: 262144,
            budget: 48 * gb,
            requested: None,
            auto_max: 131072,
            allow_q8: true,
            kv_types: None,
            mtp: false,
            parallel: 2,
            ubatch: 0,
        };
        // Plenty of room: capped by the auto limit.
        let p = plan(Inputs { ..base.clone() });
        assert_eq!((p.ctx, p.cache_type.as_str()), (131072, "f16"));
        // Tight: smaller window, multiple of 4096, using all but the margin.
        let p = plan(Inputs {
            budget: 24 * gb,
            ..base.clone()
        });
        assert!(p.ctx % 4096 == 0 && p.ctx < 131072, "{p:?}");
        assert!(p.total_bytes() + MARGIN <= 24 * gb, "{p:?}");
        assert!(p.total_bytes() + MARGIN + 4096 * 98304 > 24 * gb, "{p:?}");
        // Very tight: switches to an 8-bit cache to double the window.
        let p = plan(Inputs {
            budget: 21 * gb,
            ..base.clone()
        });
        assert_eq!(p.cache_type, "q8_0", "{p:?}");
        // Explicit cache types are honoured and sized correctly.
        let p = plan(Inputs {
            kv_types: Some(("q4_0".into(), "q4_0".into())),
            ..base.clone()
        });
        assert_eq!((p.cache_type.as_str(), p.cache_auto), ("q4_0", false));
        let p8 = plan(Inputs {
            kv_types: Some(("q8_0".into(), "q8_0".into())),
            requested: Some(65536),
            ..base.clone()
        });
        let p4 = plan(Inputs {
            kv_types: Some(("q4_0".into(), "q4_0".into())),
            requested: Some(65536),
            ..base.clone()
        });
        assert!(p4.kv_bytes < p8.kv_bytes);
        // Explicit request wins.
        let p = plan(Inputs {
            requested: Some(4096),
            ..base.clone()
        });
        assert_eq!((p.ctx, p.auto), (4096, false));
        // Small model: model maximum.
        let p = plan(Inputs {
            weights: gb / 2,
            model_max: 32768,
            ..base.clone()
        });
        assert_eq!(p.ctx, 32768);
    }
}
