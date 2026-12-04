//! Cranium engine: model store, Hugging Face client, llama-server process
//! pool and the Ollama/OpenAI compatible HTTP API.

pub mod api;
pub mod bench;
pub mod config;
pub mod downloads;
pub mod gguf;
pub mod gpu;
pub mod hf;
pub mod kvcache;
pub mod llamacpp;
pub mod mlx;
pub mod plan;
pub mod process;
pub mod public;
pub mod remote;
pub mod runner;
pub mod sources;
pub mod stats;
pub mod store;
pub mod web;
