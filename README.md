# Cranium

A fast, single-binary frontend for [llama.cpp](https://github.com/ggml-org/llama.cpp), written in Rust. Think Ollama, but:

- **Any GGUF on Hugging Face, directly.** `cranium pull owner/repo[:QUANT]`. On Apple Silicon, MLX repos work too (`cranium pull mlx-community/<model>`); they run on mlx-lm. You don't need a separate registry or to repackage models. Split GGUFs and vision projectors (`mmproj`) are handled automatically.
- **Upstream llama.cpp, unmodified.** Cranium drives the official `llama-server`, so you get new model architectures and kernels the day llama.cpp ships them (`brew upgrade llama.cpp`).
- **Drop-in compatible.** Speaks the Ollama API (`/api/*`) *and* the OpenAI API (`/v1/*`). The OpenAI endpoints are proxied byte for byte, so llama.cpp extensions like grammars, logprobs and rerank keep working.
- **Pulls don't need a daemon.** Downloads resume, are checked against Hugging Face's SHA-256 and go straight into the model store.
- **Lenient names.** `qwen3-0.6b-gguf` resolves to `unsloth/Qwen3-0.6B-GGUF:Q4_K_M` when it's unambiguous.
- **Memory-aware scheduling.** Multiple models stay resident, the least recently used idle one is evicted when the slot count or the RAM budget is hit, and a busy model is never evicted mid-request.

## Automatic memory tuning

You don't have to pick a context size. For each model Cranium computes the KV-cache cost per token from its architecture, counting grouped-query attention, hybrid linear-attention layers and sliding-window layers correctly. It then gives the model the largest window that fits half of the memory left after its weights, rounded to a power of two and capped at the model's maximum (and at the *automatic context limit*, 128k by default). If that would be small, it switches to an 8-bit KV cache, which roughly doubles the window. Requests share one KV pool, so a single conversation can use the whole window. Eviction accounts for weights plus KV cache, and GPU layer placement is left to llama.cpp's `--fit`. Fixed sizes are still available per model, per request (`num_ctx`), or globally in Settings.

## KV cache on disk (MLX models)

Processing a long prompt is the slow part of a request, and the result (the KV cache) normally lives only in RAM: it's gone when the model unloads, when Cranium restarts, or when enough other conversations have come by. For MLX models Cranium also keeps it on disk, the way oMLX does:

- **Paged.** A cache is cut into 256-token pages. Each page is named by a hash of its tokens chained onto the page before it, so conversations that begin the same way (system prompt, tools, earlier turns) share those pages, and a conversation that branches only writes what comes after the fork.
- **Automatic.** New pages are written in the background after every request. When a prompt arrives and RAM has less of it than the disk does, the pages are read back and only the rest is processed. A 23,000-token prompt that took a minute cold is restored in about a fifth of a second after a reload (35B model, M-series Mac).
- **Hybrid models too.** Models with recurrent or sliding-window layers beside the ordinary attention ones (Qwen3.5 and later) can't be paged per token for those layers, so each cached point of a conversation also gets a checkpoint of that state. These resume from the last checkpoint rather than from any page, and a checkpoint costs tens of megabytes; a conversation keeps only its newest ones.
- **Bounded.** The folder (`~/.cranium/kv-cache`) has a size limit, by default a fifth of the free disk space (2–32 GB); the least recently used pages go first. Change it, turn the cache off or empty it in **Settings → KV cache on disk**, or with `cranium cache` / `cranium cache clear`.

Pages are tied to the exact model files, so replacing a model never reuses stale pages. It applies to models running on mlx-lm; mlx-vlm and llama.cpp models use their engines' own in-memory caches, and models whose cache has no per-token layers, or that run with KV cache bits set, stay in RAM only.

## Remote access (serving the API to the internet)

**Settings → Remote access** turns on a separate public listener. It only serves inference (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/models`, `/api/chat`, `/api/generate`, `/api/embed`, `/api/tags`, `/api/show`). Model management, settings, logs, stats and runtime installs are never reachable from it. Every request needs an API key (`Authorization: Bearer crn_…`, or `x-api-key`). Keys are shown once and stored only as SHA-256 hashes, can be revoked instantly, and are rate-limited per key (requests per minute and concurrent requests). Statistics show which key made each request. The local API on 11435 is unchanged and stays loopback-only.

Ways to make it reachable:

| Method | URL | Setup |
|---|---|---|
| **Tailscale Funnel** (recommended) | `https://<machine>.<tailnet>.ts.net:8443` | Tailscale installed and logged in. Runs in the foreground, so stopping Cranium removes it and leaves other Funnel routes alone. |
| **Cloudflare Tunnel** | random `*.trycloudflare.com`, or your hostname with a tunnel token | `brew install cloudflared` |
| **Dynamic DNS** | `https://you.duckdns.org` or your Cloudflare-hosted name | DNS token. Port 443 forwarded to the listener (attempted automatically via UPnP). Let's Encrypt certificate issued automatically; the IP is re-checked every 5 minutes. Doesn't work behind carrier-grade NAT, which Cranium detects and warns about. |
| **Listener only** | `http://<host>:11436` | Bring your own reverse proxy or VPN. |

## Per-model settings

Each model has a **Settings** tab (Models → a model → Settings) with everything that affects how it loads and runs. Empty fields mean "automatic" or "use the global setting", and the panel shows the resulting context and memory live as you edit.

- **Prompt cache (llama.cpp):** on by default, so a prompt that starts like the previous one only processes what's new. *Prompt cache reuse* (256 tokens by default) also reuses cached chunks that moved, e.g. after an early message was dropped or edited. Set both globally in Settings → Performance or per model (`cranium set MODEL cache_reuse=512 cache_prompt=false`); your own `--cache-reuse` / `--no-cache-prompt` in the extra flags win.
- **Memory & context:** context window, KV cache type for keys and values (`f16`, `bf16`, `q8_0`, `q5_1`, `q5_0`, `q4_1`, `q4_0`, `iq4_nl`, `f32`), flash attention, GPU layers, MoE experts kept on the CPU, load mode (mmap/mlock)
- **Performance:** batch and micro-batch size, threads for generation and for prompt processing, parallel slots, unload-when-idle time
- **Sampling defaults:** temperature, top-p/k, min-p, repeat and presence penalties, max tokens, seed
- **Advanced:** RoPE scaling (linear/YaRN, frequency base and scale, original context), full-size SWA cache, extra llama-server flags
- **MLX models:** KV cache bits, prefill step, default max tokens

Settings are validated (e.g. a quantised V cache needs flash attention), and a loaded model reloads with new settings on its next request. **Save as variant** keeps a separate copy with its own settings and the same weights. From the CLI:

```sh
cranium set qwen3-coder:30b num_ctx=65536 kv=q8_0 ubatch_size=1024 temperature=0.6
cranium set qwen3-coder:30b kv= ubatch_size=        # clear back to automatic
```

## Live model status

While a request runs, Cranium shows what the model is doing. In order: **loading model**, **queued** (all slots busy), **processing prompt N%** (from llama.cpp's prompt-progress reports, with processed and total tokens), and **generating** (tokens and live tok/s). You can see it in the chat, on each model in **Running**, and in **Stats**. Ollama-API clients can opt in with `"cranium_progress": true` to receive `cranium_progress` events. OpenAI-API clients get llama.cpp's `prompt_progress` only if they ask for it with `"return_progress": true`; otherwise it's removed from their stream.

If a model runs out of GPU memory mid-request, Cranium detects the broken GPU backend from llama.cpp's log, restarts the model, and halves that model's automatic context next time. **Speculative decoding** is automatic. Many recent GGUFs (Qwen3.5/3.6/3.8 "MTP" builds, Gemma 4 and others) carry multi-token-prediction heads (`nextn_predict_layers`). Cranium detects them and runs llama.cpp with `--spec-type draft-mtp`, so the model drafts several tokens per step and verifies them in one pass. Output is identical, only faster.
- **Measured on an M1 Max with Qwen3.5-9B:** coding prompts generate about 35–70% faster. Prose gains less, because fewer drafts are accepted.
- **NVIDIA GPUs:** the gain is usually larger.
- **N-gram drafting** (`ngram`) is available as an opt-in. In testing it slowed down ordinary chat.
- **Settings:** set it globally in Settings → Performance, per model in its settings (with draft tokens), or with `cranium set MODEL speculative=off`.
- **Fallback:** if a build or model rejects it, Cranium loads the model without it.
- **Where to see it:** the Running tab shows when it's in use.

Models are fully offloaded to the GPU, so all memory planning uses **GPU memory**, not system RAM. Cranium asks llama.cpp (`llama-server --list-devices`) for each device's total and free memory: Metal's usable working set on Apple Silicon, or real VRAM on CUDA, Vulkan and ROCm, summed across GPUs.
- **Unified memory (Apple Silicon):** a model is also limited by the RAM the OS can hand out (free plus reclaimable).
- **Discrete GPUs:** Cranium uses the VRAM that's actually free, so other apps' usage counts. Free memory is re-measured whenever Cranium's own models change.
- **No GPU reported:** Cranium falls back to system RAM.

Idle Cranium models it can unload count as available. The **Running** tab shows the GPU, how much is used and how much the next model could get.

## Statistics

Every API request is tracked: in flight (waiting or generating), completed, failed and cancelled, with time to first token, latency percentiles, prompt and generated tokens, and generation speed. Totals are kept overall, per model and per endpoint, plus an hour of 10-second history. You can see it in the app's **Stats** view, as JSON at `GET /api/stats`, or as Prometheus metrics at `GET /metrics`. Statistics reset when Cranium restarts.

## Use models from Ollama, LM Studio and oMLX

Cranium picks up models you already have in other apps, without copying or re-downloading them.

- **Ollama and LM Studio GGUF files** are imported in place and run on Cranium's llama.cpp: `ollama/qwen3-coder:30b`, `lmstudio/<publisher>/<file>`. Ollama names work as-is (`cranium run qwen3-coder:30b`), and Ollama's default parameters and system prompt carry over. Some Ollama models use Ollama-specific GGUF variants that upstream llama.cpp can't load; Cranium detects that and transparently serves them through Ollama instead. Removing an imported model in Cranium only hides it; its files stay where they are.
- **oMLX's model folders** get the same treatment: MLX models whose architecture `mlx-lm` supports run directly from oMLX's storage, with no oMLX server and no API key. Anything newer (or not a chat model) stays available through oMLX's server. Folders oMLX symlinks from LM Studio are recognized and listed only once.
- **LM Studio MLX models** (Apple Silicon) also run directly from LM Studio's storage, on Cranium's own MLX runtime (Apple's `mlx-lm`, kept in a private environment under `~/.cranium/mlx`). Install it once with `cranium setup mlx` or **Settings → Engine → Install**. Until then, or if `mlx-lm` can't load a model, Cranium uses LM Studio's server instead. MLX models are text-only for now.
- **Connected servers** cover formats llama.cpp can't run (MLX safetensors) and remote machines. oMLX, LM Studio and Ollama are detected automatically, including custom ports. Their models appear as `@omlx/…`, `@lmstudio/…` and `@ollama/…`, even while the server is stopped, and the server is **started on demand** the first time you use one. Add any OpenAI-compatible endpoint (vLLM, llama-server, a remote box) under Settings → Model sources.
- Every source works everywhere: the app, the CLI, and the Ollama/OpenAI APIs. Clients pointed at Cranium see all of it.

## Desktop app

`app/` holds the macOS/Windows/Linux desktop app, built with Tauri: a React UI on top of the Rust engine running in-process. If a `cranium serve` daemon is already running, the app attaches to it instead of starting its own engine.

- **Chat**: streaming markdown with syntax highlighting, a collapsible "thinking" panel, image input for vision models (drop, paste or attach), editing and regenerating messages, per-chat system prompt and sampling settings, tok/s stats, and searchable chat history saved to `~/.cranium/chats.json`.
- **Discover**: browse Hugging Face for GGUF models, or MLX models on Apple Silicon.
  - **Find:** trending, most downloaded, most liked, recently updated or newest. Filter by kind (chat, vision, code, reasoning, mixture of experts, embeddings), by size, by publisher, or to only models that fit your machine. Paste a Hugging Face link to open it directly.
  - **Quantisations:** each one shows bits per weight and a quality tier, plus the memory it needs and the context Cranium would give it on your machine right now. That figure comes from the model's own GGUF header, read remotely before you download. Draft models and other helper files are hidden.
  - **Repo pages:** the rendered model card, details (architecture, layers, experts, max context, KV cache per 1k tokens, license, base model), and every other GGUF or MLX version of the same base model.
  - **Downloads:** run in the background with progress, cancel and resume.
- **Models**: details, capabilities, the chat template, raw GGUF metadata, and custom variants (system prompt, context length, temperature, extra llama-server flags).
- **Running**: loaded models, memory use against the eviction threshold, unload, and live llama-server logs.
- **Downloads**: every model download in one place, with speed, time left, pause, resume, retry and cancel. Downloads run in the engine, so closing the window doesn't stop them.
  - **Restarts:** unfinished downloads resume automatically when Cranium starts.
  - **Dropped connections:** retried with backoff, up to 5 minutes between tries.
  - **Partial files:** kept on pause and deleted on cancel.
  - **Concurrency:** two run at a time; the rest queue.
- **Settings**: engine, performance, Hugging Face token and storage settings.

```sh
cd app
npm install
npm run tauri dev                       # hot-reloading dev build
npm run tauri build -- --bundles app    # → target/release/bundle/macos/Cranium.app
```

### Building on Windows

Prerequisites (one-time):

1. **Visual Studio Build Tools** with the "Desktop development with C++" workload (provides the MSVC linker and resource compiler): `winget install Microsoft.VisualStudio.2022.BuildTools`, then tick that workload in the installer.
2. **Rust**: `winget install Rustlang.Rustup`, then `rustup default stable-msvc`.
3. **Node.js**: `winget install OpenJS.NodeJS.LTS`.
4. **WebView2**: preinstalled on Windows 10 (21H2+) and 11.
5. **llama.cpp** (to run models): `winget install llama.cpp`, or download a release zip from github.com/ggml-org/llama.cpp and set its `llama-server.exe` path in Settings. Pick the CUDA build for NVIDIA GPUs and the Vulkan build for AMD/Intel.

Then, in a new terminal:

```powershell
cd app
npm install
npm run tauri build -- --bundles nsis   # → target\release\bundle\nsis\Cranium_0.1.0_x64-setup.exe
```

Use `--bundles msi` for an MSI installer instead. The unsigned installer triggers a SmartScreen warning ("More info → Run anyway") until it's code-signed.

## Cranium's own llama.cpp

Cranium installs and updates its own copy of llama.cpp from prebuilt releases on GitHub (official or Unsloth's), kept in `~/.cranium/llama.cpp/`. It picks the right build for your machine (Metal on Apple Silicon; CUDA when an NVIDIA GPU is present; Vulkan or CPU otherwise) and you can override that. Every download is verified against GitHub's SHA-256 digest and test-run before it's switched on. The previous version is kept for rollback, and idle models restart on the new version automatically.

- **Channels:** `stable` follows llama.cpp's versioned releases (e.g. `v1.1.0` → build `b12774`); `latest` follows the newest build, published several times a day.
- **Sources:** `official` (ggml-org/llama.cpp) or `unsloth` ([unslothai/llama.cpp](https://github.com/unslothai/llama.cpp)): upstream builds plus Unsloth's patches, mostly NVIDIA CUDA speedups and early support for new models. On Apple Silicon the two benchmark the same. Unsloth publishes its own releases, so channels don't apply to it. Pick one in Settings → Engine → Source or with `cranium update --repo unsloth`; the choice is saved.
- **Rate limits:** update checks use GitHub's anonymous API (60 requests an hour). Set `GITHUB_TOKEN` to raise the limit.
- **Settings → Engine** shows the active version, available updates (checked every 6 hours, optionally installed automatically), and the installed versions with Use and Remove.
- **Which binary is used:** a custom path set in Settings wins; otherwise *Automatic* uses Cranium's copy if installed and the system's `llama-server` otherwise. You can also force either.

```sh
cranium update --check      # what's installed / available
cranium update              # install or update (default channel from settings)
cranium update --channel latest
cranium update --build b12816
cranium update --repo unsloth     # switch to Unsloth's builds (saved)
cranium update --repo official    # and back
cranium runtime             # list installed versions
cranium runtime use b12774-metal   # switch / roll back
```

## CLI install

```sh
cargo install --path .
cranium update              # installs Cranium's own llama.cpp (or use brew install llama.cpp)
```

## Usage

```sh
cranium search qwen3                         # find GGUF repos on Hugging Face
cranium pull --list unsloth/Qwen3-8B-GGUF    # see the quants and their sizes
cranium run unsloth/Qwen3-8B-GGUF            # pulls (default Q4_K_M) then chats
cranium run qwen3-8b-gguf "why is the sky blue" --think --verbose
cat main.rs | cranium run qwen3-8b-gguf "review this"
cranium run some/vision-GGUF -i photo.jpg "what's in this?"

cranium ls | ps | show <model> [--template|--metadata] | rm <model> | stop <model> | logs <model>
cranium serve                                # run the daemon in the foreground (`run` starts it automatically)
```

Make a variant with its own defaults. It shares the weights, so it takes no extra disk:

```sh
cranium create coder --from qwen3-8b-gguf -s "You are a terse senior engineer." -p temperature=0.2 -c 32768
cranium create mymodel --file ./model.gguf --arg=--rope-scaling --arg=yarn
```

In-chat commands: `/set system …`, `/set think on|off|high`, `/set temperature 0.6`, `/set num_ctx 16384`, `/image path`, `/load model`, `/clear`, `/show`, `/bye`, and `"""` for multi-line input.

## API

The default address is `http://127.0.0.1:11435`. That's one port above Ollama's, so both can run side by side. Set `CRANIUM_HOST=127.0.0.1:11434` to take Ollama's place.

| Ollama                                                                        | OpenAI                                              | Cranium extras                          |
|-------------------------------------------------------------------------------|-----------------------------------------------------|-----------------------------------------|
| `/api/chat` `/api/generate` `/api/embed` `/api/embeddings`                    | `/v1/chat/completions` `/v1/completions`            | `POST /api/unload`                      |
| `/api/tags` `/api/ps` `/api/show` `/api/pull` `/api/delete` `/api/copy` `/api/create` | `/v1/embeddings` `/v1/models` `/v1/rerank`  | `GET /api/logs?model=` `GET /api/search?q=` `GET /api/stats` `GET /metrics` |

Supported: streaming, tools/tool calls, `format: "json"` or a JSON schema, `think` (bool or effort level), images, `keep_alive`, `num_ctx`, raw mode, FIM via `suffix`, and empty-prompt load/unload.

## Configuration

`~/.cranium/config.json` (all fields optional):

```json
{
  "host": "127.0.0.1:11435",
  "llama_server": "/opt/homebrew/bin/llama-server",
  "keep_alive_secs": 300,
  "max_loaded_models": 3,
  "default_ctx": 8192,
  "gpu_layers": 999,
  "parallel": 2,
  "flash_attn": "auto",
  "extra_args": []
}
```

Environment variables: `CRANIUM_HOME`, `CRANIUM_MODELS`, `CRANIUM_HOST`, `CRANIUM_LLAMA_SERVER`, `CRANIUM_LOG`, `HF_TOKEN` (the `huggingface-cli login` token is picked up automatically).

## Layout

```
app/             desktop app (Tauri): src-tauri/ embeds the engine, src/ is the React UI
src/
  main.rs        CLI definition
  cli.rs         client commands + interactive chat
  config.rs      config & paths
  store.rs       model manifests, name resolution
  hf.rs          Hugging Face search / quant picking / resumable verified downloads
  gguf.rs        GGUF metadata reader
  runner.rs      llama-server process pool (lazy load, keep-alive, LRU + memory eviction)
  api/           axum server: ollama.rs (translation), openai.rs (proxy), sse.rs
```
