//! Manages a pool of `llama-server` child processes, one per loaded model.
//!
//! * Models load lazily on first request and are routed by name.
//! * Idle models are unloaded after their keep-alive expires.
//! * The pool respects `max_loaded_models` and a memory budget, evicting
//!   the least-recently-used idle model first.
//! * In-flight requests hold a [`Lease`], so a busy model is never evicted.

use crate::config::Config;
use crate::store::{Manifest, Store};
use anyhow::{Context, Result, anyhow, bail};
use serde::Serialize;
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::Child;

const LOG_LINES: usize = 400;
const LOAD_TIMEOUT: Duration = Duration::from_secs(900);

#[derive(Debug, Clone, Default)]
pub struct LoadOpts {
    /// Requested per-request context size; reload if it differs from the running one.
    pub num_ctx: Option<u32>,
    /// `None` = use default; `Some(None)` = forever; `Some(Some(d))` = d.
    pub keep_alive: Option<Option<Duration>>,
    pub embedding: bool,
    /// The request carries images: an MLX model switches to mlx-vlm if it can see.
    pub images: bool,
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
struct Key {
    name: String,
    embedding: bool,
}

pub struct Instance {
    key: Key,
    pub manifest: Manifest,
    /// The `model` value this backend expects in requests.
    pub model_id: String,
    /// `llama.cpp` or `mlx`.
    pub engine: &'static str,
    /// How the context window / KV cache were chosen (llama.cpp models).
    pub plan: Option<crate::plan::Plan>,
    /// Estimated memory footprint (weights + KV cache + overhead).
    pub mem_bytes: u64,
    pub port: u16,
    pub ctx: u32,
    pub parallel: u32,
    /// Speculative decoding in use (`MTP`, `n-gram`), if any.
    pub speculative: Option<String>,
    pub pid: Option<u32>,
    child: Mutex<Option<Child>>,
    loaded_at: Instant,
    last_used: Mutex<Instant>,
    keep_alive: Mutex<Option<Duration>>,
    active: AtomicUsize,
    logs: Arc<Mutex<VecDeque<String>>>,
    /// Set when the GPU backend failed (e.g. out of memory); the process may
    /// still be running but can't serve requests anymore.
    broken: Arc<std::sync::atomic::AtomicBool>,
    /// When llama-server last printed anything (it logs progress every few
    /// seconds while working).
    last_log: Arc<Mutex<Instant>>,
    /// Lowest shared (system RAM) and highest dedicated (VRAM) GPU memory
    /// seen for the process (Windows).
    shared_min: std::sync::atomic::AtomicU64,
    dedicated_max: std::sync::atomic::AtomicU64,
    /// Part of its GPU memory was moved to system RAM: it runs at a crawl
    /// until it's restarted.
    spilled: std::sync::atomic::AtomicBool,
    spilled_at: Mutex<Option<Instant>>,
    /// Consecutive checks that saw heavy PCIe traffic while it was busy.
    thrash: std::sync::atomic::AtomicU32,
    /// Another model is waiting for its memory: it finishes the requests it
    /// has but takes no new ones, so it goes idle and can be swapped out.
    draining: std::sync::atomic::AtomicBool,
    /// Stops the process at next launch if Cranium dies without stopping it.
    _tracked: Option<crate::process::Tracked>,
}

impl Instance {
    /// Other programs took VRAM it needs: it crawls until it's reloaded.
    fn mark_spilled(&self, why: &str) {
        if !self.spilled.swap(true, Ordering::SeqCst) {
            *self.spilled_at.lock().unwrap() = Some(Instant::now());
            tracing::warn!(
                "{}: {why} (other programs need GPU memory); it will be slow until it's reloaded",
                self.manifest.name
            );
        }
    }

    pub fn base_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    fn expires_at(&self) -> Option<Instant> {
        let ka = (*self.keep_alive.lock().unwrap())?;
        Some(*self.last_used.lock().unwrap() + ka)
    }

    fn is_idle(&self) -> bool {
        self.active.load(Ordering::SeqCst) == 0
    }

    fn alive(&self) -> bool {
        if self.broken.load(Ordering::SeqCst) {
            return false;
        }
        match self.child.lock().unwrap().as_mut() {
            Some(c) => matches!(c.try_wait(), Ok(None)),
            None => false,
        }
    }

    /// Kill the server. Await the returned process to know its memory is free.
    fn stop(&self) -> Option<tokio::process::Child> {
        let mut c = self.child.lock().unwrap().take()?;
        let _ = c.start_kill();
        Some(c)
    }

    fn kill(&self) {
        if let Some(mut c) = self.stop() {
            tokio::spawn(async move {
                let _ = c.wait().await;
            });
        }
    }

    pub fn recent_logs(&self, n: usize) -> Vec<String> {
        let l = self.logs.lock().unwrap();
        l.iter().skip(l.len().saturating_sub(n)).cloned().collect()
    }
}

/// Holds a model "in use". Dropping it marks the request finished.
pub struct Lease(Arc<Instance>);

impl std::ops::Deref for Lease {
    type Target = Instance;
    fn deref(&self) -> &Instance {
        &self.0
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        *self.0.last_used.lock().unwrap() = Instant::now();
        self.0.active.fetch_sub(1, Ordering::SeqCst);
    }
}

#[derive(Serialize)]
pub struct RunningModel {
    pub name: String,
    /// GPU memory filled up after it loaded; it may be spilling into system
    /// RAM (slow) until it's reloaded.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub vram_full: bool,
    /// `loading` or `ready`.
    pub state: &'static str,
    /// Speculative decoding in use (`MTP`, `n-gram`), if any.
    pub speculative: Option<String>,
    pub engine: &'static str,
    pub model: String,
    /// Estimated total memory: weights + KV cache + overhead.
    pub size: u64,
    pub weights_bytes: u64,
    pub kv_bytes: u64,
    /// KV cache precision (`f16`, `q8_0`); None for MLX.
    pub cache_type: Option<String>,
    /// Context chosen automatically from free memory.
    pub ctx_auto: bool,
    pub ctx_reason: Option<String>,
    pub digest: String,
    pub context_length: u32,
    pub parallel: u32,
    pub embedding: bool,
    pub pid: Option<u32>,
    pub port: u16,
    pub active_requests: usize,
    pub uptime_secs: u64,
    /// Seconds until unload; None = never.
    pub expires_in_secs: Option<i64>,
    pub details: crate::store::Details,
}

pub struct Runner {
    /// Models currently being loaded: name → (started, estimated bytes).
    loading: Mutex<HashMap<String, (Instant, u64)>>,
    /// Out-of-memory crashes per model; each halves its automatic context.
    oom: Mutex<HashMap<String, u32>>,
    /// MLX models mlx-vlm couldn't load when a chat brought images; they stay on mlx-lm.
    no_vlm: Mutex<std::collections::HashSet<String>>,
    cfg: Config,
    store: Store,
    instances: Mutex<HashMap<Key, Arc<Instance>>>,
    load_lock: tokio::sync::Mutex<()>,
    http: reqwest::Client,
    system_memory: u64,
    /// GPUs llama.cpp uses, refreshed in the background.
    gpu: std::sync::RwLock<GpuState>,
    created: Instant,
    /// Ask the probe thread for a fresh GPU reading now.
    reprobe: std::sync::atomic::AtomicBool,
}

#[derive(Default, Clone)]
struct GpuState {
    probed: bool,
    devices: Vec<crate::gpu::Device>,
    /// Memory our own models used when `devices[].free` was measured.
    ours_at_probe: u64,
    /// A discrete GPU with our models on it is (nearly) out of memory:
    /// other programs grew after they loaded. Models spill into system RAM
    /// (Windows) and slow to a crawl, so idle ones are reloaded to fit.
    full: bool,
}

/// Free VRAM below this, with our models loaded, counts as a full card.
const FULL_BELOW: u64 = 256 << 20;
/// How long a load waits for busy models to finish before loading beside them.
const BUSY_WAIT: Duration = Duration::from_secs(600);
/// More of a process's GPU memory than this moved out of VRAM: spilled.
const SPILL_ABOVE: u64 = 192 << 20;
/// A spilled model that's still busy (or silent) after this long is stuck.
const STALL: Duration = Duration::from_secs(60);
/// PCIe traffic (MB/s) that means a busy model's memory is being shuffled in
/// and out of VRAM; a model that fits moves well under 100 MB/s.
const THRASH_MBPS: u64 = 2000;

/// What limits model memory, for the UI.
#[derive(Debug, Clone, serde::Serialize)]
pub struct MemoryInfo {
    /// `unified` (Apple Silicon), `vram` (discrete GPUs) or `system` (no GPU).
    pub kind: &'static str,
    /// GPU memory llama.cpp can use (or system RAM without a GPU).
    pub total: u64,
    /// What Cranium lets models use in total.
    pub budget: u64,
    /// What a new model could get right now.
    pub free: u64,
    /// Used by Cranium's loaded models.
    pub used: u64,
    pub system: u64,
    pub devices: Vec<crate::gpu::Device>,
}

impl Runner {
    pub fn new(cfg: Config, store: Store) -> Arc<Self> {
        let r = Arc::new(Self {
            loading: Mutex::new(HashMap::new()),
            oom: Mutex::new(HashMap::new()),
            no_vlm: Mutex::new(Default::default()),
            cfg,
            store,
            instances: Mutex::new(HashMap::new()),
            load_lock: tokio::sync::Mutex::new(()),
            http: reqwest::Client::builder()
                .timeout(Duration::from_secs(5))
                .build()
                .unwrap(),
            system_memory: system_memory().unwrap_or(16 << 30),
            gpu: Default::default(),
            created: Instant::now(),
            reprobe: Default::default(),
        });
        // GPU memory: probe now, then again whenever our models' footprint
        // changes (discrete GPUs report live free VRAM) or every few minutes.
        let weak = Arc::downgrade(&r);
        std::thread::spawn(move || {
            let mut last: Option<(Instant, u64)> = None;
            let mut last_spill = Instant::now();
            loop {
                let Some(r) = weak.upgrade() else { break };
                let ours = r.used_memory();
                let unified = r.gpu.read().unwrap().devices.iter().any(|d| d.unified());
                let every = if unified { 300 } else { 30 };
                let due = match last {
                    None => true,
                    Some((t, o)) => {
                        t.elapsed().as_secs() >= every
                            || (!unified && o != ours)
                            || r.reprobe.swap(false, Ordering::SeqCst)
                    }
                };
                if due {
                    r.probe_gpu(ours);
                    last = Some((Instant::now(), ours));
                }
                if !unified && last_spill.elapsed() >= Duration::from_secs(10) {
                    r.check_spill();
                    last_spill = Instant::now();
                }
                drop(r);
                std::thread::sleep(Duration::from_secs(2));
            }
        });
        let weak = Arc::downgrade(&r);
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_secs(2)).await;
                match weak.upgrade() {
                    Some(r) => r.reap(),
                    None => break,
                }
            }
        });
        r
    }

    fn gpu_state(&self) -> GpuState {
        // Right after start, wait briefly for the first probe so the first
        // plan isn't made from system RAM.
        while !self.gpu.read().unwrap().probed && self.created.elapsed() < Duration::from_secs(8) {
            std::thread::sleep(Duration::from_millis(50));
        }
        self.gpu.read().unwrap().clone()
    }

    /// Ask llama.cpp for each GPU's total and free memory. `ours` is what our
    /// loaded models account for right now.
    fn probe_gpu(&self, ours: u64) {
        let devices = self
            .cfg
            .llama_server_bin()
            .ok()
            .and_then(|b| crate::gpu::probe(&b));
        let mut g = self.gpu.write().unwrap();
        // Keep the last good answer if llama-server is momentarily unavailable.
        if let Some(d) = devices {
            if d.is_empty() && !g.probed {
                tracing::warn!(
                    "llama-server found no GPU; models will run on the CPU \
                     (if you have one, its backend's libraries didn't load)"
                );
            }
            g.full = ours > 0
                && d.iter().any(|x| !x.unified() && x.total > 0 && x.free < FULL_BELOW);
            if g.full && !g.devices.iter().any(|x| x.free < FULL_BELOW) {
                tracing::warn!(
                    "GPU memory is full: other programs are using more than when the models loaded;                      idle models will be reloaded to fit"
                );
            }
            g.devices = d;
            g.ours_at_probe = ours;
        }
        g.probed = true;
    }

    /// Notice models whose GPU memory Windows moved into system RAM.
    fn check_spill(&self) {
        let pids: Vec<(u32, Arc<Instance>)> = self
            .instances
            .lock()
            .unwrap()
            .values()
            .filter(|i| i.engine == "llama.cpp")
            .filter_map(|i| Some((i.pid?, i.clone())))
            .collect();
        if pids.is_empty() {
            return;
        }
        // The driver shuffling memory in and out of VRAM doesn't always show in
        // per-process counters, but it does on the PCIe bus.
        if pids.iter().any(|(_, i)| !i.is_idle()) {
            let pcie = crate::gpu::pcie_mbps();
            for (_, i) in &pids {
                if !i.is_idle() && pcie.is_some_and(|mbps| mbps > THRASH_MBPS) {
                    if i.thrash.fetch_add(1, Ordering::SeqCst) + 1 >= 2 {
                        i.mark_spilled(&format!(
                            "{} MB/s of PCIe traffic while it works: its memory is being moved in and out of VRAM",
                            pcie.unwrap_or(0)
                        ));
                    }
                } else {
                    i.thrash.store(0, Ordering::SeqCst);
                }
            }
        }
        let Some(mem) = crate::gpu::process_memory() else {
            return;
        };
        for (pid, i) in pids {
            let Some(&(dedicated, shared)) = mem.get(&pid) else { continue };
            // Ignore the first seconds of loading, while buffers settle.
            if i.loaded_at.elapsed() < Duration::from_secs(20) {
                continue;
            }
            let min = i.shared_min.fetch_min(shared, Ordering::SeqCst).min(shared);
            let max = i.dedicated_max.fetch_max(dedicated, Ordering::SeqCst).max(dedicated);
            // Moved to system RAM, or evicted from VRAM altogether.
            let lost = (shared - min).max(max - dedicated);
            if lost > SPILL_ABOVE {
                i.mark_spilled(&format!("{} MB of its GPU memory was moved out of VRAM", lost >> 20));
            }
        }
    }

    fn used_memory(&self) -> u64 {
        self.instances
            .lock()
            .unwrap()
            .values()
            .map(|i| i.mem_bytes)
            .sum()
    }

    /// Memory models can live in: total GPU memory llama.cpp reports, or
    /// system RAM when there's no GPU.
    pub fn total_memory(&self) -> u64 {
        let g = self.gpu_state();
        match g.devices.iter().map(|d| d.total).sum::<u64>() {
            0 => self.system_memory,
            n => n,
        }
    }

    pub fn memory_info(&self) -> MemoryInfo {
        let g = self.gpu_state();
        MemoryInfo {
            kind: if g.devices.is_empty() {
                "system"
            } else if g.devices.iter().any(|d| d.unified()) {
                "unified"
            } else {
                "vram"
            },
            total: self.total_memory(),
            budget: self.budget(),
            free: self.free_budget(None),
            used: self.used_memory(),
            system: self.system_memory,
            devices: g.devices,
        }
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }

    pub fn store(&self) -> &Store {
        &self.store
    }

    /// Get a running instance for `name`, loading it if necessary.
    /// Would this request move the model from mlx-lm to mlx-vlm (it has images and the
    /// model can see, but mlx-lm normally runs it)?
    pub fn image_switch(&self, m: &Manifest, images: bool) -> bool {
        images
            && m.is_mlx()
            && crate::mlx::runtime_for(&self.cfg, m.details.architecture.as_deref())
                == Some(crate::mlx::Runtime::Lm)
            && crate::mlx::runtime_for_request(
                &self.cfg,
                m.primary(),
                m.details.architecture.as_deref(),
                true,
            ) == Some(crate::mlx::Runtime::Vlm)
    }

    /// mlx-vlm already failed to load this model for an image chat.
    pub fn vlm_failed(&self, name: &str) -> bool {
        self.no_vlm.lock().unwrap().contains(name)
    }

    /// Run this request on mlx-vlm instead of mlx-lm.
    fn wants_vlm(&self, m: &Manifest, images: bool) -> bool {
        self.image_switch(m, images) && !self.vlm_failed(&m.name)
    }

    pub async fn acquire(&self, name: &str, opts: LoadOpts) -> Result<Lease> {
        let manifest = self.store.resolve(name)?;
        if self.image_switch(&manifest, opts.images) && self.vlm_failed(&manifest.name) {
            bail!(
                "{} can't read images here: mlx-vlm couldn't load its files, and mlx-lm is text-only. Send the message without the image",
                manifest.name
            );
        }
        let embedding = opts.embedding || manifest.details.embedding;
        let key = Key {
            name: manifest.name.clone(),
            embedding,
        };

        if let Some(lease) = self.try_existing(&key, &manifest, &opts) {
            return Ok(lease);
        }
        let _guard = self.load_lock.lock().await;
        if let Some(lease) = self.try_existing(&key, &manifest, &opts) {
            return Ok(lease);
        }
        // A stale or mismatched instance for this key? Drop it.
        if let Some(old) = self.instances.lock().unwrap().remove(&key) {
            tracing::info!("reloading {} (context or model changed)", key.name);
            old.kill();
        }
        let manifest_for_switch = manifest.clone();
        let drained = self.wait_for_room(&key, &manifest, &opts).await;
        let plan = self.plan_for(&manifest, &opts, embedding);
        let need = plan.as_ref().map_or(manifest.size, |p| p.total_bytes());
        // Let unloaded models exit first, or the new one allocates while
        // their VRAM is still taken and spills into system RAM.
        let stopped = self.make_room(&manifest, need);
        // Models that went idle were swapped out; any still busy (timed out) serve again.
        for i in drained {
            i.draining.store(false, Ordering::SeqCst);
        }
        let evicted = !stopped.is_empty();
        for mut c in stopped {
            let _ = tokio::time::timeout(Duration::from_secs(15), c.wait()).await;
        }
        // The plan counted on the evicted models' estimated sizes; measure
        // what's really free now and plan again from that.
        let (plan, need) = if evicted {
            tokio::task::block_in_place(|| self.probe_gpu(self.used_memory()));
            let plan = self.plan_for(&manifest, &opts, embedding);
            let need = plan.as_ref().map_or(manifest.size, |p| p.total_bytes());
            (plan, need)
        } else {
            (plan, need)
        };
        self.loading
            .lock()
            .unwrap()
            .insert(key.name.clone(), (Instant::now(), need));
        let mut spawned = self
            .spawn(key.clone(), manifest.clone(), &opts, plan.clone(), false)
            .await;
        // A build or model that can't do speculative decoding shouldn't stop
        // the model from loading: try again without it.
        if let Err(e) = &spawned
            && !manifest.is_mlx()
            && !embedding
            && self
                .cfg
                .llama_server_bin()
                .ok()
                .and_then(|b| self.speculation(&manifest, &b))
                .is_some()
        {
            tracing::warn!(
                "{} failed to load with speculative decoding, retrying without: {e:#}",
                manifest.name
            );
            spawned = self.spawn(key.clone(), manifest, &opts, plan, true).await;
        }
        self.loading.lock().unwrap().remove(&key.name);
        if spawned.is_err() && self.wants_vlm(&manifest_for_switch, opts.images) {
            self.no_vlm.lock().unwrap().insert(key.name.clone());
        }
        let inst = Arc::new(spawned?);
        inst.active.fetch_add(1, Ordering::SeqCst);
        self.instances.lock().unwrap().insert(key, inst.clone());
        Ok(Lease(inst))
    }

    /// Busy models would squeeze this one into a smaller context (or not
    /// fit at all): stop giving them new requests and wait, up to
    /// `BUSY_WAIT`, until they finish, so they can be swapped out. Loading
    /// both would overfill the GPU. Returns the models put on hold.
    async fn wait_for_room(&self, key: &Key, m: &Manifest, opts: &LoadOpts) -> Vec<Arc<Instance>> {
        let deadline = Instant::now() + BUSY_WAIT;
        let mut held: Vec<Arc<Instance>> = vec![];
        loop {
            let (Some(now), Some(ideal)) = (
                self.plan_with(m, opts, key.embedding, false),
                self.plan_with(m, opts, key.embedding, true),
            ) else {
                break;
            };
            let squeezed = now.ctx < ideal.ctx || now.total_bytes() > self.free_budget(Some(&m.name));
            let busy: Vec<Arc<Instance>> = self
                .instances
                .lock()
                .unwrap()
                .values()
                .filter(|i| &i.key != key && !i.is_idle())
                .cloned()
                .collect();
            if !squeezed || busy.is_empty() {
                break;
            }
            if Instant::now() > deadline {
                tracing::warn!("{} still busy after {}s; loading {} beside it", busy[0].manifest.name, BUSY_WAIT.as_secs(), m.name);
                break;
            }
            for i in busy {
                if !i.draining.swap(true, Ordering::SeqCst) {
                    tracing::info!("waiting for {} to finish its requests before loading {}", i.manifest.name, m.name);
                    held.push(i);
                }
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
        held
    }

    fn try_existing(&self, key: &Key, m: &Manifest, opts: &LoadOpts) -> Option<Lease> {
        let map = self.instances.lock().unwrap();
        let inst = map.get(key)?;
        if !inst.alive()
            || inst.draining.load(Ordering::SeqCst)
            || inst.manifest.digest != m.digest
            || inst.manifest.params.extra_args != m.params.extra_args
            || inst.manifest.params.load != m.params.load
            || inst.manifest.params.num_ctx != m.params.num_ctx
        {
            return None;
        }
        if let Some(want) = opts.num_ctx
            && want != inst.ctx
            && !inst.engine.starts_with("mlx")
        {
            return None;
        }
        // Running on mlx-lm (text-only) but this request has images: reload on mlx-vlm.
        if inst.engine == "mlx" && self.wants_vlm(m, opts.images) {
            return None;
        }
        if let Some(ka) = opts.keep_alive {
            *inst.keep_alive.lock().unwrap() = ka;
        }
        inst.active.fetch_add(1, Ordering::SeqCst);
        *inst.last_used.lock().unwrap() = Instant::now();
        Some(Lease(inst.clone()))
    }

    /// Evict idle models (LRU first) until the new one fits.
    /// Memory Cranium lets models use in total.
    pub fn budget(&self) -> u64 {
        let g = self.gpu_state();
        let vram: u64 = g.devices.iter().map(|d| d.total).sum();
        if vram == 0 {
            // CPU only: leave a quarter of RAM for everything else.
            self.system_memory * 3 / 4
        } else if g.devices.iter().any(|d| d.unified()) {
            // Metal's figure is already the GPU's share of unified memory.
            vram
        } else {
            // Discrete VRAM: keep a little for the display and driver.
            vram - (vram / 20).max(512 << 20)
        }
    }

    /// Memory a model could get right now: our budget minus busy models,
    /// and no more than what's free (plus idle models we'd evict).
    pub fn free_budget(&self, except: Option<&str>) -> u64 {
        self.budget_with(except, false)
    }

    /// `free_budget`, optionally as if every other model were idle.
    fn budget_with(&self, except: Option<&str>, all_idle: bool) -> u64 {
        let (mut busy, mut idle) = (0u64, 0u64);
        for i in self
            .instances
            .lock()
            .unwrap()
            .values()
            .filter(|i| Some(i.manifest.name.as_str()) != except)
        {
            if all_idle || i.is_idle() {
                idle += i.mem_bytes
            } else {
                busy += i.mem_bytes
            }
        }
        let mut budget = self.budget().saturating_sub(busy);
        let g = self.gpu_state();
        if !g.devices.is_empty() && !g.devices.iter().any(|d| d.unified()) {
            // Discrete GPUs: what's free on the cards (other apps use VRAM
            // too), corrected for models we loaded or unloaded since, plus
            // idle models of ours we'd evict.
            let free: u64 = g.devices.iter().map(|d| d.free).sum();
            let ours = self.used_memory();
            let free_now = (free + g.ours_at_probe).saturating_sub(ours);
            budget = budget.min((free_now + idle).saturating_sub(256 << 20));
        } else if let Some(avail) = available_memory() {
            // Unified memory or CPU: limited by what the OS can hand out.
            budget = budget.min((avail + idle).saturating_sub(2 << 30));
        }
        budget
    }

    /// Plan a model that isn't downloaded yet, from its GGUF header.
    pub fn plan_remote(
        &self,
        info: Option<&crate::gguf::GgufInfo>,
        weights: u64,
    ) -> crate::plan::Plan {
        let model_max = info
            .and_then(|i| i.context_length())
            .unwrap_or(4096)
            .min(u32::MAX as u64) as u32;
        crate::plan::plan(crate::plan::Inputs {
            info,
            weights,
            model_max,
            budget: self.free_budget(None),
            requested: (self.cfg.default_ctx > 0).then_some(self.cfg.default_ctx),
            auto_max: self.cfg.max_auto_ctx,
            allow_q8: self.cfg.flash_attn != "off",
            kv_types: None,
            parallel: self.cfg.parallel,
            ubatch: 0,
            mtp: self.cfg.speculative != "off"
                && info.and_then(|i| {
                    let a = i.architecture()?.to_string();
                    i.get_u64(&format!("{a}.nextn_predict_layers"))
                }) > Some(0),
        })
    }

    /// Speculative decoding flags for a llama.cpp model: the model's own MTP
    /// heads when it has them (faster generation, most on code and other
    /// predictable text); n-gram drafting only when chosen explicitly.
    /// Returns a label for the UI and the flags. `None` when off or when this
    /// llama.cpp build can't do it.
    pub fn speculation(
        &self,
        m: &Manifest,
        bin: &std::path::Path,
    ) -> Option<(String, Vec<String>)> {
        let ls = &m.params.load;
        let mode = ls
            .speculative
            .clone()
            .unwrap_or_else(|| self.cfg.speculative.clone());
        if mode == "off" || m.is_mlx() {
            return None;
        }
        let mtp_heads = m
            .gguf()
            .ok()
            .and_then(|i| {
                let a = i.architecture()?.to_string();
                i.get_u64(&format!("{a}.nextn_predict_layers"))
            })
            .unwrap_or(0);
        let kind = match mode.as_str() {
            "mtp" => (mtp_heads > 0).then_some("draft-mtp")?,
            "ngram" => "ngram-mod",
            // Auto: MTP only. N-gram drafting measured slower on ordinary
            // chat (it only pays off on very repetitive output), so it's opt-in.
            _ => (mtp_heads > 0).then_some("draft-mtp")?,
        };
        if !crate::llamacpp::spec_types(bin).iter().any(|t| t == kind) {
            return None;
        }
        let mut args = vec!["--spec-type".to_string(), kind.to_string()];
        if let Some(n) = ls.spec_draft_max {
            let flag = if kind == "draft-mtp" {
                "--spec-draft-n-max"
            } else {
                "--spec-ngram-mod-n-max"
            };
            args.extend([flag.to_string(), n.to_string()]);
        }
        let label = if kind == "draft-mtp" { "MTP" } else { "n-gram" };
        Some((label.to_string(), args))
    }

    /// Decide context window and KV cache type for a llama.cpp model.
    /// The context window a chat request to this model gets: the running
    /// instance's when loaded, else what loading it now would choose. MLX has
    /// no fixed window, so its model maximum stands.
    pub fn served_ctx(&self, m: &Manifest) -> Option<u64> {
        if m.details.embedding {
            return None;
        }
        let running = self
            .instances
            .lock()
            .unwrap()
            .values()
            .find(|i| i.manifest.name == m.name && !i.key.embedding)
            .map(|i| i.ctx);
        if let Some(ctx) = running.filter(|c| *c > 0) {
            return Some(ctx as u64);
        }
        if m.is_mlx() {
            return m.details.context_length;
        }
        self.plan_for(m, &LoadOpts::default(), false)
            .map(|p| p.ctx as u64)
    }

    pub fn plan_for(
        &self,
        m: &Manifest,
        opts: &LoadOpts,
        embedding: bool,
    ) -> Option<crate::plan::Plan> {
        self.plan_with(m, opts, embedding, false)
    }

    /// `plan_for`, optionally as if every other model were idle (evictable).
    fn plan_with(
        &self,
        m: &Manifest,
        opts: &LoadOpts,
        embedding: bool,
        all_idle: bool,
    ) -> Option<crate::plan::Plan> {
        if m.is_mlx() {
            return None;
        }
        let info = m.gguf().ok();
        let model_max = m
            .details
            .context_length
            .unwrap_or(4096)
            .min(u32::MAX as u64) as u32;
        let requested = opts
            .num_ctx
            .or(m.params.num_ctx)
            .or((self.cfg.default_ctx > 0).then_some(self.cfg.default_ctx));
        // Memory this model can actually get: our budget minus busy models,
        // and no more than what's free right now (plus idle models we'd evict).
        let budget = self.budget_with(Some(&m.name), all_idle);
        let ooms = self.oom.lock().unwrap().get(&m.name).copied().unwrap_or(0);
        let auto_max = if embedding {
            self.cfg.max_auto_ctx.min(8192)
        } else {
            self.cfg.max_auto_ctx
        };
        let auto_max = (auto_max >> ooms.min(5)).max(4096);
        let mut p = crate::plan::plan(crate::plan::Inputs {
            info: info.as_ref(),
            weights: m.size,
            model_max,
            budget,
            requested,
            auto_max,
            allow_q8: m
                .params
                .load
                .flash_attn
                .as_deref()
                .unwrap_or(&self.cfg.flash_attn)
                != "off",
            kv_types: match (&m.params.load.cache_type_k, &m.params.load.cache_type_v) {
                (None, None) => None,
                (k, v) => Some((
                    k.clone().unwrap_or_else(|| "f16".into()),
                    v.clone().unwrap_or_else(|| "f16".into()),
                )),
            },
            parallel: if embedding {
                1
            } else {
                m.params.load.parallel.unwrap_or(self.cfg.parallel).max(1)
            },
            ubatch: ubatch_size(m, &self.cfg.extra_args),
            mtp: !embedding
                && self
                    .cfg
                    .llama_server_bin()
                    .ok()
                    .and_then(|b| self.speculation(m, &b))
                    .is_some_and(|(label, _)| label == "MTP"),
        });
        if ooms > 0 && p.auto {
            p.reason
                .push_str(" — reduced after running out of GPU memory");
        }
        Some(p)
    }

    /// Unload idle models, least recently used first, until the new one fits:
    /// within the model limit, our budget and, on discrete GPUs, the VRAM
    /// that's actually free (other programs use it too). Returns the stopped
    /// servers, to wait on before the new one allocates.
    fn make_room(&self, incoming: &Manifest, need: u64) -> Vec<tokio::process::Child> {
        let budget = self.budget();
        let g = self.gpu_state();
        let vram: u64 = g.devices.iter().map(|d| d.total).sum();
        // VRAM other programs held at the last probe.
        let others = (vram > 0 && !g.devices.iter().any(|d| d.unified())).then(|| {
            let free: u64 = g.devices.iter().map(|d| d.free).sum();
            vram.saturating_sub(free).saturating_sub(g.ours_at_probe)
        });
        let mut stopped = vec![];
        let mut map = self.instances.lock().unwrap();
        loop {
            let used: u64 = map.values().map(|i| i.mem_bytes).sum();
            let too_many = map.len() >= self.cfg.max_loaded_models.max(1);
            let too_big = used + need > budget
                || others.is_some_and(|o| o + used + need + (256 << 20) > vram);
            if !too_many && !too_big {
                break;
            }
            let victim = map
                .values()
                .filter(|i| i.is_idle())
                .min_by_key(|i| *i.last_used.lock().unwrap())
                .map(|i| i.key.clone());
            match victim {
                Some(k) => {
                    let i = map.remove(&k).unwrap();
                    tracing::info!("evicting {} to make room for {}", k.name, incoming.name);
                    stopped.extend(i.stop());
                }
                None => {
                    tracing::warn!(
                        "all loaded models are busy; loading {} over budget",
                        incoming.name
                    );
                    break;
                }
            }
        }
        stopped
    }

    async fn spawn(
        &self,
        key: Key,
        manifest: Manifest,
        opts: &LoadOpts,
        plan: Option<crate::plan::Plan>,
        no_speculation: bool,
    ) -> Result<Instance> {
        // A missing path would otherwise reach the engine, and mlx-vlm/mlx-lm then
        // treat it as a Hugging Face repo id and fail with a confusing error.
        if let Some(f) = manifest
            .files
            .iter()
            .chain(manifest.mmproj.iter())
            .find(|f| !f.exists())
        {
            bail!(
                "{}'s files are missing: {} no longer exists (moved or deleted?). Remove the model and download or import it again",
                manifest.name,
                f.display()
            );
        }
        let port = free_port()?;
        let mut speculative: Option<String> = None;
        let mlx = manifest.is_mlx();
        let mut env: Vec<(String, String)> = vec![];
        let (bin, args, ctx, parallel, model_id, engine) = if mlx {
            if key.embedding {
                bail!(
                    "{} is an MLX model; Cranium runs MLX models for chat only",
                    manifest.name
                );
            }
            let runtime = if self.wants_vlm(&manifest, opts.images) {
                Some(crate::mlx::Runtime::Vlm)
            } else {
                crate::mlx::runtime_for(&self.cfg, manifest.details.architecture.as_deref())
            }
            .ok_or_else(|| {
                anyhow!(
                    "{}: neither mlx-lm nor mlx-vlm supports the {} architecture yet",
                    manifest.name,
                    manifest.details.architecture.as_deref().unwrap_or("unknown")
                )
            })?;
            let vlm = runtime == crate::mlx::Runtime::Vlm;
            let bin = if vlm {
                crate::mlx::vlm_server_bin(&self.cfg)
            } else {
                crate::mlx::server_bin(&self.cfg)
            }
            .ok_or_else(|| {
                anyhow!(
                    "{} is an MLX model and the MLX runtime isn't installed. Install it from Settings, or run `cranium setup mlx`",
                    manifest.name
                )
            })?;
            let dir = manifest.primary().display().to_string();
            let mut args: Vec<String> = vec![
                "--model".into(),
                dir.clone(),
                "--host".into(),
                "127.0.0.1".into(),
                "--port".into(),
                port.to_string(),
                // mlx-lm's default cap is 512 tokens; requests can still lower it.
                "--max-tokens".into(),
                "32768".into(),
                "--log-level".into(),
                "INFO".into(),
            ];
            let ls = &manifest.params.load;
            if let Some(n) = ls.mlx_max_tokens
                && let Some(i) = args.iter().position(|a| a == "--max-tokens")
            {
                args[i + 1] = n.to_string();
            }
            if let Some(b) = ls.mlx_kv_bits {
                args.extend(["--kv-bits".into(), b.to_string()]);
            }
            if let Some(p) = ls.mlx_prefill_step {
                args.extend(["--prefill-step-size".into(), p.to_string()]);
            }
            if crate::mlx::needs_remote_code(manifest.primary()) {
                if self.cfg.trust_remote_code {
                    tracing::info!("{} ships its own code; loading with --trust-remote-code", manifest.name);
                    args.push("--trust-remote-code".into());
                } else {
                    bail!(
                        "{} ships its own Python code (e.g. a custom tokenizer), and running model code is turned off in Settings",
                        manifest.name
                    );
                }
            }
            // mlx-vlm reads generation_config.json itself and has no sampling flags.
            if !vlm {
                args.extend(crate::mlx::sampling_args(manifest.primary()));
            }
            args.extend(manifest.params.extra_args.iter().cloned());
            // mlx-lm goes through Cranium's launcher, which pages KV caches to disk;
            // mlx-vlm through one that adds Python chat renderers (see the script).
            let bin = if vlm {
                match crate::mlx::vlm_launch(&bin) {
                    Some((python, script)) => {
                        args.insert(0, script.display().to_string());
                        python
                    }
                    None => bin,
                }
            } else {
                match crate::kvcache::launch(&self.cfg, &bin) {
                    Some(l) => {
                        args.insert(0, l.script.display().to_string());
                        env = l.env;
                        l.python
                    }
                    None => bin,
                }
            };
            let ctx = manifest.details.context_length.unwrap_or(0) as u32;
            (bin, args, ctx, 1, dir, if vlm { "mlx-vlm" } else { "mlx" })
        } else {
            let bin = self.cfg.llama_server_bin()?;
            let plan = plan.as_ref().expect("llama.cpp models always get a plan");
            let ctx = plan.ctx;
            let ls = &manifest.params.load;
            let parallel = if key.embedding {
                1
            } else {
                ls.parallel.unwrap_or(self.cfg.parallel).max(1)
            };
            let mut args: Vec<String> = vec![
                "-m".into(),
                manifest.primary().display().to_string(),
                "--host".into(),
                "127.0.0.1".into(),
                "--port".into(),
                port.to_string(),
                "--alias".into(),
                manifest.name.clone(),
                "-c".into(),
                ctx.to_string(),
                "-np".into(),
                parallel.to_string(),
                // One shared KV pool: a single request can use the whole window.
                "--kv-unified".into(),
                "-fa".into(),
                ls.flash_attn
                    .clone()
                    .unwrap_or_else(|| self.cfg.flash_attn.clone()),
                "--jinja".into(),
                "--no-webui".into(),
                "--metrics".into(),
            ];
            // 999 = automatic: let llama.cpp's --fit place layers by free VRAM.
            let ngl = ls.gpu_layers.unwrap_or(self.cfg.gpu_layers);
            if ngl != 999 {
                args.extend(["-ngl".into(), ngl.to_string()]);
            }
            let mut opt = |flag: &str, v: Option<String>| {
                if let Some(v) = v {
                    args.extend([flag.to_string(), v]);
                }
            };
            opt("-ctk", ls.cache_type_k.clone());
            opt("-ctv", ls.cache_type_v.clone());
            opt("-b", ls.batch_size.map(|v| v.to_string()));
            opt("-ub", ls.ubatch_size.map(|v| v.to_string()));
            opt("-t", ls.threads.map(|v| v.to_string()));
            opt("-tb", ls.threads_batch.map(|v| v.to_string()));
            opt(
                "-ncmoe",
                ls.n_cpu_moe.filter(|n| *n > 0).map(|v| v.to_string()),
            );
            opt("--load-mode", ls.load_mode.clone().filter(|m| m != "auto"));
            opt("--rope-scaling", ls.rope_scaling.clone());
            opt("--rope-freq-base", ls.rope_freq_base.map(|v| v.to_string()));
            opt(
                "--rope-freq-scale",
                ls.rope_freq_scale.map(|v| v.to_string()),
            );
            opt("--yarn-orig-ctx", ls.yarn_orig_ctx.map(|v| v.to_string()));
            if ls.swa_full == Some(true) {
                args.push("--swa-full".into());
            }
            let user_sets_cache = ls.cache_type_k.is_some()
                || ls.cache_type_v.is_some()
                || self
                    .cfg
                    .extra_args
                    .iter()
                    .chain(&manifest.params.extra_args)
                    .any(|a| {
                        matches!(
                            a.as_str(),
                            "-ctk" | "-ctv" | "--cache-type-k" | "--cache-type-v"
                        )
                    });
            if plan.cache_auto && plan.cache_type != "f16" && !user_sets_cache {
                args.extend([
                    "-ctk".into(),
                    plan.cache_type.clone(),
                    "-ctv".into(),
                    plan.cache_type.clone(),
                ]);
            }
            if !key.embedding {
                let user: Vec<&str> = self
                    .cfg
                    .extra_args
                    .iter()
                    .chain(&manifest.params.extra_args)
                    .map(String::as_str)
                    .collect();
                args.extend(crate::llamacpp::prompt_cache_args(
                    ls.cache_prompt.unwrap_or(self.cfg.cache_prompt),
                    ls.cache_reuse.unwrap_or(self.cfg.cache_reuse),
                    |flag| crate::llamacpp::has_flag(&bin, flag),
                    &user,
                ));
            }
            if key.embedding {
                args.push("--embedding".into());
            } else if let Some(mm) = &manifest.mmproj {
                args.push("--mmproj".into());
                args.push(mm.display().to_string());
            }
            let user_sets_spec = self
                .cfg
                .extra_args
                .iter()
                .chain(&manifest.params.extra_args)
                .any(|a| a == "--spec-type" || a == "-md" || a.starts_with("--spec-draft-model"));
            if !key.embedding
                && !no_speculation
                && !user_sets_spec
                && let Some((label, spec)) = self.speculation(&manifest, &bin)
            {
                args.extend(spec);
                speculative = Some(label);
            }
            args.extend(self.cfg.extra_args.iter().cloned());
            args.extend(manifest.params.extra_args.iter().cloned());
            (bin, args, ctx, parallel, manifest.name.clone(), "llama.cpp")
        };

        match &plan {
            Some(p) => tracing::info!(
                "loading {} with {engine}: {} on port {port}",
                manifest.name,
                p.reason
            ),
            None => tracing::info!(
                "loading {} with {engine} (ctx {ctx} × {parallel}) on port {port}",
                manifest.name
            ),
        }
        let mem_bytes = plan.as_ref().map_or(manifest.size, |p| p.total_bytes());
        tracing::debug!("{} {}", bin.display(), args.join(" "));

        let log_path = log_file(&manifest.name);
        let mut cmd = crate::process::tokio_command(&bin);
        cmd.args(&args)
            .envs(env)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true);

        let mut child = cmd
            .spawn()
            .with_context(|| format!("starting {}", bin.display()))?;
        let pid = child.id();
        let tracked = crate::process::track(pid);

        let logs = Arc::new(Mutex::new(VecDeque::with_capacity(LOG_LINES)));
        let broken = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let last_log = Arc::new(Mutex::new(Instant::now()));
        for pipe in [
            child
                .stdout
                .take()
                .map(|p| Box::new(p) as Box<dyn tokio::io::AsyncRead + Unpin + Send>),
            child
                .stderr
                .take()
                .map(|p| Box::new(p) as Box<dyn tokio::io::AsyncRead + Unpin + Send>),
        ]
        .into_iter()
        .flatten()
        {
            let logs = logs.clone();
            let log_path = log_path.clone();
            let broken = broken.clone();
            let last_log = last_log.clone();
            tokio::spawn(async move {
                use tokio::io::AsyncWriteExt;
                let mut file = tokio::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&log_path)
                    .await
                    .ok();
                let mut lines = BufReader::new(pipe).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    if let Some(f) = file.as_mut() {
                        let _ = f.write_all(format!("{line}\n").as_bytes()).await;
                    }
                    // Metal/CUDA out of memory, or a backend that can't recover.
                    if line.contains("ErrorOutOfMemory")
                        || line.contains("backend is in error state")
                        || line.contains("CUDA error: out of memory")
                    {
                        broken.store(true, Ordering::SeqCst);
                    }
                    *last_log.lock().unwrap() = Instant::now();
                    let mut l = logs.lock().unwrap();
                    if l.len() == LOG_LINES {
                        l.pop_front();
                    }
                    l.push_back(line);
                }
            });
        }

        let inst = Instance {
            key,
            model_id,
            engine,
            plan,
            mem_bytes,
            port,
            ctx,
            parallel,
            speculative,
            pid,
            child: Mutex::new(Some(child)),
            loaded_at: Instant::now(),
            last_used: Mutex::new(Instant::now()),
            keep_alive: Mutex::new(opts.keep_alive.unwrap_or_else(|| {
                match manifest.params.load.keep_alive_secs {
                    Some(s) => crate::config::parse_keep_alive_secs(s),
                    None => self.cfg.keep_alive(),
                }
            })),
            active: AtomicUsize::new(0),
            logs,
            broken,
            last_log,
            shared_min: std::sync::atomic::AtomicU64::new(u64::MAX),
            dedicated_max: Default::default(),
            spilled_at: Mutex::new(None),
            draining: Default::default(),
            thrash: Default::default(),
            spilled: Default::default(),
            manifest,
            _tracked: tracked,
        };

        let started = Instant::now();
        let health = format!("{}/health", inst.base_url());
        loop {
            if !inst.alive() {
                tokio::time::sleep(Duration::from_millis(100)).await; // let log readers drain
                bail!(
                    "{} exited while loading {}:\n{}",
                    match inst.engine {
                        "mlx" => "mlx-lm",
                        "mlx-vlm" => "mlx-vlm",
                        _ => "llama-server",
                    },
                    inst.manifest.name,
                    inst.recent_logs(15).join("\n")
                );
            }
            if let Ok(r) = self.http.get(&health).send().await
                && r.status().is_success()
            {
                if inst.engine != "mlx-vlm" {
                    break;
                }
                // mlx-vlm answers /health at once and loads the model in the
                // background; it reports readiness (or why loading failed) there.
                let h: serde_json::Value = r.json().await.unwrap_or_default();
                if h["model_ready"].as_bool() == Some(true) {
                    break;
                }
                if let Some(f) = h["preload_failures"].as_object()
                    && let Some(err) = f.values().find_map(|v| v["error"].as_str())
                {
                    inst.kill();
                    let first = err.lines().next().unwrap_or(err);
                    bail!("mlx-vlm exited while loading {}:\n{first}", inst.manifest.name);
                }
            }
            if started.elapsed() > LOAD_TIMEOUT {
                inst.kill();
                bail!("timed out loading {}", inst.manifest.name);
            }
            tokio::time::sleep(Duration::from_millis(150)).await;
        }
        if mlx {
            self.warm_up(&inst).await?;
        }
        tracing::info!(
            "{} ready in {:.1}s",
            inst.manifest.name,
            started.elapsed().as_secs_f32()
        );
        Ok(inst)
    }

    /// mlx-lm loads weights on the first request; do that now so loading
    /// errors surface here (with logs) and "loading" means loaded.
    async fn warm_up(&self, inst: &Instance) -> Result<()> {
        let client = reqwest::Client::builder().timeout(LOAD_TIMEOUT).build()?;
        let body = serde_json::json!({
            "model": inst.model_id,
            "messages": [{ "role": "user", "content": "hi" }],
            "max_tokens": 1,
            "stream": false,
        });
        let res = client
            .post(format!("{}/v1/chat/completions", inst.base_url()))
            .json(&body)
            .send()
            .await;
        let failed = match res {
            Ok(r) if r.status().is_success() => None,
            Ok(r) => Some(format!(
                "HTTP {}: {}",
                r.status(),
                r.text().await.unwrap_or_default()
            )),
            Err(e) => Some(e.to_string()),
        };
        if let Some(why) = failed {
            tokio::time::sleep(Duration::from_millis(150)).await;
            inst.kill();
            bail!(
                "{} exited while loading {} ({why}):\n{}",
                if inst.engine == "mlx-vlm" { "mlx-vlm" } else { "mlx-lm" },
                inst.manifest.name,
                inst.recent_logs(15).join("\n")
            );
        }
        Ok(())
    }

    /// Unload expired or crashed instances.
    fn reap(&self) {
        let now = Instant::now();
        let full = self.gpu.read().unwrap().full;
        let mut reloaded = false;
        let mut map = self.instances.lock().unwrap();
        map.retain(|k, i| {
            if !i.alive() {
                if i.broken.load(Ordering::SeqCst) {
                    let n = {
                        let mut o = self.oom.lock().unwrap();
                        let e = o.entry(k.name.clone()).or_insert(0);
                        *e += 1;
                        *e
                    };
                    tracing::warn!("{} ran out of GPU memory; restarting it with a smaller context next time (×{n})", k.name);
                } else {
                    tracing::warn!("{} exited unexpectedly:\n{}", k.name, i.recent_logs(10).join("\n"));
                }
                i.kill();
                return false;
            }
            let expired = i.is_idle() && i.expires_at().is_some_and(|t| t <= now);
            if expired {
                tracing::info!("unloading idle model {}", k.name);
                i.kill();
                return false;
            }
            // Spilled and still crawling (or silent) a minute later, mid-request:
            // it won't recover on its own, so restart it. Its requests fail;
            // retries go to a fresh process planned around what's free now.
            let spilled = i.spilled.load(Ordering::SeqCst);
            let stuck = i.last_log.lock().unwrap().elapsed() >= STALL
                || i.spilled_at.lock().unwrap().is_some_and(|t| t.elapsed() >= STALL);
            if spilled && !i.is_idle() && stuck {
                tracing::warn!(
                    "{} is stuck: other programs took GPU memory it needs and it's crawling. Restarting it",
                    k.name
                );
                i.kill();
                reloaded = true;
                return false;
            }
            // VRAM filled up under it: reload (re-planned) on its next request
            // rather than keep running out of system RAM.
            if (full || spilled)
                && i.engine == "llama.cpp"
                && i.is_idle()
                && i.last_used.lock().unwrap().elapsed() >= Duration::from_secs(2)
                && i.loaded_at.elapsed() >= Duration::from_secs(30)
            {
                tracing::warn!(
                    "GPU memory is full; unloading idle {} so it reloads with a context that fits",
                    k.name
                );
                i.kill();
                reloaded = true;
                return false;
            }
            true
        });
        if reloaded {
            // Measure again before anything is planned against the old reading.
            self.gpu.write().unwrap().full = false;
            self.reprobe.store(true, Ordering::SeqCst);
        }
    }

    /// Unload a model now (all modes). Returns whether anything was running.
    pub fn unload(&self, name: &str) -> bool {
        let resolved = self
            .store
            .resolve(name)
            .map(|m| m.name)
            .unwrap_or_else(|_| name.to_string());
        let mut map = self.instances.lock().unwrap();
        let keys: Vec<Key> = map.keys().filter(|k| k.name == resolved).cloned().collect();
        for k in &keys {
            if let Some(i) = map.remove(k) {
                i.kill();
            }
        }
        !keys.is_empty()
    }

    /// Unload idle models running on `engine` (busy ones finish first and are
    /// replaced on their next load). Returns how many were unloaded.
    pub fn unload_idle_engine(&self, engine: &str) -> usize {
        let mut map = self.instances.lock().unwrap();
        let keys: Vec<Key> = map
            .iter()
            .filter(|(_, i)| i.engine == engine && i.is_idle())
            .map(|(k, _)| k.clone())
            .collect();
        for k in &keys {
            if let Some(i) = map.remove(k) {
                i.kill();
            }
        }
        keys.len()
    }

    pub fn shutdown(&self) {
        for (_, i) in self.instances.lock().unwrap().drain() {
            i.kill();
        }
    }

    /// Base URLs of the loaded mlx-lm models (their prompt caches can be cleared).
    pub fn mlx_urls(&self) -> Vec<(String, String)> {
        self.instances
            .lock()
            .unwrap()
            .values()
            .filter(|i| i.engine == "mlx")
            .map(|i| (i.manifest.name.clone(), i.base_url()))
            .collect()
    }

    pub fn running(&self) -> Vec<RunningModel> {
        let now = Instant::now();
        let full = self.gpu.read().unwrap().full;
        let map = self.instances.lock().unwrap();
        let mut v: Vec<_> = map
            .values()
            .map(|i| RunningModel {
                vram_full: (full || i.spilled.load(Ordering::SeqCst)) && i.engine == "llama.cpp",
                name: i.manifest.name.clone(),
                state: "ready",
                speculative: i.speculative.clone(),
                engine: i.engine,
                model: i.manifest.name.clone(),
                size: i.mem_bytes,
                weights_bytes: i.manifest.size,
                kv_bytes: i.plan.as_ref().map_or(0, |p| p.kv_bytes),
                cache_type: i.plan.as_ref().map(|p| p.cache_type.clone()),
                ctx_auto: i.plan.as_ref().is_some_and(|p| p.auto),
                ctx_reason: i.plan.as_ref().map(|p| p.reason.clone()),
                digest: i.manifest.digest.clone(),
                context_length: i.ctx,
                parallel: i.parallel,
                embedding: i.key.embedding,
                pid: i.pid,
                port: i.port,
                active_requests: i.active.load(Ordering::SeqCst),
                uptime_secs: i.loaded_at.elapsed().as_secs(),
                expires_in_secs: if i.is_idle() {
                    i.expires_at()
                        .map(|t| t.saturating_duration_since(now).as_secs() as i64)
                } else {
                    (*i.keep_alive.lock().unwrap()).map(|d| d.as_secs() as i64)
                },
                details: i.manifest.details.clone(),
            })
            .collect();
        for (name, (since, bytes)) in self.loading.lock().unwrap().iter() {
            if v.iter().any(|r| &r.name == name) {
                continue;
            }
            v.push(RunningModel {
                vram_full: false,
                name: name.clone(),
                state: "loading",
                speculative: None,
                engine: "",
                model: name.clone(),
                size: *bytes,
                weights_bytes: 0,
                kv_bytes: 0,
                cache_type: None,
                ctx_auto: false,
                ctx_reason: None,
                digest: String::new(),
                context_length: 0,
                parallel: 0,
                embedding: false,
                pid: None,
                port: 0,
                active_requests: 0,
                uptime_secs: since.elapsed().as_secs(),
                expires_in_secs: None,
                details: Default::default(),
            });
        }
        v.sort_by(|a, b| a.name.cmp(&b.name));
        v
    }

    pub fn logs(&self, name: &str, n: usize) -> Result<Vec<String>> {
        let resolved = self.store.resolve(name)?.name;
        let map = self.instances.lock().unwrap();
        if let Some(i) = map.values().find(|i| i.manifest.name == resolved) {
            return Ok(i.recent_logs(n));
        }
        let p = log_file(&resolved);
        let s = std::fs::read_to_string(&p).map_err(|_| anyhow!("no logs for {resolved}"))?;
        let lines: Vec<String> = s.lines().map(str::to_string).collect();
        Ok(lines[lines.len().saturating_sub(n)..].to_vec())
    }
}

/// The micro-batch a llama.cpp model will run with: its setting, else `-ub`
/// in extra arguments (the model's win over the config's); 0 = default.
fn ubatch_size(m: &Manifest, cfg_args: &[String]) -> u32 {
    m.params.load.ubatch_size.unwrap_or_else(|| {
        let mut ub = 0;
        for args in [cfg_args, &m.params.extra_args[..]] {
            for w in args.windows(2) {
                if matches!(w[0].as_str(), "-ub" | "--ubatch-size") {
                    ub = w[1].parse().unwrap_or(ub);
                }
            }
        }
        ub
    })
}

fn log_file(name: &str) -> PathBuf {
    let dir = crate::config::home().join("logs");
    let _ = std::fs::create_dir_all(&dir);
    dir.join(format!("{}.log", name.replace(['/', ':'], "_")))
}

fn free_port() -> Result<u16> {
    let l = std::net::TcpListener::bind("127.0.0.1:0")?;
    Ok(l.local_addr()?.port())
}

/// Memory that could be used right now without swapping: free plus
/// reclaimable (inactive/purgeable file cache). None where we can't tell.
pub fn available_memory() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        let out = crate::process::command("vm_stat").output().ok()?;
        let text = String::from_utf8_lossy(&out.stdout);
        let page: u64 = text
            .split("page size of ")
            .nth(1)?
            .split_whitespace()
            .next()?
            .parse()
            .ok()?;
        let pages = |key: &str| -> u64 {
            text.lines()
                .find(|l| l.starts_with(key))
                .and_then(|l| l.split(':').nth(1))
                .and_then(|v| v.trim().trim_end_matches('.').parse().ok())
                .unwrap_or(0)
        };
        Some(
            (pages("Pages free")
                + pages("Pages inactive")
                + pages("Pages speculative")
                + pages("Pages purgeable"))
                * page,
        )
    }
    #[cfg(target_os = "linux")]
    {
        let s = std::fs::read_to_string("/proc/meminfo").ok()?;
        let kb: u64 = s
            .lines()
            .find(|l| l.starts_with("MemAvailable:"))?
            .split_whitespace()
            .nth(1)?
            .parse()
            .ok()?;
        Some(kb * 1024)
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        None
    }
}

fn system_memory() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        let out = crate::process::command("sysctl")
            .args(["-n", "hw.memsize"])
            .output()
            .ok()?;
        String::from_utf8_lossy(&out.stdout).trim().parse().ok()
    }
    #[cfg(target_os = "linux")]
    {
        let s = std::fs::read_to_string("/proc/meminfo").ok()?;
        let kb: u64 = s
            .lines()
            .find(|l| l.starts_with("MemTotal:"))?
            .split_whitespace()
            .nth(1)?
            .parse()
            .ok()?;
        Some(kb * 1024)
    }
    #[cfg(windows)]
    {
        let out = crate::process::command("powershell")
            .args([
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory",
            ])
            .output()
            .ok()?;
        String::from_utf8_lossy(&out.stdout).trim().parse().ok()
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
    {
        None
    }
}
