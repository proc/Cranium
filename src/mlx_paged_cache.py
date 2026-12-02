"""Cranium's launcher for `mlx_lm.server`: adds a paged, SSD-backed KV cache.

mlx-lm keeps the KV caches of recent prompts in RAM (its `LRUPromptCache`),
so they are lost when the model unloads, Cranium restarts, or more than a few
conversations are in play. This wraps that cache with a cold tier on disk:

* A KV cache is cut into fixed-size pages of `BLOCK` tokens. A page is named
  by a hash of its tokens chained onto its parent's hash, so a page's name
  identifies the whole prefix up to and including it. Conversations that share
  a prefix (system prompt, tools, earlier turns) share those pages; a
  conversation that diverges only writes the pages after the fork.
* After every request the pages that aren't on disk yet are written in the
  background (safetensors, one file per page).
* When a prompt arrives and RAM holds less of it than the disk does, the
  longest chain of pages is read back and the model only processes the rest.
* Hybrid models also have layers whose cache isn't one row per token
  (recurrent state, sliding windows). Their state only exists at the points
  where mlx-lm caches a prompt, so each of those points gets a small
  checkpoint file ("tail") hanging off its last full page: the other layers'
  state plus the KV rows past that page. Such a model resumes from the longest
  checkpoint that matches; a pure-KV model resumes from any page boundary.
* The folder is shared by all models and kept under a byte limit, dropping the
  least recently used pages first.

It also lets Cranium empty the in-RAM prompt cache: `DELETE /cranium/prompt-cache`
on the server's port (`GET` reports what it holds).

Run as `python mlx_paged_cache.py <mlx_lm.server arguments>`. Configured by
environment: CRANIUM_KV_DIR (paging is off without it), CRANIUM_KV_MAX_BYTES,
CRANIUM_KV_BLOCK. If
anything about mlx-lm's internals doesn't match, the stock server runs.
"""

import array
import hashlib
import json
import logging
import os
import queue
import sys
import threading
import time

FORMAT = 1
BLOCK = int(os.environ.get("CRANIUM_KV_BLOCK", "256"))
# Pages waiting to be written hold a copy of their data; past this the
# generation thread waits for the writer instead of piling up memory.
MAX_PENDING_BYTES = 1 << 30
# A checkpoint stores non-KV layer state whole; skip models where that's huge
# (e.g. a quantized cache, which holds the entire sequence).
MAX_STATE_BYTES = 256 << 20
# mlx-lm's longest "thinking tail" segment, in tokens.
THINK_TAIL = 12
SUFFIX = ".safetensors"

log = logging.getLogger("cranium.kv")


def model_fingerprint(model_key):
    """Identifies the weights behind `model_key` (model, adapter, draft paths)."""
    h = hashlib.blake2b(digest_size=16)
    h.update(f"cranium-kv-{FORMAT}-{BLOCK}".encode())
    for path in model_key if isinstance(model_key, (tuple, list)) else (model_key,):
        h.update(b"\0")
        if path is None:
            continue
        path = str(path)
        if os.path.isdir(path):
            h.update(os.path.realpath(path).encode())
            for name in sorted(os.listdir(path)):
                if name.endswith((".safetensors", ".npz")) or name == "config.json":
                    st = os.stat(os.path.join(path, name))
                    h.update(f"|{name}:{st.st_size}:{st.st_mtime_ns}".encode())
        else:
            h.update(path.encode())
    return h.hexdigest()


def _block_bytes(block):
    try:
        return array.array("q", block).tobytes()
    except (TypeError, OverflowError):
        # Image prompts carry image ids in place of tokens.
        return repr(list(block)).encode()


def tail_name(parent, tail_tokens, kind):
    """File name (without suffix) of the checkpoint `tail_tokens` past page `parent`.
    `kind` is what the prompt ended with there: s(ystem), u(ser) or a(ssistant)."""
    h = hashlib.blake2b(
        bytes.fromhex(parent) + b"|tail|" + _block_bytes(tail_tokens), digest_size=8
    ).hexdigest()
    return f"{parent}-{len(tail_tokens)}-{kind}{h}.tail"


def tail_kind(name):
    return name.rsplit("-", 1)[1][0]


def chain_hashes(root, tokens, n_blocks):
    """Names of the first `n_blocks` pages of `tokens`."""
    out = []
    h = bytes.fromhex(root)
    for i in range(n_blocks):
        h = hashlib.blake2b(
            h + _block_bytes(tokens[i * BLOCK : (i + 1) * BLOCK]), digest_size=20
        ).digest()
        out.append(h.hex())
    return out


class PageStore:
    """The files on disk, under `<dir>/<model fingerprint>/<hh>/`:
    pages `<hash>.safetensors` and checkpoints `<parent>-<len>-<hash>.tail.safetensors`."""

    def __init__(self, directory, max_bytes):
        self.dir = directory
        self.max_bytes = max_bytes
        self.lock = threading.Lock()
        self.known = set()  # names on disk (pages and tails)
        self.tails = {}  # parent page hash -> {(tail length, name)}
        self.pending = set()  # queued for writing
        self.pending_bytes = 0
        self.total = 0  # bytes on disk, all models (refreshed on eviction)
        self._layouts = {}
        self._drained = threading.Condition(self.lock)
        self._q = queue.Queue()
        os.makedirs(directory, exist_ok=True)
        self._scan()
        threading.Thread(target=self._writer, name="cranium-kv-writer", daemon=True).start()

    def path(self, fp, name):
        return os.path.join(self.dir, fp, name[:2], name + SUFFIX)

    def _files(self):
        """(mtime, size, path, name) of every file; also removes stale temp files."""
        for root, _, names in os.walk(self.dir):
            for name in names:
                if not name.endswith(SUFFIX):
                    continue
                p = os.path.join(root, name)
                try:
                    st = os.stat(p)
                except OSError:
                    continue
                if ".tmp." in name:
                    if time.time() - st.st_mtime > 3600:
                        _unlink(p)
                    continue
                yield st.st_mtime, st.st_size, p, name[: -len(SUFFIX)]

    def _add(self, name):
        self.known.add(name)
        self._index(name)

    def _index(self, name):
        if name.endswith(".tail"):
            try:
                parent, length, _ = name[: -len(".tail")].split("-")
                self.tails.setdefault(parent, set()).add((int(length), name))
            except ValueError:
                pass

    def _drop(self, name):
        self.known.discard(name)
        if name.endswith(".tail"):
            parent = name.split("-", 1)[0]
            group = self.tails.get(parent)
            if group:
                group = {t for t in group if t[1] != name}
                if group:
                    self.tails[parent] = group
                else:
                    del self.tails[parent]

    def _scan(self):
        files = list(self._files())
        with self.lock:
            self.known, self.tails = set(), {}
            for f in files:
                self._add(f[3])
            self.total = sum(f[1] for f in files)
        return files

    # ----- per-model note: which model, and how its cache is laid out -----

    def layout(self, fp):
        """"kv" (every layer pages), "mixed" (needs checkpoints), or None (nothing saved)."""
        if fp not in self._layouts:
            try:
                with open(os.path.join(self.dir, fp, "model.json")) as f:
                    self._layouts[fp] = json.load(f).get("layout")
            except (OSError, ValueError):
                return None
        return self._layouts[fp]

    def set_layout(self, fp, model_key, layout):
        if self._layouts.get(fp) == layout:
            return
        d = os.path.join(self.dir, fp)
        os.makedirs(d, exist_ok=True)
        tmp = os.path.join(d, f"model.json.{os.getpid()}")
        with open(tmp, "w") as f:
            json.dump({"model": list(model_key), "block": BLOCK, "layout": layout}, f)
        os.replace(tmp, os.path.join(d, "model.json"))
        self._layouts[fp] = layout

    # ----- writing -----

    def want(self, name):
        """Claim `name` for writing; False if it's on disk or already queued."""
        with self.lock:
            if name in self.known or name in self.pending:
                return False
            self.pending.add(name)
            self._index(name)  # so a newer checkpoint can supersede a queued one
            return True

    def put(self, fp, name, save, nbytes, supersedes=()):
        """Queue a file; `save(path)` writes it (its data is already evaluated).
        Once it's on disk the files in `supersedes` are removed."""
        with self.lock:
            while self.pending_bytes > MAX_PENDING_BYTES:
                self._drained.wait(timeout=1.0)
            self.pending_bytes += nbytes
        self._q.put(("write", fp, name, save, nbytes, supersedes))

    def lineage(self, fp, tokens, hashes, limit, queued=False):
        """Checkpoints that are a prefix of `tokens` (whose first pages are
        `hashes`), ending at or before `limit`: [(position, name)]. Those still
        queued for writing count only with `queued`. Hold the lock."""
        out = []
        for m in range(len(hashes) + 1):
            parent = hashes[m - 1] if m else fp
            for length, name in self.tails.get(parent, ()):
                end = m * BLOCK + length
                if not queued and name not in self.known:
                    continue
                if end <= limit and (
                    tail_name(parent, tokens[m * BLOCK : end], tail_kind(name)) == name
                ):
                    out.append((end, name))
        return out

    def touch(self, fp, names):
        self._q.put(("touch", fp, names))

    def flush(self):
        self._q.join()

    def _writer(self):
        while True:
            job = self._q.get()
            try:
                if job[0] == "touch":
                    _, fp, names = job
                    for name in names:
                        try:
                            os.utime(self.path(fp, name))
                        except OSError:
                            pass
                    continue
                _, fp, name, save, nbytes, supersedes = job
                size = 0
                try:
                    final = self.path(fp, name)
                    os.makedirs(os.path.dirname(final), exist_ok=True)
                    tmp = f"{final[: -len(SUFFIX)]}.{os.getpid()}.tmp{SUFFIX}"
                    save(tmp)
                    size = os.path.getsize(tmp)
                    os.replace(tmp, final)
                except Exception as e:
                    log.warning("kv-ssd: couldn't write %s: %s", name, e)
                    size = 0
                finally:
                    del save, job
                    with self.lock:
                        self.pending.discard(name)
                        self.pending_bytes -= nbytes
                        if size:
                            self._add(name)
                            self.total += size
                        else:
                            self._drop(name)
                        over = self.total > self.max_bytes
                        self._drained.notify_all()
                if size:
                    for old in supersedes:
                        self.forget(fp, old)
                if over:
                    self._evict()
            except Exception as e:  # never let the writer die
                log.warning("kv-ssd: writer error: %s", e)
            finally:
                self._q.task_done()

    def _evict(self):
        """Drop least recently used files until under the limit (with some slack)."""
        files = sorted(self._scan())
        total = sum(f[1] for f in files)
        target = int(self.max_bytes * 0.9)
        dropped = 0
        for _, size, p, name in files:
            if total <= target:
                break
            _unlink(p)
            total -= size
            dropped += 1
            with self.lock:
                self._drop(name)
        with self.lock:
            self.total = total
        if dropped:
            log.info("kv-ssd: evicted %d files (%.1f GB on disk)", dropped, total / 1e9)

    def forget(self, fp, name):
        """Remove a file: missing, damaged, or superseded."""
        path = self.path(fp, name)
        try:
            size = os.path.getsize(path)
        except OSError:
            size = 0
        with self.lock:
            self._drop(name)
            self.total = max(0, self.total - size)
        _unlink(path)


def _unlink(p):
    try:
        os.unlink(p)
    except OSError:
        pass


def make_paged_cache(base, store):
    """A subclass of mlx-lm's `LRUPromptCache` backed by `store`."""
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_map
    from mlx_lm.models.cache import KVCache, load_prompt_cache, save_prompt_cache

    def arrays_of(tree):
        return [a for _, a in tree_flatten(tree) if isinstance(a, mx.array)]

    class PagedPromptCache(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._fps = {}
            self._unpageable = set()
            # Which kind of checkpoint later prompts actually resume from
            # ("u": before the reply, "a": after it), learnt per model.
            self._inserted = {}  # model -> {position: kind} of recent inserts
            self._resumed = {}  # model -> {kind: count}

        def _fp(self, model_key):
            fp = self._fps.get(model_key)
            if fp is None:
                fp = self._fps[model_key] = model_fingerprint(model_key)
            return fp

        # ----- cold tier → RAM -----

        def fetch_nearest_cache(self, model, tokens):
            cache, rest = super().fetch_nearest_cache(model, tokens)
            have = len(tokens) - len(rest)
            try:
                paged = self._restore(model, tokens, have)
            except Exception as e:
                log.warning("kv-ssd: restore failed, processing the prompt instead: %s", e)
                paged = None
            if paged is not None:
                restored, position, kind = paged
                self._count(model, kind)
                return restored, tokens[position:]
            self._count(model, self._inserted.get(model, {}).get(have))
            return cache, rest

        def _count(self, model, kind):
            kind = "u" if kind == "t" else kind
            if kind in ("u", "a"):
                seen = self._resumed.setdefault(model, {"u": 0, "a": 0})
                seen[kind] += 1

        def _worth_saving(self, model, kind):
            """Skip the kind of checkpoint this model's prompts never come back to
            (e.g. after the reply, when the chat template rewrites past replies)."""
            if kind == "s":
                return True
            if kind == "t":
                return False
            seen = self._resumed.get(model, {"u": 0, "a": 0})
            return not (seen[kind] == 0 and seen["a" if kind == "u" else "u"] >= 3)

        def _restore(self, model, tokens, have):
            """(cache, position, kind) for the longest prefix on disk, if longer than `have`."""
            # Always leave at least one token for the model to process.
            limit = len(tokens) - 1
            if limit <= have or model in self._unpageable:
                return None
            fp = self._fp(model)
            layout = store.layout(fp)
            if layout is None:
                return None
            hashes = chain_hashes(fp, tokens, limit // BLOCK)
            tail = None
            with store.lock:
                n = 0
                while n < len(hashes) and hashes[n] in store.known:
                    n += 1
                if layout != "kv":
                    # The longest checkpoint whose tokens match this prompt.
                    matches = store.lineage(fp, tokens, hashes[:n], limit)
                    if not matches:
                        return None
                    position, name = max(matches)
                    n = position // BLOCK
                    tail = (position - n * BLOCK, name)
            position = n * BLOCK + (tail[0] if tail else 0)
            if position <= have:
                return None
            started = time.time()

            out = None
            if tail is not None:
                try:
                    out = load_prompt_cache(store.path(fp, tail[1]))
                except Exception as e:
                    log.info("kv-ssd: checkpoint unreadable (%s)", e)
                    store.forget(fp, tail[1])
                    return None
                kv_layers = [l for l, c in enumerate(out) if type(c) is KVCache]
            keys, values = {}, {}
            for i in range(n):
                try:
                    page = mx.load(store.path(fp, hashes[i]))
                    if tail is None and i == 0:
                        kv_layers = sorted({int(k.split(".")[0]) for k in page})
                    if page[f"{kv_layers[0]}.k"].shape[2] != BLOCK:
                        raise ValueError("unexpected page layout")
                    for l in kv_layers:
                        keys.setdefault(l, []).append(page[f"{l}.k"])
                        values.setdefault(l, []).append(page[f"{l}.v"])
                except Exception as e:
                    # Evicted by another model's process, or damaged.
                    log.info("kv-ssd: page %d unreadable (%s)", i, e)
                    store.forget(fp, hashes[i])
                    if tail is not None:
                        return None  # the checkpoint needs every page before it
                    n, position = i, i * BLOCK
                    break
            if position <= have:
                return None

            if tail is None:
                out = [KVCache() for _ in kv_layers]
                kv_out = dict(zip(kv_layers, out))
            else:
                kv_out = {l: out[l] for l in kv_layers}
            for l, c in kv_out.items():
                ks, vs = keys.get(l, [])[:n], values.get(l, [])[:n]
                if c.keys is not None:  # the checkpoint's rows past the last page
                    ks.append(c.keys[..., : c.offset, :])
                    vs.append(c.values[..., : c.offset, :])
                c.keys = mx.concatenate(ks, axis=2)
                c.values = mx.concatenate(vs, axis=2)
                c.offset = position
            mx.eval(arrays_of([c.state for c in out]))
            store.touch(fp, hashes[:n] + ([tail[1]] if tail else []))
            log.info(
                "kv-ssd: restored %d of %d prompt tokens from disk (%d pages%s, %.2fs; RAM had %d)",
                position,
                len(tokens),
                n,
                " + checkpoint" if tail else "",
                time.time() - started,
                have,
            )
            return out, position, tail_kind(tail[1]) if tail else None

        # ----- RAM → cold tier -----

        def insert_cache(self, model, tokens, prompt_cache, **kwargs):
            super().insert_cache(model, tokens, prompt_cache, **kwargs)
            kind = str(kwargs.get("cache_type", "assistant"))[:1]
            recent = self._inserted.setdefault(model, {})
            # mlx-lm also caches the few tokens that open the reply's thinking
            # block, right after the user's turn. The "u" checkpoint just
            # before it serves the same prompts, so that one stays in RAM only.
            if kind == "a" and any(
                recent.get(len(tokens) - back) == "u" for back in range(1, THINK_TAIL + 1)
            ):
                kind = "t"
            recent[len(tokens)] = kind
            while len(recent) > 32:
                recent.pop(next(iter(recent)))
            try:
                self._persist(model, tokens, prompt_cache, kind)
            except Exception as e:
                log.warning("kv-ssd: couldn't save this prompt's cache: %s", e)

        def _skip(self, model, why):
            self._unpageable.add(model)
            log.info("kv-ssd: %s; keeping this model's cache in RAM only", why)

        def _persist(self, model, tokens, cache, kind="a"):
            if model in self._unpageable or not cache:
                return
            kv_layers = [l for l, c in enumerate(cache) if type(c) is KVCache]
            other = [l for l, c in enumerate(cache) if type(c) is not KVCache]
            if not kv_layers:
                kinds = ", ".join(sorted({type(c).__name__ for c in cache}))
                return self._skip(model, f"no per-token KV layers to page ({kinds})")
            if other and sum(cache[l].nbytes for l in other) > MAX_STATE_BYTES:
                return self._skip(model, "the non-KV layer state is too large to checkpoint")
            if any(cache[l].keys is None or cache[l].keys.shape[0] != 1 for l in kv_layers):
                return
            # One cache row per token; the last sampled token may not be in yet.
            position = cache[kv_layers[0]].offset
            if (
                any(cache[l].offset != position for l in kv_layers)
                or not 0 <= len(tokens) - position <= 1
            ):
                return
            fp = self._fp(model)
            store.set_layout(fp, model, "mixed" if other else "kv")
            n = position // BLOCK
            hashes = chain_hashes(fp, tokens, n)
            saved, nbytes_total = 0, 0
            for i, h in enumerate(hashes):
                if not store.want(h):
                    continue
                lo, hi = i * BLOCK, (i + 1) * BLOCK
                arrays = {}
                for l in kv_layers:
                    arrays[f"{l}.k"] = cache[l].keys[..., lo:hi, :]
                    arrays[f"{l}.v"] = cache[l].values[..., lo:hi, :]
                # Materialise here: the writer thread must not run MLX graphs.
                mx.eval(arrays)
                nbytes = sum(a.nbytes for a in arrays.values())
                meta = {
                    "format": str(FORMAT),
                    "index": str(i),
                    "parent": hashes[i - 1] if i else fp,
                }
                store.put(
                    fp,
                    h,
                    lambda path, arrays=arrays, meta=meta: mx.save_safetensors(path, arrays, meta),
                    nbytes,
                )
                saved += 1
                nbytes_total += nbytes
            used = list(hashes)

            checkpoint = False
            if other and self._worth_saving(model, kind):
                parent = hashes[-1] if n else fp
                name = tail_name(parent, tokens[n * BLOCK : position], kind)
                used.append(name)
                # A conversation keeps one checkpoint of each kind: this one
                # replaces the earlier ones it extends (except system prompts,
                # which other conversations start from).
                with store.lock:
                    older = [
                        old
                        for end, old in store.lineage(
                            fp, tokens, hashes, position - 1, queued=True
                        )
                        if kind != "s" and tail_kind(old) == kind
                    ]
                if store.want(name):
                    frozen = []
                    for l, c in enumerate(cache):
                        if type(c) is KVCache:
                            k = KVCache()
                            if position > n * BLOCK:
                                k.keys = c.keys[..., n * BLOCK : position, :]
                                k.values = c.values[..., n * BLOCK : position, :]
                                k.offset = position - n * BLOCK
                            frozen.append(k)
                        else:
                            # Same arrays in fresh containers, so later updates
                            # to the live cache can't reach the copy being written.
                            frozen.append(type(c).from_state(tree_map(lambda x: x, c.state)))
                    arrays = arrays_of([c.state for c in frozen])
                    mx.eval(arrays)
                    nbytes = sum(a.nbytes for a in arrays)
                    meta = {"format": str(FORMAT), "position": str(position)}
                    store.put(
                        fp,
                        name,
                        lambda path, frozen=frozen, meta=meta: save_prompt_cache(path, frozen, meta),
                        nbytes,
                        supersedes=older,
                    )
                    checkpoint = True
                    nbytes_total += nbytes
            store.touch(fp, used)
            if saved or checkpoint:
                log.info(
                    "kv-ssd: saving %d new pages%s (%.0f MB) for %d tokens",
                    saved,
                    f" + checkpoint ({kind})" if checkpoint else "",
                    nbytes_total / 1e6,
                    position,
                )

    return PagedPromptCache


class _Clearable:
    """Every prompt cache the server makes, so an HTTP request can empty them.

    mlx-lm only touches its cache from the generation thread; the lock lets the
    HTTP thread clear it between those calls. Fetches return copies, so a
    request that's generating keeps its own cache."""

    instances = []


def make_clearable_cache(base):
    import threading as _t

    class ClearablePromptCache(base):
        def __init__(self, *args, **kwargs):
            self._cranium_lock = _t.RLock()
            super().__init__(*args, **kwargs)
            _Clearable.instances.append(self)

        def fetch_nearest_cache(self, *args, **kwargs):
            with self._cranium_lock:
                return super().fetch_nearest_cache(*args, **kwargs)

        def insert_cache(self, *args, **kwargs):
            with self._cranium_lock:
                return super().insert_cache(*args, **kwargs)

        def trim_to(self, *args, **kwargs):
            with self._cranium_lock:
                return super().trim_to(*args, **kwargs)

        def clear(self):
            """Drop every cached prompt; returns (sequences, bytes) freed."""
            with self._cranium_lock:
                n, nbytes = len(self), self.nbytes
                super().trim_to(n_sequences=0, n_bytes=0)
                return n, nbytes

    return ClearablePromptCache


def prompt_cache_stats():
    caches = list(_Clearable.instances)
    return {
        "sequences": sum(len(c) for c in caches),
        "bytes": sum(c.nbytes for c in caches),
    }


def clear_prompt_caches():
    n = nbytes = 0
    for c in list(_Clearable.instances):
        a, b = c.clear()
        n += a
        nbytes += b
    try:
        import mlx.core as mx

        mx.clear_cache()  # hand the freed buffers back to the system
    except Exception:
        pass
    log.info("prompt cache cleared: %d prompts, %.0f MB", n, nbytes / 1e6)
    return {"sequences": n, "bytes": nbytes}


CONTROL_PATH = "/cranium/prompt-cache"


def install_control(server):
    """`GET /cranium/prompt-cache`: what the RAM cache holds. `DELETE`: empty it."""
    handler = server.APIHandler

    def reply(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    orig_get = handler.do_GET

    def do_GET(self):
        if self.path == CONTROL_PATH:
            return reply(self, 200, prompt_cache_stats())
        return orig_get(self)

    def do_DELETE(self):
        if self.path == CONTROL_PATH:
            try:
                return reply(self, 200, clear_prompt_caches())
            except Exception as e:
                return reply(self, 500, {"error": str(e)})
        return reply(self, 404, {"error": "not found"})

    handler.do_GET = do_GET
    handler.do_DELETE = do_DELETE


def install():
    """Make mlx-lm's prompt cache clearable over HTTP and, when CRANIUM_KV_DIR is
    set, page it to disk. Each part falls back to stock mlx-lm if it can't hook in."""
    try:
        import mlx_lm.server as server
    except Exception as e:
        print(f"kv-ssd: disabled ({e})", file=sys.stderr, flush=True)
        return False

    base = server.LRUPromptCache
    for attr in ("fetch_nearest_cache", "insert_cache", "trim_to"):
        if not callable(getattr(base, attr, None)):
            print(f"kv-ssd: disabled (LRUPromptCache.{attr} is missing)", file=sys.stderr, flush=True)
            return False

    paged = False
    directory = os.environ.get("CRANIUM_KV_DIR")
    if directory:
        try:
            max_bytes = int(os.environ.get("CRANIUM_KV_MAX_BYTES", str(16 << 30)))
            store = PageStore(directory, max_bytes)
            base = make_paged_cache(base, store)
            paged = True
            print(
                f"kv-ssd: paged KV cache at {directory} "
                f"({store.total / 1e9:.1f} of {max_bytes / 1e9:.1f} GB used, {BLOCK}-token pages)",
                file=sys.stderr,
                flush=True,
            )
        except Exception as e:
            print(f"kv-ssd: disabled ({e}); using mlx-lm's in-memory cache", file=sys.stderr, flush=True)

    try:
        server.LRUPromptCache = make_clearable_cache(base)
        install_control(server)
    except Exception as e:
        print(f"prompt cache control unavailable ({e})", file=sys.stderr, flush=True)
        server.LRUPromptCache = base
    return paged


if __name__ == "__main__":
    install()
    from mlx_lm.server import main

    sys.argv[0] = "mlx_lm.server"
    main()
