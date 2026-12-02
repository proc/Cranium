"""Tests for src/mlx_paged_cache.py against a tiny randomly initialised model.

Needs mlx-lm, so it runs on Cranium's MLX runtime (Apple Silicon):

    ~/.cranium/mlx/bin/python tests/mlx_paged_cache_test.py
"""
import os, sys, shutil, tempfile, random, logging, copy
logging.basicConfig(level=logging.INFO, format="%(message)s")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import mlx.core as mx
import mlx_paged_cache as P
from mlx_lm.models import llama
from mlx_lm.models.cache import LRUPromptCache, make_prompt_cache, RotatingKVCache

d = tempfile.mkdtemp(prefix="kvtest-")
args = llama.ModelArgs(model_type="llama", hidden_size=64, num_hidden_layers=3, intermediate_size=128,
                       num_attention_heads=4, num_key_value_heads=2, rms_norm_eps=1e-5, vocab_size=500)
model = llama.Model(args); mx.eval(model.parameters())
KEY = ("tiny-model", None, None)

def run(tokens, cache):
    return model(mx.array([tokens]), cache=cache)

def new_cache(max_bytes=1<<30):
    store = P.PageStore(d, max_bytes)
    return P.make_paged_cache(LRUPromptCache, store)(10), store

random.seed(0)
convo = [random.randrange(500) for _ in range(1000)]

# 1. process a prompt, insert, flush to disk
pc, store = new_cache()
c = make_prompt_cache(model); run(convo, c); mx.eval([x.keys for x in c])
pc.insert_cache(KEY, convo[:], c)
store.flush()
n_files = sum(len(f) for _,_,f in os.walk(d))
print("files", n_files); assert len(store.known) == 3, store.known   # 1000//256

# 2. fresh process-equivalent: RAM empty, restore from disk
pc2, store2 = new_cache()
follow = convo + [random.randrange(500) for _ in range(300)]
got, rest = pc2.fetch_nearest_cache(KEY, follow)
assert got is not None and len(rest) == len(follow) - 768, (len(rest))
ref = run(follow, make_prompt_cache(model))[:, -1]
out = run(rest, got)[:, -1]
err = mx.abs(ref - out).max().item()
print("max logit diff restored vs fresh:", err); assert err < 1e-3

# 3. insert the longer one: only new pages get written (prefix shared)
pc2.insert_cache(KEY, follow[:], got); store2.flush()
assert len(store2.known) == 5, len(store2.known)   # 1300//256 = 5, 3 shared

# 4. diverging conversation shares the first 2 pages only
fork = convo[:600] + [random.randrange(500) for _ in range(500)]
got, rest = pc2.fetch_nearest_cache(KEY, fork)   # RAM has `follow` (common prefix 600) -> RAM wins over disk 512
assert len(fork) - len(rest) >= 512
pc3, store3 = new_cache()
got, rest = pc3.fetch_nearest_cache(KEY, fork)
assert len(fork) - len(rest) == 512, len(rest)
ref = run(fork, make_prompt_cache(model))[:, -1]; out = run(rest, got)[:, -1]
assert mx.abs(ref - out).max().item() < 1e-3
pc3.insert_cache(KEY, fork[:], got); store3.flush()
assert len(store3.known) == 7, len(store3.known)  # +2 (pages 2,3 of fork)

# 5. other model key: nothing shared
got, rest = pc3.fetch_nearest_cache(("other", None, None), follow)
assert got is None and rest == follow

# 6. exact-length prompt leaves >=1 token
p = convo[:768]
got, rest = new_cache()[0].fetch_nearest_cache(KEY, p)
assert len(rest) == 256, len(rest)

# 7. corrupt page -> falls back to shorter chain, no crash
fp = P.model_fingerprint(KEY); hs = P.chain_hashes(fp, follow, 5)
open(store3.path(fp, hs[2]), "wb").write(b"garbage")
pc4, store4 = new_cache()
got, rest = pc4.fetch_nearest_cache(KEY, follow)
assert len(follow) - len(rest) == 512, len(rest)
assert not os.path.exists(store4.path(fp, hs[2]))

# 8. no KV layers at all: skipped
pc4.insert_cache(("rot", None, None), convo[:], [RotatingKVCache(max_size=64) for _ in range(3)])

# 8b. hybrid model: KV layers + a recurrent-state layer -> checkpoints
from mlx_lm.models.cache import ArraysCache
HK = ("hybrid", None, None)
def hybrid(tokens, cache=None):
    c = cache or (make_prompt_cache(model) + [ArraysCache(size=2)])
    start = c[0].offset
    run(tokens, c[:3])
    c[3][0] = mx.array([float(start + len(tokens))]); c[3][1] = None   # "state" = position
    return c
hd = tempfile.mkdtemp(prefix="kvhyb-")
def hcache():
    st = P.PageStore(hd, 1 << 30); return P.make_paged_cache(LRUPromptCache, st)(10), st
sysp = convo[:700]; turn1 = sysp + convo[700:900]
hp, hs_ = hcache()
c = hybrid(sysp); hp.insert_cache(HK, sysp[:], copy.deepcopy(c), cache_type="system")
c = hybrid(turn1[700:], c); hp.insert_cache(HK, turn1[:], c)
hs_.flush()
assert sum(1 for n in hs_.known if n.endswith(".tail")) == 2 and sum(1 for n in hs_.known if not n.endswith(".tail")) == 3, hs_.known
# new process; prompt continues turn1 -> resume at 900 (3 pages + 132-row tail)
hp2, hs2 = hcache()
p2 = turn1 + [random.randrange(500) for _ in range(100)]
got, rest = hp2.fetch_nearest_cache(HK, p2)
assert len(p2) - len(rest) == 900, len(rest)
assert got[3][0].item() == 900.0 and got[3][1] is None and got[0].offset == 900
ref = run(p2, make_prompt_cache(model))[:, -1]; out = run(rest, got[:3])[:, -1]
assert mx.abs(ref - out).max().item() < 1e-3
# prompt that forks after the system prompt -> resume at the 700 checkpoint, not at a page boundary
p3 = sysp + [random.randrange(500) for _ in range(400)]
got, rest = hp2.fetch_nearest_cache(HK, p3)
assert len(p3) - len(rest) == 700 and got[3][0].item() == 700.0, len(rest)
ref = run(p3, make_prompt_cache(model))[:, -1]; out = run(rest, got[:3])[:, -1]
assert mx.abs(ref - out).max().item() < 1e-3
# the conversation goes on: its newer "a" checkpoint replaces the older one; "s" stays
c = hybrid(p2[900:], got if False else hp2.fetch_nearest_cache(HK, p2)[0]); hp2.insert_cache(HK, p2[:], c); hs2.flush()
tails = sorted(n for n in hs2.known if n.endswith(".tail")); kinds = sorted(P.tail_kind(n) for n in tails)
assert kinds == ["a", "s"], tails
hpx, _ = hcache(); got, rest = hpx.fetch_nearest_cache(HK, p2 + [1, 2, 3]); assert len(rest) == 3 and got[3][0].item() == 1000.0
# learning: after 3 resumes from "u" and none from "a", "a" checkpoints aren't written
hpl, hsl = hcache(); LK = ("learn", None, None)
base_ = [random.randrange(500) for _ in range(300)]
for t in range(5):
    u = base_ + [7] * (t + 1) * 10
    hit, rest = hpl.fetch_nearest_cache(LK, u)
    c = hybrid(rest if hit else u, hit); hpl.insert_cache(LK, u[:], copy.deepcopy(c), cache_type="user")
    a = u + [9] * 20; c = hybrid([9] * 20, c); hpl.insert_cache(LK, a[:], c)
hsl.flush(); fl = P.model_fingerprint(LK)
la = [n for n in hsl.known if n.endswith(".tail") and P.tail_kind(n) == "a" and os.path.exists(hsl.path(fl, n))]
lu = [n for n in hsl.known if n.endswith(".tail") and P.tail_kind(n) == "u" and os.path.exists(hsl.path(fl, n))]
assert len(lu) == 1 and len(la) == 3, (lu, la)
tk = base_ + [3] * 5; c = hybrid(tk); hpl.insert_cache(LK, tk[:], copy.deepcopy(c), cache_type="user")
c = hybrid([4, 4], c); hpl.insert_cache(LK, tk + [4, 4], c); hsl.flush()
assert not any(n.startswith(fl + "-307-") for n in hsl.known), "think-tail checkpoints aren't written"
assert hpl._resumed[LK] == {"u": 4, "a": 0} and not hpl._worth_saving(LK, "a") and hpl._worth_saving(LK, "u")
# prompt sharing only 600 tokens: pages exist but no checkpoint matches -> nothing
p4 = sysp[:600] + [random.randrange(500) for _ in range(300)]
got, rest = hp2.fetch_nearest_cache(HK, p4); assert got is None and rest == p4
# prompt equal to a checkpoint exactly: must leave a token -> no use of that checkpoint
got, rest = hp2.fetch_nearest_cache(HK, sysp[:]); assert got is None
# a missing page invalidates checkpoints past it
fph = P.model_fingerprint(HK); hh = P.chain_hashes(fph, turn1, 3); os.unlink(hs2.path(fph, hh[1]))
hp3, hs3 = hcache()
got, rest = hp3.fetch_nearest_cache(HK, p2 + [5, 5]); assert got is None, "needs page 1"
shutil.rmtree(hd)
print("hybrid OK")

# 9. eviction keeps total under the limit, oldest first
size = sum(os.path.getsize(os.path.join(r,f)) for r,_,fs in os.walk(d) for f in fs if f.endswith(".safetensors"))
one = size // len(store4._scan())
pc5, store5 = new_cache(max_bytes=one * 4)
c = make_prompt_cache(model); other = [random.randrange(500) for _ in range(600)]; run(other, c)
pc5.insert_cache(KEY, other[:], c); store5.flush()
left = store5._scan(); tot = sum(f[1] for f in left)
print("after eviction:", len(left), "pages", tot, "bytes; limit", one*4); assert tot <= one * 4
oh = P.chain_hashes(fp, other, 2); assert all(h in store5.known for h in oh), "newest pages must survive"

# 10. backpressure / threading: many inserts
for k in range(5):
    t = [random.randrange(500) for _ in range(520)]; c = make_prompt_cache(model); run(t, c)
    pc5.insert_cache(KEY, t, c)
store5.flush()

# 11. clearing the RAM prompt cache, directly and over the control endpoint
import json, threading, urllib.request
import mlx_lm.server as server
from http.server import ThreadingHTTPServer
CP = P.make_clearable_cache(P.make_paged_cache(LRUPromptCache, store5))(10)
assert CP in P._Clearable.instances
c = make_prompt_cache(model); t = [random.randrange(500) for _ in range(300)]; run(t, c)
CP.insert_cache(KEY, t[:], c)
assert P.prompt_cache_stats()["sequences"] >= 1 and P.prompt_cache_stats()["bytes"] > 0
P.install_control(server)
class G:  # what APIHandler.__init__ needs
    cli_args = type("A", (), {"allowed_origins": ["*"]})()
httpd = ThreadingHTTPServer(("127.0.0.1", 0), lambda *a, **k: server.APIHandler(G(), *a, **k))
threading.Thread(target=httpd.serve_forever, daemon=True).start()
url = f"http://127.0.0.1:{httpd.server_address[1]}{P.CONTROL_PATH}"
before = json.load(urllib.request.urlopen(url))
assert before["sequences"] >= 1, before
freed = json.load(urllib.request.urlopen(urllib.request.Request(url, method="DELETE")))
assert freed["sequences"] == before["sequences"] and freed["bytes"] == before["bytes"], freed
assert len(CP) == 0 and CP.nbytes == 0
assert json.load(urllib.request.urlopen(url)) == {"sequences": 0, "bytes": 0}
got, rest = CP.fetch_nearest_cache(KEY, t[:] + [1])  # the disk tier still serves it
assert got is not None, "disk pages are cleared separately"
httpd.shutdown()
print("clear OK")

print("OK")
shutil.rmtree(d)
