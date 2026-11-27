import { useEffect, useState } from "react";
import { Check, Download, ExternalLink, Eye, Heart, Search, X } from "lucide-react";
import type { View } from "../App";
import { SearchHit, Variant, api, fmtBytes, fmtCount } from "../api";
import { cancelPull, dismissPull, newChat, pullModel, useStore } from "../store";

const FEATURED: { repo: string; blurb: string; tags: string[] }[] = [
  { repo: "unsloth/Qwen3-8B-GGUF", blurb: "Strong all-rounder with optional thinking mode and tool use.", tags: ["8B", "thinking", "tools"] },
  { repo: "unsloth/Qwen3-4B-GGUF", blurb: "Small, fast and surprisingly capable. Great on laptops.", tags: ["4B", "thinking"] },
  { repo: "unsloth/gemma-3-4b-it-GGUF", blurb: "Google's Gemma 3 with image understanding.", tags: ["4B", "vision"] },
  { repo: "unsloth/gemma-3-12b-it-GGUF", blurb: "Bigger Gemma 3 — excellent writing, sees images.", tags: ["12B", "vision"] },
  { repo: "ggml-org/gpt-oss-20b-GGUF", blurb: "OpenAI's open-weight reasoning model (MoE, fast).", tags: ["20B MoE", "reasoning"] },
  { repo: "unsloth/Qwen3-30B-A3B-GGUF", blurb: "Mixture-of-experts: 30B smarts at 3B speed.", tags: ["30B MoE", "thinking"] },
  { repo: "bartowski/Llama-3.2-3B-Instruct-GGUF", blurb: "Meta's compact Llama for quick everyday tasks.", tags: ["3B"] },
  { repo: "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF", blurb: "Code-specialised model for programming help.", tags: ["7B", "code"] },
  { repo: "nomic-ai/nomic-embed-text-v1.5-GGUF", blurb: "Text embeddings for search and RAG.", tags: ["embedding"] },
];

export default function Discover({ go }: { go: (v: View) => void }) {
  const [q, setQ] = useState("");
  const [results, setResults] = useState<SearchHit[] | null>(null);
  const [searching, setSearching] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [memory, setMemory] = useState<number>(0);

  useEffect(() => {
    api.config().then((c) => setMemory(c.system_memory ?? 0)).catch(() => {});
  }, []);

  useEffect(() => {
    if (!q.trim()) {
      setResults(null);
      return;
    }
    // Paste a full repo id or URL → open it directly.
    const direct = q.trim().replace(/^https?:\/\/(huggingface\.co|hf\.co)\//, "").replace(/^hf\.co\//, "");
    const t = setTimeout(async () => {
      setSearching(true);
      setError(null);
      try {
        const r = await api.search(q.trim());
        setResults(r);
        if (/^[\w.-]+\/[\w.-]+$/.test(direct) && !r.some((h) => h.id.toLowerCase() === direct.toLowerCase())) {
          setResults([{ id: direct, downloads: 0, likes: 0 }, ...r]);
        }
      } catch (e: any) {
        setError(e.message);
      } finally {
        setSearching(false);
      }
    }, 350);
    return () => clearTimeout(t);
  }, [q]);

  return (
    <div className="split">
      <div className="page">
        <header className="page-head" data-tauri-drag-region>
          <h1>Discover</h1>
          <p className="muted">Any GGUF model on Hugging Face. Pick a repo, choose a quantisation, download.</p>
          <div className="search-box big">
            <Search size={16} />
            <input autoFocus placeholder="Search Hugging Face — e.g. qwen3, gemma, llama, mistral…" value={q} onChange={(e) => setQ(e.target.value)} />
            {searching && <span className="spinner" />}
          </div>
        </header>
        <DownloadsTray go={go} />
        {error && <div className="banner err">{error}</div>}
        {results === null ? (
          <>
            <h3 className="section-title">Featured</h3>
            <div className="cards">
              {FEATURED.map((f) => (
                <button key={f.repo} className={`card ${selected === f.repo ? "on" : ""}`} onClick={() => setSelected(f.repo)}>
                  <div className="card-title">{f.repo.split("/")[1].replace(/-GGUF$/i, "")}</div>
                  <div className="muted small">{f.repo.split("/")[0]}</div>
                  <p>{f.blurb}</p>
                  <div className="row gap wrap">
                    {f.tags.map((t) => (
                      <span key={t} className="cap">
                        {t}
                      </span>
                    ))}
                  </div>
                </button>
              ))}
            </div>
          </>
        ) : (
          <div className="list">
            {results.map((r) => (
              <button key={r.id} className={`list-row ${selected === r.id ? "on" : ""}`} onClick={() => setSelected(r.id)}>
                <div className="grow">
                  <div className="strong">{r.id.split("/")[1]}</div>
                  <div className="muted small">{r.id.split("/")[0]}</div>
                </div>
                {r.downloads > 0 && (
                  <span className="muted small row gap4">
                    <Download size={12} /> {fmtCount(r.downloads)}
                  </span>
                )}
                {r.likes > 0 && (
                  <span className="muted small row gap4">
                    <Heart size={12} /> {fmtCount(r.likes)}
                  </span>
                )}
              </button>
            ))}
            {results.length === 0 && !searching && <div className="muted pad">No GGUF models found.</div>}
          </div>
        )}
      </div>
      {selected && <RepoPanel repo={selected} memory={memory} onClose={() => setSelected(null)} go={go} />}
    </div>
  );
}

function RepoPanel({ repo, memory, onClose, go }: { repo: string; memory: number; onClose: () => void; go: (v: View) => void }) {
  const [data, setData] = useState<{ variants: Variant[]; vision: boolean } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const pulls = useStore((s) => s.pulls);
  const models = useStore((s) => s.models);

  useEffect(() => {
    setData(null);
    setError(null);
    api
      .variants(repo)
      .then(setData)
      .catch((e) => setError(e.message));
  }, [repo, models.length]);

  const budget = memory * 0.75;

  return (
    <aside className="side-panel wide">
      <div className="side-head">
        <div>
          <h3>{repo.split("/")[1]}</h3>
          <a className="muted small row gap4" href={`https://huggingface.co/${repo}`} target="_blank" rel="noreferrer">
            {repo} <ExternalLink size={11} />
          </a>
        </div>
        <button className="icon-btn" onClick={onClose}>
          <X size={16} />
        </button>
      </div>
      {error && <div className="banner err">{error}</div>}
      {!data && !error && <div className="muted pad">Loading files…</div>}
      {data && (
        <>
          {data.vision && (
            <div className="banner info">
              <Eye size={14} /> Supports images — the vision projector downloads automatically.
            </div>
          )}
          <p className="muted small">
            Smaller quantisations use less memory and run faster; larger ones are more accurate.
            {data.variants.find((v) => v.default) && (
              <>
                {" "}
                <b>{data.variants.find((v) => v.default)!.tag}</b> is the recommended pick here.
              </>
            )}
          </p>
          <div className="variants">
            {[...data.variants].sort((a, b) => Number(b.default) - Number(a.default)).map((v) => {
              const p = pulls[v.name];
              const fit = !memory ? "" : v.size < budget * 0.66 ? "good" : v.size < budget ? "tight" : "bad";
              const installed = v.installed || p?.status === "success";
              return (
                <div key={v.name} className="variant">
                  <div className="grow">
                    <div className="row gap">
                      <span className="strong mono">{v.tag}</span>
                      {v.default && <span className="cap accent">recommended</span>}
                      {v.files.length > 1 && <span className="cap">{v.files.length} parts</span>}
                    </div>
                    <div className="row gap small">
                      <span className="muted">{fmtBytes(v.size)}</span>
                      {fit && (
                        <span className={`fit ${fit}`}>
                          {fit === "good" ? "fits comfortably" : fit === "tight" ? "tight fit" : "likely too large"}
                        </span>
                      )}
                    </div>
                    {p && !p.done && <Progress p={p} />}
                    {p?.error && <div className="err small">{p.error}</div>}
                  </div>
                  {installed ? (
                    <button
                      className="btn sm"
                      onClick={() => {
                        newChat(v.name);
                        go("chat");
                      }}
                    >
                      <Check size={14} /> Chat
                    </button>
                  ) : p && !p.done ? (
                    <button className="btn ghost sm" onClick={() => cancelPull(v.name)}>
                      Cancel
                    </button>
                  ) : (
                    <button className="btn primary sm" onClick={() => pullModel(v.name)}>
                      <Download size={14} /> {p?.status === "cancelled" ? "Resume" : "Get"}
                    </button>
                  )}
                </div>
              );
            })}
          </div>
        </>
      )}
    </aside>
  );
}

function Progress({ p }: { p: { total: number; completed: number; bytesPerSec: number; status: string } }) {
  const pct = p.total ? (p.completed / p.total) * 100 : 0;
  const eta = p.bytesPerSec > 0 ? (p.total - p.completed) / p.bytesPerSec : 0;
  return (
    <div className="progress-wrap">
      <div className="progress">
        <div style={{ width: `${pct}%` }} />
      </div>
      <div className="muted small row between">
        <span>
          {p.status === "downloading" ? `${fmtBytes(p.completed)} / ${fmtBytes(p.total)}` : p.status}
        </span>
        {p.bytesPerSec > 0 && p.status === "downloading" && (
          <span>
            {fmtBytes(p.bytesPerSec)}/s · {eta < 60 ? `${Math.ceil(eta)}s` : `${Math.ceil(eta / 60)}m`} left
          </span>
        )}
      </div>
    </div>
  );
}

function DownloadsTray({ go }: { go: (v: View) => void }) {
  const pulls = Object.values(useStore((s) => s.pulls));
  if (!pulls.length) return null;
  return (
    <div className="tray">
      <h3 className="section-title">Downloads</h3>
      {pulls.map((p) => (
        <div key={p.name} className="tray-row">
          <div className="grow">
            <div className="strong small">{p.name}</div>
            {!p.done ? (
              <Progress p={p} />
            ) : p.error ? (
              <div className="err small">{p.error}</div>
            ) : (
              <div className="muted small">{p.status === "success" ? "Ready" : p.status}</div>
            )}
          </div>
          {!p.done ? (
            <button className="btn ghost sm" onClick={() => cancelPull(p.name)}>
              Cancel
            </button>
          ) : (
            <>
              {p.status === "success" && (
                <button
                  className="btn sm"
                  onClick={() => {
                    newChat(p.name);
                    go("chat");
                  }}
                >
                  Chat
                </button>
              )}
              {p.status === "cancelled" && (
                <button className="btn sm" onClick={() => pullModel(p.name)}>
                  Resume
                </button>
              )}
              <button className="icon-btn" onClick={() => dismissPull(p.name)} title="Dismiss">
                <X size={14} />
              </button>
            </>
          )}
        </div>
      ))}
    </div>
  );
}
