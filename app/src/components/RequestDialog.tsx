import { useEffect, useRef, useState } from "react";
import { MessageSquareText, X } from "lucide-react";
import { RequestContents, api, shortName } from "../api";

type Json = unknown;

/** A request's prompt and the model's reply. Updates live while it runs. */
export default function RequestDialog({ id, onClose }: { id: number; onClose: () => void }) {
  const [c, setC] = useState<RequestContents | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [raw, setRaw] = useState(false);
  const live = useRef(true);

  useEffect(() => {
    let alive = true;
    live.current = true;
    const tick = () =>
      api
        .requestContents(id)
        .then((x) => {
          if (!alive) return;
          setC(x);
          setError(null);
          live.current = x.live;
        })
        .catch((e) => alive && setError(e.message));
    tick();
    const t = setInterval(() => live.current && tick(), 1000);
    return () => {
      alive = false;
      clearInterval(t);
    };
  }, [id]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const req = (c?.request ?? {}) as Record<string, Json>;
  const params = Object.entries(req).filter(([k]) => !["messages", "prompt", "input", "suffix", "tools", "model", "stream", "stream_options", "return_progress"].includes(k));
  const tools = Array.isArray(req.tools) ? (req.tools as { function?: { name?: string } }[]) : [];

  return (
    <div className="modal-backdrop" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className="modal" role="dialog" aria-modal="true" aria-label={`Request ${id}`}>
        <div className="modal-head">
          <MessageSquareText size={18} className="accent-text" />
          <div className="grow" style={{ minWidth: 0 }}>
            <h3 className="ellipsis">
              Request #{id}
              {c && ` · ${shortName(c.model)}`}
            </h3>
            <div className="muted small">
              {c ? <span className="mono">{c.endpoint}</span> : "Loading…"}
              {c?.live && " · running"}
              {c?.truncated && " · some long text was cut"}
            </div>
          </div>
          {c?.request != null && (
            <button className="btn sm" onClick={() => setRaw(!raw)}>
              {raw ? "Formatted" : "Raw JSON"}
            </button>
          )}
          <button className="icon-btn" onClick={onClose} title="Close (Esc)">
            <X size={16} />
          </button>
        </div>
        <div className="modal-body req-body">
          {error && <div className="banner err">{error}</div>}
          {c && raw && <pre className="codeblock">{JSON.stringify({ request: c.request, reply: { content: c.content, reasoning: c.reasoning || undefined, tool_calls: c.tool_calls.length ? c.tool_calls : undefined } }, null, 2)}</pre>}
          {c && !raw && (
            <>
              <h4 className="req-h">Request</h4>
              {c.request == null && <div className="muted small">Not recorded.</div>}
              {Array.isArray(req.messages) &&
                (req.messages as { role?: string; content?: Json; tool_calls?: Json }[]).map((m, i) => (
                  <Turn key={i} role={m.role ?? "?"}>
                    <Content v={m.content} />
                    {m.tool_calls != null && <pre className="codeblock">{JSON.stringify(m.tool_calls, null, 2)}</pre>}
                  </Turn>
                ))}
              {typeof req.prompt === "string" && (
                <Turn role="prompt">
                  <Content v={req.prompt} />
                </Turn>
              )}
              {typeof req.suffix === "string" && (
                <Turn role="suffix">
                  <Content v={req.suffix} />
                </Turn>
              )}
              {req.input != null && (
                <Turn role="input">
                  <Content v={req.input} />
                </Turn>
              )}
              {(tools.length > 0 || params.length > 0) && (
                <div className="req-params muted small">
                  {tools.length > 0 && <div>Tools: {tools.map((t) => t.function?.name ?? "?").join(", ")}</div>}
                  {params.map(([k, v]) => (
                    <span key={k} className="mono">
                      {k}={typeof v === "string" ? v : JSON.stringify(v)}
                    </span>
                  ))}
                </div>
              )}

              <h4 className="req-h">Reply</h4>
              {c.reasoning && (
                <details className="req-reasoning">
                  <summary className="muted small">Reasoning ({c.reasoning.length.toLocaleString()} characters)</summary>
                  <pre className="req-text">{c.reasoning}</pre>
                </details>
              )}
              {c.content ? <pre className="req-text">{c.content}</pre> : !c.reasoning && !c.tool_calls.length && <div className="muted small">{c.live ? "Nothing yet…" : "No text."}</div>}
              {c.tool_calls.length > 0 && <pre className="codeblock">{JSON.stringify(c.tool_calls, null, 2)}</pre>}
            </>
          )}
        </div>
      </div>
    </div>
  );
}

function Turn({ role, children }: { role: string; children: React.ReactNode }) {
  return (
    <div className="req-turn">
      <div className="req-role">{role}</div>
      <div className="grow" style={{ minWidth: 0 }}>
        {children}
      </div>
    </div>
  );
}

/** Message content: a string, or OpenAI-style parts (text / image / audio). */
function Content({ v }: { v: Json }) {
  if (typeof v === "string") return <pre className="req-text">{v}</pre>;
  if (Array.isArray(v))
    return (
      <>
        {v.map((p, i) => {
          const part = p as { type?: string; text?: string; image_url?: { url?: string } | string };
          if (typeof p === "string") return <pre key={i} className="req-text">{p}</pre>;
          if (typeof part.text === "string") return <pre key={i} className="req-text">{part.text}</pre>;
          const url = typeof part.image_url === "string" ? part.image_url : part.image_url?.url;
          if (url) return <div key={i} className="req-chip">{url.startsWith("[") ? url : `[image · ${url}]`}</div>;
          return <pre key={i} className="codeblock">{JSON.stringify(p, null, 2)}</pre>;
        })}
      </>
    );
  if (v == null) return <span className="muted small">(empty)</span>;
  return <pre className="codeblock">{JSON.stringify(v, null, 2)}</pre>;
}
