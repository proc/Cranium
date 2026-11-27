import { memo, useEffect, useState } from "react";
import { AlertTriangle, Brain, Check, ChevronRight, Copy, Pencil, RotateCcw, Wrench } from "lucide-react";
import { renderMarkdown } from "../markdown";
import { Msg } from "../store";

type Props = {
  msg: Msg;
  streaming: boolean;
  phase?: "loading" | "processing" | "thinking" | "writing";
  progress?: { processed: number; total: number };
  since?: number;
  isLast: boolean;
  onRegenerate?: () => void;
  onEdit?: (text: string) => void;
};

function MessageView({ msg, streaming, phase, progress, since, isLast, onRegenerate, onEdit }: Props) {
  const [copied, setCopied] = useState(false);
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState(msg.content);
  const [showThinking, setShowThinking] = useState(false);

  const copy = () => {
    navigator.clipboard.writeText(msg.content);
    setCopied(true);
    setTimeout(() => setCopied(false), 1200);
  };

  if (msg.role === "user") {
    return (
      <div className="msg user">
        <div className="user-col">
          {msg.images?.length ? (
            <div className="msg-images">
              {msg.images.map((b64, i) => (
                <img key={i} src={`data:image/*;base64,${b64}`} alt="" />
              ))}
            </div>
          ) : null}
          {editing ? (
            <div className="edit-box">
              <textarea value={draft} onChange={(e) => setDraft(e.target.value)} autoFocus rows={Math.min(10, draft.split("\n").length + 1)} />
              <div className="row gap end">
                <button className="btn ghost sm" onClick={() => setEditing(false)}>
                  Cancel
                </button>
                <button
                  className="btn primary sm"
                  onClick={() => {
                    setEditing(false);
                    onEdit?.(draft);
                  }}
                >
                  Send
                </button>
              </div>
            </div>
          ) : (
            <div className="bubble">{msg.content}</div>
          )}
          {!editing && onEdit && (
            <div className="msg-actions">
              <button className="icon-btn" title="Edit" onClick={() => (setDraft(msg.content), setEditing(true))}>
                <Pencil size={14} />
              </button>
              <button className="icon-btn" title="Copy" onClick={copy}>
                {copied ? <Check size={14} /> : <Copy size={14} />}
              </button>
            </div>
          )}
        </div>
      </div>
    );
  }

  const thinkingLive = streaming && phase === "thinking";
  const s = msg.stats;
  return (
    <div className="msg assistant">
      {msg.thinking && (
        <div className={`thinking ${showThinking || thinkingLive ? "open" : ""}`}>
          <button className="thinking-head" onClick={() => setShowThinking(!showThinking)}>
            <Brain size={14} />
            {thinkingLive ? (
              <span className="shimmer">Thinking…</span>
            ) : (
              <span>Thought for {msg.thinkingMs ? (msg.thinkingMs / 1000).toFixed(1) + "s" : "a moment"}</span>
            )}
            <ChevronRight size={14} className="chev" />
          </button>
          {(showThinking || thinkingLive) && <div className="thinking-body">{msg.thinking}</div>}
        </div>
      )}
      {streaming && (phase === "loading" || phase === "processing") && !msg.content && !msg.thinking && (
        <PhaseRow phase={phase} progress={progress} since={since} />
      )}
      {msg.content && (
        <div className={`md ${streaming && phase === "writing" ? "streaming" : ""}`} dangerouslySetInnerHTML={{ __html: renderMarkdown(msg.content) }} />
      )}
      {msg.toolCalls?.map((t, i) => (
        <div key={i} className="tool-call">
          <Wrench size={13} /> <code>{t.function.name}</code>
          <code className="muted">{JSON.stringify(t.function.arguments)}</code>
        </div>
      ))}
      {msg.error && (
        <div className="msg-error">
          <AlertTriangle size={15} />
          <span>{msg.error}</span>
        </div>
      )}
      {!streaming && (msg.content || msg.error) && (
        <div className="msg-actions">
          {msg.content && (
            <button className="icon-btn" title="Copy" onClick={copy}>
              {copied ? <Check size={14} /> : <Copy size={14} />}
            </button>
          )}
          {isLast && onRegenerate && (
            <button className="icon-btn" title="Regenerate" onClick={onRegenerate}>
              <RotateCcw size={14} />
            </button>
          )}
          {s && s.genTokens > 0 && (
            <span className="stats" title={`prompt ${s.promptTokens} tok @ ${rate(s.promptTokens, s.promptMs)} tok/s · load ${(s.loadMs / 1000).toFixed(2)}s · total ${(s.totalMs / 1000).toFixed(2)}s`}>
              {rate(s.genTokens, s.genMs)} tok/s · {s.genTokens} tokens · {(s.totalMs / 1000).toFixed(1)}s
            </span>
          )}
        </div>
      )}
    </div>
  );
}

/** "Loading model… 4s" / "Processing prompt 45% · 14,336 / 32,047 tokens" */
export function PhaseRow({ phase, progress, since }: { phase: "loading" | "processing"; progress?: { processed: number; total: number }; since?: number }) {
  const [, tick] = useState(0);
  useEffect(() => {
    const t = setInterval(() => tick((n) => n + 1), 500);
    return () => clearInterval(t);
  }, []);
  const secs = since ? Math.floor((Date.now() - since) / 1000) : 0;
  const pct = progress && progress.total > 0 ? Math.min(100, (progress.processed / progress.total) * 100) : null;
  return (
    <div className="phase-row">
      <div className="loading-row">
        <span className="dots">
          <i />
          <i />
          <i />
        </span>
        <span className="muted small">
          {phase === "loading" ? "Loading model…" : pct !== null && progress!.total >= 1024 ? `Processing prompt ${Math.floor(pct)}%` : "Reading prompt…"}
          {secs >= 2 && <span className="faint"> · {secs}s</span>}
        </span>
      </div>
      {phase === "processing" && pct !== null && progress!.total >= 1024 && (
        <div className="phase-bar">
          <div className="progress">
            <div style={{ width: `${pct}%` }} />
          </div>
          <span className="faint small num">
            {progress!.processed.toLocaleString()} / {progress!.total.toLocaleString()} tokens
          </span>
        </div>
      )}
    </div>
  );
}

function rate(n: number, ms: number) {
  return ms > 0 ? ((n / ms) * 1000).toFixed(1) : "–";
}

export default memo(MessageView);
