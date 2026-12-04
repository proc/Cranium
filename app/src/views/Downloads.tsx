import { CheckCircle2, Compass, Download, MessageSquare, Pause, Play, RotateCw, Trash2, WifiOff, X, XCircle } from "lucide-react";
import type { View } from "../App";
import ConfirmButton from "../components/ConfirmButton";
import { fmtAgo, fmtBytes } from "../api";
import { Pull, cancelPull, clearFinishedPulls, deleteDownloadedModel, isActive, newChat, pausePull, pullModel, useStore } from "../store";

/** Every model download, wherever it was started. They run in the engine. */
export default function Downloads({ go }: { go: (v: View) => void }) {
  const pulls = Object.values(useStore((s) => s.pulls));
  const active = pulls.filter(isActive);
  const stopped = pulls.filter((p) => p.state === "paused" || p.state === "failed");
  const done = pulls.filter((p) => p.state === "done").sort((a, b) => (b.finished_at ?? "").localeCompare(a.finished_at ?? ""));
  const speed = active.reduce((a, p) => a + (p.state === "downloading" ? p.bytes_per_sec : 0), 0);

  return (
    <div className="page narrow">
      <header className="page-head" data-tauri-drag-region>
        <h1>Downloads</h1>
        <p className="muted">
          Downloads keep going in the background, pick up where they left off when Cranium restarts, and retry by themselves if the connection drops.
        </p>
      </header>

      {pulls.length === 0 && (
        <div className="empty-state">
          <Download size={28} className="muted" />
          <div>No downloads yet.</div>
          <button className="btn primary" onClick={() => go("discover")}>
            <Compass size={14} /> Find a model
          </button>
        </div>
      )}

      {active.length > 0 && (
        <section className="dl-section">
          <h3 className="section-title row between">
            <span>In progress · {active.length}</span>
            {speed > 0 && <span className="muted small">{fmtBytes(speed)}/s total</span>}
          </h3>
          {active.map((p) => (
            <Row key={p.name} p={p} go={go} />
          ))}
        </section>
      )}

      {stopped.length > 0 && (
        <section className="dl-section">
          <h3 className="section-title">Paused or failed · {stopped.length}</h3>
          {stopped.map((p) => (
            <Row key={p.name} p={p} go={go} />
          ))}
        </section>
      )}

      {done.length > 0 && (
        <section className="dl-section">
          <h3 className="section-title row between">
            <span>Finished · {done.length}</span>
            <button className="link-btn small" onClick={() => clearFinishedPulls()}>
              Clear list
            </button>
          </h3>
          {done.map((p) => (
            <Row key={p.name} p={p} go={go} />
          ))}
        </section>
      )}
    </div>
  );
}

function Row({ p, go }: { p: Pull; go: (v: View) => void }) {
  const pct = p.total ? (p.completed / p.total) * 100 : 0;
  const eta = p.bytes_per_sec > 0 ? (p.total - p.completed) / p.bytes_per_sec : 0;
  const [repo, tag] = p.name.includes(":") ? [p.name.slice(0, p.name.lastIndexOf(":")), p.name.slice(p.name.lastIndexOf(":") + 1)] : [p.name, ""];

  let line: React.ReactNode;
  switch (p.state) {
    case "downloading":
      line = p.total ? (
        <>
          {fmtBytes(p.completed)} of {fmtBytes(p.total)}
          {p.bytes_per_sec > 0 && ` · ${fmtBytes(p.bytes_per_sec)}/s · ${fmtEta(eta)} left`}
        </>
      ) : (
        p.status
      );
      break;
    case "queued":
      line = p.completed ? `Waiting to resume · ${fmtBytes(p.completed)} of ${fmtBytes(p.total)} done` : "Waiting for another download to finish";
      break;
    case "retrying":
      line = (
        <span className="warn-text row gap4">
          <WifiOff size={12} /> Connection lost. Retrying{p.retry_in ? ` in ${p.retry_in}s` : "…"}
          {p.total ? ` · ${fmtBytes(p.completed)} of ${fmtBytes(p.total)} kept` : ""}
        </span>
      );
      break;
    case "paused":
      line = p.total ? `Paused at ${fmtBytes(p.completed)} of ${fmtBytes(p.total)}` : "Paused";
      break;
    case "failed":
      line = <span className="err">{p.error ?? "Failed"}</span>;
      break;
    case "done":
      line = `${fmtBytes(p.total)} · finished ${fmtAgo(p.finished_at)}`;
      break;
  }

  return (
    <div className={`dl-row ${p.state}`}>
      <div className="dl-icon">
        {p.state === "done" ? (
          <CheckCircle2 size={16} className="ok" />
        ) : p.state === "failed" ? (
          <XCircle size={16} className="bad" />
        ) : p.state === "paused" ? (
          <Pause size={16} className="muted" />
        ) : p.state === "retrying" ? (
          <WifiOff size={16} className="warn-text" />
        ) : (
          <Download size={16} className="accent-text" />
        )}
      </div>
      <div className="grow" style={{ minWidth: 0 }}>
        <div className="row gap4 wrap">
          <span className="strong ellipsis">{repo.split("/")[1] ?? repo}</span>
          {tag && <span className="cap mono">{tag}</span>}
          <span className="muted small">{repo.split("/")[0]}</span>
        </div>
        {p.state !== "done" && p.state !== "failed" && (
          <div className={`progress ${p.state === "downloading" && !p.total ? "indeterminate" : ""} ${p.state !== "downloading" ? "dim" : ""}`}>
            <div style={{ width: `${p.state === "downloading" && !p.total ? 100 : pct}%` }} />
          </div>
        )}
        <div className="muted small">{line}</div>
      </div>
      <div className="row gap4">
        {p.state === "done" && (
          <button
            className="btn sm"
            onClick={() => {
              newChat(p.name);
              go("chat");
            }}
          >
            <MessageSquare size={13} /> Chat
          </button>
        )}
        {isActive(p) && (
          <button className="icon-btn" title="Pause" onClick={() => pausePull(p.name)}>
            <Pause size={14} />
          </button>
        )}
        {p.state === "paused" && (
          <button className="btn sm primary" onClick={() => pullModel(p.name)}>
            <Play size={13} /> Resume
          </button>
        )}
        {p.state === "failed" && (
          <button className="btn sm" onClick={() => pullModel(p.name)}>
            <RotateCw size={13} /> Retry
          </button>
        )}
        {p.state === "retrying" && (
          <button className="icon-btn" title="Retry now" onClick={() => pullModel(p.name)}>
            <RotateCw size={14} />
          </button>
        )}
        {p.state === "done" ? (
          <>
            <ConfirmButton
              title="Delete model from disk"
              icon={<Trash2 size={14} />}
              question={`Delete and free ${fmtBytes(p.total)}?`}
              action="Delete"
              onConfirm={() => deleteDownloadedModel(p.name)}
            />
            <button className="icon-btn" title="Remove from list (keep the model)" onClick={() => cancelPull(p.name)}>
              <X size={14} />
            </button>
          </>
        ) : (
          <ConfirmButton
            title="Cancel and delete what's downloaded"
            icon={<Trash2 size={14} />}
            question={`Cancel and delete ${fmtBytes(p.completed)}?`}
            action="Cancel download"
            skip={p.completed < 50e6}
            onConfirm={() => cancelPull(p.name)}
          />
        )}
      </div>
    </div>
  );
}

function fmtEta(s: number) {
  if (s < 60) return `${Math.ceil(s)}s`;
  if (s < 3600) return `${Math.ceil(s / 60)}m`;
  return `${Math.floor(s / 3600)}h ${Math.round((s % 3600) / 60)}m`;
}
