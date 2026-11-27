import { useEffect, useRef, useState } from "react";
import { Check, ChevronDown, Download, Server } from "lucide-react";
import { Model, fmtBytes, shortName, sourceOf, tagOf } from "../api";
import { isEmbedding, useStore } from "../store";

// Display order of source groups.
const ORDER = ["huggingface", "local", "ollama", "lmstudio"];

function groupModels(models: Model[]) {
  const groups = new Map<string, { label: string; remote: boolean; models: Model[] }>();
  for (const m of models) {
    const s = sourceOf(m);
    if (!groups.has(s.key)) groups.set(s.key, { label: s.label, remote: s.remote, models: [] });
    groups.get(s.key)!.models.push(m);
  }
  const rank = (k: string) => (ORDER.includes(k) ? ORDER.indexOf(k) : ORDER.length);
  return [...groups.entries()].sort(([a], [b]) => rank(a) - rank(b) || a.localeCompare(b));
}

export default function ModelPicker({
  value,
  onChange,
  onGetMore,
}: {
  value: string;
  onChange: (m: string) => void;
  onGetMore: () => void;
}) {
  const models = useStore((s) => s.models).filter((m) => !isEmbedding(m));
  const [open, setOpen] = useState(false);
  const [q, setQ] = useState("");
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    const close = (e: MouseEvent) => {
      if (!ref.current?.contains(e.target as Node)) setOpen(false);
    };
    window.addEventListener("mousedown", close);
    return () => window.removeEventListener("mousedown", close);
  }, [open]);

  const filtered = models.filter((m) => m.name.toLowerCase().includes(q.toLowerCase()));
  const current = models.find((m) => m.name === value);
  const currentSource = current ? sourceOf(current) : null;

  return (
    <div className="picker" ref={ref}>
      <button className="picker-btn" onClick={() => setOpen(!open)}>
        <span className="picker-name">{value ? shortName(value) : "Select a model"}</span>
        {current && tagOf(current.name) && <span className="tag">{tagOf(current.name)}</span>}
        {currentSource && currentSource.key !== "huggingface" && currentSource.key !== "local" && (
          <span className="tag src">{currentSource.label}</span>
        )}
        <ChevronDown size={15} />
      </button>
      {open && (
        <div className="picker-menu">
          {models.length > 6 && (
            <input autoFocus className="picker-search" placeholder="Filter models…" value={q} onChange={(e) => setQ(e.target.value)} />
          )}
          <div className="picker-list">
            {groupModels(filtered).map(([key, g]) => (
              <div key={key}>
                <div className="picker-group">
                  {g.remote && <Server size={11} />}
                  {g.label}
                  {g.remote && <span className="muted"> · starts automatically</span>}
                </div>
                {g.models.map((m) => (
                  <button
                    key={m.name}
                    className={`picker-item ${m.name === value ? "on" : ""}`}
                    onClick={() => {
                      onChange(m.name);
                      setOpen(false);
                    }}
                  >
                    <div className="picker-item-main">
                      <span className="picker-item-name">{shortName(m.name)}</span>
                      <span className="muted small">
                        {[
                          m.details.parameter_size,
                          tagOf(m.name) ?? m.details.quantization_level,
                          m.details.format && m.details.format !== "gguf" && m.details.format !== "remote" ? m.details.format.toUpperCase() : null,
                          m.size ? fmtBytes(m.size) : null,
                        ]
                          .filter(Boolean)
                          .join(" · ") || m.cranium?.remote_id}
                      </span>
                    </div>
                    {m.name === value && <Check size={15} />}
                  </button>
                ))}
              </div>
            ))}
            {filtered.length === 0 && <div className="muted small pad">No models found.</div>}
          </div>
          <button
            className="picker-more"
            onClick={() => {
              setOpen(false);
              onGetMore();
            }}
          >
            <Download size={14} /> Get more models
          </button>
        </div>
      )}
    </div>
  );
}
