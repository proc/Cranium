import { useState } from "react";
import { CheckCircle2, Download, XCircle } from "lucide-react";
import { api } from "../api";

/** Status + one-click install for the MLX runtime (Apple Silicon only). */
export default function MlxRuntime({ info, onChange }: { info: { server: string | null; version: string | null; vlm_version?: string | null }; onChange: () => void }) {
  const [busy, setBusy] = useState(false);
  const [log, setLog] = useState<string[]>([]);
  const [error, setError] = useState<string | null>(null);

  const install = async () => {
    setBusy(true);
    setError(null);
    setLog([]);
    try {
      for await (const ev of await api.installMlx()) {
        if (ev.status) setLog((l) => [...l.slice(-6), ev.status]);
      }
      onChange();
    } catch (e: any) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="stack" style={{ gap: 6 }}>
      <div className="status-line">
        {info.server ? <CheckCircle2 size={16} className="ok" /> : <XCircle size={16} className="bad" />}
        <span className="grow">
          {info.server ? (
            <>
              MLX runtime: mlx-lm {info.version ?? ""}
              {info.vlm_version ? ` + mlx-vlm ${info.vlm_version}` : ""} — runs MLX models (e.g. from LM Studio, oMLX) directly
              {!info.vlm_version && (
                <div className="muted small">Update to add mlx-vlm, for newer architectures like Inkling 2.</div>
              )}
            </>
          ) : (
            "MLX runtime not installed — needed to run MLX models (LM Studio, Hugging Face mlx-community) directly"
          )}
        </span>
        <button className="btn sm" disabled={busy} onClick={install}>
          {busy ? <span className="spinner" /> : <Download size={13} />} {info.server ? "Update" : "Install"}
        </button>
      </div>
      {(busy || log.length > 0) && <pre className="codeblock" style={{ minHeight: 0, maxHeight: 120 }}>{log.join("\n")}</pre>}
      {error && <div className="banner err">{error}</div>}
    </div>
  );
}
