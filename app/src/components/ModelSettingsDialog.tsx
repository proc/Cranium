import { useEffect, useRef, useState } from "react";
import { Settings2, X } from "lucide-react";
import { Model, ShowInfo, api, shortName } from "../api";
import ModelSettings from "./ModelSettings";

/** A popup with every load setting for one model (applied when it loads). */
export default function ModelSettingsDialog({ model, onClose }: { model: Model; onClose: () => void }) {
  const [info, setInfo] = useState<ShowInfo | null>(null);
  const [loaded, setLoaded] = useState<boolean | null>(null);
  const [error, setError] = useState<string | null>(null);
  const dirty = useRef(false);
  const mlx = model.details.format === "mlx";

  useEffect(() => {
    api.show(model.name).then(setInfo).catch((e) => setError(e.message));
    api
      .ps()
      .then((ps) => setLoaded(ps.some((r) => r.name === model.name)))
      .catch(() => setLoaded(false));
  }, [model.name]);

  const close = () => {
    if (dirty.current && !confirm("Discard your unsaved changes to this model's settings?")) return;
    onClose();
  };

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && close();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  return (
    <div className="modal-backdrop" onMouseDown={(e) => e.target === e.currentTarget && close()}>
      <div className="modal" role="dialog" aria-modal="true" aria-label={`Settings for ${model.name}`}>
        <div className="modal-head">
          <Settings2 size={18} className="accent-text" />
          <div className="grow" style={{ minWidth: 0 }}>
            <h3 className="ellipsis">{shortName(model.name)}</h3>
            <div className="muted small">
              Applied when the model loads{loaded ? " — it's loaded now, so saving reloads it on its next request" : ""}. Empty fields use automatic or
              global defaults.
            </div>
          </div>
          <button className="icon-btn" onClick={close} title="Close (Esc)">
            <X size={16} />
          </button>
        </div>
        <div className="modal-body">
          {error && <div className="banner err">{error}</div>}
          {!info && !error && <div className="muted pad">Loading settings…</div>}
          {info && (
            <ModelSettings
              key={model.name}
              model={model}
              info={info}
              mlx={mlx}
              loaded={loaded}
              onDirtyChange={(d) => (dirty.current = d)}
            />
          )}
        </div>
      </div>
    </div>
  );
}
