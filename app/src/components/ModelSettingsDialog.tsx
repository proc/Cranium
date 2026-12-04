import { useEffect, useRef, useState } from "react";
import { X } from "lucide-react";
import { Model, ShowInfo, api, shortName } from "../api";
import ModelSettings from "./ModelSettings";

/** A popup with every load setting for one model (applied when it loads). */
export default function ModelSettingsDialog({ model, onClose }: { model: Model; onClose: () => void }) {
  const [info, setInfo] = useState<ShowInfo | null>(null);
  const [loaded, setLoaded] = useState<boolean | null>(null);
  const [error, setError] = useState<string | null>(null);
  const dirty = useRef(false);
  // Asking whether to throw away unsaved changes before closing.
  const [discarding, setDiscarding] = useState(false);
  const mlx = model.details.format === "mlx";
  const d = model.details;

  useEffect(() => {
    api.show(model.name).then(setInfo).catch((e) => setError(e.message));
    api
      .ps()
      .then((ps) => setLoaded(ps.some((r) => r.name === model.name)))
      .catch(() => setLoaded(false));
  }, [model.name]);

  const close = () => {
    if (dirty.current) return setDiscarding(true);
    onClose();
  };

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && (discarding ? setDiscarding(false) : close());
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  const facts = [d.parameter_size, d.quantization_level, d.format?.toUpperCase(), d.family].filter(Boolean);

  return (
    <div className="modal-backdrop" onMouseDown={(e) => e.target === e.currentTarget && close()}>
      <div className="modal ms-modal" role="dialog" aria-modal="true" aria-label={`Settings for ${model.name}`}>
        <div className="ms-head">
          <div className="grow" style={{ minWidth: 0 }}>
            <div className="row gap wrap">
              <h3 className="ellipsis">{shortName(model.name)}</h3>
              {loaded && (
                <span className="state-chip loaded">
                  <i /> Loaded
                </span>
              )}
            </div>
            <div className="row gap4 wrap ms-facts">
              {facts.map((f) => (
                <span key={f} className="cap">
                  {f}
                </span>
              ))}
              <span className="muted small ellipsis" title={model.name}>
                {model.name}
              </span>
            </div>
          </div>
          <button className="icon-btn" onClick={close} title="Close (Esc)">
            <X size={16} />
          </button>
        </div>
        {discarding && (
          <div className="banner warn row gap" style={{ margin: 16 }}>
            <span className="grow">You have unsaved changes to this model's settings.</span>
            <button className="btn danger sm" onClick={onClose}>
              Discard
            </button>
            <button className="btn ghost sm" autoFocus onClick={() => setDiscarding(false)}>
              Keep editing
            </button>
          </div>
        )}
        {error && <div className="banner err" style={{ margin: 16 }}>{error}</div>}
        {!info && !error && <div className="muted pad">Loading settings…</div>}
        {info && <ModelSettings key={model.name} model={model} info={info} mlx={mlx} loaded={loaded} onDirtyChange={(v) => {
          dirty.current = v;
        }} />}
      </div>
    </div>
  );
}
