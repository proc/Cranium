import { useEffect, useState } from "react";
import { Trash2 } from "lucide-react";
import { Config, KvCacheInfo, api, fmtBytes } from "../api";

/** Settings for the paged KV cache MLX models keep on disk. */
export default function KvCache({ cfg, up }: { cfg: Config; up: (patch: Partial<Config>) => void }) {
  const [info, setInfo] = useState<KvCacheInfo | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const load = () => api.kvCache().then(setInfo).catch((e) => setError(e.message));
  useEffect(() => {
    load();
  }, []);

  const clear = async () => {
    if (!info || !confirm(`Delete the KV cache on disk (${fmtBytes(info.bytes)})? Prompts seen before will be processed again.`)) return;
    setBusy(true);
    try {
      await api.clearKvCache();
      await load();
      setError(null);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  };

  const on = cfg.kv_ssd_cache ?? true;
  const gb = cfg.kv_ssd_cache_gb ?? 0;
  const sizes = [4, 8, 16, 32, 64, 128];

  return (
    <section className="settings-section">
      <div className="row between">
        <h3>KV cache on disk (MLX)</h3>
        <label className="switch">
          <input type="checkbox" checked={on} onChange={(e) => up({ kv_ssd_cache: e.target.checked })} />
          <span />
        </label>
      </div>
      <p className="muted small">
        Saves each conversation's KV cache to disk in 256-token pages as it grows. A prompt whose beginning was seen before, even before the model was unloaded or Cranium
        restarted, is read back instead of processed again. Conversations that start the same way share pages.
      </p>
      {on && (
        <label className="field">
          <span>Size limit</span>
          <select value={sizes.includes(gb) || gb === 0 ? gb : "custom"} onChange={(e) => up({ kv_ssd_cache_gb: Number(e.target.value) })}>
            <option value={0}>Automatic{info?.automatic ? ` (${fmtBytes(info.limit_bytes)})` : ""}</option>
            {sizes.map((n) => (
              <option key={n} value={n}>
                {n} GB
              </option>
            ))}
            {!sizes.includes(gb) && gb !== 0 && <option value="custom">{gb} GB</option>}
          </select>
          <small className="muted">The least recently used pages are removed first. Automatic is a fifth of the free disk space, between 2 and 32 GB.</small>
        </label>
      )}
      {info && (
        <div className="row gap wrap">
          <span className="small">
            {info.pages === 0 ? "Nothing cached yet" : `${fmtBytes(info.bytes)} used of ${fmtBytes(info.limit_bytes)} · ${(info.pages * 256).toLocaleString()} tokens`}
          </span>
          {info.pages > 0 && (
            <button className="btn sm" disabled={busy} onClick={clear}>
              <Trash2 size={14} /> Clear
            </button>
          )}
        </div>
      )}
      {info && info.models.length > 1 && (
        <p className="muted small">
          {info.models.map((m) => `${m.model.split("/").slice(-1)[0]} ${fmtBytes(m.bytes)}`).join(" · ")}
        </p>
      )}
      {error && <p className="err small">{error}</p>}
    </section>
  );
}
