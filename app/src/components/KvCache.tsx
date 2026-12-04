import { useEffect, useState } from "react";
import { Trash2 } from "lucide-react";
import { Config, KvCacheInfo, api, fmtBytes } from "../api";
import ConfirmButton from "./ConfirmButton";

/** Settings for the paged KV cache MLX models keep on disk. */
export default function KvCache({ cfg, up }: { cfg: Config; up: (patch: Partial<Config>) => void }) {
  const [info, setInfo] = useState<KvCacheInfo | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const load = () => api.kvCache().then(setInfo).catch((e) => setError(e.message));
  useEffect(() => {
    load();
  }, []);

  const what = info
    ? [info.bytes > 0 && `${fmtBytes(info.bytes)} on disk`, info.ram_bytes > 0 && `${fmtBytes(info.ram_bytes)} in loaded models' memory`].filter(Boolean).join(" and ")
    : "";

  const clear = async () => {
    if (!info) return;
    setBusy(true);
    try {
      const r = await api.clearKvCache();
      await load();
      setError(r.not_cleared?.length ? `Couldn't clear the memory cache of ${r.not_cleared.join(", ")}. Reload the model to clear it.` : null);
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
      <h3>MLX prompt cache</h3>
      <p className="muted small">
        Loaded MLX models keep recent prompts' KV caches in memory, so a prompt that starts like an earlier one only processes what's new.
      </p>
      <div className="row between">
        <span>Also save it to disk</span>
        <label className="switch">
          <input type="checkbox" checked={on} onChange={(e) => up({ kv_ssd_cache: e.target.checked })} />
          <span />
        </label>
      </div>
      <p className="muted small">
        Saves each conversation's KV cache in 256-token pages as it grows. A prompt whose beginning was seen before, even before the model was unloaded or Cranium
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
            {info.pages === 0 ? "Nothing on disk" : `${fmtBytes(info.bytes)} on disk of ${fmtBytes(info.limit_bytes)} · ${(info.pages * 256).toLocaleString()} tokens`}
            {info.ram_sequences > 0 && ` · ${fmtBytes(info.ram_bytes)} in memory (${info.ram_sequences} prompt${info.ram_sequences === 1 ? "" : "s"})`}
          </span>
          <ConfirmButton
            className="btn sm"
            disabled={busy || (info.pages === 0 && info.ram_sequences === 0)}
            title="Empty the prompt cache in loaded MLX models' memory and on disk"
            icon={
              <>
                <Trash2 size={14} /> Clear prompt cache
              </>
            }
            question={`Clear${what ? ` ${what}` : " the cache"}? Prompts seen before will be processed again.`}
            action="Clear"
            onConfirm={clear}
          />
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
