import { useEffect, useState } from "react";
import { AlertTriangle, Check, Copy, ExternalLink, Globe, KeyRound, Lock, Plus, Trash2 } from "lucide-react";
import { Config, PublicCfg, PublicInfo, api, inWeb } from "../api";
import ConfirmButton from "./ConfirmButton";

const MODES: { id: PublicCfg["mode"]; name: string; blurb: string }[] = [
  { id: "tailscale", name: "Tailscale Funnel", blurb: "Stable https://<machine>.ts.net address. No router setup, works behind any network." },
  { id: "cloudflare", name: "Cloudflare Tunnel", blurb: "Instant random URL, or your own domain with a tunnel token. No router setup." },
  { id: "dyndns", name: "Dynamic DNS", blurb: "Your own hostname (DuckDNS or Cloudflare DNS) pointed at your home IP, with a Let's Encrypt certificate. Needs port 443 forwarded." },
  { id: "listener", name: "Listener only", blurb: "Just the authenticated API port — for your own reverse proxy or VPN." },
];

/** Settings → Remote access. */
export default function RemoteAccess() {
  const [info, setInfo] = useState<PublicInfo | null>(null);
  const [cfg, setCfg] = useState<PublicCfg | null>(null);
  const [dirty, setDirty] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [newKey, setNewKey] = useState<{ name: string; key: string } | null>(null);
  const [keyName, setKeyName] = useState("");

  const load = async () => {
    const [i, c] = await Promise.all([api.publicInfo(), api.config()]);
    setInfo(i);
    if (!dirty) setCfg(c.public);
  };

  useEffect(() => {
    load().catch((e) => setError(e.message));
    const t = setInterval(() => api.publicInfo().then(setInfo).catch(() => {}), 2000);
    return () => clearInterval(t);
  }, []);

  if (!cfg || !info) return null;
  const up = (patch: Partial<PublicCfg>) => {
    setCfg({ ...cfg, ...patch });
    setDirty(true);
  };

  const save = async (next: PublicCfg = cfg) => {
    setBusy(true);
    setError(null);
    try {
      const fresh: Config = await api.config();
      await api.saveConfig({ ...fresh, public: { ...next, keys: fresh.public.keys } });
      setDirty(false);
      setCfg(next);
      setTimeout(() => api.publicInfo().then(setInfo), 800);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  };

  const createKey = async () => {
    try {
      const k = await api.createKey(keyName.trim());
      setNewKey({ name: k.name, key: k.key });
      setKeyName("");
      setInfo(await api.publicInfo());
    } catch (e: any) {
      setError(e.message);
    }
  };

  const st = info.status;
  const url = st.url ?? "";
  const dot = st.state === "online" ? "on" : st.state === "error" ? "err" : st.state === "off" ? "off" : "warn";

  return (
    <section className="settings-section">
      <div className="row between">
        <h3 className="row gap">
          <Globe size={16} /> Remote access
        </h3>
        <label className="switch" title={cfg.enabled ? "Turn off" : "Turn on"}>
          <input
            type="checkbox"
            checked={cfg.enabled}
            disabled={busy}
            onChange={(e) => {
              const next = { ...cfg, enabled: e.target.checked };
              save(next);
            }}
          />
          <span />
        </label>
      </div>
      <p className="muted small">
        Serve Cranium to the internet. API clients get only the chat & embeddings endpoints, and every request needs an API key. With a web password
        set, you can also open the full Cranium app in any browser at the same address. The app itself keeps working locally without either.
      </p>

      {/* status */}
      {cfg.enabled && (
        <div className={`remote-status ${dot}`}>
          <div className="row gap">
            <i className={`dot ${dot}`} />
            <span className="strong">
              {st.state === "online"
                ? "Online"
                : st.state === "starting"
                  ? "Starting…"
                  : st.state === "action_required"
                    ? "Action needed"
                    : st.state === "error"
                      ? "Not reachable"
                      : "Off"}
            </span>
            {st.public_ip && <span className="muted small">public IP {st.public_ip}</span>}
          </div>
          {url && st.state !== "error" && (
            <div className="row gap url-row">
              <code className="grow">{url}</code>
              <CopyButton text={url} />
            </div>
          )}
          {st.action_url && (
            <a className="btn sm primary" href={st.action_url} target="_blank" rel="noreferrer">
              Allow in Tailscale <ExternalLink size={12} />
            </a>
          )}
          {st.detail && st.state !== "online" && <div className="small err">{st.detail}</div>}
          {st.notes.map((n, i) => (
            <div key={i} className="small muted row gap4 note">
              <AlertTriangle size={12} /> {n}
            </div>
          ))}
        </div>
      )}

      {/* method */}
      <div className="mode-grid">
        {MODES.map((m) => {
          const missing = (m.id === "tailscale" && !info.tailscale) || (m.id === "cloudflare" && !info.cloudflared);
          return (
            <button key={m.id} className={`mode-card ${cfg.mode === m.id ? "on" : ""}`} onClick={() => up({ mode: m.id })}>
              <div className="row between">
                <span className="strong">{m.name}</span>
                {m.id === "tailscale" && <span className="cap accent">recommended</span>}
              </div>
              <span className="muted small">{m.blurb}</span>
              {missing && <span className="small warn-text">Not installed{m.id === "cloudflare" ? " — brew install cloudflared" : " — tailscale.com/download"}</span>}
            </button>
          );
        })}
      </div>

      {cfg.mode === "tailscale" && (
        <label className="field">
          <span>Funnel HTTPS port</span>
          <select value={cfg.tailscale_https_port} onChange={(e) => up({ tailscale_https_port: Number(e.target.value) })}>
            {[8443, 10000, 443].map((p) => (
              <option key={p} value={p}>
                {p}
                {p === 443 ? " (replaces any existing Funnel on 443)" : ""}
              </option>
            ))}
          </select>
        </label>
      )}
      {cfg.mode === "cloudflare" && (
        <div className="grid2">
          <label className="field">
            <span>Tunnel token (optional)</span>
            <input type="password" placeholder="Empty = quick tunnel, random URL" value={cfg.cloudflare_tunnel_token ?? ""} onChange={(e) => up({ cloudflare_tunnel_token: e.target.value })} />
          </label>
          <label className="field">
            <span>Hostname (with a token)</span>
            <input placeholder="llm.example.com" value={cfg.cloudflare_hostname ?? ""} onChange={(e) => up({ cloudflare_hostname: e.target.value })} />
          </label>
        </div>
      )}
      {cfg.mode === "dyndns" && (
        <>
          <div className="grid2">
            <label className="field">
              <span>DNS provider</span>
              <select value={cfg.dyndns_provider} onChange={(e) => up({ dyndns_provider: e.target.value })}>
                <option value="duckdns">DuckDNS (free)</option>
                <option value="cloudflare">Cloudflare DNS</option>
              </select>
            </label>
            <label className="field">
              <span>Hostname</span>
              <input placeholder={cfg.dyndns_provider === "duckdns" ? "mybox.duckdns.org" : "llm.example.com"} value={cfg.dyndns_hostname} onChange={(e) => up({ dyndns_hostname: e.target.value })} />
            </label>
            <label className="field">
              <span>{cfg.dyndns_provider === "duckdns" ? "DuckDNS token" : "Cloudflare API token (Zone · DNS · Edit)"}</span>
              <input type="password" value={cfg.dyndns_token ?? ""} onChange={(e) => up({ dyndns_token: e.target.value })} />
            </label>
            <label className="field">
              <span>Email for certificate notices (optional)</span>
              <input type="email" value={cfg.acme_email ?? ""} onChange={(e) => up({ acme_email: e.target.value })} />
            </label>
          </div>
          <label className="row gap small">
            <input type="checkbox" checked={cfg.upnp} onChange={(e) => up({ upnp: e.target.checked })} />
            Forward port 443 on my router automatically (UPnP)
          </label>
        </>
      )}
      {cfg.mode === "listener" && (
        <label className="field">
          <span>Bind address</span>
          <select value={cfg.bind} onChange={(e) => up({ bind: e.target.value })}>
            <option value="127.0.0.1">127.0.0.1 — this machine only (behind a local proxy)</option>
            <option value="0.0.0.0">0.0.0.0 — all networks (plain HTTP!)</option>
          </select>
        </label>
      )}
      <div className="grid2">
        <label className="field">
          <span>Requests per minute, per key</span>
          <input type="number" min={0} value={cfg.rate_limit_per_min} onChange={(e) => up({ rate_limit_per_min: Number(e.target.value) })} />
        </label>
        <label className="field">
          <span>Concurrent requests, per key</span>
          <input type="number" min={0} value={cfg.max_concurrent_per_key} onChange={(e) => up({ max_concurrent_per_key: Number(e.target.value) })} />
        </label>
      </div>
      {dirty && (
        <div className="row gap end">
          <button className="btn ghost sm" onClick={() => (setDirty(false), load())}>
            Discard
          </button>
          <button className="btn primary sm" disabled={busy} onClick={() => save()}>
            {cfg.enabled ? "Apply" : "Save"}
          </button>
        </div>
      )}

      {/* web sign-in */}
      <WebAccess info={info} url={url} onChange={() => api.publicInfo().then(setInfo)} />

      {/* keys */}
      <h4 className="sub row gap4">
        <KeyRound size={13} /> API keys
      </h4>
      {newKey && (
        <div className="new-key">
          <div className="strong small">Key “{newKey.name}” — copy it now, it won't be shown again.</div>
          <div className="row gap url-row">
            <code className="grow">{newKey.key}</code>
            <CopyButton text={newKey.key} />
          </div>
          {url && (
            <pre className="codeblock example">{`curl ${url}/v1/chat/completions \\
  -H "Authorization: Bearer ${newKey.key}" \\
  -H "Content-Type: application/json" \\
  -d '{"model": "<model name>", "messages": [{"role": "user", "content": "Hello"}]}'`}</pre>
          )}
          <button className="btn ghost sm" onClick={() => setNewKey(null)}>
            Done
          </button>
        </div>
      )}
      {info.keys.map((k) => (
        <div key={k.id} className="row gap key-row">
          <KeyRound size={14} className="muted" />
          <span className="strong small">{k.name}</span>
          <code className="muted small">{k.prefix}…</code>
          <span className="muted small grow">created {new Date(k.created_at).toLocaleDateString()}</span>
          <button className="icon-btn" title="Revoke key" onClick={() => api.deleteKey(k.id).then(() => api.publicInfo().then(setInfo))}>
            <Trash2 size={14} />
          </button>
        </div>
      ))}
      {info.keys.length === 0 && <div className="muted small">No keys yet — nobody can use the public API until you create one.</div>}
      <div className="row gap">
        <input className="grow" placeholder="Key name, e.g. phone, work laptop, n8n" value={keyName} onChange={(e) => setKeyName(e.target.value)} onKeyDown={(e) => e.key === "Enter" && keyName.trim() && createKey()} />
        <button className="btn sm" disabled={!keyName.trim()} onClick={createKey}>
          <Plus size={14} /> Create key
        </button>
      </div>
      {error && <div className="banner err">{error}</div>}
    </section>
  );
}

/** Password for opening the full app in a browser at the remote-access address. */
function WebAccess({ info, url, onChange }: { info: PublicInfo; url: string; onChange: () => void }) {
  const [editing, setEditing] = useState(false);
  const [pw, setPw] = useState("");
  const [pw2, setPw2] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const set = info.web_password_set;

  const save = async (password: string | null) => {
    setBusy(true);
    setError(null);
    try {
      await api.setWebPassword(password);
      setEditing(false);
      setPw("");
      setPw2("");
      onChange();
      // Changing the password signs every browser out, this one included.
      if (inWeb) location.reload();
    } catch (e: any) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  };
  const mismatch = pw2.length > 0 && pw !== pw2;

  return (
    <>
      <h4 className="sub row gap4">
        <Lock size={13} /> Web access
      </h4>
      {set ? (
        <div className="small muted">
          Password set. {url ? <>Open <a href={url} target="_blank" rel="noreferrer">{url}</a> in a browser and sign in.</> : "Turn on remote access to sign in from a browser."}
        </div>
      ) : (
        <div className="muted small">No password — the web app is off and only API keys work. Set a password to sign in from a browser.</div>
      )}
      {editing ? (
        <div className="row gap">
          <input className="grow" type="password" autoComplete="new-password" placeholder="New password (8+ characters)" value={pw} onChange={(e) => setPw(e.target.value)} />
          <input className="grow" type="password" autoComplete="new-password" placeholder="Repeat it" value={pw2} onChange={(e) => setPw2(e.target.value)} onKeyDown={(e) => e.key === "Enter" && pw.length >= 8 && pw === pw2 && save(pw)} />
          <button className="btn ghost sm" onClick={() => (setEditing(false), setPw(""), setPw2(""), setError(null))}>
            Cancel
          </button>
          <button className="btn primary sm" disabled={busy || pw.length < 8 || pw !== pw2} onClick={() => save(pw)}>
            Save
          </button>
        </div>
      ) : (
        <div className="row gap">
          <button className="btn sm" onClick={() => setEditing(true)}>
            {set ? "Change password" : "Set password"}
          </button>
          {set && (
            <ConfirmButton
              className="btn ghost sm"
              disabled={busy}
              icon="Turn off web access"
              question="Turn off web sign-in? Every browser will be signed out."
              action="Turn off"
              onConfirm={() => save(null)}
            />
          )}
        </div>
      )}
      {mismatch && <div className="small err">The passwords don't match.</div>}
      {error && <div className="banner err">{error}</div>}
    </>
  );
}

function CopyButton({ text }: { text: string }) {
  const [done, setDone] = useState(false);
  return (
    <button
      className="icon-btn"
      title="Copy"
      onClick={() => {
        navigator.clipboard.writeText(text);
        setDone(true);
        setTimeout(() => setDone(false), 1200);
      }}
    >
      {done ? <Check size={14} /> : <Copy size={14} />}
    </button>
  );
}
