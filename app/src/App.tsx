import { useEffect, useState } from "react";
import { Activity, Compass, Download, FlaskConical, Gauge, Library, LogOut, MessageSquare, Settings as SettingsIcon } from "lucide-react";
import { EngineInfo, Session, api, auth, inTauri, inWeb, initEngine, openUrl } from "./api";
import { isActive, loadChats, refreshModels, useStore, watchPulls } from "./store";
import Chat from "./views/Chat";
import Models from "./views/Models";
import Discover from "./views/Discover";
import Downloads from "./views/Downloads";
import Running from "./views/Running";
import Settings from "./views/Settings";
import Stats from "./views/Stats";
import Benchmark from "./views/Benchmark";
import Login from "./views/Login";

export type View = "chat" | "models" | "discover" | "downloads" | "running" | "stats" | "benchmark" | "settings";

export default function App() {
  const [view, setView] = useState<View>("chat");
  const [engine, setEngine] = useState<EngineInfo | null>(null);
  const [fatal, setFatal] = useState<string | null>(null);
  const [llamaMissing, setLlamaMissing] = useState<string | null>(null);
  // Web UI: null until checked; signed-in users skip straight to the app.
  const [session, setSession] = useState<Session | null>(null);
  const activePulls = useStore((s) => Object.values(s.pulls).filter(isActive).length);
  const running = useRunningCount(!!engine && !fatal);

  // Web links open in the user's browser, not inside the app window.
  useEffect(() => {
    if (!inTauri) return;
    const onClick = (e: MouseEvent) => {
      const a = (e.target as HTMLElement | null)?.closest?.("a[href]") as HTMLAnchorElement | null;
      if (a && /^https?:\/\//.test(a.href) && !a.href.startsWith(location.origin)) {
        e.preventDefault();
        openUrl(a.href);
      }
    };
    document.addEventListener("click", onClick);
    return () => document.removeEventListener("click", onClick);
  }, []);

  useEffect(() => {
    if (!inWeb) return;
    const out = () => setSession((s) => (s ? { ...s, authenticated: false } : s));
    window.addEventListener("cranium:signed-out", out);
    return () => window.removeEventListener("cranium:signed-out", out);
  }, []);

  useEffect(() => {
    (async () => {
      try {
        if (inWeb) {
          const s = await auth.session();
          setSession(s);
          if (!s.authenticated) return;
        }
        const e = await initEngine();
        setEngine(e);
        if (e.error) {
          setFatal(e.error);
          return;
        }
        await Promise.all([loadChats(), refreshModels()]);
        watchPulls();
        const cfg = await api.config();
        setLlamaMissing(cfg.llama_server_resolved ? null : (cfg.install_hint ?? "brew install llama.cpp"));
      } catch (err: any) {
        setFatal(`Can't reach the Cranium engine: ${err?.message ?? err}`);
      }
    })();
  }, []);

  if (inWeb && session && !session.authenticated) return <Login configured={session.configured} onDone={() => location.reload()} />;
  if (!engine) return <div className="boot">Starting Cranium…</div>;

  const nav: { id: View; icon: React.ReactNode; label: string; badge?: number }[] = [
    { id: "chat", icon: <MessageSquare size={19} />, label: "Chat" },
    { id: "models", icon: <Library size={19} />, label: "Models" },
    { id: "discover", icon: <Compass size={19} />, label: "Discover" },
    { id: "downloads", icon: <Download size={19} />, label: "Downloads", badge: activePulls },
    { id: "running", icon: <Activity size={19} />, label: "Running", badge: running },
    { id: "stats", icon: <Gauge size={19} />, label: "Stats" },
    { id: "benchmark", icon: <FlaskConical size={19} />, label: "Bench" },
  ];

  return (
    <div className="app">
      <nav className={`rail ${inWeb ? "web" : ""}`} data-tauri-drag-region>
        <div className="rail-spacer" data-tauri-drag-region />
        {nav.map((n) => (
          <button key={n.id} className={`rail-btn ${view === n.id ? "on" : ""}`} onClick={() => setView(n.id)} title={n.label}>
            {n.icon}
            <span>{n.label}</span>
            {!!n.badge && <i className="badge">{n.badge}</i>}
          </button>
        ))}
        <div style={{ flex: 1 }} data-tauri-drag-region />
        <button className={`rail-btn ${view === "settings" ? "on" : ""}`} onClick={() => setView("settings")} title="Settings">
          <SettingsIcon size={19} />
          <span>Settings</span>
        </button>
        {inWeb && (
          <button className="rail-btn" onClick={auth.logout} title="Sign out">
            <LogOut size={19} />
            <span>Sign out</span>
          </button>
        )}
      </nav>
      <main className="main">
        {fatal ? (
          <div className="fatal">
            <h2>Engine problem</h2>
            <pre>{fatal}</pre>
            <p>Check Settings, or run <code>cranium serve</code> in a terminal to see detailed logs.</p>
          </div>
        ) : (
          <>
            {llamaMissing && (
              <div className="banner warn">
                llama.cpp's <code>llama-server</code> wasn't found. Install it with <code>{llamaMissing}</code>, then restart Cranium, or set its path in
                <button className="link" onClick={() => setView("settings")}>Settings</button>.
              </div>
            )}
            {view === "chat" && <Chat go={setView} />}
            {view === "models" && <Models go={setView} />}
            {view === "discover" && <Discover go={setView} />}
            {view === "downloads" && <Downloads go={setView} />}
            {view === "running" && <Running />}
            {view === "stats" && <Stats />}
            {view === "benchmark" && <Benchmark go={setView} />}
            {view === "settings" && <Settings engine={engine} />}
          </>
        )}
      </main>
    </div>
  );
}

function useRunningCount(enabled: boolean) {
  const [n, setN] = useState(0);
  useEffect(() => {
    if (!enabled) return;
    let alive = true;
    const tick = () => api.ps().then((r) => alive && setN(r.length)).catch(() => {});
    tick();
    const t = setInterval(tick, 3000);
    return () => {
      alive = false;
      clearInterval(t);
    };
  }, [enabled]);
  return n;
}
