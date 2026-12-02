import { useEffect, useMemo, useRef, useState } from "react";
import { ArrowUp, Brain, ImagePlus, MessageSquarePlus, PanelRight, Search, Square, Trash2, X } from "lucide-react";
import type { View } from "../App";
import { api, shortName } from "../api";
import ModelPicker from "../components/ModelPicker";
import logo from "../assets/logo.svg";
import MessageView from "../components/MessageView";
import {
  Chat as ChatT,
  deleteChat,
  editAndResend,
  newChat,
  regenerate,
  renameChat,
  selectChat,
  send,
  setChatModel,
  setChatSettings,
  stopGenerating,
  useStore,
} from "../store";

// ---------- capability cache ----------
const capCache = new Map<string, Promise<string[]>>();
function useCaps(model: string) {
  const [caps, setCaps] = useState<string[]>([]);
  useEffect(() => {
    if (!model) return setCaps([]);
    if (!capCache.has(model)) capCache.set(model, api.show(model).then((s) => s.capabilities).catch(() => []));
    let alive = true;
    capCache.get(model)!.then((c) => alive && setCaps(c));
    return () => {
      alive = false;
    };
  }, [model]);
  return caps;
}

export default function Chat({ go }: { go: (v: View) => void }) {
  const chats = useStore((s) => s.chats);
  const activeId = useStore((s) => s.activeChat);
  const models = useStore((s) => s.models);
  const modelsLoaded = useStore((s) => s.modelsLoaded);
  const [showSettings, setShowSettings] = useState(false);

  const chat = chats.find((c) => c.id === activeId) ?? null;

  useEffect(() => {
    if (!activeId && modelsLoaded && models.length) newChat();
  }, [activeId, modelsLoaded, models.length]);

  if (modelsLoaded && models.length === 0) {
    return (
      <div className="empty-hero">
        <img src={logo} alt="" />
        <h1>Welcome to Cranium</h1>
        <p className="muted">Run open models locally with llama.cpp. Start by downloading one from Hugging Face.</p>
        <button className="btn primary lg" onClick={() => go("discover")}>
          Browse models
        </button>
      </div>
    );
  }

  return (
    <div className="chat-layout">
      <ChatList chats={chats} activeId={activeId} />
      {chat ? (
        <ChatPane key={chat.id} chat={chat} go={go} showSettings={showSettings} toggleSettings={() => setShowSettings(!showSettings)} />
      ) : (
        <div className="chat-pane" />
      )}
      {chat && showSettings && <SettingsPanel chat={chat} onClose={() => setShowSettings(false)} />}
    </div>
  );
}

function ChatList({ chats, activeId }: { chats: ChatT[]; activeId: string | null }) {
  const [q, setQ] = useState("");
  const [renaming, setRenaming] = useState<string | null>(null);
  const generating = useStore((s) => s.generating);

  const groups = useMemo(() => {
    const filtered = chats
      .filter((c) => !q || c.title.toLowerCase().includes(q.toLowerCase()) || c.messages.some((m) => m.content.toLowerCase().includes(q.toLowerCase())))
      .sort((a, b) => b.updated - a.updated);
    const now = new Date();
    const startOfDay = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
    const buckets: [string, ChatT[]][] = [
      ["Today", []],
      ["Yesterday", []],
      ["Previous 7 days", []],
      ["Older", []],
    ];
    for (const c of filtered) {
      const i = c.updated >= startOfDay ? 0 : c.updated >= startOfDay - 864e5 ? 1 : c.updated >= startOfDay - 7 * 864e5 ? 2 : 3;
      buckets[i][1].push(c);
    }
    return buckets.filter(([, l]) => l.length);
  }, [chats, q]);

  return (
    <aside className="chat-list">
      <div className="chat-list-top" data-tauri-drag-region>
        <button className="btn primary block" onClick={() => newChat()}>
          <MessageSquarePlus size={16} /> New chat
        </button>
        <div className="search-box">
          <Search size={14} />
          <input placeholder="Search chats" value={q} onChange={(e) => setQ(e.target.value)} />
        </div>
      </div>
      <div className="chat-list-scroll">
        {groups.map(([label, list]) => (
          <div key={label}>
            <div className="group-label">{label}</div>
            {list.map((c) => (
              <div key={c.id} className={`chat-item ${c.id === activeId ? "on" : ""}`} onClick={() => selectChat(c.id)} onDoubleClick={() => setRenaming(c.id)}>
                {renaming === c.id ? (
                  <input
                    autoFocus
                    defaultValue={c.title}
                    onBlur={(e) => (renameChat(c.id, e.target.value || c.title), setRenaming(null))}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") (e.target as HTMLInputElement).blur();
                      if (e.key === "Escape") setRenaming(null);
                    }}
                  />
                ) : (
                  <>
                    <span className="chat-title">
                      {generating[c.id] && <i className="live-dot" />}
                      {c.title}
                    </span>
                    <button
                      className="icon-btn del"
                      title="Delete chat"
                      onClick={(e) => {
                        e.stopPropagation();
                        deleteChat(c.id);
                      }}
                    >
                      <Trash2 size={13} />
                    </button>
                  </>
                )}
              </div>
            ))}
          </div>
        ))}
        {groups.length === 0 && <div className="muted small pad">No chats yet.</div>}
      </div>
    </aside>
  );
}

const SUGGESTIONS = [
  "Explain how transformers work, simply",
  "Write a Rust function that parses a CSV line",
  "Give me 5 ideas for a weekend project",
  "What are the tradeoffs of quantizing an LLM?",
];

function ChatPane({ chat, go, showSettings, toggleSettings }: { chat: ChatT; go: (v: View) => void; showSettings: boolean; toggleSettings: () => void }) {
  const gen = useStore((s) => s.generating[chat.id]);
  const caps = useCaps(chat.model);
  const scroller = useRef<HTMLDivElement>(null);
  const stick = useRef(true);

  // Auto-scroll while the user is at the bottom.
  useEffect(() => {
    const el = scroller.current;
    if (el && stick.current) el.scrollTop = el.scrollHeight;
  });

  const onScroll = () => {
    const el = scroller.current!;
    stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
  };

  // Copy buttons inside rendered code blocks.
  const onClick = (e: React.MouseEvent) => {
    const btn = (e.target as HTMLElement).closest(".copy-code") as HTMLButtonElement | null;
    if (!btn) return;
    const code = btn.closest(".code")?.querySelector("code")?.textContent ?? "";
    navigator.clipboard.writeText(code);
    btn.textContent = "Copied";
    setTimeout(() => (btn.textContent = "Copy"), 1200);
  };

  const lastAssistant = [...chat.messages].reverse().find((m) => m.role === "assistant")?.id;

  return (
    <section className="chat-pane">
      <header className="chat-head" data-tauri-drag-region>
        <ModelPicker value={chat.model} onChange={(m) => setChatModel(chat.id, m)} onGetMore={() => go("discover")} />
        {gen && (
          <span className="status-pill">
            <i className="live-dot" />{" "}
            {gen.phase === "loading"
              ? "Loading model"
              : gen.phase === "processing"
                ? gen.progress && gen.progress.total >= 1024
                  ? `Processing prompt ${Math.floor((gen.progress.processed / gen.progress.total) * 100)}%`
                  : "Reading prompt"
                : gen.phase === "thinking"
                  ? "Thinking"
                  : "Writing"}
          </span>
        )}
        <div style={{ flex: 1 }} data-tauri-drag-region />
        <button className={`icon-btn ${showSettings ? "on" : ""}`} title="Chat settings" onClick={toggleSettings}>
          <PanelRight size={18} />
        </button>
      </header>

      <div className="messages" ref={scroller} onScroll={onScroll} onClick={onClick}>
        {chat.messages.length === 0 ? (
          <div className="chat-empty">
            <h2>{chat.model ? shortName(chat.model) : "Pick a model"}</h2>
            <div className="caps-row">
              {caps.map((c) => (
                <span key={c} className="cap">
                  {c}
                </span>
              ))}
            </div>
            <div className="suggestions">
              {SUGGESTIONS.map((s) => (
                <button key={s} className="suggestion" onClick={() => send(chat.id, s)}>
                  {s}
                </button>
              ))}
            </div>
          </div>
        ) : (
          <div className="thread">
            {chat.messages.map((m, i) => (
              <MessageView
                key={m.id}
                msg={m}
                streaming={gen?.msgId === m.id}
                phase={gen?.msgId === m.id ? gen.phase : undefined}
                progress={gen?.msgId === m.id ? gen.progress : undefined}
                since={gen?.msgId === m.id ? gen.since : undefined}
                isLast={m.id === lastAssistant && i === chat.messages.length - 1}
                onRegenerate={() => regenerate(chat.id)}
                onEdit={m.role === "user" && !gen ? (t) => editAndResend(chat.id, m.id, t) : undefined}
              />
            ))}
          </div>
        )}
      </div>

      <Composer chat={chat} caps={caps} busy={!!gen} />
    </section>
  );
}

function Composer({ chat, caps, busy }: { chat: ChatT; caps: string[]; busy: boolean }) {
  const [text, setText] = useState("");
  const [images, setImages] = useState<string[]>([]);
  const [drag, setDrag] = useState(false);
  const ta = useRef<HTMLTextAreaElement>(null);
  const file = useRef<HTMLInputElement>(null);
  const vision = caps.includes("vision");
  const thinking = caps.includes("thinking");

  useEffect(() => {
    ta.current?.focus();
  }, [chat.id]);

  // Auto-grow; re-measure when the width changes too (first layout, window resize).
  useEffect(() => {
    const el = ta.current;
    if (!el) return;
    const fit = () => {
      el.style.height = "auto";
      el.style.height = Math.min(el.scrollHeight, 260) + "px";
    };
    fit();
    let w = el.clientWidth;
    const ro = new ResizeObserver(() => {
      if (el.clientWidth !== w) {
        w = el.clientWidth;
        fit();
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [text]);

  const addFiles = async (files: FileList | File[]) => {
    const imgs = [...files].filter((f) => f.type.startsWith("image/"));
    const encoded = await Promise.all(
      imgs.map(
        (f) =>
          new Promise<string>((res) => {
            const r = new FileReader();
            r.onload = () => res(String(r.result).split(",")[1]);
            r.readAsDataURL(f);
          }),
      ),
    );
    setImages((cur) => [...cur, ...encoded]);
  };

  const submit = () => {
    if (busy || (!text.trim() && !images.length)) return;
    send(chat.id, text.trim(), images);
    setText("");
    setImages([]);
  };

  return (
    <div
      className={`composer-wrap ${drag ? "drag" : ""}`}
      onDragOver={(e) => {
        if (vision) {
          e.preventDefault();
          setDrag(true);
        }
      }}
      onDragLeave={() => setDrag(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDrag(false);
        if (vision) addFiles(e.dataTransfer.files);
      }}
    >
      <div className="composer">
        {images.length > 0 && (
          <div className="attach-row">
            {images.map((b, i) => (
              <div key={i} className="attach">
                <img src={`data:image/*;base64,${b}`} alt="" />
                <button onClick={() => setImages(images.filter((_, j) => j !== i))}>
                  <X size={12} />
                </button>
              </div>
            ))}
          </div>
        )}
        <textarea
          ref={ta}
          rows={1}
          value={text}
          placeholder={chat.model ? `Message ${shortName(chat.model)}` : "Pick a model to start"}
          onChange={(e) => setText(e.target.value)}
          onPaste={(e) => {
            if (vision && e.clipboardData.files.length) {
              e.preventDefault();
              addFiles(e.clipboardData.files);
            }
          }}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
              e.preventDefault();
              submit();
            }
          }}
        />
        <div className="composer-bar">
          {vision && (
            <>
              <button className="icon-btn" title="Attach image" onClick={() => file.current?.click()}>
                <ImagePlus size={17} />
              </button>
              <input ref={file} type="file" accept="image/*" multiple hidden onChange={(e) => e.target.files && addFiles(e.target.files)} />
            </>
          )}
          {thinking && (
            <button
              className={`chip ${chat.think === false ? "" : "on"}`}
              title="Let the model think before answering"
              onClick={() => setChatSettings(chat.id, { think: chat.think === false ? true : false })}
            >
              <Brain size={14} /> Think
            </button>
          )}
          <div style={{ flex: 1 }} />
          {busy ? (
            <button className="send stop" title="Stop" onClick={() => stopGenerating(chat.id)}>
              <Square size={14} fill="currentColor" />
            </button>
          ) : (
            <button className="send" title="Send (Enter)" disabled={!text.trim() && !images.length} onClick={submit}>
              <ArrowUp size={18} />
            </button>
          )}
        </div>
      </div>
      <div className="composer-hint muted">Enter to send · Shift+Enter for a new line{vision ? " · drop or paste images" : ""}</div>
    </div>
  );
}

function SettingsPanel({ chat, onClose }: { chat: ChatT; onClose: () => void }) {
  const o = chat.options;
  const setOpt = (k: keyof ChatT["options"], v: number | undefined) => setChatSettings(chat.id, { options: { ...o, [k]: v } });
  const num = (s: string) => (s === "" ? undefined : Number(s));

  return (
    <aside className="side-panel">
      <div className="side-head">
        <h3>Chat settings</h3>
        <button className="icon-btn" onClick={onClose}>
          <X size={16} />
        </button>
      </div>
      <label className="field">
        <span>System prompt</span>
        <textarea rows={6} value={chat.system} placeholder="You are a helpful assistant." onChange={(e) => setChatSettings(chat.id, { system: e.target.value })} />
      </label>
      <Slider label="Temperature" value={o.temperature} def={0.8} min={0} max={2} step={0.05} onChange={(v) => setOpt("temperature", v)} />
      <Slider label="Top P" value={o.top_p} def={0.95} min={0} max={1} step={0.01} onChange={(v) => setOpt("top_p", v)} />
      <Slider label="Top K" value={o.top_k} def={40} min={1} max={200} step={1} onChange={(v) => setOpt("top_k", v)} />
      <label className="field">
        <span>Context length</span>
        <select value={o.num_ctx ?? ""} onChange={(e) => setOpt("num_ctx", num(e.target.value))}>
          <option value="">Default</option>
          {[2048, 4096, 8192, 16384, 32768, 65536, 131072].map((n) => (
            <option key={n} value={n}>
              {n.toLocaleString()} tokens
            </option>
          ))}
        </select>
        <small className="muted">Changing this reloads the model.</small>
      </label>
      <label className="field">
        <span>Max response tokens</span>
        <input type="number" placeholder="Unlimited" value={o.num_predict ?? ""} onChange={(e) => setOpt("num_predict", num(e.target.value))} />
      </label>
      <label className="field">
        <span>Seed</span>
        <input type="number" placeholder="Random" value={o.seed ?? ""} onChange={(e) => setOpt("seed", num(e.target.value))} />
      </label>
      <label className="field">
        <span>Thinking</span>
        <select
          value={chat.think === null ? "" : String(chat.think)}
          onChange={(e) => setChatSettings(chat.id, { think: e.target.value === "" ? null : e.target.value === "true" })}
        >
          <option value="">Model default</option>
          <option value="true">On</option>
          <option value="false">Off</option>
        </select>
      </label>
      <button className="btn ghost sm" onClick={() => setChatSettings(chat.id, { options: {}, system: "", think: null })}>
        Reset to defaults
      </button>
    </aside>
  );
}

function Slider({
  label,
  value,
  def,
  min,
  max,
  step,
  onChange,
}: {
  label: string;
  value: number | undefined;
  def: number;
  min: number;
  max: number;
  step: number;
  onChange: (v: number | undefined) => void;
}) {
  return (
    <label className="field">
      <span className="row between">
        {label}
        <span className={value === undefined ? "muted" : ""}>
          {value ?? def}
          {value !== undefined && (
            <button className="link sm" onClick={(e) => (e.preventDefault(), onChange(undefined))}>
              reset
            </button>
          )}
        </span>
      </span>
      <input type="range" min={min} max={max} step={step} value={value ?? def} onChange={(e) => onChange(Number(e.target.value))} />
    </label>
  );
}
