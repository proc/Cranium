import { useState } from "react";

/**
 * An icon button that asks inline before acting. The desktop webview has no
 * window.confirm/alert (they silently return false / do nothing), so don't use those.
 */
export default function ConfirmButton({
  title,
  icon,
  question,
  action,
  skip,
  className = "icon-btn",
  disabled,
  onConfirm,
}: {
  title?: string;
  /** What the trigger button shows: an icon, or icon and text. */
  icon: React.ReactNode;
  question: string;
  /** Label on the confirming button, e.g. "Delete". */
  action: string;
  /** Act without asking (e.g. there's little to lose). */
  skip?: boolean;
  /** Trigger button classes; an icon button by default. */
  className?: string;
  disabled?: boolean;
  onConfirm: () => Promise<unknown> | void;
}) {
  const [asking, setAsking] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const run = async () => {
    setBusy(true);
    setError(null);
    try {
      await onConfirm();
      setAsking(false);
    } catch (e: any) {
      setError(e?.message ?? String(e));
      setAsking(true);
    } finally {
      setBusy(false);
    }
  };

  if (!asking)
    return (
      <button className={className} title={title} disabled={busy || disabled} onClick={() => (skip ? run() : setAsking(true))}>
        {icon}
      </button>
    );

  return (
    <div className="row gap4 wrap" style={{ justifyContent: "flex-end" }}>
      <span className={`small ${error ? "err" : ""}`}>{error ?? question}</span>
      <button className="btn danger sm" disabled={busy} onClick={run}>
        {action}
      </button>
      <button className="btn ghost sm" disabled={busy} onClick={() => (setAsking(false), setError(null))}>
        Keep
      </button>
    </div>
  );
}
