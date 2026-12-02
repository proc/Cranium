import { useState } from "react";
import { auth } from "../api";
import logo from "../assets/logo.svg";

/** Browser sign-in for the web UI. */
export default function Login({ configured, onDone }: { configured: boolean; onDone: () => void }) {
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await auth.login(password);
      onDone();
    } catch (err: any) {
      setError(err.message);
      setPassword("");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="login">
      <form className="login-card" onSubmit={submit}>
        <img src={logo} alt="" />
        <h1>Cranium</h1>
        {configured ? (
          <>
            <p className="muted">Sign in to use the models on this machine.</p>
            <input type="password" autoFocus autoComplete="current-password" placeholder="Password" value={password} onChange={(e) => setPassword(e.target.value)} />
            <button className="btn primary lg" disabled={busy || !password}>
              {busy ? "Signing in…" : "Sign in"}
            </button>
          </>
        ) : (
          <p className="muted">Web access isn't set up yet. Set a password in the Cranium app under Settings → Remote access, then reload this page.</p>
        )}
        {error && <div className="banner err">{error}</div>}
      </form>
    </div>
  );
}
