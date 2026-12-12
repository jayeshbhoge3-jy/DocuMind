import { useState, type FormEvent } from "react";
import { ApiError } from "../api/client";
import { CosmicBackdrop } from "../components/CosmicBackdrop";
import { useAuth } from "../state/useAuth";

function OrbitalMark() {
  return (
    <svg
      aria-hidden="true"
      width="18"
      height="18"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      <circle cx="12" cy="12" r="4" />
      <ellipse cx="12" cy="12" rx="10" ry="4.2" transform="rotate(-24 12 12)" />
    </svg>
  );
}

export function AuthPage() {
  const { login, register } = useAuth();
  const [mode, setMode] = useState<"login" | "register">("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  function switchMode(nextMode: "login" | "register") {
    setMode(nextMode);
    setError(null);
  }

  async function handleSubmit(event: FormEvent) {
    event.preventDefault();
    setError(null);
    setSubmitting(true);
    try {
      if (mode === "login") {
        await login(email.trim(), password);
      } else {
        await register(email.trim(), password);
      }
    } catch (err) {
      if (err instanceof ApiError) {
        setError(err.message);
      } else {
        setError("Authentication request failed. Please try again.");
      }
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <main className="auth-shell">
      <CosmicBackdrop variant="auth" />

      <div className="auth-stage">
        <section className="auth-card" aria-label="Authentication">
          <div className="auth-brand">
            <span className="auth-logo" aria-hidden="true">
              <OrbitalMark />
            </span>
            <div>
              <h1 className="auth-title">DocuMind</h1>
              <p className="auth-subtitle">
                Grounded workspace Q&amp;A over verified documents
              </p>
            </div>
          </div>

          <div className="auth-mode-tabs" role="tablist" aria-label="Authentication mode">
            <button
              type="button"
              role="tab"
              aria-selected={mode === "login"}
              className={`auth-mode-tab ${mode === "login" ? "active" : ""}`}
              onClick={() => switchMode("login")}
            >
              Sign in
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={mode === "register"}
              className={`auth-mode-tab ${mode === "register" ? "active" : ""}`}
              onClick={() => switchMode("register")}
            >
              Register
            </button>
          </div>

          <form className="auth-form" onSubmit={(e) => void handleSubmit(e)}>
            <div className="field-group">
              <label htmlFor="auth-email" className="field-label">
                Email address
              </label>
              <input
                id="auth-email"
                type="email"
                required
                autoComplete="email"
                className="input"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="you@company.com"
              />
            </div>

            <div className="field-group">
              <label htmlFor="auth-password" className="field-label">
                Password
              </label>
              <input
                id="auth-password"
                type="password"
                required
                minLength={mode === "register" ? 8 : 1}
                maxLength={128}
                autoComplete={mode === "login" ? "current-password" : "new-password"}
                className="input"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder={mode === "register" ? "At least 8 characters" : "Your password"}
              />
            </div>

            {error && (
              <div className="banner banner-error" role="alert">
                {error}
              </div>
            )}

            <button type="submit" className="btn btn-primary" disabled={submitting}>
              {submitting
                ? mode === "login"
                  ? "Signing in..."
                  : "Creating account..."
                : mode === "login"
                  ? "Sign in"
                  : "Create account"}
            </button>
          </form>

          <div className="auth-switch-row">
            <span>{mode === "login" ? "Need an account?" : "Already have an account?"}</span>
            <button
              type="button"
              className="btn btn-ghost btn-sm"
              onClick={() => switchMode(mode === "login" ? "register" : "login")}
            >
              {mode === "login" ? "Create account" : "Sign in instead"}
            </button>
          </div>
        </section>

        <div className="auth-footer-pills" aria-label="Workspace capabilities">
          <span className="auth-meta-pill">httpOnly Session</span>
          <span className="auth-meta-pill">Hybrid BM25 + Vector</span>
          <span className="auth-meta-pill">Verified Citations</span>
        </div>
      </div>
    </main>
  );
}
