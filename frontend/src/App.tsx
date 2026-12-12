import { Navigate, Route, Routes } from "react-router-dom";
import { AuthPage } from "./pages/AuthPage";
import { WorkspacePage } from "./pages/WorkspacePage";
import { useAuth } from "./state/useAuth";

export function App() {
  const { user, isLoading } = useAuth();

  if (isLoading) {
    return (
      <main className="auth-shell">
        <div style={{ color: "var(--text-secondary)", fontSize: "14px" }}>
          Verifying session...
        </div>
      </main>
    );
  }

  return (
    <Routes>
      <Route
        path="/login"
        element={user ? <Navigate to="/" replace /> : <AuthPage />}
      />
      <Route
        path="/"
        element={user ? <WorkspacePage activeView="chat" /> : <Navigate to="/login" replace />}
      />
      <Route
        path="/dashboard"
        element={user ? <WorkspacePage activeView="dashboard" /> : <Navigate to="/login" replace />}
      />
      <Route
        path="/documents"
        element={user ? <WorkspacePage activeView="documents" /> : <Navigate to="/login" replace />}
      />
      <Route
        path="/workspaces"
        element={
          user ? <WorkspacePage activeView="workspaces" /> : <Navigate to="/login" replace />
        }
      />
      <Route
        path="/settings"
        element={user ? <WorkspacePage activeView="settings" /> : <Navigate to="/login" replace />}
      />
      <Route path="*" element={<Navigate to={user ? "/" : "/login"} replace />} />
    </Routes>
  );
}

export default App;
