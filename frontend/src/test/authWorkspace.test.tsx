import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import App from "../App";
import { AuthProvider } from "../state/authContext";

function renderApp() {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter initialEntries={["/"]}>
        <AuthProvider>
          <App />
        </AuthProvider>
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

describe("Authentication and Workspace State", () => {
  it("hydrates session from /auth/me, supports login/logout and switching/creating workspaces", async () => {
    const user = userEvent.setup();
    const workspaceList = [
      {
        id: "ws-1",
        owner_id: "u1",
        name: "Engineering",
        index_version: 1,
        role: "owner",
        created_at: "2026-12-05T00:00:00Z",
      },
    ];
    const fetchMock = vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      const method = init?.method ?? "GET";

      if (url === "/api/v1/auth/me" && method === "GET") {
        return new Response(JSON.stringify({ error: { code: "UNAUTHORIZED", message: "No" } }), {
          status: 401,
        });
      }
      if (url === "/api/v1/auth/login" && method === "POST") {
        return new Response(
          JSON.stringify({
            id: "u1",
            email: "alice@example.com",
            status: "active",
            created_at: "2026-12-05T00:00:00Z",
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url === "/api/v1/workspaces" && method === "GET") {
        return new Response(JSON.stringify(workspaceList), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url === "/api/v1/workspaces" && method === "POST") {
        const created = {
          id: "ws-2",
          owner_id: "u1",
          name: "Legal",
          index_version: 1,
          role: "owner",
          created_at: "2026-12-05T00:00:00Z",
        };
        workspaceList.push(created);
        return new Response(JSON.stringify(created), {
          status: 201,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.includes("/documents") && method === "GET") {
        return new Response(JSON.stringify({ items: [], total: 0, limit: 100, offset: 0 }), {
          status: 200,
        });
      }
      if (url.includes("/conversations") && method === "GET") {
        return new Response(JSON.stringify({ items: [] }), { status: 200 });
      }
      if (url === "/api/v1/auth/logout" && method === "POST") {
        return new Response(null, { status: 204 });
      }
      return new Response("{}", { status: 200 });
    });

    renderApp();

    // Wait for /auth/me 401 -> Login view rendered
    await screen.findByRole("button", { name: "Sign in" });
    expect(window.localStorage.length).toBe(0);
    expect(window.sessionStorage.length).toBe(0);

    await user.type(screen.getByLabelText("Email address"), "alice@example.com");
    await user.type(screen.getByLabelText("Password"), "strong-password-123");
    await user.click(screen.getByRole("button", { name: "Sign in" }));

    await screen.findByText("alice@example.com");
    await waitFor(() => {
      expect(screen.getByLabelText("Active workspace")).toHaveValue("ws-1");
    });

    // Verify creating a second workspace switches selection
    await user.click(screen.getByRole("button", { name: "+ New" }));
    await user.type(screen.getByLabelText("New workspace name"), "Legal");
    await user.click(screen.getByRole("button", { name: "Create" }));
    await waitFor(() => {
      expect(screen.getByLabelText("Active workspace")).toHaveValue("ws-2");
    });

    // Verify all authenticated calls send credentials: "include"
    expect(fetchMock).toHaveBeenCalledWith(
      "/api/v1/auth/login",
      expect.objectContaining({ credentials: "include" }),
    );

    // Log out clears user back to login view
    await user.click(screen.getByRole("button", { name: "Log out" }));
    await waitFor(() => {
      expect(screen.getByRole("button", { name: "Sign in" })).toBeInTheDocument();
    });
  });
});
