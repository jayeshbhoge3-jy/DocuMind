import {
  useCallback,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from "react";
import { useQueryClient } from "@tanstack/react-query";
import {
  getCurrentUser,
  loginUser,
  logoutUser,
  registerUser,
  setUnauthorizedHandler,
} from "../api/client";
import { AuthContext } from "./useAuth";

export function AuthProvider({ children }: { children: ReactNode }) {
  const queryClient = useQueryClient();
  const [user, setUser] = useState<AuthContextValueUser>(null);
  const [isLoading, setIsLoading] = useState(true);

  const refreshSession = useCallback(async () => {
    setIsLoading(true);
    try {
      const me = await getCurrentUser();
      setUser(me);
    } catch {
      setUser(null);
    } finally {
      setIsLoading(false);
    }
  }, []);

  useEffect(() => {
    setUnauthorizedHandler(() => {
      setUser(null);
      queryClient.clear();
    });
    void refreshSession();
    return () => {
      setUnauthorizedHandler(null);
    };
  }, [queryClient, refreshSession]);

  const login = useCallback(
    async (email: string, password: string) => {
      const loggedIn = await loginUser(email, password);
      setUser(loggedIn);
      queryClient.clear();
      return loggedIn;
    },
    [queryClient],
  );

  const register = useCallback(
    async (email: string, password: string) => {
      const created = await registerUser(email, password);
      setUser(created);
      queryClient.clear();
      return created;
    },
    [queryClient],
  );

  const logout = useCallback(async () => {
    try {
      await logoutUser();
    } finally {
      setUser(null);
      queryClient.clear();
    }
  }, [queryClient]);

  const value = useMemo(
    () => ({ user, isLoading, login, register, logout, refreshSession }),
    [user, isLoading, login, register, logout, refreshSession],
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

type AuthContextValueUser = import("../api/types").UserResponse | null;
