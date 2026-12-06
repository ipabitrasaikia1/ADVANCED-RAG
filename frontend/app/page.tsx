"use client";

import { useEffect, useState } from "react";
import { ChatWorkspace } from "@/components/ChatWorkspace";
import { LoginView } from "@/components/LoginView";
import { fetchMe } from "@/lib/api";
import type { LoginResponse, UserIdentity } from "@/lib/types";

const TOKEN_STORAGE_KEY = "counselbot_token";

export default function HomePage() {
  const [token, setToken] = useState<string | null>(null);
  const [user, setUser] = useState<UserIdentity | null>(null);
  const [checkingSession, setCheckingSession] = useState(true);

  useEffect(() => {
    let active = true;
    async function restoreSession() {
      const savedToken = window.sessionStorage.getItem(TOKEN_STORAGE_KEY);
      if (!savedToken) {
        if (active) setCheckingSession(false);
        return;
      }
      try {
        const identity = await fetchMe(savedToken);
        if (active) {
          setToken(savedToken);
          setUser(identity);
        }
      } catch {
        window.sessionStorage.removeItem(TOKEN_STORAGE_KEY);
      } finally {
        if (active) setCheckingSession(false);
      }
    }
    void restoreSession();
    return () => {
      active = false;
    };
  }, []);

  function handleLoginSuccess(data: LoginResponse) {
    window.sessionStorage.setItem(TOKEN_STORAGE_KEY, data.access_token);
    setToken(data.access_token);
    setUser(data.user);
  }

  function handleLogout() {
    window.sessionStorage.removeItem(TOKEN_STORAGE_KEY);
    setToken(null);
    setUser(null);
  }

  if (checkingSession) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-slate-50 text-sm text-slate-500">
        Loading CounselBot session...
      </div>
    );
  }

  if (!token || !user) {
    return <LoginView onLoginSuccess={handleLoginSuccess} />;
  }

  return <ChatWorkspace token={token} user={user} onLogout={handleLogout} />;
}
