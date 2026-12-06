"use client";

import { useState } from "react";
import { loginUser } from "@/lib/api";
import { DEMO_ACCOUNTS, type DemoAccount, type LoginResponse } from "@/lib/types";

interface LoginViewProps {
  onLoginSuccess: (data: LoginResponse) => void;
}

export function LoginView({ onLoginSuccess }: LoginViewProps) {
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("demo@123");
  const [loadingUser, setLoadingUser] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function handleLogin(user: string, pass: string) {
    setError(null);
    setLoadingUser(user);
    try {
      const data = await loginUser(user, pass);
      onLoginSuccess(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Login failed");
    } finally {
      setLoadingUser(null);
    }
  }

  function handleFormSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!username.trim()) return;
    void handleLogin(username.trim(), password);
  }

  function handleDemoClick(account: DemoAccount) {
    setUsername(account.username);
    setPassword(account.password);
    void handleLogin(account.username, account.password);
  }

  return (
    <div className="min-h-screen bg-slate-50 flex items-center justify-center p-6">
      <div className="w-full max-w-4xl grid grid-cols-1 md:grid-cols-5 gap-6 bg-white border border-slate-200 rounded-2xl shadow-sm overflow-hidden">
        {/* Left: Brand + Credentials Form */}
        <div className="md:col-span-2 bg-slate-900 text-white p-7 flex flex-col justify-between">
          <div>
            <div className="inline-flex items-center gap-2 px-2.5 py-1 rounded-full bg-slate-800 text-xs font-medium text-emerald-300 mb-4">
              Veridian Legal Hub
            </div>
            <h1 className="text-2xl font-bold tracking-tight">CounselBot</h1>
            <p className="mt-2 text-sm text-slate-300 leading-relaxed">
              Hybrid RAG, Cross-Encoder Reranking, SQL Analytics &amp; Ethical Wall Access Control.
            </p>
          </div>

          <form onSubmit={handleFormSubmit} className="mt-8 space-y-4">
            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1">Username</label>
              <input
                type="text"
                value={username}
                onChange={(e) => setUsername(e.target.value)}
                placeholder="e.g. adv.rao"
                className="w-full rounded-lg bg-slate-800 border border-slate-700 px-3 py-2 text-sm text-white placeholder-slate-400 focus:outline-none focus:ring-2 focus:ring-emerald-500"
              />
            </div>
            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1">Password</label>
              <input
                type="password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                className="w-full rounded-lg bg-slate-800 border border-slate-700 px-3 py-2 text-sm text-white focus:outline-none focus:ring-2 focus:ring-emerald-500"
              />
            </div>

            {error && (
              <div className="rounded-lg bg-red-950/70 border border-red-700 px-3 py-2 text-xs text-red-200">
                {error}
              </div>
            )}

            <button
              type="submit"
              disabled={loadingUser !== null || !username.trim()}
              className="w-full rounded-lg bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 py-2.5 text-sm font-semibold text-white transition cursor-pointer"
            >
              {loadingUser ? `Signing in as ${loadingUser}...` : "Sign In"}
            </button>
          </form>
        </div>

        {/* Right: All 8 Demo Accounts */}
        <div className="md:col-span-3 p-7">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                One-Click Demo Accounts (8 Users)
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Compare same-role pairs like <code className="font-mono">adv.rao</code> vs{" "}
                <code className="font-mono">adv.nair</code> to test ethical walls.
              </p>
            </div>
            <span className="text-[11px] font-mono bg-slate-100 text-slate-600 px-2 py-1 rounded">
              pass: demo@123
            </span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
            {DEMO_ACCOUNTS.map((acct) => (
              <button
                key={acct.username}
                type="button"
                disabled={loadingUser !== null}
                onClick={() => handleDemoClick(acct)}
                className="text-left rounded-xl border border-slate-200 hover:border-emerald-500 hover:bg-emerald-50/40 p-3 transition cursor-pointer disabled:opacity-50"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono text-sm font-semibold text-slate-900">
                    {acct.username}
                  </span>
                  <span className="text-[11px] font-medium px-2 py-0.5 rounded-full bg-slate-100 text-slate-700">
                    {acct.role}
                  </span>
                </div>
                <p className="text-xs text-slate-600 mt-1 truncate">{acct.display_name}</p>
                <div className="mt-2 flex flex-wrap gap-1">
                  {acct.matters.length === 0 ? (
                    <span className="text-[10px] px-1.5 py-0.5 rounded bg-slate-100 text-slate-500">
                      matters: none
                    </span>
                  ) : (
                    acct.matters.map((m) => (
                      <span
                        key={m}
                        className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-amber-50 border border-amber-200 text-amber-800"
                      >
                        {m === "*" ? "all (*)" : m}
                      </span>
                    ))
                  )}
                </div>
              </button>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
