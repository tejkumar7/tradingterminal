"use client";

import { useEffect, useState } from "react";

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

export default function TerminalHome() {
  const [health, setHealth] = useState<{ mode: string; market_session: string; capital: number } | null>(null);

  useEffect(() => {
    fetch(`${API_BASE}/health`)
      .then((r) => r.json())
      .then(setHealth)
      .catch(() => setHealth(null));
  }, []);

  return (
    <main className="min-h-screen bg-[#0B0E11] p-4 font-sans text-[13px]">
      <div className="border border-[#1F262E] bg-[#111418] p-3 flex items-center justify-between">
        <span className="font-semibold text-white">IN-EQ TERMINAL (Next.js 14 Shell)</span>
        <span className="font-mono text-xs text-[#06B6D4]">
          {health ? `${health.mode} | ${health.market_session}` : "Connecting to FastAPI..."}
        </span>
      </div>
    </main>
  );
}
