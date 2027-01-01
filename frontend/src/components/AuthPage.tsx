import { useState } from "react";
import { login, signup } from "../api";

interface Props {
  onAuthSuccess: (token: string) => void;
}

export function AuthPage({ onAuthSuccess }: Props) {
  const [mode, setMode] = useState<"login" | "signup">("login");
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    setError(null);
    setLoading(true);
    try {
      if (mode === "signup") {
        await signup(username.trim(), password);
      }
      const token = await login(username.trim(), password);
      onAuthSuccess(token);
    } catch (err) {
      setError(err instanceof Error ? err.message : "حدث خطأ، حاول مرة أخرى");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="min-h-screen flex items-center justify-center bg-[#f6f4ef] p-4">
      <div className="w-full max-w-md rounded-2xl border border-[#d9d2c5] bg-white p-6 shadow-sm">
        <h1 className="text-xl font-bold text-[#0f3d32] text-center mb-1">
          قصص الأنبياء
        </h1>
        <p className="text-xs text-[#5d6d67] text-center mb-6">
          {mode === "login" ? "سجّل دخولك لبدء المحادثة" : "أنشئ حساباً جديداً"}
        </p>

        <form onSubmit={handleSubmit} className="space-y-3">
          <input
            type="text"
            required
            value={username}
            onChange={(e) => setUsername(e.target.value)}
            placeholder="اسم المستخدم"
            className="w-full rounded-xl border border-[#cfc8ba] bg-[#faf9f5] px-4 py-2.5 text-sm focus:outline-none focus:border-[#0f3d32]"
          />
          <input
            type="password"
            required
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            placeholder="كلمة المرور"
            className="w-full rounded-xl border border-[#cfc8ba] bg-[#faf9f5] px-4 py-2.5 text-sm focus:outline-none focus:border-[#0f3d32]"
          />

          {error && (
            <div className="rounded-xl border border-red-300 bg-red-50 px-3 py-2 text-xs text-red-700">
              {error}
            </div>
          )}

          <button
            type="submit"
            disabled={loading}
            className="w-full rounded-xl bg-[#0f3d32] py-2.5 text-sm font-semibold text-white hover:bg-[#165344] disabled:opacity-50 transition cursor-pointer"
          >
            {loading ? "جاري التنفيذ..." : mode === "login" ? "تسجيل الدخول" : "إنشاء حساب"}
          </button>
        </form>

        <button
          type="button"
          onClick={() => {
            setMode(mode === "login" ? "signup" : "login");
            setError(null);
          }}
          className="mt-4 w-full text-center text-xs text-[#7a5b1e] hover:underline cursor-pointer"
        >
          {mode === "login" ? "معندكش حساب؟ أنشئ حساباً جديداً" : "عندك حساب بالفعل؟ سجّل الدخول"}
        </button>
      </div>
    </div>
  );
}