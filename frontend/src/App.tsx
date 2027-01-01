import { useMemo, useState } from "react";
import { createChat, normalizeSources, runChat } from "./api";
import { AuthPage } from "./components/AuthPage";
import { SourcesSidebar } from "./components/SourcesSidebar";
import type { ChatMessage, NormalizedSource } from "./types";

function renderCitedText(
  text: string,
  onCiteClick: (index: number) => void,
) {
  const parts = text.split(/(\[\d+\])/g);
  return parts.map((part, i) => {
    const match = part.match(/^\[(\d+)\]$/);
    if (!match) return <span key={i}>{part}</span>;
    const num = Number(match[1]);
    return (
      <button
        key={i}
        type="button"
        onClick={() => onCiteClick(num)}
        className="mx-0.5 inline-flex items-center justify-center rounded bg-[#efe4c8] px-1.5 py-0.5 text-[11px] font-bold text-[#7a5b1e] hover:bg-[#0f3d32] hover:text-white transition cursor-pointer align-baseline"
      >
        {num}
      </button>
    );
  });
}

export function App() {
  const [token, setToken] = useState(() => localStorage.getItem("rag_token") || "");
  const [chatId, setChatId] = useState(() => localStorage.getItem("rag_chat_id") || "");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [question, setQuestion] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [activeCitation, setActiveCitation] = useState<number | null>(null);

  const latestSources: NormalizedSource[] = useMemo(() => {
    for (let i = messages.length - 1; i >= 0; i--) {
      if (messages[i].role === "assistant" && messages[i].sources?.length) {
        return normalizeSources(messages[i].sources!);
      }
    }
    return [];
  }, [messages]);

  function handleTokenChange(value: string) {
    setToken(value);
    if (value) {
      localStorage.setItem("rag_token", value);
    } else {
      localStorage.removeItem("rag_token");
    }
  }

  function handleLogout() {
    handleTokenChange("");
    setChatId("");
    localStorage.removeItem("rag_chat_id");
    setMessages([]);
    setActiveCitation(null);
    setError(null);
  }

  async function handleNewChat() {
    setError(null);
    try {
      const id = await createChat(token);
      setChatId(id);
      localStorage.setItem("rag_chat_id", id);
      setMessages([]);
      setActiveCitation(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "تعذر إنشاء محادثة");
    }
  }

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    const trimmed = question.trim();
    if (!trimmed || loading) return;

    setError(null);
    setLoading(true);
    setMessages((prev) => [...prev, { id: crypto.randomUUID(), role: "user", content: trimmed }]);
    setQuestion("");

    try {
      let currentChatId = chatId;
      if (!currentChatId) {
        currentChatId = await createChat(token);
        setChatId(currentChatId);
        localStorage.setItem("rag_chat_id", currentChatId);
      }

      const result = await runChat(currentChatId, trimmed, token);
      setMessages((prev) => [
        ...prev,
        {
          id: crypto.randomUUID(),
          role: "assistant",
          content: result.answer,
          sources: result.sources,
        },
      ]);
      setActiveCitation(result.sources.length ? 1 : null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "حدث خطأ أثناء الإرسال");
    } finally {
      setLoading(false);
    }
  }

  if (!token) {
    return <AuthPage onAuthSuccess={handleTokenChange} />;
  }

  return (
    <div className="h-screen flex flex-col bg-[#f6f4ef]">
      <header className="h-16 shrink-0 border-b border-[#d9d2c5] bg-white px-4 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-3">
          <h1 className="text-base font-bold text-[#0f3d32]">اسأل عن قصص الأنبياء</h1>
          {chatId && (
            <span className="text-xs px-2 py-0.5 rounded bg-[#eef4f1] text-[#0f3d32]">
              محادثة #{chatId}
            </span>
          )}
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={handleNewChat}
            className="rounded-lg border border-[#0f3d32] px-3 py-1.5 text-xs font-semibold text-[#0f3d32] hover:bg-[#0f3d32] hover:text-white transition cursor-pointer"
          >
            محادثة جديدة
          </button>
          <button
            type="button"
            onClick={handleLogout}
            className="rounded-lg border border-red-300 px-3 py-1.5 text-xs font-semibold text-red-700 hover:bg-red-50 transition cursor-pointer"
          >
            تسجيل الخروج
          </button>
        </div>
      </header>

      <div className="flex-1 min-h-0 flex flex-col lg:flex-row">
        <main className="flex-1 min-h-0 flex flex-col">
          <div className="flex-1 overflow-y-auto p-4 sm:p-6 space-y-4">
            {messages.length === 0 && (
              <div className="max-w-xl mx-auto mt-12 text-center space-y-2">
                <p className="text-lg font-bold text-[#0f3d32]">ابدأ بسؤال عن قصص الأنبياء</p>
                <p className="text-sm text-[#5d6d67]">
                  الإجابات بتيجي مرتبطة بأرقام استشهاد [1] [2] بتفتح كروت المصادر في العمود الجانبي.
                </p>
              </div>
            )}

            {messages.map((msg) => (
              <div
                key={msg.id}
                className={`flex ${msg.role === "user" ? "justify-start" : "justify-end"}`}
              >
                <div
                  className={`max-w-2xl rounded-2xl px-4 py-3 text-sm leading-7 whitespace-pre-wrap ${
                    msg.role === "user"
                      ? "bg-[#0f3d32] text-[#f9f7f2]"
                      : "bg-white border border-[#dfd8ca] text-[#182621]"
                  }`}
                >
                  {msg.role === "assistant"
                    ? renderCitedText(msg.content, (idx) => setActiveCitation(idx))
                    : msg.content}
                </div>
              </div>
            ))}

            {loading && (
              <div className="text-xs text-[#5d6d67] pr-2">جاري البحث واستخراج المصادر...</div>
            )}

            {error && (
              <div className="rounded-xl border border-red-300 bg-red-50 px-4 py-2.5 text-xs text-red-700">
                {error}
              </div>
            )}
          </div>

          <form
            onSubmit={handleSubmit}
            className="border-t border-[#d9d2c5] bg-white p-3 sm:p-4 flex items-center gap-2"
          >
            <input
              type="text"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder="اكتب سؤالك..."
              className="flex-1 rounded-xl border border-[#cfc8ba] bg-[#faf9f5] px-4 py-2.5 text-sm focus:outline-none focus:border-[#0f3d32]"
            />
            <button
              type="submit"
              disabled={loading || !question.trim()}
              className="rounded-xl bg-[#0f3d32] px-5 py-2.5 text-sm font-semibold text-white hover:bg-[#165344] disabled:opacity-50 transition cursor-pointer"
            >
              اسأل
            </button>
          </form>
        </main>

        <SourcesSidebar
          sources={latestSources}
          activeIndex={activeCitation}
          onSelect={setActiveCitation}
        />
      </div>
    </div>
  );
}

export default App;