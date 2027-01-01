import type { NormalizedSource, RunChatResponse, SourceItem } from "./types";

const BASE_URL = (import.meta.env.VITE_API_BASE_URL || "http://localhost:8000").replace(/\/+$/, "");

function authHeaders(token: string): HeadersInit {
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  if (token.trim()) {
    headers.Authorization = `Bearer ${token.trim()}`;
  }
  return headers;
}

export async function createChat(token: string, title = "محادثة جديدة"): Promise<string> {
  const res = await fetch(`${BASE_URL}/chats`, {
    method: "POST",
    headers: authHeaders(token),
    body: JSON.stringify({ title }),
  });
  if (!res.ok) {
    throw new Error(`فشل إنشاء المحادثة (${res.status})`);
  }
  const data = await res.json();
  return String(data.id ?? data.chat_id);
}

export async function runChat(
  chatId: string,
  question: string,
  token: string,
): Promise<RunChatResponse> {
  const res = await fetch(`${BASE_URL}/chats/${chatId}/run`, {
    method: "POST",
    headers: authHeaders(token),
    body: JSON.stringify({ question }),
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `فشل تشغيل الاستعلام (${res.status})`);
  }
  const data = await res.json();
  return {
    chat_id: data.chat_id ?? chatId,
    answer: data.answer ?? data.response ?? "",
    sources: Array.isArray(data.sources) ? data.sources : [],
  };
}

export function normalizeSources(sources: SourceItem[]): NormalizedSource[] {
  return sources.map((src, i) => {
    const meta = src.metadata ?? {};
    const body = (src.document ?? src.text ?? meta.quote ?? "").trim();
    const isQuran =
      meta.kind === "quran" ||
      Boolean(meta.surah) ||
      /سورة|الآية|صدق الله/.test(body.slice(0, 40));

    if (isQuran) {
      const ref =
        meta.reference ||
        (meta.surah ? `${meta.surah}${meta.ayah ? `: ${meta.ayah}` : ""}` : `آية [${i + 1}]`);
      return {
        index: i + 1,
        kind: "quran",
        title: ref,
        subtitle: "القرآن الكريم",
        body,
      };
    }

    const parts = [
      meta.section,
      meta.subsection,
      meta.page !== undefined ? `ص ${meta.page}` : undefined,
    ].filter(Boolean);

    return {
      index: i + 1,
      kind: "book",
      title: meta.source || "قصص الأنبياء",
      subtitle: parts.join(" · ") || `مقطع #${meta.chunk_index ?? i + 1}`,
      body,
    };
  });
}

export async function login(username: string, password: string): Promise<string> {
  const res = await fetch(`${BASE_URL}/auth/login`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "ngrok-skip-browser-warning": "true",
    },
    body: JSON.stringify({ username, password }),
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `فشل تسجيل الدخول (${res.status})`);
  }
  const data = await res.json();
  return data.access_token ?? data.token;
}

export async function signup(username: string, password: string): Promise<void> {
  const res = await fetch(`${BASE_URL}/auth/signup`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "ngrok-skip-browser-warning": "true",
    },
    body: JSON.stringify({ username, password }),
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `فشل إنشاء الحساب (${res.status})`);
  }
}