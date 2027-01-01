export interface SourceMetadata {
  section?: string;
  subsection?: string;
  page?: number | string;
  chunk_index?: number;
  source?: string;
  surah?: string;
  ayah?: string | number;
  kind?: "quran" | "book";
  reference?: string;
  quote?: string;
}

export interface SourceItem {
  id?: string | number;
  document?: string;
  text?: string;
  metadata?: SourceMetadata;
  rerank_score?: number;
  distance?: number;
}

export interface RunChatResponse {
  chat_id?: number | string;
  answer: string;
  sources: SourceItem[];
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  sources?: SourceItem[];
}

export interface NormalizedSource {
  index: number;
  kind: "quran" | "book";
  title: string;
  subtitle: string;
  body: string;
}
