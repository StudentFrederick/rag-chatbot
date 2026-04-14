export interface Conversation {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
}

export interface Message {
  id: string;
  role: "user" | "assistant";
  content: string;
  sources: Source[] | null;
  created_at: string;
}

export interface Source {
  chunk_id: string;
  filename: string;
  score: number;
}

export interface DocumentInfo {
  id: string;
  filename: string;
  format: string;
  status: "processing" | "indexed" | "failed";
  error_message: string | null;
  chunk_count: number;
  created_at: string;
  updated_at: string;
}

export interface ChatStreamEvent {
  type: "conversation_id" | "sources" | "token" | "done";
  data: string | Source[] | null;
}
