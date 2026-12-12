/* Canonical TypeScript contracts mapped 1:1 to FastAPI schemas and Slice 7.2 SSE events. */

export interface UserResponse {
  id: string;
  email: string;
  status: string;
  created_at: string;
}

export interface WorkspaceResponse {
  id: string;
  owner_id: string;
  name: string;
  index_version: number;
  role: string;
  created_at: string;
}

export interface DocumentResponse {
  id: string;
  workspace_id: string;
  kind: string;
  filename: string | null;
  size_bytes: number | null;
  status: string;
  stage: string | null;
  error_code: string | null;
  error_detail: string | null;
  created_at: string;
}

export interface DocumentUploadItemResponse {
  document_id: string;
  job_id: string;
  filename: string;
  kind: string;
  size_bytes: number;
  status: string;
}

export interface DocumentUploadErrorItem {
  filename: string;
  code: string;
  message: string;
}

export interface DocumentUploadBatchResponse {
  documents: DocumentUploadItemResponse[];
  errors: DocumentUploadErrorItem[];
}

export interface DocumentListResponse {
  items: DocumentResponse[];
  total: number;
  limit: number;
  offset: number;
}

export interface DocumentDownloadResponse {
  url: string;
  expires_in_seconds: number;
  filename: string | null;
}

export interface DocumentDeleteResponse {
  document_id: string;
  job_id: string;
  status: string;
}

export interface WorkspaceReindexResponse {
  workspace_id: string;
  queued_documents: number;
  job_ids: string[];
}

export interface CitationResponse {
  citation_index: number;
  chunk_id: string;
  document_id: string;
  filename: string | null;
  source_url: string | null;
  page: number | null;
  heading: string | null;
}

export interface ConversationSummaryResponse {
  id: string;
  workspace_id: string;
  title: string | null;
  message_count: number;
  snapshot_max_seq: number;
  created_at: string;
  updated_at: string;
}

export interface ConversationListResponse {
  items: ConversationSummaryResponse[];
  total?: number | null;
  limit?: number | null;
  offset?: number | null;
}

export type FeedbackRating = "up" | "down";

export interface FeedbackResponse {
  id: string;
  message_id: string;
  rating: FeedbackRating;
  reason: string | null;
  created_at: string;
}

export interface FeedbackRequest {
  rating: FeedbackRating;
  reason?: string | null;
}

export interface MessageResponse {
  id: string;
  seq: number;
  role: "user" | "assistant" | string;
  content: string;
  citations: CitationResponse[];
  prompt_tokens: number | null;
  completion_tokens: number | null;
  prompt_version: string | null;
  pipeline_version: string | null;
  created_at: string;
  feedback?: FeedbackResponse | null;
}

export interface ConversationDetailResponse {
  id: string;
  workspace_id: string;
  title: string | null;
  snapshot_max_seq: number;
  messages: MessageResponse[];
  created_at: string;
  updated_at: string;
}

export interface ChatRequest {
  question: string;
  conversation_id?: string | null;
}

export interface ErrorEnvelope {
  error: {
    code: string;
    message: string;
    request_id?: string;
  };
}

export type ChatStreamStage = "rewriting" | "retrieving" | "reranking" | "generating";

export interface StreamMetaEvent {
  request_id: string;
  mode: string;
}

export interface StreamStatusEvent {
  stage: ChatStreamStage;
}

export interface StreamTokenEvent {
  text: string;
}

export interface StreamCitationsEvent {
  citations: CitationResponse[];
  warnings: string[];
  insufficient_evidence: boolean;
  final_answer?: string | null;
}

export interface StreamErrorEvent {
  code: string;
  message: string;
  retry_after?: number | null;
}

export interface StreamDoneEvent {
  conversation_id: string;
  message_id: string;
  snapshot_max_seq: number;
  prompt_version: string;
  pipeline_version: string;
  latency_ms: number;
}

export interface HealthCheckDependency {
  status: string;
  latency_ms?: number;
  provider?: string;
  model?: string;
  error?: string;
}

export interface HealthReadyResponse {
  status: string;
  checks: Record<string, HealthCheckDependency>;
}

export type ParsedSseEvent =
  | { event: "meta"; data: StreamMetaEvent }
  | { event: "status"; data: StreamStatusEvent }
  | { event: "token"; data: StreamTokenEvent }
  | { event: "citations"; data: StreamCitationsEvent }
  | { event: "error"; data: StreamErrorEvent }
  | { event: "done"; data: StreamDoneEvent };
