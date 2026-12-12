import type {
  ConversationDetailResponse,
  ConversationListResponse,
  DocumentDeleteResponse,
  DocumentDownloadResponse,
  DocumentListResponse,
  DocumentUploadBatchResponse,
  DocumentUploadItemResponse,
  ErrorEnvelope,
  FeedbackRequest,
  FeedbackResponse,
  HealthReadyResponse,
  UserResponse,
  WorkspaceReindexResponse,
  WorkspaceResponse,
} from "./types";

const RAW_API_BASE = (import.meta.env.VITE_API_BASE_URL ?? "").trim().replace(/\/+$/, "");

export function apiUrl(path: string): string {
  const normalized = path.startsWith("/") ? path : `/${path}`;
  return `${RAW_API_BASE}/api/v1${normalized}`;
}

export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly requestId: string;
  readonly retryAfter: number | null;

  constructor(
    status: number,
    code: string,
    message: string,
    requestId = "",
    retryAfter: number | null = null,
  ) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.requestId = requestId;
    this.retryAfter = retryAfter;
  }
}

export function parseRetryAfterHeader(value: string | null): number | null {
  if (!value) {
    return null;
  }
  const trimmed = value.trim();
  if (/^\d+$/.test(trimmed)) {
    const parsed = Number.parseInt(trimmed, 10);
    return parsed >= 1 ? parsed : 1;
  }
  return null;
}

export function extractErrorFromBody(
  status: number,
  body: unknown,
  retryAfterHeader: string | null,
): ApiError {
  const retryAfter = parseRetryAfterHeader(retryAfterHeader);

  if (body && typeof body === "object") {
    const maybeEnv = body as Partial<ErrorEnvelope>;
    if (maybeEnv.error && typeof maybeEnv.error === "object") {
      const code =
        typeof maybeEnv.error.code === "string" ? maybeEnv.error.code : `HTTP_${status}`;
      const msg =
        typeof maybeEnv.error.message === "string"
          ? maybeEnv.error.message
          : `Request failed with status ${status}.`;
      const requestId =
        typeof maybeEnv.error.request_id === "string" ? maybeEnv.error.request_id : "";
      return new ApiError(status, code, msg, requestId, retryAfter);
    }

    const maybeDetail = (body as { detail?: unknown }).detail;
    if (Array.isArray(maybeDetail) && maybeDetail.length > 0) {
      const first = maybeDetail[0] as { msg?: unknown };
      const msg =
        typeof first?.msg === "string" ? first.msg : "Request validation failed.";
      return new ApiError(status, "VALIDATION_ERROR", msg, "", retryAfter);
    }
    if (typeof maybeDetail === "string" && maybeDetail.trim()) {
      return new ApiError(status, "VALIDATION_ERROR", maybeDetail, "", retryAfter);
    }
  }

  return new ApiError(
    status,
    `HTTP_${status}`,
    `Request failed with status ${status}.`,
    "",
    retryAfter,
  );
}

export async function parseApiErrorResponse(response: Response): Promise<ApiError> {
  const retryHeader = response.headers.get("retry-after");
  let body: unknown = null;
  try {
    const text = await response.text();
    body = text ? (JSON.parse(text) as unknown) : null;
  } catch {
    body = null;
  }
  return extractErrorFromBody(response.status, body, retryHeader);
}

type UnauthorizedHandler = () => void;
let onUnauthorizedHandler: UnauthorizedHandler | null = null;

export function setUnauthorizedHandler(handler: UnauthorizedHandler | null): void {
  onUnauthorizedHandler = handler;
}

export async function requestJson<T>(
  path: string,
  init: RequestInit = {},
): Promise<T> {
  const headers = new Headers(init.headers);
  if (init.body && !(init.body instanceof FormData) && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  const response = await fetch(apiUrl(path), {
    ...init,
    credentials: "include",
    headers,
  });

  if (!response.ok) {
    const err = await parseApiErrorResponse(response);
    if (response.status === 401 && onUnauthorizedHandler) {
      onUnauthorizedHandler();
    }
    throw err;
  }

  if (response.status === 204) {
    return undefined as T;
  }

  return (await response.json()) as T;
}

export async function getCurrentUser(): Promise<UserResponse> {
  return requestJson<UserResponse>("/auth/me", { method: "GET" });
}

export async function registerUser(email: string, password: string): Promise<UserResponse> {
  return requestJson<UserResponse>("/auth/register", {
    method: "POST",
    body: JSON.stringify({ email, password }),
  });
}

export async function loginUser(email: string, password: string): Promise<UserResponse> {
  return requestJson<UserResponse>("/auth/login", {
    method: "POST",
    body: JSON.stringify({ email, password }),
  });
}

export async function logoutUser(): Promise<void> {
  return requestJson<void>("/auth/logout", { method: "POST" });
}

export async function listWorkspaces(): Promise<WorkspaceResponse[]> {
  return requestJson<WorkspaceResponse[]>("/workspaces", { method: "GET" });
}

export async function createWorkspace(name: string): Promise<WorkspaceResponse> {
  return requestJson<WorkspaceResponse>("/workspaces", {
    method: "POST",
    body: JSON.stringify({ name }),
  });
}

export async function listDocuments(
  workspaceId: string,
  limit = 100,
  offset = 0,
): Promise<DocumentListResponse> {
  return requestJson<DocumentListResponse>(
    `/workspaces/${workspaceId}/documents?limit=${limit}&offset=${offset}`,
    { method: "GET" },
  );
}

export function uploadDocumentsWithProgress(
  workspaceId: string,
  files: File[],
  onProgress?: (percent: number) => void,
): Promise<DocumentUploadBatchResponse> {
  return new Promise((resolve, reject) => {
    const formData = new FormData();
    for (const file of files) {
      formData.append("files", file);
    }

    const xhr = new XMLHttpRequest();
    xhr.open("POST", apiUrl(`/workspaces/${workspaceId}/documents`));
    xhr.withCredentials = true;

    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable && onProgress) {
        const pct = Math.min(100, Math.round((event.loaded / event.total) * 100));
        onProgress(pct);
      }
    };

    xhr.onload = () => {
      let body: unknown = null;
      try {
        body = xhr.responseText ? (JSON.parse(xhr.responseText) as unknown) : null;
      } catch {
        body = null;
      }
      if (xhr.status >= 200 && xhr.status < 300) {
        onProgress?.(100);
        resolve(body as DocumentUploadBatchResponse);
        return;
      }
      const err = extractErrorFromBody(
        xhr.status,
        body,
        xhr.getResponseHeader("retry-after"),
      );
      if (xhr.status === 401 && onUnauthorizedHandler) {
        onUnauthorizedHandler();
      }
      reject(err);
    };

    xhr.onerror = () => {
      reject(new ApiError(0, "NETWORK_ERROR", "Network error during document upload."));
    };

    xhr.send(formData);
  });
}

export async function retryDocument(documentId: string): Promise<DocumentUploadItemResponse> {
  return requestJson<DocumentUploadItemResponse>(`/documents/${documentId}/retry`, {
    method: "POST",
  });
}

export async function deleteDocument(documentId: string): Promise<DocumentDeleteResponse> {
  return requestJson<DocumentDeleteResponse>(`/documents/${documentId}`, {
    method: "DELETE",
  });
}

export async function reindexWorkspace(workspaceId: string): Promise<WorkspaceReindexResponse> {
  return requestJson<WorkspaceReindexResponse>(`/workspaces/${workspaceId}/reindex`, {
    method: "POST",
  });
}

export async function getDocumentDownloadUrl(
  documentId: string,
): Promise<DocumentDownloadResponse> {
  return requestJson<DocumentDownloadResponse>(`/documents/${documentId}/file`, {
    method: "GET",
  });
}

export async function listConversations(
  workspaceId: string,
  limit = 50,
  offset = 0,
): Promise<ConversationListResponse> {
  return requestJson<ConversationListResponse>(
    `/workspaces/${workspaceId}/conversations?limit=${limit}&offset=${offset}`,
    { method: "GET" },
  );
}

export async function getConversationDetail(
  workspaceId: string,
  conversationId: string,
): Promise<ConversationDetailResponse> {
  return requestJson<ConversationDetailResponse>(
    `/workspaces/${workspaceId}/conversations/${conversationId}`,
    { method: "GET" },
  );
}

export async function submitMessageFeedback(
  workspaceId: string,
  messageId: string,
  payload: FeedbackRequest,
): Promise<FeedbackResponse> {
  const body: FeedbackRequest =
    payload.reason !== undefined
      ? { rating: payload.rating, reason: payload.reason }
      : { rating: payload.rating };
  return requestJson<FeedbackResponse>(
    `/workspaces/${workspaceId}/messages/${messageId}/feedback`,
    {
      method: "POST",
      body: JSON.stringify(body),
    },
  );
}

export async function deleteMessageFeedback(
  workspaceId: string,
  messageId: string,
): Promise<void> {
  return requestJson<void>(`/workspaces/${workspaceId}/messages/${messageId}/feedback`, {
    method: "DELETE",
  });
}

export async function getReadinessHealth(): Promise<HealthReadyResponse> {
  const response = await fetch(apiUrl("/health/ready"), {
    method: "GET",
    credentials: "include",
  });

  let body: unknown = null;
  try {
    const text = await response.text();
    body = text ? (JSON.parse(text) as unknown) : null;
  } catch {
    body = null;
  }

  if (
    body &&
    typeof body === "object" &&
    "status" in body &&
    "checks" in body &&
    typeof (body as { checks: unknown }).checks === "object" &&
    (body as { checks: unknown }).checks !== null
  ) {
    return body as HealthReadyResponse;
  }

  if (!response.ok) {
    throw extractErrorFromBody(
      response.status,
      body,
      response.headers.get("retry-after"),
    );
  }

  throw new ApiError(response.status, "INVALID_HEALTH_RESPONSE", "Unexpected health response.");
}
