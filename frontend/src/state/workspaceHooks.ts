import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  createWorkspace,
  deleteDocument,
  deleteMessageFeedback,
  getConversationDetail,
  listConversations,
  listDocuments,
  listWorkspaces,
  reindexWorkspace,
  retryDocument,
  submitMessageFeedback,
  uploadDocumentsWithProgress,
} from "../api/client";
import type {
  ConversationDetailResponse,
  DocumentResponse,
  FeedbackRating,
  FeedbackResponse,
} from "../api/types";

export const queryKeys = {
  workspaces: ["workspaces"] as const,
  documents: (workspaceId: string) => ["documents", workspaceId] as const,
  conversations: (workspaceId: string) => ["conversations", workspaceId] as const,
  conversationDetail: (workspaceId: string, conversationId: string) =>
    ["conversation", workspaceId, conversationId] as const,
};

function hasPendingDocuments(items: DocumentResponse[] | undefined): boolean {
  if (!items) {
    return false;
  }
  return items.some((doc) => doc.status === "queued" || doc.status === "processing");
}

export function useWorkspacesQuery(enabled: boolean) {
  return useQuery({
    queryKey: queryKeys.workspaces,
    queryFn: listWorkspaces,
    enabled,
  });
}

export function useCreateWorkspaceMutation() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (name: string) => createWorkspace(name),
    onSuccess: async (created) => {
      queryClient.setQueryData(queryKeys.workspaces, (prev: unknown) => {
        if (!Array.isArray(prev)) {
          return [created];
        }
        return prev.some((w) => (w as { id?: string }).id === created.id)
          ? prev
          : [...prev, created];
      });
      await queryClient.invalidateQueries({ queryKey: queryKeys.workspaces });
    },
  });
}

export function useDocumentsQuery(workspaceId: string | null) {
  return useQuery({
    queryKey: queryKeys.documents(workspaceId ?? ""),
    queryFn: () => listDocuments(workspaceId!),
    enabled: Boolean(workspaceId),
    refetchInterval: (query) =>
      hasPendingDocuments(query.state.data?.items) ? 2000 : false,
  });
}

export function useUploadDocumentsMutation(workspaceId: string | null) {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: ({
      files,
      onProgress,
    }: {
      files: File[];
      onProgress?: (percent: number) => void;
    }) => uploadDocumentsWithProgress(workspaceId!, files, onProgress),
    onSuccess: async () => {
      if (workspaceId) {
        await queryClient.invalidateQueries({
          queryKey: queryKeys.documents(workspaceId),
        });
      }
    },
  });
}

export function useRetryDocumentMutation(workspaceId: string | null) {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (documentId: string) => retryDocument(documentId),
    onSuccess: async () => {
      if (workspaceId) {
        await queryClient.invalidateQueries({
          queryKey: queryKeys.documents(workspaceId),
        });
      }
    },
  });
}

export function useDeleteDocumentMutation(workspaceId: string | null) {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (documentId: string) => deleteDocument(documentId),
    onSuccess: async () => {
      if (workspaceId) {
        await queryClient.invalidateQueries({
          queryKey: queryKeys.documents(workspaceId),
        });
      }
    },
  });
}

export function useReindexWorkspaceMutation(workspaceId: string | null) {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: () => {
      if (!workspaceId) {
        throw new Error("Workspace is required to reindex documents.");
      }
      return reindexWorkspace(workspaceId);
    },
    onSuccess: async () => {
      if (workspaceId) {
        await queryClient.invalidateQueries({
          queryKey: queryKeys.documents(workspaceId),
        });
      }
    },
  });
}

export function useConversationsQuery(workspaceId: string | null) {
  return useQuery({
    queryKey: queryKeys.conversations(workspaceId ?? ""),
    queryFn: () => listConversations(workspaceId!),
    enabled: Boolean(workspaceId),
  });
}

export function useLoadMoreConversationsMutation(workspaceId: string | null) {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: ({ offset, limit = 50 }: { offset: number; limit?: number }) => {
      if (!workspaceId) {
        throw new Error("Workspace is required to load conversations.");
      }
      return listConversations(workspaceId, limit, offset);
    },
    onSuccess: (nextPage) => {
      if (!workspaceId) {
        return;
      }
      queryClient.setQueryData(
        queryKeys.conversations(workspaceId),
        (prev: { items?: unknown[]; total?: number | null; limit?: number | null; offset?: number | null } | undefined) => {
          const existing = Array.isArray(prev?.items) ? prev.items : [];
          const seen = new Set(existing.map((item) => (item as { id?: string }).id));
          const merged = [...existing, ...nextPage.items.filter((item) => !seen.has(item.id))];
          return {
            items: merged,
            total: nextPage.total ?? prev?.total ?? merged.length,
            limit: nextPage.limit ?? prev?.limit ?? 50,
            offset: nextPage.offset ?? 0,
          };
        },
      );
    },
  });
}

export function useConversationDetailQuery(
  workspaceId: string | null,
  conversationId: string | null,
) {
  return useQuery({
    queryKey: queryKeys.conversationDetail(workspaceId ?? "", conversationId ?? ""),
    queryFn: () => getConversationDetail(workspaceId!, conversationId!),
    enabled: Boolean(workspaceId && conversationId),
  });
}

function updateCachedMessageFeedback(
  prev: ConversationDetailResponse | undefined,
  messageId: string,
  feedback: FeedbackResponse | null,
): ConversationDetailResponse | undefined {
  if (!prev) {
    return prev;
  }
  return {
    ...prev,
    messages: prev.messages.map((msg) =>
      msg.id === messageId ? { ...msg, feedback } : msg,
    ),
  };
}

export function useSubmitMessageFeedbackMutation(
  workspaceId: string | null,
  conversationId: string | null,
) {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: ({
      messageId,
      rating,
      reason,
      targetWorkspaceId,
    }: {
      messageId: string;
      rating: FeedbackRating;
      reason?: string | null;
      targetWorkspaceId?: string | null;
      targetConversationId?: string | null;
    }) => {
      const wsId = targetWorkspaceId ?? workspaceId;
      if (!wsId) {
        throw new Error("Workspace is required to submit feedback.");
      }
      return submitMessageFeedback(wsId, messageId, { rating, reason });
    },
    onSuccess: (saved, variables) => {
      const wsId = variables.targetWorkspaceId ?? workspaceId;
      const convId = variables.targetConversationId ?? conversationId;
      if (wsId && convId) {
        queryClient.setQueryData<ConversationDetailResponse>(
          queryKeys.conversationDetail(wsId, convId),
          (prev) => updateCachedMessageFeedback(prev, saved.message_id, saved),
        );
      }
    },
  });
}

export function useDeleteMessageFeedbackMutation(
  workspaceId: string | null,
  conversationId: string | null,
) {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: ({
      messageId,
      targetWorkspaceId,
    }: {
      messageId: string;
      targetWorkspaceId?: string | null;
      targetConversationId?: string | null;
    }) => {
      const wsId = targetWorkspaceId ?? workspaceId;
      if (!wsId) {
        throw new Error("Workspace is required to withdraw feedback.");
      }
      return deleteMessageFeedback(wsId, messageId);
    },
    onSuccess: (_void, variables) => {
      const wsId = variables.targetWorkspaceId ?? workspaceId;
      const convId = variables.targetConversationId ?? conversationId;
      if (wsId && convId) {
        queryClient.setQueryData<ConversationDetailResponse>(
          queryKeys.conversationDetail(wsId, convId),
          (prev) => updateCachedMessageFeedback(prev, variables.messageId, null),
        );
      }
    },
  });
}
