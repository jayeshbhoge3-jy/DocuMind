import type { ConversationSummaryResponse } from "../api/types";

export type AppView = "dashboard" | "chat" | "documents" | "workspaces" | "settings";

export type ConversationTimeGroupLabel =
  | "Today"
  | "Yesterday"
  | "Previous 7 Days"
  | "Earlier";

export interface ConversationTimeGroup {
  label: ConversationTimeGroupLabel;
  items: ConversationSummaryResponse[];
}

const GROUP_ORDER: readonly ConversationTimeGroupLabel[] = [
  "Today",
  "Yesterday",
  "Previous 7 Days",
  "Earlier",
];

export function groupConversationsByDate(
  conversations: readonly ConversationSummaryResponse[],
  now: Date = new Date(),
): ConversationTimeGroup[] {
  const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  const startOfYesterday = new Date(now.getFullYear(), now.getMonth(), now.getDate() - 1).getTime();
  const startOfPrev7 = new Date(now.getFullYear(), now.getMonth(), now.getDate() - 7).getTime();

  const buckets: Record<ConversationTimeGroupLabel, ConversationSummaryResponse[]> = {
    Today: [],
    Yesterday: [],
    "Previous 7 Days": [],
    Earlier: [],
  };

  for (const conv of conversations) {
    const rawDate = conv.updated_at || conv.created_at;
    const ts = rawDate ? Date.parse(rawDate) : Number.NaN;
    if (Number.isNaN(ts)) {
      buckets.Earlier.push(conv);
    } else if (ts >= startOfToday) {
      buckets.Today.push(conv);
    } else if (ts >= startOfYesterday) {
      buckets.Yesterday.push(conv);
    } else if (ts >= startOfPrev7) {
      buckets["Previous 7 Days"].push(conv);
    } else {
      buckets.Earlier.push(conv);
    }
  }

  return GROUP_ORDER.filter((label) => buckets[label].length > 0).map((label) => ({
    label,
    items: buckets[label],
  }));
}
