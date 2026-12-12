import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import * as apiClient from "../api/client";
import { DocumentsPanel } from "../components/DocumentsPanel";

function renderDocuments(wsId: string) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(
    <QueryClientProvider client={client}>
      <DocumentsPanel workspaceId={wsId} />
    </QueryClientProvider>,
  );
}

describe("DocumentsPanel", () => {
  it("renders status badges, failed extraction details, retry, delete, and multi-file upload errors", async () => {
    const user = userEvent.setup();

    vi.spyOn(apiClient, "listDocuments").mockResolvedValue({
      total: 2,
      limit: 100,
      offset: 0,
      items: [
        {
          id: "doc-ok",
          workspace_id: "ws-1",
          kind: "pdf",
          filename: "policy.pdf",
          size_bytes: 20480,
          status: "indexed",
          stage: "completed",
          error_code: null,
          error_detail: null,
          created_at: "2026-12-05T00:00:00Z",
        },
        {
          id: "doc-fail",
          workspace_id: "ws-1",
          kind: "pdf",
          filename: "scanned.pdf",
          size_bytes: 10240,
          status: "failed",
          stage: "extracting",
          error_code: "NO_TEXT_LAYER",
          error_detail: "PDF appears scanned without extractable text.",
          created_at: "2026-12-05T00:00:00Z",
        },
      ],
    });

    const retrySpy = vi.spyOn(apiClient, "retryDocument").mockResolvedValue({
      document_id: "doc-fail",
      job_id: "job-2",
      filename: "scanned.pdf",
      kind: "pdf",
      size_bytes: 10240,
      status: "queued",
    });

    const deleteSpy = vi.spyOn(apiClient, "deleteDocument").mockResolvedValue({
      document_id: "doc-ok",
      job_id: "job-del",
      status: "deleted",
    });

    const uploadSpy = vi
      .spyOn(apiClient, "uploadDocumentsWithProgress")
      .mockImplementation(async (_wsId, _files, onProgress) => {
        onProgress?.(50);
        return {
          documents: [
            {
              document_id: "doc-new",
              job_id: "job-3",
              filename: "guide.docx",
              kind: "docx",
              size_bytes: 1200,
              status: "queued",
            },
          ],
          errors: [
            {
              filename: "malware.exe",
              code: "UNSUPPORTED_FILE_TYPE",
              message: "Only PDF and DOCX files are supported.",
            },
          ],
        };
      });

    renderDocuments("ws-1");

    await screen.findByText("policy.pdf");
    expect(screen.getByText("NO_TEXT_LAYER:")).toBeInTheDocument();
    expect(screen.getByText(/PDF appears scanned/)).toBeInTheDocument();

    // Retry failed document
    await user.click(screen.getByRole("button", { name: "Retry" }));
    expect(retrySpy).toHaveBeenCalledWith("doc-fail");
    expect(await screen.findByRole("status")).toHaveTextContent("Queued retry for scanned.pdf.");

    // Delete requires inline confirmation before calling deleteDocument
    const deleteButtons = screen.getAllByRole("button", { name: "Delete" });
    await user.click(deleteButtons[0]!);
    expect(deleteSpy).not.toHaveBeenCalled();

    // Cancel aborts deletion without API call
    await user.click(screen.getByRole("button", { name: "Cancel" }));
    expect(deleteSpy).not.toHaveBeenCalled();

    // Confirm triggers deleteDocument
    await user.click(screen.getAllByRole("button", { name: "Delete" })[0]!);
    await user.click(screen.getByRole("button", { name: "Confirm delete" }));
    expect(deleteSpy).toHaveBeenCalledWith("doc-ok");
    expect(await screen.findByRole("status")).toHaveTextContent("Deleted policy.pdf.");

    // Multi-file upload displays partial rejection banner
    const input = screen.getByLabelText("Upload PDF or DOCX documents") as HTMLInputElement;
    const f1 = new File(["docx bytes"], "guide.docx", {
      type: "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    });
    const f2 = new File(["bad"], "malware.exe", { type: "application/octet-stream" });
    await user.upload(input, [f1, f2]);

    await waitFor(() => {
      expect(uploadSpy).toHaveBeenCalledTimes(1);
    });
    expect(screen.getByText(/UNSUPPORTED_FILE_TYPE/)).toBeInTheDocument();
  });

  it("supports workspace reindex with loading, success, and error states", async () => {
    const user = userEvent.setup();

    vi.spyOn(apiClient, "listDocuments").mockResolvedValue({
      total: 1,
      limit: 100,
      offset: 0,
      items: [
        {
          id: "doc-1",
          workspace_id: "ws-1",
          kind: "pdf",
          filename: "manual.pdf",
          size_bytes: 1024,
          status: "indexed",
          stage: "completed",
          error_code: null,
          error_detail: null,
          created_at: "2026-12-05T00:00:00Z",
        },
      ],
    });

    let resolveReindex!: (value: { workspace_id: string; queued_documents: number; job_ids: string[] }) => void;
    const reindexSpy = vi
      .spyOn(apiClient, "reindexWorkspace")
      .mockImplementationOnce(
        () =>
          new Promise((resolve) => {
            resolveReindex = resolve;
          }),
      )
      .mockRejectedValueOnce(new apiClient.ApiError(503, "SERVICE_UNAVAILABLE", "Worker busy."));

    renderDocuments("ws-1");
    await screen.findByText("manual.pdf");

    const reindexBtn = screen.getByRole("button", { name: "Reindex workspace" });
    await user.click(reindexBtn);

    expect(reindexSpy).toHaveBeenCalledWith("ws-1");
    expect(screen.getByRole("button", { name: "Reindexing..." })).toBeDisabled();

    resolveReindex({ workspace_id: "ws-1", queued_documents: 1, job_ids: ["job-r1"] });
    expect(await screen.findByRole("status")).toHaveTextContent(
      "Queued 1 document(s) for reindexing.",
    );

    await user.click(screen.getByRole("button", { name: "Reindex workspace" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Worker busy.");
  });

  it("supports Document Library search, status/type filters, and sorting", async () => {
    const user = userEvent.setup();

    vi.spyOn(apiClient, "listDocuments").mockResolvedValue({
      total: 3,
      limit: 100,
      offset: 0,
      items: [
        {
          id: "doc-1",
          workspace_id: "ws-1",
          kind: "pdf",
          filename: "alpha-policy.pdf",
          size_bytes: 2048,
          status: "indexed",
          stage: "completed",
          error_code: null,
          error_detail: null,
          created_at: "2026-12-01T00:00:00Z",
        },
        {
          id: "doc-2",
          workspace_id: "ws-1",
          kind: "docx",
          filename: "beta-guide.docx",
          size_bytes: 8192,
          status: "indexed",
          stage: "completed",
          error_code: null,
          error_detail: null,
          created_at: "2026-12-03T00:00:00Z",
        },
        {
          id: "doc-3",
          workspace_id: "ws-1",
          kind: "pdf",
          filename: "gamma-scan.pdf",
          size_bytes: 4096,
          status: "failed",
          stage: "extracting",
          error_code: "CORRUPT_FILE",
          error_detail: "Could not parse PDF.",
          created_at: "2026-12-02T00:00:00Z",
        },
      ],
    });

    const client = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    render(
      <QueryClientProvider client={client}>
        <DocumentsPanel workspaceId="ws-1" variant="library" />
      </QueryClientProvider>,
    );

    await screen.findByRole("heading", { name: "Document Library" });
    await screen.findByText("alpha-policy.pdf");
    expect(screen.getByText("3 total")).toBeInTheDocument();
    expect(screen.getByText("2 indexed")).toBeInTheDocument();
    expect(screen.getByText("1 failed")).toBeInTheDocument();

    // Sort by name A-Z
    await user.selectOptions(screen.getByLabelText("Sort documents"), "name");
    const cards = screen.getAllByTestId(/^document-card-/);
    expect(cards.map((c) => c.getAttribute("data-testid"))).toEqual([
      "document-card-doc-1",
      "document-card-doc-2",
      "document-card-doc-3",
    ]);

    // Filter by status = failed
    await user.selectOptions(screen.getByLabelText("Filter by status"), "failed");
    expect(screen.getByText("gamma-scan.pdf")).toBeInTheDocument();
    expect(screen.queryByText("alpha-policy.pdf")).not.toBeInTheDocument();

    // Reset filters, then filter by type = docx & search
    await user.click(screen.getByRole("button", { name: "Reset filters" }));
    await user.selectOptions(screen.getByLabelText("Filter by file type"), "docx");
    expect(screen.getByText("beta-guide.docx")).toBeInTheDocument();
    expect(screen.queryByText("alpha-policy.pdf")).not.toBeInTheDocument();

    await user.selectOptions(screen.getByLabelText("Filter by file type"), "all");
    await user.type(screen.getByLabelText("Search documents"), "alpha");
    expect(screen.getByText("alpha-policy.pdf")).toBeInTheDocument();
    expect(screen.queryByText("beta-guide.docx")).not.toBeInTheDocument();
  });
});
