import { useEffect, useRef, useState } from "react";
import { ApiError, getDocumentDownloadUrl } from "../api/client";
import type { CitationResponse } from "../api/types";
import { isSafeHttpUrl, sanitizeMarkdownUrl } from "../utils/markdown";

interface CitationPanelProps {
  citations: CitationResponse[];
  highlightedIndex: number | null;
}

export function CitationPanel({ citations, highlightedIndex }: CitationPanelProps) {
  const [downloadingId, setDownloadingId] = useState<string | null>(null);
  const [downloadError, setDownloadError] = useState<string | null>(null);
  const cardRefs = useRef<Map<number, HTMLDivElement>>(new Map());

  useEffect(() => {
    if (highlightedIndex === null) {
      return;
    }
    const card = cardRefs.current.get(highlightedIndex);
    if (card && typeof card.scrollIntoView === "function") {
      card.scrollIntoView({ block: "nearest", behavior: "auto" });
    }
  }, [highlightedIndex]);

  async function handleDownloadOriginal(citation: CitationResponse) {
    setDownloadError(null);
    setDownloadingId(citation.document_id);
    try {
      const response = await getDocumentDownloadUrl(citation.document_id);
      if (!isSafeHttpUrl(response.url)) {
        setDownloadError("Blocked unsafe download URL returned by backend.");
        return;
      }
      window.open(response.url, "_blank", "noopener,noreferrer");
    } catch (err) {
      if (err instanceof ApiError) {
        setDownloadError(`${err.code}: ${err.message}`);
      } else {
        setDownloadError("Unable to obtain original document download link.");
      }
    } finally {
      setDownloadingId(null);
    }
  }

  return (
    <div className="inspector-root">
      <div className="inspector-header">
        <div>
          <div className="inspector-title">Source Inspector</div>
          <div className="inspector-subtitle">
            Verified provenance for cited answer claims
          </div>
        </div>
        <span className="badge badge-info">
          {citations.length} {citations.length === 1 ? "source" : "sources"}
        </span>
      </div>

      {downloadError && (
        <div className="banner banner-error" role="alert">
          <span>{downloadError}</span>
          <button
            type="button"
            className="btn btn-ghost btn-sm"
            onClick={() => setDownloadError(null)}
          >
            Dismiss
          </button>
        </div>
      )}

      {citations.length === 0 ? (
        <div className="inspector-empty">
          Select an assistant answer or click a citation marker like [1] to inspect verified
          source metadata and download original files.
        </div>
      ) : (
        <div className="inspector-list">
          {citations.map((citation) => {
            const isHighlighted = highlightedIndex === citation.citation_index;
            const safeSourceUrl = citation.source_url
              ? sanitizeMarkdownUrl(citation.source_url)
              : "";
            const hasUnsafeSourceUrl = Boolean(citation.source_url && !safeSourceUrl);
            const locationLabel = [
              citation.page !== null && citation.page !== undefined
                ? `Page ${citation.page}`
                : null,
              citation.heading ? `Section: ${citation.heading}` : null,
            ]
              .filter(Boolean)
              .join(" · ");

            return (
              <div
                key={`${citation.chunk_id}-${citation.citation_index}`}
                ref={(el) => {
                  if (el) {
                    cardRefs.current.set(citation.citation_index, el);
                  } else {
                    cardRefs.current.delete(citation.citation_index);
                  }
                }}
                className={`citation-card ${isHighlighted ? "highlighted" : ""}`}
                data-citation-index={citation.citation_index}
              >
                <div className="citation-card-top">
                  <div style={{ display: "flex", alignItems: "center", gap: "6px" }}>
                    <span className="badge badge-info">[{citation.citation_index}]</span>
                    {isHighlighted && <span className="badge badge-neutral">Focused</span>}
                  </div>
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    disabled={downloadingId === citation.document_id}
                    aria-busy={downloadingId === citation.document_id}
                    onClick={() => void handleDownloadOriginal(citation)}
                  >
                    {downloadingId === citation.document_id ? "Preparing..." : "Download original"}
                  </button>
                </div>

                <div className="citation-card-filename">
                  {citation.filename || "Source document"}
                </div>

                <div className="citation-card-meta">
                  {locationLabel || "Verified passage"}
                </div>

                {safeSourceUrl && (
                  <a
                    href={safeSourceUrl}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="citation-source-link"
                  >
                    {safeSourceUrl}
                  </a>
                )}

                {hasUnsafeSourceUrl && (
                  <span style={{ fontSize: "12px", color: "var(--status-danger-text)" }}>
                    Blocked unsafe external source URL
                  </span>
                )}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
