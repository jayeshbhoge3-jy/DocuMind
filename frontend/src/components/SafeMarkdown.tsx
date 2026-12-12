import Markdown, { type Components } from "react-markdown";
import { sanitizeMarkdownUrl } from "../utils/markdown";

const SAFE_COMPONENTS: Components = {
  a: ({ href, children }) => {
    const safeUrl = href ? sanitizeMarkdownUrl(href) : "";
    if (!safeUrl) {
      return <span>{children}</span>;
    }
    return (
      <a href={safeUrl} target="_blank" rel="noopener noreferrer">
        {children}
      </a>
    );
  },
  img: ({ alt }) => <span>{alt || ""}</span>,
};

interface SafeMarkdownProps {
  content: string;
}

/**
 * Renders assistant Markdown strictly without raw HTML evaluation (no rehype-raw,
 * skipHtml enabled) and restricts anchor protocols to HTTP/HTTPS.
 */
export function SafeMarkdown({ content }: SafeMarkdownProps) {
  return (
    <div className="markdown-body">
      <Markdown
        skipHtml
        urlTransform={(url) => sanitizeMarkdownUrl(url)}
        components={SAFE_COMPONENTS}
      >
        {content}
      </Markdown>
    </div>
  );
}
