import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { SafeMarkdown } from "../components/SafeMarkdown";
import { sanitizeMarkdownUrl } from "../utils/markdown";

describe("Markdown XSS & URL sanitization", () => {
  it("allows only http and https protocols", () => {
    expect(sanitizeMarkdownUrl("https://docs.example.com/guide")).toBe(
      "https://docs.example.com/guide",
    );
    expect(sanitizeMarkdownUrl("http://localhost:8080/api")).toBe("http://localhost:8080/api");
    expect(sanitizeMarkdownUrl("javascript:alert(1)")).toBe("");
    expect(sanitizeMarkdownUrl("java\tscript:alert(1)")).toBe("");
    expect(sanitizeMarkdownUrl("data:text/html,<script>alert(1)</script>")).toBe("");
    expect(sanitizeMarkdownUrl("vbscript:msgbox(1)")).toBe("");
    expect(sanitizeMarkdownUrl("file:///etc/passwd")).toBe("");
    expect(sanitizeMarkdownUrl("//evil.example/payload")).toBe("");
  });

  it("strips raw HTML scripts/tags and neutralizes unsafe Markdown links", () => {
    const payload = [
      "Safe answer text [1].",
      "<script>window.__xss = true;</script>",
      "<img src=\"x\" onerror=\"alert(1)\" />",
      "[Click bad](javascript:alert(1))",
      "[Click good](https://example.com/policy)",
    ].join("\n\n");

    const { container } = render(<SafeMarkdown content={payload} />);
    expect(container.querySelector("script")).toBeNull();
    expect(container.querySelector("img")).toBeNull();

    const links = container.querySelectorAll("a");
    expect(links).toHaveLength(1);
    expect(links[0]).toHaveAttribute("href", "https://example.com/policy");
    expect(links[0]).toHaveAttribute("rel", "noopener noreferrer");

    expect(screen.getByText("Click bad")).toBeInTheDocument();
    expect(screen.getByText(/Safe answer text/)).toBeInTheDocument();
  });
});
