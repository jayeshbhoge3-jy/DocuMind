/**
 * Strictly restrict Markdown link/image URLs to HTTP and HTTPS URLs.
 * Blocks javascript:, data:, vbscript:, file:, custom schemes, and control-character obfuscation.
 */
function stripControlChars(value: string): string {
  let out = "";
  for (let i = 0; i < value.length; i += 1) {
    const code = value.charCodeAt(i);
    if (code >= 32 && code !== 127) {
      out += value[i];
    }
  }
  return out;
}

export function sanitizeMarkdownUrl(rawUrl: string): string {
  const cleaned = stripControlChars(rawUrl).trim();
  if (!cleaned || cleaned.startsWith("//")) {
    return "";
  }
  try {
    const parsed = new URL(cleaned);
    if (parsed.protocol === "http:" || parsed.protocol === "https:") {
      return parsed.toString();
    }
    return "";
  } catch {
    return "";
  }
}

export function isSafeHttpUrl(rawUrl: string | null | undefined): rawUrl is string {
  if (!rawUrl) {
    return false;
  }
  return sanitizeMarkdownUrl(rawUrl) !== "";
}
