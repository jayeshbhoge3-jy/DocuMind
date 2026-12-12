# DocuMind — Groq LLM Integration & Configuration Guide

DocuMind supports **Groq** (`LLM_PROVIDER=groq`) through the existing `documind.domain.ports.LLM` abstraction and OpenAI-compatible client adapter ([src/documind/rag/llm.py](file:///d:/Mine%20Projects/docuMind/src/documind/rag/llm.py)), requiring zero changes to downstream RAG orchestration, SSE streaming, citation validation, or token quota accounting.

---

## 1. Environment Variables

Configure these variables in `.env` (never commit `.env` or real keys):

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `fake` | Set to `groq` to route answer generation and query rewriting to Groq. Keep `fake` for zero-cost offline tests. |
| `GROQ_API_KEY` | `""` *(required for Groq)* | Your Groq Console API key. Passed internally via Pydantic `SecretStr` and never logged. |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Configurable Groq production chat model identifier (e.g., `openai/gpt-oss-120b`, `openai/gpt-oss-20b`). |
| `GROQ_REWRITE_MODEL` | `openai/gpt-oss-20b` | Configurable fast Groq model used for follow-up query rewriting when `LLM_REWRITE_MODEL` is unset. |
| `GROQ_BASE_URL` | `https://api.groq.com/openai/v1` | Official Groq OpenAI-compatible API base URL. |
| `LLM_REWRITE_MODEL` | `""` *(overrides `GROQ_REWRITE_MODEL`)* | Optional override for query rewriting across providers. |
| `LLM_REWRITE_ENABLED` | `true` | Enables follow-up query rewriting. Automatically skipped when `LLM_PROVIDER=fake` uses an unscripted `FakeLLM`. |
| `RERANK_MIN_SCORE` | *unset (`None`)* | Optional **raw cross-encoder logit** threshold (not normalized `[0, 1]`). Leave unset unless calibrated empirically. |

> **Deprecation Note:** Previous Llama 3.x models (`llama-3.3-70b-versatile` and `llama-3.1-8b-instant`) were retired by Groq on August 16, 2026. Current production defaults use `openai/gpt-oss-120b` (answers) and `openai/gpt-oss-20b` (rewriting), while remaining fully configurable via environment variables.

### Minimal `.env` Example for Groq

```dotenv
LLM_PROVIDER=groq
GROQ_API_KEY=your-groq-api-key-here
GROQ_MODEL=openai/gpt-oss-120b
GROQ_REWRITE_MODEL=openai/gpt-oss-20b
# Embeddings remain offline/free when EMBEDDING_PROVIDER=fake:
EMBEDDING_PROVIDER=fake
RERANKER_PROVIDER=fastembed
# Keep RERANK_MIN_SCORE unset unless calibrated on raw logits:
# RERANK_MIN_SCORE=
```

---

## 2. Groq Compatibility Notes & Safeguards

1. **GPT-OSS Reasoning Controls (`openai/gpt-oss-*`):** Groq reasoning models default to `reasoning_effort="medium"` and `include_reasoning=true`, and reasoning tokens count toward `max_completion_tokens`. For `openai/gpt-oss-*` models on Groq, DocuMind passes `extra_body={"reasoning_effort": "low", "include_reasoning": False}` and filters non-text content blocks in `_extract_content` so reasoning traces never leak into user answers or exhaust `LLM_REWRITE_MAX_TOKENS=128` / `LLM_MAX_TOKENS=1024`.
2. **Unsupported Parameters Guarded:** Groq rejects `n > 1`, `logprobs`, `top_logprobs`, `logit_bias`, and `messages[].name`. DocuMind's adapter enforces `n=1`, zero bound tools (`tools=[]`), and plain `{role, content}` messages; `langchain-openai` automatically maps token caps to `max_completion_tokens`.
3. **Usage & Streaming Accounting:** Streaming passes `stream_options={"include_usage": True}`. `_extract_usage` extracts standard `usage_metadata`, `response_metadata.token_usage` / `usage`, and Groq's `response_metadata.x_groq.usage`. If a provider stream omits usage or disconnects early, `ChatService` falls back cleanly to local token estimation (`estimate_fallback_settlement_tokens`).
4. **Rate Limits (`429`) & Retries:** Groq free/developer plans enforce model- and tier-specific RPM/TPM/TPD limits. DocuMind disables client auto-retries (`max_retries=0`) to avoid burning limits silently, preserves any sanitized numeric `Retry-After` header, and surfaces upstream throttling cleanly as `503 LLM_UNAVAILABLE` without logging keys or prompts.
5. **Embeddings Stay Unchanged:** Groq integration applies only to LLM chat/rewrite inference (`LLM_PROVIDER=groq`); `EMBEDDING_PROVIDER=fake` remains unchanged in development so no accidental paid OpenAI embedding calls are triggered.
6. **Activation Checklist:** After editing `.env`, restart your API container/process (`docker compose up -d api` when authorized) and check `/api/v1/health/ready` plus startup log `llm_configured provider=groq`.
