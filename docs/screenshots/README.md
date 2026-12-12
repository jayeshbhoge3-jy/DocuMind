# DocuMind Screenshots

Place captured UI screenshots here before publishing to GitHub so `README.md` renders them directly:

1. `01-login.png` — Sign-in / registration screen (`/login`)
2. `02-dashboard.png` — Workspace dashboard overview (`/dashboard`)
3. `03-documents.png` — Document Library with uploaded PDF/DOCX status (`/documents`)
4. `04-chat-citations.png` — AI Chat answer with inline citations and the Source Inspector panel (`/`)

## Safe Capture Guidelines

- Use a dedicated demo account (for example `demo@example.com`) and non-sensitive sample files from `evals/corpus/` (such as `travel_policy_2026.pdf`).
- Never capture real email addresses, `.env` files, API keys (`GROQ_API_KEY`), browser DevTools network/cookie headers, or MinIO console secrets.
- Start the local stack (`docker compose up -d postgres chromadb minio`, FastAPI on `127.0.0.1:8080`, `workers.ingest`, and `npm.cmd --prefix frontend run dev`), open `http://localhost:5173`, and save full-window screenshots (`1440x900` recommended) with the filenames above.
