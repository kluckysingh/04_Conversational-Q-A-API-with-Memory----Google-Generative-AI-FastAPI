# HR Conversational RAG API

FastAPI chatbot that answers HR-policy questions and correctly resolves
follow-up questions using per-session conversation history.

## How it works (maps to the assignment requirements)

| Requirement | Implementation |
|---|---|
| A) Manage sessions | `app/memory.py` — `SessionStore` is an in-memory dict keyed by a UUID `session_id`, thread-safe via a lock. |
| B) Understand follow-ups | `RAGEngine.rewrite_as_standalone()` in `app/rag.py` — sends the last few Q&A turns + the new question to Gemini and asks it to rewrite the question so it stands alone. Skipped automatically when history is empty (first question). |
| C) Answer using RAG | Documents are chunked (`data/hr_policy.txt`) and embedded once at startup with `gemini-embedding-001`. Each `/chat` call embeds the *standalone* question, retrieves the top-3 chunks by cosine similarity, and asks `gemini-3.1-flash-lite` to answer using only that context. `sources_used` is derived from which chunks were actually retrieved. |
| Sessions don't mix | Every session has its own `messages` list; retrieval/rewriting for session A never sees session B's history because history is looked up by `session_id`. |

## Setup

Uses the current unified **`google-genai`** SDK (`from google import genai`),
not the deprecated `google-generativeai` package.

```bash
cd hr-chatbot
pip install -r requirements.txt
export GEMINI_API_KEY="your-key-here"   # https://aistudio.google.com/apikey
uvicorn app.main:app --reload
```

Models used: `gemini-3.1-flash-lite` for the query-rewrite and answer-generation
calls, `gemini-embedding-001` for document/query embeddings (both set as
constants at the top of `app/rag.py` if you want to change them).

The server loads and embeds `data/hr_policy.txt` once at startup (see the
`lifespan` handler in `app/main.py`), so the first request doesn't pay the
embedding cost.

## Endpoints

- `GET /health` → `{"status": "ok"}`
- `POST /session/new` → `{"session_id": "..."}`
- `POST /chat` → body `{"session_id": "...", "question": "..."}`
  → `{"session_id", "answer", "sources_used", "standalone_question"}`
  (`standalone_question` is included so you can see exactly what the
  follow-up was rewritten to — useful for debugging/demoing part B).
- `GET /session/{id}/history` → full turn-by-turn history for that session.

## Try the sample test conversation

```bash
SID=$(curl -s -X POST localhost:8000/session/new | python3 -c "import sys,json;print(json.load(sys.stdin)['session_id'])")

curl -s -X POST localhost:8000/chat -H "Content-Type: application/json" \
  -d "{\"session_id\": \"$SID\", \"question\": \"What is the maternity leave policy?\"}" | python3 -m json.tool

curl -s -X POST localhost:8000/chat -H "Content-Type: application/json" \
  -d "{\"session_id\": \"$SID\", \"question\": \"How long is it?\"}" | python3 -m json.tool

curl -s -X POST localhost:8000/chat -H "Content-Type: application/json" \
  -d "{\"session_id\": \"$SID\", \"question\": \"Does it apply to adoption too?\"}" | python3 -m json.tool

curl -s localhost:8000/session/$SID/history | python3 -m json.tool
```

Expected behavior:
- Turn 2 ("How long is it?") gets rewritten to something like *"How long
  is the maternity leave?"* and answers **26 weeks**.
- Turn 3 ("Does it apply to adoption too?") gets rewritten using turn 1's
  topic (maternity leave) and correctly answers **no** — adoption leave
  is a separate 12-week policy, since the documents state it must be
  requested separately.

## Notes / things you may want to change for production

- Swap `SessionStore`'s in-memory dict for Redis or a database — sessions
  are currently lost on restart and won't scale across multiple worker
  processes.
- The chunking strategy (blank-line paragraph splitting) is fine for a
  short handbook; for larger documents use a token-aware splitter.
- Add a relevance threshold / re-ranking step if you expect many
  documents, so retrieval stays precise as the corpus grows.
- No auth is included — add an API key or user auth layer before exposing
  this beyond local testing.z