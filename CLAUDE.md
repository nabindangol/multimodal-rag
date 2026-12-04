# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is
A multimodal RAG app: text, PDF, image, audio and video files are embedded with **Gemini Embedding 2** (`gemini-embedding-2`, 1536 dimensions). The vectors are stored in **Supabase pgvector**, and answers come from a **Gemini** chat model (`GEMINI_CHAT_MODEL`). The GUI is Streamlit. See `README.md` for the user-facing flow.

## Commands
- Install: `pip install -r requirements.txt` (Python 3.13; `streamlit` is not on PATH here, so always use `python -m streamlit`)
- Run the GUI: `python -m streamlit run app.py` (http://localhost:8501). Restart after editing `.env`, because `rag/config.py` reads it once at import.
- CLI query: `python -m rag.query "question" -k 5 --modality pdf [--no-answer]`
- Compile check: `python -m py_compile app.py rag/*.py`
- There is no test suite. Check changes by:
  - calling `rag.loaders.load(path)` on sample files (needs no keys)
  - driving the GUI with `npx --no-install playwright-cli ...` (see `.claude/skills/playwright-cli`; the `playwright-cli` binary is not on PATH)

## Architecture
Data flow: `app.py` (UI) → `rag/ingest.py` (pipeline) → `rag/loaders.py` (chunking) → `rag/embedder.py` (Gemini) → `rag/store.py` (Supabase). For queries, `rag/answer.py` → `embedder` + `store.match` → Gemini `generate_content`.

Points that need several files to understand:
- **Model limits drive chunking** (`loaders.py`). Each request is capped at 8,192 tokens, 6 images, 180 s of audio, 120 s of video and 6 PDF pages, with roughly 20 MB inline. So:
  - text is split into ~2,000-character chunks
  - PDFs are embedded one page per chunk, as a single-page PDF
  - audio is cut into 170 s segments and video into 115 s segments, re-encoded as MP3 or ≤720p H.264 by the ffmpeg bundled with `imageio-ffmpeg` (there's no system ffmpeg)
  - anything over `MAX_INLINE_BYTES` (15 MB) is split or rejected
- **No `task_type` on gemini-embedding-2.** The task is written into the text instead (`embedder.py`):
  - queries are sent as `task: search result | query: …`
  - text chunks are sent as `title: <file> | text: …`
  - media and multimodal queries get no prefix

  Changing these prefixes means re-embedding everything.
- **The embedding size is fixed in three places:** `EMBED_DIM` in `.env`, `vector(1536)` in the DB, and the `match_rag_chunks` signature. pgvector's HNSW index allows at most 2,000 dimensions, so 3072 would need `halfvec` or no index. Changing the embedding model or the size also means re-embedding everything.
- **Media isn't stored in the DB.** Originals stay in `uploads/` (`rag_documents.local_path`). Chunks store only text, `page` and `start_sec`/`end_sec`. At answer time, `answer._media()` rebuilds each retrieved PDF page (`loaders.pdf_page`) or audio/video segment (`loaders.cut_segment`) from the original file and attaches it to the Gemini prompt, within a total budget of about 15 MB.
- **Document status** goes `pending` → `processing` → `embedded` or `error`, with the reason in `error`. `ingest.embed_document` replaces all chunks for the document, so re-embedding is idempotent.

## Database (Supabase project `hrclhheibrdoqyzvyhpr`)
- **Schema:** the tables are `rag_documents` and `rag_chunks` (cascade delete, HNSW cosine index), and the search function is `match_rag_chunks(query_embedding, match_count, modality_filter)`. It returns `similarity = 1 - cosine distance`. The `rag_` prefix is there because the project also holds an unrelated `purchases` table, which must be left alone.
- **Schema changes:** make them with the Supabase MCP `apply_migration`, and mirror each change in a file in `supabase/migrations/`. Afterwards, run `get_advisors`.
- **Access:** row-level security is on with no policies, and only `service_role` can execute the function. The app uses `SUPABASE_SERVICE_ROLE_KEY` server-side, so don't add anon-key access without adding policies.
- **Grants:** this project's default privileges give the API roles no `SELECT/INSERT/UPDATE/DELETE` on new tables. Every new table (and its sequences) needs an explicit `GRANT ... TO service_role`, or the app gets `42501 permission denied`. See `002_rag_grants_service_role.sql`. `anon` and `authenticated` have every privilege revoked, because `TRUNCATE` bypasses RLS.

## Config (`.env`, template in `.env.example`)
- `GEMINI_API_KEY` is used for both embedding and chat.
- `GEMINI_EMBED_MODEL`: if it returns 404, fall back to `gemini-embedding-2-preview`.
- `GEMINI_CHAT_MODEL` defaults to `gemini-3.8-flash` (the `gemini-flash-latest` alias returns 404 for this key). If a model returns 404, list the ones available with `embedder.client().models.list()` and filter for `generateContent` in `supported_actions`.
- The other settings are `EMBED_DIM`, `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY` and `UPLOAD_DIR`.
