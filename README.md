# Multimodal RAG: Gemini Embedding 2 + Supabase pgvector + Gemini

Upload text, PDFs, images, audio and video. Each file is embedded into a single vector space with
**Gemini Embedding 2** (`gemini-embedding-2`, 1536 dims), stored in **Supabase pgvector**, retrieved by
cosine similarity, and answered by a **Gemini** model (`GEMINI_CHAT_MODEL`), with citations.

## Setup
1. Install the dependencies (Python 3.11 or later): `pip install -r requirements.txt`
2. Fill in `.env`:
   - `GEMINI_API_KEY`
   - `GEMINI_CHAT_MODEL`: the Gemini model that writes answers (default `gemini-3.8-flash`; the `gemini-flash-latest` alias returns 404. To see which models your key can use, run `python -c "from rag import embedder; print([m.name for m in embedder.client().models.list()])"`)
   - `SUPABASE_SERVICE_ROLE_KEY`: Supabase dashboard → Project Settings → API Keys: the legacy `service_role` key, or a secret key (`sb_secret_…`). Keep it in `.env` only.
3. The database schema already exists in Supabase project `hrclhheibrdoqyzvyhpr`. It was applied through the Supabase MCP and copies are in `supabase/migrations/`:
   - `001_rag_multimodal_init.sql`: tables, index and the search function
   - `002_rag_grants_service_role.sql`: table privileges for `service_role`. This project doesn't grant row access to new tables by default, and without this migration the app fails with `permission denied for table rag_documents`.
4. Start the app with `python -m streamlit run app.py` and open http://localhost:8501

## 1. Where to upload documents
- **GUI, tab "1. Upload"**: pick your files and click **Save uploads**.
- **Folder**: copy files into `uploads/` (the folder named by `UPLOAD_DIR`), then click **Scan folder**.

Either way the original file stays in `uploads/`, and a row is added to `rag_documents` with status `pending`.

Supported files: `.txt .md .csv .json .html .pdf .png .jpg .jpeg .webp .heic .heif .mp3 .wav .mp4 .mov`.
Other formats, such as `.docx`, are not accepted by the embedding model. Export them to PDF first.

## 2. How documents are processed
In tab **"2. Library & embed"**, click **Embed pending documents**. Each file then goes through these steps:

| Type | Chunking (to fit the model's per-request limits) | What gets embedded | What Gemini sees at answer time |
|---|---|---|---|
| Text | About 2,000-character chunks with a 200-character overlap | `title: <file> \| text: <chunk>` | The chunk text |
| PDF | One chunk per page (the docs recommend one page per request; the limit is 6) | The page's PDF bytes, so layout, charts and scans count | The PDF page plus its extracted text |
| Image | One chunk per image | The image bytes | The image itself |
| Audio | Segments of 170 s or less (the limit is 180 s) | The audio bytes | The audio segment itself |
| Video | Segments of 115 s or less (the limit is 120 s; the audio track is ignored by the model) | The video bytes | The video segment itself |

- Long audio and video files are split with the ffmpeg binary that comes with `imageio-ffmpeg`.
- At answer time, retrieved PDF pages, images and audio/video segments are attached to the Gemini prompt as media (up to about 15 MB in total). Anything over that budget is described by name only.
- Vectors are written to `rag_chunks.embedding` (`vector(1536)`, with an HNSW cosine index).
- The document's status becomes `embedded`, or `error` with the reason. Failed files can be retried.
- **Re-embed** replaces a document's chunks. **Delete** removes the rows but keeps the file in `uploads/`.

Gemini Embedding 2 has no `task_type` setting, so the task is written into the text. Queries are embedded as
`task: search result | query: <question>`. Media is embedded with no prefix.

## 3. Running queries
- **GUI, tab "3. Ask"**:
  1. Type a question. You can also attach an image for a multimodal search, where the text and image are embedded together.
  2. Optionally filter by type and set top-k.
  3. Click **Search**.

  You get the Gemini answer with `[n]` citations, followed by every retrieved chunk with its similarity score and a preview: text, image, or an audio or video player that starts at the matched segment.
- **CLI**: `python -m rag.query "what is the refund policy?" -k 5 --modality pdf` (add `--no-answer` to show only the retrieval results)
- **SQL** (Supabase SQL editor): `select filename, modality, page, similarity from match_rag_chunks('<1536-dim vector>'::extensions.vector, 5);`

## Layout
```
app.py              Streamlit GUI
rag/config.py       .env settings
rag/embedder.py     Gemini Embedding 2 calls (retries on 429/5xx)
rag/loaders.py      per-type chunking
rag/ingest.py       upload → chunk → embed → store
rag/store.py        Supabase tables + match_rag_chunks RPC
rag/answer.py       retrieval + Gemini answer (media attached to the prompt)
rag/query.py        CLI
```

## Security
The app uses the Supabase **service role** key on the server only. Both tables have RLS turned on with no
public policies, Only `service_role` has row privileges on the tables and can execute `match_rag_chunks`. `anon` and `authenticated` have no privileges at all. Do not expose this app on the public internet without adding authentication.
