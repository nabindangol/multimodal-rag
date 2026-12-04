"""Streamlit GUI for the multimodal RAG app.  Run:  python -m streamlit run app.py"""
from pathlib import Path

import streamlit as st

from rag import answer, config, ingest, loaders, store

st.set_page_config(page_title="Multimodal RAG · Gemini Embedding 2", layout="wide")
st.title("Multimodal RAG")
st.caption(f"Embeddings: `{config.GEMINI_EMBED_MODEL}` ({config.EMBED_DIM} dims) · "
           f"Vector DB: Supabase pgvector · Reasoning: `{config.GEMINI_CHAT_MODEL}`")

try:
    store.db()
except RuntimeError as exc:
    st.error(str(exc))
    st.stop()

upload_tab, library_tab, ask_tab = st.tabs(["1. Upload", "2. Library & embed", "3. Ask"])

# ---------------------------------------------------------------- Upload
with upload_tab:
    st.write(f"Files are saved to `{config.UPLOAD_DIR}` and registered as **pending**. "
             "You can also copy files into that folder and click **Scan folder**.")
    exts = sorted(e.lstrip(".") for e in loaders.SUPPORTED)
    files = st.file_uploader("Choose files", type=exts, accept_multiple_files=True)
    c1, c2 = st.columns(2)
    if c1.button("Save uploads", type="primary", disabled=not files):
        for f in files:
            try:
                doc = ingest.save_upload(f.name, f.getvalue())
                st.success(f"Saved {doc['filename']} ({doc['modality']})")
            except ValueError as exc:
                st.error(f"{f.name}: {exc}")
    if c2.button("Scan folder"):
        added, skipped = ingest.scan_folder()
        st.info(f"Registered {added} new file(s)."
                + (f" Skipped unsupported: {', '.join(skipped)}" if skipped else ""))
    st.caption("Supported: " + ", ".join(exts))

# ---------------------------------------------------------------- Library
with library_tab:
    docs = store.list_documents()
    pending = [d for d in docs if d["status"] in ("pending", "error")]
    if st.button(f"Embed pending documents ({len(pending)})", type="primary", disabled=not pending):
        bar = st.progress(0.0)
        for i, doc in enumerate(pending, 1):
            bar.progress((i - 1) / len(pending), text=f"Embedding {doc['filename']}…")
            try:
                n = ingest.embed_document(doc)
                st.success(f"{doc['filename']}: {n} chunk(s) embedded")
            except Exception as exc:
                st.error(f"{doc['filename']}: {exc}")
        bar.progress(1.0, text="Done")
        docs = store.list_documents()

    if not docs:
        st.info("No documents yet. Upload some in tab 1.")
    else:
        st.dataframe(
            [{"file": d["filename"], "type": d["modality"], "status": d["status"],
              "chunks": d["chunks"], "error": d["error"] or "", "added": d["created_at"][:19]}
             for d in docs],
            use_container_width=True, hide_index=True,
        )
        by_label = {f"{d['filename']} · {d['id'][:8]}": d for d in docs}
        choice = st.selectbox("Selected document", list(by_label))
        doc = by_label[choice]
        b1, b2 = st.columns(2)
        if b1.button("Re-embed selected"):
            try:
                st.success(f"{ingest.embed_document(doc)} chunk(s) embedded")
            except Exception as exc:
                st.error(str(exc))
        if b2.button("Delete selected (keeps file on disk)"):
            store.delete_document(doc["id"])
            st.rerun()

# ---------------------------------------------------------------- Ask
with ask_tab:
    question = st.text_area("Question", placeholder="What does the quarterly report say about revenue?")
    c1, c2, c3 = st.columns([2, 1, 1])
    query_image = c1.file_uploader("Optional: search with an image too",
                                   type=["png", "jpg", "jpeg", "webp"], key="qimg")
    modality = c2.selectbox("Search in", ["all", "text", "pdf", "image", "audio", "video"])
    k = c3.slider("Top-k", 1, 20, 6)
    with_answer = c3.checkbox("Generate answer", value=True)

    if st.button("Search", type="primary", disabled=not (question.strip() or query_image)):
        img = query_image.getvalue() if query_image else None
        img_mime = loaders.detect(Path(query_image.name))[1] if query_image else None
        with st.spinner("Retrieving…"):
            hits = answer.retrieve(question.strip(), k, None if modality == "all" else modality, img, img_mime)
        if not hits:
            st.warning("No matches. Have you embedded any documents?")
        else:
            if with_answer:
                with st.spinner(f"Reasoning with {config.GEMINI_CHAT_MODEL}…"):
                    try:
                        st.subheader("Answer")
                        st.markdown(answer.answer(question.strip() or "Describe what matches this image.", hits))
                    except Exception as exc:
                        st.error(f"Answer generation failed: {exc}")
            st.subheader("Retrieved results")
            for n, h in enumerate(hits, 1):
                with st.expander(f"[{n}] {answer.describe(h)} — similarity {h['similarity']:.3f}", expanded=n <= 3):
                    path = Path(h["local_path"])
                    if h["modality"] in ("text", "pdf"):
                        st.text(h["content_text"] or "(no extractable text on this page)")
                    elif not path.exists():
                        st.warning(f"File not found: {path}")
                    elif h["modality"] == "image":
                        st.image(str(path), width=400)
                    elif h["modality"] == "audio":
                        st.audio(str(path), start_time=int(h["start_sec"] or 0))
                    elif h["modality"] == "video":
                        st.video(str(path), start_time=int(h["start_sec"] or 0))
                    st.caption(f"{path}")
