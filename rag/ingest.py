"""Upload -> chunk -> embed -> store pipeline."""
import re
from pathlib import Path

from . import config, embedder, loaders, store


def save_upload(name: str, data: bytes) -> dict:
    """Write an uploaded file into UPLOAD_DIR and register it as a pending document."""
    safe = re.sub(r"[^\w.\- ]", "_", Path(name).name).strip() or "file"
    modality, mime = loaders.detect(Path(safe))
    target = config.UPLOAD_DIR / safe
    stem, n = target.stem, 1
    while target.exists():
        target = config.UPLOAD_DIR / f"{stem}_{n}{target.suffix}"
        n += 1
    target.write_bytes(data)
    return store.add_document(target, modality, mime)


def scan_folder() -> tuple[int, list[str]]:
    """Register files dropped into UPLOAD_DIR by hand. Returns (added, skipped names)."""
    known = store.known_paths()
    added, skipped = 0, []
    for path in sorted(config.UPLOAD_DIR.iterdir()):
        if not path.is_file() or str(path) in known:
            continue
        try:
            modality, mime = loaders.detect(path)
        except ValueError:
            skipped.append(path.name)
            continue
        store.add_document(path, modality, mime)
        added += 1
    return added, skipped


def embed_document(doc: dict) -> int:
    """Chunk and embed one document, replacing any previous chunks. Returns the chunk count."""
    store.set_status(doc["id"], "processing")
    try:
        path = Path(doc["local_path"])
        chunks = loaders.load(path)
        rows = []
        for i, ch in enumerate(chunks):
            if ch.data is None:
                vec = embedder.embed_document_text(path.name, ch.content_text or "")
            else:
                vec = embedder.embed_bytes(ch.data, ch.mime_type)
            rows.append({
                "document_id": doc["id"], "chunk_index": i, "modality": ch.modality,
                "content_text": ch.content_text, "page": ch.page,
                "start_sec": ch.start_sec, "end_sec": ch.end_sec, "embedding": vec,
            })
        store.replace_chunks(doc["id"], rows)
        store.set_status(doc["id"], "embedded")
        return len(rows)
    except Exception as exc:
        store.set_status(doc["id"], "error", f"{type(exc).__name__}: {exc}"[:1000])
        raise
