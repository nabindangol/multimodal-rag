"""Retrieve chunks from Supabase and answer with a Gemini model.

Gemini reads every modality natively, so retrieved PDF pages, images, and audio/video
segments are attached as media parts (within an inline size budget), not just described.
"""
from pathlib import Path

from google.genai import types

from . import config, embedder, loaders, store

ATTACH_BUDGET_BYTES = 15 * 1024 * 1024  # inline request limit is ~20 MB

INSTRUCTIONS = (
    "You answer questions using only the numbered sources provided. "
    "Sources may be text, PDF pages, images, or audio/video segments (attached as media). "
    "Cite sources inline as [n]. If the sources do not contain the answer, say so plainly."
)


def retrieve(question: str, k: int = 8, modality: str | None = None,
             image: bytes | None = None, image_mime: str | None = None) -> list[dict]:
    if image is not None:
        vec = embedder.embed_multimodal_query(question, image, image_mime)
    else:
        vec = embedder.embed_query(question)
    return store.match(vec, k, modality)


def describe(hit: dict) -> str:
    loc = ""
    if hit.get("page"):
        loc = f", page {hit['page']}"
    elif hit.get("start_sec") is not None and hit["modality"] in ("audio", "video"):
        loc = f", {hit['start_sec']:.0f}s-{hit['end_sec']:.0f}s"
    return f"{hit['filename']} ({hit['modality']}{loc})"


def _media(hit: dict) -> tuple[bytes, str] | None:
    """The original media for a hit: the PDF page, the image, or the audio/video segment."""
    path = Path(hit["local_path"])
    if not path.exists():
        return None
    m = hit["modality"]
    if m == "pdf" and hit.get("page"):
        return loaders.pdf_page(path, hit["page"]), "application/pdf"
    if m == "image":
        return path.read_bytes(), hit["mime_type"]
    if m in ("audio", "video"):
        start, end = hit.get("start_sec") or 0.0, hit.get("end_sec")
        size = path.stat().st_size
        if start == 0 and size <= loaders.MAX_INLINE_BYTES and \
                (end is None or end >= loaders.media_duration(path) - 0.5):
            return path.read_bytes(), hit["mime_type"]
        return loaders.cut_segment(path, m, start, end if end is not None else start + 60)
    return None


def answer(question: str, hits: list[dict]) -> str:
    parts: list[types.Part] = [types.Part.from_text(text=f"Question: {question}\n\nSources:")]
    budget = ATTACH_BUDGET_BYTES
    for n, hit in enumerate(hits, start=1):
        header = f"\n[{n}] {describe(hit)}, similarity {hit['similarity']:.3f}"
        if hit["modality"] == "text":
            parts.append(types.Part.from_text(text=f"{header}\n{hit.get('content_text') or ''}"))
            continue
        media = _media(hit)
        if media and len(media[0]) <= budget:
            budget -= len(media[0])
            note = f"\n{hit['content_text']}" if hit["modality"] == "pdf" and hit.get("content_text") else ""
            parts.append(types.Part.from_text(text=f"{header} (attached below){note}"))
            parts.append(types.Part.from_bytes(data=media[0], mime_type=media[1]))
        else:
            fallback = hit.get("content_text") if hit["modality"] == "pdf" else None
            parts.append(types.Part.from_text(
                text=f"{header}\n{fallback or '(matched by embedding; media not attached: size budget reached)'}"))

    resp = embedder.client().models.generate_content(
        model=config.GEMINI_CHAT_MODEL,
        contents=[types.Content(role="user", parts=parts)],
        config=types.GenerateContentConfig(system_instruction=INSTRUCTIONS),
    )
    return resp.text or "(no answer returned)"
