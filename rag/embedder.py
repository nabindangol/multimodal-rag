"""Gemini Embedding 2 wrapper.

gemini-embedding-2 has no task_type parameter: the task is written into the text.
Queries use `task: search result | query: ...`, text documents use
`title: ... | text: ...`, and media parts are sent without a prefix.
"""
import time
from functools import lru_cache

from google import genai
from google.genai import errors, types

from . import config


@lru_cache(maxsize=1)
def client() -> genai.Client:
    return genai.Client(api_key=config.gemini_api_key())


def _embed(contents) -> list[float]:
    """Embed one input (a string or a list of parts) into a single vector, retrying transient errors."""
    delay = 2.0
    for attempt in range(5):
        try:
            result = client().models.embed_content(
                model=config.GEMINI_EMBED_MODEL,
                contents=contents,
                config=types.EmbedContentConfig(output_dimensionality=config.EMBED_DIM),
            )
            return list(result.embeddings[0].values)
        except errors.APIError as exc:
            retryable = exc.code == 429 or (exc.code or 0) >= 500
            if not retryable or attempt == 4:
                raise
            time.sleep(delay)
            delay *= 2
    raise AssertionError("unreachable")


def embed_query(text: str) -> list[float]:
    return _embed(f"task: search result | query: {text}")


def embed_multimodal_query(text: str, data: bytes, mime_type: str) -> list[float]:
    """Text + media query aggregated into one vector (no task prefix on multimodal text, per docs)."""
    parts = [types.Part.from_bytes(data=data, mime_type=mime_type)]
    if text:
        parts.insert(0, types.Part.from_text(text=text))
    return _embed(parts)


def embed_document_text(title: str, text: str) -> list[float]:
    return _embed(f"title: {title or 'none'} | text: {text}")


def embed_bytes(data: bytes, mime_type: str) -> list[float]:
    return _embed([types.Part.from_bytes(data=data, mime_type=mime_type)])
