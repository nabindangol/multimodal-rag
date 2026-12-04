"""Supabase persistence: rag_documents, rag_chunks and the match_rag_chunks() RPC."""
from functools import lru_cache
from pathlib import Path

from supabase import Client, create_client

from . import config


@lru_cache(maxsize=1)
def db() -> Client:
    return create_client(config.supabase_url(), config.supabase_key())


def add_document(path: Path, modality: str, mime_type: str) -> dict:
    row = {"filename": path.name, "mime_type": mime_type, "modality": modality,
           "local_path": str(path), "status": "pending"}
    return db().table("rag_documents").insert(row).execute().data[0]


def list_documents() -> list[dict]:
    """Documents newest first, each with a `chunks` count."""
    rows = (db().table("rag_documents").select("*, rag_chunks(count)")
            .order("created_at", desc=True).execute().data)
    for r in rows:
        r["chunks"] = (r.pop("rag_chunks") or [{"count": 0}])[0]["count"]
    return rows


def known_paths() -> set[str]:
    return {d["local_path"] for d in db().table("rag_documents").select("local_path").execute().data}


def set_status(doc_id: str, status: str, error: str | None = None) -> None:
    db().table("rag_documents").update({"status": status, "error": error}).eq("id", doc_id).execute()


def replace_chunks(doc_id: str, rows: list[dict]) -> None:
    db().table("rag_chunks").delete().eq("document_id", doc_id).execute()
    for i in range(0, len(rows), 50):
        db().table("rag_chunks").insert(rows[i:i + 50]).execute()


def delete_document(doc_id: str) -> None:
    db().table("rag_documents").delete().eq("id", doc_id).execute()  # chunks cascade


def match(embedding: list[float], k: int = 8, modality: str | None = None) -> list[dict]:
    params = {"query_embedding": embedding, "match_count": k, "modality_filter": modality}
    return db().rpc("match_rag_chunks", params).execute().data
