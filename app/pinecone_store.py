"""Pinecone index lifecycle + embedding helpers.

Pinecone checklist (see README for the full writeup):
  - ensure_index() creates the index if it doesn't already exist (safe to
    call on every run).
  - make_chunk_id() is deterministic (hash of source path + chunk index), so
    re-running ingest overwrites the same vector ids instead of duplicating
    them. Renamed/deleted source files will leave stale vectors behind --
    delete the index (or namespace) first if you need a clean slate.
"""
from __future__ import annotations

import hashlib
from typing import Iterable, Optional

from openai import OpenAI
from pinecone import Pinecone, ServerlessSpec

from app import config

_pc: Optional[Pinecone] = None
_oai: Optional[OpenAI] = None


def get_pinecone() -> Pinecone:
    global _pc
    if _pc is None:
        _pc = Pinecone(api_key=config.PINECONE_API_KEY)
    return _pc


def get_openai() -> OpenAI:
    global _oai
    if _oai is None:
        kwargs = {}
        api_key = config.EMBEDDING_API_KEY or config.OPENAI_API_KEY
        base_url = config.EMBEDDING_BASE_URL or config.OPENAI_BASE_URL
        if api_key:
            kwargs["api_key"] = api_key
        if base_url:
            kwargs["base_url"] = base_url
        _oai = OpenAI(**kwargs)
    return _oai


def ensure_index() -> None:
    """Create the index if it doesn't exist yet. Safe to call every run."""
    pc = get_pinecone()
    existing = {idx["name"] for idx in pc.list_indexes()}
    if config.PINECONE_INDEX_NAME not in existing:
        pc.create_index(
            name=config.PINECONE_INDEX_NAME,
            dimension=config.EMBEDDING_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud=config.PINECONE_CLOUD, region=config.PINECONE_REGION),
        )


def get_index():
    ensure_index()
    return get_pinecone().Index(config.PINECONE_INDEX_NAME)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Batch-embed a list of strings with the configured OpenAI model."""
    if not texts:
        return []
    resp = get_openai().embeddings.create(model=config.EMBEDDING_MODEL, input=texts)
    return [d.embedding for d in resp.data]


def make_chunk_id(source_path: str, chunk_index: int) -> str:
    """Deterministic id -> idempotent re-ingest. See module docstring."""
    norm_path = source_path.replace("\\", "/")
    key = f"{norm_path}::{chunk_index}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]


def upsert_chunks(records: Iterable[dict]) -> int:
    """records: [{id, text, source, chunk_index}, ...].

    Embeds + upserts in batches of 100. Returns number of vectors upserted.
    """
    records = list(records)
    index = get_index()
    batch_size = 100
    total = 0
    for i in range(0, len(records), batch_size):
        batch = records[i : i + batch_size]
        vectors = embed_texts([r["text"] for r in batch])
        payload = [
            {
                "id": r["id"],
                "values": vec,
                "metadata": {
                    "source": r["source"],
                    "chunk_index": r["chunk_index"],
                    # Storing the raw text in metadata is what lets the
                    # generate step quote/cite real content back later.
                    "text": r["text"],
                },
            }
            for r, vec in zip(batch, vectors)
        ]
        index.upsert(vectors=payload)
        total += len(payload)
    return total


def query(question: str, top_k: int) -> list[dict]:
    """Embed the question and return top_k matches as plain dicts:
    [{id, score, source, chunk_index, text}, ...]
    """
    index = get_index()
    [qvec] = embed_texts([question])
    result = index.query(vector=qvec, top_k=top_k, include_metadata=True)
    matches = []
    for m in result["matches"]:
        meta = m.get("metadata") or {}
        matches.append(
            {
                "id": m["id"],
                "score": m["score"],
                "source": meta.get("source"),
                "chunk_index": meta.get("chunk_index"),
                "text": meta.get("text", ""),
            }
        )
    return matches
