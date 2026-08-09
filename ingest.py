#!/usr/bin/env python
"""Ingestion: read the corpus, chunk it, embed it, upsert to Pinecone.

Usage:
    python ingest.py [corpus_dir]

Safe to re-run: chunk ids are deterministic (hash of file path + chunk
index), so re-ingesting the same files overwrites the same vectors instead
of creating duplicates. Renamed/deleted files will leave stale vectors
behind -- delete the index or namespace first if you need a clean slate.
See the Pinecone checklist section of README.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

from app import config
from app.chunking import chunk_text
from app.pinecone_store import ensure_index, make_chunk_id, upsert_chunks

# Sample corpus is plain-text legal notes. Add extraction (e.g. pypdf) here
# if your corpus includes PDFs/docx.
SUPPORTED_EXTENSIONS = {".txt", ".md"}


def load_corpus(corpus_dir: str) -> list[tuple[str, str]]:
    """Returns [(relative_path, file_text), ...] for every supported file."""
    root = Path(corpus_dir)
    if not root.exists():
        raise FileNotFoundError(
            f"Corpus directory '{corpus_dir}' not found. Unzip the sample "
            "corpus there, or point CORPUS_DIR at it."
        )
    files = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            files.append((path.relative_to(root).as_posix(), path.read_text(encoding="utf-8")))
    return files


def run_ingest(corpus_dir: str) -> int:
    config.require_keys()
    ensure_index()

    files = load_corpus(corpus_dir)
    if not files:
        print(f"No supported files ({sorted(SUPPORTED_EXTENSIONS)}) found in {corpus_dir}")
        return 0

    records = []
    for rel_path, text in files:
        chunks = chunk_text(text)
        for c in chunks:
            records.append(
                {
                    "id": make_chunk_id(rel_path, c.index),
                    "text": c.text,
                    "source": rel_path,
                    "chunk_index": c.index,
                }
            )
        print(f"  {rel_path}: {len(chunks)} chunks")

    total = upsert_chunks(records)
    print(f"Upserted {total} vectors into '{config.PINECONE_INDEX_NAME}'.")
    return total


if __name__ == "__main__":
    corpus_dir_arg = sys.argv[1] if len(sys.argv) > 1 else config.CORPUS_DIR
    run_ingest(corpus_dir_arg)
