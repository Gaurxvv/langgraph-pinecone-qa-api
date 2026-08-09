"""Minimal, dependency-free text chunker.

Splits on paragraph boundaries first, then sentence boundaries, packing
sentences greedily into ~chunk_size-character windows with a bit of overlap
between consecutive chunks so context isn't lost at the seams. Good enough
for the legal-style notes in the sample corpus; swap in a proper splitter
(e.g. langchain-text-splitters) if you need something fancier.
"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class Chunk:
    text: str
    index: int


def _split_paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


# Common legal/commercial abbreviations to avoid splitting on
_ABBREV_PATTERN = (
    r"(?<!\b(?:v|vs|Inc|No|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec|"
    r"Sec|Mr|Mrs|Ms|Dr|Co|Ltd|e\.g|i\.e|etc|St|Ct|Corp))(?<=[.!?])\s+"
)


def _split_sentences(paragraph: str) -> list[str]:
    parts = re.split(_ABBREV_PATTERN, paragraph)
    return [p.strip() for p in parts if p.strip()]


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 120) -> list[Chunk]:
    """Greedily pack sentences into ~chunk_size-character windows with overlap."""
    units: list[str] = []
    for para in _split_paragraphs(text):
        units.extend(_split_sentences(para))

    chunks: list[str] = []
    current = ""
    for unit in units:
        candidate = f"{current} {unit}".strip() if current else unit
        if len(candidate) <= chunk_size:
            current = candidate
            continue

        if current:
            chunks.append(current)
        tail = current[-overlap:] if current else ""
        if len(current) > overlap and " " in tail:
            tail = tail[tail.find(" ") + 1 :]
        current = f"{tail} {unit}".strip() if tail else unit

        # a single sentence longer than chunk_size: hard-split it
        while len(current) > chunk_size:
            chunks.append(current[:chunk_size])
            tail = current[chunk_size - overlap : chunk_size]
            if " " in tail:
                tail = tail[tail.find(" ") + 1 :]
            current = f"{tail}{current[chunk_size:]}".strip()

    if current:
        chunks.append(current)

    return [Chunk(text=c, index=i) for i, c in enumerate(chunks)]
