"""Structure-aware chunking.

Design choices (documented for the README):
* Chunks never cross a heading boundary. A policy section is the natural retrieval unit,
  and mixing two sections (e.g. "Premium" and "Standard" SLA) is a major source of wrong
  answers.
* Inside a section, paragraphs are packed up to ``target_words``. A paragraph longer than
  ``max_words`` is split at sentence boundaries (Arabic and Latin punctuation).
* Overlap is sentence-based (whole sentences up to ``overlap_words``), never mid-sentence.
* Each chunk records the section path ("Returns > Delayed orders") and the page it starts
  on. Titles and section paths are indexed (BM25 title field / dense contextual header) but
  not duplicated into the chunk text that is shown to users.

Word counts are a cheap proxy for tokens. With the XLM-R tokenizer (BGE-M3), 240 words is
about 350-450 tokens for Arabic, comfortably inside the reranker's 512-token window.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from ..config import ChunkingConfig
from ..schema import Chunk, ParsedDocument
from ..text.lang import detect_language

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?\u061F\u061B;])\s+|\n+")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_SPLIT_RE.split(text) if s and s.strip()]


def _n_words(text: str) -> int:
    return len(text.split())


@dataclass
class _Piece:
    text: str
    page: int | None


def _explode(text: str, page: int | None, max_words: int) -> list[_Piece]:
    """Split an over-long paragraph into sentence groups of at most ``max_words``."""
    if _n_words(text) <= max_words:
        return [_Piece(text, page)]
    pieces, buf, count = [], [], 0
    for sent in split_sentences(text):
        n = _n_words(sent)
        if buf and count + n > max_words:
            pieces.append(_Piece(" ".join(buf), page))
            buf, count = [], 0
        if n > max_words:  # a single run-on "sentence" (tables, lists): hard wrap by words
            words = sent.split()
            for i in range(0, len(words), max_words):
                pieces.append(_Piece(" ".join(words[i : i + max_words]), page))
            continue
        buf.append(sent)
        count += n
    if buf:
        pieces.append(_Piece(" ".join(buf), page))
    return pieces


def _overlap_tail(pieces: list[_Piece], overlap_words: int) -> list[_Piece]:
    if overlap_words <= 0 or not pieces:
        return []
    sentences = split_sentences(pieces[-1].text)
    tail: list[str] = []
    count = 0
    for sent in reversed(sentences):
        n = _n_words(sent)
        if count + n > overlap_words:
            break
        tail.insert(0, sent)
        count += n
    return [_Piece(" ".join(tail), pieces[-1].page)] if tail else []


def chunk_document(doc: ParsedDocument, cfg: ChunkingConfig) -> list[Chunk]:
    chunks: list[Chunk] = []
    headings: list[tuple[int, str]] = []
    buffer: list[_Piece] = []
    carried = 0  # number of leading pieces in buffer that are overlap from previous chunk

    def section_path() -> str:
        return " > ".join(text for _, text in headings)

    def emit() -> None:
        nonlocal buffer, carried
        if len(buffer) <= carried:  # only overlap, nothing new
            buffer, carried = [], 0
            return
        text = "\n".join(p.text for p in buffer).strip()
        page = next((p.page for p in buffer[carried:] if p.page is not None), None)
        info = detect_language(text, mixed_threshold=0.05)
        chunks.append(
            Chunk(
                chunk_id=f"{doc.doc_id}#{len(chunks)}",
                doc_id=doc.doc_id,
                ord=len(chunks),
                title=doc.title,
                section=section_path(),
                text=text,
                page=page,
                language="mixed" if info.code_switched else info.primary,
                source=doc.source,
            )
        )
        buffer, carried = [], 0

    for block in doc.blocks:
        if block.heading_level:
            emit()  # hard boundary
            headings = [(lvl, t) for lvl, t in headings if lvl < block.heading_level]
            headings.append((block.heading_level, block.text))
            continue
        for piece in _explode(block.text, block.page, cfg.max_words):
            current = sum(_n_words(p.text) for p in buffer)
            if buffer and current + _n_words(piece.text) > cfg.target_words and len(buffer) > carried:
                tail = _overlap_tail(buffer, cfg.overlap_words)
                emit()
                buffer, carried = list(tail), len(tail)
            buffer.append(piece)
    emit()
    return chunks
