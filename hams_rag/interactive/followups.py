"""Suggested follow-up questions with zero LLM cost.

Questions generated per chunk during data preparation (and at ingestion) live in the chunk
store. For an answer we take questions attached to the cited chunks and their neighbouring
sections, in the current turn's language, and drop any too similar to a question already
asked in the session (stem Jaccard >= 0.5). Fallback for documents ingested without
questions: turn neighbouring section headings into questions.
"""
from __future__ import annotations

from ..index.chunk_store import ChunkStore
from ..text.analyzer import analyze


def _jaccard(a: str, b: str) -> float:
    sa, sb = set(analyze(a).stems), set(analyze(b).stems)
    return len(sa & sb) / len(sa | sb) if sa and sb else 0.0


def suggest_followups(store: ChunkStore, cited_chunk_ids: list[str], language: str,
                      asked: list[str], k: int = 3) -> list[str]:
    pool_ids = list(dict.fromkeys(cited_chunk_ids + [n for c in cited_chunk_ids for n in store.neighbours(c)]))
    candidates = [q for _, q in store.questions_for(pool_ids, language)]
    if not candidates:  # fallback: neighbouring section headings
        for cid, chunk in store.get_chunks(pool_ids).items():
            section = (chunk.section or "").split(" > ")[-1]
            if section and cid not in cited_chunk_ids:
                candidates.append(f"ماذا عن {section}؟" if language == "ar" else f"What about {section}?")
    out: list[str] = []
    for q in candidates:
        if any(_jaccard(q, a) >= 0.5 for a in asked + out):
            continue
        out.append(q)
        if len(out) >= k:
            break
    return out
