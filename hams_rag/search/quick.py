"""Mode 1: Quick Search. Lexical BM25 only, no neural model and no LLM, CPU-only.

Latency stages reported (ms): ``preprocessing`` (language detection + analysis),
``search`` (Tantivy), ``postprocessing`` (chunk fetch + snippet extraction), ``total``.
HTTP serialization is measured separately by the API middleware (X-Process-Time-Ms) and
end-to-end by the benchmark client.
"""
from __future__ import annotations

from ..config import Settings
from ..index.chunk_store import ChunkStore
from ..index.keyword import KeywordIndex
from ..ingest.chunker import split_sentences
from ..schema import QuickSearchHit, QuickSearchResponse
from ..text.analyzer import QueryTerms, analyze, query_terms
from ..text.lang import detect_language
from ..utils.timing import StageTimer


def best_snippet(text: str, terms: QueryTerms, max_chars: int) -> str:
    """Return the densest window of whole sentences containing query terms."""
    sentences = split_sentences(text)
    if not sentences:
        return text[:max_chars]
    wanted = set(terms.stems_unique) | set(terms.codes)

    def score(sentence: str) -> int:
        a = analyze(sentence)
        return len(wanted & (set(a.stems) | set(a.codes)))

    scores = [score(s) for s in sentences]
    best = max(range(len(sentences)), key=lambda i: (scores[i], -i))
    lo = hi = best
    length = len(sentences[best])
    # Grow the window: prefer the following sentence (definitions usually precede details).
    while True:
        grew = False
        if hi + 1 < len(sentences) and length + len(sentences[hi + 1]) + 1 <= max_chars:
            hi += 1
            length += len(sentences[hi]) + 1
            grew = True
        if lo - 1 >= 0 and length + len(sentences[lo - 1]) + 1 <= max_chars:
            lo -= 1
            length += len(sentences[lo]) + 1
            grew = True
        if not grew:
            break
    snippet = " ".join(sentences[lo : hi + 1])
    truncated = len(snippet) > max_chars
    if truncated:  # a single sentence longer than the budget
        snippet = snippet[:max_chars].rsplit(" ", 1)[0]
    prefix = "…" if lo > 0 else ""
    suffix = "…" if truncated or hi < len(sentences) - 1 else ""
    return f"{prefix}{snippet}{suffix}"


class QuickSearchService:
    def __init__(self, keyword: KeywordIndex, store: ChunkStore, settings: Settings):
        self.keyword = keyword
        self.store = store
        self.cfg = settings.quick_search
        self.default_language = settings.default_language

    def search(self, query: str, top_k: int | None = None) -> QuickSearchResponse:
        top_k = min(top_k or self.cfg.default_top_k, self.cfg.max_top_k)
        timer = StageTimer()
        with timer.stage("preprocessing"):
            lang = detect_language(query, default=self.default_language)
            terms = query_terms(query)
        with timer.stage("search"):
            hits = self.keyword.search(terms, top_k, self.cfg.boosts, self.cfg.phrase_slop)
        with timer.stage("postprocessing"):
            chunks = self.store.get_chunks(h.chunk_id for h in hits)
            results = []
            for hit in hits:
                chunk = chunks.get(hit.chunk_id)
                if chunk is None:  # index/store drift; rebuild_keyword_index() repairs it
                    continue
                results.append(
                    QuickSearchHit(
                        doc_id=chunk.doc_id,
                        chunk_id=chunk.chunk_id,
                        title=chunk.title,
                        section=chunk.section or None,
                        snippet=best_snippet(chunk.text, terms, self.cfg.snippet_chars),
                        score=round(hit.score, 3),
                        source=chunk.source,
                        page=chunk.page,
                    )
                )
        return QuickSearchResponse(
            query=query,
            language_detected=lang.primary,
            code_switched=lang.code_switched,
            results=results,
            latency_ms=timer.finish(),
        )
