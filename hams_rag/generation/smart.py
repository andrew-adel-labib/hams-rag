"""Mode 2: Smart AI Search (also the answering backbone of Interactive mode).

``run()`` is an async generator of events, so the same code serves streaming (SSE) and
non-streaming requests and the benchmarks:

    {"event": "meta",  "data": {...}}     language + retrieval timing, as soon as retrieval ends
    {"event": "token", "data": "..."}     answer text deltas
    {"event": "final", "data": payload}   the complete response in the assessment's format

Three layers against hallucination:
  1. retrieval gate: calibrated top reranker score < tau -> "not found", LLM is not called;
  2. model sentinel: the LLM answers exactly NOT_FOUND (trained by the generator LoRA);
  3. post-checks: no valid citation -> "not found"; numbers absent from cited chunks and
     language drift are flagged in ``grounding`` (and counted by the evaluation).
"""
from __future__ import annotations

import logging
from collections.abc import AsyncIterator

from ..config import Settings
from ..models.llm import LLM
from ..search.hybrid import HybridRetriever, RetrievalResult
from ..text.lang import LanguageInfo, detect_language
from ..text.normalize import normalize_for_search
from ..utils.cache import TTLCache
from ..utils.timing import StageTimer
from .citations import parse_citations, supporting_snippet
from .grounding import language_drift, unsupported_numbers, untranslated_terms
from .prompts import DEGRADED_MESSAGES, NOT_FOUND_MESSAGES, NOT_FOUND_TOKEN, build_answer_messages

log = logging.getLogger(__name__)


class SmartSearchService:
    def __init__(self, retriever: HybridRetriever, llm: LLM, settings: Settings, kb_version_fn=lambda: "0"):
        self.retriever, self.llm, self.settings = retriever, llm, settings
        self.kb_version = kb_version_fn
        self.cache = TTLCache(settings.cache.max_items, settings.cache.ttl_s) if settings.cache.enabled else None

    def _model_info(self) -> dict:
        r = self.retriever
        return {"profile": self.settings.profile,
                "embedder": r.dense.embedder.model_id if r.dense else None,
                "reranker": getattr(r.reranker, "model_id", None), "llm": self.llm.model_id}

    def _cache_key(self, query: str, language: str, history) -> tuple | None:
        if self.cache is None or history:
            return None
        return (normalize_for_search(query), language, self.kb_version(), self.settings.profile)

    async def answer(self, query: str, **kw) -> dict:
        final = None
        async for ev in self.run(query, **kw):
            if ev["event"] == "final":
                final = ev["data"]
        return final

    async def run(self, query: str, *, retrieval_query: str | None = None,
                  history: list[tuple[str, str]] | None = None, lang: LanguageInfo | None = None,
                  timer: StageTimer | None = None, mode: str = "smart_ai_search",
                  use_cache: bool = True, include_contexts: bool = False) -> AsyncIterator[dict]:
        timer = timer or StageTimer()
        with timer.stage("preprocessing"):
            lang = lang or detect_language(query, default=self.settings.default_language)
            out_lang = lang.response_language
            key = self._cache_key(retrieval_query or query, out_lang, history) if use_cache else None
            cached = self.cache.get(key) if key else None
        if cached is not None:
            payload = dict(cached, query=query, cache_hit=True)
            timer.mark("time_to_first_token")
            payload["latency_ms"] = timer.finish()
            yield {"event": "final", "data": payload}
            return

        retrieval: RetrievalResult = await self.retriever.retrieve(retrieval_query or query, timer)
        yield {"event": "meta", "data": {"language_detected": lang.primary, "response_language": out_lang,
                                         "retrieval_ms": timer.finish().get("retrieval")}}

        base = {"mode": mode, "query": query, "language_detected": lang.primary,
                "response_language": out_lang, "code_switched": lang.code_switched}
        if include_contexts:  # evaluation only: what the LLM saw (or would have seen)
            base["contexts"] = [{"chunk_id": c.chunk.chunk_id, "text": c.context_text or c.chunk.text,
                                 "relevance": c.relevance} for c in (retrieval.selected or retrieval.candidates[:5])]
            base["retrieved_ids"] = [c.chunk.chunk_id for c in retrieval.candidates]
        if retrieval.abstain:
            msg = NOT_FOUND_MESSAGES[out_lang]
            timer.mark("time_to_first_token")
            yield {"event": "token", "data": msg}
            payload = {**base, "answer": msg, "not_found": True, "not_found_reason": "retrieval_gate",
                       "citations": [], "top_relevance": round(retrieval.top_relevance, 4),
                       "grounding": {}, "model": self._model_info()}
            payload["latency_ms"] = timer.finish()
            yield {"event": "final", "data": payload}
            return

        with timer.stage("prompt_build"):
            ctx = [{"doc_id": c.chunk.doc_id, "page": c.chunk.page, "section": c.chunk.section,
                    "text": c.context_text} for c in retrieval.selected]
            messages = build_answer_messages(query, ctx, out_lang, history)

        # ---------------- generation (streamed). Hold back output while it could still be
        # the NOT_FOUND sentinel, so the sentinel itself is never shown to the user.
        raw, buffered, flushed, degraded = "", "", False, False
        with timer.stage("generation_total"):
            try:
                async for delta in self.llm.stream_chat(messages, self.settings.llm.max_tokens,
                                                        self.settings.llm.temperature):
                    raw += delta
                    if flushed:
                        yield {"event": "token", "data": delta}
                        continue
                    buffered += delta
                    stripped = buffered.lstrip()
                    if stripped and not NOT_FOUND_TOKEN.startswith(stripped[: len(NOT_FOUND_TOKEN)]):
                        timer.mark("time_to_first_token")
                        flushed = True
                        yield {"event": "token", "data": buffered}
            except Exception as exc:  # LLM down/timeout: degrade, never crash
                log.warning("LLM failure, degrading: %s", exc)
                degraded = True

        with timer.stage("postprocessing"):
            if degraded:
                payload = self._degraded(base, retrieval, out_lang)
            else:
                payload = self._finalize(base, raw, retrieval, out_lang)
            if payload["not_found"] or degraded:
                timer.mark("time_to_first_token")
                yield {"event": "token", "data": "" if flushed else payload["answer"]}
            if key and not degraded:
                self.cache.set(key, {k: v for k, v in payload.items() if k != "latency_ms"})
        payload["latency_ms"] = timer.finish()
        yield {"event": "final", "data": payload}

    # ------------------------------------------------------------------ helpers
    def _finalize(self, base: dict, raw: str, retrieval: RetrievalResult, out_lang: str) -> dict:
        selected = retrieval.selected
        if raw.strip().startswith(NOT_FOUND_TOKEN):
            return {**base, "answer": NOT_FOUND_MESSAGES[out_lang], "not_found": True,
                    "not_found_reason": "model", "citations": [], "grounding": {}, "model": self._model_info()}
        parsed = parse_citations(raw.strip(), len(selected))
        if not parsed.used:  # an uncited answer is treated as unsupported
            return {**base, "answer": NOT_FOUND_MESSAGES[out_lang], "not_found": True,
                    "not_found_reason": "no_valid_citation", "raw_answer": raw.strip(), "citations": [],
                    "grounding": {"invalid_citations": parsed.invalid}, "model": self._model_info()}
        citations, cited_texts = [], []
        for new_id, orig in enumerate(parsed.used, start=1):
            cand = selected[orig - 1]
            claims = [s for s, ids in parsed.sentence_cites if new_id in ids]
            cited_texts.append(cand.chunk.text)
            citations.append({
                "id": new_id, "doc_id": cand.chunk.doc_id, "chunk_id": cand.chunk.chunk_id,
                "title": cand.chunk.title, "section": cand.chunk.section or None,
                "snippet": supporting_snippet(cand.chunk.text, claims), "page": cand.chunk.page,
                "source": cand.chunk.source, "relevance": round(cand.relevance or 0.0, 4),
            })
        sources = [c.chunk.text for c in selected]
        grounding = {
            "unsupported_numbers": unsupported_numbers(parsed.text, cited_texts),
            "language_drift": language_drift(parsed.text, out_lang, sources),
            "untranslated_terms": untranslated_terms(parsed.text, out_lang, sources),
            "invalid_citations": parsed.invalid,
        }
        return {**base, "answer": parsed.text, "not_found": False, "citations": citations,
                "grounding": grounding, "model": self._model_info()}

    def _degraded(self, base: dict, retrieval: RetrievalResult, out_lang: str) -> dict:
        cites = [{"id": i, "doc_id": c.chunk.doc_id, "chunk_id": c.chunk.chunk_id, "title": c.chunk.title,
                  "section": c.chunk.section or None, "snippet": c.context_text[:240], "page": c.chunk.page,
                  "source": c.chunk.source, "relevance": round(c.relevance or 0.0, 4)}
                 for i, c in enumerate(retrieval.selected, start=1)]
        return {**base, "answer": DEGRADED_MESSAGES[out_lang], "not_found": False, "degraded": True,
                "citations": cites, "grounding": {}, "model": self._model_info()}
