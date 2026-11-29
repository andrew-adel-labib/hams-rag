"""Mode 3: Interactive AI Search (multi-turn, session memory, rewriting, follow-ups).

Turn flow: load/create session -> lock -> detect language -> rewrite gate -> rewrite
-> Smart AI backbone with the standalone query and short history -> follow-ups -> save.
The answer language follows the CURRENT turn, so code-switching mid-conversation works.
"""
from __future__ import annotations

from collections.abc import AsyncIterator

from ..config import Settings
from ..generation.citations import strip_markers
from ..generation.smart import SmartSearchService
from ..index.chunk_store import ChunkStore
from ..text.lang import detect_language
from ..utils.timing import StageTimer
from .followups import suggest_followups
from .rewrite import needs_rewrite
from .sessions import SessionStore


class SessionNotFound(Exception):
    pass


class InteractiveService:
    def __init__(self, smart: SmartSearchService, rewriter, sessions: SessionStore, store: ChunkStore,
                 settings: Settings):
        self.smart, self.rewriter, self.sessions, self.store = smart, rewriter, sessions, store
        self.cfg = settings.rewriter
        self.settings = settings

    async def run(self, query: str, session_id: str | None = None,
                  include_contexts: bool = False, use_cache: bool = True) -> AsyncIterator[dict]:
        timer = StageTimer()
        if not session_id or session_id == "new":
            session_id = await self.sessions.create()
        async with self.sessions.lock(session_id):
            session = await self.sessions.get(session_id)
            if session is None:
                raise SessionNotFound(session_id)
            turns = session["turns"]
            turn_no = len(turns) + 1
            lang = detect_language(query, default=self.settings.default_language)
            history = [(t["query"], strip_markers(t["answer"])[:300]) for t in turns[-self.cfg.history_turns:]]

            rewritten, skipped = query, True
            with timer.stage("query_rewrite"):
                gate = needs_rewrite(query, turn_no) if self.cfg.gate_enabled else turn_no > 1
                if gate:
                    prev = turns[-1]["query_rewritten"] if turns else None
                    rewritten = await self.rewriter.rewrite(history, query, prev, use_cache=use_cache)
                    skipped = False

            final = None
            async for ev in self.smart.run(query, retrieval_query=rewritten, history=history[-2:], lang=lang,
                                           timer=timer, mode="interactive", use_cache=False,
                                           include_contexts=include_contexts):
                if ev["event"] == "final":
                    final = ev["data"]
                else:
                    yield ev
            followups = suggest_followups(self.store, [c["chunk_id"] for c in final["citations"]],
                                          lang.response_language, [t["query"] for t in turns] + [query, rewritten])
            turns.append({"query": query, "query_rewritten": rewritten, "language": lang.response_language,
                          "answer": final["answer"], "cited": [c["chunk_id"] for c in final["citations"]]})
            await self.sessions.save(session_id, session)

        payload = {"mode": "interactive", "session_id": session_id, "turn": turn_no, "query": query,
                   "query_rewritten": rewritten, "rewrite_skipped": skipped, **{
                       k: v for k, v in final.items() if k not in ("mode", "query", "latency_ms")},
                   "suggested_followups": followups}
        payload["latency_ms"] = {**final["latency_ms"], "total": timer.finish()["total"]}
        yield {"event": "final", "data": payload}

    async def answer(self, query: str, session_id: str | None = None, include_contexts: bool = False,
                     use_cache: bool = True) -> dict:
        final = None
        async for ev in self.run(query, session_id, include_contexts, use_cache):
            if ev["event"] == "final":
                final = ev["data"]
        return final
