"""Builds every service from one ``Settings`` object (API, CLI, benchmarks share this)."""
from __future__ import annotations

from .config import Settings
from .generation.smart import SmartSearchService
from .interactive.rewrite import HeuristicRewriter, LLMRewriter
from .interactive.service import InteractiveService
from .interactive.sessions import build_session_store
from .knowledge_base import KnowledgeBase
from .models.embedder import build_embedder
from .models.llm import ExtractiveMockLLM, OpenAICompatLLM
from .models.reranker import build_reranker
from .search.hybrid import HybridRetriever
from .search.quick import QuickSearchService


def build_llm(cfg):
    if cfg.backend == "mock":
        return ExtractiveMockLLM()
    return OpenAICompatLLM(cfg.url, cfg.model, cfg.api_key, cfg.timeout_s, getattr(cfg, "enable_thinking", False))


class Runtime:
    def __init__(self, settings: Settings, with_ai: bool | None = None):
        self.settings = settings
        with_ai = settings.ai_modes_enabled if with_ai is None else with_ai
        self.embedder = build_embedder(settings.embedder) if with_ai else None
        self.kb = KnowledgeBase(settings, self.embedder)
        self.quick = QuickSearchService(self.kb.keyword, self.kb.store, settings)
        self.retriever = self.smart = self.interactive = None
        if with_ai:
            self.reranker = build_reranker(settings.reranker)
            self.llm = build_llm(settings.llm)
            self.retriever = HybridRetriever(self.kb.keyword, self.kb.dense, self.kb.store, self.reranker, settings)
            self.smart = SmartSearchService(self.retriever, self.llm, settings, self.kb.store.kb_version)
            rw = settings.rewriter
            rewriter = HeuristicRewriter() if rw.backend == "heuristic" else LLMRewriter(
                OpenAICompatLLM(rw.url, rw.model, rw.api_key, rw.timeout_s), rw.max_tokens)
            self.sessions = build_session_store(settings.sessions)
            self.interactive = InteractiveService(self.smart, rewriter, self.sessions, self.kb.store, settings)

    @property
    def ai_enabled(self) -> bool:
        return self.smart is not None
