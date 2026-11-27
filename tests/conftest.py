import asyncio
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hams_rag.config import PathsConfig, Settings, load_settings
from hams_rag.knowledge_base import KnowledgeBase
from hams_rag.search.quick import QuickSearchService

SAMPLE_DOCS = ROOT / "demo" / "sample_docs"


def _paths(tmp_path: Path) -> PathsConfig:
    return PathsConfig(corpus_dir=tmp_path / "corpus", index_dir=tmp_path / "index", uploads_dir=tmp_path / "uploads",
                       results_dir=tmp_path / "results").resolved()


@pytest.fixture()
def settings(tmp_path) -> Settings:
    """Quick-Search-only settings (no AI services needed)."""
    s = Settings(ai_modes_enabled=False)
    s.paths = _paths(tmp_path)
    return s


@pytest.fixture()
def mock_settings(tmp_path) -> Settings:
    """Full pipeline with deterministic CPU stand-ins (hash embedder, lexical reranker,
    extractive LLM, heuristic rewriter, embedded Qdrant, in-memory sessions)."""
    s = load_settings(profile="mock")
    s.paths = _paths(tmp_path)
    s.vector_store.collection = f"test_{tmp_path.name}"
    return s


@pytest.fixture()
def kb(settings) -> KnowledgeBase:
    kb = KnowledgeBase(settings)
    report = kb.ingest_path(SAMPLE_DOCS)
    assert all(f.status == "added" for f in report.files), report
    return kb


@pytest.fixture()
def quick(kb, settings) -> QuickSearchService:
    return QuickSearchService(kb.keyword, kb.store, settings)


@pytest.fixture()
def runtime(mock_settings):
    from hams_rag.runtime import Runtime

    rt = Runtime(mock_settings)
    report = rt.kb.ingest_path(SAMPLE_DOCS)
    assert all(f.status == "added" for f in report.files), report
    return rt


@pytest.fixture()
def run():
    return lambda coro: asyncio.run(coro)


@pytest.fixture()
def corpus_copy(tmp_path) -> Path:
    dst = tmp_path / "corpus_copy"
    shutil.copytree(SAMPLE_DOCS, dst)
    return dst
