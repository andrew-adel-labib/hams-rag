"""Domain objects and API response models (payload shapes follow the assessment spec)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

Mode = Literal["quick_search", "smart_ai_search", "interactive"]


# --------------------------------------------------------------------------- domain
@dataclass
class Block:
    """A structural unit extracted from a source file (heading or paragraph)."""

    text: str
    page: int | None = None
    heading_level: int = 0  # 0 = body text, 1..6 = heading


@dataclass
class ParsedDocument:
    doc_id: str
    title: str
    source: str
    blocks: list[Block]
    language: str = "en"
    metadata: dict = field(default_factory=dict)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    ord: int
    title: str
    section: str
    text: str
    page: int | None
    language: str
    source: str

    def embedding_text(self) -> str:
        """Contextual header + body: the text the dense model sees (used from step 3)."""
        header = " | ".join(p for p in (self.title, self.section) if p)
        return f"{header}\n{self.text}" if header else self.text


# --------------------------------------------------------------------------- API
class SearchRequest(BaseModel):
    mode: Mode = "quick_search"
    query: str = Field(..., min_length=1, max_length=4000)
    top_k: int | None = Field(default=None, ge=1, le=100)
    session_id: str | None = None
    stream: bool = False
    # Skip the answer and query-rewrite caches for this request. The deployment keeps its caches; benchmarks set
    # this so that latency and throughput measure retrieval + generation, not cache hits on repeated test queries.
    no_cache: bool = False


class QuickSearchHit(BaseModel):
    doc_id: str
    chunk_id: str
    title: str
    section: str | None = None
    snippet: str
    score: float
    source: str
    page: int | None = None


class QuickSearchResponse(BaseModel):
    mode: Literal["quick_search"] = "quick_search"
    query: str
    language_detected: str
    code_switched: bool = False
    results: list[QuickSearchHit]
    latency_ms: dict[str, float]


class IngestFileResult(BaseModel):
    path: str
    doc_id: str | None = None
    status: Literal["added", "updated", "unchanged", "failed", "skipped"]
    chunks: int = 0
    error: str | None = None


class IngestReport(BaseModel):
    files: list[IngestFileResult]
    total_chunks: int
    elapsed_ms: float
