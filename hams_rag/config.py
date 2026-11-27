"""Typed configuration.

Layering (later wins):
  1. ``configs/serving_config.yaml``          (base settings)
  2. ``configs/profiles/<profile>.yaml``        (model choice: base | finetuned | mock)
  3. ``configs/calibration_<profile>.yaml``     (reranker calibration + abstention threshold)
  4. environment overrides ``HAMS__SECTION__KEY=value`` (e.g. HAMS__LLM__URL=http://vllm:8000)

Profiles keep the before/after comparison honest: base and finetuned differ ONLY in model
paths, never in code, prompts, chunking or top-k. Relative paths resolve against the
project root, not the CWD.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT_ROOT / "configs"
DEFAULT_CONFIG = CONFIG_DIR / "serving_config.yaml"


def _fix(p: Path) -> Path:
    return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()


class PathsConfig(BaseModel):
    corpus_dir: Path = Path("data/corpus")
    index_dir: Path = Path("data/index")
    uploads_dir: Path = Path("data/uploads")
    results_dir: Path = Path("results")
    data_dir: Path = Path("data")
    models_dir: Path = Path("models")

    def resolved(self) -> PathsConfig:
        return PathsConfig(**{k: _fix(v) for k, v in self.model_dump().items()})

    @property
    def chunk_store(self) -> Path:
        return self.index_dir / "kb.sqlite"

    @property
    def keyword_index(self) -> Path:
        return self.index_dir / "keyword"

    @property
    def qdrant_local(self) -> Path:
        return self.index_dir / "qdrant"


class ChunkingConfig(BaseModel):
    target_words: int = 160
    max_words: int = 240
    overlap_words: int = 30


class QuickSearchConfig(BaseModel):
    default_top_k: int = 10
    max_top_k: int = 50
    boosts: dict[str, float] = Field(
        default_factory=lambda: {"body_stem": 1.0, "title_stem": 1.6, "body_exact": 0.5,
                                 "title_exact": 0.6, "phrase": 1.5}
    )
    phrase_slop: int = 2
    snippet_chars: int = 260


class IngestionConfig(BaseModel):
    allowed_extensions: list[str] = Field(
        default_factory=lambda: [".pdf", ".docx", ".txt", ".md", ".html", ".htm"]
    )
    max_upload_mb: int = 25
    doc_mixed_threshold: float = 0.05
    embed_batch_size: int = 32


class EmbedderConfig(BaseModel):
    backend: Literal["tei", "local", "hash"] = "tei"
    url: str = "http://localhost:8081"
    model: str = "BAAI/bge-m3"          # HF id or local path (local backend) / label (tei)
    revision: str = "main"
    dim: int = 1024                     # Matryoshka truncation if < native dim
    max_length: int = 512
    timeout_s: float = 10.0
    dtype: Literal["auto", "float16", "float32"] = "auto"   # local backend: auto = FP16 on CUDA (as TEI)


class RerankerConfig(BaseModel):
    backend: Literal["tei", "local", "lexical"] = "tei"
    url: str = "http://localhost:8082"
    model: str = "BAAI/bge-reranker-v2-m3"
    max_length: int = 512
    timeout_s: float = 10.0
    dtype: Literal["auto", "float16", "float32"] = "auto"   # local backend: auto = FP16 on CUDA (as TEI)
    # Platt scaling sigmoid(a*logit+b), fitted by scripts/calibrate_reranker.py
    calib_a: float = 1.0
    calib_b: float = 0.0
    abstain_threshold: float = 0.15     # tau: calibrated top score below => "not found"


class VectorStoreConfig(BaseModel):
    backend: Literal["qdrant", "qdrant_local"] = "qdrant"
    url: str = "http://localhost:6333"
    collection: str = "kb_chunks"
    hnsw_m: int = 16
    hnsw_ef_construct: int = 128
    hnsw_ef: int = 128
    int8_quantization: bool = True
    oversampling: float = 2.0


class RetrievalConfig(BaseModel):
    bm25_top_k: int = 50
    dense_top_k: int = 50
    rrf_k: int = 60
    dense_weight: float = 1.0
    bm25_weight: float = 1.0
    rerank_top_k: int = 20
    final_top_k: int = 5
    keep_min_relevance: float = 0.05    # drop reranked chunks below this calibrated score
    context_token_budget: int = 2500
    per_chunk_token_budget: int = 700


class LLMConfig(BaseModel):
    backend: Literal["openai", "mock"] = "openai"
    url: str = "http://localhost:8001/v1"
    model: str = "Qwen/Qwen3-4B-AWQ"     # served model name or LoRA name in vLLM
    api_key: str = "EMPTY"
    max_tokens: int = 160
    temperature: float = 0.0
    timeout_s: float = 30.0
    enable_thinking: bool = False


class RewriterConfig(BaseModel):
    backend: Literal["openai", "heuristic"] = "openai"
    url: str = "http://localhost:8002/v1"
    model: str = "Qwen/Qwen3-1.7B"
    api_key: str = "EMPTY"
    max_tokens: int = 48
    timeout_s: float = 5.0
    history_turns: int = 3
    gate_enabled: bool = True


class SessionConfig(BaseModel):
    backend: Literal["valkey", "memory"] = "valkey"
    url: str = "redis://localhost:6379/0"
    ttl_s: int = 1800
    max_turns: int = 20
    lock_ttl_s: int = 30


class CacheConfig(BaseModel):
    enabled: bool = True
    max_items: int = 2048
    ttl_s: int = 600


class Settings(BaseModel):
    profile: str = "finetuned"
    paths: PathsConfig = Field(default_factory=PathsConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    quick_search: QuickSearchConfig = Field(default_factory=QuickSearchConfig)
    ingestion: IngestionConfig = Field(default_factory=IngestionConfig)
    embedder: EmbedderConfig = Field(default_factory=EmbedderConfig)
    reranker: RerankerConfig = Field(default_factory=RerankerConfig)
    vector_store: VectorStoreConfig = Field(default_factory=VectorStoreConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    rewriter: RewriterConfig = Field(default_factory=RewriterConfig)
    sessions: SessionConfig = Field(default_factory=SessionConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    default_language: str = "en"
    ai_modes_enabled: bool = True

    def model_post_init(self, context, /) -> None:
        self.paths = self.paths.resolved()


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in (override or {}).items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _env_overrides() -> dict:
    out: dict = {}
    for key, value in os.environ.items():
        if not key.startswith("HAMS__"):
            continue
        parts = [p.lower() for p in key[6:].split("__") if p]
        node = out
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(value)  # typed: "1.5" -> 1.5, "true" -> True
    return out


def load_settings(path: str | Path | None = None, profile: str | None = None) -> Settings:
    cfg_path = Path(path or os.environ.get("HAMS_CONFIG", DEFAULT_CONFIG))
    data: dict = {}
    if cfg_path.exists():
        data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    profile = profile or os.environ.get("HAMS_PROFILE") or data.get("profile") or "finetuned"
    prof_path = CONFIG_DIR / "profiles" / f"{profile}.yaml"
    if prof_path.exists():
        data = _deep_merge(data, yaml.safe_load(prof_path.read_text(encoding="utf-8")) or {})
    calib = CONFIG_DIR / f"calibration_{profile}.yaml"  # written by scripts/calibrate_reranker.py
    if calib.exists():
        data = _deep_merge(data, yaml.safe_load(calib.read_text(encoding="utf-8")) or {})
    data = _deep_merge(data, _env_overrides())
    data["profile"] = profile
    return Settings(**data)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()
