"""Tantivy (Rust, BM25) keyword index for Quick Search. Also the lexical leg of hybrid search.

Why Tantivy rather than Elasticsearch/OpenSearch: it is embedded (no JVM, no extra
container), typically gives single-digit-ms query latency, runs CPU-only, and has a tiny
footprint. Since analysis happens in Python (``hams_rag.text.analyzer``), the engine only
sees pre-analyzed, whitespace-separated tokens. Index time and query time therefore share
exactly the same normalization, stemming and stopword logic.

Fields
------
* ``body_stem`` / ``title_stem``: Light10 / Snowball stems. Carry recall.
* ``body_exact`` / ``title_exact``: folded surface forms. Precision bonus plus phrase matching.
* ``chunk_id`` / ``doc_id``: raw, for deletion and lookup. Display text lives in the chunk
  store (one source of truth); fetching 10 rows by primary key costs well under 1 ms.

The title fields also contain the section path, so a query that matches a heading
("Delayed orders") boosts every chunk under that heading.
"""
from __future__ import annotations

import shutil
import threading
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import tantivy

from ..schema import Chunk
from ..text.analyzer import QueryTerms, analyze

_MAX_PHRASE_TERMS = 8


@dataclass
class KeywordHit:
    chunk_id: str
    doc_id: str
    score: float


def _build_schema() -> tantivy.Schema:
    sb = tantivy.SchemaBuilder()
    sb.add_text_field("chunk_id", stored=True, tokenizer_name="raw")
    sb.add_text_field("doc_id", stored=True, tokenizer_name="raw")
    for name in ("body_stem", "title_stem", "body_exact", "title_exact"):
        sb.add_text_field(name, stored=False, tokenizer_name="whitespace", index_option="position")
    return sb.build()


class KeywordIndex:
    def __init__(self, path: Path, writer_heap_bytes: int = 128_000_000):
        self.path = path
        self._heap = writer_heap_bytes
        self._write_lock = threading.Lock()
        self.schema = _build_schema()
        self._open()

    def _open(self) -> None:
        self.path.mkdir(parents=True, exist_ok=True)
        self.index = tantivy.Index(self.schema, path=str(self.path), reuse=True)
        self.index.reload()

    # ------------------------------------------------------------------ writes
    @staticmethod
    def _to_document(chunk: Chunk) -> tantivy.Document:
        body = analyze(chunk.text)
        head = analyze(f"{chunk.title} {chunk.section}")
        return tantivy.Document(
            chunk_id=chunk.chunk_id,
            doc_id=chunk.doc_id,
            body_stem=body.stems_str(),
            body_exact=body.exact_str(),
            title_stem=head.stems_str(),
            title_exact=head.exact_str(),
        )

    def replace_documents(self, doc_ids: Iterable[str], chunks: Iterable[Chunk]) -> int:
        """Delete all chunks of ``doc_ids`` and add ``chunks`` in one commit."""
        added = 0
        with self._write_lock:
            writer = self.index.writer(heap_size=self._heap, num_threads=1)
            try:
                for doc_id in doc_ids:
                    writer.delete_documents_by_term("doc_id", doc_id)
                for chunk in chunks:
                    writer.add_document(self._to_document(chunk))
                    added += 1
                writer.commit()
            except Exception:
                writer.rollback()
                raise
            finally:
                writer.wait_merging_threads()
            self.index.reload()
        return added

    def delete_document(self, doc_id: str) -> None:
        self.replace_documents([doc_id], [])

    def reset(self) -> None:
        with self._write_lock:
            shutil.rmtree(self.path, ignore_errors=True)
            self._open()

    # ------------------------------------------------------------------ reads
    def num_docs(self) -> int:
        return self.index.searcher().num_docs

    def build_query(self, terms: QueryTerms, boosts: dict[str, float], slop: int) -> tantivy.Query:
        Q, Occur, schema = tantivy.Query, tantivy.Occur, self.schema
        clauses: list[tuple] = []

        def add(field: str, value: str, weight: float) -> None:
            if weight > 0:
                clauses.append((Occur.Should, Q.boost_query(Q.term_query(schema, field, value), weight)))

        for t in terms.stems_unique:
            add("body_stem", t, boosts.get("body_stem", 1.0))
            add("title_stem", t, boosts.get("title_stem", 1.0))
        for t in terms.exact_unique:
            add("body_exact", t, boosts.get("body_exact", 0.0))
            add("title_exact", t, boosts.get("title_exact", 0.0))
        for code in terms.codes:  # exact code match is a strong signal
            add("body_exact", code, boosts.get("body_stem", 1.0) * 2)
            add("title_exact", code, boosts.get("title_stem", 1.0) * 2)
        if 2 <= len(terms.exact) <= _MAX_PHRASE_TERMS and boosts.get("phrase", 0) > 0:
            phrase = Q.phrase_query(schema, "body_exact", terms.exact, slop=slop)
            clauses.append((Occur.Should, Q.boost_query(phrase, boosts["phrase"])))
        return Q.boolean_query(clauses)

    def search(
        self, terms: QueryTerms, top_k: int, boosts: dict[str, float], slop: int = 2
    ) -> list[KeywordHit]:
        if terms.is_empty:
            return []
        query = self.build_query(terms, boosts, slop)
        searcher = self.index.searcher()
        hits = []
        for score, address in searcher.search(query, top_k).hits:
            doc = searcher.doc(address)
            hits.append(KeywordHit(doc["chunk_id"][0], doc["doc_id"][0], float(score)))
        return hits
