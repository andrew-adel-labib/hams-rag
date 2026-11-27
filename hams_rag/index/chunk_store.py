"""SQLite chunk store: the single source of truth for the knowledge bank.

Both the keyword index (Tantivy) and, from step 3, the vector index (Qdrant) are derived
from this store. Either one can be rebuilt from it at any time, and a re-ingested file can
replace its chunks atomically everywhere (delete by ``doc_id``, then insert).
"""
from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path

from ..schema import Chunk

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id      TEXT PRIMARY KEY,
    title       TEXT NOT NULL,
    source      TEXT NOT NULL,
    language    TEXT NOT NULL,
    sha256      TEXT NOT NULL,
    n_chunks    INTEGER NOT NULL,
    ingested_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    doc_id   TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    ord      INTEGER NOT NULL,
    title    TEXT NOT NULL,
    section  TEXT NOT NULL,
    text     TEXT NOT NULL,
    page     INTEGER,
    language TEXT NOT NULL,
    source   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id, ord);
CREATE TABLE IF NOT EXISTS chunk_questions (
    chunk_id TEXT NOT NULL,
    language TEXT NOT NULL,
    question TEXT NOT NULL,
    PRIMARY KEY (chunk_id, language, question)
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
INSERT OR IGNORE INTO meta(key, value) VALUES ('kb_version', '0');
"""

_CHUNK_COLS = "chunk_id, doc_id, ord, title, section, text, page, language, source"


class ChunkStore:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.executescript(_SCHEMA)
        self._lock = threading.RLock()

    @contextmanager
    def _tx(self):
        with self._lock:
            try:
                yield self._conn
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    # ------------------------------------------------------------------ versioning
    def _bump(self, conn) -> None:
        conn.execute("UPDATE meta SET value = CAST(CAST(value AS INTEGER) + 1 AS TEXT) WHERE key='kb_version'")

    def kb_version(self) -> str:
        with self._lock:
            return self._conn.execute("SELECT value FROM meta WHERE key='kb_version'").fetchone()[0]

    # ------------------------------------------------------------------ follow-up questions
    def add_questions(self, rows: Iterable[tuple[str, str, str]]) -> None:
        """rows: (chunk_id, language, question)."""
        with self._tx() as conn:
            conn.executemany("INSERT OR IGNORE INTO chunk_questions VALUES (?, ?, ?)", list(rows))

    def questions_for(self, chunk_ids: Iterable[str], language: str) -> list[tuple[str, str]]:
        ids = list(chunk_ids)
        if not ids:
            return []
        marks = ",".join("?" * len(ids))
        with self._lock:
            return self._conn.execute(
                f"SELECT chunk_id, question FROM chunk_questions WHERE language = ? AND chunk_id IN ({marks})",
                [language, *ids]).fetchall()

    def neighbours(self, chunk_id: str, radius: int = 1) -> list[str]:
        with self._lock:
            row = self._conn.execute("SELECT doc_id, ord FROM chunks WHERE chunk_id = ?", (chunk_id,)).fetchone()
            if not row:
                return []
            rows = self._conn.execute(
                "SELECT chunk_id FROM chunks WHERE doc_id = ? AND ord BETWEEN ? AND ? AND chunk_id != ? ORDER BY ord",
                (row[0], row[1] - radius, row[1] + radius, chunk_id)).fetchall()
        return [r[0] for r in rows]

    # ------------------------------------------------------------------ writes
    def upsert_document(
        self, doc_id: str, title: str, source: str, language: str, sha256: str, chunks: list[Chunk]
    ) -> None:
        with self._tx() as conn:
            conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            conn.execute(
                "INSERT INTO documents(doc_id, title, source, language, sha256, n_chunks) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (doc_id, title, source, language, sha256, len(chunks)),
            )
            self._bump(conn)
            conn.executemany(
                f"INSERT INTO chunks({_CHUNK_COLS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (c.chunk_id, c.doc_id, c.ord, c.title, c.section, c.text, c.page, c.language, c.source)
                    for c in chunks
                ],
            )

    def delete_document(self, doc_id: str) -> bool:
        with self._tx() as conn:
            cur = conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            conn.execute("DELETE FROM chunk_questions WHERE chunk_id LIKE ?", (doc_id + "#%",))
            self._bump(conn)
            return cur.rowcount > 0

    def clear(self) -> None:
        with self._tx() as conn:
            conn.execute("DELETE FROM chunks")
            conn.execute("DELETE FROM documents")
            conn.execute("DELETE FROM chunk_questions")
            self._bump(conn)

    # ------------------------------------------------------------------ reads
    def document_sha(self, doc_id: str) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT sha256 FROM documents WHERE doc_id = ?", (doc_id,)
            ).fetchone()
        return row[0] if row else None

    def list_documents(self) -> list[dict]:
        with self._lock:
            cur = self._conn.execute(
                "SELECT doc_id, title, source, language, n_chunks, ingested_at FROM documents ORDER BY doc_id"
            )
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]

    def get_chunks(self, chunk_ids: Iterable[str]) -> dict[str, Chunk]:
        ids = list(chunk_ids)
        if not ids:
            return {}
        marks = ",".join("?" * len(ids))
        with self._lock:
            rows = self._conn.execute(
                f"SELECT {_CHUNK_COLS} FROM chunks WHERE chunk_id IN ({marks})", ids
            ).fetchall()
        return {r[0]: Chunk(*r) for r in rows}

    def iter_chunks(self, batch_size: int = 1000) -> Iterator[Chunk]:
        offset = 0
        while True:
            with self._lock:
                rows = self._conn.execute(
                    f"SELECT {_CHUNK_COLS} FROM chunks ORDER BY doc_id, ord LIMIT ? OFFSET ?",
                    (batch_size, offset),
                ).fetchall()
            if not rows:
                return
            for r in rows:
                yield Chunk(*r)
            offset += batch_size

    def count_chunks(self) -> int:
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]

    def close(self) -> None:
        with self._lock:
            self._conn.close()
