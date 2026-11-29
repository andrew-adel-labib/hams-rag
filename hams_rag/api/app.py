"""FastAPI service: ONE endpoint (`POST /v1/search`) for all three modes, plus KB management.

    uvicorn hams_rag.api.app:app --host 0.0.0.0 --port 8000
    HAMS_PROFILE=mock uvicorn hams_rag.api.app:app      # CPU-only, no GPU services needed

* quick_search    : synchronous, CPU-bound -> threadpool.
* smart_ai_search : async; JSON, or server-sent events with {"stream": true}.
* interactive     : async; same, plus session memory (session_id "new" or omitted starts one).

SSE events: `meta`, `token` (text deltas), `final` (the full payload). The web UI in
demo/web is served at "/".
"""
from __future__ import annotations

import json
import logging
import re
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import httpx
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from .. import __version__
from ..config import PROJECT_ROOT, Settings, load_settings
from ..interactive.service import SessionNotFound
from ..runtime import Runtime
from ..schema import IngestFileResult, IngestReport, SearchRequest

log = logging.getLogger("hams_rag.api")
_SAFE_NAME_RE = re.compile(r"[^\w.\-]+", re.UNICODE)
WEB_DIR = PROJECT_ROOT / "demo" / "web"


def _sse(event: dict) -> str:
    return f"event: {event['event']}\ndata: {json.dumps(event['data'], ensure_ascii=False)}\n\n"


async def _probe(url: str, path: str) -> bool:
    try:
        async with httpx.AsyncClient(timeout=1.5) as c:
            return (await c.get(url.rstrip("/") + path)).status_code < 500
    except Exception:
        return False


def create_app(settings: Settings | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        rt = Runtime(settings or load_settings())
        app.state.rt = rt
        rt.quick.search("warmup الضمان", top_k=1)
        log.info("loaded profile=%s %s", rt.settings.profile, rt.kb.stats())
        yield
        rt.kb.store.close()

    app = FastAPI(title="Hams RAG", version=__version__, lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    @app.middleware("http")
    async def timing_and_request_id(request: Request, call_next):
        t0 = time.perf_counter()
        rid = request.headers.get("X-Request-Id") or uuid.uuid4().hex[:12]
        response = await call_next(request)
        response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - t0) * 1000:.2f}"
        response.headers["X-Request-Id"] = rid
        return response

    def rt() -> Runtime:
        return app.state.rt

    def require_ai() -> Runtime:
        if not rt().ai_enabled:
            raise HTTPException(status_code=503, detail="AI modes are disabled in this deployment profile")
        return rt()

    # ------------------------------------------------------------------ search (all modes)
    @app.post("/v1/search")
    async def search(req: SearchRequest):
        if req.mode == "quick_search":
            return (await run_in_threadpool(rt().quick.search, req.query, req.top_k)).model_dump()
        r = require_ai()
        if req.mode == "smart_ai_search":
            if req.stream:
                return StreamingResponse((_sse(ev) async for ev in r.smart.run(req.query, use_cache=not req.no_cache)),
                                         media_type="text/event-stream")
            return await r.smart.answer(req.query, use_cache=not req.no_cache)
        try:  # interactive
            if req.stream:
                gen = r.interactive.run(req.query, req.session_id, use_cache=not req.no_cache)
                first = await gen.__anext__()  # surfaces SessionNotFound before streaming starts

                async def stream():
                    yield _sse(first)
                    async for ev in gen:
                        yield _sse(ev)

                return StreamingResponse(stream(), media_type="text/event-stream")
            return await r.interactive.answer(req.query, req.session_id, use_cache=not req.no_cache)
        except SessionNotFound:
            raise HTTPException(status_code=404, detail="session not found or expired; send session_id 'new'") from None

    @app.get("/v1/sessions/{session_id}")
    async def get_session(session_id: str):
        data = await require_ai().sessions.get(session_id)
        if data is None:
            raise HTTPException(status_code=404, detail="session not found")
        return data

    @app.delete("/v1/sessions/{session_id}")
    async def delete_session(session_id: str):
        return {"deleted": await require_ai().sessions.delete(session_id)}

    @app.get("/v1/debug/retrieval")
    async def debug_retrieval(query: str, k: int = 5):
        """Top-k per retrieval configuration (demo: base vs fine-tuned side by side)."""
        r = require_ai()
        out = {"profile": r.settings.profile, "query": query}
        for mode in ("bm25", "dense", "hybrid", "hybrid_rerank"):
            ids = await r.retriever.rank(query, mode, k)
            chunks = r.kb.store.get_chunks(ids)
            out[mode] = [{"chunk_id": i, "title": chunks[i].title, "section": chunks[i].section}
                         for i in ids if i in chunks]
        return out

    # ------------------------------------------------------------------ knowledge base
    @app.post("/v1/ingest", response_model=IngestReport)
    def ingest(files: Annotated[list[UploadFile], File()]):
        s = rt().settings
        t0 = time.perf_counter()
        results: list[IngestFileResult] = []
        max_bytes = s.ingestion.max_upload_mb * 1024 * 1024
        s.paths.uploads_dir.mkdir(parents=True, exist_ok=True)
        for upload in files:
            name = _SAFE_NAME_RE.sub("_", Path(upload.filename or "upload").name).strip("._") or "upload"
            ext = Path(name).suffix.lower()
            if ext not in s.ingestion.allowed_extensions:
                results.append(IngestFileResult(path=name, status="skipped", error=f"unsupported extension {ext!r}"))
                continue
            dest = s.paths.uploads_dir / name
            size = 0
            with open(dest, "wb") as out:
                while chunk := upload.file.read(1 << 20):
                    size += len(chunk)
                    if size > max_bytes:
                        break
                    out.write(chunk)
            if size > max_bytes:
                dest.unlink(missing_ok=True)
                results.append(IngestFileResult(path=name, status="failed", error="file too large"))
                continue
            results.append(rt().kb.ingest_file(dest))
        return IngestReport(files=results, total_chunks=sum(r.chunks for r in results),
                            elapsed_ms=round((time.perf_counter() - t0) * 1000, 1))

    @app.get("/v1/documents")
    def list_documents():
        return rt().kb.store.list_documents()

    @app.delete("/v1/documents/{doc_id}")
    def delete_document(doc_id: str):
        if not rt().kb.delete_document(doc_id):
            raise HTTPException(status_code=404, detail="document not found")
        return {"deleted": doc_id}

    # ------------------------------------------------------------------ ops
    @app.get("/health")
    async def health():
        r = rt()
        s = r.settings
        components = {}
        if r.ai_enabled:
            if s.embedder.backend == "tei":
                components["embedder"] = await _probe(s.embedder.url, "/health")
            if s.reranker.backend == "tei":
                components["reranker"] = await _probe(s.reranker.url, "/health")
            if s.llm.backend == "openai":
                components["llm"] = await _probe(s.llm.url, "/models")
            if s.rewriter.backend == "openai":
                components["rewriter"] = await _probe(s.rewriter.url, "/models")
        ok = all(components.values()) if components else True
        return JSONResponse(status_code=200, content={
            "status": "ok" if ok else "degraded", "version": __version__, "profile": s.profile,
            "modes": {"quick_search": True, "smart_ai_search": r.ai_enabled, "interactive": r.ai_enabled},
            "components": components, **r.kb.stats()})

    if (WEB_DIR / "index.html").exists():
        app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")
    return app


app = create_app()
