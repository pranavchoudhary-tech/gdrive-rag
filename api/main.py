"""FastAPI service exposing /sync-drive, /sync-status/{job_id}, /ask, /documents, and /health."""

from __future__ import annotations

import asyncio
import threading
import uuid
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from api import config as C
from api.schemas import AskRequest, SyncRequest
from connectors.base import DriveConnector
from connectors.gdrive import GoogleDriveConnector
from connectors.local_mirror import LocalMirrorConnector
from embedding.embedder import EmbeddingError
from search.rag import LLMError, RAGService
from search.state import SyncStateDB
from search.store import FaissStore
from search.sync import run_sync

app = FastAPI(title="Google Drive RAG Knowledge Base", version="1.0.0")

state_db = SyncStateDB()
faiss_store = FaissStore()
rag_service = RAGService(faiss_store)

_jobs: dict[str, dict] = {}
_jobs_lock = threading.Lock()
_sync_lock = threading.Lock()


def build_connector() -> DriveConnector:
    if C.DRIVE_MODE == "local":
        if not C.LOCAL_DRIVE_DIR:
            raise RuntimeError("DRIVE_MODE=local requires LOCAL_DRIVE_DIR to be set.")
        return LocalMirrorConnector(C.LOCAL_DRIVE_DIR)
    if C.DRIVE_MODE == "gdrive":
        return GoogleDriveConnector()
    raise ValueError(f"Unsupported DRIVE_MODE: {C.DRIVE_MODE}")


def _run_sync_guarded(folder_id: str | None) -> dict:
    if not _sync_lock.acquire(blocking=False):
        raise RuntimeError("A sync job is already running.")
    try:
        connector = build_connector()
        return run_sync(connector, state_db, faiss_store, folder_id=folder_id)
    finally:
        _sync_lock.release()


def _execute_async_job(job_id: str, folder_id: str | None) -> None:
    with _jobs_lock:
        _jobs[job_id]["status"] = "running"
    try:
        report = _run_sync_guarded(folder_id)
        with _jobs_lock:
            _jobs[job_id]["status"] = "completed"
            _jobs[job_id]["result"] = report
            _jobs[job_id]["finished_at"] = datetime.now(timezone.utc).isoformat()
    except Exception as exc:
        with _jobs_lock:
            _jobs[job_id]["status"] = "failed"
            _jobs[job_id]["error"] = str(exc)
            _jobs[job_id]["finished_at"] = datetime.now(timezone.utc).isoformat()


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "drive_mode": C.DRIVE_MODE,
        "embed_provider": C.EMBED_PROVIDER,
        "embed_model": C.EMBED_MODEL,
        "chat_model": C.CHAT_MODEL,
        "indexed_chunks": len(faiss_store.chunks),
        "index_version": faiss_store.version,
        "fake_models": C.FAKE_MODELS,
    }


@app.get("/documents")
def list_documents() -> dict:
    docs = state_db.list_documents()
    return {
        "count": len(docs),
        "indexed_chunks": len(faiss_store.chunks),
        "documents": docs,
    }


@app.post("/sync-drive")
async def sync_drive(body: SyncRequest | None = None):
    req = body or SyncRequest()
    if req.async_mode:
        job_id = uuid.uuid4().hex[:12]
        with _jobs_lock:
            _jobs[job_id] = {
                "job_id": job_id,
                "status": "queued",
                "created_at": datetime.now(timezone.utc).isoformat(),
                "finished_at": None,
                "result": None,
                "error": None,
            }
        # Run blocking Drive I/O + embedding off the event loop.
        asyncio.create_task(asyncio.to_thread(_execute_async_job, job_id, req.folder_id))
        return JSONResponse(status_code=202, content={"job_id": job_id, "status": "queued"})

    try:
        report = await asyncio.to_thread(_run_sync_guarded, req.folder_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except EmbeddingError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except RuntimeError as exc:
        code = 409 if "already running" in str(exc).lower() else 500
        raise HTTPException(status_code=code, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Drive sync failed: {exc}") from exc
    return report


@app.get("/sync-status/{job_id}")
def sync_status(job_id: str) -> dict:
    with _jobs_lock:
        job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown sync job_id.")
    return job


@app.post("/ask")
def ask(body: AskRequest) -> dict:
    if len(faiss_store.chunks) == 0:
        raise HTTPException(
            status_code=409,
            detail="No documents indexed yet. Run POST /sync-drive first.",
        )
    try:
        return rag_service.ask(
            body.query,
            top_k=body.top_k,
            filters=body.filters.model_dump(),
        )
    except EmbeddingError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except LLMError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
