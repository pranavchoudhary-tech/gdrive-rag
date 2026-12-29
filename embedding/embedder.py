"""Batch embedding wrapper supporting Ollama, SentenceTransformers, and offline fake mode."""

from __future__ import annotations

import hashlib
import re

import httpx
import numpy as np

from api import config as C

FAKE_DIM = 256
_st_model = None


class EmbeddingError(RuntimeError):
    """Raised when the configured embedding backend fails or is unreachable."""


def _fake_embed(text: str) -> np.ndarray:
    vec = np.zeros(FAKE_DIM, dtype="float32")
    for tok in re.findall(r"[a-z0-9]+", text.lower()):
        if len(tok) < 2:
            continue
        idx = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16) % FAKE_DIM
        vec[idx] += 1.0
    return vec


def _normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (mat / norms).astype("float32")


def _prefix(kind: str) -> str:
    if C.EMBED_PROVIDER == "ollama" and "nomic" in C.EMBED_MODEL.lower():
        return "search_document: " if kind == "doc" else "search_query: "
    if C.EMBED_PROVIDER == "ollama" and "mxbai" in C.EMBED_MODEL.lower():
        return "" if kind == "doc" else "Represent this sentence for searching relevant passages: "
    return ""


def _embed_ollama(texts: list[str]) -> np.ndarray:
    batches: list[np.ndarray] = []
    step = max(1, C.EMBED_BATCH_SIZE)
    for i in range(0, len(texts), step):
        batch = texts[i : i + step]
        try:
            resp = httpx.post(
                f"{C.OLLAMA_URL}/api/embed",
                json={"model": C.EMBED_MODEL, "input": batch},
                timeout=120.0,
            )
            resp.raise_for_status()
            embs = resp.json()["embeddings"]
            batches.append(np.array(embs, dtype="float32"))
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            raise EmbeddingError(f"Ollama embed failed: {exc}") from exc
    return np.vstack(batches)


def _embed_st(texts: list[str]) -> np.ndarray:
    global _st_model
    try:
        if _st_model is None:
            from sentence_transformers import SentenceTransformer

            _st_model = SentenceTransformer(C.EMBED_MODEL)
        arr = _st_model.encode(
            texts,
            batch_size=max(1, C.EMBED_BATCH_SIZE),
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(arr, dtype="float32")
    except Exception as exc:
        raise EmbeddingError(f"SentenceTransformers embed failed: {exc}") from exc


def embed_texts(texts: list[str], kind: str = "doc") -> np.ndarray:
    """Embed texts in batches and return L2-normalised float32 vectors (n, d)."""
    if not texts:
        return np.empty((0, FAKE_DIM), dtype="float32")

    if C.FAKE_MODELS:
        return _normalize(np.stack([_fake_embed(t) for t in texts]))

    pref = _prefix(kind)
    prepared = [pref + t for t in texts] if pref else texts

    if C.EMBED_PROVIDER == "ollama":
        return _normalize(_embed_ollama(prepared))
    if C.EMBED_PROVIDER == "sentence-transformers":
        return _normalize(_embed_st(prepared))
    raise ValueError(f"Unsupported EMBED_PROVIDER: {C.EMBED_PROVIDER}")
