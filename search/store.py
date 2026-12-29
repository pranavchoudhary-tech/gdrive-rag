"""FAISS IndexFlatIP store paired with JSON chunk metadata and atomic disk persistence."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import faiss
import numpy as np

from api import config as C
from processing.chunker import is_archive_folder, is_restricted_folder


def matches_filters(chunk: dict, filters: dict) -> bool:
    if filters.get("exclude_archive", True) and chunk.get("is_archive"):
        return False
    if not filters.get("include_restricted", False) and chunk.get("is_restricted"):
        return False

    folders = filters.get("folders")
    if folders:
        norm_allowed = [f.strip("/").lower() for f in folders if f.strip("/")]
        c_folder = (chunk.get("folder_path") or "").strip("/").lower()
        if not any(c_folder == a or c_folder.startswith(a + "/") for a in norm_allowed):
            return False

    file_types = filters.get("file_types")
    if file_types:
        allowed_types = {ft.lower().lstrip(".") for ft in file_types if ft.strip()}
        if (chunk.get("file_type") or "").lower() not in allowed_types:
            return False

    doc_ids = filters.get("doc_ids")
    if doc_ids and chunk.get("doc_id") not in set(doc_ids):
        return False

    return True


class FaissStore:
    def __init__(self, data_dir: str | Path | None = None) -> None:
        self.data_dir = Path(data_dir or C.DATA_DIR)
        self.index_path = self.data_dir / "faiss.index"
        self.chunks_path = self.data_dir / "chunks.json"
        self.vectors_path = self.data_dir / "vectors.npy"
        self._lock = threading.RLock()
        self.chunks: list[dict] = []
        self.vectors: np.ndarray = np.empty((0, 0), dtype="float32")
        self.index: faiss.IndexFlatIP | None = None
        self.version: int = 0
        self.load()

    def _rebuild_index(self) -> None:
        if len(self.chunks) == 0 or self.vectors.size == 0:
            self.index = None
            return
        dim = self.vectors.shape[1]
        idx = faiss.IndexFlatIP(dim)
        idx.add(np.ascontiguousarray(self.vectors, dtype="float32"))
        self.index = idx

    def load(self) -> None:
        with self._lock:
            if not (self.chunks_path.exists() and self.vectors_path.exists()):
                self.chunks = []
                self.vectors = np.empty((0, 0), dtype="float32")
                self.index = None
                return
            with open(self.chunks_path, "r", encoding="utf-8") as f:
                self.chunks = json.load(f)
            self.vectors = np.load(self.vectors_path).astype("float32", copy=False)
            if self.index_path.exists() and len(self.chunks) > 0:
                self.index = faiss.read_index(str(self.index_path))
            else:
                self._rebuild_index()

    def save(self) -> None:
        with self._lock:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            chunks_tmp = self.data_dir / "chunks.json.tmp"
            with open(chunks_tmp, "w", encoding="utf-8") as f:
                json.dump(self.chunks, f, ensure_ascii=False, indent=2)
            os.replace(chunks_tmp, self.chunks_path)

            vec_tmp = self.data_dir / "vectors.tmp.npy"
            with open(vec_tmp, "wb") as f:
                np.save(f, self.vectors.astype("float32", copy=False))
            os.replace(vec_tmp, self.vectors_path)

            if self.index is not None:
                idx_tmp = self.data_dir / "faiss.index.tmp"
                faiss.write_index(self.index, str(idx_tmp))
                os.replace(idx_tmp, self.index_path)
            elif self.index_path.exists():
                self.index_path.unlink()

    def _remove_doc_unlocked(self, doc_id: str) -> bool:
        keep = [i for i, ch in enumerate(self.chunks) if ch["doc_id"] != doc_id]
        if len(keep) == len(self.chunks):
            return False
        self.chunks = [self.chunks[i] for i in keep]
        if keep:
            self.vectors = self.vectors[keep]
        else:
            self.vectors = np.empty((0, 0), dtype="float32")
        return True

    def upsert_doc(self, doc_id: str, new_chunks: list[dict], new_vectors: np.ndarray) -> None:
        with self._lock:
            self._remove_doc_unlocked(doc_id)
            if new_chunks:
                arr = np.asarray(new_vectors, dtype="float32")
                if self.vectors.size == 0:
                    self.vectors = arr
                else:
                    if self.vectors.shape[1] != arr.shape[1]:
                        raise ValueError(
                            f"Embedding dim mismatch: index has {self.vectors.shape[1]}, got {arr.shape[1]}"
                        )
                    self.vectors = np.vstack([self.vectors, arr])
                self.chunks.extend(new_chunks)
            self.version += 1

    def update_doc_metadata(self, doc_id: str, file_name: str, folder_path: str) -> bool:
        """Update file name / folder path in-place without re-embedding chunks."""
        changed = False
        arch = is_archive_folder(folder_path)
        restr = is_restricted_folder(folder_path)
        with self._lock:
            for ch in self.chunks:
                if ch["doc_id"] == doc_id:
                    ch["file_name"] = file_name
                    ch["folder_path"] = folder_path
                    ch["is_archive"] = arch
                    ch["is_restricted"] = restr
                    changed = True
            if changed:
                self.version += 1
        return changed

    def delete_doc(self, doc_id: str) -> bool:
        with self._lock:
            removed = self._remove_doc_unlocked(doc_id)
            if removed:
                self.version += 1
            return removed

    def finalize_and_save(self) -> None:
        with self._lock:
            self._rebuild_index()
            self.save()

    def search_dense(
        self,
        query_vec: np.ndarray,
        top_k: int,
        filters: dict | None = None,
    ) -> list[tuple[int, float]]:
        """Return [(chunk_idx, cosine_score)] filtered by metadata."""
        filters = filters or {}
        with self._lock:
            if self.index is None or len(self.chunks) == 0:
                return []
            # Over-fetch via FAISS when filtering so we don't starve results if Archive/Restricted rank high.
            fetch_k = len(self.chunks) if filters else min(max(top_k * 5, 25), len(self.chunks))
            q = np.asarray(query_vec, dtype="float32").reshape(1, -1)
            scores, indices = self.index.search(q, fetch_k)
            out: list[tuple[int, float]] = []
            for idx, sc in zip(indices[0], scores[0]):
                if idx < 0:
                    continue
                if matches_filters(self.chunks[int(idx)], filters):
                    out.append((int(idx), float(sc)))
            return out

    def filtered_indices(self, filters: dict | None = None) -> list[int]:
        filters = filters or {}
        with self._lock:
            return [i for i, ch in enumerate(self.chunks) if matches_filters(ch, filters)]
