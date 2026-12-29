"""Incremental Google Drive -> FAISS sync pipeline."""

from __future__ import annotations

import logging
import time

from api import config as C
from connectors.base import DriveConnector, DriveFile
from embedding.embedder import embed_texts
from processing.chunker import chunk_document, content_hash, is_archive_folder, text_for_embedding
from processing.parsers import ParseError, parse_document
from .state import SyncStateDB
from .store import FaissStore

logger = logging.getLogger(__name__)


def _needs_reindex(existing: dict | None, item: DriveFile) -> bool:
    if existing is None or existing["status"] not in ("indexed", "skipped_duplicate"):
        return True
    if item.md5_checksum and existing.get("md5_checksum"):
        return item.md5_checksum != existing["md5_checksum"]
    # Native Google Docs don't expose md5Checksum; fall back to modifiedTime.
    return item.modified_time != existing.get("modified_time", "")


def run_sync(
    connector: DriveConnector,
    state: SyncStateDB,
    store: FaissStore,
    folder_id: str | None = None,
) -> dict:
    """Sync Drive files incrementally into SQLite + FAISS and return a structured report."""
    t0 = time.time()
    drive_files = connector.list_files(folder_id=folder_id)

    # Process non-Archive files first so duplicate archived copies get skipped cleanly.
    drive_files.sort(key=lambda f: (is_archive_folder(f.folder_path), f.folder_path, f.file_name))

    existing_map = state.get_all()
    seen_ids: set[str] = set()
    active_hashes: dict[str, str] = {}  # content_hash -> doc_id
    changed_index = False

    summary = {
        "added": [],
        "updated": [],
        "renamed": [],
        "deleted": [],
        "unchanged": [],
        "skipped": [],
        "flagged_injection": [],
    }

    # Pre-seed active_hashes for unchanged active files so duplicates stay skipped on re-sync.
    for item in drive_files:
        ex = existing_map.get(item.doc_id)
        if ex and ex["status"] == "indexed" and not _needs_reindex(ex, item) and ex.get("content_hash"):
            active_hashes.setdefault(ex["content_hash"], item.doc_id)

    for item in drive_files:
        seen_ids.add(item.doc_id)
        existing = existing_map.get(item.doc_id)

        if not item.is_supported:
            if existing and existing["status"] == "indexed":
                store.delete_doc(item.doc_id)
                changed_index = True
            state.upsert(
                doc_id=item.doc_id,
                file_name=item.file_name,
                folder_path=item.folder_path,
                mime_type=item.mime_type,
                modified_time=item.modified_time,
                md5_checksum=item.md5_checksum,
                content_hash=None,
                status="skipped",
                error_reason="unsupported_mime_type",
            )
            summary["skipped"].append(
                {"file_name": item.file_name, "folder_path": item.folder_path, "reason": "unsupported_mime_type"}
            )
            continue

        # Fast path: file bytes didn't change, check whether it was just renamed/moved.
        if existing and existing["status"] == "indexed" and not _needs_reindex(existing, item):
            active_hashes.setdefault(existing.get("content_hash") or "", item.doc_id)
            if existing["file_name"] != item.file_name or existing["folder_path"] != item.folder_path:
                store.update_doc_metadata(item.doc_id, item.file_name, item.folder_path)
                state.update_metadata_only(item.doc_id, item.file_name, item.folder_path, item.modified_time)
                changed_index = True
                summary["renamed"].append(
                    {
                        "doc_id": item.doc_id,
                        "old_name": existing["file_name"],
                        "new_name": item.file_name,
                        "folder_path": item.folder_path,
                    }
                )
            else:
                summary["unchanged"].append(item.file_name)
            continue

        try:
            raw_bytes, effective_mime = connector.download_file(item)
            pages = parse_document(raw_bytes, effective_mime)
        except ParseError as exc:
            logger.warning("Skipping %s (%s): %s", item.file_name, exc.reason, exc.message)
            if existing and existing["status"] == "indexed":
                store.delete_doc(item.doc_id)
                changed_index = True
            state.upsert(
                doc_id=item.doc_id,
                file_name=item.file_name,
                folder_path=item.folder_path,
                mime_type=item.mime_type,
                modified_time=item.modified_time,
                md5_checksum=item.md5_checksum,
                content_hash=None,
                status="skipped",
                error_reason=exc.reason,
            )
            summary["skipped"].append(
                {"file_name": item.file_name, "folder_path": item.folder_path, "reason": exc.reason}
            )
            continue
        except Exception as exc:
            logger.exception("Failed downloading/processing %s", item.file_name)
            summary["skipped"].append(
                {"file_name": item.file_name, "folder_path": item.folder_path, "reason": f"error: {exc}"}
            )
            continue

        c_hash = content_hash(pages)
        primary_id = active_hashes.get(c_hash)
        if primary_id and primary_id != item.doc_id:
            # Skip exact duplicate content (e.g. Archive/Copy of security steps FINAL(2).txt).
            if existing and existing["status"] == "indexed":
                store.delete_doc(item.doc_id)
                changed_index = True
            state.upsert(
                doc_id=item.doc_id,
                file_name=item.file_name,
                folder_path=item.folder_path,
                mime_type=item.mime_type,
                modified_time=item.modified_time,
                md5_checksum=item.md5_checksum,
                content_hash=c_hash,
                status="skipped_duplicate",
                error_reason=f"duplicate_of:{primary_id}",
            )
            summary["skipped"].append(
                {"file_name": item.file_name, "folder_path": item.folder_path, "reason": "duplicate_content"}
            )
            continue

        chunks = chunk_document(
            item,
            pages,
            target_words=C.CHUNK_WORDS,
            overlap_words=C.CHUNK_OVERLAP,
        )
        vectors = embed_texts([text_for_embedding(ch) for ch in chunks], kind="doc")
        has_injection = any(ch["suspicious_injection"] for ch in chunks)

        store.upsert_doc(item.doc_id, chunks, vectors)
        state.upsert(
            doc_id=item.doc_id,
            file_name=item.file_name,
            folder_path=item.folder_path,
            mime_type=item.mime_type,
            modified_time=item.modified_time,
            md5_checksum=item.md5_checksum,
            content_hash=c_hash,
            status="indexed",
            error_reason=None,
            chunk_count=len(chunks),
            suspicious_injection=has_injection,
        )
        active_hashes[c_hash] = item.doc_id
        changed_index = True

        if has_injection:
            summary["flagged_injection"].append(item.file_name)
        if existing and existing["status"] == "indexed":
            summary["updated"].append(item.file_name)
        else:
            summary["added"].append(item.file_name)

    # Remove trashed/deleted files so old policies (e.g. deleted Leave_Policy) never linger.
    for old_id, old_row in existing_map.items():
        if old_id not in seen_ids:
            if store.delete_doc(old_id):
                changed_index = True
            state.delete(old_id)
            summary["deleted"].append(old_row["file_name"])

    if changed_index:
        store.finalize_and_save()

    return {
        "total_seen": len(drive_files),
        "total_chunks": len(store.chunks),
        "index_version": store.version,
        "elapsed_s": round(time.time() - t0, 2),
        **summary,
    }
