"""SQLite registry tracking synced documents for incremental sync."""

from __future__ import annotations

import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from api import config as C

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    file_name TEXT NOT NULL,
    folder_path TEXT NOT NULL DEFAULT '',
    mime_type TEXT NOT NULL,
    modified_time TEXT NOT NULL DEFAULT '',
    md5_checksum TEXT,
    content_hash TEXT,
    status TEXT NOT NULL,
    error_reason TEXT,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    suspicious_injection INTEGER NOT NULL DEFAULT 0,
    synced_at TEXT NOT NULL
);
"""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class SyncStateDB:
    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path or Path(C.DATA_DIR) / "sync_state.db")
        os.makedirs(self.db_path.parent, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(SCHEMA)
        self._conn.commit()

    def get_all(self) -> dict[str, dict]:
        rows = self._conn.execute("SELECT * FROM documents").fetchall()
        return {row["doc_id"]: dict(row) for row in rows}

    def list_documents(self) -> list[dict]:
        rows = self._conn.execute(
            "SELECT * FROM documents ORDER BY folder_path, file_name"
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["suspicious_injection"] = bool(d["suspicious_injection"])
            out.append(d)
        return out

    def upsert(
        self,
        *,
        doc_id: str,
        file_name: str,
        folder_path: str,
        mime_type: str,
        modified_time: str,
        md5_checksum: str | None,
        content_hash: str | None,
        status: str,
        error_reason: str | None = None,
        chunk_count: int = 0,
        suspicious_injection: bool = False,
    ) -> None:
        self._conn.execute(
            """
            INSERT INTO documents (
                doc_id, file_name, folder_path, mime_type, modified_time,
                md5_checksum, content_hash, status, error_reason,
                chunk_count, suspicious_injection, synced_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(doc_id) DO UPDATE SET
                file_name=excluded.file_name,
                folder_path=excluded.folder_path,
                mime_type=excluded.mime_type,
                modified_time=excluded.modified_time,
                md5_checksum=excluded.md5_checksum,
                content_hash=excluded.content_hash,
                status=excluded.status,
                error_reason=excluded.error_reason,
                chunk_count=excluded.chunk_count,
                suspicious_injection=excluded.suspicious_injection,
                synced_at=excluded.synced_at
            """,
            (
                doc_id,
                file_name,
                folder_path,
                mime_type,
                modified_time,
                md5_checksum,
                content_hash,
                status,
                error_reason,
                chunk_count,
                int(suspicious_injection),
                _now_iso(),
            ),
        )
        self._conn.commit()

    def update_metadata_only(
        self,
        doc_id: str,
        file_name: str,
        folder_path: str,
        modified_time: str,
    ) -> None:
        self._conn.execute(
            """
            UPDATE documents
               SET file_name=?, folder_path=?, modified_time=?, synced_at=?
             WHERE doc_id=?
            """,
            (file_name, folder_path, modified_time, _now_iso(), doc_id),
        )
        self._conn.commit()

    def delete(self, doc_id: str) -> None:
        self._conn.execute("DELETE FROM documents WHERE doc_id=?", (doc_id,))
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()
