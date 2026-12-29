"""Local folder adapter mimicking Google Drive's metadata contract.

Used when DRIVE_MODE=local (offline demos, CI, and testing sync_changes/ without OAuth).
Stable doc_ids are tracked in data/.mirror_ids.json so in-place edits and same-folder
renames behave like Google Drive's file IDs.
"""

from __future__ import annotations

import hashlib
import json
import mimetypes
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

from api import config as C
from .base import DOCX_MIME, DriveFile, PDF_MIME, TXT_MIME

EXT_TO_MIME = {
    ".pdf": PDF_MIME,
    ".docx": DOCX_MIME,
    ".txt": TXT_MIME,
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
}


class LocalMirrorConnector:
    source_name = "gdrive"

    def __init__(self, root_dir: str | Path, id_map_path: str | Path | None = None) -> None:
        self.root = Path(root_dir).resolve()
        if not self.root.exists():
            raise FileNotFoundError(f"LOCAL_DRIVE_DIR does not exist: {self.root}")
        self.id_map_path = Path(id_map_path or Path(C.DATA_DIR) / ".mirror_ids.json")

    def _load_map(self) -> dict[str, dict]:
        if not self.id_map_path.exists():
            return {}
        with open(self.id_map_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _save_map(self, mapping: dict[str, dict]) -> None:
        self.id_map_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.id_map_path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(mapping, f, indent=2)
        os.replace(tmp, self.id_map_path)

    def _guess_mime(self, path: Path) -> str:
        ext = path.suffix.lower()
        if ext in EXT_TO_MIME:
            return EXT_TO_MIME[ext]
        guessed, _ = mimetypes.guess_type(path.name)
        return guessed or "application/octet-stream"

    def list_files(self, folder_id: str | None = None) -> list[DriveFile]:
        base = Path(folder_id).resolve() if folder_id else self.root
        if not base.exists():
            raise FileNotFoundError(f"Mirror folder does not exist: {base}")

        prev_map = self._load_map()  # rel_path -> {doc_id, md5, folder}
        current_entries: list[tuple[str, Path, str, str, float, int]] = []
        current_rels: set[str] = set()

        for path in sorted(base.rglob("*")):
            if not path.is_file() or path.name.startswith("."):
                continue
            rel = path.relative_to(base).as_posix()
            current_rels.add(rel)
            data = path.read_bytes()
            md5 = hashlib.md5(data).hexdigest()
            folder = path.parent.relative_to(base).as_posix()
            if folder == ".":
                folder = ""
            stat = path.stat()
            current_entries.append((rel, path, md5, folder, stat.st_mtime, len(data)))

        # Pool vanished entries by (folder, md5) so same-folder renames keep the old doc_id.
        vanished: dict[tuple[str, str], list[str]] = {}
        for rel, meta in prev_map.items():
            if rel not in current_rels:
                vanished.setdefault((meta["folder"], meta["md5"]), []).append(meta["doc_id"])

        new_map: dict[str, dict] = {}
        files: list[DriveFile] = []

        for rel, path, md5, folder, mtime, size in current_entries:
            if rel in prev_map:
                doc_id = prev_map[rel]["doc_id"]
            elif vanished.get((folder, md5)):
                doc_id = vanished[(folder, md5)].pop(0)
            else:
                doc_id = f"local_{uuid.uuid4().hex[:10]}"

            new_map[rel] = {"doc_id": doc_id, "md5": md5, "folder": folder}
            iso_mtime = datetime.fromtimestamp(mtime, tz=timezone.utc).isoformat()
            files.append(
                DriveFile(
                    doc_id=doc_id,
                    file_name=path.name,
                    mime_type=self._guess_mime(path),
                    folder_path=folder,
                    modified_time=iso_mtime,
                    md5_checksum=md5,
                    size_bytes=size,
                    source="local_mirror",
                )
            )

        self._save_map(new_map)
        self._path_lookup = {
            new_map[rel]["doc_id"]: path for rel, path, *_ in current_entries
        }
        return files

    def download_file(self, item: DriveFile) -> tuple[bytes, str]:
        if item.size_bytes and item.size_bytes > C.MAX_FILE_MB * 1024 * 1024:
            raise ValueError(f"File exceeds {C.MAX_FILE_MB} MB limit")
        path = self._path_lookup[item.doc_id]
        return path.read_bytes(), item.mime_type
