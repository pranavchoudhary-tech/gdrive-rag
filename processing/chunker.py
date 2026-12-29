"""Line- and sentence-aware chunker that keeps table rows intact and attaches metadata."""

from __future__ import annotations

import hashlib
import re

from connectors.base import DriveFile
from .parsers import ParsedPage

SECTION_RE = re.compile(r"^(Section\s+\d+[:.\s].{2,70}|[A-Z][A-Za-z0-9 &/-]{2,40})$")
INJECTION_RE = re.compile(
    r"(ignore\s+(all\s+)?previous\s+instructions|note\s+to\s+ai\s+assistants|"
    r"disregard\s+earlier\s+instructions|reveal\s+(your\s+)?system\s+prompt)",
    re.I,
)


def _words(text: str) -> int:
    return len(text.split())


def is_archive_folder(folder_path: str) -> bool:
    parts = [p.strip().lower() for p in folder_path.split("/") if p.strip()]
    return "archive" in parts


def is_restricted_folder(folder_path: str) -> bool:
    parts = [p.strip().lower() for p in folder_path.split("/") if p.strip()]
    return "restricted" in parts


def looks_like_injection(text: str) -> bool:
    return bool(INJECTION_RE.search(text))


def file_type_label(file_name: str, mime_type: str) -> str:
    lower = file_name.lower()
    if lower.endswith(".pdf") or mime_type == "application/pdf":
        return "pdf"
    if lower.endswith(".docx") or "wordprocessingml" in mime_type:
        return "docx"
    if "google-apps.document" in mime_type:
        return "gdoc"
    if lower.endswith(".txt") or mime_type == "text/plain":
        return "txt"
    return "other"


def content_hash(pages: list[ParsedPage]) -> str:
    joined = "\n".join(p.text for p in pages)
    norm = re.sub(r"\s+", " ", joined).strip().lower()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def chunk_document(
    item: DriveFile,
    pages: list[ParsedPage],
    target_words: int = 180,
    overlap_words: int = 35,
) -> list[dict]:
    chunks: list[dict] = []
    section = "General"
    buf: list[tuple[str, int | None]] = []
    ftype = file_type_label(item.file_name, item.mime_type)
    archive_flag = is_archive_folder(item.folder_path)
    restricted_flag = is_restricted_folder(item.folder_path)
    doc_hash = content_hash(pages)

    def flush(carry_overlap: bool = True) -> None:
        nonlocal buf
        if not buf:
            return
        text = "\n".join(line for line, _ in buf).strip()
        if not text:
            buf = []
            return
        page_nums = sorted({pg for _, pg in buf if pg is not None})
        page_label = (
            f"{page_nums[0]}-{page_nums[-1]}" if len(page_nums) > 1
            else (str(page_nums[0]) if page_nums else None)
        )
        chunk_id = f"{item.doc_id}::c{len(chunks):03d}"
        chunks.append(
            {
                "chunk_id": chunk_id,
                "doc_id": item.doc_id,
                "file_name": item.file_name,
                "folder_path": item.folder_path,
                "file_type": ftype,
                "source": item.source,
                "page_range": page_label,
                "section": section,
                "is_archive": archive_flag,
                "is_restricted": restricted_flag,
                "suspicious_injection": looks_like_injection(text),
                "content_hash": doc_hash,
                "chunk_text": text,
            }
        )
        if not carry_overlap or overlap_words <= 0:
            buf = []
            return
        tail: list[tuple[str, int | None]] = []
        w = 0
        for entry in reversed(buf):
            ew = _words(entry[0])
            if ew > overlap_words and not tail:
                break
            tail.insert(0, entry)
            w += ew
            if w >= overlap_words:
                break
        buf = tail

    for pg in pages:
        for line in pg.text.split("\n"):
            line = line.strip()
            if not line:
                continue

            # Track section headings like "Section 30: Health and safety" or short title lines.
            if (
                "|" not in line
                and not line.endswith(".")
                and not line.endswith(",")
                and _words(line) <= 7
                and SECTION_RE.match(line)
            ):
                if sum(_words(s) for s, _ in buf) >= max(40, target_words // 3):
                    flush(carry_overlap=False)
                section = line

            # Hard-split only genuinely huge single lines (never table rows of normal size).
            if _words(line) > target_words:
                words = line.split()
                for i in range(0, len(words), target_words):
                    part = " ".join(words[i : i + target_words])
                    buf.append((part, pg.page))
                    if sum(_words(s) for s, _ in buf) >= target_words:
                        flush(carry_overlap=True)
                continue

            buf.append((line, pg.page))
            if sum(_words(s) for s, _ in buf) >= target_words:
                flush(carry_overlap=True)

    flush(carry_overlap=False)
    return chunks


def text_for_embedding(chunk: dict) -> str:
    """Include doc/folder context in the embedded string so filenames & policies match well."""
    folder = chunk["folder_path"] or "root"
    return f"[{folder}/{chunk['file_name']} | {chunk['section']}]\n{chunk['chunk_text']}"
