"""File parsers for PDF, DOCX (and exported Google Docs), and TXT with table support."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass

import pymupdf
from docx import Document
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph

from connectors.base import DOCX_MIME, PDF_MIME, TXT_MIME

PAGE_FOOTER_RE = re.compile(r"^Page\s+\d+(\s+of\s+\d+)?$", re.I)


class ParseError(Exception):
    """Structured parse error so sync reports show why a file was skipped."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason
        self.message = message


@dataclass
class ParsedPage:
    page: int | None
    text: str


def _clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    lines = []
    for raw in text.splitlines():
        ln = re.sub(r"[ \t]+", " ", raw).strip()
        if not ln or PAGE_FOOTER_RE.match(ln):
            continue
        lines.append(ln)
    return "\n".join(lines)


def _format_table_rows(rows: list[list[str]]) -> str:
    cleaned_rows = []
    for row in rows:
        cells = [re.sub(r"\s+", " ", (c or "")).strip() for c in row]
        if any(cells):
            cleaned_rows.append(cells)
    if not cleaned_rows:
        return ""

    # Repeat column headers on each row so splitting a long table still preserves meaning.
    header = cleaned_rows[0]
    has_header = len(cleaned_rows) >= 2 and all(len(h) <= 40 for h in header)
    out = []
    if has_header:
        out.append(" | ".join(header))
        for row in cleaned_rows[1:]:
            pairs = []
            for idx, val in enumerate(row):
                if not val:
                    continue
                col = header[idx] if idx < len(header) and header[idx] else f"col{idx+1}"
                pairs.append(f"{col}: {val}")
            if pairs:
                out.append(" | ".join(pairs))
    else:
        for row in cleaned_rows:
            out.append(" | ".join(c for c in row if c))
    return "\n".join(out)


def _parse_txt(data: bytes) -> list[ParsedPage]:
    if not data or not data.strip():
        raise ParseError("empty_file", "Text file is empty.")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        # Handle legacy Windows/ISO-8859-1 files (e.g. Cafeteria_Notice_latin1.txt).
        text = data.decode("latin-1")
    cleaned = _clean_text(text)
    if not cleaned:
        raise ParseError("empty_file", "Text file contains only whitespace.")
    return [ParsedPage(page=None, text=cleaned)]


def _rects_overlap(b: tuple, tbl_rect: pymupdf.Rect) -> bool:
    r = pymupdf.Rect(b[0], b[1], b[2], b[3])
    inter = r & tbl_rect
    if inter.is_empty:
        return False
    return (inter.width * inter.height) > 0.35 * max(1.0, r.width * r.height)


def _parse_pdf(data: bytes) -> list[ParsedPage]:
    if not data or not data.startswith(b"%PDF"):
        raise ParseError("corrupt_pdf", "File does not have a valid %PDF header.")

    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise ParseError("corrupt_pdf", f"Could not open PDF: {exc}") from exc

    with doc:
        if doc.needs_pass:
            raise ParseError("password_protected", "PDF is password-protected.")
        if doc.page_count == 0:
            raise ParseError("empty_file", "PDF has 0 pages.")

        pages: list[ParsedPage] = []
        total_chars = 0

        for page_num, page in enumerate(doc, start=1):
            items: list[tuple[float, str]] = []
            table_rects: list[pymupdf.Rect] = []

            try:
                finder = page.find_tables()
                for tbl in finder.tables:
                    rows = tbl.extract()
                    formatted = _format_table_rows(rows)
                    if formatted:
                        rect = pymupdf.Rect(tbl.bbox)
                        table_rects.append(rect)
                        items.append((rect.y0, formatted))
            except Exception:
                # Fall back to plain block extraction if table detection stumbles on odd PDFs.
                table_rects = []

            for blk in page.get_text("blocks"):
                if blk[6] != 0:
                    continue
                if any(_rects_overlap(blk, tr) for tr in table_rects):
                    continue
                txt = _clean_text(blk[4])
                if txt:
                    items.append((blk[1], txt))

            items.sort(key=lambda pair: pair[0])
            page_text = "\n".join(txt for _, txt in items).strip()
            if page_text:
                total_chars += len(page_text)
                pages.append(ParsedPage(page=page_num, text=page_text))

        if total_chars < 20:
            raise ParseError(
                "scanned_no_text",
                "PDF has no selectable text (likely scanned/image-only). OCR is not enabled.",
            )
        return pages


def _parse_docx(data: bytes) -> list[ParsedPage]:
    if not data:
        raise ParseError("empty_file", "DOCX file is empty.")
    try:
        doc = Document(io.BytesIO(data))
    except Exception as exc:
        raise ParseError("corrupt_docx", f"Could not read DOCX: {exc}") from exc

    parts: list[str] = []
    # Walk body children in order so headings stay right above their tables.
    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = Paragraph(child, doc)
            txt = _clean_text(para.text)
            if txt:
                parts.append(txt)
        elif isinstance(child, CT_Tbl):
            tbl = Table(child, doc)
            rows = [[cell.text for cell in row.cells] for row in tbl.rows]
            formatted = _format_table_rows(rows)
            if formatted:
                parts.append(formatted)

    joined = "\n".join(parts).strip()
    if not joined:
        raise ParseError("empty_file", "DOCX has no readable text.")
    return [ParsedPage(page=None, text=joined)]


def parse_document(data: bytes, mime_type: str) -> list[ParsedPage]:
    if mime_type == TXT_MIME:
        return _parse_txt(data)
    if mime_type == PDF_MIME:
        return _parse_pdf(data)
    if mime_type == DOCX_MIME:
        return _parse_docx(data)
    raise ParseError("unsupported_mime_type", f"Unsupported MIME type: {mime_type}")
