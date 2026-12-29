from dataclasses import dataclass
from typing import Protocol

GOOGLE_DOC_MIME = "application/vnd.google-apps.document"
GOOGLE_FOLDER_MIME = "application/vnd.google-apps.folder"
DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
PDF_MIME = "application/pdf"
TXT_MIME = "text/plain"

SUPPORTED_MIMES = {GOOGLE_DOC_MIME, DOCX_MIME, PDF_MIME, TXT_MIME}


@dataclass(frozen=True)
class DriveFile:
    doc_id: str
    file_name: str
    mime_type: str
    folder_path: str
    modified_time: str
    md5_checksum: str | None
    size_bytes: int | None
    source: str = "gdrive"

    @property
    def is_supported(self) -> bool:
        return self.mime_type in SUPPORTED_MIMES


class DriveConnector(Protocol):
    source_name: str

    def list_files(self, folder_id: str | None = None) -> list[DriveFile]:
        ...

    def download_file(self, item: DriveFile) -> tuple[bytes, str]:
        """Return (raw_bytes, effective_mime_type). Google Docs export as DOCX."""
        ...
