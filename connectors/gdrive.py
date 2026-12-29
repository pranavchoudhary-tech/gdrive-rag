"""Google Drive API v3 connector supporting Service Account and OAuth desktop flows."""

from __future__ import annotations

import io
import os
from collections import deque

from google.auth.transport.requests import Request
from google.oauth2 import service_account
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload

from api import config as C
from .base import DOCX_MIME, DriveFile, GOOGLE_DOC_MIME, GOOGLE_FOLDER_MIME

SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]


def _load_credentials():
    # Prefer service account when present (cleaner for Docker / servers).
    if C.GOOGLE_SERVICE_ACCOUNT_FILE and os.path.exists(C.GOOGLE_SERVICE_ACCOUNT_FILE):
        return service_account.Credentials.from_service_account_file(
            C.GOOGLE_SERVICE_ACCOUNT_FILE,
            scopes=SCOPES,
        )

    creds = None
    if C.GOOGLE_TOKEN_FILE and os.path.exists(C.GOOGLE_TOKEN_FILE):
        creds = Credentials.from_authorized_user_file(C.GOOGLE_TOKEN_FILE, SCOPES)

    if creds and creds.expired and creds.refresh_token:
        creds.refresh(Request())
        with open(C.GOOGLE_TOKEN_FILE, "w", encoding="utf-8") as f:
            f.write(creds.to_json())
        return creds

    if creds and creds.valid:
        return creds

    if not C.GOOGLE_OAUTH_CLIENT_FILE or not os.path.exists(C.GOOGLE_OAUTH_CLIENT_FILE):
        raise RuntimeError(
            "Google Drive credentials not found. Provide GOOGLE_SERVICE_ACCOUNT_FILE "
            "or GOOGLE_OAUTH_CLIENT_FILE (or set DRIVE_MODE=local for offline testing)."
        )

    flow = InstalledAppFlow.from_client_secrets_file(C.GOOGLE_OAUTH_CLIENT_FILE, SCOPES)
    creds = flow.run_local_server(port=0)
    os.makedirs(os.path.dirname(C.GOOGLE_TOKEN_FILE) or ".", exist_ok=True)
    with open(C.GOOGLE_TOKEN_FILE, "w", encoding="utf-8") as f:
        f.write(creds.to_json())
    return creds


class GoogleDriveConnector:
    source_name = "gdrive"

    def __init__(self, service=None) -> None:
        if service is not None:
            self._service = service
        else:
            creds = _load_credentials()
            self._service = build("drive", "v3", credentials=creds, cache_discovery=False)

    def list_files(self, folder_id: str | None = None) -> list[DriveFile]:
        root_id = folder_id or C.GOOGLE_DRIVE_FOLDER_ID
        if not root_id:
            return self._list_all_visible()

        # BFS walks subfolders so every file carries its folder_path (Policies, Restricted, Archive...).
        queue: deque[tuple[str, str]] = deque([(root_id, "")])
        seen_folders: set[str] = {root_id}
        results: list[DriveFile] = []

        while queue:
            current_id, prefix = queue.popleft()
            page_token = None
            while True:
                resp = (
                    self._service.files()
                    .list(
                        q=f"'{current_id}' in parents and trashed = false",
                        pageSize=100,
                        fields=(
                            "nextPageToken, files(id, name, mimeType, modifiedTime, "
                            "md5Checksum, size)"
                        ),
                        pageToken=page_token,
                        supportsAllDrives=True,
                        includeItemsFromAllDrives=True,
                    )
                    .execute()
                )
                for f in resp.get("files", []):
                    mime = f["mimeType"]
                    if mime == GOOGLE_FOLDER_MIME:
                        sub_id = f["id"]
                        if sub_id not in seen_folders:
                            seen_folders.add(sub_id)
                            sub_path = f"{prefix}/{f['name']}".strip("/")
                            queue.append((sub_id, sub_path))
                        continue
                    results.append(
                        DriveFile(
                            doc_id=f["id"],
                            file_name=f["name"],
                            mime_type=mime,
                            folder_path=prefix,
                            modified_time=f.get("modifiedTime", ""),
                            md5_checksum=f.get("md5Checksum"),
                            size_bytes=int(f["size"]) if f.get("size") is not None else None,
                            source="gdrive",
                        )
                    )
                page_token = resp.get("nextPageToken")
                if not page_token:
                    break

        return results

    def _list_all_visible(self) -> list[DriveFile]:
        results: list[DriveFile] = []
        page_token = None
        while True:
            resp = (
                self._service.files()
                .list(
                    q="trashed = false and mimeType != 'application/vnd.google-apps.folder'",
                    pageSize=100,
                    fields=(
                        "nextPageToken, files(id, name, mimeType, modifiedTime, "
                        "md5Checksum, size)"
                    ),
                    pageToken=page_token,
                    supportsAllDrives=True,
                    includeItemsFromAllDrives=True,
                )
                .execute()
            )
            for f in resp.get("files", []):
                results.append(
                    DriveFile(
                        doc_id=f["id"],
                        file_name=f["name"],
                        mime_type=f["mimeType"],
                        folder_path="",
                        modified_time=f.get("modifiedTime", ""),
                        md5_checksum=f.get("md5Checksum"),
                        size_bytes=int(f["size"]) if f.get("size") is not None else None,
                        source="gdrive",
                    )
                )
            page_token = resp.get("nextPageToken")
            if not page_token:
                break
        return results

    def download_file(self, item: DriveFile) -> tuple[bytes, str]:
        if item.size_bytes and item.size_bytes > C.MAX_FILE_MB * 1024 * 1024:
            raise ValueError(f"File exceeds {C.MAX_FILE_MB} MB limit ({item.size_bytes} bytes)")

        if item.mime_type == GOOGLE_DOC_MIME:
            # Export Google Docs as DOCX instead of plain text so tables survive intact.
            request = self._service.files().export_media(
                fileId=item.doc_id,
                mimeType=DOCX_MIME,
            )
            effective_mime = DOCX_MIME
        else:
            request = self._service.files().get_media(
                fileId=item.doc_id,
                supportsAllDrives=True,
            )
            effective_mime = item.mime_type

        buf = io.BytesIO()
        downloader = MediaIoBaseDownload(buf, request)
        done = False
        while not done:
            _, done = downloader.next_chunk()
        return buf.getvalue(), effective_mime
