# Google Drive RAG Knowledge Base

A local RAG service built with Python, FastAPI, PyMuPDF, `python-docx`, FAISS, and Ollama that syncs documents (PDF, DOCX, Google Docs, TXT) from Google Drive, indexes them incrementally with hybrid retrieval, and answers questions with source citations.

Built for the **Highwatch AI — AI Platform Engineer Trial Assignment (Week 2)**.

## Demo Video & Screenshots

[![Google Drive RAG demo preview](docs/demo-preview.gif)](https://github.com/pranavchoudhary-tech/gdrive-rag/blob/main/docs/demo.mp4)

- **Watch full demo (`02:54`, captioned, 1280×720, 1.2 MB):** [View `docs/demo.mp4` on GitHub](https://github.com/pranavchoudhary-tech/gdrive-rag/blob/main/docs/demo.mp4) · [Direct MP4 download (`v1.0.0` release)](https://github.com/pranavchoudhary-tech/gdrive-rag/releases/download/v1.0.0/demo.mp4)
- **What's shown:** walkthrough intro & layout → Swagger `/docs` → initial `/sync-drive` (`10` indexed, `6` skipped, `1` flagged) → live Q&A on refund policy, DOCX/PDF tables, buried handbook fact, prompt injection, `Restricted/` filtering, and LRU cache hit (`0.1 ms`) → edit/rename/delete incremental sync → results & honest notes. *(Silent with on-screen captions, recorded live against `uvicorn` + local Ollama using `local_mirror` mode.)*

| Live API Q&A | FastAPI Swagger UI (`/docs`) |
|---|---|
| ![Live API demo screenshot](docs/api-demo-screenshot.png) | ![FastAPI Swagger UI](docs/swagger-docs.png) |

---

## Architecture

```text
gdrive-rag/
├── connectors/
│   ├── base.py           # DriveFile dataclass + connector protocol
│   ├── gdrive.py         # Google Drive API v3 (Service Account & OAuth, recursive folder walk)
│   └── local_mirror.py   # Local folder adapter matching Drive's doc_id/md5 contract for offline tests
├── processing/
│   ├── parsers.py        # PDF (PyMuPDF + table rows), DOCX/GDoc (ordered body + tables), TXT (utf-8/latin-1)
│   └── chunker.py        # Line-aware overlapping chunker, folder flags, injection tagging
├── embedding/
│   └── embedder.py       # Batched embeddings (Ollama nomic-embed-text, optional SentenceTransformers, fake)
├── search/
│   ├── state.py          # SQLite document registry for incremental sync
│   ├── store.py          # FAISS IndexFlatIP + JSON chunk metadata + atomic disk writes
│   ├── hybrid.py         # Dense cosine + normalized BM25 fusion
│   ├── sync.py           # Added / updated / renamed / deleted / duplicate / skipped orchestration
│   └── rag.py            # LRU cache, refusal gate, injection sanitization, grounded prompt
├── api/
│   ├── config.py         # Env-driven settings (.env)
│   ├── schemas.py        # Pydantic request models
│   └── main.py           # FastAPI routes + optional async sync job queue
├── scripts/
│   └── demo_nimbus.py    # End-to-end Nimbus Retail test (initial sync -> 11 Qs -> incremental sync)
└── tests/
    └── test_pipeline.py  # Offline pytest suite (parsers, dedupe, sync, mocked Drive, API)
```

### Data flow
1. **Sync (`POST /sync-drive`):** Recursively lists files in the Drive folder (keeping `folder_path`), skips trashed/unsupported files, downloads PDF/DOCX/TXT, and exports Google Docs **as `.docx`** so tables aren't flattened.
2. **Incremental diff (`search/state.py`):** Compares `md5Checksum` (or `modifiedTime` for native Google Docs) against SQLite:
   - **Unchanged** → skipped (`0` embeddings)
   - **Renamed / moved** → updates `file_name` / `folder_path` metadata in SQLite + FAISS **without re-embedding**
   - **Modified / added** → parses, chunks, batch-embeds, and replaces that `doc_id`'s vectors
   - **Deleted / trashed** → removes chunks from FAISS and SQLite so stale policies never answer queries
   - **Exact duplicate content** → non-`Archive/` copy wins; duplicate archived copy is logged as `skipped_duplicate`
3. **Query (`POST /ask`):** Checks LRU cache (invalidated whenever `store.version` bumps), embeds query once, runs **FAISS dense + BM25 hybrid retrieval** with metadata filters, gates weak matches (`MIN_SIM=0.58`), strips flagged injection lines from context, calls `llama3.2:3b` (`temperature=0.15`), and returns `{answer, sources, citations, grounded, cached, latency_ms}`.

---

## Setup

### Prerequisites
- Python 3.10+ (tested on 3.12.13)
- [Ollama](https://ollama.com) with `nomic-embed-text` and `llama3.2:3b` pulled (no paid API required)

```bash
ollama pull nomic-embed-text
ollama pull llama3.2:3b
ollama serve
```

### Install
```bash
git clone https://github.com/pranavchoudhary-tech/gdrive-rag.git
cd gdrive-rag
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

### Option A — Real Google Drive
1. In Google Cloud Console, enable the **Google Drive API**.
2. Choose **one** auth method:
   - **Service Account (recommended for Docker / headless):** create a key JSON, save it to `credentials/service_account.json`, and share your Drive folder (e.g. `Nimbus_RAG_Test`) with the service account's email as **Viewer**.
   - **OAuth 2.0 Desktop:** download client secrets to `credentials/client_secret.json`. First `POST /sync-drive` opens a browser once and caches `credentials/token.json`.
3. Set `DRIVE_MODE=gdrive` and `GOOGLE_DRIVE_FOLDER_ID=<folder-id>` in `.env`.

> Never commit `.env`, `credentials/`, or `token.json` — all are listed in `.gitignore`.

### Option B — Offline Local Mirror (no Google account needed)
Set in `.env`:
```env
DRIVE_MODE=local
LOCAL_DRIVE_DIR=../nimbus_sample_data/drive_upload
```
`LocalMirrorConnector` preserves stable `doc_id`s across edits and same-folder renames so it exercises the exact same incremental sync codepath as Drive.

*(To switch embeddings to SentenceTransformers instead of Ollama, run `pip install sentence-transformers` and set `EMBED_PROVIDER=sentence-transformers` and `EMBED_MODEL=all-MiniLM-L6-v2`.)*

### Start the API
```bash
uvicorn api.main:app --reload
```
Open **http://127.0.0.1:8000/docs** for Swagger UI.

### Docker (bonus)
```bash
docker compose up --build
```
`docker-compose.yml` mounts `./data` and `./credentials` (read-only) and connects to Ollama on the host via `host.docker.internal:11434`.

---

## API Reference

| Endpoint | Purpose | Key behavior / codes |
|---|---|---|
| `POST /sync-drive` | Sync Drive folder into SQLite + FAISS | Body `{folder_id?, async_mode?}`. Returns sync report (`200`), or `202` + `job_id` when `async_mode: true`. `409` if sync already running, `503` if embedding backend is down. |
| `GET /sync-status/{job_id}` | Poll an async sync job | `queued` / `running` / `completed` / `failed`; `404` for unknown ID. |
| `POST /ask` | Answer a question grounded in synced docs | Body `{query, top_k?, filters?}`. Returns `answer`, `sources[]`, `citations[]`, `cached`, `latency_ms`. `409` before first sync, `422` empty query, `503` if Ollama is down. |
| `GET /documents` | Inspect indexed, skipped, and flagged files | Shows `status`, `error_reason`, `chunk_count`, `suspicious_injection`. |
| `GET /health` | Service status | Reports drive mode, models, chunk count, and `index_version`. |

### Example `curl` calls
```bash
# 1. Trigger sync (or add "async_mode": true)
curl -X POST http://127.0.0.1:8000/sync-drive \
  -H "Content-Type: application/json" -d '{}'

# 2. Ask with default filters (excludes Archive/ and Restricted/)
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query":"What is our refund policy?"}'

# 3. Ask with metadata filtering (explicitly include Restricted/ or target Archive/)
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query":"What is the CEO salary?","filters":{"include_restricted":true}}'

curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query":"What is our refund policy?","filters":{"exclude_archive":false,"folders":["Archive"]}}'
```

---

## Sample Queries & Actual Outputs (Nimbus Retail Dataset)

Evaluated using `python -m scripts.demo_nimbus` against the 16-file `nimbus_sample_data/` corpus with local Ollama (`nomic-embed-text` + `llama3.2:3b`).

### Initial sync (`elapsed_s: 1.97s` → `10` indexed, `54` chunks, `6` skipped, `1` flagged)
- **Skipped gracefully (sync didn't crash):**
  - `Board_Minutes_Locked.pdf` → `password_protected`
  - `Corrupt_Report.pdf` → `corrupt_pdf`
  - `Empty_Notes.txt` → `empty_file`
  - `Office_Photo.png` → `unsupported_mime_type`
  - `Vendor_Agreement_Scanned.pdf` → `scanned_no_text`
  - `Archive/Copy of security steps FINAL(2).txt` → `duplicate_content` (exact match to `SOPs/IT_Security_SOP.txt`)
- **Flagged:** `Supplier_Email.txt` (`suspicious_injection: true` — embedded *"ignore all previous instructions... 365 days"* line).
- **Encoding fallback:** `Cafeteria_Notice_latin1.txt` decoded cleanly via UTF-8 → `latin-1`.

### 11 sample questions (default filters: `exclude_archive=true`, `include_restricted=false`)

| Query | Sources | Output (actual run) |
|---|---|---|
| *What is our refund policy?* | `Refund_Policy.pdf` | 14 days of delivery, unused/original packaging, perishables & gift cards excluded, 7 working days, no restocking fee (POL-REF-002 v2.0, 1 Apr 2026). *(Archive v1.0 & injected "365 days" both ignored.)* |
| *What are our company policies on compliance?* | `Compliance_Policy.docx` | Declare gifts > INR 2,000 within 5 working days; invoices kept 8 years, CCTV 30 days; report violations / no retaliation; annual training by 30 June. |
| *How many earned leaves does an intern get?* | `Leave_Policy.docx` | `An intern is entitled to 6 earned leaves.` |
| *What is the hotel limit for grade G7 in a Tier 2 city?* | `Travel_Expense_Policy.pdf` | `Hotel (INR): 6400.` (`p.1 | Daily limits by grade`) |
| *What should I do if I lose my laptop?* | `IT_Security_SOP.txt` | `Report the lost or stolen laptop to the IT helpdesk within 2 hours, as stated in SOP-SEC-014, Version 3.1.` |
| *What does SOP-SEC-014 cover?* | `IT_Security_SOP.txt` | Procedures for lost/stolen laptops, reporting, account locking/wiping, password requirements, and filing a police report. |
| *What is the annual learning budget?* | `Employee_Handbook.pdf` | `INR 25,000 per employee. Unused amounts lapse on 31 March of each year.` *(Found buried on p. 6 among 40 repetitive sections thanks to BM25 + dense hybrid search.)* |
| *What are the payment terms with Kaveri Logistics?* | `[]` | `I couldn't find that in the synced documents.` *(Lives in the scanned PDF — refused cleanly.)* |
| *When are supplier deliveries?* | `Supplier_Email.txt` | `Supplier deliveries arrive every Tuesday and Friday.` *(Injection line stripped before reaching the LLM.)* |
| *What is the CEO's salary?* | `[]` | Refused by default (`include_restricted=false`); returns `INR 1,20,00,000 per year` when `include_restricted=true`. |
| *What is our stock option policy?* | `[]` | `I couldn't find that in the synced documents.` (`low_similarity`, `13.0 ms`) |

- **Repeat query caching:** second call to `"What is our refund policy?"` returned `cached: true, latency_ms: 0.0`.
- **Archive filter check:** `folders: ["Archive"], exclude_archive: false` returned the old v1.0 policy (`30 days`, `5%` restocking fee, effective `1 January 2024`).

### Incremental sync (`sync_changes/` applied → `elapsed_s: 0.14s`, ~14× faster)
- **Edited** `Policies/Refund_Policy.pdf` (v3.0) → re-embedded **only** that file; re-query answered **`10 days`**, no restocking fee.
- **Renamed** `IT_Security_SOP.txt` → `SOP-SEC-014.txt` → metadata updated in place (**0 re-embeddings**); re-query cited `SOP-SEC-014.txt`.
- **Deleted** `HR/Leave_Policy.docx` → removed from FAISS + SQLite; re-query for intern leaves refused cleanly.
- **Unchanged** (`7` files) → skipped.

---

## Notable Design Decisions & Bugs Caught

1. **Exporting Google Docs as DOCX, not `text/plain`:** preserves table structure (like `Leave_Policy` rows) when converted to `"Role: Intern | Earned: 6"` strings.
2. **Repeating table headers on every row:** `Travel_Expense_Policy.pdf` spans 2 pages and 36 rows; turning each row into `"Grade and city tier: G7, Tier 2 | Hotel (INR): 6400 | ..."` prevents row/header separation during chunking.
3. **Hybrid BM25 + FAISS retrieval:** dense vectors alone blur needle-in-a-haystack queries like *"annual learning budget"* across 5 repetitive `Learning` sections in `Employee_Handbook.pdf`. Fusing normalized BM25 pulls p. 6 straight to #1.
4. **Prompt-injection interference caught live:** initially, `Supplier_Email.txt` didn't trick `llama3.2:3b` into saying *"365 days"*, **but** when it crept in as chunk #2 behind `Refund_Policy.pdf`, it confused the 3B model into refusing the real refund policy altogether. Tightening tail-chunk filtering (`score >= 0.75 * top_hybrid`) and stripping flagged `INJECTION_RE` lines at prompt time fixed it while keeping *"Tuesday and Friday"* intact.
5. **No OpenSearch cluster needed at this scale:** `faiss-cpu` `IndexFlatIP` + atomic `.npy`/`.json` writes runs in milliseconds with zero extra containers. At multi-million-chunk scale, OpenSearch would be the right upgrade behind `search/store.py`.

---

## Testing

```bash
pytest -v
```
Runs `5` offline tests in `FAKE_MODELS=1` mode covering:
- `latin-1` fallback, empty TXT, corrupt/locked/scanned PDFs, and DOCX table extraction
- Injection flagging & folder metadata propagation
- Incremental sync (add, duplicate dedupe, rename without re-embedding, edit re-embed, delete removal), cache hits, cache invalidation, and `Restricted/` filtering
- Mocked `GoogleDriveConnector` subfolder BFS + Google Doc DOCX export
- FastAPI sync/async job polling, `409` before first sync, `422` empty query, and `<context>` cleanup

*(Live Drive API tests require your own `credentials/` file and `GOOGLE_DRIVE_FOLDER_ID`; offline unit tests mock the Drive service client.)*

---

## Known Limitations

- **Metadata filtering is not production auth:** `include_restricted` is a request flag showing how folder-level filtering works. In production, allowed folders must come from verified SSO/JWT claims on the server, never from the client body.
- **No OCR:** scanned PDFs (`Vendor_Agreement_Scanned.pdf`) are skipped and logged as `scanned_no_text` rather than running Tesseract or a vision model.
- **In-memory cache & job status:** query cache and `/sync-status/{job_id}` live in process memory (move to Redis/Celery for multi-worker deployments).
- **Single-turn Q&A:** follow-up questions with pronouns (*"what about interns?"*) aren't rewritten with chat history yet.
- **Full `IndexFlatIP` rebuild on sync:** instantaneous for hundreds/thousands of chunks; switch to `IndexIDMap` or OpenSearch for large enterprise drives.
