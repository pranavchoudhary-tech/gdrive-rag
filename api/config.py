import os

from dotenv import load_dotenv

load_dotenv()

DRIVE_MODE = os.getenv("DRIVE_MODE", "gdrive").strip().lower()
GOOGLE_DRIVE_FOLDER_ID = os.getenv("GOOGLE_DRIVE_FOLDER_ID", "").strip()
GOOGLE_SERVICE_ACCOUNT_FILE = os.getenv("GOOGLE_SERVICE_ACCOUNT_FILE", "credentials/service_account.json")
GOOGLE_OAUTH_CLIENT_FILE = os.getenv("GOOGLE_OAUTH_CLIENT_FILE", "credentials/client_secret.json")
GOOGLE_TOKEN_FILE = os.getenv("GOOGLE_TOKEN_FILE", "credentials/token.json")
LOCAL_DRIVE_DIR = os.getenv("LOCAL_DRIVE_DIR", "")

EMBED_PROVIDER = os.getenv("EMBED_PROVIDER", "ollama").strip().lower()
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "16"))

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2:3b")
FAKE_MODELS = os.getenv("FAKE_MODELS", "0") == "1"

CHUNK_WORDS = int(os.getenv("CHUNK_WORDS", "180"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "35"))
TOP_K = int(os.getenv("TOP_K", "5"))
MIN_SIM = float(os.getenv("MIN_SIM", "0.58"))
# Weight given to dense cosine score vs normalized BM25 score (0..1).
HYBRID_ALPHA = float(os.getenv("HYBRID_ALPHA", "0.65"))

DATA_DIR = os.getenv("DATA_DIR", "data")
MAX_FILE_MB = int(os.getenv("MAX_FILE_MB", "25"))
CACHE_MAX_SIZE = int(os.getenv("CACHE_MAX_SIZE", "128"))
