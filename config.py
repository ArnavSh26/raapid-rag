"""All settings in one place. The secret API key is read from the .env file."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

DOCUMENTS_DIR = ROOT / "documents"
EVAL_FILE = ROOT / "eval" / "questions.json"
LOG_FILE = ROOT / "logs" / "runs.jsonl"

# --- Chunking ---
CHUNK_WORDS = 120      # big enough for one full section, small enough to cite precisely
OVERLAP_WORDS = 25     # repeated words, so a fact on a boundary is not cut in half

# --- Retrieval ---
EMBED_MODEL = "BAAI/bge-small-en-v1.5"   # free, runs on your laptop
TOP_K = 5                                # chunks sent to the LLM
MIN_SIMILARITY = 0.55                    # below this, refuse without calling the LLM

# --- LLM ---
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
LLM_FALLBACK_MODEL = os.getenv("LLM_FALLBACK_MODEL", "openai/gpt-oss-20b")
LLM_TIMEOUT_SECONDS = 40
MAX_LLM_ATTEMPTS = 3      # tries per model when rate-limited or offline
MAX_TOOL_ROUNDS = 2       # the model may look up codes at most twice
MAX_ANSWER_ATTEMPTS = 3   # 1 normal try + 2 repairs
TOOL_TIMEOUT_SECONDS = 3
DEBUG = True              # print rejected answers; set to False before using real patient data

# US dollars per 1 million tokens (input, output). Groq prices, checked Jan 2027.
PRICES = {
    "openai/gpt-oss-120b": (0.33, 0.71),
    "openai/gpt-oss-20b": (0.17, 0.36),
}
