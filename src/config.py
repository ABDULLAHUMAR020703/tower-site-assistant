"""Paths, settings and the Gemini connection. All paths are relative to the project folder."""
import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
KB_DIR, IMAGE_DIR, DATA_DIR, EVAL_DIR = ROOT / "knowledge_base", ROOT / "images", ROOT / "data", ROOT / "evaluation"
ARTIFACT_DIR, RESULTS_DIR = ROOT / "artifacts", ROOT / "evaluation" / "results"

# The project .env wins; otherwise the course-level .env one folder up. Values are never printed.
load_dotenv(ROOT / ".env")
load_dotenv(ROOT.parent / ".env")

LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "gemini-embedding-2")
EMBEDDING_DIM = 768
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")   # hosts with little memory set a smaller one

CANDIDATE_K = 10          # candidates per retriever
TOP_K = 5                 # sections returned to the agent
WEIGHTS = [0.5, 0.5]      # [BM25, semantic]
RRF_C = 60
MAX_TOOL_CALLS = 10       # hard limit per investigation
LLM_RPM = int(os.getenv("LLM_RPM", "15"))   # client-side rate limit

MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_UPLOAD_SIDE = 6000


def api_key() -> str:
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY is missing. Copy .env.example to .env in the project folder and add your key.")
    return key


@lru_cache(maxsize=1)
def verify_models() -> dict:
    """Confirm the configured models exist for this key. Nothing is substituted automatically."""
    from google import genai

    client = genai.Client(api_key=api_key())
    available = {m.name.split("/")[-1]: list(m.supported_actions or []) for m in client.models.list()}
    for name, action in ((LLM_MODEL, "generateContent"), (EMBEDDING_MODEL, "embedContent")):
        if action not in available.get(name, []):
            options = sorted(n for n, a in available.items() if action in a)
            raise RuntimeError(f"Model {name!r} is not available. Models supporting {action}: {options}")
    return {"llm": LLM_MODEL, "embedding": EMBEDDING_MODEL}


@lru_cache(maxsize=1)
def _rate_limiter():
    from langchain_core.rate_limiters import InMemoryRateLimiter

    return InMemoryRateLimiter(requests_per_second=LLM_RPM / 60, check_every_n_seconds=0.2, max_bucket_size=2)


@lru_cache(maxsize=2)
def chat_model(json_mode: bool = False):
    """One shared Gemini chat model. Gemini 3.5 Flash-Lite ignores temperature, so none is sent."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    extra = {"response_mime_type": "application/json"} if json_mode else {}
    return ChatGoogleGenerativeAI(model=LLM_MODEL, api_key=api_key(), rate_limiter=_rate_limiter(),
                                  max_retries=6, timeout=90, **extra)
