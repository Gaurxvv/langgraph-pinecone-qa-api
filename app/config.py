"""Central config loaded from environment variables (.env)."""
import os

from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
OPENAI_BASE_URL = os.environ.get("OPENAI_BASE_URL", "")

CHAT_API_KEY = os.environ.get("CHAT_API_KEY", "") or OPENAI_API_KEY
CHAT_BASE_URL = os.environ.get("CHAT_BASE_URL", "") or OPENAI_BASE_URL

EMBEDDING_API_KEY = os.environ.get("EMBEDDING_API_KEY", "") or OPENAI_API_KEY or CHAT_API_KEY
EMBEDDING_BASE_URL = os.environ.get("EMBEDDING_BASE_URL", "") or OPENAI_BASE_URL or CHAT_BASE_URL

PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY", "")
PINECONE_INDEX_NAME = os.environ.get("PINECONE_INDEX_NAME", "gen-ai-takehome")
PINECONE_CLOUD = os.environ.get("PINECONE_CLOUD", "aws")
PINECONE_REGION = os.environ.get("PINECONE_REGION", "us-east-1")

EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "nvidia/nv-embed-v1")
EMBEDDING_DIM = int(os.environ.get("EMBEDDING_DIM", "4096"))
CHAT_MODEL = os.environ.get("CHAT_MODEL", "nvidia/nemotron-3-ultra-550b-a55b")

TOP_K = int(os.environ.get("TOP_K", "5"))
MAX_RETRY_STEPS = int(os.environ.get("MAX_RETRY_STEPS", "3"))

CORPUS_DIR = os.environ.get("CORPUS_DIR", "gen_ai_takehome_sample_corpus")


def require_keys() -> None:
    """Fail fast with a clear message if required secrets are missing.

    Called inside request handlers / ingest, not at import time, so the app
    can still be imported (and e.g. tested) without real keys set.
    """
    missing = []
    if not PINECONE_API_KEY:
        missing.append("PINECONE_API_KEY")
    if not CHAT_API_KEY:
        missing.append("CHAT_API_KEY or OPENAI_API_KEY")
    if not EMBEDDING_API_KEY:
        missing.append("EMBEDDING_API_KEY or OPENAI_API_KEY")
    if missing:
        raise RuntimeError(
            f"Missing required environment variables: {', '.join(missing)}. "
            "Copy .env.example to .env and fill in your own keys."
        )

