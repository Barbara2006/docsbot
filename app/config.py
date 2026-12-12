"""Settings, read from environment variables (or a .env file)."""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    database_url: str = os.getenv(
        "DATABASE_URL", "postgresql://docsbot:docsbot@localhost:5432/docsbot"
    )
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    chat_model: str = os.getenv("CHAT_MODEL", "gemini-flash-latest")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
    embedding_dim: int = int(os.getenv("EMBEDDING_DIM", "768"))

    # Crawling and retrieval limits
    max_pages: int = int(os.getenv("MAX_PAGES", "10"))
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1200"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "150"))
    top_k: int = int(os.getenv("TOP_K", "5"))
    # Chunks less similar than this are ignored, so the bot says "I don't know"
    # instead of answering from unrelated text.
    min_similarity: float = float(os.getenv("MIN_SIMILARITY", "0.55"))
    # Gemini's free tier allows 100 embeddings per minute. Stay a little under it.
    embed_per_minute: int = int(os.getenv("EMBED_PER_MINUTE", "90"))
    max_upload_mb: int = int(os.getenv("MAX_UPLOAD_MB", "10"))


settings = Settings()
