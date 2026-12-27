"""
Centralized configuration for doclumi.

Reads environment variables from a local `.env` file using pydantic-settings.
Keeping all settings in one module avoids scattered `os.getenv` calls and makes
it easy to tune chunk sizes, retrieval weights, models, and storage paths.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Project root directory (parent of `app/`)
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Typed application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- Gemini API Settings ---
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    google_api_key: str = Field(default="", alias="GOOGLE_API_KEY")
    gemini_model: str = Field(default="gemini-3.5-flash-lite", alias="GEMINI_MODEL")
    gemini_temperature: float = Field(default=0.2, ge=0.0, le=2.0, alias="GEMINI_TEMPERATURE")
    gemini_max_output_tokens: int = Field(default=2048, ge=128, alias="GEMINI_MAX_OUTPUT_TOKENS")

    # --- Embeddings & Reranking ---
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        alias="EMBEDDING_MODEL",
    )
    reranker_model: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        alias="RERANKER_MODEL",
    )
    enable_cross_encoder: bool = Field(default=True, alias="ENABLE_CROSS_ENCODER")

    # --- Chunking & Retrieval ---
    chunk_size: int = Field(default=900, ge=200, le=4000, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=180, ge=0, le=1000, alias="CHUNK_OVERLAP")
    default_top_k: int = Field(default=5, ge=1, le=20, alias="DEFAULT_TOP_K")
    hybrid_fetch_k: int = Field(default=12, ge=2, le=50, alias="HYBRID_FETCH_K")
    bm25_weight: float = Field(default=0.35, ge=0.0, le=1.0, alias="BM25_WEIGHT")
    vector_weight: float = Field(default=0.65, ge=0.0, le=1.0, alias="VECTOR_WEIGHT")

    # --- Local Storage Paths ---
    data_dir: str = Field(default="data", alias="DATA_DIR")
    chroma_persist_dir: str = Field(default="data/chroma_db", alias="CHROMA_PERSIST_DIR")
    chroma_collection: str = Field(default="doclumi_knowledge", alias="CHROMA_COLLECTION")
    sqlite_db_path: str = Field(default="data/doclumi.db", alias="SQLITE_DB_PATH")
    upload_dir: str = Field(default="data/uploads", alias="UPLOAD_DIR")

    # --- Hallucination Verification ---
    enable_llm_verification: bool = Field(default=True, alias="ENABLE_LLM_VERIFICATION")

    # --- FastAPI Backend ---
    api_host: str = Field(default="127.0.0.1", alias="API_HOST")
    api_port: int = Field(default=8000, alias="API_PORT")
    cors_origins: str = Field(
        default="http://localhost:8501,http://127.0.0.1:8501",
        alias="CORS_ORIGINS",
    )

    # --- Streamlit UI Integration ---
    use_api_backend: bool = Field(default=False, alias="USE_API_BACKEND")
    api_base_url: str = Field(default="http://127.0.0.1:8000", alias="API_BASE_URL")

    @property
    def active_gemini_api_key(self) -> str:
        """Return the configured Gemini key, ignoring placeholder values."""
        for candidate in (self.gemini_api_key, self.google_api_key):
            cleaned = candidate.strip()
            if cleaned and "your_gemini_api_key" not in cleaned.lower():
                return cleaned
        return ""

    @property
    def has_gemini_key(self) -> bool:
        """Check whether a real Gemini API key appears to be configured."""
        return bool(self.active_gemini_api_key)

    @property
    def cors_origin_list(self) -> List[str]:
        """Parse comma-separated CORS origins into a clean list."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    def resolve_path(self, relative_or_absolute: str) -> Path:
        """Resolve a configured path relative to the project root."""
        path = Path(relative_or_absolute)
        return path if path.is_absolute() else PROJECT_ROOT / path

    @property
    def data_path(self) -> Path:
        return self.resolve_path(self.data_dir)

    @property
    def chroma_path(self) -> Path:
        return self.resolve_path(self.chroma_persist_dir)

    @property
    def sqlite_path(self) -> Path:
        return self.resolve_path(self.sqlite_db_path)

    @property
    def upload_path(self) -> Path:
        return self.resolve_path(self.upload_dir)

    def ensure_directories(self) -> None:
        """Create required runtime directories if they do not exist."""
        self.data_path.mkdir(parents=True, exist_ok=True)
        self.chroma_path.mkdir(parents=True, exist_ok=True)
        self.upload_path.mkdir(parents=True, exist_ok=True)
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)

        # Ensure LangChain Google GenAI also sees GOOGLE_API_KEY when GEMINI_API_KEY is used.
        if self.active_gemini_api_key and not os.environ.get("GOOGLE_API_KEY"):
            os.environ["GOOGLE_API_KEY"] = self.active_gemini_api_key


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings singleton and ensure runtime folders exist."""
    settings = Settings()
    settings.ensure_directories()
    return settings
