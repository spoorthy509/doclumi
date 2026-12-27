"""
Resilient embedding provider for doclumi (Phase 1: Vector Embeddings).

Tries providers in order so doclumi works across both unrestricted environments
and machines with strict OS policies (e.g., Windows Smart App Control blocking
unsigned native `.pyd` extensions inside `torch` or `regex`):

1. **Hugging Face (`sentence-transformers/all-MiniLM-L6-v2`)** — Primary local
   neural embedding model (L2-normalized, zero API cost).
2. **Google Gemini (`gemini-embedding-001`)** — High-quality neural semantic
   embedding fallback when `sentence-transformers` cannot load and a
   `GEMINI_API_KEY` is configured.
3. **Local Hashing Vectorizer (`sklearn` + `numpy`)** — Deterministic offline
   fallback (1024-d L2-normalized n-gram vectors) so uploads and search still
   work with zero external dependencies or API keys.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import List, Tuple

import numpy as np
from langchain_core.embeddings import Embeddings

logger = logging.getLogger(__name__)


class EmbeddingLoadError(Exception):
    """Raised when no embedding provider can be initialized."""


class NormalizedEmbeddings(Embeddings):
    """Wraps any LangChain Embeddings provider to ensure L2-normalized vectors."""

    def __init__(self, inner: Embeddings) -> None:
        self._inner = inner

    @staticmethod
    def _normalize(vectors: List[List[float]]) -> List[List[float]]:
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim == 1:
            norm = float(np.linalg.norm(arr))
            return [(arr / norm).tolist()] if norm > 0 else [arr.tolist()]
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (arr / norms).tolist()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        return self._normalize(self._inner.embed_documents(texts))

    def embed_query(self, text: str) -> List[float]:
        return self._normalize([self._inner.embed_query(text)])[0]


class LocalHashingEmbeddings(Embeddings):
    """
    Fast, stateless, deterministic local embedding fallback using scikit-learn's
    `HashingVectorizer` over word and character n-grams.

    Produces L2-normalized 1024-d float vectors with zero network calls and no
    dependency on `torch` or `transformers`.
    """

    def __init__(self, n_features: int = 1024) -> None:
        from sklearn.feature_extraction.text import HashingVectorizer

        self.n_features = n_features
        self._word_vec = HashingVectorizer(
            n_features=n_features,
            ngram_range=(1, 2),
            alternate_sign=False,
            norm=None,
            lowercase=True,
            stop_words="english",
        )
        self._char_vec = HashingVectorizer(
            n_features=n_features,
            analyzer="char_wb",
            ngram_range=(3, 5),
            alternate_sign=False,
            norm=None,
            lowercase=True,
        )

    def _encode(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        w_mat = self._word_vec.transform(texts).toarray().astype(np.float32)
        c_mat = self._char_vec.transform(texts).toarray().astype(np.float32)
        combined = 0.75 * w_mat + 0.25 * c_mat
        norms = np.linalg.norm(combined, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (combined / norms).tolist()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self._encode(texts)

    def embed_query(self, text: str) -> List[float]:
        return self._encode([text])[0]


@lru_cache(maxsize=4)
def _load_huggingface_embeddings(model_name: str) -> Embeddings:
    """Attempt to import `sentence_transformers` directly first for accurate diagnostics."""
    # Pre-import catches DLL / Smart App Control errors explicitly instead of
    # letting langchain_huggingface mask them as "package not installed".
    import sentence_transformers  # noqa: F401
    from langchain_huggingface import HuggingFaceEmbeddings

    logger.info("Loading Hugging Face embedding model: %s", model_name)
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def get_embedding_model(
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    gemini_api_key: str = "",
) -> Embeddings:
    """Backward-compatible helper returning only the Embeddings instance."""
    embeddings, _ = create_embedding_model(
        model_name=model_name, gemini_api_key=gemini_api_key
    )
    return embeddings


def create_embedding_model(
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    gemini_api_key: str = "",
) -> Tuple[Embeddings, str]:
    """
    Create the best available embedding model and return `(embeddings, label)`.

    Order: Hugging Face local -> Gemini API embeddings -> Local hashing fallback.
    """
    # 1. Primary: Local Hugging Face sentence-transformers
    try:
        return _load_huggingface_embeddings(model_name), f"huggingface:{model_name}"
    except Exception as hf_exc:
        logger.warning(
            "Hugging Face embeddings '%s' unavailable (%s). Trying fallback provider.",
            model_name,
            hf_exc,
        )

    # 2. Fallback #1: Google Gemini neural embeddings (when API key is configured)
    clean_key = (gemini_api_key or "").strip()
    if clean_key:
        try:
            from langchain_google_genai import GoogleGenerativeAIEmbeddings

            gemini_embed = GoogleGenerativeAIEmbeddings(
                model="gemini-embedding-001",
                google_api_key=clean_key,
                output_dimensionality=768,
            )
            logger.info("Using Google Gemini fallback embeddings: gemini-embedding-001")
            return NormalizedEmbeddings(gemini_embed), "gemini:gemini-embedding-001"
        except Exception as gem_exc:
            logger.warning(
                "Gemini embeddings unavailable (%s). Falling back to local hashing embeddings.",
                gem_exc,
            )

    # 3. Fallback #2: Zero-dependency local hashing embeddings
    try:
        logger.info("Using offline LocalHashingEmbeddings fallback (1024-d)")
        return LocalHashingEmbeddings(n_features=1024), "local:hashing-1024d"
    except Exception as local_exc:
        raise EmbeddingLoadError(
            f"All embedding providers failed. Last error: {local_exc}"
        ) from local_exc
