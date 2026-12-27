"""
Advanced Retrieval Engine (Phase 2: Hybrid Search + Reranking).

Implements four progressive retrieval strategies so users can both benefit
from state-of-the-art retrieval AND benchmark each stage side by side:
1. `semantic`      — Dense vector search using Hugging Face embeddings + ChromaDB.
2. `bm25`          — Sparse lexical search using BM25 (excels at exact terms,
                     acronyms, author names, equations, and IDs).
3. `hybrid`        — Weighted Reciprocal Rank Fusion (RRF) combining dense and
                     BM25 rankings: score(d) = Σ weight / (k_rrf + rank(d)).
4. `hybrid_rerank` — Hybrid retrieval followed by a Cross-Encoder reranker
                     (`cross-encoder/ms-marco-MiniLM-L-6-v2`) that jointly
                     attends to (query, chunk) pairs for sharper relevance.
                     Gracefully falls back to a fast lexical overlap reranker
                     if the Cross-Encoder cannot be loaded.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Protocol, Tuple

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from app.schemas import RetrievalMode, SourceCitation

logger = logging.getLogger(__name__)

# Standard English stopwords trimmed lightly for BM25 / overlap scoring
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
    "has", "have", "he", "in", "is", "it", "its", "of", "on", "or", "that",
    "the", "to", "was", "were", "will", "with", "this", "these", "those",
    "what", "which", "who", "how", "why", "when", "where", "can", "does",
    "do", "did", "about", "into", "their", "there", "they", "we", "you",
}


class VectorStoreLike(Protocol):
    """Minimal protocol required from any vector store backend."""

    def similarity_search_with_scores(
        self, query: str, k: int = 5, doc_ids: Optional[List[str]] = None
    ) -> List[Tuple[Document, float]]: ...

    def get_all_chunks(self, doc_ids: Optional[List[str]] = None) -> List[Document]: ...


def tokenize(text: str) -> List[str]:
    """Simple, dependency-free tokenizer suitable for BM25 and overlap metrics."""
    tokens = re.findall(r"[a-zA-Z0-9]+(?:[-_][a-zA-Z0-9]+)*", text.lower())
    return [tok for tok in tokens if len(tok) > 1 and tok not in _STOPWORDS]


@dataclass
class RetrievedChunk:
    """Intermediate representation tracking scores from every retrieval stage."""

    document: Document
    chunk_id: str
    score: float = 0.0
    vector_score: Optional[float] = None
    bm25_score: Optional[float] = None
    rerank_score: Optional[float] = None
    extra: Dict[str, float] = field(default_factory=dict)

    def to_citation(self, index: int) -> SourceCitation:
        """Convert into a 1-based `SourceCitation` ready for prompts & UI cards."""
        meta = self.document.metadata or {}
        page_val = meta.get("page")
        try:
            page_int = int(page_val) if page_val is not None else None
        except (TypeError, ValueError):
            page_int = None

        excerpt = self.document.page_content.strip()
        return SourceCitation(
            index=index,
            chunk_id=self.chunk_id,
            doc_id=str(meta.get("doc_id", "")),
            source_name=str(meta.get("source_name", "Unknown source")),
            source_type=str(meta.get("source_type", "txt")),
            page=page_int,
            excerpt=excerpt,
            score=round(float(self.score), 4),
            vector_score=round(self.vector_score, 4) if self.vector_score is not None else None,
            bm25_score=round(self.bm25_score, 4) if self.bm25_score is not None else None,
            rerank_score=round(self.rerank_score, 4) if self.rerank_score is not None else None,
        )


def _sigmoid(x: float) -> float:
    """Map raw Cross-Encoder logits cleanly into (0, 1)."""
    try:
        return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x))))
    except OverflowError:
        return 0.0 if x < 0 else 1.0


class CrossEncoderReranker:
    """
    Lazy-loaded Cross-Encoder reranker with safe fallback.

    Why lazy? Loading a neural reranker at app startup slows cold boot.
    We load it only on first `hybrid_rerank` call, and if `sentence-transformers`
    cannot download/run locally, we transparently fall back to a lexical-fusion
    rescorer so the app never crashes.
    """

    def __init__(self, model_name: str, enabled: bool = True) -> None:
        self.model_name = model_name
        self.enabled = enabled
        self._model = None
        self._load_attempted = False

    def _ensure_model(self) -> bool:
        if not self.enabled:
            return False
        if self._load_attempted:
            return self._model is not None

        self._load_attempted = True
        try:
            from sentence_transformers import CrossEncoder

            logger.info("Loading Cross-Encoder reranker: %s", self.model_name)
            self._model = CrossEncoder(self.model_name, device="cpu")
            return True
        except Exception as exc:
            logger.warning(
                "Cross-Encoder '%s' unavailable (%s). Using lexical-fusion fallback.",
                self.model_name,
                exc,
            )
            self._model = None
            return False

    def rerank(
        self, query: str, candidates: List[RetrievedChunk], top_k: int
    ) -> List[RetrievedChunk]:
        """Score and re-order candidates by relevance to `query`."""
        if not candidates:
            return []

        if self._ensure_model() and self._model is not None:
            try:
                pairs = [(query, c.document.page_content[:1800]) for c in candidates]
                raw_scores = self._model.predict(pairs)
                for chunk, raw in zip(candidates, raw_scores):
                    prob = _sigmoid(float(raw))
                    chunk.rerank_score = prob
                    # Blend normalized Cross-Encoder confidence slightly with prior RRF rank
                    chunk.score = 0.85 * prob + 0.15 * min(1.0, chunk.score)
                candidates.sort(key=lambda c: c.score, reverse=True)
                return candidates[:top_k]
            except Exception as exc:
                logger.warning("Cross-Encoder inference failed (%s); falling back.", exc)

        # Lightweight fallback reranker: exact phrase + token overlap + prior hybrid score
        query_lower = query.lower().strip()
        query_tokens = set(tokenize(query))
        for chunk in candidates:
            text_lower = chunk.document.page_content.lower()
            doc_tokens = set(tokenize(text_lower))
            overlap = (
                len(query_tokens & doc_tokens) / max(1, len(query_tokens))
                if query_tokens
                else 0.0
            )
            phrase_bonus = 0.2 if query_lower and len(query_lower) > 3 and query_lower in text_lower else 0.0
            fallback_score = min(1.0, 0.55 * overlap + phrase_bonus + 0.45 * min(1.0, chunk.score))
            chunk.rerank_score = fallback_score
            chunk.score = fallback_score

        candidates.sort(key=lambda c: c.score, reverse=True)
        return candidates[:top_k]


class HybridRerankRetriever:
    """Orchestrates Semantic, BM25, Hybrid (RRF), and Reranked retrieval."""

    def __init__(
        self,
        vector_store: VectorStoreLike,
        vector_weight: float = 0.65,
        bm25_weight: float = 0.35,
        hybrid_fetch_k: int = 12,
        reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        enable_cross_encoder: bool = True,
        rrf_k: int = 60,
    ) -> None:
        self.vector_store = vector_store
        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight
        self.hybrid_fetch_k = hybrid_fetch_k
        self.rrf_k = rrf_k
        self.reranker = CrossEncoderReranker(
            model_name=reranker_model, enabled=enable_cross_encoder
        )

        # Cached BM25 index synced against vector store chunks
        self._bm25_docs: List[Document] = []
        self._bm25_index: Optional[BM25Okapi] = None
        self._bm25_dirty: bool = True

    def invalidate_bm25(self) -> None:
        """Mark the BM25 index stale so it rebuilds on the next query."""
        self._bm25_dirty = True

    def _ensure_bm25(self) -> None:
        """Rebuild the BM25 index from persisted chunks when needed."""
        if not self._bm25_dirty and self._bm25_index is not None:
            return
        chunks = self.vector_store.get_all_chunks()
        self._bm25_docs = chunks
        if not chunks:
            self._bm25_index = None
        else:
            corpus = [tokenize(doc.page_content) or ["_empty_"] for doc in chunks]
            bm25 = BM25Okapi(corpus)
            # Small-corpus fix: standard Okapi IDF evaluates to 0 when df == N/2
            # (e.g., 1 match out of 2 docs). Recompute smooth strictly-positive IDF
            # (Lucene BM25 formula) in O(total unique terms) so BM25 works cleanly
            # for both tiny (1-3 docs) and large collections.
            n_docs = len(corpus)
            term_df: Dict[str, int] = {}
            for doc_freq in bm25.doc_freqs:
                for term in doc_freq.keys():
                    term_df[term] = term_df.get(term, 0) + 1
            bm25.idf = {
                term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
                for term, freq in term_df.items()
            }
            self._bm25_index = bm25
        self._bm25_dirty = False

    def _chunk_id_of(self, doc: Document, fallback_idx: int) -> str:
        meta = doc.metadata or {}
        if meta.get("chunk_id"):
            return str(meta["chunk_id"])
        return f"{meta.get('doc_id', 'doc')}_idx_{fallback_idx}"

    def _search_semantic(
        self, query: str, k: int, doc_ids: Optional[List[str]]
    ) -> List[RetrievedChunk]:
        results = self.vector_store.similarity_search_with_scores(
            query=query, k=k, doc_ids=doc_ids
        )
        chunks: List[RetrievedChunk] = []
        for idx, (doc, score) in enumerate(results):
            chunks.append(
                RetrievedChunk(
                    document=doc,
                    chunk_id=self._chunk_id_of(doc, idx),
                    score=score,
                    vector_score=score,
                )
            )
        return chunks

    def _search_bm25(
        self, query: str, k: int, doc_ids: Optional[List[str]]
    ) -> List[RetrievedChunk]:
        self._ensure_bm25()
        if not self._bm25_index or not self._bm25_docs:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        raw_scores = self._bm25_index.get_scores(query_tokens)
        allowed = set(doc_ids) if doc_ids else None

        scored: List[Tuple[Document, float, int]] = []
        for idx, (doc, score) in enumerate(zip(self._bm25_docs, raw_scores)):
            if allowed and str(doc.metadata.get("doc_id", "")) not in allowed:
                continue
            if score > 0:
                scored.append((doc, float(score), idx))

        if not scored:
            return []

        scored.sort(key=lambda item: item[1], reverse=True)
        max_score = scored[0][1] or 1.0

        results: List[RetrievedChunk] = []
        for doc, raw_s, idx in scored[:k]:
            norm_s = raw_s / max_score
            results.append(
                RetrievedChunk(
                    document=doc,
                    chunk_id=self._chunk_id_of(doc, idx),
                    score=norm_s,
                    bm25_score=norm_s,
                )
            )
        return results

    def _fuse_rrf(
        self,
        vector_hits: List[RetrievedChunk],
        bm25_hits: List[RetrievedChunk],
        top_k: int,
    ) -> List[RetrievedChunk]:
        """
        Combine dense vector and BM25 rankings using weighted Reciprocal Rank Fusion.

        RRF is robust because it fuses *ranks* instead of raw incompatible scores
        (cosine similarities vs unbounded BM25 scores).
        """
        fused: Dict[str, RetrievedChunk] = {}
        rrf_totals: Dict[str, float] = {}

        # Theoretical maximum possible RRF score for normalization into [0, 1]
        max_possible = (self.vector_weight + self.bm25_weight) / (self.rrf_k + 1)

        for rank, hit in enumerate(vector_hits, start=1):
            rrf_totals[hit.chunk_id] = rrf_totals.get(hit.chunk_id, 0.0) + (
                self.vector_weight / (self.rrf_k + rank)
            )
            fused[hit.chunk_id] = hit

        for rank, hit in enumerate(bm25_hits, start=1):
            rrf_totals[hit.chunk_id] = rrf_totals.get(hit.chunk_id, 0.0) + (
                self.bm25_weight / (self.rrf_k + rank)
            )
            if hit.chunk_id in fused:
                fused[hit.chunk_id].bm25_score = hit.bm25_score
            else:
                fused[hit.chunk_id] = hit

        results: List[RetrievedChunk] = []
        for chunk_id, total in rrf_totals.items():
            chunk = fused[chunk_id]
            chunk.score = min(1.0, total / max_possible) if max_possible > 0 else total
            results.append(chunk)

        results.sort(key=lambda c: c.score, reverse=True)
        return results[:top_k]

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        mode: RetrievalMode = RetrievalMode.HYBRID_RERANK,
        doc_ids: Optional[List[str]] = None,
    ) -> List[RetrievedChunk]:
        """Execute retrieval according to the requested strategy."""
        clean_query = query.strip()
        if not clean_query:
            return []

        if mode == RetrievalMode.SEMANTIC:
            return self._search_semantic(clean_query, k=top_k, doc_ids=doc_ids)

        if mode == RetrievalMode.BM25:
            return self._search_bm25(clean_query, k=top_k, doc_ids=doc_ids)

        fetch_k = max(top_k * 2, self.hybrid_fetch_k)
        vector_hits = self._search_semantic(clean_query, k=fetch_k, doc_ids=doc_ids)
        bm25_hits = self._search_bm25(clean_query, k=fetch_k, doc_ids=doc_ids)

        if mode == RetrievalMode.HYBRID:
            return self._fuse_rrf(vector_hits, bm25_hits, top_k=top_k)

        # HYBRID_RERANK: fuse generously, then rerank precisely
        fused_pool = self._fuse_rrf(vector_hits, bm25_hits, top_k=fetch_k)
        return self.reranker.rerank(clean_query, fused_pool, top_k=top_k)
