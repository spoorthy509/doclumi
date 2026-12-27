"""Tests for BM25, dense, RRF hybrid fusion, and fallback reranking."""

from __future__ import annotations

from typing import List, Optional, Tuple

from langchain_core.documents import Document

from app.rag.retriever import HybridRerankRetriever, tokenize
from app.schemas import RetrievalMode


class FakeVectorStore:
    """Lightweight in-memory stand-in for ChromaVectorStore."""

    def __init__(self, docs: List[Document]) -> None:
        self.docs = docs

    def get_all_chunks(self, doc_ids: Optional[List[str]] = None) -> List[Document]:
        if not doc_ids:
            return list(self.docs)
        allowed = set(doc_ids)
        return [d for d in self.docs if d.metadata.get("doc_id") in allowed]

    def similarity_search_with_scores(
        self, query: str, k: int = 5, doc_ids: Optional[List[str]] = None
    ) -> List[Tuple[Document, float]]:
        q_tokens = set(tokenize(query))
        candidates = self.get_all_chunks(doc_ids=doc_ids)
        scored = []
        for doc in candidates:
            d_tokens = set(tokenize(doc.page_content))
            sim = len(q_tokens & d_tokens) / max(1, len(q_tokens)) if q_tokens else 0.0
            scored.append((doc, sim))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:k]


def _sample_docs() -> List[Document]:
    return [
        Document(
            page_content="Retrieval-Augmented Generation combines dense retrieval with language models to reduce hallucination.",
            metadata={"doc_id": "d1", "chunk_id": "d1_c0", "source_name": "rag_paper.pdf", "source_type": "pdf", "page": 1},
        ),
        Document(
            page_content="BM25 uses term frequency and inverse document frequency for exact keyword matching.",
            metadata={"doc_id": "d2", "chunk_id": "d2_c0", "source_name": "bm25_guide.md", "source_type": "md", "page": 1},
        ),
        Document(
            page_content="Cross-encoder rerankers score query-document pairs jointly for higher retrieval precision.",
            metadata={"doc_id": "d3", "chunk_id": "d3_c0", "source_name": "rerank_notes.txt", "source_type": "txt", "page": 2},
        ),
    ]


def test_bm25_finds_exact_term_match():
    retriever = HybridRerankRetriever(FakeVectorStore(_sample_docs()), enable_cross_encoder=False)
    hits = retriever.retrieve("inverse document frequency BM25", top_k=2, mode=RetrievalMode.BM25)
    assert hits
    assert hits[0].document.metadata["source_name"] == "bm25_guide.md"
    assert hits[0].bm25_score is not None


def test_hybrid_rrf_combines_dense_and_bm25_scores():
    retriever = HybridRerankRetriever(FakeVectorStore(_sample_docs()), enable_cross_encoder=False)
    hits = retriever.retrieve("RAG hallucination retrieval", top_k=3, mode=RetrievalMode.HYBRID)
    assert hits
    assert hits[0].document.metadata["source_name"] == "rag_paper.pdf"
    assert hits[0].vector_score is not None
    assert hits[0].bm25_score is not None


def test_hybrid_rerank_fallback_scores_cleanly():
    retriever = HybridRerankRetriever(FakeVectorStore(_sample_docs()), enable_cross_encoder=False)
    hits = retriever.retrieve(
        "cross-encoder rerankers precision",
        top_k=2,
        mode=RetrievalMode.HYBRID_RERANK,
    )
    assert len(hits) == 2
    assert hits[0].document.metadata["source_name"] == "rerank_notes.txt"
    assert hits[0].rerank_score is not None


def test_doc_id_filter_scopes_results():
    retriever = HybridRerankRetriever(FakeVectorStore(_sample_docs()), enable_cross_encoder=False)
    hits = retriever.retrieve(
        "retrieval models",
        top_k=5,
        mode=RetrievalMode.HYBRID,
        doc_ids=["d2"],
    )
    assert all(h.document.metadata["doc_id"] == "d2" for h in hits)
