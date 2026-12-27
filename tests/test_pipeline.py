"""End-to-end tests for DocLumiPipeline with mocked vector store and Gemini LLM."""

from __future__ import annotations

from typing import List, Optional, Tuple

from langchain_core.documents import Document

from app.config import Settings
from app.rag.pipeline import DocLumiPipeline
from app.rag.retriever import tokenize
from app.schemas import EvalSample, QueryRequest, RetrievalMode
from app.storage import LocalStorage


class InMemoryVectorStore:
    def __init__(self) -> None:
        self.chunks: List[Document] = []

    def add_chunks(self, chunks: List[Document]) -> List[str]:
        self.chunks.extend(chunks)
        return [c.metadata["chunk_id"] for c in chunks]

    def delete_document(self, doc_id: str) -> None:
        self.chunks = [c for c in self.chunks if c.metadata.get("doc_id") != doc_id]

    def count(self) -> int:
        return len(self.chunks)

    def get_all_chunks(self, doc_ids: Optional[List[str]] = None) -> List[Document]:
        if not doc_ids:
            return list(self.chunks)
        allowed = set(doc_ids)
        return [c for c in self.chunks if c.metadata.get("doc_id") in allowed]

    def similarity_search_with_scores(
        self, query: str, k: int = 5, doc_ids: Optional[List[str]] = None
    ) -> List[Tuple[Document, float]]:
        q_tokens = set(tokenize(query))
        pool = self.get_all_chunks(doc_ids)
        scored = []
        for c in pool:
            tokens = set(tokenize(c.page_content))
            sim = len(q_tokens & tokens) / max(1, len(q_tokens)) if q_tokens else 0.0
            scored.append((c, sim))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:k]


class FakeGeminiClient:
    is_configured = True

    def generate(self, prompt: str, system_prompt=None, temperature=None) -> str:
        if "Standalone Search Query" in prompt:
            return "How does RAG reduce hallucination with citations?"
        if "fact-checking evaluator" in prompt:
            return (
                '{"verdict": "supported", "groundedness_score": 0.9, '
                '"supported_claims": ["RAG grounds answers"], '
                '"unsupported_claims": [], "explanation": "Fully grounded."}'
            )
        if "Research Report" in prompt:
            return "# RAG Report\n## 1. Executive Summary\nRAG grounds answers using retrieved evidence [Source 1]."
        if "Compare the following" in prompt:
            return "## Overview Table\nBoth documents discuss retrieval strategies [Source 1][Source 2]."
        if "Summarize the document" in prompt:
            return "- Summary: RAG improves accuracy with grounded retrieval [Source 1]."
        return "RAG reduces hallucination by grounding answers in retrieved sources with citations [Source 1]."


def _build_test_pipeline(tmp_path) -> DocLumiPipeline:
    settings = Settings(
        data_dir=str(tmp_path / "data"),
        chroma_persist_dir=str(tmp_path / "data" / "chroma"),
        sqlite_db_path=str(tmp_path / "data" / "doclumi.db"),
        upload_dir=str(tmp_path / "data" / "uploads"),
        enable_cross_encoder=False,
        chunk_size=400,
        chunk_overlap=60,
    )
    return DocLumiPipeline(
        settings=settings,
        storage=LocalStorage(tmp_path / "data" / "doclumi.db"),
        vector_store=InMemoryVectorStore(),
        llm_client=FakeGeminiClient(),
    )


def test_full_pipeline_lifecycle(tmp_path):
    pipeline = _build_test_pipeline(tmp_path)

    # 1. Ingest two documents & confirm duplicate detection
    r1 = pipeline.ingest_file(
        b"RAG reduces hallucination by grounding answers in retrieved sources with citations.",
        "rag_overview.md",
    )
    assert r1.success and not r1.duplicate
    r1_dup = pipeline.ingest_file(
        b"RAG reduces hallucination by grounding answers in retrieved sources with citations.",
        "rag_copy.md",
    )
    assert r1_dup.success and r1_dup.duplicate

    r2 = pipeline.ingest_file(
        b"Hybrid search combines BM25 keyword scoring with dense vector embeddings using RRF.",
        "hybrid_search.txt",
    )
    assert r2.success
    assert len(pipeline.list_documents()) == 2

    # 2. Ask question -> verified response with citations
    ans1 = pipeline.ask(
        QueryRequest(
            question="How does RAG reduce hallucination?",
            retrieval_mode=RetrievalMode.HYBRID_RERANK,
            top_k=2,
        )
    )
    assert "[Source 1]" in ans1.answer
    assert ans1.citations
    assert ans1.verification.verdict.value == "supported"

    # 3. Follow-up question triggers conversational memory rewrite
    ans2 = pipeline.ask(
        QueryRequest(
            question="And how does it cite them?",
            session_id=ans1.session_id,
            use_memory=True,
        )
    )
    assert "RAG reduce hallucination" in ans2.standalone_question
    assert len(pipeline.get_session_messages(ans1.session_id)) == 4

    # 4. Summarization, Comparison & Report
    summary = pipeline.summarize([r1.document.doc_id], style="brief")
    assert "Summary" in summary.content
    assert pipeline.storage.get_document_by_id(r1.document.doc_id).summary is not None

    comparison = pipeline.compare(
        [r1.document.doc_id, r2.document.doc_id],
        focus="retrieval approaches",
    )
    assert "Overview Table" in comparison.content

    report = pipeline.generate_report(topic="Modern RAG Pipelines", top_k=2)
    assert "Executive Summary" in report.content

    # 5. Evaluation benchmark
    eval_results = pipeline.evaluate_retrieval(
        samples=[EvalSample(question="BM25 keyword RRF", relevant_sources=["hybrid_search"])],
        top_k=2,
        modes=[RetrievalMode.BM25, RetrievalMode.HYBRID],
    )
    assert len(eval_results) == 2
    assert eval_results[0].hit_rate_at_k == 1.0

    # 6. Delete document cleans up metadata and vectors
    assert pipeline.delete_document(r1.document.doc_id) is True
    assert len(pipeline.list_documents()) == 1
    assert pipeline.vector_store.count() == 1
