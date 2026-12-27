"""
Shared Pydantic schemas for doclumi.

These data models are reused across the RAG pipeline, FastAPI endpoints,
SQLite storage layer, and Streamlit UI so every component agrees on exact
field names and types.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    """Return current UTC timestamp as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


class RetrievalMode(str, Enum):
    """Supported retrieval strategies."""

    SEMANTIC = "semantic"          # Phase 1: Dense vector similarity search
    BM25 = "bm25"                  # Keyword / lexical search
    HYBRID = "hybrid"              # Phase 2: Dense + BM25 fused with RRF
    HYBRID_RERANK = "hybrid_rerank"  # Phase 2: Hybrid + Cross-Encoder reranking


class SourceType(str, Enum):
    """Types of knowledge sources users can ingest."""

    PDF = "pdf"
    TXT = "txt"
    MARKDOWN = "md"
    URL = "url"


class VerificationVerdict(str, Enum):
    """Groundedness verdict produced by the context verification engine."""

    SUPPORTED = "supported"
    PARTIALLY_SUPPORTED = "partially_supported"
    UNSUPPORTED = "unsupported"
    NOT_VERIFIED = "not_verified"


class DocumentRecord(BaseModel):
    """Metadata for an ingested document stored in SQLite."""

    doc_id: str
    source_name: str
    source_type: SourceType
    origin: str = ""  # Original filename or URL
    page_count: int = 1
    chunk_count: int = 0
    char_count: int = 0
    content_hash: str
    uploaded_at: str = Field(default_factory=utc_now_iso)
    summary: Optional[str] = None


class IngestionResult(BaseModel):
    """Outcome of ingesting a single file or website URL."""

    success: bool
    duplicate: bool = False
    message: str
    document: Optional[DocumentRecord] = None


class SourceCitation(BaseModel):
    """A single retrieved chunk formatted as a citable source card."""

    index: int  # 1-based tag matching [Source N] in the AI response
    chunk_id: str
    doc_id: str
    source_name: str
    source_type: str
    page: Optional[int] = None
    excerpt: str
    score: float = 0.0
    vector_score: Optional[float] = None
    bm25_score: Optional[float] = None
    rerank_score: Optional[float] = None


class VerificationResult(BaseModel):
    """Hallucination & groundedness audit for a generated answer."""

    verdict: VerificationVerdict = VerificationVerdict.NOT_VERIFIED
    groundedness_score: float = Field(default=0.0, ge=0.0, le=1.0)
    citation_coverage: float = Field(default=0.0, ge=0.0, le=1.0)
    valid_citations: List[int] = Field(default_factory=list)
    invalid_citations: List[int] = Field(default_factory=list)
    supported_claims: List[str] = Field(default_factory=list)
    unsupported_claims: List[str] = Field(default_factory=list)
    hallucination_risk: str = "medium"  # "low" | "medium" | "high"
    explanation: str = ""
    method: str = "deterministic"  # "deterministic" | "hybrid_llm_judge"


class QueryRequest(BaseModel):
    """Request payload for asking a question against indexed documents."""

    question: str = Field(..., min_length=1, max_length=4000)
    session_id: Optional[str] = None
    top_k: int = Field(default=5, ge=1, le=20)
    retrieval_mode: RetrievalMode = RetrievalMode.HYBRID_RERANK
    doc_ids: Optional[List[str]] = None  # Optional filter to specific documents
    verify_answer: bool = True
    use_memory: bool = True


class QueryResponse(BaseModel):
    """Complete RAG answer with citations, verification, and timing metadata."""

    session_id: str
    question: str
    standalone_question: str
    answer: str
    citations: List[SourceCitation] = Field(default_factory=list)
    verification: VerificationResult = Field(default_factory=VerificationResult)
    retrieval_mode: RetrievalMode = RetrievalMode.HYBRID_RERANK
    latency_ms: float = 0.0
    model_used: str = ""
    created_at: str = Field(default_factory=utc_now_iso)


class ChatMessage(BaseModel):
    """A single turn inside a persisted conversation session."""

    id: Optional[int] = None
    session_id: str
    role: str  # "user" | "assistant"
    content: str
    citations: List[SourceCitation] = Field(default_factory=list)
    verification: Optional[VerificationResult] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=utc_now_iso)


class ChatSession(BaseModel):
    """Conversation metadata displayed in the sidebar chat history."""

    session_id: str
    title: str
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
    message_count: int = 0


class SummaryRequest(BaseModel):
    """Request to summarize one or more indexed documents."""

    doc_ids: List[str] = Field(default_factory=list)
    style: str = "structured"  # "brief" | "structured" | "executive"


class CompareRequest(BaseModel):
    """Request to compare two or more documents side by side."""

    doc_ids: List[str] = Field(..., min_length=2)
    focus: str = "key themes, methodology, findings, and contradictions"


class ReportRequest(BaseModel):
    """Request to generate a structured research report."""

    topic: str = Field(..., min_length=3, max_length=500)
    doc_ids: Optional[List[str]] = None
    top_k: int = Field(default=10, ge=3, le=25)
    include_citations: bool = True


class ResearchOutput(BaseModel):
    """Output model for summarization, comparison, and report generation."""

    task: str  # "summary" | "comparison" | "report"
    title: str
    content: str
    sources_used: List[str] = Field(default_factory=list)
    citations: List[SourceCitation] = Field(default_factory=list)
    generated_at: str = Field(default_factory=utc_now_iso)


class EvalSample(BaseModel):
    """Single labeled evaluation question for retrieval benchmarking."""

    question: str
    relevant_sources: List[str] = Field(
        default_factory=list,
        description="Substrings or exact source names considered relevant.",
    )
    expected_answer: Optional[str] = None


class RetrievalMetrics(BaseModel):
    """Aggregate IR metrics comparing retrieval strategies."""

    mode: str
    num_samples: int
    top_k: int
    hit_rate_at_k: float
    mrr: float
    precision_at_k: float
    recall_at_k: float
    avg_latency_ms: float
    per_sample: List[Dict[str, Any]] = Field(default_factory=list)


class EvalRequest(BaseModel):
    """Request payload for running retrieval evaluation."""

    samples: List[EvalSample] = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)
    modes: List[RetrievalMode] = Field(
        default_factory=lambda: [
            RetrievalMode.SEMANTIC,
            RetrievalMode.BM25,
            RetrievalMode.HYBRID,
            RetrievalMode.HYBRID_RERANK,
        ]
    )


class HealthResponse(BaseModel):
    """Status snapshot returned by GET /health."""

    status: str = "ok"
    app: str = "doclumi"
    version: str = "1.0.0"
    gemini_configured: bool
    gemini_model: str
    embedding_model: str
    reranker_enabled: bool
    document_count: int
    chunk_count: int
