"""
FastAPI REST API for doclumi — AI Research and Knowledge Assistant.

Provides documented, typed endpoints for every RAG capability:
- GET    /health                          System & model status
- POST   /documents/upload                Upload one or more PDF/TXT/MD files
- POST   /documents/url                   Ingest a website URL or PDF link
- GET    /documents                       List indexed documents
- DELETE /documents/{doc_id}              Delete a document from ChromaDB & SQLite
- POST   /chat/query                      Ask a question with hybrid RAG + verification
- GET    /sessions                        List conversation history sessions
- POST   /sessions                        Create a new conversation session
- GET    /sessions/{session_id}/messages  Retrieve persisted messages
- PATCH  /sessions/{session_id}           Rename a conversation session
- DELETE /sessions/{session_id}           Delete a conversation session
- POST   /research/summarize              Summarize one or more documents
- POST   /research/compare                Compare multiple documents side by side
- POST   /research/report                 Generate a structured research report
- POST   /evaluate/retrieval              Benchmark Semantic vs BM25 vs Hybrid vs Rerank

Interactive Swagger UI is available at `/docs` when the server is running.
"""

from __future__ import annotations

from functools import lru_cache
from typing import List

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app import __version__
from app.config import get_settings
from app.rag.llm import LLMConfigurationError
from app.rag.pipeline import DocLumiPipeline
from app.schemas import (
    ChatMessage,
    ChatSession,
    CompareRequest,
    DocumentRecord,
    EvalRequest,
    HealthResponse,
    IngestionResult,
    QueryRequest,
    QueryResponse,
    ReportRequest,
    ResearchOutput,
    RetrievalMetrics,
    SummaryRequest,
)


class UrlIngestRequest(BaseModel):
    url: str = Field(..., min_length=8, max_length=2000)


class SessionCreateRequest(BaseModel):
    title: str = Field(default="New Research Chat", max_length=80)


class SessionRenameRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=80)


@lru_cache(maxsize=1)
def get_pipeline() -> DocLumiPipeline:
    """Singleton pipeline dependency (easily overridden in pytest)."""
    return DocLumiPipeline(settings=get_settings())


def create_app() -> FastAPI:
    """Application factory so tests and runners share identical setup."""
    settings = get_settings()

    api = FastAPI(
        title="doclumi API",
        description="Advanced RAG backend powering doclumi — AI Research and Knowledge Assistant.",
        version=__version__,
    )

    api.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ------------------------------------------------------------------
    # Health
    # ------------------------------------------------------------------

    @api.get("/health", response_model=HealthResponse, tags=["System"])
    def health(pipeline: DocLumiPipeline = Depends(get_pipeline)):
        return pipeline.health()

    # ------------------------------------------------------------------
    # Documents & Ingestion
    # ------------------------------------------------------------------

    @api.post(
        "/documents/upload",
        response_model=List[IngestionResult],
        tags=["Documents"],
    )
    async def upload_documents(
        files: List[UploadFile] = File(...),
        pipeline: DocLumiPipeline = Depends(get_pipeline),
    ):
        results: List[IngestionResult] = []
        for upload in files:
            content = await upload.read()
            filename = upload.filename or "uploaded_file"
            results.append(pipeline.ingest_file(content, filename))
        return results

    @api.post(
        "/documents/url",
        response_model=IngestionResult,
        tags=["Documents"],
    )
    def ingest_url(
        payload: UrlIngestRequest,
        pipeline: DocLumiPipeline = Depends(get_pipeline),
    ):
        result = pipeline.ingest_url(payload.url)
        if not result.success:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=result.message)
        return result

    @api.get(
        "/documents",
        response_model=List[DocumentRecord],
        tags=["Documents"],
    )
    def list_documents(pipeline: DocLumiPipeline = Depends(get_pipeline)):
        return pipeline.list_documents()

    @api.delete("/documents/{doc_id}", tags=["Documents"])
    def delete_document(
        doc_id: str,
        pipeline: DocLumiPipeline = Depends(get_pipeline),
    ):
        deleted = pipeline.delete_document(doc_id)
        if not deleted:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document '{doc_id}' not found.",
            )
        return {"deleted": True, "doc_id": doc_id}

    # ------------------------------------------------------------------
    # Conversational RAG Q&A
    # ------------------------------------------------------------------

    @api.post("/chat/query", response_model=QueryResponse, tags=["Chat & RAG"])
    def query_rag(
        payload: QueryRequest,
        pipeline: DocLumiPipeline = Depends(get_pipeline),
    ):
        try:
            return pipeline.ask(payload)
        except LLMConfigurationError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Query execution failed: {exc}",
            ) from exc

    # ------------------------------------------------------------------
    # Chat History Sessions
    # ------------------------------------------------------------------

    @api.get("/sessions", response_model=List[ChatSession], tags=["Chat History"])
    def list_sessions(pipeline: DocLumiPipeline = Depends(get_pipeline)):
        return pipeline.list_sessions()

    @api.post(
        "/sessions",
        response_model=ChatSession,
        status_code=status.HTTP_201_CREATED,
        tags=["Chat History"],
    )
    def create_session(
        payload: SessionCreateRequest,
        pipeline: DocLumiPipeline = Depends(get_pipeline),
    ):
        return pipeline.create_session(title=payload.title)

    @api.get(
        "/sessions/{session_id}/messages",
        response_model=List[ChatMessage],
        tags=["Chat History"],
    )
    def get_session_messages(
        session_id: str,
        pipeline: DocLumiPipeline = Depends(get_pipeline),
    ):
        return pipeline.get_session_messages(session_id)

    @api.patch("/sessions/{session_id}", tags=["Chat History"])
    def rename_session(
        session_id: str,
        payload: SessionRenameRequest,
        pipeline: DocLumiPipeline = Depends(get_pipeline),
    ):
        ok = pipeline.rename_session(session_id, payload.title)
        if not ok:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Session '{session_id}' not found.",
            )
        return {"renamed": True, "session_id": session_id, "title": payload.title}

    @api.delete("/sessions/{session_id}", tags=["Chat History"])
    def delete_session(
        session_id: str,
        pipeline: DocLumiPipeline = Depends(get_pipeline),
    ):
        ok = pipeline.delete_session(session_id)
        if not ok:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Session '{session_id}' not found.",
            )
        return {"deleted": True, "session_id": session_id}

    # ------------------------------------------------------------------
    # Research Intelligence (Summarize, Compare, Report)
    # ------------------------------------------------------------------

    @api.post("/research/summarize", response_model=ResearchOutput, tags=["Research Tools"])
    def summarize(
        payload: SummaryRequest,
        pipeline: DocLumiPipeline = Depends(get_pipeline),
    ):
        try:
            return pipeline.summarize(doc_ids=payload.doc_ids, style=payload.style)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except LLMConfigurationError as exc:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc

    @api.post("/research/compare", response_model=ResearchOutput, tags=["Research Tools"])
    def compare(
        payload: CompareRequest,
        pipeline: DocLumiPipeline = Depends(get_pipeline),
    ):
        try:
            return pipeline.compare(doc_ids=payload.doc_ids, focus=payload.focus)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except LLMConfigurationError as exc:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc

    @api.post("/research/report", response_model=ResearchOutput, tags=["Research Tools"])
    def generate_report(
        payload: ReportRequest,
        pipeline: DocLumiPipeline = Depends(get_pipeline),
    ):
        try:
            return pipeline.generate_report(
                topic=payload.topic,
                doc_ids=payload.doc_ids,
                top_k=payload.top_k,
                include_citations=payload.include_citations,
            )
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except LLMConfigurationError as exc:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc

    # ------------------------------------------------------------------
    # Retrieval Evaluation
    # ------------------------------------------------------------------

    @api.post(
        "/evaluate/retrieval",
        response_model=List[RetrievalMetrics],
        tags=["Evaluation"],
    )
    def evaluate_retrieval(
        payload: EvalRequest,
        pipeline: DocLumiPipeline = Depends(get_pipeline),
    ):
        return pipeline.evaluate_retrieval(
            samples=payload.samples,
            top_k=payload.top_k,
            modes=payload.modes,
        )

    return api


app = create_app()
