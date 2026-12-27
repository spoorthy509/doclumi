"""
Unified backend adapter for the Streamlit UI.

Supports two execution modes seamlessly:
1. **Direct mode** (default, `USE_API_BACKEND=false`): Calls `DocLumiPipeline`
   in-process so the entire app launches with a single `streamlit run` command.
2. **FastAPI mode** (`USE_API_BACKEND=true`): Sends HTTP requests to the
   decoupled FastAPI backend (`uvicorn app.api.main:app`).
"""

from __future__ import annotations

from typing import List, Optional

import httpx

from app.config import Settings
from app.rag.pipeline import DocLumiPipeline
from app.schemas import (
    ChatMessage,
    ChatSession,
    DocumentRecord,
    EvalSample,
    HealthResponse,
    IngestionResult,
    QueryRequest,
    QueryResponse,
    ResearchOutput,
    RetrievalMetrics,
    RetrievalMode,
)


class DocLumiClient:
    """Facade providing identical methods in Direct and FastAPI modes."""

    def __init__(self, settings: Settings, direct_pipeline: Optional[DocLumiPipeline] = None) -> None:
        self.settings = settings
        self.use_api = settings.use_api_backend
        self.base_url = settings.api_base_url.rstrip("/")
        self._pipeline = direct_pipeline

    def _get_pipeline(self) -> DocLumiPipeline:
        if self._pipeline is None:
            self._pipeline = DocLumiPipeline(settings=self.settings)
        return self._pipeline

    def health(self) -> HealthResponse:
        if self.use_api:
            r = httpx.get(f"{self.base_url}/health", timeout=15)
            r.raise_for_status()
            return HealthResponse(**r.json())
        return self._get_pipeline().health()

    def ingest_file(self, file_bytes: bytes, filename: str) -> IngestionResult:
        if self.use_api:
            r = httpx.post(
                f"{self.base_url}/documents/upload",
                files=[("files", (filename, file_bytes))],
                timeout=120,
            )
            r.raise_for_status()
            data = r.json()
            return IngestionResult(**data[0])
        return self._get_pipeline().ingest_file(file_bytes, filename)

    def ingest_url(self, url: str) -> IngestionResult:
        if self.use_api:
            r = httpx.post(
                f"{self.base_url}/documents/url",
                json={"url": url},
                timeout=60,
            )
            if r.status_code >= 400:
                detail = r.json().get("detail", r.text)
                return IngestionResult(success=False, message=detail)
            return IngestionResult(**r.json())
        return self._get_pipeline().ingest_url(url)

    def list_documents(self) -> List[DocumentRecord]:
        if self.use_api:
            r = httpx.get(f"{self.base_url}/documents", timeout=20)
            r.raise_for_status()
            return [DocumentRecord(**item) for item in r.json()]
        return self._get_pipeline().list_documents()

    def delete_document(self, doc_id: str) -> bool:
        if self.use_api:
            r = httpx.delete(f"{self.base_url}/documents/{doc_id}", timeout=20)
            return r.status_code == 200
        return self._get_pipeline().delete_document(doc_id)

    def ask(self, request: QueryRequest) -> QueryResponse:
        if self.use_api:
            r = httpx.post(
                f"{self.base_url}/chat/query",
                json=request.model_dump(mode="json"),
                timeout=120,
            )
            if r.status_code >= 400:
                raise RuntimeError(r.json().get("detail", r.text))
            return QueryResponse(**r.json())
        return self._get_pipeline().ask(request)

    def list_sessions(self) -> List[ChatSession]:
        if self.use_api:
            r = httpx.get(f"{self.base_url}/sessions", timeout=20)
            r.raise_for_status()
            return [ChatSession(**item) for item in r.json()]
        return self._get_pipeline().list_sessions()

    def create_session(self, title: str = "New Research Chat") -> ChatSession:
        if self.use_api:
            r = httpx.post(
                f"{self.base_url}/sessions",
                json={"title": title},
                timeout=20,
            )
            r.raise_for_status()
            return ChatSession(**r.json())
        return self._get_pipeline().create_session(title=title)

    def get_session_messages(self, session_id: str) -> List[ChatMessage]:
        if self.use_api:
            r = httpx.get(f"{self.base_url}/sessions/{session_id}/messages", timeout=20)
            r.raise_for_status()
            return [ChatMessage(**item) for item in r.json()]
        return self._get_pipeline().get_session_messages(session_id)

    def delete_session(self, session_id: str) -> bool:
        if self.use_api:
            r = httpx.delete(f"{self.base_url}/sessions/{session_id}", timeout=20)
            return r.status_code == 200
        return self._get_pipeline().delete_session(session_id)

    def summarize(self, doc_ids: List[str], style: str) -> ResearchOutput:
        if self.use_api:
            r = httpx.post(
                f"{self.base_url}/research/summarize",
                json={"doc_ids": doc_ids, "style": style},
                timeout=120,
            )
            if r.status_code >= 400:
                raise RuntimeError(r.json().get("detail", r.text))
            return ResearchOutput(**r.json())
        return self._get_pipeline().summarize(doc_ids=doc_ids, style=style)

    def compare(self, doc_ids: List[str], focus: str) -> ResearchOutput:
        if self.use_api:
            r = httpx.post(
                f"{self.base_url}/research/compare",
                json={"doc_ids": doc_ids, "focus": focus},
                timeout=120,
            )
            if r.status_code >= 400:
                raise RuntimeError(r.json().get("detail", r.text))
            return ResearchOutput(**r.json())
        return self._get_pipeline().compare(doc_ids=doc_ids, focus=focus)

    def generate_report(
        self,
        topic: str,
        doc_ids: Optional[List[str]],
        top_k: int,
        include_citations: bool,
    ) -> ResearchOutput:
        if self.use_api:
            r = httpx.post(
                f"{self.base_url}/research/report",
                json={
                    "topic": topic,
                    "doc_ids": doc_ids,
                    "top_k": top_k,
                    "include_citations": include_citations,
                },
                timeout=120,
            )
            if r.status_code >= 400:
                raise RuntimeError(r.json().get("detail", r.text))
            return ResearchOutput(**r.json())
        return self._get_pipeline().generate_report(
            topic=topic,
            doc_ids=doc_ids,
            top_k=top_k,
            include_citations=include_citations,
        )

    def evaluate_retrieval(
        self,
        samples: List[EvalSample],
        top_k: int,
        modes: List[RetrievalMode],
    ) -> List[RetrievalMetrics]:
        if self.use_api:
            r = httpx.post(
                f"{self.base_url}/evaluate/retrieval",
                json={
                    "samples": [s.model_dump() for s in samples],
                    "top_k": top_k,
                    "modes": [m.value for m in modes],
                },
                timeout=180,
            )
            if r.status_code >= 400:
                raise RuntimeError(r.json().get("detail", r.text))
            return [RetrievalMetrics(**m) for m in r.json()]
        return self._get_pipeline().evaluate_retrieval(
            samples=samples, top_k=top_k, modes=modes
        )
