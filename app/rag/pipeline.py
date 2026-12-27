"""
Main RAG orchestration pipeline for doclumi.

`DocLumiPipeline` connects every subsystem behind a single clean API that
both FastAPI routes and the Streamlit UI call:
- Phase 1: Document/URL ingestion -> chunking -> Hugging Face embeddings -> ChromaDB
- Phase 2: Semantic / BM25 / Hybrid (RRF) / Cross-Encoder reranked retrieval
- Phase 3: Conversational memory -> citation-enforced Gemini QA -> verification
- Phase 4: Summarization, comparison & structured research report generation
- Phase 5: SQLite persistence & retrieval evaluation benchmarking
"""

from __future__ import annotations

import logging
import time
import uuid
from typing import Dict, List, Optional

from app.config import Settings, get_settings
from app.rag.chunking import split_documents
from app.rag.embeddings import create_embedding_model
from app.rag.evaluation import compare_retrieval_modes
from app.rag.llm import GeminiClient, LLMConfigurationError
from app.rag.loaders import DocumentLoadError, load_uploaded_file, load_url
from app.rag.memory import contextualize_question, format_chat_history
from app.rag.prompts import RAG_QA_SYSTEM_PROMPT, RAG_QA_USER_PROMPT
from app.rag.research import (
    compare_documents,
    format_citations_context,
    generate_research_report,
    summarize_documents,
)
from app.rag.retriever import HybridRerankRetriever
from app.rag.vectorstore import create_vector_store
from app.rag.verifier import verify_answer as run_verifier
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
    SourceType,
)
from app.storage import LocalStorage

logger = logging.getLogger(__name__)


class DocLumiPipeline:
    """Facade managing the complete doclumi Advanced RAG lifecycle."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        storage: Optional[LocalStorage] = None,
        vector_store=None,
        retriever: Optional[HybridRerankRetriever] = None,
        llm_client=None,
    ) -> None:
        self.settings = settings or get_settings()
        self.settings.ensure_directories()

        self.storage = storage or LocalStorage(self.settings.sqlite_path)
        self._vector_store = vector_store
        self._retriever = retriever
        self._active_embedding_label = self.settings.embedding_model
        self.llm = llm_client or GeminiClient(
            api_key=self.settings.active_gemini_api_key,
            model=self.settings.gemini_model,
            temperature=self.settings.gemini_temperature,
            max_output_tokens=self.settings.gemini_max_output_tokens,
        )

    @property
    def vector_store(self):
        """Lazily initialize embeddings + vector store (ChromaDB or SQLite fallback)."""
        if self._vector_store is None:
            embeddings, embed_label = create_embedding_model(
                model_name=self.settings.embedding_model,
                gemini_api_key=self.settings.active_gemini_api_key,
            )
            self._active_embedding_label = embed_label
            self._vector_store = create_vector_store(
                persist_dir=self.settings.chroma_path,
                collection_name=self.settings.chroma_collection,
                embedding_function=embeddings,
            )
        return self._vector_store

    @property
    def retriever(self) -> HybridRerankRetriever:
        """Lazily initialize the Hybrid + Rerank retriever."""
        if self._retriever is None:
            self._retriever = HybridRerankRetriever(
                vector_store=self.vector_store,
                vector_weight=self.settings.vector_weight,
                bm25_weight=self.settings.bm25_weight,
                hybrid_fetch_k=self.settings.hybrid_fetch_k,
                reranker_model=self.settings.reranker_model,
                enable_cross_encoder=self.settings.enable_cross_encoder,
            )
        return self._retriever

    # ------------------------------------------------------------------
    # Health & Status
    # ------------------------------------------------------------------

    def health(self) -> HealthResponse:
        docs = self.storage.list_documents()
        total_chunks = sum(d.chunk_count for d in docs)
        return HealthResponse(
            status="ok",
            gemini_configured=self.llm.is_configured,
            gemini_model=self.settings.gemini_model,
            embedding_model=self._active_embedding_label,
            reranker_enabled=self.settings.enable_cross_encoder,
            document_count=len(docs),
            chunk_count=total_chunks,
        )

    # ------------------------------------------------------------------
    # Phase 1: Document & URL Ingestion
    # ------------------------------------------------------------------

    def ingest_file(self, file_bytes: bytes, filename: str) -> IngestionResult:
        """Extract, chunk, embed, and index an uploaded PDF, TXT, or MD file."""
        try:
            docs, source_type, page_count, content_hash = load_uploaded_file(file_bytes, filename)
        except DocumentLoadError as exc:
            return IngestionResult(success=False, message=str(exc))

        existing = self.storage.get_document_by_hash(content_hash)
        if existing:
            return IngestionResult(
                success=True,
                duplicate=True,
                message=f"'{filename}' is already indexed as '{existing.source_name}'.",
                document=existing,
            )

        doc_id = uuid.uuid4().hex[:12]
        chunks = split_documents(
            documents=docs,
            doc_id=doc_id,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        if not chunks:
            return IngestionResult(
                success=False,
                message=f"No usable text chunks could be created from '{filename}'.",
            )

        try:
            self.vector_store.add_chunks(chunks)
            self.retriever.invalidate_bm25()
        except Exception as exc:
            logger.exception("Failed to index chunks for '%s'", filename)
            return IngestionResult(
                success=False,
                message=f"Vector indexing failed for '{filename}': {exc}",
            )

        total_chars = sum(len(d.page_content) for d in docs)
        record = DocumentRecord(
            doc_id=doc_id,
            source_name=filename,
            source_type=source_type,
            origin=filename,
            page_count=page_count,
            chunk_count=len(chunks),
            char_count=total_chars,
            content_hash=content_hash,
        )
        self.storage.add_document(record)
        return IngestionResult(
            success=True,
            message=f"Indexed '{filename}' ({page_count} page(s), {len(chunks)} chunks).",
            document=record,
        )

    def ingest_url(self, url: str) -> IngestionResult:
        """Fetch, extract, chunk, embed, and index a website URL or PDF link."""
        try:
            docs, title, page_count, content_hash = load_url(url)
        except DocumentLoadError as exc:
            return IngestionResult(success=False, message=str(exc))

        existing = self.storage.get_document_by_hash(content_hash)
        if existing:
            return IngestionResult(
                success=True,
                duplicate=True,
                message=f"Content from '{url}' is already indexed as '{existing.source_name}'.",
                document=existing,
            )

        doc_id = uuid.uuid4().hex[:12]
        chunks = split_documents(
            documents=docs,
            doc_id=doc_id,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        if not chunks:
            return IngestionResult(
                success=False,
                message=f"No usable text chunks could be extracted from '{url}'.",
            )

        try:
            self.vector_store.add_chunks(chunks)
            self.retriever.invalidate_bm25()
        except Exception as exc:
            logger.exception("Failed to index URL '%s'", url)
            return IngestionResult(
                success=False,
                message=f"Vector indexing failed for '{url}': {exc}",
            )

        source_type = (
            SourceType.PDF if url.lower().endswith(".pdf") else SourceType.URL
        )
        total_chars = sum(len(d.page_content) for d in docs)
        record = DocumentRecord(
            doc_id=doc_id,
            source_name=title,
            source_type=source_type,
            origin=url.strip(),
            page_count=page_count,
            chunk_count=len(chunks),
            char_count=total_chars,
            content_hash=content_hash,
        )
        self.storage.add_document(record)
        return IngestionResult(
            success=True,
            message=f"Indexed '{title}' ({len(chunks)} chunks).",
            document=record,
        )

    def list_documents(self) -> List[DocumentRecord]:
        return self.storage.list_documents()

    def delete_document(self, doc_id: str) -> bool:
        """Delete a document from both ChromaDB and SQLite and refresh BM25."""
        record = self.storage.get_document_by_id(doc_id)
        if not record:
            return False
        try:
            self.vector_store.delete_document(doc_id)
            self.retriever.invalidate_bm25()
        except Exception as exc:
            logger.warning("Error deleting vectors for %s: %s", doc_id, exc)
        return self.storage.delete_document(doc_id)

    # ------------------------------------------------------------------
    # Phase 2 & 3: Conversational RAG Query + Verification
    # ------------------------------------------------------------------

    def ask(self, request: QueryRequest) -> QueryResponse:
        """Execute full Advanced RAG flow: rewrite -> retrieve -> generate -> verify."""
        start = time.perf_counter()

        session = self.storage.ensure_session(request.session_id)
        history_msgs = (
            self.storage.get_messages(session.session_id, limit=6)
            if request.use_memory
            else []
        )

        # Save user message immediately so conversation history stays accurate
        self.storage.add_message(
            ChatMessage(
                session_id=session.session_id,
                role="user",
                content=request.question.strip(),
            )
        )

        # Step 1: Contextualize follow-up questions with conversational memory
        standalone_q = (
            contextualize_question(request.question, history_msgs, self.llm)
            if request.use_memory and history_msgs
            else request.question.strip()
        )

        # Step 2: Retrieve relevant chunks using selected strategy
        retrieved = self.retriever.retrieve(
            query=standalone_q,
            top_k=request.top_k,
            mode=request.retrieval_mode,
            doc_ids=request.doc_ids,
        )
        citations = [chunk.to_citation(i) for i, chunk in enumerate(retrieved, start=1)]

        if not citations:
            answer = (
                "I couldn't find any indexed documents matching your question yet. "
                "Please upload PDFs, text files, or add a website URL in the sidebar first."
            )
            verification = run_verifier(
                question=standalone_q,
                answer=answer,
                citations=[],
                context_text="",
                llm_client=None,
                use_llm_judge=False,
            )
            latency_ms = (time.perf_counter() - start) * 1000.0
            self.storage.add_message(
                ChatMessage(
                    session_id=session.session_id,
                    role="assistant",
                    content=answer,
                    citations=[],
                    verification=verification,
                    metadata={"retrieval_mode": request.retrieval_mode.value},
                )
            )
            return QueryResponse(
                session_id=session.session_id,
                question=request.question.strip(),
                standalone_question=standalone_q,
                answer=answer,
                citations=[],
                verification=verification,
                retrieval_mode=request.retrieval_mode,
                latency_ms=round(latency_ms, 2),
                model_used=self.settings.gemini_model,
            )

        # Step 3: Build citation-tagged context and call Gemini
        context_text = format_citations_context(citations, max_chars_total=14000)
        history_text = format_chat_history(history_msgs, max_turns=6) if request.use_memory else "None"

        prompt = RAG_QA_USER_PROMPT.format(
            context=context_text,
            history=history_text,
            question=request.question.strip(),
        )
        try:
            answer = self.llm.generate(prompt=prompt, system_prompt=RAG_QA_SYSTEM_PROMPT)
        except LLMConfigurationError as exc:
            raise exc

        # Step 4: Hallucination reduction & context verification
        if request.verify_answer:
            verification = run_verifier(
                question=standalone_q,
                answer=answer,
                citations=citations,
                context_text=context_text,
                llm_client=self.llm,
                use_llm_judge=self.settings.enable_llm_verification,
            )
        else:
            verification = run_verifier(
                question=standalone_q,
                answer=answer,
                citations=citations,
                context_text=context_text,
                llm_client=None,
                use_llm_judge=False,
            )

        latency_ms = (time.perf_counter() - start) * 1000.0
        self.storage.add_message(
            ChatMessage(
                session_id=session.session_id,
                role="assistant",
                content=answer,
                citations=citations,
                verification=verification,
                metadata={
                    "retrieval_mode": request.retrieval_mode.value,
                    "standalone_question": standalone_q,
                    "latency_ms": round(latency_ms, 2),
                    "model_used": self.settings.gemini_model,
                },
            )
        )

        return QueryResponse(
            session_id=session.session_id,
            question=request.question.strip(),
            standalone_question=standalone_q,
            answer=answer,
            citations=citations,
            verification=verification,
            retrieval_mode=request.retrieval_mode,
            latency_ms=round(latency_ms, 2),
            model_used=self.settings.gemini_model,
        )

    # ------------------------------------------------------------------
    # Phase 4: Summarization, Comparison & Report Generation
    # ------------------------------------------------------------------

    def _collect_chunks_by_doc(self, doc_ids: Optional[List[str]] = None) -> Dict[str, list]:
        records = self.storage.list_documents()
        if doc_ids:
            id_set = set(doc_ids)
            records = [r for r in records if r.doc_id in id_set]

        chunks_by_name: Dict[str, list] = {}
        for rec in records:
            chunks = self.vector_store.get_all_chunks(doc_ids=[rec.doc_id])
            if chunks:
                chunks_by_name[rec.source_name] = chunks
        return chunks_by_name

    def summarize(self, doc_ids: List[str], style: str = "structured") -> ResearchOutput:
        chunks_by_name = self._collect_chunks_by_doc(doc_ids or None)
        output = summarize_documents(chunks_by_name, self.llm, style=style)
        # Cache summary when summarizing a single document
        if len(doc_ids) == 1:
            self.storage.update_document_summary(doc_ids[0], output.content)
        return output

    def compare(self, doc_ids: List[str], focus: str) -> ResearchOutput:
        chunks_by_name = self._collect_chunks_by_doc(doc_ids)
        return compare_documents(chunks_by_name, self.llm, focus=focus)

    def generate_report(
        self,
        topic: str,
        doc_ids: Optional[List[str]] = None,
        top_k: int = 10,
        include_citations: bool = True,
    ) -> ResearchOutput:
        retrieved = self.retriever.retrieve(
            query=topic,
            top_k=top_k,
            mode=RetrievalMode.HYBRID_RERANK,
            doc_ids=doc_ids,
        )
        return generate_research_report(
            topic=topic,
            retrieved_chunks=retrieved,
            llm_client=self.llm,
            include_citations=include_citations,
        )

    # ------------------------------------------------------------------
    # Phase 5: Evaluation & Chat History Helpers
    # ------------------------------------------------------------------

    def evaluate_retrieval(
        self,
        samples: List[EvalSample],
        top_k: int = 5,
        modes: Optional[List[RetrievalMode]] = None,
    ) -> List[RetrievalMetrics]:
        eval_modes = modes or [
            RetrievalMode.SEMANTIC,
            RetrievalMode.BM25,
            RetrievalMode.HYBRID,
            RetrievalMode.HYBRID_RERANK,
        ]
        return compare_retrieval_modes(
            retriever=self.retriever,
            samples=samples,
            modes=eval_modes,
            top_k=top_k,
        )

    def list_sessions(self) -> List[ChatSession]:
        return self.storage.list_sessions()

    def create_session(self, title: str = "New Research Chat") -> ChatSession:
        return self.storage.create_session(title=title)

    def get_session_messages(self, session_id: str) -> List[ChatMessage]:
        return self.storage.get_messages(session_id)

    def rename_session(self, session_id: str, title: str) -> bool:
        return self.storage.rename_session(session_id, title)

    def delete_session(self, session_id: str) -> bool:
        return self.storage.delete_session(session_id)
