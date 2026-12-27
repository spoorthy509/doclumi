"""
Research intelligence features (Phase 4).

Provides higher-level knowledge synthesis workflows on top of the indexed
vector store:
1. Single or multi-document summarization (`brief`, `structured`, `executive`)
2. Side-by-side comparative analysis across multiple documents
3. Automatic structured research report generation with inline citations
"""

from __future__ import annotations

from typing import Callable, List, Optional

from langchain_core.documents import Document

from app.rag.prompts import COMPARE_PROMPT, REPORT_PROMPT, SUMMARY_PROMPT
from app.rag.retriever import RetrievedChunk
from app.schemas import ResearchOutput, SourceCitation


def format_citations_context(citations: List[SourceCitation], max_chars_total: int = 14000) -> str:
    """Format retrieved chunks as numbered `[Source N]` blocks for LLM prompts."""
    blocks: List[str] = []
    running_len = 0

    for c in citations:
        page_label = f", p. {c.page}" if c.page else ""
        header = f"[Source {c.index}] ({c.source_name}{page_label})"
        block = f"{header}\n{c.excerpt.strip()}"
        if running_len + len(block) > max_chars_total and blocks:
            break
        blocks.append(block)
        running_len += len(block)

    return "\n\n---\n\n".join(blocks)


def sample_representative_chunks(chunks: List[Document], max_chunks: int = 10) -> List[Document]:
    """
    Evenly sample chunks across a document so summaries cover beginning,
    middle, and conclusion instead of only the first few pages.
    """
    if len(chunks) <= max_chunks:
        return chunks

    sorted_chunks = sorted(chunks, key=lambda d: int(d.metadata.get("chunk_index", 0)))
    if max_chunks <= 1:
        return [sorted_chunks[0]]

    indices = [
        round(i * (len(sorted_chunks) - 1) / (max_chunks - 1))
        for i in range(max_chunks)
    ]
    seen = set()
    sampled: List[Document] = []
    for idx in indices:
        if idx not in seen:
            seen.add(idx)
            sampled.append(sorted_chunks[idx])
    return sampled


def summarize_documents(
    doc_chunks_by_name: dict[str, List[Document]],
    llm_client,
    style: str = "structured",
    max_chunks_per_doc: int = 8,
) -> ResearchOutput:
    """Generate a structured summary covering one or more documents."""
    if not doc_chunks_by_name:
        raise ValueError("No document content available to summarize.")

    valid_style = style if style in ("brief", "structured", "executive") else "structured"
    citations: List[SourceCitation] = []
    source_names = list(doc_chunks_by_name.keys())
    next_index = 1

    per_doc_cap = max(3, max_chunks_per_doc // max(1, len(source_names) // 2 or 1))
    for _, docs in doc_chunks_by_name.items():
        for doc in sample_representative_chunks(docs, max_chunks=per_doc_cap):
            rc = RetrievedChunk(
                document=doc,
                chunk_id=str(doc.metadata.get("chunk_id", f"sum_{next_index}")),
                score=1.0,
            )
            citations.append(rc.to_citation(next_index))
            next_index += 1

    context_text = format_citations_context(citations, max_chars_total=15000)
    prompt = SUMMARY_PROMPT.format(
        style=valid_style,
        sources=", ".join(source_names),
        context=context_text,
    )
    content = llm_client.generate(prompt=prompt, temperature=0.2)
    title = (
        f"Summary: {source_names[0]}"
        if len(source_names) == 1
        else f"Multi-Document Summary ({len(source_names)} sources)"
    )
    return ResearchOutput(
        task="summary",
        title=title,
        content=content,
        sources_used=source_names,
        citations=citations,
    )


def compare_documents(
    doc_chunks_by_name: dict[str, List[Document]],
    llm_client,
    focus: str = "key themes, methodology, findings, and contradictions",
) -> ResearchOutput:
    """Compare two or more documents side by side with inline citations."""
    if len(doc_chunks_by_name) < 2:
        raise ValueError("Please select at least 2 documents to compare.")

    source_names = list(doc_chunks_by_name.keys())
    per_doc_chunks = max(3, min(6, 16 // len(source_names)))
    citations: List[SourceCitation] = []
    next_index = 1

    for _, docs in doc_chunks_by_name.items():
        for doc in sample_representative_chunks(docs, max_chunks=per_doc_chunks):
            rc = RetrievedChunk(
                document=doc,
                chunk_id=str(doc.metadata.get("chunk_id", f"cmp_{next_index}")),
                score=1.0,
            )
            citations.append(rc.to_citation(next_index))
            next_index += 1

    context_text = format_citations_context(citations, max_chars_total=16000)
    prompt = COMPARE_PROMPT.format(
        focus=focus.strip() or "key themes, methodology, findings, and contradictions",
        sources=", ".join(source_names),
        context=context_text,
    )
    content = llm_client.generate(prompt=prompt, temperature=0.2)
    return ResearchOutput(
        task="comparison",
        title=f"Comparison: {' vs '.join(source_names[:3])}"
        + (f" (+{len(source_names) - 3} more)" if len(source_names) > 3 else ""),
        content=content,
        sources_used=source_names,
        citations=citations,
    )


def generate_research_report(
    topic: str,
    retrieved_chunks: List[RetrievedChunk],
    llm_client,
    include_citations: bool = True,
) -> ResearchOutput:
    """Synthesize a structured Markdown research report from retrieved evidence."""
    if not retrieved_chunks:
        raise ValueError("No relevant chunks found to build a research report.")

    citations = [chunk.to_citation(i) for i, chunk in enumerate(retrieved_chunks, start=1)]
    sources_used = list(dict.fromkeys(c.source_name for c in citations))
    context_text = format_citations_context(citations, max_chars_total=18000)

    citation_instruction = (
        "Cite inline using [Source N] tags immediately after factual claims and list sources in section 7."
        if include_citations
        else "Keep facts strictly grounded in the excerpts and summarize sources in section 7."
    )
    prompt = REPORT_PROMPT.format(
        topic=topic.strip(),
        citation_instruction=citation_instruction,
        context=context_text,
    )
    content = llm_client.generate(prompt=prompt, temperature=0.25, system_prompt=None)
    return ResearchOutput(
        task="report",
        title=topic.strip(),
        content=content,
        sources_used=sources_used,
        citations=citations,
    )
