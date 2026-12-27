"""
Document chunking module (Phase 1: Splitting & Metadata Enrichment).

Uses LangChain's `RecursiveCharacterTextSplitter` so chunks respect natural
boundaries (paragraphs -> lines -> sentences -> words) instead of cutting
sentences awkwardly in the middle.
"""

from __future__ import annotations

from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_documents(
    documents: List[Document],
    doc_id: str,
    chunk_size: int = 900,
    chunk_overlap: int = 180,
) -> List[Document]:
    """
    Split extracted documents into overlapping chunks with unique metadata.

    Each chunk receives:
    - `doc_id`: Links the chunk back to SQLite and enables clean deletion.
    - `chunk_id`: Stable unique identifier (`{doc_id}_chunk_{index}`).
    - `chunk_index`: Zero-based ordering inside the document.
    - `source_name`, `source_type`, `origin`, `page`: Preserved for citations.
    """
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""],
        length_function=len,
        is_separator_regex=False,
    )

    chunks = splitter.split_documents(documents)
    enriched: List[Document] = []

    for idx, chunk in enumerate(chunks):
        text = chunk.page_content.strip()
        if not text:
            continue
        metadata = dict(chunk.metadata)
        metadata["doc_id"] = doc_id
        metadata["chunk_index"] = idx
        metadata["chunk_id"] = f"{doc_id}_chunk_{idx}"
        enriched.append(Document(page_content=text, metadata=metadata))

    return enriched
