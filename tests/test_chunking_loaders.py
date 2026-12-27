"""Tests for document extraction, URL parsing, and chunking."""

from __future__ import annotations

import pytest
from langchain_core.documents import Document

from app.rag.chunking import split_documents
from app.rag.loaders import (
    DocumentLoadError,
    clean_extracted_text,
    compute_content_hash,
    extract_html_text,
    load_uploaded_file,
    validate_url,
)
from app.schemas import SourceType


def test_clean_extracted_text_normalizes_whitespace():
    raw = "Hello   world\x00\r\n\r\n\r\n\r\nNext\t\tparagraph."
    assert clean_extracted_text(raw) == "Hello world\n\nNext paragraph."


def test_validate_url_accepts_http_and_https():
    assert validate_url("  https://example.com/paper  ") == "https://example.com/paper"
    assert validate_url("http://arxiv.org/abs/2005.11401") == "http://arxiv.org/abs/2005.11401"


@pytest.mark.parametrize("bad_url", ["ftp://example.com", "not-a-url", "javascript:alert(1)", ""])
def test_validate_url_rejects_invalid_schemes(bad_url):
    with pytest.raises(DocumentLoadError):
        validate_url(bad_url)


def test_extract_html_text_strips_boilerplate():
    html = """
    <html>
      <head><title>RAG Research Paper</title><script>var x=1;</script></head>
      <body>
        <nav>Home | About</nav>
        <article>
          <h1>Retrieval Augmented Generation</h1>
          <p>RAG improves factual grounding by retrieving external evidence.</p>
        </article>
        <footer>Copyright 2026</footer>
      </body>
    </html>
    """
    title, body = extract_html_text(html, "https://example.com/rag")
    assert title == "RAG Research Paper"
    assert "Retrieval Augmented Generation" in body
    assert "factual grounding" in body
    assert "Home | About" not in body
    assert "Copyright 2026" not in body
    assert "var x=1" not in body


def test_load_uploaded_markdown_file():
    payload = b"# Notes\n\nTransformers use self-attention to model long-range dependencies."
    docs, source_type, page_count, digest = load_uploaded_file(payload, "notes.md")
    assert source_type == SourceType.MARKDOWN
    assert page_count == 1
    assert len(docs) == 1
    assert docs[0].metadata["source_name"] == "notes.md"
    assert digest == compute_content_hash(payload)


def test_load_uploaded_rejects_unsupported_extension():
    with pytest.raises(DocumentLoadError, match="Unsupported file type"):
        load_uploaded_file(b"data", "image.png")


def test_load_uploaded_rejects_empty_file():
    with pytest.raises(DocumentLoadError, match="empty"):
        load_uploaded_file(b"", "empty.txt")


def test_split_documents_enriches_metadata_and_ids():
    long_text = " ".join(f"Sentence number {i} discusses RAG retrieval." for i in range(120))
    source_doc = Document(
        page_content=long_text,
        metadata={"source_name": "rag.pdf", "source_type": "pdf", "page": 3},
    )
    chunks = split_documents([source_doc], doc_id="doc123", chunk_size=300, chunk_overlap=60)
    assert len(chunks) > 2
    assert chunks[0].metadata["doc_id"] == "doc123"
    assert chunks[0].metadata["chunk_id"] == "doc123_chunk_0"
    assert chunks[0].metadata["page"] == 3
    assert chunks[1].metadata["chunk_id"] == "doc123_chunk_1"


def test_split_documents_validates_overlap():
    doc = Document(page_content="Hello world", metadata={"source_name": "a.txt"})
    with pytest.raises(ValueError, match="chunk_overlap"):
        split_documents([doc], doc_id="d1", chunk_size=200, chunk_overlap=200)
