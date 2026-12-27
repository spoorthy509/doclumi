"""Tests for SQLite document registry and chat session persistence."""

from __future__ import annotations

from app.schemas import ChatMessage, DocumentRecord, SourceType
from app.storage import LocalStorage


def test_document_crud_and_hash_lookup(tmp_path):
    store = LocalStorage(tmp_path / "test.db")
    doc = DocumentRecord(
        doc_id="abc123",
        source_name="paper.pdf",
        source_type=SourceType.PDF,
        origin="paper.pdf",
        page_count=10,
        chunk_count=42,
        char_count=20000,
        content_hash="sha256_xyz",
    )
    store.add_document(doc)

    assert store.get_document_by_id("abc123").source_name == "paper.pdf"
    assert store.get_document_by_hash("sha256_xyz").doc_id == "abc123"

    store.update_document_summary("abc123", "Concise summary text")
    assert store.get_document_by_id("abc123").summary == "Concise summary text"

    assert store.delete_document("abc123") is True
    assert store.get_document_by_id("abc123") is None


def test_chat_session_auto_title_and_cascade_delete(tmp_path):
    store = LocalStorage(tmp_path / "chat.db")
    session = store.create_session()
    assert session.title == "New Research Chat"

    store.add_message(
        ChatMessage(
            session_id=session.session_id,
            role="user",
            content="How does hybrid search combine BM25 and vector embeddings?",
        )
    )
    store.add_message(
        ChatMessage(
            session_id=session.session_id,
            role="assistant",
            content="It fuses ranked lists via RRF [Source 1].",
        )
    )

    updated = store.get_session(session.session_id)
    assert updated.message_count == 2
    assert "hybrid search" in updated.title.lower()

    msgs = store.get_messages(session.session_id)
    assert [m.role for m in msgs] == ["user", "assistant"]

    assert store.rename_session(session.session_id, "RAG Deep Dive") is True
    assert store.get_session(session.session_id).title == "RAG Deep Dive"

    assert store.delete_session(session.session_id) is True
    assert store.get_messages(session.session_id) == []
