"""
SQLite persistence layer for doclumi.

Stores two kinds of lightweight relational data:
1. Document registry (`documents`) — tracks uploaded PDFs/text/URLs, hashes for
   deduplication, chunk counts, and cached summaries.
2. Chat history (`chat_sessions`, `chat_messages`) — lets users create, switch,
   rename, and delete conversations across app restarts.

Vector embeddings themselves live in ChromaDB; SQLite keeps metadata fast and
reliable without touching the vector store for simple UI listings.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, List, Optional

from app.schemas import (
    ChatMessage,
    ChatSession,
    DocumentRecord,
    SourceCitation,
    SourceType,
    VerificationResult,
    utc_now_iso,
)


class LocalStorage:
    """Thread-safe helper around a local SQLite database."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Open a SQLite connection with foreign keys and row dicts enabled."""
        conn = sqlite3.connect(str(self.db_path), timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        """Create tables if they do not already exist."""
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    source_name TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    origin TEXT DEFAULT '',
                    page_count INTEGER DEFAULT 1,
                    chunk_count INTEGER DEFAULT 0,
                    char_count INTEGER DEFAULT 0,
                    content_hash TEXT NOT NULL,
                    uploaded_at TEXT NOT NULL,
                    summary TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_documents_hash
                ON documents(content_hash);

                CREATE TABLE IF NOT EXISTS chat_sessions (
                    session_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chat_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    citations_json TEXT DEFAULT '[]',
                    verification_json TEXT,
                    metadata_json TEXT DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id)
                        REFERENCES chat_sessions(session_id)
                        ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_messages_session
                ON chat_messages(session_id, id);
                """
            )

    # ------------------------------------------------------------------
    # Document Registry Operations
    # ------------------------------------------------------------------

    def add_document(self, doc: DocumentRecord) -> DocumentRecord:
        """Insert or replace a document metadata record."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO documents (
                    doc_id, source_name, source_type, origin, page_count,
                    chunk_count, char_count, content_hash, uploaded_at, summary
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc.doc_id,
                    doc.source_name,
                    doc.source_type.value if isinstance(doc.source_type, SourceType) else doc.source_type,
                    doc.origin,
                    doc.page_count,
                    doc.chunk_count,
                    doc.char_count,
                    doc.content_hash,
                    doc.uploaded_at,
                    doc.summary,
                ),
            )
        return doc

    def get_document_by_id(self, doc_id: str) -> Optional[DocumentRecord]:
        """Fetch a single document record by ID."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE doc_id = ?", (doc_id,)
            ).fetchone()
        return self._row_to_document(row) if row else None

    def get_document_by_hash(self, content_hash: str) -> Optional[DocumentRecord]:
        """Check whether identical content was already ingested."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE content_hash = ?", (content_hash,)
            ).fetchone()
        return self._row_to_document(row) if row else None

    def list_documents(self) -> List[DocumentRecord]:
        """List all indexed documents, newest first."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM documents ORDER BY uploaded_at DESC"
            ).fetchall()
        return [self._row_to_document(row) for row in rows]

    def update_document_summary(self, doc_id: str, summary: str) -> None:
        """Cache a generated summary for a document."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE documents SET summary = ? WHERE doc_id = ?",
                (summary, doc_id),
            )

    def delete_document(self, doc_id: str) -> bool:
        """Remove a document record from SQLite. Returns True if a row was deleted."""
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM documents WHERE doc_id = ?", (doc_id,)
            )
        return cursor.rowcount > 0

    def _row_to_document(self, row: sqlite3.Row) -> DocumentRecord:
        return DocumentRecord(
            doc_id=row["doc_id"],
            source_name=row["source_name"],
            source_type=SourceType(row["source_type"]),
            origin=row["origin"] or "",
            page_count=row["page_count"] or 1,
            chunk_count=row["chunk_count"] or 0,
            char_count=row["char_count"] or 0,
            content_hash=row["content_hash"],
            uploaded_at=row["uploaded_at"],
            summary=row["summary"],
        )

    # ------------------------------------------------------------------
    # Chat Session & History Operations
    # ------------------------------------------------------------------

    def create_session(self, title: str = "New Research Chat", session_id: Optional[str] = None) -> ChatSession:
        """Create a new conversation session."""
        sid = session_id or uuid.uuid4().hex[:12]
        now = utc_now_iso()
        clean_title = title.strip()[:80] or "New Research Chat"
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO chat_sessions (session_id, title, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                """,
                (sid, clean_title, now, now),
            )
        return ChatSession(
            session_id=sid,
            title=clean_title,
            created_at=now,
            updated_at=now,
            message_count=0,
        )

    def get_session(self, session_id: str) -> Optional[ChatSession]:
        """Fetch session metadata by ID."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT s.*, COUNT(m.id) AS message_count
                FROM chat_sessions s
                LEFT JOIN chat_messages m ON s.session_id = m.session_id
                WHERE s.session_id = ?
                GROUP BY s.session_id
                """,
                (session_id,),
            ).fetchone()
        if not row:
            return None
        return ChatSession(
            session_id=row["session_id"],
            title=row["title"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            message_count=row["message_count"],
        )

    def ensure_session(self, session_id: Optional[str], default_title: str = "New Research Chat") -> ChatSession:
        """Return an existing session or create one if missing."""
        if session_id:
            existing = self.get_session(session_id)
            if existing:
                return existing
            return self.create_session(title=default_title, session_id=session_id)
        return self.create_session(title=default_title)

    def list_sessions(self) -> List[ChatSession]:
        """List all chat sessions ordered by most recently updated."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT s.*, COUNT(m.id) AS message_count
                FROM chat_sessions s
                LEFT JOIN chat_messages m ON s.session_id = m.session_id
                GROUP BY s.session_id
                ORDER BY s.updated_at DESC
                """
            ).fetchall()
        return [
            ChatSession(
                session_id=row["session_id"],
                title=row["title"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
                message_count=row["message_count"],
            )
            for row in rows
        ]

    def rename_session(self, session_id: str, new_title: str) -> bool:
        """Rename a conversation session."""
        clean_title = new_title.strip()[:80]
        if not clean_title:
            return False
        with self._connect() as conn:
            cursor = conn.execute(
                "UPDATE chat_sessions SET title = ?, updated_at = ? WHERE session_id = ?",
                (clean_title, utc_now_iso(), session_id),
            )
        return cursor.rowcount > 0

    def delete_session(self, session_id: str) -> bool:
        """Delete a conversation and all its messages (via ON DELETE CASCADE)."""
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM chat_sessions WHERE session_id = ?", (session_id,)
            )
        return cursor.rowcount > 0

    def add_message(self, message: ChatMessage) -> ChatMessage:
        """Persist a chat message and auto-title new sessions from the first user prompt."""
        now = utc_now_iso()
        citations_json = json.dumps([c.model_dump() for c in message.citations])
        verification_json = (
            json.dumps(message.verification.model_dump()) if message.verification else None
        )
        metadata_json = json.dumps(message.metadata)

        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO chat_messages (
                    session_id, role, content, citations_json,
                    verification_json, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    message.session_id,
                    message.role,
                    message.content,
                    citations_json,
                    verification_json,
                    metadata_json,
                    now,
                ),
            )
            message.id = cursor.lastrowid
            message.created_at = now

            # Update session timestamp and auto-generate title on first user turn
            row = conn.execute(
                "SELECT title, (SELECT COUNT(*) FROM chat_messages WHERE session_id = ?) AS cnt "
                "FROM chat_sessions WHERE session_id = ?",
                (message.session_id, message.session_id),
            ).fetchone()
            if row:
                new_title = row["title"]
                if message.role == "user" and row["cnt"] == 1 and row["title"] == "New Research Chat":
                    snippet = " ".join(message.content.strip().split())
                    new_title = (snippet[:52] + "...") if len(snippet) > 55 else snippet
                conn.execute(
                    "UPDATE chat_sessions SET title = ?, updated_at = ? WHERE session_id = ?",
                    (new_title, now, message.session_id),
                )
        return message

    def get_messages(self, session_id: str, limit: Optional[int] = None) -> List[ChatMessage]:
        """Return messages for a session in chronological order."""
        with self._connect() as conn:
            if limit is not None:
                # Grab the most recent `limit` messages, then re-sort chronologically
                rows = conn.execute(
                    """
                    SELECT * FROM (
                        SELECT * FROM chat_messages
                        WHERE session_id = ?
                        ORDER BY id DESC
                        LIMIT ?
                    ) ORDER BY id ASC
                    """,
                    (session_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM chat_messages WHERE session_id = ? ORDER BY id ASC",
                    (session_id,),
                ).fetchall()

        messages: List[ChatMessage] = []
        for row in rows:
            citations = [
                SourceCitation(**item) for item in json.loads(row["citations_json"] or "[]")
            ]
            verification = (
                VerificationResult(**json.loads(row["verification_json"]))
                if row["verification_json"]
                else None
            )
            metadata = json.loads(row["metadata_json"] or "{}")
            messages.append(
                ChatMessage(
                    id=row["id"],
                    session_id=row["session_id"],
                    role=row["role"],
                    content=row["content"],
                    citations=citations,
                    verification=verification,
                    metadata=metadata,
                    created_at=row["created_at"],
                )
            )
        return messages
