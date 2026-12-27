"""
Vector store abstraction for doclumi (Phase 1: Semantic Indexing & Storage).

Primary backend:
- **`ChromaVectorStore`** (`langchain-chroma` + `chromadb`) — Used on all
  standard environments where ChromaDB loads cleanly.

Automatic fallback backend:
- **`SQLiteVectorStore`** (`sqlite3` + `numpy`) — Used transparently when
  `chromadb` cannot be imported (for example, Windows Smart App Control
  blocking a native extension DLL like `rpds`). Stores L2-normalized float32
  vectors directly inside SQLite and performs exact vectorized cosine search
  with identical filtering, persistence, and deletion semantics.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

logger = logging.getLogger(__name__)


class ChromaVectorStore:
    """Persistent ChromaDB store managed through `langchain-chroma`."""

    backend_name = "chromadb"

    def __init__(
        self,
        persist_dir: Path | str,
        collection_name: str,
        embedding_function: Embeddings,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.embedding_function = embedding_function

        import chromadb  # Pre-check DLL availability explicitly
        from langchain_chroma import Chroma

        _ = chromadb
        self._store = Chroma(
            collection_name=self.collection_name,
            embedding_function=self.embedding_function,
            persist_directory=str(self.persist_dir),
            collection_metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: List[Document]) -> List[str]:
        """Insert document chunks using their deterministic `chunk_id` values."""
        if not chunks:
            return []
        ids = [str(chunk.metadata["chunk_id"]) for chunk in chunks]
        self._store.add_documents(documents=chunks, ids=ids)
        return ids

    def delete_document(self, doc_id: str) -> None:
        """Delete every vector chunk associated with a given `doc_id`."""
        self._store.delete(where={"doc_id": doc_id})

    def count(self) -> int:
        """Return total number of indexed chunks in the collection."""
        try:
            return int(self._store._collection.count())
        except Exception:
            return 0

    def get_all_chunks(self, doc_ids: Optional[List[str]] = None) -> List[Document]:
        """Retrieve stored chunks and metadata from ChromaDB (for BM25 sync)."""
        where_filter = self._build_filter(doc_ids)
        raw = self._store.get(
            where=where_filter,
            include=["documents", "metadatas"],
        )
        texts = raw.get("documents") or []
        metadatas = raw.get("metadatas") or []

        docs: List[Document] = []
        for text, meta in zip(texts, metadatas):
            if text:
                docs.append(Document(page_content=text, metadata=dict(meta or {})))
        return docs

    def similarity_search_with_scores(
        self,
        query: str,
        k: int = 5,
        doc_ids: Optional[List[str]] = None,
    ) -> List[Tuple[Document, float]]:
        """Run dense vector search and return `(Document, similarity)` pairs in [0, 1]."""
        if self.count() == 0:
            return []

        where_filter = self._build_filter(doc_ids)
        raw_results = self._store.similarity_search_with_score(
            query=query,
            k=k,
            filter=where_filter,
        )

        scored: List[Tuple[Document, float]] = []
        for doc, distance in raw_results:
            similarity = max(0.0, min(1.0, 1.0 - float(distance)))
            scored.append((doc, similarity))
        return scored

    @staticmethod
    def _build_filter(doc_ids: Optional[List[str]]) -> Optional[Dict[str, Any]]:
        """Build a Chroma metadata filter for optional document scoping."""
        if not doc_ids:
            return None
        unique_ids = list(dict.fromkeys(doc_ids))
        if len(unique_ids) == 1:
            return {"doc_id": unique_ids[0]}
        return {"doc_id": {"$in": unique_ids}}


class SQLiteVectorStore:
    """
    Persistent local vector store backed by SQLite + NumPy exact cosine search.

    Acts as a zero-conflict drop-in replacement whenever ChromaDB's native
    dependencies cannot load on restricted machines.
    """

    backend_name = "sqlite_numpy"

    def __init__(
        self,
        db_path: Path | str,
        collection_name: str,
        embedding_function: Embeddings,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.embedding_function = embedding_function
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS vector_chunks (
                    chunk_id TEXT PRIMARY KEY,
                    collection TEXT NOT NULL,
                    doc_id TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    dim INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_vec_doc
                ON vector_chunks(collection, doc_id);
                """
            )

    def add_chunks(self, chunks: List[Document]) -> List[str]:
        """Embed and persist document chunks as normalized float32 BLOBs."""
        if not chunks:
            return []

        texts = [c.page_content for c in chunks]
        vectors = self.embedding_function.embed_documents(texts)
        ids: List[str] = []

        rows = []
        for chunk, vec in zip(chunks, vectors):
            arr = np.asarray(vec, dtype=np.float32)
            norm = float(np.linalg.norm(arr))
            if norm > 0:
                arr = arr / norm
            chunk_id = str(chunk.metadata["chunk_id"])
            doc_id = str(chunk.metadata.get("doc_id", ""))
            ids.append(chunk_id)
            rows.append(
                (
                    chunk_id,
                    self.collection_name,
                    doc_id,
                    chunk.page_content,
                    json.dumps(chunk.metadata or {}),
                    arr.tobytes(),
                    int(arr.shape[0]),
                )
            )

        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO vector_chunks
                (chunk_id, collection, doc_id, content, metadata_json, embedding, dim)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        return ids

    def delete_document(self, doc_id: str) -> None:
        """Delete all stored chunks for a document."""
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM vector_chunks WHERE collection = ? AND doc_id = ?",
                (self.collection_name, doc_id),
            )

    def count(self) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM vector_chunks WHERE collection = ?",
                (self.collection_name,),
            ).fetchone()
        return int(row["cnt"]) if row else 0

    def get_all_chunks(self, doc_ids: Optional[List[str]] = None) -> List[Document]:
        with self._connect() as conn:
            if doc_ids:
                unique_ids = list(dict.fromkeys(doc_ids))
                placeholders = ",".join("?" for _ in unique_ids)
                rows = conn.execute(
                    f"SELECT content, metadata_json FROM vector_chunks "
                    f"WHERE collection = ? AND doc_id IN ({placeholders})",
                    [self.collection_name, *unique_ids],
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT content, metadata_json FROM vector_chunks WHERE collection = ?",
                    (self.collection_name,),
                ).fetchall()

        return [
            Document(
                page_content=row["content"],
                metadata=json.loads(row["metadata_json"] or "{}"),
            )
            for row in rows
        ]

    def similarity_search_with_scores(
        self,
        query: str,
        k: int = 5,
        doc_ids: Optional[List[str]] = None,
    ) -> List[Tuple[Document, float]]:
        """Exact cosine similarity search over normalized float32 vectors."""
        query_vec = np.asarray(self.embedding_function.embed_query(query), dtype=np.float32)
        q_norm = float(np.linalg.norm(query_vec))
        if q_norm > 0:
            query_vec = query_vec / q_norm
        q_dim = int(query_vec.shape[0])

        with self._connect() as conn:
            if doc_ids:
                unique_ids = list(dict.fromkeys(doc_ids))
                placeholders = ",".join("?" for _ in unique_ids)
                rows = conn.execute(
                    f"SELECT content, metadata_json, embedding, dim FROM vector_chunks "
                    f"WHERE collection = ? AND doc_id IN ({placeholders})",
                    [self.collection_name, *unique_ids],
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT content, metadata_json, embedding, dim FROM vector_chunks "
                    "WHERE collection = ?",
                    (self.collection_name,),
                ).fetchall()

        if not rows:
            return []

        compatible = [r for r in rows if int(r["dim"]) == q_dim]
        if not compatible:
            logger.warning(
                "No stored vectors match current embedding dimension (%d). "
                "Re-index documents after changing embedding models.",
                q_dim,
            )
            return []

        matrix = np.vstack(
            [np.frombuffer(r["embedding"], dtype=np.float32) for r in compatible]
        )
        # Vectors are already L2-normalized, so dot product == cosine similarity
        sims = matrix @ query_vec
        top_indices = np.argsort(sims)[::-1][:k]

        results: List[Tuple[Document, float]] = []
        for idx in top_indices:
            row = compatible[int(idx)]
            score = max(0.0, min(1.0, float(sims[int(idx)])))
            doc = Document(
                page_content=row["content"],
                metadata=json.loads(row["metadata_json"] or "{}"),
            )
            results.append((doc, score))
        return results


def create_vector_store(
    persist_dir: Path | str,
    collection_name: str,
    embedding_function: Embeddings,
) -> ChromaVectorStore | SQLiteVectorStore:
    """
    Create ChromaDB as primary vector store, transparently falling back to
    `SQLiteVectorStore` if ChromaDB cannot be imported in the current environment.
    """
    try:
        store = ChromaVectorStore(
            persist_dir=persist_dir,
            collection_name=collection_name,
            embedding_function=embedding_function,
        )
        logger.info("Initialized ChromaDB vector store at %s", persist_dir)
        return store
    except Exception as exc:
        logger.warning(
            "ChromaDB unavailable (%s). Using persistent SQLiteVectorStore fallback.",
            exc,
        )
        fallback_db = Path(persist_dir).parent / "vectors.db"
        return SQLiteVectorStore(
            db_path=fallback_db,
            collection_name=collection_name,
            embedding_function=embedding_function,
        )
