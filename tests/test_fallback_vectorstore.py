"""Tests for fallback LocalHashingEmbeddings and persistent SQLiteVectorStore."""

from __future__ import annotations

from langchain_core.documents import Document

from app.rag.embeddings import LocalHashingEmbeddings, create_embedding_model
from app.rag.vectorstore import SQLiteVectorStore, create_vector_store


def test_local_hashing_embeddings_are_normalized():
    emb = LocalHashingEmbeddings(n_features=256)
    vecs = emb.embed_documents(["RAG improves grounding", "BM25 keyword retrieval"])
    assert len(vecs) == 2
    assert len(vecs[0]) == 256
    norm = sum(x * x for x in vecs[0]) ** 0.5
    assert abs(norm - 1.0) < 1e-4


def test_sqlite_vector_store_add_search_filter_delete(tmp_path):
    emb = LocalHashingEmbeddings(n_features=256)
    db_file = tmp_path / "vectors.db"
    store = SQLiteVectorStore(db_path=db_file, collection_name="test_col", embedding_function=emb)

    chunks = [
        Document(
            page_content="Code generation transforms intermediate representation into target machine code.",
            metadata={"chunk_id": "c1", "doc_id": "d1", "source_name": "m5.pdf", "page": 1},
        ),
        Document(
            page_content="Lexical analysis converts raw source characters into tokens.",
            metadata={"chunk_id": "c2", "doc_id": "d2", "source_name": "m1.pdf", "page": 1},
        ),
    ]
    ids = store.add_chunks(chunks)
    assert ids == ["c1", "c2"]
    assert store.count() == 2

    hits = store.similarity_search_with_scores("intermediate representation machine code", k=2)
    assert hits[0][0].metadata["source_name"] == "m5.pdf"
    assert hits[0][1] > hits[1][1]

    scoped = store.similarity_search_with_scores("code generation", k=2, doc_ids=["d2"])
    assert len(scoped) == 1
    assert scoped[0][0].metadata["doc_id"] == "d2"

    # Persistence across re-open
    reopened = SQLiteVectorStore(db_path=db_file, collection_name="test_col", embedding_function=emb)
    assert reopened.count() == 2

    reopened.delete_document("d1")
    assert reopened.count() == 1


def test_factory_returns_working_embeddings_and_store(tmp_path):
    emb, label = create_embedding_model(gemini_api_key="")
    assert label
    store = create_vector_store(tmp_path / "chroma", "test_factory", emb)
    assert store.count() == 0
