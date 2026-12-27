"""FastAPI REST endpoint tests using TestClient."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.api.main import app, get_pipeline
from tests.test_pipeline import _build_test_pipeline


def test_api_end_to_end(tmp_path):
    pipeline = _build_test_pipeline(tmp_path)
    app.dependency_overrides[get_pipeline] = lambda: pipeline
    try:
        client = TestClient(app)

        # Health check
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["app"] == "doclumi"
        assert h.json()["gemini_configured"] is True

        # Upload two files
        files = [
            ("files", ("doc_a.txt", b"RAG grounds LLM generation in verified external sources.", "text/plain")),
            ("files", ("doc_b.md", b"BM25 lexical search complements dense semantic embeddings.", "text/markdown")),
        ]
        up = client.post("/documents/upload", files=files)
        assert up.status_code == 200
        results = up.json()
        assert len(results) == 2
        doc_a_id = results[0]["document"]["doc_id"]
        doc_b_id = results[1]["document"]["doc_id"]

        # List documents
        docs = client.get("/documents")
        assert docs.status_code == 200
        assert len(docs.json()) == 2

        # Ask RAG question
        q = client.post(
            "/chat/query",
            json={"question": "How does RAG ground answers?", "retrieval_mode": "hybrid"},
        )
        assert q.status_code == 200
        session_id = q.json()["session_id"]
        assert q.json()["citations"]

        # Sessions endpoints
        sessions = client.get("/sessions")
        assert sessions.status_code == 200
        assert any(s["session_id"] == session_id for s in sessions.json())

        msgs = client.get(f"/sessions/{session_id}/messages")
        assert msgs.status_code == 200
        assert len(msgs.json()) == 2

        # Research tools
        s_res = client.post("/research/summarize", json={"doc_ids": [doc_a_id], "style": "brief"})
        assert s_res.status_code == 200

        c_res = client.post("/research/compare", json={"doc_ids": [doc_a_id, doc_b_id]})
        assert c_res.status_code == 200

        r_res = client.post("/research/report", json={"topic": "RAG and Hybrid Search", "top_k": 3})
        assert r_res.status_code == 200

        # Evaluation endpoint
        e_res = client.post(
            "/evaluate/retrieval",
            json={
                "samples": [{"question": "BM25 embeddings", "relevant_sources": ["doc_b"]}],
                "top_k": 2,
                "modes": ["bm25", "hybrid"],
            },
        )
        assert e_res.status_code == 200
        assert e_res.json()[0]["hit_rate_at_k"] == 1.0

        # Delete doc & verify 404 on repeat
        assert client.delete(f"/documents/{doc_a_id}").status_code == 200
        assert client.delete(f"/documents/{doc_a_id}").status_code == 404
    finally:
        app.dependency_overrides.clear()
