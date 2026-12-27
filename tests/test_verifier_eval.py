"""Tests for context verification, hallucination checks, and IR evaluation metrics."""

from __future__ import annotations

from app.rag.evaluation import compute_response_overlap, evaluate_retrieval_mode
from app.rag.retriever import HybridRerankRetriever
from app.rag.verifier import deterministic_verify, extract_citation_indices, verify_answer
from app.schemas import EvalSample, RetrievalMode, SourceCitation, VerificationVerdict
from tests.test_retriever import FakeVectorStore, _sample_docs


class MockJudgeLLM:
    is_configured = True

    def generate(self, prompt: str, system_prompt=None, temperature=None) -> str:
        return """```json
        {
          "verdict": "supported",
          "groundedness_score": 0.92,
          "supported_claims": ["RAG reduces hallucination"],
          "unsupported_claims": [],
          "explanation": "Claims align closely with Source 1."
        }
        ```"""


def _citations():
    return [
        SourceCitation(
            index=1,
            chunk_id="d1_c0",
            doc_id="d1",
            source_name="rag_paper.pdf",
            source_type="pdf",
            page=1,
            excerpt="Retrieval-Augmented Generation combines dense retrieval with language models to reduce hallucination.",
            score=0.91,
        )
    ]


def test_extract_citation_indices_separates_valid_and_invalid():
    valid, invalid = extract_citation_indices(
        "Claim A [Source 1]. Claim B [Source 3] and [Source 0].",
        max_index=2,
    )
    assert valid == [1]
    assert invalid == [0, 3]


def test_deterministic_verify_flags_well_cited_answer():
    answer = "Retrieval-Augmented Generation combines dense retrieval with language models to reduce hallucination [Source 1]."
    res = deterministic_verify(answer, _citations())
    assert res.verdict == VerificationVerdict.SUPPORTED
    assert res.citation_coverage == 1.0
    assert res.hallucination_risk == "low"
    assert res.invalid_citations == []


def test_deterministic_verify_penalizes_hallucinated_citation():
    answer = "Quantum bananas power satellites [Source 9]."
    res = deterministic_verify(answer, _citations())
    assert res.invalid_citations == [9]
    assert res.hallucination_risk == "high"
    assert res.verdict == VerificationVerdict.UNSUPPORTED


def test_verify_answer_blends_llm_judge_json():
    answer = "RAG combines dense retrieval with language models to reduce hallucination [Source 1]."
    res = verify_answer(
        question="How does RAG help?",
        answer=answer,
        citations=_citations(),
        context_text=_citations()[0].excerpt,
        llm_client=MockJudgeLLM(),
        use_llm_judge=True,
    )
    assert res.method == "hybrid_llm_judge"
    assert res.verdict == VerificationVerdict.SUPPORTED
    assert res.groundedness_score > 0.8


def test_retrieval_evaluation_metrics():
    retriever = HybridRerankRetriever(FakeVectorStore(_sample_docs()), enable_cross_encoder=False)
    samples = [
        EvalSample(question="How does RAG reduce hallucination?", relevant_sources=["rag_paper"]),
        EvalSample(question="Explain BM25 keyword matching", relevant_sources=["bm25_guide"]),
    ]
    metrics = evaluate_retrieval_mode(retriever, samples, mode=RetrievalMode.HYBRID, top_k=2)
    assert metrics.num_samples == 2
    assert metrics.hit_rate_at_k == 1.0
    assert metrics.mrr == 1.0
    assert metrics.recall_at_k == 1.0


def test_compute_response_overlap():
    score = compute_response_overlap(
        "RAG grounds language models using retrieved documents",
        "RAG uses retrieved documents to ground language models",
    )
    assert score > 0.65
    exact = compute_response_overlap(
        "RAG grounds language models with retrieved documents",
        "retrieved documents help RAG grounds language models",
    )
    assert exact > 0.9
