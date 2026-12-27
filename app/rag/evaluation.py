"""
Retrieval & response evaluation module (Phase 5).

Implements standard Information Retrieval metrics so developers and reviewers
can quantitatively verify whether Hybrid Search + Reranking actually improves
over basic Semantic Search:
- Hit Rate @ K: Did at least one relevant source appear in the top-K chunks?
- MRR (Mean Reciprocal Rank): 1 / rank of the first relevant chunk.
- Precision @ K: Fraction of retrieved chunks matching a relevant source.
- Recall @ K: Fraction of unique relevant sources recovered in top-K.
- Avg Latency (ms): Mean retrieval runtime per query.

Also includes a quick response relevance helper based on expected-answer overlap.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List

from app.rag.retriever import HybridRerankRetriever, tokenize
from app.schemas import EvalSample, RetrievalMetrics, RetrievalMode


def _matches_relevant(source_name: str, relevant_patterns: List[str]) -> bool:
    """Case-insensitive substring match against labeled relevant source names."""
    source_lower = source_name.lower()
    return any(pattern.lower().strip() in source_lower for pattern in relevant_patterns if pattern.strip())


def compute_response_overlap(generated_answer: str, expected_answer: str) -> float:
    """Compute token-level F1 overlap between a generated answer and reference."""
    gen_tokens = tokenize(generated_answer)
    ref_tokens = tokenize(expected_answer)
    if not gen_tokens or not ref_tokens:
        return 0.0

    gen_set = set(gen_tokens)
    ref_set = set(ref_tokens)
    common = len(gen_set & ref_set)
    if common == 0:
        return 0.0

    precision = common / len(gen_set)
    recall = common / len(ref_set)
    return round(2 * precision * recall / (precision + recall), 4)


def evaluate_retrieval_mode(
    retriever: HybridRerankRetriever,
    samples: List[EvalSample],
    mode: RetrievalMode,
    top_k: int = 5,
) -> RetrievalMetrics:
    """Benchmark a single retrieval mode across all labeled `EvalSample` items."""
    if not samples:
        raise ValueError("Evaluation dataset must contain at least one sample.")

    hits = 0
    mrr_sum = 0.0
    precision_sum = 0.0
    recall_sum = 0.0
    latency_sum = 0.0
    per_sample: List[Dict[str, Any]] = []

    for sample in samples:
        t0 = time.perf_counter()
        results = retriever.retrieve(query=sample.question, top_k=top_k, mode=mode)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latency_sum += elapsed_ms

        retrieved_sources = [str(r.document.metadata.get("source_name", "")) for r in results]
        rel_flags = [_matches_relevant(src, sample.relevant_sources) for src in retrieved_sources]

        hit = any(rel_flags)
        if hit:
            hits += 1

        reciprocal_rank = 0.0
        for rank_idx, is_rel in enumerate(rel_flags, start=1):
            if is_rel:
                reciprocal_rank = 1.0 / rank_idx
                break
        mrr_sum += reciprocal_rank

        denom = max(1, len(retrieved_sources))
        precision = sum(1 for f in rel_flags if f) / denom
        precision_sum += precision

        # Recall measures how many labeled relevant source patterns were found
        if sample.relevant_sources:
            found_patterns = sum(
                1
                for pat in sample.relevant_sources
                if any(pat.lower().strip() in src.lower() for src in retrieved_sources)
            )
            recall = found_patterns / len(sample.relevant_sources)
        else:
            recall = 0.0
        recall_sum += recall

        per_sample.append(
            {
                "question": sample.question,
                "expected_sources": sample.relevant_sources,
                "retrieved_sources": retrieved_sources,
                "hit": hit,
                "reciprocal_rank": round(reciprocal_rank, 3),
                "precision_at_k": round(precision, 3),
                "recall_at_k": round(recall, 3),
                "latency_ms": round(elapsed_ms, 2),
            }
        )

    n = len(samples)
    return RetrievalMetrics(
        mode=mode.value,
        num_samples=n,
        top_k=top_k,
        hit_rate_at_k=round(hits / n, 4),
        mrr=round(mrr_sum / n, 4),
        precision_at_k=round(precision_sum / n, 4),
        recall_at_k=round(recall_sum / n, 4),
        avg_latency_ms=round(latency_sum / n, 2),
        per_sample=per_sample,
    )


def compare_retrieval_modes(
    retriever: HybridRerankRetriever,
    samples: List[EvalSample],
    modes: List[RetrievalMode],
    top_k: int = 5,
) -> List[RetrievalMetrics]:
    """Run retrieval evaluation across multiple modes for side-by-side comparison."""
    return [
        evaluate_retrieval_mode(retriever=retriever, samples=samples, mode=mode, top_k=top_k)
        for mode in modes
    ]
