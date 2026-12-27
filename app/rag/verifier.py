"""
Hallucination reduction & context verification engine (Phase 3).

Combines two complementary verification layers:
1. **Deterministic Verification** (always runs, 0 latency, 0 API cost):
   - Extracts all `[Source N]` tags from the generated answer.
   - Separates valid citations (in retrieved range) from hallucinated tags.
   - Measures citation coverage (fraction of substantive sentences cited).
   - Computes lexical grounding overlap between answer sentences and the
     retrieved source text.
2. **LLM-as-Judge Verification** (optional, enabled by default):
   - Prompts Gemini with strict JSON output to audit supported vs.
     unsupported claims and produce a semantic groundedness score.

The final `VerificationResult` assigns a clear risk level (`low`, `medium`,
`high`) and verdict rendered as a trust badge directly below every AI answer.
"""

from __future__ import annotations

import json
import logging
import re
from typing import List, Tuple

from app.rag.prompts import VERIFICATION_PROMPT
from app.rag.retriever import tokenize
from app.schemas import SourceCitation, VerificationResult, VerificationVerdict

logger = logging.getLogger(__name__)

_CITATION_PATTERN = re.compile(r"\[Source\s+(\d+)\]", re.IGNORECASE)
_SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[\(])")


def extract_citation_indices(answer: str, max_index: int) -> Tuple[List[int], List[int]]:
    """Return sorted unique `(valid_indices, invalid_indices)` found in `answer`."""
    found = {int(match) for match in _CITATION_PATTERN.findall(answer)}
    valid = sorted(i for i in found if 1 <= i <= max_index)
    invalid = sorted(i for i in found if i < 1 or i > max_index)
    return valid, invalid


def split_substantive_sentences(text: str) -> List[str]:
    """Split an answer into non-trivial sentences/bullets worth verifying."""
    clean_lines: List[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip().lstrip("-*•").strip()
        if not line or line.startswith("#") or line.startswith("|"):
            continue
        clean_lines.extend(_SENTENCE_SPLIT_PATTERN.split(line))

    return [s.strip() for s in clean_lines if len(tokenize(s)) >= 4]


def deterministic_verify(
    answer: str, citations: List[SourceCitation]
) -> VerificationResult:
    """Fast, reproducible grounding & citation audit without calling an LLM."""
    if not answer.strip():
        return VerificationResult(
            verdict=VerificationVerdict.UNSUPPORTED,
            groundedness_score=0.0,
            citation_coverage=0.0,
            hallucination_risk="high",
            explanation="Empty response generated.",
            method="deterministic",
        )

    valid_cites, invalid_cites = extract_citation_indices(answer, len(citations))
    if not citations:
        return VerificationResult(
            verdict=VerificationVerdict.UNSUPPORTED,
            groundedness_score=0.0,
            citation_coverage=0.0,
            valid_citations=valid_cites,
            invalid_citations=invalid_cites,
            hallucination_risk="high",
            explanation="No source documents were retrieved to ground this response.",
            method="deterministic",
        )

    # Check sentence-level citation coverage and token overlap with cited corpus
    sentences = split_substantive_sentences(answer)
    context_tokens = set()
    for c in citations:
        context_tokens.update(tokenize(c.excerpt))

    cited_sentences = 0
    supported_claims: List[str] = []
    unsupported_claims: List[str] = []
    overlap_scores: List[float] = []

    for sentence in sentences:
        has_tag = bool(_CITATION_PATTERN.search(sentence))
        if has_tag:
            cited_sentences += 1

        # Remove citation tags before measuring factual word overlap
        stripped = _CITATION_PATTERN.sub("", sentence)
        sent_tokens = set(tokenize(stripped))
        if not sent_tokens:
            continue

        overlap = len(sent_tokens & context_tokens) / len(sent_tokens)
        overlap_scores.append(overlap)
        if overlap >= 0.4 or (has_tag and overlap >= 0.25):
            supported_claims.append(stripped[:160])
        else:
            unsupported_claims.append(stripped[:160])

    citation_coverage = (
        cited_sentences / len(sentences) if sentences else (1.0 if valid_cites else 0.0)
    )
    avg_overlap = sum(overlap_scores) / len(overlap_scores) if overlap_scores else 0.0

    # Mild penalty if the model fabricated an out-of-range [Source N] tag
    invalid_penalty = min(0.25, 0.1 * len(invalid_cites))
    groundedness = max(
        0.0,
        min(1.0, 0.65 * avg_overlap + 0.35 * citation_coverage - invalid_penalty),
    )

    verdict, risk = _score_to_verdict_and_risk(groundedness, invalid_cites)
    explanation = (
        f"{len(valid_cites)} valid source citation(s) detected; "
        f"{int(round(citation_coverage * 100))}% of key sentences include citations."
    )
    if invalid_cites:
        explanation += f" Warning: invalid citation tag(s) {invalid_cites}."

    return VerificationResult(
        verdict=verdict,
        groundedness_score=round(groundedness, 3),
        citation_coverage=round(citation_coverage, 3),
        valid_citations=valid_cites,
        invalid_citations=invalid_cites,
        supported_claims=supported_claims[:8],
        unsupported_claims=unsupported_claims[:5],
        hallucination_risk=risk,
        explanation=explanation,
        method="deterministic",
    )


def _score_to_verdict_and_risk(
    score: float, invalid_cites: List[int]
) -> Tuple[VerificationVerdict, str]:
    if score >= 0.72 and not invalid_cites:
        return VerificationVerdict.SUPPORTED, "low"
    if score >= 0.45:
        return VerificationVerdict.PARTIALLY_SUPPORTED, "medium"
    return VerificationVerdict.UNSUPPORTED, "high"


def _parse_json_object(raw_text: str) -> dict:
    """Safely parse JSON from LLM output, stripping optional code fences."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


def verify_answer(
    question: str,
    answer: str,
    citations: List[SourceCitation],
    context_text: str,
    llm_client=None,
    use_llm_judge: bool = True,
) -> VerificationResult:
    """Run deterministic checks and optionally blend with Gemini LLM-as-judge."""
    det = deterministic_verify(answer, citations)

    if (
        not use_llm_judge
        or not citations
        or llm_client is None
        or not getattr(llm_client, "is_configured", False)
    ):
        return det

    prompt = VERIFICATION_PROMPT.format(
        question=question,
        context=context_text[:9000],
        answer=answer[:4000],
    )
    try:
        raw = llm_client.generate(prompt=prompt, temperature=0.0)
        parsed = _parse_json_object(raw)

        llm_score = max(0.0, min(1.0, float(parsed.get("groundedness_score", det.groundedness_score))))
        blended_score = round(0.7 * llm_score + 0.3 * det.groundedness_score, 3)

        raw_verdict = str(parsed.get("verdict", "")).lower().strip()
        verdict_map = {
            "supported": VerificationVerdict.SUPPORTED,
            "partially_supported": VerificationVerdict.PARTIALLY_SUPPORTED,
            "unsupported": VerificationVerdict.UNSUPPORTED,
        }
        verdict, risk = _score_to_verdict_and_risk(blended_score, det.invalid_citations)
        if raw_verdict in verdict_map and not det.invalid_citations:
            verdict = verdict_map[raw_verdict]
            risk = (
                "low"
                if verdict == VerificationVerdict.SUPPORTED
                else ("medium" if verdict == VerificationVerdict.PARTIALLY_SUPPORTED else "high")
            )

        explanation = str(parsed.get("explanation") or det.explanation).strip()
        if det.invalid_citations:
            explanation += f" Invalid citation tag(s): {det.invalid_citations}."

        return VerificationResult(
            verdict=verdict,
            groundedness_score=blended_score,
            citation_coverage=det.citation_coverage,
            valid_citations=det.valid_citations,
            invalid_citations=det.invalid_citations,
            supported_claims=[str(c) for c in (parsed.get("supported_claims") or [])][:8],
            unsupported_claims=[str(c) for c in (parsed.get("unsupported_claims") or [])][:5],
            hallucination_risk=risk,
            explanation=explanation,
            method="hybrid_llm_judge",
        )
    except Exception as exc:
        logger.warning("LLM verification failed (%s); keeping deterministic score.", exc)
        return det
