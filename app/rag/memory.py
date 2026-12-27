"""
Conversational memory & query contextualization (Phase 3).

Formats recent turns from a SQLite chat session into compact history text,
and optionally asks Gemini to rewrite follow-up questions (e.g., "What about
its limitations?") into standalone retrieval queries ("What are the limitations
of Retrieval-Augmented Generation?").
"""

from __future__ import annotations

import logging
from typing import List

from app.rag.prompts import REWRITE_QUESTION_PROMPT
from app.schemas import ChatMessage

logger = logging.getLogger(__name__)


def format_chat_history(
    messages: List[ChatMessage],
    max_turns: int = 6,
    max_chars_per_message: int = 500,
) -> str:
    """Format recent user/assistant messages into a compact context string."""
    if not messages:
        return "None"

    recent = messages[-max_turns:]
    lines: List[str] = []
    for msg in recent:
        role_label = "User" if msg.role == "user" else "Assistant"
        snippet = " ".join(msg.content.strip().split())
        if len(snippet) > max_chars_per_message:
            snippet = snippet[:max_chars_per_message] + "..."
        lines.append(f"{role_label}: {snippet}")
    return "\n".join(lines)


def contextualize_question(
    question: str,
    history_messages: List[ChatMessage],
    llm_client,
) -> str:
    """
    Rewrite a follow-up question into a standalone search query using history.

    Skips rewriting when there is no conversation history or when Gemini is
    unavailable, returning the original question safely.
    """
    clean_q = question.strip()
    if not history_messages or llm_client is None or not llm_client.is_configured:
        return clean_q

    history_text = format_chat_history(history_messages, max_turns=6)
    prompt = REWRITE_QUESTION_PROMPT.format(history=history_text, question=clean_q)
    try:
        rewritten = llm_client.generate(prompt=prompt, temperature=0.0)
        rewritten = rewritten.strip().strip('"').strip("'")
        # Guard against unexpectedly empty or rambling rewrites
        if 3 <= len(rewritten) <= max(200, len(clean_q) * 4):
            return rewritten
        return clean_q
    except Exception as exc:
        logger.warning("Query rewrite skipped (%s); using original question.", exc)
        return clean_q
