"""
Gemini API client wrapper (Phase 1 -> Phase 4).

Uses `langchain-google-genai`'s modern `ChatGoogleGenerativeAI` class backed
by the consolidated `google-genai` SDK. Wraps API calls with clean, actionable
error messages for missing keys, rate limits, and network failures.
"""

from __future__ import annotations

import logging
from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage

logger = logging.getLogger(__name__)


class LLMConfigurationError(Exception):
    """Raised when Gemini API is missing credentials or fails to respond."""


class GeminiClient:
    """Thin, testable wrapper around Google Gemini via LangChain."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
        temperature: float = 0.2,
        max_output_tokens: int = 2048,
    ) -> None:
        self.api_key = api_key.strip()
        self.model = model
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self._llm = None

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def _get_llm(self):
        if not self.is_configured:
            raise LLMConfigurationError(
                "Gemini API key is not configured. Copy `.env.example` to `.env`, "
                "set `GEMINI_API_KEY`, and restart doclumi."
            )
        if self._llm is None:
            from langchain_google_genai import ChatGoogleGenerativeAI

            self._llm = ChatGoogleGenerativeAI(
                model=self.model,
                google_api_key=self.api_key,
                temperature=self.temperature,
                max_output_tokens=self.max_output_tokens,
            )
        return self._llm

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
    ) -> str:
        """Send a prompt to Gemini and return plain text output."""
        llm = self._get_llm()
        messages = []
        if system_prompt:
            messages.append(SystemMessage(content=system_prompt))
        messages.append(HumanMessage(content=prompt))

        try:
            if temperature is not None:
                from langchain_google_genai import ChatGoogleGenerativeAI

                temp_llm = ChatGoogleGenerativeAI(
                    model=self.model,
                    google_api_key=self.api_key,
                    temperature=temperature,
                    max_output_tokens=self.max_output_tokens,
                )
                response = temp_llm.invoke(messages)
            else:
                response = llm.invoke(messages)
            return self._extract_text(response.content)
        except Exception as exc:
            err_msg = str(exc)
            if "API_KEY_INVALID" in err_msg or "401" in err_msg or "permission" in err_msg.lower():
                raise LLMConfigurationError(
                    "Invalid Gemini API key or insufficient permissions. "
                    "Verify `GEMINI_API_KEY` in your `.env` file."
                ) from exc
            if "429" in err_msg or "quota" in err_msg.lower() or "rate" in err_msg.lower():
                raise LLMConfigurationError(
                    "Gemini API rate limit or quota exceeded. Please wait a moment and retry."
                ) from exc
            raise LLMConfigurationError(f"Gemini API error: {err_msg}") from exc

    @staticmethod
    def _extract_text(content) -> str:
        """Handle both plain string responses and structured content block lists."""
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts = []
            for block in content:
                if isinstance(block, str):
                    parts.append(block)
                elif isinstance(block, dict) and block.get("text"):
                    parts.append(str(block["text"]))
            return "\n".join(parts).strip()
        return str(content).strip()
