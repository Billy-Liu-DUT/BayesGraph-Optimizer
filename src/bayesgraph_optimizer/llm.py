"""LLM client integrations."""

from __future__ import annotations

import json
import os
from typing import Any


class LLMConfigurationError(RuntimeError):
    """Raised when an LLM backend is unavailable or not configured."""


class GeminiClient:
    """Small Gemini JSON client used by the LLM-guided runner."""

    def __init__(self, model_name: str = "gemini-2.5-pro", api_key: str | None = None, api_key_env: str = "GEMINI_API_KEY"):
        self.model_name = model_name
        self.api_key = api_key or os.getenv(api_key_env)
        self.api_key_env = api_key_env
        if not self.api_key:
            raise LLMConfigurationError(f"Missing Gemini API key. Set {api_key_env} or pass api_key explicitly.")
        try:
            import google.generativeai as genai
        except ImportError as exc:
            raise LLMConfigurationError("Install the optional LLM dependency with: pip install bayesgraph-optimizer[llm]") from exc
        genai.configure(api_key=self.api_key)
        self._model = genai.GenerativeModel(model_name)

    def ask_json(self, prompt: str) -> dict[str, Any]:
        """Send a prompt and parse the model response as JSON."""

        response = self._model.generate_content(prompt)
        text = getattr(response, "text", "")
        try:
            return _parse_json_response(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Gemini returned non-JSON content: {text}") from exc


def _parse_json_response(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if "```json" in cleaned:
        cleaned = cleaned.split("```json", 1)[1].split("```", 1)[0].strip()
    elif "```" in cleaned:
        cleaned = cleaned.split("```", 1)[1].split("```", 1)[0].strip()
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("LLM response JSON must be an object.")
    return parsed
