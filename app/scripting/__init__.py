"""Script generation stage (prompts, schemas, LLM mock)."""

from __future__ import annotations

from app.scripting.generator import ScriptGenerator, build_script_generator, discover_topics
from app.scripting.llm_mock import MockLLMProvider
from app.scripting.gemini import GeminiLLMProvider
from app.scripting.openai_compat import OpenAICompatLLMProvider

__all__ = [
    "GeminiLLMProvider",
    "MockLLMProvider",
    "OpenAICompatLLMProvider",
    "ScriptGenerator",
    "build_script_generator",
    "discover_topics",
]