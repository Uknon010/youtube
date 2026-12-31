"""OpenAI-compatible LLM provider: one protocol, any free endpoint.

Works with anything speaking the chat-completions dialect:

* **Ollama** (``http://localhost:11434/v1``) - fully local, no key, ₹0
* **Groq free tier** (``https://api.groq.com/openai/v1``) - needs a free key
* **vLLM / llama.cpp server / LM Studio** - same dialect, localhost
* any hosted OpenAI-compatible API

Design rules honoured here:

* the key is read from config (env), never hard-coded, and never logged;
* a missing endpoint fails fast with an actionable ``ConfigError``;
* connection errors, 429s and 5xx surface as ``TransientError`` so the retry
  policy handles them; genuine 4xx (except 429) are hard failures;
* ``json_mode`` is attempted once per process and disabled for the rest of
  the run if the endpoint rejects it - prompts already demand strict JSON,
  and ``_extract_json`` recovers fenced output as a fallback.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

from app.core.config import Config
from app.core.enums import Capability
from app.core.errors import ConfigError, FactoryError, ProviderError, TransientError
from app.core.logging import get_logger
from app.core.providers.base import (
    LLMMessage,
    LLMProvider,
    LLMRequest,
    LLMResponse,
)
from app.core.providers.registry import register
from app.core.retry import DEFAULT_POLICY, run_with_retry

_logger = get_logger("scripting.openai_compat")


@register(
    Capability.LLM,
    "openai",
    description="OpenAI-compatible endpoint (Ollama/Groq/vLLM; key optional for local)",
)
@register(
    Capability.LLM,
    "openai_compat",
    description="Alias for the OpenAI-compatible endpoint provider (Ollama/Groq/vLLM)",
)
class OpenAICompatLLMProvider(LLMProvider):
    """Chat-completions client with transient-error semantics built in."""

    name = "openai"

    def __init__(self, config: Config | None = None) -> None:
        from app.core.config import get_config

        self.config = config or get_config()
        self._supports_json_mode: bool | None = None

    # ------------------------------------------------------------------ #
    def complete(self, request: LLMRequest) -> LLMResponse:
        base_url = self.config.llm.base_url.rstrip("/")
        if not base_url:
            raise ConfigError(
                "YAF_LLM_BASE_URL is empty; set it to your OpenAI-compatible "
                "endpoint (e.g. http://localhost:11434/v1 for Ollama)"
            )
        started = time.monotonic()
        payload = self._payload(request)
        status, body = self._post(base_url, payload)
        text = self._extract_text(body, status)
        elapsed = round(time.monotonic() - started, 3)
        _logger.info(
            "llm completion",
            extra={
                "model": payload.get("model") or "default",
                "messages": len(payload["messages"]),
                "seconds": elapsed,
                "json_mode": bool(payload.get("response_format")),
            },
        )
        return LLMResponse(
            text=text,
            model=str(payload.get("model") or "unknown"),
            provider=self.name,
            input_tokens=self._usage(body, "prompt_tokens"),
            output_tokens=self._usage(body, "completion_tokens"),
            latency_seconds=elapsed,
        )

    def health(self) -> tuple[bool, str]:
        base_url = self.config.llm.base_url.rstrip("/")
        if not base_url:
            return False, "YAF_LLM_BASE_URL not set"
        try:
            import requests

            response = requests.get(
                f"{base_url}/models",
                headers=self._headers(),
                timeout=min(self.config.llm.timeout_seconds, 10.0),
            )
            if response.status_code >= 500:
                return False, f"endpoint unhealthy (HTTP {response.status_code})"
            return (response.status_code < 400, f"{base_url} responded {response.status_code}")
        except Exception as exc:  # noqa: BLE001 - health probes never raise
            return False, f"endpoint unreachable: {exc}"

    # ------------------------------------------------------------------ #
    def _payload(self, request: LLMRequest) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "messages": [
                {"role": message.role, "content": message.content}
                for message in request.messages
            ],
            "temperature": max(0.0, min(request.temperature, 2.0)),
        }
        model = request.model or self.config.llm.model
        if model:
            payload["model"] = model
        if request.max_output_tokens:
            payload["max_tokens"] = int(request.max_output_tokens)
        if request.json_mode and self.config.llm.json_mode and self._supports_json_mode is not False:
            payload["response_format"] = {"type": "json_object"}
        return payload

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.config.llm.api_key:
            headers["Authorization"] = f"Bearer {self.config.llm.api_key}"
        return headers

    def _post(self, base_url: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """POST /chat/completions with retry, disabling json_mode on rejection.

        A 400 that mentions ``response_format`` means the endpoint does not
        support structured output; the request is retried once without it and
        the capability is remembered for the rest of the process.
        """

        def _call() -> tuple[int, dict[str, Any]]:
            import requests

            try:
                response = requests.post(
                    f"{base_url}/chat/completions",
                    json=payload,
                    headers=self._headers(),
                    timeout=self.config.llm.timeout_seconds,
                )
            except requests.RequestException as exc:
                raise TransientError(self.name, f"request failed: {exc}") from exc
            if response.status_code == 429:
                raise TransientError(self.name, "rate limited by endpoint")
            if response.status_code >= 500:
                raise TransientError(self.name, f"endpoint error HTTP {response.status_code}")
            if response.status_code == 400 and "response_format" in (response.text or ""):
                raise _JsonModeUnsupported(self.name, "response_format rejected by endpoint")
            if response.status_code >= 400:
                raise ProviderError(self.name, f"HTTP {response.status_code}: {response.text[:200]}")
            try:
                return response.status_code, response.json()
            except ValueError as exc:
                raise TransientError(self.name, f"invalid JSON response: {exc}") from exc

        try:
            return run_with_retry(_call, DEFAULT_POLICY, (TransientError,))
        except _JsonModeUnsupported:
            payload.pop("response_format", None)
            self._supports_json_mode = False
            _logger.warning("endpoint rejected response_format; continuing with text prompts only")
            return run_with_retry(_call, DEFAULT_POLICY, (TransientError,))

    @staticmethod
    def _extract_text(body: dict[str, Any], status: int) -> str:
        choices = body.get("choices") or []
        if not choices:
            raise ProviderError("openai", f"no choices in response (HTTP {status})")
        message = choices[0].get("message") or {}
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ProviderError("openai", "empty completion content")
        return content

    @staticmethod
    def _usage(body: dict[str, Any], key: str) -> int:
        usage = body.get("usage") or {}
        try:
            return int(usage.get(key, 0) or 0)
        except (TypeError, ValueError):
            return 0


class _JsonModeUnsupported(FactoryError):
    """Internal: endpoint rejected ``response_format``; retry without it.

    Deliberately NOT a ``TransientError``: rejection is deterministic, so the
    retry policy must not burn attempts (and sleep windows) on it.
    """


__all__ = ["OpenAICompatLLMProvider"]