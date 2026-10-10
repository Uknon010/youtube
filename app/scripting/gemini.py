"""Google Gemini Developer API adapter: the official REST surface, no new deps.

Implements the existing :class:`LLMProvider` interface exactly like the
OpenAI-compatible adapter - plain ``requests`` against Google's documented
endpoint, no SDK dependency, no billing ever touched by this code.

Endpoint contract (verified against the live API):

* ``POST {base}/models/{model}:generateContent`` with header ``x-goog-api-key``
* ``GET  {base}/models`` and ``GET {base}/models/{model}`` for availability
* body: ``contents`` (role ``user``/``model``), ``systemInstruction``,
  ``generationConfig`` (``temperature``, ``responseMimeType`` for JSON)

Honesty rules specific to Gemini:

* The **free tier** is enforced by Google per project; this code never
  claims a quota, only *verifies model availability* through the models
  endpoint when a key is present.
* The API key comes from the environment (``GEMINI_API_KEY`` or
  ``YAF_LLM_API_KEY``), is sent in a header only, and is never logged.
* ``responseMimeType: application/json`` is attempted per process and
  disabled for the rest of the run if a model rejects it - prompts already
  demand strict JSON and ``_extract_json`` recovers wrapped output.
"""

from __future__ import annotations

import time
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

_logger = get_logger("scripting.gemini")

DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
_DEFAULT_TIMEOUT = 120.0
_MAX_MODEL_HINTS = 8


@register(
    Capability.LLM,
    "gemini",
    description="Google Gemini Developer API (free-tier eligible; key from AI Studio)",
)
class GeminiLLMProvider(LLMProvider):
    """Gemini generateContent client with transient-error semantics."""

    name = "gemini"

    def __init__(self, config: Config | None = None) -> None:
        from app.core.config import get_config

        self.config = config or get_config()
        self._supports_json_mode: bool | None = None

    # ------------------------------------------------------------------ #
    @property
    def base_url(self) -> str:
        return (self.config.llm.base_url or DEFAULT_BASE_URL).rstrip("/")

    @property
    def model(self) -> str:
        return self.config.llm.model.strip()

    # ------------------------------------------------------------------ #
    def complete(self, request: LLMRequest) -> LLMResponse:
        api_key = self.config.llm.api_key
        if not api_key:
            raise ConfigError(
                "Gemini requires an API key: set GEMINI_API_KEY (or YAF_LLM_API_KEY) "
                "in the environment. Create one free at aistudio.google.com/apikey - "
                "no credit card is needed for the key itself."
            )
        model = request.model or self.model
        if not model:
            raise ConfigError(
                "No Gemini model configured: set YAF_LLM_MODEL "
                "(run 'python main.py doctor' to list available models)."
            )

        started = time.monotonic()
        payload = self._payload(request)
        body = self._generate(model, api_key, payload)
        text = self._extract_text(body)
        elapsed = round(time.monotonic() - started, 3)
        usage = body.get("usageMetadata") or {}
        _logger.info(
            "gemini completion",
            extra={
                "model": model,
                "messages": len(payload.get("contents", [])),
                "seconds": elapsed,
                "json_mode": bool((payload.get("generationConfig") or {}).get("responseMimeType")),
                "output_tokens": usage.get("candidatesTokenCount", 0),
            },
        )
        return LLMResponse(
            text=text,
            model=model,
            provider=self.name,
            input_tokens=int(usage.get("promptTokenCount", 0) or 0),
            output_tokens=int(usage.get("candidatesTokenCount", 0) or 0),
            latency_seconds=elapsed,
        )

    # ------------------------------------------------------------------ #
    def list_models(self) -> tuple[str, ...]:
        """Model ids the key can see (availability check, never a quota claim)."""
        api_key = self.config.llm.api_key
        if not api_key:
            return ()
        status, body = self._get(f"{self.base_url}/models", api_key)
        if status >= 400:
            return ()
        models = []
        for entry in body.get("models", []):
            name = str(entry.get("name", "")).removeprefix("models/")
            if name:
                models.append(name)
        return tuple(models)

    def health(self) -> tuple[bool, str]:
        """Key validity + configured-model availability (free tier is Google-enforced)."""
        api_key = self.config.llm.api_key
        if not api_key:
            return False, "GEMINI_API_KEY not set (create one free at aistudio.google.com/apikey)"
        status, body = self._get(f"{self.base_url}/models", api_key)
        if status == 403 or status == 401:
            return False, f"key rejected (HTTP {status})"
        if status >= 400:
            return False, f"endpoint error HTTP {status}"
        if not self.model:
            return True, "key valid; no model pinned (set YAF_LLM_MODEL to select one)"
        if self.model in self.list_models():
            return True, f"model {self.model} available to this key"
        return False, f"model {self.model!r} not available to this key"

    # ------------------------------------------------------------------ #
    def _payload(self, request: LLMRequest) -> dict[str, Any]:
        system_parts = [m.content for m in request.messages if m.role == "system"]
        contents = [
            {"role": "model" if m.role == "assistant" else "user", "parts": [{"text": m.content}]}
            for m in request.messages
            if m.role != "system"
        ]
        generation_config: dict[str, Any] = {
            "temperature": max(0.0, min(request.temperature, 2.0)),
        }
        if request.max_output_tokens:
            generation_config["maxOutputTokens"] = int(request.max_output_tokens)
        if request.json_mode and self.config.llm.json_mode and self._supports_json_mode is not False:
            generation_config["responseMimeType"] = "application/json"
        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": generation_config,
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}
        return payload

    # ------------------------------------------------------------------ #
    def _generate(self, model: str, api_key: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}/models/{model}:generateContent"

        def _call() -> dict[str, Any]:
            import requests

            try:
                response = requests.post(
                    url,
                    json=payload,
                    headers=self._headers(api_key),
                    timeout=max(5.0, self.config.llm.timeout_seconds or _DEFAULT_TIMEOUT),
                )
            except requests.RequestException as exc:
                raise TransientError(self.name, f"request failed: {exc}") from exc
            if response.status_code == 429:
                retry_after = _retry_after_seconds(response.headers)
                raise TransientError(self.name, "rate limited (free-tier quota enforced by Google)")
            if response.status_code >= 500:
                raise TransientError(self.name, f"endpoint error HTTP {response.status_code}")
            if response.status_code == 400 and _rejects_json_mode(response.text or ""):
                raise _JsonModeUnsupported(self.name, "model rejected responseMimeType")
            if response.status_code >= 400:
                raise ProviderError(self.name, f"HTTP {response.status_code}: {_excerpt(response.text)}")
            try:
                return response.json()
            except ValueError as exc:
                raise TransientError(self.name, f"invalid JSON response: {exc}") from exc

        try:
            return run_with_retry(_call, DEFAULT_POLICY, (TransientError,))
        except _JsonModeUnsupported:
            payload["generationConfig"].pop("responseMimeType", None)
            self._supports_json_mode = False
            _logger.warning("model rejected responseMimeType; continuing with prompt-only JSON")
            return run_with_retry(_call, DEFAULT_POLICY, (TransientError,))

    def _get(self, url: str, api_key: str) -> tuple[int, dict[str, Any]]:
        import requests

        try:
            response = requests.get(
                url,
                headers=self._headers(api_key),
                timeout=min(30.0, max(5.0, self.config.llm.timeout_seconds or _DEFAULT_TIMEOUT)),
            )
        except requests.RequestException as exc:
            return 0, {"error": str(exc)}
        try:
            return response.status_code, response.json()
        except ValueError:
            return response.status_code, {}

    @staticmethod
    def _headers(api_key: str) -> dict[str, str]:
        return {"Content-Type": "application/json", "x-goog-api-key": api_key}

    @staticmethod
    def _extract_text(body: dict[str, Any]) -> str:
        candidates = body.get("candidates") or []
        if not candidates:
            reason = body.get("promptFeedback", {}).get("blockReason", "no candidates returned")
            raise ProviderError("gemini", f"no candidates in response ({reason})")
        candidate = candidates[0]
        parts = (candidate.get("content") or {}).get("parts") or []
        text = "".join(str(part.get("text", "")) for part in parts).strip()
        if not text:
            finish = candidate.get("finishReason", "UNKNOWN")
            raise ProviderError("gemini", f"empty completion (finishReason={finish})")
        return text


class _JsonModeUnsupported(FactoryError):
    """Internal: model rejected ``responseMimeType``; retry without it.

    Deliberately NOT a ``TransientError``: rejection is deterministic, so the
    retry policy must not burn attempts (and sleep windows) on it.
    """


def _rejects_json_mode(body: str) -> bool:
    lowered = body.lower()
    return "responsemimetype" in lowered or "response_mime_type" in lowered


def _retry_after_seconds(headers: Any) -> float | None:
    try:
        raw = headers.get("Retry-After") if hasattr(headers, "get") else None
        return float(raw) if raw else None
    except (TypeError, ValueError):
        return None


def _excerpt(text: str, limit: int = 200) -> str:
    return " ".join((text or "").split())[:limit]


__all__ = ["GeminiLLMProvider", "DEFAULT_BASE_URL"]