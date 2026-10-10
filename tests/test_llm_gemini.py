"""Hermetic tests for the Gemini Developer API adapter.

No network: ``requests.post``/``requests.get`` are monkeypatched with canned
Google-shaped responses. Integration smoke tests live at the bottom and skip
honestly when GEMINI_API_KEY is not supplied.
"""

from __future__ import annotations

import os

import pytest

import app.scripting.gemini as gem
from app.core.errors import ConfigError, ProviderError, TransientError
from app.core.providers.base import LLMMessage, LLMProvider, LLMRequest
from app.core.providers.registry import get_typed
from app.scripting.prompts import LLMScript


class _Response:
    def __init__(self, status_code: int, body: dict | None = None, text: str = "", headers: dict | None = None) -> None:
        self.status_code = status_code
        self._body = body
        self.text = text or ("" if body is None else str(body))
        self.headers = headers or {}

    def json(self) -> dict:
        if self._body is None:
            raise ValueError("not json")
        return self._body


def _gemini_response(text: str, **extra: object) -> dict:
    return {
        "candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 13, "candidatesTokenCount": 9},
        **extra,
    }


def _provider(config, model: str = "gemini-test-flash") -> "gem.GeminiLLMProvider":
    config.llm.api_key = "test-key-do-not-log"
    config.llm.model = model
    config.llm.base_url = "https://gemini.test/v1beta"
    return gem.GeminiLLMProvider(config)


def _request(**overrides: object) -> LLMRequest:
    return LLMRequest(
        messages=[
            LLMMessage(role="system", content="be brief"),
            LLMMessage(role="user", content="say hi"),
            LLMMessage(role="assistant", content="hi"),
            LLMMessage(role="user", content="again"),
        ],
        temperature=0.5,
        **overrides,  # type: ignore[arg-type]
    )


# --------------------------------------------------------------------------- #
# request shape + success path
# --------------------------------------------------------------------------- #
def test_complete_posts_generate_content_with_roles_and_system(config, monkeypatch) -> None:
    provider = _provider(config)
    seen: dict[str, object] = {}

    def fake_post(url, json=None, headers=None, timeout=None):
        seen.update(url=url, payload=json, headers=headers, timeout=timeout)
        return _Response(200, _gemini_response("hello from gemini"))

    monkeypatch.setattr("requests.post", fake_post)
    result = provider.complete(_request())

    assert seen["url"] == "https://gemini.test/v1beta/models/gemini-test-flash:generateContent"
    payload = seen["payload"]
    assert payload["systemInstruction"]["parts"][0]["text"] == "be brief"
    roles = [c["role"] for c in payload["contents"]]
    assert roles == ["user", "model", "user"], "assistant must map to Gemini's 'model' role"
    assert payload["generationConfig"]["temperature"] == 0.5
    assert seen["headers"]["x-goog-api-key"] == "test-key-do-not-log"
    assert result.text == "hello from gemini"
    assert result.provider == "gemini"
    assert result.input_tokens == 13 and result.output_tokens == 9


def test_json_mode_sets_response_mime_type(config, monkeypatch) -> None:
    provider = _provider(config)
    mimes: list[object] = []

    def fake_post(url, json=None, headers=None, timeout=None):
        mimes.append((json or {}).get("generationConfig", {}).get("responseMimeType"))
        return _Response(200, _gemini_response('{"ok": true}'))

    monkeypatch.setattr("requests.post", fake_post)
    provider.complete(_request(json_mode=True))
    assert mimes[-1] == "application/json"


def test_json_mode_falls_back_after_rejection(config, monkeypatch) -> None:
    provider = _provider(config)
    calls: list[dict] = []

    def fake_post(url, json=None, headers=None, timeout=None):
        calls.append(json or {})
        if (json or {}).get("generationConfig", {}).get("responseMimeType"):
            return _Response(400, text='{"error": "responseMimeType not supported for this model"}')
        return _Response(200, _gemini_response('{"ok": true}'))

    monkeypatch.setattr("requests.post", fake_post)
    result = provider.complete(_request(json_mode=True))
    assert result.text == '{"ok": true}'
    assert len(calls) == 2, "must retry exactly once without responseMimeType"
    assert "responseMimeType" not in calls[-1]["generationConfig"]
    assert provider._supports_json_mode is False
    provider.complete(_request(json_mode=True))
    assert len(calls) == 3, "capability must be remembered, not re-probed"


def test_structured_validates_schema(config, monkeypatch) -> None:
    provider = _provider(config)
    script_json = {
        "topic": "gemini integration",
        "title_working": "gemini integration",
        "hook": "gemini writes the script now",
        "beats": [
            {"label": "hook", "narration": "gemini wrote this hook", "approx_seconds": 3.0},
            {"label": "core_1", "narration": "and this beat", "approx_seconds": 5.0},
        ],
        "target_duration_seconds": 45.0,
    }
    monkeypatch.setattr(
        "requests.post",
        lambda url, json=None, headers=None, timeout=None: _Response(
            200, _gemini_response(str(script_json).replace("'", '"'))
        ),
    )
    parsed = provider.structured(_request(json_mode=True), LLMScript)
    assert isinstance(parsed, LLMScript)
    assert parsed.topic == "gemini integration"


def test_multi_part_text_is_joined(config, monkeypatch) -> None:
    provider = _provider(config)
    body = _gemini_response("ignored") | {
        "candidates": [{
            "content": {"parts": [{"text": "part one "}, {"text": "part two"}]},
            "finishReason": "STOP",
        }]
    }
    monkeypatch.setattr("requests.post", lambda url, json=None, headers=None, timeout=None: _Response(200, body))
    assert provider.complete(_request()).text == "part one part two"


# --------------------------------------------------------------------------- #
# error semantics
# --------------------------------------------------------------------------- #
def test_rate_limit_and_5xx_are_transient(config, monkeypatch) -> None:
    provider = _provider(config)
    monkeypatch.setattr(
        "requests.post",
        lambda url, json=None, headers=None, timeout=None: _Response(429, text="quota"),
    )
    with pytest.raises(TransientError, match="rate limited"):
        provider.complete(_request())
    monkeypatch.setattr(
        "requests.post",
        lambda url, json=None, headers=None, timeout=None: _Response(503, text="down"),
    )
    with pytest.raises(TransientError):
        provider.complete(_request())


def test_hard_4xx_is_provider_error(config, monkeypatch) -> None:
    provider = _provider(config)
    monkeypatch.setattr(
        "requests.post",
        lambda url, json=None, headers=None, timeout=None: _Response(401, text="API key not valid"),
    )
    with pytest.raises(ProviderError):
        provider.complete(_request())


def test_connection_failure_is_transient(config, monkeypatch) -> None:
    provider = _provider(config)

    def boom(url, json=None, headers=None, timeout=None):
        import requests

        raise requests.ConnectionError("refused")

    monkeypatch.setattr("requests.post", boom)
    with pytest.raises(TransientError):
        provider.complete(_request())


def test_blocked_prompt_reports_block_reason(config, monkeypatch) -> None:
    provider = _provider(config)
    body = {"candidates": [], "promptFeedback": {"blockReason": "SAFETY"}}
    monkeypatch.setattr(
        "requests.post", lambda url, json=None, headers=None, timeout=None: _Response(200, body)
    )
    with pytest.raises(ProviderError, match="SAFETY"):
        provider.complete(_request())


def test_empty_completion_reports_finish_reason(config, monkeypatch) -> None:
    provider = _provider(config)
    body = {"candidates": [{"content": {"parts": []}, "finishReason": "MAX_TOKENS"}]}
    monkeypatch.setattr(
        "requests.post", lambda url, json=None, headers=None, timeout=None: _Response(200, body)
    )
    with pytest.raises(ProviderError, match="MAX_TOKENS"):
        provider.complete(_request())


def test_missing_key_fails_fast_with_instructions(config, monkeypatch) -> None:
    config.llm.api_key = ""
    provider = gem.GeminiLLMProvider(config)
    with pytest.raises(ConfigError, match="GEMINI_API_KEY"):
        provider.complete(_request())


def test_missing_model_fails_fast(config, monkeypatch) -> None:
    provider = _provider(config, model="")
    with pytest.raises(ConfigError, match="YAF_LLM_MODEL"):
        provider.complete(_request())


def test_api_key_never_logged(config, monkeypatch, capsys) -> None:
    provider = _provider(config)
    monkeypatch.setattr(
        "requests.post",
        lambda url, json=None, headers=None, timeout=None: _Response(200, _gemini_response("ok")),
    )
    provider.complete(_request())
    captured = capsys.readouterr().err + capsys.readouterr().out
    assert "test-key-do-not-log" not in captured


# --------------------------------------------------------------------------- #
# availability (never a quota claim)
# --------------------------------------------------------------------------- #
def test_list_models_parses_google_names(config, monkeypatch) -> None:
    provider = _provider(config)
    body = {"models": [{"name": "models/gemini-2.5-flash"}, {"name": "models/gemini-2.5-pro"}]}
    monkeypatch.setattr("requests.get", lambda url, headers=None, timeout=None: _Response(200, body))
    assert provider.list_models() == ("gemini-2.5-flash", "gemini-2.5-pro")


def test_health_without_key_is_actionable(config) -> None:
    config.llm.api_key = ""
    provider = gem.GeminiLLMProvider(config)
    ok, message = provider.health()
    assert not ok and "GEMINI_API_KEY" in message


def test_health_checks_configured_model_availability(config, monkeypatch) -> None:
    provider = _provider(config, model="gemini-2.5-flash")
    body = {"models": [{"name": "models/gemini-2.5-flash"}, {"name": "models/other"}]}
    monkeypatch.setattr("requests.get", lambda url, headers=None, timeout=None: _Response(200, body))
    ok, message = provider.health()
    assert ok and "available" in message

    provider_missing = _provider(config, model="gemini-nonexistent")
    monkeypatch.setattr("requests.get", lambda url, headers=None, timeout=None: _Response(200, body))
    ok, message = provider_missing.health()
    assert not ok and "not available" in message


def test_health_reports_rejected_key(config, monkeypatch) -> None:
    provider = _provider(config)
    monkeypatch.setattr(
        "requests.get", lambda url, headers=None, timeout=None: _Response(403, text="forbidden")
    )
    ok, message = provider.health()
    assert not ok and "403" in message


def test_default_base_url_is_googles_official_endpoint(config) -> None:
    config.llm.api_key = "k"
    config.llm.base_url = ""
    provider = gem.GeminiLLMProvider(config)
    assert provider.base_url == gem.DEFAULT_BASE_URL
    assert "generativelanguage.googleapis.com" in provider.base_url


# --------------------------------------------------------------------------- #
# registry + config integration
# --------------------------------------------------------------------------- #
def test_registry_selects_gemini_provider(config) -> None:
    from app.core.config import set_config
    from app.core.providers.registry import clear_instances

    clear_instances()
    config.providers.llm = "gemini"
    config.llm.api_key = "registry-key"
    set_config(config)
    provider = get_typed("llm", "gemini", LLMProvider)
    assert isinstance(provider, gem.GeminiLLMProvider)
    assert provider.config is config


# --------------------------------------------------------------------------- #
# integration smoke tests - run ONLY with an explicitly supplied key
# --------------------------------------------------------------------------- #
_GEMINI_KEY = os.environ.get("GEMINI_API_KEY", "").strip()


@pytest.mark.skipif(not _GEMINI_KEY, reason="GEMINI_API_KEY not supplied; skipping live smoke test")
def test_live_gemini_health_and_completion(config) -> None:
    """Live smoke: key validity, model availability, one real completion."""
    from app.core.config import set_config

    config.providers.llm = "gemini"
    config.llm.api_key = _GEMINI_KEY
    config.llm.base_url = ""
    model = config.llm.model or "gemini-2.5-flash"
    config.llm.model = model
    set_config(config)
    provider = gem.GeminiLLMProvider(config)

    ok, message = provider.health()
    assert ok, f"health failed: {message}"
    assert model in provider.list_models(), f"configured model {model} not available"

    result = provider.complete(
        LLMRequest(
            messages=[LLMMessage(role="user", content="Reply with the single word: ready")],
            temperature=0.0,
            max_output_tokens=16,
        )
    )
    assert result.text.strip()
    assert result.provider == "gemini"
    assert result.model == model
    assert result.input_tokens > 0 and result.output_tokens > 0