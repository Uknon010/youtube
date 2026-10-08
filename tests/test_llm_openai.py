"""Hermetic tests for the OpenAI-compatible LLM provider.

No network: ``requests.post`` is monkeypatched with canned responses covering
success, JSON-mode fallback, rate limits, server errors, hard 4xx, connection
failure, and health probing.
"""

from __future__ import annotations

import json

_json_dumps = json.dumps
from pathlib import Path

import pytest

import app.scripting.openai_compat as oc
from app.core.errors import ConfigError, ProviderError, TransientError
from app.core.providers.base import LLMMessage, LLMProvider, LLMRequest
from app.core.providers.registry import get_typed
from app.scripting.prompts import LLMScript


class _Response:
    def __init__(self, status_code: int, body: dict | None = None, text: str = "") -> None:
        self.status_code = status_code
        self._body = body or {}
        self.text = text or json.dumps(self._body)

    def json(self) -> dict:
        if self._body is None:
            raise ValueError("not json")
        return self._body


def _completion(content: str, **extra: object) -> dict:
    return {
        "choices": [{"message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 7},
        **extra,
    }


def _provider(config) -> "oc.OpenAICompatLLMProvider":
    config.llm.base_url = "http://llm.test/v1"
    config.llm.model = "test-model"
    config.llm.api_key = "test-key-do-not-log"
    provider = oc.OpenAICompatLLMProvider(config)
    return provider


def _request(**overrides: object) -> LLMRequest:
    return LLMRequest(
        messages=[LLMMessage(role="user", content="say hi")],
        temperature=0.5,
        **overrides,  # type: ignore[arg-type]
    )


def test_complete_posts_chat_completions_and_parses_text(config, monkeypatch) -> None:
    provider = _provider(config)
    seen: dict[str, object] = {}

    def fake_post(url, json=None, headers=None, timeout=None):
        seen.update(url=url, payload=json, headers=headers, timeout=timeout)
        return _Response(200, _completion("hello there"))

    monkeypatch.setattr("requests.post", fake_post)
    result = provider.complete(_request())

    assert result.text == "hello there"
    assert result.provider == "openai"
    assert result.model == "test-model"
    assert result.input_tokens == 11 and result.output_tokens == 7
    assert seen["url"] == "http://llm.test/v1/chat/completions"
    payload = seen["payload"]
    assert payload["model"] == "test-model"
    assert payload["messages"][0]["role"] == "user"
    assert seen["headers"]["Authorization"] == "Bearer test-key-do-not-log"


def test_json_mode_sent_when_enabled_and_supported(config, monkeypatch) -> None:
    provider = _provider(config)
    formats: list[object] = []

    def fake_post(url, json=None, headers=None, timeout=None):
        formats.append((json or {}).get("response_format"))
        return _Response(200, _completion("{}"))

    monkeypatch.setattr("requests.post", fake_post)
    provider.complete(_request(json_mode=True))
    assert formats[-1] == {"type": "json_object"}


def test_json_mode_falls_back_after_rejection(config, monkeypatch) -> None:
    provider = _provider(config)
    calls: list[dict] = []

    def fake_post(url, json=None, headers=None, timeout=None):
        calls.append(json or {})
        if "response_format" in (json or {}):
            return _Response(400, text='{"error": "response_format not supported"}')
        return _Response(200, _completion('{"ok": true}'))

    monkeypatch.setattr("requests.post", fake_post)
    result = provider.complete(_request(json_mode=True))
    assert result.text == '{"ok": true}'
    assert len(calls) == 2, "must retry once without response_format"
    assert "response_format" not in calls[-1]
    assert provider._supports_json_mode is False
    provider.complete(_request(json_mode=True))
    assert len(calls) == 3, "capability must be remembered, not re-probed"


def test_structured_validates_payload_schema(config, monkeypatch) -> None:
    provider = _provider(config)
    script_json = {
        "topic": "local llms",
        "title_working": "local llms",
        "hook": "nobody runs this locally",
        "beats": [
            {"label": "hook", "narration": "hook line here", "approx_seconds": 3.0},
            {"label": "core_1", "narration": "core idea one", "approx_seconds": 5.0},
        ],
        "target_duration_seconds": 45.0,
    }

    monkeypatch.setattr(
        "requests.post",
        lambda url, json=None, headers=None, timeout=None: _Response(
            200, _completion(_json_dumps(script_json))
        ),
    )
    llm = get_typed("llm", "openai", LLMProvider)
    llm.config = config  # type: ignore[attr-defined]
    script = llm.structured(_request(json_mode=True), LLMScript)
    assert isinstance(script, LLMScript)
    assert script.topic == "local llms"
    assert len(script.beats) == 2


def test_rate_limit_and_server_errors_are_transient(config, monkeypatch) -> None:
    provider = _provider(config)
    monkeypatch.setattr(
        "requests.post",
        lambda url, json=None, headers=None, timeout=None: _Response(429, text="slow down"),
    )
    with pytest.raises(TransientError):
        provider.complete(_request())

    monkeypatch.setattr(
        "requests.post",
        lambda url, json=None, headers=None, timeout=None: _Response(503, text="down"),
    )
    with pytest.raises(TransientError):
        provider.complete(_request())


def test_hard_4xx_is_provider_error_not_transient(config, monkeypatch) -> None:
    provider = _provider(config)
    monkeypatch.setattr(
        "requests.post",
        lambda url, json=None, headers=None, timeout=None: _Response(401, text="bad key"),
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


def test_missing_base_url_fails_fast(config, monkeypatch) -> None:
    config.llm.base_url = ""
    provider = oc.OpenAICompatLLMProvider(config)
    with pytest.raises(ConfigError, match="YAF_LLM_BASE_URL"):
        provider.complete(_request())


def test_health_probe_reports_endpoint_state(config, monkeypatch) -> None:
    provider = _provider(config)
    monkeypatch.setattr(
        "requests.get",
        lambda url, headers=None, timeout=None: _Response(200, {"data": []}),
    )
    ok, message = provider.health()
    assert ok and "200" in message

    def boom(url, headers=None, timeout=None):
        raise RuntimeError("no route")

    monkeypatch.setattr("requests.get", boom)
    ok, message = provider.health()
    assert not ok and "unreachable" in message


def test_empty_completion_is_rejected(config, monkeypatch) -> None:
    provider = _provider(config)
    monkeypatch.setattr(
        "requests.post",
        lambda url, json=None, headers=None, timeout=None: _Response(
            200, {"choices": [{"message": {"content": ""}}]}
        ),
    )
    with pytest.raises(ProviderError, match="empty completion"):
        provider.complete(_request())


def test_api_key_never_logged(config, monkeypatch, capsys) -> None:
    provider = _provider(config)
    monkeypatch.setattr(
        "requests.post",
        lambda url, json=None, headers=None, timeout=None: _Response(200, _completion("ok")),
    )
    provider.complete(_request())
    captured = capsys.readouterr().err + capsys.readouterr().out
    assert "test-key-do-not-log" not in captured


def test_registry_selects_openai_provider(config) -> None:
    from app.core.providers.registry import clear_instances

    clear_instances()
    config.providers.llm = "openai"
    config.llm.base_url = "http://llm.test/v1"
    from app.core.config import set_config

    set_config(config)
    provider = get_typed("llm", "openai", LLMProvider)
    assert isinstance(provider, oc.OpenAICompatLLMProvider)