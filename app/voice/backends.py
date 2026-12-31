"""Hosted TTS backends (unsupported without a key).

ElevenLabs is disabled by default in Phase 1 because the free tier has variable
quotas and (critically) a network dependency. Piper is offline-by-default in
``app/voice/piper_tts.py`` and Kokoro-82M is implemented in
``app/voice/kokoro_tts.py``.
"""

from __future__ import annotations

from collections.abc import Sequence

from app.core.enums import Capability
from app.core.errors import NotImplementedYetError
from app.core.logging import get_logger
from app.core.providers.base import (
    SpeechRequest,
    SpeechResult,
    TTSProvider,
    VoiceSpec,
)
from app.core.providers.registry import register

from app.voice import kokoro_tts as _kokoro_tts  # noqa: F401 - registers the kokoro TTS provider
from app.voice.kokoro_tts import KokoroTTSProvider, build_kokoro

_logger = get_logger("voice.backends")

_NOT_IMPLEMENTED = NotImplementedYetError


__all__: list[str] = ["KokoroTTSProvider", "build_kokoro"]


@register(Capability.TTS, "elevenlabs", description="ElevenLabs hosted TTS (free tier, needs key)")
class ElevenLabsTTSProvider(TTSProvider):
    """Hosted neural TTS. Needs ``YAF_ELEVENLABS_API_KEY``; no secret in code."""

    name = "elevenlabs"

    def __init__(self, *, api_key: str = "", voice_id: str = "", base_url: str = "https://api.elevenlabs.io/v1") -> None:
        self.api_key = api_key
        self.voice_id = voice_id
        self.base_url = base_url
        self._logger = _logger

    def synthesize(self, request: SpeechRequest) -> SpeechResult:
        raise _NOT_IMPLEMENTED(
            "ElevenLabs needs a network + token. Implement the POST to "
            f"{self.base_url}/text-to-speech/{self.voice_id} in Phase 2."
        )

    def health(self) -> tuple[bool, str]:
        return (bool(self.api_key), f"token present" if self.api_key else "set YAF_ELEVENLABS_API_KEY")

    def list_voices(self) -> Sequence[VoiceSpec]:
        return ()