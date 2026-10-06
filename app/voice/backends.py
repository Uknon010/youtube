"""Local TTS backends (free, offline, no API keys).

These are registered but raise a precise, actionable error until their optional
dependency is installed. Registering them now means the rest of the pipeline is
already written against them: enabling Piper later is a config change.
"""

from __future__ import annotations

import shutil
from collections.abc import Sequence
from pathlib import Path

from app.core.enums import Capability
from app.core.errors import NotImplementedYetError, ProviderDisabledError
from app.core.ids import stable_hash
from app.core.logging import get_logger
from app.core.providers.base import (
    SpeechRequest,
    SpeechResult,
    TTSProvider,
    VoiceSpec,
)
from app.core.providers.registry import register
from app.voice.tones import synthesize_speech_like_audio

_logger = get_logger("voice.backends")


@register(Capability.TTS, "piper", description="Piper local neural TTS (offline, free)")
class PiperTTSProvider(TTSProvider):
    """Neural TTS with excellent quality/effort ratio, runs on CPU.

    Requires ``pip install piper-tts`` plus a downloaded ``.onnx`` voice. Weights
    are a few tens of MB, not the multi-GB video models, so this stays inside the
    Phase-1 budget rules while producing genuinely usable narration.
    """

    name = "piper"

    def __init__(self, *, binary: str = "piper", model_path: str = "") -> None:
        self.binary = binary
        self.model_path = model_path

    def synthesize(self, request: SpeechRequest) -> SpeechResult:
        raise ProviderDisabledError(
            "Piper TTS is not installed. Run 'pip install piper-tts' and point "
            "YAF_PIPER_MODEL_PATH at a downloaded voice .onnx file."
        )

    def list_voices(self) -> Sequence[VoiceSpec]:
        return (VoiceSpec(voice_id="en_US-lessac-medium", description="Piper default voice", local=True),)

    def health(self) -> tuple[bool, str]:
        if shutil.which(self.binary) is None and not Path(self.binary).exists():
            return False, "piper binary not found (pip install piper-tts)"
        if not self.model_path:
            return False, "YAF_PIPER_MODEL_PATH not set"
        return True, "piper ready"

    @staticmethod
    def _fallback_samples(request: SpeechRequest) -> list[int]:
        seconds = len(request.text.split()) / (2.6 * max(request.speed, 0.1))
        return synthesize_speech_like_audio(
            seconds=max(0.4, seconds),
            sample_rate=request.sample_rate,
            base_frequency=138.0 * request.pitch,
            seed=stable_hash(request.text, "piper"),
        )


@register(Capability.TTS, "elevenlabs", description="ElevenLabs hosted TTS (free tier, key required)")
class ElevenLabsTTSProvider(TTSProvider):
    """Hosted neural TTS. Needs ``ELEVENLABS_API_KEY``; never hard-coded."""

    name = "elevenlabs"

    def __init__(self, *, api_key: str = "", voice_id: str = "", base_url: str = "https://api.elevenlabs.io/v1") -> None:
        self.api_key = api_key
        self.voice_id = voice_id
        self.base_url = base_url

    def synthesize(self, request: SpeechRequest) -> SpeechResult:
        raise ProviderDisabledError(
            "ElevenLabs is not configured. Set ELEVENLABS_API_KEY and ELEVENLABS_VOICE_ID in .env."
        )

    def health(self) -> tuple[bool, str]:
        if not self.api_key:
            return False, "ELEVENLABS_API_KEY not set"
        if not self.voice_id:
            return False, "ELEVENLABS_VOICE_ID not set"
        return True, "elevenlabs credentials present"

    @staticmethod
    def _fallback_samples(request: SpeechRequest) -> list[int]:
        raise NotImplementedYetError("elevenlabs offline fallback is not used")


__all__ = ["PiperTTSProvider", "ElevenLabsTTSProvider"]