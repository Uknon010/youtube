"""Voice stage: TTS providers and the narration service."""

from __future__ import annotations

from app.voice.backends import ElevenLabsTTSProvider
from app.voice.mock_tts import MockTTSProvider, estimate_duration
from app.voice.piper_tts import PiperTTSProvider
from app.voice.service import VoiceService, build_voice_service
from app.voice.tones import synthesize_speech_like_audio, synthesize_tone_bed

__all__ = [
    "ElevenLabsTTSProvider",
    "MockTTSProvider",
    "PiperTTSProvider",
    "VoiceService",
    "build_voice_service",
    "estimate_duration",
    "synthesize_speech_like_audio",
    "synthesize_tone_bed",
]