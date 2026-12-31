"""Voice stage: TTS providers and the narration service."""

from __future__ import annotations

from app.voice.backends import ElevenLabsTTSProvider, KokoroTTSProvider
from app.voice.kokoro_tts import build_kokoro, word_timestamps_from_timings
from app.voice.mock_tts import MockTTSProvider, estimate_duration
from app.voice.piper_tts import PiperTTSProvider
from app.voice.service import VoiceService, build_voice_service
from app.voice.tones import synthesize_speech_like_audio, synthesize_tone_bed

__all__ = [
    "ElevenLabsTTSProvider",
    "KokoroTTSProvider",
    "MockTTSProvider",
    "PiperTTSProvider",
    "VoiceService",
    "build_kokoro",
    "build_voice_service",
    "estimate_duration",
    "synthesize_speech_like_audio",
    "synthesize_tone_bed",
    "word_timestamps_from_timings",
]