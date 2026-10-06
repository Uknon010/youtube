"""Offline mock TTS.

Produces real, playable audio of the correct duration without any model weights,
so that the mixer, loudness normalisation, muxing and quality checks can all be
exercised on a CPU-only machine for free.

The waveform is a formant-ish buzz modulated at a speech-like syllable rate. It is
deliberately *not* speech: its only job is to occupy the timeline with
representative dynamics (crest factor, RMS) so mixing decisions stay honest.
"""

from __future__ import annotations

import math
import struct
import wave
from collections.abc import Sequence
from pathlib import Path

from app.core.enums import Capability
from app.core.logging import get_logger
from app.core.providers.base import (
    SpeechRequest,
    SpeechResult,
    TTSProvider,
    VoiceSpec,
)
from app.core.providers.registry import register
from app.voice.tones import synthesize_speech_like_audio

_logger = get_logger("voice.mock")

WORDS_PER_SECOND = 2.6


@register(Capability.TTS, "mock", description="Offline synthetic audio, correct duration")
class MockTTSProvider(TTSProvider):
    """Deterministic pseudo-speech audio."""

    name = "mock"

    def __init__(self, *, base_frequency: float = 138.0) -> None:
        self.base_frequency = base_frequency

    def synthesize(self, request: SpeechRequest) -> SpeechResult:
        seconds = max(0.4, estimate_duration(request.text, request.speed))
        sample_rate = request.sample_rate
        samples = synthesize_speech_like_audio(
            seconds=seconds,
            sample_rate=sample_rate,
            base_frequency=self.base_frequency * request.pitch,
            seed=_seed_from_text(request.text),
        )
        output = Path(request.output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        _write_wav(output, samples, sample_rate)

        words = _word_times(request.text, seconds, request.speed)
        _logger.info(
            "narration synthesised",
            extra={
                "path": str(output),
                "seconds": round(seconds, 3),
                "voice": request.voice.voice_id,
                "words": len(words),
            },
        )
        return SpeechResult(
            audio_path=output,
            duration_seconds=round(seconds, 3),
            sample_rate=sample_rate,
            channels=1,
            provider=self.name,
            voice_id=request.voice.voice_id,
            word_timestamps=words,
            is_speech=False,
        )

    def list_voices(self) -> Sequence[VoiceSpec]:
        return (
            VoiceSpec(voice_id="mock-narrator", description="Offline synthetic narrator", local=True),
            VoiceSpec(voice_id="mock-narrator-deep", gender="male", description="Lower pitch", local=True),
            VoiceSpec(voice_id="mock-narrator-bright", gender="female", description="Higher pitch", local=True),
        )

    def health(self) -> tuple[bool, str]:
        return True, "mock tts ready (offline, no weights)"


def estimate_duration(text: str, speed: float = 1.0) -> float:
    """Duration a narrator would need: words / (WPS * speed)."""
    word_count = max(1, len(text.split()))
    return word_count / (WORDS_PER_SECOND * max(speed, 0.1))


def _word_times(text: str, seconds: float, speed: float) -> tuple[tuple[float, float], ...]:
    words = text.split()
    if not words:
        return ()
    per_word = seconds / len(words)
    return tuple(
        (round(index * per_word, 3), round(min((index + 1) * per_word, seconds), 3))
        for index in range(len(words))
    )


def _write_wav(path: Path, samples: Sequence[int], sample_rate: int) -> None:
    payload = struct.pack(f"<{len(samples)}h", *samples)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(payload)


def _seed_from_text(text: str) -> int:
    from app.core.ids import stable_hash

    return stable_hash(text, "voice")


__all__ = ["MockTTSProvider", "estimate_duration"]