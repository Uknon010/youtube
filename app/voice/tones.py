"""Speech-like waveform synthesis.

Kept separate from the TTS provider so both the mock narrator and the mock music
bed share one amplitude model: correct RMS, plausible crest factor, gentle fades.
No external audio library required.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

TARGET_PEAK = 0.72
_SYL_RATE_HZ = 3.8


def synthesize_speech_like_audio(
    *,
    seconds: float,
    sample_rate: int,
    base_frequency: float = 138.0,
    seed: int = 0,
    syllable_rate: float = _SYL_RATE_HZ,
) -> list[int]:
    """Return 16-bit PCM samples shaped like speech (glottal buzz + formants).

    ``seed`` varies the pitch contour deterministically so two different takes do
    not sound identical, which keeps the waveform comparison meaningful.
    """
    total = max(1, int(seconds * sample_rate))
    contour = 1.0 + 0.06 * math.sin(2 * math.pi * 0.35 * seed / max(sample_rate, 1))

    raw: list[float] = [0.0] * total
    phase = 0.0
    for index in range(total):
        t = index / sample_rate
        f0 = base_frequency * contour * (1.0 + 0.02 * math.sin(2 * math.pi * 1.7 * t))
        phase += 2 * math.pi * f0 / sample_rate
        buzzy = (
            math.sin(phase)
            + 0.55 * math.sin(2 * phase)
            + 0.28 * math.sin(3 * phase)
            + 0.14 * math.sin(4 * phase)
        )
        envelope = 0.55 + 0.45 * abs(math.sin(math.pi * syllable_rate * t))
        syllable = 0.35 + 0.65 * (0.5 + 0.5 * math.sin(2 * math.pi * syllable_rate * t + 0.6))
        raw[index] = buzzy * envelope * syllable * _formant_gain(t)

    # Short fades avoid clicks at segment boundaries (per-beat files are concatenated).
    fade = max(1, int(0.01 * sample_rate))
    for index in range(min(fade, total)):
        raw[index] *= index / fade
        raw[total - 1 - index] *= index / fade

    return _to_pcm16(_normalise(raw, TARGET_PEAK))


def synthesize_tone_bed(
    *,
    seconds: float,
    sample_rate: int,
    root_frequency: float = 196.0,
    chord: Sequence[int] = (1.0, 1.2, 1.5),
    pulse_hz: float = 0.25,
) -> list[int]:
    """Return a calm musical bed: three detuned sines with a slow pulse."""
    total = max(1, int(seconds * sample_rate))
    raw: list[float] = [0.0] * total
    for index in range(total):
        t = index / sample_rate
        value = 0.0
        for ratio in chord:
            frequency = root_frequency * ratio
            value += math.sin(2 * math.pi * frequency * t) * 0.6
            value += math.sin(2 * math.pi * frequency * 2 * t) * 0.15
        pulse = 0.6 + 0.4 * math.sin(2 * math.pi * pulse_hz * t)
        raw[index] = value * pulse
    fade = max(1, int(0.05 * sample_rate))
    for index in range(min(fade, total)):
        raw[index] *= index / fade
        raw[total - 1 - index] *= index / fade
    return _to_pcm16(_normalise(raw, 0.6))


def _formant_gain(t: float) -> float:
    return 0.8 + 0.2 * math.sin(2 * math.pi * 0.9 * t) * math.cos(2 * math.pi * 0.4 * t)


def _normalise(samples: list[float], peak: float) -> list[float]:
    highest = max((abs(value) for value in samples), default=0.0)
    if highest <= 0.0:
        return samples
    scale = peak / highest
    return [max(-1.0, min(1.0, value * scale)) for value in samples]


def _to_pcm16(samples: list[float]) -> list[int]:
    return [int(max(-1.0, min(1.0, value)) * 32767) for value in samples]


__all__ = ["synthesize_speech_like_audio", "synthesize_tone_bed", "TARGET_PEAK"]