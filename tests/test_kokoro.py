"""Tests for the Kokoro-82M TTS provider and timestamp export."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from app.core.enums import Capability
from app.core.errors import ConfigError
from app.core.providers.base import SpeechRequest, VoiceSpec
from app.core.providers.registry import available, clear_instances, get_typed
from app.voice.kokoro_tts import (
    DEFAULT_VOICE,
    KokoroTTSProvider,
    word_timestamps_from_timings,
)


@dataclass(frozen=True)
class _Timing:
    phoneme: str
    start: float
    end: float


class _FakeTokenizer:
    @staticmethod
    def phonemize(text: str) -> str:
        mapping = {"Hello,": "həlˈoʊ,", "world!": "wˈɜːld!", "One": "wˈʌn", "two": "tˈuː", "three.": "θɹˈiː."}
        return " ".join(mapping.get(word, word.lower()) for word in text.split())


class _FakeEngine:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.tokenizer = _FakeTokenizer()

    def get_voices(self) -> list[str]:
        return [DEFAULT_VOICE, "af_heart", "af_bella"]

    def create_timed(self, text: str, voice: str, speed: float = 1.0, lang: str = "en-us"):
        import numpy as np

        self.calls.append({"text": text, "voice": voice, "speed": speed, "lang": lang})
        phonemes = self.tokenizer.phonemize(text)
        step = 0.1
        timings = [
            _Timing(char, round(i * step, 3), round((i + 1) * step, 3))
            for i, char in enumerate(phonemes)
            if char != " "
        ]
        samples = np.zeros(int(24000 * (len(timings) * step + 0.5)), dtype=np.float32)
        return samples, 24000, timings


@pytest.fixture(autouse=True)
def _clear():
    clear_instances()
    yield
    clear_instances()


def test_kokoro_registered_and_piper_still_available() -> None:
    import app.voice  # noqa: F401

    providers = available(Capability.TTS)
    assert "kokoro" in providers
    assert "piper" in providers
    provider = get_typed(Capability.TTS, "kokoro", object)
    assert isinstance(provider, KokoroTTSProvider)
    assert provider.name == "kokoro"


def test_kokoro_health_requires_weights(tmp_path: Path) -> None:
    provider = KokoroTTSProvider(model_path=tmp_path / "missing.onnx", voices_path=tmp_path / "missing.bin")
    healthy, message = provider.health()
    assert not healthy
    assert "weights missing" in message
    assert "model-files-v1.1" in message


def test_kokoro_synthesize_uses_create_timed_and_exports_sidecar(tmp_path: Path) -> None:
    engine = _FakeEngine()
    provider = KokoroTTSProvider(
        model_path=tmp_path / "model.onnx",
        voices_path=tmp_path / "voices.bin",
        engine=engine,
    )
    out = tmp_path / "beat-00.wav"
    result = provider.synthesize(
        SpeechRequest(
            text="Hello, world!",
            output_path=out,
            voice=VoiceSpec(voice_id="af_heart"),
            speed=1.25,
        )
    )
    assert result.provider == "kokoro"
    assert result.voice_id == "af_heart"
    assert result.sample_rate == 24000
    assert result.audio_path == out and out.is_file()
    assert len(result.word_timestamps) == 2
    assert result.word_timestamps[0][0] < result.word_timestamps[1][0]
    assert engine.calls == [
        {"text": "Hello, world!", "voice": "af_heart", "speed": 1.25, "lang": "en-us"}
    ]

    sidecar = out.with_name("beat-00.timestamps.json")
    assert sidecar.is_file()
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    assert payload["provider"] == "kokoro"
    assert payload["voice_id"] == "af_heart"
    assert payload["word_timestamps"] == [[round(s, 3), round(e, 3)] for s, e in result.word_timestamps]
    assert len(payload["phoneme_timings"]) == len(_FakeTokenizer.phonemize("Hello, world!").replace(" ", ""))


def test_kokoro_speed_clamped_and_unknown_voice_rejected(tmp_path: Path) -> None:
    engine = _FakeEngine()
    provider = KokoroTTSProvider(model_path=tmp_path / "m.onnx", voices_path=tmp_path / "v.bin", engine=engine)
    with pytest.raises(ConfigError, match="not found"):
        provider.synthesize(
            SpeechRequest(
                text="hi",
                output_path=tmp_path / "bad.wav",
                voice=VoiceSpec(voice_id="nonexistent_voice"),
            )
        )
    provider.synthesize(
        SpeechRequest(text="hi", output_path=tmp_path / "fast.wav", voice=VoiceSpec(voice_id=DEFAULT_VOICE), speed=9.0)
    )
    assert engine.calls[-1]["speed"] == 2.0


def test_word_timestamps_use_exact_phoneme_boundaries() -> None:
    phonemes = "həlˈoʊ, wˈɜːld!"
    timings = [_Timing(char, i * 0.1, (i + 1) * 0.1) for i, char in enumerate(phonemes)]
    result = word_timestamps_from_timings("Hello, world!", timings, phonemizer=_FakeTokenizer.phonemize)
    assert len(result) == 2
    assert result[0][0] == pytest.approx(0.0)
    assert result[0][1] == pytest.approx(0.7)
    assert result[1][0] == pytest.approx(0.8)
    assert result[1][1] == pytest.approx(1.5)


def test_word_timestamps_fallback_is_monotonic_and_word_count_exact() -> None:
    timings = [_Timing("a", i * 0.2, (i + 1) * 0.2) for i in range(10)]
    result = word_timestamps_from_timings("One two three.", timings, phonemizer=lambda _: "mismatch")
    assert len(result) == 3
    assert all(start < end for start, end in result)
    assert all(result[i][1] <= result[i + 1][0] + 0.001 for i in range(2))
    assert result[-1][1] == pytest.approx(2.0)
    assert word_timestamps_from_timings("   ", timings) == ()
    assert word_timestamps_from_timings("hello", []) == ()


def test_kokoro_timestamps_flow_into_captions_and_hyperframes(config, tmp_path: Path) -> None:
    from app.captions.generator import CaptionGenerator
    from app.core.types import Narration, Script, ScriptBeat, Shot, Storyboard
    from app.video_generation.hyperframes import build_manifest

    script = Script(
        topic="local voices",
        title_working="Local Voices Win",
        hook="Local voices win",
        beats=(
            ScriptBeat(label="hook", narration="Hello, world!"),
            ScriptBeat(label="payoff", narration="One two three."),
        ),
    )
    wav = tmp_path / "narration.wav"
    wav.write_bytes(b"RIFF")
    sidecar = tmp_path / "narration.timestamps.json"
    sidecar.write_text(
        json.dumps(
            {
                "word_timestamps": [
                    [0.1, 0.5], [0.6, 1.1],
                    [1.3, 1.7], [1.8, 2.1], [2.2, 2.8],
                ]
            }
        ),
        encoding="utf-8",
    )
    narration = Narration(audio_path=str(wav), duration_seconds=3.0, provider="kokoro", word_timestamps=())
    captions = CaptionGenerator().generate(
        script,
        narration,
        srt_path=tmp_path / "c.srt",
        vtt_path=tmp_path / "c.vtt",
    )
    assert len(captions.cues) >= 2
    assert captions.cues[0].start_seconds == pytest.approx(0.1)
    assert captions.cues[-1].end_seconds <= 3.0

    storyboard = Storyboard(
        topic="local voices",
        shots=(
            Shot(shot_id="s1", beat_label="hook", start_seconds=0.0, duration_seconds=1.2, visual_prompt="a"),
            Shot(shot_id="s2", beat_label="payoff", start_seconds=1.2, duration_seconds=1.8, visual_prompt="b"),
        ),
    )
    manifest = build_manifest(storyboard, caption_set=captions)
    assert len(manifest.captions) == len(captions.cues)
    assert manifest.captions[0].start_seconds == pytest.approx(captions.cues[0].start_seconds)
    assert manifest.captions[-1].duration_seconds == pytest.approx(captions.cues[-1].duration)
