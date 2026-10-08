"""Tests for the Piper TTS provider."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.core.errors import ConfigError, ProviderDisabledError
from app.core.providers.base import SpeechRequest, VoiceSpec
from app.voice.piper_tts import DEFAULT_VOICE, PiperTTSProvider


def test_piper_health_reports_missing_voice_clearly(tmp_path: Path) -> None:
    provider = PiperTTSProvider(model_path=str(tmp_path / "nope.onnx"))
    healthy, message = provider.health()
    assert not healthy
    assert "not found" in message or "missing" in message


def test_piper_synthesize_requires_voice(tmp_path: Path) -> None:
    provider = PiperTTSProvider(model_path=str(tmp_path / "nope.onnx"))
    with pytest.raises((ConfigError, ProviderDisabledError)):
        provider.synthesize(
            SpeechRequest(
                text="hello piper world",
                output_path=tmp_path / "narration.wav",
                voice=VoiceSpec(voice_id=DEFAULT_VOICE),
            )
        )


def test_piper_default_voice_is_popular_friendly() -> None:
    assert DEFAULT_VOICE == "en_US-lessac-medium"


def test_piper_voice_slug_mapping() -> None:
    from app.voice.piper_tts import _voice_slug

    assert _voice_slug("en_US-lessac-medium") == "en/en_US/lessac/medium/en_US-lessac-medium"
    assert _voice_slug("en_GB-semaine-medium") == "en/en_GB/semaine/medium/en_GB-semaine-medium"
    assert _voice_slug("de_DE-thorsten-medium") == "de/de_DE/thorsten/medium/de_DE-thorsten-medium"


def test_piper_word_timestamps_scale_with_speed(tmp_path: Path) -> None:
    from app.voice.piper_tts import _word_timestamps

    slow = _word_timestamps("hello world", 10.0)
    fast = _word_timestamps("hello world", 5.0)
    assert slow[0][1] > fast[0][1]
    assert len(slow) == len(fast) == 2
    assert slow[0] == (0.0, 5.0)


@pytest.mark.skipif(
    not Path(f"data/assets/voices/{DEFAULT_VOICE}/{DEFAULT_VOICE}.onnx").exists(),
    reason=f"piper voice weights not downloaded (set YAF_PIPER_MODEL_PATH)",
)
def test_piper_voice_produces_real_speech(tmp_path: Path) -> None:
    provider = PiperTTSProvider(model_path=f"data/assets/voices/{DEFAULT_VOICE}/{DEFAULT_VOICE}.onnx")
    result = provider.synthesize(
        SpeechRequest(
            text="local neural text to speech, offline and free",
            output_path=tmp_path / "piper.wav",
            voice=VoiceSpec(voice_id=DEFAULT_VOICE),
        )
    )
    assert result.audio_path.is_file()
    assert result.duration_seconds > 1.5
    assert result.is_speech is True


_PIPER_MODEL_ABS = Path(__file__).resolve().parents[1] / "data" / "assets" / "voices" / DEFAULT_VOICE / f"{DEFAULT_VOICE}.onnx"


def test_piper_models_present() -> None:
    """Skip silently if the piper voice hasn't been downloaded yet."""
    if not _PIPER_MODEL_ABS.is_file():
        pytest.skip(f"piper voice weights not downloaded (fetch {DEFAULT_VOICE})")


@pytest.mark.skipif(
    not _PIPER_MODEL_ABS.is_file(),
    reason="piper voice weights not downloaded",
)
def test_piper_full_pipeline_runs_with_real_narration(config, tmp_path: Path, monkeypatch) -> None:
    from app.agents import JobStore, build_pipeline
    from app.core.config import set_config

    from app.core.providers.registry import clear_instances

    clear_instances()  # memoised piper (model_path="") would ignore the env var
    monkeypatch.setenv("YAF_PIPER_MODEL_PATH", str(_PIPER_MODEL_ABS))
    config.providers.tts = "piper"
    job_id = "piper_e2e_test_piper_x"
    store = JobStore(config.paths.jobs_db)
    store.create_job(job_id, "short", "local text to speech quality matters")
    store.save_context(
        job_id,
        __import__("app.core.types", fromlist=["PipelineContext"]).PipelineContext(
            job_id=job_id,
            seed_topic="local text to speech quality matters",
            config_fingerprint=config.fingerprint,
        ),
    )
    set_config(config)
    pipeline = build_pipeline(config, store)
    context = pipeline.run(job_id)
    narration = context.narration
    assert narration is not None
    assert narration.provider == "piper"
    assert Path(narration.audio_path).is_file()
    assert narration.duration_seconds > 15.0