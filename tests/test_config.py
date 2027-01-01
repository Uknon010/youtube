"""Unit tests for the configuration layer."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.core.config import (
    ConfigError,
    load_config,
    _looks_secret,
)
from app.core.enums import Capability


def test_defaults_are_phase1_safe(project: Path) -> None:
    cfg = load_config(project_root=project, dotenv=False, env={})
    assert cfg.providers.is_all_mock
    assert cfg.video_model.backend == "mock"
    assert cfg.video_model.download_weights is False
    assert cfg.pipeline.enable_publishing is False
    assert cfg.quality.fail_on_blocker is True
    assert cfg.media.width == 1080 and cfg.media.height == 1920
    assert cfg.youtube.client_id == ""


def test_yaml_overrides_defaults(project: Path) -> None:
    config_dir = project / "config"
    config_dir.mkdir()
    (config_dir / "settings.yaml").write_text(
        "media:\n  target_duration_seconds: 30.0\nproviders:\n  llm: mock\n",
        encoding="utf-8",
    )
    cfg = load_config(project_root=project, config_dir=config_dir, dotenv=False, env={})
    assert cfg.media.target_duration_seconds == 30.0


def test_env_overrides_yaml(project: Path) -> None:
    config_dir = project / "config"
    config_dir.mkdir()
    (config_dir / "settings.yaml").write_text("media:\n  fps: 24\n", encoding="utf-8")
    cfg = load_config(
        env={"YAF_MEDIA_FPS": "30"},
        project_root=project,
        config_dir=config_dir,
        dotenv=False,
    )
    assert cfg.media.fps == 30


def test_provider_alias_env(project: Path) -> None:
    cfg = load_config(
        env={
            "YAF_LLM_PROVIDER": "openai",
            "YAF_LLM_BASE_URL": "http://localhost:11434/v1",
            "YAF_VIDEO_PROVIDER": "ltx",
        },
        project_root=project,
        dotenv=False,
    )
    assert cfg.providers.llm == "openai"
    assert cfg.providers.video == "ltx"


def test_typed_env_coercion(project: Path) -> None:
    cfg = load_config(
        env={
            "YAF_PIPELINE_RETRY_ATTEMPTS": "5",
            "YAF_MEDIA_MUSIC_GAIN_DB": "-24.5",
            "YAF_RESEARCH_MAX_SOURCES": "3",
        },
        project_root=project,
        dotenv=False,
    )
    assert cfg.pipeline.retry_attempts == 5
    assert cfg.media.music_gain_db == -24.5
    assert cfg.research.max_sources == 3


def test_boolean_env_coercion(project: Path) -> None:
    cfg = load_config(env={"YAF_VIDEO_MODEL_DOWNLOAD_WEIGHTS": "true"}, project_root=project, dotenv=False)
    assert cfg.video_model.download_weights is True


def test_invalid_values_raise_when_strict(project: Path) -> None:
    with pytest.raises(ConfigError):
        load_config(env={"YAF_MEDIA_FPS": "not-a-number"}, project_root=project, dotenv=False, strict=True)


def test_bad_aspect_ratio_rejected(project: Path) -> None:
    with pytest.raises(ConfigError, match="portrait"):
        load_config(
            env={"YAF_MEDIA_WIDTH": "1920", "YAF_MEDIA_HEIGHT": "1080"},
            project_root=project,
            dotenv=False,
        )


def test_square_media_rejected(project: Path) -> None:
    with pytest.raises(ConfigError, match="exactly 9:16"):
        load_config(
            env={"YAF_MEDIA_WIDTH": "1000", "YAF_MEDIA_HEIGHT": "1000"},
            project_root=project,
            dotenv=False,
        )


def test_long_profile_selects_landscape_defaults(project: Path) -> None:
    cfg = load_config(env={"YAF_PIPELINE_PROFILE": "long"}, project_root=project, dotenv=False)
    assert cfg.pipeline.profile == "long"
    assert (cfg.media.width, cfg.media.height) == (1920, 1080)
    assert cfg.media.orientation == "landscape"
    assert cfg.media.min_duration_seconds == 300.0
    assert cfg.media.target_duration_seconds == 480.0


def test_long_profile_env_still_overrides_media(project: Path) -> None:
    cfg = load_config(
        env={
            "YAF_PIPELINE_PROFILE": "long",
            "YAF_MEDIA_TARGET_DURATION_SECONDS": "720",
            "YAF_MEDIA_MAX_DURATION_SECONDS": "1800",
        },
        project_root=project,
        dotenv=False,
    )
    assert cfg.media.target_duration_seconds == 720.0
    assert cfg.media.width == 1920  # untouched by the override


def test_unknown_profile_rejected_in_strict_mode(project: Path) -> None:
    with pytest.raises(ConfigError, match="unknown content profile"):
        load_config(
            env={"YAF_PIPELINE_PROFILE": "square"},
            project_root=project,
            dotenv=False,
            strict=True,
        )


def test_publishing_enabled_with_mock_rejected(project: Path) -> None:
    with pytest.raises(ConfigError, match="publishing"):
        load_config(
            env={"YAF_PIPELINE_ENABLE_PUBLISHING": "true"},
            project_root=project,
            dotenv=False,
        )


def test_video_generation_with_mock_backend_rejected(project: Path) -> None:
    with pytest.raises(ConfigError, match="video generation"):
        load_config(
            env={"YAF_PIPELINE_ENABLE_VIDEO_GENERATION": "true"},
            project_root=project,
            dotenv=False,
        )


def test_fingerprint_stable_and_secret_sensitive(project: Path) -> None:
    base = load_config(project_root=project, dotenv=False, env={})
    same = load_config(project_root=project, dotenv=False, env={})
    other = load_config(project_root=project, dotenv=False, env={"YAF_MEDIA_FPS": "50"})
    assert base.fingerprint == same.fingerprint
    assert base.fingerprint != other.fingerprint


def test_public_dict_never_leaks_secrets(project: Path) -> None:
    cfg = load_config(
        env={"YAF_YOUTUBE_CLIENT_SECRET": "sk-supersecretvalue-1234567890ab"},
        project_root=project,
        dotenv=False,
    )
    dumped = str(cfg.public_dict())
    assert "sk-supersecretvalue-1234567890ab" not in dumped
    assert cfg.youtube.client_secret.startswith("sk-")


def test_secret_redaction_heuristic() -> None:
    assert _looks_secret("sk-proj-abcdefgh1234567890ijklmnop")
    assert _looks_secret("AKIAIOSFODNN7EXAMPLE")
    assert _looks_secret("ghp_16CharactersMoreSecretTokenHere9")
    assert not _looks_secret("ffmpeg")
    assert not _looks_secret("mock-narrator")
    assert not _looks_secret("https://api.example.com/v1")


def test_capability_provider_selection(project: Path) -> None:
    cfg = load_config(project_root=project, dotenv=False, env={})
    offline_defaults = {
        Capability.LLM: "mock",
        Capability.RESEARCH: "mock",
        Capability.TTS: "mock",
        Capability.IMAGE: "mock",
        Capability.VIDEO: "mock",
        Capability.EDITOR: "ffmpeg",
        Capability.MUSIC: "mock",
        Capability.STORAGE: "local",
        Capability.PUBLISHING: "mock",
        Capability.ANALYTICS: "mock",
    }
    for capability, expected in offline_defaults.items():
        assert cfg.providers.for_capability(capability) == expected


def test_dotenv_loader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.core.config import load_dotenv_file

    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\nYAF_TEST_A=hello\nexport YAF_TEST_B=world\nYAF_TEST_C='quoted'\nBROKEN\n",
        encoding="utf-8",
    )
    loaded = load_dotenv_file(env_file)
    assert loaded == {"YAF_TEST_A": "hello", "YAF_TEST_B": "world", "YAF_TEST_C": "quoted"}
    assert "YAF_TEST_A" in __import__("os").environ