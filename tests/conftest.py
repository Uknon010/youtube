"""Shared test fixtures: isolated temp project per test."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import Config, load_config, set_config  # noqa: E402
from app.core.paths import Paths  # noqa: E402


@pytest.fixture()
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A clean per-test project tree with data/ and jobs/ directories."""
    for name in (
        "raw", "research", "scripts", "storyboards", "audio",
        "assets", "renders", "thumbnails", "published", "cache",
    ):
        (tmp_path / "data" / name).mkdir(parents=True, exist_ok=True)
    (tmp_path / "jobs").mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture()
def config(project: Path) -> Config:
    """Config pointing at the temp project, all providers mock, env isolated."""
    cfg = load_config(
        env={
            "YAF_DATA_DIR": str(project / "data"),
            "YAF_JOBS_DB": str(project / "jobs" / "jobs.db"),
        },
        project_root=project,
        dotenv=False,
    )
    set_config(cfg)
    cfg.paths.ensure()
    return cfg


@pytest.fixture()
def no_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Strip every YAF_* variable so tests cannot be perturbed by the host env."""
    for key in list(os.environ):
        if key.startswith("YAF_"):
            monkeypatch.delenv(key, raising=False)


def pytest_configure(config: object) -> None:
    config.addinivalue_line("markers", "e2e: end-to-end pipeline tests (slower)")
    config.addinivalue_line("markers", "ffmpeg: requires the ffmpeg binary")


def ffmpeg_available() -> bool:
    import shutil

    if shutil.which("ffmpeg"):
        return True
    try:
        import imageio_ffmpeg

        return bool(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:  # noqa: BLE001
        return False


requires_ffmpeg = pytest.mark.skipif(not ffmpeg_available(), reason="ffmpeg not installed")
requires_gpu = pytest.mark.skipif(True, reason="Phase 1 forbids GPU inference")


def make_paths(project: Path) -> Paths:
    return Paths.build(
        project_root=project,
        data_root=project / "data",
        jobs_root=project / "jobs",
    ).ensure()