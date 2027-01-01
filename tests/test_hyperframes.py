"""Tests for the local HyperFrames code-rendering backend."""

from __future__ import annotations

import json
import subprocess
import wave
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from app.core.config import ConfigError, load_config, set_config
from app.core.enums import Capability, SourceLicense
from app.core.providers.base import VideoClipRequest, VideoClipResult, VideoProvider
from app.core.providers.registry import available, clear_instances, get_typed
from app.core.types import Shot, Storyboard, VisualAsset


@pytest.fixture(autouse=True)
def _clear_provider_instances():
    clear_instances()
    yield
    clear_instances()


def _storyboard(shots: int = 2) -> Storyboard:
    durations = [6.923, 8.077, 5.0][:shots]
    start = 0.0
    items: list[Shot] = []
    for index, duration in enumerate(durations):
        items.append(
            Shot(
                shot_id=f"shot-{index + 1:02d}",
                beat_label="hook" if index == 0 else "context",
                start_seconds=round(start, 3),
                duration_seconds=duration,
                visual_prompt=f"test visual {index + 1}",
                on_screen_text=f"Headline {index + 1}",
                caption=f"Caption line {index + 1}",
                motion="zoom_in" if index == 0 else "pan",
            )
        )
        start += duration
    return Storyboard(
        topic="local code rendering",
        shots=tuple(items),
        orientation="portrait",
        width=1080,
        height=1920,
        fps=30,
        palette=("#0F172A", "#38BDF8", "#F472B6"),
    )


def _visual(storyboard: Storyboard, directory: Path) -> tuple[VisualAsset, ...]:
    assets: list[VisualAsset] = []
    for shot in storyboard.shots:
        path = directory / f"{shot.shot_id}.png"
        Image.new("RGB", (1080, 1920), (30, 60, 120)).save(path)
        assets.append(
            VisualAsset(
                shot_id=shot.shot_id,
                path=str(path),
                width=1080,
                height=1920,
                provider="mock",
                model="procedural-v1",
            )
        )
    return tuple(assets)


def _wav(path: Path, seconds: float = 15.0) -> Path:
    import math
    import struct

    rate = 8000
    frames = int(rate * seconds)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(
            b"".join(
                struct.pack("<h", int(3000 * math.sin(2 * math.pi * 220 * frame / rate)))
                for frame in range(frames)
            )
        )
    return path


def test_openai_compat_alias_registered_and_validated(project: Path) -> None:
    import app.scripting  # noqa: F401

    assert "openai_compat" in available(Capability.LLM)
    cfg = load_config(
        env={"YAF_LLM_PROVIDER": "openai_compat", "YAF_LLM_BASE_URL": "http://localhost:11434/v1"},
        project_root=project,
        dotenv=False,
    )
    assert cfg.providers.llm == "openai_compat"
    with pytest.raises(ConfigError, match="YAF_LLM_BASE_URL"):
        load_config(
            env={"YAF_LLM_PROVIDER": "openai_compat"},
            project_root=project,
            dotenv=False,
        )


def test_effective_video_backend_resolves_provider_alias(project: Path) -> None:
    cfg = load_config(
        env={"YAF_VIDEO_PROVIDER": "hyperframes", "YAF_PIPELINE_ENABLE_VIDEO_GENERATION": "true"},
        project_root=project,
        dotenv=False,
    )
    assert cfg.effective_video_backend == "hyperframes"
    assert cfg.validate() is cfg
    with pytest.raises(ConfigError, match="video generation"):
        load_config(
            env={"YAF_PIPELINE_ENABLE_VIDEO_GENERATION": "true"},
            project_root=project,
            dotenv=False,
        )


def test_hyperframes_provider_registered_without_gpu() -> None:
    import app.video_generation  # noqa: F401

    assert "hyperframes" in available(Capability.VIDEO)
    provider = get_typed("video", "hyperframes", VideoProvider)  # type: ignore[type-abstract]
    assert provider.name == "hyperframes"
    assert not provider.requires_gpu
    assert provider.supports("full_storyboard")
    assert provider.supports("image_conditioning")


def test_build_manifest_uses_storyboard_timing_and_assets(config, tmp_path: Path) -> None:
    from app.video_generation.hyperframes import build_manifest

    storyboard = _storyboard()
    visuals = _visual(storyboard, tmp_path)
    narration = _wav(tmp_path / "narration.wav", seconds=15.0)
    music = _wav(tmp_path / "music.wav", seconds=15.0)

    manifest = build_manifest(storyboard, visuals, narration_path=narration, music_path=music)
    assert manifest.duration_seconds == 15.0
    assert len(manifest.scenes) == 2
    assert manifest.scenes[0].composition_id != manifest.scenes[1].composition_id
    assert manifest.scenes[0].start_seconds == 0.0
    assert manifest.scenes[0].duration_seconds == 6.923
    assert manifest.scenes[1].start_seconds == 6.923
    assert manifest.scenes[1].duration_seconds == 8.077
    assert manifest.scenes[0].visual_path == Path(visuals[0].path)
    assert len(manifest.captions) == 2
    assert 0.1 <= manifest.captions[0].start_seconds <= 0.2
    assert manifest.captions[0].start_seconds + manifest.captions[0].duration_seconds <= 6.923
    assert manifest.captions[1].start_seconds >= 6.923
    assert len(manifest.audio) == 2
    assert manifest.audio[0].element_id == "narration" and manifest.audio[0].volume == 1.0
    assert manifest.audio[1].element_id == "music" and manifest.audio[1].volume == pytest.approx(0.1, abs=0.01)
    payload = json.loads(json.dumps(manifest.to_dict()))
    assert payload["width"] == 1080 and payload["height"] == 1920


def test_build_project_writes_valid_hyperframes_files(config, tmp_path: Path) -> None:
    from app.video_generation.hyperframes import build_manifest, build_project

    storyboard = _storyboard()
    visuals = _visual(storyboard, tmp_path)
    narration = _wav(tmp_path / "narration.wav", seconds=15.0)
    manifest = build_manifest(storyboard, visuals, narration_path=narration)
    project = build_project(manifest, tmp_path / "project")

    index = project.index_path.read_text(encoding="utf-8")
    assert 'data-composition-id="main"' in index
    assert 'data-duration="15.0"' in index
    assert 'data-width="1080"' in index and 'data-height="1920"' in index
    assert 'data-track-kind="captions"' in index
    assert 'id="narration"' in index
    assert 'data-composition-src="compositions/' in index
    assert "__HF_" not in index

    scene_files = sorted((project.directory / "compositions").glob("scene-*.html"))
    assert len(scene_files) == 2
    for scene_file in scene_files:
        text = scene_file.read_text(encoding="utf-8")
        assert text.startswith("<template>")
        assert 'window.__timelines["' in text
        assert "__HF_" not in text
        assert (project.directory / "assets" / f"{scene_file.stem}-visual.png").is_file()

    captions = (project.directory / "compositions" / "captions.html").read_text(encoding="utf-8")
    assert 'data-track-index="0"' in captions
    assert 'class="word"' in captions and 'id="cap-01-text-w00">Caption<' in captions
    assert 'id="cap-02-text-w00">Caption<' in captions
    assert "opacity: 0" in captions
    assert 'tl.set(\'#cap-01-text\', {opacity:0}' in captions
    assert "__HF_" not in captions
    assert project.manifest_path.is_file()


def test_slice_storyboard_trims_end_seconds(config) -> None:
    from app.video_generation.hyperframes import slice_storyboard

    dry = slice_storyboard(_storyboard(), end_seconds=15.0)
    assert len(dry.shots) == 2 and dry.total_seconds == 15.0
    partial = slice_storyboard(_storyboard(), max_shots=1)
    assert len(partial.shots) == 1 and partial.total_seconds == 6.923


def test_render_project_builds_expected_cli_command(config, tmp_path: Path, monkeypatch) -> None:
    from app.video_generation import hyperframes as hf

    fake_bin = tmp_path / "bin" / "hyperframes"
    fake_bin.parent.mkdir(parents=True)
    fake_bin.write_text("#!/bin/sh\n")
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    output = tmp_path / "render.mp4"
    recorded: dict[str, Any] = {}

    def fake_run(args, *, cwd, env, timeout, capture_output, text, check):
        recorded["args"] = list(args)
        recorded["cwd"] = cwd
        recorded["env"] = env
        recorded["timeout"] = timeout
        Path(args[args.index("--output") + 1]).write_bytes(b"fake-mp4")
        return subprocess.CompletedProcess(args, 0, stdout="ok", stderr="")

    monkeypatch.setattr(hf.subprocess, "run", fake_run)
    monkeypatch.setattr(
        hf,
        "probe_json",
        lambda path: {
            "format": {"duration": "15.000000"},
            "streams": [
                {"codec_type": "video", "codec_name": "h264", "width": 1080, "height": 1920, "avg_frame_rate": "30/1"},
                {"codec_type": "audio", "codec_name": "aac"},
            ],
        },
    )

    result = hf.render_project(
        project_dir,
        output,
        fps=30,
        quality="draft",
        binary=fake_bin,
        timeout=600,
    )
    args = recorded["args"]
    assert args[0] == str(fake_bin)
    assert args[1] == "render"
    assert "--format" in args and args[args.index("--format") + 1] == "mp4"
    assert "--fps" in args and args[args.index("--fps") + 1] == "30"
    assert "--quality" in args and args[args.index("--quality") + 1] == "draft"
    assert "--no-browser-gpu" in args
    assert recorded["cwd"] == str(project_dir)
    assert str(fake_bin.parent) in recorded["env"]["PATH"]
    assert not any(key.startswith("YAF_") for key in recorded["env"])
    assert result.video_path == output.resolve()
    assert result.provider == "hyperframes" and result.duration_seconds == 15.0
    assert result.width == 1080 and result.height == 1920 and result.fps == 30
    assert result.license is SourceLicense.GENERATED
    assert result.raw["has_audio"] is True


def test_provider_generate_builds_single_shot_manifest(config, tmp_path: Path, monkeypatch) -> None:
    from app.video_generation import backends

    captured: dict[str, Any] = {}
    image = tmp_path / "frame.png"
    Image.new("RGB", (1080, 1920), (20, 40, 80)).save(image)
    output = tmp_path / "clips" / "shot-01.mp4"
    output.parent.mkdir(parents=True)

    def fake_build_project(manifest, directory):
        captured["manifest"] = manifest
        captured["directory"] = directory
        return object()

    def fake_render_project(directory, path, **kwargs):
        captured["render_kwargs"] = kwargs
        return VideoClipResult(
            video_path=path,
            provider="hyperframes",
            model_id="hyperframes-code-render-v1",
            duration_seconds=6.923,
            fps=30,
            width=1080,
            height=1920,
        )

    monkeypatch.setattr(backends, "build_project", fake_build_project)
    monkeypatch.setattr(backends, "render_project", fake_render_project)
    provider = get_typed("video", "hyperframes", VideoProvider)  # type: ignore[type-abstract]
    result = provider.generate(
        VideoClipRequest(
            prompt="a local code render",
            output_path=output,
            width=1080,
            height=1920,
            num_frames=208,
            fps=30,
            image_conditioning=image,
            extra={"quality": "draft"},
        )
    )
    manifest = captured["manifest"]
    assert len(manifest.scenes) == 1
    assert manifest.scenes[0].visual_path == image
    assert manifest.scenes[0].duration_seconds == pytest.approx(6.933, abs=0.01)
    assert captured["render_kwargs"]["quality"] == "draft"
    assert result.provider == "hyperframes"


def test_service_resolves_hyperframes_and_keeps_full_render_passthrough(
    config, tmp_path: Path, monkeypatch
) -> None:
    from app.video_generation import hyperframes as hf
    from app.video_generation import service as video_service

    storyboard = _storyboard()
    visuals = _visual(storyboard, tmp_path)
    cfg = load_config(
        env={
            "YAF_DATA_DIR": str(config.paths.data_root),
            "YAF_JOBS_DB": str(config.paths.jobs_db),
            "YAF_VIDEO_PROVIDER": "hyperframes",
        },
        dotenv=False,
    )
    set_config(cfg)
    service = video_service.build_video_generation_service(cfg)
    assert service.provider.name == "hyperframes"
    assert service.spec.width == 1080 and service.spec.height == 1920
    assert service.spec.fps == 30
    assert service.spec.duration_seconds >= storyboard.total_seconds
    monkeypatch.setattr(service.provider, "health", lambda: (True, "test ready"))
    service.ensure_ready()

    captured: dict[str, Any] = {}

    def fake_render_storyboard(relative, passed_visuals, **kwargs):
        captured["storyboard"] = relative
        captured["visuals"] = passed_visuals
        captured["kwargs"] = kwargs
        Path(kwargs["output_path"]).write_bytes(b"full")
        return VideoClipResult(
            video_path=Path(kwargs["output_path"]),
            provider="hyperframes",
            model_id="hyperframes-code-render-v1",
            duration_seconds=15.0,
            fps=30,
            width=1080,
            height=1920,
        )

    def fail_ffmpeg(*args, **kwargs):
        raise AssertionError("full-storyboard render must not be split/re-encoded")

    monkeypatch.setattr(service.provider, "render_storyboard", fake_render_storyboard)
    monkeypatch.setattr(hf, "run_ffmpeg", fail_ffmpeg, raising=False)

    clips = service.render_clips(storyboard, visuals, job_id="job_hf_unit")
    assert len(clips) == 1
    clip = clips[0]
    assert clip.full_storyboard is True
    assert clip.path == str(captured["kwargs"]["output_path"])
    assert clip.duration_seconds == 15.0
    assert captured["storyboard"].total_seconds == 15.0
    assert captured["kwargs"]["fps"] == 30
    assert captured["visuals"] == visuals
    index = cfg.paths.sub("clips", "job_hf_unit", "index.json")
    payload = json.loads(index.read_text())
    assert len(payload) == 1 and payload[0]["provider"] == "hyperframes"
    assert payload[0]["full_storyboard"] is True
    assert not (cfg.paths.sub("clips", "job_hf_unit", "") / "shot-01.mp4").exists()


def test_build_project_fails_fast_without_local_gsap(config, tmp_path: Path, monkeypatch) -> None:
    from app.core.errors import ProviderError
    from app.video_generation import hyperframes as hf

    storyboard = _storyboard(shots=1)
    manifest = hf.build_manifest(storyboard, _visual(storyboard, tmp_path))
    monkeypatch.setattr(hf, "find_gsap_bundle", lambda binary=None: None)
    with pytest.raises(ProviderError, match="GSAP"):
        hf.build_project(manifest, tmp_path / "project")
    assert "cdn.jsdelivr.net" not in (
        hf.TEMPLATES_DIR / "shorts_9x16.html"
    ).read_text(encoding="utf-8")


def test_editing_service_passes_full_storyboard_video_through(config, tmp_path: Path) -> None:
    from app.core.errors import StageFailedError
    from app.core.providers.base import EditRequest, MusicProvider, VideoEditor
    from app.core.types import Narration, VideoClip
    from app.editing.service import EditingService

    full_video = tmp_path / "full.mp4"
    full_video.write_bytes(b"rendered")
    captured: dict[str, Any] = {}

    class Recorder(VideoEditor):
        name = "recorder"

        def render(self, request: EditRequest):
            captured["request"] = request
            raise StageFailedError("editing", "intentional")

        def probe(self, path: Path):
            raise NotImplementedError

    class NullMusic(MusicProvider):
        name = "null"

        def fetch(self, request):
            raise NotImplementedError

    config.pipeline.enable_music = False
    clip = VideoClip(
        shot_id="full-storyboard",
        path=str(full_video),
        duration_seconds=15.0,
        fps=30,
        width=1080,
        height=1920,
        provider="hyperframes",
        full_storyboard=True,
    )
    narration = Narration(audio_path=str(tmp_path / "narration.wav"), duration_seconds=15.0)
    service = EditingService(Recorder(), NullMusic(), config)
    with pytest.raises(StageFailedError):
        service.render(
            job_id="job_hf_passthrough",
            storyboard=_storyboard(),
            visuals=(),
            clips=(clip,),
            narration=narration,
        )
    request = captured["request"]
    assert request.passthrough_video == full_video
    assert list(request.timeline) == []


def test_probe_video_handles_na_ffprobe_fields(tmp_path: Path, monkeypatch) -> None:
    from app.video_generation import hyperframes as hf

    monkeypatch.setattr(
        hf,
        "probe_json",
        lambda path: {
            "format": {"duration": "N/A"},
            "streams": [
                {
                    "codec_type": "video",
                    "codec_name": "h264",
                    "width": "1080",
                    "height": "1920",
                    "avg_frame_rate": "0/0",
                    "duration": "15.25",
                },
                {"codec_type": "audio", "codec_name": "aac"},
            ],
        },
    )
    result = hf.probe_video(tmp_path / "render.mp4", generation_seconds=2.5)
    assert result.duration_seconds == 15.25
    assert result.width == 1080 and result.height == 1920
    assert result.fps == 1 and result.generation_seconds == 2.5
    assert result.raw["has_audio"] is True

    monkeypatch.setattr(hf, "probe_json", lambda path: {"format": {"duration": "N/A"}, "streams": []})
    with pytest.raises(Exception, match="no video stream"):
        hf.probe_video(tmp_path / "render.mp4")


@pytest.mark.e2e
@pytest.mark.ffmpeg
def test_hyperframes_renders_real_1080x1920_h264_aac(config, tmp_path: Path) -> None:
    from app.video_generation.hyperframes import build_manifest, build_project, find_hyperframes_binary, render_project

    if find_hyperframes_binary() is None:
        pytest.skip("HyperFrames CLI with Node >= 22.19 is not installed")
    storyboard = Storyboard(
        topic="hyperframes dry render",
        shots=(
            Shot(
                shot_id="shot-01",
                beat_label="hook",
                start_seconds=0.0,
                duration_seconds=1.5,
                visual_prompt="local code render",
                on_screen_text="Code Render",
                caption="Local HTML to MP4",
                motion="zoom_in",
            ),
        ),
        orientation="portrait",
        width=1080,
        height=1920,
        fps=30,
    )
    visuals = _visual(storyboard, tmp_path)
    narration = _wav(tmp_path / "narration.wav", seconds=1.5)
    manifest = build_manifest(storyboard, visuals, narration_path=narration)
    project = build_project(manifest, tmp_path / "hf-project")
    output = tmp_path / "dry.mp4"
    result = render_project(project.directory, output, fps=30, quality="draft", project=project)

    assert output.is_file() and output.stat().st_size > 0
    assert result.width == 1080 and result.height == 1920 and result.fps == 30
    assert result.raw["video_codec"] == "h264"
    assert result.raw["has_audio"] is True
    assert 1.4 <= result.duration_seconds <= 1.7
