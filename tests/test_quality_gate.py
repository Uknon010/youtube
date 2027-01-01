"""Hardened QA gate: ffprobe, visual defect, loudness and Shorts safe-zone tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from app.core.ffmpeg import run_ffmpeg
from app.core.types import CheckResult, MediaInfo, QualityReport, VideoMetadata
from app.quality.probes import (
    ArtifactAnalysis,
    DefectProbe,
    StreamProbe,
    analyze_video,
    detect_visual_defects,
    parse_black_spans,
    parse_freeze_spans,
    probe_streams,
)
from app.quality.runner import build_quality_runner
from app.quality.safe_zone import (
    SafeZoneBox,
    caption_box,
    shorts_safe_bounds,
    validate_shorts_safe_zone,
)


def _good_analysis() -> ArtifactAnalysis:
    return ArtifactAnalysis(
        streams=StreamProbe(
            width=1080,
            height=1920,
            video_codec="h264",
            audio_codec="aac",
            bitrate_bps=2_500_000,
            video_bitrate_bps=2_300_000,
            video_duration_seconds=15.0,
            audio_duration_seconds=15.0,
            duration_delta_seconds=0.0,
            has_video=True,
            has_audio=True,
        ),
        defects=DefectProbe(
            black_durations=(),
            freeze_durations=(),
            integrated_lufs=-14.2,
            true_peak_db=-1.8,
        ),
    )


def _video(path: Path, **overrides: Any) -> MediaInfo:
    payload: dict[str, Any] = {
        "path": str(path),
        "duration_seconds": 15.0,
        "width": 1080,
        "height": 1920,
        "fps": 30.0,
        "has_video": True,
        "has_audio": True,
        "video_codec": "h264",
        "audio_codec": "aac",
        "bitrate_bps": 2_500_000,
        "size_bytes": path.stat().st_size if path.is_file() else 1024,
        "audio_mean_volume_db": -14.2,
    }
    payload.update(overrides)
    return MediaInfo(**payload)


@pytest.fixture(scope="module")
def clean_mp4(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A real 1080x1920 H.264/AAC MP4 with motion and -14 LUFS speech-like audio."""
    path = tmp_path_factory.mktemp("qa") / "clean.mp4"
    run_ffmpeg(
        [
            "-f", "lavfi", "-i", "testsrc2=s=1080x1920:r=30:d=4",
            "-f", "lavfi", "-i", "sine=frequency=220:sample_rate=44100:duration=4",
            "-af", "loudnorm=I=-14:TP=-1.5:LRA=11",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "24", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-shortest", "-movflags", "+faststart",
            str(path),
        ],
        timeout=300,
    )
    return path


def test_parse_black_and_freeze_spans() -> None:
    stderr = "\n".join(
        [
            "[blackdetect] black_start:0 black_end:0.5 black_duration:0.5",
            "[blackdetect] black_start:10 black_end:10.1 black_duration:0.1",
            "[freezedetect] lavfi.freezedetect.freeze_start: 0",
            "[freezedetect] lavfi.freezedetect.freeze_duration: 3.2",
            "[freezedetect] lavfi.freezedetect.freeze_end: 3.2",
        ]
    )
    assert parse_black_spans(stderr) == [(0.0, 0.5, 0.5), (10.0, 10.1, 0.1)]
    assert parse_freeze_spans(stderr) == [(0.0, 3.2, 3.2)]


def test_parse_freeze_running_to_eof() -> None:
    stderr = "[freezedetect] lavfi.freezedetect.freeze_start: 0.5"
    assert parse_freeze_spans(stderr, total_seconds=4.0) == [(0.5, 4.0, 3.5)]


def test_ffmpeg_detects_real_black_and_freeze(tmp_path: Path) -> None:
    black = tmp_path / "black.mp4"
    run_ffmpeg(
        [
            "-f", "lavfi", "-i", "color=c=black:s=320x568:r=30:d=4",
            "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo", "-t", "4",
            "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", str(black),
        ]
    )
    blacks, freezes = detect_visual_defects(black, total_seconds=4.0)
    assert blacks and max(blacks) >= 0.3
    assert freezes and max(freezes) >= 2.0


def test_real_mp4_passes_hardened_artifact_checks(config, clean_mp4: Path) -> None:
    info = probe_streams(clean_mp4)
    assert info.width == 1080 and info.height == 1920
    assert info.video_codec == "h264" and info.audio_codec == "aac"
    assert info.bitrate_bps > 0 and info.video_bitrate_bps > 0
    assert info.duration_delta_seconds <= 0.5

    analysis = analyze_video(clean_mp4)
    assert analysis.defects.max_black_seconds < 0.3
    assert analysis.defects.max_freeze_seconds < 2.0
    assert analysis.defects.integrated_lufs is not None and analysis.defects.integrated_lufs >= -35.0
    assert analysis.defects.true_peak_db is not None and analysis.defects.true_peak_db <= 0.0

    runner = build_quality_runner(config)
    report = runner.run(
        video=_video(clean_mp4, size_bytes=clean_mp4.stat().st_size),
        narration=None,
        script=None,
        storyboard=None,
        captions=None,
        music=None,
        thumbnail=None,
        metadata=None,
        deep_probe=True,
    )
    artifact_names = {
        "ffprobe_exact_resolution", "ffprobe_h264_aac", "ffprobe_nonzero_bitrate",
        "ffprobe_av_duration_delta", "ffmpeg_no_black_spans", "ffmpeg_no_frozen_spans",
        "ffmpeg_audio_not_near_silent", "ffmpeg_audio_no_clipping",
    }
    assert artifact_names.issubset({c.name for c in report.checks})
    artifact_checks = [c for c in report.checks if c.name in artifact_names]
    assert all(c.passed for c in artifact_checks), [
        (c.name, c.message) for c in artifact_checks if not c.passed
    ]


def _bad_streams(**changes: Any) -> ArtifactAnalysis:
    good = _good_analysis()
    return ArtifactAnalysis(streams=StreamProbe(**{**good.streams.to_dict(), **changes}), defects=good.defects)


def _bad_defects(**changes: Any) -> ArtifactAnalysis:
    good = _good_analysis()
    return ArtifactAnalysis(streams=good.streams, defects=DefectProbe(**{**good.defects.to_dict(), **changes}))


@pytest.mark.parametrize(
    ("bad", "expected_check"),
    [
        (_bad_streams(width=1920, height=1080), "ffprobe_exact_resolution"),
        (_bad_streams(video_codec="mpeg4"), "ffprobe_h264_aac"),
        (_bad_streams(audio_codec="mp3"), "ffprobe_h264_aac"),
        (_bad_streams(bitrate_bps=0), "ffprobe_nonzero_bitrate"),
        (_bad_streams(audio_duration_seconds=16.0, duration_delta_seconds=1.0), "ffprobe_av_duration_delta"),
        (_bad_defects(black_durations=(0.45,)), "ffmpeg_no_black_spans"),
        (_bad_defects(freeze_durations=(2.5,)), "ffmpeg_no_frozen_spans"),
        (_bad_defects(integrated_lufs=-40.0), "ffmpeg_audio_not_near_silent"),
        (_bad_defects(true_peak_db=0.4), "ffmpeg_audio_no_clipping"),
    ],
)
def test_every_hardened_artifact_check_fails(
    config, clean_mp4: Path, monkeypatch: pytest.MonkeyPatch, bad: ArtifactAnalysis, expected_check: str
) -> None:
    import app.quality.probes as probes

    monkeypatch.setattr(probes, "analyze_video", lambda _path: bad)
    report = build_quality_runner(config).run(
        video=_video(clean_mp4),
        narration=None, script=None, storyboard=None, captions=None,
        music=None, thumbnail=None, metadata=None,
        deep_probe=True,
    )
    assert not report.passed
    assert expected_check in {c.name for c in report.blockers}
    assert any(expected_check in reason for reason in report.failure_reasons)


def test_probe_failure_becomes_structured_blocker(config, clean_mp4: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import app.quality.probes as probes

    def broken(_path: Path) -> ArtifactAnalysis:
        raise RuntimeError("ffprobe exploded")

    monkeypatch.setattr(probes, "analyze_video", broken)
    report = build_quality_runner(config).run(
        video=_video(clean_mp4),
        narration=None, script=None, storyboard=None, captions=None,
        music=None, thumbnail=None, metadata=None,
        deep_probe=True,
    )
    assert not report.passed
    assert "artifact_probe_valid" in {c.name for c in report.blockers}
    assert any("ffprobe exploded" in reason for reason in report.failure_reasons)


def test_shorts_safe_zone_pass_fail_and_bounds() -> None:
    x_min, y_min, x_max, y_max = shorts_safe_bounds(1080, 1920)
    assert x_min >= 64 and x_max <= 1080 - 172
    assert y_min >= 140 and y_max <= 1920 - 400
    assert (x_min, y_min, x_max, y_max) == pytest.approx((64.8, 140.16, 907.2, 1516.8))

    safe = caption_box("cap-1", "Local neural voices are here", font_size=56, width=1080, height=1920)
    assert validate_shorts_safe_zone([safe]).passed

    bottom = SafeZoneBox("cap-bottom", 180, 1500, 720, 160)
    right = SafeZoneBox("cap-right", 700, 900, 400, 140)
    result = validate_shorts_safe_zone([safe, bottom, right])
    assert not result.passed
    assert "cap-bottom" in result.message and "cap-right" in result.message
    assert result.measured == 2.0

    top = SafeZoneBox("headline", 170, 50, 700, 120)
    left = SafeZoneBox("side", 10, 600, 300, 100)
    assert not validate_shorts_safe_zone([top, left]).passed


def test_runner_runs_safe_zone_check_on_caption_coordinates(config, clean_mp4: Path) -> None:
    from app.core.types import CaptionCue, CaptionSet

    bad_captions = CaptionSet(
        srt_path=str(clean_mp4.with_suffix(".srt")),
        vtt_path=str(clean_mp4.with_suffix(".vtt")),
        cues=(CaptionCue(index=1, start_seconds=0.0, end_seconds=1.0, text="A " * 21),),
    )
    report = build_quality_runner(config).run(
        video=_video(clean_mp4),
        narration=None, script=None, storyboard=None,
        captions=bad_captions,
        music=None, thumbnail=None, metadata=None,
        deep_probe=True,
        overlay_boxes=[SafeZoneBox("caption-001", 180, 1600, 720, 140)],
    )
    assert "shorts_safe_zone" in {c.name for c in report.blockers}
    assert any("shorts_safe_zone" in reason for reason in report.failure_reasons)


def test_fail_on_blocker_blocks_publishing_and_records_reasons(config) -> None:
    from app.agents import build_pipeline
    from app.core.errors import StageFailedError
    from app.core.types import PipelineContext

    config.quality.fail_on_blocker = True
    pipeline = build_pipeline(config)
    failed = QualityReport(
        checks=(CheckResult(name="ffmpeg_no_black_spans", passed=False, severity="blocker", message="black 2.0s"),),
        score=0.1,
        passed=False,
        failure_reasons=("ffmpeg_no_black_spans: black 2.0s",),
    )
    ctx = PipelineContext(
        job_id="job_qa_block",
        seed_topic="qa block",
        metadata=VideoMetadata(title="quality blocked short", description="a description", tags=("a", "b", "c")),
        quality=failed,
    )
    with pytest.raises(StageFailedError, match="publishing blocked by quality gate"):
        pipeline._stage_publishing(ctx)
    assert failed.to_dict()["failure_reasons"] == ["ffmpeg_no_black_spans: black 2.0s"]
