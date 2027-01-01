"""Automated quality checks.

Every check is declarative: a name, a severity, a pass condition, and a
suggestion. The runner aggregates them into a :class:`QualityReport` with a
0..1 score and structured ``failure_reasons``; the orchestrator turns blockers
into a FAILED (but resumable) job and blocks publishing when
``YAF_PIPELINE_FAIL_ON_QUALITY=true``.

Design choice: checks measure the *artifact*, not the pipeline. A media file that
exists but is unusable must fail here - not silently upload. The deep artifact
probes (ffprobe/blackdetect/freezedetect/ebur128) are enabled automatically when
``fail_on_blocker`` is true and can be requested explicitly with ``deep_probe``.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from app.core.config import Config
from app.core.logging import get_logger
from app.core.types import (
    CaptionSet,
    CheckResult,
    MediaInfo,
    MusicBed,
    Narration,
    QualityReport,
    ResearchBundle,
    Script,
    Storyboard,
    Thumbnail,
    VideoMetadata,
)
from app.quality.safe_zone import SafeZoneBox, caption_box, validate_shorts_safe_zone

_logger = get_logger("quality.runner")

_TITLE_MAX = 100
_DESC_MAX = 5000
_MAX_AV_DELTA_SECONDS = 0.5
_MAX_BLACK_SECONDS = 0.3
_MAX_FREEZE_SECONDS = 2.0
_MIN_LOUDNESS_LUFS = -35.0
_MAX_TRUE_PEAK_DBTP = 0.0
_MIN_LOUDNESS_WARNING_LUFS = -16.0
_MAX_LOUDNESS_WARNING_LUFS = -12.5
_MAX_TRUE_PEAK_WARNING_DBTP = -0.5


class QualityRunner:
    """Runs the full check suite and produces a report."""

    def __init__(self, config: Config) -> None:
        self.config = config

    def run(
        self,
        *,
        video: MediaInfo | None,
        narration: Narration | None,
        script: Script | None,
        storyboard: Storyboard | None,
        captions: CaptionSet | None,
        music: MusicBed | None,
        thumbnail: Thumbnail | None,
        metadata: VideoMetadata | None,
        editor_provider: str = "ffmpeg",
        audio_silence_ratio: float | None = None,
        research: ResearchBundle | None = None,
        deep_probe: bool | None = None,
        overlay_boxes: Sequence[SafeZoneBox] | None = None,
    ) -> QualityReport:
        if deep_probe is None:
            deep_probe = self.config.quality.fail_on_blocker
        checks: list[CheckResult] = []
        checks.extend(self._media_checks(video, editor_provider))
        if video is not None and deep_probe:
            checks.extend(self._artifact_checks(Path(video.path)))
        if video is not None:
            checks.extend(self._length_agreement_checks(video, narration))
        checks.extend(self._narration_checks(narration))
        checks.extend(self._script_checks(script))
        checks.extend(self._storyboard_checks(storyboard))
        checks.extend(self._caption_checks(captions, narration))
        checks.extend(self._safe_zone_checks(captions, overlay_boxes))
        checks.extend(self._music_checks(music))
        checks.extend(self._thumbnail_checks(thumbnail))
        checks.extend(self._metadata_checks(metadata))
        checks.extend(self._silence_checks(audio_silence_ratio))
        checks.extend(self._research_checks(research))

        blockers = [c for c in checks if not c.passed and c.severity == "blocker"]
        warnings = [c for c in checks if not c.passed and c.severity == "warning"]
        score = _score(checks)
        passed = not blockers and score >= self.config.quality.min_acceptable_score
        reasons = (
            tuple(
                f"{c.name}: {c.message or (f'expected {c.expected}, measured {c.measured}' if c.expected else 'check failed')}"
                + (f" ({c.suggestion})" if c.suggestion else "")
                for c in blockers
            )
            or (("score below threshold",) if not passed else ())
        )
        report = QualityReport(checks=tuple(checks), score=score, passed=passed, failure_reasons=reasons)
        _logger.info(
            "quality report",
            extra={
                "passed": passed,
                "score": score,
                "checks": len(checks),
                "blockers": [c.name for c in blockers],
                "warnings": [c.name for c in warnings],
            },
        )
        return report

    # ------------------------------------------------------------------ #
    def _media_checks(self, video: MediaInfo | None, editor_provider: str) -> list[CheckResult]:
        media = self.config.media
        if video is None:
            return [CheckResult(name="video_exists", passed=False, severity="blocker", message="no final video produced")]
        checks = [
            CheckResult(
                name="video_exists",
                passed=Path(video.path).is_file() and video.size_bytes > 0,
                severity="blocker",
                message="" if video.size_bytes else "rendered file is empty",
                measured=float(video.size_bytes),
                expected="non-empty mp4",
            ),
            CheckResult(
                name="resolution_matches_profile",
                passed=video.width == media.width and video.height == media.height,
                severity="blocker",
                message=f"profile expects {media.width}x{media.height} ({media.orientation}), got {video.width}x{video.height}",
                measured=video.aspect_ratio,
                expected=f"{media.width}x{media.height} ({media.orientation})",
                suggestion="fix editor scaling/padding or the media profile config",
            ),
            CheckResult(
                name="duration_in_range",
                passed=media.min_duration_seconds <= video.duration_seconds <= media.max_duration_seconds,
                severity="blocker",
                message=(
                    f"{video.duration_seconds:.1f}s outside "
                    f"[{media.min_duration_seconds}, {media.max_duration_seconds}]s"
                ),
                measured=video.duration_seconds,
                expected=f"{media.min_duration_seconds}-{media.max_duration_seconds}s",
                suggestion="adjust script length or beat pacing",
            ),
            CheckResult(
                name="has_video_stream",
                passed=video.has_video,
                severity="blocker",
                measured=1.0 if video.has_video else 0.0,
                expected="h264 stream",
            ),
            CheckResult(
                name="has_audio_stream",
                passed=video.has_audio,
                severity="blocker",
                measured=1.0 if video.has_audio else 0.0,
                expected="aac stream",
            ),
            CheckResult(
                name="codec_h264_aac",
                passed=video.video_codec == "h264" and video.audio_codec == "aac",
                severity="warning",
                message=f"codecs: {video.video_codec}/{video.audio_codec}",
                measured=1.0 if (video.video_codec == "h264" and video.audio_codec == "aac") else 0.0,
                expected="h264/aac",
                suggestion="YouTube accepts other codecs, but h264+aac is the safest baseline",
            ),
            CheckResult(
                name="fps_sane",
                passed=video.fps >= 12,
                severity="warning",
                measured=video.fps,
                expected=">=12",
            ),
        ]
        if video.audio_mean_volume_db is not None:
            lufs = video.audio_mean_volume_db
            peak = video.audio_peak_db
            in_band = _MIN_LOUDNESS_WARNING_LUFS <= lufs <= _MAX_LOUDNESS_WARNING_LUFS
            peak_ok = peak is None or peak <= _MAX_TRUE_PEAK_WARNING_DBTP
            message = f"integrated loudness {lufs:.1f} LUFS"
            if peak is not None:
                message += f", true peak {peak:.1f} dBTP"
            checks.append(
                CheckResult(
                    name="loudness_target",
                    passed=in_band and peak_ok,
                    severity="warning",
                    message=message,
                    measured=lufs,
                    expected=(
                        f"{_MIN_LOUDNESS_WARNING_LUFS}..{_MAX_LOUDNESS_WARNING_LUFS} LUFS, "
                        f"true peak <= {_MAX_TRUE_PEAK_WARNING_DBTP} dBTP"
                    ),
                    suggestion="editor applies loudnorm=I=-14:TP=-1.5; verify the mix chain",
                )
            )
        return checks

    def _artifact_checks(self, path: Path) -> list[CheckResult]:
        """Hard artifact checks driven by real ffprobe/ffmpeg measurements."""
        if not path.is_file():
            return [
                CheckResult(
                    name="artifact_probe_valid",
                    passed=False,
                    severity="blocker",
                    message=f"rendered file missing: {path}",
                    expected="readable mp4",
                )
            ]
        try:
            from app.quality.probes import analyze_video

            analysis = analyze_video(path)
        except Exception as exc:  # noqa: BLE001 - any probe failure is a hard blocker
            return [
                CheckResult(
                    name="artifact_probe_valid",
                    passed=False,
                    severity="blocker",
                    message=f"ffprobe/ffmpeg analysis failed: {exc}",
                    expected="valid H.264/AAC MP4",
                    suggestion="inspect the rendered MP4 with ffprobe and ffmpeg",
                )
            ]
        streams = analysis.streams
        defects = analysis.defects
        expected_w = self.config.media.width
        expected_h = self.config.media.height
        resolution_ok = streams.width == expected_w and streams.height == expected_h
        bitrate_ok = streams.bitrate_bps > 0 and streams.video_bitrate_bps > 0
        lufs = defects.integrated_lufs
        peak = defects.true_peak_db
        return [
            CheckResult(
                name="ffprobe_exact_resolution",
                passed=resolution_ok,
                severity="blocker",
                message=f"got {streams.width}x{streams.height}, expected {expected_w}x{expected_h}",
                measured=streams.width / streams.height if streams.height else 0.0,
                expected=f"{expected_w}x{expected_h}",
                suggestion="fix the rendering canvas or export profile",
            ),
            CheckResult(
                name="ffprobe_h264_aac",
                passed=streams.has_video and streams.has_audio
                and streams.video_codec == "h264" and streams.audio_codec == "aac",
                severity="blocker",
                message=f"streams: {streams.video_codec or 'none'}/{streams.audio_codec or 'none'}",
                expected="h264/aac",
                suggestion="encode with libx264 + aac",
            ),
            CheckResult(
                name="ffprobe_nonzero_bitrate",
                passed=bitrate_ok,
                severity="blocker",
                message=f"format bitrate {streams.bitrate_bps} bps, video bitrate {streams.video_bitrate_bps} bps",
                measured=float(streams.bitrate_bps),
                expected=">0 bps",
                suggestion="re-encode the final MP4; an empty or truncated mux has zero bitrate",
            ),
            CheckResult(
                name="ffprobe_av_duration_delta",
                passed=streams.duration_delta_seconds <= _MAX_AV_DELTA_SECONDS,
                severity="blocker",
                message=(
                    f"video {streams.video_duration_seconds:.2f}s vs audio "
                    f"{streams.audio_duration_seconds:.2f}s (delta {streams.duration_delta_seconds:.2f}s)"
                ),
                measured=round(streams.duration_delta_seconds, 3),
                expected=f"<={_MAX_AV_DELTA_SECONDS}s",
                suggestion="check the audio mix chain and mux -shortest handling",
            ),
            CheckResult(
                name="ffmpeg_no_black_spans",
                passed=defects.max_black_seconds < _MAX_BLACK_SECONDS,
                severity="blocker",
                message=f"longest full-black span {defects.max_black_seconds:.2f}s",
                measured=round(defects.max_black_seconds, 3),
                expected=f"<{_MAX_BLACK_SECONDS}s",
                suggestion="remove blank leading/trailing frames or failed scene renders",
            ),
            CheckResult(
                name="ffmpeg_no_frozen_spans",
                passed=defects.max_freeze_seconds < _MAX_FREEZE_SECONDS,
                severity="blocker",
                message=f"longest frozen video span {defects.max_freeze_seconds:.2f}s",
                measured=round(defects.max_freeze_seconds, 3),
                expected=f"<{_MAX_FREEZE_SECONDS}s",
                suggestion="add motion to static scenes or fix a stalled timeline",
            ),
            CheckResult(
                name="ffmpeg_audio_not_near_silent",
                passed=lufs is not None and lufs >= _MIN_LOUDNESS_LUFS,
                severity="blocker",
                message="integrated loudness unavailable" if lufs is None else f"integrated loudness {lufs:.1f} LUFS",
                measured=lufs,
                expected=f">={_MIN_LOUDNESS_LUFS} LUFS",
                suggestion="check TTS output and the loudnorm mix chain",
            ),
            CheckResult(
                name="ffmpeg_audio_no_clipping",
                passed=peak is not None and peak <= _MAX_TRUE_PEAK_DBTP,
                severity="blocker",
                message="true peak unavailable" if peak is None else f"true peak {peak:.1f} dBTP",
                measured=peak,
                expected=f"<={_MAX_TRUE_PEAK_DBTP} dBTP",
                suggestion="lower loudnorm TP target or add a limiter before encoding",
            ),
            CheckResult(
                name="ffmpeg_no_glitch_frames",
                passed=not defects.glitch_frames,
                severity="warning",
                message=(
                    ""
                    if not defects.glitch_frames
                    else "single-frame glitches: "
                    + ", ".join(
                        f"#{frame.index} {frame.kind} ({frame.score:.1f})"
                        for frame in defects.glitch_frames[:5]
                    )
                ),
                measured=float(len(defects.glitch_frames)),
                expected="0 single-frame black flashes or visual spikes",
                suggestion="inspect qa_contact_sheet.jpg and check the scene timeline for transient renders",
            ),
        ]

    def _safe_zone_checks(
        self,
        captions: CaptionSet | None,
        overlay_boxes: Sequence[SafeZoneBox] | None,
    ) -> list[CheckResult]:
        """Validate caption/overlay coordinates against the Shorts reserved areas."""
        if self.config.media.orientation != "portrait":
            return []
        boxes: list[SafeZoneBox] = list(overlay_boxes or [])
        if not boxes and captions is not None and self.config.pipeline.enable_captions:
            boxes = [
                caption_box(
                    f"caption-{cue.index:03d}",
                    cue.text,
                    font_size=56,
                    width=self.config.media.width,
                    height=self.config.media.height,
                )
                for cue in captions.cues
            ]
        if not boxes:
            return []
        return [
            validate_shorts_safe_zone(
                boxes,
                width=self.config.media.width,
                height=self.config.media.height,
            )
        ]

    def _research_checks(self, research) -> list[CheckResult]:
        """Evidence bar for long-form: claims should be backed by 2+ sources.

        Warning severity by design. Zero corroboration is a *risk signal*
        (every claim rests on a single source) rather than proof of error -
        a niche topic may legitimately have exactly one good source.
        """
        if research is None or not research.sources:
            return []
        if self.config.pipeline.profile != "long":
            return []
        corroborated = research.corroborated_count
        return [
            CheckResult(
                name="research_corroboration",
                passed=corroborated > 0,
                severity="warning",
                message=f"{corroborated}/{len(research.fact_provenance)} facts corroborated by 2+ sources",
                measured=float(corroborated),
                expected=">0 corroborated facts",
                suggestion="add a second permitted source or soften single-source claims",
            )
        ]

    def _silence_checks(self, ratio: float | None) -> list[CheckResult]:
        """Dead-air gate: too much silence means a pacing or TTS bug.

        The ratio is measured by the editor (ffmpeg silencedetect) and is
        optional because the mock editor and probes without audio skip it.
        Warning severity: a silent stretch is a quality problem worth fixing,
        not a reason to discard an otherwise good render.
        """
        if ratio is None:
            return []
        limit = self.config.quality.max_silence_ratio
        return [
            CheckResult(
                name="audio_silence_ratio",
                passed=0.0 <= ratio <= limit,
                severity="warning",
                message=f"{ratio:.0%} of the audio is silent (limit {limit:.0%})",
                measured=round(ratio, 3),
                expected=f"<={limit}",
                suggestion="trim gaps between beats or raise narration speed",
            )
        ]

    def _length_agreement_checks(self, video: MediaInfo, narration: Narration | None) -> list[CheckResult]:
        """Video and narration must agree on length (blocker).

        Two real bugs motivated this gate: a duplicated final beat left the
        narration file ~6s longer than the video, and a loudnorm/amix
        interaction trimmed ~3s of narration from every mixed render. Both
        shipped because every other check passed - duration-in-range is far
        too loose to catch a few lost seconds.
        """
        if narration is None:
            return []
        tolerance = 0.75
        delta = abs(video.duration_seconds - narration.duration_seconds)
        return [
            CheckResult(
                name="video_narration_length_match",
                passed=delta <= tolerance,
                severity="blocker",
                message=(
                    f"video {video.duration_seconds:.2f}s vs narration "
                    f"{narration.duration_seconds:.2f}s (delta {delta:.2f}s)"
                ),
                measured=round(delta, 3),
                expected=f"<={tolerance}s",
                suggestion="check the audio mix chain (loudnorm/amix) and beat concat",
            )
        ]

    def _narration_checks(self, narration: Narration | None) -> list[CheckResult]:
        if narration is None:
            return [CheckResult(name="narration_exists", passed=False, severity="blocker", message="no narration")]
        audio = Path(narration.audio_path)
        return [
            CheckResult(
                name="narration_exists",
                passed=audio.is_file(),
                severity="blocker",
                measured=float(audio.stat().st_size) if audio.is_file() else 0.0,
                expected="wav file",
            ),
            CheckResult(
                name="narration_matches_target",
                passed=self.config.media.min_duration_seconds * 0.4
                <= narration.duration_seconds
                <= self.config.media.max_duration_seconds,
                severity="warning",
                measured=narration.duration_seconds,
                expected="within duration budget",
            ),
        ]

    def _script_checks(self, script: Script | None) -> list[CheckResult]:
        if script is None:
            return [CheckResult(name="script_exists", passed=False, severity="blocker", message="no script")]
        words = script.word_count
        estimated = words / 2.6
        return [
            CheckResult(
                name="script_exists",
                passed=True,
                measured=float(words),
                expected=">10 words",
            ),
            CheckResult(
                name="script_has_hook",
                passed=any(beat.label == "hook" for beat in script.beats),
                severity="blocker",
                message="no hook beat",
                suggestion="first beat must be labelled hook",
            ),
            CheckResult(
                name="script_originality_statement",
                passed=bool(script.originality_statement.strip()),
                severity="warning",
                message="script should carry an originality statement",
            ),
            CheckResult(
                name="script_fits_duration",
                passed=estimated <= self.config.media.max_duration_seconds * 1.15,
                severity="warning",
                measured=round(estimated, 1),
                expected=f"<= {self.config.media.max_duration_seconds * 1.15:.0f}s spoken",
                suggestion="trim beats or raise narration speed",
            ),
        ]

    def _storyboard_checks(self, storyboard: Storyboard | None) -> list[CheckResult]:
        if storyboard is None:
            return [CheckResult(name="storyboard_exists", passed=False, severity="blocker", message="no storyboard")]
        return [
            CheckResult(
                name="storyboard_exists",
                passed=len(storyboard.shots) > 0,
                severity="blocker",
                measured=float(len(storyboard.shots)),
                expected=">=1 shot",
            ),
            CheckResult(
                name="storyboard_aspect",
                passed=storyboard.width == self.config.media.width
                and storyboard.height == self.config.media.height,
                severity="blocker",
                measured=storyboard.width / storyboard.height,
                expected="0.5625",
            ),
            CheckResult(
                name="storyboard_continuity",
                passed=_is_continuous(storyboard),
                severity="warning",
                message="gaps or overlaps between shots",
                suggestion="align start_seconds with cumulative durations",
            ),
        ]

    def _caption_checks(self, captions: CaptionSet | None, narration: Narration | None) -> list[CheckResult]:
        if captions is None or not self.config.pipeline.enable_captions:
            return []
        if not captions.cues:
            return [CheckResult(name="captions_present", passed=False, severity="blocker", message="no caption cues")]
        cps = _caption_cps(captions)
        ordered = all(
            captions.cues[i].end_seconds <= captions.cues[i + 1].start_seconds + 0.01
            for i in range(len(captions.cues) - 1)
        )
        within_audio = narration is None or captions.cues[-1].end_seconds <= narration.duration_seconds + 0.5
        return [
            CheckResult(
                name="captions_present",
                passed=Path(captions.srt_path).is_file(),
                severity="blocker",
                measured=float(len(captions.cues)),
                expected="srt + vtt files",
            ),
            CheckResult(
                name="caption_read_speed",
                passed=self.config.quality.min_caption_cps <= cps <= self.config.quality.max_caption_cps,
                severity="warning",
                measured=round(cps, 1),
                expected=f"{self.config.quality.min_caption_cps}-{self.config.quality.max_caption_cps} cps",
                suggestion="re-chunk cues",
            ),
            CheckResult(
                name="caption_order",
                passed=ordered,
                severity="blocker",
                message="cue times overlap or are out of order",
            ),
            CheckResult(
                name="caption_within_audio",
                passed=within_audio,
                severity="warning",
                message="captions extend beyond narration",
            ),
        ]

    def _music_checks(self, music: MusicBed | None) -> list[CheckResult]:
        if music is None or not self.config.pipeline.enable_music:
            return []
        return [
            CheckResult(
                name="music_licensed",
                passed=music.license.value in {"generated", "cc0", "public_domain", "cc_by", "permitted"},
                severity="blocker",
                message=f"music licence {music.license.value}",
                expected="auditable permissive licence",
            ),
            CheckResult(
                name="music_attribution",
                passed=music.license.value != "cc_by" or bool(music.attribution.strip()),
                severity="blocker",
                message="CC-BY track without attribution text",
            ),
            CheckResult(
                name="music_exists",
                passed=Path(music.track_path).is_file(),
                severity="blocker",
                expected="audio file",
            ),
        ]

    def _thumbnail_checks(self, thumbnail: Thumbnail | None) -> list[CheckResult]:
        if thumbnail is None:
            return [CheckResult(name="thumbnail_exists", passed=False, severity="blocker", message="no thumbnail")]
        size_ok = thumbnail.width >= 1280 and thumbnail.height >= 720
        return [
            CheckResult(
                name="thumbnail_exists",
                passed=Path(thumbnail.path).is_file(),
                severity="blocker",
                expected="png file",
            ),
            CheckResult(
                name="thumbnail_size",
                passed=size_ok and thumbnail.width / thumbnail.height >= 1.2,
                severity="warning",
                measured=thumbnail.width / thumbnail.height,
                expected="1280x720 (16:9)",
                suggestion="YouTube thumbnails are 16:9; Shorts channel art should match",
            ),
            CheckResult(
                name="thumbnail_headline",
                passed=bool(thumbnail.headline.strip()),
                severity="warning",
                message="empty thumbnail headline",
            ),
        ]

    def _metadata_checks(self, metadata: VideoMetadata | None) -> list[CheckResult]:
        if metadata is None:
            return [CheckResult(name="metadata_exists", passed=False, severity="blocker", message="no metadata")]
        return [
            CheckResult(
                name="metadata_exists",
                passed=True,
                measured=1.0,
            ),
            CheckResult(
                name="title_length",
                passed=len(metadata.title) <= _TITLE_MAX and len(metadata.title) >= 10,
                severity="blocker",
                measured=float(len(metadata.title)),
                expected=f"10-{_TITLE_MAX} chars",
            ),
            CheckResult(
                name="description_length",
                passed=len(metadata.description) <= _DESC_MAX,
                severity="blocker",
                measured=float(len(metadata.description)),
                expected=f"<={_DESC_MAX} chars",
            ),
            CheckResult(
                name="has_tags",
                passed=len(metadata.tags) >= 3,
                severity="warning",
                measured=float(len(metadata.tags)),
                expected=">=3 tags",
            ),
            CheckResult(
                name="privacy_safe_default",
                passed=metadata.privacy in {"private", "unlisted", "scheduled"},
                severity="warning",
                message=f"privacy={metadata.privacy}",
                suggestion="first uploads should be private/unlisted for manual review",
            ),
        ]


def _score(checks: list[CheckResult]) -> float:
    if not checks:
        return 0.0
    weight = {"blocker": 3.0, "warning": 1.0, "info": 0.25}
    total = sum(weight[c.severity] for c in checks)
    earned = sum(weight[c.severity] for c in checks if c.passed)
    return round(earned / total, 4)


def _is_continuous(storyboard: Storyboard) -> bool:
    cursor = 0.0
    for shot in storyboard.shots:
        if abs(shot.start_seconds - cursor) > 0.15:
            return False
        cursor += shot.duration_seconds
    return True


def _caption_cps(captions: CaptionSet) -> float:
    from app.captions.generator import caption_cps

    return caption_cps(list(captions.cues))


def build_quality_runner(config: Config) -> QualityRunner:
    return QualityRunner(config)


__all__ = ["QualityRunner", "build_quality_runner"]