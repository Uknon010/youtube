"""Automated quality checks.

Every check is declarative: a name, a severity, a pass condition, and a
suggestion. The runner aggregates them into a :class:`QualityReport` with a
0..1 score, and the orchestrator turns blockers into a FAILED (but resumable)
job.

Design choice: checks measure the *artifact*, not the pipeline. A media file that
exists but is unusable must fail here - not silently upload.
"""

from __future__ import annotations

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
    Script,
    Storyboard,
    Thumbnail,
    VideoMetadata,
)

_logger = get_logger("quality.runner")

_TITLE_MAX = 100
_DESC_MAX = 5000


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
        research: "ResearchBundle | None" = None,
    ) -> QualityReport:
        checks: list[CheckResult] = []
        checks.extend(self._media_checks(video, editor_provider))
        if video is not None:
            checks.extend(self._length_agreement_checks(video, narration))
        checks.extend(self._narration_checks(narration))
        checks.extend(self._script_checks(script))
        checks.extend(self._storyboard_checks(storyboard))
        checks.extend(self._caption_checks(captions, narration))
        checks.extend(self._music_checks(music))
        checks.extend(self._thumbnail_checks(thumbnail))
        checks.extend(self._metadata_checks(metadata))
        checks.extend(self._silence_checks(audio_silence_ratio))
        checks.extend(self._research_checks(research))

        blockers = [c for c in checks if not c.passed and c.severity == "blocker"]
        warnings = [c for c in checks if not c.passed and c.severity == "warning"]
        score = _score(checks)
        passed = not blockers and score >= self.config.quality.min_acceptable_score
        report = QualityReport(checks=tuple(checks), score=score, passed=passed)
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
            target = self.config.quality.target_loudness_lufs
            tolerance = self.config.quality.loudness_tolerance_lu
            checks.append(
                CheckResult(
                    name="loudness_target",
                    passed=abs(video.audio_mean_volume_db - target) <= tolerance,
                    severity="warning",
                    message=f"integrated loudness {video.audio_mean_volume_db:.1f} LUFS",
                    measured=video.audio_mean_volume_db,
                    expected=f"{target}±{tolerance}",
                    suggestion="editor applies loudnorm=I=-14; verify the mix chain",
                )
            )
        return checks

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