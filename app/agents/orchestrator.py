"""Pipeline orchestrator.

Owns the execution model:

    for stage in Stage:
        if store says COMPLETED: rebuild outputs from the DB, continue
        if stage disabled: mark SKIPPED
        else: run it (retry policy around the handler), persist outputs

Every stage handler is a pure function ``ctx -> new_outputs``. Handlers never
touch the store; the orchestrator records results, which is why resume works
without any stage knowing about it: a restarted job replays COMPLETED payloads
from SQLite and re-enters at the first non-completed stage.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

from app.core.config import Config
from app.core.enums import Capability, JobStatus, Stage, StageStatus
from app.core.errors import QualityGateError, StageFailedError
from app.core.logging import get_logger
from app.core.providers.registry import get_typed
from app.core.errors import TransientError
from app.core.retry import RetryPolicy, run_with_retry
from app.core.types import PipelineContext
from app.agents.job_store import JobStore
from app.agents.topic_discovery import TopicSelector

_logger = get_logger("agents.orchestrator")


class Pipeline:
    """Runs (or resumes) a job through the stage graph."""

    def __init__(self, config: Config, store: JobStore) -> None:
        self.config = config
        self.store = store
        self._handlers: dict[Stage, Callable[[PipelineContext], dict[str, object]]] = {
            Stage.TOPIC_DISCOVERY: self._stage_topic_discovery,
            Stage.RESEARCH: self._stage_research,
            Stage.SCRIPTING: self._stage_scripting,
            Stage.STORYBOARD: self._stage_storyboard,
            Stage.VOICE: self._stage_voice,
            Stage.VISUALS: self._stage_visuals,
            Stage.VIDEO_GENERATION: self._stage_video_generation,
            Stage.CAPTIONS: self._stage_captions,
            Stage.MUSIC: self._stage_music,
            Stage.THUMBNAILS: self._stage_thumbnails,
            Stage.METADATA: self._stage_metadata,
            Stage.EDITING: self._stage_editing,
            Stage.QUALITY: self._stage_quality,
            Stage.PUBLISHING: self._stage_publishing,
            Stage.ANALYTICS: self._stage_analytics,
        }
        self._retry_policy = RetryPolicy(
            attempts=max(1, self.config.pipeline.retry_attempts),
            base_delay=1.0,
            max_delay=10.0,
        )

    # ------------------------------------------------------------------ #
    # Execution
    # ------------------------------------------------------------------ #
    def run(self, job_id: str, *, stop_after: Stage | None = None) -> PipelineContext:
        """Execute all pending stages; returns the final context."""
        job = self.store.get_job(job_id)
        context = self.store.load_context(job_id)
        _logger.info(
            "pipeline start",
            extra={
                "job_id": job_id,
                "seed_topic": context.seed_topic,
                "resuming": job.get("status") != JobStatus.PENDING.value,
                "config_fingerprint": context.config_fingerprint,
            },
        )
        self.store.set_job_status(job_id, JobStatus.RUNNING)

        stop = stop_after or self._stop_after_from_config()
        try:
            self._preflight_disk(job_id)
            for stage in Stage:
                status = self.store.stage_status(job_id, stage)
                if status is StageStatus.COMPLETED:
                    context = self._replay(job_id, stage, context)
                    continue
                if self._is_disabled(stage):
                    self.store.mark_skipped(job_id, stage, reason="disabled in config")
                    continue
                if self._beyond_stop(stage, stop):
                    self.store.mark_skipped(job_id, stage, reason="stop_after reached")
                    continue
                context = self._execute(job_id, stage, context)
        except StageFailedError as exc:
            self.store.set_job_status(job_id, JobStatus.FAILED, current_stage=exc.stage, error=str(exc))
            _logger.error("pipeline failed", extra={"job_id": job_id, "stage": exc.stage, "error": str(exc)})
            raise
        except Exception as exc:  # noqa: BLE001 - recorded, then re-raised for the CLI
            self.store.set_job_status(job_id, JobStatus.FAILED, current_stage="", error=str(exc))
            _logger.exception("pipeline crashed", extra={"job_id": job_id, "error": str(exc)})
            raise

        if stop is not None:
            self.store.set_job_status(job_id, JobStatus.RUNNING)
            _logger.info(
                "pipeline stopped at requested stage; resume continues",
                extra={"job_id": job_id, "stop_after": stop.value},
            )
        else:
            self.store.set_job_status(job_id, JobStatus.COMPLETED)
            _logger.info(
                "pipeline complete",
                extra={
                    "job_id": job_id,
                    "video": context.final_video.path if context.final_video else None,
                    "quality_passed": context.quality.passed if context.quality else None,
                },
            )
        return context

    # ------------------------------------------------------------------ #
    def _preflight_disk(self, job_id: str) -> None:
        """Refuse to start when the output volume is nearly full.

        A render that dies on ENOSPC halfway leaves a FAILED job (resumable)
        but wastes everything rendered so far; failing before stage 1 with a
        clear message is cheaper for the operator and for the disk.
        """
        import shutil as _shutil

        required_gb = max(0.0, float(self.config.pipeline.min_free_gb))
        if required_gb <= 0:
            return
        free_bytes = _shutil.disk_usage(self.config.paths.data_root).free
        free_gb = free_bytes / (1024**3)
        if free_gb < required_gb:
            raise StageFailedError(
                "preflight",
                f"only {free_gb:.1f}GB free on {self.config.paths.data_root} "
                f"(need {required_gb:.1f}GB); free space or lower YAF_PIPELINE_MIN_FREE_GB",
            )

    def _execute(self, job_id: str, stage: Stage, context: PipelineContext) -> PipelineContext:
        """Run one stage, retrying only *transient* failures.

        ``StageFailedError`` is deterministic by construction (missing
        inputs, originality violations, quality blockers): retrying it would
        re-execute an entire stage - a full re-render for editing, three more
        loudness passes for quality - with the same result. Only
        ``TransientError`` (network blips, endpoint 5xx) is worth another
        attempt, and the retry policy bounds those.
        """
        handler = self._handlers[stage]
        attempts = self.store.stage_attempts(job_id, stage)
        if status_failed_and_exhausted(attempts, self._retry_policy.attempts):
            self.store.reset_stage(job_id, stage)
        self.store.mark_running(job_id, stage)
        started = time.monotonic()
        try:
            outputs = run_with_retry(handler, self._retry_policy, (TransientError,), context)
        except StageFailedError as exc:
            self.store.mark_failed(job_id, stage, str(exc))
            raise StageFailedError(stage.value, str(exc), cause=exc.cause) from exc
        except Exception as exc:
            self.store.mark_failed(job_id, stage, f"{type(exc).__name__}: {exc}")
            raise StageFailedError(stage.value, f"{type(exc).__name__}: {exc}", cause=exc) from exc
        elapsed = round(time.monotonic() - started, 3)
        context = context.merged(**outputs)
        self.store.mark_completed(job_id, stage, _jsonable(outputs))
        self.store.save_context(job_id, context)
        _logger.info(
            "stage completed",
            extra={"job_id": job_id, "stage": stage.value, "seconds": elapsed, "outputs": sorted(outputs)},
        )
        return context

    def _replay(self, job_id: str, stage: Stage, context: PipelineContext) -> PipelineContext:
        payload = self.store.stage_payload(job_id, stage)
        if payload:
            merged = {**context.to_dict(), **payload}
            context = PipelineContext.model_validate(merged)
        _logger.debug("stage replayed from store", extra={"job_id": job_id, "stage": stage.value})
        return context

    def _stop_after_from_config(self) -> Stage | None:
        raw = self.config.pipeline.stop_after.strip().lower()
        if not raw:
            return None
        try:
            return Stage(raw)
        except ValueError:
            _logger.warning("unknown stop_after stage; ignoring", extra={"value": raw})
            return None

    @staticmethod
    def _beyond_stop(stage: Stage, stop: Stage | None) -> bool:
        if stop is None:
            return False
        return list(Stage).index(stage) > list(Stage).index(stop)

    def _is_disabled(self, stage: Stage) -> bool:
        pipeline = self.config.pipeline
        if stage is Stage.VIDEO_GENERATION and not pipeline.enable_video_generation:
            return True
        if stage is Stage.PUBLISHING and not pipeline.enable_publishing:
            return True
        if stage is Stage.ANALYTICS and not pipeline.enable_analytics:
            return True
        if stage is Stage.CAPTIONS and not pipeline.enable_captions:
            return True
        if stage is Stage.MUSIC and not pipeline.enable_music:
            return True
        return False

    # ------------------------------------------------------------------ #
    # Artifact persistence helper (canonical data/ dirs, best-effort)
    # ------------------------------------------------------------------ #
    def _persist_artifact(self, kind: str, ctx: PipelineContext, filename: str, payload: object) -> Path | None:
        """Write a stage artifact under ``data/<kind>/<job_id>/`` for audit.

        Best-effort: a disk hiccup must never fail the stage, but artifacts are
        the audit trail that lets you trace any video back to its script,
        sources, and licence evidence.
        """
        try:
            base = getattr(self.config.paths, kind)
            target = base / ctx.job_id / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            import json

            target.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
            return target
        except Exception as exc:  # noqa: BLE001 - deliberately best-effort
            _logger.warning("artifact persist failed", extra={"kind": kind, "error": str(exc)})
            return None

    # ------------------------------------------------------------------ #
    # Stage handlers (ctx -> outputs)
    # ------------------------------------------------------------------ #
    def _stage_topic_discovery(self, ctx: PipelineContext) -> dict[str, object]:
        from app.analytics import build_analytics_store

        prior: dict[str, float] = {}
        if self.config.providers.analytics == "mock":
            try:
                prior = build_analytics_store(self.config).topic_performance()
            except Exception as exc:  # noqa: BLE001 - prior is best-effort
                _logger.warning("analytics prior unavailable", extra={"error": str(exc)})
        llm = get_typed(Capability.LLM, self.config.providers.llm, object)
        selector = TopicSelector(llm, self.config, prior)
        selection = selector.discover(ctx.seed_topic)
        self._persist_artifact(
            "raw", ctx, "topic_selection.json", selection.to_dict()
        )
        return {"selection": selection}

    def _stage_research(self, ctx: PipelineContext) -> dict[str, object]:
        from app.research import build_research_service

        topic = ctx.selection.title if ctx.selection else ctx.seed_topic
        service = build_research_service(self.config)
        bundle = service.gather(topic, job_id=ctx.job_id)
        return {"research": bundle}

    def _stage_scripting(self, ctx: PipelineContext) -> dict[str, object]:
        from app.scripting import build_script_generator

        if ctx.research is None:
            raise StageFailedError("scripting", "research bundle missing")
        generator = build_script_generator(self.config)
        script = generator.generate(ctx.research)
        self._persist_artifact("scripts", ctx, "script.json", script.to_dict())
        return {"script": script}

    def _stage_storyboard(self, ctx: PipelineContext) -> dict[str, object]:
        from app.storyboard import build_storyboard_builder

        if ctx.script is None:
            raise StageFailedError("storyboard", "script missing")
        if ctx.narration is None:
            raise StageFailedError("storyboard", "narration missing (voice must run first)")
        builder = build_storyboard_builder(self.config)
        storyboard = builder.build(ctx.script, ctx.narration)
        self._persist_artifact("storyboards", ctx, "storyboard.json", storyboard.to_dict())
        return {"storyboard": storyboard}

    def _stage_voice(self, ctx: PipelineContext) -> dict[str, object]:
        from app.voice import build_voice_service

        if ctx.script is None:
            raise StageFailedError("voice", "script missing")
        service = build_voice_service(self.config)
        narration = service.narrate(
            ctx.script,
            output_path=self.config.paths.sub("audio", ctx.job_id, "narration.wav"),
        )
        return {"narration": narration}

    def _stage_visuals(self, ctx: PipelineContext) -> dict[str, object]:
        from app.visuals import build_visual_service

        if ctx.storyboard is None:
            raise StageFailedError("visuals", "storyboard missing")
        service = build_visual_service(self.config)
        visuals = service.render(ctx.storyboard, job_id=ctx.job_id)
        return {"visuals": visuals}

    def _stage_video_generation(self, ctx: PipelineContext) -> dict[str, object]:
        from app.video_generation import build_video_generation_service

        if ctx.storyboard is None:
            raise StageFailedError("video_generation", "storyboard missing")
        service = build_video_generation_service(self.config)
        service.ensure_ready()
        captions = self._timed_captions_for(ctx)
        clips = service.render_clips(
            ctx.storyboard,
            ctx.visuals,
            job_id=ctx.job_id,
            captions=captions,
            narration=ctx.narration,
        )
        return {"clips": clips}

    def _timed_captions_for(self, ctx: PipelineContext):
        """Build speech-timed captions early so HyperFrames kinetic text matches audio."""
        if ctx.captions is not None or ctx.script is None or ctx.narration is None:
            return ctx.captions
        from app.captions import CaptionGenerator

        job_dir = self.config.paths.job_dir(ctx.job_id)
        return CaptionGenerator().generate(
            ctx.script,
            ctx.narration,
            srt_path=job_dir / "captions.srt",
            vtt_path=job_dir / "captions.vtt",
        )

    def _stage_captions(self, ctx: PipelineContext) -> dict[str, object]:
        from app.captions import CaptionGenerator

        if ctx.script is None or ctx.narration is None:
            raise StageFailedError("captions", "script/narration missing")
        job_dir = self.config.paths.job_dir(ctx.job_id)
        srt = job_dir / "captions.srt"
        vtt = job_dir / "captions.vtt"
        captions = CaptionGenerator().generate(ctx.script, ctx.narration, srt_path=srt, vtt_path=vtt)
        return {"captions": captions}

    def _stage_music(self, ctx: PipelineContext) -> dict[str, object]:
        from app.editing import build_editing_service

        if ctx.narration is None:
            raise StageFailedError("music", "narration missing")
        service = build_editing_service(self.config)
        bed = service.fetch_music(
            job_id=ctx.job_id,
            mood="curious, calm, optimistic",
            duration=ctx.narration.duration_seconds,
        )
        return {"music": bed}

    def _stage_thumbnails(self, ctx: PipelineContext) -> dict[str, object]:
        from app.thumbnails import build_thumbnail_generator

        if ctx.storyboard is None or ctx.script is None:
            raise StageFailedError("thumbnails", "script/storyboard missing")
        generator = build_thumbnail_generator(self.config)
        thumbnail = generator.generate(
            topic=ctx.storyboard.topic,
            title=ctx.script.title_working,
            storyboard=ctx.storyboard,
            output_path=self.config.paths.sub("thumbnails", ctx.job_id, "thumbnail.png"),
        )
        return {"thumbnail": thumbnail}

    def _stage_metadata(self, ctx: PipelineContext) -> dict[str, object]:
        from app.publishing import build_metadata_builder

        if ctx.script is None or ctx.research is None:
            raise StageFailedError("metadata", "script/research missing")
        builder = build_metadata_builder(self.config)
        chapters = self._chapters_for(ctx)
        metadata = builder.build(
            script=ctx.script,
            research=ctx.research,
            thumbnail=ctx.thumbnail,
            hashtags=("shorts",) if self.config.pipeline.profile == "short" else ("tutorial", "explained"),
            chapters=chapters,
        )
        self._persist_artifact("published", ctx, "metadata.json", metadata.to_dict())
        return {"metadata": metadata}

    def _record_outcome(self, ctx: PipelineContext, report, video) -> None:
        """Feed the completed job back into selection priors (best-effort).

        This is the offline half of the analytics loop: quality score is the
        measurable retention proxy until real YouTube data exists. A failure
        here must never fail the pipeline.
        """
        try:
            from app.analytics import build_analytics_store

            topic = ctx.seed_topic
            store = build_analytics_store(self.config)
            store.record_outcome(
                job_id=ctx.job_id,
                topic=topic,
                profile=self.config.pipeline.profile,
                quality_score=report.score,
                quality_passed=report.passed,
                duration_seconds=video.duration_seconds,
            )
        except Exception as exc:  # noqa: BLE001 - feedback is best-effort
            _logger.warning("outcome recording failed", extra={"job_id": ctx.job_id, "error": str(exc)})

    def _chapters_for(self, ctx: PipelineContext) -> tuple[tuple[str, str], ...]:
        """YouTube chapter lines for long-form; empty for Shorts.

        Timestamps come from *measured* narration offsets, so chapters stay in
        sync with the actual audio even when pacing shifts during rendering.
        """
        if self.config.pipeline.profile != "long":
            return ()
        if ctx.script is None or ctx.narration is None:
            return ()
        offsets = ctx.narration.beat_offsets
        chapters: list[tuple[str, str]] = [("00:00", "Intro")]
        for index, beat in enumerate(ctx.script.beats):
            if not str(beat.label).startswith("section_") or index >= len(offsets):
                continue
            chapters.append((_chapter_stamp(offsets[index]), (beat.on_screen_text or beat.label.replace("section_", "Chapter ")).strip()))
        return tuple(chapters)

    def _stage_editing(self, ctx: PipelineContext) -> dict[str, object]:
        from app.editing import build_editing_service

        missing = [name for name, value in (
            ("storyboard", ctx.storyboard),
            ("visuals", ctx.visuals),
            ("narration", ctx.narration),
        ) if value is None or value == ()]
        if missing:
            raise StageFailedError("editing", f"missing inputs: {', '.join(missing)}")
        service = build_editing_service(self.config)
        info, music = service.render(
            job_id=ctx.job_id,
            storyboard=ctx.storyboard,
            visuals=ctx.visuals,
            clips=ctx.clips,
            narration=ctx.narration,
            captions=ctx.captions,
            music=ctx.music,
        )
        outputs: dict[str, object] = {"final_video": info}
        if music is not None:
            outputs["music"] = music
        return outputs

    def _stage_quality(self, ctx: PipelineContext) -> dict[str, object]:
        from app.quality import build_quality_runner

        if ctx.final_video is None:
            raise StageFailedError("quality", "no final video to check")
        video = ctx.final_video
        editor = get_typed(Capability.EDITOR, self.config.providers.editor, object)
        if self.config.providers.editor == "ffmpeg" and hasattr(editor, "measure_loudness"):
            loudness = editor.measure_loudness(Path(video.path))
            video = video.model_copy(update={
                "audio_mean_volume_db": loudness.get("integrated_lufs"),
                "audio_peak_db": loudness.get("true_peak_db"),
            })
        silence_ratio: float | None = None
        if self.config.providers.editor == "ffmpeg" and hasattr(editor, "silence_ratio"):
            try:
                silence_ratio = editor.silence_ratio(Path(video.path))
            except Exception as exc:  # noqa: BLE001 - measurement is best-effort
                _logger.warning("silence measurement failed", extra={"error": str(exc)})
        runner = build_quality_runner(self.config)
        report = runner.run(
            video=video,
            narration=ctx.narration,
            script=ctx.script,
            storyboard=ctx.storyboard,
            captions=ctx.captions,
            music=ctx.music,
            thumbnail=ctx.thumbnail,
            metadata=ctx.metadata,
            editor_provider=self.config.providers.editor,
            audio_silence_ratio=silence_ratio,
            deep_probe=self.config.providers.editor == "ffmpeg" or self.config.quality.fail_on_blocker,
            overlay_boxes=self._hyperframes_overlay_boxes(ctx),
        )
        self._persist_artifact("published", ctx, "quality_report.json", report.to_dict())
        if ctx.storyboard is not None and ctx.storyboard.shots:
            from app.quality.contact_sheet import generate_contact_sheet

            sheet_path = self.config.paths.published / ctx.job_id / "qa_contact_sheet.jpg"
            try:
                generate_contact_sheet(Path(video.path), ctx.storyboard.shots, sheet_path)
            except Exception as exc:  # noqa: BLE001 - visual QA aid must never block the gate
                _logger.warning("contact sheet failed", extra={"error": str(exc)})
        self._record_outcome(ctx, report, video)
        outputs: dict[str, object] = {"quality": report, "final_video": video}
        if self.config.quality.fail_on_blocker and not report.passed:
            failed = "; ".join(report.failure_reasons) or "score below threshold"
            raise StageFailedError("quality", f"quality gate failed: {failed}")
        return outputs

    def _hyperframes_overlay_boxes(self, ctx: PipelineContext):
        """Read actual caption/headline coordinates from the HyperFrames manifest."""
        from app.quality.safe_zone import (
            SafeZoneBox,
            caption_box,
            overlay_boxes_from_manifest,
            portrait_layout,
            scene_content_box,
        )

        width, height = self.config.media.width, self.config.media.height
        if self.config.media.orientation != "portrait":
            return []
        clips_dir = self.config.paths.sub("clips", ctx.job_id, "")
        manifests = sorted(clips_dir.glob("*-hyperframes/manifest.json")) if clips_dir.is_dir() else []
        if manifests:
            try:
                import json

                payload = json.loads(manifests[-1].read_text(encoding="utf-8"))
                boxes = overlay_boxes_from_manifest(payload, width=width, height=height)
                if boxes:
                    return boxes
            except Exception as exc:  # noqa: BLE001 - fall back to caption-derived boxes
                _logger.warning("could not read HyperFrames manifest", extra={"error": str(exc)})
        if ctx.captions is None:
            return []
        style = self.config.video_model.style
        layout = portrait_layout(width, height, style)
        boxes: list[SafeZoneBox] = [
            caption_box(
                f"caption-{cue.index:03d}",
                cue.text,
                font_size=56,
                width=width,
                height=height,
                bottom_from_edge=layout["caption_bottom"],
                style=style,
            )
            for cue in ctx.captions.cues
        ]
        if ctx.storyboard is not None and ctx.storyboard.shots:
            for shot in ctx.storyboard.shots:
                boxes.append(
                    scene_content_box(
                        f"scene-content-{shot.shot_id}",
                        shot.on_screen_text or shot.caption or shot.beat_label,
                        shot.beat_label,
                        font_size=80,
                        eyebrow_size=30,
                        width=width,
                        height=height,
                        style=style,
                    )
                )
        else:
            boxes.append(
                scene_content_box(
                    "scene-content",
                    "Headline",
                    "Hook",
                    font_size=80,
                    eyebrow_size=30,
                    width=width,
                    height=height,
                    style=style,
                )
            )
        return boxes

    def _stage_publishing(self, ctx: PipelineContext) -> dict[str, object]:
        from app.publishing import build_publishing_provider, receipt_from
        from app.core.providers.base import PublishRequest

        if self.config.quality.fail_on_blocker and (ctx.quality is None or not ctx.quality.passed):
            reasons = "; ".join(ctx.quality.failure_reasons) if ctx.quality else "quality report missing"
            raise StageFailedError("publishing", f"publishing blocked by quality gate: {reasons}")
        if ctx.final_video is None or ctx.metadata is None:
            raise StageFailedError("publishing", "video/metadata missing")
        provider = build_publishing_provider(self.config)
        result = provider.publish(
            PublishRequest(
                video_path=Path(ctx.final_video.path),
                metadata=ctx.metadata,
                thumbnail_path=Path(ctx.thumbnail.path) if ctx.thumbnail else None,
                privacy=ctx.metadata.privacy,
                schedule_at=ctx.metadata.schedule_at,
                dry_run=self.config.youtube.dry_run,
            )
        )
        receipt = receipt_from(result)
        if ctx.metadata is not None:
            updated = ctx.metadata.model_copy(update={"privacy": ctx.metadata.privacy})
            outputs = {"receipt": receipt, "metadata": updated}
        else:
            outputs = {"receipt": receipt}
        _logger.info(
            "publish stage done",
            extra={"job_id": ctx.job_id, "provider": result.provider, "status": result.status, "dry_run": result.dry_run},
        )
        return outputs

    def _stage_analytics(self, ctx: PipelineContext) -> dict[str, object]:
        from app.analytics import build_analytics_service

        service = build_analytics_service(self.config)
        video_ids: tuple[str, ...] = ()
        if ctx.receipt is not None and ctx.receipt.video_id:
            video_ids = (ctx.receipt.video_id,)
        snapshots = service.collect(
            video_ids,
            job_id=ctx.job_id,
            topic=ctx.seed_topic,
        )
        return {"extras": {**(ctx.extras or {}), "analytics_snapshots": len(snapshots)}}


def _chapter_stamp(seconds: float) -> str:
    """Format 0-based seconds as YouTube chapter timestamps (HH:MM:SS/ MM:SS)."""
    total = max(0, int(round(seconds)))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"


def status_failed_and_exhausted(attempts: int, max_attempts: int) -> bool:
    return attempts >= max_attempts


def _jsonable(value: object) -> object:
    """Convert stage outputs into JSON-safe structures for the job store.

    pydantic models must be dumped (not ``str()``-ed) so a resumed job can
    rebuild typed objects; ``default=str`` would freeze them as repr strings.
    """
    from pydantic import BaseModel

    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Stage):
        return value.value
    return value


def build_pipeline(config: Config, store: JobStore | None = None) -> Pipeline:
    if store is None:
        store = JobStore(config.paths.jobs_db)
    return Pipeline(config, store)


__all__ = ["Pipeline", "build_pipeline", "status_failed_and_exhausted"]