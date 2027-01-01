"""Tests for the Colab/remote-worker bundle handoff.

Hermetic: covers export shape, checksum verification, tamper/corruption
refusal, wrong-stage/job refusal, clobber protection, import-to-resume flow,
and the empty-outputs contract. No network, no Colab required.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.agents.job_store import JobStore
from app.agents.worker import export_job_bundle, import_job_bundle
from app.core.enums import Stage, StageStatus
from app.core.errors import JobError, JobNotFoundError
from app.core.ids import new_id
from app.core.types import PipelineContext


def _job(store: JobStore, topic: str) -> str:
    job_id = new_id("wk")
    store.create_job(job_id, "short", topic)
    store.save_context(
        job_id,
        PipelineContext(job_id=job_id, seed_topic=topic, config_fingerprint="test"),
    )
    return job_id


def _tiny_clip(path: Path, seconds: float = 2.0) -> Path:
    from app.core.ffmpeg import run_ffmpeg

    run_ffmpeg(
        [
            "-f", "lavfi", "-i", f"color=c=0x336699:s=320x568:r=12:d={seconds}",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            str(path),
        ],
        timeout=300,
    )
    return path


def _results_with_clip(bundle: Path, shot_id: str, filename: str) -> None:
    (bundle / "outputs").mkdir(parents=True, exist_ok=True)
    (bundle / "outputs" / RESULTS_NAME) if False else None
    payload = {
        "clips": [
            {
                "shot_id": shot_id,
                "file": filename,
                "duration_seconds": 2.0,
                "fps": 12,
                "width": 320,
                "height": 568,
                "provider": "colab-worker",
                "model": "remote-test",
                "prompt": "test b-roll",
                "license": "generated",
            }
        ]
    }
    (bundle / "outputs" / "results.json").write_text(json.dumps(payload), encoding="utf-8")


RESULTS_NAME = "results.json"


# --------------------------------------------------------------------------- #
# export
# --------------------------------------------------------------------------- #
def test_export_creates_verified_bundle(config, tmp_path: Path) -> None:
    store = JobStore(config.paths.jobs_db)
    job_id = _job(store, "worker export topic")
    report = export_job_bundle(config, store, job_id, Stage.VIDEO_GENERATION)

    assert report.job_id == job_id and report.stage == "video_generation"
    bundle = report.path
    assert (bundle / "manifest.json").is_file()
    assert (bundle / "context.json").is_file()
    assert (bundle / "config.json").is_file()
    assert (bundle / "outputs").is_dir()
    manifest = json.loads((bundle / "manifest.json").read_text())
    assert manifest["job_id"] == job_id
    assert manifest["stage"] == "video_generation"
    assert "worker_contract" in manifest
    assert manifest["files"]["context.json"], "checksums recorded"


def test_export_refuses_completed_stage(config) -> None:
    store = JobStore(config.paths.jobs_db)
    job_id = _job(store, "completed stage topic")
    store.mark_completed(job_id, Stage.RESEARCH, {})
    with pytest.raises(JobError, match="already COMPLETED"):
        export_job_bundle(config, store, job_id, Stage.RESEARCH)


def test_export_is_idempotent(config) -> None:
    store = JobStore(config.paths.jobs_db)
    job_id = _job(store, "idempotent export topic")
    first = export_job_bundle(config, store, job_id, Stage.VIDEO_GENERATION)
    second = export_job_bundle(config, store, job_id, Stage.VIDEO_GENERATION)
    assert first.path == second.path
    assert not any(first.path.glob("*.bak"))


def test_export_unknown_job_fails(config) -> None:
    store = JobStore(config.paths.jobs_db)
    with pytest.raises(JobNotFoundError):
        export_job_bundle(config, store, "no-such-job", Stage.VIDEO_GENERATION)


# --------------------------------------------------------------------------- #
# import: verification + refusals
# --------------------------------------------------------------------------- #
def _exported(config, store: JobStore, topic: str, stage: Stage = Stage.VIDEO_GENERATION):
    job_id = _job(store, topic)
    report = export_job_bundle(config, store, job_id, stage)
    return job_id, report.path


def test_import_marks_stage_completed_and_stores_clips(config, tmp_path: Path) -> None:
    store = JobStore(config.paths.jobs_db)
    job_id, bundle = _exported(config, store, "import happy path")
    _tiny_clip(bundle / "outputs" / "shot-01.mp4")
    _results_with_clip(bundle, "shot-01", "shot-01.mp4")

    imported_job, clips = import_job_bundle(config, store, bundle, job_id, Stage.VIDEO_GENERATION)
    assert imported_job == job_id and clips == 1
    assert store.stage_status(job_id, Stage.VIDEO_GENERATION) is StageStatus.COMPLETED
    payload = store.stage_payload(job_id, Stage.VIDEO_GENERATION)
    assert payload["clips"][0]["shot_id"] == "shot-01"
    assert Path(payload["clips"][0]["path"]).is_file(), "clip copied into the job tree"
    assert payload["clips"][0]["provider"] == "colab-worker"


def test_import_refuses_corrupted_bundle(config, tmp_path: Path) -> None:
    store = JobStore(config.paths.jobs_db)
    job_id, bundle = _exported(config, store, "tamper detection topic")
    (bundle / "outputs" / "shot-01.mp4")
    _tiny_clip(bundle / "outputs" / "shot-01.mp4")
    _results_with_clip(bundle, "shot-01", "shot-01.mp4")
    (bundle / "context.json").write_text("{ tampered", encoding="utf-8")

    with pytest.raises(JobError, match="checksum mismatch"):
        import_job_bundle(config, store, bundle, job_id, Stage.VIDEO_GENERATION)
    assert store.stage_status(job_id, Stage.VIDEO_GENERATION) is StageStatus.PENDING, (
        "a refused import must not advance the job"
    )


def test_import_refuses_missing_manifest_file(config) -> None:
    store = JobStore(config.paths.jobs_db)
    job_id, bundle = _exported(config, store, "missing file topic")
    (bundle / "context.json").unlink()
    with pytest.raises(JobError, match="missing context.json|checksum"):
        import_job_bundle(config, store, bundle, job_id, Stage.VIDEO_GENERATION)


def test_import_refuses_wrong_job_or_stage(config) -> None:
    store = JobStore(config.paths.jobs_db)
    job_id, bundle = _exported(config, store, "wrong job topic")
    other = _job(store, "a different job")
    with pytest.raises(JobError, match="belongs to job"):
        import_job_bundle(config, store, bundle, other, Stage.VIDEO_GENERATION)
    with pytest.raises(JobError, match="exported for stage"):
        import_job_bundle(config, store, bundle, job_id, Stage.EDITING)


def test_import_refuses_clobbering_completed_stage(config, tmp_path: Path) -> None:
    store = JobStore(config.paths.jobs_db)
    job_id, bundle = _exported(config, store, "clobber protection topic")
    store.mark_completed(job_id, Stage.VIDEO_GENERATION, {"clips": []})
    _tiny_clip(bundle / "outputs" / "shot-01.mp4")
    _results_with_clip(bundle, "shot-01", "shot-01.mp4")
    with pytest.raises(JobError, match="refusing to clobber"):
        import_job_bundle(config, store, bundle, job_id, Stage.VIDEO_GENERATION)


def test_import_requires_results_json(config) -> None:
    store = JobStore(config.paths.jobs_db)
    job_id, bundle = _exported(config, store, "no results topic")
    with pytest.raises(JobError, match="results.json"):
        import_job_bundle(config, store, bundle, job_id, Stage.VIDEO_GENERATION)


def test_import_refuses_results_referencing_missing_file(config, tmp_path: Path) -> None:
    store = JobStore(config.paths.jobs_db)
    job_id, bundle = _exported(config, store, "ghost output topic")
    _results_with_clip(bundle, "shot-01", "shot-01.mp4")  # file never created
    with pytest.raises(JobError, match="missing output file"):
        import_job_bundle(config, store, bundle, job_id, Stage.VIDEO_GENERATION)


def test_import_not_a_bundle(config, tmp_path: Path) -> None:
    store = JobStore(config.paths.jobs_db)
    job_id = _job(store, "plain dir topic")
    with pytest.raises(JobError, match="not a worker bundle"):
        import_job_bundle(config, store, tmp_path, job_id, Stage.VIDEO_GENERATION)


# --------------------------------------------------------------------------- #
# end-to-end: export -> remote work -> import -> resume continues locally
# --------------------------------------------------------------------------- #
@pytest.mark.e2e
@pytest.mark.ffmpeg
def test_worker_handoff_then_resume_completes_pipeline(config) -> None:
    from app.agents import build_pipeline

    config.pipeline.enable_video_generation = True
    config.providers.video = "mock"
    config.quality.fail_on_blocker = False
    store = JobStore(config.paths.jobs_db)
    job_id = new_id("wkfull")
    store.create_job(job_id, "short", "remote worker full cycle")
    store.save_context(
        job_id,
        PipelineContext(job_id=job_id, seed_topic="remote worker full cycle", config_fingerprint="test"),
    )
    pipeline = build_pipeline(config, store)
    context = pipeline.run(job_id, stop_after=Stage.VISUALS)

    report = export_job_bundle(config, store, job_id, Stage.VIDEO_GENERATION)
    bundle = report.path
    shots = [shot.shot_id for shot in context.storyboard.shots]
    payload = {
        "clips": [
            {
                "shot_id": shots[0],
                "file": f"{shots[0]}.mp4",
                "duration_seconds": 2.0,
                "fps": 12,
                "width": 320,
                "height": 568,
                "provider": "colab-worker",
                "model": "remote-test",
                "prompt": "remote b-roll",
            }
        ]
    }
    _tiny_clip(bundle / "outputs" / f"{shots[0]}.mp4")
    (bundle / "outputs" / "results.json").write_text(json.dumps(payload), encoding="utf-8")

    imported_job, clips = import_job_bundle(config, store, bundle, job_id, Stage.VIDEO_GENERATION)
    assert clips == 1

    final = pipeline.run(job_id)
    assert final.final_video is not None, "pipeline must resume and finish after import"
    assert Path(final.final_video.path).is_file()
    imported_clip = store.stage_payload(job_id, Stage.VIDEO_GENERATION)["clips"][0]
    assert imported_clip["provider"] == "colab-worker", "remote clip must survive into the final render"