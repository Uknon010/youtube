"""Unit tests for the job store and resume semantics."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.agents.job_store import JobStore, build_job_store
from app.core.enums import JobStatus, Stage, StageStatus
from app.core.errors import JobNotFoundError
from app.core.types import PipelineContext


@pytest.fixture()
def store(config) -> JobStore:
    return build_job_store(config.paths.jobs_db)


def test_create_job_initialises_all_stages_pending(store: JobStore) -> None:
    store.create_job("job_t1", "short", "ai video")
    for stage in Stage:
        assert store.stage_status("job_t1", stage) is StageStatus.PENDING
    assert store.get_job("job_t1")["status"] == JobStatus.PENDING.value


def test_stage_lifecycle_transitions(store: JobStore) -> None:
    store.create_job("job_t2", "short", "x")
    store.mark_running("job_t2", Stage.RESEARCH)
    assert store.stage_status("job_t2", Stage.RESEARCH) is StageStatus.RUNNING
    assert store.stage_attempts("job_t2", Stage.RESEARCH) == 1
    assert store.get_job("job_t2")["status"] == JobStatus.RUNNING.value

    store.mark_completed("job_t2", Stage.RESEARCH, {"research": {"topic": "x"}})
    assert store.stage_status("job_t2", Stage.RESEARCH) is StageStatus.COMPLETED
    payload = store.stage_payload("job_t2", Stage.RESEARCH)
    assert payload == {"research": {"topic": "x"}}


def test_failure_records_error_and_is_resumable(store: JobStore) -> None:
    store.create_job("job_t3", "short", "x")
    store.mark_running("job_t3", Stage.EDITING)
    store.mark_failed("job_t3", Stage.EDITING, "boom at render")

    row = store.get_job("job_t3")
    assert row["status"] == JobStatus.FAILED.value
    assert "boom" in str(row["error"])
    assert store.stage_status("job_t3", Stage.EDITING) is StageStatus.FAILED

    store.reset_stage("job_t3", Stage.EDITING)
    assert store.stage_status("job_t3", Stage.EDITING) is StageStatus.PENDING


def test_first_pending_stage_is_the_resume_point(store: JobStore) -> None:
    store.create_job("job_t4", "short", "x")
    for stage in (Stage.TOPIC_DISCOVERY, Stage.RESEARCH, Stage.SCRIPTING):
        store.mark_completed("job_t4", stage, {})
    assert store.first_pending_stage("job_t4") is Stage.VOICE
    assert Stage.RESEARCH in store.completed_stages("job_t4")
    assert len(store.completed_stages("job_t4")) == 3


def test_context_roundtrip(store: JobStore) -> None:
    store.create_job("job_t5", "short", "seed topic")
    context = PipelineContext(job_id="job_t5", seed_topic="seed topic")
    context = context.merged(extras={"render_seconds": 12.5})
    store.save_context("job_t5", context)
    loaded = store.load_context("job_t5")
    assert loaded.seed_topic == "seed topic"
    assert loaded.extras == {"render_seconds": 12.5}


def test_completed_stages_survive_a_restart(config) -> None:
    store_a = build_job_store(config.paths.jobs_db)
    store_a.create_job("job_t6", "short", "x")
    store_a.mark_completed("job_t6", Stage.TOPIC_DISCOVERY, {"selection": {}})
    del store_a

    store_b = build_job_store(config.paths.jobs_db)
    assert Stage.TOPIC_DISCOVERY in store_b.completed_stages("job_t6")
    assert store_b.first_pending_stage("job_t6") is Stage.RESEARCH


def test_skipped_stage_status_and_reason(store: JobStore) -> None:
    store.create_job("job_t7", "short", "x")
    store.mark_skipped("job_t7", Stage.PUBLISHING, "disabled in config")
    assert store.stage_status("job_t7", Stage.PUBLISHING) is StageStatus.SKIPPED
    rows = {row["stage"]: row for row in store.stage_report("job_t7")}
    assert rows[Stage.PUBLISHING.value]["status"] == StageStatus.SKIPPED.value


def test_missing_job_raises(store: JobStore) -> None:
    with pytest.raises(JobNotFoundError):
        store.get_job("nope")


def test_list_jobs_filters_by_status(store: JobStore) -> None:
    store.create_job("job_a", "short", "a")
    store.create_job("job_b", "short", "b")
    store.set_job_status("job_a", JobStatus.COMPLETED)
    completed = store.list_jobs(status=JobStatus.COMPLETED.value)
    assert [job["job_id"] for job in completed] == ["job_a"]
    assert len(store.list_jobs()) == 2


def test_job_meta_json_extension(store: JobStore) -> None:
    store.create_job("job_t8", "short", "x")
    store.set_job_meta("job_t8", "context", {"job_id": "job_t8", "seed_topic": "x"})
    assert store.get_job_meta("job_t8", "context")["seed_topic"] == "x"


def test_failed_job_preserves_completed_outputs(store: JobStore) -> None:
    store.create_job("job_t9", "short", "x")
    for stage in (Stage.TOPIC_DISCOVERY, Stage.RESEARCH, Stage.SCRIPTING):
        store.mark_completed("job_t9", stage, {})
    store.mark_running("job_t9", Stage.EDITING)
    store.mark_failed("job_t9", Stage.EDITING, "render crash")
    assert store.stage_payload("job_t9", Stage.SCRIPTING) == {}
    assert store.first_pending_stage("job_t9") is Stage.VOICE