"""Unit tests for core primitives: retry, logging, errors, ids, paths."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from app.core.errors import RateLimitError, StageFailedError, TransientError
from app.core.ids import new_id, slugify, stable_hash, utcnow, utcnow_iso
from app.core.logging import ConsoleFormatter, JsonFormatter, configure_logging, get_logger
from app.core.paths import Paths
from app.core.retry import NO_RETRY, RetryPolicy, first_success, run_with_retry


# --------------------------------------------------------------------------- #
# retry
# --------------------------------------------------------------------------- #
def test_retry_succeeds_after_transient_failures() -> None:
    calls = {"n": 0}

    def flaky() -> str:
        calls["n"] += 1
        if calls["n"] < 3:
            raise TransientError("test", "blip")
        return "ok"

    policy = RetryPolicy(attempts=5, base_delay=0.0, max_delay=0.0)
    assert run_with_retry(flaky, policy, (TransientError,)) == "ok"
    assert calls["n"] == 3


def test_retry_reraises_after_budget_exhausted() -> None:
    def always_fails() -> None:
        raise TransientError("test", "down")

    policy = RetryPolicy(attempts=3, base_delay=0.0, max_delay=0.0)
    with pytest.raises(TransientError):
        run_with_retry(always_fails, policy, (TransientError,))


def test_retry_does_not_swallow_hard_errors() -> None:
    def broken() -> None:
        raise ValueError("real bug")

    with pytest.raises(ValueError):
        run_with_retry(broken, RetryPolicy(attempts=3, base_delay=0.0), (TransientError,))


def test_rate_limit_error_exposes_retry_after() -> None:
    exc = RateLimitError("svc", "quota", retry_after=7.5)
    assert exc.retry_after == 7.5
    policy = RetryPolicy(attempts=3, base_delay=0.1, max_delay=20.0)
    assert policy.delay_for(1, 7.5) == 7.5


def test_no_retry_policy_runs_once() -> None:
    calls = {"n": 0}

    def once() -> int:
        calls["n"] += 1
        raise TransientError("t", "x")

    with pytest.raises(TransientError):
        run_with_retry(once, NO_RETRY, (TransientError,))
    assert calls["n"] == 1


def test_backoff_is_capped_and_jittered() -> None:
    policy = RetryPolicy(attempts=5, base_delay=1.0, max_delay=4.0, multiplier=2.0)
    values = [policy.delay_for(attempt) for attempt in range(1, 6)]
    assert all(0.0 <= value <= 4.0 for value in values)


def test_first_success_falls_through() -> None:
    def a() -> int:
        raise RuntimeError("a")

    def b() -> int:
        return 42

    assert first_success([a, b]) == 42
    with pytest.raises(RuntimeError, match="all fallbacks failed"):
        first_success([a, a])


# --------------------------------------------------------------------------- #
# errors
# --------------------------------------------------------------------------- #
def test_stage_failed_error_carries_stage() -> None:
    exc = StageFailedError("rendering", "boom")
    assert exc.stage == "rendering"
    assert "rendering" in str(exc)


# --------------------------------------------------------------------------- #
# ids / slugs
# --------------------------------------------------------------------------- #
def test_new_ids_are_unique_and_prefixed() -> None:
    ids = {new_id("job") for _ in range(100)}
    assert len(ids) == 100
    assert all(value.startswith("job_") for value in ids)


def test_slugify_handles_messy_titles() -> None:
    assert slugify("  How AI Video  Works!!  ") == "how-ai-video-works"
    assert slugify("Über — fancy things", max_length=10) == "uber-fancy"
    assert slugify("!!!") == "untitled"


def test_stable_hash_is_deterministic() -> None:
    assert stable_hash("a", 1) == stable_hash("a", 1)
    assert stable_hash("a", 1) != stable_hash("b", 1)


def test_utcnow_is_timezone_aware() -> None:
    assert utcnow().tzinfo is not None
    assert "T" in utcnow_iso()


# --------------------------------------------------------------------------- #
# logging
# --------------------------------------------------------------------------- #
def test_json_formatter_emits_structured_records() -> None:
    configure_logging(fmt="json")
    logger = get_logger("test")
    record = logging.LogRecord(
        "yaf.test", logging.INFO, __file__, 1, "hello event", None, None
    )
    record.event = "hello event"
    record.job_id = "job_123"
    line = JsonFormatter().format(record)
    payload = json.loads(line)
    assert payload["msg"] == "hello event"
    assert payload["event"] == "hello event"
    assert payload["job_id"] == "job_123"
    assert "ts" in payload


def test_console_formatter_includes_bound_context() -> None:
    record = logging.LogRecord(
        "yaf.test", logging.INFO, __file__, 1, "render ok", None, None
    )
    record.stage = "editing"
    line = ConsoleFormatter().format(record)
    assert "editing" in line
    assert "render ok" in line


def test_bound_logger_restores_context() -> None:
    from app.core.logging import _context_vars

    logger = get_logger("ctx")
    with logger.stage("voice", job_id="job_abc"):
        assert _context_vars.get("stage") == "voice"
        assert _context_vars.get("job_id") == "job_abc"
    assert _context_vars.get("stage") is None
    record = logging.LogRecord("yaf", logging.INFO, __file__, 1, "after", None, None)
    assert getattr(record, "stage", None) is None


def test_bound_logger_attaches_context_to_records() -> None:
    import io

    stream = io.StringIO()
    configure_logging(level="INFO", fmt="console", stream=stream)
    logger = get_logger("bindtest")
    with logger.job("job_xyz"):
        logger.info("inside job")
    assert "job_xyz" in stream.getvalue()


# --------------------------------------------------------------------------- #
# paths
# --------------------------------------------------------------------------- #
def test_paths_ensure_creates_all_directories(tmp_path: Path) -> None:
    paths = Paths.build(project_root=tmp_path, data_root=tmp_path / "d", jobs_root=tmp_path / "j")
    paths.ensure()
    for name in ("raw", "research", "scripts", "storyboards", "audio", "assets", "renders", "thumbnails", "published", "cache"):
        assert (paths.data_root / name).is_dir()
    assert paths.jobs_root.is_dir()


def test_paths_sub_creates_parents(tmp_path: Path) -> None:
    paths = Paths.build(project_root=tmp_path, data_root=tmp_path / "d", jobs_root=tmp_path / "j").ensure()
    target = paths.sub("renders", "job_1", "nested", "out.mp4")
    assert target.parent.is_dir()
    assert str(paths.renders) in str(target)