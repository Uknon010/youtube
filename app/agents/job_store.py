"""SQLite job store: persistent state for every pipeline stage.

Design goals, in priority order:

1. **Crash-safe resume.** Every stage writes its output payload as JSON the
   moment it succeeds. A job that dies mid-render restarts at the first stage
   that is not ``COMPLETED``; completed stages are replayed from the database,
   not re-executed.
2. **Auditable.** Stage outputs are retained (research bundles, scripts,
   manifests), so any produced video can be traced back to its inputs.
3. **No infrastructure.** SQLite, one file in ``jobs/``, WAL journaling.

Statuses per stage: ``PENDING -> RUNNING -> COMPLETED | FAILED | SKIPPED``.
``FAILED`` is a *resumable* state: attempts and the error are recorded, and a
``resume`` re-marks it ``PENDING`` before the run continues.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

from app.core.enums import JobStatus, Stage, StageStatus
from app.core.errors import JobNotFoundError
from app.core.ids import utcnow_iso
from app.core.logging import get_logger
from app.core.types import PipelineContext

_logger = get_logger("agents.job_store")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id        TEXT PRIMARY KEY,
    name          TEXT NOT NULL,
    seed_topic    TEXT NOT NULL DEFAULT '',
    status        TEXT NOT NULL DEFAULT 'PENDING',
    current_stage TEXT NOT NULL DEFAULT '',
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL,
    finished_at   TEXT,
    error         TEXT,
    config        TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS stages (
    job_id      TEXT NOT NULL,
    stage       TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'PENDING',
    attempts    INTEGER NOT NULL DEFAULT 0,
    started_at  TEXT,
    finished_at TEXT,
    error       TEXT,
    payload     TEXT,
    PRIMARY KEY (job_id, stage),
    FOREIGN KEY (job_id) REFERENCES jobs(job_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status);
CREATE INDEX IF NOT EXISTS idx_jobs_updated ON jobs(updated_at);
"""


class JobStore:
    """Thread-safe SQLite persistence for jobs and stage results."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    # ------------------------------------------------------------------ #
    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    # ------------------------------------------------------------------ #
    # Job lifecycle
    # ------------------------------------------------------------------ #
    def create_job(self, job_id: str, name: str, seed_topic: str, config_json: str = "{}") -> None:
        now = utcnow_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """INSERT INTO jobs (job_id, name, seed_topic, status, created_at, updated_at, config)
                   VALUES (?,?,?,?,?,?,?)""",
                (job_id, name, seed_topic, JobStatus.PENDING.value, now, now, config_json),
            )
            for stage in Stage:
                conn.execute(
                    """INSERT INTO stages (job_id, stage, status) VALUES (?,?,?)""",
                    (job_id, stage.value, StageStatus.PENDING.value),
                )
        _logger.debug(
            "job created",
            extra={"job_id": job_id, "seed_topic": seed_topic, "stages": len(list(Stage))},
        )

    def get_job(self, job_id: str) -> dict[str, object]:
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        if row is None:
            raise JobNotFoundError(job_id)
        return dict(row)

    def list_jobs(self, status: str | None = None, limit: int = 50) -> list[dict[str, object]]:
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            if status:
                rows = conn.execute(
                    "SELECT * FROM jobs WHERE status = ? ORDER BY created_at DESC LIMIT ?",
                    (status, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)
                ).fetchall()
        return [dict(row) for row in rows]

    def set_job_status(
        self,
        job_id: str,
        status: JobStatus,
        *,
        current_stage: str | None = None,
        error: str | None = None,
    ) -> None:
        now = utcnow_iso()
        with self._lock, self._connect() as conn:
            if status is JobStatus.COMPLETED or status is JobStatus.FAILED:
                conn.execute(
                    """UPDATE jobs SET status=?, current_stage=COALESCE(?, current_stage),
                       error=?, updated_at=?, finished_at=? WHERE job_id=?""",
                    (status.value, current_stage, error, now, now, job_id),
                )
            else:
                conn.execute(
                    """UPDATE jobs SET status=?, current_stage=COALESCE(?, current_stage),
                       error=?, updated_at=? WHERE job_id=?""",
                    (status.value, current_stage, error, now, job_id),
                )

    # ------------------------------------------------------------------ #
    # Stage lifecycle
    # ------------------------------------------------------------------ #
    def stage_status(self, job_id: str, stage: Stage) -> StageStatus:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT status FROM stages WHERE job_id = ? AND stage = ?",
                (job_id, stage.value),
            ).fetchone()
        if row is None:
            return StageStatus.PENDING
        return StageStatus(row[0])

    def stage_attempts(self, job_id: str, stage: Stage) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT attempts FROM stages WHERE job_id = ? AND stage = ?",
                (job_id, stage.value),
            ).fetchone()
        return int(row[0]) if row else 0

    def mark_running(self, job_id: str, stage: Stage) -> None:
        now = utcnow_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """UPDATE stages SET status=?, started_at=COALESCE(started_at, ?),
                   attempts = attempts + 1, error=NULL WHERE job_id=? AND stage=?""",
                (StageStatus.RUNNING.value, now, job_id, stage.value),
            )
        self.set_job_status(job_id, JobStatus.RUNNING, current_stage=stage.value)

    def mark_completed(self, job_id: str, stage: Stage, payload: dict[str, object] | None = None) -> None:
        now = utcnow_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """UPDATE stages SET status=?, finished_at=?, payload=?,
                   error=NULL WHERE job_id=? AND stage=?""",
                (
                    StageStatus.COMPLETED.value,
                    now,
                    json.dumps(payload, default=str) if payload is not None else None,
                    job_id,
                    stage.value,
                ),
            )
        self.set_job_status(job_id, JobStatus.RUNNING, current_stage=stage.value)

    def mark_failed(self, job_id: str, stage: Stage, error: str) -> None:
        now = utcnow_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """UPDATE stages SET status=?, finished_at=?, error=? WHERE job_id=? AND stage=?""",
                (StageStatus.FAILED.value, now, error[:4000], job_id, stage.value),
            )
        self.set_job_status(job_id, JobStatus.FAILED, current_stage=stage.value, error=error[:4000])

    def mark_skipped(self, job_id: str, stage: Stage, reason: str = "") -> None:
        now = utcnow_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """UPDATE stages SET status=?, finished_at=?, error=? WHERE job_id=? AND stage=?""",
                (StageStatus.SKIPPED.value, now, reason[:1000], job_id, stage.value),
            )

    def reset_stage(self, job_id: str, stage: Stage) -> None:
        """Turn FAILED back into PENDING so ``resume`` can retry it."""
        with self._lock, self._connect() as conn:
            conn.execute(
                """UPDATE stages SET status=?, error=NULL, started_at=NULL, finished_at=NULL
                   WHERE job_id=? AND stage=?""",
                (StageStatus.PENDING.value, job_id, stage.value),
            )

    def stage_payload(self, job_id: str, stage: Stage) -> dict[str, object] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload FROM stages WHERE job_id = ? AND stage = ?",
                (job_id, stage.value),
            ).fetchone()
        if row is None or row[0] is None:
            return None
        try:
            loaded = json.loads(row[0])
        except json.JSONDecodeError:
            _logger.warning("unreadable stage payload", extra={"job_id": job_id, "stage": stage.value})
            return None
        return loaded if isinstance(loaded, dict) else None

    def stage_report(self, job_id: str) -> list[dict[str, object]]:
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """SELECT stage, status, attempts, started_at, finished_at, error
                   FROM stages WHERE job_id = ? ORDER BY rowid""",
                (job_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def completed_stages(self, job_id: str) -> frozenset[Stage]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT stage FROM stages WHERE job_id = ? AND status = ?",
                (job_id, StageStatus.COMPLETED.value),
            ).fetchall()
        return frozenset(Stage(row[0]) for row in rows)

    def first_pending_stage(self, job_id: str) -> Stage:
        """First stage not yet completed, in pipeline order - the resume point."""
        for stage in Stage:
            if self.stage_status(job_id, stage) is not StageStatus.COMPLETED:
                return stage
        return Stage.ANALYTICS

    # ------------------------------------------------------------------ #
    # Context (accumulated outputs) persistence
    # ------------------------------------------------------------------ #
    def save_context(self, job_id: str, context: PipelineContext) -> None:
        self.set_job_meta(job_id, "context", context.to_dict())

    def load_context(self, job_id: str) -> PipelineContext:
        payload = self.get_job_meta(job_id, "context")
        if payload is None:
            job = self.get_job(job_id)
            return PipelineContext(job_id=job_id, seed_topic=str(job.get("seed_topic", "")))
        return PipelineContext.model_validate(payload)

    def set_job_meta(self, job_id: str, key: str, value: object) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """UPDATE jobs SET config = json_set(
                       CASE WHEN json_valid(config) THEN config ELSE '{}' END,
                       '$.' || ?, json(?)
                   ) WHERE job_id = ?""",
                (key, json.dumps(value, default=str), job_id),
            )

    def get_job_meta(self, job_id: str, key: str) -> object | None:
        job = self.get_job(job_id)
        config_raw = str(job.get("config") or "{}")
        try:
            payload = json.loads(config_raw)
        except json.JSONDecodeError:
            return None
        return payload.get(key) if isinstance(payload, dict) else None


def build_job_store(db_path: Path) -> JobStore:
    return JobStore(db_path)


__all__ = ["JobStore", "build_job_store"]