"""Filesystem layout.

One function owns the directory tree so that nothing in the codebase builds a
path by string concatenation. Every writable artifact lands under ``data/`` and
every job-state artifact under ``jobs/``; both are git-ignored.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_SUBDIRS: tuple[str, ...] = (
    "raw",
    "research",
    "scripts",
    "storyboards",
    "audio",
    "assets",
    "renders",
    "thumbnails",
    "published",
)


@dataclass(frozen=True, slots=True)
class Paths:
    """Resolved paths for one installation."""

    project_root: Path
    data_root: Path
    jobs_root: Path

    @classmethod
    def build(
        cls,
        project_root: Path | None = None,
        data_root: Path | None = None,
        jobs_root: Path | None = None,
    ) -> Paths:
        root = (project_root or PROJECT_ROOT).resolve()
        return cls(
            project_root=root,
            data_root=(data_root or (root / "data")).resolve(),
            jobs_root=(jobs_root or (root / "jobs")).resolve(),
        )

    def ensure(self) -> Paths:
        """Create every managed directory. Safe to call repeatedly."""
        for name in DATA_SUBDIRS:
            (self.data_root / name).mkdir(parents=True, exist_ok=True)
        (self.data_root / "cache").mkdir(parents=True, exist_ok=True)
        self.jobs_root.mkdir(parents=True, exist_ok=True)
        return self

    # -- per-kind roots ----------------------------------------------------- #
    @property
    def raw(self) -> Path:
        return self.data_root / "raw"

    @property
    def research(self) -> Path:
        return self.data_root / "research"

    @property
    def scripts(self) -> Path:
        return self.data_root / "scripts"

    @property
    def storyboards(self) -> Path:
        return self.data_root / "storyboards"

    @property
    def audio(self) -> Path:
        return self.data_root / "audio"

    @property
    def assets(self) -> Path:
        return self.data_root / "assets"

    @property
    def renders(self) -> Path:
        return self.data_root / "renders"

    @property
    def thumbnails(self) -> Path:
        return self.data_root / "thumbnails"

    @property
    def published(self) -> Path:
        return self.data_root / "published"

    @property
    def cache(self) -> Path:
        return self.data_root / "cache"

    @property
    def jobs_db(self) -> Path:
        return self.jobs_root / "jobs.db"

    def job_dir(self, job_id: str) -> Path:
        """A dedicated output directory per job, created on demand."""
        return self.ensure().renders / job_id

    def sub(self, kind: str, job_id: str, *parts: str) -> Path:
        """``paths.sub("audio", job_id, "narration.wav")`` -> absolute path.

        The parent directory is created eagerly because media backends write
        straight to disk and a missing directory is a pointless failure mode.
        """
        target = self.job_dir(job_id) / kind / Path(*parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        return target