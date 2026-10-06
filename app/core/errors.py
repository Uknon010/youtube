"""Error hierarchy.

Design rule: every error that a provider can raise for *environmental* reasons
(network blips, rate limits, cold starts) must be a ``TransientError`` so the
retry helper can retry it. Everything else fails fast.
"""

from __future__ import annotations


class FactoryError(Exception):
    """Base class for every error raised by this codebase."""


class ConfigError(FactoryError):
    """Invalid or missing configuration."""


class ProviderNotFoundError(FactoryError):
    """A capability has no provider registered under the requested name."""


class ProviderError(FactoryError):
    """A provider failed in a way that will not be fixed by retrying."""

    def __init__(self, provider: str, message: str) -> None:
        super().__init__(f"{provider}: {message}")
        self.provider = provider


class TransientError(ProviderError):
    """A provider failed for a temporary reason; safe to retry with backoff."""


class RateLimitError(TransientError):
    """Provider reported a rate limit / quota exhaustion window."""

    def __init__(self, provider: str, message: str, retry_after: float | None = None) -> None:
        super().__init__(provider, message)
        self.retry_after = retry_after


class ProviderDisabledError(FactoryError):
    """A real provider was selected but its prerequisites are not satisfied.

    Raised instead of silently producing garbage, so a missing API key fails at
    job start rather than half-way through a render.
    """


class StorageError(FactoryError):
    """Filesystem / object-storage failure."""


class JobError(FactoryError):
    """Base class for job-system failures."""


class JobNotFoundError(JobError):
    """No job with the requested id exists in the job store."""


class StageFailedError(JobError):
    """A stage exhausted its retries and the job cannot continue."""

    def __init__(self, stage: str, message: str, cause: BaseException | None = None) -> None:
        super().__init__(f"stage '{stage}' failed: {message}")
        self.stage = stage
        self.cause = cause


class QualityGateError(JobError):
    """Automated quality checks rejected the produced asset."""

    def __init__(self, message: str, failed_checks: list[str] | None = None) -> None:
        super().__init__(message)
        self.failed_checks = failed_checks or []


class FFmpegError(FactoryError):
    """An ffmpeg/ffprobe invocation failed."""

    def __init__(self, message: str, returncode: int | None = None, stderr: str | None = None) -> None:
        super().__init__(message)
        self.returncode = returncode
        self.stderr = stderr


class LicenseError(FactoryError):
    """Source or asset licence forbids the requested use."""


class NotImplementedYetError(FactoryError):
    """A pluggable backend exists in the interface layer but is not implemented.

    Used by the Phase 2 video/compute backends so the platform can be wired up
    and tested end to end before any weights are downloaded.
    """