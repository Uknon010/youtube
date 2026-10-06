"""Retry helper.

Only ``TransientError`` and ``RateLimitError`` are retried, so a genuine bug is
never hidden behind six slow attempts. Backoff is exponential with full jitter.
"""

from __future__ import annotations

import functools
import random
import time
from collections.abc import Callable, Iterable
from typing import Any, ParamSpec, TypeVar

from app.core.errors import RateLimitError, TransientError
from app.core.logging import get_logger

P = ParamSpec("P")
T = TypeVar("T")

_logger = get_logger("core.retry")


class RetryPolicy:
    """Immutable-ish retry configuration."""

    __slots__ = ("attempts", "base_delay", "max_delay", "multiplier", "jitter")

    def __init__(
        self,
        attempts: int = 3,
        base_delay: float = 0.5,
        max_delay: float = 20.0,
        multiplier: float = 2.0,
        jitter: bool = True,
    ) -> None:
        if attempts < 1:
            raise ValueError("attempts must be >= 1")
        self.attempts = attempts
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.multiplier = multiplier
        self.jitter = jitter

    def delay_for(self, attempt: int, retry_after: float | None = None) -> float:
        """Delay in seconds before ``attempt`` (1-based); honours ``Retry-After``."""
        if retry_after is not None:
            return min(max(retry_after, 0.0), self.max_delay)
        raw = self.base_delay * (self.multiplier ** max(attempt - 1, 0))
        capped = min(raw, self.max_delay)
        return random.uniform(0, capped) if self.jitter else capped


NO_RETRY = RetryPolicy(attempts=1)
DEFAULT_POLICY = RetryPolicy(attempts=3, base_delay=1.0, max_delay=30.0)


def retry(
    policy: RetryPolicy = DEFAULT_POLICY,
    retry_on: tuple[type[BaseException], ...] = (TransientError,),
) -> Callable[[Callable[P, T]], Callable[P, T]]:
    """Decorator that retries transient failures with exponential backoff.

    Usage::

        @retry(RetryPolicy(attempts=5))
        def fetch(url: str) -> bytes: ...
    """

    def decorator(func: Callable[P, T]) -> Callable[P, T]:
        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
            return run_with_retry(func, policy, retry_on, *args, **kwargs)

        return wrapper

    return decorator


def run_with_retry(
    func: Callable[..., T],
    policy: RetryPolicy = DEFAULT_POLICY,
    retry_on: tuple[type[BaseException], ...] = (TransientError,),
    *args: Any,
    **kwargs: Any,
) -> T:
    """Functional form of :func:`retry`; the last error is re-raised."""
    last: BaseException | None = None
    for attempt in range(1, policy.attempts + 1):
        try:
            return func(*args, **kwargs)
        except retry_on as exc:
            last = exc
            if attempt >= policy.attempts:
                break
            retry_after = exc.retry_after if isinstance(exc, RateLimitError) else None
            delay = policy.delay_for(attempt, retry_after)
            _logger.warning(
                "transient failure, retrying",
                extra={
                    "func": getattr(func, "__name__", str(func)),
                    "attempt": attempt,
                    "max_attempts": policy.attempts,
                    "delay_seconds": round(delay, 3),
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                },
            )
            time.sleep(delay)
    assert last is not None
    _logger.error("retry budget exhausted", extra={"error": str(last)})
    raise last


def first_success(
    functions: Iterable[Callable[[], T]],
) -> T:
    """Try each callable in order; return the first success.

    Used for graceful degradation, e.g. Wikipedia -> RSS -> mock research.
    """
    errors: list[str] = []
    for func in functions:
        try:
            return func()
        except Exception as exc:  # noqa: BLE001 - deliberate fallback chain
            errors.append(f"{getattr(func, '__name__', 'fn')}: {exc}")
    raise RuntimeError("all fallbacks failed -> " + " | ".join(errors))