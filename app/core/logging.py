"""Structured logging.

Two formatters share one record contract:
  * ``json``    - one JSON object per line (for log shippers / grep - jq)
  * ``console`` - compact human-readable line with fixed field order

Both always carry ``stage`` and ``job_id`` when a caller binds them, via
``logger.stage(...)`` / ``logger.job(...)`` context managers. That is the whole
correlation mechanism: no third-party dependency, no framework.
"""

from __future__ import annotations

import contextlib
import json
import logging
import sys
from collections.abc import Iterator
from typing import Any

from app.core.ids import utcnow_iso

_RESERVED = frozenset(
    {
        "args", "asctime", "created", "exc_info", "exc_text", "filename", "funcName",
        "levelname", "levelno", "lineno", "module", "msecs", "message", "msg", "name",
        "pathname", "process", "processName", "relativeCreated", "stack_info",
        "thread", "threadName", "taskName",
    }
)

LOGGER_NAMESPACE = "yaf"


class ContextFilter(logging.Filter):
    """Injects ``job_id`` / ``stage`` / ``topic`` bound via context managers."""

    def filter(self, record: logging.LogRecord) -> bool:
        for key, value in _context_vars.items():
            if not hasattr(record, key):
                setattr(record, key, value)
        return True


class JsonFormatter(logging.Formatter):
    """Emits one flat JSON object per record."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": utcnow_iso(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in _RESERVED and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str, ensure_ascii=False)


class ConsoleFormatter(logging.Formatter):
    """Human-readable ``ts LEVEL logger job=.. stage=.. msg`` line."""

    def format(self, record: logging.LogRecord) -> str:
        ts = utcnow_iso()
        extras = " ".join(
            f"{key}={getattr(record, key)}"
            for key in ("job_id", "stage", "topic")
            if getattr(record, key, None)
        )
        base = f"{ts} {record.levelname:<7} {record.name:<34} {record.getMessage()}"
        line = f"{base} | {extras}" if extras else base
        if record.exc_info:
            line = f"{line}\n{self.formatException(record.exc_info)}"
        return line


class BoundLogger(logging.Logger):
    """Standard Logger plus ``job()``/``stage()`` binding context managers.

    Installed globally via ``logging.setLoggerClass`` in :func:`configure_logging`
    so every ``yaf.*`` logger supports structured context binding without
    adapters or module-level globals in call sites.
    """

    def job(self, job_id: str) -> contextlib.AbstractContextManager[BoundLogger]:
        return _bind(job_id=job_id)

    def stage(self, stage: str, job_id: str | None = None) -> contextlib.AbstractContextManager[BoundLogger]:
        return _bind(stage=stage, job_id=job_id)


@contextlib.contextmanager
def _bind(**values: Any) -> Iterator[BoundLogger]:
    previous = dict(_context_vars)
    _context_vars.update(values)
    try:
        yield logging.getLogger(LOGGER_NAMESPACE)  # type: ignore[return-value]
    finally:
        _context_vars.clear()
        _context_vars.update(previous)


_context_vars: dict[str, Any] = {}

_CONFIGURED = False


def configure_logging(level: str = "INFO", fmt: str = "console", stream: Any | None = None) -> None:
    """Install the root handler. Idempotent."""
    global _CONFIGURED
    logging.setLoggerClass(BoundLogger)
    root = logging.getLogger(LOGGER_NAMESPACE)
    root.setLevel(level.upper())
    for handler in list(root.handlers):
        root.removeHandler(handler)

    handler = logging.StreamHandler(stream or sys.stderr)
    handler.setFormatter(JsonFormatter() if fmt == "json" else ConsoleFormatter())
    handler.addFilter(ContextFilter())
    root.addHandler(handler)
    root.propagate = False
    _CONFIGURED = True


def get_logger(name: str | None = None) -> BoundLogger:
    """Return a namespaced logger (``yaf.<name>``), configuring logging on demand."""
    if not _CONFIGURED:
        configure_logging()
    full_name = f"{LOGGER_NAMESPACE}.{name}" if name else LOGGER_NAMESPACE
    return logging.getLogger(full_name)  # type: ignore[return-value]


def log_event(logger: logging.Logger, level: int, event: str, **fields: Any) -> None:
    """Emit a structured event: ``message`` plus machine-readable fields."""
    logger.log(level, event, extra={**fields, "event": event})