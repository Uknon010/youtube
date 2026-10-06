"""Deterministic ids, slugs and timestamps."""

from __future__ import annotations

import re
import secrets
import unicodedata
from datetime import UTC, datetime

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def utcnow() -> datetime:
    """Timezone-aware current UTC time."""
    return datetime.now(UTC)


def utcnow_iso() -> str:
    """ISO-8601 UTC timestamp used for log lines and persisted rows."""
    return utcnow().isoformat(timespec="milliseconds")


def new_id(prefix: str) -> str:
    """Short, sortable-ish, collision-resistant id: ``job_9f3a1c2b7d``."""
    return f"{prefix}_{secrets.token_hex(5)}"


def slugify(value: str, max_length: int = 60) -> str:
    """Lowercase, hyphen-separated slug safe for filenames and yt slugs."""
    ascii_text = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode("ascii")
    slug = _SLUG_RE.sub("-", ascii_text.strip().lower()).strip("-")
    if len(slug) > max_length:
        slug = slug[:max_length].rstrip("-")
    return slug or "untitled"


def stable_hash(*parts: object) -> int:
    """Deterministic 63-bit hash (used to derive seeds from prompts)."""
    import hashlib

    joined = "\x1f".join(str(part) for part in parts)
    return int.from_bytes(hashlib.blake2b(joined.encode("utf-8"), digest_size=8).digest(), "big") >> 1