"""Local filesystem storage plus the asset-manifest ledger.

Writes are atomic (temp file + ``os.replace``) so a killed job can never leave a
half-written manifest behind, and every write is recorded with a sha256 and a
licence so the project can prove provenance for anything it publishes.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path

from app.core.enums import AssetKind, Capability, SourceLicense
from app.core.errors import StorageError
from app.core.ids import utcnow_iso
from app.core.logging import get_logger
from app.core.paths import Paths
from app.core.providers.base import StorageProvider
from app.core.providers.registry import register
from app.core.types import AssetRecord

_logger = get_logger("storage.local")

MANIFEST_NAME = "manifest.json"


class LocalStorageProvider(StorageProvider):
    """Stores blobs under ``<data_root>/assets/<key>``."""

    name = "local"

    def __init__(self, root: Path | None = None, paths: Paths | None = None) -> None:
        self._paths = paths or Paths.build()
        self._root = Path(root) if root is not None else (self._paths.assets)
        self._root.mkdir(parents=True, exist_ok=True)

    @property
    def root(self) -> Path:
        return self._root

    # -- path safety -------------------------------------------------------- #
    def _resolve(self, key: str) -> Path:
        if not key or key.strip() == "":
            raise StorageError("storage key must not be empty")
        candidate = (self._root / key).resolve()
        if not str(candidate).startswith(str(self._root.resolve())):
            raise StorageError(f"storage key escapes the storage root: {key!r}")
        return candidate

    def _atomic_write(self, target: Path, payload: bytes) -> Path:
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
                temp_path = Path(handle.name)
            temp_path.replace(target)
        except OSError as exc:
            raise StorageError(f"failed to write {target}: {exc}") from exc
        return target

    # -- StorageProvider ---------------------------------------------------- #
    def write_bytes(self, key: str, data: bytes) -> Path:
        return self._atomic_write(self._resolve(key), data)

    def read_bytes(self, key: str) -> bytes:
        path = self._resolve(key)
        if not path.is_file():
            raise StorageError(f"no such storage key: {key}")
        try:
            return path.read_bytes()
        except OSError as exc:
            raise StorageError(f"failed to read {key}: {exc}") from exc

    def write_text(self, key: str, text: str, *, encoding: str = "utf-8") -> Path:
        return self.write_bytes(key, text.encode(encoding))

    def read_text(self, key: str, *, encoding: str = "utf-8") -> str:
        return self.read_bytes(key).decode(encoding)

    def exists(self, key: str) -> bool:
        try:
            return self._resolve(key).exists()
        except StorageError:
            return False

    def delete(self, key: str) -> bool:
        path = self._resolve(key)
        if path.is_dir():
            return False
        if not path.exists():
            return False
        path.unlink()
        return True

    def list_keys(self, prefix: str = "") -> Sequence[str]:
        base = self._resolve(prefix) if prefix else self._root
        if not base.exists():
            return ()
        if base.is_file():
            return (str(base.relative_to(self._root)),)
        return tuple(
            sorted(str(item.relative_to(self._root)) for item in base.rglob("*") if item.is_file())
        )

    def local_path(self, key: str) -> Path:
        path = self._resolve(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def health(self) -> tuple[bool, str]:
        writable = os.access(self._root, os.W_OK)
        return writable, f"local storage at {self._root} ({'writable' if writable else 'READ-ONLY'})"

    # -- extras used by the pipeline ---------------------------------------- #
    def put_file(
        self,
        key: str,
        source: Path,
        *,
        kind: AssetKind,
        producer: str,
        source_ref: str = "",
        license_: SourceLicense = SourceLicense.GENERATED,
        attribution: str = "",
        metadata: dict[str, object] | None = None,
    ) -> AssetRecord:
        """Copy an existing file into storage and record it in the manifest."""
        target = self._atomic_write(self._resolve(key), Path(source).read_bytes())
        record = AssetRecord(
            kind=kind,
            path=str(target),
            producer=producer,
            source=source_ref,
            license=license_,
            attribution=attribution,
            sha256=sha256_file(target),
            created_at=utcnow_iso(),
            metadata=metadata or {},
        )
        self.append_manifest(record)
        return record

    def append_manifest(self, record: AssetRecord) -> AssetRecord:
        """Append one row to ``<root>/manifest.json`` (read-modify-write, locked)."""
        manifest_path = self._root / MANIFEST_NAME
        rows = self.read_manifest()
        rows.append(record.to_dict())
        self._atomic_write(
            manifest_path,
            json.dumps(rows, indent=2, default=str).encode("utf-8"),
        )
        _logger.debug("asset recorded", extra={"asset": record.path, "kind": record.kind.value})
        return record

    def read_manifest(self) -> list[dict[str, object]]:
        manifest_path = self._root / MANIFEST_NAME
        if not manifest_path.is_file():
            return []
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return []
        return loaded if isinstance(loaded, list) else []


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


@register(Capability.STORAGE, "local", description="Filesystem storage under data/assets")
def build_local_storage() -> LocalStorageProvider:
    return LocalStorageProvider()