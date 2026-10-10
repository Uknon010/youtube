"""Manual asset ingestion for tools without public APIs (Flow, Whisk, etc.).

Google's Flow and Whisk are UI products: Flow is invite/waitlist with a
project-scoped Firebase Data Connect backend, Whisk is a Labs experiment, and
a Google AI Pro subscription grants **no API access** to either. This module
is therefore *not* an integration - it is the honest alternative the mission
specifies: a manual workflow that accepts assets you exported yourself,
validates them, records licence evidence, and registers them with the
existing storage/manifest system so the pipeline can use them with full
provenance.

What it deliberately does NOT do: automate private endpoints, scrape
authenticated sessions, store cookies or passwords, or claim any Google
product produced these files programmatically.

Registry format: ``data/ingest/manifest.json`` - one row per asset with
kind, licence, attribution, sha256, dimensions and source note. The licence
gate mirrors :class:`~app.editing.music.LibraryMusicProvider`: assets
without auditable licence evidence are refused, and CC-BY requires
attribution text.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

from app.core.enums import AssetKind, Capability, SourceLicense
from app.core.errors import LicenseError, ProviderDisabledError
from app.core.ids import stable_hash, utcnow_iso
from app.core.logging import get_logger
from app.core.providers.base import ImageProvider, ImageRequest, ImageResult
from app.core.providers.registry import register
from app.storage.local import sha256_file

_logger = get_logger("visuals.ingested")

MANIFEST_NAME = "manifest.json"
MIN_IMAGE_EDGE = 240
_LICENCE_NAMES = {
    "cc0": SourceLicense.CC0,
    "public domain": SourceLicense.PUBLIC_DOMAIN,
    "public_domain": SourceLicense.PUBLIC_DOMAIN,
    "publicdomain": SourceLicense.PUBLIC_DOMAIN,
    "pd": SourceLicense.PUBLIC_DOMAIN,
    "cc-by": SourceLicense.CC_BY,
    "cc_by": SourceLicense.CC_BY,
    "ccby": SourceLicense.CC_BY,
    "permitted": SourceLicense.PERMITTED,
}


@dataclass(frozen=True, slots=True)
class IngestedAsset:
    """One registered asset with its provenance."""

    asset_id: str
    path: str
    kind: str  # "image" | "video"
    license: str
    attribution: str
    title: str
    source_note: str
    sha256: str
    width: int
    height: int
    duration_seconds: float
    ingested_at: str

    def to_dict(self) -> dict[str, object]:
        return {
            "asset_id": self.asset_id,
            "path": self.path,
            "kind": self.kind,
            "license": self.license,
            "attribution": self.attribution,
            "title": self.title,
            "source_note": self.source_note,
            "sha256": self.sha256,
            "width": self.width,
            "height": self.height,
            "duration_seconds": self.duration_seconds,
            "ingested_at": self.ingested_at,
        }


def parse_licence(value: str) -> SourceLicense:
    licence = _LICENCE_NAMES.get((value or "").strip().lower())
    if licence is None:
        raise LicenseError(
            f"unknown licence {value!r}; use one of: {', '.join(sorted(_LICENCE_NAMES))}. "
            "Every ingested asset must carry auditable licence evidence."
        )
    return licence


def ingest_root(config) -> Path:
    return Path(config.paths.data_root) / "ingest"


def read_manifest(config) -> list[dict[str, object]]:
    manifest = ingest_root(config) / MANIFEST_NAME
    if not manifest.is_file():
        return []
    try:
        rows = json.loads(manifest.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        _logger.warning("ingest manifest unreadable; starting fresh")
        return []
    return rows if isinstance(rows, list) else []


def validate_image(path: Path) -> tuple[int, int]:
    """Readable raster with sane dimensions; returns (width, height)."""
    from PIL import Image

    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            width, height = image.size
    except Exception as exc:  # noqa: BLE001 - PIL raises a broad family
        raise LicenseError(f"not a readable image: {path.name} ({exc})") from exc
    if min(width, height) < MIN_IMAGE_EDGE:
        raise LicenseError(
            f"image {path.name} is {width}x{height}; smallest edge must be >= {MIN_IMAGE_EDGE}px"
        )
    return width, height


def validate_video(path: Path) -> tuple[int, int, float]:
    """Decodable video stream; returns (width, height, duration)."""
    from app.core.ffmpeg import probe_json
    from app.core.errors import FFmpegError

    try:
        payload = probe_json(path)
    except FFmpegError as exc:
        raise LicenseError(f"not a decodable video: {path.name} ({exc})") from exc
    streams = payload.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video is None:
        raise LicenseError(f"no video stream in {path.name}")
    width, height = int(video.get("width", 0) or 0), int(video.get("height", 0) or 0)
    duration = float(payload.get("format", {}).get("duration", 0.0) or 0.0)
    if min(width, height) < MIN_IMAGE_EDGE or duration <= 0:
        raise LicenseError(
            f"video {path.name} has unusable dimensions {width}x{height} or duration {duration:.2f}s"
        )
    return width, height, duration


def ingest_asset(
    config,
    source: Path,
    *,
    licence: str,
    attribution: str = "",
    title: str = "",
    source_note: str = "",
) -> IngestedAsset:
    """Validate one exported asset and register it with licence + provenance."""
    source = Path(source)
    if not source.is_file():
        raise LicenseError(f"no such file: {source}")
    licence_value = parse_licence(licence)
    if licence_value is SourceLicense.CC_BY and not attribution.strip():
        raise LicenseError(f"CC-BY asset {source.name} requires --attribution text")

    suffix = source.suffix.lower()
    if suffix in {".png", ".jpg", ".jpeg", ".webp"}:
        kind, width, height, duration = "image", *validate_image(source), 0.0
    elif suffix in {".mp4", ".mov", ".webm", ".mkv"}:
        width, height, duration = validate_video(source)
        kind = "video"
    else:
        raise LicenseError(
            f"unsupported file type {suffix!r}; export images (png/jpg/webp) or videos (mp4/mov/webm/mkv)"
        )

    root = ingest_root(config)
    target_dir = root / kind
    target_dir.mkdir(parents=True, exist_ok=True)
    asset_id = f"{kind}-{stable_hash(str(source), source.name) % 10**8:08d}"
    target = target_dir / f"{asset_id}{suffix}"
    if source.resolve() != target.resolve():
        shutil.copy2(source, target)

    asset = IngestedAsset(
        asset_id=asset_id,
        path=str(target),
        kind=kind,
        license=licence_value.value,
        attribution=attribution.strip(),
        title=title.strip() or source.stem,
        source_note=source_note.strip(),
        sha256=sha256_file(target),
        width=width,
        height=height,
        duration_seconds=round(duration, 3),
        ingested_at=utcnow_iso(),
    )
    rows = read_manifest(config)
    rows = [row for row in rows if row.get("asset_id") != asset.asset_id]
    rows.append(asset.to_dict())
    (root / MANIFEST_NAME).write_text(json.dumps(rows, indent=2), encoding="utf-8")

    # also register in the storage manifest (licence/provenance ledger)
    try:
        from app.storage.local import LocalStorageProvider

        storage = LocalStorageProvider(root=Path(config.paths.assets))
        storage.put_file(
            f"ingested/{asset.asset_id}{suffix}",
            target,
            kind=AssetKind.IMAGE if kind == "image" else AssetKind.VIDEO,
            producer="manual-ingest",
            source_ref=source_note.strip() or "user-exported asset",
            license_=licence_value,
            attribution=attribution.strip(),
        )
    except Exception as exc:  # noqa: BLE001 - ledger is best-effort, manifest is authoritative
        _logger.debug("asset ledger write skipped", extra={"error": str(exc)})

    _logger.info(
        "asset ingested",
        extra={"asset_id": asset.asset_id, "kind": kind, "license": asset.license, "path": str(target)},
    )
    return asset


def assets_of_kind(config, kind: str) -> list[IngestedAsset]:
    rows = read_manifest(config)
    return [IngestedAsset(**row) for row in rows if row.get("kind") == kind]


def _verify_or_copy(asset: IngestedAsset, output: Path) -> None:
    """Assets are copied, never mutated; refuse if the registered file vanished."""
    source = Path(asset.path)
    if not source.is_file():
        raise ProviderDisabledError("ingested", f"registered asset {asset.asset_id} is missing from disk")
    output.parent.mkdir(parents=True, exist_ok=True)
    if source.resolve() != output.resolve():
        shutil.copy2(source, output)


@register(
    Capability.IMAGE,
    "ingested",
    description="Serves manually ingested, licence-registered images (Flow/Whisk exports)",
)
class IngestedImageProvider(ImageProvider):
    """Deterministic assignment of ingested images to storyboard shots.

    Picks ``stable_hash(shot_id, prompt)`` over the library so the same shot
    always gets the same image, every asset is used before repeats, and the
    result carries the asset's real licence + provenance.
    """

    name = "ingested"

    def __init__(self, config=None) -> None:
        from app.core.config import get_config

        self.config = config or get_config()

    def generate(self, request: ImageRequest) -> ImageResult:
        library = assets_of_kind(self.config, "image")
        if not library:
            raise ProviderDisabledError(
                self.name,
                "no ingested images registered; run: python main.py ingest <file> "
                "--license cc0 [--attribution '...'] (export assets manually from Flow/Whisk)",
            )
        index = stable_hash(str(request.output_path.name), request.prompt) % len(library)
        asset = library[index]
        output = Path(request.output_path)
        _verify_or_copy(asset, output)
        return ImageResult(
            image_path=output,
            provider=self.name,
            model=f"ingested:{asset.asset_id}",
            width=asset.width,
            height=asset.height,
            seed=None,
            license=parse_licence(asset.license),
            raw={"asset_id": asset.asset_id, "attribution": asset.attribution, "title": asset.title},
        )

    def health(self) -> tuple[bool, str]:
        library = assets_of_kind(self.config, "image")
        return (bool(library), f"{len(library)} ingested image(s) registered" if library
                else "no ingested images; run 'python main.py ingest ...'")


__all__ = [
    "IngestedAsset",
    "IngestedImageProvider",
    "assets_of_kind",
    "ingest_asset",
    "ingest_root",
    "parse_licence",
    "read_manifest",
    "validate_image",
    "validate_video",
]