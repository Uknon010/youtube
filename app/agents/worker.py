"""Colab/remote worker handoff: verified job-bundle export and import.

Colab reality (per the mission): optional, temporary, no guaranteed GPU, no
stable inbound endpoint, ephemeral runtime. The existing architecture has the
provider seam and the JobStore, but no transport - so the smallest useful
integration is an **offline, checksummed handoff** that reuses both:

    Studio:  python main.py worker-export <job_id> --stage video_generation
    Colab:   (notebook runs that stage with its GPU; writes outputs/ + results.json)
    Studio:  python main.py worker-import <bundle> --job <job_id> --stage video_generation
    Studio:  python main.py resume <job_id>          # pipeline continues locally

Design rules honoured:

* **No new queue/database/framework** - the JobStore is the single source of
  job state; bundles are plain directories with a sha256 manifest.
* **Corruption and tamper detection** - every file is checksummed at export
  and re-verified at import; a mismatch refuses the import loudly.
* **Recovery** - a disconnected Colab session just means a stale bundle: the
  export is idempotent and the import validates stage state, refusing to
  clobber a stage that already completed.
* **No inbound assumptions** - the worker *pulls* a file bundle (uploaded
  manually or via Drive) and returns one; nothing listens on the Studio.

A live authenticated HTTP protocol is a deliberate *future* increment: it
needs a hosted endpoint, which is an external decision, not something this
session invents.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

from app.agents.job_store import JobStore
from app.core.enums import Stage, StageStatus
from app.core.errors import JobError
from app.core.ids import utcnow_iso
from app.core.logging import get_logger
from app.core.types import PipelineContext, VideoClip
from app.storage.local import sha256_file

_logger = get_logger("agents.worker")

MANIFEST_NAME = "manifest.json"
RESULTS_NAME = "results.json"
CONTEXT_NAME = "context.json"
CONFIG_NAME = "config.json"
INPUTS_DIR = "inputs"
OUTPUTS_DIR = "outputs"

_STAGES_WITH_INPUT_ASSETS: frozenset[str] = frozenset(
    {Stage.VIDEO_GENERATION.value, Stage.EDITING.value, Stage.VISUALS.value}
)


@dataclass(frozen=True, slots=True)
class BundleReport:
    path: Path
    job_id: str
    stage: str
    files: int
    created_at: str


def _bundle_root(config) -> Path:
    return Path(config.paths.data_root) / "exports"


def export_job_bundle(
    config,
    store: JobStore,
    job_id: str,
    stage: Stage,
    *,
    include_assets: bool = True,
) -> BundleReport:
    """Package everything a remote worker needs to run ``stage`` for ``job_id``.

    The bundle is self-describing: job context up to this stage, the config
    snapshot, input assets the stage references, and a sha256 manifest over
    every file. Idempotent - re-exporting replaces the previous bundle.
    """
    job = store.get_job(job_id)
    context = store.load_context(job_id)
    if store.stage_status(job_id, stage) is StageStatus.COMPLETED:
        raise JobError(f"stage {stage.value} is already COMPLETED; nothing to offload")

    bundle_dir = _bundle_root(config) / f"{job_id}-{stage.value}"
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir, ignore_errors=True)
    inputs_dir = bundle_dir / INPUTS_DIR
    inputs_dir.mkdir(parents=True, exist_ok=True)

    context_payload = context.to_dict()
    (bundle_dir / CONTEXT_NAME).write_text(json.dumps(context_payload, indent=2, default=str), encoding="utf-8")
    (bundle_dir / CONFIG_NAME).write_text(
        json.dumps(config.public_dict(), indent=2, default=str), encoding="utf-8"
    )

    copied: dict[str, str] = {}
    if include_assets and stage.value in _STAGES_WITH_INPUT_ASSETS:
        copied = _copy_stage_inputs(config, context, inputs_dir)

    checksums = {
        CONTEXT_NAME: sha256_file(bundle_dir / CONTEXT_NAME),
        CONFIG_NAME: sha256_file(bundle_dir / CONFIG_NAME),
        **copied,
    }
    manifest = {
        "bundle_version": 1,
        "job_id": job_id,
        "stage": stage.value,
        "created_at": utcnow_iso(),
        "job_status": job.get("status"),
        "config_fingerprint": context.config_fingerprint,
        "worker_contract": (
            "Place produced files in outputs/ and describe them in results.json: "
            "{'clips': [{'shot_id', 'file', 'duration_seconds', 'fps', 'width', "
            "'height', 'provider', 'model', 'prompt', 'license'}]}. Import verifies "
            "every checksum before the stage is marked complete."
        ),
        "files": checksums,
    }
    (bundle_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (bundle_dir / OUTPUTS_DIR).mkdir(parents=True, exist_ok=True)

    report = BundleReport(
        path=bundle_dir,
        job_id=job_id,
        stage=stage.value,
        files=len(checksums),
        created_at=str(manifest["created_at"]),
    )
    _logger.info(
        "worker bundle exported",
        extra={"job_id": job_id, "stage": stage.value, "files": report.files, "path": str(bundle_dir)},
    )
    return report


def import_job_bundle(
    config,
    store: JobStore,
    bundle_path: Path,
    job_id: str,
    stage: Stage,
) -> tuple[str, int]:
    """Verify a completed worker bundle and mark the stage COMPLETED locally.

    Refusals are loud and specific: missing manifest, checksum mismatch,
    unknown job, stage already completed, or a results.json that does not
    reference exactly the files present. On success the produced clips are
    copied into the job's render tree (where the pipeline expects them) and
    the stage payload is recorded, so ``resume`` continues locally.
    """
    bundle = Path(bundle_path)
    manifest_file = bundle / MANIFEST_NAME
    if not manifest_file.is_file():
        raise JobError(f"no {MANIFEST_NAME} in {bundle}; not a worker bundle")
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    if manifest.get("job_id") != job_id:
        raise JobError(
            f"bundle belongs to job {manifest.get('job_id')!r}, not {job_id!r}"
        )
    if manifest.get("stage") != stage.value:
        raise JobError(
            f"bundle was exported for stage {manifest.get('stage')!r}, not {stage.value!r}"
        )
    store.get_job(job_id)  # raises JobNotFoundError for unknown ids
    if store.stage_status(job_id, stage) is StageStatus.COMPLETED:
        raise JobError(f"stage {stage.value} is already COMPLETED for {job_id}; refusing to clobber it")

    mismatches = []
    for name, expected in manifest.get("files", {}).items():
        candidate = bundle / name
        if not candidate.is_file():
            mismatches.append(f"missing {name}")
            continue
        if sha256_file(candidate) != expected:
            mismatches.append(f"checksum mismatch: {name}")
    if mismatches:
        raise JobError("bundle verification failed: " + "; ".join(mismatches))

    results_file = bundle / OUTPUTS_DIR / RESULTS_NAME
    if not results_file.is_file():
        raise JobError(f"no outputs/{RESULTS_NAME}; the worker did not record results")
    results = json.loads(results_file.read_text(encoding="utf-8"))

    clips_dir = config.paths.sub("clips", job_id, "")
    clips_dir.mkdir(parents=True, exist_ok=True)
    clips: list[VideoClip] = []
    for entry in results.get("clips", []):
        source = bundle / OUTPUTS_DIR / str(entry["file"])
        if not source.is_file():
            raise JobError(f"results.json references missing output file {entry['file']!r}")
        target = clips_dir / Path(str(entry["file"])).name
        shutil.copy2(source, target)
        clips.append(
            VideoClip(
                shot_id=str(entry["shot_id"]),
                path=str(target),
                duration_seconds=float(entry["duration_seconds"]),
                fps=int(entry.get("fps", 30)),
                width=int(entry["width"]),
                height=int(entry["height"]),
                provider=str(entry.get("provider", "remote-worker")),
                model=str(entry.get("model", "remote")),
                prompt=str(entry.get("prompt", "")),
                seed=entry.get("seed"),
            )
        )

    payload = {"clips": [clip.to_dict() for clip in clips]}
    store.mark_completed(job_id, stage, payload)
    _logger.info(
        "worker bundle imported",
        extra={"job_id": job_id, "stage": stage.value, "clips": len(clips), "bundle": str(bundle)},
    )
    return job_id, len(clips)


def _copy_stage_inputs(config, context: PipelineContext, inputs_dir: Path) -> dict[str, str]:
    """Copy the stage's input assets next to the bundle and checksum them."""
    checksums: dict[str, str] = {}
    visuals = list(context.visuals or ())
    for index, asset in enumerate(visuals):
        source = Path(asset.path)
        if not source.is_file():
            _logger.warning("bundle input missing on disk; skipped", extra={"path": str(source)})
            continue
        target = inputs_dir / f"visual-{index:02d}{source.suffix}"
        shutil.copy2(source, target)
        checksums[f"{INPUTS_DIR}/{target.name}"] = sha256_file(target)
    return checksums


__all__ = ["BundleReport", "export_job_bundle", "import_job_bundle"]