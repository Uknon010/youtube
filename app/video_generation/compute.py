"""Compute backend abstraction.

The platform must be able to run GPU work on Lightning AI, Kaggle, Colab, RunPod
or a local box without the pipeline knowing which. That is achieved with two
separable pieces:

* :class:`ComputeBackend` - how do I get a GPU workspace? (lifecycle)
* :class:`VideoModelSpec` (in ``core.providers.base``) - what do I run on it?

Phase 1 uses :class:`LocalComputeBackend`, which reports "no GPU" honestly and
never pretends to have one. Remote backends are registered so the deployment story
is documented and testable; they raise a precise error instead of silently
falling back.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

from app.core.config import ComputeSection
from app.core.enums import ComputeProvider
from app.core.errors import ProviderDisabledError
from app.core.ids import stable_hash
from app.core.logging import get_logger

_logger = get_logger("video_generation.compute")


@dataclass(frozen=True, slots=True)
class ComputeCapabilities:
    gpu: bool
    gpu_count: int
    gpu_memory_gb: int
    disk_gb: int
    ephemeral: bool
    notes: str = ""


class ComputeBackend(ABC):
    """Lifecycle interface for obtaining GPU compute."""

    provider: ComputeProvider = ComputeProvider.LOCAL

    @abstractmethod
    def capabilities(self) -> ComputeCapabilities:
        """What this environment can actually do right now."""

    @abstractmethod
    def ensure_workspace(self, name: str) -> Path:
        """Return a writable directory for ``name``, provisioning if needed."""

    def teardown(self) -> None:
        """Release the workspace (stop machines, clear caches). Default: no-op."""

    def describe(self) -> dict[str, object]:
        caps = self.capabilities()
        return {
            "provider": self.provider.value,
            "gpu": caps.gpu,
            "gpu_count": caps.gpu_count,
            "gpu_memory_gb": caps.gpu_memory_gb,
            "ephemeral": caps.ephemeral,
            "notes": caps.notes,
        }

    def require_gpu(self, min_memory_gb: int = 0) -> None:
        """Fail fast when a model cannot possibly run here."""
        caps = self.capabilities()
        if not caps.gpu:
            raise ProviderDisabledError(
                f"compute backend '{self.provider.value}' has no GPU. "
                "Switch YAF_COMPUTE_PROVIDER to lightning|kaggle|colab|runpod, or keep the mock backend."
            )
        if min_memory_gb and caps.gpu_memory_gb < min_memory_gb:
            raise ProviderDisabledError(
                f"{self.provider.value} reports {caps.gpu_memory_gb}GB VRAM but {min_memory_gb}GB is required"
            )


def _nvidia_smi() -> tuple[int, int]:
    """Return ``(gpu_count, total_vram_gb)`` from nvidia-smi, or ``(0, 0)``."""
    binary = shutil.which("nvidia-smi")
    if not binary:
        return 0, 0
    try:
        output = subprocess.run(
            [binary, "--query-gpu=count,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return 0, 0
    if output.returncode != 0 or not output.stdout.strip():
        return 0, 0
    first_line = output.stdout.strip().splitlines()[0]
    parts = [part.strip() for part in first_line.split(",")]
    if len(parts) < 2:
        return 0, 0
    try:
        return int(float(parts[0])), int(float(parts[1]) / 1024)
    except ValueError:
        return 0, 0


def _disk_gb(path: Path) -> int:
    try:
        usage = shutil.disk_usage(path)
    except OSError:
        return 0
    return int(usage.free / (1024**3))


@dataclass(slots=True)
class LocalComputeBackend(ComputeBackend):
    """The current machine. Phase 1 default: CPU only."""

    provider: ComputeProvider = ComputeProvider.LOCAL
    section: ComputeSection = field(default_factory=ComputeSection)

    def capabilities(self) -> ComputeCapabilities:
        declared_gpus, vram = _nvidia_smi()
        disk = _disk_gb(Path.cwd())
        notes = _detect_environment()
        if declared_gpus == 0:
            notes += "; no NVIDIA GPU visible"
        return ComputeCapabilities(
            gpu=declared_gpus > 0,
            gpu_count=declared_gpus or self.section.gpu_count,
            gpu_memory_gb=vram,
            disk_gb=disk,
            ephemeral=False,
            notes=notes,
        )

    def ensure_workspace(self, name: str) -> Path:
        workspace = Path(self.section.workspace) if self.section.workspace else Path.cwd() / "workspaces"
        target = workspace / name
        target.mkdir(parents=True, exist_ok=True)
        return target


def _detect_environment() -> str:
    """Best-effort identification of the notebook host, for `main.py doctor`."""
    import sys

    checks: tuple[tuple[str, str], ...] = (
        ("LIGHTNING_CLOUD_PROJECT_ID", "Lightning AI Studio"),
        ("KAGGLE_KERNEL_RUN_TYPE", "Kaggle"),
        ("COLAB_RELEASE_TAG", "Google Colab"),
        ("RUNPOD_POD_ID", "RunPod"),
        ("MODAL_TASK_ID", "Modal"),
    )
    for marker, label in checks:
        if os.environ.get(marker):
            return f"detected {label} environment"
    if "google.colab" in sys.modules:
        return "detected Google Colab environment"
    return "plain local environment"


@dataclass(slots=True)
class RemoteNotebookComputeBackend(ComputeBackend):
    """Shared skeleton for Lightning / Kaggle / Colab / RunPod.

    These environments *are* the notebook, so there is nothing to provision - the
    job runs in place. What differs is the environment-variable contract and the
    disk/quota profile, which is what this class models.
    """

    provider: ComputeProvider = ComputeProvider.LOCAL
    section: ComputeSection = field(default_factory=ComputeSection)
    marker_env: str = ""

    def capabilities(self) -> ComputeCapabilities:
        declared_gpus, vram = _nvidia_smi()
        if not self.marker_env or os.environ.get(self.marker_env):
            notes = f"{self.provider.value} marker env {self.marker_env!r} not set"
        else:
            notes = f"running inside {self.provider.value}"
        return ComputeCapabilities(
            gpu=declared_gpus > 0,
            gpu_count=declared_gpus or self.section.gpu_count,
            gpu_memory_gb=vram,
            disk_gb=_disk_gb(Path.cwd()),
            ephemeral=True,
            notes=notes,
        )

    def ensure_workspace(self, name: str) -> Path:
        root = Path(self.section.workspace) if self.section.workspace else Path.cwd() / "workspaces"
        workspace = root / name
        workspace.mkdir(parents=True, exist_ok=True)
        return workspace


def lightning_backend(section: ComputeSection | None = None) -> ComputeBackend:
    return RemoteNotebookComputeBackend(
        provider=ComputeProvider.LIGHTNING,
        section=section or ComputeSection(),
        marker_env="LIGHTNING_CLOUD_PROJECT_ID",
    )


def kaggle_backend(section: ComputeSection | None = None) -> ComputeBackend:
    return RemoteNotebookComputeBackend(
        provider=ComputeProvider.KAGGLE,
        section=section or ComputeSection(),
        marker_env="KAGGLE_KERNEL_RUN_TYPE",
    )


def colab_backend(section: ComputeSection | None = None) -> ComputeBackend:
    return RemoteNotebookComputeBackend(
        provider=ComputeProvider.COLAB,
        section=section or ComputeSection(),
        marker_env="COLAB_RELEASE_TAG",
    )


def runpod_backend(section: ComputeSection | None = None) -> ComputeBackend:
    return RemoteNotebookComputeBackend(
        provider=ComputeProvider.RUNPOD,
        section=section or ComputeSection(),
        marker_env="RUNPOD_POD_ID",
    )


BACKEND_FACTORIES = {
    ComputeProvider.LOCAL.value: LocalComputeBackend,
    ComputeProvider.LIGHTNING.value: lightning_backend,
    ComputeProvider.KAGGLE.value: kaggle_backend,
    ComputeProvider.COLAB.value: colab_backend,
    ComputeProvider.RUNPOD.value: runpod_backend,
    ComputeProvider.MODAL.value: runpod_backend,
}


def build_compute_backend(section: ComputeSection | None = None) -> ComputeBackend:
    """Resolve the compute backend named by config (``YAF_COMPUTE_PROVIDER``)."""
    effective = section or ComputeSection()
    factory = BACKEND_FACTORIES.get(effective.provider)
    if factory is None:
        raise ProviderDisabledError(
            f"unknown compute provider {effective.provider!r}; "
            f"choose one of {', '.join(sorted(BACKEND_FACTORIES))}"
        )
    if isinstance(factory, type):
        return factory(section=effective)
    return factory(effective)


def seed_for_shot(topic: str, shot_id: str) -> int:
    return stable_hash(topic, shot_id, "compute") % (2**31)


__all__ = [
    "BACKEND_FACTORIES",
    "ComputeBackend",
    "ComputeCapabilities",
    "LocalComputeBackend",
    "RemoteNotebookComputeBackend",
    "build_compute_backend",
    "colab_backend",
    "kaggle_backend",
    "lightning_backend",
    "runpod_backend",
]