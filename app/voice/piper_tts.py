"""Piper TTS backend: local neural narration, fully offline once voice exists.

Piper runs on CPU, is MIT-licensed, and its voices are permissively licensed.
The voice weights (~100MB / voice) are *not* downloaded automatically:
``YAF_PIPER_MODEL_PATH`` must point to an ``.onnx`` voice you've fetched once,
or set ``YAF_PIPER_AUTO_DOWNLOAD=true`` to fetch from HuggingFace on first use.

Default free voices (all permissively licensed for use):
  en_US-lessac-medium   - neutral, clear
  en_US-libritts-high   - expressive
  en_GB-semaine-medium  - British, warm
"""

from __future__ import annotations

import time
import wave
from collections.abc import Sequence
from pathlib import Path

from app.core.enums import Capability
from app.core.errors import ConfigError, ProviderDisabledError, TransientError
from app.core.logging import get_logger
from app.core.providers.base import SpeechRequest, SpeechResult, TTSProvider, VoiceSpec
from app.core.providers.registry import register
from app.core.retry import DEFAULT_POLICY, run_with_retry

_logger = get_logger("voice.piper")

_PIPER_VOICES: tuple[VoiceSpec, ...] = (
    VoiceSpec(voice_id="en_US-lessac-medium", description="Neutral clear US voice (recommended)", local=True),
    VoiceSpec(voice_id="en_US-libritts-high", description="Expressive US voice", local=True),
    VoiceSpec(voice_id="en_GB-semaine-medium", description="Warm GB voice", local=True),
)

DEFAULT_VOICE = "en_US-lessac-medium"


def _flag(name: str) -> bool:
    import os

    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


@register(Capability.TTS, "piper", description="Piper local neural TTS (offline, free, small CPU weights)")
def build_piper() -> "PiperTTSProvider":
    """Factory that respects YAF_PIPER_MODEL_PATH at resolution time."""
    import os

    path = os.environ.get("YAF_PIPER_MODEL_PATH", "").strip()
    return PiperTTSProvider(model_path=path, auto_download=_flag("YAF_PIPER_AUTO_DOWNLOAD"))


class PiperTTSProvider(TTSProvider):
    """Local neural TTS; no GPU required, no network once the voice is on disk.

    Never auto-downloads weights: either ``YAF_PIPER_MODEL_PATH`` points at an
    existing ``.onnx`` voice, or the user has explicitly set
    ``YAF_PIPER_AUTO_DOWNLOAD=true``.
    """

    name = "piper"

    def __init__(self, model_path: str = "", *, auto_download: bool = False, silence_ms: int = 0) -> None:
        self.model_path = model_path
        self.auto_download = auto_download or _flag("YAF_PIPER_AUTO_DOWNLOAD")
        self.silence_ms = silence_ms
        self._voice: object | None = None

    def list_voices(self) -> Sequence[VoiceSpec]:
        return _PIPER_VOICES

    def synthesize(self, request: SpeechRequest) -> SpeechResult:
        voice = self._load_voice(request.voice)
        duration = self._synthesize_to_wav(voice, request)
        _logger.info(
            "piper synthesis complete",
            extra={
                "path": str(request.output_path),
                "seconds": round(duration, 3),
                "voice": request.voice.voice_id,
            },
        )
        return SpeechResult(
            audio_path=Path(request.output_path),
            duration_seconds=round(duration, 3),
            sample_rate=request.sample_rate,
            channels=1,
            provider=self.name,
            voice_id=request.voice.voice_id,
            word_timestamps=_word_timestamps(request.text, duration),
            is_speech=True,
        )

    def health(self) -> tuple[bool, str]:
        try:
            model = self._model_candidate(self._default_voice())
        except ConfigError as exc:
            return False, str(exc)
        return (True, f"voice ready at {model}") if model.exists() else (False, f"no voice on disk at {model}")

    # ------------------------------------------------------------------ #
    def _model_candidate(self, voice: VoiceSpec) -> Path:
        if self.model_path:
            candidate = Path(self.model_path)
            if candidate.exists():
                return candidate
            raise ConfigError(
                f"piper voice file not found at {candidate}. "
                "Fix YAF_PIPER_MODEL_PATH or set YAF_PIPER_AUTO_DOWNLOAD=true and clear it to download."
            )
        from app.core.config import get_config

        cfg = get_config()
        voice_dir = Path(cfg.paths.assets) / "voices" / voice.voice_id
        onnx = next(voice_dir.glob("*.onnx"), None) if voice_dir.is_dir() else None
        if onnx:
            return onnx
        if self.auto_download:
            return self._download_voice(voice.voice_id, voice_dir)
        raise ConfigError(
            f"piper voice {voice.voice_id!r} not found on disk. "
            "Set YAF_PIPER_MODEL_PATH to a downloaded .onnx, or set YAF_PIPER_AUTO_DOWNLOAD=true"
        )

    def _load_voice(self, voice: VoiceSpec) -> object:
        if self._voice is not None:
            return self._voice
        model = self._model_candidate(voice)
        try:
            import piper
        except ImportError as exc:
            raise ProviderDisabledError("piper", "piper-tts not installed: pip install piper-tts") from exc
        try:
            self._voice = piper.PiperVoice.load(str(model), use_cuda=False)
        except Exception as exc:  # noqa: BLE001 - onnxruntime raises a broad family
            raise ProviderDisabledError("piper", f"failed to load voice {model}: {exc}") from exc
        return self._voice

    def _synthesize_to_wav(self, voice_obj: object, request: SpeechRequest) -> float:
        output = Path(request.output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        try:
            from piper import SynthesisConfig

            config = SynthesisConfig(
                length_scale=max(0.6, min(2.0, 1.0 / max(request.speed, 0.25))),
                noise_scale=0.667,
                noise_w_scale=0.8,
                normalize_audio=True,
                volume=1.0,
            )
            target = output.with_suffix(".wav")
            with wave.open(str(target), "wb") as wav_file:
                voice_obj.synthesize_wav(request.text, wav_file, syn_config=config)  # type: ignore[attr-defined]
        except Exception as exc:  # noqa: BLE001 - piper/onnxruntime raise a broad family
            raise TransientError(self.name, f"piper synthesis crashed: {exc}") from exc
        duration = _wav_duration(target)
        if duration <= 0:
            raise TransientError(self.name, "piper produced a silent/zero-length WAV")
        _logger.debug(
            "piper rendered",
            extra={"seconds": round(duration, 3), "elapsed": round(time.monotonic() - started, 2), "output": str(target)},
        )
        return duration

    def _default_voice(self) -> VoiceSpec:
        return next((v for v in _PIPER_VOICES if v.voice_id == DEFAULT_VOICE), _PIPER_VOICES[0])

    # ------------------------------------------------------------------ #
    def _download_voice(self, voice_id: str, target_dir: Path) -> Path:
        target_dir.mkdir(parents=True, exist_ok=True)
        slug = _voice_slug(voice_id)
        url = f"https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/{slug}.onnx"
        onnx = target_dir / f"{voice_id}.onnx"
        if onnx.exists():
            return onnx

        def _fetch(u: str, dst: Path) -> Path:
            import urllib.request

            try:
                with urllib.request.urlopen(u, timeout=300) as response, dst.open("wb") as handle:
                    handle.write(response.read())
                return dst
            except Exception as exc:
                raise TransientError(self.name, f"voice download failed: {exc}") from exc

        _logger.warning("downloading piper voice weights", extra={"url": url, "dest": str(onnx)})
        return run_with_retry(_fetch, DEFAULT_POLICY, (TransientError,), url, onnx)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _voice_slug(voice_id: str) -> str:
    """'en_US-lessac-medium' -> 'en/en_US/lessac/medium/en_US-lessac-medium'."""
    parts = voice_id.split("-", 1)
    lang = parts[0]
    rest = parts[1] if len(parts) > 1 else voice_id
    bits = rest.rsplit("-", 1)
    if len(bits) == 2:
        return f"{lang[:2]}/{lang}/{bits[0]}/{bits[1]}/{voice_id}"
    return f"{lang[:2]}/{lang}/{rest}/{voice_id}"


def _wav_duration(path: Path) -> float:
    try:
        with wave.open(str(path), "rb") as handle:
            return handle.getnframes() / max(handle.getframerate(), 1)
    except (OSError, wave.Error):
        return 0.0


def _word_timestamps(text: str, duration: float) -> tuple[tuple[float, float], ...]:
    words = text.split()
    if not words:
        return ()
    per_word = duration / max(len(words), 1)
    return tuple(
        (round(i * per_word, 3), round(min((i + 1) * per_word, duration), 3))
        for i in range(len(words))
    )


def default_voice_path(assets_dir: Path) -> Path:
    """Convenience: where a downloaded default voice lives under data/assets."""
    return assets_dir / "voices" / DEFAULT_VOICE / f"{DEFAULT_VOICE}.onnx"


__all__ = ["PiperTTSProvider", "DEFAULT_VOICE", "default_voice_path", "_voice_slug"]