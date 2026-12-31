"""Kokoro-82M local neural TTS backend (offline, CPU, word-timed).

Uses ``kokoro-onnx>=0.7.0`` with the fp16 ONNX graph and the voices bank from
``thewh1teagle/kokoro-onnx`` release ``model-files-v1.1``:

    data/assets/voices/kokoro/kokoro-v1.0.fp16.onnx
    data/assets/voices/kokoro/voices-v1.0.bin

``create_timed()`` returns phoneme-level spans because this export includes a
``duration`` output. Those spans are converted into word spans aligned with the
narration text and written as a <wav>.timestamps.json sidecar next to every WAV,
so downstream captioning and HyperFrames kinetic overlays sync to real speech.
Weights are never committed to git (see .gitignore).
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from app.core.enums import Capability
from app.core.errors import ConfigError, ProviderDisabledError, TransientError
from app.core.logging import get_logger
from app.core.providers.base import SpeechRequest, SpeechResult, TTSProvider, VoiceSpec
from app.core.providers.registry import register

_logger = get_logger("voice.kokoro")

MODEL_FILE = "kokoro-v1.0.fp16.onnx"
VOICES_FILE = "voices-v1.0.bin"
MODEL_RELEASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1"
DEFAULT_VOICE = "am_michael"
DEFAULT_SPEED = 1.0
DEFAULT_LANG = "en-us"
SAMPLE_RATE = 24000

_CURATED_VOICES: tuple[VoiceSpec, ...] = (
    VoiceSpec(voice_id="am_michael", description="Warm clarity, American male (default)", local=True),
    VoiceSpec(voice_id="af_heart", description="Expressive, warm American female", local=True),
    VoiceSpec(voice_id="af_bella", description="Confident American female", local=True),
    VoiceSpec(voice_id="am_adam", description="Deep American male", local=True),
    VoiceSpec(voice_id="bf_emma", description="Warm British female", local=True),
    VoiceSpec(voice_id="bm_george", description="Measured British male", local=True),
)


def _flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def kokoro_assets_dir() -> Path:
    """Directory holding the Kokoro ONNX model and voices bank."""
    configured = os.environ.get("YAF_KOKORO_ASSETS_DIR", "").strip()
    if configured:
        return Path(configured).expanduser()
    from app.core.config import get_config

    return get_config().paths.assets / "voices" / "kokoro"


def default_model_path() -> Path:
    return Path(os.environ.get("YAF_KOKORO_MODEL_PATH", "").strip() or kokoro_assets_dir() / MODEL_FILE)


def default_voices_path() -> Path:
    return Path(os.environ.get("YAF_KOKORO_VOICES_PATH", "").strip() or kokoro_assets_dir() / VOICES_FILE)


@register(Capability.TTS, "kokoro", description="Kokoro-82M local neural TTS (CPU, word-timed, offline)")
def build_kokoro() -> KokoroTTSProvider:
    """Factory respecting runtime env for voice selection and weights."""
    voice_id = os.environ.get("YAF_TTS_VOICE_ID", "").strip() or DEFAULT_VOICE
    try:
        speed = float(os.environ.get("YAF_TTS_SPEED", "").strip() or DEFAULT_SPEED)
    except ValueError:
        speed = DEFAULT_SPEED
    return KokoroTTSProvider(
        model_path=default_model_path(),
        voices_path=default_voices_path(),
        voice_id=voice_id,
        speed=speed,
        auto_download=_flag("YAF_KOKORO_AUTO_DOWNLOAD"),
    )


class KokoroTTSProvider(TTSProvider):
    """Local Kokoro-82M ONNX synthesis with phoneme-derived word timestamps."""

    name = "kokoro"

    def __init__(
        self,
        model_path: Path | str | None = None,
        voices_path: Path | str | None = None,
        *,
        voice_id: str = DEFAULT_VOICE,
        speed: float = DEFAULT_SPEED,
        lang: str = DEFAULT_LANG,
        auto_download: bool = False,
        engine: Any | None = None,
    ) -> None:
        self.model_path = Path(model_path) if model_path is not None else default_model_path()
        self.voices_path = Path(voices_path) if voices_path is not None else default_voices_path()
        self.voice_id = voice_id or DEFAULT_VOICE
        self.speed = speed
        self.lang = lang or DEFAULT_LANG
        self.auto_download = auto_download or _flag("YAF_KOKORO_AUTO_DOWNLOAD")
        self._engine = engine

    # ------------------------------------------------------------------ #
    def synthesize(self, request: SpeechRequest) -> SpeechResult:
        voice_id = request.voice.voice_id or self.voice_id
        speed = request.speed if request.speed and request.speed != 1.0 else self.speed
        speed = max(0.5, min(2.0, float(speed)))
        engine = self._load_engine()
        if voice_id not in self._voice_names():
            raise ConfigError(
                f"kokoro voice {voice_id!r} not found in {self.voices_path}; "
                f"choose from {', '.join(sorted(self._voice_names())[:8])}..."
            )
        started = time.monotonic()
        try:
            audio, sample_rate, phoneme_timings = engine.create_timed(
                request.text,
                voice_id,
                speed=speed,
                lang=self.lang,
            )
        except Exception as exc:  # noqa: BLE001 - onnxruntime/espeak raise broad families
            raise TransientError(self.name, f"kokoro synthesis crashed: {exc}") from exc
        import numpy as np
        import soundfile as sf

        samples = np.asarray(audio, dtype=np.float32)
        duration = len(samples) / max(int(sample_rate), 1)
        if duration <= 0:
            raise TransientError(self.name, "kokoro produced a zero-length waveform")

        output = Path(request.output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        wav_path = output.with_suffix(".wav")
        sf.write(str(wav_path), samples, int(sample_rate), subtype="PCM_16")

        phonemizer = getattr(engine, "tokenizer", None)
        words = word_timestamps_from_timings(
            request.text,
            phoneme_timings,
            phonemizer=getattr(phonemizer, "phonemize", None),
        )
        sidecar = wav_path.with_name(f"{wav_path.stem}.timestamps.json")
        sidecar.write_text(
            json.dumps(
                {
                    "provider": self.name,
                    "voice_id": voice_id,
                    "speed": speed,
                    "sample_rate": int(sample_rate),
                    "duration_seconds": round(duration, 3),
                    "word_timestamps": [[round(start, 3), round(end, 3)] for start, end in words],
                    "phoneme_timings": [
                        {"phoneme": item.phoneme, "start": round(float(item.start), 3), "end": round(float(item.end), 3)}
                        for item in phoneme_timings
                    ],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        _logger.info(
            "kokoro synthesis complete",
            extra={
                "path": str(wav_path),
                "seconds": round(duration, 3),
                "words": len(words),
                "voice": voice_id,
                "elapsed": round(time.monotonic() - started, 2),
            },
        )
        return SpeechResult(
            audio_path=wav_path,
            duration_seconds=round(duration, 3),
            sample_rate=int(sample_rate),
            channels=1,
            provider=self.name,
            voice_id=voice_id,
            word_timestamps=words,
            is_speech=True,
        )

    def list_voices(self) -> Sequence[VoiceSpec]:
        names = self._voice_names()
        if names == set():
            return _CURATED_VOICES
        known = {spec.voice_id: spec for spec in _CURATED_VOICES}
        return tuple(
            known.get(name, VoiceSpec(voice_id=name, description="Kokoro voice", local=True))
            for name in sorted(names)
        )

    def health(self) -> tuple[bool, str]:
        if not self.model_path.is_file() or not self.voices_path.is_file():
            if self.auto_download:
                return True, "weights will be downloaded on first synthesis"
            hint = (
                f"download with curl -fL -o data/assets/voices/kokoro/{MODEL_FILE} "
                f"{MODEL_RELEASE}/{MODEL_FILE} and voices-v1.0.bin; "
                "or set YAF_KOKORO_AUTO_DOWNLOAD=true"
            )
            return False, f"kokoro weights missing (model={self.model_path}, voices={self.voices_path}); {hint}"
        try:
            import kokoro_onnx  # noqa: F401
            import soundfile  # noqa: F401
        except ImportError as exc:
            return False, f"kokoro-onnx/soundfile not installed: {exc}"
        return True, f"kokoro ready at {self.model_path}"

    # ------------------------------------------------------------------ #
    def _voice_names(self) -> set[str]:
        if self._engine is not None and hasattr(self._engine, "get_voices"):
            return set(self._engine.get_voices())
        if not self.voices_path.is_file():
            return set()
        try:
            import numpy as np

            with np.load(self.voices_path, mmap_mode="r", allow_pickle=False) as bank:
                return set(bank.files)
        except Exception:  # noqa: BLE001 - malformed voice bank is handled by health()
            return set()

    def _load_engine(self) -> Any:
        if self._engine is not None:
            return self._engine
        try:
            from kokoro_onnx import Kokoro
        except ImportError as exc:
            raise ProviderDisabledError("kokoro", "kokoro-onnx not installed: pip install 'kokoro-onnx>=0.7.0' soundfile") from exc
        self._ensure_weights()
        try:
            self._engine = Kokoro(str(self.model_path), str(self.voices_path))
        except Exception as exc:  # noqa: BLE001 - onnxruntime raises a broad family
            raise ProviderDisabledError("kokoro", f"could not load Kokoro model: {exc}") from exc
        return self._engine

    def _ensure_weights(self) -> None:
        if self.model_path.is_file() and self.voices_path.is_file():
            return
        if not self.auto_download:
            raise ConfigError(
                f"kokoro weights missing (model={self.model_path}, voices={self.voices_path}). "
                f"Download both from {MODEL_RELEASE} into data/assets/voices/kokoro/ "
                "or set YAF_KOKORO_AUTO_DOWNLOAD=true."
            )
        import urllib.request

        for filename, target in ((MODEL_FILE, self.model_path), (VOICES_FILE, self.voices_path)):
            if target.is_file():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            url = f"{MODEL_RELEASE}/{filename}"
            _logger.warning("downloading kokoro weights", extra={"url": url, "dest": str(target)})
            try:
                with urllib.request.urlopen(url, timeout=600) as response, target.open("wb") as handle:
                    handle.write(response.read())
            except Exception as exc:
                raise TransientError(self.name, f"kokoro weight download failed: {exc}") from exc


# --------------------------------------------------------------------------- #
# timestamp export
# --------------------------------------------------------------------------- #
def word_timestamps_from_timings(
    text: str,
    timings: Sequence[Any],
    *,
    phonemizer: Any | None = None,
) -> tuple[tuple[float, float], ...]:
    """Map ``create_timed()`` phoneme spans onto the words of ``text``.

    Kokoro's phonemised string is a space-separated sequence of word phonemes,
    and its timings contain exactly one ``Timing`` per phoneme character. When
    the phoneme string matches the concatenated timing phonemes we slice at the
    exact word boundaries; otherwise (numbers, abbreviations, punctuation) we
    distribute the timed span proportionally by word length. The output always
    has one ``(start, end)`` pair per word so caption chunking stays aligned.
    """
    words = text.split()
    if not words or not timings:
        return ()
    spans = [(max(0.0, float(item.start)), max(0.0, float(item.end))) for item in timings]
    duration = max((end for _, end in spans), default=0.0)

    groups: list[tuple[int, int]] = []
    if phonemizer is not None:
        try:
            phonemes = phonemizer(text)
            if phonemes == "".join(item.phoneme for item in timings):
                cursor = 0
                for chunk in phonemes.split(" "):
                    if not chunk:
                        cursor += 1
                        continue
                    groups.append((cursor, cursor + len(chunk)))
                    cursor += len(chunk) + 1
        except Exception:  # noqa: BLE001 - phonemizer is an optional alignment aid
            groups = []

    if len(groups) == len(words):
        word_spans: list[tuple[float, float]] = []
        for start_idx, end_idx in groups:
            inner = spans[start_idx:end_idx]
            if not inner:
                continue
            word_spans.append((inner[0][0], inner[-1][1]))
    else:
        weights = [max(1, len(word.strip(".,!?;:\"'()-"))) for word in words]
        total_weight = sum(weights)
        n = len(spans)
        word_spans = []
        cursor = 0
        for index, weight in enumerate(weights):
            end = n if index == len(weights) - 1 else min(n, cursor + max(1, round(n * weight / total_weight)))
            inner = spans[cursor:end]
            cursor = end
            if not inner:
                continue
            word_spans.append((inner[0][0], inner[-1][1]))

    if not word_spans:
        return ()
    if len(word_spans) != len(words):
        per = duration / len(words)
        return tuple((round(i * per, 3), round((i + 1) * per, 3)) for i in range(len(words)))

    result: list[tuple[float, float]] = []
    last_end = 0.0
    for span_start, span_end in word_spans:
        clamped_start = max(last_end, min(span_start, duration))
        clamped_end = max(clamped_start, min(max(span_end, clamped_start), duration))
        result.append((round(clamped_start, 3), round(clamped_end, 3)))
        last_end = clamped_end
    return tuple(result)


__all__ = [
    "DEFAULT_LANG",
    "DEFAULT_SPEED",
    "DEFAULT_VOICE",
    "MODEL_FILE",
    "MODEL_RELEASE",
    "SAMPLE_RATE",
    "VOICES_FILE",
    "KokoroTTSProvider",
    "build_kokoro",
    "default_model_path",
    "default_voices_path",
    "kokoro_assets_dir",
    "word_timestamps_from_timings",
]
