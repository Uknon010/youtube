"""Voice stage: per-beat narration synthesis plus alignment data.

Why per-beat: rendering each script beat to its own clip means the picture cuts
can be timed from *measured* audio durations instead of estimates, so a shot never
drifts away from the line it belongs to. The concatenation is done with ffmpeg's
concat demuxer, which is lossless for same-format WAV input.

Kokoro's ``create_timed()`` word spans are offset beat-by-beat into
``Narration.word_timestamps``, which drives both SRT/VTT captions and the
HyperFrames kinetic caption timeline.
"""

from __future__ import annotations

from pathlib import Path

from app.core.config import Config
from app.core.ffmpeg import run_ffmpeg
from app.core.enums import Capability
from app.core.ids import slugify
from app.core.logging import get_logger
from app.core.providers.base import SpeechRequest, TTSProvider, VoiceSpec
from app.core.providers.registry import get_typed
from app.core.types import Narration, Script
from app.voice.kokoro_tts import KokoroTTSProvider, word_timestamps_from_timings
from app.voice.mock_tts import MockTTSProvider

_logger = get_logger("voice.service")

DEFAULT_VOICE = "mock-narrator"


class VoiceService:
    """Synthesises narration for a script and returns beat-aligned timings."""

    def __init__(self, tts: TTSProvider, config: Config) -> None:
        self.tts = tts
        self.config = config

    def narrate(self, script: Script, *, output_path: Path | None = None, voice_id: str | None = None) -> Narration:
        target = output_path or self.config.paths.audio / f"{slugify(script.topic)}.wav"
        target = Path(target)
        target.parent.mkdir(parents=True, exist_ok=True)

        voice = self._resolve_voice(voice_id)
        beat_dir = target.parent / f"{target.stem}-beats"
        beat_dir.mkdir(parents=True, exist_ok=True)

        offsets: list[float] = [0.0]
        durations: list[float] = []
        segments: list[tuple[Path, float]] = []
        word_times: list[tuple[float, float]] = []
        cursor = 0.0

        for index, beat in enumerate(script.beats):
            segment_path = beat_dir / f"beat-{index:02d}.wav"
            result = self.tts.synthesize(
                SpeechRequest(
                    text=beat.narration,
                    output_path=segment_path,
                    voice=voice,
                    speed=self.config.tts.speed,
                    pitch=self.config.tts.pitch,
                    sample_rate=self.config.media.sample_rate,
                )
            )
            durations.append(result.duration_seconds)
            segments.append((result.audio_path, result.duration_seconds))
            for start, end in result.word_timestamps:
                word_times.append((round(cursor + start, 3), round(cursor + end, 3)))
            cursor += result.duration_seconds
            offsets.append(round(cursor, 3))

        self._concat(segments, target)
        narration = Narration(
            audio_path=str(target),
            duration_seconds=round(cursor, 3),
            sample_rate=self.config.media.sample_rate,
            provider=self.tts.name,
            voice_id=voice.voice_id,
            beat_offsets=tuple(offsets),
            word_timestamps=tuple(word_times),
        )
        _logger.info(
            "narration ready",
            extra={
                "path": str(target),
                "seconds": narration.duration_seconds,
                "beats": len(script.beats),
                "tts": self.tts.name,
                "voice": voice.voice_id,
            },
        )
        return narration

    # -- internals ---------------------------------------------------------- #
    def _resolve_voice(self, voice_id: str | None) -> VoiceSpec:
        """Voice precedence: explicit arg > config YAF_TTS_VOICE_ID > provider default."""
        wanted = voice_id or self.config.tts.voice_id or DEFAULT_VOICE
        available = {spec.voice_id: spec for spec in self.tts.list_voices()}
        if wanted in available:
            return available[wanted]
        first = self.tts.list_voices()
        if first:
            _logger.warning(
                "requested voice unavailable, using provider default",
                extra={"requested": wanted, "provider": self.tts.name},
            )
            return first[0]
        return VoiceSpec(voice_id=wanted)

    @staticmethod
    @staticmethod
    def _concat(segments: list[tuple[Path, float]], output: Path) -> None:
        """Concatenate per-beat WAVs losslessly.

        The concat list intentionally carries NO ``duration`` directives and
        does NOT repeat the last file: that recipe exists for single-frame
        *images*, where the demuxer must be told how long a frame lasts. For
        audio files each entry already has a natural duration, and repeating
        the last file re-appends its full length - which used to leave a
        duplicated final beat on disk (narration.wav ~6s longer than the
        video) even though every downstream stage agreed on the correct
        time because the mux trims with ``-shortest``.
        """
        if not segments:
            raise ValueError("cannot concatenate an empty narration list")
        if len(segments) == 1:
            output.write_bytes(segments[0][0].read_bytes())
            return
        list_file = output.parent / "concat.txt"
        lines = ["ffconcat version 1.0"]
        lines += [f"file '{Path(path).as_posix()}'" for path, _ in segments]
        list_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
        run_ffmpeg(
            [
                "-f", "concat",
                "-safe", "0",
                "-i", str(list_file),
                "-c:a", "pcm_s16le",
                str(output),
            ]
        )


def build_voice_service(config: Config, tts: TTSProvider | None = None) -> VoiceService:
    provider = tts or get_typed(Capability.TTS, config.providers.tts, TTSProvider)
    return VoiceService(provider, config)


def default_mock_tts() -> MockTTSProvider:
    return MockTTSProvider()


__all__ = [
    "DEFAULT_VOICE",
    "KokoroTTSProvider",
    "VoiceService",
    "build_voice_service",
    "word_timestamps_from_timings",
]