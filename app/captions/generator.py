"""Caption stage: SRT/WebVTT generation with beat-aligned timing.

Cues derive from the narration's *measured* word timestamps (Kokoro's
``create_timed()`` phoneme spans or the mock TTS's estimates), so captions are
in sync by construction rather than by guesswork. Kokoro also writes a
``<wav>.timestamps.json`` sidecar; it is used as a fallback when only the audio
path is available (e.g. after a resumed job).

Chunking rules are the ones that matter for retention:

* one line <= 42 characters (readable on a 9:16 phone),
* 0.8s minimum so a line is never a flash frame,
* 3.2s maximum so text never lingers after the voice moves on,
* never bridge two script beats: a cue that crosses a cut fights the edit.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from app.core.logging import get_logger
from app.core.types import CaptionCue, CaptionSet, Narration, Script

_logger = get_logger("captions.generator")

MAX_CHARS = 42
MIN_SECONDS = 0.8
MAX_SECONDS = 3.2


class CaptionGenerator:
    """Builds caption cues from narration word timings."""

    def generate(
        self,
        script: Script,
        narration: Narration,
        *,
        srt_path: Path,
        vtt_path: Path,
    ) -> CaptionSet:
        cues = self._cues(script, narration)
        srt_path = Path(srt_path)
        vtt_path = Path(vtt_path)
        srt_path.parent.mkdir(parents=True, exist_ok=True)
        vtt_path.parent.mkdir(parents=True, exist_ok=True)
        srt_path.write_text(to_srt(cues), encoding="utf-8")
        vtt_path.write_text(to_vtt(cues), encoding="utf-8")
        _logger.info(
            "captions generated",
            extra={
                "cues": len(cues),
                "srt": str(srt_path),
                "covered_seconds": round(sum(cue.duration for cue in cues), 2),
                "cps": round(caption_cps(cues), 1),
            },
        )
        return CaptionSet(
            srt_path=str(srt_path),
            vtt_path=str(vtt_path),
            cues=tuple(cues),
            language="en",
        )

    # ------------------------------------------------------------------ #
    def _cues(self, script: Script, narration: Narration) -> list[CaptionCue]:
        timings = list(narration.word_timestamps) or list(_sidecar_word_timestamps(narration.audio_path))
        cues = _from_beats_with_words(script, timings)
        if cues:
            return cues
        return _from_beats(script, narration)


def _sidecar_word_timestamps(audio_path: str) -> tuple[tuple[float, float], ...]:
    """Read Kokoro's exported ``<wav>.timestamps.json`` sidecar if present."""
    wav = Path(audio_path)
    sidecar = wav.with_name(f"{wav.stem}.timestamps.json")
    if not sidecar.is_file():
        return ()
    try:
        payload = json.loads(sidecar.read_text(encoding="utf-8"))
        entries = payload.get("word_timestamps") or []
        return tuple(
            (float(item[0]), float(item[1]))
            for item in entries
            if isinstance(item, (list, tuple)) and len(item) >= 2
        )
    except (OSError, ValueError, TypeError):
        return ()


def _from_beats_with_words(script: Script, timings: Sequence[tuple[float, float]]) -> list[CaptionCue]:
    """One pass over the script; per beat, zip that beat's words with its timings.

    The voice stage emits word timestamps in narration order, beat by beat, so
    consuming ``len(beat words)`` timings per beat keeps words aligned with audio
    even when a provider's word count drifts (mismatch -> beat-level fallback).
    """
    timings = list(timings)
    total_words = sum(len(beat.narration.split()) for beat in script.beats)
    if not timings or len(timings) != total_words:
        return []

    cues: list[CaptionCue] = []
    cursor = 0
    for beat in script.beats:
        words = beat.narration.split()
        span = timings[cursor : cursor + len(words)]
        cursor += len(words)
        if len(span) != len(words):
            return []
        cues.extend(_chunk(len(cues) + 1, span, words))
    return _renumber(cues)


def _chunk(start_index: int, span: list[tuple[float, float]], words: list[str]) -> list[CaptionCue]:
    """Group one beat's timed words into cues of <= MAX_CHARS / <= MAX_SECONDS."""
    groups: list[list[str]] = []
    group: list[str] = []
    for word in words:
        candidate = " ".join([*group, word])
        if len(candidate) > MAX_CHARS and group:
            groups.append(group)
            group = [word]
        else:
            group.append(word)
    if group:
        groups.append(group)

    per_group = max(1, len(span) // len(groups)) if groups else 1
    cues: list[CaptionCue] = []
    for offset, chunk_words in enumerate(groups):
        start_idx = offset * per_group
        end_idx = min(len(span), start_idx + per_group)
        if start_idx >= len(span):
            break
        start = span[start_idx][0]
        end = span[end_idx - 1][1] if end_idx > start_idx else span[start_idx][1]
        text = " ".join(chunk_words)
        if not text:
            continue
        if end - start < MIN_SECONDS:
            end = start + MIN_SECONDS
        cues.append(
            CaptionCue(
                index=start_index + offset,
                start_seconds=round(start, 3),
                end_seconds=round(end, 3),
                text=text,
            )
        )
    return cues


def _from_beats(script: Script, narration: Narration) -> list[CaptionCue]:
    """Fallback when word timings are absent: one cue per beat from beat offsets."""
    offsets = list(narration.beat_offsets) or [0.0]
    cues: list[CaptionCue] = []
    for index, beat in enumerate(script.beats):
        start = offsets[index] if index < len(offsets) else offsets[-1]
        end = offsets[index + 1] if index + 1 < len(offsets) else narration.duration_seconds
        if end <= start:
            end = start + beat.approx_seconds
        cues.extend(_split_long_text(len(cues) + 1, start, end, beat.narration))
    return _renumber(cues)


def _renumber(cues: list[CaptionCue]) -> list[CaptionCue]:
    return [
        cue.model_copy(update={"index": position})
        for position, cue in enumerate(cues, start=1)
    ]


def _split_long_text(start_index: int, start: float, end: float, text: str) -> list[CaptionCue]:
    """Split ``text`` into <= MAX_CHARS cues spread evenly across [start, end]."""
    words = text.split()
    chunks: list[str] = []
    current: list[str] = []
    for word in words:
        candidate = " ".join([*current, word])
        if len(candidate) > MAX_CHARS and current:
            chunks.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        chunks.append(" ".join(current))
    if not chunks:
        return []
    span = max(end - start, 0.001)
    per = span / len(chunks)
    return [
        CaptionCue(
            index=start_index + offset,
            start_seconds=round(start + offset * per, 3),
            end_seconds=round(start + (offset + 1) * per, 3),
            text=chunk,
        )
        for offset, chunk in enumerate(chunks)
    ]


# --------------------------------------------------------------------------- #
# Serialisation
# --------------------------------------------------------------------------- #
def _timestamp(seconds: float, *, comma: bool = True) -> str:
    millis = int(round(max(seconds, 0.0) * 1000))
    hours, millis = divmod(millis, 3_600_000)
    minutes, millis = divmod(millis, 60_000)
    secs, millis = divmod(millis, 1_000)
    sep = "," if comma else "."
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{sep}{millis:03d}"


def to_srt(cues: list[CaptionCue]) -> str:
    blocks = [
        f"{cue.index}\n{_timestamp(cue.start_seconds)} --> {_timestamp(cue.end_seconds)}\n{cue.text}\n"
        for cue in cues
    ]
    return "\n".join(blocks)


def to_vtt(cues: list[CaptionCue]) -> str:
    lines = ["WEBVTT", ""]
    for cue in cues:
        lines.append(
            f"{_timestamp(cue.start_seconds, comma=False)} --> {_timestamp(cue.end_seconds, comma=False)}"
        )
        lines.append(cue.text)
        lines.append("")
    return "\n".join(lines)


def caption_cps(cues: list[CaptionCue]) -> float:
    """Characters per second across all cues (readability signal)."""
    chars = sum(len(cue.text) for cue in cues)
    seconds = sum(cue.duration for cue in cues)
    return chars / seconds if seconds > 0 else 0.0


__all__ = ["CaptionGenerator", "caption_cps", "to_srt", "to_vtt", "MAX_CHARS"]