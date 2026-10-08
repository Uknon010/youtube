"""Storyboard stage: map script beats to timed, promptable shots.

Timing strategy: narration is authoritative. If audio timings exist they are used
to place shot boundaries (so picture never drifts from voice); otherwise shots are
laid out proportionally from each beat's ``approx_seconds``. The canvas always
matches the active content profile (9:16 portrait for Shorts, 16:9 landscape for
long-form) because the profile drives the config the builder reads.
"""

from __future__ import annotations

from app.core.config import Config
from app.core.enums import Capability
from app.core.errors import StageFailedError
from app.core.ids import slugify, stable_hash
from app.core.logging import get_logger
from app.core.providers.base import LLMMessage, LLMProvider, LLMRequest
from app.core.providers.registry import get_typed
from app.core.types import Narration, Script, Storyboard, Storyboard as _SB  # noqa: F401
from app.scripting.prompts import LLMStoryboard

_logger = get_logger("storyboard.builder")

SYSTEM = """\
You are a storyboard artist and motion designer for YouTube video.
Each shot gets one clear visual prompt describing a single subject and a single motion.
Prompts must be text-render safe: ask for no lettering, no watermarks, no logos.
Prompts must be describeable as a flat vector illustration so they can be generated cheaply.
Match the requested canvas orientation exactly, and keep compositions readable at
phone size: one subject, generous negative space for captions.
Return strict JSON only.
"""

_MOTIONS = {"static", "pan", "zoom_in", "zoom_out", "parallax"}


class StoryboardBuilder:
    """Builds a :class:`Storyboard` from a script (and optional narration timings)."""

    def __init__(self, llm: LLMProvider, config: Config) -> None:
        self.llm = llm
        self.config = config

    def build(self, script: Script, narration: Narration | None = None) -> Storyboard:
        request = LLMRequest(
            messages=[
                LLMMessage(role="system", content=SYSTEM),
                LLMMessage(role="user", content=self._user_prompt(script)),
            ],
            temperature=0.7,
            json_mode=True,
            seed=self.config.pipeline.seed,
        )
        payload = self.llm.structured(request, LLMStoryboard)
        shots = self._normalise(payload, script, narration)
        if narration is not None:
            _logger.debug(
                "storyboard timed from narration",
                extra={"shots": len(shots), "narration_seconds": narration.duration_seconds},
            )
        if not shots:
            raise StageFailedError("storyboard", "no usable shots produced")
        shots = self._subdivide_for_long_form(shots)
        media = self.config.media
        storyboard = Storyboard(
            topic=payload.topic or script.topic,
            shots=tuple(shots),
            orientation=media.orientation,  # type: ignore[arg-type]
            width=media.width,
            height=media.height,
            fps=media.fps,
            global_style=payload.global_style or (
                "bold flat vector, high contrast, vertical"
                if media.orientation == "portrait"
                else "bold flat vector, high contrast, wide composition"
            ),
            palette=tuple(payload.palette) or ("#0F172A", "#38BDF8", "#F472B6"),
        )
        _logger.info(
            "storyboard built",
            extra={
                "topic": storyboard.topic,
                "shots": len(storyboard.shots),
                "total_seconds": storyboard.total_seconds,
                "generated_video_shots": sum(1 for shot in storyboard.shots if shot.use_generated_video),
            },
        )
        return storyboard

    # -- prompt ------------------------------------------------------------- #
    @staticmethod
    def _user_prompt(script: Script) -> str:
        beats = " > ".join(beat.label for beat in script.beats)
        narration_lines = "\n".join(f"[{beat.label}] {beat.narration}" for beat in script.beats)
        return (
            f"TASK: storyboard\n"
            f"topic: {script.topic}\n"
            f"beats: {beats}\n\n"
            f"SCRIPT:\n{narration_lines}\n\n"
            f"Produce exactly one shot per beat, in the same order.\n"
            f"Return JSON: topic, shots[], width, height, fps, global_style, palette[].\n"
            f"Each shot: shot_id, beat_label, start_seconds, duration_seconds, visual_prompt, "
            f"negative_prompt, on_screen_text, visual_style, motion, use_generated_video, sfx_cue, caption.\n"
            f"Set use_generated_video=true for at most 3 shots (motion matters most on the hook and payoff)."
        )

    # -- normalisation ------------------------------------------------------ #
    def _normalise(
        self, payload: LLMStoryboard, script: Script, narration: Narration | None
    ) -> list[Storyboard]:
        from app.core.types import Shot

        shot_count = len(payload.shots)
        if narration is not None and len(narration.beat_offsets) == shot_count + 1:
            offsets = narration.beat_offsets
            durations = [max(1.2, offsets[i + 1] - offsets[i]) for i in range(shot_count)]
            starts = [offsets[i] for i in range(shot_count)]
        else:
            durations = self._durations(script, shot_count, narration)
            starts, durations = _proportional_layout(durations)

        shots: list[Shot] = []
        for index, raw in enumerate(payload.shots):
            duration = durations[index]
            motion = raw.motion if raw.motion in _MOTIONS else "zoom_in"
            prompt = raw.visual_prompt.strip() or f"{script.topic}, abstract editorial illustration"
            on_screen = (raw.on_screen_text or script.beats[min(index, len(script.beats) - 1)].on_screen_text).strip()
            shots.append(
                Shot(
                    shot_id=raw.shot_id.strip() or f"shot-{index + 1:02d}",
                    beat_label=raw.beat_label or script.beats[min(index, len(script.beats) - 1)].label,
                    start_seconds=round(starts[index], 3),
                    duration_seconds=round(duration, 3),
                    visual_prompt=prompt,
                    negative_prompt=raw.negative_prompt.strip()
                    or "text artifacts, watermark, logo, deformed hands, blurry",
                    on_screen_text=on_screen[:40],
                    visual_style=raw.visual_style.strip() or payload.global_style.strip(),
                    motion=motion,  # type: ignore[arg-type]
                    use_generated_video=bool(raw.use_generated_video)
                    and self.config.pipeline.enable_video_generation,
                    sfx_cue=raw.sfx_cue.strip()[:60],
                    caption=(raw.caption or on_screen).strip()[:80],
                )
            )
        return shots

    def _subdivide_for_long_form(self, shots: list) -> list:
        """Split each beat into contiguous sub-shots for the long profile.

        Long-form beats run 30+ seconds; one static Ken Burns per beat reads as
        a slideshow. Sub-shots keep narration-authoritative timing: they
        subdivide the beat's measured window exactly, so picture cuts happen
        *within* the voice's beat - standard B-roll practice - and never drift.
        """
        k = self.config.pipeline.long_form_shots_per_beat
        if self.config.pipeline.profile != "long" or k <= 1:
            return shots
        motions = ("zoom_in", "pan", "zoom_out", "zoom_in")
        framings = ("wide establishing view", "close detail of one element", "abstract supporting texture")
        result: list = []
        for shot in shots:
            per = shot.duration_seconds / k
            for index in range(k):
                is_first = index == 0
                framing = framings[index % len(framings)]
                result.append(
                    shot.model_copy(
                        update={
                            "shot_id": shot.shot_id if is_first else f"{shot.shot_id}-{chr(97 + index - 1)}",
                            "start_seconds": round(shot.start_seconds + index * per, 3),
                            "duration_seconds": round(per, 3),
                            "motion": shot.motion if is_first else motions[(index + stable_hash(shot.shot_id)) % len(motions)],  # type: ignore[arg-type]
                            "visual_prompt": shot.visual_prompt if is_first else f"{framing}: {shot.visual_prompt}",
                            "on_screen_text": shot.on_screen_text if is_first else "",
                        }
                    )
                )
        _logger.debug("long-form beats subdivided", extra={"beats": len(shots), "shots": len(result), "per_beat": k})
        return result

    def _durations(self, script: Script, shot_count: int, narration: Narration | None) -> list[float]:
        """Per-shot durations fallback chain: beat estimates, then even split.

        The narration-driven path is handled in :meth:`_normalise`; this method
        only runs when narration timings are unavailable.
        """
        if shot_count <= len(script.beats):
            return [max(1.2, script.beats[i].approx_seconds) for i in range(shot_count)]
        even = max(1.5, script.target_duration_seconds / shot_count)
        return [even] * shot_count


def _proportional_layout(durations: list[float]) -> tuple[list[float], list[float]]:
    total = sum(durations) or 1.0
    scale = 1.0
    starts: list[float] = []
    cursor = 0.0
    for duration in durations:
        starts.append(round(cursor * scale, 3))
        cursor += duration
    return starts, [round(duration * scale, 3) for duration in durations]


def build_storyboard_builder(config: Config, llm: LLMProvider | None = None) -> StoryboardBuilder:
    provider = llm or get_typed(Capability.LLM, config.providers.llm, LLMProvider)
    return StoryboardBuilder(provider, config)


def storyboard_slug(storyboard: Storyboard) -> str:
    return slugify(storyboard.topic)


__all__ = ["StoryboardBuilder", "build_storyboard_builder"]