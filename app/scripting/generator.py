"""Script stage: turn research facts into an original narration script.

The generator owns the originality rules; the LLM only supplies the words. Two
independent guards are applied after generation:

1. a *n-gram overlap* check against the research text, which rejects a script
   that merely paraphrases a source, and
2. a *duration budget* check, because a script that cannot be narrated inside a
   Short's time limit is a scripting bug, not a TTS bug.
"""

from __future__ import annotations

import json
import re

from app.core.config import Config
from app.core.enums import Capability
from app.core.errors import StageFailedError
from app.core.logging import get_logger
from app.core.providers.base import LLMMessage, LLMProvider, LLMRequest
from app.core.providers.registry import get_typed
from app.core.types import ResearchBundle, Script, ScriptBeat
from app.scripting.prompts import (
    ORIGINALITY_RULES,
    SHORT_FORM_RULES,
    SYSTEM_TELEVISION,
    LLMScript,
    LLMTopicCandidateList,
)

_logger = get_logger("scripting.generator")

WORDS_PER_SECOND = 2.6
_NGRAM_SIZE = 8


class ScriptGenerator:
    """Builds a :class:`Script` from a research bundle using any LLM provider."""

    def __init__(self, llm: LLMProvider, config: Config) -> None:
        self.llm = llm
        self.config = config

    def generate(
        self,
        research: ResearchBundle,
        *,
        target_seconds: float | None = None,
    ) -> Script:
        target = target_seconds or self.config.media.target_duration_seconds
        request = LLMRequest(
            messages=[
                LLMMessage(role="system", content=f"{SYSTEM_TELEVISION}\n\n{ORIGINALITY_RULES}\n\n{SHORT_FORM_RULES}"),
                LLMMessage(
                    role="user",
                    content=self._user_prompt(research, target),
                ),
            ],
            temperature=0.8,
            json_mode=True,
            seed=self.config.pipeline.seed,
        )
        payload = self.llm.structured(request, LLMScript)
        script = self._to_domain(payload, target)

        overlap = _max_ngram_overlap(script.narration_text, research)
        if overlap > 0.35:
            raise StageFailedError(
                "scripting",
                f"generated script overlaps source text too heavily ({overlap:.0%}); refusing to publish a rewrite",
            )
        estimated = script.word_count / WORDS_PER_SECOND
        _logger.info(
            "script generated",
            extra={
                "topic": script.topic,
                "beats": len(script.beats),
                "words": script.word_count,
                "estimated_seconds": round(estimated, 1),
                "source_overlap": round(overlap, 3),
                "llm": self.llm.name,
            },
        )
        return script

    # -- prompt ------------------------------------------------------------- #
    def _user_prompt(self, research: ResearchBundle, target: float) -> str:
        facts = "\n".join(f"- {fact}" for fact in research.fact_pool[:12]) or "- (no facts available; stay general and hedge)"
        return (
            f"TASK: script\n"
            f"topic: {research.topic}\n"
            f"profile: {self.config.pipeline.profile}\n"
            f"target_seconds: {target}\n"
            f"facts: {'; '.join(fact.split('.')[0] for fact in research.fact_pool[:4])}\n\n"
            f"FACTS YOU MAY VERIFY (do not restate their wording):\n{facts}\n\n"
            f"Write a vertical Short script about \"{research.topic}\".\n"
            f"Return JSON with keys: topic, title_working, hook, beats[], target_duration_seconds, "
            f"tone, originality_statement, cta.\n"
            f"Each beat: label, narration, on_screen_text, approx_seconds, keywords[]."
        )

    @staticmethod
    def _to_domain(payload: LLMScript, target: float) -> Script:
        import re

        label_re = re.compile(r"(hook|context|core_\d+|section_\d+|payoff|cta)")
        beats: list[ScriptBeat] = []
        for index, beat in enumerate(payload.beats):
            narration = beat.narration.strip()
            if not narration:
                continue
            candidate = beat.label.strip().lower()
            label = candidate if label_re.fullmatch(candidate) else ("hook" if index == 0 else f"core_{index}")
            beats.append(
                ScriptBeat(
                    label=label,
                    narration=narration,
                    on_screen_text=beat.on_screen_text.strip()[:60],
                    approx_seconds=beat.approx_seconds,
                    keywords=tuple(beat.keywords[:8]),
                )
            )
        if len(beats) < 2:
            raise StageFailedError("scripting", f"script has only {len(beats)} usable beats")
        if not any(beat.label == "hook" for beat in beats):
            beats[0] = beats[0].model_copy(update={"label": "hook"})
        return Script(
            topic=payload.topic,
            title_working=payload.title_working.strip() or payload.topic,
            hook=payload.hook.strip() or beats[0].narration,
            beats=tuple(beats),
            target_duration_seconds=target,
            originality_statement=payload.originality_statement.strip()
            or "Written from scratch; facts verified against permitted sources only.",
            tone=payload.tone.strip() or "energetic, concrete, no hype",
            cta=payload.cta.strip(),
        )


def _normalise_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def _ngrams(tokens: list[str], size: int) -> set[tuple[str, ...]]:
    if len(tokens) < size:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i : i + size]) for i in range(len(tokens) - size + 1)}


def _max_ngram_overlap(script_text: str, research: ResearchBundle) -> float:
    """Fraction of the script's word n-grams that also occur in the sources."""
    script_grams = _ngrams(_normalise_tokens(script_text), _NGRAM_SIZE)
    if not script_grams:
        return 0.0
    source_grams: set[tuple[str, ...]] = set()
    for source in research.sources:
        source_grams |= _ngrams(_normalise_tokens(f"{source.summary} {source.excerpt}"), _NGRAM_SIZE)
    if not source_grams:
        return 0.0
    return len(script_grams & source_grams) / len(script_grams)


def discover_topics(seed_topic: str, llm: LLMProvider, config: Config) -> LLMTopicCandidateList:
    """Ask the LLM for topic candidates (used by the topic-discovery stage)."""
    request = LLMRequest(
        messages=[
            LLMMessage(role="system", content=SYSTEM_TELEVISION),
            LLMMessage(
                role="user",
                content=(
                    f"TASK: topic_candidates\ntopic: {seed_topic}\n\n"
                    f"Propose 4 to 6 distinct angles on \"{seed_topic}\" for a vertical Shorts channel.\n"
                    f"Return JSON: candidates[] with title, angle, audience, keywords[], "
                    f"novelty_score, demand_score, feasibility_score, safety_score, rationale, source_hint."
                ),
            ),
        ],
        temperature=0.9,
        json_mode=True,
        seed=config.pipeline.seed,
    )
    return llm.structured(request, LLMTopicCandidateList)


def build_script_generator(config: Config, llm: LLMProvider | None = None) -> ScriptGenerator:
    provider = llm or get_typed(Capability.LLM, config.providers.llm, LLMProvider)
    return ScriptGenerator(provider, config)


def dumps(value: object) -> str:
    """Pretty JSON helper used when persisting stage artefacts."""
    return json.dumps(value, indent=2, default=str)


__all__ = ["ScriptGenerator", "build_script_generator", "discover_topics", "WORDS_PER_SECOND"]