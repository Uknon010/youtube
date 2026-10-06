"""Deterministic mock LLM.

The mock is not a language model; it is a *task router*. Each prompt carries a
``task`` marker in its system message, the mock recognises the marker and returns
a schema-valid payload built from the prompt itself. That means:

* the full pipeline runs offline for zero cost,
* stage outputs are stable and assertable in tests,
* swapping in a real LLM changes nothing but the provider name.

Returning valid structured JSON (rather than prose) is deliberate: it exercises
the same parsing and validation path a hosted model would go through.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence

from app.core.enums import Capability
from app.core.errors import ProviderError
from app.core.ids import stable_hash
from app.core.providers.base import LLMMessage, LLMProvider, LLMRequest, LLMResponse
from app.core.providers.registry import register

_TASK_RE = re.compile(r"TASK:\s*([a-z_]+)")
_TOPIC_RE = re.compile(r"(?im)^topic:\s*(.+)$")
_FACT_RE = re.compile(r"(?im)^facts?:\s*(.+)$")


def _task_of(request: LLMRequest) -> str:
    for message in reversed(request.messages):
        match = _TASK_RE.search(message.content)
        if match:
            return match.group(1)
    return "generic"


def _topic_of(request: LLMRequest) -> str:
    for message in reversed(request.messages):
        match = _TOPIC_RE.search(message.content)
        if match:
            return match.group(1).strip()
    return "an emerging technology"


def _facts_of(request: LLMRequest) -> tuple[str, ...]:
    for message in reversed(request.messages):
        match = _FACT_RE.search(message.content)
        if match:
            parts = [part.strip() for part in match.group(1).split(";") if part.strip()]
            if parts:
                return tuple(parts)
    return ()


@register(Capability.LLM, "mock", description="Offline deterministic LLM (task-routed)")
class MockLLMProvider(LLMProvider):
    """Returns schema-shaped JSON for known tasks, plain text otherwise."""

    name = "mock"

    def __init__(self, *, latency_seconds: float = 0.0) -> None:
        self.latency_seconds = latency_seconds

    def complete(self, request: LLMRequest) -> LLMResponse:
        task = _task_of(request)
        topic = _topic_of(request)
        facts = _facts_of(request)
        if request.json_mode:
            payload = self._structured_payload(task, topic, facts, request)
            text = json.dumps(payload, indent=2)
        else:
            text = self._prose(task, topic, facts)
        if self.latency_seconds:
            import time

            time.sleep(self.latency_seconds)
        return LLMResponse(
            text=text,
            model="mock-llm-v1",
            provider=self.name,
            input_tokens=len(request.prompt_text.split()),
            output_tokens=len(text.split()),
        )

    def structured(self, request: LLMRequest, schema: type) -> object:
        """Bypass the JSON parsing step: the mock already knows the schema."""
        task = _task_of(request)
        payload = self._structured_payload(task, _topic_of(request), _facts_of(request), request)
        return schema.model_validate(payload)

    def list_models(self) -> Sequence[str]:
        return ("mock-llm-v1",)

    # -- task handlers ------------------------------------------------------ #
    def _structured_payload(
        self, task: str, topic: str, facts: tuple[str, ...], request: LLMRequest
    ) -> dict[str, object]:
        if task == "topic_candidates":
            return _topic_candidates(topic)
        if task == "script":
            return _script(topic, facts, _target_seconds(request))
        if task == "storyboard":
            beats = _last_script_beats(request)
            return _storyboard(topic, beats)
        if task == "metadata":
            title = _title_from_request(request) or topic
            return _metadata(title, topic)
        if task == "thumbnail_copy":
            return _thumbnail_copy(topic)
        raise ProviderError(self.name, f"mock llm has no structured handler for task '{task}'")

    def _prose(self, task: str, topic: str, facts: tuple[str, ...]) -> str:
        if task == "topic_candidates":
            return json.dumps(_topic_candidates(topic), indent=2)
        if task == "script":
            return json.dumps(_script(topic, facts, 45.0), indent=2)
        if task == "storyboard":
            return json.dumps(_storyboard(topic, ()), indent=2)
        if task == "metadata":
            return json.dumps(_metadata(topic, topic), indent=2)
        if task == "thumbnail_copy":
            return json.dumps(_thumbnail_copy(topic), indent=2)
        return f"Mock summary of {topic}: {facts[0] if facts else 'no facts supplied'}."


# --------------------------------------------------------------------------- #
# Payload builders (shared with the real prompts so shapes cannot drift)
# --------------------------------------------------------------------------- #
_HOOK_TEMPLATES: tuple[str, ...] = (
    "Nobody talks about how {topic} actually works under the hood.",
    "{topic} looks like magic until you see the three steps behind it.",
    "Here's the {topic} mistake that costs teams the most time.",
    "In {timer} minutes you'll understand {topic} better than most tutorials do.",
)


def _topic_candidates(topic: str) -> dict[str, object]:
    framings: tuple[tuple[str, str, float, float, float], ...] = (
        (
            "mechanism",
            f"Explain the actual mechanism behind {topic}, step by step",
            0.82,
            0.61,
            0.88,
        ),
        (
            "myth-busting",
            f"Three claims about {topic} that do not survive contact with practice",
            0.88,
            0.72,
            0.74,
        ),
        (
            "build-it",
            f"Build a minimal working {topic} setup from scratch, no paid tools",
            0.74,
            0.79,
            0.81,
        ),
        (
            "comparison",
            f"Compare the open and hosted ways to do {topic} in 2026",
            0.66,
            0.68,
            0.77,
        ),
        (
            "cost",
            f"What {topic} really costs to run for one month",
            0.71,
            0.58,
            0.83,
        ),
    )
    candidates = [
        {
            "title": f"{topic}: {angle.replace(chr(95), chr(32)).capitalize()}",
            "angle": angle_text,
            "audience": "self-taught builders and tech-curious beginners",
            "keywords": _keywords(topic),
            "novelty_score": novelty,
            "demand_score": demand,
            "feasibility_score": feasibility,
            "safety_score": 1.0,
            "rationale": f"Original framing derived from permitted research about {topic}.",
            "source_hint": "research_bundle",
        }
        for angle, angle_text, novelty, demand, feasibility in framings
    ]
    return {"candidates": candidates}


def _keywords(topic: str) -> list[str]:
    words = [word for word in topic.lower().split() if len(word) > 2]
    return tuple(dict.fromkeys([*words, "explained", "beginner", "2026"]))


def _script(topic: str, facts: tuple[str, ...], target_seconds: float) -> dict[str, object]:
    """Original narration, written by the mock itself.

    Facts are used only as *anchors* (what the beat is about), never pasted
    into narration: the pipeline's n-gram overlap guard exists to reject
    exactly that, so the mock must model compliant behaviour.
    """
    timer = max(10, int(target_seconds))
    hook = _HOOK_TEMPLATES[stable_hash(topic) % len(_HOOK_TEMPLATES)].format(
        topic=topic, timer=timer
    )
    short_topic = " ".join(topic.split()[:4]) or topic
    beats: list[dict[str, object]] = [
        {
            "label": "hook",
            "narration": hook,
            "on_screen_text": "Wait, what?",
            "approx_seconds": 3.0,
            "keywords": list(_keywords(topic)),
        },
        {
            "label": "context",
            "narration": (
                f"Quick context first. Most explanations of {short_topic} drown you in "
                "details before the one decision that actually matters."
            ),
            "on_screen_text": "Context",
            "approx_seconds": 6.0,
            "keywords": ["context"],
        },
        {
            "label": "core_1",
            "narration": (
                f"Step one: strip {short_topic} down to the mechanism. Once you see the "
                "moving parts, the jargon stops mattering."
            ),
            "on_screen_text": "Step 1",
            "approx_seconds": 7.0,
            "keywords": ["mechanism"],
        },
        {
            "label": "core_2",
            "narration": (
                "Step two: run the cheapest version that could possibly work. A small "
                "local setup teaches you more in a weekend than a month of comparisons."
            ),
            "on_screen_text": "Step 2",
            "approx_seconds": 7.0,
            "keywords": ["cheap", "local"],
        },
        {
            "label": "payoff",
            "narration": (
                f"That is the whole trick behind {short_topic}: one clear decision, then "
                "everything downstream gets easier."
            ),
            "on_screen_text": "The takeaway",
            "approx_seconds": 5.0,
            "keywords": ["takeaway"],
        },
        {
            "label": "cta",
            "narration": "If this clicked, tell me in the comments - it changes what I break down next.",
            "on_screen_text": "Comment below",
            "approx_seconds": 4.0,
            "keywords": ["cta"],
        },
    ]
    return {
        "topic": topic,
        "title_working": f"{topic}: the part nobody explains",
        "hook": hook,
        "beats": beats,
        "target_duration_seconds": target_seconds,
        "tone": "energetic, concrete, no hype",
        "originality_statement": (
            "Written from scratch by this pipeline. Research facts were used to check "
            "claims only; no source wording appears in the narration."
        ),
        "cta": "Ask a question in the comments.",
    }


def _storyboard(topic: str, beats: tuple[str, ...]) -> dict[str, object]:
    labels = beats or ("hook", "context", "core_1", "core_2", "payoff", "cta")
    shots = [
        {
            "shot_id": f"shot-{index + 1:02d}",
            "beat_label": label,
            "start_seconds": round(index * 4.0, 2),
            "duration_seconds": 4.0,
            "visual_prompt": (
                f"{topic}, {label} beat, single clear subject, bold flat vector illustration, "
                "high contrast, vertical composition, generous negative space for captions"
            ),
            "negative_prompt": "text artifacts, watermark, logo, deformed hands, blurry, cluttered",
            "on_screen_text": label.replace("_", " ").title(),
            "visual_style": "bold flat vector, high contrast, vertical",
            "motion": ["zoom_in", "pan", "zoom_in", "zoom_out", "pan", "zoom_in"][index % 6],
            "use_generated_video": index in (0, 4),
            "sfx_cue": "soft whoosh" if index % 2 == 0 else "",
            "caption": label.replace("_", " ").title(),
        }
        for index, label in enumerate(labels)
    ]
    return {
        "topic": topic,
        "shots": shots,
        "width": 1080,
        "height": 1920,
        "fps": 30,
        "global_style": "bold flat vector, high contrast, vertical",
        "palette": ["#0F172A", "#38BDF8", "#F472B6"],
    }


def _metadata(title: str, topic: str) -> dict[str, object]:
    clean_title = (title or topic)[:96]
    tags = tuple(dict.fromkeys(("shorts", "explained", "technology", *_keywords(topic))))[:15]
    description = (
        f"{clean_title}\n\n"
        "Original short-form explainer produced by an automated research-and-render pipeline.\n\n"
        "Sources:\n- Permitted/public reference material only (see project notes).\n\n"
        "#shorts #explained #technology"
    )
    return {
        "title": clean_title,
        "description": description,
        "tags": list(tags),
        "hashtags": ["shorts", "explained", "technology"],
        "category_id": "27",
        "privacy": "private",
        "made_for_kids": False,
    }


def _thumbnail_copy(topic: str) -> dict[str, object]:
    headline = " ".join(topic.split()[:4]).upper()[:34]
    return {"headline": headline or "EXPLAINED", "subhead": "in 45 seconds", "palette": ["#0F172A", "#38BDF8", "#F8FAFC"]}


def _target_seconds(request: LLMRequest) -> float:
    match = re.search(r"(?im)^target_seconds:\s*([\d.]+)$", request.prompt_text)
    return float(match.group(1)) if match else 45.0


def _last_script_beats(request: LLMRequest) -> tuple[str, ...]:
    match = re.search(r"(?im)^beats:\s*(.+)$", request.prompt_text)
    if not match:
        return ()
    return tuple(part.strip() for part in match.group(1).split(">") if part.strip())


def _title_from_request(request: LLMRequest) -> str:
    match = re.search(r"(?im)^title:\s*(.+)$", request.prompt_text)
    return match.group(1).strip() if match else ""


__all__ = ["MockLLMProvider", "LLMMessage"]