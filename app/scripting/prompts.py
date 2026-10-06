"""Script stage: prompt construction and schema definitions.

Prompts live in their own module for three reasons:

1. Prompt wording is the main lever on output quality, so it must be reviewable
   and diffable in isolation.
2. ``TASK: <name>`` markers let the mock LLM route to the right handler, which
   keeps the offline pipeline honest.
3. Provider swapping (OpenAI/Anthropic/Gemini/local) must not touch prompts.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

ORIGINALITY_RULES = """\
ORIGINALITY CONTRACT (non-negotiable):
- Write every sentence yourself. Do not copy, quote, or lightly paraphrase source text.
- Use research only to check facts, numbers, and dates. Invent your own framing, analogies and examples.
- Never reproduce source footage, images, or audio. Visuals must be generated or original.
- Do not imitate a living creator's voice, branding, or recurring format.
- If a fact cannot be verified from the supplied material, do not state it.
"""

SHORT_FORM_RULES = """\
FORMAT RULES for a vertical short:
- Total spoken length must fit the target duration at ~2.6 words per second.
- Beat labels must be exactly one of: hook, context, core_1, core_2, core_3, payoff, cta.
- The hook must land a concrete claim in the first sentence. No greetings, no intros.
- on_screen_text is at most 5 words and must not repeat the narration verbatim.
- End with one specific question or instruction, not "like and subscribe".
"""


class LLMTopicCandidate(BaseModel):
    """LLM-facing candidate shape (looser than the domain model)."""

    model_config = ConfigDict(extra="ignore")

    title: str
    angle: str = ""
    audience: str = ""
    keywords: list[str] = Field(default_factory=list)
    novelty_score: float = Field(default=0.5, ge=0.0, le=1.0)
    demand_score: float = Field(default=0.5, ge=0.0, le=1.0)
    feasibility_score: float = Field(default=0.5, ge=0.0, le=1.0)
    safety_score: float = Field(default=1.0, ge=0.0, le=1.0)
    rationale: str = ""
    source_hint: str = ""


class LLMTopicCandidateList(BaseModel):
    model_config = ConfigDict(extra="ignore")

    candidates: list[LLMTopicCandidate] = Field(default_factory=list)


class LLMScriptBeat(BaseModel):
    model_config = ConfigDict(extra="ignore")

    label: str = "core_1"
    narration: str
    on_screen_text: str = ""
    approx_seconds: float = Field(default=4.0, gt=0)
    keywords: list[str] = Field(default_factory=list)


class LLMScript(BaseModel):
    model_config = ConfigDict(extra="ignore")

    topic: str
    title_working: str
    hook: str
    beats: list[LLMScriptBeat] = Field(default_factory=list)
    target_duration_seconds: float = Field(default=45.0, gt=0)
    tone: str = ""
    originality_statement: str = ""
    cta: str = ""


class LLMShot(BaseModel):
    model_config = ConfigDict(extra="ignore")

    shot_id: str
    beat_label: str = "core_1"
    start_seconds: float = Field(default=0.0, ge=0)
    duration_seconds: float = Field(default=4.0, gt=0)
    visual_prompt: str
    negative_prompt: str = ""
    on_screen_text: str = ""
    visual_style: str = ""
    motion: str = "zoom_in"
    use_generated_video: bool = False
    sfx_cue: str = ""
    caption: str = ""


class LLMStoryboard(BaseModel):
    model_config = ConfigDict(extra="ignore")

    topic: str
    shots: list[LLMShot] = Field(default_factory=list)
    width: int = 1080
    height: int = 1920
    fps: int = 30
    global_style: str = ""
    palette: list[str] = Field(default_factory=list)


class LLMMetadata(BaseModel):
    model_config = ConfigDict(extra="ignore")

    title: str
    description: str
    tags: list[str] = Field(default_factory=list)
    hashtags: list[str] = Field(default_factory=list)
    category_id: str = "27"
    privacy: str = "private"
    made_for_kids: bool = False


class LLMThumbnailCopy(BaseModel):
    model_config = ConfigDict(extra="ignore")

    headline: str
    subhead: str = ""
    palette: list[str] = Field(default_factory=list)


SYSTEM_TELEVISION = """\
You are a senior short-form video editor and scriptwriter for a vertical YouTube Shorts channel.
You write original, concrete, curiosity-driven narration. You never pad with filler words.
You always return strict JSON matching the requested schema. No prose, no markdown fences.
"""