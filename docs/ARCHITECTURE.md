# Architecture decision record - Phase 1

This document records the decisions that shape the system and *why* each was
made, so future phases change them deliberately rather than by accident.

---

## 1. Provider interfaces are the modularity seam

**Decision.** Every external dependency - LLM, research, TTS, image, video
generation, editing, music, storage, publishing, analytics - is accessed only
through a narrow ABC in `app/core/providers/base.py`, with request/response
dataclasses as the contract. Concrete backends register themselves and are
resolved by config string.

**Why.** The roadmap requires swapping the video model (LTX / Hunyuan / Wan /
hosted APIs) and the compute backend (Lightning / Kaggle / Colab / others)
without redesign. Interfaces also make every stage unit-testable with mocks and
let Phase 1 run entirely offline.

**Consequences.**
- Adding a model = one new class + one `@register` line.
- Provider selection is config, reviewable in git.
- Requests/responses are frozen dataclasses, so they can be logged, serialised
  and diffed without importing the backend.
- The registry memoises instances; tests can clear it.

**Rejected alternatives.** Hard-coding a "best" model (fails the requirement);
a plugin package system with entry points (unnecessary complexity for now);
generic `**kwargs` provider calls (loses the contract, hides breakage).

---

## 2. The pipeline is a linear stage graph with persistent per-stage state

**Decision.** `Stage` is a StrEnum whose declaration order *is* the execution
order. The orchestrator walks it, skipping stages that are already COMPLETED
(replayed from the job store), SKIPPED (disabled in config), or beyond
`stop_after`.

**Why.** Every requirement - resumability, auditability, quality gating - needs
stage outputs persisted at the moment they succeed. A linear graph with
persisted outputs gives resume for free and needs no workflow engine.

**Consequences.**
- A failed job restarts at the first non-completed stage (`main.py resume`).
- Stage payloads are stored as JSON; on replay they are *revalidated* through
  `PipelineContext.model_validate`, so types are rebuilt, never trusted.
- New stages are added by extending the enum and adding one handler.

**Rejected.** Celery/Airflow (infrastructure for a single-machine pipeline);
DAG libraries (the graph is genuinely linear); in-memory state (loses resume).

---

## 3. Narration is the timing authority (VOICE before STORYBOARD)

**Decision.** Voice synthesis runs *before* storyboarding. Shot boundaries are
cut from the *measured* beat offsets of the narration audio, not from
estimates.

**Why.** During development the naive order (storyboard -> voice) produced a
25s picture track for a 36s narration; `-shortest` then cut the voice
mid-sentence. Timing picture to measured audio is the only design that stays in
sync by construction, whichever TTS provider is active.

**Consequences.** `StoryboardBuilder.build(script, narration)` recomputes shot
starts/durations from `narration.beat_offsets`; caption cues come from
word-level timestamps of the same audio. Cutting picture anywhere else is a bug.

---

## 4. SQLite for jobs and analytics

**Decision.** Job state and analytics snapshots live in SQLite files under
`jobs/` with WAL journaling.

**Why.** Zero ops, zero cost, queryable, transactional, and portable to Postgres
later by swapping the `JobStore`/`AnalyticsStore` internals.

**Consequences.** Single-writer pipelines work today; concurrent multi-process
rendering would need a real queue later. Payloads are stored as JSON strings,
which is version-tolerant.

---

## 5. The mock providers are contract tests, not toys

**Decision.** Mocks produce *real artifacts with the right shape*: a real WAV
with correct duration and word timings, real PNGs at exact 9:16 dimensions, a
real MP4 via ffmpeg Ken Burns, a real music bed with a licence record.

**Why.** A mock that returns `{"ok": true}` tests nothing. Mocks that exercise
the actual media paths mean the ffmpeg editor, caption timing, muxing and
quality gates are all validated in Phase 1, before any paid or heavy component
exists.

**Consequences.** The e2e suite proves the whole machine; swapping mocks for
real backends changes no pipeline code.

---

## 6. Content licensing is enforced in code, not by convention

**Decision.**
- Research sources carry a licence; non-permissive ones are dropped before the
  scripting stage, and only facts (short extracted sentences) are used.
- A generated script is checked against the sources with an 8-gram overlap
  guard; >35% overlap fails the stage ("refusing to publish a rewrite").
- Music/SFX must present auditable licence evidence (`mock` = generated in
  process; `library` requires a `licenses.json` manifest row). `UNKNOWN` never
  reaches the timeline and the quality gate double-checks it.

**Why.** "Use source material for topic discovery/research; final videos must be
substantially original" is a *policy*, and policies that are not executable are
eventually violated. The pipeline records provenance (sha256 + licence + source
URL) in a manifest for every produced asset.

**Consequences.** No copyrighted footage is ever a source; visuals are
generated. Attribution for CC BY-SA facts is carried into the video description
by the metadata stage.

---

## 7. Secrets: environment only, never in code, redacted in logs

**Decision.** All credentials come from the environment (optionally via
`.env`, which is git-ignored). The config loader redacts anything that *looks*
like a credential from `public_dict()`/logs. Real providers fail fast with an
actionable message when their key is missing rather than silently degrading.

**Why.** Hard-coded keys are the classic leak; silent degradation hides missing
credentials until the worst moment.

**Consequences.** `ProviderDisabledError` messages name the exact variable to
set. Publishing additionally requires *two* opt-ins: the provider name **and**
`YAF_PIPELINE_ENABLE_PUBLISHING=true`, with `dry_run` defaulting to true.

---

## 8. Editing is several small ffmpeg passes, not one filtergraph

**Decision.** Each timeline item renders to a normalised intermediate segment
(same fps/size/codec), then concat demuxer, then a separate audio-mix pass
(loudnorm on narration, static gain on music, `amix`), then mux.

**Why.** Small passes are individually retryable and debuggable; a failed render
resumes at the failing segment; the same code covers stills (zoompan Ken Burns)
and clips (scale/pad/tpad/trim). A single mega-filtergraph is opaque and
brittle.

**Consequences.** Slightly more re-encoding; irrelevant at Shorts length and
traded for debuggability. Crossfade is currently fade-to-black per segment;
true `xfade` chaining is a Phase 2 refinement.

---

## 9. Quality is a scored, declarative check suite

**Decision.** Checks declare name/severity/condition/suggestion; the runner
aggregates into a weighted 0..1 score. Blockers + score threshold => gate.
`fail_on_blocker` decides whether a failed gate fails the job (resumable) or
just records the report.

**Why.** Checks measure the artifact, not the pipeline - a file that exists but
is unusable must fail here, never silently upload.

---

## 10. Narration: Piper is real and local, weights are opt-in

**Decision.** The TTS capability has a fully working local neural backend
(Piper: MIT-licensed, CPU-only, offline after one voice fetch). Voice weights
(~60MB) are never downloaded automatically: the provider refuses to run until
`YAF_PIPER_MODEL_PATH` points at a file on disk, or the user explicitly sets
`YAF_PIPER_AUTO_DOWNLOAD=true`.

**Why.** "Do not download large model weights" is honoured in spirit and
letter: a 60MB TTS voice is not a multi-GB video model, but the decision to
fetch anything belongs to the operator. Meanwhile the pipeline gains *real*
narration quality today, and everything downstream (captions, shot timing,
duration) automatically follows the measured neural audio.

**Consequences.** Voice/speed/pitch are config (`YAF_TTS_VOICE_ID`,
`YAF_TTS_SPEED`, `YAF_TTS_PITCH`), so switching voices never touches code.
Tests skip themselves when the voice is absent, keeping CI hermetic.

---

## 11. Autonomy: discover -> select -> produce, with guard rails

**Decision.** `main.py auto` scans free feeds, ranks candidates
(recency-weighted frequency + channel analytics priors), applies a novelty
filter, and runs the pipeline for the top N. Two safety rails: (1) a topic is
"already covered" when its words are contained in, or Jaccard-similar to, any
recent job's seed topic; (2) when feeds are unreachable, a built-in evergreen
seed list is used instead - and every selected topic records its provenance
("trends" vs "evergreen").

**Why.** Autonomy without a novelty filter produces a channel that loops on one
subject; autonomy without a fallback is useless offline. Containment (not just
Jaccard) matters because trend scans yield short *phrases* while job seeds are
full *sentences* - a phrase inside a covered sentence is covered.

**Consequences.** One failed topic never stops the batch (recorded, logged,
skipped). Evergreen topics are also novelty-filtered, so a channel never
repeats itself even in fallback mode.

---

## 12. Quality gate measures the artifact, including dead air

**Decision.** In addition to format checks, the gate measures the final render
with ffmpeg: integrated loudness (ebur128) and silent-audio ratio
(silencedetect), both reported as checks with `warning` severity against
config thresholds.

**Why.** A rendered MP4 that exists but is quiet or half-dead-air is a real
failure mode no file-size check catches. Warning severity (not blocker) because
dead air can be a deliberate stylistic choice; it must inform, not discard.

---

## 13. Shorts and long-form are profiles, not pipelines

**Decision.** One stage graph renders both formats. A `profile` config value
(`short` | `long`, via `YAF_PIPELINE_PROFILE` or `--profile`) selects
per-profile *defaults* - resolution, duration budget, script structure,
metadata shape - while every stage stays shared. The long profile adds
`section_N` beats to the script model and YouTube chapter timestamps to the
description; the Storyboard model accepts portrait or landscape with an exact
9:16/16:9 ratio check; the quality gate validates against the *active*
profile's canvas and duration range.

**Why.** Two pipelines double every bug surface and drift apart silently. A
profile is data: swapping formats is a config change, and the mock LLM routes
long-form scripts on the profile (not a duration guess), so a 2-minute test
render exercises the true long-form shape without an 8-minute CPU render.

**Consequences.** `config/settings.yaml` no longer pins resolution/duration -
the profile owns defaults and yaml/env remain pure overrides. Duration is
still narration-authoritative: long-form beat words are sized so measured
audio fills the chapter budget.

Long-form density is profile-driven: each beat subdivides into contiguous
sub-shots (``pipeline.long_form_shots_per_beat``, default 2) whose windows
sum exactly to the beat's measured narration time, so B-roll-style cuts
happen *within* the voice's beat and never drift from it. A full 8-minute
long-form render is proven on CPU: 441s of 1920x1080 H.264/AAC in ~7 minutes
wall time on a 4-core Studio with no GPU - comfortably inside a zero-budget
Studio session.

---

## 14. The feedback loop starts offline, not at publish time

**Decision.** Every completed job records a `job_outcomes` row (quality score,
duration, profile, pass/fail) keyed by *seed topic*. Selection blends these
proxy priors with real analytics at 2:1 (real dominates), so topic ranking
already improves with production history. Real YouTube snapshots slot into the
same store and take over the blend without code changes.

**Why.** A feedback loop that waits for publishing is a loop that never
bootstraps. Quality score is the only measurable retention proxy available
pre-publish, and it is honest about being a proxy: Laplace-smoothed, damped,
and never allowed to outweigh real analytics. The key is the *seed topic*
(what selection iterates on), not the derivative selection title, so prior keys
always match what future selection compares against.

**Consequences.** `main.py analytics` surfaces the whole loop state. Outcome
recording is best-effort: a locked analytics DB can never fail a render.

---

## 15. The audio chain runs one filter per pass, gated by length agreement

**Decision.** Loudness normalisation materialises a normalised narration track
in its own ffmpeg pass before mixing with music, and a hard blocker
(`video_narration_length_match`, tolerance 0.75s) compares final video length
against measured narration length.

**Why.** Dynamic-mode `loudnorm` buffers ~3s of lookahead and flushes at EOF;
chained directly into `amix duration=first` the flush is dropped, which cut the
final ~3 seconds of narration from *every* mixed render. The defect was found
by real end-to-end validation (video 42.8s vs narration 45.77s) after 33
existing checks had passed for weeks - "duration in range" is far too loose to
notice a few lost seconds. The gate would also have caught the earlier concat
ghost-tail bug; both are now regression-tested against real ffmpeg.

**Consequences.** The normalised track doubles as an audit artifact, and the
gate makes any future timing regression a blocker rather than a silent trim.

---

## 16. Google integrations: real API where one exists, honesty where it doesn't

**Decision.** Gemini connects through its official Developer REST API as an
`LLMProvider` (no SDK dependency, key from the environment, model availability
verified via the models endpoint, never a quota claim). Flow and Whisk have no
supported public API, so visual assets arrive through a **manual ingest
workflow** with licence evidence - not a fake "integration". Colab is a
**temporary worker**, integrated as a checksummed job-bundle handoff that
reuses the JobStore rather than adding a queue or database.

**Why.** "Do not assume Pro subscription = API access" held up against the
live documentation: Flow is invite/waitlist with a project-scoped backend,
Whisk is a Labs UI experiment. The mission's fallback (manual ingestion with
validation, metadata and job registration) is the only honest option, and it
carries the same licence gates as the rest of the pipeline. The worker
handoff honours Colab's reality - no inbound endpoint, ephemeral runtime - by
being pull-based and stateless.

**Consequences.** All three additions are behind existing seams: capability
registry (`llm: gemini`, `image: ingested`, `video: ingested`) and existing CLI
surface (`ingest`, `worker-export`, `worker-import`). Nothing required a new
framework, and mock mode remains the default everywhere.

---

## 17. What is deliberately unfinished

The diffusion backends (LTX, Hunyuan, Wan, hosted API), ElevenLabs hosted TTS,
YouTube upload and YouTube Analytics are registered but raise
`NotImplementedYetError`/`ProviderDisabledError` with precise instructions.
This is the honest state: the wiring is proven by tests, no multi-GB weights
are downloaded, no GPU is touched, and nothing is published. Piper narration,
live feed discovery and the autonomous batch runner are the exceptions - they
are real, free and fully operational today.
