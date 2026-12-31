# youtube-ai-factory

An autonomous, modular pipeline that researches a topic, writes an original
script, and produces a ready-to-publish 9:16 YouTube Short - with **zero budget,
no GPU, no model weights, and no paid APIs** in Phase 1.

```
topic discovery -> research -> script -> narration -> storyboard -> visuals
      -> [video generation] -> captions -> music -> thumbnail -> metadata
      -> editing -> quality gate -> [publish] -> [analytics] -> feedback loop
```

The two decisions that shape everything: **the video-generation backend and the
compute backend are pluggable providers**, selected by config, never hard-coded.
LTX, Hunyuan, Wan, or a hosted API can be swapped in later without touching
pipeline code.

---

## Quick start

```bash
pip install -r requirements.txt      # lightweight, CPU-only deps
cp .env.example .env                 # optional: every value has a safe default

python main.py mock-pipeline                     # offline end-to-end demo (Short)
python main.py mock-pipeline --profile long      # same demo in 16:9 long-form shape
python main.py run --topic "why local-first AI pipelines win"
python main.py run --topic "..." --profile long  # full-length video job
python main.py auto --count 2                   # autonomous: discover -> select -> produce
python main.py auto --count 2 --repeat 3 --sleep-minutes 20   # continuous factory mode
python main.py discover                         # scan free feeds, rank trending topics
python main.py status                           # job + per-stage state
python main.py report                           # production report: jobs, quality, durations, disk
python main.py analytics                         # feedback-loop state (priors, outcomes)
python main.py doctor                           # environment + provider health report
```

## Content profiles: Shorts and long-form are one pipeline

`--profile short|long` (or `YAF_PIPELINE_PROFILE`) selects a profile that drives
format-specific configuration through the *same* stages - never a second code path:

| | SHORT | LONG |
|---|---|---|
| canvas | 1080x1920 (9:16) | 1920x1080 (16:9) |
| duration | 15-60s (target 45s) | 5-30 min (target 8 min) |
| script | hook / context / core / payoff / cta | + `section_N` chapter beats |
| storyboard | dense vertical composition | chaptered wide composition |
| metadata | Shorts hashtags | + YouTube chapter timestamps from measured audio |
| quality | resolution/duration gates against the active profile | same gates |

Both profiles run end-to-end today: `tests/test_mock_pipeline.py` renders a real
1080x1920 Short *and* a real 1920x1080 chaptered video on CPU. Measured cost of
a full-length long-form render (8 min, 32 shots after per-beat subdivision):
~7 minutes wall time on a 4-core CPU-only Studio - no GPU, ₹0.

Per-beat shot density is configurable per profile (`long_form_shots_per_beat`,
default 2): sub-shots subdivide the beat's *measured* narration window exactly,
so mid-beat picture cuts stay in sync with the voice.

FFmpeg is the only system dependency:

```bash
sudo apt-get install -y ffmpeg       # or: pip install imageio-ffmpeg (wheel fallback)
```

### Real neural narration, still free (optional)

Piper is a local, MIT-licensed, CPU-only neural TTS. Voices (~60MB) are fetched
once and never automatically - you opt in explicitly:

```bash
pip install piper-tts
mkdir -p data/assets/voices/en_US-lessac-medium
curl -sL -o data/assets/voices/en_US-lessac-medium/en_US-lessac-medium.onnx \
  "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_US/lessac/medium/en_US-lessac-medium.onnx"
curl -sL -o data/assets/voices/en_US-lessac-medium/en_US-lessac-medium.onnx.json \
  "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json"

YAF_TTS_PROVIDER=piper python main.py run --topic "..."   # real speech narration
```

Voice and pacing are configurable: `YAF_TTS_VOICE_ID`, `YAF_TTS_SPEED`,
`YAF_TTS_PITCH` (see `.env.example`).

### Real scriptwriting (optional, still free)

The default LLM is an offline mock. For scripts genuinely written by a model,
point the `openai` provider at any OpenAI-compatible endpoint - no SDK, no paid
account required:

```bash
# Ollama (fully local, no key, Rs.0):
ollama serve && ollama pull llama3.1:8b
YAF_LLM_PROVIDER=openai \
YAF_LLM_BASE_URL=http://localhost:11434/v1 \
YAF_LLM_MODEL=llama3.1:8b \
python main.py run --topic "how local models actually work"
```

Groq's free tier works identically (`YAF_LLM_BASE_URL=https://api.groq.com/openai/v1`
plus a free `YAF_LLM_API_KEY`). The provider degrades `response_format` to plain
prompting automatically when an endpoint rejects structured output, treats
429/5xx as retryable, and never logs your key.

### Google Gemini (official Developer API)

```bash
export GEMINI_API_KEY=...        # create free at aistudio.google.com/apikey
YAF_LLM_PROVIDER=gemini \
YAF_LLM_MODEL=gemini-2.5-flash \
python main.py run --topic "how gemini writes scripts"
```

The adapter talks to Google's documented REST endpoint with plain `requests`
(no SDK dependency), maps assistant messages to Gemini's `model` role, uses
`responseMimeType: application/json` for structured output with automatic
fallback, treats 429/5xx as retryable, verifies model *availability* through
the models endpoint, and never logs your key. Free-tier quotas are enforced by
Google per project - this code never claims a quota, never touches billing.

## What Phase 1 does

- **Runs the whole pipeline offline, for free.** Every capability has a mock
  provider: a task-routed deterministic LLM, a synthetic research corpus,
  pseudo-speech TTS with correct durations, Pillow procedural artwork, an ffmpeg
  Ken Burns clip generator, a synthesized music bed, and fake
  publish/analytics providers that validate the full request shape.
- **Produces a real video.** The mock pipeline renders an actual 1080x1920
  H.264/AAC MP4 with synced captions (SRT + VTT), a thumbnail, and upload
  metadata. It is not production content - it is proof that the machine works.
- **Runs autonomously.** `python main.py auto` scans free public feeds
  (Hacker News, arXiv), ranks candidate topics by recency-weighted frequency
  blended with the channel's own analytics priors, skips anything too similar
  to a previously produced topic, and runs the full pipeline for the top N -
  falling back to a built-in evergreen list when offline. One failed topic
  never stops the batch.
- **Persists everything.** Jobs and stage outputs live in SQLite
  (`jobs/jobs.db`), and every stage artifact is written to the canonical
  `data/` tree (`scripts/`, `storyboards/`, `raw/`, `published/`) for audit. A
  crashed job resumes from the last completed stage:
  `python main.py resume <job_id>`.
- **Enforces the content rules in code.** Research sources carry licences and
  non-permissive ones are dropped before the script stage; an n-gram overlap
  guard rejects scripts that paraphrase sources; music must present auditable
  licence evidence or the job fails; dead-air and loudness are measured on the
  final render by the automated quality gate.

## What Phase 1 deliberately does not do

Per the project constraints: no model weights are downloaded, no GPU inference
runs, nothing is uploaded to YouTube, no paid API is called, no credit card is
needed. The real backends for those steps exist as **registered, guarded
stubs** that fail with precise, actionable errors - so the swap-in is an
implementation task, not a redesign.

## Repository layout

```
app/
  core/            config, logging, errors, retry, paths, types
  core/providers/  ALL provider interfaces + the registry (the modularity seam)
  agents/          job store (SQLite), orchestrator, topic discovery,
                   autonomous batch runner (discover -> select -> produce)
  research/        sources: mock, Wikipedia (CC BY-SA), RSS; trend scanner
  scripting/       prompts, LLM-facing schemas, mock LLM, script generator
  storyboard/      beat -> shot mapping, narration-authoritative timing
  voice/           mock + Piper (real neural) TTS, beat-aligned narration
  visuals/         mock image provider (+ SD15 / SDXL / ComfyUI stubs)
  video_generation/ mock + LTX + Hunyuan + Wan + hosted API, compute backends
  editing/         ffmpeg editor (multi-pass), music beds with licence gates
  captions/         SRT/VTT generation from measured word timings
  thumbnails/      Pillow 1280x720 thumbnail renderer
  quality/         automated checks -> QualityReport (blockers/warnings/score)
  publishing/      metadata builder, mock + YouTube (OAuth, gated) providers
  analytics/       snapshots store (SQLite), mock + YouTube providers, priors
  storage/         local filesystem provider + sha256 asset manifest
config/            settings.yaml, providers.yaml (documented provider matrix)
data/              raw/ research/ scripts/ storyboards/ audio/ assets/
                   renders/ thumbnails/ published/   (git-ignored artifacts)
jobs/              jobs.db, analytics.db   (persistent pipeline state)
scripts/           bootstrap.sh, verify_env.py
tests/             unit + e2e (146 tests, zero network required)
main.py            CLI: run | resume | status | doctor | providers |
                   discover | auto | mock-pipeline
```

## The provider seam (the important part)

`app/core/providers/base.py` defines one narrow interface per capability:
`LLMProvider`, `ResearchProvider`, `TTSProvider`, `ImageProvider`,
`VideoProvider`, `VideoEditor`, `MusicProvider`, `StorageProvider`,
`PublishingProvider`, `AnalyticsProvider`. Implementations register themselves
with `@register(Capability.VIDEO, "ltx")` and are resolved by config:

```python
# swap the video backend - one line, no pipeline changes
YAF_VIDEO_PROVIDER=hyperframes    # local HTML/GSAP code rendering (CPU, $0, needs Node >= 22.19)
YAF_VIDEO_PROVIDER=ltx            # or hunyuan | wan | api | mock
YAF_VIDEO_MODEL_CHECKPOINT=Lightricks/LTX-Video

# swap the compute backend the same way
YAF_COMPUTE_PROVIDER=lightning    # or kaggle | colab | runpod | local
```

`hyperframes` compiles the storyboard (shot timings, visual assets, overlays and
kinetic captions) into a self-contained 1080x1920 HyperFrames project and renders
it locally with H.264/AAC output - no GPU, weights, or paid API. `python main.py providers`
prints the full registered matrix.

## Configuration

Defaults live in `config/settings.yaml`; environment variables always win
(`.env.example` documents every one). Secrets are only ever read from the
environment, are redacted from logs and config dumps, and `.env` is git-ignored.

## Job system and resume

`JobStore` (SQLite, WAL) tracks each stage as `PENDING -> RUNNING -> COMPLETED |
FAILED | SKIPPED`. Stage outputs are stored as JSON the moment they succeed, so
`resume` replays completed stages from the database and re-enters at the first
incomplete one. Stage order in `app/core/enums.py` *is* the pipeline order.

## Reliability guarantees

- **No narration tail loss.** The audio chain runs loudness normalisation as
  its own pass: a loudnorm+amix interaction used to silently cut the last ~3
  seconds of every mixed render. A hard quality gate
  (`video_narration_length_match`, |video - narration| <= 0.75s) now blocks
  any render where picture and voice disagree on length.
- **No wasted retries.** Deterministic stage failures (missing inputs,
  originality violations, quality blockers) fail fast; only transient errors
  (network, endpoint 5xx) consume the retry budget.
- **No disk hoarding.** Failed edits clean their intermediates by default
  (path logged; `YAF_MEDIA_KEEP_EDIT_INTERMEDIATES=true` restores them), and
  the pipeline refuses to start below `YAF_PIPELINE_MIN_FREE_GB` (default 2).
- **Per-job evidence.** Research citations, scripts, storyboards, quality
  reports and metadata are persisted per job - a second video on the same
  topic never overwrites the first's audit trail.
- **Honest observability.** `main.py report` shows jobs by status and profile,
  render vs output durations, quality pass/fail, retried stages, failure
  reasons, resumable jobs and disk usage; proxy outcomes are labelled as
  proxies and never presented as YouTube performance.

## Manual visual assets (Flow / Whisk exports)

Google Flow and Whisk have no public API (Flow is invite/waitlist; Whisk is a
Labs experiment; a Pro subscription grants no API access). The supported
workflow is manual export + licence-checked registration:

```bash
python main.py ingest flow_frame.png --license cc0 --title "flow frame" --source "Flow export"
YAF_IMAGE_PROVIDER=ingested python main.py run --topic "..."   # pipeline uses your library
```

Assets are validated (readable, sane dimensions), stored under `data/ingest/`,
and recorded with sha256 + licence + attribution; CC-BY requires attribution.
`image: ingested` assigns them deterministically to storyboard shots with full
provenance, and `video: ingested` serves registered clips (trim-only, actual
dimensions reported).

## Colab as a temporary GPU worker

`worker-export` packages a job stage (context + inputs + checksums) for a
remote worker; `worker-import` verifies every checksum and marks the stage
completed so `resume` continues locally. No inbound endpoints, no new queue -
Colab's ephemeral, GPU-when-available nature is respected by design. See
`docs/COLAB_WORKER.md` for the notebook recipe and the results contract.

## The feedback loop works before you publish

`main.py analytics` shows the loop's state, and `auto --repeat N` runs the
factory continuously: every batch re-discovers (novelty-filtered against
everything already produced) and its outcomes compound into the next batch's
ranking priors. Every completed job automatically
records an **outcome** (quality score, duration, profile) keyed by seed topic.
Those outcomes become *retention proxies* that feed back into `auto`/`discover`
ranking (Laplace-smoothed, damped 2:1 in favour of real data) - so the system
already learns which topics produce better videos. Once publishing is enabled
and real YouTube analytics arrive, they dominate the same blend without any code
change: same store, same priors, stronger signal.

## Testing

```bash
python -m pytest tests/                 # 146 tests: unit + e2e, zero network
python -m pytest tests/test_mock_pipeline.py          # the full offline renders
```

e2e tests cover: a complete pipeline producing a real MP4, a mid-render crash
resuming without redoing completed stages, analytics feedback reaching topic
selection, and state persisting across store instances. The autonomous flow has
its own suite: novelty filtering, evergreen fallback, batch survival through a
failing topic, and an offline evergreen run that renders to the quality gate.

## Phase 2+ roadmap

1. **Real research** - flip `YAF_RESEARCH_PROVIDER=wikipedia` (CC BY-SA, no
   key) and/or `rss`; both are implemented and covered by hermetic tests. The
   `discover`/`auto` commands already use live RSS feeds for topic discovery.
2. **Real LLM** - any OpenAI-compatible endpoint, Anthropic, Gemini, or Groq
   (free tier). Prompts and schemas are already in `app/scripting/prompts.py`.
3. **Real TTS** - done: `piper` is fully implemented and verified (local, CPU,
   free); just set `YAF_TTS_PROVIDER=piper` and fetch one voice (see above).
   ElevenLabs remains an optional hosted alternative.
4. **Real visuals/video** - pick LTX / Hunyuan / Wan or a hosted API, add a GPU
   compute provider, then implement `load_pipeline()`/`generate()` in the
   matching class in `app/video_generation/backends.py`. Nothing else changes.
5. **Publishing** - OAuth refresh token + `videos.insert` in
   `app/publishing/provider.py`, then set
   `YAF_PIPELINE_ENABLE_PUBLISHING=true` (defaults stay `private`).
6. **Analytics loop** - YouTube Analytics adapter in `app/analytics/`; the
   SQLite prior store and topic-selection wiring already exist.

See `docs/ARCHITECTURE.md` for the full decision record.
