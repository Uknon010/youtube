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

python main.py mock-pipeline         # offline end-to-end demo (no network, no GPU)
python main.py run --topic "why local-first AI pipelines win"
python main.py status                # job + per-stage state
python main.py doctor               # environment + provider health report
```

FFmpeg is the only system dependency:

```bash
sudo apt-get install -y ffmpeg       # or: pip install imageio-ffmpeg (wheel fallback)
```

## What Phase 1 does

- **Runs the whole pipeline offline, for free.** Every capability has a mock
  provider: a task-routed deterministic LLM, a synthetic research corpus,
  pseudo-speech TTS with correct durations, Pillow procedural artwork, an ffmpeg
  Ken Burns clip generator, a synthesized music bed, and fake
  publish/analytics providers that validate the full request shape.
- **Produces a real video.** The mock pipeline renders an actual 1080x1920
  H.264/AAC MP4 with synced captions (SRT + VTT), a thumbnail, and upload
  metadata. It is not production content - it is proof that the machine works.
- **Persists everything.** Jobs and stage outputs live in SQLite
  (`jobs/jobs.db`). A crashed job resumes from the last completed stage:
  `python main.py resume <job_id>`.
- **Enforces the content rules in code.** Research sources carry licences and
  non-permissive ones are dropped before the script stage; a n-gram overlap
  guard rejects scripts that paraphrase sources; music must present auditable
  licence evidence or the job fails.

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
  agents/          job store (SQLite), orchestrator, topic selection
  research/        sources: mock, Wikipedia (CC BY-SA), RSS
  scripting/       prompts, LLM-facing schemas, mock LLM, script generator
  storyboard/      beat -> shot mapping, narration-authoritative timing
  voice/           mock TTS (+ Piper / ElevenLabs stubs), beat-aligned narration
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
tests/             unit + e2e (98 tests)
main.py            CLI: run | resume | status | doctor | providers | mock-pipeline
```

## The provider seam (the important part)

`app/core/providers/base.py` defines one narrow interface per capability:
`LLMProvider`, `ResearchProvider`, `TTSProvider`, `ImageProvider`,
`VideoProvider`, `VideoEditor`, `MusicProvider`, `StorageProvider`,
`PublishingProvider`, `AnalyticsProvider`. Implementations register themselves
with `@register(Capability.VIDEO, "ltx")` and are resolved by config:

```python
# swap the video backend - one line, no pipeline changes
YAF_VIDEO_PROVIDER=ltx            # or hunyuan | wan | api | mock
YAF_VIDEO_MODEL_CHECKPOINT=Lightricks/LTX-Video

# swap the compute backend the same way
YAF_COMPUTE_PROVIDER=lightning    # or kaggle | colab | runpod | local
```

`python main.py providers` prints the full registered matrix.

## Configuration

Defaults live in `config/settings.yaml`; environment variables always win
(`.env.example` documents every one). Secrets are only ever read from the
environment, are redacted from logs and config dumps, and `.env` is git-ignored.

## Job system and resume

`JobStore` (SQLite, WAL) tracks each stage as `PENDING -> RUNNING -> COMPLETED |
FAILED | SKIPPED`. Stage outputs are stored as JSON the moment they succeed, so
`resume` replays completed stages from the database and re-enters at the first
incomplete one. Stage order in `app/core/enums.py` *is* the pipeline order.

## Testing

```bash
python -m pytest tests/                 # 98 tests: unit + e2e mock pipeline
python -m pytest tests/test_mock_pipeline.py -m e2e   # the full offline run
```

e2e tests cover: a complete pipeline producing a real MP4, a mid-render crash
resuming without redoing completed stages, analytics feedback reaching topic
selection, and state persisting across store instances.

## Phase 2+ roadmap

1. **Real research** - flip `YAF_RESEARCH_PROVIDER=wikipedia` (CC BY-SA, no key)
   and/or `rss`; both are implemented.
2. **Real LLM** - any OpenAI-compatible endpoint, Anthropic, Gemini, or Groq
   (free tier). Prompts and schemas are already in `app/scripting/prompts.py`.
3. **Real TTS** - `piper` (local, CPU, free) or ElevenLabs free tier.
4. **Real visuals/video** - pick LTX / Hunyuan / Wan or a hosted API, add a GPU
   compute provider, then implement `load_pipeline()`/`generate()` in the
   matching class in `app/video_generation/backends.py`. Nothing else changes.
5. **Publishing** - OAuth refresh token + `videos.insert` in
   `app/publishing/provider.py`, then set
   `YAF_PIPELINE_ENABLE_PUBLISHING=true` (defaults stay `private`).
6. **Analytics loop** - YouTube Analytics adapter in `app/analytics/`; the
   SQLite prior store and topic-selection wiring already exist.

See `docs/ARCHITECTURE.md` for the full decision record.
