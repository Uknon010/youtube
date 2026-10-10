# Colab as a temporary compute worker

Colab is treated as exactly that: **optional, temporary GPU capacity** - never
the orchestrator. It has no stable inbound endpoint, no guaranteed GPU, and an
ephemeral runtime, so the integration is an *offline, checksummed handoff*
that reuses the existing job store and pipeline rather than introducing a new
queue, database or framework.

## The flow

```
Studio (orchestrator)                      Colab (temporary worker)
----------------------                      -----------------------
python main.py run --topic "..." \
    --stop-after visuals
python main.py worker-export <job> \
    --stage video_generation        --->   upload bundle (Drive or file upload)

                                            read context.json + config.json
                                            generate clips with your GPU code
                                            write outputs/*.mp4
                                            write outputs/results.json

python main.py worker-import <bundle>  <--- download bundle back
    --job <job> --stage video_generation
python main.py resume <job>               # pipeline continues locally
```

## What the bundle contains

`data/exports/<job>-<stage>/` holds:

- `manifest.json` - job id, stage, timestamps, the **worker contract**, and a
  sha256 for every file. Import re-verifies every checksum and refuses the
  bundle on any mismatch.
- `context.json` - the job's accumulated stage outputs (script, storyboard,
  narration timings, visual prompts) up to the exported stage.
- `config.json` - the config snapshot (profile, media settings, model spec).
- `inputs/` - input assets the stage needs (e.g. the rendered storyboard
  frames used for image conditioning).
- `outputs/` - where your worker writes results.

## The worker contract (`results.json`)

```json
{
  "clips": [
    {
      "shot_id": "shot-01",
      "file": "shot-01.mp4",
      "duration_seconds": 4.0,
      "fps": 24,
      "width": 768,
      "height": 1344,
      "provider": "colab-ltx",
      "model": "ltx-video",
      "prompt": "<the visual_prompt from context.json>",
      "license": "generated",
      "seed": 12345
    }
  ]
}
```

Rules the import enforces:

- every referenced `file` must exist in `outputs/`;
- the manifest checksums must match (tamper/corruption refusal);
- the bundle's job id and stage must match the import arguments;
- the stage must not already be COMPLETED locally (no clobbering);
- on success, clips are copied into the job's render tree and the stage is
  marked COMPLETED in the job store - `resume` continues the pipeline.

Report **actual** dimensions and durations. The editor scales and pads
whatever arrives; honest metadata is worth more than round numbers.

## Notebook recipe

```python
# 1. Get the bundle onto the notebook (Drive mount or files.upload()).
!unzip -q /content/drive/MyDrive/factory/<job>-video_generation.zip -d /content/bundle

# 2. Inspect what the Studio asked for.
import json
ctx = json.load(open("/content/bundle/context.json"))
manifest = json.load(open("/content/bundle/manifest.json"))
print(manifest["worker_contract"])
shots = ctx["storyboard"]["shots"]
targets = [s for s in shots if s["use_generated_video"]]

# 3. Generate clips with ANY tool you choose (diffusers LTX, Wan, ...).
#    Follow the project rules: permissive/locally-run models only, and never
#    download multi-GB weights unless you, the operator, decided to.
for shot in targets:
    ...  # your GPU code here; write /content/bundle/outputs/<shot_id>.mp4

# 4. Record results.json (the contract above), then zip the bundle back.
!zip -qr /content/drive/MyDrive/factory/<job>-done.zip /content/bundle
```

Back on the Studio:

```bash
python main.py worker-import data/exports/<job>-video_generation \
    --job <job> --stage video_generation
python main.py resume <job>
```

## Disconnected sessions and recovery

A dead Colab session just means a stale bundle: nothing on the Studio has
changed (the stage is still PENDING), so you can re-export or keep partial
outputs. There is no timeout on the Studio side to lose - the handoff is
stateless by design.

## Why not a live HTTP protocol

A live authenticated worker protocol needs a hosted, reachable Studio
endpoint. That is an infrastructure decision (domain, TLS, token issuance),
not a library call - so it is deliberately documented as the next increment
rather than speculatively built. When it exists, it can reuse this exact
bundle format as the payload schema.
