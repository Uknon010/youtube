"""Phase G: visual styles, word-level captions, overlay/SFX, QA sheet, collisions."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from app.core.config import load_config
from app.core.ffmpeg import run_ffmpeg
from app.core.providers.base import OverlaySpec, SfxEvent
from app.core.types import CaptionCue, CaptionSet, Shot, Storyboard
from app.editing.ffmpeg_editor import _overlay_filtergraph, _sfx_filtergraph
from app.editing.service import _sfx_events_for
from app.quality.safe_zone import (
    SafeZoneBox,
    caption_box,
    scene_content_box,
    shorts_safe_bounds,
    validate_shorts_safe_zone,
)
from app.video_generation.hyperframes import _render_captions, _render_scene, build_manifest, resolve_style


def _storyboard() -> Storyboard:
    return Storyboard(
        topic="phase g visuals",
        shots=(
            Shot(shot_id="s1", beat_label="hook", start_seconds=0.0, duration_seconds=3.0,
                 visual_prompt="a", on_screen_text="Big Hook Title", caption="Hello brave world"),
            Shot(shot_id="s2", beat_label="context", start_seconds=3.0, duration_seconds=4.0,
                 visual_prompt="b", on_screen_text="Core explanation here", caption="Second caption line"),
            Shot(shot_id="s3", beat_label="payoff", start_seconds=7.0, duration_seconds=3.0,
                 visual_prompt="c", on_screen_text="Payoff moment", caption="Final words now"),
        ),
        orientation="portrait", width=1080, height=1920, fps=30,
        palette=("#0F172A", "#38BDF8", "#F472B6"),
    )


def test_style_selector_defaults_and_env(config, monkeypatch: pytest.MonkeyPatch, project: Path) -> None:
    monkeypatch.delenv("YAF_VIDEO_TEMPLATE_STYLE", raising=False)
    assert resolve_style() == "editorial_bold"
    assert resolve_style("kinetic_dark") == "kinetic_dark"
    assert resolve_style(None, extra={"style": "kinetic_dark"}) == "kinetic_dark"
    monkeypatch.setenv("YAF_VIDEO_TEMPLATE_STYLE", "kinetic_dark")
    assert resolve_style() == "kinetic_dark"
    cfg = load_config(env={"YAF_VIDEO_TEMPLATE_STYLE": "kinetic_dark"}, project_root=project, dotenv=False)
    assert cfg.video_model.style == "kinetic_dark"
    cfg2 = load_config(env={"YAF_SFX_LIBRARY_DIR": "/tmp/sfx"}, project_root=project, dotenv=False)
    assert cfg2.media.sfx_library_dir == "/tmp/sfx"
    # unknown style safely falls back
    monkeypatch.setenv("YAF_VIDEO_TEMPLATE_STYLE", "nope")
    assert resolve_style() == "editorial_bold"


def test_editorial_bold_beat_layouts() -> None:
    manifest = build_manifest(_storyboard(), style="editorial_bold")
    assert manifest.style == "editorial_bold"
    rendered = [_render_scene(scene, manifest) for scene in manifest.scenes]
    assert 'data-beat="hook"' in rendered[0]
    assert 'data-beat="core"' in rendered[1]  # context -> core card
    assert 'data-beat="payoff"' in rendered[2]
    for html in rendered:
        assert "accent-rule" in html and "progress-bar" in html
        assert 'data-style="editorial_bold"' in html
        assert "__HF_" not in html
        assert "requestAnimationFrame" not in html and "Date.now" not in html
        assert "paused: true" in html
    # core beats animate the top progress bar over the full shot
    assert "-progress-fill" in rendered[1]


def test_kinetic_dark_glass_grid_and_stagger() -> None:
    manifest = build_manifest(_storyboard(), style="kinetic_dark")
    assert manifest.style == "kinetic_dark"
    html = _render_scene(manifest.scenes[0], manifest)
    assert 'data-style="kinetic_dark"' in html
    assert "glass-card" in html and "backdrop-filter" in html
    assert 'class="grid"' in html and 'class="glow"' in html
    assert "progress-pill" in html
    assert "__HF_" not in html
    assert "requestAnimationFrame" not in html and "Date.now" not in html
    # staggered eyebrow -> headline -> accent hierarchy on the paused timeline
    assert "-eyebrow" in html and ", 0.08)" in html
    assert "-headline" in html and ", 0.2)" in html
    assert "-accent" in html and ", 0.32)" in html


def test_word_level_captions_exact_timestamps_and_exit() -> None:
    cues = CaptionSet(
        srt_path="c.srt", vtt_path="c.vtt",
        cues=(
            CaptionCue(index=1, start_seconds=0.1, end_seconds=1.3, text="Hello brave world"),
            CaptionCue(index=2, start_seconds=1.4, end_seconds=1.7, text="Go"),  # <=0.45s cue
        ),
    )
    timings = ((0.1, 0.4), (0.45, 0.9), (0.95, 1.3), (1.4, 1.7))
    manifest = build_manifest(_storyboard(), caption_set=cues, word_timestamps=timings)
    assert manifest.captions[0].words == (
        ("Hello", 0.1, 0.4), ("brave", 0.45, 0.9), ("world", 0.95, 1.3),
    )
    assert manifest.captions[1].words == (("Go", 1.4, 1.7),)
    payload = manifest.to_dict()
    assert payload["captions"][0]["words"][1] == ["brave", 0.45, 0.9]

    html = _render_captions(manifest)
    assert 'class="word"' in html
    assert 'id="cap-001-text-w01">brave</span>' in html
    assert "opacity: 0" in html  # initial CSS hidden
    # active-word highlight synced to exact timestamps
    assert "#cap-001-text-w01" in html and ", 0.45)" in html
    # explicit exit even for the short cue
    assert "tl.set('#cap-001-text', {opacity:0}, 1.3)" in html
    assert "tl.set('#cap-002-text', {opacity:0}, 1.7)" in html
    assert "__HF_" not in html


def test_overlay_and_sfx_filtergraphs() -> None:
    inputs, graph, out = _overlay_filtergraph(
        (OverlaySpec(path=Path("/tmp/logo.png"), x=80, y=120, start_seconds=1.0,
                     end_seconds=4.5, opacity=0.6, scale_width=300),)
    )
    assert inputs == ["-i", "/tmp/logo.png"]
    assert "scale=300:-1:flags=lanczos" in graph
    assert "format=rgba" in graph and "colorchannelmixer=aa=0.600" in graph
    assert "overlay=x=80:y=120:enable='between(t,1.000,4.500)'" in graph
    assert out == "[vo0]"
    empty_inputs, empty_graph, empty_out = _overlay_filtergraph(())
    assert empty_inputs == [] and empty_graph == "" and empty_out == "[0:v]"

    s_inputs, s_filters, s_labels = _sfx_filtergraph(
        (SfxEvent(path=Path("/tmp/whoosh.wav"), at_seconds=2.5, gain_db=-6.0),), 2,
    )
    assert s_inputs == ["-i", "/tmp/whoosh.wav"]
    assert "[2:a]" in s_filters[0] and "volume=-6.00dB" in s_filters[0]
    assert "adelay=2500:all=1" in s_filters[0] and s_labels == ["[sfx0]"]


def test_sfx_cue_lookup_graceful_noop(config, tmp_path: Path) -> None:
    sb = Storyboard(
        topic="sfx", shots=(
            Shot(shot_id="s1", beat_label="hook", start_seconds=1.5, duration_seconds=2.0,
                 visual_prompt="a", sfx_cue="whoosh"),
            Shot(shot_id="s2", beat_label="core", start_seconds=3.5, duration_seconds=2.0,
                 visual_prompt="b", sfx_cue="missing_cue_xyz"),
        ),
    )
    assert _sfx_events_for(sb, config) == ()  # unset dir -> no-op
    lib = tmp_path / "sfxlib"
    lib.mkdir()
    (lib / "whoosh.wav").write_bytes(b"RIFF")
    config.media.sfx_library_dir = str(lib)
    events = _sfx_events_for(sb, config)
    assert len(events) == 1 and events[0].path.name == "whoosh.wav"
    assert events[0].at_seconds == 1.5


def test_safe_zone_bounds_and_headline_caption_collision() -> None:
    x_min, y_min, x_max, y_max = shorts_safe_bounds(1080, 1920)
    assert x_min >= 64 and (1080 - x_max) >= 172
    assert y_min >= 140 and (1920 - y_max) >= 400

    short = scene_content_box("scene-content-s1", "Short", "Hook", font_size=80,
                              eyebrow_size=30, width=1080, height=1920, beat="hook")
    long = scene_content_box("scene-content-s2", "A very long headline that must wrap across many lines on a phone screen indeed",
                             "Context", font_size=80, eyebrow_size=30, width=1080, height=1920, beat="core")
    assert long.height > short.height  # real wrap-aware height
    assert long.x >= x_min and long.right <= x_max + 1

    cap = caption_box("cap-001", "Hello brave world", font_size=56, width=1080, height=1920)
    ok = validate_shorts_safe_zone([short, cap])
    assert ok.passed, ok.message

    colliding_caption = SafeZoneBox("cap-002", x=short.x, y=short.y + 10, width=400, height=80)
    bad = validate_shorts_safe_zone([short, colliding_caption])
    assert not bad.passed
    assert "collision" in bad.message


@pytest.mark.ffmpeg
def test_contact_sheet_creation(tmp_path: Path) -> None:
    from app.quality.contact_sheet import generate_contact_sheet

    video = tmp_path / "clip.mp4"
    run_ffmpeg(
        ["-f", "lavfi", "-i", "testsrc2=s=320x568:r=30:d=3",
         "-f", "lavfi", "-i", "sine=frequency=220:sample_rate=44100:duration=3",
         "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-shortest", str(video)],
        timeout=300,
    )
    shots = (
        Shot(shot_id="s1", beat_label="hook", start_seconds=0.0, duration_seconds=1.5, visual_prompt="a"),
        Shot(shot_id="s2", beat_label="payoff", start_seconds=1.5, duration_seconds=1.5, visual_prompt="b"),
    )
    out = generate_contact_sheet(video, shots, tmp_path / "qa_contact_sheet.jpg")
    assert out.is_file() and out.stat().st_size > 0
    with Image.open(out) as img:
        assert img.format == "JPEG"
        assert img.width >= 270 * 3 and img.height >= 480


def test_frame1_headline_visible_no_opacity0_entrances() -> None:
    # QA regression: entrances from opacity 0 left the hook invisible on
    # frame 1 (editorial) and blinked out mid-entrance (kinetic_dark, whose
    # delayed headline tween briefly showed the natural state, then hid it).
    # Text tweens must animate transforms only.
    for style in ("editorial_bold", "kinetic_dark"):
        manifest = build_manifest(_storyboard(), style=style)
        for scene in manifest.scenes:
            html = _render_scene(scene, manifest)
            for line in html.splitlines():
                if "tl.fromTo" in line and any(
                    tag in line for tag in ("-headline", "-content", "-card", "-eyebrow")
                ):
                    assert "opacity:0" not in line, f"{style} text tween hides text: {line.strip()}"
            assert "opacity:0, y:22" not in html and "opacity:0, scale:0.86" not in html


def test_caption_word_pop_does_not_swallow_spaces() -> None:
    # QA regression: scale 1.14 fused the highlighted word with its neighbours
    # ("Thinkvoicescost"). The pop must stay small; CSS adds a word gutter.
    manifest = build_manifest(_storyboard(), style="editorial_bold")
    html = _render_captions(manifest)
    assert "scale:1.06" in html
    assert "scale:1.14" not in html
    assert "margin: 0 0.05em" in html


def test_mock_visuals_are_text_free_backgrounds(tmp_path: Path) -> None:
    # QA regression: mock stills baked a DejaVu headline band into the bottom
    # Shorts reserve (and a badge into the top reserve), duplicating the HTML
    # template headline. Caption/label extras must not change the pixels.
    from app.core.providers.base import ImageRequest
    from app.visuals.mock_image import MockImageProvider

    provider = MockImageProvider()
    outputs = []
    for name, extra in (
        ("a.png", {"caption": "FREE VOICES", "label": "hook"}),
        ("b.png", {"caption": "SOMETHING ELSE ENTIRELY", "label": "payoff"}),
    ):
        out = tmp_path / name
        provider.generate(
            ImageRequest(prompt="same prompt", output_path=out, width=270, height=480, seed=7, extra=extra)
        )
        outputs.append(out.read_bytes())
    assert outputs[0] == outputs[1]


def test_templates_have_no_cdn_or_dejavu() -> None:
    from app.video_generation.hyperframes import TEMPLATES_DIR

    for name in ("shorts_9x16.html", "scene_editorial_bold.html", "scene_kinetic_dark.html", "captions.html"):
        text = (TEMPLATES_DIR / name).read_text(encoding="utf-8")
        assert "cdn" not in text.lower()
        assert "DejaVu" not in text
        assert "Montserrat" in text or "Inter" in text
    root = (TEMPLATES_DIR / "shorts_9x16.html").read_text(encoding="utf-8")
    assert "@font-face" in root and "assets/fonts/Montserrat-Black.otf" in root
    assert "assets/fonts/Inter-Bold.otf" in root
