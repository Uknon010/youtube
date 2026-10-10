#!/usr/bin/env python3
"""youtube-ai-factory CLI.

Commands:

    python main.py run --topic "..." [--job-id ID]     run or resume a job
    python main.py resume <job_id>                     resume a failed job
    python main.py status [job_id]                     job + stage status
    python main.py doctor                              environment report
    python main.py providers                            registered providers
    python main.py mock-pipeline                       one-shot offline demo

Every command works with zero configuration: the default providers are the
offline mocks, so ``run`` costs nothing and touches no external service.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.core.config import get_config, load_config, set_config  # noqa: E402
from app.core.enums import Capability  # noqa: E402
from app.core.errors import FactoryError  # noqa: E402
from app.core.ids import new_id  # noqa: E402
from app.core.logging import configure_logging, get_logger  # noqa: E402
from app.core.types import PipelineContext  # noqa: E402

_logger = get_logger("cli")


def cmd_run(args: argparse.Namespace) -> int:
    config = get_config()
    from app.agents import JobStore, build_pipeline

    if args.stop_after:
        config.pipeline.stop_after = args.stop_after
    store = JobStore(config.paths.jobs_db)
    job_id = args.job_id or new_id("job")
    if args.job_id:
        store.get_job(job_id)  # raises JobNotFoundError if absent
    else:
        config.paths.ensure()
        store.create_job(
            job_id,
            name=args.name or "short",
            seed_topic=args.topic,
            config_json=json.dumps(config.public_dict()),
        )
        store.save_context(
            job_id,
            PipelineContext(
                job_id=job_id,
                seed_topic=args.topic,
                config_fingerprint=config.fingerprint,
            ),
        )
    pipeline = build_pipeline(config, store)
    context = pipeline.run(job_id, stop_after=None)  # stop_after comes from config
    _print_summary(job_id, context, store)
    return 0


def cmd_resume(args: argparse.Namespace) -> int:
    config = get_config()
    from app.agents import JobStore, build_pipeline

    store = JobStore(config.paths.jobs_db)
    job = store.get_job(args.job_id)
    stage = store.first_pending_stage(args.job_id)
    _logger.info(
        "resuming job",
        extra={"job_id": args.job_id, "from_stage": stage.value, "prior_status": job.get("status")},
    )
    pipeline = build_pipeline(config, store)
    context = pipeline.run(args.job_id)
    _print_summary(args.job_id, context, store)
    return 0


def cmd_discover(args: argparse.Namespace) -> int:
    """Scan free public feeds and rank candidate seed topics."""
    from app.agents.topic_discovery import rank_trending_seeds, research_topic_seeds
    from app.analytics import build_analytics_store
    from app.core.config import get_config

    config = get_config()
    prior: dict[str, float] = {}
    try:
        prior = build_analytics_store(config).blended_topic_priors()
    except Exception as exc:  # noqa: BLE001 - best-effort priors
        _logger.warning("analytics priors unavailable", extra={"error": str(exc)})
    scan = research_topic_seeds(config, window_days=args.window_days, max_topics=args.limit)
    ranked = rank_trending_seeds(scan, prior)
    if not ranked:
        print("no topics discovered (check network / feeds)")
        return 1
    print(f"trend scan @ {scan.scanned_at} | feeds={scan.feeds_scanned} | entries={scan.entries_seen}")
    print()
    for index, (topic, score, rationale) in enumerate(ranked, 1):
        print(f"{index:2d}. {score:0.3f}  {topic}")
        print(f"      {rationale}")
    if args.json:
        print(json.dumps([t for t, _, _ in ranked], indent=None))
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    config = get_config()
    from app.agents import JobStore

    store = JobStore(config.paths.jobs_db)
    if args.job_id:
        job = store.get_job(args.job_id)
        print(json.dumps(job, indent=2))
        print("\nstages:")
        markers = {"COMPLETED": "+", "FAILED": "x", "RUNNING": ">", "PENDING": " ", "SKIPPED": "-"}
        for row in store.stage_report(args.job_id):
            marker = markers.get(str(row["status"]), "?")
            print(f"  [{marker}] {row['stage']:<20} {row['status']:<10} attempts={row['attempts']} {row['error'] or ''}")
        return 0
    jobs = store.list_jobs(limit=args.limit)
    if not jobs:
        print("no jobs yet - run: python main.py run --topic \"...\"")
        return 0
    print(f"{'job_id':<22} {'status':<10} {'stage':<18} topic")
    for job in jobs:
        print(f"{job['job_id']:<22} {job['status']:<10} {str(job['current_stage']):<18} {job['seed_topic']}")
    return 0


def cmd_analytics(_args: argparse.Namespace) -> int:
    """Show the feedback-loop state: priors, recorded outcomes, snapshots."""
    from app.analytics import build_analytics_store
    from app.core.config import get_config

    store = build_analytics_store(get_config())
    blended = store.blended_topic_priors()
    outcomes = store.latest_snapshots(limit=10)

    print("== topic priors (real analytics blended with job outcomes) ==")
    if not blended:
        print("  (nothing recorded yet - priors activate after the first completed job)")
    for topic, score in sorted(blended.items(), key=lambda item: -item[1])[:20]:
        print(f"  {score:0.3f}  {topic}")

    print("\n== recorded job outcomes (offline retention proxies) ==")
    import sqlite3

    with sqlite3.connect(store.db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT topic, profile, quality_score, quality_passed, duration_seconds, completed_at "
            "FROM job_outcomes ORDER BY completed_at DESC LIMIT 15"
        ).fetchall()
    if not rows:
        print("  (no completed jobs recorded yet)")
    for row in rows:
        status = "PASS" if row["quality_passed"] else "FAIL"
        print(
            f"  [{status}] q={row['quality_score']:.2f} {row['duration_seconds']:6.1f}s "
            f"{row['profile']:<6} {row['topic']}  ({row['completed_at'][:19]})"
        )

    print("\n== latest performance snapshots ==")
    if not outcomes:
        print("  (none yet - requires published videos and enabled analytics)")
    for snapshot in outcomes:
        print(f"  {snapshot.get('video_id', '?')}: views={snapshot.get('views', 0)} ctr={snapshot.get('ctr', 0):.3f}")
    return 0


def cmd_report(_args: argparse.Namespace) -> int:
    """Production report: jobs, formats, durations, quality, failures, feedback, disk.

    Everything shown is measured from real on-disk state (job store, outcome
    rows, filesystem). Proxy outcomes are labelled as proxies; real YouTube
    analytics only appear once publishing is enabled and data exists.
    """
    import json
    import shutil
    import sqlite3

    from app.agents import JobStore
    from app.analytics import build_analytics_store
    from app.core.enums import JobStatus
    from app.core.config import get_config

    config = get_config()
    store = JobStore(config.paths.jobs_db)
    jobs = store.list_jobs(limit=500)

    counts = {"COMPLETED": 0, "FAILED": 0, "RUNNING": 0, "PENDING": 0, "CANCELLED": 0}
    profiles: dict[str, int] = {}
    render_seconds: list[float] = []
    failures: list[str] = []
    resumable: list[str] = []

    for job in jobs:
        status = str(job["status"])
        counts[status] = counts.get(status, 0) + 1
        try:
            profile = json.loads(str(job.get("config") or "{}")).get("pipeline", {}).get("profile", "short")
        except (json.JSONDecodeError, AttributeError):
            profile = "short"
        profiles[profile] = profiles.get(profile, 0) + 1
        if status == JobStatus.COMPLETED.value:
            from datetime import datetime

            try:
                created = datetime.fromisoformat(str(job["created_at"]))
                finished = datetime.fromisoformat(str(job["finished_at"]))
                render_seconds.append(max(0.0, (finished - created).total_seconds()))
            except (ValueError, TypeError):
                pass
        if status == JobStatus.FAILED.value:
            error = str(job.get("error") or "unknown error")[:140]
            failures.append(f"{job['job_id']}: {error}")
        if status in (JobStatus.FAILED.value, JobStatus.RUNNING.value, JobStatus.PENDING.value):
            resumable.append(str(job["job_id"]))

    with sqlite3.connect(config.paths.jobs_db) as conn:
        rows = conn.execute(
            "SELECT job_id, stage, attempts FROM stages WHERE attempts > 1 ORDER BY attempts DESC LIMIT 10"
        ).fetchall()
        retried = [f"{job_id} {stage} x{attempts}" for job_id, stage, attempts in rows]

    analytics = build_analytics_store(config)
    with sqlite3.connect(analytics.db_path) as conn:
        outcome_rows = conn.execute(
            "SELECT quality_score, quality_passed, duration_seconds FROM job_outcomes "
            "ORDER BY completed_at DESC LIMIT 200"
        ).fetchall()
    output_seconds = [float(row[2]) for row in outcome_rows]
    quality_passed = sum(1 for row in outcome_rows if int(row[1]))
    quality_failed = len(outcome_rows) - quality_passed
    real_snapshots = len(analytics.latest_snapshots(limit=500))

    def _fmt(values: list[float]) -> str:
        if not values:
            return "n/a"
        total = sum(values)
        return f"avg {total / len(values):.0f}s, max {max(values):.0f}s, total {total / 60:.0f}m"

    usage = shutil.disk_usage(config.paths.data_root)

    print("=" * 72)
    print("PRODUCTION REPORT")
    print("=" * 72)
    print(f"jobs       : {len(jobs)} total | {counts['COMPLETED']} completed, "
          f"{counts['FAILED']} failed, {counts['RUNNING']} running/paused")
    print("profiles   : " + ", ".join(f"{name}={n}" for name, n in sorted(profiles.items())))
    print(f"quality    : {quality_passed} passed / {quality_failed} failed (completed jobs)")
    print(f"render wall: {_fmt(render_seconds)}")
    print(f"output len : {_fmt(output_seconds)}")
    print(f"feedback   : {len(outcome_rows)} proxy outcome(s) [internal quality proxies], "
          f"{real_snapshots} real analytics snapshot(s)")
    print(f"disk       : {usage.free / (1024**3):.1f}GB free of {usage.total / (1024**3):.1f}GB on {config.paths.data_root}")
    if retried:
        print("\nretried stages (attempts > 1):")
        for line in retried:
            print(f"  {line}")
    if failures:
        print(f"\nfailure reasons (latest {min(len(failures), 10)}):")
        for line in failures[:10]:
            print(f"  {line}")
    if resumable:
        print(f"\nresumable jobs ({len(resumable)}):")
        for job_id in resumable[:10]:
            print(f"  python main.py resume {job_id}")
    print("=" * 72)
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    """Register manually exported assets (Flow/Whisk etc.) with licence evidence.

    Flow and Whisk have no public API - this is the supported manual workflow:
    you export files from the UI, then register them here. Each asset is
    validated (readable, sane dimensions), copied under data/ingest/, and
    recorded in the manifest with licence + attribution so provenance is
    auditable end to end.
    """
    from app.visuals.ingested import ingest_root, ingest_asset

    config = get_config()
    config.paths.ensure()
    registered, failed = [], []
    for raw_path in args.paths:
        try:
            asset = ingest_asset(
                config,
                Path(raw_path),
                licence=args.license,
                attribution=args.attribution or "",
                title=args.title or "",
                source_note=args.source or "",
            )
            registered.append(asset)
        except Exception as exc:  # noqa: BLE001 - report per-file, keep batch going
            failed.append(f"{raw_path}: {exc}")
    for asset in registered:
        print(f"  OK    {asset.asset_id}  [{asset.kind}] {asset.license}  {asset.width}x{asset.height}  {asset.title}")
    for line in failed:
        print(f"  FAIL  {line}", file=sys.stderr)
    print(
        f"\n{len(registered)} registered, {len(failed)} refused. "
        f"Library: {ingest_root(config)}\n"
        f"Use it: YAF_IMAGE_PROVIDER=ingested (and YAF_VIDEO_PROVIDER=ingested for clips)."
    )
    return 0 if not failed else 1


def cmd_worker_export(args: argparse.Namespace) -> int:
    """Package a job's stage for a remote worker (Colab): context + assets + checksums."""
    from app.agents import JobStore, export_job_bundle
    from app.core.enums import Stage

    config = get_config()
    store = JobStore(config.paths.jobs_db)
    report = export_job_bundle(config, store, args.job_id, Stage(args.stage))
    print(f"bundle ready: {report.path}")
    print(f"  job={report.job_id} stage={report.stage} files={report.files}")
    print("Next: upload the bundle to your worker (e.g. Colab via Drive), run the")
    print("stage there, place outputs + results.json in outputs/, then run:")
    print(f"  python main.py worker-import {report.path} --job {report.job_id} --stage {report.stage}")
    return 0


def cmd_worker_import(args: argparse.Namespace) -> int:
    """Verify a worker bundle (checksums) and mark the stage completed locally."""
    from app.agents import JobStore, import_job_bundle
    from app.core.enums import Stage

    config = get_config()
    store = JobStore(config.paths.jobs_db)
    job_id, clips = import_job_bundle(config, store, Path(args.bundle), args.job_id, Stage(args.stage))
    print(f"imported {clips} clip(s) for {job_id}; stage {args.stage} marked COMPLETED")
    print(f"continue locally: python main.py resume {job_id}")
    return 0


def cmd_doctor(_args: argparse.Namespace) -> int:
    from app.bootstrap import ensure_providers

    ensure_providers()
    config = get_config()
    print(f"{'check':<28} {'state':<8} detail")
    print("-" * 78)

    def report(name: str, ok: bool, detail: str) -> None:
        print(f"{name:<28} {'OK' if ok else 'FAIL':<8} {detail}")

    import platform

    report("python", True, f"{platform.python_version()} on {platform.system()}")
    report("ffmpeg", *_ffmpeg_health())
    report("ffprobe", *_ffprobe_health())
    report("gpu", *_gpu_health())

    from app.core.providers.registry import available, describe

    for capability in Capability:
        chosen = getattr(config.providers, capability.value)
        names = available(capability)
        ok = chosen in names
        report(f"provider {capability.value}", ok, f"selected={chosen!r} available={','.join(names) or 'none'}")

    try:
        from app.video_generation import build_compute_backend

        compute = build_compute_backend(config.compute)
        caps = compute.capabilities()
        report("compute", not caps.gpu, f"{compute.provider.value}: {caps.notes}")
    except FactoryError as exc:
        report("compute", False, str(exc))

    for info in describe(Capability.VIDEO):
        if info.name in {"ltx", "hunyuan", "wan"}:
            print(f"{'  video backend ' + info.name:<28} {'PHASE2':<8} {info.description}")

    print("-" * 78)
    print(f"data dir: {config.paths.data_root}")
    print(f"jobs db : {config.paths.jobs_db}")
    print(f"config fingerprint: {config.fingerprint}")
    return 0


def cmd_providers(_args: argparse.Namespace) -> int:
    from app.bootstrap import ensure_providers
    from app.core.providers.registry import describe

    ensure_providers()
    print("Registered providers (capability -> implementations):")
    print()
    for capability in Capability:
        infos = describe(capability)
        selected = getattr(get_config().providers, capability.value)
        print(f"{capability.value:>12}:")
        for info in infos:
            marker = "*" if info.name == selected else " "
            print(f"  {marker} {info.name:<16} {info.description}")
        if not infos:
            print("  (none registered)")
    return 0


def cmd_mock_pipeline(args: argparse.Namespace) -> int:
    env = {
        "YAF_LLM_PROVIDER": "mock",
        "YAF_RESEARCH_PROVIDER": "mock",
        "YAF_TTS_PROVIDER": "mock",
        "YAF_IMAGE_PROVIDER": "mock",
        "YAF_VIDEO_PROVIDER": "mock",
        "YAF_MUSIC_PROVIDER": "mock",
        "YAF_PUBLISHING_PROVIDER": "mock",
        "YAF_ANALYTICS_PROVIDER": "mock",
    }
    profile = getattr(args, "profile", "") or ""
    if profile:
        env["YAF_PIPELINE_PROFILE"] = profile
    config = load_config(env=env, dotenv=False)
    set_config(config)
    args.topic = args.topic or "how AI video generation actually works"
    args.job_id = None
    args.name = "mock-pipeline"
    args.stop_after = ""
    return cmd_run(args)


def _print_summary(job_id: str, context, store) -> None:
    job = store.get_job(job_id)
    print()
    print("=" * 78)
    profile = get_config().pipeline.profile
    print(f"job {job_id}: {job['status']}  [profile: {profile}]")
    if context.final_video:
        info = context.final_video
        print(f"  video   : {info.path}")
        print(f"           {info.width}x{info.height} @ {info.fps}fps, {info.duration_seconds:.2f}s, "
              f"{info.video_codec}/{info.audio_codec}, {info.size_bytes / 1e6:.2f} MB")
    if context.narration:
        print(f"  audio   : {context.narration.audio_path} ({context.narration.duration_seconds:.2f}s)")
    if context.captions:
        print(f"  captions: {context.captions.srt_path} ({len(context.captions.cues)} cues)")
    if context.thumbnail:
        print(f"  thumb   : {context.thumbnail.path}")
    if context.music:
        print(f"  music   : {context.music.track_path} [{context.music.license.value}]")
    if context.metadata:
        print(f"  title   : {context.metadata.title}")
        print(f"  privacy : {context.metadata.privacy}")
    if context.quality:
        report = context.quality
        print(f"  quality : {'PASS' if report.passed else 'FAIL'} (score {report.score:.2f}, "
              f"{len(report.checks)} checks, {len(report.blockers)} blockers, {len(report.warnings)} warnings)")
    print(f"  renders : {get_config().paths.renders}")
    print("=" * 78)


def _ffmpeg_health() -> tuple[bool, str]:
    from app.core.ffmpeg import ffmpeg_path

    path = ffmpeg_path()
    if not path:
        return False, "not found - install ffmpeg or pip install imageio-ffmpeg"
    try:
        import subprocess

        out = subprocess.run([path, "-version"], capture_output=True, text=True, timeout=30, check=False)
        return True, out.stdout.splitlines()[0].strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return False, str(exc)


def _ffprobe_health() -> tuple[bool, str]:
    from app.core.ffmpeg import ffprobe_path

    path = ffprobe_path()
    return (bool(path), path or "not found")


def _gpu_health() -> tuple[bool, str]:
    from app.video_generation.compute import _nvidia_smi

    count, vram = _nvidia_smi()
    if count:
        return True, f"{count} GPU(s), {vram}GB VRAM"
    return False, "no NVIDIA GPU (expected in Phase 1; CPU-only pipeline)"


def _run_auto_batch(args: argparse.Namespace) -> tuple[int, int]:
    """One discover -> select -> produce batch; returns (ok, total)."""
    from app.agents import JobStore
    from app.agents.auto import run_auto_topics, select_auto_topics

    config = get_config()
    store = JobStore(config.paths.jobs_db)
    topics = select_auto_topics(
        config,
        store,
        count=args.count,
        window_days=args.window_days,
    )
    if not topics:
        print("no topics selected (feeds unreachable and nothing new to cover)")
        return 0, 0
    print("selected topics:")
    for topic in topics:
        print(f"  [{topic.source:>9}] {topic.topic}")
        print(f"              {topic.rationale}")
    print()
    results = run_auto_topics(config, store, topics)
    succeeded = 0
    for job_id, topic, context in results:
        if context is not None:
            succeeded += 1
            print(f"  done: {job_id} <- {topic}")
        else:
            print(f"  FAILED: {job_id} <- {topic} (see: python main.py status {job_id})")
    return succeeded, len(results)


def cmd_auto(args: argparse.Namespace) -> int:
    """Fully autonomous run: discover topics, select the best, produce videos.

    ``--repeat N`` runs N batches with a pause between them: each batch
    re-discovers (fresh scan, novelty-filtered against everything already
    produced) and its outcomes compound into the next batch's ranking priors.
    """
    import time

    config = get_config()
    if args.stop_after:
        config.pipeline.stop_after = args.stop_after
    config.paths.ensure()

    repeat = max(1, getattr(args, "repeat", 1) or 1)
    sleep_seconds = max(0, getattr(args, "sleep_minutes", 0) or 0) * 60
    total_ok = 0
    total_jobs = 0
    for batch in range(1, repeat + 1):
        if repeat > 1:
            print(f"\n===== auto batch {batch}/{repeat} =====")
        try:
            ok, produced = _run_auto_batch(args)
        except KeyboardInterrupt:
            print(f"\ninterrupted after batch {batch}; {total_ok}/{total_jobs} jobs completed so far")
            return 0 if total_ok else 130
        total_ok += ok
        total_jobs += produced
        if batch < repeat and sleep_seconds:
            print(f"\nsleeping {sleep_seconds // 60}m before batch {batch + 1} (Ctrl-C to stop)")
            try:
                time.sleep(sleep_seconds)
            except KeyboardInterrupt:
                print(f"\nstopped before batch {batch + 1}; {total_ok}/{total_jobs} jobs completed")
                return 0 if total_ok else 130
    if total_jobs == 0:
        return 1
    print(f"\n{total_ok}/{total_jobs} auto jobs completed across {repeat} batch(es)")
    return 0 if total_ok else 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="main.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run a new pipeline job")
    run.add_argument("--topic", required=True, help="seed topic for discovery")
    run.add_argument("--name", default="short", help="job name label")
    run.add_argument("--job-id", default=None, help="reuse an existing job id")
    run.add_argument("--stop-after", default="", help="stop after the named stage (see providers)")
    run.add_argument("--profile", default="", choices=["", "short", "long"], help="content profile")
    run.set_defaults(func=cmd_run)

    resume = sub.add_parser("resume", help="resume a failed/interrupted job")
    resume.add_argument("job_id")
    resume.set_defaults(func=cmd_resume)

    discover = sub.add_parser("discover", help="scan free feeds and rank seed topics")
    discover.add_argument("--window-days", type=int, default=7)
    discover.add_argument("--limit", type=int, default=10)
    discover.add_argument("--json", action="store_true")
    discover.set_defaults(func=cmd_discover)

    auto = sub.add_parser(
        "auto",
        help="fully autonomous: discover topics, pick the best, produce videos",
    )
    auto.add_argument("--count", type=int, default=2, help="how many topics to produce per batch")
    auto.add_argument("--window-days", type=int, default=7)
    auto.add_argument("--stop-after", default="", help="stop after the named stage")
    auto.add_argument("--profile", default="", choices=["", "short", "long"], help="content profile")
    auto.add_argument("--repeat", type=int, default=1, help="run N batches (re-discovering each time)")
    auto.add_argument("--sleep-minutes", type=int, default=0, help="pause between repeated batches")
    auto.set_defaults(func=cmd_auto)

    status = sub.add_parser("status", help="show job(s) and stage states")
    status.add_argument("job_id", nargs="?", default=None)
    status.add_argument("--limit", type=int, default=25)
    status.set_defaults(func=cmd_status)

    doctor = sub.add_parser("doctor", help="environment and provider health report")
    doctor.set_defaults(func=cmd_doctor)

    providers = sub.add_parser("providers", help="list registered providers")
    providers.set_defaults(func=cmd_providers)

    analytics_cmd = sub.add_parser("analytics", help="show feedback-loop state (priors, outcomes)")
    analytics_cmd.set_defaults(func=cmd_analytics)

    report_cmd = sub.add_parser("report", help="production report: jobs, quality, durations, disk")
    report_cmd.set_defaults(func=cmd_report)

    ingest = sub.add_parser(
        "ingest",
        help="register manually exported assets (Flow/Whisk) with licence evidence",
    )
    ingest.add_argument("paths", nargs="+", help="image/video files to register")
    ingest.add_argument("--license", required=True,
                        help="cc0 | public_domain | cc_by | permitted (evidence is mandatory)")
    ingest.add_argument("--attribution", default="", help="required for cc_by")
    ingest.add_argument("--title", default="", help="human-readable asset title")
    ingest.add_argument("--source", default="", help="where it came from (e.g. 'Flow export 2026-10-10')")
    ingest.set_defaults(func=cmd_ingest)

    worker_export = sub.add_parser("worker-export", help="package a job stage for a remote worker (Colab)")
    worker_export.add_argument("job_id")
    worker_export.add_argument("--stage", default="video_generation")
    worker_export.set_defaults(func=cmd_worker_export)

    worker_import = sub.add_parser("worker-import", help="verify a worker bundle and mark the stage completed")
    worker_import.add_argument("bundle")
    worker_import.add_argument("--job", dest="job_id", required=True)
    worker_import.add_argument("--stage", default="video_generation")
    worker_import.set_defaults(func=cmd_worker_import)

    mock = sub.add_parser("mock-pipeline", help="run the offline end-to-end demo")
    mock.add_argument("--topic", default=None)
    mock.add_argument("--profile", default="", choices=["", "short", "long"], help="content profile")
    mock.set_defaults(func=cmd_mock_pipeline)

    return parser


def main(argv: list[str] | None = None) -> int:
    import os

    args_ns = build_parser().parse_args(argv)
    profile = getattr(args_ns, "profile", "") or ""
    if profile:
        os.environ["YAF_PIPELINE_PROFILE"] = profile
    config = load_config()
    configure_logging(level=config.app.log_level, fmt=config.app.log_format)
    set_config(config)
    try:
        return int(args_ns.func(args_ns) or 0)
    except FactoryError as exc:
        _logger.error("command failed", extra={"error": str(exc), "type": type(exc).__name__})
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())