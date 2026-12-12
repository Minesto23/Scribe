"""Scribe CLI entrypoint matching SRS §5.5 (IF-05, IF-06, SEC-01)."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence
import argparse
import os
import shutil
import subprocess
import sys

from scribe.backends.base import DependencyMissingError
from scribe.backends.ollama import DEFAULT_VOICE_PROMPT, OllamaBackend
from scribe.backends.whisper import FasterWhisperBackend
from scribe.config import (
    ConfigError,
    ScribeConfig,
    default_config_path,
    generate_default_config_toml,
    load_config,
)
from scribe.daemon.daemon import ScribeDaemon
from scribe.ipc.client import IPCClient, IPCError
from scribe.media.ffmpeg import AUDIO_EXTENSIONS, VIDEO_EXTENSIONS, MediaError, probe_media
from scribe.pipeline.processor import JobProcessor
from scribe.queue.models import JobMode, JobState
from scribe.queue.store import JobStore
from scribe.subtitles.converter import ConversionError, convert_file
from scribe.tui.app import ScribeTuiApp
from scribe.utils.fs import atomic_write_text, compute_fast_fingerprint
from scribe.version import __version__

# Exact exit codes per IF-05
EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_DEP_MISSING = 3
EXIT_VALIDATION = 4
EXIT_PARTIAL = 5


def _load_cfg_safe(config_arg: str | None) -> tuple[ScribeConfig | None, int]:
    try:
        cfg = load_config(config_arg)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return None, EXIT_ERROR
    except ConfigError as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return None, EXIT_ERROR
    for w in cfg.warnings:
        print(f"Warning: {w}", file=sys.stderr)
    return cfg, EXIT_OK


def _cmd_tui(args: argparse.Namespace) -> int:
    cfg, rc = _load_cfg_safe(args.config)
    if cfg is None:
        return rc
    app = ScribeTuiApp(cfg, no_animations=bool(args.no_animations))
    return app.run()


def _cmd_daemon(args: argparse.Namespace) -> int:
    cfg, rc = _load_cfg_safe(args.config)
    if cfg is None:
        return rc
    cfg_path = Path(args.config).expanduser() if args.config else default_config_path()
    daemon = ScribeDaemon(cfg, config_path=cfg_path, install_signals=True)
    try:
        daemon.run_forever()
    except RuntimeError as exc:
        print(f"Daemon error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    return EXIT_OK


def _detect_mode(path: Path, explicit: str | None) -> JobMode:
    if explicit:
        return JobMode(explicit)
    ext = path.suffix.lower()
    if ext == ".srt":
        return JobMode.SRT_TO_MD
    if ext in {".md", ".markdown"}:
        return JobMode.MD_TO_SRT
    try:
        info = probe_media(path)
        if info.has_video:
            return JobMode.VIDEO
        if info.has_audio:
            return JobMode.VOICE
    except (MediaError, FileNotFoundError):
        pass
    if ext in VIDEO_EXTENSIONS:
        return JobMode.VIDEO
    if ext in AUDIO_EXTENSIONS:
        return JobMode.VOICE
    raise ValueError(f"Unable to determine mode for '{path.name}'; specify --mode voice|video")


def _cmd_run(args: argparse.Namespace) -> int:
    cfg, rc = _load_cfg_safe(args.config)
    if cfg is None:
        return rc
    source = Path(args.file).expanduser()
    if not source.exists():
        print(f"Error: File not found: {source}", file=sys.stderr)
        return EXIT_ERROR

    try:
        mode = _detect_mode(source, args.mode)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EXIT_USAGE

    store = JobStore(cfg.paths.database)
    whisper = FasterWhisperBackend(cfg.whisper)
    llm = OllamaBackend(cfg.llm)
    processor = JobProcessor(cfg, store, whisper, llm, archive_enabled=False)
    try:
        fast_hash = compute_fast_fingerprint(source)
        job, created = store.enqueue(
            source,
            mode,
            fast_hash=fast_hash,
            language=args.lang or cfg.whisper.language,
            model=args.model or cfg.whisper.model,
            translate_to=args.translate_to or "",
            no_llm=bool(args.no_llm),
            output_dir=str(Path(args.out).expanduser()) if args.out else "",
            force=bool(args.force),
        )
        if not created and job.state == JobState.DONE:
            print(f"Already processed (use --force to reprocess): {', '.join(job.output_paths)}")
            return EXIT_OK

        res = processor.process_job(job.id, archive_override=False)
        for w in res.warnings:
            print(f"Warning: {w}", file=sys.stderr)

        if res.partial:
            print(
                f"Partial success (transcript saved, LLM failed): {', '.join(str(p) for p in res.outputs)}",
                file=sys.stderr,
            )
            return EXIT_PARTIAL
        if res.job.state == JobState.DONE:
            for out_p in res.outputs:
                print(out_p)
            return EXIT_OK

        err_msg = res.job.error or "Unknown failure"
        print(f"Error: {err_msg}", file=sys.stderr)
        if "not installed" in err_msg or "not found in PATH" in err_msg:
            return EXIT_DEP_MISSING
        return EXIT_ERROR
    except DependencyMissingError as exc:
        print(f"Missing dependency: {exc}", file=sys.stderr)
        return EXIT_DEP_MISSING
    finally:
        whisper.unload()
        store.close()


def _cmd_convert(args: argparse.Namespace) -> int:
    src = Path(args.input).expanduser()
    if not src.exists():
        print(f"Error: Input file not found: {src}", file=sys.stderr)
        return EXIT_ERROR

    ext = src.suffix.lower()
    if ext == ".srt":
        default_out = src.with_suffix(".md")
    elif ext in {".md", ".markdown"}:
        default_out = src.with_suffix(".srt")
    else:
        print(f"Error: Unsupported file extension '{ext}' (expected .srt or .md)", file=sys.stderr)
        return EXIT_USAGE

    dst = Path(args.output).expanduser() if args.output else default_out
    try:
        res = convert_file(
            src,
            dst,
            annotate=bool(args.annotate),
            sort=bool(args.sort),
            line_ending=args.line_ending,
            include_frontmatter=bool(args.frontmatter),
        )
    except ConversionError as exc:
        for issue in exc.issues:
            print(issue.format_human(), file=sys.stderr)
        return EXIT_VALIDATION
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EXIT_ERROR

    for warn in res.warnings:
        print(warn.format_human(), file=sys.stderr)
    print(f"Converted {len(res.cues)} cues -> {dst}")
    return EXIT_OK


def _ipc_call(cfg: ScribeConfig, method: str, params: dict | None = None) -> tuple[dict | None, int]:
    client = IPCClient(cfg.paths.socket)
    try:
        client.connect(subscribe=False)
        res = client.call(method, params or {})
        return res, EXIT_OK
    except OSError:
        print(
            f"Error: Cannot connect to Scribe daemon at {cfg.paths.socket}. "
            "Start it with `scribe daemon`.",
            file=sys.stderr,
        )
        return None, EXIT_ERROR
    except IPCError as exc:
        print(f"Daemon error: {exc}", file=sys.stderr)
        return None, EXIT_ERROR
    finally:
        client.close()


def _cmd_status(args: argparse.Namespace) -> int:
    cfg, rc = _load_cfg_safe(args.config)
    if cfg is None:
        return rc
    res, code = _ipc_call(cfg, "status")
    if res is None:
        return code
    m = res.get("metrics") or {}
    print(f"Scribe Daemon v{res.get('version')} [{res.get('status')}]")
    print(f"  Whisper model : {res.get('whisper_model')} (loaded={res.get('whisper_loaded')})")
    print(f"  LLM model     : {res.get('llm_model')} ({res.get('llm_endpoint')})")
    print(f"  Queue depth   : {res.get('queue_depth')} (active={len(res.get('active_job_ids', []))})")
    print(f"  CPU / RAM     : {m.get('cpu_percent', 0)}% / {m.get('ram_used_mb', 0):.0f}/{m.get('ram_total_mb', 0):.0f} MB")
    if m.get("gpu_available"):
        print(f"  GPU VRAM      : {m.get('vram_used_mb', 0):.0f}/{m.get('vram_total_mb', 0):.0f} MB")
    return EXIT_OK


def _cmd_queue(args: argparse.Namespace) -> int:
    cfg, rc = _load_cfg_safe(args.config)
    if cfg is None:
        return rc
    params = {"state": args.state.upper()} if args.state else {}
    res, code = _ipc_call(cfg, "list_jobs", params)
    if res is None:
        return code
    jobs = res.get("jobs") or []
    if not jobs:
        print("Queue is empty.")
        return EXIT_OK
    for j in jobs:
        pct = int(round(float(j.get("progress", 0.0)) * 100))
        name = Path(str(j.get("source_path", ""))).name
        print(f"{j['id']}  [{j['state']:12s}]  {pct:3d}%  ({j['mode']:9s})  {name}")
    return EXIT_OK


def _cmd_daemon_action(args: argparse.Namespace, method: str, params: dict | None = None) -> int:
    cfg, rc = _load_cfg_safe(args.config)
    if cfg is None:
        return rc
    res, code = _ipc_call(cfg, method, params)
    if res is None:
        return code
    print(f"{method}: OK ({res})")
    return EXIT_OK


def _cmd_config(args: argparse.Namespace) -> int:
    cfg_path = Path(args.config).expanduser() if args.config else default_config_path()
    if args.config_action == "init":
        if cfg_path.exists() and not args.force:
            print(f"Config already exists at {cfg_path} (use --force to overwrite)", file=sys.stderr)
            return EXIT_ERROR
        atomic_write_text(cfg_path, generate_default_config_toml())
        prompt_path = cfg_path.parent / "prompts" / "voice.md"
        if not prompt_path.exists() or args.force:
            atomic_write_text(prompt_path, DEFAULT_VOICE_PROMPT)
        print(f"Initialized Scribe config at {cfg_path}")
        return EXIT_OK

    # config check
    cfg, rc = _load_cfg_safe(str(cfg_path) if cfg_path.exists() else args.config)
    if cfg is None:
        return rc
    print(f"Configuration OK ({cfg_path if cfg_path.exists() else 'defaults'}).")
    return EXIT_OK


def _find_cached_whisper_models(cache_dir: Path | None) -> list[str]:
    roots: list[Path] = []
    if cache_dir:
        roots.append(cache_dir)
    hf_home = Path(os.environ.get("HF_HOME") or (Path.home() / ".cache" / "huggingface"))
    roots.append(hf_home / "hub")
    found: list[str] = []
    for root in roots:
        if not root.exists():
            continue
        for entry in root.iterdir():
            if "faster-whisper" in entry.name.lower() or "whisper" in entry.name.lower():
                found.append(entry.name)
    return sorted(set(found))


def _cmd_doctor(args: argparse.Namespace) -> int:
    """Validate deps, GPU, cached models, Ollama, and writable paths with actionable fixes (IF-06)."""
    cfg, rc = _load_cfg_safe(args.config)
    if cfg is None:
        return rc

    missing_required = False
    print(f"Scribe Doctor v{__version__}")
    print("=" * 48)

    # 1. ffmpeg & ffprobe (required)
    for tool in ("ffmpeg", "ffprobe"):
        path = shutil.which(tool)
        if path:
            ver = subprocess.run([tool, "-version"], capture_output=True, text=True, check=False)
            first = ver.stdout.splitlines()[0] if ver.stdout else path
            print(f"[OK]   {tool:15s}: {first}")
        else:
            missing_required = True
            print(f"[FAIL] {tool:15s}: not found in PATH -> Install ffmpeg 5.0+ via your package manager.")

    # 2. mkvmerge (optional)
    mkv = shutil.which("mkvmerge")
    if mkv:
        print(f"[OK]   {'mkvmerge':15s}: {mkv} (optional MKV muxing available)")
    else:
        print(f"[INFO] {'mkvmerge':15s}: not installed (optional; install mkvtoolnix to enable MKV muxing)")

    # 3. GPU / CUDA
    nv = shutil.which("nvidia-smi")
    if nv:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        )
        gpu_info = proc.stdout.strip().splitlines()[0] if proc.stdout.strip() else "detected"
        print(f"[OK]   {'NVIDIA GPU':15s}: {gpu_info}")
    else:
        print(f"[INFO] {'NVIDIA GPU':15s}: nvidia-smi not found (CPU int8 path will be used)")

    # 4. faster-whisper & cached models
    try:
        import faster_whisper  # type: ignore[import-not-found]

        print(f"[OK]   {'faster-whisper':15s}: v{getattr(faster_whisper, '__version__', 'installed')}")
    except ImportError:
        missing_required = True
        print(
            f"[FAIL] {'faster-whisper':15s}: not installed -> "
            "Run: pip install 'scribe-media[whisper]'"
        )

    cached = _find_cached_whisper_models(cfg.whisper.cache_dir)
    if cached:
        print(f"[OK]   {'Whisper cache':15s}: {len(cached)} cached model(s) ({', '.join(cached[:3])})")
    else:
        print(
            f"[WARN] {'Whisper cache':15s}: no local models found -> "
            f"Run: scribe models pull {cfg.whisper.model}"
        )

    # 5. Ollama reachability & model presence
    ollama = OllamaBackend(cfg.llm)
    reachable, models, present, err = ollama.check_health()
    if reachable:
        if present:
            print(f"[OK]   {'Ollama':15s}: reachable at {cfg.llm.endpoint} (model '{cfg.llm.model}' ready)")
        else:
            print(
                f"[WARN] {'Ollama':15s}: reachable ({len(models)} models), "
                f"but '{cfg.llm.model}' not pulled -> Run: ollama pull {cfg.llm.model}"
            )
    else:
        print(
            f"[WARN] {'Ollama':15s}: unreachable at {cfg.llm.endpoint} ({err}) -> "
            "Start Ollama with `ollama serve` (optional for --no-llm / SRT-only workflows)"
        )

    # 6. Path writability
    check_paths = [
        ("inbox", cfg.paths.inbox),
        ("output", cfg.paths.output),
        ("archive", cfg.paths.archive),
        ("database dir", cfg.paths.database.parent),
        ("socket dir", cfg.paths.socket.parent),
        ("log dir", cfg.paths.log_file.parent),
    ]
    if cfg.paths.vault is not None:
        check_paths.append(("vault", cfg.paths.vault))

    for label, path in check_paths:
        probe = path
        while not probe.exists() and probe.parent != probe:
            probe = probe.parent
        writable = os.access(probe, os.W_OK)
        if writable:
            print(f"[OK]   {f'path:{label}':15s}: {path} (writable)")
        else:
            missing_required = True
            print(f"[FAIL] {f'path:{label}':15s}: {path} is NOT writable -> Fix permissions or update config.toml")

    return EXIT_DEP_MISSING if missing_required else EXIT_OK


def _cmd_models(args: argparse.Namespace) -> int:
    cfg, rc = _load_cfg_safe(args.config)
    if cfg is None:
        return rc
    if args.models_action == "list":
        cached = _find_cached_whisper_models(cfg.whisper.cache_dir)
        if not cached:
            print(f"No locally cached Whisper models found. Pull one with: scribe models pull {cfg.whisper.model}")
        else:
            for item in cached:
                print(item)
        return EXIT_OK

    # models pull
    target = args.model or cfg.whisper.model
    backend = FasterWhisperBackend(cfg.whisper)
    try:
        path = backend.pull_model(target)
    except DependencyMissingError as exc:
        print(f"Missing dependency: {exc}", file=sys.stderr)
        return EXIT_DEP_MISSING
    except Exception as exc:
        print(f"Failed to pull model '{target}': {exc}", file=sys.stderr)
        return EXIT_ERROR
    print(f"Downloaded Whisper model '{target}' to {path}")
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scribe",
        description="Scribe — Local Audio/Video Transcription, Summarization & Subtitle Engine",
    )
    parser.add_argument("--version", action="version", version=f"scribe {__version__}")

    sub = parser.add_subparsers(dest="command")

    # scribe tui
    p_tui = sub.add_parser("tui", help="Launch Catppuccin Mocha TUI dashboard")
    p_tui.add_argument("--config", help="Path to config.toml")
    p_tui.add_argument("--no-animations", action="store_true", help="Disable all TUI animations")

    # scribe daemon
    p_daemon = sub.add_parser("daemon", help="Run background watcher & worker daemon")
    p_daemon.add_argument("--config", help="Path to config.toml")

    # scribe run
    p_run = sub.add_parser("run", help="One-shot process a file without requiring the daemon")
    p_run.add_argument("file", help="Audio, video, SRT, or MD file to process")
    p_run.add_argument("--mode", choices=["voice", "video", "srt_to_md", "md_to_srt"], help="Processing mode")
    p_run.add_argument("--lang", help="Source language ISO code (or 'auto')")
    p_run.add_argument("--model", help="Whisper model size override")
    p_run.add_argument("--no-llm", action="store_true", help="Skip LLM summarization/translation")
    p_run.add_argument("--translate-to", help="Target language code for subtitle translation")
    p_run.add_argument("--out", help="Output directory override")
    p_run.add_argument("--force", action="store_true", help="Reprocess even if content hash already DONE")
    p_run.add_argument("--config", help="Path to config.toml")

    # scribe convert
    p_conv = sub.add_parser("convert", help="Bidirectional lossless SRT <-> MD converter")
    p_conv.add_argument("input", help="Input .srt or .md file")
    p_conv.add_argument("-o", "--output", help="Output file path")
    p_conv.add_argument("--annotate", action="store_true", help="Add trailing ' · #N' cue numbers to MD headers")
    p_conv.add_argument("--sort", action="store_true", help="Sort non-monotonic cues by start timestamp")
    p_conv.add_argument("--frontmatter", action="store_true", help="Emit YAML frontmatter when converting SRT->MD")
    p_conv.add_argument("--line-ending", choices=["lf", "crlf"], default="lf", help="SRT line ending style")

    # Daemon IPC commands
    for name, help_txt in [
        ("status", "Show daemon status and resource metrics"),
        ("pause", "Pause daemon job dispatch"),
        ("resume", "Resume daemon job dispatch"),
    ]:
        p = sub.add_parser(name, help=help_txt)
        p.add_argument("--config", help="Path to config.toml")

    p_q = sub.add_parser("queue", help="List daemon jobs")
    p_q.add_argument("--state", help="Filter by job state")
    p_q.add_argument("--config", help="Path to config.toml")

    p_cancel = sub.add_parser("cancel", help="Cancel a job by ID")
    p_cancel.add_argument("id", help="Job ID")
    p_cancel.add_argument("--config", help="Path to config.toml")

    p_retry = sub.add_parser("retry", help="Retry a failed job by ID")
    p_retry.add_argument("id", help="Job ID")
    p_retry.add_argument("--config", help="Path to config.toml")

    # scribe config
    p_cfg = sub.add_parser("config", help="Inspect or initialize config.toml")
    p_cfg.add_argument("config_action", choices=["check", "init"])
    p_cfg.add_argument("--config", help="Path to config.toml")
    p_cfg.add_argument("--force", action="store_true", help="Overwrite existing config on init")

    # scribe doctor
    p_doc = sub.add_parser("doctor", help="Validate dependencies, GPU, models, Ollama, and paths")
    p_doc.add_argument("--config", help="Path to config.toml")

    # scribe models
    p_mod = sub.add_parser("models", help="Manage local offline Whisper model cache")
    p_mod.add_argument("models_action", choices=["pull", "list"])
    p_mod.add_argument("model", nargs="?", help="Model name to pull (e.g. large-v3, medium, small)")
    p_mod.add_argument("--config", help="Path to config.toml")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else EXIT_USAGE
        return code

    if not args.command:
        parser.print_help()
        return EXIT_USAGE

    if args.command == "tui":
        return _cmd_tui(args)
    if args.command == "daemon":
        return _cmd_daemon(args)
    if args.command == "run":
        return _cmd_run(args)
    if args.command == "convert":
        return _cmd_convert(args)
    if args.command == "status":
        return _cmd_status(args)
    if args.command == "queue":
        return _cmd_queue(args)
    if args.command == "cancel":
        return _cmd_daemon_action(args, "cancel", {"job_id": args.id})
    if args.command == "retry":
        return _cmd_daemon_action(args, "retry", {"job_id": args.id})
    if args.command == "pause":
        return _cmd_daemon_action(args, "pause")
    if args.command == "resume":
        return _cmd_daemon_action(args, "resume")
    if args.command == "config":
        return _cmd_config(args)
    if args.command == "doctor":
        return _cmd_doctor(args)
    if args.command == "models":
        return _cmd_models(args)

    return EXIT_USAGE


if __name__ == "__main__":
    sys.exit(main())
