"""Configuration schema, validation, XDG path helpers, and TOML loading for Scribe."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
import os
import tomllib


class ConfigError(ValueError):
    """Raised when configuration values are invalid."""

    def __init__(self, key: str, message: str) -> None:
        self.key = key
        super().__init__(f"Invalid config key '{key}': {message}")


def xdg_config_home() -> Path:
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")


def xdg_data_home() -> Path:
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")


def xdg_state_home() -> Path:
    return Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state")


def xdg_runtime_dir() -> Path:
    env = os.environ.get("XDG_RUNTIME_DIR")
    if env:
        return Path(env)
    return Path("/tmp") / f"scribe-runtime-{os.getuid()}"


def default_config_path() -> Path:
    return xdg_config_home() / "scribe" / "config.toml"


def default_socket_path() -> Path:
    return xdg_runtime_dir() / "scribe" / "scribe.sock"


def default_db_path() -> Path:
    return xdg_data_home() / "scribe" / "scribe.db"


def default_log_path() -> Path:
    return xdg_state_home() / "scribe" / "scribe.jsonl"


def _expand_path(raw: str | Path) -> Path:
    return Path(os.path.expandvars(str(raw))).expanduser()


@dataclass
class PathsConfig:
    inbox: Path = field(default_factory=lambda: _expand_path("~/scribe/inbox"))
    output: Path = field(default_factory=lambda: _expand_path("~/scribe/output"))
    archive: Path = field(default_factory=lambda: _expand_path("~/scribe/archive"))
    vault: Path | None = field(default_factory=lambda: _expand_path("~/Notes/Voice"))
    database: Path = field(default_factory=default_db_path)
    socket: Path = field(default_factory=default_socket_path)
    log_file: Path = field(default_factory=default_log_path)

    @property
    def inbox_voice(self) -> Path:
        return self.inbox / "voice"

    @property
    def inbox_video(self) -> Path:
        return self.inbox / "video"

    @property
    def inbox_srt_to_md(self) -> Path:
        return self.inbox / "srt_to_md"

    @property
    def inbox_md_to_srt(self) -> Path:
        return self.inbox / "md_to_srt"

    @property
    def inbox_rejected(self) -> Path:
        return self.inbox / "_rejected"

    @property
    def output_convert(self) -> Path:
        return self.output / "convert"

    @property
    def output_voice(self) -> Path:
        return self.output / "voice"

    @property
    def output_video(self) -> Path:
        return self.output / "video"


@dataclass
class WatchConfig:
    stable_seconds: float = 5.0
    poll_fallback: bool = True
    poll_interval_seconds: float = 1.0
    archive_on_success: bool = True


@dataclass
class WhisperConfig:
    model: str = "large-v3"
    device: str = "auto"  # auto | cuda | cpu
    compute_type: str = "int8_float16"  # float16 | int8_float16 | int8 | float32
    vad_filter: bool = True
    vad_min_silence_ms: int = 500
    vad_threshold: float = 0.5
    condition_on_previous_text: bool = False
    language: str = "auto"
    idle_unload_seconds: int = 300
    cache_dir: Path | None = None


@dataclass
class LLMConfig:
    endpoint: str = "http://localhost:11434"
    model: str = "llama3.1:8b"
    timeout_seconds: int = 300
    context_token_budget: int = 6000
    prompt_template: Path = field(
        default_factory=lambda: _expand_path("~/.config/scribe/prompts/voice.md")
    )
    include_raw_transcript: bool = True
    max_retries: int = 3
    retry_backoff_seconds: float = 2.0


@dataclass
class SubtitlesConfig:
    max_chars_per_line: int = 42
    max_lines: int = 2
    min_duration_seconds: float = 1.0
    max_duration_seconds: float = 7.0
    max_cps: float = 20.0
    min_gap_ms: int = 80
    translate_to: str = ""
    audio_track: int | None = None
    prefer_language: str = ""
    line_ending: str = "lf"  # lf | crlf
    emit_script_md: bool = False
    mux_mkv: bool = False
    drop_hallucinations: bool = True
    translation_batch_size: int = 12


@dataclass
class ConcurrencyConfig:
    gpu_jobs: int = 1
    llm_jobs: int = 1
    cpu_jobs: int = 2
    vram_budget_mb: int = 6000
    whisper_vram_estimate_mb: int = 3200
    llm_vram_estimate_mb: int = 4000


@dataclass
class TuiConfig:
    theme: str = "catppuccin-mocha"  # catppuccin-mocha | catppuccin-latte | catppuccin-frappe | catppuccin-macchiato
    nerd_font: bool = True
    animations: str = "full"  # full | reduced | off
    animation_fps: int = 30
    startup_splash: bool = False
    keybindings: dict[str, str] = field(default_factory=dict)


@dataclass
class LoggingConfig:
    level: str = "INFO"
    log_transcript_content: bool = False
    max_bytes: int = 10 * 1024 * 1024
    backup_count: int = 5
    output_file_mode: int | None = None  # None -> follow process umask


@dataclass
class MetricsConfig:
    prometheus_enabled: bool = False
    prometheus_host: str = "127.0.0.1"
    prometheus_port: int = 9187
    ipc_rate_hz: float = 2.0


@dataclass
class ScribeConfig:
    paths: PathsConfig = field(default_factory=PathsConfig)
    watch: WatchConfig = field(default_factory=WatchConfig)
    whisper: WhisperConfig = field(default_factory=WhisperConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    subtitles: SubtitlesConfig = field(default_factory=SubtitlesConfig)
    concurrency: ConcurrencyConfig = field(default_factory=ConcurrencyConfig)
    tui: TuiConfig = field(default_factory=TuiConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    metrics: MetricsConfig = field(default_factory=MetricsConfig)
    warnings: list[str] = field(default_factory=list)


_VALID_SECTIONS = {
    "paths",
    "watch",
    "whisper",
    "llm",
    "subtitles",
    "concurrency",
    "tui",
    "logging",
    "metrics",
}

_VALID_DEVICES = {"auto", "cuda", "cpu"}
_VALID_COMPUTE_TYPES = {"float16", "int8_float16", "int8", "float32"}
_VALID_THEMES = {
    "catppuccin-mocha",
    "catppuccin-latte",
    "catppuccin-frappe",
    "catppuccin-macchiato",
}
_VALID_ANIMATIONS = {"full", "reduced", "off"}
_VALID_LINE_ENDINGS = {"lf", "crlf"}
_VALID_LOG_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}

_LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}


def is_loopback_url(url: str) -> bool:
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    return host in _LOOPBACK_HOSTS


def _check_type(key: str, val: Any, expected: type | tuple[type, ...], label: str) -> Any:
    if isinstance(val, bool) and expected in (int, float, (int, float)):
        raise ConfigError(key, f"expected {label}, got bool")
    if not isinstance(val, expected):
        raise ConfigError(key, f"expected {label}, got {type(val).__name__}")
    return val


def _warn_unknown_keys(
    section_name: str, data: dict[str, Any], allowed: set[str], warnings: list[str]
) -> None:
    for k in sorted(data.keys()):
        if k not in allowed:
            warnings.append(f"Unknown config key '{section_name}.{k}' (ignored)")


def validate_and_build_config(raw: dict[str, Any]) -> ScribeConfig:
    """Validate a raw parsed TOML dict and produce a ScribeConfig with warnings."""
    cfg = ScribeConfig()
    warnings: list[str] = []

    for section in sorted(raw.keys()):
        if section not in _VALID_SECTIONS:
            warnings.append(f"Unknown config section '[{section}]' (ignored)")

    # [paths]
    if "paths" in raw:
        sec = _check_type("paths", raw["paths"], dict, "table")
        _warn_unknown_keys(
            "paths",
            sec,
            {"inbox", "output", "archive", "vault", "database", "socket", "log_file"},
            warnings,
        )
        for field_name in ("inbox", "output", "archive", "database", "socket", "log_file"):
            if field_name in sec:
                v = _check_type(f"paths.{field_name}", sec[field_name], str, "string")
                if not v.strip():
                    raise ConfigError(f"paths.{field_name}", "must not be empty")
                setattr(cfg.paths, field_name, _expand_path(v))
        if "vault" in sec:
            v = _check_type("paths.vault", sec["vault"], str, "string")
            cfg.paths.vault = _expand_path(v) if v.strip() else None

    # [watch]
    if "watch" in raw:
        sec = _check_type("watch", raw["watch"], dict, "table")
        _warn_unknown_keys(
            "watch",
            sec,
            {"stable_seconds", "poll_fallback", "poll_interval_seconds", "archive_on_success"},
            warnings,
        )
        if "stable_seconds" in sec:
            v = _check_type("watch.stable_seconds", sec["stable_seconds"], (int, float), "number")
            if v < 0:
                raise ConfigError("watch.stable_seconds", "must be >= 0")
            cfg.watch.stable_seconds = float(v)
        if "poll_fallback" in sec:
            cfg.watch.poll_fallback = _check_type(
                "watch.poll_fallback", sec["poll_fallback"], bool, "boolean"
            )
        if "poll_interval_seconds" in sec:
            v = _check_type(
                "watch.poll_interval_seconds", sec["poll_interval_seconds"], (int, float), "number"
            )
            if v <= 0:
                raise ConfigError("watch.poll_interval_seconds", "must be > 0")
            cfg.watch.poll_interval_seconds = float(v)
        if "archive_on_success" in sec:
            cfg.watch.archive_on_success = _check_type(
                "watch.archive_on_success", sec["archive_on_success"], bool, "boolean"
            )

    # [whisper]
    if "whisper" in raw:
        sec = _check_type("whisper", raw["whisper"], dict, "table")
        _warn_unknown_keys(
            "whisper",
            sec,
            {
                "model",
                "device",
                "compute_type",
                "vad_filter",
                "vad_min_silence_ms",
                "vad_threshold",
                "condition_on_previous_text",
                "language",
                "idle_unload_seconds",
                "cache_dir",
            },
            warnings,
        )
        if "model" in sec:
            v = _check_type("whisper.model", sec["model"], str, "string")
            if not v.strip():
                raise ConfigError("whisper.model", "must not be empty")
            cfg.whisper.model = v.strip()
        if "device" in sec:
            v = _check_type("whisper.device", sec["device"], str, "string")
            if v not in _VALID_DEVICES:
                raise ConfigError(
                    "whisper.device", f"must be one of {sorted(_VALID_DEVICES)}"
                )
            cfg.whisper.device = v
        if "compute_type" in sec:
            v = _check_type("whisper.compute_type", sec["compute_type"], str, "string")
            if v not in _VALID_COMPUTE_TYPES:
                raise ConfigError(
                    "whisper.compute_type", f"must be one of {sorted(_VALID_COMPUTE_TYPES)}"
                )
            cfg.whisper.compute_type = v
        if "vad_filter" in sec:
            cfg.whisper.vad_filter = _check_type(
                "whisper.vad_filter", sec["vad_filter"], bool, "boolean"
            )
        if "vad_min_silence_ms" in sec:
            v = _check_type("whisper.vad_min_silence_ms", sec["vad_min_silence_ms"], int, "int")
            if v < 0:
                raise ConfigError("whisper.vad_min_silence_ms", "must be >= 0")
            cfg.whisper.vad_min_silence_ms = v
        if "vad_threshold" in sec:
            v = _check_type("whisper.vad_threshold", sec["vad_threshold"], (int, float), "number")
            if not (0.0 <= float(v) <= 1.0):
                raise ConfigError("whisper.vad_threshold", "must be between 0.0 and 1.0")
            cfg.whisper.vad_threshold = float(v)
        if "condition_on_previous_text" in sec:
            cfg.whisper.condition_on_previous_text = _check_type(
                "whisper.condition_on_previous_text",
                sec["condition_on_previous_text"],
                bool,
                "boolean",
            )
        if "language" in sec:
            cfg.whisper.language = _check_type("whisper.language", sec["language"], str, "string").strip() or "auto"
        if "idle_unload_seconds" in sec:
            v = _check_type("whisper.idle_unload_seconds", sec["idle_unload_seconds"], int, "int")
            if v < 0:
                raise ConfigError("whisper.idle_unload_seconds", "must be >= 0")
            cfg.whisper.idle_unload_seconds = v
        if "cache_dir" in sec:
            v = _check_type("whisper.cache_dir", sec["cache_dir"], str, "string")
            cfg.whisper.cache_dir = _expand_path(v) if v.strip() else None

    # [llm]
    if "llm" in raw:
        sec = _check_type("llm", raw["llm"], dict, "table")
        _warn_unknown_keys(
            "llm",
            sec,
            {
                "endpoint",
                "model",
                "timeout_seconds",
                "context_token_budget",
                "prompt_template",
                "include_raw_transcript",
                "max_retries",
                "retry_backoff_seconds",
            },
            warnings,
        )
        if "endpoint" in sec:
            v = _check_type("llm.endpoint", sec["endpoint"], str, "string").strip()
            parsed = urlparse(v)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                raise ConfigError("llm.endpoint", "must be a valid http(s) URL")
            cfg.llm.endpoint = v.rstrip("/")
        if "model" in sec:
            v = _check_type("llm.model", sec["model"], str, "string").strip()
            if not v:
                raise ConfigError("llm.model", "must not be empty")
            cfg.llm.model = v
        if "timeout_seconds" in sec:
            v = _check_type("llm.timeout_seconds", sec["timeout_seconds"], int, "int")
            if v <= 0:
                raise ConfigError("llm.timeout_seconds", "must be > 0")
            cfg.llm.timeout_seconds = v
        if "context_token_budget" in sec:
            v = _check_type("llm.context_token_budget", sec["context_token_budget"], int, "int")
            if v < 256:
                raise ConfigError("llm.context_token_budget", "must be >= 256")
            cfg.llm.context_token_budget = v
        if "prompt_template" in sec:
            v = _check_type("llm.prompt_template", sec["prompt_template"], str, "string")
            cfg.llm.prompt_template = _expand_path(v)
        if "include_raw_transcript" in sec:
            cfg.llm.include_raw_transcript = _check_type(
                "llm.include_raw_transcript", sec["include_raw_transcript"], bool, "boolean"
            )
        if "max_retries" in sec:
            v = _check_type("llm.max_retries", sec["max_retries"], int, "int")
            if v < 1:
                raise ConfigError("llm.max_retries", "must be >= 1")
            cfg.llm.max_retries = v
        if "retry_backoff_seconds" in sec:
            v = _check_type(
                "llm.retry_backoff_seconds", sec["retry_backoff_seconds"], (int, float), "number"
            )
            if v < 0:
                raise ConfigError("llm.retry_backoff_seconds", "must be >= 0")
            cfg.llm.retry_backoff_seconds = float(v)

    # [subtitles]
    if "subtitles" in raw:
        sec = _check_type("subtitles", raw["subtitles"], dict, "table")
        _warn_unknown_keys(
            "subtitles",
            sec,
            {
                "max_chars_per_line",
                "max_lines",
                "min_duration_seconds",
                "max_duration_seconds",
                "max_cps",
                "min_gap_ms",
                "translate_to",
                "audio_track",
                "prefer_language",
                "line_ending",
                "emit_script_md",
                "mux_mkv",
                "drop_hallucinations",
                "translation_batch_size",
            },
            warnings,
        )
        if "max_chars_per_line" in sec:
            v = _check_type("subtitles.max_chars_per_line", sec["max_chars_per_line"], int, "int")
            if v < 10:
                raise ConfigError("subtitles.max_chars_per_line", "must be >= 10")
            cfg.subtitles.max_chars_per_line = v
        if "max_lines" in sec:
            v = _check_type("subtitles.max_lines", sec["max_lines"], int, "int")
            if v < 1 or v > 4:
                raise ConfigError("subtitles.max_lines", "must be between 1 and 4")
            cfg.subtitles.max_lines = v
        if "min_duration_seconds" in sec:
            v = _check_type(
                "subtitles.min_duration_seconds", sec["min_duration_seconds"], (int, float), "number"
            )
            if v <= 0:
                raise ConfigError("subtitles.min_duration_seconds", "must be > 0")
            cfg.subtitles.min_duration_seconds = float(v)
        if "max_duration_seconds" in sec:
            v = _check_type(
                "subtitles.max_duration_seconds", sec["max_duration_seconds"], (int, float), "number"
            )
            if v <= 0:
                raise ConfigError("subtitles.max_duration_seconds", "must be > 0")
            cfg.subtitles.max_duration_seconds = float(v)
        if cfg.subtitles.min_duration_seconds >= cfg.subtitles.max_duration_seconds:
            raise ConfigError(
                "subtitles.min_duration_seconds",
                "must be strictly less than subtitles.max_duration_seconds",
            )
        if "max_cps" in sec:
            v = _check_type("subtitles.max_cps", sec["max_cps"], (int, float), "number")
            if v <= 0:
                raise ConfigError("subtitles.max_cps", "must be > 0")
            cfg.subtitles.max_cps = float(v)
        if "min_gap_ms" in sec:
            v = _check_type("subtitles.min_gap_ms", sec["min_gap_ms"], int, "int")
            if v < 0:
                raise ConfigError("subtitles.min_gap_ms", "must be >= 0")
            cfg.subtitles.min_gap_ms = v
        if "translate_to" in sec:
            cfg.subtitles.translate_to = _check_type(
                "subtitles.translate_to", sec["translate_to"], str, "string"
            ).strip()
        if "audio_track" in sec:
            v = _check_type("subtitles.audio_track", sec["audio_track"], int, "int")
            if v < 0:
                raise ConfigError("subtitles.audio_track", "must be >= 0")
            cfg.subtitles.audio_track = v
        if "prefer_language" in sec:
            cfg.subtitles.prefer_language = _check_type(
                "subtitles.prefer_language", sec["prefer_language"], str, "string"
            ).strip()
        if "line_ending" in sec:
            v = _check_type("subtitles.line_ending", sec["line_ending"], str, "string").lower()
            if v not in _VALID_LINE_ENDINGS:
                raise ConfigError(
                    "subtitles.line_ending", f"must be one of {sorted(_VALID_LINE_ENDINGS)}"
                )
            cfg.subtitles.line_ending = v
        if "emit_script_md" in sec:
            cfg.subtitles.emit_script_md = _check_type(
                "subtitles.emit_script_md", sec["emit_script_md"], bool, "boolean"
            )
        if "mux_mkv" in sec:
            cfg.subtitles.mux_mkv = _check_type("subtitles.mux_mkv", sec["mux_mkv"], bool, "boolean")
        if "drop_hallucinations" in sec:
            cfg.subtitles.drop_hallucinations = _check_type(
                "subtitles.drop_hallucinations", sec["drop_hallucinations"], bool, "boolean"
            )
        if "translation_batch_size" in sec:
            v = _check_type(
                "subtitles.translation_batch_size", sec["translation_batch_size"], int, "int"
            )
            if v < 1:
                raise ConfigError("subtitles.translation_batch_size", "must be >= 1")
            cfg.subtitles.translation_batch_size = v

    # [concurrency]
    if "concurrency" in raw:
        sec = _check_type("concurrency", raw["concurrency"], dict, "table")
        _warn_unknown_keys(
            "concurrency",
            sec,
            {
                "gpu_jobs",
                "llm_jobs",
                "cpu_jobs",
                "vram_budget_mb",
                "whisper_vram_estimate_mb",
                "llm_vram_estimate_mb",
            },
            warnings,
        )
        for key in (
            "gpu_jobs",
            "llm_jobs",
            "cpu_jobs",
            "vram_budget_mb",
            "whisper_vram_estimate_mb",
            "llm_vram_estimate_mb",
        ):
            if key in sec:
                v = _check_type(f"concurrency.{key}", sec[key], int, "int")
                if v < 1:
                    raise ConfigError(f"concurrency.{key}", "must be >= 1")
                setattr(cfg.concurrency, key, v)

    # [tui]
    if "tui" in raw:
        sec = _check_type("tui", raw["tui"], dict, "table")
        _warn_unknown_keys(
            "tui",
            sec,
            {"theme", "nerd_font", "animations", "animation_fps", "startup_splash", "keybindings"},
            warnings,
        )
        if "theme" in sec:
            v = _check_type("tui.theme", sec["theme"], str, "string")
            if v not in _VALID_THEMES:
                raise ConfigError("tui.theme", f"must be one of {sorted(_VALID_THEMES)}")
            cfg.tui.theme = v
        if "nerd_font" in sec:
            cfg.tui.nerd_font = _check_type("tui.nerd_font", sec["nerd_font"], bool, "boolean")
        if "animations" in sec:
            v = _check_type("tui.animations", sec["animations"], str, "string")
            if v not in _VALID_ANIMATIONS:
                raise ConfigError(
                    "tui.animations", f"must be one of {sorted(_VALID_ANIMATIONS)}"
                )
            cfg.tui.animations = v
        if "animation_fps" in sec:
            v = _check_type("tui.animation_fps", sec["animation_fps"], int, "int")
            if not (10 <= v <= 60):
                raise ConfigError("tui.animation_fps", "must be between 10 and 60")
            cfg.tui.animation_fps = v
        if "startup_splash" in sec:
            cfg.tui.startup_splash = _check_type(
                "tui.startup_splash", sec["startup_splash"], bool, "boolean"
            )
        if "keybindings" in sec:
            kb = _check_type("tui.keybindings", sec["keybindings"], dict, "table")
            for action, key_str in kb.items():
                _check_type(f"tui.keybindings.{action}", key_str, str, "string")
            cfg.tui.keybindings = dict(kb)

    # [logging]
    if "logging" in raw:
        sec = _check_type("logging", raw["logging"], dict, "table")
        _warn_unknown_keys(
            "logging",
            sec,
            {"level", "log_transcript_content", "max_bytes", "backup_count", "output_file_mode"},
            warnings,
        )
        if "level" in sec:
            v = _check_type("logging.level", sec["level"], str, "string").upper()
            if v not in _VALID_LOG_LEVELS:
                raise ConfigError("logging.level", f"must be one of {sorted(_VALID_LOG_LEVELS)}")
            cfg.logging.level = v
        if "log_transcript_content" in sec:
            cfg.logging.log_transcript_content = _check_type(
                "logging.log_transcript_content", sec["log_transcript_content"], bool, "boolean"
            )
        if "max_bytes" in sec:
            v = _check_type("logging.max_bytes", sec["max_bytes"], int, "int")
            if v < 1024:
                raise ConfigError("logging.max_bytes", "must be >= 1024")
            cfg.logging.max_bytes = v
        if "backup_count" in sec:
            v = _check_type("logging.backup_count", sec["backup_count"], int, "int")
            if v < 0:
                raise ConfigError("logging.backup_count", "must be >= 0")
            cfg.logging.backup_count = v
        if "output_file_mode" in sec:
            v = _check_type("logging.output_file_mode", sec["output_file_mode"], str, "octal string")
            try:
                cfg.logging.output_file_mode = int(v, 8)
            except ValueError as exc:
                raise ConfigError("logging.output_file_mode", "must be octal string like '0644'") from exc

    # [metrics]
    if "metrics" in raw:
        sec = _check_type("metrics", raw["metrics"], dict, "table")
        _warn_unknown_keys(
            "metrics",
            sec,
            {"prometheus_enabled", "prometheus_host", "prometheus_port", "ipc_rate_hz"},
            warnings,
        )
        if "prometheus_enabled" in sec:
            cfg.metrics.prometheus_enabled = _check_type(
                "metrics.prometheus_enabled", sec["prometheus_enabled"], bool, "boolean"
            )
        if "prometheus_host" in sec:
            cfg.metrics.prometheus_host = _check_type(
                "metrics.prometheus_host", sec["prometheus_host"], str, "string"
            )
        if "prometheus_port" in sec:
            v = _check_type("metrics.prometheus_port", sec["prometheus_port"], int, "int")
            if not (1 <= v <= 65535):
                raise ConfigError("metrics.prometheus_port", "must be between 1 and 65535")
            cfg.metrics.prometheus_port = v
        if "ipc_rate_hz" in sec:
            v = _check_type("metrics.ipc_rate_hz", sec["ipc_rate_hz"], (int, float), "number")
            if not (0.2 <= float(v) <= 10.0):
                raise ConfigError("metrics.ipc_rate_hz", "must be between 0.2 and 10.0")
            cfg.metrics.ipc_rate_hz = float(v)

    # SEC-06: warn if Ollama endpoint is non-loopback
    if not is_loopback_url(cfg.llm.endpoint):
        warnings.append(
            f"SECURITY WARNING (SEC-06): llm.endpoint '{cfg.llm.endpoint}' is non-loopback; "
            "audio-derived transcript text will leave this machine."
        )

    cfg.warnings = warnings
    return cfg


def load_config(path: Path | str | None = None) -> ScribeConfig:
    """Load and validate Scribe configuration from TOML, falling back to defaults if absent."""
    cfg_path = _expand_path(path) if path is not None else default_config_path()
    if not cfg_path.exists():
        if path is not None:
            raise FileNotFoundError(f"Config file not found: {cfg_path}")
        return validate_and_build_config({})

    text = cfg_path.read_text(encoding="utf-8")
    try:
        raw = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError("config.toml", f"TOML syntax error: {exc}") from exc

    return validate_and_build_config(raw)


def generate_default_config_toml() -> str:
    """Return a documented default config.toml matching SRS §5.6."""
    return """[paths]
inbox = "~/scribe/inbox"
output = "~/scribe/output"
archive = "~/scribe/archive"
vault = "~/Notes/Voice"

[watch]
stable_seconds = 5
poll_fallback = true
archive_on_success = true

[whisper]
model = "large-v3"
device = "auto"
compute_type = "int8_float16"
vad_filter = true
language = "auto"
idle_unload_seconds = 300

[llm]
endpoint = "http://localhost:11434"
model = "llama3.1:8b"
timeout_seconds = 300
context_token_budget = 6000
prompt_template = "~/.config/scribe/prompts/voice.md"
include_raw_transcript = true

[subtitles]
max_chars_per_line = 42
max_lines = 2
max_cps = 20
min_duration_seconds = 1.0
max_duration_seconds = 7.0
min_gap_ms = 80
translate_to = ""
line_ending = "lf"
emit_script_md = false
mux_mkv = false
drop_hallucinations = true

[concurrency]
gpu_jobs = 1
llm_jobs = 1
cpu_jobs = 2
vram_budget_mb = 6000

[tui]
theme = "catppuccin-mocha"
nerd_font = true
animations = "full"
animation_fps = 30
startup_splash = false

[logging]
level = "INFO"
log_transcript_content = false

[metrics]
prometheus_enabled = false
ipc_rate_hz = 2.0
"""
