# Scribe

**Local-First Audio/Video Transcription, Summarization & Subtitle Engine (Daemon + TUI)**

Scribe is a self-hosted, 100% offline media processing engine built around `faster-whisper`, `ffmpeg`, and local `Ollama` LLMs. Drop voice notes or videos into watched folders (such as Syncthing directories or your Obsidian vault pipeline), process files one-shot from the CLI, edit subtitles losslessly as Markdown, and monitor everything live from a Catppuccin Mocha Terminal UI.

```text
 inbox/* ──► Watcher (inotify + poll) ──► Job Queue (SQLite WAL) ──► Worker Pool ──► output/ + archive/
                                                   ▲                      │
                                                   │ IPC (Unix socket)    ├─ ffmpeg / ffprobe / mkvmerge
                                              TUI / CLI client            ├─ faster-whisper (offline)
                                                                          └─ Ollama (localhost HTTP)
```

---

## Table of Contents

1. [Key Features](#key-features)
2. [Requirements](#requirements)
3. [Installation](#installation)
4. [First-Time Setup](#first-time-setup)
5. [How to Use Scribe](#how-to-use-scribe)
   - [1. Background Watcher Daemon](#1-background-watcher-daemon)
   - [2. Catppuccin Mocha TUI Dashboard](#2-catppuccin-mocha-tui-dashboard)
   - [3. One-Shot CLI Processing](#3-one-shot-cli-processing)
   - [4. Lossless SRT ↔ MD Conversion](#4-lossless-srt--md-conversion)
   - [5. Managing Jobs & Daemon Control](#5-managing-jobs--daemon-control)
6. [Output Formats](#output-formats)
7. [Configuration Reference](#configuration-reference)
8. [CLI Exit Codes](#cli-exit-codes)
9. [Deployment (systemd & Docker)](#deployment-systemd--docker)
10. [Privacy & Security](#privacy--security)
11. [Development & Testing](#development--testing)

---

## Key Features

- **Automated Folder Watcher**: Watches `inbox/voice`, `inbox/video`, `inbox/srt_to_md`, and `inbox/md_to_srt` via Linux `inotify` (with polling fallback for network/sync filesystems), waits for files to stabilize before queuing, ignores temporary sync files (`.syncthing.*`, `*.part`, `*.tmp`), deduplicates by SHA-256 hash, moves unsupported extensions to `inbox/_rejected/`, and safely archives processed sources to `archive/YYYY-MM/`.
- **Voice Notes → Structured Markdown**: Transcribes `.m4a`, `.ogg`, `.wav`, `.mp3`, `.flac`, and `.opus` with language auto-detection, cleans filler words, extracts key points and `- [ ]` action items via local Ollama (with automatic chunking for long recordings), writes YAML frontmatter + collapsible raw transcript, and saves `transcript_only` gracefully if Ollama is offline.
- **Video → Broadcast-Ready Subtitles**: Extracts 16 kHz mono WAV from `.mp4`, `.mkv`, `.webm`, `.mov`, and `.avi` (with multi-track language selection), runs VAD-filtered Whisper with word-level timestamps, applies hallucination guards, formats cues (`≤ 42` chars/line, `≤ 2` lines, `1–7 s`, `≤ 20` CPS, `≥ 80 ms` gap, zero overlaps), supports batched LLM translation with context, and optionally muxes into a new `.mkv` via `mkvmerge`.
- **Lossless SRT ↔ MD Converter**: Converts subtitles to clean human-editable Markdown sections (`### [HH:MM:SS,mmm --> HH:MM:SS,mmm]`) and back to valid `.srt` with line-numbered validation, automatic encoding detection (UTF-8, UTF-8-BOM, UTF-16, Latin-1), HTML tag preservation (`<i>`, `<b>`), and guaranteed round-trip fidelity.
- **Crash-Safe Persistent Queue**: SQLite in WAL mode with stage checkpointing (retrying a failed summarization skips re-transcribing), exponential backoff for transient errors, VRAM budget scheduling, atomic writes (`temp + fsync + rename`), and automatic in-flight job recovery after crashes.
- **Catppuccin Mocha TUI**: Reactive terminal dashboard with a single-tick 30 FPS animation scheduler, braille spinners, eased sub-cell progress bars, typewriter transcript streaming, DEC 2026 synchronized output, `$EDITOR` suspend/restore, 80×24 compact layout, `full`/`reduced`/`off` motion controls, and an optional Textual adapter.

---

## Requirements

| Component | Requirement | Notes |
| --- | --- | --- |
| **OS** | Linux (x86-64) | macOS CPU best-effort |
| **Python** | 3.11+ | Tested on 3.11–3.14 |
| **ffmpeg / ffprobe** | 5.0+ | Required for all audio/video jobs |
| **faster-whisper** | 1.0+ | Required for transcription (`pip install '.[whisper]'`) |
| **Ollama** | Optional | Required for voice summarization and subtitle translation |
| **mkvmerge** | Optional | Required only when `subtitles.mux_mkv = true` |
| **Hardware** | 8 GB RAM min | NVIDIA GPU with ≥ 6 GB VRAM recommended for `large-v3` + LLM |

---

## Installation

### Recommended: Virtual Environment with All Extras

```bash
git clone <your-repo-url> Scribe
cd Scribe

python3 -m venv .venv
source .venv/bin/activate

# Install core + Whisper + Textual TUI + psutil metrics
pip install -e ".[all]"
```

### Selective Optional Extras

You can also install only the extras you need:

```bash
pip install -e .                  # Core CLI, daemon, watcher, SRT<->MD converter, native TUI
pip install -e ".[whisper]"       # Add faster-whisper transcription engine
pip install -e ".[tui]"           # Add Textual + Rich TUI adapter
pip install -e ".[metrics]"       # Add psutil system metrics
pip install -e ".[dev]"           # Add pytest & coverage tools
```

### Running Without Installing (Zero-Dependency Mode)

Core features (SRT↔MD conversion, config management, daemon/IPC, and the built-in native ANSI TUI) run directly from source using only the Python standard library:

```bash
PYTHONPATH=src python3 -m scribe --help
```

---

## First-Time Setup

### 1. Initialize Configuration and Prompt Template

```bash
scribe config init
```

This creates:
- `~/.config/scribe/config.toml` — full documented configuration
- `~/.config/scribe/prompts/voice.md` — customizable LLM summarization prompt

Validate your configuration at any time:

```bash
scribe config check
```

### 2. Run Diagnostics (`scribe doctor`)

```bash
scribe doctor
```

`scribe doctor` checks `ffmpeg`, `ffprobe`, `mkvmerge`, NVIDIA GPU availability, `faster-whisper`, locally cached Whisper models, Ollama reachability/models, and read/write permissions for all configured directories — printing actionable fixes for anything missing.

### 3. Download Models for Offline Operation

Because Scribe enforces strict offline mode (`HF_HUB_OFFLINE=1`) during normal runs, explicitly pull your desired models once beforehand:

```bash
# Download a Whisper model to your local cache (e.g., small, medium, large-v3)
scribe models pull large-v3

# Verify cached Whisper models
scribe models list

# Pull a local Ollama model for summarization / translation
ollama pull llama3.1:8b
```

---

## How to Use Scribe

Scribe supports three operating modes depending on your workflow.

### 1. Background Watcher Daemon

Start the headless daemon:

```bash
scribe daemon
# Or with a custom config file:
scribe daemon --config /path/to/config.toml
```

On startup, Scribe creates and watches the following directory tree under `paths.inbox` (default `~/scribe/inbox`):

```text
~/scribe/
├── inbox/
│   ├── voice/        # Drop .m4a .ogg .wav .mp3 .flac .opus -> Markdown notes
│   ├── video/        # Drop .mp4 .mkv .webm .mov .avi       -> .srt subtitles (+ optional .md / .mkv)
│   ├── srt_to_md/    # Drop .srt files                      -> output/convert/*.md
│   ├── md_to_srt/    # Drop .md files                       -> output/convert/*.srt
│   └── _rejected/    # Unsupported file types are safely moved here (never deleted)
├── output/
│   ├── voice/        # Timestamped Markdown notes (also copied to paths.vault if configured)
│   ├── video/        # <basename>.<lang>.srt files
│   └── convert/      # Converted .md / .srt files
└── archive/
    └── YYYY-MM/      # Successfully processed originals (collision-safe, never overwritten)
```

**Typical Syncthing Workflow:**
Point a Syncthing folder on your phone to `~/scribe/inbox/voice` and set `paths.vault = "~/Notes/Voice"` in `config.toml`. Record a voice memo on your phone; once sync finishes and the file remains unchanged for `watch.stable_seconds` (default 5 s), Scribe transcribes, summarizes, writes the note straight into your vault, and archives the original audio.

**Hot-Reloading Config:**
Send `SIGHUP` to reload runtime settings without restarting the daemon:

```bash
pkill -HUP -f "scribe daemon"
```

---

### 2. Catppuccin Mocha TUI Dashboard

Launch the interactive terminal UI:

```bash
scribe tui

# Disable all animations (static indicators such as [ 42% ]):
scribe tui --no-animations
# Or via environment variable:
SCRIBE_NO_ANIM=1 scribe tui
```

If no daemon is currently running, the TUI automatically starts one in the background. When you press `q` to quit, it asks whether to stop the daemon it started (it will never stop a daemon that was already running externally).

#### TUI Layout
- **Header**: Daemon status (`ACTIVE` / `PAUSED` / `DISCONNECTED`), active Whisper & Ollama models, live CPU & GPU VRAM gauges, queue depth, and active motion mode.
- **Left Sidebar**: Grouped tree of `inbox/`, `processing/`, and `output/` with color-and-text status badges (`[QUEUED]`, `[TRANSCRIBING]`, `[SUMMARIZING]`, `[TRANSLATING]`, `[DONE]`, `[ERROR]`, `[CANCELLED]`).
- **Main Viewport (4 Tabs)**:
  1. `1:Transcript` — live typewriter transcript stream & eased sub-cell progress bar
  2. `2:Markdown` — syntax-highlighted Markdown preview of completed voice notes
  3. `3:SRT/MD Cues` — side-by-side cue viewer with line-numbered validation markers
  4. `4:Job Log` — per-job transition and warning history
- **Footer**: Contextual keybinding hints and status notifications.

#### TUI Keybindings

| Key | Action |
| --- | --- |
| `j` / `k` or `↓` / `↑` | Navigate sidebar items or scroll viewport |
| `Tab` or `h` / `l` or `←` / `→` | Switch focus between sidebar and viewport |
| `1` – `4` | Switch viewport tab (Transcript / Markdown / Cues / Log) |
| `a` | Enqueue a new audio or video file |
| `c` | Convert an `.srt` or `.md` file |
| `m` | Switch active Whisper model |
| `p` | Pause / Resume daemon job dispatch |
| `x` | Cancel selected job (terminates active subprocess & cleans temp files) |
| `r` | Retry failed job (reuses saved transcription checkpoint!) |
| `e` | Open selected file in `$EDITOR` (suspends & restores TUI cleanly) |
| `/` | Filter sidebar items live |
| `?` | Toggle full keybinding help overlay |
| `q` | Quit TUI |

*Keybindings can be remapped under `[tui.keybindings]` in `config.toml`. Available palettes: `catppuccin-mocha` (default), `catppuccin-latte`, `catppuccin-frappe`, and `catppuccin-macchiato`.*

---

### 3. One-Shot CLI Processing

Process a single file directly without running the daemon:

```bash
# Voice note -> Markdown summary + raw transcript
scribe run recording.m4a --mode voice

# Voice note without Ollama (transcript only)
scribe run recording.m4a --mode voice --no-llm --out ./notes

# Video -> synchronized .srt subtitles with explicit language & model
scribe run movie.mkv --mode video --lang en --model medium

# Video -> transcribe and translate subtitles to Spanish
scribe run lecture.mp4 --mode video --translate-to es --out ./subs

# Force reprocessing even if this file hash was already processed
scribe run recording.m4a --force
```

If `--mode` is omitted, Scribe inspects the file with `ffprobe` (not just the file extension) to determine whether it is audio or video.

---

### 4. Lossless SRT ↔ MD Conversion

Edit subtitles comfortably in any Markdown editor and rebuild a clean, renumbered `.srt`:

```bash
# Convert SRT to Markdown
scribe convert film.en.srt -o film.en.md

# Include visual cue numbers (` · #N`) and YAML frontmatter (ignored on reverse conversion)
scribe convert film.en.srt -o film.en.md --annotate --frontmatter

# Convert edited Markdown back to valid SRT
scribe convert film.en.md -o film.en.edited.srt

# Automatically sort out-of-order cues and use Windows CRLF line endings
scribe convert film.en.md -o film.en.edited.srt --sort --line-ending crlf
```

#### Scribe Markdown Subtitle Format

```markdown
### [00:01:12,400 --> 00:01:15,850]
<i>Dialogue line one.</i>
Dialogue line two (optional).

### [00:01:16,000 --> 00:01:18,200]
Next cue.
```

- **Errors block writing (exit code `4`)**: malformed `###` headers, malformed timestamps, `end <= start`, non-monotonic start times (unless `--sort` is passed).
- **Warnings allow writing**: overlapping cues, empty cue text, internal blank lines (auto-joined with a space), stray preamble before the first header.

---

### 5. Managing Jobs & Daemon Control

Talk to a running daemon from any shell:

```bash
scribe status                  # Daemon state, loaded models, CPU/RAM/VRAM, queue depth
scribe queue                   # List all jobs with state and progress
scribe queue --state ERROR     # Filter jobs by state
scribe pause                   # Pause dispatching new jobs
scribe resume                  # Resume dispatching jobs
scribe cancel <job_id>         # Cancel queued or running job
scribe retry <job_id>          # Retry a failed job (skips completed stages via checkpoint)
```

---

## Output Formats

### Voice Note Markdown (`YYYY-MM-DD_HHMM_<slug>.md`)

```markdown
---
date: 2026-12-12T09:41:00
duration: "00:03:27"
source_file: "note.m4a"
source_sha256: <sha256>
language: en
language_confidence: 0.98
whisper_model: large-v3
compute_type: int8_float16
llm_model: llama3.1:8b
status: complete
error: null
tags: [voice-note]
scribe_version: 2.0.0
---

## Summary
Concise cleaned summary...

## Key Points
- Main takeaway one.

## Action Items
- [ ] Follow-up task.

<details>
<summary>Raw Transcript</summary>

Full unmodified transcript text...
</details>
```

> **Resilience when Ollama is down:** If Ollama is unreachable or times out, Scribe still writes the Markdown file with `status: transcript_only` and the error message in frontmatter, preserves the transcription checkpoint in SQLite, keeps the source file unarchived, and marks the job retryable. Once Ollama is back, `scribe retry <id>` (or automatic backoff retry) finishes the summary without re-running Whisper.

### Video Subtitles (`<basename>.<lang>.srt`)

Named with the ISO language code (e.g., `film.en.srt` or `film.es.srt`) so media players like `mpv` and VLC load subtitles automatically. Enable `subtitles.emit_script_md = true` to also generate a readable `.md` script, or `subtitles.mux_mkv = true` to mux subtitles into a brand-new `.subtitled.mkv` without touching the original video.

---

## Configuration Reference

Default location: `~/.config/scribe/config.toml` (see [`config/config.example.toml`](config/config.example.toml) for a complete template).

```toml
[paths]
inbox = "~/scribe/inbox"
output = "~/scribe/output"
archive = "~/scribe/archive"
vault = "~/Notes/Voice"          # Leave "" to write voice notes only to output/voice

[watch]
stable_seconds = 5               # Wait for unchanged size + mtime before queuing
poll_fallback = true             # Ensures compatibility with Syncthing / NFS / SMB
archive_on_success = true        # Move completed sources to archive/YYYY-MM/

[whisper]
model = "large-v3"               # tiny | base | small | medium | large-v3
device = "auto"                  # auto | cuda | cpu
compute_type = "int8_float16"    # Automatic fallback: int8_float16 -> float16 -> int8 -> float32
vad_filter = true
language = "auto"
idle_unload_seconds = 300        # Unload model from VRAM/RAM when idle

[llm]
endpoint = "http://localhost:11434"
model = "llama3.1:8b"
timeout_seconds = 300
context_token_budget = 6000      # Automatically chunks long transcripts above budget
prompt_template = "~/.config/scribe/prompts/voice.md"
include_raw_transcript = true

[subtitles]
max_chars_per_line = 42
max_lines = 2
max_cps = 20
min_duration_seconds = 1.0
max_duration_seconds = 7.0
min_gap_ms = 80
translate_to = ""                # e.g. "es", "fr", "de"
line_ending = "lf"               # lf | crlf
emit_script_md = false
mux_mkv = false
drop_hallucinations = true

[concurrency]
gpu_jobs = 1
llm_jobs = 1
cpu_jobs = 2
vram_budget_mb = 6000            # Prevents concurrent Whisper + LLM VRAM overload

[tui]
theme = "catppuccin-mocha"       # catppuccin-mocha | catppuccin-latte | catppuccin-frappe | catppuccin-macchiato
nerd_font = true                 # Set false for pure ASCII icons
animations = "full"              # full | reduced | off
animation_fps = 30               # 10..60 (auto-degrades to reduced over SSH, TERM=dumb, or slow frames)
startup_splash = false

[logging]
level = "INFO"
log_transcript_content = false   # Transcripts redacted from logs by default

[metrics]
prometheus_enabled = false       # Optional local /metrics endpoint (127.0.0.1:9187)
ipc_rate_hz = 2.0
```

---

## CLI Exit Codes

| Code | Meaning |
| --- | --- |
| `0` | Success |
| `1` | General error (I/O, daemon unreachable, config invalid, processing failure) |
| `2` | Usage / argument error |
| `3` | Required dependency missing (`ffmpeg`, `ffprobe`, `faster-whisper`, or unwritable path) |
| `4` | Subtitle validation error during `scribe convert` |
| `5` | Partial success (`scribe run` saved `transcript_only`, but LLM summarization failed) |

---

## Deployment (systemd & Docker)

### systemd User Service (Linux)

```bash
mkdir -p ~/.config/systemd/user
cp deploy/scribe.service ~/.config/systemd/user/scribe.service
systemctl --user daemon-reload
systemctl --user enable --now scribe.service

# Check status and logs
systemctl --user status scribe.service
journalctl --user -u scribe.service -f
```

### Docker Compose (with NVIDIA GPU Passthrough)

```bash
mkdir -p data/inbox data/output data/archive
docker compose up -d --build
```

See [`Dockerfile`](Dockerfile) and [`docker-compose.yml`](docker-compose.yml) to customize volume mounts or GPU device reservations.

---

## Privacy & Security

- **Offline by default**: Scribe sets `HF_HUB_OFFLINE=1` during normal operation and collects zero telemetry. Models are downloaded only when you explicitly run `scribe models pull`.
- **Non-loopback warning**: Configuring a remote `llm.endpoint` triggers a startup warning (`SEC-06`) noting that transcript text leaves the local machine.
- **Strict file permissions**: The IPC Unix socket (`$XDG_RUNTIME_DIR/scribe/scribe.sock`), SQLite database, and log files are created with `0600` user-only permissions.
- **Untrusted LLM output & safe subprocesses**: Transcripts are wrapped in `<transcript_data>` delimiters to mitigate prompt injection, LLM output is written strictly as Markdown text with sanitized slugs, and all `ffmpeg`/`ffprobe`/`mkvmerge` calls use argument arrays (never shell string interpolation).
- **Log privacy**: Transcript content is redacted from JSON-lines logs unless `logging.log_transcript_content = true` is explicitly enabled.

---

## Development & Testing

Run the full unit, integration, snapshot, and end-to-end acceptance test suite:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

### Repository Layout

```text
src/scribe/
├── backends/      # Pluggable Whisper (faster-whisper) & Ollama LLM backends
├── cli/           # CLI commands, doctor diagnostics, and exit codes
├── daemon/        # Headless daemon, VRAM-aware scheduler, and system metrics
├── ipc/           # Newline-delimited JSON-RPC 2.0 Unix socket server & client
├── media/         # Safe ffprobe, ffmpeg WAV extraction, and mkvmerge wrappers
├── pipeline/      # Voice, video, and conversion pipelines with checkpointing
├── queue/         # SQLite WAL job store and strict job state machine
├── subtitles/     # Lossless SRT<->MD converter, validator, cue formatter, hallucination guard
├── tui/           # Catppuccin themes, single-tick animation engine, native TUI & Textual adapter
├── utils/         # Atomic writes, hashing, archiving, slug sanitization, disk checks
└── watcher/       # Linux inotify + polling watcher with file stability detection
```
