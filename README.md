# Scribe

**Local Audio/Video Transcription, Summarization & Subtitle Engine (Daemon + TUI)**

Scribe is a self-hosted, local-first media processing system built around `faster-whisper`, `ffmpeg`, and local `Ollama` LLMs. It watches folders in the background, transcribes voice notes into structured Markdown summaries, generates properly segmented `.srt` subtitles for video files, converts losslessly between `.srt` and `.md`, and provides a Catppuccin Mocha Terminal UI.

## Key Features

- **Directory Watcher Daemon**: Watches `inbox/voice`, `inbox/video`, `inbox/srt_to_md`, and `inbox/md_to_srt` with inotify + polling fallback, file-stability detection, SHA-256 deduplication, startup recovery, and collision-safe archiving.
- **Voice Notes -> Structured Markdown**: Local `faster-whisper` transcription with language auto-detection + local `Ollama` summarization with prompt-injection hygiene, long-transcript chunking, YAML frontmatter, and `transcript_only` fallback when Ollama is offline.
- **Video -> Broadcast-Ready Subtitles**: Multi-track `ffmpeg` 16 kHz mono WAV extraction, VAD-filtered Whisper transcription, word-level cue formatting (`<= 42` chars/line, `<= 2` lines, `1s-7s`, `<= 20` CPS, `>= 80 ms` gap), hallucination guards, optional batched LLM translation, and optional `mkvmerge` muxing.
- **Lossless SRT <-> MD Converter**: Unambiguous Markdown cue format (`### [HH:MM:SS,mmm --> HH:MM:SS,mmm]`), strict line-numbered validation, encoding detection, HTML tag preservation, and verified round-trip fidelity.
- **Persistent SQLite Queue & Crash Recovery**: WAL-mode SQLite persistence, stage checkpointing (retries resume without re-transcribing), resource-aware GPU/LLM/CPU scheduling with VRAM budget guard, and SIGKILL-safe atomic writes.
- **Catppuccin Mocha TUI**: Reactive TUI with single-tick 30 FPS animation scheduler, braille spinners, eased sub-cell progress bars, typewriter transcript streaming, motion controls (`full` / `reduced` / `off`), automatic degradation, 80x24 compact layout, `$EDITOR` integration, and Textual adapter.
- **Privacy First**: Offline enforcement (`HF_HUB_OFFLINE=1`), zero telemetry, `0600` IPC socket and DB permissions, and argument-array subprocess execution.

## Quick Start

```bash
# Run diagnostics
PYTHONPATH=src python3 -m scribe doctor

# Initialize default config
PYTHONPATH=src python3 -m scribe config init

# Convert SRT <-> MD directly
PYTHONPATH=src python3 -m scribe convert movie.srt -o movie.md
PYTHONPATH=src python3 -m scribe convert movie.md -o movie.rebuilt.srt

# Process a single voice note or video
PYTHONPATH=src python3 -m scribe run note.m4a --mode voice
PYTHONPATH=src python3 -m scribe run film.mkv --mode video --lang en

# Start the background daemon
PYTHONPATH=src python3 -m scribe daemon

# Launch the Catppuccin Mocha TUI
PYTHONPATH=src python3 -m scribe tui
```

## Running Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
