# Scribe

A local daemon and terminal UI for transcribing voice notes, generating movie subtitles, and editing `.srt` files as Markdown — all offline using `faster-whisper`, `ffmpeg`, and `Ollama`.

I built Scribe to sit quietly in the background: sync voice memos from a phone (e.g. via Syncthing) and get clean Markdown notes with action items in your vault, or drop a video into a folder and get properly timed `.srt` subtitles without sending audio to any cloud API.

```text
inbox/* -> watcher -> SQLite queue -> workers (ffmpeg / faster-whisper / Ollama) -> output/ + archive/
                          ^
                     Unix socket
                     TUI / CLI
```

## What it does

- **Watches folders automatically** (`inbox/voice`, `inbox/video`, `inbox/srt_to_md`, `inbox/md_to_srt`). Waits until files stop changing before queuing, ignores temp/Syncthing files, skips duplicates by SHA-256 hash, moves unknown extensions to `inbox/_rejected/`, and archives completed originals into `archive/YYYY-MM/`.
- **Voice notes to Markdown**: Transcribes `.m4a`, `.ogg`, `.wav`, `.mp3`, `.flac`, and `.opus` with `faster-whisper`, cleans up the text and pulls out key points + `- [ ]` tasks with Ollama, and writes a timestamped `.md` file with YAML frontmatter and the raw transcript tucked inside a `<details>` block. If Ollama is down, it still saves the transcript (`status: transcript_only`) and lets you retry later without re-running Whisper.
- **Video subtitles**: Extracts 16 kHz mono audio with `ffmpeg` (picking the right audio track by language or index), transcribes with VAD filtering, filters common Whisper silence hallucinations, wraps lines to sane subtitle limits (42 chars/line, max 2 lines, 1–7 s, no overlaps), optionally translates batches via Ollama, and can mux the `.srt` into a new `.mkv` with `mkvmerge`.
- **SRT <-> Markdown editing**: Converts `.srt` cues into clean Markdown sections (`### [00:01:12,400 --> 00:01:15,850]`) so you can fix dialogue in your editor, then converts back to a validated, renumbered `.srt` without losing timestamps or `<i>`/`<b>` tags.
- **Terminal UI**: A Catppuccin Mocha TUI (`scribe tui`) showing live daemon status, CPU/VRAM usage, queue state, streaming transcripts, Markdown preview, and a cue validator.

## Requirements

- Linux (x86-64; macOS works best-effort on CPU)
- Python 3.11+
- `ffmpeg` and `ffprobe` (5.0+)
- `faster-whisper` for transcription
- `Ollama` (optional — only needed for summaries and subtitle translation)
- `mkvmerge` (optional — only if you enable MKV muxing)
- 8 GB RAM minimum on CPU; an NVIDIA GPU with 6+ GB VRAM is recommended for `large-v3`

## Install or run with Docker

You can either install Scribe locally with Python or run everything (including `ffmpeg`, `mkvmerge`, and `Ollama`) inside Docker without installing dependencies on your host.

### Option 1: Local Python install

```bash
git clone https://github.com/Minesto23/Scribe.git
cd Scribe

python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[all]"
```

If you don't want everything at once, you can pick extras:

- `pip install -e .` — core daemon, watcher, CLI, SRT/MD converter, and built-in ANSI TUI
- `pip install -e ".[whisper]"` — adds `faster-whisper`
- `pip install -e ".[tui]"` — adds Textual + Rich
- `pip install -e ".[metrics]"` — adds `psutil`

You can also run it straight from the repo without installing:

```bash
PYTHONPATH=src python3 -m scribe --help
```

### Option 2: Run with Docker

Docker Compose spins up both Scribe and a local Ollama container using [`config/config.docker.toml`](config/config.docker.toml):

```bash
git clone https://github.com/Minesto23/Scribe.git
cd Scribe

# 1. Create the mounted folders
mkdir -p data/inbox data/output data/archive data/vault

# 2. Build and start Scribe + Ollama
docker compose up -d --build

# 3. Pull your Whisper and Ollama models into the persistent volumes (one-time)
docker compose run --rm -e HF_HUB_OFFLINE=0 scribe models pull large-v3
docker compose exec ollama ollama pull llama3.1:8b
```

Once it's up, drop files into `data/inbox/voice/`, `data/inbox/video/`, `data/inbox/srt_to_md/`, or `data/inbox/md_to_srt/`.

Everyday Docker commands:

```bash
# Check daemon status, queue, or diagnostics
docker compose exec scribe scribe status
docker compose exec scribe scribe queue
docker compose exec scribe scribe doctor

# Open the interactive TUI attached to the container daemon
docker compose exec -it scribe scribe tui

# Tail logs / stop containers
docker compose logs -f scribe
docker compose down
```

**No NVIDIA GPU?** Remove the `deploy:` blocks from [`docker-compose.yml`](docker-compose.yml) and set `device = "cpu"` and `compute_type = "int8"` in [`config/config.docker.toml`](config/config.docker.toml).

**One-shot `docker run` (without Compose):**

```bash
docker build -t scribe .

# Convert subtitles
docker run --rm -v "$PWD:/work" scribe convert /work/movie.srt -o /work/movie.md

# Process a single file without Ollama
docker run --rm --gpus all \
  -v "$PWD:/work" \
  -v scribe_whisper_cache:/root/.cache/huggingface \
  scribe run /work/note.m4a --mode voice --no-llm --out /work
```

## Local setup (Python install)

Create the default config (`~/.config/scribe/config.toml`) and summarization prompt (`~/.config/scribe/prompts/voice.md`):

```bash
scribe config init
```

Check that your tools, GPU, models, and folder permissions look right:

```bash
scribe doctor
```

Because Scribe runs offline (`HF_HUB_OFFLINE=1`) during normal use, download your models once up front:

```bash
scribe models pull large-v3
ollama pull llama3.1:8b
```

## Usage

### Running the daemon

```bash
scribe daemon
# or with a specific config:
scribe daemon --config /path/to/config.toml
```

Drop files into `~/scribe/inbox/` (or wherever `paths.inbox` points):

```text
~/scribe/
├── inbox/
│   ├── voice/        # audio files -> output/voice/ (+ vault if configured)
│   ├── video/        # video files -> output/video/<name>.<lang>.srt
│   ├── srt_to_md/    # .srt -> output/convert/*.md
│   ├── md_to_srt/    # .md  -> output/convert/*.srt
│   └── _rejected/    # unsupported files land here instead of being deleted
├── output/
└── archive/YYYY-MM/  # processed originals (never overwritten)
```

For a Syncthing setup, point your phone's voice-memo folder to `~/scribe/inbox/voice` and set `paths.vault = "~/Notes/Voice"` in `config.toml`. Scribe waits `stable_seconds` (default 5 s) after the sync finishes before touching the file.

To reload config changes without restarting the daemon:

```bash
pkill -HUP -f "scribe daemon"
```

### Using the TUI

```bash
scribe tui
```

If the daemon isn't running yet, the TUI starts one for you and asks whether to stop it when you quit. To disable animations (or over slow SSH sessions):

```bash
scribe tui --no-animations
# or:
SCRIBE_NO_ANIM=1 scribe tui
```

Main keybindings (remappable under `[tui.keybindings]`):

| Key | Action |
| --- | --- |
| `j` / `k` or arrows | Move selection / scroll |
| `Tab` or `h` / `l` | Switch between sidebar and main pane |
| `1` – `4` | Switch tab (Transcript, Markdown, SRT/MD Cues, Job Log) |
| `a` | Add a file to the queue |
| `c` | Convert an `.srt` or `.md` file |
| `m` | Change Whisper model |
| `p` | Pause or resume the daemon |
| `x` | Cancel the selected job |
| `r` | Retry a failed job (reuses saved transcript checkpoint) |
| `e` | Open selected file in `$EDITOR` |
| `/` | Filter sidebar |
| `?` | Show all shortcuts |
| `q` | Quit |

### One-shot CLI

You don't need the daemon running to process single files:

```bash
# Transcribe + summarize a voice note
scribe run note.m4a --mode voice

# Transcribe only (skip Ollama)
scribe run note.m4a --mode voice --no-llm --out ./notes

# Generate subtitles for a video
scribe run film.mkv --mode video --lang en --model medium

# Generate and translate subtitles to Spanish
scribe run talk.mp4 --mode video --translate-to es

# Reprocess a file even if its hash is already in the DB
scribe run note.m4a --force
```

If you leave out `--mode`, Scribe probes the file with `ffprobe` to figure out whether it's audio or video.

### Checking or controlling the daemon from the shell

```bash
scribe status
scribe queue
scribe queue --state ERROR
scribe pause
scribe resume
scribe cancel <job_id>
scribe retry <job_id>
```

### Converting SRT <-> Markdown

```bash
# SRT -> Markdown (add --annotate to append ` · #1`, ` · #2` to headers)
scribe convert movie.en.srt -o movie.en.md --annotate

# Markdown -> SRT (--sort fixes out-of-order cues)
scribe convert movie.en.md -o movie.edited.srt --sort
```

The Markdown format looks like this:

```markdown
### [00:01:12,400 --> 00:01:15,850]
<i>Dialogue line one.</i>
Dialogue line two.

### [00:01:16,000 --> 00:01:18,200]
Next cue.
```

Broken headers, bad timestamps, or `end <= start` fail with line numbers (exit code `4`) and won't overwrite your output file. Overlaps, empty cues, or preamble text above the first header emit warnings but still convert.

## Configuration

See [`config/config.example.toml`](config/config.example.toml) for all options and defaults. The parts you'll most likely tweak:

```toml
[paths]
inbox = "~/scribe/inbox"
output = "~/scribe/output"
archive = "~/scribe/archive"
vault = "~/Notes/Voice"          # set to "" if you only want output/voice/

[whisper]
model = "large-v3"               # tiny, base, small, medium, large-v3
device = "auto"                  # auto, cuda, cpu
compute_type = "int8_float16"

[llm]
endpoint = "http://localhost:11434"
model = "llama3.1:8b"
prompt_template = "~/.config/scribe/prompts/voice.md"

[subtitles]
max_chars_per_line = 42
max_lines = 2
translate_to = ""
emit_script_md = false
mux_mkv = false

[tui]
theme = "catppuccin-mocha"       # mocha, latte, frappe, macchiato
nerd_font = true                 # false for plain ASCII icons
animations = "full"              # full, reduced, off
```

Run `scribe config check` after editing to catch typos or invalid values.

## Running as a background service (systemd)

If you installed locally on Linux and want Scribe to start on login:

```bash
mkdir -p ~/.config/systemd/user
cp deploy/scribe.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now scribe.service
```

*(If you're using Docker, `docker compose up -d` already runs Scribe in the background with `restart: unless-stopped`.)*

## Good to know

- **Offline & private**: No telemetry, `HF_HUB_OFFLINE=1` during normal operation, `0600` permissions on the Unix socket and SQLite DB, and transcript text is redacted from logs unless you turn on `logging.log_transcript_content`. If you point `llm.endpoint` at a non-localhost address, Scribe warns you at startup.
- **Exit codes**: `0` ok, `1` general error, `2` bad CLI usage, `3` missing dependency (`ffmpeg`/`faster-whisper`), `4` SRT/MD validation error, `5` partial success (transcript saved, LLM failed).

## Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
