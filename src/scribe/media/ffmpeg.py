"""Safe ffprobe/ffmpeg/mkvmerge wrappers using argument arrays only (FR-02.1, FR-03.1, FR-03.2, FR-03.9, SEC-04)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import json
import shutil
import subprocess
import tempfile
import threading
import time

from scribe.utils.fs import check_disk_space, resolve_collision_safe_path

AUDIO_EXTENSIONS = frozenset({".m4a", ".ogg", ".wav", ".mp3", ".flac", ".opus"})
VIDEO_EXTENSIONS = frozenset({".mp4", ".mkv", ".webm", ".mov", ".avi"})


class MediaError(RuntimeError):
    """Raised on corrupt/unsupported media or ffmpeg execution errors."""


class MediaCancelledError(RuntimeError):
    """Raised when an ffmpeg subprocess is terminated due to job cancellation."""


@dataclass(frozen=True)
class AudioStreamInfo:
    stream_index: int  # ffmpeg global stream index
    audio_index: int  # 0-based index among audio streams (0:a:<audio_index>)
    codec_name: str
    language: str
    is_default: bool
    channels: int
    sample_rate: int


@dataclass
class MediaInfo:
    path: Path
    format_name: str
    duration_seconds: float
    has_audio: bool
    has_video: bool
    audio_streams: list[AudioStreamInfo] = field(default_factory=list)
    creation_time: datetime | None = None


def _parse_creation_time(raw: str | None) -> datetime | None:
    if not raw:
        return None
    cleaned = raw.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(cleaned)
    except ValueError:
        return None


def probe_media(path: Path, ffprobe_bin: str = "ffprobe") -> MediaInfo:
    """Inspect media file using ffprobe (never relies on file extension alone, FR-02.1)."""
    if not shutil.which(ffprobe_bin):
        raise FileNotFoundError(f"Required dependency '{ffprobe_bin}' not found in PATH")
    if not path.exists():
        raise MediaError(f"Media file does not exist: {path}")

    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise MediaError(f"ffprobe failed for {path.name}: {proc.stderr.strip()}")

    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise MediaError(f"ffprobe returned invalid JSON for {path.name}") from exc

    fmt = data.get("format") or {}
    streams = data.get("streams") or []
    format_name = str(fmt.get("format_name") or "")
    try:
        duration = float(fmt.get("duration") or 0.0)
    except (TypeError, ValueError):
        duration = 0.0

    tags = fmt.get("tags") or {}
    creation_time = _parse_creation_time(
        tags.get("creation_time") or tags.get("CREATION_TIME") or tags.get("date")
    )

    audio_streams: list[AudioStreamInfo] = []
    has_video = False
    audio_ord = 0
    for st in streams:
        ctype = st.get("codec_type")
        if ctype == "video":
            # Ignore attached cover art images (mjpeg/png with attached_pic disposition)
            disp = st.get("disposition") or {}
            if not disp.get("attached_pic"):
                has_video = True
        elif ctype == "audio":
            st_tags = st.get("tags") or {}
            lang = str(st_tags.get("language") or st_tags.get("LANGUAGE") or "").lower()
            disp = st.get("disposition") or {}
            audio_streams.append(
                AudioStreamInfo(
                    stream_index=int(st.get("index", audio_ord)),
                    audio_index=audio_ord,
                    codec_name=str(st.get("codec_name") or ""),
                    language=lang,
                    is_default=bool(disp.get("default", 0)),
                    channels=int(st.get("channels") or 0),
                    sample_rate=int(st.get("sample_rate") or 0),
                )
            )
            audio_ord += 1
            if creation_time is None:
                creation_time = _parse_creation_time(st_tags.get("creation_time"))

    if not audio_streams and not has_video:
        raise MediaError(f"File '{path.name}' contains no decodable audio or video streams")

    return MediaInfo(
        path=path,
        format_name=format_name,
        duration_seconds=duration,
        has_audio=bool(audio_streams),
        has_video=has_video,
        audio_streams=audio_streams,
        creation_time=creation_time,
    )


def select_audio_track(
    info: MediaInfo,
    audio_track: int | None = None,
    prefer_language: str = "",
) -> AudioStreamInfo:
    """Select audio track per FR-03.2: explicit index -> preferred language -> default -> first."""
    if not info.audio_streams:
        raise MediaError(f"No audio streams found in '{info.path.name}'")

    if audio_track is not None:
        for st in info.audio_streams:
            if st.audio_index == audio_track:
                return st
        raise MediaError(
            f"Requested audio track {audio_track} out of range (found {len(info.audio_streams)})"
        )

    pref = prefer_language.strip().lower()
    if pref and pref != "auto":
        for st in info.audio_streams:
            if st.language == pref or (len(pref) == 2 and st.language.startswith(pref)):
                return st

    for st in info.audio_streams:
        if st.is_default:
            return st

    return info.audio_streams[0]


def extract_audio_wav(
    source: Path,
    info: MediaInfo | None = None,
    audio_track: int | None = None,
    prefer_language: str = "",
    temp_dir: Path | None = None,
    cancel_event: threading.Event | None = None,
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    """Extract selected audio track to a temporary 16 kHz mono PCM WAV (FR-03.2, NFR-03.6, SEC-04)."""
    if not shutil.which(ffmpeg_bin):
        raise FileNotFoundError(f"Required dependency '{ffmpeg_bin}' not found in PATH")

    media_info = info or probe_media(source)
    selected = select_audio_track(media_info, audio_track=audio_track, prefer_language=prefer_language)

    work_dir = temp_dir or Path(tempfile.gettempdir())
    work_dir.mkdir(parents=True, exist_ok=True)

    # Estimate required bytes: 16 kHz * 2 bytes/sample * 1 channel = 32,000 B/s + safety headroom
    estimated_wav_bytes = int(max(media_info.duration_seconds, 10.0) * 32000 * 1.25) + (16 * 1024 * 1024)
    check_disk_space(work_dir, estimated_wav_bytes)

    fd, tmp_name = tempfile.mkstemp(prefix="scribe-audio-", suffix=".wav", dir=str(work_dir))
    tmp_path = Path(tmp_name)
    # Close fd so ffmpeg can overwrite cleanly
    import os
    os.close(fd)

    cmd = [
        ffmpeg_bin,
        "-nostdin",
        "-y",
        "-v",
        "error",
        "-i",
        str(source),
        "-map",
        f"0:a:{selected.audio_index}",
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(tmp_path),
    ]

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        while proc.poll() is None:
            if cancel_event is not None and cancel_event.is_set():
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2.0)
                if proc.stdout:
                    proc.stdout.close()
                if proc.stderr:
                    proc.stderr.close()
                tmp_path.unlink(missing_ok=True)
                raise MediaCancelledError(f"Audio extraction cancelled for {source.name}")
            time.sleep(0.05)

        _stdout, stderr = proc.communicate()
        if proc.returncode != 0:
            tmp_path.unlink(missing_ok=True)
            raise MediaError(f"ffmpeg extraction failed for {source.name}: {stderr.strip()}")
        if not tmp_path.exists() or tmp_path.stat().st_size == 0:
            tmp_path.unlink(missing_ok=True)
            raise MediaError(f"ffmpeg produced empty WAV for {source.name}")
        return tmp_path
    except BaseException:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2.0)
        if proc.stdout and not proc.stdout.closed:
            proc.stdout.close()
        if proc.stderr and not proc.stderr.closed:
            proc.stderr.close()
        tmp_path.unlink(missing_ok=True)
        raise


def mux_srt_into_mkv(
    video_source: Path,
    srt_path: Path,
    output_dir: Path,
    language: str = "und",
    mkvmerge_bin: str = "mkvmerge",
) -> Path:
    """Mux SRT into a NEW MKV file via mkvmerge without ever modifying the original (FR-03.9, SEC-04)."""
    if not shutil.which(mkvmerge_bin):
        raise FileNotFoundError(f"Optional dependency '{mkvmerge_bin}' not found in PATH")

    output_dir.mkdir(parents=True, exist_ok=True)
    candidate = output_dir / f"{video_source.stem}.subtitled.mkv"
    dest = resolve_collision_safe_path(candidate)

    cmd = [
        mkvmerge_bin,
        "-o",
        str(dest),
        str(video_source),
        "--language",
        f"0:{language or 'und'}",
        str(srt_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode not in (0, 1):  # mkvmerge returns 1 for non-fatal warnings
        dest.unlink(missing_ok=True)
        raise MediaError(f"mkvmerge failed (code {proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}")
    return dest


def validate_srt_with_ffmpeg(srt_path: Path, ffmpeg_bin: str = "ffmpeg") -> tuple[bool, str]:
    """Validate an SRT file with ffmpeg's SubRip demuxer (NFR-02.2)."""
    if not shutil.which(ffmpeg_bin):
        return False, "ffmpeg not found"
    cmd = [
        ffmpeg_bin,
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(srt_path),
        "-c:s",
        "srt",
        "-f",
        "srt",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or proc.stderr.strip():
        return False, proc.stderr.strip() or f"ffmpeg exited with code {proc.returncode}"
    return True, ""
