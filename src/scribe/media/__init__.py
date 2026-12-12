"""Media inspection, audio extraction, and MKV muxing."""

from scribe.media.ffmpeg import (
    AUDIO_EXTENSIONS,
    VIDEO_EXTENSIONS,
    AudioStreamInfo,
    MediaError,
    MediaInfo,
    extract_audio_wav,
    mux_srt_into_mkv,
    probe_media,
    select_audio_track,
    validate_srt_with_ffmpeg,
)

__all__ = [
    "AUDIO_EXTENSIONS",
    "VIDEO_EXTENSIONS",
    "AudioStreamInfo",
    "MediaError",
    "MediaInfo",
    "extract_audio_wav",
    "mux_srt_into_mkv",
    "probe_media",
    "select_audio_track",
    "validate_srt_with_ffmpeg",
]
