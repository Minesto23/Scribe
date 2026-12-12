"""Subtitle data models, lossless SRT<->MD converter, and cue formatter."""

from scribe.subtitles.converter import (
    ConversionError,
    convert_file,
    decode_subtitle_bytes,
    format_md,
    format_srt,
    md_to_srt,
    parse_md,
    parse_srt,
    srt_to_md,
)
from scribe.subtitles.formatter import (
    filter_hallucinations,
    format_segments_to_cues,
    is_hallucination_text,
    rewrap_cue_lines,
)
from scribe.subtitles.models import (
    Cue,
    Segment,
    ValidationIssue,
    ValidationResult,
    WordTimestamp,
    format_timestamp_ms,
    parse_timestamp_ms,
)

__all__ = [
    "ConversionError",
    "Cue",
    "Segment",
    "ValidationIssue",
    "ValidationResult",
    "WordTimestamp",
    "convert_file",
    "decode_subtitle_bytes",
    "filter_hallucinations",
    "format_md",
    "format_segments_to_cues",
    "format_srt",
    "format_timestamp_ms",
    "is_hallucination_text",
    "md_to_srt",
    "parse_md",
    "parse_srt",
    "parse_timestamp_ms",
    "rewrap_cue_lines",
    "srt_to_md",
]
