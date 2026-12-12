"""Lossless bidirectional SRT <-> MD subtitle converter & validator (FR-04, §5.1)."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import codecs
import re

from scribe.subtitles.models import (
    Cue,
    ValidationIssue,
    ValidationResult,
    format_timestamp_ms,
    parse_timestamp_ms,
)
from scribe.utils.fs import atomic_write_text

# Exact §5.1 grammar with optional trailing annotation ` · #N`
MD_CUE_HEADER_RE = re.compile(
    r"^###\s*\[(\d{2}:\d{2}:\d{2},\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2},\d{3})\](?:\s*·\s*#\d+)?\s*$"
)
SRT_TIMECODE_LINE_RE = re.compile(
    r"^\s*(\d{2}:\d{2}:\d{2},\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2},\d{3})(?:\s+.*)?$"
)


class ConversionError(ValueError):
    """Raised when subtitle validation produces blocking errors (CLI exit code 4)."""

    def __init__(self, issues: list[ValidationIssue]) -> None:
        self.issues = issues
        summary = "; ".join(i.format_human() for i in issues[:5])
        if len(issues) > 5:
            summary += f" (+{len(issues) - 5} more)"
        super().__init__(f"Subtitle validation failed: {summary}")


def decode_subtitle_bytes(raw: bytes) -> tuple[str, str]:
    """Detect input encoding (UTF-8-BOM, UTF-16, UTF-8, Latin-1 fallback) (FR-04.6)."""
    if raw.startswith(codecs.BOM_UTF8):
        return raw.decode("utf-8-sig"), "utf-8-sig"
    if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return raw.decode("utf-16"), "utf-16"
    # Heuristic for BOM-less UTF-16
    if b"\x00" in raw[:64]:
        for enc in ("utf-16-le", "utf-16-be"):
            try:
                return raw.decode(enc), enc
            except UnicodeDecodeError:
                pass
    try:
        return raw.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        return raw.decode("latin-1"), "latin-1"


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _validate_cue_sequence(
    cues: list[Cue], issues: list[ValidationIssue], sort: bool = False
) -> list[Cue]:
    """Validate monotonic start times and overlaps across cues (FR-04.3)."""
    if sort:
        cues = sorted(cues, key=lambda c: (c.start_ms, c.end_ms))

    prev: Cue | None = None
    for cue in cues:
        line_no = cue.source_line or 1
        if prev is not None:
            if cue.start_ms < prev.start_ms:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        line=line_no,
                        code="NON_MONOTONIC",
                        message=(
                            f"Cue start {cue.start_ts} precedes previous cue start "
                            f"{prev.start_ts} (use --sort to reorder)"
                        ),
                    )
                )
            elif cue.start_ms < prev.end_ms:
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        line=line_no,
                        code="OVERLAPPING_CUE",
                        message=(
                            f"Cue start {cue.start_ts} overlaps previous cue end {prev.end_ts}"
                        ),
                    )
                )
        prev = cue

    for idx, cue in enumerate(cues, start=1):
        cue.index = idx
    return cues


def parse_srt(text: str, sort: bool = False) -> ValidationResult:
    """Parse SRT text into cues with line-numbered validation issues."""
    normalized = _normalize_newlines(text)
    if normalized.startswith("\ufeff"):
        normalized = normalized[1:]

    lines = normalized.split("\n")
    total = len(lines)
    i = 0
    cues: list[Cue] = []
    issues: list[ValidationIssue] = []

    while i < total:
        # Skip blank separator lines
        if not lines[i].strip():
            i += 1
            continue

        block_start = i
        # Collect contiguous non-blank lines as one SRT block
        block: list[tuple[int, str]] = []
        while i < total and lines[i].strip() != "":
            block.append((i + 1, lines[i]))
            i += 1

        if not block:
            continue

        # Locate timecode line (either first line if index omitted, or second line after numeric index)
        tc_pos = -1
        for pos, (_ln, content) in enumerate(block[:2]):
            if "-->" in content:
                tc_pos = pos
                break

        if tc_pos == -1:
            issues.append(
                ValidationIssue(
                    severity="error",
                    line=block[0][0],
                    code="MISSING_TIMECODE",
                    message=f"Expected SRT cue index and timecode near '{block[0][1][:40]}'",
                )
            )
            continue

        if tc_pos == 1:
            idx_line_no, idx_text = block[0]
            if not idx_text.strip().isdigit():
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        line=idx_line_no,
                        code="NON_NUMERIC_INDEX",
                        message=f"Expected numeric cue index, got '{idx_text.strip()}'",
                    )
                )

        tc_line_no, tc_line = block[tc_pos]
        m = SRT_TIMECODE_LINE_RE.match(tc_line)
        if not m:
            issues.append(
                ValidationIssue(
                    severity="error",
                    line=tc_line_no,
                    code="MALFORMED_TIMESTAMP",
                    message=f"Malformed SRT timecode line: '{tc_line.strip()}'",
                )
            )
            continue

        try:
            start_ms = parse_timestamp_ms(m.group(1))
            end_ms = parse_timestamp_ms(m.group(2))
        except ValueError as exc:
            issues.append(
                ValidationIssue(
                    severity="error",
                    line=tc_line_no,
                    code="MALFORMED_TIMESTAMP",
                    message=str(exc),
                )
            )
            continue

        if end_ms <= start_ms:
            issues.append(
                ValidationIssue(
                    severity="error",
                    line=tc_line_no,
                    code="INVALID_RANGE",
                    message=(
                        f"Cue end {format_timestamp_ms(end_ms)} must be strictly greater than "
                        f"start {format_timestamp_ms(start_ms)}"
                    ),
                )
            )
            continue

        text_lines = [content for (_ln, content) in block[tc_pos + 1 :]]
        if not text_lines or all(not t.strip() for t in text_lines):
            issues.append(
                ValidationIssue(
                    severity="warning",
                    line=tc_line_no,
                    code="EMPTY_CUE",
                    message="Cue has empty text",
                )
            )
            text_lines = [""]

        cues.append(
            Cue(
                start_ms=start_ms,
                end_ms=end_ms,
                lines=text_lines,
                source_line=block_start + 1,
            )
        )

    cues = _validate_cue_sequence(cues, issues, sort=sort)
    return ValidationResult(cues=cues, issues=issues)


def format_srt(
    cues: list[Cue],
    line_ending: str = "lf",
    bom: bool = False,
) -> str:
    """Serialize cues to valid UTF-8 SRT, renumbering 1..N (FR-03.4, FR-04.2)."""
    eol = "\r\n" if line_ending.lower() == "crlf" else "\n"
    blocks: list[str] = []
    for idx, cue in enumerate(cues, start=1):
        header = f"{cue.start_ts} --> {cue.end_ts}"
        body = eol.join(cue.lines) if cue.lines else ""
        if body:
            blocks.append(f"{idx}{eol}{header}{eol}{body}")
        else:
            blocks.append(f"{idx}{eol}{header}")
    result = (eol + eol).join(blocks)
    if blocks:
        result += eol
    if bom:
        result = "\ufeff" + result
    return result


def _strip_optional_frontmatter(lines: list[str]) -> tuple[list[str], int]:
    """Strip leading YAML frontmatter (`--- ... ---`) and return (remaining_lines, line_offset)."""
    if not lines or lines[0].strip() != "---":
        return lines, 0
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            return lines[idx + 1 :], idx + 1
    return lines, 0


def format_md(
    cues: list[Cue],
    annotate: bool = False,
    frontmatter: dict[str, Any] | None = None,
) -> str:
    """Serialize cues to lossless Scribe Markdown format (§5.1, FR-04.1, FR-04.7)."""
    parts: list[str] = []
    if frontmatter:
        fm_lines = ["---"]
        for key, value in frontmatter.items():
            if value is None:
                fm_lines.append(f"{key}: null")
            elif isinstance(value, bool):
                fm_lines.append(f"{key}: {'true' if value else 'false'}")
            else:
                fm_lines.append(f"{key}: {value}")
        fm_lines.append("---")
        parts.append("\n".join(fm_lines))

    for idx, cue in enumerate(cues, start=1):
        suffix = f" · #{idx}" if annotate else ""
        header = f"### [{cue.start_ts} --> {cue.end_ts}]{suffix}"
        if cue.lines and any(line != "" for line in cue.lines):
            parts.append(f"{header}\n" + "\n".join(cue.lines))
        else:
            parts.append(header)

    if not parts:
        return ""
    return "\n\n".join(parts) + "\n"


def parse_md(text: str, sort: bool = False) -> ValidationResult:
    """Parse Scribe Markdown subtitle file into cues with strict line-numbered validation (§5.1, FR-04.3)."""
    normalized = _normalize_newlines(text)
    if normalized.startswith("\ufeff"):
        normalized = normalized[1:]

    raw_lines = normalized.split("\n")
    # Preserve line numbering after optional YAML frontmatter
    lines, line_offset = _strip_optional_frontmatter(raw_lines)

    issues: list[ValidationIssue] = []
    cues: list[Cue] = []
    preamble_lines: list[str] = []

    current_header: tuple[int, int, int] | None = None  # (line_no, start_ms, end_ms)
    current_body: list[tuple[int, str]] = []

    def finalize_current() -> None:
        nonlocal current_header, current_body
        if current_header is None:
            return
        header_line_no, start_ms, end_ms = current_header
        # Trim leading and trailing blank lines (Rule 1)
        start_idx = 0
        end_idx = len(current_body)
        while start_idx < end_idx and current_body[start_idx][1].strip() == "":
            start_idx += 1
        while end_idx > start_idx and current_body[end_idx - 1][1].strip() == "":
            end_idx -= 1

        trimmed = current_body[start_idx:end_idx]
        if not trimmed:
            issues.append(
                ValidationIssue(
                    severity="warning",
                    line=header_line_no,
                    code="EMPTY_CUE",
                    message="Cue has empty text",
                )
            )
            cue_lines = [""]
        else:
            # Rule 2: blank lines inside cue text are replaced with a single space and warned
            cue_lines: list[str] = []
            for ln_no, content in trimmed:
                if content.strip() == "":
                    issues.append(
                        ValidationIssue(
                            severity="warning",
                            line=ln_no,
                            code="INTERNAL_BLANK_LINE",
                            message="Blank line inside cue text replaced with a single space",
                        )
                    )
                    if cue_lines:
                        cue_lines[-1] = f"{cue_lines[-1]} "
                    else:
                        cue_lines.append(" ")
                else:
                    if cue_lines and cue_lines[-1].endswith(" ") and len(cue_lines[-1].strip()) > 0:
                        # Join line after internal blank separator cleanly
                        cue_lines[-1] = cue_lines[-1] + content
                    else:
                        cue_lines.append(content)

        cues.append(
            Cue(
                start_ms=start_ms,
                end_ms=end_ms,
                lines=cue_lines,
                source_line=header_line_no,
            )
        )
        current_header = None
        current_body = []

    for idx, line in enumerate(lines):
        line_no = line_offset + idx + 1
        stripped = line.lstrip()
        # Rule 3: any `###` line must match the cue header grammar
        if stripped.startswith("###") and (len(stripped) == 3 or stripped[3].isspace() or stripped[3] == "["):
            finalize_current()
            m = MD_CUE_HEADER_RE.match(line)
            if not m:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        line=line_no,
                        code="MALFORMED_HEADER",
                        message=f"Malformed cue header: '{line.strip()}'",
                    )
                )
                current_header = None
                current_body = []
                continue

            try:
                start_ms = parse_timestamp_ms(m.group(1))
                end_ms = parse_timestamp_ms(m.group(2))
            except ValueError as exc:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        line=line_no,
                        code="MALFORMED_TIMESTAMP",
                        message=str(exc),
                    )
                )
                current_header = None
                current_body = []
                continue

            if end_ms <= start_ms:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        line=line_no,
                        code="INVALID_RANGE",
                        message=(
                            f"Cue end {format_timestamp_ms(end_ms)} must be strictly greater than "
                            f"start {format_timestamp_ms(start_ms)}"
                        ),
                    )
                )
                current_header = None
                current_body = []
                continue

            current_header = (line_no, start_ms, end_ms)
            current_body = []
        else:
            if current_header is None:
                if line.strip():
                    if not preamble_lines:
                        issues.append(
                            ValidationIssue(
                                severity="warning",
                                line=line_no,
                                code="PREAMBLE_IGNORED",
                                message="Stray text before first cue header ignored as preamble",
                            )
                        )
                    preamble_lines.append(line)
            else:
                current_body.append((line_no, line))

    finalize_current()
    cues = _validate_cue_sequence(cues, issues, sort=sort)
    return ValidationResult(
        cues=cues,
        issues=issues,
        preamble="\n".join(preamble_lines),
    )


def srt_to_md(
    srt_text: str,
    annotate: bool = False,
    sort: bool = False,
    frontmatter: dict[str, Any] | None = None,
) -> tuple[str, ValidationResult]:
    """Convert SRT string to Scribe Markdown string. Raises ConversionError on blocking errors."""
    result = parse_srt(srt_text, sort=sort)
    if not result.is_valid:
        raise ConversionError(result.errors)
    return format_md(result.cues, annotate=annotate, frontmatter=frontmatter), result


def md_to_srt(
    md_text: str,
    sort: bool = False,
    line_ending: str = "lf",
    bom: bool = False,
) -> tuple[str, ValidationResult]:
    """Convert Scribe Markdown string to SRT string. Raises ConversionError on blocking errors."""
    result = parse_md(md_text, sort=sort)
    if not result.is_valid:
        raise ConversionError(result.errors)
    return format_srt(result.cues, line_ending=line_ending, bom=bom), result


def convert_file(
    source: Path,
    destination: Path,
    direction: str | None = None,
    annotate: bool = False,
    sort: bool = False,
    line_ending: str = "lf",
    include_frontmatter: bool = False,
    file_mode: int | None = None,
) -> ValidationResult:
    """Convert an SRT or MD file atomically, blocking write on validation errors (FR-04.3, FR-04.5)."""
    ext = source.suffix.lower()
    if direction is None:
        if ext == ".srt":
            direction = "srt_to_md"
        elif ext in {".md", ".markdown"}:
            direction = "md_to_srt"
        else:
            raise ValueError(f"Unsupported subtitle conversion extension: '{ext}'")

    decoded, _encoding = decode_subtitle_bytes(source.read_bytes())

    if direction == "srt_to_md":
        fm = {"source": source.name} if include_frontmatter else None
        out_text, result = srt_to_md(decoded, annotate=annotate, sort=sort, frontmatter=fm)
    elif direction == "md_to_srt":
        out_text, result = md_to_srt(decoded, sort=sort, line_ending=line_ending)
    else:
        raise ValueError(f"Unknown conversion direction: '{direction}'")

    atomic_write_text(destination, out_text, encoding="utf-8", file_mode=file_mode)
    return result
