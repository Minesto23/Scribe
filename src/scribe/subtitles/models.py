"""Core subtitle, cue, segment, and validation data models."""

from __future__ import annotations

from dataclasses import dataclass, field
import re

_TS_RE = re.compile(r"^(\d{2}):(\d{2}):(\d{2}),(\d{3})$")


def parse_timestamp_ms(ts: str) -> int:
    """Parse strict SRT timestamp 'HH:MM:SS,mmm' to integer milliseconds."""
    m = _TS_RE.match(ts.strip())
    if not m:
        raise ValueError(f"Malformed SRT timestamp: '{ts}'")
    hours, minutes, seconds, millis = (int(g) for g in m.groups())
    if minutes >= 60 or seconds >= 60:
        raise ValueError(f"Out-of-range SRT timestamp: '{ts}'")
    return ((hours * 3600) + (minutes * 60) + seconds) * 1000 + millis


def format_timestamp_ms(ms: int) -> str:
    """Format non-negative integer milliseconds as 'HH:MM:SS,mmm'."""
    if ms < 0:
        ms = 0
    total_seconds, millis = divmod(int(ms), 1000)
    hours, rem = divmod(total_seconds, 3600)
    minutes, seconds = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


@dataclass
class WordTimestamp:
    start: float
    end: float
    word: str
    probability: float = 1.0


@dataclass
class Segment:
    start: float
    end: float
    text: str
    words: list[WordTimestamp] = field(default_factory=list)
    avg_logprob: float = -0.2
    no_speech_prob: float = 0.0
    flagged_hallucination: bool = False


@dataclass
class Cue:
    start_ms: int
    end_ms: int
    lines: list[str]
    index: int | None = None
    source_line: int | None = None

    @property
    def text(self) -> str:
        return "\n".join(self.lines)

    @property
    def duration_ms(self) -> int:
        return self.end_ms - self.start_ms

    @property
    def start_ts(self) -> str:
        return format_timestamp_ms(self.start_ms)

    @property
    def end_ts(self) -> str:
        return format_timestamp_ms(self.end_ms)


@dataclass(frozen=True)
class ValidationIssue:
    severity: str  # "error" | "warning"
    line: int
    code: str
    message: str

    def format_human(self) -> str:
        return f"Line {self.line}: [{self.severity.upper()}] ({self.code}) {self.message}"


@dataclass
class ValidationResult:
    cues: list[Cue] = field(default_factory=list)
    issues: list[ValidationIssue] = field(default_factory=list)
    preamble: str = ""

    @property
    def errors(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == "warning"]

    @property
    def is_valid(self) -> bool:
        return len(self.errors) == 0
