"""Abstract backend interfaces for transcription and LLM processing (NFR-05.4)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable
import threading

from scribe.subtitles.models import Cue, Segment


class BackendError(RuntimeError):
    """Base error for inference backends."""


class TransientBackendError(BackendError):
    """Retryable backend error (e.g. Ollama unreachable, timeout)."""


class PermanentBackendError(BackendError):
    """Non-retryable backend error (e.g. corrupt input, unsupported model)."""


class DependencyMissingError(BackendError):
    """Raised when an optional inference package/binary is not installed."""


@dataclass
class TranscriptionResult:
    segments: list[Segment]
    language: str
    language_confidence: float
    duration_seconds: float
    model: str
    compute_type: str
    device: str

    @property
    def full_text(self) -> str:
        return "\n".join(seg.text.strip() for seg in self.segments if seg.text.strip())


@dataclass
class TranslationOutput:
    cues: list[Cue]
    warnings: list[str] = field(default_factory=list)


SegmentCallback = Callable[[Segment, float], None]


class TranscriptionBackend(ABC):
    """Pluggable speech-to-text backend interface (NFR-05.4)."""

    @abstractmethod
    def transcribe(
        self,
        audio_path: Path,
        *,
        language: str | None = None,
        model_size: str | None = None,
        word_timestamps: bool = True,
        on_segment: SegmentCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> TranscriptionResult:
        """Transcribe an audio file into timestamped segments."""

    @abstractmethod
    def unload(self) -> None:
        """Unload model from memory/VRAM."""

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        """Return True if a model is currently resident in memory."""


class LLMBackend(ABC):
    """Pluggable local LLM backend interface (NFR-05.4)."""

    @abstractmethod
    def summarize(
        self,
        transcript: str,
        *,
        language: str = "en",
        cancel_event: threading.Event | None = None,
    ) -> str:
        """Produce a structured Markdown summary with key points and `- [ ]` checklist items."""

    @abstractmethod
    def translate_cues(
        self,
        cues: list[Cue],
        target_language: str,
        *,
        source_language: str = "",
        max_chars_per_line: int = 42,
        max_lines: int = 2,
        batch_size: int = 12,
        cancel_event: threading.Event | None = None,
    ) -> TranslationOutput:
        """Translate subtitle cues in batches preserving cue count and timestamps (FR-03.6)."""

    @abstractmethod
    def check_health(self) -> tuple[bool, list[str], bool, str]:
        """Return (reachable, available_models, configured_model_present, error_message)."""
