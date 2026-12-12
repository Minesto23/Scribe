"""Pluggable inference backends (Whisper + Ollama) (NFR-05.4)."""

from scribe.backends.base import (
    BackendError,
    DependencyMissingError,
    LLMBackend,
    PermanentBackendError,
    TranscriptionBackend,
    TranscriptionResult,
    TransientBackendError,
    TranslationOutput,
)
from scribe.backends.ollama import DEFAULT_VOICE_PROMPT, OllamaBackend
from scribe.backends.whisper import FasterWhisperBackend

__all__ = [
    "BackendError",
    "DEFAULT_VOICE_PROMPT",
    "DependencyMissingError",
    "FasterWhisperBackend",
    "LLMBackend",
    "OllamaBackend",
    "PermanentBackendError",
    "TranscriptionBackend",
    "TranscriptionResult",
    "TransientBackendError",
    "TranslationOutput",
]
