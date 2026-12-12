"""Job data models and strict state machine transitions (§5.3)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class JobState(str, Enum):
    QUEUED = "QUEUED"
    PREPARING = "PREPARING"
    TRANSCRIBING = "TRANSCRIBING"
    SUMMARIZING = "SUMMARIZING"
    TRANSLATING = "TRANSLATING"
    WRITING = "WRITING"
    DONE = "DONE"
    ERROR = "ERROR"
    CANCELLED = "CANCELLED"
    PAUSED = "PAUSED"


class JobMode(str, Enum):
    VOICE = "voice"
    VIDEO = "video"
    SRT_TO_MD = "srt_to_md"
    MD_TO_SRT = "md_to_srt"


TERMINAL_STATES = frozenset({JobState.DONE, JobState.CANCELLED})
ACTIVE_STATES = frozenset(
    {
        JobState.PREPARING,
        JobState.TRANSCRIBING,
        JobState.SUMMARIZING,
        JobState.TRANSLATING,
        JobState.WRITING,
    }
)

# Valid transitions per §5.3
VALID_TRANSITIONS: dict[JobState, frozenset[JobState]] = {
    JobState.QUEUED: frozenset(
        {
            JobState.PREPARING,
            JobState.PAUSED,
            JobState.CANCELLED,
            JobState.ERROR,
        }
    ),
    JobState.PREPARING: frozenset(
        {
            JobState.TRANSCRIBING,
            JobState.WRITING,  # convert jobs go PREPARING -> WRITING
            JobState.QUEUED,  # crash recovery
            JobState.PAUSED,
            JobState.CANCELLED,
            JobState.ERROR,
        }
    ),
    JobState.TRANSCRIBING: frozenset(
        {
            JobState.SUMMARIZING,
            JobState.TRANSLATING,
            JobState.WRITING,
            JobState.QUEUED,  # crash recovery
            JobState.PAUSED,
            JobState.CANCELLED,
            JobState.ERROR,
        }
    ),
    JobState.SUMMARIZING: frozenset(
        {
            JobState.WRITING,
            JobState.QUEUED,
            JobState.PAUSED,
            JobState.CANCELLED,
            JobState.ERROR,
        }
    ),
    JobState.TRANSLATING: frozenset(
        {
            JobState.WRITING,
            JobState.QUEUED,
            JobState.PAUSED,
            JobState.CANCELLED,
            JobState.ERROR,
        }
    ),
    JobState.WRITING: frozenset(
        {
            JobState.DONE,
            JobState.QUEUED,
            JobState.PAUSED,
            JobState.CANCELLED,
            JobState.ERROR,
        }
    ),
    JobState.PAUSED: frozenset({JobState.QUEUED, JobState.CANCELLED}),
    JobState.ERROR: frozenset({JobState.QUEUED, JobState.CANCELLED}),
    JobState.DONE: frozenset(),
    JobState.CANCELLED: frozenset(),
}


class InvalidTransitionError(ValueError):
    """Raised when attempting an illegal job state transition."""


def validate_transition(current: JobState, target: JobState) -> None:
    if current == target:
        return
    allowed = VALID_TRANSITIONS.get(current, frozenset())
    if target not in allowed:
        raise InvalidTransitionError(
            f"Invalid job state transition: {current.value} -> {target.value}"
        )


@dataclass
class Job:
    id: str
    source_path: str
    mode: JobMode
    state: JobState = JobState.QUEUED
    priority: int = 0
    fast_hash: str = ""
    full_sha256: str = ""
    language: str = "auto"
    model: str = ""
    translate_to: str = ""
    no_llm: bool = False
    output_dir: str = ""
    output_paths: list[str] = field(default_factory=list)
    archived_path: str = ""
    progress: float = 0.0
    retry_count: int = 0
    max_retries: int = 3
    retryable: bool = False
    next_retry_at: float | None = None
    error: str | None = None
    partial_status: str = ""
    checkpoint: dict[str, Any] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)
    created_at: float = 0.0
    updated_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "source_path": self.source_path,
            "mode": self.mode.value,
            "state": self.state.value,
            "priority": self.priority,
            "fast_hash": self.fast_hash,
            "full_sha256": self.full_sha256,
            "language": self.language,
            "model": self.model,
            "translate_to": self.translate_to,
            "no_llm": self.no_llm,
            "output_dir": self.output_dir,
            "output_paths": list(self.output_paths),
            "archived_path": self.archived_path,
            "progress": round(self.progress, 4),
            "retry_count": self.retry_count,
            "max_retries": self.max_retries,
            "retryable": self.retryable,
            "next_retry_at": self.next_retry_at,
            "error": self.error,
            "partial_status": self.partial_status,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True)
class JobLogEntry:
    id: int
    job_id: str
    timestamp: float
    state: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "job_id": self.job_id,
            "timestamp": self.timestamp,
            "state": self.state,
            "message": self.message,
        }
