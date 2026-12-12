"""SQLite WAL-mode persistent job store with deduplication, checkpointing, and crash recovery."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import json
import sqlite3
import threading
import time
import uuid

from scribe.queue.models import (
    ACTIVE_STATES,
    TERMINAL_STATES,
    Job,
    JobLogEntry,
    JobMode,
    JobState,
    validate_transition,
)
from scribe.utils.fs import ensure_private_file

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    source_path TEXT NOT NULL,
    mode TEXT NOT NULL,
    state TEXT NOT NULL,
    priority INTEGER NOT NULL DEFAULT 0,
    fast_hash TEXT NOT NULL DEFAULT '',
    full_sha256 TEXT NOT NULL DEFAULT '',
    language TEXT NOT NULL DEFAULT 'auto',
    model TEXT NOT NULL DEFAULT '',
    translate_to TEXT NOT NULL DEFAULT '',
    no_llm INTEGER NOT NULL DEFAULT 0,
    output_dir TEXT NOT NULL DEFAULT '',
    output_paths_json TEXT NOT NULL DEFAULT '[]',
    archived_path TEXT NOT NULL DEFAULT '',
    progress REAL NOT NULL DEFAULT 0.0,
    retry_count INTEGER NOT NULL DEFAULT 0,
    max_retries INTEGER NOT NULL DEFAULT 3,
    retryable INTEGER NOT NULL DEFAULT 0,
    next_retry_at REAL,
    error TEXT,
    partial_status TEXT NOT NULL DEFAULT '',
    checkpoint_json TEXT NOT NULL DEFAULT '{}',
    params_json TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_jobs_state ON jobs(state);
CREATE INDEX IF NOT EXISTS idx_jobs_fast_hash ON jobs(fast_hash);
CREATE INDEX IF NOT EXISTS idx_jobs_full_sha256 ON jobs(full_sha256);

CREATE TABLE IF NOT EXISTS job_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL,
    timestamp REAL NOT NULL,
    state TEXT NOT NULL,
    message TEXT NOT NULL,
    FOREIGN KEY(job_id) REFERENCES jobs(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_job_logs_job_id ON job_logs(job_id);
"""


def _row_to_job(row: sqlite3.Row) -> Job:
    return Job(
        id=row["id"],
        source_path=row["source_path"],
        mode=JobMode(row["mode"]),
        state=JobState(row["state"]),
        priority=int(row["priority"]),
        fast_hash=row["fast_hash"],
        full_sha256=row["full_sha256"],
        language=row["language"],
        model=row["model"],
        translate_to=row["translate_to"],
        no_llm=bool(row["no_llm"]),
        output_dir=row["output_dir"],
        output_paths=json.loads(row["output_paths_json"] or "[]"),
        archived_path=row["archived_path"],
        progress=float(row["progress"]),
        retry_count=int(row["retry_count"]),
        max_retries=int(row["max_retries"]),
        retryable=bool(row["retryable"]),
        next_retry_at=row["next_retry_at"],
        error=row["error"],
        partial_status=row["partial_status"],
        checkpoint=json.loads(row["checkpoint_json"] or "{}"),
        params=json.loads(row["params_json"] or "{}"),
        created_at=float(row["created_at"]),
        updated_at=float(row["updated_at"]),
    )


class JobStore:
    """Thread-safe SQLite WAL job queue (FR-05.1, SEC-02)."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            timeout=30.0,
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.executescript(_SCHEMA)
            self._conn.commit()
        ensure_private_file(self.db_path)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _log(self, job_id: str, state: JobState, message: str, ts: float | None = None) -> None:
        self._conn.execute(
            "INSERT INTO job_logs (job_id, timestamp, state, message) VALUES (?, ?, ?, ?)",
            (job_id, ts if ts is not None else time.time(), state.value, message),
        )

    def find_done_by_hash(self, fast_hash: str = "", full_sha256: str = "") -> Job | None:
        """Check if a source file hash already has a DONE job (FR-01.3)."""
        with self._lock:
            if full_sha256:
                row = self._conn.execute(
                    "SELECT * FROM jobs WHERE full_sha256 = ? AND state = ? ORDER BY updated_at DESC LIMIT 1",
                    (full_sha256, JobState.DONE.value),
                ).fetchone()
                if row:
                    return _row_to_job(row)
            if fast_hash:
                row = self._conn.execute(
                    "SELECT * FROM jobs WHERE fast_hash = ? AND state = ? ORDER BY updated_at DESC LIMIT 1",
                    (fast_hash, JobState.DONE.value),
                ).fetchone()
                if row:
                    return _row_to_job(row)
        return None

    def find_active_by_hash_or_path(self, source_path: str, fast_hash: str = "") -> Job | None:
        """Prevent duplicate in-flight queuing of the same file."""
        non_terminal = [s.value for s in JobState if s not in TERMINAL_STATES and s != JobState.ERROR]
        placeholders = ",".join("?" for _ in non_terminal)
        with self._lock:
            if fast_hash:
                row = self._conn.execute(
                    f"SELECT * FROM jobs WHERE fast_hash = ? AND state IN ({placeholders}) LIMIT 1",
                    (fast_hash, *non_terminal),
                ).fetchone()
                if row:
                    return _row_to_job(row)
            row = self._conn.execute(
                f"SELECT * FROM jobs WHERE source_path = ? AND state IN ({placeholders}) LIMIT 1",
                (source_path, *non_terminal),
            ).fetchone()
            return _row_to_job(row) if row else None

    def enqueue(
        self,
        source_path: str | Path,
        mode: JobMode,
        *,
        fast_hash: str = "",
        full_sha256: str = "",
        language: str = "auto",
        model: str = "",
        translate_to: str = "",
        no_llm: bool = False,
        output_dir: str = "",
        priority: int = 0,
        max_retries: int = 3,
        params: dict[str, Any] | None = None,
        force: bool = False,
    ) -> tuple[Job, bool]:
        """Insert a new QUEUED job unless already DONE/in-flight (returns `(job, created)`)."""
        src_str = str(source_path)
        with self._lock:
            if not force:
                done_existing = self.find_done_by_hash(fast_hash=fast_hash, full_sha256=full_sha256)
                if done_existing is not None:
                    return done_existing, False
                inflight = self.find_active_by_hash_or_path(src_str, fast_hash=fast_hash)
                if inflight is not None:
                    return inflight, False

            now = time.time()
            job = Job(
                id=uuid.uuid4().hex[:12],
                source_path=src_str,
                mode=mode,
                state=JobState.QUEUED,
                priority=priority,
                fast_hash=fast_hash,
                full_sha256=full_sha256,
                language=language,
                model=model,
                translate_to=translate_to,
                no_llm=no_llm,
                output_dir=output_dir,
                max_retries=max_retries,
                params=dict(params or {}),
                created_at=now,
                updated_at=now,
            )
            self._conn.execute(
                """
                INSERT INTO jobs (
                    id, source_path, mode, state, priority, fast_hash, full_sha256,
                    language, model, translate_to, no_llm, output_dir, output_paths_json,
                    archived_path, progress, retry_count, max_retries, retryable,
                    next_retry_at, error, partial_status, checkpoint_json, params_json,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job.id,
                    job.source_path,
                    job.mode.value,
                    job.state.value,
                    job.priority,
                    job.fast_hash,
                    job.full_sha256,
                    job.language,
                    job.model,
                    job.translate_to,
                    int(job.no_llm),
                    job.output_dir,
                    "[]",
                    "",
                    0.0,
                    0,
                    job.max_retries,
                    0,
                    None,
                    None,
                    "",
                    "{}",
                    json.dumps(job.params, ensure_ascii=False),
                    now,
                    now,
                ),
            )
            self._log(job.id, JobState.QUEUED, f"Enqueued ({mode.value}) for {Path(src_str).name}", now)
            self._conn.commit()
            return job, True

    def get_job(self, job_id: str) -> Job | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            return _row_to_job(row) if row else None

    def list_jobs(self, state: JobState | None = None, limit: int = 200) -> list[Job]:
        with self._lock:
            if state is not None:
                rows = self._conn.execute(
                    "SELECT * FROM jobs WHERE state = ? ORDER BY priority DESC, created_at DESC LIMIT ?",
                    (state.value, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [_row_to_job(r) for r in rows]

    def get_job_logs(self, job_id: str) -> list[JobLogEntry]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM job_logs WHERE job_id = ? ORDER BY id ASC",
                (job_id,),
            ).fetchall()
            return [
                JobLogEntry(
                    id=int(r["id"]),
                    job_id=r["job_id"],
                    timestamp=float(r["timestamp"]),
                    state=r["state"],
                    message=r["message"],
                )
                for r in rows
            ]

    def append_log(self, job_id: str, message: str) -> None:
        with self._lock:
            job = self.get_job(job_id)
            if job is None:
                return
            self._log(job_id, job.state, message)
            self._conn.commit()

    def transition(
        self,
        job_id: str,
        target: JobState,
        message: str = "",
        *,
        progress: float | None = None,
        error: str | None = None,
        retryable: bool | None = None,
        output_paths: list[str] | None = None,
        archived_path: str | None = None,
        full_sha256: str | None = None,
        partial_status: str | None = None,
        next_retry_at: float | None = None,
    ) -> Job:
        """Validate and persist a job state transition with timestamped log entry (§5.3, FR-05.2)."""
        with self._lock:
            job = self.get_job(job_id)
            if job is None:
                raise KeyError(f"Job not found: {job_id}")
            validate_transition(job.state, target)
            now = time.time()

            new_progress = job.progress if progress is None else max(0.0, min(1.0, float(progress)))
            if target == JobState.DONE:
                new_progress = 1.0
            new_error = error if error is not None else (None if target in {JobState.DONE, JobState.QUEUED} else job.error)
            new_retryable = job.retryable if retryable is None else retryable
            new_outputs = job.output_paths if output_paths is None else output_paths
            new_archived = job.archived_path if archived_path is None else archived_path
            new_sha = job.full_sha256 if full_sha256 is None else full_sha256
            new_partial = job.partial_status if partial_status is None else partial_status
            new_next_retry = next_retry_at if target == JobState.ERROR else None

            self._conn.execute(
                """
                UPDATE jobs SET
                    state = ?, progress = ?, error = ?, retryable = ?,
                    output_paths_json = ?, archived_path = ?, full_sha256 = ?,
                    partial_status = ?, next_retry_at = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    target.value,
                    new_progress,
                    new_error,
                    int(new_retryable),
                    json.dumps(new_outputs, ensure_ascii=False),
                    new_archived,
                    new_sha,
                    new_partial,
                    new_next_retry,
                    now,
                    job_id,
                ),
            )
            log_msg = message or f"Transitioned {job.state.value} -> {target.value}"
            self._log(job_id, target, log_msg, now)
            self._conn.commit()
            updated = self.get_job(job_id)
            assert updated is not None
            return updated

    def update_progress(self, job_id: str, progress: float) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE jobs SET progress = ?, updated_at = ? WHERE id = ?",
                (max(0.0, min(1.0, float(progress))), time.time(), job_id),
            )
            self._conn.commit()

    def save_checkpoint(self, job_id: str, checkpoint: dict[str, Any]) -> None:
        """Persist intermediate stage results so retries skip completed work (FR-05.6)."""
        with self._lock:
            self._conn.execute(
                "UPDATE jobs SET checkpoint_json = ?, updated_at = ? WHERE id = ?",
                (json.dumps(checkpoint, ensure_ascii=False), time.time(), job_id),
            )
            self._conn.commit()

    def record_failure(
        self,
        job_id: str,
        error_msg: str,
        *,
        retryable: bool,
        base_backoff_seconds: float = 5.0,
        partial_status: str = "",
        output_paths: list[str] | None = None,
    ) -> Job:
        """Record failure and compute exponential backoff if retryable & attempts remain (FR-05.5)."""
        with self._lock:
            job = self.get_job(job_id)
            if job is None:
                raise KeyError(f"Job not found: {job_id}")
            now = time.time()
            new_retry_count = job.retry_count + 1
            can_retry = retryable and (new_retry_count < job.max_retries)
            backoff = base_backoff_seconds * (2 ** max(0, new_retry_count - 1)) if can_retry else None
            next_at = (now + backoff) if backoff is not None else None

            self._conn.execute(
                "UPDATE jobs SET retry_count = ? WHERE id = ?",
                (new_retry_count, job_id),
            )
            return self.transition(
                job_id,
                JobState.ERROR,
                message=(
                    f"Transient error (attempt {new_retry_count}/{job.max_retries}, retry in {backoff:.1f}s): {error_msg}"
                    if can_retry and backoff is not None
                    else f"Failed (permanent={not retryable}): {error_msg}"
                ),
                error=error_msg,
                retryable=can_retry,
                next_retry_at=next_at,
                partial_status=partial_status,
                output_paths=output_paths,
            )

    def promote_due_retries(self, now: float | None = None) -> list[Job]:
        """Move retryable ERROR jobs whose backoff elapsed back to QUEUED (§5.3, FR-05.5)."""
        ts = now if now is not None else time.time()
        promoted: list[Job] = []
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM jobs
                WHERE state = ? AND retryable = 1 AND next_retry_at IS NOT NULL AND next_retry_at <= ?
                ORDER BY priority DESC, created_at ASC
                """,
                (JobState.ERROR.value, ts),
            ).fetchall()
            for r in rows:
                job = self.transition(
                    r["id"],
                    JobState.QUEUED,
                    message="Backoff elapsed; re-queued for retry",
                )
                promoted.append(job)
        return promoted

    def next_queued_jobs(self, limit: int = 10) -> list[Job]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM jobs
                WHERE state = ?
                ORDER BY priority DESC, created_at ASC
                LIMIT ?
                """,
                (JobState.QUEUED.value, limit),
            ).fetchall()
            return [_row_to_job(r) for r in rows]

    def manual_retry(self, job_id: str) -> Job:
        """Manually retry an ERROR job, preserving checkpoints (FR-05.3, FR-05.6)."""
        with self._lock:
            job = self.get_job(job_id)
            if job is None:
                raise KeyError(f"Job not found: {job_id}")
            if job.state != JobState.ERROR:
                raise ValueError(f"Only ERROR jobs can be retried (current state: {job.state.value})")
            self._conn.execute(
                "UPDATE jobs SET retry_count = 0, retryable = 0, next_retry_at = NULL WHERE id = ?",
                (job_id,),
            )
            return self.transition(job_id, JobState.QUEUED, message="Manual retry requested")

    def cancel_job(self, job_id: str) -> Job:
        with self._lock:
            job = self.get_job(job_id)
            if job is None:
                raise KeyError(f"Job not found: {job_id}")
            if job.state in TERMINAL_STATES:
                return job
            return self.transition(job_id, JobState.CANCELLED, message="Cancelled by user")

    def reprioritize(self, job_id: str, priority: int) -> Job:
        with self._lock:
            job = self.get_job(job_id)
            if job is None:
                raise KeyError(f"Job not found: {job_id}")
            self._conn.execute(
                "UPDATE jobs SET priority = ?, updated_at = ? WHERE id = ?",
                (int(priority), time.time(), job_id),
            )
            self._log(job_id, job.state, f"Priority updated to {priority}")
            self._conn.commit()
            updated = self.get_job(job_id)
            assert updated is not None
            return updated

    def delete_job(self, job_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
            self._conn.commit()
            return cur.rowcount > 0

    def recover_inflight_jobs(self) -> list[Job]:
        """Re-queue jobs interrupted by SIGKILL/power loss on daemon startup (NFR-03.4)."""
        recovered: list[Job] = []
        active_vals = [s.value for s in ACTIVE_STATES]
        placeholders = ",".join("?" for _ in active_vals)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM jobs WHERE state IN ({placeholders})",
                tuple(active_vals),
            ).fetchall()
            for r in rows:
                job = self.transition(
                    r["id"],
                    JobState.QUEUED,
                    message=f"Recovered interrupted job from {r['state']} after restart",
                    progress=0.0,
                )
                recovered.append(job)
        return recovered

    def queue_counts(self) -> dict[str, int]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT state, COUNT(*) AS cnt FROM jobs GROUP BY state"
            ).fetchall()
            return {r["state"]: int(r["cnt"]) for r in rows}
