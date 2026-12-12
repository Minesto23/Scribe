"""Unit tests for SQLite WAL job queue, state machine, backoff, and crash recovery."""

from pathlib import Path
import os
import sqlite3
import tempfile
import time
import unittest

from scribe.queue.models import InvalidTransitionError, JobMode, JobState
from scribe.queue.store import JobStore


class TestJobQueue(unittest.TestCase):
    def test_wal_mode_permissions_and_state_machine(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "scribe.db"
            store = JobStore(db)
            try:
                mode = os.stat(db).st_mode & 0o777
                self.assertEqual(mode, 0o600)
                conn = sqlite3.connect(str(db))
                journal = conn.execute("PRAGMA journal_mode;").fetchone()[0]
                conn.close()
                self.assertEqual(journal.lower(), "wal")

                job, created = store.enqueue("/tmp/a.m4a", JobMode.VOICE, fast_hash="h1")
                self.assertTrue(created)
                self.assertEqual(job.state, JobState.QUEUED)

                # Illegal transition directly from QUEUED -> DONE must fail
                with self.assertRaises(InvalidTransitionError):
                    store.transition(job.id, JobState.DONE)

                store.transition(job.id, JobState.PREPARING)
                store.transition(job.id, JobState.TRANSCRIBING)
                store.transition(job.id, JobState.SUMMARIZING)
                store.transition(job.id, JobState.WRITING)
                done = store.transition(job.id, JobState.DONE, "Finished")
                self.assertEqual(done.progress, 1.0)

                # Terminal state DONE cannot transition
                with self.assertRaises(InvalidTransitionError):
                    store.transition(job.id, JobState.QUEUED)

                logs = store.get_job_logs(job.id)
                self.assertEqual(len(logs), 6)
            finally:
                store.close()

    def test_deduplication_and_force_override(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = JobStore(Path(td) / "scribe.db")
            try:
                j1, c1 = store.enqueue("/tmp/n.m4a", JobMode.VOICE, fast_hash="fh1", full_sha256="sha1")
                self.assertTrue(c1)
                # In-flight duplicate ignored
                j_dup, c_dup = store.enqueue("/tmp/n.m4a", JobMode.VOICE, fast_hash="fh1")
                self.assertFalse(c_dup)
                self.assertEqual(j_dup.id, j1.id)

                store.transition(j1.id, JobState.PREPARING)
                store.transition(j1.id, JobState.WRITING)
                store.transition(j1.id, JobState.DONE)

                # DONE duplicate ignored unless force=True
                j_done_dup, c2 = store.enqueue("/tmp/n_copy.m4a", JobMode.VOICE, full_sha256="sha1")
                self.assertFalse(c2)
                self.assertEqual(j_done_dup.id, j1.id)

                j_forced, c3 = store.enqueue("/tmp/n_copy.m4a", JobMode.VOICE, full_sha256="sha1", force=True)
                self.assertTrue(c3)
                self.assertNotEqual(j_forced.id, j1.id)
            finally:
                store.close()

    def test_backoff_retry_and_crash_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = JobStore(Path(td) / "scribe.db")
            try:
                j1, _ = store.enqueue("/tmp/v1.m4a", JobMode.VOICE, max_retries=3)
                store.transition(j1.id, JobState.PREPARING)
                store.transition(j1.id, JobState.TRANSCRIBING)
                store.save_checkpoint(j1.id, {"transcription": {"language": "en"}})

                # Simulate SIGKILL: reopen store and recover inflight jobs
                store.close()
                store = JobStore(Path(td) / "scribe.db")
                recovered = store.recover_inflight_jobs()
                self.assertEqual(len(recovered), 1)
                self.assertEqual(recovered[0].state, JobState.QUEUED)
                self.assertEqual(recovered[0].checkpoint, {"transcription": {"language": "en"}})

                # Transient failure schedules backoff retry
                store.transition(j1.id, JobState.PREPARING)
                failed = store.record_failure(j1.id, "Ollama down", retryable=True, base_backoff_seconds=1.0)
                self.assertEqual(failed.state, JobState.ERROR)
                self.assertTrue(failed.retryable)
                self.assertIsNotNone(failed.next_retry_at)

                # Promote once backoff elapses
                promoted = store.promote_due_retries(now=(failed.next_retry_at or time.time()) + 0.1)
                self.assertEqual(len(promoted), 1)
                self.assertEqual(promoted[0].state, JobState.QUEUED)

                # Priority ordering
                j_low, _ = store.enqueue("/tmp/low.m4a", JobMode.VOICE, priority=1)
                j_high, _ = store.enqueue("/tmp/high.m4a", JobMode.VOICE, priority=10)
                queued = store.next_queued_jobs(limit=5)
                self.assertEqual(queued[0].id, j_high.id)

                store.reprioritize(j_low.id, 20)
                queued2 = store.next_queued_jobs(limit=5)
                self.assertEqual(queued2[0].id, j_low.id)
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
