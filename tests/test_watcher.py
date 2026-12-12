"""Unit tests for InboxWatcher stability, temp-file filtering, rejection, and deduplication (FR-01, AC #6)."""

from pathlib import Path
import tempfile
import unittest

from scribe.config import ScribeConfig
from scribe.queue.models import JobMode, JobState
from scribe.queue.store import JobStore
from scribe.watcher.watcher import InboxWatcher


class TestInboxWatcher(unittest.TestCase):
    def _setup_env(self, root: Path, stable_seconds: float = 2.0) -> tuple[ScribeConfig, JobStore, InboxWatcher]:
        cfg = ScribeConfig()
        cfg.paths.inbox = root / "inbox"
        cfg.paths.output = root / "output"
        cfg.paths.archive = root / "archive"
        cfg.paths.database = root / "scribe.db"
        cfg.watch.stable_seconds = stable_seconds
        store = JobStore(cfg.paths.database)
        watcher = InboxWatcher(cfg, store)
        watcher.ensure_directories()
        return cfg, store, watcher

    def test_slow_throttled_file_not_queued_until_stable_ac6(self) -> None:
        """Acceptance Criterion #6: slowly written file is not processed until copy finishes."""
        with tempfile.TemporaryDirectory() as td:
            cfg, store, watcher = self._setup_env(Path(td), stable_seconds=2.0)
            try:
                f = cfg.paths.inbox_srt_to_md / "movie.srt"
                f.write_text("1\n00:00:01,000 --> 00:00:02,000\nPart 1", encoding="utf-8")

                # First seen at t=10.0 -> not stable yet
                self.assertEqual(watcher.scan_once(now=10.0), 0)
                # Still growing at t=11.5 -> resets stability clock!
                with f.open("a", encoding="utf-8") as h:
                    h.write("\nPart 2\n")
                self.assertEqual(watcher.scan_once(now=11.5), 0)
                # At t=13.0 (only 1.5s since last write) -> still not stable
                self.assertEqual(watcher.scan_once(now=13.0), 0)
                # At t=13.6 (>2.0s unchanged) -> now queued!
                self.assertEqual(watcher.scan_once(now=13.6), 1)
                jobs = store.list_jobs()
                self.assertEqual(len(jobs), 1)
                self.assertEqual(jobs[0].mode, JobMode.SRT_TO_MD)
            finally:
                store.close()

    def test_ignores_temp_files_and_rejects_unsupported_extensions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg, store, watcher = self._setup_env(Path(td), stable_seconds=0.0)
            try:
                (cfg.paths.inbox_voice / ".syncthing.note.m4a.tmp").write_bytes(b"partial")
                (cfg.paths.inbox_voice / "upload.part").write_bytes(b"partial")
                (cfg.paths.inbox_voice / "~temp.wav").write_bytes(b"partial")
                bad = cfg.paths.inbox_voice / "readme.txt"
                bad.write_text("not audio", encoding="utf-8")

                watcher.scan_once(now=100.0)
                self.assertEqual(len(store.list_jobs()), 0)
                self.assertFalse(bad.exists())
                self.assertTrue((cfg.paths.inbox_rejected / "readme.txt").exists())
                # Temp files stay untouched (not rejected, just ignored)
                self.assertTrue((cfg.paths.inbox_voice / "upload.part").exists())
            finally:
                store.close()

    def test_deduplication_skips_already_done_hash(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg, store, watcher = self._setup_env(Path(td), stable_seconds=0.0)
            try:
                f = cfg.paths.inbox_srt_to_md / "dup.srt"
                f.write_text("1\n00:00:01,000 --> 00:00:02,000\nHi\n", encoding="utf-8")
                self.assertEqual(watcher.scan_once(now=10.0), 1)
                job = store.list_jobs()[0]
                store.transition(job.id, JobState.PREPARING)
                store.transition(job.id, JobState.WRITING)
                store.transition(job.id, JobState.DONE)

                # Re-drop exact same content under a new filename -> skipped by hash deduplication
                f2 = cfg.paths.inbox_srt_to_md / "dup_copy.srt"
                f2.write_text("1\n00:00:01,000 --> 00:00:02,000\nHi\n", encoding="utf-8")
                self.assertEqual(watcher.scan_once(now=20.0), 0)
                self.assertEqual(len(store.list_jobs()), 1)
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
