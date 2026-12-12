"""Unit tests for atomic file I/O, hashing, archiving, sanitization, and logging."""

from datetime import datetime
from pathlib import Path
import json
import logging
import os
import tempfile
import unittest

from scribe.config import LoggingConfig
from scribe.logging_utils import configure_logging
from scribe.utils.fs import (
    DiskSpaceError,
    atomic_write_text,
    check_disk_space,
    compute_fast_fingerprint,
    compute_full_sha256,
    ensure_private_file,
    is_temp_or_ignored_filename,
    move_to_archive,
    move_to_rejected,
    resolve_collision_safe_path,
    sanitize_slug,
)


class TestFsUtils(unittest.TestCase):
    def test_atomic_write_and_no_leftover_tmp(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "sub" / "output.md"
            atomic_write_text(target, "hello scribe\n")
            self.assertEqual(target.read_text(encoding="utf-8"), "hello scribe\n")
            leftovers = [p.name for p in target.parent.iterdir()]
            self.assertEqual(leftovers, ["output.md"])

    def test_temp_filename_detection(self) -> None:
        self.assertTrue(is_temp_or_ignored_filename("foo.tmp"))
        self.assertTrue(is_temp_or_ignored_filename("movie.part"))
        self.assertTrue(is_temp_or_ignored_filename(".syncthing.note.m4a.tmp"))
        self.assertTrue(is_temp_or_ignored_filename("~lock.srt"))
        self.assertTrue(is_temp_or_ignored_filename("out.scribe.tmp"))
        self.assertFalse(is_temp_or_ignored_filename("meeting 2026.m4a"))

    def test_hashing_fast_and_full(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            f1 = Path(td) / "a.bin"
            f2 = Path(td) / "b.bin"
            data = b"A" * 4096 + b"B" * 4096
            f1.write_bytes(data)
            f2.write_bytes(data)
            self.assertEqual(compute_fast_fingerprint(f1), compute_fast_fingerprint(f2))
            self.assertEqual(compute_full_sha256(f1), compute_full_sha256(f2))
            f2.write_bytes(data + b"!")
            self.assertNotEqual(compute_fast_fingerprint(f1), compute_fast_fingerprint(f2))

    def test_sanitize_slug_blocks_traversal_and_control_chars(self) -> None:
        self.assertEqual(sanitize_slug("../../etc/passwd\x00\n"), "etc-passwd")
        self.assertEqual(sanitize_slug("Café Meeting #1!"), "café-meeting-1")
        self.assertEqual(sanitize_slug("///..."), "note")

    def test_collision_safe_archive_and_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src1 = root / "note.m4a"
            src2 = root / "note.m4a"
            archive = root / "archive"
            when = datetime(2026, 12, 12, 10, 0)

            src1.write_text("one", encoding="utf-8")
            dest1 = move_to_archive(src1, archive, when=when)
            self.assertEqual(dest1, archive / "2026-12" / "note.m4a")

            src2.write_text("two", encoding="utf-8")
            dest2 = move_to_archive(src2, archive, when=when)
            self.assertEqual(dest2, archive / "2026-12" / "note_1.m4a")
            self.assertEqual(dest1.read_text(encoding="utf-8"), "one")
            self.assertEqual(dest2.read_text(encoding="utf-8"), "two")

            bad = root / "weird.exe"
            bad.write_text("nope", encoding="utf-8")
            rej = move_to_rejected(bad, root / "_rejected")
            self.assertTrue(rej.exists())
            self.assertEqual(resolve_collision_safe_path(rej).name, "weird_1.exe")

    def test_disk_space_check(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            check_disk_space(Path(td), 1024)
            with self.assertRaises(DiskSpaceError):
                check_disk_space(Path(td), 10**18)

    def test_private_permissions_and_jsonl_redaction(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "scribe.jsonl"
            logger = configure_logging(log_path, LoggingConfig(log_transcript_content=False))
            logger.info(
                "job_step",
                extra={"job_id": "j1", "data": {"transcript": "secret audio text", "lang": "en"}},
            )
            for h in logger.handlers:
                h.flush()
            ensure_private_file(log_path)
            mode = os.stat(log_path).st_mode & 0o777
            self.assertEqual(mode, 0o600)

            entry = json.loads(log_path.read_text(encoding="utf-8").strip())
            self.assertEqual(entry["job_id"], "j1")
            self.assertEqual(entry["data"]["transcript"], "[REDACTED]")
            self.assertEqual(entry["data"]["lang"], "en")
            for h in list(logger.handlers):
                h.close()
                logger.removeHandler(h)


if __name__ == "__main__":
    unittest.main()
