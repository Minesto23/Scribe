"""End-to-end acceptance tests covering SRS §7 Acceptance Criteria #1, #2, #4, and #7."""

from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import json
import logging
import subprocess
import tempfile
import threading
import time
import unittest

from scribe.backends.base import TranscriptionBackend, TranscriptionResult
from scribe.backends.ollama import OllamaBackend
from scribe.config import ScribeConfig
from scribe.daemon.daemon import ScribeDaemon
from scribe.media.ffmpeg import validate_srt_with_ffmpeg
from scribe.queue.models import JobState
from scribe.subtitles.converter import parse_srt
from scribe.subtitles.models import Segment, WordTimestamp


class _AcceptanceWhisper(TranscriptionBackend):
    def __init__(self, delay: float = 0.0) -> None:
        self.delay = delay
        self.invocations = 0

    @property
    def is_loaded(self) -> bool:
        return self.invocations > 0

    def unload(self) -> None:
        pass

    def transcribe(
        self,
        audio_path: Path,
        *,
        language: str | None = None,
        model_size: str | None = None,
        word_timestamps: bool = True,
        on_segment=None,
        cancel_event=None,
    ) -> TranscriptionResult:
        self.invocations += 1
        if self.delay > 0:
            time.sleep(self.delay)
        segs = [
            Segment(
                start=0.2,
                end=2.4,
                text="Welcome to the architecture review meeting.",
                words=[
                    WordTimestamp(0.2, 0.6, "Welcome"),
                    WordTimestamp(0.6, 0.8, "to"),
                    WordTimestamp(0.8, 1.0, "the"),
                    WordTimestamp(1.0, 1.6, "architecture"),
                    WordTimestamp(1.6, 2.0, "review"),
                    WordTimestamp(2.0, 2.4, "meeting."),
                ],
            ),
            Segment(
                start=2.6,
                end=4.8,
                text="Remember to update the deployment unit before Friday.",
                words=[
                    WordTimestamp(2.6, 3.0, "Remember"),
                    WordTimestamp(3.0, 3.2, "to"),
                    WordTimestamp(3.2, 3.6, "update"),
                    WordTimestamp(3.6, 3.8, "the"),
                    WordTimestamp(3.8, 4.2, "deployment"),
                    WordTimestamp(4.2, 4.5, "unit"),
                    WordTimestamp(4.5, 4.8, "Friday."),
                ],
            ),
        ]
        for idx, s in enumerate(segs, start=1):
            if on_segment:
                on_segment(s, idx / len(segs))
        return TranscriptionResult(
            segments=segs,
            language="en",
            language_confidence=0.99,
            duration_seconds=5.0,
            model=model_size or "large-v3",
            compute_type="int8_float16",
            device="cpu",
        )


def _start_local_ollama() -> tuple[HTTPServer, str, list[str]]:
    seen_hosts: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            pass

        def do_POST(self) -> None:
            seen_hosts.append(self.headers.get("Host", ""))
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            body = json.dumps(
                {
                    "message": {
                        "role": "assistant",
                        "content": (
                            "## Summary\nArchitecture review completed.\n\n"
                            "## Key Points\n- Reviewed deployment configuration.\n\n"
                            "## Action Items\n- [ ] Update deployment unit before Friday."
                        ),
                    }
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{port}", seen_hosts


def _make_m4a(path: Path) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2.0",
            "-c:a",
            "aac",
            str(path),
        ],
        check=True,
    )


def _make_mkv(path: Path) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=160x120:d=2.0",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=520:duration=2.0",
            "-c:v",
            "mpeg4",
            "-c:a",
            "aac",
            str(path),
        ],
        check=True,
    )


class TestAcceptanceCriteria(unittest.TestCase):
    def tearDown(self) -> None:
        logger = logging.getLogger("scribe")
        for h in list(logger.handlers):
            h.close()
            logger.removeHandler(h)

    def _make_cfg(self, root: Path, endpoint: str) -> ScribeConfig:
        cfg = ScribeConfig()
        cfg.paths.inbox = root / "inbox"
        cfg.paths.output = root / "output"
        cfg.paths.archive = root / "archive"
        cfg.paths.vault = root / "vault"
        cfg.paths.database = root / "scribe.db"
        cfg.paths.socket = root / "run" / "scribe.sock"
        cfg.paths.log_file = root / "scribe.jsonl"
        cfg.watch.stable_seconds = 0.1
        cfg.watch.poll_interval_seconds = 0.1
        cfg.llm.endpoint = endpoint
        return cfg

    def test_ac1_voice_drop_and_ac2_video_drop_zero_manual_action(self) -> None:
        """AC #1 (voice drop -> vault MD + archive) & AC #2 (video drop -> validated SRT) & AC #7 (loopback only)."""
        srv, endpoint, seen_hosts = _start_local_ollama()
        try:
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                cfg = self._make_cfg(root, endpoint)
                daemon = ScribeDaemon(
                    cfg,
                    whisper_backend=_AcceptanceWhisper(),
                    llm_backend=OllamaBackend(cfg.llm),
                )
                daemon.start()
                try:
                    # AC #1: Drop .m4a into inbox/voice
                    voice_in = cfg.paths.inbox_voice / "morning note.m4a"
                    _make_m4a(voice_in)

                    # AC #2: Drop .mkv into inbox/video
                    video_in = cfg.paths.inbox_video / "episode 01.mkv"
                    _make_mkv(video_in)

                    deadline = time.time() + 10.0
                    while time.time() < deadline:
                        jobs = daemon.store.list_jobs()
                        if len(jobs) == 2 and all(j.state == JobState.DONE for j in jobs):
                            break
                        time.sleep(0.1)

                    jobs = daemon.store.list_jobs()
                    self.assertEqual(len(jobs), 2)
                    self.assertTrue(all(j.state == JobState.DONE for j in jobs))

                    # Verify AC #1 voice outputs + vault + archive
                    vault_mds = list(cfg.paths.vault.glob("*.md"))
                    self.assertEqual(len(vault_mds), 1)
                    md_body = vault_mds[0].read_text(encoding="utf-8")
                    self.assertIn("status: complete", md_body)
                    self.assertIn("- [ ] Update deployment unit before Friday.", md_body)
                    self.assertIn("Raw Transcript", md_body)
                    self.assertFalse(voice_in.exists())

                    # Verify AC #2 video SRT passes both parse_srt and ffmpeg validation + FR-03.5 limits
                    srts = list(cfg.paths.output_video.glob("*.srt"))
                    self.assertEqual(len(srts), 1)
                    self.assertEqual(srts[0].name, "episode 01.en.srt")
                    parsed = parse_srt(srts[0].read_text(encoding="utf-8"))
                    self.assertTrue(parsed.is_valid)
                    for cue in parsed.cues:
                        self.assertLessEqual(len(cue.lines), cfg.subtitles.max_lines)
                        for ln in cue.lines:
                            self.assertLessEqual(len(ln), cfg.subtitles.max_chars_per_line)
                    ok, err = validate_srt_with_ffmpeg(srts[0])
                    self.assertTrue(ok, err)
                    self.assertFalse(video_in.exists())

                    # Verify AC #7: only loopback Ollama received requests
                    self.assertTrue(all(h.startswith("127.0.0.1:") for h in seen_hosts))
                finally:
                    daemon.stop()
        finally:
            srv.shutdown()
            srv.server_close()

    def test_ac4_crash_restart_produces_exactly_one_output_without_duplicates(self) -> None:
        """AC #4: Interrupted in-flight job recovers on daemon restart and yields exactly one output."""
        srv, endpoint, _ = _start_local_ollama()
        try:
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                cfg = self._make_cfg(root, endpoint)
                cfg.paths.inbox_voice.mkdir(parents=True, exist_ok=True)
                audio = cfg.paths.inbox_voice / "crash_test.m4a"
                _make_m4a(audio)

                # Simulate an in-flight job left behind by SIGKILL
                from scribe.queue.models import JobMode
                from scribe.queue.store import JobStore
                from scribe.utils.fs import compute_fast_fingerprint

                store = JobStore(cfg.paths.database)
                job, _ = store.enqueue(audio, JobMode.VOICE, fast_hash=compute_fast_fingerprint(audio))
                store.transition(job.id, JobState.PREPARING)
                store.transition(job.id, JobState.TRANSCRIBING)
                store.close()

                # Start fresh daemon: must recover job without creating a duplicate from watcher
                daemon = ScribeDaemon(
                    cfg,
                    whisper_backend=_AcceptanceWhisper(),
                    llm_backend=OllamaBackend(cfg.llm),
                )
                daemon.start()
                try:
                    deadline = time.time() + 10.0
                    while time.time() < deadline:
                        j = daemon.store.get_job(job.id)
                        if j and j.state == JobState.DONE:
                            break
                        time.sleep(0.1)

                    all_jobs = daemon.store.list_jobs()
                    self.assertEqual(len(all_jobs), 1)
                    self.assertEqual(all_jobs[0].state, JobState.DONE)
                    self.assertEqual(len(list(cfg.paths.output_voice.glob("*.md"))), 1)
                    self.assertEqual(len(list(cfg.paths.vault.glob("*.md"))), 1)
                finally:
                    daemon.stop()
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
