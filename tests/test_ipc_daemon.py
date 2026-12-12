"""Integration tests for JSON-RPC 2.0 Unix socket IPC and ScribeDaemon."""

from pathlib import Path
import logging
import os
import tempfile
import time
import unittest

from scribe.backends.base import LLMBackend, TranscriptionBackend, TranscriptionResult, TranslationOutput
from scribe.config import ScribeConfig
from scribe.daemon.daemon import ScribeDaemon
from scribe.ipc.client import IPCClient, IPCVersionError
from scribe.queue.models import JobState
from scribe.subtitles.models import Segment


class _DummyWhisper(TranscriptionBackend):
    @property
    def is_loaded(self) -> bool:
        return False

    def unload(self) -> None:
        pass

    def transcribe(self, audio_path, **kwargs):
        return TranscriptionResult([Segment(0.0, 1.0, "ok")], "en", 0.99, 1.0, "tiny", "int8", "cpu")


class _DummyLLM(LLMBackend):
    def summarize(self, transcript, **kwargs):
        return "## Summary\nDone."

    def translate_cues(self, cues, target_language, **kwargs):
        return TranslationOutput(cues=cues)

    def check_health(self):
        return True, ["llama3.1:8b"], True, ""


class TestIPCDaemon(unittest.TestCase):
    def tearDown(self) -> None:
        logger = logging.getLogger("scribe")
        for h in list(logger.handlers):
            h.close()
            logger.removeHandler(h)

    def test_daemon_ipc_permissions_handshake_and_live_convert(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = ScribeConfig()
            cfg.paths.inbox = root / "inbox"
            cfg.paths.output = root / "output"
            cfg.paths.archive = root / "archive"
            cfg.paths.vault = None
            cfg.paths.database = root / "scribe.db"
            cfg.paths.socket = root / "run" / "scribe.sock"
            cfg.paths.log_file = root / "scribe.jsonl"
            cfg.watch.stable_seconds = 0.1
            cfg.watch.poll_interval_seconds = 0.1
            cfg.metrics.ipc_rate_hz = 5.0

            daemon = ScribeDaemon(
                cfg,
                whisper_backend=_DummyWhisper(),
                llm_backend=_DummyLLM(),
                install_signals=False,
            )
            daemon.start()
            try:
                # SEC-02 / IF-01: socket permissions must be 0600
                sock_mode = os.stat(cfg.paths.socket).st_mode & 0o777
                self.assertEqual(sock_mode, 0o600)

                # IF-04: incompatible protocol version raises clear IPCVersionError
                bad_client = IPCClient(cfg.paths.socket, protocol_version="9.9")
                with self.assertRaises(IPCVersionError):
                    bad_client.connect()

                # Valid client connects and subscribes to push events
                client = IPCClient(cfg.paths.socket)
                hs = client.connect(subscribe=True)
                self.assertEqual(hs["protocol_version"], "2.0")
                self.assertTrue(hs["subscribed"])

                try:
                    status = client.call("status")
                    self.assertEqual(status["status"], "ACTIVE")

                    # Pause and resume
                    self.assertEqual(client.call("pause")["status"], "PAUSED")
                    self.assertEqual(client.call("status")["status"], "PAUSED")
                    self.assertEqual(client.call("resume")["status"], "ACTIVE")

                    # Model update
                    m_res = client.call("set_model", {"whisper_model": "medium", "llm_model": "qwen2.5:7b"})
                    self.assertEqual(m_res["whisper_model"], "medium")
                    self.assertEqual(m_res["llm_model"], "qwen2.5:7b")

                    # Drop an SRT file into inbox/srt_to_md and wait for daemon to process it
                    dropped = cfg.paths.inbox_srt_to_md / "clip.srt"
                    dropped.write_text("1\n00:00:01,000 --> 00:00:02,500\nDaemon test!\n", encoding="utf-8")

                    deadline = time.time() + 5.0
                    done_job = None
                    while time.time() < deadline:
                        jobs = client.call("list_jobs")["jobs"]
                        if jobs and jobs[0]["state"] == JobState.DONE.value:
                            done_job = jobs[0]
                            break
                        time.sleep(0.1)

                    self.assertIsNotNone(done_job, "Daemon did not complete dropped SRT conversion in time")
                    assert done_job is not None
                    out_md = Path(done_job["output_paths"][0])
                    self.assertTrue(out_md.exists())
                    self.assertIn("### [00:00:01,000 --> 00:00:02,500]", out_md.read_text(encoding="utf-8"))
                    self.assertTrue(Path(done_job["archived_path"]).exists())

                    # Verify push events were received
                    events = client.drain_events()
                    event_names = {ev for ev, _ in events}
                    self.assertIn("job_updated", event_names)

                    # Job logs retrievable via IPC
                    log_resp = client.call("get_job_log", {"job_id": done_job["id"]})
                    self.assertGreaterEqual(len(log_resp["logs"]), 3)
                finally:
                    client.close()
            finally:
                daemon.stop()
                self.assertFalse(cfg.paths.socket.exists())


if __name__ == "__main__":
    unittest.main()
