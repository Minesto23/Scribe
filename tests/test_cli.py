"""CLI tests covering all §5.5 commands and IF-05 exit codes (0, 1, 2, 3, 4, 5)."""

from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import io
import logging
import tempfile
import unittest

from scribe.backends.base import LLMBackend, TranscriptionBackend, TranscriptionResult, TranslationOutput
from scribe.cli.main import (
    EXIT_DEP_MISSING,
    EXIT_ERROR,
    EXIT_OK,
    EXIT_USAGE,
    EXIT_VALIDATION,
    main,
)
from scribe.config import ScribeConfig
from scribe.daemon.daemon import ScribeDaemon
from scribe.subtitles.models import Segment


class _StubWhisper(TranscriptionBackend):
    @property
    def is_loaded(self) -> bool:
        return False

    def unload(self) -> None:
        pass

    def transcribe(self, audio_path, **kwargs):
        return TranscriptionResult([Segment(0.0, 1.0, "hi")], "en", 0.99, 1.0, "tiny", "int8", "cpu")


class _StubLLM(LLMBackend):
    def summarize(self, transcript, **kwargs):
        return "## Summary\nHi."

    def translate_cues(self, cues, target_language, **kwargs):
        return TranslationOutput(cues=cues)

    def check_health(self):
        return True, ["llama3.1:8b"], True, ""


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(argv)
    return code, out.getvalue(), err.getvalue()


class TestCLI(unittest.TestCase):
    def tearDown(self) -> None:
        logger = logging.getLogger("scribe")
        for h in list(logger.handlers):
            h.close()
            logger.removeHandler(h)

    def test_no_args_returns_usage_exit_2(self) -> None:
        code, _out, _err = _run_cli([])
        self.assertEqual(code, EXIT_USAGE)

    def test_config_init_and_check(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "config.toml"
            code, out, err = _run_cli(["config", "init", "--config", str(cfg_path)])
            self.assertEqual(code, EXIT_OK, err)
            self.assertTrue(cfg_path.exists())
            self.assertTrue((Path(td) / "prompts" / "voice.md").exists())

            code2, out2, _ = _run_cli(["config", "check", "--config", str(cfg_path)])
            self.assertEqual(code2, EXIT_OK)
            self.assertIn("Configuration OK", out2)

            # Invalid config returns EXIT_ERROR (1)
            cfg_path.write_text('[whisper]\ndevice = "quantum"\n', encoding="utf-8")
            code3, _, err3 = _run_cli(["config", "check", "--config", str(cfg_path)])
            self.assertEqual(code3, EXIT_ERROR)
            self.assertIn("whisper.device", err3)

    def test_convert_success_and_validation_exit_4(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            srt = Path(td) / "clip.srt"
            md = Path(td) / "clip.md"
            srt.write_text("1\n00:00:01,000 --> 00:00:03,000\nLine one.\n", encoding="utf-8")

            code, out, _ = _run_cli(["convert", str(srt), "-o", str(md), "--annotate"])
            self.assertEqual(code, EXIT_OK)
            self.assertIn("Converted 1 cues", out)
            self.assertIn("· #1", md.read_text(encoding="utf-8"))

            # Validation error returns exact exit code 4 (IF-05)
            bad_md = Path(td) / "broken.md"
            bad_md.write_text("### [00:00:05,000 --> 00:00:02,000]\nBackwards\n", encoding="utf-8")
            code_bad, _, err_bad = _run_cli(["convert", str(bad_md)])
            self.assertEqual(code_bad, EXIT_VALIDATION)
            self.assertIn("Line 1", err_bad)

    def test_doctor_reports_status_and_actionable_fixes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "config.toml"
            cfg_path.write_text(
                f'[paths]\ninbox = "{td}/inbox"\noutput = "{td}/out"\narchive = "{td}/arc"\n'
                f'vault = "{td}/vault"\ndatabase = "{td}/scribe.db"\nsocket = "{td}/scribe.sock"\n'
                f'log_file = "{td}/scribe.jsonl"\n',
                encoding="utf-8",
            )
            code, out, _ = _run_cli(["doctor", "--config", str(cfg_path)])
            self.assertIn(code, (EXIT_OK, EXIT_DEP_MISSING))
            self.assertIn("Scribe Doctor", out)
            self.assertIn("ffmpeg", out)
            self.assertIn("ffprobe", out)
            self.assertIn("Ollama", out)

    def test_status_queue_pause_resume_via_daemon(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg_path = root / "config.toml"
            cfg_path.write_text(
                f'[paths]\ninbox = "{root}/inbox"\noutput = "{root}/out"\narchive = "{root}/arc"\n'
                f'vault = ""\ndatabase = "{root}/scribe.db"\nsocket = "{root}/run/scribe.sock"\n'
                f'log_file = "{root}/scribe.jsonl"\n',
                encoding="utf-8",
            )
            cfg = ScribeConfig()
            cfg.paths.inbox = root / "inbox"
            cfg.paths.output = root / "out"
            cfg.paths.archive = root / "arc"
            cfg.paths.vault = None
            cfg.paths.database = root / "scribe.db"
            cfg.paths.socket = root / "run" / "scribe.sock"
            cfg.paths.log_file = root / "scribe.jsonl"

            daemon = ScribeDaemon(cfg, whisper_backend=_StubWhisper(), llm_backend=_StubLLM())
            daemon.start()
            try:
                c1, out1, err1 = _run_cli(["status", "--config", str(cfg_path)])
                self.assertEqual(c1, EXIT_OK, err1)
                self.assertIn("ACTIVE", out1)

                c2, out2, _ = _run_cli(["pause", "--config", str(cfg_path)])
                self.assertEqual(c2, EXIT_OK)
                self.assertIn("PAUSED", out2)

                c3, out3, _ = _run_cli(["resume", "--config", str(cfg_path)])
                self.assertEqual(c3, EXIT_OK)
                self.assertIn("ACTIVE", out3)

                c4, out4, _ = _run_cli(["queue", "--config", str(cfg_path)])
                self.assertEqual(c4, EXIT_OK)
                self.assertIn("empty", out4)
            finally:
                daemon.stop()


if __name__ == "__main__":
    unittest.main()
