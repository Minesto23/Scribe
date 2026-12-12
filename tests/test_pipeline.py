"""End-to-end tests for voice, video, and convert job pipelines including AC #3 checkpoint retry."""

from pathlib import Path
import subprocess
import tempfile
import threading
import unittest

from scribe.backends.base import (
    LLMBackend,
    TranscriptionBackend,
    TranscriptionResult,
    TransientBackendError,
    TranslationOutput,
)
from scribe.config import ScribeConfig
from scribe.media.ffmpeg import validate_srt_with_ffmpeg
from scribe.pipeline.processor import JobProcessor
from scribe.queue.models import JobMode, JobState
from scribe.queue.store import JobStore
from scribe.subtitles.models import Cue, Segment, WordTimestamp


class _FakeWhisper(TranscriptionBackend):
    def __init__(self) -> None:
        self.calls = 0

    @property
    def is_loaded(self) -> bool:
        return self.calls > 0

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
        cancel_event: threading.Event | None = None,
    ) -> TranscriptionResult:
        self.calls += 1
        words = [
            WordTimestamp(0.2, 0.5, "We"),
            WordTimestamp(0.5, 0.9, "must"),
            WordTimestamp(0.9, 1.3, "ship"),
            WordTimestamp(1.3, 1.8, "Scribe."),
        ]
        seg = Segment(start=0.2, end=1.8, text="We must ship Scribe.", words=words)
        if on_segment:
            on_segment(seg, 1.0)
        return TranscriptionResult(
            segments=[seg],
            language=language if (language and language != "auto") else "en",
            language_confidence=0.98,
            duration_seconds=2.0,
            model=model_size or "small",
            compute_type="int8",
            device="cpu",
        )


class _ToggleLLM(LLMBackend):
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.summarize_calls = 0

    def summarize(self, transcript: str, *, language: str = "en", cancel_event=None) -> str:
        self.summarize_calls += 1
        if self.fail:
            raise TransientBackendError("Connection refused to Ollama")
        return "## Summary\nShip Scribe v2.\n\n## Key Points\n- Core ready.\n\n## Action Items\n- [ ] Tag release."

    def translate_cues(
        self,
        cues: list[Cue],
        target_language: str,
        *,
        source_language: str = "",
        max_chars_per_line: int = 42,
        max_lines: int = 2,
        batch_size: int = 12,
        cancel_event=None,
    ) -> TranslationOutput:
        translated = [
            Cue(c.start_ms, c.end_ms, [f"[{target_language.upper()}] {c.text}"], index=c.index)
            for c in cues
        ]
        return TranslationOutput(cues=translated, warnings=[])

    def check_health(self):
        return (not self.fail, ["llama3.1:8b"], not self.fail, "" if not self.fail else "offline")


def _make_audio(path: Path) -> None:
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
            "sine=frequency=440:duration=1.2",
            str(path),
        ],
        check=True,
    )


def _make_video(path: Path) -> None:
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
            "color=c=blue:s=160x120:d=1.5",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=500:duration=1.5",
            "-c:v",
            "mpeg4",
            "-c:a",
            "aac",
            str(path),
        ],
        check=True,
    )


class TestPipelines(unittest.TestCase):
    def _make_cfg(self, root: Path) -> ScribeConfig:
        cfg = ScribeConfig()
        cfg.paths.inbox = root / "inbox"
        cfg.paths.output = root / "output"
        cfg.paths.archive = root / "archive"
        cfg.paths.vault = root / "vault"
        cfg.paths.database = root / "scribe.db"
        cfg.subtitles.emit_script_md = True
        return cfg

    def test_voice_ollama_down_transcript_only_then_retry_skips_whisper_ac3(self) -> None:
        """Acceptance Criterion #3: Ollama failure saves transcript_only; retry completes without re-transcribing."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = self._make_cfg(root)
            store = JobStore(cfg.paths.database)
            whisper = _FakeWhisper()
            llm = _ToggleLLM(fail=True)
            processor = JobProcessor(cfg, store, whisper, llm, archive_enabled=True)
            try:
                audio = root / "inbox" / "voice" / "sprint review.wav"
                audio.parent.mkdir(parents=True)
                _make_audio(audio)

                job, _ = store.enqueue(audio, JobMode.VOICE)
                res1 = processor.process_job(job.id)
                self.assertTrue(res1.partial)
                self.assertEqual(res1.job.state, JobState.ERROR)
                self.assertTrue(res1.job.retryable)
                self.assertEqual(whisper.calls, 1)
                self.assertTrue(audio.exists())  # Not archived until complete!

                # Partial output written with status: transcript_only
                self.assertEqual(len(res1.outputs), 2)  # output/voice + vault
                md_text = res1.outputs[0].read_text(encoding="utf-8")
                self.assertIn("status: transcript_only", md_text)
                self.assertIn("Connection refused to Ollama", md_text)
                self.assertIn("We must ship Scribe.", md_text)

                # Now Ollama recovers; manual retry must reuse checkpoint (whisper.calls stays 1!)
                llm.fail = False
                store.manual_retry(job.id)
                res2 = processor.process_job(job.id)
                self.assertFalse(res2.partial)
                self.assertEqual(res2.job.state, JobState.DONE)
                self.assertEqual(whisper.calls, 1)
                self.assertEqual(llm.summarize_calls, 2)
                self.assertFalse(audio.exists())  # Archived on full completion
                self.assertTrue(Path(res2.job.archived_path).exists())

                updated_md = res2.outputs[0].read_text(encoding="utf-8")
                self.assertIn("status: complete", updated_md)
                self.assertIn("error: null", updated_md)
                self.assertIn("- [ ] Tag release.", updated_md)
            finally:
                store.close()

    def test_video_pipeline_generates_valid_srt_and_translation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = self._make_cfg(root)
            store = JobStore(cfg.paths.database)
            whisper = _FakeWhisper()
            llm = _ToggleLLM(fail=False)
            processor = JobProcessor(cfg, store, whisper, llm, archive_enabled=True)
            try:
                vid = root / "inbox" / "video" / "demo clip.mkv"
                vid.parent.mkdir(parents=True)
                _make_video(vid)

                job, _ = store.enqueue(vid, JobMode.VIDEO, translate_to="es")
                res = processor.process_job(job.id)
                self.assertEqual(res.job.state, JobState.DONE)
                srt_files = [p for p in res.outputs if p.suffix == ".srt"]
                md_files = [p for p in res.outputs if p.suffix == ".md"]
                self.assertEqual(len(srt_files), 1)
                self.assertEqual(len(md_files), 1)
                self.assertEqual(srt_files[0].name, "demo clip.es.srt")
                self.assertIn("[ES] We must ship Scribe.", srt_files[0].read_text(encoding="utf-8"))

                ok, err = validate_srt_with_ffmpeg(srt_files[0])
                self.assertTrue(ok, err)
            finally:
                store.close()

    def test_convert_pipeline_srt_to_md_and_back(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = self._make_cfg(root)
            store = JobStore(cfg.paths.database)
            processor = JobProcessor(cfg, store, _FakeWhisper(), _ToggleLLM(), archive_enabled=False)
            try:
                src_srt = root / "sample.srt"
                src_srt.write_text("1\n00:00:01,000 --> 00:00:03,000\nHello world.\n", encoding="utf-8")
                j1, _ = store.enqueue(src_srt, JobMode.SRT_TO_MD)
                r1 = processor.process_job(j1.id)
                self.assertEqual(r1.job.state, JobState.DONE)
                md_out = r1.outputs[0]
                self.assertEqual(md_out.parent, cfg.paths.output_convert)

                j2, _ = store.enqueue(md_out, JobMode.MD_TO_SRT)
                r2 = processor.process_job(j2.id)
                self.assertEqual(r2.job.state, JobState.DONE)
                self.assertEqual(
                    r2.outputs[0].read_text(encoding="utf-8"),
                    src_srt.read_text(encoding="utf-8"),
                )
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
