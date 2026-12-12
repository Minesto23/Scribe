"""End-to-end job pipelines with checkpointing, atomic outputs, verification, and archiving."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable
import logging
import threading

from scribe.backends.base import (
    BackendError,
    LLMBackend,
    PermanentBackendError,
    TranscriptionBackend,
    TranscriptionResult,
    TransientBackendError,
)
from scribe.config import ScribeConfig
from scribe.media.ffmpeg import (
    MediaCancelledError,
    MediaError,
    extract_audio_wav,
    mux_srt_into_mkv,
    probe_media,
)
from scribe.queue.models import Job, JobMode, JobState
from scribe.queue.store import JobStore
from scribe.subtitles.converter import ConversionError, convert_file, format_md, format_srt, parse_srt
from scribe.subtitles.formatter import format_segments_to_cues
from scribe.subtitles.models import Segment, WordTimestamp
from scribe.utils.fs import (
    DiskSpaceError,
    atomic_write_text,
    compute_full_sha256,
    move_to_archive,
    resolve_collision_safe_path,
    sanitize_slug,
)
from scribe.version import __version__

logger = logging.getLogger("scribe.pipeline")


def _format_duration_hms(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _serialize_transcription(res: TranscriptionResult) -> dict[str, Any]:
    return {
        "language": res.language,
        "language_confidence": res.language_confidence,
        "duration_seconds": res.duration_seconds,
        "model": res.model,
        "compute_type": res.compute_type,
        "device": res.device,
        "segments": [
            {
                "start": seg.start,
                "end": seg.end,
                "text": seg.text,
                "avg_logprob": seg.avg_logprob,
                "no_speech_prob": seg.no_speech_prob,
                "words": [
                    {
                        "start": w.start,
                        "end": w.end,
                        "word": w.word,
                        "probability": w.probability,
                    }
                    for w in seg.words
                ],
            }
            for seg in res.segments
        ],
    }


def _deserialize_transcription(data: dict[str, Any]) -> TranscriptionResult:
    segments = [
        Segment(
            start=float(s["start"]),
            end=float(s["end"]),
            text=str(s["text"]),
            avg_logprob=float(s.get("avg_logprob", -0.2)),
            no_speech_prob=float(s.get("no_speech_prob", 0.0)),
            words=[
                WordTimestamp(
                    start=float(w["start"]),
                    end=float(w["end"]),
                    word=str(w["word"]),
                    probability=float(w.get("probability", 1.0)),
                )
                for w in s.get("words", [])
            ],
        )
        for s in data.get("segments", [])
    ]
    return TranscriptionResult(
        segments=segments,
        language=str(data.get("language", "und")),
        language_confidence=float(data.get("language_confidence", 0.0)),
        duration_seconds=float(data.get("duration_seconds", 0.0)),
        model=str(data.get("model", "")),
        compute_type=str(data.get("compute_type", "")),
        device=str(data.get("device", "")),
    )


def _yaml_quote(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")
    return f'"{escaped}"'


def render_voice_markdown(
    *,
    recorded_at: datetime,
    duration_seconds: float,
    source_filename: str,
    source_sha256: str,
    transcription: TranscriptionResult,
    llm_model: str | None,
    status: str,
    error: str | None,
    summary_markdown: str | None,
    include_raw_transcript: bool = True,
) -> str:
    """Render voice-note Markdown with §5.2 YAML frontmatter and untrusted summary text (FR-02.7, SEC-03)."""
    err_field = "null" if error is None else _yaml_quote(error)
    llm_field = "null" if not llm_model else llm_model
    frontmatter = "\n".join(
        [
            "---",
            f"date: {recorded_at.replace(microsecond=0).isoformat()}",
            f'duration: "{_format_duration_hms(duration_seconds)}"',
            f"source_file: {_yaml_quote(source_filename)}",
            f"source_sha256: {source_sha256}",
            f"language: {transcription.language}",
            f"language_confidence: {transcription.language_confidence:.2f}",
            f"whisper_model: {transcription.model}",
            f"compute_type: {transcription.compute_type}",
            f"llm_model: {llm_field}",
            f"status: {status}",
            f"error: {err_field}",
            "tags: [voice-note]",
            f"scribe_version: {__version__}",
            "---",
        ]
    )

    sections = [frontmatter]
    if summary_markdown:
        sections.append(summary_markdown.strip())
    elif status == "transcript_only":
        sections.append(
            "## Summary\n"
            "> Summary unavailable (LLM stage failed or skipped). Raw transcript preserved below."
        )

    if include_raw_transcript or not summary_markdown:
        raw_text = transcription.full_text or "(No speech detected)"
        sections.append(
            "<details>\n"
            "<summary>Raw Transcript</summary>\n\n"
            f"{raw_text}\n"
            "</details>"
        )

    return "\n\n".join(sections) + "\n"


def _verify_file_non_empty(path: Path) -> None:
    if not path.exists() or path.stat().st_size == 0:
        raise RuntimeError(f"Output verification failed: {path} is missing or empty")


def _verify_srt_parseable(path: Path) -> None:
    _verify_file_non_empty(path)
    res = parse_srt(path.read_text(encoding="utf-8"))
    if not res.is_valid:
        raise RuntimeError(f"Generated SRT failed verification: {res.errors[0].format_human()}")


@dataclass
class JobExecutionResult:
    job: Job
    outputs: list[Path] = field(default_factory=list)
    partial: bool = False
    warnings: list[str] = field(default_factory=list)


EventCallback = Callable[[str, dict[str, Any]], None]


class JobProcessor:
    """Executes Scribe jobs against Whisper, Ollama, FFmpeg, and the SRT<->MD converter."""

    def __init__(
        self,
        cfg: ScribeConfig,
        store: JobStore,
        whisper_backend: TranscriptionBackend,
        llm_backend: LLMBackend,
        *,
        on_event: EventCallback | None = None,
        archive_enabled: bool = True,
    ) -> None:
        self.cfg = cfg
        self.store = store
        self.whisper = whisper_backend
        self.llm = llm_backend
        self.on_event = on_event
        self.archive_enabled = archive_enabled

    def _emit(self, event_name: str, payload: dict[str, Any]) -> None:
        if self.on_event is not None:
            try:
                self.on_event(event_name, payload)
            except Exception:
                pass

    def _transition(self, job_id: str, state: JobState, message: str = "", **kwargs: Any) -> Job:
        job = self.store.transition(job_id, state, message=message, **kwargs)
        self._emit("job_updated", job.to_dict())
        return job

    def _check_cancelled(self, cancel_event: threading.Event | None) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Job cancelled")

    def process_job(
        self,
        job_id: str,
        *,
        cancel_event: threading.Event | None = None,
        archive_override: bool | None = None,
    ) -> JobExecutionResult:
        """Run a job through its state machine and persist results/checkpoints."""
        job = self.store.get_job(job_id)
        if job is None:
            raise KeyError(f"Job not found: {job_id}")
        should_archive = self.archive_enabled if archive_override is None else archive_override

        try:
            if job.mode == JobMode.VOICE:
                return self._run_voice(job, cancel_event=cancel_event, should_archive=should_archive)
            if job.mode == JobMode.VIDEO:
                return self._run_video(job, cancel_event=cancel_event, should_archive=should_archive)
            if job.mode in (JobMode.SRT_TO_MD, JobMode.MD_TO_SRT):
                return self._run_convert(job, cancel_event=cancel_event, should_archive=should_archive)
            raise PermanentBackendError(f"Unsupported job mode: {job.mode}")
        except (InterruptedError, MediaCancelledError):
            current = self.store.get_job(job_id)
            if current and current.state != JobState.CANCELLED:
                current = self._transition(job_id, JobState.CANCELLED, "Job cancelled")
            return JobExecutionResult(job=current or job)
        except (MediaError, ConversionError, DiskSpaceError, PermanentBackendError, FileNotFoundError) as exc:
            failed = self.store.record_failure(job_id, str(exc), retryable=False)
            self._emit("job_updated", failed.to_dict())
            return JobExecutionResult(job=failed)
        except TransientBackendError as exc:
            failed = self.store.record_failure(job_id, str(exc), retryable=True)
            self._emit("job_updated", failed.to_dict())
            return JobExecutionResult(job=failed)
        except Exception as exc:
            logger.exception("Unhandled error while processing job %s", job_id)
            failed = self.store.record_failure(job_id, str(exc), retryable=False)
            self._emit("job_updated", failed.to_dict())
            return JobExecutionResult(job=failed)

    def _run_voice(
        self,
        job: Job,
        *,
        cancel_event: threading.Event | None,
        should_archive: bool,
    ) -> JobExecutionResult:
        source = Path(job.source_path)
        self._check_cancelled(cancel_event)
        job = self._transition(job.id, JobState.PREPARING, "Probing audio file", progress=0.05)

        info = probe_media(source)
        if not info.has_audio:
            raise MediaError(f"Audio file '{source.name}' contains no audio stream")
        sha = job.full_sha256 or compute_full_sha256(source)
        recorded_at = info.creation_time or datetime.fromtimestamp(source.stat().st_mtime)
        recorded_at = recorded_at.replace(tzinfo=None)

        checkpoint = dict(job.checkpoint)
        self._check_cancelled(cancel_event)

        # Stage: TRANSCRIBING (skip if already checkpointed per FR-05.6)
        if "transcription" in checkpoint:
            transcription = _deserialize_transcription(checkpoint["transcription"])
            job = self._transition(
                job.id,
                JobState.TRANSCRIBING,
                "Loaded transcription from checkpoint",
                progress=0.65,
                full_sha256=sha,
            )
        else:
            job = self._transition(
                job.id,
                JobState.TRANSCRIBING,
                "Transcribing audio with Whisper",
                progress=0.10,
                full_sha256=sha,
            )

            def _on_seg(seg: Segment, ratio: float) -> None:
                mapped = 0.10 + (0.55 * ratio)
                self.store.update_progress(job.id, mapped)
                self._emit(
                    "segment_transcribed",
                    {
                        "job_id": job.id,
                        "start": seg.start,
                        "end": seg.end,
                        "text": seg.text,
                        "progress": round(mapped, 4),
                    },
                )

            transcription = self.whisper.transcribe(
                source,
                language=job.language,
                model_size=job.model or self.cfg.whisper.model,
                word_timestamps=False,
                on_segment=_on_seg,
                cancel_event=cancel_event,
            )
            checkpoint["transcription"] = _serialize_transcription(transcription)
            self.store.save_checkpoint(job.id, checkpoint)

        self._check_cancelled(cancel_event)

        # Stage: SUMMARIZING
        summary_md: str | None = None
        status = "complete"
        llm_error: str | None = None
        llm_model: str | None = None

        if job.no_llm:
            status = "transcript_only"
        else:
            llm_model = self.cfg.llm.model
            job = self._transition(
                job.id,
                JobState.SUMMARIZING,
                f"Summarizing transcript with {llm_model}",
                progress=0.72,
            )
            try:
                summary_md = self.llm.summarize(
                    transcription.full_text,
                    language=transcription.language,
                    cancel_event=cancel_event,
                )
            except (TransientBackendError, BackendError) as exc:
                # NFR-03.2: preserve raw transcript with status: transcript_only and mark retryable
                status = "transcript_only"
                llm_error = str(exc)
                logger.warning("LLM failed for job %s; saving transcript_only: %s", job.id, exc)

        self._check_cancelled(cancel_event)

        # Stage: WRITING
        job = self._transition(job.id, JobState.WRITING, "Writing Markdown output", progress=0.90)
        markdown = render_voice_markdown(
            recorded_at=recorded_at,
            duration_seconds=info.duration_seconds or transcription.duration_seconds,
            source_filename=source.name,
            source_sha256=sha,
            transcription=transcription,
            llm_model=llm_model,
            status=status,
            error=llm_error,
            summary_markdown=summary_md,
            include_raw_transcript=self.cfg.llm.include_raw_transcript,
        )

        # Deterministic collision-safe filename (FR-02.8); reuse existing partial path on retry
        out_dir = Path(job.output_dir) if job.output_dir else self.cfg.paths.output_voice
        slug = sanitize_slug(source.stem)
        base_name = f"{recorded_at.strftime('%Y-%m-%d_%H%M')}_{slug}.md"

        prev_primary = checkpoint.get("primary_output")
        if prev_primary and Path(prev_primary).parent == out_dir:
            primary_path = Path(prev_primary)
        else:
            primary_path = resolve_collision_safe_path(out_dir / base_name)
            checkpoint["primary_output"] = str(primary_path)
            self.store.save_checkpoint(job.id, checkpoint)

        file_mode = self.cfg.logging.output_file_mode
        atomic_write_text(primary_path, markdown, file_mode=file_mode)
        _verify_file_non_empty(primary_path)

        written_paths = [primary_path]
        if self.cfg.paths.vault is not None and not job.output_dir:
            prev_vault = checkpoint.get("vault_output")
            if prev_vault and Path(prev_vault).parent == self.cfg.paths.vault:
                vault_path = Path(prev_vault)
            else:
                vault_path = resolve_collision_safe_path(self.cfg.paths.vault / base_name)
                checkpoint["vault_output"] = str(vault_path)
                self.store.save_checkpoint(job.id, checkpoint)
            atomic_write_text(vault_path, markdown, file_mode=file_mode)
            _verify_file_non_empty(vault_path)
            written_paths.append(vault_path)

        # If LLM failed, keep source unarchived and mark job retryable with partial output (NFR-03.2)
        if llm_error is not None:
            failed = self.store.record_failure(
                job.id,
                llm_error,
                retryable=True,
                partial_status="transcript_only",
                output_paths=[str(p) for p in written_paths],
            )
            self._emit("job_updated", failed.to_dict())
            return JobExecutionResult(job=failed, outputs=written_paths, partial=True)

        # Verify outputs on disk before archiving source (NFR-03.3)
        archived_str = ""
        if should_archive and self.cfg.watch.archive_on_success and source.exists():
            archived_str = str(move_to_archive(source, self.cfg.paths.archive))

        done = self._transition(
            job.id,
            JobState.DONE,
            "Voice note processed successfully",
            progress=1.0,
            output_paths=[str(p) for p in written_paths],
            archived_path=archived_str,
            partial_status="",
        )
        return JobExecutionResult(job=done, outputs=written_paths, partial=False)

    def _run_video(
        self,
        job: Job,
        *,
        cancel_event: threading.Event | None,
        should_archive: bool,
    ) -> JobExecutionResult:
        source = Path(job.source_path)
        self._check_cancelled(cancel_event)
        job = self._transition(job.id, JobState.PREPARING, "Probing video and extracting audio", progress=0.05)

        info = probe_media(source)
        if not info.has_audio:
            raise MediaError(f"Video file '{source.name}' contains no audio track")
        sha = job.full_sha256 or compute_full_sha256(source)

        checkpoint = dict(job.checkpoint)
        wav_path: Path | None = None
        warnings: list[str] = []

        try:
            # Stage: TRANSCRIBING (reuse checkpoint if present)
            if "transcription" in checkpoint:
                transcription = _deserialize_transcription(checkpoint["transcription"])
                job = self._transition(
                    job.id,
                    JobState.TRANSCRIBING,
                    "Loaded transcription from checkpoint",
                    progress=0.65,
                    full_sha256=sha,
                )
            else:
                wav_path = extract_audio_wav(
                    source,
                    info=info,
                    audio_track=self.cfg.subtitles.audio_track,
                    prefer_language=self.cfg.subtitles.prefer_language or job.language,
                    cancel_event=cancel_event,
                )
                self._check_cancelled(cancel_event)
                job = self._transition(
                    job.id,
                    JobState.TRANSCRIBING,
                    "Transcribing video audio with Whisper",
                    progress=0.12,
                    full_sha256=sha,
                )

                def _on_seg(seg: Segment, ratio: float) -> None:
                    mapped = 0.12 + (0.55 * ratio)
                    self.store.update_progress(job.id, mapped)
                    self._emit(
                        "segment_transcribed",
                        {
                            "job_id": job.id,
                            "start": seg.start,
                            "end": seg.end,
                            "text": seg.text,
                            "progress": round(mapped, 4),
                        },
                    )

                transcription = self.whisper.transcribe(
                    wav_path,
                    language=job.language,
                    model_size=job.model or self.cfg.whisper.model,
                    word_timestamps=True,
                    on_segment=_on_seg,
                    cancel_event=cancel_event,
                )
                checkpoint["transcription"] = _serialize_transcription(transcription)
                self.store.save_checkpoint(job.id, checkpoint)
        finally:
            # FR-03.2: always remove temporary extracted WAV on success, failure, and cancel
            if wav_path is not None:
                wav_path.unlink(missing_ok=True)

        self._check_cancelled(cancel_event)
        cues = format_segments_to_cues(transcription.segments, self.cfg.subtitles)

        # Stage: TRANSLATING (optional, FR-03.6)
        target_lang = job.translate_to or self.cfg.subtitles.translate_to
        out_lang = transcription.language or "und"
        if target_lang and not job.no_llm:
            job = self._transition(
                job.id,
                JobState.TRANSLATING,
                f"Translating {len(cues)} cues to '{target_lang}'",
                progress=0.72,
            )
            trans_out = self.llm.translate_cues(
                cues,
                target_lang,
                source_language=transcription.language,
                max_chars_per_line=self.cfg.subtitles.max_chars_per_line,
                max_lines=self.cfg.subtitles.max_lines,
                batch_size=self.cfg.subtitles.translation_batch_size,
                cancel_event=cancel_event,
            )
            cues = trans_out.cues
            warnings.extend(trans_out.warnings)
            for w in trans_out.warnings:
                self.store.append_log(job.id, f"WARNING: {w}")
            out_lang = target_lang

        self._check_cancelled(cancel_event)

        # Stage: WRITING
        job = self._transition(job.id, JobState.WRITING, "Writing SRT subtitles", progress=0.90)
        out_dir = Path(job.output_dir) if job.output_dir else self.cfg.paths.output_video
        srt_text = format_srt(cues, line_ending=self.cfg.subtitles.line_ending, bom=False)

        # FR-03.8: <basename>.<lang>.srt
        srt_name = f"{source.stem}.{out_lang}.srt"
        srt_path = resolve_collision_safe_path(out_dir / srt_name)
        file_mode = self.cfg.logging.output_file_mode
        atomic_write_text(srt_path, srt_text, file_mode=file_mode)
        if cues:
            _verify_srt_parseable(srt_path)
        written_paths = [srt_path]

        if self.cfg.subtitles.emit_script_md:
            md_text = format_md(
                cues,
                frontmatter={"source": source.name, "language": out_lang},
            )
            md_path = resolve_collision_safe_path(out_dir / f"{source.stem}.{out_lang}.md")
            atomic_write_text(md_path, md_text, file_mode=file_mode)
            written_paths.append(md_path)

        if self.cfg.subtitles.mux_mkv:
            muxed = mux_srt_into_mkv(source, srt_path, out_dir, language=out_lang)
            written_paths.append(muxed)

        archived_str = ""
        if should_archive and self.cfg.watch.archive_on_success and source.exists():
            archived_str = str(move_to_archive(source, self.cfg.paths.archive))

        done = self._transition(
            job.id,
            JobState.DONE,
            f"Generated {len(cues)} subtitle cues ({out_lang})",
            progress=1.0,
            output_paths=[str(p) for p in written_paths],
            archived_path=archived_str,
        )
        return JobExecutionResult(job=done, outputs=written_paths, warnings=warnings)

    def _run_convert(
        self,
        job: Job,
        *,
        cancel_event: threading.Event | None,
        should_archive: bool,
    ) -> JobExecutionResult:
        source = Path(job.source_path)
        self._check_cancelled(cancel_event)
        job = self._transition(job.id, JobState.PREPARING, f"Validating {source.name}", progress=0.15)
        sha = job.full_sha256 or compute_full_sha256(source)

        out_dir = Path(job.output_dir) if job.output_dir else self.cfg.paths.output_convert
        direction = job.mode.value
        out_ext = ".md" if direction == "srt_to_md" else ".srt"
        dest = resolve_collision_safe_path(out_dir / f"{source.stem}{out_ext}")

        job = self._transition(
            job.id,
            JobState.WRITING,
            f"Converting {source.name} -> {dest.name}",
            progress=0.70,
            full_sha256=sha,
        )
        val_res = convert_file(
            source,
            dest,
            direction=direction,
            annotate=bool(job.params.get("annotate", False)),
            sort=bool(job.params.get("sort", False)),
            line_ending=self.cfg.subtitles.line_ending,
            include_frontmatter=bool(job.params.get("frontmatter", False)),
            file_mode=self.cfg.logging.output_file_mode,
        )
        _verify_file_non_empty(dest)
        if direction == "md_to_srt" and val_res.cues:
            _verify_srt_parseable(dest)

        warnings = [w.format_human() for w in val_res.warnings]
        for w in warnings:
            self.store.append_log(job.id, f"WARNING: {w}")

        archived_str = ""
        if should_archive and self.cfg.watch.archive_on_success and source.exists():
            archived_str = str(move_to_archive(source, self.cfg.paths.archive))

        done = self._transition(
            job.id,
            JobState.DONE,
            f"Converted {len(val_res.cues)} cues ({len(warnings)} warnings)",
            progress=1.0,
            output_paths=[str(dest)],
            archived_path=archived_str,
        )
        return JobExecutionResult(job=done, outputs=[dest], warnings=warnings)
