"""faster-whisper transcription backend with offline enforcement, fallbacks, and OOM retry."""

from __future__ import annotations

from pathlib import Path
import gc
import logging
import os
import threading
import time

from scribe.backends.base import (
    DependencyMissingError,
    PermanentBackendError,
    SegmentCallback,
    TranscriptionBackend,
    TranscriptionResult,
)
from scribe.config import WhisperConfig
from scribe.subtitles.models import Segment, WordTimestamp

logger = logging.getLogger("scribe.backends.whisper")

_CUDA_COMPUTE_FALLBACK = ["int8_float16", "float16", "int8", "float32"]
_CPU_COMPUTE_FALLBACK = ["int8", "float32"]


def _resolve_device(requested: str) -> str:
    if requested in ("cuda", "cpu"):
        return requested
    try:
        import ctranslate2  # type: ignore[import-not-found]

        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda"
    except Exception:
        pass
    return "cpu"


def compute_fallback_order(device: str, requested_compute: str) -> list[str]:
    """Return ordered compute_type fallback chain starting with requested_compute (FR-02.2)."""
    base = list(_CUDA_COMPUTE_FALLBACK if device == "cuda" else _CPU_COMPUTE_FALLBACK)
    if requested_compute in base:
        base.remove(requested_compute)
        return [requested_compute, *base]
    # Requested GPU compute type on CPU falls back cleanly to CPU-compatible types
    if device == "cpu":
        return base
    return [requested_compute, *base]


def _is_oom_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return (
        isinstance(exc, MemoryError)
        or "out of memory" in msg
        or "cuda error: out of memory" in msg
        or "cublas_status_alloc_failed" in msg
    )


class FasterWhisperBackend(TranscriptionBackend):
    """faster-whisper backend with SEC-01 offline guard, FR-02.2 fallback, and NFR-03.5 OOM retry."""

    def __init__(self, cfg: WhisperConfig) -> None:
        self.cfg = cfg
        self._lock = threading.RLock()
        self._model = None
        self._loaded_key: tuple[str, str, str] | None = None  # (model_size, device, compute_type)
        self._last_used: float = 0.0

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._model is not None

    @property
    def active_compute_type(self) -> str:
        with self._lock:
            if self._loaded_key:
                return self._loaded_key[2]
            return self.cfg.compute_type

    @property
    def active_device(self) -> str:
        with self._lock:
            if self._loaded_key:
                return self._loaded_key[1]
            return _resolve_device(self.cfg.device)

    def unload(self) -> None:
        with self._lock:
            if self._model is not None:
                logger.info("Unloading Whisper model", extra={"data": {"loaded": self._loaded_key}})
                self._model = None
                self._loaded_key = None
                gc.collect()

    def unload_if_idle(self, idle_seconds: int | None = None) -> bool:
        """Unload model if idle longer than configured threshold (NFR-01.3)."""
        threshold = self.cfg.idle_unload_seconds if idle_seconds is None else idle_seconds
        if threshold <= 0:
            return False
        with self._lock:
            if self._model is not None and (time.monotonic() - self._last_used) >= threshold:
                self.unload()
                return True
        return False

    def _load_model(
        self,
        model_size: str,
        device: str,
        compute_type: str,
        *,
        offline: bool = True,
    ) -> tuple[object, str]:
        try:
            from faster_whisper import WhisperModel  # type: ignore[import-not-found]
        except ImportError as exc:
            raise DependencyMissingError(
                "faster-whisper is not installed. Install with: pip install 'scribe-media[whisper]'"
            ) from exc

        key_candidates = compute_fallback_order(device, compute_type)
        if self._model is not None and self._loaded_key == (model_size, device, key_candidates[0]):
            return self._model, key_candidates[0]

        self.unload()

        # SEC-01: enforce offline behavior during normal operation
        prev_offline = os.environ.get("HF_HUB_OFFLINE")
        if offline:
            os.environ["HF_HUB_OFFLINE"] = "1"
        try:
            last_exc: Exception | None = None
            for idx, ctype in enumerate(key_candidates):
                try:
                    kwargs: dict[str, object] = {
                        "device": device,
                        "compute_type": ctype,
                        "local_files_only": offline,
                    }
                    if self.cfg.cache_dir is not None:
                        kwargs["download_root"] = str(self.cfg.cache_dir)
                    model = WhisperModel(model_size, **kwargs)
                    if idx > 0:
                        logger.warning(
                            "Whisper compute_type fallback applied",
                            extra={
                                "data": {
                                    "requested": compute_type,
                                    "selected": ctype,
                                    "device": device,
                                }
                            },
                        )
                    self._model = model
                    self._loaded_key = (model_size, device, ctype)
                    self._last_used = time.monotonic()
                    return model, ctype
                except Exception as exc:
                    last_exc = exc
                    msg = str(exc).lower()
                    if "local_files_only" in msg or "cannot find the requested files" in msg:
                        raise PermanentBackendError(
                            f"Whisper model '{model_size}' is not cached locally. "
                            f"Run `scribe models pull {model_size}` first (offline mode enforced)."
                        ) from exc
                    logger.warning(
                        "Failed loading Whisper with compute_type=%s, trying fallback",
                        ctype,
                        extra={"data": {"error": str(exc)}},
                    )
            raise PermanentBackendError(
                f"Failed to load Whisper model '{model_size}' on {device}: {last_exc}"
            ) from last_exc
        finally:
            if offline:
                if prev_offline is None:
                    os.environ.pop("HF_HUB_OFFLINE", None)
                else:
                    os.environ["HF_HUB_OFFLINE"] = prev_offline

    def pull_model(self, model_size: str | None = None) -> Path:
        """Explicitly download a Whisper model to local cache (`scribe models pull`, SEC-01)."""
        target = model_size or self.cfg.model
        try:
            from faster_whisper import download_model  # type: ignore[import-not-found]
        except ImportError as exc:
            raise DependencyMissingError(
                "faster-whisper is not installed. Install with: pip install 'scribe-media[whisper]'"
            ) from exc

        output_dir = str(self.cfg.cache_dir) if self.cfg.cache_dir else None
        path_str = download_model(target, output_dir=output_dir)
        return Path(path_str)

    def _run_transcribe(
        self,
        model: object,
        audio_path: Path,
        *,
        language: str | None,
        word_timestamps: bool,
        beam_size: int,
        on_segment: SegmentCallback | None,
        cancel_event: threading.Event | None,
    ) -> tuple[list[Segment], str, float, float]:
        vad_params = {
            "min_silence_duration_ms": self.cfg.vad_min_silence_ms,
            "threshold": self.cfg.vad_threshold,
        }
        lang_arg = None if (not language or language == "auto") else language
        raw_segments, info = model.transcribe(  # type: ignore[attr-defined]
            str(audio_path),
            language=lang_arg,
            beam_size=beam_size,
            vad_filter=self.cfg.vad_filter,
            vad_parameters=vad_params,
            word_timestamps=word_timestamps,
            condition_on_previous_text=self.cfg.condition_on_previous_text,
        )
        duration = float(getattr(info, "duration", 0.0) or 0.0)
        detected_lang = str(getattr(info, "language", lang_arg or "und") or "und")
        lang_prob = float(getattr(info, "language_probability", 0.0) or 0.0)

        segments: list[Segment] = []
        for rs in raw_segments:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Transcription cancelled")
            words: list[WordTimestamp] = []
            if getattr(rs, "words", None):
                for w in rs.words:
                    words.append(
                        WordTimestamp(
                            start=float(w.start),
                            end=float(w.end),
                            word=str(w.word),
                            probability=float(getattr(w, "probability", 1.0)),
                        )
                    )
            seg = Segment(
                start=float(rs.start),
                end=float(rs.end),
                text=str(rs.text).strip(),
                words=words,
                avg_logprob=float(getattr(rs, "avg_logprob", -0.2)),
                no_speech_prob=float(getattr(rs, "no_speech_prob", 0.0)),
            )
            segments.append(seg)
            if on_segment is not None:
                progress = min(1.0, seg.end / duration) if duration > 0 else 0.0
                on_segment(seg, progress)

        return segments, detected_lang, lang_prob, duration

    def transcribe(
        self,
        audio_path: Path,
        *,
        language: str | None = None,
        model_size: str | None = None,
        word_timestamps: bool = True,
        on_segment: SegmentCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> TranscriptionResult:
        chosen_model = model_size or self.cfg.model
        chosen_lang = language if language is not None else self.cfg.language
        device = _resolve_device(self.cfg.device)

        with self._lock:
            model, ctype = self._load_model(chosen_model, device, self.cfg.compute_type, offline=True)
            try:
                segs, lang, prob, dur = self._run_transcribe(
                    model,
                    audio_path,
                    language=chosen_lang,
                    word_timestamps=word_timestamps,
                    beam_size=5,
                    on_segment=on_segment,
                    cancel_event=cancel_event,
                )
            except Exception as exc:
                if _is_oom_error(exc):
                    # NFR-03.5: retry once with smaller compute type / beam size before failing
                    logger.warning("GPU/RAM OOM during transcription; retrying with int8 and beam_size=1")
                    self.unload()
                    model, ctype = self._load_model(chosen_model, device, "int8", offline=True)
                    try:
                        segs, lang, prob, dur = self._run_transcribe(
                            model,
                            audio_path,
                            language=chosen_lang,
                            word_timestamps=word_timestamps,
                            beam_size=1,
                            on_segment=on_segment,
                            cancel_event=cancel_event,
                        )
                    except Exception as retry_exc:
                        self.unload()
                        raise PermanentBackendError(
                            f"Transcription failed after OOM retry: {retry_exc}"
                        ) from retry_exc
                else:
                    raise
            self._last_used = time.monotonic()
            return TranscriptionResult(
                segments=segs,
                language=lang,
                language_confidence=prob,
                duration_seconds=dur,
                model=chosen_model,
                compute_type=ctype,
                device=device,
            )
