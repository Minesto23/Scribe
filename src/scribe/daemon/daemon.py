"""Scribe background daemon: watcher, resource-aware worker pool, IPC server, and signals."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import logging
import signal
import threading
import time

from scribe.backends.base import LLMBackend, TranscriptionBackend
from scribe.backends.ollama import OllamaBackend
from scribe.backends.whisper import FasterWhisperBackend
from scribe.config import ConfigError, ScribeConfig, load_config
from scribe.daemon.metrics import PrometheusMetricsServer, SystemMetricsCollector
from scribe.ipc.server import IPCServer
from scribe.logging_utils import configure_logging
from scribe.pipeline.processor import JobProcessor
from scribe.queue.models import Job, JobMode, JobState
from scribe.queue.store import JobStore
from scribe.subtitles.converter import convert_file
from scribe.utils.fs import compute_fast_fingerprint
from scribe.version import PROTOCOL_VERSION, __version__
from scribe.watcher.watcher import InboxWatcher

logger = logging.getLogger("scribe.daemon")


class ResourceScheduler:
    """Concurrency & VRAM budget gatekeeper (FR-05.4)."""

    def __init__(self, cfg: ScribeConfig) -> None:
        self._lock = threading.Lock()
        self._gpu_active = 0
        self._llm_active = 0
        self._cpu_active = 0
        self._vram_reserved = 0
        self.cfg = cfg

    def try_acquire(self, mode: JobMode, no_llm: bool = False) -> bool:
        c = self.cfg.concurrency
        with self._lock:
            if mode in (JobMode.SRT_TO_MD, JobMode.MD_TO_SRT):
                if self._cpu_active >= c.cpu_jobs:
                    return False
                self._cpu_active += 1
                return True

            # Media jobs need a GPU/transcription slot (and possibly LLM VRAM)
            if self._gpu_active >= c.gpu_jobs:
                return False
            needed_vram = c.whisper_vram_estimate_mb
            if not no_llm and mode == JobMode.VOICE:
                if self._llm_active >= c.llm_jobs:
                    return False
                # Avoid exceeding VRAM budget when running Whisper + LLM concurrently
                if self._vram_reserved + needed_vram > c.vram_budget_mb and self._vram_reserved > 0:
                    return False
            self._gpu_active += 1
            self._vram_reserved += needed_vram
            return True

    def release(self, mode: JobMode) -> None:
        c = self.cfg.concurrency
        with self._lock:
            if mode in (JobMode.SRT_TO_MD, JobMode.MD_TO_SRT):
                self._cpu_active = max(0, self._cpu_active - 1)
            else:
                self._gpu_active = max(0, self._gpu_active - 1)
                self._vram_reserved = max(0, self._vram_reserved - c.whisper_vram_estimate_mb)


class ScribeDaemon:
    """Headless worker daemon connecting watcher, SQLite queue, worker pool, and IPC."""

    def __init__(
        self,
        cfg: ScribeConfig,
        *,
        config_path: Path | None = None,
        whisper_backend: TranscriptionBackend | None = None,
        llm_backend: LLMBackend | None = None,
        install_signals: bool = False,
    ) -> None:
        self.cfg = cfg
        self.config_path = config_path
        self.install_signals = install_signals
        self.store = JobStore(cfg.paths.database)
        self.whisper = whisper_backend or FasterWhisperBackend(cfg.whisper)
        self.llm = llm_backend or OllamaBackend(cfg.llm)
        self.scheduler = ResourceScheduler(cfg)
        self.metrics_collector = SystemMetricsCollector()

        self._paused = False
        self._stop_event = threading.Event()
        self._active_lock = threading.Lock()
        self._active_jobs: dict[str, tuple[threading.Thread, threading.Event]] = {}
        self._dispatch_thread: threading.Thread | None = None
        self._metrics_thread: threading.Thread | None = None
        self._prom_server: PrometheusMetricsServer | None = None
        self._started_at = 0.0

        self.ipc = IPCServer(
            cfg.paths.socket,
            handlers={
                "status": self._rpc_status,
                "list_jobs": self._rpc_list_jobs,
                "get_job_log": self._rpc_get_job_log,
                "enqueue": self._rpc_enqueue,
                "cancel": self._rpc_cancel,
                "retry": self._rpc_retry,
                "reprioritize": self._rpc_reprioritize,
                "delete": self._rpc_delete,
                "pause": self._rpc_pause,
                "resume": self._rpc_resume,
                "set_model": self._rpc_set_model,
                "convert": self._rpc_convert,
                "reload_config": self._rpc_reload_config,
                "shutdown": self._rpc_shutdown,
            },
        )
        self.processor = JobProcessor(
            cfg,
            self.store,
            self.whisper,
            self.llm,
            on_event=self._on_pipeline_event,
            archive_enabled=True,
        )
        self.watcher = InboxWatcher(
            cfg,
            self.store,
            on_job_enqueued=lambda j: self.ipc.broadcast_event("job_updated", j),
            on_file_detected=lambda p, m: self.ipc.broadcast_event(
                "file_detected", {"path": str(p), "mode": m.value}
            ),
        )

    def _on_pipeline_event(self, event_name: str, payload: dict[str, Any]) -> None:
        self.ipc.broadcast_event(event_name, payload)

    def start(self) -> None:
        """Start daemon subsystems: logging, crash recovery, IPC server, watcher, workers."""
        configure_logging(self.cfg.paths.log_file, self.cfg.logging)
        for w in self.cfg.warnings:
            logger.warning(w)

        self._started_at = time.time()
        self._stop_event.clear()

        # NFR-03.4: recover any jobs interrupted by SIGKILL/power loss
        recovered = self.store.recover_inflight_jobs()
        if recovered:
            logger.info("Recovered %d in-flight jobs after restart", len(recovered))

        self.ipc.start()
        self.watcher.start()

        if self.cfg.metrics.prometheus_enabled:
            self._prom_server = PrometheusMetricsServer(
                self.cfg.metrics.prometheus_host,
                self.cfg.metrics.prometheus_port,
                self._prom_snapshot,
            )
            self._prom_server.start()

        self._dispatch_thread = threading.Thread(
            target=self._dispatch_loop, name="scribe-dispatcher", daemon=True
        )
        self._dispatch_thread.start()

        self._metrics_thread = threading.Thread(
            target=self._metrics_loop, name="scribe-metrics", daemon=True
        )
        self._metrics_thread.start()

        if self.install_signals:
            signal.signal(signal.SIGTERM, self._handle_stop_signal)
            signal.signal(signal.SIGINT, self._handle_stop_signal)
            if hasattr(signal, "SIGHUP"):
                signal.signal(signal.SIGHUP, self._handle_reload_signal)

        logger.info("Scribe daemon started (socket=%s)", self.cfg.paths.socket)

    def run_forever(self) -> None:
        self.start()
        try:
            while not self._stop_event.is_set():
                self._stop_event.wait(0.25)
        finally:
            self.stop()

    def _handle_stop_signal(self, _signum: int, _frame: Any) -> None:
        logger.info("Shutdown signal received")
        self._stop_event.set()

    def _handle_reload_signal(self, _signum: int, _frame: Any) -> None:
        logger.info("SIGHUP received; reloading configuration")
        try:
            self._rpc_reload_config({})
        except Exception as exc:
            logger.error("Config reload failed: %s", exc)

    def _prom_snapshot(self) -> dict[str, Any]:
        m = self.metrics_collector.sample()
        counts = self.store.queue_counts()
        data = m.to_dict()
        data["queue_depth"] = counts.get(JobState.QUEUED.value, 0)
        return data

    def _metrics_loop(self) -> None:
        interval = 1.0 / max(0.2, self.cfg.metrics.ipc_rate_hz)
        while not self._stop_event.is_set():
            try:
                m = self.metrics_collector.sample()
                counts = self.store.queue_counts()
                payload = m.to_dict()
                payload["queue_depth"] = counts.get(JobState.QUEUED.value, 0)
                payload["active_jobs"] = len(self._active_jobs)
                payload["status"] = "PAUSED" if self._paused else "ACTIVE"
                self.ipc.broadcast_event("metrics", payload)
            except Exception:
                pass
            # NFR-01.3: idle model unload when no active jobs are running
            if not self._active_jobs and isinstance(self.whisper, FasterWhisperBackend):
                self.whisper.unload_if_idle()
            self._stop_event.wait(interval)

    def _dispatch_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                # Promote retryable jobs whose exponential backoff expired
                for promoted in self.store.promote_due_retries():
                    self.ipc.broadcast_event("job_updated", promoted.to_dict())

                if not self._paused:
                    queued = self.store.next_queued_jobs(limit=10)
                    for job in queued:
                        with self._active_lock:
                            if job.id in self._active_jobs:
                                continue
                        if not self.scheduler.try_acquire(job.mode, no_llm=job.no_llm):
                            continue
                        cancel_ev = threading.Event()
                        t = threading.Thread(
                            target=self._run_worker,
                            args=(job, cancel_ev),
                            name=f"scribe-worker-{job.id[:6]}",
                            daemon=True,
                        )
                        with self._active_lock:
                            self._active_jobs[job.id] = (t, cancel_ev)
                        t.start()
            except Exception:
                logger.exception("Dispatcher loop error")
            self._stop_event.wait(0.2)

    def _run_worker(self, job: Job, cancel_ev: threading.Event) -> None:
        try:
            self.processor.process_job(job.id, cancel_event=cancel_ev)
        finally:
            self.scheduler.release(job.mode)
            with self._active_lock:
                self._active_jobs.pop(job.id, None)

    def stop(self) -> None:
        self._stop_event.set()
        self.watcher.stop()
        # Cancel active workers cleanly
        with self._active_lock:
            active = list(self._active_jobs.values())
        for _thread, cancel_ev in active:
            cancel_ev.set()
        for thread, _cancel_ev in active:
            thread.join(timeout=5.0)

        if self._dispatch_thread is not None:
            self._dispatch_thread.join(timeout=2.0)
            self._dispatch_thread = None
        if self._metrics_thread is not None:
            self._metrics_thread.join(timeout=2.0)
            self._metrics_thread = None
        if self._prom_server is not None:
            self._prom_server.stop()
            self._prom_server = None
        self.ipc.stop()
        self.whisper.unload()
        self.store.close()
        logger.info("Scribe daemon stopped")

    # ---- JSON-RPC 2.0 handlers (§5.4) ----

    def _rpc_status(self, _params: dict[str, Any]) -> dict[str, Any]:
        counts = self.store.queue_counts()
        metrics = self.metrics_collector.sample().to_dict()
        with self._active_lock:
            active_ids = list(self._active_jobs.keys())
        return {
            "status": "PAUSED" if self._paused else "ACTIVE",
            "version": __version__,
            "protocol_version": PROTOCOL_VERSION,
            "uptime_seconds": round(max(0.0, time.time() - self._started_at), 1),
            "whisper_model": self.cfg.whisper.model,
            "whisper_loaded": self.whisper.is_loaded,
            "llm_model": self.cfg.llm.model,
            "llm_endpoint": self.cfg.llm.endpoint,
            "queue_counts": counts,
            "queue_depth": counts.get(JobState.QUEUED.value, 0),
            "active_job_ids": active_ids,
            "metrics": metrics,
            "paths": {
                "inbox": str(self.cfg.paths.inbox),
                "output": str(self.cfg.paths.output),
                "archive": str(self.cfg.paths.archive),
                "vault": str(self.cfg.paths.vault) if self.cfg.paths.vault else "",
            },
        }

    def _rpc_list_jobs(self, params: dict[str, Any]) -> dict[str, Any]:
        state_str = params.get("state")
        state = JobState(state_str) if state_str else None
        limit = int(params.get("limit", 200))
        jobs = self.store.list_jobs(state=state, limit=limit)
        return {"jobs": [j.to_dict() for j in jobs]}

    def _rpc_get_job_log(self, params: dict[str, Any]) -> dict[str, Any]:
        job_id = str(params.get("job_id") or "")
        if not job_id:
            raise ValueError("Missing 'job_id'")
        logs = self.store.get_job_logs(job_id)
        return {"job_id": job_id, "logs": [entry.to_dict() for entry in logs]}

    def _rpc_enqueue(self, params: dict[str, Any]) -> dict[str, Any]:
        source = Path(str(params.get("source_path") or "")).expanduser()
        if not source.exists():
            raise ValueError(f"Source file not found: {source}")
        mode = JobMode(str(params.get("mode") or "voice"))
        fast_hash = compute_fast_fingerprint(source)
        job, created = self.store.enqueue(
            source,
            mode,
            fast_hash=fast_hash,
            language=str(params.get("language") or self.cfg.whisper.language),
            model=str(params.get("model") or self.cfg.whisper.model),
            translate_to=str(params.get("translate_to") or ""),
            no_llm=bool(params.get("no_llm", False)),
            output_dir=str(params.get("output_dir") or ""),
            priority=int(params.get("priority", 0)),
            force=bool(params.get("force", False)),
        )
        if created:
            self.ipc.broadcast_event("job_updated", job.to_dict())
        return {"job": job.to_dict(), "created": created}

    def _rpc_cancel(self, params: dict[str, Any]) -> dict[str, Any]:
        job_id = str(params.get("job_id") or "")
        if not job_id:
            raise ValueError("Missing 'job_id'")
        with self._active_lock:
            entry = self._active_jobs.get(job_id)
            if entry is not None:
                entry[1].set()
        job = self.store.cancel_job(job_id)
        self.ipc.broadcast_event("job_updated", job.to_dict())
        return {"job": job.to_dict()}

    def _rpc_retry(self, params: dict[str, Any]) -> dict[str, Any]:
        job_id = str(params.get("job_id") or "")
        if not job_id:
            raise ValueError("Missing 'job_id'")
        job = self.store.manual_retry(job_id)
        self.ipc.broadcast_event("job_updated", job.to_dict())
        return {"job": job.to_dict()}

    def _rpc_reprioritize(self, params: dict[str, Any]) -> dict[str, Any]:
        job_id = str(params.get("job_id") or "")
        priority = int(params.get("priority", 0))
        job = self.store.reprioritize(job_id, priority)
        self.ipc.broadcast_event("job_updated", job.to_dict())
        return {"job": job.to_dict()}

    def _rpc_delete(self, params: dict[str, Any]) -> dict[str, Any]:
        job_id = str(params.get("job_id") or "")
        with self._active_lock:
            if job_id in self._active_jobs:
                raise ValueError("Cannot delete an active job; cancel it first")
        deleted = self.store.delete_job(job_id)
        return {"deleted": deleted}

    def _rpc_pause(self, _params: dict[str, Any]) -> dict[str, Any]:
        self._paused = True
        self.ipc.broadcast_event("log", {"level": "INFO", "msg": "Daemon paused"})
        return {"status": "PAUSED"}

    def _rpc_resume(self, _params: dict[str, Any]) -> dict[str, Any]:
        self._paused = False
        self.ipc.broadcast_event("log", {"level": "INFO", "msg": "Daemon resumed"})
        return {"status": "ACTIVE"}

    def _rpc_set_model(self, params: dict[str, Any]) -> dict[str, Any]:
        if "whisper_model" in params and str(params["whisper_model"]).strip():
            self.cfg.whisper.model = str(params["whisper_model"]).strip()
        if "llm_model" in params and str(params["llm_model"]).strip():
            self.cfg.llm.model = str(params["llm_model"]).strip()
        return {
            "whisper_model": self.cfg.whisper.model,
            "llm_model": self.cfg.llm.model,
        }

    def _rpc_convert(self, params: dict[str, Any]) -> dict[str, Any]:
        src = Path(str(params.get("source_path") or "")).expanduser()
        if not src.exists():
            raise ValueError(f"Source file not found: {src}")
        out_raw = params.get("output_path")
        if out_raw:
            dst = Path(str(out_raw)).expanduser()
        else:
            out_ext = ".md" if src.suffix.lower() == ".srt" else ".srt"
            dst = self.cfg.paths.output_convert / f"{src.stem}{out_ext}"
        res = convert_file(
            src,
            dst,
            annotate=bool(params.get("annotate", False)),
            sort=bool(params.get("sort", False)),
            line_ending=self.cfg.subtitles.line_ending,
            include_frontmatter=bool(params.get("frontmatter", False)),
        )
        return {
            "output_path": str(dst),
            "cue_count": len(res.cues),
            "warnings": [w.format_human() for w in res.warnings],
        }

    def _rpc_reload_config(self, _params: dict[str, Any]) -> dict[str, Any]:
        if self.config_path is None:
            return {"reloaded": False, "warnings": ["No config path configured"]}
        try:
            new_cfg = load_config(self.config_path)
        except (ConfigError, FileNotFoundError) as exc:
            raise ValueError(f"Config reload failed: {exc}") from exc
        # Safely update hot-reloadable runtime fields without dropping socket/DB
        self.cfg.watch = new_cfg.watch
        self.cfg.whisper = new_cfg.whisper
        self.cfg.llm = new_cfg.llm
        self.cfg.subtitles = new_cfg.subtitles
        self.cfg.concurrency = new_cfg.concurrency
        self.cfg.tui = new_cfg.tui
        self.cfg.warnings = new_cfg.warnings
        return {"reloaded": True, "warnings": list(new_cfg.warnings)}

    def _rpc_shutdown(self, _params: dict[str, Any]) -> dict[str, Any]:
        self._stop_event.set()
        return {"shutting_down": True}
