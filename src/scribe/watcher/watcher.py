"""Directory watcher for inbox/{voice,video,srt_to_md,md_to_srt} (FR-01, NFR-01.4)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable
import ctypes
import ctypes.util
import logging
import os
import select
import threading
import time

from scribe.config import ScribeConfig
from scribe.media.ffmpeg import AUDIO_EXTENSIONS, VIDEO_EXTENSIONS
from scribe.queue.models import JobMode
from scribe.queue.store import JobStore
from scribe.utils.fs import (
    compute_fast_fingerprint,
    is_temp_or_ignored_filename,
    move_to_rejected,
)

logger = logging.getLogger("scribe.watcher")

_ALLOWED_EXTENSIONS: dict[JobMode, frozenset[str]] = {
    JobMode.VOICE: AUDIO_EXTENSIONS,
    JobMode.VIDEO: VIDEO_EXTENSIONS,
    JobMode.SRT_TO_MD: frozenset({".srt"}),
    JobMode.MD_TO_SRT: frozenset({".md", ".markdown"}),
}

# Linux inotify constants
_IN_CLOSE_WRITE = 0x00000008
_IN_MOVED_TO = 0x00000080
_IN_CREATE = 0x00000100
_IN_MODIFY = 0x00000002
_IN_NONBLOCK = 0x00000800
_IN_CLOEXEC = 0x00080000
_WATCH_MASK = _IN_CLOSE_WRITE | _IN_MOVED_TO | _IN_CREATE | _IN_MODIFY


@dataclass
class _TrackedFile:
    path: Path
    mode: JobMode
    size: int
    mtime_ns: int
    stable_since: float
    notified_detected: bool = False


class _LinuxInotify:
    """Lightweight Linux inotify wrapper via ctypes with graceful fallback."""

    def __init__(self) -> None:
        self.fd: int = -1
        self._libc = None
        try:
            libc_name = ctypes.util.find_library("c")
            if not libc_name:
                return
            libc = ctypes.CDLL(libc_name, use_errno=True)
            fd = libc.inotify_init1(_IN_NONBLOCK | _IN_CLOEXEC)
            if fd >= 0:
                self._libc = libc
                self.fd = int(fd)
        except Exception:
            self.fd = -1

    @property
    def available(self) -> bool:
        return self.fd >= 0 and self._libc is not None

    def add_watch(self, directory: Path) -> int:
        if not self.available:
            return -1
        assert self._libc is not None
        wd = self._libc.inotify_add_watch(
            self.fd,
            os.fsencode(str(directory)),
            ctypes.c_uint32(_WATCH_MASK),
        )
        return int(wd)

    def wait_events(self, timeout: float) -> bool:
        if not self.available:
            time.sleep(timeout)
            return False
        ready, _, _ = select.select([self.fd], [], [], max(0.0, timeout))
        if ready:
            try:
                os.read(self.fd, 65536)
            except BlockingIOError:
                pass
            return True
        return False

    def close(self) -> None:
        if self.fd >= 0:
            try:
                os.close(self.fd)
            except OSError:
                pass
            self.fd = -1


def _has_open_writer(path: Path) -> bool:
    """Best-effort Linux check for an active write file descriptor on `path` (FR-01.2)."""
    try:
        target_stat = path.stat()
    except OSError:
        return True
    # Check our own /proc/self/fd first isn't sufficient for external writers; scan /proc/<pid>/fdinfo where readable
    proc_root = Path("/proc")
    if not proc_root.exists():
        return False
    target_key = (target_stat.st_dev, target_stat.st_ino)
    my_pid = str(os.getpid())
    try:
        for entry in os.scandir(proc_root):
            if not entry.name.isdigit() or entry.name == my_pid:
                continue
            fd_dir = Path(entry.path) / "fd"
            try:
                for fd_entry in os.scandir(fd_dir):
                    try:
                        st = os.stat(fd_entry.path)
                        if (st.st_dev, st.st_ino) == target_key:
                            # Check flags in fdinfo for O_WRONLY (1) or O_RDWR (2)
                            info_path = Path(entry.path) / "fdinfo" / fd_entry.name
                            info_txt = info_path.read_text(encoding="ascii", errors="ignore")
                            for ln in info_txt.splitlines():
                                if ln.startswith("flags:"):
                                    flags = int(ln.split(":", 1)[1].strip(), 8)
                                    if (flags & 0o3) in (1, 2):
                                        return True
                    except OSError:
                        continue
            except OSError:
                continue
    except OSError:
        return False
    return False


class InboxWatcher:
    """Watches inbox/{voice,video,srt_to_md,md_to_srt}, waits for stability, deduplicates, and enqueues."""

    def __init__(
        self,
        cfg: ScribeConfig,
        store: JobStore,
        *,
        on_job_enqueued: Callable[[dict], None] | None = None,
        on_file_detected: Callable[[Path, JobMode], None] | None = None,
    ) -> None:
        self.cfg = cfg
        self.store = store
        self.on_job_enqueued = on_job_enqueued
        self.on_file_detected = on_file_detected
        self._tracked: dict[Path, _TrackedFile] = {}
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._inotify: _LinuxInotify | None = None

    def watched_directories(self) -> list[tuple[Path, JobMode]]:
        return [
            (self.cfg.paths.inbox_voice, JobMode.VOICE),
            (self.cfg.paths.inbox_video, JobMode.VIDEO),
            (self.cfg.paths.inbox_srt_to_md, JobMode.SRT_TO_MD),
            (self.cfg.paths.inbox_md_to_srt, JobMode.MD_TO_SRT),
        ]

    def ensure_directories(self) -> None:
        for d, _ in self.watched_directories():
            d.mkdir(parents=True, exist_ok=True)
        self.cfg.paths.inbox_rejected.mkdir(parents=True, exist_ok=True)
        self.cfg.paths.output_voice.mkdir(parents=True, exist_ok=True)
        self.cfg.paths.output_video.mkdir(parents=True, exist_ok=True)
        self.cfg.paths.output_convert.mkdir(parents=True, exist_ok=True)
        self.cfg.paths.archive.mkdir(parents=True, exist_ok=True)

    def scan_once(self, now: float | None = None) -> int:
        """Perform one scan + stability evaluation pass. Returns number of newly enqueued jobs."""
        ts = now if now is not None else time.monotonic()
        seen_paths: set[Path] = set()
        enqueued_count = 0

        for directory, mode in self.watched_directories():
            if not directory.exists():
                continue
            allowed = _ALLOWED_EXTENSIONS[mode]
            try:
                entries = sorted(directory.iterdir())
            except OSError:
                continue

            for path in entries:
                if not path.is_file():
                    continue
                if is_temp_or_ignored_filename(path.name):
                    continue

                # FR-01.6: unsupported extension -> move to inbox/_rejected/
                if path.suffix.lower() not in allowed:
                    try:
                        dest = move_to_rejected(path, self.cfg.paths.inbox_rejected)
                        logger.warning(
                            "Rejected unsupported file '%s' in %s -> %s",
                            path.name,
                            directory.name,
                            dest,
                            extra={"event": "file_rejected", "data": {"file": path.name, "mode": mode.value}},
                        )
                    except OSError as exc:
                        logger.error("Failed rejecting %s: %s", path, exc)
                    continue

                seen_paths.add(path)
                try:
                    st = path.stat()
                except OSError:
                    continue

                tracked = self._tracked.get(path)
                if tracked is None:
                    tracked = _TrackedFile(
                        path=path,
                        mode=mode,
                        size=st.st_size,
                        mtime_ns=st.st_mtime_ns,
                        stable_since=ts,
                    )
                    self._tracked[path] = tracked
                    if self.on_file_detected is not None and not tracked.notified_detected:
                        tracked.notified_detected = True
                        try:
                            self.on_file_detected(path, mode)
                        except Exception:
                            pass
                else:
                    if st.st_size != tracked.size or st.st_mtime_ns != tracked.mtime_ns:
                        tracked.size = st.st_size
                        tracked.mtime_ns = st.st_mtime_ns
                        tracked.stable_since = ts

                # Stability check (FR-01.2)
                if st.st_size == 0:
                    continue
                elapsed = ts - tracked.stable_since
                if elapsed < self.cfg.watch.stable_seconds:
                    continue
                if _has_open_writer(path):
                    tracked.stable_since = ts
                    continue

                # File is stable! Compute fast fingerprint and enqueue if not already processed
                try:
                    fast_hash = compute_fast_fingerprint(path)
                except OSError:
                    continue

                job, created = self.store.enqueue(
                    path,
                    mode,
                    fast_hash=fast_hash,
                    language=self.cfg.whisper.language,
                    model=self.cfg.whisper.model,
                    translate_to=self.cfg.subtitles.translate_to if mode == JobMode.VIDEO else "",
                )
                if created:
                    enqueued_count += 1
                    logger.info(
                        "Enqueued stable file %s (%s)",
                        path.name,
                        mode.value,
                        extra={"job_id": job.id, "event": "job_enqueued"},
                    )
                    if self.on_job_enqueued is not None:
                        try:
                            self.on_job_enqueued(job.to_dict())
                        except Exception:
                            pass

        # Prune tracked files that disappeared (archived or deleted)
        for p in list(self._tracked.keys()):
            if p not in seen_paths:
                self._tracked.pop(p, None)

        return enqueued_count

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self.ensure_directories()
        self._stop_event.clear()

        self._inotify = _LinuxInotify()
        if self._inotify.available:
            for d, _ in self.watched_directories():
                self._inotify.add_watch(d)

        # FR-01.5: initial scan on startup (with stable_seconds elapsed check on existing files)
        self._thread = threading.Thread(target=self._run_loop, name="scribe-watcher", daemon=True)
        self._thread.start()

    def _run_loop(self) -> None:
        poll_interval = min(0.5, self.cfg.watch.poll_interval_seconds)
        # On startup scan, mark files whose mtime is already older than stable_seconds as immediately stable
        now_wall = time.time()
        now_mono = time.monotonic()
        for directory, mode in self.watched_directories():
            if not directory.exists():
                continue
            allowed = _ALLOWED_EXTENSIONS[mode]
            for path in sorted(directory.iterdir()):
                if not path.is_file() or is_temp_or_ignored_filename(path.name):
                    continue
                if path.suffix.lower() not in allowed:
                    continue
                try:
                    st = path.stat()
                except OSError:
                    continue
                age = max(0.0, now_wall - st.st_mtime)
                self._tracked[path] = _TrackedFile(
                    path=path,
                    mode=mode,
                    size=st.st_size,
                    mtime_ns=st.st_mtime_ns,
                    stable_since=now_mono - age,
                )

        while not self._stop_event.is_set():
            try:
                self.scan_once()
            except Exception:
                logger.exception("Watcher scan error")
            if self._inotify and self._inotify.available:
                self._inotify.wait_events(poll_interval)
            else:
                self._stop_event.wait(poll_interval)

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        if self._inotify is not None:
            self._inotify.close()
            self._inotify = None
