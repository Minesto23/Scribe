"""Atomic file I/O, content hashing, archiving, sanitization, and disk checks."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import hashlib
import os
import re
import shutil
import tempfile
import unicodedata

# Suffix ignored by Scribe's watcher (NFR-03.1)
ATOMIC_TEMP_SUFFIX = ".scribe.tmp"

# Patterns ignored by watcher (FR-01.2)
IGNORED_PREFIXES = (".syncthing.", "~", ".")
IGNORED_SUFFIXES = (".tmp", ".part", ".crdownload", ATOMIC_TEMP_SUFFIX)

_FAST_HASH_CHUNK = 1024 * 1024  # 1 MiB


class DiskSpaceError(OSError):
    """Raised when available disk space is below required safety threshold."""


def is_temp_or_ignored_filename(name: str) -> bool:
    """Return True for known temporary/sync filenames that must be ignored (FR-01.2)."""
    lower = name.lower()
    if any(lower.startswith(p) for p in IGNORED_PREFIXES):
        return True
    if any(lower.endswith(s) for s in IGNORED_SUFFIXES):
        return True
    return False


def ensure_private_dir(path: Path) -> Path:
    """Create directory with 0700 permissions (SEC-02)."""
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, 0o700)
    return path


def ensure_private_file(path: Path) -> None:
    """Restrict existing file permissions to 0600 (SEC-02)."""
    if path.exists():
        os.chmod(path, 0o600)


def atomic_write_bytes(
    target: Path, data: bytes, file_mode: int | None = None
) -> Path:
    """Write bytes atomically: temp file in same dir, fsync, rename (NFR-03.1)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=ATOMIC_TEMP_SUFFIX,
        dir=str(target.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if file_mode is not None:
            os.chmod(tmp_path, file_mode)
        else:
            # tempfile.mkstemp creates with 0600; apply process umask for regular output files (SEC-02)
            current_umask = os.umask(0o022)
            os.umask(current_umask)
            os.chmod(tmp_path, 0o666 & ~current_umask)
        os.replace(tmp_path, target)
        # fsync parent directory for crash durability
        try:
            dir_fd = os.open(str(target.parent), os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass
        return target
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def atomic_write_text(
    target: Path, text: str, encoding: str = "utf-8", file_mode: int | None = None
) -> Path:
    """Atomically write UTF-8 text to target (NFR-03.1)."""
    return atomic_write_bytes(target, text.encode(encoding), file_mode=file_mode)


def compute_fast_fingerprint(path: Path) -> str:
    """Fast content hash: SHA-256 of size + first MiB + last MiB (FR-01.3)."""
    st = path.stat()
    size = st.st_size
    h = hashlib.sha256()
    h.update(str(size).encode("ascii"))
    h.update(b"\x00")
    with path.open("rb") as f:
        head = f.read(_FAST_HASH_CHUNK)
        h.update(head)
        if size > _FAST_HASH_CHUNK:
            f.seek(max(0, size - _FAST_HASH_CHUNK))
            tail = f.read(_FAST_HASH_CHUNK)
            h.update(tail)
    return h.hexdigest()


def compute_full_sha256(path: Path) -> str:
    """Full SHA-256 content hash of file (FR-01.3, §5.2)."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sanitize_slug(text: str, max_length: int = 60, fallback: str = "note") -> str:
    """Sanitize a string into a safe filename slug (SEC-03, FR-02.8).

    Removes path separators, traversal sequences, control characters, and unsafe punctuation.
    """
    if not text:
        return fallback
    # Strip control characters and normalize Unicode
    cleaned = "".join(
        ch for ch in unicodedata.normalize("NFKC", text)
        if unicodedata.category(ch)[0] != "C"
    )
    cleaned = cleaned.replace("/", " ").replace("\\", " ").replace("..", " ")
    # Keep word chars (including Unicode letters/digits), spaces, and hyphens
    cleaned = re.sub(r"[^\w\s-]", "", cleaned, flags=re.UNICODE)
    cleaned = re.sub(r"[\s_-]+", "-", cleaned).strip("-").lower()
    if not cleaned:
        return fallback
    return cleaned[:max_length].rstrip("-") or fallback


def resolve_collision_safe_path(target: Path) -> Path:
    """Return target if unused, otherwise append _1, _2, ... without overwriting (FR-01.4, FR-02.8)."""
    if not target.exists():
        return target
    stem = target.stem
    suffix = target.suffix
    parent = target.parent
    counter = 1
    while True:
        candidate = parent / f"{stem}_{counter}{suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


def move_to_archive(source: Path, archive_root: Path, when: datetime | None = None) -> Path:
    """Move processed source file to archive/YYYY-MM/ with collision-safe naming (FR-01.4)."""
    ts = when or datetime.now()
    dest_dir = archive_root / ts.strftime("%Y-%m")
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = resolve_collision_safe_path(dest_dir / source.name)
    shutil.move(str(source), str(dest))
    return dest


def move_to_rejected(source: Path, rejected_dir: Path) -> Path:
    """Move unsupported file into inbox/_rejected/ without overwriting (FR-01.6)."""
    rejected_dir.mkdir(parents=True, exist_ok=True)
    dest = resolve_collision_safe_path(rejected_dir / source.name)
    shutil.move(str(source), str(dest))
    return dest


def check_disk_space(directory: Path, required_bytes: int) -> None:
    """Ensure target filesystem has at least required_bytes free (NFR-03.6)."""
    probe = directory
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    if usage.free < required_bytes:
        raise DiskSpaceError(
            f"Insufficient disk space in {probe}: need {required_bytes} bytes, "
            f"only {usage.free} bytes available"
        )
