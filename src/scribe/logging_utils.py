"""Structured JSON-lines logging with rotation and privacy redaction (NFR-05.1, SEC-05)."""

from __future__ import annotations

from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any
import json
import logging

from scribe.config import LoggingConfig
from scribe.utils.fs import ensure_private_file


class JsonLinesFormatter(logging.Formatter):
    """Formats log records as single-line JSON objects."""

    def __init__(self, allow_transcript_content: bool = False) -> None:
        super().__init__()
        self.allow_transcript_content = allow_transcript_content

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        job_id = getattr(record, "job_id", None)
        if job_id is not None:
            payload["job_id"] = job_id
        event = getattr(record, "event", None)
        if event is not None:
            payload["event"] = event
        extra_data = getattr(record, "data", None)
        if isinstance(extra_data, dict):
            if self.allow_transcript_content:
                payload["data"] = extra_data
            else:
                # SEC-05: strip transcript/text fields unless explicitly opted-in
                payload["data"] = {
                    k: ("[REDACTED]" if k in {"transcript", "text", "prompt", "summary"} else v)
                    for k, v in extra_data.items()
                }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(
    log_path: Path,
    cfg: LoggingConfig,
    console: bool = False,
) -> logging.Logger:
    """Configure Scribe's root package logger with rotating JSONL output."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("scribe")
    logger.setLevel(getattr(logging, cfg.level.upper(), logging.INFO))
    logger.handlers.clear()
    logger.propagate = False

    formatter = JsonLinesFormatter(allow_transcript_content=cfg.log_transcript_content)

    file_handler = RotatingFileHandler(
        filename=str(log_path),
        maxBytes=cfg.max_bytes,
        backupCount=cfg.backup_count,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    ensure_private_file(log_path)

    if console:
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

    return logger
