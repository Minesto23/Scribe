"""Inbox directory watcher with inotify + polling fallback and file stability detection."""

from scribe.watcher.watcher import InboxWatcher

__all__ = ["InboxWatcher"]
