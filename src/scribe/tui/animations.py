"""Single-tick TUI animation engine, motion safeguards, and injectable clock (UI-03.1..UI-03.15)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Mapping, Protocol
import math
import os
import time

from scribe.tui.theme import Palette, get_icons, lerp_hex

# Hard accessibility cap: nothing flashes faster than 3 Hz (UI-03.13)
MAX_FLASH_HZ = 3.0


class MotionMode(str, Enum):
    FULL = "full"
    REDUCED = "reduced"
    OFF = "off"


class Clock(Protocol):
    """Injectable monotonic clock for deterministic snapshot tests (UI-03.15)."""

    def now(self) -> float: ...


class MonotonicClock:
    def now(self) -> float:
        return time.monotonic()


class ManualClock:
    """Deterministic clock used in snapshot & animation unit tests."""

    def __init__(self, start: float = 0.0) -> None:
        self._t = float(start)

    def now(self) -> float:
        return self._t

    def advance(self, seconds: float) -> float:
        self._t += float(seconds)
        return self._t


def resolve_motion_mode(
    configured: str = "full",
    *,
    no_animations_flag: bool = False,
    env: Mapping[str, str] | None = None,
) -> MotionMode:
    """Resolve effective motion mode per UI-03.11 and UI-03.12."""
    e = os.environ if env is None else env
    if no_animations_flag:
        return MotionMode.OFF
    if str(e.get("SCRIBE_NO_ANIM", "")).strip().lower() in {"1", "true", "yes", "on"}:
        return MotionMode.OFF

    mode = MotionMode(configured) if configured in {"full", "reduced", "off"} else MotionMode.FULL
    if mode == MotionMode.OFF:
        return MotionMode.OFF

    # UI-03.12: auto-select `reduced` over SSH or TERM=dumb
    term = e.get("TERM", "").lower()
    if term == "dumb" or e.get("SSH_CONNECTION") or e.get("SSH_TTY"):
        return MotionMode.REDUCED
    return mode


def ease_out_cubic(t: float) -> float:
    x = max(0.0, min(1.0, float(t)))
    return 1.0 - ((1.0 - x) ** 3)


class AnimationScheduler:
    """Single-tick animation scheduler enforcing 10-60 FPS, 8 ms budget, and auto-degradation (UI-03.1, UI-03.12, UI-03.14)."""

    def __init__(
        self,
        *,
        fps: int = 30,
        mode: MotionMode = MotionMode.FULL,
        clock: Clock | None = None,
        frame_budget_ms: float = 8.0,
    ) -> None:
        self.fps = max(10, min(60, int(fps)))
        self.mode = mode
        self.clock: Clock = clock or MonotonicClock()
        self.frame_budget_ms = float(frame_budget_ms)
        self.paused = False
        self.over_budget_streak = 0
        self.frames_rendered = 0
        self.frames_dropped = 0
        self._last_tick = self.clock.now()

    @property
    def frame_interval(self) -> float:
        return 1.0 / self.fps

    @property
    def now(self) -> float:
        return self.clock.now()

    def set_terminal_active(self, active: bool) -> None:
        """Pause animations when terminal is unfocused or resizing (UI-03.14)."""
        self.paused = not active

    def record_frame_cost(self, render_ms: float) -> bool:
        """Record render duration; auto-degrade `full` -> `reduced` after 10 consecutive over-budget frames (UI-03.12)."""
        self.frames_rendered += 1
        if render_ms > self.frame_budget_ms:
            self.over_budget_streak += 1
            self.frames_dropped += 1
            if self.over_budget_streak >= 10 and self.mode == MotionMode.FULL:
                self.mode = MotionMode.REDUCED
                return True
        else:
            self.over_budget_streak = 0
        return False

    def tick(self) -> float:
        """Advance scheduler tick and return elapsed delta seconds (0 if paused)."""
        current = self.clock.now()
        dt = max(0.0, current - self._last_tick)
        self._last_tick = current
        return 0.0 if self.paused else dt


class Spinner:
    """12 FPS Braille spinner in Peach with ASCII fallback and static `off` text (UI-03.2, UI-03.11)."""

    def __init__(self, nerd_font: bool = True, fps: float = 12.0) -> None:
        self.nerd_font = nerd_font
        self.fps = fps
        self.frames = get_icons(nerd_font).spinner_frames

    def render(self, now: float, mode: MotionMode) -> str:
        if mode == MotionMode.OFF:
            return "*"
        idx = int(now * self.fps) % len(self.frames)
        return self.frames[idx]


class EasedProgressBar:
    """Eased sub-cell progress bar (~200 ms easing, Mauve->Blue active, 300 ms Green flash) (UI-03.3)."""

    def __init__(
        self,
        *,
        ease_seconds: float = 0.20,
        flash_seconds: float = 0.30,
        nerd_font: bool = True,
    ) -> None:
        self.ease_seconds = ease_seconds
        self.flash_seconds = flash_seconds
        self.blocks = get_icons(nerd_font).progress_blocks
        self._start_val = 0.0
        self._display_val = 0.0
        self._target_val = 0.0
        self._change_at = 0.0
        self._completed_at: float | None = None

    def set_target(self, value: float, now: float) -> None:
        clamped = max(0.0, min(1.0, float(value)))
        if abs(clamped - self._target_val) < 1e-4:
            return
        self._start_val = self.current_value(now)
        self._target_val = clamped
        self._change_at = now
        if clamped >= 1.0 and self._completed_at is None:
            self._completed_at = now
        elif clamped < 1.0:
            self._completed_at = None

    def current_value(self, now: float) -> float:
        if self.ease_seconds <= 0:
            return self._target_val
        t = (now - self._change_at) / self.ease_seconds
        if t >= 1.0:
            self._display_val = self._target_val
        else:
            self._display_val = self._start_val + (self._target_val - self._start_val) * ease_out_cubic(t)
        return self._display_val

    def render(
        self,
        width: int,
        now: float,
        mode: MotionMode,
        palette: Palette,
    ) -> tuple[str, str]:
        """Return (bar_text, hex_color) for current tick."""
        val = self._target_val if mode == MotionMode.OFF else self.current_value(now)
        pct = int(round(val * 100))
        if mode == MotionMode.OFF:
            color = palette.green if pct >= 100 else palette.blue
            return f"[{pct:3d}%]", color

        bar_width = max(4, width)
        exact = val * bar_width
        full_cells = int(exact)
        frac = exact - full_cells
        sub_count = len(self.blocks) - 1
        partial_idx = int(round(frac * sub_count))

        chars: list[str] = [self.blocks[-1]] * min(full_cells, bar_width)
        if len(chars) < bar_width:
            if partial_idx > 0:
                chars.append(self.blocks[partial_idx])
            while len(chars) < bar_width:
                chars.append(" ")
        bar = "".join(chars[:bar_width])

        if val >= 1.0:
            # 300 ms Green flash (slightly brighter toward Text then settles to Green)
            if self._completed_at is not None and (now - self._completed_at) <= self.flash_seconds:
                flash_t = (now - self._completed_at) / self.flash_seconds
                color = lerp_hex(palette.text, palette.green, flash_t)
            else:
                color = palette.green
        else:
            color = lerp_hex(palette.mauve, palette.blue, val)
        return bar, color


class ColorCrossFade:
    """150 ms RGB cross-fade between palette tokens on TrueColor terminals (UI-03.5)."""

    def __init__(self, initial_hex: str, duration_seconds: float = 0.15) -> None:
        self.duration = duration_seconds
        self._from = initial_hex
        self._to = initial_hex
        self._start = 0.0

    def transition_to(self, target_hex: str, now: float) -> None:
        if target_hex == self._to:
            return
        self._from = self.current(now, truecolor=True, mode=MotionMode.FULL)
        self._to = target_hex
        self._start = now

    def current(self, now: float, *, truecolor: bool, mode: MotionMode) -> str:
        if not truecolor or mode != MotionMode.FULL or self.duration <= 0:
            return self._to
        t = (now - self._start) / self.duration
        if t >= 1.0:
            return self._to
        return lerp_hex(self._from, self._to, ease_out_cubic(t))


class EasedGauge:
    """Eased CPU/VRAM gauge with 2-cycle Yellow warning pulse and steady Red critical hold (UI-03.6, UI-03.13)."""

    def __init__(
        self,
        *,
        warn_threshold: float = 75.0,
        crit_threshold: float = 90.0,
        ease_seconds: float = 0.25,
    ) -> None:
        self.warn_threshold = warn_threshold
        self.crit_threshold = crit_threshold
        self.ease_seconds = ease_seconds
        self._start_val = 0.0
        self._target_val = 0.0
        self._changed_at = 0.0
        self._warn_entered_at: float | None = None

    def set_value(self, pct: float, now: float) -> None:
        clamped = max(0.0, min(100.0, float(pct)))
        prev = self._target_val
        self._start_val = self.value(now)
        self._target_val = clamped
        self._changed_at = now
        if clamped >= self.warn_threshold and prev < self.warn_threshold:
            self._warn_entered_at = now
        elif clamped < self.warn_threshold:
            self._warn_entered_at = None

    def value(self, now: float) -> float:
        if self.ease_seconds <= 0:
            return self._target_val
        t = (now - self._changed_at) / self.ease_seconds
        if t >= 1.0:
            return self._target_val
        return self._start_val + (self._target_val - self._start_val) * ease_out_cubic(t)

    def color(self, now: float, mode: MotionMode, palette: Palette) -> str:
        val = self._target_val if mode == MotionMode.OFF else self.value(now)
        if val >= self.crit_threshold:
            return palette.red
        if val >= self.warn_threshold:
            if mode == MotionMode.FULL and self._warn_entered_at is not None:
                # Two cycles at 1.5 Hz (period 0.667s -> total 1.33s, strictly <= 3 Hz per UI-03.13)
                elapsed = now - self._warn_entered_at
                cycle_duration = 1.0 / 1.5
                if elapsed < (2.0 * cycle_duration):
                    phase = 0.5 + 0.5 * math.sin(2.0 * math.pi * 1.5 * elapsed)
                    return lerp_hex(palette.peach, palette.yellow, phase)
            return palette.yellow
        return palette.green


@dataclass
class _TranscriptEntry:
    timestamp: str
    full_text: str
    added_at: float
    reveal_duration: float


class TypewriterStream:
    """Live transcript stream with <= 400 ms typewriter reveal, backlog acceleration, and 1 Hz cursor (UI-03.4)."""

    def __init__(self, max_reveal_seconds: float = 0.40) -> None:
        self.max_reveal_seconds = max_reveal_seconds
        self._entries: list[_TranscriptEntry] = []
        self.scroll_offset: int = 0
        self.auto_scroll: bool = True

    def clear(self) -> None:
        self._entries.clear()
        self.scroll_offset = 0
        self.auto_scroll = True

    def push_segment(self, timestamp: str, text: str, now: float) -> None:
        # Count unrevealed backlog segments to accelerate reveal when busy
        backlog = sum(
            1 for e in self._entries if (now - e.added_at) < e.reveal_duration
        )
        accel = 1.0 / (1.0 + backlog * 0.75)
        duration = max(0.05, self.max_reveal_seconds * accel)
        self._entries.append(
            _TranscriptEntry(
                timestamp=timestamp,
                full_text=text,
                added_at=now,
                reveal_duration=duration,
            )
        )

    def scroll_up(self, lines: int = 1) -> None:
        self.auto_scroll = False
        self.scroll_offset = max(0, self.scroll_offset + lines)

    def scroll_down(self, lines: int = 1) -> None:
        self.scroll_offset = max(0, self.scroll_offset - lines)
        if self.scroll_offset == 0:
            self.auto_scroll = True

    def visible_lines(self, now: float, mode: MotionMode, active: bool = False) -> list[str]:
        out: list[str] = []
        for idx, entry in enumerate(self._entries):
            if mode != MotionMode.FULL:
                shown = entry.full_text
            else:
                ratio = (now - entry.added_at) / max(0.01, entry.reveal_duration)
                if ratio >= 1.0:
                    shown = entry.full_text
                else:
                    n = max(1, int(len(entry.full_text) * max(0.0, ratio)))
                    shown = entry.full_text[:n]
            suffix = ""
            if active and idx == len(self._entries) - 1:
                # 1 Hz blinking block cursor in full mode, static block otherwise (UI-03.4, UI-03.13)
                if mode == MotionMode.FULL:
                    cursor_on = int(now * 2.0) % 2 == 0
                    suffix = " █" if cursor_on else "  "
                else:
                    suffix = " _"
            out.append(f"[{entry.timestamp}] {shown}{suffix}")
        return out


class DaemonBreather:
    """ACTIVE 2 s breathing, static PAUSED, slow Red blink when DISCONNECTED (UI-03.8)."""

    def color(self, status: str, now: float, mode: MotionMode, palette: Palette) -> str:
        st = status.upper()
        if st == "PAUSED":
            return palette.yellow
        if st == "DISCONNECTED":
            if mode == MotionMode.FULL:
                # 0.8 Hz slow blink (well below 3 Hz limit)
                phase = 0.5 + 0.5 * math.sin(2.0 * math.pi * 0.8 * now)
                return lerp_hex(palette.surface1, palette.red, phase)
            return palette.red
        # ACTIVE
        if mode == MotionMode.FULL:
            # 2 s period (0.5 Hz) gentle breathe
            phase = 0.5 + 0.5 * math.sin(2.0 * math.pi * 0.5 * now)
            return lerp_hex(palette.overlay0, palette.green, 0.45 + 0.55 * phase)
        return palette.green


class RowEventAnimator:
    """Tracks 1 s Surface1->Surface0 highlight for newly detected rows and DONE check pop (UI-03.9)."""

    def __init__(self) -> None:
        self._detected_at: dict[str, float] = {}
        self._done_at: dict[str, float] = {}

    def mark_detected(self, key: str, now: float) -> None:
        self._detected_at[key] = now

    def mark_done(self, key: str, now: float) -> None:
        self._done_at[key] = now

    def row_background(
        self,
        key: str,
        now: float,
        mode: MotionMode,
        palette: Palette,
        *,
        selected: bool = False,
    ) -> str:
        if selected:
            return palette.surface0
        if mode != MotionMode.FULL:
            return palette.mantle
        ts = self._detected_at.get(key)
        if ts is None:
            return palette.mantle
        elapsed = now - ts
        if elapsed >= 1.0:
            self._detected_at.pop(key, None)
            return palette.mantle
        return lerp_hex(palette.surface1, palette.surface0, elapsed)

    def done_pop_active(self, key: str, now: float, mode: MotionMode) -> bool:
        if mode != MotionMode.FULL:
            return False
        ts = self._done_at.get(key)
        if ts is None:
            return False
        if (now - ts) > 0.45:
            self._done_at.pop(key, None)
            return False
        return True


class StartupSplash:
    """Optional <= 600 ms title reveal, skippable with any key, disabled by default (UI-03.10)."""

    def __init__(self, enabled: bool = False, duration_seconds: float = 0.55) -> None:
        self.enabled = enabled
        self.duration_seconds = min(0.60, float(duration_seconds))
        self._started_at: float | None = None
        self._skipped = not enabled

    def start(self, now: float) -> None:
        if self.enabled:
            self._started_at = now
            self._skipped = False

    def skip(self) -> None:
        self._skipped = True

    def is_active(self, now: float, mode: MotionMode) -> bool:
        if self._skipped or mode == MotionMode.OFF or self._started_at is None:
            return False
        return (now - self._started_at) < self.duration_seconds

    def progress(self, now: float) -> float:
        if self._started_at is None or self.duration_seconds <= 0:
            return 1.0
        return max(0.0, min(1.0, (now - self._started_at) / self.duration_seconds))
