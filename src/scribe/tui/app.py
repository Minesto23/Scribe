"""Catppuccin Mocha TUI application, layout renderer, keyboard navigation, and DEC 2026 output (UI-01..UI-03)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import os
import select
import shutil
import subprocess
import sys
import termios
import time
import tty

from scribe.config import ScribeConfig
from scribe.daemon.daemon import ScribeDaemon
from scribe.ipc.client import IPCClient, IPCError
from scribe.subtitles.converter import parse_md, parse_srt
from scribe.tui.animations import (
    AnimationScheduler,
    Clock,
    ColorCrossFade,
    DaemonBreather,
    EasedGauge,
    EasedProgressBar,
    MonotonicClock,
    MotionMode,
    RowEventAnimator,
    Spinner,
    StartupSplash,
    TypewriterStream,
    resolve_motion_mode,
)
from scribe.tui.theme import (
    ANSI_BOLD,
    ANSI_RESET,
    Palette,
    badge_color_token,
    bg_ansi,
    detect_truecolor,
    fg_ansi,
    format_status_badge,
    get_icons,
    get_palette,
)

# DEC Mode 2026 Synchronized Output (UI-03.14)
DEC_SYNC_START = "\x1b[?2026h"
DEC_SYNC_END = "\x1b[?2026l"

DEFAULT_KEYBINDINGS: dict[str, str] = {
    "add": "a",
    "convert": "c",
    "model": "m",
    "pause": "p",
    "cancel": "x",
    "retry": "r",
    "editor": "e",
    "filter": "/",
    "help": "?",
    "quit": "q",
}

TABS = ("Transcript", "Markdown", "SRT/MD Cues", "Job Log")


@dataclass
class SidebarItem:
    group: str  # inbox | processing | output
    label: str
    status: str  # job state or FILE
    job_id: str | None = None
    path: str = ""
    progress: float = 0.0


@dataclass
class TuiState:
    daemon_status: str = "DISCONNECTED"
    whisper_model: str = "large-v3"
    llm_model: str = "llama3.1:8b"
    cpu_percent: float = 0.0
    vram_used_mb: float = 0.0
    vram_total_mb: float = 0.0
    queue_depth: int = 0
    jobs: list[dict[str, Any]] = field(default_factory=list)
    inbox_files: list[str] = field(default_factory=list)
    output_files: list[str] = field(default_factory=list)
    selected_index: int = 0
    active_tab: int = 0
    focus_pane: str = "sidebar"  # sidebar | viewport
    filter_query: str = ""
    modal: str | None = None  # None | help | filter | add | convert | model | quit_confirm
    modal_input: str = ""
    status_message: str = ""
    selected_job_logs: list[dict[str, Any]] = field(default_factory=list)
    started_local_daemon: bool = False

    def sidebar_items(self) -> list[SidebarItem]:
        items: list[SidebarItem] = []
        q = self.filter_query.strip().lower()

        for job in self.jobs:
            st = str(job.get("state", "QUEUED")).upper()
            src = Path(str(job.get("source_path", ""))).name or job.get("id", "")
            if st in {"QUEUED", "PREPARING", "TRANSCRIBING", "SUMMARIZING", "TRANSLATING", "WRITING", "PAUSED"}:
                grp = "processing"
            elif st == "DONE":
                grp = "output"
            else:
                grp = "processing"
            if q and q not in src.lower() and q not in st.lower():
                continue
            out_paths = job.get("output_paths") or []
            item_path = out_paths[0] if (st == "DONE" and out_paths) else str(job.get("source_path", ""))
            items.append(
                SidebarItem(
                    group=grp,
                    label=src,
                    status=st,
                    job_id=str(job.get("id")),
                    path=item_path,
                    progress=float(job.get("progress", 0.0)),
                )
            )

        for f in self.inbox_files:
            name = Path(f).name
            if q and q not in name.lower():
                continue
            items.append(SidebarItem(group="inbox", label=name, status="QUEUED", path=f))

        for f in self.output_files:
            name = Path(f).name
            if q and q not in name.lower():
                continue
            if any(it.path == f for it in items):
                continue
            items.append(SidebarItem(group="output", label=name, status="DONE", path=f))

        return items

    def selected_item(self) -> SidebarItem | None:
        items = self.sidebar_items()
        if not items:
            return None
        idx = max(0, min(self.selected_index, len(items) - 1))
        self.selected_index = idx
        return items[idx]


def _truncate(text: str, width: int) -> str:
    if width <= 0:
        return ""
    if len(text) <= width:
        return text
    if width == 1:
        return text[:1]
    return text[: width - 1] + "…"


def _pad(text: str, width: int) -> str:
    t = _truncate(text, width)
    return t + (" " * max(0, width - len(t)))


class TuiRenderer:
    """Deterministic frame renderer supporting >= 80x24 compact layout, Catppuccin Mocha, and cell/line diffing."""

    def __init__(
        self,
        palette: Palette,
        scheduler: AnimationScheduler,
        *,
        nerd_font: bool = True,
        truecolor: bool = True,
        keybindings: dict[str, str] | None = None,
    ) -> None:
        self.palette = palette
        self.scheduler = scheduler
        self.nerd_font = nerd_font
        self.truecolor = truecolor
        self.icons = get_icons(nerd_font)
        self.keys = {**DEFAULT_KEYBINDINGS, **(keybindings or {})}

        self.spinner = Spinner(nerd_font=nerd_font)
        self.progress_bar = EasedProgressBar(nerd_font=nerd_font)
        self.cpu_gauge = EasedGauge()
        self.vram_gauge = EasedGauge()
        self.breather = DaemonBreather()
        self.transcript = TypewriterStream()
        self.row_anim = RowEventAnimator()
        self.sidebar_border = ColorCrossFade(palette.mauve, duration_seconds=0.12)
        self.viewport_border = ColorCrossFade(palette.overlay0, duration_seconds=0.12)
        self.splash = StartupSplash(enabled=False)
        self._last_frame_lines: list[str] = []

    def _style(self, text: str, fg: str | None = None, bg: str | None = None, bold: bool = False) -> str:
        prefix = ""
        if bold:
            prefix += ANSI_BOLD
        if fg:
            prefix += fg_ansi(fg, self.truecolor)
        if bg:
            prefix += bg_ansi(bg, self.truecolor)
        if not prefix:
            return text
        return f"{prefix}{text}{ANSI_RESET}"

    def _build_viewport_lines(self, state: TuiState, width: int, height: int, now: float) -> list[str]:
        p = self.palette
        mode = self.scheduler.mode
        sel = state.selected_item()
        lines: list[str] = []

        if state.active_tab == 0:
            # Tab 0: Live Transcript + Active Progress Bar
            is_active = bool(sel and sel.status in {"PREPARING", "TRANSCRIBING", "SUMMARIZING", "TRANSLATING"})
            if sel is not None:
                self.progress_bar.set_target(sel.progress, now)
                bar_str, bar_col = self.progress_bar.render(max(10, width - 22), now, mode, p)
                spin = self.spinner.render(now, mode) if is_active else self.icons.check
                lines.append(
                    self._style(f" {sel.label} ", fg=p.text, bold=True)
                    + self._style(f"{format_status_badge(sel.status)} ", fg=badge_color_token(sel.status, p))
                    + self._style(f"{spin}", fg=p.peach)
                )
                lines.append(
                    self._style(" Progress: ", fg=p.subtext0)
                    + self._style(bar_str, fg=bar_col)
                    + self._style(f" {int(round(sel.progress * 100)):3d}%", fg=p.text)
                )
                lines.append(self._style("─" * max(1, width), fg=p.surface1))

            stream_lines = self.transcript.visible_lines(now, mode, active=is_active)
            if not stream_lines:
                lines.append(self._style(" Waiting for live transcription segments...", fg=p.subtext0))
            else:
                avail = max(1, height - len(lines))
                if self.transcript.auto_scroll:
                    window = stream_lines[-avail:]
                else:
                    end_idx = max(1, len(stream_lines) - self.transcript.scroll_offset)
                    start_idx = max(0, end_idx - avail)
                    window = stream_lines[start_idx:end_idx]
                for sl in window:
                    lines.append(self._style(" " + _truncate(sl, width - 1), fg=p.text))

        elif state.active_tab == 1:
            # Tab 1: Syntax-highlighted Markdown Preview
            content = ""
            if sel and sel.path and Path(sel.path).exists() and Path(sel.path).suffix.lower() == ".md":
                try:
                    content = Path(sel.path).read_text(encoding="utf-8", errors="replace")
                except OSError:
                    content = "(Unable to read Markdown file)"
            if not content:
                lines.append(self._style(" Select a .md file or completed voice note to preview.", fg=p.subtext0))
            else:
                for raw in content.splitlines()[:height]:
                    if raw.startswith("#"):
                        lines.append(self._style(_truncate(raw, width), fg=p.mauve, bold=True))
                    elif raw.startswith("- [ ]") or raw.startswith("- [x]"):
                        lines.append(self._style(_truncate(raw, width), fg=p.green))
                    elif raw.startswith("---"):
                        lines.append(self._style(_truncate(raw, width), fg=p.overlay0))
                    elif raw.startswith(">"):
                        lines.append(self._style(_truncate(raw, width), fg=p.subtext0))
                    else:
                        lines.append(self._style(_truncate(raw, width), fg=p.text))

        elif state.active_tab == 2:
            # Tab 2: SRT/MD Side-by-Side Cue Viewer with Validation Markers (UI-01.4)
            if sel and sel.path and Path(sel.path).exists() and Path(sel.path).suffix.lower() in {".srt", ".md"}:
                try:
                    raw = Path(sel.path).read_text(encoding="utf-8", errors="replace")
                    res = parse_srt(raw) if Path(sel.path).suffix.lower() == ".srt" else parse_md(raw)
                except OSError:
                    res = None
            else:
                res = None

            if res is None:
                lines.append(self._style(" Select an .srt or .md subtitle file to inspect cues.", fg=p.subtext0))
            else:
                status_col = p.green if res.is_valid else p.red
                summary = f" Cues: {len(res.cues)} | Errors: {len(res.errors)} | Warnings: {len(res.warnings)}"
                lines.append(self._style(_truncate(summary, width), fg=status_col, bold=True))
                for issue in res.issues[:3]:
                    icol = p.red if issue.severity == "error" else p.yellow
                    lines.append(self._style(" ! " + _truncate(issue.format_human(), width - 3), fg=icol))
                half = max(12, (width - 3) // 2)
                for cue in res.cues[: max(1, height - len(lines))]:
                    left = f"#{cue.index or 0} {cue.start_ts}->{cue.end_ts}"
                    right = " / ".join(cue.lines)
                    lines.append(
                        self._style(_pad(left, half), fg=p.blue)
                        + self._style(" │ ", fg=p.surface1)
                        + self._style(_truncate(right, width - half - 3), fg=p.text)
                    )

        else:
            # Tab 3: Job Log
            if not state.selected_job_logs:
                lines.append(self._style(" No job log entries loaded for current selection.", fg=p.subtext0))
            else:
                for entry in state.selected_job_logs[-height:]:
                    st = str(entry.get("state", "INFO"))
                    msg = str(entry.get("message", ""))
                    lines.append(
                        self._style(f" {format_status_badge(st)} ", fg=badge_color_token(st, p))
                        + self._style(_truncate(msg, max(1, width - len(st) - 4)), fg=p.text)
                    )

        while len(lines) < height:
            lines.append(self._style(" " * width, bg=p.base))
        return lines[:height]

    def render_plain_and_ansi(self, state: TuiState, width: int, height: int) -> tuple[list[str], list[str]]:
        """Render frame as both ANSI-styled lines and plain-text lines (for snapshot testing)."""
        now = self.scheduler.now
        mode = self.scheduler.mode
        p = self.palette
        w = max(80, width)
        h = max(24, height)

        # Optional startup splash (UI-03.10)
        if self.splash.is_active(now, mode):
            prog = self.splash.progress(now)
            title = "S C R I B E  v 2 . 0"
            reveal = max(1, int(len(title) * prog))
            plain_lines = [" " * w for _ in range(h)]
            mid = h // 2
            banner = title[:reveal].center(w)
            plain_lines[mid] = banner
            ansi_lines = [self._style(ln, fg=p.mauve, bg=p.crust, bold=(i == mid)) for i, ln in enumerate(plain_lines)]
            return plain_lines, ansi_lines

        # Update gauges & focus transitions
        self.cpu_gauge.set_value(state.cpu_percent, now)
        vram_pct = (state.vram_used_mb / state.vram_total_mb * 100.0) if state.vram_total_mb > 0 else 0.0
        self.vram_gauge.set_value(vram_pct, now)
        self.sidebar_border.transition_to(p.mauve if state.focus_pane == "sidebar" else p.overlay0, now)
        self.viewport_border.transition_to(p.mauve if state.focus_pane == "viewport" else p.overlay0, now)

        # Header (2 rows, Crust background, UI-01.2)
        daemon_col = self.breather.color(state.daemon_status, now, mode, p)
        cpu_col = self.cpu_gauge.color(now, mode, p)
        vram_col = self.vram_gauge.color(now, mode, p)
        vram_str = (
            f"VRAM {int(state.vram_used_mb)}/{int(state.vram_total_mb)}MB"
            if state.vram_total_mb > 0
            else "VRAM N/A"
        )
        hdr1_plain = _pad(
            f" {self.icons.active} SCRIBE [{state.daemon_status}]  Whisper:{state.whisper_model}  LLM:{state.llm_model}",
            w,
        )
        hdr2_plain = _pad(
            f" Queue:{state.queue_depth}  CPU:{state.cpu_percent:4.1f}%  {vram_str}  Mode:{mode.value}",
            w,
        )
        hdr1_ansi = (
            self._style(f" {self.icons.active} SCRIBE ", fg=p.mauve, bg=p.crust, bold=True)
            + self._style(f"[{state.daemon_status}]", fg=daemon_col, bg=p.crust, bold=True)
            + self._style(
                _pad(f"  Whisper:{state.whisper_model}  LLM:{state.llm_model}", max(0, w - 13 - len(state.daemon_status))),
                fg=p.text,
                bg=p.crust,
            )
        )
        hdr2_ansi = (
            self._style(f" Queue:{state.queue_depth}  ", fg=p.lavender, bg=p.crust)
            + self._style(f"CPU:{state.cpu_percent:4.1f}%  ", fg=cpu_col, bg=p.crust)
            + self._style(f"{vram_str}  ", fg=vram_col, bg=p.crust)
            + self._style(_pad(f"Mode:{mode.value}", max(0, w - 35 - len(vram_str))), fg=p.subtext0, bg=p.crust)
        )

        # Body layout: left sidebar + right tabbed viewport (compact at 80x24)
        body_h = max(10, h - 4)
        sidebar_w = max(26, min(36, w // 3))
        viewport_w = w - sidebar_w - 1

        sb_border_col = self.sidebar_border.current(now, truecolor=self.truecolor, mode=mode)
        vp_border_col = self.viewport_border.current(now, truecolor=self.truecolor, mode=mode)

        items = state.sidebar_items()
        sel_idx = max(0, min(state.selected_index, len(items) - 1)) if items else -1

        # Build sidebar rows
        sb_plain: list[str] = []
        sb_ansi: list[str] = []
        sb_title = f" {self.icons.folder} Files & Queue" + (f" [/{state.filter_query}]" if state.filter_query else "")
        sb_plain.append(_pad(sb_title, sidebar_w))
        sb_ansi.append(self._style(_pad(sb_title, sidebar_w), fg=sb_border_col, bg=p.mantle, bold=True))

        last_group = None
        for idx, item in enumerate(items):
            if len(sb_plain) >= body_h:
                break
            if item.group != last_group:
                last_group = item.group
                grp_hdr = f" {self.icons.folder} {item.group}/"
                sb_plain.append(_pad(grp_hdr, sidebar_w))
                sb_ansi.append(self._style(_pad(grp_hdr, sidebar_w), fg=p.lavender, bg=p.mantle, bold=True))
                if len(sb_plain) >= body_h:
                    break
            is_sel = idx == sel_idx
            badge = format_status_badge(item.status)
            spin = (
                self.spinner.render(now, mode) + " "
                if item.status in {"TRANSCRIBING", "SUMMARIZING", "TRANSLATING"}
                else ""
            )
            pop = (
                f" {self.icons.check}!"
                if self.row_anim.done_pop_active(item.job_id or item.path, now, mode)
                else ""
            )
            row_txt = f"  {spin}{badge} {item.label}{pop}"
            row_bg = self.row_anim.row_background(
                item.job_id or item.path, now, mode, p, selected=is_sel
            )
            row_fg = p.text if is_sel else badge_color_token(item.status, p)
            sb_plain.append(_pad(row_txt, sidebar_w))
            sb_ansi.append(self._style(_pad(row_txt, sidebar_w), fg=row_fg, bg=row_bg, bold=is_sel))

        while len(sb_plain) < body_h:
            sb_plain.append(" " * sidebar_w)
            sb_ansi.append(self._style(" " * sidebar_w, bg=p.mantle))

        # Viewport tab bar + content
        tab_plain_parts: list[str] = []
        tab_ansi_parts: list[str] = []
        for idx, tname in enumerate(TABS):
            lbl = f" {idx + 1}:{tname} "
            tab_plain_parts.append(lbl)
            if idx == state.active_tab:
                tab_ansi_parts.append(self._style(lbl, fg=p.mauve, bg=p.surface0, bold=True))
            else:
                tab_ansi_parts.append(self._style(lbl, fg=p.subtext0, bg=p.mantle))
        tab_bar_plain = _pad("".join(tab_plain_parts), viewport_w)
        tab_bar_ansi = "".join(tab_ansi_parts) + self._style(
            " " * max(0, viewport_w - len("".join(tab_plain_parts))), bg=p.mantle
        )

        vp_content_ansi = self._build_viewport_lines(state, viewport_w, body_h - 1, now)
        vp_plain_rows = [tab_bar_plain] + [_pad("", viewport_w) for _ in range(body_h - 1)]
        vp_ansi_rows = [tab_bar_ansi] + vp_content_ansi

        plain_lines = [hdr1_plain, hdr2_plain]
        ansi_lines = [hdr1_ansi, hdr2_ansi]
        sep = self._style("│", fg=vp_border_col, bg=p.base)
        for r in range(body_h):
            plain_lines.append(sb_plain[r] + "│" + vp_plain_rows[r])
            ansi_lines.append(sb_ansi[r] + sep + vp_ansi_rows[r])

        # Footer (2 rows: status message + keybinding hints, UI-01.5)
        k = self.keys
        hints = (
            f" [{k['add']}]Add [{k['convert']}]Convert [{k['model']}]Model "
            f"[{k['pause']}]Pause [{k['cancel']}]Cancel [{k['retry']}]Retry "
            f"[{k['editor']}]$EDITOR [{k['filter']}]Filter [{k['help']}]Help [{k['quit']}]Quit"
        )
        msg_line = f" {state.status_message}" if state.status_message else " Ready · Tab:Focus  1-4:Tabs  j/k:Move"
        plain_lines.append(_pad(msg_line, w))
        plain_lines.append(_pad(hints, w))
        ansi_lines.append(self._style(_pad(msg_line, w), fg=p.subtext0, bg=p.crust))
        ansi_lines.append(self._style(_pad(hints, w), fg=p.lavender, bg=p.crust))

        # Modal overlays (Help `?`, Input prompts, Quit confirm)
        if state.modal is not None:
            overlay_lines = self._modal_lines(state, w)
            start_r = max(2, (h - len(overlay_lines)) // 2)
            for idx, mline in enumerate(overlay_lines):
                row_i = start_r + idx
                if 0 <= row_i < len(plain_lines):
                    plain_lines[row_i] = _pad(mline, w)
                    ansi_lines[row_i] = self._style(_pad(mline, w), fg=p.text, bg=p.surface0, bold=(idx == 0))

        return plain_lines, ansi_lines

    def _modal_lines(self, state: TuiState, width: int) -> list[str]:
        if state.modal == "help":
            k = self.keys
            return [
                " === Scribe Keybindings (press Esc or ? to close) ===",
                f"  j/k / Up/Down : Navigate files & jobs    Tab / h/l : Switch pane",
                f"  1-4           : Switch viewport tab      {k['filter']}         : Filter list",
                f"  {k['add']}             : Enqueue file             {k['convert']}         : Convert SRT<->MD",
                f"  {k['model']}             : Switch Whisper/LLM model {k['pause']}         : Pause/Resume daemon",
                f"  {k['cancel']}             : Cancel selected job      {k['retry']}         : Retry failed job",
                f"  {k['editor']}             : Open in $EDITOR          {k['quit']}         : Quit TUI",
            ]
        if state.modal == "quit_confirm":
            return [
                " === Quit Scribe TUI ===",
                "  Scribe TUI started the local daemon.",
                "  Stop daemon too? [y] Yes, stop daemon  [n] No, leave running  [Esc] Cancel",
            ]
        if state.modal == "filter":
            return [
                " === Filter Sidebar (Enter to apply, Esc to clear) ===",
                f"  Query: {state.modal_input}_",
            ]
        if state.modal == "add":
            return [
                " === Enqueue File (Enter to submit, Esc to cancel) ===",
                f"  Path: {state.modal_input}_",
            ]
        if state.modal == "convert":
            return [
                " === Convert SRT <-> MD (Enter to run, Esc to cancel) ===",
                f"  Path: {state.modal_input}_",
            ]
        if state.modal == "model":
            return [
                " === Switch Whisper Model (Enter to apply, Esc to cancel) ===",
                f"  Whisper model: {state.modal_input}_",
            ]
        return []

    def render_diff_ansi(self, state: TuiState, width: int, height: int) -> str:
        """Emit DEC 2026 synchronized output redrawing only changed rows (UI-03.14)."""
        t0 = time.perf_counter()
        _plain, ansi_lines = self.render_plain_and_ansi(state, width, height)
        chunks = [DEC_SYNC_START]
        for idx, line in enumerate(ansi_lines):
            if idx >= len(self._last_frame_lines) or self._last_frame_lines[idx] != line:
                chunks.append(f"\x1b[{idx + 1};1H{line}")
        chunks.append(DEC_SYNC_END)
        self._last_frame_lines = ansi_lines
        cost_ms = (time.perf_counter() - t0) * 1000.0
        self.scheduler.record_frame_cost(cost_ms)
        return "".join(chunks)


class ScribeTuiApp:
    """Interactive terminal client connecting to ScribeDaemon over IPC (or launching it if absent)."""

    def __init__(
        self,
        cfg: ScribeConfig,
        *,
        no_animations: bool = False,
        clock: Clock | None = None,
    ) -> None:
        self.cfg = cfg
        self.palette = get_palette(cfg.tui.theme)
        mode = resolve_motion_mode(cfg.tui.animations, no_animations_flag=no_animations)
        self.scheduler = AnimationScheduler(
            fps=cfg.tui.animation_fps,
            mode=mode,
            clock=clock or MonotonicClock(),
        )
        self.renderer = TuiRenderer(
            self.palette,
            self.scheduler,
            nerd_font=cfg.tui.nerd_font,
            truecolor=detect_truecolor(),
            keybindings=cfg.tui.keybindings,
        )
        self.renderer.splash = StartupSplash(enabled=cfg.tui.startup_splash)
        self.state = TuiState(
            whisper_model=cfg.whisper.model,
            llm_model=cfg.llm.model,
        )
        self.client: IPCClient | None = None
        self._local_daemon: ScribeDaemon | None = None
        self._running = False
        self._stop_daemon_on_exit = False

    def connect_or_start_daemon(self) -> None:
        """Attach to running daemon, or start an in-process/background one if absent (UI-01.8)."""
        client = IPCClient(self.cfg.paths.socket)
        try:
            client.connect(subscribe=True)
            self.client = client
            self.state.started_local_daemon = False
            self._refresh_from_daemon()
            return
        except OSError:
            pass

        # Start daemon automatically if none is listening
        daemon = ScribeDaemon(self.cfg, install_signals=False)
        daemon.start()
        self._local_daemon = daemon
        self.state.started_local_daemon = True

        client = IPCClient(self.cfg.paths.socket)
        client.connect(subscribe=True)
        self.client = client
        self._refresh_from_daemon()

    def _refresh_from_daemon(self) -> None:
        if not self.client or not self.client.connected:
            self.state.daemon_status = "DISCONNECTED"
            return
        try:
            st = self.client.call("status")
            self.state.daemon_status = str(st.get("status", "ACTIVE"))
            self.state.whisper_model = str(st.get("whisper_model", self.cfg.whisper.model))
            self.state.llm_model = str(st.get("llm_model", self.cfg.llm.model))
            self.state.queue_depth = int(st.get("queue_depth", 0))
            metrics = st.get("metrics") or {}
            self.state.cpu_percent = float(metrics.get("cpu_percent", 0.0))
            self.state.vram_used_mb = float(metrics.get("vram_used_mb", 0.0))
            self.state.vram_total_mb = float(metrics.get("vram_total_mb", 0.0))

            jobs_resp = self.client.call("list_jobs", {"limit": 100})
            self.state.jobs = list(jobs_resp.get("jobs") or [])
        except IPCError:
            self.state.daemon_status = "DISCONNECTED"

    def process_ipc_events(self) -> None:
        if not self.client:
            return
        now = self.scheduler.now
        for ev_name, data in self.client.drain_events():
            if ev_name == "metrics":
                self.state.cpu_percent = float(data.get("cpu_percent", 0.0))
                self.state.vram_used_mb = float(data.get("vram_used_mb", 0.0))
                self.state.vram_total_mb = float(data.get("vram_total_mb", 0.0))
                self.state.queue_depth = int(data.get("queue_depth", 0))
                if "status" in data:
                    self.state.daemon_status = str(data["status"])
            elif ev_name == "job_updated":
                jid = data.get("id")
                replaced = False
                for i, existing in enumerate(self.state.jobs):
                    if existing.get("id") == jid:
                        self.state.jobs[i] = data
                        replaced = True
                        break
                if not replaced:
                    self.state.jobs.insert(0, data)
                if data.get("state") == "DONE" and jid:
                    self.renderer.row_anim.mark_done(str(jid), now)
            elif ev_name == "file_detected":
                path_str = str(data.get("path", ""))
                if path_str:
                    self.renderer.row_anim.mark_detected(path_str, now)
            elif ev_name == "segment_transcribed":
                start = float(data.get("start", 0.0))
                text = str(data.get("text", ""))
                mm, ss = divmod(int(start), 60)
                self.renderer.transcript.push_segment(f"{mm:02d}:{ss:02d}", text, now)

    def handle_key(self, key: str) -> bool:
        """Process one keypress. Returns False when the TUI should exit."""
        if self.renderer.splash.is_active(self.scheduler.now, self.scheduler.mode):
            self.renderer.splash.skip()
            return True

        # Modal input handling
        if self.state.modal == "help":
            if key in ("\x1b", "?", "q"):
                self.state.modal = None
            return True

        if self.state.modal == "quit_confirm":
            if key.lower() == "y":
                self._stop_daemon_on_exit = True
                return False
            if key.lower() == "n":
                self._stop_daemon_on_exit = False
                return False
            if key == "\x1b":
                self.state.modal = None
            return True

        if self.state.modal in {"filter", "add", "convert", "model"}:
            if key == "\x1b":
                if self.state.modal == "filter":
                    self.state.filter_query = ""
                self.state.modal = None
                self.state.modal_input = ""
            elif key in ("\r", "\n"):
                self._submit_modal()
            elif key in ("\x7f", "\b"):
                self.state.modal_input = self.state.modal_input[:-1]
            elif len(key) == 1 and key.isprintable():
                self.state.modal_input += key
                if self.state.modal == "filter":
                    self.state.filter_query = self.state.modal_input
            return True

        k = self.renderer.keys
        if key == k["quit"]:
            if self.state.started_local_daemon:
                self.state.modal = "quit_confirm"
                return True
            return False
        if key == k["help"]:
            self.state.modal = "help"
            return True
        if key == k["filter"]:
            self.state.modal = "filter"
            self.state.modal_input = self.state.filter_query
            return True
        if key == k["add"]:
            self.state.modal = "add"
            self.state.modal_input = ""
            return True
        if key == k["convert"]:
            self.state.modal = "convert"
            self.state.modal_input = ""
            return True
        if key == k["model"]:
            self.state.modal = "model"
            self.state.modal_input = self.state.whisper_model
            return True
        if key in ("j", "\x1b[B"):
            if self.state.focus_pane == "sidebar":
                self.state.selected_index += 1
            else:
                self.renderer.transcript.scroll_down(1)
            return True
        if key in ("k", "\x1b[A"):
            if self.state.focus_pane == "sidebar":
                self.state.selected_index = max(0, self.state.selected_index - 1)
            else:
                self.renderer.transcript.scroll_up(1)
            return True
        if key in ("\t", "h", "l", "\x1b[C", "\x1b[D"):
            self.state.focus_pane = "viewport" if self.state.focus_pane == "sidebar" else "sidebar"
            return True
        if key in ("1", "2", "3", "4"):
            self.state.active_tab = int(key) - 1
            if self.state.active_tab == 3:
                self._load_selected_logs()
            return True
        if key == k["pause"] and self.client and self.client.connected:
            method = "resume" if self.state.daemon_status == "PAUSED" else "pause"
            res = self.client.call(method)
            self.state.daemon_status = str(res.get("status", "ACTIVE"))
            self.state.status_message = f"Daemon {self.state.daemon_status}"
            return True
        if key == k["cancel"] and self.client and self.client.connected:
            sel = self.state.selected_item()
            if sel and sel.job_id:
                self.client.call("cancel", {"job_id": sel.job_id})
                self.state.status_message = f"Cancelled job {sel.job_id}"
            return True
        if key == k["retry"] and self.client and self.client.connected:
            sel = self.state.selected_item()
            if sel and sel.job_id:
                try:
                    self.client.call("retry", {"job_id": sel.job_id})
                    self.state.status_message = f"Retrying job {sel.job_id}"
                except IPCError as exc:
                    self.state.status_message = f"Retry error: {exc}"
            return True
        if key == k["editor"]:
            self.open_selected_in_editor()
            return True
        return True

    def _load_selected_logs(self) -> None:
        sel = self.state.selected_item()
        if not sel or not sel.job_id or not self.client or not self.client.connected:
            self.state.selected_job_logs = []
            return
        try:
            resp = self.client.call("get_job_log", {"job_id": sel.job_id})
            self.state.selected_job_logs = list(resp.get("logs") or [])
        except IPCError:
            self.state.selected_job_logs = []

    def _submit_modal(self) -> None:
        modal = self.state.modal
        val = self.state.modal_input.strip()
        self.state.modal = None
        self.state.modal_input = ""
        if not val or not self.client or not self.client.connected:
            return
        try:
            if modal == "filter":
                self.state.filter_query = val
            elif modal == "add":
                p = Path(val).expanduser()
                mode = "video" if p.suffix.lower() in {".mp4", ".mkv", ".webm", ".mov", ".avi"} else "voice"
                res = self.client.call("enqueue", {"source_path": str(p), "mode": mode})
                self.state.status_message = f"Enqueued {p.name} ({res['job']['id']})"
            elif modal == "convert":
                res = self.client.call("convert", {"source_path": val})
                self.state.status_message = f"Converted -> {res['output_path']} ({res['cue_count']} cues)"
            elif modal == "model":
                res = self.client.call("set_model", {"whisper_model": val})
                self.state.whisper_model = res["whisper_model"]
                self.state.status_message = f"Whisper model set to {self.state.whisper_model}"
        except IPCError as exc:
            self.state.status_message = f"Error: {exc}"

    def open_selected_in_editor(self) -> bool:
        """Suspend TUI, launch $EDITOR on selected file, and restore TUI cleanly (UI-01.9)."""
        sel = self.state.selected_item()
        if not sel or not sel.path or not Path(sel.path).exists():
            self.state.status_message = "No editable file selected"
            return False
        editor = os.environ.get("EDITOR") or os.environ.get("VISUAL") or "vi"
        if sys.stdin.isatty():
            sys.stdout.write("\x1b[?25h\x1b[?1049l")
            sys.stdout.flush()
        try:
            subprocess.run([editor, sel.path], check=False)
        finally:
            if sys.stdin.isatty():
                sys.stdout.write("\x1b[?1049h\x1b[?25l")
                sys.stdout.flush()
                self.renderer._last_frame_lines.clear()
        return True

    def run(self) -> int:
        """Run interactive TUI loop (uses Textual adapter if installed, else built-in engine)."""
        # Prefer Textual adapter if installed and not forced off
        if os.environ.get("SCRIBE_TUI_ENGINE", "").lower() != "native":
            try:
                from scribe.tui.textual_app import run_textual_tui

                return run_textual_tui(self.cfg, no_animations=(self.scheduler.mode == MotionMode.OFF))
            except ImportError:
                pass

        self.connect_or_start_daemon()
        self.renderer.splash.start(self.scheduler.now)
        self._running = True

        fd = sys.stdin.fileno()
        old_term = termios.tcgetattr(fd) if sys.stdin.isatty() else None
        try:
            if sys.stdin.isatty():
                tty.setraw(fd)
                sys.stdout.write("\x1b[?1049h\x1b[?25l\x1b[2J")
                sys.stdout.flush()

            while self._running:
                self.process_ipc_events()
                size = shutil.get_terminal_size((100, 30))
                frame = self.renderer.render_diff_ansi(self.state, size.columns, size.lines)
                sys.stdout.write(frame)
                sys.stdout.flush()

                timeout = self.scheduler.frame_interval
                if sys.stdin.isatty():
                    ready, _, _ = select.select([sys.stdin], [], [], timeout)
                    if ready:
                        ch = os.read(fd, 8).decode("utf-8", errors="ignore")
                        if ch == "\x03":  # Ctrl-C
                            break
                        if not self.handle_key(ch):
                            break
                else:
                    time.sleep(timeout)
                    break
        finally:
            if old_term is not None:
                termios.tcsetattr(fd, termios.TCSADRAIN, old_term)
                sys.stdout.write("\x1b[?25h\x1b[?1049l")
                sys.stdout.flush()
            if self.client is not None:
                self.client.close()
            if self._local_daemon is not None and self._stop_daemon_on_exit:
                self._local_daemon.stop()
        return 0
