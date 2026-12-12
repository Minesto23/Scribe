"""Optional Textual framework TUI adapter sharing Catppuccin Mocha tokens and IPC client (UI-01.1, OD-2)."""

from __future__ import annotations

from scribe.config import ScribeConfig
from scribe.tui.theme import get_palette


def build_textual_css(theme_name: str = "catppuccin-mocha") -> str:
    """Generate Textual CSS exclusively from theme module tokens (zero hardcoded hex, UI-02)."""
    p = get_palette(theme_name)
    return f"""
Screen {{
    background: {p.base};
    color: {p.text};
}}
Header, Footer {{
    background: {p.crust};
    color: {p.lavender};
}}
#sidebar {{
    width: 34;
    background: {p.mantle};
    border: solid {p.overlay0};
}}
#sidebar:focus-within {{
    border: solid {p.mauve};
}}
#viewport {{
    background: {p.base};
    border: solid {p.overlay0};
}}
#viewport:focus-within {{
    border: solid {p.mauve};
}}
.selected {{
    background: {p.surface0};
}}
.done {{
    color: {p.green};
}}
.processing {{
    color: {p.peach};
}}
.error {{
    color: {p.red};
}}
"""


def run_textual_tui(cfg: ScribeConfig, *, no_animations: bool = False) -> int:
    """Launch the Textual reactive app (raises ImportError if `textual` is not installed)."""
    from textual.app import App, ComposeResult  # type: ignore[import-not-found]
    from textual.containers import Horizontal  # type: ignore[import-not-found]
    from textual.widgets import Footer, Header, Static, TabbedContent, TabPane  # type: ignore[import-not-found]

    from scribe.tui.app import ScribeTuiApp

    controller = ScribeTuiApp(cfg, no_animations=no_animations)

    class ScribeTextualApp(App):
        CSS = build_textual_css(cfg.tui.theme)
        BINDINGS = [
            ("q", "quit", "Quit"),
            ("p", "toggle_pause", "Pause/Resume"),
            ("r", "retry_job", "Retry"),
            ("x", "cancel_job", "Cancel"),
            ("?", "show_help", "Help"),
        ]

        def compose(self) -> ComposeResult:
            yield Header(show_clock=True)
            with Horizontal():
                yield Static("Files & Queue", id="sidebar")
                with TabbedContent(id="viewport"):
                    with TabPane("Transcript"):
                        yield Static("Waiting for segments...", id="tab-transcript")
                    with TabPane("Markdown"):
                        yield Static("Markdown preview", id="tab-markdown")
                    with TabPane("SRT/MD Cues"):
                        yield Static("Cue viewer", id="tab-cues")
                    with TabPane("Job Log"):
                        yield Static("Job logs", id="tab-log")
            yield Footer()

        def on_mount(self) -> None:
            controller.connect_or_start_daemon()
            self.set_interval(1.0 / max(10, cfg.tui.animation_fps), self._tick)

        def _tick(self) -> None:
            controller.process_ipc_events()
            lines = [
                f"[{it.status}] {it.label}" for it in controller.state.sidebar_items()
            ] or ["(empty queue)"]
            self.query_one("#sidebar", Static).update("\n".join(lines))

        def action_toggle_pause(self) -> None:
            controller.handle_key("p")

        def action_retry_job(self) -> None:
            controller.handle_key("r")

        def action_cancel_job(self) -> None:
            controller.handle_key("x")

    app = ScribeTextualApp()
    app.run()
    if controller.client is not None:
        controller.client.close()
    return 0
