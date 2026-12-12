"""Unit and deterministic snapshot tests for Catppuccin theme, animation engine, and TUI (UI-01..UI-03)."""

from pathlib import Path
import tempfile
import time
import unittest

from scribe.config import ScribeConfig
from scribe.tui.animations import (
    AnimationScheduler,
    ColorCrossFade,
    DaemonBreather,
    EasedGauge,
    EasedProgressBar,
    ManualClock,
    MotionMode,
    RowEventAnimator,
    Spinner,
    StartupSplash,
    TypewriterStream,
    resolve_motion_mode,
)
from scribe.tui.app import DEC_SYNC_END, DEC_SYNC_START, ScribeTuiApp, TuiRenderer, TuiState
from scribe.tui.textual_app import build_textual_css
from scribe.tui.theme import (
    CATPPUCCIN_MOCHA,
    bg_ansi,
    fg_ansi,
    format_status_badge,
    get_palette,
    lerp_hex,
)


class TestThemeAndAnimations(unittest.TestCase):
    def test_catppuccin_mocha_tokens_and_palettes(self) -> None:
        p = get_palette("catppuccin-mocha")
        self.assertEqual(p.base, "#1e1e2e")
        self.assertEqual(p.mantle, "#181825")
        self.assertEqual(p.crust, "#11111b")
        self.assertEqual(p.mauve, "#cba6f7")
        self.assertEqual(p.green, "#a6e3a1")
        self.assertEqual(p.red, "#f38ba8")

        # Alternate palettes supported (UI-02.2)
        self.assertEqual(get_palette("catppuccin-latte").name, "catppuccin-latte")
        self.assertEqual(get_palette("catppuccin-frappe").name, "catppuccin-frappe")
        self.assertEqual(get_palette("catppuccin-macchiato").name, "catppuccin-macchiato")

        # TrueColor vs 256-color fallback (UI-01.7)
        self.assertTrue(fg_ansi(p.mauve, truecolor=True).startswith("\x1b[38;2;"))
        self.assertTrue(fg_ansi(p.mauve, truecolor=False).startswith("\x1b[38;5;"))
        self.assertTrue(bg_ansi(p.base, truecolor=False).startswith("\x1b[48;5;"))

        # RGB interpolation
        self.assertEqual(lerp_hex("#000000", "#ffffff", 0.5), "#808080")
        self.assertEqual(format_status_badge("done"), "[DONE]")

        # Textual CSS uses theme tokens
        css = build_textual_css("catppuccin-mocha")
        self.assertIn(CATPPUCCIN_MOCHA.base, css)
        self.assertIn(CATPPUCCIN_MOCHA.mauve, css)

    def test_motion_mode_controls_and_auto_degrade(self) -> None:
        self.assertEqual(resolve_motion_mode("full", env={}), MotionMode.FULL)
        self.assertEqual(resolve_motion_mode("full", no_animations_flag=True, env={}), MotionMode.OFF)
        self.assertEqual(resolve_motion_mode("full", env={"SCRIBE_NO_ANIM": "1"}), MotionMode.OFF)
        self.assertEqual(resolve_motion_mode("full", env={"SSH_CONNECTION": "1.2.3.4"}), MotionMode.REDUCED)
        self.assertEqual(resolve_motion_mode("full", env={"TERM": "dumb"}), MotionMode.REDUCED)

        clock = ManualClock(0.0)
        sched = AnimationScheduler(fps=30, mode=MotionMode.FULL, clock=clock, frame_budget_ms=8.0)
        for _ in range(9):
            self.assertFalse(sched.record_frame_cost(10.0))
        # 10th consecutive over-budget frame degrades to reduced (UI-03.12)
        self.assertTrue(sched.record_frame_cost(10.0))
        self.assertEqual(sched.mode, MotionMode.REDUCED)

    def test_spinner_progress_typewriter_and_gauges_deterministic(self) -> None:
        clock = ManualClock(0.0)
        p = CATPPUCCIN_MOCHA

        sp_nerd = Spinner(nerd_font=True)
        sp_ascii = Spinner(nerd_font=False)
        self.assertEqual(sp_nerd.render(0.0, MotionMode.FULL), "⠋")
        self.assertEqual(sp_nerd.render(1.0 / 12.0, MotionMode.FULL), "⠙")
        self.assertEqual(sp_ascii.render(0.0, MotionMode.FULL), "|")
        self.assertEqual(sp_nerd.render(0.5, MotionMode.OFF), "*")

        # Progress bar easing & static off mode (UI-03.3, UI-03.11)
        bar = EasedProgressBar(nerd_font=True)
        bar.set_target(0.42, 0.0)
        static_txt, _ = bar.render(20, 0.0, MotionMode.OFF, p)
        self.assertEqual(static_txt, "[ 42%]")

        # Mid-easing at 100ms is between 0 and 0.42
        mid_val = bar.current_value(0.10)
        self.assertGreater(mid_val, 0.20)
        self.assertLess(mid_val, 0.42)
        self.assertAlmostEqual(bar.current_value(0.25), 0.42, places=3)

        # Completion flash -> Green after 300ms
        bar.set_target(1.0, 1.0)
        _b_txt, flash_col = bar.render(10, 1.05, MotionMode.FULL, p)
        self.assertNotEqual(flash_col, p.green)  # flashing
        _b_txt2, settled_col = bar.render(10, 1.50, MotionMode.FULL, p)
        self.assertEqual(settled_col, p.green)

        # Typewriter reveal + scroll lock (UI-03.4)
        tw = TypewriterStream(max_reveal_seconds=0.40)
        tw.push_segment("00:01", "Hello world from Scribe", 0.0)
        partial = tw.visible_lines(0.10, MotionMode.FULL, active=True)[0]
        full = tw.visible_lines(0.50, MotionMode.FULL, active=False)[0]
        self.assertLess(len(partial), len(full))
        self.assertIn("Hello world from Scribe", full)
        tw.scroll_up(2)
        self.assertFalse(tw.auto_scroll)
        tw.scroll_down(2)
        self.assertTrue(tw.auto_scroll)

        # Gauge thresholds & cross-fade & breather & splash
        gauge = EasedGauge(warn_threshold=75.0, crit_threshold=90.0)
        gauge.set_value(95.0, 0.0)
        self.assertEqual(gauge.color(0.5, MotionMode.FULL, p), p.red)

        xf = ColorCrossFade(p.overlay0, duration_seconds=0.15)
        xf.transition_to(p.mauve, 0.0)
        self.assertEqual(xf.current(0.05, truecolor=False, mode=MotionMode.FULL), p.mauve)
        self.assertNotEqual(xf.current(0.05, truecolor=True, mode=MotionMode.FULL), p.mauve)

        breather = DaemonBreather()
        self.assertEqual(breather.color("PAUSED", 0.5, MotionMode.FULL, p), p.yellow)

        row_anim = RowEventAnimator()
        row_anim.mark_detected("j1", 0.0)
        row_anim.mark_done("j1", 0.0)
        self.assertTrue(row_anim.done_pop_active("j1", 0.2, MotionMode.FULL))
        self.assertFalse(row_anim.done_pop_active("j1", 0.6, MotionMode.FULL))

        splash = StartupSplash(enabled=True, duration_seconds=0.5)
        splash.start(0.0)
        self.assertTrue(splash.is_active(0.2, MotionMode.FULL))
        splash.skip()
        self.assertFalse(splash.is_active(0.2, MotionMode.FULL))


class TestTuiSnapshotAndPerformance(unittest.TestCase):
    def test_snapshot_80x24_diff_and_key_navigation(self) -> None:
        clock = ManualClock(1.0)
        cfg = ScribeConfig()
        app = ScribeTuiApp(cfg, clock=clock)
        app.state.daemon_status = "ACTIVE"
        app.state.cpu_percent = 24.5
        app.state.vram_used_mb = 2048.0
        app.state.vram_total_mb = 8192.0
        app.state.queue_depth = 1

        with tempfile.TemporaryDirectory() as td:
            srt_file = Path(td) / "demo.srt"
            srt_file.write_text("1\n00:00:01,000 --> 00:00:03,000\nSnapshot cue.\n", encoding="utf-8")
            app.state.jobs = [
                {
                    "id": "job1",
                    "source_path": str(srt_file),
                    "state": "TRANSCRIBING",
                    "progress": 0.45,
                    "output_paths": [str(srt_file)],
                }
            ]
            app.renderer.transcript.push_segment("00:01", "Live segment streaming.", 1.0)

            plain, ansi = app.renderer.render_plain_and_ansi(app.state, 80, 24)
            self.assertEqual(len(plain), 24)
            self.assertEqual(len(ansi), 24)
            self.assertIn("SCRIBE [ACTIVE]", plain[0])
            self.assertIn("[TRANSCRIBING]", "\n".join(plain))

            # DEC 2026 sync output & diffing (second identical frame emits no row updates!)
            frame1 = app.renderer.render_diff_ansi(app.state, 80, 24)
            self.assertTrue(frame1.startswith(DEC_SYNC_START))
            self.assertTrue(frame1.endswith(DEC_SYNC_END))
            frame2 = app.renderer.render_diff_ansi(app.state, 80, 24)
            self.assertEqual(frame2, DEC_SYNC_START + DEC_SYNC_END)

            # Switch to SRT/MD Cue Viewer tab (3) and Help overlay (?)
            app.handle_key("3")
            self.assertEqual(app.state.active_tab, 2)
            app.handle_key("?")
            self.assertEqual(app.state.modal, "help")
            help_plain, _ = app.renderer.render_plain_and_ansi(app.state, 80, 24)
            self.assertIn("Scribe Keybindings", "\n".join(help_plain))
            app.handle_key("\x1b")
            self.assertIsNone(app.state.modal)

            # Quit confirmation when TUI started the local daemon (UI-01.8)
            app.state.started_local_daemon = True
            self.assertTrue(app.handle_key("q"))
            self.assertEqual(app.state.modal, "quit_confirm")
            self.assertFalse(app.handle_key("n"))
            self.assertFalse(app._stop_daemon_on_exit)

    def test_tui_frame_budget_sustains_over_30fps_ac8(self) -> None:
        """Acceptance Criterion #8 / UI-03.1: rendering stays well within 8 ms budget (>= 30 FPS)."""
        clock = ManualClock(0.0)
        sched = AnimationScheduler(fps=30, mode=MotionMode.FULL, clock=clock)
        renderer = TuiRenderer(CATPPUCCIN_MOCHA, sched)
        state = TuiState(
            daemon_status="ACTIVE",
            cpu_percent=42.0,
            vram_used_mb=3500.0,
            vram_total_mb=8192.0,
            jobs=[
                {"id": f"j{i}", "source_path": f"/inbox/note_{i}.m4a", "state": "TRANSCRIBING", "progress": i / 10.0}
                for i in range(10)
            ],
        )
        t0 = time.perf_counter()
        frames = 60
        for _ in range(frames):
            clock.advance(1.0 / 30.0)
            renderer.render_diff_ansi(state, 120, 36)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        avg_ms = elapsed_ms / frames
        self.assertLess(avg_ms, 8.0, f"Average frame render took {avg_ms:.2f} ms (> 8 ms budget)")


if __name__ == "__main__":
    unittest.main()
