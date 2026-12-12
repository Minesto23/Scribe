"""Unit tests for configuration schema, validation, and XDG paths."""

from pathlib import Path
import tempfile
import unittest

from scribe.config import (
    ConfigError,
    generate_default_config_toml,
    is_loopback_url,
    load_config,
    validate_and_build_config,
)


class TestConfig(unittest.TestCase):
    def test_defaults_valid_without_warnings(self) -> None:
        cfg = validate_and_build_config({})
        self.assertEqual(cfg.whisper.model, "large-v3")
        self.assertEqual(cfg.whisper.compute_type, "int8_float16")
        self.assertEqual(cfg.tui.theme, "catppuccin-mocha")
        self.assertEqual(cfg.tui.animation_fps, 30)
        self.assertEqual(cfg.subtitles.max_chars_per_line, 42)
        self.assertEqual(cfg.warnings, [])

    def test_default_toml_parses_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "config.toml"
            p.write_text(generate_default_config_toml(), encoding="utf-8")
            cfg = load_config(p)
            self.assertEqual(cfg.warnings, [])
            self.assertEqual(cfg.watch.stable_seconds, 5.0)
            self.assertEqual(cfg.concurrency.vram_budget_mb, 6000)

    def test_unknown_keys_produce_warnings(self) -> None:
        cfg = validate_and_build_config(
            {
                "unknown_section": {"foo": 1},
                "whisper": {"extra_flag": True},
            }
        )
        self.assertEqual(len(cfg.warnings), 2)
        self.assertIn("unknown_section", cfg.warnings[0])
        self.assertIn("whisper.extra_flag", cfg.warnings[1])

    def test_invalid_values_name_exact_key(self) -> None:
        cases = [
            ({"whisper": {"device": "tpu"}}, "whisper.device"),
            ({"whisper": {"compute_type": "fp64"}}, "whisper.compute_type"),
            ({"tui": {"animation_fps": 120}}, "tui.animation_fps"),
            ({"tui": {"animations": "turbo"}}, "tui.animations"),
            ({"tui": {"theme": "dracula"}}, "tui.theme"),
            ({"llm": {"endpoint": "ftp://invalid"}}, "llm.endpoint"),
            ({"subtitles": {"min_duration_seconds": 8.0, "max_duration_seconds": 5.0}}, "subtitles.min_duration_seconds"),
            ({"concurrency": {"gpu_jobs": 0}}, "concurrency.gpu_jobs"),
        ]
        for raw, expected_key in cases:
            with self.subTest(key=expected_key):
                with self.assertRaises(ConfigError) as ctx:
                    validate_and_build_config(raw)
                self.assertEqual(ctx.exception.key, expected_key)
                self.assertIn(expected_key, str(ctx.exception))

    def test_non_loopback_ollama_warns_sec06(self) -> None:
        self.assertTrue(is_loopback_url("http://localhost:11434"))
        self.assertTrue(is_loopback_url("http://127.0.0.1:11434"))
        self.assertFalse(is_loopback_url("http://192.168.1.50:11434"))
        cfg = validate_and_build_config({"llm": {"endpoint": "http://192.168.1.50:11434"}})
        self.assertTrue(any("SEC-06" in w for w in cfg.warnings))


if __name__ == "__main__":
    unittest.main()
