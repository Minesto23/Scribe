"""Unit tests for subtitle cue formatting (FR-03.5) and hallucination guards (FR-03.7)."""

import unittest

from scribe.config import SubtitlesConfig
from scribe.subtitles.formatter import (
    filter_hallucinations,
    format_segments_to_cues,
    is_hallucination_text,
    rewrap_cue_lines,
)
from scribe.subtitles.models import Segment, WordTimestamp


class TestSubtitleFormatter(unittest.TestCase):
    def test_hallucination_detection_and_filtering(self) -> None:
        self.assertTrue(is_hallucination_text("Thanks for watching.", no_speech_prob=0.6))
        self.assertTrue(is_hallucination_text("yeah yeah yeah yeah yeah", no_speech_prob=0.1))
        self.assertTrue(is_hallucination_text("thank you thank you thank you", no_speech_prob=0.1))
        self.assertFalse(is_hallucination_text("We need to finish the release today.", no_speech_prob=0.05))

        segs = [
            Segment(0.0, 2.0, "Hello everyone, welcome back.", no_speech_prob=0.05),
            Segment(3.0, 5.0, "Thanks for watching.", no_speech_prob=0.75),
        ]
        dropped = filter_hallucinations(segs, drop=True)
        self.assertEqual(len(dropped), 1)
        self.assertEqual(dropped[0].text, "Hello everyone, welcome back.")

        flagged = filter_hallucinations(segs, drop=False)
        self.assertEqual(len(flagged), 2)
        self.assertTrue(flagged[1].flagged_hallucination)

    def test_rewrap_respects_line_limits_and_punctuation(self) -> None:
        text = "We reached the summit at dawn, and the view was breathtaking."
        lines = rewrap_cue_lines(text, max_chars_per_line=42, max_lines=2)
        self.assertEqual(len(lines), 2)
        self.assertTrue(all(len(line) <= 42 for line in lines))
        self.assertTrue(lines[0].endswith(","))

    def test_format_segments_enforces_all_fr035_limits(self) -> None:
        cfg = SubtitlesConfig(
            max_chars_per_line=42,
            max_lines=2,
            min_duration_seconds=1.0,
            max_duration_seconds=7.0,
            max_cps=20.0,
            min_gap_ms=80,
        )
        words_raw = (
            "This is a long continuous spoken sentence with many words. "
            "It keeps talking smoothly across ten full seconds so the subtitle "
            "formatter must split it into clean readable cues without overlap."
        ).split(" ")
        words = []
        t = 0.5
        for w in words_raw:
            words.append(WordTimestamp(start=t, end=t + 0.35, word=w))
            t += 0.38

        segments = [
            Segment(start=0.5, end=t, text=" ".join(words_raw), words=words),
            Segment(start=t + 0.02, end=t + 0.4, text="Short tail.", words=[]),
        ]
        cues = format_segments_to_cues(segments, cfg)
        self.assertGreaterEqual(len(cues), 3)

        prev_end = -1
        for cue in cues:
            self.assertLessEqual(len(cue.lines), cfg.max_lines)
            for line in cue.lines:
                self.assertLessEqual(len(line), cfg.max_chars_per_line)
            self.assertGreaterEqual(cue.duration_ms, 1000)
            self.assertLessEqual(cue.duration_ms, 7000)
            if prev_end >= 0:
                self.assertGreaterEqual(cue.start_ms - prev_end, cfg.min_gap_ms)
            prev_end = cue.end_ms


if __name__ == "__main__":
    unittest.main()
