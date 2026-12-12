"""Unit tests for lossless SRT <-> MD converter and validator (FR-04, §5.1, AC #5)."""

from pathlib import Path
import codecs
import tempfile
import unittest

from scribe.subtitles.converter import (
    ConversionError,
    convert_file,
    decode_subtitle_bytes,
    format_srt,
    md_to_srt,
    parse_md,
    parse_srt,
    srt_to_md,
)
from scribe.subtitles.models import Cue, format_timestamp_ms, parse_timestamp_ms


class TestSrtMdConverter(unittest.TestCase):
    def test_timestamp_parsing_and_formatting(self) -> None:
        self.assertEqual(parse_timestamp_ms("00:01:12,400"), 72400)
        self.assertEqual(format_timestamp_ms(72400), "00:01:12,400")
        with self.assertRaises(ValueError):
            parse_timestamp_ms("00:60:00,000")
        with self.assertRaises(ValueError):
            parse_timestamp_ms("00:01:12.400")

    def test_roundtrip_multiline_html_tags_and_renumbering(self) -> None:
        raw_srt = (
            "10\n"
            "00:01:12,400 --> 00:01:15,850\n"
            "<i>Dialogue line one.</i>\n"
            "<b>Dialogue line two.</b>\n"
            "\n"
            "20\n"
            "00:01:16,000 --> 00:01:18,200\n"
            "Next cue with Unicode: café — naïve.\n"
        )
        md, res1 = srt_to_md(raw_srt)
        self.assertTrue(res1.is_valid)
        self.assertIn("### [00:01:12,400 --> 00:01:15,850]", md)
        self.assertNotIn("#1", md)

        rebuilt, res2 = md_to_srt(md)
        self.assertTrue(res2.is_valid)
        expected = (
            "1\n"
            "00:01:12,400 --> 00:01:15,850\n"
            "<i>Dialogue line one.</i>\n"
            "<b>Dialogue line two.</b>\n"
            "\n"
            "2\n"
            "00:01:16,000 --> 00:01:18,200\n"
            "Next cue with Unicode: café — naïve.\n"
        )
        self.assertEqual(rebuilt, expected)

    def test_annotate_and_frontmatter_ignored_on_reverse(self) -> None:
        srt = (
            "1\n"
            "00:00:01,000 --> 00:00:03,500\n"
            "Hello world.\n"
        )
        md, _ = srt_to_md(srt, annotate=True, frontmatter={"source": "film.mkv", "language": "en"})
        self.assertIn("---\nsource: film.mkv\nlanguage: en\n---", md)
        self.assertIn("### [00:00:01,000 --> 00:00:03,500] · #1", md)

        rebuilt, res = md_to_srt(md)
        self.assertTrue(res.is_valid)
        self.assertEqual(rebuilt, srt)

    def test_validation_errors_and_warnings_with_line_numbers(self) -> None:
        # Stray preamble (warning), internal blank line (warning), overlap (warning)
        md_warnings = (
            "Notes before subtitles\n"
            "\n"
            "### [00:00:01,000 --> 00:00:04,000]\n"
            "Line A\n"
            "\n"
            "Line B\n"
            "\n"
            "### [00:00:03,500 --> 00:00:06,000]\n"
            "Overlapping cue\n"
        )
        res = parse_md(md_warnings)
        self.assertTrue(res.is_valid)
        codes = {w.code for w in res.warnings}
        self.assertIn("PREAMBLE_IGNORED", codes)
        self.assertIn("INTERNAL_BLANK_LINE", codes)
        self.assertIn("OVERLAPPING_CUE", codes)
        self.assertEqual(res.preamble, "Notes before subtitles")
        self.assertEqual(res.cues[0].lines, ["Line A Line B"])

        # Malformed ### header -> error (Rule 3)
        md_bad_header = "### Not a valid timestamp header\nHello\n"
        res_bad = parse_md(md_bad_header)
        self.assertFalse(res_bad.is_valid)
        self.assertEqual(res_bad.errors[0].code, "MALFORMED_HEADER")
        self.assertEqual(res_bad.errors[0].line, 1)

        # end <= start -> error
        md_bad_range = "### [00:00:05,000 --> 00:00:05,000]\nZero duration\n"
        res_range = parse_md(md_bad_range)
        self.assertFalse(res_range.is_valid)
        self.assertEqual(res_range.errors[0].code, "INVALID_RANGE")

        # Non-monotonic start -> error without sort, valid with sort=True
        md_unsorted = (
            "### [00:00:10,000 --> 00:00:12,000]\nSecond\n\n"
            "### [00:00:02,000 --> 00:00:04,000]\nFirst\n"
        )
        self.assertFalse(parse_md(md_unsorted, sort=False).is_valid)
        sorted_res = parse_md(md_unsorted, sort=True)
        self.assertTrue(sorted_res.is_valid)
        self.assertEqual(sorted_res.cues[0].text, "First")

    def test_encoding_detection_utf8_bom_utf16_latin1(self) -> None:
        sample = "1\n00:00:01,000 --> 00:00:02,500\nCafé résumé\n"
        for payload, expected_enc in [
            (codecs.BOM_UTF8 + sample.encode("utf-8"), "utf-8-sig"),
            (sample.encode("utf-16"), "utf-16"),
            (sample.encode("utf-8"), "utf-8"),
            (sample.encode("latin-1"), "latin-1"),
        ]:
            text, enc = decode_subtitle_bytes(payload)
            self.assertEqual(enc, expected_enc)
            self.assertIn("Café résumé", text)

    def test_convert_file_blocks_write_on_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "bad.md"
            dst = Path(td) / "bad.srt"
            src.write_text("### [00:00:10,000 --> 00:00:05,000]\nBad range\n", encoding="utf-8")
            with self.assertRaises(ConversionError):
                convert_file(src, dst)
            self.assertFalse(dst.exists())

    def test_corpus_55_srts_lossless_roundtrip_ac5(self) -> None:
        """Acceptance Criterion #5: >= 50 diverse SRTs reproduce losslessly modulo index/EOL."""
        for idx in range(55):
            cues = []
            t = 500 + idx * 100
            for j in range(1, 7):
                start = t
                end = t + 1800 + (j * 250)
                t = end + 150
                lines = [f"Cue {j} of file {idx}: <i>Line one</i>"]
                if (idx + j) % 2 == 0:
                    lines.append(f"Second line with quotes \"ok\" & café #{j}")
                cues.append(Cue(start_ms=start, end_ms=end, lines=lines))

            # Vary CRLF vs LF and starting indices
            eol = "crlf" if idx % 3 == 0 else "lf"
            original_srt = format_srt(cues, line_ending=eol)
            normalized_original = format_srt(cues, line_ending="lf")

            md, r1 = srt_to_md(original_srt, annotate=(idx % 2 == 0))
            self.assertTrue(r1.is_valid)
            rebuilt_srt, r2 = md_to_srt(md, line_ending="lf")
            self.assertTrue(r2.is_valid)
            self.assertEqual(rebuilt_srt, normalized_original)


if __name__ == "__main__":
    unittest.main()
