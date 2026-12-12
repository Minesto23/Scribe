"""Integration tests for ffprobe, ffmpeg audio extraction, track selection, and SRT validation."""

from pathlib import Path
import subprocess
import tempfile
import threading
import unittest

from scribe.media.ffmpeg import (
    MediaCancelledError,
    MediaError,
    extract_audio_wav,
    probe_media,
    select_audio_track,
    validate_srt_with_ffmpeg,
)


def _gen_wav(path: Path, freq: int = 440, duration: float = 1.0) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency={freq}:duration={duration}",
            "-ar",
            "44100",
            "-ac",
            "2",
            str(path),
        ],
        check=True,
    )


def _gen_multitrack_mkv(path: Path) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=160x120:d=1.2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=1.2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=880:duration=1.2",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-map",
            "2:a:0",
            "-metadata:s:a:0",
            "language=eng",
            "-metadata:s:a:1",
            "language=spa",
            "-disposition:a:0",
            "default",
            "-disposition:a:1",
            "0",
            "-c:v",
            "mpeg4",
            "-c:a",
            "aac",
            str(path),
        ],
        check=True,
    )


class TestFFmpegMedia(unittest.TestCase):
    def test_probe_detects_real_format_regardless_of_extension(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "voice.wav"
            _gen_wav(wav, duration=1.5)
            # Rename with misleading extension; ffprobe must inspect container, not extension
            renamed = Path(td) / "mystery.dat"
            wav.rename(renamed)
            info = probe_media(renamed)
            self.assertTrue(info.has_audio)
            self.assertFalse(info.has_video)
            self.assertGreater(info.duration_seconds, 1.0)
            self.assertEqual(len(info.audio_streams), 1)

    def test_probe_corrupt_file_raises_media_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "corrupt.mp4"
            bad.write_bytes(b"not a media file at all")
            with self.assertRaises(MediaError):
                probe_media(bad)

    def test_multitrack_selection_and_16khz_mono_extraction(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mkv = Path(td) / "film with spaces.mkv"
            _gen_multitrack_mkv(mkv)
            info = probe_media(mkv)
            self.assertTrue(info.has_video)
            self.assertEqual(len(info.audio_streams), 2)

            sel_es = select_audio_track(info, prefer_language="spa")
            self.assertEqual(sel_es.audio_index, 1)

            sel_default = select_audio_track(info)
            self.assertEqual(sel_default.audio_index, 0)

            sel_explicit = select_audio_track(info, audio_track=1)
            self.assertEqual(sel_explicit.audio_index, 1)

            wav = extract_audio_wav(mkv, info=info, prefer_language="spa", temp_dir=Path(td))
            try:
                wav_info = probe_media(wav)
                self.assertEqual(wav_info.audio_streams[0].channels, 1)
                self.assertEqual(wav_info.audio_streams[0].sample_rate, 16000)
            finally:
                wav.unlink(missing_ok=True)

    def test_cancellation_cleans_up_temp_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "in.wav"
            _gen_wav(wav, duration=1.0)
            ev = threading.Event()
            ev.set()
            tmp_dir = Path(td) / "tmp"
            with self.assertRaises(MediaCancelledError):
                extract_audio_wav(wav, temp_dir=tmp_dir, cancel_event=ev)
            self.assertEqual(list(tmp_dir.glob("*.wav")), [])

    def test_validate_srt_with_ffmpeg(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            srt = Path(td) / "valid.srt"
            srt.write_text(
                "1\n00:00:01,000 --> 00:00:03,000\nHello world.\n\n"
                "2\n00:00:03,500 --> 00:00:05,500\nSecond line.\n",
                encoding="utf-8",
            )
            ok, err = validate_srt_with_ffmpeg(srt)
            self.assertTrue(ok, err)


if __name__ == "__main__":
    unittest.main()
