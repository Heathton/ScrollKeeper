from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scrollkeeper.tts import MAX_REQUEST_CHARS, Narrator, encode_command, split_paragraphs

from test_llm_summary import fake_settings


def _ffmpeg_has_libopus() -> bool:
    if not shutil.which("ffmpeg"):
        return False
    encoders = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    return "libopus" in encoders


class FakeResponse:
    def __init__(self, content: bytes = b"RIFFfake", status_code: int = 200, text: str = "") -> None:
        self.content = content
        self.status_code = status_code
        self.text = text


class SplitParagraphTests(unittest.TestCase):
    def test_one_piece_per_paragraph(self) -> None:
        text = "When we last left our heroes,\nthey slept.\n\n\nThe gate fell.\n\n  \n"
        self.assertEqual(split_paragraphs(text), ["When we last left our heroes, they slept.", "The gate fell."])

    def test_long_paragraph_is_cut_at_sentence_ends(self) -> None:
        sentence = "The lich waited below the ward for a very long time. "
        paragraph = sentence * 100
        pieces = split_paragraphs(paragraph, max_chars=500)
        self.assertGreater(len(pieces), 1)
        self.assertTrue(all(len(piece) <= 500 for piece in pieces))
        self.assertTrue(all(piece.endswith(".") for piece in pieces))
        self.assertEqual(" ".join(pieces), " ".join(paragraph.split()))

    def test_a_sentence_longer_than_the_limit_is_cut_at_a_space(self) -> None:
        pieces = split_paragraphs("word " * 1000, max_chars=MAX_REQUEST_CHARS)
        self.assertTrue(all(len(piece) <= MAX_REQUEST_CHARS for piece in pieces))
        self.assertEqual(sum(piece.count("word") for piece in pieces), 1000)


class EncodeCommandTests(unittest.TestCase):
    def test_joins_parts_with_pauses_into_mono_opus(self) -> None:
        command = encode_command([Path("a.wav"), Path("b.wav")], Path("out.ogg"))
        self.assertEqual(command[0], "ffmpeg")
        graph = command[command.index("-filter_complex") + 1]
        self.assertIn("[0:a]aresample=48000", graph)
        self.assertIn("apad=pad_dur=", graph.split(";")[0])
        self.assertNotIn("apad", graph.split(";")[1], "no pause after the last paragraph")
        self.assertIn("concat=n=2:v=0:a=1", graph)
        self.assertEqual(command[command.index("-c:a") + 1], "libopus")
        self.assertEqual(command[command.index("-ac") + 1], "1")
        self.assertEqual(command[-1], "out.ogg")


class NarratorTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_disabled_without_a_base_url(self) -> None:
        self.assertFalse(Narrator(fake_settings()).enabled)
        self.assertTrue(Narrator(fake_settings(tts_base_url="http://tts/v1")).enabled)

    def test_one_request_per_paragraph_with_the_voice(self) -> None:
        narrator = Narrator(fake_settings(tts_base_url="http://tts/v1", tts_voice="bard", tts_timeout_seconds=123))
        calls = []

        def fake_post(url, json, timeout):
            calls.append((url, json, timeout))
            return FakeResponse()

        def fake_run(command, capture_output, text):
            Path(command[-1]).write_bytes(b"OggS")
            return subprocess.CompletedProcess(command, 0, "", "")

        destination = self.dir / "session" / "recap.ogg"
        with patch("scrollkeeper.tts.requests.post", fake_post), patch("scrollkeeper.tts.subprocess.run", fake_run):
            narrator.render("First paragraph.\n\nSecond paragraph.", destination)

        self.assertEqual([body["input"] for _url, body, _t in calls], ["First paragraph.", "Second paragraph."])
        self.assertEqual({url for url, _b, _t in calls}, {"http://tts/v1/audio/speech"})
        self.assertEqual(calls[0][1]["voice"], "bard")
        self.assertNotIn("model", calls[0][1], "no model unless SCROLLKEEPER_TTS_MODEL is set")
        self.assertEqual(calls[0][2][1], 123)
        self.assertEqual(destination.read_bytes(), b"OggS")
        self.assertEqual(list(destination.parent.iterdir()), [destination], "scratch files are cleaned up")

    def test_http_error_raises_and_keeps_no_partial_file(self) -> None:
        narrator = Narrator(fake_settings(tts_base_url="http://tts/v1"))
        destination = self.dir / "recap.ogg"
        with patch("scrollkeeper.tts.requests.post", lambda *a, **k: FakeResponse(status_code=503, text="loading")):
            with self.assertRaisesRegex(RuntimeError, "HTTP 503: loading"):
                narrator.render("Words.", destination)
        self.assertFalse(destination.exists())

    @unittest.skipUnless(_ffmpeg_has_libopus(), "ffmpeg with libopus not installed")
    def test_real_ffmpeg_writes_a_small_ogg_opus_file(self) -> None:
        # Two paragraphs of 30 s each, at different sample rates (servers differ).
        parts = []
        for index, rate in enumerate((44100, 24000)):
            wav = self.dir / f"tone-{index}.wav"
            subprocess.run(
                ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"sine=frequency=440:duration=30:sample_rate={rate}", str(wav)],
                check=True,
            )
            parts.append(wav.read_bytes())
        narrator = Narrator(fake_settings(tts_base_url="http://tts/v1"))
        destination = self.dir / "out" / "recap.ogg"
        with patch.object(Narrator, "_speech", side_effect=parts):
            narrator.render("One.\n\nTwo.", destination)

        data = destination.read_bytes()
        self.assertTrue(data.startswith(b"OggS"))
        self.assertIn(b"OpusHead", data[:200])
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(destination)],
            capture_output=True, text=True, check=True,
        )
        self.assertAlmostEqual(float(probe.stdout), 60.6, delta=0.5)
        # 64 kbit/s VBR: about 8 KB a second (a pure tone runs a little over), so a 3.5-minute
        # recap is about 2-3 MB, far under Discord's 10 MB.
        self.assertLess(len(data) / 60.6, 12_000)


if __name__ == "__main__":
    unittest.main()
