"""Narrated recap (#49): the read-aloud recap rendered through an OpenAI-compatible TTS endpoint.

Each paragraph is one `POST /audio/speech` request (a long recap in one request is slow to fail
and some servers cap the input length). The paragraphs are joined with a short pause and
encoded as mono Ogg Opus with ffmpeg: a few MB for a recap of a few minutes, where WAV would be
over Discord's default attachment limit.
"""
from __future__ import annotations

import logging
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import requests

from .config import Settings


log = logging.getLogger(__name__)

RECAP_AUDIO_FILENAME = "recap.ogg"
CONNECT_TIMEOUT_SECONDS = 60
# Requests are cut at sentence ends to stay under this (OpenAI's own limit is 4096).
MAX_REQUEST_CHARS = 2000
PARAGRAPH_PAUSE_SECONDS = 0.6
OPUS_BITRATE = "64k"
_SENTENCE_END = re.compile(r"(?<=[.!?…])[\"'”’)]*\s+")


@dataclass(slots=True)
class NarrationResult:
    """The rendered file, or why there is none (`error` is "" when TTS is simply not configured)."""

    path: Path | None = None
    error: str = ""


def split_paragraphs(text: str, max_chars: int = MAX_REQUEST_CHARS) -> list[str]:
    """Speech text in request-sized pieces: one per paragraph, a long paragraph cut at sentence ends."""
    pieces: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = " ".join(paragraph.split())
        if not paragraph:
            continue
        current = ""
        for sentence in _SENTENCE_END.split(paragraph) if len(paragraph) > max_chars else [paragraph]:
            while len(sentence) > max_chars:  # one enormous sentence: cut at a space
                cut = sentence.rfind(" ", 0, max_chars)
                cut = cut if cut > 0 else max_chars
                if current:
                    pieces.append(current)
                    current = ""
                pieces.append(sentence[:cut].strip())
                sentence = sentence[cut:].strip()
            if current and len(current) + 1 + len(sentence) > max_chars:
                pieces.append(current)
                current = sentence
            else:
                current = f"{current} {sentence}".strip()
        if current:
            pieces.append(current)
    return pieces


def encode_command(parts: list[Path], destination: Path) -> list[str]:
    """ffmpeg: join the parts (each resampled to 48 kHz mono, a pause after all but the last) into Ogg Opus."""
    command = ["ffmpeg", "-nostdin", "-hide_banner", "-v", "error", "-y"]
    for part in parts:
        command += ["-i", str(part)]
    chains = []
    for index in range(len(parts)):
        chain = f"[{index}:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=mono"
        if index < len(parts) - 1:
            chain += f",apad=pad_dur={PARAGRAPH_PAUSE_SECONDS}"
        chains.append(f"{chain}[a{index}]")
    joined = "".join(f"[a{index}]" for index in range(len(parts)))
    chains.append(f"{joined}concat=n={len(parts)}:v=0:a=1[out]")
    command += [
        "-filter_complex", ";".join(chains),
        "-map", "[out]",
        "-c:a", "libopus", "-b:a", OPUS_BITRATE, "-ac", "1", "-ar", "48000",
        str(destination),
    ]
    return command


class Narrator:
    """Renders speech text to Ogg Opus. Blocking; call `render` from a worker thread."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    @property
    def enabled(self) -> bool:
        return bool(self.settings.tts_base_url)

    def render(self, text: str, destination: Path) -> Path:
        pieces = split_paragraphs(text)
        if not pieces:
            raise RuntimeError("the recap has no text to narrate")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="scrollkeeper-tts-", dir=destination.parent) as scratch:
            parts = []
            for index, piece in enumerate(pieces, start=1):
                part = Path(scratch) / f"part-{index}.wav"
                part.write_bytes(self._speech(piece))
                log.info("TTS rendered paragraph %s/%s (%s chars)", index, len(pieces), len(piece))
                parts.append(part)
            partial = Path(scratch) / RECAP_AUDIO_FILENAME
            result = subprocess.run(encode_command(parts, partial), capture_output=True, text=True)
            if result.returncode != 0:
                raise RuntimeError(f"ffmpeg could not encode the recap: {result.stderr.strip()[-500:]}")
            # Replace the old file only once the new one is complete.
            partial.replace(destination)
        return destination

    def _speech(self, text: str) -> bytes:
        body = {"input": text, "voice": self.settings.tts_voice, "response_format": "wav"}
        if self.settings.tts_model:
            body["model"] = self.settings.tts_model
        response = requests.post(
            f"{self.settings.tts_base_url}/audio/speech",
            json=body,
            timeout=(CONNECT_TIMEOUT_SECONDS, self.settings.tts_timeout_seconds),
        )
        if response.status_code >= 400:
            raise RuntimeError(f"TTS returned HTTP {response.status_code}: {response.text[:300]}")
        if not response.content:
            raise RuntimeError("TTS returned no audio")
        return response.content
