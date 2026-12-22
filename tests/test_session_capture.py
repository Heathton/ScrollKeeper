from __future__ import annotations

import asyncio
import tempfile
import types
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

from scrollkeeper.audio import FRAME_SAMPLES, SpeakerTrack
from scrollkeeper.models import SpeakerSegment, TimedText, TranscriptionResult
from scrollkeeper.storage import PROCESS_TRANSCRIBE, Storage
from scrollkeeper.wiki import CampaignWiki

from test_audio import VOICE
from test_llm_summary import fake_settings

DISCORD_IMPORT_ERROR: str | None = None
try:
    from scrollkeeper.session_manager import (
        MAX_PROCESSING_ATTEMPTS,
        QUIET_WARNING_SECONDS,
        UNREADABLE_WARNING_PACKETS,
        SessionAudioSink,
        SessionManager,
        is_dave_encrypted,
    )
    from test_session_wiki import SummaryLLM
except ModuleNotFoundError as exc:
    SessionManager = None
    SummaryLLM = object
    DISCORD_IMPORT_ERROR = str(exc)


class TranscribingLLM(SummaryLLM):
    """Fake STT: returns the scripted words for each track (keyed by user id), records uploads."""

    def __init__(self, words_by_user: dict[int, list[tuple[str, float, float]]]) -> None:
        super().__init__()
        self.words_by_user = words_by_user
        self.uploads: list[Path] = []
        self.fail = False

    async def transcribe_track(self, audio_path: Path) -> TranscriptionResult:
        self.uploads.append(audio_path)
        if self.fail:
            raise RuntimeError("speech-to-text service unavailable")
        user_id = int(audio_path.read_text())
        words = [TimedText(*word) for word in self.words_by_user.get(user_id, [])]
        return TranscriptionResult(text=" ".join(w.text for w in words), words=words)


def fake_decode(source: Path, destination: Path) -> None:
    """Stands in for ffmpeg: the 'decoded' file just names the speaker; rejects files marked broken."""
    if source.read_bytes().startswith(b"broken"):
        raise RuntimeError("ffmpeg could not decode")
    destination.write_text(source.stem)


# An Opus frame as DAVE encrypts it: ciphertext, 8-byte tag, 1-byte nonce, supplement size, 0xFAFA.
DAVE_FRAME = b"\x8a" * 40 + b"\x11" * 8 + b"\x05" + bytes([12]) + b"\xfa\xfa"


# What a client sends when its speaker stops: never encrypted, so it arrives even when no speech does.
SILENCE = b"\xf8\xff\xfe"


class FakeVoiceClient:
    def __init__(self, guild, connected: bool = True) -> None:
        self.guild = guild
        self.connected = connected
        self.sink = None
        self.disconnects: list[bool] = []

    def is_connected(self) -> bool:
        return self.connected

    def is_listening(self) -> bool:
        return self.sink is not None

    def listen(self, sink) -> None:
        self.sink = sink

    def stop_listening(self) -> None:
        self.sink = None

    async def disconnect(self, force: bool = False) -> None:
        await asyncio.sleep(0)
        self.disconnects.append(force)
        self.connected = False
        self.guild.voice_client = None


class FakeVoiceChannel:
    id = 2
    name = "Table"

    def __init__(self, guild) -> None:
        self.guild = guild
        self.members: list = []
        self.error: Exception | None = None

    async def connect(self, cls=None) -> FakeVoiceClient:
        await asyncio.sleep(0)
        if self.guild.voice_client is not None:
            raise RuntimeError("Already connected to a voice channel.")  # as discord.py does
        if self.error is not None:
            raise self.error
        self.guild.voice_client = FakeVoiceClient(self.guild)
        return self.guild.voice_client


def member(user_id: int, muted: bool = False, bot: bool = False):
    return types.SimpleNamespace(id=user_id, bot=bot, voice=types.SimpleNamespace(self_mute=muted, mute=False))


def write_track(path: Path, seconds: float = 1.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    track = SpeakerTrack(path.open("wb"), serial=1)
    for index in range(int(seconds * 50)):
        track.add(1, index * FRAME_SAMPLES, VOICE, index * 0.02)
    track.close()


@unittest.skipUnless(SessionManager is not None, f"discord dependency unavailable: {DISCORD_IMPORT_ERROR}")
class SessionCaptureTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.storage = Storage(root / "data")
        self.spool = root / "spool"
        self.llm = TranscribingLLM(
            {
                10: [("Who", 1.0, 1.2), ("goes", 1.3, 1.5), ("there?", 1.6, 2.0), ("Show", 9.0, 9.2), ("yourself.", 9.3, 9.8)],
                20: [("A", 3.0, 3.1), ("friend.", 3.2, 3.6)],
            }
        )
        self.wiki = CampaignWiki(self.storage, self.llm, fake_settings())
        self.manager = SessionManager(self.storage, self.llm, self.wiki, spool_dir=self.spool, audio_retention_days=7)
        self.notices: list[tuple[int, str]] = []
        self.completions: list[tuple] = []

        async def notice(channel_id: int, message: str) -> None:
            self.notices.append((channel_id, message))

        async def completion(guild_id, channel_id, artifacts, error) -> None:
            self.completions.append((guild_id, channel_id, artifacts, error))

        self.manager.set_notice_handler(notice)
        self.manager.set_completion_handler(completion)
        self.decode_patch = patch("scrollkeeper.session_manager.decode_for_transcription", side_effect=fake_decode)
        self.decode_patch.start()
        self.campaign_id = self.storage.active_campaign(1).id
        self.storage.register_character(self.campaign_id, 10, "Mira")
        self.storage.register_character(self.campaign_id, 20, "Varric")

    async def asyncTearDown(self) -> None:
        self.decode_patch.stop()
        self._tmp.cleanup()

    def recorded_session(self, status: str = "recording") -> tuple[int, datetime]:
        """A session with two spooled tracks, as the recorder leaves it; Varric joined 2 s late."""
        session_id = self.storage.create_session(1, 2, 3, "Test")
        started = datetime.fromisoformat(self.storage.get_session(session_id)["started_at"])
        for user_id, name, offset in ((10, "Mira", 0), (20, "Varric", 2)):
            path = self.spool / str(session_id) / f"{user_id}.ogg"
            write_track(path)
            self.storage.create_track(session_id, user_id, name.lower(), name, path, started + timedelta(seconds=offset))
        self.storage.set_session_status(session_id, status)
        return session_id, started

    async def drain_queue(self) -> None:
        while self.manager.processing_tasks:
            await asyncio.gather(*self.manager.processing_tasks.values())

    # --- live capture ------------------------------------------------------------------

    def make_sink(self) -> tuple[SessionAudioSink, list]:
        submitted: list = []
        recorder = types.SimpleNamespace(submit=lambda *args: submitted.append(args))
        session = self.manager._session_from_row(self.storage.get_session(self.storage.create_session(1, 2, 3, None)))
        session.recorder = recorder
        return SessionAudioSink(self.manager, session), submitted

    @staticmethod
    def voice(timestamp: int = 0, payload: bytes = VOICE, ssrc: int = 5):
        return types.SimpleNamespace(packet=types.SimpleNamespace(ssrc=ssrc, timestamp=timestamp), opus=payload)

    def test_sink_records_registered_users_only_and_looks_names_up_once(self) -> None:
        sink, submitted = self.make_sink()
        posted: list[str] = []
        self.manager.post_threadsafe = lambda _channel, message: posted.append(message)
        player = types.SimpleNamespace(id=10, display_name="mira#1", bot=False)
        guest = types.SimpleNamespace(id=30, display_name="guest", bot=False)
        music_bot = types.SimpleNamespace(id=40, display_name="DJ", bot=True)

        with patch.object(self.storage, "get_registered_character_name", wraps=self.storage.get_registered_character_name) as lookup:
            for timestamp in range(0, 5 * FRAME_SAMPLES, FRAME_SAMPLES):
                for user in (player, guest, music_bot):
                    sink.write(user, self.voice(timestamp))
            sink.write(player, self.voice(payload=b""))  # lost packet: nothing to write
            sink.write(None, self.voice())
        self.assertEqual(lookup.call_count, 2)  # player and guest, once each; bots are never looked up
        self.assertEqual([(args[0].character_name, args[2]) for args in submitted], [("Mira", t) for t in range(0, 5 * 960, 960)])
        self.assertEqual(len(posted), 1)
        self.assertIn("guest", posted[0])

        # The guest registers mid-session: recorded from their next packet on.
        self.storage.register_character(self.campaign_id, 30, "Brother Aldous")
        self.manager.active_sessions[1] = sink.session
        sink.session.sink = sink
        self.manager.forget_speaker(1, 30)
        sink.write(guest, self.voice())
        self.assertEqual(submitted[-1][0].character_name, "Brother Aldous")

    def test_dave_frames_are_recognised(self) -> None:
        self.assertTrue(is_dave_encrypted(DAVE_FRAME))
        self.assertFalse(is_dave_encrypted(VOICE))
        self.assertFalse(is_dave_encrypted(b"\xfc" * 20 + bytes([3]) + b"\xfa\xfa"))  # supplement too small
        self.assertFalse(is_dave_encrypted(b"\xfc" * 20 + bytes([200]) + b"\xfa\xfa"))  # bigger than the packet

    def test_sink_drops_still_encrypted_packets_and_warns_once(self) -> None:
        sink, submitted = self.make_sink()
        posted: list[str] = []
        self.manager.post_threadsafe = lambda _channel, message: posted.append(message)
        player = types.SimpleNamespace(id=10, display_name="mira#1", bot=False)
        with self.assertLogs("scrollkeeper.session_manager", "ERROR"):
            for index in range(UNREADABLE_WARNING_PACKETS * 3):
                sink.write(player, self.voice(index * FRAME_SAMPLES, payload=DAVE_FRAME))
        sink.write(player, self.voice(payload=VOICE))
        self.assertEqual([args[3] for args in submitted], [VOICE])
        self.assertEqual(len(posted), 1)
        self.assertIn("Recording is broken", posted[0])

    def test_sink_warns_when_voice_recv_cannot_decrypt(self) -> None:
        """voice_recv reports a packet it failed to decrypt with no user; silence frames still get through."""
        sink, submitted = self.make_sink()
        posted: list[str] = []
        self.manager.post_threadsafe = lambda _channel, message: posted.append(message)
        player = types.SimpleNamespace(id=10, display_name="mira#1", bot=False)
        sink.last_speech_at = 0.0
        with self.assertLogs("scrollkeeper.session_manager", "ERROR") as logs:
            for index in range(UNREADABLE_WARNING_PACKETS * 2):
                sink.write(None, self.voice(index * FRAME_SAMPLES, payload=DAVE_FRAME))
                if index % 50 == 0:
                    sink.write(player, self.voice(index * FRAME_SAMPLES, payload=SILENCE))
        self.assertEqual(len(logs.output), 1)
        self.assertEqual(len(posted), 1)
        self.assertIn("Recording is broken", posted[0])
        self.assertEqual({args[3] for args in submitted}, {SILENCE})
        self.assertEqual(sink.last_speech_at, 0.0, "silence frames are not recorded speech")

    def test_short_decrypt_gaps_do_not_warn(self) -> None:
        sink, submitted = self.make_sink()
        posted: list[str] = []
        self.manager.post_threadsafe = lambda _channel, message: posted.append(message)
        player = types.SimpleNamespace(id=10, display_name="mira#1", bot=False)
        for _ in range(5):  # keys change as people join and leave
            for _ in range(UNREADABLE_WARNING_PACKETS - 1):
                sink.write(None, self.voice(payload=DAVE_FRAME))
            sink.write(player, self.voice())
        self.assertEqual(posted, [])
        self.assertEqual(len(submitted), 5)

    def test_one_unreadable_speaker_warns_while_others_record(self) -> None:
        sink, _ = self.make_sink()
        posted: list[str] = []
        self.manager.post_threadsafe = lambda _channel, message: posted.append(message)
        player = types.SimpleNamespace(id=10, display_name="mira#1", bot=False)
        with self.assertLogs("scrollkeeper.session_manager", "ERROR"):
            for _ in range(UNREADABLE_WARNING_PACKETS):
                sink.write(None, self.voice(payload=DAVE_FRAME, ssrc=6))
                sink.write(player, self.voice(ssrc=5))
        self.assertEqual(len(posted), 1)

    def test_pinned_voice_recv_reports_a_failed_decrypt_with_no_user(self) -> None:
        """The library behaviour the warning relies on; if an upgrade changes it, revisit the sink."""
        from discord.ext.voice_recv.opus import PacketDecoder
        from discord.ext.voice_recv.rtp import OPUS_SILENCE

        def fail(*_args):
            raise ValueError("no valid cryptor")

        dave = types.SimpleNamespace(ready=True, decrypt=fail, set_passthrough_mode=lambda *_args: None)
        player = types.SimpleNamespace(id=10)
        client = types.SimpleNamespace(
            _connection=types.SimpleNamespace(dave_session=dave),
            guild=types.SimpleNamespace(get_member=lambda _id: player),
            _get_id_from_ssrc=lambda _ssrc: 10,
        )
        sink, _ = self.make_sink()
        sink._voice_client = client
        decoder = PacketDecoder(types.SimpleNamespace(sink=sink), 5)
        for payload, user in ((DAVE_FRAME, None), (OPUS_SILENCE, player)):
            packet = types.SimpleNamespace(
                ssrc=5, sequence=1, timestamp=0, decrypted_data=payload, is_silence=lambda payload=payload: payload == OPUS_SILENCE
            )
            data = decoder._process_packet(packet)
            self.assertIs(data.source, user)
            self.assertEqual(data.opus, payload)
        self.assertEqual(SILENCE, OPUS_SILENCE)

    def make_guild(self) -> tuple[types.SimpleNamespace, FakeVoiceChannel]:
        guild = types.SimpleNamespace(id=1, voice_client=None)
        channel = FakeVoiceChannel(guild)
        guild.get_channel = lambda _id: channel
        return guild, channel

    async def test_start_session_replaces_any_existing_voice_connection(self) -> None:
        for connected in (True, False):  # reused after a recap, and half dead after a gateway drop
            with self.subTest(connected=connected):
                guild, channel = self.make_guild()
                old = guild.voice_client = FakeVoiceClient(guild, connected)
                session = await self.manager.start_session(guild, channel, types.SimpleNamespace(id=3), None)
                self.assertEqual(old.disconnects, [True])
                self.assertIsNot(session.voice_client, old)
                self.assertIs(guild.voice_client, session.voice_client)
                self.assertIs(session.voice_client.sink, session.sink)
                self.assertTrue(self.manager.is_recording(1))
                await self.manager._stop_recording_session(session)
                self.manager.active_sessions.clear()

    async def test_a_second_start_while_connecting_is_refused(self) -> None:
        guild, channel = self.make_guild()
        first = asyncio.create_task(self.manager.start_session(guild, channel, types.SimpleNamespace(id=3), None))
        await asyncio.sleep(0)
        self.assertTrue(self.manager.is_recording(1))
        with self.assertRaisesRegex(RuntimeError, "already starting"):
            await self.manager.start_session(guild, channel, types.SimpleNamespace(id=3), None)
        session = await first
        self.assertEqual(session.voice_client.disconnects, [])
        await self.manager._stop_recording_session(session)

    async def test_a_failed_connection_is_reported_and_can_be_retried(self) -> None:
        guild, channel = self.make_guild()
        channel.error = asyncio.TimeoutError()
        with self.assertLogs("scrollkeeper.session_manager", "ERROR"):
            with self.assertRaisesRegex(RuntimeError, r"Could not start recording in \*\*Table\*\*: TimeoutError"):
                await self.manager.start_session(guild, channel, types.SimpleNamespace(id=3), None)
        self.assertFalse(self.manager.is_recording(1))
        channel.error = None
        session = await self.manager.start_session(guild, channel, types.SimpleNamespace(id=3), None)
        await self.manager._stop_recording_session(session)

    async def test_warns_once_when_no_speech_is_recorded(self) -> None:
        guild, channel = self.make_guild()
        sink, _ = self.make_sink()
        session = sink.session
        session.sink = sink
        sink.last_speech_at = 1000.0
        check = self.manager._warn_if_quiet

        channel.members = [member(99, bot=True), member(10, muted=True)]
        await check(guild, session, 1000.0 + QUIET_WARNING_SECONDS * 3)
        self.assertEqual(self.notices, [], "nobody unmuted to record")

        start = 1000.0 + QUIET_WARNING_SECONDS * 3
        channel.members.append(member(20))
        await check(guild, session, start + QUIET_WARNING_SECONDS - 1)
        self.assertEqual(self.notices, [])
        for later in (0, 5, QUIET_WARNING_SECONDS * 2):
            await check(guild, session, start + QUIET_WARNING_SECONDS + later)
        self.assertEqual(len(self.notices), 1)
        self.assertEqual(self.notices[0][0], session.text_channel_id)
        self.assertIn("No voice recorded for 5 minutes", self.notices[0][1])

        # Speech arrives, then stops again: that is a new silence.
        sink.last_speech_at = start + QUIET_WARNING_SECONDS * 4
        await check(guild, session, sink.last_speech_at + 1)
        await check(guild, session, sink.last_speech_at + QUIET_WARNING_SECONDS)
        self.assertEqual(len(self.notices), 2)

    async def test_unregistered_players_do_not_trigger_the_quiet_warning(self) -> None:
        guild, channel = self.make_guild()
        sink, _ = self.make_sink()
        sink.session.sink = sink
        sink.last_speech_at = 1000.0
        channel.members = [member(30)]
        await self.manager._warn_if_quiet(guild, sink.session, 1000.0 + QUIET_WARNING_SECONDS * 2)
        self.assertEqual(self.notices, [])

    # --- processing ---------------------------------------------------------------------

    async def test_end_to_end_tracks_are_archived_transcribed_and_merged_by_time(self) -> None:
        session_id, _ = self.recorded_session(status="processing")
        self.storage.queue_session(session_id, PROCESS_TRANSCRIBE)
        self.manager._ensure_worker(1)
        await self.drain_queue()

        archive = self.storage.sessions_dir / str(session_id) / "audio"
        self.assertEqual(sorted(p.name for p in archive.iterdir()), ["10.ogg", "20.ogg"])
        self.assertFalse((self.spool / str(session_id)).exists())
        self.assertEqual([Path(t["path"]).parent for t in self.storage.get_session_tracks(session_id)], [archive, archive])
        self.assertTrue(all(not upload.exists() for upload in self.llm.uploads), "scratch files are deleted")

        transcript = (self.storage.sessions_dir / str(session_id) / "transcript.md").read_text()
        self.assertEqual(
            transcript,
            "# Transcript\n\nMira: Who goes there?\n\nVarric: A friend.\n\nMira: Show yourself.\n",
        )
        self.assertIn("[00:00:05] Varric: A friend.", self.llm.extract_calls[0][1])  # 2 s late + 3 s into the track
        self.assertEqual(self.storage.get_session(session_id)["status"], "completed")
        self.assertIsNone(self.completions[0][3])
        self.assertIn("Transcribing 2 speaker track(s)", self.notices[0][1])

    async def test_undecodable_track_is_skipped_but_stt_failure_fails_the_session(self) -> None:
        session_id, _ = self.recorded_session(status="processing")
        (self.spool / str(session_id) / "20.ogg").write_bytes(b"broken")
        self.storage.queue_session(session_id)
        self.manager._ensure_worker(1)
        await self.drain_queue()
        self.assertEqual(self.storage.get_session(session_id)["status"], "completed")
        self.assertTrue(any("Could not decode the audio of: Varric" in message for _, message in self.notices))

        self.llm.fail = True
        await self.manager.reprocess_session(1, session_id)
        await self.drain_queue()
        self.assertEqual(self.storage.get_session(session_id)["status"], "failed")
        self.assertIn("unavailable", self.completions[-1][3])

    async def test_long_recording_with_almost_no_words_fails_before_the_summary(self) -> None:
        session_id = self.storage.create_session(1, 2, 3, "Test")
        started = datetime.fromisoformat(self.storage.get_session(session_id)["started_at"])
        for user_id, name in ((10, "Mira"), (20, "Varric")):
            path = self.spool / str(session_id) / f"{user_id}.ogg"
            write_track(path, seconds=330)  # 11 minutes of track audio in total
            self.storage.create_track(session_id, user_id, name.lower(), name, path, started)
        self.llm.words_by_user = {10: [("Yeah.", 1.0, 1.2)]}
        self.storage.queue_session(session_id, PROCESS_TRANSCRIBE)
        self.manager._ensure_worker(1)
        await self.drain_queue()
        self.assertEqual(self.storage.get_session(session_id)["status"], "failed")
        self.assertIn("only 1 word(s) in 00:11:00", self.completions[0][3])
        self.assertFalse(hasattr(self.llm, "summary_input"))
        self.assertEqual(self.llm.extract_calls, [])

        # The operator can still summarize it on purpose.
        await self.manager.reprocess_llm_only(1, session_id)
        await self.drain_queue()
        self.assertEqual(self.storage.get_session(session_id)["status"], "completed")

    async def test_short_recording_with_no_words_fails_before_the_summary(self) -> None:
        session_id, _ = self.recorded_session(status="processing")
        self.llm.words_by_user = {}
        self.storage.queue_session(session_id)
        self.manager._ensure_worker(1)
        await self.drain_queue()
        self.assertEqual(self.storage.get_session(session_id)["status"], "failed")
        self.assertIn("only 0 word(s)", self.completions[0][3])
        self.assertFalse(hasattr(self.llm, "summary_input"))
        self.assertEqual(self.llm.extract_calls, [])

    async def test_no_tracks_explains_the_opt_in(self) -> None:
        session_id = self.storage.create_session(1, 2, 3, None)
        self.storage.queue_session(session_id)
        self.manager._ensure_worker(1)
        await self.drain_queue()
        self.assertIn("register-character", self.completions[0][3])

    # --- restart recovery ---------------------------------------------------------------

    async def test_startup_recovers_interrupted_recording_and_processing(self) -> None:
        recording_id, _ = self.recorded_session(status="recording")
        processing_id, _ = self.recorded_session(status="processing")
        self.storage.queue_session(processing_id)
        self.storage.begin_processing_attempt(processing_id)  # it was mid-way when the bot died

        await self.manager.start()
        await self.drain_queue()

        for session_id in (recording_id, processing_id):
            self.assertEqual(self.storage.get_session(session_id)["status"], "completed")
        self.assertIsNotNone(self.storage.get_session(recording_id)["interrupted_at"])
        messages = [message for _, message in self.notices]
        self.assertTrue(any(f"#{recording_id}** was still recording" in message for message in messages))
        self.assertTrue(any(f"Resuming processing of session **#{processing_id}" in message for message in messages))
        transcript = (self.storage.sessions_dir / str(recording_id) / "transcript.md").read_text()
        self.assertIn("interrupted by a bot restart", transcript)
        await self.manager.start()  # a second on_ready does nothing
        self.assertEqual(len(self.completions), 2)

    async def test_session_that_keeps_crashing_the_bot_is_given_up(self) -> None:
        session_id, _ = self.recorded_session(status="processing")
        self.storage.queue_session(session_id)
        for _ in range(MAX_PROCESSING_ATTEMPTS):
            self.storage.begin_processing_attempt(session_id)
        await self.manager.start()
        await self.drain_queue()
        self.assertEqual(self.storage.get_session(session_id)["status"], "failed")
        self.assertIn("giving up", self.completions[0][3])
        self.assertEqual(self.llm.uploads, [])

    # --- old recordings and retention ----------------------------------------------------

    async def test_legacy_clip_session_is_converted_and_reprocessed(self) -> None:
        session_id = self.storage.create_session(1, 2, 3, "Old")
        started = datetime.fromisoformat(self.storage.get_session(session_id)["started_at"])
        audio_dir = self.storage.sessions_dir / str(session_id) / "audio"
        audio_dir.mkdir(parents=True)
        import struct

        for user_id, name, offset in ((10, "Mira", 1), (20, "Varric", 3)):
            clip = audio_dir / f"{offset}_{user_id}_{name}.skopus"
            clip.write_bytes(b"".join(struct.pack("<HIH", i, i * 960, len(VOICE)) + VOICE for i in range(10)))
            at = started + timedelta(seconds=offset)
            self.storage.add_transcript_segment(session_id, SpeakerSegment(user_id, name.lower(), name, at, at, clip, "old text"))
        self.storage.set_session_status(session_id, "completed")

        await self.manager.reprocess_session(1, session_id)
        await self.drain_queue()

        tracks = self.storage.get_session_tracks(session_id)
        self.assertEqual([(t["user_id"], Path(t["path"]).name) for t in tracks], [(10, "10.ogg"), (20, "20.ogg")])
        self.assertEqual(tracks[1]["started_at"], (started + timedelta(seconds=3)).isoformat())
        transcript = (self.storage.sessions_dir / str(session_id) / "transcript.md").read_text()
        self.assertNotIn("old text", transcript)
        self.assertIn("Varric: A friend.", transcript)

    async def test_audio_is_deleted_after_the_retention_period(self) -> None:
        session_id, _ = self.recorded_session(status="processing")
        self.storage.queue_session(session_id)
        self.manager._ensure_worker(1)
        await self.drain_queue()
        audio_dir = self.storage.sessions_dir / str(session_id) / "audio"
        self.assertTrue(audio_dir.exists())

        self.assertEqual(self.manager.delete_expired_audio(now=datetime.utcnow() + timedelta(days=6)), [])
        self.assertEqual(self.manager.delete_expired_audio(now=datetime.utcnow() + timedelta(days=8)), [session_id])
        self.assertFalse(audio_dir.exists())
        self.assertTrue((self.storage.sessions_dir / str(session_id) / "transcript.md").exists())
        with self.assertRaisesRegex(RuntimeError, "deleted"):
            await self.manager.reprocess_session(1, session_id)


if __name__ == "__main__":
    unittest.main()
