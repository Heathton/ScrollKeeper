"""The pinned voice_recv, with our patches, against the behaviour the recording relies on."""
from __future__ import annotations

import struct
import time
import types
import unittest
from unittest.mock import patch

DISCORD_IMPORT_ERROR: str | None = None
try:
    from discord.ext import voice_recv
    from discord.ext.voice_recv import reader as reader_module
    from discord.ext.voice_recv.router import PacketRouter

    from scrollkeeper import voice_compat
    from scrollkeeper.session_manager import UNREADABLE_PACKETS, SessionAudioSink
except ModuleNotFoundError as exc:
    voice_recv = None
    DISCORD_IMPORT_ERROR = str(exc)

SPEAKER = 10
SPEAKER_SSRC = 5
CAMERA_SSRC = 77


class FakeDave:
    ready = True

    def __init__(self) -> None:
        self.broken = True

    def set_passthrough_mode(self, *_args) -> None:
        pass

    def decrypt(self, _user_id, _media_type, data: bytes) -> bytes:
        if self.broken:
            raise ValueError("no valid cryptor")
        return data


def rtp(ssrc: int, sequence: int, payload: bytes) -> bytes:
    return struct.pack(">BBHII", 0x80, 0x78, sequence, sequence * 960, ssrc) + payload


@unittest.skipUnless(voice_recv is not None, f"discord dependency unavailable: {DISCORD_IMPORT_ERROR}")
class VoiceLibraryTests(unittest.TestCase):
    def setUp(self) -> None:
        # Fresh, whatever other tests did: apply the patches to the real classes, and undo them after.
        for owner, name in ((PacketRouter, "_do_run"), (voice_recv.VoiceRecvClient, "_remove_ssrc")):
            original = getattr(owner, name)
            self.addCleanup(setattr, owner, name, original)
        with patch.object(voice_compat, "_PATCH_APPLIED", False):
            voice_compat.apply_voice_recv_compatibility_patch()

    def make_client(self) -> voice_recv.VoiceRecvClient:
        """A real client whose connection is faked, below the parts under test."""
        member = types.SimpleNamespace(id=SPEAKER, display_name="mira#1", bot=False)
        client = voice_recv.VoiceRecvClient.__new__(voice_recv.VoiceRecvClient)
        client._reader = voice_recv.voice_client.MISSING
        client._ssrc_to_id = {}
        client._id_to_ssrc = {}
        client._event_listeners = {}
        client._player = None
        client.channel = types.SimpleNamespace(
            guild=types.SimpleNamespace(id=1, get_member=lambda user_id: member if user_id == SPEAKER else None)
        )
        client.client = types.SimpleNamespace(get_user=lambda _id: None)
        client._connection = types.SimpleNamespace(
            dave_session=FakeDave(),
            mode="aead_xchacha20_poly1305_rtpsize",
            secret_key=[0] * 32,
            is_connected=lambda: True,
            add_socket_listener=lambda _callback: None,
            remove_socket_listener=lambda _callback: None,
        )
        return client

    def test_undecryptable_speech_reaches_the_sink(self) -> None:
        client = self.make_client()
        client._add_ssrc(SPEAKER, SPEAKER_SSRC)
        submitted: list = []
        storage = types.SimpleNamespace(get_registered_character_name=lambda *_args: "Mira")
        session = types.SimpleNamespace(
            session_id=1, campaign_id=1, text_channel_id=3, recorder=types.SimpleNamespace(submit=lambda *a: submitted.append(a))
        )
        sink = SessionAudioSink(types.SimpleNamespace(storage=storage), session)
        with patch.object(reader_module, "UDPKeepAlive"):
            client.listen(sink)
        self.addCleanup(client.stop_listening)
        reader = client._reader
        reader.decryptor.decrypt_rtp = lambda packet: bytes(packet.data)

        def wait_for(condition) -> bool:
            deadline = time.monotonic() + 5
            while not (result := condition()) and time.monotonic() < deadline:
                time.sleep(0.0005)
            return bool(result)

        def feed(ssrc: int, first: int, count: int) -> None:
            for sequence in range(first, first + count):
                reader.callback(rtp(ssrc, sequence, b"\x8a" * 60))
                # The library buffers ten packets and drops the rest of a burst.
                wait_for(lambda: len(reader.packet_router.decoders[ssrc]._buffer) <= 1)

        with self.assertLogs("discord.ext.voice_recv.reader", "INFO"):  # it reports the unknown SSRC
            feed(CAMERA_SSRC, 1, UNREADABLE_PACKETS * 2)
        feed(SPEAKER_SSRC, 1, UNREADABLE_PACKETS + 20)
        reasons: list[str] = []
        self.assertTrue(wait_for(lambda: reasons.append(sink.take_unreadable()) or reasons[-1]), "never reported")
        self.assertIn(f"ssrc {SPEAKER_SSRC} ", reasons[-1])
        self.assertEqual(submitted, [])

        client._connection.dave_session.broken = False
        feed(SPEAKER_SSRC, UNREADABLE_PACKETS + 21, 20)
        self.assertTrue(wait_for(lambda: submitted), "decrypted speech is recorded")
        self.assertEqual(submitted[-1][0].character_name, "Mira")

    def test_someone_leaving_while_not_recording_does_not_raise(self) -> None:
        client = self.make_client()
        client._add_ssrc(SPEAKER, SPEAKER_SSRC)
        client._remove_ssrc(user_id=SPEAKER)
        client._remove_ssrc(user_id=SPEAKER)  # and someone it never heard
        self.assertEqual((client._id_to_ssrc, client._ssrc_to_id), ({}, {}))

    def test_someone_leaving_while_recording_is_left_to_the_library(self) -> None:
        client = self.make_client()
        client._add_ssrc(SPEAKER, SPEAKER_SSRC)
        dropped: list[int] = []
        client._reader = types.SimpleNamespace(speaking_timer=types.SimpleNamespace(drop_ssrc=dropped.append))
        client._remove_ssrc(user_id=SPEAKER)
        self.assertEqual(dropped, [SPEAKER_SSRC])
        self.assertEqual(client._ssrc_to_id, {})


if __name__ == "__main__":
    unittest.main()
