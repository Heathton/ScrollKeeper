from __future__ import annotations

import asyncio
import json
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from scrollkeeper.config import Settings
from scrollkeeper.models import Entity, SessionArtifacts, WikiChangeReport

DISCORD_IMPORT_ERROR: str | None = None
try:
    import discord

    from scrollkeeper.bot import build_bot, session_complete_post
except ModuleNotFoundError as exc:
    build_bot = None
    DISCORD_IMPORT_ERROR = str(exc)


class FakeTextChannel:
    def __init__(self, reject_files: bool = False, guild: object | None = None) -> None:
        self.messages: list[str] = []
        self.files: list[tuple[str, str | bytes]] = []
        self.reject_files = reject_files
        self.guild = guild

    async def send(self, message: str, file=None, files=None) -> None:
        files = list(files or []) + ([file] if file is not None else [])
        if files:
            if self.reject_files:
                raise discord.Forbidden(types.SimpleNamespace(status=403, reason="Forbidden"), "Missing Permissions")
            for attached in files:
                data = attached.fp.read()
                self.files.append((attached.filename, data.decode("utf-8") if attached.filename.endswith(".md") else data))
        self.messages.append(message)


class FakeCtx:
    def __init__(self, guild: object | None) -> None:
        self.guild = guild
        self.replies: list[str] = []
        self.sent: list[str] = []

    async def reply(self, message: str) -> None:
        self.replies.append(message)

    async def send(self, message: str) -> None:
        self.sent.append(message)


class FakeStorage:
    def __init__(self, *_args, **_kwargs) -> None:
        pass

    def register_character(self, *_args, **_kwargs) -> None:
        return


class FakeLocalAIService:
    def __init__(self, _settings: Settings) -> None:
        pass


class FakeCampaignWiki:
    def __init__(self, *_args, **_kwargs) -> None:
        pass

    async def ensure_player_characters(self, _guild_id: int) -> list[int]:
        return []


class FakeSessionManager:
    last_instance: "FakeSessionManager | None" = None

    def __init__(self, storage: FakeStorage, _llm: FakeLocalAIService, _wiki: FakeCampaignWiki, **_kwargs) -> None:
        self.storage = storage
        self.completion_handler = None
        self.notice_handler = None
        self.end_session_calls: list[int] = []
        self.reprocess_calls: list[tuple[int, int | None]] = []
        self.reprocess_llm_calls: list[tuple[int, int | None]] = []
        self.answer_calls: list[tuple[int, str]] = []
        self.status_map: dict[int, str] = {}
        FakeSessionManager.last_instance = self

    async def start(self) -> None:
        return

    async def active_campaign(self, guild_id: int):
        if hasattr(self.storage, "active_campaign"):
            return self.storage.active_campaign(guild_id)
        return types.SimpleNamespace(id=guild_id, guild_id=guild_id, name="Default", is_active=True)

    def forget_speaker(self, guild_id: int, user_id: int) -> None:
        self.forgotten = (guild_id, user_id)

    def set_completion_handler(self, handler) -> None:
        self.completion_handler = handler

    def set_notice_handler(self, handler) -> None:
        self.notice_handler = handler

    async def end_session(self, guild) -> int:
        self.end_session_calls.append(guild.id)
        self.status_map[guild.id] = "Session #42 status: processing. Transcribing and generating notes."
        return 42

    async def answer_campaign_question(self, guild_id: int, question: str, on_wait=None, deep: bool = False) -> str:
        self.answer_calls.append((guild_id, question))
        self.deep_calls = getattr(self, "deep_calls", []) + [deep]
        return "Campaign answer from notes."

    async def reprocess_session(self, guild_id: int, session_id: int | None = None) -> int:
        self.reprocess_calls.append((guild_id, session_id))
        self.status_map[guild_id] = "Session #84 status: processing. Reprocessing saved audio and regenerating notes."
        return 84

    async def reprocess_llm_only(self, guild_id: int, session_id: int | None = None) -> int:
        self.reprocess_llm_calls.append((guild_id, session_id))
        self.status_map[guild_id] = (
            "Session #85 status: processing. Reprocessing summaries and notes from existing transcript text."
        )
        return 85

    def session_status(self, guild_id: int) -> str:
        return self.status_map.get(guild_id, "No active or recent session.")

    async def recap_session(self, guild_id: int, number: int | None = None):
        self.recap_calls = getattr(self, "recap_calls", []) + [(guild_id, number)]
        if number == 9:
            raise RuntimeError("Campaign **Default** has no session #9.")
        return number or 3, Path("/data/sessions/3/recap.ogg")

    def is_recording(self, guild_id: int) -> bool:
        return getattr(self, "recording", False)


def build_settings() -> Settings:
    return Settings(
        discord_bot_token="token",
        command_prefix="!",
        data_dir=Path("/tmp/scrollkeeper-tests"),
        bot_name="ScrollKeeper",
        stt_base_url="http://stt/v1",
        stt_model="whisper-1",
        stt_timeout_seconds=600,
        llm_base_url="http://llm/v1",
        llm_model="test-model",
        llm_api_key="",
        llm_timeout_seconds=900,
        wait_notice_seconds=20,
        health_port=0,
    )


@unittest.skipUnless(build_bot is not None, f"discord dependency unavailable: {DISCORD_IMPORT_ERROR}")
class BotIntegrationHarnessTests(unittest.IsolatedAsyncioTestCase):
    async def test_end_session_returns_immediately_and_posts_completion_later(self) -> None:
        with (
            patch("scrollkeeper.bot.Storage", FakeStorage),
            patch("scrollkeeper.bot.LocalAIService", FakeLocalAIService),
            patch("scrollkeeper.bot.SessionManager", FakeSessionManager),
            patch("scrollkeeper.bot.CampaignWiki", FakeCampaignWiki),
            patch("scrollkeeper.bot.discord.TextChannel", FakeTextChannel),
        ):
            bot = build_bot(build_settings())
            try:
                guild = types.SimpleNamespace(id=999)
                ctx = FakeCtx(guild=guild)
                end_command = bot.get_command("end-session")
                self.assertIsNotNone(end_command)

                await end_command.callback(ctx)

                self.assertEqual(
                    ctx.replies[0],
                    "Ending the session. Processing will continue in the background.",
                )
                self.assertIn("Session **#42** is now in processing.", ctx.sent[0])
                manager = FakeSessionManager.last_instance
                self.assertIsNotNone(manager)
                self.assertIsNotNone(manager.completion_handler)

                channel = FakeTextChannel()
                bot.get_channel = lambda _cid: channel
                bot.get_guild = lambda _gid: None
                artifacts = SessionArtifacts(
                    session_id=42,
                    transcript_markdown="# Transcript\n",
                    session_notes_markdown="Session notes body",
                    cinematic_summary_markdown="Cinematic body",
                    transcript_path=Path("/tmp/transcript.md"),
                    summary_path=Path("/tmp/summary.md"),
                )

                await manager.completion_handler(guild.id, 1234, artifacts, None)

                self.assertEqual(len(channel.messages), 1)
                self.assertIn("## Session 42", channel.messages[0])
                self.assertIn("Cinematic body", channel.messages[0])
                self.assertNotIn("Session notes body", channel.messages[0])
                filename, notes = channel.files[0]
                self.assertEqual(filename, "session-42-notes.md")
                self.assertIn("## Session Notes\n\nSession notes body", notes)
                self.assertIn("## Cinematic Summary\n\nCinematic body", notes)
            finally:
                await bot.close()

    async def test_completion_post_is_short_and_attaches_the_full_notes(self) -> None:
        with (
            patch("scrollkeeper.bot.Storage", FakeStorage),
            patch("scrollkeeper.bot.LocalAIService", FakeLocalAIService),
            patch("scrollkeeper.bot.SessionManager", FakeSessionManager),
            patch("scrollkeeper.bot.CampaignWiki", FakeCampaignWiki),
            patch("scrollkeeper.bot.discord.TextChannel", FakeTextChannel),
        ):
            bot = build_bot(build_settings())
            try:
                manager = FakeSessionManager.last_instance
                self.assertIsNotNone(manager)
                channel = FakeTextChannel()
                bot.get_channel = lambda _cid: channel
                bot.get_guild = lambda _gid: None
                ward = Entity(id=7, campaign_id=1, type="Location", canonical_name="Old Ward")
                artifacts = SessionArtifacts(
                    session_id=77,
                    transcript_markdown="# Transcript\n",
                    session_notes_markdown=("Session note line.\n" * 300).strip(),
                    cinematic_summary_markdown="The gate fell. The lich still waits below.",
                    transcript_path=Path("/tmp/transcript.md"),
                    summary_path=Path("/tmp/summary.md"),
                    wiki_report=WikiChangeReport(facts_added=19, updated_entities=[ward], page_failures=["Belamour"]),
                    session_number=130,
                    session_date="2026-10-19",
                )

                await manager.completion_handler(777, 4321, artifacts, None)

                self.assertEqual(len(channel.messages), 1)
                post = channel.messages[0]
                self.assertTrue(post.startswith("## Session 130 (2026-10-19)\n\nThe gate fell."))
                self.assertIn("Campaign wiki: 19 fact(s) · 1 page(s) updated · 1 failed: Belamour", post)
                self.assertNotIn("Session note line.", post)
                filename, notes = channel.files[0]
                self.assertEqual(filename, "session-130-notes.md")
                self.assertTrue(notes.startswith("# Session 130 (2026-10-19)\n"))
                self.assertEqual(notes.count("Session note line."), 300)
                self.assertIn("## Campaign wiki", notes)
                self.assertIn("**Updated:** #7 Old Ward", notes)
            finally:
                await bot.close()

    async def test_completion_post_without_attach_permission_says_where_the_notes_are(self) -> None:
        with (
            patch("scrollkeeper.bot.Storage", FakeStorage),
            patch("scrollkeeper.bot.LocalAIService", FakeLocalAIService),
            patch("scrollkeeper.bot.SessionManager", FakeSessionManager),
            patch("scrollkeeper.bot.CampaignWiki", FakeCampaignWiki),
            patch("scrollkeeper.bot.discord.TextChannel", FakeTextChannel),
        ):
            bot = build_bot(build_settings())
            try:
                manager = FakeSessionManager.last_instance
                channel = FakeTextChannel(reject_files=True)
                bot.get_channel = lambda _cid: channel
                bot.get_guild = lambda _gid: None
                artifacts = SessionArtifacts(
                    session_id=5,
                    transcript_markdown="",
                    session_notes_markdown="Notes",
                    cinematic_summary_markdown=("Cinematic line.\n" * 300).strip(),
                    transcript_path=Path("/tmp/transcript.md"),
                    summary_path=Path("/tmp/summary.md"),
                )

                await manager.completion_handler(1, 2, artifacts, None)

                self.assertGreater(len(channel.messages), 1)
                self.assertTrue(all(len(message) <= 1900 for message in channel.messages))
                self.assertIn("Could not attach `session-5-notes.md`", channel.messages[-1])
                self.assertEqual(channel.files, [])
            finally:
                await bot.close()

    async def test_campaign_question_works_while_processing(self) -> None:
        with (
            patch("scrollkeeper.bot.Storage", FakeStorage),
            patch("scrollkeeper.bot.LocalAIService", FakeLocalAIService),
            patch("scrollkeeper.bot.SessionManager", FakeSessionManager),
            patch("scrollkeeper.bot.CampaignWiki", FakeCampaignWiki),
            patch("scrollkeeper.bot.discord.TextChannel", FakeTextChannel),
        ):
            bot = build_bot(build_settings())
            try:
                guild = types.SimpleNamespace(id=101)
                ctx = FakeCtx(guild=guild)
                question_command = bot.get_command("campaign-question")
                self.assertIsNotNone(question_command)

                await question_command.callback(ctx, question="What happened in the crypt?")

                self.assertEqual(ctx.replies[0], "Searching campaign notes.")
                self.assertEqual(ctx.sent[0], "Campaign answer from notes.")
            finally:
                await bot.close()

    async def test_completion_handler_posts_failure_message(self) -> None:
        with (
            patch("scrollkeeper.bot.Storage", FakeStorage),
            patch("scrollkeeper.bot.LocalAIService", FakeLocalAIService),
            patch("scrollkeeper.bot.SessionManager", FakeSessionManager),
            patch("scrollkeeper.bot.CampaignWiki", FakeCampaignWiki),
            patch("scrollkeeper.bot.discord.TextChannel", FakeTextChannel),
        ):
            bot = build_bot(build_settings())
            try:
                manager = FakeSessionManager.last_instance
                self.assertIsNotNone(manager)
                self.assertIsNotNone(manager.completion_handler)

                channel = FakeTextChannel()
                bot.get_channel = lambda _cid: channel
                bot.get_guild = lambda _gid: None

                await manager.completion_handler(200, 12, None, "whisper timeout")

                self.assertEqual(len(channel.messages), 1)
                self.assertIn("Session processing failed: whisper timeout", channel.messages[0])
            finally:
                await bot.close()

    async def test_reprocess_session_uses_latest_by_default(self) -> None:
        with (
            patch("scrollkeeper.bot.Storage", FakeStorage),
            patch("scrollkeeper.bot.LocalAIService", FakeLocalAIService),
            patch("scrollkeeper.bot.SessionManager", FakeSessionManager),
            patch("scrollkeeper.bot.CampaignWiki", FakeCampaignWiki),
            patch("scrollkeeper.bot.discord.TextChannel", FakeTextChannel),
        ):
            bot = build_bot(build_settings())
            try:
                guild = types.SimpleNamespace(id=303)
                ctx = FakeCtx(guild=guild)
                reprocess_command = bot.get_command("reprocess-session")
                self.assertIsNotNone(reprocess_command)

                await reprocess_command.callback(ctx)

                self.assertEqual(ctx.replies[0], "Reprocessing saved session audio in the background.")
                self.assertIn("Session **#84** is now reprocessing from saved audio.", ctx.sent[0])
                manager = FakeSessionManager.last_instance
                self.assertIsNotNone(manager)
                self.assertEqual(manager.reprocess_calls, [(303, None)])
            finally:
                await bot.close()

    async def test_reprocess_llm_uses_latest_by_default(self) -> None:
        with (
            patch("scrollkeeper.bot.Storage", FakeStorage),
            patch("scrollkeeper.bot.LocalAIService", FakeLocalAIService),
            patch("scrollkeeper.bot.SessionManager", FakeSessionManager),
            patch("scrollkeeper.bot.CampaignWiki", FakeCampaignWiki),
            patch("scrollkeeper.bot.discord.TextChannel", FakeTextChannel),
        ):
            bot = build_bot(build_settings())
            try:
                guild = types.SimpleNamespace(id=404)
                ctx = FakeCtx(guild=guild)
                reprocess_command = bot.get_command("reprocess-llm")
                self.assertIsNotNone(reprocess_command)

                await reprocess_command.callback(ctx)

                self.assertEqual(ctx.replies[0], "Reprocessing summaries and notes from existing transcript text.")
                self.assertIn("Session **#85** is now reprocessing LLM outputs only (speech-to-text skipped).", ctx.sent[0])
                manager = FakeSessionManager.last_instance
                self.assertIsNotNone(manager)
                self.assertEqual(manager.reprocess_llm_calls, [(404, None)])
            finally:
                await bot.close()


class BrokenPageLLM:
    """LLM stand-in whose page rewrites fail (e.g. the inference host is down)."""

    def __init__(self, _settings: Settings) -> None:
        pass

    async def rewrite_page(self, *_args, **_kwargs) -> dict:
        raise RuntimeError("inference host unreachable")


class UnavailableEmbedder:
    """Embedder stand-in whose model can't be loaded (tests never download models)."""

    def __init__(self, spec, *_args, **_kwargs) -> None:
        self.spec = spec
        self.ready = False

    def load(self) -> None:
        raise RuntimeError("no model in tests")


@unittest.skipUnless(build_bot is not None, f"discord dependency unavailable: {DISCORD_IMPORT_ERROR}")
class WikiCommandTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        import tempfile

        from scrollkeeper.storage import Storage

        self._tmp = tempfile.TemporaryDirectory()
        settings = build_settings()
        settings.data_dir = Path(self._tmp.name)
        self.storage = Storage(settings.data_dir)
        self._patches = [
            patch("scrollkeeper.bot.LocalAIService", BrokenPageLLM),
            patch("scrollkeeper.bot.SessionManager", FakeSessionManager),
            patch("scrollkeeper.bot.LocalEmbedder", UnavailableEmbedder),
        ]
        for item in self._patches:
            item.start()
        self.bot = build_bot(settings)
        self.guild = types.SimpleNamespace(id=1)

    async def asyncTearDown(self) -> None:
        await self.bot.close()
        for item in self._patches:
            item.stop()
        self._tmp.cleanup()

    async def test_ambiguous_name_asks_for_an_id(self) -> None:
        self.storage.create_entity(1, "Character", "Varric")
        self.storage.create_entity(1, "Faction", "Varric")
        ctx = FakeCtx(guild=self.guild)
        await self.bot.get_command("entity").callback(ctx, ref="varric")
        self.assertIn("matches several entities", ctx.replies[0])

    async def test_pin_fact_is_saved_even_when_the_page_cannot_be_rewritten(self) -> None:
        entity_id = self.storage.create_entity(1, "Character", "Varric")
        ctx = FakeCtx(guild=self.guild)
        ctx.author = types.SimpleNamespace(id=55)
        await self.bot.get_command("pin-fact").callback(ctx, "Varric", text="Varric is a dwarf.")

        self.assertIn("The change was saved", ctx.replies[0])
        facts = self.storage.get_entity_facts(entity_id)
        self.assertEqual([(f.kind, f.text) for f in facts], [("pinned", "Varric is a dwarf.")])

    async def test_merge_entity_by_quoted_name(self) -> None:
        source = self.storage.create_entity(1, "Character", "Lord Varric")
        target = self.storage.create_entity(1, "Character", "Varric")
        ctx = FakeCtx(guild=self.guild)
        await self.bot.get_command("merge-entity").callback(ctx, "Lord Varric", f"#{target}")
        self.assertEqual(self.storage.get_entity(1, source).id, target)
        self.assertIn("Merged.", ctx.sent[-1])

    async def test_pronounce_sets_and_clears_a_respelling(self) -> None:
        entity_id = self.storage.create_entity(1, "Character", "Pippi", aliases=["Pip"])
        command = self.bot.get_command("pronounce").callback
        ctx = FakeCtx(guild=self.guild)
        await command(ctx, "Pip", respelling="pep-EE")
        self.assertEqual(self.storage.get_entity(1, entity_id).pronunciation, "pep-EE")
        self.assertIn("as **pep-EE**", ctx.replies[-1])

        await self.bot.get_command("entity").callback(ctx, ref="Pippi")
        self.assertIn("Pronounced: pep-EE", ctx.sent[-1])

        await command(ctx, f"#{entity_id}")
        self.assertEqual(self.storage.get_entity(1, entity_id).pronunciation, "")
        self.assertIn("Cleared the pronunciation", ctx.replies[-1])
        await command(ctx, "Pippi")
        self.assertIn("has no pronunciation set", ctx.replies[-1])

    async def test_pronounce_unknown_entity(self) -> None:
        ctx = FakeCtx(guild=self.guild)
        await self.bot.get_command("pronounce").callback(ctx, "Nobody", respelling="NO-bud-ee")
        self.assertIn("No entity matches **Nobody**", ctx.replies[0])

    async def test_reindex_needs_manage_server(self) -> None:
        ctx = FakeCtx(guild=self.guild)
        ctx.author = types.SimpleNamespace(id=55, guild_permissions=types.SimpleNamespace(manage_guild=False))
        await self.bot.get_command("reindex").callback(ctx)
        self.assertIn("Manage Server", ctx.replies[0])

    async def test_any_member_can_preview_a_journal_import(self) -> None:
        raw = json.dumps([{"type": "handout", "id": "n1", "name": "Varric", "folder": "NPC", "notes": "<p>Runs the docks.</p>"}])

        class Attachment:
            size = len(raw)

            async def read(self) -> bytes:
                return raw.encode()

        ctx = FakeCtx(guild=self.guild)
        ctx.author = types.SimpleNamespace(id=55, guild_permissions=types.SimpleNamespace(manage_guild=False))
        ctx.message = types.SimpleNamespace(attachments=[Attachment()])
        await self.bot.get_command("import-journal").callback(ctx, options="preview")
        self.assertIn("Journal import preview", ctx.sent[0])

    async def test_reindex_reports_documents_without_embedding(self) -> None:
        entity_id = self.storage.create_entity(1, "Character", "Varric")
        self.storage.add_fact(1, entity_id, "Runs the docks.", "observed")
        self.storage.save_page(entity_id, "Runs the docks. [F1]", [1])
        ctx = FakeCtx(guild=self.guild)
        ctx.author = types.SimpleNamespace(id=55, guild_permissions=types.SimpleNamespace(manage_guild=True))
        await self.bot.get_command("reindex").callback(ctx)
        self.assertIn("Indexed 1 document(s). 1 could not be embedded", ctx.sent[-1])

    async def test_deep_question_searches_transcripts(self) -> None:
        ctx = FakeCtx(guild=self.guild)
        await self.bot.get_command("deep-question").callback(ctx, question="Who said it?")
        manager = FakeSessionManager.last_instance
        self.assertEqual(manager.deep_calls[-1], True)
        self.assertEqual(ctx.sent[-1], "Campaign answer from notes.")


class FakeVoiceChannel:
    def __init__(self, channel_id: int, name: str) -> None:
        self.id = channel_id
        self.name = name
        self.connects = 0
        self.client: "FakeVoiceClient | None" = None

    async def connect(self, cls=None):
        self.connects += 1
        self.client = FakeVoiceClient(self)
        return self.client


class FakeVoiceClient:
    def __init__(self, channel: FakeVoiceChannel) -> None:
        self.channel = channel
        self.playing = None
        self.after = None
        self.moved_to = None
        self.disconnected = False

    def is_connected(self) -> bool:
        return not self.disconnected

    def is_playing(self) -> bool:
        return self.playing is not None

    def play(self, source, after=None) -> None:
        self.playing, self.after = source, after

    def stop(self) -> None:
        self.playing = None

    async def move_to(self, channel) -> None:
        self.moved_to = channel
        self.channel = channel

    async def disconnect(self, force: bool = False) -> None:
        self.disconnected = True


class FakeMember:
    def __init__(self, voice_channel: FakeVoiceChannel | None) -> None:
        self.voice = types.SimpleNamespace(channel=voice_channel) if voice_channel else None


class FakeOpusAudio:
    def __init__(self, path: str) -> None:
        self.path = path


@unittest.skipUnless(build_bot is not None, f"discord dependency unavailable: {DISCORD_IMPORT_ERROR}")
class NarratedRecapTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        import tempfile

        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self._patches = [
            patch("scrollkeeper.bot.Storage", FakeStorage),
            patch("scrollkeeper.bot.LocalAIService", FakeLocalAIService),
            patch("scrollkeeper.bot.SessionManager", FakeSessionManager),
            patch("scrollkeeper.bot.CampaignWiki", FakeCampaignWiki),
            patch("scrollkeeper.bot.discord.TextChannel", FakeTextChannel),
            patch("scrollkeeper.bot.discord.Member", FakeMember),
            patch("scrollkeeper.bot.discord.FFmpegOpusAudio", FakeOpusAudio),
        ]
        for item in self._patches:
            item.start()
        self.bot = build_bot(build_settings())
        self.manager = FakeSessionManager.last_instance
        self.table = FakeVoiceChannel(10, "Table")

    async def asyncTearDown(self) -> None:
        await self.bot.close()
        for item in self._patches:
            item.stop()
        self._tmp.cleanup()

    def _artifacts(self, **overrides) -> SessionArtifacts:
        values = dict(
            session_id=5,
            transcript_markdown="",
            session_notes_markdown="Notes",
            cinematic_summary_markdown="The gate fell.",
            transcript_path=self.dir / "transcript.md",
            summary_path=self.dir / "summary.md",
            session_number=12,
        )
        values.update(overrides)
        return SessionArtifacts(**values)

    async def _post(self, artifacts: SessionArtifacts, limit: int | None = None) -> FakeTextChannel:
        guild = types.SimpleNamespace(id=1, filesize_limit=limit) if limit else None
        channel = FakeTextChannel(guild=guild)
        self.bot.get_channel = lambda _cid: channel
        await self.manager.completion_handler(1, 2, artifacts, None)
        return channel

    async def test_completion_post_opens_with_the_audio_warning(self) -> None:
        channel = await self._post(self._artifacts(audio_warning="**Very little speech was recorded:** 5 s."))
        self.assertLess(channel.messages[0].index("Very little speech"), channel.messages[0].index("The gate fell."))
        _, _, notes = session_complete_post(self._artifacts(audio_warning="**Very little speech was recorded:** 5 s."))
        self.assertLess(notes.index("Very little speech"), notes.index("## Session Notes"))
        self.assertNotIn("Very little speech", (await self._post(self._artifacts())).messages[0])

    async def test_completion_post_attaches_the_narrated_recap(self) -> None:
        audio = self.dir / "recap.ogg"
        audio.write_bytes(b"OggS-audio")
        channel = await self._post(self._artifacts(recap_audio_path=audio))

        self.assertEqual(len(channel.messages), 1)
        self.assertIn("narrated recap attached", channel.messages[0])
        self.assertIn("/recap play", channel.messages[0])
        self.assertEqual([name for name, _ in channel.files], ["session-12-notes.md", "session-12-recap.ogg"])
        self.assertEqual(channel.files[1][1], b"OggS-audio")

    async def test_recap_over_the_attachment_limit_is_not_attached(self) -> None:
        audio = self.dir / "recap.ogg"
        audio.write_bytes(b"x" * 2048)
        channel = await self._post(self._artifacts(recap_audio_path=audio), limit=1024)

        self.assertEqual([name for name, _ in channel.files], ["session-12-notes.md"])
        self.assertIn("over this server's attachment limit", channel.messages[1])

    async def test_failed_narration_is_reported_and_the_post_still_goes_out(self) -> None:
        channel = await self._post(self._artifacts(recap_audio_error="TTS returned HTTP 503: loading"))

        self.assertIn("Could not narrate the recap: TTS returned HTTP 503", channel.messages[0])
        self.assertIn("Full session notes attached.", channel.messages[0])
        self.assertEqual([name for name, _ in channel.files], ["session-12-notes.md"])

    async def test_disabled_narration_says_nothing_about_audio(self) -> None:
        channel = await self._post(self._artifacts())
        self.assertNotIn("narrat", channel.messages[0])

    async def test_play_recap_needs_the_caller_in_voice(self) -> None:
        ctx = self._ctx(FakeMember(None))
        await self.bot.get_command("play-recap").callback(ctx)
        self.assertIn("Join a voice channel first", ctx.replies[0])

    async def test_play_recap_joins_plays_and_leaves_when_done(self) -> None:
        ctx = self._ctx(FakeMember(self.table))
        await self.bot.get_command("play-recap").callback(ctx)

        self.assertEqual(self.manager.recap_calls, [(1, None)])
        client = self.table.client
        self.assertEqual(client.playing.path, "/data/sessions/3/recap.ogg")
        self.assertIn("session **#3** in **Table**", ctx.replies[0])
        ctx.guild.voice_client = client
        client.playing = None
        client.after(None)
        await asyncio.sleep(0.05)
        self.assertTrue(client.disconnected, "it joined only to play, so it leaves")

    async def test_play_recap_passes_the_session_number_and_reports_errors(self) -> None:
        ctx = self._ctx(FakeMember(self.table))
        await self.bot.get_command("play-recap").callback(ctx, 9)
        self.assertEqual(self.manager.recap_calls, [(1, 9)])
        self.assertIn("no session #9", ctx.replies[0])
        self.assertEqual(self.table.connects, 0)

    async def test_play_recap_refuses_another_channel_while_recording(self) -> None:
        self.manager.recording = True
        recorded = FakeVoiceChannel(11, "Recorded")
        ctx = self._ctx(FakeMember(self.table), voice_client=FakeVoiceClient(recorded))
        await self.bot.get_command("play-recap").callback(ctx)
        self.assertIn("A session is recording", ctx.replies[0])
        self.assertIsNone(ctx.guild.voice_client.playing)

    async def test_play_recap_in_the_recorded_channel_stays_connected(self) -> None:
        self.manager.recording = True
        client = FakeVoiceClient(self.table)
        ctx = self._ctx(FakeMember(self.table), voice_client=client)
        await self.bot.get_command("play-recap").callback(ctx, 2)
        self.assertEqual(client.playing.path, "/data/sessions/3/recap.ogg")
        client.playing = None
        client.after(None)
        await asyncio.sleep(0.05)
        self.assertFalse(client.disconnected, "recording carries on")

    async def test_play_recap_replaces_a_half_dead_connection(self) -> None:
        stale = FakeVoiceClient(self.table)
        stale.disconnected = True  # is_connected() is False, but discord.py still has the client
        stale.forced = None

        async def disconnect(force: bool = False) -> None:
            stale.forced = force
            ctx.guild.voice_client = None

        stale.disconnect = disconnect
        ctx = self._ctx(FakeMember(self.table), voice_client=stale)
        await self.bot.get_command("play-recap").callback(ctx)
        self.assertEqual(stale.forced, True)
        self.assertEqual(self.table.connects, 1)
        self.assertEqual(self.table.client.playing.path, "/data/sessions/3/recap.ogg")

    async def test_a_cut_off_recap_does_not_disconnect_the_client_that_replaced_it(self) -> None:
        ctx = self._ctx(FakeMember(self.table))
        await self.bot.get_command("play-recap").callback(ctx)
        old = self.table.client
        replacement = ctx.guild.voice_client = FakeVoiceClient(self.table)
        old.playing = None
        old.after(None)
        await asyncio.sleep(0.05)
        self.assertFalse(old.disconnected)  # discord.py's disconnect would remove the replacement
        self.assertFalse(replacement.disconnected)

    async def test_stop_ends_playback(self) -> None:
        client = FakeVoiceClient(self.table)
        client.playing = FakeOpusAudio("x")
        ctx = self._ctx(FakeMember(self.table), voice_client=client)
        await self.bot.get_command("stop").callback(ctx)
        self.assertIsNone(client.playing)
        self.assertEqual(ctx.replies, ["Stopped the recap."])
        await self.bot.get_command("stop").callback(ctx)
        self.assertEqual(ctx.replies[-1], "Nothing is playing.")

    async def test_leave_when_not_in_voice(self) -> None:
        ctx = self._ctx(FakeMember(self.table))
        await self.bot.get_command("leave").callback(ctx)
        self.assertEqual(ctx.replies, ["I'm not in a voice channel."])

    async def test_leave_is_refused_while_recording(self) -> None:
        self.manager.recording = True
        client = FakeVoiceClient(self.table)
        ctx = self._ctx(FakeMember(self.table), voice_client=client)
        await self.bot.get_command("leave").callback(ctx)
        self.assertEqual(ctx.replies, ["A session is recording. Use `/session end` to stop it."])
        self.assertFalse(client.disconnected)

    async def test_leave_disconnects_an_idle_bot(self) -> None:
        client = FakeVoiceClient(self.table)
        ctx = self._ctx(FakeMember(None), voice_client=client)  # the caller need not be in voice
        await self.bot.get_command("leave").callback(ctx)
        self.assertTrue(client.disconnected)
        self.assertEqual(ctx.replies, ["Left the voice channel."])

    async def test_leave_mid_recap_disconnects_once(self) -> None:
        ctx = self._ctx(FakeMember(self.table))
        await self.bot.get_command("play-recap").callback(ctx)
        client = ctx.guild.voice_client = self.table.client
        disconnects: list[bool] = []

        async def disconnect(force: bool = False) -> None:
            # Like discord.py: stopping the player runs its callback while the disconnect is in progress.
            disconnects.append(force)
            client.stop()
            client.after(None)
            await asyncio.sleep(0.05)
            ctx.guild.voice_client = None

        client.disconnect = disconnect
        await self.bot.get_command("leave").callback(ctx)
        await asyncio.sleep(0.05)
        self.assertEqual(disconnects, [True])
        self.assertIsNone(client.playing)
        self.assertEqual(ctx.replies[-1], "Left the voice channel.")

    def _ctx(self, author: FakeMember, voice_client: FakeVoiceClient | None = None) -> FakeCtx:
        ctx = FakeCtx(guild=types.SimpleNamespace(id=1, voice_client=voice_client))
        ctx.author = author
        return ctx


if __name__ == "__main__":
    unittest.main()
