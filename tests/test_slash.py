from __future__ import annotations

import inspect
import json
import re
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from unittest.mock import AsyncMock, patch

from test_bot_integration import DISCORD_IMPORT_ERROR, build_bot, build_settings

if build_bot is not None:
    import discord
    from discord import app_commands

    from scrollkeeper.help import MESSAGE_LIMIT, slash_overview
    from scrollkeeper.models import Entity
    from scrollkeeper.slash import MAX_CHOICES, entity_choices, register_slash_commands

GUILD, CHANNEL, USER = 1, 3, 10
STRING, BOOLEAN, ATTACHMENT = 3, 5, 11
FILE = {"id": "77", "filename": "journal.json", "size": 2, "url": "u", "proxy_url": "u"}


@unittest.skipUnless(build_bot is not None, f"discord dependency unavailable: {DISCORD_IMPORT_ERROR}")
class SlashCommandTests(unittest.IsolatedAsyncioTestCase):
    """Runs the payloads Discord sends through discord.py's real command tree."""

    async def asyncSetUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        settings = build_settings()
        settings.data_dir = self.dir
        self.bot = build_bot(settings)
        self.storage = self.bot.storage
        state = self.bot._connection
        state.user = discord.ClientUser(
            state=state, data={"id": "999", "username": "ScrollKeeper", "discriminator": "0", "avatar": None}
        )
        channel = {"id": str(CHANNEL), "type": 0, "name": "table", "position": 0, "permission_overwrites": []}
        state._add_guild(discord.Guild(data={"id": str(GUILD), "name": "Server", "channels": [channel]}, state=state))

        self.replies: list[str] = []  # answers to the slash command
        self.posts: list[str] = []  # ordinary channel messages
        self.deferred = 0

        async def defer(response, **_kwargs) -> None:
            self.deferred += 1
            response._response_type = discord.InteractionResponseType.deferred_channel_message

        async def respond(response, content=None, **_kwargs) -> None:
            self.replies.append(content)
            response._response_type = discord.InteractionResponseType.channel_message

        async def follow_up(_webhook, content=None, **_kwargs) -> None:
            self.replies.append(content)

        async def post(_channel, content=None, **_kwargs) -> None:
            self.posts.append(content)

        self._patches = [
            patch.object(discord.InteractionResponse, "defer", defer),
            patch.object(discord.InteractionResponse, "send_message", respond),
            patch.object(discord.Webhook, "send", follow_up),
            patch.object(discord.abc.Messageable, "send", post),
        ]
        for item in self._patches:
            item.start()

    async def asyncTearDown(self) -> None:
        for item in self._patches:
            item.stop()
        await self.bot.close()
        self._tmp.cleanup()

    async def use(self, command: str, *options: tuple, age_minutes: int = 0, focus: str = "") -> None:
        """Send `/command` with (name, type, value) options, as Discord would."""
        name, *sub = command.split()
        values = [{"name": n, "type": t, "value": v, **({"focused": True} if n == focus else {})} for n, t, v in options]
        if sub:
            values = [{"name": sub[0], "type": 1, "options": values}]
        created = discord.utils.utcnow() - timedelta(minutes=age_minutes)
        user = {"id": str(USER), "username": "mira", "discriminator": "0", "avatar": None}
        payload = {
            "id": str(discord.utils.time_snowflake(created)),
            "application_id": "999",
            "type": 4 if focus else 2,
            "token": "token",
            "version": 1,
            "attachment_size_limit": 10485760,
            "guild_id": str(GUILD),
            "channel": {"id": str(CHANNEL), "type": 0},
            "member": {"user": user, "roles": [], "joined_at": None, "deaf": False, "mute": False, "flags": 0, "permissions": "0"},
            "data": {"id": "5", "name": name, "type": 1, "options": values, "resolved": {"attachments": {"77": FILE}}},
        }
        interaction = discord.Interaction(data=payload, state=self.bot._connection)
        try:
            await self.bot.tree._call(interaction)
        except app_commands.AppCommandError as error:  # as CommandTree._from_interaction does
            await self.bot.tree.on_error(interaction, error)

    def replace_handler(self, name: str, handler) -> None:
        self.bot.get_command(name)._callback = handler

    # --- running commands --------------------------------------------------------------------

    async def test_a_command_is_acknowledged_and_runs_its_handler(self) -> None:
        await self.use("character", ("name", STRING, "Mira Thornwood"))
        campaign = self.storage.active_campaign(GUILD)
        self.assertEqual(self.storage.get_registered_character_name(campaign.id, USER), "Mira Thornwood")
        self.assertEqual(self.deferred, 1)
        self.assertIn("Registered character name **Mira Thornwood**", self.replies[0])
        self.assertEqual(self.posts, [])

    async def test_every_slash_command_reaches_its_handler(self) -> None:
        """Uses each one with every option; recorders with the same parameters stand in for the handlers."""
        values = {"notes-only": True, "deep": True, "preview": True, "number": 7, "type": "Location", "journal": "77"}
        expected = {
            "character": ("register-character", "x"),
            "ask": ("deep-question", "x"),
            "recap play": ("play-recap", 7),
            "recap stop": ("stop",),
            "join": ("join",),
            "leave": ("leave",),
            "session start": ("start-session", "x"),
            "session end": ("end-session",),
            "session status": ("session-status",),
            "session redo": ("reprocess-llm", 7),
            "campaign list": ("list-campaigns",),
            "campaign switch": ("switch-campaign", "x"),
            "wiki list": ("entities", "Location"),
            "wiki show": ("entity", "x"),
            "wiki merge": ("merge-entity", "x", "x"),
            "wiki rename": ("rename-entity", "x", "x"),
            "wiki alias": ("add-alias", "x", "x"),
            "wiki pronounce": ("pronounce", "x", "x"),
            "fact pin": ("pin-fact", "x", "x"),
            "fact correct": ("correct-fact", 7, "x"),
            "fact retract": ("retract-fact", 7, "x"),
            "admin import": ("import-journal", "preview"),
            "admin import-status": ("import-status",),
            "admin rebuild-pages": ("rebuild-pages",),
            "admin reindex": ("reindex",),
        }
        calls: list[tuple] = []

        def recorder(name: str, signature: inspect.Signature):
            async def record(*args, **kwargs) -> None:
                bound = signature.bind(*args, **kwargs)  # fails if the handler wouldn't accept the call
                calls.append((name, *list(bound.arguments.values())[1:]))

            return record

        for command in self.bot.commands:
            if command.name != "help":
                self.replace_handler(command.name, recorder(command.name, inspect.signature(command.callback)))
        slash = {c.qualified_name: c for c in self.bot.tree.walk_commands() if isinstance(c, app_commands.Command)}
        self.assertEqual(set(slash), {*expected, "help"})
        for name, call in expected.items():
            with self.subTest(command=name):
                options = [(p.display_name, p.type.value, values.get(p.display_name, "x")) for p in slash[name].parameters]
                await self.use(name, *options)
                self.assertEqual(calls, [call])
                calls.clear()

    async def test_ask_and_redo_choose_the_handler(self) -> None:
        used = []

        async def question(_ctx, **_kwargs) -> None:
            used.append("campaign-question")

        async def reprocess(_ctx, _number) -> None:
            used.append("reprocess-session")

        self.replace_handler("campaign-question", question)
        self.replace_handler("reprocess-session", reprocess)
        await self.use("ask", ("question", STRING, "Who?"))
        await self.use("session redo")
        self.assertEqual(used, ["campaign-question", "reprocess-session"])

    async def test_a_slow_answer_is_posted_after_the_reply_window(self) -> None:
        """Discord accepts replies to a slash command for 15 minutes; the LLM host may take a while to wake."""
        answer = AsyncMock(return_value="The Dockmaster.")
        with patch("scrollkeeper.session_manager.SessionManager.answer_campaign_question", answer):
            await self.use("ask", ("question", STRING, "Who runs @everyone's docks?"))
            self.assertEqual(self.replies[-1], "The Dockmaster.")
            self.assertTrue(self.replies[0].startswith("> Who runs @"), "the table sees the question")
            self.assertNotIn("@everyone", self.replies[0])
            self.assertEqual(self.posts, [])
            self.replies.clear()
            await self.use("ask", ("question", STRING, "Who?"), age_minutes=16)
        self.assertEqual(self.replies, [])
        self.assertEqual(self.posts[-1], "The Dockmaster.")

    async def test_import_reads_the_attached_file(self) -> None:
        raw = json.dumps([{"type": "handout", "id": "n1", "name": "Varric", "folder": "NPC", "notes": "<p>Runs the docks.</p>"}])
        with patch.object(discord.Attachment, "read", AsyncMock(return_value=raw.encode())):
            await self.use("admin import", ("journal", ATTACHMENT, "77"), ("preview", BOOLEAN, True))
        self.assertIn("Journal import preview", self.replies[0])

    async def test_a_bug_is_logged_and_reported(self) -> None:
        async def broken(_ctx) -> None:
            raise ValueError("secret detail")

        self.replace_handler("leave", broken)
        with self.assertLogs("scrollkeeper.slash", "ERROR") as logs:
            await self.use("leave")
        self.assertEqual(self.replies, ["`/leave` failed because of a bot error. The details are in the bot's log."])
        self.assertIn("secret detail", logs.output[0])

    async def test_a_command_from_another_version_says_so(self) -> None:
        with self.assertLogs("scrollkeeper.slash", "WARNING"):
            await self.use("dance")
        self.assertIn("Restart Discord", self.replies[0])

    async def test_help_lists_every_command(self) -> None:
        await self.use("help")
        text = "\n".join(self.replies)
        for command in self.bot.tree.walk_commands():
            if isinstance(command, app_commands.Command) and command.name != "help":
                self.assertIn(f"`/{command.qualified_name}", text)
        self.assertIn("`/session redo [number] [notes-only]`", text)
        self.assertTrue(all(len(message) <= MESSAGE_LIMIT for message in slash_overview(self.bot.tree.walk_commands())))

    def test_messages_and_readme_name_commands_that_exist(self) -> None:
        commands = [c for c in self.bot.tree.walk_commands() if isinstance(c, app_commands.Command)]
        known = {command.qualified_name for command in commands}
        first_words = {name.split()[0] for name in known}
        root = Path(__file__).resolve().parents[1]
        checked = 0
        for path in [*(root / "src" / "scrollkeeper").glob("*.py"), root / "README.md"]:
            for mention in re.findall(r"`/([a-z][a-z-]*(?: [a-z][a-z-]*)?)", path.read_text(encoding="utf-8")):
                if mention.split()[0] not in first_words:
                    continue  # a path or URL
                checked += 1
                with self.subTest(file=path.name, mention=mention):
                    self.assertIn(mention, known)
        self.assertGreater(checked, 50)

    # --- autocomplete --------------------------------------------------------------------------

    def test_entity_suggestions(self) -> None:
        def entity(number: int, name: str, *aliases: str) -> Entity:
            return Entity(id=number, campaign_id=1, type="Character", canonical_name=name, aliases=list(aliases))

        entities = [entity(1, "Old Varric"), entity(2, "Varric"), entity(3, "Mira", "Varr the Quick"), entity(4, "Pippi")]
        self.assertEqual([c.value for c in entity_choices(entities, "varr")], ["#3", "#2", "#1"])
        self.assertEqual([c.value for c in entity_choices(entities, "#4")], ["#4"])
        self.assertEqual(entity_choices(entities, "PIP")[0].name, "Pippi (Character)")
        self.assertEqual(entity_choices(entities, "zzz"), [])
        many = [entity(number, f"Guard {number} " + "x" * 200) for number in range(60)]
        self.assertEqual(len(entity_choices(many, "")), MAX_CHOICES)
        self.assertTrue(all(len(choice.name) <= 100 for choice in entity_choices(many, "")))

    async def test_autocomplete_uses_the_active_campaign(self) -> None:
        campaign = self.storage.active_campaign(GUILD)
        number = self.storage.create_entity(campaign.id, "Character", "Varric")
        sent = []

        async def autocomplete(_response, choices) -> None:
            sent.append([(choice.name, choice.value) for choice in choices])

        with patch.object(discord.InteractionResponse, "autocomplete", autocomplete):
            await self.use("wiki show", ("page", STRING, "var"), focus="page")
            await self.use("campaign switch", ("name", STRING, "def"), focus="name")
        self.assertEqual(sent, [[("Varric (Character)", f"#{number}")], [("Default", "Default")]])
        await self.use("wiki show", ("page", STRING, f"#{number}"))
        self.assertIn("Varric", self.replies[0])

    # --- registration --------------------------------------------------------------------------

    async def test_commands_are_registered_only_when_they_change(self) -> None:
        state_file = self.dir / "slash.sha256"
        with patch.object(self.bot.tree, "sync", AsyncMock(return_value=[])) as sync:
            await register_slash_commands(self.bot, state_file)
            await register_slash_commands(self.bot, state_file)
            self.assertEqual(sync.await_count, 1)
            self.bot.tree.remove_command("leave")
            await register_slash_commands(self.bot, state_file)
            self.assertEqual(sync.await_count, 2)

    async def test_a_failed_registration_is_tried_again_next_time(self) -> None:
        state_file = self.dir / "slash.sha256"
        with patch.object(self.bot.tree, "sync", AsyncMock(side_effect=[RuntimeError("Discord is down"), []])) as sync:
            with self.assertLogs("scrollkeeper.slash", "ERROR"):
                await register_slash_commands(self.bot, state_file)
            await register_slash_commands(self.bot, state_file)
        self.assertEqual(sync.await_count, 2)

    def test_the_payload_fits_discords_limits(self) -> None:
        for command in self.bot.tree.get_commands():
            payload = command.to_dict(self.bot.tree)
            self.assertLessEqual(len(json.dumps(payload)), 8000)
            stack = [payload]
            while stack:
                item = stack.pop()
                with self.subTest(command=command.name, item=item["name"]):
                    self.assertRegex(item["name"], r"^[-_a-z0-9]{1,32}$")
                    self.assertTrue(1 <= len(item["description"]) <= 100)
                    self.assertLessEqual(len(item.get("options", [])), 25)
                stack.extend(item.get("options", []))


if __name__ == "__main__":
    unittest.main()
