from __future__ import annotations

import inspect
import tempfile
import types
import unittest
from pathlib import Path

from test_bot_integration import DISCORD_IMPORT_ERROR, build_bot, build_settings

if build_bot is not None:
    from scrollkeeper.help import MESSAGE_LIMIT, TOPICS, closest_command, overview


@unittest.skipUnless(build_bot is not None, f"discord dependency unavailable: {DISCORD_IMPORT_ERROR}")
class HelpTests(unittest.IsolatedAsyncioTestCase):
    """Runs typed messages through discord.py's real parser."""

    async def asyncSetUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        settings = build_settings()
        settings.data_dir = Path(self._tmp.name)
        self.bot = build_bot(settings)
        self.bot._connection.user = types.SimpleNamespace(id=999, display_name="ScrollKeeper")  # as if logged in

    async def asyncTearDown(self) -> None:
        await self.bot.close()
        self._tmp.cleanup()

    async def say(self, content: str) -> list[str]:
        """What the bot answers to a message."""
        answers: list[str] = []

        async def answer(text=None, **_kwargs) -> None:
            answers.append(text)

        channel = types.SimpleNamespace(id=3, send=answer)

        async def get_channel():
            return channel

        message = types.SimpleNamespace(
            content=content,
            author=types.SimpleNamespace(id=10, bot=False),
            guild=types.SimpleNamespace(id=1, voice_client=None, me=self.bot.user),
            channel=channel,
            attachments=[],
            _state=None,
            _get_channel=get_channel,
        )
        errors: list[tuple] = []
        self.bot.dispatch = lambda event, *args: errors.append(args) if event == "command_error" else None
        ctx = await self.bot.get_context(message)
        ctx.send = answer  # ctx.reply() goes through it too
        await self.bot.invoke(ctx)
        for args in errors:
            await self.bot.on_command_error(*args)
        return answers

    def test_every_command_is_described(self) -> None:
        for name, command in self.bot.all_commands.items():
            if name == "help":
                continue
            with self.subTest(command=name):
                self.assertTrue(command.short_doc)
                self.assertLessEqual(len(command.short_doc), 100, "Discord's limit for a slash command description")
                self.assertIn(command.extras.get("topic"), TOPICS)
                self.assertEqual(command.extras["example"].split()[0], name)
                self.assertEqual(bool(command.clean_params), bool(command.usage))
                required = [p for p in command.clean_params.values() if p.default is inspect.Parameter.empty]
                self.assertEqual((command.usage or "").count("<"), len(required))

    async def test_help_lists_every_command_by_topic(self) -> None:
        answers = await self.say("!help")
        text = "\n".join(answers)
        for name in self.bot.all_commands:
            if name != "help":
                self.assertIn(f"`!{name}", text)
        self.assertLess(text.index("For players"), text.index("Sessions"))
        self.assertIn("`!register-character <character name>`: Set your character's name", text)
        self.assertLessEqual(len(answers), 2)
        self.assertTrue(all(len(answer) <= MESSAGE_LIMIT for answer in answers))

    def test_overview_uses_the_configured_prefix(self) -> None:
        text = "\n".join(overview(self.bot.all_commands.values(), "?"))
        self.assertIn("`?join`", text)
        self.assertNotIn("`!", text)

    async def test_help_for_one_command(self) -> None:
        (answer,) = await self.say("!help merge-entity")
        self.assertIn("Usage: `!merge-entity <from> <into>`", answer)
        self.assertIn('Example: `!merge-entity "Lord Varric" Varric`', answer)

    async def test_help_for_an_unknown_command(self) -> None:
        self.assertIn("Did you mean `!help entity`", (await self.say("!help entty"))[0])
        self.assertIn("`!help` lists the commands", (await self.say("!help dance"))[0])

    async def test_missing_argument_shows_the_usage(self) -> None:
        (answer,) = await self.say("!register-character")
        self.assertIn("Something is missing", answer)
        self.assertIn("Usage: `!register-character <character name>`", answer)

    async def test_bad_argument_shows_the_usage(self) -> None:
        for message in ("!retract-fact twelve", '!merge-entity "Lord Varric Varric'):
            with self.subTest(message=message):
                (answer,) = await self.say(message)
                self.assertIn("I couldn't read that command", answer)
                self.assertIn("Example: ", answer)

    async def test_typos_get_a_suggestion(self) -> None:
        for typed, meant in (("end-sesion", "end-session"), ("start_session", "start-session"), ("session-end", "end-session")):
            with self.subTest(typed=typed):
                self.assertIn(f"Did you mean `!{meant}`", (await self.say(f"!{typed}"))[0])

    async def test_other_bots_commands_get_no_reply(self) -> None:
        for typed in ("play never gonna give you up", "skip", "queue", "pause", "ban", "rank", "poll", "start", "roll 1d20", "!!"):
            with self.subTest(typed=typed):
                self.assertEqual(await self.say(f"!{typed}"), [])

    async def test_commands_ignore_case(self) -> None:
        self.assertEqual(await self.say("!Leave"), ["I'm not in a voice channel."])

    async def test_a_bug_is_logged_and_reported(self) -> None:
        async def broken(_ctx) -> None:
            raise ValueError("secret detail")

        self.bot.get_command("leave").callback = broken
        with self.assertLogs("scrollkeeper.help", "ERROR") as logs:
            (answer,) = await self.say("!leave")
        self.assertIn("failed because of a bot error", answer)
        self.assertNotIn("secret detail", answer)
        self.assertIn("secret detail", logs.output[0])

    def test_suggestions_need_a_close_match(self) -> None:
        self.assertIsNone(closest_command("", ["join"]))
        self.assertEqual(closest_command("JOINS", ["join"]), "join")


if __name__ == "__main__":
    unittest.main()
