"""`!help` and `/help`, and the replies to mistyped or incomplete `!` commands.

What it shows lives on each command in `bot.py`: `help` (the first line is the summary), `usage`,
and `extras` with a `topic` and an `example`.
"""
from __future__ import annotations

import difflib
import logging
from typing import Iterable

import discord
from discord import app_commands
from discord.ext import commands

log = logging.getLogger(__name__)

PLAYERS = "For players"
SESSIONS = "Sessions"
CAMPAIGNS = "Campaigns"
WIKI = "Campaign wiki"
FACTS = "Facts"
MAINTENANCE = "Maintenance"
TOPICS = (PLAYERS, SESSIONS, CAMPAIGNS, WIKI, FACTS, MAINTENANCE)

# How alike a mistyped command must be. Other bots may share the prefix, so a command that isn't
# clearly a typo of one of ours gets no reply.
SUGGESTION_CUTOFF = 0.8
MESSAGE_LIMIT = 1900


def closest_command(typed: str, names: Iterable[str]) -> str | None:
    """The command `typed` was probably meant to be, or None."""
    typed = typed.casefold().replace("_", "-")
    names = sorted(names)
    for name in names:
        if sorted(typed.split("-")) == sorted(name.split("-")):  # session-start
            return name
    matches = difflib.get_close_matches(typed, names, n=1, cutoff=SUGGESTION_CUTOFF)
    return matches[0] if matches else None


def usage_line(command: commands.Command, prefix: str) -> str:
    return f"`{prefix}{command.qualified_name} {command.signature}".rstrip() + "`"


def usage_text(command: commands.Command, prefix: str) -> str:
    text = f"Usage: {usage_line(command, prefix)}"
    example = command.extras.get("example")
    return f"{text}\nExample: `{prefix}{example}`" if example else text


def overview(all_commands: Iterable[commands.Command], prefix: str) -> list[str]:
    """The `!help` text."""
    return _messages(
        f"New here? Run `{prefix}register-character <your character>` so your voice is recorded. "
        f"`{prefix}help <command>` shows an example. These also exist as slash commands: see `/help`.",
        [
            (command.extras["topic"], f"{usage_line(command, prefix)}: {command.short_doc}")
            for command in all_commands
            if "topic" in command.extras
        ],
    )


def slash_overview(all_commands: Iterable[app_commands.Command | app_commands.Group]) -> list[str]:
    """The `/help` text."""
    listed = []
    for command in all_commands:
        if "topic" not in command.extras:  # a group, or /help itself
            continue
        arguments = [f"<{p.display_name}>" if p.required else f"[{p.display_name}]" for p in command.parameters]
        usage = " ".join([f"/{command.qualified_name}", *arguments])
        listed.append((command.extras["topic"], f"`{usage}`: {command.description}"))
    return _messages("New here? Run `/character` with your character's name so your voice is recorded.", listed)


def _messages(introduction: str, listed: list[tuple[str, str]]) -> list[str]:
    """The introduction and the (topic, line) pairs, split between topics to fit Discord's message limit."""
    messages = [
        "**ScrollKeeper** records your sessions, keeps the campaign wiki, and answers questions about the story.\n"
        + introduction
    ]
    for topic in TOPICS:
        lines = [line for line_topic, line in listed if line_topic == topic]
        if not lines:
            continue
        block = "\n".join([f"**{topic}**", *lines])
        if len(messages[-1]) + 2 + len(block) <= MESSAGE_LIMIT:
            messages[-1] += "\n\n" + block
        else:
            messages.append(block)
    return messages


class ScrollKeeperHelp(commands.HelpCommand):
    def __init__(self) -> None:
        super().__init__(command_attrs={"help": "Show what the bot can do."})

    async def send_bot_help(self, mapping) -> None:
        # all_commands keeps the order bot.py defines them in (`commands` is an unordered set).
        for message in overview(self.context.bot.all_commands.values(), self.context.clean_prefix):
            await self.get_destination().send(message)

    async def send_command_help(self, command: commands.Command) -> None:
        await self.get_destination().send(f"{command.help}\n\n{usage_text(command, self.context.clean_prefix)}")

    def command_not_found(self, string: str) -> str:
        prefix = self.context.clean_prefix
        typed = string.removeprefix(prefix)
        name = closest_command(typed, self.context.bot.all_commands)
        hint = f"Did you mean `{prefix}help {name}`?" if name else f"`{prefix}help` lists the commands."
        # Without backticks, so it stays inside the code span (and can't mention anyone).
        return f"There is no `{prefix}{typed.replace('`', '')[:50]}`. {hint}"


async def reply_to_command_error(ctx: commands.Context, error: commands.CommandError) -> None:
    """Tell the user what went wrong. Without this, discord.py only logs it."""
    prefix = ctx.clean_prefix
    try:
        if isinstance(error, commands.CommandNotFound):
            name = closest_command(ctx.invoked_with or "", ctx.bot.all_commands)
            if name:
                await ctx.reply(f"Did you mean `{prefix}{name}`? `{prefix}help {name}` explains it.")
        elif isinstance(error, commands.MissingRequiredArgument):
            await ctx.reply(f"Something is missing after `{prefix}{ctx.command.qualified_name}`.\n{usage_text(ctx.command, prefix)}")
        elif isinstance(error, commands.UserInputError):
            await ctx.reply(f"I couldn't read that command.\n{usage_text(ctx.command, prefix)}")
        else:
            cause = getattr(error, "original", error)
            log.error("Command %s failed", ctx.command, exc_info=cause)
            await ctx.reply(f"`{prefix}{ctx.command}` failed because of a bot error. The details are in the bot's log.")
    except discord.HTTPException:
        log.warning("Could not reply to a failed command", exc_info=True)
