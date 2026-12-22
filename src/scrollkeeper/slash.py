"""The slash commands.

Each runs the handler of its `!` command in `bot.py`, so both do the same thing. Once a slash
command is 15 minutes old, Discord no longer accepts replies to it; discord.py's `Context.send`
then posts to the channel, so a slow answer still arrives.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from pathlib import Path
from typing import Iterable, Literal

import discord
from discord import app_commands
from discord.ext import commands

from .help import MAINTENANCE, SESSIONS, slash_overview
from .models import ENTITY_TYPES, Entity
from .storage import Storage

log = logging.getLogger(__name__)

MAX_CHOICES = 25  # Discord's limit for autocomplete
MAX_CHOICE_NAME = 100
EntityType = Literal[ENTITY_TYPES]
SessionNumber = app_commands.Range[int, 1]
FactNumber = app_commands.Range[int, 1]


def entity_choices(entities: Iterable[Entity], typed: str) -> list[app_commands.Choice[str]]:
    """Entities whose name, alias or #id contains `typed`, best matches first. The value is the `#id`."""
    typed = typed.strip().casefold()
    ranked = []
    for entity in entities:
        names = [name.casefold() for name in entity.names()]
        if any(name.startswith(typed) for name in names) or typed == f"#{entity.id}":
            rank = 0
        elif any(typed in name for name in names):
            rank = 1
        else:
            continue
        ranked.append((rank, entity.canonical_name.casefold(), entity.id, entity))
    ranked.sort(key=lambda item: item[:3])
    return [
        app_commands.Choice(name=f"{entity.canonical_name} ({entity.type})"[:MAX_CHOICE_NAME], value=f"#{entity.id}")
        for *_, entity in ranked[:MAX_CHOICES]
    ]


def add_slash_commands(bot: commands.Bot, storage: Storage) -> None:
    tree = bot.tree

    async def run(interaction: discord.Interaction, name: str, *args, **kwargs) -> None:
        """Run the handler of `!name`."""
        # Discord drops a command that isn't acknowledged within 3 seconds.
        await interaction.response.defer(thinking=True)
        ctx = await commands.Context.from_interaction(interaction)
        await bot.get_command(name).callback(ctx, *args, **kwargs)

    def like(name: str) -> dict:
        """The description and topic of `!name`."""
        command = bot.get_command(name)
        return {"description": command.short_doc, "extras": {"topic": command.extras["topic"]}}

    async def entities(interaction: discord.Interaction, current: str) -> list[app_commands.Choice[str]]:
        campaign = await asyncio.to_thread(storage.active_campaign, interaction.guild_id)
        return entity_choices(await asyncio.to_thread(storage.list_entities, campaign.id), current)

    async def campaigns(interaction: discord.Interaction, current: str) -> list[app_commands.Choice[str]]:
        listed = await asyncio.to_thread(storage.list_campaigns, interaction.guild_id)
        matching = [campaign.name for campaign in listed if current.strip().casefold() in campaign.name.casefold()]
        # A longer name can't be offered (it would have to be cut), but can still be typed.
        return [app_commands.Choice(name=name, value=name) for name in matching if len(name) <= MAX_CHOICE_NAME][:MAX_CHOICES]

    # --- For players -----------------------------------------------------------------------

    @tree.command(name="help", description="Show what the bot can do.")
    async def show_help(interaction: discord.Interaction) -> None:
        first, *rest = slash_overview(tree.walk_commands())
        await interaction.response.send_message(first, ephemeral=True)
        for message in rest:
            await interaction.followup.send(message, ephemeral=True)

    @tree.command(name="character", **like("register-character"))
    @app_commands.guild_only()
    @app_commands.describe(name="Your character's name in the active campaign")
    async def character(interaction: discord.Interaction, name: str) -> None:
        await run(interaction, "register-character", character_name=name)

    @tree.command(name="ask", **like("campaign-question"))
    @app_commands.guild_only()
    @app_commands.describe(question="What do you want to know?", deep="Also search what was said, word for word (slower)")
    async def ask(interaction: discord.Interaction, question: str, deep: bool = False) -> None:
        await run(interaction, "deep-question" if deep else "campaign-question", question=question)

    recap = app_commands.Group(name="recap", description="Listen to a session's narrated recap", guild_only=True)

    @recap.command(name="play", **like("play-recap"))
    @app_commands.describe(number="Session number (default: the latest)")
    async def recap_play(interaction: discord.Interaction, number: SessionNumber | None = None) -> None:
        await run(interaction, "play-recap", number)

    @recap.command(name="stop", **like("stop"))
    async def recap_stop(interaction: discord.Interaction) -> None:
        await run(interaction, "stop")

    # --- Sessions --------------------------------------------------------------------------

    @tree.command(name="join", **like("join"))
    @app_commands.guild_only()
    async def join(interaction: discord.Interaction) -> None:
        await run(interaction, "join")

    @tree.command(name="leave", **like("leave"))
    @app_commands.guild_only()
    async def leave(interaction: discord.Interaction) -> None:
        await run(interaction, "leave")

    session = app_commands.Group(name="session", description="Record sessions and write their notes", guild_only=True)

    @session.command(name="start", **like("start-session"))
    @app_commands.describe(title="A title for the session")
    async def session_start(interaction: discord.Interaction, title: str | None = None) -> None:
        await run(interaction, "start-session", title=title)

    @session.command(name="end", **like("end-session"))
    async def session_end(interaction: discord.Interaction) -> None:
        await run(interaction, "end-session")

    @session.command(name="status", **like("session-status"))
    async def session_status(interaction: discord.Interaction) -> None:
        await run(interaction, "session-status")

    @session.command(name="redo", description="Redo a session's transcript and notes.", extras={"topic": SESSIONS})
    @app_commands.rename(notes_only="notes-only")
    @app_commands.describe(
        number="Session number (default: the latest)", notes_only="Keep the transcript and redo only the notes (faster)"
    )
    async def session_redo(
        interaction: discord.Interaction, number: SessionNumber | None = None, notes_only: bool = False
    ) -> None:
        await run(interaction, "reprocess-llm" if notes_only else "reprocess-session", number)

    # --- Campaigns -------------------------------------------------------------------------

    campaign = app_commands.Group(name="campaign", description="Choose the campaign you are playing", guild_only=True)

    @campaign.command(name="list", **like("list-campaigns"))
    async def campaign_list(interaction: discord.Interaction) -> None:
        await run(interaction, "list-campaigns")

    @campaign.command(name="switch", **like("switch-campaign"))
    @app_commands.describe(name="A campaign, or a new name to create one")
    @app_commands.autocomplete(name=campaigns)
    async def campaign_switch(interaction: discord.Interaction, name: str) -> None:
        await run(interaction, "switch-campaign", campaign_name=name)

    # --- Campaign wiki and facts -----------------------------------------------------------

    wiki = app_commands.Group(name="wiki", description="Read and tidy the campaign wiki", guild_only=True)

    @wiki.command(name="list", **like("entities"))
    @app_commands.describe(type="Only this type")
    async def wiki_list(interaction: discord.Interaction, type: EntityType | None = None) -> None:
        await run(interaction, "entities", type)

    @wiki.command(name="show", **like("entity"))
    @app_commands.describe(page="Name, alias or #id")
    @app_commands.autocomplete(page=entities)
    async def wiki_show(interaction: discord.Interaction, page: str) -> None:
        await run(interaction, "entity", ref=page)

    @wiki.command(name="merge", **like("merge-entity"))
    @app_commands.describe(duplicate="The page to merge away", into="The page to keep")
    @app_commands.autocomplete(duplicate=entities, into=entities)
    async def wiki_merge(interaction: discord.Interaction, duplicate: str, into: str) -> None:
        await run(interaction, "merge-entity", duplicate, into)

    @wiki.command(name="rename", **like("rename-entity"))
    @app_commands.rename(new_name="new-name")
    @app_commands.describe(page="Name, alias or #id", new_name="Its new name (the old one stays as an alias)")
    @app_commands.autocomplete(page=entities)
    async def wiki_rename(interaction: discord.Interaction, page: str, new_name: str) -> None:
        await run(interaction, "rename-entity", page, new_name=new_name)

    @wiki.command(name="alias", **like("add-alias"))
    @app_commands.describe(page="Name, alias or #id", alias="Another name, nickname or common mis-transcription")
    @app_commands.autocomplete(page=entities)
    async def wiki_alias(interaction: discord.Interaction, page: str, alias: str) -> None:
        await run(interaction, "add-alias", page, alias=alias)

    @wiki.command(name="pronounce", **like("pronounce"))
    @app_commands.describe(page="Name, alias or #id", respelling="For example pep-EE for Pippi. Leave empty to clear it")
    @app_commands.autocomplete(page=entities)
    async def wiki_pronounce(interaction: discord.Interaction, page: str, respelling: str = "") -> None:
        await run(interaction, "pronounce", page, respelling=respelling)

    fact = app_commands.Group(name="fact", description="Add or fix facts in the campaign wiki", guild_only=True)

    @fact.command(name="pin", **like("pin-fact"))
    @app_commands.describe(page="The page it belongs to: name, alias or #id", text="The fact")
    @app_commands.autocomplete(page=entities)
    async def fact_pin(interaction: discord.Interaction, page: str, text: str) -> None:
        await run(interaction, "pin-fact", page, text=text)

    @fact.command(name="correct", **like("correct-fact"))
    @app_commands.describe(number="The fact's number: 12 for F12 in /wiki show", text="The correct fact")
    async def fact_correct(interaction: discord.Interaction, number: FactNumber, text: str) -> None:
        await run(interaction, "correct-fact", number, text=text)

    @fact.command(name="retract", **like("retract-fact"))
    @app_commands.describe(number="The fact's number: 12 for F12 in /wiki show", reason="Why it is wrong")
    async def fact_retract(interaction: discord.Interaction, number: FactNumber, reason: str | None = None) -> None:
        await run(interaction, "retract-fact", number, **({"reason": reason} if reason else {}))

    # --- Maintenance -----------------------------------------------------------------------

    admin = app_commands.Group(name="admin", description="Import a journal and maintain the wiki", guild_only=True)

    @admin.command(
        name="import", description="Import a virtual tabletop journal into the wiki.", extras={"topic": MAINTENANCE}
    )
    @app_commands.describe(journal="The journal export (JSON)", preview="Only show what it would import")
    async def admin_import(interaction: discord.Interaction, journal: discord.Attachment, preview: bool = False) -> None:
        # The handler finds the file in ctx.message.attachments, where discord.py puts it.
        await run(interaction, "import-journal", options="preview" if preview else "")

    @admin.command(name="import-status", **like("import-status"))
    async def admin_import_status(interaction: discord.Interaction) -> None:
        await run(interaction, "import-status")

    @admin.command(name="rebuild-pages", **like("rebuild-pages"))
    async def admin_rebuild_pages(interaction: discord.Interaction) -> None:
        await run(interaction, "rebuild-pages")

    @admin.command(name="reindex", **like("reindex"))
    async def admin_reindex(interaction: discord.Interaction) -> None:
        await run(interaction, "reindex")

    for group in (recap, session, campaign, wiki, fact, admin):
        tree.add_command(group)

    @tree.error
    async def on_error(interaction: discord.Interaction, error: app_commands.AppCommandError) -> None:
        if isinstance(error, (app_commands.CommandNotFound, app_commands.CommandSignatureMismatch)):
            # Discord still shows the commands of another version of the bot.
            log.warning("Slash command does not match this version: %s", error)
            message = "That command has changed. Restart Discord, then try again."
        else:
            name = interaction.command.qualified_name if interaction.command else "?"
            log.error("Slash command /%s failed", name, exc_info=getattr(error, "original", error))
            message = f"`/{name}` failed because of a bot error. The details are in the bot's log."
        try:
            if not interaction.response.is_done():
                await interaction.response.send_message(message, ephemeral=True)
            elif not interaction.is_expired():
                await interaction.followup.send(message)
            elif interaction.channel is not None:
                await interaction.channel.send(message)
        except discord.HTTPException:
            log.warning("Could not report a failed slash command", exc_info=True)


async def register_slash_commands(bot: commands.Bot, state_file: Path) -> None:
    """Tell Discord about the slash commands, unless they are the ones it was last told about.

    `state_file` holds a hash of those. Without the file they are registered again, which is harmless.
    """
    payload = [command.to_dict(bot.tree) for command in bot.tree.get_commands()]
    digest = hashlib.sha256(json.dumps([bot.application_id, payload], sort_keys=True).encode()).hexdigest()
    try:
        if await asyncio.to_thread(_read, state_file) == digest:
            return
        registered = await bot.tree.sync()
        await asyncio.to_thread(state_file.write_text, digest, encoding="utf-8")
        log.info("Registered %s slash commands with Discord", len(registered))
    except Exception:
        # The bot still records and answers `!` commands. The next start tries again.
        log.exception("Could not register the slash commands")


def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return None
