from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path


ENTITY_TYPES = ("Character", "Creature", "Faction", "Location", "Item", "Mystery", "PointOfInterest", "Quest")
FACT_KINDS = ("observed", "pinned", "imported")
QUEST_STATUSES = ("offered", "active", "completed", "failed", "abandoned")
# `facts.source_ref` of facts imported from a VTT journal entry: this prefix plus the entry's id.
JOURNAL_SOURCE_PREFIX = "journal:"


@dataclass(slots=True)
class SpeakerSegment:
    discord_user_id: int
    discord_display_name: str
    character_name: str
    started_at: datetime
    ended_at: datetime
    audio_path: Path
    transcript_text: str = ""
    track_id: int | None = None


@dataclass(slots=True)
class TimedText:
    """A word or an utterance, with start/end in seconds from the start of its audio track."""

    text: str
    start: float
    end: float


@dataclass(slots=True)
class TranscriptionResult:
    """What the speech-to-text service returned for one track."""

    text: str
    words: list[TimedText] = field(default_factory=list)
    segments: list[TimedText] = field(default_factory=list)


@dataclass(slots=True)
class Campaign:
    id: int
    guild_id: int
    name: str
    is_active: bool = False


@dataclass(slots=True)
class Entity:
    id: int
    campaign_id: int
    type: str
    canonical_name: str
    aliases: list[str] = field(default_factory=list)
    short_description: str = ""
    merged_into: int | None = None
    status: str = ""  # Quests only: offered, active, completed, failed or abandoned.
    # Text-to-speech respelling of the entity's names ("pep-EE"); see `wiki.speech_text`.
    pronunciation: str = ""

    def names(self) -> list[str]:
        return [self.canonical_name, *self.aliases]


@dataclass(slots=True)
class Fact:
    id: int
    campaign_id: int
    entity_id: int
    kind: str
    text: str
    session_id: int | None = None
    transcript_ts: str | None = None
    source_ref: str | None = None
    created_at: str = ""
    superseded_by: int | None = None
    retracted_at: str | None = None
    # The source session's number in its campaign and the date it was played (read with the fact).
    session_number: int | None = None
    session_date: str | None = None

    @property
    def active(self) -> bool:
        return self.superseded_by is None and self.retracted_at is None

    def source_label(self) -> str:
        """Short human-readable provenance, e.g. `session 12, 2024-03-10 @ 01:23:45`, `pinned`,
        `journal`. The date lets readers (and the LLM) order sessions whatever their numbers."""
        if self.kind == "pinned":
            return "pinned"
        if self.session_id is not None:
            label = session_label(self.session_number or self.session_id, self.session_date)
            if self.transcript_ts:
                label += f" @ {self.transcript_ts}"
            return label
        if self.source_ref and self.source_ref.startswith(JOURNAL_SOURCE_PREFIX):
            return "journal"  # The entry id itself (`journal:<VTT id>`) means nothing to a reader.
        if self.source_ref:
            return self.source_ref
        return self.kind


@dataclass(slots=True)
class Page:
    entity_id: int
    markdown: str
    source_fact_ids: list[int]
    updated_at: str


@dataclass(slots=True)
class SearchDoc:
    """One searchable document: a wiki page (`ref_id` = entity id), a session summary or a
    transcript chunk (`ref_id` = session id; `part` numbers a session's chunks)."""

    kind: str
    ref_id: int
    title: str
    body: str
    part: int = 0
    session_id: int | None = None
    start_ts: str | None = None
    id: int = 0
    campaign_id: int = 0


@dataclass(slots=True)
class DuplicateCandidate:
    first: Entity
    second: Entity
    reason: str


@dataclass(slots=True)
class WikiChangeReport:
    new_entities: list[Entity] = field(default_factory=list)
    updated_entities: list[Entity] = field(default_factory=list)
    facts_added: int = 0
    facts_retracted: int = 0
    possible_duplicates: list[DuplicateCandidate] = field(default_factory=list)
    page_failures: list[str] = field(default_factory=list)
    pages_without_embedding: int = 0
    renamed: list[tuple[str, str]] = field(default_factory=list)
    error: str | None = None


@dataclass(slots=True)
class SessionArtifacts:
    session_id: int
    transcript_markdown: str
    session_notes_markdown: str
    cinematic_summary_markdown: str
    transcript_path: Path
    summary_path: Path
    wiki_report: WikiChangeReport | None = None
    session_number: int = 0  # The session's number in its campaign, and the date it was played.
    session_date: str = ""
    # The narrated recap (#49), or why it is missing ("" when text-to-speech is not configured).
    recap_audio_path: Path | None = None
    recap_audio_error: str = ""
    audio_warning: str = ""  # Set when far less speech was recorded than the session's length suggests.


def session_date(started_at: str, imported: bool = False) -> str:
    """The date a session was played, `YYYY-MM-DD` ("" if unknown). A recorded session's start is
    stored in UTC and shown in the bot's local time zone (`TZ`), so an evening game keeps its own
    date; an imported recap's start is already its journal date."""
    try:
        moment = datetime.fromisoformat(started_at)
    except (TypeError, ValueError):
        return ""
    if not imported and moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc).astimezone()
    return moment.date().isoformat()


def session_label(number: int, date: str | None = None) -> str:
    """`session 12, 2024-03-10` (the campaign's session number and the date it was played)."""
    return f"session {number}, {date}" if date else f"session {number}"


_ARTICLE_PREFIX = re.compile(r"^(the|a|an)\s+")
_APOSTROPHES = re.compile(r"['\u2019]")
_NON_WORD = re.compile(r"[^\w\s]")


# An entity-index line (`#12 [Character] Name ...`), the format the extraction prompt lists known
# entities in. A model sometimes copies one into an entity reference or an alias (#41).
INDEX_LINE_RE = re.compile(r"^\s*#(\d+)\s*\[[^\]]*\]")


def normalize_name(name: str) -> str:
    """Lower-case, drop punctuation and a leading article, collapse whitespace (for alias matching).

    Apostrophes are removed rather than split on, so "Varric's Ledger" becomes "varrics ledger" and
    does not contain the name "varric".
    """
    text = _NON_WORD.sub(" ", _APOSTROPHES.sub("", name.casefold()))
    text = " ".join(text.split())
    return _ARTICLE_PREFIX.sub("", text)
