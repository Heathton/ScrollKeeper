from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

from scrollkeeper.models import SpeakerSegment
from scrollkeeper.storage import Storage
from scrollkeeper.transcript import render_compact
from scrollkeeper.wiki import CampaignWiki

from test_llm_summary import fake_settings
from test_wiki import FakeLLM, extraction

DISCORD_IMPORT_ERROR: str | None = None
try:
    from scrollkeeper.session_manager import ActiveSession, SessionManager, format_offset
except ModuleNotFoundError as exc:
    SessionManager = None
    DISCORD_IMPORT_ERROR = str(exc)


class SummaryLLM(FakeLLM):
    async def summarize_session(self, lines, note="", glossary=(), on_wait=None, background="") -> dict:
        self.summary_input = render_compact(lines, note)
        self.summary_glossary = list(glossary)
        self.summary_background = background
        return {"session_notes_markdown": "Notes.", "cinematic_summary_markdown": "Recap."}


@unittest.skipUnless(SessionManager is not None, f"discord dependency unavailable: {DISCORD_IMPORT_ERROR}")
class SessionWikiPipelineTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.storage = Storage(Path(self._tmp.name))
        self.llm = SummaryLLM()
        self.wiki = CampaignWiki(self.storage, self.llm, fake_settings())
        self.manager = SessionManager(self.storage, self.llm, self.wiki)
        self.session_id = self.storage.create_session(1, 2, 3, "Test")
        self.started = datetime.fromisoformat(self.storage.get_session(self.session_id)["started_at"])
        for offset, name, text in [(5, "Mira", "Varric owes us."), (3725, "Varric", "I do.")]:
            at = self.started + timedelta(seconds=offset)
            self.storage.add_transcript_segment(
                self.session_id,
                SpeakerSegment(1, name, name, at, at, Path(f"/nonexistent/{offset}.wav"), text),
            )
        base_dir = self.storage.sessions_dir / str(self.session_id)
        base_dir.mkdir(parents=True)
        self.session = ActiveSession(
            session_id=self.session_id,
            guild_id=1,
            campaign_id=1,
            voice_channel_id=2,
            text_channel_id=3,
            title="Test",
            base_dir=base_dir,
            audio_dir=base_dir / "audio",
            started_at=self.started,
            closed=True,
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    async def test_transcript_drives_summary_then_wiki(self) -> None:
        self.llm.extractions = [
            extraction(
                new_entities=[{"name": "Varric", "type": "Character", "aliases": [], "short_description": ""}],
                facts=[{"entity": "Varric", "text": "Varric owes the party.", "timestamp": "00:00:05"}],
            )
        ]
        artifacts = await self.manager._process_closed_session(1, self.session, transcribe_audio=False)

        self.assertNotIn("[00:", self.llm.summary_input, "the summary keeps the compact transcript")
        chunk = self.llm.extract_calls[0][1]
        self.assertIn("[00:00:05] Mira: Varric owes us.", chunk)
        self.assertIn("[01:02:05] Varric: I do.", chunk)
        self.assertEqual([e.canonical_name for e in artifacts.wiki_report.new_entities], ["Varric"])
        self.assertEqual(self.storage.get_session(self.session_id)["status"], "completed")

    async def test_summary_gets_the_background_block(self) -> None:
        self.storage.register_character(1, 55, "Mira")
        await self.wiki.ensure_player_characters(1)
        self.storage.create_entity(1, "Character", "Varric", short_description="Dockmaster of Gullhaven")
        self.storage.create_entity(1, "Location", "Saltmere", short_description="A drowned town")
        await self.manager._process_closed_session(1, self.session, transcribe_audio=False)

        self.assertIn("Player characters:\n- Mira", self.llm.summary_background)
        self.assertIn("[Character] Varric: Dockmaster of Gullhaven", self.llm.summary_background)
        self.assertNotIn("Saltmere", self.llm.summary_background, "only entities the transcript names")

    async def test_summary_gets_a_names_only_spelling_glossary(self) -> None:
        self.storage.register_character(1, 42, "Mira Vale")
        thane = self.storage.create_entity(1, "Character", "Varric Thane", ["Old Varric"], "Owes the party money")
        self.storage.add_fact(1, thane, "Varric Thane hides a ledger.", "observed", None, None)
        self.storage.create_entity(1, "Quest", "Recover Varric's Ledger")
        await self.manager._process_closed_session(1, self.session, transcribe_audio=False)

        self.assertEqual(self.llm.summary_glossary, ["Mira Vale", "Old Varric", "Varric Thane"])
        self.assertTrue((self.session.base_dir / "transcript.md").read_text().startswith("# Transcript"))

    async def test_processed_session_is_indexed_for_questions(self) -> None:
        from scrollkeeper.search import SearchIndex
        from test_search import FakeEmbedder

        search = SearchIndex(self.storage, self.llm, FakeEmbedder())
        self.manager = SessionManager(self.storage, self.llm, self.wiki, search=search)
        await self.manager._process_closed_session(1, self.session, transcribe_audio=False)

        indexed = {kind for kind, _ref, _part in self.storage.search_doc_versions(1)}
        self.assertEqual(indexed, {"summary", "transcript"})
        result = await search.search(1, "who owes us?", deep=True)
        self.assertIn("[00:00:05] Mira: Varric owes us.", result.docs[0].body)

    async def test_wiki_failure_does_not_fail_the_session(self) -> None:
        async def broken(*_args, **_kwargs):
            raise RuntimeError("extraction exploded")

        self.llm.extract_facts = broken
        artifacts = await self.manager._process_closed_session(1, self.session, transcribe_audio=False)
        self.assertEqual(artifacts.wiki_report.error, "extraction exploded")
        self.assertEqual(artifacts.session_notes_markdown, "Notes.")
        self.assertEqual(self.storage.get_session(self.session_id)["status"], "completed")

    async def test_narration_runs_last_with_pronunciations(self) -> None:
        self.llm.extractions = [extraction(new_entities=[{"name": "Varric", "type": "Character", "aliases": [], "short_description": ""}])]
        pippi = self.storage.create_entity(1, "Character", "Pippi")
        self.storage.set_entity_pronunciation(pippi, "pep-EE")
        manager, narrator = self._manager_with_narrator()
        self.llm.summarize_session = self._summary("**Pippi** sang.\n\nThe gate fell.")
        stale = self.session.base_dir / "recap.ogg"

        artifacts = await manager._process_closed_session(1, self.session, transcribe_audio=False)

        self.assertEqual(narrator.texts, ["pep-EE sang.\n\nThe gate fell."])
        self.assertEqual(narrator.extract_calls_before, 1, "after the wiki's LLM calls")
        self.assertEqual(narrator.status_before, "processing", "before the session is marked complete")
        self.assertEqual(artifacts.recap_audio_path, stale)
        self.assertEqual(artifacts.recap_audio_error, "")
        self.assertIn("**Pippi** sang.", artifacts.cinematic_summary_markdown, "the text keeps the real spelling")

    async def test_narration_failure_does_not_fail_the_session(self) -> None:
        manager, narrator = self._manager_with_narrator()
        narrator.error = RuntimeError("TTS unreachable")
        (self.session.base_dir / "recap.ogg").write_bytes(b"old")

        artifacts = await manager._process_closed_session(1, self.session, transcribe_audio=False)

        self.assertIsNone(artifacts.recap_audio_path)
        self.assertEqual(artifacts.recap_audio_error, "TTS unreachable")
        self.assertFalse((self.session.base_dir / "recap.ogg").exists(), "a stale recap is not kept")
        self.assertEqual(self.storage.get_session(self.session_id)["status"], "completed")

    async def test_disabled_narration_leaves_no_audio_and_no_error(self) -> None:
        manager, narrator = self._manager_with_narrator()
        narrator.enabled = False
        (self.session.base_dir / "recap.ogg").write_bytes(b"old")

        artifacts = await manager._process_closed_session(1, self.session, transcribe_audio=False)

        self.assertEqual(narrator.texts, [])
        self.assertIsNone(artifacts.recap_audio_path)
        self.assertEqual(artifacts.recap_audio_error, "")
        self.assertFalse((self.session.base_dir / "recap.ogg").exists())

    async def test_recap_session_finds_the_latest_processed_session(self) -> None:
        manager, _narrator = self._manager_with_narrator()
        with self.assertRaisesRegex(RuntimeError, "no processed session"):
            await manager.recap_session(1)
        await manager._process_closed_session(1, self.session, transcribe_audio=False)
        self.storage.create_session(1, 2, 3, "Next")  # recording: not processed yet

        number, path = await manager.recap_session(1)
        self.assertEqual((number, path), (1, self.session.base_dir / "recap.ogg"))
        self.assertEqual(await manager.recap_session(1, 1), (1, path))
        with self.assertRaisesRegex(RuntimeError, "no session #9"):
            await manager.recap_session(1, 9)
        path.unlink()
        with self.assertRaisesRegex(RuntimeError, "has no narrated recap"):
            await manager.recap_session(1)

    def _manager_with_narrator(self):
        test = self

        class FakeNarrator:
            enabled = True
            error: Exception | None = None

            def __init__(self) -> None:
                self.texts: list[str] = []

            def render(self, text: str, destination: Path) -> Path:
                self.extract_calls_before = len(test.llm.extract_calls)
                self.status_before = test.storage.get_session(test.session_id)["status"]
                if self.error:
                    raise self.error
                self.texts.append(text)
                destination.write_bytes(b"OggS")
                return destination

        self.storage.set_session_status(self.session_id, "processing")
        narrator = FakeNarrator()
        return SessionManager(self.storage, self.llm, self.wiki, narrator=narrator), narrator

    @staticmethod
    def _summary(recap: str):
        async def summarize(lines, note="", glossary=(), on_wait=None, background=""):
            return {"session_notes_markdown": "Notes.", "cinematic_summary_markdown": recap}

        return summarize

    def test_format_offset(self) -> None:
        self.assertEqual(format_offset(timedelta(hours=2, minutes=3, seconds=4)), "02:03:04")
        self.assertEqual(format_offset(timedelta(seconds=-3)), "00:00:00")


if __name__ == "__main__":
    unittest.main()
