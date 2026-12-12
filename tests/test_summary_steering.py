"""Prompt steering for the summary and fact extraction (#41): campaign background, table rules,
the recap's fixed opening, per-call request options, index-line references, the Creature type."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scrollkeeper.config import Settings
from scrollkeeper.llm import RECAP_OPENING, LocalAIService, ensure_recap_opening, normalize_extraction_payload
from scrollkeeper.models import ENTITY_TYPES, Entity
from scrollkeeper.storage import Storage
from scrollkeeper.wiki import BACKGROUND_ENTITY_CHARS, CampaignWiki, format_summary_background, mention_counts

from test_llm_summary import ChatStubService, fake_settings, lines_with_gaps
from test_wiki import FakeLLM


class SummaryPromptTests(unittest.TestCase):
    def system_prompt(self, **kwargs) -> str:
        service = ChatStubService()
        service._summarize_session_sync(lines_with_gaps([0]), "", (), **kwargs)
        return service.requests[0][0][0]["content"]

    def test_prompt_carries_table_rules_notes_layout_and_recap_style(self) -> None:
        system = self.system_prompt()
        self.assertIn("`Dungeon Master`", system)
        self.assertIn("a joke about something is not a description of it", system)
        for heading in ("Session Overview", "Party Status at Start", "Losses & Costs", "Decisions", "Open Threads"):
            self.assertIn(f"`## {heading}`", system)
        self.assertIn(f'Begin with exactly "{RECAP_OPENING}"', system)
        self.assertIn("third person and past tense", system)
        self.assertIn("Use a game number (a\nroll, damage, hit points, a spell level) only when it is dramatic", system)
        self.assertIn("Quote dialogue only if someone actually said it", system)
        self.assertNotIn("Background, from earlier sessions", system)

    def test_background_is_labelled_as_context_only(self) -> None:
        system = self.system_prompt(background="Player characters:\n- Mira: a halfling bard")
        self.assertIn("Background, from earlier sessions and the campaign wiki (context only):", system)
        self.assertIn("- Mira: a halfling bard", system)
        self.assertIn("Narrate and note only what happens in this session's transcript.", system)

    def test_background_counts_against_the_transcript_budget(self) -> None:
        service = LocalAIService(fake_settings())
        plain = service._summary_budget_chars(service._build_summary_instructions())
        with_background = service._summary_budget_chars(service._build_summary_instructions((), "x" * 9000))
        self.assertGreaterEqual(plain - with_background, 9000)


class RecapOpeningTests(unittest.TestCase):
    def test_opening_is_added_once(self) -> None:
        self.assertEqual(ensure_recap_opening("The gate fell."), f"{RECAP_OPENING} the gate fell.")
        self.assertEqual(ensure_recap_opening("Mira ran."), f"{RECAP_OPENING} Mira ran.")
        kept = f"{RECAP_OPENING} the gate fell."
        self.assertEqual(ensure_recap_opening(kept), kept)
        self.assertEqual(ensure_recap_opening(""), "")

    def test_summary_recap_always_has_the_opening(self) -> None:
        service = ChatStubService(
            [{"session_notes_markdown": "Notes.", "cinematic_summary_markdown": "Steel rang against stone."}]
        )
        payload = service._summarize_session_sync(lines_with_gaps([0]))
        self.assertTrue(payload["cinematic_summary_markdown"].startswith(RECAP_OPENING))


class ExtractionPromptTests(unittest.TestCase):
    def extraction_prompt(self, **settings) -> str:
        service = ChatStubService(
            [{"new_entities": [], "facts": [], "alias_updates": [], "name_reveals": []}], **settings
        )
        service._extract_facts_sync("(none)", "# Transcript\n\n[00:00:01] A: hi\n")
        return service.requests[0][0][0]["content"]

    def test_table_rules_creature_guidance_and_operator_append(self) -> None:
        system = self.extraction_prompt(extraction_prompt_append="Ignore talk about pizza.")
        self.assertIn("stays a guess until the game master confirms it", system)
        self.assertIn("A Creature is a monster, beast or other creature", system)
        self.assertIn("Additional project instructions:\nIgnore talk about pizza.", system)
        self.assertNotIn("Additional project instructions", self.extraction_prompt())

    def test_creature_is_an_entity_type(self) -> None:
        self.assertIn("Creature", ENTITY_TYPES)


class IndexLineTests(unittest.TestCase):
    def test_index_lines_become_ids_and_never_names(self) -> None:
        payload = normalize_extraction_payload(
            {
                "new_entities": [
                    {"name": "#9 [Character] Mira", "type": "Character", "aliases": [], "short_description": ""},
                    {
                        "name": "Old Varric",
                        "type": "Character",
                        "aliases": ["#4 [Character] Varric Thane", "Varric"],
                        "short_description": "",
                    },
                ],
                "facts": [{"entity": "#4 [Character] Varric Thane (aka Varric)", "text": "Owes us.", "timestamp": ""}],
                "alias_updates": [
                    {"entity": "#4 [Character] Varric Thane", "alias": "the Dockmaster"},
                    {"entity": "#4", "alias": "#4 [Character] Varric Thane"},
                ],
                "name_reveals": [{"entity": "#8", "name": "#8 [Character] The Harbour Master"}],
            }
        )
        self.assertEqual([e["name"] for e in payload["new_entities"]], ["Old Varric"])
        self.assertEqual(payload["new_entities"][0]["aliases"], ["Varric"])
        self.assertEqual(payload["facts"][0]["entity"], "#4")
        self.assertEqual(payload["alias_updates"], [{"entity": "#4", "alias": "the Dockmaster"}])
        self.assertEqual(payload["name_reveals"], [])

    def test_storage_refuses_an_index_line_alias(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            storage = Storage(Path(tmp))
            entity_id = storage.create_entity(1, "Character", "Varric Thane", aliases=["#4 [Character] Varric Thane"])
            self.assertFalse(storage.add_alias(entity_id, "#4 [Character] Varric Thane (aka Varric)"))
            self.assertTrue(storage.add_alias(entity_id, "Varric"))
            self.assertEqual(storage.get_entity(1, entity_id).aliases, ["Varric"])


class CallKindTests(unittest.TestCase):
    def _response(self, content: str):
        class Response:
            def raise_for_status(self) -> None:
                return None

            def json(self) -> dict:
                return {"choices": [{"message": {"content": content}}]}

        return Response()

    def test_kind_options_override_the_shared_extra_body(self) -> None:
        service = LocalAIService(
            fake_settings(
                llm_extra_body={"reasoning_effort": "high", "temperature": 0.6},
                llm_extra_body_by_kind={"wiki_page": {"reasoning_effort": "low"}},
            )
        )
        page = '{"short_description": "s", "markdown": "m", "status": ""}'
        with patch("scrollkeeper.llm.requests.post", return_value=self._response(page)) as post:
            service._rewrite_page_sync("[Character] A", "", "", "")
        self.assertEqual(post.call_args.kwargs["json"]["reasoning_effort"], "low")
        self.assertEqual(post.call_args.kwargs["json"]["temperature"], 0.6)

        empty = '{"new_entities": [], "facts": [], "alias_updates": [], "name_reveals": []}'
        with patch("scrollkeeper.llm.requests.post", return_value=self._response(empty)) as post:
            service._extract_facts_sync("(none)", "[00:00:01] A: hi")
        self.assertEqual(post.call_args.kwargs["json"]["reasoning_effort"], "high")

    def test_setting_is_parsed_and_checked(self) -> None:
        base = {
            "SCROLLKEEPER_DATA_DIR": tempfile.gettempdir(),
            "SCROLLKEEPER_EXTRACTION_PROMPT_APPEND": " Ignore pizza. ",
        }
        good = {**base, "SCROLLKEEPER_LLM_EXTRA_BODY_BY_KIND": '{"wiki_page": {"reasoning_effort": "low"}}'}
        with patch.dict(os.environ, good, clear=False), patch("scrollkeeper.config.load_dotenv"):
            settings = Settings.load()
        self.assertEqual(settings.llm_extra_body_by_kind, {"wiki_page": {"reasoning_effort": "low"}})
        self.assertEqual(settings.extraction_prompt_append, "Ignore pizza.")
        self.assertEqual(settings.summary_background_entity_chars, 20000)
        with patch.dict(os.environ, {**base, "SCROLLKEEPER_SUMMARY_BACKGROUND_ENTITY_CHARS": "50000"}, clear=False), patch(
            "scrollkeeper.config.load_dotenv"
        ):
            self.assertEqual(Settings.load().summary_background_entity_chars, 50000)
        bad = {**base, "SCROLLKEEPER_LLM_EXTRA_BODY_BY_KIND": '{"wiki_page": "low"}'}
        with patch.dict(os.environ, bad, clear=False), patch("scrollkeeper.config.load_dotenv"):
            with self.assertRaises(RuntimeError):
                Settings.load()


class BackgroundTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.storage = Storage(Path(self._tmp.name))
        self.wiki = CampaignWiki(self.storage, FakeLLM(), fake_settings())

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def summarized_session(self, recap: str) -> int:
        session_id = self.storage.create_session(1, 2, 3, "Session")
        path = self.storage.sessions_dir / str(session_id) / "summary.md"
        path.parent.mkdir(parents=True)
        path.write_text(f"# Session Notes\n\nNotes.\n\n# Cinematic Summary\n\n{recap}\n", encoding="utf-8")
        self.storage.finalize_session(session_id, "", str(path))
        return session_id

    def test_previous_recap_pc_cards_and_mentioned_entities(self) -> None:
        self.summarized_session("An older recap.")
        self.summarized_session("The tide rose over Saltmere.")
        current = self.storage.create_session(1, 2, 3, "Current")
        self.summarized_session("A later session's recap.")
        self.storage.register_character(1, 55, "Mira")
        mira = self.storage.create_entity(1, "Character", "Mira", short_description="Halfling bard of the party")
        fact = self.storage.add_fact(1, mira, "Plays the lute.", "observed")
        self.storage.save_page(mira, f"A halfling bard from Gullhaven [F{fact}].\n\n## History\n\n- Things.", [fact])
        self.storage.create_entity(1, "Creature", "Bramble", short_description="Mira's summoned hound")
        self.storage.create_entity(1, "Location", "Saltmere", short_description="A drowned town")

        background = self.wiki.summary_background(1, current, "Mira: Bramble, fetch!")

        self.assertIn("Previous session's recap:\nSession 2", background)
        self.assertIn("The tide rose over Saltmere.", background)
        self.assertNotIn("older", background)
        self.assertNotIn("later", background)
        self.assertIn("- Mira: Halfling bard of the party A halfling bard from Gullhaven.", background)
        self.assertNotIn("[F", background)
        self.assertIn("- [Creature] Bramble: Mira's summoned hound", background)
        self.assertNotIn("[Location] Saltmere", background, "not named in this transcript")

    def test_most_mentioned_entities_survive_the_cap(self) -> None:
        current = self.storage.create_session(1, 2, 3, "Current")
        description = "d" * 190
        filler = [f"Aaron{i:03d}" for i in range(120)]  # sort before "Zora" by type and name
        for name in filler:
            self.storage.create_entity(1, "Character", name, short_description=description)
        self.storage.create_entity(1, "Location", "Zora Keep", short_description="The fortress at the heart of it all")
        transcript = " ".join(filler) + " Zora Keep. We reach Zora Keep's gate. Zora Keep burns."

        background = self.wiki.summary_background(1, current, transcript)

        self.assertIn("[Location] Zora Keep: The fortress", background)
        self.assertLess(background.count("Aaron"), 120, "the cap still applies")

    def test_entity_cap_comes_from_the_setting(self) -> None:
        current = self.storage.create_session(1, 2, 3, "Current")
        for name in ("Alder", "Birch", "Cedar"):
            self.storage.create_entity(1, "Location", name, short_description="A grove of old trees")
        transcript = "Alder Birch Cedar Cedar Cedar"
        wiki = CampaignWiki(self.storage, FakeLLM(), fake_settings(summary_background_entity_chars=45))
        with self.assertLogs("scrollkeeper.wiki", "WARNING") as logs:
            background = wiki.summary_background(1, current, transcript)
        self.assertIn("Cedar", background)
        self.assertNotIn("Alder", background)
        self.assertIn("2 more entity lines left out", logs.output[0])
        none = CampaignWiki(self.storage, FakeLLM(), fake_settings(summary_background_entity_chars=0))
        self.assertNotIn("Cedar", none.summary_background(1, current, transcript))

    def test_mention_counts(self) -> None:
        varric = Entity(1, 1, "Character", "Varric Thane", aliases=["Varric"])
        bramble = Entity(2, 1, "Creature", "Bramble")
        counts = mention_counts([varric, bramble], "Varric's ledger. Varric Thane paid. Bramblewood is not a mention.")
        self.assertEqual(counts, {1: 3, 2: 0})

    def test_empty_campaign_has_no_background(self) -> None:
        current = self.storage.create_session(1, 2, 3, "First")
        self.assertEqual(self.wiki.summary_background(1, current, "Hello."), "")

    def test_long_parts_are_capped(self) -> None:
        recap = "Session 3:\n" + "\n\n".join(["word " * 200] * 10)
        entities = [Entity(i, 1, "Character", f"Name{i}", short_description="d" * 200) for i in range(100)]
        text = format_summary_background(recap, [("Mira", "x " * 600, "")], entities)
        self.assertLess(len(text), len(recap) + 600 + BACKGROUND_ENTITY_CHARS + 500)
        self.assertIn("[...]", text)


if __name__ == "__main__":
    unittest.main()
