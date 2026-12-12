from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

from scrollkeeper.models import Entity
from scrollkeeper.storage import MIGRATIONS, Storage
from scrollkeeper.wiki import CampaignWiki, speech_text, strip_markdown

from test_llm_summary import fake_settings


def entity(entity_id: int, name: str, pronunciation: str = "", aliases: list[str] | None = None) -> Entity:
    return Entity(entity_id, 1, "Character", name, aliases=aliases or [], pronunciation=pronunciation)


class PronunciationStorageTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.storage = Storage(Path(self._tmp.name))

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_migration_adds_an_empty_pronunciation_to_existing_entities(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            conn = sqlite3.connect(Path(tmp) / "scrollkeeper.db")
            conn.close()
            # Stop before the pronunciation migration, add an entity, then migrate the rest.
            storage = Storage(Path(tmp))
            with storage.connection() as conn:
                conn.execute("ALTER TABLE entities DROP COLUMN pronunciation")
                conn.execute(f"PRAGMA user_version = {len(MIGRATIONS) - 1}")
                conn.execute(
                    "INSERT INTO entities (campaign_id, type, canonical_name, name_norm, created_at, updated_at) "
                    "VALUES (1, 'Character', 'Pippi', 'pippi', 'now', 'now')"
                )
            storage = Storage(Path(tmp))
            with storage.connection() as conn:
                self.assertEqual(conn.execute("PRAGMA user_version").fetchone()[0], len(MIGRATIONS))
            self.assertEqual(storage.find_entities_by_name(1, "Pippi")[0].pronunciation, "")

    def test_set_and_clear(self) -> None:
        pippi = self.storage.create_entity(1, "Character", "Pippi")
        self.storage.set_entity_pronunciation(pippi, "  pep-EE ")
        self.assertEqual(self.storage.get_entity(1, pippi).pronunciation, "pep-EE")
        self.storage.set_entity_pronunciation(pippi, "")
        self.assertEqual(self.storage.get_entity(1, pippi).pronunciation, "")

    def test_rename_keeps_the_pronunciation(self) -> None:
        pippi = self.storage.create_entity(1, "Character", "Pippi")
        self.storage.set_entity_pronunciation(pippi, "pep-EE")
        self.storage.rename_entity(pippi, "Pippi Longstride")
        self.assertEqual(self.storage.get_entity(1, pippi).pronunciation, "pep-EE")

    def test_merge_keeps_the_targets_pronunciation(self) -> None:
        source = self.storage.create_entity(1, "Character", "Pipi")
        target = self.storage.create_entity(1, "Character", "Pippi")
        self.storage.set_entity_pronunciation(source, "PIP-ee")
        self.storage.set_entity_pronunciation(target, "pep-EE")
        self.storage.merge_entities(source, target)
        self.assertEqual(self.storage.get_entity(1, target).pronunciation, "pep-EE")

    def test_merge_takes_the_sources_pronunciation_when_the_target_has_none(self) -> None:
        source = self.storage.create_entity(1, "Character", "Pipi")
        target = self.storage.create_entity(1, "Character", "Pippi")
        self.storage.set_entity_pronunciation(source, "pep-EE")
        self.storage.merge_entities(source, target)
        self.assertEqual(self.storage.get_entity(1, target).pronunciation, "pep-EE")


class SpeechTextTests(unittest.TestCase):
    def test_canonical_names_and_aliases_are_respelled(self) -> None:
        entities = [entity(1, "Pippi", "pep-EE", aliases=["Pip"]), entity(2, "Kati", "KAH-tee")]
        self.assertEqual(
            speech_text(entities, "Pippi met kati. PIP waved."),
            "pep-EE met KAH-tee. pep-EE waved.",
        )

    def test_longest_name_wins(self) -> None:
        entities = [entity(1, "Ash", "ASH-uh"), entity(2, "Lady Ash", "LAY-dee AHSH")]
        self.assertEqual(speech_text(entities, "Lady Ash and Ash."), "LAY-dee AHSH and ASH-uh.")
        self.assertEqual(speech_text(entities, "Lady\nAsh"), "LAY-dee AHSH")

    def test_whole_words_only(self) -> None:
        entities = [entity(1, "Ash", "ASH-uh")]
        self.assertEqual(speech_text(entities, "Ashen ash-grey cash, Ash!"), "Ashen ash-grey cash, ASH-uh!")

    def test_possessives(self) -> None:
        entities = [entity(1, "Pippi", "pep-EE"), entity(2, "Varric’s Ledger", "VAIR-iks LEDGE-er")]
        self.assertEqual(
            speech_text(entities, "Pippi's sword, Pippi’s bow, Varric's Ledger."),
            "pep-EE's sword, pep-EE’s bow, VAIR-iks LEDGE-er.",
        )

    def test_markdown_is_stripped_first(self) -> None:
        entities = [entity(1, "Pippi", "pep-EE")]
        text = (
            "## The Road\n\n**Pippi** spoke to _[[Kati|Kati]]_ [F12].\n\n"
            "- See [the map](https://example.invalid)\n> `quiet`\n\n---\n"
        )
        self.assertEqual(speech_text(entities, text), "The Road\n\npep-EE spoke to Kati.\n\nSee the map\nquiet")

    def test_without_pronunciations_only_markdown_changes(self) -> None:
        self.assertEqual(speech_text([entity(1, "Pippi")], "*Pippi* rests."), "Pippi rests.")
        self.assertEqual(strip_markdown("1. first\n2. second"), "first\nsecond")


class CampaignSpeechTextTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.storage = Storage(Path(self._tmp.name))
        self.wiki = CampaignWiki(self.storage, None, fake_settings())

    def tearDown(self) -> None:
        self._tmp.cleanup()

    async def test_recap_uses_the_campaigns_pronunciations_only(self) -> None:
        pippi = self.storage.create_entity(1, "Character", "Pippi", aliases=["the Wren"])
        other = self.storage.create_entity(2, "Character", "Pippi")
        await self.wiki.set_pronunciation(1, self.storage.get_entity(1, pippi), "pep-EE")
        self.storage.set_entity_pronunciation(other, "PIP-ee")
        recap = "# Recap\n\n**Pippi** (the Wren) found Pippi's key."
        self.assertEqual(self.wiki.speech_text(1, recap), "Recap\n\npep-EE (pep-EE) found pep-EE's key.")
        self.assertEqual(self.wiki.speech_text(3, recap), "Recap\n\nPippi (the Wren) found Pippi's key.")

    async def test_entity_view_and_export_show_the_pronunciation(self) -> None:
        pippi = self.storage.create_entity(1, "Character", "Pippi")
        await self.wiki.set_pronunciation(1, self.storage.get_entity(1, pippi), "pep-EE")
        rendered = await self.wiki.render_entity(1, self.storage.get_entity(1, pippi))
        self.assertIn("Pronounced: pep-EE", rendered)
        self.storage.save_page(pippi, "Pippi sails.", [])
        exported = (self.wiki.export(1) / "Character" / "Pippi.md").read_text(encoding="utf-8")
        self.assertIn("# Pippi\n\nPronounced: pep-EE\n\nPippi sails.", exported)


if __name__ == "__main__":
    unittest.main()
