"""serve/flag_table.py: the helpers that read a flags.toml entry at run time."""
import tempfile
import unittest
from pathlib import Path

from serve.flag_table import facts, help_blocks, load, spelling, takes_value


def write_table(text: str) -> Path:
    file = Path(tempfile.mkdtemp()) / "flags.toml"
    file.write_text(text, encoding="utf-8")
    return file


class Spelling(unittest.TestCase):
    def test_a_long_key_gains_its_dashes(self):
        self.assertEqual(spelling("max-new"), "--max-new")

    def test_a_short_option_is_its_own_key(self):
        self.assertEqual(spelling("-t"), "-t")


class EntryFacts(unittest.TestCase):
    def test_an_entry_without_a_flag_is_a_switch(self):
        self.assertEqual(facts({"help": "hi"}), {})
        self.assertFalse(takes_value({"help": "hi"}))

    def test_a_value_flag_takes_one(self):
        entry = {"flag": {"value": "N"}}
        self.assertTrue(takes_value(entry))

    def test_other_facts_are_kept(self):
        self.assertEqual(facts({"flag": {"eq": "off"}}), {"eq": "off"})


class HelpBlocks(unittest.TestCase):
    def test_a_plain_help_is_one_block(self):
        blocks = help_blocks("keep-alive", {"help": "Seconds to keep the engine warm"})
        self.assertEqual(blocks, [{"usage": "--keep-alive", "text": "Seconds to keep the engine warm"}])

    def test_a_value_goes_into_the_usage(self):
        blocks = help_blocks("slots", {"help": "How many", "flag": {"value": "N"}})
        self.assertEqual(blocks[0]["usage"], "--slots N")

    def test_no_help_is_no_blocks(self):
        self.assertEqual(help_blocks("quiet", {}), [])

    def test_a_structured_help_is_read_as_it_is(self):
        block = {"usage": "--x", "text": "t"}
        self.assertEqual(help_blocks("x", {"help": [block]}), [block])


class Load(unittest.TestCase):
    def test_the_table_is_read_in_its_order(self):
        path = write_table('[engine]\nslots = {help = "How many"}\n')
        table = load(path)
        self.assertEqual(list(table["engine"]), ["slots"])
        self.assertEqual(table["engine"]["slots"]["help"], "How many")


if __name__ == "__main__":
    unittest.main()
