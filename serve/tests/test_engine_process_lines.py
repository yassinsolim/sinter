"""serve/engine/process_lines.py: the facts the engine's stdout lines carry."""
import unittest

from serve.engine.process_lines import (
    conversation_facts,
    engine_line,
    info_facts,
    info_kv_rooms,
)


class EngineLineEnds(unittest.TestCase):
    def test_a_crlf_line_ends_with_one_newline(self):
        self.assertEqual(engine_line("READY\r\n"), "READY\n")

    def test_a_plain_line_is_unchanged(self):
        self.assertEqual(engine_line("READY\n"), "READY\n")


class InfoFacts(unittest.TestCase):
    def test_key_value_words_become_a_dict(self):
        self.assertEqual(info_facts("INFO running=2 preempted=1"), {"running": 2, "preempted": 1})

    def test_a_negative_number_is_a_number(self):
        self.assertEqual(info_facts("INFO left=-3")["left"], -3)

    def test_a_word_without_a_value_keeps_an_empty_value(self):
        self.assertEqual(info_facts("INFO warm"), {"warm": ""})


class ConversationFacts(unittest.TestCase):
    def test_a_park_line_gives_its_figures(self):
        facts = conversation_facts("CONV parked=3 bytes=2048 evictions=0 refused=1")
        self.assertEqual(facts, {"parked": 3, "bytes": 2048, "evictions": 0, "refused": 1})

    def test_a_restore_line_carries_its_milliseconds(self):
        facts = conversation_facts("CONV parked=1 bytes=64 evictions=0 refused=0 restored=1 restored_ms=15")
        self.assertEqual(facts["restored_ms"], 15.0)


class KvRooms(unittest.TestCase):
    def test_a_room_word_is_split_into_its_parts(self):
        rooms = info_kv_rooms("INFO kv_room=a:4096:512")
        self.assertEqual(rooms, [("a", 4096, 512)])

    def test_a_word_that_is_not_a_room_is_skipped(self):
        self.assertEqual(info_kv_rooms("INFO running=1 kv_room=:4096:512"), [])


if __name__ == "__main__":
    unittest.main()
