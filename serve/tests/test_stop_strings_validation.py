"""The stop fields' validation rules: which field wins, what is dropped and what is a 400."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from serve.util.text import stop_strings  # noqa: E402


class StopStringsValidation(unittest.TestCase):
    def test_an_explicit_stop_field_is_read_and_stop_sequences_is_not(self):
        # a present stop (even an empty list) wins; stop_sequences is Anthropic's spelling, never a fallback
        self.assertEqual(stop_strings({"stop": "A", "stop_sequences": "B"}), ["A"])
        self.assertEqual(stop_strings({"stop": [], "stop_sequences": "B"}), [])

    def test_empties_are_dropped_after_the_count_check(self):
        self.assertEqual(stop_strings({"stop": ["a", "", "bb"]}), ["a", "bb"])
        with self.assertRaises(ValueError):
            stop_strings({"stop": ["a", "b", "c", "d", ""]})

    def test_a_string_stop_sequences_is_a_400(self):
        # the Anthropic API defines stop_sequences as an array; a string is not silently taken as one
        with self.assertRaises(ValueError):
            stop_strings({"stop_sequences": "END"})

    def test_non_string_entries_and_a_bad_type_are_a_400(self):
        with self.assertRaises(ValueError):
            stop_strings({"stop": ["a", 5]})
        with self.assertRaises(ValueError):
            stop_strings({"stop": 5})
        with self.assertRaises(ValueError):
            stop_strings({"stop_sequences": ["a", None]})

    def test_whitespace_stops_are_kept_and_deduplicated_by_the_matcher_not_here(self):
        self.assertEqual(stop_strings({"stop": [" ", "  "]}), [" ", "  "])
        self.assertEqual(stop_strings({"stop": ["x", "x"]}), ["x", "x"])

    def test_neither_field_means_no_stops(self):
        self.assertEqual(stop_strings({}), [])
        self.assertEqual(stop_strings({"stop": None, "stop_sequences": None}), [])
        self.assertEqual(stop_strings(None), [])


if __name__ == "__main__":
    unittest.main()
