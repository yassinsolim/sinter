"""serve/output_parser.py: JsonPrefix reads a JSON value as it streams, keeping the safe prefix."""
import unittest

from serve.output_parser import JsonPrefix


def fed(text: str) -> JsonPrefix:
    reader = JsonPrefix()
    reader.feed(text)
    return reader


class JsonPrefixSafe(unittest.TestCase):
    def test_a_closed_value_is_its_own_prefix(self):
        reader = fed('{"a": "b"}')
        self.assertEqual(reader.safe, len('{"a": "b"}'))
        self.assertEqual(reader.state, "end")

    def test_a_cut_object_ends_after_its_key(self):
        reader = fed('{"a"')
        self.assertEqual(reader.safe, 1)
        self.assertEqual(reader.closer, "}")

    def test_a_cut_string_ends_inside_it(self):
        reader = fed('{"a": "b')
        self.assertEqual(reader.safe, 8)
        self.assertEqual(reader.closer, "\"}")

    def test_a_nested_value_closes_its_containers(self):
        reader = fed('{"a": [1,')
        self.assertEqual(reader.closer, "]}")

    def test_a_number_not_yet_ended_is_not_safe(self):
        reader = fed('{"a": 1')
        self.assertEqual(reader.safe, 1)

    def test_two_feeds_track_the_string_across_the_feed(self):
        reader = JsonPrefix()
        reader.feed('{"a": "')
        reader.feed("bcd")
        self.assertEqual(reader.safe, len('{"a": "bcd'))

    def test_a_bad_escape_stops_the_read(self):
        reader = fed('{"a": "x\\q')
        self.assertEqual(reader.state, "bad")


if __name__ == "__main__":
    unittest.main()
