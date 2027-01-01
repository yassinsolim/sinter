"""The JSON prefix reader that streams a tool call's arguments: where a cut-off can be closed.

    python3 -m unittest serve.tests.test_json_prefix
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from serve.output_parser import JsonPrefix  # noqa: E402


def read(text: str) -> JsonPrefix:
    p = JsonPrefix()
    p.feed(text)
    return p


class Prefix(unittest.TestCase):
    def test_an_object_cut_after_a_value_can_close(self):
        p = read('{"a": 1')
        self.assertEqual(p.safe, 1)
        self.assertEqual(p.closer, "}")

    def test_an_object_cut_in_a_string_can_close_inside_it(self):
        p = read('{"a": "hal')
        self.assertEqual(p.safe, 10)             # the last point inside the string: append `"}` to close
        self.assertEqual(p.closer, '"}')

    def test_after_the_string_the_object_closes_whole(self):
        p = read('{"a": "hal"}')
        self.assertEqual(p.state, "end")
        self.assertEqual((p.safe, p.closer), (12, ""))

    def test_a_dangling_key_cannot_close(self):
        p = read('{"a"')
        self.assertEqual(p.state, "colon")       # the key read, the colon not yet
        self.assertEqual((p.safe, p.closer), (1, "}"))   # still only the point after the opening brace
        self.assertEqual(read('{"a":').safe, 1)          # a value may still come, but none has

    def test_a_number_cut_is_not_whole(self):
        self.assertEqual((read("1").safe, read("1").closer), (0, ""))
        self.assertEqual(read("12.5").state, "word")
        p = read("true")
        self.assertEqual(p.state, "word")        # the literal's fate is open until a non-word character
        self.assertEqual(p.safe, 0)

    def test_escaped_quote_does_not_end_the_string(self):
        p = read('{"a": "x\\"')
        self.assertEqual(p.state, "string")
        self.assertEqual(p.closer, '"}')         # a quote still closes the string, then the object

    def test_a_unicode_escape_half_read_can_close_the_string_after_it(self):
        p = read('"a\\u0')
        self.assertEqual(p.state, "unicode")
        self.assertEqual(p.closer, '"')          # a quote escapes the half-read \u0 and closes the string

    def test_the_last_value_of_an_array_wholed(self):
        p = read('[1, 2, "z"')
        self.assertEqual(p.state, "after")
        self.assertEqual((p.safe, p.closer), (10, "]"))

    def test_nested_brackets(self):
        self.assertEqual(read('{"a": [1,').closer, "]}")

    def test_bad_json_reports_bad(self):
        self.assertEqual(read("{1: 2").state, "bad")     # an object key must be a string


if __name__ == "__main__":
    unittest.main()
