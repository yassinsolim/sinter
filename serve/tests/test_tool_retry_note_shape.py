"""The retry note's shape: truncation of a long tool list, an empty list and an unknown reason."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from serve.markup import tool_retry_note  # noqa: E402


class NoteShape(unittest.TestCase):
    def test_a_long_tool_list_is_truncated_with_a_count(self):
        note = tool_retry_note("rejected", ["no"], [f"tool{i}" for i in range(45)])
        self.assertIn("tool39", note)
        self.assertNotIn("tool40, ", note)
        self.assertIn("and 5 more", note)

    def test_no_declared_tools_still_leaves_a_readable_note(self):
        note = tool_retry_note("rejected", ["x"], [])
        self.assertIn("The tools you can call are:", note)
        self.assertIn("`x`", note)

    def test_an_unknown_reason_falls_back_to_unreadable(self):
        self.assertIn("not in a form that can be read", tool_retry_note("invented", [], ["bash"]))


if __name__ == "__main__":
    unittest.main()
