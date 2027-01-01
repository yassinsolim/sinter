"""serve/markup.py: tool-call markup in an answer that never became a call."""
import unittest

from serve.frontend import CALL_END, CALL_START, FUNC_END, FUNC_START
from serve.markup import dead_markup_tail, markup_names, tool_retry_note


class MarkupNames(unittest.TestCase):
    def test_names_in_function_openers(self):
        text = '<function=reader>\n<parameter=url>/x</parameter>\n</function>'
        self.assertEqual(markup_names(text), ["reader"])

    def test_untouched_text_has_no_names(self):
        self.assertEqual(markup_names("plain text, no calls"), [])


class DeadMarkupTail(unittest.TestCase):
    def test_a_complete_block_with_text_after_it_is_none(self):
        text = f"{CALL_START}\n{FUNC_START}reader>\n{FUNC_END}{CALL_END}\nmore"
        self.assertIsNone(dead_markup_tail(text))

    def test_a_markup_run_closed_by_the_parser_is_reported(self):
        # The block closed but the parser read no call: the server can write the reply's end again
        text = f"{CALL_START}\n{FUNC_START}reader>\n<parameter=url>/x</parameter>\n{FUNC_END}{CALL_END}"
        self.assertEqual(dead_markup_tail(text), (0, "unreadable"))

    def test_a_block_cut_off_before_its_end(self):
        text = f"{CALL_START}\n{FUNC_START}reader>\n<parameter=url"
        self.assertEqual(dead_markup_tail(text), (0, "cut_off"))

    def test_a_block_inside_an_open_fence_is_reported_as_fence(self):
        text = "Example:\n```xml\n" + f"{CALL_START}\n{FUNC_START}reader>\n{FUNC_END}"
        self.assertEqual(dead_markup_tail(text), (16, "fence"))

    def test_plain_text_has_no_tail(self):
        self.assertIsNone(dead_markup_tail("the answer is 42"))


class ToolRetryNote(unittest.TestCase):
    def test_a_rejected_note_names_the_unknown_tool(self):
        note = tool_retry_note("rejected", ["no_such_tool"], ["reader"])
        self.assertIn("`no_such_tool`", note)
        self.assertIn("not one of the tools", note)
        self.assertIn("reader", note)

    def test_a_fence_note_says_why(self):
        note = tool_retry_note("fence", [], ["reader"])
        self.assertIn("code fence", note)

    def test_a_long_declared_list_is_shortened(self):
        note = tool_retry_note("rejected", [], [f"tool{n}" for n in range(45)])
        self.assertIn("5 more", note)


if __name__ == "__main__":
    unittest.main()
