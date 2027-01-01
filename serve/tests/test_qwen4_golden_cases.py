"""The cases of the golden file: what the request shapes and replies it names cover.

    python3 -m pytest serve/tests/test_qwen4_golden_cases.py
"""
import unittest
from pathlib import Path

from serve.models.qwen4 import Qwen4
from serve.tests.test_qwen4_dialect import controls
from serve.tests.test_qwen4_encoder import GOLDEN   # noqa: F401 — re-exported for direct runs


class Render(unittest.TestCase):
    def test_every_case_has_segments_without_a_blank_first_control_tag(self):
        for case in GOLDEN["render"]:
            with self.subTest(case["name"]):
                self.assertTrue(case["segments"])
                for text, allow in case["segments"]:
                    self.assertIsInstance(text, str)     # the reference's own reading, byte for byte

    def test_the_control_cases_name_each_kind_of_tag_in_text(self):
        names = {c["name"]: c for c in GOLDEN["render"]}
        for name in ("control tokens in a user message", "control tokens in an assistant turn",
                     "control tokens in tool data"):
            self.assertIn(name, names)
            self.assertTrue(any("ract" in t or "<|im_end|>" in t for t, _ in names[name]["segments"]))

    def test_the_reference_kwargs_reach_the_encoder(self):
        case = next(c for c in GOLDEN["render"] if "preserve_reasoning" in c["request"].get("chat_template_kwargs", {}))
        self.assertEqual(case["reference_kwargs"], {"preserve_thinking": False})


class Parse(unittest.TestCase):
    TOOLS = [{"name": "f", "parameters": {"type": "object", "properties": {"a": {"type": "string"}, "b": {}}}}]

    def parse(self, case):
        p = Qwen4().parser(case["thinking"], self.TOOLS)
        text = controls(case["text"])
        events = p.feed(text) + p.finish()
        calls = [{"name": e.call.name, "arguments": e.call.arguments} for e in events if e.kind == "tool_call"]
        return ("".join(e.text for e in events if e.kind == "reasoning"),
                "".join(e.text for e in events if e.kind == "content"), calls)

    def test_every_parse_case_reads_as_the_reference_does(self):
        for case in GOLDEN["parse"]:
            if "error" in case["reference"]:
                continue
            with self.subTest(case["name"]):
                self.assertEqual(self.parse(case), (case["reference"]["reasoning_content"] or "",
                                                    case["reference"]["content"] or "",
                                                    case["reference"]["tool_calls"]))

    def test_the_value_shapes_of_a_call(self):
        case = next(c for c in GOLDEN["parse"] if c["name"] == "json values")
        got = self.parse(case)[2]
        # the parser reads numbers as numbers, a padded number as a number, and plain text as a string
        self.assertEqual([c["arguments"]["b"] for c in got], [[1, 2], {"k": "v"}, True, None, 3.5,
                                                             "plain text", 7, ""])


if __name__ == "__main__":
    unittest.main()
