"""Tool-call arguments keep what the model wrote, in every dialect: as valid JSON, by the declared schema, and the same
streamed as in the finished call."""
from __future__ import annotations

import json
import unittest

from serve.frontend import openai_to_messages
from serve.models import deepseek41 as ds, gemma4 as gemma, glm5next as glm, inkling2 as inkling, qwen4
from serve.output_parser import OutputParser


def tools(schema, **top):
    return [{"name": "w", "parameters": {"type": "object", "properties": {"k": schema}, **top}}]


def run(parser, text, step=None):
    """(the finished calls' arguments, the streamed argument text, the answer)."""
    events, step = [], step or len(text)
    for i in range(0, len(text), step):
        events += parser.feed(text[i:i + step])
    events += parser.finish()
    return ([e.call.arguments for e in events if e.kind == "tool_call"],
            "".join(e.text for e in events if e.kind == "tool_args"),
            "".join(e.text for e in events if e.kind == "content"))


def qwen_run(schema, value, **top):
    text = f"<tool_call>\n<function=w>\n<parameter=k>\n{value}\n</parameter>\n</function>\n</tool_call>"
    return run(OutputParser(thinking=False, tools=tools(schema, **top), stream_tools=True), text)


def glm_run(schema, value, **top):
    text = f"{glm.CALL}w{glm.KEY}k{glm.KEY_END}{glm.VALUE}{value}{glm.VALUE_END}{glm.CALL_END}"
    return run(glm.GlmParser(thinking=False, tools=tools(schema, **top), stream_tools=True), text)


def deepseek_run(schema, value, **top):
    text = (f'{ds.CALLS_START}\n{ds.INVOKE_START} name="w">\n{ds.PARAM_START} name="k" string="false">{value}'
            f"{ds.PARAM_END}\n{ds.INVOKE_END}\n{ds.CALLS_END}")
    return run(ds.DeepseekParser(thinking=False, tools=tools(schema, **top), stream_tools=True), text)


def reject(name):
    raise AssertionError(f"{name} is not JSON")


class References(unittest.TestCase):
    DEFS = {"E": {"type": "string", "enum": ["1", "2"]}, "S": {"type": "string"}, "a/b": {"type": "string"},
            "Loop": {"$ref": "#/$defs/Loop"}, "N": {"type": "integer"}}

    def test_a_string_behind_a_reference_stays_text(self):
        for name, dialect in (("qwen", qwen_run), ("glm", glm_run)):
            for schema, value in (({"$ref": "#/$defs/E"}, "1"), ({"$ref": "#/$defs/S"}, "true"),
                                  ({"$ref": "#/$defs/S"}, '{"a": 1}'), ({"$ref": "#/$defs/a~1b"}, "7"),
                                  ({"anyOf": [{"$ref": "#/$defs/S"}, {"type": "null"}]}, "123")):
                with self.subTest(dialect=name, schema=schema):
                    calls, args, _ = dialect(schema, value, **{"$defs": self.DEFS})
                    self.assertEqual(calls, [{"k": value}])
                    self.assertEqual(json.loads(args), {"k": value})

    def test_other_references_are_decoded_and_a_loop_ends(self):
        self.assertEqual(qwen_run({"$ref": "#/$defs/N"}, "5", **{"$defs": self.DEFS})[0], [{"k": 5}])
        for ref in ("#/$defs/Loop", "#/$defs/none", "https://example.com/s"):
            with self.subTest(ref=ref):
                self.assertEqual(len(qwen_run({"$ref": ref}, "5", **{"$defs": self.DEFS})[0]), 1)


class ValidJson(unittest.TestCase):
    DIALECTS = (("qwen", qwen_run), ("glm", glm_run), ("deepseek", deepseek_run))

    def test_half_a_surrogate_pair_can_be_sent(self):
        for name, dialect in self.DIALECTS:
            with self.subTest(dialect=name):
                calls, args, _ = dialect({"type": "object"}, '{"a": "x\\ud83dy", "b": "\\ud83d\\ude00"}')
                self.assertEqual(calls, [{"k": {"a": "x\ufffdy", "b": "\U0001f600"}}])
                args.encode()

    def test_what_json_has_no_number_for_stays_text(self):
        for name, dialect in self.DIALECTS:
            for value in ("NaN", "-Infinity", "1e999"):
                with self.subTest(dialect=name, value=value):
                    calls, args, _ = dialect({"type": "number"}, value)
                    self.assertEqual(calls, [{"k": value}])
                    json.loads(args, parse_constant=reject)


class Glm(unittest.TestCase):
    def test_a_string_keeps_its_newlines(self):
        self.assertEqual(glm_run({"type": "string"}, "\na\nb\n")[0], [{"k": "\na\nb\n"}])

    def test_nullable_and_boolean_schemas(self):
        self.assertEqual(glm_run({"type": ["string", "null"]}, "123")[0], [{"k": "123"}])
        self.assertEqual(glm_run(True, "5")[0], [{"k": 5}])

    def test_a_call_cut_by_the_token_limit_leaves_no_markup(self):
        parser = glm.GlmParser(thinking=False, tools=tools({}))
        self.assertEqual(run(parser, f"Hi.{glm.CALL}w{glm.KEY}k"), ([], "", "Hi."))


class Gemma(unittest.TestCase):
    def test_spaces_and_quoted_keys(self):
        for body, want in (("{k: 1, n: 2}", {"k": 1, "n": 2}), ('{"k":1}', {"k": 1}), ('{k:<|"|>a<|"|> }', {"k": "a"}),
                           ('{k:"\\u00e9x"}', {"k": "\u00e9x"})):
            for step in (None, 1, 3):
                with self.subTest(body=body, step=step):
                    parser = gemma.Gemma4Parser(thinking=False, tools=tools({}), stream_tools=True)
                    self.assertEqual(run(parser, f"{gemma.CALL}call:w{body}{gemma.CALL_END}", step)[0], [want])


class Inkling(unittest.TestCase):
    def test_a_raw_newline_in_a_string(self):
        text = inkling.HEADER + "w" + inkling.TOOL_JSON + '{"name":"w","args":{"k":"a\nb"}}' + inkling.END
        for step in (None, 1):
            with self.subTest(step=step):
                calls, args, _ = run(inkling.Inkling2Parser(tools=tools({"type": "string"})), text, step)
                self.assertEqual(calls, [{"k": "a\nb"}])
                self.assertEqual(json.loads(args), {"k": "a\nb"})


class Qwen4(unittest.TestCase):
    def test_the_stream_is_the_finished_call_without_a_parameter_close(self):
        text = (qwen4.MARK["<tool_call>"] + "\n<function=w>\n<parameter=k>\nls\n</function>\n" + qwen4.MARK["</tool_call>"])
        calls, args, _ = run(qwen4.Qwen4Parser(thinking=False, tools=tools({"type": "string"}), stream_tools=True), text)
        self.assertEqual([json.loads(args)], calls)


class History(unittest.TestCase):
    def test_arguments_that_cannot_be_read_go_to_the_template_as_written(self):
        for written in ('{"n": ' + "9" * 5000 + "}", '{"o": ' + "[" * 60000):
            messages, _, _ = openai_to_messages({"messages": [{"role": "user", "content": "x"}, {
                "role": "assistant", "content": None,
                "tool_calls": [{"id": "1", "type": "function", "function": {"name": "w", "arguments": written}}]}]})
            self.assertIn(written, repr(messages[1]))


if __name__ == "__main__":
    unittest.main()
