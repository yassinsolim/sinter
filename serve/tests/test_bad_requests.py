"""A malformed request is answered with a 400 in the API's own form, and never spoils what another client reads."""
from __future__ import annotations

import http.client
import json
import unittest
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.util.text import ByteTokenizer

TEMPLATE = ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja")
HI = [{"role": "user", "content": "hi"}]
HUGE = "1" + "0" * 400                 # an integer no float holds


def nested(levels: int) -> dict:
    schema: dict = {"type": "string"}
    for _ in range(levels):
        schema = {"type": "object", "properties": {"a": schema}}
    return schema


class BadRequests(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.engine = MockEngine(tok, "Thought.</think>\n\nHello.", max_context=16384)
        self.httpd = serve(Service(self.engine, tok, TEMPLATE, "basalt"), port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def request(self, method: str, path: str, body=None) -> tuple[int, bytes]:
        c = http.client.HTTPConnection(*self.httpd.server_address[:2], timeout=20)
        self.addCleanup(c.close)
        c.request(method, path, body, {"Content-Type": "application/json"})
        r = c.getresponse()
        return r.status, r.read()

    def post(self, path: str, body: dict) -> tuple[int, dict]:
        status, reply = self.request("POST", path, json.dumps(body))
        return status, json.loads(reply)

    def test_a_body_nested_too_deeply(self):
        for path in ("/v1/chat/completions", "/v1/messages", "/v1/responses", "/v1/completions", "/tokenize"):
            with self.subTest(path=path):
                status, reply = self.request("POST", path, b"[" * 200000)
                self.assertEqual(status, 400, reply)
                self.assertIn("nested too deeply", json.loads(reply)["error"]["message"])

    def test_a_tool_schema_nested_too_deeply(self):
        status, reply = self.post("/v1/chat/completions", {"messages": HI, "max_tokens": 4, "tools": [
            {"type": "function", "function": {"name": "w", "parameters": nested(300)}}]})
        self.assertEqual(status, 400, reply)

    def test_numbers_out_of_range(self):
        cases = (("/v1/chat/completions", '{"messages": [{"role": "user", "content": "hi"}], "thinking_temperature": ' + HUGE + "}"),
                 ("/api/v1/generate", '{"prompt": "hi", "max_length": [1]}'),
                 ("/api/v1/generate", '{"prompt": "hi", "max_length": 1e999}'),
                 ("/v1/messages", '{"max_tokens": 4, "messages": [{"role": "user", "content": "hi"}], '
                                  '"thinking": {"type": "enabled", "budget_tokens": 1e999}}'),
                 ("/api/pricing", '{"cost_input_per_million": ' + HUGE + "}"))
        for path, body in cases:
            with self.subTest(path=path, body=body[:80]):
                status, reply = self.request("POST", path, body)
                self.assertEqual(status, 400, reply)

    def test_an_unusable_dynatemp_range_is_ignored(self):
        body = '{"prompt": "hi", "max_length": 4, "dynatemp_range": ' + HUGE + "}"
        self.assertEqual(self.request("POST", "/api/v1/generate", body)[0], 200)

    def test_the_messages_api_answers_in_its_own_error_form(self):
        status, reply = self.post("/v1/messages", {"messages": [], "max_tokens": 5})
        self.assertEqual((status, reply["type"], reply["error"]["type"]), (400, "error", "invalid_request_error"))
        status, reply = self.post("/v1/chat/completions", {"messages": []})
        self.assertEqual(status, 400)
        self.assertNotIn("type", reply)

    def test_audio_is_refused_not_dropped(self):
        audio = {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}
        image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
        for path in ("/v1/chat/completions", "/v1/messages"):
            for content in ([{"type": "text", "text": "What is said?"}, audio], [audio], [image, audio]):
                with self.subTest(path=path, parts=len(content)):
                    status, reply = self.post(path, {"max_tokens": 4, "messages": [{"role": "user", "content": content}]})
                    self.assertEqual(status, 400, reply)
                    self.assertIn("'input_audio' are not supported", reply["error"]["message"])
        self.assertEqual(self.engine.requests, [])

    def test_a_lone_surrogate_leaves_the_monitor_readable(self):
        self.post("/v1/chat/completions", {"model": "\ud800", "messages": HI, "max_tokens": 4})
        self.post("/v1/chat/completions", {"messages": HI, "max_tokens": 4, "response_format": {"type": "\ud800"}})
        status, reply = self.request("GET", "/api/monitor")
        self.assertEqual(status, 200)
        json.loads(reply)

    def test_a_lone_surrogate_in_metadata_does_not_lose_the_reply(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                status, reply = self.request("POST", "/v1/responses", json.dumps(
                    {"input": "hi", "metadata": {"a": "\ud83d"}, "stream": stream}))
                self.assertEqual(status, 200, reply)
                self.assertIn(b"Hello.", reply)
                self.assertNotIn(b"surrogates not allowed", reply)


if __name__ == "__main__":
    unittest.main()
