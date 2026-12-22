"""The `thinking_temperature` request key: the GEN line carries think_temp and think_close only as a pair, and the server
names the close where it is one token."""
from __future__ import annotations

import json
import sys
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.config import checked_sampling  # noqa: E402
from serve.engine.mock import MockEngine  # noqa: E402
from serve.engine.process import ProcessEngine  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402


class ThinkTokenizer(ByteTokenizer):
    SPECIALS = [*ByteTokenizer.SPECIALS, "</think>"]
    ALWAYS = ("</think>",)


class ThinkingTemperatureKeys(unittest.TestCase):
    def keys(self, sampling):
        return ProcessEngine.sampling_keys(sampling).split()

    def test_pair_is_emitted(self):
        self.assertEqual(self.keys({"temperature": 0.6, "thinking_temperature": 0.9, "think_close": 100}),
                         ["temperature=0.6", "think_temp=0.9", "think_close=100"])

    def test_zero_thinking_temperature_is_a_value(self):
        # 0 is a real thinking temperature (greedy thinking), not a missing field
        self.assertIn("think_temp=0.0", self.keys({"thinking_temperature": 0, "think_close": 7}))

    def test_negative_or_missing_disables(self):
        self.assertNotIn("think_temp", self.keys({"thinking_temperature": -1, "think_close": 7}))
        self.assertNotIn("think_temp", self.keys({"thinking_temperature": 0.9}))
        self.assertNotIn("think_close", self.keys({"thinking_temperature": 0.9}))

    def test_out_of_range_is_refused(self):
        with self.assertRaises(ValueError):
            checked_sampling({"thinking_temperature": -1})
        checked_sampling({"thinking_temperature": 0})
        checked_sampling({"thinking_temperature": 0.9})

    def test_no_thinking_field_is_absent(self):
        self.assertEqual(self.keys({"temperature": 0.7}), ["temperature=0.7"])

    def test_the_server_names_the_close(self):
        for tok, named in ((ThinkTokenizer(), True), (ByteTokenizer(), False)):
            with self.subTest(one_token=named):
                engine = MockEngine(tok, "Thought.</think>\n\nHello.", max_context=16384)
                template = ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja")
                httpd = serve(Service(engine, tok, template, "basalt"), port=0)
                self.addCleanup(httpd.server_close)
                self.addCleanup(httpd.shutdown)
                body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4, "thinking_temperature": 0.9}
                with urllib.request.urlopen(urllib.request.Request(
                        f"http://127.0.0.1:{httpd.server_address[1]}/v1/chat/completions", json.dumps(body).encode(),
                        {"Content-Type": "application/json"}), timeout=20) as r:
                    r.read()
                keys = self.keys(engine.requests[0][1])
                self.assertEqual("think_temp=0.9" in keys, named, keys)
                if named:
                    self.assertIn(f"think_close={tok.encode('</think>')[0]}", keys)


if __name__ == "__main__":
    unittest.main()