"""serve/engine/mock.py: the scripted MockEngine that answers without a GPU."""
import unittest

from serve.engine.mock import MockEngine
from serve.util.text import IM_END


class FakeTokenizer:
    @staticmethod
    def encode(text, parse_special=False):
        return list(text.encode("utf-8"))


class MockEngineScripts(unittest.TestCase):
    def test_a_script_ends_with_its_end_of_turn_token(self):
        engine = MockEngine(FakeTokenizer(), "answer")
        end = FakeTokenizer.encode(IM_END, parse_special=True)
        self.assertEqual(list(engine.script), list(b"answer") + end)

    def test_a_list_of_scripts_runs_turn_by_turn(self):
        engine = MockEngine(FakeTokenizer(), ["first", "second"])
        tokens = list(engine.generate(b"prompt", 100, {}, __import__("threading").Event()))
        self.assertEqual(tokens, FakeTokenizer.encode("first") + FakeTokenizer.encode(IM_END, parse_special=True))

    def test_a_third_turn_repeats_the_last_script(self):
        engine = MockEngine(FakeTokenizer(), ["one", "two"])
        done = [list(engine.generate(b"p", 100, {}, __import__("threading").Event())) for _ in range(3)]
        end = FakeTokenizer.encode(IM_END, parse_special=True)
        self.assertEqual(done, [FakeTokenizer.encode("one") + end, FakeTokenizer.encode("two") + end,
                                FakeTokenizer.encode("two") + end])

    def test_a_cancel_ends_the_generation(self):
        engine = MockEngine(FakeTokenizer(), "abcdef")
        cancel = __import__("threading").Event()
        cancel.set()
        self.assertEqual(list(engine.generate(b"p", 100, {}, cancel)), [])

    def test_max_new_limits_the_reply(self):
        engine = MockEngine(FakeTokenizer(), "abcdef")
        tokens = list(engine.generate(b"p", 3, {}, __import__("threading").Event()))
        self.assertEqual(bytes(tokens), b"abc")

    def test_a_preempt_line_rises_its_count(self):
        engine = MockEngine(FakeTokenizer(), "x")
        engine.preempt(2)
        engine.preempt(2)
        self.assertEqual(engine.info["preemptions"], 2)
        self.assertEqual(engine.info["preempted"], 2)
        self.assertGreaterEqual(engine.preempts.seconds(), 0.0)


if __name__ == "__main__":
    unittest.main()
