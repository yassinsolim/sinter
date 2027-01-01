"""The thinking watch and a pass's sampling, on their own: `serve/service_think` without a service.

    python3 -m unittest serve.tests.test_service_think
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from serve.service_think import ThinkWatch, phase_sampling  # noqa: E402


class PhaseSampling(unittest.TestCase):
    def test_a_thinking_temperature_applies_only_inside_the_block(self):
        s, thinking = phase_sampling({"temperature": 0.8, "thinking_temperature": 0.3}, True, True)
        self.assertTrue(thinking)
        self.assertEqual(s["temperature"], 0.3)
        s, thinking = phase_sampling({"temperature": 0.8, "thinking_temperature": 0.3}, True, False)
        self.assertFalse(thinking)
        self.assertEqual(s["temperature"], 0.8)     # the answer's temperature
        self.assertNotIn("thinking_temperature", s)

    def test_a_negative_thinking_temperature_is_off(self):
        s, thinking = phase_sampling({"temperature": 0.8, "thinking_temperature": -1}, True, True)
        self.assertFalse(thinking)
        self.assertEqual(s["temperature"], 0.8)

    def test_a_bool_thinking_temperature_is_not_a_temperature(self):
        s, thinking = phase_sampling({"thinking_temperature": True}, True, True)
        self.assertFalse(thinking)

    def test_the_keys_are_removed_for_a_plain_pass(self):
        s, _ = phase_sampling({"temperature": 1.0, "thinking_temperature": 0.5}, True, False)
        self.assertEqual(s, {"temperature": 1.0})
        s, _ = phase_sampling({"think_close": "</think>"}, False, False)
        self.assertEqual(s, {})

    def test_no_thinking_keys_no_change(self):
        s, thinking = phase_sampling({"top_p": 0.9}, True, True)
        self.assertFalse(thinking)
        self.assertEqual(s, {"top_p": 0.9})


class Watch(unittest.TestCase):
    def test_one_token_repeated_ten_times_counts_ten(self):
        w = ThinkWatch()
        for _ in range(10):
            w.token("x", True)
        self.assertEqual(w.run_n, 10)           # service.py wraps the pass when run_n >= thinking_loop_tokens
        self.assertEqual(w.run_id, "x")

    def test_the_watch_completes_blocks_at_max_codeblocks(self):
        w = ThinkWatch()
        w.stagnated("code```", True, 2)          # fences 1
        w.stagnated("```", True, 2)              # fences 2: one block, max 2 not yet reached
        self.assertEqual(w.stagnated("", True, 2), "")
        w.stagnated("`````", True, 2)            # 5 backticks: one fence plus a 2-backtick carry
        self.assertEqual(w.carry, "``")
        self.assertEqual(w.stagnated("```", True, 2), "completed 2 code blocks")

    def test_a_new_token_resets_the_count(self):
        w = ThinkWatch()
        for t in "xyxyxyxyx":
            w.token(t, True)
        self.assertEqual(w.stagnated("", True, 0), "")

    def test_reasoning_false_resets_the_run(self):
        w = ThinkWatch()
        for _ in range(5):
            w.token("x", True)
        w.token("x", False)
        self.assertEqual(w.stagnated("", False, 0), "")
        for _ in range(4):
            w.token("x", True)
        self.assertEqual(w.stagnated("", True, 0), "")   # four only

    def test_codeblocks_count_across_token_boundaries(self):
        w = ThinkWatch()
        w.stagnated("code```", True, 2)          # one fence
        self.assertEqual(w.carry, "")
        self.assertEqual(w.fences, 1)
        w.stagnated("``` rest", True, 2)         # the piece's own fence, read whole
        self.assertEqual(w.fences, 2)
        w.stagnated("```", True, 2)              # fences 3: odd, still open
        self.assertEqual(w.fences, 3)
        w.stagnated("```", True, 2)              # fences 4
        self.assertEqual(w.fences, 4)

    def test_an_odd_fence_waits_for_its_closer(self):
        w = ThinkWatch()
        w.stagnated("```start", True, 1)
        self.assertEqual(w.stagnated("", True, 1), "")   # the block is still open
        self.assertEqual(w.stagnated("```", True, 1), "completed 1 code blocks")

    def test_text_outside_the_thinking_resets_the_fences(self):
        w = ThinkWatch()
        w.stagnated("```", True, 1)
        w.stagnated("plain", False, 1)
        self.assertEqual(w.fences, 0)

    def test_zero_max_codeblocks_never_stalls(self):
        w = ThinkWatch()
        self.assertEqual(w.stagnated("``````", True, 0), "")
