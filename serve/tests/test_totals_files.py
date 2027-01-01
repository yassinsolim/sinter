"""serve/totals.py: the lifetime counters, their pricing and their file format."""
import json
import tempfile
import unittest
from pathlib import Path

from serve.totals import (
    totals_add_saved,
    totals_cost,
    totals_load_file,
    totals_path_for_model,
    totals_path_of,
    totals_reset_file,
    totals_write_file,
)


class TotalsPaths(unittest.TestCase):
    def test_none_and_off_disable_persistence(self):
        self.assertIsNone(totals_path_of("none", "/x/config.yaml"))
        self.assertIsNone(totals_path_of("OFF", "/x/config.yaml"))

    def test_no_config_and_no_flag_is_nowhere(self):
        self.assertIsNone(totals_path_of(None, None))

    def test_the_file_lives_next_to_the_config(self):
        self.assertTrue(totals_path_of(None, "/srv/basalt.yaml").endswith("basalt.totals.json"))

    def test_a_model_slug_keeps_only_letters_digits_and_dots(self):
        path = totals_path_for_model(str(Path("/srv/basalt.totals.json")), "Qwen 3.8 FN!")
        self.assertTrue(path.replace("\\", "/").endswith("basalt.totals.qwen3.8fn.json"))


class TotalsFile(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.path = self.dir / "totals.json"

    def test_a_broken_file_is_a_first_start(self):
        self.path.write_text("not json", encoding="utf-8")
        self.assertEqual(totals_load_file(self.path), {})
        self.assertEqual(totals_load_file(self.path / "missing"), {})

    def test_a_non_object_file_is_a_first_start(self):
        self.path.write_text("[1, 2]", encoding="utf-8")
        self.assertEqual(totals_load_file(self.path), {})

    def test_a_round_trip_keeps_the_counts(self):
        totals_write_file(self.path, {"since": 100, "requests": 5, "prompt": 900})
        self.assertEqual(totals_load_file(self.path)["prompt"], 900)

    def test_a_reset_moves_the_file_aside(self):
        totals_write_file(self.path, {"since": 1, "requests": 2})
        prev = totals_reset_file(self.path)
        self.assertEqual(prev, self.path.with_suffix(".prev.json"))
        self.assertFalse(self.path.exists())

    def test_nothing_to_reset_is_none(self):
        self.assertIsNone(totals_reset_file(self.path / "missing.json"))


class TotalsAdd(unittest.TestCase):
    def test_saved_counts_add_up(self):
        totals = totals_add_saved({"requests": 2, "prompt": 10}, {"requests": 3, "prompt": 15})
        self.assertEqual(totals, {"requests": 5, "prompt": 25})

    def test_a_hand_edit_cannot_spoil_a_start(self):
        totals = totals_add_saved({"requests": 2}, {"requests": "many", "prompt": True})
        self.assertEqual(totals, {"requests": 2})

    def test_the_window_starts_when_the_file_says(self):
        totals = totals_add_saved({"since": 50}, {"since": 10, "requests": 1})
        self.assertEqual(totals["since"], 10)


class TotalsCost(unittest.TestCase):
    def test_a_plain_input_price_splits_the_cache(self):
        cost = totals_cost({"prompt": 1000, "reused": 400, "written": 100}, 2, 6)
        self.assertEqual(cost, (600 * 2 + 400 * 2 + 100 * 6) / 1e6)

    def test_the_cache_rates_override_the_input_rate(self):
        cost = totals_cost({"prompt": 1000, "reused": 400, "written": 0}, 2, 0, 1, 0.5)
        self.assertEqual(cost, (600 * 1 + 400 * 0.5) / 1e6)

    def test_reuse_above_the_prompt_is_ignored(self):
        self.assertEqual(totals_cost({"prompt": 10, "reused": 99, "written": 0}, 1), 10 / 1e6)


if __name__ == "__main__":
    unittest.main()
