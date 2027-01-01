"""serve/engine/progress.py: the load bar's labels and shares, read through its pure pieces."""
import io
import unittest

from serve.engine.progress import LoadBars, start_last_line


class Key(unittest.TestCase):
    def test_a_card_is_renumbered_by_nvidia_smi(self):
        bars = LoadBars(out=io.StringIO(), gpus=[3])
        self.assertEqual(bars.key("cuda0"), "cuda3")

    def test_an_unmapped_card_keeps_its_name(self):
        bars = LoadBars(out=io.StringIO(), gpus=[0])
        self.assertEqual(bars.key("cuda1"), "cuda1")
        self.assertEqual(bars.key("ram"), "ram")

    def test_the_default_has_no_cards(self):
        self.assertEqual(LoadBars(out=io.StringIO()).gpus, [])


class StartLastLine(unittest.TestCase):
    def test_no_log_is_no_line(self):
        self.assertEqual(start_last_line(None, 0), "")

    def test_a_missing_log_is_no_line(self):
        self.assertEqual(start_last_line("/nonexistent/log", 0), "")

    def test_the_last_non_warning_line_is_taken(self):
        log = "01-01 23:01:00 basalt server: warning: warm\n01-01 23:01:01 basalt: READY\n"
        with open("lifeline_tmp.log", "w", encoding="utf-8") as f:
            f.write(log)
        try:
            self.assertEqual(start_last_line("lifeline_tmp.log", 0), "READY")
        finally:
            __import__("os").unlink("lifeline_tmp.log")


if __name__ == "__main__":
    unittest.main()
