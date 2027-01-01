"""serve/util/loglevel.py: the level of a log line, read from the marker its writer put on it."""
import unittest

from serve.util.loglevel import (
    EngineLine,
    LevelReader,
    engine_line,
    server_level,
    unstamp,
)


class EngineLines(unittest.TestCase):
    def test_an_area_line_is_info_by_default(self):
        line = engine_line("basalt generate: 42 tokens")
        self.assertEqual(line, EngineLine("basalt generate", "info", "42 tokens"))

    def test_a_warning_is_marked(self):
        line = engine_line("basalt server: warning: the cache is full")
        self.assertEqual(line.level, "warn")

    def test_a_legacy_error_has_no_area(self):
        line = engine_line("basalt error: the model is gone")
        self.assertEqual(line, EngineLine("basalt", "err", "the model is gone"))

    def test_a_plain_line_is_none(self):
        self.assertIsNone(engine_line("hello world"))

    def test_the_stamp_is_removed(self):
        line = unstamp("01-02 03:04:05 basalt generate: 42 tokens")
        self.assertEqual(engine_line(line).tag, "basalt generate")


class ServerLines(unittest.TestCase):
    def test_a_plain_server_line_is_info(self):
        self.assertEqual(server_level("[server] listening on :8080"), "info")

    def test_a_server_warning_is_warn(self):
        self.assertEqual(server_level("[server] warning: slow client"), "warn")

    def test_an_error_is_err(self):
        self.assertEqual(server_level("[server] error: bad json"), "err")

    def test_other_lines_are_none(self):
        self.assertIsNone(server_level("basalt generate: tokens"))


class TracebackLevels(unittest.TestCase):
    def test_a_traceback_is_error_until_the_exception_line(self):
        reader = LevelReader()
        self.assertEqual(reader.read("Traceback (most recent call last):"), "err")
        self.assertEqual(reader.read('  File "app.py", line 1'), "err")
        self.assertEqual(reader.read("RuntimeError: no engine"), "err")
        self.assertEqual(reader.read("[server] listening"), "info")

    def test_a_chained_exception_reopens_the_block(self):
        reader = LevelReader()
        reader.read("Traceback (most recent call last):")
        self.assertEqual(reader.read("The above exception was the direct cause"), "err")


if __name__ == "__main__":
    unittest.main()
