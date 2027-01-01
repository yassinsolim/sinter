"""serve/util/console.py: the server's console lines in the compact key=value style."""
import io
import os
import unittest
from unittest import mock

from serve.util.console import tagged


def with_env(**env):
    class Case(unittest.TestCase):
        pass
    return Case


def fresh(**env):
    return mock.patch.dict(os.environ, env, clear=False)


class Tagged(unittest.TestCase):
    def test_a_label_is_padded_to_its_column(self):
        line = tagged("started", "the engine is up")
        self.assertEqual(line, "[server] started  the engine is up")
        self.assertLess(len("[server] started"), len(line))


class ColorOn(unittest.TestCase):
    def test_no_color_turns_the_terminal_plain(self):
        with fresh(NO_COLOR="1"):
            self.assertFalse(color_on())

    def test_term_dumb_stays_plain(self):
        with fresh(TERM="dumb"):
            self.assertFalse(color_on())

    def test_a_pipe_is_not_a_terminal(self):
        self.assertFalse(color_on(io.StringIO()))

    def test_truecolor_chooses_its_palette(self):
        with fresh(COLORTERM="truecolor"):
            from serve.util.console import palette
            self.assertTrue(palette()["ok"].startswith("\x1b[1;38;2;"))

    def test_a_plain_terminal_uses_the_short_codes(self):
        with fresh(COLORTERM=""):
            from serve.util.console import palette
            self.assertEqual(palette()["ok"], "\x1b[1;92m")


if __name__ == "__main__":
    unittest.main()
