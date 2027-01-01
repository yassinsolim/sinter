"""serve/handler_body.py: the request body's helpers (_checked_max_tokens, _clean_log_token, _size_text)."""
import unittest

from serve.handler_body import BadBody, _checked_max_tokens, _clean_log_token, _size_text


class CheckedMaxTokens(unittest.TestCase):
    def test_max_completion_tokens_beats_max_tokens(self):
        self.assertEqual(_checked_max_tokens({"max_tokens": 3, "max_completion_tokens": 9},
                                             "max_completion_tokens", "max_tokens"), 9)

    def test_zero_and_minus_one_mean_the_rest_of_the_context(self):
        self.assertEqual(_checked_max_tokens({"max_tokens": -1}, "max_tokens"), 0)
        self.assertEqual(_checked_max_tokens({"max_tokens": 0}, "max_tokens"), 0)

    def test_a_bool_is_not_a_size(self):
        with self.assertRaises(ValueError) as ctx:
            _checked_max_tokens({"max_tokens": True}, "max_tokens")
        self.assertIn("expected an integer", str(ctx.exception))

    def test_a_negative_number_other_than_minus_one_is_refused(self):
        with self.assertRaises(ValueError):
            _checked_max_tokens({"max_tokens": -2}, "max_tokens")

    def test_an_absent_body_is_zero(self):
        self.assertEqual(_checked_max_tokens({}, "max_completion_tokens", "max_tokens"), 0)


class CleanLogToken(unittest.TestCase):
    def test_control_characters_become_spaces(self):
        self.assertEqual(_clean_log_token("a\x00b\x1fc"), "a b c")

    def test_long_tokens_are_bounded(self):
        self.assertEqual(_clean_log_token("x" * 100), "x" * 64 + "...")


class SizeText(unittest.TestCase):
    def test_bytes_are_named_in_kib_and_mib(self):
        self.assertEqual(_size_text(64 << 20), "64 MiB")
        self.assertEqual(_size_text(10 << 10), "10 KiB")


class BadBodyShape(unittest.TestCase):
    def test_a_bad_body_carries_its_status(self):
        error = BadBody(413, "too large")
        self.assertEqual(error.status, 413)
        self.assertEqual(str(error), "too large")


if __name__ == "__main__":
    unittest.main()
