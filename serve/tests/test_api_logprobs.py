"""serve/api/logprobs.py: the request's logprobs field and the engine's P line."""
import unittest

from serve.api.logprobs import MAX_TOP, checked, engine_key, entry, parse_line, token


class Checked(unittest.TestCase):
    def test_a_plain_request_has_none(self):
        self.assertIsNone(checked({}))

    def test_top_logprobs_needs_logprobs_true(self):
        with self.assertRaises(ValueError) as ctx:
            checked({"logprobs": False, "top_logprobs": 4})
        self.assertIn("requires logprobs to be true", str(ctx.exception))

    def test_the_count_is_bounded(self):
        self.assertEqual(checked({"logprobs": True}), 0)
        self.assertEqual(checked({"logprobs": True, "top_logprobs": MAX_TOP}), MAX_TOP)
        with self.assertRaises(ValueError):
            checked({"logprobs": True, "top_logprobs": MAX_TOP + 1})

    def test_a_bool_is_not_a_count(self):
        with self.assertRaises(ValueError):
            checked({"logprobs": True, "top_logprobs": True})

    def test_a_string_logprobs_is_refused(self):
        with self.assertRaises(ValueError):
            checked({"logprobs": "yes"})


class EngineKey(unittest.TestCase):
    def test_a_count_becomes_its_word(self):
        self.assertEqual(engine_key(5), " logprobs=5")

    def test_no_count_stays_empty(self):
        self.assertEqual(engine_key(None), "")
        self.assertEqual(engine_key(True), "")


class ParseLine(unittest.TestCase):
    def test_a_p_line_gives_its_id_its_rate_and_its_alternatives(self):
        parsed = parse_line(["42", "-0.5", "42:-0.5", "7:-2.0"])
        self.assertEqual(parsed, (42, -0.5, [(42, -0.5), (7, -2.0)]))

    def test_a_bare_line_has_no_alternatives(self):
        self.assertEqual(parse_line(["9", "0.0"]), (9, 0.0, []))

    def test_a_malformed_line_is_none(self):
        self.assertIsNone(parse_line(["x", "0"]))
        self.assertIsNone(parse_line([]))


class Token(unittest.TestCase):
    def test_a_token_for_another_id_stays_plain(self):
        self.assertEqual(token(5, (9, 0.0, [])), 5)

    def test_a_p_line_ride_along_its_token(self):
        t = token(5, (5, -1.0, []))
        self.assertEqual(t.lp, (-1.0, []))


class Entry(unittest.TestCase):
    def test_an_entry_needs_a_tokenizer(self):
        class FakeTok:
            @staticmethod
            def decode(ids):
                return "hi"

        t = token(7, (7, -0.25, []))
        made = entry(FakeTok(), t)
        self.assertEqual(made["logprob"], -0.25)
        self.assertEqual(made["token"], "hi")


if __name__ == "__main__":
    unittest.main()
