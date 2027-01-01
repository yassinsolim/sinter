"""serve/tool_calls.py: the JSON the model wrote, read safely (load_json)."""
import math
import unittest

from serve.tool_calls import load_json


class LoadJson(unittest.TestCase):
    def test_plain_json_loads(self):
        self.assertEqual(load_json('{"n": 1}'), {"n": 1})

    def test_nan_and_infinity_are_refused(self):
        for text in ('{"x": NaN}', '{"x": Infinity}', '{"x": -Infinity}'):
            with self.assertRaises(ValueError):
                load_json(text)

    def test_an_overflowing_number_is_refused(self):
        with self.assertRaises(ValueError):
            load_json('{"x": 1e400}')

    def test_a_finite_float_is_kept(self):
        self.assertEqual(load_json('{"x": 1.5}'), {"x": 1.5})

    def test_deep_nesting_is_a_value_error(self):
        with self.assertRaises(ValueError) as ctx:
            load_json("[" * 50000 + "]" * 50000)
        self.assertIn("nested too deeply", str(ctx.exception))

    def test_an_escaped_lone_surrogate_is_replaced(self):
        self.assertEqual(load_json('{"x": "\\ud800"}'), {"x": "\ufffd"})


if __name__ == "__main__":
    unittest.main()
