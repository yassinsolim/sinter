"""serve/engine/errors.py: the errors raised for a request by the engine process and the server."""
import unittest

from serve.engine.errors import (
    EngineDied,
    EngineSilent,
    EngineStartError,
    ModelUnavailable,
    split_err,
)


class SplitErr(unittest.TestCase):
    def test_a_coded_error_has_its_fields(self):
        code, fields, message = split_err("context_kv_room key=3 tokens=128: no room")
        self.assertEqual(code, "context_kv_room")
        self.assertEqual(fields, {"key": 3, "tokens": 128})
        self.assertEqual(message, "no room")

    def test_a_plain_text_error_is_none(self):
        code, fields, message = split_err("the engine is out of memory")
        self.assertIsNone(code)
        self.assertEqual(fields, {})
        self.assertEqual(message, "the engine is out of memory")

    def test_a_non_integer_field_makes_the_whole_text_plain(self):
        code, fields, message = split_err("context_kv_room key=many: no room")
        self.assertIsNone(code)
        self.assertEqual(message, "context_kv_room key=many: no room")

    def test_a_negative_field_value_is_kept(self):
        code, fields, _ = split_err("context_kv_room slots=-1: no room")
        self.assertEqual(fields, {"slots": -1})

    def test_a_code_alone_without_fields_is_plain(self):
        code, _, message = split_err("context_overflow: 42")
        self.assertIsNone(code)


class ErrorTypes(unittest.TestCase):
    def test_a_start_error_reports_its_log(self):
        error = EngineStartError("no READY", "last line")
        self.assertEqual(error.log, "last line")
        self.assertFalse(error.shown)

    def test_a_silent_engine_is_an_engine_death(self):
        self.assertTrue(issubclass(EngineSilent, EngineDied))

    def test_an_unavailable_model_is_a_runtime_error(self):
        self.assertTrue(issubclass(ModelUnavailable, RuntimeError))


if __name__ == "__main__":
    unittest.main()
