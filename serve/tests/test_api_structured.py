"""serve/api/structured.py: the JSON response format a request asks for."""
import unittest

from serve.api.structured import anthropic_format, check_format


class CheckFormat(unittest.TestCase):
    def test_no_format_is_plain_text(self):
        self.assertFalse(check_format(None))

    def test_text_stays_plain(self):
        self.assertFalse(check_format({"type": "text"}))

    def test_json_object_is_accepted(self):
        self.assertTrue(check_format({"type": "json_object"}))

    def test_a_json_schema_needs_its_name_and_object(self):
        schema = {"type": "json_schema"}
        with self.assertRaises(ValueError):
            check_format(dict(schema, json_schema={"schema": {"type": "object"}}))
        schema["json_schema"] = {"name": "answer", "schema": {"type": "object"}}
        self.assertTrue(check_format(schema))

    def test_a_non_local_reference_is_refused(self):
        schema = {"type": "json_schema",
                  "json_schema": {"name": "a", "schema": {"type": "object", "$ref": "http://x/y"}}}
        with self.assertRaises(ValueError) as ctx:
            check_format(schema)
        self.assertIn("local schema references", str(ctx.exception))

    def test_an_unknown_type_is_refused(self):
        with self.assertRaises(ValueError):
            check_format({"type": "yaml"})

    def test_a_non_object_format_is_refused(self):
        with self.assertRaises(ValueError):
            check_format("json_object")

    def test_an_infinite_number_in_the_schema_is_refused(self):
        schema = {"type": "json_schema",
                  "json_schema": {"name": "a", "schema": {"type": "object", "length": float("inf")}}}
        with self.assertRaises(ValueError):
            check_format(schema)


class AnthropicFormat(unittest.TestCase):
    def test_an_output_config_reaches_the_same_checks(self):
        req = {"output_config": {"format": {"type": "json_schema", "json_schema": {
            "name": "a", "schema": {"type": "object"}}}}}
        self.assertTrue(anthropic_format(req))

    def test_a_plain_config_is_none(self):
        self.assertIsNone(anthropic_format({}))
        self.assertIsNone(anthropic_format({"output_config": {}}))


if __name__ == "__main__":
    unittest.main()
