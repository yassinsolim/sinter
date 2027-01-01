"""serve/config_check.py: a bad config is named with its path and message."""
import json
import tempfile
import unittest
import unittest.mock
from pathlib import Path

from serve.config_check import WHERE, main, problems


def write_config(text: str) -> str:
    file = Path(tempfile.mkdtemp()) / "basalt.yaml"
    file.write_text(text, encoding="utf-8")
    return str(file)


class WherePattern(unittest.TestCase):
    def test_a_server_path_is_named(self):
        m = WHERE.match("server.port: expected a port number")
        self.assertEqual(m[1], "server.port")

    def test_a_model_entry_path_is_named(self):
        self.assertIsNotNone(WHERE.match("models[1].gpu_layers: too many"))

    def test_a_parser_error_is_matched(self):
        m = WHERE.match("argument --port: invalid int value: 'abc'")
        self.assertEqual(m[2], "--port")

    def test_a_plain_message_has_no_path(self):
        self.assertIsNone(WHERE.match("no setting here"))


class Problems(unittest.TestCase):
    def test_a_non_json_file_is_reported(self):
        report = problems(write_config("server: {}"))
        self.assertEqual(len(report), 1)
        self.assertIn("not valid JSON", report[0]["message"])

    def test_a_broken_json_file_names_its_error(self):
        report = problems(write_config("{"))
        self.assertEqual(len(report), 1)
        self.assertIn("not valid JSON", report[0]["message"])

    def test_the_json_report_carries_the_file(self):
        path = write_config(json.dumps({"version": 2, "server": {}, "engine": {},
                                        "models": [{"model": "missing.bin"}]}))
        with unittest.mock.patch("builtins.print") as printed:
            code = main([path, "--json"])
            report = json.loads(printed.call_args[0][0])
        self.assertEqual(report["file"], path)
        self.assertTrue(all(e["path"].startswith("models[0]") for e in report["errors"]))


if __name__ == "__main__":
    unittest.main()
