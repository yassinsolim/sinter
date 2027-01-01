"""serve/util/config_json.py: the JSON reader for server configuration files (comments allowed)."""
import tempfile
import unittest
from pathlib import Path

from serve.util.config_json import load_config_json


def write(text: str) -> Path:
    file = Path(tempfile.mkdtemp()) / "config.json"
    file.write_text(text, encoding="utf-8")
    return file


class LoadConfigJson(unittest.TestCase):
    def test_plain_json_loads(self):
        path = write('{"name": "basalt", "slots": 2}')
        self.assertEqual(load_config_json(str(path)), {"name": "basalt", "slots": 2})

    def test_a_comment_is_ignored(self):
        path = write('// top\n{"slots": 2 // the rest of the machine\n}')
        self.assertEqual(load_config_json(str(path)), {"slots": 2})

    def test_slashes_inside_strings_stay(self):
        path = write('{"url": "http://x://y", "n": 1 // note\n}')
        self.assertEqual(load_config_json(str(path)), {"url": "http://x://y", "n": 1})

    def test_a_broken_line_reports_its_real_position(self):
        path = write('{\n  "a": 1, // one\n  "b": ?\n}')
        with self.assertRaises(Exception) as ctx:
            load_config_json(str(path))
        self.assertIn("line 3", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
