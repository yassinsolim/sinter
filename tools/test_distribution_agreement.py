"""The distribution-agreement tool's reading: the tokens file and one engine session's rows.

    python3 -m pytest tools/test_distribution_agreement.py
"""
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import distribution_agreement as da  # noqa: E402


class Reads(unittest.TestCase):
    def test_the_tokens_file_is_commas_or_whitespace(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "tokens.txt"
            f.write_text("12, 7\n5", encoding="ascii")
            self.assertEqual(da.read_ids(f), [12, 7, 5])
            f.write_text("3 4  5", encoding="ascii")
            self.assertEqual(da.read_ids(f), [3, 4, 5])

    def test_a_trailing_comma_is_no_token(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "tokens.txt"
            f.write_text("9,", encoding="ascii")
            self.assertEqual(da.read_ids(f), [9])


class RunOne(unittest.TestCase):
    def test_one_session_returns_each_token_with_its_logprob_and_alts(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "engine.err"
            lines = iter(["READY", "P 8 -0.5 8:-0.5 3:-1.2", "T 8", "P 3 -0.1 3:-0.1", "T 3",
                          "DONE 0 2 0 0 stop 1.0"])
            writes = []

            def fake_popen(cmd, **kw):
                stdin = mock.Mock()
                stdin.write.side_effect = lambda t: writes.append(t)
                proc = mock.Mock(stdout=(line + "\n" for line in lines), stdin=stdin, poll=lambda: 0)
                return proc
            with mock.patch.object(subprocess, "Popen", fake_popen):
                rows = da.run_one("engine", ["--model", "m"], [1, 2], 2, 20, log)
            self.assertEqual([r["token"] for r in rows], [8, 3])
            self.assertEqual(rows[0]["logprob"], -0.5)
            self.assertEqual(rows[0]["alts"], {8: -0.5, 3: -1.2})
            self.assertEqual(rows[1]["alts"], {3: -0.1})
            self.assertIn("GEN 2 temperature=0 logprobs=20 1,2", writes[0])
            self.assertIn("QUIT", writes[-1])

    def test_an_err_line_gives_no_rows(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "engine.err"
            lines = iter(["READY", "ERR oom"])

            def fake_popen(cmd, **kw):
                return mock.Mock(stdout=(line + "\n" for line in lines), stdin=mock.Mock(), poll=lambda: 0)
            with mock.patch.object(subprocess, "Popen", fake_popen):
                self.assertEqual(da.run_one("engine", [], [1], 1, 5, log), [])

    def test_a_cut_token_after_a_p_line_keeps_the_alts(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "engine.err"
            lines = iter(["READY", "P 4 -0.9 4:-0.9 7:-2.0", "T 4"])   # the engine ended before DONE

            def fake_popen(cmd, **kw):
                return mock.Mock(stdout=(line + "\n" for line in lines), stdin=mock.Mock(), poll=lambda: 1)
            with mock.patch.object(subprocess, "Popen", fake_popen):
                rows = da.run_one("engine", [], [1], 1, 5, Path(d) / "e.err")
            self.assertEqual([r["token"] for r in rows], [4])
            self.assertEqual(rows[0]["alts"][7], -2.0)


if __name__ == "__main__":
    unittest.main()
