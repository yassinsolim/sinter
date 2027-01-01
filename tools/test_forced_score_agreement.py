"""The forced-score agreement tool's reading: the score TSV, the row comparison and its verdict.

    python3 -m pytest tools/test_forced_score_agreement.py
"""
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import forced_score_agreement as fsa  # noqa: E402


def write_score_tsv(path: Path, rows):
    """`rows` are (pos, target, nll, [alts as (id, logprob)]); the engine's `--ppl-out` TSV layout."""
    with path.open("w", encoding="utf-8") as f:
        for pos, target, nll, alts in rows:
            tail = "".join(f"\t{i}:{lp:.6g}" for i, lp in alts)
            f.write(f"{pos}\t{target}\t{nll:.6g}\t2{tail}\n")   # the trailing column: 2 = the row's token count


def read_rows(out_path):
    """The comparison's read of one TSV, as main() does it."""
    rows = {}
    for line in out_path.read_text().splitlines():
        parts = line.split("\t")
        if len(parts) < 4:
            continue
        alts = {}
        for f in parts[4:]:
            if ":" in f:
                tid, _, val = f.partition(":")
                alts[int(tid)] = float(val)
        rows[int(parts[0])] = {"target": int(parts[1]), "nll": float(parts[2]), "alts": alts}
    return rows


class Session(unittest.TestCase):
    def test_a_session_reads_the_score_line_and_stops_at_done(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "session.out"

            class FakeProc:
                def __init__(self):
                    self.lines = iter(["READY", "T 9", "DONE 0 1 0 0 stop 1.0"])
                    self.stdin = mock.Mock()
                    self.written = []

                def write(self, text):
                    self.written.append(text)
                def flush(self):
                    pass
            proc = FakeProc()
            writes = []

            def fake_popen(cmd, **kw):
                # the engine's stdin: a small object that records what was written
                stdin = mock.Mock()
                stdin.write.side_effect = lambda text: writes.append(text)
                return mock.Mock(stdout=(line + "\n" for line in proc.lines), stdin=stdin, poll=lambda: 0)
            with mock.patch.object(subprocess, "Popen", fake_popen):
                got = fsa.session("engine", ["--model", "m"], out, ["GEN 1 temperature=0 7"])
            self.assertEqual(got, ["T 9", "DONE 0 1 0 0 stop 1.0"])
            self.assertIn("QUIT", writes[-1])

    def test_an_err_line_ends_the_session_too(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "session.out"
            lines = iter(["READY", "ERR oom"])

            def fake_popen(cmd, **kw):
                stdin = mock.Mock()
                return mock.Mock(stdout=(l + "\n" for l in lines), stdin=stdin, poll=lambda: 0)
            with mock.patch.object(subprocess, "Popen", fake_popen):
                self.assertEqual(fsa.session("engine", ["--model", "m"], out, ["GEN 1 temperature=0 7"]), ["ERR oom"])


class Comparison(unittest.TestCase):
    def test_the_verdict_reads_off_the_largest_differences(self):
        self.assertLess(fsa._max_or_nan([0.01, 0.02]), 0.05)
        self.assertGreaterEqual(fsa._max_or_nan([0.0, 1.5]), 1.0)
        self.assertTrue(fsa._max_or_nan([]) < 0)          # an empty comparison: -inf, and never a verdict of SUSPECT
        self.assertNotIn("nan", str(fsa._max_or_nan([])))


if __name__ == "__main__":
    unittest.main()
