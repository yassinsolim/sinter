"""The tools that compare builds fail when there is nothing to compare, and keep every object's findings.

    python3 -m pytest tools/test_identity_checks.py
"""
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_pdl_order as pdl  # noqa: E402
import greedy_identity as gi  # noqa: E402


class GreedyIdentity(unittest.TestCase):
    def compare(self, ref, new):
        """main()'s (exit code, stdout) for the two builds' token lists, one per prompt."""
        with tempfile.TemporaryDirectory() as d:
            for name in gi.PROMPTS:
                Path(d, f"{name}.ids").write_text("1,2,3\n")
            out = io.StringIO()
            with mock.patch.object(gi, "run", side_effect=[ref, new]), contextlib.redirect_stdout(out), \
                    contextlib.redirect_stderr(io.StringIO()), \
                    mock.patch.object(gi.tempfile, "mkdtemp", return_value=d):
                code = gi.main(["REF", "NEW", "--model", str(Path(d, "none.basalt")), "--fixtures", d])
        return code, out.getvalue()

    def test_equal_tokens_are_identical(self):
        code, out = self.compare([[1], [2], [3]], [[1], [2], [3]])
        self.assertEqual(code, 0)
        self.assertIn("GREEDY IDENTICAL", out)

    def test_a_prompt_without_tokens_is_no_match(self):
        for ref, new in (([[], [], []], [[], [], []]), ([[1], [], [3]], [[1], [], [3]])):
            with self.subTest(ref=ref):
                code, out = self.compare(ref, new)
                self.assertEqual(code, 2)
                self.assertNotIn("GREEDY IDENTICAL", out)

    def test_one_build_without_tokens_differs(self):
        code, out = self.compare([[1], [2], [3]], [[1], [], [3]])
        self.assertEqual(code, 1)
        self.assertIn("GREEDY DIFFERS: struct", out)


class PdlOrder(unittest.TestCase):
    def test_a_kernel_in_two_objects_keeps_both_findings(self):
        found = {"a.cu.o": [("kern", [(0x10, frozenset({"p+8"}))])],      # not in the allow list
                 "b.cu.o": [("kern", [(0x20, frozenset({"p+0"}))])]}

        class Inline:
            def __init__(self, max_workers=None):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def map(self, fn, items):
                return [found[Path(p).name] for p in items]

        with tempfile.TemporaryDirectory() as d:
            allow = Path(d, "allow")
            allow.write_text("kern p+0\n")
            err = io.StringIO()
            with mock.patch.object(pdl, "ProcessPoolExecutor", Inline), \
                    mock.patch.object(pdl, "demangle", side_effect=list), \
                    mock.patch.object(sys, "argv", ["x", "--allow", str(allow), "a.cu.o", "b.cu.o"]), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
                code = pdl.main()
        self.assertEqual(code, 1)
        self.assertIn("p+8", err.getvalue())


if __name__ == "__main__":
    unittest.main()
