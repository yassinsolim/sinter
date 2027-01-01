"""A crash inside the server process leaves a Python traceback on stderr, not just a dead process.

`basalt serve` runs `python -m serve.server`; importing that module enables `faulthandler`, so a SIGSEGV in the
engine boundary or in a native extension dumps the Python stack of the process. Issue #956 is a crash report
with no traceback to attach to it.

The crash is raised the way the platform does it: POSIX signals with `os.kill(pid, SIGSEGV)`, Windows with a
real access violation. There, `os.kill` is `TerminateProcess` (exit code 11, no chance to run the handler),
while the access violation is the fault a native extension actually raises and prints the same
"fatal exception" report.
"""
from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

CRASH_POSIX = """
import os
import signal

import serve.server

os.kill(os.getpid(), signal.SIGSEGV)
"""

CRASH_WINDOWS = """
import ctypes

import serve.server

ctypes.memset(0, 1, 1)
"""


class CrashTraceback(unittest.TestCase):
    def test_a_native_crash_after_the_server_is_imported_dumps_a_python_traceback(self):
        if sys.platform == "win32":
            code, expected_code = CRASH_WINDOWS, 1
        else:
            code, expected_code = CRASH_POSIX, -11  # killed by SIGSEGV
        proc = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True,
                              timeout=120)
        self.assertEqual(expected_code, proc.returncode, proc.stderr)
        # POSIX names the signal in the "Fatal Python error" line; the faulthandler report is the same
        self.assertRegex(proc.stderr, r"(?i)fatal (python error|exception)")
        self.assertIn("<string>", proc.stderr)   # the Python frame that was running, not only the signal name


if __name__ == "__main__":
    unittest.main()
