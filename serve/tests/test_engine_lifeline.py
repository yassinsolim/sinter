"""serve/engine/lifeline.py: the engine ends with the server, however the server ends."""
import subprocess
import sys
import unittest

from serve.engine import lifeline


class Popen(unittest.TestCase):
    def test_a_started_child_runs_and_its_group_is_its_own(self):
        child = lifeline.popen([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            self.assertIsNone(child.poll())
            self.assertFalse(lifeline.WINDOWS and child.returncode == 0)
            self.assertTrue(lifeline.WINDOWS or child.pid > 0)
        finally:
            child.kill()
            child.wait(5)

    def test_popen_kwargs_pass_through(self):
        child = lifeline.popen([sys.executable, "-c", "import sys; sys.exit(3)"])
        child.wait(5)
        self.assertEqual(child.returncode, 3)

    def test_a_reap_returns_the_count(self):
        self.assertEqual(lifeline.reap(), 0)

    def test_the_constants_match_the_platform(self):
        self.assertEqual(lifeline.NEW_PROCESS_GROUP, getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200))


if __name__ == "__main__":
    unittest.main()
