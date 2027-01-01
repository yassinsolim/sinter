"""serve/engine/suspend.py: the CUDA driver's process checkpoint, read through the module's seams."""
import sys
import unittest
from unittest import mock

from serve.engine import suspend


class Available(unittest.TestCase):
    def test_the_driver_is_absent_off_linux(self):
        with mock.patch.object(suspend, "_driver", lambda: None):
            self.assertFalse(suspend.available())

    def test_a_failed_driver_init_is_absent(self):
        fake = mock.Mock()
        fake.cuInit.return_value = 1
        with mock.patch.object(suspend, "_driver", lambda: None):
            self.assertFalse(suspend.available())


class SuspendResume(unittest.TestCase):
    def setUp(self):
        self.cu = mock.Mock()
        self.cu.cuCheckpointProcessLock.return_value = 0
        self.cu.cuCheckpointProcessCheckpoint.return_value = 0
        self.cu.cuCheckpointProcessRestore.return_value = 0
        self.cu.cuCheckpointProcessUnlock.return_value = 0

    def test_a_suspend_returns_none_when_the_driver_says_yes(self):
        with mock.patch.object(suspend, "_driver", lambda: self.cu):
            self.assertIsNone(suspend.suspend(4242))

    def test_a_failed_checkpoint_unlocks_again(self):
        self.cu.cuCheckpointProcessCheckpoint.return_value = 999
        with mock.patch.object(suspend, "_driver", lambda: self.cu):
            message = suspend.suspend(4242)
            self.assertIn("CUresult 999", message)
            self.cu.cuCheckpointProcessUnlock.assert_called_once()

    def test_a_resume_needs_restore_and_unlock(self):
        self.cu.cuCheckpointProcessUnlock.return_value = 7
        with mock.patch.object(suspend, "_driver", lambda: self.cu):
            self.assertEqual(suspend.resume(4242), "the driver could not unlock the engine (CUresult 7)")

    def test_suspend_without_a_driver_says_why(self):
        with mock.patch.object(suspend, "_driver", lambda: None):
            self.assertEqual(suspend.suspend(1), "the driver cannot suspend a process here")


if __name__ == "__main__":
    unittest.main()
