"""serve/doctor.py: the environment and dependency checks, read through their pure functions."""
import unittest

from serve.doctor import MIN_PYTHON, locked_versions, package_problem, sync_fix


class LockedVersions(unittest.TestCase):
    LOCK = """
[[package]]
name = "httpx"
version = "0.28.1"
source = { registry = "pypi" }

[[package]]
name = "basalt"
version = "0.1.0"
source = { virtual = "." }
dependencies = [{ name = "httpx" }, { name = "pytest", group = "test" }]

[[package]]
name = "pytest"
version = "8.4.0"
source = { registry = "pypi" }
"""

    def test_the_project_s_own_dependencies_are_named(self):
        wanted = locked_versions(self.LOCK)
        self.assertEqual(wanted, {"httpx": "0.28.1", "pytest": "8.4.0"})

    def test_a_lock_without_the_project_is_an_error(self):
        with self.assertRaises(ValueError):
            locked_versions("[[package]]\nname = \"x\"\n")


class PackageProblem(unittest.TestCase):
    def test_a_matching_environment_has_no_problem(self):
        self.assertIsNone(package_problem({"httpx": "0.28.1"}, lambda name: "0.28.1"))

    def test_a_missing_package_is_named(self):
        problem = package_problem({"httpx": "0.28.1"}, lambda name: None)
        self.assertIn("lacks httpx", problem)

    def test_another_version_is_quoted(self):
        problem = package_problem({"httpx": "0.28.1"}, lambda name: "0.27.0")
        self.assertIn("httpx 0.27.0 (uv.lock: 0.28.1)", problem)

    def test_missing_and_other_together(self):
        problem = package_problem({"a": "1", "b": "2"}, lambda name: "9" if name == "b" else None)
        self.assertIn("lacks a and has b 9", problem)


class Constants(unittest.TestCase):
    def test_the_minimum_python_is_3_12(self):
        self.assertEqual(MIN_PYTHON, (3, 12))

    def test_the_fix_names_its_uv_command(self):
        self.assertIn("uv sync", sync_fix())


if __name__ == "__main__":
    unittest.main()
