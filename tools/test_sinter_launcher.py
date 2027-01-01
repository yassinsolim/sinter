"""The `sinter` launcher: what it picks for a Mac, and what it refuses. Runs on any system."""

import contextlib
import importlib.machinery
import importlib.util
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_path = str(Path(__file__).resolve().parents[1] / "sinter")
_loader = importlib.machinery.SourceFileLoader("sinter_launcher", _path)
sinter = importlib.util.module_from_spec(importlib.util.spec_from_loader("sinter_launcher", _loader))
_loader.exec_module(sinter)

BALANCED = sinter.PROFILES[24]["balanced"]
QUALITY = sinter.PROFILES[24]["quality"]
M5_24 = sinter.Mac(chip="Apple M5", ram_gib=24, macos=(26, 6), available_gib=20.0, gpu_limit_mb=0)


def run(argv, mac=M5_24, **patches):
    """main()'s status and output on a pretend Mac."""
    out, err = io.StringIO(), io.StringIO()
    defaults = {"read_mac": lambda: mac, "port_in_use": lambda port: False, "largest_apps": lambda: [],
                "engine_version": lambda engine: sinter.CURRENT_ENGINE}
    with contextlib.ExitStack() as stack:
        for name, value in {**defaults, **patches}.items():
            stack.enter_context(mock.patch.object(sinter, name, value))
        stack.enter_context(contextlib.redirect_stdout(out))
        stack.enter_context(contextlib.redirect_stderr(err))
        status = sinter.main(argv)
    return status, out.getvalue(), err.getvalue()


class ModelFolder(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.hub = self.folder / "hub"
        cache = mock.patch.dict(sinter.os.environ, {"HF_HUB_CACHE": str(self.hub)})
        cache.start()
        self.addCleanup(cache.stop)

    def add(self, *names):
        for name in names:
            path = self.folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()

    def add_model(self, variant="UD-IQ3_XXS"):
        self.add(*(f"q/{variant}/Qwen4-35B-A3B-{variant}-0000{n}-of-00002.gguf" for n in (1, 2)))


class Choice(unittest.TestCase):
    def test_tier_is_the_largest_the_memory_reaches(self):
        self.assertEqual([sinter.tier(ram) for ram in (16, 18, 24, 32, 48, 128)], [16, 16, 24, 32, 32, 32])

    def test_too_little_memory_is_refused(self):
        with self.assertRaisesRegex(sinter.Refusal, "smallest supported size is 16 GB"):
            sinter.tier(8)

    def test_fast_is_refused_where_it_was_not_set_up(self):
        with self.assertRaisesRegex(sinter.Refusal, "only set up for 24 GB"):
            sinter.choose(16, "fast")

    def test_every_size_has_the_default_mode(self):
        for profiles in sinter.PROFILES.values():
            self.assertIn("balanced", profiles)

    def test_a_budget_leaves_macos_and_apps_a_third_of_the_memory(self):
        for ram, profiles in sinter.PROFILES.items():
            for profile in profiles.values():
                if profile.budget:
                    self.assertLessEqual(profile.budget, ram * 2 / 3)


class Files(ModelFolder):
    def test_a_complete_model_is_found(self):
        self.add_model()
        self.assertEqual(sinter.find_model(BALANCED, self.folder).name, "Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf")

    def test_a_model_of_one_file_is_found(self):
        self.add("m/Muse-Glimmer-1.5-30B-Ora-3.1bpw.gguf")
        self.assertEqual(sinter.find_model(QUALITY, self.folder), self.folder / "m/Muse-Glimmer-1.5-30B-Ora-3.1bpw.gguf")

    def test_another_model_of_the_same_variant_is_not(self):
        self.add("m/Muse-Glimmer-1.5-UD-IQ3_XXS.gguf", "m/Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf")
        self.assertIsNone(sinter.find_model(BALANCED, self.folder))
        self.assertIsNone(sinter.find_model(QUALITY, self.folder))

    def test_a_model_still_downloading_is_not(self):
        self.add("Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf", "Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf.part")
        self.assertIsNone(sinter.find_model(BALANCED, self.folder))

    def test_an_earlier_download_is_found(self):
        self.add("hub/models--unsloth--Qwen4-35B-A3B-GGUF/blobs/a", "hub/models--unsloth--Qwen4-35B-A3B-GGUF/blobs/b")
        repo = self.hub / "models--unsloth--Qwen4-35B-A3B-GGUF"
        snapshot = repo / "snapshots/1234/UD-IQ3_XXS"
        snapshot.mkdir(parents=True)
        for number, blob in ((1, "a"), (2, "b")):
            (snapshot / f"Qwen4-35B-A3B-UD-IQ3_XXS-0000{number}-of-00002.gguf").symlink_to(repo / "blobs" / blob)
        found = sinter.find_model(BALANCED, self.folder / "none")
        self.assertEqual(found, snapshot / "Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf")

    def test_a_missing_folder_has_no_model(self):
        self.assertIsNone(sinter.find_model(BALANCED, self.folder / "none"))
        self.assertIsNone(sinter.find_draft(sinter.QWEN, self.folder / "none"))

    def test_a_draft_needs_its_weights_and_config(self):
        self.add(f"{sinter.QWEN.draft_folder}/model.safetensors")
        self.assertIsNone(sinter.find_draft(sinter.QWEN, self.folder))
        self.add(f"{sinter.QWEN.draft_folder}/config.json")
        self.assertEqual(sinter.find_draft(sinter.QWEN, self.folder), self.folder / sinter.QWEN.draft_folder)


class Up(ModelFolder):
    def up(self, *argv, **patches):
        return run(["up", "--models-dir", str(self.folder), *argv], **patches)

    def test_24_gb_dry_run_caps_memory_and_uses_local_files(self):
        self.add_model()
        status, out, _ = self.up("--dry-run", "--", "--max-context", "100K")
        self.assertEqual(status, 0)
        self.assertIn("--max-memory 14G", out)
        self.assertIn("--expert-memory 8500M", out)
        self.assertIn("-00001-of-00002.gguf", out)
        self.assertTrue(out.rstrip().endswith("--max-context 100K"))

    def test_other_sizes_let_the_engine_size_itself(self):
        _, out, _ = self.up("--dry-run", mac=M5_24._replace(ram_gib=48))
        self.assertNotIn("--max-memory", out)
        self.assertIn("UD-Q4_K_M", out)

    def test_an_older_engine_gets_no_fixed_expert_memory(self):
        with mock.patch.object(sinter.shutil, "which", lambda name: f"/bin/{name}"):
            _, out, _ = self.up("--dry-run", engine_version=lambda engine: (1, 8, 2))
        self.assertIn("--max-memory 14G", out)
        self.assertNotIn("--expert-memory", out)
        self.assertNotIn("--persistent-cache", out)
        self.assertNotIn("--strict-thinking", out)

    def test_chats_are_saved_unless_told_not_to(self):
        for flags, saved in (([], True), (["--no-saved-chats"], False)):
            _, out, _ = self.up("--dry-run", *flags)
            self.assertEqual("--persistent-cache" in out, saved)

    def test_an_agent_turn_does_not_end_while_qwen_thinks(self):
        self.assertIn("--strict-thinking auto", self.up("--dry-run")[1])
        self.assertNotIn("--strict-thinking", self.up("--dry-run", "--mode", "quality")[1])

    def test_quality_downloads_the_small_draft_and_skips_the_neural_engine(self):
        _, out, _ = self.up("--dry-run", "--mode", "quality")
        self.assertIn("--draft-model meta-models/Muse-Glimmer-1.5-30B-INT4-assistant", out)
        self.assertIn("--disable-ane", out)

    def test_quality_needs_the_current_engine(self):
        status, _, err = self.up("--mode", "quality", find_engine=lambda choice, yes: "/bin/splash",
                                 engine_version=lambda engine: (1, 9, 1))
        self.assertEqual(status, 1)
        self.assertIn("needs Splash 1.9.3", err)

    def test_an_old_engine_is_upgraded_only_after_a_yes(self):
        for answer, upgrades in ((False, 0), (True, 1)):
            ran = mock.Mock()
            with mock.patch.object(sinter.shutil, "which", lambda name: f"/bin/{name}"), \
                    mock.patch.object(sinter, "engine_version", lambda engine: (1, 8, 2)), \
                    mock.patch.object(sinter, "confirm", lambda question, yes, answer=answer: answer), \
                    mock.patch.object(sinter.subprocess, "run", ran), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(sinter.find_engine("splash", False), "/bin/splash")
            self.assertEqual(ran.call_count, upgrades)

    def test_low_memory_warns_and_names_the_apps(self):
        _, out, _ = self.up("--dry-run", mac=M5_24._replace(available_gib=9.0), largest_apps=lambda: ["Brave 4.0 GB"])
        self.assertIn("about 9 GB is free and this needs 16 GB", out)
        self.assertIn("Brave 4.0 GB", out)

    def test_an_old_mac_or_macos_is_refused(self):
        for mac, reason in ((M5_24._replace(chip="Apple M2 Pro"), "too old"), (M5_24._replace(macos=(15, 7)), "26.4 or later")):
            status, _, err = self.up(mac=mac)
            self.assertEqual(status, 1)
            self.assertIn(reason, err)

    def test_a_port_in_use_is_refused(self):
        status, _, err = self.up(port_in_use=lambda port: True)
        self.assertEqual(status, 1)
        self.assertIn("port 8000 is in use", err)

    def test_nothing_downloads_without_a_yes(self):
        started = mock.Mock()
        with mock.patch.object(sinter.os, "execv", started), mock.patch.object(sinter.sys.stdin, "isatty", lambda: False, create=True):
            status, _, err = self.up(find_engine=lambda choice, yes: "/bin/splash")
        self.assertEqual(status, 1)
        self.assertIn("nothing downloaded", err)
        started.assert_not_called()

    def test_a_local_model_starts_the_engine_without_a_question(self):
        self.add_model()
        started = mock.Mock()
        with mock.patch.object(sinter.os, "execv", started):
            self.up(find_engine=lambda choice, yes: "/bin/splash")
        program, command = started.call_args.args
        self.assertEqual((program, command[0], command[1]), ("/bin/splash", "/bin/splash", "serve"))

    def test_a_missing_engine_says_how_to_get_it(self):
        self.add_model()
        with mock.patch.object(sinter.shutil, "which", lambda name: "/opt/brew" if name == "brew" else None), \
                mock.patch.object(sinter.sys.stdin, "isatty", lambda: False, create=True):
            status, _, err = self.up()
        self.assertEqual(status, 1)
        self.assertIn("brew install incoai/tap/splash", err)


if __name__ == "__main__":
    unittest.main()
