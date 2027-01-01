"""serve/engine/modelfile.py: the model's implied engine settings, from its metadata."""
import unittest
from pathlib import Path

from serve.engine.modelfile import (
    GGUF_SAMPLING,
    ModelSpec,
    cache_root,
    sampling_defaults,
    with_conversation_dir,
)


class SamplingDefaults(unittest.TestCase):
    def test_the_model_s_sampling_becomes_the_request_fields(self):
        meta = {"gguf_kv": {key: (n + 1) / 10 for key, _ in GGUF_SAMPLING.items()}}
        defaults = sampling_defaults(meta)
        self.assertEqual(list(defaults), [field for _, field in GGUF_SAMPLING.items()])

    def test_an_unset_key_is_left_out(self):
        defaults = sampling_defaults({"gguf_kv": {"general.sampling.temp": 0.5}})
        self.assertEqual(defaults, {"temperature": 0.5})

    def test_a_float_is_shortened_to_its_float32(self):
        self.assertEqual(sampling_defaults({"gguf_kv": {"general.sampling.temp": 0.949999988079071}}),
                         {"temperature": 0.95})

    def test_meta_without_gguf_kv_gives_nothing(self):
        self.assertEqual(sampling_defaults({}), {})


class ConversationDir(unittest.TestCase):
    def test_a_disk_budget_names_the_cache_directory(self):
        words = with_conversation_dir(["--conversation-cache-disk-mib", "512"], Path("/cache/model"))
        self.assertIn("--conversation-cache-dir", words)
        self.assertEqual(words[-1], str(Path("/cache/model") / "conversations"))

    def test_a_zero_budget_names_nothing(self):
        words = ["--conversation-cache-disk-mib", "0"]
        self.assertEqual(with_conversation_dir(words, Path("/cache")), words)

    def test_a_named_directory_is_kept(self):
        words = ["--conversation-cache-disk-mib", "1", "--conversation-cache-dir", "/d"]
        self.assertEqual(with_conversation_dir(words, Path("/cache")), words)


class ModelSpec(unittest.TestCase):
    def test_a_spec_defaults_to_no_vision(self):
        spec = ModelSpec(path="/models/q.bin")
        self.assertIsNone(spec.alias)
        self.assertFalse(spec.vision)

    def test_the_cache_root_is_under_the_home(self):
        self.assertEqual(cache_root(), Path.home() / ".cache" / "basalt")


if __name__ == "__main__":
    unittest.main()
