"""The n-gram table of an NVFP4 checkpoint in each row format `--ple-q` names.

    python3 -m unittest discover -s tools/convert -p 'test_checkpoint_ple_nvfp4.py'"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import checkpoint as C  # noqa: E402
import model_sections as S  # noqa: E402
from test_checkpoint import write_safetensors  # noqa: E402

STEM = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding."
ROWS = 3


class PleNvfp4FormatTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        rng = np.random.default_rng(6)
        self.codes = rng.integers(0, 256, size=(ROWS, S.PLE_DIM // 2), dtype=np.uint8)
        self.scales = rng.integers(0x20, 0x50, size=(ROWS, S.PLE_DIM // 16), dtype=np.uint8)
        self.scale = np.float32(0.0123)
        write_safetensors(self.d / "model-00001-of-00001.safetensors", {
            STEM + "shard_0.weight": ("U8", self.codes.shape, self.codes.tobytes()),
            STEM + "shard_0.weight_scale": ("F8_E4M3", self.scales.shape, self.scales.tobytes()),
            STEM + "weight_scale_2": ("F32", (1,), self.scale.tobytes())})
        (self.d / "config.json").write_text("{}")

    def values(self) -> np.ndarray:
        nib = np.empty((ROWS, S.PLE_DIM), np.uint8)
        nib[:, 0::2], nib[:, 1::2] = self.codes & 15, self.codes >> 4
        return C.E2M1[nib] * np.repeat(C.E4M3[self.scales], 16, axis=1) * self.scale

    def test_rows_are_in_the_format_asked_for(self):
        for quant, name, encode in (("q8_0", "Q8_0", S.q8_0), ("iq4_nl", "IQ4_NL", S.iq4_nl)):
            with self.subTest(quant=quant):
                ple = C.ple_table(C.Checkpoint(self.d), S.PLE_DIM, quant=quant)
                got = b"".join(C._ple_nvfp4_job(j) for j in ple.jobs())
                self.assertEqual((ple.type_name, ple.conversion["dst_type"]), (name, name))
                self.assertEqual(ple.nbytes, len(got))
                self.assertEqual(got, encode(self.values()))

    def test_an_unknown_format_is_refused(self):
        with self.assertRaisesRegex(S.ConvertError, "iq4_nl or q8_0"):
            C.ple_table(C.Checkpoint(self.d), S.PLE_DIM, quant="q4_0")


if __name__ == "__main__":
    unittest.main()
