"""The GGUF reader parses what the writer writes, and refuses what it cannot.

    python3 -m unittest tools.test_gguf_reader
"""
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gguf_reader as r  # noqa: E402
import gguf_writer as w  # noqa: E402


def q2_tensor(rows: int = 2, cols: int = 64, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal((rows, cols)).astype(np.float32)


def tiny_gguf(directory: str) -> Path:
    """A written model: two tensors (one Q2_0 of 2 whole blocks, one F32) and scalar/array metadata."""
    g = w.GGUFWriter()
    g.add("general.architecture", "qwen4exp")
    g.add("general.alignment", 64)
    g.add("qwen4exp.block_count", 2, "u32")
    g.add("qwen4exp.expert_ids", [3, 1, 4], "array:i32")
    g.add("general.name", "tiny")
    arr = q2_tensor()
    g.add_q2_0("blk.0.ffn_gate_exps.weight", arr, [64, 2 * 64 // 64])
    g.add_f32("blk.0.norm", np.array([1.0, 2.0, 3.0], dtype=np.float32))
    return g.write(Path(directory) / "tiny.gguf")


class ReaderRoundTrip(unittest.TestCase):
    def test_metadata_types_survive_the_file(self):
        """The reader returns the type each value was written as: the i64-vs-u32 contract llama.cpp enforces."""
        with tempfile.TemporaryDirectory() as d:
            g = w.GGUFWriter()
            g.add("general.file_type", 1, "u32")            # explicit: the type llama.cpp's loader requires
            g.add("a.default_int", 5)                       # inferred: i64
            g.add("a.str", "hello")
            p = g.write(Path(d) / "m.gguf")
            f = r.GGUFFile(p)
            self.assertEqual(f.version, 3)
            self.assertEqual(f.metadata["general.file_type"], 1)
            self.assertEqual(f.meta_types["general.file_type"], "u32")
            self.assertEqual(f.metadata["a.default_int"], 5)
            self.assertEqual(f.meta_types["a.default_int"], "i64")
            self.assertEqual(f.metadata["a.str"], "hello")

    def test_tensor_directory_and_data_start(self):
        with tempfile.TemporaryDirectory() as d:
            p = tiny_gguf(d)
            f = r.GGUFFile(p)
            self.assertEqual([t.name for t in f.tensors], ["blk.0.ffn_gate_exps.weight", "blk.0.norm"])
            q2, f32 = f.tensors
            self.assertEqual(q2.type_name, "Q2_0")
            self.assertEqual(q2.shape, [64, 2])
            self.assertEqual(f32.shape, [3])
            self.assertEqual(q2.expected_bytes(), 2 * 18)
            self.assertEqual(f32.expected_bytes(), 3 * 4)
            self.assertEqual(f.metadata["general.alignment"], 64)
            self.assertEqual(f.alignment, 64)
            # every tensor's stored blocks begin at data_start + offset, and offsets advance by aligned sizes
            self.assertEqual(q2.offset, 0)
            self.assertEqual(f32.offset, ((2 * 18) + f.alignment - 1) // f.alignment * f.alignment)
            self.assertGreaterEqual(f.data_start, 0)

    def test_by_type_counts_and_find(self):
        with tempfile.TemporaryDirectory() as d:
            f = r.GGUFFile(tiny_gguf(d))
            self.assertEqual(f.by_type(), {"Q2_0": 1, "F32": 1})
            self.assertEqual([t.name for t in f.find("ffn_gate")], ["blk.0.ffn_gate_exps.weight"])
            self.assertEqual(f.find("absent"), [])

    def test_q2_blocks_read_back_from_the_file(self):
        arr = q2_tensor()
        with tempfile.TemporaryDirectory() as d:
            p = tiny_gguf(d)
            f = r.GGUFFile(p)
            t = f.find("ffn_gate")[0]
            raw = p.open("rb").read()[f.data_start + t.offset:][:t.expected_bytes()]
            back = w.dequantize_q2_0(raw)
            again = w.dequantize_q2_0(w.quantize_q2_0(back))
            self.assertTrue(np.array_equal(again, back))


class ReaderRefusals(unittest.TestCase):
    def test_bad_magic(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "nope.gguf"
            p.write_bytes(struct.pack("<I", 0x12345678) + b"\0" * 32)
            with self.assertRaisesRegex(ValueError, "not a GGUF file"):
                r.GGUFFile(p)

    def test_non_v3_version(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "v2.gguf"
            p.write_bytes(struct.pack("<IIQQ", r.GGUF_MAGIC, 2, 0, 0))
            with self.assertRaisesRegex(ValueError, "handles v3"):
                r.GGUFFile(p)

    def test_unknown_type_ids_keep_their_number(self):
        t = r.TensorInfo("x", [64], 42, "Q2_0", 0)
        self.assertEqual(t.expected_bytes(), 18)
        unknown = r.TensorInfo("x", [8], 99, "type99", 0)
        self.assertIsNone(unknown.expected_bytes())
        ragged = r.TensorInfo("x", [63], 42, "Q2_0", 0)
        self.assertIsNone(ragged.expected_bytes())


if __name__ == "__main__":
    unittest.main()
