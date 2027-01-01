"""The Q2_0 quantizer's boundaries and the writer's file layout.

    python3 -m unittest tools.test_gguf_writer
"""
import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gguf_reader as r  # noqa: E402
import gguf_writer as w  # noqa: E402


class QuantizeQ2_0(unittest.TestCase):
    def blocks(self, **kw):
        rng = np.random.default_rng(0)
        arr = rng.standard_normal((kw.pop("rows", 2), 64)).astype(np.float32)
        return arr if not kw else arr

    def test_non_multiple_of_64_raises(self):
        with self.assertRaisesRegex(ValueError, "multiple of 64"):
            w.quantize_q2_0(np.zeros(63, dtype=np.float32))

    def test_a_block_is_exactly_18_bytes_per_block(self):
        self.assertEqual(len(w.quantize_q2_0(self.blocks())), 2 * 18)

    def test_scale_is_the_fp16_amax(self):
        arr = self.blocks(rows=1)
        d, = struct.unpack_from("<e", w.quantize_q2_0(arr))
        amax = float(np.max(np.abs(arr)))
        self.assertEqual(d, np.float16(amax))

    def test_codes_are_clamped_to_the_grid(self):
        arr = self.blocks(rows=1)
        arr[0, 0] = arr.max() * 100.0        # far beyond +2·d
        arr[0, 1] = -arr.min() * 100.0 if arr.min() < 0 else 0.0
        raw = w.quantize_q2_0(arr)
        codes = np.zeros(16, dtype=np.uint8)
        codes[:] = np.frombuffer(raw[2:18], dtype=np.uint8)
        bits = np.unpackbits(codes.reshape(-1, 1), axis=1, bitorder="little").reshape(-1, 2)
        flat = bits @ np.array([1, 2])       # code per element, LSB-first
        self.assertTrue(set(flat) <= {0, 1, 2, 3})

    def test_all_zeros_make_the_zero_block(self):
        raw = w.quantize_q2_0(np.zeros(64, dtype=np.float32))
        self.assertEqual(struct.unpack_from("<e", raw)[0], 0.0)
        self.assertEqual(raw[2:18], b"\0" * 16)

    def test_dequantize_is_the_inverse_and_a_fixed_point(self):
        arr = self.blocks()
        back = w.dequantize_q2_0(w.quantize_q2_0(arr))
        self.assertTrue(np.abs(back - arr.reshape(-1)).max() <= 1.0 * float(np.max(np.abs(arr))) / 2)
        again = w.dequantize_q2_0(w.quantize_q2_0(back))
        self.assertTrue(np.array_equal(again, back))     # requantizing is exact


class WriterLayout(unittest.TestCase):
    def test_scalar_and_array_kv_bytes(self):
        self.assertEqual(w.GGUFWriter._scalar("u32", 7), struct.pack("<I", 7))
        self.assertEqual(w.GGUFWriter._scalar("f64", 1.0), struct.pack("<d", 1.0))
        g = w.GGUFWriter()
        raw = g._kv_bytes("k", "array:i32", [1, 2])
        (name_len,) = struct.unpack_from("<Q", raw, 0)
        self.assertEqual(raw[8:8 + name_len], b"k")
        (type_id, elem_id, count) = struct.unpack_from("<IIQ", raw, 8 + name_len)
        self.assertEqual((type_id, elem_id, count), (9, 5, 2))   # array of i32
        self.assertEqual(raw[8 + name_len + 16:], struct.pack("<2i", 1, 2))

    def test_add_infers_i64_for_ints(self):
        g = w.GGUFWriter()
        g.add("general.file_type", 1)
        self.assertEqual(g.metadata["general.file_type"][0], "i64")

    def test_add_rejects_untyped_unknowns(self):
        g = w.GGUFWriter()
        with self.assertRaises(TypeError):
            g.add("x", {1: 2})

    def test_chunks_pad_every_tensor_to_the_alignment(self):
        g = w.GGUFWriter()
        g.add_f32("t", np.zeros(3, dtype=np.float32))    # 12 bytes, unaligned
        size = g.size()
        head = next(g.chunks())
        self.assertEqual(size - len(head) - 12, w.DEFAULT_ALIGNMENT - 12)

    def test_chunks_stream_a_file_tensor_whole(self):
        with tempfile.TemporaryDirectory() as d:
            blob = Path(d) / "blocks.bin"
            blob.write_bytes(b"\x01" * 40)
            g = w.GGUFWriter()
            g.add_file("t", [40], "Q2_0", blob)
            parts = list(g.chunks())
            self.assertEqual(b"".join(parts[1:]), b"\x01" * 40 + b"\0" * (w.DEFAULT_ALIGNMENT - 40 % w.DEFAULT_ALIGNMENT
                                                                   if 40 % w.DEFAULT_ALIGNMENT else 0))

    def test_add_q2_0_rejects_a_mismatched_shape(self):
        g = w.GGUFWriter()
        with self.assertRaisesRegex(ValueError, "expected"):
            g.add_q2_0("t", np.zeros((2, 64), np.float32), [128, 2])
        with self.assertRaisesRegex(ValueError, "cover"):
            g.add_q2_0("t", np.zeros((2, 64), np.float32), [64, 3])

    def test_written_file_is_readable(self):
        with tempfile.TemporaryDirectory() as d:
            g = w.GGUFWriter()
            g.add("general.name", "t")
            g.add_f32("t", np.arange(4, dtype=np.float32))
            p = g.write(Path(d) / "a.gguf")
            self.assertEqual(r.GGUFFile(p).metadata["general.name"], "t")


if __name__ == "__main__":
    unittest.main()
