"""The ggufq dequantizers against blocks built by hand, where a fixture would only repeat the kernel.

    python3 -m unittest tools.test_ggufq_dequantize
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ggufq as q  # noqa: E402


def block_of(qtype: q.GGMLQuantizationType, build) -> bytes:
    """One block of `qtype`: `build(type_size)` fills its bytes."""
    block_size, type_size = q.GGML_QUANT_SIZES[qtype]
    return build(type_size)


def pad_to_blocks(qtype: q.GGMLQuantizationType, raw: bytes) -> bytes:
    """raw padded with zero bytes to a whole number of blocks (the layout's last block may be partial in the test)."""
    _, type_size = q.GGML_QUANT_SIZES[qtype]
    pad = -len(raw) % type_size
    return raw + bytes(pad)


def f16(v: float) -> bytes:
    return np.float16(v).tobytes()


class Shapes(unittest.TestCase):
    def test_byte_shape_round_trip(self):
        shape = q.quant_shape_to_byte_shape((2, 256), q.GGMLQuantizationType.Q8_0)
        self.assertEqual(shape, (2, 256 // 32 * 34))
        self.assertEqual(q.quant_shape_from_byte_shape(shape, q.GGMLQuantizationType.Q8_0), (2, 256))

    def test_byte_shape_rejects_an_unguarded_row(self):
        with self.assertRaisesRegex(ValueError, "multiple"):
            q.quant_shape_to_byte_shape((2, 100), q.GGMLQuantizationType.Q8_0)

    def test_dequantize_f32_f16(self):
        x = np.array([1.0, -2.0, 3.5], np.float32)
        self.assertTrue(np.array_equal(q.dequantize(x, q.GGMLQuantizationType.F32), x))
        h = np.array([1.0, -2.0, 3.5], np.float16).view(np.uint8)
        self.assertTrue(np.array_equal(q.dequantize(h, q.GGMLQuantizationType.F16), np.array([1.0, -2.0, 3.5], np.float32)))

    def test_quantize_is_only_bf16_here(self):
        self.assertFalse(hasattr(q.GGMLQuantizationType, "Q2_0"))   # type 42 lives in gguf_writer, not here
        with self.assertRaises(NotImplementedError):
            q.quantize(np.zeros(8, np.float32), q.GGMLQuantizationType.Q4_0)


def make(qtype: q.GGMLQuantizationType, n: int, build) -> bytes:
    """`build(rs)` fills one block's random-looking bytes at the layout's type size."""
    block_size, type_size = q.GGML_QUANT_SIZES[qtype]
    out = bytearray()
    for i in range(n):
        out += build(np.random.default_rng(i).integers(0, 256, type_size, np.uint8).tobytes())
    return bytes(out)


class HandBuilt(unittest.TestCase):
    def assert_dequantizes_to(self, qtype, raw, want):
        got = q.dequantize(np.frombuffer(raw, np.uint8), qtype)
        self.assertEqual(got.dtype, np.float32)
        self.assertTrue(np.allclose(got.reshape(-1), want, atol=0, rtol=0))

    def test_q8_0(self):
        d = f16(2.0)
        qs = bytes([255, 0, 1, 50]) * 8              # 32 int8 codes, the first four repeated
        raw = d + qs
        self.assert_dequantizes_to(q.GGMLQuantizationType.Q8_0, raw,
                                   [-2.0, 0.0, 2.0, 100.0] * 8)

    def test_q4_0(self):
        # one nibble each, low nibble first: values 0..7 are -8..-1, 8..15 are 0..7
        d = f16(2.0)
        qs = bytes([1 | (9 << 4)] * 16)     # low nibbles first: code 1 (-7), then code 9 (1)
        self.assert_dequantizes_to(q.GGMLQuantizationType.Q4_0, d + qs,
                                   [-14.0] * 16 + [2.0] * 16)

    def test_q4_1(self):
        d, m = f16(3.0), f16(1.0)
        qs = bytes([1 | (9 << 4)] * 16)
        # the low nibbles sit at 3·1 + m = 4, the high nibbles at 3·8 + m = 25
        self.assert_dequantizes_to(q.GGMLQuantizationType.Q4_1, d + m + qs,
                                   [4.0] * 16 + [28.0] * 16)

    def test_q5_0_reads_the_high_bits_from_qh(self):
        d = f16(2.0)
        qh = int(0b1).to_bytes(4, "little")     # bit 0 lifts value 0
        qs = bytes([5 | (9 << 4)] * 8) + bytes(8)   # every byte: low nibble 5 (-11), high nibble 9 (+1); 16 bytes
        raw = d + qh + qs                        # 22 bytes: 2 + 4 + 16
        got = q.dequantize(np.frombuffer(raw, np.uint8), q.GGMLQuantizationType.Q5_0)
        self.assertAlmostEqual(got[0], 10.0)    # (5 + 16 - 16) * 2: the high bit lifts the lowest value
        self.assertAlmostEqual(got[1], -22.0)   # plain code 5: (5 - 16) * 2
        self.assertAlmostEqual(got[16], -14.0)  # the high nibble of byte 0: (9 - 16) * 2, no high bit of its own
        self.assertAlmostEqual(got[4], -22.0)   # qh bit 4 is 0: value 4 keeps code 5's -22

    def test_bf16_round_trip(self):
        x = np.array([1.0, -0.5, 3.25], np.float32)
        raw = q.quantize(x, q.GGMLQuantizationType.BF16)
        self.assertTrue(np.array_equal(q.dequantize(raw, q.GGMLQuantizationType.BF16), x))

    def test_bf16_nan_quiets_to_the_msb(self):
        nan = np.float32(np.nan)
        raw = q.quantize(np.array([nan], np.float32), q.GGMLQuantizationType.BF16)
        self.assertTrue(np.isnan(q.dequantize(raw, q.GGMLQuantizationType.BF16)[0]))

    def test_q2_k_scale_block(self):
        """One Q2_K block: d = 2, dmin = 1, all sub-scales 0xF -> scale 15·d, min 15·dmin... assembled by hand."""
        raw = bytearray()
        raw += b"\xff" * (q.QK_K // 16)              # every scale nibble at max
        raw += b"\x00" * (q.QK_K // 4)               # all 2-bit codes 0
        raw += f16(2.0) + f16(1.0)                   # d, dmin
        got = q.dequantize(np.frombuffer(bytes(raw), np.uint8), q.GGMLQuantizationType.Q2_K)
        want = np.float32(np.float16(2.0) * 15) * np.float32(0) - np.float32(np.float16(1.0)) * 15
        self.assertTrue(np.allclose(got, [want] * q.QK_K, atol=0, rtol=0))

    def test_iq4_nl_nibbles(self):
        d = f16(2.0)
        raw = pad_to_blocks(q.GGMLQuantizationType.IQ4_NL, d + bytes([1 | (9 << 4)]))   # 32 nibbles, first two set
        got = q.dequantize(np.frombuffer(raw, np.uint8), q.GGMLQuantizationType.IQ4_NL)
        self.assertEqual(got.size, 32)

    def test_tensor_level_quantize_dequantize(self):
        x = np.random.default_rng(0).standard_normal(256).astype(np.float32)
        raw = q.quantize(x, q.GGMLQuantizationType.BF16)
        back = q.dequantize(raw, q.GGMLQuantizationType.BF16)
        self.assertEqual(raw.dtype, np.uint8)
        self.assertTrue(np.allclose(back, x.astype(np.float16).astype(np.float32), rtol=1e-2))


if __name__ == "__main__":
    unittest.main()
