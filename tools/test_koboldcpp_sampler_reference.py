"""The sampler-reference chain step by step, without the engine.

    python3 -m unittest tools.test_koboldcpp_sampler_reference
"""
import math
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import koboldcpp_sampler_reference as s  # noqa: E402


def cands(logits):
    return list(enumerate(logits))


def peak(n=6, top=5.0, drop=1.0):
    """A falling logit row: top, then each one `drop` lower."""
    return [(i, top - i * drop) for i in range(n)]


def ps_of(c):
    p, _ = s.softmax(list(c), True)
    return p


class Steps(unittest.TestCase):
    def test_softmax_sums_to_one_and_sorts_when_asked(self):
        p, flag = s.softmax(cands([0.0, 3.0, 1.0]), False)
        self.assertAlmostEqual(sum(p), 1.0, places=12)
        self.assertTrue(flag)
        self.assertGreater(p[0], p[1])          # cands came back in falling order
        self.assertAlmostEqual(p[0], 0.8438, places=3)   # after sorting: exp(0), exp(-2), exp(-3) over their sum
        self.assertAlmostEqual(p[1], 0.1142, places=3)
        p_true, _ = s.softmax(cands([0.0, 3.0, 1.0]), True)   # "sorted": the row is taken as it lies
        self.assertAlmostEqual(p_true[1], 0.8438, places=3)   # the 3.0 logit is where it sits: not re-ordered
        self.assertAlmostEqual(p_true[0], 0.0420, places=3)

    def test_top_k_boundaries(self):
        row = peak()
        self.assertEqual(s.top_k(list(row), 0), row)     # 0 keeps all
        self.assertEqual(s.top_k(list(row), 99), row)
        self.assertEqual([i for i, _ in s.top_k(list(row), 3)], [0, 1, 2])

    def test_top_a_keeps_only_the_steep_head(self):
        c = cands([10.0] + [-10.0] * 5)
        kept, flag = s.top_a(list(c), 0.5, True)
        self.assertTrue(flag)
        self.assertEqual([i for i, _ in kept], [0])
        # a flat row keeps everything: no p_max^2 threshold can cut below the first
        flat = cands([0.0] * 4)
        kept, _ = s.top_a(flat, 0.5, True)
        self.assertEqual(len(kept), 4)

    def test_tail_free_cuts_where_the_curve_bends(self):
        # the running sum of the normalized second differences passes z between two points
        c = cands([6.0, 5.0, 4.0, 3.0] + [0.0] * 4)
        kept, _ = s.tail_free(list(c), 0.9, True)
        self.assertLess(len(kept), len(c))          # the flat tail is cut
        self.assertGreaterEqual(len(kept), 2)       # min keep 1 plus the first
        self.assertEqual(s.tail_free(list(c), 0.0, True)[0], c)  # 0 is off
        self.assertEqual(s.tail_free(list(c), 1.0, True)[0], c)  # 1 is off

    def test_typical_keeps_the_typical(self):
        c = cands([4.0, 0.0, 0.0, 0.0])
        kept, flag = s.typical(list(c), 0.5, True)
        self.assertFalse(flag)                          # re-ordered
        self.assertEqual([i for i, _ in kept][0], 0)
        self.assertEqual(s.typical(list(c), 0.0, True)[0], c)   # off

    def test_top_p_prefix(self):
        c = cands([4.0, 2.0, 0.0, -1.0])
        kept, _ = s.top_p(list(c), 0.9, True)      # p[0] = 0.86, p[0] + p[1] = 0.98
        self.assertEqual([i for i, _ in kept], [0, 1])
        self.assertEqual([i for i, _ in s.top_p(list(c), 0.8, True)[0]], [0])
        self.assertEqual(s.top_p(list(c), 1.0, True)[0], c)     # off

    def test_min_p_floor(self):
        # tokens at most 2 nat below the max are kept when t = e^-2
        c = cands([3.0, 1.5, 0.5, 0.0])
        kept, flag = s.min_p(list(c), math.exp(-2.0), True)
        self.assertTrue(flag)
        self.assertEqual([i for i, _ in kept], [0, 1])
        kept, _ = s.min_p(list(c), 0.0, True)
        self.assertEqual([i for i, _ in kept], [0, 1, 2, 3])

    def test_min_p_unsorted_uses_the_max_it_finds(self):
        c = cands([1.5, 3.0, 0.5, 0.0])
        kept, flag = s.min_p(list(c), math.exp(-2.0), False)
        self.assertFalse(flag)
        self.assertEqual({i for i, _ in kept}, {0, 1})

    def test_smooth_bends_the_curve(self):
        c = cands([2.0, 1.0, 0.0])
        out = s.smooth(list(c), 0.5, 1.0)
        self.assertEqual([i for i, _ in out], [0, 1, 2])
        self.assertEqual(out[0][1], 2.0)               # the top stays
        self.assertGreater(out[1][1], 1.0)             # pulled up toward the top
        self.assertEqual(out[2][1], 0.0)               # a zero logit is its own distance: unchanged
        self.assertEqual(s.smooth(list(c), 0.0, 1.0), c)

    def test_temperature_divides_and_temp_0_is_greedy(self):
        c = cands([2.0, 1.0, 0.0])
        out = s.temperature(list(c), 2.0, 0.0, 1.0)
        self.assertEqual(out[0], (0, 1.0))
        self.assertEqual(out[1], (1, 0.5))
        self.assertEqual(s.temperature(list(c), 0.0, 0.0, 1.0), c[:1])

    def test_entropy_temp_is_bounded_and_shapes_the_row(self):
        c = cands([3.0, 2.0, 1.0, 0.0])
        out = s.entropy_temp(list(c), 0.5, 1.5, 1.0, 0.0, 1.0)
        self.assertEqual([i for i, _ in out], [0, 1, 2, 3])
        # divided by a temperature t' in [0.5, 1.5]: the bottom logit scales too, exactly
        h_max = math.log(4.0)
        p = ps_of(list(c))
        ent = -sum(x * math.log(x) for x in p)
        t = 0.5 + 1.0 * (ent / h_max)
        self.assertAlmostEqual(out[0][1], 3.0 / t, places=6)
        self.assertAlmostEqual(out[3][1], 0.0, places=9)
        alone = s.entropy_temp(cands([1.0]), 0.5, 1.5, 1.0, 0.0, 1.0)
        self.assertEqual(alone, cands([1.0]))

    def test_xtc_bans_everything_above_the_threshold_but_the_last(self):
        c = cands([5.0, 4.0, 3.0, 0.0, 0.0])
        out, flag = s.xtc(list(c), 0.1, True, True)
        self.assertFalse(flag)                        # banned logits are out of order
        banned = [i for i, l in out if l <= -900.0]
        self.assertEqual(banned, [0])                 # p > 0.1 for two of them, the last of them survives
        self.assertEqual(out[1], (1, 4.0))
        self.assertEqual(s.xtc(list(c), 0.9, True, True)[0], c)   # thresh > 0.5 is off
        self.assertEqual(s.xtc(list(c), 0.1, False, True)[0], c)  # no roll
        self.assertEqual(s.xtc(cands([1.0]), 0.1, True, True)[0], cands([1.0]))


class WholeChain(unittest.TestCase):
    def peaked(self, **kw):
        rng = random.Random(11)
        logits = [rng.gauss(0.0, 0.2) for _ in range(50)]
        logits[0], logits[1], logits[2] = 6.0, 5.5, 5.0
        return s.Case("t", logits, **kw)

    def test_peaked_case_spreads_over_the_three_candidates(self):
        p = s.reference(self.peaked())
        self.assertAlmostEqual(sum(p), 1.0, places=12)
        self.assertEqual(len(p), 50)
        self.assertGreater(p[0], p[1])
        self.assertGreater(p[1], p[2])
        self.assertAlmostEqual(sum(p[:3]), 0.974, places=3)   # top_k=20 keeps its tail out of the softmax

    def test_low_temperature_concentrates(self):
        cold = s.reference(self.peaked(temperature=0.5))
        warm = s.reference(self.peaked())
        self.assertGreater(cold[0], warm[0])

    def test_reference_keeps_every_step_when_asked(self):
        case = self.peaked(top_a=0.05, tfs=0.9, typical=0.9, top_p=0.95, min_p=0.02,
                           xtc_prob=1.0, smooth_factor=0.2, top_k=40)
        p = s.reference(case)
        self.assertAlmostEqual(sum(p), 1.0, places=12)
        self.assertAlmostEqual(p[2], 1.0, places=6)   # xtc banned the two stronger candidates; the last survives
        self.assertEqual(sum(1 for x in p[:3] if x == 0.0), 2)


if __name__ == "__main__":
    unittest.main()
