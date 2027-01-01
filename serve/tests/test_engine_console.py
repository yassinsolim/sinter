"""serve/engine/console.py: the STATS lines an engine sends and the parsers for each one."""
import unittest

from serve.engine.console import (
    COUNTS,
    GAP_COUNTS,
    parse_xgap,
    parse_xmap,
    parse_xslot,
)


class ParseXslot(unittest.TestCase):
    def test_a_slot_line_has_its_counts(self):
        line = "XSLOT 2 3 900 12 44 5 1 7/9"
        slot, counts = parse_xslot(line)
        self.assertEqual(slot, 2)
        self.assertEqual(counts, {"windows": 3, "tokens": 900, "hits": 12, "lookups": 44,
                                  "offloaded": 5, "files": 1, "accept": [(7, 9)]})

    def test_a_dash_counts_field_has_no_accept(self):
        _, counts = parse_xslot("XSLOT 0 1 2 3 4 5 6 -")
        self.assertEqual(counts["accept"], [])

    def test_a_short_line_is_none(self):
        self.assertIsNone(parse_xslot("XSLOT 1 2 3"))
        self.assertIsNone(parse_xslot("XGAP v=1"))


class ParseXmap(unittest.TestCase):
    def test_an_expert_map_has_homes_and_lookups(self):
        kind, total, homes, routed = parse_xmap("XMAP experts 576 00112 7,0,2,0,0")
        self.assertEqual((kind, total), ("experts", 576))
        self.assertEqual(homes, [0, 0, 1, 1, 2])
        self.assertEqual(routed, [7, 0, 2, 0, 0])

    def test_mismatched_homes_and_routed_are_rejected(self):
        self.assertIsNone(parse_xmap("XMAP experts 3 001 1,2"))

    def test_an_unknown_kind_is_rejected(self):
        self.assertIsNone(parse_xmap("XMAP layers 3 001 1,2,3"))


class ParseXgap(unittest.TestCase):
    def test_a_gap_line_has_its_counts_and_its_last_gaps(self):
        line = ("XGAP v=1 enabled=1 bar_ms=200 now_ms=5000 start_ms=0 "
                "counts=kv:2,emit:1,idle:0,window_gpu:0,cpu_offload:0,command:0,other:0 "
                "gap_max_ms=250 decode_busy_s=3.5 decode_tokens=90 "
                "last=1:4000:150.0:kv:slot4 last=2:4800:75.5:emit:slot2 slots=1:0.5,2:0.25")
        gap = parse_xgap(line)
        self.assertEqual(gap["counts"], dict.fromkeys(GAP_COUNTS, 0) | {"kv": 2, "emit": 1})
        self.assertEqual(gap["last"][-1], {"slot": 2, "t_ms": 4800, "gap_ms": 75.5,
                                           "cause": "emit", "site": "slot2"})
        self.assertEqual(gap["slots"], {"1": 0.5, "2": 0.25})

    def test_a_repeated_or_missing_cause_is_rejected(self):
        base = ("XGAP v=1 enabled=1 bar_ms=200 now_ms=5000 start_ms=0 counts={} "
                "gap_max_ms=250 decode_busy_s=3.5 decode_tokens=90 last=- slots=-")
        self.assertIsNone(parse_xgap(base.format("kv:2,kv:3")))
        self.assertIsNone(parse_xgap(base.format("kv:2")))

    def test_an_unknown_cause_is_ignored(self):
        known = ",".join(f"{c}:1" for c in GAP_COUNTS)
        line = ("XGAP v=1 enabled=1 bar_ms=200 now_ms=5000 start_ms=0 "
                f"counts=new_thing:5,{known} "
                "gap_max_ms=250 decode_busy_s=3.5 decode_tokens=90 last=- slots=-")
        gap = parse_xgap(line)
        self.assertEqual(set(gap["counts"]), set(GAP_COUNTS))


if __name__ == "__main__":
    unittest.main()
