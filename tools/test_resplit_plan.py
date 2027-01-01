"""The planning of a pack's parts: plan_parts and PartPlan, on their own.

    python3 -m pytest tools/test_resplit_plan.py
"""
import os
import sys
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import model_file as M  # noqa: E402


def limit_of(mib: int) -> int:
    """A part limit that holds `mib` MiB of sections (the header and the alignment above them)."""
    return M.HEADER_BYTES + (mib << 20) + M.SECTION_ALIGN


class PlanParts(unittest.TestCase):
    def test_sections_fill_parts_greedily(self):
        sizes = [("a", 4 << 20), ("b", 4 << 20), ("c", 4 << 20)]
        self.assertEqual(M.plan_parts(sizes, limit_of(8)), [["a", "b"], ["c"]])

    def test_a_section_bigger_than_a_part_alone_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "huge"):
            M.plan_parts([("huge", limit_of(2) + 1)], limit_of(2))

    def test_glue_holds_sections_together(self):
        sizes = [("a", 4 << 20), ("e1", 2 << 20), ("e2", 2 << 20)]
        limit = M.HEADER_BYTES + (6 << 20) + M.SECTION_ALIGN
        self.assertEqual(M.plan_parts(sizes, limit), [["a", "e1"], ["e2"]])
        self.assertEqual(M.plan_parts(sizes, limit, glue={"e1", "e2"}), [["a"], ["e1", "e2"]])

    def test_a_glued_atom_that_no_part_holds_is_an_error(self):
        sizes = [("e1", 6 << 20), ("e2", 6 << 20), ("meta", 2 << 20)]
        with self.assertRaisesRegex(ValueError, "e1 \\+ e2"):
            M.plan_parts(sizes, M.HEADER_BYTES + (6 << 20) + M.SECTION_ALIGN, glue={"e1", "e2"})

    def test_too_many_parts_is_an_error(self):
        tiny = [(f"s{i:03}", 1) for i in range(M.MAX_PARTS + 1)]
        with self.assertRaisesRegex(ValueError, "parts"):
            M.plan_parts(tiny, M.HEADER_BYTES + M.SECTION_ALIGN)


class PartPlan(unittest.TestCase):
    def test_each_section_knows_its_part_and_offset(self):
        info = {"a": (16, b"\0" * 32), "b": (16, b"\0" * 32)}
        pp = M.PartPlan(info, M.plan_parts([("a", 16), ("b", 16)], M.HEADER_BYTES + M.SECTION_ALIGN + 16))
        self.assertEqual(pp.where["a"], (0, M.SECTION_ALIGN))       # the first 2 MiB multiple after the header
        self.assertEqual(pp.where["b"], (1, M.SECTION_ALIGN))       # the second part has the same layout
        self.assertEqual(pp.sizes, [M.SECTION_ALIGN + 16, M.SECTION_ALIGN + 16])

    def test_one_part_is_a_plain_legacy_file_with_no_pack_id(self):
        info = {"a": (16, b"\0" * 32)}
        pp = M.PartPlan(info, M.plan_parts([("a", 16)], limit_of(16)))
        self.assertEqual(pp.pack_id, b"\0" * 32)
        head = pp.header(0)
        self.assertEqual(M.HEADER.unpack_from(head)[1], M.LEGACY_VERSION)

    def test_a_pack_in_parts_hashes_its_table(self):
        info = {"a": (16, b"\0" * 32), "b": (16, b"\0" * 32)}
        pp = M.PartPlan(info, M.plan_parts([("a", 16), ("b", 16)], M.HEADER_BYTES + M.SECTION_ALIGN + 16))
        self.assertEqual([n for n, *_ in pp.table], ["a", "b"])
        self.assertEqual(pp.pack_id, M.pack_id_of(pp.table))
        head = pp.header(0)
        self.assertEqual(M.HEADER.unpack_from(head)[1], M.VERSION)

    def test_paths_name_the_pack(self):
        one = M.PartPlan({"a": (16, b"\0" * 32)}, M.plan_parts([("a", 16)], limit_of(16)))
        self.assertEqual(one.paths("d", "m"), [os.path.join("d", "m.basalt")])
        many = M.PartPlan({"a": (16, b"\0" * 32), "b": (16, b"\0" * 32)},
                          M.plan_parts([("a", 16), ("b", 16)], M.HEADER_BYTES + M.SECTION_ALIGN + 16))
        paths = many.paths("d", "m")
        self.assertEqual(paths[0], os.path.join("d", "m-01.basalt"))
        self.assertEqual(paths[1], os.path.join("d", "m-02.basalt"))


if __name__ == "__main__":
    unittest.main()
