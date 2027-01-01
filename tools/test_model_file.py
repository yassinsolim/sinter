"""The .basalt model file, on its own: the header, the section table and the parts' identities.

    python3 -m pytest tools/test_model_file.py
"""
import hashlib
import json
import struct
import tempfile
import unittest
from pathlib import Path

import model_file as mf  # noqa: E402


def entry(name: str, part: int, off: int, size: int, digest: bytes) -> tuple:
    return (name, part, off, size, digest)


class Parts(unittest.TestCase):
    def test_part_path_names_the_pack(self):
        self.assertEqual(mf.part_path("C:/p/mymodel-01.basalt", 0), "C:/p/mymodel-01.basalt")
        self.assertEqual(mf.part_path("C:/p/mymodel-01.basalt", 2), "C:/p/mymodel-03.basalt")
        self.assertEqual(mf.part_path("m-01.basalt", 10), "m-11.basalt")
        with self.assertRaisesRegex(ValueError, "not named -01"):
            mf.part_path("m.basalt", 1)

    def test_pack_id_is_the_hash_of_the_table(self):
        table = [entry("meta", 0, 0, 4, hashlib.sha256(b"meta").digest())]
        self.assertEqual(mf.pack_id_of(table),
                         __import__("hashlib").sha256(b"meta" + b"\0" + struct.pack("<BQQ", 0, 0, 4)
                                                      + table[0][4]).digest())

    def test_the_header_of_one_file_is_legacy(self):
        head = mf.build_header(0, 0, b"x" * 32, 4096, [entry("meta", 0, 0, 8, b"y" * 32)])
        magic, version, n_sections, file_bytes, part, extra, _pad, pack_id = mf.HEADER.unpack_from(head)
        self.assertEqual((magic, version, n_sections, file_bytes, part, extra),
                         (mf.MAGIC, mf.LEGACY_VERSION, 1, 4096, 0, 0))
        self.assertEqual(pack_id, b"x" * 32)

    def test_a_pack_in_parts_is_version_three_and_lists_the_parts(self):
        head = mf.build_header(0, 1, b"p" * 32, 8192,
                               [entry("meta", 0, 0, 8, b"d" * 32)], later=[4096])
        magic, version, *_ = mf.HEADER.unpack_from(head)
        self.assertEqual(version, mf.VERSION)
        _n, pack_id = mf.PART.unpack_from(head, mf.HEADER.size + mf.ENTRY.size)
        self.assertEqual(pack_id, b"p" * 32)


if __name__ == "__main__":
    unittest.main()
