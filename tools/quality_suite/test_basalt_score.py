"""basalt_score.py against a stand-in engine: the row files it leaves are this run's only."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

HERE = Path(__file__).resolve().parent
ENGINE = '''import sys
rows = sys.argv[sys.argv.index("--ppl-out") + 1]
print("READY", flush=True)
for line in sys.stdin:
    if line.startswith("QUIT"):
        break
    with open(rows, "a") as f:
        f.write("row\\n")
    print("DONE", flush=True)
'''


class RowFiles(unittest.TestCase):
    def test_an_earlier_runs_rows_are_not_left(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            save_file(dict(tokens=np.arange(6, dtype=np.int32), conv_off=np.array([0, 3, 6], np.int64),
                           row_off=np.array([0, 2, 4, 4, 6, 8, 8], np.int64)), str(d / "ref.safetensors"))
            (d / "pack").write_bytes(b"")
            (d / "engine.py").write_text(ENGINE)
            if os.name == "nt":
                engine = d / "engine.cmd"
                engine.write_text(f'@"{sys.executable}" "{d / "engine.py"}" %*\n')
            else:
                engine = d / "engine"
                engine.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{d / "engine.py"}" "$@"\n')
                engine.chmod(0o755)

            def score(*extra):
                subprocess.run([sys.executable, str(HERE / "basalt_score.py"), "--pack", str(d / "pack"), "--ref",
                                str(d / "ref.safetensors"), "--out", str(d / "out"), "--engine", str(engine), *extra],
                               check=True, capture_output=True, text=True, timeout=120)
                return sorted(p.name for p in (d / "out").glob("conv_*.txt"))
            self.assertEqual(score(), ["conv_0000.txt", "conv_0001.txt"])
            self.assertEqual(score("--limit", "1"), ["conv_0000.txt"])


if __name__ == "__main__":
    unittest.main()
