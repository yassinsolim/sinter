"""The decode fixtures are one prompt each, ending where the model starts answering; the checks that run them against an
engine report what happened to it.

    python3 -m unittest tools.test_bench_fixtures
"""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import batch_identity  # noqa: E402
import gpu_identity  # noqa: E402
import serve_soak  # noqa: E402

BENCH = Path(__file__).resolve().parent.parent / "data" / "bench"
# DeepSeek-V4.1 chat mode (thinking off): BOS, <User>, the text, <Assistant>, </think>; no end-of-sentence token
DEEPSEEK_BOS, DEEPSEEK_USER, DEEPSEEK_ASSISTANT, DEEPSEEK_THINK_END, DEEPSEEK_EOS = 0, 128803, 128804, 128822, 1


def ids(path: Path) -> list[int]:
    lines = [l for l in path.read_text().splitlines() if l.strip()]
    assert len(lines) == 1, f"{path}: one prompt per file"
    return [int(x) for x in lines[0].split(",")]


class Fixtures(unittest.TestCase):
    def test_every_decode_fixture_is_one_prompt_of_token_ids(self):
        for d in [BENCH, *sorted(p for p in BENCH.iterdir() if p.is_dir())]:
            for name in ("conv", "struct", "prose"):
                with self.subTest(dir=d.name, fixture=name):
                    self.assertTrue(all(i >= 0 for i in ids(d / f"{name}.ids")))

    def test_deepseek_fixtures_end_at_the_generation_header(self):
        for name in ("conv", "struct", "prose"):
            with self.subTest(fixture=name):
                t = ids(BENCH / "deepseek41" / f"{name}.ids")
                self.assertEqual(t[:2], [DEEPSEEK_BOS, DEEPSEEK_USER])
                self.assertEqual(t[-2:], [DEEPSEEK_ASSISTANT, DEEPSEEK_THINK_END])
                self.assertNotIn(DEEPSEEK_EOS, t)


class EngineChecks(unittest.TestCase):
    def test_a_gpu_difference_names_the_log_folder(self):
        with tempfile.TemporaryDirectory() as logs:
            for mode, verdict in (([1, 3], "GPU DIFFERS"), ([1, 2], "GPU IDENTICAL")):
                out = io.StringIO()
                argv = ["gpu_identity", "engine", "--model", "m", "--mode-flags", "", "--prompts", "conv"]
                with self.subTest(verdict), mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(out), \
                        mock.patch.object(gpu_identity.tempfile, "mkdtemp", return_value=logs), \
                        mock.patch.object(gpu_identity, "run", side_effect=[[[1, 2]], [mode]]):
                    gpu_identity.main()
                    self.assertEqual(out.getvalue().splitlines()[-1], f"{verdict} (logs: {Path(logs)})")

    def test_a_request_to_a_dead_engine_is_an_engine_failure(self):
        with tempfile.TemporaryDirectory() as d:
            engine = batch_identity.Engine([sys.executable, "-c", "print('READY', flush=True)"], Path(d) / "log")
            engine.p.wait()
            with self.assertRaises(RuntimeError):
                engine.send("BGEN 0 1 1")
            engine.p.stdout.close()
            with contextlib.suppress(OSError):
                engine.p.stdin.close()

    def test_a_cancelled_stream_counts_the_tokens_it_produced(self):
        event = b"data: " + json.dumps({"choices": [{"delta": {"content": "x"}}]}).encode() + b"\n"
        response = mock.MagicMock(status=200)
        response.__iter__.return_value = iter([event] * 9)
        req = serve_soak.Req("openai", "cancel")
        with mock.patch.object(serve_soak, "served_model", return_value="m"), \
                mock.patch.object(serve_soak.http.client, "HTTPConnection") as connection:
            connection.return_value.getresponse.return_value = response
            serve_soak.stream("http://127.0.0.1:1", req, "hi", 64, cancel_after=4)
        self.assertTrue(req.cancelled)
        self.assertEqual(req.tokens, 4)


if __name__ == "__main__":
    unittest.main()
