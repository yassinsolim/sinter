"""sinter-serve over real sockets: the server built from its own source with a scripted engine (tests/metal/stub_engine.cpp)
in place of the Metal one, so it runs on any POSIX host with a C++20 compiler."""
import http.client
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ["tools/sinter_serve.cpp", "tests/metal/stub_engine.cpp", "src/core/model_file.cpp", "src/ngram/ple_reader.cpp",
           "src/platform/file.cpp", "src/platform/memory.cpp", "src/platform/memory_advise.cpp",
           "src/platform/memory_available.cpp", "src/platform/direct_file.cpp", "src/platform/system.cpp",
           "src/platform/cpu.cpp", "src/platform/process.cpp"]
COMPILER = next((c for c in (os.environ.get("CXX"), "c++", "g++", "clang++") if c and shutil.which(c)), None)
WEATHER = {"type": "function", "function": {"name": "write", "parameters": {"type": "object", "properties": {
    "path": {"type": "string"}, "content": {"type": "string"}, "mode": {"type": "integer"},
    "force": {"type": "boolean"}, "note": {"type": ["string", "null"]}, "tags": {"type": "array"}}}}}


def call_text(name: str, **params: str) -> str:
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params.items())
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


def split(text: str, size: int = 3) -> list[bytes]:
    """`text` as tokens of `size` bytes, which cut tags and UTF-8 characters anywhere."""
    raw = text.encode()
    return [raw[i:i + size] for i in range(0, len(raw), size)]


@unittest.skipIf(sys.platform == "win32" or COMPILER is None, "needs a POSIX host with a C++ compiler")
class ServerCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build = tempfile.TemporaryDirectory()
        cls.addClassCleanup(build.cleanup)
        cls.binary = Path(build.name) / "sinter-serve"
        missing = [s for s in SOURCES if not (ROOT / s).exists()]
        cls.assertFalse(cls(), missing)
        subprocess.run([COMPILER, "-std=c++20", "-O0", "-Wall", "-Wextra", "-Werror", "-pthread", "-Iinclude", "-Isrc/gpu/metal",
                        *SOURCES, "-o", str(cls.binary)], cwd=ROOT, check=True)

    def runTest(self):
        """Lets setUpClass use an instance's assertions."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.model = Path(tmp.name) / "model"
        self.log = Path(tmp.name) / "model.log"
        self.script()
        self.proc = None

    def script(self, pieces=(b"ok",), **more) -> None:
        self.model.write_text(json.dumps({"pieces": " ".join(p.hex() for p in pieces), **more}))

    def start(self, *flags: str) -> None:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.proc = subprocess.Popen(
            [self.binary, "--model", self.model, "--metallib", "x", "--port", str(self.port), "--cache-dir", self.model.parent,
             *flags], stderr=subprocess.PIPE, text=True)
        self.addCleanup(self.proc.stderr.close)
        self.addCleanup(self.proc.wait)
        self.addCleanup(self.proc.kill)
        while "Listening on" not in (line := self.proc.stderr.readline()):
            self.assertTrue(line, "the server exited before it listened")

    def request(self, method: str, path: str, body=None, headers=None, timeout: float = 10):
        if self.proc is None:
            self.start()
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        self.addCleanup(conn.close)
        conn.request(method, path, body if body is None or isinstance(body, (str, bytes)) else json.dumps(body), headers or {})
        return conn.getresponse()

    def chat(self, **body) -> tuple[int, dict]:
        r = self.request("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], **body})
        return r.status, json.loads(r.read())

    def stream(self, path: str = "/v1/chat/completions", **body) -> list[dict]:
        r = self.request("POST", path, {"messages": [{"role": "user", "content": "hi"}], "stream": True, **body})
        self.assertEqual(r.status, 200)
        self.assertEqual(r.getheader("Content-Type"), "text/event-stream")
        events = [e.removeprefix("data: ") for e in r.read().decode("utf-8").split("\n\n") if e]
        self.done = events[-1] == "[DONE]"
        return [json.loads(e) for e in events if e != "[DONE]"]

    def message(self, stream: bool, **body) -> dict:
        """The assistant message either form of a reply carries, with its finish_reason."""
        if not stream:
            choice = self.chat(**body)[1]["choices"][0]
            return {"content": choice["message"]["content"], "reasoning": choice["message"].get("reasoning_content", ""),
                    "calls": choice["message"].get("tool_calls", []), "finish": choice["finish_reason"]}
        out = {"content": "", "reasoning": "", "calls": [], "finish": None}
        for event in self.stream(**body):
            choice = event["choices"][0]
            out["content"] += choice["delta"].get("content", "")
            out["reasoning"] += choice["delta"].get("reasoning_content", "")
            for call in choice["delta"].get("tool_calls", []):
                self.assertEqual(call.pop("index"), len(out["calls"]))
                out["calls"].append(call)
            out["finish"] = choice["finish_reason"] or out["finish"]
        return out

    def both(self, **body):
        for stream in (False, True):
            with self.subTest(stream=stream):
                yield self.message(stream, **body)

    def events(self, kind: str) -> list[str]:
        lines = self.log.read_text().splitlines() if self.log.exists() else []
        return [line.removeprefix(kind).strip() for line in lines if line.split(" ")[0] == kind]

    def prompt(self) -> str:
        return bytes.fromhex(self.events("prompt")[-1]).decode()

    def until(self, what, seconds: float = 5):
        deadline = time.monotonic() + seconds
        while not (got := what()):
            self.assertLess(time.monotonic(), deadline, "timed out")
            time.sleep(0.02)
        return got


class Replies(ServerCase):
    def test_a_character_split_over_tokens_arrives_whole(self):
        self.script(split("naïve 🙂 漢字", 1))
        for m in self.both():
            self.assertEqual(m["content"], "naïve 🙂 漢字")

    def test_a_character_cut_by_max_tokens_is_still_valid_utf8(self):
        self.script(split("a🙂", 1))
        for m in self.both(max_tokens=3):
            self.assertEqual((m["content"], m["finish"]), ("a\ufffd", "length"))

    def test_reasoning_is_split_from_content(self):
        self.script([b"<think>", b"hm", b"</think>", b"\n\n", b"yes"])
        for m in self.both():
            self.assertEqual((m["reasoning"], m["content"], m["finish"]), ("hm", "yes", "stop"))

    def test_a_think_tag_inside_the_answer_is_text(self):
        self.script(split("The <think> tag opens it."))
        for m in self.both():
            self.assertEqual((m["reasoning"], m["content"]), ("", "The <think> tag opens it."))

    def test_a_stop_string_over_several_tokens_never_shows(self):
        self.script([b"one", b" E", b"N", b"D two"])
        for m in self.both(stop=["END"]):
            self.assertEqual((m["content"], m["finish"]), ("one ", "stop"))

    def test_the_start_of_a_stop_string_that_does_not_come_is_kept(self):
        self.script([b"one", b" E", b"N"])
        for m in self.both(stop="END"):
            self.assertEqual(m["content"], "one EN")

    def test_ids_differ_between_replies(self):
        self.script(split(call_text("write", path="a")))
        a, b = (self.chat(tools=[WEATHER])[1] for _ in range(2))
        self.assertNotEqual(a["id"], b["id"])
        ids = [r["choices"][0]["message"]["tool_calls"][0]["id"] for r in (a, b)]
        self.assertNotEqual(*ids)
        self.assertLess(abs(a["created"] - time.time()), 60)
        chunks = self.stream()
        self.assertEqual(len({(c["id"], c["created"]) for c in chunks}), 1)

    def test_text_completions_stream(self):
        self.script(split("plain <think> text"))
        chunks = self.stream("/v1/completions", prompt="p")
        self.assertTrue(self.done)
        self.assertEqual({c["object"] for c in chunks}, {"text_completion"})
        self.assertEqual("".join(c["choices"][0]["text"] for c in chunks), "plain <think> text")
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")
        self.assertEqual(self.prompt(), "p")


class ToolCalls(ServerCase):
    def args(self, message: dict) -> list[dict]:
        self.assertEqual(message["finish"], "tool_calls")
        return [json.loads(c["function"]["arguments"]) for c in message["calls"]]

    def test_values_follow_the_declared_types(self):
        self.script(split("Sure.\n" + call_text("write", path="123", content='{"a": 1}', mode="7", force="true", note="null",
                                                tags='["x"]')))
        for m in self.both(tools=[WEATHER]):
            self.assertEqual(self.args(m), [{"path": "123", "content": '{"a": 1}', "mode": 7, "force": True, "note": None,
                                             "tags": ["x"]}])
            self.assertEqual(m["content"], "Sure.\n")

    def test_a_referenced_schema_declares_the_type(self):
        tool = {"type": "function", "function": {"name": "f", "parameters": {
            "type": "object", "$defs": {"Level": {"type": "string", "enum": ["1", "2"]}, "Loop": {"$ref": "#/$defs/Loop"}},
            "properties": {"a": {"$ref": "#/$defs/Level"}, "b": {"anyOf": [{"$ref": "#/$defs/Level"}, {"type": "null"}]},
                           "c": {"$ref": "#/$defs/Loop"}}}}}
        self.script(split(call_text("f", a="1", b="2", c="3")))
        for m in self.both(tools=[tool]):
            self.assertEqual(self.args(m), [{"a": "1", "b": "2", "c": 3}])

    def test_arguments_are_json_whatever_the_model_wrote(self):
        self.script(split(call_text("write", mode="007", tags='["a\nb"]', other="1e999", more="0.1")))
        for m in self.both(tools=[WEATHER]):
            self.assertEqual(self.args(m), [{"mode": "007", "tags": ["a\nb"], "other": "1e999", "more": 0.1}])

    def test_a_value_may_hold_the_call_tags(self):
        value = "see </tool_call> and </parameter> here"
        self.script(split(call_text("write", content=value)))
        for m in self.both(tools=[WEATHER]):
            self.assertEqual(self.args(m), [{"content": value}])

    def test_two_calls_and_the_text_after_them(self):
        self.script(split(call_text("write", path="a") + "\n" + call_text("write", path="b") + "\nDone."))
        for m in self.both(tools=[WEATHER]):
            self.assertEqual(self.args(m), [{"path": "a"}, {"path": "b"}])
            self.assertEqual(m["content"], "Done.")
            self.assertEqual(len({c["id"] for c in m["calls"]}), 2)

    def test_a_call_cut_short_is_shown_as_text(self):
        text = "<tool_call>\n<function=write>\n<parameter=content>\nabc"
        self.script(split(text))
        for m in self.both(tools=[WEATHER], max_tokens=len(split(text))):
            self.assertEqual((m["content"], m["calls"], m["finish"]), (text, [], "length"))

    def test_without_tools_a_call_is_text(self):
        text = call_text("write", path="a")
        self.script(split(text))
        for body in ({}, {"tools": [WEATHER], "tool_choice": "none"}):
            for m in self.both(**body):
                self.assertEqual((m["content"], m["calls"]), (text, []))
                self.assertNotIn("<tools>", self.prompt())

    def test_a_named_tool_choice_opens_the_call(self):
        self.script(split("<parameter=path>\na\n</parameter>\n</function>\n</tool_call>"))
        for m in self.both(tools=[WEATHER], tool_choice={"type": "function", "function": {"name": "write"}}):
            self.assertEqual(self.args(m), [{"path": "a"}])
            self.assertTrue(self.prompt().endswith("<|im_start|>assistant\n<tool_call>\n<function=write>\n"))

    def test_a_tool_choice_that_cannot_be_met_is_refused(self):
        for choice in ({"type": "function", "function": {"name": "nope"}}, "sometimes", 3):
            self.assertEqual(self.chat(tools=[WEATHER], tool_choice=choice)[0], 400, choice)
        self.assertEqual(self.chat(tool_choice="required")[0], 400)


class Prompts(ServerCase):
    def test_every_message_and_tool_reaches_the_prompt(self):
        messages = [{"role": "user", "content": f"m{i}."} for i in range(200)]
        tools = [{"type": "function", "function": {"name": f"t{i}.", "parameters": {"enum": list(range(100))}}} for i in range(80)]
        self.assertEqual(self.chat(messages=messages, tools=tools)[0], 200)
        prompt = self.prompt()
        self.assertEqual([m for m in range(200) if f"\nm{m}.<|im_end|>" not in prompt], [])
        self.assertEqual([t for t in range(80) if f'"t{t}."' not in prompt], [])
        self.assertIn("98,99]", prompt)

    def test_a_tool_round_is_written_as_the_model_was_trained(self):
        call = {"id": "1", "type": "function", "function": {"name": "f", "arguments": '{"x": 0.1}'}}
        as_object = {"id": "2", "type": "function", "function": {"name": "f", "arguments": {"y": "z"}}}
        self.chat(messages=[
            {"role": "developer", "content": "rules"}, {"role": "user", "content": [{"type": "text", "text": "go"}]},
            {"role": "assistant", "content": None, "tool_calls": [call, as_object]},
            {"role": "tool", "tool_call_id": "1", "content": "A"}, {"role": "tool", "tool_call_id": "2", "content": "B"}])
        self.assertEqual(self.prompt(), (
            "<|im_start|>system\nrules<|im_end|>\n<|im_start|>user\ngo<|im_end|>\n<|im_start|>assistant\n"
            "<tool_call>\n<function=f>\n<parameter=x>\n0.1\n</parameter>\n</function>\n</tool_call>\n"
            "<tool_call>\n<function=f>\n<parameter=y>\nz\n</parameter>\n</function>\n</tool_call><|im_end|>\n"
            "<|im_start|>user\n<tool_response>\nA\n</tool_response>\n<tool_response>\nB\n</tool_response><|im_end|>\n"
            "<|im_start|>assistant\n"))

    def test_max_tokens_and_seed_out_of_range(self):
        for asked, got in ((2 ** 32, 2 ** 32 - 1), (1e300, 2 ** 32 - 1), (-5, 1), (None, 2048), (9, 9)):
            self.chat(max_tokens=asked)
            self.assertEqual(int(self.events("max_tokens")[-1]), got, asked)
        for asked, got in ((-1, 0), (5, 5)):
            self.chat(seed=asked)
            self.assertEqual(int(self.events("seed")[-1]), got, asked)


class Refusals(ServerCase):
    def test_a_malformed_request_is_a_400_and_loads_nothing(self):
        user = {"role": "user", "content": "hi"}
        image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
        bodies = ["", "{", "[]", "3", "{}", {"messages": []}, {"messages": "hi"}, {"messages": ["hi"]},
                  {"messages": [{"role": "user", "content": 5}]}, {"messages": [{"role": "wizard", "content": "x"}]},
                  {"messages": [{"role": "user", "content": [image]}]}, {"messages": [user], "tools": {}},
                  {"messages": [user], "stop": 5}]
        for body in bodies:
            with self.subTest(body=body):
                r = self.request("POST", "/v1/chat/completions", body)
                error = json.loads(r.read())["error"]
                self.assertEqual((r.status, error["type"]), (400, "invalid_request_error"))
                self.assertTrue(error["message"])
        for body in ({}, {"prompt": 5}, {"prompt": ["a", "b"]}):
            self.assertEqual(self.request("POST", "/v1/completions", body).status, 400, body)
        self.assertEqual(self.events("load"), [])

    def test_a_prompt_the_engine_refuses_is_a_400_in_both_forms(self):
        self.script(error="prompt length (9) exceeds max_seq (8)")
        for stream in (False, True):
            status, body = self.chat(stream=stream)
            self.assertEqual((status, body["error"]["message"]), (400, "prompt length (9) exceeds max_seq (8)"))

    def test_an_engine_fault(self):
        self.script([b"a", b"b"], throw_at=1)
        status, body = self.chat()
        self.assertEqual((status, body["error"]["message"]), (500, "stub GPU fault"))
        events = self.stream()
        self.assertEqual(events[-1]["error"]["message"], "stub GPU fault")
        self.assertFalse(self.done)
        self.script()
        self.assertEqual(self.chat()[0], 200)

    def test_a_failed_load_gives_its_memory_back(self):
        self.script(load_error="out of memory")
        self.assertEqual(self.chat()[0], 500)
        self.assertEqual(self.events("unload"), [""])
        self.assertEqual(json.loads(self.request("GET", "/health").read())["loaded"], False)

    def test_body_framing(self):
        self.start()
        for headers, status in (("Transfer-Encoding: chunked", 411), ("Content-Length: -1", 400), ("Content-Length: 5x", 400),
                                ("Content-Length: 99999999999", 413)):
            with self.subTest(headers=headers), socket.create_connection(("127.0.0.1", self.port), timeout=5) as s:
                s.sendall(f"POST /v1/chat/completions HTTP/1.1\r\n{headers}\r\n\r\n5\r\nhello\r\n0\r\n\r\n".encode())
                self.assertEqual(int(s.makefile("rb").readline().split()[1]), status)

    def test_a_web_page_is_refused(self):
        for headers in ({"Origin": "https://example.com"}, {"Origin": "null"}, {"Host": "example.com"},
                        {"Host": "127.0.0.1.example.com:8080"}, {"Host": ""}):
            for method, path in (("GET", "/v1/models"), ("POST", "/models/unload"), ("POST", "/v1/completions")):
                with self.subTest(headers=headers, path=path):
                    self.assertEqual(self.request(method, path, {"prompt": "hi"}, headers).status, 403)
        self.assertEqual(self.events("load"), [])

    def test_the_servers_own_names_are_served(self):
        for host in ("127.0.0.1", "LocalHost:8080", "192.168.1.5:8080", "[::1]:8080"):
            self.assertEqual(self.request("GET", "/health", headers={"Host": host}).status, 200, host)


class Connections(ServerCase):
    def open_chat(self, **body) -> socket.socket:
        text = json.dumps({"messages": [{"role": "user", "content": "hi"}], **body})
        s = socket.create_connection(("127.0.0.1", self.port), timeout=10)
        self.addCleanup(s.close)
        s.sendall(f"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {len(text)}\r\n\r\n{text}".encode())
        return s

    def test_a_silent_client_blocks_nobody(self):
        self.start()
        with socket.create_connection(("127.0.0.1", self.port)):
            self.assertEqual(self.request("GET", "/health", timeout=3).status, 200)
            self.assertEqual(self.chat()[0], 200)

    def test_health_answers_during_a_generation(self):
        self.script([b"x"] * 100, piece_ms=50)
        self.start()
        self.open_chat()
        self.until(lambda: self.events("prompt"))
        for path in ("/health", "/v1/models", "/props"):
            self.assertEqual(self.request("GET", path, timeout=2).status, 200, path)
        self.assertEqual(self.events("end"), [])

    def test_a_client_that_leaves_ends_its_generation(self):
        call = split(call_text("write", content="x" * 900))
        for body in ({}, {"stream": True}, {"stream": True, "tools": [WEATHER]}):
            for phase in ({"prefill_ms": 5000}, {"piece_ms": 20}):
                with self.subTest(body=list(body), phase=phase):
                    self.log.unlink(missing_ok=True)
                    self.script(call, **phase)
                    if self.proc is None:
                        self.start()
                    s = self.open_chat(**body)
                    self.until(lambda: self.events("prompt"))
                    time.sleep(0.2)
                    s.close()
                    self.until(lambda: self.events("end"), 2)

    def test_a_client_that_left_the_queue_is_not_served(self):
        self.script([b"x"] * 30, piece_ms=20)
        self.start()
        self.open_chat()
        self.until(lambda: self.events("prompt"))
        self.open_chat().close()
        self.assertEqual(self.chat(max_tokens=1)[0], 200)
        self.assertEqual(len(self.events("prompt")), 2)

    def test_requests_run_one_at_a_time(self):
        self.script([b"x"] * 5, piece_ms=20)
        self.start()
        clients = [self.open_chat() for _ in range(6)]
        for s in clients:
            self.assertIn(b"200 OK", s.makefile("rb").readline())
        order = [line.split(" ")[0] for line in self.log.read_text().splitlines() if line.split(" ")[0] in ("prompt", "end")]
        self.assertEqual(order, ["prompt", "end"] * 6)

    def test_sigterm_ends_a_generation_and_the_server(self):
        self.script([b"x"] * 1000, piece_ms=20)
        self.start()
        s = self.open_chat()
        self.until(lambda: self.events("prompt"))
        self.proc.send_signal(signal.SIGTERM)
        self.assertEqual(self.proc.wait(timeout=5), 0)
        self.assertIn(b"503", s.makefile("rb").readline())


class CommandLine(ServerCase):
    def fails(self, *flags: str) -> str:
        r = subprocess.run([self.binary, "--model", self.model, "--metallib", "x", *flags], capture_output=True, text=True, timeout=5)
        self.assertEqual(r.returncode, 1)
        return r.stderr

    def test_localhost_listens_on_loopback_only(self):
        self.start("--host", "localhost")
        self.assertEqual(self.request("GET", "/health").status, 200)
        if not Path("/proc/net/tcp").exists():
            self.skipTest("no /proc/net/tcp to read the listening address from")
        listening = re.findall(rf"^\s*\d+: ([0-9A-F]+):{self.port:04X} 0+:0000 0A", Path("/proc/net/tcp").read_text(), re.M)
        self.assertEqual(listening, ["0100007F"])

    def test_a_flag_that_cannot_be_used_is_an_error(self):
        for flags in (["--host", "no such host"], ["--port", "http"], ["--port", "70000"], ["--ctx-size", "0"], ["--ctx-size", "8k"],
                      ["--sleep-idle-seconds", "-1"], ["--idle-seconds", "60"], ["--port"]):
            with self.subTest(flags=flags):
                self.assertIn(flags[0], self.fails(*flags))


if __name__ == "__main__":
    unittest.main()
