"""How the HTTP server answers when a request fails, plus OOM recovery and tight-memory detection.
Runs anywhere (no GPU, no model): MLX is stubbed when it isn't installed, and a scripted engine stands in for the
real one.

    python3 -m unittest discover tests
"""
import http.client
import json
import os
import queue
import sys
import threading
import types
import unittest
from http.server import ThreadingHTTPServer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "engine"))

try:
    import mlx.core  # noqa: F401
    import mlx_lm.sample_utils  # noqa: F401
except ImportError:                       # not a Mac with MLX: the server module only needs the names at import
    mlx = types.ModuleType("mlx")
    mlx.core = types.ModuleType("mlx.core")
    mlx.core.clear_cache = lambda: None
    mlx_lm = types.ModuleType("mlx_lm")
    mlx_lm.sample_utils = types.ModuleType("mlx_lm.sample_utils")
    mlx_lm.sample_utils.make_sampler = lambda **kw: (lambda logits: logits)
    sys.modules.update({"mlx": mlx, "mlx.core": mlx.core, "mlx_lm": mlx_lm,
                        "mlx_lm.sample_utils": mlx_lm.sample_utils})

import server  # noqa: E402
from families import ContextFull  # noqa: E402

METAL_OOM = RuntimeError("[METAL] Command buffer execution failed: Insufficient Memory "
                         "(00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)")
VOCAB = {10: "Hel", 11: "lo", 12: "!"}


class Tok:
    def apply_chat_template(self, msgs, **kw):
        return "prompt"

    def encode(self, text, add_special_tokens=True):
        return [1, 2, 3]

    def decode(self, ids):
        return "".join(VOCAB.get(i, "") for i in ids)


class Parser:
    def process_token(self, tok):
        return types.SimpleNamespace(visible_text=VOCAB.get(tok, ""), is_stop=False)

    def finalize(self):
        return types.SimpleNamespace(visible_text="", tool_calls=[])


def stats(n, finish="stop"):
    return {"prompt_n": 3, "cache_n": 0, "prompt_ms": 1.0, "prompt_per_second": 1.0, "predicted_n": n,
            "predicted_ms": 1.0, "predicted_per_second": 1.0, "finish": finish, "draft_checks": 0, "draft_n": 0,
            "draft_accepted": 0}


class FakeEngine:
    """Runs each request as `script` says: token ids to emit, then "done" or an exception."""

    ctx = 4096
    model = None
    model_path = "fake"

    def __init__(self):
        self.tok = Tok()
        self.family = types.SimpleNamespace(output_parser=lambda tok, path: Parser())
        self.script = ([10, 11], "done")

    def submit(self, req):
        toks, end = self.script

        def run():
            out = []
            for t in toks:
                out.append(t)
                if req.on_token is not None:
                    req.on_token(t)
            if isinstance(end, BaseException):
                req.events.put(("error", end))
            else:
                req.events.put(("done", out, stats(len(out))))

        threading.Thread(target=run, daemon=True).start()


class ServerErrors(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        server.ENGINE = FakeEngine()
        server.WORKER = server.EngineThread()
        server.log.disabled = True
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def post(self, path, body, script, conn=None):
        server.ENGINE.script = script
        c = conn or http.client.HTTPConnection("127.0.0.1", self.srv.server_address[1], timeout=10)
        c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
        r = c.getresponse()
        out = r.status, r.getheader("Content-Type"), r.read().decode()
        if conn is None:
            c.close()
        return out

    def chat(self, script, stream, conn=None):
        body = {"messages": [{"role": "user", "content": "hi"}], "stream": stream}
        return self.post("/v1/chat/completions", body, script, conn)

    @staticmethod
    def events(text):
        return [line[6:] for line in text.split("\n") if line.startswith("data: ")]

    # -- success paths: unchanged ---------------------------------------------------------------------------------
    def test_stream_ok(self):
        status, ctype, text = self.chat(([10, 11], "done"), stream=True)
        self.assertEqual((status, ctype), (200, "text/event-stream"))
        ev = self.events(text)
        self.assertEqual(ev[-1], "[DONE]")
        chunks = [json.loads(e) for e in ev[:-1]]
        self.assertEqual(chunks[0]["choices"][0]["delta"], {"role": "assistant", "content": ""})
        self.assertEqual("".join(c["choices"][0]["delta"].get("content", "") for c in chunks), "Hello")
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")
        self.assertEqual(chunks[-1]["usage"]["completion_tokens"], 2)

    def test_stream_ok_no_visible_text(self):
        status, _, text = self.chat(([], "done"), stream=True)
        self.assertEqual(status, 200)
        ev = self.events(text)
        self.assertEqual(json.loads(ev[0])["choices"][0]["delta"], {"role": "assistant", "content": ""})
        self.assertEqual(ev[-1], "[DONE]")

    def test_non_stream_ok(self):
        status, _, text = self.chat(([10, 11, 12], "done"), stream=False)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(text)["choices"][0]["message"]["content"], "Hello!")

    # -- failure before any output: an error status -----------------------------------------------------------------
    def test_stream_oom_before_output_is_503(self):
        status, ctype, text = self.chat(([], METAL_OOM), stream=True)
        self.assertEqual((status, ctype), (503, "application/json"))
        err = json.loads(text)["error"]
        self.assertEqual((err["type"], err["code"]), ("server_error", "out_of_memory"))
        self.assertIn("Insufficient Memory", err["message"])

    def test_stream_error_before_output_is_500(self):
        status, _, text = self.chat(([], ValueError("boom")), stream=True)
        self.assertEqual(status, 500)
        self.assertEqual(json.loads(text)["error"], {"message": "ValueError: boom", "type": "server_error"})

    def test_stream_context_full_is_400(self):
        status, _, text = self.chat(([], ContextFull("prompt is 5000 tokens; context is 4096")), stream=True)
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(text)["error"]["type"], "exceed_context_size_error")

    def test_non_stream_oom_is_503(self):
        status, _, text = self.chat(([10], METAL_OOM), stream=False)
        self.assertEqual(status, 503)
        self.assertEqual(json.loads(text)["error"]["code"], "out_of_memory")

    def test_completion_oom_is_503(self):
        status, _, text = self.post("/completion", {"prompt": "hi", "n_predict": 4}, ([], METAL_OOM))
        self.assertEqual(status, 503)
        self.assertEqual(json.loads(text)["error"]["code"], "out_of_memory")

    def test_error_after_ok_on_same_connection(self):
        c = http.client.HTTPConnection("127.0.0.1", self.srv.server_address[1], timeout=10)
        self.assertEqual(self.chat(([10], "done"), stream=False, conn=c)[0], 200)
        self.assertEqual(self.chat(([], METAL_OOM), stream=False, conn=c)[0], 503)
        c.close()

    # -- failure mid-stream: an SSE error event, never fake content ---------------------------------------------------
    def test_stream_oom_mid_stream_is_error_event(self):
        status, _, text = self.chat(([10, 11], METAL_OOM), stream=True)
        self.assertEqual(status, 200)
        ev = self.events(text)
        self.assertNotIn("[DONE]", ev)
        chunks = [json.loads(e) for e in ev[:-1]]
        self.assertEqual("".join(c["choices"][0]["delta"].get("content", "") for c in chunks), "Hello")
        self.assertTrue(all(c["choices"][0]["finish_reason"] is None for c in chunks))
        err = json.loads(ev[-1])["error"]
        self.assertEqual(err["code"], "out_of_memory")
        self.assertNotIn("[error:", text)


class Classify(unittest.TestCase):
    def test_out_of_memory(self):
        for e in (METAL_OOM, MemoryError(), RuntimeError("[metal::malloc] Unable to allocate 4294967296 bytes")):
            self.assertEqual(server.api_error(e)[0], 503, e)

    def test_other(self):
        self.assertEqual(server.api_error(RuntimeError("shape mismatch"))[0], 500)
        self.assertEqual(server.api_error(server.BadRequest("x"))[0], 400)
        self.assertEqual(server.api_error(ContextFull("x"))[0], 400)


class OOMRecoveryAndMemory(unittest.TestCase):
    def test_recover_after_error_evicts_idle_and_releases_vision(self):
        calls = {"clear": 0, "vision": 0, "decoder_end": 0}
        orig_clear = getattr(server.mx, "clear_cache", None)
        server.mx.clear_cache = lambda: calls.__setitem__("clear", calls["clear"] + 1)
        try:
            eng = server.Engine.__new__(server.Engine)
            eng.dec_seq = object()
            eng.decoder = types.SimpleNamespace(end=lambda: calls.__setitem__("decoder_end", calls["decoder_end"] + 1))
            eng.group = types.SimpleNamespace(rows=["row"], cache="batch_cache")
            eng.model = object()
            eng.family = types.SimpleNamespace(release_vision=lambda m: calls.__setitem__("vision", calls["vision"] + 1))

            in_flight = types.SimpleNamespace(cache="kv1", snap=("s1",), events=queue.Queue())
            idle_req = types.SimpleNamespace(cache="kv_idle", snap=("s_idle",), events=queue.Queue())
            eng.prefilling = [in_flight]
            eng.decoding = []
            eng.idle = [idle_req]

            eng._recover_after_error(METAL_OOM)

            self.assertEqual(eng.prefilling, [])
            self.assertEqual(eng.decoding, [])
            self.assertEqual(eng.idle, [])
            self.assertIsNone(eng.dec_seq)
            self.assertEqual(eng.group.rows, [])
            self.assertIsNone(eng.group.cache)
            self.assertIsNone(in_flight.cache)
            self.assertIsNone(in_flight.snap)
            self.assertIsNone(idle_req.cache)
            self.assertIsNone(idle_req.snap)
            self.assertEqual(in_flight.events.get_nowait(), ("error", METAL_OOM))
            self.assertEqual(calls, {"clear": 1, "vision": 1, "decoder_end": 1})
        finally:
            if orig_clear is not None:
                server.mx.clear_cache = orig_clear

    def test_tight_memory_stays_true_on_24gb_even_with_raised_wired_limit(self):
        gib = 2**30
        self.assertTrue(server._tight_memory(14 * gib, 16 * gib))
        self.assertTrue(server._tight_memory(18 * gib, 24 * gib))
        self.assertTrue(server._tight_memory(21 * gib, 24 * gib))
        self.assertFalse(server._tight_memory(24 * gib, 32 * gib))
        self.assertFalse(server._tight_memory(60 * gib, 64 * gib))
        self.assertTrue(server._tight_memory(18 * gib, 32 * gib))


if __name__ == "__main__":
    unittest.main()
