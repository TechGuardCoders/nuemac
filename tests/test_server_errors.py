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

    def test_dflash2_missing_draft_raises_clean_error(self):
        orig_for_model = server.for_model
        orig_dev = getattr(server.mx, "device_info", None)
        orig_wired = getattr(server.mx, "set_wired_limit", None)
        orig_cache = getattr(server.mx, "set_cache_limit", None)
        fake_family = types.SimpleNamespace(
            NAME="fake",
            load=lambda path, opts: (object(), object()),
            dflash2_runner=lambda model, fixed_k=None: None,
            stop_ids=lambda tok: set(),
        )
        server.for_model = lambda p: fake_family
        server.mx.device_info = lambda: {"max_recommended_working_set_size": 60 * 2**30, "memory_size": 64 * 2**30}
        server.mx.set_wired_limit = lambda n: None
        server.mx.set_cache_limit = lambda n: None
        try:
            with self.assertRaises(ValueError) as ctx:
                server.Engine("/tmp/fake", 4096, 256, {"draft": "dflash2"})
            self.assertIn("dflash2", str(ctx.exception).lower())
        finally:
            server.for_model = orig_for_model
            if orig_dev is not None:
                server.mx.device_info = orig_dev
            if orig_wired is not None:
                server.mx.set_wired_limit = orig_wired
            if orig_cache is not None:
                server.mx.set_cache_limit = orig_cache

    def test_dflash2_mid_cycle_cancellation_keeps_other_lanes_running(self):
        eng = server.Engine.__new__(server.Engine)
        eng.stop_ids = {99}
        eng.dec_seq = None
        eng.decoder = None
        eng.idle = []
        eng.prefilling = []
        eng.waiting = []
        eng.keep = 0
        eng.decode_credit = 1.0
        eng.ctx = 4096
        eng.budget = 10**12
        eng.family = types.SimpleNamespace(cache_bytes=lambda m, n: 0)
        eng.model = object()
        released = []
        eng.group = types.SimpleNamespace(release=lambda r: released.append(("group", r)))

        def make_req(cancelled=False):
            r = server.Request([1, 2], 64, None)
            r.tokens = [1, 2]
            r.max_len = 512
            r.want = 66
            r.t1 = 1.0
            r.cancelled = cancelled
            return r

        reqs = [make_req(cancelled=(i == 3)) for i in range(16)]
        eng.decoding = list(reqs)
        eng.dflash2 = types.SimpleNamespace(
            release=lambda r: released.append(("dflash2", r)),
            step=lambda step_reqs, grp: [(r, [10, 11], 12, 1, 2) for r in step_reqs],
        )
        orig_clear = getattr(server.mx, "clear_cache", None)
        server.mx.clear_cache = lambda: None
        try:
            eng._decode_step()
            # Cancelled lane 3 finished and released; all other 15 lanes keep decoding cleanly
            self.assertEqual(len(eng.decoding), 15)
            self.assertNotIn(reqs[3], eng.decoding)
            self.assertEqual(reqs[3].events.get_nowait()[0], "done")
            for i, r in enumerate(reqs):
                if i != 3:
                    self.assertEqual(r.out, [10, 11])
                    self.assertEqual(r.y, 12)
        finally:
            if orig_clear is not None:
                server.mx.clear_cache = orig_clear

    def test_bands_1m_context(self):
        self.assertEqual(server.band_for(4000, 1048576), 4096)
        self.assertEqual(server.band_for(300000, 1048576), 524288)
        self.assertEqual(server.band_for(600000, 1048576), 1048576)
        self.assertEqual(server.band_for(600000, 524288), 524288)

    def test_prefix_cache_longest_match_and_clone(self):
        import prefix_cache as pc_mod

        class FakeFamily:
            def clone_cache(self, model, src, max_len):
                return {"copied_from": src["id"], "max_len": max_len}

            def fit_cache(self, cache, max_len):
                cache["max_len"] = max_len

        pc = pc_mod.PrefixCache(FakeFamily(), None, "test-sig", max_ram_entries=4, min_tokens=64)
        sys_toks = list(range(1, 201))
        turn1_toks = sys_toks + list(range(1000, 1300))
        pc.put_ram(sys_toks, {"id": "sys"}, 4096, 1024)
        pc.put_ram(turn1_toks, {"id": "t1"}, 4096, 2048)

        # Longer turn1 continuation matches 500 tokens over 200-token system prefix
        m1 = pc.peek_longest(turn1_toks + [9999])
        self.assertIsNotNone(m1)
        self.assertEqual(m1[0], "ram")
        self.assertEqual(m1[1], 500)

        # Different agent sharing only the 200-token system prefix hits sys and clones without evicting it
        m2 = pc.peek_longest(sys_toks + [7777, 8888])
        self.assertIsNotNone(m2)
        self.assertEqual(m2[1], 200)
        cache, ml, toks, _ = pc.claim(m2, 8192, preserve_ram=True)
        self.assertEqual(cache["copied_from"], "sys")
        self.assertEqual(ml, 8192)
        self.assertEqual(toks, sys_toks)
        # Shared RAM entry still present for a 3rd agent!
        self.assertEqual(pc.peek_longest(sys_toks + [5555])[1], 200)
        self.assertEqual(pc.stats["ram_clones"], 1)

    def test_recover_clears_prefix_cache_ram(self):
        import prefix_cache as pc_mod

        eng = server.Engine.__new__(server.Engine)
        eng.dec_seq = None
        eng.group = None
        eng.dflash2 = None
        eng.prefilling = []
        eng.decoding = []
        eng.idle = []
        eng.family = types.SimpleNamespace()
        eng.model = None
        eng.prefix_cache = pc_mod.PrefixCache(eng.family, None, "sig", max_ram_entries=4, min_tokens=64)
        eng.prefix_cache.put_ram(list(range(100)), {"dummy": True}, 4096, 1024)
        self.assertEqual(len(eng.prefix_cache.ram), 1)
        orig_clear = getattr(server.mx, "clear_cache", None)
        server.mx.clear_cache = lambda: None
        try:
            eng._recover_after_error(RuntimeError("oom"))
            self.assertEqual(len(eng.prefix_cache.ram), 0)
        finally:
            if orig_clear is not None:
                server.mx.clear_cache = orig_clear


if __name__ == "__main__":
    unittest.main()
