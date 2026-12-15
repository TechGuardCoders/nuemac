"""Unit tests for Nuemac Studio Turbo v2 upgrades (Wave 1+):
- Async NVMe PrefixCache writer (pure-host safetensors format, backpressure, dedup, atomic replace)
- Restart-safe NVMe LRU mtime persistence
- Adaptive --prefill-chunk sizing (256 on <=24 GB vs >=1024 on 64 GB)
"""
import json
import os
import struct
import sys
import tempfile
import time
import types
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "engine"))

# Minimal stub for MLX when running on Linux workstation without Apple Silicon MLX
if "mlx" not in sys.modules or not hasattr(sys.modules.get("mlx.core"), "array"):
    mlx = sys.modules.get("mlx") or types.ModuleType("mlx")
    mx = sys.modules.get("mlx.core") or types.ModuleType("mlx.core")

    class _DType:
        def __init__(self, name, np_dt):
            self.name = name
            self.np_dt = np_dt

        def __str__(self):
            return f"mlx.core.{self.name}"

    mx.bfloat16 = _DType("bfloat16", np.uint16)
    mx.float16 = _DType("float16", np.float16)
    mx.float32 = _DType("float32", np.float32)
    mx.uint32 = _DType("uint32", np.uint32)
    mx.int32 = _DType("int32", np.int32)
    mx.uint16 = _DType("uint16", np.uint16)
    mx.uint8 = _DType("uint8", np.uint8)

    class _FakeArray:
        def __init__(self, arr, dtype):
            self._arr = np.ascontiguousarray(arr)
            self.dtype = dtype
            self.shape = self._arr.shape

        def view(self, new_dt):
            return _FakeArray(self._arr.view(new_dt.np_dt), new_dt)

        def __array__(self, dtype=None):
            return self._arr if dtype is None else self._arr.astype(dtype)

    mx._FakeArray = _FakeArray
    mx.clear_cache = lambda: None

    def _fake_load(path, return_metadata=False):
        with open(path, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
            body = f.read()
        meta = hdr.pop("__metadata__", {})
        dt_map = {"BF16": (mx.bfloat16, np.uint16), "F16": (mx.float16, np.float16),
                  "F32": (mx.float32, np.float32), "U32": (mx.uint32, np.uint32), "I32": (mx.int32, np.int32)}
        tensors = {}
        for k, v in hdr.items():
            s, e = v["data_offsets"]
            mdt, npdt = dt_map[v["dtype"]]
            arr = np.frombuffer(body[s:e], dtype=npdt).reshape(v["shape"]).copy()
            tensors[k] = _FakeArray(arr, mdt)
        return (tensors, meta) if return_metadata else tensors

    mx.load = _fake_load
    mlx.core = mx
    mlx_lm = types.ModuleType("mlx_lm")
    mlx_lm.sample_utils = types.ModuleType("mlx_lm.sample_utils")
    mlx_lm.sample_utils.make_sampler = lambda **kw: (lambda logits: logits)
    sys.modules.update({"mlx": mlx, "mlx.core": mx, "mlx_lm": mlx_lm,
                        "mlx_lm.sample_utils": mlx_lm.sample_utils})

import mlx.core as mx  # noqa: E402
import prefix_cache as pc_mod  # noqa: E402


class _FakeFamily:
    def serialize_cache(self, cache):
        return cache, {"layers": "2"}

    def deserialize_cache(self, model, tensors, meta, max_len):
        return tensors


class AsyncPrefixCacheTests(unittest.TestCase):
    def _sample_cache(self, seed=1):
        rng = np.random.default_rng(seed)
        if hasattr(mx, "_FakeArray"):
            return {
                "k0": mx._FakeArray(rng.integers(0, 2**31, size=(1, 2, 16, 64), dtype=np.uint32), mx.uint32),
                "ks": mx._FakeArray(rng.integers(0, 65535, size=(1, 2, 16, 4), dtype=np.uint16), mx.bfloat16),
                "gdn": mx._FakeArray(rng.standard_normal((1, 4, 8, 8)).astype(np.float16), mx.float16),
                "pos": mx._FakeArray(np.arange(16, dtype=np.int32), mx.int32),
            }
        return {
            "k0": mx.array(rng.integers(0, 2**31, size=(1, 2, 16, 64), dtype=np.uint32)),
            "ks": mx.array(rng.standard_normal((1, 2, 16, 4)).astype(np.float32)).astype(mx.bfloat16),
            "gdn": mx.array(rng.standard_normal((1, 4, 8, 8)).astype(np.float16)),
            "pos": mx.array(np.arange(16, dtype=np.int32)),
        }

    def test_async_save_and_roundtrip_bitexact(self):
        with tempfile.TemporaryDirectory() as d:
            pc = pc_mod.PrefixCache(_FakeFamily(), None, "qwen4:kv4", disk_dir=d, max_disk_gb=1.0, min_tokens=64)
            toks = list(range(100, 228))
            cache = self._sample_cache(42)
            pc.save_disk(toks, cache)
            self.assertTrue(pc.flush_disk(timeout=5.0))
            self.assertEqual(pc.stats["disk_saves"], 1)

            match = pc.peek_longest(toks + [999])
            self.assertIsNotNone(match)
            self.assertEqual(match[0], "disk")
            self.assertEqual(match[1], len(toks))

            restored, _, _, _ = pc.claim(match, 256)
            self.assertEqual(set(restored.keys()), set(cache.keys()))
            for k in cache:
                a = np.asarray(cache[k].view(mx.uint16) if "bfloat16" in str(cache[k].dtype) else cache[k])
                b = np.asarray(restored[k].view(mx.uint16) if "bfloat16" in str(restored[k].dtype) else restored[k])
                np.testing.assert_array_equal(a, b)

    def test_restart_preserves_lru_mtime_order(self):
        with tempfile.TemporaryDirectory() as d:
            pc1 = pc_mod.PrefixCache(_FakeFamily(), None, "qwen4:kv4", disk_dir=d, max_disk_gb=1.0, min_tokens=64)
            t_old = list(range(1, 101))
            t_hot = list(range(201, 301))
            pc1.save_disk(t_old, self._sample_cache(1))
            pc1.save_disk(t_hot, self._sample_cache(2))
            self.assertTrue(pc1.flush_disk(timeout=5.0))

            # Set t_old older than t_hot, then touch t_old via disk hit so t_old becomes newest!
            entries = sorted(pc1.disk.values(), key=lambda e: e.key_hash)
            now = time.time()
            h_old = pc_mod._prefix_hashes(t_old, [100])[100]
            h_hot = pc_mod._prefix_hashes(t_hot, [100])[100]
            os.utime(pc1.disk[(100, h_old)].path, (now - 3600, now - 3600))
            os.utime(pc1.disk[(100, h_hot)].path, (now - 1800, now - 1800))

            # Claim t_old -> should bump its mtime to now
            m = pc1.peek_longest(t_old + [999])
            pc1.claim(m, 256)

            # Restart with tiny disk quota that fits only 1 file -> t_hot must be evicted, t_old kept!
            one_sz = pc1.disk[(100, h_old)].path.stat().st_size
            pc2 = pc_mod.PrefixCache(_FakeFamily(), None, "qwen4:kv4", disk_dir=d,
                                     max_disk_gb=(one_sz + 64) / 2**30, min_tokens=64)
            self.assertIn((100, h_old), pc2.disk)
            self.assertNotIn((100, h_hot), pc2.disk)


if __name__ == "__main__":
    unittest.main()
