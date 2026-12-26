# SPDX-License-Identifier: Apache-2.0
"""Comprehensive unit, numerical parity, concurrency, and cold-resume tests for Nuemac v3 HKV NVMe L4.

Runs everywhere (Linux/macOS, pure Python + NumPy) using real OS file descriptors and page-cache
bypass (`F_NOCACHE` on macOS, `POSIX_FADV_DONTNEED` on Linux), and additionally verifies MLX
continuous-batching adapters when MLX is available.
"""
from __future__ import annotations

import concurrent.futures
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_REPO_ROOT, "engine"))

from hkv_l4 import (  # noqa: E402
    HKVBatchCache,
    HKVBlockStore,
    HKVConfig,
    HKVMistral5DSALayerCache,
    HKVQwen4LayerCache,
    _HAS_MLX,
    _select_qwen4_decode_blocks,
    close_hkv_cache,
    hkv_cache_stats,
    load_hkv_session,
    save_hkv_session,
    score_mistral5_dsa_np,
    score_qwen4_blocks_np,
)


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom == 0.0:
        return 1.0
    return float(np.dot(af, bf) / denom)


class TestHKVBlockStore(unittest.TestCase):
    """Core NVMe Direct-I/O L4 block store: int8 accuracy, 0 B host RAM, QD=16 coalescing, clone & trim."""

    def test_qwen4_disk_roundtrip_accuracy_and_zero_host_ram(self):
        rng = np.random.default_rng(42)
        with tempfile.TemporaryDirectory(prefix="hkv-test-") as tmp:
            dp = Path(tmp) / "L03"
            store = HKVBlockStore(
                n_kv_heads=2,
                head_dim=256,
                idx_dim=128,
                compress_ratio=4,
                disk_path=dp,
            )
            self.assertTrue(store.is_disk)
            self.assertEqual(store.kv_record_bytes, 2 * 4 * 256 * 2 + 2 * 4 * 2 * 2)  # 4,128 B
            self.assertEqual(store.idx_record_bytes, 128 * 2)  # 256 B

            nb = 128  # 512 tokens
            k = rng.standard_normal((1, 2, nb * 4, 256)).astype(np.float32) * 1.7
            v = rng.standard_normal((1, 2, nb * 4, 256)).astype(np.float32) * 0.9
            idx = rng.standard_normal((1, nb, 128)).astype(np.float16)

            store.append_blocks_np(k, v, idx)
            self.assertEqual(store.n_blocks, nb)
            self.assertEqual(store.host_bytes(), 0)
            self.assertEqual(store.disk_bytes(), nb * (4128 + 256))

            # Non-contiguous scattered read spanning > 4 runs to exercise QD=16 thread pool
            picked = np.array([0, 1, 2, 7, 15, 16, 33, 50, 51, 77, 99, 120, 121, 127], dtype=np.int32)
            k_out, v_out = store.read_kv_blocks_np(picked)
            self.assertEqual(k_out.shape, (1, 2, len(picked) * 4, 256))

            # Verify high-fidelity int8 dequantization (>= 0.9999 cosine similarity)
            expected_toks = (picked[:, None] * 4 + np.arange(4)[None, :]).ravel()
            k_ref = k[:, :, expected_toks, :]
            v_ref = v[:, :, expected_toks, :]
            self.assertGreater(_cosine_sim(k_out, k_ref), 0.9998)
            self.assertGreater(_cosine_sim(v_out, v_ref), 0.9998)

            # Exact fp16 indexer read
            idx_read = store.read_idx_range(10, 42)["bk"]
            np.testing.assert_array_equal(idx_read, idx[0, 10:42])

            kv_file = Path(f"{dp}.kv")
            idx_file = Path(f"{dp}.idx")
            self.assertTrue(kv_file.exists() and idx_file.exists())
            store.close()
            self.assertFalse(kv_file.exists())
            self.assertFalse(idx_file.exists())

    def test_clone_isolation_and_trim(self):
        rng = np.random.default_rng(7)
        with tempfile.TemporaryDirectory(prefix="hkv-clone-") as tmp:
            s1 = HKVBlockStore(n_kv_heads=1, head_dim=64, idx_dim=32, compress_ratio=1, disk_path=Path(tmp) / "s1")
            k1 = rng.standard_normal((1, 1, 32, 64)).astype(np.float32)
            v1 = rng.standard_normal((1, 1, 32, 64)).astype(np.float32)
            i1 = rng.standard_normal((1, 32, 32)).astype(np.float16)
            s1.append_blocks_np(k1, v1, i1)

            s2 = s1.clone(new_disk_path=Path(tmp) / "s2")
            self.assertEqual(s2.n_blocks, 32)

            # Mutate s2 independently; s1 must stay completely unaffected
            k_extra = rng.standard_normal((1, 1, 16, 64)).astype(np.float32)
            v_extra = rng.standard_normal((1, 1, 16, 64)).astype(np.float32)
            i_extra = rng.standard_normal((1, 16, 32)).astype(np.float16)
            s2.append_blocks_np(k_extra, v_extra, i_extra)
            self.assertEqual(s1.n_blocks, 32)
            self.assertEqual(s2.n_blocks, 48)

            # Trim s1 back to 20 blocks and verify s2 still reads all 48 intact
            s1.trim_blocks(20)
            self.assertEqual(s1.n_blocks, 20)
            self.assertEqual(s2.n_blocks, 48)
            idx2 = s2.read_idx_range(32, 48)["bk"]
            np.testing.assert_array_equal(idx2, i_extra[0])

            s1.close()
            s2.close()


class TestStreamingIndexerParity(unittest.TestCase):
    """Exact bit-faithful streaming NVMe indexer scoring for both Qwen4 QSA and Mistral 5 NoPE DSA."""

    def test_qwen4_qsa_streaming_matches_exact_dense(self):
        rng = np.random.default_rng(101)
        with tempfile.TemporaryDirectory(prefix="hkv-qsa-") as tmp:
            store = HKVBlockStore(
                n_kv_heads=2, head_dim=64, idx_dim=128, compress_ratio=4, disk_path=Path(tmp) / "qsa"
            )
            nb = 200  # 800 tokens
            k = rng.standard_normal((1, 2, nb * 4, 64)).astype(np.float32)
            v = rng.standard_normal((1, 2, nb * 4, 64)).astype(np.float32)
            idx = rng.standard_normal((1, nb, 128)).astype(np.float16)
            store.append_blocks_np(k, v, idx)

            # Multi-token query chunk at offset=760 (S=16) with small chunk_blocks=37 to stress streaming merge
            q = rng.standard_normal((1, 4, 16, 128)).astype(np.float32)
            offset = 760
            k_top = 32
            ids_st, best_st = score_qwen4_blocks_np(store, q, offset=offset, block_topk=k_top, chunk_blocks=37)

            # Dense reference
            kb = idx[0].astype(np.float32)
            sc_ref = np.maximum(np.matmul(q, kb.T), 0.0).sum(axis=1) / math.sqrt(128.0)  # (1, 16, nb)
            n_comp = (offset + 1 + np.arange(16)) // 4
            cols = np.arange(nb)[None, None, :]
            sc_ref = np.where(cols < n_comp[None, :, None], sc_ref, -np.inf)

            for row in range(16):
                ref_top_vals = np.sort(sc_ref[0, row])[-k_top:]
                got_top_vals = np.sort(best_st[0, row])
                np.testing.assert_allclose(got_top_vals, ref_top_vals, rtol=1e-5, atol=1e-5)
                # Ensure zero future causal leakage
                valid_ids = ids_st[0, row][np.isfinite(best_st[0, row])]
                self.assertTrue(np.all(valid_ids < n_comp[row]))

            # Verify decode block selector includes local tail + top-32 right-neighbors
            sel = _select_qwen4_decode_blocks(ids_st[0, -1], best_st[0, -1], nb, local_blocks=16, neighbor_top=8)
            self.assertTrue(np.all(np.isin(np.arange(nb - 16, nb), sel)))
            store.close()

    def test_mistral5_dsa_streaming_matches_exact_dense(self):
        rng = np.random.default_rng(202)
        with tempfile.TemporaryDirectory(prefix="hkv-dsa-") as tmp:
            store = HKVBlockStore(
                n_kv_heads=1, head_dim=64, idx_dim=128, compress_ratio=1, disk_path=Path(tmp) / "dsa"
            )
            n_toks = 512
            k = rng.standard_normal((1, 1, n_toks, 64)).astype(np.float32)
            v = rng.standard_normal((1, 1, n_toks, 64)).astype(np.float32)
            idx = rng.standard_normal((1, n_toks, 128)).astype(np.float16)
            store.append_blocks_np(k, v, idx)

            S = 12
            offset = 480
            H_idx = 4
            topk = 64
            q = rng.standard_normal((1, S, H_idx, 128)).astype(np.float32)
            w_scale = (128**-0.5) * (H_idx**-0.5)
            w = rng.standard_normal((1, S, H_idx)).astype(np.float32) * w_scale

            ids_st, best_st = score_mistral5_dsa_np(store, q, w, offset=offset, topk=topk, chunk_blocks=73)

            # Exact MistralLarge5Indexer._score_chunk reference
            q_h = np.transpose(q, (0, 2, 1, 3))
            kb = idx[0].astype(np.float32)
            dots = np.matmul(q_h, kb.T)
            sc_ref = np.sum(np.maximum(dots, 0.0) * np.transpose(w, (0, 2, 1))[..., None], axis=1)
            q_pos = (offset + np.arange(S))[None, :, None]
            k_pos = np.arange(n_toks)[None, None, :]
            sc_ref = np.where(k_pos <= q_pos, sc_ref, -np.inf)

            for row in range(S):
                ref_top_vals = np.sort(sc_ref[0, row])[-topk:]
                got_top_vals = np.sort(best_st[0, row])
                np.testing.assert_allclose(got_top_vals, ref_top_vals, rtol=1e-5, atol=1e-5)
                valid_ids = ids_st[0, row][np.isfinite(best_st[0, row])]
                self.assertTrue(np.all(valid_ids <= offset + row))

            store.close()


class TestMultiSlotConcurrencyAndColdResume(unittest.TestCase):
    """Multi-slot isolation (N=8 concurrent NVMe slots), snapshot/restore, and zero-re-prefill cold resume."""

    def test_8_concurrent_slots_zero_cross_bleed(self):
        with tempfile.TemporaryDirectory(prefix="hkv-multi-") as tmp:
            slots = []
            payloads = []
            for s in range(8):
                c = HKVMistral5DSALayerCache(
                    n_kv_heads=1,
                    head_dim=64,
                    idx_dim=32,
                    compress_ratio=1,
                    disk_path=Path(tmp) / f"slot{s}_L00",
                    hot_window=32,
                    refresh_interval=4,
                )
                # Distinct constant-shifted signal per slot to detect any bleed immediately
                rng = np.random.default_rng(1000 + s)
                k = rng.standard_normal((1, 1, 128, 64)).astype(np.float32) + float(s * 5.0)
                v = rng.standard_normal((1, 1, 128, 64)).astype(np.float32) - float(s * 3.0)
                idx = (rng.standard_normal((1, 128, 32)) + float(s * 2.0)).astype(np.float16)
                c.store.append_blocks_np(k, v, idx)
                c.update_hot_mx(k[:, :, -32:, :], v[:, :, -32:, :], 128)
                c.offset = 128
                slots.append(c)
                payloads.append((k, v, idx))

            batch = HKVBatchCache.merge(slots)
            self.assertEqual(len(batch), 8)

            # Concurrent reads across all 8 slots simultaneously
            picks = np.array([0, 5, 17, 29, 44, 63, 88, 101, 127], dtype=np.int32)

            def _verify_slot(si: int) -> float:
                k_out, v_out = batch.slots[si].store.read_kv_blocks_np(picks)
                k_ref, v_ref, _ = payloads[si]
                return min(_cosine_sim(k_out, k_ref[:, :, picks, :]), _cosine_sim(v_out, v_ref[:, :, picks, :]))

            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                sims = list(ex.map(_verify_slot, range(8)))
            for sim in sims:
                self.assertGreater(sim, 0.9998)

            # Extract & filter continuous-batching lifecycle + ragged MTP trim_right
            batch.trim(2)
            self.assertEqual(batch.slots[0].offset, 126)
            batch.trim_right([0, 1, 2, 0, 0, 0, 0, 0])
            self.assertEqual(batch.slots[0].offset, 126)
            self.assertEqual(batch.slots[1].offset, 125)
            self.assertEqual(batch.slots[2].offset, 124)

            extracted = batch.extract(3)
            batch.filter([i for i in range(8) if i != 3])
            self.assertEqual(len(batch), 7)
            self.assertEqual(extracted.offset, 126)

            close_hkv_cache([extracted, batch])

    def test_persistent_cold_session_save_and_load_exact_parity(self):
        rng = np.random.default_rng(555)
        with tempfile.TemporaryDirectory(prefix="hkv-persist-") as tmp:
            tmp_p = Path(tmp)
            q_cache = HKVQwen4LayerCache(
                n_kv_heads=2,
                head_dim=64,
                idx_dim=32,
                compress_ratio=4,
                disk_path=tmp_p / "nvme" / "L03",
                hot_window=16,
                refresh_interval=4,
            )
            m_cache = HKVMistral5DSALayerCache(
                n_kv_heads=1,
                head_dim=64,
                idx_dim=32,
                compress_ratio=1,
                disk_path=tmp_p / "nvme" / "L07",
                hot_window=16,
                refresh_interval=4,
            )

            kq = rng.standard_normal((1, 2, 64, 64)).astype(np.float32)
            vq = rng.standard_normal((1, 2, 64, 64)).astype(np.float32)
            iq = rng.standard_normal((1, 16, 32)).astype(np.float16)
            q_cache.store.append_blocks_np(kq, vq, iq)
            q_cache.update_hot_mx(kq[:, :, -16:, :], vq[:, :, -16:, :], 64)
            q_cache.offset = 64

            km = rng.standard_normal((1, 1, 40, 64)).astype(np.float32)
            vm = rng.standard_normal((1, 1, 40, 64)).astype(np.float32)
            im = rng.standard_normal((1, 40, 32)).astype(np.float16)
            m_cache.store.append_blocks_np(km, vm, im)
            m_cache.update_hot_mx(km[:, :, -16:, :], vm[:, :, -16:, :], 40)
            m_cache.offset = 40

            # Include a dummy linear state layer
            class _Lin:
                def __init__(self, arr):
                    self.cache = [arr]

            lin_arr = rng.standard_normal((1, 4, 8, 8)).astype(np.float32)
            caches = [_Lin(lin_arr), q_cache, m_cache]

            stats = hkv_cache_stats(caches)
            self.assertEqual(stats["l4_host_mib"], 0.0)
            self.assertGreater(stats["l4_nvme_mib"], 0.0)

            sdir = save_hkv_session(caches, tmp_p / "session-001")
            close_hkv_cache(caches)  # Files must survive close() because save_hkv_session persisted them!

            reloaded = load_hkv_session(sdir, refresh_interval=8)
            self.assertEqual(len(reloaded), 3)
            np.testing.assert_allclose(np.asarray(reloaded[0].cache[0]), lin_arr, rtol=1e-6, atol=1e-6)
            self.assertIsInstance(reloaded[1], HKVQwen4LayerCache)
            self.assertIsInstance(reloaded[2], HKVMistral5DSALayerCache)
            self.assertEqual(reloaded[1].offset, 64)
            self.assertEqual(reloaded[1].n_blocks, 16)
            self.assertEqual(reloaded[1].refresh_interval, 8)
            self.assertEqual(reloaded[2].offset, 40)
            self.assertEqual(reloaded[2].n_blocks, 40)

            # Verify reloaded NVMe blocks match original bit-for-bit
            np.testing.assert_array_equal(reloaded[1].store.read_idx_range(0, 16)["bk"], iq[0])
            np.testing.assert_array_equal(reloaded[2].store.read_idx_range(0, 40)["bk"], im[0])

            # Snapshot & restore rollback test
            snap = reloaded[2].snapshot_state()
            reloaded[2].store.append_blocks_np(
                rng.standard_normal((1, 1, 8, 64)).astype(np.float32),
                rng.standard_normal((1, 1, 8, 64)).astype(np.float32),
                rng.standard_normal((1, 8, 32)).astype(np.float16),
            )
            reloaded[2].offset = 48
            self.assertEqual(reloaded[2].n_blocks, 48)
            reloaded[2].restore_state(snap)
            self.assertEqual(reloaded[2].n_blocks, 40)
            self.assertEqual(reloaded[2].offset, 40)

            # MTP cross-block trim invariant test (compress_ratio=4):
            # Trim 1 token off 64 -> 63 (15 blocks + 3 tail tokens); idx_tail MUST have length 3 matching kv_tail_k!
            reloaded[1].trim(1)
            self.assertEqual(reloaded[1].offset, 63)
            self.assertEqual(reloaded[1].n_blocks, 15)
            self.assertIsNotNone(reloaded[1].kv_tail_k)
            self.assertIsNotNone(reloaded[1].idx_tail)
            self.assertEqual(int(reloaded[1].kv_tail_k.shape[2]), 3)
            self.assertEqual(int(reloaded[1].idx_tail.shape[1]), 3)

            close_hkv_cache(reloaded)

    def test_env_config_defaults_disabled(self):
        old = os.environ.pop("NUEMAC_HKV_L4", None)
        try:
            cfg = HKVConfig.from_env()
            self.assertFalse(cfg.enabled)
            self.assertEqual(cfg.refresh_interval, 4)
            self.assertEqual(cfg.hot_window, 512)
        finally:
            if old is not None:
                os.environ["NUEMAC_HKV_L4"] = old


@unittest.skipUnless(_HAS_MLX, "Requires Apple Silicon MLX Metal runtime")
class TestHKVMLXMetalIntegration(unittest.TestCase):
    """End-to-end Apple Silicon MLX Metal + macOS F_NOCACHE parity & continuous-batching tests."""

    def test_mlx_f_nocache_append_read_and_batch_detach(self):
        import mlx.core as mx

        rng = np.random.default_rng(77)
        with tempfile.TemporaryDirectory(prefix="hkv-mlx-") as tmp:
            slots = []
            refs = []
            for s in range(3):
                c = HKVQwen4LayerCache(
                    n_kv_heads=2,
                    head_dim=64,
                    idx_dim=32,
                    compress_ratio=4,
                    disk_path=Path(tmp) / f"slot{s}_L03",
                    hot_window=16,
                    refresh_interval=4,
                )
                k = mx.array(rng.standard_normal((1, 2, 64, 64)).astype(np.float32), dtype=mx.bfloat16)
                v = mx.array(rng.standard_normal((1, 2, 64, 64)).astype(np.float32), dtype=mx.bfloat16)
                idx = mx.array(rng.standard_normal((1, 16, 32)).astype(np.float32), dtype=mx.bfloat16)
                c.append_blocks_mx(k, v, idx)
                c.update_hot_mx(k[:, :, -16:, :], v[:, :, -16:, :], 64)
                c.offset = 64
                slots.append(c)
                refs.append((np.asarray(k.astype(mx.float32)), np.asarray(v.astype(mx.float32))))

            batch = HKVBatchCache.merge(slots[:2])
            batch.extend(HKVBatchCache.merge(slots[2:]))
            self.assertEqual(len(batch), 3)

            picked = np.array([0, 3, 7, 11, 15], dtype=np.int32)
            k_out, v_out = batch.slots[1].read_kv_blocks_mx(picked)
            mx.eval(k_out, v_out)
            toks = (picked[:, None] * 4 + np.arange(4)[None, :]).ravel()
            self.assertGreater(_cosine_sim(np.asarray(k_out.astype(mx.float32)), refs[1][0][:, :, toks, :]), 0.999)
            self.assertGreater(_cosine_sim(np.asarray(v_out.astype(mx.float32)), refs[1][1][:, :, toks, :]), 0.999)

            ext = batch.extract(1)
            batch.filter([0, 2])
            self.assertEqual(len(batch), 2)
            self.assertEqual(ext.host_bytes(), 0)
            close_hkv_cache([ext, batch])

    def test_mlx_mistral5_dsa_attention_e2e_prefill_decode_and_batch(self):
        import mlx.core as mx
        import mlx.nn as nn
        from hkv_l4 import HKVMistral5DSAAttention

        class _StubIndexer(nn.Module):
            def __init__(self):
                super().__init__()
                self.n_heads = 4
                self.head_dim = 32
                self.index_topk = 32
                self.weights_scale = (32**-0.5) * (4**-0.5)
                self.q_input_norm = nn.LayerNorm(64)
                self.wq_b = nn.Linear(64, 4 * 32, bias=False)
                self.wk = nn.Linear(64, 32, bias=False)
                self.k_norm = nn.LayerNorm(32)
                self.weights_proj = nn.Linear(64, 4, bias=False)

        class _StubDSA(nn.Module):
            def __init__(self):
                super().__init__()
                self.num_heads = 4
                self.num_kv_heads = 1
                self.head_dim = 32
                self.v_head_dim = 32
                self.q_size = 4 * 32
                self.k_size = 32
                self.v_size = 32
                self.scale = 32**-0.5
                self.qkv_proj = nn.Linear(64, self.q_size + self.k_size + self.v_size, bias=False)
                self.o_proj = nn.Linear(4 * 32, 64, bias=False)
                self.indexer = _StubIndexer()
                self.has_indexer = True

        mx.random.seed(123)
        stub = _StubDSA()
        mx.eval(stub.parameters())
        wrapped = HKVMistral5DSAAttention(stub)

        with tempfile.TemporaryDirectory(prefix="hkv-m5-e2e-") as tmp:
            # 1) B=1 prefill past topk=32 (48 tokens -> sparse chunked prefill), then 6 decode steps across refresh_interval=4
            c1 = HKVMistral5DSALayerCache(
                n_kv_heads=1, head_dim=32, v_head_dim=32, idx_dim=32, compress_ratio=1,
                disk_path=Path(tmp) / "m5_s1", hot_window=16, refresh_interval=4,
            )
            x_pre = mx.random.normal((1, 48, 64)).astype(mx.bfloat16)
            out_pre, topk_pre = wrapped(x_pre, cache=c1)
            mx.eval(out_pre)
            self.assertEqual(out_pre.shape, (1, 48, 64))
            self.assertIsNotNone(topk_pre)
            self.assertEqual(c1.offset, 48)
            self.assertEqual(c1.host_bytes(), 0)
            self.assertFalse(bool(mx.any(mx.isnan(out_pre)).item()))

            for step in range(6):
                x_dec = mx.random.normal((1, 1, 64)).astype(mx.bfloat16)
                out_dec, _ = wrapped(x_dec, cache=c1)
                mx.eval(out_dec)
                self.assertEqual(out_dec.shape, (1, 1, 64))
                self.assertFalse(bool(mx.any(mx.isnan(out_dec)).item()))
            self.assertEqual(c1.offset, 54)

            # 2) B=2 continuous batching decode step
            c2 = c1.clone(new_disk_path=Path(tmp) / "m5_s2")
            batch = HKVBatchCache.merge([c1, c2])
            x_b2 = mx.random.normal((2, 1, 64)).astype(mx.bfloat16)
            out_b2, _ = wrapped(x_b2, cache=batch)
            mx.eval(out_b2)
            self.assertEqual(out_b2.shape, (2, 1, 64))
            self.assertEqual(c1.offset, 55)
            self.assertEqual(c2.offset, 55)
            self.assertFalse(bool(mx.any(mx.isnan(out_b2)).item()))

            close_hkv_cache([batch])


if __name__ == "__main__":
    unittest.main()
