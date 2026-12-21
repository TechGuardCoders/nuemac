"""Unit tests for Nuemac v3 borrowed upgrades:
  1. MarginalSpecController (online marginal-row pricing + anti-absorbing-refusal probe)
  2. PeerKVClient (CRC-32 verified warm KV slab pull, tamper & path-traversal rejection, down-peer backoff)
  3. startup_parity (hardware signature, wired_limit_mb==0 warning, greedy parity match/drift)
"""
from __future__ import annotations

import http.server
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))

from kv_peer_sync import PeerKVClient, compute_crc32_file, parse_slab_key
from spec_policy import MarginalSpecController
from startup_parity import check_or_record_parity, verify_wired_limit


class TestMarginalSpecController(unittest.TestCase):
    def test_high_acceptance_picks_positive_width(self):
        ctrl = MarginalSpecController(max_k=4, prior_row_cost_ratio=0.15, probe_interval=5)
        ctrl.observe_round(1, 0, 0, 10.0)
        for _ in range(8):
            ctrl.observe_round(1, 3, 3, 14.5)
        w = ctrl.decide(1, active_lanes=1)
        self.assertGreaterEqual(w, 2)

    def test_anti_absorbing_refusal_reprobes_after_prose_streak(self):
        ctrl = MarginalSpecController(max_k=3, prior_row_cost_ratio=0.25, probe_interval=4)
        ctrl.observe_round(7, 0, 0, 10.0)
        # Drive acceptance EMA near 0 (high-entropy prose)
        for _ in range(15):
            ctrl.observe_round(7, 1, 0, 13.0)
        widths = [ctrl.decide(7, active_lanes=1) for _ in range(5)]
        # Must emit 0s and then periodically probe with 1 (never permanently stuck at 0)
        self.assertIn(0, widths)
        self.assertIn(1, widths)
        self.assertGreaterEqual(ctrl.stats["probes_issued"], 1)

    def test_release_lane_cleans_state(self):
        ctrl = MarginalSpecController(max_k=3)
        ctrl.decide(99)
        self.assertEqual(ctrl.snapshot()["active_lane_states"], 1)
        ctrl.release_lane(99)
        self.assertEqual(ctrl.snapshot()["active_lane_states"], 0)


class TestPeerKVClient(unittest.TestCase):
    def test_parse_slab_key_blocks_traversal(self):
        self.assertIsNotNone(parse_slab_key("4096_0123456789abcdef"))
        self.assertIsNone(parse_slab_key("../4096_0123456789abcdef"))
        self.assertIsNone(parse_slab_key("4096_nothexzzzzzzzzzz"))
        self.assertIsNone(parse_slab_key("12_0123456789abcdef"))

    def test_crc32_verified_pull_and_tamper_reject(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "4096_0123456789abcdef.safetensors"
            payload = b"NUEMAC-K8V4-SLAB-PAYLOAD" * 512
            src.write_bytes(payload)
            good_crc = compute_crc32_file(src)
            corrupt_mode = {"bad_crc": False}

            class _Handler(http.server.BaseHTTPRequestHandler):
                def log_message(self, fmt, *args):
                    return

                def do_GET(self):
                    if self.path == "/v1/nuemac/kv-slab/4096_0123456789abcdef":
                        self.send_response(200)
                        self.send_header("X-Nuemac-Model-ID", "nemochonk-nano-95b")
                        self.send_header("X-Nuemac-CRC32", "deadbeef" if corrupt_mode["bad_crc"] else good_crc)
                        self.send_header("Content-Length", str(len(payload)))
                        self.end_headers()
                        self.wfile.write(payload)
                    else:
                        self.send_response(404)
                        self.end_headers()

            srv = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                client = PeerKVClient(f"http://127.0.0.1:{port}", "nemochonk-nano-95b", timeout_s=2.0)
                dest = Path(td) / "fetched.safetensors"
                self.assertTrue(client.fetch_slab(4096, "0123456789abcdef", dest))
                self.assertEqual(dest.read_bytes(), payload)
                self.assertEqual(client.stats["peer_hits"], 1)

                # Tampered CRC must fail cleanly without overwriting
                corrupt_mode["bad_crc"] = True
                dest2 = Path(td) / "fetched_bad.safetensors"
                self.assertFalse(client.fetch_slab(4096, "0123456789abcdef", dest2))
                self.assertFalse(dest2.exists())
                self.assertEqual(client.stats["peer_crc_failures"], 1)

                # 404 miss
                self.assertFalse(client.fetch_slab(8192, "fedcba9876543210", dest2))
                self.assertEqual(client.stats["peer_misses"], 1)
            finally:
                srv.shutdown()
                srv.server_close()


class TestStartupParity(unittest.TestCase):
    def test_record_match_and_drift(self):
        with tempfile.TemporaryDirectory() as td:
            sf = Path(td) / "parity.json"
            sig = {"model_id": "qwen4", "config_sha256_16": "abcdef0123456789", "omlx_version": "0.8.7"}
            r1 = check_or_record_parity(sf, sig, [1, 2, 3, 4])
            self.assertEqual(r1["status"], "RECORDED")
            r2 = check_or_record_parity(sf, sig, [1, 2, 3, 4])
            self.assertEqual(r2["status"], "PARITY_MATCH")
            self.assertTrue(r2["matched"])
            r3 = check_or_record_parity(sf, sig, [1, 2, 9, 4])
            self.assertEqual(r3["status"], "PARITY_DRIFT")
            self.assertFalse(r3["matched"])

    def test_wired_limit_warning(self):
        # Verify helper returns list cleanly
        w = verify_wired_limit({"ram_bytes": 64 * 1024**3, "wired_limit_mb": 60000})
        self.assertEqual(w, [])


class TestPeerPrefixHashRegression(unittest.TestCase):
    def test_prefix_hashes_unsorted_and_multi_checkpoint_miss(self):
        from prefix_cache import PrefixCache, _prefix_hashes

        ids = list(range(5000))
        asc = _prefix_hashes(ids, [2048, 3072, 4096])
        desc = _prefix_hashes(ids, [4096, 3072, 2048])
        self.assertEqual(asc, desc)
        self.assertEqual(set(desc.keys()), {2048, 3072, 4096})

        class _DummyFamily:
            def serialize_cache(self, cache):
                return {}, {}

            def deserialize_cache(self, model, tensors, meta, max_len):
                return None

        class _StubPeer:
            def __init__(self, hit_len=None):
                self.hit_len = hit_len
                self.probed = []

            def fetch_slab(self, length, key_hash, dest):
                self.probed.append(length)
                if self.hit_len == length:
                    dest.write_bytes(b"SLAB")
                    return True
                return False

        with tempfile.TemporaryDirectory() as td:
            peer_miss = _StubPeer(hit_len=None)
            pc = PrefixCache(_DummyFamily(), None, "sig", disk_dir=td, max_disk_gb=1.0, peer_client=peer_miss)
            self.assertIsNone(pc.try_fetch_from_peer(ids, stride=1024))
            self.assertEqual(peer_miss.probed, [4096, 3072, 2048])

            peer_hit2 = _StubPeer(hit_len=3072)
            pc2 = PrefixCache(_DummyFamily(), None, "sig", disk_dir=td, max_disk_gb=1.0, peer_client=peer_hit2)
            res = pc2.try_fetch_from_peer(ids, stride=1024)
            self.assertIsNotNone(res)
            self.assertEqual(res[0], "disk")
            self.assertEqual(res[1], 3072)
            self.assertEqual(peer_hit2.probed, [4096, 3072])


if __name__ == "__main__":
    unittest.main()
