# SPDX-License-Identifier: Apache-2.0
# Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq), Apache-2.0 / CC-BY-4.0.
"""Conformance and Apple Silicon Metal GPU verification suite for Nuemac's FITQ 2.0 support.

Runs CPU Container v2 conformance & refusal tests anywhere (Linux/macOS, pure Python + NumPy),
and runs full bit-exact Metal GPU decode + fused GEMV + WHT-128 + kill-switch parity tests on
Apple Silicon Macs where MLX + Metal are available.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import struct
import sys
import tempfile
import unittest

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_REPO_ROOT, "engine"))

from fitq2_loader import (  # noqa: E402
    CODE_TYPES_V2,
    FITQ2Checkpoint,
    FITQ2Refused,
    a8_quantize_np,
    canon_json,
    fwht_np,
    is_fitq2_checkpoint,
    logical_weights_sha256_v2,
    sign_bits_np,
)
from nuekernels import fitq2 as fitq2_kernels  # noqa: E402

_DEFAULT_VECTORS = os.environ.get(
    "FITQ2_VECTORS_DIR",
    os.path.join(os.path.dirname(_REPO_ROOT), "fitq", "vectors_v2"),
)
_HAS_VECTORS = os.path.isdir(_DEFAULT_VECTORS) and os.path.isfile(os.path.join(_DEFAULT_VECTORS, "EXPECTED.json"))
_HAS_METAL = fitq2_kernels.metal_enabled()

ALL_15_CODES = (
    "fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75", "fq2", "fq2p5",
    "fq3", "fq3p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6",
)


def _resign_manifest(doc: dict) -> bytes:
    """Re-canonicalize a manifest dict and compute a valid meta.signature for negative-gate tests."""
    doc = json.loads(json.dumps(doc))
    doc["meta"]["signature"] = "0" * 64
    raw = canon_json(doc).encode("ascii")
    pat = b'"signature":"'
    idx = raw.index(pat) + len(pat)
    sig = hashlib.sha256(raw).hexdigest().encode("ascii")
    return raw[:idx] + sig + raw[idx + 64:]


class TestFITQ2NormativeVector(unittest.TestCase):
    """FORMAT.md normative float-free layout-invariant weights_sha256 vector."""

    EXPECTED_SHA = "a8b63ca070f293f2b25ca6b06b44407eb517d11efd519e218ae1449a9db55f57"

    def test_weights_sha256_layout_invariance(self):
        unit_f32 = struct.unpack(">f", bytes.fromhex("3f40bff2"))[0]
        tsha = {
            "L0.in.q": "11" * 32,
            "model.layers.0.self_attn.q_proj.weight": "22" * 32,
        }
        single_tensors = {
            "L0.in.q": {
                "block": 16, "kind": "signs", "layer": 0, "n": 16, "parts": {"bits": "L0.in.q.signs"},
                "role": "signs", "shape": [16], "shard": 0,
            },
            "model.layers.0.self_attn.q_proj.weight": {
                "code": "fq0p5", "effort": "1x", "kind": "packed", "layer": 0,
                "parts": {
                    "s_row": "model.layers.0.self_attn.q_proj.weight.s_row",
                    "streams": "model.layers.0.self_attn.q_proj.weight.streams",
                },
                "role": "attn", "rot_in": 16, "rot_out": 1, "shape": [16, 16], "sign_in": "L0.in.q",
                "tile_order": "input_major", "unit": unit_f32, "shard": 0,
            },
        }
        sharded_tensors = {
            k: dict(v, shard=idx) for idx, (k, v) in enumerate(sorted(single_tensors.items()))
        }
        self.assertEqual(logical_weights_sha256_v2(tsha, single_tensors), self.EXPECTED_SHA)
        self.assertEqual(logical_weights_sha256_v2(tsha, sharded_tensors), self.EXPECTED_SHA)

    def test_all_15_codes_registered_in_loader_and_metal_spec(self):
        self.assertEqual(set(CODE_TYPES_V2.keys()), set(ALL_15_CODES))
        self.assertEqual(set(fitq2_kernels.FITQ2_CODE_SPEC.keys()), set(ALL_15_CODES))
        for code in ALL_15_CODES:
            ct = CODE_TYPES_V2[code]
            spec = fitq2_kernels.FITQ2_CODE_SPEC[code]
            self.assertEqual(spec[0], ct.V)
            self.assertEqual(spec[1], ct.L)
            self.assertEqual(spec[2], ct.kS_c)
            self.assertEqual(spec[3], ct.W)
            self.assertEqual(spec[6], ct.f_bits)
            self.assertEqual(spec[7], ct.sc)
            self.assertEqual(spec[8], ct.delta)
            self.assertAlmostEqual(spec[10], ct.centre, places=7)


@unittest.skipUnless(_HAS_VECTORS, f"FITQ 2.0 vectors_v2 not found at {_DEFAULT_VECTORS}")
class TestFITQ2ContainerConformance(unittest.TestCase):
    """Full Container v2 verification against vectors_v2/single, sharded, EXPECTED.json, and e2e_256x512."""

    def test_single_and_sharded_golden_parity(self):
        with open(os.path.join(_DEFAULT_VECTORS, "EXPECTED.json"), encoding="utf-8") as f:
            expected = json.load(f)
        p_single = os.path.join(_DEFAULT_VECTORS, "single")
        p_sharded = os.path.join(_DEFAULT_VECTORS, "sharded")
        self.assertTrue(is_fitq2_checkpoint(p_single))
        self.assertTrue(is_fitq2_checkpoint(p_sharded))

        fq_s = FITQ2Checkpoint(p_single, verify_hashes=True)
        fq_sh = FITQ2Checkpoint(p_sharded, verify_hashes=True)
        self.assertEqual(fq_s.weights_sha256, fq_sh.weights_sha256)

        for key, fq in (("single", fq_s), ("sharded", fq_sh)):
            ent = expected["files"][key]
            self.assertEqual(fq.weights_sha256, ent["weights_sha256"])
            for tname, texp in ent["tensors"].items():
                rec = fq.tensors[tname]
                stored, rot, orig = fq.decode_numpy(tname)
                kind = rec["kind"]
                if kind in ("packed", "plain8"):
                    self.assertEqual(
                        hashlib.sha256(np.ascontiguousarray(rot, dtype="<f4").tobytes()).hexdigest(),
                        texp["rotated_f32_sha256"],
                        f"{key}/{tname} rotated_f32_sha256 mismatch",
                    )
                    exp_orig = np.frombuffer(base64.b64decode(texp["orig_f32_b64"]), dtype="<f4").reshape(rec["shape"])
                    max_err = float(np.abs(orig.astype(np.float64) - exp_orig.astype(np.float64)).max())
                    row_max = float(np.abs(exp_orig.astype(np.float64)).max())
                    self.assertLessEqual(max_err, 2.0**-22 * max(row_max, 1.0), f"{key}/{tname} orig drift")
                elif kind in ("int8row", "packedrow"):
                    self.assertEqual(
                        hashlib.sha256(np.ascontiguousarray(rot, dtype="<f4").tobytes()).hexdigest(),
                        texp["values_f32_sha256"],
                        f"{key}/{tname} table values_f32_sha256 mismatch",
                    )
                elif kind == "exact":
                    self.assertEqual(
                        hashlib.sha256(fq.part_bytes(tname, "data").data).hexdigest(),
                        texp["raw_sha256"],
                    )
                elif kind == "signs":
                    self.assertEqual(
                        hashlib.sha256(stored.tobytes()).hexdigest(),
                        texp["neg_sha256"],
                    )

    def test_embedding_lookup_int8row_and_packedrow(self):
        fq = FITQ2Checkpoint(os.path.join(_DEFAULT_VECTORS, "single"), verify_hashes=True)
        for name, rec in fq.tensors.items():
            if rec["kind"] in ("int8row", "packedrow"):
                emb = fq.build_embedding(name)
                _, full_f32, _ = fq.decode_numpy(name)
                idx = np.array([[0, min(1, rec["shape"][0] - 1)]], dtype=np.int64)
                got = emb.lookup_numpy(idx)
                np.testing.assert_array_equal(got, full_f32[idx])

    def test_refusal_gates(self):
        src = os.path.join(_DEFAULT_VECTORS, "single")
        with tempfile.TemporaryDirectory() as td:
            # 1. Legacy .fitq binary refused
            legacy_file = os.path.join(td, "legacy.fitq")
            with open(legacy_file, "wb") as f:
                f.write(b"FITQ\x01\x00\x00\x00")
            with self.assertRaises(FITQ2Refused):
                FITQ2Checkpoint(legacy_file)

            def _make_copy(sub: str):
                dst = os.path.join(td, sub)
                shutil.copytree(src, dst)
                man_p = os.path.join(dst, "fitq_manifest.json")
                with open(man_p, encoding="utf-8") as f:
                    doc = json.load(f)
                return dst, man_p, doc

            # 2. Tampered signature refused
            dst, man_p, doc = _make_copy("bad_sig")
            doc["meta"]["signature"] = "f" * 64
            with open(man_p, "w", encoding="utf-8") as f:
                json.dump(doc, f)
            with self.assertRaisesRegex(FITQ2Refused, "signature"):
                FITQ2Checkpoint(dst)

            # 3. version != 2 refused
            dst, man_p, doc = _make_copy("v1")
            doc["version"] = 1
            with open(man_p, "wb") as f:
                f.write(_resign_manifest(doc))
            with self.assertRaisesRegex(FITQ2Refused, "version"):
                FITQ2Checkpoint(dst)

            # 4. Illegal FITQ 1.0 code (t3) refused
            dst, man_p, doc = _make_copy("bad_code")
            for rec in doc["tensors"].values():
                if rec["kind"] == "packed":
                    rec["code"] = "t3"
                    break
            with open(man_p, "wb") as f:
                f.write(_resign_manifest(doc))
            with self.assertRaisesRegex(FITQ2Refused, "t3"):
                FITQ2Checkpoint(dst)

            # 5. meta.partial != null refused
            dst, man_p, doc = _make_copy("partial")
            doc["meta"]["partial"] = {"layers": [0]}
            with open(man_p, "wb") as f:
                f.write(_resign_manifest(doc))
            with self.assertRaisesRegex(FITQ2Refused, "partial"):
                FITQ2Checkpoint(dst)

            # 6. meta.trim != null refused
            dst, man_p, doc = _make_copy("trim")
            doc["meta"]["trim"] = {"layers": 1}
            with open(man_p, "wb") as f:
                f.write(_resign_manifest(doc))
            with self.assertRaisesRegex(FITQ2Refused, "trim"):
                FITQ2Checkpoint(dst)

            # 7. Unknown meta.required_features refused
            dst, man_p, doc = _make_copy("req_feat")
            doc["meta"]["required_features"] = ["future_v3_op"]
            with open(man_p, "wb") as f:
                f.write(_resign_manifest(doc))
            with self.assertRaisesRegex(FITQ2Refused, "required_features"):
                FITQ2Checkpoint(dst)

    def test_e2e_256x512_cpu_all_15_codes(self):
        e2e_dir = os.path.join(_DEFAULT_VECTORS, "e2e_256x512")
        with open(os.path.join(e2e_dir, "e2e_expected.json"), encoding="utf-8") as f:
            exp = json.load(f)
        fq = FITQ2Checkpoint(e2e_dir, verify_hashes=True)
        self.assertEqual(fq.weights_sha256, exp["weights_sha256"])

        N, K = int(exp["shape"][0]), int(exp["shape"][1])
        M = int(exp["batch"])
        B_ROT = int(exp["rot_in"])
        A8_B = int(exp["a8_block_size"])
        s_in = np.where(fq.get_sign_bits(exp["sign_in"]), -1.0, 1.0)

        with np.load(os.path.join(e2e_dir, exp["reference_npz"])) as ref:
            X = ref["X"]
            X_rot = fwht_np(X.astype(np.float64) * s_in[None, :], B_ROT).astype(np.float32)
            X_q, X_scale, X_bsum = a8_quantize_np(X_rot, A8_B)
            np.testing.assert_array_equal(X_q, ref["X_q"])
            np.testing.assert_array_equal(X_scale.view("<u4"), ref["X_scale"].view("<u4"))
            np.testing.assert_array_equal(X_bsum, ref["X_block_sum"])

            x_q_blk = X_q.reshape(M, K // A8_B, A8_B).astype(np.int32)
            for code in ALL_15_CODES:
                cm = exp["codes"][code]
                tname = cm["tensor"]
                ct = CODE_TYPES_V2[code]
                rec = fq.tensors[tname]
                q_u8, _w_rot, w_orig = fq.decode_numpy(tname)
                s_row = fq.part_bytes(tname, "s_row").view("<f4").astype(np.float32)
                s_out = np.where(sign_bits_np(fq.part_bytes(tname, "out_signs"), N), -1.0, 1.0)

                q_blk = q_u8.reshape(N, K // A8_B, A8_B).astype(np.int32)
                dot_u8 = np.einsum("mbk,nbk->mnb", x_q_blk, q_blk, optimize=True).astype(np.int32)
                np.testing.assert_array_equal(dot_u8, ref[f"dot_u8__{code}"])

                weighted_acc = (dot_u8.astype(np.float64) * X_scale[:, None, :].astype(np.float64)).sum(axis=-1)
                weighted_sum_a = (X_bsum.astype(np.float64) * X_scale.astype(np.float64)).sum(axis=-1)
                y_rot_a8 = (
                    s_row[None, :].astype(np.float64)
                    * float(rec["unit"])
                    * (weighted_acc - float(ct.centre) * weighted_sum_a[:, None])
                ).astype(np.float32)
                y_a8 = (fwht_np(y_rot_a8.astype(np.float64), B_ROT) * s_out[None, :]).astype(np.float32)
                np.testing.assert_allclose(y_a8, ref[f"y_a8__{code}"], rtol=0.0, atol=1e-5)

                y_fp32 = np.einsum("mk,nk->mn", X.astype(np.float64), w_orig.astype(np.float64)).astype(np.float32)
                np.testing.assert_allclose(y_fp32, ref[f"y_fp32__{code}"], rtol=0.0, atol=1e-5)


@unittest.skipUnless(_HAS_METAL and _HAS_VECTORS, "Requires Apple Silicon MLX Metal GPU + FITQ 2.0 vectors_v2")
class TestFITQ2MetalGPU(unittest.TestCase):
    """Real Apple Silicon Metal GPU bit-exact decode + fused GEMV + WHT-128 + kill-switch parity."""

    def test_metal_decode_u8_bit_exact_all_15_codes(self):
        import mlx.core as mx

        e2e_dir = os.path.join(_DEFAULT_VECTORS, "e2e_256x512")
        fq = FITQ2Checkpoint(e2e_dir, verify_hashes=True)
        for code in ALL_15_CODES:
            tname = f"model.language_model.layers.0.proj_{code}.weight"
            rec = fq.tensors[tname]
            ct = CODE_TYPES_V2[code]
            N, K = rec["shape"]
            q_ref, _, _ = fq.decode_numpy(tname)
            streams = mx.array(
                np.array(fq.part_bytes(tname, "streams").view("<u4").reshape(K // 16, N // 16, ct.W), copy=True),
                dtype=mx.uint32,
            )
            q_gpu = fitq2_kernels.fitq2_decode_u8_metal(streams, code)
            mx.eval(q_gpu)
            got = np.asarray(q_gpu, dtype=np.uint8)
            self.assertTrue(np.array_equal(got, q_ref), f"Metal u8 decode mismatch on {code}")

    def test_metal_rot128_a8_bit_exact(self):
        import mlx.core as mx

        e2e_dir = os.path.join(_DEFAULT_VECTORS, "e2e_256x512")
        fq = FITQ2Checkpoint(e2e_dir, verify_hashes=True)
        with np.load(os.path.join(e2e_dir, "e2e_reference.npz")) as ref:
            X = mx.array(ref["X"], dtype=mx.float32)
            sw = mx.array(fq.get_sign_words("L0.in.x"), dtype=mx.uint32)
            xq, xs, xb = fitq2_kernels.fitq2_rot128_a8_metal(X, sw)
            mx.eval(xq, xs, xb)
            np.testing.assert_array_equal(np.asarray(xq, dtype=np.int8), ref["X_q"])
            np.testing.assert_allclose(np.asarray(xs, dtype=np.float32), ref["X_scale"], rtol=1e-6, atol=1e-7)
            np.testing.assert_array_equal(np.asarray(xb, dtype=np.int32), ref["X_block_sum"])

    def test_metal_linear_a8_and_a16_e2e_all_15_codes(self):
        import mlx.core as mx

        e2e_dir = os.path.join(_DEFAULT_VECTORS, "e2e_256x512")
        fq = FITQ2Checkpoint(e2e_dir, verify_hashes=True)
        with np.load(os.path.join(e2e_dir, "e2e_reference.npz")) as ref:
            X4 = mx.array(ref["X"], dtype=mx.float32)
            X1 = X4[:1]
            X16 = mx.concatenate([X4, X4, X4, X4], axis=0)

            for code in ALL_15_CODES:
                tname = f"model.language_model.layers.0.proj_{code}.weight"
                y_a8_ref = ref[f"y_a8__{code}"]
                y_fp_ref = ref[f"y_fp32__{code}"]

                # 1. Fused A8 GEMV (M=4 and M=1)
                lin_a8 = fq.build_linear(tname, use_a8=True)
                y4_a8 = lin_a8(X4)
                y1_a8 = lin_a8(X1)
                mx.eval(y4_a8, y1_a8)
                y4_np = np.asarray(y4_a8, dtype=np.float32)
                y1_np = np.asarray(y1_a8, dtype=np.float32)
                self.assertTrue(np.isfinite(y4_np).all())
                max_err_a8 = float(np.abs(y4_np - y_a8_ref).max())
                self.assertLessEqual(max_err_a8, 1e-4, f"{code} A8 GEMV M=4 err={max_err_a8}")
                self.assertLessEqual(float(np.abs(y1_np - y_a8_ref[:1]).max()), 1e-4, f"{code} A8 GEMV M=1")

                # 2. Fused A16 FP GEMV (M=4)
                lin_fp = fq.build_linear(tname, use_a8=False)
                y4_fp = lin_fp(X4)
                mx.eval(y4_fp)
                y4_fp_np = np.asarray(y4_fp, dtype=np.float32)
                self.assertTrue(np.isfinite(y4_fp_np).all())
                max_err_fp = float(np.abs(y4_fp_np - y_fp_ref).max())
                self.assertLessEqual(max_err_fp, 1e-4, f"{code} FP GEMV M=4 err={max_err_fp}")

                # 3. Prefill path (M=16 -> Metal decode + mx.matmul)
                if code in ("fq0p5", "fq2", "fq3p5", "fq4", "fq6"):
                    y16_a8 = lin_a8(X16)
                    mx.eval(y16_a8)
                    y16_np = np.asarray(y16_a8, dtype=np.float32)
                    self.assertLessEqual(
                        float(np.abs(y16_np[:4] - y_a8_ref).max()),
                        1e-4,
                        f"{code} Prefill M=16 A8 err",
                    )

    def test_kill_switch_fallback_parity(self):
        import mlx.core as mx

        e2e_dir = os.path.join(_DEFAULT_VECTORS, "e2e_256x512")
        fq = FITQ2Checkpoint(e2e_dir, verify_hashes=True)
        with np.load(os.path.join(e2e_dir, "e2e_reference.npz")) as ref:
            X4 = mx.array(ref["X"], dtype=mx.float32)
            tname = "model.language_model.layers.0.proj_fq3p5.weight"
            lin = fq.build_linear(tname, use_a8=True)
            prev = os.environ.get("NUEMAC_FITQ2_METAL")
            try:
                os.environ["NUEMAC_FITQ2_METAL"] = "0"
                self.assertFalse(fitq2_kernels.metal_enabled())
                y_fb = lin(X4)
                mx.eval(y_fb)
                np.testing.assert_allclose(
                    np.asarray(y_fb, dtype=np.float32),
                    ref["y_a8__fq3p5"],
                    rtol=0.0,
                    atol=1e-4,
                )
            finally:
                if prev is None:
                    os.environ.pop("NUEMAC_FITQ2_METAL", None)
                else:
                    os.environ["NUEMAC_FITQ2_METAL"] = prev

    def test_metal_moe_switch_linear_mixed_codes_above_4bit(self):
        """Verify mixed-code MoE FITQ2SwitchLinear (cold=fq1p5, mid=fq3, hot_cyber=fq5 > 4-bit) on Metal GPU."""
        import mlx.core as mx

        e2e_dir = os.path.join(_DEFAULT_VECTORS, "e2e_256x512")
        fq = FITQ2Checkpoint(e2e_dir, verify_hashes=True)
        # Build a 6-expert mixed-code MoE layer mixing 1.5 bpw, 3.0 bpw, 3.5 bpw, 4.5 bpw, 5.0 bpw, 6.0 bpw!
        codes = ["fq1p5", "fq3", "fq3p5", "fq4p5", "fq5", "fq6"]
        tnames = [f"model.language_model.layers.0.proj_{c}.weight" for c in codes]
        with np.load(os.path.join(e2e_dir, "e2e_reference.npz")) as ref:
            X4 = mx.array(ref["X"], dtype=mx.float32)
            # Route each of the 4 tokens to 4 different experts spanning cold/mid/hot (>4-bit) codes
            indices = mx.array([
                [0, 2, 4, 5],
                [1, 3, 4, 0],
                [5, 4, 3, 2],
                [0, 1, 2, 3],
            ], dtype=mx.int32)

            # A8 mode parity against exact golden y_a8 per expert
            sw_a8 = fq.build_switch_linear(tnames, use_a8=True)
            y_a8 = sw_a8(X4, indices)
            mx.eval(y_a8)
            y_a8_np = np.asarray(y_a8, dtype=np.float32)
            self.assertEqual(y_a8_np.shape, (4, 4, 256))
            self.assertTrue(np.isfinite(y_a8_np).all())
            idx_np = np.asarray(indices)
            for m in range(4):
                for k_i in range(4):
                    e = int(idx_np[m, k_i])
                    expected_row = ref[f"y_a8__{codes[e]}"][m]
                    err = float(np.abs(y_a8_np[m, k_i] - expected_row).max())
                    self.assertLessEqual(err, 1e-4, f"MoE A8 mismatch m={m} k={k_i} code={codes[e]} err={err}")

            # A16 FP mode parity against exact golden y_fp32 per expert
            sw_fp = fq.build_switch_linear(tnames, use_a8=False)
            y_fp = sw_fp(X4, indices)
            mx.eval(y_fp)
            y_fp_np = np.asarray(y_fp, dtype=np.float32)
            for m in range(4):
                for k_i in range(4):
                    e = int(idx_np[m, k_i])
                    expected_row = ref[f"y_fp32__{codes[e]}"][m]
                    err = float(np.abs(y_fp_np[m, k_i] - expected_row).max())
                    self.assertLessEqual(err, 1e-4, f"MoE FP mismatch m={m} k={k_i} code={codes[e]} err={err}")

            # Kill-switch fallback parity (NUEMAC_FITQ2_METAL=0)
            prev = os.environ.get("NUEMAC_FITQ2_METAL")
            try:
                os.environ["NUEMAC_FITQ2_METAL"] = "0"
                y_fb = sw_a8(X4, indices)
                mx.eval(y_fb)
                np.testing.assert_allclose(np.asarray(y_fb, dtype=np.float32), y_a8_np, rtol=0.0, atol=1e-4)
            finally:
                if prev is None:
                    os.environ.pop("NUEMAC_FITQ2_METAL", None)
                else:
                    os.environ["NUEMAC_FITQ2_METAL"] = prev


if __name__ == "__main__":
    unittest.main()
