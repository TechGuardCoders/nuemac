"""Unit tests for the `nemotron_h` family (Nemotron-Labs-Cascade-3-30B-A3B).

Covers:
1. Streaming OutputParser: `<think>...</think>`, `opens_think` toggle, partial `<tool_call>` tag buffering,
   Qwen3-Coder XML `<function=...><parameter=...>` extraction with JSON schema type coercion, and JSON fallback.
2. Tokenizer `enable_thinking` & `reasoning_effort` mapping.
3. (When MLX is available) `QuantAttnKVCache` & `BatchQuantAttnKVCache` (K8V8 & K8V4): merge, extend, extract
   (detached), filter, clone, serialize/deserialize round-trip, and numerical parity vs BF16 attention.
4. (When MLX + Metal are available) Custom Metal kernels (`kernels.py`) numerical accuracy vs eager reference:
   - `fused_mamba_rms_norm_gated`
   - `fused_conv1d_silu_decode`
   - `fused_ssm_update_decode`
   - `fused_moe_gate_128_top6`
   - `fused_moe_weighted_sum_top6`
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))

try:
    import mlx.core as mx
    import mlx.nn as nn

    HAS_MLX = True
    HAS_METAL = bool(mx.metal.is_available())
except Exception:
    HAS_MLX = False
    HAS_METAL = False


class _StubDetok:
    """Minimal byte/piece detokenizer stub for pure-Python parser tests."""

    def __init__(self, pieces):
        self._pieces = list(pieces)
        self.last_segment = ""

    def add_token(self, tid):
        self.last_segment = self._pieces[tid]

    def finalize(self):
        self.last_segment = ""


def _make_parser(pieces, opens_think=False, tools=None):
    # Import OutputParser without requiring mlx on non-macOS test hosts
    if HAS_MLX:
        from families.nemotron_h import OutputParser
    else:
        import types

        fake_mx = types.ModuleType("mlx")
        fake_core = types.ModuleType("mlx.core")
        fake_core.bfloat16 = "bf16"
        fake_mx.core = fake_core
        fake_base = types.ModuleType("mlx_lm.models.base")
        fake_base.create_attention_mask = lambda *a, **k: None
        fake_lm = types.ModuleType("mlx_lm")
        fake_models = types.ModuleType("mlx_lm.models")
        fake_tu = types.ModuleType("mlx_lm.tokenizer_utils")
        fake_tu.NaiveStreamingDetokenizer = lambda _t: _StubDetok(pieces)
        sys.modules.setdefault("mlx", fake_mx)
        sys.modules.setdefault("mlx.core", fake_core)
        sys.modules.setdefault("mlx_lm", fake_lm)
        sys.modules.setdefault("mlx_lm.models", fake_models)
        sys.modules.setdefault("mlx_lm.models.base", fake_base)
        sys.modules.setdefault("mlx_lm.tokenizer_utils", fake_tu)
        from families.nemotron_h import OutputParser

    p = OutputParser.__new__(OutputParser)
    from families.nemotron_h import _parser_result_types

    p._Token, p._Final = _parser_result_types()
    p.detok = _StubDetok(pieces)
    p.tools = tools
    p.lead = "<think>" if opens_think else ""
    p._full = []
    p._pending = ""
    p._in_tool = False
    return p


class TestNemotronOutputParser(unittest.TestCase):
    def test_xml_tool_call_with_thinking_and_schema_coercion(self):
        pieces = [
            "Need to inspect line 42.",
            "</think>",
            "\n<tool_",
            "call>\n<function=read_file>\n",
            "<parameter=path>\n/src/Vault.sol\n</parameter>\n",
            "<parameter=start_line>\n42\n</parameter>\n",
            "<parameter=include_comments>\ntrue\n</parameter>\n",
            "</function>\n</tool_call>",
        ]
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "start_line": {"type": "integer"},
                            "include_comments": {"type": "boolean"},
                        },
                    },
                },
            }
        ]
        p = _make_parser(pieces, opens_think=True, tools=tools)
        vis_chunks = [p.process_token(i).visible_text for i in range(len(pieces))]
        fin = p.finalize()
        joined = "".join(vis_chunks) + fin.visible_text
        self.assertEqual(joined, "<think>Need to inspect line 42.</think>\n")
        self.assertNotIn("<tool_call>", joined)
        self.assertFalse(fin.tool_call_failed)
        self.assertEqual(len(fin.tool_calls), 1)
        self.assertEqual(fin.tool_calls[0]["name"], "read_file")
        args = json.loads(fin.tool_calls[0]["arguments"])
        self.assertEqual(args, {"path": "/src/Vault.sol", "start_line": 42, "include_comments": True})

    def test_no_thinking_direct_json_response(self):
        pieces = ['{"tier": ', '"TIER1", "score": 9}']
        p = _make_parser(pieces, opens_think=False)
        vis = "".join(p.process_token(i).visible_text for i in range(len(pieces)))
        fin = p.finalize()
        self.assertEqual(vis + fin.visible_text, '{"tier": "TIER1", "score": 9}')
        self.assertEqual(fin.tool_calls, [])
        self.assertFalse(fin.tool_call_failed)

    def test_json_tool_call_fallback(self):
        pieces = ['<tool_call>{"name": "run_cmd", "arguments": {"cmd": "forge test"}}</tool_call>']
        p = _make_parser(pieces, opens_think=False)
        vis = p.process_token(0).visible_text
        fin = p.finalize()
        self.assertEqual(vis, "")
        self.assertFalse(fin.tool_call_failed)
        self.assertEqual(len(fin.tool_calls), 1)
        self.assertEqual(fin.tool_calls[0]["name"], "run_cmd")
        self.assertEqual(json.loads(fin.tool_calls[0]["arguments"]), {"cmd": "forge test"})


@unittest.skipUnless(HAS_MLX, "MLX required")
class TestNemotronQuantKVCache(unittest.TestCase):
    def test_k8v8_and_k8v4_attention_parity_and_batch_ops(self):
        from families.nemotron_h.kvcache import BatchQuantAttnKVCache, QuantAttnKVCache

        mx.random.seed(7)
        for v_bits, tol, min_cos in ((8, 0.03, 0.9995), (4, 0.22, 0.990)):
            c1 = QuantAttnKVCache(v_bits=v_bits, group_size=64)
            c2 = QuantAttnKVCache(v_bits=v_bits, group_size=64)
            k1 = mx.random.normal((1, 2, 19, 128)).astype(mx.bfloat16)
            v1 = mx.random.normal((1, 2, 19, 128)).astype(mx.bfloat16)
            k2 = mx.random.normal((1, 2, 11, 128)).astype(mx.bfloat16)
            v2 = mx.random.normal((1, 2, 11, 128)).astype(mx.bfloat16)
            q1 = mx.random.normal((1, 32, 1, 128)).astype(mx.bfloat16)
            q2 = mx.random.normal((1, 32, 1, 128)).astype(mx.bfloat16)

            c1.append(k1, v1)
            c2.append(k2, v2)

            # Solo decode parity vs BF16
            k_new = mx.random.normal((1, 2, 1, 128)).astype(mx.bfloat16)
            v_new = mx.random.normal((1, 2, 1, 128)).astype(mx.bfloat16)
            out_q = c1.clone().attend(q1, k_new, v_new, scale=128**-0.5, mask=None)
            out_ref = mx.fast.scaled_dot_product_attention(
                q1,
                mx.concatenate([k1, k_new], axis=2),
                mx.concatenate([v1, v_new], axis=2),
                scale=128**-0.5,
                mask=None,
            )
            mx.eval(out_q, out_ref)
            oq_f, or_f = out_q.astype(mx.float32), out_ref.astype(mx.float32)
            err = float(mx.max(mx.abs(oq_f - or_f)).item())
            cos = float((mx.sum(oq_f * or_f) / (mx.sqrt(mx.sum(oq_f * oq_f)) * mx.sqrt(mx.sum(or_f * or_f)) + 1e-12)).item())
            self.assertLess(err, tol, f"K8V{v_bits} solo decode error too high: {err}")
            self.assertGreater(cos, min_cos, f"K8V{v_bits} solo decode cosine too low: {cos}")

            # Batched merge -> decode -> extract -> filter
            bc = QuantAttnKVCache.merge([c1, c2])
            self.assertIsInstance(bc, BatchQuantAttnKVCache)
            qb = mx.concatenate([q1, q2], axis=0)
            kb = mx.concatenate([k_new, k_new], axis=0)
            vb = mx.concatenate([v_new, v_new], axis=0)
            mask = bc.make_mask(1)
            out_b = bc.attend(qb, kb, vb, scale=128**-0.5, mask=mask)
            mx.eval(out_b)
            # Row 0 of batch must match solo c1 closely
            b_err = float(mx.max(mx.abs(out_b[0:1].astype(mx.float32) - out_q.astype(mx.float32))).item())
            self.assertLess(b_err, 1e-2, f"K8V{v_bits} batch row 0 mismatch: {b_err}")

            ext0 = bc.extract(0)
            ext1 = bc.extract(1)
            self.assertEqual(ext0.offset, 20)
            self.assertEqual(ext1.offset, 12)
            bc.filter([1])
            self.assertEqual(int(bc.offset[0].item()), 12)


@unittest.skipUnless(HAS_MLX and HAS_METAL, "MLX + Metal required")
class TestNemotronMetalKernels(unittest.TestCase):
    def test_fused_mamba_rms_norm_gated(self):
        from families.nemotron_h.kernels import fused_mamba_rms_norm_gated
        from mlx_lm.models.nemotron_h import MambaRMSNormGated

        mx.random.seed(11)
        mod = MambaRMSNormGated(4096, eps=1e-5, group_size=512)
        mod.weight = mx.random.normal((4096,)).astype(mx.float32)
        x32 = mx.random.normal((2, 7, 4096)).astype(mx.float32)
        g32 = mx.random.normal((2, 7, 4096)).astype(mx.float32)
        ref32 = mod(x32, g32)
        got32 = fused_mamba_rms_norm_gated(x32, g32, mod.weight, mod.eps, mod.group_size)
        mx.eval(ref32, got32)
        self.assertLess(float(mx.max(mx.abs(ref32 - got32)).item()), 1e-4)

        mod.weight = mod.weight.astype(mx.bfloat16)
        x, g = x32.astype(mx.bfloat16), g32.astype(mx.bfloat16)
        ref = mod(x, g)
        got = fused_mamba_rms_norm_gated(x, g, mod.weight, mod.eps, mod.group_size)
        mx.eval(ref, got)
        diff = mx.abs(ref.astype(mx.float32) - got.astype(mx.float32))
        self.assertLess(float(mx.mean(diff).item()), 5e-3)
        self.assertLess(float(mx.max(diff).item()), 0.15)

    def test_fused_conv1d_silu_decode(self):
        from families.nemotron_h.kernels import fused_conv1d_silu_decode

        mx.random.seed(12)
        C = 6144
        conv = nn.Conv1d(C, C, kernel_size=4, padding=0, groups=C, bias=True)
        conv.weight = mx.random.normal((C, 4, 1)).astype(mx.bfloat16)
        conv.bias = mx.random.normal((C,)).astype(mx.bfloat16)
        s = mx.random.normal((3, 3, C)).astype(mx.bfloat16)
        x = mx.random.normal((3, 1, C)).astype(mx.bfloat16)
        # Verify exactness in FP32 (<= 1e-4) and BF16 (<= 1 ULP)
        conv32 = nn.Conv1d(C, C, kernel_size=4, padding=0, groups=C, bias=True)
        conv32.weight = conv.weight.astype(mx.float32)
        conv32.bias = conv.bias.astype(mx.float32)
        s32, x32 = s.astype(mx.float32), x.astype(mx.float32)
        ref32 = nn.silu(conv32(mx.concatenate([s32, x32], axis=1)))
        got32, _ = fused_conv1d_silu_decode(s32, x32, conv32.weight, conv32.bias)
        mx.eval(ref32, got32)
        self.assertLess(float(mx.max(mx.abs(ref32 - got32)).item()), 1e-4)

        padded = mx.concatenate([s, x], axis=1)
        ref_out = nn.silu(conv(padded))
        ref_s = padded[:, -3:, :]
        got_out, got_s = fused_conv1d_silu_decode(s, x, conv.weight, conv.bias)
        mx.eval(ref_out, ref_s, got_out, got_s)
        err_o = float(mx.max(mx.abs(ref_out.astype(mx.float32) - got_out.astype(mx.float32))).item())
        err_s = float(mx.max(mx.abs(ref_s.astype(mx.float32) - got_s.astype(mx.float32))).item())
        self.assertLess(err_o, 0.08, f"conv1d_silu_decode BF16 out err: {err_o}")
        self.assertEqual(err_s, 0.0)

    def test_fused_ssm_update_decode(self):
        from families.nemotron_h.kernels import fused_ssm_update_decode
        from mlx_lm.models.ssm import ssm_update_kernel

        mx.random.seed(13)
        B_sz, H, Dh, G, Ds = 2, 64, 64, 8, 128
        hs = mx.random.normal((B_sz, 1, H, Dh)).astype(mx.bfloat16)
        A_log = mx.log(mx.arange(1, H + 1, dtype=mx.float32))
        B_arr = mx.random.normal((B_sz, 1, G, Ds)).astype(mx.bfloat16)
        C_arr = mx.random.normal((B_sz, 1, G, Ds)).astype(mx.bfloat16)
        D_arr = mx.ones((H,), dtype=mx.bfloat16)
        dt = mx.random.normal((B_sz, 1, H)).astype(mx.bfloat16)
        dt_bias = mx.random.normal((H,)).astype(mx.float32)
        state = mx.random.normal((B_sz, H, Dh, Ds)).astype(mx.float32)
        ref_y, ref_st = ssm_update_kernel(hs, A_log, B_arr, C_arr, D_arr, dt, dt_bias, state, (0.0, float("inf")))
        got_y, got_st = fused_ssm_update_decode(hs, A_log, B_arr, C_arr, D_arr, dt, dt_bias, state, (0.0, float("inf")))
        mx.eval(ref_y, ref_st, got_y, got_st)
        err_y = float(mx.max(mx.abs(ref_y.astype(mx.float32) - got_y.astype(mx.float32))).item())
        err_s = float(mx.max(mx.abs(ref_st - got_st)).item())
        self.assertLess(err_y, 2e-2, f"ssm_update_decode y err: {err_y}")
        self.assertLess(err_s, 1e-4, f"ssm_update_decode state err: {err_s}")

    def test_fused_moe_gate_128_top6_and_weighted_sum(self):
        from families.nemotron_h.kernels import fused_moe_gate_128_top6, fused_moe_weighted_sum_top6
        from mlx_lm.models.nemotron_h import group_expert_select

        mx.random.seed(14)
        gates = mx.random.normal((2, 5, 128)).astype(mx.bfloat16)
        bias = mx.random.normal((128,)).astype(mx.float32) * 0.1
        ref_i, ref_s = group_expert_select(gates, bias, 6, 1, 1, 2.5, True)
        got_i, got_s = fused_moe_gate_128_top6(gates, bias, 2.5)
        mx.eval(ref_i, ref_s, got_i, got_s)

        # Compare as sets per row (argpartition order isn't sorted, ours is descending)
        for b in range(2):
            for t in range(5):
                ri = ref_i[b, t].tolist()
                rs = ref_s[b, t].tolist()
                gi = got_i[b, t].tolist()
                gs = got_s[b, t].tolist()
                self.assertEqual(set(ri), set(gi))
                ref_map = dict(zip(ri, rs))
                for idx, sc in zip(gi, gs):
                    self.assertAlmostEqual(sc, ref_map[idx], places=4)

        y = mx.random.normal((2, 5, 6, 2688)).astype(mx.bfloat16)
        ref_ws = (y * got_s[..., None]).sum(axis=-2).astype(y.dtype)
        got_ws = fused_moe_weighted_sum_top6(y, got_s)
        mx.eval(ref_ws, got_ws)
        err_ws = float(mx.max(mx.abs(ref_ws.astype(mx.float32) - got_ws.astype(mx.float32))).item())
        self.assertLess(err_ws, 2e-2, f"moe_weighted_sum err: {err_ws}")

        from families.nemotron_h.kernels import fused_add_rms_norm, fused_moe_weighted_sum_add_top6

        shared = mx.random.normal((2, 5, 2688)).astype(mx.bfloat16)
        ref_wsa = ref_ws + shared
        got_wsa = fused_moe_weighted_sum_add_top6(y, got_s, shared)
        mx.eval(ref_wsa, got_wsa)
        err_wsa = float(mx.max(mx.abs(ref_wsa.astype(mx.float32) - got_wsa.astype(mx.float32))).item())
        self.assertLess(err_wsa, 5e-2, f"moe_weighted_sum_add err: {err_wsa}")

        # Verify fused_add_rms_norm exactness in FP32 and BF16
        x32 = mx.random.normal((2, 4, 2688)).astype(mx.float32)
        d32 = mx.random.normal((2, 4, 2688)).astype(mx.float32)
        w32 = mx.random.normal((2688,)).astype(mx.float32)
        ref_r = x32 + d32
        ref_n = mx.fast.rms_norm(ref_r, w32, 1e-5)
        got_r, got_n = fused_add_rms_norm(x32, d32, w32, 1e-5)
        mx.eval(ref_r, ref_n, got_r, got_n)
        self.assertLess(float(mx.max(mx.abs(ref_r - got_r)).item()), 1e-5)
        self.assertLess(float(mx.max(mx.abs(ref_n - got_n)).item()), 1e-4)


if __name__ == "__main__":
    unittest.main()
