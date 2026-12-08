"""Unit & accuracy tests for Inkling 2 Turbo Metal kernels:
  - q8_flash_decode (K8V8 & K8V4) vs exact dequantized reference
  - q8_prefill_attend (K8V8 & K8V4) vs exact dequantized causal reference
  - global_slots_attend (K8V8 & K8V4, B=4) vs per-row reference
  - mix_messages_batch (rows=1, 4, 8) vs exact MLX reference
"""
import mlx.core as mx

from families.inkling2 import Q8GlobalKVCache, q8_rows_attention
from families.inkling2.mixkernel import mix_messages_batch
from families.inkling2.q8attn import q8_flash_decode, q8_prefill_attend
from families.inkling2.slots import global_slots_attend


def _ref_mix(x, m, down, gf):
    n, b, l, h = x.shape
    rows = b * l
    def unit_rms(t):
        return t * mx.rsqrt(mx.mean(t * t, axis=-1, keepdims=True) + 1e-6)
    z = mx.stack([unit_rms(x), unit_rms(m)], axis=1).astype(mx.bfloat16).reshape(2 * n, rows, h)
    low = (z @ down.reshape(2 * n, h, -1)).astype(mx.float32)
    low = low.reshape(n, 2, rows, -1).sum(axis=1).astype(mx.bfloat16)
    gates = (low @ gf).astype(mx.float32).reshape(n, b, l, 2 * h)
    return (1.0 - mx.tanh(gates[..., h:])) * x + mx.tanh(gates[..., :h]) * m


def test_all():
    mx.random.seed(42)
    hq, hkv, d, reln = 24, 8, 128, 1024
    scale = d ** -0.5

    # 1. mix_messages_batch for rows = 1, 4, 8
    for rows in (1, 4, 8):
        n, h = 2, 2304
        x = mx.random.normal((n, rows, 1, h)).astype(mx.float32) * 0.5
        m = mx.random.normal((n, rows, 1, h)).astype(mx.float32) * 0.5
        down = mx.random.normal((n, 2, h, 64)).astype(mx.bfloat16) * 0.1
        gf = mx.random.normal((n, 64, 2 * h)).astype(mx.bfloat16) * 0.1
        got = mix_messages_batch(x, m, down, gf)
        ref = _ref_mix(x, m, down, gf)
        err = float(mx.max(mx.abs(got - ref)).item())
        print(f"mix_messages_batch(rows={rows}): max_err={err:.6f}")
        assert err < 2e-2, f"mix_messages_batch err {err}"

    # 2. q8_flash_decode & q8_prefill_attend & global_slots_attend for K8V8 and K8V4
    for v_bits in (8, 4):
        P, L = 1300, 129   # odd L to test has1=False tail row!
        kv = Q8GlobalKVCache(2048, v_bits=v_bits)
        k_all = mx.random.normal((1, hkv, P + L, d)).astype(mx.bfloat16) * 0.3
        v_all = mx.random.normal((1, hkv, P + L, d)).astype(mx.bfloat16) * 0.3
        kv.append(k_all[:, :, :P, :], v_all[:, :, :P, :])
        kv.append(k_all[:, :, P:, :], v_all[:, :, P:, :])

        q = mx.random.normal((1, hq, L, d)).astype(mx.bfloat16) * 0.3
        rel = mx.random.normal((1, L, hq, reln)).astype(mx.bfloat16) * 0.1
        sink = mx.random.normal((1, L, hq)).astype(mx.bfloat16) * 0.2

        got_pf = q8_prefill_attend(q, kv, rel, sink, scale)
        ref_pf = q8_rows_attention(q, kv, rel, sink, scale)
        err_pf = float(mx.max(mx.abs(got_pf.astype(mx.float32) - ref_pf.astype(mx.float32))).item())
        print(f"q8_prefill_attend(K8V{v_bits}, P={P}, L={L}): max_err={err_pf:.6f}")
        assert err_pf < 5e-3, f"prefill err {err_pf}"

        # Decode last row via q8_flash_decode
        q1 = q[:, :, -1:, :]
        rel1 = rel[:, -1:, :, :]
        sink1 = sink[:, -1:, :]
        got_dec = q8_flash_decode(q1, kv, rel1, sink1, scale)
        ref_dec = ref_pf[:, :, -1:, :]
        err_dec = float(mx.max(mx.abs(got_dec.astype(mx.float32) - ref_dec.astype(mx.float32))).item())
        print(f"q8_flash_decode(K8V{v_bits}): max_err={err_dec:.6f}")
        assert err_dec < 5e-3, f"decode err {err_dec}"

        # Batched global_slots_attend (B=4)
        kvs = []
        lens = [120, 513, 1429, 900]
        qs, rels, sinks, refs = [], [], [], []
        for ln in lens:
            c = Q8GlobalKVCache(2048, v_bits=v_bits)
            ks = mx.random.normal((1, hkv, ln, d)).astype(mx.bfloat16) * 0.3
            vs = mx.random.normal((1, hkv, ln, d)).astype(mx.bfloat16) * 0.3
            c.append(ks, vs)
            kvs.append(c)
            qi = mx.random.normal((1, hq, 1, d)).astype(mx.bfloat16) * 0.3
            ri = mx.random.normal((1, 1, hq, reln)).astype(mx.bfloat16) * 0.1
            si = mx.random.normal((1, 1, hq)).astype(mx.bfloat16) * 0.2
            qs.append(qi); rels.append(ri); sinks.append(si)
            refs.append(q8_flash_decode(qi, c, ri, si, scale))
        got_sl = global_slots_attend(mx.concatenate(qs, 0), kvs, mx.concatenate(rels, 0), mx.concatenate(sinks, 0), scale)
        ref_sl = mx.concatenate(refs, 0)
        err_sl = float(mx.max(mx.abs(got_sl.astype(mx.float32) - ref_sl.astype(mx.float32))).item())
        print(f"global_slots_attend(K8V{v_bits}, B=4): max_err={err_sl:.6f}")
        assert err_sl < 5e-3, f"slots err {err_sl}"

    print("ALL_INKLING2_TURBO_KERNELS_PASS")


if __name__ == "__main__":
    test_all()
