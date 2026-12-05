"""Check the qsa8 kernels against the MLX route on random 8-bit K/V (no model). Run from engine/:
    python -m nuekernels.test_qsa8
gather_dequant must be bit-identical to take + mx.dequantize; attend within a few bf16 ulps of SDPA over the
dequantized rows (it dequantizes in float without rounding K/V to bf16); index_scores must select the same blocks as
oMLX's batched selection (when oMLX is installed). Prints timings for 16 rows."""
import time

import mlx.core as mx

from nuekernels import qsa8

H, HQ, D = 2, 16, 256


def _timed(fn, reps=20):
    mx.eval(fn())
    t = time.perf_counter()
    for _ in range(reps):
        mx.eval(fn())
    return (time.perf_counter() - t) / reps * 1000


def main():
    mx.random.seed(0)
    ok = True
    for B, N, S in ((1, 8192, 2051), (16, 8192, 2051), (4, 3000, 700)):
        P = B * (N + 256)
        kp = mx.quantize((mx.random.normal((P, H, D)) * 2).astype(mx.bfloat16), group_size=64, bits=8)
        vp = mx.quantize(mx.random.normal((P, H, D)).astype(mx.bfloat16), group_size=64, bits=8)
        base = mx.arange(B, dtype=mx.int32)[:, None] * (N + 256)
        tok = mx.sort(mx.random.randint(0, N, (B, S)).astype(mx.int32), axis=-1)
        valid = mx.random.uniform(shape=(B, S)) > 0.05
        at = mx.where(valid, base + tok, -1)
        q = mx.random.normal((B, HQ, 1, D)).astype(mx.bfloat16)

        def ref_kv(parts):
            g = tuple(mx.take(p, (base + mx.where(valid, tok, 0)).reshape(-1), axis=0) for p in parts)
            return mx.dequantize(*g, group_size=64, bits=8).reshape(B, S, H, D).transpose(0, 2, 1, 3)

        rk, rv = ref_kv(kp), ref_kv(vp)
        ref = mx.fast.scaled_dot_product_attention(q, rk, rv, scale=D ** -0.5, mask=valid[:, None, None])
        gk, gv = qsa8.gather_dequant(kp, vp, at, H, H, 1)
        m = valid[:, None, :, None]
        g_err = max(float(mx.max(mx.abs(mx.where(m, a.astype(mx.float32) - b.astype(mx.float32), 0))))
                    for a, b in ((gk, rk), (gv, rv)))
        out = qsa8.attend(q, kp, vp, at, H, H, 1, D ** -0.5, chunk=256, sg=4, rt=2)
        a_err = float(mx.max(mx.abs(out.astype(mx.float32) - ref.astype(mx.float32))))
        good = g_err == 0.0 and a_err < 0.05
        ok &= good
        line = f"B={B:2d} S={S}: gather max err {g_err}, attend max err {a_err:.4f} {'ok' if good else 'FAIL'}"
        if B == 16:
            line += (f" | MLX route {_timed(lambda: mx.fast.scaled_dot_product_attention(q, *[ref_kv(p) for p in (kp, vp)], scale=D ** -0.5, mask=valid[:, None, None])):.3f} ms,"  # noqa: E501
                     f" attend {_timed(lambda: qsa8.attend(q, kp, vp, at, H, H, 1, D ** -0.5, chunk=256, sg=4, rt=2)):.3f} ms")
        print(line)
    try:
        from omlx.patches.mlx_vlm_qwen4_exp_compat import apply_mlx_vlm_qwen4_exp_compat_patch

        apply_mlx_vlm_qwen4_exp_compat_patch()
        from mlx_vlm.models.qwen4_exp import qsa_fast as qf
        from families.qwen4 import q8kv
    except Exception as e:  # noqa: BLE001
        print(f"index_scores: skipped ({e})")
    else:
        for B, N in ((16, 32768), (1, 65536)):
            blocks = N // 4
            bank = (mx.random.normal((B, blocks + 256, 128)) * 0.3).astype(mx.bfloat16)
            iq = (mx.random.normal((B, 4, 1, 128)) * 0.3).astype(mx.bfloat16)
            lens = mx.array([N - 3 * (i * 997 % 5000) for i in range(B)], dtype=mx.int32)
            rt, rv = qf.batched_causal_block_selection(iq, bank[:, :blocks], lens[:, None], compress_ratio=4,
                                                       block_topk=512, indexer_head_dim=128)
            kt, kv = q8kv._select_batch(iq, bank, blocks, lens, 4, 512)
            same = bool(mx.array_equal(mx.where(rv[:, 0], rt[:, 0], -1), mx.where(kv, kt, -1)).item())
            ok &= same
            print(f"index_scores B={B} N={N}: same selection {same}")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
