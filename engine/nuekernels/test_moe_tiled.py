"""Correctness and speed tests for grouped-expert tiled 4-bit MoE Metal kernel.

Run on Apple Silicon:
  cd engine && python -m nuekernels.test_moe_tiled
"""
import time
import mlx.core as mx
import mlx.nn as nn

from nuekernels import moe_tiled


class _FakeSwitchLinear:
    def __init__(self, w, s, b):
        self.weight = w
        self.scales = s
        self.biases = b
        self.bits = 4
        self.group_size = 64
        self.mode = "affine"


def _ref_moe(x, inds, scores, gu, dn):
    """Reference MLX gather_qmm + SwiGLU + weighted sum."""
    R, D = x.shape
    top_k = inds.shape[1]
    inter = gu.weight.shape[1] // 2
    # x: [R, 1, 1, D] -> gather_qmm over rhs_indices=inds [R, top_k]
    x4 = x[:, None, None, :]
    gu_out = mx.gather_qmm(
        x4, gu.weight, gu.scales, gu.biases,
        rhs_indices=inds, transpose=True, group_size=64, bits=4, mode="affine",
    ).reshape(R, top_k, 2 * inter)
    g = gu_out[..., :inter]
    u = gu_out[..., inter:]
    h = nn.silu(g) * u
    dn_out = mx.gather_qmm(
        h[:, :, None, :], dn.weight, dn.scales, dn.biases,
        rhs_indices=inds, transpose=True, group_size=64, bits=4, mode="affine",
    ).reshape(R, top_k, D)
    return (dn_out * scores[:, :, None]).sum(axis=1)


def main():
    mx.random.seed(42)
    E, D, inter, top_k = 256, 2048, 512, 8
    # Quantize realistic random 4-bit weights (scale ~ 0.02 like real MoE layers)
    w_gu_f = (mx.random.normal((E, 2 * inter, D)) * 0.02).astype(mx.bfloat16)
    w_dn_f = (mx.random.normal((E, D, inter)) * 0.02).astype(mx.bfloat16)
    gu = _FakeSwitchLinear(*mx.quantize(w_gu_f, group_size=64, bits=4))
    dn = _FakeSwitchLinear(*mx.quantize(w_dn_f, group_size=64, bits=4))
    mx.eval(gu.weight, gu.scales, gu.biases, dn.weight, dn.scales, dn.biases)

    print("=== Accuracy test (vs MLX gather_qmm + SwiGLU) ===")
    for R in (1, 4, 8, 16, 24, 32, 48, 64, 96, 112):
        x = (mx.random.normal((R, D)) * 0.5).astype(mx.bfloat16)
        logits = mx.random.normal((R, E))
        probs = mx.softmax(logits, axis=-1)
        inds = mx.argpartition(probs, kth=-top_k, axis=-1)[:, -top_k:].astype(mx.uint32)
        sc = mx.take_along_axis(probs, inds.astype(mx.int32), axis=-1)
        sc = (sc / sc.sum(axis=-1, keepdims=True)).astype(mx.bfloat16)
        mx.eval(x, inds, sc)

        ref = _ref_moe(x, inds, sc, gu, dn)
        got = moe_tiled.grouped_moe_routed(x, inds, sc, gu, dn)
        mx.eval(ref, got)
        diff = mx.abs(ref.astype(mx.float32) - got.astype(mx.float32))
        mx.eval(diff)
        max_e = float(diff.max().item())
        mean_e = float(diff.mean().item())
        rel = max_e / max(1e-6, float(mx.abs(ref.astype(mx.float32)).max().item()))
        print(f"  R={R:3d}: max_err={max_e:.6f} mean_err={mean_e:.6f} rel={rel:.5f}")
        assert max_e < 0.05 and rel < 0.02, f"Mismatch at R={R}: max_err={max_e}, rel={rel}"

    print("\n=== Speed test (single layer x 40 extrapolation, warm) ===")
    for R in (16, 24, 32, 48, 64, 96, 112, 128):
        x = (mx.random.normal((R, D)) * 0.5).astype(mx.bfloat16)
        logits = mx.random.normal((R, E))
        probs = mx.softmax(logits, axis=-1)
        inds = mx.argpartition(probs, kth=-top_k, axis=-1)[:, -top_k:].astype(mx.uint32)
        sc = mx.take_along_axis(probs, inds.astype(mx.int32), axis=-1)
        sc = (sc / sc.sum(axis=-1, keepdims=True)).astype(mx.bfloat16)
        mx.eval(x, inds, sc)
        # Warmup
        for _ in range(3):
            mx.eval(_ref_moe(x, inds, sc, gu, dn))
            mx.eval(moe_tiled.grouped_moe_routed(x, inds, sc, gu, dn))
        iters = 20
        t0 = time.perf_counter()
        outs1 = [_ref_moe(x, inds, sc, gu, dn) for _ in range(iters)]
        mx.eval(outs1)
        t_ref = (time.perf_counter() - t0) * 1000.0 / iters
        t1 = time.perf_counter()
        outs2 = [moe_tiled.grouped_moe_routed(x, inds, sc, gu, dn) for _ in range(iters)]
        mx.eval(outs2)
        t_got = (time.perf_counter() - t1) * 1000.0 / iters
        print(f"  R={R:3d}: gather_qmm={t_ref:.3f} ms ({t_ref*40:5.1f} ms/40L) | "
              f"moe_tiled={t_got:.3f} ms ({t_got*40:5.1f} ms/40L) | speedup={t_ref/t_got:.2f}x")
    print("ALL PASS")


if __name__ == "__main__":
    main()
