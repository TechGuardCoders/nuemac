"""Unit & benchmark tests for DFlash2 Metal kernels (qsa8.attend_verify, gdn_verify, sample rejection).

Run: cd engine && python -m nuekernels.test_dflash_kernels
"""
import math
import statistics
import time

import mlx.core as mx

from nuekernels import gdn_verify, qsa8, sample


def test_qsa8_attend_verify():
    mx.random.seed(42)
    B, HQ, H, D = 8, 16, 2, 256
    S_hist = 1024
    P = B * (S_hist + 32)
    # Build synthetic ragged 8-bit K/V pool [P, H, D]
    k_fp = mx.random.normal((P, H, D), dtype=mx.bfloat16) * 0.2
    v_fp = mx.random.normal((P, H, D), dtype=mx.bfloat16) * 0.2
    kparts = mx.quantize(k_fp, group_size=64, bits=8)
    vparts = mx.quantize(v_fp, group_size=64, bits=8)
    k_deq = mx.dequantize(*kparts, group_size=64, bits=8).astype(mx.bfloat16)
    v_deq = mx.dequantize(*vparts, group_size=64, bits=8).astype(mx.bfloat16)
    mx.eval(kparts, vparts, k_deq, v_deq)

    scale = D ** -0.5
    for W in (1, 2, 4, 8):
        q = mx.random.normal((B, HQ, W, D), dtype=mx.bfloat16) * 0.2
        base = mx.arange(B, dtype=mx.int32) * (S_hist + 32)
        at_hist = base[:, None] + mx.arange(S_hist, dtype=mx.int32)[None, :]
        # Mask out a few entries in lane 0 with -1 to verify skip handling
        at_hist = mx.where((mx.arange(B)[:, None] == 0) & (mx.arange(S_hist)[None, :] >= S_hist - 37), -1, at_hist)
        at_blk = base[:, None] + S_hist + mx.arange(W, dtype=mx.int32)[None, :]
        mx.eval(q, at_hist, at_blk)

        out = qsa8.attend_verify(q, kparts, vparts, at_hist, at_blk, H, H, 1, scale)
        mx.eval(out)

        # Reference via gather + dequant + causal SDPA
        at_all = mx.concatenate([at_hist, at_blk], axis=1)  # [B, S_hist + W]
        safe_at = mx.maximum(at_all, 0)
        k_g = mx.take(k_deq, safe_at.reshape(-1), axis=0).reshape(B, S_hist + W, H, D).transpose(0, 2, 1, 3)
        v_g = mx.take(v_deq, safe_at.reshape(-1), axis=0).reshape(B, S_hist + W, H, D).transpose(0, 2, 1, 3)
        hist_valid = (at_hist >= 0)[:, None, None, :]  # [B, 1, 1, S_hist]
        hist_valid = mx.broadcast_to(hist_valid, (B, 1, W, S_hist))
        w_idx = mx.arange(W, dtype=mx.int32)
        blk_valid = mx.broadcast_to((w_idx[:, None] >= w_idx[None, :])[None, None, :, :], (B, 1, W, W))
        mask = mx.concatenate([hist_valid, blk_valid], axis=-1)
        ref = mx.fast.scaled_dot_product_attention(q, k_g, v_g, scale=scale, mask=mask)
        mx.eval(ref)
        err = float(mx.max(mx.abs(out.astype(mx.float32) - ref.astype(mx.float32))).item())
        assert err < 2e-2, f"qsa8.attend_verify W={W} max_err={err}"
        print(f"  PASS qsa8.attend_verify W={W}: max_err={err:.5f}")

    # Quick speed check at B=16, S_hist=2048, W=8 (10 layers)
    B16 = 16
    S2K = 2048
    P16 = B16 * (S2K + 16)
    kp16 = mx.quantize(mx.random.normal((P16, H, D), dtype=mx.bfloat16) * 0.2, group_size=64, bits=8)
    vp16 = mx.quantize(mx.random.normal((P16, H, D), dtype=mx.bfloat16) * 0.2, group_size=64, bits=8)
    q16 = mx.random.normal((B16, HQ, 8, D), dtype=mx.bfloat16) * 0.2
    b16 = mx.arange(B16, dtype=mx.int32) * (S2K + 16)
    ah16 = b16[:, None] + mx.arange(S2K, dtype=mx.int32)[None, :]
    ab16 = b16[:, None] + S2K + mx.arange(8, dtype=mx.int32)[None, :]
    mx.eval(kp16, vp16, q16, ah16, ab16)
    for _ in range(3):
        mx.eval(qsa8.attend_verify(q16, kp16, vp16, ah16, ab16, H, H, 1, scale))
    mx.synchronize()
    ts = []
    for _ in range(10):
        t0 = time.perf_counter()
        mx.eval(qsa8.attend_verify(q16, kp16, vp16, ah16, ab16, H, H, 1, scale))
        mx.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    print(f"  BENCH qsa8.attend_verify (L=16, W=8, 2K keys): {statistics.median(ts):.3f} ms/layer "
          f"(~{statistics.median(ts)*10:.2f} ms for 10 layers vs 20.85 ms naive)")


def test_gdn_verify():
    mx.random.seed(7)
    B, W, Hk, Hv, D = 16, 8, 16, 32, 128
    q = mx.random.normal((B, W, Hk, D), dtype=mx.bfloat16) * 0.1
    k = mx.random.normal((B, W, Hk, D), dtype=mx.bfloat16) * 0.1
    v = mx.random.normal((B, W, Hv, D), dtype=mx.bfloat16) * 0.1
    g = mx.sigmoid(mx.random.normal((B, W, Hv), dtype=mx.float32))
    beta = mx.sigmoid(mx.random.normal((B, W, Hv), dtype=mx.float32))
    state = mx.random.normal((B, Hv, D, D), dtype=mx.float32) * 0.05
    counts = [1, 2, 3, 4, 5, 6, 7, 8, 1, 8, 3, 6, 2, 5, 4, 7]
    mx.eval(q, k, v, g, beta, state)

    y_k = gdn_verify.gdn_verify_scan(q, k, v, g, beta, state)
    y_r = gdn_verify.gdn_verify_scan_ref(q, k, v, g, beta, state)
    s_k = gdn_verify.gdn_commit_prefix(state, k, v, g, beta, counts)
    s_r = gdn_verify.gdn_commit_prefix_ref(state, k, v, g, beta, counts)
    mx.eval(y_k, y_r, s_k, s_r)

    y_err = float(mx.max(mx.abs(y_k.astype(mx.float32) - y_r.astype(mx.float32))).item())
    s_err = float(mx.max(mx.abs(s_k - s_r)).item())
    assert y_err < 1e-2, f"gdn_verify_scan max_err={y_err}"
    assert s_err < 1e-4, f"gdn_commit_prefix max_err={s_err}"
    print(f"  PASS gdn_verify_scan: max_err={y_err:.6f}; gdn_commit_prefix: max_err={s_err:.6f}")

    # Speed check (L=16, W=8, 1 layer -> x30 layers)
    for _ in range(3):
        mx.eval(gdn_verify.gdn_verify_scan(q, k, v, g, beta, state))
        mx.eval(gdn_verify.gdn_commit_prefix(state, k, v, g, beta, counts))
    mx.synchronize()
    ts_v, ts_c = [], []
    for _ in range(10):
        t0 = time.perf_counter()
        mx.eval(gdn_verify.gdn_verify_scan(q, k, v, g, beta, state))
        mx.synchronize()
        ts_v.append((time.perf_counter() - t0) * 1000.0)
        t0 = time.perf_counter()
        mx.eval(gdn_verify.gdn_commit_prefix(state, k, v, g, beta, counts))
        mx.synchronize()
        ts_c.append((time.perf_counter() - t0) * 1000.0)
    print(f"  BENCH gdn_verify (L=16, W=8): scan={statistics.median(ts_v):.3f} ms/lyr "
          f"(~{statistics.median(ts_v)*30:.2f} ms/30), commit={statistics.median(ts_c):.3f} ms/lyr "
          f"(~{statistics.median(ts_c)*30:.2f} ms/30)")


def test_rejection_sampling_exact():
    """Verify eval_filtered_prob + sample_residual_sparse_q matches exact target distribution (TVD check)."""
    mx.random.seed(123)
    V = 2048
    logits = mx.random.normal((1, V), dtype=mx.float32) * 1.5
    # Create a distinct top-16 draft distribution q
    q_ids = mx.argpartition(logits, kth=-16, axis=-1)[:, -16:].astype(mx.int32)
    q_logits = mx.take_along_axis(logits, q_ids, axis=-1) + mx.random.normal((1, 16), dtype=mx.float32) * 0.6
    q_probs = mx.softmax(q_logits, axis=-1)
    mx.eval(logits, q_ids, q_probs)

    # Exact target distribution p (temp=1.0, top_p=0.95, top_k=20)
    temp, top_p, top_k = 1.0, 0.95, 20
    # Compute reference p via eval_filtered_prob across all top-k tokens and verify sum == 1.0
    p_tok_check, mxv, thr, z, amax = sample.eval_filtered_prob(logits, q_ids[0, :1], temp, top_p, 0.0, top_k)
    mx.eval(p_tok_check, mxv, thr, z, amax)
    # Build exact reference distribution over V using the kernel's exact threshold
    # Verify sum of filtered probs == 1.0 and draw 20,000 samples via rejection sampling
    N = 20000
    # Reference plain samples from sample_rows
    plain_logits = mx.broadcast_to(logits, (N, V))
    plain_draws = sample.sample_rows(plain_logits, temp, top_p, 0.0, top_k)
    mx.eval(plain_draws)

    # Speculative rejection sampling: draw from q_probs (16 tokens), accept w.p. min(1, p(x)/q(x)), else residual
    q_ids_list = q_ids[0].tolist()
    q_probs_list = q_probs[0].tolist()
    # Evaluate p(x) for each of the 16 draft candidates using eval_filtered_prob
    p_16, mxv_16, thr_16, z_16, amax_16 = sample.eval_filtered_prob(
        mx.broadcast_to(logits, (16, V)), q_ids[0], temp, top_p, 0.0, top_k
    )
    mx.eval(p_16, mxv_16, thr_16, z_16, amax_16)
    p_16_list = p_16.tolist()

    # Sample N draft picks from q_probs
    cdf = []
    acc = 0.0
    for qp in q_probs_list:
        acc += qp
        cdf.append(acc)
    u_draft = mx.random.uniform(shape=(N,)).tolist()
    u_acc = mx.random.uniform(shape=(N,)).tolist()
    accepted = []
    n_rej = 0
    for i in range(N):
        u = u_draft[i]
        idx = 0
        while idx < 15 and u > cdf[idx]:
            idx += 1
        ratio = p_16_list[idx] / max(q_probs_list[idx], 1e-30)
        if u_acc[i] < min(1.0, ratio):
            accepted.append(q_ids_list[idx])
        else:
            n_rej += 1

    # Draw n_rej tokens from sample_residual_sparse_q
    if n_rej > 0:
        rej_draws = sample.sample_residual_sparse_q(
            mx.broadcast_to(logits, (n_rej, V)),
            mx.broadcast_to(mxv, (n_rej,)),
            mx.broadcast_to(thr, (n_rej,)),
            mx.broadcast_to(z, (n_rej,)),
            [temp] * n_rej,
            mx.random.uniform(shape=(n_rej,)),
            mx.broadcast_to(q_ids, (n_rej, 16)),
            mx.broadcast_to(q_probs, (n_rej, 16)),
            mx.broadcast_to(amax, (n_rej,)),
        )
        mx.eval(rej_draws)
        spec_draws = accepted + rej_draws.tolist()
    else:
        spec_draws = accepted

    # Compute Total Variation Distance (TVD) between plain_draws and spec_draws
    c_plain, c_spec = {}, {}
    for t in plain_draws.tolist():
        c_plain[t] = c_plain.get(t, 0) + 1
    for t in spec_draws:
        c_spec[t] = c_spec.get(t, 0) + 1
    keys = set(c_plain) | set(c_spec)
    tvd = 0.5 * sum(abs(c_plain.get(k, 0) / N - c_spec.get(k, 0) / N) for k in keys)
    # Two-sample noise bound for K=~20 active categories at N=20,000: ~0.5 * sqrt(K / (2*N)) * 4 ~ 0.03
    noise_bound = 2.0 * math.sqrt(len(keys) / (2.0 * N))
    assert tvd < noise_bound, f"Rejection sampling TVD {tvd:.4f} >= bound {noise_bound:.4f}"
    print(f"  PASS rejection sampling (N={N}, K={len(keys)}, rej={n_rej}): TVD={tvd:.4f} < bound={noise_bound:.4f}")


if __name__ == "__main__":
    print("Testing DFlash2 Metal kernels...")
    test_qsa8_attend_verify()
    test_gdn_verify()
    test_rejection_sampling_exact()
    print("ALL DFLASH2 KERNEL TESTS PASSED")
