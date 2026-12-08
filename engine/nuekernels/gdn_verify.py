"""Fused Metal kernels for batched Gated DeltaNet speculative verify and per-lane commit.

Why: Qwen4-35B-A3B has 30 GDN layers, each with recurrent state [B, Hv=32, Dv=128, Dk=128]
(60 MiB/lane, ~960 MiB at 16 lanes). Storing an 8-row recurrent state tape would take
~7.7 GiB and OOM a 64 GB Mac Studio. Instead:
  1. `gdn_verify_scan` reads the pre-block state S ONCE per (lane, head, dv_row) into
     4 float registers per SIMD lane (32 lanes x 4 dims = Dk=128) and runs the sequential
     delta-rule scan over W verify rows (W <= 16) entirely in registers, returning
     y [B, W, Hv, Dv] WITHOUT overwriting S.
  2. `gdn_commit_prefix` runs the exact same 4-register loop for w = 0 .. counts[b] - 1
     (each lane's accepted length m_b + 1) in a single dispatch and writes the updated
     state S_out [B, Hv, Dv, Dk].

Set NUEMAC_GDN_KERNEL=0 to use the pure-MLX reference path (used by tests and fallback).
"""
import os

import mlx.core as mx

USE_KERNEL = os.environ.get("NUEMAC_GDN_KERNEL", "1") != "0"

# 4 simdgroups (128 threads) per threadgroup = 4 dv rows of one (b, hv);
# each thread owns one float4 (4 dims) of Dk=128 via coalesced 16-byte float4 loads.
_VERIFY_SCAN = r"""
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint sg_idx = threadgroup_position_in_grid.x * 4u + sg;
    int B = params[0], W = params[1], Hk = params[2], Hv = params[3];
    uint total_rows = (uint)B * (uint)Hv * 128u;
    if (sg_idx >= total_rows) return;
    uint dv = sg_idx & 127u;
    uint bh = sg_idx >> 7;
    uint b = bh / (uint)Hv;
    uint hv = bh % (uint)Hv;
    uint hk = hv / (uint)(Hv / Hk);

    // Coalesced 16-byte float4 load of S[b, hv, dv, 0..127]
    const device float4* s_ptr = (const device float4*)(state + ((size_t)bh * 128u + dv) * 128u);
    float4 s = s_ptr[lane];

    for (int w = 0; w < W; w++) {
        size_t gw = ((size_t)b * (size_t)W + (size_t)w) * (size_t)Hv + hv;
        float g_val = g[gw];
        float b_val = beta[gw];
        size_t qk_base = (((size_t)b * (size_t)W + (size_t)w) * (size_t)Hk + hk) * 128u + (size_t)lane * 4u;
        float4 kv = float4(float(k[qk_base]), float(k[qk_base + 1]), float(k[qk_base + 2]), float(k[qk_base + 3]));

        s *= g_val;
        float4 sk = s * kv;
        float kv_mem = simd_sum(sk.x + sk.y + sk.z + sk.w);

        size_t v_idx = (((size_t)b * (size_t)W + (size_t)w) * (size_t)Hv + hv) * 128u + dv;
        float delta = (float(v[v_idx]) - kv_mem) * b_val;
        s += delta * kv;

        float4 qv = float4(float(q[qk_base]), float(q[qk_base + 1]), float(q[qk_base + 2]), float(q[qk_base + 3]));
        float4 sq = s * qv;
        float y_val = simd_sum(sq.x + sq.y + sq.z + sq.w);
        if (lane == 0) {
            out[v_idx] = T(y_val);
        }
    }
"""

_COMMIT_PREFIX = r"""
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint sg_idx = threadgroup_position_in_grid.x * 4u + sg;
    int B = params[0], W = params[1], Hk = params[2], Hv = params[3];
    uint total_rows = (uint)B * (uint)Hv * 128u;
    if (sg_idx >= total_rows) return;
    uint dv = sg_idx & 127u;
    uint bh = sg_idx >> 7;
    uint b = bh / (uint)Hv;
    uint hv = bh % (uint)Hv;
    uint hk = hv / (uint)(Hv / Hk);

    size_t s_off = ((size_t)bh * 128u + dv) * 128u;
    const device float4* s_in = (const device float4*)(state + s_off);
    device float4* s_out = (device float4*)(state_out + s_off);
    float4 s = s_in[lane];

    int n_acc = counts[b];
    if (n_acc > W) n_acc = W;
    for (int w = 0; w < n_acc; w++) {
        size_t gw = ((size_t)b * (size_t)W + (size_t)w) * (size_t)Hv + hv;
        float g_val = g[gw];
        float b_val = beta[gw];
        size_t k_base = (((size_t)b * (size_t)W + (size_t)w) * (size_t)Hk + hk) * 128u + (size_t)lane * 4u;
        float4 kv = float4(float(k[k_base]), float(k[k_base + 1]), float(k[k_base + 2]), float(k[k_base + 3]));

        s *= g_val;
        float4 sk = s * kv;
        float kv_mem = simd_sum(sk.x + sk.y + sk.z + sk.w);

        size_t v_idx = (((size_t)b * (size_t)W + (size_t)w) * (size_t)Hv + hv) * 128u + dv;
        float delta = (float(v[v_idx]) - kv_mem) * b_val;
        s += delta * kv;
    }
    s_out[lane] = s;
"""

_KERNELS = {}


def _k(name, src, ins, outs):
    if name not in _KERNELS:
        _KERNELS[name] = mx.fast.metal_kernel(
            name=name, input_names=ins, output_names=outs, source=src, ensure_row_contiguous=True
        )
    return _KERNELS[name]


def gdn_verify_scan_ref(q, k, v, g, beta, state):
    """Pure-MLX reference matching mlx_vlm.models.qwen3_5.gated_delta.gated_delta_ops."""
    B, W, Hk, Dk = q.shape
    Hv, Dv = v.shape[-2:]
    rep = Hv // Hk
    q_r = mx.repeat(q, rep, axis=-2).astype(mx.float32) if rep > 1 else q.astype(mx.float32)
    k_r = mx.repeat(k, rep, axis=-2).astype(mx.float32) if rep > 1 else k.astype(mx.float32)
    v_f = v.astype(mx.float32)
    g_f = g.astype(mx.float32)
    b_f = beta.astype(mx.float32)
    s = state.astype(mx.float32)
    ys = []
    for w in range(W):
        s = s * g_f[:, w, :, None, None]
        kv_mem = (s * k_r[:, w, :, None, :]).sum(axis=-1)
        delta = (v_f[:, w] - kv_mem) * b_f[:, w, :, None]
        s = s + delta[..., None] * k_r[:, w, :, None, :]
        y = (s * q_r[:, w, :, None, :]).sum(axis=-1)
        ys.append(y.astype(v.dtype))
    return mx.stack(ys, axis=1)


def gdn_commit_prefix_ref(state, k, v, g, beta, counts):
    """Pure-MLX reference for per-lane accepted prefix commit."""
    B, W, Hk, Dk = k.shape
    Hv, Dv = v.shape[-2:]
    rep = Hv // Hk
    k_r = mx.repeat(k, rep, axis=-2).astype(mx.float32) if rep > 1 else k.astype(mx.float32)
    v_f = v.astype(mx.float32)
    g_f = g.astype(mx.float32)
    b_f = beta.astype(mx.float32)
    s = state.astype(mx.float32)
    cnt = counts.tolist() if isinstance(counts, mx.array) else list(counts)
    out_lanes = []
    for b_idx in range(B):
        sb = s[b_idx: b_idx + 1]
        for w in range(min(W, int(cnt[b_idx]))):
            sb = sb * g_f[b_idx: b_idx + 1, w, :, None, None]
            kv_mem = (sb * k_r[b_idx: b_idx + 1, w, :, None, :]).sum(axis=-1)
            delta = (v_f[b_idx: b_idx + 1, w] - kv_mem) * b_f[b_idx: b_idx + 1, w, :, None]
            sb = sb + delta[..., None] * k_r[b_idx: b_idx + 1, w, :, None, :]
        out_lanes.append(sb)
    return mx.concatenate(out_lanes, axis=0)


def gdn_verify_scan(q, k, v, g, beta, state):
    """Fused batched GDN verify scan over W rows without modifying `state`.

    q, k:  [B, W, Hk, 128] (bf16/fp16/fp32)
    v:     [B, W, Hv, 128]
    g, beta: [B, W, Hv] (fp32)
    state: [B, Hv, 128, 128] (fp32)
    Returns y [B, W, Hv, 128] (v.dtype).
    """
    if not USE_KERNEL or q.shape[-1] != 128 or v.shape[-1] != 128 or state.dtype != mx.float32:
        return gdn_verify_scan_ref(q, k, v, g, beta, state)
    B, W, Hk, _ = q.shape
    Hv = v.shape[2]
    params = mx.array([B, W, Hk, Hv], dtype=mx.int32)
    n_sg = B * Hv * 128
    n_tg = (n_sg + 3) // 4
    kfn = _k("nuemac_gdn_verify_scan", _VERIFY_SCAN,
             ["q", "k", "v", "g", "beta", "state", "params"], ["out"])
    out, = kfn(
        inputs=[mx.contiguous(q.astype(v.dtype)), mx.contiguous(k.astype(v.dtype)), mx.contiguous(v),
                mx.contiguous(g.astype(mx.float32)), mx.contiguous(beta.astype(mx.float32)),
                mx.contiguous(state), params],
        template=[("T", v.dtype)],
        output_shapes=[(B, W, Hv, 128)],
        output_dtypes=[v.dtype],
        grid=(n_tg * 128, 1, 1),
        threadgroup=(128, 1, 1),
    )
    return out


# Fused previous-cycle commit + current-cycle verify scan in ONE pass over state S (Splash trick):
# Loads S ONCE into float4 registers, commits prev_counts[b] accepted rows from previous cycle,
# writes committed S_out, then immediately scans current W verify rows in registers -> out.
_COMMIT_AND_VERIFY = r"""
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint sg_idx = threadgroup_position_in_grid.x * 4u + sg;
    int B = params[0], W = params[1], Hk = params[2], Hv = params[3], PW = params[4];
    uint total_rows = (uint)B * (uint)Hv * 128u;
    if (sg_idx >= total_rows) return;
    uint dv = sg_idx & 127u;
    uint bh = sg_idx >> 7;
    uint b = bh / (uint)Hv;
    uint hv = bh % (uint)Hv;
    uint hk = hv / (uint)(Hv / Hk);

    size_t s_off = ((size_t)bh * 128u + dv) * 128u;
    const device float4* s_in = (const device float4*)(state + s_off);
    device float4* s_out = (device float4*)(state_out + s_off);
    float4 s = s_in[lane];

    int n_acc = prev_counts[b];
    if (n_acc > PW) n_acc = PW;
    for (int w = 0; w < n_acc; w++) {
        size_t gw = ((size_t)b * (size_t)PW + (size_t)w) * (size_t)Hv + hv;
        float g_val = prev_g[gw];
        float b_val = prev_beta[gw];
        size_t k_base = (((size_t)b * (size_t)PW + (size_t)w) * (size_t)Hk + hk) * 128u + (size_t)lane * 4u;
        float4 kv = float4(float(prev_k[k_base]), float(prev_k[k_base + 1]), float(prev_k[k_base + 2]), float(prev_k[k_base + 3]));
        s *= g_val;
        float4 sk = s * kv;
        float kv_mem = simd_sum(sk.x + sk.y + sk.z + sk.w);
        size_t v_idx = (((size_t)b * (size_t)PW + (size_t)w) * (size_t)Hv + hv) * 128u + dv;
        float delta = (float(prev_v[v_idx]) - kv_mem) * b_val;
        s += delta * kv;
    }
    s_out[lane] = s;

    for (int w = 0; w < W; w++) {
        size_t gw = ((size_t)b * (size_t)W + (size_t)w) * (size_t)Hv + hv;
        float g_val = g[gw];
        float b_val = beta[gw];
        size_t qk_base = (((size_t)b * (size_t)W + (size_t)w) * (size_t)Hk + hk) * 128u + (size_t)lane * 4u;
        float4 kv = float4(float(k[qk_base]), float(k[qk_base + 1]), float(k[qk_base + 2]), float(k[qk_base + 3]));
        s *= g_val;
        float4 sk = s * kv;
        float kv_mem = simd_sum(sk.x + sk.y + sk.z + sk.w);
        size_t v_idx = (((size_t)b * (size_t)W + (size_t)w) * (size_t)Hv + hv) * 128u + dv;
        float delta = (float(v[v_idx]) - kv_mem) * b_val;
        s += delta * kv;
        float4 qv = float4(float(q[qk_base]), float(q[qk_base + 1]), float(q[qk_base + 2]), float(q[qk_base + 3]));
        float4 sq = s * qv;
        float y_val = simd_sum(sq.x + sq.y + sq.z + sq.w);
        if (lane == 0) {
            out[v_idx] = T(y_val);
        }
    }
"""


def gdn_commit_and_verify(state, prev_k, prev_v, prev_g, prev_beta, prev_counts, q, k, v, g, beta):
    """Fused previous-cycle commit + current-cycle verify scan in ONE dispatch over S.
    Returns (y [B, W, Hv, 128], state_committed [B, Hv, 128, 128])."""
    if not USE_KERNEL or q.shape[-1] != 128 or v.shape[-1] != 128 or state.dtype != mx.float32:
        sc = gdn_commit_prefix_ref(state, prev_k, prev_v, prev_g, prev_beta, prev_counts)
        return gdn_verify_scan_ref(q, k, v, g, beta, sc), sc
    B, W, Hk, _ = q.shape
    Hv = v.shape[2]
    PW = prev_k.shape[1]
    params = mx.array([B, W, Hk, Hv, PW], dtype=mx.int32)
    cnt_arr = prev_counts.astype(mx.int32) if isinstance(prev_counts, mx.array) else mx.array(prev_counts, dtype=mx.int32)
    n_sg = B * Hv * 128
    n_tg = (n_sg + 3) // 4
    kfn = _k("nuemac_gdn_commit_and_verify", _COMMIT_AND_VERIFY,
             ["state", "prev_k", "prev_v", "prev_g", "prev_beta", "prev_counts",
              "q", "k", "v", "g", "beta", "params"], ["out", "state_out"])
    out, state_out = kfn(
        inputs=[mx.contiguous(state), mx.contiguous(prev_k.astype(v.dtype)), mx.contiguous(prev_v),
                mx.contiguous(prev_g.astype(mx.float32)), mx.contiguous(prev_beta.astype(mx.float32)),
                mx.contiguous(cnt_arr), mx.contiguous(q.astype(v.dtype)), mx.contiguous(k.astype(v.dtype)),
                mx.contiguous(v), mx.contiguous(g.astype(mx.float32)), mx.contiguous(beta.astype(mx.float32)),
                params],
        template=[("T", v.dtype)],
        output_shapes=[(B, W, Hv, 128), (B, Hv, 128, 128)],
        output_dtypes=[v.dtype, mx.float32],
        grid=(n_tg * 128, 1, 1),
        threadgroup=(128, 1, 1),
    )
    return out, state_out


def gdn_commit_prefix(state, k, v, g, beta, counts):
    """Fused per-lane GDN state commit for `counts[b]` (0..W) accepted tokens per lane.

    Returns updated state [B, Hv, 128, 128] float32.
    """
    if not USE_KERNEL or k.shape[-1] != 128 or v.shape[-1] != 128 or state.dtype != mx.float32:
        return gdn_commit_prefix_ref(state, k, v, g, beta, counts)
    B, W, Hk, _ = k.shape
    Hv = v.shape[2]
    params = mx.array([B, W, Hk, Hv], dtype=mx.int32)
    cnt_arr = counts.astype(mx.int32) if isinstance(counts, mx.array) else mx.array(counts, dtype=mx.int32)
    n_sg = B * Hv * 128
    n_tg = (n_sg + 3) // 4
    kfn = _k("nuemac_gdn_commit_prefix", _COMMIT_PREFIX,
             ["state", "k", "v", "g", "beta", "counts", "params"], ["state_out"])
    out, = kfn(
        inputs=[mx.contiguous(state), mx.contiguous(k.astype(v.dtype)), mx.contiguous(v),
                mx.contiguous(g.astype(mx.float32)), mx.contiguous(beta.astype(mx.float32)),
                mx.contiguous(cnt_arr), params],
        template=[("T", v.dtype)],
        output_shapes=[(B, Hv, 128, 128)],
        output_dtypes=[mx.float32],
        grid=(n_tg * 128, 1, 1),
        threadgroup=(128, 1, 1),
    )
    return out
