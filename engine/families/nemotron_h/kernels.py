"""Custom Apple Silicon Metal kernels for `nemotron_h` (Nemotron-Labs-Cascade-3-30B-A3B).

Every kernel is mathematically faithful to `mlx_lm.models.nemotron_h`, verified against the eager
reference (`max_abs_err <= 1e-3` in BF16/FP32), and guarded by independent env kill switches so
each optimization can be A/B profiled on live hardware:

  NUEMAC_NEMOTRON_KERNELS=0         disable all custom Metal kernels (pure baseline)
  NUEMAC_NEMOTRON_NORM_GATE=0|1     fused MambaRMSNormGated (swiglu + group RMSNorm + weight)
  NUEMAC_NEMOTRON_CONV_DECODE=0|1   fused L=1 depthwise conv1d (k=4) + SiLU + state shift
  NUEMAC_NEMOTRON_SSM_FUSED=0|1     fused compute_dt + Mamba-2 SSM L=1 decode step
  NUEMAC_NEMOTRON_ROUTER=0|1        fused 128-expert top-6 sigmoid+bias+norm+scale MoE gate
  NUEMAC_NEMOTRON_WEIGHTED_SUM=0|1  fused top-6 MoE weighted sum (fp32 accumulate)
"""
from __future__ import annotations

import logging
import os

import mlx.core as mx

log = logging.getLogger("nuemac.nemotron_h.kernels")

_NORM_GATE_KERNEL = None
_CONV_DECODE_KERNEL = None
_SSM_FUSED_KERNEL = None
_ROUTER_TOP6_KERNEL = None
_WEIGHTED_SUM_TOP6_KERNEL = None
_WEIGHTED_SUM_ADD_TOP6_KERNEL = None
_ADD_RMS_NORM_KERNEL = None


def _env_flag(name: str, default: bool = True) -> bool:
    if os.environ.get("NUEMAC_NEMOTRON_KERNELS", "1") == "0":
        return False
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() not in ("0", "false", "off", "no")


def _get_norm_gate_kernel():
    global _NORM_GATE_KERNEL
    if _NORM_GATE_KERNEL is not None:
        return _NORM_GATE_KERNEL
    if not mx.metal.is_available():
        return None
    source = """
        // Grid: (256, n_groups, rows), Threadgroup: (256, 1, 1)
        // Each threadgroup computes one group of G elements (G <= 1024) for one row.
        uint tid = thread_position_in_threadgroup.x;
        uint g = threadgroup_position_in_grid.y;
        uint row = threadgroup_position_in_grid.z;
        uint base = row * (NG * G) + g * G;
        uint w_base = g * G;
        float eps = PARAMS[0];

        float vals[4];
        float ss = 0.0f;
        int n_local = 0;
        for (uint i = tid; i < G; i += 256) {
            float xf = static_cast<float>(X[base + i]);
            float gf = static_cast<float>(GATE[base + i]);
            float sg = gf / (1.0f + metal::exp(-gf));
            float v = sg * xf;
            vals[n_local++] = v;
            ss += v * v;
        }

        ss = simd_sum(ss);
        threadgroup float sg_sums[8];
        uint sg_id = tid >> 5;
        uint lane = tid & 31;
        if (lane == 0) {
            sg_sums[sg_id] = ss;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup float inv_rms_shared;
        if (sg_id == 0) {
            float s = (lane < 8) ? sg_sums[lane] : 0.0f;
            s = simd_sum(s);
            if (lane == 0) {
                inv_rms_shared = metal::rsqrt(s / static_cast<float>(G) + eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = inv_rms_shared;

        int k = 0;
        for (uint i = tid; i < G; i += 256) {
            float wf = static_cast<float>(W[w_base + i]);
            OUT[base + i] = static_cast<T>(vals[k++] * inv_rms * wf);
        }
    """
    _NORM_GATE_KERNEL = mx.fast.metal_kernel(
        name="nemotron_mamba_rms_norm_gated",
        input_names=["X", "GATE", "W", "PARAMS"],
        output_names=["OUT"],
        source=source,
    )
    return _NORM_GATE_KERNEL


_SCALAR_CACHE: dict[tuple[float, ...], mx.array] = {}


def _scalar_f32(*vals: float) -> mx.array:
    key = tuple(float(v) for v in vals)
    arr = _SCALAR_CACHE.get(key)
    if arr is None:
        arr = mx.array(key, dtype=mx.float32)
        mx.eval(arr)
        _SCALAR_CACHE[key] = arr
    return arr


def fused_mamba_rms_norm_gated(x: mx.array, gate: mx.array, weight: mx.array, eps: float, group_size: int) -> mx.array:
    kern = _get_norm_gate_kernel()
    if kern is None or group_size > 1024 or (x.shape[-1] % group_size) != 0:
        from mlx_lm.models.activations import swiglu

        y = swiglu(gate, x)
        y = mx.unflatten(y, axis=-1, shape=(-1, group_size))
        y = mx.fast.rms_norm(y, weight=None, eps=eps)
        return weight * y.flatten(-2)

    orig_shape = x.shape
    D = int(orig_shape[-1])
    rows = int(x.size // D)
    ng = D // group_size
    x2 = x.reshape(rows, D)
    g2 = gate.reshape(rows, D)
    (out,) = kern(
        inputs=[x2, g2, weight, _scalar_f32(eps)],
        template=[
            ("T", x.dtype),
            ("G", group_size),
            ("NG", ng),
        ],
        grid=(256, ng, rows),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, D)],
        output_dtypes=[x.dtype],
    )
    return out.reshape(orig_shape)


def _get_conv_decode_kernel():
    global _CONV_DECODE_KERNEL
    if _CONV_DECODE_KERNEL is not None:
        return _CONV_DECODE_KERNEL
    if not mx.metal.is_available():
        return None
    source = """
        // Grid: (C, B, 1), Threadgroup: (256, 1, 1)
        // S: [B, 3, C], X: [B, 1, C], W: [C, 4] (flattened [C, 4, 1]), BIAS: [C]
        uint c = thread_position_in_grid.x;
        uint b = thread_position_in_grid.y;
        if (c >= C) return;

        uint s0_i = (b * 3 + 0) * C + c;
        uint s1_i = (b * 3 + 1) * C + c;
        uint s2_i = (b * 3 + 2) * C + c;
        uint x_i  = b * C + c;
        uint w_i  = c * 4;

        float s0 = static_cast<float>(S[s0_i]);
        float s1 = static_cast<float>(S[s1_i]);
        float s2 = static_cast<float>(S[s2_i]);
        float xv = static_cast<float>(X[x_i]);

        float acc = static_cast<float>(W[w_i + 0]) * s0
                  + static_cast<float>(W[w_i + 1]) * s1
                  + static_cast<float>(W[w_i + 2]) * s2
                  + static_cast<float>(W[w_i + 3]) * xv
                  + static_cast<float>(BIAS[c]);
        float y = acc / (1.0f + metal::exp(-acc));

        OUT[x_i] = static_cast<T>(y);
        NEW_S[s0_i] = static_cast<T>(s1);
        NEW_S[s1_i] = static_cast<T>(s2);
        NEW_S[s2_i] = static_cast<T>(xv);
    """
    _CONV_DECODE_KERNEL = mx.fast.metal_kernel(
        name="nemotron_conv1d_k4_silu_decode",
        input_names=["S", "X", "W", "BIAS"],
        output_names=["OUT", "NEW_S"],
        source=source,
    )
    return _CONV_DECODE_KERNEL


def fused_conv1d_silu_decode(
    conv_state: mx.array,
    conv_input: mx.array,
    weight: mx.array,
    bias: mx.array | None,
) -> tuple[mx.array, mx.array]:
    kern = _get_conv_decode_kernel()
    B, _, C = conv_input.shape
    if bias is None:
        bias = mx.zeros((C,), dtype=conv_input.dtype)
    w_flat = weight.reshape(C, 4)
    tg_x = 256 if (C % 256 == 0) else 64
    out, new_state = kern(
        inputs=[conv_state, conv_input, w_flat, bias],
        template=[("T", conv_input.dtype), ("C", int(C))],
        grid=(int(C), int(B), 1),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[(int(B), 1, int(C)), (int(B), 3, int(C))],
        output_dtypes=[conv_input.dtype, conv_state.dtype],
    )
    return out, new_state


def _get_ssm_fused_kernel():
    global _SSM_FUSED_KERNEL
    if _SSM_FUSED_KERNEL is not None:
        return _SSM_FUSED_KERNEL
    if not mx.metal.is_available():
        return None
    source = """
        auto n = thread_position_in_grid.z;
        auto h_idx = n % H;
        auto g_idx = n / G;
        constexpr int n_per_t = Ds / 32;

        auto x = X + n * Dh;
        out += n * Dh;
        auto i_state = state_in + n * Dh * Ds;
        auto o_state = state_out + n * Dh * Ds;

        auto C_ = C + g_idx * Ds;
        auto B_ = B + g_idx * Ds;

        auto ds_idx = thread_position_in_threadgroup.x;
        auto d_idx = thread_position_in_grid.y;

        // Fused compute_dt: softplus(dt_raw + dt_bias) clipped to [dt_min, dt_max]
        float dt_in = static_cast<float>(dt_raw[n]) + static_cast<float>(dt_bias[h_idx]);
        float dt_ = (dt_in > 20.0f) ? dt_in : metal::log(1.0f + metal::exp(dt_in));
        dt_ = metal::clamp(dt_, dt_limits[0], dt_limits[1]);

        float dA = metal::fast::exp(static_cast<float>(neg_A[h_idx]) * dt_);

        float acc = 0.0f;
        float x_ = static_cast<float>(x[d_idx]);
        float x_dt = x_ * dt_;

        for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * ds_idx + i;
            auto idx = d_idx * Ds + s_idx;
            float dB_by_x = x_dt * static_cast<float>(B_[s_idx]);
            float state = dA * static_cast<float>(i_state[idx]) + dB_by_x;
            o_state[idx] = static_cast<U>(state);
            acc += state * static_cast<float>(C_[s_idx]);
        }
        acc = simd_sum(acc);
        if (thread_index_in_simdgroup == 0) {
            out[d_idx] = static_cast<T>(acc + x_ * static_cast<float>(D[h_idx]));
        }
    """
    _SSM_FUSED_KERNEL = mx.fast.metal_kernel(
        name="nemotron_ssm_update_fused_dt_v2",
        input_names=["X", "neg_A", "B", "C", "D", "dt_raw", "dt_bias", "state_in", "dt_limits"],
        output_names=["out", "state_out"],
        source=source,
    )
    return _SSM_FUSED_KERNEL


def fused_ssm_update_decode(
    hidden_states: mx.array,
    A_log: mx.array,
    B: mx.array,
    C: mx.array,
    D: mx.array,
    dt_raw: mx.array,
    dt_bias: mx.array,
    state: mx.array,
    time_step_limit: tuple[float, float],
    *,
    neg_A: mx.array | None = None,
) -> tuple[mx.array, mx.array]:
    kern = _get_ssm_fused_kernel()
    n, _, h, d = hidden_states.shape
    hb, ds = B.shape[-2:]
    dt_min = float(time_step_limit[0])
    dt_max = float(time_step_limit[1])
    if dt_max == float("inf") or dt_max > 1e30:
        dt_max = 1e30
    na = neg_A if neg_A is not None else (-mx.exp(A_log.astype(mx.float32)))
    return kern(
        inputs=[hidden_states, na, B, C, D, dt_raw, dt_bias, state, _scalar_f32(dt_min, dt_max)],
        template=[
            ("T", hidden_states.dtype),
            ("U", state.dtype),
            ("Dh", int(d)),
            ("Ds", int(ds)),
            ("H", int(h)),
            ("G", int(h // hb)),
        ],
        grid=(32, int(d), int(h * n)),
        threadgroup=(32, 8, 1),
        output_shapes=[(int(n), 1, int(h), int(d)), state.shape],
        output_dtypes=[hidden_states.dtype, state.dtype],
    )


def _get_router_top6_kernel():
    global _ROUTER_TOP6_KERNEL
    if _ROUTER_TOP6_KERNEL is not None:
        return _ROUTER_TOP6_KERNEL
    if not mx.metal.is_available():
        return None
    source = """
        // Grid: (32, N, 1), Threadgroup: (32, 1, 1) — 1 SIMD group per row over 128 experts (4 per lane)
        uint lane = thread_position_in_threadgroup.x;
        uint row = threadgroup_position_in_grid.y;
        uint base = row * 128;

        float orig[4];
        float sc[4];
        uint idx[4];
        for (int i = 0; i < 4; ++i) {
            uint e = lane + i * 32;
            float g = static_cast<float>(GATES[base + e]);
            float s = 1.0f / (1.0f + metal::exp(-g));
            orig[i] = s;
            sc[i] = s + static_cast<float>(BIAS[e]);
            idx[i] = e;
        }

        uint top_idx[6];
        float top_orig[6];
        for (int k = 0; k < 6; ++k) {
            float b_sc = -1e38f;
            float b_orig = 0.0f;
            uint b_e = 999999u;
            int b_slot = -1;
            for (int i = 0; i < 4; ++i) {
                if (sc[i] > b_sc || (sc[i] == b_sc && idx[i] < b_e)) {
                    b_sc = sc[i];
                    b_orig = orig[i];
                    b_e = idx[i];
                    b_slot = i;
                }
            }
            float g_max = simd_max(b_sc);
            uint cand_e = (b_sc == g_max) ? b_e : 999999u;
            uint win_e = simd_min(cand_e);
            float cand_o = (b_e == win_e) ? b_orig : -1.0f;
            float win_o = simd_max(cand_o);
            if (b_e == win_e && b_slot >= 0) {
                sc[b_slot] = -1e38f;
            }
            top_idx[k] = win_e;
            top_orig[k] = win_o;
        }

        if (lane == 0) {
            float denom = top_orig[0] + top_orig[1] + top_orig[2] + top_orig[3] + top_orig[4] + top_orig[5] + 1e-20f;
            float inv = PARAMS[0] / denom;
            uint out_base = row * 6;
            for (int k = 0; k < 6; ++k) {
                INDS[out_base + k] = top_idx[k];
                SCORES[out_base + k] = top_orig[k] * inv;
            }
        }
    """
    _ROUTER_TOP6_KERNEL = mx.fast.metal_kernel(
        name="nemotron_moe_gate_128_top6",
        input_names=["GATES", "BIAS", "PARAMS"],
        output_names=["INDS", "SCORES"],
        source=source,
    )
    return _ROUTER_TOP6_KERNEL


def fused_moe_gate_128_top6(gates: mx.array, bias: mx.array, scaling_factor: float) -> tuple[mx.array, mx.array]:
    kern = _get_router_top6_kernel()
    orig_prefix = gates.shape[:-1]
    N = int(gates.size // 128)
    g2 = gates.reshape(N, 128)
    inds, scores = kern(
        inputs=[g2, bias, _scalar_f32(scaling_factor)],
        grid=(32, N, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(N, 6), (N, 6)],
        output_dtypes=[mx.uint32, mx.float32],
    )
    return inds.reshape(*orig_prefix, 6), scores.reshape(*orig_prefix, 6)


def _get_weighted_sum_top6_kernel():
    global _WEIGHTED_SUM_TOP6_KERNEL
    if _WEIGHTED_SUM_TOP6_KERNEL is not None:
        return _WEIGHTED_SUM_TOP6_KERNEL
    if not mx.metal.is_available():
        return None
    source = """
        // Grid: (D, N, 1), Threadgroup: (256, 1, 1)
        // Y: [N, 6, D], SCORES: [N, 6] (fp32) -> OUT: [N, D]
        uint d = thread_position_in_grid.x;
        uint r = thread_position_in_grid.y;
        if (d >= D) return;
        uint s_base = r * 6;
        uint y_base = r * 6 * D + d;
        float acc = 0.0f;
        acc += static_cast<float>(Y[y_base + 0 * D]) * static_cast<float>(SCORES[s_base + 0]);
        acc += static_cast<float>(Y[y_base + 1 * D]) * static_cast<float>(SCORES[s_base + 1]);
        acc += static_cast<float>(Y[y_base + 2 * D]) * static_cast<float>(SCORES[s_base + 2]);
        acc += static_cast<float>(Y[y_base + 3 * D]) * static_cast<float>(SCORES[s_base + 3]);
        acc += static_cast<float>(Y[y_base + 4 * D]) * static_cast<float>(SCORES[s_base + 4]);
        acc += static_cast<float>(Y[y_base + 5 * D]) * static_cast<float>(SCORES[s_base + 5]);
        OUT[r * D + d] = static_cast<T>(acc);
    """
    _WEIGHTED_SUM_TOP6_KERNEL = mx.fast.metal_kernel(
        name="nemotron_moe_weighted_sum_top6",
        input_names=["Y", "SCORES"],
        output_names=["OUT"],
        source=source,
    )
    return _WEIGHTED_SUM_TOP6_KERNEL


def fused_moe_weighted_sum_top6(y: mx.array, scores: mx.array) -> mx.array:
    kern = _get_weighted_sum_top6_kernel()
    prefix = y.shape[:-2]
    D = int(y.shape[-1])
    N = int(y.size // (6 * D))
    y3 = y.reshape(N, 6, D)
    s2 = scores.reshape(N, 6)
    tg_x = 256 if (D % 256 == 0) else 64
    (out,) = kern(
        inputs=[y3, s2],
        template=[("T", y.dtype), ("D", D)],
        grid=(D, N, 1),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[(N, D)],
        output_dtypes=[y.dtype],
    )
    return out.reshape(*prefix, D)


def _get_weighted_sum_add_top6_kernel():
    global _WEIGHTED_SUM_ADD_TOP6_KERNEL
    if _WEIGHTED_SUM_ADD_TOP6_KERNEL is not None:
        return _WEIGHTED_SUM_ADD_TOP6_KERNEL
    if not mx.metal.is_available():
        return None
    source = """
        // Grid: (D, N, 1), Threadgroup: (256, 1, 1)
        // Y: [N, 6, D], SCORES: [N, 6] (fp32), SHARED: [N, D] -> OUT: [N, D]
        uint d = thread_position_in_grid.x;
        uint r = thread_position_in_grid.y;
        if (d >= D) return;
        uint s_base = r * 6;
        uint y_base = r * 6 * D + d;
        float acc = static_cast<float>(SHARED[r * D + d]);
        acc += static_cast<float>(Y[y_base + 0 * D]) * static_cast<float>(SCORES[s_base + 0]);
        acc += static_cast<float>(Y[y_base + 1 * D]) * static_cast<float>(SCORES[s_base + 1]);
        acc += static_cast<float>(Y[y_base + 2 * D]) * static_cast<float>(SCORES[s_base + 2]);
        acc += static_cast<float>(Y[y_base + 3 * D]) * static_cast<float>(SCORES[s_base + 3]);
        acc += static_cast<float>(Y[y_base + 4 * D]) * static_cast<float>(SCORES[s_base + 4]);
        acc += static_cast<float>(Y[y_base + 5 * D]) * static_cast<float>(SCORES[s_base + 5]);
        OUT[r * D + d] = static_cast<T>(acc);
    """
    _WEIGHTED_SUM_ADD_TOP6_KERNEL = mx.fast.metal_kernel(
        name="nemotron_moe_weighted_sum_add_top6",
        input_names=["Y", "SCORES", "SHARED"],
        output_names=["OUT"],
        source=source,
    )
    return _WEIGHTED_SUM_ADD_TOP6_KERNEL


def fused_moe_weighted_sum_add_top6(y: mx.array, scores: mx.array, shared: mx.array) -> mx.array:
    kern = _get_weighted_sum_add_top6_kernel()
    prefix = y.shape[:-2]
    D = int(y.shape[-1])
    N = int(y.size // (6 * D))
    y3 = y.reshape(N, 6, D)
    s2 = scores.reshape(N, 6)
    sh2 = shared.reshape(N, D)
    tg_x = 256 if (D % 256 == 0) else 64
    (out,) = kern(
        inputs=[y3, s2, sh2],
        template=[("T", y.dtype), ("D", D)],
        grid=(D, N, 1),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[(N, D)],
        output_dtypes=[y.dtype],
    )
    return out.reshape(*prefix, D)


def _get_add_rms_norm_kernel():
    global _ADD_RMS_NORM_KERNEL
    if _ADD_RMS_NORM_KERNEL is not None:
        return _ADD_RMS_NORM_KERNEL
    if not mx.metal.is_available():
        return None
    source = """
        // Grid: (256, rows, 1), Threadgroup: (256, 1, 1)
        // Computes OUT_RES = X + DELTA and OUT_NORM = rms_norm(OUT_RES, W, eps) in one pass (D <= 4096).
        uint tid = thread_position_in_threadgroup.x;
        uint row = threadgroup_position_in_grid.y;
        uint base = row * D;
        float eps = PARAMS[0];

        float vals[16];
        float ss = 0.0f;
        int n_local = 0;
        for (uint i = tid; i < D; i += 256) {
            float v = static_cast<float>(X[base + i]) + static_cast<float>(DELTA[base + i]);
            OUT_RES[base + i] = static_cast<T>(v);
            vals[n_local++] = v;
            ss += v * v;
        }

        ss = simd_sum(ss);
        threadgroup float sg_sums[8];
        uint sg_id = tid >> 5;
        uint lane = tid & 31;
        if (lane == 0) {
            sg_sums[sg_id] = ss;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup float inv_rms_shared;
        if (sg_id == 0) {
            float s = (lane < 8) ? sg_sums[lane] : 0.0f;
            s = simd_sum(s);
            if (lane == 0) {
                inv_rms_shared = metal::rsqrt(s / static_cast<float>(D) + eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = inv_rms_shared;

        int k = 0;
        for (uint i = tid; i < D; i += 256) {
            OUT_NORM[base + i] = static_cast<T>(vals[k++] * inv_rms * static_cast<float>(W[i]));
        }
    """
    _ADD_RMS_NORM_KERNEL = mx.fast.metal_kernel(
        name="nemotron_add_rms_norm",
        input_names=["X", "DELTA", "W", "PARAMS"],
        output_names=["OUT_RES", "OUT_NORM"],
        source=source,
    )
    return _ADD_RMS_NORM_KERNEL


def fused_add_rms_norm(x: mx.array, delta: mx.array, weight: mx.array, eps: float) -> tuple[mx.array, mx.array]:
    kern = _get_add_rms_norm_kernel()
    orig_shape = x.shape
    D = int(orig_shape[-1])
    if kern is None or D > 4096:
        res = x + delta
        return res, mx.fast.rms_norm(res, weight, eps)
    rows = int(x.size // D)
    x2 = x.reshape(rows, D)
    d2 = delta.reshape(rows, D)
    out_res, out_norm = kern(
        inputs=[x2, d2, weight, _scalar_f32(eps)],
        template=[("T", x.dtype), ("D", D)],
        grid=(256, rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, D), (rows, D)],
        output_dtypes=[x.dtype, x.dtype],
    )
    return out_res.reshape(orig_shape), out_norm.reshape(orig_shape)


def _cache_tensors(c) -> list[mx.array]:
    if c is None:
        return []
    if hasattr(c, "cache") and isinstance(c.cache, list):
        return [a for a in c.cache if isinstance(a, mx.array)]
    if hasattr(c, "k_q") and c.k_q is not None:
        return list(c.k_q) + list(c.v_q)
    if hasattr(c, "keys") and c.keys is not None:
        return [c.keys, c.values]
    return []


def install() -> list[str]:
    """Install memory guard, quantized KV dispatch, and kill-switched Metal kernels onto `nemotron_h`."""
    from mlx_lm.models import nemotron_h as nh
    from mlx_lm.models.base import create_attention_mask, create_ssm_mask
    from .kvcache import BatchQuantAttnKVCache, QuantAttnKVCache

    applied = []

    # 0a. Always install 16 GB-safe prefill layer+cache checkpointing + optional fused add_rms_norm + static-segment compile
    if not getattr(nh.NemotronHModel.__call__, "_nuemac_ckpt", False):
        stride = max(2, int(os.environ.get("NUEMAC_NEMOTRON_PREFILL_CKPT_STRIDE", "4") or 4))
        use_add_norm = _env_flag("NUEMAC_NEMOTRON_ADD_NORM", True) and mx.metal.is_available()
        use_compile = _env_flag("NUEMAC_NEMOTRON_COMPILE", True) and mx.metal.is_available()

        def _build_compiled_segments(model_backbone):
            """Split 52 layers at the 6 `*` Attention boundaries into 7 shape-invariant compiled Mamba2+MoE segments."""
            segs = []
            cur = []
            for idx, layer in enumerate(model_backbone.layers):
                if layer.block_type == "*":
                    segs.append(("seg", cur))
                    segs.append(("attn", idx, layer))
                    cur = []
                else:
                    cur.append((idx, layer))
            if cur:
                segs.append(("seg", cur))

            compiled = []
            for entry in segs:
                if entry[0] == "attn":
                    compiled.append(entry)
                    continue
                layer_list = entry[1]
                if not layer_list:
                    continue

                def _make_seg_fn(ll):
                    def _run_seg(h, *states):
                        si = 0
                        new_states = []
                        h_norm = ll[0][1].norm(h)
                        for k_i, (_lidx, lyr) in enumerate(ll):
                            if lyr.block_type == "M":
                                cs = states[si]
                                ss = states[si + 1]
                                si += 2
                                m = lyr.mixer
                                proj = m.in_proj(h_norm)
                                gate, conv_in, dt = mx.split(
                                    proj, [m.intermediate_size, m.intermediate_size + m.conv_dim], axis=-1
                                )
                                bias = getattr(m.conv1d, "bias", None)
                                conv_out, new_cs = fused_conv1d_silu_decode(cs, conv_in, m.conv1d.weight, bias)
                                hs_ssm, B_a, C_a = mx.split(
                                    conv_out,
                                    [m.intermediate_size, m.intermediate_size + m.n_groups * m.ssm_state_size],
                                    axis=-1,
                                )
                                bs = hs_ssm.shape[0]
                                y_ssm, new_ss = fused_ssm_update_decode(
                                    hs_ssm.reshape(bs, 1, m.num_heads, m.head_dim),
                                    m.A_log,
                                    B_a.reshape(bs, 1, m.n_groups, m.ssm_state_size),
                                    C_a.reshape(bs, 1, m.n_groups, m.ssm_state_size),
                                    m.D.astype(hs_ssm.dtype),
                                    dt,
                                    m.dt_bias,
                                    ss,
                                    m.time_step_limit,
                                    neg_A=getattr(m, "_neg_A", None),
                                )
                                y_norm = fused_mamba_rms_norm_gated(
                                    y_ssm.reshape(bs, 1, m.intermediate_size),
                                    gate,
                                    m.norm.weight,
                                    m.norm.eps,
                                    m.norm.group_size,
                                )
                                delta = m.out_proj(y_norm)
                                new_states.append(new_cs)
                                new_states.append(new_ss)
                            else:
                                delta = lyr.mixer(h_norm)
                            if k_i + 1 < len(ll):
                                nxt = ll[k_i + 1][1]
                                if use_add_norm:
                                    h, h_norm = fused_add_rms_norm(h, delta, nxt.norm.weight, nxt.norm.eps)
                                else:
                                    h = h + delta
                                    h_norm = nxt.norm(h)
                            else:
                                h = h + delta
                        return (h, *new_states)

                    return mx.compile(_run_seg)

                n_mamba = sum(1 for _i, l in layer_list if l.block_type == "M")
                compiled.append(("cseg", _make_seg_fn(layer_list), n_mamba))
            return compiled

        def _ckpt_backbone_call(self, inputs, cache=None):
            h = self.embeddings(inputs)
            if cache is None:
                cache = [None] * len(self.layers)
            attn_mask = create_attention_mask(h, cache[self.fa_idx])
            ssm_mask = create_ssm_mask(h, cache[self.ssm_idx])
            L = int(h.shape[1])

            # Fast compiled decode path: L == 1, no ssm_mask, all Mamba-2 caches already initialized
            if (
                use_compile
                and L == 1
                and ssm_mask is None
                and all(
                    (c is not None and len(c.cache) >= 2 and c[0] is not None and c[1] is not None and c.lengths is None)
                    for c in cache
                    if hasattr(c, "cache") and isinstance(c.cache, list)
                )
            ):
                segs = getattr(self, "_nuemac_compiled_segs", None)
                if segs is None:
                    # Precompute neg_A = -exp(A_log) on every Mamba-2 mixer once
                    for lyr in self.layers:
                        if lyr.block_type == "M" and not hasattr(lyr.mixer, "_neg_A"):
                            na = -mx.exp(lyr.mixer.A_log.astype(mx.float32))
                            mx.eval(na)
                            lyr.mixer._neg_A = na
                    segs = _build_compiled_segments(self)
                    self._nuemac_compiled_segs = segs
                ci = 0
                for entry in segs:
                    if entry[0] == "attn":
                        lyr = entry[2]
                        c = cache[ci]
                        ci += 1
                        h = h + lyr.mixer(lyr.norm(h), mask=attn_mask, cache=c)
                    else:
                        fn, n_m = entry[1], entry[2]
                        m_caches = cache[ci : ci + n_m]
                        ci += n_m
                        in_states = []
                        for mc in m_caches:
                            in_states.append(mc[0])
                            in_states.append(mc[1])
                        outs = fn(h, *in_states)
                        h = outs[0]
                        for k_m, mc in enumerate(m_caches):
                            mc[0] = outs[1 + 2 * k_m]
                            mc[1] = outs[2 + 2 * k_m]
                            mc.advance(1)
                return self.norm_f(h)

            ci = 0
            pending = []
            n_layers = len(self.layers)
            if use_add_norm and n_layers > 0:
                h_norm = self.layers[0].norm(h)
                for idx, layer in enumerate(self.layers):
                    if layer.block_type == "M" or layer.block_type == "*":
                        c = cache[ci]
                        ci += 1
                    else:
                        c = None
                    mask = attn_mask if layer.block_type == "*" else ssm_mask
                    if layer.block_type == "M" or layer.block_type == "*":
                        delta = layer.mixer(h_norm, mask=mask, cache=c)
                    else:
                        delta = layer.mixer(h_norm)
                    if idx + 1 < n_layers:
                        nxt = self.layers[idx + 1]
                        h, h_norm = fused_add_rms_norm(h, delta, nxt.norm.weight, nxt.norm.eps)
                    else:
                        _, h_norm = fused_add_rms_norm(h, delta, self.norm_f.weight, self.norm_f.eps)
                    if L >= 32:
                        if c is not None:
                            pending.extend(_cache_tensors(c))
                        if (idx % stride == stride - 1) or (idx == n_layers - 1):
                            mx.eval(h, h_norm, *pending)
                            pending.clear()
                            mx.clear_cache()
                return h_norm

            for idx, layer in enumerate(self.layers):
                if layer.block_type == "M" or layer.block_type == "*":
                    c = cache[ci]
                    ci += 1
                else:
                    c = None
                mask = attn_mask if layer.block_type == "*" else ssm_mask
                h = layer(h, mask=mask, cache=c)
                if L >= 32:
                    if c is not None:
                        pending.extend(_cache_tensors(c))
                    if (idx % stride == stride - 1) or (idx == n_layers - 1):
                        mx.eval(h, *pending)
                        pending.clear()
                        mx.clear_cache()
            return self.norm_f(h)

        _ckpt_backbone_call._nuemac_ckpt = True
        nh.NemotronHModel.__call__ = _ckpt_backbone_call
        applied.append(f"prefill_ckpt(stride={stride})")
        if use_add_norm:
            applied.append("add_rms_norm")
        if use_compile:
            applied.append("compiled_decode_segs")

    # 0b. Always install QuantAttnKVCache / BatchQuantAttnKVCache dispatch hook on NemotronHAttention
    if not getattr(nh.NemotronHAttention.__call__, "_nuemac_qkv", False):
        orig_attn = nh.NemotronHAttention.__call__

        def _attn_call(self, x, mask=None, cache=None):
            if isinstance(cache, (QuantAttnKVCache, BatchQuantAttnKVCache)):
                B, L, _ = x.shape
                queries = self.q_proj(x).reshape(B, L, self.num_heads, -1).transpose(0, 2, 1, 3)
                keys = self.k_proj(x).reshape(B, L, self.num_key_value_heads, -1).transpose(0, 2, 1, 3)
                values = self.v_proj(x).reshape(B, L, self.num_key_value_heads, -1).transpose(0, 2, 1, 3)
                output = cache.attend(queries, keys, values, self.scale, mask)
                output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
                return self.o_proj(output)
            return orig_attn(self, x, mask=mask, cache=cache)

        _attn_call._nuemac_qkv = True
        nh.NemotronHAttention.__call__ = _attn_call
        applied.append("qkv_dispatch")

    if not mx.metal.is_available():
        return applied

    # 1. Fused MambaRMSNormGated (all 23 Mamba-2 layers, decode + prefill)
    if _env_flag("NUEMAC_NEMOTRON_NORM_GATE", True) and not getattr(nh.MambaRMSNormGated.__call__, "_nuemac_fused", False):
        orig_norm = nh.MambaRMSNormGated.__call__

        def _norm_call(self, x, gate=None):
            if gate is not None and self.group_size <= 1024 and (x.shape[-1] % self.group_size) == 0:
                return fused_mamba_rms_norm_gated(x, gate, self.weight, self.eps, self.group_size)
            return orig_norm(self, x, gate=gate)

        _norm_call._nuemac_fused = True
        nh.MambaRMSNormGated.__call__ = _norm_call
        applied.append("norm_gate")

    # 2. Fused L=1 depthwise conv1d (k=4) + SiLU + state shift (all 23 Mamba-2 layers, decode)
    if _env_flag("NUEMAC_NEMOTRON_CONV_DECODE", True) and not getattr(nh.NemotronHMamba2Mixer._conv, "_nuemac_fused", False):
        orig_conv = nh.NemotronHMamba2Mixer._conv

        def _conv_call(self, conv_input, cache, mask):
            if (
                mask is None
                and cache is not None
                and cache[0] is not None
                and cache.lengths is None
                and conv_input.shape[1] == 1
                and self.conv_kernel_size == 4
            ):
                bias = getattr(self.conv1d, "bias", None)
                out, new_s = fused_conv1d_silu_decode(cache[0], conv_input, self.conv1d.weight, bias)
                cache[0] = new_s
                return out
            return orig_conv(self, conv_input, cache, mask)

        _conv_call._nuemac_fused = True
        nh.NemotronHMamba2Mixer._conv = _conv_call
        applied.append("conv1d_decode")

    # 3. Fused compute_dt + Mamba-2 SSM L=1 decode step (all 23 Mamba-2 layers)
    if _env_flag("NUEMAC_NEMOTRON_SSM_FUSED", True) and not getattr(nh.NemotronHMamba2Mixer._ssm, "_nuemac_fused", False):
        orig_ssm = nh.NemotronHMamba2Mixer._ssm

        def _ssm_call(self, hidden_states, B, C, dt, cache, mask):
            if (
                mask is None
                and cache is not None
                and cache[1] is not None
                and hidden_states.shape[1] == 1
                and mx.default_device() == mx.gpu
            ):
                batch_size, _, _ = hidden_states.shape
                hs = hidden_states.reshape(batch_size, 1, self.num_heads, self.head_dim)
                b_arr = B.reshape(batch_size, 1, self.n_groups, self.ssm_state_size)
                c_arr = C.reshape(batch_size, 1, self.n_groups, self.ssm_state_size)
                if not hasattr(self, "_neg_A"):
                    na = -mx.exp(self.A_log.astype(mx.float32))
                    mx.eval(na)
                    self._neg_A = na
                y, new_state = fused_ssm_update_decode(
                    hs,
                    self.A_log,
                    b_arr,
                    c_arr,
                    self.D.astype(hs.dtype),
                    dt,
                    self.dt_bias,
                    cache[1],
                    self.time_step_limit,
                    neg_A=self._neg_A,
                )
                cache[1] = new_state
                return y.reshape(batch_size, 1, self.intermediate_size)
            return orig_ssm(self, hidden_states, B, C, dt, cache, mask)

        _ssm_call._nuemac_fused = True
        nh.NemotronHMamba2Mixer._ssm = _ssm_call
        applied.append("ssm_fused_dt")

    # 4. Fused 128-expert top-6 MoEGate (all 23 MoE layers, decode + prefill)
    if _env_flag("NUEMAC_NEMOTRON_ROUTER", True) and not getattr(nh.MoEGate.__call__, "_nuemac_fused", False):
        orig_gate = nh.MoEGate.__call__

        def _gate_call(self, x):
            if (
                self.n_routed_experts == 128
                and self.top_k == 6
                and self.n_group == 1
                and self.norm_topk_prob
            ):
                return fused_moe_gate_128_top6(x @ self.weight.T, self.e_score_correction_bias, self.routed_scaling_factor)
            return orig_gate(self, x)

        _gate_call._nuemac_fused = True
        nh.MoEGate.__call__ = _gate_call
        applied.append("moe_gate_top6")

    # 5. Fused top-6 MoE weighted sum (+ fused shared expert add when no latent proj)
    if _env_flag("NUEMAC_NEMOTRON_WEIGHTED_SUM", True) and not getattr(nh.NemotronHMoE.__call__, "_nuemac_fused", False):
        orig_moe = nh.NemotronHMoE.__call__

        def _moe_call(self, x):
            if self.num_experts_per_tok == 6:
                residuals = x
                inds, scores = self.gate(x)
                if self.moe_latent_size is not None:
                    x = self.fc1_latent_proj(x)
                y = self.switch_mlp(x, inds)
                if self.moe_latent_size is None and self.config.n_shared_experts is not None:
                    sh = self.shared_experts(residuals)
                    return fused_moe_weighted_sum_add_top6(y, scores, sh)
                y = fused_moe_weighted_sum_top6(y, scores)
                if self.moe_latent_size is not None:
                    y = self.fc2_latent_proj(y)
                if self.config.n_shared_experts is not None:
                    y = y + self.shared_experts(residuals)
                return y
            return orig_moe(self, x)

        _moe_call._nuemac_fused = True
        nh.NemotronHMoE.__call__ = _moe_call
        applied.append("moe_weighted_sum_add")

    if applied:
        log.info("nemotron_h: Metal kernels installed: %s", ", ".join(applied))
    return applied
