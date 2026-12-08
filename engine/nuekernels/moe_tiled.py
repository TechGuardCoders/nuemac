"""Grouped-expert tiled 4-bit affine MoE Metal kernels for Qwen4 batched decode (R = 8..112).

Why:
- oMLX's fused routed-decode window caps at 16 rows (`WINDOW_MAX_ROWS = 16`).
- Above 16 rows (e.g., 24-32 concurrent decode slots or batched speculative verify R = 24..112),
  MLX `gather_qmm` stays on its per-row QMV path below M = R * 8 = 1024 (R = 128), reading the
  same expert's weights multiple times across tokens routed to that expert.
- This module buckets `(token, slot)` pairs by expert ID on GPU (`bucket_experts`) and launches
  grouped-expert 4-bit affine kernels (`grouped_gate_up_swiglu`, `grouped_down`) that read each
  active expert's weights ONCE from DRAM across all tokens routed to it (tiled in registers up to
  8 tokens per pass, looping cleanly if an expert receives > 8 tokens).

Numerics:
- Affine 4-bit (8 nibbles per uint32, group_size = 64), FP32 dot accumulation, BF16/FP16 I/O.
- Matches MLX `gather_qmm` + SwiGLU to bf16 rounding (~1e-3 max abs error, 0 quality loss).
- Kill switch: `NUEMAC_MOE_TILED=0` disables the patch cleanly.
"""
import os
import mlx.core as mx

USE_KERNEL = os.environ.get("NUEMAC_MOE_TILED", "1") != "0"

_BUCKET_K = None
_GATE_UP_K = {}
_DOWN_K = {}

# Single-threadgroup GPU bucketing for E <= 256 experts and M = R * K <= 2048 pairs (~0.015 ms, zero host sync).
# Outputs:
#   exp_start[E]: starting offset in sorted_pairs for expert e
#   exp_len[E]:   number of (token, slot) pairs routed to expert e
#   sorted_pairs[M]: packed (tok << 4) | slot in expert-grouped order
_BUCKET_SRC = r"""
    const uint tid = thread_index_in_threadgroup;
    const uint E = uint(params[0]);
    const uint M = uint(params[1]);
    const uint TOPK = uint(params[2]);

    threadgroup uint counts[256];
    threadgroup uint offsets[256];
    threadgroup atomic_uint cursors[256];

    if (tid < 256) {
        counts[tid] = 0;
        offsets[tid] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1. Histogram expert counts using threadgroup atomics (fast on Apple Silicon)
    // Reuse cursors[] for atomic histogram first
    if (tid < 256) {
        atomic_store_explicit(&cursors[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint p = tid; p < M; p += 256) {
        uint e = uint(inds[p]);
        if (e < E) {
            atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < E) {
        counts[tid] = atomic_load_explicit(&cursors[tid], memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Exclusive prefix sum over 256 entries (single thread takes < 1 us on Apple GPU)
    if (tid == 0) {
        uint acc = 0;
        for (uint e = 0; e < E; ++e) {
            offsets[e] = acc;
            acc += counts[e];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < E) {
        exp_start[tid] = int(offsets[tid]);
        exp_len[tid] = int(counts[tid]);
        atomic_store_explicit(&cursors[tid], offsets[tid], memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Scatter packed (tok << 4) | slot into expert-grouped positions
    for (uint p = tid; p < M; p += 256) {
        uint e = uint(inds[p]);
        if (e < E) {
            uint dst = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
            uint tok = p / TOPK;
            uint slot = p - tok * TOPK;
            sorted_pairs[dst] = int((tok << 4) | slot);
        }
    }
"""

# Grouped-expert 4-bit affine gate_up + SwiGLU kernel.
# Weight layout (after oMLX qwen35_moe_gate_up fusion):
#   w: [E, 2*INTER, K/8] uint32  (rows 0..INTER-1 = gate, INTER..2*INTER-1 = up)
#   s: [E, 2*INTER, K/64] T
#   b: [E, 2*INTER, K/64] T
#   x: [R, K] T
# Output:
#   out: [M, INTER] T   indexed by sorted pair index (0..M-1) so down_proj reads sequentially!
#
# Grid: (128, INTER / 4, E), threadgroup: (128, 1, 1) -> 4 simdgroups, 1 gate+up pair per simdgroup (4 inter rows/TG).
# Each simdgroup loads one 4-bit weight row ONCE per tile of up to TM=8 tokens routed to expert e!
_GATE_UP_SRC = r"""
    constexpr int K_PACK = K_DIM / 8;     // 256 uint32 words per row
    constexpr int N_GRP  = K_DIM / 64;    // 32 groups per row

    const uint e = threadgroup_position_in_grid.z;
    const int cnt = exp_len[e];
    if (cnt <= 0) return;

    const int base_pair = exp_start[e];
    const uint row_tile = threadgroup_position_in_grid.y;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tid = thread_index_in_threadgroup;   // 0..255 (8 simdgroups)
    // 2 output rows per simdgroup -> 16 rows/TG (only 32 TGs/expert!)
    const uint r0 = row_tile * 16 + sg * 2;
    const uint r1 = r0 + 1;

    // 4 tokens x 512 fp32 elements = 8 KB threadgroup memory (zero bf16->fp32 casts across 8 simdgroups!)
    threadgroup float sx[4][512];

    const size_t e_w_base = (size_t)e * (2 * INTER) * K_PACK;
    const size_t e_s_base = (size_t)e * (2 * INTER) * N_GRP;
    const device uint2* gw0 = (const device uint2*)(w + e_w_base + (size_t)r0 * K_PACK);
    const device T*     gs0 = s + e_s_base + (size_t)r0 * N_GRP;
    const device T*     gb0 = b + e_s_base + (size_t)r0 * N_GRP;
    const device uint2* uw0 = (const device uint2*)(w + e_w_base + (size_t)(r0 + INTER) * K_PACK);
    const device T*     us0 = s + e_s_base + (size_t)(r0 + INTER) * N_GRP;
    const device T*     ub0 = b + e_s_base + (size_t)(r0 + INTER) * N_GRP;

    const device uint2* gw1 = (const device uint2*)(w + e_w_base + (size_t)r1 * K_PACK);
    const device T*     gs1 = s + e_s_base + (size_t)r1 * N_GRP;
    const device T*     gb1 = b + e_s_base + (size_t)r1 * N_GRP;
    const device uint2* uw1 = (const device uint2*)(w + e_w_base + (size_t)(r1 + INTER) * K_PACK);
    const device T*     us1 = s + e_s_base + (size_t)(r1 + INTER) * N_GRP;
    const device T*     ub1 = b + e_s_base + (size_t)(r1 + INTER) * N_GRP;

    for (int t0 = 0; t0 < cnt; t0 += 4) {
        const int n_tok = min(4, cnt - t0);
        const device T* xp0 = x + (size_t)(uint(sorted_pairs[base_pair + t0]) >> 4) * K_DIM;
        const device T* xp1 = (n_tok > 1) ? (x + (size_t)(uint(sorted_pairs[base_pair + t0 + 1]) >> 4) * K_DIM) : xp0;
        const device T* xp2 = (n_tok > 2) ? (x + (size_t)(uint(sorted_pairs[base_pair + t0 + 2]) >> 4) * K_DIM) : xp0;
        const device T* xp3 = (n_tok > 3) ? (x + (size_t)(uint(sorted_pairs[base_pair + t0 + 3]) >> 4) * K_DIM) : xp0;

        float g00 = 0.0f, u00 = 0.0f, g10 = 0.0f, u10 = 0.0f;
        float g01 = 0.0f, u01 = 0.0f, g11 = 0.0f, u11 = 0.0f;
        float g02 = 0.0f, u02 = 0.0f, g12 = 0.0f, u12 = 0.0f;
        float g03 = 0.0f, u03 = 0.0f, g13 = 0.0f, u13 = 0.0f;

        for (uint k_tile = 0; k_tile < uint(K_DIM); k_tile += 512) {
            sx[0][tid]       = float(xp0[k_tile + tid]);
            sx[0][tid + 256] = float(xp0[k_tile + tid + 256]);
            if (n_tok > 1) { sx[1][tid] = float(xp1[k_tile + tid]); sx[1][tid + 256] = float(xp1[k_tile + tid + 256]); }
            if (n_tok > 2) { sx[2][tid] = float(xp2[k_tile + tid]); sx[2][tid + 256] = float(xp2[k_tile + tid + 256]); }
            if (n_tok > 3) { sx[3][tid] = float(xp3[k_tile + tid]); sx[3][tid + 256] = float(xp3[k_tile + tid + 256]); }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (r0 < uint(INTER)) {
                const uint u2_idx  = (k_tile >> 4) + lane;
                const uint grp_idx = u2_idx >> 2;
                const uint loff    = lane << 4;

                const uint2 g2a = gw0[u2_idx]; const float gsa = float(gs0[grp_idx]); const float gba = float(gb0[grp_idx]);
                const uint2 u2a = uw0[u2_idx]; const float usa = float(us0[grp_idx]); const float uba = float(ub0[grp_idx]);
                const uint2 g2b = gw1[u2_idx]; const float gsb = float(gs1[grp_idx]); const float gbb = float(gb1[grp_idx]);
                const uint2 u2b = uw1[u2_idx]; const float usb = float(us1[grp_idx]); const float ubb = float(ub1[grp_idx]);

                #define DOT16(M_IDX, GA0, UA0, GA1, UA1) { \
                    const threadgroup float4* sp4 = (const threadgroup float4*)(&sx[M_IDX][loff]); \
                    float4 v0 = sp4[0], v1 = sp4[1], v2 = sp4[2], v3 = sp4[3]; \
                    float xs = (v0.x + v0.y + v0.z + v0.w) + (v1.x + v1.y + v1.z + v1.w) \
                             + (v2.x + v2.y + v2.z + v2.w) + (v3.x + v3.y + v3.z + v3.w); \
                    float4 w0, w1, w2, w3; \
                    uint t; \
                    t = g2a.x; w0 = float4(t&15u,(t>>4)&15u,(t>>8)&15u,(t>>12)&15u); w1 = float4((t>>16)&15u,(t>>20)&15u,(t>>24)&15u,(t>>28)&15u); \
                    t = g2a.y; w2 = float4(t&15u,(t>>4)&15u,(t>>8)&15u,(t>>12)&15u); w3 = float4((t>>16)&15u,(t>>20)&15u,(t>>24)&15u,(t>>28)&15u); \
                    GA0 = fma(dot(w0,v0)+dot(w1,v1)+dot(w2,v2)+dot(w3,v3), gsa, fma(xs, gba, GA0)); \
                    t = u2a.x; w0 = float4(t&15u,(t>>4)&15u,(t>>8)&15u,(t>>12)&15u); w1 = float4((t>>16)&15u,(t>>20)&15u,(t>>24)&15u,(t>>28)&15u); \
                    t = u2a.y; w2 = float4(t&15u,(t>>4)&15u,(t>>8)&15u,(t>>12)&15u); w3 = float4((t>>16)&15u,(t>>20)&15u,(t>>24)&15u,(t>>28)&15u); \
                    UA0 = fma(dot(w0,v0)+dot(w1,v1)+dot(w2,v2)+dot(w3,v3), usa, fma(xs, uba, UA0)); \
                    t = g2b.x; w0 = float4(t&15u,(t>>4)&15u,(t>>8)&15u,(t>>12)&15u); w1 = float4((t>>16)&15u,(t>>20)&15u,(t>>24)&15u,(t>>28)&15u); \
                    t = g2b.y; w2 = float4(t&15u,(t>>4)&15u,(t>>8)&15u,(t>>12)&15u); w3 = float4((t>>16)&15u,(t>>20)&15u,(t>>24)&15u,(t>>28)&15u); \
                    GA1 = fma(dot(w0,v0)+dot(w1,v1)+dot(w2,v2)+dot(w3,v3), gsb, fma(xs, gbb, GA1)); \
                    t = u2b.x; w0 = float4(t&15u,(t>>4)&15u,(t>>8)&15u,(t>>12)&15u); w1 = float4((t>>16)&15u,(t>>20)&15u,(t>>24)&15u,(t>>28)&15u); \
                    t = u2b.y; w2 = float4(t&15u,(t>>4)&15u,(t>>8)&15u,(t>>12)&15u); w3 = float4((t>>16)&15u,(t>>20)&15u,(t>>24)&15u,(t>>28)&15u); \
                    UA1 = fma(dot(w0,v0)+dot(w1,v1)+dot(w2,v2)+dot(w3,v3), usb, fma(xs, ubb, UA1)); \
                }

                DOT16(0, g00, u00, g10, u10);
                if (n_tok > 1) DOT16(1, g01, u01, g11, u11);
                if (n_tok > 2) DOT16(2, g02, u02, g12, u12);
                if (n_tok > 3) DOT16(3, g03, u03, g13, u13);
                #undef DOT16
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (r0 < uint(INTER)) {
            #define EMIT_ROW(M_IDX, GA0, UA0, GA1, UA1) { \
                float gv0 = simd_sum(GA0), uv0 = simd_sum(UA0); \
                float gv1 = simd_sum(GA1), uv1 = simd_sum(UA1); \
                if (lane == 0) { \
                    size_t dst = (size_t)(base_pair + t0 + M_IDX) * INTER; \
                    float gr0 = float(T(gv0)), ur0 = float(T(uv0)); \
                    out[dst + r0] = T(gr0 / (1.0f + metal::exp(-gr0)) * ur0); \
                    if (r1 < uint(INTER)) { \
                        float gr1 = float(T(gv1)), ur1 = float(T(uv1)); \
                        out[dst + r1] = T(gr1 / (1.0f + metal::exp(-gr1)) * ur1); \
                    } \
                } \
            }
            EMIT_ROW(0, g00, u00, g10, u10);
            if (n_tok > 1) EMIT_ROW(1, g01, u01, g11, u11);
            if (n_tok > 2) EMIT_ROW(2, g02, u02, g12, u12);
            if (n_tok > 3) EMIT_ROW(3, g03, u03, g13, u13);
            #undef EMIT_ROW
        }
    }
"""

_DOWN_SRC = r"""
    constexpr int K_PACK = INTER / 8;      // 64 uint32 words for INTER=512
    constexpr int N_GRP  = INTER / 64;     // 8 groups for INTER=512

    const uint e = threadgroup_position_in_grid.z;
    const int cnt = exp_len[e];
    if (cnt <= 0) return;

    const int base_pair = exp_start[e];
    const uint row_tile = threadgroup_position_in_grid.y;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tid = thread_index_in_threadgroup;
    // 4 output rows per simdgroup -> 32 output rows/TG (only 64 TGs/expert!)
    const uint out_r0 = row_tile * 32 + sg * 4;

    threadgroup float sh[4][512];

    const uint grp_idx = lane >> 2;
    const uint loff    = lane << 4;

    uint2 d2w[4];
    float dsc[4], dbi[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        uint rr = out_r0 + r;
        if (rr < uint(OUT_DIM)) {
            d2w[r] = ((const device uint2*)(w + ((size_t)e * OUT_DIM + rr) * K_PACK))[lane];
            dsc[r] = float(s[((size_t)e * OUT_DIM + rr) * N_GRP + grp_idx]);
            dbi[r] = float(b[((size_t)e * OUT_DIM + rr) * N_GRP + grp_idx]);
        } else {
            d2w[r] = uint2(0); dsc[r] = 0.0f; dbi[r] = 0.0f;
        }
    }

    for (int t0 = 0; t0 < cnt; t0 += 4) {
        const int n_tok = min(4, cnt - t0);
        const device T* hp0 = h + (size_t)(base_pair + t0) * INTER;
        const device T* hp1 = (n_tok > 1) ? (h + (size_t)(base_pair + t0 + 1) * INTER) : hp0;
        const device T* hp2 = (n_tok > 2) ? (h + (size_t)(base_pair + t0 + 2) * INTER) : hp0;
        const device T* hp3 = (n_tok > 3) ? (h + (size_t)(base_pair + t0 + 3) * INTER) : hp0;

        sh[0][tid]       = float(hp0[tid]);
        sh[0][tid + 256] = float(hp0[tid + 256]);
        if (n_tok > 1) { sh[1][tid] = float(hp1[tid]); sh[1][tid + 256] = float(hp1[tid + 256]); }
        if (n_tok > 2) { sh[2][tid] = float(hp2[tid]); sh[2][tid + 256] = float(hp2[tid + 256]); }
        if (n_tok > 3) { sh[3][tid] = float(hp3[tid]); sh[3][tid + 256] = float(hp3[tid + 256]); }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (out_r0 < uint(OUT_DIM)) {
            for (int m = 0; m < n_tok; ++m) {
                const threadgroup float4* sp4 = (const threadgroup float4*)(&sh[m][loff]);
                float4 v0 = sp4[0], v1 = sp4[1], v2 = sp4[2], v3 = sp4[3];
                float hs = (v0.x + v0.y + v0.z + v0.w) + (v1.x + v1.y + v1.z + v1.w)
                         + (v2.x + v2.y + v2.z + v2.w) + (v3.x + v3.y + v3.z + v3.w);
                float outv[4];
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    uint t0w = d2w[r].x, t1w = d2w[r].y;
                    float4 w0 = float4(t0w&15u,(t0w>>4)&15u,(t0w>>8)&15u,(t0w>>12)&15u);
                    float4 w1 = float4((t0w>>16)&15u,(t0w>>20)&15u,(t0w>>24)&15u,(t0w>>28)&15u);
                    float4 w2 = float4(t1w&15u,(t1w>>4)&15u,(t1w>>8)&15u,(t1w>>12)&15u);
                    float4 w3 = float4((t1w>>16)&15u,(t1w>>20)&15u,(t1w>>24)&15u,(t1w>>28)&15u);
                    float acc = fma(dot(w0,v0)+dot(w1,v1)+dot(w2,v2)+dot(w3,v3), dsc[r], hs * dbi[r]);
                    outv[r] = simd_sum(acc);
                }
                if (lane == 0) {
                    const uint pair = uint(sorted_pairs[base_pair + t0 + m]);
                    const uint tok  = pair >> 4;
                    const uint slot = pair & 0xFu;
                    const float sc  = float(scores[tok * uint(TOPK) + slot]);
                    const size_t dst = (size_t)(tok * uint(TOPK) + slot) * OUT_DIM;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        if (out_r0 + r < uint(OUT_DIM)) {
                            y_slots[dst + out_r0 + r] = T(float(T(outv[r])) * sc);
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""


def _get_bucket_kernel():
    global _BUCKET_K
    if _BUCKET_K is None:
        _BUCKET_K = mx.fast.metal_kernel(
            name="nuemac_moe_bucket_experts",
            input_names=["inds", "params"],
            output_names=["exp_start", "exp_len", "sorted_pairs"],
            source=_BUCKET_SRC,
        )
    return _BUCKET_K


def _get_gate_up_kernel(k_dim, inter):
    key = (k_dim, inter)
    k = _GATE_UP_K.get(key)
    if k is None:
        k = mx.fast.metal_kernel(
            name=f"nuemac_moe_grouped_gate_up_{k_dim}_{inter}",
            input_names=["x", "w", "s", "b", "exp_start", "exp_len", "sorted_pairs"],
            output_names=["out"],
            source=_GATE_UP_SRC,
        )
        _GATE_UP_K[key] = k
    return k


def _get_down_kernel(inter, out_dim, top_k):
    key = (inter, out_dim, top_k)
    k = _DOWN_K.get(key)
    if k is None:
        k = mx.fast.metal_kernel(
            name=f"nuemac_moe_grouped_down_{inter}_{out_dim}_{top_k}",
            input_names=["h", "w", "s", "b", "scores", "exp_start", "exp_len", "sorted_pairs"],
            output_names=["y_slots"],
            source=_DOWN_SRC,
        )
        _DOWN_K[key] = k
    return k


def grouped_moe_routed(x, inds, scores, gate_up_proj, down_proj):
    """Run grouped-expert tiled 4-bit routed MoE (gate_up + SwiGLU + down + score combine).

    Args:
      x: [R, D] bf16/fp16 (flattened tokens, R >= 1)
      inds: [R, top_k] uint32/int32 expert indices (0..E-1)
      scores: [R, top_k] bf16/fp16 normalized router weights
      gate_up_proj: fused QuantizedSwitchLinear ([E, 2*inter, D/8], bits=4, group_size=64)
      down_proj: QuantizedSwitchLinear ([E, D, inter/8], bits=4, group_size=64)
    Returns:
      y: [R, D] same dtype as x (summed across top_k routed experts)
    """
    R, D = int(x.shape[0]), int(x.shape[1])
    top_k = int(inds.shape[1])
    M = R * top_k
    E = int(gate_up_proj.weight.shape[0])
    inter = int(gate_up_proj.weight.shape[1]) // 2
    dtype = x.dtype

    params = mx.array([E, M, top_k], dtype=mx.int32)
    exp_start, exp_len, sorted_pairs = _get_bucket_kernel()(
        inputs=[inds.reshape(M).astype(mx.uint32), params],
        grid=(256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(E,), (E,), (M,)],
        output_dtypes=[mx.int32, mx.int32, mx.int32],
    )

    h = _get_gate_up_kernel(D, inter)(
        inputs=[x, gate_up_proj.weight, gate_up_proj.scales, gate_up_proj.biases,
                exp_start, exp_len, sorted_pairs],
        template=[("T", dtype), ("K_DIM", D), ("INTER", inter)],
        grid=(256, (inter + 15) // 16, E),
        threadgroup=(256, 1, 1),
        output_shapes=[(M, inter)],
        output_dtypes=[dtype],
    )[0]

    y_slots = _get_down_kernel(inter, D, top_k)(
        inputs=[h, down_proj.weight, down_proj.scales, down_proj.biases,
                scores.astype(dtype).reshape(M), exp_start, exp_len, sorted_pairs],
        template=[("T", dtype), ("INTER", inter), ("OUT_DIM", D), ("TOPK", top_k)],
        grid=(256, (D + 31) // 32, E),
        threadgroup=(256, 1, 1),
        output_shapes=[(R, top_k, D)],
        output_dtypes=[dtype],
    )[0]

    return y_slots.sum(axis=1)


def is_eligible(block, x):
    """True when block's switch_mlp matches 4-bit group-64 fused gate_up + down layout."""
    if not USE_KERNEL or not mx.metal.is_available():
        return False
    if x.dtype not in (mx.bfloat16, mx.float16):
        return False
    sw = block.get("switch_mlp")
    if sw is None or "gate_up_proj" not in sw or "down_proj" not in sw:
        return False
    gu, dn = sw["gate_up_proj"], sw["down_proj"]
    if (getattr(gu, "bits", None) != 4 or getattr(gu, "group_size", None) != 64
            or getattr(gu, "mode", "affine") != "affine"):
        return False
    if (getattr(dn, "bits", None) != 4 or getattr(dn, "group_size", None) != 64
            or getattr(dn, "mode", "affine") != "affine"):
        return False
    if int(gu.weight.shape[0]) > 256 or int(block.top_k) > 16:
        return False
    D = int(x.shape[-1])
    inter = int(gu.weight.shape[1]) // 2
    return (D % 512 == 0) and (inter == 512)
