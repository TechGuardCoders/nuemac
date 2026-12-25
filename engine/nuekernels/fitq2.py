# SPDX-License-Identifier: Apache-2.0
# Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq), Apache-2.0 / CC-BY-4.0.
"""Native Apple Silicon Metal kernels for FITQ 2.0 (Container v2, all 15 fq0p5..fq6 codes).

Implements LUT-free 32-bit integer decoding, fused decode+GEMV (A8 block-quantized and A16 FP),
full-matrix Metal decode for prefill (M > 8 -> MLX simdgroup_matrix matmul), and register-only
simd_shuffle_xor Sylvester Hadamard (WHT-128) + sign-flip + dynamic block-128 A8 quantization.

Kill switch: set ``NUEMAC_FITQ2_METAL=0`` to disable Metal kernels and fall back to pure MLX/NumPy.
"""
from __future__ import annotations

import math
import os
from functools import lru_cache

try:
    import mlx.core as mx
except ImportError:  # CPU-only host (e.g. Linux test runner)
    mx = None

# Code-family integer tags passed as compile-time Metal template constants.
FAMILY_ID = {
    "V16_LIN": 0,
    "V16_TERN": 1,
    "U4_V8": 2,
    "Q2": 3,
    "Q3": 4,
    "Q4": 5,
}

# Exact FITQ 2.0 code table: (V, L, kS_c, W, wc, wf, f_bits, sc, delta, family_id, centre)
FITQ2_CODE_SPEC = {
    "fq0p5":  (16, 32,  8,  4,  4,  0, 0, 1, 0, 0, 384 / 256.0),
    "fq0p75": (16, 32, 12,  6,  6,  0, 0, 1, 0, 1, 256 / 256.0),
    "fq1":    ( 8, 32,  8,  8,  8,  0, 0, 1, 0, 2, 1920 / 256.0),
    "fq1p25": ( 8, 32, 10, 10, 10,  0, 0, 1, 0, 3, 3840 / 256.0),
    "fq1p5":  ( 8, 32, 12, 12, 12,  0, 0, 1, 0, 3, 3840 / 256.0),
    "fq1p75": ( 4, 32,  7, 14, 14,  0, 0, 1, 0, 3, 3840 / 256.0),
    "fq2":    ( 4, 32,  8, 16, 16,  0, 0, 1, 0, 4, 5760 / 256.0),
    "fq2p5":  ( 4, 32, 10, 20, 20,  0, 0, 1, 0, 4, 5760 / 256.0),
    "fq3":    ( 4, 32,  8, 24, 16,  8, 1, 1, 8, 3, 4864 / 256.0),
    "fq3p5":  ( 4, 24,  6, 28, 12, 16, 2, 1, 4, 3, 5376 / 256.0),
    "fq4":    ( 4, 32,  8, 32, 16, 16, 2, 1, 4, 4, 7296 / 256.0),
    "fq4p5":  ( 4, 32, 10, 36, 20, 16, 2, 1, 4, 4, 7296 / 256.0),
    "fq5":    ( 4, 32,  8, 40, 16, 24, 3, 4, 7, 4, 29312 / 256.0),
    "fq5p5":  ( 4, 24,  6, 44, 12, 32, 4, 3, 4, 4, 24960 / 256.0),
    "fq6":    ( 4, 32,  8, 48, 16, 32, 4, 3, 4, 5, 30720 / 256.0),
}


def metal_enabled() -> bool:
    """True when MLX Metal GPU kernels are available and not disabled via NUEMAC_FITQ2_METAL=0."""
    if os.environ.get("NUEMAC_FITQ2_METAL", "1").strip().lower() in ("0", "false", "off", "no"):
        return False
    if mx is None:
        return False
    try:
        return mx.metal.is_available()
    except Exception:
        return False


# Shared Metal header: frozen FITQ 2.0 hash constants + pure 32-bit LUT-free row decoder.
_FITQ2_HEADER = r"""
#include <metal_stdlib>
using namespace metal;

constant uint FITQ_K0[4] = { 0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u };
constant uint FITQ_K1[4] = { 0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u };

// Extract L-bit MSB-first tail-biting window at step t from a 256-value tile's coarse stream w[0..WC-1].
// All 15 FITQ 2.0 codes satisfy B = NS * KS_C == 32 * WC on 256-value tiles, and
// -B < (t + 1) * KS_C - L < B for all t in 0..NS-1, eliminating integer modulo/division completely.
template <int NS, int KS_C, int L, int WC>
inline uint fitq2_extract_window(const threadgroup uint* w, uint t) {
    const int B = NS * KS_C;
    int s0 = (int)(t + 1u) * KS_C - L;
    if (s0 < 0) s0 += B;
    uint j = (uint)s0 >> 5;
    uint off = (uint)s0 & 31u;
    uint w0 = w[j];
    uint w1 = w[(j + 1u == (uint)WC) ? 0u : (j + 1u)];
    if (L == 32) {
        return (off == 0u) ? w0 : ((w0 << off) | (w1 >> (32u - off)));
    } else {
        // L == 24
        if (off <= 8u) {
            return (w0 >> (8u - off)) & 0x00FFFFFFu;
        } else {
            return ((w0 << (off - 8u)) | (w1 >> (40u - off))) & 0x00FFFFFFu;
        }
    }
}

// Extract 4-lane planar fine word for step t from wf[0..WF-1] (0 when F_BITS == 0).
template <int F_BITS>
inline uint fitq2_extract_fine(const threadgroup uint* wf, uint t) {
    if (F_BITS == 0) {
        return 0u;
    } else if (F_BITS == 1) {
        return (wf[t >> 3] >> (t & 7u)) & 0x01010101u;
    } else if (F_BITS == 2) {
        return (wf[t >> 2] >> (2u * (t & 3u))) & 0x03030303u;
    } else if (F_BITS == 4) {
        return (wf[t >> 1] >> (4u * (t & 1u))) & 0x0F0F0F0Fu;
    } else {
        // F_BITS == 3
        uint g = t >> 3;
        uint s = t & 7u;
        if (s == 0u) return wf[3u * g] & 0x07070707u;
        if (s == 1u) return (wf[3u * g] >> 3u) & 0x07070707u;
        if (s == 2u) return wf[3u * g + 1u] & 0x07070707u;
        if (s == 3u) return (wf[3u * g + 1u] >> 3u) & 0x07070707u;
        if (s == 4u) return wf[3u * g + 2u] & 0x07070707u;
        if (s == 5u) return (wf[3u * g + 2u] >> 3u) & 0x07070707u;
        if (s == 6u) return ((wf[3u * g] >> 6u) & 0x03030303u) | ((wf[3u * g + 1u] >> 4u) & 0x04040404u);
        return ((wf[3u * g + 1u] >> 7u) & 0x01010101u) | ((wf[3u * g + 2u] >> 5u) & 0x06060606u);
    }
}

// Decode one complete 16-column row `row` (0..15) of a 16x16 FITQ 2.0 tile into 4 packed uint32 words
// q4[0..3], where byte e of q4[q] is uint8 q[row, 4*q + e].
template <int V, int L, int KS_C, int WC, int F_BITS, int SC, int DELTA, int FAM>
inline void fitq2_decode_tile_row(const threadgroup uint* tw, uint row, thread uint q4[4]) {
    const int NS = 256 / V;
    if (V == 16) {
        // 1 step produces all 16 columns of `row`
        uint t = row;
        uint st = fitq2_extract_window<NS, KS_C, L, WC>(tw, t);
        uint A = st * FITQ_K0[t & 3u];
        if (FAM == 0) {
            // V16_LIN (fq0p5)
            q4[0] = A & 0x03030303u;
            q4[1] = (A >> 2u) & 0x03030303u;
            q4[2] = (A >> 4u) & 0x03030303u;
            q4[3] = (A >> 6u) & 0x03030303u;
        } else {
            // V16_TERN (fq0p75)
            uint S = A - ((A >> 1u) & 0x55555555u);
            q4[0] = S & 0x03030303u;
            q4[1] = (S >> 2u) & 0x03030303u;
            q4[2] = (S >> 4u) & 0x03030303u;
            q4[3] = (S >> 6u) & 0x03030303u;
        }
    } else if (V == 8) {
        // 2 steps produce 16 columns of `row`
        for (uint sub = 0u; sub < 2u; ++sub) {
            uint t = (row << 1) + sub;
            uint st = fitq2_extract_window<NS, KS_C, L, WC>(tw, t);
            uint A = st * FITQ_K0[t & 3u];
            if (FAM == 2) {
                // U4_V8 (fq1)
                q4[2u * sub]      = A & 0x0F0F0F0Fu;
                q4[2u * sub + 1u] = (A >> 4u) & 0x0F0F0F0Fu;
            } else {
                // Q2 with V=8 (fq1p25, fq1p5)
                uint B = st * FITQ_K1[t & 3u];
                q4[2u * sub]      = A - 15u * ((A >> 4u) & 0x0F0F0F0Fu);
                q4[2u * sub + 1u] = B - 15u * ((B >> 4u) & 0x0F0F0F0Fu);
            }
        }
    } else {
        // V == 4: 4 steps produce 16 columns of `row`
        const threadgroup uint* wf = tw + WC;
        for (uint sub = 0u; sub < 4u; ++sub) {
            uint t = (row << 2) + sub;
            uint st = fitq2_extract_window<NS, KS_C, L, WC>(tw, t);
            uint A = st * FITQ_K0[t & 3u];
            uint cw;
            if (FAM == 3) {
                // Q2 (fq1p75, fq3, fq3p5)
                cw = A - 15u * ((A >> 4u) & 0x0F0F0F0Fu);
            } else if (FAM == 4) {
                // Q3 (fq2, fq2p5, fq4, fq4p5, fq5, fq5p5)
                uint B = st * FITQ_K1[t & 3u];
                cw = (A - 15u * ((A >> 4u) & 0x0F0F0F0Fu)) + (B & 0x0F0F0F0Fu);
            } else {
                // Q4 (fq6)
                uint B = st * FITQ_K1[t & 3u];
                cw = (A - 15u * ((A >> 4u) & 0x0F0F0F0Fu)) + (B - 15u * ((B >> 4u) & 0x0F0F0F0Fu));
            }
            if (F_BITS > 0) {
                uint fw = fitq2_extract_fine<F_BITS>(wf, t);
                // Safe SWAR: SC * max(c) + DELTA * max(f) <= 240 < 256 across all split codes (zero byte carry)
                q4[sub] = (uint)SC * cw + (uint)DELTA * fw;
            } else {
                q4[sub] = cw;
            }
        }
    }
}

// Register-only 128-point Sylvester WHT across one 32-lane simdgroup (4 elements/lane = 128 elements).
inline void fitq2_wht128_simd(thread float4& v, uint lane) {
    // Stage h = 1 (bit 0)
    float a0 = v.x + v.y, a1 = v.x - v.y;
    float a2 = v.z + v.w, a3 = v.z - v.w;
    // Stage h = 2 (bit 1)
    float4 b = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
    // Stages h = 4, 8, 16, 32, 64 via simd_shuffle_xor
    for (uint s = 1u; s <= 16u; s <<= 1) {
        float4 p = simd_shuffle_xor(b, (ushort)s);
        b = ((lane & s) == 0u) ? (b + p) : (p - b);
    }
    v = b * 0.08838834764831844f; // 1.0f / sqrt(128.0f)
}
"""

# Kernel 1: Decode [Kt, Nt, W] streams -> [N, K] uint8 q codes (bit-exact conformance + debugging).
# 16 threads per tile (one threadgroup of 128 threads = 8 tiles along Kt for one Nt).
_DECODE_U8_BODY = r"""
    uint nt = threadgroup_position_in_grid.y;
    uint kt_group = threadgroup_position_in_grid.x;
    uint tid = thread_index_in_threadgroup;
    uint h = tid >> 4;
    uint row = tid & 15u;
    uint Kt = params[0];
    uint Nt = params[1];
    uint K = Kt << 4;
    uint kt = kt_group * 8u + h;

    threadgroup uint tw[8][W_WORDS];
    if (kt < Kt && nt < Nt) {
        size_t base = ((size_t)kt * Nt + nt) * (size_t)W_WORDS;
        for (uint i = row; i < (uint)W_WORDS; i += 16u) {
            tw[h][i] = streams[base + i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (kt >= Kt || nt >= Nt) return;

    uint q4[4];
    fitq2_decode_tile_row<V_VAL, L_BITS, KS_C, WC_WORDS, F_BITS, SC_VAL, DELTA_VAL, FAM_ID>(tw[h], row, q4);

    size_t out_off = ((size_t)(nt * 16u + row) * K + (size_t)(kt * 16u));
    device uchar* dst = out_q + out_off;
    for (uint q = 0u; q < 4u; ++q) {
        uint w = q4[q];
        dst[4u * q + 0u] = (uchar)(w & 0xFFu);
        dst[4u * q + 1u] = (uchar)((w >> 8u) & 0xFFu);
        dst[4u * q + 2u] = (uchar)((w >> 16u) & 0xFFu);
        dst[4u * q + 3u] = (uchar)((w >> 24u) & 0xFFu);
    }
"""

# Kernel 2: Decode [Kt, Nt, W] streams + s_row -> [N, K] rotated float32/bfloat16 weights (for prefill matmul).
_DECODE_WEIGHT_BODY = r"""
    uint nt = threadgroup_position_in_grid.y;
    uint kt_group = threadgroup_position_in_grid.x;
    uint tid = thread_index_in_threadgroup;
    uint h = tid >> 4;
    uint row = tid & 15u;
    uint Kt = params[0];
    uint Nt = params[1];
    uint K = Kt << 4;
    uint kt = kt_group * 8u + h;

    threadgroup uint tw[8][W_WORDS];
    if (kt < Kt && nt < Nt) {
        size_t base = ((size_t)kt * Nt + nt) * (size_t)W_WORDS;
        for (uint i = row; i < (uint)W_WORDS; i += 16u) {
            tw[h][i] = streams[base + i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (kt >= Kt || nt >= Nt) return;

    uint q4[4];
    fitq2_decode_tile_row<V_VAL, L_BITS, KS_C, WC_WORDS, F_BITS, SC_VAL, DELTA_VAL, FAM_ID>(tw[h], row, q4);

    uint r_idx = nt * 16u + row;
    float unit = fparams[0];
    float centre = fparams[1];
    float sr = s_row[r_idx];
    size_t out_off = (size_t)r_idx * K + (size_t)(kt * 16u);
    for (uint q = 0u; q < 4u; ++q) {
        uint w = q4[q];
        float v0 = ((float)(w & 0xFFu) - centre) * unit * sr;
        float v1 = ((float)((w >> 8u) & 0xFFu) - centre) * unit * sr;
        float v2 = ((float)((w >> 16u) & 0xFFu) - centre) * unit * sr;
        float v3 = ((float)((w >> 24u) & 0xFFu) - centre) * unit * sr;
        out_w[out_off + 4u * q + 0u] = T(v0);
        out_w[out_off + 4u * q + 1u] = T(v1);
        out_w[out_off + 4u * q + 2u] = T(v2);
        out_w[out_off + 4u * q + 3u] = T(v3);
    }
"""

# Kernel 3: Fused decode + A8 GEMV (M = 1..8) reading streams ONCE, zero [N, K] weight buffer!
# One threadgroup (128 threads = 8 half-simdgroups x 16 rows) computes 16 output rows across all K.
_GEMV_A8_BODY = r"""
    uint nt = threadgroup_position_in_grid.x;
    uint tid = thread_index_in_threadgroup;
    uint h = tid >> 4;      // 0..7 tile worker along Kt
    uint row = tid & 15u;   // 0..15 output row within tile nt

    uint Kt = params[0];
    uint Nt = params[1];
    uint M = params[2];
    uint a8_shift = params[3];
    uint n_blocks = params[4];
    if (nt >= Nt) return;
    uint K = Kt << 4;
    uint N = Nt << 4;
    uint r_idx = nt * 16u + row;

    threadgroup uint tw[8][W_WORDS];
    float acc[MAX_M];
    for (uint m = 0u; m < (uint)MAX_M; ++m) acc[m] = 0.0f;

    for (uint kt_base = 0u; kt_base < Kt; kt_base += 8u) {
        uint kt = kt_base + h;
        if (kt < Kt) {
            size_t base = ((size_t)kt * Nt + nt) * (size_t)W_WORDS;
            for (uint i = row; i < (uint)W_WORDS; i += 16u) {
                tw[h][i] = streams[base + i];
            }
        }
        // Each half-simdgroup h only reads tw[h], and within a half-simdgroup all 16 lanes execute in lockstep!
        // Use simdgroup barrier to guarantee visibility across the 16 lanes without stalling other simdgroups.
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (kt < Kt) {
            uint q4[4];
            fitq2_decode_tile_row<V_VAL, L_BITS, KS_C, WC_WORDS, F_BITS, SC_VAL, DELTA_VAL, FAM_ID>(tw[h], row, q4);
            uint blk = (kt << 4) >> a8_shift;
            uint k_off = kt << 4;

            for (uint m = 0u; m < M; ++m) {
                const device char4* xp4 = (const device char4*)(x_q + (size_t)m * K + k_off);
                int d = 0;
                for (uint q = 0u; q < 4u; ++q) {
                    uint w = q4[q];
                    char4 xv = xp4[q];
                    d += (int)(w & 0xFFu)          * (int)xv.x;
                    d += (int)((w >> 8u) & 0xFFu)  * (int)xv.y;
                    d += (int)((w >> 16u) & 0xFFu) * (int)xv.z;
                    d += (int)((w >> 24u) & 0xFFu) * (int)xv.w;
                }
                acc[m] += float(d) * x_scale[(size_t)m * n_blocks + blk];
            }
        }
    }

    // Reduce across h = 0..7 for each output row (1 barrier total for the whole K reduction!)
    threadgroup float red[8][16][MAX_M];
    for (uint m = 0u; m < M; ++m) {
        red[h][row][m] = acc[m];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (h == 0u) {
        float unit = fparams[0];
        float centre = fparams[1];
        float sr = s_row[r_idx];
        float su = sr * unit;
        for (uint m = 0u; m < M; ++m) {
            float total = 0.0f;
            for (uint hh = 0u; hh < 8u; ++hh) total += red[hh][row][m];
            float w_sum_a = weighted_sum_a[m];
            y_rot[(size_t)m * N + r_idx] = su * (total - centre * w_sum_a);
        }
    }
"""

# Kernel 4: Fused decode + FP (A16/FP32) GEMV (M = 1..8) reading streams ONCE.
_GEMV_FP_BODY = r"""
    uint nt = threadgroup_position_in_grid.x;
    uint tid = thread_index_in_threadgroup;
    uint h = tid >> 4;
    uint row = tid & 15u;

    uint Kt = params[0];
    uint Nt = params[1];
    uint M = params[2];
    if (nt >= Nt) return;
    uint K = Kt << 4;
    uint N = Nt << 4;
    uint r_idx = nt * 16u + row;

    threadgroup uint tw[8][W_WORDS];
    float acc[MAX_M];
    float xsum[MAX_M];
    for (uint m = 0u; m < (uint)MAX_M; ++m) { acc[m] = 0.0f; xsum[m] = 0.0f; }

    for (uint kt_base = 0u; kt_base < Kt; kt_base += 8u) {
        uint kt = kt_base + h;
        if (kt < Kt) {
            size_t base = ((size_t)kt * Nt + nt) * (size_t)W_WORDS;
            for (uint i = row; i < (uint)W_WORDS; i += 16u) {
                tw[h][i] = streams[base + i];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (kt < Kt) {
            uint q4[4];
            fitq2_decode_tile_row<V_VAL, L_BITS, KS_C, WC_WORDS, F_BITS, SC_VAL, DELTA_VAL, FAM_ID>(tw[h], row, q4);
            uint k_off = kt << 4;
            for (uint m = 0u; m < M; ++m) {
                const device float4* xp4 = (const device float4*)(x_rot + (size_t)m * K + k_off);
                float d = 0.0f;
                float xs = 0.0f;
                for (uint q = 0u; q < 4u; ++q) {
                    uint w = q4[q];
                    float4 xv = xp4[q];
                    d += float(w & 0xFFu) * xv.x + float((w >> 8u) & 0xFFu) * xv.y
                       + float((w >> 16u) & 0xFFu) * xv.z + float((w >> 24u) & 0xFFu) * xv.w;
                    xs += (xv.x + xv.y) + (xv.z + xv.w);
                }
                acc[m] += d;
                xsum[m] += xs;
            }
        }
    }

    threadgroup float red_acc[8][16][MAX_M];
    threadgroup float red_xs[8][16][MAX_M];
    for (uint m = 0u; m < M; ++m) {
        red_acc[h][row][m] = acc[m];
        red_xs[h][row][m] = xsum[m];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (h == 0u) {
        float unit = fparams[0];
        float centre = fparams[1];
        float sr = s_row[r_idx];
        float su = sr * unit;
        for (uint m = 0u; m < M; ++m) {
            float total = 0.0f, total_xs = 0.0f;
            for (uint hh = 0u; hh < 8u; ++hh) {
                total += red_acc[hh][row][m];
                total_xs += red_xs[hh][row][m];
            }
            y_rot[(size_t)m * N + r_idx] = su * (total - centre * total_xs);
        }
    }
"""

# Kernel 5: Fused sign_in + WHT-128 + normative block-128 dynamic A8 quantization in ONE simdgroup pass!
# Grid: (n_blocks * 32, M, 1), Threadgroup: (32, 1, 1). Zero threadgroup memory, zero barriers!
_ROT128_A8_BODY = r"""
    uint blk = threadgroup_position_in_grid.x;
    uint m = threadgroup_position_in_grid.y;
    uint lane = thread_index_in_simdgroup;
    uint n_blocks = params[0];
    uint K = n_blocks * 128u;
    uint idx0 = blk * 128u + lane * 4u;

    size_t off = (size_t)m * K + idx0;
    float4 v = float4(x_in[off + 0u], x_in[off + 1u], x_in[off + 2u], x_in[off + 3u]);

    // Apply sign_in bitmask (LSB-first: bit 1 -> multiply by -1)
    uint sw = sign_words[idx0 >> 5];
    uint b0 = idx0 & 31u;
    if ((sw >> (b0 + 0u)) & 1u) v.x = -v.x;
    if ((sw >> (b0 + 1u)) & 1u) v.y = -v.y;
    if ((sw >> (b0 + 2u)) & 1u) v.z = -v.z;
    if ((sw >> (b0 + 3u)) & 1u) v.w = -v.w;

    fitq2_wht128_simd(v, lane);

    // Block-128 dynamic A8 quantization (FORMAT.md §4: floor 1e-8, ties-to-even rint, clamp [-127, 127])
    float local_max = max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w)));
    float amax = max(simd_max(local_max), 1e-8f);
    float s_inv = 127.0f / amax;
    int q0 = (int)clamp(rint(v.x * s_inv), -127.0f, 127.0f);
    int q1 = (int)clamp(rint(v.y * s_inv), -127.0f, 127.0f);
    int q2 = (int)clamp(rint(v.z * s_inv), -127.0f, 127.0f);
    int q3 = (int)clamp(rint(v.w * s_inv), -127.0f, 127.0f);

    x_q[off + 0u] = (int8_t)q0;
    x_q[off + 1u] = (int8_t)q1;
    x_q[off + 2u] = (int8_t)q2;
    x_q[off + 3u] = (int8_t)q3;

    int bsum = simd_sum(q0 + q1 + q2 + q3);
    if (lane == 0u) {
        size_t boff = (size_t)m * n_blocks + blk;
        x_scale[boff] = amax / 127.0f;
        x_bsum[boff] = bsum;
    }
"""

# Kernel 6: Fused WHT-128 + out_signs unrotation (y = diag(s_out) * H_128(y_rot) / sqrt(128)).
# Grid: (n_blocks * 32, M, 1), Threadgroup: (32, 1, 1).
_UNROT128_OUT_BODY = r"""
    uint blk = threadgroup_position_in_grid.x;
    uint m = threadgroup_position_in_grid.y;
    uint lane = thread_index_in_simdgroup;
    uint n_blocks = params[0];
    uint N = n_blocks * 128u;
    uint idx0 = blk * 128u + lane * 4u;

    size_t off = (size_t)m * N + idx0;
    float4 v = float4(y_in[off + 0u], y_in[off + 1u], y_in[off + 2u], y_in[off + 3u]);

    fitq2_wht128_simd(v, lane);

    uint sw = sign_words[idx0 >> 5];
    uint b0 = idx0 & 31u;
    if ((sw >> (b0 + 0u)) & 1u) v.x = -v.x;
    if ((sw >> (b0 + 1u)) & 1u) v.y = -v.y;
    if ((sw >> (b0 + 2u)) & 1u) v.z = -v.z;
    if ((sw >> (b0 + 3u)) & 1u) v.w = -v.w;

    y_out[off + 0u] = v.x;
    y_out[off + 1u] = v.y;
    y_out[off + 2u] = v.z;
    y_out[off + 3u] = v.w;
"""

# Kernel 7: MoE Gathered-Expert Fused Decode + A8 GEMV for mixed-code FITQ 2.0 checkpoints!
# One threadgroup (128 threads = 8 half-simdgroups x 16 rows) handles 16 output rows of ONE active
# (token_m = token_ids[p], local_expert_e = expert_ids[p]) pair within a code group `g`.
# Grid: (Nt * 128, P, 1), Threadgroup: (128, 1, 1). Reads ONLY active experts, 0 [E,N,K] materialization!
_GATHER_GEMV_A8_BODY = r"""
    uint nt = threadgroup_position_in_grid.x;
    uint p  = threadgroup_position_in_grid.y;
    uint tid = thread_index_in_threadgroup;
    uint h   = tid >> 4;
    uint row = tid & 15u;

    uint Kt       = params[0];
    uint Nt       = params[1];
    uint P        = params[2];
    uint a8_shift = params[3];
    uint n_blocks = params[4];
    if (nt >= Nt || p >= P) return;

    uint m = token_ids[p];
    uint e = expert_ids[p];
    uint K = Kt << 4;
    uint N = Nt << 4;
    uint r_idx = nt * 16u + row;
    size_t expert_stream_base = (size_t)e * (size_t)Kt * (size_t)Nt * (size_t)W_WORDS;

    threadgroup uint tw[8][W_WORDS];
    float acc = 0.0f;

    for (uint kt_base = 0u; kt_base < Kt; kt_base += 8u) {
        uint kt = kt_base + h;
        if (kt < Kt) {
            size_t base = expert_stream_base + ((size_t)kt * Nt + nt) * (size_t)W_WORDS;
            for (uint i = row; i < (uint)W_WORDS; i += 16u) {
                tw[h][i] = streams[base + i];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (kt < Kt) {
            uint q4[4];
            fitq2_decode_tile_row<V_VAL, L_BITS, KS_C, WC_WORDS, F_BITS, SC_VAL, DELTA_VAL, FAM_ID>(tw[h], row, q4);
            uint blk = (kt << 4) >> a8_shift;
            uint k_off = kt << 4;
            const device char4* xp4 = (const device char4*)(x_q + (size_t)m * K + k_off);
            int d = 0;
            for (uint q = 0u; q < 4u; ++q) {
                uint w = q4[q];
                char4 xv = xp4[q];
                d += (int)(w & 0xFFu)          * (int)xv.x;
                d += (int)((w >> 8u) & 0xFFu)  * (int)xv.y;
                d += (int)((w >> 16u) & 0xFFu) * (int)xv.z;
                d += (int)((w >> 24u) & 0xFFu) * (int)xv.w;
            }
            acc += float(d) * x_scale[(size_t)m * n_blocks + blk];
        }
    }

    threadgroup float red[8][16];
    red[h][row] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (h == 0u) {
        float total = 0.0f;
        for (uint hh = 0u; hh < 8u; ++hh) total += red[hh][row];
        float centre = fparams[0];
        float su = s_row[(size_t)e * N + r_idx] * units[e];
        y_rot[(size_t)p * N + r_idx] = su * (total - centre * weighted_sum_a[m]);
    }
"""

# Kernel 8: MoE Gathered-Expert Fused Decode + FP32 GEMV (A16/FP32 activations).
_GATHER_GEMV_FP_BODY = r"""
    uint nt = threadgroup_position_in_grid.x;
    uint p  = threadgroup_position_in_grid.y;
    uint tid = thread_index_in_threadgroup;
    uint h   = tid >> 4;
    uint row = tid & 15u;

    uint Kt = params[0];
    uint Nt = params[1];
    uint P  = params[2];
    if (nt >= Nt || p >= P) return;

    uint m = token_ids[p];
    uint e = expert_ids[p];
    uint K = Kt << 4;
    uint N = Nt << 4;
    uint r_idx = nt * 16u + row;
    size_t expert_stream_base = (size_t)e * (size_t)Kt * (size_t)Nt * (size_t)W_WORDS;

    threadgroup uint tw[8][W_WORDS];
    float acc = 0.0f;
    float xsum = 0.0f;

    for (uint kt_base = 0u; kt_base < Kt; kt_base += 8u) {
        uint kt = kt_base + h;
        if (kt < Kt) {
            size_t base = expert_stream_base + ((size_t)kt * Nt + nt) * (size_t)W_WORDS;
            for (uint i = row; i < (uint)W_WORDS; i += 16u) {
                tw[h][i] = streams[base + i];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (kt < Kt) {
            uint q4[4];
            fitq2_decode_tile_row<V_VAL, L_BITS, KS_C, WC_WORDS, F_BITS, SC_VAL, DELTA_VAL, FAM_ID>(tw[h], row, q4);
            uint k_off = kt << 4;
            const device float4* xp4 = (const device float4*)(x_rot + (size_t)m * K + k_off);
            float d = 0.0f;
            float xs = 0.0f;
            for (uint q = 0u; q < 4u; ++q) {
                uint w = q4[q];
                float4 xv = xp4[q];
                d += float(w & 0xFFu) * xv.x + float((w >> 8u) & 0xFFu) * xv.y
                   + float((w >> 16u) & 0xFFu) * xv.z + float((w >> 24u) & 0xFFu) * xv.w;
                xs += (xv.x + xv.y) + (xv.z + xv.w);
            }
            acc += d;
            xsum += xs;
        }
    }

    threadgroup float red_acc[8][16];
    threadgroup float red_xs[8][16];
    red_acc[h][row] = acc;
    red_xs[h][row] = xsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (h == 0u) {
        float total = 0.0f, total_xs = 0.0f;
        for (uint hh = 0u; hh < 8u; ++hh) {
            total += red_acc[hh][row];
            total_xs += red_xs[hh][row];
        }
        float centre = fparams[0];
        float su = s_row[(size_t)e * N + r_idx] * units[e];
        y_rot[(size_t)p * N + r_idx] = su * (total - centre * total_xs);
    }
"""

# Kernel 9: MoE Gathered-Expert WHT-128 + per-expert out_signs unrotation in one simdgroup launch!
# Grid: (n_blocks * 32, P, 1), Threadgroup: (32, 1, 1).
_UNROT128_GATHER_OUT_BODY = r"""
    uint blk  = threadgroup_position_in_grid.x;
    uint p    = threadgroup_position_in_grid.y;
    uint lane = thread_index_in_simdgroup;
    uint n_blocks = params[0];
    uint N = n_blocks * 128u;
    uint n_words = N >> 5;
    uint e = expert_ids[p];
    uint idx0 = blk * 128u + lane * 4u;

    size_t off = (size_t)p * N + idx0;
    float4 v = float4(y_in[off + 0u], y_in[off + 1u], y_in[off + 2u], y_in[off + 3u]);

    fitq2_wht128_simd(v, lane);

    uint sw = out_sign_words[(size_t)e * n_words + (idx0 >> 5)];
    uint b0 = idx0 & 31u;
    if ((sw >> (b0 + 0u)) & 1u) v.x = -v.x;
    if ((sw >> (b0 + 1u)) & 1u) v.y = -v.y;
    if ((sw >> (b0 + 2u)) & 1u) v.z = -v.z;
    if ((sw >> (b0 + 3u)) & 1u) v.w = -v.w;

    y_out[off + 0u] = v.x;
    y_out[off + 1u] = v.y;
    y_out[off + 2u] = v.z;
    y_out[off + 3u] = v.w;
"""


@lru_cache(maxsize=64)
def _get_decode_u8_kernel():
    return mx.fast.metal_kernel(
        name="fitq2_decode_u8",
        input_names=["streams", "params"],
        output_names=["out_q"],
        header=_FITQ2_HEADER,
        source=_DECODE_U8_BODY,
    )


@lru_cache(maxsize=64)
def _get_decode_weight_kernel():
    return mx.fast.metal_kernel(
        name="fitq2_decode_weight",
        input_names=["streams", "s_row", "params", "fparams"],
        output_names=["out_w"],
        header=_FITQ2_HEADER,
        source=_DECODE_WEIGHT_BODY,
    )


@lru_cache(maxsize=64)
def _get_gemv_a8_kernel():
    return mx.fast.metal_kernel(
        name="fitq2_gemv_a8",
        input_names=["streams", "s_row", "x_q", "x_scale", "weighted_sum_a", "params", "fparams"],
        output_names=["y_rot"],
        header=_FITQ2_HEADER,
        source=_GEMV_A8_BODY,
    )


@lru_cache(maxsize=64)
def _get_gemv_fp_kernel():
    return mx.fast.metal_kernel(
        name="fitq2_gemv_fp",
        input_names=["streams", "s_row", "x_rot", "params", "fparams"],
        output_names=["y_rot"],
        header=_FITQ2_HEADER,
        source=_GEMV_FP_BODY,
    )


@lru_cache(maxsize=8)
def _get_rot128_a8_kernel():
    return mx.fast.metal_kernel(
        name="fitq2_rot128_a8",
        input_names=["x_in", "sign_words", "params"],
        output_names=["x_q", "x_scale", "x_bsum"],
        header=_FITQ2_HEADER,
        source=_ROT128_A8_BODY,
    )


@lru_cache(maxsize=8)
def _get_unrot128_out_kernel():
    return mx.fast.metal_kernel(
        name="fitq2_unrot128_out",
        input_names=["y_in", "sign_words", "params"],
        output_names=["y_out"],
        header=_FITQ2_HEADER,
        source=_UNROT128_OUT_BODY,
    )


@lru_cache(maxsize=64)
def _get_gather_gemv_a8_kernel():
    return mx.fast.metal_kernel(
        name="fitq2_gather_gemv_a8",
        input_names=["streams", "s_row", "units", "x_q", "x_scale", "weighted_sum_a", "token_ids", "expert_ids", "params", "fparams"],
        output_names=["y_rot"],
        header=_FITQ2_HEADER,
        source=_GATHER_GEMV_A8_BODY,
    )


@lru_cache(maxsize=64)
def _get_gather_gemv_fp_kernel():
    return mx.fast.metal_kernel(
        name="fitq2_gather_gemv_fp",
        input_names=["streams", "s_row", "units", "x_rot", "token_ids", "expert_ids", "params", "fparams"],
        output_names=["y_rot"],
        header=_FITQ2_HEADER,
        source=_GATHER_GEMV_FP_BODY,
    )


@lru_cache(maxsize=8)
def _get_unrot128_gather_out_kernel():
    return mx.fast.metal_kernel(
        name="fitq2_unrot128_gather_out",
        input_names=["y_in", "out_sign_words", "expert_ids", "params"],
        output_names=["y_out"],
        header=_FITQ2_HEADER,
        source=_UNROT128_GATHER_OUT_BODY,
    )


def _code_templates(code: str) -> list[tuple[str, int]]:
    if code not in FITQ2_CODE_SPEC:
        raise ValueError(f"unsupported FITQ 2.0 code: {code!r}")
    V, L, kS_c, W, wc, _wf, f_bits, sc, delta, fam_id, _centre = FITQ2_CODE_SPEC[code]
    return [
        ("V_VAL", V),
        ("L_BITS", L),
        ("KS_C", kS_c),
        ("W_WORDS", W),
        ("WC_WORDS", wc),
        ("F_BITS", f_bits),
        ("SC_VAL", sc),
        ("DELTA_VAL", delta),
        ("FAM_ID", fam_id),
    ]


def fitq2_decode_u8_metal(streams: "mx.array", code: str) -> "mx.array":
    """Decode FITQ 2.0 streams [Kt, Nt, W] uint32 -> [N, K] uint8 q codes on Metal GPU (bit-exact)."""
    Kt, Nt, W = (int(x) for x in streams.shape)
    spec = FITQ2_CODE_SPEC[code]
    if W != spec[3]:
        raise ValueError(f"{code}: expected W={spec[3]}, got {W}")
    N, K = Nt * 16, Kt * 16
    kt_groups = (Kt + 7) // 8
    params = mx.array([Kt, Nt], dtype=mx.uint32)
    kern = _get_decode_u8_kernel()
    (out_q,) = kern(
        inputs=[streams, params],
        template=_code_templates(code),
        grid=(kt_groups * 128, Nt, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(N, K)],
        output_dtypes=[mx.uint8],
    )
    return out_q


def fitq2_decode_weight_metal(
    streams: "mx.array",
    s_row: "mx.array",
    code: str,
    unit: float,
    out_dtype=None,
) -> "mx.array":
    """Decode FITQ 2.0 streams [Kt, Nt, W] + s_row [N] -> [N, K] rotated float32/bfloat16 weights."""
    if out_dtype is None:
        out_dtype = mx.float32
    Kt, Nt, _W = (int(x) for x in streams.shape)
    N, K = Nt * 16, Kt * 16
    centre = FITQ2_CODE_SPEC[code][10]
    kt_groups = (Kt + 7) // 8
    params = mx.array([Kt, Nt], dtype=mx.uint32)
    fparams = mx.array([float(unit), float(centre)], dtype=mx.float32)
    kern = _get_decode_weight_kernel()
    (out_w,) = kern(
        inputs=[streams, s_row.astype(mx.float32), params, fparams],
        template=_code_templates(code) + [("T", out_dtype)],
        grid=(kt_groups * 128, Nt, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(N, K)],
        output_dtypes=[out_dtype],
    )
    return out_w


def fitq2_gemv_a8_metal(
    streams: "mx.array",
    s_row: "mx.array",
    x_q: "mx.array",
    x_scale: "mx.array",
    x_bsum: "mx.array",
    code: str,
    unit: float,
    a8_block_size: int = 128,
) -> "mx.array":
    """Fused FITQ 2.0 Metal decode + A8 GEMV for M <= 8 with factored-centre epilogue.

    Returns ``y_rot [M, N] float32`` (before output unrotation).
    """
    Kt, Nt, _W = (int(x) for x in streams.shape)
    M, K = int(x_q.shape[0]), int(x_q.shape[1])
    if K != Kt * 16:
        raise ValueError(f"K mismatch: x_q has {K}, streams has {Kt * 16}")
    if M < 1 or M > 8:
        raise ValueError(f"fitq2_gemv_a8_metal supports 1 <= M <= 8, got M={M}")
    if a8_block_size < 16 or (a8_block_size & (a8_block_size - 1)) != 0 or K % a8_block_size != 0:
        raise ValueError(f"invalid a8_block_size={a8_block_size} for K={K}")

    N = Nt * 16
    a8_shift = int(math.log2(a8_block_size))
    n_blocks = K // a8_block_size
    centre = FITQ2_CODE_SPEC[code][10]
    weighted_sum_a = mx.sum(x_scale.astype(mx.float32) * x_bsum.astype(mx.float32), axis=-1)
    max_m = 1 if M == 1 else (4 if M <= 4 else 8)
    params = mx.array([Kt, Nt, M, a8_shift, n_blocks], dtype=mx.uint32)
    fparams = mx.array([float(unit), float(centre)], dtype=mx.float32)
    kern = _get_gemv_a8_kernel()
    (y_rot,) = kern(
        inputs=[
            streams,
            s_row.astype(mx.float32),
            x_q.astype(mx.int8),
            x_scale.astype(mx.float32),
            weighted_sum_a.astype(mx.float32),
            params,
            fparams,
        ],
        template=_code_templates(code) + [("MAX_M", max_m)],
        grid=(Nt * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(M, N)],
        output_dtypes=[mx.float32],
    )
    return y_rot


def fitq2_gemv_fp_metal(
    streams: "mx.array",
    s_row: "mx.array",
    x_rot: "mx.array",
    code: str,
    unit: float,
) -> "mx.array":
    """Fused FITQ 2.0 Metal decode + FP32 GEMV for M <= 8 (A16/FP32 activations, zero [N, K] buffer)."""
    Kt, Nt, _W = (int(x) for x in streams.shape)
    M, K = int(x_rot.shape[0]), int(x_rot.shape[1])
    if K != Kt * 16:
        raise ValueError(f"K mismatch: x_rot has {K}, streams has {Kt * 16}")
    if M < 1 or M > 8:
        raise ValueError(f"fitq2_gemv_fp_metal supports 1 <= M <= 8, got M={M}")
    N = Nt * 16
    centre = FITQ2_CODE_SPEC[code][10]
    max_m = 1 if M == 1 else (4 if M <= 4 else 8)
    params = mx.array([Kt, Nt, M], dtype=mx.uint32)
    fparams = mx.array([float(unit), float(centre)], dtype=mx.float32)
    kern = _get_gemv_fp_kernel()
    (y_rot,) = kern(
        inputs=[streams, s_row.astype(mx.float32), x_rot.astype(mx.float32), params, fparams],
        template=_code_templates(code) + [("MAX_M", max_m)],
        grid=(Nt * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(M, N)],
        output_dtypes=[mx.float32],
    )
    return y_rot


def fitq2_rot128_a8_metal(x_in: "mx.array", sign_words: "mx.array") -> tuple["mx.array", "mx.array", "mx.array"]:
    """Fused sign_in + WHT-128 + normative block-128 dynamic A8 quantization in one simdgroup Metal launch."""
    M, K = int(x_in.shape[0]), int(x_in.shape[1])
    if K % 128 != 0:
        raise ValueError(f"fitq2_rot128_a8_metal requires K % 128 == 0, got K={K}")
    n_blocks = K // 128
    params = mx.array([n_blocks], dtype=mx.uint32)
    kern = _get_rot128_a8_kernel()
    x_q, x_scale, x_bsum = kern(
        inputs=[x_in.astype(mx.float32), sign_words.astype(mx.uint32), params],
        grid=(n_blocks * 32, M, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(M, K), (M, n_blocks), (M, n_blocks)],
        output_dtypes=[mx.int8, mx.float32, mx.int32],
    )
    return x_q, x_scale, x_bsum


def fitq2_unrot128_out_metal(y_rot: "mx.array", out_sign_words: "mx.array") -> "mx.array":
    """Fused WHT-128 + out_signs output unrotation in one simdgroup Metal launch."""
    M, N = int(y_rot.shape[0]), int(y_rot.shape[1])
    if N % 128 != 0:
        raise ValueError(f"fitq2_unrot128_out_metal requires N % 128 == 0, got N={N}")
    n_blocks = N // 128
    params = mx.array([n_blocks], dtype=mx.uint32)
    kern = _get_unrot128_out_kernel()
    (y_out,) = kern(
        inputs=[y_rot.astype(mx.float32), out_sign_words.astype(mx.uint32), params],
        grid=(n_blocks * 32, M, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(M, N)],
        output_dtypes=[mx.float32],
    )
    return y_out


def fitq2_gather_gemv_a8_metal(
    streams: "mx.array",
    s_row: "mx.array",
    units: "mx.array",
    x_q: "mx.array",
    x_scale: "mx.array",
    weighted_sum_a: "mx.array",
    token_ids: "mx.array",
    expert_ids: "mx.array",
    code: str,
    a8_block_size: int = 128,
) -> "mx.array":
    """MoE Gathered-Expert Fused Decode + A8 GEMV for a FITQ 2.0 code group.

    Args:
      streams: `[E_g, Kt, Nt, W]` uint32 packed streams for all experts sharing `code`.
      s_row: `[E_g, N]` float32 per-expert row scales.
      units: `[E_g]` float32 per-expert code units.
      x_q: `[M, K]` int8 rotated block-quantized activations.
      x_scale: `[M, K // a8_block_size]` float32.
      weighted_sum_a: `[M]` float32 precomputed `sum_b(x_scale[m,b] * x_bsum[m,b])`.
      token_ids: `[P]` uint32 mapping each active work-item `p` -> token row `m`.
      expert_ids: `[P]` uint32 mapping each active work-item `p` -> local expert `e` in `0..E_g-1`.
    Returns:
      `y_rot [P, N]` float32 (before output unrotation).
    """
    _Eg, Kt, Nt, _W = (int(x) for x in streams.shape)
    P = int(expert_ids.shape[0])
    K = int(x_q.shape[1])
    if K != Kt * 16:
        raise ValueError(f"K mismatch: x_q has {K}, streams has {Kt * 16}")
    N = Nt * 16
    a8_shift = int(math.log2(a8_block_size))
    n_blocks = K // a8_block_size
    centre = FITQ2_CODE_SPEC[code][10]
    params = mx.array([Kt, Nt, P, a8_shift, n_blocks], dtype=mx.uint32)
    fparams = mx.array([float(centre)], dtype=mx.float32)
    kern = _get_gather_gemv_a8_kernel()
    (y_rot,) = kern(
        inputs=[
            streams,
            s_row.astype(mx.float32),
            units.astype(mx.float32),
            x_q.astype(mx.int8),
            x_scale.astype(mx.float32),
            weighted_sum_a.astype(mx.float32),
            token_ids.astype(mx.uint32),
            expert_ids.astype(mx.uint32),
            params,
            fparams,
        ],
        template=_code_templates(code),
        grid=(Nt * 128, P, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(P, N)],
        output_dtypes=[mx.float32],
    )
    return y_rot


def fitq2_gather_gemv_fp_metal(
    streams: "mx.array",
    s_row: "mx.array",
    units: "mx.array",
    x_rot: "mx.array",
    token_ids: "mx.array",
    expert_ids: "mx.array",
    code: str,
) -> "mx.array":
    """MoE Gathered-Expert Fused Decode + FP32 GEMV for a FITQ 2.0 code group (A16/FP32)."""
    _Eg, Kt, Nt, _W = (int(x) for x in streams.shape)
    P = int(expert_ids.shape[0])
    N = Nt * 16
    centre = FITQ2_CODE_SPEC[code][10]
    params = mx.array([Kt, Nt, P], dtype=mx.uint32)
    fparams = mx.array([float(centre)], dtype=mx.float32)
    kern = _get_gather_gemv_fp_kernel()
    (y_rot,) = kern(
        inputs=[
            streams,
            s_row.astype(mx.float32),
            units.astype(mx.float32),
            x_rot.astype(mx.float32),
            token_ids.astype(mx.uint32),
            expert_ids.astype(mx.uint32),
            params,
            fparams,
        ],
        template=_code_templates(code),
        grid=(Nt * 128, P, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(P, N)],
        output_dtypes=[mx.float32],
    )
    return y_rot


def fitq2_unrot128_gather_out_metal(
    y_rot: "mx.array",
    out_sign_words: "mx.array",
    expert_ids: "mx.array",
) -> "mx.array":
    """Fused WHT-128 + per-expert out_signs unrotation for gathered MoE outputs `[P, N]`."""
    P, N = int(y_rot.shape[0]), int(y_rot.shape[1])
    if N % 128 != 0:
        raise ValueError(f"fitq2_unrot128_gather_out_metal requires N % 128 == 0, got N={N}")
    n_blocks = N // 128
    params = mx.array([n_blocks], dtype=mx.uint32)
    kern = _get_unrot128_gather_out_kernel()
    (y_out,) = kern(
        inputs=[y_rot.astype(mx.float32), out_sign_words.astype(mx.uint32), expert_ids.astype(mx.uint32), params],
        grid=(n_blocks * 32, P, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(P, N)],
        output_dtypes=[mx.float32],
    )
    return y_out


# ---- Pure MLX helpers (used for non-128 rotations or NUEMAC_FITQ2_METAL=0 fallback) ----

def fitq2_fwht_mlx(x: "mx.array", block_size: int) -> "mx.array":
    """Normalized Sylvester Walsh-Hadamard transform H_b / sqrt(b) along the last axis in MLX."""
    if block_size <= 1:
        return x
    orig_shape = x.shape
    d = int(orig_shape[-1])
    y = x.astype(mx.float32).reshape(-1, d // block_size, block_size)
    h = 1
    while h < block_size:
        y = y.reshape(-1, d // block_size, block_size // (2 * h), 2, h)
        a = y[..., 0, :]
        c = y[..., 1, :]
        y = mx.stack([a + c, a - c], axis=-2)
        h *= 2
    return y.reshape(orig_shape) * (1.0 / math.sqrt(block_size))


def fitq2_a8_quantize_mlx(x_rot: "mx.array", block_size: int = 128) -> tuple["mx.array", "mx.array", "mx.array"]:
    """Normative FORMAT.md §4 block-dynamic INT8 activation quantization in MLX (ties-to-even)."""
    xr = x_rot.astype(mx.float32)
    M, K = int(xr.shape[0]), int(xr.shape[1])
    nb = K // block_size
    xb = xr.reshape(M, nb, block_size)
    amax = mx.maximum(mx.max(mx.abs(xb), axis=-1), mx.array(1e-8, dtype=mx.float32))
    s_inv = mx.array(127.0, dtype=mx.float32) / amax
    scaled = xb * s_inv[:, :, None]
    q = mx.clip(mx.round(scaled), -127.0, 127.0).astype(mx.int8)
    scale = amax / mx.array(127.0, dtype=mx.float32)
    bsum = mx.sum(q.astype(mx.int32), axis=-1)
    return q.reshape(M, K), scale, bsum
