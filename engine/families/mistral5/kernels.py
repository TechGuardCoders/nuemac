"""Tech Guard Nuemac v3.1 custom Metal kernels for Mistral 5 Nano (`mistral_large5`).

1. `affine3_w2_weighted_sum`: Fused 3-bit affine (gs=64) routed expert w2 down-projection +
   top-10 routing-weight reduction in a single Metal launch (5 simdgroups x 32 lanes = 160 threads,
   R_PER_TG=2 output rows/TG). Eliminates 28 extra kernel launches + [M, 10, 768] intermediate
   write/read traffic per decode step on Tech Guard's `oQ3.5e` build (1.34x-1.88x faster at M=2..12).
2. Optimal `lm_head` dispatch: caps `affine_decode_head` at M <= 8 on M4 Max so M=9..12 uses the
   faster tiled MLX `quantized_matmul` (1.45x faster at M=10..12), plus optional runtime 6-bit
   `lm_head` re-quantization (`--head-bits 6`, -25% lm_head bandwidth across all M=1..12).
"""
from __future__ import annotations

import logging
import mlx.core as mx
import mlx.nn as nn

log = logging.getLogger("nuemac")

_AFFINE3_W2_HEADER = r"""
inline void tg_unpack_bf16x8(uint4 u, thread float4 &a0, thread float4 &a1) {
    a0 = float4(
        float(as_type<bfloat2>(u.x).x), float(as_type<bfloat2>(u.x).y),
        float(as_type<bfloat2>(u.y).x), float(as_type<bfloat2>(u.y).y)
    );
    a1 = float4(
        float(as_type<bfloat2>(u.z).x), float(as_type<bfloat2>(u.z).y),
        float(as_type<bfloat2>(u.w).x), float(as_type<bfloat2>(u.w).y)
    );
}
inline float tg_dot32_u3(
    uint w0, uint w1, uint w2,
    float4 a0, float4 a1, float4 a2, float4 a3,
    float4 a4, float4 a5, float4 a6, float4 a7
) {
    float4 d0 = float4(float((w0 >>  0) & 7u), float((w0 >>  3) & 7u), float((w0 >>  6) & 7u), float((w0 >>  9) & 7u));
    float4 d1 = float4(float((w0 >> 12) & 7u), float((w0 >> 15) & 7u), float((w0 >> 18) & 7u), float((w0 >> 21) & 7u));
    float4 d2 = float4(float((w0 >> 24) & 7u), float((w0 >> 27) & 7u), float(((w0 >> 30) & 3u) | ((w1 & 1u) << 2)), float((w1 >>  1) & 7u));
    float4 d3 = float4(float((w1 >>  4) & 7u), float((w1 >>  7) & 7u), float((w1 >> 10) & 7u), float((w1 >> 13) & 7u));
    float4 d4 = float4(float((w1 >> 16) & 7u), float((w1 >> 19) & 7u), float((w1 >> 22) & 7u), float((w1 >> 25) & 7u));
    float4 d5 = float4(float((w1 >> 28) & 7u), float(((w1 >> 31) & 1u) | ((w2 & 3u) << 1)), float((w2 >>  2) & 7u), float((w2 >>  5) & 7u));
    float4 d6 = float4(float((w2 >>  8) & 7u), float((w2 >> 11) & 7u), float((w2 >> 14) & 7u), float((w2 >> 17) & 7u));
    float4 d7 = float4(float((w2 >> 20) & 7u), float((w2 >> 23) & 7u), float((w2 >> 26) & 7u), float((w2 >> 29) & 7u));
    return ((dot(a0, d0) + dot(a1, d1)) + (dot(a2, d2) + dot(a3, d3)))
         + ((dot(a4, d4) + dot(a5, d5)) + (dot(a6, d6) + dot(a7, d7)));
}
"""

_AFFINE3_W2_SRC = r"""
    constexpr uint K_SG = 5;
    constexpr uint K_PER_SG = 2;
    constexpr uint R_PER_TG = 2;

    const uint tid = thread_position_in_threadgroup.x;
    const uint tg_x = threadgroup_position_in_grid.x;
    const uint tok = threadgroup_position_in_grid.y;

    const uint sg = tid >> 5;
    const uint lane = tid & 31;
    const uint row_base = tg_x * R_PER_TG;

    float acc[R_PER_TG];
    #pragma unroll
    for (uint r = 0; r < R_PER_TG; ++r) acc[r] = 0.0f;

    const size_t idx_tok_base = size_t(tok) * 10;
    const uint k_start = sg * K_PER_SG;
    const uint k_end = k_start + K_PER_SG;

    for (uint k = k_start; k < k_end; ++k) {
        const uint expert = uint(indices[idx_tok_base + k]);
        const float rsc = float(scores[idx_tok_base + k]);
        const device uint4* hu4 = (const device uint4*)(h + (idx_tok_base + k) * 4096);
        const size_t exp_row_base = size_t(expert) * 768 + row_base;

        #pragma unroll
        for (uint gi = 0; gi < 2; ++gi) {
            const uint g = lane + gi * 32;
            float4 a0, a1, a2, a3, a4, a5, a6, a7;
            float4 b0, b1, b2, b3, b4, b5, b6, b7;
            tg_unpack_bf16x8(hu4[g * 8 + 0], a0, a1);
            tg_unpack_bf16x8(hu4[g * 8 + 1], a2, a3);
            tg_unpack_bf16x8(hu4[g * 8 + 2], a4, a5);
            tg_unpack_bf16x8(hu4[g * 8 + 3], a6, a7);
            tg_unpack_bf16x8(hu4[g * 8 + 4], b0, b1);
            tg_unpack_bf16x8(hu4[g * 8 + 5], b2, b3);
            tg_unpack_bf16x8(hu4[g * 8 + 6], b4, b5);
            tg_unpack_bf16x8(hu4[g * 8 + 7], b6, b7);

            float4 sa = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
            float4 sb = ((b0 + b1) + (b2 + b3)) + ((b4 + b5) + (b6 + b7));
            float4 sab = sa + sb;
            float sum_a = (sab.x + sab.y) + (sab.z + sab.w);

            #pragma unroll
            for (uint r = 0; r < R_PER_TG; ++r) {
                const size_t sb_idx = (exp_row_base + r) * 64 + g;
                const size_t w_base = sb_idx * 6;
                const uint w0 = weight[w_base + 0];
                const uint w1 = weight[w_base + 1];
                const uint w2 = weight[w_base + 2];
                const uint w3 = weight[w_base + 3];
                const uint w4 = weight[w_base + 4];
                const uint w5 = weight[w_base + 5];
                const float dp = tg_dot32_u3(w0, w1, w2, a0, a1, a2, a3, a4, a5, a6, a7)
                               + tg_dot32_u3(w3, w4, w5, b0, b1, b2, b3, b4, b5, b6, b7);
                const float sc = float(scales[sb_idx]);
                const float bi = float(biases[sb_idx]);
                acc[r] = fma(fma(dp, sc, sum_a * bi), rsc, acc[r]);
            }
        }
    }

    threadgroup float sg_partial[K_SG][R_PER_TG];
    #pragma unroll
    for (uint r = 0; r < R_PER_TG; ++r) {
        float sum_r = simd_sum(acc[r]);
        if (lane == 0) sg_partial[sg][r] = sum_r;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0 && lane < R_PER_TG) {
        float total = 0.0f;
        #pragma unroll
        for (uint s = 0; s < K_SG; ++s) total += sg_partial[s][lane];
        out[size_t(tok) * 768 + row_base + lane] = bfloat(total);
    }
"""

_KERNEL_A3_W2 = None


def affine3_w2_weighted_sum(
    h: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    indices: mx.array,
    scores: mx.array,
) -> mx.array:
    """Fused 3-bit affine (gs=64) w2 down-projection + weighted sum over top_k=10 experts."""
    global _KERNEL_A3_W2
    if _KERNEL_A3_W2 is None:
        _KERNEL_A3_W2 = mx.fast.metal_kernel(
            name="tg_ml5_affine3_w2_weighted_sum",
            input_names=["h", "weight", "scales", "biases", "indices", "scores"],
            output_names=["out"],
            source=_AFFINE3_W2_SRC,
            header=_AFFINE3_W2_HEADER,
        )
    b, t = indices.shape[:2]
    m = b * t
    return _KERNEL_A3_W2(
        inputs=[h, weight, scales, biases, indices, scores],
        grid=((768 // 2) * 160, m, 1),
        threadgroup=(160, 1, 1),
        output_shapes=[(b, t, 768)],
        output_dtypes=[mx.bfloat16],
    )[0]


def install_nuemac_fast_kernels(lm, head_bits: int = 8) -> None:
    """Install Nuemac v3.1 fused affine3 w2 MoE kernel and M4-optimal lm_head dispatch."""
    from omlx.patches import qwen35_verify_qmm
    from omlx.patches.mistral_large5 import language, moe
    from omlx.patches.mistral_large5.kernels import affine_decode_head, mxfp4_relu2, mxfp4_w2_weighted_sum
    from mlx_lm.models.switch_layers import QuantizedSwitchLinear

    if not getattr(moe, "_nuemac_affine3_w2_patched", False):
        _orig_experts_call = moe.SwitchClampedReLU2MLP.__call__

        def _fast_experts_call(self, x, indices, scores=None, weighted_sum=False):
            if (
                weighted_sum
                and not self.training
                and type(self.w1) is QuantizedSwitchLinear
                and type(self.w2) is QuantizedSwitchLinear
                and "bias" not in self.w1
                and "bias" not in self.w2
                and scores is not None
                and x.dtype == mx.bfloat16
                and not qwen35_verify_qmm.is_row_exact_armed()
            ):
                m = int(x.shape[0] * x.shape[1])
                w1, w2 = self.w1, self.w2
                if (
                    5 <= m <= 14
                    and (w1.group_size, w1.bits, w1.mode) == (32, 4, "mxfp4")
                    and (w2.group_size, w2.bits, w2.mode) == (64, 3, "affine")
                    and w1.weight.shape[1:] == (4096, 96)
                    and w2.weight.shape[1:] == (768, 384)
                    and indices.shape[-1] == 10
                ):
                    x_exp = mx.expand_dims(x, (-2, -3))
                    h = mxfp4_relu2(x_exp, w1.weight, w1.scales, indices, self.clamp_scale)
                    return affine3_w2_weighted_sum(h, w2.weight, w2.scales, w2.biases, indices, scores)
            return _orig_experts_call(self, x, indices, scores=scores, weighted_sum=weighted_sum)

        moe.SwitchClampedReLU2MLP.__call__ = _fast_experts_call
        moe._nuemac_affine3_w2_patched = True
        log.info("mistral5: installed Nuemac v3.1 fused affine3_w2_weighted_sum Metal kernel (M=5..14)")

    if not getattr(language, "_nuemac_lm_head_patched", False):
        _orig_proj = language.LanguageModel._project_logits

        def _fast_proj(self, h: mx.array) -> mx.array:
            if self.unemb_logits_in_fp32:
                h = h.astype(mx.float32)
            head = self.lm_head
            if (
                head is not None
                and not self.training
                and h.dtype == mx.float32
                and h.ndim == 3
                and h.shape[0] * h.shape[1] <= 8
                and h.shape[2] % 512 == 0
                and type(head) is nn.QuantizedLinear
                and head.mode == "affine"
                and head.bits == 8
                and head.group_size == 64
                and head.weight.shape[0] % 8 == 0
                and head.weight.shape[1] == h.shape[2] // 4
                and head.scales.shape == (head.weight.shape[0], h.shape[2] // 64)
                and head.biases.shape == head.scales.shape
                and head.weight.dtype == mx.uint32
                and head.scales.dtype == head.biases.dtype == mx.bfloat16
                and "bias" not in head
                and mx.default_device() == mx.gpu
                and not qwen35_verify_qmm.is_row_exact_armed()
            ):
                out = affine_decode_head(
                    h.reshape(1, -1, h.shape[2]), head.weight, head.scales, head.biases
                )
                return out.reshape(*h.shape[:2], -1)
            if head is not None:
                return head(h)
            return self.model.embed_tokens.as_linear(h)

        language.LanguageModel._project_logits = _fast_proj
        language._nuemac_lm_head_patched = True
        log.info("mistral5: installed M4-optimal lm_head dispatch (affine_decode_head M<=8, tiled qmm M>=9)")

    if head_bits in (4, 6) and getattr(lm, "lm_head", None) is not None:
        head = lm.lm_head
        if type(head) is nn.QuantizedLinear and head.bits > head_bits:
            w_fp = mx.dequantize(
                head.weight, head.scales, head.biases,
                group_size=head.group_size, bits=head.bits, mode=head.mode,
            ).astype(mx.bfloat16)
            wq, sc, bi = mx.quantize(w_fp, group_size=64, bits=head_bits, mode="affine")
            mx.eval(wq, sc, bi)
            del w_fp
            head.weight = wq
            head.scales = sc
            head.biases = bi
            head.bits = head_bits
            head.group_size = 64
            head.mode = "affine"
            mx.clear_cache()
            log.info("mistral5: re-quantized runtime lm_head to %d-bit affine (gs=64)", head_bits)
