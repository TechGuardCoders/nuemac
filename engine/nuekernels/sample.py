"""Fused sampling: temperature, top-p, min-p and top-k for every row of a decode step in one Metal launch.

mlx-lm's sampler chain sorts the whole vocabulary for top-p and runs per request: on Qwen4-35B-A3B (248,320 tokens,
M4 Max) 0.86 ms for one row with top-p and 1.1-2.5 ms for 8 rows, against a 9.8 ms decode step. This kernel gives
each row one threadgroup and finds the cut-offs by radix selection on the logits' bits (4 bits a pass, register
buckets, no shared atomics) instead of sorting.

Same filters as mlx_lm.sample_utils.make_sampler, in its order and on the same inputs (raw logits):
  top-p  keep the tokens whose untempered probability mass strictly above them is < top_p of the total (ties at the
         cut-off value are all kept, as mlx-lm's threshold compare does)
  min-p  keep logits >= max + log(min_p)
  top-k  keep the k largest (ties at the k-th value are all kept; mlx-lm's argpartition keeps exactly k)
then draws from softmax(kept / temp). temp <= 0 is greedy (argmax, lowest index on ties, like mx.argmax).
The draw uses its own uniform per row, so for one seed the tokens differ from mlx-lm's Gumbel draw; the
distribution is the same."""
import os

import mlx.core as mx

_SOURCE = r"""
    const uint NT = 1024;
    uint row = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int Vn = logits_shape[1];
    device const T* x = logits + (size_t)row * (size_t)Vn;
    float temp = params[row * 4 + 0];
    float top_p = params[row * 4 + 1];
    float min_p = params[row * 4 + 2];
    float u = params[row * 4 + 3];
    int top_k = topk[row];

    threadgroup float sh_f[32];
    threadgroup int sh_i[32];
    threadgroup float red[32 * 16];
    threadgroup float red2[16];
    threadgroup uint redc[32 * 16];
    threadgroup uint sh_u[4];
    threadgroup float sh_a[2];

    // ---- max and argmax (lowest index on ties) ----
    float best = -INFINITY;
    int bidx = 0x7fffffff;
    for (int i = tid; i < Vn; i += NT) {
        float v = float(x[i]);
        if (v > best) { best = v; bidx = i; }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(best, off);
        int oi = simd_shuffle_down(bidx, off);
        if (ov > best || (ov == best && oi < bidx)) { best = ov; bidx = oi; }
    }
    if (lane == 0) { sh_f[sg] = best; sh_i[sg] = bidx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        best = sh_f[lane]; bidx = sh_i[lane];
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_down(best, off);
            int oi = simd_shuffle_down(bidx, off);
            if (ov > best || (ov == best && oi < bidx)) { best = ov; bidx = oi; }
        }
        if (lane == 0) { sh_f[0] = best; sh_i[0] = bidx; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mxv = sh_f[0];
    int amax = sh_i[0];
    if (temp <= 0.0f) {
        if (tid == 0) { out[row] = amax; thr_out[row] = 0xffffffffu; }
        return;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint thr = 0u;
    if (min_p > 0.0f) {
        float vm = float(T(mxv + log(min_p)));   // mlx-lm forms this cut-off in the logits' dtype
        thr = max(thr, sortkey(vm));
    }

    // Radix selection, 4 key bits a pass: each thread sums its tokens into 16 register buckets (no shared atomics,
    // so no contention when most tokens share a bucket), then simd and threadgroup reductions.
    // ---- top-p: largest key v with mass(key >= v) >= top_p * Z (untempered, over all tokens) ----
    if (top_p > 0.0f && top_p < 1.0f) {
        if (tid == 0) { sh_a[0] = 0.0f; sh_a[1] = 0.0f; sh_u[0] = 0u; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int pass = 0; pass < PASSES; pass++) {
            uint shift = 28u - 4u * uint(pass);
            uint prefix = sh_u[0];
            uint mask = pass == 0 ? 0u : (0xffffffffu << (shift + 4u));
            float acc[16];
            for (int j = 0; j < 16; j++) acc[j] = 0.0f;
            for (int i = tid; i < Vn; i += NT) {
                float v = float(x[i]);
                uint k = sortkey(v);
                if ((k & mask) == (prefix & mask)) {
                    uint d = (k >> shift) & 15u;
                    float w = exp(v - mxv);
                    for (int j = 0; j < 16; j++) acc[j] += (d == uint(j)) ? w : 0.0f;
                }
            }
            for (int j = 0; j < 16; j++) {
                float r = simd_sum(acc[j]);
                if (lane == 0) red[sg * 16 + j] = r;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 16) {
                float r = 0.0f;
                for (int g = 0; g < 32; g++) r += red[g * 16 + tid];
                red2[tid] = r;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                if (pass == 0) {                      // pass 0 covers every token: its buckets sum to Z
                    float zz = 0.0f;
                    for (int d = 0; d < 16; d++) zz += red2[d];
                    sh_a[0] = top_p * zz;
                }
                float target = sh_a[0];
                float above = sh_a[1];
                int pick = -1, lowest = -1;
                for (int d = 15; d >= 0; d--) {
                    float h = red2[d];
                    if (h > 0.0f) lowest = d;
                    if (h > 0.0f && above + h >= target) { pick = d; break; }
                    above += h;
                }
                if (pick < 0) {                       // rounding left the target above this prefix's mass: keep it all
                    pick = max(lowest, 0);
                    above = sh_a[1];
                    for (int d = 15; d > pick; d--) above += red2[d];
                }
                sh_a[1] = above;
                sh_u[0] = prefix | (uint(pick) << shift);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        thr = max(thr, sh_u[0]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // ---- top-k: largest key v with count(key >= v) >= k ----
    if (top_k > 0 && top_k < Vn) {
        if (tid == 0) { sh_u[1] = 0u; sh_u[2] = 0u; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int pass = 0; pass < PASSES; pass++) {
            uint shift = 28u - 4u * uint(pass);
            uint prefix = sh_u[1];
            uint mask = pass == 0 ? 0u : (0xffffffffu << (shift + 4u));
            uint acc[16];
            for (int j = 0; j < 16; j++) acc[j] = 0u;
            for (int i = tid; i < Vn; i += NT) {
                uint k = sortkey(float(x[i]));
                if ((k & mask) == (prefix & mask)) {
                    uint d = (k >> shift) & 15u;
                    for (int j = 0; j < 16; j++) acc[j] += (d == uint(j)) ? 1u : 0u;
                }
            }
            for (int j = 0; j < 16; j++) {
                uint r = simd_sum(acc[j]);
                if (lane == 0) redc[sg * 16 + j] = r;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                uint above = sh_u[2];
                int pick = 0;
                for (int d = 15; d >= 0; d--) {
                    uint h = 0u;
                    for (int g = 0; g < 32; g++) h += redc[g * 16 + d];
                    if (above + h >= uint(top_k)) { pick = d; break; }
                    above += h;
                }
                sh_u[2] = above;
                sh_u[1] = prefix | (uint(pick) << shift);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        thr = max(thr, sh_u[1]);
    }

    // ---- draw from softmax(kept / temp), in index order ----
    float inv_t = 1.0f / temp;
    int chunk = (Vn + int(NT) - 1) / int(NT);
    int lo = int(tid) * chunk;
    int hi = min(lo + chunk, Vn);
    float s = 0.0f;
    for (int i = lo; i < hi; i++) {
        float v = float(x[i]);
        if (sortkey(v) >= thr) s += exp((v - mxv) * inv_t);
    }
    float excl = simd_prefix_exclusive_sum(s);
    float sgtot = simd_sum(s);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) sh_f[sg] = sgtot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float t = sh_f[lane];
        float e = simd_prefix_exclusive_sum(t);
        float tot = simd_sum(t);
        sh_f[lane] = e;
        if (lane == 0) sh_a[0] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    excl += sh_f[sg];
    float target = u * sh_a[0];
    if (tid == 0) { out[row] = amax; thr_out[row] = thr; }
    threadgroup_barrier(mem_flags::mem_device);
    if (s > 0.0f && target >= excl && target < excl + s) {
        float c = excl;
        int pick = -1;
        for (int i = lo; i < hi; i++) {
            float v = float(x[i]);
            if (sortkey(v) >= thr) {
                pick = i;
                c += exp((v - mxv) * inv_t);
                if (c > target) break;
            }
        }
        if (pick >= 0) out[row] = pick;
    }
"""

_HEADER = r"""
// sortable key of a float: a larger float gives a larger uint
inline uint sortkey(float v) {
    uint b = as_type<uint>(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
"""

_KERNEL = None


def _kernel():
    global _KERNEL
    if _KERNEL is None:
        _KERNEL = mx.fast.metal_kernel(
            name="nuemac_sample_rows",
            input_names=["logits", "params", "topk"],
            output_names=["out", "thr_out"],
            source=_SOURCE,
            header=_HEADER,
            ensure_row_contiguous=True,
        )
    return _KERNEL


def sample_rows(logits, temp, top_p=None, min_p=None, top_k=None, u=None, return_threshold=False):
    """One token per row of `logits` [B, V]. temp/top_p/min_p/top_k: a number for every row, or a list of B
    (top_p >= 1 or <= 0, min_p <= 0, top_k <= 0 turn a filter off). Returns int32 [B] (and the uint32 key cut-off
    per row when return_threshold)."""
    if logits.ndim != 2:
        logits = logits.reshape(-1, logits.shape[-1])
    B = logits.shape[0]

    def per_row(v, default):
        v = default if v is None else v
        return list(v) if isinstance(v, (list, tuple)) else [v] * B

    t, p, m, k = per_row(temp, 0.0), per_row(top_p, 1.0), per_row(min_p, 0.0), per_row(top_k, 0)
    if u is None:
        u = mx.random.uniform(shape=(B,), dtype=mx.float32)
    params = mx.stack([mx.array(t, dtype=mx.float32), mx.array(p, dtype=mx.float32),
                       mx.array(m, dtype=mx.float32), u.astype(mx.float32)], axis=1)
    if logits.dtype not in (mx.bfloat16, mx.float16, mx.float32):
        logits = logits.astype(mx.float32)
    passes = 4 if logits.dtype == mx.bfloat16 else 8     # 4 bits a pass; bf16 -> f32 leaves the low 16 zero
    tok, thr = _kernel()(
        inputs=[logits, params, mx.array(k, dtype=mx.int32)],
        template=[("T", logits.dtype), ("PASSES", passes)],
        grid=(1024 * B, 1, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[(B,), (B,)],
        output_dtypes=[mx.int32, mx.uint32],
    )
    return (tok, thr) if return_threshold else tok


_OK = None


def available():
    """Whether the kernel compiles and runs here (checked once, on a small input)."""
    global _OK
    if _OK is None and os.environ.get("NUEMAC_SAMPLE_KERNEL") == "0":
        _OK = False                           # off by request: mlx-lm's sampler chain
    if _OK is None:
        try:
            x = mx.array([[0.0, 3.0, 1.0, 2.0] * 64], dtype=mx.float32)
            t = sample_rows(x, 0.7, 0.9, 0.0, 2)
            mx.eval(t)
            _OK = 0 <= int(t.item()) < x.shape[1]
        except Exception:  # noqa: BLE001  no Metal, or a compiler that rejects it: the caller falls back
            _OK = False
    return _OK


class Sampler:
    """A request's sampling settings, callable on its logits [R, V] -> tokens [R] (one draw per row). Same settings
    as mlx_lm.sample_utils.make_sampler(temp, top_p, min_p, top_k); temp <= 0 is greedy."""

    def __init__(self, temp=0.0, top_p=1.0, min_p=0.0, top_k=0):
        self.temp, self.top_p, self.min_p, self.top_k = float(temp), float(top_p), float(min_p), int(top_k)
        self.greedy = self.temp <= 0

    def __call__(self, logits):
        logits = logits.reshape(-1, logits.shape[-1])
        if self.greedy:
            return mx.argmax(logits, axis=-1)
        return sample_rows(logits, self.temp, self.top_p, self.min_p, self.top_k)


# Fused filtered-probability evaluation for speculative rejection sampling:
# Applies the exact same top-p / min-p / top-k radix cut-off as _SOURCE, then returns
# (prob_at_tok, mxv, thr_u32, Z) for each row without materializing a [B, V] FP32 tensor.
_EVAL_PROB_SRC = r"""
    const uint NT = 1024;
    uint row = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int Vn = logits_shape[1];
    device const T* x = logits + (size_t)row * (size_t)Vn;
    float temp = params[row * 4 + 0];
    float top_p = params[row * 4 + 1];
    float min_p = params[row * 4 + 2];
    int top_k = topk[row];
    int tok = tok_ids[row];

    threadgroup float sh_f[32];
    threadgroup int sh_i[32];
    threadgroup float red[32 * 16];
    threadgroup float red2[16];
    threadgroup uint redc[32 * 16];
    threadgroup uint sh_u[4];
    threadgroup float sh_a[2];

    float best = -INFINITY;
    int bidx = 0x7fffffff;
    for (int i = tid; i < Vn; i += NT) {
        float v = float(x[i]);
        if (v > best) { best = v; bidx = i; }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(best, off);
        int oi = simd_shuffle_down(bidx, off);
        if (ov > best || (ov == best && oi < bidx)) { best = ov; bidx = oi; }
    }
    if (lane == 0) { sh_f[sg] = best; sh_i[sg] = bidx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        best = sh_f[lane]; bidx = sh_i[lane];
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_down(best, off);
            int oi = simd_shuffle_down(bidx, off);
            if (ov > best || (ov == best && oi < bidx)) { best = ov; bidx = oi; }
        }
        if (lane == 0) { sh_f[0] = best; sh_i[0] = bidx; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mxv = sh_f[0];
    int amax = sh_i[0];
    if (temp <= 0.0f) {
        if (tid == 0) {
            prob_out[row] = (tok == amax) ? 1.0f : 0.0f;
            mxv_out[row] = mxv;
            thr_out[row] = 0xffffffffu;
            z_out[row] = 1.0f;
            amax_out[row] = amax;
        }
        return;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint thr = 0u;
    if (min_p > 0.0f) {
        float vm = float(T(mxv + log(min_p)));
        thr = max(thr, sortkey(vm));
    }
    if (top_p > 0.0f && top_p < 1.0f) {
        if (tid == 0) { sh_a[0] = 0.0f; sh_a[1] = 0.0f; sh_u[0] = 0u; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int pass = 0; pass < PASSES; pass++) {
            uint shift = 28u - 4u * uint(pass);
            uint prefix = sh_u[0];
            uint mask = pass == 0 ? 0u : (0xffffffffu << (shift + 4u));
            float acc[16];
            for (int j = 0; j < 16; j++) acc[j] = 0.0f;
            for (int i = tid; i < Vn; i += NT) {
                float v = float(x[i]);
                uint k = sortkey(v);
                if ((k & mask) == (prefix & mask)) {
                    uint d = (k >> shift) & 15u;
                    float w = exp(v - mxv);
                    for (int j = 0; j < 16; j++) acc[j] += (d == uint(j)) ? w : 0.0f;
                }
            }
            for (int j = 0; j < 16; j++) {
                float r = simd_sum(acc[j]);
                if (lane == 0) red[sg * 16 + j] = r;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 16) {
                float r = 0.0f;
                for (int g = 0; g < 32; g++) r += red[g * 16 + tid];
                red2[tid] = r;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                if (pass == 0) {
                    float zz = 0.0f;
                    for (int d = 0; d < 16; d++) zz += red2[d];
                    sh_a[0] = top_p * zz;
                }
                float target = sh_a[0], above = sh_a[1];
                int pick = -1, lowest = -1;
                for (int d = 15; d >= 0; d--) {
                    float h = red2[d];
                    if (h > 0.0f) lowest = d;
                    if (h > 0.0f && above + h >= target) { pick = d; break; }
                    above += h;
                }
                if (pick < 0) {
                    pick = max(lowest, 0);
                    above = sh_a[1];
                    for (int d = 15; d > pick; d--) above += red2[d];
                }
                sh_a[1] = above;
                sh_u[0] = prefix | (uint(pick) << shift);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        thr = max(thr, sh_u[0]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (top_k > 0 && top_k < Vn) {
        if (tid == 0) { sh_u[1] = 0u; sh_u[2] = 0u; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int pass = 0; pass < PASSES; pass++) {
            uint shift = 28u - 4u * uint(pass);
            uint prefix = sh_u[1];
            uint mask = pass == 0 ? 0u : (0xffffffffu << (shift + 4u));
            uint acc[16];
            for (int j = 0; j < 16; j++) acc[j] = 0u;
            for (int i = tid; i < Vn; i += NT) {
                uint k = sortkey(float(x[i]));
                if ((k & mask) == (prefix & mask)) {
                    uint d = (k >> shift) & 15u;
                    for (int j = 0; j < 16; j++) acc[j] += (d == uint(j)) ? 1u : 0u;
                }
            }
            for (int j = 0; j < 16; j++) {
                uint r = simd_sum(acc[j]);
                if (lane == 0) redc[sg * 16 + j] = r;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                uint above = sh_u[2];
                int pick = 0;
                for (int d = 15; d >= 0; d--) {
                    uint h = 0u;
                    for (int g = 0; g < 32; g++) h += redc[g * 16 + d];
                    if (above + h >= uint(top_k)) { pick = d; break; }
                    above += h;
                }
                sh_u[2] = above;
                sh_u[1] = prefix | (uint(pick) << shift);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        thr = max(thr, sh_u[1]);
    }
    float inv_t = 1.0f / temp;
    float s = 0.0f;
    for (int i = tid; i < Vn; i += NT) {
        float v = float(x[i]);
        if (sortkey(v) >= thr) s += exp((v - mxv) * inv_t);
    }
    float sgtot = simd_sum(s);
    if (lane == 0) sh_f[sg] = sgtot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float tot = simd_sum(sh_f[lane]);
        if (lane == 0) {
            float vt = (tok >= 0 && tok < Vn) ? float(x[tok]) : -INFINITY;
            float pt = (tok >= 0 && tok < Vn && sortkey(vt) >= thr && tot > 0.0f)
                ? exp((vt - mxv) * inv_t) / tot : 0.0f;
            prob_out[row] = pt;
            mxv_out[row] = mxv;
            thr_out[row] = thr;
            z_out[row] = tot;
            amax_out[row] = amax;
        }
    }
"""

# Fused residual draw from normalize(max(0, p - q)) where q has sparse support on QK=16 tokens.
_RESIDUAL_SPARSE_SRC = r"""
    const uint NT = 1024;
    uint row = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int Vn = logits_shape[1];
    device const T* x = logits + (size_t)row * (size_t)Vn;
    float mxv = meta[row * 4 + 0];
    float z = meta[row * 4 + 1];
    float inv_t = meta[row * 4 + 2];
    float u = meta[row * 4 + 3];
    uint thr = thr_in[row];

    threadgroup int qid[16];
    threadgroup float qp[16];
    threadgroup float sh_f[32];
    threadgroup float sh_tot[1];
    if (tid < 16) {
        qid[tid] = q_ids[row * 16 + tid];
        qp[tid] = q_probs[row * 16 + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
    int chunk = (Vn + int(NT) - 1) / int(NT);
    int lo = int(tid) * chunk;
    int hi = min(lo + chunk, Vn);
    float s = 0.0f;
    for (int i = lo; i < hi; i++) {
        float v = float(x[i]);
        if (sortkey(v) >= thr) {
            float pv = exp((v - mxv) * inv_t) * inv_z;
            float qv = 0.0f;
            for (int j = 0; j < 16; j++) {
                if (qid[j] == i) { qv += qp[j]; }
            }
            float rv = pv - qv;
            if (rv > 0.0f) s += rv;
        }
    }
    float excl = simd_prefix_exclusive_sum(s);
    float sgtot = simd_sum(s);
    if (lane == 0) sh_f[sg] = sgtot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float t = sh_f[lane];
        float e = simd_prefix_exclusive_sum(t);
        float tot = simd_sum(t);
        sh_f[lane] = e;
        if (lane == 0) sh_tot[0] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    excl += sh_f[sg];
    float target = u * sh_tot[0];
    if (tid == 0) out[row] = fallback_tok[row];
    threadgroup_barrier(mem_flags::mem_device);
    if (s > 0.0f && target >= excl && target < excl + s) {
        float c = excl;
        int pick = -1;
        for (int i = lo; i < hi; i++) {
            float v = float(x[i]);
            if (sortkey(v) >= thr) {
                float pv = exp((v - mxv) * inv_t) * inv_z;
                float qv = 0.0f;
                for (int j = 0; j < 16; j++) {
                    if (qid[j] == i) { qv += qp[j]; }
                }
                float rv = pv - qv;
                if (rv > 0.0f) {
                    pick = i;
                    c += rv;
                    if (c > target) break;
                }
            }
        }
        if (pick >= 0) out[row] = pick;
    }
"""

_EVAL_PROB_KERNEL = None
_RESIDUAL_KERNEL = None


def eval_filtered_prob(logits, tok_ids, temp, top_p=None, min_p=None, top_k=None):
    """Evaluate exact filtered target probability p(tok_ids[r]) for every row r of `logits` [B, V].

    Returns (p_tok [B] f32, mxv [B] f32, thr [B] u32, Z [B] f32, amax [B] i32).
    """
    global _EVAL_PROB_KERNEL
    if _EVAL_PROB_KERNEL is None:
        _EVAL_PROB_KERNEL = mx.fast.metal_kernel(
            name="nuemac_eval_filtered_prob",
            input_names=["logits", "params", "topk", "tok_ids"],
            output_names=["prob_out", "mxv_out", "thr_out", "z_out", "amax_out"],
            source=_EVAL_PROB_SRC,
            header=_HEADER,
            ensure_row_contiguous=True,
        )
    if logits.ndim != 2:
        logits = logits.reshape(-1, logits.shape[-1])
    B = logits.shape[0]

    def per_row(v, default):
        v = default if v is None else v
        return list(v) if isinstance(v, (list, tuple)) else [v] * B

    t, p, m, k = per_row(temp, 0.0), per_row(top_p, 1.0), per_row(min_p, 0.0), per_row(top_k, 0)
    params = mx.stack([mx.array(t, dtype=mx.float32), mx.array(p, dtype=mx.float32),
                       mx.array(m, dtype=mx.float32), mx.zeros((B,), dtype=mx.float32)], axis=1)
    if logits.dtype not in (mx.bfloat16, mx.float16, mx.float32):
        logits = logits.astype(mx.float32)
    passes = 4 if logits.dtype == mx.bfloat16 else 8
    tids = tok_ids.astype(mx.int32) if isinstance(tok_ids, mx.array) else mx.array(tok_ids, dtype=mx.int32)
    return _EVAL_PROB_KERNEL(
        inputs=[logits, params, mx.array(k, dtype=mx.int32), tids],
        template=[("T", logits.dtype), ("PASSES", passes)],
        grid=(1024 * B, 1, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[(B,), (B,), (B,), (B,), (B,)],
        output_dtypes=[mx.float32, mx.float32, mx.uint32, mx.float32, mx.int32],
    )


def sample_residual_sparse_q(logits, mxv, thr, z, temp, u_draw, q_ids, q_probs, fallback_tok):
    """Draw from normalize(max(0, p - q)) for B rejected rows where q has sparse support on 16 tokens."""
    global _RESIDUAL_KERNEL
    if _RESIDUAL_KERNEL is None:
        _RESIDUAL_KERNEL = mx.fast.metal_kernel(
            name="nuemac_sample_residual_sparse_q",
            input_names=["logits", "meta", "thr_in", "q_ids", "q_probs", "fallback_tok"],
            output_names=["out"],
            source=_RESIDUAL_SPARSE_SRC,
            header=_HEADER,
            ensure_row_contiguous=True,
        )
    if logits.ndim != 2:
        logits = logits.reshape(-1, logits.shape[-1])
    B = logits.shape[0]
    if logits.dtype not in (mx.bfloat16, mx.float16, mx.float32):
        logits = logits.astype(mx.float32)
    inv_t = mx.array([1.0 / max(float(tv), 1e-6) for tv in temp], dtype=mx.float32)
    meta = mx.stack([mxv.astype(mx.float32), z.astype(mx.float32), inv_t, u_draw.astype(mx.float32)], axis=1)
    out, = _RESIDUAL_KERNEL(
        inputs=[logits, meta, thr.astype(mx.uint32), q_ids.astype(mx.int32),
                q_probs.astype(mx.float32), fallback_tok.astype(mx.int32)],
        template=[("T", logits.dtype)],
        grid=(1024 * B, 1, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[(B,)],
        output_dtypes=[mx.int32],
    )
    return out


# Fast top-16 selection per row of logits [B, V] using 4-bit radix selection (same as _SOURCE top-k)
# followed by atomic collection into [B, 16] IDs and FP32 values. Replaces slow full-vocab mx.argpartition
# in DFlash2 draft_batch (~9.4 ms -> ~0.8 ms at 112 x 248,320 on M4 Max).
_TOP16_SRC = r"""
    const uint NT = 1024;
    uint row = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int Vn = logits_shape[1];
    device const T* x = logits + (size_t)row * (size_t)Vn;

    threadgroup uint redc[32 * 16];
    threadgroup uint sh_u[4];
    threadgroup atomic_uint out_cnt;
    threadgroup int sh_ids[16];
    threadgroup float sh_vals[16];

    if (tid == 0) { sh_u[1] = 0u; sh_u[2] = 0u; atomic_store_explicit(&out_cnt, 0u, memory_order_relaxed); }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Find 16th-largest sortable key via 4-bit radix selection (4 passes for bf16, 8 for fp32)
    for (int pass = 0; pass < PASSES; pass++) {
        uint shift = 28u - 4u * uint(pass);
        uint prefix = sh_u[1];
        uint mask = pass == 0 ? 0u : (0xffffffffu << (shift + 4u));
        uint acc[16];
        for (int j = 0; j < 16; j++) acc[j] = 0u;
        for (int i = tid; i < Vn; i += NT) {
            uint k = sortkey(float(x[i]));
            if ((k & mask) == (prefix & mask)) {
                uint d = (k >> shift) & 15u;
                for (int j = 0; j < 16; j++) acc[j] += (d == uint(j)) ? 1u : 0u;
            }
        }
        for (int j = 0; j < 16; j++) {
            uint r = simd_sum(acc[j]);
            if (lane == 0) redc[sg * 16 + j] = r;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            uint above = sh_u[2];
            int pick = 0;
            for (int d = 15; d >= 0; d--) {
                uint h = 0u;
                for (int g = 0; g < 32; g++) h += redc[g * 16 + d];
                if (above + h >= 16u) { pick = d; break; }
                above += h;
            }
            sh_u[2] = above;
            sh_u[1] = prefix | (uint(pick) << shift);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint thr = sh_u[1];

    // Pass A: collect strictly > thr first (at most 15 elements)
    for (int i = tid; i < Vn; i += NT) {
        float v = float(x[i]);
        if (sortkey(v) > thr) {
            uint pos = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
            if (pos < 16u) { sh_ids[pos] = i; sh_vals[pos] = v; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Pass B: fill remaining slots up to 16 with elements == thr
    for (int i = tid; i < Vn; i += NT) {
        if (atomic_load_explicit(&out_cnt, memory_order_relaxed) >= 16u) break;
        float v = float(x[i]);
        if (sortkey(v) == thr) {
            uint pos = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
            if (pos < 16u) { sh_ids[pos] = i; sh_vals[pos] = v; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16u) {
        ids_out[row * 16u + tid] = sh_ids[tid];
        vals_out[row * 16u + tid] = sh_vals[tid];
    }
"""

_TOP16_KERNEL = None


def top16_rows(logits):
    """Fast top-16 (ids [B, 16] int32, vals [B, 16] float32) per row of logits [B, V]."""
    global _TOP16_KERNEL
    if _TOP16_KERNEL is None:
        _TOP16_KERNEL = mx.fast.metal_kernel(
            name="nuemac_top16_rows",
            input_names=["logits"],
            output_names=["ids_out", "vals_out"],
            source=_TOP16_SRC,
            header=_HEADER,
            ensure_row_contiguous=True,
        )
    orig_shape = logits.shape[:-1]
    V = logits.shape[-1]
    x = logits.reshape(-1, V)
    B = x.shape[0]
    if x.dtype not in (mx.bfloat16, mx.float16, mx.float32):
        x = x.astype(mx.float32)
    passes = 4 if x.dtype == mx.bfloat16 else 8
    ids, vals = _TOP16_KERNEL(
        inputs=[x],
        template=[("T", x.dtype), ("PASSES", passes)],
        grid=(1024 * B, 1, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[(B, 16), (B, 16)],
        output_dtypes=[mx.int32, mx.float32],
    )
    return ids.reshape(*orig_shape, 16), vals.reshape(*orig_shape, 16)


def sample_step(samplers, logits):
    """One token for each row of a decode step: logits [B, V], samplers[i] for row i. One launch for all rows (plain
    argmax when every row is greedy). Returns [B] int32."""
    if all(s.greedy for s in samplers):
        return mx.argmax(logits, axis=-1)
    return sample_rows(logits, [s.temp for s in samplers], [s.top_p for s in samplers],
                       [s.min_p for s in samplers], [s.top_k for s in samplers])
