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


def sample_step(samplers, logits):
    """One token for each row of a decode step: logits [B, V], samplers[i] for row i. One launch for all rows (plain
    argmax when every row is greedy). Returns [B] int32."""
    if all(s.greedy for s in samplers):
        return mx.argmax(logits, axis=-1)
    return sample_rows(logits, [s.temp for s in samplers], [s.top_p for s in samplers],
                       [s.min_p for s in samplers], [s.top_k for s in samplers])
