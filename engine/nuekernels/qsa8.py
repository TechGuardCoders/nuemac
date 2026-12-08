"""Metal kernels for decode attention over 8-bit K/V at gathered rows (Qwen4 QSA, nuemac q8kv.py).

QSA decode attends ~2K selected keys a query. With 8-bit K/V (affine, group 64, head dim 256) the MLX route is six
takes (codes, scales, biases for K and V), two dequantizes, a transpose copy and SDPA: 1.9 ms a layer for 16 rows on
an M4 Max, while the codes it needs are ~35 MB. Three kernels here:

  gather_dequant  the selected rows' K and V, dequantized into [B, H, S, D] (one launch instead of ~9 ops);
  attend          split-K flash decoding straight from the codes (pass 1: per chunk of keys, an online softmax per
                  query head with dequantization inside the dot product; pass 2: merge), never writing K/V out.
  index_scores    the batched indexer's block scores (sum over its 4 heads of relu(q . k) / sqrt(128)) read straight
                  from the bf16 pooled-block bank: the MLX route casts the whole bank to FP32 every step.

Rows are given as pool row numbers (`at`, int32 [B, S], -1 = skip) and two strides, so the same kernels read a
ragged batch pool ([P, H, d]: row_stride H, head_stride 1) or one sequence's cache ([1, H, cap, d]: row_stride 1,
head_stride cap). Dequantization is MLX's: w = scale * code + bias, in float.

Built on MLX (mx.fast.metal_kernel, the affine quantization format) and on oMLX's Qwen4 QSA port, whose token
selection and batched block selection these kernels reproduce; test_qsa8.py checks them against both.
"""
import mlx.core as mx

D = 256                      # head dim these kernels are written for (32 lanes x 8 dims)
GROUP = 64

_GATHER = r"""
    uint gid = thread_position_in_grid.x;
    uint lane = gid & 31u;
    uint r = gid >> 5;
    int H = params[0], S = params[1], rs = params[2], hs = params[3], total = params[4];
    uint h = r % (uint)H;
    uint bs = r / (uint)H;
    if (bs >= (uint)total) return;
    uint b = bs / (uint)S, s = bs % (uint)S;
    size_t o = (((size_t)b * H + h) * S + s) * 256 + lane * 8;
    int row = at[bs];
    if (row < 0) {
        for (int i = 0; i < 8; i++) { ko[o + i] = bfloat16_t(0.0f); vo[o + i] = bfloat16_t(0.0f); }
        return;
    }
    size_t src = (size_t)row * rs + (size_t)h * hs;
    uint2 kc = ((const device uint2*)(kq + src * 64))[lane];
    uint2 vc = ((const device uint2*)(vq + src * 64))[lane];
    uint g = lane >> 3;
    float ksc = float(ks[src * 4 + g]), kbi = float(kb[src * 4 + g]);
    float vsc = float(vs[src * 4 + g]), vbi = float(vb[src * 4 + g]);
    for (int i = 0; i < 4; i++) {
        ko[o + i] = bfloat16_t(ksc * float((kc.x >> (8 * i)) & 0xffu) + kbi);
        ko[o + 4 + i] = bfloat16_t(ksc * float((kc.y >> (8 * i)) & 0xffu) + kbi);
        vo[o + i] = bfloat16_t(vsc * float((vc.x >> (8 * i)) & 0xffu) + vbi);
        vo[o + 4 + i] = bfloat16_t(vsc * float((vc.y >> (8 * i)) & 0xffu) + vbi);
    }
"""

# Pass 1. Threadgroup = SG simdgroups; grid.x = chunks of CH keys, grid.y = (batch row, kv head, query-head tile of
# RT heads). Lane owns 8 of the 256 dims. Per key: score_r = simd_sum(scale_g * <q_r, codes> + bias_g * sum(q_r)),
# online softmax (rescale only when the max moves: the score is a simd_sum, so the branch is uniform), V dequantized
# per lane. The SG simdgroups merge through threadgroup memory; one partial per threadgroup.
_ATTEND1 = r"""
    uint chunk = threadgroup_position_in_grid.x;
    uint bht = threadgroup_position_in_grid.y;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int H = params[0], S = params[1], rs = params[2], hs = params[3], NC = params[4], HQ = params[5];
    const int REP = HQ / H;
    const int TILES = REP / RT;
    uint tile = bht % (uint)TILES;
    uint bh = bht / (uint)TILES;
    uint b = bh / (uint)H, h = bh % (uint)H;
    float sc = fparams[0];                       // softmax scale * log2(e)

    float qv[RT][8];
    float qsum[RT];
    for (int r = 0; r < RT; r++) {
        size_t qo = ((size_t)b * HQ + h * REP + tile * RT + r) * 256 + lane * 8;
        float acc = 0.0f;
        for (int i = 0; i < 8; i++) { qv[r][i] = float(q[qo + i]) * sc; acc += qv[r][i]; }
        qsum[r] = acc;
    }
    float m[RT], l[RT], o[RT][8];
    for (int r = 0; r < RT; r++) {
        m[r] = -INFINITY; l[r] = 0.0f;
        for (int i = 0; i < 8; i++) o[r][i] = 0.0f;
    }
    int per = (CH + SG - 1) / SG;
    int j0 = chunk * CH + sg * per;
    int j1 = min(min(j0 + per, (int)(chunk * CH + CH)), S);
    uint g = lane >> 3;
    const device int* atb = at + (size_t)b * S;
    for (int j = j0; j < j1; j++) {
        int row = atb[j];
        if (row < 0) continue;
        size_t src = (size_t)row * rs + (size_t)h * hs;
        uint2 kc = ((const device uint2*)(kq + src * 64))[lane];
        uint2 vc = ((const device uint2*)(vq + src * 64))[lane];
        float ksc = float(ks[src * 4 + g]), kbi = float(kb[src * 4 + g]);
        float vsc = float(vs[src * 4 + g]), vbi = float(vb[src * 4 + g]);
        float c[8], v[8];
        for (int i = 0; i < 4; i++) {
            c[i] = float((kc.x >> (8 * i)) & 0xffu);
            c[4 + i] = float((kc.y >> (8 * i)) & 0xffu);
            v[i] = vsc * float((vc.x >> (8 * i)) & 0xffu) + vbi;
            v[4 + i] = vsc * float((vc.y >> (8 * i)) & 0xffu) + vbi;
        }
        for (int r = 0; r < RT; r++) {
            float d = 0.0f;
            for (int i = 0; i < 8; i++) d += qv[r][i] * c[i];
            float s = simd_sum(ksc * d + kbi * qsum[r]);
            if (s > m[r]) {
                float corr = fast::exp2(m[r] - s);
                l[r] *= corr;
                for (int i = 0; i < 8; i++) o[r][i] *= corr;
                m[r] = s;
            }
            float p = fast::exp2(s - m[r]);
            l[r] += p;
            for (int i = 0; i < 8; i++) o[r][i] += p * v[i];
        }
    }
    threadgroup float tm[SG * RT], tl[SG * RT];
    threadgroup float to[SG * RT * 256];
    for (int r = 0; r < RT; r++) {
        if (lane == 0) { tm[sg * RT + r] = m[r]; tl[sg * RT + r] = l[r]; }
        for (int i = 0; i < 8; i++) to[(sg * RT + r) * 256 + lane * 8 + i] = o[r][i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint t = sg * 32 + lane;
    size_t pbase = ((size_t)bht * NC + chunk) * RT;
    for (uint k = t; k < (uint)(RT * 256); k += SG * 32) {
        int r = k / 256, d = k % 256;
        float M = -INFINITY;
        for (int s2 = 0; s2 < SG; s2++) M = max(M, tm[s2 * RT + r]);
        float L = 0.0f, A = 0.0f;
        if (M > -INFINITY) {
            for (int s2 = 0; s2 < SG; s2++) {
                float w = fast::exp2(tm[s2 * RT + r] - M);
                L += w * tl[s2 * RT + r];
                A += w * to[(s2 * RT + r) * 256 + d];
            }
        }
        pacc[(pbase + r) * 256 + d] = A;
        if (d == 0) { pm[pbase + r] = M; pl[pbase + r] = L; }
    }
"""

# Pass 2: one thread per (batch row, query head, dim) merges the NC chunk partials.
_ATTEND2 = r"""
    uint gid = thread_position_in_grid.x;
    int H = params[0], NC = params[4], HQ = params[5], total = params[6];
    if (gid >= (uint)total) return;
    const int REP = HQ / H;
    const int TILES = REP / RT;
    uint d = gid % 256;
    uint bq = gid / 256;
    uint b = bq / (uint)HQ, hq = bq % (uint)HQ;
    uint h = hq / (uint)REP, r = hq % (uint)REP;
    uint bht = (b * H + h) * TILES + r / RT;
    uint rr = r % RT;
    float M = -INFINITY;
    for (int c = 0; c < NC; c++) M = max(M, pm[((size_t)bht * NC + c) * RT + rr]);
    float L = 0.0f, A = 0.0f;
    for (int c = 0; c < NC; c++) {
        size_t i = ((size_t)bht * NC + c) * RT + rr;
        float w = (M > -INFINITY) ? fast::exp2(pm[i] - M) : 0.0f;
        L += w * pl[i];
        A += w * pacc[i * 256 + d];
    }
    out[gid] = bfloat16_t(L > 0.0f ? A / L : 0.0f);
"""

# Batched indexer scores: one thread per (row, block), 4 query heads x 128 dims from threadgroup memory, the block's
# bf16 key read as 16-byte vectors. FP32 math on exact bf16 products, as the MLX route's FP32 GEMM.
_SCORES = r"""
    uint blk = thread_position_in_grid.x;
    uint b = thread_position_in_grid.y;
    uint t = thread_position_in_threadgroup.x;
    int CAP = params[0], NB = params[1];
    threadgroup float qs[512];
    for (uint i = t; i < 512; i += 256) qs[i] = float(iq[(size_t)b * 512 + i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (blk >= (uint)NB) return;
    size_t o = (size_t)b * NB + blk;
    if ((int)blk >= complete[b]) { scores[o] = -INFINITY; return; }
    const device uint4* k = (const device uint4*)(bank + ((size_t)b * CAP + blk) * 128);
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int i = 0; i < 16; i++) {
        uint4 u = k[i];
        float kv[8] = {as_type<float>(u.x << 16), as_type<float>(u.x & 0xffff0000u),
                       as_type<float>(u.y << 16), as_type<float>(u.y & 0xffff0000u),
                       as_type<float>(u.z << 16), as_type<float>(u.z & 0xffff0000u),
                       as_type<float>(u.w << 16), as_type<float>(u.w & 0xffff0000u)};
        for (int j = 0; j < 8; j++) {
            int d = i * 8 + j;
            d0 += qs[d] * kv[j];
            d1 += qs[128 + d] * kv[j];
            d2 += qs[256 + d] * kv[j];
            d3 += qs[384 + d] * kv[j];
        }
    }
    scores[o] = (max(d0, 0.0f) + max(d1, 0.0f) + max(d2, 0.0f) + max(d3, 0.0f)) * 0.08838834764831845f;
"""

_kernels = {}


def _k(name, source, inputs, outputs):
    if name not in _kernels:
        _kernels[name] = mx.fast.metal_kernel(name=name, input_names=inputs, output_names=outputs, source=source)
    return _kernels[name]


def _check(kparts, vparts):
    if kparts[0].dtype != mx.uint32 or kparts[0].shape[-1] != D * 8 // 32 or kparts[1].shape[-1] != D // GROUP:
        raise ValueError("qsa8 kernels expect 8-bit codes, group 64, head dim 256")


def gather_dequant(kparts, vparts, at, H, row_stride, head_stride):
    """K, V [B, H, S, 256] bf16 for pool rows at [B, S] (-1: zeros)."""
    _check(kparts, vparts)
    B, S = at.shape
    params = mx.array([H, S, row_stride, head_stride, B * S], dtype=mx.int32)
    k = _k("nuemac_qsa8_gather", _GATHER, ["kq", "ks", "kb", "vq", "vs", "vb", "at", "params"], ["ko", "vo"])
    ko, vo = k(inputs=[*kparts, *vparts, at.astype(mx.int32), params],
               output_shapes=[(B, H, S, D), (B, H, S, D)], output_dtypes=[mx.bfloat16, mx.bfloat16],
               grid=(B * S * H * 32, 1, 1), threadgroup=(256, 1, 1))
    return ko, vo


def attend(q, kparts, vparts, at, H, row_stride, head_stride, scale, *, chunk=256, sg=4, rt=4):
    """Decode attention: q [B, HQ, 1, 256] against the K/V rows at [B, S] (-1 = skipped). Returns [B, HQ, 1, 256]."""
    _check(kparts, vparts)
    B, HQ = q.shape[:2]
    S = at.shape[1]
    rep = HQ // H
    rt = min(rt, rep)
    nc = -(-S // chunk)
    tiles = rep // rt
    params = mx.array([H, S, row_stride, head_stride, nc, HQ, B * HQ * D], dtype=mx.int32)
    fparams = mx.array([scale * 1.4426950408889634], dtype=mx.float32)
    tmpl = [("RT", rt), ("SG", sg), ("CH", chunk)]
    k1 = _k(f"nuemac_qsa8_attend1_{rt}_{sg}_{chunk}", _ATTEND1,
            ["q", "kq", "ks", "kb", "vq", "vs", "vb", "at", "params", "fparams"], ["pm", "pl", "pacc"])
    nparts = B * H * tiles * nc * rt
    pm, pl, pacc = k1(inputs=[mx.contiguous(q), *kparts, *vparts, at.astype(mx.int32), params, fparams],
                      template=tmpl, output_shapes=[(nparts,), (nparts,), (nparts * D,)],
                      output_dtypes=[mx.float32, mx.float32, mx.float32],
                      grid=(nc * 32 * sg, B * H * tiles, 1), threadgroup=(32 * sg, 1, 1))
    k2 = _k(f"nuemac_qsa8_attend2_{rt}", _ATTEND2, ["pm", "pl", "pacc", "params"], ["out"])
    out, = k2(inputs=[pm, pl, pacc, params], template=[("RT", rt)], output_shapes=[(B * HQ * D,)],
              output_dtypes=[mx.bfloat16], grid=(B * HQ * D, 1, 1), threadgroup=(256, 1, 1))
    return out.reshape(B, HQ, 1, D)


# Multi-row verify attention (Pass 1, GQA-8 KV-shared):
# Requires REP = HQ / H == 8 (Qwen4: 16 Q heads / 2 KV heads). 8 simdgroups (256 threads) per threadgroup;
# each simdgroup owns one of the 8 query heads sharing the same KV head and WR (<=2) verify rows.
# All 8 simdgroups cooperatively load & dequantize 8 history keys at a time into 8 KB threadgroup memory,
# so every 8-bit K/V token is read from DRAM ONCE for 8*WR = 16 query vectors!
_ATTEND_VERIFY1 = r"""
    uint chunk = threadgroup_position_in_grid.x;
    uint bhw = threadgroup_position_in_grid.y;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;   // 0..7 = query head within KV group
    int H = params[0], S = params[1], rs = params[2], hs = params[3], NC = params[4], HQ = params[5], W = params[6];
    const int REP = 8;
    const int WTILES = (W + WR - 1) / WR;
    uint wtile = bhw % (uint)WTILES;
    uint bh = bhw / (uint)WTILES;
    uint h = bh % (uint)H;
    uint b = bh / (uint)H;
    uint hq = h * (uint)REP + sg;
    int w0 = (int)wtile * WR;
    float sc = fparams[0];

    float qv[WR][8];
    for (int r = 0; r < WR; r++) {
        int wr = w0 + r;
        if (wr < W) {
            size_t qo = (((size_t)b * (size_t)HQ + hq) * (size_t)W + (size_t)wr) * 256u + (size_t)lane * 8u;
            for (int i = 0; i < 8; i++) qv[r][i] = float(q[qo + i]) * sc;
        } else {
            for (int i = 0; i < 8; i++) qv[r][i] = 0.0f;
        }
    }
    float m[WR], l[WR], o[WR][8];
    for (int r = 0; r < WR; r++) {
        m[r] = -INFINITY; l[r] = 0.0f;
        for (int i = 0; i < 8; i++) o[r][i] = 0.0f;
    }

    threadgroup bfloat16_t tk[8 * 256];
    threadgroup bfloat16_t tv[8 * 256];
    threadgroup int tvalid[8];

    int j_start = (int)chunk * CH;
    int j_end = min(j_start + CH, S);
    uint g = lane >> 3;
    size_t hist_base = (size_t)b * (size_t)S;

    for (int jb = j_start; jb < j_end; jb += 8) {
        int j = jb + (int)sg;
        int row = (j < j_end) ? at_hist[hist_base + (size_t)j] : -1;
        if (lane == 0) tvalid[sg] = (row >= 0) ? 1 : 0;
        if (row >= 0) {
            size_t src = (size_t)row * rs + (size_t)h * hs;
            uint2 kc = ((const device uint2*)(kq + src * 64))[lane];
            uint2 vc = ((const device uint2*)(vq + src * 64))[lane];
            float ksc = float(ks[src * 4 + g]), kbi = float(kb[src * 4 + g]);
            float vsc = float(vs[src * 4 + g]), vbi = float(vb[src * 4 + g]);
            size_t dst = (size_t)sg * 256u + (size_t)lane * 8u;
            for (int i = 0; i < 4; i++) {
                tk[dst + i]     = bfloat16_t(ksc * float((kc.x >> (8 * i)) & 0xffu) + kbi);
                tk[dst + 4 + i] = bfloat16_t(ksc * float((kc.y >> (8 * i)) & 0xffu) + kbi);
                tv[dst + i]     = bfloat16_t(vsc * float((vc.x >> (8 * i)) & 0xffu) + vbi);
                tv[dst + 4 + i] = bfloat16_t(vsc * float((vc.y >> (8 * i)) & 0xffu) + vbi);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int t = 0; t < 8; t++) {
            if (!tvalid[t]) continue;
            size_t off = (size_t)t * 256u + (size_t)lane * 8u;
            float kk[8], vv[8];
            for (int i = 0; i < 8; i++) { kk[i] = float(tk[off + i]); vv[i] = float(tv[off + i]); }
            for (int r = 0; r < WR; r++) {
                if (w0 + r >= W) continue;
                float d = 0.0f;
                for (int i = 0; i < 8; i++) d += qv[r][i] * kk[i];
                float s = simd_sum(d);
                if (s > m[r]) {
                    float corr = fast::exp2(m[r] - s);
                    l[r] *= corr;
                    for (int i = 0; i < 8; i++) o[r][i] *= corr;
                    m[r] = s;
                }
                float p = fast::exp2(s - m[r]);
                l[r] += p;
                for (int i = 0; i < 8; i++) o[r][i] += p * vv[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Causal self-attention over this lane's W (<= 8) verify block rows on the last chunk
    if ((int)chunk == NC - 1) {
        size_t blk_base = (size_t)b * (size_t)W;
        for (int wb = 0; wb < W; wb += 8) {
            int wk = wb + (int)sg;
            int row = (wk < W) ? at_blk[blk_base + (size_t)wk] : -1;
            if (lane == 0) tvalid[sg] = (row >= 0) ? 1 : 0;
            if (row >= 0) {
                size_t src = (size_t)row * rs + (size_t)h * hs;
                uint2 kc = ((const device uint2*)(kq + src * 64))[lane];
                uint2 vc = ((const device uint2*)(vq + src * 64))[lane];
                float ksc = float(ks[src * 4 + g]), kbi = float(kb[src * 4 + g]);
                float vsc = float(vs[src * 4 + g]), vbi = float(vb[src * 4 + g]);
                size_t dst = (size_t)sg * 256u + (size_t)lane * 8u;
                for (int i = 0; i < 4; i++) {
                    tk[dst + i]     = bfloat16_t(ksc * float((kc.x >> (8 * i)) & 0xffu) + kbi);
                    tk[dst + 4 + i] = bfloat16_t(ksc * float((kc.y >> (8 * i)) & 0xffu) + kbi);
                    tv[dst + i]     = bfloat16_t(vsc * float((vc.x >> (8 * i)) & 0xffu) + vbi);
                    tv[dst + 4 + i] = bfloat16_t(vsc * float((vc.y >> (8 * i)) & 0xffu) + vbi);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int t = 0; t < 8; t++) {
                int wpos = wb + t;
                if (wpos >= W || !tvalid[t]) continue;
                size_t off = (size_t)t * 256u + (size_t)lane * 8u;
                float kk[8], vv[8];
                for (int i = 0; i < 8; i++) { kk[i] = float(tk[off + i]); vv[i] = float(tv[off + i]); }
                for (int r = 0; r < WR; r++) {
                    int wq = w0 + r;
                    if (wq >= W || wpos > wq) continue;
                    float d = 0.0f;
                    for (int i = 0; i < 8; i++) d += qv[r][i] * kk[i];
                    float s = simd_sum(d);
                    if (s > m[r]) {
                        float corr = fast::exp2(m[r] - s);
                        l[r] *= corr;
                        for (int i = 0; i < 8; i++) o[r][i] *= corr;
                        m[r] = s;
                    }
                    float p = fast::exp2(s - m[r]);
                    l[r] += p;
                    for (int i = 0; i < 8; i++) o[r][i] += p * vv[i];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Write per-(b, hq, wtile, chunk, r) partial directly (no threadgroup reduction needed!)
    size_t bhq_wt = ((size_t)b * (size_t)HQ + hq) * (size_t)WTILES + wtile;
    size_t pbase = (bhq_wt * (size_t)NC + chunk) * (size_t)WR;
    for (int r = 0; r < WR; r++) {
        if (lane == 0) { pm[pbase + r] = m[r]; pl[pbase + r] = l[r]; }
        for (int i = 0; i < 8; i++) pacc[(pbase + r) * 256u + (size_t)lane * 8u + i] = o[r][i];
    }
"""

_ATTEND_VERIFY2 = r"""
    uint gid = thread_position_in_grid.x;
    int NC = params[4], HQ = params[5], W = params[6], total = params[7];
    if (gid >= (uint)total) return;
    const int WTILES = (W + WR - 1) / WR;
    uint d = gid % 256;
    uint bwq = gid / 256;
    uint w = bwq % (uint)W;
    uint bhq = bwq / (uint)W;
    uint bhw = bhq * (uint)WTILES + w / (uint)WR;
    uint rr = w % (uint)WR;
    float M = -INFINITY;
    for (int c = 0; c < NC; c++) M = max(M, pm[((size_t)bhw * NC + c) * WR + rr]);
    float L = 0.0f, A = 0.0f;
    for (int c = 0; c < NC; c++) {
        size_t i = ((size_t)bhw * NC + c) * WR + rr;
        float wgt = (M > -INFINITY) ? fast::exp2(pm[i] - M) : 0.0f;
        L += wgt * pl[i];
        A += wgt * pacc[i * 256 + d];
    }
    out[gid] = bfloat16_t(L > 0.0f ? A / L : 0.0f);
"""


def attend_verify(q, kparts, vparts, at_hist, at_blk, H, row_stride, head_stride, scale, *, chunk=256):
    """Multi-row verify attention: q [B, HQ, W, 256] attends lane-shared history at_hist [B, S_hist]
    (-1 = skipped) plus causal verify block rows at_blk [B, W] (row w sees 0..w). Returns [B, HQ, W, 256]."""
    _check(kparts, vparts)
    B, HQ, W = q.shape[:3]
    S = at_hist.shape[1]
    if HQ // H != 8:
        raise ValueError(f"attend_verify requires GQA group size 8 (got HQ={HQ}, H={H})")
    wr = min(W, 2)
    wtiles = -(-W // wr)
    nc = max(1, -(-S // chunk))
    total = B * HQ * W * D
    params = mx.array([H, S, row_stride, head_stride, nc, HQ, W, total], dtype=mx.int32)
    fparams = mx.array([scale * 1.4426950408889634], dtype=mx.float32)
    tmpl = [("WR", wr), ("CH", chunk)]
    k1 = _k(f"nuemac_qsa8_vattend1_gqa8_{wr}_{chunk}", _ATTEND_VERIFY1,
            ["q", "kq", "ks", "kb", "vq", "vs", "vb", "at_hist", "at_blk", "params", "fparams"],
            ["pm", "pl", "pacc"])
    nparts = B * HQ * wtiles * nc * wr
    pm, pl, pacc = k1(inputs=[mx.contiguous(q), *kparts, *vparts, at_hist.astype(mx.int32),
                              at_blk.astype(mx.int32), params, fparams],
                      template=tmpl, output_shapes=[(nparts,), (nparts,), (nparts * D,)],
                      output_dtypes=[mx.float32, mx.float32, mx.float32],
                      grid=(nc * 256, B * H * wtiles, 1), threadgroup=(256, 1, 1))
    k2 = _k(f"nuemac_qsa8_vattend2_{wr}", _ATTEND_VERIFY2, ["pm", "pl", "pacc", "params"], ["out"])
    out, = k2(inputs=[pm, pl, pacc, params], template=[("WR", wr)], output_shapes=[(total,)],
              output_dtypes=[mx.bfloat16], grid=(total, 1, 1), threadgroup=(256, 1, 1))
    return out.reshape(B, HQ, W, D)


def index_scores(iq, bank, needed, complete):
    """iq [B, 4, 1, 128] bf16 (normalized, rotated), bank [B, cap, 128] bf16 (the whole capacity buffer), needed:
    blocks to score, complete [B] int32 (blocks a row has; later ones score -inf). Returns FP32 [B, needed]."""
    B = iq.shape[0]
    if iq.shape[1:] != (4, 1, 128) or bank.dtype != mx.bfloat16 or iq.dtype != mx.bfloat16 or bank.shape[-1] != 128:
        raise ValueError("index_scores: 4 bf16 heads of 128 dims")
    params = mx.array([bank.shape[1], needed], dtype=mx.int32)
    k = _k("nuemac_qsa8_scores", _SCORES, ["iq", "bank", "complete", "params"], ["scores"])
    out, = k(inputs=[mx.contiguous(iq).reshape(B, 512), bank, complete.astype(mx.int32), params],
             output_shapes=[(B, needed)], output_dtypes=[mx.float32],
             grid=(-(-needed // 256) * 256, B, 1), threadgroup=(256, 1, 1))
    return out
