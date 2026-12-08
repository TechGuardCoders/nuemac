"""Split-K ("flash decoding") and direct quantized FlashPrefill Metal kernels
for Inkling 2's 8-bit K / 8-bit or 4-bit V (group 64) global KV cache, with
Inkling's relative-position bias and attention sink.

Decode (Pass 1 + Pass 2):
- Each threadgroup takes CHUNK keys of one KV head; each of its SG simdgroups
  runs online softmax over a contiguous slice and writes a partial (max, sum,
  acc[128]) for the REP query heads sharing that KV head.
- Supports both K8V8 (VBITS=8) and K8V4 (VBITS=4, group-64 nibble packing).

Prefill (`q8_prefill_attend`):
- Reads quantized K/V directly during prompt prefill (zero full-cache BF16
  dequantization per chunk), processing 2 query rows per simdgroup to halve
  K/V memory reads, with exact causal masking, relative bias, and sink.
"""
import mlx.core as mx

D = 128

_PASS1 = """
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint chunk = threadgroup_position_in_grid.x;
    const uint h = threadgroup_position_in_grid.y;
    const int n = params[0];
    const int maxlen = params[1];
    const int P = params[2];
    const float scale = fparams[0];
    const uint g = lane >> 4;
    const device ushort* vq16 = (const device ushort*)vq;

    float qv[REP][4];
    float qs[REP];
    float m[REP], l[REP], accb[REP];
    float acc[REP][4];
    for (int r = 0; r < REP; r++) {
        qs[r] = 0.0f;
        for (int k = 0; k < 4; k++) {
            qv[r][k] = float(q[(h * REP + r) * 128 + lane * 4 + k]) * scale;
            qs[r] += qv[r][k];
            acc[r][k] = 0.0f;
        }
        m[r] = -1e30f;
        l[r] = 0.0f;
        accb[r] = 0.0f;
    }
    const int per = CHUNK / SG;
    const int start = (int)chunk * CHUNK + (int)sg * per;
    const int end = min(start + per, n);
    const size_t hrow = (size_t)h * (size_t)maxlen;
    uint pkw[PF], pvw[PF];
    float pks[PF], pkb[PF], pvs[PF], pvb[PF];
    for (int i = 0; i < PF; i++) {
        const size_t row = hrow + (size_t)min(start + i, max(end - 1, start));
        pkw[i] = kq[row * 32 + lane];
        pvw[i] = (VBITS == 4) ? uint(vq16[row * 32 + lane]) : vq[row * 32 + lane];
        pks[i] = float(ks[row * 2 + g]); pkb[i] = float(kb[row * 2 + g]);
        pvs[i] = float(vs[row * 2 + g]); pvb[i] = float(vb[row * 2 + g]);
    }
    for (int j = start; j < end; j++) {
        const uint kw = pkw[0], vw = pvw[0];
        const float ksc = pks[0], kbi = pkb[0], vsc = pvs[0], vbi = pvb[0];
        for (int i = 0; i + 1 < PF; i++) {
            pkw[i] = pkw[i + 1]; pvw[i] = pvw[i + 1];
            pks[i] = pks[i + 1]; pkb[i] = pkb[i + 1]; pvs[i] = pvs[i + 1]; pvb[i] = pvb[i + 1];
        }
        {
            const size_t row = hrow + (size_t)min(j + PF, end - 1);
            pkw[PF - 1] = kq[row * 32 + lane];
            pvw[PF - 1] = (VBITS == 4) ? uint(vq16[row * 32 + lane]) : vq[row * 32 + lane];
            pks[PF - 1] = float(ks[row * 2 + g]); pkb[PF - 1] = float(kb[row * 2 + g]);
            pvs[PF - 1] = float(vs[row * 2 + g]); pvb[PF - 1] = float(vb[row * 2 + g]);
        }
        const float c0 = float(kw & 0xffu), c1 = float((kw >> 8) & 0xffu);
        const float c2 = float((kw >> 16) & 0xffu), c3 = float(kw >> 24);
        float v0, v1, v2, v3;
        if (VBITS == 4) {
            v0 = float(vw & 0xfu); v1 = float((vw >> 4) & 0xfu);
            v2 = float((vw >> 8) & 0xfu); v3 = float((vw >> 12) & 0xfu);
        } else {
            v0 = float(vw & 0xffu); v1 = float((vw >> 8) & 0xffu);
            v2 = float((vw >> 16) & 0xffu); v3 = float(vw >> 24);
        }
        const int d = n - 1 - j;
        for (int r = 0; r < REP; r++) {
            float s = simd_sum(ksc * (qv[r][0] * c0 + qv[r][1] * c1 + qv[r][2] * c2 + qv[r][3] * c3)
                               + kbi * qs[r]);
            if (d < RELN) s += float(rel[(h * REP + r) * RELN + d]);
            if (s > m[r]) {
                const float corr = fast::exp(m[r] - s);
                l[r] *= corr; accb[r] *= corr;
                acc[r][0] *= corr; acc[r][1] *= corr; acc[r][2] *= corr; acc[r][3] *= corr;
                m[r] = s;
            }
            const float p = fast::exp(s - m[r]);
            l[r] += p;
            accb[r] += p * vbi;
            const float pv = p * vsc;
            acc[r][0] += pv * v0; acc[r][1] += pv * v1; acc[r][2] += pv * v2; acc[r][3] += pv * v3;
        }
    }
    const size_t pidx = (size_t)chunk * SG + sg;
    for (int r = 0; r < REP; r++) {
        const size_t o = ((size_t)h * (size_t)P + pidx) * REP + r;
        if (lane == 0) { pm[o] = m[r]; pl[o] = l[r]; }
        for (int k = 0; k < 4; k++) pacc[o * 128 + lane * 4 + k] = acc[r][k] + accb[r];
    }
"""

_PASS2 = """
    const uint d = thread_position_in_threadgroup.x;
    const uint head = threadgroup_position_in_grid.y;
    const uint h = head / REP, r = head % REP;
    const int P = params[2];
    const float sk = float(sink[head]);
    float M = sk;
    for (int p = 0; p < P; p++) M = max(M, pm[((size_t)h * P + p) * REP + r]);
    float den = metal::exp(sk - M), num = 0.0f;
    for (int p = 0; p < P; p++) {
        const size_t o = ((size_t)h * P + p) * REP + r;
        const float w = metal::exp(pm[o] - M);
        den += w * pl[o];
        num += w * pacc[o * 128 + d];
    }
    out[head * 128 + d] = static_cast<bfloat16_t>(num / den);
"""

# Direct quantized global FlashPrefill: 2 query rows per simdgroup sharing each K/V load.
# q: [HQ, L, 128], rel: [L, HQ, RELN], sink: [L, HQ], out: [HQ, L, 128].
_PREFILL = """
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint qblk = threadgroup_position_in_grid.x;
    const uint h = threadgroup_position_in_grid.y;
    const int L = params[0];
    const int P = params[1];
    const int maxlen = params[2];
    const float scale = fparams[0];
    const uint g = lane >> 4;
    const uint vlane = (VBITS == 4) ? (lane >> 1) : lane;
    const uint vshift = (VBITS == 4) ? ((lane & 1u) * 16u) : 0u;
    const uint vstride = (VBITS == 4) ? 16u : 32u;

    const int qi0 = ((int)qblk * SG + (int)sg) * 2;
    if (qi0 >= L) return;
    const int qi1 = qi0 + 1;
    const bool has1 = (qi1 < L);
    const int pos0 = P + qi0;
    const int pos1 = P + qi1;

    float qv0[REP][4], qv1[REP][4];
    float qs0[REP], qs1[REP];
    float m0[REP], l0[REP], accb0[REP], acc0[REP][4];
    float m1[REP], l1[REP], accb1[REP], acc1[REP][4];

    for (int r = 0; r < REP; r++) {
        const int head = (int)h * REP + r;
        qs0[r] = 0.0f;
        qs1[r] = 0.0f;
        const size_t qoff0 = ((size_t)head * (size_t)L + (size_t)qi0) * 128 + lane * 4;
        for (int k = 0; k < 4; k++) {
            qv0[r][k] = float(q[qoff0 + k]) * scale;
            qs0[r] += qv0[r][k];
            acc0[r][k] = 0.0f;
        }
        m0[r] = float(sink[(size_t)qi0 * HQ + head]);
        l0[r] = 1.0f;
        accb0[r] = 0.0f;
        if (has1) {
            const size_t qoff1 = ((size_t)head * (size_t)L + (size_t)qi1) * 128 + lane * 4;
            for (int k = 0; k < 4; k++) {
                qv1[r][k] = float(q[qoff1 + k]) * scale;
                qs1[r] += qv1[r][k];
                acc1[r][k] = 0.0f;
            }
            m1[r] = float(sink[(size_t)qi1 * HQ + head]);
            l1[r] = 1.0f;
            accb1[r] = 0.0f;
        }
    }

    const size_t hrow = (size_t)h * (size_t)maxlen;
    for (int j = 0; j <= pos0; j++) {
        const size_t row = hrow + (size_t)j;
        const uint kw = kq[row * 32 + lane];
        const uint vw = vq[row * vstride + vlane] >> vshift;
        const float ksc = float(ks[row * 2 + g]), kbi = float(kb[row * 2 + g]);
        const float vsc = float(vs[row * 2 + g]), vbi = float(vb[row * 2 + g]);
        const float c0 = float(kw & 0xffu), c1 = float((kw >> 8) & 0xffu);
        const float c2 = float((kw >> 16) & 0xffu), c3 = float(kw >> 24);
        float v0, v1, v2, v3;
        if (VBITS == 4) {
            v0 = float(vw & 0xfu); v1 = float((vw >> 4) & 0xfu);
            v2 = float((vw >> 8) & 0xfu); v3 = float((vw >> 12) & 0xfu);
        } else {
            v0 = float(vw & 0xffu); v1 = float((vw >> 8) & 0xffu);
            v2 = float((vw >> 16) & 0xffu); v3 = float(vw >> 24);
        }
        const int d0 = pos0 - j;
        const int d1 = pos1 - j;
        for (int r = 0; r < REP; r++) {
            const int head = (int)h * REP + r;
            float s0 = simd_sum(ksc * (qv0[r][0] * c0 + qv0[r][1] * c1 + qv0[r][2] * c2 + qv0[r][3] * c3)
                                + kbi * qs0[r]);
            if (d0 < RELN) s0 += float(rel[((size_t)qi0 * HQ + head) * RELN + d0]);
            if (s0 > m0[r]) {
                const float corr = fast::exp(m0[r] - s0);
                l0[r] *= corr; accb0[r] *= corr;
                acc0[r][0] *= corr; acc0[r][1] *= corr; acc0[r][2] *= corr; acc0[r][3] *= corr;
                m0[r] = s0;
            }
            const float p0 = fast::exp(s0 - m0[r]);
            l0[r] += p0;
            accb0[r] += p0 * vbi;
            const float pv0 = p0 * vsc;
            acc0[r][0] += pv0 * v0; acc0[r][1] += pv0 * v1; acc0[r][2] += pv0 * v2; acc0[r][3] += pv0 * v3;

            if (has1) {
                float s1 = simd_sum(ksc * (qv1[r][0] * c0 + qv1[r][1] * c1 + qv1[r][2] * c2 + qv1[r][3] * c3)
                                    + kbi * qs1[r]);
                if (d1 < RELN) s1 += float(rel[((size_t)qi1 * HQ + head) * RELN + d1]);
                if (s1 > m1[r]) {
                    const float corr = fast::exp(m1[r] - s1);
                    l1[r] *= corr; accb1[r] *= corr;
                    acc1[r][0] *= corr; acc1[r][1] *= corr; acc1[r][2] *= corr; acc1[r][3] *= corr;
                    m1[r] = s1;
                }
                const float p1 = fast::exp(s1 - m1[r]);
                l1[r] += p1;
                accb1[r] += p1 * vbi;
                const float pv1 = p1 * vsc;
                acc1[r][0] += pv1 * v0; acc1[r][1] += pv1 * v1; acc1[r][2] += pv1 * v2; acc1[r][3] += pv1 * v3;
            }
        }
    }

    if (has1) {
        const size_t row = hrow + (size_t)pos1;
        const uint kw = kq[row * 32 + lane];
        const uint vw = vq[row * vstride + vlane] >> vshift;
        const float ksc = float(ks[row * 2 + g]), kbi = float(kb[row * 2 + g]);
        const float vsc = float(vs[row * 2 + g]), vbi = float(vb[row * 2 + g]);
        const float c0 = float(kw & 0xffu), c1 = float((kw >> 8) & 0xffu);
        const float c2 = float((kw >> 16) & 0xffu), c3 = float(kw >> 24);
        float v0, v1, v2, v3;
        if (VBITS == 4) {
            v0 = float(vw & 0xfu); v1 = float((vw >> 4) & 0xfu);
            v2 = float((vw >> 8) & 0xfu); v3 = float((vw >> 12) & 0xfu);
        } else {
            v0 = float(vw & 0xffu); v1 = float((vw >> 8) & 0xffu);
            v2 = float((vw >> 16) & 0xffu); v3 = float(vw >> 24);
        }
        for (int r = 0; r < REP; r++) {
            const int head = (int)h * REP + r;
            float s1 = simd_sum(ksc * (qv1[r][0] * c0 + qv1[r][1] * c1 + qv1[r][2] * c2 + qv1[r][3] * c3)
                                + kbi * qs1[r]);
            if (0 < RELN) s1 += float(rel[((size_t)qi1 * HQ + head) * RELN]);
            if (s1 > m1[r]) {
                const float corr = fast::exp(m1[r] - s1);
                l1[r] *= corr; accb1[r] *= corr;
                acc1[r][0] *= corr; acc1[r][1] *= corr; acc1[r][2] *= corr; acc1[r][3] *= corr;
                m1[r] = s1;
            }
            const float p1 = fast::exp(s1 - m1[r]);
            l1[r] += p1;
            accb1[r] += p1 * vbi;
            const float pv1 = p1 * vsc;
            acc1[r][0] += pv1 * v0; acc1[r][1] += pv1 * v1; acc1[r][2] += pv1 * v2; acc1[r][3] += pv1 * v3;
        }
    }

    for (int r = 0; r < REP; r++) {
        const int head = (int)h * REP + r;
        const float inv0 = 1.0f / l0[r];
        const size_t o0 = ((size_t)head * (size_t)L + (size_t)qi0) * 128 + lane * 4;
        for (int k = 0; k < 4; k++) out[o0 + k] = static_cast<bfloat16_t>((acc0[r][k] + accb0[r]) * inv0);
        if (has1) {
            const float inv1 = 1.0f / l1[r];
            const size_t o1 = ((size_t)head * (size_t)L + (size_t)qi1) * 128 + lane * 4;
            for (int k = 0; k < 4; k++) out[o1 + k] = static_cast<bfloat16_t>((acc1[r][k] + accb1[r]) * inv1);
        }
    }
"""


_pass1 = mx.fast.metal_kernel(
    name="inkling_q8_decode_pass1",
    input_names=["q", "kq", "ks", "kb", "vq", "vs", "vb", "rel", "params", "fparams"],
    output_names=["pm", "pl", "pacc"],
    source=_PASS1,
)
_pass2 = mx.fast.metal_kernel(
    name="inkling_q8_decode_pass2",
    input_names=["pm", "pl", "pacc", "sink", "params"],
    output_names=["out"],
    source=_PASS2,
)
_prefill = mx.fast.metal_kernel(
    name="inkling_q8_prefill_attend",
    input_names=["q", "kq", "ks", "kb", "vq", "vs", "vb", "rel", "sink", "params", "fparams"],
    output_names=["out"],
    source=_PREFILL,
)


def _chunk_for(n):
    return 1024 if n <= 49152 else 2048


def q8_flash_decode(q, cache, rel, sink, scale, sg=4, pf=1):
    """q: [1, hq, 1, 128] bf16; cache: Q8GlobalKVCache holding n keys (after
    append); rel: [1, 1, hq, R]; sink: [1, 1, hq]. Returns [1, hq, 1, 128]."""
    hq = q.shape[1]
    hkv = cache.kq.shape[1]
    rep = hq // hkv
    n = cache.offset
    reln = rel.shape[-1]
    vbits = getattr(cache, "v_bits", 8)
    chunk = _chunk_for(n)
    chunks = (n + chunk - 1) // chunk
    P = chunks * sg
    params = mx.array([n, cache.max_len, P], dtype=mx.int32)
    fparams = mx.array([scale], dtype=mx.float32)
    pm, pl, pacc = _pass1(
        inputs=[q.reshape(hq * D), cache.kq, cache.ks, cache.kb, cache.vq, cache.vs, cache.vb,
                rel[0, 0], params, fparams],
        template=[("REP", rep), ("RELN", reln), ("CHUNK", chunk), ("SG", sg), ("PF", pf), ("VBITS", vbits)],
        grid=(chunks * 32 * sg, hkv, 1),
        threadgroup=(32 * sg, 1, 1),
        output_shapes=[(hkv, P, rep), (hkv, P, rep), (hkv, P, rep, D)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    (out,) = _pass2(
        inputs=[pm, pl, pacc, sink[0, 0], params],
        template=[("REP", rep)],
        grid=(D, hq, 1),
        threadgroup=(D, 1, 1),
        output_shapes=[(hq * D,)],
        output_dtypes=[mx.bfloat16],
    )
    return out.reshape(1, hq, 1, D).astype(q.dtype)


def q8_prefill_attend(q, cache, rel, sink, scale, sg=4):
    """Direct quantized global FlashPrefill over Q8GlobalKVCache (K8V8 or K8V4).
    q: [1, hq, L, 128]; rel: [1, L, hq, R]; sink: [1, L, hq]. Returns [1, hq, L, 128]."""
    _, hq, L, dim = q.shape
    assert dim == D
    hkv = cache.kq.shape[1]
    rep = hq // hkv
    P = cache.offset - L
    reln = rel.shape[-1]
    vbits = getattr(cache, "v_bits", 8)
    q_per_tg = sg * 2
    qblks = (L + q_per_tg - 1) // q_per_tg
    params = mx.array([L, P, cache.max_len], dtype=mx.int32)
    fparams = mx.array([scale], dtype=mx.float32)
    (out,) = _prefill(
        inputs=[
            mx.contiguous(q).reshape(hq * L * D),
            cache.kq, cache.ks, cache.kb, cache.vq, cache.vs, cache.vb,
            mx.contiguous(rel).reshape(L * hq * reln),
            mx.contiguous(sink).reshape(L * hq),
            params, fparams,
        ],
        template=[("HQ", hq), ("REP", rep), ("RELN", reln), ("SG", sg), ("VBITS", vbits)],
        grid=(qblks * 32 * sg, hkv, 1),
        threadgroup=(32 * sg, 1, 1),
        output_shapes=[(hq * L * D,)],
        output_dtypes=[mx.bfloat16],
    )
    return out.reshape(1, hq, L, D).astype(q.dtype)
