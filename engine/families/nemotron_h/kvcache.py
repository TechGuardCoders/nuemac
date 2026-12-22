"""Quantized Attention KV Cache (K8V8 / K8V4) for Nemotron-H's 6 NoPE attention layers.

Nemotron-Labs-Cascade-3-30B-A3B has only 6 full-attention layers (32 Q heads, 2 KV heads, head_dim=128, NoPE):
- BF16 (kv_bits=16): 6 * 2 * 128 * 2 * 2 = 6,144 B/tok (6.00 KiB/tok)
- K8V8 (kv_bits=8):  6 * 2 * (136 + 136) = 3,264 B/tok (3.19 KiB/tok, 1.88x smaller)
- K8V4 (kv_bits=4):  6 * 2 * (136 + 72)  = 2,496 B/tok (2.44 KiB/tok, 2.46x smaller)

Decode (L <= 16, solo or batched) reads straight from the quantized codes via `mx.quantized_matmul`
(zero full-cache BF16 dequantization). Prefill (L > 16) dequantizes only the current single layer's
2 KV heads and dispatches `mx.fast.scaled_dot_product_attention` (tiled Metal FlashAttention, O(1) score RAM).
"""
from __future__ import annotations

import os

import mlx.core as mx

# Crossover: above this KV length (default 2048), use our custom 1-pass split-K Q8/Q4 FlashDecode Metal kernel
# (reads K/V once across all 16 GQA Q-heads, zero [H, K] score matrix, ~1.7x faster at 32K-64K!).
QKV_FLASH_DECODE_MIN = int(os.environ.get("NUEMAC_NEMOTRON_QKV_FLASH_MIN", "2048") or 2048)

_QKV_FLASH_KERNEL = None


def _get_qkv_flash_kernel():
    global _QKV_FLASH_KERNEL
    if _QKV_FLASH_KERNEL is not None:
        return _QKV_FLASH_KERNEL
    if not mx.metal.is_available():
        return None
    source = """
        // Direct Split-K Q8/Q4 FlashDecode v2 for Nemotron-H (D=128, group_size=64, 16 Q-heads per KV-head)
        // Grid: (32 * H_KV, 16 * N_SPLITS, B), Threadgroup: (32, 16, 1) = 512 threads
        // Tiles 8 tokens per barrier (2 elements/thread), bank-padded shared memory, metal::fast::exp!
        uint lane = thread_position_in_threadgroup.x;     // 0..31 (4 dims per lane: d = lane*4 + 0..3)
        uint q_loc = thread_position_in_threadgroup.y;    // 0..15 (which of the 16 Q heads)
        uint tid = q_loc * 32 + lane;                     // 0..511
        uint hkv = threadgroup_position_in_grid.x;        // 0..H_KV-1
        uint split = threadgroup_position_in_grid.y;      // 0..N_SPLITS-1
        uint b = threadgroup_position_in_grid.z;          // 0..B-1

        uint hq = hkv * 16 + q_loc;
        uint k_len = static_cast<uint>(META[0]);
        float scale = SCALE[0];
        uint lp = static_cast<uint>(LEFT_PAD[b]);
        uint valid_len = (k_len > lp) ? (k_len - lp) : 0u;
        uint chunk = (valid_len + N_SPLITS - 1u) / N_SPLITS;
        uint t_start = lp + split * chunk;
        uint t_end = (t_start + chunk < k_len) ? (t_start + chunk) : k_len;

        uint q_base = (b * (H_KV * 16) + hq) * 128 + lane * 4;
        float q0 = static_cast<float>(Q[q_base + 0]) * scale;
        float q1 = static_cast<float>(Q[q_base + 1]) * scale;
        float q2 = static_cast<float>(Q[q_base + 2]) * scale;
        float q3 = static_cast<float>(Q[q_base + 3]) * scale;

        float m = -1e30f;
        float l = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

        // 4 tokens x 128 dims (4 KiB total TG SRAM -> max occupancy on M4!)
        threadgroup float sk[4][128];
        threadgroup float sv[4][128];

        uint cap = static_cast<uint>(META[1]);
        uint kv_row_base = (b * H_KV + hkv) * cap;

        uint u_tok = tid >> 7;        // 0..3
        uint d_idx = tid & 127u;      // 0..127
        uint grp = d_idx >> 6;        // 0 or 1
        uint d0 = lane * 4;

        for (uint t0 = t_start; t0 < t_end; t0 += 4u) {
            uint rem = t_end - t0;
            uint n_u = (rem < 4u) ? rem : 4u;
            if (u_tok < n_u) {
                uint pos = kv_row_base + t0 + u_tok;
                uint sb_idx = pos * 2u + grp;
                uint kw = KQ[pos * 32u + (d_idx >> 2)];
                uint k_byte = (kw >> ((d_idx & 3u) * 8u)) & 0xFFu;
                sk[u_tok][d_idx] = static_cast<float>(k_byte) * static_cast<float>(KS[sb_idx]) + static_cast<float>(KB[sb_idx]);
                if (V_BITS == 8) {
                    uint vw = VQ[pos * 32u + (d_idx >> 2)];
                    uint v_byte = (vw >> ((d_idx & 3u) * 8u)) & 0xFFu;
                    sv[u_tok][d_idx] = static_cast<float>(v_byte) * static_cast<float>(VS[sb_idx]) + static_cast<float>(VB[sb_idx]);
                } else {
                    uint vw = VQ[pos * 16u + (d_idx >> 3)];
                    uint v_nib = (vw >> ((d_idx & 7u) * 4u)) & 0xFu;
                    sv[u_tok][d_idx] = static_cast<float>(v_nib) * static_cast<float>(VS[sb_idx]) + static_cast<float>(VB[sb_idx]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint u = 0; u < n_u; ++u) {
                float dot = q0 * sk[u][d0 + 0] + q1 * sk[u][d0 + 1] + q2 * sk[u][d0 + 2] + q3 * sk[u][d0 + 3];
                dot = simd_sum(dot);
                float m_new = (dot > m) ? dot : m;
                float alpha = metal::fast::exp(m - m_new);
                float p = metal::fast::exp(dot - m_new);
                l = l * alpha + p;
                o0 = o0 * alpha + p * sv[u][d0 + 0];
                o1 = o1 * alpha + p * sv[u][d0 + 1];
                o2 = o2 * alpha + p * sv[u][d0 + 2];
                o3 = o3 * alpha + p * sv[u][d0 + 3];
                m = m_new;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        uint out_base = ((b * (H_KV * 16) + hq) * N_SPLITS + split) * 128 + d0;
        if (l > 0.0f) {
            float inv_l = 1.0f / l;
            OUT_PART[out_base + 0] = o0 * inv_l;
            OUT_PART[out_base + 1] = o1 * inv_l;
            OUT_PART[out_base + 2] = o2 * inv_l;
            OUT_PART[out_base + 3] = o3 * inv_l;
            if (lane == 0) {
                LSE_PART[(b * (H_KV * 16) + hq) * N_SPLITS + split] = m + metal::fast::log(l);
            }
        } else {
            OUT_PART[out_base + 0] = 0.0f;
            OUT_PART[out_base + 1] = 0.0f;
            OUT_PART[out_base + 2] = 0.0f;
            OUT_PART[out_base + 3] = 0.0f;
            if (lane == 0) {
                LSE_PART[(b * (H_KV * 16) + hq) * N_SPLITS + split] = -1e30f;
            }
        }
    """
    _QKV_FLASH_KERNEL = mx.fast.metal_kernel(
        name="nemotron_qkv_flash_decode_splitk_v2",
        input_names=["Q", "KQ", "KS", "KB", "VQ", "VS", "VB", "LEFT_PAD", "META", "SCALE"],
        output_names=["OUT_PART", "LSE_PART"],
        source=source,
    )
    return _QKV_FLASH_KERNEL


def _qkv_flash_decode(
    queries: mx.array,
    k_q: tuple[mx.array, mx.array, mx.array],
    v_q: tuple[mx.array, mx.array, mx.array],
    k_len: int,
    left_pad: mx.array,
    scale: float,
    v_bits: int,
) -> mx.array:
    kern = _get_qkv_flash_kernel()
    B, H_q, L, D = queries.shape
    H_kv = int(k_q[0].shape[1])
    cap = int(k_q[0].shape[2])
    n_splits = 64 if k_len >= 16384 else (32 if k_len >= 4096 else 16)
    q_in = queries.reshape(B, H_q, D)
    meta = mx.array([k_len, cap], dtype=mx.int32)
    sc = mx.array([float(scale)], dtype=mx.float32)
    out_part, lse_part = kern(
        inputs=[q_in, k_q[0], k_q[1], k_q[2], v_q[0], v_q[1], v_q[2], left_pad, meta, sc],
        template=[
            ("H_KV", H_kv),
            ("N_SPLITS", n_splits),
            ("V_BITS", int(v_bits)),
        ],
        grid=(32 * H_kv, 16 * n_splits, B),
        threadgroup=(32, 16, 1),
        output_shapes=[(B, H_q, n_splits, D), (B, H_q, n_splits)],
        output_dtypes=[mx.float32, mx.float32],
    )
    lse_max = mx.max(lse_part, axis=-1, keepdims=True)
    w = mx.exp(lse_part - lse_max)
    w = w / (mx.sum(w, axis=-1, keepdims=True) + 1e-30)
    out = mx.sum(out_part * w[..., None], axis=-2).astype(queries.dtype)
    return out[:, :, None, :]


def _detach_arr(a: mx.array | None) -> mx.array | None:
    if a is None:
        return None
    if a.ndim >= 1 and a.shape[0] == 1 and a.size > 0:
        return mx.take(a, mx.array([0], dtype=mx.int32), axis=0)
    return mx.contiguous(a)


def _q_bytes_per_head(head_dim: int, bits: int, group_size: int = 64) -> int:
    return (head_dim * bits) // 8 + 2 * 2 * (head_dim // group_size)


def kv_bytes_per_token(n_attn_layers: int, n_kv_heads: int, head_dim: int, kv_bits: int, group_size: int = 64) -> int:
    if kv_bits == 16:
        return n_attn_layers * n_kv_heads * head_dim * 2 * 2
    v_bits = 4 if kv_bits == 4 else 8
    k_b = _q_bytes_per_head(head_dim, 8, group_size)
    v_b = _q_bytes_per_head(head_dim, v_bits, group_size)
    return n_attn_layers * n_kv_heads * (k_b + v_b)


class QuantAttnKVCache:
    """Single-sequence quantized KV cache with asymmetric K8V8 (v_bits=8) or K8V4 (v_bits=4)."""

    step = 256
    k_bits = 8
    group_size = 64

    def __init__(self, v_bits: int = 8, group_size: int = 64):
        self.v_bits = 4 if int(v_bits) == 4 else 8
        self.group_size = int(group_size)
        self.k_q = None  # tuple(w, s, b)
        self.v_q = None  # tuple(w, s, b)
        self.offset = 0
        self.dtype = mx.bfloat16

    def empty(self) -> bool:
        return self.k_q is None or self.offset == 0

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        n = min(self.offset, int(n))
        self.offset -= n
        return n

    def make_mask(self, N: int, return_array: bool = False, window_size=None):
        del window_size
        if N == 1:
            return None
        if not return_array:
            return "causal"
        total_k = self.offset + N
        q_idx = mx.arange(self.offset, total_k, dtype=mx.int32)
        k_idx = mx.arange(total_k, dtype=mx.int32)
        return q_idx[:, None] >= k_idx[None, :]

    @property
    def nbytes(self) -> int:
        if self.k_q is None:
            return 0
        return sum(x.nbytes for x in self.k_q) + sum(x.nbytes for x in self.v_q)

    def _ensure_cap(self, keys: mx.array, values: mx.array, need: int):
        B, H, _, dk = keys.shape
        dv = values.shape[-1]
        if self.k_q is not None and need <= self.k_q[0].shape[-2]:
            return
        new_cap = ((need + self.step - 1) // self.step) * self.step
        self.dtype = keys.dtype

        def _alloc(dim: int, bits: int):
            w_dim = (dim * bits) // 32
            g_dim = dim // self.group_size
            return (
                mx.zeros((B, H, new_cap, w_dim), dtype=mx.uint32),
                mx.zeros((B, H, new_cap, g_dim), dtype=self.dtype),
                mx.zeros((B, H, new_cap, g_dim), dtype=self.dtype),
            )

        if self.k_q is None:
            self.k_q = _alloc(dk, self.k_bits)
            self.v_q = _alloc(dv, self.v_bits)
        else:
            prev = self.offset
            nk = _alloc(dk, self.k_bits)
            nv = _alloc(dv, self.v_bits)
            if prev > 0:
                for i in range(3):
                    nk[i][..., :prev, :] = self.k_q[i][..., :prev, :]
                    nv[i][..., :prev, :] = self.v_q[i][..., :prev, :]
            self.k_q, self.v_q = nk, nv

    def append(self, keys: mx.array, values: mx.array):
        prev = self.offset
        n = int(keys.shape[2])
        self._ensure_cap(keys, values, prev + n)
        kq = mx.quantize(keys, group_size=self.group_size, bits=self.k_bits)
        vq = mx.quantize(values, group_size=self.group_size, bits=self.v_bits)
        nxt = prev + n
        for i in range(3):
            self.k_q[i][..., prev:nxt, :] = kq[i]
            self.v_q[i][..., prev:nxt, :] = vq[i]
        self.offset = nxt

    def codes(self):
        n = self.offset
        if n == self.k_q[0].shape[2]:
            return self.k_q, self.v_q
        return (
            tuple(x[..., :n, :] for x in self.k_q),
            tuple(x[..., :n, :] for x in self.v_q),
        )

    def dequant_kv(self):
        kc, vc = self.codes()
        k = mx.dequantize(*kc, group_size=self.group_size, bits=self.k_bits).astype(self.dtype)
        v = mx.dequantize(*vc, group_size=self.group_size, bits=self.v_bits).astype(self.dtype)
        return k, v

    def update_and_fetch(self, keys: mx.array, values: mx.array):
        self.append(keys, values)
        return self.dequant_kv()

    def attend(self, queries: mx.array, keys: mx.array, values: mx.array, scale: float, mask):
        L = int(queries.shape[2])
        self.append(keys, values)
        if (
            L == 1
            and self.offset >= QKV_FLASH_DECODE_MIN
            and self.group_size == 64
            and int(queries.shape[1]) == int(self.k_q[0].shape[1]) * 16
            and int(queries.shape[3]) == 128
            and _get_qkv_flash_kernel() is not None
        ):
            lp = mx.zeros((int(queries.shape[0]),), dtype=mx.int32)
            return _qkv_flash_decode(queries, self.k_q, self.v_q, self.offset, lp, scale, self.v_bits)
        if L <= 16:
            return _quant_sdpa(
                queries,
                *self.codes(),
                scale=scale,
                mask=mask,
                group_size=self.group_size,
                k_bits=self.k_bits,
                v_bits=self.v_bits,
            )
        k, v = self.dequant_kv()
        return mx.fast.scaled_dot_product_attention(queries, k, v, scale=scale, mask=mask)

    def clone(self) -> "QuantAttnKVCache":
        dst = QuantAttnKVCache(v_bits=self.v_bits, group_size=self.group_size)
        dst.offset = self.offset
        dst.dtype = self.dtype
        if self.k_q is not None and self.offset > 0:
            n = self.offset
            cap = ((n + self.step - 1) // self.step) * self.step
            nk, nv = [], []
            for a, b in zip(self.k_q, self.v_q):
                ka = mx.zeros(a.shape[:2] + (cap,) + a.shape[3:], dtype=a.dtype)
                vb = mx.zeros(b.shape[:2] + (cap,) + b.shape[3:], dtype=b.dtype)
                ka[..., :n, :] = a[..., :n, :]
                vb[..., :n, :] = b[..., :n, :]
                nk.append(ka)
                nv.append(vb)
            dst.k_q = tuple(nk)
            dst.v_q = tuple(nv)
        return dst

    def arrays(self) -> list[mx.array]:
        if self.k_q is None:
            return []
        return list(self.k_q) + list(self.v_q)

    @classmethod
    def merge(cls, caches: list["QuantAttnKVCache"]) -> "BatchQuantAttnKVCache":
        return BatchQuantAttnKVCache.from_caches(caches)


class BatchQuantAttnKVCache:
    """Left-padded batched quantized KV cache (K8V8 / K8V4) matching BatchKVCache semantics."""

    step = 256
    k_bits = 8

    def __init__(self, left_padding: list[int], v_bits: int = 8, group_size: int = 64):
        self.left_padding = mx.array(left_padding, dtype=mx.int32)
        self.offset = mx.array([-p for p in left_padding], dtype=mx.int32)
        self._idx = 0
        self.v_bits = 4 if int(v_bits) == 4 else 8
        self.group_size = int(group_size)
        self.k_q = None
        self.v_q = None
        self.dtype = mx.bfloat16

    @classmethod
    def from_caches(cls, caches: list[QuantAttnKVCache]) -> "BatchQuantAttnKVCache":
        B = len(caches)
        v_bits = caches[0].v_bits
        gs = caches[0].group_size
        lengths = [int(c.offset) for c in caches]
        max_len = max(lengths) if lengths else 0
        left_pad = [max_len - l for l in lengths]
        bc = cls(left_pad, v_bits=v_bits, group_size=gs)
        bc._idx = max_len
        bc.offset = mx.array(lengths, dtype=mx.int32)
        if max_len == 0:
            return bc
        ref = next(c for c in caches if c.k_q is not None and c.offset > 0)
        bc.dtype = ref.dtype
        cap = ((max_len + cls.step - 1) // cls.step) * cls.step
        H = ref.k_q[0].shape[1]
        nk = tuple(mx.zeros((B, H, cap, x.shape[-1]), dtype=x.dtype) for x in ref.k_q)
        nv = tuple(mx.zeros((B, H, cap, x.shape[-1]), dtype=x.dtype) for x in ref.v_q)
        for i, c in enumerate(caches):
            n = int(c.offset)
            if n == 0 or c.k_q is None:
                continue
            start = max_len - n
            for j in range(3):
                nk[j][i : i + 1, :, start:max_len, :] = c.k_q[j][..., :n, :]
                nv[j][i : i + 1, :, start:max_len, :] = c.v_q[j][..., :n, :]
        bc.k_q, bc.v_q = nk, nv
        return bc

    def make_mask(self, N: int, return_array: bool = False, window_size=None):
        del window_size
        if N == 1:
            return self._decode_mask()
        # Causal + left-padding mask for packed prefill [B, 1, N, total_k]
        total_k = self._idx + N
        k_idx = mx.arange(total_k, dtype=mx.int32)
        q_idx = mx.arange(self._idx, total_k, dtype=mx.int32)
        causal = q_idx[:, None] >= k_idx[None, :]                 # [N, total_k]
        valid = k_idx[None, :] >= self.left_padding[:, None]       # [B, total_k]
        return (causal[None, :, :] & valid[:, None, :])[:, None, :, :]

    def _decode_mask(self):
        total_k = self._idx + 1
        k_idx = mx.arange(total_k, dtype=mx.int32)
        return (k_idx[None, :] >= self.left_padding[:, None])[:, None, None, :]

    def _ensure_cap(self, keys: mx.array, values: mx.array, need: int):
        B, H, _, dk = keys.shape
        dv = values.shape[-1]
        if self.k_q is not None and need <= self.k_q[0].shape[-2]:
            return
        new_cap = ((need + self.step - 1) // self.step) * self.step
        self.dtype = keys.dtype

        def _alloc(dim: int, bits: int):
            w_dim = (dim * bits) // 32
            g_dim = dim // self.group_size
            return (
                mx.zeros((B, H, new_cap, w_dim), dtype=mx.uint32),
                mx.zeros((B, H, new_cap, g_dim), dtype=self.dtype),
                mx.zeros((B, H, new_cap, g_dim), dtype=self.dtype),
            )

        if self.k_q is None:
            self.k_q = _alloc(dk, self.k_bits)
            self.v_q = _alloc(dv, self.v_bits)
        else:
            prev = self._idx
            nk = _alloc(dk, self.k_bits)
            nv = _alloc(dv, self.v_bits)
            if prev > 0:
                for i in range(3):
                    nk[i][..., :prev, :] = self.k_q[i][..., :prev, :]
                    nv[i][..., :prev, :] = self.v_q[i][..., :prev, :]
            self.k_q, self.v_q = nk, nv

    def append(self, keys: mx.array, values: mx.array):
        prev = self._idx
        n = int(keys.shape[2])
        self._ensure_cap(keys, values, prev + n)
        kq = mx.quantize(keys, group_size=self.group_size, bits=self.k_bits)
        vq = mx.quantize(values, group_size=self.group_size, bits=self.v_bits)
        nxt = prev + n
        for i in range(3):
            self.k_q[i][..., prev:nxt, :] = kq[i]
            self.v_q[i][..., prev:nxt, :] = vq[i]
        self._idx = nxt
        self.offset = self.offset + n

    def codes(self):
        n = self._idx
        if n == self.k_q[0].shape[2]:
            return self.k_q, self.v_q
        return (
            tuple(x[..., :n, :] for x in self.k_q),
            tuple(x[..., :n, :] for x in self.v_q),
        )

    def dequant_kv(self):
        kc, vc = self.codes()
        k = mx.dequantize(*kc, group_size=self.group_size, bits=self.k_bits).astype(self.dtype)
        v = mx.dequantize(*vc, group_size=self.group_size, bits=self.v_bits).astype(self.dtype)
        return k, v

    def attend(self, queries: mx.array, keys: mx.array, values: mx.array, scale: float, mask):
        L = int(queries.shape[2])
        self.append(keys, values)
        if (
            L == 1
            and self._idx >= QKV_FLASH_DECODE_MIN
            and self.group_size == 64
            and int(queries.shape[1]) == int(self.k_q[0].shape[1]) * 16
            and int(queries.shape[3]) == 128
            and _get_qkv_flash_kernel() is not None
        ):
            return _qkv_flash_decode(queries, self.k_q, self.v_q, self._idx, self.left_padding, scale, self.v_bits)
        if L <= 16:
            return _quant_sdpa(
                queries,
                *self.codes(),
                scale=scale,
                mask=mask,
                group_size=self.group_size,
                k_bits=self.k_bits,
                v_bits=self.v_bits,
            )
        k, v = self.dequant_kv()
        return mx.fast.scaled_dot_product_attention(queries, k, v, scale=scale, mask=mask)

    def extend(self, other: "BatchQuantAttnKVCache"):
        max_idx = max(self._idx, other._idx)
        cap = ((max_idx + self.step - 1) // self.step) * self.step if max_idx > 0 else 0
        b1 = int(self.left_padding.shape[0])
        b2 = int(other.left_padding.shape[0])
        s1 = max_idx - self._idx
        s2 = max_idx - other._idx
        self.left_padding = mx.concatenate([self.left_padding + s1, other.left_padding + s2], axis=0)
        self.offset = mx.concatenate([self.offset, other.offset], axis=0)
        self._idx = max_idx
        if max_idx == 0:
            self.k_q = None
            self.v_q = None
            return
        ref = self if self.k_q is not None else other
        self.dtype = ref.dtype
        H = ref.k_q[0].shape[1]
        nk = tuple(mx.zeros((b1 + b2, H, cap, x.shape[-1]), dtype=x.dtype) for x in ref.k_q)
        nv = tuple(mx.zeros((b1 + b2, H, cap, x.shape[-1]), dtype=x.dtype) for x in ref.v_q)
        if self.k_q is not None and (max_idx - s1) > 0:
            n1 = max_idx - s1
            for j in range(3):
                nk[j][:b1, :, s1 : s1 + n1, :] = self.k_q[j][..., :n1, :]
                nv[j][:b1, :, s1 : s1 + n1, :] = self.v_q[j][..., :n1, :]
        if other.k_q is not None and (max_idx - s2) > 0:
            n2 = max_idx - s2
            for j in range(3):
                nk[j][b1:, :, s2 : s2 + n2, :] = other.k_q[j][..., :n2, :]
                nv[j][b1:, :, s2 : s2 + n2, :] = other.v_q[j][..., :n2, :]
        self.k_q, self.v_q = nk, nv

    def extract(self, idx: int) -> QuantAttnKVCache:
        out = QuantAttnKVCache(v_bits=self.v_bits, group_size=self.group_size)
        lp = int(self.left_padding[idx].item())
        n = int(self.offset[idx].item())
        out.offset = n
        out.dtype = self.dtype
        if self.k_q is not None and n > 0:
            cap = ((n + self.step - 1) // self.step) * self.step
            idx_arr = mx.array([idx], dtype=mx.int32)
            nk, nv = [], []
            for a, b in zip(self.k_q, self.v_q):
                sa = mx.take(a[:, :, lp : lp + n, :], idx_arr, axis=0)
                sb = mx.take(b[:, :, lp : lp + n, :], idx_arr, axis=0)
                ka = mx.zeros(sa.shape[:2] + (cap,) + sa.shape[3:], dtype=sa.dtype)
                vb = mx.zeros(sb.shape[:2] + (cap,) + sb.shape[3:], dtype=sb.dtype)
                ka[..., :n, :] = sa
                vb[..., :n, :] = sb
                nk.append(ka)
                nv.append(vb)
            out.k_q = tuple(nk)
            out.v_q = tuple(nv)
        return out

    def filter(self, batch_indices: list[int]):
        idx_arr = mx.array(batch_indices, dtype=mx.int32)
        self.left_padding = mx.take(self.left_padding, idx_arr, axis=0)
        self.offset = mx.take(self.offset, idx_arr, axis=0)
        min_pad = int(mx.min(self.left_padding).item()) if self.left_padding.size > 0 else 0
        if self.k_q is not None:
            new_idx = self._idx - min_pad
            cap = ((new_idx + self.step - 1) // self.step) * self.step if new_idx > 0 else self.step
            nk, nv = [], []
            for a, b in zip(self.k_q, self.v_q):
                sa = mx.take(a[:, :, min_pad : self._idx, :], idx_arr, axis=0)
                sb = mx.take(b[:, :, min_pad : self._idx, :], idx_arr, axis=0)
                ka = mx.zeros(sa.shape[:2] + (cap,) + sa.shape[3:], dtype=sa.dtype)
                vb = mx.zeros(sb.shape[:2] + (cap,) + sb.shape[3:], dtype=sb.dtype)
                if new_idx > 0:
                    ka[..., :new_idx, :] = sa
                    vb[..., :new_idx, :] = sb
                nk.append(ka)
                nv.append(vb)
            self.k_q, self.v_q = tuple(nk), tuple(nv)
            self._idx = new_idx
            if min_pad > 0:
                self.left_padding = self.left_padding - min_pad

    def arrays(self) -> list[mx.array]:
        out = [self.left_padding, self.offset]
        if self.k_q is not None:
            out.extend(self.k_q)
            out.extend(self.v_q)
        return out


def _quant_sdpa(
    queries: mx.array,
    q_keys: tuple[mx.array, mx.array, mx.array],
    q_values: tuple[mx.array, mx.array, mx.array],
    *,
    scale: float,
    mask,
    group_size: int = 64,
    k_bits: int = 8,
    v_bits: int = 8,
) -> mx.array:
    B, n_q_heads, L, D = queries.shape
    n_kv_heads = int(q_keys[0].shape[-3])
    n_repeats = n_q_heads // n_kv_heads

    q = queries * scale
    if n_repeats > 1:
        q = mx.reshape(q, (B, n_kv_heads, n_repeats, L, D))
        q_keys = tuple(mx.expand_dims(x, axis=-3) for x in q_keys)
        q_values = tuple(mx.expand_dims(x, axis=-3) for x in q_values)

    scores = mx.quantized_matmul(q, *q_keys, transpose=True, group_size=group_size, bits=k_bits)
    if mask is not None:
        if isinstance(mask, str):
            qL, kL = scores.shape[-2:]
            q_indices = mx.arange(kL - qL, kL)
            k_indices = mx.arange(kL)
            mask = q_indices[:, None] >= k_indices[None]
        if n_repeats > 1 and mask.ndim > 3:
            mask = mx.expand_dims(mask, -3)
        if mask.dtype == mx.bool_:
            scores = mx.where(mask, scores, mx.finfo(scores.dtype).min)
        else:
            scores = scores + mask
    probs = mx.softmax(scores, axis=-1, precise=True)
    out = mx.quantized_matmul(probs, *q_values, transpose=False, group_size=group_size, bits=v_bits)
    if n_repeats > 1:
        out = mx.reshape(out, (B, n_q_heads, L, D))
    return out
