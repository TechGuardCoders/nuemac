"""8-bit K/V for Qwen4's QSA attention layers: one sequence (Q8Cache) and a ragged decode batch (Q8Batch).

Why: the 10 full-attention layers' K/V is most of a sequence's cache (bf16: 2 KiB a token a layer, of ~2.3 KiB with
the indexer keys). Stored as 8-bit affine codes (group 64) it is 1088 bytes, so the same memory holds ~1.7x the
context. QSA decode attends only the ~2K keys its indexer selects, so a step gathers those rows' codes, scales and
biases and dequantizes just them: the cost per step doesn't grow with the context (oMLX's own QSAQuantizedKVCache
dequantizes every stored key each step instead: 87 -> 51 tok/s at 48K on an M4 Max).

What stays as oMLX has it: the indexer (raw keys bf16, so the blocks it selects are chosen exactly as in the bf16
cache), the selection functions, the projections and norms, the SDPA kernel. What is new:
- Q8Cache: oMLX's QSAQuantizedKVCache with capacity reserved once (no doubling) and the attention routes below.
- Q8Batch: oMLX's BatchQSAKVCache (padded indexer bank, pooled-block bank, batched selection) whose K/V lives in a
  ragged 8-bit pool (RaggedQ8KV): every row keeps only its own tokens in one buffer per layer, so a batch holding a
  200K-token conversation and fifteen short ones stores 200K + 15 short rows of K/V, not 16 x 200K. It reports the
  padded geometry (left_padding, offset, _idx) the indexer bank expects.
- Attention routes for both cache types (patched into Qwen4ExpAttention.__call__): decode (one row, or a batch),
  prompt chunks and MTP verify windows. Prompt chunks dequantize the cache once per chunk (cheap next to a chunk's
  compute) and run oMLX's gathered-prefill kernel; decode and verify gather only the selected rows.

Credit: the QSA cache, indexer, selection and kernels are oMLX's (omlx/patches/mlx_vlm_qwen4_exp_compat); this file
only stores K/V differently and routes attention over it.
"""
import logging
import math
import os

import mlx.core as mx

log = logging.getLogger("nuemac.qwen4")

GROUP, BITS = 64, 8
# Decode/verify attention straight from the codes (nuekernels/qsa8.py: split-K flash decoding with dequantization in
# the dot product): 16 rows x 2K keys 1.19 -> 0.40 ms a layer on an M4 Max. NUEMAC_QSA8_KERNEL=0: the MLX route
# (gather, dequantize, SDPA).
USE_KERNEL = os.environ.get("NUEMAC_QSA8_KERNEL", "1") != "0"
KERNEL_CFG = dict(chunk=256, sg=4, rt=2)
KV_STEP = 4096            # single-sequence growth past the reserved length
ROW_SLACK = 1024          # spare keys a row gets in the batch pool on joining or growing
_PATCHED = False
Q8Cache = Q8Batch = RaggedQ8KV = None


def _deq(parts):
    return mx.dequantize(*parts, group_size=GROUP, bits=BITS)


def _round(n, step):
    return -(-int(n) // step) * step


# ---- caches ---------------------------------------------------------------------------------------------------------
def _classes():
    from mlx_vlm.models.qwen4_exp import cache as C
    from mlx_vlm.models.qwen4_exp import language as L

    class _Q8Cache(L.QSAQuantizedKVCache):
        """One sequence's 8-bit QSA cache. Capacity: the reserved length (reserve_kv, the engine's cache band) in one
        allocation, then KV_STEP at a time; never doubled."""

        def __init__(self):
            super().__init__(group_size=GROUP, bits=BITS)
            self._kv_reserve = 0

        def reserve_kv(self, n):
            self._kv_reserve = max(getattr(self, "_kv_reserve", 0), int(n))

        @property
        def capacity(self):
            return 0 if self.keys is None else int(self.keys[0].shape[2])

        def _ensure(self, keys, values, needed):
            cap = self.capacity
            if needed <= cap:
                return
            new = _round(max(needed, getattr(self, "_kv_reserve", 0)), KV_STEP)
            B, H = keys.shape[:2]

            def alloc(dim, old):
                parts = (mx.zeros((B, H, new, dim * BITS // 32), mx.uint32),
                         mx.zeros((B, H, new, dim // GROUP), keys.dtype),
                         mx.zeros((B, H, new, dim // GROUP), keys.dtype))
                if old is not None and self.offset:
                    for p, o in zip(parts, old):
                        p[..., : self.offset, :] = o[..., : self.offset, :]
                return parts

            self.keys = alloc(keys.shape[-1], self.keys)
            self.values = alloc(values.shape[-1], self.values)
            self._geometric_capacity_managed = False

        def update_and_fetch(self, keys, values):
            prev, n = self.offset, keys.shape[2]
            self._ensure(keys, values, prev + n)
            qk = mx.quantize(keys, group_size=GROUP, bits=BITS)
            qv = mx.quantize(values, group_size=GROUP, bits=BITS)
            for i in range(3):
                self.keys[i][..., prev: prev + n, :] = qk[i]
                self.values[i][..., prev: prev + n, :] = qv[i]
            self.offset = prev + n
            return (tuple(x[..., : self.offset, :] for x in self.keys),
                    tuple(x[..., : self.offset, :] for x in self.values))

        def extract(self, idx):
            c = super().extract(idx)
            c.__class__ = _Q8Cache
            c._kv_reserve = 0
            return c

        def to_batch(self, left_padding):
            raise NotImplementedError("Q8Cache joins a decode batch through Q8Batch.merge")

        @classmethod
        def merge(cls, caches):
            return _Q8Batch.merge(caches)

    class _RaggedQ8KV:
        """Batch K/V in one 8-bit pool per layer: parts (codes, scales, biases) of shape [P, H, d]; row b owns
        pool rows base[b] .. base[b] + cap[b] and has lens[b] keys. Lengths are tracked on the host (every append
        adds the same count to every row; trim takes the same from every row), so no step reads the GPU.
        Geometry as BatchKVCache reports it: _idx = longest row, left_padding[b] = _idx - lens[b], offset = lens."""

        def __init__(self):
            self.kp = self.vp = None
            self.base, self.cap, self.lens = [], [], []
            self._idx = 0
            self._right_padding = None
            self._dev = None                 # (base, lens) as device arrays, rebuilt when they change

        # geometry
        @property
        def left_padding(self):
            return mx.array([self._idx - n for n in self.lens], dtype=mx.int32)

        @property
        def offset(self):
            return mx.array(self.lens, dtype=mx.int32)

        @property
        def keys(self):
            return self.kp

        @property
        def values(self):
            return self.vp

        def pads(self):
            return [self._idx - n for n in self.lens]

        def size(self):
            return self._idx

        def empty(self):
            return self.kp is None

        @property
        def batch_size(self):
            return len(self.lens)

        def is_single_row(self):
            return len(self.lens) == 1

        def is_trimmable(self):
            return True

        @property
        def nbytes(self):
            if self.kp is None:
                return 0
            return sum(p.nbytes for p in self.kp + self.vp)

        def make_mask(self, N, return_array=False, **kwargs):
            return C.create_causal_mask(N, offset=self._idx, left_padding=self.left_padding, **kwargs)

        def prepare(self, *, left_padding=None, lengths=None, right_padding=None):
            if (left_padding is not None and max(left_padding) > 0) or (right_padding is not None
                                                                         and max(right_padding) > 0):
                raise NotImplementedError("ragged 8-bit batch: padded prefill is not supported")

        def finalize(self):
            pass

        @property
        def state(self):
            raise NotImplementedError("ragged 8-bit batch has no flat state; extract rows instead")

        # layout
        def _layout(self, rows, caps):
            """New pool from rows: list of (kparts, vparts, length) with parts [n, H, d] (or None, 0)."""
            sample = next(r for r in rows if r[0] is not None)
            base, total = [], 0
            for c in caps:
                base.append(total)
                total += c

            def build(which):
                out = []
                for i, ref in enumerate(sample[which]):
                    buf = mx.zeros((total, *ref.shape[1:]), ref.dtype)
                    for b, r in zip(base, rows):
                        if r[2]:
                            buf[b: b + r[2]] = r[which][i][: r[2]]
                    out.append(buf)
                return tuple(out)

            self.kp, self.vp = build(0), build(1)
            mx.eval(self.kp, self.vp)
            self.base, self.cap = base, list(caps)
            self._dev = None

        def _rows(self, keep=None):
            keep = range(len(self.lens)) if keep is None else keep
            out = []
            for b in keep:
                s, n = self.base[b], self.lens[b]
                out.append((tuple(p[s: s + n] for p in self.kp), tuple(p[s: s + n] for p in self.vp), n))
            return out

        def _device(self):
            if self._dev is None:
                self._dev = (mx.array(self.base, dtype=mx.int32), mx.array(self.lens, dtype=mx.int32))
            return self._dev

        def update_and_fetch(self, keys, values):
            """Append L keys to every row (keys [B, H, L, D])."""
            B, H, L, _ = keys.shape
            if any(n + L > c for n, c in zip(self.lens, self.cap)):
                caps = [max(c, _round(n + L + ROW_SLACK, 256)) for n, c in zip(self.lens, self.cap)]
                self._layout(self._rows(), caps)
            base, lens = self._device()
            at = (base + lens)[:, None] + mx.arange(L, dtype=mx.int32)[None]          # [B, L]
            at = at.reshape(-1)
            qk = mx.quantize(keys, group_size=GROUP, bits=BITS)
            qv = mx.quantize(values, group_size=GROUP, bits=BITS)
            for pool, q in zip(self.kp, qk):
                pool[at] = q.transpose(0, 2, 1, 3).reshape(B * L, H, -1)
            for pool, q in zip(self.vp, qv):
                pool[at] = q.transpose(0, 2, 1, 3).reshape(B * L, H, -1)
            self.lens = [n + L for n in self.lens]
            self._idx += L
            self._dev = None
            return None, None

        def gather(self, tokens):
            """Dequantized K and V [B, H, S, D] at row-relative token indices tokens [B, S]."""
            B, S = tokens.shape
            base, _ = self._device()
            at = (base[:, None] + tokens).reshape(-1)

            def one(parts):
                g = tuple(mx.take(p, at, axis=0) for p in parts)                         # [B*S, H, d]
                return _deq(g).reshape(B, S, g[0].shape[1], -1).transpose(0, 2, 1, 3)

            return one(self.kp), one(self.vp)

        # membership (each copies the pool once, as BatchKVCache's filter/extend do)
        def filter(self, batch_indices):
            keep = batch_indices.tolist() if isinstance(batch_indices, mx.array) else list(batch_indices)
            rows, caps = self._rows(keep), [self.cap[b] for b in keep]
            self.lens = [self.lens[b] for b in keep]
            self._layout(rows, caps)
            self._idx = max(self.lens) if self.lens else 0

        def extend(self, other):
            rows = self._rows() + other._rows()
            caps = self.cap + other.cap
            self.lens = self.lens + other.lens
            self._layout(rows, caps)
            self._idx = max(self._idx, other._idx)

        def extract_parts(self, idx):
            s, n = self.base[idx], self.lens[idx]

            def one(parts):
                return tuple(mx.contiguous(p[s: s + n].transpose(1, 0, 2)[None]) for p in parts)

            return one(self.kp), one(self.vp), n

        def trim(self, n):
            n = min(n, min(self.lens) if self.lens else 0)
            self.lens = [x - n for x in self.lens]
            self._idx -= n
            self._dev = None
            return n

        @classmethod
        def from_singles(cls, caches):
            out = cls()
            rows, caps = [], []
            for c in caches:
                n = int(c.offset)
                if c.keys is None or n == 0:
                    rows.append((None, None, 0))
                else:
                    rows.append((tuple(p[0, :, :n].transpose(1, 0, 2) for p in c.keys),
                                 tuple(p[0, :, :n].transpose(1, 0, 2) for p in c.values), n))
                caps.append(_round(max(n + ROW_SLACK, getattr(c, "_kv_reserve", 0)), 256))
            out.lens = [r[2] for r in rows]
            out._idx = max(out.lens) if out.lens else 0
            if any(r[0] is not None for r in rows):
                out._layout(rows, caps)
            return out

    class _Q8Batch(L.BatchQSAKVCache):
        """oMLX's batched QSA cache (indexer bank, pooled blocks, selection) over a ragged 8-bit K/V pool."""

        def __init__(self, left_padding=()):
            super().__init__(list(left_padding))
            self.kv_cache = _RaggedQ8KV()

        def extract(self, idx):
            cache = _Q8Cache()
            k, v, n = self.kv_cache.extract_parts(idx)
            if n:
                cache.keys, cache.values, cache.offset = k, v, n
                cache._geometric_capacity_managed = False
            if self.index_keys is not None:
                pad = self.kv_cache.pads()[idx]
                keys = mx.contiguous(self.index_keys[idx: idx + 1, pad: self.index_offset])
                pos = self.index_position_ids
                pos = mx.contiguous(pos[:, idx: idx + 1, pad: self.index_offset] if pos.ndim == 3
                                    else pos[idx: idx + 1, pad: self.index_offset])
                cache._restore_indexer_state(keys, pos)
            return cache

        @classmethod
        def merge(cls, caches):
            rows = []
            for c in caches:
                if isinstance(c, cls):
                    rows.extend(c.extract(i) for i in range(c.kv_cache.batch_size))
                elif isinstance(c, _Q8Cache):
                    rows.append(c)
                else:
                    raise TypeError(f"Q8Batch cannot merge {type(c).__name__}")
            out = cls()
            out.kv_cache = _RaggedQ8KV.from_singles(rows)
            sample = next((r for r in rows if r.index_keys is not None), None)
            if sample is None:
                return out
            for r in rows:
                n = 0 if r.index_keys is None else r.index_keys.shape[1]
                if n != int(r.offset):
                    raise ValueError(f"QSA merge needs aligned K/V and indexer lengths ({int(r.offset)} vs {n})")
            widest = sample.index_position_ids
            for r in rows:
                if r.index_position_ids is not None and r.index_position_ids.ndim > widest.ndim:
                    widest = r.index_position_ids
            target = out.kv_cache.size()
            padded = [L.BatchQSAKVCache._pad_index(r, target, sample.index_keys, widest) for r in rows]
            out.index_keys = mx.concatenate([p[0] for p in padded], axis=0)
            out.index_position_ids = mx.concatenate([p[1] for p in padded], axis=1 if widest.ndim == 3 else 0)
            out.index_offset = target
            return out

    return _Q8Cache, _Q8Batch, _RaggedQ8KV


def classes():
    global Q8Cache, Q8Batch, RaggedQ8KV
    if Q8Cache is None:
        Q8Cache, Q8Batch, RaggedQ8KV = _classes()
    return Q8Cache, Q8Batch, RaggedQ8KV


def make():
    return classes()[0]()


# ---- attention ------------------------------------------------------------------------------------------------------
def _select_tokens(index_queries, pooled_index_keys, key_tokens, *, indexer_head_dim, compress_ratio, token_budget):
    """The token rows QSA decode attends for one query, in chronological order (oMLX's selection, unchanged)."""
    from mlx_vlm.models.qwen4_exp import qsa_fast as q

    max_blocks = key_tokens // compress_ratio
    block_budget = token_budget // compress_ratio
    block_scores = q._native_indexer_scores(index_queries, pooled_index_keys, head_dim=indexer_head_dim,
                                            compress_ratio=compress_ratio, mask_q_offset=key_tokens - 1)
    selected = None
    if block_scores is None:
        head_scores = q._portable_indexer_head_scores(index_queries, pooled_index_keys, indexer_head_dim)
        if index_queries.shape[1] < q._NATIVE_TOPK_MIN_ROWS:
            selected = q.decode_block_selection_tokens(head_scores, head_dim=indexer_head_dim, key_tokens=key_tokens,
                                                       compress_ratio=compress_ratio, block_topk=block_budget)
        if selected is None:
            block_scores = mx.sum(mx.maximum(head_scores, 0), axis=-2) / math.sqrt(indexer_head_dim)
    if selected is None:
        blocks = q._native_topk_indices(block_scores, block_budget)
        if blocks is None:
            blocks = mx.argpartition(block_scores, kth=-block_budget, axis=-1)[..., -block_budget:].astype(mx.int32)
        blocks = mx.sort(blocks, axis=-1)
        selected = (blocks[..., None] * compress_ratio
                    + mx.arange(compress_ratio, dtype=mx.int32)).reshape(1, block_budget * compress_ratio)
        complete = max_blocks * compress_ratio
        if complete < key_tokens:
            selected = mx.concatenate((selected, mx.arange(complete, key_tokens, dtype=mx.int32)[None]), axis=-1)
    return selected


def _take_deq(parts, rows):
    """Rows (int32 [S]) of a single cache's parts [1, H, N, d], dequantized: [1, H, S, D]."""
    return _deq(tuple(mx.take(p, rows, axis=2) for p in parts))


def _indexer_inputs(self, x, verify):
    from mlx_vlm.speculative.ops.linear import _target_verify_linear

    ix = self.indexer
    b, n = x.shape[:2]
    proj = (_target_verify_linear(ix.index_qk_proj, x) if verify else ix.index_qk_proj(x))
    proj = proj.reshape(b, n, ix.n_heads + ix.kv_heads, ix.head_dim)
    return proj[:, :, : ix.n_heads], proj[:, :, ix.n_heads:].squeeze(2)


def _single(self, x, cache, position_ids, verify):
    """Q8Cache: decode (1 row), prompt chunk, or MTP verify window (rows attend as serial decode steps would)."""
    from mlx_vlm.models.qwen4_exp import language as L
    from mlx_vlm.models.qwen4_exp import qsa_fast as q
    from mlx_vlm.speculative.ops.linear import _target_verify_linear, _target_verify_linears

    ix = self.indexer
    ratio, budget = ix.compress_ratio, ix.token_budget
    batch, length, _ = x.shape
    past = cache.offset
    q_out, k_new, v_new = (_target_verify_linears((self.q_proj, self.k_proj, self.v_proj), x) if verify
                           else (self.q_proj(x), self.k_proj(x), self.v_proj(x)))
    text_pos, rotary_pos = L._split_text_mrope_positions(position_ids, batch, length, past)
    queries, kq, vq, gate, _ = self._prepare_projected_qkv(q_out, k_new, v_new, cache, rotary_pos, None, None)
    iq_raw, raw_keys = _indexer_inputs(self, x, verify)
    iq = ix.q_layernorm(iq_raw).transpose(0, 2, 1, 3)
    iq = ix._apply_rope(iq, text_pos).transpose(0, 2, 1, 3)
    pooled = lambda: cache.pooled_indexer_keys(ratio, ix.k_layernorm, ix._apply_rope, cache_tag=ix)  # noqa: E731

    if length == 1 or verify:
        outs = []
        for row in range(length):
            n = past + row + 1
            cache.update_indexer(raw_keys[:, row: row + 1], text_pos[..., row: row + 1])
            qrow = mx.contiguous(queries[:, :, row: row + 1])
            sel = None
            if n // ratio > ix.block_topk:
                sel = _select_tokens(iq[:, row: row + 1], pooled(), n, indexer_head_dim=ix.head_dim,
                                     compress_ratio=ratio, token_budget=budget)[0]
            if USE_KERNEL:
                from nuekernels import qsa8

                at = (sel if sel is not None else mx.arange(n, dtype=mx.int32))[None]
                o = qsa8.attend(qrow, cache.keys, cache.values, at, self.num_key_value_heads, 1, cache.capacity,
                                self.scale, **KERNEL_CFG)
            else:
                if sel is not None:
                    k, v = _take_deq(kq, sel), _take_deq(vq, sel)
                else:
                    k, v = _deq(tuple(p[..., :n, :] for p in kq)), _deq(tuple(p[..., :n, :] for p in vq))
                o = q._decode_qsa_sdpa(qrow, k.astype(qrow.dtype), v.astype(qrow.dtype), self.scale)
            outs.append(o.transpose(0, 2, 1, 3))
        out = outs[0] if length == 1 else mx.concatenate(outs, axis=1)
    else:
        raw_all, pos_all = cache.update_indexer(raw_keys, text_pos)
        pk = pooled()
        k_all, v_all = _deq(kq).astype(queries.dtype), _deq(vq).astype(queries.dtype)
        dense = min(length, max(0, budget + ratio - 1 - past))
        if length - dense == 1:
            dense -= 1
        outs = []
        if dense:
            outs.append(mx.fast.scaled_dot_product_attention(
                queries[:, :, :dense], k_all[:, :, : past + dense], v_all[:, :, : past + dense],
                scale=self.scale, mask="causal").transpose(0, 2, 1, 3))
        if dense < length:
            outs.append(q.contiguous_causal_gathered_qsa(
                queries[:, :, dense:], k_all, v_all, iq[:, dense:], raw_all, pos_all,
                num_query_heads=self.num_attention_heads, num_key_value_heads=self.num_key_value_heads,
                head_dim=self.head_dim, indexer_head_dim=ix.head_dim, compress_ratio=ratio, token_budget=budget,
                index_key_norm=ix.k_layernorm, apply_index_rope=ix._apply_rope, pooled_index_keys=pk))
        out = outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=1)
    out = out.reshape(batch, length, -1) * mx.sigmoid(gate)
    return _target_verify_linear(self.o_proj, out) if verify else self.o_proj(out)


def _select_batch(iq, bank, needed, visible, ratio, topk):
    """oMLX's batched_causal_block_selection for one query a row, with the block scores from the qsa8 kernel (read
    from the bf16 bank in place instead of an FP32 copy of it). Returns row-relative tokens [B, S] and validity."""
    from nuekernels import qsa8

    complete = visible // ratio
    scores = qsa8.index_scores(iq, bank, needed, complete)
    chosen = mx.sort(mx.argpartition(scores, kth=-topk, axis=-1)[..., -topk:].astype(mx.int32), axis=-1)
    B = chosen.shape[0]
    tokens = (chosen[..., None] * ratio + mx.arange(ratio, dtype=mx.int32)).reshape(B, topk * ratio)
    tail = complete[:, None] * ratio + mx.arange(ratio - 1, dtype=mx.int32)
    valid = mx.concatenate([mx.repeat(chosen < complete[:, None], ratio, axis=-1), tail < visible[:, None]], axis=-1)
    return mx.where(valid, mx.concatenate([tokens, tail], axis=-1), 0), valid


def _batch(self, x, cache, position_ids):
    """Q8Batch decode step: every row's selected keys gathered from the ragged pool, one SDPA."""
    from mlx_vlm.models.qwen4_exp import qsa_fast as q

    batch, length, _ = x.shape
    if length != 1:
        raise NotImplementedError("Q8Batch runs decode steps only (prompts are read one sequence at a time)")
    ix = self.indexer
    ratio = ix.compress_ratio
    kv = cache.kv_cache
    pads = kv.pads()
    iq_raw, raw_keys = _indexer_inputs(self, x, False)
    positions = position_ids if position_ids is not None else ix._default_position_ids(batch, cache.offset, 1)
    cache.update_indexer(raw_keys, positions)
    iq = ix._apply_rope(ix.q_layernorm(iq_raw).transpose(0, 2, 1, 3), positions)
    queries, _, _, gate, _ = self._prepare_projected_qkv(self.q_proj(x), self.k_proj(x), self.v_proj(x), cache,
                                                         position_ids, None, None)
    lens = kv.lens                                     # after the append: each row's keys incl. this step's
    if any(n // ratio > ix.block_topk for n in lens):
        pooled = cache.pooled_indexer_rows(pads, ratio, ix.k_layernorm, ix._apply_rope, cache_tag=ix)
        visible = mx.array(lens, dtype=mx.int32)[:, None]
        bank = cache._pooled_bank.keys
        if USE_KERNEL and bank is not None and bank.dtype == iq.dtype == mx.bfloat16:
            tokens, valid = _select_batch(iq, bank, pooled.shape[1], visible[:, 0], ratio, ix.block_topk)
        else:
            tokens, valid = q.batched_causal_block_selection(iq, pooled, visible, compress_ratio=ratio,
                                                             block_topk=ix.block_topk, indexer_head_dim=ix.head_dim)
            tokens, valid = tokens[:, 0], valid[:, 0]
    else:
        width = max(lens)
        cols = mx.arange(width, dtype=mx.int32)[None]
        n = mx.array(lens, dtype=mx.int32)[:, None]
        valid = cols < n
        tokens = mx.where(valid, cols, 0)
    if USE_KERNEL:
        from nuekernels import qsa8

        base, _ = kv._device()
        at = mx.where(valid, base[:, None] + tokens, -1)
        out = qsa8.attend(queries, kv.kp, kv.vp, at, self.num_key_value_heads, self.num_key_value_heads, 1,
                          self.scale, **KERNEL_CFG)
    else:
        k, v = kv.gather(tokens)
        k, v = k.astype(queries.dtype), v.astype(queries.dtype)
        out = mx.fast.scaled_dot_product_attention(queries, k, v, scale=self.scale, mask=valid[:, None, None])
    out = out.transpose(0, 2, 1, 3).reshape(batch, length, -1)
    return self.o_proj(out * mx.sigmoid(gate))


def install():
    """Route Qwen4ExpAttention calls on Q8Cache / Q8Batch to the paths above (others are untouched)."""
    global _PATCHED
    if _PATCHED:
        return
    from mlx_vlm.models.qwen4_exp import language as L

    single_t, batch_t, _ = classes()
    Attn = L.Qwen4ExpAttention
    orig_call = Attn.__call__

    def call(self, x, mask=None, cache=None, position_ids=None, position_embeddings=None, target_verify=False):
        t = type(cache)
        if t is single_t or t is batch_t:
            if position_embeddings is not None or x.ndim != 3:
                raise NotImplementedError("8-bit QSA cache: text positions only")
            if t is single_t:
                if x.shape[0] != 1:
                    raise NotImplementedError("Q8Cache holds one sequence")
                return _single(self, x, cache, position_ids, bool(target_verify))
            return _batch(self, x, cache, position_ids)
        return orig_call(self, x, mask=mask, cache=cache, position_ids=position_ids,
                         position_embeddings=position_embeddings, target_verify=target_verify)

    Attn.__call__ = call
    _PATCHED = True
    log.info("qwen4: 8-bit K/V cache routes installed")
