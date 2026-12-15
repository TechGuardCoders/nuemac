"""8-bit K / 8-or-4-bit V cache for Qwen4's QSA attention layers: single sequence (Q8Cache) and
ragged decode batch (Q8Batch) with compacted rolling-tail indexer and zero-copy shared-prefix pool.

Memory per token across all 10 QSA layers (head_dim=256, 2 KV heads, group_size=64):
- Raw BF16 cache + full raw indexer (stock oMLX):         ~31.3 KB/tok
- K8V8 + full raw indexer (previous Nuemac):              ~14.2 KB/tok
- K8V8 + compacted rolling-tail indexer (bit-exact):      ~11.5 KB/tok (+23% pool)
- K8V4 (8-bit K, 4-bit V) + compacted indexer:             ~8.96 KB/tok (+58% pool!)
- Plus zero-copy shared-prefix deduplication in RaggedQ8KV: N concurrent agents sharing a P-token
  system+tools prefix store those P tokens ONCE in the active GPU pool instead of N times.

Credit: the QSA cache, indexer, selection and kernels are oMLX's (omlx/patches/mlx_vlm_qwen4_exp_compat);
this file stores K/V and indexer state compactly and routes attention through nuekernels/qsa8.py.
"""
import logging
import math
import os

import mlx.core as mx

log = logging.getLogger("nuemac.qwen4")

GROUP = 64
K_BITS = 8
V_BITS = 8                # Set to 4 by install(v_bits=4) for K8V4 mode
USE_KERNEL = os.environ.get("NUEMAC_QSA8_KERNEL", "1") != "0"
USE_PAGED_KV = os.environ.get("NUEMAC_PAGED_KV", "1") != "0"
PAGE_SIZE = 256           # Paged KV block size (power of 2 for shift/mask)
PAGE_SHIFT = 8
PAGE_MASK = PAGE_SIZE - 1
GROW_PAGES = 64           # Grow paged pool in 16,384-token chunks (~14 MiB/layer in K8V4)
KERNEL_CFG = dict(chunk=256, sg=4, rt=2)
KV_STEP = 4096            # single-sequence growth past the reserved length
ROW_SLACK = 1024          # spare keys a row gets in the batch pool on joining or growing
TAIL_KEEP_BLOCKS = 4      # keep 16 already-pooled raw tokens in tail for MTP/DFlash2 rollback safety
BATCH_TAIL_CAP = 64       # per-lane rolling raw indexer buffer capacity in Q8Batch
_PATCHED = False
Q8Cache = Q8Batch = RaggedQ8KV = None


def _deq_k(parts):
    return mx.dequantize(*parts, group_size=GROUP, bits=K_BITS)


def _deq_v(parts):
    vbits = 4 if parts[0].shape[-1] == 32 else 8
    return mx.dequantize(*parts, group_size=GROUP, bits=vbits)


def _round(n, step):
    return -(-int(n) // step) * step


def _pool_blocks(raw_k, raw_p, ratio, k_layernorm, apply_rope):
    """Pool complete `ratio`-token blocks from raw_k [1, nb*ratio, D] and raw_p ([1, N] or [3, 1, N])."""
    nb = int(raw_k.shape[1]) // ratio
    if nb <= 0:
        return mx.zeros((1, 0, raw_k.shape[-1]), dtype=raw_k.dtype)
    nk = k_layernorm(raw_k)[:, None, :, :]
    nk = apply_rope(nk, raw_p)[:, 0, :, :]
    return nk.reshape(1, nb, ratio, raw_k.shape[-1]).mean(axis=2).astype(raw_k.dtype)


# ---- caches ---------------------------------------------------------------------------------------------------------
def _classes():
    from mlx_vlm.models.qwen4_exp import cache as C
    from mlx_vlm.models.qwen4_exp import language as L

    class _Q8Cache(L.QSAQuantizedKVCache):
        """One sequence's compact QSA cache (8-bit K, 8-or-4-bit V, compacted rolling-tail indexer).

        Once 4-token blocks are pooled into `_pooled_index_keys` (0.64 KB/tok), earlier raw indexer
        keys + positions (2.68 KB/tok) are discarded, retaining only a rolling tail of <= 19 tokens
        for speculative rollback and incomplete block completion. Bit-exact to full raw indexer.
        """

        def __init__(self, v_bits=None):
            super().__init__(group_size=GROUP, bits=K_BITS)
            self.v_bits = V_BITS if v_bits is None else int(v_bits)
            self._kv_reserve = 0
            self._shared_pid = None       # optional (prefix_hash, prefix_len) for batch deduplication
            # Compact rolling-tail raw indexer state
            self._tail_k = None           # [1, t_len, 128] bf16
            self._tail_p = None           # [1, t_len] or [3, 1, t_len] int32
            self._tail_start = 0          # absolute position of _tail_k[:, 0] (always multiple of ratio)
            self._index_offset = 0
            self._pooled_index_keys = None
            self._pooled_index_offset = 0
            self._pooled_index_ratio = 4
            self._pooled_index_tag = None

        def reserve_kv(self, n):
            self._kv_reserve = max(getattr(self, "_kv_reserve", 0), int(n))

        def reserve_indexer(self, n):
            # Compact rolling-tail indexer never allocates full-length raw key buffers!
            self._index_reserved_tokens = int(n)

        def reserve_index_capacity(self, n):
            self._index_reserved_tokens = int(n)

        @property
        def capacity(self):
            return 0 if self.keys is None else int(self.keys[0].shape[2])

        @property
        def index_keys(self):
            return self._tail_k

        @property
        def index_position_ids(self):
            return self._tail_p

        def _ensure(self, keys, values, needed):
            cap = self.capacity
            if needed <= cap:
                return
            new = _round(max(needed, getattr(self, "_kv_reserve", 0)), KV_STEP)
            B, H = keys.shape[:2]

            def alloc(dim, bits, old):
                parts = (mx.zeros((B, H, new, dim * bits // 32), mx.uint32),
                         mx.zeros((B, H, new, dim // GROUP), keys.dtype),
                         mx.zeros((B, H, new, dim // GROUP), keys.dtype))
                if old is not None and self.offset:
                    for p, o in zip(parts, old):
                        p[..., : self.offset, :] = o[..., : self.offset, :]
                return parts

            self.keys = alloc(keys.shape[-1], K_BITS, self.keys)
            self.values = alloc(values.shape[-1], self.v_bits, self.values)
            self._geometric_capacity_managed = False

        def update_and_fetch(self, keys, values):
            prev, n = self.offset, keys.shape[2]
            self._ensure(keys, values, prev + n)
            qk = mx.quantize(keys, group_size=GROUP, bits=K_BITS)
            qv = mx.quantize(values, group_size=GROUP, bits=self.v_bits)
            for i in range(3):
                self.keys[i][..., prev: prev + n, :] = qk[i]
                self.values[i][..., prev: prev + n, :] = qv[i]
            self.offset = prev + n
            return (tuple(x[..., : self.offset, :] for x in self.keys),
                    tuple(x[..., : self.offset, :] for x in self.values))

        def update_indexer(self, keys: mx.array, position_ids: mx.array):
            if keys.ndim != 3 or position_ids.ndim not in {2, 3}:
                raise ValueError("QSA index updates require [B,S,D] keys and positions")
            if self._tail_k is None:
                self._tail_k = keys
                self._tail_p = position_ids
                self._tail_start = self._index_offset
            else:
                tp = self._tail_p
                np_ = position_ids
                if tp.ndim == 3 and np_.ndim == 2:
                    np_ = mx.broadcast_to(np_[None], (tp.shape[0], *np_.shape))
                elif tp.ndim == 2 and np_.ndim == 3:
                    tp = mx.broadcast_to(tp[None], (np_.shape[0], *tp.shape))
                self._tail_k = mx.concatenate([self._tail_k, keys], axis=1)
                self._tail_p = mx.concatenate([tp, np_], axis=-1)
            self._index_offset = self._tail_start + int(self._tail_k.shape[1])
            return self._tail_k, self._tail_p

        def pooled_indexer_keys(self, compress_ratio: int, index_key_norm, apply_index_rope, *, cache_tag=None):
            complete_blocks = self._index_offset // compress_ratio
            self._pooled_index_ratio = compress_ratio
            self._pooled_index_tag = cache_tag
            p0 = self._pooled_index_offset
            if complete_blocks > p0 and self._tail_k is not None:
                t0 = p0 * compress_ratio - self._tail_start
                t1 = complete_blocks * compress_ratio - self._tail_start
                if t0 < 0:
                    raise ValueError(f"Q8Cache compacted past requested block {p0} (tail_start={self._tail_start})")
                rk = self._tail_k[:, t0:t1, :]
                rp = self._tail_p[..., t0:t1]
                new_pooled = _pool_blocks(rk, rp, compress_ratio, index_key_norm, apply_index_rope)
                cur_cap = 0 if self._pooled_index_keys is None else int(self._pooled_index_keys.shape[1])
                if complete_blocks > cur_cap:
                    res_blks = getattr(self, "_index_reserved_tokens", 0) // compress_ratio
                    new_cap = _round(max(complete_blocks, res_blks, cur_cap + 1024), 1024)
                    nbuf = mx.zeros((1, new_cap, new_pooled.shape[-1]), dtype=new_pooled.dtype)
                    if self._pooled_index_keys is not None and p0 > 0:
                        nbuf[:, :p0, :] = self._pooled_index_keys[:, :p0, :]
                    self._pooled_index_keys = nbuf
                self._pooled_index_keys[:, p0:complete_blocks, :] = new_pooled
                self._pooled_index_offset = complete_blocks

                # Compact rolling raw tail: keep only TAIL_KEEP_BLOCKS (16 tokens) + incomplete tail (0..3)!
                keep_start = max(0, (complete_blocks - TAIL_KEEP_BLOCKS) * compress_ratio)
                drop = keep_start - self._tail_start
                if drop > 0:
                    self._tail_k = mx.contiguous(self._tail_k[:, drop:, :])
                    self._tail_p = mx.contiguous(self._tail_p[..., drop:])
                    self._tail_start = keep_start

            if self._pooled_index_keys is None or self._pooled_index_offset == 0:
                dim = 128 if self._tail_k is None else int(self._tail_k.shape[-1])
                dt = mx.bfloat16 if self._tail_k is None else self._tail_k.dtype
                return mx.zeros((1, 0, dim), dtype=dt)
            return self._pooled_index_keys[:, : self._pooled_index_offset]

        def snapshot_indexer(self):
            """Lightweight exact snapshot (<= 19 raw tail tokens + block offset) for arbitrary restore()."""
            return (
                int(self.offset),
                int(self._index_offset),
                int(self._pooled_index_offset),
                int(self._tail_start),
                mx.contiguous(self._tail_k) if self._tail_k is not None else None,
                mx.contiguous(self._tail_p) if self._tail_p is not None else None,
                self._shared_pid,
            )

        def restore_indexer_snapshot(self, snap):
            off, ix_off, po, ts, tk, tp, spid = snap
            if self.offset > off:
                self.offset = off
            self._index_offset = ix_off
            self._pooled_index_offset = po
            self._tail_start = ts
            self._tail_k = tk
            self._tail_p = tp
            self._shared_pid = spid

        def trim(self, n):
            n = min(self.offset, int(n))
            self.offset -= n
            new_ix = max(0, self._index_offset - n)
            self._index_offset = new_ix
            self._pooled_index_offset = min(self._pooled_index_offset, new_ix // self._pooled_index_ratio)
            if self._tail_k is not None:
                keep = new_ix - self._tail_start
                if keep <= 0:
                    self._tail_k = self._tail_p = None
                    self._tail_start = new_ix
                else:
                    self._tail_k = self._tail_k[:, :keep, :]
                    self._tail_p = self._tail_p[..., :keep]
            if self._shared_pid is not None and self.offset < self._shared_pid[1]:
                self._shared_pid = None
            return n

        def extract(self, idx):
            c = super().extract(idx)
            c.__class__ = _Q8Cache
            c.v_bits = self.v_bits
            c._kv_reserve = 0
            c._shared_pid = self._shared_pid
            return c

        def to_batch(self, left_padding):
            raise NotImplementedError("Q8Cache joins a decode batch through Q8Batch.merge")

        @classmethod
        def merge(cls, caches):
            return _Q8Batch.merge(caches)

    class _RaggedQ8KV:
        """Batch K/V in one compact pool per layer with zero-copy shared-prefix deduplication.

        Lanes that share the same `_shared_pid = (key_hash, prefix_len)` share ONE physical
        copy of tokens `0 .. prefix_len - 1` at `shared_base[b]` and only allocate private pool
        rows `[priv_base[b] .. priv_base[b] + priv_cap[b] - 1]` for their suffix `prefix_len .. lens[b] - 1`.
        """

        def __init__(self, v_bits=None):
            self.v_bits = V_BITS if v_bits is None else int(v_bits)
            self.kp = self.vp = None
            self.lens = []
            # Per-lane shared-prefix + private-suffix layout
            self.shared_pid = []       # None or key_hash
            self.shared_len = []       # 0 or prefix_len
            self.shared_base = []      # 0 or pool offset of shared prefix block
            self.priv_base = []        # pool offset of lane's private suffix
            self.priv_cap = []         # allocated private capacity
            self.priv_len = []         # lens[b] - shared_len[b]
            self._has_shared = False
            self._idx = 0
            self._right_padding = None
            self._dev = None           # cached device arrays for token->pool mapping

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

        def _layout(self, rows, priv_caps):
            """Rebuild pool from rows: list of (sh_pid, sh_len, sh_kp, sh_vp, pr_kp, pr_vp, pr_len)."""
            sample = None
            for r in rows:
                if r[2] is not None:
                    sample = (r[2], r[3])
                    break
                if r[4] is not None:
                    sample = (r[4], r[5])
                    break
            if sample is None:
                self.kp = self.vp = None
                self.shared_pid = [None] * len(rows)
                self.shared_len = [0] * len(rows)
                self.shared_base = [0] * len(rows)
                self.priv_base = [0] * len(rows)
                self.priv_cap = list(priv_caps)
                self.priv_len = [0] * len(rows)
                self._has_shared = False
                self._dev = None
                return

            # Deduplicate unique shared prefixes ONCE at the front of the pool!
            shared_regions = {}   # (pid, sh_len) -> (base_offset, sh_kp, sh_vp)
            total = 0
            sh_pids, sh_lens, sh_bases = [], [], []
            for r in rows:
                pid, slen, skp, svp = r[0], r[1], r[2], r[3]
                if pid is not None and slen > 0 and skp is not None:
                    skey = (pid, slen)
                    if skey not in shared_regions:
                        shared_regions[skey] = (total, skp, svp)
                        total += slen
                    sh_pids.append(pid)
                    sh_lens.append(slen)
                    sh_bases.append(shared_regions[skey][0])
                else:
                    sh_pids.append(None)
                    sh_lens.append(0)
                    sh_bases.append(0)

            pr_bases = []
            for c in priv_caps:
                pr_bases.append(total)
                total += c

            def build(which):
                out = []
                for i, ref in enumerate(sample[which]):
                    buf = mx.zeros((total, *ref.shape[1:]), ref.dtype)
                    for (_, slen), (sbase, skp, svp) in shared_regions.items():
                        src = skp if which == 0 else svp
                        buf[sbase: sbase + slen] = src[i][:slen]
                    for b, r in enumerate(rows):
                        plen = r[6]
                        if plen > 0:
                            src = r[4] if which == 0 else r[5]
                            buf[pr_bases[b]: pr_bases[b] + plen] = src[i][:plen]
                    out.append(buf)
                return tuple(out)

            self.kp, self.vp = build(0), build(1)
            mx.eval(self.kp, self.vp)
            self.shared_pid = sh_pids
            self.shared_len = sh_lens
            self.shared_base = sh_bases
            self.priv_base = pr_bases
            self.priv_cap = list(priv_caps)
            self.priv_len = [r[6] for r in rows]
            self.lens = [sl + pl for sl, pl in zip(sh_lens, self.priv_len)]
            self._has_shared = any(sl > 0 for sl in sh_lens)
            self._idx = max(self.lens) if self.lens else 0
            self._dev = None

        def _rows(self, keep=None):
            keep = range(len(self.lens)) if keep is None else keep
            out = []
            for b in keep:
                sl = self.shared_len[b]
                sb = self.shared_base[b]
                pl = self.priv_len[b]
                pb = self.priv_base[b]
                skp = tuple(p[sb: sb + sl] for p in self.kp) if (sl > 0 and self.kp is not None) else None
                svp = tuple(p[sb: sb + sl] for p in self.vp) if (sl > 0 and self.vp is not None) else None
                pkp = tuple(p[pb: pb + pl] for p in self.kp) if (pl > 0 and self.kp is not None) else None
                pvp = tuple(p[pb: pb + pl] for p in self.vp) if (pl > 0 and self.vp is not None) else None
                out.append((self.shared_pid[b], sl, skp, svp, pkp, pvp, pl))
            return out

        def _device(self):
            if self._dev is None:
                self._dev = (
                    mx.array(self.priv_base, dtype=mx.int32),
                    mx.array(self.priv_len, dtype=mx.int32),
                    mx.array(self.shared_base, dtype=mx.int32),
                    mx.array(self.shared_len, dtype=mx.int32),
                )
            return self._dev

        def map_tokens(self, tokens):
            """Map row-relative token indices [B, S] to physical pool rows [B, S]."""
            pr_base, _, sh_base, sh_len = self._device()
            if not self._has_shared:
                return pr_base[:, None] + tokens
            return mx.where(tokens < sh_len[:, None], sh_base[:, None] + tokens,
                            pr_base[:, None] + (tokens - sh_len[:, None]))

        def tail_pool_rows(self, prev_lens, W):
            """Physical pool rows [B, W] for the W newly appended block tokens (always in private suffix!)."""
            pr_base, _, _, sh_len = self._device()
            pr_prev = mx.array(prev_lens, dtype=mx.int32) - sh_len
            return (pr_base + pr_prev)[:, None] + mx.arange(W, dtype=mx.int32)[None, :]

        def update_and_fetch(self, keys, values):
            """Append L keys to every lane's private suffix (keys [B, H, L, D])."""
            B, H, L, _ = keys.shape
            if any(pl + L > c for pl, c in zip(self.priv_len, self.priv_cap)):
                caps = [max(c, _round(pl + L + ROW_SLACK, 256)) for pl, c in zip(self.priv_len, self.priv_cap)]
                self._layout(self._rows(), caps)
            pr_base, pr_len, _, _ = self._device()
            at = ((pr_base + pr_len)[:, None] + mx.arange(L, dtype=mx.int32)[None]).reshape(-1)
            qk = mx.quantize(keys, group_size=GROUP, bits=K_BITS)
            qv = mx.quantize(values, group_size=GROUP, bits=self.v_bits)
            for pool, q in zip(self.kp, qk):
                pool[at] = q.transpose(0, 2, 1, 3).reshape(B * L, H, -1)
            for pool, q in zip(self.vp, qv):
                pool[at] = q.transpose(0, 2, 1, 3).reshape(B * L, H, -1)
            self.priv_len = [pl + L for pl in self.priv_len]
            self.lens = [n + L for n in self.lens]
            self._idx += L
            self._dev = None
            return None, None

        def gather(self, tokens):
            """Dequantized K and V [B, H, S, D] at row-relative token indices tokens [B, S]."""
            B, S = tokens.shape
            at = self.map_tokens(tokens).reshape(-1)

            def one(parts, deq_fn):
                g = tuple(mx.take(p, at, axis=0) for p in parts)
                return deq_fn(g).reshape(B, S, g[0].shape[1], -1).transpose(0, 2, 1, 3)

            return one(self.kp, _deq_k), one(self.vp, _deq_v)

        def filter(self, batch_indices):
            keep = batch_indices.tolist() if isinstance(batch_indices, mx.array) else list(batch_indices)
            rows, caps = self._rows(keep), [self.priv_cap[b] for b in keep]
            self._layout(rows, caps)

        def extend(self, other):
            rows = self._rows() + other._rows()
            caps = self.priv_cap + other.priv_cap
            self._layout(rows, caps)

        def extract_parts(self, idx):
            sl, sb = self.shared_len[idx], self.shared_base[idx]
            pl, pb = self.priv_len[idx], self.priv_base[idx]
            n = sl + pl
            pid = (self.shared_pid[idx], sl) if (self.shared_pid[idx] is not None and sl > 0) else None

            def one(parts):
                if sl > 0 and pl > 0:
                    return tuple(mx.contiguous(mx.concatenate([p[sb: sb + sl], p[pb: pb + pl]], axis=0).transpose(1, 0, 2)[None]) for p in parts)
                if sl > 0:
                    return tuple(mx.contiguous(p[sb: sb + sl].transpose(1, 0, 2)[None]) for p in parts)
                return tuple(mx.contiguous(p[pb: pb + pl].transpose(1, 0, 2)[None]) for p in parts)

            return one(self.kp), one(self.vp), n, pid

        def trim(self, n):
            n = min(n, min(self.priv_len) if self.priv_len else 0)
            self.priv_len = [x - n for x in self.priv_len]
            self.lens = [sl + pl for sl, pl in zip(self.shared_len, self.priv_len)]
            self._idx = max(self.lens) if self.lens else 0
            self._dev = None
            return n

        def trim_per_row(self, drops):
            """O(1) per-lane rollback of private suffix tokens."""
            for b, d in enumerate(drops):
                d = int(d)
                if d <= self.priv_len[b]:
                    self.priv_len[b] -= d
                else:
                    rem = d - self.priv_len[b]
                    self.priv_len[b] = 0
                    self.shared_len[b] = max(0, self.shared_len[b] - rem)
                    if self.shared_len[b] == 0:
                        self.shared_pid[b] = None
            self.lens = [sl + pl for sl, pl in zip(self.shared_len, self.priv_len)]
            self._idx = max(self.lens) if self.lens else 0
            self._dev = None

        @classmethod
        def from_singles(cls, caches):
            vb = caches[0].v_bits if caches else V_BITS
            out = cls(v_bits=vb)
            rows, priv_caps = [], []
            for c in caches:
                n = int(c.offset)
                spid = getattr(c, "_shared_pid", None)
                if c.keys is None or n == 0:
                    rows.append((None, 0, None, None, None, None, 0))
                    priv_caps.append(_round(max(ROW_SLACK, getattr(c, "_kv_reserve", 0)), 256))
                    continue
                if spid is not None and 0 < spid[1] <= n:
                    pid, sl = spid[0], int(spid[1])
                    pl = n - sl
                    skp = tuple(p[0, :, :sl].transpose(1, 0, 2) for p in c.keys)
                    svp = tuple(p[0, :, :sl].transpose(1, 0, 2) for p in c.values)
                    pkp = tuple(p[0, :, sl:n].transpose(1, 0, 2) for p in c.keys) if pl > 0 else None
                    pvp = tuple(p[0, :, sl:n].transpose(1, 0, 2) for p in c.values) if pl > 0 else None
                    rows.append((pid, sl, skp, svp, pkp, pvp, pl))
                    priv_caps.append(_round(max(pl + ROW_SLACK, 256), 256))
                else:
                    pkp = tuple(p[0, :, :n].transpose(1, 0, 2) for p in c.keys)
                    pvp = tuple(p[0, :, :n].transpose(1, 0, 2) for p in c.values)
                    rows.append((None, 0, None, None, pkp, pvp, n))
                    priv_caps.append(_round(max(n + ROW_SLACK, getattr(c, "_kv_reserve", 0)), 256))
            out._layout(rows, priv_caps)
            return out

    class _PagedRaggedQ8KV:
        """O(1) join/leave paged K/V pool per layer with zero-copy shared-prefix refcounting.

        Every physical page holds `PAGE_SIZE = 256` tokens in `[pool_pages * 256, H, ...]`.
        - Shared prefixes (`0 .. sl_aligned - 1`, aligned to 256 tokens) share the exact same
          physical page IDs across all matching lanes via `refcounts` + `shared_registry`.
        - `filter(keep)` (lane exit) is O(1) with ZERO GPU allocation, ZERO copy, and ZERO `mx.eval`.
        - `extend(other)` (lane join) copies ONLY the joining lane's private pages (and reuses
          already-resident shared prefix pages zero-copy!), never touching existing lanes.
        - `qsa8.attend` / `qsa8.attend_verify` already accept arbitrary physical row indices `at[B, S]`,
          so page-table mapping `(pt[b, tok >> 8] << 8) + (tok & 255)` works with zero kernel changes.
        """

        def __init__(self, v_bits=None):
            self.v_bits = V_BITS if v_bits is None else int(v_bits)
            self.kp = self.vp = None
            self.pool_pages = 0
            self.free_pages = []          # LIFO stack of free physical page IDs
            self.refcounts = []           # physical page ID -> active lane refcount
            self.shared_registry = {}     # (pid, sl_aligned) -> list[int] of shared page IDs
            self.page_tables = []         # lane b -> list[int] of physical page IDs
            self.lens = []                # lane b -> total token count
            self.shared_pid = []          # lane b -> pid or None
            self.shared_len = []          # lane b -> aligned shared token count (multiple of PAGE_SIZE)
            self._idx = 0
            self._right_padding = None
            self._pt_dev = None           # cached [B, max_pages] int32 device page table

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
                raise NotImplementedError("paged 8-bit batch: padded prefill is not supported")

        def finalize(self):
            pass

        @property
        def state(self):
            raise NotImplementedError("paged 8-bit batch has no flat state; extract rows instead")

        def _init_pool(self, k_ref, v_ref, num_pages):
            num_pages = max(num_pages, GROW_PAGES)
            rows = num_pages * PAGE_SIZE
            self.kp = tuple(mx.zeros((rows, *p.shape[1:]), p.dtype) for p in k_ref)
            self.vp = tuple(mx.zeros((rows, *p.shape[1:]), p.dtype) for p in v_ref)
            self.pool_pages = num_pages
            self.refcounts = [0] * num_pages
            self.free_pages = list(range(num_pages - 1, -1, -1))

        def _ensure_free_pages(self, need):
            if len(self.free_pages) >= need:
                return
            add = max(GROW_PAGES, ((need - len(self.free_pages) + GROW_PAGES - 1) // GROW_PAGES) * GROW_PAGES)
            old_pages = self.pool_pages
            new_pages = old_pages + add
            old_rows = old_pages * PAGE_SIZE
            new_rows = new_pages * PAGE_SIZE

            def grow(parts):
                out = []
                for p in parts:
                    nb = mx.zeros((new_rows, *p.shape[1:]), p.dtype)
                    if old_rows > 0:
                        nb[:old_rows] = p
                    out.append(nb)
                return tuple(out)

            self.kp, self.vp = grow(self.kp), grow(self.vp)
            mx.eval(self.kp, self.vp)
            self.refcounts.extend([0] * add)
            self.free_pages.extend(range(new_pages - 1, old_pages - 1, -1))
            self.pool_pages = new_pages

        def _alloc_pages(self, n):
            if n <= 0:
                return []
            self._ensure_free_pages(n)
            pages = [self.free_pages.pop() for _ in range(n)]
            for p in pages:
                self.refcounts[p] = 1
            return pages

        def _release_page(self, p):
            self.refcounts[p] -= 1
            if self.refcounts[p] == 0:
                self.free_pages.append(p)
                return True
            return False

        def _release_lane_pages(self, b):
            pid, sl = self.shared_pid[b], self.shared_len[b]
            n_sh = sl >> PAGE_SHIFT
            sh_freed = False
            for idx, p in enumerate(self.page_tables[b]):
                freed = self._release_page(p)
                if freed and idx < n_sh:
                    sh_freed = True
            if sh_freed and pid is not None and sl > 0:
                self.shared_registry.pop((pid, sl), None)

        def _write_rows_to_pages(self, pages, src_kp, src_vp, n_tokens):
            """Copy `n_tokens` contiguous rows (`[n_tokens, H, ...]`) into physical `pages`."""
            if n_tokens <= 0 or not pages:
                return
            for pi, p in enumerate(pages):
                s0 = pi * PAGE_SIZE
                if s0 >= n_tokens:
                    break
                s1 = min(s0 + PAGE_SIZE, n_tokens)
                cnt = s1 - s0
                d0 = p * PAGE_SIZE
                for dst_t, src_t in zip(self.kp, src_kp):
                    dst_t[d0: d0 + cnt] = src_t[s0:s1]
                for dst_t, src_t in zip(self.vp, src_vp):
                    dst_t[d0: d0 + cnt] = src_t[s0:s1]

        def _page_table_dev(self):
            if self._pt_dev is None:
                B = len(self.page_tables)
                max_p = max((len(pt) for pt in self.page_tables), default=0)
                if B == 0 or max_p == 0:
                    self._pt_dev = mx.zeros((B, 0), dtype=mx.int32)
                else:
                    padded = [pt + [0] * (max_p - len(pt)) for pt in self.page_tables]
                    self._pt_dev = mx.array(padded, dtype=mx.int32)
            return self._pt_dev

        def map_tokens(self, tokens):
            """Map row-relative token indices [B, S] to physical pool rows [B, S]."""
            pt = self._page_table_dev()
            if pt.shape[1] == 0:
                return mx.zeros_like(tokens)
            B = tokens.shape[0]
            p_idx = mx.minimum(tokens >> PAGE_SHIFT, pt.shape[1] - 1)
            p_off = tokens & PAGE_MASK
            b_idx = mx.arange(B, dtype=mx.int32)[:, None]
            return (pt[b_idx, p_idx] << PAGE_SHIFT) + p_off

        def tail_pool_rows(self, prev_lens, W):
            """Physical pool rows [B, W] for the W newly appended block tokens."""
            tok_idx = mx.array(prev_lens, dtype=mx.int32)[:, None] + mx.arange(W, dtype=mx.int32)[None, :]
            return self.map_tokens(tok_idx)

        def update_and_fetch(self, keys, values):
            """Append L keys to every lane's private pages (keys [B, H, L, D])."""
            B, H, L, _ = keys.shape
            if self.kp is None:
                qk = mx.quantize(keys, group_size=GROUP, bits=K_BITS)
                qv = mx.quantize(values, group_size=GROUP, bits=self.v_bits)
                k_ref = tuple(q.transpose(0, 2, 1, 3).reshape(B * L, H, -1) for q in qk)
                v_ref = tuple(q.transpose(0, 2, 1, 3).reshape(B * L, H, -1) for q in qv)
                self._init_pool(k_ref, v_ref, max(GROW_PAGES, B * 2))
            else:
                qk = mx.quantize(keys, group_size=GROUP, bits=K_BITS)
                qv = mx.quantize(values, group_size=GROUP, bits=self.v_bits)

            # Ensure every lane has private page capacity for prev_len + L
            need_total = 0
            per_lane_need = []
            for b in range(B):
                req_pages = (self.lens[b] + L + PAGE_SIZE - 1) // PAGE_SIZE
                add_p = max(0, req_pages - len(self.page_tables[b]))
                per_lane_need.append(add_p)
                need_total += add_p
            if need_total > 0:
                self._ensure_free_pages(need_total)
                for b, add_p in enumerate(per_lane_need):
                    if add_p > 0:
                        self.page_tables[b].extend(self._alloc_pages(add_p))
                self._pt_dev = None

            tok_idx = mx.array(self.lens, dtype=mx.int32)[:, None] + mx.arange(L, dtype=mx.int32)[None, :]
            at = self.map_tokens(tok_idx).reshape(-1)
            for pool, q in zip(self.kp, qk):
                pool[at] = q.transpose(0, 2, 1, 3).reshape(B * L, H, -1)
            for pool, q in zip(self.vp, qv):
                pool[at] = q.transpose(0, 2, 1, 3).reshape(B * L, H, -1)
            self.lens = [n + L for n in self.lens]
            self._idx = max(self.lens) if self.lens else 0
            return None, None

        def gather(self, tokens):
            """Dequantized K and V [B, H, S, D] at row-relative token indices tokens [B, S]."""
            B, S = tokens.shape
            at = self.map_tokens(tokens).reshape(-1)

            def one(parts, deq_fn):
                g = tuple(mx.take(p, at, axis=0) for p in parts)
                return deq_fn(g).reshape(B, S, g[0].shape[1], -1).transpose(0, 2, 1, 3)

            return one(self.kp, _deq_k), one(self.vp, _deq_v)

        def filter(self, batch_indices):
            """O(1) lane removal: returns freed pages to free_pages with ZERO GPU copy."""
            keep = batch_indices.tolist() if isinstance(batch_indices, mx.array) else list(batch_indices)
            keep_set = set(keep)
            for b in range(len(self.lens)):
                if b not in keep_set:
                    self._release_lane_pages(b)
            self.page_tables = [self.page_tables[b] for b in keep]
            self.lens = [self.lens[b] for b in keep]
            self.shared_pid = [self.shared_pid[b] for b in keep]
            self.shared_len = [self.shared_len[b] for b in keep]
            self._idx = max(self.lens) if self.lens else 0
            self._pt_dev = None
            if not self.lens:
                self.kp = self.vp = None
                self.pool_pages = 0
                self.free_pages = []
                self.refcounts = []
                self.shared_registry = {}

        def extend(self, other):
            """Append lanes from `other` copying ONLY the joining lanes' unshared pages."""
            if not other.lens:
                return
            if self.kp is None:
                self.kp, self.vp = other.kp, other.vp
                self.pool_pages = other.pool_pages
                self.free_pages = list(other.free_pages)
                self.refcounts = list(other.refcounts)
                self.shared_registry = {k: list(v) for k, v in other.shared_registry.items()}
                self.page_tables = [list(pt) for pt in other.page_tables]
                self.lens = list(other.lens)
                self.shared_pid = list(other.shared_pid)
                self.shared_len = list(other.shared_len)
                self._idx = other._idx
                self._pt_dev = None
                return

            # Copy each lane from `other` into our pool (reusing resident shared prefixes zero-copy!)
            for ob in range(len(other.lens)):
                n = other.lens[ob]
                pid = other.shared_pid[ob]
                sl = other.shared_len[ob]
                n_sh = sl >> PAGE_SHIFT
                opt = other.page_tables[ob]
                new_pt = []

                if pid is not None and sl > 0 and (pid, sl) in self.shared_registry:
                    # Zero-copy reuse of already-resident shared prefix pages!
                    sh_pages = self.shared_registry[(pid, sl)]
                    for p in sh_pages:
                        self.refcounts[p] += 1
                    new_pt.extend(sh_pages)
                elif pid is not None and sl > 0:
                    sh_pages = self._alloc_pages(n_sh)
                    for dst_p, src_p in zip(sh_pages, opt[:n_sh]):
                        d0, s0 = dst_p * PAGE_SIZE, src_p * PAGE_SIZE
                        for dt, st in zip(self.kp, other.kp):
                            dt[d0: d0 + PAGE_SIZE] = st[s0: s0 + PAGE_SIZE]
                        for dt, st in zip(self.vp, other.vp):
                            dt[d0: d0 + PAGE_SIZE] = st[s0: s0 + PAGE_SIZE]
                    self.shared_registry[(pid, sl)] = list(sh_pages)
                    new_pt.extend(sh_pages)

                priv_src_pages = opt[n_sh:]
                priv_tokens = max(0, n - sl)
                n_priv = (priv_tokens + PAGE_SIZE - 1) // PAGE_SIZE
                if n_priv > 0:
                    priv_dst = self._alloc_pages(n_priv)
                    for pi in range(n_priv):
                        cnt = min(PAGE_SIZE, priv_tokens - pi * PAGE_SIZE)
                        d0, s0 = priv_dst[pi] * PAGE_SIZE, priv_src_pages[pi] * PAGE_SIZE
                        for dt, st in zip(self.kp, other.kp):
                            dt[d0: d0 + cnt] = st[s0: s0 + cnt]
                        for dt, st in zip(self.vp, other.vp):
                            dt[d0: d0 + cnt] = st[s0: s0 + cnt]
                    new_pt.extend(priv_dst)

                self.page_tables.append(new_pt)
                self.lens.append(n)
                self.shared_pid.append(pid)
                self.shared_len.append(sl)

            mx.eval(self.kp, self.vp)
            self._idx = max(self.lens) if self.lens else 0
            self._pt_dev = None

        def extract_parts(self, idx):
            n = self.lens[idx]
            pid = (self.shared_pid[idx], self.shared_len[idx]) if (self.shared_pid[idx] is not None and self.shared_len[idx] > 0) else None
            if n == 0 or self.kp is None:
                return None, None, 0, None
            pt = self.page_tables[idx]
            toks = mx.arange(n, dtype=mx.int32)
            p_arr = mx.array(pt, dtype=mx.int32)
            at = (p_arr[toks >> PAGE_SHIFT] << PAGE_SHIFT) + (toks & PAGE_MASK)

            def one(parts):
                return tuple(mx.contiguous(mx.take(p, at, axis=0).transpose(1, 0, 2)[None]) for p in parts)

            return one(self.kp), one(self.vp), n, pid

        def trim(self, n):
            n = min(n, min(self.lens) if self.lens else 0)
            self.trim_per_row([n] * len(self.lens))
            return n

        def trim_per_row(self, drops):
            """O(1) per-lane rollback, reclaiming freed trailing private pages cleanly."""
            changed_pt = False
            for b, d in enumerate(drops):
                d = int(d)
                if d <= 0:
                    continue
                new_len = max(0, self.lens[b] - d)
                self.lens[b] = new_len
                if new_len < self.shared_len[b]:
                    # CoW-detach any remaining shared pages so future writes never mutate another lane
                    keep_p = (new_len + PAGE_SIZE - 1) // PAGE_SIZE
                    old_pid, old_sl = self.shared_pid[b], self.shared_len[b]
                    old_sh_n = old_sl >> PAGE_SHIFT
                    new_pt = []
                    for idx, p in enumerate(self.page_tables[b]):
                        if idx < keep_p:
                            if self.refcounts[p] > 1:
                                np_id = self._alloc_pages(1)[0]
                                d0, s0 = np_id * PAGE_SIZE, p * PAGE_SIZE
                                for t in self.kp:
                                    t[d0: d0 + PAGE_SIZE] = t[s0: s0 + PAGE_SIZE]
                                for t in self.vp:
                                    t[d0: d0 + PAGE_SIZE] = t[s0: s0 + PAGE_SIZE]
                                self._release_page(p)
                                new_pt.append(np_id)
                            else:
                                new_pt.append(p)
                        else:
                            freed = self._release_page(p)
                            if freed and idx < old_sh_n and old_pid is not None:
                                self.shared_registry.pop((old_pid, old_sl), None)
                    self.page_tables[b] = new_pt
                    self.shared_pid[b] = None
                    self.shared_len[b] = 0
                    changed_pt = True
                else:
                    min_keep = max(self.shared_len[b] >> PAGE_SHIFT, (new_len + PAGE_SIZE - 1) // PAGE_SIZE)
                    while len(self.page_tables[b]) > min_keep:
                        p = self.page_tables[b].pop()
                        self._release_page(p)
                        changed_pt = True
            self._idx = max(self.lens) if self.lens else 0
            if changed_pt:
                self._pt_dev = None

        @classmethod
        def from_singles(cls, caches):
            vb = caches[0].v_bits if caches else V_BITS
            out = cls(v_bits=vb)
            sample = None
            for c in caches:
                if c.keys is not None and int(c.offset) > 0:
                    sample = (
                        tuple(p[0, :, :1].transpose(1, 0, 2) for p in c.keys),
                        tuple(p[0, :, :1].transpose(1, 0, 2) for p in c.values),
                    )
                    break
            if sample is None:
                out.page_tables = [[] for _ in caches]
                out.lens = [0] * len(caches)
                out.shared_pid = [None] * len(caches)
                out.shared_len = [0] * len(caches)
                return out

            # Pre-count unique shared pages + private pages across all joining lanes
            seen_sh = {}
            total_pages = 0
            specs = []
            for c in caches:
                n = int(c.offset)
                spid = getattr(c, "_shared_pid", None)
                if spid is not None and 0 < spid[1] <= n:
                    sl = (int(spid[1]) // PAGE_SIZE) * PAGE_SIZE
                    pid = spid[0] if sl > 0 else None
                else:
                    pid, sl = None, 0
                n_sh = sl >> PAGE_SHIFT
                if pid is not None and (pid, sl) not in seen_sh:
                    seen_sh[(pid, sl)] = True
                    total_pages += n_sh
                n_priv = ((n - sl) + PAGE_SIZE - 1) // PAGE_SIZE if n > sl else 0
                total_pages += n_priv + 1  # +1 spare decode page per lane
                specs.append((c, n, pid, sl, n_sh, n_priv))

            out._init_pool(sample[0], sample[1], total_pages)
            for c, n, pid, sl, n_sh, n_priv in specs:
                pt = []
                if pid is not None and n_sh > 0:
                    skey = (pid, sl)
                    if skey not in out.shared_registry:
                        sh_pages = out._alloc_pages(n_sh)
                        skp = tuple(p[0, :, :sl].transpose(1, 0, 2) for p in c.keys)
                        svp = tuple(p[0, :, :sl].transpose(1, 0, 2) for p in c.values)
                        out._write_rows_to_pages(sh_pages, skp, svp, sl)
                        out.shared_registry[skey] = list(sh_pages)
                        pt.extend(sh_pages)
                    else:
                        sh_pages = out.shared_registry[skey]
                        for p in sh_pages:
                            out.refcounts[p] += 1
                        pt.extend(sh_pages)
                if n > sl:
                    priv_pages = out._alloc_pages(n_priv)
                    pkp = tuple(p[0, :, sl:n].transpose(1, 0, 2) for p in c.keys)
                    pvp = tuple(p[0, :, sl:n].transpose(1, 0, 2) for p in c.values)
                    out._write_rows_to_pages(priv_pages, pkp, pvp, n - sl)
                    pt.extend(priv_pages)
                out.page_tables.append(pt)
                out.lens.append(n)
                out.shared_pid.append(pid)
                out.shared_len.append(sl)

            mx.eval(out.kp, out.vp)
            out._idx = max(out.lens) if out.lens else 0
            return out

    class _Q8Batch(L.BatchQSAKVCache):
        """Batched QSA cache over a ragged K8V8/K8V4 shared-prefix pool + compacted rolling-tail indexer.

        Stores only `_ix_bank [B, blk_cap, 128]` (0.64 KB/tok) plus a tiny rolling raw tail
        `_ix_tail_k [B, 64, 128]` (16 KB/lane), eliminating the 2.68 KB/tok full raw indexer bank.
        """

        def __init__(self, left_padding=(), v_bits=None):
            super().__init__(list(left_padding))
            self.v_bits = V_BITS if v_bits is None else int(v_bits)
            kv_cls = _PagedRaggedQ8KV if USE_PAGED_KV else _RaggedQ8KV
            self.kv_cache = kv_cls(v_bits=self.v_bits)
            self._ix_tail_k = None       # [B, BATCH_TAIL_CAP, 128] bf16
            self._ix_tail_p = None       # [B, BATCH_TAIL_CAP] or [3, B, BATCH_TAIL_CAP] int32
            self._ix_tail_start = []     # absolute start pos of lane b's tail buffer
            self._ix_lens = []           # absolute indexer length per lane (matches kv_cache.lens)
            self._ix_bank = None         # [B, bank_cap, 128] bf16 pooled 4-token blocks
            self._ix_bank_cap = 0
            self._ix_pooled = []         # number of complete pooled blocks per lane
            self._ix_ratio = 4

        def _ensure_tail(self, B, ix_dim, pos_ndim, k_dtype):
            if self._ix_tail_k is not None:
                return
            self._ix_tail_k = mx.zeros((B, BATCH_TAIL_CAP, ix_dim), dtype=k_dtype)
            self._ix_tail_p = (mx.zeros((3, B, BATCH_TAIL_CAP), dtype=mx.int32) if pos_ndim == 3
                               else mx.zeros((B, BATCH_TAIL_CAP), dtype=mx.int32))

        def _ensure_bank(self, B, need_blocks, ix_dim, dtype):
            if self._ix_bank is not None and need_blocks <= self._ix_bank_cap:
                return
            new_cap = _round(max(need_blocks, self._ix_bank_cap + 256), 256)
            nb = mx.zeros((B, new_cap, ix_dim), dtype=dtype)
            if self._ix_bank is not None and self._ix_bank_cap > 0:
                nb[:, :self._ix_bank_cap, :] = self._ix_bank
            self._ix_bank = nb
            self._ix_bank_cap = new_cap

        def append_indexer_ragged(self, raw_keys, positions):
            """Append W indexer keys [B, W, D] and positions into each lane's compact rolling tail."""
            B, W, D = raw_keys.shape
            self._ensure_tail(B, D, positions.ndim, raw_keys.dtype)
            local_off = [n - ts for n, ts in zip(self._ix_lens, self._ix_tail_start)]
            # Safety compact if any lane's tail approaches BATCH_TAIL_CAP (rare: happens only if bank wasn't pooled yet)
            for b in range(B):
                if local_off[b] + W > BATCH_TAIL_CAP:
                    # Slide left dropping oldest tokens already pooled (never drop unpooled!)
                    drop = max(0, (self._ix_pooled[b] - TAIL_KEEP_BLOCKS) * self._ix_ratio - self._ix_tail_start[b])
                    if drop > 0:
                        rem = local_off[b] - drop
                        self._ix_tail_k[b, :rem] = self._ix_tail_k[b, drop: local_off[b]]
                        if self._ix_tail_p.ndim == 3:
                            self._ix_tail_p[:, b, :rem] = self._ix_tail_p[:, b, drop: local_off[b]]
                        else:
                            self._ix_tail_p[b, :rem] = self._ix_tail_p[b, drop: local_off[b]]
                        self._ix_tail_start[b] += drop
                        local_off[b] = rem
            b_idx = mx.broadcast_to(mx.arange(B, dtype=mx.int32)[:, None], (B, W))
            t_idx = mx.array(local_off, dtype=mx.int32)[:, None] + mx.arange(W, dtype=mx.int32)[None, :]
            self._ix_tail_k[b_idx, t_idx] = raw_keys
            if self._ix_tail_p.ndim == 3:
                p3 = positions if positions.ndim == 3 else mx.broadcast_to(positions[None], (3, B, W))
                for ax in range(3):
                    self._ix_tail_p[ax, b_idx, t_idx] = p3[ax]
            else:
                p2 = positions[0] if positions.ndim == 3 else positions
                self._ix_tail_p[b_idx, t_idx] = p2
            self._ix_lens = [n + W for n in self._ix_lens]

        def append_and_pool_prefill(self, raw_keys, positions, ratio, k_layernorm, apply_rope):
            """Append W > 8 prefill indexer keys [B, W, D], pool all completed blocks, and keep <= 19-tok tail."""
            B, W, D = raw_keys.shape
            self._ix_ratio = ratio
            self._ensure_tail(B, D, positions.ndim, raw_keys.dtype)
            new_lens = [n + W for n in self._ix_lens]
            max_blk = max((n // ratio for n in new_lens), default=0)
            if max_blk > 0:
                self._ensure_bank(B, max_blk, D, raw_keys.dtype)
            for b in range(B):
                ts = self._ix_tail_start[b]
                old_len = self._ix_lens[b]
                local_off = old_len - ts
                rk_old = self._ix_tail_k[b: b + 1, :local_off, :] if local_off > 0 else mx.zeros((1, 0, D), dtype=raw_keys.dtype)
                rk_all = mx.concatenate([rk_old, raw_keys[b: b + 1]], axis=1)
                if self._ix_tail_p.ndim == 3:
                    p3 = positions if positions.ndim == 3 else mx.broadcast_to(positions[None], (3, B, W))
                    rp_old = self._ix_tail_p[:, b: b + 1, :local_off] if local_off > 0 else mx.zeros((3, 1, 0), dtype=mx.int32)
                    rp_all = mx.concatenate([rp_old, p3[:, b: b + 1, :]], axis=-1)
                else:
                    p2 = positions[0] if positions.ndim == 3 else positions
                    rp_old = self._ix_tail_p[b: b + 1, :local_off] if local_off > 0 else mx.zeros((1, 0), dtype=mx.int32)
                    rp_all = mx.concatenate([rp_old, p2[b: b + 1, :]], axis=-1)
                p0 = self._ix_pooled[b]
                p1 = new_lens[b] // ratio
                if p1 > p0:
                    t0, t1 = p0 * ratio - ts, p1 * ratio - ts
                    pooled_b = _pool_blocks(rk_all[:, t0:t1, :], rp_all[..., t0:t1], ratio, k_layernorm, apply_rope)
                    self._ix_bank[b: b + 1, p0:p1, :] = pooled_b.astype(self._ix_bank.dtype)
                    self._ix_pooled[b] = p1
                keep_start = max(ts, (p1 - TAIL_KEEP_BLOCKS) * ratio)
                drop = max(0, keep_start - ts)
                rem = int(rk_all.shape[1]) - drop
                if rem > BATCH_TAIL_CAP:
                    extra = rem - BATCH_TAIL_CAP
                    drop += extra
                    keep_start += extra
                    rem = BATCH_TAIL_CAP
                if rem > 0:
                    self._ix_tail_k[b, :rem] = rk_all[0, drop: drop + rem]
                    if self._ix_tail_p.ndim == 3:
                        self._ix_tail_p[:, b, :rem] = rp_all[:, 0, drop: drop + rem]
                    else:
                        self._ix_tail_p[b, :rem] = rp_all[0, drop: drop + rem]
                self._ix_tail_start[b] = keep_start
                self._ix_lens[b] = new_lens[b]
            self.index_offset = max(self._ix_lens) if self._ix_lens else 0
            return self._ix_bank, max_blk

        def update_pooled_bank_ragged(self, visible_lens, ratio, k_layernorm, apply_rope):
            """Incrementally pool newly completed `ratio`-token blocks from rolling tail and compact."""
            B = len(visible_lens)
            self._ix_ratio = ratio
            ix_dim = self._ix_tail_k.shape[-1]
            target_blocks = [n // ratio for n in visible_lens]
            max_blk = max(target_blocks, default=0)
            if max_blk == 0:
                self._ensure_bank(B, 1, ix_dim, self._ix_tail_k.dtype)
                return self._ix_bank, 0
            self._ensure_bank(B, max_blk, ix_dim, self._ix_tail_k.dtype)
            for b in range(B):
                p0 = self._ix_pooled[b]
                p1 = target_blocks[b]
                if p1 <= p0:
                    continue
                ts = self._ix_tail_start[b]
                t0, t1 = p0 * ratio - ts, p1 * ratio - ts
                rk = self._ix_tail_k[b: b + 1, t0: t1, :]
                rp = (self._ix_tail_p[:, b: b + 1, t0: t1] if self._ix_tail_p.ndim == 3
                      else self._ix_tail_p[b: b + 1, t0: t1])
                pooled_b = _pool_blocks(rk, rp, ratio, k_layernorm, apply_rope)
                self._ix_bank[b: b + 1, p0: p1, :] = pooled_b.astype(self._ix_bank.dtype)
                self._ix_pooled[b] = p1
                # Compact lane b's rolling tail once it grows past 32 tokens
                local_len = self._ix_lens[b] - ts
                if local_len > 32:
                    keep_start = max(ts, (p1 - TAIL_KEEP_BLOCKS) * ratio)
                    drop = keep_start - ts
                    if drop > 0:
                        rem = local_len - drop
                        self._ix_tail_k[b, :rem] = self._ix_tail_k[b, drop: local_len]
                        if self._ix_tail_p.ndim == 3:
                            self._ix_tail_p[:, b, :rem] = self._ix_tail_p[:, b, drop: local_len]
                        else:
                            self._ix_tail_p[b, :rem] = self._ix_tail_p[b, drop: local_len]
                        self._ix_tail_start[b] = keep_start
            return self._ix_bank, max_blk

        def trim_per_row(self, drops):
            self.kv_cache.trim_per_row(drops)
            self._ix_lens = [max(0, n - int(d)) for n, d in zip(self._ix_lens, drops)]
            self._ix_pooled = [min(p, n // self._ix_ratio) for p, n in zip(self._ix_pooled, self._ix_lens)]
            self.index_offset = max(self._ix_lens) if self._ix_lens else 0

        def trim(self, n):
            trimmed = self.kv_cache.trim(n)
            self._ix_lens = [max(0, x - trimmed) for x in self._ix_lens]
            self._ix_pooled = [min(p, x // self._ix_ratio) for p, x in zip(self._ix_pooled, self._ix_lens)]
            self.index_offset = max(self._ix_lens) if self._ix_lens else 0
            return trimmed

        def filter(self, batch_indices):
            keep = batch_indices.tolist() if isinstance(batch_indices, mx.array) else list(batch_indices)
            self.kv_cache.filter(keep)
            if self._ix_tail_k is not None:
                k_arr = mx.array(keep, dtype=mx.int32)
                self._ix_tail_k = mx.take(self._ix_tail_k, k_arr, axis=0)
                self._ix_tail_p = mx.take(self._ix_tail_p, k_arr, axis=1 if self._ix_tail_p.ndim == 3 else 0)
                if self._ix_bank is not None:
                    self._ix_bank = mx.take(self._ix_bank, k_arr, axis=0)
                self._ix_tail_start = [self._ix_tail_start[i] for i in keep]
                self._ix_lens = [self._ix_lens[i] for i in keep]
                self._ix_pooled = [self._ix_pooled[i] for i in keep]
                self.index_offset = max(self._ix_lens) if self._ix_lens else 0

        def extend(self, other):
            self.kv_cache.extend(other.kv_cache)
            if self._ix_tail_k is None and other._ix_tail_k is None:
                return
            B1, B2 = len(self._ix_lens), len(other._ix_lens)
            D = (self._ix_tail_k if self._ix_tail_k is not None else other._ix_tail_k).shape[-1]
            dtype = (self._ix_tail_k if self._ix_tail_k is not None else other._ix_tail_k).dtype
            p_ndim = max(self._ix_tail_p.ndim if self._ix_tail_p is not None else 2,
                         other._ix_tail_p.ndim if other._ix_tail_p is not None else 2)
            nk = mx.zeros((B1 + B2, BATCH_TAIL_CAP, D), dtype=dtype)
            np_ = (mx.zeros((3, B1 + B2, BATCH_TAIL_CAP), dtype=mx.int32) if p_ndim == 3
                   else mx.zeros((B1 + B2, BATCH_TAIL_CAP), dtype=mx.int32))
            if self._ix_tail_k is not None:
                nk[:B1] = self._ix_tail_k
                sp = self._ix_tail_p if self._ix_tail_p.ndim == p_ndim else mx.broadcast_to(self._ix_tail_p[None], (3, B1, BATCH_TAIL_CAP))
                np_[..., :B1, :] = sp
            if other._ix_tail_k is not None:
                nk[B1:] = other._ix_tail_k
                op = other._ix_tail_p if other._ix_tail_p.ndim == p_ndim else mx.broadcast_to(other._ix_tail_p[None], (3, B2, BATCH_TAIL_CAP))
                np_[..., B1:, :] = op
            self._ix_tail_k, self._ix_tail_p = nk, np_
            self._ix_tail_start = self._ix_tail_start + other._ix_tail_start
            self._ix_lens = self._ix_lens + other._ix_lens
            bcap = max(self._ix_bank_cap, other._ix_bank_cap)
            if bcap > 0:
                nb = mx.zeros((B1 + B2, bcap, D), dtype=dtype)
                if self._ix_bank is not None:
                    nb[:B1, :self._ix_bank_cap] = self._ix_bank
                if other._ix_bank is not None:
                    nb[B1:, :other._ix_bank_cap] = other._ix_bank
                self._ix_bank, self._ix_bank_cap = nb, bcap
            self._ix_pooled = self._ix_pooled + other._ix_pooled
            self.index_offset = max(self._ix_lens) if self._ix_lens else 0

        def extract(self, idx):
            cache = _Q8Cache(v_bits=self.v_bits)
            k, v, n, pid = self.kv_cache.extract_parts(idx)
            if n:
                cache.keys, cache.values, cache.offset = k, v, n
                cache._geometric_capacity_managed = False
                cache._shared_pid = pid
            if self._ix_tail_k is not None and idx < len(self._ix_lens):
                ln = self._ix_lens[idx]
                ts = self._ix_tail_start[idx]
                tlen = max(0, ln - ts)
                po = self._ix_pooled[idx]
                cache._index_offset = ln
                cache._tail_start = ts
                idx_arr = mx.array([idx], dtype=mx.int32)
                if tlen > 0:
                    cache._tail_k = mx.contiguous(mx.take(self._ix_tail_k, idx_arr, axis=0)[:, :tlen])
                    pos = self._ix_tail_p
                    p_row = mx.take(pos, idx_arr, axis=1)[:, :, :tlen] if pos.ndim == 3 else mx.take(pos, idx_arr, axis=0)[:, :tlen]
                    cache._tail_p = mx.contiguous(p_row)
                if po > 0 and self._ix_bank is not None:
                    cache._pooled_index_keys = mx.contiguous(mx.take(self._ix_bank, idx_arr, axis=0)[:, :po])
                    cache._pooled_index_offset = po
                    cache._pooled_index_ratio = self._ix_ratio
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
            vb = rows[0].v_bits if rows else V_BITS
            out = cls(v_bits=vb)
            kv_cls = _PagedRaggedQ8KV if USE_PAGED_KV else _RaggedQ8KV
            out.kv_cache = kv_cls.from_singles(rows)
            B = len(rows)
            sample = next((r for r in rows if r._tail_k is not None or r._pooled_index_keys is not None), None)
            if sample is None:
                out._ix_lens = [0] * B
                out._ix_tail_start = [0] * B
                out._ix_pooled = [0] * B
                return out
            ix_dim = int(sample._tail_k.shape[-1] if sample._tail_k is not None else sample._pooled_index_keys.shape[-1])
            dtype = sample._tail_k.dtype if sample._tail_k is not None else sample._pooled_index_keys.dtype
            pos_ndim = max((r._tail_p.ndim for r in rows if r._tail_p is not None), default=2)
            max_blks = max((r._pooled_index_offset for r in rows), default=0)

            nk = mx.zeros((B, BATCH_TAIL_CAP, ix_dim), dtype=dtype)
            np_ = (mx.zeros((3, B, BATCH_TAIL_CAP), dtype=mx.int32) if pos_ndim == 3
                   else mx.zeros((B, BATCH_TAIL_CAP), dtype=mx.int32))
            bcap = _round(max(max_blks + 64, 256), 256) if max_blks > 0 else 0
            nb = mx.zeros((B, bcap, ix_dim), dtype=dtype) if bcap > 0 else None

            lens, tstarts, pooleds = [], [], []
            for b, r in enumerate(rows):
                n = int(r.offset)
                po = int(r._pooled_index_offset)
                ts = int(r._tail_start)
                lens.append(n)
                pooleds.append(po)
                if po > 0 and r._pooled_index_keys is not None and nb is not None:
                    nb[b: b + 1, :po, :] = r._pooled_index_keys[:, :po, :]
                if r._tail_k is not None and r._tail_k.shape[1] > 0:
                    tlen = int(r._tail_k.shape[1])
                    # If tail exceeds BATCH_TAIL_CAP (e.g. unpooled short prefill), keep last <= BATCH_TAIL_CAP tokens
                    if tlen > BATCH_TAIL_CAP:
                        drop = tlen - BATCH_TAIL_CAP
                        tk = r._tail_k[:, drop:, :]
                        tp = r._tail_p[..., drop:]
                        ts += drop
                        tlen = BATCH_TAIL_CAP
                    else:
                        tk, tp = r._tail_k, r._tail_p
                    nk[b: b + 1, :tlen, :] = tk
                    if pos_ndim == 3:
                        tp3 = tp if tp.ndim == 3 else mx.broadcast_to(tp[None], (3, 1, tlen))
                        np_[:, b: b + 1, :tlen] = tp3
                    else:
                        np_[b: b + 1, :tlen] = tp
                tstarts.append(ts)
            mx.eval(nk, np_, *([nb] if nb is not None else []))
            out._ix_tail_k = nk
            out._ix_tail_p = np_
            out._ix_tail_start = tstarts
            out._ix_lens = lens
            out._ix_bank = nb
            out._ix_bank_cap = bcap
            out._ix_pooled = pooleds
            out.index_offset = max(lens) if lens else 0
            return out

    return _Q8Cache, _Q8Batch, (_PagedRaggedQ8KV if USE_PAGED_KV else _RaggedQ8KV)


def classes():
    global Q8Cache, Q8Batch, RaggedQ8KV
    if Q8Cache is None:
        Q8Cache, Q8Batch, RaggedQ8KV = _classes()
    return Q8Cache, Q8Batch, RaggedQ8KV


def make():
    return classes()[0](v_bits=V_BITS)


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


def _take_deq_k(parts, rows):
    return _deq_k(tuple(mx.take(p, rows, axis=2) for p in parts))


def _take_deq_v(parts, rows):
    return _deq_v(tuple(mx.take(p, rows, axis=2) for p in parts))


def _indexer_inputs(self, x, verify):
    from mlx_vlm.speculative.ops.linear import _target_verify_linear

    ix = self.indexer
    b, n = x.shape[:2]
    proj = (_target_verify_linear(ix.index_qk_proj, x) if verify else ix.index_qk_proj(x))
    proj = proj.reshape(b, n, ix.n_heads + ix.kv_heads, ix.head_dim)
    return proj[:, :, : ix.n_heads], proj[:, :, ix.n_heads:].squeeze(2)


def _single(self, x, cache, position_ids, verify):
    """Q8Cache: decode (1 row), prompt chunk, or MTP verify window."""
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
            # Always keep pooled bank updated & raw tail compacted even below block_topk!
            pk_now = pooled()
            sel = None
            if n // ratio > ix.block_topk:
                sel = _select_tokens(iq[:, row: row + 1], pk_now, n, indexer_head_dim=ix.head_dim,
                                     compress_ratio=ratio, token_budget=budget)[0]
            if USE_KERNEL:
                from nuekernels import qsa8

                at = (sel if sel is not None else mx.arange(n, dtype=mx.int32))[None]
                o = qsa8.attend(qrow, cache.keys, cache.values, at, self.num_key_value_heads, 1, cache.capacity,
                                self.scale, **KERNEL_CFG)
            else:
                if sel is not None:
                    k, v = _take_deq_k(kq, sel), _take_deq_v(vq, sel)
                else:
                    k, v = _deq_k(tuple(p[..., :n, :] for p in kq)), _deq_v(tuple(p[..., :n, :] for p in vq))
                o = q._decode_qsa_sdpa(qrow, k.astype(qrow.dtype), v.astype(qrow.dtype), self.scale)
            outs.append(o.transpose(0, 2, 1, 3))
        out = outs[0] if length == 1 else mx.concatenate(outs, axis=1)
    else:
        raw_all, pos_all = cache.update_indexer(raw_keys, text_pos)
        pk = pooled()
        dense = min(length, max(0, budget + ratio - 1 - past))
        if length - dense == 1:
            dense -= 1
        use_sparse_q8 = (
            USE_KERNEL
            and queries.dtype == mx.bfloat16
            and ratio == 4
            and self.num_attention_heads // self.num_key_value_heads == 8
        )
        outs = []
        if dense:
            dn = past + dense
            k_d = _deq_k(tuple(p[..., :dn, :] for p in kq)).astype(queries.dtype)
            v_d = _deq_v(tuple(p[..., :dn, :] for p in vq)).astype(queries.dtype)
            outs.append(mx.fast.scaled_dot_product_attention(
                queries[:, :, :dense], k_d, v_d, scale=self.scale, mask="causal"
            ).transpose(0, 2, 1, 3))
        if dense < length:
            if use_sparse_q8:
                outs.append(_prefill_sparse_q8(
                    queries[:, :, dense:], cache, iq[:, dense:], pk,
                    past + dense, past + length,
                    num_kv_heads=self.num_key_value_heads, indexer_head_dim=ix.head_dim,
                    compress_ratio=ratio, token_budget=budget, scale=self.scale,
                ))
            else:
                k_all, v_all = _deq_k(kq).astype(queries.dtype), _deq_v(vq).astype(queries.dtype)
                outs.append(q.contiguous_causal_gathered_qsa(
                    queries[:, :, dense:], k_all, v_all, iq[:, dense:], raw_all, pos_all,
                    num_query_heads=self.num_attention_heads, num_key_value_heads=self.num_key_value_heads,
                    head_dim=self.head_dim, indexer_head_dim=ix.head_dim, compress_ratio=ratio, token_budget=budget,
                    index_key_norm=ix.k_layernorm, apply_index_rope=ix._apply_rope, pooled_index_keys=pk))
        out = outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=1)
    out = out.reshape(batch, length, -1) * mx.sigmoid(gate)
    return _target_verify_linear(self.o_proj, out) if verify else self.o_proj(out)


def _prefill_sparse_q8(queries, cache, index_queries, pooled_keys, query_start, key_tokens, *,
                       num_kv_heads, indexer_head_dim, compress_ratio, token_budget, scale):
    """Zero-dequant 8-bit/K8V4 sparse QSA prefill using exact oMLX block selection + qsa8.prefill_sparse_attend."""
    from mlx_vlm.models.qwen4_exp import qsa_fast as q
    from nuekernels import qsa8

    q_tokens = int(queries.shape[2])
    max_blocks = key_tokens // compress_ratio
    block_budget = token_budget // compress_ratio
    q_chunk = min(q_tokens, 512, max(32, (64 * 1024 * 1024) // max(1, max_blocks * 4)))
    selected_width = min(max_blocks, block_budget)

    outs = []
    for start in range(0, q_tokens, q_chunk):
        stop = min(start + q_chunk, q_tokens)
        ct = stop - start
        abs_q = query_start + mx.arange(start, stop, dtype=mx.int32)
        complete_counts = ((abs_q + 1) // compress_ratio)[None]

        if max_blocks:
            ciq = index_queries[:, start:stop]
            block_scores = q._native_indexer_scores(
                ciq, pooled_keys, head_dim=indexer_head_dim,
                compress_ratio=compress_ratio, mask_q_offset=query_start + start,
            )
            if block_scores is None:
                block_scores = q._portable_indexer_scores(ciq, pooled_keys, indexer_head_dim)
                valid_blocks = mx.arange(max_blocks)[None, None, :] < complete_counts[..., None]
                block_scores = mx.where(valid_blocks, block_scores, mx.finfo(block_scores.dtype).min)

            canonical = mx.broadcast_to(
                mx.arange(selected_width, dtype=mx.int32)[None, None], (1, ct, selected_width)
            )
            if max_blocks > block_budget:
                ranked = q._native_topk_indices(block_scores, block_budget)
                if ranked is None:
                    ranked = mx.argpartition(block_scores, kth=-block_budget, axis=-1)[..., -block_budget:].astype(mx.int32)
                    ranked = mx.sort(ranked, axis=-1)
                selected_blocks = mx.where((complete_counts <= block_budget)[..., None], canonical, ranked)
            else:
                selected_blocks = canonical
        else:
            selected_blocks = mx.zeros((1, ct, 0), dtype=mx.int32)

        outs.append(qsa8.prefill_sparse_attend(
            queries[:, :, start:stop], cache.keys, cache.values, selected_blocks,
            query_start + start, num_kv_heads, cache.capacity, scale, ratio=compress_ratio,
        ))
    return outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=1)


_NATIVE_QSA_TOPK = None


def _get_native_qsa_topk():
    global _NATIVE_QSA_TOPK
    if _NATIVE_QSA_TOPK is None:
        try:
            from omlx.custom_kernels.sparse_index import fast as sf

            _NATIVE_QSA_TOPK = sf.qsa_topk_indices if sf.is_native_available() else False
        except Exception:  # noqa: BLE001
            _NATIVE_QSA_TOPK = False
    return _NATIVE_QSA_TOPK or None


def _select_batch(iq, bank, needed, visible, ratio, topk):
    """oMLX's batched_causal_block_selection for one query a row, with block scores from qsa8 kernel
    and native Metal qsa_topk_indices when available (bit-exact, pre-sorted, 1.28-1.33x faster at B=16..32)."""
    from nuekernels import qsa8

    complete = visible // ratio
    scores = qsa8.index_scores(iq, bank, needed, complete)
    nat_topk = _get_native_qsa_topk()
    if nat_topk is not None and topk == 512 and needed >= 512 and scores.dtype == mx.float32:
        chosen = nat_topk(scores[None], 512)[0]
    else:
        chosen = mx.sort(mx.argpartition(scores, kth=-topk, axis=-1)[..., -topk:].astype(mx.int32), axis=-1)
    B = chosen.shape[0]
    tokens = (chosen[..., None] * ratio + mx.arange(ratio, dtype=mx.int32)).reshape(B, topk * ratio)
    tail = complete[:, None] * ratio + mx.arange(ratio - 1, dtype=mx.int32)
    valid = mx.concatenate([mx.repeat(chosen < complete[:, None], ratio, axis=-1), tail < visible[:, None]], axis=-1)
    return mx.where(valid, mx.concatenate([tokens, tail], axis=-1), 0), valid


def _batch(self, x, cache, position_ids):
    """Q8Batch decode (length == 1), batched speculative verify (2 <= length <= 8),
    and equal-width packed multi-request prefill (length > 8)."""
    from mlx_vlm.models.qwen4_exp import qsa_fast as q

    batch, length, _ = x.shape
    ix = self.indexer
    ratio = ix.compress_ratio
    budget = ix.token_budget
    kv = cache.kv_cache
    prev_lens = list(kv.lens)
    iq_raw, raw_keys = _indexer_inputs(self, x, False)
    positions = position_ids if position_ids is not None else ix._default_position_ids(batch, cache.offset, length)
    rot_pos = positions if positions.ndim == 3 else mx.broadcast_to(positions[None], (3, batch, length))
    if length <= 8:
        cache.append_indexer_ragged(raw_keys, positions)
    iq = ix._apply_rope(ix.q_layernorm(iq_raw).transpose(0, 2, 1, 3), positions)
    queries, _, _, gate, _ = self._prepare_projected_qkv(self.q_proj(x), self.k_proj(x), self.v_proj(x), cache,
                                                         rot_pos, None, None)
    lens = kv.lens

    if length > 8:
        # Equal-width packed multi-request prefill: linear/MoE/GDN/QKV ran ONCE across all B lanes!
        bank, _ = cache.append_and_pool_prefill(raw_keys, positions, ratio, ix.k_layernorm, ix._apply_rope)
        iq_t = iq.transpose(0, 2, 1, 3)  # [B, length, n_heads, ix_dim]
        lane_outs = []
        for b in range(batch):
            past_b = prev_lens[b]
            len_b = lens[b]
            q_b = queries[b: b + 1]  # [1, HQ, length, 256]
            kp_b, vp_b, _, _ = kv.extract_parts(b)
            cap_b = int(kp_b[0].shape[2])
            dense = min(length, max(0, budget + ratio - 1 - past_b))
            if length - dense == 1:
                dense -= 1
            parts_b = []
            if dense > 0:
                dn = past_b + dense
                k_d = _deq_k(tuple(p[..., :dn, :] for p in kp_b)).astype(q_b.dtype)
                v_d = _deq_v(tuple(p[..., :dn, :] for p in vp_b)).astype(q_b.dtype)
                parts_b.append(mx.fast.scaled_dot_product_attention(
                    q_b[:, :, :dense], k_d, v_d, scale=self.scale, mask="causal"
                ).transpose(0, 2, 1, 3))
            if dense < length:
                po_b = cache._ix_pooled[b]
                pk_b = bank[b: b + 1, :po_b, :] if (bank is not None and po_b > 0) else mx.zeros((1, 0, ix.head_dim), dtype=q_b.dtype)

                class _TmpCache:
                    keys = kp_b
                    values = vp_b
                    capacity = cap_b

                parts_b.append(_prefill_sparse_q8(
                    q_b[:, :, dense:], _TmpCache(), iq_t[b: b + 1, dense:], pk_b,
                    past_b + dense, len_b,
                    num_kv_heads=self.num_key_value_heads, indexer_head_dim=ix.head_dim,
                    compress_ratio=ratio, token_budget=budget, scale=self.scale,
                ))
            lane_outs.append(parts_b[0] if len(parts_b) == 1 else mx.concatenate(parts_b, axis=1))
        out = mx.concatenate(lane_outs, axis=0).reshape(batch, length, -1)
        return self.o_proj(out * mx.sigmoid(gate))

    if length == 1:
        # Always pool newly completed blocks so rolling tail stays compact!
        bank, needed = cache.update_pooled_bank_ragged(lens, ratio, ix.k_layernorm, ix._apply_rope)
        if any(n // ratio > ix.block_topk for n in lens):
            visible = mx.array(lens, dtype=mx.int32)
            if USE_KERNEL and bank is not None and bank.dtype == iq.dtype == mx.bfloat16:
                tokens, valid = _select_batch(iq, bank, needed, visible, ratio, ix.block_topk)
            else:
                pooled = bank[:, :needed, :]
                tokens, valid = q.batched_causal_block_selection(iq, pooled, visible[:, None], compress_ratio=ratio,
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

            at = mx.where(valid, kv.map_tokens(tokens), -1)
            out = qsa8.attend(queries, kv.kp, kv.vp, at, self.num_key_value_heads, self.num_key_value_heads, 1,
                              self.scale, **KERNEL_CFG)
        else:
            k, v = kv.gather(tokens)
            k, v = k.astype(queries.dtype), v.astype(queries.dtype)
            out = mx.fast.scaled_dot_product_attention(queries, k, v, scale=self.scale, mask=valid[:, None, None])
        out = out.transpose(0, 2, 1, 3).reshape(batch, length, -1)
        return self.o_proj(out * mx.sigmoid(gate))

    # Multi-row batched verify (length == W > 1)
    bank, needed = cache.update_pooled_bank_ragged(prev_lens, ratio, ix.k_layernorm, ix._apply_rope)
    if any(n // ratio > ix.block_topk for n in prev_lens):
        visible_hist = mx.array(prev_lens, dtype=mx.int32)
        iq0 = iq[:, :, :1, :]
        if USE_KERNEL and bank is not None and bank.dtype == iq0.dtype == mx.bfloat16:
            tokens_hist, valid_hist = _select_batch(iq0, bank, needed, visible_hist, ratio, ix.block_topk)
        else:
            pooled = bank[:, :needed, :]
            tokens_hist, valid_hist = q.batched_causal_block_selection(
                iq0, pooled, visible_hist[:, None], compress_ratio=ratio,
                block_topk=ix.block_topk, indexer_head_dim=ix.head_dim)
            tokens_hist, valid_hist = tokens_hist[:, 0], valid_hist[:, 0]
    else:
        width = max(prev_lens) if prev_lens else 0
        if width > 0:
            cols = mx.arange(width, dtype=mx.int32)[None]
            n = mx.array(prev_lens, dtype=mx.int32)[:, None]
            valid_hist = cols < n
            tokens_hist = mx.where(valid_hist, cols, 0)
        else:
            valid_hist = mx.zeros((batch, 1), dtype=mx.bool_)
            tokens_hist = mx.zeros((batch, 1), dtype=mx.int32)

    at_hist = mx.where(valid_hist, kv.map_tokens(tokens_hist), -1)
    at_blk = kv.tail_pool_rows(prev_lens, length)

    if USE_KERNEL:
        from nuekernels import qsa8

        out = qsa8.attend_verify(queries, kv.kp, kv.vp, at_hist, at_blk,
                                 self.num_key_value_heads, self.num_key_value_heads, 1, self.scale)
    else:
        prev_arr = mx.array(prev_lens, dtype=mx.int32)
        blk_tokens = prev_arr[:, None] + mx.arange(length, dtype=mx.int32)[None, :]
        all_tokens = mx.concatenate([tokens_hist, blk_tokens], axis=1)
        k, v = kv.gather(all_tokens)
        k, v = k.astype(queries.dtype), v.astype(queries.dtype)
        hist_m = mx.broadcast_to(valid_hist[:, None, None, :], (batch, 1, length, tokens_hist.shape[1]))
        wi = mx.arange(length, dtype=mx.int32)
        blk_m = mx.broadcast_to((wi[:, None] >= wi[None, :])[None, None, :, :], (batch, 1, length, length))
        full_m = mx.concatenate([hist_m, blk_m], axis=-1)
        out = mx.fast.scaled_dot_product_attention(queries, k, v, scale=self.scale, mask=full_m)

    out = out.transpose(0, 2, 1, 3).reshape(batch, length, -1)
    return self.o_proj(out * mx.sigmoid(gate))


def install(v_bits=8):
    """Route Qwen4ExpAttention calls on Q8Cache / Q8Batch to the compact paths above."""
    global _PATCHED, V_BITS
    V_BITS = 4 if int(v_bits) == 4 else 8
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
    log.info("qwen4: compact K%dV%d QSA cache routes installed (rolling-tail indexer + shared-prefix pool)",
             K_BITS, V_BITS)
