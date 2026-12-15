"""DFlash2 speculative decoding for Qwen4-35B-A3B (single and batched, 1-16 lanes).

Implements RadixArk's DFlash2DraftModel (5 causal GQA layers with dynamic
2-tap group-16 convolutions, 2048-token sliding context window, shared target
embed_tokens and lm_head, and rank-256 top-16 bigram candidate_selector).

Reference semantics verified against RadixArk/Qwen4-35B-A3B-Dflash2 (Apache-2.0)
and incoai/splash (Apache-2.0):
  - Target capture: for target_layer_ids [19, 23, 27, 31, 35], capture the
    mixed normalized tensor produced by layer (id + 1)'s attn_hyper_connection
    inside the same target forward pass (no extra target pass).
  - Draft input: 8 rows [embed(anchor), embed(mask_token_id) * 7] at RoPE
    positions [pos, pos+1, ..., pos+7], where pos = committed cache_length.
  - Proposals: draft output rows 1..7 (or 1..k) feed shared lm_head and
    candidate_selector.hidden_projection.
  - Candidate selector: for each proposal position p in 0..k-1, take top-16
    candidates from unary logits, add bigram edge score
    <pred_codebook[prev] * sel_hidden[p], succ_codebook[cand]>, and form the
    draft chain + exact sparse-16 proposal distribution q for rejection sampling.
"""
import json
import logging
import math
import os
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

log = logging.getLogger("nuemac.qwen4.dflash2")

WINDOW = 2048
BLOCK_SIZE = 8
PROPOSAL_TOKENS = BLOCK_SIZE - 1  # 7 proposals + 1 anchor
TOP_K_CANDS = 16
DRAFT_Q_GROUP = 64
ACTIVE_VOCAB_CUT = 100352         # Covers ASCII/Latin/code/JSON/math BPE merges in Qwen4's 248K vocab
ACTIVE_VOCAB_TAIL = 512           # Always include special/chat/tool/think tokens at end of vocab


def _qpack(w, bits, group_size=DRAFT_Q_GROUP):
    """Quantize a 2D weight [out, in] to 4/8-bit affine if enabled and divisible by group_size."""
    if bits in (4, 8) and w.ndim == 2 and w.shape[1] % group_size == 0:
        return tuple(mx.quantize(w, group_size=group_size, bits=bits))
    return w


def _qlinear(x, w, bits, group_size=DRAFT_Q_GROUP):
    """Linear projection supporting both quantized tuples/lists (w, scales, biases) and dense BF16 weights."""
    if isinstance(w, (tuple, list)):
        return mx.quantized_matmul(x, w[0], w[1], w[2], transpose=True, group_size=group_size, bits=bits)
    return x @ w.T


# ---- Target layer capture hook (zero extra target pass) -------------------------------------------------------------
_CAPTURE_STATE = None  # None or {"slots": [None]*5, "tail": int|None}
_CAPTURE_PATCHED = False


def install_target_capture_hook(lm):
    """Patch Qwen4ExpGatedResidual.__call__ once (same class-level pattern as q8kv.py)
    so tagged next-layer attn_hyper_connection modules capture `mixed` in-pass."""
    global _CAPTURE_PATCHED
    if _CAPTURE_PATCHED:
        return
    from mlx_vlm.models.qwen4_exp import language as ql

    cls = ql.Qwen4ExpGatedResidual
    orig = cls.__call__

    def call(self, *args, **kwargs):
        out = orig(self, *args, **kwargs)
        st = _CAPTURE_STATE
        if st is not None:
            slot = getattr(self, "_nuemac_cap_slot", -1)
            if slot >= 0:
                mixed = out[0] if isinstance(out, tuple) else out
                tail = st["tail"]
                if tail is not None and mixed.shape[1] > tail:
                    mixed = mixed[:, -tail:, :]
                st["slots"][slot] = mixed
        return out

    cls.__call__ = call
    _CAPTURE_PATCHED = True


def attach_capture_wrappers(lm, target_layer_ids):
    """Tag layers[i + 1]['attn_hyper_connection'] with its capture slot (no dict replacement)."""
    install_target_capture_hook(lm)
    layers = lm.model.layers
    for slot, tid in enumerate(target_layer_ids):
        nxt = int(tid) + 1
        if nxt >= len(layers):
            raise ValueError(f"dflash2: target_layer_id {tid} has no next layer (n_layers={len(layers)})")
        layers[nxt]["attn_hyper_connection"]._nuemac_cap_slot = slot


class CaptureSession:
    """Context manager enabling in-pass hidden capture for a single target forward."""

    def __init__(self, n_slots=5, tail=None):
        self.state = {"slots": [None] * n_slots, "tail": tail}
        self._prev = None

    def __enter__(self):
        global _CAPTURE_STATE
        self._prev = _CAPTURE_STATE
        _CAPTURE_STATE = self.state
        return self

    def __exit__(self, exc_type, exc, tb):
        global _CAPTURE_STATE
        _CAPTURE_STATE = self._prev

    def concat(self):
        slots = self.state["slots"]
        if any(s is None for s in slots):
            missing = [i for i, s in enumerate(slots) if s is None]
            raise RuntimeError(f"dflash2: target capture missed slots {missing}")
        return mx.concatenate(slots, axis=-1)


# ---- DFlash2 Draft Model --------------------------------------------------------------------------------------------
def _dflash_conv(x, dynamic, base_kernel, group_size=16, finish=False, residual=None):
    """Exact 2-tap group-16 dynamic convolution (matching Splash draft_conv_phase).

    x:           [B, R, D] bf16
    dynamic:     [B, R, 2, 2, G] bf16  (G = D // group_size)
    base_kernel: [2, 2, D] bf16
    """
    kind = 1 if finish else 0
    B, R, D = x.shape
    G = D // group_size
    d0 = mx.broadcast_to(dynamic[:, :, kind, 0, :, None], (B, R, G, group_size)).reshape(B, R, D)
    d1 = mx.broadcast_to(dynamic[:, :, kind, 1, :, None], (B, R, G, group_size)).reshape(B, R, D)
    w0 = base_kernel[kind, 0] + d0
    w1 = base_kernel[kind, 1] + d1
    val = x * w0
    if R > 1:
        x_prev = mx.concatenate([mx.zeros((B, 1, D), dtype=x.dtype), x[:, :-1, :]], axis=1)
        val = val + x_prev * w1
    if finish and residual is not None:
        val = val + residual
    return val


class DraftLayer:
    """One causal GQA layer of DFlash2DraftModel with attention_conv and mlp_conv.

    Supports 4-bit / 8-bit affine weight quantization (`draft_bits=4` by default, cutting draft
    weight bandwidth 3.6x from 0.79 GB -> 0.22 GB while keeping target verification exact).
    """

    def __init__(self, weights, prefix, n_q, n_kv, head_dim, conv_group, rope_theta, eps, draft_bits=4):
        self.n_q = n_q
        self.n_kv = n_kv
        self.head_dim = head_dim
        self.conv_group = conv_group
        self.rope_theta = rope_theta
        self.eps = eps
        self.scale = head_dim ** -0.5
        self.draft_bits = int(draft_bits)

        self.in_norm = weights[prefix + "input_layernorm.weight"]
        self.post_norm = weights[prefix + "post_attention_layernorm.weight"]

        self.attn_base = weights[prefix + "attention_conv.base_kernel"]
        self.attn_dyn_w = weights[prefix + "attention_conv.kernel_projection.weight"]
        self.mlp_base = weights[prefix + "mlp_conv.base_kernel"]
        self.mlp_dyn_w = weights[prefix + "mlp_conv.kernel_projection.weight"]

        q_w = weights[prefix + "self_attn.q_proj.weight"]
        k_w = weights[prefix + "self_attn.k_proj.weight"]
        v_w = weights[prefix + "self_attn.v_proj.weight"]
        o_w = weights[prefix + "self_attn.o_proj.weight"]
        self.q_norm = weights[prefix + "self_attn.q_norm.weight"]
        self.k_norm = weights[prefix + "self_attn.k_norm.weight"]

        gate_w = weights[prefix + "mlp.gate_proj.weight"]
        up_w = weights[prefix + "mlp.up_proj.weight"]
        down_w = weights[prefix + "mlp.down_proj.weight"]
        self.inter_size = int(gate_w.shape[0])

        self.kv_w = _qpack(mx.concatenate([k_w, v_w], axis=0), self.draft_bits)
        self.qkv_w = _qpack(mx.concatenate([q_w, k_w, v_w], axis=0), self.draft_bits)
        self.o_w = _qpack(o_w, self.draft_bits)
        self.gate_up_w = _qpack(mx.concatenate([gate_w, up_w], axis=0), self.draft_bits)
        self.down_w = _qpack(down_w, self.draft_bits)

    def eval_arrays(self):
        out = []
        for w in (self.kv_w, self.qkv_w, self.o_w, self.gate_up_w, self.down_w):
            if isinstance(w, tuple):
                out.extend(w)
            else:
                out.append(w)
        return out

    def project_context_kv(self, h_ctx, start_pos):
        """Project normalized context hidden [B, T, D] into rotated K and V [B, n_kv, T, head_dim]."""
        B, T, _ = h_ctx.shape
        kv_dim = self.n_kv * self.head_dim
        kv = _qlinear(h_ctx, self.kv_w, self.draft_bits)
        k = kv[..., :kv_dim].reshape(B, T, self.n_kv, self.head_dim).transpose(0, 2, 1, 3)
        v = kv[..., kv_dim:].reshape(B, T, self.n_kv, self.head_dim).transpose(0, 2, 1, 3)
        k = mx.fast.rms_norm(k, self.k_norm, self.eps)
        k = mx.fast.rope(k, self.head_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=start_pos)
        return k, v

    def __call__(self, h, ctx_k, ctx_v, ctx_mask, positions):
        """Run one draft layer over [B, R, D] with per-lane context K/V [B, n_kv, C, hd]."""
        B, R, D = h.shape
        G = D // self.conv_group
        q_dim = self.n_q * self.head_dim
        kv_dim = self.n_kv * self.head_dim

        # 1. Attention block with dynamic conv Prepare & Residual
        n1 = mx.fast.rms_norm(h, self.in_norm, self.eps)
        dyn_a = (n1 @ self.attn_dyn_w.T).reshape(B, R, 2, 2, G)
        x_a = _dflash_conv(n1, dyn_a, self.attn_base, self.conv_group, finish=False)

        qkv = _qlinear(x_a, self.qkv_w, self.draft_bits)
        q = qkv[..., :q_dim].reshape(B, R, self.n_q, self.head_dim).transpose(0, 2, 1, 3)
        k = qkv[..., q_dim: q_dim + kv_dim].reshape(B, R, self.n_kv, self.head_dim).transpose(0, 2, 1, 3)
        v = qkv[..., q_dim + kv_dim:].reshape(B, R, self.n_kv, self.head_dim).transpose(0, 2, 1, 3)
        q = mx.fast.rms_norm(q, self.q_norm, self.eps)
        k = mx.fast.rms_norm(k, self.k_norm, self.eps)
        q = mx.fast.rope(q, self.head_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=positions)
        k = mx.fast.rope(k, self.head_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=positions)

        if ctx_k is not None and ctx_k.shape[2] > 0:
            k_all = mx.concatenate([ctx_k, k], axis=2)
            v_all = mx.concatenate([ctx_v, v], axis=2)
        else:
            k_all, v_all = k, v

        attn = mx.fast.scaled_dot_product_attention(q, k_all, v_all, scale=self.scale, mask=ctx_mask)
        attn = attn.transpose(0, 2, 1, 3).reshape(B, R, q_dim)
        proj_a = _qlinear(attn, self.o_w, self.draft_bits)
        h = _dflash_conv(proj_a, dyn_a, self.attn_base, self.conv_group, finish=True, residual=h)

        # 2. MLP block with dynamic conv Prepare & Residual
        n2 = mx.fast.rms_norm(h, self.post_norm, self.eps)
        dyn_m = (n2 @ self.mlp_dyn_w.T).reshape(B, R, 2, 2, G)
        x_m = _dflash_conv(n2, dyn_m, self.mlp_base, self.conv_group, finish=False)

        gu = _qlinear(x_m, self.gate_up_w, self.draft_bits)
        inter = self.inter_size
        mlp_h = nn.silu(gu[..., :inter]) * gu[..., inter:]
        proj_m = _qlinear(mlp_h, self.down_w, self.draft_bits)
        h = _dflash_conv(proj_m, dyn_m, self.mlp_base, self.conv_group, finish=True, residual=h)
        return h


class DraftKV:
    """Single-sequence sliding context cache (up to 2048 tokens) for DFlash2.

    Also retains the normalized projected context hidden window (`ctx_win`) so
    multi-turn prompt reuse (Engine.idle) can snapshot/restore cleanly.
    """

    def __init__(self, n_layers=5, window=WINDOW):
        self.n_layers = n_layers
        self.window = window
        self.pos = 0          # total committed target tokens (RoPE offset for next anchor)
        self.k = [None] * n_layers  # each [1, n_kv, len<=window, hd] bf16
        self.v = [None] * n_layers
        self.ctx_win = None   # [1, len<=window, 2048] bf16 (for snapshot/rebuild if needed)

    @property
    def length(self):
        return 0 if self.k[0] is None else int(self.k[0].shape[2])

    def append(self, k_list, v_list, n_toks, h_ctx=None):
        """Append n_toks new committed context entries, keeping at most `window`."""
        for i in range(self.n_layers):
            if self.k[i] is None:
                kk, vv = k_list[i], v_list[i]
            else:
                kk = mx.concatenate([self.k[i], k_list[i]], axis=2)
                vv = mx.concatenate([self.v[i], v_list[i]], axis=2)
            if kk.shape[2] > self.window:
                kk = kk[:, :, -self.window:, :]
                vv = vv[:, :, -self.window:, :]
            self.k[i] = kk
            self.v[i] = vv
        if h_ctx is not None:
            if self.ctx_win is None:
                cw = h_ctx
            else:
                cw = mx.concatenate([self.ctx_win, h_ctx], axis=1)
            if cw.shape[1] > self.window:
                cw = cw[:, -self.window:, :]
            self.ctx_win = cw
        self.pos += int(n_toks)

    def snapshot(self):
        """Lightweight snapshot for prompt reuse (shares immutable MLX array refs)."""
        return (self.pos, list(self.k), list(self.v), self.ctx_win)

    def restore(self, snap):
        self.pos, ks, vs, cw = snap
        self.k = list(ks)
        self.v = list(vs)
        self.ctx_win = cw


class BatchedDraftKV:
    """Right-aligned (0-indexed per lane) sliding draft K/V pool for L concurrent lanes.

    Each lane b has its own ring/buffer of up to `window` (2048) tokens and its own
    committed length `lens[b]` and absolute RoPE position `pos[b]`. Joining/leaving
    follows DecodeBatch membership with minimal copying.
    """

    def __init__(self, n_layers=5, n_kv=2, head_dim=128, window=WINDOW):
        self.n_layers = n_layers
        self.n_kv = n_kv
        self.head_dim = head_dim
        self.window = window
        self.rows = []       # list of Request objects (parallel to DecodeBatch.rows)
        self.pos = []        # per-lane committed token count (RoPE offset for anchor)
        self.lens = []       # per-lane valid entries in k/v (<= window)
        self.k = None        # list[n_layers] of [L, n_kv, cap, hd] bf16
        self.v = None
        self.cap = 0

    def _alloc(self, L, cap):
        return (
            [mx.zeros((L, self.n_kv, cap, self.head_dim), dtype=mx.bfloat16) for _ in range(self.n_layers)],
            [mx.zeros((L, self.n_kv, cap, self.head_dim), dtype=mx.bfloat16) for _ in range(self.n_layers)],
        )

    def sync_membership(self, reqs):
        """Ensure BatchedDraftKV holds exactly `reqs` in the exact same order."""
        # Release any request no longer in reqs
        for r in [r for r in self.rows if r not in reqs]:
            self.release(r)
        # Add newly joined requests
        new = [r for r in reqs if r not in self.rows]
        if new:
            for r in new:
                dkv = getattr(r, "draft_kv", None)
                if dkv is None:
                    dkv = DraftKV(self.n_layers, self.window)
                    r.draft_kv = dkv
            all_rows = self.rows + new
            all_pos = self.pos + [r.draft_kv.pos for r in new]
            all_lens = self.lens + [r.draft_kv.length for r in new]
            need_cap = min(self.window, max(64, max(all_lens, default=0) + 64))
            # Round cap up to power-of-2 / 256 steps up to window
            cap = min(self.window, ((need_cap + 255) // 256) * 256)
            nk, nv = self._alloc(len(all_rows), cap)
            old_n = len(self.rows)
            if old_n > 0 and self.k is not None:
                copy_len = min(self.cap, cap)
                for i in range(self.n_layers):
                    nk[i][:old_n, :, :copy_len, :] = self.k[i][:, :, :copy_len, :]
                    nv[i][:old_n, :, :copy_len, :] = self.v[i][:, :, :copy_len, :]
            for idx_new, r in enumerate(new):
                b = old_n + idx_new
                dkv = r.draft_kv
                ln = dkv.length
                if ln > 0:
                    for i in range(self.n_layers):
                        nk[i][b: b + 1, :, :ln, :] = dkv.k[i][:, :, -ln:, :]
                        nv[i][b: b + 1, :, :ln, :] = dkv.v[i][:, :, -ln:, :]
                # Keep ctx_win on r.draft_kv; drop duplicate k/v refs while batched
                dkv.k = [None] * self.n_layers
                dkv.v = [None] * self.n_layers
            mx.eval(nk, nv)
            self.rows = all_rows
            self.pos = all_pos
            self.lens = all_lens
            self.k, self.v, self.cap = nk, nv, cap
        # Reorder to match reqs if order differs
        if self.rows != list(reqs):
            order = [self.rows.index(r) for r in reqs]
            idx_arr = mx.array(order, dtype=mx.int32)
            self.k = [mx.take(c, idx_arr, axis=0) for c in self.k]
            self.v = [mx.take(c, idx_arr, axis=0) for c in self.v]
            self.rows = [self.rows[i] for i in order]
            self.pos = [self.pos[i] for i in order]
            self.lens = [self.lens[i] for i in order]
            mx.eval(self.k, self.v)

    def release(self, r):
        if r not in self.rows:
            return
        idx = self.rows.index(r)
        dkv = getattr(r, "draft_kv", None)
        if dkv is None:
            dkv = DraftKV(self.n_layers, self.window)
            r.draft_kv = dkv
        ln = self.lens[idx]
        dkv.pos = self.pos[idx]
        if ln > 0 and self.k is not None:
            dkv.k = [mx.contiguous(c[idx: idx + 1, :, :ln, :]) for c in self.k]
            dkv.v = [mx.contiguous(c[idx: idx + 1, :, :ln, :]) for c in self.v]
            mx.eval(dkv.k, dkv.v)
        else:
            dkv.k = [None] * self.n_layers
            dkv.v = [None] * self.n_layers
        self.rows.pop(idx)
        self.pos.pop(idx)
        self.lens.pop(idx)
        if not self.rows:
            self.k = self.v = None
            self.cap = 0
        else:
            keep = mx.array([i for i in range(len(self.rows) + 1) if i != idx], dtype=mx.int32)
            self.k = [mx.take(c, keep, axis=0) for c in self.k]
            self.v = [mx.take(c, keep, axis=0) for c in self.v]
            mx.eval(self.k, self.v)

    def append_per_lane(self, k_new_layers, v_new_layers, counts):
        """Commit `counts[b]` (in 1..W) newly accepted tokens for each lane b.

        k_new_layers[i]: [L, n_kv, W, hd] bf16 (already RoPE'd at [pos[b]..pos[b]+W-1]).
        """
        L = len(self.rows)
        max_new = max(counts)
        max_after = max(ln + c for ln, c in zip(self.lens, counts))
        # Grow buffer up to window if needed
        if max_after > self.cap and self.cap < self.window:
            new_cap = min(self.window, ((max_after + 255) // 256) * 256)
            nk, nv = self._alloc(L, new_cap)
            if self.cap > 0:
                for i in range(self.n_layers):
                    nk[i][:, :, :self.cap, :] = self.k[i]
                    nv[i][:, :, :self.cap, :] = self.v[i]
            self.k, self.v, self.cap = nk, nv, new_cap

        # Per-lane write: if lane b fits in cap, write in-place; if it exceeds window, slide left
        for b in range(L):
            c = int(counts[b])
            if c <= 0:
                continue
            ln = self.lens[b]
            if ln + c <= self.window:
                for i in range(self.n_layers):
                    self.k[i][b, :, ln: ln + c, :] = k_new_layers[i][b, :, :c, :]
                    self.v[i][b, :, ln: ln + c, :] = v_new_layers[i][b, :, :c, :]
                self.lens[b] = ln + c
            else:
                keep_old = self.window - c
                for i in range(self.n_layers):
                    old_tail = self.k[i][b, :, ln - keep_old: ln, :]
                    self.k[i][b, :, :self.window, :] = mx.concatenate([old_tail, k_new_layers[i][b, :, :c, :]], axis=1)
                    old_tail_v = self.v[i][b, :, ln - keep_old: ln, :]
                    self.v[i][b, :, :self.window, :] = mx.concatenate([old_tail_v, v_new_layers[i][b, :, :c, :]], axis=1)
                self.lens[b] = self.window
            self.pos[b] += c

    def active_kv_and_mask(self, R=BLOCK_SIZE):
        """Return (ctx_k_layers, ctx_v_layers, additive_mask [L, 1, R, C + R], pos_arr [L]).

        Splash rule: a query row attends at most `window - 1` (2047) old context tokens
        plus causal rows `0..r` in the current R-token block.
        """
        L = len(self.rows)
        max_old = min(self.window - 1, max(self.lens, default=0))
        pos_arr = mx.array(self.pos, dtype=mx.int32)
        if max_old == 0:
            # Pure causal R x R mask
            r_idx = mx.arange(R, dtype=mx.int32)
            causal = r_idx[:, None] >= r_idx[None, :]
            mask = mx.where(causal, mx.array(0.0, mx.bfloat16), mx.array(-1e9, mx.bfloat16))[None, None, :, :]
            return [None] * self.n_layers, [None] * self.n_layers, mask, pos_arr

        # Slice each lane's last `max_old` slots? Lanes with lens[b] == window keep slots 1..window-1 (2047);
        # lanes with lens[b] < window keep slots 0..lens[b]-1 and mask out >= lens[b].
        # For simplicity and zero scatter copy: slice 0..C where C = max(lens) (<=2048),
        # and mask out slot 0 for any lane with lens[b] == window (keeping last 2047!).
        C = max(self.lens)
        ctx_k = [c[:, :, :C, :] for c in self.k]
        ctx_v = [c[:, :, :C, :] for c in self.v]

        col = mx.arange(C, dtype=mx.int32)[None, :]  # [1, C]
        lens_arr = mx.array(self.lens, dtype=mx.int32)[:, None]  # [L, 1]
        start_arr = mx.maximum(lens_arr - (self.window - 1), 0)
        old_valid = (col >= start_arr) & (col < lens_arr)  # [L, C]
        old_valid_4d = mx.broadcast_to(old_valid[:, None, None, :], (L, 1, R, C))

        r_idx = mx.arange(R, dtype=mx.int32)
        cur_valid = mx.broadcast_to((r_idx[:, None] >= r_idx[None, :])[None, None, :, :], (L, 1, R, R))
        valid = mx.concatenate([old_valid_4d, cur_valid], axis=-1)  # [L, 1, R, C + R]
        mask = mx.where(valid, mx.array(0.0, mx.bfloat16), mx.array(-1e9, mx.bfloat16))
        return ctx_k, ctx_v, mask, pos_arr


class DFlash2DraftModel:
    """Loaded RadixArk DFlash2 draft model sharing target embed_tokens and lm_head."""

    def __init__(self, draft_path, target_lm):
        self.path = Path(draft_path)
        self.cfg = json.loads((self.path / "config.json").read_text(encoding="utf-8"))
        dc = self.cfg.get("dflash_config") or {}
        self.hidden_size = int(self.cfg["hidden_size"])
        self.vocab_size = int(self.cfg["vocab_size"])
        self.n_layers = int(self.cfg["num_hidden_layers"])
        self.n_q = int(self.cfg["num_attention_heads"])
        self.n_kv = int(self.cfg["num_key_value_heads"])
        self.head_dim = int(self.cfg["head_dim"])
        self.window = int(self.cfg.get("sliding_window", WINDOW))
        self.rope_theta = float(self.cfg.get("rope_theta", 1e7))
        self.eps = float(self.cfg.get("rms_norm_eps", 1e-6))
        self.block_size = int(dc.get("block_size", self.cfg.get("block_size", BLOCK_SIZE)))
        self.target_layer_ids = [int(x) for x in dc["target_layer_ids"]]
        self.mask_token_id = int(dc["mask_token_id"])
        self.conv_group = int(dc.get("conv_group_size", 16))
        self.selector_rank = int(dc.get("selector_rank", 256))
        self.selector_top_k = int(dc.get("selector_top_k", TOP_K_CANDS))

        self.target_lm = target_lm
        self.embed_tokens = target_lm.model.embed_tokens
        self.lm_head = target_lm.lm_head

        self.draft_bits = int(os.environ.get("NUEMAC_DFLASH2_BITS", "4"))
        self.vocab_prune = os.environ.get("NUEMAC_DFLASH2_VOCAB_PRUNE", "1") != "0"
        self.active_cut = min(ACTIVE_VOCAB_CUT, self.vocab_size)
        self.active_tail_start = max(self.active_cut, self.vocab_size - ACTIVE_VOCAB_TAIL)

        w = mx.load(str(self.path / "model.safetensors"))
        self.fc_w = _qpack(w["fc.weight"], self.draft_bits)
        self.hidden_norm = w["hidden_norm.weight"]
        self.norm = w["norm.weight"]
        self.sel_hidden_w = w["candidate_selector.hidden_projection.weight"]
        self.pred_codebook = w["candidate_selector.predecessor_codebook"]
        self.succ_codebook = w["candidate_selector.successor_codebook"]
        self.mask_emb = w.get("mask_embedding", None)

        self.layers = [
            DraftLayer(w, f"layers.{i}.", self.n_q, self.n_kv, self.head_dim,
                       self.conv_group, self.rope_theta, self.eps, draft_bits=self.draft_bits)
            for i in range(self.n_layers)
        ]

        # Zero-copy active-vocab head slices for QuantizedLinear lm_head (scores ~40.6% of 248K vocab on ASCII/code!)
        self._pruned_head = None
        if (self.vocab_prune and self.active_cut < self.active_tail_start
                and hasattr(self.lm_head, "weight") and hasattr(self.lm_head, "scales")
                and hasattr(self.lm_head, "biases") and hasattr(self.lm_head, "bits")
                and hasattr(self.lm_head, "group_size")):
            lh = self.lm_head
            c, t = self.active_cut, self.active_tail_start
            self._pruned_head = (
                (lh.weight[:c], lh.scales[:c], lh.biases[:c]),
                (lh.weight[t:], lh.scales[t:], lh.biases[t:]),
                int(lh.group_size),
                int(lh.bits),
            )

        # Precompute mask token embedding [1, 1, hidden] from target's table unless checkpoint ships one
        if self.mask_emb is not None:
            self._mask_vec = self.mask_emb.reshape(1, 1, self.hidden_size).astype(mx.bfloat16)
        else:
            self._mask_vec = self.embed_tokens(mx.array([[self.mask_token_id]], dtype=mx.int32))
        fc_arrs = list(self.fc_w) if isinstance(self.fc_w, tuple) else [self.fc_w]
        lyr_arrs = [a for l in self.layers for a in l.eval_arrays()]
        mx.eval(self._mask_vec, *fc_arrs, self.hidden_norm, self.norm,
                self.sel_hidden_w, self.pred_codebook, self.succ_codebook, *lyr_arrs)

        # Attach target layer capture hooks once
        install_target_capture_hook(target_lm)
        attach_capture_wrappers(target_lm, self.target_layer_ids)
        log.info("dflash2: loaded %s (%d layers, %dbit draft, vocab_prune=%s [%d+%d/%d], target_layers=%s, window=%d, block=%d)",
                 self.path.name, self.n_layers, self.draft_bits, self._pruned_head is not None,
                 self.active_cut, self.vocab_size - self.active_tail_start, self.vocab_size,
                 self.target_layer_ids, self.window, self.block_size)

    def _draft_lm_head(self, h_prop, allow_pruned=True):
        """Project draft hidden states to logits. Returns (logits, pruned_bool).

        When pruned, scores zero-copy head slices [0..active_cut) + [active_tail_start..V)
        (~40.6% of Qwen4's 248K vocab -> ~2.4x faster draft head & top16). Target verification
        ALWAYS uses the full 248K head, preserving exact output distribution.
        """
        if allow_pruned and self._pruned_head is not None:
            head_lo, head_hi, gs, bits = self._pruned_head
            l0 = mx.quantized_matmul(h_prop, head_lo[0], head_lo[1], head_lo[2], transpose=True, group_size=gs, bits=bits)
            l1 = mx.quantized_matmul(h_prop, head_hi[0], head_hi[1], head_hi[2], transpose=True, group_size=gs, bits=bits)
            return mx.concatenate([l0, l1], axis=-1), True
        return self.lm_head(h_prop), False

    def project_context(self, captured_hidden, start_pos):
        """Project captured 5-layer target hidden [B, T, 5*2048] into draft K/V layers.

        start_pos: int scalar or mx.array [B] giving RoPE position of token 0 in captured_hidden.
        Returns (k_layers, v_layers, h_norm).
        """
        h = mx.fast.rms_norm(_qlinear(captured_hidden, self.fc_w, self.draft_bits), self.hidden_norm, self.eps)
        ks, vs = [], []
        for lyr in self.layers:
            k, v = lyr.project_context_kv(h, start_pos)
            ks.append(k)
            vs.append(v)
        return ks, vs, h

    def build_single_context(self, captured_hidden, start_pos=0):
        """Build a DraftKV from a prefill's captured tail hidden states [1, T<=2048, 5*2048]."""
        dkv = DraftKV(self.n_layers, self.window)
        ks, vs, h = self.project_context(captured_hidden, int(start_pos))
        dkv.pos = int(start_pos)
        dkv.append(ks, vs, int(captured_hidden.shape[1]), h_ctx=h)
        mx.eval(dkv.k, dkv.v, dkv.ctx_win)
        return dkv

    def draft_batch(self, anchor_ids, ctx_k, ctx_v, ctx_mask, pos_arr, max_k=PROPOSAL_TOKENS,
                    temps=None, rng_seeds=None, use_selector=True, allow_pruned=True):
        """Run one batched DFlash2 forward for L lanes and propose up to `max_k` tokens/lane.

        anchor_ids: list[int] or mx.array [L] int32 (each lane's pending anchor token).
        temps: None (all greedy) or list[float] of length L.
        Returns dict with:
          - tokens: list[list[int]] length L, each length max_k
          - cands:  mx.array [L, max_k, 16] int32 (top-16 candidate token IDs per proposal)
          - q_probs: mx.array [L, max_k, 16] float32 (exact normalized proposal distribution over top-16)
          - chosen_q: list[list[float]] length L, each length max_k (q(d_j) for chosen token)
          - top1_probs: list[list[float]] length L, each length max_k (max prob for adaptive k)
        """
        L = len(anchor_ids)
        R = self.block_size
        k_out = max(1, min(int(max_k), R - 1))

        anc_arr = mx.array(anchor_ids, dtype=mx.int32)[:, None]  # [L, 1]
        anc_emb = self.embed_tokens(anc_arr)                     # [L, 1, D]
        masks = mx.broadcast_to(self._mask_vec, (L, R - 1, self.hidden_size))
        h = mx.concatenate([anc_emb, masks], axis=1)             # [L, 8, D]

        for i, lyr in enumerate(self.layers):
            h = lyr(h, ctx_k[i], ctx_v[i], ctx_mask, pos_arr)

        # Only rows 1..k_out predict the k_out proposals (saves lm_head compute when k_out < 7!)
        h_prop = mx.fast.rms_norm(h[:, 1: 1 + k_out, :], self.norm, self.eps)  # [L, k_out, D]
        can_prune = allow_pruned and all(t < self.active_cut or t >= self.active_tail_start for t in anchor_ids)
        logits, is_pruned = self._draft_lm_head(h_prop, allow_pruned=can_prune)

        # Top-16 candidates per (lane, pos) via fused Metal radix kernel (~0.4-0.8 ms vs ~9.4 ms mx.argpartition)
        top_k = self.selector_top_k
        if top_k == 16 and os.environ.get("NUEMAC_SAMPLE_KERNEL") != "0":
            from nuekernels import sample as nk_sample

            cand_ids, unary = nk_sample.top16_rows(logits)
        else:
            cand_ids = mx.argpartition(logits, kth=-top_k, axis=-1)[..., -top_k:].astype(mx.int32)
            unary = mx.take_along_axis(logits, cand_ids, axis=-1).astype(mx.float32)

        if is_pruned:
            # Map local pruned indices >= active_cut back to global tail token IDs [active_tail_start..V)
            tail_shift = self.active_tail_start - self.active_cut
            cand_ids = mx.where(cand_ids >= self.active_cut, cand_ids + tail_shift, cand_ids)

        if use_selector:
            sel_h = (h_prop @ self.sel_hidden_w.T).astype(mx.float32)  # [L, k_out, 256]
            succ_cb = mx.take(self.succ_codebook, cand_ids, axis=0).astype(mx.float32)  # [L, k_out, 16, 256]
        else:
            sel_h = succ_cb = None

        # Sequential bigram selection over pos = 0..k_out-1 (tiny [L, 16] ops!)
        if temps is None:
            temps = [0.0] * L
        greedy_all = all(t <= 0.0 for t in temps)
        temp_arr = mx.array([max(t, 1e-6) for t in temps], dtype=mx.float32)[:, None]  # [L, 1]

        prev_tok = mx.array(anchor_ids, dtype=mx.int32)  # [L]
        chosen_cols = []
        q_prob_rows = []
        chosen_q_cols = []
        top1_cols = []

        for pos in range(k_out):
            scores = unary[:, pos, :]  # [L, 16]
            if use_selector:
                pred_vec = mx.take(self.pred_codebook, prev_tok, axis=0).astype(mx.float32)  # [L, 256]
                ctx_vec = pred_vec * sel_h[:, pos, :]                                        # [L, 256]
                edge = (ctx_vec[:, None, :] * succ_cb[:, pos, :, :]).sum(axis=-1)            # [L, 16]
                scores = scores + edge

            # Softmax over top-16 (at temperature 1.0 for confidence / at lane temp for sampling)
            probs_t1 = mx.softmax(scores, axis=-1)
            top1_cols.append(mx.max(probs_t1, axis=-1))

            if greedy_all:
                pick_idx = mx.argmax(scores, axis=-1)  # [L]
                probs = probs_t1
            else:
                scaled = mx.where(mx.array([t > 0.0 for t in temps])[:, None], scores / temp_arr, scores)
                probs = mx.softmax(scaled, axis=-1)
                # Gumbel/categorical sample for sampled lanes, argmax for greedy lanes
                if rng_seeds is not None:
                    u = mx.random.uniform(shape=(L, top_k), key=rng_seeds[pos])
                else:
                    u = mx.random.uniform(shape=(L, top_k))
                gumbel = -mx.log(-mx.log(mx.clip(u, 1e-7, 1.0 - 1e-7)))
                samp_idx = mx.argmax(mx.log(mx.clip(probs, 1e-30, 1.0)) + gumbel, axis=-1)
                greedy_idx = mx.argmax(scores, axis=-1)
                pick_idx = mx.where(mx.array([t > 0.0 for t in temps]), samp_idx, greedy_idx)

            tok_pos = mx.take_along_axis(cand_ids[:, pos, :], pick_idx[:, None], axis=-1)[:, 0]  # [L]
            q_pos = mx.take_along_axis(probs, pick_idx[:, None], axis=-1)[:, 0]                  # [L]
            chosen_cols.append(tok_pos)
            q_prob_rows.append(probs)
            chosen_q_cols.append(q_pos)
            prev_tok = tok_pos

        chosen_mat = mx.stack(chosen_cols, axis=1)      # [L, k_out]
        q_probs = mx.stack(q_prob_rows, axis=1)         # [L, k_out, 16]
        chosen_q_mat = mx.stack(chosen_q_cols, axis=1)  # [L, k_out]
        top1_mat = mx.stack(top1_cols, axis=1)          # [L, k_out]
        mx.eval(chosen_mat, cand_ids, q_probs, chosen_q_mat, top1_mat)

        return {
            "tokens": chosen_mat.tolist(),
            "cands": cand_ids,
            "q_probs": q_probs,
            "chosen_q": chosen_q_mat.tolist(),
            "top1_probs": top1_mat.tolist(),
        }

    def draft_single(self, anchor_id, dkv: DraftKV, max_k=PROPOSAL_TOKENS, temp=0.0, use_selector=True):
        """Convenience wrapper for single-sequence drafting."""
        pos_arr = mx.array([dkv.pos], dtype=mx.int32)
        ln = dkv.length
        if ln > 0:
            # Keep at most window - 1 (2047) old tokens
            keep = min(ln, self.window - 1)
            ctx_k = [c[:, :, -keep:, :] for c in dkv.k]
            ctx_v = [c[:, :, -keep:, :] for c in dkv.v]
            # Causal mask for R query rows over keep old + R new
            R = self.block_size
            old_ok = mx.ones((1, 1, R, keep), dtype=mx.bool_)
            r_idx = mx.arange(R, dtype=mx.int32)
            cur_ok = (r_idx[:, None] >= r_idx[None, :])[None, None, :, :]
            valid = mx.concatenate([old_ok, cur_ok], axis=-1)
            mask = mx.where(valid, mx.array(0.0, mx.bfloat16), mx.array(-1e9, mx.bfloat16))
        else:
            R = self.block_size
            ctx_k = [None] * self.n_layers
            ctx_v = [None] * self.n_layers
            r_idx = mx.arange(R, dtype=mx.int32)
            mask = mx.where(r_idx[:, None] >= r_idx[None, :],
                            mx.array(0.0, mx.bfloat16), mx.array(-1e9, mx.bfloat16))[None, None, :, :]
        return self.draft_batch([int(anchor_id)], ctx_k, ctx_v, mask, pos_arr,
                                max_k=max_k, temps=[temp], use_selector=use_selector)


# ---- Phase 2 + 3: Batched Verify Hooks, Adaptive k, and End-to-End DFlash2Runner ------------------------------------
import os
import time as _time

_VERIFY_SESSION = None  # Active BatchedVerifySession during a batched target verify forward
_VERIFY_PATCHED = False


def attach_verify_wrappers(lm):
    """Install class-level GDN, PLE, and MoE pad-128 hooks once (preserving nn.Module dict layout)."""
    global _VERIFY_PATCHED
    for idx, layer in enumerate(lm.model.layers):
        if getattr(layer, "is_linear", False):
            layer["linear_attn"]._nuemac_layer_idx = idx
    if _VERIFY_PATCHED:
        return

    from mlx_vlm.models.qwen4_exp import language as ql
    from mlx_vlm.models.switch_layers import SwitchGLU

    # 1. GDN fused batched verify + deferred commit hook
    gdn_cls = ql.Qwen4ExpGatedDeltaNet
    orig_gdn = gdn_cls.__call__

    def gdn_call(self, inputs, mask=None, cache=None):
        sess = _VERIFY_SESSION
        if sess is None or cache is None or inputs.shape[1] <= 1:
            return orig_gdn(self, inputs, mask=mask, cache=cache)

        from nuekernels import gdn_verify

        B, W, _ = inputs.shape
        mixed_qkv = self.in_proj_qkv(inputs)
        z = self.in_proj_z(inputs).reshape(B, W, self.num_v_heads, self.head_v_dim)
        b_g, a_g = self._project_gates(inputs)

        conv_k = self.conv_kernel_size - 1
        if cache[0] is not None and cache[0].shape[0] == B:
            conv_state = cache[0]
        else:
            conv_state = mx.zeros((B, conv_k, self.conv_dim), dtype=inputs.dtype)
        conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
        lidx = getattr(self, "_nuemac_layer_idx", id(self))
        sess.gdn_conv[lidx] = (cache, conv_input, conv_k)

        conv_out = nn.silu(self.conv1d(conv_input))
        q, k, v = [
            t.reshape(B, W, h, d)
            for t, h, d in zip(
                mx.split(conv_out, [self.key_dim, 2 * self.key_dim], -1),
                [self.num_k_heads, self.num_k_heads, self.num_v_heads],
                [self.head_k_dim, self.head_k_dim, self.head_v_dim],
            )
        ]
        q, k = self._normalize_qk(q, k)

        g = mx.exp(-mx.exp(self.A_log.astype(mx.float32)) * nn.softplus(a_g.astype(mx.float32) + self.dt_bias.astype(mx.float32)))
        beta = mx.sigmoid(b_g.astype(mx.float32))
        sess.gdn_tape[lidx] = (cache, k, v, g, beta)

        state = cache[1]
        if state is None or state.shape[0] != B:
            state = mx.zeros((B, self.num_v_heads, self.head_v_dim, self.head_k_dim), dtype=mx.float32)

        prev = sess.deferred_gdn.get(lidx) if sess.deferred_gdn is not None else None
        if prev is not None:
            _, pk, pv, pg, pbeta = prev
            out, committed_state = gdn_verify.gdn_commit_and_verify(
                state, pk, pv, pg, pbeta, sess.deferred_counts, q, k, v, g, beta
            )
            cache[1] = committed_state
        else:
            out = gdn_verify.gdn_verify_scan(q, k, v, g, beta, state)

        out = self.norm(out, z)
        return self.out_proj(out.reshape(B, W, -1))

    gdn_cls.__call__ = gdn_call

    # 2. Layer 1 PLE exact per-lane rollback hook
    ple_cls = ql.Qwen4ExpPLELayer
    orig_ple = ple_cls.__call__

    def ple_call(self, hidden_states, input_ids, cache, mask, target_verify=False):
        sess = _VERIFY_SESSION
        if sess is None or cache is None or input_ids.shape[1] <= 1:
            return orig_ple(self, hidden_states, input_ids, cache, mask, target_verify=target_verify)

        B, W = input_ids.shape
        conv_len = int(self.short_conv_state_len)
        pre_conv = cache[2]
        if pre_conv is None or pre_conv.shape[0] != B:
            pre_conv = mx.zeros((B, conv_len, hidden_states.shape[-1]), dtype=hidden_states.dtype)
        pre_toks = cache[3]
        if pre_toks is None or pre_toks.shape[0] != B:
            pre_toks = mx.zeros((B, 2), dtype=mx.int64)

        out = orig_ple(self, hidden_states, input_ids, cache, mask, target_verify=False)
        post_conv = cache[2]
        new_rows = post_conv[:, conv_len - W:, :]
        full_conv = mx.concatenate([pre_conv, new_rows], axis=1)
        full_toks = mx.concatenate([pre_toks, input_ids.astype(mx.int64)], axis=1)
        sess.ple_state = (cache, full_conv, conv_len, full_toks)
        return out

    ple_cls.__call__ = ple_call

    # 3. MoE reshape + pad-128 hook:
    #    - ALWAYS flatten (B, S, D) -> (R, 1, D) when S > 1 during batched verify so oMLX's
    #      moe_gate_up_fusion never bails out on its `1 < x.shape[1] <= 16` branch (-59 ms at R=128!).
    #    - For 50 <= R < 128, pad dummy rows to 128 routed to expert 0 to trigger MLX's tiled grouped-GEMM!
    orig_switch = SwitchGLU.__call__

    def switch_call(self, x, indices, *args, **kwargs):
        if _VERIFY_SESSION is not None and x.ndim == 3 and x.shape[1] > 1 and not args and not kwargs:
            B, S, D = x.shape
            R = B * S
            top_k = indices.shape[-1]
            xf = x.reshape(R, 1, D)
            if_ = indices.reshape(R, 1, top_k)
            if os.environ.get("NUEMAC_MOE_PAD128", "1") != "0" and 50 <= R < 128:
                pad_n = 128 - R
                xp = mx.concatenate([xf, mx.zeros((pad_n, 1, D), dtype=x.dtype)], axis=0)
                ip = mx.concatenate([if_, mx.zeros((pad_n, 1, top_k), dtype=indices.dtype)], axis=0)
                yp = orig_switch(self, xp, ip)[:R]
            else:
                yp = orig_switch(self, xf, if_)
            return yp.reshape(B, S, top_k, D)
        return orig_switch(self, x, indices, *args, **kwargs)

    SwitchGLU.__call__ = switch_call
    _VERIFY_PATCHED = True


class BatchedVerifySession:
    """Context manager active during a multi-row batched target verify pass [L, W, D]."""

    def __init__(self, deferred_gdn=None, deferred_counts=None):
        self.deferred_gdn = deferred_gdn
        self.deferred_counts = deferred_counts
        self.gdn_conv = {}   # layer_idx -> (cache, conv_input [B, 3+W, D], conv_k)
        self.gdn_tape = {}   # layer_idx -> (cache, k, v, g, beta)
        self.ple_state = None
        self._prev = None

    def __enter__(self):
        global _VERIFY_SESSION
        self._prev = _VERIFY_SESSION
        _VERIFY_SESSION = self
        return self

    def __exit__(self, exc_type, exc, tb):
        global _VERIFY_SESSION
        _VERIFY_SESSION = self._prev

    def commit_conv_and_ple(self, counts):
        """Commit exact per-lane GDN conv windows and Layer 1 PLE windows for `counts` [L] (in 1..W)."""
        B = len(counts)
        for cache, conv_in, ck in self.gdn_conv.values():
            lanes = [conv_in[b: b + 1, int(counts[b]): int(counts[b]) + ck, :] for b in range(B)]
            cache[0] = mx.concatenate(lanes, axis=0)
        if self.ple_state is not None:
            cache, full_conv, clen, full_toks = self.ple_state
            c_lanes = [full_conv[b: b + 1, int(counts[b]): int(counts[b]) + clen, :] for b in range(B)]
            t_lanes = [full_toks[b: b + 1, int(counts[b]): int(counts[b]) + 2] for b in range(B)]
            cache[2] = mx.concatenate(c_lanes, axis=0)
            cache[3] = mx.concatenate(t_lanes, axis=0)


def flush_deferred_gdn(deferred_gdn, deferred_counts):
    """Flush pending per-lane GDN recurrent state commits into cache[1] before any batch membership change."""
    if not deferred_gdn or not deferred_counts:
        return
    from nuekernels import gdn_verify

    outs = []
    for cache, k, v, g, beta in deferred_gdn.values():
        state = cache[1]
        if state is None:
            B = k.shape[0]
            state = mx.zeros((B, v.shape[2], v.shape[3], k.shape[3]), dtype=mx.float32)
        new_s = gdn_verify.gdn_commit_prefix(state, k, v, g, beta, deferred_counts)
        cache[1] = new_s
        outs.append(new_s)
    if outs:
        mx.eval(outs)


# ---- Phase 3: Adaptive Verify Controller & Telemetry ----------------------------------------------------------------
class AdaptiveKController:
    """Cost-model + online calibrated acceptance controller choosing optimal k in 0..7 per step.

    Initialized from Phase 0 M4 Max measurements and refined online with EMA of observed step times
    and binned acceptance rates (separate for greedy vs sampled lanes).
    """

    # Updated DFlash2 v2 step-time priors (ms) on M4 Max with 4-bit draft + pruned draft lm_head
    # (saves ~6-10 ms/step on draft forward + head). Online EMA refines every (L, k) cell live.
    _PRIOR_GRID = {
        1:  {0: 9.5,  1: 12.5, 2: 14.2, 3: 15.8, 4: 17.4, 5: 19.0, 6: 20.4, 7: 21.8},
        4:  {0: 15.0, 1: 22.0, 2: 28.5, 3: 35.0, 4: 41.0, 5: 47.0, 6: 50.5, 7: 54.0},
        8:  {0: 21.0, 1: 36.0, 2: 45.5, 3: 55.0, 4: 69.0, 5: 82.0, 6: 83.5, 7: 85.0},
        16: {0: 33.0, 1: 57.0, 2: 73.0, 3: 88.5, 4: 112.0, 5: 134.0, 6: 134.5, 7: 135.0},
    }

    def __init__(self, fixed_k=None):
        self.fixed_k = fixed_k  # None = adaptive; int 0..7 = forced uniform k
        self.cost_ema = {}      # (L, k) -> ms
        # Calibrated per-step acceptance rate by (is_sampled, prob_bin 0..4)
        self.bin_hits = {}
        self.bin_tot = {}
        # Telemetry per lane count L
        self.stats_by_L = {}    # L -> {steps, k_gt_0, total_rows, total_accepted, total_ms}

    def _prior_ms(self, L, k):
        k = max(0, min(7, int(k)))
        Ls = sorted(self._PRIOR_GRID)
        if L <= Ls[0]:
            return self._PRIOR_GRID[Ls[0]][k]
        if L >= Ls[-1]:
            return self._PRIOR_GRID[Ls[-1]][k]
        lo = max(x for x in Ls if x <= L)
        hi = min(x for x in Ls if x >= L)
        if lo == hi:
            return self._PRIOR_GRID[lo][k]
        frac = (L - lo) / float(hi - lo)
        return self._PRIOR_GRID[lo][k] + frac * (self._PRIOR_GRID[hi][k] - self._PRIOR_GRID[lo][k])

    def step_cost_ms(self, L, k):
        return self.cost_ema.get((L, k), self._prior_ms(L, k))

    def _prob_bin(self, p):
        return min(4, max(0, int(p * 5.0)))

    def calibrated_q(self, raw_p, is_sampled, req=None):
        """Per-request calibrated acceptance probability (avoids earlier prose requests poisoning code!)."""
        b = self._prob_bin(raw_p)
        last_full = bool(getattr(req, "_df_last_full", False)) if req is not None else False
        prior_scale = (0.92 if last_full else 0.86) if is_sampled else (0.97 if last_full else 0.93)
        prior_q = max(0.05, min(0.98, raw_p * prior_scale))
        if req is not None:
            bh = getattr(req, "_df_bin_hits", None)
            bt = getattr(req, "_df_bin_tot", None)
            if bh is not None and bt is not None:
                key = (bool(is_sampled), b)
                tot = bt.get(key, 0.0)
                if tot >= 4.0:
                    # Smooth Bayesian blend with 4-sample prior so new turns adapt immediately
                    return max(0.05, min(0.98, (bh.get(key, 0.0) + 4.0 * prior_q) / (tot + 4.0)))
        return prior_q

    def should_draft(self, L, max_k, reqs, is_sampled_per_lane):
        """Fast pre-draft gate: decide whether to run draft_batch() at all.

        Uses per-request AL EMA + fast probe cadence (every 6 steps at L <= 4, 12 at L > 4)
        so prose->code transitions re-engage DFlash2 immediately.
        """
        if max_k <= 0:
            return False
        if self.fixed_k is not None:
            return int(self.fixed_k) > 0

        probe_every = 6 if L <= 4 else 12
        need_probe = False
        est_als = []
        for r, samp in zip(reqs, is_sampled_per_lane):
            al = getattr(r, "_df_al_ema", None)
            if al is None:
                al = 4.5 if samp else 6.0
                r._df_al_ema = al
                r._df_k0_streak = 0
                r._df_last_full = False
                need_probe = True
            else:
                if getattr(r, "_df_k0_streak", 0) >= probe_every:
                    need_probe = True
            est_als.append(al)
        if need_probe:
            return True

        c0 = max(1e-3, self.step_cost_ms(L, 0))
        base_rate = 1.0 / c0
        mean_al = sum(est_als) / max(1, L)
        for k in (min(3, max_k), min(5, max_k), min(7, max_k)):
            if k <= 0:
                continue
            ck = max(1e-3, self.step_cost_ms(L, k))
            capped_al = min(mean_al, float(k + 1))
            if (capped_al / ck) >= base_rate * 0.92:
                return True
        return False

    def choose_k(self, L, max_k, top1_probs_per_lane, is_sampled_per_lane, reqs=None):
        """Pick uniform k in 0..max_k maximizing expected tokens/ms across all L lanes.

        Does NOT inspect target outputs (purely a function of draft probs + cost model),
        preserving exact sampling distribution.
        """
        if max_k <= 0:
            return 0
        if self.fixed_k is not None:
            return min(int(self.fixed_k), max_k)

        cand_ks = list(range(1, max_k + 1))
        best_k = 0
        best_rate = L / max(1e-3, self.step_cost_ms(L, 0))
        for k in cand_ks:
            exp_toks = 0.0
            for b in range(L):
                ps = top1_probs_per_lane[b]
                samp = is_sampled_per_lane[b]
                req_b = reqs[b] if reqs is not None else None
                e_b = 1.0
                prod = 1.0
                for t in range(k):
                    q_i = self.calibrated_q(ps[t] if t < len(ps) else 0.5, samp, req=req_b)
                    prod *= q_i
                    e_b += prod
                exp_toks += e_b
            rate = exp_toks / max(1e-3, self.step_cost_ms(L, k))
            if rate > best_rate:
                best_rate = rate
                best_k = k
        return best_k

    def record(self, L, k, step_ms, top1_probs_per_lane, is_sampled_per_lane, accepted_per_lane,
               reqs=None, clean_cost=True, probed=False):
        if clean_cost:
            key_c = (L, k)
            prev = self.cost_ema.get(key_c)
            self.cost_ema[key_c] = step_ms if prev is None else (0.85 * prev + 0.15 * step_ms)
        if reqs is not None:
            for b, r in enumerate(reqs):
                samp = bool(is_sampled_per_lane[b])
                ema = getattr(r, "_df_al_ema", 4.5 if samp else 6.0)
                if k > 0:
                    m = int(accepted_per_lane[b])
                    obs_al = float(m + 1)
                    full = (m >= k)
                    r._df_last_full = full
                    if k < PROPOSAL_TOKENS and full:
                        obs_al = min(float(PROPOSAL_TOKENS + 1), obs_al + 1.5)
                    r._df_al_ema = 0.70 * ema + 0.30 * obs_al
                    r._df_k0_streak = 0
                    # Per-request bin calibration (fast 0.90 decay so prose->code switches cleanly)
                    bh = getattr(r, "_df_bin_hits", None)
                    bt = getattr(r, "_df_bin_tot", None)
                    if bh is None:
                        bh, bt = {}, {}
                        r._df_bin_hits, r._df_bin_tot = bh, bt
                    ps = top1_probs_per_lane[b]
                    for j in range(min(k, m + 1)):
                        if j >= len(ps):
                            break
                        bk = (samp, self._prob_bin(ps[j]))
                        bt[bk] = bt.get(bk, 0.0) * 0.90 + 1.0
                        bh[bk] = bh.get(bk, 0.0) * 0.90 + (1.0 if j < m else 0.0)
                elif probed:
                    r._df_last_full = False
                    r._df_al_ema = 0.75 * ema + 0.25 * 2.0
                    r._df_k0_streak = 1
                else:
                    r._df_k0_streak = getattr(r, "_df_k0_streak", 0) + 1
        # Update telemetry
        st = self.stats_by_L.setdefault(L, {"steps": 0, "k_gt_0": 0, "total_rows": 0, "total_accepted": 0, "total_ms": 0.0})
        st["steps"] += 1
        if k > 0:
            st["k_gt_0"] += 1
        st["total_rows"] += L * (k + 1)
        st["total_accepted"] += sum(int(m) + 1 for m in accepted_per_lane)
        st["total_ms"] += step_ms

    def telemetry(self):
        out = {}
        for L, st in sorted(self.stats_by_L.items()):
            steps = max(1, st["steps"])
            out[str(L)] = {
                "steps": st["steps"],
                "k_gt_0_share": round(st["k_gt_0"] / steps, 4),
                "mean_rows_per_lane": round(st["total_rows"] / (steps * L), 2),
                "mean_tokens_per_lane_per_cycle": round(st["total_accepted"] / (steps * L), 3),
                "mean_step_ms": round(st["total_ms"] / steps, 2),
                "effective_tok_s": round(st["total_accepted"] / max(1e-6, st["total_ms"] / 1000.0), 1),
            }
        return out


class DFlash2Runner:
    """End-to-end batched DFlash2 speculative decoding engine for 1-16 concurrent Qwen4 lanes."""

    def __init__(self, model, draft: DFlash2DraftModel, fixed_k=None):
        self.model = model
        self.lm = model.lm
        self.draft = draft
        attach_verify_wrappers(self.lm)
        self.draft_batch_kv = BatchedDraftKV(draft.n_layers, draft.n_kv, draft.head_dim, draft.window)
        self.ctrl = AdaptiveKController(fixed_k=fixed_k)
        # Deferred GDN commit state (flushed in next verify step when batch membership is unchanged,
        # or immediately on membership change / release).
        self._deferred_gdn = None
        self._deferred_counts = None
        self._deferred_rows = None
        self._last_draft_probs = {}  # id(req) -> last top1_probs (used only for pre-draft k cap if desired)

    def flush_pending(self):
        """Flush any deferred GDN commit into cache[1] (must run before DecodeBatch release/merge)."""
        if self._deferred_gdn is not None:
            flush_deferred_gdn(self._deferred_gdn, self._deferred_counts)
            self._deferred_gdn = None
            self._deferred_counts = None
            self._deferred_rows = None

    def release(self, req):
        """Release a finishing/paused request from BatchedDraftKV after flushing GDN state."""
        self.flush_pending()
        self.draft_batch_kv.release(req)
        self._last_draft_probs.pop(id(req), None)

    def reset_after_error(self):
        self._deferred_gdn = None
        self._deferred_counts = None
        self._deferred_rows = None
        self.draft_batch_kv = BatchedDraftKV(self.draft.n_layers, self.draft.n_kv, self.draft.head_dim, self.draft.window)
        self._last_draft_probs.clear()

    def step(self, reqs, decode_batch):
        """Run one batched DFlash2 draft + verify + accept/rollback + context-commit cycle for `reqs` (1..16 lanes).

        Returns list of (req, emitted_tokens, next_pending_token_arr, m_accepted, k_drafted) per lane.
        """
        from nuekernels import sample as nk_sample

        t_cycle0 = _time.perf_counter()
        L = len(reqs)
        # If membership changed since last cycle, flush deferred GDN commits BEFORE DecodeBatch mutates!
        if self._deferred_rows != list(reqs):
            self.flush_pending()

        cache, ordered = decode_batch.cache_for(reqs)
        self.draft_batch_kv.sync_membership(ordered)
        reqs = ordered

        # Compute max safe k across lanes (respecting max_tokens and cache room)
        room = min(
            min(r.max_tokens - len(r.out) - 2, r.max_len - len(r.tokens) - 2)
            for r in reqs
        )
        max_k = min(PROPOSAL_TOKENS, max(0, room))

        # Extract per-lane pending anchor token IDs & sampler settings
        anchors = [int(r.y.item()) for r in reqs]
        samplers = [r.sampler for r in reqs]
        is_sampled = [not getattr(s, "greedy", False) and getattr(s, "temp", 0.0) > 0.0 for s in samplers]
        temps = [getattr(s, "temp", 0.0) if is_s else 0.0 for s, is_s in zip(samplers, is_sampled)]

        if max_k <= 0:
            # Plain 1-row step (at max_tokens boundary); still capture hidden state for draft context
            had_deferred = self._deferred_gdn is not None
            self.flush_pending()
            ys = mx.array([[a] for a in anchors], dtype=mx.int32)
            with CaptureSession(len(self.draft.target_layer_ids)) as cap:
                logits = self.lm(ys, cache=cache).logits[:, -1, :]
                cap_h = cap.concat()
            if all(isinstance(s, nk_sample.Sampler) for s in samplers):
                nxts = nk_sample.sample_step(samplers, logits)
            else:
                nxts = mx.concatenate([s(logits[i: i + 1]) for i, s in enumerate(samplers)], axis=0)
            pos_arr = mx.array(self.draft_batch_kv.pos, dtype=mx.int32)
            ks, vs, _ = self.draft.project_context(cap_h, pos_arr)
            self.draft_batch_kv.append_per_lane(ks, vs, [1] * L)
            mx.eval(nxts, self.draft_batch_kv.k, self.draft_batch_kv.v)
            step_ms = (_time.perf_counter() - t_cycle0) * 1000.0
            self.ctrl.record(L, 0, step_ms, [[] for _ in range(L)], is_sampled, [0] * L,
                             reqs=reqs, clean_cost=not had_deferred, probed=False)
            return [(r, [anchors[i]], nxts[i: i + 1], 0, 0) for i, r in enumerate(reqs)]

        # 1. Pre-draft gate: skip draft_batch() completely on low-AL batches (probing every 12 steps)
        draft_k_max = max_k if self.ctrl.fixed_k is None else min(int(self.ctrl.fixed_k), max_k)
        if draft_k_max <= 0 or not self.ctrl.should_draft(L, draft_k_max, reqs, is_sampled):
            k_step = 0
            dr = None
            pos_arr = mx.array(self.draft_batch_kv.pos, dtype=mx.int32)
        else:
            # Allow active-vocab head pruning only when recent 16 tokens across all lanes stay inside active ranges
            cut, tstart = self.draft.active_cut, self.draft.active_tail_start
            allow_pruned = all(
                all(tok < cut or tok >= tstart for tok in r.tokens[-16:])
                for r in reqs
            )
            ctx_k, ctx_v, ctx_mask, pos_arr = self.draft_batch_kv.active_kv_and_mask(self.draft.block_size)
            dr = self.draft.draft_batch(
                anchors, ctx_k, ctx_v, ctx_mask, pos_arr,
                max_k=draft_k_max, temps=temps, use_selector=True, allow_pruned=allow_pruned,
            )
            k_step = self.ctrl.choose_k(L, draft_k_max, dr["top1_probs"], is_sampled, reqs=reqs)

        if k_step <= 0:
            # Controller chose k=0 (either via fast pre-draft skip or after a probe)
            had_deferred = self._deferred_gdn is not None
            self.flush_pending()
            ys = mx.array([[a] for a in anchors], dtype=mx.int32)
            with CaptureSession(len(self.draft.target_layer_ids)) as cap:
                logits = self.lm(ys, cache=cache).logits[:, -1, :]
                cap_h = cap.concat()
            if all(isinstance(s, nk_sample.Sampler) for s in samplers):
                nxts = nk_sample.sample_step(samplers, logits)
            else:
                nxts = mx.concatenate([s(logits[i: i + 1]) for i, s in enumerate(samplers)], axis=0)
            ks, vs, _ = self.draft.project_context(cap_h, pos_arr)
            self.draft_batch_kv.append_per_lane(ks, vs, [1] * L)
            mx.eval(nxts, self.draft_batch_kv.k, self.draft_batch_kv.v)
            step_ms = (_time.perf_counter() - t_cycle0) * 1000.0
            probed = dr is not None
            self.ctrl.record(L, 0, step_ms, dr["top1_probs"] if probed else [[] for _ in range(L)],
                             is_sampled, [0] * L, reqs=reqs, clean_cost=(not probed and not had_deferred),
                             probed=probed)
            return [(r, [anchors[i]], nxts[i: i + 1], 0, 0) for i, r in enumerate(reqs)]

        # 2. One batched target verify forward over [L, k_step + 1] with in-pass capture + fused GDN + QSA8 + MoE pad-128
        W = k_step + 1
        draft_toks = [dr["tokens"][b][:k_step] for b in range(L)]
        verify_ids = mx.array([[anchors[b]] + draft_toks[b] for b in range(L)], dtype=mx.int32)  # [L, W]

        with CaptureSession(len(self.draft.target_layer_ids)) as cap:
            with BatchedVerifySession(self._deferred_gdn, self._deferred_counts) as vsess:
                v_logits = self.lm(verify_ids, cache=cache).logits  # [L, W, V]
                cap_h = cap.concat()                                # [L, W, 5*2048]

        # 3. Exact greedy or fused-Metal speculative rejection sampling
        all_greedy = not any(is_sampled)
        accepted_m = [0] * L
        next_toks = [None] * L

        if all_greedy:
            preds = mx.argmax(v_logits, axis=-1)  # [L, W]
            mx.eval(preds, cap_h)
            preds_list = preds.tolist()
            for b in range(L):
                m = 0
                d_b = draft_toks[b]
                p_b = preds_list[b]
                while m < k_step and d_b[m] == p_b[m]:
                    m += 1
                accepted_m[b] = m
                next_toks[b] = mx.array([p_b[m]], dtype=mx.int32)
        else:
            # Evaluate exact target filtered probability p(d_j) for all L * k_step drafted positions in one Metal launch
            flat_logits = v_logits[:, :k_step, :].reshape(L * k_step, -1)
            flat_d = mx.array([draft_toks[b][j] for b in range(L) for j in range(k_step)], dtype=mx.int32)
            flat_t = [temps[b] for b in range(L) for _ in range(k_step)]
            flat_p = [getattr(samplers[b], "top_p", 1.0) for b in range(L) for _ in range(k_step)]
            flat_m = [getattr(samplers[b], "min_p", 0.0) for b in range(L) for _ in range(k_step)]
            flat_k = [getattr(samplers[b], "top_k", 0) for b in range(L) for _ in range(k_step)]

            p_tok, mxv, thr, z_arr, amax = nk_sample.eval_filtered_prob(
                flat_logits, flat_d, flat_t, flat_p, flat_m, flat_k
            )
            u_acc = mx.random.uniform(shape=(L, k_step), dtype=mx.float32)
            mx.eval(p_tok, mxv, thr, z_arr, amax, u_acc, cap_h)

            p_list = p_tok.tolist()
            amax_list = amax.tolist()
            u_list = u_acc.tolist()
            chosen_q = dr["chosen_q"]

            rej_lanes = []     # (lane b, flat_row_idx, pos j)
            bonus_lanes = []   # lanes that accepted all k_step drafts (need bonus token from row k_step)

            for b in range(L):
                if not is_sampled[b]:
                    # Greedy lane inside a mixed batch
                    m = 0
                    while m < k_step and draft_toks[b][m] == amax_list[b * k_step + m]:
                        m += 1
                    accepted_m[b] = m
                    if m < k_step:
                        next_toks[b] = mx.array([amax_list[b * k_step + m]], dtype=mx.int32)
                    else:
                        bonus_lanes.append(b)
                else:
                    m = 0
                    while m < k_step:
                        row_i = b * k_step + m
                        p_val = p_list[row_i]
                        q_val = max(chosen_q[b][m], 1e-30)
                        if u_list[b][m] < min(1.0, p_val / q_val):
                            m += 1
                        else:
                            break
                    accepted_m[b] = m
                    if m < k_step:
                        rej_lanes.append((b, b * k_step + m, m))
                    else:
                        bonus_lanes.append(b)

            # One fused Metal launch for all rejected sampled lanes (exact residual normalize(max(0, p - q)))
            if rej_lanes:
                r_rows = mx.array([x[1] for x in rej_lanes], dtype=mx.int32)
                r_logits = mx.take(flat_logits, r_rows, axis=0)
                r_mxv = mx.take(mxv, r_rows, axis=0)
                r_thr = mx.take(thr, r_rows, axis=0)
                r_z = mx.take(z_arr, r_rows, axis=0)
                r_amax = mx.take(amax, r_rows, axis=0)
                r_temps = [temps[x[0]] for x in rej_lanes]
                r_qids = mx.stack([dr["cands"][x[0], x[2], :] for x in rej_lanes], axis=0)
                r_qprobs = mx.stack([dr["q_probs"][x[0], x[2], :] for x in rej_lanes], axis=0)
                r_u = mx.random.uniform(shape=(len(rej_lanes),), dtype=mx.float32)
                res_toks = nk_sample.sample_residual_sparse_q(
                    r_logits, r_mxv, r_thr, r_z, r_temps, r_u, r_qids, r_qprobs, r_amax
                )
                mx.eval(res_toks)
                for idx_r, (b, _, _) in enumerate(rej_lanes):
                    next_toks[b] = res_toks[idx_r: idx_r + 1]

            # One launch for all bonus lanes (accepted all k_step drafts -> sample row k_step)
            if bonus_lanes:
                b_logits = mx.stack([v_logits[b, k_step, :] for b in bonus_lanes], axis=0)
                b_samplers = [samplers[b] for b in bonus_lanes]
                if all(isinstance(s, nk_sample.Sampler) for s in b_samplers):
                    b_toks = nk_sample.sample_step(b_samplers, b_logits)
                else:
                    b_toks = mx.concatenate([s(b_logits[i: i + 1]) for i, s in enumerate(b_samplers)], axis=0)
                mx.eval(b_toks)
                for idx_b, b in enumerate(bonus_lanes):
                    next_toks[b] = b_toks[idx_b: idx_b + 1]

        # 4. Per-lane rollback: QSA (O(1) ragged trim), GDN conv + PLE, deferred GDN recurrent commit, DraftKV commit
        counts = [m + 1 for m in accepted_m]        # total committed tokens per lane (anchor + m accepted)
        drops = [W - c for c in counts]             # rejected tokens per lane (0..k_step)

        for lc in cache:
            if hasattr(lc, "trim_per_row"):
                lc.trim_per_row(drops)

        vsess.commit_conv_and_ple(counts)
        # Keep GDN recurrent commit deferred until next verify cycle (saves ~10 ms/step!)
        self._deferred_gdn = vsess.gdn_tape
        self._deferred_counts = counts
        self._deferred_rows = list(reqs)

        # Commit accepted target hidden states to BatchedDraftKV asynchronously (overlaps next step setup!)
        max_c = max(counts)
        ks, vs, _ = self.draft.project_context(cap_h[:, :max_c, :], pos_arr)
        self.draft_batch_kv.append_per_lane(ks, vs, counts)
        mx.async_eval(self.draft_batch_kv.k, self.draft_batch_kv.v)

        step_ms = (_time.perf_counter() - t_cycle0) * 1000.0
        self.ctrl.record(L, k_step, step_ms, dr["top1_probs"], is_sampled, accepted_m,
                         reqs=reqs, clean_cost=True, probed=True)

        # Update per-request draft stats
        results = []
        for b, r in enumerate(reqs):
            m = accepted_m[b]
            if r.drafter is None:
                r.drafter = _DFlashStats()
            r.drafter.stats[0] += 1
            r.drafter.stats[1] += k_step
            r.drafter.stats[2] += m
            r.drafter.lane_sum += L
            emitted = [anchors[b]] + draft_toks[b][:m]
            results.append((r, emitted, next_toks[b], m, k_step))
        return results


class _DFlashStats:
    """Per-request telemetry container matching Engine._stats() expectations."""

    def __init__(self):
        self.stats = [0, 0, 0]       # cycles, drafted, accepted
        self.secs = [0.0, 0.0, 0.0, 0]
        self.lane_sum = 0
        self.is_dflash2 = True
