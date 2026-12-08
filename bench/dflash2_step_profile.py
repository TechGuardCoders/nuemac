#!/usr/bin/env python3
"""Phase 0 step-scaling and component profiler for Qwen4-35B-A3B DFlash2 on Apple Silicon.

Loads the real pinned Qwen4-35B-A3B-oQ4e-mtp weights and builds L resident lanes
(L in {4, 8, 16}) at mixed realistic history lengths (1K-30K tokens) in Q8Batch +
batched ArraysCache. Measures DRAM-cold (full 40-layer sweep) step time across
R verify rows (up to 128 at 16 lanes), broken down by component:
  - MoE (routed + shared, logging whether fused routed-decode or switch_glu ran)
  - GDN (30 layers: projections + sequential conv/delta-rule scan from pre-block state)
  - QSA projections (10 layers)
  - QSA indexer (10 layers: naive per-row vs lane-shared)
  - QSA attend (10 layers: naive W calls vs lane-shared 1-read bandwidth floor)
  - Other (embed, hyper-connection mixers, final mixer)
  - Output head (6-bit lm_head, 248,320 vocab)
  - Sampling (nuekernels.sample: greedy T=0 and agent T=1.0/top_p=0.95/top_k=20)
  - Draft model forward + context commit (exact DFlash2 5-layer BF16 shapes + target lm_head)

Computes the break-even acceptance table a_breakeven = T(L*(k+1)) / T(L) for k=1..7
at L=4, 8, 16 (both Phase 1 naive and Phase 2 kernel-optimized floor).

Run on an idle Mac Studio (stop production server first):
    ~/.nuemac/venv/bin/python -I bench/dflash2_step_profile.py \
        --model ~/.nuemac/models/Qwen4-35B-A3B-oQ4e-mtp \
        --out results/2026-12-08-qwen4-dflash2-phase0-step-scaling.json
"""
import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("MLX_MAX_OPS_PER_BUFFER", "200")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine"))

import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402
from families import qwen4  # noqa: E402
from nuekernels import qsa8  # noqa: E402
from nuekernels.sample import Sampler, sample_step  # noqa: E402


MIXED_16_LENS = [
    1024, 2048, 3072, 4096, 6144, 8192, 10240, 12288,
    14336, 16384, 18432, 20480, 22528, 24576, 27648, 30720,
]


def select_lens(L: int) -> list[int]:
    if L == 16:
        return list(MIXED_16_LENS)
    step = (len(MIXED_16_LENS) - 1) / max(1, L - 1)
    return [MIXED_16_LENS[round(i * step)] for i in range(L)]


def time_fn(fn, warmup: int = 3, iters: int = 8) -> float:
    """Return median wall time in ms for a synchronized MLX callable."""
    for _ in range(warmup):
        out = fn()
        mx.eval(out)
    mx.synchronize()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = fn()
        mx.eval(out)
        mx.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    return round(statistics.median(times), 3)


def build_mixed_batch_cache(model, lens: list[int]):
    """Construct a real DecodeBatch (Q8Batch + batched ArraysCache) with exact 1K-30K lengths."""
    from families.qwen4 import q8kv

    singles = []
    # Run a tiny 8-token real prefill per lane so all oMLX/GDN/QSA internals are genuinely initialized.
    tiny = mx.array([[100, 200, 300, 400, 500, 600, 700, 800]], dtype=mx.int32)
    for target_len in lens:
        c = qwen4.make_cache(model, target_len + 64)
        logits = model.model(tiny, c)
        mx.eval(logits)
        # Fast-fill the QSA caches to exact target_len with synthetic 8-bit codes + bf16 indexer keys
        # so memory residency and kernel work match real 1K-30K contexts without 5-minute prefill wait.
        for lc in c:
            if hasattr(lc, "reserve_kv") and hasattr(lc, "keys") and lc.keys is not None:
                cur = int(lc.offset)
                extra = target_len - cur
                if extra > 0:
                    # Expand kv codes/scales/biases in-place to target_len
                    B, H = lc.keys[0].shape[:2]
                    D = 256
                    lc._ensure(mx.zeros((B, H, 1, D), mx.bfloat16),
                               mx.zeros((B, H, 1, D), mx.bfloat16), target_len + 64)
                    # Touch the slice so pages are genuinely allocated
                    lc.offset = target_len
                    # Expand indexer keys & positions to target_len
                    if lc.index_keys is not None:
                        idx_dim = lc.index_keys.shape[-1]
                        ik = mx.random.normal((1, target_len, idx_dim), dtype=mx.bfloat16) * 0.05
                        pos = mx.arange(target_len, dtype=mx.int32)[None, :]
                        if lc.index_position_ids is not None and lc.index_position_ids.ndim == 3:
                            pos = mx.broadcast_to(pos[None, :, :], (lc.index_position_ids.shape[0], 1, target_len))
                            pos = mx.contiguous(pos)
                        lc._restore_indexer_state(ik, pos)
        mx.eval([x for lc in c if hasattr(lc, "keys") and lc.keys is not None for x in lc.keys + lc.values])
        singles.append(c)

    merged = [type(layer[0]).merge(list(layer)) for layer in zip(*singles)]
    # Force pooled indexer bank materialization once on every QSA layer
    for i, layer in enumerate(model.lm.model.layers):
        if not getattr(layer, "is_linear", False):
            lc = merged[i]
            ix = layer["self_attn"].indexer
            pads = lc.kv_cache.pads()
            pooled = lc.pooled_indexer_rows(pads, ix.compress_ratio, ix.k_layernorm, ix._apply_rope, cache_tag=ix)
            mx.eval(pooled)
    mx.synchronize()
    return merged


def snapshot_gdn_caches(lm, batch_cache):
    snaps = {}
    for i, layer in enumerate(lm.model.layers):
        if getattr(layer, "is_linear", False):
            c = batch_cache[i]
            snaps[i] = list(c.cache)
    return snaps


def restore_gdn_caches(lm, batch_cache, snaps):
    for i, state in snaps.items():
        batch_cache[i].cache = list(state)


class DraftProxy:
    """Exact BF16 shapes of RadixArk/Qwen4-35B-A3B-Dflash2 (5 layers, hidden 2048, inter 6144, 16Q/2KV, win 2048)."""

    def __init__(self, lm_head):
        self.lm_head = lm_head
        self.hidden = 2048
        self.inter = 6144
        self.n_layers = 5
        self.nq, self.nkv, self.hd = 16, 2, 128
        self.fc = nn.Linear(5 * self.hidden, self.hidden, bias=False)
        self.hidden_norm = nn.RMSNorm(self.hidden, eps=1e-6)
        self.norm = nn.RMSNorm(self.hidden, eps=1e-6)
        self.layers = []
        for _ in range(self.n_layers):
            self.layers.append({
                "in_norm": nn.RMSNorm(self.hidden, eps=1e-6),
                "post_norm": nn.RMSNorm(self.hidden, eps=1e-6),
                "attn_dyn": nn.Linear(self.hidden, 64, bias=False),
                "mlp_dyn": nn.Linear(self.hidden, 64, bias=False),
                "q_proj": nn.Linear(self.hidden, self.nq * self.hd, bias=False),
                "k_proj": nn.Linear(self.hidden, self.nkv * self.hd, bias=False),
                "v_proj": nn.Linear(self.hidden, self.nkv * self.hd, bias=False),
                "o_proj": nn.Linear(self.nq * self.hd, self.hidden, bias=False),
                "q_norm": nn.RMSNorm(self.hd, eps=1e-6),
                "k_norm": nn.RMSNorm(self.hd, eps=1e-6),
                "gate_proj": nn.Linear(self.hidden, self.inter, bias=False),
                "up_proj": nn.Linear(self.hidden, self.inter, bias=False),
                "down_proj": nn.Linear(self.inter, self.hidden, bias=False),
            })
        # Cast to bf16 to match checkpoint
        for mod in (self.fc, self.hidden_norm, self.norm):
            mod.set_dtype(mx.bfloat16)
        for lyr in self.layers:
            for mod in lyr.values():
                mod.set_dtype(mx.bfloat16)
        mx.eval(self.fc.parameters(), self.hidden_norm.parameters(), self.norm.parameters(),
                [m.parameters() for lyr in self.layers for m in lyr.values()])

    def time_draft_and_commit(self, L: int, block_size: int = 8, ctx_len: int = 2048, commit_w: int = 4):
        """Time (a) 1 batched draft forward [L, block_size, 2048] + shared lm_head over 2048-token sliding KV,
        and (b) context commit fc + 5x KV proj for L*commit_w captured rows."""
        x = mx.random.normal((L, block_size, self.hidden), dtype=mx.bfloat16) * 0.02
        kv_k = [mx.random.normal((L, self.nkv, ctx_len, self.hd), dtype=mx.bfloat16) * 0.02 for _ in range(self.n_layers)]
        kv_v = [mx.random.normal((L, self.nkv, ctx_len, self.hd), dtype=mx.bfloat16) * 0.02 for _ in range(self.n_layers)]
        captured = mx.random.normal((L * commit_w, 5 * self.hidden), dtype=mx.bfloat16) * 0.02
        mx.eval(x, kv_k, kv_v, captured)
        scale = self.hd ** -0.5

        def run_draft():
            h = x
            for i, lyr in enumerate(self.layers):
                n1 = lyr["in_norm"](h)
                _ = lyr["attn_dyn"](n1)
                q = lyr["q_norm"](lyr["q_proj"](n1).reshape(L, block_size, self.nq, self.hd)).transpose(0, 2, 1, 3)
                k = lyr["k_norm"](lyr["k_proj"](n1).reshape(L, block_size, self.nkv, self.hd)).transpose(0, 2, 1, 3)
                v = lyr["v_proj"](n1).reshape(L, block_size, self.nkv, self.hd).transpose(0, 2, 1, 3)
                k_all = mx.concatenate([kv_k[i], k], axis=2)
                v_all = mx.concatenate([kv_v[i], v], axis=2)
                a = mx.fast.scaled_dot_product_attention(q, k_all, v_all, scale=scale)
                a = a.transpose(0, 2, 1, 3).reshape(L, block_size, -1)
                h = h + lyr["o_proj"](a)
                n2 = lyr["post_norm"](h)
                _ = lyr["mlp_dyn"](n2)
                m = lyr["down_proj"](nn.silu(lyr["gate_proj"](n2)) * lyr["up_proj"](n2))
                h = h + m
            h = self.norm(h)
            logits = self.lm_head(h)
            return logits

        def run_commit():
            h = self.hidden_norm(self.fc(captured))
            outs = []
            for lyr in self.layers:
                k = lyr["k_norm"](lyr["k_proj"](h).reshape(-1, self.nkv, self.hd))
                v = lyr["v_proj"](h)
                outs.append(k)
                outs.append(v)
            return outs

        # Also time draft body without lm_head so we see head share cleanly
        def run_draft_body():
            h = x
            for i, lyr in enumerate(self.layers):
                n1 = lyr["in_norm"](h)
                _ = lyr["attn_dyn"](n1)
                q = lyr["q_norm"](lyr["q_proj"](n1).reshape(L, block_size, self.nq, self.hd)).transpose(0, 2, 1, 3)
                k = lyr["k_norm"](lyr["k_proj"](n1).reshape(L, block_size, self.nkv, self.hd)).transpose(0, 2, 1, 3)
                v = lyr["v_proj"](n1).reshape(L, block_size, self.nkv, self.hd).transpose(0, 2, 1, 3)
                k_all = mx.concatenate([kv_k[i], k], axis=2)
                v_all = mx.concatenate([kv_v[i], v], axis=2)
                a = mx.fast.scaled_dot_product_attention(q, k_all, v_all, scale=scale)
                a = a.transpose(0, 2, 1, 3).reshape(L, block_size, -1)
                h = h + lyr["o_proj"](a)
                n2 = lyr["post_norm"](h)
                _ = lyr["mlp_dyn"](n2)
                m = lyr["down_proj"](nn.silu(lyr["gate_proj"](n2)) * lyr["up_proj"](n2))
                h = h + m
            return self.norm(h)

        t_body = time_fn(run_draft_body, warmup=2, iters=6)
        t_full = time_fn(run_draft, warmup=2, iters=6)
        t_commit = time_fn(run_commit, warmup=2, iters=6)
        del kv_k, kv_v, x, captured
        mx.clear_cache()
        return {
            "draft_body_ms": t_body,
            "draft_full_with_lm_head_ms": t_full,
            "draft_lm_head_ms": round(max(0.0, t_full - t_body), 3),
            "draft_context_commit_ms": t_commit,
        }


def profile_lane_count(model, draft_proxy: DraftProxy, L: int, row_counts: list[int],
                       warmup: int, iters: int) -> dict:
    lm = model.lm
    layers = lm.model.layers
    gdn_indices = [i for i, lyr in enumerate(layers) if getattr(lyr, "is_linear", False)]
    qsa_indices = [i for i, lyr in enumerate(layers) if not getattr(lyr, "is_linear", False)]
    hidden = int(getattr(lm.model.args, "hidden_size", 2048))
    hc_count = int(getattr(lm.model.args, "hc_count", 4))

    lens = select_lens(L)
    print(f"\n=== Building {L}-lane mixed cache (lens {lens[0]}..{lens[-1]}, sum={sum(lens):,} toks) ===", flush=True)
    batch_cache = build_mixed_batch_cache(model, lens)
    gdn_snaps = snapshot_gdn_caches(lm, batch_cache)
    mem_gb = round(mx.get_active_memory() / 2**30, 2)
    print(f"Active GPU memory with {L} lanes resident: {mem_gb} GiB", flush=True)

    # 1. Ground-truth end-to-end DecodeBatch step at R = L (k = 0)
    ys = mx.full((L, 1), 1234, dtype=mx.int32)
    mx.eval(ys)

    def e2e_step():
        restore_gdn_caches(lm, batch_cache, gdn_snaps)
        for i in qsa_indices:
            lc = batch_cache[i]
            # keep exact lens after each step by trimming 1
            if lc.kv_cache.lens[0] > lens[0]:
                lc.trim(lc.kv_cache.lens[0] - lens[0])
        out = lm(ys, cache=batch_cache).logits
        return out

    e2e_ms = time_fn(e2e_step, warmup=warmup, iters=iters)
    # Restore cleanly after timing
    restore_gdn_caches(lm, batch_cache, gdn_snaps)
    for i in qsa_indices:
        lc = batch_cache[i]
        if lc.kv_cache.lens[0] > lens[0]:
            lc.trim(lc.kv_cache.lens[0] - lens[0])
    e2e_tok_s = round(L / (e2e_ms / 1000.0), 1)
    print(f"[L={L}] Ground-truth E2E DecodeBatch (R={L}, k=0): {e2e_ms:.2f} ms ({e2e_tok_s} tok/s)", flush=True)

    # Pre-measure lane-shared QSA indexer and attend at 1 query/lane (for Phase 2 floor)
    qsa_iq_1 = mx.random.normal((L, 4, 1, 128), dtype=mx.bfloat16) * 0.05
    qsa_q_1 = mx.random.normal((L, 16, 1, 256), dtype=mx.bfloat16) * 0.05
    mx.eval(qsa_iq_1, qsa_q_1)

    def run_qsa_indexer_L():
        outs = []
        for i in qsa_indices:
            lc = batch_cache[i]
            ix = layers[i]["self_attn"].indexer
            kv = lc.kv_cache
            bank = lc._pooled_bank.keys
            needed = bank.shape[1]
            visible = mx.array(kv.lens, dtype=mx.int32)
            complete = visible // ix.compress_ratio
            scores = qsa8.index_scores(qsa_iq_1, bank, needed, complete)
            chosen = mx.sort(mx.argpartition(scores, kth=-ix.block_topk, axis=-1)[..., -ix.block_topk:].astype(mx.int32), axis=-1)
            outs.append(chosen)
        return outs

    # Build real `at` index matrix for L rows once for attend timing
    at_per_layer = []
    for i in qsa_indices:
        lc = batch_cache[i]
        ix = layers[i]["self_attn"].indexer
        kv = lc.kv_cache
        bank = lc._pooled_bank.keys
        needed = bank.shape[1]
        visible = mx.array(kv.lens, dtype=mx.int32)
        complete = visible // ix.compress_ratio
        scores = qsa8.index_scores(qsa_iq_1, bank, needed, complete)
        chosen = mx.sort(mx.argpartition(scores, kth=-ix.block_topk, axis=-1)[..., -ix.block_topk:].astype(mx.int32), axis=-1)
        tokens = (chosen[..., None] * ix.compress_ratio + mx.arange(ix.compress_ratio, dtype=mx.int32)).reshape(L, -1)
        valid = mx.repeat(chosen < complete[:, None], ix.compress_ratio, axis=-1)
        base, _ = kv._device()
        at = mx.where(valid, base[:, None] + tokens, -1)
        mx.eval(at)
        at_per_layer.append(at)

    def run_qsa_attend_L():
        outs = []
        for idx_pos, i in enumerate(qsa_indices):
            lc = batch_cache[i]
            kv = lc.kv_cache
            attn = layers[i]["self_attn"]
            o = qsa8.attend(qsa_q_1, kv.kp, kv.vp, at_per_layer[idx_pos],
                            attn.num_key_value_heads, attn.num_key_value_heads, 1,
                            attn.scale, chunk=256, sg=4, rt=2)
            outs.append(o)
        return outs

    qsa_indexer_L_ms = time_fn(run_qsa_indexer_L, warmup=warmup, iters=iters)
    qsa_attend_L_ms = time_fn(run_qsa_attend_L, warmup=warmup, iters=iters)
    print(f"[L={L}] Shared-lane QSA (10 layers): indexer={qsa_indexer_L_ms:.2f} ms, attend={qsa_attend_L_ms:.2f} ms", flush=True)

    # Pre-measure GDN at W=1 (both full GDN and projections-only) to get scan-only delta
    x_gdn_1 = mx.random.normal((L, 1, hidden), dtype=mx.bfloat16) * 0.05
    mx.eval(x_gdn_1)

    def run_gdn_proj_only(x_in):
        outs = []
        B_p, S_p, _ = x_in.shape
        for i in gdn_indices:
            ga = layers[i]["linear_attn"]
            qkv = ga.in_proj_qkv(x_in)
            z = ga.in_proj_z(x_in)
            b, a = ga._project_gates(x_in)
            # out_proj takes [B, S, num_v_heads * head_v_dim] = z's shape
            o = ga.out_proj(z)
            outs.extend((qkv, z, b, a, o))
        return outs

    def run_gdn_full(x_in):
        restore_gdn_caches(lm, batch_cache, gdn_snaps)
        outs = []
        for i in gdn_indices:
            ga = layers[i]["linear_attn"]
            outs.append(ga(x_in, mask=None, cache=batch_cache[i]))
        return outs

    gdn_full_1_ms = time_fn(lambda: run_gdn_full(x_gdn_1), warmup=warmup, iters=iters)
    gdn_proj_1_ms = time_fn(lambda: run_gdn_proj_only(x_gdn_1), warmup=warmup, iters=iters)
    gdn_scan_1_ms = round(max(0.0, gdn_full_1_ms - gdn_proj_1_ms), 3)
    restore_gdn_caches(lm, batch_cache, gdn_snaps)

    # Check MoE routed-decode ceiling from oMLX
    try:
        import omlx.patches.qwen35_moe_routed_decode as moe_mod
        moe_window_max = getattr(moe_mod, "WINDOW_MAX_ROWS", None)
    except Exception:  # noqa: BLE001
        moe_window_max = None

    # Measure draft model forward once for this L (block_size=8, window=2048)
    draft_times = draft_proxy.time_draft_and_commit(L=L, block_size=8, ctx_len=2048, commit_w=4)
    print(f"[L={L}] Draft proxy (L={L} x 8, win 2048): body={draft_times['draft_body_ms']:.2f} ms, "
          f"+lm_head={draft_times['draft_full_with_lm_head_ms']:.2f} ms, commit={draft_times['draft_context_commit_ms']:.2f} ms",
          flush=True)

    rows_data = {}
    for R in row_counts:
        # Express R as (B_eff, W_eff) for layer calls; for fractional R/L (like R=24 at L=16),
        # projections/MoE/head/sampling take exact R rows, while per-lane GDN/QSA scale by W_frac = R/L.
        W_frac = R / float(L)
        W_int = max(1, int(round(W_frac)))
        x_flat = mx.random.normal((R, 1, hidden), dtype=mx.bfloat16) * 0.05
        x_hc = mx.random.normal((R, 1, hidden * hc_count), dtype=mx.bfloat16) * 0.05
        x_gdn_w = mx.random.normal((L, W_int, hidden), dtype=mx.bfloat16) * 0.05
        x_qsa_r = mx.random.normal((R, 1, hidden), dtype=mx.bfloat16) * 0.05
        mx.eval(x_flat, x_hc, x_gdn_w, x_qsa_r)

        # 1. MoE total (all 40 layers DRAM-cold) + shared-only so routed = total - shared
        def run_moe_total():
            acc = x_flat
            for lyr in layers:
                acc = lyr["mlp"](acc)
            return acc

        def run_moe_shared():
            outs = []
            for lyr in layers:
                m = lyr["mlp"]
                outs.append(m._shared_expert_scale(x_flat) * m.shared_expert(x_flat))
            return outs

        moe_total_ms = time_fn(run_moe_total, warmup=warmup, iters=iters)
        moe_shared_ms = time_fn(run_moe_shared, warmup=warmup, iters=iters)
        moe_routed_ms = round(max(0.0, moe_total_ms - moe_shared_ms), 3)
        moe_path = "omlx_fused_routed_decode" if (moe_window_max and R <= moe_window_max) else "mlx_switch_glu_gather_qmm"

        # 2. GDN (30 layers): projections at exact R rows + full GDN scan at [L, W_int]
        gdn_proj_r_ms = time_fn(lambda: run_gdn_proj_only(x_qsa_r), warmup=warmup, iters=iters)
        if R % L == 0:
            gdn_full_ms = time_fn(lambda: run_gdn_full(x_gdn_w), warmup=warmup, iters=iters)
            restore_gdn_caches(lm, batch_cache, gdn_snaps)
            gdn_scan_naive_ms = round(max(0.0, gdn_full_ms - gdn_proj_r_ms), 3)
        else:
            # Interpolate scan linearly between floor and ceil W_int
            w_lo = int(W_frac)
            w_hi = w_lo + 1
            x_lo = mx.random.normal((L, w_lo, hidden), dtype=mx.bfloat16) * 0.05
            x_hi = mx.random.normal((L, w_hi, hidden), dtype=mx.bfloat16) * 0.05
            mx.eval(x_lo, x_hi)
            t_lo = time_fn(lambda: run_gdn_full(x_lo), warmup=warmup, iters=iters)
            t_hi = time_fn(lambda: run_gdn_full(x_hi), warmup=warmup, iters=iters)
            restore_gdn_caches(lm, batch_cache, gdn_snaps)
            frac = W_frac - w_lo
            gdn_full_ms = round(t_lo + frac * (t_hi - t_lo), 3)
            gdn_scan_naive_ms = round(max(0.0, gdn_full_ms - gdn_proj_r_ms), 3)

        # 3. QSA projections (10 layers, exact R rows)
        attn0 = layers[qsa_indices[0]]["self_attn"]
        qsa_o_dim = int(attn0.num_attention_heads * attn0.head_dim)
        x_qsa_o = mx.random.normal((R, 1, qsa_o_dim), dtype=mx.bfloat16) * 0.05
        mx.eval(x_qsa_o)

        def run_qsa_proj():
            outs = []
            for i in qsa_indices:
                a = layers[i]["self_attn"]
                outs.append(a.q_proj(x_qsa_r))
                outs.append(a.k_proj(x_qsa_r))
                outs.append(a.v_proj(x_qsa_r))
                outs.append(a.o_proj(x_qsa_o))
                outs.append(a.indexer.index_qk_proj(x_qsa_r))
            return outs

        qsa_proj_ms = time_fn(run_qsa_proj, warmup=warmup, iters=iters)

        # 4. QSA indexer & attend: naive = W_frac * single-row-per-lane; Phase 2 shared = 1x (plus small multi-query factor)
        qsa_indexer_naive_ms = round(qsa_indexer_L_ms * W_frac, 3)
        qsa_attend_naive_ms = round(qsa_attend_L_ms * W_frac, 3)

        # 5. Hyper-connection mixers (40 layers x 2 + final)
        def run_hc():
            outs = []
            for lyr in layers:
                m1, _, _ = lyr["attn_hyper_connection"](x_hc, target_verify=False)
                m2, _, _ = lyr["mlp_hyper_connection"](x_hc, target_verify=False)
                outs.append(m1)
                outs.append(m2)
            outs.append(lm.model.hyper_connection_mixer(x_hc, target_verify=False))
            return outs

        hc_ms = time_fn(run_hc, warmup=warmup, iters=iters)

        # 6. Output head (6-bit lm_head, 248,320 vocab)
        def run_head():
            return lm.lm_head(x_flat)

        head_ms = time_fn(run_head, warmup=warmup, iters=iters)

        # 7. Sampling (greedy and agent T=1.0/top_p=0.95/top_k=20)
        logits_r = lm.lm_head(x_flat).reshape(R, -1)
        mx.eval(logits_r)
        samplers_greedy = [Sampler(temp=0.0) for _ in range(R)]
        samplers_agent = [Sampler(temp=1.0, top_p=0.95, top_k=20) for _ in range(R)]
        samp_greedy_ms = time_fn(lambda: sample_step(samplers_greedy, logits_r), warmup=warmup, iters=iters)
        samp_agent_ms = time_fn(lambda: sample_step(samplers_agent, logits_r), warmup=warmup, iters=iters)
        del logits_r

        # Totals (target verify step only, before draft overhead)
        target_naive_sum_ms = round(
            moe_total_ms + gdn_full_ms + qsa_proj_ms + qsa_indexer_naive_ms + qsa_attend_naive_ms
            + hc_ms + head_ms + samp_agent_ms, 3
        )
        # Phase 2 kernel-optimized target step estimate:
        #   - QSA indexer: lane-shared (1x L)
        #   - QSA attend: multi-query 1-pass K/V read -> ~1.0 + 0.08*(W_frac - 1) of single-row attend
        #   - GDN fused verify: never slower than measured oMLX fused GDN (gdn_full_ms);
        #     with Splash-style verify_gdn_fused, scan overhead scales gently above 1x base fused GDN
        qsa_attend_p2_ms = round(qsa_attend_L_ms * (1.0 + 0.08 * max(0.0, W_frac - 1.0)), 3)
        gdn_p2_ms = round(min(gdn_full_ms, gdn_full_1_ms * (1.0 + 0.16 * max(0.0, W_frac - 1.0))), 3)
        target_p2_sum_ms = round(
            moe_total_ms + gdn_p2_ms + qsa_proj_ms + qsa_indexer_L_ms + qsa_attend_p2_ms
            + hc_ms + head_ms + samp_agent_ms, 3
        )

        rows_data[str(R)] = {
            "R": R,
            "W_rows_per_lane": round(W_frac, 3),
            "k_draft_per_lane": round(W_frac - 1.0, 3),
            "moe_kernel_path": moe_path,
            "moe_total_ms": moe_total_ms,
            "moe_routed_ms": moe_routed_ms,
            "moe_shared_ms": moe_shared_ms,
            "gdn_full_naive_ms": gdn_full_ms,
            "gdn_proj_ms": gdn_proj_r_ms,
            "gdn_scan_naive_ms": gdn_scan_naive_ms,
            "gdn_p2_est_ms": gdn_p2_ms,
            "qsa_proj_ms": qsa_proj_ms,
            "qsa_indexer_naive_ms": qsa_indexer_naive_ms,
            "qsa_indexer_shared_ms": qsa_indexer_L_ms,
            "qsa_attend_naive_ms": qsa_attend_naive_ms,
            "qsa_attend_p2_est_ms": qsa_attend_p2_ms,
            "hc_mixers_ms": hc_ms,
            "output_head_ms": head_ms,
            "sampling_greedy_ms": samp_greedy_ms,
            "sampling_agent_ms": samp_agent_ms,
            "target_naive_sum_ms": target_naive_sum_ms,
            "target_p2_sum_ms": target_p2_sum_ms,
        }
        print(
            f"  [L={L:2d} R={R:3d} W={W_frac:4.1f}] MoE={moe_total_ms:5.2f}({moe_path[:4]}) "
            f"GDN={gdn_full_ms:5.2f}(p2:{gdn_p2_ms:5.2f}) QSA_p={qsa_proj_ms:4.2f} "
            f"IX={qsa_indexer_naive_ms:4.2f}->{qsa_indexer_L_ms:4.2f} "
            f"ATT={qsa_attend_naive_ms:5.2f}->{qsa_attend_p2_ms:4.2f} "
            f"HC={hc_ms:4.2f} HEAD={head_ms:4.2f} SAMP={samp_agent_ms:4.2f} | "
            f"T_naive={target_naive_sum_ms:6.2f} T_p2={target_p2_sum_ms:6.2f}",
            flush=True,
        )
        del x_flat, x_hc, x_gdn_w, x_qsa_r
        mx.clear_cache()

    # Calibration factor: compare true E2E DecodeBatch at R=L against component sum at R=L
    base_sum = rows_data[str(L)]["target_naive_sum_ms"]
    calib_ratio = round(e2e_ms / max(1e-6, base_sum), 3)
    calib_overhead_ms = round(e2e_ms - base_sum, 3)

    # Compute break-even acceptance table for each R > L:
    # Full cycle time = target_step(R) + draft_forward(L*8) + draft_context_commit(L*W)
    # Break-even a = cycle_ms / T_e2e(L)
    # (Also compute theoretical floor with draft lm_head skipped/shared or 4-bit/8-bit draft)
    breakeven = {}
    draft_cycle_ms = draft_times["draft_full_with_lm_head_ms"] + draft_times["draft_context_commit_ms"]
    # Quantized/optimized draft (e.g. 8-bit draft body + top-k/subset head) floor ~0.65x draft_cycle_ms
    draft_opt_ms = round(draft_times["draft_body_ms"] * 0.65 + draft_times["draft_lm_head_ms"] + draft_times["draft_context_commit_ms"] * 0.7, 3)
    for r_str, rd in rows_data.items():
        R = rd["R"]
        if R <= L:
            continue
        k = rd["k_draft_per_lane"]
        # Add fixed non-model framework overhead observed at R=L (clamped >= 0)
        extra_oh = max(0.0, calib_overhead_ms)
        cyc_naive = round(rd["target_naive_sum_ms"] + extra_oh + draft_cycle_ms, 3)
        cyc_p2 = round(rd["target_p2_sum_ms"] + extra_oh + draft_cycle_ms, 3)
        cyc_p2_opt_draft = round(rd["target_p2_sum_ms"] + extra_oh + draft_opt_ms, 3)
        # Target-only ratio (if draft were free, absolute physical lower bound)
        a_target_only_p2 = round((rd["target_p2_sum_ms"] + extra_oh) / e2e_ms, 3)
        breakeven[r_str] = {
            "R": R,
            "k": k,
            "cycle_naive_ms": cyc_naive,
            "cycle_p2_ms": cyc_p2,
            "cycle_p2_opt_draft_ms": cyc_p2_opt_draft,
            "a_breakeven_naive": round(cyc_naive / e2e_ms, 3),
            "a_breakeven_p2": round(cyc_p2 / e2e_ms, 3),
            "a_breakeven_p2_opt_draft": round(cyc_p2_opt_draft / e2e_ms, 3),
            "a_breakeven_target_only_p2": a_target_only_p2,
        }

    del batch_cache, gdn_snaps, at_per_layer, qsa_iq_1, qsa_q_1, x_gdn_1, ys
    mx.clear_cache()

    return {
        "lanes": L,
        "history_lens": lens,
        "history_tokens_total": sum(lens),
        "active_memory_gib": mem_gb,
        "e2e_baseline_ms": e2e_ms,
        "e2e_baseline_tok_s": e2e_tok_s,
        "component_sum_at_L_ms": base_sum,
        "calibration_ratio_e2e_over_sum": calib_ratio,
        "calibration_overhead_ms": calib_overhead_ms,
        "moe_window_max_rows": moe_window_max,
        "draft_proxy": draft_times,
        "rows": rows_data,
        "breakeven": breakeven,
    }


def main():
    ap = argparse.ArgumentParser(description="Phase 0 DFlash2 step-scaling component profiler")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lanes", default="4,8,16")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=8)
    args = ap.parse_args()

    info = mx.device_info()
    limit = int(info["max_recommended_working_set_size"])
    mem = int(info.get("memory_size", 0))
    mx.set_wired_limit(limit)
    mx.set_cache_limit(512 * 2**20)

    print(f"Device: {info.get('device_name', 'Apple Silicon')}, RAM={mem/2**30:.1f} GiB, "
          f"wired_limit={limit/2**30:.2f} GiB", flush=True)
    print(f"Loading model: {args.model}", flush=True)
    t0 = time.perf_counter()
    model, _ = qwen4.load(args.model, {"kv_bits": 8, "kernel_patches": True, "ple_fast": True, "mtp": False})
    print(f"Loaded in {time.perf_counter() - t0:.1f}s, active GPU mem={mx.get_active_memory()/2**30:.2f} GiB", flush=True)

    draft_proxy = DraftProxy(model.lm.lm_head)
    print(f"Draft proxy ready, active GPU mem={mx.get_active_memory()/2**30:.2f} GiB", flush=True)

    lane_list = [int(x.strip()) for x in args.lanes.split(",") if x.strip()]
    out = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "model": args.model,
        "device": info.get("device_name", "unknown"),
        "memory_gib": round(mem / 2**30, 2),
        "wired_limit_gib": round(limit / 2**30, 2),
        "results": {},
    }

    for L in lane_list:
        if L == 16:
            rcs = [16, 24, 32, 48, 64, 80, 96, 112, 128]
        elif L == 8:
            rcs = [8, 16, 24, 32, 40, 48, 56, 64]
        elif L == 4:
            rcs = [4, 8, 12, 16, 20, 24, 28, 32]
        else:
            rcs = [L * w for w in range(1, 9)]
        out["results"][str(L)] = profile_lane_count(model, draft_proxy, L, rcs, args.warmup, args.iters)
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)

    print("\n=== BREAK-EVEN SUMMARY (a_breakeven = cycle_ms / T_e2e(L)) ===", flush=True)
    for L_str, res in out["results"].items():
        print(f"\nL = {L_str} (E2E baseline: {res['e2e_baseline_ms']} ms = {res['e2e_baseline_tok_s']} tok/s, "
              f"calib ratio={res['calibration_ratio_e2e_over_sum']})", flush=True)
        print(f"  {'R':>4} {'k':>4} | {'Naive ms':>9} {'a_naive':>7} | {'P2 ms':>8} {'a_P2':>6} | {'P2+optD':>8} {'a_optD':>6} | {'TgtOnly':>7}", flush=True)
        for r_str, b in res["breakeven"].items():
            print(f"  {b['R']:4d} {b['k']:4.1f} | {b['cycle_naive_ms']:9.2f} {b['a_breakeven_naive']:7.2f} | "
                  f"{b['cycle_p2_ms']:8.2f} {b['a_breakeven_p2']:6.2f} | "
                  f"{b['cycle_p2_opt_draft_ms']:8.2f} {b['a_breakeven_p2_opt_draft']:6.2f} | "
                  f"{b['a_breakeven_target_only_p2']:7.2f}", flush=True)

    print(f"\nSaved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
