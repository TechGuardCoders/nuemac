"""Checks nuekernels.sample against mlx-lm's sampler chain: greedy picks, the kept set after every filter combination,
the draw's distribution, and speed. Run: python -m nuekernels.test_sample (from engine/). Needs a Metal GPU."""
import json
import time

import mlx.core as mx
import numpy as np
from mlx_lm.sample_utils import apply_min_p, apply_top_k, apply_top_p, make_sampler

from nuekernels.sample import sample_rows

V = 248320


def keys(x):
    b = np.asarray(x.astype(mx.float32)).view(np.uint32)
    return np.where(b & 0x80000000, ~b, b | 0x80000000).astype(np.uint32)


def logits_like(B, seed, sigma=3.0, dtype=mx.bfloat16):
    mx.random.seed(seed)
    x = mx.random.normal((B, V)) * sigma
    spikes = mx.random.randint(0, V, (B, 8))
    bump = mx.random.uniform(4, 14, (B, 8))
    x = mx.put_along_axis(x, spikes, mx.take_along_axis(x, spikes, axis=-1) + bump, axis=-1)
    return x.astype(dtype)


def ref_kept(x, top_p, min_p, top_k):
    y = x
    if 0 < top_p < 1:
        y = apply_top_p(y, top_p)
    if min_p > 0:
        y = apply_min_p(y, min_p)
    if top_k > 0:
        y = apply_top_k(y, top_k)
    return np.isfinite(np.asarray(y.astype(mx.float32)))


def main():
    res = {}
    # greedy, with ties
    x = logits_like(16, 1)
    x[3, 100] = 50.0
    x[3, 7] = 50.0
    g = sample_rows(x, 0.0)
    res["greedy_equal"] = bool(mx.array_equal(g, mx.argmax(x, axis=-1)).item())

    # kept sets
    bad = {}
    for dtype in (mx.bfloat16, mx.float32):
        for sigma in (1.5, 3.0, 6.0):
            x = logits_like(8, int(sigma * 10), sigma, dtype)
            for tp, mp, tk in [(0.9, 0, 0), (0.95, 0, 0), (0.5, 0, 0), (0.999, 0, 0), (1.0, 0.05, 0), (1.0, 0, 20),
                               (0.95, 0, 20), (0.9, 0.05, 0), (0.8, 0.02, 50), (1.0, 0, 1)]:
                _, thr = sample_rows(x, 0.7, tp, mp, tk, return_threshold=True)
                kk = keys(x)
                mine = kk >= np.asarray(thr)[:, None]
                ref = ref_kept(x, tp, mp, tk)
                diff = int((mine != ref).sum())
                if diff:
                    # top-k ties: mlx-lm keeps exactly k, this keeps every tie of the k-th value
                    extra_ok = tk > 0 and not (ref & ~mine).any()
                    bad[f"{dtype}-s{sigma}-p{tp}-m{mp}-k{tk}"] = {"diff": diff, "only_ties": bool(extra_ok),
                                                                 "kept_ref": int(ref.sum()), "kept": int(mine.sum())}
    res["kept_mismatches"] = bad

    # distribution: 6 live tokens, everything else far below
    base = mx.full((1, V), -30.0)
    live = mx.array([5, 99, 1000, 123456, 200000, V - 1])
    vals = mx.array([2.0, 1.5, 1.0, 0.5, 0.0, -1.0])
    base = mx.put_along_axis(base, live[None], vals[None], axis=-1).astype(mx.bfloat16)
    rows = mx.broadcast_to(base, (256, V))
    counts = {}
    n = 0
    for it in range(40):
        toks = np.asarray(sample_rows(rows, 0.8, 0.95, 0.0, 0))
        n += len(toks)
        for t in toks:
            counts[int(t)] = counts.get(int(t), 0) + 1
    v = np.asarray(vals.astype(mx.float32))
    # top-p 0.95 on untempered probs, then softmax at temp 0.8
    p0 = np.exp(v - v.max()); p0 /= p0.sum()
    order = np.argsort(-v); kept = np.zeros(len(v), bool); above = 0.0
    for i in order:
        if above < 0.95:
            kept[i] = True
        above += p0[i]
    pt = np.where(kept, np.exp((v - v.max()) / 0.8), 0); pt /= pt.sum()
    worst = 0.0
    for i, tokid in enumerate(np.asarray(live)):
        obs = counts.get(int(tokid), 0) / n
        sd = max(np.sqrt(pt[i] * (1 - pt[i]) / n), 1e-9)
        worst = max(worst, abs(obs - pt[i]) / sd if pt[i] > 0 else (obs * n))
    res["dist_draws"] = n
    res["dist_expected"] = [round(float(q), 4) for q in pt]
    res["dist_observed"] = [round(counts.get(int(t), 0) / n, 4) for t in np.asarray(live)]
    res["dist_worst_sigma"] = round(float(worst), 2)
    res["dist_outside_live"] = n - sum(counts.get(int(t), 0) for t in np.asarray(live))

    # speed
    speed = {}
    for B in (1, 8, 16):
        x = logits_like(B, 7)
        mx.eval(x)
        for name, kw in [("t0.7_p0.9", dict(temp=0.7, top_p=0.9)), ("t0.6_p0.95_k20", dict(temp=0.6, top_p=0.95, top_k=20)),
                         ("t1_minp0.05", dict(temp=1.0, min_p=0.05)), ("greedy", dict(temp=0.0))]:
            smp = make_sampler(**kw)
            for _ in range(3):
                mx.eval(sample_rows(x, kw["temp"], kw.get("top_p"), kw.get("min_p"), kw.get("top_k")))
                mx.eval([smp(x[i:i + 1]) for i in range(B)])
            t = time.perf_counter()
            for _ in range(30):
                mx.eval(sample_rows(x, kw["temp"], kw.get("top_p"), kw.get("min_p"), kw.get("top_k")))
            mine = (time.perf_counter() - t) / 30
            t = time.perf_counter()
            for _ in range(30):
                mx.eval([smp(x[i:i + 1]) for i in range(B)])
            ref = (time.perf_counter() - t) / 30
            speed[f"B{B}-{name}"] = {"kernel_ms": round(mine * 1000, 3), "mlx_lm_per_row_ms": round(ref * 1000, 3)}
    res["speed"] = speed
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
