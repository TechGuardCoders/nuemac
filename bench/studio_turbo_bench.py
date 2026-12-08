#!/usr/bin/env python3
"""Head-to-head benchmark: Studio 1 (Nuemac 0.7.4 baseline) vs Studio 2 (Nuemac Studio Turbo).

Measures all four target dimensions:
  1. Aggregate batched decode tok/s at N = 1, 4, 8, 16, 24, 32 (proving HC + MoE-32 scaling)
  2. Shared system+tools prefix burst (16 agents sharing ~3.5K system prompt + tools -> TTFT & total tok/s)
  3. Multi-turn speed between turns (8 agents doing Turn 1 -> Turn 2 with ~6K context -> inter-turn TTFT)
  4. Long-context needle recall past 256K (e.g. 320K tokens on Studio 2 Turbo with --ctx 1048576, 0 quality loss)
"""
import argparse
import concurrent.futures
import json
import os
import statistics
import time
import urllib.request

PROMPTS_32 = [
    "Explain the difference between a B-tree and an LSM-tree for write-heavy time-series storage.",
    "Write a Python implementation of an async token-bucket rate limiter with burst capacity and tests.",
    "Design a zero-downtime PostgreSQL migration to split a JSONB column into two normalized tables.",
    "Compare WireGuard, IPsec IKEv2, and Tailscale DERP relays for site-to-site failover.",
    "Write a concise guide to debugging Metal GPU out-of-memory errors on Apple Silicon.",
    "Implement a lock-free SPSC ring buffer in C++20 explaining acquire/release ordering.",
    "Describe how HTTP/3 QUIC connection migration works when switching from Wi-Fi to LTE.",
    "Write a Python cron expression parser returning the next 5 fire times in an IANA timezone.",
    "Explain how speculative decoding preserves the exact target sampling distribution.",
    "Design a structured JSON audit log schema and retention policy for an internal AI gateway.",
    "Compare Raft and Multi-Paxos leader election and membership change safety.",
    "Write a bash script and systemd unit pair applying nftables rules with a 5-minute rollback.",
    "Explain how 8-bit group affine KV quantization interacts with flash decoding on Apple GPUs.",
    "Outline a threat model for running untrusted code sandboxes inside gVisor containers.",
    "Write a Python implementation of Myers diff outputting unified diff hunks.",
    "Explain how MoE routing load imbalance affects batched decode bandwidth saturation.",
    "Write a Python LRU cache with TTL expiration and O(1) get/put operations.",
    "Design a distributed lock manager using Redis Redlock and explain its failure modes.",
    "Compare eBPF XDP packet dropping vs nftables for volumetric SYN flood mitigation.",
    "Implement a streaming JSON parser in Python that handles partial UTF-8 chunks.",
    "Explain how RoPE positional embeddings extrapolate to 1M token context windows.",
    "Write a Go worker pool with graceful shutdown, backpressure, and context cancellation.",
    "Design a multi-tenant rate limiter supporting sliding-window counters per API key.",
    "Compare ZFS ARC/L2ARC caching against Linux page cache for NVMe database workloads.",
    "Write a Python consistent hashing ring with bounded load and virtual nodes.",
    "Explain memory ordering guarantees on ARM64 vs x86-64 for lock-free queues.",
    "Design an idempotent webhook delivery service with exponential backoff and dead-letter queues.",
    "Write a SQL query set implementing double-entry ledger reconciliation in PostgreSQL.",
    "Explain how Gated DeltaNet linear attention achieves constant memory during decoding.",
    "Compare gRPC bidirectional streaming vs Server-Sent Events for LLM token delivery.",
    "Write a Python circuit breaker decorator with half-open probe state and metrics.",
    "Design a secrets rotation pipeline using short-lived OIDC tokens and zero static keys.",
]


def _make_shared_system(approx_tokens=3200):
    para = (
        "Engineering Operating Standard & Tooling Specification: All services must emit structured JSON logs, "
        "enforce strict TLS 1.3 with certificate pinning on internal meshes, validate every tool parameter "
        "against its JSON Schema before execution, avoid destructive mutations without explicit operator approval, "
        "and preserve idempotency keys across retries. "
    )
    # ~48 tokens per repeat
    reps = max(10, approx_tokens // 48)
    return "\n".join(f"[Section {i:03d}] {para}" for i in range(reps))


def send_one(base, key, model, body, timeout=900):
    req_body = dict(body, model=model, stream=True, stream_options={"include_usage": True})
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(req_body).encode(), headers=headers)
    t0 = time.perf_counter()
    t_first = None
    usage = None
    chunks = 0
    text_parts = []
    err = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                d = json.loads(data)
                if d.get("usage"):
                    usage = d["usage"]
                for ch in d.get("choices") or []:
                    delta = ch.get("delta") or {}
                    c = delta.get("content") or ""
                    r = delta.get("reasoning_content") or ""
                    if c or r or delta.get("tool_calls"):
                        chunks += 1
                        if c:
                            text_parts.append(c)
                        if t_first is None:
                            t_first = time.perf_counter()
    except Exception as e:  # noqa: BLE001
        err = f"{type(e).__name__}: {e}"
    t1 = time.perf_counter()
    comp = (usage or {}).get("completion_tokens") or chunks
    prompt_toks = (usage or {}).get("prompt_tokens") or 0
    cached_toks = ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    return {
        "ok": err is None and comp > 0,
        "err": err,
        "comp": comp,
        "prompt": prompt_toks,
        "cached": cached_toks,
        "text": "".join(text_parts),
        "wall_s": t1 - t0,
        "ttft_s": (t_first - t0) if t_first else None,
        "t_first": t_first,
        "t_end": t1,
    }


def run_concurrent(base, key, model, payloads):
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(payloads)) as ex:
        futs = [ex.submit(send_one, base, key, model, p) for p in payloads]
        rows = [f.result() for f in futs]
    t1 = time.perf_counter()
    ok = [r for r in rows if r["ok"]]
    tot_comp = sum(r["comp"] for r in ok)
    wall = max(1e-6, t1 - t0)
    first_t = min((r["t_first"] for r in ok if r["t_first"] is not None), default=t0)
    last_t = max((r["t_end"] for r in ok), default=t1)
    dec_win = max(1e-6, last_t - first_t)
    ttfts = sorted(r["ttft_s"] for r in ok if r["ttft_s"] is not None)
    cached_sum = sum(r["cached"] for r in ok)
    prompt_sum = sum(r["prompt"] for r in ok)
    return {
        "done": len(ok),
        "n": len(payloads),
        "tokens": tot_comp,
        "total_tok_s": round(tot_comp / wall, 1),
        "decode_tok_s": round(tot_comp / dec_win, 1),
        "ttft_p50_s": round(statistics.median(ttfts), 3) if ttfts else 0.0,
        "ttft_p95_s": round(ttfts[min(len(ttfts) - 1, int(0.95 * len(ttfts)))], 3) if ttfts else 0.0,
        "wall_s": round(wall, 2),
        "cached_tokens": cached_sum,
        "prompt_tokens": prompt_sum,
        "cache_hit_pct": round(100.0 * cached_sum / max(1, prompt_sum), 1),
        "errors": [r["err"] for r in rows if r["err"]],
    }


def bench_studio(label, base, key, model, lane_counts):
    print(f"\n================ {label} ({base}) ================", flush=True)
    w = send_one(base, key, model, {"messages": [{"role": "user", "content": "Say ok."}],
                                    "temperature": 0.0, "reasoning_effort": "off", "max_tokens": 8})
    assert w["ok"], f"{label} warmup failed: {w['err']}"
    out = {"label": label, "base": base, "batch_sweep": {}, "shared_prefix_burst": {}, "multi_turn": {}}

    # 1. Aggregate batched decode sweep (short prompts, T=0, effort=low, max_tokens=400, 2 runs)
    for n in lane_counts:
        runs = []
        for r in range(2):
            pl = [{"messages": [{"role": "user", "content": f"[sw-{r}-{i}] {PROMPTS_32[i % len(PROMPTS_32)]}"}],
                   "temperature": 0.0, "reasoning_effort": "low", "max_tokens": 400,
                   "cache_prompt": False} for i in range(n)]
            runs.append(run_concurrent(base, key, model, pl))
        med_tot = round(statistics.median([x["total_tok_s"] for x in runs]), 1)
        med_dec = round(statistics.median([x["decode_tok_s"] for x in runs]), 1)
        med_ttft = round(statistics.median([x["ttft_p95_s"] for x in runs]), 3)
        out["batch_sweep"][str(n)] = {"total_tok_s": med_tot, "decode_tok_s": med_dec, "ttft_p95_s": med_ttft, "runs": runs}
        print(f"  batch_sweep     N={n:2d}: total={med_tot:6.1f} tok/s | decode={med_dec:6.1f} tok/s | ttft_p95={med_ttft:.2f}s", flush=True)

    # 2. Shared 3.2K system+tools prefix burst across 8 agents (Agent 0 primes, then 8 agents hit concurrently)
    sys_prompt = _make_shared_system(3200)
    prime = send_one(base, key, model, {
        "messages": [{"role": "system", "content": sys_prompt},
                     {"role": "user", "content": "Acknowledge the operating standard in 5 words."}],
        "temperature": 0.0, "reasoning_effort": "off", "max_tokens": 16,
    })
    pl_shared = [{
        "messages": [{"role": "system", "content": sys_prompt},
                     {"role": "user", "content": f"[agent-{i}] {PROMPTS_32[i]}"}],
        "temperature": 0.0, "reasoning_effort": "off", "max_tokens": 128,
    } for i in range(8)]
    sh = run_concurrent(base, key, model, pl_shared)
    out["shared_prefix_burst"] = {"prime_ttft_s": round(prime["ttft_s"] or 0.0, 3), **sh}
    print(f"  shared_prefix   N= 8: ttft_p50={sh['ttft_p50_s']:.2f}s | ttft_p95={sh['ttft_p95_s']:.2f}s | "
          f"cache_hit={sh['cache_hit_pct']:.1f}% | wall={sh['wall_s']:.2f}s | total={sh['total_tok_s']:.1f} tok/s", flush=True)

    # 3. Multi-turn speed between turns: 6 distinct agents, each with a unique 4.5K context,
    #    Turn 1 (all 6 finish -> exceeds Studio 1's keep=2!) -> Turn 2 (all 6 follow up!)
    agent_ctxs = [f"[AGENT-CTX-{i}] " + _make_shared_system(4500) + f"\nUnique salt {i * 7919}." for i in range(6)]
    t1_replies = []
    for i in range(6):
        r1 = send_one(base, key, model, {
            "messages": [{"role": "user", "content": agent_ctxs[i] + "\nSummarize section 001 in one sentence."}],
            "temperature": 0.0, "reasoning_effort": "off", "max_tokens": 48,
        })
        t1_replies.append(r1)
    t2_replies = []
    for i in range(6):
        r2 = send_one(base, key, model, {
            "messages": [
                {"role": "user", "content": agent_ctxs[i] + "\nSummarize section 001 in one sentence."},
                {"role": "assistant", "content": t1_replies[i]["text"] or "Understood."},
                {"role": "user", "content": "Now list 3 bullet takeaways from section 002."},
            ],
            "temperature": 0.0, "reasoning_effort": "off", "max_tokens": 64,
        })
        t2_replies.append(r2)
    t1_ttft = round(statistics.median([r["ttft_s"] for r in t1_replies if r["ttft_s"]]), 3)
    t2_ttft = round(statistics.median([r["ttft_s"] for r in t2_replies if r["ttft_s"]]), 3)
    t2_p95 = round(sorted([r["ttft_s"] for r in t2_replies if r["ttft_s"]])[-1], 3)
    t2_hit = round(100.0 * sum(r["cached"] for r in t2_replies) / max(1, sum(r["prompt"] for r in t2_replies)), 1)
    out["multi_turn"] = {
        "agents": 6, "turn1_ttft_p50_s": t1_ttft, "turn2_ttft_p50_s": t2_ttft,
        "turn2_ttft_max_s": t2_p95, "turn2_cache_hit_pct": t2_hit,
    }
    print(f"  multi_turn (6 agents x 4.5K): T1_ttft={t1_ttft:.2f}s -> T2_ttft_p50={t2_ttft:.2f}s "
          f"(max={t2_p95:.2f}s, cache_hit={t2_hit:.1f}%)", flush=True)

    try:
        req = urllib.request.Request(base + "/status", headers={"Authorization": f"Bearer {key}"} if key else {})
        out["status"] = json.loads(urllib.request.urlopen(req, timeout=5).read())
    except Exception:  # noqa: BLE001
        out["status"] = None
    return out


def needle_test(base, key, model, target_tokens):
    """Exact needle-in-a-haystack test at target_tokens (e.g. 320,000 tokens > old 262K cap)."""
    filler = (
        "The regional telemetry aggregator recorded nominal power draw across every rack while scheduled "
        "maintenance windows rotated certificates and verified storage checksums without interruption. "
    )  # ~26 tokens
    n_rep = max(100, target_tokens // 26)
    half = n_rep // 2
    secret = "847291"
    parts = [f"[{i:06d}] {filler}" for i in range(half)]
    parts.append(f"\nCRITICAL VAULT PASSCODE: The exact vault passcode is {secret}. Remember {secret}.\n")
    parts.extend(f"[{i:06d}] {filler}" for i in range(half, n_rep))
    parts.append("\nWhat is the exact vault passcode mentioned above? Reply with the 6-digit number only.")
    prompt = "".join(parts)
    r = send_one(base, key, model, {
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0, "reasoning_effort": "off", "max_tokens": 32, "cache_prompt": False,
    }, timeout=1200)
    passed = r["ok"] and (secret in r["text"])
    res = {
        "target_tokens": target_tokens,
        "prompt_tokens": r["prompt"],
        "ttft_s": round(r["ttft_s"] or 0.0, 2),
        "prefill_tok_s": round(r["prompt"] / max(1e-6, r["ttft_s"] or 1.0), 1),
        "reply": r["text"].strip()[:80],
        "pass": passed,
        "err": r["err"],
    }
    print(f"  needle ({r['prompt']} tokens): pass={passed} | ttft={res['ttft_s']}s "
          f"({res['prefill_tok_s']} tok/s) | reply={res['reply']!r}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s1-base", required=True)
    ap.add_argument("--s1-key-file", default="")
    ap.add_argument("--s2-base", required=True)
    ap.add_argument("--s2-key-file", default="")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--needle-tokens", type=int, default=300000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    k1 = open(os.path.expanduser(args.s1_key_file)).read().strip() if args.s1_key_file else ""
    k2 = open(os.path.expanduser(args.s2_key_file)).read().strip() if args.s2_key_file else ""

    r1 = bench_studio("Studio 1 (Baseline Nuemac 0.7.4, 16 slots, 256K ctx)", args.s1_base.rstrip("/"), k1, args.model, (1, 4, 8, 16))
    r2 = bench_studio("Studio 2 (Nuemac Studio Turbo, 32 slots, 1M ctx, RAM+NVMe cache)", args.s2_base.rstrip("/"), k2, args.model, (1, 4, 8, 16, 24, 32))
    print("\n================ Studio 2 Long-Context Needle (>256K) ================", flush=True)
    r2["needle"] = needle_test(args.s2_base.rstrip("/"), k2, args.model, args.needle_tokens)

    res = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "studio1": r1, "studio2": r2}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    print("\n================ STUDIO TURBO vs BASELINE SUMMARY ================")
    for n in ("1", "4", "8", "16"):
        a = r1["batch_sweep"][n]["decode_tok_s"]
        b = r2["batch_sweep"][n]["decode_tok_s"]
        print(f"  Batch N={int(n):2d}: S1={a:6.1f} -> S2={b:6.1f} tok/s ({b/max(a,1e-6):.2f}x)")
    for n in ("24", "32"):
        b = r2["batch_sweep"][n]["decode_tok_s"]
        a16 = r1["batch_sweep"]["16"]["decode_tok_s"]
        print(f"  Batch N={int(n):2d}: S2={b:6.1f} tok/s ({b/max(a16,1e-6):.2f}x vs S1 max@16)")
    s1_sh, s2_sh = r1["shared_prefix_burst"], r2["shared_prefix_burst"]
    print(f"  Shared 3.2K prefix burst (8 agents): TTFT p95 S1={s1_sh['ttft_p95_s']:.2f}s -> S2={s2_sh['ttft_p95_s']:.2f}s "
          f"(cache hit {s1_sh['cache_hit_pct']}% -> {s2_sh['cache_hit_pct']}%)")
    s1_mt, s2_mt = r1["multi_turn"], r2["multi_turn"]
    print(f"  Multi-turn (6 agents x 4.5K): T2 TTFT p50 S1={s1_mt['turn2_ttft_p50_s']:.2f}s -> S2={s2_mt['turn2_ttft_p50_s']:.2f}s "
          f"(cache hit {s1_mt['turn2_cache_hit_pct']}% -> {s2_mt['turn2_cache_hit_pct']}%)")
    print(f"  Long-context needle ({r2['needle']['prompt_tokens']} tok): pass={r2['needle']['pass']} "
          f"({r2['needle']['prefill_tok_s']} tok/s)")


if __name__ == "__main__":
    main()
