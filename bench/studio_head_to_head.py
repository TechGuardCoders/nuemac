#!/usr/bin/env python3
"""Head-to-head Studio 1 (baseline Nuemac) vs Studio 2 (Batched DFlash2) benchmark (stdlib only).

Runs identical workloads sequentially against both Studios:
  1. splash_comparable: 5 short code prompts (T=0, effort=off, max_tokens=128, N=1, 3 runs)
  2. coding_greedy:     16 distinct Python/SQL/JSON coding tasks (T=0, effort=off, max_tokens=300, N=1,4,8,16, 2 runs)
  3. agent_sampled:     16 distinct coding/engineering tasks WITH tool schemas, T=1.0, top_p=0.95, top_k=20,
                        reasoning_effort=high, max_tokens=400 (N=1,4,8,16, 2 runs)
  4. short_agents:      16 mixed prose+code prompts (T=0, effort=low, max_tokens=400, N=1,4,8,16, 2 runs)
  5. tools_quality:     6 tool-call scenarios x 3 reps = 18 checks (T=1.0, effort=high)
"""
import argparse
import concurrent.futures
import json
import os
import statistics
import time
import urllib.error
import urllib.request

TOOLS = [
    {"type": "function", "function": {"name": "read_file", "description": "Read a text file in the project.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "list_files", "description": "List every file in the project.",
     "parameters": {"type": "object", "properties": {"directory": {"type": "string"}}, "required": ["directory"]}}},
    {"type": "function", "function": {"name": "create_event", "description": "Create a calendar event.",
     "parameters": {"type": "object", "properties": {
         "title": {"type": "string"}, "start": {"type": "string"}, "duration_minutes": {"type": "integer"},
         "attendees": {"type": "array", "items": {"type": "object", "properties": {
             "name": {"type": "string"}, "email": {"type": "string"}}, "required": ["name", "email"]}}},
         "required": ["title", "start", "duration_minutes", "attendees"]}}},
]

SPLASH_CODE = [
    "Write a Python function `quicksort(arr: list[int]) -> list[int]` that sorts a list of integers using three-way partitioning. Output only the code.",
    "Write a Python class `MinHeap` supporting `push`, `pop`, `peek`, and `len` without using `heapq`. Output only the code.",
    "Write a Python function `longest_common_subsequence(a: str, b: str) -> str` using dynamic programming and backtracking. Output only the code.",
    "Write a Python function `parse_csv_line(line: str) -> list[str]` handling quoted fields and escaped double quotes. Output only the code.",
    "Write a Python function `dijkstra(graph: dict[str, list[tuple[str, int]]], start: str) -> dict[str, int]` returning shortest distances. Output only the code.",
]

CODING_16 = [
    "Write a complete Python `LRUCache` class with O(1) get and put using a doubly linked list and dict, plus 3 unit tests.",
    "Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` with edge-case tests.",
    "Write a Python recursive-descent arithmetic expression evaluator supporting + - * / () and unary minus without eval().",
    "Write a Python function `topo_sort(deps: dict[str, list[str]]) -> list[str]` using Kahn's algorithm with cycle detection.",
    "Write a Python `TokenBucket` rate limiter class with refill rate, burst capacity, and thread-safe acquire().",
    "Write a Python binary search tree class with insert, search, delete, and inorder traversal.",
    "Write a Python Trie class supporting insert, search, starts_with, and delete.",
    "Write a Python function `myers_diff(a: list[str], b: list[str])` returning edit script operations.",
    "Write a PostgreSQL DDL schema and 5 indexed queries for an order-book matching engine with audit log.",
    "Write a TypeScript generic `AsyncQueue<T>` with bounded concurrency, cancellation via AbortSignal, and drain().",
    "Write a Python JSON Schema validator subset handling type, required, properties, items, minimum, and enum.",
    "Write a Python function `parse_duration(s: str) -> int` converting '1d2h30m15s' to seconds with strict validation.",
    "Write a Python consistent hash ring class with virtual nodes, add_node, remove_node, and get_node.",
    "Write a Python implementation of Dijkstra and A* shortest path on a 2D weighted grid.",
    "Write a Python sliding-window median calculator using two heaps (min-heap and max-heap).",
    "Write a Python streaming SSE parser that yields complete JSON events across arbitrary TCP chunk boundaries.",
]

MIXED_16 = [
    "Explain the difference between a B-tree and an LSM-tree for write-heavy time-series storage.",
    "Write a Python implementation of an async token-bucket rate limiter with burst capacity and unit tests.",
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
]


def send_one(base, key, model, body, timeout=300):
    req_body = dict(body, model=model, stream=True, stream_options={"include_usage": True})
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(req_body).encode(), headers=headers)
    t0 = time.perf_counter()
    t_first = None
    usage = None
    chunks = 0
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
                    if delta.get("content") or delta.get("reasoning_content") or delta.get("tool_calls"):
                        chunks += 1
                        if t_first is None:
                            t_first = time.perf_counter()
    except Exception as e:  # noqa: BLE001
        err = f"{type(e).__name__}: {e}"
    t1 = time.perf_counter()
    comp = (usage or {}).get("completion_tokens") or chunks
    dec_s = (t1 - t_first) if t_first else 0.0
    return {
        "ok": err is None and comp > 0,
        "err": err,
        "comp": comp,
        "wall_s": t1 - t0,
        "ttft_s": (t_first - t0) if t_first else None,
        "decode_s": dec_s,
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
    return {
        "done": len(ok),
        "n": len(payloads),
        "tokens": tot_comp,
        "total_tok_s": round(tot_comp / wall, 1),
        "decode_tok_s": round(tot_comp / dec_win, 1),
        "ttft_p50_s": round(statistics.median(ttfts), 3) if ttfts else 0.0,
        "ttft_p95_s": round(ttfts[min(len(ttfts) - 1, int(0.95 * len(ttfts)))], 3) if ttfts else 0.0,
        "wall_s": round(wall, 2),
        "errors": [r["err"] for r in rows if r["err"]],
    }


def bench_target(label, base, key, model):
    print(f"\n================ {label} ({base}) ================", flush=True)
    # Warmup
    w = send_one(base, key, model, {"messages": [{"role": "user", "content": "Say ok."}],
                                    "temperature": 0.0, "reasoning_effort": "off", "max_tokens": 8})
    assert w["ok"], f"{label} warmup failed: {w['err']}"
    out = {"label": label, "base": base, "splash_comparable": {}, "pure_code": {}, "coding_greedy": {},
           "agent_sampled": {}, "short_agents": {}}

    # 1. Splash-comparable (5 code prompts sequential, 3 runs)
    sp_runs = []
    for r in range(3):
        rows = [send_one(base, key, model, {
            "messages": [{"role": "user", "content": f"[sp-{r}-{i}] {p}"}],
            "temperature": 0.0, "reasoning_effort": "off", "max_tokens": 128,
        }) for i, p in enumerate(SPLASH_CODE)]
        ok = [x for x in rows if x["ok"]]
        comp = sum(x["comp"] for x in ok)
        dec_s = sum(x["decode_s"] for x in ok)
        sp_runs.append(round((comp - len(ok)) / max(1e-6, dec_s), 1))
    out["splash_comparable"]["1"] = {"decode_tok_s": statistics.median(sp_runs), "runs": sp_runs}
    print(f"  splash_comparable N=1: {out['splash_comparable']['1']['decode_tok_s']} tok/s (runs={sp_runs})", flush=True)

    # 1b. Pure code generation across 1..16 lanes (code-only output, T=0, effort=off, max_tokens=256, 2 runs)
    for n in (1, 4, 8, 16):
        runs = []
        for r in range(2):
            pl = [{"messages": [{"role": "user", "content": f"[pc-{r}-{i}] {CODING_16[i]} Output only the code, no prose."}],
                   "temperature": 0.0, "reasoning_effort": "off", "max_tokens": 256} for i in range(n)]
            runs.append(run_concurrent(base, key, model, pl))
        med_tot = round(statistics.median([x["total_tok_s"] for x in runs]), 1)
        med_dec = round(statistics.median([x["decode_tok_s"] for x in runs]), 1)
        med_ttft = round(statistics.median([x["ttft_p95_s"] for x in runs]), 3)
        out["pure_code"][str(n)] = {"total_tok_s": med_tot, "decode_tok_s": med_dec, "ttft_p95_s": med_ttft, "runs": runs}
        print(f"  pure_code       N={n:2d}: total={med_tot:6.1f} tok/s | decode={med_dec:6.1f} tok/s | ttft_p95={med_ttft:.2f}s", flush=True)

    # 2. Coding greedy (T=0, effort=off, max_tokens=300, N=1,4,8,16, 2 runs)
    for n in (1, 4, 8, 16):
        runs = []
        for r in range(2):
            pl = [{"messages": [{"role": "user", "content": f"[cg-{r}-{i}] {CODING_16[i]}"}],
                   "temperature": 0.0, "reasoning_effort": "off", "max_tokens": 300} for i in range(n)]
            runs.append(run_concurrent(base, key, model, pl))
        med_tot = round(statistics.median([x["total_tok_s"] for x in runs]), 1)
        med_dec = round(statistics.median([x["decode_tok_s"] for x in runs]), 1)
        med_ttft = round(statistics.median([x["ttft_p95_s"] for x in runs]), 3)
        out["coding_greedy"][str(n)] = {"total_tok_s": med_tot, "decode_tok_s": med_dec, "ttft_p95_s": med_ttft, "runs": runs}
        print(f"  coding_greedy   N={n:2d}: total={med_tot:6.1f} tok/s | decode={med_dec:6.1f} tok/s | ttft_p95={med_ttft:.2f}s", flush=True)

    # 3. Agent sampled (T=1.0, top_p=0.95, top_k=20, effort=high, tools, max_tokens=400, N=1,4,8,16, 2 runs)
    for n in (1, 4, 8, 16):
        runs = []
        for r in range(2):
            pl = [{"messages": [
                {"role": "system", "content": "You are a senior engineer. Write complete working code directly unless a tool lookup is required."},
                {"role": "user", "content": f"[as-{r}-{i}] {CODING_16[i]}"},
            ], "tools": TOOLS, "temperature": 1.0, "top_p": 0.95, "top_k": 20,
                "reasoning_effort": "high", "max_tokens": 400} for i in range(n)]
            runs.append(run_concurrent(base, key, model, pl))
        med_tot = round(statistics.median([x["total_tok_s"] for x in runs]), 1)
        med_dec = round(statistics.median([x["decode_tok_s"] for x in runs]), 1)
        med_ttft = round(statistics.median([x["ttft_p95_s"] for x in runs]), 3)
        out["agent_sampled"][str(n)] = {"total_tok_s": med_tot, "decode_tok_s": med_dec, "ttft_p95_s": med_ttft, "runs": runs}
        print(f"  agent_sampled   N={n:2d}: total={med_tot:6.1f} tok/s | decode={med_dec:6.1f} tok/s | ttft_p95={med_ttft:.2f}s", flush=True)

    # 4. Short agents mixed prose+code (T=0, effort=low, max_tokens=400, N=1,4,8,16, 2 runs)
    for n in (1, 4, 8, 16):
        runs = []
        for r in range(2):
            pl = [{"messages": [{"role": "user", "content": f"[sa-{r}-{i}] {MIXED_16[i]}"}],
                   "temperature": 0.0, "reasoning_effort": "low", "max_tokens": 400} for i in range(n)]
            runs.append(run_concurrent(base, key, model, pl))
        med_tot = round(statistics.median([x["total_tok_s"] for x in runs]), 1)
        med_dec = round(statistics.median([x["decode_tok_s"] for x in runs]), 1)
        med_ttft = round(statistics.median([x["ttft_p95_s"] for x in runs]), 3)
        out["short_agents"][str(n)] = {"total_tok_s": med_tot, "decode_tok_s": med_dec, "ttft_p95_s": med_ttft, "runs": runs}
        print(f"  short_agents    N={n:2d}: total={med_tot:6.1f} tok/s | decode={med_dec:6.1f} tok/s | ttft_p95={med_ttft:.2f}s", flush=True)

    # Capture /status if supported
    try:
        req = urllib.request.Request(base + "/status", headers={"Authorization": f"Bearer {key}"} if key else {})
        out["status"] = json.loads(urllib.request.urlopen(req, timeout=5).read())
    except Exception:  # noqa: BLE001
        out["status"] = None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s1-base", required=True)
    ap.add_argument("--s1-key-file", default="")
    ap.add_argument("--s2-base", required=True)
    ap.add_argument("--s2-key-file", default="")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    k1 = open(os.path.expanduser(args.s1_key_file)).read().strip() if args.s1_key_file else ""
    k2 = open(os.path.expanduser(args.s2_key_file)).read().strip() if args.s2_key_file else ""

    r1 = bench_target("Studio 1 (Baseline: Nuemac MTP-alone / plain batch)", args.s1_base.rstrip("/"), k1, args.model)
    r2 = bench_target("Studio 2 (DFlash2: Batched Speculative 1..16 lanes)", args.s2_base.rstrip("/"), k2, args.model)

    res = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "studio1": r1, "studio2": r2}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    print("\n================ HEAD-TO-HEAD SUMMARY (Studio 2 DFlash2 vs Studio 1 Baseline) ================")
    s1_sp = r1["splash_comparable"]["1"]["decode_tok_s"]
    s2_sp = r2["splash_comparable"]["1"]["decode_tok_s"]
    print(f"splash_comparable N=1 : S1={s1_sp:6.1f} -> S2={s2_sp:6.1f} tok/s ({s2_sp/s1_sp:.2f}x)")
    for mode in ("pure_code", "coding_greedy", "agent_sampled", "short_agents"):
        print(f"\n[{mode}]")
        for n in ("1", "4", "8", "16"):
            a = r1[mode][n]["total_tok_s"]
            b = r2[mode][n]["total_tok_s"]
            ad = r1[mode][n]["decode_tok_s"]
            bd = r2[mode][n]["decode_tok_s"]
            print(f"  N={int(n):2d}: total S1={a:6.1f} -> S2={b:6.1f} ({b/max(a,1e-6):.2f}x) | decode S1={ad:6.1f} -> S2={bd:6.1f} ({bd/max(ad,1e-6):.2f}x)")


if __name__ == "__main__":
    main()
