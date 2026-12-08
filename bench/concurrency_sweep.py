#!/usr/bin/env python3
"""Concurrency sweep harness for Nuemac / OpenAI-compatible servers (stdlib only).

Measures server total tok/s, decode-window tok/s, per-request tok/s, TTFT p50/p95,
and wall time across N in {1, 2, 4, 8, 12, 16} concurrent requests (median of R runs).

Three modes (matching Phase 0 of the Qwen4 DFlash2 plan):
  - agent_mix:         T=1.0, top_p=0.95, top_k=20, reasoning_effort=high, tool schemas,
                       distinct 2K-30K token prompts, max_tokens=1500
  - short_agents:      T=0.0, reasoning_effort=low, distinct short prompts, max_tokens=400
  - splash_comparable: 5 short code prompts, T=0.0, reasoning_effort=off, max_tokens=128

Usage:
    python3 bench/concurrency_sweep.py --base http://127.0.0.1:8421 --model qwen4-35b-a3b \
        --out-jsonl results/2026-12-08-qwen4-dflash2-phase0-sweep.jsonl \
        --out-json  results/2026-12-08-qwen4-dflash2-phase0-sweep.json
"""
import argparse
import concurrent.futures
import json
import math
import os
import statistics
import sys
import time
import urllib.error
import urllib.request

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read lines from a source file in the repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_code",
            "description": "Search the repository for a regex pattern.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "glob": {"type": "string"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Apply a targeted replacement to a source file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Execute a test command and return stdout/stderr.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout_s": {"type": "integer"},
                },
                "required": ["command"],
            },
        },
    },
]

SHORT_PROMPTS = [
    "Explain the difference between a B-tree and an LSM-tree for write-heavy time-series storage, covering compaction amplification and point-lookup latency.",
    "Write a Python implementation of an async token-bucket rate limiter with burst capacity, per-key state eviction, and unit tests.",
    "Design a zero-downtime PostgreSQL migration to split a monolithic JSONB column into two normalized tables while legacy readers remain live.",
    "Compare WireGuard, IPsec IKEv2, and Tailscale DERP relays for site-to-site failover behind double NAT.",
    "Write a concise guide to debugging Metal GPU out-of-memory errors on Apple Silicon unified memory systems.",
    "Implement a lock-free ring buffer in C++20 for a single producer and single consumer, explaining acquire/release memory ordering.",
    "Describe how HTTP/3 QUIC connection migration works when a mobile client switches from Wi-Fi to LTE mid-stream.",
    "Write a Python parser for cron expressions that computes the next 5 fire timestamps in a given IANA timezone including DST transitions.",
    "Explain how speculative decoding preserves the exact target sampling distribution via rejection sampling and residual redistribution.",
    "Design a structured JSON audit log schema and retention policy for an internal tool-calling AI agent gateway.",
    "Compare Raft and Multi-Paxos leader election, log catch-up, and membership change safety.",
    "Write a bash script and systemd unit pair that safely applies nftables rules with a 5-minute automatic rollback timer.",
    "Explain how KV-cache affine 8-bit group quantization interacts with flash decoding on Apple M-series GPUs.",
    "Outline a threat model and mitigation checklist for running untrusted code execution sandboxes inside gVisor containers.",
    "Write a Python implementation of Myers diff algorithm that outputs unified diff hunks with configurable context lines.",
    "Explain how Mixture-of-Experts routing load imbalance affects batched decode latency versus memory bandwidth saturation.",
]

SPLASH_CODE_PROMPTS = [
    "Write a Python function `quicksort(arr: list[int]) -> list[int]` that sorts a list of integers using three-way partitioning. Output only the code.",
    "Write a Python class `MinHeap` supporting `push`, `pop`, `peek`, and `len` without using `heapq`. Output only the code.",
    "Write a Python function `longest_common_subsequence(a: str, b: str) -> str` using dynamic programming and backtracking. Output only the code.",
    "Write a Python function `parse_csv_line(line: str) -> list[str]` handling quoted fields and escaped double quotes. Output only the code.",
    "Write a Python function `dijkstra(graph: dict[str, list[tuple[str, int]]], start: str) -> dict[str, int]` returning shortest distances. Output only the code.",
]

AGENT_TASKS = [
    "Review the service modules below, identify the three highest-severity concurrency or memory-safety bugs, and write concrete patch diffs with regression tests.",
    "Trace the request lifecycle across the modules below and design a batched retry + circuit-breaker state machine that avoids cascading timeouts.",
    "Audit the cache eviction, rollback, and error-recovery code below; list every edge case that can leak memory or corrupt state, and provide fixed code.",
    "Refactor the scheduling and backpressure pipeline below to enforce fair per-tenant queueing without starving long-context requests.",
    "Write a detailed incident postmortem and remediation plan assuming latency spiked 6x under 16 concurrent workers on the subsystem below.",
    "Propose a binary wire format and incremental migration plan to replace the JSON serialization hotspots in the code below.",
    "Design unit and property-based tests covering every failure path in the parser, pool allocator, and state-machine modules below.",
    "Analyze the locking and I/O batching behavior below; explain where head-of-line blocking occurs and write an improved implementation.",
    "Inspect the authentication, HMAC verification, and allowlist enforcement below for privilege escalation or replay risks, and patch every finding.",
    "Convert the synchronous polling loop below into an event-driven state machine with deterministic shutdown and bounded memory.",
    "Write a benchmark harness and analytical roofline model explaining which functions below are memory-bandwidth bound versus compute bound.",
    "Trace how cancellation mid-request interacts with resource cleanup below and write an idempotent teardown path.",
    "Propose a schema evolution and backward-compatible checkpoint loader for the persistence layer below.",
    "Explain how to partition the monolithic worker below into a read-only front door and an isolated execution daemon.",
    "Identify every unhandled partial-read, timeout, or UTF-8 boundary edge case in the streaming protocol code below and fix them.",
    "Produce a thorough code review covering correctness, observability metrics, structured logging, and operational runbook steps for the code below.",
]

# Target prompt token lengths for 16 agent-mix lanes spanning ~2K to ~30K tokens.
AGENT_TARGET_TOKENS = [
    2200, 3500, 5000, 6800, 8500, 10500, 12500, 14500,
    16500, 18500, 20500, 22500, 24500, 26500, 28500, 30000,
]


def _make_agent_context(lane_idx: int, target_tokens: int) -> str:
    """Deterministic, distinct, code-like context (~4 chars/token) unique per lane so prompt reuse doesn't skew."""
    target_chars = max(4000, int(target_tokens * 3.8))
    parts = [f"# Repository snapshot lane-{lane_idx:02d} (target ~{target_tokens} tokens)\n"]
    cur = len(parts[0])
    mod = 0
    while cur < target_chars:
        block = (
            f"\n## File: src/lane_{lane_idx:02d}/module_{mod:03d}.py\n"
            f"```python\n"
            f"class WorkerPool_{lane_idx:02d}_{mod:03d}:\n"
            f"    \"\"\"Manages shard {mod} for tenant lane {lane_idx} with bounded queue and cache eviction.\"\"\"\n"
            f"    def __init__(self, cap: int = {64 + (mod % 16) * 8}, headroom_mb: int = {256 + lane_idx * 16}):\n"
            f"        self.cap = cap\n"
            f"        self.headroom_mb = headroom_mb\n"
            f"        self.inflight = {{}}\n"
            f"        self.pending = []\n"
            f"        self.metrics = {{'submitted': 0, 'evicted': 0, 'retries': 0, 'oom': 0}}\n\n"
            f"    def admit(self, req_id: str, cost: int, deadline_ms: int) -> bool:\n"
            f"        if len(self.inflight) >= self.cap and not self._evict_idle(cost):\n"
            f"            self.pending.append((deadline_ms, req_id, cost))\n"
            f"            return False\n"
            f"        self.inflight[req_id] = {{'cost': cost, 'deadline': deadline_ms, 'state': 'active'}}\n"
            f"        self.metrics['submitted'] += 1\n"
            f"        return True\n\n"
            f"    def _evict_idle(self, need: int) -> bool:\n"
            f"        freed = 0\n"
            f"        for k in list(self.inflight):\n"
            f"            if self.inflight[k]['state'] == 'idle':\n"
            f"                freed += self.inflight.pop(k)['cost']\n"
            f"                self.metrics['evicted'] += 1\n"
            f"                if freed >= need:\n"
            f"                    return True\n"
            f"        return False\n"
            f"```\n"
        )
        parts.append(block)
        cur += len(block)
        mod += 1
    return "".join(parts)


def _select_lane_indices(n: int) -> list[int]:
    """Spread N lanes evenly across the 2K..30K distribution."""
    if n == 1:
        return [4]  # ~8.5K median-ish prompt
    if n >= len(AGENT_TARGET_TOKENS):
        return list(range(len(AGENT_TARGET_TOKENS)))
    step = (len(AGENT_TARGET_TOKENS) - 1) / (n - 1)
    return [round(i * step) for i in range(n)]


def build_requests(mode: str, n: int, run_idx: int, agent_max_tokens: int) -> list[dict]:
    reqs = []
    # Unique run tag prevents cross-run prompt cache reuse so every run measures true cold prefill+decode.
    nonce = f"[bench-run={run_idx} mode={mode} n={n}]"
    if mode == "short_agents":
        for i in range(n):
            prompt = f"{nonce} Lane {i+1}: {SHORT_PROMPTS[i % len(SHORT_PROMPTS)]}"
            reqs.append({
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "reasoning_effort": "low",
                "max_tokens": 400,
            })
    elif mode == "splash_comparable":
        for i in range(n):
            prompt = f"{nonce} {SPLASH_CODE_PROMPTS[i % len(SPLASH_CODE_PROMPTS)]}"
            reqs.append({
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "reasoning_effort": "off",
                "max_tokens": 128,
            })
    elif mode == "agent_mix":
        idxs = _select_lane_indices(n)
        for slot, idx in enumerate(idxs):
            ctx = _make_agent_context(idx + run_idx * 100, AGENT_TARGET_TOKENS[idx])
            task = AGENT_TASKS[slot % len(AGENT_TASKS)]
            reqs.append({
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are a senior systems engineer performing an in-depth technical review. "
                            "Think carefully and produce a complete, direct written analysis and code fixes "
                            "using the provided repository snapshot (do not call tools unless information is missing)."
                        ),
                    },
                    {"role": "user", "content": f"{nonce}\n\n{task}\n\n{ctx}"},
                ],
                "tools": TOOLS,
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 20,
                "reasoning_effort": "high",
                "max_tokens": agent_max_tokens,
            })
    else:
        raise ValueError(f"unknown mode: {mode}")
    return reqs


def send_one(base: str, model: str, key: str, payload: dict, timeout: int, batch_t0: float) -> dict:
    body = dict(payload, model=model, stream=True, stream_options={"include_usage": True})
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode("utf-8"), headers=headers)
    t_start = time.perf_counter()
    ttft = None
    t_first = None
    usage = None
    finish = None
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
                        if ttft is None:
                            t_first = time.perf_counter()
                            ttft = t_first - t_start
                    if ch.get("finish_reason"):
                        finish = ch["finish_reason"]
    except urllib.error.HTTPError as e:
        err = f"HTTP {e.code}: {e.read()[:300].decode('utf-8', 'replace')}"
    except Exception as e:  # noqa: BLE001
        err = f"{type(e).__name__}: {e}"
    t_end = time.perf_counter()
    wall = t_end - t_start
    comp = (usage or {}).get("completion_tokens") or chunks
    prompt_toks = (usage or {}).get("prompt_tokens") or 0
    decode_s = (t_end - t_first) if t_first is not None else 0.0
    per_req_tps = ((comp - 1) / decode_s) if (comp > 1 and decode_s > 0) else 0.0
    return {
        "ok": err is None and comp > 0,
        "error": err,
        "finish": finish,
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp,
        "ttft_s": ttft,
        "wall_s": wall,
        "t_first_rel": (t_first - batch_t0) if t_first is not None else None,
        "t_end_rel": t_end - batch_t0,
        "decode_s": decode_s,
        "per_req_tok_s": per_req_tps,
    }


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * (p / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def run_batch(base: str, model: str, key: str, mode: str, n: int, run_idx: int,
              timeout: int, agent_max_tokens: int) -> dict:
    payloads = build_requests(mode, n, run_idx, agent_max_tokens)
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
        futs = [ex.submit(send_one, base, model, key, p, timeout, t0) for p in payloads]
        rows = [f.result() for f in futs]
    t1 = time.perf_counter()
    wall_total = t1 - t0
    ok_rows = [r for r in rows if r["ok"]]
    total_comp = sum(r["completion_tokens"] for r in ok_rows)
    total_prompt = sum(r["prompt_tokens"] for r in ok_rows)
    ttfts = [r["ttft_s"] for r in ok_rows if r["ttft_s"] is not None]
    walls = [r["wall_s"] for r in ok_rows]
    per_tps = [r["per_req_tok_s"] for r in ok_rows if r["per_req_tok_s"] > 0]
    first_rel = min((r["t_first_rel"] for r in ok_rows if r["t_first_rel"] is not None), default=0.0)
    last_rel = max((r["t_end_rel"] for r in ok_rows), default=wall_total)
    decode_win = max(1e-6, last_rel - first_rel)
    return {
        "mode": mode,
        "concurrent": n,
        "run": run_idx,
        "done": len(ok_rows),
        "errors": [r["error"] for r in rows if r["error"]],
        "prompt_tokens_total": total_prompt,
        "completion_tokens_total": total_comp,
        "wall_total_s": round(wall_total, 3),
        "server_total_tok_s": round(total_comp / max(1e-6, wall_total), 2),
        "decode_window_tok_s": round(total_comp / decode_win, 2),
        "per_request_tok_s_median": round(statistics.median(per_tps), 2) if per_tps else 0.0,
        "ttft_p50_s": round(pct(ttfts, 50), 3),
        "ttft_p95_s": round(pct(ttfts, 95), 3),
        "wall_p50_s": round(pct(walls, 50), 3),
        "wall_max_s": round(max(walls), 3) if walls else 0.0,
        "requests": rows,
    }


def main():
    ap = argparse.ArgumentParser(description="Nuemac concurrency sweep benchmark")
    ap.add_argument("--base", default="http://127.0.0.1:8421")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--api-key-env", default="NUEMAC_API_KEY")
    ap.add_argument("--modes", default="splash_comparable,short_agents,agent_mix",
                    help="Comma-separated modes: splash_comparable,short_agents,agent_mix")
    ap.add_argument("--lanes", default="1,2,4,8,12,16",
                    help="Comma-separated concurrency levels for short_agents and agent_mix")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--agent-max-tokens", type=int, default=1500)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--out-jsonl", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    key = os.environ.get(args.api_key_env, "")
    base = args.base.rstrip("/")
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    lanes = [int(x.strip()) for x in args.lanes.split(",") if x.strip()]

    os.makedirs(os.path.dirname(os.path.abspath(args.out_jsonl)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)

    # Warmup 1 tiny request
    print(f"[{time.strftime('%H:%M:%S')}] Warming up {base} ({args.model})...", flush=True)
    w = send_one(base, args.model, key, {
        "messages": [{"role": "user", "content": "Say ok."}],
        "temperature": 0.0, "reasoning_effort": "off", "max_tokens": 8,
    }, 120, time.perf_counter())
    if not w["ok"]:
        print(f"Warmup failed: {w['error']}", file=sys.stderr)
        sys.exit(1)

    all_runs = []
    summary = {"base": base, "model": args.model, "runs": args.runs, "modes": {}}

    for mode in modes:
        mode_lanes = [1] if mode == "splash_comparable" else lanes
        summary["modes"][mode] = {}
        for n in mode_lanes:
            batch_runs = []
            if mode == "splash_comparable":
                # Run all 5 prompts sequentially per repetition, report median per-request decode tok/s
                for r_idx in range(args.runs):
                    t0 = time.perf_counter()
                    prompt_rows = []
                    for p_i, p_text in enumerate(SPLASH_CODE_PROMPTS):
                        res = send_one(base, args.model, key, {
                            "messages": [{"role": "user", "content": f"[run={r_idx}-{p_i}] {p_text}"}],
                            "temperature": 0.0, "reasoning_effort": "off", "max_tokens": 128,
                        }, args.timeout, t0)
                        prompt_rows.append(res)
                    ok = [x for x in prompt_rows if x["ok"]]
                    comp = sum(x["completion_tokens"] for x in ok)
                    dec_s = sum(x["decode_s"] for x in ok)
                    rec = {
                        "mode": mode, "concurrent": 1, "run": r_idx, "done": len(ok),
                        "completion_tokens_total": comp,
                        "server_total_tok_s": round(comp / max(1e-6, sum(x["wall_s"] for x in ok)), 2),
                        "decode_window_tok_s": round((comp - len(ok)) / max(1e-6, dec_s), 2),
                        "per_request_tok_s_median": round(statistics.median([x["per_req_tok_s"] for x in ok]), 2) if ok else 0.0,
                        "ttft_p50_s": round(pct([x["ttft_s"] for x in ok if x["ttft_s"] is not None], 50), 3),
                        "ttft_p95_s": round(pct([x["ttft_s"] for x in ok if x["ttft_s"] is not None], 95), 3),
                        "wall_p50_s": round(pct([x["wall_s"] for x in ok], 50), 3),
                        "wall_max_s": round(max((x["wall_s"] for x in ok), default=0.0), 3),
                        "errors": [x["error"] for x in prompt_rows if x["error"]],
                        "requests": prompt_rows,
                    }
                    batch_runs.append(rec)
                    all_runs.append(rec)
                    with open(args.out_jsonl, "a", encoding="utf-8") as f:
                        f.write(json.dumps({k: v for k, v in rec.items() if k != "requests"}) + "\n")
                    print(f"[{time.strftime('%H:%M:%S')}] {mode} N=1 run={r_idx+1}/{args.runs}: "
                          f"decode={rec['decode_window_tok_s']} tok/s, total={rec['server_total_tok_s']} tok/s, "
                          f"ttft_p50={rec['ttft_p50_s']}s ({rec['done']}/5)", flush=True)
            else:
                for r_idx in range(args.runs):
                    rec = run_batch(base, args.model, key, mode, n, r_idx, args.timeout, args.agent_max_tokens)
                    batch_runs.append(rec)
                    all_runs.append(rec)
                    with open(args.out_jsonl, "a", encoding="utf-8") as f:
                        f.write(json.dumps({k: v for k, v in rec.items() if k != "requests"}) + "\n")
                    print(f"[{time.strftime('%H:%M:%S')}] {mode} N={n:2d} run={r_idx+1}/{args.runs}: "
                          f"total={rec['server_total_tok_s']:6.1f} tok/s, dec_win={rec['decode_window_tok_s']:6.1f}, "
                          f"per_req={rec['per_request_tok_s_median']:5.1f}, ttft_p50={rec['ttft_p50_s']:5.2f}s, "
                          f"ttft_p95={rec['ttft_p95_s']:5.2f}s, wall_max={rec['wall_max_s']:5.1f}s "
                          f"({rec['done']}/{n})", flush=True)

            summary["modes"][mode][str(n)] = {
                "server_total_tok_s": round(statistics.median([r["server_total_tok_s"] for r in batch_runs]), 2),
                "decode_window_tok_s": round(statistics.median([r["decode_window_tok_s"] for r in batch_runs]), 2),
                "per_request_tok_s": round(statistics.median([r["per_request_tok_s_median"] for r in batch_runs]), 2),
                "ttft_p50_s": round(statistics.median([r["ttft_p50_s"] for r in batch_runs]), 3),
                "ttft_p95_s": round(statistics.median([r["ttft_p95_s"] for r in batch_runs]), 3),
                "wall_p50_s": round(statistics.median([r["wall_p50_s"] for r in batch_runs]), 3),
                "wall_max_s": round(statistics.median([r["wall_max_s"] for r in batch_runs]), 3),
                "completion_tokens_median": int(statistics.median([r["completion_tokens_total"] for r in batch_runs])),
                "prompt_tokens_median": int(statistics.median([r.get("prompt_tokens_total", 0) for r in batch_runs])),
                "errors": sum(len(r["errors"]) for r in batch_runs),
            }
            with open(args.out_json, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)

    print(f"\nSaved summary -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
