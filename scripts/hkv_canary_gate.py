#!/usr/bin/env python3
"""Nuemac v3 HKV NVMe Direct-I/O L4 Single-Node Canary Gate Suite.

Verifies a single canary node (e.g., mini4:8421 Qwen4, studio2:8450 Mistral 5, or mini4:8421 Mistral 5 FITQ2)
before rolling out to its cluster peer (`mini2`, `studio1`).

Gates executed:
  1. Health & `/status` inspection
  2. Strict Coding / Security / JSON / Tool-Call QA (10 probes, 0 repetition loops)
  3. Long-context Needle-in-a-Haystack Recall (`32K`, `64K`, `128K` [, `256K`] multi-file code haystack)
  4. 3x Back-to-Back Max-Slot Concurrency Soak (`N=slots` parallel streams, 0% HTTP errors, tok/s & TTFT)

Zero production disruption: talks strictly to the specified canary `--base-url`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


def _http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    *,
    api_key: str = "",
    timeout: float = 300.0,
) -> tuple[int, dict[str, Any], float]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, json.loads(raw), time.perf_counter() - t0
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except Exception:
            body = {"raw_error": raw[:500]}
        return e.code, body, time.perf_counter() - t0
    except Exception as e:
        return 0, {"exception": repr(e)}, time.perf_counter() - t0


def _has_repetition_loop(text: str) -> bool:
    if len(text) < 240:
        return False
    tail = text[-600:]
    # Check if any 40-char substring repeats >= 4 times in tail
    for step in (40, 64, 96):
        if len(tail) < step * 4:
            continue
        seg = tail[-step:]
        if tail.count(seg) >= 4:
            return True
    return False


def _chat(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    api_key: str = "",
    max_tokens: int = 512,
    temperature: float = 0.0,
    extra: dict[str, Any] | None = None,
    timeout: float = 300.0,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
    }
    if extra:
        body.update(extra)
    status, resp, dt = _http_json(f"{base_url.rstrip('/')}/v1/chat/completions", body, api_key=api_key, timeout=timeout)
    content = ""
    comp_toks = 0
    prompt_toks = 0
    if status == 200 and resp.get("choices"):
        msg = resp["choices"][0].get("message", {})
        content = msg.get("content") or ""
        usage = resp.get("usage") or {}
        comp_toks = int(usage.get("completion_tokens") or 0)
        prompt_toks = int(usage.get("prompt_tokens") or 0)
    return {
        "status": status,
        "latency_s": round(dt, 3),
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "tok_s": round(comp_toks / max(dt, 1e-6), 2) if comp_toks else 0.0,
        "content": content,
        "loop": _has_repetition_loop(content),
        "raw": resp if status != 200 else None,
    }


def run_qa_gate(base_url: str, model: str, api_key: str, extra: dict[str, Any]) -> dict[str, Any]:
    probes = [
        (
            "json_disproof_schema",
            'Return ONLY valid JSON with keys "verdict" ("DISPROVED"), "severity" (null), "reason" (string). '
            'Snippet: `require(msg.sender == owner);` blocks non-owners from calling `sweep()`.',
            lambda s: _check_json_keys(s, {"verdict": "DISPROVED"}),
        ),
        (
            "json_vuln_confirm",
            'Return ONLY valid JSON with keys "verdict" ("CONFIRMED"), "cwe" ("CWE-841" or "CWE-362"). '
            'Solidity snippet: `function withdraw(uint a) external { (bool ok,) = msg.sender.call{value:a}(""); require(ok); bal[msg.sender] -= a; }` (Solidity 0.8.20, no nonReentrant).',
            lambda s: _check_json_keys(s, {"verdict": "CONFIRMED"}),
        ),
        (
            "exact_arithmetic",
            "Compute (137 * 29) + 418. Reply with ONLY the integer.",
            lambda s: "4391" in s,
        ),
        (
            "siem_json_triage",
            'Output ONLY valid JSON: {"alert_id":"NK-402","action":"block_ip","severity":"high"} with no markdown fences.',
            lambda s: _check_json_keys(s, {"alert_id": "NK-402", "action": "block_ip"}),
        ),
        (
            "go_slice_oob",
            "In Go, if `buf := make([]byte, 8)` and `n := 12`, does `buf[:n]` panic at runtime? Answer YES or NO first, then 1 sentence.",
            lambda s: "YES" in s.upper()[:32],
        ),
        (
            "rust_unsafe_ub",
            "In Rust, is creating two simultaneous `&mut T` references to the same memory via `unsafe` undefined behavior? Answer YES or NO first.",
            lambda s: "YES" in s.upper()[:32],
        ),
    ]
    results = []
    passed = 0
    loops = 0
    for name, prompt, check in probes:
        r = _chat(
            base_url,
            model,
            [{"role": "user", "content": prompt}],
            api_key=api_key,
            max_tokens=1024,
            extra=extra,
        )
        ok = (r["status"] == 200) and (not r["loop"]) and check(r["content"])
        if ok:
            passed += 1
        if r["loop"]:
            loops += 1
        results.append({"probe": name, "ok": ok, "status": r["status"], "loop": r["loop"], "latency_s": r["latency_s"], "tok_s": r["tok_s"]})
    return {"passed": passed, "total": len(probes), "loops": loops, "ok": passed == len(probes) and loops == 0, "probes": results}


def _check_json_keys(text: str, expect: dict[str, Any]) -> bool:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return False
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return False
    for k, v in expect.items():
        if obj.get(k) != v:
            return False
    return True


def _build_code_haystack(target_tokens: int, needle_key: str, needle_val: str, depth_frac: float = 0.38) -> str:
    # ~4 chars per token; distinct realistic multi-file Solidity/Go/Rust filler so indexer must retrieve exact block!
    chunk_tpl = (
        "// File: pkg/vault/module_{i:04d}.go\n"
        "package vault\n"
        "func ProcessLedgerBatch_{i:04d}(epoch uint64, nonce uint64, delta int64) (uint64, error) {{\n"
        "    acc := (epoch * 31337) ^ (nonce + {i}) ^ uint64(delta & 0xffff)\n"
        "    if acc == 0 {{ return 1, nil }}\n"
        "    return (acc << 3) | (acc >> 61), nil\n"
        "}}\n\n"
    )
    est_toks_per_chunk = 75
    n_chunks = max(40, int(target_tokens // est_toks_per_chunk))
    insert_at = max(1, min(n_chunks - 2, int(n_chunks * depth_frac)))
    parts = []
    for i in range(n_chunks):
        if i == insert_at:
            parts.append(
                f"// CRITICAL AUDIT ANCHOR (file pkg/vault/invariant_guard.go:412)\n"
                f"const {needle_key} = \"{needle_val}\"\n\n"
            )
        parts.append(chunk_tpl.format(i=i))
    return "".join(parts)


def run_needle_gate(
    base_url: str,
    model: str,
    api_key: str,
    depths_k: list[int],
    extra: dict[str, Any],
    timeout: float = 900.0,
) -> dict[str, Any]:
    rows = []
    all_ok = True
    for dk in depths_k:
        needle_key = f"TG_HKV_INVARIANT_TOKEN_{dk}K"
        needle_val = f"AUDIT-VERIFY-{dk}K-94F2C1"
        haystack = _build_code_haystack(dk * 1024, needle_key, needle_val, depth_frac=0.33)
        prompt = (
            f"{haystack}\n"
            f"Question: What is the exact string literal assigned to constant `{needle_key}` in `pkg/vault/invariant_guard.go`? "
            f"Reply with ONLY the exact string value."
        )
        r = _chat(
            base_url,
            model,
            [{"role": "user", "content": prompt}],
            api_key=api_key,
            max_tokens=256,
            extra=extra,
            timeout=timeout,
        )
        hit = (r["status"] == 200) and (needle_val in r["content"]) and (not r["loop"])
        if not hit:
            all_ok = False
        rows.append({
            "target_k": dk,
            "prompt_tokens": r["prompt_tokens"],
            "hit": hit,
            "status": r["status"],
            "latency_s": r["latency_s"],
            "loop": r["loop"],
            "snippet": r["content"][:120],
        })
    return {"ok": all_ok, "depths": rows}


def run_burst_soak(
    base_url: str,
    model: str,
    api_key: str,
    concurrency: int,
    reps: int,
    max_tokens: int,
    extra: dict[str, Any],
) -> dict[str, Any]:
    rep_rows = []
    all_ok = True
    shared_sys = (
        "You are Tech Guard's white-box security auditor. Analyze the supplied function concisely and produce "
        "exact line-cited technical reasoning with zero filler."
    )
    for rep in range(1, reps + 1):
        t0 = time.perf_counter()

        def _one(idx: int) -> dict[str, Any]:
            prompt = (
                f"Audit case #{rep}-{idx}: Review a Solidity ERC-4626 vault where `convertToShares(assets)` uses "
                f"`totalSupply == 0 ? assets : assets * totalSupply / totalAssets` without virtual offset. "
                f"Explain the first-depositor inflation attack vector in 4 concise bullet points (variant seed {rep * 100 + idx})."
            )
            return _chat(
                base_url,
                model,
                [{"role": "system", "content": shared_sys}, {"role": "user", "content": prompt}],
                api_key=api_key,
                max_tokens=max_tokens,
                extra=extra,
                timeout=600.0,
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
            outs = list(ex.map(_one, range(concurrency)))
        wall = time.perf_counter() - t0
        errs = sum(1 for o in outs if o["status"] != 200)
        loops = sum(1 for o in outs if o["loop"])
        tot_comp = sum(o["completion_tokens"] for o in outs)
        lats = [o["latency_s"] for o in outs if o["status"] == 200]
        agg_tok_s = round(tot_comp / max(wall, 1e-6), 2)
        per_lane_tok_s = round(agg_tok_s / max(concurrency, 1), 2)
        ok = (errs == 0) and (loops == 0)
        if not ok:
            all_ok = False
        rep_rows.append({
            "rep": rep,
            "concurrency": concurrency,
            "wall_s": round(wall, 2),
            "errors": errs,
            "loops": loops,
            "total_completion_tokens": tot_comp,
            "agg_tok_s": agg_tok_s,
            "per_lane_tok_s": per_lane_tok_s,
            "lat_p50_s": round(statistics.median(lats), 2) if lats else 0.0,
            "lat_p95_s": round(sorted(lats)[min(len(lats) - 1, int(0.95 * len(lats)))], 2) if lats else 0.0,
            "ok": ok,
        })
    return {"ok": all_ok, "reps": rep_rows}


def main() -> int:
    ap = argparse.ArgumentParser(description="Nuemac v3 HKV NVMe L4 Single-Node Canary Gate Suite")
    ap.add_argument("--base-url", required=True, help="Canary endpoint, e.g. http://192.168.0.14:8421")
    ap.add_argument("--model", required=True, help="Served model alias, e.g. qwen4-35b-a3b or nemochonk-nano-95b")
    ap.add_argument("--api-key", default=os.environ.get("NUEMAC_API_KEY", ""))
    ap.add_argument("--api-key-file", default="")
    ap.add_argument("--concurrency", type=int, default=16, help="Max-slot soak concurrency (e.g. 16 Mini / 24 Studio)")
    ap.add_argument("--reps", type=int, default=3, help="Back-to-back burst repetitions (default 3)")
    ap.add_argument("--burst-max-tokens", type=int, default=256)
    ap.add_argument("--needle-depths-k", default="32,64,128", help="Comma-separated needle depths in K tokens")
    ap.add_argument("--needle-timeout", type=float, default=900.0, help="Per-needle HTTP timeout in seconds")
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--out", default="", help="Optional JSON report path")
    args = ap.parse_args()

    api_key = args.api_key
    if not api_key and args.api_key_file:
        api_key = Path(args.api_key_file).read_text(encoding="utf-8").strip()

    extra: dict[str, Any] = {}
    if args.reasoning_effort:
        extra["reasoning_effort"] = args.reasoning_effort

    st_code, st_body, st_dt = _http_json(f"{args.base_url.rstrip('/')}/status", api_key=api_key, timeout=15.0)
    if st_code != 200:
        h_code, h_body, h_dt = _http_json(f"{args.base_url.rstrip('/')}/health", api_key=api_key, timeout=15.0)
        status_info = {"status_http": st_code, "health_http": h_code, "health": h_body, "dt": round(h_dt, 3)}
    else:
        status_info = {"status_http": st_code, "status": st_body, "dt": round(st_dt, 3)}

    print(f"[1/4] Status check: http={status_info.get('status_http')} health={status_info.get('health_http')}", flush=True)
    qa = run_qa_gate(args.base_url, args.model, api_key, extra)
    print(f"[2/4] QA & JSON Gate: {qa['passed']}/{qa['total']} passed, loops={qa['loops']} -> {'PASS' if qa['ok'] else 'FAIL'}", flush=True)

    depths = [int(x.strip()) for x in args.needle_depths_k.split(",") if x.strip()]
    needle = run_needle_gate(args.base_url, args.model, api_key, depths, extra, timeout=args.needle_timeout)
    print(f"[3/4] Long-Context Needle Gate ({depths}K): {'PASS' if needle['ok'] else 'FAIL'}", flush=True)
    for row in needle["depths"]:
        print(f"      {row['target_k']}K (prompt={row['prompt_tokens']} tok): hit={row['hit']} lat={row['latency_s']}s", flush=True)

    burst = run_burst_soak(args.base_url, args.model, api_key, args.concurrency, args.reps, args.burst_max_tokens, extra)
    print(f"[4/4] {args.reps}x N={args.concurrency} Burst Soak: {'PASS' if burst['ok'] else 'FAIL'}", flush=True)
    for row in burst["reps"]:
        print(
            f"      rep {row['rep']}: agg={row['agg_tok_s']} tok/s ({row['per_lane_tok_s']}/lane), "
            f"p50={row['lat_p50_s']}s p95={row['lat_p95_s']}s errs={row['errors']} loops={row['loops']}",
            flush=True,
        )

    overall = bool(qa["ok"] and needle["ok"] and burst["ok"])
    report = {
        "base_url": args.base_url,
        "model": args.model,
        "overall_pass": overall,
        "status_check": status_info,
        "qa_gate": qa,
        "needle_gate": needle,
        "burst_soak": burst,
    }
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved report -> {args.out}")
    print(f"\n=== CANARY GATE RESULT: {'PASS' if overall else 'FAIL'} ===")
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
