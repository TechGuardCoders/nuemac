#!/usr/bin/env python3
"""Studio Turbo v2 A/B Benchmark & Quality Gate Harness.

Measures in one reproducible JSON report:
  1. 12/12 Known-Answer QA (bench/questions.txt)
  2. Concurrency sweep: N = 1, 4, 8, 16, 24, 32 (400 tok, T=0, effort=low, 2 runs)
  3. Cold prefill solo (4K, 16K) + Cold prefill UNDER LOAD (16K prompt while 4 streams decode)
  4. Shared-prefix burst (8 agents x 3.2K system prompt) + 6-agent multi-turn TTFT
  5. Live /status telemetry snapshot
"""
import argparse
import concurrent.futures
import json
import os
import statistics
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from studio_turbo_bench import PROMPTS_32, _make_shared_system, run_concurrent, send_one  # noqa: E402


def run_qa(base, key, model, questions_path):
    passed, total, details = 0, 0, []
    with open(questions_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            sep = "\t" if "\t" in line else ("|" if "|" in line else None)
            if sep is None:
                continue
            q, expected = line.split(sep, 1)
            total += 1
            r = send_one(base, key, model, {
                "messages": [{"role": "user", "content": q}],
                "temperature": 0.0,
                "reasoning_effort": "low",
                "max_tokens": 256,
            })
            ok = r["ok"] and any(tok.strip().lower() in r["text"].lower() for tok in expected.split("|"))
            if ok:
                passed += 1
            details.append({"q": q[:50], "expected": expected, "ok": ok, "got": r["text"][:80], "err": r["err"]})
    return {"passed": passed, "total": total, "details": details}


def make_long_prompt(target_tokens, salt="alpha"):
    unit = (
        f"Log entry [{salt}] subsystem=scheduler node=studio2 metric=bandwidth_gbps value=546 "
        "status=nominal detail=verifying_chunked_prefill_throughput_and_sparse_indexer_recall. "
    )
    reps = max(20, target_tokens // 24)
    return "\n".join(f"[{i:05d}] {unit}" for i in range(reps)) + "\nSummarize the status word in one word."


def bench_prefill_under_load(base, key, model):
    # 1. Solo cold 4K & 16K prefill
    solo = {}
    for target in (4000, 16000):
        prompt = make_long_prompt(target, salt=f"solo{target}_{int(time.time())}")
        r = send_one(base, key, model, {
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "reasoning_effort": "off",
            "max_tokens": 16,
        })
        pf_tps = round(r["prompt"] / max(1e-3, r["ttft_s"]), 1) if (r["ok"] and r["ttft_s"]) else 0.0
        solo[str(target)] = {
            "ok": r["ok"], "prompt_tokens": r["prompt"],
            "ttft_s": round(r["ttft_s"] or 0.0, 3), "prefill_tok_s": pf_tps, "err": r["err"],
        }

    # 2. Cold 16K prefill WHILE 4 concurrent decoders are actively generating 300 tokens
    load_prompt = make_long_prompt(16000, salt=f"underload_{int(time.time())}")
    dec_payloads = [
        {"messages": [{"role": "user", "content": PROMPTS_32[i]}],
         "temperature": 0.0, "reasoning_effort": "off", "max_tokens": 300}
        for i in range(4)
    ]
    long_payload = {
        "messages": [{"role": "user", "content": load_prompt}],
        "temperature": 0.0, "reasoning_effort": "off", "max_tokens": 16,
    }
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
        dec_futs = [ex.submit(send_one, base, key, model, p) for p in dec_payloads]
        time.sleep(0.5)  # let decoders enter active decode loop
        pf_fut = ex.submit(send_one, base, key, model, long_payload)
        pf_res = pf_fut.result()
        dec_res = [f.result() for f in dec_futs]
    pf_load_tps = round(pf_res["prompt"] / max(1e-3, pf_res["ttft_s"]), 1) if (pf_res["ok"] and pf_res["ttft_s"]) else 0.0
    return {
        "solo": solo,
        "under_4_decoders_16k": {
            "ok": pf_res["ok"],
            "prompt_tokens": pf_res["prompt"],
            "ttft_s": round(pf_res["ttft_s"] or 0.0, 3),
            "prefill_tok_s": pf_load_tps,
            "decoders_ok": sum(1 for r in dec_res if r["ok"]),
            "err": pf_res["err"],
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--base", default="http://127.0.0.1:8421")
    ap.add_argument("--key", default="")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--lanes", default="1,4,8,16,24,32")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--questions", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "questions.txt"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    # Warmup
    w = send_one(args.base, args.key, args.model, {
        "messages": [{"role": "user", "content": "Say ok."}],
        "temperature": 0.0, "reasoning_effort": "off", "max_tokens": 8,
    })
    assert w["ok"], f"warmup failed: {w['err']}"

    out = {"label": args.label, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    print(f"=== [{args.label}] 1. QA (12 questions) ===", flush=True)
    out["qa"] = run_qa(args.base, args.key, args.model, args.questions)
    print(f"  QA: {out['qa']['passed']}/{out['qa']['total']}", flush=True)

    print(f"=== [{args.label}] 2. Concurrency sweep ({args.lanes}) ===", flush=True)
    lanes = [int(x) for x in args.lanes.split(",") if x.strip()]
    out["batch_sweep"] = {}
    for n in lanes:
        runs = []
        for _ in range(args.reps):
            payloads = [
                {"messages": [{"role": "user", "content": PROMPTS_32[i % len(PROMPTS_32)]}],
                 "temperature": 0.0, "reasoning_effort": "low", "max_tokens": 400}
                for i in range(n)
            ]
            runs.append(run_concurrent(args.base, args.key, args.model, payloads))
        out["batch_sweep"][str(n)] = {
            "total_tok_s": round(statistics.median(r["total_tok_s"] for r in runs), 1),
            "decode_tok_s": round(statistics.median(r["decode_tok_s"] for r in runs), 1),
            "ttft_p50_s": round(statistics.median(r["ttft_p50_s"] for r in runs), 3),
            "ttft_p95_s": round(statistics.median(r["ttft_p95_s"] for r in runs), 3),
            "errors": sum(len(r["errors"]) for r in runs),
            "runs": runs,
        }
        s = out["batch_sweep"][str(n)]
        print(f"  N={n:2d}: decode={s['decode_tok_s']:6.1f} tok/s  total={s['total_tok_s']:6.1f}  ttft_p50={s['ttft_p50_s']:.3f}s  ttft_p95={s['ttft_p95_s']:.3f}s  err={s['errors']}", flush=True)

    print(f"=== [{args.label}] 3. Cold prefill solo + under 4 decoders ===", flush=True)
    out["prefill"] = bench_prefill_under_load(args.base, args.key, args.model)
    print(" ", json.dumps(out["prefill"]), flush=True)

    print(f"=== [{args.label}] 4. Shared-prefix burst (8 agents x 3.2K) ===", flush=True)
    sys_txt = _make_shared_system(3200)
    prime = send_one(args.base, args.key, args.model, {
        "messages": [{"role": "system", "content": sys_txt}, {"role": "user", "content": "Acknowledge with OK."}],
        "temperature": 0.0, "reasoning_effort": "low", "max_tokens": 8,
    })
    burst_payloads = [
        {"messages": [{"role": "system", "content": sys_txt},
                      {"role": "user", "content": f"Agent #{i}: {PROMPTS_32[i]}"}],
         "temperature": 0.0, "reasoning_effort": "low", "max_tokens": 128}
        for i in range(8)
    ]
    burst = run_concurrent(args.base, args.key, args.model, burst_payloads)
    burst["prime_ttft_s"] = round(prime["ttft_s"] or 0.0, 3)
    out["shared_prefix_burst"] = burst
    print(f"  burst: hit={burst['cache_hit_pct']}%  ttft_p50={burst['ttft_p50_s']}s  ttft_p95={burst['ttft_p95_s']}s  decode={burst['decode_tok_s']} tok/s", flush=True)

    print(f"=== [{args.label}] 5. Solo code speed (5 code prompts, T=0, effort=off, 256 tok) ===", flush=True)
    code_prompts = [
        "Write a complete Python implementation of a thread-safe LRU cache with TTL expiration and unit tests. Output code only.",
        "Write a complete Python implementation of Myers diff algorithm returning unified diff hunks. Output code only.",
        "Write a complete Python async token-bucket rate limiter supporting burst capacity and per-key limits. Output code only.",
        "Write a complete Python consistent hashing ring with virtual nodes and bounded load. Output code only.",
        "Write a complete Python streaming JSON tokenizer handling partial UTF-8 chunks. Output code only.",
    ]
    code_runs = []
    for cp in code_prompts:
        r = send_one(args.base, args.key, args.model, {
            "messages": [{"role": "user", "content": cp}],
            "temperature": 0.0, "reasoning_effort": "off", "max_tokens": 256,
        })
        dec_s = max(1e-3, r["wall_s"] - (r["ttft_s"] or 0.0))
        code_runs.append({
            "ok": r["ok"], "comp": r["comp"], "ttft_s": round(r["ttft_s"] or 0.0, 3),
            "decode_tok_s": round(r["comp"] / dec_s, 1) if r["ok"] else 0.0,
        })
    out["solo_code"] = {
        "median_decode_tok_s": round(statistics.median(x["decode_tok_s"] for x in code_runs), 1),
        "runs": code_runs,
    }
    print(f"  solo_code median: {out['solo_code']['median_decode_tok_s']} tok/s", flush=True)

    # /status snapshot
    try:
        req = urllib.request.Request(args.base + "/status",
                                     headers={"Authorization": f"Bearer {args.key}"} if args.key else {})
        with urllib.request.urlopen(req, timeout=10) as resp:
            out["status"] = json.loads(resp.read().decode())
    except Exception:
        out["status"] = None

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"SAVED: {args.out}", flush=True)


if __name__ == "__main__":
    main()
