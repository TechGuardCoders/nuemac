#!/usr/bin/env python3
"""Apples-to-apples Inkling 2 benchmark for 16 GB M4 & 24 GB M4 Pro Mac minis.

Measures:
  1. Concurrency sweep (N = 1, 2, 4[, 8]) — 200-token replies
  2. Shared-prefix burst (4 agents x ~6K shared prompt)
  3. Multi-turn interleaved agents (4 agents x ~4.5K context, Turn 1 -> Turn 2)
  4. Long-context prefill + decode + needle recall (32K, and optional deep target)
  5. 12 known-answer QA check
"""
import argparse
import concurrent.futures
import json
import os
import statistics
import time
import urllib.request

WORDS = (
    "the a of and to in that is was for on with as by at from it an be this are or which one had not but have all "
    "were when we there can more if out so said what up its about into than them only other new some could time these "
    "two may then do first any my now such like our over man me even most made after also did many before must through "
    "back years where much your way well down should because each just those people how too little state good very make "
    "world still own see men work long get here between both life being under never day same another know while last"
).split()


def filler(n_words, seed):
    out = []
    x = (seed * 1103515245 + 12345) & 0x7FFFFFFF
    m = len(WORDS)
    for i in range(n_words):
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
        w = WORDS[x % m]
        out.append(w + (". " if (i + 1) % 14 == 0 else " "))
    return "".join(out)


def post_json(url, payload, timeout=1800):
    body = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read())
    return data, time.perf_counter() - t0


def stream_chat(base, messages, max_tokens=200, temperature=0.0, seed=7, cache_prompt=False, extra=None):
    payload = {
        "model": "inkling-2-mini",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": True,
        "cache_prompt": cache_prompt,
        "reasoning_effort": "low",
    }
    if extra:
        payload.update(extra)
    body = json.dumps(payload).encode()
    req = urllib.request.Request(
        f"{base}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"}
    )
    t0 = time.perf_counter()
    ttft = None
    chunks = 0
    text = []
    usage = {}
    timings = {}
    with urllib.request.urlopen(req, timeout=1800) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            s = line[6:]
            if s == "[DONE]":
                break
            d = json.loads(s)
            if "usage" in d and d["usage"]:
                usage = d["usage"]
            if "timings" in d and d["timings"]:
                timings = d["timings"]
            ch = d.get("choices") or []
            if ch:
                delta = ch[0].get("delta") or {}
                tok = delta.get("content") or delta.get("reasoning_content") or ""
                if tok:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    chunks += 1
                    if delta.get("content"):
                        text.append(delta["content"])
    wall = time.perf_counter() - t0
    if ttft is None:
        ttft = wall
    comp = int(usage.get("completion_tokens") or chunks)
    ptok = int(usage.get("prompt_tokens") or 0)
    cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    return {
        "ttft_s": ttft,
        "wall_s": wall,
        "tokens": comp,
        "prompt_tokens": ptok,
        "cached_tokens": cached,
        "text": "".join(text),
        "timings": timings,
    }


def run_batch(base, n, max_tokens=200):
    prompts = [
        f"Request {i} (seed {1000 + i}): Write a concise technical overview of topic #{i} covering memory hierarchy, caching, and scheduling."
        for i in range(n)
    ]
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
        futs = [
            ex.submit(
                stream_chat,
                base,
                [{"role": "user", "content": p}],
                max_tokens,
                0.7,
                100 + i,
                False,
                {"ignore_eos": True},
            )
            for i, p in enumerate(prompts)
        ]
        res = [f.result() for f in futs]
    wall = time.perf_counter() - t0
    tot_toks = sum(r["tokens"] for r in res)
    ttfts = sorted(r["ttft_s"] for r in res)
    first_tok = min(r["ttft_s"] for r in res)
    dec_wall = max(1e-6, wall - first_tok)
    return {
        "n": n,
        "tokens": tot_toks,
        "wall_s": round(wall, 3),
        "total_tok_s": round(tot_toks / wall, 2),
        "decode_tok_s": round(tot_toks / dec_wall, 2),
        "ttft_p50_s": round(statistics.median(ttfts), 3),
        "ttft_p95_s": round(ttfts[min(len(ttfts) - 1, int(0.95 * len(ttfts)))], 3),
    }


def run_shared_burst(base, n=4, shared_words=3800, max_tokens=96):
    sys_prompt = "You are a systems engineering assistant. Reference architecture notes:\n" + filler(shared_words, 777)
    # Prime first
    prime = stream_chat(
        base,
        [{"role": "system", "content": sys_prompt}, {"role": "user", "content": "Acknowledge readiness in 10 words."}],
        max_tokens=24,
        temperature=0.0,
        seed=1,
        cache_prompt=True,
    )
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
        futs = [
            ex.submit(
                stream_chat,
                base,
                [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": f"Agent {i}: summarize priority item #{i} in 4 bullet points."},
                ],
                max_tokens,
                0.7,
                200 + i,
                True,
                {"ignore_eos": True},
            )
            for i in range(n)
        ]
        res = [f.result() for f in futs]
    wall = time.perf_counter() - t0
    ttfts = sorted(r["ttft_s"] for r in res)
    ptoks = sum(r["prompt_tokens"] for r in res)
    cached = sum(r["cached_tokens"] for r in res)
    tot_toks = sum(r["tokens"] for r in res)
    return {
        "n": n,
        "prime_ttft_s": round(prime["ttft_s"], 3),
        "wall_s": round(wall, 3),
        "total_tok_s": round(tot_toks / wall, 2),
        "ttft_p50_s": round(statistics.median(ttfts), 3),
        "ttft_p95_s": round(ttfts[min(len(ttfts) - 1, int(0.95 * len(ttfts)))], 3),
        "prompt_tokens": ptoks,
        "cached_tokens": cached,
        "cache_hit_pct": round(100.0 * cached / max(1, ptoks), 1),
    }


def run_multi_turn(base, n_agents=4, ctx_words=2800):
    """4 independent agents take Turn 1 in sequence (exceeding keep=2 on 16GB / keep=1 on 24GB!), then Turn 2."""
    convs = []
    t1_ttfts = []
    for i in range(n_agents):
        sys_p = f"Agent session {i} unique codebase context:\n" + filler(ctx_words, 500 + i)
        msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": f"Confirm context {i} in one sentence."}]
        r = stream_chat(base, msgs, max_tokens=32, temperature=0.0, seed=10 + i, cache_prompt=True)
        t1_ttfts.append(r["ttft_s"])
        msgs.append({"role": "assistant", "content": r["text"] or "Confirmed."})
        msgs.append({"role": "user", "content": f"Now give a 1-sentence follow-up for session {i}."})
        convs.append(msgs)
    t2_ttfts = []
    t2_ptoks = 0
    t2_cached = 0
    for i, msgs in enumerate(convs):
        r = stream_chat(base, msgs, max_tokens=32, temperature=0.0, seed=20 + i, cache_prompt=True)
        t2_ttfts.append(r["ttft_s"])
        t2_ptoks += r["prompt_tokens"]
        t2_cached += r["cached_tokens"]
    return {
        "agents": n_agents,
        "turn1_ttft_p50_s": round(statistics.median(t1_ttfts), 3),
        "turn2_ttft_p50_s": round(statistics.median(t2_ttfts), 3),
        "turn2_ttft_max_s": round(max(t2_ttfts), 3),
        "turn2_cache_hit_pct": round(100.0 * t2_cached / max(1, t2_ptoks), 1),
    }


def run_needle(base, target_tokens, code="4417"):
    n_words = int(target_tokens / 1.15)
    prompt = (
        filler(n_words // 2, 11)
        + f" The secret code for the vault is {code}. "
        + filler(n_words // 2, 12)
        + "\n\nWhat is the secret code for the vault mentioned above? Answer with the number only."
    )
    data, wall = post_json(
        f"{base}/v1/chat/completions",
        {
            "model": "inkling-2-mini",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 200,
            "temperature": 0.0,
            "seed": 7,
            "cache_prompt": False,
            "reasoning_effort": "low",
        },
        timeout=3600,
    )
    tim = data.get("timings") or {}
    content = (data["choices"][0]["message"].get("content") or "").strip()
    return {
        "target_tokens": target_tokens,
        "prompt_tokens": int(tim.get("prompt_n") or data.get("usage", {}).get("prompt_tokens") or 0),
        "prefill_tok_s": round(float(tim.get("prompt_per_second") or 0.0), 1),
        "ttft_s": round(float(tim.get("prompt_ms") or wall * 1000.0) / 1000.0, 2),
        "decode_tok_s": round(float(tim.get("predicted_per_second") or 0.0), 1),
        "reply": content[:60],
        "pass": code in content,
    }


def run_qa(base, questions_path):
    ok = n = 0
    for line in open(questions_path):
        line = line.strip()
        if not line:
            continue
        q, a = line.split("|", 1)
        n += 1
        data, _ = post_json(
            f"{base}/v1/chat/completions",
            {
                "model": "inkling-2-mini",
                "messages": [{"role": "user", "content": q}],
                "max_tokens": 700,
                "temperature": 0.0,
                "seed": 7,
                "cache_prompt": False,
                "reasoning_effort": "low",
            },
            timeout=180,
        )
        c = (data["choices"][0]["message"].get("content") or "").replace("\n", " ")
        ok += int(a.lower() in c.lower())
    return f"{ok}/{n}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--slots", default="1,2,4")
    ap.add_argument("--needle", type=int, default=32768)
    ap.add_argument("--questions", default="/tmp/nuemac-q.txt")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = {"label": args.label, "base": args.base, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")}
    try:
        with urllib.request.urlopen(f"{args.base}/status", timeout=10) as r:
            out["status"] = json.loads(r.read())
    except Exception:
        out["status"] = None

    print(f"[{args.label}] QA...", flush=True)
    out["qa"] = run_qa(args.base, args.questions)
    print(f"  QA: {out['qa']}", flush=True)

    out["batch_sweep"] = {}
    for n in [int(x) for x in args.slots.split(",") if x.strip()]:
        r1 = run_batch(args.base, n)
        r2 = run_batch(args.base, n)
        out["batch_sweep"][str(n)] = {
            "decode_tok_s": round(statistics.median([r1["decode_tok_s"], r2["decode_tok_s"]]), 2),
            "total_tok_s": round(statistics.median([r1["total_tok_s"], r2["total_tok_s"]]), 2),
            "ttft_p95_s": round(statistics.median([r1["ttft_p95_s"], r2["ttft_p95_s"]]), 3),
            "runs": [r1, r2],
        }
        print(f"  N={n}: dec={out['batch_sweep'][str(n)]['decode_tok_s']} tot={out['batch_sweep'][str(n)]['total_tok_s']} ttft_p95={out['batch_sweep'][str(n)]['ttft_p95_s']}s", flush=True)

    print(f"[{args.label}] shared_prefix_burst...", flush=True)
    out["shared_prefix_burst"] = run_shared_burst(args.base)
    print(f"  burst: {out['shared_prefix_burst']}", flush=True)

    print(f"[{args.label}] multi_turn (4 agents)...", flush=True)
    out["multi_turn"] = run_multi_turn(args.base)
    print(f"  multi_turn: {out['multi_turn']}", flush=True)

    if args.needle > 0:
        print(f"[{args.label}] needle @{args.needle}...", flush=True)
        out["needle"] = run_needle(args.base, args.needle)
        print(f"  needle: {out['needle']}", flush=True)

    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"SAVED {args.out}", flush=True)


if __name__ == "__main__":
    main()
