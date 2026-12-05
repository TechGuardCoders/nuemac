#!/usr/bin/env python3
"""Score bake-off result files the same way: python grade.py sushi.json qwen4.json > report.md"""
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile

TESTS = {
    "roman": """
for s, v in [("III", 3), ("LVIII", 58), ("MCMXCIV", 1994), ("XLIX", 49), ("MMXXVI", 2026), ("CDXLIV", 444)]:
    assert roman_to_int(s) == v, (s, roman_to_int(s))
""",
    "intervals": """
assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]
assert merge_intervals([[1,4],[4,5]]) == [[1,5]]
assert merge_intervals([]) == []
assert merge_intervals([[5,7],[1,2]]) == [[1,2],[5,7]]
assert merge_intervals([[1,10],[2,3],[4,12]]) == [[1,12]]
assert merge_intervals([[1,2],[2,3],[3,4]]) == [[1,4]]
""",
    "lru": """
c = LRUCache(2)
c.put(1, 1); c.put(2, 2)
assert c.get(1) == 1
c.put(3, 3)
assert c.get(2) == -1
c.put(4, 4)
assert c.get(1) == -1 and c.get(3) == 3 and c.get(4) == 4
c.put(3, 30); c.put(5, 5)
assert c.get(4) == -1 and c.get(3) == 30 and c.get(5) == 5
d = LRUCache(1); d.put("a", 1); d.put("b", 2)
assert d.get("a") == -1 and d.get("b") == 2
""",
    "duration": """
for s, v in [("1h30m15s", 5415), ("45m", 2700), ("2h", 7200), ("90s", 90), ("1d2h", 93600), ("1d", 86400), ("0s", 0)]:
    assert parse_duration(s) == v, (s, parse_duration(s))
for bad in ["", "5x", "h1", "10", "1m1h", "1h1h", "abc", "1.5h"]:
    try:
        parse_duration(bad)
    except ValueError:
        pass
    else:
        raise AssertionError("no ValueError for " + repr(bad))
""",
    "topo": """
def valid(order, deps):
    pos = {n: i for i, n in enumerate(order)}
    nodes = set(deps) | {d for v in deps.values() for d in v}
    assert set(order) == nodes and len(order) == len(nodes), order
    for a, ds in deps.items():
        for d in ds:
            assert pos[d] < pos[a], (d, a, order)
g = {"app": ["lib", "utils"], "lib": ["utils"], "test": ["app"]}
valid(topo_sort(g), g)
g2 = {"a": [], "b": ["a"], "c": ["a"], "d": ["b", "c"], "e": []}
valid(topo_sort(g2), g2)
assert topo_sort({}) == []
for cyc in [{"a": ["b"], "b": ["a"]}, {"x": ["x"]}, {"a": ["b"], "b": ["c"], "c": ["a"], "d": []}]:
    try:
        topo_sort(cyc)
    except ValueError:
        pass
    else:
        raise AssertionError("no ValueError for cycle")
""",
    "calc": """
for e, v in [("2+3*4", 14), ("(2+3)*4", 20), ("-3+5", 2), ("2*(3+(4-1))/3", 4), ("10/4", 2.5), ("-(2+3)", -5),
             (" 7 - 2 - 1 ", 4), ("8/4/2", 1), ("2*-3", -6), ("--4", 4), ("100", 100), ("1-(2-(3-4))", -2)]:
    r = evaluate(e)
    assert abs(r - v) < 1e-9, (e, r)
""",
}


def extract(content):
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", content or "", re.S)
    return blocks[-1] if blocks else None


def run_code(task, content):
    code = extract(content)
    if code is None:
        return False, "no code block"
    if task == "calc" and re.search(r"\b(eval|exec|compile)\s*\(|import ast|from ast", code):
        return False, "uses eval/exec/ast"
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "sol.py"), "w", encoding="utf-8") as f:   # imported: a __main__ demo doesn't run
            f.write(code)
        p = os.path.join(d, "t.py")
        with open(p, "w", encoding="utf-8") as f:
            f.write("import os, sys\nsys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\nfrom sol import *\n"
                    + TESTS[task] + "\nprint('PASS')\n")
        try:
            r = subprocess.run([sys.executable, "-I", p], cwd=d, capture_output=True, text=True, timeout=20)
        except subprocess.TimeoutExpired:
            return False, "timeout"
    if "PASS" in r.stdout:
        return True, ""
    return False, (r.stderr.strip().splitlines() or ["?"])[-1][:160]


def toks(r):
    return (r.get("usage") or {}).get("completion_tokens") or 0


def summarize(path):
    d = json.load(open(path, encoding="utf-8"))
    rs = d["results"]
    for r in rs:
        if r["part"] == "code":
            r["ok"], r["detail"] = run_code(r["id"], r["content"])
        elif r["part"] == "recall":          # the answer, not a mention of the decoy while ruling it out
            r["ok"] = "7419-QX" in (r["content"] or "")[:300].upper() and not r.get("error")
        elif r["part"] == "tools" and r["id"] in ("native_block", "native_stream") and not r["ok"]:
            calls = r.get("tool_calls") or []      # exploring first (list_files) is a valid first step too
            try:
                a = json.loads(calls[0]["function"]["arguments"]) if calls else None
            except (ValueError, KeyError, TypeError):
                a = None
            r["ok"] = bool(calls) and calls[0]["function"]["name"] == "list_files" and isinstance(a, dict) \
                and not re.search(r"<tool_call|<function=", r["content"] or "")
            if r["ok"]:
                r["detail"] = "list_files first (valid)"
        elif r["part"] == "tools" and r["id"] == "nested_args" and not r["ok"]:
            calls = r.get("tool_calls") or []      # right values, typed as strings? (server parser, not model)
            try:
                a = json.loads(calls[0]["function"]["arguments"])
                att = json.loads(a["attendees"]) if isinstance(a.get("attendees"), str) else a.get("attendees")
                if str(a.get("duration_minutes")) == "45" and sorted(x["email"] for x in att) == [
                        "dana@example.com", "raj@example.com"]:
                    r["detail"] = "VALUES RIGHT, TYPES WRONG (strings): " + r["detail"]
            except Exception:  # noqa: BLE001
                pass
    out = {"model": d["model"], "parts": {}, "fails": []}
    for part in ("qa", "reason", "code", "tools", "recall"):
        xs = [r for r in rs if r["part"] == part]
        if not xs:
            continue
        ok = sum(1 for r in xs if r["ok"])
        out["parts"][part] = dict(ok=ok, n=len(xs), med_tokens=statistics.median(toks(r) for r in xs),
                                  med_secs=statistics.median(r["secs"] or 0 for r in xs),
                                  total_secs=round(sum(r["secs"] or 0 for r in xs)),
                                  errors=sum(1 for r in xs if r.get("error")),
                                  truncated=sum(1 for r in xs if r.get("finish") == "length"))
        for r in xs:
            if not r["ok"]:
                out["fails"].append(f"{part}/{r['id']}/rep{r['rep']}: {r.get('error') or ''} {r['detail'][:200]!r}")
    by = {}
    for r in rs:
        if r["part"] in ("tools", "code", "reason"):
            k = (r["part"], r["id"])
            by.setdefault(k, []).append(bool(r["ok"]))
    out["by_test"] = {f"{p}/{i}": f"{sum(v)}/{len(v)}" for (p, i), v in by.items()}
    out["recall"] = [dict(id=r["id"], ok=r["ok"], prompt_tokens=r.get("prompt_tokens"), secs=r["secs"], ttft=r.get("ttft"),
                          tail=(r["content"] or "")[-100:], error=r.get("error")) for r in rs if r["part"] == "recall"]
    return out


def main():
    sums = [summarize(p) for p in sys.argv[1:]]
    names = [s["model"] for s in sums]
    print("| part | " + " | ".join(names) + " |")
    print("|---|" + "---|" * len(names))
    for part in ("qa", "reason", "code", "tools", "recall"):
        cells = []
        for s in sums:
            p = s["parts"].get(part)
            cells.append("-" if not p else f"{p['ok']}/{p['n']} (median {p['med_tokens']:.0f} tok, {p['med_secs']:.1f}s; "
                                           f"total {p['total_secs']}s; err {p['errors']}, cut {p['truncated']})")
        print(f"| {part} | " + " | ".join(cells) + " |")
    print()
    keys = sorted({k for s in sums for k in s["by_test"]})
    print("| test | " + " | ".join(names) + " |")
    print("|---|" + "---|" * len(names))
    for k in keys:
        print(f"| {k} | " + " | ".join(s["by_test"].get(k, "-") for s in sums) + " |")
    for s in sums:
        print(f"\n### {s['model']}: recall")
        for r in s["recall"]:
            print(f"- {r}")
        print(f"\n### {s['model']}: failures")
        for f in s["fails"]:
            print(f"- {f}")


if __name__ == "__main__":
    main()
