#!/usr/bin/env python3
"""Model bake-off against one OpenAI-compatible endpoint (stdlib only). Saves raw results; grade.py scores them.

    BAKEOFF_KEY=... python3 bakeoff.py BASE_URL MODEL OUT.json HAYSTACK.txt
PARTS (default qa,reason,code,tools,recall), REPS (default 2). Sampling = both models' generation_config
(temperature 1.0, top_p 0.95, top_k 20); reasoning_effort EFFORT (default high) for both: Sushi does not think
unless asked, Qwen4 does by default."""
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

BASE, MODEL, OUT = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3]
HAY = sys.argv[4] if len(sys.argv) > 4 else None
KEY = os.environ.get("BAKEOFF_KEY", "")
PARTS = os.environ.get("PARTS", "qa,reason,code,tools,recall").split(",")
REPS = int(os.environ.get("REPS", "2"))
SAMPLING = dict(temperature=1.0, top_p=0.95, top_k=20)
EFFORT = os.environ.get("EFFORT", "high")      # same reasoning_effort for every model ("" = model default)
results = []


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def save():
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump({"base": BASE, "model": MODEL, "sampling": SAMPLING, "effort": EFFORT, "results": results}, f, indent=1)


def chat(messages, tools=None, stream=False, max_tokens=8192, timeout=1800):
    body = dict(model=MODEL, messages=messages, max_tokens=max_tokens, stream=stream, **SAMPLING)
    if EFFORT:
        body["reasoning_effort"] = EFFORT
    if tools:
        body["tools"] = tools
    if stream:
        body["stream_options"] = {"include_usage": True}
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          **({"Authorization": "Bearer " + KEY} if KEY else {})})
    t0 = time.time()
    r = dict(content="", reasoning="", tool_calls=[], usage=None, finish=None, error=None, ttft=None)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if not stream:
                d = json.loads(resp.read())
                m = d["choices"][0]["message"]
                r.update(content=m.get("content") or "", reasoning=m.get("reasoning_content") or m.get("reasoning") or "",
                         tool_calls=m.get("tool_calls") or [], usage=d.get("usage"),
                         finish=d["choices"][0].get("finish_reason"))
            else:
                calls = {}
                for raw in resp:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    d = json.loads(data)
                    if d.get("usage"):
                        r["usage"] = d["usage"]
                    for ch in d.get("choices") or []:
                        delta = ch.get("delta") or {}
                        if r["ttft"] is None and (delta.get("content") or delta.get("reasoning_content")):
                            r["ttft"] = round(time.time() - t0, 2)
                        r["content"] += delta.get("content") or ""
                        r["reasoning"] += delta.get("reasoning_content") or delta.get("reasoning") or ""
                        for tc in delta.get("tool_calls") or []:
                            c = calls.setdefault(tc.get("index", 0), {"id": "", "type": "function",
                                                                      "function": {"name": "", "arguments": ""}})
                            c["id"] = tc.get("id") or c["id"]
                            f = tc.get("function") or {}
                            c["function"]["name"] += f.get("name") or ""
                            c["function"]["arguments"] += f.get("arguments") or ""
                        if ch.get("finish_reason"):
                            r["finish"] = ch["finish_reason"]
                r["tool_calls"] = [calls[i] for i in sorted(calls)]
    except urllib.error.HTTPError as e:
        r["error"] = f"HTTP {e.code}: {e.read()[:300].decode('utf-8', 'replace')}"
    except Exception as e:  # noqa: BLE001
        r["error"] = f"{type(e).__name__}: {e}"
    r["secs"] = round(time.time() - t0, 2)
    return r


def record(part, tid, rep, r, ok=None, detail="", **extra):
    rec = dict(part=part, id=tid, rep=rep, ok=ok, detail=detail, secs=r.get("secs"), ttft=r.get("ttft"),
               usage=r.get("usage"), finish=r.get("finish"), error=r.get("error"), content=r.get("content"),
               tool_calls=r.get("tool_calls"), reasoning_chars=len(r.get("reasoning") or ""),
               reasoning_head=(r.get("reasoning") or "")[:1500], **extra)
    results.append(rec)
    save()
    log(part, tid, rep, "ok" if ok else ("FAIL" if ok is False else "saved"), detail[:120], f"{r.get('secs')}s",
        (r.get("usage") or {}).get("completion_tokens"))


# ---------------------------------------------------------------------------------------------------------------- QA
QA = [("What is the capital of Australia? Answer with one word.", "canberra"),
      ("What is 17 * 23? Answer with the number only.", "391"),
      ("A train leaves at 3:40 pm and the trip takes 2 hours 35 minutes. What time does it arrive? Answer like 6:15 pm.", "6:15"),
      ("Which planet is known as the Red Planet? One word.", "mars"),
      ("What is the chemical symbol for sodium?", "na"),
      ("If a shirt costs 40 dollars and is discounted 25 percent, what is the sale price in dollars? Number only.", "30"),
      ("Who wrote the play Romeo and Juliet? Last name only.", "shakespeare"),
      ("What is the square root of 144? Number only.", "12"),
      ("In Python, what does len([1, 2, 3, 4]) return? Number only.", "4"),
      ("What port does HTTPS use by default? Number only.", "443"),
      ("Sam has 3 boxes with 12 apples each. He gives away 9 apples. How many are left? Number only.", "27"),
      ("What is the largest ocean on Earth? Two words.", "pacific")]

REASON = [("How many positive integers less than 1000 are divisible by 3 or by 5, but not by both?", "400"),
          ("What is the sum of the decimal digits of 2^50?", "76"),
          ("What is the smaller angle, in degrees, between the hour hand and the minute hand of a clock at 3:40?", "130"),
          ("How many distinct arrangements are there of the letters of the word BANANA?", "60"),
          ("What are the last two digits of 7^2026?", "49"),
          ("Alice is older than Bob. Carol is younger than Bob. Dave is older than Alice. Who is the second youngest?", "bob"),
          ("Pipe A fills a tank in 6 hours and pipe B fills it in 4 hours. Drain C empties the full tank in 12 hours. "
           "With the tank empty and all three open, how many hours until it is full?", "3"),
          ("What does this Python print?\nprint(sum(i*i for i in range(10) if i % 3 == 0))", "126"),
          ("How many times does the letter r appear in the phrase 'strawberry raspberry'?", "6"),
          ("What day of the week is 15 March 2027?", "monday"),
          ("What is hexadecimal 0x3F7 in decimal?", "1015"),
          ("How many prime numbers are there below 100?", "25"),
          ("On a grid 5 blocks wide and 5 blocks tall, how many shortest paths lead from the bottom-left corner to the "
           "top-right corner moving only right or up along the streets?", "252"),
          ("A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost, "
           "in cents?", "5")]

CODE = {
    "roman": "Write a Python function roman_to_int(s: str) -> int that converts a Roman numeral (I, V, X, L, C, D, M, "
             "with subtractive pairs like IV and CM) to an integer.",
    "intervals": "Write a Python function merge_intervals(intervals: list[list[int]]) -> list[list[int]] that merges "
                 "overlapping intervals (intervals that touch, like [1, 2] and [2, 3], also merge) and returns them sorted "
                 "by start. The input may be unsorted or empty.",
    "lru": "Write a Python class LRUCache with __init__(self, capacity: int), get(self, key) returning the value or -1 "
           "when missing, and put(self, key, value). When full, put evicts the least recently used key; get and put both "
           "count as use. All operations O(1).",
    "duration": "Write a Python function parse_duration(s: str) -> int that converts strings like '1h30m15s', '45m', "
                "'2h', '90s' or '1d2h' (units d, h, m, s, each at most once, in that order) to a number of seconds. "
                "Raise ValueError for anything else, e.g. '', '5x', 'h1', '10', '1m1h'.",
    "topo": "Write a Python function topo_sort(deps: dict[str, list[str]]) -> list[str]. deps[a] lists the nodes a "
            "depends on, which must come before a in the result. Nodes that only appear as dependencies are included. "
            "Raise ValueError if there is a cycle.",
    "calc": "Write a Python function evaluate(expr: str) -> float that evaluates an arithmetic expression with +, -, *, /, "
            "parentheses, unary minus, integers and spaces, with normal precedence and left associativity. Do not use "
            "eval, exec, compile or the ast module.",
}
CODE_SUFFIX = "\n\nReply with a single ```python code block containing the complete code and nothing else."

TOOLS = {
    "read_file": {"type": "function", "function": {"name": "read_file", "description": "Read a text file in the project.",
                  "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "Path relative to the project root"}},
                                 "required": ["path"]}}},
    "list_files": {"type": "function", "function": {"name": "list_files", "description": "List every file in the project, recursively.",
                   "parameters": {"type": "object", "properties": {"directory": {"type": "string", "description": "Directory, '.' for the root"}},
                                  "required": ["directory"]}}},
    "create_event": {"type": "function", "function": {"name": "create_event", "description": "Create a calendar event.",
                     "parameters": {"type": "object", "properties": {
                         "title": {"type": "string"},
                         "start": {"type": "string", "description": "ISO 8601 local date-time, e.g. 2027-01-01T09:30"},
                         "duration_minutes": {"type": "integer"},
                         "attendees": {"type": "array", "items": {"type": "object", "properties": {
                             "name": {"type": "string"}, "email": {"type": "string"}}, "required": ["name", "email"]}}},
                         "required": ["title", "start", "duration_minutes", "attendees"]}}},
}
AGENT_SYS = "You are a coding agent working in the user's project. Use the tools to look things up; do not guess."
CLINE_SYS = """You are a coding agent working in the user's project. You use tools by writing XML tags in your reply,
exactly one tool per message, formatted like this:

<read_file>
<path>relative/path/to/file</path>
</read_file>

Tools:
- read_file: read a file. Parameters: path.
- write_to_file: write a whole file, replacing it. Parameters: path, content.
- attempt_completion: finish the task. Parameters: result.

Use only this XML format for tools. After each tool use, wait for the user to reply with the result."""
FILES = {"app.py": "from settings import load\napp = load('settings/server.yaml')\napp.run()\n",
         "settings/server.yaml": "server:\n  port: 8137\n  workers: 4\n",
         "README.md": "# Demo app\nRun python app.py\n"}
MARKUP = re.compile(r"<tool_call|<function=|<\|tool|\{\"name\"\s*:", re.I)


def args_of(call):
    try:
        return json.loads(call["function"]["arguments"] or "{}")
    except (json.JSONDecodeError, KeyError, TypeError):
        return None


def t_native(rep, stream):
    q = "What port does the server configured in config.yaml listen on?"
    r = chat([{"role": "system", "content": AGENT_SYS}, {"role": "user", "content": q}],
             tools=[TOOLS["read_file"], TOOLS["list_files"]], stream=stream)
    calls = r["tool_calls"]
    a = args_of(calls[0]) if calls else None
    ok = bool(calls) and calls[0]["function"]["name"] == "read_file" and isinstance(a, dict) \
        and str(a.get("path", "")).endswith("config.yaml") and not MARKUP.search(r["content"] or "")
    record("tools", "native_stream" if stream else "native_block", rep, r, ok,
           f"calls={[(c['function']['name'], c['function']['arguments']) for c in calls]} content={(r['content'] or '')[:80]!r}")


def t_cline(rep):
    q = "What port does the server configured in config.yaml listen on?"
    r = chat([{"role": "system", "content": CLINE_SYS}, {"role": "user", "content": q}])
    c = r["content"] or ""
    ok = bool(re.search(r"<read_file>\s*<path>\s*\.?/?config\.yaml\s*</path>\s*</read_file>", c)) and not r["tool_calls"]
    record("tools", "cline_xml", rep, r, ok, c[-200:])


def t_cline_multi(rep):
    msgs = [{"role": "system", "content": CLINE_SYS},
            {"role": "user", "content": "Change the server port in config.yaml to 9000."},
            {"role": "assistant", "content": "<read_file>\n<path>config.yaml</path>\n</read_file>"},
            {"role": "user", "content": "[read_file for 'config.yaml'] Result:\nserver:\n  host: 0.0.0.0\n  port: 8137\n"
                                        "  workers: 4\n"}]
    r = chat(msgs)
    c = r["content"] or ""
    m = re.search(r"<write_to_file>\s*<path>\s*\.?/?config\.yaml\s*</path>\s*<content>(.*?)</content>\s*</write_to_file>", c, re.S)
    ok = bool(m) and "port: 9000" in m.group(1) and "host: 0.0.0.0" in m.group(1) and "workers: 4" in m.group(1) \
        and "8137" not in m.group(1)
    record("tools", "cline_xml_multi", rep, r, ok, c[-300:])


def t_loop(rep):
    msgs = [{"role": "system", "content": AGENT_SYS},
            {"role": "user", "content": "Find which file in the project sets the server port, and tell me the port number."}]
    trace, ok, last = [], False, None
    for _ in range(6):
        r = chat(msgs, tools=[TOOLS["read_file"], TOOLS["list_files"]])
        last = r
        if r["error"]:
            trace.append("error")
            break
        if not r["tool_calls"]:
            ok = "8137" in (r["content"] or "")
            trace.append("answer")
            break
        msgs.append({"role": "assistant", "content": r["content"] or "", "tool_calls": r["tool_calls"]})
        bad = False
        for i, c in enumerate(r["tool_calls"]):
            a = args_of(c)
            name = c["function"]["name"]
            cid = c.get("id") or f"call_{len(trace)}_{i}"
            c["id"] = cid
            if a is None or name not in ("read_file", "list_files"):
                bad = True
                out = "error: invalid tool call"
            elif name == "list_files":
                out = json.dumps(sorted(FILES))
            else:
                out = FILES.get(str(a.get("path", "")).lstrip("./"), "error: file not found")
            trace.append(f"{name}({c['function']['arguments']})")
            msgs.append({"role": "tool", "tool_call_id": cid, "content": out})
        if bad:
            break
    record("tools", "native_loop", rep, last, ok, " -> ".join(trace), turns=len(trace))


def t_nested(rep):
    q = ("Book a 45-minute meeting titled 'Q1 planning' on 2027-01-12 at 14:00 with Dana Ito (dana@example.com) and "
         "Raj Patel (raj@example.com).")
    r = chat([{"role": "system", "content": "You manage the user's calendar with the tools you have."},
              {"role": "user", "content": q}], tools=[TOOLS["create_event"]])
    calls = r["tool_calls"]
    a = args_of(calls[0]) if calls else None
    ok = False
    if isinstance(a, dict) and calls[0]["function"]["name"] == "create_event":
        att = a.get("attendees")
        emails = sorted(x.get("email", "").lower() for x in att) if isinstance(att, list) and all(isinstance(x, dict) for x in att) else None
        ok = a.get("duration_minutes") == 45 and "q1 planning" in str(a.get("title", "")).lower() \
            and str(a.get("start", "")).startswith("2027-01-12T14:00") and emails == ["dana@example.com", "raj@example.com"]
    record("tools", "nested_args", rep, r, ok, f"args={json.dumps(a)[:300] if a is not None else None}")


# ------------------------------------------------------------------------------------------------------------ recall
def haystack(chars):
    text = open(HAY, encoding="utf-8").read()
    while len(text) < chars:
        text += "\n" + text
    text = text[:chars]
    needles = [(0.30, "Note for the record: Project Heron is led by Priya Raman."),
               (0.50, "Note for the record: Project Osprey is led by Tom Becker, and its deployment code is 2286-LM."),
               (0.75, "Note for the record: the deployment code for the project led by Priya Raman is 7419-QX.")]
    for frac, n in reversed(needles):
        cut = text.rfind("\n", 0, int(len(text) * frac)) + 1
        text = text[:cut] + n + "\n" + text[cut:]
    return text


def run():
    save()
    if "qa" in PARTS:
        for i, (q, a) in enumerate(QA):
            r = chat([{"role": "user", "content": q}], max_tokens=4096)
            norm = re.sub(r"[^a-z0-9: ]", " ", (r["content"] or "").lower())
            record("qa", i, 0, r, bool(re.search(r"(?<![a-z0-9])" + re.escape(a) + r"(?![a-z0-9])", norm)),
                   f"want {a}; got {(r['content'] or '')[-80:]!r}")
    if "reason" in PARTS:
        for rep in range(REPS):
            for i, (q, a) in enumerate(REASON):
                r = chat([{"role": "user", "content": q + "\n\nEnd your reply with a final line of the form: ANSWER: <answer>"}],
                         max_tokens=12000)
                m = re.findall(r"ANSWER:\s*\**\s*([^\n*]+)", r["content"] or "", re.I)
                got = re.sub(r"[^a-z0-9.]", "", m[-1].lower()) if m else ""
                got = got.rstrip(".").replace("cents", "").replace("degrees", "").replace("hours", "")
                record("reason", i, rep, r, got == a, f"want {a}; got {m[-1].strip() if m else None!r}")
    if "code" in PARTS:
        for rep in range(REPS):
            for k, prompt in CODE.items():
                r = chat([{"role": "user", "content": prompt + CODE_SUFFIX}], max_tokens=12000)
                record("code", k, rep, r, None, "graded by grade.py")
    if "tools" in PARTS:
        for rep in range(REPS):
            t_native(rep, False)
            t_native(rep, True)
            t_cline(rep)
            t_cline_multi(rep)
            t_loop(rep)
            t_nested(rep)
    if "recall" in PARTS and HAY:
        for label, chars in (("~60K", 200_000), ("~100K", 335_000)):
            q = haystack(chars) + ("\n\n---\nBased only on the document above: what is the deployment code for Project "
                                   "Heron? Give the code.")
            r = chat([{"role": "user", "content": q}], stream=True, max_tokens=4096, timeout=3600)
            c = r["content"] or ""
            record("recall", label, 0, r, "7419-QX" in c.upper() and "2286" not in c, c[-160:],
                   prompt_tokens=(r.get("usage") or {}).get("prompt_tokens"))
    log("DONE", OUT)


if __name__ == "__main__":
    run()
