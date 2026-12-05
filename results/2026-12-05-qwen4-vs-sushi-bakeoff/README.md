# Qwen4-35B-A3B (Nuemac, oQ4e) vs Qwen3.8-Flash-Next 3bpw (Sushi): bake-off, 2026-12-05

Two identical Mac Studios (M4 Max, 40-core GPU, 64 GB, macOS 27.2.1), run at the same time:

- **Qwen4:** Nuemac `feat/qwen4-family` (8-bit K/V, MTP drafts, 8 slots, ctx 262144), `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`,
  loopback `:8421`.
- **Sushi:** sushi 1.3.0 serving Qwen3.8-Flash-Next-Sushi-3bpw (`--mtp --kv-quant 8 --ctx-size 128000`), over the LAN.

Same harness ([`bakeoff.py`](bakeoff.py), stdlib only), same sampling from both models' generation configs (temperature
1.0, top_p 0.95, top_k 20), `reasoning_effort: high` for both (Sushi doesn't think unless asked; it is Qwen4's
default), `max_tokens` 12000 for reasoning and code. Scored by [`grade.py`](grade.py) ([`report.md`](report.md)).
Raw replies: [`sushi.json`](sushi.json), [`qwen4.json`](qwen4.json), and the tool-call re-run after the typing fix,
[`qwen4-tools.json`](qwen4-tools.json).

```bash
BAKEOFF_KEY=... python3 bakeoff.py http://HOST:PORT MODEL out.json haystack.txt   # haystack: any long plain text
python3 grade.py sushi.json qwen4.json > report.md
```

| | Sushi 3bpw | Qwen4 oQ4e |
|---|---|---|
| QA, 12 known-answer | 12/12 | 12/12 |
| Reasoning, 14 problems x 2 | 28/28 | 28/28 |
| Coding, 6 tasks x 2 (unit tests) | 11/12 | 10/12 |
| Tool calls, 6 tests x 2 | 12/12 | 10/12; after the fix 18/18 (6 x 3) |
| Two-hop recall with a decoy, 59K / 99K tokens | 2/2 | 2/2 |
| Sum of request times (66 requests) | 863 s | 394 s |
| Completion tokens, all requests | 44,060 | 27,421 |
| Coding: median tokens / median time per task | 2,066 / 28.6 s | 987 / 7.1 s |
| Reasoning: median tokens / time | 256 / 3.8 s | 348 / 2.5 s |
| Tool calls: median time | 1.7 s | 0.7 s |
| Recall, time to first token at 59K / 99K | 86.8 / 136.5 s | 69.4 / 121.0 s |

Failures, read by hand:

- Sushi, topo (run 2): spent all 12,000 tokens thinking, no answer.
- Qwen4, intervals (run 1): SyntaxError (`sorted((a, b for ...), key=...)`, an unparenthesized generator).
- Qwen4, calc (run 2): UnboundLocalError (assigns `i` in a nested function without `nonlocal`).
- Qwen4, nested_args (both runs): `duration_minutes` came back as `"45"` and `attendees` as a JSON string. The values
  were right; Nuemac called `qwen3_coder.parse_tool_call(raw)` without the request's tools, so the parser couldn't
  convert to the schema's types. Fixed the same day (the server hands the request's tools to the parser); the
  re-run passed tools 18/18 and QA 12/12, with `duration_minutes: 45` and `attendees` a real list.

Grader corrections made after reading the answers, applied to both: Sushi's first native tool call was `list_files`
(a valid first step; the check first wanted `read_file`); Qwen4's recall answers led with 7419-QX and named the decoy
only to rule it out; code is imported as a module, so a model's `__main__` demo doesn't run.

Reading:

- Quality: no measurable difference. QA and reasoning are too easy to separate them (both perfect); coding 11 vs 10
  of 12 is within noise at n=12 and temperature 1.0; both found the two-hop answer at ~100K tokens.
- Capability: the same tool-calling behaviour from the model side (native, streamed, Cline XML, multi-turn). Qwen4 has
  more context (262K a request, ~1.56M pooled, against 128K) and was ~2.2x faster end to end (~4x on coding, where
  Sushi also used twice the tokens). Images were not compared.
- Caveat: the Sushi Mac was also serving other clients' traffic during the run, so Sushi's times may be a little slow.
