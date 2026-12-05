| part | Qwen3.8-Flash-Next-Sushi-3bpw | qwen4-35b-a3b |
|---|---|---|
| qa | 12/12 (median 46 tok, 1.2s; total 15s; err 0, cut 0) | 12/12 (median 28 tok, 0.3s; total 5s; err 0, cut 0) |
| reason | 28/28 (median 256 tok, 3.8s; total 111s; err 0, cut 0) | 28/28 (median 348 tok, 2.5s; total 83s; err 0, cut 0) |
| code | 11/12 (median 2066 tok, 28.6s; total 477s; err 0, cut 1) | 10/12 (median 987 tok, 7.1s; total 101s; err 0, cut 0) |
| tools | 12/12 (median 78 tok, 1.7s; total 30s; err 0, cut 0) | 10/12 (median 66 tok, 0.7s; total 8s; err 0, cut 0) |
| recall | 2/2 (median 238 tok, 114.9s; total 230s; err 0, cut 0) | 2/2 (median 394 tok, 98.8s; total 198s; err 0, cut 0) |

| test | Qwen3.8-Flash-Next-Sushi-3bpw | qwen4-35b-a3b |
|---|---|---|
| code/calc | 2/2 | 1/2 |
| code/duration | 2/2 | 2/2 |
| code/intervals | 2/2 | 1/2 |
| code/lru | 2/2 | 2/2 |
| code/roman | 2/2 | 2/2 |
| code/topo | 1/2 | 2/2 |
| reason/0 | 2/2 | 2/2 |
| reason/1 | 2/2 | 2/2 |
| reason/10 | 2/2 | 2/2 |
| reason/11 | 2/2 | 2/2 |
| reason/12 | 2/2 | 2/2 |
| reason/13 | 2/2 | 2/2 |
| reason/2 | 2/2 | 2/2 |
| reason/3 | 2/2 | 2/2 |
| reason/4 | 2/2 | 2/2 |
| reason/5 | 2/2 | 2/2 |
| reason/6 | 2/2 | 2/2 |
| reason/7 | 2/2 | 2/2 |
| reason/8 | 2/2 | 2/2 |
| reason/9 | 2/2 | 2/2 |
| tools/cline_xml | 2/2 | 2/2 |
| tools/cline_xml_multi | 2/2 | 2/2 |
| tools/native_block | 2/2 | 2/2 |
| tools/native_loop | 2/2 | 2/2 |
| tools/native_stream | 2/2 | 2/2 |
| tools/nested_args | 2/2 | 0/2 |

### Qwen3.8-Flash-Next-Sushi-3bpw: recall
- {'id': '~60K', 'ok': True, 'prompt_tokens': 58669, 'secs': 89.33, 'ttft': 86.84, 'tail': '7419-QX', 'error': None}
- {'id': '~100K', 'ok': True, 'prompt_tokens': 98780, 'secs': 140.52, 'ttft': 136.51, 'tail': '7419-QX', 'error': None}

### Qwen3.8-Flash-Next-Sushi-3bpw: failures
- code/topo/rep1:  'no code block'

### qwen4-35b-a3b: recall
- {'id': '~60K', 'ok': True, 'prompt_tokens': 58639, 'secs': 72.71, 'ttft': 69.44, 'tail': 'd with the separate note about Project Osprey, led by Tom Becker, whose deployment code is 2286-LM.)', 'error': None}
- {'id': '~100K', 'ok': True, 'prompt_tokens': 98750, 'secs': 124.86, 'ttft': 121.03, 'tail': "urn caches` in `fastpath.py`) and have nothing to do with the Nuemac documentation's actual content.", 'error': None}

### qwen4-35b-a3b: failures
- code/intervals/rep0:  'SyntaxError: invalid syntax'
- code/calc/rep1:  "UnboundLocalError: cannot access local variable 'i' where it is not associated with a value"
- tools/nested_args/rep0:  'VALUES RIGHT, TYPES WRONG (strings): args={"title": "Q1 planning", "start": "2027-01-12T14:00", "duration_minutes": "45", "attendees": "[{\\"name\\": \\"Dana Ito\\", \\"email\\": \\"dana@example.com\\"}, {\\"n'
- tools/nested_args/rep1:  'VALUES RIGHT, TYPES WRONG (strings): args={"title": "Q1 planning", "start": "2027-01-12T14:00", "duration_minutes": "45", "attendees": "[{\\"name\\": \\"Dana Ito\\", \\"email\\": \\"dana@example.com\\"}, {\\"n'
