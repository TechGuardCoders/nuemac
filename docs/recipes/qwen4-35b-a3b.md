# Qwen4-35B-A3B (`qwen4_moe`) on a 64 GB Mac Studio (experimental)

**Status: experimental, not yet a supported model, but in daily use.** Since 2026-12-05 it is the model server on Tech
Guard's own Mac Studio (M4 Max, 64 GB), where it replaced Sushi's Qwen3.8-Flash-Next 3bpw after the
[bake-off below](#against-sushi-quality-and-speed-bake-off-2026-12-05). It passes the known-answer, needle, reasoning,
coding and tool-call checks and serves up to 16 requests at once. Still to do: the greedy token match against oMLX's own
path and an installer route (it needs oMLX 0.8.5). The steps are under [how to run it](#how-to-run-it) and
[as a server for other machines](#as-a-server-for-other-machines).

Qwen's Qwen4-35B-A3B is a 35B-parameter MoE with 3B parameters active per token. It has 40 layers: 30 are Gated
DeltaNet (linear attention, a fixed-size state per sequence) and 10 are full attention with a sparse-attention
indexer (QSA). It also has a per-layer n-gram embedding table, MTP heads and a vision tower. This page covers
[`engine/families/qwen4/`](../../engine/families/qwen4/), the kernels in
[`engine/nuekernels/qsa8.py`](../../engine/nuekernels/qsa8.py) and two pinned mlx-community builds:

- **oQ4e** ([`models/qwen4-35b-a3b-oq4e.conf`](../../models/qwen4-35b-a3b-oq4e.conf)): 4-bit experts (oQ mixed
  precision). The one to run. Against oQ6e on the calibration text: perplexity 7.052 vs 7.047, KL 0.056, top-1
  agreement 90.0%; decode +13% for one request and +25% at 8.
- **oQ6e** ([`models/qwen4-35b-a3b-oq6e.conf`](../../models/qwen4-35b-a3b-oq6e.conf)): 6-bit experts, the
  near-lossless reference the first results below were measured on.

Measured on a Mac Studio, M4 Max (40-core GPU), 64 GB, macOS 27.2.1, oMLX 0.8.5, GPU wired limit 60,000 MB,
2026-12-04 to 2026-12-05. The current build, in one table:

| oQ4e, 8-bit K/V cache with Nuemac's kernels, MTP drafts, `--slots 16` | |
| --- | --- |
| One request, decode (`nuemac bench`, MTP) | **128.9 tok/s**; 96.8 tok/s 32K tokens deep |
| Prompt reading, 4K / 16K tokens | 1167 / 919 tok/s |
| 1 / 8 / 16 requests at once, server total | 129 / **346** / **405** tok/s |
| Context | 262,144 tokens a request; ~1.56M tokens across requests in the 21.1 GiB cache pool |
| Memory | 32 GiB of weights; memory plan 58.6 of 64 GiB at 16 slots |
| Checks | 12/12 known-answer questions, needle found at 32K, two-hop recall at 99K, tool calls 18/18 |

## How it runs

The family adapts oMLX's vendored mlx-vlm `qwen4_exp` model code to the Nuemac engine. oMLX serves the same code
as its Qwen3.8 Flash-Next family.

- **Load:** the family uses oMLX's own sequence for this model type: its mlx-vlm compatibility patch, the
  sanitize-on-load context, a lazy mlx-vlm load, its segment chat renderer and its load-time kernel patches. The
  tokenizer and chat renderer ship as code in the checkpoint (`trust_remote_code`) and need `xgrammar`.
- **Text only:** the vision tower is dropped at load.
- **Memory:** the n-gram embedding table stays memory-mapped by default (`--ple mmap`), so the files on disk are not
  all in memory. oQ6e holds 27.2 GiB; oQ4e 32 GiB, because oMLX keeps that build's n-gram table resident.
- **Caches:** Gated DeltaNet layers keep their conv and recurrent state. The 10 QSA layers keep 8-bit K/V with the
  indexer keys in bf16 ([8-bit K/V cache](#8-bit-kv-cache-default---kv-bits-16-for-bf16)); decode reads the
  selected rows straight from the 8-bit codes with Nuemac's Metal kernels.
- **Snapshots** (prompt reuse, draft rollback):
  - QSA caches record the offset and trim back to it.
  - Linear-attention caches keep references to their state arrays. Each step replaces those arrays rather than
    writing into them, so a held reference stays valid.
- **Prefill:** only the last position goes through the vocabulary projection (`logits_to_keep=1`). The vocabulary
  has 248K entries.
- **Drafts:** the checkpoint's one-layer MTP head drafts a token while one request decodes alone.
- **Output:** Qwen's generation prompt ends with an open `<think>`, so the parser re-emits it for the server's
  think router. Tool calls (`<tool_call><function=...>`) are held back and parsed with mlx-vlm's `qwen3_coder`
  parser, the one oMLX uses for this model, with the request's tool schemas, so integer, array and object arguments
  arrive typed. If a value doesn't convert, the call falls back to the untyped parse.
- **Thinking:** on by default (effort `high`). Qwen4's renderer knows `off`, `low`, `high` and `xhigh` and raises on
  anything else; the family maps what OpenAI-style clients send (`none` -> off, `minimal` -> low, `medium` -> high,
  `max` -> xhigh, `enable_thinking: false` -> off) instead of failing the request.

## Results (first builds, oQ6e)

`nuemac bench --depth 32768`, first build ([raw](../../results/2026-12-04-nuemac-0.7.3-qwen4-35b-a3b-oq6e-m4max.json))
and with oMLX's kernel patches, the MoE gate/up fusion and the prefill buffer pool
([raw](../../results/2026-12-04-nuemac-qwen4-fusion-prefill-pool.json)):

| | First build | Now |
| --- | --- | --- |
| Decode, median of 5 | 78.4 tok/s (77.6-79.2) | 101.8 tok/s (101.2-101.9); **113.1 with MTP drafts** |
| Prefill, 4K / 16K tokens | 641 / 613 tok/s | **804 / 752 tok/s** |
| 32K-token prompt | 576 tok/s, first token after 57 s, needle found | **787 tok/s, 42 s**, needle found |
| Quality check | 12/12 | 12/12 |

The bench's decode figure at 32K (25.6 and 77.9 tok/s) comes from the needle answer, which is only a few tokens long, so it
isn't a decode measurement. The 24K row below is.

### Against Sushi on the same Mac

Sushi 1.3.0 serves Qwen3.8-Flash-Next at 3 bpw on this Studio, with MTP drafts on. Both servers got the same
client: streaming chat, temperature 0, 700 reply tokens, `reasoning_effort` low, median of 3, one request at a
time. Decode tok/s counts from the first streamed token to the last
([raw](../../results/2026-12-04-qwen4-vs-sushi-m4max.jsonl)):

| Test | Sushi, Qwen3.8-Flash-Next 3bpw, MTP | Nuemac, first build | Nuemac, no drafts | Nuemac, MTP drafts |
| --- | --- | --- | --- | --- |
| Prose | 63.2 | 81.4 | 104.1 | **115.5** |
| Code | 95.3 | 81.1 | 104.0 | **128.5** |
| JSON | 105.9 | 79.4 | 101.6 | **137.8** |
| 300 tokens after a 24K-token prompt | 56.4 | 68.1 | 92.5 | **105.8** |
| First token after a 24K-token prompt | 36 s | 41 s | 28.4 s | **28.7 s** |

These are different models at different precisions: a 6-bit Qwen4 against a 3-bit Qwen3.8. With MTP drafts
([raw](../../results/2026-12-04-nuemac-qwen4-mtp.json)) Nuemac leads on every row. oMLX's own server, same model
and client: prose 107.6, JSON 107.4, 95.3 at depth with MTP off, 128-140 with MTP on.

**MTP drafts.** The checkpoint carries a one-layer MTP head (oMLX's Lightning MTP). While one request decodes
alone, each cycle verifies the pending token and the head's draft in one backbone pass through oMLX's row-exact
verify call, rolls the caches back to the accepted prefix with the model's own speculative-cache transaction
(K/V trimmed, linear-attention and n-gram state replayed), folds the committed tokens into the head's history and
drafts the next token. Accepted: 95% of drafts on the bench's prose reply, 71% after a 24K prompt. Depth 1 was the
fastest overall in a lab run (prose 113.9 / 100.1 / 84.6 tok/s at depth 1 / 2 / 3, code 126.5 / 121.3 / 108.3, JSON
139.0 / 140.1 / 122.0). Greedy replies match plain decode until the first bf16 near-tie: the first difference came
after 17-78 tokens, each where plain decode's top two logits were 0.0-0.4 apart (median gap 3-14).

Where the speed came from: oMLX's load-time kernel patches (78 -> 88 tok/s), fusing the MoE gate and up projections
so the fused routed-expert decode kernel engages (88 -> 102), and keeping a 4 GiB buffer pool between 2048-token
prompt chunks instead of clearing MLX's pool after each chunk (24K prompt 36.4 -> 29.0 s in isolation; 8 GiB with
8192-token chunks reached 26.3 s for 3.7 GiB more peak memory, `--prefill-pool-gb 8 --prefill-chunk-alone 8192`).

### Concurrent requests

`--slots 8`, 400-token replies, temperature 0, distinct prompts sent at once
([raw](../../results/2026-12-04-qwen4-concurrency-m4max.jsonl)); total tok/s across all requests:

| Requests at once | Nuemac, one at a time | Nuemac, batched | oMLX 0.8.5 server, MTP off | oMLX, MTP on |
| --- | --- | --- | --- | --- |
| 1 | 105.0 | 104.9 | 105.3 | 123.3 |
| 4 | 102.3 | 195.6 | 224.2 | 203.9 |
| 8 | 99.5 | 256.3 | 293.3 | 272.2 |
| First token, 8 at once | 14.35 s | 0.83 s | 0.68 s | 0.69 s |

How it works: each request reads its prompt into its own caches. Requests decoding together then live in one
persistent left-padded batch of oMLX's batched caches (`BatchQSAKVCache`, batched `ArraysCache`): joining merges a
request in (0.03 s for 4), leaving extracts it back into its own caches (0.002 s) and filters the batch (0.004 s),
so steps with the same requests copy nothing. The alternative, per-step views over each request's own caches (how
inkling2 batches), would restack every request's linear-attention state (60 MiB each, 30 layers) on every step.
The single-request 1-row figures here are lower than the MTP rows above because these prompts are short and mixed;
the bench and same-client numbers are unchanged with batching on.

Batched rows agree with decoding alone on 95.6% (4 rows) and 95.8% (8 rows) of next tokens when fed the same
tokens; every disagreement was at a top-2 logit gap under 0.9, where the median gap is 3.5. For scale, Splash
reports llama.cpp agreeing with itself on 97.95% of next tokens between single and batched decode on a related
35B-A3B model.

## 8-bit K/V cache (default; `--kv-bits 16` for bf16)

The 10 full-attention layers' K/V is stored as 8-bit affine codes (group 64), with the sparse-attention indexer kept
in bf16 so it selects the same blocks (`engine/families/qwen4/q8kv.py`). A decode batch keeps each row's K/V in one
ragged pool per layer (no padding); only the small indexer state stays left-padded. Prompt chunks dequantize the
cache once per chunk for oMLX's gathered-prefill kernel.

Decode runs on three Metal kernels written for this layout (`engine/nuekernels/qsa8.py`):

- **attend**: split-K flash decoding straight from the 8-bit codes at the ~2K rows QSA selected. Each lane owns 8
  dims, a score is `simd_sum(scale*<q,codes> + bias*sum(q))`, the running max rescales only when it moves, and the
  simdgroups of a threadgroup merge their partials in threadgroup memory before a second pass merges the chunks.
  One index list (`-1` = skip) with row and head strides reads both the batch pool `[P,H,d]` and a single
  request's cache `[1,H,cap,d]`. Config `chunk=256, sg=4, rt=2` (sg x rt x 1032 B must stay under 32 KB).
- **index_scores**: the indexer's block scores for every row of a batch over the full bank buffer (blocks past a
  row's completed count score -inf), then argpartition picks the top 512. Same blocks as oMLX's batched selection.
- **gather_dequant**: the gathered rows as bf16, bit-identical to `take` + `mx.dequantize` (fallback and tests).

`NUEMAC_QSA8_KERNEL=0` falls back to the MLX route (gather, dequantize, SDPA). Check the kernels without a model:
`cd engine && python -m nuekernels.test_qsa8` (prints PASS; at 16 rows attend takes 0.42 ms against 1.24 ms).

Measured on the oQ4e build, M4 Max 64 GB:

| | bf16 cache | 8-bit, MLX route | 8-bit + kernels (default) |
| --- | --- | --- | --- |
| Attention cache per token (24K and 48K prompts) | 31.3 KB | 14.5 KB | 14.5 KB |
| Context pool in the 21.1 GiB cache budget | ~720K tokens | ~1.56M tokens | ~1.56M tokens |
| One request, decode at 6K / 24K / 48K | 111 / 109 / 104 | 109 / 105 / 103 | 114 / 111 / 107 |
| Bench: MTP decode, prefill 4K / 16K | 134.8, 1166 / 920 | 132.2, 1167 / 919 | 128.9, 1167 / 919 |
| 32K needle, decode at 32K, QA | pass, 92.1, 12/12 | pass, 90.5, 12/12 | pass, 96.8, 12/12 |
| 8 rows 3K-24K (tok/s, attention cache) | 273, 4.7 GiB | 288, 1.8 GiB | 346, 1.8 GiB |
| 8 rows, 7 x 2.5K + one 40K | 265, 7.9 GiB | 277, 1.7 GiB | 348, 1.7 GiB |
| 8 rows, 7 x 8K + one 100K | not run | not run | 339, 4.2 GiB |
| 16 rows 1K-30K | 308, 11.5 GiB | 328, 3.2 GiB | 421, 3.2 GiB |
| 1 / 8 / 16 short agents (server, aggregate) | 134 / 329-344 / 392-404 | 129 / 338 / 394 | 129 / 346 / 405 |

Kernel steps: attend at 16 rows 1.19 -> 0.40 ms per layer; index scores 0.96 -> 0.43 ms at 32K and 2.0 -> 0.63 ms
at 128K. A one-request MTP A/B on the server at short context, alternating runs: bf16 133.6 tok/s, 8-bit 131.4
(-1.6%). Split per MTP cycle (verify, then commit + draft), the 8-bit verify step costs +0.23 ms at 300 tokens
(10.85 vs 10.62 ms) and +0.14 ms at 1.5K, and saves 0.6 ms at 9K; commit is the same. Whole-run tok/s under MTP
swings either way with acceptance, because bf16 and 8-bit greedy text part after 5-19 tokens (8-bit came out ahead
at 300 and 9K in that run). Running all verify rows through one attend call gave identical logits and no speedup
(134.1 vs 134.5 tok/s at 300 tokens; 1.2% slower at 9K, where oMLX's native top-k beats the score kernel plus
argpartition for 2 rows), so it was not kept.

Quality, teacher-forced against the bf16 cache over 48 steps: mean KL 0.018 / 0.005 / 0.001 at 6K / 24K / 48K tokens,
top-1 agreement 90% / 100% / 100% (with the kernels: 0.014 / 0.004 / 0.003). For scale, batched against single
decode in bf16 alone gives KL 0.005-0.011, and oQ4e against oQ6e weights 0.056. A batch with a row leaving and
joining again matched each row decoding alone as closely as oMLX's bf16 batch does. MTP drafts over the 8-bit cache:
26 of 37 accepted (bf16: 27).

What's left outside attention, measured at 16 rows: the 6-bit output head reads at ~500 GB/s up to 8 rows and takes
1.47 ms at 16 (a skinny-matmul kernel would save ~0.65 ms of a 33 ms step, 2%); the MoE blocks take 15.5 ms of the
step and already run at the memory roofline, so no kernel helps there.

## Against Sushi: quality and speed bake-off (2026-12-05)

Sushi 1.3.0 serving Qwen3.8-Flash-Next 3bpw (MTP, 8-bit KV, 128K) on a second, identical Mac Studio, against Nuemac
with Qwen4 oQ4e (8-bit K/V, MTP) on the first, at the same time. Same harness, same sampling from both models'
generation configs (temperature 1.0, top-p 0.95, top-k 20) and `reasoning_effort: high` for both (Sushi doesn't
think unless asked; for Qwen4 it is the default). Coding answers ran against unit tests; every reasoning answer was
checked in Python first. Harness, grader and summary:
[results/2026-12-05-qwen4-vs-sushi-bakeoff](../../results/2026-12-05-qwen4-vs-sushi-bakeoff/).

| | Sushi, Qwen3.8-Flash-Next 3bpw | Nuemac, Qwen4-35B-A3B oQ4e |
| --- | --- | --- |
| 12 known-answer questions | 12/12 | 12/12 |
| Reasoning, 14 problems x 2 | 28/28 | 28/28 |
| Coding, 6 tasks x 2, unit-tested | 11/12 | 10/12 |
| Tool calls, 6 tests x 2 (native, streamed, Cline XML, XML edit, agent loop, nested arguments) | 12/12 | 10/12, then **18/18** (6 x 3) after the typing fix |
| Two-hop recall with a decoy, 59K / 99K tokens | 2/2 | 2/2 |
| **All 66 requests, summed time** | 863 s | **394 s** |
| Completion tokens, all requests | 44,060 | 27,421 |
| Coding, median per task | 2,066 tokens, 28.6 s | 987 tokens, 7.1 s |
| Reasoning, median per problem | 256 tokens, 3.8 s | 348 tokens, 2.5 s |
| Tool call, median | 1.7 s | 0.7 s |
| First token after 59K / 99K tokens | 86.8 / 136.5 s | 69.4 / 121.0 s |

Reading: no measurable quality difference. The question sets were too easy to separate the two (both perfect), and 11
vs 10 of 12 coding answers is within noise at temperature 1.0. Sushi's coding miss spent the whole 12,000-token
budget thinking; Qwen4's two were careless (an unparenthesized generator argument, a nested function assigning an
outer variable without `nonlocal`). Qwen4's first two tool-call misses were Nuemac's: the parser didn't get the
request's tools, so `duration_minutes` came back as `"45"` and a list as a JSON string. Fixed; the re-run passed
18/18. Qwen4 was ~2.2x faster end to end (~4x on coding, where Sushi also used twice the tokens) and holds twice the
context a request. Images were not compared.

## Studio Turbo: 1M context, 32 slots, 2.65M GPU KV pool, and RAM + NVMe prefix cache

On 64 GB Mac Studios, Qwen4-35B-A3B supports its full native **1,048,576-token context** (`--ctx 1048576`), up to
**32 concurrent lanes** (`--slots 32`), a **`23.13 GiB` / `8.75 KB/tok` (`~2.54M–2.65M` active GPU tokens/Studio)**
aggregate KV pool, and persistent **RAM + NVMe prefix checkpointing**
(`--prefix-cache-dir ~/.nuemac/prefix-cache --prefix-cache-gb 32`):

- **Aggregate KV pool upgrades (`q8kv.py`, `nuekernels/qsa8.py`, `qwen4/__init__.py`, `server.py`):**
  - **Compacted rolling-tail raw indexer:** discards already-pooled raw BF16 indexer keys (keeping `<= 19` tail tokens +
    `0.64 KB/tok` pooled block keys, bit-exact, saving `2.68 KB/tok`).
  - **`K8V4` asymmetric KV cache (default, `--kv-bits 4`; `--kv-bits {0,4,8,16}`):** 8-bit K + 4-bit V (group-64) across
    all 4 Metal kernels (`max_err <= 0.000488`), cutting QSA attention cache from **`14.5 -> 8.75 KB/tok`**. Teacher-forced
    KL vs BF16 at 6K tokens is **`0.00168`** (`100.0%` top-1 agreement, `KL vs K8V8 = 0.00045`); `12/12` QA.
  - **Zero-copy shared-prefix pool (`_RaggedQ8KV`):** concurrent lanes sharing a cached prefix read a single shared K/V
    slab instead of duplicating it per lane (`32` lanes × `6,144` shared tokens: **`518.8 MiB` vs `1,720.3 MiB`**, `3.3x`
    smaller).
  - **`+2.0 GiB` reclaimed prefill pool (`PREFILL_POOL_GB = 2.0`):** lifts the active GPU cache budget from
    **`21.13 -> 23.13 GiB`**, raising raw active GPU capacity from `~1.45M -> ~2.54M–2.65M` tokens per Studio (`+79%`,
    or `~5.1M–5.5M+` across two Studios; `5M–8M+` effective per Studio with shared-prefix dedup).
- **Zero-dequant sparse QSA prefill (`qsa8.prefill_sparse_attend`):** reads only the 512 selected 4-token blocks
  directly from quantized K/V instead of dequantizing the whole cache per chunk (`max_err = 0.000244` vs BF16 gathered
  SDPA). Verified **520,452-token needle recall PASS** at **992.4 tok/s** (**`47.88 GiB`** peak GPU memory on 64 GB,
  `10.7 GiB` headroom left).
- **RAM + NVMe prefix cache (`engine/prefix_cache.py`):** clones shared system+tools checkpoints across concurrent
  agents and spills LRU turn checkpoints to `.safetensors` on NVMe (with FP16 GDN state compression on disk, restored to
  FP32 on GPU load so oMLX's fused GDN decode kernel stays engaged). Head-to-head vs baseline (`0.7.4`):
  - **6-agent multi-turn (4.5K context):** Turn 2 TTFT **`6.35 s -> 0.095 s` (`66.8x` faster, `99.6%` cache hit)**.
  - **8-agent shared 3.2K system-prompt burst:** TTFT p95 **`42.05 s -> 6.49 s` (`6.5x` faster, `5.12x` throughput)**.
  - **Cold-restart NVMe restore:** 4,096 cached tokens + 434-token delta + 16-token reply in **`0.90 s`**.
- **Batched HC/MoE/GDN tuning (`turbo.py`) + SRPF prefill (`server.py`):** `hc_max_rows=8`, `moe_window_max=32`,
  `gdn_batch_max=32`, `PREFILL_CHUNK_ALONE=4096`, intermediate `lm_head` skip, and Shortest-Remaining-Prefill-First
  scheduling. Aggregate decode scales **`401.5 -> 413.4` (`N=16`) -> `433.8` (`N=24`) -> `456.1 tok/s` (`N=32`, `+13.6%`
  over baseline max@16 + `2x` slots)** (`12/12` QA).
  Raw results: [2026-12-08-qwen4-studio-turbo-k8v4.json](../../results/2026-12-08-qwen4-studio-turbo-k8v4.json) |
  [2026-12-08-qwen4-studio-turbo-vs-baseline.json](../../results/2026-12-08-qwen4-studio-turbo-vs-baseline.json).

## DFlash2 drafts (experimental)

Opt-in batched DFlash2 speculative decoding (`--draft dflash2 --draft-model ~/.nuemac/models/Qwen4-35B-A3B-Dflash2`,
optional `--dflash2-k N` to pin draft depth `0..7` instead of adaptive selection) using `RadixArk/Qwen4-35B-A3B-Dflash2`
(Apache-2.0, `0.75 GiB` BF16, 5-layer causal GQA draft with rank-256 top-16 bigram selector and 2048-token sliding
draft context). It runs across 1–16 concurrent lanes inside the persistent decode batch with fused Metal kernels for
batched GDN commit+verify (`nuekernels/gdn_verify.py`), GQA-8 KV-shared 8-bit QSA verify (`nuekernels/qsa8.py`),
fused sparse-q speculative rejection sampling and radix top-16 (`nuekernels/sample.py`), and `SwitchGLU` pad-to-128
tiled grouped-GEMM dispatch. Live per-lane telemetry is exposed at `GET /status`.

Measured head-to-head on two identical Mac Studio M4 Max (40-core GPU, 64 GB, `oMLX 0.8.5`, `--slots 16 --ctx 262144`):

- **Quality:** 12/12 `nuemac qa`, 18/18 tool calls (`PARTS=tools REPS=3`), exact greedy match (modulo bf16 near-ties)
  and exact rejection sampling (`TVD = 0.0113` over 20,000 samples).
- **Where DFlash2 wins (`N = 1..4` code):** `splash_comparable` N=1 reaches **270.2 tok/s** (`1.77x` over baseline's
  153.0); `pure_code` N=1 reaches **201.3 tok/s** (`1.30x` vs 154.3) and N=4 **265.4 tok/s** (`1.09x` vs 243.6). On
  uniform boilerplate code (`AL ~ 6.0`), steady-state 16-lane decode reaches **655.8 tok/s**.
- **Where plain batching wins (`N = 8..16` general/agent mix):** on M4 Max, `L=16, k=7` (`146.5 ms/step`) costs `4.35x`
  plain `L=16` (`33.7 ms/step`), requiring batch-wide `AL >= 4.35` across all 16 lanes. Diverse coding (`AL ~ 3.8-4.1`),
  sampled tool/reasoning agents (`AL ~ 2.4-3.1`), and mixed prose (`AL ~ 2.2-2.9`) stay below `4.35`, so plain batching
  leads at `N = 8..16` (`385-403` vs `334-364 tok/s` adaptive, `179-292 tok/s` fixed `k=7`). `--draft auto` therefore
  keeps `mtp` as the default for 16-slot fleet servers; enable `--draft dflash2` for low-concurrency coding workstations.
  Full breakdown: [results/2026-12-08-qwen4-dflash2/](../../results/2026-12-08-qwen4-dflash2/README.md) and
  [qwen4-dflash2-notes.md](qwen4-dflash2-notes.md).

## Not done yet

- **Token match:** compare greedy tokens against oMLX's own server on the same prompts (the quality gate in
  [adding a family](adding-a-family.md)).
- **Batch speed:** 8 requests reach 338-346 tok/s and 16 reach 405 on the server (oMLX's own server: 293 at 8 with
  the oQ6e build). MTP drafts don't run in a batch (oMLX's MTP was slower than plain batching at 4 and 8 requests
  too).
- **Long context:** two-hop recall passes at 99K tokens; the 256K and 1M-token rows have to be measured.
- **Drafts:** MTP drafts run one request at a time. The head's history starts at the first reply token (oMLX
  also primes it over the prompt), and the draft is read back before the next verify (oMLX overlaps them).
- **Images:** the vision tower is dropped at load.
- **Installer:** add an oMLX 0.8.5 + xgrammar route. Today's setup is manual.

## How to run it (single 64 GB Mac Studio M4 Max)

Use a uv venv with oMLX 0.8.5 (`uv pip install 'omlx @ git+https://github.com/jundot/omlx.git' xgrammar`). Download
the pinned files in `models/qwen4-35b-a3b-oq4e.conf`, raise the GPU wired limit (`sudo sysctl iogpu.wired_limit_mb=60000`),
then launch with full **1M context**, **32 concurrent slots**, **`K8V4`** (`8.75 KiB/tok`), and the **32 GiB RAM + NVMe
prefix cache**:

```bash
cd nuemac/engine
~/.nuemac/venv/bin/python -I server.py \
  --model ~/.nuemac/models/Qwen4-35B-A3B-oQ4e-mtp \
  --alias qwen4-35b-a3b \
  --port 8080 \
  --ctx 1048576 \
  --slots 32 \
  --kv-bits 4 \
  --prefix-cache-dir ~/.nuemac/prefix-cache \
  --prefix-cache-gb 32 \
  --expect-omlx 0.8.5
```

It needs a 64 GB Mac with the GPU wired limit at 52 GB or more (all numbers on this page are at `60000` MB:
`sudo sysctl iogpu.wired_limit_mb=60000`). Stop any other model server first. For low-concurrency solo coding
(`1–4` streams), add `--draft dflash2 --draft-model ~/.nuemac/models/Qwen4-35B-A3B-Dflash2` for up to `270.2 tok/s`.
Check the kernels without a model with `cd engine && python -m nuekernels.test_qsa8`, and the server with `nuemac qa`.

## As a server for other machines

How Tech Guard's Mac Studio serves it to the rest of the office. The server listens on the LAN and requires an API
key, which it reads from an environment variable rather than the command line (`--api-key-env NAME`; `/health` stays
open, every other route answers 401 without the key):

```bash
#!/bin/bash
# ~/.nuemac/qwen4-serve.sh, run by a launchd agent (RunAtLoad, KeepAlive, ProcessType Interactive)
NUEMAC_API_KEY="$(cat "$HOME/.nuemac/qwen4-api-key")" || exit 1   # a mode-600 file
export NUEMAC_API_KEY
cd "$HOME/.nuemac/qwen4-engine" || exit 1                          # a copy of engine/, not a working tree
exec "$HOME/.nuemac/venv/bin/python" -I server.py --model "$HOME/.nuemac/models/Qwen4-35B-A3B-oQ4e-mtp" \
  --alias qwen4-35b-a3b --host 0.0.0.0 --port 8450 --ctx 262144 --slots 16 --expect-omlx 0.8.5 \
  --api-key-env NUEMAC_API_KEY
```

Clients send `Authorization: Bearer <key>` (or `x-api-key: <key>`). The server ignores the request's model name, so
clients set up for the server it replaced kept working with no change; responses name `qwen4-35b-a3b`. It is ready
about 20 s after launch with the model files in the page cache. Don't bind beyond loopback without a key.

## Credits

- The model is by Qwen; the oQ4e and oQ6e MLX builds are by mlx-community.
- The model code, caches, chat renderer, kernel patches, MTP head support and loading sequence are oMLX's
  (jundot/omlx), built on mlx-vlm and MLX. The 8-bit K/V kernels use MLX's `mx.fast.metal_kernel` and its affine
  quantization format, and select the same blocks as oMLX's batched path.
- The tool-call parser is mlx-vlm's `qwen3_coder`.
- The comparison model is Qwen's Qwen3.8-Flash-Next at 3 bpw, served by Sushi.
