# Qwen4-35B-A3B (`qwen4_moe`) on a 64 GB Mac Studio (experimental)

**Status: experimental, not yet a supported model.** It loads, answers and passes the known-answer and needle
checks below and serves up to 8 requests at once, but the greedy token match against oMLX's own path is still to
do and the installer can't set it up yet (it needs oMLX 0.8.5). The steps are under [how to run it](#how-to-run-it).

Qwen's Qwen4-35B-A3B is a 35B-parameter MoE with 3B parameters active per token. It has 40 layers: 30 are Gated
DeltaNet (linear attention, a fixed-size state per sequence) and 10 are full attention with a sparse-attention
indexer (QSA). It also has a per-layer n-gram embedding table, MTP heads and a vision tower. Nuemac runs the
mlx-community **oQ6e** build (6-bit experts, 8-bit attention). That build is near-lossless, and the 64 GB Mac
Studio has room for it. This page covers [`engine/families/qwen4/`](../../engine/families/qwen4/) and
[`models/qwen4-35b-a3b-oq6e.conf`](../../models/qwen4-35b-a3b-oq6e.conf).

Measured on a Mac Studio, M4 Max (40-core GPU), 64 GB, macOS 27.2.1, oMLX 0.8.5, 2026-12-04.

## How it runs

The family adapts oMLX's vendored mlx-vlm `qwen4_exp` model code to the Nuemac engine. oMLX serves the same code
as its Qwen3.8 Flash-Next family. There are no new kernels yet.

- **Load:** the family uses oMLX's own sequence for this model type: its mlx-vlm compatibility patch, the
  sanitize-on-load context, a lazy mlx-vlm load and its segment chat renderer. MTP is off. The tokenizer and chat
  renderer ship as code in the checkpoint (`trust_remote_code`) and need `xgrammar`.
- **Text only:** the vision tower is dropped at load.
- **Memory:** 27.2 GiB resident. The n-gram embedding table stays memory-mapped, so 45 GB on disk is not 45 GB
  in memory.
- **Caches:** the model's own caches. Gated DeltaNet layers keep their conv and recurrent state; the 10 QSA layers
  keep K/V plus indexer keys and grow as keys arrive.
- **Snapshots** (prompt reuse, copy-draft rollback):
  - QSA caches record the offset and trim back to it.
  - Linear-attention caches keep references to their state arrays. Each step replaces those arrays rather than
    writing into them, so a held reference stays valid.
- **Prefill:** only the last position goes through the vocabulary projection (`logits_to_keep=1`). The vocabulary
  has 248K entries.
- **Output:** Qwen's generation prompt ends with an open `<think>`, so the parser re-emits it for the server's
  think router. Tool calls (`<tool_call><function=...>`) are held back and parsed with mlx-vlm's `qwen3_coder`
  parser, the one oMLX uses for this model.

## Results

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

## Not done yet

- **Token match:** compare greedy tokens against oMLX's own server on the same prompts (the quality gate in
  [adding a family](adding-a-family.md)).
- **Batch speed:** 8 requests now reach 338-346 tok/s on the server (256 when this item was written; oMLX's was
  293). The engine samples each row on its own and
  reads each row's token back; a batched sampler for greedy rows is the next step there. MTP drafts don't run in
  a batch (oMLX's MTP was slower than plain batching at 4 and 8 requests too).
- **Long context:** the 256K and 1M-token rows have to be measured.
- **Drafts:** MTP drafts run one request at a time. The head's history starts at the first reply token (oMLX
  also primes it over the prompt), and the draft is read back before the next verify (oMLX overlaps them).
- **Installer:** add an oMLX 0.8.5 + xgrammar route. Today's setup is manual.

## How to run it

Use a uv venv with oMLX 0.8.5 (`uv pip install 'omlx @ git+https://github.com/jundot/omlx.git' xgrammar`). Download
the pinned files in the conf, then:

```bash
cd nuemac/engine
~/.nuemac/venv/bin/python -I server.py --model ~/.nuemac/models/Qwen4-35B-A3B-oQ6e-mtp \
  --alias qwen4-35b-a3b --port 8421 --ctx 262144 --expect-omlx 0.8.5
```

It needs a 64 GB Mac with the GPU wired limit at 52 GB or more. Stop any other model server first.

## Credits

- The model is by Qwen; the oQ6e MLX build is by mlx-community.
- The model code, caches, chat renderer and loading sequence are oMLX's (jundot/omlx), built on mlx-vlm and MLX.
