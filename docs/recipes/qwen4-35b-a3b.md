# Qwen4-35B-A3B (`qwen4_moe`) on a 64 GB Mac Studio (experimental)

**Status: experimental, not yet a supported model.** It loads, answers and passes the known-answer and needle
checks below, but the greedy token match against oMLX's own path is still to do, it serves one request at a time,
and the installer can't set it up yet (it needs oMLX 0.8.5). The steps are under [how to run it](#how-to-run-it).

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

## Not done yet

- **Token match:** compare greedy tokens against oMLX's own server on the same prompts (the quality gate in
  [adding a family](adding-a-family.md)).
- **Concurrent requests:** the family has no `batch_cache`, so the engine serves one request at a time.
  oMLX ships batched caches for this model (`BatchQSAKVCache`, batched `ArraysCache`); the next step is wiring
  them into a `batch_cache`. The target is 8 slots.
- **Long context:** caches are sized by an estimate: bf16 K/V plus indexer keys on 10 layers (about 31 KB a token)
  plus the linear-attention state. A 24K-token prompt peaked at 32.1 GiB of GPU memory against 28.2 GiB idle.
  The target is a 1M-token pool across slots; with bf16 caches that is about 32 GB, more than the 29.9 GiB cache
  budget at this weight size. It needs quantized QSA caches (oMLX has `QSAQuantizedKVCache`), and the 256K and 1M
  rows have to be measured.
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
