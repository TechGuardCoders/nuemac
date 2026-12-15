# Changelog

Speeds are from `nuemac bench`: a base Mac mini M4 (10-core GPU, 16 GB) at 96K context unless a line says otherwise.

## 0.8.0 - 2026-12-15: Nuemac Turbo v2 (Mac Studio Qwen4-35B-A3B & Mac mini Inkling 2 Mini)

- **Inkling 2 Mini Turbo v2 (16 GB M4 & 24 GB M4 Pro, `oMLX 0.8.6rc2` native + packed prefill):**
  - Added full `oMLX 0.8.6rc2` native Metal compatibility (`_install_text_call_compat`, `_prewarm_omlx_caches`, `fastpath.py` `_EVAL_EVERY` compile guard, `NUEMAC_PYTHON` override in `bin/nuemac`, `_per_token` `13.0 KiB/tok` telemetry, compacted `WindowKVCache` accounting `-60 MiB/slot`).
  - Extended equal-width zero-padding packed multi-request prefill (`_prefill_packed`) to `inkling2` (`<=512` tok/step on 16–24 GB Macs) + `512`-token solo prefill chunks on 24 GB Macs, fixed `BatchConv` mixed warm/cold padding + `mx.take` buffer detach, and fixed tight-memory `PrefixCache.claim()` RAM-eviction-to-disk fallback race (`23/23` unit tests PASS).
  - **24 GB M4 Pro (`Inkling-2-Mini-oQ3e`, 256K):** `N=1` **`41.9 -> 47.6 tok/s` (`+13.6%`)**, `N=2` **`55.1 -> 66.9` (`+21.3%`)**, `N=4` **`63.2 -> 83.9` (`+32.7%`, TTFT `-57%`)**, `N=8` **`71.5 -> 97.1–98.2 tok/s` (`+36–37%`, TTFT `6.66 -> 1.99–2.12 s` = `3.2×`)**, `N=12` **`99.6 tok/s`**, 32K needle prefill **`289.5 -> 372.3 tok/s` (`+28.6%`)**, 4-agent burst **`2.23 -> 1.50 s` (`-33%`)**, cold-restart NVMe **`0.63 s`** (`52 ms` load).
  - **16 GB M4 (`Inkling-2-Mini-TG-MLX`, 96K):** `N=1` **`26.4 -> 27.3` (`+3.5%`)**, `N=2` **`34.1 -> 35.6` (`+4.3%`)**, `N=4` **`39.0 -> 47.1 tok/s` (`+20.9%`, TTFT `4.67 -> 2.27 s` = `2.05×`)**, 32K needle prefill **`206.8 tok/s` (`147.9 s`, `+36%`)**, Vision + `12/12` QA PASS. [Report](results/2026-12-15-inkling2-turbo-v2/README.md).

- **Native Metal `oMLX 0.8.6rc2` + `--ple mmap` (`+51.5%` GPU KV pool):** validated with prebuilt `omlx 0.8.6rc2` native Metal kernels (`fa256_attention`, `sparse_index`, `quant_matmul`, `oqh`, `moe_staging`) and `--ple mmap`, shrinking resident model weights from `31.97` to **`20.04 GiB`** and expanding the live GPU KV pool from `23.13` to **`35.05 GiB`** (**~4.00M unique live tokens** per 64 GB Mac Studio).
- **Wave 1 — Adaptive prefill chunking & zero-stall async NVMe prefix cache (`server.py`, `prefix_cache.py`):** `--prefill-chunk 0` (`auto`: `1024` on `32+ GB`, `256` on `<=24 GB`), pure-host background Safetensors NVMe writer thread (`NUEMAC_ASYNC_DISK_WRITE=1`) eliminating synchronous disk stalls during decode, restart-safe LRU `mtime` persistence (`0.551 s` cold-restart restore), mid-prefill stride disk cap (`<= 16,384` tokens), and `_pool_off` oversized scratch cleanup.
- **Wave 2A — O(1) Paged KV Pool (`_PagedRaggedQ8KV`, `PAGE_SIZE=256`, `q8kv.py`):** zero-copy aligned shared-prefix page refcounting and **`0.008 ms` `filter()`** (bit-exact parity on MLX).
- **Wave 2B — Native Metal Sparse Indexer Top-K + 2-Block Sparse Prefill (`q8kv.py`, `qsa8.py`):** wired `sparse_index.fast.qsa_topk_indices` (`1.28–1.33×` faster, bit-exact, pre-sorted) and 2-block cooperative `_PREFILL_SPARSE_2BLK` Metal kernel (`max_abs_err = 0.000000`).
- **Wave 2C — Equal-Width Zero-Padding Packed Multi-Request Prefill (`server.py`, `q8kv.py`):** `_prefill_packed` cuts `N=8..32` burst TTFT p95 by **`30–41%`** (`5.64 s -> 3.65 s` at `N=32`) and boosts solo prefill to **`1,612 tok/s`** (**`1,350 tok/s` under 4 active decoders**, **`2.08×`**) and `N=32` decode to **`475.1 tok/s`** (`+4.2%`).
- **Wave 3 — DFlash2 v2 Opt-In Speculative Engine (`dflash2.py`):** 4-bit affine draft quantization (`0.79 -> 0.22 GB`), zero-copy active-vocab pruned draft `lm_head` (`40.6%` of 248K vocab; full 248K target verify), per-request Bayesian `AdaptiveKController` (`k in 1..7`), and async `BatchedDraftKV` commit (`165.2 median / 208.1 peak tok/s` solo code; `270.4 wall / 308.5 effective tok/s` at `N=4` code).
- **MLX `ArraysCache` Slice-Alias Fix (`DecodeBatch.release_many` + `mx.take`):** eliminated `+25.7 GiB` peak GPU spike (`55.61 -> 29.89 GiB`) and `+13.3 GiB` zombie idle memory (`35.67 -> 22.38 GiB`) on simultaneous `N=32` completions. Added `22/22` unit tests (`tests/test_turbo_v2.py`) and benchmark gate (`bench/studio_v2_gate.py`). [Report](results/2026-12-15-qwen4-studio-turbo-v2/README.md).

## Unreleased: Nuemac Turbo for Inkling 2 Mini (16 GB M4 & 24 GB M4 Pro)

- **`K8V4` asymmetric global KV cache (`--kv-bits 4` default; `--kv-bits 8` fallback) across `q8attn.py`, `slots.py`,
  and `fastpath.py`:** stores the 8 global visits at 8-bit K + 4-bit V (group 64, coalesced `ushort` Metal loads),
  cutting global KV from **`17.0 -> 13.0 KiB/tok` (`-23.5%`)**, saving `~375 MiB` at 96K on 16 GB Macs and `~1.00 GiB`
  at 256K on 24 GB Macs. Verified teacher-forced **KL vs BF16 = `0.00053` (`100.0%` top-1)** at 4K, **`12/12` QA**,
  and **32K needle PASS**.
- **Batched fused loop-controller Metal kernel (`mixkernel.py` `mix_messages_batch`, `1 <= rows <= 16`):** extends the
  2-launch fused loop mixer from solo decode to batched decode (`2.83 -> 1.07 ms/tok`, `2.63x` at 4 rows, `0.000000`
  max error). Boosts batched decode across both tiers:
  - **24 GB M4 Pro (`Inkling-2-Mini-oQ3e`):** `N=2` **`47.1 -> 55.1 tok/s` (`+17.0%`)**, `N=4` **`56.4 -> 63.2 tok/s`
    (`+12.0%`)**, **`N=8` `71.53 tok/s`** (`+26.8%` over baseline max@4 + `2x` slots).
  - **16 GB M4 (`Inkling-2-Mini-TG-MLX`):** `N=1` **`25.7 -> 26.4` (`+2.4%`)**, `N=2` **`29.7 -> 34.1` (`+15.0%`)**,
    `N=4` **`35.4 -> 39.0 tok/s` (`+10.0%`)**.
- **Two-tier RAM + NVMe prefix cache (`clone_cache`, `serialize_cache`, `deserialize_cache`) + post-prefill
  `WindowKVCache.compact()` (`-190 MiB`/seq on 24 GB):** on 24 GB M4 Pro, **4-agent shared 4.1K prompt burst TTFT p95
  `59.86 s -> 2.23 s` (`26.8x` faster, `8.16x` throughput, `99.5%` hit)**; **4-agent multi-turn TTFT `9.80 s -> 0.44 s`
  (`22.2x` faster, `99.2%` hit)**; **cold-restart NVMe restore in `0.68 s` TTFT (`1.12 s` wall, `19.4x` faster)**.
  [Report](results/2026-12-08-inkling2-turbo/README.md).

## 0.7.4 - 2026-12-07: real HTTP errors, OOM recovery, and 24 GB wired-limit safety

- **Errors are real HTTP errors:** A streaming request that fails before producing output (e.g. Metal `Insufficient Memory`) now returns HTTP `503` (`"code": "out_of_memory"`), `400` for `ContextFull` / `BadRequest`, or `500` otherwise, instead of sending `200 OK` and `[error: ...]` as assistant text — so proxies like LiteLLM retry and fail over cleanly. Failures after streaming starts end with `data: {"error": {...}}` and no `[DONE]`. Keep-alive connections reset per-request response state.
- **No permanent OOM wedge:** When an engine step fails (`_recover_after_error`), Nuemac now evicts all idle prompt-reuse caches (`self.idle`, clearing both `.cache` and `.snap`), releases any lazy vision tower, and calls `mx.clear_cache()`. Previously `self.idle` stayed pinned in GPU memory after a Metal OOM, causing every subsequent request to fail until restart. Cache evictions in `_admit`, `_grow`, and `_finish` also clear `.cache` and `.snap` explicitly.
- **24 GB Macs stay memory-tight even with raised `iogpu.wired_limit_mb`:** Raising `iogpu.wired_limit_mb` to `>= 20 GiB` on a 24 GB Mac no longer flips auto-tuning into 32+ GB mode (`prefill_chunk_alone` 256 -> 1024, MLX cache pool 128 -> 512 MB, resident bf16 vision tower `+607 MiB`), so the higher wired limit actually provides OOM headroom instead of being consumed back by peak prefill allocations. 32 GB+ Macs are unchanged.
- Added unit tests in `tests/test_server_errors.py` covering HTTP error statuses, SSE error events, OOM idle-cache eviction, and tight-memory detection across 16/24/32/64 GB Macs.

## Unreleased: Qwen4-35B-A3B family (experimental)

- New family `qwen4` for `qwen4_moe` (Qwen4-35B-A3B): oMLX's vendored model code (its Qwen3.8 Flash-Next path)
  adapted to the engine. Text only, one request at a time. The model's own caches; snapshots trim the QSA K/V caches
  and keep references to the linear-attention state. Prefill projects only the last position (248K-entry
  vocabulary). Qwen tool calls are parsed with mlx-vlm's qwen3_coder parser, and the open `<think>` the prompt ends
  with is passed on.
- `models/qwen4-35b-a3b-oq6e.conf`: mlx-community's oQ6e build, pinned. Needs a 64 GB Mac and oMLX 0.8.5 + xgrammar
  (manual setup; the installer doesn't do it yet).
- Mac Studio M4 Max 64 GB: 78.4 tok/s decode, prefill 641/613 tok/s at 4K/16K, needle found at 32K, quality check
  12/12. Against Sushi's Qwen3.8-Flash-Next 3bpw with MTP on the same Mac: prose 81.4 vs 63.2, code 81.1 vs 95.3, JSON
  79.4 vs 105.9, and 68.1 vs 56.4 tok/s after a 24K-token prompt.
  [Recipe](docs/recipes/qwen4-35b-a3b.md).
- The family applies oMLX's load-time kernel patches for this model family, as oMLX's own server does: fused Gated
  DeltaNet decode prework, the MoE router / routed-decode / weighted-sum kernels, chunked GDN prefill and the
  256-dim attention kernels (A8 prefill stays off). Decode 78.4 -> 88.1 tok/s; same client: prose 91.0, code 91.1,
  JSON 89.4, 83.0 after a 24K prompt. Quality check 12/12, needle found at 32K.
- `--ple mmap|resident`: where the n-gram embedding table lives. `resident` decodes ~6% faster for ~17 GB more
  memory; the default keeps it memory-mapped, leaving that memory for conversations.
- The family fuses the MoE gate and up projections at load (oMLX's `moe_gate_up_fusion`), which the fused routed-expert
  decode kernel needs to engage. Decode 88.1 -> 101.8 tok/s; same client: prose 104.1, code 104.0, JSON 101.6, 92.5
  after a 24K prompt.
- Faster prompt reading on big Macs: a family can keep a pool of freed buffers between prompt chunks instead of
  clearing it after each one (`PREFILL_POOL_GB`, `--prefill-pool-gb`), and choose its chunk size when nothing else
  is decoding (`PREFILL_CHUNK_ALONE`). Only with a GPU limit of 20 GiB or more; the pool is taken out of the cache
  budget. qwen4 uses 4 GiB and 2048-token chunks: prefill 641/613 -> 804/752 tok/s at 4K/16K, first token after a
  24K prompt 41 -> 28.4 s (Sushi: 36 s), after a 32K prompt 57 -> 42 s. Other families and 16 GB Macs are unchanged.
- MTP drafts: `--draft auto` (the new default) drafts with the checkpoint's own MTP head where the family has one,
  else copies from the context as before; `--draft mtp|copy|off`, `--mtp-depth N` (default 1). qwen4 uses oMLX's
  Lightning MTP head and its speculative-cache rollback; one request decoding alone verifies the pending token and
  the head's draft in one pass. Same client: prose 104.1 -> 115.5, code 104.0 -> 128.5, JSON 101.6 -> 137.8, 92.5 ->
  105.8 after a 24K prompt; bench decode 113.1 tok/s, quality check 12/12, needle found at 32K. The head adds
  0.66 GiB. Greedy replies can differ from plain decode at bf16 near-ties (top-2 logit gap 0.0-0.4).
- Concurrent requests for qwen4: a family can keep a persistent decode batch (`decode_batch`) instead of per-step
  batch views (`batch_cache`, as inkling2 does). qwen4's is one left-padded batch of oMLX's batched caches: a
  request joining is merged in, one leaving (finished, paused, or decoding alone with MTP) is extracted back into its
  own caches, so a step with the same requests copies nothing. The engine keeps the longest requests out of the
  batch when padding them to the longest row would not fit in free memory. 64 GB M4 Max, 400-token replies: 1 / 4 / 8
  requests at once 108 / 196 / 256 tok/s in all (one at a time before: 108 / 102 / 100; oMLX's server 108 / 224 /
  293); first token with 8 at once 14.4 -> 0.8 s. Batched rows agree with decoding alone on 95.6-95.8% of next
  tokens, every disagreement at a top-2 logit gap under 0.9 (median gap 3.5). One request alone: unchanged.
- Fused sampling kernel for batched decode (`engine/nuekernels/sample.py`): one Metal launch samples every row of a
  step (temperature, top-p, min-p, top-k per row) in place of mlx-lm's per-row sampler chain; greedy is argmax.
  +4-7% at 8 requests and +7-10% at 16 with temperature sampling. `NUEMAC_SAMPLE_KERNEL=0` falls back to mlx-lm.
  The HTTP listen backlog is 128 (was 5: a burst of 16 clients' connects was reset). `NUEMAC_PROFILE=1` logs a
  per-step timing breakdown.
- qwen4 reads the n-gram embedding table with one vectorized gather per file (same bytes, bit-identical output):
  decode +4-6% at 1 request, +5% at 8 through the server. `NUEMAC_PLE_FAST=0` restores oMLX's reader.
- `models/qwen4-35b-a3b-oq4e.conf`: mlx-community's oQ4e build (4-bit experts), pinned. Against oQ6e: perplexity
  7.052 vs 7.047, KL 0.056, top-1 agreement 90.0%; decode +13% for one request and +25% at 8.
- 8-bit K/V cache for qwen4, the default (`--kv-bits 8`; `--kv-bits 16` for bf16): the attention layers' K/V as
  8-bit codes with the indexer kept in bf16, 14.5 KB a token against 31.3, so the 21 GiB cache budget holds ~1.56M
  tokens instead of ~720K. A decode batch keeps each row's K/V unpadded in one pool per layer. Three Metal kernels
  (`engine/nuekernels/qsa8.py`: attend, index_scores, gather_dequant; `NUEMAC_QSA8_KERNEL=0` for the MLX route)
  decode straight from the 8-bit codes: 16 rows 1K-30K 306 -> 421 tok/s; through the server 1 / 8 / 16 requests
  129 / 346 / 405 tok/s. KL against the bf16 cache <= 0.018. `python -m nuekernels.test_qsa8` checks the kernels.
- Tool-call arguments are typed from the request's tool schemas (integers, arrays and objects no longer arrive as
  strings); a value that doesn't convert falls back to the untyped parse.
- `--api-key-env NAME`: the server requires the key in that environment variable (`Authorization: Bearer` or
  `x-api-key`, constant-time compare) on every route but `/health`. The key is never on the command line.
- qwen4 maps the reasoning efforts OpenAI-style clients send onto the four its renderer knows (`none` -> off,
  `minimal` -> low, `medium` -> high, `max` -> xhigh; `enable_thinking: false` -> off) instead of failing.
- **Studio Turbo & Aggregate KV Pool upgrades for `qwen4` (1M native context, 32 concurrent slots, `2.65M` active GPU
  KV pool, RAM + NVMe prefix cache, and batched kernel tuning):**
  - **Compacted indexer + `K8V4` asymmetric KV + zero-copy shared-prefix pool + reclaimed prefill pool (`q8kv.py`,
    `nuekernels/qsa8.py`, `qwen4/__init__.py`, `server.py`):**
    - Rolling-tail indexer compaction drops already-pooled raw BF16 indexer keys (keeping `<= 19` tail tokens +
      `0.64 KB/tok` pooled block keys, bit-exact, saving `2.68 KB/tok`).
    - Default `K8V4` (`--kv-bits 4`; `--kv-bits {0,4,8,16}`) stores QSA keys at 8-bit and values at 4-bit (group-64)
      across all 4 Metal kernels (`attend`, `attend_verify`, `prefill_sparse_attend`, `gather_dequant`; max error
      `<= 0.000488`), cutting attention cache from **`14.5 -> 8.75 KB/tok`**. Teacher-forced KL vs BF16 at 6K:
      **`0.00168`** (`100.0%` top-1 agreement); `12/12` QA; `17/18` tool calls (`9/9` native).
    - Zero-copy shared-prefix deduplication in `_RaggedQ8KV` stores one shared prefix slab per prefix key in the active
      decode pool instead of duplicating it per lane (`32` lanes sharing `6,144` tokens: **`518.8 MiB` vs `1,720.3 MiB`**,
      `3.3x` smaller), with shared-prefix-aware budget accounting.
    - Reclaiming `2.0 GiB` from `PREFILL_POOL_GB` (`4.0 -> 2.0 GiB`) lifts the active GPU cache budget on 64 GB Macs
      from **`21.13 -> 23.13 GiB`** (`~2.54M–2.65M` active GPU tokens per Studio, `+79%` raw capacity, and `5M–8M+`
      effective tokens with shared-prefix dedup across 32 agents).
  - **Direct 8-bit/4-bit sparse QSA prefill (`nuekernels/qsa8.py` `prefill_sparse_attend`, `q8kv.py`):** prefill reads
    only the indexer-selected 4-token blocks straight from quantized K/V instead of dequantizing the entire cache to
    BF16 per chunk (eliminating the 5–10 GiB transient OOM past 256K) and caps the FP32 indexer score tile to <= 64 MiB.
    Unlocks Qwen4's native **1,048,576 (1M) context** (`BANDS` extended to `1048576`) on 64 GB Macs with zero quality
    loss: verified **520,452-token needle recall PASS** at **992.4 tok/s** sustained prefill (**`47.88 GiB`** peak GPU
    memory, `10.7 GiB` headroom remaining).
  - **Two-tier RAM + NVMe prefix checkpoint cache (`engine/prefix_cache.py`, `--prefix-cache-dir`, `--prefix-cache-gb`,
    `--prefix-checkpoint-stride`, `--keep-caches` auto=16 on 32+ GB):** longest-prefix SHA-256 checkpoint matching
    across RAM (shared-prefix cloning for concurrent agents) and persistent `.safetensors` NVMe storage (with FP16 GDN
    state compression on disk, restored to FP32 on GPU load). Head-to-head on Studio 2 vs Studio 1 baseline: **6-agent
    4.5K multi-turn TTFT `6.35 s -> 0.095 s` (`66.8x` faster, `99.6%` cache hit)**; **8-agent shared 3.2K system-prompt
    burst TTFT p95 `42.05 s -> 6.49 s` (`6.5x` faster, `90.2%` cache hit, `5.12x` throughput)**; cold-restart NVMe
    restore of 4,096 tokens + delta + reply in **`0.90 s`**.
  - **Batched HC/MoE/GDN tuning + prefill scheduling (`engine/families/qwen4/turbo.py`, `server.py`):** switches HC
    mixers past 8 rows to batched weight-sharing `prefill_forward`, extends both oMLX's 2-launch fused MoE window and
    fused batched GDN decode kernel (`_QWEN4_BATCH_DECODE_MAX_ROWS`) to **32 lanes** (unlocking `--slots 32`), skips
    `lm_head` on intermediate prefill chunks, raises `PREFILL_CHUNK_ALONE` to 4096, and schedules prefill
    Shortest-Remaining-Prefill-First (SRPF). Aggregate decode scales **`401.5 -> 413.4` (`N=16`) -> `433.8` (`N=24`)
    -> `456.1 tok/s` (`N=32`, `+13.6%` over baseline max@16 + `2x` slots)**, `12/12` QA.
    [K8V4 Results](results/2026-12-08-qwen4-studio-turbo-k8v4.json) |
    [K8V8 Results](results/2026-12-08-qwen4-studio-turbo-vs-baseline.json).
- Batched DFlash2 speculative decoding for `qwen4` (opt-in via `--draft dflash2 --draft-model <path>`, optional
  `--dflash2-k N`, telemetry at `GET /status`): runs `RadixArk/Qwen4-35B-A3B-Dflash2` (Apache-2.0) across 1–16
  concurrent lanes with exact hyper-connection capture (`layers[20,24,28,32,36]`), fused Metal GDN commit+verify
  (`engine/nuekernels/gdn_verify.py`), GQA-8 KV-shared 8-bit QSA verify (`engine/nuekernels/qsa8.py`), fused sparse-q
  speculative rejection sampling and radix `top16_rows` (`engine/nuekernels/sample.py`), `SwitchGLU` pad-to-128 tiled
  grouped-GEMM dispatch, and an adaptive pre-draft `k` controller. Verified 12/12 QA, 18/18 tool calls, exact greedy
  and sampled distribution, and 16/16 unit tests. On M4 Max 64 GB head-to-head vs baseline: `270.2 vs 153.0 tok/s`
  (`1.77x`) on Splash-comparable code N=1, `201.3 vs 154.3` (`1.30x`) on pure code N=1, `265.4 vs 243.6` (`1.09x`) at
  N=4, and `655.8 tok/s` steady-state on uniform boilerplate code at N=16; at `N = 8..16` on diverse coding/agent/prose
  workloads, plain batching remains faster (`385-403` vs `334-364 tok/s`) due to M4 Max's `4.35x` step-cost roofline, so
  `--draft auto` keeps `mtp` as the default. [Results](results/2026-12-08-qwen4-dflash2/README.md).
- Bake-off against Sushi's Qwen3.8-Flash-Next 3bpw on a second identical Mac Studio, same harness at the same time:
  same quality (QA 12/12 both, reasoning 28/28 both, coding 10/12 vs 11/12, tool calls 18/18 vs 12/12, two-hop recall
  at 99K both), ~2.2x faster end to end (394 vs 863 s for 66 requests). Tech Guard's Mac Studio now serves it in
  place of Sushi. [Results](results/2026-12-05-qwen4-vs-sushi-bakeoff/).

## 0.7.3 - 2026-11-23: room for macOS on 16 GB Macs

- The engine plans its memory within RAM minus 3 GiB (`--mem-headroom-gb`), not just the GPU limit. GPU memory is
  wired, so on a 16 GB Mac (limit 14.5 GB) macOS was left ~1.5 GB: under an agent workload every other process ran
  from swap (all of them together held 745 MB), and prompts stalled for up to a minute. The cut comes out of the
  kept-conversation budget (2.3 -> 1.84 GiB on the 16 GB build); one full 96K-token conversation always fits.
- Below a 20 GiB GPU limit MLX keeps at most 128 MB of freed buffers (was 512 MB, wired and not in the peak
  figures). 24 GB+ Macs: unchanged (their GPU limit already leaves macOS 3 GB).

## 0.7.2 - 2026-11-23: no output cap

- A chat request without `max_tokens` is no longer cut at 4,096 tokens: the reply may run to the end of the
  context. Long answers (a whole web page, a rewritten file) came back cut off.
- Caches start at prompt + min(`max_tokens`, 8192) and grow a band at a time as the reply runs on, so a long or
  uncapped request doesn't hold memory other users could start with. Without memory to grow, a reply waits while
  the others run on; alone, it always grows. `--reply-reserve N` sets the starting size.

## 0.7.1 - 2026-11-23: a better 16 GB model, agent installs

- New 16 GB default model `inkling-2-mini-tg`: [Techguardai/Inkling-2-Mini-TG-MLX](https://huggingface.co/Techguardai/Inkling-2-Mini-TG-MLX), Tech Guard's 11.2 GB
  MLX quant of Inkling 2 Mini with per-tensor bits chosen from measured sensitivity (3-bit experts, 2-bit where it
  measured safe, 6/8-bit attention, 4-bit embedding, 6-bit head) plus the released vision tower. Against the
  released model: 94.2% top-1 agreement, KL 0.041 (oQ2.5e: 91.1%, 0.099), for 0.3 GB more. Base M4 16 GB: 27.1
  tok/s prose, 26.2 code, 37.0 total at 4 requests, 44.7 rewriting, a 94K-token prompt in 712 s (needle found),
  quality check 12/12, vision checks 6/6. Existing installs: `nuemac use inkling-2-mini-tg`.
- `install.sh --yes` answers every question, for scripts and AI agents. Without a terminal, sudo is tried
  non-interactively (`sudo -n`); if it can't run, the installer prints `NEEDS A PERSON` and the exact command.
- [AGENTS.md](AGENTS.md): the install, verify and hand-over steps for an AI agent.

## 0.7.0 - 2026-11-23: images

- Inkling 2 Mini reads images. Send OpenAI-style `image_url` parts (base64 `data:` URLs or http(s) links) in user or
  tool messages; both pinned builds ship the vision tower. Each 40 px block of an image is one prompt token (a
  1280x720 screenshot is 576); images over `--max-image-tokens` (2304) are scaled down to fit, EXIF rotation applied.
  `/v1/models` reports `"vision": true`. A build without a vision tower answers an image with a 400.
  - Earlier releases ignored images: the template's image token went in with no picture behind it.
- Where the tower lives (`--vision`): on a 16 GB Mac (GPU limit under 20 GiB) it loads when a prompt's image is first
  read (0.1-0.3 s) and is freed afterwards, so text-only work keeps its memory; on 24 GB it stays loaded. Measured
  on the base M4 16 GB with the 11.2 GB custom build at a 94K-token prompt: decode 15.1 tok/s loaded on demand,
  12.2 with the tower kept resident.
- `--vision-bits` (auto: 8 on 16 GB Macs, as stored on 24 GB): 8-bit linears (325 MiB instead of 607) keep the image
  features at cosine 0.997-0.999 of the released bf16 tower, with the same answers.
- Vision checks (base M4, 6/6 at bf16, 8-bit, and loaded on demand): reading an invoice (number and total), colors
  and positions, counting, the open tickets in a 1280x800 screenshot, a follow-up question reusing the cached
  image, and a different image at the same place (never served from the first image's cache). A 3840x2160 photo
  (scaled to 2304 tokens) takes 4.5 s to encode, 17 s to read in all, and is described correctly.
- Prompt reuse keys each image by its bytes and place: the image tokens are stored as per-image stand-in ids.
  Copy drafting never drafts into them.

## 0.6.1 - 2026-11-23: faster prompt reading on 24 GB Macs

- Bigger prompt steps when nothing is generating (`--prefill-chunk-alone`, auto). While other requests decode,
  prompts are still read 256 tokens at a time so those requests wait at most about one step. With nothing
  decoding there is no one to wait, so a Mac with a GPU limit of 20 GiB or more reads 1024 tokens per step.
  M4 Pro 24 GB (oQ3e): 320 -> 348 tok/s at 1.6K tokens, 329 -> 349 at 6K, 318 -> 337 at 18K, a 120K-token prompt
  in 8.2 min (243 tok/s, needle found); same accuracy (top-1 agreement with 0.6.0 99%); peak GPU memory +1.1-1.7
  GiB. On the 16 GB M4 it was no faster and a 94K prompt ran out of GPU memory, so it keeps 256 there.
- `MLX_MAX_OPS_PER_BUFFER` defaults to 200 (MLX ends a Metal command buffer after 40 ops on M4 chips): M4 Pro
  decode +2%, 4 requests at once +5%. An explicit environment value still wins.
- The output head is only ever lowered to `--head-bits`, never raised: a build that stores it at 4 or 6 bits is
  served as stored.
- Builds whose experts were quantized in a Hadamard-rotated basis (listed in `nuemac_rotation.json`) get their
  inputs rotated to match.
- `MODEL_PATH` in `~/.nuemac/settings` serves your own build of the active model; the installer now keeps other
  settings when it rewrites `PORT`.
- The log shows each prompt's read time and peak GPU memory.

## 0.6.0 - 2026-11-22: copy drafting, oMLX 0.8.3

- Copy drafting: while one request decodes alone, a reply that repeats its context (a rewritten file, an edit,
  quoted code) is drafted from that context and checked up to 16 tokens per forward pass. M4 Pro 24 GB (oQ3e),
  rewriting a 240-line file: 40.8 -> 66.3 tok/s on oMLX 0.8.2 (69.5 at temperature 1), 42.1 -> 69.1 on 0.8.3
  (72.5); ~14 tokens accepted per check. Base M4 16 GB (oQ2.5e): 24.4 -> 43.5. Prose is unchanged, code within 1.5%. Quality check 12/12; 2 and 4
  requests at once unchanged. `--draft off` turns it off.
  - Drafts come only from long exact runs (12 tokens), the lookup never waits on the GPU, and temperature
    sampling stays exact (each drafted token is kept only if it equals the token the request's sampler draws).
  - A check's rows read the 8-bit global cache directly (`q8_rows_attention`), checked against oMLX's reference
    attention (1.2% relative, bf16 rounding).
  - As with batching, greedy text after a drafted stretch may differ from 0.5.0's (different rounding).
  - Response `timings` gain `draft_checks`, `draft_n`, `draft_accepted`.
- oMLX 0.8.3 support (0.8.2 still works): 0.8.3 maps cache entries to layer visits itself, and Nuemac now hands
  its per-visit caches through. On 0.8.3 Nuemac decodes ~2.5% faster (M4 Pro 43.8 tok/s) and reads prompts ~12%
  faster. Homebrew still installs 0.8.2.

## 0.5.0 - 2026-11-22: continuous batching

Several requests run at once: they join and leave one decode batch between steps (vLLM-style iteration-level
scheduling). Measured on the M4 Pro 24 GB (oQ3e, 200-token greedy replies, short prompts):
one request 42.2-42.6 tok/s, the same text as 0.4.0; 2 at once 45.7 tok/s total (~24 each); 4 at once 60.4 total
(~16 each). Base M4 16 GB (oQ2.5e): 25.5 alone, the same text as 0.4.0; 29.1 total for 2; 36.3 total for 4.
Two quality checks run at the same time score 12/12 each on both Macs.
- `engine/server.py`: an engine thread owns every MLX call and schedules sequences; HTTP threads submit requests
  and read their events (streamed deltas, done, error). A client that disconnects cancels its request.
- Prompts prefill in chunks taking turns with decoding, so streams keep flowing: a 39K-token prompt prefilled while
  another reply streamed 636 chunks, the longest gap 0.95 s (one chunk); 1.5 s on the base M4.
- Each sequence keeps its own caches, sized to prompt + max_tokens in bands (4K to 512K). A request waits when its
  cache would not fit the memory budget; finished conversations' caches stay for prompt reuse while memory allows.
- One request alone still runs the compiled decode step. A batched step runs the projections, experts and head
  for all rows at once and every row's attention in one launch (`engine/families/inkling2/slots.py`, adapted from
  mlx-serve's Inkling 2 slots kernel, MIT): -4.5% step time at 4 rows. Most of a batched step is expert reads (4
  rows touch ~29 of 128 experts a visit), so throughput grows ~1.4x at 4 rows, not 4x.
- Greedy output is not batch-invariant: a row batched with others can take different tokens than it would alone
  (kernel numerics), as in other batching servers.
- `--slots N` (default 4; 1 = one request at a time), `--keep-caches N` (default 2), `NUEMAC_NO_SLOTS_KERNEL=1`.

## 0.4.0 - 2026-11-21: less per-token overhead

Lossless decode speed-ups (same greedy tokens), end to end through the server:
M4 Pro 24 GB 35.9 -> 42.3 tok/s (32K: 29.4 -> 33.8); base M4 16 GB 23.5 -> 25.9 tok/s (32K: 18.8 -> 20.7).
12/12 on both (`nuemac bench --depth 32768`, results/2026-11-21-nuemac-0.4.0-*.json).
- The decode loop queues the next step before waiting for the current token. It used to wait first, leaving the
  GPU idle while Python built the next graph (~2.8 ms per token on an M4 Pro): 35.9 -> 39.4 tok/s.
- Compiled decode step (`engine/families/inkling2/fastpath.py`): fixed-shape caches (a ring for the window
  visits, in-place 8-bit writes for the global ones, a fixed split-K grid per context band) so one `mx.compile`
  graph serves every token. `--no-compiled-decode` turns it off.
- Fused loop-controller mixing (two Metal kernels instead of ~12 ops, 48 times a token) and window attention as a
  split-K kernel over the ring.
- `--attn-bits 6` (opt-in) requantizes the attention projections: +3.9% (43.7 tok/s on the M4 Pro), mean KL 0.0057
  against 8-bit where re-rounding alone gives 0.0045. Off by default.
- Debug switches: `NUEMAC_NO_FUSED_MIX=1`, `NUEMAC_NO_RING_KERNEL=1`.

## 0.3.2 - 2026-11-21

- Fix: multi-step tool use. OpenAI clients send an assistant tool call's arguments back as a JSON string; Inkling's
  chat template raised on that and the server dropped the connection, so agents (Hermes) failed on the turn after
  their first tool call. The server now parses those arguments before applying the template.
- Errors in a request now come back as an HTTP 500 with the message instead of a dropped connection.

## 0.3.1 - 2026-11-21: 24 GB Macs

- New model `inkling-2-mini-oq3e`: Inkling 2 Mini oQ3e at 256K context for 24 GB Macs. On a Mac mini M4 Pro
  (16-core GPU, 24 GB): 35.6 tok/s decode, 319/301 tok/s prefill, 29.4 tok/s at 32K, 21.4 at 120K, 12/12, both
  needles found. The installer picks it by default on Macs with 24 GB or more.
- The GPU-limit step uses each model's need (`GPU_MB` in its conf) instead of a fixed 14.5 GB, and the boot job
  keeps that value. Models can set a minimum memory (`MIN_MEM_MB`).

## 0.3.0 - 2026-11-21: Nuemac

- The project is now an engine with model families and recipes, following TensorFold's layout:
  - `engine/server.py` is model-agnostic;
  - `engine/families/inkling2/` holds everything Inkling-specific;
  - `nuemac` replaces the `mini-llm` CLI, with a new `models` command;
  - docs gain `supported-models.md` and `recipes/`.
- Inkling 2 Mini reads fewer bytes per token:
  - the loop controllers stay bf16 instead of fp32 copies; greedy tokens are unchanged;
  - the output head is requantized from 8 to 6 bits at load (`--head-bits`). Mean KL 0.00027 against the
    8-bit head, against a 0.00008 noise floor.
  - Decode went from 22.4 to 23.5 tok/s, and 32K decode from 17.9 to 18.8; quality check 12/12.
- The installer reuses an earlier `inkling2-mini-mac-recipe` install's verified model files and stops its
  `mini-llm` service.
- The llama.cpp and Ternary Bonsai builds are no longer installable models here. They stay as comparison
  numbers; the original recipe repo still installs them.

## 0.2.0 - 2026-11-21

- Decode-attention kernel tuned: it prefetches the next key, rescales only when the running max changes, and
  merges partials and the sink in one kernel. 96K: 22.3 -> 20.3 ms per token for the 8 global passes
  (77 -> 84 GB/s; the floor is 15.4 ms).
- Used above 12K tokens. Below that the plain MLX path wins end to end (A/B: the kernel at every depth cost
  0.8 tok/s at short context).

## 0.1.0 - 2026-11-21

- Inkling 2 Mini at 96K on MLX, on a 16 GB Mac:
  - window caches for the 40 sliding passes;
  - 8-bit preallocated caches for the 8 global passes;
  - a split-K Metal decode kernel.
- Results: 22.4 tok/s decode (llama.cpp: 17.25), prefill 190 / 175 tok/s (68 / 61), 94K prompt answered after
  11.7 min (42.6).
- Single-stream server with llama-server and OpenAI APIs, a one-command installer, and the benchmark.
