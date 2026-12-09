# Nuemac

**Private inference at the edge.**

<p align="center"><img src="docs/assets/infographic-turbo.png" alt="Nuemac Turbo across 16 GB M4 Mac mini (27.1 tok/s solo, 39.0 at 4 agents, 96K ctx), 24 GB M4 Pro (42.5 solo, 71.5 at 8 agents, 256K ctx), and 64 GB M4 Max Mac Studio (131 solo, 270.2 w/ DFlash2, 456.1 at 32 agents, 1M ctx, 2.55M-4.5M+ GPU KV pool)" width="880"></p>

Nuemac gives the Mac you already own a new life as a private AI machine — from a **16 GB Mac mini** up to a
**64 GB Mac Studio**. It's a local LLM engine for Apple Silicon that tunes its KV-cache layout and Metal kernels for
each model and hardware tier, served as an OpenAI-compatible API on your own machine:

- **16 GB M4 Mac mini / Air / Pro (`inkling-2-mini-tg`, Nuemac Turbo):** 26.4–27.1 tok/s decode, 96K context + images, **up to 4 users/agents** (**39.0 tok/s** total, `+10–15%` batched), `K8V4` (`-23.5%` global KV), RAM + NVMe prefix cache, 94.2% match to the full model.
- **24 GB M4 Pro Mac mini / MacBook Pro (`inkling-2-mini-oq3e`, Nuemac Turbo):** 42.5 tok/s decode, 256K context + images, **up to 8 concurrent agents** (**71.5 tok/s** total, `+12–27%` batched), `K8V4` (`~660K+` live GPU KV pool) + NVMe prefix cache, **0.44 s** multi-turn TTFT (`22.2×` faster) and **2.23 s** 4-agent burst TTFT (`26.8×` faster).
- **64 GB M4 Max Mac Studio — Nuemac Turbo (`qwen4-35b-a3b-oq4e`):** **131.0 tok/s** single-user decode (**270.2 tok/s** on code with opt-in `--draft dflash2`), **up to 32 concurrent agents** (**456.1 tok/s** aggregate), **1M native context**, **2.55M–2.76M** unique live GPU KV pool (`3.3×` smaller with shared prefixes) + **32+ GiB** NVMe prefix cache, **0.095 s** next-turn TTFT.

Prompts, documents and answers never leave your machine, and there's no per-token bill.

Under the hood it runs on [MLX](https://github.com/ml-explore/mlx), with its own KV-cache layouts and Metal
kernels for each model family. One command installs it and a model, and one more benchmarks it on your Mac.

```bash
curl -fsSL https://raw.githubusercontent.com/TechGuardCoders/nuemac/main/install.sh | bash
```

Installing with an AI agent? Tell it: *"Install Nuemac by following
https://github.com/TechGuardCoders/nuemac/blob/main/AGENTS.md"*. The steps are non-interactive (`--yes`), except
one `sudo` line it hands back to you when the Mac needs it.

Landing page: <https://techguardcoders.github.io/nuemac/>

## Made for the 16 GB M4

The best way to run Inkling 2 Mini on a 16 GB M4 Mac: the default build is [our own quantization](https://huggingface.co/Techguardai/Inkling-2-Mini-TG-MLX), the
most accurate MLX build we measured that fits in 16 GB (94.2% next-token match, against 91.1% for the next best),
at 27.1 tok/s with a 96K-token context and images on a base Mac mini, the fastest way we found to run the model.
(Some llama.cpp GGUF builds score closer to the full model, but run at 17 tok/s and take 42 minutes to read a long
prompt.)

The package follows memory. A 16 GB M4 Mac mini and a 16 GB M4 MacBook Air install the same build. The full device list, with a command and an agent prompt for each Mac, is on the [landing page](docs/index.html#devices).

| Mac | Memory | Build |
| --- | --- | --- |
| Mac mini, MacBook Air 13" and 15", MacBook Pro 14", iMac 24" (M4) | 16 GB | **`inkling-2-mini-tg`**. Measured on the Mac mini (10-core GPU): every 16 GB number below. The Air is fanless, so a long run can slow as it warms. An 8-core GPU reads prompts slower; decode stays close. |
| Those same M4 Macs | 24 or 32 GB | **`inkling-2-mini-oq3e`** (256K). The installer picks this at 24 GB or more. |
| Mac mini (M4 Pro); MacBook Pro 14" and 16" (M4 Pro) | 24 or 48 GB; mini also 64 GB | **`inkling-2-mini-oq3e`**. Measured on the 24 GB Mac mini, 16-core GPU. A 64 GB M4 Pro mini stays on this package. Turbo below is the M4 Max build. |
| MacBook Pro 14" and 16", Mac Studio (M4 Max) | 36 or 48 GB | **`inkling-2-mini-oq3e`**. Under the 64 GB floor for Qwen4. |
| Mac Studio and MacBook Pro 14" and 16" (M4 Max, 40-core GPU) | 64 or 128 GB | **`qwen4-35b-a3b-oq4e`**, manual setup. Measured on the 64 GB Mac Studio: **131.0 tok/s** solo (**270.2** with DFlash2), **456.1 tok/s** at 32 agents, **1M** context. The installer still stops on this model. |
| M1, M2, M3, M5, and M6 Macs | 16 GB, or 24 GB and up | Same rule: under 24 GB gets `inkling-2-mini-tg`, 24 GB and up gets `inkling-2-mini-oq3e`. Not measured. `nuemac bench` on that Mac. |

Base M4 reads memory at 120 GB/s and decode follows memory bandwidth, so 8-core-GPU models should decode close to
the Mac mini; prompt reading scales with GPU cores. The 16 GB build needs the GPU memory limit raised to 14.5 GB.
The 24 GB build asks for 19.3 GB. Qwen4 on a 64 GB M4 Max uses 60 GB, and that `sudo` line still needs a person.
Close big apps while the model runs. iPads with M4 run iPadOS, which Nuemac does not support.

## Why Nuemac is different

General-purpose engines like llama.cpp, mlx-lm and oMLX run thousands of models with one shared set of machinery.
That breadth is their strength. It also leaves memory and speed unused for any single model on a small machine.

Nuemac works the other way round. Each supported model gets its own cache layout, kernels and weight trims,
designed from that model's architecture and measured on the Mac it targets. Here is what that did for Inkling 2
Mini, Thinking Machines' 26.4B-parameter looped mixture-of-experts model, within a day of its release.

**Half the memory its makers ask for.** The model card lists "Apple silicon devices with 32GB or more". Nuemac
runs it on a base 16 GB Mac mini with a 96K-token context, and 10-13% of memory still free under load.

**Long context without giving up speed.** On 16 GB the other paths each gave something up:

| on a 16 GB M4 Mac mini | stock MLX port (oMLX) | llama.cpp | **Nuemac** |
| --- | --- | --- | --- |
| longest context that fits | ~7K tokens | 96K | **96K** |
| decode, short prompt | 24.8 tok/s | 17.3 tok/s | **25.9 tok/s** |
| prompt reading | ~188 tok/s | 68 tok/s | **191 tok/s** |
| a 94K-token prompt: first word after | doesn't fit | 42.6 min | **11.8 min** (0.3.0) |

**Built around the model's own shape.** Inkling runs its middle layers three times per token: 48 attention passes,
and 40 of them only ever look back 1,024 tokens. Nuemac keeps full history only for the 8 passes that read it, and
stores it at 8 bits. A Metal kernel written for exactly this layout, with Inkling's relative-position bias and
attention sink built in, reads that history straight from the 8-bit codes. At 96K that is 20 ms per token, where
plain MLX operations took 73 ms. The stock port kept full history on all 48 passes, about 192 KB per token.

**Measured down to the byte.** Profiling a whole token showed the expert kernels already running near the chip's
bandwidth, so the last gain came from reading less. The loop controllers stay at their native bf16 instead of
fp32 copies, and the output head is cut to 6 bits after measuring it (KL 0.0003 against the 8-bit head). Together
that is +5% decode with the same answers.

**Every number can be checked.**
- A quality gate before any speed claim: 12 known-answer questions, a fact planted at depth, and token-for-token
  agreement with the reference implementation.
- An alternating end-to-end A/B for every engine change. One kernel won in isolation but lost on short prompts,
  so it now only switches on above 12K tokens.
- The raw results are in [`results/`](results/). The experiments that failed are written up next to the ones that
  worked, in the [recipe](docs/recipes/inkling-2-mini.md).

**Several users at once (Nuemac Turbo).** Up to **4 requests** on 16 GB and **8 requests** on 24 GB run together
(continuous batching with `K8V4` global KV and the batched fused loop-mixer `mix_messages_batch`):

| short prompts, 200-token replies | 16 GB M4 Mac mini (`Nuemac Turbo`) | 24 GB M4 Pro Mac mini (`Nuemac Turbo`) |
| --- | --- | --- |
| 1 request | **26.4 tok/s** | **41.9–42.5 tok/s** |
| 2 at once, total | **34.1 tok/s** (`+15%` vs `0.7.4`) | **55.1 tok/s** (`+17%` vs `0.7.4`) |
| 4 at once, total | **39.0 tok/s** (`+10%` vs `0.7.4`) | **63.2 tok/s** (`+12%` vs `0.7.4`) |
| 8 at once, total | — | **71.5 tok/s** (`+27%` vs `0.7.4` max@4; beats `mlx-serve` 70.4) |
| 4-agent shared 4.1K prompt burst (TTFT p95) | — | **2.23 s** (`26.8×` vs `59.9 s`, `99.5%` hit) |
| 4-agent multi-turn (3.2K ctx, Turn 2 TTFT) | — | **0.44 s** (`22.2×` vs `9.80 s`, `99.2%` hit) |
| cold-restart NVMe prefix restore (4K + reply) | — | **0.68 s TTFT** (`19.4×` vs `13.2 s` cold prefill) |

Details & raw numbers: [Inkling 2 Turbo report](results/2026-12-08-inkling2-turbo/README.md) ·
[concurrent requests](docs/recipes/inkling-2-mini.md#concurrent-requests-050).

**Built for agents.** An agent resends its whole conversation every turn. Nuemac keeps each conversation's cache
(its 8-bit, windowed layout is ~17 KB per token, against ~192 KB in a stock layout), so a new turn reads only the
new tokens. On the 24 GB M4 Pro, with a 10.9K-token system prompt and six turns:

| agent session, M4 Pro 24 GB, same weights | **Nuemac** | mlx-serve |
| --- | --- | --- |
| first turn: time to first token | 32.3 s | 29.4 s |
| each later turn: time to first token | **0.5 s** (10.9K tokens reused) | 30.2 s (whole prompt read again) |
| six turns in all | **52 s** | 195 s |

mlx-serve sizes its prompt cache from what its context reservation leaves; on 24 GB that came to 0-236 MB at a
64K-256K context, too small for any of these prompts even with `--prefix-cache-mem 6GB`.

**It reads images** (0.7.0). Send `image_url` parts (base64 `data:` URLs or http(s) links); each 40 px block of an
image is one prompt token, so a 1280x720 screenshot is 576. On a 16 GB Mac the vision tower (8-bit, 325 MiB) loads
when an image arrives, in 0.1-0.3 s, and is freed afterwards, so long text keeps its memory: decode at a 94K-token
prompt stays at 15.1 tok/s (12.2 with the tower kept loaded). Checks, 6/6 on both Macs: the number and total on an
invoice, colors and positions, counting, the open tickets in a 1280x800 screenshot, a follow-up question that reuses
the cached image, and a different image at the same place that must not. A 3840x2160 photo is scaled to 2,304
tokens and described correctly. [Details](docs/recipes/inkling-2-mini.md#images-070).

**Private by construction.** The server listens on loopback only (`127.0.0.1`). While serving, it held no
connections beyond its own local clients. Weights are downloaded once, at install. There's no account, no
telemetry and no per-token bill.

## Supported models

| Model | Machine checked | Speed | Recipe |
| --- | --- | --- | --- |
| **Qwen4-35B-A3B** (oQ4e), **Nuemac Turbo** — **1M native context**, **32 concurrent slots**, `K8V4` (`8.75 KiB/tok`), RAM + NVMe prefix cache: `qwen4-35b-a3b-oq4e` | Mac Studio M4 Max, 64 GB | **131.0 tok/s** single-user (**270.2 tok/s** w/ opt-in DFlash2 on code); **456.1 tok/s** aggregate at 32 slots; **0.095 s** multi-turn TTFT (`66.8x`); **520K-token needle PASS** (`47.88 GiB` peak); **2.55M–2.76M** unique GPU KV pool (`5M+` shared) | [qwen4-35b-a3b](docs/recipes/qwen4-35b-a3b.md) / [report](results/2026-12-08-qwen4-studio-turbo/README.md) |
| **Inkling 2 Mini**, [Tech Guard MLX quant](https://huggingface.co/Techguardai/Inkling-2-Mini-TG-MLX) (11.2 GB, 94.2% match to the full model), **Nuemac Turbo** `K8V4`, 96K context, text + images: `inkling-2-mini-tg` (16 GB default) | Mac mini M4, 16 GB | **26.4–27.1 tok/s** decode; **34.1 / 39.0 tok/s** total at 2 / 4 requests (`+10–15%`); 44.7 tok/s rewriting a file; `-23.5%` global KV + NVMe prefix cache | [inkling-2-mini](docs/recipes/inkling-2-mini.md) / [report](results/2026-12-08-inkling2-turbo/README.md) |
| **Inkling 2 Mini**, mlx-community oQ2.5e (91.1% match), 96K context, text + images: `inkling-2-mini` (16 GB default until 0.7.1) | Mac mini M4, 16 GB | **25.9 tok/s** decode, 191 tok/s prefill, 20.7 tok/s at 32K; 36.3 tok/s total at 4 requests; 43.5 tok/s rewriting a file | [inkling-2-mini](docs/recipes/inkling-2-mini.md) |
| **Inkling 2 Mini**, MLX oQ3e, **Nuemac Turbo** `K8V4`, 256K context, **up to 8 slots**, RAM + NVMe prefix cache, text + images: `inkling-2-mini-oq3e` | Mac mini M4 Pro, 24 GB | **42.5 tok/s** decode; **55.1 / 63.2 / 71.5 tok/s** total at 2 / 4 / 8 requests (`+12–27%`); **0.44 s** multi-turn TTFT (`22.2×`); **2.23 s** 4-agent burst TTFT (`26.8×`); **0.68 s** cold NVMe restore | [inkling-2-mini, 24 GB](docs/recipes/inkling-2-mini.md#24-gb-m4-pro-256k-context) / [report](results/2026-12-08-inkling2-turbo/README.md) |

The installer picks the build for your Mac's memory: the 16 GB build below 24 GB, the 256K build at 24 GB or more.

Pinned downloads, memory needs and limits: [docs/supported-models.md](docs/supported-models.md). How a model
gets here: [adding a family](docs/recipes/adding-a-family.md).

## Nuemac Turbo: Qwen4-35B-A3B on a single 64 GB Mac Studio (M4 Max)

If you have a **single 64 GB Mac Studio M4 Max (40-core GPU)**, **Nuemac Turbo** delivers **131.0 tok/s**
single-user decode out of the box (up to **270.2 tok/s** on code with opt-in `--draft dflash2`), and turns one
desktop machine into a multi-agent server that **wins on concurrency**: up to **32 simultaneous users or coding
agents** (**456.1 tok/s** aggregate), a **1,048,576-token (1M) native context**, a **`23.13 GiB` live shared GPU KV
pool** (`2.55M–2.76M` unique live tokens; `3M–4.5M+` effective with shared-prefix deduplication), plus a **32+ GiB
persistent NVMe prefix cache** that survives restarts.

**Where Nuemac Turbo wins:** Fast for a single developer (**131.0 tok/s** standard / **270.2 tok/s** on code with
DFlash2) and built to dominate when **8–32 concurrent agents** hammer one 64 GB Mac at once — where other MLX and
speculative servers cap out at 1–8 lanes. Every agent's conversation stays hot in GPU RAM or NVMe so follow-up turns
answer in **< 0.1 s** instead of re-reading thousands of tokens.

### Single-user & concurrency numbers — one 64 GB Mac Studio M4 Max

Measured on **one** 64 GB Mac Studio M4 Max (40-core GPU, `iogpu.wired_limit_mb=60000`, oMLX `0.8.5`),
`Qwen4-35B-A3B-oQ4e-mtp` with `--ctx 1048576 --slots 32 --kv-bits 4` (`K8V4` + compacted indexer = **`8.75 KiB/tok`**,
`60 MiB` fixed GDN state per active slot):

| Concurrent agents (1 Mac Studio) | Aggregate decode | Avg speed / agent | Burst TTFT p95 | Live GPU KV pool (unique tokens, no sharing) | Avg unique context / agent |
| --- | --- | --- | --- | --- | --- |
| **1 agent** | **131.0 tok/s** *(270.2 w/ DFlash2)* | **131.0 tok/s** | `0.09 s` | **~2.76M tokens** *(1M max/req + idle RAM cache)* | up to **1,048,576** |
| **4 agents** | **251.8 tok/s** *(265.4 w/ DFlash2)* | **63.0 tok/s** | `0.59 s` | **~2.74M tokens** | **~685K / agent** |
| **8 agents** | **345.0 tok/s** | **43.1 tok/s** | `1.29 s` | **~2.71M tokens** | **~339K / agent** |
| **16 agents** | **413.4 tok/s** | **25.8 tok/s** | `2.76 s` | **~2.66M tokens** | **~166K / agent** |
| **24 agents** | **433.8 tok/s** | **18.1 tok/s** | `4.19 s` | **~2.60M tokens** | **~108K / agent** |
| **32 agents** | **456.1 tok/s** | **14.3 tok/s** | `5.64 s` | **~2.55M tokens** *(3M–4.5M+ w/ shared prefix)* | **~80K / agent** *(95K–140K+ shared)* |

### Real-world agent, long-context & quality numbers (single node)

| What matters to users (1× 64 GB Mac Studio M4 Max) | Baseline (`0.7.4`, 16 slots, 256K) | **Nuemac Turbo (`K8V4`, 32 slots, 1M)** | Gain |
| --- | --- | --- | --- |
| **Single-user decode (default MTP / opt-in DFlash2 code)** | `127.7 tok/s` | **`131.0 tok/s`** (**`270.2 tok/s`** w/ `--draft dflash2`) | **+2.6% / 1.77× code** |
| **6-agent multi-turn (4.5K ctx) — next-turn TTFT** | `6.35 s` p50 | **`0.095 s` p50** (`0.104 s` max, `99.6%` cache hit) | **66.8× faster** |
| **8 agents firing at once (shared 3.2K prompt)** | `42.05 s` TTFT p95 (`23.8 tok/s`) | **`6.49 s` TTFT p95 (`121.9 tok/s`, `90.2%` hit)** | **6.5× TTFT / 5.12× tok/s** |
| **Shared-prefix GPU RAM (32 agents × 6K shared prompt)** | `1,720.3 MiB` (duplicated) | **`518.8 MiB`** (zero-copy shared KV slab) | **3.3× less KV RAM** |
| **Cold-restart NVMe prefix restore (4K + 434 delta + reply)** | full re-prefill | **`0.90 s` total** (`32+ GiB` warm NVMe cache) | survives restarts |
| **Half-million-token needle recall (`520,452` tokens)** | OOM past 256K | **PASS** (`992.4 tok/s`, **`47.88 GiB`** / `58.6 GiB` peak) | **10.7 GiB headroom left** |
| **Quality (`nuemac qa` / KL vs BF16 @ 6K / tools)** | 12/12 / `0.00143` (`100%`) | **12/12 / `0.00168` (`100.0%` top-1) / `17/18` tools** (`9/9` native) | zero quality loss |

### Run it on your 64 GB Mac Studio

Needs macOS with oMLX `0.8.5`, `xgrammar`, pinned `Qwen4-35B-A3B-oQ4e-mtp` weights (`models/qwen4-35b-a3b-oq4e.conf`),
and the GPU wired limit set to 60 GB (`sudo sysctl iogpu.wired_limit_mb=60000`):

```bash
cd engine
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

Full setup, hardware headroom, raw JSON, and opt-in DFlash2 notes:
[Studio Turbo report](results/2026-12-08-qwen4-studio-turbo/README.md) ·
[Qwen4 recipe](docs/recipes/qwen4-35b-a3b.md) ·
[DFlash2 report](results/2026-12-08-qwen4-dflash2/README.md).

## Inkling 2 Mini on a 16 GB Mac mini

Same Mac, 96K context on every row, one model loaded, `nuemac bench --depth 32768`, server timings,
2026-11-21. The other two columns are the best builds we found on other engines, kept for comparison.

| | **Nuemac** | llama.cpp b12600 | Ternary Bonsai 2 27B (PrismML llama.cpp) |
| --- | --- | --- | --- |
| decode, short prompt | **25.9 tok/s** | 17.3 tok/s | 10.9 tok/s |
| prefill, 4K / 16K prompt | **191 / 176 tok/s** | 68 / 61 tok/s | 58 / 55 tok/s |
| 32K prompt: first token | **201 s** | 690 s | 647 s |
| 32K prompt: decode | **20.7 tok/s** | 12.2 tok/s | 8.7 tok/s |
| fact planted at 32K | found | found | found |
| 12 known-answer questions | 12/12 | 12/12 | 11/12 |

Nuemac column: 0.4.0. At a nearly full window (a 94K-token prompt, measured on 0.3.0) Nuemac answers after 11.8
minutes and decodes at 13.7 tok/s;
llama.cpp takes 42.6 minutes and decodes at 11.2. Raw results: [`results/`](results/). The llama.cpp and Bonsai setups install from
[inkling2-mini-mac-recipe](https://github.com/TechGuardCoders/inkling2-mini-mac-recipe), where this project
started.

What Nuemac does for this model (details and every experiment in the [recipe](docs/recipes/inkling-2-mini.md)):

1. **Window caches for the 40 sliding-window layer passes.** The stock MLX port kept full history on all 48
   passes (~192 KB per token) and fit ~7K tokens on 16 GB. Output is token-for-token identical.
2. **8-bit keys and values for the 8 global passes**, allocated once: 1.6 GB at 96K.
3. **A split-K Metal decode kernel** that reads that 8-bit cache directly: 20 ms per token at 96K, against
   73 ms for plain MLX ops.
4. **Fewer bytes per token.** The loop controllers stay bf16 instead of fp32 copies, and the output head runs
   at 6 bits (KL 0.0003 against 8-bit). Together: +5% decode.
5. **Continuous batching** (0.5.0): up to 4 requests share each decode step, with every row's attention in one
   Metal launch over its own window and 8-bit caches. 4 at once: 36.3 tok/s total.
6. **Copy drafting** (0.6.0): a reply that repeats its context (a rewritten file, an edit) is drafted from that
   context and checked up to 16 tokens at a time: a file rewrite goes 40.8 -> 66-72 tok/s on the M4 Pro and 24.4 -> 43.5
   on the 16 GB M4, prose unchanged. [Details](docs/recipes/inkling-2-mini.md#copy-drafting-060).

## Against the fastest MLX engine (24 GB M4 Pro)

[mlx-serve](https://github.com/ddalcu/mlx-serve) is a native (Zig) MLX server with its own Inkling 2 kernels. Same
Mac, same oQ3e weights (converted losslessly to its layout), 2026-11-23, mlx-serve v26.11.4-pre-release.1 with its
drafter off (faster on this Mac). Where it wins, we say so:

| M4 Pro 24 GB, same weights | **Nuemac 0.6.1** | mlx-serve |
| --- | --- | --- |
| decode, one request | 42.5 tok/s | **47.7 tok/s** (faster) |
| 4 requests at once, total | 61.5 tok/s | **70.4 tok/s** (faster) |
| prompt reading, 24K tokens | 325 tok/s | **369 tok/s** (faster) |
| rewriting a 240-line file | **69.4 tok/s** (copy drafting) | 43.7 tok/s (its prompt lookup never sped this up) |
| six-turn agent session above | **52 s** | 195 s |
| agreement with the released model (top-1, 10,490 tokens) | 94.5% | 94.6% |
| quality check / tool calls / needle at 24K | 12/12, 6/6, found | 12/12, 6/6, found |

The engines agree with each other on 98.8% of next tokens: the engine costs no accuracy. Its decode lead comes from
native dispatch and fused kernels, and is on our list. On a 16 GB M4 it could not take a 94K-token prompt (it
needed 3.8 GB with 2.3 GB free, with an 11.1 GB build) and ran four requests one after another. Raw numbers:
[`results/2026-11-23-...`](results/2026-11-23-nuemac-0.7.0-images-agents-vs-mlx-serve.json).

## How close to the full model

Agreement with the released model (top-1 next token and KL against its top-20 log-probabilities over 20 prompts,
10,490 reply tokens), same method for every row:

| build | size | top-1 agreement | KL | perplexity |
| --- | --- | --- | --- | --- |
| mlx-community oQ2.5e (the 16 GB download until 0.7.1) | 10.9 GB | 91.1% | 0.099 | +10.7% |
| [Tech Guard quant](https://huggingface.co/Techguardai/Inkling-2-Mini-TG-MLX) (sensitivity-allocated 2- and 3-bit experts; the 16 GB download since 0.7.1) | 11.2 GB | **94.2%** | 0.041 | +4.5% |
| mlx-community oQ3e (the 24 GB download) | 12.3 GB | 94.4% | 0.040 | +4.3% |
| mlx-community oQ4e | 16 GB | 95.6% | 0.024 | +2.6% |

The custom build spends bits where measured sensitivity says the model is fragile and fewer where it isn't, and
reaches oQ3e's accuracy at a size that runs a 96K context on 16 GB (27.1 tok/s decode, 37.0 total at 4 requests,
44.7 rewriting, a 94K-token prompt in 712 s with the needle found). It is published as
[Techguardai/Inkling-2-Mini-TG-MLX](https://huggingface.co/Techguardai/Inkling-2-Mini-TG-MLX) (Apache-2.0) and is the
default on 16 GB Macs from 0.7.1; on an existing install, `nuemac use inkling-2-mini-tg`.

## Requirements

- Apple Silicon Mac, 16 GB or more, macOS 14 or newer, ~14 GB free disk (~16 GB for the 24 GB build).
- [Homebrew](https://brew.sh). The installer adds [oMLX](https://github.com/jundot/omlx) from its tap for MLX,
  mlx-lm and the model code Nuemac runs on.
- The GPU memory limit raised to what the model needs: 14.5 GB on 16 GB Macs (macOS allows ~10.7 GB by
  default), 19.3 GB for the 256K build on 24 GB (default ~16 GB). The installer asks before running
  `sudo sysctl iogpu.wired_limit_mb=...`, and can keep it after reboot.
- Close big apps while it runs. A Docker VM holding 10 GB will not leave room.

## What the installer does

It's a short script, so you can read [`install.sh`](install.sh) first. `--dry-run` prints the plan and stops.
It then:
1. Checks the Mac.
2. Installs oMLX (Homebrew) and Nuemac.
3. Downloads the model from Hugging Face at a pinned revision, checking each file's SHA-256. Downloads resume
   if interrupted.
4. Asks before raising the GPU limit.
5. Starts a login service on `127.0.0.1:8080` (loopback only).
6. Runs 12 known-answer questions, because a fast model that outputs garbage is the most common failure.

If you used the earlier `inkling2-mini-mac-recipe`, the installer reuses its verified model files and stops its
`mini-llm` service.

## Use it

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "inkling-2-mini",
  "messages": [{"role": "user", "content": "Explain mixture-of-experts in two sentences."}]
}'
```

Any OpenAI-compatible client works with base URL `http://127.0.0.1:8080/v1`; the API key can be anything. The
server supports streaming, `reasoning_content`, tool calls and `reasoning_effort` (`low` / `medium` / `high`).
It also speaks llama-server's `/completion` with `timings`. Up to 4 requests run at once (continuous batching,
`--slots`), and each conversation's cache is kept, so a new turn only processes its new tokens. A reply that
repeats its context, such as a rewritten file, is drafted from it (`--draft`, on by default). Images go in as
`image_url` parts (base64 `data:` URLs or http(s) links); the vision tower loads per image on a 16 GB Mac.

| command | what it does |
| --- | --- |
| `nuemac status` | engine, model and server state |
| `nuemac models` | supported models and which are installed |
| `nuemac bench` | decode, prefill and the quality check (~10 min); `--depth 32768` adds a needle test |
| `nuemac stop` / `start` / `restart` / `logs` | the server |
| `nuemac uninstall` | remove the login service (files stay in `~/.nuemac`) |

Settings live in `~/.nuemac/settings` (shell `KEY=value` lines; `nuemac restart` after a change):
`PORT`, `SERVER_ARGS` (extra `engine/server.py` options, e.g. `--slots 2`), and `MODEL_PATH`, a folder holding
your own build of the active model (same family, e.g. a different quantization) to serve instead of the
downloaded weights.

## Repository

```
engine/server.py                 the engine: HTTP APIs, continuous batching, SRPF prefill, multi-turn cache reuse
engine/prefix_cache.py           two-tier RAM + NVMe .safetensors longest-prefix checkpoint cache
engine/families/inkling2/        Inkling 2: cache layout, Metal decode kernels (q8attn.py, slots.py), weight trims
engine/families/qwen4/           Qwen4-35B-A3B: K8V4/compact QSA cache, shared-prefix pool, turbo batching, MTP & DFlash2
engine/nuekernels/               custom Metal kernels (qsa8.py K8V4/K8V8 attend & sparse prefill, sample.py, gdn_verify.py)
models/<model>.conf              pinned weights, file hashes, context, tested oMLX version
bin/nuemac, install.sh           CLI and installer
bench/                           the benchmark (curl + plutil, no Python)
docs/supported-models.md         what runs, on what, with which limits
docs/recipes/                    one page per model, plus how to add a family
results/                         raw benchmark JSON and reports behind every number above
tests/                           HTTP error, OOM recovery, and memory tests without a GPU: python3 -m unittest discover tests
```

## Credits

Nuemac is a thin layer over other people's work. Full notices are in [NOTICE](NOTICE).

- [Thinking Machines Lab](https://huggingface.co/thinkingmachines/Inkling-2-Mini) for Inkling 2 Mini.
- [oMLX](https://github.com/jundot/omlx) for the MLX model code, chat handling and output parser, and (0.8.3,
  [#5528](https://github.com/jundot/omlx/pull/5528)) the context-copy drafting that Nuemac's copy drafter follows.
  [MLX and mlx-lm](https://github.com/ml-explore) are by Apple.
- [mlx-community](https://huggingface.co/mlx-community/Inkling-2-Mini-oQ2.5e-mtp) for the MLX weights.
- [mlx-serve](https://github.com/ddalcu/mlx-serve) by David Dalcu: Nuemac's batched decode attention is adapted
  from its Inkling 2 slots kernel (MIT).
- [TensorFold](https://github.com/ashhart/TensorFold) for the engine-plus-recipes layout this repo follows, and
  [Strata](https://github.com/Niko1221/Strata) for kernel and dispatch ideas.
- Comparison builds: [llama.cpp](https://github.com/ggml-org/llama.cpp),
  [AtomicChat](https://huggingface.co/AtomicChat/Inkling-2-Mini-GGUF),
  [PrismML](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf).
- [Sybil Solutions](https://github.com/sybil-solutions/inference-optimisation-skill) for the tuning method.

## License

Apache-2.0 for Nuemac's engine, kernels, scripts and docs ([LICENSE](LICENSE)). Models and dependencies keep
their own licenses ([NOTICE](NOTICE)). Your numbers will differ: run `nuemac bench`.
