# Nuemac Turbo — Qwen4-35B-A3B on a Single 64 GB Mac Studio M4 Max (2026-12-08)

Single-node evaluation of **Nuemac Turbo** (`K8V4` default, compacted rolling-tail indexer, zero-copy shared-prefix pool, direct quantized sparse QSA prefill, 32-lane fused MoE/GDN decode, and two-tier RAM + NVMe prefix cache) against baseline Nuemac `0.7.4` (`K8V8`, 16 slots, 256K ctx) on **one 64 GB Mac Studio M4 Max**.

**Headline performance on one 64 GB Mac Studio:** **131.0 tok/s** single-user decode out of the box (**270.2 tok/s** on code with opt-in `--draft dflash2`), scaling to **456.1 tok/s across 32 concurrent agents** with a **2.55M–2.76M unique live GPU KV pool** (`3.3×` smaller with shared prefixes), **`0.095 s` next-turn TTFT**, and **520,452-token needle recall PASS** inside a native **1M context**.

- **Single-node hardware:** Mac Studio M4 Max (40-core GPU, 64 GB unified memory, `iogpu.wired_limit_mb=60000`, macOS 27.2.1, oMLX `0.8.5`)
- **Model:** `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` (40 layers: 10 QSA full-attention, 30 GDN linear-attention, native `max_position_embeddings = 1,048,576`)
- **Raw JSON:**
  - [2026-12-08-qwen4-studio-turbo-k8v4.json](../2026-12-08-qwen4-studio-turbo-k8v4.json) (final `K8V4` + 32-lane fused GDN)
  - [2026-12-08-qwen4-studio-turbo-vs-baseline.json](../2026-12-08-qwen4-studio-turbo-vs-baseline.json) (baseline `0.7.4` vs Studio Turbo `K8V8` head-to-head on identical hardware)
  - [2026-12-08-qwen4-dflash2/README.md](../2026-12-08-qwen4-dflash2/README.md) (opt-in batched DFlash2 speculative decoding for 1–4 stream solo code speed)

---

## 1. Headline Numbers (Single 64 GB Mac Studio)

| Metric | Baseline (`0.7.4`, 16 slots, 256K) | Studio Turbo (`K8V4`, 32 slots, 1M) | Gain |
| --- | --- | --- | --- |
| **Max single-request context** | `262,144` (256K) | **`1,048,576` (1M native)** | **4× context** |
| **Max concurrent slots / Studio** | `16` | **`32`** | **2× concurrency** |
| **Attention KV per token** | `14.5 KiB/tok` | **`8.75 KiB/tok`** | **-40% bytes/tok** |
| **Active GPU KV budget / Studio** | `21.13 GiB` | **`23.13 GiB`** (`+2.0 GiB` reclaimed) | **+2.0 GiB GPU RAM** |
| **Raw unique GPU KV pool / Studio** | `~1.45M` tokens | **`~2.55M–2.76M` tokens** | **+79% raw capacity** |
| **Shared-prefix pool (32 lanes × 6,144 shared tok)** | `1,720.3 MiB` | **`518.8 MiB`** (zero-copy slab sharing) | **3.3× smaller** |
| **Warm NVMe prefix cache / Studio** | None | **`32 GiB`** default (`.safetensors` + FP16 GDN) | **~3.5M+ warm tokens** |
| **Peak aggregate decode throughput** | `401.5 tok/s` (`N=16`) | **`456.1 tok/s` (`N=32`)** | **+13.6% + 2× lanes** |
| **6-agent multi-turn (4.5K ctx) Turn 2 TTFT** | `6.35 s` p50 | **`0.095 s` p50** (`0.104 s` max, `99.6%` hit) | **66.8× faster** |
| **8-agent shared 3.2K prompt burst** | `42.05 s` TTFT p95 (`23.8 tok/s`) | **`6.49 s` TTFT p95 (`121.9 tok/s`, `90.2%` hit)** | **6.5× TTFT / 5.12× tok/s** |
| **Cold-restart NVMe restore (4K + 434 delta + 16 reply)** | Full re-prefill | **`0.90 s` total** | Survives restarts |
| **Long-context needle recall** | OOM past 256K | **PASS at `520,452` tokens** (`992.4 tok/s`, `47.88 GiB` peak) | **10.7 GiB headroom left** |

---

## 2. Shared GPU KV Pool Across Concurrent Agents (1 Studio, `23.13 GiB`)

Each active lane holds **`60 MiB`** of fixed FP32 GDN linear-attention state (`30 × 32 × 128 × 128 × 4 B`) plus **`8.75 KiB/token`** of quantized QSA K/V and compacted pooled indexer state (`8.125 KiB` K8V4 + `0.625 KiB` pooled indexer):

| Concurrent Active Agents | Fixed GDN State | Remaining GPU KV Pool | **Unique Active Tokens (no sharing)** | Avg Unique Tokens / Agent |
| --- | --- | --- | --- | --- |
| **1 agent** | `0.06 GiB` | `23.07 GiB` | **`~2.76M` tokens** *(1M max/req + idle RAM cache)* | `1,048,576` max |
| **8 agents** | `0.47 GiB` | `22.66 GiB` | **`~2.71M` tokens** | **`~339K` / agent** |
| **16 agents** | `0.94 GiB` | `22.19 GiB` | **`~2.66M` tokens** | **`~166K` / agent** |
| **32 agents** *(full `--slots 32`)* | `1.88 GiB` | `21.25 GiB` | **`~2.55M` tokens** | **`~80K` / agent** |

With zero-copy shared-prefix slab deduplication in `_RaggedQ8KV`:
- **32 agents sharing a `16K` system/tools prefix:** pays `1 × 16K` (`137 MiB`) instead of `32 × 16K` (`4.27 GiB`) → **`~3.05M` effective live GPU tokens** on one Studio (`~95K` / agent).
- **32 agents sharing a `64K` codebase prefix:** saves `16.5 GiB` → **`~4.5M+` effective live GPU tokens** on one Studio (`~140K` / agent).
- **Across a 2-Studio fleet:** **`~5.1M–5.5M` unique live GPU tokens** (`~6M–9M+` effective with shared-prefix dedup) across **64 concurrent slots**, plus **`64+ GiB` warm NVMe prefix storage**.

---

## 3. Concurrency Sweep (`N = 1 .. 32`, 400-Token Replies, Median of 2 Runs)

| Lanes (`N`) | Studio 1 Baseline (`0.7.4`, K8V8) | Studio 2 Turbo (`K8V8`, `gdn=16`) | Studio 2 Turbo (`K8V4`, `gdn=32`) | Final vs Baseline |
| --- | --- | --- | --- | --- |
| `1` | `127.7 tok/s` dec (`124.2` tot) | `132.4 tok/s` dec (`128.4` tot) | **`131.0 tok/s` dec (`127.2` tot)** | **+2.6%** |
| `4` | `256.9 tok/s` dec (`253.7` tot) | `254.0 tok/s` dec (`250.3` tot) | **`251.8 tok/s` dec (`248.4` tot)** | -2.0% |
| `8` | `347.9 tok/s` dec (`345.1` tot) | `332.1 tok/s` dec (`329.3` tot) | **`345.0 tok/s` dec (`341.9` tot)** | Parity (`hc_max_rows=8`) |
| `16` | `401.5 tok/s` dec (`399.5` tot) | `414.9 tok/s` dec (`412.2` tot) | **`413.4 tok/s` dec (`410.9` tot)** | **+3.0%** |
| `24` | *(capped at 16)* | `421.4 tok/s` dec (`419.5` tot) | **`433.8 tok/s` dec (`431.8` tot)** | **+8.0% over baseline max** |
| `32` | *(capped at 16)* | `436.4 tok/s` dec (`434.8` tot) | **`456.1 tok/s` dec (`454.4` tot)** | **+13.6% over baseline max + 2× slots** |

---

## 4. Multi-Turn, Shared-Prefix Burst, and Long-Context Recall

### Multi-Turn Agent Reuse (6 Agents × ~4.5K Context, Turn 2)
| Metric | Studio 1 Baseline (`0.7.4`) | Studio 2 Turbo (`K8V4`) | Speedup |
| --- | --- | --- | --- |
| Turn 2 TTFT p50 | `6.35 s` | **`0.095 s`** | **66.8× faster** |
| Turn 2 TTFT max | `6.82 s` | **`0.104 s`** | **65.6× faster** |
| Prompt cache hit rate | `0%` *(evicted past 1-slot idle)* | **`99.6%`** | Two-tier RAM + NVMe |

### Shared-Prefix Burst (8 Concurrent Agents × 3.2K Shared System + Tools Prompt)
| Metric | Studio 1 Baseline (`0.7.4`) | Studio 2 Turbo (`K8V4`) | Speedup |
| --- | --- | --- | --- |
| Burst TTFT p50 / p95 | `24.10 s` / `42.05 s` | **`3.52 s` / `6.49 s`** | **6.8× / 6.5× faster** |
| Burst wall time (1,024 out tok) | `43.0 s` | **`8.40 s`** | **5.12× faster** |
| Aggregate throughput | `23.8 tok/s` | **`121.9 tok/s`** | **5.12×** |
| Shared prefix cache hit | `0%` | **`90.2%`** (`32,768 / 36,318` tok) | Shared-prefix cloning |

### Long-Context Needle Recall (Single Request on 64 GB Studio)
| Run | Prompt Tokens | Prefill Speed | Peak GPU RAM | Limit | Result |
| --- | --- | --- | --- | --- | --- |
| Studio Turbo `K8V8` | `380,829` | `1,114.6 tok/s` | `50.86 GiB` | `58.6 GiB` | **PASS** (`847291`) |
| Studio Turbo `K8V4` | **`520,452`** | **`992.4 tok/s`** | **`47.88 GiB`** | `58.6 GiB` | **PASS** (`847291`, **`10.7 GiB` headroom**) |

---

## 5. Quality & Accuracy Gates

| Check | Result |
| --- | --- |
| **Metal kernel accuracy (`qsa8.py` `K8V4` vs exact dequant)** | `gather_dequant`: `0.000000`, `attend`: `0.000488`, `attend_verify`: `0.000061`, `prefill_sparse_attend`: `0.000244` |
| **Teacher-forced KL vs BF16 (6,144 tokens, 32 steps)** | `K8V8 + compact ix`: **`KL = 0.00143`**, **`100.0%` top-1**; `K8V4 + compact ix`: **`KL = 0.00168`**, **`100.0%` top-1** (`KL vs K8V8 = 0.00045`) |
| **12 known-answer QA (`nuemac qa`)** | **`12/12` PASS** |
| **Tool-call bake-off (`PARTS=tools REPS=3`, T=1.0, effort=high)** | **`17/18`** (`9/9` native tools, `3/3` nested args, `3/3` multi-file XML, `0` errors, `0` cutoffs, median `0.7 s`) |
| **Server error / OOM / memory unit tests (`tests/test_server_errors.py`)** | **`19/19` PASS** |

---

## 6. Opt-In Batched DFlash2 Speculative Decoding (`--draft dflash2`)

Also included on this branch (opt-in via `--draft dflash2 --draft-model ~/.nuemac/models/Qwen4-35B-A3B-Dflash2`):
- **Low-concurrency coding (`N = 1..4`):** **`270.2 tok/s`** (`1.77×`) on Splash-comparable code `N=1`, **`201.3 tok/s`** (`1.30×`) on pure code `N=1`, **`265.4 tok/s`** (`1.09×`) at `N=4`, and **`655.8 tok/s`** steady-state on uniform boilerplate code at `N=16`.
- **High-concurrency fleet (`N = 8..32`):** plain batching (`--draft auto` / `mtp`) remains default because M4 Max's `4.35×` step-cost roofline requires batch-wide acceptance `>= 4.35` across all lanes. Full data: [results/2026-12-08-qwen4-dflash2/README.md](../2026-12-08-qwen4-dflash2/README.md).
