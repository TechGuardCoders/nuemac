# Nuemac Turbo for Inkling 2 Mini — 16 GB M4 & 24 GB M4 Pro Benchmark Report (2026-12-08)

Ports **Nuemac Turbo**'s core upgrades (`K8V4` asymmetric global KV cache, batched fused loop-controller Metal kernel `mix_messages_batch`, post-prefill `WindowKVCache.compact()`, and two-tier RAM + NVMe `.safetensors` prefix caching) to the `inkling2` family (`Inkling-2-Mini-TG-MLX` on 16 GB M4 and `Inkling-2-Mini-oQ3e` on 24 GB M4 Pro).

- **Raw JSON:**
  - [2026-12-08-inkling2-mini2-baseline.json](../2026-12-08-inkling2-mini2-baseline.json) (24 GB M4 Pro `0.7.4` baseline)
  - [2026-12-08-inkling2-mini2-turbo.json](../2026-12-08-inkling2-mini2-turbo.json) (24 GB M4 Pro `feat/inkling2-turbo`, `K8V4`, 8 slots, RAM + 16 GiB NVMe prefix cache)

---

## 1. 24 GB M4 Pro Mac mini (`Inkling-2-Mini-oQ3e`, 256K ctx)

| Benchmark (1× 24 GB M4 Pro Mac mini) | Baseline (`0.7.4`, 4 slots, `K8V8`) | **Nuemac Turbo (`K8V4`, 8 slots, RAM+NVMe)** | Gain |
| --- | --- | --- | --- |
| **12 known-answer QA (`nuemac qa`)** | `12/12` | **`12/12` PASS** | Exact |
| **Teacher-forced KL vs BF16 (4K ctx, 32 steps)** | `K8V8`: `0.00038` (`100.0%` top-1) | **`K8V4`: `0.00053` (`100.0%` top-1)** (`KL vs K8V8 = 0.00054`) | Zero quality loss |
| **Global KV footprint per token** | `17.0 KiB/tok` | **`13.0 KiB/tok`** (`K8V4` + `WindowKVCache.compact()`) | **-23.5% KV bytes** (`~1.0 GiB` saved @ 256K) |
| **Live GPU KV budget** | `4.16 GiB` @ 256K | **`8.70 GiB`** (`~660K+` unique live GPU tokens) + `16 GiB` NVMe | **~1.7× GPU pool + NVMe** |
| **`N = 1` decode (200-tok reply)** | `42.08 tok/s` (`38.05` tot) | **`41.89 tok/s`** (`37.92` tot) | Parity |
| **`N = 2` decode (aggregate)** | `47.09 tok/s` (`44.42` tot) | **`55.10 tok/s`** (`51.55` tot) | **`+17.0%`** |
| **`N = 4` decode (aggregate)** | `56.42 tok/s` (`54.48` tot) | **`63.20 tok/s`** (`60.79` tot) | **`+12.0%`** |
| **`N = 8` decode (aggregate)** | *(capped at 4)* | **`71.53 tok/s`** (`69.95` tot) | **`+26.8%` over baseline max@4 + 2× slots** *(beats `mlx-serve` 70.4)* |
| **4-agent shared 4.1K prompt burst — TTFT p95** | `59.86 s` (`36.56 s` p50) | **`2.23 s`** (`1.34 s` p50, **`99.5%` hit**) | **`26.8×` faster TTFT** |
| **4-agent shared 4.1K burst — wall & throughput** | `62.31 s` (`6.16 tok/s`) | **`7.64 s` (`50.24 tok/s`)** | **`8.16×` faster** |
| **4-agent multi-turn (3.2K ctx) — Turn 2 TTFT** | `9.80 s` p50 (`9.82 s` max, `0%` hit) | **`0.44 s` p50** (`0.46 s` max, **`99.2%` hit**) | **`22.2×` faster** |
| **Cold-restart NVMe restore (4,096 cached + 16 delta)** | `13.21 s` cold prefill | **`0.68 s` TTFT (`1.12 s` wall)** | **`19.4×` faster across restarts** |
| **32K Needle Recall (`30,573` tokens)** | `PASS` (`288.2` pf / `32.5` dec) | **`PASS`** (`4417`, `289.5` pf / `32.2` dec) | Verified |

---

## 2. Base 16 GB M4 Mac mini (`Inkling-2-Mini-TG-MLX`, 96K ctx)

| Benchmark (1× 16 GB M4 Mac mini) | Baseline (`0.7.4`, `K8V8`) | **Nuemac Turbo (`K8V4` + `mix_messages_batch`)** | Gain |
| --- | --- | --- | --- |
| **12 known-answer QA (`nuemac qa`)** | `12/12` | **`12/12` PASS** | Exact |
| **Global KV footprint per token** | `17.0 KiB/tok` (`1.56 GiB` @ 96K) | **`13.0 KiB/tok` (`1.19 GiB` @ 96K)** | **-23.5%** (`~375 MiB` saved @ 96K) |
| **`N = 1` decode** | `25.72 tok/s` (`23.32` tot) | **`26.35 tok/s`** (`23.83` tot) | **`+2.4%`** |
| **`N = 2` decode (aggregate)** | `29.68 tok/s` (`28.02` tot) | **`34.14 tok/s`** (`31.95` tot) | **`+15.0%`** |
| **`N = 4` decode (aggregate)** | `35.40 tok/s` (`34.19` tot) | **`38.95 tok/s`** (`37.48` tot) | **`+10.0%`** |

---

## 3. What Worked & What Didn't (A/B Microbenchmarks on Apple M4)

- **Kept — `mix_messages_batch` (`mixkernel.py`):** extending the 2-kernel fused loop mixer from `rows == 1` to `1 <= rows <= 16` cut 48-call loop mixing from **`2.83 -> 1.07 ms/tok` (`2.63×`)** at 4 rows (`0.000000` max error vs MLX reference), driving the `+10%..+17%` batched decode speedup on both 16 GB and 24 GB Macs.
- **Kept — `K8V4` asymmetric global KV (`ushort` coalesced 4-bit V load):** `-23.5%` global KV memory (`17.0 -> 13.0 KiB/tok`), `KL = 0.00053` (`100.0%` top-1 vs BF16), decode within `0.98×` of `K8V8` at 32K–96K.
- **Kept — RAM + NVMe prefix cache (`serialize_cache` / `deserialize_cache` / `clone_cache`) + `WindowKVCache.compact()`:** cuts multi-turn TTFT `22.2×`, shared-prefix burst TTFT `26.8×`, and cold-restart TTFT `19.4×`, while trimming `~190 MiB` of post-prefill window slack per sequence.
- **Opt-in only — SIMT `q8_prefill_attend` (`NUEMAC_Q8_PREFILL=1`):** verified accurate (`max_err = 0.000244`), but oMLX's `simdgroup_matrix` tensor-core `flash_banded_attention` beat SIMT prefill by ~8× at `L = 256` (`43 ms` vs `367 ms` at `P = 32K`). Kept behind `NUEMAC_Q8_PREFILL=1` as a low-memory fallback; default prefill keeps full tensor-core speed.
