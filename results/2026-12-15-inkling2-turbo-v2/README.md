# Nuemac Turbo v2 (`0.8.0`) for Inkling 2 Mini — 16 GB M4 & 24 GB M4 Pro Report

Measured on **24 GB M4 Pro Mac mini (`Inkling-2-Mini-oQ3e`, 256K ctx, `iogpu.wired_limit_mb=21504`)** and **16 GB M4 Mac mini (`Inkling-2-Mini-TG-MLX`, 96K ctx, `iogpu.wired_limit_mb=14336`)** running prebuilt native Metal `oMLX 0.8.6rc2` + `MLX 0.32.5`.

## What Changed in Turbo v2 (`0.8.0`)

1. **Prebuilt Native Metal `oMLX 0.8.6rc2` (`11` native `.so`/`.metallib` binaries) + `MLX 0.32.5`:**
   - Unlocks `oMLX 0.8.6rc2`'s native Inkling 2 Metal kernels (`attn_res_fused`, `qkv_post`, `output_gate`, `short_conv`, `dynamic_conv`, `moe_short_conv`, `route_topk`, `flash_banded_attention`, `loop_message_down_bf16`, `loop_message_gates_bf16`, `loop_message_outputs`, and per-layer `_pre_compiled`/`_post_compiled` subgraphs across all batch sizes `B=1..12`).
   - Added `_install_text_call_compat`, `_prewarm_omlx_caches`, and `fastpath.py` `_EVAL_EVERY` guard so `oMLX 0.8.6+` works seamlessly inside `mx.compile()`.
2. **Equal-Width Zero-Padding Packed Multi-Request Prefill (`server.py`, `inkling2/__init__.py`):**
   - Extends `_prefill_packed` to the `inkling2` family (capped at `512` total tokens on 16–24 GB Macs), running all MoE, dense, and loop-controller weight reads **once** across `2..8` simultaneous incoming prompts.
   - Cuts `N=8` burst TTFT p95 on 24 GB M4 Pro from **`6.66 s` → `1.99–2.12 s` (`3.14–3.34×` faster!)** and `N=4` burst TTFT p95 on 16 GB M4 from **`4.67 s` → `2.27 s` (`2.05×` faster!)**.
3. **Adaptive Solo Prefill Chunking on 24 GB M4 Pro (`256 → 512` alone):**
   - Boosts 32K prefill on 24 GB M4 Pro from **`289.5` → `372.3 tok/s` (`+28.6%`)** while peaking at only **`16.21 GiB`** out of `21.0 GiB` (`4.8 GiB` headroom).
4. **Background Async NVMe Prefix Cache + Tight-Memory Eviction Fix (`prefix_cache.py`, `server.py`):**
   - Pure-host background Safetensors NVMe writer eliminates synchronous disk-write stalls during decode (`0.634 s` cold-restart 4K TTFT; `52 ms` NVMe tensor load!).
   - Fixed a tight-memory race where `_evict_for_budget()` could evict a matched RAM prefix entry between `peek_longest()` and `claim()`, falling back cleanly to disk instead of failing on `None`.
5. **Memory Accounting & MLX Slice-Alias Fixes (`inkling2/__init__.py`):**
   - `BatchConv.__getitem__` safely zero-pads cold lanes when packed with warm prefix-reused lanes; `BatchConv.__setitem__` uses `mx.take` so individual conv states never alias the full multi-lane batch tensor.
   - Tightened post-compaction `WindowKVCache` accounting (`window + 128`, saving `~60 MiB/slot`), and exposed `_per_token` (`13.0 KiB/tok`) in `/status`.

---

## 1. 24 GB M4 Pro Mac mini (`Inkling-2-Mini-oQ3e`, 256K ctx)

| Benchmark (1× 24 GB M4 Pro Mac mini) | Turbo v1 (`0.7.4`, `oMLX 0.8.2`) | **Turbo v2 (`0.8.0`, `oMLX 0.8.6rc2` + Packed Prefill)** | Gain |
| --- | --- | --- | --- |
| **12 known-answer QA + Vision** | `12/12` / PASS | **`12/12` PASS / Vision PASS (`2.11–2.16 s`)** | Exact |
| **`N = 1` decode (200-tok reply)** | `41.89 tok/s` (`0.50 s` TTFT) | **`47.59 tok/s`** (`0.46 s` TTFT) | **`+13.6%`** |
| **`N = 2` aggregate decode / TTFT p95** | `55.10 tok/s` / `1.368 s` | **`66.85 tok/s`** / **`0.873 s`** | **`+21.3%` / `-36.2%` TTFT** |
| **`N = 4` aggregate decode / TTFT p95** | `63.20 tok/s` / `3.068 s` | **`83.87 tok/s`** / **`1.317 s`** | **`+32.7%` / `-57.1%` TTFT** |
| **`N = 8` aggregate decode / TTFT p95** | `71.53 tok/s` / `6.658 s` | **`97.12–98.21 tok/s`** / **`1.99–2.12 s`** | **`+35.8% to +37.3%` / `3.14–3.34×` TTFT** |
| **`N = 12` aggregate decode / TTFT p95** | *(capped at 8)* | **`99.58 tok/s`** / **`2.857 s`** | **`+39.2%` vs v1 max@8** |
| **4-agent shared 4.1K burst TTFT p95 / wall** | `2.23 s` / `7.64 s` (`50.24 tok/s`) | **`1.498 s` / `6.27 s` (`61.29 tok/s`, `99.5%` hit)** | **`-32.8%` TTFT / `+22.0%` tok/s** |
| **4-agent multi-turn (3.2K ctx) Turn 1 / Turn 2** | `9.86 s` / `0.441 s` | **`7.376 s` / `0.400 s` (`99.2%` hit)** | **`+33.7%` faster Turn 1 prefill** |
| **Cold-restart NVMe restore (4,096 tok)** | `0.68 s` (sync writes) | **`0.634 s` TTFT (`52 ms` load, `async_disk=True`)** | Zero decode stalls |
| **32K Needle (`30,573` tok) prefill / decode** | `289.5 tok/s` / `32.2 tok/s` (`PASS`) | **`372.3 tok/s` (`82.1 s`) / `35.3 tok/s` (`16.21 GiB` peak, `PASS`)** | **`+28.6%` prefill / `+9.6%` decode** |

---

## 2. Base 16 GB M4 Mac mini (`Inkling-2-Mini-TG-MLX`, 96K ctx)

| Benchmark (1× 16 GB M4 Mac mini) | Turbo v1 (`0.7.4`, `oMLX 0.8.2`) | **Turbo v2 (`0.8.0`, `oMLX 0.8.6rc2` + Packed Prefill)** | Gain |
| --- | --- | --- | --- |
| **12 known-answer QA + Vision** | `12/12` / PASS | **`12/12` PASS / Vision PASS** | Exact |
| **Live GPU KV budget (`wired_limit=14336`)** | `1.45 GiB` | **`1.79 GiB`** + `-60 MiB/slot` window savings | **`+23.4%` budget + `-240 MiB` window RAM** |
| **`N = 1` decode** | `26.35 tok/s` | **`27.26 tok/s`** | **`+3.5%`** |
| **`N = 2` aggregate decode** | `34.14 tok/s` | **`35.62 tok/s`** | **`+4.3%`** |
| **`N = 4` aggregate decode / TTFT p95** | `38.95 tok/s` / `4.667 s` | **`47.10 tok/s`** / **`2.272 s`** | **`+20.9%` / `2.05×` faster TTFT** |
| **4-agent shared 4.1K burst (TTFT p50 / p95)** | — | **`2.02 s` / `3.07 s` (`99.5%` hit)** | Fits cleanly on 16 GB |
| **4-agent multi-turn (3.2K ctx) Turn 1 / Turn 2** | — | **`14.12 s` / `0.909 s` (`99.2%` hit, `15.5×`)** | Verified on 16 GB |
| **32K Needle (`30,573` tok) prefill / decode** | `~152 tok/s` (`201 s`) | **`206.8 tok/s` (`147.9 s`, `13.21 GiB` peak, `PASS`)** | **`+35.9%` faster 32K prefill** |

Raw JSONs: `results/mini4_24gb_w1_omlx086.json`, `results/mini4_24gb_w2_packed.json`, `results/mini1_16gb_w2_packed.json`.
