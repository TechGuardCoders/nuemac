# Nuemac Studio Turbo v2 (`0.8.0`) — 64 GB Mac Studio (M4 Max) Report

Measured on a single **64 GB Mac Studio (M4 Max, 40-core GPU, `iogpu.wired_limit_mb=60000`)** running `Qwen4-35B-A3B-oQ4e-mtp` with prebuilt native Metal `oMLX 0.8.6rc2` (`--ctx 1048576 --slots 32 --kv-bits 4 --ple mmap --prefix-cache-gb 32`).

## What Changed in `0.8.0` (Waves 1–3 + MLX Slice-Alias Fix)

1. **Prebuilt Native Metal `oMLX 0.8.6rc2` + `--ple mmap` (`+51.5%` GPU KV Pool):**
   - Verified all 11 native `omlx.custom_kernels` Metal binaries active (`fa256_attention`, `sparse_index`, `quant_matmul`, `oqh`, `moe_staging`). *(Note: `oq_a8` / NAX INT8 prefill is M5-only; M4 Max stays on FP16/BF16 prefill.)*
   - `--ple mmap` reduces resident weight footprint from `31.97 GiB` to **`20.04 GiB`**, expanding the live GPU KV pool from `23.13 GiB` to **`35.05 GiB`** (**~4.00M unique live tokens** per 64 GB Mac Studio at `8.75 KiB/tok` `K8V4`).
2. **Wave 1 — Adaptive Chunking & Zero-Stall Async NVMe Prefix Cache:**
   - `--prefill-chunk` defaults to `0` (`auto`: `1024` on `32+ GB` Macs, `256` on `<=24 GB`).
   - Background pure-host Safetensors NVMe writer thread (`NUEMAC_ASYNC_DISK_WRITE=1`) keeps MLX strictly on `EngineThread` while eliminating synchronous disk-write stalls during active decode.
   - Restart-safe LRU `mtime` persistence (`os.utime` on hit; `_scan_disk` loads `st_mtime`) + mid-prefill stride NVMe writes capped to prompts `<= 16,384` tokens so huge one-off prompts do not evict warm 4K system prompts.
3. **Wave 2A — O(1) Paged KV Pool (`_PagedRaggedQ8KV`, `PAGE_SIZE=256`):**
   - Zero-copy aligned shared-prefix page refcounting and **`0.008 ms` `filter()`** (replacing multi-GB pool reallocation/copy). Bit-exact parity verified on Apple Silicon MLX.
4. **Wave 2B — Native Metal Sparse Indexer Top-K + 2-Block Sparse Prefill:**
   - Wired native Metal `omlx.custom_kernels.sparse_index.fast.qsa_topk_indices` (**1.28–1.33× faster**, bit-exact, pre-sorted).
   - Added 2-block (8-token) cooperative `_PREFILL_SPARSE_2BLK` Metal kernel (`max_abs_err = 0.000000`, `5.599 -> 5.354 ms` at `T_q=512, K_blk=512`).
5. **Wave 2C — Equal-Width Zero-Padding Packed Multi-Request Prefill:**
   - `_prefill_packed` (`NUEMAC_PACKED_PREFILL=1`, total tokens capped at `min(chunk_cap, 2048)`), cutting burst `N=8..32` TTFT p95 by **30–41%**.
6. **Wave 3 — DFlash2 v2 Opt-In Speculative Engine (`--draft dflash2`):**
   - 4-bit affine draft quantization (`0.79 -> 0.22 GB`), zero-copy active-vocab pruned draft `lm_head` (`40.6%` of 248K vocab; full 248K target verify preserved), per-request Bayesian `AdaptiveKController` (`k in 1..7`), and async `BatchedDraftKV` commit.
7. **MLX `ArraysCache` Slice-Alias Memory Fix (`DecodeBatch.release_many` + `mx.take`):**
   - Fixed upstream MLX aliasing where `ArraysCache.extract(k)` (`a[k:k+1]`) — and even `mx.contiguous(a[0:1])` — kept the entire 32-lane GDN Metal buffer pinned in idle caches, spiking `N=32` peak GPU memory to `55.61 GiB` and leaving `+13.3 GiB` pinned in `self.idle`.
   - Switching to `mx.take(a, [k], axis=0)` + single-pass `DecodeBatch.release_many` + `_pool_off` oversized scratch cleanup reduced `N=32` peak GPU memory to **`27.79–29.89 GiB`** (**`-25.7 GiB`**) and settled idle GPU memory to **`22.37–22.38 GiB`** (**`-13.3 GiB`**), eliminating `--ple mmap` page-cache evictions.

## Measured Results (Single 64 GB Mac Studio M4 Max)

| Metric | Turbo v1 (`0.7.4`, `oMLX 0.8.5`) | **Turbo v2 (`0.8.0`, `oMLX 0.8.6rc2` + `--ple mmap`)** | Delta |
| --- | --- | --- | --- |
| **Live GPU KV pool** | `23.13 GiB` (~2.64M unique tok) | **`35.05 GiB`** (**~4.00M unique tok**) | **`+51.5%`** |
| **Cold prefill solo (11K / 44.7K)** | `919–1,167 tok/s` | **`1,612.2 / 1,592.8 tok/s`** | **`+40% to +75%`** |
| **Cold 42K prefill under 4 active decoders** | `~650 tok/s` | **`1,350.5 tok/s`** | **`2.08×`** |
| **Solo decode (`N=1` general / code)** | `131.0 tok/s` | **`137.0 tok/s`** / **`152.4 tok/s`** code | **`+4.6%` / `+16.3%`** |
| **`N=8` aggregate / TTFT p95** | `345.0 tok/s` / `1.29 s` | **`342.8 tok/s`** / **`0.90 s`** | **`-30%` TTFT** |
| **`N=16` aggregate / TTFT p95** | `413.4 tok/s` / `2.76 s` | **`424.9 tok/s`** / **`1.67 s`** | **`+2.8%` / `-39%` TTFT** |
| **`N=24` aggregate / TTFT p95** | `433.8 tok/s` / `4.19 s` | **`456.2 tok/s`** / **`2.48 s`** | **`+5.2%` / `-41%` TTFT** |
| **`N=32` aggregate / TTFT p95** | `456.1 tok/s` / `5.64 s` | **`475.1 tok/s`** / **`3.65 s`** | **`+4.2%` / `-35%` TTFT** |
| **8-agent 3.2K shared-prefix burst TTFT p95** | `6.49 s` | **`5.02 s`** (`90.3%` cache hit) | **`-22.6%`** |
| **Cold-restart NVMe prefix restore (4K)** | sync disk stalls | **`0.551 s` TTFT** (`4096/4524` cached, `async_disk=True`) | Zero decode stalls |
| **`N=32` peak / idle GPU memory** | `55.61` / `35.67 GiB` *(pre-fix)* | **`27.79–29.89`** / **`22.37 GiB`** | **`-25.7` / `-13.3 GiB`** |
| **Quality & long-context gates** | `12/12` QA | **`12/12` QA**, **`3/3` strict JSON tools**, **216K two-hop decoy needle PASS** (`1,390.4 tok/s`) | **100% PASS** |

## Evaluated Candidates (Opt-In / Rejected)

| Candidate | Measured Result | Decision |
| --- | --- | --- |
| **Wave 3 DFlash2 v2 (`--draft dflash2`)** | Solo code **`165.2 median / 208.1 peak tok/s`**; `N=4` code **`270.4 wall / 308.5 effective tok/s`** (`k_gt_0_share = 74–78%`); slower at `N=8..32` | Shipped as opt-in `--draft dflash2` for low-N coding; `--draft auto` (`mtp`) stays default for 32-slot concurrency. |
| **`Qwen4-35B-A3B-oQ4h-mtp` (Trellis v2)** | `34.81 GiB` KV pool (`--ple mmap`), `1,495 tok/s` prefill, `12/12` QA; `N=16/32` decode `323.4 / 401.6 tok/s` (`-15% to -22%` vs `oQ4e` without fused trellis `gate_up`) | Supported via `oMLX 0.8.6rc2` for quality-first opt-in; `oQ4e` remains default for 32-slot throughput. |
| **`--slots 48`** | Peaked at `59.82 GiB` GPU (OOM pressure) and dropped to `427.7 tok/s` vs `460.0` at `N=32` | Rejected — `--slots 32` is optimal on 64 GB M4 Max. |

Raw silicon JSON reports: `results/w2_oq4e_packed_32s_mmap.json`, `results/v2_oq4e.json`, `results/v2_oq4h.json`, `results/v2_oq4h_ple_mmap.json`, `results/w2_oq4e_packed_48s.json`, `results/w3_oq4e_dflash2v2.json`, `results/w3_oq4h_dflash2v2.json`.
