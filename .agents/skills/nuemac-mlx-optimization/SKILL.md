---
name: nuemac-mlx-optimization
description: >-
  End-to-end evaluation, profiling, Metal kernel optimization, KV-pool compression,
  RAM+NVMe prefix caching, and zero-downtime rollout playbook for Apple Silicon MLX
  LLM inference (Nuemac / oMLX). Use when benchmarking a new Mac or model family,
  optimizing single-user or multi-agent concurrency, raising context length or shared
  KV pool capacity, writing custom MLX Metal kernels, evaluating speculative decoding
  (MTP/DFlash2), or porting Turbo upgrades to another model family.
---

# Nuemac MLX & Apple Silicon Optimization Playbook

Repeatable engineering workflow derived from building **Nuemac Turbo** across 16 GB M4, 24 GB M4 Pro, and 64 GB M4 Max Apple Silicon Macs (`Qwen4-35B-A3B` and `Inkling 2 Mini`). Every optimization is gated on **measured A/B speed** and **strict quality verification** before shipping.

For Metal kernel snippets, exact memory formulas, and the ledger of **what worked vs. what failed**, read [references/kernel-and-kv-patterns.md](./references/kernel-and-kv-patterns.md).

---

## Core Principles

1. **Measure before writing a single line of kernel code.** Capture an apples-to-apples Phase 0 baseline on the exact target Mac (`iogpu.wired_limit_mb`, oMLX version, model revision).
2. **Quality gates precede every speed claim.** Never ship a KV compression, quantization, or kernel change without passing teacher-forced **KL divergence & top-1 agreement vs. BF16**, `12/12` QA, tool calls / vision (if applicable), and long-context needle recall.
3. **Optimize for concurrency, shared KV, and multi-turn TTFT — not just solo short prompts.** Real agent fleets resend 90–99.6% of their prompt every turn and run 4–32 streams concurrently.
4. **Never keep a slower or broken kernel quietly.** Run isolated microbenchmarks AND end-to-end A/B tests; drop or gate behind an opt-in env/CLI flag anything that loses on real hardware, and document why.

---

## Phase 0 — Hardware Audit & Baseline Roofline

1. **Audit target hardware and OS limits:**
   - Check chip, GPU core count, unified RAM, free NVMe, oMLX version, and `sysctl -n iogpu.wired_limit_mb`.
   - **Watch for reboot resets:** macOS resets `iogpu.wired_limit_mb` to `0` (`~11.8 GiB` on 16 GB Macs) without a persistent LaunchDaemon. Verify `14500` (16 GB), `19300–21504` (24 GB), or `60000` (64 GB) before benchmarking.
2. **Inspect model `config.json` and cache geometry:**
   - Classify every layer: full/sparse attention vs. sliding-window vs. linear-attention (GDN/SSM).
   - Compute exact **per-token KV bytes** (attention K/V + auxiliary indexer) and **fixed per-slot state** (linear-attention FP32 state, sliding-window buffers, conv states).
   - Compute MoE expert saturation across batch rows `R`: `distinct_experts ≈ E * (1 - (1 - top_k / E)^R)`.
3. **Capture the Phase 0 baseline** (save raw JSON in `results/`):
   - Concurrency sweep: `N = 1, 2, 4[, 8, 16, 24, 32]` (200–400 token replies, median of 2+ runs): aggregate `decode_tok_s`, `total_tok_s`, `ttft_p50`, `ttft_p95`.
   - **Shared-prefix burst:** `4–8` concurrent agents firing simultaneously with a shared `3K–6K` system+tools prompt.
   - **Interleaved multi-turn:** `N_agents > keep_caches` (e.g., 4–6 agents × `3K–4.5K` ctx, Turn 1 → Turn 2) to expose RAM eviction thrashing.
   - **Long-context needle recall:** `32K` minimum, plus deep stress (`94K` on 16 GB, `120K+` on 24 GB, `380K–520K+` on 64 GB) recording peak GPU memory (`mx.get_peak_memory()`).
   - **Quality baseline:** `12/12` QA, tool calls (`PARTS=tools REPS=3`), and vision check if multimodal.

---

## Phase 1 — KV Pool & Memory Compression (Unlock Context + Concurrency First)

Memory savings compound into larger context, more concurrent slots, higher prefix-cache hit rates, and lower OOM risk. Apply in this order:

1. **Asymmetric `K8V4` KV Cache (8-bit K + 4-bit V, group 64):**
   - Attention scores depend heavily on Key precision; Values are averaged by softmax weights and tolerate 4-bit quantization almost losslessly.
   - Use **coalesced `ushort` loads** for 4-bit V in Metal kernels (see [references/kernel-and-kv-patterns.md](./references/kernel-and-kv-patterns.md)) so decode latency stays at parity with `K8V8`.
   - Gate default flip (`--kv-bits 4`, keeping `--kv-bits 8` fallback) on teacher-forced `KL < 0.005` and `top-1 >= 99%` vs. BF16.
2. **Compact Auxiliary / Indexer State:**
   - For sparse/indexed attention (e.g., Qwen4 QSA), drop raw BF16 indexer keys once pooled into block keys, retaining only the rolling unpooled tail (`<= 19` tokens). Verify bit-exact block selection.
3. **Post-Prefill Buffer Compaction:**
   - Sliding-window caches sized for large prefill chunks (`window + chunk_alone + slack`) waste hundreds of MiB per active/idle sequence once prefill ends. Call `compact_cache(req.cache)` **before** taking `req.snap` so snapshots do not pin oversized prefill buffers.
4. **Zero-Copy Shared-Prefix Slabs:**
   - In ragged batched KV pools, store shared system/tools/codebase prefixes once per prefix key and point all matching lanes to that slab. Update `_in_use()` budget accounting so shared slabs are counted once instead of `N` times.
5. **Eliminate Full-Cache BF16 Dequantization Spikes on Long Contexts:**
   - For sparse attention (where prefill only attends to top-K blocks), read quantized K/V directly in Metal (`prefill_sparse_attend`) to eliminate multi-GB transient BF16 buffers and unlock native 1M context.
   - Reclaim excess `PREFILL_POOL_GB` (e.g., `4.0 -> 2.0 GiB` on 64 GB Macs) into the live KV pool once dequant spikes are gone.

---

## Phase 2 — Two-Tier RAM + NVMe Prefix Caching & Prefill Scheduling

1. **Implement the 3 family cache hooks** so `engine/prefix_cache.py` engages automatically:
   - `clone_cache(model, src, max_len)` — fast GPU clone for concurrent shared-prefix bursts.
   - `serialize_cache(cache)` — flatten active `[:offset]` slices (never `max_len` padding!) into `(tensors, meta)` for `.safetensors` NVMe storage.
   - `deserialize_cache(model, tensors, meta, max_len)` — restore into a fresh cache up to `max_len`.
2. **Disk-Only Compression for FP32 Recurrent States:**
   - Check upstream kernel dtype invariants before quantizing recurrent state! E.g., oMLX's fused GDN decode kernel requires active GPU state in `float32`. Compress to **`float16` on NVMe disk only**, and upcast back to `float32` on load.
3. **Prefill & Admission Optimizations:**
   - Mid-prefill stride checkpointing (`--prefix-checkpoint-stride 4096`) for shared prompts and long-prompt resume.
   - Shortest-Remaining-Prefill-First (SRPF) scheduling so short interactive prompts don't stall behind 100K prefills.
   - Skip `lm_head` projection on non-final prefill chunks (`need_logits = (rem_after == 0)`).
   - Enable `PrefixCache` RAM entries on 16/24 GB Macs when strictly bounded by `self._in_use() + ck_bytes <= self.budget`, spilling overflow to NVMe.

---

## Phase 3 — Custom Metal Kernels, Upstream Caps & Speculation Roofline

1. **Raise Hardcoded Upstream Batch Ceilings First (Free Speedups):**
   - Audit upstream oMLX/mlx-lm patches for small `MAX_ROWS` constants that force fallback to slow loops past `N = 8` or `16` (e.g., `WINDOW_MAX_ROWS = 32` for fused MoE, `_QWEN4_BATCH_DECODE_MAX_ROWS = 32` for fused GDN).
   - Tune weight-sharing crossover thresholds (`hc_max_rows = 8`) via `N = 1, 4, 8, 16, 24, 32` sweeps so no intermediate batch size dips.
2. **Fuse Unfused Batched Op Chains:**
   - Check existing `rows == 1` Metal kernels (e.g., Inkling's `mix_messages_row`) — extending them to `1 <= rows <= 16` (`mix_messages_batch`) eliminates hundreds of tiny GPU launches per batched decode step.
   - Use fused Metal batched sampling (`nuekernels/sample.py`) instead of Python/MLX per-row sampler chains.
3. **Never Guess Between SIMT Metal and Tensor-Core (`simdgroup_matrix`) Paths:**
   - Benchmark every custom kernel in isolation against the existing MLX/oMLX path across all target depths/batch sizes **before** wiring it as default.
   - Keep `NUEMAC_NO_*` or opt-in env switches for clean A/B comparisons.
4. **Evaluate Speculative Decoding (MTP / DFlash2) Against the Exact Step-Cost Roofline:**
   - Speculation pays at `L` lanes with draft depth `k` **only** when batch-wide mean acceptance `a > T(L*(k+1)) / T(L)`.
   - Verify exact feature capture points against training/reference code before trusting acceptance rates.
   - If `T(L*(k+1)) / T(L)` exceeds realistic acceptance at high concurrency (e.g., `4.35x` at `L=16, k=7` on M4 Max), keep speculation **opt-in** (`--draft dflash2`) for solo/low-concurrency coding (`N = 1..4`) and keep plain batching / MTP as the fleet default.

---

## Phase 4 — Mandatory Verification Gates

Run all gates before committing defaults or deploying:

1. **Kernel numerical accuracy:** Standalone GPU test comparing custom Metal kernels against exact MLX references (`0.000000` for bit-exact ops; `<= 5e-3` max error for bf16/fp32 online softmax; test odd lengths and boundary tails).
2. **Teacher-forced KL & top-1 agreement:** Measure `K8V4` and `K8V8` against `BF16` over `32–48` continuation steps at `4K–6K` prompt depth. Require `top-1 >= 98–100%` and `mean KL << weight-quant KL`.
3. **Live end-to-end quality:**
   - `12/12` known-answer QA (`nuemac qa`).
   - Tool-call harness (`PARTS=tools REPS=3`, verifying native JSON schema typing, nested args, and XML/code tool formats).
   - Vision check (if multimodal): confirm image encoding, accurate answer, and lazy tower release.
   - Long-context needle recall (`32K` minimum; `380K–520K` for 1M builds) with peak GPU memory logged.
4. **Cold-restart NVMe verification:** Stop server, restart with same `--prefix-cache-dir`, send a prompt matching a cached prefix, and assert `disk_hits >= 1` and `< 1 s` TTFT.
5. **Local unit tests:** `python -m unittest discover tests` (HTTP error codes, OOM idle-cache eviction, memory planning).

---

## Phase 5 — Zero-Downtime Rolling Deployment & Publishing

1. **Never touch production without explicit owner approval.** Always keep rollback backups (`engine.bak-<ver>`, `settings.bak-<ver>`, gateway config `.bak-*`).
2. **Rolling drain per paired pool:**
   - Drain Wave 1 nodes from the gateway (e.g., LiteLLM) so peer nodes serve 100% of live traffic.
   - Deploy release tarball, restart service, verify `/health`, `/status` (confirm exact `ctx`, `slots`, `kv_bits`, `cache_budget_gib`, `prefix_cache`), and run `12/12` QA (+ vision check on canary).
   - Swap traffic to Wave 1 Turbo nodes and roll Wave 2, then restore full routing and run E2E gateway inference across every lane.
3. **Align gateway caps:** Update gateway `max_parallel_requests` and `max_input_tokens` so new engine slots and context limits are actually reachable end-to-end.
4. **Publish transparently:** Save raw benchmark JSON in `results/`, write a single-node report with exact hardware & flags, document failed/opt-in experiments honestly, and update `README.md`, `CHANGELOG.md`, `docs/supported-models.md`, and fleet docs.
