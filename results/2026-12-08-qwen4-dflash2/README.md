# Qwen4-35B-A3B DFlash2 — Phase 0 Baseline & Step-Scaling Report (2026-12-08)

**Verdict: GO for Phase 1 & Phase 2.**

- **Hardware:** Mac Studio 2, M4 Max (40-core GPU), 64 GB unified memory, macOS `27.2.1`, `iogpu.wired_limit_mb=60000` (`58.59 GiB`)
- **Software:** Nuemac `0.7.4` (`main` @ `84dee3f`), `oMLX 0.8.5`, `MLX 0.32.5`
- **Model:** `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` (8-bit QSA K/V, MTP depth 1 alone, plain batch at `N >= 2`, `--slots 16 --ctx 262144`)
- **Draft License:** `RadixArk/Qwen4-35B-A3B-Dflash2` confirmed **Apache-2.0** (`LICENSE` + HuggingFace `cardData.license`)
- **Raw Data:**
  - [2026-12-08-qwen4-dflash2-phase0-step-scaling.json](../2026-12-08-qwen4-dflash2-phase0-step-scaling.json)
  - [2026-12-08-qwen4-dflash2-phase0-baseline.json](../2026-12-08-qwen4-dflash2-phase0-baseline.json)
  - [2026-12-08-qwen4-dflash2-phase0-sweep.jsonl](../2026-12-08-qwen4-dflash2-phase0-sweep.jsonl)
  - Reference notes: [docs/recipes/qwen4-dflash2-notes.md](../../docs/recipes/qwen4-dflash2-notes.md)

---

## 1. Break-Even Acceptance Table (Phase 0 Decision Gate)

Break-even acceptance `a_breakeven = cycle_ms / T_e2e(L)` (tokens accepted per lane per cycle, including the bonus token) across `k = 1..7` draft proposals per lane at `L ∈ {4, 8, 16}` resident lanes (mixed 1K–30K token histories, DRAM-cold 40-layer sweep):

- **`a_naive`**: Phase 1 (unoptimized per-row QSA/indexer/GDN + full BF16 draft + full `L*8` draft `lm_head`)
- **`a_P2 (cur MoE)`**: Phase 2 QSA lane-shared attend + indexer + fused GDN + `k`-row draft `lm_head`, keeping MLX's **unmodified** MoE path
- **`a_P2 + Tiled MoE`**: Also fixing Phase 2 #4 (grouped-expert tiled MoE below `R = 128`, see §2)

| Lanes `L` (E2E Baseline) | `R` | `k` | Naive ms | `a_naive` | P2 (cur MoE) ms | `a_P2` | P2 + Tiled MoE ms | `a_All` | Target-only floor |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **4** (`16.24 ms`, `246.2 tok/s`) | 8 | 1 | 31.28 | 1.93 | 26.21 | **1.61** | 26.21 | **1.61** | 1.34 |
| | 12 | 2 | 39.02 | 2.40 | 32.18 | **1.98** | 32.18 | **1.98** | 1.68 |
| | 16 | 3 | 45.76 | 2.82 | 37.45 | **2.31** | 37.45 | **2.31** | 1.99 |
| | 24 | 5 | 60.58 | 3.73 | 47.86 | 2.95 | 44.55 | **2.74** | 2.39 |
| | 32 | 7 | 76.05 | 4.68 | 60.52 | 3.73 | 56.24 | **3.46** | 3.07 |
| **8** (`23.27 ms`, `343.8 tok/s`) | 16 | 1 | 47.99 | 2.06 | 38.99 | **1.68** | 38.99 | **1.68** | 1.40 |
| | 24 | 2 | 66.11 | 2.84 | 52.17 | 2.24 | 48.90 | **2.10** | 1.80 |
| | 32 | 3 | 74.56 | 3.21 | 60.37 | 2.60 | 53.59 | **2.30** | 1.98 |
| | 48 | 5 | 103.58 | 4.45 | 81.99 | 3.52 | 72.00 | **3.09** | 2.71 |
| | 64 | 7 | 118.21 | 5.08 | 94.41 | 4.06 | 77.93 | **3.35** | 2.91 |
| **16** (`38.92 ms`, `411.1 tok/s`) | 24 | 0.5 | 75.20 | 1.93 | 64.24 | 1.65 | 59.52 | **1.53** | 1.26 |
| | 32 | 1 | 87.61 | 2.25 | 70.68 | 1.82 | 66.04 | **1.70** | 1.41 |
| | 48 | 2 | 109.85 | 2.82 | 92.47 | 2.38 | 82.42 | **2.12** | 1.80 |
| | 64 | 3 | 126.03 | 3.24 | 106.33 | 2.73 | 89.89 | **2.31** | 1.96 |
| | 80 | 4 | 155.16 | 3.99 | 129.83 | 3.34 | 104.33 | **2.68** | 2.30 |
| | 96 | 5 | 171.25 | 4.40 | 144.25 | 3.71 | 110.40 | **2.84** | 2.42 |
| | 112 | 6 | 196.24 | 5.04 | 164.73 | 4.23 | 121.37 | **3.12** | 2.67 |
| | **128** | **7** | **159.28** | **4.09** | **126.91** | **3.26** | **126.91** | **3.26** | **2.79** |

**Why this passes the Phase 0 gate (`a_breakeven <= 4.5` at 16 lanes):**
- At `L = 16, k = 7 (R = 128)`, **even with unmodified MLX MoE**, `a_breakeven = 3.26` (`126.91 ms` cycle). Against RadixArk's measured pooled acceptance (`4.35` at `T=1.0`, `4.66` greedy; `4.52–4.93` on coding), projected steady-state 16-lane throughput is **`1.33×`–`1.43×`** (`~548–588 tok/s` vs `411.1 tok/s`).
- With Phase 2 #4 (grouped-expert MoE fixed below `R = 128`), `L = 16, k = 3 (R = 64)` breaks even at **`a = 2.31`** and `L = 8, k = 3 (R = 32)` breaks even at **`a = 2.30`** — giving adaptive Phase 3 high headroom even on lower-acceptance prose/reasoning turns.

---

## 2. Key Phase 0 Discovery: MLX `gather_qmm` 2× Cliff at `R = 128`

Timing all 40 MoE blocks DRAM-cold on Studio 2 revealed a dramatic dispatch cliff inside MLX `gather_qmm`:

| `R` (total rows) | `M = R × 8` | `(R, 1, 2048)` ms | `(1, R, 2048)` ms | Forced `sorted_indices=True` ms | Kernel Path |
| ---: | ---: | ---: | ---: | ---: | --- |
| 16 | 128 | 13.83 | 15.65 | 16.21 | oMLX fused routed-decode (`<= 16`) |
| 24 | 192 | 22.49 | 22.23 | 22.82 | MLX `gather_qmm` QMV (per-row, unsorted) |
| 32 | 256 | 27.78 | 27.55 | 28.05 | MLX `gather_qmm` QMV |
| 48 | 384 | 39.80 | 39.53 | 40.05 | MLX `gather_qmm` QMV |
| 64 | 512 | 50.53 | 50.23 | 50.75 | MLX `gather_qmm` QMV |
| 80 | 640 | 62.68 | 62.31 | 62.90 | MLX `gather_qmm` QMV |
| 96 | 768 | 73.37 | 73.05 | 73.62 | MLX `gather_qmm` QMV |
| 112 | 896 | **84.74** | **84.37** | **85.01** | MLX `gather_qmm` QMV (no weight reuse!) |
| **128** | **1024** | **43.41** | **42.82** | **42.92** | **MLX tiled grouped-GEMM (`2.0×` faster!)** |

- Below `M = 1024` (`R < 128` for `top_k = 8`), MLX's `gather_qmm` stays on its per-row QMV path even when `sorted_indices=True`, scaling linearly (`~0.75 ms/row`) and defeating expert saturation.
- At `R = 128`, MLX flips to tiled grouped-GEMM and 40-layer MoE latency **drops in half** (`84.74 ms → 42.82 ms`).
- **Impact on Phase 2 priority:**
  1. **MoE tiled grouped-expert kernel for `R = 24..112`** saves **17–43 ms/step** (essential for `L = 4, 8, 12` and adaptive `k = 2..5` at `L = 16`).
  2. **Lane-shared QSA attend + indexer (`qsa8.py`)** saves **25.7 ms/step** at `L = 16, R = 128` (`20.85 + 10.22 ms → 4.07 + 1.28 ms`).
  3. **Fused batched GDN verify (`verify_gdn_fused`)** saves **~6.6 ms/step** at `R = 128` (`34.14 → ~27.5 ms`) while avoiding a `7.7 GiB` recurrent-state tape.
  4. **Draft `lm_head` slicing / 8-bit draft**: at `L = 16`, draft `lm_head` over `128` rows takes `9.73 ms` (`54%` of the `17.88 ms` draft forward).

---

## 3. Component Breakdown at 16 Lanes (`L = 16`, 1K–30K Mixed History, `222,208` Total Tokens)

Active GPU memory with 16 resident lanes + BF16 draft proxy: **`36.9 GiB`** (well within `58.59 GiB` wired limit).
Ground-truth E2E `DecodeBatch` (`R = 16, k = 0`): **`38.92 ms`** (`411.1 tok/s`; component sum `42.85 ms`, calibration ratio `0.908`).

| `R` | `W` | MoE (ms) | GDN naive (ms) | QSA proj (ms) | QSA IX naive→shared | QSA ATT naive→P2 | HC mixers (ms) | `lm_head` (ms) | Samp T=1 (ms) | Draft cycle (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 1.0 | 13.96 | 12.97 | 1.59 | 1.28 → 1.28 | 2.61 → 2.61 | 7.84 | 1.71 | 0.91 | — |
| 32 | 2.0 | 28.20 | 21.00 | 2.46 | 2.55 → 1.28 | 5.21 → 2.81 | 6.03 | 2.71 | 0.94 | 18.50 (11.2*) |
| 48 | 3.0 | 39.88 | 21.07 | 4.24 | 3.83 → 1.28 | 7.82 → 3.02 | 7.90 | 5.12 | 1.49 | 18.50 (12.4*) |
| 64 | 4.0 | 50.55 | 23.00 | 4.16 | 5.11 → 1.28 | 10.42 → 3.23 | 7.62 | 5.13 | 1.53 | 18.50 (13.6*) |
| 96 | 6.0 | 73.37 | 29.54 | 5.21 | 7.66 → 1.28 | 15.64 → 3.65 | 11.62 | 7.58 | 2.14 | 18.50 (16.1*) |
| 128 | 8.0 | **43.07** | 34.14 | 6.48 | 10.22 → 1.28 | 20.85 → 4.07 | 13.21 | 10.01 | 2.82 | 18.50 |

*\*Draft cycle when projecting only `k+1` rows through `lm_head` instead of all 8.*

---

## 4. Baseline Concurrency Sweep (Nuemac `0.7.4`, Studio 2 `:8421`, Median of 3 Runs, 0 Errors)

### Splash-comparable (5 short code prompts, `T=0`, `reasoning_effort=off`, `max_tokens=128`)
| `N` | Decode tok/s | Server total tok/s | Per-req tok/s | TTFT p50 | TTFT p95 | Wall max |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **155.82** | 138.62 | 156.28 | 0.099 s | 0.116 s | 0.941 s |

### Short agents (distinct short prompts, `T=0`, `reasoning_effort=low`, `max_tokens=400`)
| `N` | Server total tok/s | Decode window tok/s | Per-req tok/s | TTFT p50 | TTFT p95 | Wall max |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **129.43** | 134.57 | 134.23 | 0.116 s | 0.116 s | 3.09 s |
| 2 | **172.80** | 177.15 | 91.55 | 0.215 s | 0.306 s | 4.63 s |
| 4 | **248.07** | 252.47 | 67.44 | 0.419 s | 0.703 s | 6.45 s |
| 8 | **336.56** | 340.06 | 47.14 | 0.851 s | 1.473 s | 9.51 s |
| 12 | **361.84** | 364.96 | 34.48 | 1.261 s | 2.313 s | 13.26 s |
| 16 | **388.49** | 391.23 | 28.14 | 1.683 s | 3.177 s | 16.47 s |

### Agent mix (cold 2K–30K prompts, `T=1.0`, `top_p=0.95`, `top_k=20`, `reasoning_effort=high`, tools attached, `max_tokens=1500`)
| `N` | Prompt toks (total) | Comp toks (total) | Server total tok/s | Decode window tok/s | Per-req tok/s | TTFT p50 | TTFT p95 | Wall max |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 10,165 | 1,500 | **63.01** | **113.83** | 113.75 | 10.79 s | 10.79 s | 23.80 s |
| 2 | 36,962 | 2,924 | **41.94** | 43.49 | 84.01 | 29.70 s | 54.18 s | 69.72 s |
| 4 | 72,592 | 5,408 | **39.83** | 40.58 | 55.72 | 55.86 s | 120.38 s | 135.76 s |
| 8 | 144,513 | 8,713 | **36.09** | 36.99 | 57.13 | 89.20 s | 216.67 s | 241.42 s |
| 12 | 216,427 | 13,242 | **35.78** | 36.18 | 55.35 | 131.86 s | 343.33 s | 370.07 s |
| 16 | 288,344 | 16,117 | **33.90** | 34.20 | 56.69 | 164.15 s | 442.86 s | 475.38 s |

**Important harness note on cold `agent_mix`:** Sending 16 cold 2K–30K prompts simultaneously (~288K prompt tokens) spends **~80–90% of wall time in prefill** (`TTFT p95 = 443 s` vs `wall_max = 475 s`), so short-prompt requests finish decoding before long-prompt requests even emit token 1 (only ~2–4 lanes overlap in decode). For Phases 1–3 gate evaluation, we should measure **both** cold `agent_mix` (for TTFT + mixed prefill/decode end-to-end) and **warm-prefix / steady-state 16-lane agent decode** (pre-warmed 2K–30K prompts followed by simultaneous `T=1.0`, `reasoning_effort=high`, tool-attached replies, where baseline decode is `~411 tok/s`), so decode gains at 16 concurrent lanes are not masked by 440 s of cold prefill.

---

## 5. Phases 1–3 End-to-End Build, Verification & Studio 1 vs Studio 2 Head-to-Head

### Implementation Summary
- **Draft & Target Capture (`engine/families/qwen4/dflash2.py`):** Exact 5-layer `DFlash2DraftModel` (`RadixArk/Qwen4-35B-A3B-Dflash2`, Apache-2.0, `0.75 GB` BF16) with dynamic 2-tap group-16 `attention_conv`/`mlp_conv`, 2048-token sliding `DraftKV`/`BatchedDraftKV`, shared target `embed_tokens`/`lm_head`, and rank-256 top-16 bigram `candidate_selector`. Captures `layers[20, 24, 28, 32, 36]["attn_hyper_connection"]` (`mixed`).
- **Batched Verify Kernels (1–16 lanes):**
  - `engine/nuekernels/gdn_verify.py`: Fused Metal `gdn_verify_scan` (`max_err = 1.2e-4`), `gdn_commit_prefix` (bit-exact `0.0`), and deferred `gdn_commit_and_verify` (`0.596 ms/layer = 17.89 ms` across 30 GDN layers at `L=16, W=8`, zero 7.7 GiB tape).
  - `engine/nuekernels/qsa8.py` + `engine/families/qwen4/q8kv.py`: Right-aligned per-lane indexer bank with O(1) `trim_per_row(drops)` and GQA-8 KV-shared `attend_verify` Metal kernel (`max_err = 1.2e-4`, `1.565 ms/layer` at `L=16, W=8, 2K keys`).
  - `engine/nuekernels/sample.py`: Fused Metal `eval_filtered_prob`, `sample_residual_sparse_q` (0 MiB FP32 vocab buffer; 20,000-sample TVD `0.0113 < 0.0447`), and radix `top16_rows` (`2.39 ms` vs `9.43 ms` `mx.argpartition`).
  - `SwitchGLU` verify wrapper (`dflash2.py`): flattens `(B, S, D) -> (R, 1, D)` (avoiding oMLX's `1 < S <= 16` bailout, saving `58.9 ms/step` at `R=128`) and pads `50 <= R < 128` to `128` to trigger MLX's tiled grouped-GEMM (`1.27×–1.98×` MoE speedup).
- **Adaptive Controller & Telemetry (`AdaptiveKController`, `GET /status`):** Cost-table + online EMA + pre-draft `k=0` skip gate (with 12-step periodic probes) + `--draft dflash2`, `--draft-model`, `--dflash2-k`.

### Verification Results (Studio 2 M4 Max 64 GB)
- **Unit & kernel tests:** `tests/test_server_errors.py` **16/16 PASS**; `engine/nuekernels/test_qsa8.py` **PASS**; `engine/nuekernels/test_dflash_kernels.py` **PASS**; `engine/families/qwen4/test_dflash2.py` **ALL PASS** (per-lane rollback `KL <= 0.0058` with `top1_match = True`, greedy equivalence at `L = 1, 4, 8, 16` with 4 mid-run lane cancellations).
- **Capture & acceptance sanity:** `MBPP-5` `AL = 7.41 / 8.0` (`290.8 tok/s`); `MBPP-20` `AL = 7.16` (`276.5 tok/s`); `MT-20` `AL = 2.86` (matches model card `3.01`).
- **Live server quality (`:8421`):** `nuemac qa` **12/12 PASS**; bake-off tool-call suite (`PARTS=tools REPS=3`) **18/18 PASS** (`0` errors, `0` cutoffs, median `0.7 s`).
- **Synthetic uniform-code steady-state decode (fixed `k=5`, `AL ≈ 6.0`):** `L=1`: `244.5 tok/s` (`24.5 ms`), `L=4`: `439.4 tok/s` (`54.6 ms`), `L=8`: `520.3 tok/s` (`92.3 ms`), `L=16`: **`655.8 tok/s`** (`146.4 ms` vs `475 tok/s` plain `k=0`).

### Head-to-Head: Studio 1 (Baseline Nuemac `0.7.4`) vs Studio 2 (Batched DFlash2)
Raw data: [2026-12-08-qwen4-dflash2-studio1-vs-studio2.json](../2026-12-08-qwen4-dflash2-studio1-vs-studio2.json), [2026-12-08-qwen4-dflash2-studio2-k7.json](../2026-12-08-qwen4-dflash2-studio2-k7.json). Both Mac Studios are identical M4 Max (40-core GPU, 64 GB, macOS 27.2.1, `oMLX 0.8.5`, `--slots 16 --ctx 262144`). Numbers are decode-window `tok/s` (median of runs, 0 errors):

| Workload | `N` | Studio 1 Baseline (MTP-1 alone / plain batch) | Studio 2 DFlash2 (`--dflash2-k 7`) | Studio 2 DFlash2 (Adaptive `k`) | Faster |
| --- | ---: | ---: | ---: | ---: | --- |
| **`splash_comparable`** (5 short code prompts, T=0, effort off) | 1 | 153.0 | **270.2 (`1.77×`)** | 233.1 (`1.52×`) | **Studio 2 DFlash2** |
| **`pure_code`** (code-only, T=0, effort off, 256 tok) | 1 | 154.3 | **201.3 (`1.30×`)** | 189.9 (`1.23×`) | **Studio 2 DFlash2** |
| | 4 | 243.6 | **265.4 (`1.09×`)** | 261.6 (`1.07×`) | **Studio 2 DFlash2** |
| | 8 | **323.4** | 274.6 (`0.85×`) | 313.6 (`0.97×`) | Studio 1 Baseline |
| | 16 | **368.1** | 291.6 (`0.79×`) | 334.4 (`0.91×`) | Studio 1 Baseline |
| **`coding_greedy`** (code + explanation, T=0, effort off, 300 tok) | 1 | 146.7 | **161.9 (`1.10×`)** | 151.5 (`1.03×`) | **Studio 2 DFlash2** |
| | 4 | **251.3** | 235.4 (`0.94×`) | 246.2 (`0.98×`) | Studio 1 Baseline |
| | 8 | **337.5** | 240.0 (`0.71×`) | 306.0 (`0.91×`) | Studio 1 Baseline |
| | 16 | **385.4** | 269.8 (`0.70×`) | 352.6 (`0.91×`) | Studio 1 Baseline |
| **`agent_sampled`** (T=1.0, top-p 0.95, top-k 20, effort high, tools, 400 tok) | 1 | 138.2 | 129.3 (`0.94×`) | **139.8 (`1.01×`)** | Tie |
| | 4 | **196.2** | 143.2 (`0.73×`) | 183.6 (`0.94×`) | Studio 1 Baseline |
| | 8 | **236.3** | 156.7 (`0.66×`) | 215.6 (`0.91×`) | Studio 1 Baseline |
| | 16 | **280.1** | 174.6 (`0.62×`) | 255.1 (`0.91×`) | Studio 1 Baseline |
| **`short_agents`** (mixed prose+code, T=0, effort low, 400 tok) | 1 | **128.9** | 84.8 (`0.66×`) | 107.5 (`0.83×`) | Studio 1 Baseline |
| | 4 | **255.8** | 140.5 (`0.55×`) | 224.2 (`0.88×`) | Studio 1 Baseline |
| | 8 | **346.0** | 150.9 (`0.44×`) | 309.2 (`0.89×`) | Studio 1 Baseline |
| | 16 | **402.6** | 178.9 (`0.44×`) | 363.8 (`0.90×`) | Studio 1 Baseline |

### Conclusion & M4 Max Roofline Diagnosis
- **Low concurrency (`N = 1..4`) on code / structured output:** DFlash2 delivers major latency wins (**`270 tok/s` / `1.77×`** on Splash-comparable code, **`201 tok/s` / `1.30×`** on general pure code at `N=1`, **`265 tok/s` / `1.09×`** at `N=4`).
- **High concurrency (`N = 8..16`) on M4 Max 40-core GPU:** Plain batching (Studio 1) remains faster across diverse real-world concurrent workloads. Even with all custom Metal kernels (`146.5 ms` at `L=16, k=7` vs `33.7 ms` plain `k=0`), M4 Max's compute roofline creates a **`4.35×` step-cost ratio** (`42.8 ms` MoE + `36 ms` GDN + `26 ms` QSA8 + `10 ms` target `lm_head` + `20 ms` draft + `12 ms` commit/overhead), requiring a batch-wide average `AL >= 4.35 tok/cycle` across all 16 lanes simultaneously. Only uniform pure-boilerplate code (`AL ≈ 6.0`, reaching `655.8 tok/s` steady-state) clears `4.35`; mixed coding (`AL ≈ 3.8–4.1`), sampled tool/reasoning agents (`AL ≈ 2.4–3.1`), and mixed prose (`AL ≈ 2.2–2.9`) sit below `4.35` — which is why Splash caps DFlash2 at 8 lanes on the same silicon.
- **Recommendation:** Keep `--draft auto` defaulting to `mtp` (preserving Studio 1's `385–403 tok/s` 16-lane throughput and async decode pipelining for general/agent fleets), and offer `--draft dflash2 --draft-model <path>` as an explicit opt-in for low-concurrency (`N = 1..4`) code-generation workloads where `1.3×–1.8×` single-stream speed matters most.
