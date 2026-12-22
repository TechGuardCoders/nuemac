# Supported models

Which checkpoints Nuemac serves, on which machines, and what each needs. Install Nuemac and a model with the
[quick start](../README.md). `nuemac models` lists these with their install state. `nuemac use <model>` switches
to one, downloading it the first time.

"Machine checked" is where the recipe was measured, not a promise for every Mac. Context, the KV cache and
macOS itself need memory beyond the weights. Each model's recipe lists its measured headroom. Which package
a Mac gets is on the [device picker](index.html#devices), and it follows RAM on any chip: under 24 GB the main model is `nemotron-cascade-3-30b-tg` (Nemotron-Cascade-3-30B-A3B, Nuemac v3, text-only), with `inkling-2-mini-tg` (Inkling 2 Mini, text and images) as the secondary 16 GB option; 24 GB through 48 GB uses `inkling-2-mini-oq3e`, and 64 GB and above uses the Qwen4 recipe by hand. The installer on `main` (`install.sh`) still defaults to `inkling-2-mini-tg` on 16 GB Macs until `feat/nuemac-v3` merges; once Cascade is installed, `nuemac use nemotron-cascade-3-30b-tg` switches to it.

| Model / format | Weights (pinned) | Machine checked and memory | Recipe / limits |
| --- | --- | --- | --- |
| **Nemotron-Cascade-3-30B-A3B** (`nemotron_h`), Tech Guard `oQ2.7e-Cyber-TG-16G` MLX quant (100% 8-bit Mamba-2/Attn/Shared-Expert/Embed spine, Gram-refined 2/3-bit routed MoE, runtime 6-bit `lm_head`), **Nuemac v3** `K8V4` (`2.44 KiB/tok`), **8 custom Metal kernels + static-segment `mx.compile`**, 128K context, up to 6 concurrent slots: `nemotron-cascade-3-30b-tg` | [`Techguardai/Nemotron-Cascade-3-30B-A3B-oQ2.7e-Cyber-TG-16G-MLX`](https://huggingface.co/Techguardai/Nemotron-Cascade-3-30B-A3B-oQ2.7e-Cyber-TG-16G-MLX), 12.37 GiB (12.29 GiB resident w/ 6-bit head) | Mac mini M4 (10-core GPU), 16 GB, macOS 27.2.1. GPU wired limit 14.5 GB; `12.29 GiB` weights, `0.81 GiB` live cache budget (`K8V4` = `2.44 KiB/tok`); `71,087`-token cold prompt peaks at `13.24 GiB`; `3×6` burst flat at `13.25 GiB`. | Text-only hybrid Mamba-2 + NoPE Attention + 128-expert ReLU² MoE (`engine/families/nemotron_h`). **36.3–38.0 tok/s** solo, **73.9 / 84.2 agg tok/s** at `4 / 6` slots, **231–315 tok/s** prefill, **1.46 s** cold NVMe restore (`31.2×`), native `enable_thinking=False` toggle, Qwen3-Coder XML tool calling (`3/3`), `1K–64K` needle PASS (`4/4`). |

| **Inkling 2 Mini**, Tech Guard MLX quant (3-bit experts with 2-bit where measured safe, 6/8-bit attention, released vision tower), 96K context: `inkling-2-mini-tg`, **secondary 16 GB option** (16 GB default since 0.7.1; still the default of `main` `install.sh`) | [`Techguardai/Inkling-2-Mini-TG-MLX@dceee3c`](https://huggingface.co/Techguardai/Inkling-2-Mini-TG-MLX/tree/dceee3c4d4f323fc25834ea8e85509b798e4323b), 11.8 GB | Mac mini M4 (10-core GPU), 16 GB, macOS 26.5. GPU wired limit 14.5 GB; 10.4 GiB weights, 2.3 GiB for caches; a 94K-token prompt with 7% system memory free. | [inkling-2-mini](recipes/inkling-2-mini.md#images-070). Text and images (the vision tower loads per image); 94.2% top-1 agreement with the full model. **Nuemac Turbo v2 (`0.8.0`):** **27.3 tok/s** solo; **35.6 / 47.1 tok/s** total at 2 / 4 requests (`+21%`, `2.27 s` TTFT p95); **206.8 tok/s** 32K prefill (`+36%`, `32K` needle + Vision PASS). |

| **Inkling 2 Mini**, MLX oQ2.5e (mixed 2/3-bit experts, 8-bit attention), 96K context (16 GB default until 0.7.1) | [`mlx-community/Inkling-2-Mini-oQ2.5e-mtp@d4a4f3f`](https://huggingface.co/mlx-community/Inkling-2-Mini-oQ2.5e-mtp/tree/d4a4f3f555fdf6f06102de1865d07e8ac5effe6d), 10.9 GB (the drafter file is skipped) | Mac mini M4 (10-core GPU), 16 GB, macOS 26.5. GPU wired limit 14.5 GB; ~12 GB in use at 96K; 10-13% system memory free under load. | [inkling-2-mini](recipes/inkling-2-mini.md). Text and images (0.7.0: the vision tower loads per image on a 16 GB Mac); no audio. Up to 4 requests at once (`--slots`); see [concurrent requests](recipes/inkling-2-mini.md#concurrent-requests-050). Tested with oMLX 0.8.2 and 0.8.3; refuses to start if the oMLX internals it patches have changed. |

| **Inkling 2 Mini**, MLX oQ3e (3-bit experts, **Nuemac Turbo** `K8V4` global KV, 256K context, up to 8–12 slots, RAM+NVMe prefix cache): `inkling-2-mini-oq3e` | [`mlx-community/Inkling-2-Mini-oQ3e-mtp@5552e32`](https://huggingface.co/mlx-community/Inkling-2-Mini-oQ3e-mtp/tree/5552e32ec7a50fa8e9b0bfe2002aab72f8b78975), 13.1 GB (the drafter file is skipped) | Mac mini M4 Pro (16-core GPU), 24 GB, macOS 27.2.1. GPU wired limit 19.3–21.5 GB; 11.5 GiB weights + `8.70 GiB` live KV budget (`13 KiB/tok` = `~660K+` unique GPU tokens) + `16 GiB` warm NVMe cache. Needs 24 GB. | [inkling-2-mini, 24 GB](recipes/inkling-2-mini.md#24-gb-m4-pro-256k-context) / [Turbo report](../results/2026-12-08-inkling2-turbo/README.md). **Nuemac Turbo v2 (`0.8.0`):** **47.6 tok/s** solo; **66.9 / 83.9 / 97.1–98.2 tok/s** at 2 / 4 / 8 requests (`+36–37%`, `1.99–2.12 s` TTFT p95); **99.6 tok/s** @ 12; **372.3 tok/s** 32K prefill (`+28.6%`); **0.40 s** multi-turn; **1.50 s** 4-agent burst; **0.63 s** cold NVMe restore (`52 ms` tensor load). |

| **Qwen4-35B-A3B**, MLX oQ4e (`qwen4_moe`, **Nuemac Turbo v2 (`0.8.0`)**, `K8V4` + compacted indexer, 1M native context, up to 32 concurrent agents): `qwen4-35b-a3b-oq4e` | [`mlx-community/Qwen4-35B-A3B-oQ4e-mtp@1818a05`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp/tree/1818a053e7a73515b84be7661dd628c4db7e375f), 35.2 GB (32 GiB resident) | Mac Studio M4 Max (40-core GPU), 64 GB, macOS 27.2.1. GPU wired limit 60 GB (`iogpu.wired_limit_mb=60000`); `35.05 GiB` live shared GPU KV pool (`K8V4` + compacted indexer = `8.75 KiB/tok`; `~4.00M` unique, `5M–7M+` shared) + `32+ GiB` async NVMe prefix cache. Needs 64 GB. | [qwen4-35b-a3b](recipes/qwen4-35b-a3b.md) / [Nuemac Turbo report](../results/2026-12-08-qwen4-studio-turbo/README.md). **137.0 tok/s** single-user decode (**152.4 tok/s** code; **208.1 tok/s** peak with opt-in `--draft dflash2`), **475.1 tok/s** aggregate at 32 slots (`3.65 s` burst TTFT p95), **1,612 tok/s** cold prefill (**1,350 tok/s** under 4 active decoders), **216K two-hop & 520K needle PASS**, **0.55 s** cold-restart NVMe restore, `12/12` QA / `3/3` strict JSON tools. Text only; prebuilt native Metal oMLX `0.8.6rc2`. |

## Engine requirements

- macOS 14+, Apple Silicon. Raise the GPU wired limit for your Mac's tier:
  - **16 GB Mac (`nemotron-cascade-3-30b-tg`, `inkling-2-mini-tg`):** `sudo sysctl iogpu.wired_limit_mb=14500`
  - **24 GB Mac (`inkling-2-mini-oq3e`):** `sudo sysctl iogpu.wired_limit_mb=19300`
  - **64 GB Mac Studio (`qwen4-35b-a3b-oq4e`):** `sudo sysctl iogpu.wired_limit_mb=60000`
- **16–24 GB Inkling builds:** oMLX from Homebrew (`brew tap jundot/omlx https://github.com/jundot/omlx && brew install jundot/omlx/omlx`; the installer does this).
- **64 GB Mac Studio Qwen4 build:** uv venv with oMLX `0.8.5` + `xgrammar` (see [Qwen4 recipe](recipes/qwen4-35b-a3b.md#how-to-run-it-single-64-gb-mac-studio-m4-max); installer integration is next).
- **16 GB Nemotron-Cascade-3-30B-A3B (`nemotron-cascade-3-30b-tg`, Nuemac v3):** GPU wired limit `14500` MB (`iogpu.wired_limit_mb=14500`) and oMLX `0.8.7`.
- Nuemac runs with oMLX's Python, isolated (`python -I`), and does not use oMLX's server.

## Nuemac v3 engine support

Nuemac v3 (`feat/nuemac-v3`) adds these engine features:

- **Mistral 5 family** (`mistral_large5` / NemoChonk): engine adapter over oMLX `0.8.7` with DecodeBatch 12-slot support, a non-NAX DSA long-context scratch guard (100K–256K safe), depth-3 Lightning MTP with exact GDP recurrent-state rollback, and lazy vision. No speed figures are published for Mistral 5 yet.
- **Lazy vision** (Qwen4 and Mistral 5): `0.00 GiB` of vision weights resident during text-only serving; the vision tower loads on demand only when an image request arrives.
- **MarginalSpecController** (marginal speculation policy): a per-lane adaptive speculation width controller that adjusts draft depth based on observed round acceptance and active lanes.
- **CRC-32 verified peer KV prefix sync** (`--peer-cache-url`): advisory peer prefix-slab pulling with CRC-32 integrity verification before slab admission.
- **Startup parity self-check**: verifies the hardware signature and GPU wired-memory limit at server startup and exposes the status in health/telemetry.
- **oMLX 0.8.7 compatibility**: Inkling 2 Mini compatibility for oMLX `0.8.6`/`0.8.7` (positional call shim, cache prewarm, `mx.take` detach); Cascade and Mistral 5 target oMLX `0.8.7`.
- **Tight-weight-fill guard** (>= 72% GPU memory plan): automatically engages when model weights reach or exceed 72% of the GPU memory plan, capping the MLX buffer pool, enabling eager cache clears, and bounding prefill/RAM caps to prevent Metal OOM.

## Adding new models

Families with sliding-window or hybrid attention benefit most from Nuemac's cache layouts across 16 GB, 24 GB, and
64 GB Macs. A model gets a row above after its recipe passes the quality gate (known-answer questions, needle at
depth, KL / token-match checks) and an end-to-end A/B. See [adding a family](recipes/adding-a-family.md).
