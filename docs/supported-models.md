# Supported models

Which checkpoints Nuemac serves, on which machines, and what each needs. Install Nuemac and a model with the
[quick start](../README.md). `nuemac models` lists these with their install state. `nuemac use <model>` switches
to one, downloading it the first time.

"Machine checked" is where the recipe was measured, not a promise for every Mac. Context, the KV cache and
macOS itself need memory beyond the weights. Each model's recipe lists its measured headroom.

| Model / format | Weights (pinned) | Machine checked and memory | Recipe / limits |
| --- | --- | --- | --- |
| **Nemotron-Cascade-3-30B-A3B** (`nemotron_h`), Tech Guard `oQ2.7e-Cyber-TG-16G` MLX quant (100% 8-bit Mamba-2/Attn/Shared-Expert/Embed spine, Gram-refined 2/3-bit routed MoE, runtime 6-bit `lm_head`), **Nuemac v3** `K8V4` (`2.44 KiB/tok`), **8 custom Metal kernels + static-segment `mx.compile`**, 128K context, up to 6 concurrent slots: `nemotron-cascade-3-30b-tg` | [`Techguardai/Nemotron-Cascade-3-30B-A3B-oQ2.7e-Cyber-TG-16G-MLX`](https://huggingface.co/Techguardai/Nemotron-Cascade-3-30B-A3B-oQ2.7e-Cyber-TG-16G-MLX), 12.37 GiB (12.29 GiB resident w/ 6-bit head) | Mac mini M4 (10-core GPU), 16 GB, macOS 27.2.1. GPU wired limit 14.5 GB; `12.29 GiB` weights, `0.81 GiB` live cache budget (`K8V4` = `2.44 KiB/tok`); `71,087`-token cold prompt peaks at `13.24 GiB`; `3×6` burst flat at `13.25 GiB`. | Text-only hybrid Mamba-2 + NoPE Attention + 128-expert ReLU² MoE (`engine/families/nemotron_h`). **36.3–38.0 tok/s** solo, **73.9 / 84.2 agg tok/s** at `4 / 6` slots, **231–315 tok/s** prefill, **1.46 s** cold NVMe restore (`31.2×`), native `enable_thinking=False` toggle, Qwen3-Coder XML tool calling (`3/3`), `1K–64K` needle PASS (`4/4`). |

| **Inkling 2 Mini**, Tech Guard MLX quant (3-bit experts with 2-bit where measured safe, 6/8-bit attention, released vision tower), 96K context: `inkling-2-mini-tg`, **16 GB default since 0.7.1** | [`Techguardai/Inkling-2-Mini-TG-MLX@dceee3c`](https://huggingface.co/Techguardai/Inkling-2-Mini-TG-MLX/tree/dceee3c4d4f323fc25834ea8e85509b798e4323b), 11.8 GB | Mac mini M4 (10-core GPU), 16 GB, macOS 26.5. GPU wired limit 14.5 GB; 10.4 GiB weights, 2.3 GiB for caches; a 94K-token prompt with 7% system memory free. | [inkling-2-mini](recipes/inkling-2-mini.md#images-070). Text and images (the vision tower loads per image); 94.2% top-1 agreement with the full model. |

| **Inkling 2 Mini**, MLX oQ2.5e (mixed 2/3-bit experts, 8-bit attention), 96K context (16 GB default until 0.7.1) | [`mlx-community/Inkling-2-Mini-oQ2.5e-mtp@d4a4f3f`](https://huggingface.co/mlx-community/Inkling-2-Mini-oQ2.5e-mtp/tree/d4a4f3f555fdf6f06102de1865d07e8ac5effe6d), 10.9 GB (the drafter file is skipped) | Mac mini M4 (10-core GPU), 16 GB, macOS 26.5. GPU wired limit 14.5 GB; ~12 GB in use at 96K; 10-13% system memory free under load. | [inkling-2-mini](recipes/inkling-2-mini.md). Text and images (0.7.0: the vision tower loads per image on a 16 GB Mac); no audio. Up to 4 requests at once (`--slots`); see [concurrent requests](recipes/inkling-2-mini.md#concurrent-requests-050). Tested with oMLX 0.8.2 and 0.8.3; refuses to start if the oMLX internals it patches have changed. |

| **Inkling 2 Mini**, MLX oQ3e (3-bit experts, **Nuemac Turbo** `K8V4` global KV, 256K context, up to 8 slots, RAM+NVMe prefix cache): `inkling-2-mini-oq3e` | [`mlx-community/Inkling-2-Mini-oQ3e-mtp@5552e32`](https://huggingface.co/mlx-community/Inkling-2-Mini-oQ3e-mtp/tree/5552e32ec7a50fa8e9b0bfe2002aab72f8b78975), 13.1 GB (the drafter file is skipped) | Mac mini M4 Pro (16-core GPU), 24 GB, macOS 27.2.1. GPU wired limit 19.3–21.5 GB; 11.5 GiB weights + `8.70 GiB` live KV budget (`13 KiB/tok` = `~660K+` unique GPU tokens) + `16 GiB` warm NVMe cache. Needs 24 GB. | [inkling-2-mini, 24 GB](recipes/inkling-2-mini.md#24-gb-m4-pro-256k-context) / [Turbo report](../results/2026-12-08-inkling2-turbo/README.md). **42.5 tok/s** solo, **55.1 / 63.2 / 71.5 tok/s** at 2 / 4 / 8 slots (`+12–27%`), **0.44 s** multi-turn TTFT (`22.2×`), **2.23 s** 4-agent burst TTFT (`26.8×`), `KL 0.00053` (`100%` top-1), `12/12` QA, `32K` needle PASS. |

| **Qwen4-35B-A3B**, MLX oQ4e (`qwen4_moe`, **Nuemac Turbo**, `K8V4` + compacted indexer, 1M native context, up to 32 concurrent agents): `qwen4-35b-a3b-oq4e` | [`mlx-community/Qwen4-35B-A3B-oQ4e-mtp@1818a05`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp/tree/1818a053e7a73515b84be7661dd628c4db7e375f), 35.2 GB (32 GiB resident) | Mac Studio M4 Max (40-core GPU), 64 GB, macOS 27.2.1. GPU wired limit 60 GB (`iogpu.wired_limit_mb=60000`); `23.13 GiB` live shared GPU KV pool (`8.75 KiB/tok` = `~2.55M–2.76M` unique live tokens; `3.3x` smaller shared slabs) + `32+ GiB` warm NVMe prefix cache. Needs 64 GB. | [qwen4-35b-a3b](recipes/qwen4-35b-a3b.md) / [Nuemac Turbo report](../results/2026-12-08-qwen4-studio-turbo/README.md). **131.0 tok/s** single-user (**270.2 tok/s** w/ opt-in `--draft dflash2`), **456.1 tok/s** across 32 slots, **0.095 s** multi-turn TTFT (`66.8x`), **520,452-token** needle PASS (`47.88 GiB` peak), `12/12` QA, `KL 0.00168` (`100%` top-1 vs BF16). Text only; uses a uv venv with oMLX `0.8.5` + `xgrammar`. |

## Engine requirements

- macOS 14+, Apple Silicon. Raise the GPU wired limit for your Mac's tier:
  - **16 GB Mac (`inkling-2-mini-tg`):** `sudo sysctl iogpu.wired_limit_mb=14500`
  - **24 GB Mac (`inkling-2-mini-oq3e`):** `sudo sysctl iogpu.wired_limit_mb=19300`
  - **64 GB Mac Studio (`qwen4-35b-a3b-oq4e`):** `sudo sysctl iogpu.wired_limit_mb=60000`
- **16–24 GB Inkling builds:** oMLX from Homebrew (`brew tap jundot/omlx https://github.com/jundot/omlx && brew install jundot/omlx/omlx`; the installer does this).
- **64 GB Mac Studio Qwen4 build:** uv venv with oMLX `0.8.5` + `xgrammar` (see [Qwen4 recipe](recipes/qwen4-35b-a3b.md#how-to-run-it-single-64-gb-mac-studio-m4-max); installer integration is next).
- Nuemac runs with oMLX's Python, isolated (`python -I`), and does not use oMLX's server.

## Adding new models

Families with sliding-window or hybrid attention benefit most from Nuemac's cache layouts across 16 GB, 24 GB, and
64 GB Macs. A model gets a row above after its recipe passes the quality gate (known-answer questions, needle at
depth, KL / token-match checks) and an end-to-end A/B. See [adding a family](recipes/adding-a-family.md).
