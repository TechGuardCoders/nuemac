# Recipe book

Each page covers one model family on Nuemac. It gives the checkpoint, what decides the speed, the kernels and
cache layout, what worked and what didn't (with numbers), and the operating limits.

| Family | Hardware tier | Recipe |
| --- | --- | --- |
| **Inkling 2 Mini** (`inkling2_loop`) | 16 GB M4 Mac mini / 24 GB M4 Pro | [Window + 8-bit caches, split-K decode kernel, 96K/256K context, images, up to 4 concurrent users](inkling-2-mini.md) |
| **Qwen4-35B-A3B** (`qwen4_moe`) | **64 GB M4 Max Mac Studio** | [**Nuemac Turbo v2 (`0.8.0`)**: 137.0 tok/s solo (152.4 code; 208.1 peak DFlash2 v2), 1M native context, up to 32 concurrent agents (475.1 tok/s), 35.05 GiB / ~4.0M GPU KV pool, RAM+NVMe prefix cache (0.55 s cold NVMe)](qwen4-35b-a3b.md) |

Adding a model: [adding a family](adding-a-family.md) covers the steps in order and the checks a recipe must
pass.
