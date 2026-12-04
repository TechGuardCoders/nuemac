# Recipe book

Each page covers one model family on Nuemac. It gives the checkpoint, what decides the speed, the kernels and
cache layout, what worked and what didn't (with numbers), and the operating limits.

| Family | Recipe |
| --- | --- |
| Inkling 2 Mini (`inkling2_loop`) | [MLX on a 16 GB M4 Mac mini: window + 8-bit caches, split-K decode kernel, 96K context](inkling-2-mini.md) |
| Qwen4-35B-A3B (`qwen4_moe`), experimental | [oQ6e MLX on a 64 GB M4 Max Mac Studio: oMLX's model code on the Nuemac engine, 78 tok/s, one request at a time](qwen4-35b-a3b.md) |

Adding a model: [adding a family](adding-a-family.md) covers the steps in order and the checks a recipe must
pass.
