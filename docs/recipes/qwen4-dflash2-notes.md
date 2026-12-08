# Qwen4-35B-A3B DFlash2 Reference Notes

Pre-implementation specification verified against:
- Draft checkpoint: `RadixArk/Qwen4-35B-A3B-Dflash2` (`config.json`, `README.md`, **Apache-2.0** license confirmed via `LICENSE` and `cardData.license`)
- Runtime reference: `incoai/splash` (Apache-2.0): `runtime/model/Qwen4ExpTarget.cpp`, `runtime/model/DFlashDraft.cpp`, `runtime/model/DraftCheckpoint.cpp`, `docs/models.md`, `docs/internals.md`
- Target runtime on Studio 2: `oMLX 0.8.5`, `MLX 0.32.5`, `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` (`qwen4_moe`, 40 layers, 256 routed experts / 8 active + 1 shared, hidden 2048, vocab 248320, 30 GDN + 10 QSA layers).

## 1. Target Capture Point (Correctness-Critical)

- Target layer IDs: `dflash_config.target_layer_ids = [19, 23, 27, 31, 35]` (5 layers, 0-indexed).
- **Exact captured tensor:** For each `target_layer_id` `i`, capture the **mixed, normalized input produced by layer `i + 1`'s `mixerHyper` (hyper-connection input mixer)** — *not* the raw stream mean and *not* the final model-level `hyper_connection_mixer`.
  - Verified in `incoai/splash` `runtime/model/Qwen4ExpTarget.cpp` (lines 233–238):
    `addMix(step, layer.mixerHyper, b.normalized, ...)` followed by `if (geometry_.draftReadsNextMix && index) addDraftCapture(step, index - 1, b.normalized)`.
  - Shape per captured layer: `[B, T, 2048]` (bf16); concatenated across the 5 target layers into `[B, T, 10240]`.
  - Final model norm is **not** read (Qwen4 has no output RMSNorm; its final `hyper_connection_mixer` feeds `lm_head`).
- **oMLX 0.8.5 warning:** `Qwen4ExpModel.__call__` already exposes `capture_layer_ids` / `hidden_sink`, but at `index in capture` it calls `self.hyper_connection_mixer(...)` (the final model-level mixer), not `layers[index + 1]`'s mixer. Do **not** rely on oMLX's default `hidden_sink` without verifying it produces `>= 3.8` (target `~4.1`) greedy acceptance on MBPP/MT-Bench.

## 2. Draft Model Architecture (`DFlash2DraftModel`)

Checkpoint tensors (`model.safetensors`, 395,158,784 params, 81 BF16 tensors, ~0.79 GB):

- **Shared target weights (`has_embed_tokens: false`):**
  - Anchor token row uses the target's `embed_tokens` table row.
  - Mask rows (`block_size - 1 = 7` rows per lane) use `mask_token_id = 248077` (`<|MASK|>`) from the target's `embed_tokens` table unless the checkpoint ships `mask_embedding` (checked via `DraftCheckpoint.cpp`; `RadixArk/Qwen4-35B-A3B-Dflash2` ships a single `model.safetensors`, no separate `mask_embedding.safetensors`).
  - Vocabulary head uses the target's `lm_head` (`[248320, 2048]`, 6-bit in oQ4e).
- **Context projection & draft sliding K/V (`DFlashDraft::addContextPrefill`, `addContextRebuild`, `addContextCommit`):**
  - Captured target hidden states `[B, T, 5 * 2048]` pass through `fc` (`[2048, 10240]`) then `hidden_norm` (RMSNorm, eps `1e-6`).
  - For each of the 5 draft layers, the K/V rows of that layer's `self_attn.{k_proj,v_proj}` (`2 KV heads x 128 = 256` each) project the normalized context hidden rows, apply `k_norm` (head_dim 128) and RoPE (`rope_theta = 1e7`, NeoX style), and write into the lane's 2048-token sliding ring buffer (`5,120 B/token` BF16 → `~10 MiB/slot`).
  - **Prompt reuse / rebuild:** Keeping the normalized context window (`2048 x 2048 x 2 B = 8 MiB/slot`, or `~2.25–8 MiB`) allows rebuilding the 5-layer K/V rings on restore without re-running the target (`addContextRebuild`). Multi-turn `self.idle` prompt reuse in NueMac must snapshot/restore or rebuild this window.
- **5 causal GQA layers (`DFlashDraft::addDecode`, `conv_kernel_size = 2`, `conv_group_size = 16`):**
  - Each layer has two dynamic short convolutions: `attention_conv` and `mlp_conv`, each with `base_kernel` (`[2, 2, 2048]`) and `kernel_projection` (`dynamicSize` from normalized input), run in two stages (`Prepare` before QKV / Gate+Up, `Residual` combining projection output with residual stream).
  - Attention: 16 Q heads, 2 KV heads, head_dim 128, `q_norm` and `k_norm` (RMSNorm 128), RoPE `1e7`, causal over the lane's 2048-token sliding context + current 8-token draft block.
  - MLP: SwiGLU (`gate_proj`, `up_proj`, `down_proj`, intermediate 6144).
- **Final norm, logits, and selector:**
  - `norm` (RMSNorm 2048) → shared target `lm_head` → draft logits `[L * 8, 248320]` (`output_multiplier = 1.0`, no softcap).
  - Tree selector (Phase 4 stretch): `candidate_selector.hidden_projection` (`[256, 2048]`), `predecessor_codebook` (`[248320, 256]`), `successor_codebook` (`[248320, 256]`), `selector_rank = 256`, `selector_top_k = 16`. Phase 1–3 chain verify reads chain probabilities directly from draft logits.

## 3. Batched Serving & NueMac-Specific Engineering Constraints

Verified against `engine/families/qwen4/` and `oMLX 0.8.5` on Studio 2:

1. **GDN verify must NOT store full per-row recurrent states:** One sequence's 30-layer GDN recurrent state is ~60 MiB (~960 MiB at 16 lanes). Storing an 8-row recurrent-state tape would take ~7.7 GiB and OOM a 64 GB Studio. Follow Splash's `verify_gdn_fused` pattern: keep only the pre-block state (`1x`, already in cache) plus the tiny per-row projected GDN inputs (`k, v, beta, g`), and fold only the accepted `m_lane` prefix on commit.
2. **Per-lane rollback in `Q8Batch` (`q8kv.py`):** `_RaggedQ8KV.trim(n)` currently trims uniformly across all rows and `_batch()` raises for `length != 1`. Worse, `BatchQSAKVCache` left-pads `index_keys` to `max(lens)`: per-lane variable acceptance changes relative `left_padding` every cycle. Indexer state must move to per-lane offsets/ragged storage so per-lane rollback is O(1) without full-bank re-padding.
3. **MoE routed-decode ceiling (`WINDOW_MAX_ROWS = 16`):** `omlx/patches/qwen35_moe_routed_decode.py` hard-caps its fused verify/decode kernel at 16 rows. At `R = 24..128` rows, execution drops to MLX `switch_glu` (`gather_qmm`). Phase 0 explicitly measures whether `switch_glu` scales smoothly past `R = 16`.
4. **Fused Metal rejection sampling:** Materializing `[128, 248320]` FP32 probabilities for `p` and `q` in MLX would burn ~254 MiB/step. Extend `engine/nuekernels/sample.py` (which already computes the radix filter cutoff `thr_out`) into a fused rejection-sampling + residual-draw kernel for sampled lanes.
5. **Memory plan headroom (`58.6 / 58.6 GiB` today):** Budget `~0.79 GiB` draft weights + `~0.16 GiB` draft KV (16 slots) + verify logits/activations explicitly in `Engine.__init__` so 16 slots at `ctx = 262144` stays safely under `60,000 MB`.
