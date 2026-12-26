"""Qwen4 MoE (model type ``qwen4_moe``): Qwen4-35B-A3B, hybrid Gated DeltaNet + QSA sparse attention.

Runs on oMLX's vendored mlx-vlm ``qwen4_exp`` model code (oMLX serves it as its Qwen3.8 Flash-Next family):
- 40 layers: 30 Gated DeltaNet (linear attention, a fixed-size recurrent state per sequence) and 10 full-attention
  layers with a sparse-attention indexer (QSA), whose KV cache grows with the context;
- 256-expert MoE, 3B parameters active a token, plus a per-layer n-gram embedding table (PLE) that oMLX keeps
  memory-mapped.

This family adapts that model to the Nuemac engine. Text only for now (no vision tower, no MTP drafts), one
sequence at a time, or several in a persistent decode batch (DecodeBatch).
"""
import json
import logging
import threading
from pathlib import Path

import mlx.core as mx

log = logging.getLogger("nuemac.qwen4")

NAME = "qwen4"
MODEL_TYPES = frozenset({"qwen4_moe"})
TESTED_OMLX = ("0.8.5", "0.8.6rc2", "0.8.6", "0.8.7")
PASS_IMAGE_IDS = True

_VISION = {"mode": "lazy", "path": None, "processor": None, "config": None, "bits": 0}
# Prompt reading (engine):
# - PREFILL_CHUNK: chunk width while other requests are decoding. 1024 (vs 256) avoids 4x redundant MoE weight reads
#   on 64 GB Studios while keeping decode inter-token jitter bounded. Override via --prefill-chunk or NUEMAC_PREFILL_CHUNK.
# - PREFILL_POOL_GB: keep 2 GiB of freed buffers between chunks (re-allocating workspaces cost ~40% of prompt time).
PREFILL_POOL_GB = 2.0
PREFILL_CHUNK = 1024
PREFILL_CHUNK_ALONE = 4096
BF16_SLACK = 1.3          # see _per_token
# Attention K/V stored compactly by default (q8kv.py):
#   kv_bits=4 (K8V4: 8-bit K, 4-bit V + compacted rolling-tail indexer, default): ~8.96 KB/tok (+58% pool, KL 0.0017 vs bf16)
#   kv_bits=8 (K8V8 + compacted rolling-tail indexer): ~11.52 KB/tok (bit-exact indexer, KL 0.0014 vs bf16)
#   kv_bits=16: BF16 (~31.3 KB/tok)
KV_BITS = 4


def check_omlx(expect):
    import importlib.metadata as md

    have = md.version("omlx")
    tested = tuple(expect.replace(",", " ").split()) if isinstance(expect, str) else tuple(expect or ())
    if tested and have not in tested:
        log.warning("oMLX %s installed; Nuemac was tested with %s", have, " / ".join(tested))
    return have


class TextModel:
    """The engine's view of the language model.

    model.model(ids, cache) runs the layers and returns the last position's logits (the engine only ever reads the
    last row of a prefill chunk, so the vocabulary projection is skipped for the rest); logits_from_hidden passes
    them through. model(x, cache=cache) returns logits for every row (draft verification).
    """

    def __init__(self, lm, config, owner=None, kv_bits=16, dflash2=None, hkv_cfg=None):
        self.lm = lm
        self.config = config
        self.owner = owner      # the outer model carries the MTP head; lm only holds a weak reference to it
        self.kv_bits = kv_bits  # 8: the attention layers' K/V is stored 8-bit (q8kv.py)
        self.dflash2 = dflash2  # DFlash2DraftModel when loaded
        self.hkv_cfg = hkv_cfg  # Opt-in HorizonKV NVMe Direct-I/O L4 config (NUEMAC_HKV_L4=1)

    def model(self, ids, cache, input_embeddings=None, need_logits=True):
        if ids is None and input_embeddings is None:
            raise ValueError("qwen4: either ids or input_embeddings is required")
        if not need_logits:
            # Skip the 248K-vocab lm_head projection on intermediate prefill chunks
            return self.lm.model(ids, inputs_embeds=input_embeddings, cache=cache)[:, -1:, :]
        return self.lm(ids, inputs_embeds=input_embeddings, cache=cache, logits_to_keep=1).logits

    @staticmethod
    def logits_from_hidden(h):
        return h

    def __call__(self, x, cache=None):
        return self.lm(x, cache=cache).logits

    def parameters(self):
        return self.lm.parameters()


class Tokenizer:
    """encode/decode/apply_chat_template over the checkpoint's own Qwen4 tokenizer and chat renderer.

    The renderer (oMLX's segment chat) returns the prompt text together with the token ids it encoded; encode()
    hands those ids back instead of re-tokenizing the text, so special tokens stay exactly as rendered.
    The generation prompt ends with an open <think>; `opens_think` records that for the request's output parser
    (per thread: the server renders the prompt and builds the parser on the same request thread).
    """

    def __init__(self, processor, model_path):
        self.local = threading.local()
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.eos_token_id = getattr(self.tokenizer, "eos_token_id", None)
        try:
            gen = json.load(open(Path(model_path) / "generation_config.json"))
            eos = gen.get("eos_token_id")
            self.eos_token_ids = [eos] if isinstance(eos, int) else list(eos or [])
        except (OSError, ValueError):
            self.eos_token_ids = []

    def encode(self, text, add_special_tokens=True):
        ids = getattr(text, "token_ids", None)
        if ids is not None:
            return list(ids)
        return list(self.tokenizer.encode(str(text), add_special_tokens=add_special_tokens))

    def decode(self, ids, **kwargs):
        return self.tokenizer.decode(list(ids), **kwargs)

    # Qwen4's renderer knows off/low/high/xhigh and raises on anything else (and on enable_thinking=False with an
    # effort): map the names OpenAI-style clients send instead of answering them with an error.
    EFFORTS = {"none": "off", "minimal": "low", "low": "low", "medium": "high", "high": "high", "xhigh": "xhigh",
               "max": "xhigh", "off": "off"}

    @staticmethod
    def _norm_image_messages(messages):
        """Normalize OpenAI `image_url`/`input_image` parts to `{"type": "image"}` for Qwen4's chat template."""
        out = []
        for m in messages:
            c = m.get("content") if isinstance(m, dict) else None
            if isinstance(c, list) and any(isinstance(p, dict) and p.get("type") in ("image_url", "input_image") for p in c):
                nc = [{"type": "image"} if (isinstance(p, dict) and p.get("type") in ("image_url", "input_image")) else p for p in c]
                m = dict(m)
                m["content"] = nc
            out.append(m)
        return out

    def apply_chat_template(self, messages, tools=None, add_generation_prompt=True, tokenize=False, **kwargs):
        effort = kwargs.pop("reasoning_effort", None)
        thinking = kwargs.pop("enable_thinking", None)
        if effort is not None:
            effort = self.EFFORTS.get(str(effort).strip().lower())      # unknown -> the model's default
        if thinking is False:
            effort = "off"
        if effort is not None:
            kwargs["reasoning_effort"] = effort
        elif thinking is not None:
            kwargs["enable_thinking"] = bool(thinking)
        msgs = self._norm_image_messages(messages)
        out = self.processor.apply_chat_template(msgs, tools=tools, add_generation_prompt=add_generation_prompt,
                                                 tokenize=tokenize, **kwargs)
        if not tokenize:
            self.local.opens_think = str(out).rstrip().endswith("<think>")
        return out


# oMLX's load-time kernel patches for the Qwen3.5/Qwen4 hybrid family, in the order its VLM engine applies them
# (omlx/engine/vlm.py, VLMBatchedEngine.start), with its defaults: fused Gated DeltaNet decode prework and norm-gate,
# the MoE router / routed-decode / weighted-sum kernels, chunked GDN prefill and the 256-dim attention kernels.
# Without them the same model decoded 82 tok/s on an M4 Max where oMLX's server did 107. A8 prefill stays off, as
# in oMLX (it changes numerics). Each patch is class-level and idempotent; one that doesn't apply is skipped.
OMLX_KERNEL_PATCHES = (
    ("sdpa256_attention", "apply_sdpa256_attention_patch", False),
    ("qwen35_fa256_attention", "apply_qwen35_fa256_attention_patch", False),
    ("qwen35_gdn_prework", "apply_qwen35_gdn_prework_patch", False),
    ("qwen35_verify_sdpa_split", "apply_qwen35_verify_sdpa_split_patch", False),
    ("qwen35_gdn_chunked", "apply_qwen35_gdn_prefill_patch", False),
    ("qwen35_q4_mlp", "apply_qwen35_q4_mlp_patch", False),
    ("qwen35_q4_mlp", "apply_qwen35_q4_prefill_linear_patch", True),
    ("qwen35_moe_router", "apply_qwen35_moe_router_patch", False),
    ("qwen35_moe_routed_decode", "apply_qwen35_moe_routed_decode_patch", False),
    ("qwen35_moe_weighted_sum", "apply_qwen35_moe_weighted_sum_patch", False),
    ("qwen35_ragged_decode", "apply_qwen35_ragged_decode_patch", False),
    ("qwen35_padded_row_attention", "apply_qwen35_padded_row_attention_patch", False),
)


def apply_kernel_patches(vlm_model, *, is_oqh=False):
    import importlib
    import os

    applied = []
    for module, fn, takes_model in OMLX_KERNEL_PATCHES:
        try:
            f = getattr(importlib.import_module("omlx.patches." + module), fn)
            f(vlm_model) if takes_model else f()
            applied.append(fn[len("apply_"):-len("_patch")])
        except Exception as e:  # noqa: BLE001  as oMLX: a patch that doesn't fit this build is skipped
            log.warning("qwen4: oMLX kernel patch %s not applied: %s", fn, e)
    # Opt-in INT8 Activation Prefill (oMLX 0.8.5/0.8.6rc2 qwen35_oq_a8; skipped on oQh trellis builds)
    if os.environ.get("NUEMAC_A8_PREFILL", "0") == "1" and not is_oqh:
        try:
            from omlx.patches.qwen35_oq_a8 import apply_qwen35_oq_a8_patch

            min_tok = int(os.environ.get("NUEMAC_A8_PREFILL_MIN_TOKENS", "128"))
            if apply_qwen35_oq_a8_patch(vlm_model, min_tokens=min_tok):
                applied.append(f"oq_a8(min={min_tok})")
        except Exception as e:  # noqa: BLE001
            log.warning("qwen4: oQ A8 prefill patch not applied: %s", e)
    log.info("qwen4: oMLX kernel patches: %s", ", ".join(applied))


def load(model_path, options):
    """Load with oMLX's own sequence for qwen4_moe: its pre-load patches and mlx-vlm compatibility patch, the
    sanitize-on-load context, a lazy mlx-vlm load (the checkpoint ships its tokenizer and chat renderer as code),
    then its load-time kernel patches."""
    check_omlx(options.get("expect_omlx") or TESTED_OMLX)
    from mlx_vlm.utils import load as vlm_load
    from omlx.engine.vlm import _force_qwen4_exp_sanitize_on_load, install_segment_chat
    from omlx.patches.mlx_vlm_qwen4_exp_compat import (
        apply_mlx_vlm_qwen4_exp_compat_patch,
        configure_qwen4_exp_runtime,
    )
    from omlx.utils.model_loading import maybe_apply_pre_load_patches

    maybe_apply_pre_load_patches(str(model_path), model_settings=None, for_vlm=True)
    apply_mlx_vlm_qwen4_exp_compat_patch()
    ple = configure_qwen4_exp_runtime(model_path, mode=options.get("ple") or None,
                                      mtp_enabled=bool(options.get("mtp", False)))
    log.info("qwen4: n-gram (PLE) table %s", ple)
    with _force_qwen4_exp_sanitize_on_load(Path(model_path)):
        model, processor = vlm_load(model_path, lazy=True, trust_remote_code=True)
    install_segment_chat(processor)
    fast = options.get("kernel_patches", True)
    lm = model.language_model
    vision = getattr(model, "vision_tower", None)
    vis_mode = str(options.get("vision") or "lazy").strip().lower()
    vis_shard = Path(model_path) / "nuemac_vision.safetensors"
    has_vis_cfg = getattr(model.config, "vision_config", None) is not None
    _VISION["mode"] = vis_mode
    _VISION["path"] = str(vis_shard) if vis_shard.exists() else None
    _VISION["processor"] = processor
    _VISION["config"] = model.config
    _VISION["bits"] = int(options.get("vision_bits", 0) or 0)
    if vision is not None:
        if vis_mode == "on" and not vis_shard.exists():
            mx.eval(vision.parameters())
        else:
            # Lazy / off: keep 0.00 GiB of vision weights resident until an image request arrives
            model.vision_tower = None
    if vis_mode != "off" and has_vis_cfg and vis_shard.exists():
        log.info("qwen4: vision %s ready (%s, 0.00 GiB steady-state)", vis_mode, vis_shard.name)
    mtp = getattr(model, "mtp", None)
    mx.eval(lm.parameters(), mtp.parameters() if mtp is not None else [])
    if options.get("requant"):
        from .requant import requantize

        for rule, (n, b0, b1) in requantize(lm, options["requant"]).items():
            log.info("qwen4: requantized %d modules (%s): %.2f -> %.2f GiB", n, rule, b0 / 2**30, b1 / 2**30)
    if fast:
        # as oMLX after materializing: each MoE layer's routed gate and up experts regrouped into one gate_up_proj
        # (bit-exact; 2 expert launches a layer instead of 3, and the layout its fused routed-expert decode needs)
        from omlx.patches.moe_gate_up_fusion import apply_moe_gate_up_fusion

        is_oqh = False
        try:
            from omlx.utils.model_loading import is_oqh_checkpoint

            is_oqh = bool(is_oqh_checkpoint(str(model_path)))
        except Exception:  # noqa: BLE001
            pass
        log.info("qwen4: MoE gate/up fused in %d layers (oqh=%s)", apply_moe_gate_up_fusion(model), is_oqh)
        apply_kernel_patches(model, is_oqh=is_oqh)
        from . import turbo

        turbo.install()
    if options.get("ple_fast", True):
        # oMLX's SSD-backed n-gram table, read with one vectorized gather per file instead of per-row madvise and
        # per-shard copies (same bytes; decode +5% at 1 request, +10% at 8 on an M4 Max). See ple_fast.py.
        from . import ple_fast

        ple_fast.install()
    from hkv_l4 import HKVConfig, patch_qwen4_hkv

    hkv_cfg = HKVConfig.from_env(default_subdir="nuemac-hkv-qwen4")
    kv_bits = int(options.get("kv_bits") or KV_BITS)
    if hkv_cfg.enabled:
        patch_qwen4_hkv(lm.model)
        log.info(
            "qwen4: HKV NVMe Direct-I/O L4 ENABLED (dir=%s, hot_window=%d, refresh_interval=%d)",
            hkv_cfg.disk_dir or "ram-fallback",
            hkv_cfg.hot_window,
            hkv_cfg.refresh_interval,
        )
    elif kv_bits in (4, 8):
        # Compact K8V8 (kv_bits=8) or K8V4 (kv_bits=4: 8-bit K + 4-bit V) with compacted rolling-tail indexer
        # and zero-copy shared-prefix pool (see q8kv.py)
        from . import q8kv

        q8kv.install(v_bits=kv_bits)
    elif kv_bits != 16:
        raise ValueError(f"qwen4: kv_bits {kv_bits} (4, 8 or 16)")
    log.info("qwen4: %d layers (%d linear-attention), %.2f GiB resident", len(lm.model.layers),
             sum(1 for l in lm.model.layers if getattr(l, "is_linear", False)), mx.get_active_memory() / 2**30)
    if mtp is not None:
        log.info("qwen4: MTP head loaded")

    draft_mode = options.get("draft", "auto")
    draft_model = None
    if draft_mode == "dflash2":
        explicit = options.get("draft_model") or ""
        cand_path = Path(explicit) if explicit else (Path(model_path).resolve().parent / "Qwen4-35B-A3B-Dflash2")
        has_draft = cand_path.is_dir() and (cand_path / "model.safetensors").is_file()
        if not has_draft:
            raise FileNotFoundError(f"qwen4: --draft dflash2 requested, but draft model not found at {cand_path}")
        if kv_bits not in (4, 8):
            raise ValueError("qwen4: --draft dflash2 requires --kv-bits 8 or 4 (ragged QSA cache)")
        from .dflash2 import DFlash2DraftModel

        draft_model = DFlash2DraftModel(str(cand_path), lm)

    return (
        TextModel(
            lm,
            model.config,
            model if mtp is not None else None,
            kv_bits,
            dflash2=draft_model,
            hkv_cfg=hkv_cfg if hkv_cfg.enabled else None,
        ),
        Tokenizer(processor, model_path),
    )


class MTPDrafter:
    """Drafts from the checkpoint's own MTP head (oMLX's Lightning MTP for this model family), for one request
    decoding alone. A cycle verifies [pending token, drafts] in one backbone pass, rolls the caches back to the
    accepted prefix (the model's own speculative-cache transaction: K/V trimmed, linear-attention and n-gram state
    replayed), folds the committed tokens into the head's history and chains the next drafts on the head's output.

    The verify pass runs through oMLX's backbone call, which arms its row-exact verify kernels. Greedy output can
    still differ from plain decode where the top two tokens are a near-tie in bf16 (measured: first difference after
    17-78 tokens, each at a top-2 logit gap of 0.0-0.4 where the median gap was 3-14)."""

    def __init__(self, model, depth=1):
        from omlx.patches.mlx_lm_mtp.batch_generator import _call_backbone

        self._backbone = _call_backbone
        self.lm = model.lm
        self.head = self.lm.make_mtp_cache()
        self.hist = 0                     # committed entries in the head's cache
        self.depth = max(1, int(depth))
        self.drafts = []                  # drafts for the token after the pending one
        self.at = -1                      # len(request tokens) the drafts were made at
        self.stats = [0, 0, 0]            # checks, drafted, accepted
        self.secs = [0.0, 0.0, 0.0, 0]    # verify, commit+draft, unused, unused
        self._hidden = self._trans = None
        self._k = 0

    def verify(self, cache, tok0, drafts):
        """Logits for every row of [tok0] + drafts; the cache holds them all until commit()."""
        x = mx.array([[tok0] + list(drafts)], dtype=mx.int32)
        logits, self._hidden, self._trans = self._backbone(self.lm, x, cache, 1)
        self._k = len(drafts)
        return logits[0]

    def commit(self, cache, drafts, m, nxt):
        """Keep tok0 and the first m drafts in the cache; nxt is the token sampled after them. Drafts the next
        cycle's tokens."""
        k = self._k
        if self._trans is not None:
            self.lm.rollback_speculative_cache(cache, self._trans, [m], k + 1)
        if k:
            self.stats[0] += 1
            self.stats[1] += k
            self.stats[2] += m
        committed = list(drafts[:m]) + [nxt]
        logits, hh = self.lm.mtp_forward(self._hidden[:, :m + 1], mx.array([committed], dtype=mx.int32), self.head,
                                         return_hidden=True, logits_keep=1)
        self._hidden = self._trans = None
        self.hist += m + 1
        toks, h = [], hh[:, -1:]
        for j in range(self.depth):
            t = mx.argmax(logits[:, -1, :], axis=-1)
            toks.append(t)
            if j + 1 == self.depth:
                break
            logits, hh = self.lm.mtp_forward(h, t.reshape(1, 1), self.head, return_hidden=True)
            h = hh[:, -1:]
        out = mx.concatenate(toks)
        mx.eval(out)
        for c in self.head:              # chained steps are speculative: the head keeps committed entries only
            extra = int(c.offset) - self.hist
            if extra > 0:
                c.trim(extra)
        self.drafts = out.tolist()
        return self.drafts


class DecodeBatch:
    """The sequences decoding together, as one left-padded batch of oMLX's batched caches (BatchQSAKVCache for the
    attention layers, a batched ArraysCache for the linear-attention and n-gram state). It persists across steps:
    a sequence joining is merged in, one leaving (paused, finished, decoding alone) is extracted back into its own
    caches and filtered out, so a step with unchanged membership copies nothing. Measured on a 64 GB M4 Max: join
    0.03 s for 4 sequences, leave 0.004 s, extract 0.002 s.

    The engine owns the rows: `rows` are its request objects, whose `.cache` is None while they are in the batch."""

    def __init__(self):
        self.rows = []
        self.cache = None

    def cache_for(self, reqs):
        """The batch holding exactly reqs (merging in and extracting out as needed). Returns (cache, rows in batch
        order)."""
        for r in [r for r in self.rows if r not in reqs]:
            self.release(r)
        new = [r for r in reqs if r not in self.rows]
        if new:
            merged = [type(layer[0]).merge(list(layer)) for layer in zip(*[r.cache for r in new])]
            if self.cache is None:
                self.cache = merged
            else:
                for a, b in zip(self.cache, merged):
                    a.extend(b)
            for r in new:
                r.cache = None
            self.rows += new
        return self.cache, list(self.rows)

    @staticmethod
    def _extract_detached(c, k):
        """Extract row `k` from batched cache `c` without aliasing the full B-lane MLX buffer.

        `mlx_lm.models.cache.ArraysCache.extract(k)` uses `a[k:k+1]` which shares the entire B-lane
        Metal buffer (even `mx.contiguous(a[0:1])` keeps the full B-lane buffer alive!). `mx.take`
        allocates a true 1-row buffer, preventing +12-22 GiB zombie memory after N=32 bursts.
        """
        out = c.extract(k)
        if hasattr(out, "cache") and isinstance(out.cache, list) and hasattr(c, "cache") and isinstance(c.cache, list):
            idx_arr = mx.array([k], dtype=mx.int32)
            out.cache = [mx.take(a, idx_arr, axis=0) if a is not None else None for a in c.cache]
        return out

    @staticmethod
    def _cache_arrays(cache):
        arrs = []
        for c in cache:
            if hasattr(c, "cache") and isinstance(c.cache, list):
                arrs.extend(a for a in c.cache if isinstance(a, mx.array))
            else:
                for attr in ("keys", "values"):
                    v = getattr(c, attr, None)
                    if isinstance(v, mx.array):
                        arrs.append(v)
                    elif isinstance(v, (tuple, list)):
                        arrs.extend(a for a in v if isinstance(a, mx.array))
                for attr in ("_tail_k", "_tail_p", "_pooled_index_keys", "_ix_tail_k", "_ix_tail_p", "_ix_bank",
                             "hot_k", "hot_v", "kv_tail_k", "kv_tail_v", "idx_tail", "_dec_k", "_dec_v"):
                    v = getattr(c, attr, None)
                    if isinstance(v, mx.array):
                        arrs.append(v)
        return arrs

    def release(self, r):
        """Give r its own caches back (no-op when it is not in the batch)."""
        self.release_many([r])

    def release_many(self, reqs):
        """Extract multiple leaving requests cleanly and run at most ONE `filter()` pass.

        When all N lanes finish on the same step (e.g. N=32 batch), `keep` is empty so zero
        intermediate `filter()` copies are allocated and the batch is dropped immediately.
        """
        want_ids = {id(r) for r in reqs}
        leaving = [(i, row) for i, row in enumerate(self.rows) if id(row) in want_ids]
        if not leaving:
            return
        extracted_arrs = []
        for k, r in leaving:
            r.cache = [self._extract_detached(c, k) for c in self.cache]
            extracted_arrs.extend(self._cache_arrays(r.cache))
        leave_idx = {k for k, _ in leaving}
        keep = [i for i in range(len(self.rows)) if i not in leave_idx]
        self.rows = [self.rows[i] for i in keep]
        if not self.rows:
            if extracted_arrs:
                mx.eval(*extracted_arrs)
            self.cache = None
        else:
            for c in self.cache:
                c.filter(keep)
            surviving = self._cache_arrays(self.cache)
            if extracted_arrs or surviving:
                mx.eval(*(extracted_arrs + surviving))


def decode_batch(model):
    return DecodeBatch()


def dflash2_runner(model, fixed_k=None):
    """A batched DFlash2Runner (1-16 lanes), or None when no DFlash2 draft was loaded."""
    if getattr(model, "dflash2", None) is None:
        return None
    from .dflash2 import DFlash2Runner

    return DFlash2Runner(model, model.dflash2, fixed_k=fixed_k)


def dflash2_capture_session(model, tail=None):
    """Context manager capturing the 5 target layers during a prefill chunk."""
    from .dflash2 import CaptureSession

    return CaptureSession(len(model.dflash2.target_layer_ids), tail=tail)


def mtp_drafter(model, depth=1):
    """An MTPDrafter, or None when the checkpoint's MTP head wasn't loaded."""
    if getattr(model, "owner", None) is None or model.lm.get_mtp_module() is None:
        return None
    return MTPDrafter(model, depth)


def make_cache(model, ctx):
    """One cache per layer from the model itself: ArraysCache (conv + recurrent state, plus the n-gram window on
    PLE layers) for linear layers, QSAKVCache (or HKVQwen4LayerCache when NUEMAC_HKV_L4=1) for full-attention layers."""
    cache = model.lm.make_cache()
    hkv_cfg = getattr(model, "hkv_cfg", None)
    if hkv_cfg is not None and hkv_cfg.enabled:
        from hkv_l4 import HKVQwen4LayerCache, make_slot_disk_dir

        text = getattr(model.config, "text_config", model.config)
        slot_dir = make_slot_disk_dir(hkv_cfg, prefix="qwen4")
        out = []
        for li, c in enumerate(cache):
            if _is_kv(c):
                dp = (slot_dir / f"L{li:02d}") if slot_dir is not None else None
                out.append(
                    HKVQwen4LayerCache(
                        n_kv_heads=int(getattr(text, "num_key_value_heads", 2)),
                        head_dim=int(getattr(text, "head_dim", 256)),
                        idx_dim=int(getattr(text, "indexer_head_dim", 128)),
                        compress_ratio=int(getattr(text, "indexer_compress_ratio", 4)),
                        disk_path=dp,
                        hot_window=hkv_cfg.hot_window,
                        refresh_interval=hkv_cfg.refresh_interval,
                        max_fetch_blocks=hkv_cfg.max_fetch_blocks,
                        chunk_blocks=hkv_cfg.chunk_blocks,
                        io_workers=hkv_cfg.io_workers,
                    )
                )
            else:
                out.append(c)
        return out
    if getattr(model, "kv_bits", 16) in (4, 8):
        from . import q8kv

        cache = [q8kv.make() if _is_kv(c) else c for c in cache]
    _reserve(cache, ctx)
    return cache


def _reserve(cache, n):
    if n <= 0:
        return
    for c in cache:
        for name in ("reserve_index_capacity", "reserve_kv"):
            reserve = getattr(c, name, None)
            if reserve is not None:
                reserve(int(n))


def _is_kv(c):
    return hasattr(c, "offset") and hasattr(c, "trim")


def snapshot(cache):
    """KV caches: compact indexer snapshot (<=19 tail tokens + offsets). Linear-attention caches: state refs."""
    return [(c.snapshot_indexer() if hasattr(c, "snapshot_indexer") else c.offset) if _is_kv(c) else list(c.cache)
            for c in cache]


def restore(cache, state):
    for c, s in zip(cache, state):
        if _is_kv(c):
            if hasattr(c, "restore_indexer_snapshot") and isinstance(s, (tuple, dict)):
                c.restore_indexer_snapshot(s)
            elif c.offset > s:
                c.trim(c.offset - s)
        else:
            c.cache = list(s)


def tag_shared_prefix(cache, key_hash, prefix_len):
    """Tag Q8Cache layers with a shared prefix identity so RaggedQ8KV deduplicates them zero-copy across lanes."""
    pid = (key_hash, int(prefix_len)) if (key_hash and prefix_len > 0) else None
    for c in cache:
        if _is_kv(c) and hasattr(c, "_shared_pid"):
            c._shared_pid = pid


def clone_cache(model, src_cache, max_len, *, shared_pid=None):
    """Deep-copy a single-sequence Qwen4 cache (Q8Cache + GDN/PLE ArraysCache) into a fresh cache
    reserved to `max_len`. Preserves compacted rolling-tail indexer & tags shared_pid for batch dedup."""
    from hkv_l4 import HKVQwen4LayerCache

    dst = make_cache(model, max_len)
    eval_list = []
    for li, (s, d) in enumerate(zip(src_cache, dst)):
        if isinstance(s, HKVQwen4LayerCache):
            cloned = s.clone()
            if isinstance(d, HKVQwen4LayerCache):
                d.close()
            dst[li] = cloned
            for attr in ("hot_k", "hot_v", "kv_tail_k", "kv_tail_v", "idx_tail"):
                v = getattr(cloned, attr, None)
                if isinstance(v, mx.array):
                    eval_list.append(v)
        elif _is_kv(s):
            n = int(s.offset)
            if n > 0 and s.keys is not None:
                if isinstance(s.keys, tuple):
                    vbits = getattr(s, "v_bits", 8)
                    d.v_bits = vbits
                    d._ensure(
                        mx.zeros((1, s.keys[0].shape[1], 1, s.keys[0].shape[3] * 32 // 8), dtype=s.keys[1].dtype),
                        mx.zeros((1, s.values[0].shape[1], 1, s.values[0].shape[3] * 32 // vbits), dtype=s.values[1].dtype),
                        n,
                    )
                    for i in range(3):
                        d.keys[i][..., :n, :] = s.keys[i][..., :n, :]
                        d.values[i][..., :n, :] = s.values[i][..., :n, :]
                    d.offset = n
                    eval_list.extend(d.keys)
                    eval_list.extend(d.values)
                else:
                    d.update_and_fetch(mx.contiguous(s.keys[..., :n, :]), mx.contiguous(s.values[..., :n, :]))
                    eval_list.extend([d.keys, d.values])
            # Copy compacted rolling-tail indexer + pooled blocks
            d._index_offset = int(getattr(s, "_index_offset", 0))
            d._tail_start = int(getattr(s, "_tail_start", 0))
            if getattr(s, "_tail_k", None) is not None:
                d._tail_k = mx.contiguous(s._tail_k)
                d._tail_p = mx.contiguous(s._tail_p)
                eval_list.extend([d._tail_k, d._tail_p])
            po = int(getattr(s, "_pooled_index_offset", 0))
            pk = getattr(s, "_pooled_index_keys", None)
            if po > 0 and pk is not None:
                d._pooled_index_keys = mx.contiguous(pk[:, :po, :])
                d._pooled_index_offset = po
                d._pooled_index_ratio = getattr(s, "_pooled_index_ratio", 4)
                d._pooled_index_tag = getattr(s, "_pooled_index_tag", None)
                eval_list.append(d._pooled_index_keys)
            if shared_pid is not None and hasattr(d, "_shared_pid"):
                d._shared_pid = shared_pid
        else:
            d.cache = [mx.contiguous(a) if a is not None else None for a in s.cache]
            if hasattr(s, "offset") and hasattr(d, "offset"):
                d.offset = s.offset
            eval_list.extend([a for a in d.cache if a is not None])
    if eval_list:
        mx.eval(eval_list)
    return dst


def serialize_cache(cache):
    """Flatten a single-sequence Qwen4 cache for NVMe safetensors (compacted indexer + FP16 GDN state on disk)."""
    from hkv_l4 import HKVQwen4LayerCache

    if any(isinstance(c, HKVQwen4LayerCache) for c in cache):
        # HKV L4 already streams K/V directly to NVMe (use RAM prefix cloning; skip redundant safetensors spill)
        raise ValueError("hkv_l4: disk safetensors serialization disabled for NVMe-backed HKV caches")
    tensors = {}
    meta = {"n_layers": str(len(cache))}
    for li, c in enumerate(cache):
        if _is_kv(c):
            n = int(c.offset)
            meta[f"l{li}.kind"] = "q8" if isinstance(c.keys, tuple) else "kv"
            meta[f"l{li}.off"] = str(n)
            meta[f"l{li}.vb"] = str(getattr(c, "v_bits", 8))
            if n > 0 and c.keys is not None:
                if isinstance(c.keys, tuple):
                    for p in range(3):
                        tensors[f"l{li}.k{p}"] = mx.contiguous(c.keys[p][..., :n, :])
                        tensors[f"l{li}.v{p}"] = mx.contiguous(c.values[p][..., :n, :])
                else:
                    tensors[f"l{li}.k"] = mx.contiguous(c.keys[..., :n, :])
                    tensors[f"l{li}.v"] = mx.contiguous(c.values[..., :n, :])
            meta[f"l{li}.ix_off"] = str(int(getattr(c, "_index_offset", 0)))
            meta[f"l{li}.ts"] = str(int(getattr(c, "_tail_start", 0)))
            if getattr(c, "_tail_k", None) is not None and c._tail_k.shape[1] > 0:
                tensors[f"l{li}.tk"] = mx.contiguous(c._tail_k)
                tensors[f"l{li}.tp"] = mx.contiguous(c._tail_p)
            po = int(getattr(c, "_pooled_index_offset", 0))
            pk = getattr(c, "_pooled_index_keys", None)
            if po > 0 and pk is not None:
                meta[f"l{li}.po"] = str(po)
                meta[f"l{li}.pr"] = str(getattr(c, "_pooled_index_ratio", 4))
                tensors[f"l{li}.pk"] = mx.contiguous(pk[:, :po, :])
        else:
            meta[f"l{li}.kind"] = "arr"
            meta[f"l{li}.n_arr"] = str(len(c.cache))
            if hasattr(c, "offset"):
                meta[f"l{li}.off"] = str(int(c.offset))
            for ai, a in enumerate(c.cache):
                if a is not None:
                    # Compress 4D float32 GDN recurrent state (60 MB -> 30 MB) on NVMe disk; restored to float32 on load
                    if ai == 1 and a.ndim == 4 and a.dtype == mx.float32:
                        tensors[f"l{li}.a{ai}"] = mx.contiguous(a.astype(mx.float16))
                        meta[f"l{li}.a{ai}.f32"] = "1"
                    else:
                        tensors[f"l{li}.a{ai}"] = mx.contiguous(a)
    if tensors:
        mx.eval(list(tensors.values()))
    return tensors, meta


def deserialize_cache(model, tensors, meta, max_len):
    """Reconstruct a single-sequence Qwen4 cache from NVMe safetensors tensors + metadata."""
    hkv_cfg = getattr(model, "hkv_cfg", None)
    if hkv_cfg is not None and hkv_cfg.enabled:
        raise ValueError("hkv_l4: ignoring non-HKV safetensors prefix cache entry")
    dst = make_cache(model, max_len)
    if int(meta.get("n_layers", -1)) != len(dst):
        raise ValueError("prefix cache layer count mismatch")
    eval_list = []
    for li, d in enumerate(dst):
        kind = meta.get(f"l{li}.kind")
        if kind in ("q8", "kv"):
            n = int(meta.get(f"l{li}.off", 0))
            if n > 0:
                if kind == "q8":
                    vbits = int(meta.get(f"l{li}.vb", getattr(d, "v_bits", 8)))
                    d.v_bits = vbits
                    k0, k1, k2 = tensors[f"l{li}.k0"], tensors[f"l{li}.k1"], tensors[f"l{li}.k2"]
                    v0, v1, v2 = tensors[f"l{li}.v0"], tensors[f"l{li}.v1"], tensors[f"l{li}.v2"]
                    d._ensure(
                        mx.zeros((1, k0.shape[1], 1, k0.shape[3] * 32 // 8), dtype=k1.dtype),
                        mx.zeros((1, v0.shape[1], 1, v0.shape[3] * 32 // vbits), dtype=v1.dtype),
                        n,
                    )
                    for p, (ka, va) in enumerate(((k0, v0), (k1, v1), (k2, v2))):
                        d.keys[p][..., :n, :] = ka
                        d.values[p][..., :n, :] = va
                    d.offset = n
                    eval_list.extend(d.keys)
                    eval_list.extend(d.values)
                else:
                    d.update_and_fetch(tensors[f"l{li}.k"], tensors[f"l{li}.v"])
                    eval_list.extend([d.keys, d.values])
            d._index_offset = int(meta.get(f"l{li}.ix_off", 0))
            d._tail_start = int(meta.get(f"l{li}.ts", 0))
            if f"l{li}.tk" in tensors:
                d._tail_k = mx.contiguous(tensors[f"l{li}.tk"])
                d._tail_p = mx.contiguous(tensors[f"l{li}.tp"])
                eval_list.extend([d._tail_k, d._tail_p])
            po = int(meta.get(f"l{li}.po", 0))
            if po > 0 and f"l{li}.pk" in tensors:
                d._pooled_index_keys = mx.contiguous(tensors[f"l{li}.pk"])
                d._pooled_index_offset = po
                d._pooled_index_ratio = int(meta.get(f"l{li}.pr", 4))
                eval_list.append(d._pooled_index_keys)
        elif kind == "arr":
            n_arr = int(meta.get(f"l{li}.n_arr", len(d.cache)))
            arrs = []
            for ai in range(n_arr):
                t = tensors.get(f"l{li}.a{ai}")
                if t is not None and meta.get(f"l{li}.a{ai}.f32") == "1":
                    t = t.astype(mx.float32)
                arrs.append(t)
            d.cache = arrs
            if hasattr(d, "offset") and f"l{li}.off" in meta:
                d.offset = int(meta[f"l{li}.off"])
            eval_list.extend([a for a in d.cache if a is not None])
    if eval_list:
        mx.eval(eval_list)
    return dst


def fit_cache(cache, max_len):
    """QSA caches grow on append (their indexer is reserved to the new length); linear-attention state is
    fixed-size."""
    _reserve(cache, max_len)


def _per_token(model):
    """(K/V bytes, indexer bytes) per token over all full-attention layers.
    With compacted rolling-tail indexer (kv_bits in 4, 8), only the pooled-block bank (0.64 KB/tok)
    grows with context length; raw keys stay bounded to <= 19 tail tokens."""
    text = getattr(model.config, "text_config", model.config)
    n_layers = text.num_hidden_layers
    interval = text.full_attention_interval
    n_full = sum(1 for i in range(n_layers) if i % interval == interval - 1)
    k_elems = text.num_key_value_heads * text.head_dim
    ratio = max(1, getattr(text, "indexer_compress_ratio", 4))
    ix_raw = getattr(text, "indexer_kv_heads", 1) * text.indexer_head_dim * 2
    ix_pooled = ix_raw / ratio
    kv_bits = getattr(model, "kv_bits", 16)
    if kv_bits == 4:
        # K8V4 (8-bit K + 4-bit V, group 64) + compacted pooled indexer: ~8.96 KB/tok!
        k_bytes = k_elems * (1.0 + 4.0 / 64.0)
        v_bytes = k_elems * (0.5 + 4.0 / 64.0)
        return n_full * (k_bytes + v_bytes), n_full * ix_pooled
    if kv_bits == 8:
        # K8V8 (8-bit K + 8-bit V, group 64) + compacted pooled indexer: ~11.52 KB/tok!
        kv_bytes = 2 * k_elems * (1.0 + 4.0 / 64.0)
        return n_full * kv_bytes, n_full * ix_pooled
    # oMLX's bf16 cache keeps full raw indexer + positions + slack: ~31.3 KB/tok
    ix_full = ix_raw + 12 + ix_pooled
    return n_full * (2 * k_elems) * 2 * BF16_SLACK, n_full * ix_full * BF16_SLACK


def pad_bytes(model):
    """Bytes a decode batch spends per padding token: only pooled indexer blocks (0.64 KB/tok) on compact QSA."""
    kv, ix = _per_token(model)
    return ix if getattr(model, "kv_bits", 16) in (4, 8) else kv + ix


def cache_bytes(model, max_len):
    """Estimated bytes for one sequence's caches at `max_len` keys: K/V and indexer state on the full-attention
    layers, plus the fixed linear-attention state."""
    text = getattr(model.config, "text_config", model.config)
    n_layers = text.num_hidden_layers
    interval = text.full_attention_interval
    n_full = sum(1 for i in range(n_layers) if i % interval == interval - 1)
    kv, ix = _per_token(model)
    try:
        state = (n_layers - n_full) * text.linear_num_value_heads * text.linear_key_head_dim * text.linear_value_head_dim * 4
    except AttributeError:
        state = 64 * 2**20
    hkv_cfg = getattr(model, "hkv_cfg", None)
    if hkv_cfg is not None and hkv_cfg.enabled:
        k_elems = text.num_key_value_heads * text.head_dim
        # O(1) GPU working set: hot_window + 2048 cached decode tokens (bf16 K+V) per full-attn layer
        hkv_gpu = n_full * (hkv_cfg.hot_window + 2048) * 2 * k_elems * 2
        return int(hkv_gpu) + state
    return int((kv + ix) * max_len) + state


def stop_ids(tok):
    ids = set()
    for v in (getattr(tok, "eos_token_id", None), getattr(tok, "eos_token_ids", None)):
        if isinstance(v, int):
            ids.add(v)
        elif v:
            ids.update(int(x) for x in v)
    return {i for i in ids if i >= 0}


class OutputParser:
    """Per-request parser: streams text, holds back Qwen's <tool_call>...</tool_call> blocks and parses them at
    the end with mlx-vlm's qwen3_coder parser (the one oMLX uses for this model)."""

    START, END = "<tool_call>", "</tool_call>"

    def __init__(self, tok, opens_think=False):
        from mlx_lm.tokenizer_utils import NaiveStreamingDetokenizer
        from omlx.adapter.output_parser import OutputParserFinalizeResult, OutputParserTokenResult

        self._Token, self._Final = OutputParserTokenResult, OutputParserFinalizeResult
        self.detok = NaiveStreamingDetokenizer(tok.tokenizer)
        self.buf = ""            # text not yet routed (may hold the start of a marker)
        self.call = None         # text inside an open tool call
        self.tools = None        # the request's tools (server sets it): argument types come from their schemas
        self.calls = []
        self.lead = "<think>" if opens_think else ""   # the prompt opened it: the server's think router needs it

    def _route(self, text, final=False):
        self.buf += text
        out = ""
        while self.buf:
            marker = self.END if self.call is not None else self.START
            i = self.buf.find(marker)
            if i >= 0:
                piece, self.buf = self.buf[:i], self.buf[i + len(marker):]
                if self.call is not None:
                    self.calls.append(self.call + piece)
                    self.call = None
                else:
                    out += piece
                    self.call = ""
                continue
            keep = 0
            if not final:
                for k in range(min(len(marker) - 1, len(self.buf)), 0, -1):
                    if marker.startswith(self.buf[-k:]):
                        keep = k
                        break
            piece, self.buf = self.buf[: len(self.buf) - keep], self.buf[len(self.buf) - keep:]
            if self.call is not None:
                self.call += piece
            else:
                out += piece
            break
        return out

    def process_token(self, token_id):
        self.detok.add_token(token_id)
        seg = self.detok.last_segment
        vis = self._route(seg)
        if self.lead and vis:
            vis, self.lead = self.lead + vis, ""
        return self._Token(stream_text=seg, visible_text=vis)

    def finalize(self):
        from mlx_vlm.tools.parsers import qwen3_coder

        self.detok.finalize()
        visible = self._route(self.detok.last_segment, final=True)
        if self.lead and visible:
            visible, self.lead = self.lead + visible, ""
        if self.call is not None:            # unterminated: parse what arrived
            self.calls.append(self.call)
            self.call = None
        tool_calls, failed = [], False
        for raw in self.calls:
            try:
                c = self._parse_call(qwen3_coder, raw.strip())
                args = c.get("arguments", {})
                tool_calls.append({"name": c["name"],
                                   "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)})
            except (ValueError, KeyError) as e:
                log.warning("qwen4: unparsed tool call (%s): %.200s", e, raw)
                visible += self.START + raw + self.END
                failed = True
        return self._Final(visible_text=visible, tool_calls=tool_calls, tool_call_failed=failed)


    def _parse_call(self, qwen3_coder, raw):
        """Qwen writes every parameter as text; with the request's tools the parser converts each to its schema type
        (integer, array, object...). A value that doesn't convert keeps the untyped parse rather than losing the call."""
        if not self.tools:
            return qwen3_coder.parse_tool_call(raw)
        try:
            return qwen3_coder.parse_tool_call(raw, self.tools)
        except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError) as e:
            log.warning("qwen4: typed tool-call parse failed (%s), keeping text values", e)
            return qwen3_coder.parse_tool_call(raw)


def output_parser(tok, model_path):
    return OutputParser(tok, opens_think=getattr(tok.local, "opens_think", False))


# -- lazy on-demand vision (`--vision lazy`: 0.00 GiB GPU RAM during text-only serving) ---------------------------
def vision_ready(model):
    if _VISION["mode"] == "off":
        return False
    cfg = getattr(model, "config", None) or _VISION["config"]
    if getattr(cfg, "vision_config", None) is None:
        return False
    if _VISION["path"] and Path(_VISION["path"]).exists():
        return True
    return getattr(model, "vision_tower", None) is not None


def image_token_id(model):
    cfg = getattr(model, "config", None) or _VISION["config"]
    return int(getattr(cfg, "image_token_id", 248056) or 248056)


def _vision_tower(model):
    vt = getattr(model, "vision_tower", None)
    if vt is not None:
        return vt
    from mlx_vlm.models.qwen4_exp.qwen4_exp import VisionModel

    cfg = getattr(model, "config", None) or _VISION["config"]
    vc = cfg.vision_config
    vt = VisionModel(vc)
    w = mx.load(_VISION["path"])
    renamed = {}
    for k, v in w.items():
        nk = k.replace("model.visual.", "").replace("vision_tower.", "")
        if nk == "patch_embed.proj.weight":
            if v.ndim == 2:
                v = v.reshape(-1, vc.in_channels, vc.temporal_patch_size, vc.patch_size, vc.patch_size)
            if v.ndim == 5 and v.shape[1] == 3:
                v = v.transpose(0, 2, 3, 4, 1)
        renamed[nk] = v
    vt.load_weights(list(renamed.items()), strict=True)
    mx.eval(vt.parameters())
    model.vision_tower = vt
    return vt


def release_vision(model):
    if _VISION["mode"] == "lazy" and getattr(model, "vision_tower", None) is not None:
        model.vision_tower = None
        mx.clear_cache()


def prepare_image(data, max_tokens):
    """Image bytes -> (pixel_values [P, C], merged_grid (1, H_m, W_m)) on CPU thread."""
    import io
    import math
    from PIL import Image, ImageOps

    im = Image.open(io.BytesIO(data))
    im = ImageOps.exif_transpose(im).convert("RGB")
    proc = _VISION["processor"]
    img_proc = getattr(proc, "image_processor", None)
    cfg = _VISION["config"]
    vc = cfg.vision_config
    merge = int(getattr(vc, "spatial_merge_size", 2) or 2)
    patch = int(getattr(vc, "patch_size", 16) or 16)
    cell = patch * merge
    if max_tokens:
        w, h = im.size
        toks = max(1, math.ceil(w / cell)) * max(1, math.ceil(h / cell))
        if toks > max_tokens:
            s = math.sqrt(max_tokens / toks)
            im = im.resize((max(cell, int(w * s)), max(cell, int(h * s))), Image.LANCZOS)
    out = img_proc(images=im, return_tensors="np")
    pv = out["pixel_values"]
    thw = [int(x) for x in out["image_grid_thw"][0].tolist()]
    return pv, (thw[0], thw[1] // merge, thw[2] // merge)


def encode_image(model, pixels, grid):
    """Encode image patches into `[count, hidden]` language-space embeddings (EngineThread)."""
    cfg = getattr(model, "config", None) or _VISION["config"]
    merge = int(getattr(cfg.vision_config, "spatial_merge_size", 2) or 2)
    vt = _vision_tower(model)
    dtype = vt.patch_embed.proj.weight.dtype
    grid_thw = mx.array([[grid[0], grid[1] * merge, grid[2] * merge]], dtype=mx.int64)
    res = vt(mx.array(pixels).astype(dtype), grid_thw)
    feats = res[0] if isinstance(res, tuple) else res
    return feats


def embed_tokens(model, ids):
    return model.lm.model.embed_tokens(ids)
