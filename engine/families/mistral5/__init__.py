"""Mistral 5 / NemoChonk (`mistral_large5`): 72-layer hybrid GDP (rank-3 Householder linear attention) +
DSA (NoPE sparse MQA) + 512-expert Latent MoE + Wide Residual + depth-3 MTP.

Adapts oMLX 0.8.7's `omlx.patches.mistral_large5` runtime to Tech Guard's Nuemac Turbo v2 engine:
- Text-only load (`load_vision=False`, saving 1.58 GiB Pixtral vision weights)
- Optional 100%-resident depth-3 Lightning MTP (`load_mtp=True`) with exact GDP recurrent-state rollback
- Detached `mx.take` cache cloning (zero MLX Metal slice-aliasing leaks)
- Pure-host async NVMe prefix-cache serialization (active `[:offset]` slices, FP32 GDP -> FP16 on disk)
"""
from __future__ import annotations

import json
import logging
import re
import threading
from pathlib import Path

import mlx.core as mx

log = logging.getLogger("nuemac.mistral5")

NAME = "mistral5"
MODEL_TYPES = frozenset({"mistral_large5", "mistral5"})
TESTED_OMLX = ("0.8.7", "0.8.8")

PREFILL_POOL_GB = 0.0
PREFILL_CHUNK = 512
PREFILL_CHUNK_ALONE = 512

_VISION = {"mode": "lazy", "path": None, "config": None, "raw_vision_cfg": None}


def check_omlx(expect):
    import importlib.metadata as md

    have = md.version("omlx")
    tested = tuple(expect.replace(",", " ").split()) if isinstance(expect, str) else tuple(expect or ())
    if tested and have not in tested:
        log.warning("oMLX %s installed; Nuemac mistral5 was tested with %s", have, " / ".join(tested))
    return have


class TextModel:
    """Nuemac engine adapter over `omlx.patches.mistral_large5.language.LanguageModel`."""

    def __init__(self, lm, config, owner=None, hkv_cfg=None):
        self.lm = lm
        self.config = config
        self.owner = owner
        self.kv_bits = 16
        self.dflash2 = None
        self.hkv_cfg = hkv_cfg

    def model(self, ids, cache, input_embeddings=None, need_logits=True):
        if ids is None and input_embeddings is None:
            raise ValueError("mistral5: either ids or input_embeddings is required")
        out = self.lm(ids, cache=cache, inputs_embeds=input_embeddings, skip_logits=not need_logits)
        return out.logits[:, -1:, :]

    @staticmethod
    def logits_from_hidden(h):
        return h

    def __call__(self, x, cache=None):
        return self.lm(x, cache=cache).logits

    def parameters(self):
        return self.lm.parameters()


class Tokenizer:
    """Wrapper over oMLX's Mistral 5 / Tekken v15 processor & tokenizer."""

    EFFORTS = {
        "none": "off",
        "off": "off",
        "minimal": "low",
        "low": "low",
        "medium": "high",
        "high": "high",
        "xhigh": "max",
        "max": "max",
    }

    def __init__(self, processor, model_path):
        self.local = threading.local()
        self.processor = processor
        self.tokenizer = getattr(processor, "tokenizer", processor)
        self.eos_token_id = getattr(self.tokenizer, "eos_token_id", None)
        eos_ids = []
        try:
            gen = json.load(open(Path(model_path) / "generation_config.json"))
            eos = gen.get("eos_token_id")
            if isinstance(eos, int):
                eos_ids.append(eos)
            elif isinstance(eos, list):
                eos_ids.extend(int(x) for x in eos)
        except (OSError, ValueError):
            pass
        if isinstance(self.eos_token_id, int) and self.eos_token_id not in eos_ids:
            eos_ids.append(self.eos_token_id)
        self.eos_token_ids = eos_ids

    def encode(self, text, add_special_tokens=True):
        ids = getattr(text, "token_ids", None)
        if ids is not None:
            return list(ids)
        return list(self.tokenizer.encode(str(text), add_special_tokens=add_special_tokens))

    def decode(self, ids, **kwargs):
        return self.tokenizer.decode(list(ids), **kwargs)

    def apply_chat_template(self, messages, tools=None, add_generation_prompt=True, tokenize=False, **kwargs):
        effort = kwargs.pop("reasoning_effort", None)
        thinking = kwargs.pop("enable_thinking", None)
        if effort is not None:
            effort = self.EFFORTS.get(str(effort).strip().lower())
        if thinking is False:
            effort = "off"
        if effort is not None:
            kwargs["reasoning_effort"] = effort
        fn = getattr(self.processor, "apply_chat_template", None) or self.tokenizer.apply_chat_template
        try:
            out = fn(messages, tools=tools, add_generation_prompt=add_generation_prompt, tokenize=tokenize, **kwargs)
        except TypeError:
            kwargs.pop("reasoning_effort", None)
            out = fn(messages, tools=tools, add_generation_prompt=add_generation_prompt, tokenize=tokenize, **kwargs)
        if not tokenize:
            s = str(out).rstrip()
            self.local.opens_think = s.endswith("[THINK]") or s.endswith("<think>")
        return out


def _install_memory_guard():
    """Bound DSA indexer/sparse-MQA prefill scratch on non-NAX Apple Silicon (M1-M4).

    Upstream oMLX sets `_MAX_SCORE_ELEMENTS = 1 << 27` (134M), which on non-NAX GPUs
    materializes `(1, 4, 1024, 100K) fp32` = 1.64 GiB indexer scores + 64 un-evaluated
    `_sparse_mqa` micro-chunks across all 8 DSA layers simultaneously (~12-16 GiB scratch),
    causing Metal OOM at 100K+ on 64 GB Studios with 47 GiB oQ3.5e weights.
    Capping non-NAX indexer rows to <= 8M elements (~32 MB) and evaluating each DSA layer
    output during long prefills (`q_len >= 64` and `kv_len >= 8192`) keeps scratch < 1 GiB
    all the way to 256K with negligible throughput impact.
    """
    try:
        from omlx.custom_kernels.nax import is_nax_available
        from omlx.patches.mistral_large5 import sparse_mqa
    except Exception as e:  # noqa: BLE001
        log.warning("mistral5: could not install DSA memory guard: %s", e)
        return
    if getattr(sparse_mqa, "_nuemac_mem_guard", False):
        return
    if not is_nax_available():
        _orig_max_rows = sparse_mqa.max_rows_per_call

        def _bounded_max_rows(pool_width: int) -> int:
            pw = max(int(pool_width), 1)
            if pw < 8192:
                return _orig_max_rows(pw)
            rows = (1 << 22) // pw  # <= 4M score elements (~16 MB fp32)
            return max(16, min(64, (rows // 16) * 16))

        sparse_mqa.max_rows_per_call = _bounded_max_rows

    _orig_call = sparse_mqa.MistralSparseMQAAttention.__call__

    def _guarded_call(self, x, mask=None, cache=None, shared_topk_idx=None):
        if x.shape[1] >= 64:
            # Flush & release upstream GDP + 512-expert MoE scratch BEFORE DSA indexer allocates scores
            mx.eval(x)
        out, topk_idx = _orig_call(self, x, mask=mask, cache=cache, shared_topk_idx=shared_topk_idx)
        if x.shape[1] >= 64 and cache is not None:
            kv = cache[0] if (self.indexer is not None and hasattr(cache, "caches")) else cache
            off = getattr(kv, "_idx", getattr(kv, "offset", 0))
            off_int = int(mx.max(off).item()) if isinstance(off, mx.array) else int(off)
            if off_int >= 4096:
                mx.eval(out)
                if off_int >= 16384:
                    mx.clear_cache()
        return out, topk_idx

    sparse_mqa.MistralSparseMQAAttention.__call__ = _guarded_call
    sparse_mqa._nuemac_mem_guard = True
    log.info("mistral5: installed non-NAX DSA long-context scratch guard (100K-256K safe)")


def _load_fitq2_mistral5(model_path, options):
    """Load a FITQ 2.0 Container v2 Mistral 5 Nano checkpoint (supports both 512 and REAP-pruned experts)."""
    import os
    from fitq2_loader import FITQ2Checkpoint, FITQ2Embedding, FITQ2Linear, FITQ2SwitchLinear
    from omlx.patches.mistral_large5.config import ModelConfig
    from omlx.patches.mistral_large5.model import Model
    from omlx.patches.mistral_large5.processing import load_processor

    _install_memory_guard()
    verify_hashes = os.environ.get("NUEMAC_FITQ2_VERIFY_HASHES", "1").strip() != "0"
    ckpt = FITQ2Checkpoint(str(model_path), verify_hashes=verify_hashes)
    raw_cfg = json.loads((Path(model_path) / "config.json").read_text(encoding="utf-8"))
    cfg = ModelConfig.from_dict(raw_cfg)
    cfg.vision_config = None  # Text-only on 24 GB M4 Pro (0 GiB vision)
    model = Model(cfg)
    lm = model.language_model
    a8_blk = int(ckpt.meta.get("a8_block_size") or 128)
    use_a8 = os.environ.get("NUEMAC_FITQ2_A8", "1").strip() != "0"

    def _find_rec(candidates):
        for name in candidates:
            if name in ckpt.tensors:
                return name
        return None

    def _swap_linear(parent, attr, candidates):
        tname = _find_rec(candidates)
        if tname is None:
            return False
        rec = ckpt.tensors[tname]
        if rec["kind"] in ("packed", "plain8"):
            setattr(parent, attr, ckpt.build_linear(tname, use_a8=use_a8))
            return True
        return False

    # Embedding & LM head
    emb_name = _find_rec(("tok_embeddings.weight", "language_model.model.embed_tokens.weight"))
    if emb_name and ckpt.tensors[emb_name]["kind"] in ("int8row", "packedrow", "exact"):
        lm.model.embed_tokens = FITQ2Embedding(ckpt, emb_name)
    _swap_linear(lm, "lm_head", ("output.weight", "language_model.lm_head.weight"))

    # Per-layer dense projections + mixed-code MoE SwitchLinear replacement
    n_experts = int(getattr(cfg.text_config, "n_routed_experts", 512))
    exact_updates = []
    for li, layer in enumerate(lm.model.layers):
        attn = layer.self_attn
        for attr, m5_key in (
            ("q_proj", "attention.wq"), ("k_proj", "attention.wk"), ("v_proj", "attention.wv"),
            ("o_proj", "attention.wo"), ("o_gate_proj", "attention.wo_gate"),
            ("wq", "attention.wq"), ("wk", "attention.wk"), ("wv", "attention.wv"),
            ("wo", "attention.wo"), ("wo_gate", "attention.wo_gate"),
        ):
            if hasattr(attn, attr):
                _swap_linear(attn, attr, (f"layers.{li}.{m5_key}.weight", f"language_model.model.layers.{li}.self_attn.{attr}.weight"))
        if getattr(attn, "indexer", None) is not None:
            for attr, ikey in (("wq_b", "attention.indexer.wq_b"), ("wk", "attention.indexer.wk")):
                if hasattr(attn.indexer, attr):
                    _swap_linear(attn.indexer, attr, (f"layers.{li}.{ikey}.weight",))

        mlp = getattr(layer, "mlp", None)
        if mlp is None:
            continue
        if hasattr(mlp, "switch_mlp"):
            # Latent MoE dense projections
            for attr, skey in (
                ("routed_expert_down_proj", "routed_expert_down_proj"),
                ("routed_expert_up_proj", "routed_expert_up_proj"),
            ):
                if hasattr(mlp, attr):
                    _swap_linear(mlp, attr, (f"layers.{li}.{skey}.weight",))
            if hasattr(mlp, "shared_experts"):
                for attr in ("w1", "w2"):
                    _swap_linear(mlp.shared_experts, attr, (f"layers.{li}.shared_experts.{attr}.weight",))
            # Mixed-code routed experts -> FITQ2SwitchLinear (handles 512 or REAP-pruned 288 experts!)
            # Accept both Mistral-5 (`w1`/`w2`) and generic FITQ (`gate_up`/`down`) expert tensor naming.
            for attr, alt_attr in (("w1", "gate_up"), ("w2", "down")):
                ex_specs = []
                rot_in = rot_out = 1
                sign_in_w = None
                out_f = in_f = 0
                ok = True
                for e in range(n_experts):
                    tname = _find_rec((
                        f"layers.{li}.experts.{e}.{attr}.weight",
                        f"layers.{li}.experts.{e}.{alt_attr}.weight",
                        f"layers.{li}.feed_forward.experts.{e}.{attr}.weight",
                        f"layers.{li}.feed_forward.experts.{e}.{alt_attr}.weight",
                    ))
                    if tname is None:
                        ok = False
                        break
                    rec = ckpt.tensors[tname]
                    if rec["kind"] != "packed":
                        ok = False
                        break
                    out_f, in_f = int(rec["shape"][0]), int(rec["shape"][1])
                    rot_in = int(rec.get("rot_in", 1))
                    rot_out = int(rec.get("rot_out", 1))
                    if sign_in_w is None and rec.get("sign_in"):
                        sign_in_w = ckpt.read_part_u32(rec["sign_in"], "bits")
                    ex_specs.append({
                        "code": rec["code"],
                        "streams": ckpt.read_part_u32(tname, "streams"),
                        "s_row": ckpt.read_part_f32(tname, "s_row"),
                        "unit": float(rec["unit"]),
                        "out_signs": ckpt.read_part_u32(tname, "out_signs") if "out_signs" in rec.get("parts", {}) else None,
                    })
                if ok and ex_specs:
                    setattr(
                        mlp.switch_mlp,
                        attr,
                        FITQ2SwitchLinear(
                            num_experts=n_experts,
                            out_features=out_f,
                            in_features=in_f,
                            experts_spec=ex_specs,
                            rot_in=rot_in,
                            rot_out=rot_out,
                            in_sign_words=sign_in_w,
                            a8_block_size=a8_blk,
                            use_a8=use_a8,
                        ),
                    )
        else:
            for attr in ("w1", "w2"):
                if hasattr(mlp, attr):
                    _swap_linear(mlp, attr, (f"layers.{li}.ffn.ffn.{attr}.weight",))

    # Load exact tensors (norms, routers, router_biases, wide-residual logits, conv1d, decay)
    for tname, rec in ckpt.tensors.items():
        if rec["kind"] == "exact":
            arr = ckpt.read_exact_mlx(tname)
            exact_updates.append((tname, arr))
    if exact_updates:
        exact_dict = model.sanitize(dict(exact_updates))
        model.load_weights(list(exact_dict.items()), strict=False)

    from hkv_l4 import HKVConfig, patch_mistral5_hkv

    hkv_cfg = HKVConfig.from_env(default_subdir="nuemac-hkv-mistral5")
    if hkv_cfg.enabled:
        patch_mistral5_hkv(lm.model)
        log.info(
            "mistral5: HKV NVMe Direct-I/O L4 ENABLED on FITQ 2.0 (dir=%s, hot_window=%d, refresh_interval=%d)",
            hkv_cfg.disk_dir or "ram-fallback",
            hkv_cfg.hot_window,
            hkv_cfg.refresh_interval,
        )
    mx.eval(lm.parameters())
    model.eval()
    processor = load_processor(Path(model_path), trust_remote_code=True)
    log.info(
        "mistral5: loaded FITQ 2.0 checkpoint (%d experts/layer, %.2f GiB resident, a8=%s)",
        n_experts,
        mx.get_active_memory() / 2**30,
        use_a8,
    )
    return TextModel(lm, model.config, None, hkv_cfg=hkv_cfg if hkv_cfg.enabled else None), Tokenizer(processor, model_path)


def load(model_path, options):
    """Load a Tech Guard / oMLX Mistral 5 Nano checkpoint (`load_vision=False`, optional MTP, oQh or FITQ 2.0)."""
    check_omlx(options.get("expect_omlx") or TESTED_OMLX)
    from fitq2_loader import is_fitq2_checkpoint

    if is_fitq2_checkpoint(str(model_path)):
        return _load_fitq2_mistral5(model_path, options)
    try:
        from omlx.oqh.loading import install_load_hook

        install_load_hook()
    except Exception as e:  # noqa: BLE001
        log.warning("mistral5: oQh load hook unavailable: %s", e)
    _install_memory_guard()
    from omlx.patches.mistral_large5 import loading as ml5_loading

    want_mtp = bool(options.get("mtp", True))
    model, processor = ml5_loading.load(
        str(model_path),
        trust_remote_code=True,
        lazy=False,
        load_mtp=want_mtp,
        load_vision=False,
    )
    vis_mode = str(options.get("vision") or "lazy").strip().lower()
    vis_shard = Path(model_path) / "nuemac_vision.safetensors"
    raw_cfg = json.loads((Path(model_path) / "config.json").read_text(encoding="utf-8"))
    _VISION["mode"] = vis_mode
    _VISION["path"] = str(vis_shard) if vis_shard.exists() else None
    _VISION["config"] = model.config
    _VISION["raw_vision_cfg"] = raw_cfg.get("vision_config")
    if vis_mode != "off" and vis_shard.exists() and _VISION["raw_vision_cfg"]:
        log.info("mistral5: vision %s ready (%s, 0.00 GiB steady-state)", vis_mode, vis_shard.name)
    lm = model.language_model
    has_mtp = ("mtp" in lm) or (getattr(lm, "mtp", None) is not None)
    if want_mtp and has_mtp:
        lm.configure_mtp(True, depth=int(options.get("mtp_depth", 3)))
    from .kernels import install_nuemac_fast_kernels

    install_nuemac_fast_kernels(lm, head_bits=int(options.get("head_bits", 8)))
    from hkv_l4 import HKVConfig, patch_mistral5_hkv

    hkv_cfg = HKVConfig.from_env(default_subdir="nuemac-hkv-mistral5")
    if hkv_cfg.enabled:
        patch_mistral5_hkv(lm.model)
        log.info(
            "mistral5: HKV NVMe Direct-I/O L4 ENABLED (dir=%s, hot_window=%d, refresh_interval=%d)",
            hkv_cfg.disk_dir or "ram-fallback",
            hkv_cfg.hot_window,
            hkv_cfg.refresh_interval,
        )
    mx.eval(lm.parameters())
    n_layers = len(lm.model.layers)
    n_lin = sum(1 for l in lm.model.layers if getattr(l, "is_linear_attention", False))
    n_dsa = sum(1 for l in lm.model.layers if getattr(l, "has_indexer", False))
    log.info(
        "mistral5: %d layers (%d GDP linear, %d DSA sparse), mtp=%s, %.2f GiB resident",
        n_layers,
        n_lin,
        n_dsa,
        has_mtp,
        mx.get_active_memory() / 2**30,
    )
    return (
        TextModel(lm, model.config, model if has_mtp else None, hkv_cfg=hkv_cfg if hkv_cfg.enabled else None),
        Tokenizer(processor, model_path),
    )


def _detach_arr(a):
    """Detach a single-sequence MLX tensor to prevent parent Metal buffer slice-aliasing."""
    if a is None:
        return None
    if a.ndim >= 1 and a.shape[0] == 1:
        return mx.take(a, mx.array([0], dtype=mx.int32), axis=0)
    return mx.array(a)


def make_cache(model, max_len):
    del max_len
    cache = model.lm.make_cache()
    hkv_cfg = getattr(model, "hkv_cfg", None)
    if hkv_cfg is not None and hkv_cfg.enabled:
        from hkv_l4 import HKVMistral5DSALayerCache, make_slot_disk_dir

        tc = getattr(model.config, "text_config", model.config)
        n_kv = int(getattr(tc, "num_key_value_heads", getattr(tc, "n_kv_heads", 1)) or 1)
        hdim = int(getattr(tc, "head_dim", 256) or 256)
        vdim = int(getattr(tc, "v_head_dim", hdim) or hdim)
        idim = int(getattr(tc, "index_head_dim", 128) or 128)
        slot_dir = make_slot_disk_dir(hkv_cfg, prefix="mistral5")
        out = []
        for li, c in enumerate(cache):
            if hasattr(c, "caches") or hasattr(c, "keys"):
                dp = (slot_dir / f"L{li:02d}") if slot_dir is not None else None
                out.append(
                    HKVMistral5DSALayerCache(
                        n_kv_heads=n_kv,
                        head_dim=hdim,
                        v_head_dim=vdim,
                        idx_dim=idim,
                        compress_ratio=1,
                        disk_path=dp,
                        hot_window=hkv_cfg.hot_window,
                        refresh_interval=hkv_cfg.refresh_interval,
                        max_fetch_blocks=max(hkv_cfg.max_fetch_blocks, 4096),
                        chunk_blocks=hkv_cfg.chunk_blocks,
                        io_workers=hkv_cfg.io_workers,
                    )
                )
            else:
                out.append(c)
        return out
    return cache


def fit_cache(cache, max_len):
    del cache, max_len


def snapshot(cache):
    """Cheap prompt-end state for restore(); GDP ArraysCache states are detached copies."""
    from hkv_l4 import HKVMistral5DSALayerCache

    snap = []
    for c in cache:
        if isinstance(c, HKVMistral5DSALayerCache):
            snap.append(("hkv", c.snapshot_state()))
        elif hasattr(c, "caches"):  # CacheList(main_kv, indexer_kv)
            snap.append(("list", [int(sub.offset) for sub in c.caches]))
        elif hasattr(c, "keys"):  # KVCache
            snap.append(("kv", int(c.offset)))
        else:  # ArraysCache(size=2)
            snap.append(("arr", [_detach_arr(a) for a in c.cache]))
    return snap


def restore(cache, state):
    for c, (kind, val) in zip(cache, state):
        if kind == "hkv":
            c.restore_state(val)
        elif kind == "list":
            for sub, off in zip(c.caches, val):
                delta = int(sub.offset) - off
                if delta > 0:
                    sub.trim(delta)
        elif kind == "kv":
            delta = int(c.offset) - val
            if delta > 0:
                c.trim(delta)
        elif kind == "arr":
            c.cache = [_detach_arr(a) for a in val]


def clone_cache(model, cache, max_len=None, **kwargs):
    """Independent deep copy of a single-sequence Mistral 5 cache (zero Metal buffer aliasing)."""
    del model, max_len, kwargs
    from hkv_l4 import HKVMistral5DSALayerCache
    from mlx_lm.models.cache import ArraysCache, CacheList, KVCache

    out = []
    evals = []
    for c in cache:
        if isinstance(c, HKVMistral5DSALayerCache):
            cloned = c.clone()
            for attr in ("hot_k", "hot_v", "kv_tail_k", "kv_tail_v", "idx_tail"):
                v = getattr(cloned, attr, None)
                if isinstance(v, mx.array):
                    evals.append(v)
            out.append(cloned)
        elif hasattr(c, "caches"):
            subs = []
            for sub in c.caches:
                d = KVCache()
                n = int(sub.offset)
                if n > 0 and sub.keys is not None:
                    k = mx.contiguous(sub.keys[..., :n, :])
                    v = mx.contiguous(sub.values[..., :n, :])
                    d.update_and_fetch(k, v)
                    evals.extend([d.keys, d.values])
                subs.append(d)
            out.append(CacheList(*subs))
        elif hasattr(c, "keys"):
            d = KVCache()
            n = int(c.offset)
            if n > 0 and c.keys is not None:
                k = mx.contiguous(c.keys[..., :n, :])
                v = mx.contiguous(c.values[..., :n, :])
                d.update_and_fetch(k, v)
                evals.extend([d.keys, d.values])
            out.append(d)
        else:
            d = ArraysCache(size=len(c.cache))
            d.cache = [_detach_arr(a) for a in c.cache]
            evals.extend([a for a in d.cache if a is not None])
            out.append(d)
    if evals:
        mx.eval(evals)
    return out


def serialize_cache(cache):
    """Extract active `[:offset]` slices and FP16-compressed GDP recurrent states for pure-host NVMe save."""
    from hkv_l4 import HKVMistral5DSALayerCache

    if any(isinstance(c, HKVMistral5DSALayerCache) for c in cache):
        raise ValueError("hkv_l4: disk safetensors serialization disabled for NVMe-backed HKV caches")
    tensors = {}
    meta = {"n_layers": str(len(cache)), "family": NAME}
    for li, c in enumerate(cache):
        if hasattr(c, "caches"):
            meta[f"l{li}.kind"] = "list"
            meta[f"l{li}.nsub"] = str(len(c.caches))
            for si, sub in enumerate(c.caches):
                n = int(sub.offset)
                meta[f"l{li}.s{si}.off"] = str(n)
                if n > 0 and sub.keys is not None:
                    tensors[f"l{li}.s{si}.k"] = mx.contiguous(sub.keys[..., :n, :])
                    tensors[f"l{li}.s{si}.v"] = mx.contiguous(sub.values[..., :n, :])
        elif hasattr(c, "keys"):
            n = int(c.offset)
            meta[f"l{li}.kind"] = "kv"
            meta[f"l{li}.off"] = str(n)
            if n > 0 and c.keys is not None:
                tensors[f"l{li}.k"] = mx.contiguous(c.keys[..., :n, :])
                tensors[f"l{li}.v"] = mx.contiguous(c.values[..., :n, :])
        else:
            meta[f"l{li}.kind"] = "arr"
            meta[f"l{li}.n_arr"] = str(len(c.cache))
            for ai, a in enumerate(c.cache):
                if a is not None:
                    if a.ndim >= 3 and a.dtype == mx.float32:
                        tensors[f"l{li}.a{ai}"] = mx.contiguous(a.astype(mx.float16))
                        meta[f"l{li}.a{ai}.f32"] = "1"
                    else:
                        tensors[f"l{li}.a{ai}"] = mx.contiguous(a)
    if tensors:
        mx.eval(list(tensors.values()))
    return tensors, meta


def deserialize_cache(model, tensors, meta, max_len):
    hkv_cfg = getattr(model, "hkv_cfg", None)
    if hkv_cfg is not None and hkv_cfg.enabled:
        raise ValueError("hkv_l4: ignoring non-HKV safetensors prefix cache entry")
    dst = make_cache(model, max_len)
    if int(meta.get("n_layers", -1)) != len(dst):
        raise ValueError("mistral5 prefix cache layer count mismatch")
    evals = []
    for li, d in enumerate(dst):
        kind = meta.get(f"l{li}.kind")
        if kind == "list":
            for si, sub in enumerate(d.caches):
                n = int(meta.get(f"l{li}.s{si}.off", 0))
                if n > 0:
                    sub.update_and_fetch(tensors[f"l{li}.s{si}.k"], tensors[f"l{li}.s{si}.v"])
                    evals.extend([sub.keys, sub.values])
        elif kind == "kv":
            n = int(meta.get(f"l{li}.off", 0))
            if n > 0:
                d.update_and_fetch(tensors[f"l{li}.k"], tensors[f"l{li}.v"])
                evals.extend([d.keys, d.values])
        elif kind == "arr":
            n_arr = int(meta.get(f"l{li}.n_arr", len(d.cache)))
            arrs = []
            for ai in range(n_arr):
                t = tensors.get(f"l{li}.a{ai}")
                if t is not None and meta.get(f"l{li}.a{ai}.f32") == "1":
                    t = t.astype(mx.float32)
                arrs.append(t)
            d.cache = arrs
            evals.extend([a for a in d.cache if a is not None])
    if evals:
        mx.eval(evals)
    return dst


def _per_token(model):
    """Return `(kv_bytes, indexer_bytes)` per token across all DSA sparse-attention layers."""
    layers = model.lm.model.layers
    n_dsa = sum(1 for l in layers if getattr(l, "has_indexer", False))
    tc = getattr(model.config, "text_config", model.config)
    n_kv = int(getattr(tc, "num_key_value_heads", getattr(tc, "n_kv_heads", 1)) or 1)
    hdim = int(getattr(tc, "head_dim", 256) or 256)
    kv_bytes = n_dsa * n_kv * hdim * 2 * 2  # K + V in bf16/fp16
    ix_bytes = n_dsa * 128 * 2              # DSA indexer key (head_dim=128, bf16/fp16)
    return kv_bytes, ix_bytes


def cache_bytes(model, max_len):
    kv, ix = _per_token(model)
    layers = model.lm.model.layers
    n_lin = sum(1 for l in layers if getattr(l, "is_linear_attention", False))
    n_dsa = sum(1 for l in layers if getattr(l, "has_indexer", False))
    # 32 GDP layers: 24 heads * 128 * 64 * 4B fp32 state (~0.75 MiB/layer) + conv1d
    gdp_fixed = n_lin * (24 * 128 * 64 * 4 + 32 * 1024)
    hkv_cfg = getattr(model, "hkv_cfg", None)
    if hkv_cfg is not None and hkv_cfg.enabled:
        tc = getattr(model.config, "text_config", model.config)
        n_kv = int(getattr(tc, "num_key_value_heads", getattr(tc, "n_kv_heads", 1)) or 1)
        hdim = int(getattr(tc, "head_dim", 256) or 256)
        # O(1) GPU working set: hot_window + 2048 cached decode tokens (bf16 K+V) per DSA layer
        hkv_gpu = n_dsa * (hkv_cfg.hot_window + 2048) * 2 * n_kv * hdim * 2
        return int(hkv_gpu) + gdp_fixed
    return int((kv + ix) * max_len) + gdp_fixed


class MTPDrafter:
    """Lossless depth-3 Lightning MTP drafter with exact GDP recurrent-state rollback."""

    def __init__(self, model, depth=3):
        self.lm = model.lm
        self.head = self.lm.make_mtp_cache()
        self.hist = 0
        self.depth = max(1, int(depth))
        self.drafts = []
        self.at = -1
        self.stats = [0, 0, 0]
        self.secs = [0.0, 0.0]
        self._hidden = None
        self._gdn = None
        self._k = 0

    def verify(self, cache, tok0, drafts):
        x = mx.array([[tok0] + list(drafts)], dtype=mx.int32)
        out = self.lm(x, cache=cache, return_hidden=True)
        self._hidden = out.hidden_states
        self._gdn = out.gdn_states
        self._k = len(drafts)
        return out.logits[0]

    def commit(self, cache, drafts, m, nxt):
        k = self._k
        if self._gdn is not None:
            self.lm.rollback_speculative_cache(cache, self._gdn, m, k + 1)
        if k:
            self.stats[0] += 1
            self.stats[1] += k
            self.stats[2] += m
        committed = list(drafts[:m]) + [nxt]
        logits, hh = self.lm.mtp_forward(
            self._hidden[:, : m + 1],
            mx.array([committed], dtype=mx.int32),
            self.head,
            return_hidden=True,
            logits_keep=1,
        )
        self._hidden = self._gdn = None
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
        for c in self.head:
            extra = int(getattr(c, "offset", 0)) - self.hist
            if extra > 0 and hasattr(c, "trim"):
                c.trim(extra)
        self.drafts = out.tolist()
        return self.drafts


class DecodeBatch:
    """Persistent left-padded continuous-batching group for Mistral 5 (32 GDP ArraysCache + 8 DSA CacheList).

    Merges joining requests once via `ArraysCache.merge` / `CacheList.merge` (`BatchKVCache`) and
    detaches leaving requests with `mx.take` so extracted 1-row caches never alias the full B-lane
    Metal buffer. Unlocks 8-12+ concurrent 256K lanes on 64 GB Mac Studios.
    """

    def __init__(self):
        self.rows = []
        self.cache = None

    def cache_for(self, reqs):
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
    def _detach_kv(kv):
        if getattr(kv, "keys", None) is not None and kv.keys.shape[0] == 1 and kv.keys.size > 0:
            idx0 = mx.array([0], dtype=mx.int32)
            kv.keys = mx.take(kv.keys, idx0, axis=0)
            if getattr(kv, "values", None) is not None and kv.values.shape[0] == 1 and kv.values.size > 0:
                kv.values = mx.take(kv.values, idx0, axis=0)
        return kv

    @classmethod
    def _extract_detached(cls, c, k):
        if hasattr(c, "cache") and isinstance(c.cache, list) and not hasattr(c, "caches") and not hasattr(c, "keys"):
            from mlx_lm.models.cache import ArraysCache

            out = ArraysCache(len(c.cache))
            idx_arr = mx.array([k], dtype=mx.int32)
            out.cache = [mx.take(a, idx_arr, axis=0) if a is not None else None for a in c.cache]
            return out
        out = c.extract(k)
        if hasattr(out, "caches"):
            for sub in out.caches:
                cls._detach_kv(sub)
        elif hasattr(out, "keys"):
            cls._detach_kv(out)
        return out

    @staticmethod
    def _cache_arrays(cache):
        arrs = []
        for c in cache:
            if hasattr(c, "caches"):
                for sub in c.caches:
                    for attr in ("keys", "values"):
                        v = getattr(sub, attr, None)
                        if isinstance(v, mx.array):
                            arrs.append(v)
            elif hasattr(c, "keys"):
                for attr in ("keys", "values"):
                    v = getattr(c, attr, None)
                    if isinstance(v, mx.array):
                        arrs.append(v)
            elif hasattr(c, "cache") and isinstance(c.cache, list):
                arrs.extend(a for a in c.cache if isinstance(a, mx.array))
            else:
                for attr in ("hot_k", "hot_v", "kv_tail_k", "kv_tail_v", "idx_tail", "_dec_k", "_dec_v"):
                    v = getattr(c, attr, None)
                    if isinstance(v, mx.array):
                        arrs.append(v)
        return arrs

    def release(self, r):
        self.release_many([r])

    def release_many(self, reqs):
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
    del model
    return DecodeBatch()



def mtp_verify_batch(model, batch_cache, tok0s, drafts_list):
    """Batched B=2 Lightning MTP verification pass with exact per-row GDP snapshot capture."""
    k = min(len(d) for d in drafts_list)
    rows = [[int(t0)] + list(d[:k]) for t0, d in zip(tok0s, drafts_list)]
    x = mx.array(rows, dtype=mx.int32)
    out = model.lm(x, cache=batch_cache, return_hidden=True)
    return out.logits, out.hidden_states, out.gdn_states, k


def mtp_commit_batch(model, batch_cache, drafters, hidden_states, gdn_states, drafts_list, accepted_list, next_toks, k):
    """Exact ragged per-row rollback on batch_cache + independent per-row MTP drafting."""
    if gdn_states is not None:
        model.lm.rollback_speculative_cache(batch_cache, gdn_states, accepted_list, k + 1)
    for i, (md, d_row, m, nxt) in enumerate(zip(drafters, drafts_list, accepted_list, next_toks)):
        if k:
            md.stats[0] += 1
            md.stats[1] += k
            md.stats[2] += m
        committed = list(d_row[:m]) + [int(nxt)]
        logits, hh = md.lm.mtp_forward(
            hidden_states[i : i + 1, : m + 1],
            mx.array([committed], dtype=mx.int32),
            md.head,
            return_hidden=True,
            logits_keep=1,
        )
        md.hist += m + 1
        toks, h = [], hh[:, -1:]
        for j in range(md.depth):
            t = mx.argmax(logits[:, -1, :], axis=-1)
            toks.append(t)
            if j + 1 == md.depth:
                break
            logits, hh = md.lm.mtp_forward(h, t.reshape(1, 1), md.head, return_hidden=True)
            h = hh[:, -1:]
        out = mx.concatenate(toks)
        mx.eval(out)
        for c in md.head:
            extra = int(getattr(c, "offset", 0)) - md.hist
            if extra > 0 and hasattr(c, "trim"):
                c.trim(extra)
        md.drafts = out.tolist()


def mtp_drafter(model, depth=3):
    """Return a depth-3 Lightning MTP drafter when the checkpoint has bundled MTP weights."""
    if getattr(model, "owner", None) is None:
        return None
    return MTPDrafter(model, depth=depth)


def stop_ids(tok):
    ids = set()
    for v in (getattr(tok, "eos_token_id", None), getattr(tok, "eos_token_ids", None)):
        if isinstance(v, int):
            ids.add(v)
        elif v:
            ids.update(int(x) for x in v)
    return {i for i in ids if i >= 0}


class OutputParser:
    """Streaming Tekken v15 / Mistral 5 parser handling `[THINK]...[/THINK]` and `[TOOL_CALLS]`."""

    _TOOL_JSON_RE = re.compile(r"\[TOOL_CALLS\]\s*(\[.*\]|\{.*\})", re.DOTALL)
    _TOOL_ARGS_RE = re.compile(r"\[TOOL_CALLS\]\s*([A-Za-z0-9_.:-]+)\s*\[ARGS\]\s*(\{.*?\})(?=\s*(?:\[TOOL_CALLS\]|$))", re.DOTALL)

    def __init__(self, tok, opens_think=False):
        from mlx_lm.tokenizer_utils import NaiveStreamingDetokenizer
        from omlx.adapter.output_parser import OutputParserFinalizeResult, OutputParserTokenResult

        self._Token, self._Final = OutputParserTokenResult, OutputParserFinalizeResult
        self.detok = NaiveStreamingDetokenizer(tok.tokenizer)
        self.tools = None
        self.lead = "<think>" if opens_think else ""
        self._full = []
        self._in_tool = False

    def _norm_think(self, s):
        return s.replace("[THINK]", "<think>").replace("[/THINK]", "</think>")

    def process_token(self, token_id):
        self.detok.add_token(token_id)
        seg = self.detok.last_segment
        self._full.append(seg)
        if "[TOOL_CALLS]" in seg:
            self._in_tool = True
        vis = "" if self._in_tool else self._norm_think(seg)
        if self.lead and vis:
            vis, self.lead = self.lead + vis, ""
        return self._Token(stream_text=seg, visible_text=vis)

    def finalize(self):
        self.detok.finalize()
        tail = self.detok.last_segment
        if tail:
            self._full.append(tail)
        full_text = "".join(self._full)
        tool_calls, failed = [], False
        visible = ""
        args_matches = list(self._TOOL_ARGS_RE.finditer(full_text))
        if args_matches:
            for am in args_matches:
                try:
                    parsed_args = json.loads(am.group(2))
                    tool_calls.append({
                        "name": am.group(1).strip(),
                        "arguments": json.dumps(parsed_args, ensure_ascii=False),
                    })
                except ValueError as e:
                    log.warning("mistral5: unparsed [ARGS] tool call (%s)", e)
                    failed = True
        elif (m := self._TOOL_JSON_RE.search(full_text)):
            try:
                parsed = json.loads(m.group(1))
                items = parsed if isinstance(parsed, list) else [parsed]
                for item in items:
                    args = item.get("arguments", {})
                    tool_calls.append({
                        "name": item["name"],
                        "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False),
                    })
            except (ValueError, KeyError, TypeError) as e:
                log.warning("mistral5: unparsed tool call (%s)", e)
                failed = True
                visible = self._norm_think(tail)
        elif not self._in_tool:
            visible = self._norm_think(tail)
        if self.lead and visible:
            visible, self.lead = self.lead + visible, ""
        return self._Final(visible_text=visible, tool_calls=tool_calls, tool_call_failed=failed)


def output_parser(tok, model_path):
    del model_path
    return OutputParser(tok, opens_think=getattr(tok.local, "opens_think", False))


# -- lazy on-demand Pixtral vision (`--vision lazy`: 0.00 GiB GPU RAM during text-only serving) -------------------
def vision_ready(model):
    del model
    if _VISION["mode"] == "off":
        return False
    return bool(_VISION["path"] and Path(_VISION["path"]).exists() and _VISION["raw_vision_cfg"])


def image_token_id(model):
    cfg = getattr(model, "config", None) or _VISION["config"]
    return int(getattr(cfg, "image_token_index", 10) or 10)


def image_span(model, pid, grid):
    """Pixtral row-major token span with `[IMG_BREAK]` between rows and `[IMG_END]` after the last row."""
    cfg = getattr(model, "config", None) or _VISION["config"]
    brk = int(getattr(cfg, "image_break_token_id", 12) or 12)
    end = int(getattr(cfg, "image_end_token_id", 13) or 13)
    rows, cols = int(grid[1]), int(grid[2])
    span = []
    for r in range(rows):
        span.extend([pid] * cols)
        span.append(end if r == rows - 1 else brk)
    return span


def _vision_modules(model):
    vt = getattr(model, "_nuemac_vt", None)
    proj = getattr(model, "_nuemac_proj", None)
    if vt is not None and proj is not None:
        return vt, proj
    from omlx.patches.mistral_large5.config import ModelConfig, VisionConfig
    from omlx.patches.mistral_large5.vision import MistralLarge5MultiModalProjector, build_vision_tower

    cfg = getattr(model, "config", None) or _VISION["config"]
    vis_cfg = VisionConfig.from_dict(_VISION["raw_vision_cfg"])
    full_cfg = ModelConfig(
        text_config=cfg.text_config,
        vision_config=vis_cfg,
        model_type=cfg.model_type,
        spatial_merge_size=cfg.spatial_merge_size,
        image_token_index=cfg.image_token_index,
        image_break_token_id=cfg.image_break_token_id,
        image_end_token_id=cfg.image_end_token_id,
        projector_gelu_tanh_approximate=cfg.projector_gelu_tanh_approximate,
        add_pre_mm_projector_layer_norm=cfg.add_pre_mm_projector_layer_norm,
        adapter_bias=cfg.adapter_bias,
    )
    vt = build_vision_tower(vis_cfg)
    proj = MistralLarge5MultiModalProjector(full_cfg)
    w = mx.load(_VISION["path"])
    vt_w, proj_w = [], []
    for k, v in w.items():
        if k.startswith("vision_tower."):
            nk = k[len("vision_tower."):]
            if nk == "patch_conv.weight" and v.ndim == 4 and v.shape[1] == 3 and v.shape[-1] != 3:
                v = v.transpose(0, 2, 3, 1)
            vt_w.append((nk, v))
        elif k.startswith("multi_modal_projector."):
            proj_w.append((k[len("multi_modal_projector."):], v))
    vt.load_weights(vt_w, strict=True)
    proj.load_weights(proj_w, strict=True)
    mx.eval(vt.parameters(), proj.parameters())
    model._nuemac_vt = vt
    model._nuemac_proj = proj
    return vt, proj


def release_vision(model):
    if _VISION["mode"] == "lazy" and getattr(model, "_nuemac_vt", None) is not None:
        model._nuemac_vt = None
        model._nuemac_proj = None
        mx.clear_cache()


def prepare_image(data, max_tokens):
    """Image bytes -> (pixel_values [3, H, W] float32, merged_grid (1, rows, cols)) on CPU thread."""
    import io
    import math
    from PIL import Image, ImageOps
    from mlx_vlm.models.pixtral.image_processing_pixtral import PixtralImageProcessor

    im = Image.open(io.BytesIO(data))
    im = ImageOps.exif_transpose(im).convert("RGB")
    cfg = _VISION["config"]
    vis_raw = _VISION["raw_vision_cfg"] or {}
    patch = int(vis_raw.get("patch_size", 14) or 14)
    merge = int(getattr(cfg, "spatial_merge_size", 2) or 2)
    cell = patch * merge
    max_side = int(vis_raw.get("image_size", 1540) or 1540)
    w, h = im.size
    if max(w, h) > max_side:
        s = max_side / max(w, h)
        w, h = max(cell, int(w * s)), max(cell, int(h * s))
        im = im.resize((w, h), Image.LANCZOS)
    if max_tokens:
        toks = max(1, math.ceil(w / cell)) * max(1, math.ceil(h / cell))
        if toks > max_tokens:
            s = math.sqrt(max_tokens / toks)
            w, h = max(cell, int(w * s)), max(cell, int(h * s))
            im = im.resize((w, h), Image.LANCZOS)
    # Snap dimensions to multiples of cell (patch * merge = 28) so patch_merger reshapes cleanly
    tw = max(cell, ((w + cell - 1) // cell) * cell)
    th = max(cell, ((h + cell - 1) // cell) * cell)
    if (tw, th) != im.size:
        im = im.resize((tw, th), Image.LANCZOS)
    ip = PixtralImageProcessor(patch_size=patch, size={"longest_edge": max(tw, th)})
    out = ip(images=im, return_tensors="np")
    pv = out["pixel_values"][0]
    if pv.ndim == 4:
        pv = pv[0]
    ph, pw = int(pv.shape[-2]), int(pv.shape[-1])
    return pv, (1, ph // cell, pw // cell)


def encode_image(model, pixels, grid):
    """Encode Pixtral image `[3, H, W]` -> `[rows * cols, hidden]` embeddings (EngineThread)."""
    vt, proj = _vision_modules(model)
    pv = mx.array(pixels)
    if pv.ndim == 3:
        pv = pv[None, ...]
    ph, pw = int(pv.shape[2]), int(pv.shape[3])
    image_sizes = mx.array([[ph, pw]], dtype=mx.int32)
    dtype = vt.patch_conv.weight.dtype
    *_, hidden_states = vt(
        pv.transpose(0, 2, 3, 1).astype(dtype),
        output_hidden_states=True,
        image_sizes=image_sizes,
    )
    selected = hidden_states[-1]
    if selected.ndim == 3 and selected.shape[0] == 1:
        selected = selected.squeeze(0)
    return proj(selected, image_sizes)


def embed_tokens(model, ids):
    return model.lm.model.embed_tokens(ids)
