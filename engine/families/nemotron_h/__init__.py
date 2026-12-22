"""Nemotron-H (`nemotron_h`): Nemotron-Labs-Cascade-3-30B-A3B hybrid Mamba-2 + NoPE Attention + 128-expert ReLU2 MoE.

Architecture (52 layers):
- 23 Mamba-2 SSM layers (`M`, fixed-size recurrent state: 64 heads * 64 head_dim * 128 ssm_state + 3 * 6144 conv1d)
- 6 full NoPE Attention layers (`*`, 32 Q heads / 2 KV heads, head_dim=128 — only 6.0 KiB/tok BF16, 3.19 KiB/tok K8V8,
  2.44 KiB/tok K8V4!)
- 23 routed MoE layers (`E`, 128 experts, top-6, ReLU2 2-matrix SwitchMLP + 1 shared expert)

Nuemac v3 features:
- Skips the 131K-vocab `lm_head` projection on non-final prefill chunks (`need_logits=False`) and slices last token only
- Custom Apple Silicon Metal kernels (`kernels.py`): fused `MambaRMSNormGated`, `L=1` depthwise `conv1d+SiLU+shift`,
  fused `compute_dt + ssm_update`, 1-SIMD-group 128-expert top-6 `MoEGate`, and fused top-6 MoE weighted sum
- Persistent continuous batching (`DecodeBatch`) with `mx.take` detached extraction (zero Metal buffer slice-aliasing)
- Equal-width packed multi-request prefill (`_prefill_packed`)
- Optional K8V8 / K8V4 quantized attention KV cache (`--kv-bits 8|4|16`)
- Pure-host async NVMe prefix-cache persistence & CRC-32 Peer KV Sync (`serialize_cache` / `deserialize_cache`)
- Native `<think>` toggle (`enable_thinking=False` / `reasoning_effort=none|off`) + Qwen3-Coder XML `<tool_call>` parser
"""
from __future__ import annotations

import dataclasses
import json
import logging
import re
import threading
from pathlib import Path

import mlx.core as mx

from .kvcache import (
    BatchQuantAttnKVCache,
    QuantAttnKVCache,
    kv_bytes_per_token,
)

log = logging.getLogger("nuemac.nemotron_h")

NAME = "nemotron_h"
MODEL_TYPES = frozenset({"nemotron_h"})
TESTED_OMLX = ("0.8.6", "0.8.7")
SUPPORTS_PACKED_PREFILL = True
TIGHT_PACKED_PREFILL_CAP = 0  # On 16 GB tight-weights, SRPF sequential 256-chunk prefill avoids 6x48 MiB Mamba-2 merge copies

PREFILL_POOL_GB = 0.0
PREFILL_CHUNK = 256
PREFILL_CHUNK_ALONE = 256
KV_BITS = 4   # K8V4 (8-bit K + 4-bit V, 2.44 KiB/tok, 2.46x smaller than BF16; 64K needle PASS + 6 slots on 16 GB)
HEAD_BITS = 6  # 6-bit lm_head: verified KL=0.00176, 98.45% top-1, -84 MiB RAM, +2.3% decode across B=1/4/6


class TextModel:
    """Nuemac engine adapter over `mlx_lm.models.nemotron_h.Model`."""

    def __init__(self, lm, config, kv_bits: int = 16):
        self.lm = lm
        self.config = config
        self.owner = None
        self.kv_bits = int(kv_bits)
        self.dflash2 = None

    def model(self, ids, cache, input_embeddings=None, need_logits: bool = True):
        if ids is None:
            raise ValueError("nemotron_h: text-only model requires token ids")
        h = self.lm.backbone(ids, cache=cache)
        last_h = h[:, -1:, :]
        if not need_logits:
            return last_h
        return self.lm.lm_head(last_h)

    @staticmethod
    def logits_from_hidden(h):
        return h

    def __call__(self, x, cache=None):
        return self.lm(x, cache=cache)

    def parameters(self):
        return self.lm.parameters()


class Tokenizer:
    """Wrapper over Nemotron-H / Cascade-3 tokenizer with native `enable_thinking` & `reasoning_effort` mapping."""

    OFF_EFFORTS = frozenset({"none", "off", "false", "0"})

    def __init__(self, tokenizer, model_path):
        self.local = threading.local()
        self.raw = tokenizer
        self.tokenizer = getattr(tokenizer, "_tokenizer", tokenizer)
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
        im_end = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0 and im_end not in eos_ids:
            eos_ids.append(im_end)
        self.eos_token_ids = eos_ids

    def encode(self, text, add_special_tokens=True):
        return list(self.tokenizer.encode(str(text), add_special_tokens=add_special_tokens))

    def decode(self, ids, **kwargs):
        return self.tokenizer.decode(list(ids), **kwargs)

    def apply_chat_template(self, messages, tools=None, add_generation_prompt=True, tokenize=False, **kwargs):
        effort = kwargs.pop("reasoning_effort", None)
        thinking = kwargs.pop("enable_thinking", None)
        if thinking is None and effort is not None:
            thinking = str(effort).strip().lower() not in self.OFF_EFFORTS
        if thinking is not None:
            kwargs["enable_thinking"] = bool(thinking)
        out = self.tokenizer.apply_chat_template(
            messages,
            tools=tools,
            add_generation_prompt=add_generation_prompt,
            tokenize=tokenize,
            **kwargs,
        )
        if not tokenize:
            s = str(out).rstrip()
            # Cascade-3 template ends with `<|im_start|>assistant\n<think>` when thinking is on,
            # or `<|im_start|>assistant\n<think></think>` when thinking is off.
            self.local.opens_think = s.endswith("<think>")
        return out


def _requant_linear(lin, bits: int):
    import mlx.nn as nn

    if hasattr(lin, "bits"):
        w = mx.dequantize(lin.weight, lin.scales, lin.biases, group_size=lin.group_size, bits=lin.bits)
    else:
        w = lin.weight
    q = nn.QuantizedLinear(w.shape[1], w.shape[0], bias=("bias" in lin), group_size=64, bits=bits)
    q.weight, q.scales, q.biases = mx.quantize(w, group_size=64, bits=bits)
    if "bias" in lin:
        q.bias = lin.bias
    mx.eval(q.parameters())
    return q


def load(model_path, options):
    """Load an MLX `nemotron_h` checkpoint and install custom Metal kernels."""
    from mlx_lm.utils import load as mlx_load
    from . import kernels

    lm, tok = mlx_load(str(model_path), lazy=False)
    mx.eval(lm.parameters())

    import os
    env_hb = os.environ.get("NUEMAC_NEMOTRON_HEAD_BITS")
    target_hb = int(env_hb) if (env_hb is not None and env_hb.strip()) else int(options.get("head_bits", HEAD_BITS) or HEAD_BITS)
    if target_hb in (4, 6) and target_hb < getattr(lm.lm_head, "bits", 16):
        lm.lm_head = _requant_linear(lm.lm_head, target_hb)
        log.info("nemotron_h: requantized lm_head -> %d-bit", target_hb)

    kernels.install()

    kv_bits = int(options.get("kv_bits", 0) or KV_BITS)
    if kv_bits not in (4, 8, 16):
        raise ValueError(f"nemotron_h: kv_bits must be 4, 8, or 16 (got {kv_bits})")

    n_layers = len(lm.layers)
    n_m = sum(1 for l in lm.layers if l.block_type == "M")
    n_a = sum(1 for l in lm.layers if l.block_type == "*")
    n_e = sum(1 for l in lm.layers if l.block_type == "E")
    log.info(
        "nemotron_h: %d layers (%d Mamba-2, %d Attn kv=%d-bit, %d MoE), %.2f GiB resident",
        n_layers,
        n_m,
        n_a,
        kv_bits,
        n_e,
        mx.get_active_memory() / 2**30,
    )
    return TextModel(lm, lm.args, kv_bits=kv_bits), Tokenizer(tok, model_path)


def _detach_arr(a):
    """Detach a single-sequence MLX tensor to prevent parent Metal buffer slice-aliasing."""
    if a is None:
        return None
    if a.ndim >= 1 and a.shape[0] == 1 and a.size > 0:
        return mx.take(a, mx.array([0], dtype=mx.int32), axis=0)
    return mx.contiguous(a)


def make_cache(model, max_len):
    del max_len
    from mlx_lm.models.cache import ArraysCache, KVCache

    kv_bits = getattr(model, "kv_bits", KV_BITS)
    caches = []
    for l in model.lm.layers:
        if l.block_type == "M":
            caches.append(ArraysCache(size=2))
        elif l.block_type == "*":
            if kv_bits in (4, 8):
                caches.append(QuantAttnKVCache(v_bits=kv_bits, group_size=64))
            else:
                caches.append(KVCache())
    return caches


def fit_cache(cache, max_len):
    del cache, max_len


def snapshot(cache):
    """Cheap prompt-end state for restore(); Mamba-2 ArraysCache states are detached copies."""
    snap = []
    for c in cache:
        if isinstance(c, QuantAttnKVCache):
            snap.append(("qkv", int(c.offset)))
        elif hasattr(c, "keys"):
            snap.append(("kv", int(c.offset)))
        else:
            snap.append(("arr", [_detach_arr(a) for a in c.cache]))
    return snap


def restore(cache, state):
    for c, (kind, val) in zip(cache, state):
        if kind in ("kv", "qkv"):
            delta = int(c.offset) - int(val)
            if delta > 0:
                c.trim(delta)
        elif kind == "arr":
            c.cache = [_detach_arr(a) for a in val]


def clone_cache(model, cache, max_len=None, **kwargs):
    """Independent deep copy of a single-sequence Nemotron-H cache (zero Metal buffer aliasing)."""
    del model, max_len, kwargs
    from mlx_lm.models.cache import ArraysCache, KVCache

    out = []
    evals = []
    for c in cache:
        if isinstance(c, QuantAttnKVCache):
            d = c.clone()
            if d.k_q is not None:
                evals.extend(d.k_q)
                evals.extend(d.v_q)
            out.append(d)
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
    """Extract active `[:offset]` slices and Mamba-2 recurrent states for NVMe / Peer KV persistence."""
    tensors = {}
    meta = {"n_entries": str(len(cache)), "family": NAME}
    for li, c in enumerate(cache):
        if isinstance(c, QuantAttnKVCache):
            n = int(c.offset)
            meta[f"l{li}.kind"] = "qkv"
            meta[f"l{li}.off"] = str(n)
            meta[f"l{li}.vb"] = str(int(c.v_bits))
            meta[f"l{li}.gs"] = str(int(c.group_size))
            if n > 0 and c.k_q is not None:
                kc, vc = c.codes()
                for i, name in enumerate(("w", "s", "b")):
                    tensors[f"l{li}.k{name}"] = mx.contiguous(kc[i])
                    tensors[f"l{li}.v{name}"] = mx.contiguous(vc[i])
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
                    tensors[f"l{li}.a{ai}"] = mx.contiguous(a)
    if tensors:
        mx.eval(list(tensors.values()))
    return tensors, meta


def deserialize_cache(model, tensors, meta, max_len):
    dst = make_cache(model, max_len)
    if int(meta.get("n_entries", -1)) != len(dst):
        raise ValueError("nemotron_h prefix cache entry count mismatch")
    evals = []
    for li, d in enumerate(dst):
        kind = meta.get(f"l{li}.kind")
        if kind == "qkv" and isinstance(d, QuantAttnKVCache):
            n = int(meta.get(f"l{li}.off", 0))
            d.v_bits = int(meta.get(f"l{li}.vb", d.v_bits))
            d.group_size = int(meta.get(f"l{li}.gs", d.group_size))
            if n > 0 and f"l{li}.kw" in tensors:
                kc = tuple(tensors[f"l{li}.k{nm}"] for nm in ("w", "s", "b"))
                vc = tuple(tensors[f"l{li}.v{nm}"] for nm in ("w", "s", "b"))
                cap = ((n + d.step - 1) // d.step) * d.step
                nk, nv = [], []
                for a, b in zip(kc, vc):
                    ka = mx.zeros(a.shape[:2] + (cap,) + a.shape[3:], dtype=a.dtype)
                    vb = mx.zeros(b.shape[:2] + (cap,) + b.shape[3:], dtype=b.dtype)
                    ka[..., :n, :] = a
                    vb[..., :n, :] = b
                    nk.append(ka)
                    nv.append(vb)
                d.k_q = tuple(nk)
                d.v_q = tuple(nv)
                d.dtype = kc[1].dtype
                d.offset = n
                evals.extend(d.k_q)
                evals.extend(d.v_q)
        elif kind == "kv" and hasattr(d, "keys"):
            n = int(meta.get(f"l{li}.off", 0))
            if n > 0 and f"l{li}.k" in tensors:
                d.update_and_fetch(tensors[f"l{li}.k"], tensors[f"l{li}.v"])
                evals.extend([d.keys, d.values])
        elif kind == "arr":
            n_arr = int(meta.get(f"l{li}.n_arr", len(d.cache)))
            d.cache = [
                mx.contiguous(tensors[f"l{li}.a{ai}"]) if f"l{li}.a{ai}" in tensors else None
                for ai in range(n_arr)
            ]
            evals.extend([a for a in d.cache if a is not None])
        else:
            raise ValueError(f"nemotron_h prefix cache kind mismatch at entry {li}: {kind!r} vs {type(d).__name__}")
    if evals:
        mx.eval(evals)
    return dst


def _per_token(model):
    """Return `(kv_bytes, indexer_bytes)` per token across all full-attention layers."""
    args = model.config
    n_attn = sum(1 for l in model.lm.layers if l.block_type == "*")
    n_kv = int(getattr(args, "num_key_value_heads", 2) or 2)
    hdim = int(getattr(args, "head_dim", 128) or 128)
    kv_bits = int(getattr(model, "kv_bits", KV_BITS))
    return kv_bytes_per_token(n_attn, n_kv, hdim, kv_bits, group_size=64), 0


def cache_bytes(model, max_len):
    kv, _ = _per_token(model)
    args = model.config
    n_mamba = sum(1 for l in model.lm.layers if l.block_type == "M")
    m_heads = int(getattr(args, "mamba_num_heads", 64) or 64)
    m_hdim = int(getattr(args, "mamba_head_dim", 64) or 64)
    ssm_d = int(getattr(args, "ssm_state_size", 128) or 128)
    n_groups = int(getattr(args, "n_groups", 8) or 8)
    conv_k = int(getattr(args, "conv_kernel", 4) or 4)
    conv_dim = m_heads * m_hdim + 2 * n_groups * ssm_d
    # Mamba-2 fixed state per slot: fp32 SSM state + bf16 conv state (~48.3 MiB across 23 layers)
    mamba_fixed = n_mamba * (m_heads * m_hdim * ssm_d * 4 + (conv_k - 1) * conv_dim * 2)
    return int(kv * max_len) + mamba_fixed


class DecodeBatch:
    """Persistent left-padded continuous-batching group for Nemotron-H (23 Mamba-2 ArraysCache + 6 Attn KV).

    Merges joining requests via `ArraysCache.merge` / `KVCache.merge` (or `QuantAttnKVCache.merge`) and
    detaches leaving requests with `mx.take` so extracted 1-row caches never alias the full B-lane Metal buffer.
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
            arrs = self._cache_arrays(self.cache)
            if arrs:
                mx.eval(*arrs)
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
        if isinstance(c, BatchQuantAttnKVCache):
            return c.extract(k)
        if hasattr(c, "cache") and isinstance(c.cache, list) and not hasattr(c, "keys"):
            from mlx_lm.models.cache import ArraysCache

            out = ArraysCache(len(c.cache))
            idx_arr = mx.array([k], dtype=mx.int32)
            out.cache = [mx.take(a, idx_arr, axis=0) if a is not None else None for a in c.cache]
            return out
        out = c.extract(k)
        if hasattr(out, "keys"):
            cls._detach_kv(out)
        return out

    @staticmethod
    def _cache_arrays(cache):
        arrs = []
        for c in cache:
            if isinstance(c, BatchQuantAttnKVCache):
                arrs.extend(c.arrays())
            elif isinstance(c, QuantAttnKVCache):
                if c.k_q is not None:
                    arrs.extend(c.k_q)
                    arrs.extend(c.v_q)
            elif hasattr(c, "keys"):
                for attr in ("keys", "values"):
                    v = getattr(c, attr, None)
                    if isinstance(v, mx.array):
                        arrs.append(v)
            elif hasattr(c, "cache") and isinstance(c.cache, list):
                arrs.extend(a for a in c.cache if isinstance(a, mx.array))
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


def stop_ids(tok):
    ids = set()
    for v in (getattr(tok, "eos_token_id", None), getattr(tok, "eos_token_ids", None)):
        if isinstance(v, int):
            ids.add(v)
        elif v:
            ids.update(int(x) for x in v)
    return {i for i in ids if i >= 0}


@dataclasses.dataclass
class _TokenResult:
    stream_text: str = ""
    visible_text: str = ""
    is_stop: bool = False


@dataclasses.dataclass
class _FinalResult:
    visible_text: str = ""
    tool_calls: list = dataclasses.field(default_factory=list)
    tool_call_failed: bool = False


def _parser_result_types():
    try:
        from omlx.adapter.output_parser import OutputParserFinalizeResult, OutputParserTokenResult

        return OutputParserTokenResult, OutputParserFinalizeResult
    except Exception:  # noqa: BLE001
        return _TokenResult, _FinalResult


class OutputParser:
    """Streaming Cascade-3 parser for `<think>...</think>` and Qwen3-Coder XML `<tool_call>` blocks."""

    _TOOL_BLOCK_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
    _FUNC_RE = re.compile(r"<function=([^>\n]+)>\s*(.*?)\s*</function>", re.DOTALL)
    _PARAM_RE = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.DOTALL)
    _START_TAG = "<tool_call>"

    def __init__(self, tok, opens_think: bool = False):
        from mlx_lm.tokenizer_utils import NaiveStreamingDetokenizer

        self._Token, self._Final = _parser_result_types()
        raw_tok = getattr(tok, "tokenizer", tok)
        self.detok = NaiveStreamingDetokenizer(raw_tok)
        self.tools = None
        self.lead = "<think>" if opens_think else ""
        self._full = []
        self._pending = ""
        self._in_tool = False

    def _emit_visible(self, text: str) -> str:
        if not text:
            return ""
        if self.lead:
            text, self.lead = self.lead + text, ""
        return text

    def process_token(self, token_id):
        self.detok.add_token(token_id)
        seg = self.detok.last_segment
        self._full.append(seg)
        if self._in_tool:
            return self._Token(stream_text=seg, visible_text="")

        buf = self._pending + seg
        idx = buf.find(self._START_TAG)
        if idx >= 0:
            self._in_tool = True
            self._pending = ""
            vis = self._emit_visible(buf[:idx])
            return self._Token(stream_text=seg, visible_text=vis)

        # Hold any suffix that could be the start of `<tool_call>`
        keep = 0
        max_k = min(len(self._START_TAG) - 1, len(buf))
        for k in range(max_k, 0, -1):
            if self._START_TAG.startswith(buf[-k:]):
                keep = k
                break
        vis = self._emit_visible(buf[: len(buf) - keep])
        self._pending = buf[len(buf) - keep :]
        return self._Token(stream_text=seg, visible_text=vis)

    def _param_schema(self, fn_name: str, param_name: str) -> str | None:
        if not self.tools:
            return None
        for t in self.tools:
            fn = t.get("function", t) if isinstance(t, dict) else None
            if isinstance(fn, dict) and fn.get("name") == fn_name:
                props = (fn.get("parameters") or {}).get("properties") or {}
                p = props.get(param_name)
                if isinstance(p, dict):
                    return p.get("type")
        return None

    def _coerce_param(self, fn_name: str, param_name: str, raw_val: str):
        ptype = self._param_schema(fn_name, param_name)
        s = raw_val.strip()
        if ptype == "string":
            return raw_val
        if ptype in ("integer", "number", "boolean", "array", "object") or (
            ptype is None and (s.startswith(("{", "[")) or s in ("true", "false", "null"))
        ):
            try:
                return json.loads(s)
            except ValueError:
                pass
        return raw_val

    def finalize(self):
        self.detok.finalize()
        tail = self.detok.last_segment
        if tail:
            self._full.append(tail)
        full_text = "".join(self._full)
        tool_calls = []
        failed = False
        visible = ""

        blocks = list(self._TOOL_BLOCK_RE.finditer(full_text))
        if blocks:
            for blk in blocks:
                inner = blk.group(1).strip()
                fm = self._FUNC_RE.search(inner)
                if fm:
                    fn_name = fm.group(1).strip()
                    body = fm.group(2)
                    args = {}
                    for pm in self._PARAM_RE.finditer(body):
                        pname = pm.group(1).strip()
                        pval = pm.group(2)
                        args[pname] = self._coerce_param(fn_name, pname, pval)
                    tool_calls.append({"name": fn_name, "arguments": json.dumps(args, ensure_ascii=False)})
                else:
                    # Fallback: JSON tool call inside <tool_call>{...}</tool_call>
                    try:
                        parsed = json.loads(inner)
                        items = parsed if isinstance(parsed, list) else [parsed]
                        for item in items:
                            args = item.get("arguments", {})
                            tool_calls.append({
                                "name": item["name"],
                                "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False),
                            })
                    except (ValueError, KeyError, TypeError) as e:
                        log.warning("nemotron_h: unparsed <tool_call> block (%s)", e)
                        failed = True
        elif not self._in_tool:
            visible = self._emit_visible(self._pending + tail)
            self._pending = ""
        elif self._in_tool:
            # Saw `<tool_call>` start but no closing `</tool_call>` (e.g. max_tokens cut off)
            failed = True

        return self._Final(visible_text=visible, tool_calls=tool_calls, tool_call_failed=failed)


def output_parser(tok, model_path):
    del model_path
    return OutputParser(tok, opens_think=getattr(tok.local, "opens_think", False))
