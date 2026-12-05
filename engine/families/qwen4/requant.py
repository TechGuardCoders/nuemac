"""Requantize parts of a loaded Qwen4 checkpoint at load time, to measure lower-bit recipes before building one.

A spec is comma-separated `part=bits:group` rules, e.g. "experts=4:64,dense=6:64,head=6:64":
  experts  routed experts (mlp.switch_mlp.*)
  shared   shared experts (mlp.shared_expert.*)
  linear   Gated DeltaNet projections (linear_attn.*)
  attn     full-attention projections (self_attn.q/k/v/o_proj)
  head     the output head (lm_head)
  dense    shared + linear + attn
Each weight is dequantized from its stored bits and quantized again (affine). Starting from a 6- or 8-bit
checkpoint adds that checkpoint's own error to the new one; a release build quantizes from the original weights.
"""
import re

import mlx.core as mx
import mlx.nn as nn

PARTS = {
    "experts": r"\.mlp\.switch_mlp\.",
    "shared": r"\.mlp\.shared_expert\.(gate|up|down)_proj$",
    "linear": r"\.linear_attn\.(in_proj_qkv|in_proj_z|out_proj)$",
    "attn": r"\.self_attn\.(q_proj|k_proj|v_proj|o_proj)$",
    "head": r"(^|\.)lm_head$",
}
PARTS["dense"] = "|".join(f"({PARTS[p]})" for p in ("shared", "linear", "attn"))


def parse(spec):
    rules = []
    for item in filter(None, (s.strip() for s in (spec or "").split(","))):
        part, _, bg = item.partition("=")
        bits, _, group = bg.partition(":")
        rules.append((re.compile(PARTS[part.strip()]), int(bits), int(group or 64)))
    return rules


def requantize(lm, spec):
    """Apply `spec` to the language model in place. Returns {part rule: (modules, bytes before, bytes after)}."""
    rules = parse(spec)
    stats = {}
    for name, m in lm.named_modules():
        if not hasattr(m, "scales") or not hasattr(m, "bits") or getattr(m, "mode", "affine") != "affine":
            continue
        for rx, bits, group in rules:
            if not rx.search(name):
                continue
            if (m.bits, m.group_size) == (bits, group):
                break
            before = m.weight.nbytes + m.scales.nbytes + (m.biases.nbytes if m.biases is not None else 0)
            w = mx.dequantize(m.weight, m.scales, m.biases, group_size=m.group_size, bits=m.bits)
            m.weight, m.scales, m.biases = mx.quantize(w, group_size=group, bits=bits)
            m.bits, m.group_size = bits, group
            mx.eval(m.weight, m.scales, m.biases)
            del w
            key = f"{rx.pattern[:40]}={bits}:{group}"
            n, b0, b1 = stats.get(key, (0, 0, 0))
            stats[key] = (n + 1, b0 + before, b1 + m.weight.nbytes + m.scales.nbytes + m.biases.nbytes)
            break
    mx.clear_cache()
    return stats
