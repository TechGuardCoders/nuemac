# SPDX-License-Identifier: Apache-2.0
# Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq), Apache-2.0 / CC-BY-4.0.
"""FITQ 2.0 Container v2 loader, cryptographic verifier, and MLX runtime modules for Nuemac.

Implements the complete normative FITQ 2.0 reader & runtime contract (FORMAT.md v2.0):
  - Strict Container v2 validation & refusal gates:
      * Refuses legacy FITQ 1.0 (.fitq binaries, version != 2, illegal t2..t6 codes)
      * Refuses partial checkpoints (meta.partial != null) and trimmed checkpoints (meta.trim != null)
        unless explicitly opted in for tooling/tests
      * Refuses unknown meta.required_features
      * Verifies meta.signature (raw stored-byte SHA-256 with 64-zero placeholder),
        float-free layout-invariant meta.weights_sha256, per-shard SHA-256, per-tensor SHA-256,
        256-byte tensor alignment, 16 KiB shard alignment, zero-padding, and index weight_map parity.
  - All 15 FITQ 2.0 codes (fq0p5..fq6) + all 6 tensor kinds (packed, plain8, int8row, packedrow, exact, signs).
  - Drop-in MLX modules: FITQ2Linear (fused Metal GEMV for M <= 8, Metal decode + matmul for M > 8,
    supports rot_in/rot_out WHT + signs and normative block-128 A8 or A16 activations) and FITQ2Embedding.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import struct
from decimal import Decimal
from typing import Any, Callable

import numpy as np

log = logging.getLogger("nuemac.fitq2")

FORMAT_MAGIC = "FITQ"
MANIFEST_NAME = "fitq_manifest.json"
SAFETENSORS_EXT = ".safetensors"
LEGACY_EXT = ".fitq"
TILE_ORDER_V2 = "input_major"
ALIGN_V2 = 256
SHARD_ALIGN_V2 = 16384
PAD_TENSOR_PREFIX = "__fitq_pad_"
SHARD_PAD_TENSOR = "__fitq_shard_pad"
_ALIGNED_PART_SUFFIXES = (".streams", ".q", ".s_row", ".scales")
KNOWN_REQUIRED_FEATURES_V2: frozenset[str] = frozenset()

U32 = np.uint32
U64 = np.uint64
F32 = np.float32
F64 = np.float64

_FITQ_K0 = np.array([0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423], dtype=U32)
_FITQ_K1 = np.array([0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37], dtype=U32)


class FITQ2Refused(ValueError):
    """Raised when a FITQ 2.0 checkpoint violates a normative Container v2 rule."""


def _refuse(field: str, why: str) -> None:
    raise FITQ2Refused(f"{field}: {why}")


class CodeType:
    __slots__ = (
        "name", "bits", "V", "L", "kS", "W", "c256", "centre",
        "kS_c", "f_bits", "is_q2", "sc", "delta", "is_split", "family", "unit_hex",
    )

    def __init__(
        self, name: str, bits: float, V: int, L: int, kS: int, W: int, c256: int, *,
        kS_c: int = 0, f_bits: int = 0, is_q2: bool = False, sc: int = 1, delta: int = 0,
        family: str = "Q2", unit_hex: int | None = None,
    ):
        self.name = name
        self.bits = bits
        self.V = V
        self.L = L
        self.kS = kS
        self.W = W
        self.c256 = c256
        self.centre = c256 / 256.0
        self.kS_c = kS_c if f_bits > 0 else kS
        self.f_bits = f_bits
        self.is_q2 = is_q2
        self.sc = sc
        self.delta = delta
        self.is_split = f_bits > 0
        self.family = family
        self.unit_hex = unit_hex


LEGACY_V1_CODES = frozenset({"t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"})

CODE_TYPES_V2: dict[str, CodeType] = {
    "fq0p5":  CodeType("fq0p5",  0.5,  16, 32,  8,  4,   384, sc=1, delta=0, family="V16_LIN",  unit_hex=0x3F40BFF2),
    "fq0p75": CodeType("fq0p75", 0.75, 16, 32, 12,  6,   256, sc=1, delta=0, family="V16_TERN", unit_hex=0x3FA43882),
    "fq1":    CodeType("fq1",    1.0,   8, 32,  8,  8,  1920, sc=1, delta=0, family="U4_V8",    unit_hex=0x3E56958A),
    "fq1p25": CodeType("fq1p25", 1.25,  8, 32, 10, 10,  3840, sc=1, delta=0, family="Q2",       unit_hex=0x3E18AD25),
    "fq1p5":  CodeType("fq1p5",  1.5,   8, 32, 12, 12,  3840, sc=1, delta=0, family="Q2",       unit_hex=0x3E19EED5),
    "fq1p75": CodeType("fq1p75", 1.75,  4, 32,  7, 14,  3840, sc=1, delta=0, family="Q2",       unit_hex=0x3E24ED9B),
    "fq2":    CodeType("fq2",    2.0,   4, 32,  8, 16,  5760, sc=1, delta=0, family="Q3",       unit_hex=0x3E004030),
    "fq2p5":  CodeType("fq2p5",  2.5,   4, 32, 10, 20,  5760, sc=1, delta=0, family="Q3",       unit_hex=0x3E05617A),
    "fq3":    CodeType("fq3",    3.0,   4, 32, 12, 24,  4864, kS_c=8,  f_bits=1, is_q2=True,  sc=1, delta=8, family="Q2", unit_hex=0x3E18A01C),
    "fq3p5":  CodeType("fq3p5",  3.5,   4, 24, 14, 28,  5376, kS_c=6,  f_bits=2, is_q2=True,  sc=1, delta=4, family="Q2", unit_hex=0x3E14F4B8),
    "fq4":    CodeType("fq4",    4.0,   4, 32, 16, 32,  7296, kS_c=8,  f_bits=2, is_q2=False, sc=1, delta=4, family="Q3", unit_hex=0x3DF62ACF),
    "fq4p5":  CodeType("fq4p5",  4.5,   4, 32, 18, 36,  7296, kS_c=10, f_bits=2, is_q2=False, sc=1, delta=4, family="Q3", unit_hex=0x3DFCE181),
    "fq5":    CodeType("fq5",    5.0,   4, 32, 20, 40, 29312, kS_c=8,  f_bits=3, is_q2=False, sc=4, delta=7, family="Q3", unit_hex=0x3D073D59),
    "fq5p5":  CodeType("fq5p5",  5.5,   4, 24, 22, 44, 24960, kS_c=6,  f_bits=4, is_q2=False, sc=3, delta=4, family="Q3", unit_hex=0x3D1DDC2B),
    "fq6":    CodeType("fq6",    6.0,   4, 32, 24, 48, 30720, kS_c=8,  f_bits=4, is_q2=False, sc=3, delta=4, family="Q4", unit_hex=0x3D116618),
}


def _f8_table(ebits: int, mbits: int, bias: int, e4m3: bool) -> np.ndarray:
    out = np.empty(256, dtype=F32)
    for v in range(256):
        s = -1.0 if (v & 0x80) else 1.0
        e = (v >> mbits) & ((1 << ebits) - 1)
        m = v & ((1 << mbits) - 1)
        if e4m3 and e == 15 and m == 7:
            out[v] = np.nan
        elif not e4m3 and e == 31:
            out[v] = s * np.inf if m == 0 else np.nan
        elif e == 0:
            out[v] = s * m * (2.0 ** (1 - bias - mbits))
        else:
            out[v] = s * (1.0 + m / (1 << mbits)) * (2.0 ** (e - bias))
    return out


F8_E4M3 = _f8_table(4, 3, 7, True)
F8_E5M2 = _f8_table(5, 2, 15, False)

DTYPES: dict[str, tuple[int, str]] = {
    "BOOL": (1, "u1"), "U8": (1, "u1"), "I8": (1, "i1"), "U16": (2, "<u2"), "I16": (2, "<i2"),
    "U32": (4, "<u4"), "I32": (4, "<i4"), "U64": (8, "<u8"), "I64": (8, "<i8"), "F16": (2, "<f2"),
    "BF16": (2, "<u2"), "F32": (4, "<f4"), "F64": (8, "<f8"), "F8_E4M3": (1, "u1"), "F8_E5M2": (1, "u1"),
}

COMMON_KEYS = {"kind", "layer", "role", "shape", "parts"}
KIND_KEYS_V2 = {
    "packed": {"code", "effort", "unit", "rot_in", "rot_out", "sign_in", "tile_order"},
    "plain8": {"rot_in", "rot_out", "sign_in"},
    "int8row": set(),
    "packedrow": {"code", "effort", "unit"},
    "exact": {"dtype"},
    "signs": {"n", "block"},
}
TABLE_KINDS = ("int8row", "packedrow")
MATRIX_KINDS = ("packed", "plain8")


# ---- Canonical JSON & float-free weights_sha256 (FORMAT.md §1.2, §3.2) ----

def _enc_str(s: str) -> str:
    out = ['"']
    for ch in s:
        o = ord(ch)
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif o in (0x08, 0x09, 0x0A, 0x0C, 0x0D):
            out.append({0x08: "\\b", 0x09: "\\t", 0x0A: "\\n", 0x0C: "\\f", 0x0D: "\\r"}[o])
        elif 0x20 <= o <= 0x7E:
            out.append(ch)
        elif o > 0xFFFF:
            o -= 0x10000
            out.append("\\u%04x\\u%04x" % (0xD800 | (o >> 10), 0xDC00 | (o & 0x3FF)))
        else:
            out.append("\\u%04x" % o)
    out.append('"')
    return "".join(out)


def _enc_real(x: float) -> str:
    if math.isnan(x) or math.isinf(x):
        raise ValueError("NaN / infinity")
    if x == 0.0:
        return "-0.0" if math.copysign(1.0, x) < 0 else "0.0"
    sign = "-" if x < 0 else ""
    _, digits, exp = Decimal(repr(abs(x))).as_tuple()
    ds = "".join(map(str, digits)).rstrip("0") or "0"
    xe = exp + len(digits)
    n = len(ds)
    if -4 < xe <= 16:
        if xe <= 0:
            body = "0." + "0" * (-xe) + ds
        elif xe >= n:
            body = ds + "0" * (xe - n) + ".0"
        else:
            body = ds[:xe] + "." + ds[xe:]
    else:
        e = xe - 1
        body = ds[0] + ("." + ds[1:] if n > 1 else "") + f"e{'-' if e < 0 else '+'}{abs(e):02d}"
    return sign + body


def canon_json(v: Any) -> str:
    if v is None:
        return "null"
    if v is True:
        return "true"
    if v is False:
        return "false"
    if type(v) is int:
        return str(v)
    if type(v) is float:
        return _enc_real(v)
    if type(v) is str:
        return _enc_str(v)
    if type(v) is list:
        return "[" + ",".join(canon_json(x) for x in v) + "]"
    if type(v) is dict:
        return "{" + ",".join(_enc_str(k) + ":" + canon_json(v[k]) for k in sorted(v)) + "}"
    raise ValueError(f"unsupported JSON value type: {type(v)}")


def logical_weights_sha256_v2(tensor_sha256: dict[str, str], tensors: dict[str, dict]) -> str:
    """Compute the normative layout-invariant, float-free FITQ 2.0 weights_sha256."""
    logical: dict[str, dict] = {}
    for name, rec in tensors.items():
        ent: dict[str, Any] = {}
        for k, v in rec.items():
            if k in ("parts", "shard"):
                continue
            if k == "unit" and type(v) in (int, float):
                fv = float(v)
                if not math.isfinite(fv):
                    raise ValueError(f"non-finite unit: {v!r}")
                ent[k] = struct.pack(">f", fv).hex()
            else:
                ent[k] = v
        logical[name] = ent
    return hashlib.sha256(
        canon_json({"tensor_sha256": tensor_sha256, "tensors": logical}).encode("ascii")
    ).hexdigest()


# ---- Pure-NumPy reference decoder (CPU conformance tests + NUEMAC_FITQ2_METAL=0 fallback) ----

def ring_word_counts(ns: int, ct: CodeType) -> tuple[int, int]:
    wc = -(-(ns * ct.kS_c) // 32)
    if ct.f_bits == 0:
        return wc, 0
    if ct.f_bits == 1:
        return wc, (ns + 7) // 8
    if ct.f_bits == 2:
        return wc, ns // 4
    if ct.f_bits == 3:
        return wc, (3 * ns + 7) // 8
    if ct.f_bits == 4:
        return wc, ns // 2
    raise ValueError(f"unsupported f_bits={ct.f_bits}")


def row_words(d: int, ct: CodeType) -> int:
    nfull, r = divmod(d, 256)
    if r == 0:
        return nfull * ct.W
    wc, wf = ring_word_counts(r // ct.V, ct)
    return nfull * ct.W + wc + wf


def _extract_windows_np(words: np.ndarray, ns: int, kS: int, L: int) -> np.ndarray:
    n, nw = words.shape
    B = ns * kS
    t = np.arange(ns, dtype=np.int64)
    if B == 32 * nw:
        s0 = ((t + 1) * kS - L) % B
        j, off = s0 // 32, s0 % 32
        w64 = words.astype(U64)
        wext = np.concatenate([w64, w64[:, :1]], axis=1)
        comb = (wext[:, j] << U64(32)) | wext[:, j + 1]
        return ((comb >> (64 - off - L).astype(U64)) & U64((1 << L) - 1)).astype(U32)
    bits = np.unpackbits(words.astype(">u4").view(np.uint8).reshape(n, 4 * nw), axis=1)[:, :B]
    pos = ((t[:, None] + 1) * kS - L + np.arange(L)[None, :]) % B
    weights = U64(1) << np.arange(L - 1, -1, -1, dtype=U64)
    return (bits[:, pos].astype(U64) * weights).sum(axis=-1, dtype=U64).astype(U32)


def _extract_fine_words_np(wf: np.ndarray, ns: int, f_bits: int) -> np.ndarray:
    t = np.arange(ns, dtype=np.int64)
    if f_bits == 1:
        return (wf[:, t >> 3] >> U32(t & 7)) & U32(0x01010101)
    if f_bits == 2:
        return (wf[:, t >> 2] >> U32(2 * (t & 3))) & U32(0x03030303)
    if f_bits == 4:
        return (wf[:, t >> 1] >> U32(4 * (t & 1))) & U32(0x0F0F0F0F)
    if f_bits == 3:
        out = np.empty((wf.shape[0], ns), dtype=U32)
        for ti in range(ns):
            g, s = ti >> 3, ti & 7
            if s == 0:
                out[:, ti] = wf[:, 3 * g] & U32(0x07070707)
            elif s == 1:
                out[:, ti] = (wf[:, 3 * g] >> U32(3)) & U32(0x07070707)
            elif s == 2:
                out[:, ti] = wf[:, 3 * g + 1] & U32(0x07070707)
            elif s == 3:
                out[:, ti] = (wf[:, 3 * g + 1] >> U32(3)) & U32(0x07070707)
            elif s == 4:
                out[:, ti] = wf[:, 3 * g + 2] & U32(0x07070707)
            elif s == 5:
                out[:, ti] = (wf[:, 3 * g + 2] >> U32(3)) & U32(0x07070707)
            elif s == 6:
                out[:, ti] = ((wf[:, 3 * g] >> U32(6)) & U32(0x03030303)) | ((wf[:, 3 * g + 1] >> U32(4)) & U32(0x04040404))
            else:
                out[:, ti] = ((wf[:, 3 * g + 1] >> U32(7)) & U32(0x01010101)) | ((wf[:, 3 * g + 2] >> U32(5)) & U32(0x06060606))
        return out
    raise ValueError(f"unsupported f_bits={f_bits}")


def check_ring_pad_bits(words: np.ndarray, nvals: int, ct: CodeType) -> bool:
    if nvals <= 0 or nvals > 256 or (nvals & 31):
        return False
    if ct.V == 16 and (nvals % 64):
        return False
    words = np.ascontiguousarray(words, dtype=U32)
    ns = nvals // ct.V
    if ns * ct.kS_c < ct.L or (ns % 4):
        return False
    wc, wf = ring_word_counts(ns, ct)
    if words.shape[-1] != wc + wf:
        return False
    cpad = 32 * wc - ns * ct.kS_c
    if cpad and np.any(words[..., wc - 1] & U32((1 << cpad) - 1)):
        return False
    if ct.f_bits == 1 and (ns % 8) == 4:
        if np.any(words[..., wc + wf - 1] & U32(0xF0F0F0F0)):
            return False
    elif ct.f_bits == 3 and (ns % 8) == 4:
        if np.any((words[..., wc + wf - 2] | words[..., wc + wf - 1]) & U32(0xC0C0C0C0)):
            return False
    return True


def decode_rings_np(words: np.ndarray, nvals: int, ct: CodeType) -> np.ndarray:
    """Decode n rings of nvals values each -> q [n, nvals] uint8."""
    words = np.ascontiguousarray(words, dtype=U32)
    n, nw = words.shape
    ns = nvals // ct.V
    wc, wf = ring_word_counts(ns, ct)
    if nw != wc + wf:
        raise ValueError(f"{ct.name}: ring of {nvals} values expects {wc}+{wf} words, got {nw}")
    t = np.arange(ns, dtype=np.int64)
    state = _extract_windows_np(words[:, :wc], ns, ct.kS_c, ct.L)
    f = _extract_fine_words_np(words[:, wc:], ns, ct.f_bits) if ct.is_split else None
    q = np.empty((n, ns, ct.V), dtype=np.uint8)
    with np.errstate(over="ignore"):
        A = state * _FITQ_K0[t & 3]
        B_ = state * _FITQ_K1[t & 3]
        nq = ct.V // 4
        for qi in range(nq):
            if ct.family == "V16_LIN":
                cw = (A >> U32(2 * qi)) & U32(0x03030303)
            elif ct.family == "V16_TERN":
                S = A - ((A >> U32(1)) & U32(0x55555555))
                cw = (S >> U32(2 * qi)) & U32(0x03030303)
            elif ct.family == "U4_V8":
                cw = (A & U32(0x0F0F0F0F)) if qi == 0 else ((A >> U32(4)) & U32(0x0F0F0F0F))
            elif ct.family == "Q2":
                X = A if qi == 0 else B_
                cw = X - U32(15) * ((X >> U32(4)) & U32(0x0F0F0F0F))
            elif ct.family == "Q3":
                cw = (A - U32(15) * ((A >> U32(4)) & U32(0x0F0F0F0F))) + (B_ & U32(0x0F0F0F0F))
            elif ct.family == "Q4":
                cw = (
                    (A - U32(15) * ((A >> U32(4)) & U32(0x0F0F0F0F)))
                    + (B_ - U32(15) * ((B_ >> U32(4)) & U32(0x0F0F0F0F)))
                )
            else:
                raise ValueError(f"unsupported FITQ 2.0 family {ct.family!r}")
            for e in range(4):
                v = 4 * qi + e
                cv = (cw >> U32(8 * e)) & U32(255)
                if ct.is_split:
                    fv = (f >> U32(8 * e)) & U32(255)
                    q[:, :, v] = (U32(ct.sc) * cv + U32(ct.delta) * fv).astype(np.uint8)
                else:
                    q[:, :, v] = cv.astype(np.uint8)
    return q.reshape(n, ns * ct.V)


def decode_packed_matrix_np(streams: np.ndarray, N: int, K: int, ct: CodeType) -> np.ndarray:
    """Decode input_major streams [K/16, N/16, W] uint32 -> q [N, K] uint8."""
    w = np.ascontiguousarray(streams, dtype=U32).reshape(K // 16, N // 16, ct.W).transpose(1, 0, 2)
    q_tiles = decode_rings_np(np.ascontiguousarray(w).reshape(-1, ct.W), 256, ct)
    return q_tiles.reshape(N // 16, K // 16, 16, 16).transpose(0, 2, 1, 3).reshape(N, K)


def decode_packedrow_np(streams: np.ndarray, d: int, ct: CodeType) -> np.ndarray:
    """Decode packedrow streams [R, row_words] uint32 -> q [R, d] uint8."""
    rows = streams.shape[0]
    nfull, r = divmod(d, 256)
    pieces = []
    if nfull:
        pieces.append(
            decode_rings_np(streams[:, :ct.W * nfull].reshape(-1, ct.W), 256, ct).reshape(rows, 256 * nfull)
        )
    if r:
        pieces.append(decode_rings_np(streams[:, ct.W * nfull:], r, ct))
    return np.concatenate(pieces, axis=1) if len(pieces) > 1 else pieces[0]


def q_to_weight_np(q: np.ndarray, ct: CodeType, unit: float, srow: np.ndarray) -> np.ndarray:
    v = (q.astype(F32) - F32(ct.centre)) * F32(unit)
    return v * srow[:, None]


def sign_bits_np(raw: np.ndarray, n: int) -> np.ndarray:
    w = np.ascontiguousarray(raw).view("<u4")
    i = np.arange(n)
    return ((w[i // 32] >> (i % 32).astype(U32)) & U32(1)).astype(np.uint8)


def exact_to_f32_np(dtype: str, a: np.ndarray) -> np.ndarray:
    if dtype == "BF16":
        return (a.astype(np.uint32) << 16).view(F32)
    if dtype == "F8_E4M3":
        return F8_E4M3[a]
    if dtype == "F8_E5M2":
        return F8_E5M2[a]
    return a.astype(F32)


def fwht_np(x: np.ndarray, b: int) -> np.ndarray:
    """Sylvester Hadamard H_b / sqrt(b) along the last axis of x [m, n]."""
    if b <= 1:
        return x
    m, n = x.shape
    y = x.reshape(m, n // b, b)
    h = 1
    while h < b:
        y = y.reshape(m, n // b, b // (2 * h), 2, h)
        a, c = y[:, :, :, 0, :], y[:, :, :, 1, :]
        y = np.stack((a + c, a - c), axis=3)
        h *= 2
    return y.reshape(m, n) / math.sqrt(b)


def unrotate_np(wt: np.ndarray, sig_in, b_in: int, sig_out, b_out: int) -> np.ndarray:
    x = wt.astype(F64)
    if b_in > 1:
        x = fwht_np(x, b_in)
        x *= np.where(sig_in, -1.0, 1.0)[None, :]
    if b_out > 1:
        x = np.ascontiguousarray(fwht_np(np.ascontiguousarray(x.T), b_out).T)
        x *= np.where(sig_out, -1.0, 1.0)[:, None]
    return x.astype(F32)


def a8_quantize_np(x_rot: np.ndarray, block_size: int = 128) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """FORMAT.md §4 normative FP32 ties-to-even block-dynamic INT8 activation quantization."""
    xr = np.asarray(x_rot, dtype=F32)
    m, k = xr.shape
    if k % block_size != 0:
        raise ValueError(f"K={k} not divisible by a8_block_size={block_size}")
    nb = k // block_size
    xb = xr.reshape(m, nb, block_size)
    amax = np.maximum(np.abs(xb).max(axis=-1), F32(1e-8)).astype(F32)
    s_inv = (F32(127.0) / amax).astype(F32)
    scaled = (xb * s_inv[:, :, None]).astype(F32)
    q = np.clip(np.rint(scaled), F32(-127.0), F32(127.0)).astype(np.int8)
    scale = (amax / F32(127.0)).astype(F32)
    bsum = q.astype(np.int32).sum(axis=-1, dtype=np.int32)
    return q.reshape(m, k), scale, bsum


# ---- Container v2 detection & manifest/shard validation ----

_DEC = json.JSONDecoder()


def _ws(s: str, i: int) -> int:
    while i < len(s) and s[i] in " \t\n\r":
        i += 1
    return i


def _object_spans(s: str, i: int) -> dict[str, tuple[int, int]]:
    if s[i] != "{":
        raise ValueError("object expected")
    out: dict[str, tuple[int, int]] = {}
    i = _ws(s, i + 1)
    if s[i] == "}":
        return out
    while True:
        key, i = _DEC.raw_decode(s, i)
        i = _ws(s, i)
        if s[i] != ":":
            raise ValueError("':' expected")
        a = _ws(s, i + 1)
        _, b = _DEC.raw_decode(s, a)
        out[key] = (a, b)
        i = _ws(s, b)
        if s[i] == "}":
            return out
        if s[i] != ",":
            raise ValueError("',' or '}' expected")
        i = _ws(s, i + 1)


def _pairs_no_dup(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise ValueError(f"duplicate key {k!r}")
        d[k] = v
    return d


def _bad_constant(name):
    raise ValueError(f"non-JSON constant {name}")


def _is_int(x: Any) -> bool:
    return type(x) is int


def _is_pow2(x: Any) -> bool:
    return _is_int(x) and x >= 1 and (x & (x - 1)) == 0


def _is_pad_st_name(name: str) -> bool:
    return name == SHARD_PAD_TENSOR or name.startswith(PAD_TENSOR_PREFIX)


def _index_name_for_shards(shards: list[dict]) -> str:
    fn = str(shards[0]["file"])
    m = re.match(r"^(.+?)-\d{5}-of-\d{5}\.safetensors$", fn)
    if m:
        return f"{m.group(1)}{SAFETENSORS_EXT}.index.json"
    if fn.endswith(SAFETENSORS_EXT):
        return f"{fn[:-len(SAFETENSORS_EXT)]}{SAFETENSORS_EXT}.index.json"
    return "model.safetensors.index.json"


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def is_fitq2_checkpoint(model_path: str) -> bool:
    """Return True if ``model_path`` is a FITQ 2.0 folder (contains fitq_manifest.json or config quant_method=fitq)."""
    if not model_path or not os.path.exists(model_path):
        return False
    if os.path.isfile(model_path):
        return os.path.basename(model_path) == MANIFEST_NAME
    if os.path.isfile(os.path.join(model_path, MANIFEST_NAME)):
        return True
    cfg_path = os.path.join(model_path, "config.json")
    if os.path.isfile(cfg_path):
        try:
            with open(cfg_path, encoding="utf-8") as f:
                cfg = json.load(f)
            qcfg = cfg.get("quantization_config") or {}
            if isinstance(qcfg, dict) and qcfg.get("quant_method") == "fitq":
                return True
        except (OSError, ValueError):
            pass
    return False


class FITQ2Checkpoint:
    """Validated lazy reader for a FITQ 2.0 Container v2 checkpoint (single or sharded safetensors).

    Every normative Container v2 check runs on open (version==2, tile_order=='input_major',
    no legacy t2..t6 codes, no partial/trim unless explicitly allowed, signature + float-free
    weights_sha256 + shard/tensor SHA-256 + alignment + index weight_map).
    """

    def __init__(
        self,
        path: str,
        *,
        verify_hashes: bool = True,
        allow_partial: bool = False,
        allow_trim: bool = False,
        need: Callable[[str, dict], bool] | None = None,
    ):
        self.is_folder = os.path.isdir(path)
        if self.is_folder:
            self.folder = os.path.abspath(path)
            man = os.path.join(self.folder, MANIFEST_NAME)
            fitqs = sorted(
                fn for fn in os.listdir(self.folder)
                if fn.endswith(LEGACY_EXT) and os.path.isfile(os.path.join(self.folder, fn))
            )
            if os.path.isfile(man) and fitqs:
                _refuse("folder", f"ambiguous FITQ folder: both {MANIFEST_NAME} and legacy {fitqs}")
            elif os.path.isfile(man):
                self.manifest_path = man
            elif fitqs:
                _refuse("format", f"legacy FITQ 1.0 binary {fitqs} not supported; expected FITQ 2.0 {MANIFEST_NAME}")
            else:
                _refuse("folder", f"no {MANIFEST_NAME} in {path}")
        else:
            abs_p = os.path.abspath(path)
            self.folder = os.path.dirname(abs_p)
            if abs_p.endswith(LEGACY_EXT):
                _refuse("format", f"legacy FITQ 1.0 {LEGACY_EXT} binary not supported; expected FITQ 2.0")
            if abs_p.endswith(SAFETENSORS_EXT) and os.path.isfile(os.path.join(self.folder, MANIFEST_NAME)):
                self.manifest_path = os.path.join(self.folder, MANIFEST_NAME)
            else:
                self.manifest_path = abs_p
        if not (os.path.basename(self.manifest_path) == MANIFEST_NAME or self.manifest_path.endswith(".json")):
            _refuse("format", f"expected FITQ 2.0 folder or {MANIFEST_NAME}, got {self.manifest_path!r}")

        self.shards: list[dict] = []
        self._shard_mmaps: list[np.memmap] = []
        self._shard_st_headers: list[dict] = []
        self._shard_data_offsets: list[int] = []
        self._part_locs: dict[str, dict[str, tuple[int, int]]] = {}
        self.skipped: dict[str, str] = {}
        self.required_features: list[str] = []
        self.source_files: dict[str, dict] = {}
        self.weights_sha256: str = ""
        self._load_and_verify(
            verify_hashes=verify_hashes,
            allow_partial=allow_partial,
            allow_trim=allow_trim,
            need=need,
        )

    def _load_and_verify(self, *, verify_hashes: bool, allow_partial: bool, allow_trim: bool, need) -> None:
        with open(self.manifest_path, "rb") as f:
            raw = f.read()
        self.manifest_bytes = raw
        try:
            hdr = json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs_no_dup, parse_constant=_bad_constant)
        except (UnicodeDecodeError, ValueError) as e:
            _refuse("manifest JSON", str(e))
        if type(hdr) is not dict:
            _refuse("manifest", "not a JSON object")

        want_top = {"format", "meta", "tensors", "tile_order", "version"}
        if set(hdr) != want_top:
            _refuse("manifest keys", f"{sorted(hdr)} != {sorted(want_top)}")
        if hdr["format"] != FORMAT_MAGIC:
            _refuse("format", f"{hdr['format']!r} != {FORMAT_MAGIC!r}")
        if not _is_int(hdr["version"]) or hdr["version"] != 2:
            _refuse("version", f"{hdr['version']!r} != 2 (FITQ 1.0 refused)")
        if hdr["tile_order"] != TILE_ORDER_V2:
            _refuse("tile_order", f"{hdr['tile_order']!r} != {TILE_ORDER_V2!r}")
        if type(hdr["tensors"]) is not dict or not hdr["tensors"]:
            _refuse("tensors", "missing, not an object, or empty")
        if type(hdr["meta"]) is not dict:
            _refuse("meta", "not an object")

        self.meta: dict[str, Any] = hdr["meta"]
        self.tensors: dict[str, dict] = hdr["tensors"]
        self.version = 2
        self.tile_order = TILE_ORDER_V2
        self.snapshot = self.meta.get("snapshot", "2.0")
        if self.snapshot not in ("2.0", "2.0-dev"):
            _refuse("meta.snapshot", f"unsupported snapshot {self.snapshot!r}")

        mn = self.meta.get("names")
        if (
            type(mn) is not dict
            or set(mn) != {"embedding", "experts", "head", "layers"}
            or not all(type(mn[k]) is str and mn[k] for k in mn)
        ):
            _refuse("meta.names", "missing or malformed explicit names dict")

        self._check_meta(allow_partial=allow_partial, allow_trim=allow_trim)
        self._open_shards()
        for name in sorted(self.tensors):
            self._check_record(name, self.tensors[name], need=need)
        self._check_safetensors_layout()
        self._check_integrity(verify_hashes=verify_hashes)
        self._check_source_files(verify_hashes=verify_hashes)
        for name in sorted(self.tensors):
            if name not in self.skipped:
                self._check_values(name, self.tensors[name])

    def _check_meta(self, *, allow_partial: bool, allow_trim: bool) -> None:
        meta = self.meta
        if "optional_extensions" in meta and type(meta["optional_extensions"]) is not dict:
            _refuse("meta.optional_extensions", "must be a JSON object when present")
        if "required_features" in meta:
            rf = meta["required_features"]
            if not (type(rf) is list and all(type(x) is str and x for x in rf) and rf == sorted(set(rf))):
                _refuse("meta.required_features", f"must be sorted distinct non-empty strings: {rf!r}")
            unknown = [x for x in rf if x not in KNOWN_REQUIRED_FEATURES_V2]
            if unknown:
                _refuse("meta.required_features", f"unsupported required feature(s): {unknown}")
            self.required_features = list(rf)
        if "partial" not in meta:
            _refuse("meta.partial", "missing (required in container v2: null or {'layers': [...]})")
        if meta["partial"] is not None:
            if not allow_partial:
                _refuse("meta.partial", f"partial checkpoint ({meta['partial']!r}) refused for serving")
            p = meta["partial"]
            if not (
                type(p) is dict and set(p) in ({"layers"}, {"layers", "ends"})
                and type(p["layers"]) is list and p["layers"]
                and all(_is_int(l) and l >= 0 for l in p["layers"])
                and p["layers"] == sorted(set(p["layers"]))
                and p.get("ends", True) is True
            ):
                _refuse("meta.partial", f"malformed meta.partial {p!r}")
        if meta.get("trim") is not None and not allow_trim:
            _refuse("meta.trim", f"trimmed engine-check checkpoint ({meta['trim']!r}) refused for serving")
        a8 = meta.get("a8_block_size", 128)
        if a8 is not None and not (_is_pow2(a8) and a8 >= 16):
            _refuse("meta.a8_block_size", f"must be null or power of 2 >= 16, got {a8!r}")
        self.a8_block_size: int | None = a8

        shards = meta.get("shards")
        if type(shards) is not list or not shards:
            _refuse("meta.shards", "missing or empty list")
        seen: set[str] = set()
        for idx, sm in enumerate(shards):
            f = f"meta.shards[{idx}]"
            if type(sm) is not dict:
                _refuse(f, "must be an object")
            extra = set(sm) - {"file", "bytes", "data_offset", "sha256", "group"}
            if extra:
                _refuse(f, f"unknown key(s) {sorted(extra)}")
            fn, nb, doff, sha = sm.get("file"), sm.get("bytes"), sm.get("data_offset"), sm.get("sha256")
            if (
                type(fn) is not str or not re.fullmatch(r"[A-Za-z0-9_.-]+", fn)
                or fn in (".", "..") or not fn.endswith(SAFETENSORS_EXT)
            ):
                _refuse(f + ".file", f"invalid shard filename {fn!r}")
            if fn in seen:
                _refuse(f + ".file", f"duplicate shard filename {fn!r}")
            seen.add(fn)
            if not _is_int(nb) or nb <= 0 or (nb % SHARD_ALIGN_V2) != 0:
                _refuse(f + ".bytes", f"must be > 0 and multiple of {SHARD_ALIGN_V2}, got {nb!r}")
            if not _is_int(doff) or doff <= 0 or (doff % ALIGN_V2) != 0 or doff >= nb:
                _refuse(f + ".data_offset", f"must be {ALIGN_V2}-aligned in (0, bytes), got {doff!r}")
            if type(sha) is not str or not re.fullmatch(r"[0-9a-f]{64}", sha):
                _refuse(f + ".sha256", f"must be 64 lowercase hex digits, got {sha!r}")
        counts = [0] * len(shards)
        for tn, te in sorted(self.tensors.items()):
            si = te.get("shard") if isinstance(te, dict) else None
            if not _is_int(si) or si < 0 or si >= len(shards):
                _refuse(f"tensors[{tn!r}].shard", f"must be int in 0..{len(shards) - 1}, got {si!r}")
            counts[si] += 1
        empty = [i for i, c in enumerate(counts) if c == 0]
        if empty:
            _refuse("meta.shards", f"empty shard(s): {empty}")
        self.shards = list(shards)

    def _open_shards(self) -> None:
        for sm in self.shards:
            sp = os.path.join(self.folder, sm["file"])
            if not os.path.isfile(sp):
                _refuse("meta.shards", f"missing shard file {sm['file']!r}")
            sz = os.path.getsize(sp)
            if sz != sm["bytes"]:
                _refuse("meta.shards", f"shard {sm['file']!r} size {sz} != manifest {sm['bytes']}")
            doff, st_hdr, pad_spans = self._read_safetensors_header(sp, sz, sm["file"])
            if doff != sm["data_offset"]:
                _refuse("meta.shards", f"shard {sm['file']!r} data_offset {doff} != {sm['data_offset']}")
            mm = np.memmap(sp, dtype=np.uint8, mode="r")
            for ps, pe, pn in pad_spans:
                if np.any(mm[ps:pe]):
                    _refuse("meta.shards", f"non-zero pad bytes in {sm['file']!r} ({pn})")
            self._shard_mmaps.append(mm)
            self._shard_st_headers.append(st_hdr)
            self._shard_data_offsets.append(doff)

    def _read_safetensors_header(self, sp: str, sz: int, label: str):
        if sz < 8 or sz % SHARD_ALIGN_V2 != 0:
            _refuse("meta.shards", f"shard {label!r} size {sz} invalid")
        with open(sp, "rb") as sf:
            (hlen,) = struct.unpack("<Q", sf.read(8))
            if hlen == 0 or 8 + hlen > sz:
                _refuse("meta.shards", f"shard {label!r} invalid header len {hlen}")
            doff = 8 + hlen
            if doff % ALIGN_V2 != 0:
                _refuse("meta.shards", f"shard {label!r} data_offset {doff} not {ALIGN_V2}-aligned")
            raw = sf.read(hlen)
        try:
            st_hdr = json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs_no_dup, parse_constant=_bad_constant)
        except (UnicodeDecodeError, ValueError) as e:
            _refuse("meta.shards", f"shard {label!r} bad safetensors JSON: {e}")
        smeta = st_hdr.get("__metadata__") if isinstance(st_hdr, dict) else None
        if type(smeta) is not dict or smeta.get("format") != "fitq" or smeta.get("tile_order") != TILE_ORDER_V2:
            _refuse("meta.shards", f"shard {label!r} missing FITQ 2.0 __metadata__")
        data_len = sz - doff
        spans, pad_spans = [], []
        for k, v in st_hdr.items():
            if k == "__metadata__":
                continue
            if type(v) is not dict:
                _refuse("meta.shards", f"shard {label!r} entry {k!r} not object")
            dt, sh, offs = v.get("dtype"), v.get("shape"), v.get("data_offsets")
            if dt not in DTYPES or type(sh) is not list or not all(_is_int(x) and x >= 0 for x in sh):
                _refuse("meta.shards", f"shard {label!r} entry {k!r} bad dtype/shape")
            if (
                type(offs) is not list or len(offs) != 2 or not (_is_int(offs[0]) and _is_int(offs[1]))
                or not (0 <= offs[0] <= offs[1] <= data_len)
            ):
                _refuse("meta.shards", f"shard {label!r} entry {k!r} bad data_offsets")
            nb = offs[1] - offs[0]
            if nb != math.prod(sh) * DTYPES[dt][0]:
                _refuse("meta.shards", f"shard {label!r} entry {k!r} byte span mismatch")
            if _is_pad_st_name(k):
                if dt != "U8" or len(sh) != 1:
                    _refuse("meta.shards", f"shard {label!r} pad tensor {k!r} must be 1D U8")
                pad_spans.append((doff + offs[0], doff + offs[1], k))
            elif (nb >= ALIGN_V2 or k.endswith(_ALIGNED_PART_SUFFIXES)) and (offs[0] % ALIGN_V2 != 0):
                _refuse("meta.shards", f"shard {label!r} tensor {k!r} offset {offs[0]} not {ALIGN_V2}-aligned")
            spans.append((offs[0], offs[1], k))
        spans.sort()
        pos = 0
        for s0, s1, k in spans:
            if s0 != pos:
                _refuse("meta.shards", f"shard {label!r} tensor {k!r} non-contiguous offset {s0} != {pos}")
            pos = s1
        if pos != data_len:
            _refuse("meta.shards", f"shard {label!r} ends at {pos} != {data_len}")
        return doff, st_hdr, pad_spans

    @staticmethod
    def _part_spec(name: str, rec: dict, pn: str) -> tuple[str, str, list[int], int]:
        kind, shape = rec["kind"], rec["shape"]
        if kind == "exact" and pn == "data":
            return name, rec["dtype"], list(shape), math.prod(shape) * DTYPES[rec["dtype"]][0]
        if kind == "signs" and pn == "bits":
            nw = (rec["n"] + 31) // 32
            return f"{name}.signs", "U32", [nw], 4 * nw
        if kind == "packed":
            N, K = shape
            if pn == "streams":
                ct = CODE_TYPES_V2[rec["code"]]
                return f"{name}.streams", "U32", [K // 16, N // 16, ct.W], (K // 16) * (N // 16) * ct.W * 4
            if pn == "s_row":
                return f"{name}.s_row", "F32", [N], 4 * N
            if pn == "out_signs":
                nw = (N + 31) // 32
                return f"{name}.out_signs", "U32", [nw], 4 * nw
        if kind == "plain8":
            N, K = shape
            if pn == "u8":
                return f"{name}.q", "U8", [N, K], N * K
            if pn == "s_row":
                return f"{name}.s_row", "F32", [N], 4 * N
            if pn == "out_signs":
                nw = (N + 31) // 32
                return f"{name}.out_signs", "U32", [nw], 4 * nw
        if kind == "int8row":
            R, d = shape
            if pn == "u8":
                return f"{name}.q", "U8", [R, d], R * d
            if pn == "scale":
                return f"{name}.scales", "F16", [R], 2 * R
        if kind == "packedrow":
            R, d = shape
            if pn == "streams":
                ct = CODE_TYPES_V2[rec["code"]]
                rw = row_words(d, ct)
                return f"{name}.streams", "U32", [R, rw], 4 * R * rw
            if pn == "scale":
                return f"{name}.scales", "F16", [R], 2 * R
        _refuse(f"tensors[{name!r}].parts[{pn!r}]", f"unknown v2 part for kind {kind!r}")
        raise AssertionError("unreachable")

    @staticmethod
    def _expected_parts(rec: dict) -> set[str]:
        kind = rec["kind"]
        if kind == "packed":
            p = {"streams", "s_row"}
            if rec["rot_out"] > 1:
                p.add("out_signs")
            return p
        if kind == "plain8":
            p = {"u8", "s_row"}
            if rec["rot_out"] > 1:
                p.add("out_signs")
            return p
        if kind == "int8row":
            return {"scale", "u8"}
        if kind == "packedrow":
            return {"scale", "streams"}
        if kind == "exact":
            return {"data"}
        return {"bits"}

    def _check_record(self, name: str, rec: dict, *, need) -> None:
        f = f"tensors[{name!r}]"
        if type(rec) is not dict:
            _refuse(f, "not an object")
        for k in COMMON_KEYS:
            if k not in rec:
                _refuse(f, f"missing key {k!r}")
        kind = rec["kind"]
        if type(kind) is not str:
            _refuse(f + ".kind", f"not a string: {kind!r}")
        if kind not in KIND_KEYS_V2:
            if need is None or need(name, rec):
                _refuse(f + ".kind", f"unknown kind {kind!r}")
            self.skipped[name] = f"unknown kind {kind!r}"
            return
        want = COMMON_KEYS | {"shard"} | KIND_KEYS_V2[kind]
        if not want <= set(rec):
            _refuse(f, f"missing keys {sorted(want - set(rec))}")
        if set(rec) != want:
            extra = sorted(set(rec) - want)[0]
            if need is None or need(name, rec):
                _refuse(f + f".{extra}", f"unknown key for kind {kind!r}")
            self.skipped[name] = f"unknown key {extra!r}"
            return
        if kind == "packed" and rec["tile_order"] != TILE_ORDER_V2:
            _refuse(f + ".tile_order", f"{rec['tile_order']!r} != {TILE_ORDER_V2!r}")
        if "code" in rec:
            code = rec["code"]
            if type(code) is not str:
                _refuse(f + ".code", f"not a string: {code!r}")
            if code in LEGACY_V1_CODES:
                _refuse(f + ".code", f"legacy FITQ 1.0 code {code!r} is illegal in container v2")
            if code not in CODE_TYPES_V2:
                if need is None or need(name, rec):
                    _refuse(f + ".code", f"unknown v2 code {code!r}")
                self.skipped[name] = f"unknown code {code!r}"
                return
            u = rec["unit"]
            if type(u) is not float or not (math.isfinite(u) and u > 0) or float(F32(u)) != u:
                _refuse(f + ".unit", f"invalid fp32 unit {u!r}")
        if kind == "exact" and rec["dtype"] not in DTYPES:
            if need is None or need(name, rec):
                _refuse(f + ".dtype", f"unknown dtype {rec['dtype']!r}")
            self.skipped[name] = f"unknown dtype {rec['dtype']!r}"
            return
        shape = rec["shape"]
        if kind in MATRIX_KINDS:
            if len(shape) != 2 or min(shape) < 16 or shape[0] % 16 or shape[1] % 16:
                _refuse(f + ".shape", f"must be [N, K] multiples of 16, got {shape}")
            N, K = shape
            for side, dim in (("rot_in", K), ("rot_out", N)):
                b = rec[side]
                if not _is_pow2(b) or dim % b:
                    _refuse(f + f".{side}", f"{b} must be power of 2 dividing {dim}")
            si = rec["sign_in"]
            if (si is None) != (rec["rot_in"] == 1):
                _refuse(f + ".sign_in", f"{si!r} inconsistent with rot_in={rec['rot_in']}")
            if si is not None:
                srec = self.tensors.get(si)
                if type(srec) is not dict or srec.get("kind") != "signs":
                    _refuse(f + ".sign_in", f"{si!r} is not a signs record")
                if srec.get("n") != K or srec.get("block") != rec["rot_in"]:
                    _refuse(f + ".sign_in", f"sign record mismatch for {si!r}")
        elif kind == "packedrow":
            R, d = shape
            if R < 1 or d < 32 or d % 32:
                _refuse(f + ".shape", f"packedrow invalid shape {shape}")
            ct = CODE_TYPES_V2[rec["code"]]
            if ct.V == 16 and d % 64:
                _refuse(f + ".shape", f"V=16 packedrow requires d % 64 == 0, got {d}")
        want_parts = self._expected_parts(rec)
        if set(rec["parts"]) != want_parts:
            _refuse(f + ".parts", f"{sorted(rec['parts'])} != {sorted(want_parts)}")
        for pn in sorted(want_parts):
            wnm, _, _, _ = self._part_spec(name, rec, pn)
            if rec["parts"][pn] != wnm:
                _refuse(f + f".parts[{pn!r}]", f"{rec['parts'][pn]!r} != {wnm!r}")

    def _check_safetensors_layout(self) -> None:
        per_shard_keys = [set() for _ in range(len(self.shards))]
        expected_wm: dict[str, str] = {}
        for name in sorted(self.tensors):
            rec = self.tensors[name]
            si = rec["shard"]
            st_hdr = self._shard_st_headers[si]
            doff = self._shard_data_offsets[si]
            fname = self.shards[si]["file"]
            locs: dict[str, tuple[int, int]] = {}
            for pn, st_name in sorted(rec["parts"].items()):
                if st_name not in st_hdr or _is_pad_st_name(st_name):
                    _refuse(f"tensors[{name!r}].parts[{pn!r}]", f"missing {st_name!r} in {fname!r}")
                ent = st_hdr[st_name]
                s0, s1 = ent["data_offsets"]
                nb = s1 - s0
                if name not in self.skipped:
                    wnm, wdt, wsh, wnb = self._part_spec(name, rec, pn)
                    if st_name != wnm or ent["dtype"] != wdt or ent["shape"] != wsh or nb != wnb:
                        _refuse(f"tensors[{name!r}].parts[{pn!r}]", f"shard mismatch for {st_name!r}")
                if st_name in expected_wm:
                    _refuse(f"tensors[{name!r}].parts[{pn!r}]", f"duplicate safetensors name {st_name!r}")
                locs[pn] = (doff + s0, nb)
                per_shard_keys[si].add(st_name)
                expected_wm[st_name] = fname
            self._part_locs[name] = locs
        for si, (sm, st_hdr) in enumerate(zip(self.shards, self._shard_st_headers)):
            actual = {k for k in st_hdr if k != "__metadata__" and not _is_pad_st_name(k)}
            if actual != per_shard_keys[si]:
                _refuse("meta.shards", f"shard {sm['file']!r} has unlisted keys")
        idx_p = os.path.join(self.folder, _index_name_for_shards(self.shards))
        if not os.path.isfile(idx_p):
            _refuse("index", f"missing {_index_name_for_shards(self.shards)!r}")
        with open(idx_p, encoding="utf-8") as fi:
            idx_doc = json.load(fi)
        if type(idx_doc) is not dict or idx_doc.get("weight_map") != expected_wm:
            _refuse("index", "safetensors index weight_map mismatch")

    def _check_integrity(self, *, verify_hashes: bool) -> None:
        meta = self.meta
        for forbidden in ("sizes", "stats"):
            if forbidden in meta:
                _refuse(f"meta.{forbidden}", "forbidden in FITQ 2.0 manifest")
        for k in ("tensor_sha256", "weights_sha256", "signature"):
            if k not in meta:
                _refuse(f"meta.{k}", "missing integrity key")
        ts = meta["tensor_sha256"]
        if type(ts) is not dict or set(ts) != set(self.tensors):
            _refuse("meta.tensor_sha256", "keys do not match tensors")
        s = self.manifest_bytes.decode("latin-1")
        top = _object_spans(s, _ws(s, 0))
        msp = _object_spans(s, top["meta"][0])
        a, b = msp["signature"]
        if not re.fullmatch(r'"[0-9a-f]{64}"', s[a:b]):
            _refuse("meta.signature", "must be 64 lowercase hex digits")
        got_sig = hashlib.sha256(self.manifest_bytes[:a + 1] + b"0" * 64 + self.manifest_bytes[b - 1:]).hexdigest()
        if meta["signature"] != got_sig:
            _refuse("meta.signature", f"{meta['signature']!r} != {got_sig!r}")
        self.weights_sha256 = logical_weights_sha256_v2(ts, self.tensors)
        if meta["weights_sha256"] != self.weights_sha256:
            _refuse("meta.weights_sha256", f"{meta['weights_sha256']!r} != {self.weights_sha256!r}")
        if not verify_hashes:
            return
        for sm in self.shards:
            got_s = _sha256_file(os.path.join(self.folder, sm["file"]))
            if got_s != sm["sha256"]:
                _refuse(f"meta.shards[{sm['file']!r}].sha256", f"{sm['sha256']!r} != {got_s!r}")
        for name in sorted(self.tensors):
            h = hashlib.sha256()
            for pn in sorted(self.tensors[name]["parts"]):
                arr = self.part_bytes(name, pn)
                for i in range(0, arr.size, 1 << 26):
                    h.update(arr[i:i + (1 << 26)].data)
            if ts[name] != h.hexdigest():
                _refuse(f"meta.tensor_sha256[{name!r}]", f"{ts[name]!r} != {h.hexdigest()!r}")

    def _check_source_files(self, *, verify_hashes: bool) -> None:
        sf = self.meta.get("source_files")
        if sf is None:
            return
        if type(sf) is not dict:
            _refuse("meta.source_files", "not an object")
        for fn, ent in sorted(sf.items()):
            p = os.path.join(self.folder, fn)
            if not os.path.isfile(p) or os.path.getsize(p) != ent["bytes"]:
                _refuse(f"meta.source_files[{fn!r}]", "missing or byte length mismatch")
            if verify_hashes and _sha256_file(p) != ent["sha256"]:
                _refuse(f"meta.source_files[{fn!r}]", "sha256 mismatch")
        self.source_files = sf

    def _check_values(self, name: str, rec: dict) -> None:
        f = f"tensors[{name!r}]"
        if "s_row" in rec["parts"]:
            u = self.part_bytes(name, "s_row").view("<u4")
            exp = (u >> U32(23)) & U32(0xFF)
            if np.any(exp == 0xFF) or np.any(exp == 0):
                _refuse(f + ".parts['s_row']", "non-finite, zero, or subnormal fp32 row scale")
        if "scale" in rec["parts"]:
            b = self.part_bytes(name, "scale").view("<u2")
            if np.any((b & 0x7C00) == 0x7C00) or np.any((b & 0x7FFF) == 0):
                _refuse(f + ".parts['scale']", "non-finite or zero fp16 row scale")
        for pn in ("out_signs", "bits"):
            if pn in rec["parts"]:
                n = rec["shape"][0]
                if n % 32 and int(self.part_bytes(name, pn)[-4:].view("<u4")[0]) >> (n % 32):
                    _refuse(f + f".parts[{pn!r}]", "non-zero unused sign bits")
        if rec["kind"] == "packedrow":
            ct, (R, d) = CODE_TYPES_V2[rec["code"]], rec["shape"]
            nfull, r = divmod(d, 256)
            if r:
                tail = self.part_bytes(name, "streams").view("<u4").reshape(R, row_words(d, ct))[:, ct.W * nfull:]
                if not check_ring_pad_bits(tail, r, ct):
                    _refuse(f + ".parts['streams']", "non-zero pad bits in packedrow tail")
        if rec["kind"] == "exact" and rec["dtype"] == "BOOL" and np.any(self.part_bytes(name, "data") > 1):
            _refuse(f + ".parts['data']", "BOOL byte outside {0, 1}")

    def part_bytes(self, name: str, pn: str) -> np.ndarray:
        rec = self.tensors[name]
        off, nb = self._part_locs[name][pn]
        return self._shard_mmaps[rec["shard"]][off:off + nb]

    def get_sign_words(self, sname: str) -> np.ndarray:
        return np.array(self.part_bytes(sname, "bits").view("<u4"), copy=True)

    def get_sign_bits(self, sname: str) -> np.ndarray:
        return sign_bits_np(self.part_bytes(sname, "bits"), self.tensors[sname]["n"])

    def decode_numpy(self, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Decode any tensor to ``(stored, rotated_f32, orig_f32)`` using pure NumPy."""
        rec = self.tensors[name]
        kind, shape = rec["kind"], rec["shape"]
        if kind == "exact":
            a = np.array(self.part_bytes(name, "data").view(DTYPES[rec["dtype"]][1]).reshape(shape), copy=True)
            v = exact_to_f32_np(rec["dtype"], a).reshape(shape)
            return a, v, v
        if kind == "signs":
            s = self.get_sign_bits(name)
            v = np.where(s, F32(-1.0), F32(1.0))
            return s, v, v
        R, d = shape
        if kind in MATRIX_KINDS:
            srow = self.part_bytes(name, "s_row").view("<f4").astype(F32)
            sig_in = self.get_sign_bits(rec["sign_in"]) if rec["sign_in"] is not None else None
            sig_out = sign_bits_np(self.part_bytes(name, "out_signs"), R) if rec["rot_out"] > 1 else None
            if kind == "packed":
                ct = CODE_TYPES_V2[rec["code"]]
                streams = self.part_bytes(name, "streams").view("<u4").reshape(d // 16, R // 16, ct.W)
                q = decode_packed_matrix_np(streams, R, d, ct)
                rot = q_to_weight_np(q, ct, rec["unit"], srow)
            else:
                q = np.array(self.part_bytes(name, "u8").reshape(R, d), copy=True)
                rot = srow[:, None] * (q.astype(F32) - F32(128.0))
            return q, rot, unrotate_np(rot, sig_in, rec["rot_in"], sig_out, rec["rot_out"])
        scale = np.ascontiguousarray(self.part_bytes(name, "scale").view("<u2"), dtype="<u2").view("<f2").astype(F32)
        if kind == "int8row":
            q = np.array(self.part_bytes(name, "u8").reshape(R, d), copy=True)
            v = scale[:, None] * (q.astype(F32) - F32(128.0))
            return q, v, v
        ct = CODE_TYPES_V2[rec["code"]]
        streams = self.part_bytes(name, "streams").view("<u4").reshape(R, row_words(d, ct))
        q = decode_packedrow_np(streams, d, ct)
        v = q_to_weight_np(q, ct, rec["unit"], scale)
        return q, v, v

    def summary_info(self) -> dict[str, Any]:
        counts: dict[str, int] = {}
        for rec in self.tensors.values():
            key = rec["kind"] + (f"/{rec['code']}" if "code" in rec else "")
            counts[key] = counts.get(key, 0) + 1
        return {
            "version": self.version,
            "snapshot": self.snapshot,
            "tile_order": self.tile_order,
            "a8_block_size": self.a8_block_size,
            "shards": len(self.shards),
            "tensors": len(self.tensors),
            "weights_sha256": self.weights_sha256,
            "kinds": counts,
        }

    # ---- MLX module constructors (Apple Silicon runtime) ----

    def build_linear(self, name: str, *, use_a8: bool | None = None, bias: Any = None) -> "FITQ2Linear":
        """Instantiate a drop-in ``FITQ2Linear`` MLX module for a ``packed`` or ``plain8`` matrix tensor."""
        import mlx.core as mx

        rec = self.tensors[name]
        kind = rec["kind"]
        if kind not in MATRIX_KINDS:
            raise ValueError(f"{name!r} is kind={kind!r}, expected 'packed' or 'plain8'")
        N, K = rec["shape"]
        s_row = mx.array(np.array(self.part_bytes(name, "s_row").view("<f4"), copy=True), dtype=mx.float32)
        in_sign_words = (
            mx.array(self.get_sign_words(rec["sign_in"]), dtype=mx.uint32)
            if rec["sign_in"] is not None else None
        )
        out_sign_words = (
            mx.array(np.array(self.part_bytes(name, "out_signs").view("<u4"), copy=True), dtype=mx.uint32)
            if rec["rot_out"] > 1 else None
        )
        a8_bs = self.a8_block_size
        if use_a8 is None:
            use_a8 = a8_bs is not None
        if kind == "packed":
            ct = CODE_TYPES_V2[rec["code"]]
            streams_np = np.array(
                self.part_bytes(name, "streams").view("<u4").reshape(K // 16, N // 16, ct.W),
                copy=True,
            )
            return FITQ2Linear(
                out_features=N,
                in_features=K,
                kind="packed",
                code=rec["code"],
                unit=float(rec["unit"]),
                s_row=s_row,
                streams=mx.array(streams_np, dtype=mx.uint32),
                rot_in=int(rec["rot_in"]),
                rot_out=int(rec["rot_out"]),
                in_sign_words=in_sign_words,
                out_sign_words=out_sign_words,
                a8_block_size=int(a8_bs or 128),
                use_a8=bool(use_a8),
                bias=bias,
            )
        q_u8 = mx.array(np.array(self.part_bytes(name, "u8").reshape(N, K), copy=True), dtype=mx.uint8)
        return FITQ2Linear(
            out_features=N,
            in_features=K,
            kind="plain8",
            code=None,
            unit=1.0,
            s_row=s_row,
            plain8_q=q_u8,
            rot_in=int(rec["rot_in"]),
            rot_out=int(rec["rot_out"]),
            in_sign_words=in_sign_words,
            out_sign_words=out_sign_words,
            a8_block_size=int(a8_bs or 128),
            use_a8=bool(use_a8),
            bias=bias,
        )

    def build_embedding(self, name: str) -> "FITQ2Embedding":
        """Instantiate a ``FITQ2Embedding`` MLX module for an ``int8row``, ``packedrow``, or ``exact`` table."""
        rec = self.tensors[name]
        kind = rec["kind"]
        if kind not in ("int8row", "packedrow", "exact"):
            raise ValueError(f"{name!r} is kind={kind!r}, expected embedding/table kind")
        return FITQ2Embedding(self, name)

    def build_switch_linear(
        self,
        expert_tensor_names: list[str],
        *,
        use_a8: bool | None = None,
    ) -> "FITQ2SwitchLinear":
        """Instantiate a mixed-code MoE ``FITQ2SwitchLinear`` module from per-expert FITQ 2.0 tensors.

        Supports heterogeneous per-expert `fq` codes (e.g. cold experts at `fq1p5`, mid at `fq3`,
        hot cyber experts at `fq4p5`–`fq5` from `fitq convert --personalize`) bucketed into compact
        code groups (`<= 3` Metal launches per MoE layer under `--max-expert-codes 3`).
        """
        import mlx.core as mx

        if not expert_tensor_names:
            raise ValueError("expert_tensor_names must be non-empty")
        first = self.tensors[expert_tensor_names[0]]
        N, K = int(first["shape"][0]), int(first["shape"][1])
        rot_in = int(first["rot_in"])
        rot_out = int(first["rot_out"])
        sign_in_name = first["sign_in"]
        in_sign_words = mx.array(self.get_sign_words(sign_in_name), dtype=mx.uint32) if sign_in_name else None
        a8_bs = int(self.a8_block_size or 128)
        if use_a8 is None:
            use_a8 = self.a8_block_size is not None

        experts_spec = []
        for idx, tname in enumerate(expert_tensor_names):
            rec = self.tensors[tname]
            if rec["kind"] != "packed":
                raise ValueError(f"FITQ2SwitchLinear expects kind='packed', got {rec['kind']!r} for {tname!r}")
            if rec["shape"] != [N, K] or rec["rot_in"] != rot_in or rec["rot_out"] != rot_out:
                raise ValueError(f"Mismatched shape/rotation on expert {idx} ({tname!r})")
            ct = CODE_TYPES_V2[rec["code"]]
            streams_np = np.array(
                self.part_bytes(tname, "streams").view("<u4").reshape(K // 16, N // 16, ct.W),
                copy=True,
            )
            s_row_np = np.array(self.part_bytes(tname, "s_row").view("<f4"), copy=True)
            out_sw_np = (
                np.array(self.part_bytes(tname, "out_signs").view("<u4"), copy=True)
                if rot_out > 1 else None
            )
            experts_spec.append({
                "code": rec["code"],
                "unit": float(rec["unit"]),
                "streams": streams_np,
                "s_row": s_row_np,
                "out_signs": out_sw_np,
            })

        return FITQ2SwitchLinear(
            num_experts=len(expert_tensor_names),
            out_features=N,
            in_features=K,
            experts_spec=experts_spec,
            rot_in=rot_in,
            rot_out=rot_out,
            in_sign_words=in_sign_words,
            a8_block_size=a8_bs,
            use_a8=bool(use_a8),
        )


# ---- MLX Runtime Modules (lazy-imported so CPU-only Linux hosts never require mlx) ----

class FITQ2Linear:
    """Drop-in FITQ 2.0 linear projection for Apple Silicon MLX.

    - Decode (M <= 8) on Metal: fused 3-kernel path (`rot128_a8` -> `gemv_a8` -> `unrot128_out`),
      reading packed `streams` once from unified memory with zero `[N, K]` weight materialization.
    - Prefill (M > 8) on Metal: single-kernel Metal weight decode -> MLX `mx.matmul` (`simdgroup_matrix`).
    - Kill switch `NUEMAC_FITQ2_METAL=0`: falls back cleanly to exact NumPy decode + MLX matmul.
    """

    def __init__(
        self,
        *,
        out_features: int,
        in_features: int,
        kind: str,
        code: str | None,
        unit: float,
        s_row: Any,
        streams: Any = None,
        plain8_q: Any = None,
        rot_in: int = 1,
        rot_out: int = 1,
        in_sign_words: Any = None,
        out_sign_words: Any = None,
        a8_block_size: int = 128,
        use_a8: bool = True,
        bias: Any = None,
    ):
        import mlx.core as mx

        self.out_features = out_features
        self.in_features = in_features
        self.kind = kind
        self.code = code
        self.unit = float(unit)
        self.centre = CODE_TYPES_V2[code].centre if code is not None else 128.0
        self.s_row = s_row
        self.streams = streams
        self.plain8_q = plain8_q
        self.rot_in = int(rot_in)
        self.rot_out = int(rot_out)
        self.in_sign_words = in_sign_words
        self.out_sign_words = out_sign_words
        self.a8_block_size = int(a8_block_size)
        self.use_a8 = bool(use_a8)
        self.bias = bias
        self._in_sign_f32 = (
            self._unpack_signs_mlx(in_sign_words, in_features, mx) if in_sign_words is not None else None
        )
        self._out_sign_f32 = (
            self._unpack_signs_mlx(out_sign_words, out_features, mx) if out_sign_words is not None else None
        )

    @staticmethod
    def _unpack_signs_mlx(sign_words, n: int, mx):
        w_np = np.asarray(sign_words, dtype=np.uint32)
        bits = sign_bits_np(w_np, n)
        return mx.array(np.where(bits, -1.0, 1.0).astype(np.float32), dtype=mx.float32)

    def _rotate_in(self, x2d, mx, fk):
        if self.rot_in <= 1:
            return x2d.astype(mx.float32)
        x_s = x2d.astype(mx.float32) * self._in_sign_f32[None, :]
        return fk.fitq2_fwht_mlx(x_s, self.rot_in)

    def _unrotate_out(self, y_rot, mx, fk, use_metal: bool):
        if self.rot_out <= 1:
            return y_rot
        if use_metal and self.rot_out == 128 and self.out_sign_words is not None:
            return fk.fitq2_unrot128_out_metal(y_rot, self.out_sign_words)
        return fk.fitq2_fwht_mlx(y_rot, self.rot_out) * self._out_sign_f32[None, :]

    def _decode_weight_rot(self, mx, fk, use_metal: bool, out_dtype=None):
        if out_dtype is None:
            out_dtype = mx.float32
        if self.kind == "plain8":
            return (self.plain8_q.astype(mx.float32) - mx.array(128.0, dtype=mx.float32)) * self.s_row[:, None]
        if use_metal:
            return fk.fitq2_decode_weight_metal(self.streams, self.s_row, self.code, self.unit, out_dtype=out_dtype)
        # Fallback path when NUEMAC_FITQ2_METAL=0
        ct = CODE_TYPES_V2[self.code]
        q_np = decode_packed_matrix_np(np.asarray(self.streams, dtype=np.uint32), self.out_features, self.in_features, ct)
        w_np = q_to_weight_np(q_np, ct, self.unit, np.asarray(self.s_row, dtype=np.float32))
        return mx.array(w_np, dtype=out_dtype)

    def __call__(self, x):
        import mlx.core as mx
        from nuekernels import fitq2 as fk

        orig_dtype = x.dtype
        orig_shape = x.shape
        x2d = x.reshape(-1, self.in_features)
        M = int(x2d.shape[0])
        use_metal = fk.metal_enabled()

        if self.kind == "packed" and use_metal and M <= 8:
            if self.use_a8:
                if self.rot_in == 128 and self.a8_block_size == 128 and self.in_sign_words is not None:
                    x_q, x_scale, x_bsum = fk.fitq2_rot128_a8_metal(x2d, self.in_sign_words)
                else:
                    x_rot = self._rotate_in(x2d, mx, fk)
                    x_q, x_scale, x_bsum = fk.fitq2_a8_quantize_mlx(x_rot, self.a8_block_size)
                y_rot = fk.fitq2_gemv_a8_metal(
                    self.streams, self.s_row, x_q, x_scale, x_bsum,
                    self.code, self.unit, a8_block_size=self.a8_block_size,
                )
            else:
                x_rot = self._rotate_in(x2d, mx, fk)
                y_rot = fk.fitq2_gemv_fp_metal(self.streams, self.s_row, x_rot, self.code, self.unit)
        else:
            # Prefill (M > 8), plain8, or NUEMAC_FITQ2_METAL=0 fallback
            if self.use_a8:
                if use_metal and self.rot_in == 128 and self.a8_block_size == 128 and self.in_sign_words is not None:
                    x_q, x_scale, x_bsum = fk.fitq2_rot128_a8_metal(x2d, self.in_sign_words)
                else:
                    x_rot = self._rotate_in(x2d, mx, fk)
                    x_q, x_scale, x_bsum = fk.fitq2_a8_quantize_mlx(x_rot, self.a8_block_size)
                # Exact dequantized A8 activation matrix x_deq = x_q * x_scale (identical algebra to factored-centre!)
                nb = self.in_features // self.a8_block_size
                x_eff = (x_q.astype(mx.float32).reshape(M, nb, self.a8_block_size) * x_scale[:, :, None]).reshape(
                    M, self.in_features
                )
            else:
                x_eff = self._rotate_in(x2d, mx, fk)
            w_rot = self._decode_weight_rot(mx, fk, use_metal=use_metal, out_dtype=mx.float32)
            y_rot = mx.matmul(x_eff, w_rot.T)

        y = self._unrotate_out(y_rot, mx, fk, use_metal=use_metal)
        if self.bias is not None:
            y = y + self.bias.astype(mx.float32)
        y = y.reshape(*orig_shape[:-1], self.out_features)
        return y.astype(orig_dtype) if orig_dtype in (mx.float16, mx.bfloat16, mx.float32) else y


class FITQ2Embedding:
    """Lazy row-indexed FITQ 2.0 embedding table supporting int8row, packedrow, and exact storage."""

    def __init__(self, ckpt: FITQ2Checkpoint, name: str):
        self.ckpt = ckpt
        self.name = name
        self.rec = ckpt.tensors[name]
        self.kind = self.rec["kind"]
        self.num_embeddings, self.embedding_dim = int(self.rec["shape"][0]), int(self.rec["shape"][1])
        self._scale = (
            np.ascontiguousarray(ckpt.part_bytes(name, "scale").view("<u2"), dtype="<u2").view("<f2").astype(F32)
            if self.kind in TABLE_KINDS else None
        )
        if self.kind == "packedrow":
            self._ct = CODE_TYPES_V2[self.rec["code"]]
            self._rw = row_words(self.embedding_dim, self._ct)
            self._unit = float(self.rec["unit"])
        else:
            self._ct = None
            self._rw = 0
            self._unit = 1.0

    def lookup_numpy(self, indices: np.ndarray) -> np.ndarray:
        idx = np.asarray(indices, dtype=np.int64)
        flat = idx.reshape(-1)
        if self.kind == "int8row":
            q = self.ckpt.part_bytes(self.name, "u8").reshape(self.num_embeddings, self.embedding_dim)[flat]
            out = self._scale[flat, None] * (q.astype(F32) - F32(128.0))
        elif self.kind == "packedrow":
            w = self.ckpt.part_bytes(self.name, "streams").view("<u4").reshape(self.num_embeddings, self._rw)[flat]
            q = decode_packedrow_np(w, self.embedding_dim, self._ct)
            out = q_to_weight_np(q, self._ct, self._unit, self._scale[flat])
        else:
            raw = self.ckpt.part_bytes(self.name, "data").view(DTYPES[self.rec["dtype"]][1]).reshape(
                self.num_embeddings, self.embedding_dim
            )[flat]
            out = exact_to_f32_np(self.rec["dtype"], raw)
        return out.reshape(*idx.shape, self.embedding_dim)

    def __call__(self, indices):
        import mlx.core as mx

        idx_np = np.asarray(indices, dtype=np.int64)
        return mx.array(self.lookup_numpy(idx_np), dtype=mx.float32)


class FITQ2SwitchLinear:
    """Drop-in mixed-code MoE gathered-expert FITQ 2.0 linear projection for Apple Silicon MLX.

    Buckets routed experts by `fq` code (at most 3 code groups under FITQ 2.0 `--max-expert-codes 3`,
    e.g., cold experts at `fq1p5`, mid experts at `fq3`, hot cyber experts at `fq4p5`–`fq5`), rotates &
    A8-quantizes `x` ONCE per token, and launches ONE Metal gather-GEMV kernel per active code group.
    """

    def __init__(
        self,
        *,
        num_experts: int,
        out_features: int,
        in_features: int,
        experts_spec: list[dict[str, Any]],
        rot_in: int = 1,
        rot_out: int = 1,
        in_sign_words: Any = None,
        a8_block_size: int = 128,
        use_a8: bool = True,
    ):
        import mlx.core as mx

        self.num_experts = int(num_experts)
        self.out_features = int(out_features)
        self.in_features = int(in_features)
        self.rot_in = int(rot_in)
        self.rot_out = int(rot_out)
        self.in_sign_words = in_sign_words
        self.a8_block_size = int(a8_block_size)
        self.use_a8 = bool(use_a8)
        self._in_sign_f32 = (
            FITQ2Linear._unpack_signs_mlx(in_sign_words, in_features, mx) if in_sign_words is not None else None
        )

        # Bucket experts by fq code for compact single-launch dispatch per code group
        buckets: dict[str, list[int]] = {}
        for g_idx, sp in enumerate(experts_spec):
            buckets.setdefault(sp["code"], []).append(g_idx)

        self.code_groups: list[dict[str, Any]] = []
        self._expert_to_group = np.empty(self.num_experts, dtype=np.int32)
        self._expert_to_local = np.empty(self.num_experts, dtype=np.int32)

        for gid, (code, member_ids) in enumerate(sorted(buckets.items())):
            streams_arr = np.stack([experts_spec[i]["streams"] for i in member_ids], axis=0)
            s_row_arr = np.stack([experts_spec[i]["s_row"] for i in member_ids], axis=0)
            units_arr = np.array([experts_spec[i]["unit"] for i in member_ids], dtype=np.float32)
            out_sw_list = [experts_spec[i]["out_signs"] for i in member_ids]
            has_out_signs = rot_out > 1 and all(x is not None for x in out_sw_list)
            out_sw_mx = mx.array(np.stack(out_sw_list, axis=0), dtype=mx.uint32) if has_out_signs else None
            out_sign_f32_mx = (
                mx.array(
                    np.stack([np.where(sign_bits_np(x, out_features), -1.0, 1.0).astype(np.float32) for x in out_sw_list], axis=0),
                    dtype=mx.float32,
                )
                if has_out_signs else None
            )
            for loc_i, g_idx in enumerate(member_ids):
                self._expert_to_group[g_idx] = gid
                self._expert_to_local[g_idx] = loc_i
            self.code_groups.append({
                "code": code,
                "streams": mx.array(streams_arr, dtype=mx.uint32),
                "s_row": mx.array(s_row_arr, dtype=mx.float32),
                "units": mx.array(units_arr, dtype=mx.float32),
                "out_signs": out_sw_mx,
                "out_sign_f32": out_sign_f32_mx,
                "streams_np": streams_arr,
                "s_row_np": s_row_arr,
                "units_np": units_arr,
            })

    def __call__(self, x, indices, sorted_indices: bool = False):
        """Run routed MoE projection on `x` with `indices`.

        Supports both:
          - Shared-input broadcast (e.g., `w1` / `gate_up`): `x` has `M` rows and `indices`
            has `M * top_k` expert IDs (`indices.size == M * top_k`), rotating/quantizing `x` ONCE per token.
          - Per-slot 1-to-1 (e.g., `w2` / `down` after activation): `x` has `S` rows matching
            `indices.size == S` (1 activation vector per routed expert slot).
        """
        del sorted_indices
        import mlx.core as mx
        from nuekernels import fitq2 as fk

        orig_dtype = x.dtype
        x2d = x.reshape(-1, self.in_features)
        M = int(x2d.shape[0])
        idx_arr = np.asarray(indices, dtype=np.int32)
        total_slots = int(idx_arr.size)
        if M == 0 or total_slots == 0:
            return mx.zeros((*idx_arr.shape, self.out_features), dtype=orig_dtype)
        if total_slots == M:
            # Per-slot 1-to-1 (e.g. w2 / down_proj): each row of x maps to its own expert slot
            per_slot = True
            flat_experts = idx_arr.reshape(-1)
            flat_tokens = np.arange(M, dtype=np.uint32)
            out_shape = (*x.shape[:-1], self.out_features)
        else:
            per_slot = False
            if total_slots % M != 0:
                raise ValueError(f"FITQ2SwitchLinear shape mismatch: x rows={M}, indices.size={total_slots}")
            top_k = total_slots // M
            flat_experts = idx_arr.reshape(-1)
            flat_tokens = np.repeat(np.arange(M, dtype=np.uint32), top_k)
            out_shape = (*x.shape[:-1], top_k, self.out_features) if x.ndim >= 2 and x.shape[-2] != 1 else (*idx_arr.shape, 1, self.out_features)
            if x.ndim == idx_arr.ndim + 1 and x.shape[:-1] == idx_arr.shape:
                out_shape = (*idx_arr.shape, self.out_features)
            elif x.ndim == idx_arr.ndim:
                out_shape = (*x.shape[:-1], top_k, self.out_features)
            elif x.ndim == idx_arr.ndim + 2 and x.shape[-2] == 1 and x.shape[-3] == 1:
                # SwitchClampedReLU2MLP convention: x [B, T, 1, 1, K], indices [B, T, top_k] -> [B, T, top_k, 1, N]
                out_shape = (*idx_arr.shape, 1, self.out_features)
        use_metal = fk.metal_enabled()

        # Rotate (+ A8 quantize) input ONCE across all tokens/slots!
        if self.use_a8:
            if use_metal and self.rot_in == 128 and self.a8_block_size == 128 and self.in_sign_words is not None:
                x_q, x_scale, x_bsum = fk.fitq2_rot128_a8_metal(x2d, self.in_sign_words)
            else:
                x_rot = x2d.astype(mx.float32) if self.rot_in <= 1 else fk.fitq2_fwht_mlx(
                    x2d.astype(mx.float32) * self._in_sign_f32[None, :], self.rot_in
                )
                x_q, x_scale, x_bsum = fk.fitq2_a8_quantize_mlx(x_rot, self.a8_block_size)
            weighted_sum_a = mx.sum(x_scale.astype(mx.float32) * x_bsum.astype(mx.float32), axis=-1)
        else:
            x_rot = x2d.astype(mx.float32) if self.rot_in <= 1 else fk.fitq2_fwht_mlx(
                x2d.astype(mx.float32) * self._in_sign_f32[None, :], self.rot_in
            )

        slot_groups = self._expert_to_group[flat_experts]
        slot_locals = self._expert_to_local[flat_experts].astype(np.uint32)

        # Single-group fast path avoids scatter copy completely when all active experts share one code group
        out_chunks: list[Any] = []
        slot_order: list[np.ndarray] = []

        for gid, grp in enumerate(self.code_groups):
            mask = np.nonzero(slot_groups == gid)[0]
            if mask.size == 0:
                continue
            tok_ids_np = flat_tokens[mask]
            loc_ids_np = slot_locals[mask]
            if use_metal:
                tok_mx = mx.array(tok_ids_np, dtype=mx.uint32)
                loc_mx = mx.array(loc_ids_np, dtype=mx.uint32)
                if self.use_a8:
                    y_rot = fk.fitq2_gather_gemv_a8_metal(
                        grp["streams"], grp["s_row"], grp["units"],
                        x_q, x_scale, weighted_sum_a, tok_mx, loc_mx,
                        grp["code"], a8_block_size=self.a8_block_size,
                    )
                else:
                    y_rot = fk.fitq2_gather_gemv_fp_metal(
                        grp["streams"], grp["s_row"], grp["units"],
                        x_rot, tok_mx, loc_mx, grp["code"],
                    )
                if self.rot_out == 128 and grp["out_signs"] is not None:
                    y_g = fk.fitq2_unrot128_gather_out_metal(y_rot, grp["out_signs"], loc_mx)
                elif self.rot_out > 1 and grp["out_sign_f32"] is not None:
                    y_g = fk.fitq2_fwht_mlx(y_rot, self.rot_out) * mx.take(grp["out_sign_f32"], loc_mx, axis=0)
                else:
                    y_g = y_rot
            else:
                # NUEMAC_FITQ2_METAL=0 exact fallback
                ct = CODE_TYPES_V2[grp["code"]]
                if self.use_a8:
                    nb = self.in_features // self.a8_block_size
                    x_eff_np = np.asarray(
                        (x_q.astype(mx.float32).reshape(M, nb, self.a8_block_size) * x_scale[:, :, None]).reshape(M, self.in_features),
                        dtype=np.float32,
                    )
                else:
                    x_eff_np = np.asarray(x_rot, dtype=np.float32)
                ys = []
                for m_i, loc_i in zip(tok_ids_np, loc_ids_np):
                    q_np = decode_packed_matrix_np(grp["streams_np"][loc_i], self.out_features, self.in_features, ct)
                    w_np = q_to_weight_np(q_np, ct, float(grp["units_np"][loc_i]), grp["s_row_np"][loc_i])
                    ys.append(x_eff_np[int(m_i)] @ w_np.T)
                y_rot = mx.array(np.stack(ys, axis=0), dtype=mx.float32)
                if self.rot_out > 1 and grp["out_sign_f32"] is not None:
                    y_g = fk.fitq2_fwht_mlx(y_rot, self.rot_out) * mx.take(
                        grp["out_sign_f32"], mx.array(loc_ids_np, dtype=mx.uint32), axis=0
                    )
                else:
                    y_g = y_rot

            out_chunks.append(y_g)
            slot_order.append(mask)

        if len(out_chunks) == 1 and slot_order[0].size == total_slots and np.array_equal(slot_order[0], np.arange(total_slots)):
            y_all = out_chunks[0]
        else:
            cat_y = mx.concatenate(out_chunks, axis=0)
            inv_perm = np.empty(total_slots, dtype=np.int32)
            inv_perm[np.concatenate(slot_order)] = np.arange(total_slots, dtype=np.int32)
            y_all = mx.take(cat_y, mx.array(inv_perm, dtype=mx.int32), axis=0)

        del per_slot
        y_out = y_all.reshape(out_shape)
        return y_out.astype(orig_dtype) if orig_dtype in (mx.float16, mx.bfloat16, mx.float32) else y_out
