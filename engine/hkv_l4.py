# SPDX-License-Identifier: Apache-2.0
# Includes NVMe Direct-I/O L4 concepts derived from HorizonKV (https://github.com/ashhart/HKV), MIT License.
"""HorizonKV (`HKV`) NVMe Direct-I/O L4 Cache Engine for Nuemac v3 (Qwen4 QSA & Mistral 5 DSA).

Replaces full-history GPU KV pinning on sparse-indexer hybrid models with:
  1. Strictly O(1) GPU hot window (`hot_window=512`) + cached decode working set (~10-16 MiB/slot total).
  2. OS page-cache-bypassed NVMe Direct-I/O L4 cold store:
       - macOS Apple Silicon: `fcntl(fd, F_NOCACHE, 1)` (0.00 MiB Unified Buffer Cache growth)
       - Linux: `os.posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED)` after I/O
  3. Per-token symmetric `int8` K/V + `fp16` scales + exact `fp16` indexer keys aligned to each
     family's native sparse-attention indexer:
       - **Qwen4-35B-A3B (`QSAIndexer`, 10 full_attention layers):** `compress_ratio=4`, `G=2`,
         `head_dim=256`, `idx_dim=128`, `block_topk=512` (2,048 tokens).
       - **Mistral-5-Nano-95B (`MistralLarge5Indexer`, 8 NoPE DSA layers):** `compress_ratio=1`,
         `G=1`, `head_dim=256`, `idx_dim=128`, `index_topk=2048` (supports `shared_topk_idx`).
  4. Continuous-batching adapters (`HKVQwen4BatchCache`, `HKVMistral5DSABatchCache`) compatible with
     Nuemac v3's `DecodeBatch` (`merge`/`extend`/`extract`/`filter`) and zero Metal buffer aliasing
     (`mx.take` detached extraction).
  5. Persistent zero-re-prefill cold sessions (`save_hkv_session` / `load_hkv_session`).

Strictly opt-in via `NUEMAC_HKV_L4=1` (default OFF -> zero impact on existing K8V4/DSA production).
"""
from __future__ import annotations

import concurrent.futures
import copy
import fcntl
import json
import logging
import math
import os
import resource
import shutil
import tempfile
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

try:
    import mlx.core as mx
    import mlx.nn as nn

    _HAS_MLX = True
except Exception:  # noqa: BLE001
    mx = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    _HAS_MLX = False

log = logging.getLogger("nuemac.hkv_l4")

_F_NOCACHE = getattr(fcntl, "F_NOCACHE", 48)
_POSIX_FADV_DONTNEED = getattr(os, "POSIX_FADV_DONTNEED", None)
_NOFILE_LOCK = threading.Lock()
_NOFILE_BUMPED = False
_NVME_POOL_LOCK = threading.Lock()
_NVME_POOL: Optional[concurrent.futures.ThreadPoolExecutor] = None
_DEFAULT_IO_WORKERS = 16


@dataclass(frozen=True)
class HKVConfig:
    """Runtime configuration parsed from `NUEMAC_HKV_*` environment variables."""

    enabled: bool = False
    disk_dir: Optional[Path] = None
    hot_window: int = 512
    refresh_interval: int = 4  # Conservative default for white-box security & multi-file recall
    max_fetch_blocks: int = 2560
    io_workers: int = _DEFAULT_IO_WORKERS
    chunk_blocks: int = 32768

    @classmethod
    def from_env(cls, *, default_subdir: str = "nuemac-hkv") -> "HKVConfig":
        enabled = os.environ.get("NUEMAC_HKV_L4", "0").strip().lower() in ("1", "true", "yes", "on")
        raw_dir = os.environ.get("NUEMAC_HKV_DIR", "").strip()
        disk_dir: Optional[Path]
        if raw_dir.lower() in ("ram", "none", "memory"):
            disk_dir = None
        elif raw_dir:
            disk_dir = Path(os.path.expanduser(raw_dir))
        elif enabled:
            disk_dir = Path(tempfile.gettempdir()) / default_subdir
        else:
            disk_dir = None
        return cls(
            enabled=enabled,
            disk_dir=disk_dir,
            hot_window=max(64, int(os.environ.get("NUEMAC_HKV_HOT_WINDOW", "512"))),
            refresh_interval=max(1, int(os.environ.get("NUEMAC_HKV_REFRESH_INTERVAL", "4"))),
            max_fetch_blocks=max(512, int(os.environ.get("NUEMAC_HKV_MAX_FETCH_BLOCKS", "2560"))),
            io_workers=max(1, min(32, int(os.environ.get("NUEMAC_HKV_IO_WORKERS", str(_DEFAULT_IO_WORKERS))))),
            chunk_blocks=max(1024, int(os.environ.get("NUEMAC_HKV_CHUNK_BLOCKS", "32768"))),
        )


def is_hkv_enabled() -> bool:
    return HKVConfig.from_env().enabled


def _get_nvme_pool(max_workers: int = _DEFAULT_IO_WORKERS) -> concurrent.futures.ThreadPoolExecutor:
    global _NVME_POOL
    if _NVME_POOL is None:
        with _NVME_POOL_LOCK:
            if _NVME_POOL is None:
                _NVME_POOL = concurrent.futures.ThreadPoolExecutor(
                    max_workers=max(1, int(max_workers)),
                    thread_name_prefix="nuemac-hkv-io",
                )
    return _NVME_POOL


def _ensure_nofile(min_limit: int = 8192) -> None:
    global _NOFILE_BUMPED
    if _NOFILE_BUMPED:
        return
    with _NOFILE_LOCK:
        if _NOFILE_BUMPED:
            return
        try:
            soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
            target = min(max(soft, min_limit), hard if hard != resource.RLIM_INFINITY else min_limit)
            if target > soft:
                resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
        except Exception:  # noqa: BLE001
            pass
        _NOFILE_BUMPED = True


def _enable_nocache(fd: int) -> None:
    """Bypass macOS Unified Buffer Cache (`F_NOCACHE`) when supported."""
    if os.uname().sysname == "Darwin":
        try:
            fcntl.fcntl(fd, _F_NOCACHE, 1)
        except Exception:  # noqa: BLE001
            pass


def _advise_dontneed(fd: int, offset: int = 0, length: int = 0) -> None:
    """Evict Linux page-cache pages after direct L4 I/O so Host RAM stays O(1)."""
    if _POSIX_FADV_DONTNEED is not None and fd >= 0:
        try:
            os.posix_fadvise(fd, offset, length, _POSIX_FADV_DONTNEED)
        except Exception:  # noqa: BLE001
            pass


def _pread_exact(fd: int, nbytes: int, offset: int) -> bytes:
    """Loop `os.pread` until all requested bytes are read (safe against short reads)."""
    if nbytes <= 0:
        return b""
    buf = os.pread(fd, nbytes, offset)
    if len(buf) == nbytes:
        return buf
    parts = [buf]
    got = len(buf)
    while got < nbytes:
        chunk = os.pread(fd, nbytes - got, offset + got)
        if not chunk:
            raise EOFError(f"HKV short pread: expected {nbytes} bytes at offset {offset}, got {got}")
        parts.append(chunk)
        got += len(chunk)
    return b"".join(parts)


def _pwrite_exact(fd: int, data: bytes, offset: int) -> None:
    """Loop `os.pwrite` until all bytes are written."""
    view = memoryview(data)
    written = 0
    total = len(view)
    while written < total:
        n = os.pwrite(fd, view[written:], offset + written)
        if n <= 0:
            raise OSError(f"HKV short pwrite at offset {offset + written}")
        written += n


def quantize_kv_blocks_np(
    k_f32: np.ndarray,
    v_f32: np.ndarray,
    *,
    n_kv_heads: int,
    compress_ratio: int,
    head_dim: int,
    v_head_dim: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-token symmetric `int8` quantization of `[1, G, nb*r, D]` K/V into `(nb, G, r, D)` blocks."""
    vdim = head_dim if v_head_dim is None else int(v_head_dim)
    nb = int(k_f32.shape[2]) // compress_ratio
    kf = np.asarray(k_f32[0], dtype=np.float32).reshape(n_kv_heads, nb, compress_ratio, head_dim).transpose(1, 0, 2, 3)
    vf = np.asarray(v_f32[0], dtype=np.float32).reshape(n_kv_heads, nb, compress_ratio, vdim).transpose(1, 0, 2, 3)

    ks = (np.maximum(np.max(np.abs(kf), axis=-1, keepdims=True), 1e-6) / 127.0).astype(np.float16)
    vs = (np.maximum(np.max(np.abs(vf), axis=-1, keepdims=True), 1e-6) / 127.0).astype(np.float16)

    ki = np.clip(np.rint(kf / ks.astype(np.float32)), -127.0, 127.0).astype(np.int8)
    vi = np.clip(np.rint(vf / vs.astype(np.float32)), -127.0, 127.0).astype(np.int8)
    return ki, vi, ks[..., 0], vs[..., 0]


class HKVBlockStore:
    """OS page-cache-bypassed NVMe Direct-I/O L4 block store (or RAM fallback when `disk_path=None`).

    Layout per block:
      - `.kv` record:  `(k: int8[G, r, D], v: int8[G, r, Dv], ks: fp16[G, r], vs: fp16[G, r])`
      - `.idx` record: `(bk: fp16[Di])`

    For Qwen4 (`G=2, r=4, D=Dv=256, Di=128`): 4,128 B/block KV + 256 B/block idx = 1,096 B/token.
    For Mistral 5 (`G=1, r=1, D=Dv=256, Di=128`): 516 B/tok KV + 256 B/tok idx = 772 B/token.
    """

    def __init__(
        self,
        *,
        n_kv_heads: int,
        head_dim: int,
        v_head_dim: Optional[int] = None,
        idx_dim: int = 128,
        compress_ratio: int = 4,
        disk_path: Optional[Path] = None,
        unlink_on_close: bool = True,
        attach_existing: bool = False,
        n_blocks: int = 0,
        io_workers: int = _DEFAULT_IO_WORKERS,
    ):
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.v_head_dim = int(head_dim if v_head_dim is None else v_head_dim)
        self.idx_dim = int(idx_dim)
        self.r = int(compress_ratio)
        self.disk_path = Path(disk_path) if disk_path is not None else None
        self._unlink_on_close = bool(unlink_on_close)
        self._io_workers = max(1, int(io_workers))
        self.n_blocks = int(n_blocks)

        G, r, D, Dv, Di = self.n_kv_heads, self.r, self.head_dim, self.v_head_dim, self.idx_dim
        self._kv_dtype = np.dtype(
            [
                ("k", np.int8, (G, r, D)),
                ("v", np.int8, (G, r, Dv)),
                ("ks", np.float16, (G, r)),
                ("vs", np.float16, (G, r)),
            ],
            align=False,
        )
        self._idx_dtype = np.dtype([("bk", np.float16, (Di,))], align=False)
        self._kv_bytes = int(self._kv_dtype.itemsize)
        self._idx_bytes = int(self._idx_dtype.itemsize)

        self._ram_kv: Optional[np.ndarray] = None
        self._ram_idx: Optional[np.ndarray] = None
        self._ram_cap: int = 0

        self._kv_fd: int = -1
        self._idx_fd: int = -1
        self._kv_file: Optional[Path] = None
        self._idx_file: Optional[Path] = None
        self._owns_fds: bool = True
        self._closed: bool = False

        if self.disk_path is not None:
            _ensure_nofile(8192)
            self.disk_path.parent.mkdir(parents=True, exist_ok=True)
            self._kv_file = Path(f"{self.disk_path}.kv")
            self._idx_file = Path(f"{self.disk_path}.idx")
            flags = os.O_RDWR if attach_existing else (os.O_CREAT | os.O_RDWR | os.O_TRUNC)
            self._kv_fd = os.open(str(self._kv_file), flags, 0o600)
            self._idx_fd = os.open(str(self._idx_file), flags, 0o600)
            _enable_nocache(self._kv_fd)
            _enable_nocache(self._idx_fd)

    @property
    def is_disk(self) -> bool:
        return self.disk_path is not None

    @property
    def kv_record_bytes(self) -> int:
        return self._kv_bytes

    @property
    def idx_record_bytes(self) -> int:
        return self._idx_bytes

    def host_bytes(self) -> int:
        """Exact permanent Host RAM bytes held by L4 (strictly 0 in NVMe Direct-I/O mode)."""
        if self.is_disk:
            return 0
        return int(self.n_blocks * (self._kv_bytes + self._idx_bytes))

    def disk_bytes(self) -> int:
        """Exact NVMe bytes stored on disk (0 in RAM fallback mode)."""
        if not self.is_disk:
            return 0
        return int(self.n_blocks * (self._kv_bytes + self._idx_bytes))

    def _ensure_ram_cap(self, need: int) -> None:
        if need <= self._ram_cap:
            return
        nc = max(256, self._ram_cap * 2)
        while nc < need:
            nc *= 2
        nkv = np.empty((nc,), dtype=self._kv_dtype)
        nidx = np.empty((nc,), dtype=self._idx_dtype)
        if self.n_blocks > 0 and self._ram_kv is not None and self._ram_idx is not None:
            nkv[: self.n_blocks] = self._ram_kv[: self.n_blocks]
            nidx[: self.n_blocks] = self._ram_idx[: self.n_blocks]
        self._ram_kv = nkv
        self._ram_idx = nidx
        self._ram_cap = nc

    def append_quantized_np(
        self,
        ki: np.ndarray,
        vi: np.ndarray,
        ks: np.ndarray,
        vs: np.ndarray,
        idx_f16: np.ndarray,
    ) -> int:
        """Append pre-quantized `(nb, ...)` blocks to NVMe L4 (or RAM fallback)."""
        nb = int(idx_f16.shape[0])
        if nb <= 0:
            return 0
        kv_rec = np.empty((nb,), dtype=self._kv_dtype)
        kv_rec["k"] = ki
        kv_rec["v"] = vi
        kv_rec["ks"] = ks
        kv_rec["vs"] = vs

        idx_rec = np.empty((nb,), dtype=self._idx_dtype)
        idx_rec["bk"] = np.asarray(idx_f16, dtype=np.float16)

        if self.is_disk:
            kv_off = self.n_blocks * self._kv_bytes
            idx_off = self.n_blocks * self._idx_bytes
            kv_raw = kv_rec.tobytes()
            idx_raw = idx_rec.tobytes()
            _pwrite_exact(self._kv_fd, kv_raw, kv_off)
            _pwrite_exact(self._idx_fd, idx_raw, idx_off)
            _advise_dontneed(self._kv_fd, kv_off, len(kv_raw))
            _advise_dontneed(self._idx_fd, idx_off, len(idx_raw))
        else:
            self._ensure_ram_cap(self.n_blocks + nb)
            assert self._ram_kv is not None and self._ram_idx is not None
            self._ram_kv[self.n_blocks : self.n_blocks + nb] = kv_rec
            self._ram_idx[self.n_blocks : self.n_blocks + nb] = idx_rec

        self.n_blocks += nb
        return nb

    def append_blocks_np(self, k_f32: np.ndarray, v_f32: np.ndarray, idx_f16: np.ndarray) -> int:
        """Quantize `[1, G, nb*r, D]` K/V and append with `[1, nb, Di]` (or `[nb, Di]`) indexer keys."""
        idx_arr = np.asarray(idx_f16, dtype=np.float16)
        if idx_arr.ndim == 3:
            idx_arr = idx_arr[0]
        nb = int(idx_arr.shape[0])
        if nb <= 0:
            return 0
        ki, vi, ks, vs = quantize_kv_blocks_np(
            k_f32,
            v_f32,
            n_kv_heads=self.n_kv_heads,
            compress_ratio=self.r,
            head_dim=self.head_dim,
            v_head_dim=self.v_head_dim,
        )
        return self.append_quantized_np(ki, vi, ks, vs, idx_arr)

    def read_idx_range(self, b0: int, b1: int) -> np.ndarray:
        """Stream `[b0, b1)` exact `fp16` indexer keys directly from NVMe L4."""
        b0 = max(0, int(b0))
        b1 = min(self.n_blocks, int(b1))
        cnt = b1 - b0
        if cnt <= 0:
            return np.empty((0,), dtype=self._idx_dtype)
        if not self.is_disk:
            assert self._ram_idx is not None
            return self._ram_idx[b0:b1]
        off = b0 * self._idx_bytes
        nbytes = cnt * self._idx_bytes
        raw = _pread_exact(self._idx_fd, nbytes, off)
        _advise_dontneed(self._idx_fd, off, nbytes)
        return np.frombuffer(raw, dtype=self._idx_dtype, count=cnt)

    def read_kv_records(self, blk_ids: np.ndarray) -> np.ndarray:
        """QD=16 parallel coalesced NVMe Direct-I/O `pread` for sorted unique block IDs."""
        ids = np.asarray(blk_ids, dtype=np.int32)
        nb = int(ids.shape[0])
        if nb == 0:
            return np.empty((0,), dtype=self._kv_dtype)
        if not self.is_disk:
            assert self._ram_kv is not None
            return self._ram_kv[ids]

        bsz = self._kv_bytes
        fd = self._kv_fd

        # Coalesce strictly contiguous runs into single `os.pread` syscalls
        runs: list[tuple[int, int, int, int]] = []
        s0 = 0
        for i in range(1, nb):
            if int(ids[i]) != int(ids[i - 1]) + 1:
                runs.append((s0, i, int(ids[s0]), int(ids[i - 1]) + 1))
                s0 = i
        runs.append((s0, nb, int(ids[s0]), int(ids[nb - 1]) + 1))

        if len(runs) <= 4 or self._io_workers <= 1:
            recs = np.empty((nb,), dtype=self._kv_dtype)
            for os0, os1, b_lo, b_hi in runs:
                cnt = b_hi - b_lo
                raw = _pread_exact(fd, cnt * bsz, b_lo * bsz)
                recs[os0:os1] = np.frombuffer(raw, dtype=self._kv_dtype, count=cnt)
            return recs

        pool = _get_nvme_pool(self._io_workers)
        n_w = min(self._io_workers, len(runs))
        step = (len(runs) + n_w - 1) // n_w

        def _worker(sub_runs: list[tuple[int, int, int, int]]) -> bytes:
            return b"".join(_pread_exact(fd, (bh - bl) * bsz, bl * bsz) for _, _, bl, bh in sub_runs)

        futs = [pool.submit(_worker, runs[w : w + step]) for w in range(0, len(runs), step)]
        raw_all = b"".join(f.result() for f in futs)
        return np.frombuffer(raw_all, dtype=self._kv_dtype, count=nb)

    def read_kv_blocks_np(self, blk_ids: np.ndarray, *, out_dtype: Any = np.float32) -> tuple[np.ndarray, np.ndarray]:
        """Read and dequantize selected blocks into `(k, v)` of shape `[1, G, nb*r, D]`."""
        recs = self.read_kv_records(blk_ids)
        nb = int(recs.shape[0])
        if nb == 0:
            return (
                np.zeros((1, self.n_kv_heads, 0, self.head_dim), dtype=out_dtype),
                np.zeros((1, self.n_kv_heads, 0, self.v_head_dim), dtype=out_dtype),
            )
        k = (recs["k"].astype(np.float32) * recs["ks"].astype(np.float32)[..., None]).transpose(1, 0, 2, 3)
        v = (recs["v"].astype(np.float32) * recs["vs"].astype(np.float32)[..., None]).transpose(1, 0, 2, 3)
        k = k.reshape(1, self.n_kv_heads, nb * self.r, self.head_dim).astype(out_dtype, copy=False)
        v = v.reshape(1, self.n_kv_heads, nb * self.r, self.v_head_dim).astype(out_dtype, copy=False)
        return k, v

    def trim_blocks(self, new_n_blocks: int) -> None:
        """Roll back the logical block count (used by `restore` / `trim` / speculative rollback)."""
        new_n = max(0, min(self.n_blocks, int(new_n_blocks)))
        self.n_blocks = new_n
        if self.is_disk and self._owns_fds and self._kv_fd >= 0 and self._idx_fd >= 0:
            try:
                os.ftruncate(self._kv_fd, new_n * self._kv_bytes)
                os.ftruncate(self._idx_fd, new_n * self._idx_bytes)
            except OSError:
                pass

    def clone(self, new_disk_path: Optional[Path] = None) -> "HKVBlockStore":
        """Create an independent writable copy (isolated NVMe files & FDs, zero shared aliasing)."""
        target_path = new_disk_path
        if target_path is None and self.is_disk and self.disk_path is not None:
            target_path = self.disk_path.parent / f"{self.disk_path.name}_clone_{uuid.uuid4().hex[:8]}"

        dst = HKVBlockStore(
            n_kv_heads=self.n_kv_heads,
            head_dim=self.head_dim,
            v_head_dim=self.v_head_dim,
            idx_dim=self.idx_dim,
            compress_ratio=self.r,
            disk_path=target_path,
            unlink_on_close=True,
            io_workers=self._io_workers,
        )
        if self.n_blocks == 0:
            return dst

        if self.is_disk and dst.is_disk and self._kv_file is not None and self._idx_file is not None:
            # Copy exact active prefix bytes (handles trimmed or concurrent stores cleanly)
            kv_len = self.n_blocks * self._kv_bytes
            idx_len = self.n_blocks * self._idx_bytes
            chunk = 8 * 1024 * 1024
            for src_fd, dst_fd, total in ((self._kv_fd, dst._kv_fd, kv_len), (self._idx_fd, dst._idx_fd, idx_len)):
                pos = 0
                while pos < total:
                    n = min(chunk, total - pos)
                    buf = _pread_exact(src_fd, n, pos)
                    _pwrite_exact(dst_fd, buf, pos)
                    pos += n
                _advise_dontneed(dst_fd, 0, total)
            dst.n_blocks = self.n_blocks
        elif not self.is_disk and not dst.is_disk:
            assert self._ram_kv is not None and self._ram_idx is not None
            dst._ensure_ram_cap(self.n_blocks)
            assert dst._ram_kv is not None and dst._ram_idx is not None
            dst._ram_kv[: self.n_blocks] = self._ram_kv[: self.n_blocks]
            dst._ram_idx[: self.n_blocks] = self._ram_idx[: self.n_blocks]
            dst.n_blocks = self.n_blocks
        else:
            # Cross-tier clone (RAM <-> Disk)
            all_ids = np.arange(self.n_blocks, dtype=np.int32)
            recs = self.read_kv_records(all_ids)
            idx_recs = self.read_idx_range(0, self.n_blocks)
            dst.append_quantized_np(recs["k"], recs["v"], recs["ks"], recs["vs"], idx_recs["bk"])
        return dst

    def persist_files(self) -> None:
        """Keep `.kv`/`.idx` files on disk when closed (for persistent cold session resume)."""
        self._unlink_on_close = False

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if not self._owns_fds:
            return
        for attr in ("_kv_fd", "_idx_fd"):
            fd = getattr(self, attr, -1)
            if fd >= 0:
                try:
                    os.close(fd)
                except Exception:  # noqa: BLE001
                    pass
                setattr(self, attr, -1)
        if self._unlink_on_close:
            for p in (self._kv_file, self._idx_file):
                if p is not None:
                    try:
                        p.unlink(missing_ok=True)
                    except Exception:  # noqa: BLE001
                        pass

    def __del__(self) -> None:
        self.close()


# ---- Exact streaming sparse-indexer scoring (NumPy reference & cross-platform testable) ----------------------------


def score_qwen4_blocks_np(
    store: HKVBlockStore,
    q_idx_f32: np.ndarray,  # (1, H_idx, S, Di) float32
    offset: int,
    block_topk: int,
    *,
    chunk_blocks: int = 32768,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact streaming QSAIndexer scoring over NVMe `idx` blocks (`sum_h max(q_h @ k_b^T, 0) / sqrt(Di)`).

    Returns `(ids, best)` of shape `(1, S, k_top)` (`int32`, `float32`).
    """
    n_blocks = store.n_blocks
    _, _, S, Di = q_idx_f32.shape
    k_top = min(int(block_topk), n_blocks)
    if k_top <= 0:
        return np.empty((1, S, 0), dtype=np.int32), np.empty((1, S, 0), dtype=np.float32)

    inv_sq = 1.0 / math.sqrt(Di)
    r = store.r
    n_comp = (offset + 1 + np.arange(S, dtype=np.int32)) // r  # (S,)

    best_sc: Optional[np.ndarray] = None
    best_id: Optional[np.ndarray] = None

    for b0 in range(0, n_blocks, chunk_blocks):
        b1 = min(b0 + chunk_blocks, n_blocks)
        recs = store.read_idx_range(b0, b1)
        kb = recs["bk"].astype(np.float32)  # (cnt, Di)
        # (1, H_idx, S, Di) @ (Di, cnt) -> (1, H_idx, S, cnt)
        dots = np.matmul(q_idx_f32, kb.T)
        sc = np.maximum(dots, 0.0).sum(axis=1) * inv_sq  # (1, S, cnt)

        cols_1d = np.arange(b0, b1, dtype=np.int32)
        if (offset + 1) < (b1 * r):
            causal = cols_1d[None, None, :] < n_comp[None, :, None]
            sc = np.where(causal, sc, -np.inf)

        cols = np.broadcast_to(cols_1d[None, None, :], sc.shape).copy()
        if best_sc is not None and best_id is not None:
            sc = np.concatenate([best_sc, sc], axis=-1)
            cols = np.concatenate([best_id, cols], axis=-1)

        width = sc.shape[-1]
        if width <= k_top:
            best_sc, best_id = sc, cols
        else:
            part = np.argpartition(-sc, k_top - 1, axis=-1)[..., :k_top]
            best_sc = np.take_along_axis(sc, part, axis=-1)
            best_id = np.take_along_axis(cols, part, axis=-1)

    assert best_id is not None and best_sc is not None
    return best_id.astype(np.int32), best_sc.astype(np.float32)


def score_mistral5_dsa_np(
    store: HKVBlockStore,
    q_idx_f32: np.ndarray,   # (1, S, H_idx, Di) float32
    weights_f32: np.ndarray, # (1, S, H_idx) float32 (already multiplied by weights_scale)
    offset: int,
    topk: int,
    *,
    chunk_blocks: int = 32768,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact streaming Mistral 5 NoPE DSA indexer scoring (`sum_h max(q_h @ k_t^T, 0) * w_h`).

    Matches `omlx.patches.mistral_large5.sparse_mqa.MistralLarge5Indexer._score_chunk` bit-faithfully
    in O(1) GPU/Host RAM via chunked NVMe `idx` reads.
    Returns `(ids, best)` of shape `(1, S, k_top)` (`int32`, `float32`).
    """
    n_toks = store.n_blocks
    _, S, _, _ = q_idx_f32.shape
    k_top = min(int(topk), n_toks)
    if k_top <= 0:
        return np.empty((1, S, 0), dtype=np.int32), np.empty((1, S, 0), dtype=np.float32)

    q_h = np.transpose(q_idx_f32, (0, 2, 1, 3))  # (1, H_idx, S, Di)
    w_h = np.transpose(weights_f32, (0, 2, 1))[..., None]  # (1, H_idx, S, 1)
    q_pos = (offset + np.arange(S, dtype=np.int32))[None, :, None]

    best_sc: Optional[np.ndarray] = None
    best_id: Optional[np.ndarray] = None

    for b0 in range(0, n_toks, chunk_blocks):
        b1 = min(b0 + chunk_blocks, n_toks)
        recs = store.read_idx_range(b0, b1)
        kb = recs["bk"].astype(np.float32)  # (cnt, Di)
        dots = np.matmul(q_h, kb.T)  # (1, H_idx, S, cnt)
        sc = np.sum(np.maximum(dots, 0.0) * w_h, axis=1)  # (1, S, cnt)

        cols_1d = np.arange(b0, b1, dtype=np.int32)
        if b1 > offset:
            causal = cols_1d[None, None, :] <= q_pos
            sc = np.where(causal, sc, -np.inf)

        cols = np.broadcast_to(cols_1d[None, None, :], sc.shape).copy()
        if best_sc is not None and best_id is not None:
            sc = np.concatenate([best_sc, sc], axis=-1)
            cols = np.concatenate([best_id, cols], axis=-1)

        width = sc.shape[-1]
        if width <= k_top:
            best_sc, best_id = sc, cols
        else:
            part = np.argpartition(-sc, k_top - 1, axis=-1)[..., :k_top]
            best_sc = np.take_along_axis(sc, part, axis=-1)
            best_id = np.take_along_axis(cols, part, axis=-1)

    assert best_id is not None and best_sc is not None
    return best_id.astype(np.int32), best_sc.astype(np.float32)


def _select_qwen4_decode_blocks(
    ids_row: np.ndarray,
    best_row: np.ndarray,
    n_blocks: int,
    *,
    local_blocks: int = 16,
    neighbor_top: int = 32,
) -> np.ndarray:
    """Combine selected top-k blocks + right-neighbors of top-32 + recent local blocks."""
    valid = np.isfinite(best_row) & (ids_row >= 0) & (ids_row < n_blocks)
    picked = ids_row[valid].astype(np.int32)
    parts = [picked]
    if neighbor_top > 0 and picked.size > 0:
        scores_v = best_row[valid]
        order = np.argsort(-scores_v)[:neighbor_top]
        next_blks = np.clip(picked[order] + 1, 0, max(0, n_blocks - 1)).astype(np.int32)
        parts.append(next_blks)
    if local_blocks > 0 and n_blocks > 0:
        parts.append(np.arange(max(0, n_blocks - local_blocks), n_blocks, dtype=np.int32))
    return np.unique(np.concatenate(parts)).astype(np.int32) if parts else np.empty((0,), dtype=np.int32)


# ---- MLX Runtime Layer Caches, Wrappers & Continuous-Batching Adapters ---------------------------------------------


def _detach_mx(a: Any) -> Any:
    """Detach a 1-row MLX array via `mx.take` so it never aliases a parent B-lane Metal buffer."""
    if a is None:
        return None
    if not _HAS_MLX:
        return np.ascontiguousarray(a) if isinstance(a, np.ndarray) else a
    if isinstance(a, mx.array) and a.ndim >= 1 and a.shape[0] == 1 and a.size > 0:
        return mx.take(a, mx.array([0], dtype=mx.int32), axis=0)
    return mx.contiguous(a) if isinstance(a, mx.array) else a


class _HKVLayerBase:
    """Shared O(1)-GPU + NVMe Direct-I/O L4 layer cache state for both Qwen4 and Mistral 5."""

    def __init__(
        self,
        *,
        family: str,
        n_kv_heads: int,
        head_dim: int,
        v_head_dim: Optional[int] = None,
        idx_dim: int = 128,
        compress_ratio: int = 4,
        disk_path: Optional[Path] = None,
        hot_window: int = 512,
        refresh_interval: int = 4,
        max_fetch_blocks: int = 2560,
        chunk_blocks: int = 32768,
        dtype: Any = None,
        unlink_on_close: bool = True,
        attach_existing: bool = False,
        n_blocks: int = 0,
        io_workers: int = _DEFAULT_IO_WORKERS,
    ):
        self.family = family
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.v_head_dim = int(head_dim if v_head_dim is None else v_head_dim)
        self.idx_dim = int(idx_dim)
        self.r = int(compress_ratio)
        self.hot_window = int(hot_window)
        self.refresh_interval = max(1, int(refresh_interval))
        self.max_fetch_blocks = max(512, int(max_fetch_blocks))
        self.chunk_blocks = max(1024, int(chunk_blocks))
        self.dtype = dtype if dtype is not None else (mx.bfloat16 if _HAS_MLX else np.float32)

        self.store = HKVBlockStore(
            n_kv_heads=self.n_kv_heads,
            head_dim=self.head_dim,
            v_head_dim=self.v_head_dim,
            idx_dim=self.idx_dim,
            compress_ratio=self.r,
            disk_path=disk_path,
            unlink_on_close=unlink_on_close,
            attach_existing=attach_existing,
            n_blocks=n_blocks,
            io_workers=io_workers,
        )

        self.offset: int = 0
        self.hot_start: int = 0

        # O(1) GPU working state
        self.idx_tail: Any = None      # (1, <r, Di)
        self.idx_pos_tail: Any = None  # (1, <r) or (3, 1, <r) int32 (for oMLX MRoPE block pooling)
        self.kv_tail_k: Any = None     # (1, G, <r, D)
        self.kv_tail_v: Any = None     # (1, G, <r, Dv)
        self.hot_k: Any = None         # (1, G, <=W, D)
        self.hot_v: Any = None         # (1, G, <=W, Dv)

        # Cached decode working set (reused for `refresh_interval` steps)
        self._dec_k: Any = None
        self._dec_v: Any = None
        self._dec_max_pos: int = -1
        self._dec_age: int = 0

    @property
    def n_blocks(self) -> int:
        return self.store.n_blocks

    @property
    def is_disk(self) -> bool:
        return self.store.is_disk

    @property
    def disk_path(self) -> Optional[Path]:
        return self.store.disk_path

    def __getitem__(self, idx: int) -> "_HKVLayerBase":
        del idx
        return self

    def make_mask(self, N: int, return_array: bool = False, window_size: Optional[int] = None):
        del return_array, window_size
        return None if N == 1 else "causal"

    def invalidate_decode_working_set(self) -> None:
        self._dec_k = None
        self._dec_v = None
        self._dec_max_pos = -1
        self._dec_age = 0

    def gpu_kv_bytes(self) -> int:
        tot = 0
        for arr in (self.hot_k, self.hot_v, self.kv_tail_k, self.kv_tail_v, self.idx_tail, self._dec_k, self._dec_v):
            if arr is not None and hasattr(arr, "nbytes"):
                tot += int(arr.nbytes)
        return tot

    def host_bytes(self) -> int:
        return self.store.host_bytes()

    def disk_bytes(self) -> int:
        return self.store.disk_bytes()

    def close(self) -> None:
        self.store.close()

    def snapshot_state(self) -> dict[str, Any]:
        """Lightweight exact rollback snapshot (no NVMe file copy)."""
        return {
            "offset": int(self.offset),
            "n_blocks": int(self.n_blocks),
            "hot_start": int(self.hot_start),
            "hot_k": _detach_mx(self.hot_k),
            "hot_v": _detach_mx(self.hot_v),
            "kv_tail_k": _detach_mx(self.kv_tail_k),
            "kv_tail_v": _detach_mx(self.kv_tail_v),
            "idx_tail": _detach_mx(self.idx_tail),
            "idx_pos_tail": _detach_mx(self.idx_pos_tail),
        }

    def restore_state(self, snap: dict[str, Any]) -> None:
        self.offset = int(snap["offset"])
        self.store.trim_blocks(int(snap["n_blocks"]))
        self.hot_start = int(snap["hot_start"])
        self.hot_k = _detach_mx(snap["hot_k"])
        self.hot_v = _detach_mx(snap["hot_v"])
        self.kv_tail_k = _detach_mx(snap["kv_tail_k"])
        self.kv_tail_v = _detach_mx(snap["kv_tail_v"])
        self.idx_tail = _detach_mx(snap["idx_tail"])
        self.idx_pos_tail = _detach_mx(snap.get("idx_pos_tail"))
        self.invalidate_decode_working_set()

    def trim(self, n: int) -> int:
        """Trim `n` trailing tokens cleanly (for speculative rollback / prompt rewind)."""
        n = min(self.offset, max(0, int(n)))
        if n == 0:
            return 0
        new_off = self.offset - n
        new_blks = new_off // self.r
        rem = new_off % self.r
        if self._dec_k is not None and self._dec_max_pos >= new_off:
            self.invalidate_decode_working_set()

        if new_blks < self.n_blocks:
            # Recover any remaining partial block tokens BEFORE truncating NVMe blocks so
            # invariant `n_blocks * r + len(kv_tail) == len(idx_tail) + n_blocks * r == offset` ALWAYS holds!
            if rem > 0:
                k_blk, v_blk = self.read_kv_blocks_mx(np.array([new_blks], dtype=np.int32))
                self.kv_tail_k = _detach_mx(k_blk[:, :, :rem, :])
                self.kv_tail_v = _detach_mx(v_blk[:, :, :rem, :])
                idx_rec = self.store.read_idx_range(new_blks, new_blks + 1)["bk"]  # (1, Di) fp16
                if _HAS_MLX:
                    bk_rep = mx.broadcast_to(mx.array(idx_rec, dtype=self.dtype)[None, :, :], (1, rem, self.idx_dim))
                    self.idx_tail = mx.contiguous(bk_rep)
                    self.idx_pos_tail = mx.arange(new_blks * self.r, new_blks * self.r + rem, dtype=mx.int32)[None, :]
                else:
                    self.idx_tail = np.broadcast_to(idx_rec[None, :, :], (1, rem, self.idx_dim)).copy()
                    self.idx_pos_tail = np.arange(new_blks * self.r, new_blks * self.r + rem, dtype=np.int32)[None, :]
            else:
                self.kv_tail_k = self.kv_tail_v = self.idx_tail = self.idx_pos_tail = None
            self.store.trim_blocks(new_blks)
        elif self.kv_tail_k is not None:
            keep_tail = new_off - self.n_blocks * self.r
            if keep_tail <= 0:
                self.kv_tail_k = self.kv_tail_v = self.idx_tail = self.idx_pos_tail = None
            else:
                self.kv_tail_k = _detach_mx(self.kv_tail_k[:, :, :keep_tail, :])
                self.kv_tail_v = _detach_mx(self.kv_tail_v[:, :, :keep_tail, :])
                if self.idx_tail is not None:
                    self.idx_tail = _detach_mx(self.idx_tail[:, :keep_tail, :])
                if self.idx_pos_tail is not None:
                    self.idx_pos_tail = _detach_mx(self.idx_pos_tail[..., :keep_tail])

        # Trim hot window
        if self.hot_k is not None:
            keep_hot = new_off - self.hot_start
            if keep_hot <= 0:
                self.hot_k = self.hot_v = None
                self.hot_start = new_off
            else:
                self.hot_k = _detach_mx(self.hot_k[:, :, :keep_hot, :])
                self.hot_v = _detach_mx(self.hot_v[:, :, :keep_hot, :])
        self.offset = new_off
        # Keep cached decode working set alive across speculative MTP rollback whenever it strictly precedes new_off!
        if self._dec_k is not None and self._dec_max_pos >= new_off:
            self.invalidate_decode_working_set()
        return n

    def append_blocks_mx(self, k_blk: Any, v_blk: Any, idx_blk: Any) -> None:
        """GPU symmetric int8 quantization + NVMe Direct-I/O write."""
        if not _HAS_MLX:
            self.store.append_blocks_np(k_blk, v_blk, idx_blk)
            return
        nb = int(idx_blk.shape[1])
        if nb <= 0:
            return
        G, r, D, Dv = self.n_kv_heads, self.r, self.head_dim, self.v_head_dim
        kf = k_blk[0].reshape(G, nb, r, D).transpose(1, 0, 2, 3).astype(mx.float32)
        vf = v_blk[0].reshape(G, nb, r, Dv).transpose(1, 0, 2, 3).astype(mx.float32)
        ks = (mx.maximum(mx.max(mx.abs(kf), axis=-1, keepdims=True), 1e-6) / 127.0).astype(mx.float16)
        ki = mx.clip(mx.round(kf / ks.astype(mx.float32)), -127.0, 127.0).astype(mx.int8)
        vs = (mx.maximum(mx.max(mx.abs(vf), axis=-1, keepdims=True), 1e-6) / 127.0).astype(mx.float16)
        vi = mx.clip(mx.round(vf / vs.astype(mx.float32)), -127.0, 127.0).astype(mx.int8)
        bf = idx_blk[0].astype(mx.float16)
        mx.eval(ki, ks, vi, vs, bf)
        self.store.append_quantized_np(
            np.asarray(ki),
            np.asarray(vi),
            np.asarray(ks)[..., 0],
            np.asarray(vs)[..., 0],
            np.asarray(bf),
        )

    def read_kv_blocks_mx(self, blk_ids: np.ndarray) -> tuple[Any, Any]:
        """QD=16 coalesced NVMe Direct-I/O pread + Metal GPU dequantization."""
        if not _HAS_MLX:
            return self.store.read_kv_blocks_np(blk_ids)
        ids = np.asarray(blk_ids, dtype=np.int32)
        nb = int(ids.shape[0])
        if nb == 0:
            return (
                mx.zeros((1, self.n_kv_heads, 0, self.head_dim), dtype=self.dtype),
                mx.zeros((1, self.n_kv_heads, 0, self.v_head_dim), dtype=self.dtype),
            )
        recs = self.store.read_kv_records(ids)
        k_i8 = mx.array(recs["k"])
        v_i8 = mx.array(recs["v"])
        ks = mx.array(recs["ks"])[..., None]
        vs = mx.array(recs["vs"])[..., None]
        k = (
            (k_i8.astype(self.dtype) * ks.astype(self.dtype))
            .transpose(1, 0, 2, 3)
            .reshape(1, self.n_kv_heads, nb * self.r, self.head_dim)
        )
        v = (
            (v_i8.astype(self.dtype) * vs.astype(self.dtype))
            .transpose(1, 0, 2, 3)
            .reshape(1, self.n_kv_heads, nb * self.r, self.v_head_dim)
        )
        return k, v

    def update_hot_mx(self, k_new: Any, v_new: Any, new_offset: int) -> None:
        if not _HAS_MLX or isinstance(k_new, np.ndarray):
            comb_k = k_new if self.hot_k is None else np.concatenate([self.hot_k, k_new], axis=2)
            comb_v = v_new if self.hot_v is None else np.concatenate([self.hot_v, v_new], axis=2)
            tot = int(comb_k.shape[2])
            if tot > self.hot_window:
                self.hot_k = np.ascontiguousarray(comb_k[:, :, -self.hot_window :, :])
                self.hot_v = np.ascontiguousarray(comb_v[:, :, -self.hot_window :, :])
                self.hot_start = new_offset - self.hot_window
            else:
                self.hot_k = np.ascontiguousarray(comb_k)
                self.hot_v = np.ascontiguousarray(comb_v)
                self.hot_start = new_offset - tot
            return

        if self.hot_k is None:
            comb_k, comb_v = k_new, v_new
        else:
            comb_k = mx.concatenate([self.hot_k, k_new], axis=2)
            comb_v = mx.concatenate([self.hot_v, v_new], axis=2)
        tot = int(comb_k.shape[2])
        if tot > self.hot_window:
            self.hot_k = mx.contiguous(comb_k[:, :, -self.hot_window :, :])
            self.hot_v = mx.contiguous(comb_v[:, :, -self.hot_window :, :])
            self.hot_start = new_offset - self.hot_window
        else:
            self.hot_k = mx.contiguous(comb_k)
            self.hot_v = mx.contiguous(comb_v)
            self.hot_start = new_offset - tot
        # On decode (S <= 4), keep hot_k/hot_v lazy so MLX pipelines all 40/72 layers in one async
        # command buffer (~4x faster decode). On prefill chunks (S > 4), hot_k/hot_v are NOT consumed
        # by sparse prefill attention, so we MUST eval() here to sever the lazy graph — otherwise
        # chaining 64+ prefill chunks pins multi-GiB upstream activation graphs in Metal memory!
        if int(k_new.shape[2]) > 4:
            mx.eval(self.hot_k, self.hot_v)

    def clone(self, new_disk_path: Optional[Path] = None) -> "_HKVLayerBase":
        """Deep, independent clone (isolated NVMe FDs + detached MLX tensors)."""
        cls = type(self)
        dst = cls(
            n_kv_heads=self.n_kv_heads,
            head_dim=self.head_dim,
            v_head_dim=self.v_head_dim,
            idx_dim=self.idx_dim,
            compress_ratio=self.r,
            disk_path=None,  # attach cloned store directly below
            hot_window=self.hot_window,
            refresh_interval=self.refresh_interval,
            max_fetch_blocks=self.max_fetch_blocks,
            chunk_blocks=self.chunk_blocks,
            dtype=self.dtype,
            unlink_on_close=True,
        )
        dst.store.close()
        dst.store = self.store.clone(new_disk_path=new_disk_path)
        dst.offset = int(self.offset)
        dst.hot_start = int(self.hot_start)
        dst.hot_k = _detach_mx(self.hot_k)
        dst.hot_v = _detach_mx(self.hot_v)
        dst.kv_tail_k = _detach_mx(self.kv_tail_k)
        dst.kv_tail_v = _detach_mx(self.kv_tail_v)
        dst.idx_tail = _detach_mx(self.idx_tail)
        dst.idx_pos_tail = _detach_mx(self.idx_pos_tail)
        return dst


class HKVQwen4LayerCache(_HKVLayerBase):
    """O(1)-GPU + NVMe Direct-I/O L4 cache for one Qwen4 QSA full-attention layer."""

    def __init__(
        self,
        n_kv_heads: int = 2,
        head_dim: int = 256,
        v_head_dim: Optional[int] = None,
        idx_dim: int = 128,
        compress_ratio: int = 4,
        disk_path: Optional[Path] = None,
        hot_window: int = 512,
        refresh_interval: int = 4,
        max_fetch_blocks: int = 2560,
        chunk_blocks: int = 32768,
        dtype: Any = None,
        unlink_on_close: bool = True,
        attach_existing: bool = False,
        n_blocks: int = 0,
        io_workers: int = _DEFAULT_IO_WORKERS,
    ):
        super().__init__(
            family="qwen4",
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            v_head_dim=v_head_dim,
            idx_dim=idx_dim,
            compress_ratio=compress_ratio,
            disk_path=disk_path,
            hot_window=hot_window,
            refresh_interval=refresh_interval,
            max_fetch_blocks=max_fetch_blocks,
            chunk_blocks=chunk_blocks,
            dtype=dtype,
            unlink_on_close=unlink_on_close,
            attach_existing=attach_existing,
            n_blocks=n_blocks,
            io_workers=io_workers,
        )

    def reserve_kv(self, n: int) -> None:
        del n  # O(1) GPU hot window needs zero pre-allocation

    def reserve_indexer(self, n: int) -> None:
        del n

    def reserve_index_capacity(self, n: int) -> None:
        del n

    def snapshot_indexer(self) -> dict[str, Any]:
        return self.snapshot_state()

    def restore_indexer_snapshot(self, snap: dict[str, Any]) -> None:
        self.restore_state(snap)

    @classmethod
    def merge(cls, caches: Sequence["HKVQwen4LayerCache"]) -> "HKVBatchCache":
        return HKVBatchCache(list(caches))


class HKVMistral5DSALayerCache(_HKVLayerBase):
    """O(1)-GPU + NVMe Direct-I/O L4 cache for one Mistral 5 NoPE DSA sparse-MQA layer."""

    def __init__(
        self,
        n_kv_heads: int = 1,
        head_dim: int = 256,
        v_head_dim: Optional[int] = None,
        idx_dim: int = 128,
        compress_ratio: int = 1,
        disk_path: Optional[Path] = None,
        hot_window: int = 512,
        refresh_interval: int = 4,
        max_fetch_blocks: int = 4096,
        chunk_blocks: int = 32768,
        dtype: Any = None,
        unlink_on_close: bool = True,
        attach_existing: bool = False,
        n_blocks: int = 0,
        io_workers: int = _DEFAULT_IO_WORKERS,
    ):
        super().__init__(
            family="mistral5",
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            v_head_dim=v_head_dim,
            idx_dim=idx_dim,
            compress_ratio=compress_ratio,
            disk_path=disk_path,
            hot_window=hot_window,
            refresh_interval=refresh_interval,
            max_fetch_blocks=max_fetch_blocks,
            chunk_blocks=chunk_blocks,
            dtype=dtype,
            unlink_on_close=unlink_on_close,
            attach_existing=attach_existing,
            n_blocks=n_blocks,
            io_workers=io_workers,
        )

    @classmethod
    def merge(cls, caches: Sequence["HKVMistral5DSALayerCache"]) -> "HKVBatchCache":
        return HKVBatchCache(list(caches))


class HKVBatchCache:
    """Continuous-batching container holding independent per-slot HKV NVMe L4 caches.

    Implements the exact `DecodeBatch` contract (`merge`, `extend`, `extract`, `filter`, `offset`,
    `make_mask`) so Nuemac v3's engine can batch `B` concurrent slots seamlessly while each slot
    maintains isolated NVMe FDs and zero cross-slot Metal buffer aliasing.
    """

    def __init__(self, slots: list[_HKVLayerBase]):
        self.slots: list[_HKVLayerBase] = list(slots)

    def __len__(self) -> int:
        return len(self.slots)

    def __getitem__(self, idx: int) -> "HKVBatchCache":
        del idx
        return self

    @property
    def offset(self) -> Any:
        offs = [int(s.offset) for s in self.slots]
        return mx.array(offs, dtype=mx.int32) if _HAS_MLX else np.array(offs, dtype=np.int32)

    def make_mask(self, N: int, return_array: bool = False, window_size: Optional[int] = None):
        del return_array, window_size
        return None if N == 1 else "causal"

    @classmethod
    def merge(cls, caches: Sequence[_HKVLayerBase]) -> "HKVBatchCache":
        return cls(list(caches))

    def extend(self, other: "HKVBatchCache") -> None:
        self.slots.extend(other.slots)

    def extract(self, idx: int) -> _HKVLayerBase:
        # Detach any live working-set tensors so leaving slot holds zero shared references
        s = self.slots[int(idx)]
        s.hot_k = _detach_mx(s.hot_k)
        s.hot_v = _detach_mx(s.hot_v)
        s.kv_tail_k = _detach_mx(s.kv_tail_k)
        s.kv_tail_v = _detach_mx(s.kv_tail_v)
        s.idx_tail = _detach_mx(s.idx_tail)
        s._dec_k = _detach_mx(s._dec_k)
        s._dec_v = _detach_mx(s._dec_v)
        return s

    def filter(self, keep: Sequence[int]) -> None:
        self.slots = [self.slots[int(i)] for i in keep]

    def trim(self, n: int) -> int:
        n = int(n)
        if n <= 0:
            return 0
        trimmed = 0
        for s in self.slots:
            trimmed = s.trim(n)
        return trimmed

    def trim_right(self, right_padding: Sequence[int]) -> None:
        """Per-row ragged tail rollback for batched Lightning MTP verification."""
        for s, pad in zip(self.slots, right_padding):
            p = int(pad)
            if p > 0:
                s.trim(p)


if _HAS_MLX:

    class HKVQwen4Attention(nn.Module):
        """Zero-weight-copy Nuemac v3 wrapper over Qwen4 `full_attention` supporting both B=1 and B>1 HKV batches."""

        def __init__(self, orig_attn: nn.Module):
            super().__init__()
            self._orig = orig_attn

        def _score_indexer_streaming_mx(
            self,
            indexer: nn.Module,
            q_i: mx.array,  # (1, H_idx, S, Di) float32
            cache: HKVQwen4LayerCache,
            offset: int,
            S: int,
            q_chunk: int = 32,
        ) -> tuple[mx.array, mx.array]:
            r = int(indexer.compress_ratio)
            n_blocks = cache.n_blocks
            k_top = min(int(indexer.block_topk), n_blocks)
            inv_sq = 1.0 / math.sqrt(int(indexer.head_dim))
            # Cap per-chunk block width on multi-row prefill so transient Metal score buffers stay <= 4 MiB
            blk_step = min(cache.chunk_blocks, 8192 if S > 4 else 32768)

            best_parts: list[Optional[mx.array]] = [None] * ((S + q_chunk - 1) // q_chunk)
            ids_parts: list[Optional[mx.array]] = [None] * len(best_parts)

            for b0 in range(0, n_blocks, blk_step):
                b1 = min(b0 + blk_step, n_blocks)
                recs = cache.store.read_idx_range(b0, b1)
                kb = mx.array(recs["bk"]).astype(mx.float32)
                kb_t = kb[None, None].swapaxes(-1, -2)
                cols_1d = mx.arange(b0, b1, dtype=mx.int32)

                for qi_idx, s0 in enumerate(range(0, S, q_chunk)):
                    s1 = min(s0 + q_chunk, S)
                    q_sl = q_i[:, :, s0:s1, :]
                    sc = mx.matmul(q_sl, kb_t)
                    sc = mx.maximum(sc, 0.0).sum(axis=1) * inv_sq
                    n_comp_sl = (offset + 1 + mx.arange(s0, s1, dtype=mx.int32)) // r
                    if (offset + s0 + 1) < (b1 * r):
                        sc = mx.where(cols_1d[None, None, :] < n_comp_sl[None, :, None], sc, -mx.inf)
                    cols = mx.broadcast_to(cols_1d[None, None, :], sc.shape)
                    if best_parts[qi_idx] is not None:
                        sc = mx.concatenate([best_parts[qi_idx], sc], axis=-1)
                        cols = mx.concatenate([ids_parts[qi_idx], cols], axis=-1)
                    k_c = min(k_top, int(sc.shape[-1]))
                    if k_c >= int(sc.shape[-1]):
                        best_parts[qi_idx], ids_parts[qi_idx] = sc, cols
                    else:
                        top = mx.argpartition(-sc, k_c - 1, axis=-1)[..., :k_c]
                        best_parts[qi_idx] = mx.take_along_axis(sc, top, axis=-1)
                        ids_parts[qi_idx] = mx.take_along_axis(cols, top, axis=-1)
                    mx.eval(best_parts[qi_idx], ids_parts[qi_idx])

            ids_out = ids_parts[0] if len(ids_parts) == 1 else mx.concatenate(ids_parts, axis=1)
            best_out = best_parts[0] if len(best_parts) == 1 else mx.concatenate(best_parts, axis=1)
            return ids_out, best_out

        def _forward_single_projected(
            self,
            q: mx.array,
            k: mx.array,
            v: mx.array,
            gate: mx.array,
            q_idx: mx.array,
            raw_k_idx: mx.array,
            cache: HKVQwen4LayerCache,
            position_ids: Optional[mx.array] = None,
            apply_o_proj: bool = True,
        ) -> mx.array:
            attn = self._orig
            indexer = attn.indexer
            S = int(q.shape[2])
            r = int(indexer.compress_ratio)
            offset = cache.offset

            if hasattr(attn, "rotary_emb") and hasattr(attn.rotary_emb, "apply_rotary"):
                if position_ids is None:
                    index_positions = mx.arange(offset, offset + S, dtype=mx.int32)[None, :]
                    rope_positions = mx.tile(mx.expand_dims(index_positions, axis=0), (3, 1, 1))
                else:
                    index_positions = position_ids
                    rope_positions = (
                        mx.tile(mx.expand_dims(position_ids, axis=0), (3, 1, 1))
                        if position_ids.ndim == 2
                        else position_ids
                    )
                q, k = attn.rotary_emb.apply_rotary(q, k, rope_positions, unsqueeze_dim=1)
            else:
                index_positions = mx.arange(offset, offset + S, dtype=mx.int32)[None, :]
                q = attn.rope(q, offset=offset)
                k = attn.rope(k, offset=offset)

            all_raw_idx = raw_k_idx if cache.idx_tail is None else mx.concatenate([cache.idx_tail, raw_k_idx], axis=1)
            all_k_tail = k if cache.kv_tail_k is None else mx.concatenate([cache.kv_tail_k, k], axis=2)
            all_v_tail = v if cache.kv_tail_v is None else mx.concatenate([cache.kv_tail_v, v], axis=2)
            if cache.idx_pos_tail is None:
                all_pos_tail = index_positions
            else:
                tp, np_ = cache.idx_pos_tail, index_positions
                if tp.ndim == 3 and np_.ndim == 2:
                    np_ = mx.broadcast_to(np_[None], (tp.shape[0], *np_.shape))
                elif tp.ndim == 2 and np_.ndim == 3:
                    tp = mx.broadcast_to(tp[None], (np_.shape[0], *tp.shape))
                all_pos_tail = mx.concatenate([tp, np_], axis=-1)

            l_tot = int(all_raw_idx.shape[1])
            min_flush_blks = 1 if S > 4 else max(1, min(32, cache.hot_window // (2 * r)))
            n_avail_blks = l_tot // r
            n_new_blks = n_avail_blks if n_avail_blks >= min_flush_blks else 0
            rem = l_tot - n_new_blks * r

            if n_new_blks > 0:
                n_fl = n_new_blks * r
                if hasattr(indexer, "_apply_rope"):
                    nk = indexer.k_layernorm(all_raw_idx[:, :n_fl])[:, None, :, :]
                    nk = indexer._apply_rope(nk, all_pos_tail[..., :n_fl])[:, 0, :, :]
                    blk_keys = (
                        nk.reshape(1, n_new_blks, r, indexer.head_dim)
                        .astype(mx.float32)
                        .mean(axis=2)
                        .astype(raw_k_idx.dtype)
                    )
                else:
                    pooled = (
                        all_raw_idx[:, :n_fl]
                        .reshape(1, n_new_blks, r, indexer.head_dim)
                        .astype(mx.float32)
                        .mean(axis=2)
                        .astype(raw_k_idx.dtype)
                    )
                    blk_keys = indexer.block_rope(indexer.k_layernorm(pooled), offset=cache.n_blocks)
                cache.append_blocks_mx(all_k_tail[:, :, :n_fl, :], all_v_tail[:, :, :n_fl, :], blk_keys)

            if rem > 0:
                cache.idx_tail = mx.contiguous(all_raw_idx[:, n_new_blks * r :, :])
                cache.idx_pos_tail = mx.contiguous(all_pos_tail[..., n_new_blks * r :])
                cache.kv_tail_k = mx.contiguous(all_k_tail[:, :, n_new_blks * r :, :])
                cache.kv_tail_v = mx.contiguous(all_v_tail[:, :, n_new_blks * r :, :])
                if S > 4:
                    mx.eval(cache.idx_tail, cache.idx_pos_tail, cache.kv_tail_k, cache.kv_tail_v)
            else:
                cache.idx_tail = cache.idx_pos_tail = cache.kv_tail_k = cache.kv_tail_v = None

            kv_len = offset + S
            cache.update_hot_mx(k, v, kv_len)
            cache.offset = kv_len

            def _finish(out_arr: mx.array) -> mx.array:
                gated = out_arr.transpose(0, 2, 1, 3).reshape(1, S, -1) * mx.sigmoid(gate)
                return attn.o_proj(gated) if apply_o_proj else gated

            if kv_len <= int(indexer.token_budget):
                if cache.hot_k is not None and cache.hot_start == 0 and int(cache.hot_k.shape[2]) == kv_len:
                    k_all, v_all = cache.hot_k, cache.hot_v
                elif S <= 4:
                    # Cache pre-hot blocks in _dec_k/_dec_v so 513..token_budget decode never re-reads NVMe every step
                    if cache._dec_k is None or (kv_len - 1 - cache._dec_max_pos) > cache.hot_window:
                        n_pre_blks = min(offset // r, cache.n_blocks)
                        blks_pre = np.arange(n_pre_blks, dtype=np.int32)
                        k_pg, v_pg = cache.read_kv_blocks_mx(blks_pre)
                        cache._dec_k = mx.contiguous(k_pg)
                        cache._dec_v = mx.contiguous(v_pg)
                        cache._dec_max_pos = n_pre_blks * r - 1
                        cache._dec_age = 0
                    n_new_since = kv_len - 1 - cache._dec_max_pos
                    if n_new_since > 0 and cache.hot_k is not None:
                        k_all = mx.concatenate([cache._dec_k, cache.hot_k[:, :, -n_new_since:, :]], axis=2)
                        v_all = mx.concatenate([cache._dec_v, cache.hot_v[:, :, -n_new_since:, :]], axis=2)
                    else:
                        k_all, v_all = cache._dec_k, cache._dec_v
                else:
                    blks_all = np.arange(cache.n_blocks, dtype=np.int32)
                    k_all, v_all = cache.read_kv_blocks_mx(blks_all)
                    if cache.kv_tail_k is not None:
                        k_all = mx.concatenate([k_all, cache.kv_tail_k], axis=2)
                        v_all = mx.concatenate([v_all, cache.kv_tail_v], axis=2)
                out = mx.fast.scaled_dot_product_attention(
                    q, k_all, v_all, scale=attn.scale, mask="causal" if S > 1 else None
                )
                return _finish(out)

            def _rot_q_idx() -> mx.array:
                qn = indexer.q_layernorm(q_idx).transpose(0, 2, 1, 3)
                if hasattr(indexer, "_apply_rope"):
                    return indexer._apply_rope(qn, index_positions).astype(mx.float32)
                return indexer.rope(qn, offset=offset).astype(mx.float32)

            if S <= 4:
                if (
                    cache._dec_k is None
                    or cache._dec_age >= cache.refresh_interval
                    or (kv_len - 1 - cache._dec_max_pos) > cache.hot_window
                ):
                    q_i = _rot_q_idx()
                    ids, best = self._score_indexer_streaming_mx(indexer, q_i[:, :, :1, :], cache, offset, S=1)
                    n_pre_blks = min(offset // r, cache.n_blocks)
                    u_blks = _select_qwen4_decode_blocks(
                        np.asarray(ids[0, 0], dtype=np.int32),
                        np.asarray(best[0, 0], dtype=np.float32),
                        n_pre_blks,
                    )
                    k_pg, v_pg = cache.read_kv_blocks_mx(u_blks)
                    cache._dec_k = mx.contiguous(k_pg)
                    cache._dec_v = mx.contiguous(v_pg)
                    cache._dec_max_pos = n_pre_blks * r - 1
                    cache._dec_age = 0

                n_new_since = kv_len - 1 - cache._dec_max_pos
                if n_new_since > 0 and cache.hot_k is not None:
                    k_att = mx.concatenate([cache._dec_k, cache.hot_k[:, :, -n_new_since:, :]], axis=2)
                    v_att = mx.concatenate([cache._dec_v, cache.hot_v[:, :, -n_new_since:, :]], axis=2)
                else:
                    k_att, v_att = cache._dec_k, cache._dec_v
                cache._dec_age += 1
                sdpa_mask = "causal" if S > 1 else None
                out = mx.fast.scaled_dot_product_attention(q, k_att, v_att, scale=attn.scale, mask=sdpa_mask)
                return _finish(out)

            # Chunked prefill (S > 4, kv_len > token_budget)
            cache.invalidate_decode_working_set()
            q_i = _rot_q_idx()
            if S >= 64:
                mx.eval(q, gate, q_i)
                if kv_len >= 16384:
                    mx.clear_cache()
            ids, best = self._score_indexer_streaming_mx(indexer, q_i, cache, offset, S=S)
            n_complete = (offset + 1 + mx.arange(S, dtype=mx.int32)) // r
            ids_full = mx.concatenate([ids, n_complete[None, :, None]], axis=-1)
            picked = mx.concatenate([best > -mx.inf, mx.ones((1, S, 1), dtype=mx.bool_)], axis=-1)
            mx.eval(ids_full, picked, best)

            ids_np = np.asarray(ids_full[0], dtype=np.int32)
            pick_np = np.asarray(picked[0], dtype=np.bool_)
            best_np = np.asarray(best[0], dtype=np.float32)
            valid_complete = pick_np & (ids_np >= 0) & (ids_np < cache.n_blocks)
            u_blks = np.unique(ids_np[valid_complete]).astype(np.int32)

            if S > 64 and u_blks.size > cache.max_fetch_blocks:
                loc_lo = max(0, (offset // r) - 64)
                loc_u = u_blks[u_blks >= loc_lo]
                cold_ids = ids_np[valid_complete]
                cold_ids = cold_ids[cold_ids < loc_lo]
                rem_budget = max(512, cache.max_fetch_blocks - int(loc_u.size))
                if cold_ids.size > 0:
                    uniq_c, cnts = np.unique(cold_ids, return_counts=True)
                    if uniq_c.size > rem_budget:
                        top_c = np.argpartition(-cnts, rem_budget - 1)[:rem_budget]
                        kept_cold = uniq_c[top_c]
                    else:
                        kept_cold = uniq_c
                    u_blks = np.unique(np.concatenate([kept_cold, loc_u])).astype(np.int32)
                else:
                    u_blks = loc_u
                in_u = np.isin(ids_np, u_blks)
                pick_np = pick_np & (in_u | (ids_np == cache.n_blocks))

            dec_prime_blks: Optional[np.ndarray] = None
            if S <= 64 and cache.n_blocks > 0:
                dec_prime_blks = _select_qwen4_decode_blocks(
                    ids_np[-1, : best_np.shape[1]], best_np[-1], cache.n_blocks
                )
                u_blks = np.unique(np.concatenate([u_blks, dec_prime_blks])).astype(np.int32)

            k_cmp, v_cmp = cache.read_kv_blocks_mx(u_blks)
            if cache.kv_tail_k is not None:
                k_cmp = mx.concatenate([k_cmp, cache.kv_tail_k], axis=2)
                v_cmp = mx.concatenate([v_cmp, cache.kv_tail_v], axis=2)
            cmp_len = int(k_cmp.shape[2])

            u_len = int(u_blks.shape[0])
            pos_in_u = np.searchsorted(u_blks, np.clip(ids_np, 0, max(0, cache.n_blocks - 1)))
            local_blk = np.where(ids_np == cache.n_blocks, u_len, pos_in_u).astype(np.int32)

            ar = np.arange(r, dtype=np.int32)[None, None, :]
            glob_tok = (ids_np[:, :, None] * r + ar).reshape(S, -1)
            loc_tok = (local_blk[:, :, None] * r + ar).reshape(S, -1)
            q_pos_np = np.arange(offset, kv_len, dtype=np.int32)[:, None]
            valid_tok = np.repeat(pick_np, r, axis=-1) & (glob_tok <= q_pos_np) & (loc_tok < cmp_len)
            loc_tok_safe = np.clip(loc_tok, 0, max(0, cmp_len - 1)).astype(np.int32)

            if hasattr(attn, "_sparse_attention"):
                out = attn._sparse_attention(q, k_cmp, v_cmp, mx.array(loc_tok_safe[None]), mx.array(valid_tok[None]))
            else:
                sel_mask = np.zeros((S, cmp_len), dtype=np.bool_)
                rows_idx = np.broadcast_to(np.arange(S, dtype=np.int32)[:, None], loc_tok_safe.shape)
                sel_mask[rows_idx[valid_tok], loc_tok_safe[valid_tok]] = True
                empty_rows = ~np.any(sel_mask, axis=1)
                if np.any(empty_rows):
                    sel_mask[empty_rows, max(0, cmp_len - 1)] = True
                out = mx.fast.scaled_dot_product_attention(
                    q, k_cmp, v_cmp, scale=attn.scale, mask=mx.array(sel_mask[None, None, :, :])
                )

            if S <= 64 and cmp_len > 0 and dec_prime_blks is not None and dec_prime_blks.size > 0:
                q_loc_b = np.searchsorted(u_blks, dec_prime_blks)
                q_loc_t = (q_loc_b[:, None] * r + np.arange(r, dtype=np.int32)[None, :]).reshape(-1)
                q_loc_t = q_loc_t[q_loc_t < u_len * r]
                if cache.kv_tail_k is not None:
                    q_loc_t = np.concatenate([q_loc_t, np.arange(u_len * r, cmp_len, dtype=np.int32)])
                u_loc = mx.array(np.unique(q_loc_t).astype(np.int32))
                k_dec = mx.contiguous(mx.take(k_cmp, u_loc, axis=2))
                v_dec = mx.contiguous(mx.take(v_cmp, u_loc, axis=2))
                mx.eval(k_dec, v_dec)
                cache._dec_k = k_dec
                cache._dec_v = v_dec
                cache._dec_max_pos = kv_len - 1
                cache._dec_age = 0

            res = _finish(out)
            if S >= 64 and kv_len >= 8192 and apply_o_proj:
                mx.eval(res)
                if kv_len >= 16384:
                    mx.clear_cache()
            return res

        def _project_qkv_idx(self, x: mx.array):
            attn = self._orig
            indexer = attn.indexer
            B, S, _ = x.shape
            n_heads = int(getattr(attn, "num_attention_heads", getattr(attn, "n_heads", 16)))
            n_kv_heads = int(getattr(attn, "num_key_value_heads", getattr(attn, "n_kv_heads", 2)))
            q_raw = attn.q_proj(x).reshape(B, S, n_heads, 2, -1)
            q = attn.q_norm(q_raw[:, :, :, 0, :]).transpose(0, 2, 1, 3)
            gate = q_raw[:, :, :, 1, :].reshape(B, S, -1)
            k = attn.k_norm(attn.k_proj(x).reshape(B, S, n_kv_heads, -1)).transpose(0, 2, 1, 3)
            v = attn.v_proj(x).reshape(B, S, n_kv_heads, -1).transpose(0, 2, 1, 3)
            qk_idx = indexer.index_qk_proj(x)
            split = int(indexer.n_heads) * int(indexer.head_dim)
            q_idx = qk_idx[..., :split].reshape(B, S, indexer.n_heads, indexer.head_dim)
            raw_k_idx = qk_idx[..., split:].reshape(B, S, indexer.head_dim)
            return q, k, v, gate, q_idx, raw_k_idx

        def __call__(
            self,
            x: mx.array,
            mask: Any = None,
            cache: Any = None,
            position_ids: Optional[mx.array] = None,
            position_embeddings: Any = None,
            target_verify: bool = False,
            **kwargs: Any,
        ) -> mx.array:
            del position_embeddings, target_verify, kwargs
            if isinstance(cache, HKVQwen4LayerCache):
                q, k, v, gate, q_idx, raw_k_idx = self._project_qkv_idx(x)
                return self._forward_single_projected(
                    q, k, v, gate, q_idx, raw_k_idx, cache, position_ids=position_ids, apply_o_proj=True
                )
            if isinstance(cache, HKVBatchCache):
                # Run q_proj, k_proj, v_proj, index_qk_proj ONCE across [B, S, H] and o_proj ONCE at the end!
                q, k, v, gate, q_idx, raw_k_idx = self._project_qkv_idx(x)
                gated_outs = []
                for i, slot in enumerate(cache.slots):
                    pid_i = None
                    if position_ids is not None:
                        pid_i = position_ids[:, i : i + 1, :] if position_ids.ndim == 3 else position_ids[i : i + 1, :]
                    gated_outs.append(
                        self._forward_single_projected(
                            q[i : i + 1],
                            k[i : i + 1],
                            v[i : i + 1],
                            gate[i : i + 1],
                            q_idx[i : i + 1],
                            raw_k_idx[i : i + 1],
                            slot,
                            position_ids=pid_i,
                            apply_o_proj=False,
                        )
                    )
                return self._orig.o_proj(mx.concatenate(gated_outs, axis=0))
            return self._orig(x, mask=mask, cache=cache, position_ids=position_ids)

    class HKVMistral5DSAAttention(nn.Module):
        """Zero-weight-copy Nuemac v3 wrapper over Mistral 5 NoPE `MistralSparseMQAAttention`.

        Ports HorizonKV's `F_NOCACHE` NVMe Direct-I/O L4 cold store to Mistral 5's 8 DSA layers:
          - Cuts active GPU KV from ~1.30 GiB / 256K slot down to ~16 MiB / slot across all 8 DSA layers.
          - Supports both indexer-owning DSA layers and `shared_topk_idx` layers.
          - Supports continuous batching (`HKVBatchCache`).
        """

        def __init__(self, orig_attn: nn.Module):
            super().__init__()
            self._orig = orig_attn

        @property
        def indexer(self):
            return getattr(self._orig, "indexer", None)

        @property
        def has_indexer(self):
            return getattr(self._orig, "has_indexer", False)

        def _score_dsa_streaming_mx(
            self,
            q_idx: mx.array,   # (1, S, H_idx, Di)
            weights: mx.array, # (1, S, H_idx) float32
            cache: HKVMistral5DSALayerCache,
            offset: int,
            topk: int,
            q_chunk: int = 64,
        ) -> tuple[mx.array, mx.array]:
            n_toks = cache.n_blocks
            S = int(q_idx.shape[1])
            k_top = min(int(topk), n_toks)
            q_h = q_idx.transpose(0, 2, 1, 3).astype(mx.float32)  # (1, H_idx, S, Di)
            w_h = weights.transpose(0, 2, 1)[..., None]            # (1, H_idx, S, 1)
            blk_step = min(cache.chunk_blocks, 32768)

            best_parts: list[Optional[mx.array]] = [None] * ((S + q_chunk - 1) // q_chunk)
            ids_parts: list[Optional[mx.array]] = [None] * len(best_parts)

            for b0 in range(0, n_toks, blk_step):
                b1 = min(b0 + blk_step, n_toks)
                recs = cache.store.read_idx_range(b0, b1)
                kb = mx.array(recs["bk"]).astype(mx.float32)  # (cnt, Di)
                kb_t = kb[None, None].swapaxes(-1, -2)        # (1, 1, Di, cnt)
                cols_1d = mx.arange(b0, b1, dtype=mx.int32)

                for qi_idx, s0 in enumerate(range(0, S, q_chunk)):
                    s1 = min(s0 + q_chunk, S)
                    dots = mx.matmul(q_h[:, :, s0:s1, :], kb_t)
                    sc = mx.sum(mx.maximum(dots, 0.0) * w_h[:, :, s0:s1, :], axis=1)  # (1, qs, cnt)
                    if b1 > (offset + s0):
                        q_pos = (offset + mx.arange(s0, s1, dtype=mx.int32))[None, :, None]
                        sc = mx.where(cols_1d[None, None, :] <= q_pos, sc, -mx.inf)
                    cols = mx.broadcast_to(cols_1d[None, None, :], sc.shape)
                    if best_parts[qi_idx] is not None:
                        sc = mx.concatenate([best_parts[qi_idx], sc], axis=-1)
                        cols = mx.concatenate([ids_parts[qi_idx], cols], axis=-1)
                    k_c = min(k_top, int(sc.shape[-1]))
                    if k_c >= int(sc.shape[-1]):
                        best_parts[qi_idx], ids_parts[qi_idx] = sc, cols
                    else:
                        top = mx.argpartition(-sc, k_c - 1, axis=-1)[..., :k_c]
                        best_parts[qi_idx] = mx.take_along_axis(sc, top, axis=-1)
                        ids_parts[qi_idx] = mx.take_along_axis(cols, top, axis=-1)
                    mx.eval(best_parts[qi_idx], ids_parts[qi_idx])

            ids_out = ids_parts[0] if len(ids_parts) == 1 else mx.concatenate(ids_parts, axis=1)
            best_out = best_parts[0] if len(best_parts) == 1 else mx.concatenate(best_parts, axis=1)
            return ids_out, best_out

        def _project_qkv_dsa(self, x: mx.array, idx_dim: int):
            attn = self._orig
            indexer = attn.indexer
            B, S, _ = x.shape
            qkv = attn.qkv_proj(x)
            queries, keys, values = mx.split(qkv, [attn.q_size, attn.q_size + attn.k_size], axis=-1)
            queries = queries.reshape(B, S, attn.num_heads, attn.head_dim).transpose(0, 2, 1, 3)
            keys = keys.reshape(B, S, attn.num_kv_heads, attn.head_dim).transpose(0, 2, 1, 3)
            values = values.reshape(B, S, attn.num_kv_heads, attn.v_head_dim).transpose(0, 2, 1, 3)
            if indexer is not None:
                q_idx = indexer.wq_b(indexer.q_input_norm(x)).reshape(B, S, indexer.n_heads, indexer.head_dim)
                k_idx = indexer.k_norm(indexer.wk(x)).reshape(B, S, indexer.head_dim)
                weights = indexer.weights_proj(x).astype(mx.float32) * float(indexer.weights_scale)
            else:
                q_idx = weights = None
                k_idx = mx.zeros((B, S, idx_dim), dtype=keys.dtype)
            return queries, keys, values, q_idx, k_idx, weights

        def _forward_single_projected(
            self,
            queries: mx.array,
            keys: mx.array,
            values: mx.array,
            q_idx: Optional[mx.array],
            k_idx: mx.array,
            weights: Optional[mx.array],
            cache: HKVMistral5DSALayerCache,
            shared_topk_idx: Optional[mx.array] = None,
            apply_o_proj: bool = True,
        ) -> tuple[mx.array, Optional[mx.array]]:
            attn = self._orig
            indexer = attn.indexer
            S = int(queries.shape[2])
            offset = cache.offset
            topk = int(indexer.index_topk) if indexer is not None else 2048

            # Spill to NVMe in >= 128-token batches during decode (zero per-layer mx.eval() stalls!)
            all_k_tail = keys if cache.kv_tail_k is None else mx.concatenate([cache.kv_tail_k, keys], axis=2)
            all_v_tail = values if cache.kv_tail_v is None else mx.concatenate([cache.kv_tail_v, values], axis=2)
            all_idx_tail = k_idx if cache.idx_tail is None else mx.concatenate([cache.idx_tail, k_idx], axis=1)
            l_tot = int(all_idx_tail.shape[1])
            min_flush = 1 if S > 4 else max(1, min(128, cache.hot_window // 2))
            if l_tot >= min_flush:
                cache.append_blocks_mx(all_k_tail, all_v_tail, all_idx_tail)
                cache.kv_tail_k = cache.kv_tail_v = cache.idx_tail = None
            else:
                cache.kv_tail_k = all_k_tail
                cache.kv_tail_v = all_v_tail
                cache.idx_tail = all_idx_tail
            kv_len = offset + S
            cache.update_hot_mx(keys, values, kv_len)
            cache.offset = kv_len

            def _finish(out_arr: mx.array) -> mx.array:
                flat = out_arr.transpose(0, 2, 1, 3).reshape(1, S, -1)
                return attn.o_proj(flat) if apply_o_proj else flat

            if kv_len <= topk:
                if cache.hot_k is not None and cache.hot_start == 0 and int(cache.hot_k.shape[2]) == kv_len:
                    k_all, v_all = cache.hot_k, cache.hot_v
                elif S <= 4:
                    # Cache pre-hot blocks in _dec_k/_dec_v so prompts <= topk never re-read NVMe every decode step
                    if cache._dec_k is None or (kv_len - 1 - cache._dec_max_pos) > cache.hot_window:
                        n_pre = min(offset, cache.n_blocks)
                        blks_pre = np.arange(n_pre, dtype=np.int32)
                        k_pg, v_pg = cache.read_kv_blocks_mx(blks_pre)
                        cache._dec_k = mx.contiguous(k_pg)
                        cache._dec_v = mx.contiguous(v_pg)
                        cache._dec_max_pos = n_pre - 1
                        cache._dec_age = 0
                    n_new = kv_len - 1 - cache._dec_max_pos
                    if n_new > 0 and cache.hot_k is not None:
                        k_all = mx.concatenate([cache._dec_k, cache.hot_k[:, :, -n_new:, :]], axis=2)
                        v_all = mx.concatenate([cache._dec_v, cache.hot_v[:, :, -n_new:, :]], axis=2)
                    else:
                        k_all, v_all = cache._dec_k, cache._dec_v
                else:
                    blks_all = np.arange(cache.n_blocks, dtype=np.int32)
                    k_all, v_all = cache.read_kv_blocks_mx(blks_all)
                    if cache.kv_tail_k is not None:
                        k_all = mx.concatenate([k_all, cache.kv_tail_k], axis=2)
                        v_all = mx.concatenate([v_all, cache.kv_tail_v], axis=2)
                out = mx.fast.scaled_dot_product_attention(
                    queries, k_all, v_all, scale=attn.scale, mask="causal" if S > 1 else None
                )
                return _finish(out), None

            if S <= 4:
                topk_out: Optional[mx.array] = shared_topk_idx
                if (
                    cache._dec_k is None
                    or cache._dec_age >= cache.refresh_interval
                    or (kv_len - 1 - cache._dec_max_pos) > cache.hot_window
                ):
                    if indexer is not None:
                        ids, best = self._score_dsa_streaming_mx(q_idx[:, :1], weights[:, :1], cache, offset, topk)
                        topk_out = ids
                        ids_np = np.asarray(ids[0, 0], dtype=np.int32)
                        best_np = np.asarray(best[0, 0], dtype=np.float32)
                        n_pre = min(offset, cache.n_blocks)
                        picked = ids_np[np.isfinite(best_np) & (ids_np >= 0) & (ids_np < n_pre)]
                    elif shared_topk_idx is not None:
                        n_pre = min(offset, cache.n_blocks)
                        ids_np = np.asarray(shared_topk_idx[0, 0], dtype=np.int32)
                        picked = ids_np[(ids_np >= 0) & (ids_np < n_pre)]
                    else:
                        n_pre = min(offset, cache.n_blocks)
                        picked = np.arange(max(0, n_pre - topk), n_pre, dtype=np.int32)
                    loc = np.arange(max(0, n_pre - 64), n_pre, dtype=np.int32)
                    u_toks = np.unique(np.concatenate([picked, loc])).astype(np.int32)
                    k_pg, v_pg = cache.read_kv_blocks_mx(u_toks)
                    cache._dec_k = mx.contiguous(k_pg)
                    cache._dec_v = mx.contiguous(v_pg)
                    cache._dec_max_pos = n_pre - 1
                    cache._dec_age = 0

                n_new = kv_len - 1 - cache._dec_max_pos
                if n_new > 0 and cache.hot_k is not None:
                    k_att = mx.concatenate([cache._dec_k, cache.hot_k[:, :, -n_new:, :]], axis=2)
                    v_att = mx.concatenate([cache._dec_v, cache.hot_v[:, :, -n_new:, :]], axis=2)
                else:
                    k_att, v_att = cache._dec_k, cache._dec_v
                cache._dec_age += 1
                sdpa_mask = "causal" if S > 1 else None
                out = mx.fast.scaled_dot_product_attention(queries, k_att, v_att, scale=attn.scale, mask=sdpa_mask)
                return _finish(out), topk_out

            # Chunked prefill (S > 4, kv_len > topk)
            cache.invalidate_decode_working_set()
            if S >= 64:
                mx.eval(queries)
                if kv_len >= 16384:
                    mx.clear_cache()
            if indexer is not None:
                ids, best = self._score_dsa_streaming_mx(q_idx, weights, cache, offset, topk)
                topk_out = ids
                ids_np = np.asarray(ids[0], dtype=np.int32)
                valid_np = np.isfinite(np.asarray(best[0], dtype=np.float32)) & (ids_np >= 0) & (ids_np < cache.n_blocks)
            elif shared_topk_idx is not None:
                topk_out = shared_topk_idx
                ids_np = np.asarray(shared_topk_idx[0], dtype=np.int32)
                valid_np = (ids_np >= 0) & (ids_np < cache.n_blocks)
            else:
                topk_out = None
                ids_np = np.broadcast_to(
                    np.arange(max(0, cache.n_blocks - topk), cache.n_blocks, dtype=np.int32)[None, :], (S, topk)
                ).copy()
                valid_np = np.ones_like(ids_np, dtype=np.bool_)

            u_toks = np.unique(ids_np[valid_np]).astype(np.int32)
            if S > 64 and u_toks.size > cache.max_fetch_blocks:
                loc_lo = max(0, offset - 256)
                loc_u = u_toks[u_toks >= loc_lo]
                cold = ids_np[valid_np]
                cold = cold[cold < loc_lo]
                rem_budget = max(512, cache.max_fetch_blocks - int(loc_u.size))
                if cold.size > 0:
                    uc, cnts = np.unique(cold, return_counts=True)
                    kept = uc[np.argpartition(-cnts, rem_budget - 1)[:rem_budget]] if uc.size > rem_budget else uc
                    u_toks = np.unique(np.concatenate([kept, loc_u])).astype(np.int32)
                else:
                    u_toks = loc_u
                valid_np = valid_np & np.isin(ids_np, u_toks)

            k_cmp, v_cmp = cache.read_kv_blocks_mx(u_toks)
            cmp_len = int(k_cmp.shape[2])
            loc_idx = np.searchsorted(u_toks, np.clip(ids_np, 0, max(0, cache.n_blocks - 1))).astype(np.int32)
            q_pos_np = np.arange(offset, kv_len, dtype=np.int32)[:, None]
            valid_tok = valid_np & (ids_np <= q_pos_np) & (loc_idx < cmp_len)
            loc_safe = np.clip(loc_idx, 0, max(0, cmp_len - 1)).astype(np.int32)

            sel_mask = np.zeros((S, cmp_len), dtype=np.bool_)
            rows_idx = np.broadcast_to(np.arange(S, dtype=np.int32)[:, None], loc_safe.shape)
            sel_mask[rows_idx[valid_tok], loc_safe[valid_tok]] = True
            empty_rows = ~np.any(sel_mask, axis=1)
            if np.any(empty_rows):
                sel_mask[empty_rows, max(0, cmp_len - 1)] = True
            out = mx.fast.scaled_dot_product_attention(
                queries, k_cmp, v_cmp, scale=attn.scale, mask=mx.array(sel_mask[None, None, :, :])
            )

            if S <= 64 and cmp_len > 0:
                last_loc = np.unique(loc_safe[-1][valid_tok[-1]]).astype(np.int32)
                if last_loc.size > 0:
                    u_loc = mx.array(last_loc)
                    cache._dec_k = mx.contiguous(mx.take(k_cmp, u_loc, axis=2))
                    cache._dec_v = mx.contiguous(mx.take(v_cmp, u_loc, axis=2))
                    mx.eval(cache._dec_k, cache._dec_v)
                    cache._dec_max_pos = kv_len - 1
                    cache._dec_age = 0

            res = _finish(out)
            if S >= 64 and kv_len >= 8192 and apply_o_proj:
                mx.eval(res)
                if kv_len >= 16384:
                    mx.clear_cache()
            return res, topk_out

        def __call__(
            self,
            x: mx.array,
            mask: Any = None,
            cache: Any = None,
            shared_topk_idx: Optional[mx.array] = None,
        ) -> tuple[mx.array, Optional[mx.array]]:
            if isinstance(cache, HKVMistral5DSALayerCache):
                queries, keys, values, q_idx, k_idx, weights = self._project_qkv_dsa(x, cache.idx_dim)
                return self._forward_single_projected(
                    queries, keys, values, q_idx, k_idx, weights, cache, shared_topk_idx=shared_topk_idx, apply_o_proj=True
                )
            if isinstance(cache, HKVBatchCache):
                # Run qkv_proj, indexer projections ONCE across [B, S, H] and o_proj ONCE at the end (24x less DRAM traffic!)
                queries, keys, values, q_idx, k_idx, weights = self._project_qkv_dsa(x, cache.slots[0].idx_dim)
                outs, topks = [], []
                for i, slot in enumerate(cache.slots):
                    st = shared_topk_idx[i : i + 1] if shared_topk_idx is not None else None
                    qi = q_idx[i : i + 1] if q_idx is not None else None
                    wi = weights[i : i + 1] if weights is not None else None
                    o, tk = self._forward_single_projected(
                        queries[i : i + 1],
                        keys[i : i + 1],
                        values[i : i + 1],
                        qi,
                        k_idx[i : i + 1],
                        wi,
                        slot,
                        shared_topk_idx=st,
                        apply_o_proj=False,
                    )
                    outs.append(o)
                    if tk is not None:
                        topks.append(tk)
                tk_all = mx.concatenate(topks, axis=0) if len(topks) == len(cache.slots) else None
                return self._orig.o_proj(mx.concatenate(outs, axis=0)), tk_all
            return self._orig(x, mask=mask, cache=cache, shared_topk_idx=shared_topk_idx)


def patch_qwen4_hkv(lm_model: Any) -> int:
    """Wrap Qwen4 full-attention layers with `HKVQwen4Attention` (zero weight copy, idempotent)."""
    if not _HAS_MLX:
        raise RuntimeError("patch_qwen4_hkv requires MLX")
    patched = 0
    for layer in lm_model.layers:
        is_linear = getattr(layer, "is_linear", None)
        is_full = (not is_linear) if is_linear is not None else (getattr(layer, "layer_type", None) == "full_attention")
        if is_full and hasattr(layer, "self_attn"):
            if not isinstance(layer.self_attn, HKVQwen4Attention):
                layer.self_attn = HKVQwen4Attention(layer.self_attn)
            patched += 1
    log.info("hkv_l4: patched %d Qwen4 QSA full-attention layers", patched)
    return patched


def patch_mistral5_hkv(lm_model: Any) -> int:
    """Wrap all Mistral 5 non-linear DSA sparse-MQA layers (both indexer-owning and shared_topk_idx)."""
    if not _HAS_MLX:
        raise RuntimeError("patch_mistral5_hkv requires MLX")
    patched = 0
    for layer in lm_model.layers:
        is_linear = getattr(layer, "is_linear_attention", None)
        is_dsa = (not is_linear) if is_linear is not None else (
            bool(getattr(layer, "has_indexer", False))
            or (hasattr(layer, "self_attn") and getattr(layer.self_attn, "indexer", None) is not None)
        )
        if is_dsa and hasattr(layer, "self_attn"):
            if not isinstance(layer.self_attn, HKVMistral5DSAAttention):
                layer.self_attn = HKVMistral5DSAAttention(layer.self_attn)
            patched += 1
    log.info("hkv_l4: patched %d Mistral 5 DSA sparse-MQA layers", patched)
    return patched


def make_slot_disk_dir(cfg: HKVConfig, prefix: str = "slot") -> Optional[Path]:
    if cfg.disk_dir is None:
        return None
    d = cfg.disk_dir / f"{prefix}-{uuid.uuid4().hex[:12]}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def hkv_cache_stats(caches: Sequence[Any]) -> dict[str, float]:
    """Exact byte breakdown across HKV L4 layers + linear SSM/GDP layers."""
    hkv_gpu = 0
    lin_gpu = 0
    l4_host = 0
    l4_disk = 0
    for c in caches:
        if isinstance(c, _HKVLayerBase):
            hkv_gpu += c.gpu_kv_bytes()
            l4_host += c.host_bytes()
            l4_disk += c.disk_bytes()
        elif hasattr(c, "cache") and isinstance(c.cache, list):
            for a in c.cache:
                if a is not None and hasattr(a, "nbytes"):
                    lin_gpu += int(a.nbytes)
    return {
        "hkv_gpu_kv_mib": round(hkv_gpu / (1024**2), 3),
        "linear_ssm_gpu_mib": round(lin_gpu / (1024**2), 3),
        "total_gpu_state_mib": round((hkv_gpu + lin_gpu) / (1024**2), 3),
        "l4_host_mib": round(l4_host / (1024**2), 4),
        "l4_nvme_mib": round(l4_disk / (1024**2), 3),
    }


def save_hkv_session(caches: Sequence[Any], session_dir: Path) -> Path:
    """Persist HKV NVMe L4 metadata + O(1) hot windows + linear SSM/GDP states for instant cold resume."""
    sdir = Path(session_dir)
    sdir.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    layers_meta: list[dict[str, Any]] = []

    for li, c in enumerate(caches):
        if isinstance(c, _HKVLayerBase):
            if not c.is_disk or c.disk_path is None:
                raise ValueError("save_hkv_session requires disk-backed HKV caches (disk_path != None)")
            c.store.persist_files()
            meta_l: dict[str, Any] = {
                "type": f"hkv_{c.family}",
                "family": c.family,
                "layer_idx": li,
                "offset": int(c.offset),
                "n_blocks": int(c.n_blocks),
                "hot_start": int(c.hot_start),
                "n_kv_heads": int(c.n_kv_heads),
                "head_dim": int(c.head_dim),
                "v_head_dim": int(c.v_head_dim),
                "idx_dim": int(c.idx_dim),
                "compress_ratio": int(c.r),
                "hot_window": int(c.hot_window),
                "refresh_interval": int(c.refresh_interval),
                "max_fetch_blocks": int(c.max_fetch_blocks),
                "disk_path": str(c.disk_path),
            }
            for attr in ("hot_k", "hot_v", "kv_tail_k", "kv_tail_v", "idx_tail"):
                arr = getattr(c, attr)
                if arr is not None:
                    if _HAS_MLX and isinstance(arr, mx.array):
                        arrays[f"L{li:02d}_{attr}"] = np.asarray(arr.astype(mx.float16))
                    else:
                        arrays[f"L{li:02d}_{attr}"] = np.asarray(arr, dtype=np.float16)
                    meta_l[f"has_{attr}"] = True
            layers_meta.append(meta_l)
        elif hasattr(c, "cache") and isinstance(c.cache, list):
            meta_l = {"type": "linear_arrays", "layer_idx": li, "n_slots": len(c.cache)}
            for si, x in enumerate(c.cache):
                if x is not None:
                    if _HAS_MLX and isinstance(x, mx.array):
                        arrays[f"L{li:02d}_s{si}"] = np.asarray(x.astype(mx.float32) if x.dtype == mx.bfloat16 else x)
                        meta_l[f"slot_{si}_dtype"] = str(x.dtype)
                    else:
                        arrays[f"L{li:02d}_s{si}"] = np.asarray(x)
                        meta_l[f"slot_{si}_dtype"] = str(np.asarray(x).dtype)
            layers_meta.append(meta_l)
        else:
            layers_meta.append({"type": "other", "layer_idx": li})

    np.savez(sdir / "state.npz", **arrays)
    (sdir / "meta.json").write_text(json.dumps({"version": 1, "layers": layers_meta}, indent=2), encoding="utf-8")
    return sdir


def load_hkv_session(session_dir: Path, *, refresh_interval: Optional[int] = None) -> list[Any]:
    """Re-open a persisted HKV NVMe L4 session with zero re-prefill."""
    sdir = Path(session_dir)
    meta = json.loads((sdir / "meta.json").read_text(encoding="utf-8"))
    npz = np.load(sdir / "state.npz")
    caches: list[Any] = []

    for lm in meta["layers"]:
        li = int(lm["layer_idx"])
        kind = lm["type"]
        if kind in ("hkv_qwen4", "hkv_mistral5"):
            cls = HKVQwen4LayerCache if kind == "hkv_qwen4" else HKVMistral5DSALayerCache
            ri = int(lm["refresh_interval"]) if refresh_interval is None else max(1, int(refresh_interval))
            c = cls(
                n_kv_heads=int(lm["n_kv_heads"]),
                head_dim=int(lm["head_dim"]),
                v_head_dim=int(lm.get("v_head_dim", lm["head_dim"])),
                idx_dim=int(lm["idx_dim"]),
                compress_ratio=int(lm["compress_ratio"]),
                disk_path=Path(lm["disk_path"]),
                hot_window=int(lm["hot_window"]),
                refresh_interval=ri,
                max_fetch_blocks=int(lm.get("max_fetch_blocks", 2560)),
                unlink_on_close=False,
                attach_existing=True,
                n_blocks=int(lm["n_blocks"]),
            )
            c.offset = int(lm["offset"])
            c.hot_start = int(lm["hot_start"])
            for attr in ("hot_k", "hot_v", "kv_tail_k", "kv_tail_v", "idx_tail"):
                if lm.get(f"has_{attr}"):
                    raw = npz[f"L{li:02d}_{attr}"]
                    setattr(c, attr, mx.array(raw, dtype=c.dtype) if _HAS_MLX else raw.astype(np.float32))
            caches.append(c)
        elif kind == "linear_arrays":
            n_slots = int(lm["n_slots"])
            if _HAS_MLX:
                from mlx_lm.models.cache import ArraysCache

                ac = ArraysCache(n_slots)
                for si in range(n_slots):
                    k = f"L{li:02d}_s{si}"
                    if k in npz:
                        dt_s = lm.get(f"slot_{si}_dtype", "")
                        dt = mx.bfloat16 if "bfloat16" in dt_s else (mx.float16 if "float16" in dt_s else None)
                        arr = mx.array(npz[k])
                        ac.cache[si] = arr.astype(dt) if dt is not None else arr
                caches.append(ac)
            else:
                # Pure-Python stand-in for non-MLX unit tests
                class _SimpleArrays:
                    def __init__(self, slots):
                        self.cache = slots

                slots = [npz[f"L{li:02d}_s{si}"] if f"L{li:02d}_s{si}" in npz else None for si in range(n_slots)]
                caches.append(_SimpleArrays(slots))
        else:
            caches.append(None)
    return caches


def close_hkv_cache(caches: Sequence[Any]) -> None:
    for c in caches:
        if isinstance(c, _HKVLayerBase):
            c.close()
        elif isinstance(c, HKVBatchCache):
            for s in c.slots:
                s.close()
