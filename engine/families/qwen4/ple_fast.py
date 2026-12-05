"""Faster host gather for oMLX's SSD-backed n-gram (PLE) table at decode sizes.

Qwen4's PLE layer (layer 2) looks up rows of a 128-shard table that stays on disk (mmap). oMLX's reader plans each
call shard by shard and, per touched shard and tensor family (weight, scales, biases), issues one madvise per row
and one numpy copy: about 0.8 ms per decode step for one request and 3.7 ms for eight (measured on an M4 Max). The
step waits for that on the CPU while the GPU idles, so it is paid in full every step.

This replaces the plan's per-shard checks with one check at first use, and the copies with one vectorized byte
gather per file and family, advising (MADV_WILLNEED) only rows on pages it has not touched yet, so a cold step's
page faults still overlap and a warm step makes no system call. It reads the same bytes into the same buffers, so the
output is bit-identical; past MAX_ROWS rows (prefill chunks) oMLX's own reader runs.

Credit: the table layout, reader and plan are oMLX's (omlx/patches/mlx_vlm_qwen4_exp_compat); this only changes how
the rows are copied."""
import logging
import mmap
import os
import time

import numpy as np

log = logging.getLogger("nuemac.qwen4")

MAX_ROWS = 2048
_PAGE = os.sysconf("SC_PAGE_SIZE")
_REARM_FLOOR, _REARM_PER_ROW = 0.002, 20e-6   # a warm copy is ~0.1 ms for 256 rows; drive reads are ~100x that
_state = {"rearm": 0.0}


def _seen(rd):
    """Pages of this file the fast gather has touched (advised or copied)."""
    s = rd.__dict__.get("_nuemac_seen")
    if s is None:
        s = rd.__dict__["_nuemac_seen"] = np.zeros(1 + (len(rd._mapping) - 1) // _PAGE, bool)
    return s
_NP = {"BF16": np.dtype("<u2"), "F16": np.dtype("<f2"), "F32": np.dtype("<f4"), "U32": np.dtype("<u4"),
       "F8_E4M3": np.dtype("u1")}
_installed = False


def _table(self):
    """Per family: file index and byte offset of every shard, row bytes, numpy dtype; None if shards differ."""
    tab = self.__dict__.get("_nuemac_fast")
    if tab is not None:
        return tab or None
    specs = [self._shard_specs[i] for i in range(len(self.shard_sizes))]
    bits, gs = specs[0][3], specs[0][4]
    families = [0] if bits is None else [0, 1, 2]
    readers = []
    out = {"families": families, "readers": readers}
    ok = all(s[3:] == (bits, gs) for s in specs)
    for f in families if ok else ():
        fidx = np.empty(len(specs), np.int32)
        base = np.empty(len(specs), np.int64)
        row_bytes = dtype = None
        for i, s in enumerate(specs):
            rd = self._tensor_readers[s[f]]
            e = rd._header[s[f]]
            start, end = e["data_offsets"]
            rb = (end - start) // e["shape"][0]
            if (row_bytes is not None and rb != row_bytes) or (dtype is not None and e["dtype"] != dtype) \
                    or e["dtype"] not in _NP or len(e["shape"]) != 2:
                ok = False
                break
            row_bytes, dtype = rb, e["dtype"]
            if rd not in readers:
                readers.append(rd)
            fidx[i] = readers.index(rd)
            base[i] = rd._data_start + start
        if not ok:
            break
        out[f] = (fidx, base, row_bytes, _NP[dtype], dtype)
    self.__dict__["_nuemac_fast"] = out if ok else {}
    if not ok:
        log.info("qwen4: PLE fast gather off (shards differ in layout)")
    return out if ok else None


def install():
    """Patch oMLX's DiskBackedShardedEmbedding (class-level, idempotent)."""
    global _installed
    if _installed:
        return True
    if os.environ.get("NUEMAC_PLE_FAST") == "0":
        log.info("qwen4: PLE fast gather off (NUEMAC_PLE_FAST=0)")
        return False
    try:
        import mlx_vlm.models.qwen4_exp.language as L
        C = L.DiskBackedShardedEmbedding
    except Exception as e:  # noqa: BLE001
        log.warning("qwen4: PLE fast gather not installed: %s", e)
        return False
    orig_plan, orig_assemble = C._plan, C._assemble

    def _plan(self, host):
        tab = _table(self) if host.size <= MAX_ROWS else None
        if tab is None:
            return orig_plan(self, host)
        offsets = np.asarray(self.shard_offsets, dtype=np.int64)
        shard = np.searchsorted(offsets, host, side="right") - 1
        local = host - offsets[shard]
        touched = [int(i) for i in np.unique(shard)]
        specs = [self._shard_specs[i] for i in touched]
        families = tab["families"]
        dtypes = {f: tab[f][4] for f in families}
        return shard, local, touched, specs, families, dtypes, specs[0][3], specs[0][4]

    def _assemble(self, host, plan):
        tab = _table(self) if host.size <= MAX_ROWS else None
        if tab is None:
            return orig_assemble(self, host, plan)
        shard, local = plan[0], plan[1]
        readers = tab["readers"]
        jobs = []                                   # (reader, row mask, byte offsets, family's out buffer, row bytes)
        buffers, outs = {}, {}
        for f in plan[4]:
            fidx, base, rb, npdt, _ = tab[f]
            off = base[shard] + local.astype(np.int64) * rb
            fi = fidx[shard]
            outs[f] = outb = np.empty((host.size, rb), np.uint8)
            for r in np.unique(fi):
                m = fi == r
                jobs.append((readers[int(r)], m, off[m], outb, rb))
            buffers[f] = (outb, npdt)
        # Rows on pages this reader has not touched yet are advised first, all together, so a cold step's page
        # faults are read from the SSD concurrently instead of one by one (as oMLX's reader does). Warm steps make
        # no system call.
        warm = True
        for rd, _, o, _, rb in jobs:
            seen = _seen(rd)
            lo, hi = o // _PAGE, (o + rb - 1) // _PAGE
            new = ~(seen[lo] & seen[hi])
            if new.any():
                warm = False
                with rd._resource_lock:
                    if rd._mapping is None:
                        raise RuntimeError("SSD-backed Qwen4 PLE reader is closed")
                    for a, b in zip((lo[new] * _PAGE).tolist(), (o[new] + rb).tolist()):
                        rd._mapping.madvise(mmap.MADV_WILLNEED, a, b - a)
                seen[lo[new]] = True
                seen[hi[new]] = True
        t0 = time.perf_counter()
        for rd, m, o, outb, rb in jobs:
            with rd._resource_lock:
                if rd._mapping is None:
                    raise RuntimeError("SSD-backed Qwen4 PLE reader is closed")
                buf = np.ndarray((len(rd._mapping),), np.uint8, buffer=rd._mapping)
                outb[m] = buf[o[:, None] + np.arange(rb, dtype=np.int64)]
                del buf
        if warm and time.perf_counter() - t0 > _REARM_FLOOR + host.size * _REARM_PER_ROW:
            # a copy of "seen" rows ran at drive speed: pages were evicted, so advise again from here on
            now = time.monotonic()
            if now - _state["rearm"] > 5.0:
                _state["rearm"] = now
                for rd in readers:
                    _seen(rd)[:] = False
                log.info("qwen4: PLE gather of %d rows took %.1f ms; pages evicted, re-advising", host.size,
                         (time.perf_counter() - t0) * 1e3)
        return {f: outb.view(npdt) for f, (outb, npdt) in buffers.items()}

    C._plan, C._assemble = _plan, _assemble
    C._nuemac_orig = (orig_plan, orig_assemble)
    _installed = True
    log.info("qwen4: PLE fast gather installed (decode sizes up to %d rows)", MAX_ROWS)
    return True


def uninstall():
    """Restore oMLX's reader (for A/B tests)."""
    global _installed
    import mlx_vlm.models.qwen4_exp.language as L
    C = L.DiskBackedShardedEmbedding
    if getattr(C, "_nuemac_orig", None):
        C._plan, C._assemble = C._nuemac_orig
        del C._nuemac_orig
    _installed = False
