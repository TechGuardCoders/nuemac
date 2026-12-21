"""Budget-aware RAM + NVMe multi-turn checkpoint prefix cache for Nuemac.

Why:
- Hybrid linear-attention + sparse-attention models (like Qwen4: 30 GDN + 10 QSA layers) cannot
  slice recurrent GDN state at arbitrary mid-sequence positions, so prefix reuse works by saving
  exact checkpoints at natural boundaries: shared system+tools prefixes, periodic prefill strides
  (every 4096 tokens), end-of-prompt, and end-of-reply.
- Previous Nuemac kept only `--keep-caches 2` idle sequences in RAM with exact full-sequence match.
  With 8-16 concurrent agents, turns evicted each other and re-prefilled 10K-30K tokens every turn.
- PrefixCache maintains:
  1. A RAM tier holding as many warm checkpoints as fit inside the engine's free cache budget
     (clone-on-hit for shared prefixes so 16 agents reuse one system+tools checkpoint simultaneously,
     zero-copy move-on-hit for exclusive turn continuations).
  2. An optional NVMe SSD tier (`--prefix-cache-dir`, `--prefix-cache-gb`) storing evicted and
     completed checkpoints as atomic `.safetensors` files (restoring 30K tokens in ~0.1s vs ~33s
     re-prefill, and surviving server restarts for the same model+kv_bits signature).

Lookup is O(distinct_lengths) via incremental SHA-256 prefix hashing (typically < 0.1 ms for 30K tokens)
and always returns the LONGEST matching cached prefix strictly shorter than the incoming prompt.
"""
import hashlib
import json
import logging
import os
import queue
import struct
import threading
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

log = logging.getLogger("nuemac.prefix_cache")

SCHEMA_VERSION = "1"
MIN_TOKENS = 512

_ST_DTYPE = {
    "bfloat16": ("BF16", True),
    "float16": ("F16", False),
    "float32": ("F32", False),
    "uint32": ("U32", False),
    "int32": ("I32", False),
    "int64": ("I64", False),
    "uint64": ("U64", False),
    "uint16": ("U16", False),
    "int16": ("I16", False),
    "uint8": ("U8", False),
    "int8": ("I8", False),
    "bool": ("BOOL", False),
}


def _mx_to_host_tensors(tensors):
    """Materialize MLX tensors into pure-Python/NumPy host bytes on the EngineThread.

    Returns dict[name, (st_dtype, list_shape, bytes)] or None if an unsupported dtype is present.
    """
    out = {}
    for name, arr in tensors.items():
        dname = str(arr.dtype).split(".")[-1]
        spec = _ST_DTYPE.get(dname)
        if spec is None:
            return None
        st_dt, is_bf16 = spec
        shape = [int(s) for s in arr.shape]
        a = arr.view(mx.uint16) if is_bf16 else arr
        raw = np.ascontiguousarray(np.asarray(a)).tobytes()
        out[name] = (st_dt, shape, raw)
    return out


def _write_safetensors_host(path, host_tensors, meta):
    """Write a standard HuggingFace `.safetensors` file from host bytes with zero MLX calls."""
    header = {}
    if meta:
        header["__metadata__"] = {str(k): str(v) for k, v in meta.items()}
    offset = 0
    chunks = []
    for name in sorted(host_tensors):
        st_dt, shape, raw = host_tensors[name]
        n = len(raw)
        header[name] = {"dtype": st_dt, "shape": shape, "data_offsets": [offset, offset + n]}
        chunks.append(raw)
        offset += n
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for c in chunks:
            f.write(c)


def _prefix_hashes(ids, lengths):
    """Compute SHA-256 hex prefixes (24 chars) for every length in `lengths` in one linear pass."""
    if not lengths:
        return {}
    h = hashlib.sha256()
    out = {}
    pos = 0
    for target in sorted(set(lengths)):
        if target <= pos:
            continue
        chunk = ids[pos:target]
        # Pack signed 64-bit ints so negative image stand-in IDs hash cleanly and unambiguously
        h.update(struct.pack(f"<{len(chunk)}q", *chunk))
        pos = target
        out[target] = h.hexdigest()[:24]
    return out


class RamEntry:
    __slots__ = ("length", "key_hash", "tokens", "cache", "max_len", "nbytes", "draft_kv_snap", "last_used", "hits")

    def __init__(self, length, key_hash, tokens, cache, max_len, nbytes, draft_kv_snap=None):
        self.length = length
        self.key_hash = key_hash
        self.tokens = tokens
        self.cache = cache
        self.max_len = max_len
        self.nbytes = nbytes
        self.draft_kv_snap = draft_kv_snap
        self.last_used = time.monotonic()
        self.hits = 0


class DiskEntry:
    __slots__ = ("length", "key_hash", "path", "file_bytes", "last_used")

    def __init__(self, length, key_hash, path, file_bytes, last_used=None):
        self.length = length
        self.key_hash = key_hash
        self.path = path
        self.file_bytes = file_bytes
        self.last_used = time.time() if last_used is None else float(last_used)


class PrefixCache:
    """Two-tier (GPU RAM + NVMe SSD) longest-prefix checkpoint cache."""

    def __init__(self, family, model, model_sig, *, disk_dir="", max_disk_gb=0.0,
                 max_ram_entries=32, min_tokens=MIN_TOKENS, peer_client=None):
        self.family = family
        self.model = model
        self.model_sig = str(model_sig)
        self.max_ram_entries = max(0, int(max_ram_entries))
        self.min_tokens = max(64, int(min_tokens))
        self.peer_client = peer_client

        self.can_clone = callable(getattr(family, "clone_cache", None))
        self.can_disk = (
            bool(disk_dir)
            and float(max_disk_gb) > 0
            and callable(getattr(family, "serialize_cache", None))
            and callable(getattr(family, "deserialize_cache", None))
        )
        self.disk_dir = Path(os.path.expanduser(disk_dir)) if self.can_disk else None
        self.max_disk_bytes = int(float(max_disk_gb) * (2**30)) if self.can_disk else 0

        self.ram = {}          # (length, hash) -> RamEntry
        self.disk = {}         # (length, hash) -> DiskEntry
        self._lengths = set()  # all known checkpoint lengths across RAM + disk
        self._disk_lock = threading.Lock()
        self._pending_disk = set()
        self._async_disk = os.environ.get("NUEMAC_ASYNC_DISK_WRITE", "1") != "0"
        self._write_q = None
        self._writer = None

        # Telemetry
        self.stats = {
            "ram_hits": 0,
            "ram_clones": 0,
            "disk_hits": 0,
            "disk_saves": 0,
            "disk_dropped": 0,
            "misses": 0,
            "saved_tokens": 0,
        }

        if self.can_disk:
            self.disk_dir.mkdir(parents=True, exist_ok=True)
            self._scan_disk()
            if self._async_disk:
                qsz = max(1, int(os.environ.get("NUEMAC_ASYNC_DISK_QUEUE", "4")))
                self._write_q = queue.Queue(maxsize=qsz)
                self._writer = threading.Thread(target=self._disk_writer_loop, daemon=True, name="prefix-nvme-io")
                self._writer.start()

    def _scan_disk(self):
        """Reload existing matching safetensors checkpoints from disk on startup (preserving LRU mtime)."""
        loaded = 0
        total_b = 0
        for p in sorted(self.disk_dir.glob("*.safetensors")):
            try:
                _, meta = mx.load(str(p), return_metadata=True)
                if (meta.get("schema") != SCHEMA_VERSION
                        or meta.get("model_sig") != self.model_sig):
                    continue
                length = int(meta["length"])
                key_hash = meta["key_hash"]
                st = p.stat()
                sz = st.st_size
                with self._disk_lock:
                    self.disk[(length, key_hash)] = DiskEntry(length, key_hash, p, sz, last_used=st.st_mtime)
                    self._lengths.add(length)
                total_b += sz
                loaded += 1
            except Exception:  # noqa: BLE001
                continue
        if loaded:
            log.info("prefix cache: indexed %d warm NVMe checkpoints (%.2f GiB) in %s",
                     loaded, total_b / 2**30, self.disk_dir)
        self._enforce_disk_quota()

    def ram_bytes(self):
        return sum(e.nbytes for e in self.ram.values())

    def disk_bytes(self):
        with self._disk_lock:
            return sum(e.file_bytes for e in self.disk.values())

    def _rebuild_lengths(self):
        with self._disk_lock:
            self._lengths = {k[0] for k in self.ram} | {k[0] for k in self.disk}

    def peek_longest(self, ids):
        """Find longest matching prefix strictly shorter than `ids`.

        Returns ("ram" | "disk", length, key_hash, entry) or None.
        """
        n_req = len(ids)
        with self._disk_lock:
            cand_lens = sorted(ln for ln in self._lengths if self.min_tokens <= ln < n_req)
        if not cand_lens:
            return None
        hashes = _prefix_hashes(ids, cand_lens)
        for ln in reversed(cand_lens):
            h = hashes[ln]
            key = (ln, h)
            re_entry = self.ram.get(key)
            if re_entry is not None and ids[:ln] == re_entry.tokens:
                return ("ram", ln, h, re_entry)
            with self._disk_lock:
                de_entry = self.disk.get(key)
            if de_entry is not None:
                return ("disk", ln, h, de_entry)
        return None

    def claim(self, match, need_max_len, *, preserve_ram=True):
        """Materialize a matched checkpoint into a request's cache reserved to `need_max_len`.

        If `preserve_ram` is True and `family.clone_cache` is available, RAM entries are cloned
        so concurrent agents sharing the same system+tools prefix all hit the warm RAM entry!
        Otherwise the RAM entry is moved zero-copy (and kept on NVMe if already saved).
        Returns (cache, max_len, tokens_copy, draft_kv_snap_or_None) or None on failure.
        """
        tier, ln, h, entry = match
        key = (ln, h)
        if tier == "ram":
            if entry.cache is None:
                # Tight-memory eviction race: entry was spilled between peek_longest() and claim().
                self.ram.pop(key, None)
                self._rebuild_lengths()
                de_entry = self.disk.get(key)
                if de_entry is not None and de_entry.path.is_file():
                    tier, entry = "disk", de_entry
                else:
                    return None
        if tier == "ram":
            entry.last_used = time.monotonic()
            entry.hits += 1
            self.stats["ram_hits"] += 1
            self.stats["saved_tokens"] += ln
            spid = (h, ln)
            if preserve_ram and self.can_clone:
                t0 = time.perf_counter()
                try:
                    cloned = self.family.clone_cache(self.model, entry.cache, max(need_max_len, entry.max_len),
                                                     shared_pid=spid)
                except TypeError:
                    cloned = self.family.clone_cache(self.model, entry.cache, max(need_max_len, entry.max_len))
                self.stats["ram_clones"] += 1
                log.debug("prefix cache: RAM clone hit (%d tokens in %.1f ms)", ln, (time.perf_counter() - t0) * 1000)
                return cloned, max(need_max_len, entry.max_len), list(entry.tokens), entry.draft_kv_snap
            # Zero-copy move out of RAM
            self.ram.pop(key, None)
            self._rebuild_lengths()
            cache = entry.cache
            entry.cache = None
            ml = entry.max_len
            if ml < need_max_len:
                self.family.fit_cache(cache, need_max_len)
                ml = need_max_len
            if callable(getattr(self.family, "tag_shared_prefix", None)):
                self.family.tag_shared_prefix(cache, h, ln)
            return cache, ml, list(entry.tokens), entry.draft_kv_snap

        if tier == "disk":
            t0 = time.perf_counter()
            try:
                tensors, meta = mx.load(str(entry.path), return_metadata=True)
                cache = self.family.deserialize_cache(self.model, tensors, meta, need_max_len)
                if callable(getattr(self.family, "tag_shared_prefix", None)):
                    self.family.tag_shared_prefix(cache, h, ln)
                entry.last_used = time.time()
                try:
                    os.utime(entry.path, None)
                except OSError:
                    pass
                self.stats["disk_hits"] += 1
                self.stats["saved_tokens"] += ln
                dt = (time.perf_counter() - t0) * 1000
                log.info("prefix cache: NVMe restore hit (%d tokens in %.0f ms)", ln, dt)
                return cache, need_max_len, None, None
            except Exception as e:  # noqa: BLE001
                log.warning("prefix cache: NVMe restore failed for %s (%s); dropping entry", entry.path.name, e)
                with self._disk_lock:
                    self.disk.pop(key, None)
                try:
                    entry.path.unlink(missing_ok=True)
                except OSError:
                    pass
                self._rebuild_lengths()
                return None
        return None

    def put_ram(self, tokens, cache, max_len, nbytes, *, clone=False, draft_kv_snap=None, also_save_disk=False):
        """Store a checkpoint in the RAM tier (optionally cloning `cache` for mid-prefill checkpoints)."""
        ln = len(tokens)
        if ln < self.min_tokens:
            return
        h = _prefix_hashes(tokens, [ln])[ln]
        key = (ln, h)
        if key in self.ram:
            self.ram[key].last_used = time.monotonic()
            if also_save_disk and key not in self.disk:
                self._save_to_disk(ln, h, self.ram[key].cache)
            return
        if self.max_ram_entries <= 0:
            if also_save_disk and key not in self.disk:
                self._save_to_disk(ln, h, cache)
            return
        stored_cache = self.family.clone_cache(self.model, cache, max_len) if (clone and self.can_clone) else cache
        if clone and not self.can_clone:
            return
        self.ram[key] = RamEntry(ln, h, list(tokens), stored_cache, max_len, nbytes, draft_kv_snap=draft_kv_snap)
        self._lengths.add(ln)
        if also_save_disk and key not in self.disk:
            self._save_to_disk(ln, h, stored_cache)
        while len(self.ram) > self.max_ram_entries:
            self.evict_one_ram(spill_to_disk=True)

    def evict_one_ram(self, spill_to_disk=True):
        """Evict the least-recently-used RAM checkpoint (spilling to NVMe if enabled). Returns freed bytes."""
        if not self.ram:
            return 0
        victim_key = min(self.ram, key=lambda k: self.ram[k].last_used)
        victim = self.ram.pop(victim_key)
        freed = victim.nbytes
        if spill_to_disk and self.can_disk and victim_key not in self.disk and victim.cache is not None:
            self._save_to_disk(victim.length, victim.key_hash, victim.cache)
        victim.cache = None
        victim.draft_kv_snap = None
        self._rebuild_lengths()
        return freed

    def clear_ram(self):
        """Drop all RAM checkpoints immediately (e.g. during OOM recovery)."""
        for e in self.ram.values():
            e.cache = None
            e.draft_kv_snap = None
        self.ram.clear()
        self._rebuild_lengths()

    def save_disk(self, tokens, cache):
        """Save a checkpoint directly to NVMe without touching the RAM tier."""
        ln = len(tokens)
        if not self.can_disk or cache is None or ln < self.min_tokens:
            return
        h = _prefix_hashes(tokens, [ln])[ln]
        self._save_to_disk(ln, h, cache)

    def _disk_writer_loop(self):
        while True:
            item = self._write_q.get()
            if item is None:
                self._write_q.task_done()
                return
            length, key_hash, host_tensors, meta, path, tmp = item
            key = (length, key_hash)
            t0 = time.perf_counter()
            try:
                _write_safetensors_host(tmp, host_tensors, meta)
                os.replace(tmp, path)
                sz = path.stat().st_size
                with self._disk_lock:
                    self.disk[key] = DiskEntry(length, key_hash, path, sz, last_used=time.time())
                    self._lengths.add(length)
                    self.stats["disk_saves"] += 1
                log.debug("prefix cache: async saved %d tokens (%.1f MiB) to NVMe in %.0f ms",
                          length, sz / 2**20, (time.perf_counter() - t0) * 1000)
                self._enforce_disk_quota()
            except Exception as e:  # noqa: BLE001
                log.warning("prefix cache: async NVMe save failed (%s)", e)
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
            finally:
                with self._disk_lock:
                    self._pending_disk.discard(key)
                self._write_q.task_done()

    def flush_disk(self, timeout=10.0):
        """Wait for any queued async NVMe checkpoint writes to finish (for tests & clean shutdown)."""
        if self._write_q is None:
            return True
        deadline = time.monotonic() + float(timeout)
        while self._write_q.unfinished_tasks > 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        return self._write_q.unfinished_tasks == 0

    def _save_to_disk(self, length, key_hash, cache):
        if not self.can_disk or cache is None:
            return
        key = (length, key_hash)
        with self._disk_lock:
            if key in self.disk or key in self._pending_disk:
                return
        path = self.disk_dir / f"{length}_{key_hash}.safetensors"
        tmp = self.disk_dir / f".tmp_{os.getpid()}_{length}_{key_hash}.safetensors"
        t0 = time.perf_counter()
        try:
            tensors, meta = self.family.serialize_cache(cache)
            meta["schema"] = SCHEMA_VERSION
            meta["model_sig"] = self.model_sig
            meta["length"] = str(length)
            meta["key_hash"] = key_hash
            if self._write_q is not None:
                host_tensors = _mx_to_host_tensors(tensors)
                if host_tensors is not None:
                    with self._disk_lock:
                        if key in self.disk or key in self._pending_disk:
                            return
                        self._pending_disk.add(key)
                    try:
                        self._write_q.put_nowait((length, key_hash, host_tensors, meta, path, tmp))
                        return
                    except queue.Full:
                        with self._disk_lock:
                            self._pending_disk.discard(key)
                            self.stats["disk_dropped"] += 1
                        log.debug("prefix cache: async NVMe writer queue full; skipping save for %d tokens", length)
                        return
            mx.save_safetensors(str(tmp), tensors, metadata=meta)
            os.replace(tmp, path)
            sz = path.stat().st_size
            with self._disk_lock:
                self.disk[key] = DiskEntry(length, key_hash, path, sz, last_used=time.time())
                self._lengths.add(length)
                self.stats["disk_saves"] += 1
            log.debug("prefix cache: saved %d tokens (%.1f MiB) to NVMe in %.0f ms",
                      length, sz / 2**20, (time.perf_counter() - t0) * 1000)
            self._enforce_disk_quota()
        except Exception as e:  # noqa: BLE001
            log.warning("prefix cache: NVMe save failed (%s)", e)
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass

    def _enforce_disk_quota(self):
        if not self.can_disk:
            return
        victims = []
        with self._disk_lock:
            total = sum(e.file_bytes for e in self.disk.values())
            while total > self.max_disk_bytes and self.disk:
                victim_key = min(self.disk, key=lambda k: self.disk[k].last_used)
                victim = self.disk.pop(victim_key)
                total -= victim.file_bytes
                victims.append(victim)
        for victim in victims:
            try:
                victim.path.unlink(missing_ok=True)
            except OSError:
                pass
        if victims:
            self._rebuild_lengths()

    def get_disk_slab_path(self, length, key_hash):
        """Return the local NVMe safetensors path for a cached slab, or None if absent."""
        with self._disk_lock:
            entry = self.disk.get((int(length), str(key_hash)))
        if entry is not None and entry.path.is_file():
            return entry.path
        return None

    def try_fetch_from_peer(self, ids, *, stride=4096):
        """Advisory peer pull on local miss: probe aligned prefix lengths from longest down."""
        if self.peer_client is None or not self.can_disk:
            return None
        n_req = len(ids)
        if n_req <= self.min_tokens:
            return None
        step = max(self.min_tokens, int(stride) if stride and stride > 0 else 4096)
        # Candidate probe lengths: exact prompt-1 aligned + stride multiples (cap 3 probes)
        cands = []
        top = ((n_req - 1) // step) * step
        while top >= self.min_tokens and len(cands) < 3:
            cands.append(top)
            top -= step
        if not cands:
            return None
        hashes = _prefix_hashes(ids, sorted(cands))
        for ln in cands:
            h = hashes.get(ln)
            if not h:
                continue
            dest = self.disk_dir / f"{ln}_{h}.safetensors"
            if self.peer_client.fetch_slab(ln, h, dest):
                try:
                    st = dest.stat()
                    entry = DiskEntry(ln, h, dest, st.st_size, last_used=st.st_mtime)
                    with self._disk_lock:
                        self.disk[(ln, h)] = entry
                        self._lengths.add(ln)
                    self._enforce_disk_quota()
                    return ("disk", ln, h, entry)
                except OSError:
                    return None
        return None

    def telemetry(self):
        with self._disk_lock:
            disk_entries = len(self.disk)
            disk_b = sum(e.file_bytes for e in self.disk.values())
            pending = len(self._pending_disk)
            stats_copy = dict(self.stats)
        return {
            "ram_entries": len(self.ram),
            "ram_gib": round(self.ram_bytes() / 2**30, 3),
            "disk_entries": disk_entries,
            "disk_gib": round(disk_b / 2**30, 3),
            "disk_pending": pending,
            "async_disk": bool(self._write_q is not None),
            "peer_kv": dict(self.peer_client.stats) if self.peer_client is not None else None,
            **stats_copy,
        }
