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
import logging
import os
import struct
import time
from pathlib import Path

import mlx.core as mx

log = logging.getLogger("nuemac.prefix_cache")

SCHEMA_VERSION = "1"
MIN_TOKENS = 512


def _prefix_hashes(ids, lengths):
    """Compute SHA-256 hex prefixes (24 chars) for every sorted length in `lengths` in one linear pass."""
    if not lengths:
        return {}
    h = hashlib.sha256()
    out = {}
    pos = 0
    for target in lengths:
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

    def __init__(self, length, key_hash, path, file_bytes):
        self.length = length
        self.key_hash = key_hash
        self.path = path
        self.file_bytes = file_bytes
        self.last_used = time.monotonic()


class PrefixCache:
    """Two-tier (GPU RAM + NVMe SSD) longest-prefix checkpoint cache."""

    def __init__(self, family, model, model_sig, *, disk_dir="", max_disk_gb=0.0,
                 max_ram_entries=32, min_tokens=MIN_TOKENS):
        self.family = family
        self.model = model
        self.model_sig = str(model_sig)
        self.max_ram_entries = max(0, int(max_ram_entries))
        self.min_tokens = max(64, int(min_tokens))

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

        # Telemetry
        self.stats = {
            "ram_hits": 0,
            "ram_clones": 0,
            "disk_hits": 0,
            "disk_saves": 0,
            "misses": 0,
            "saved_tokens": 0,
        }

        if self.can_disk:
            self.disk_dir.mkdir(parents=True, exist_ok=True)
            self._scan_disk()

    def _scan_disk(self):
        """Reload existing matching safetensors checkpoints from disk on startup."""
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
                sz = p.stat().st_size
                self.disk[(length, key_hash)] = DiskEntry(length, key_hash, p, sz)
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
        return sum(e.file_bytes for e in self.disk.values())

    def _rebuild_lengths(self):
        self._lengths = {k[0] for k in self.ram} | {k[0] for k in self.disk}

    def peek_longest(self, ids):
        """Find longest matching prefix strictly shorter than `ids`.

        Returns ("ram" | "disk", length, key_hash, entry) or None.
        """
        n_req = len(ids)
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
                entry.last_used = time.monotonic()
                self.stats["disk_hits"] += 1
                self.stats["saved_tokens"] += ln
                dt = (time.perf_counter() - t0) * 1000
                log.info("prefix cache: NVMe restore hit (%d tokens in %.0f ms)", ln, dt)
                return cache, need_max_len, None, None
            except Exception as e:  # noqa: BLE001
                log.warning("prefix cache: NVMe restore failed for %s (%s); dropping entry", entry.path.name, e)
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

    def _save_to_disk(self, length, key_hash, cache):
        if not self.can_disk or cache is None:
            return
        key = (length, key_hash)
        if key in self.disk:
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
            mx.save_safetensors(str(tmp), tensors, metadata=meta)
            os.replace(tmp, path)
            sz = path.stat().st_size
            self.disk[key] = DiskEntry(length, key_hash, path, sz)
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
        total = self.disk_bytes()
        while total > self.max_disk_bytes and self.disk:
            victim_key = min(self.disk, key=lambda k: self.disk[k].last_used)
            victim = self.disk.pop(victim_key)
            total -= victim.file_bytes
            try:
                victim.path.unlink(missing_ok=True)
            except OSError:
                pass
        self._rebuild_lengths()

    def telemetry(self):
        return {
            "ram_entries": len(self.ram),
            "ram_gib": round(self.ram_bytes() / 2**30, 3),
            "disk_entries": len(self.disk),
            "disk_gib": round(self.disk_bytes() / 2**30, 3),
            **self.stats,
        }
