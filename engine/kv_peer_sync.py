"""Advisory peer-to-peer CRC-32 warm KV prefix-slab transfer between paired Nuemac nodes.

Paired Tech Guard nodes (Studio #1 <-> Studio #2, mini2 <-> mini4) run byte-identical
oQh weights and identical K8V4 cache layouts. On a local RAM+NVMe cache miss, a node can
pull an already-prefilled compressed safetensors prefix slab from its peer over LAN/TB5
with strict CRC-32 verification and tight timeouts so a slow/down peer never stalls inference.
"""
from __future__ import annotations

import logging
import os
import re
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

log = logging.getLogger("nuemac.peer_kv")

# Strict key pattern: "<token_len>_<16-64 hex chars>" — blocks path traversal completely
_SLAB_KEY_RE = re.compile(r"^(\d{3,7})_([0-9a-f]{16,64})$")


def parse_slab_key(raw: str) -> tuple[int, str] | None:
    m = _SLAB_KEY_RE.fullmatch(raw.strip())
    if not m:
        return None
    return int(m.group(1)), m.group(2)


def compute_crc32_file(path: Path, chunk_size: int = 1 << 20) -> str:
    crc = 0
    with open(path, "rb") as fp:
        while True:
            buf = fp.read(chunk_size)
            if not buf:
                break
            crc = zlib.crc32(buf, crc)
    return f"{crc & 0xFFFFFFFF:08x}"


class PeerKVClient:
    """Advisory HTTP pull client for paired Nuemac NVMe prefix-cache slabs."""

    def __init__(
        self,
        peer_url: str,
        model_id: str,
        *,
        api_key: str | None = None,
        timeout_s: float = 3.5,
        max_bytes: int = 2 * 1024**3,
        cooldown_s: float = 10.0,
    ) -> None:
        self.peer_url = peer_url.rstrip("/")
        self.model_id = model_id
        self.api_key = api_key
        self.timeout_s = float(timeout_s)
        self.max_bytes = int(max_bytes)
        self.cooldown_s = float(cooldown_s)
        self._down_until = 0.0
        self.stats = {
            "peer_attempts": 0,
            "peer_hits": 0,
            "peer_misses": 0,
            "peer_errors": 0,
            "peer_crc_failures": 0,
            "peer_bytes_rx": 0,
        }

    def fetch_slab(self, length: int, key_hash: str, dest_path: Path) -> bool:
        """Attempt advisory CRC-32 verified pull of `<length>_<key_hash>` into `dest_path`."""
        now = time.monotonic()
        if now < self._down_until:
            return False
        if parse_slab_key(f"{length}_{key_hash}") is None:
            return False

        self.stats["peer_attempts"] += 1
        url = f"{self.peer_url}/v1/nuemac/kv-slab/{length}_{key_hash}"
        headers = {"X-Nuemac-Model-ID": self.model_id}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        req = urllib.request.Request(url, headers=headers, method="GET")
        tmp_path = dest_path.with_suffix(".peer.tmp")
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                if resp.status != 200:
                    self.stats["peer_misses"] += 1
                    return False
                peer_model = resp.headers.get("X-Nuemac-Model-ID", "")
                if peer_model and peer_model != self.model_id:
                    log.warning("peer kv: model mismatch (%s != %s)", peer_model, self.model_id)
                    self.stats["peer_errors"] += 1
                    return False
                expected_crc = (resp.headers.get("X-Nuemac-CRC32") or "").strip().lower()
                if not re.fullmatch(r"[0-9a-f]{8}", expected_crc):
                    self.stats["peer_crc_failures"] += 1
                    return False

                dest_path.parent.mkdir(parents=True, exist_ok=True)
                crc = 0
                rx = 0
                with open(tmp_path, "wb") as out:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        rx += len(chunk)
                        if rx > self.max_bytes:
                            raise ValueError("peer slab exceeded max_bytes")
                        crc = zlib.crc32(chunk, crc)
                        out.write(chunk)
                actual_crc = f"{crc & 0xFFFFFFFF:08x}"
                if actual_crc != expected_crc:
                    tmp_path.unlink(missing_ok=True)
                    self.stats["peer_crc_failures"] += 1
                    log.warning("peer kv: CRC32 mismatch on %d_%s (%s != %s)", length, key_hash[:8], actual_crc, expected_crc)
                    return False
                os.replace(tmp_path, dest_path)
                self.stats["peer_hits"] += 1
                self.stats["peer_bytes_rx"] += rx
                dt_ms = (time.perf_counter() - t0) * 1000.0
                log.info("peer kv: fetched %d tokens (%.1f MiB in %.0f ms, CRC32=%s)", length, rx / 2**20, dt_ms, actual_crc)
                return True
        except urllib.error.HTTPError as e:
            tmp_path.unlink(missing_ok=True)
            if e.code == 404:
                self.stats["peer_misses"] += 1
            else:
                self.stats["peer_errors"] += 1
            return False
        except Exception as e:  # noqa: BLE001
            tmp_path.unlink(missing_ok=True)
            self.stats["peer_errors"] += 1
            self._down_until = time.monotonic() + self.cooldown_s
            log.warning("peer kv: advisory pull from %s failed (%s); backing off %.0fs", self.peer_url, e, self.cooldown_s)
            return False
