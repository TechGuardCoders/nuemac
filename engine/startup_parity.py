"""Startup hardware-signature and deterministic greedy parity self-check for Nuemac.

Catches macOS reboot-reset `iogpu.wired_limit_mb == 0`, native binary regressions, or
model/kernel drift at boot before the server serves production traffic.
"""
from __future__ import annotations

import hashlib
import json
import logging
import platform
import subprocess
from pathlib import Path
from typing import Any

log = logging.getLogger("nuemac.parity")


def _sysctl_int(name: str) -> int:
    try:
        out = subprocess.check_output(["sysctl", "-n", name], text=True, timeout=2).strip()
        return int(out)
    except Exception:
        return -1


def hardware_signature(model_id: str, model_path: str) -> dict[str, Any]:
    sig: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "ram_bytes": _sysctl_int("hw.memsize"),
        "wired_limit_mb": _sysctl_int("iogpu.wired_limit_mb"),
        "model_id": model_id,
        "model_dir": Path(model_path).name,
    }
    try:
        import mlx.core as mx
        sig["mlx_version"] = getattr(mx, "__version__", "unknown")
    except Exception:
        sig["mlx_version"] = "unavailable"
    try:
        import omlx
        sig["omlx_version"] = getattr(omlx, "__version__", "unknown")
    except Exception:
        sig["omlx_version"] = "unavailable"
    cfg_p = Path(model_path) / "config.json"
    if cfg_p.is_file():
        sig["config_sha256_16"] = hashlib.sha256(cfg_p.read_bytes()).hexdigest()[:16]
    return sig


def verify_wired_limit(sig: dict[str, Any]) -> list[str]:
    warnings: list[str] = []
    ram_gb = sig.get("ram_bytes", -1) / (1024**3) if sig.get("ram_bytes", -1) > 0 else 0
    wl = sig.get("wired_limit_mb", -1)
    if platform.system() == "Darwin" and wl == 0 and ram_gb >= 16:
        warnings.append(
            f"iogpu.wired_limit_mb is 0 (macOS reboot reset detected on {ram_gb:.0f} GiB Mac!)"
        )
    return warnings


def check_or_record_parity(
    state_file: Path,
    sig: dict[str, Any],
    greedy_tokens: list[int],
) -> dict[str, Any]:
    """Compare greedy token IDs against persisted baseline for the same hardware+config."""
    record = {
        "signature": sig,
        "greedy_tokens": list(greedy_tokens),
    }
    state_file.parent.mkdir(parents=True, exist_ok=True)
    if state_file.is_file():
        try:
            prev = json.loads(state_file.read_text(encoding="utf-8"))
            prev_sig = prev.get("signature") or {}
            same_model = (
                prev_sig.get("model_id") == sig.get("model_id")
                and prev_sig.get("config_sha256_16") == sig.get("config_sha256_16")
                and prev_sig.get("omlx_version") == sig.get("omlx_version")
            )
            if same_model:
                prev_toks = prev.get("greedy_tokens") or []
                matched = prev_toks == list(greedy_tokens)
                status = "PARITY_MATCH" if matched else "PARITY_DRIFT"
                if not matched:
                    log.warning(
                        "startup parity DRIFT: prev=%s curr=%s",
                        prev_toks[:8],
                        list(greedy_tokens)[:8],
                    )
                else:
                    log.info("startup parity OK: %d exact greedy tokens matched baseline", len(greedy_tokens))
                return {"status": status, "matched": matched, "tokens": list(greedy_tokens)}
        except Exception as e:
            log.debug("startup parity baseline unreadable (%s); re-recording", e)
    tmp = state_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2), encoding="utf-8")
    tmp.replace(state_file)
    log.info("startup parity baseline recorded (%d tokens) -> %s", len(greedy_tokens), state_file.name)
    return {"status": "RECORDED", "matched": True, "tokens": list(greedy_tokens)}
