"""Qwen4 Studio Turbo runtime patches: batched HC mixer dispatch + 32-lane MoE window extension.

Measured on Mac Studio M4 Max (40-core GPU, 64 GB, oMLX 0.8.5):
1. Hyper-Connection mixers (`hc_fused.MAX_ROWS`, default 16 -> 4):
   At L=8..16, oMLX's `hc_fused.fused_forward` runs per-row QMV (reading the 80 mixer weights
   L times -> 7.84 ms at L=16), while `hc_fused.prefill_forward` runs batched quantized_matmul
   reading each weight ONCE (6.03 ms even at R=32). Lowering MAX_ROWS to 4 switches L >= 5
   onto the batched path for immediate decode speedup and smooth scaling to L=24..32.
2. MoE routed decode window (`WINDOW_MAX_ROWS`, default 16 -> 32):
   Extends oMLX's 2-launch fused routed+shared expert window kernel from 16 to 32 rows so
   `--slots 24` and `--slots 32` stay on the fused path instead of dropping to slow per-row QMV.

Kill switches:
  NUEMAC_TURBO=0            disable all turbo patches
  NUEMAC_HC_MAX_ROWS=N      override hc_fused.MAX_ROWS (default 4; 16 = oMLX stock)
  NUEMAC_MOE_WINDOW_MAX=N   override MoE WINDOW_MAX_ROWS (default 32; 16 = oMLX stock)
"""
import logging
import os

log = logging.getLogger("nuemac.qwen4")

_INSTALLED = False


def install():
    """Apply Qwen4 batched throughput tuning patches (idempotent, safe no-op if disabled)."""
    global _INSTALLED
    if _INSTALLED or os.environ.get("NUEMAC_TURBO", "1") == "0":
        return []

    applied = []
    hc_max = int(os.environ.get("NUEMAC_HC_MAX_ROWS", "8"))
    moe_max = int(os.environ.get("NUEMAC_MOE_WINDOW_MAX", "32"))

    # 1. Switch HC mixers at L > hc_max from per-row QMV to batched quantized_matmul (prefill_forward)
    try:
        from mlx_vlm.models.qwen4_exp import language as L

        hc_fused = L.Qwen4ExpGatedResidual.__call__.__globals__.get("hc_fused")
        if hc_fused is not None and hasattr(hc_fused, "MAX_ROWS"):
            old_hc = hc_fused.MAX_ROWS
            hc_fused.MAX_ROWS = hc_max
            applied.append(f"hc_max_rows={old_hc}->{hc_max}")
    except Exception as e:  # noqa: BLE001
        log.warning("qwen4 turbo: hc_fused tuning skipped: %s", e)

    # 2. Extend MoE 2-launch fused routed window and GDN batched decode kernel from 16 -> 32 lanes
    try:
        from omlx.patches import qwen35_moe_routed_decode as M
        from omlx.patches import qwen35_moe_router as R

        if hasattr(M, "WINDOW_MAX_ROWS") and moe_max > M.WINDOW_MAX_ROWS:
            old_m = M.WINDOW_MAX_ROWS
            M.WINDOW_MAX_ROWS = moe_max
            if hasattr(R, "_MAX_ROWS") and moe_max > R._MAX_ROWS:
                R._MAX_ROWS = moe_max
            applied.append(f"moe_window_max={old_m}->{moe_max}")
    except Exception as e:  # noqa: BLE001
        log.warning("qwen4 turbo: MoE window extension skipped: %s", e)

    try:
        from omlx.patches import qwen35_gdn_prework as G

        if hasattr(G, "_QWEN4_BATCH_DECODE_MAX_ROWS") and moe_max > G._QWEN4_BATCH_DECODE_MAX_ROWS:
            old_g = G._QWEN4_BATCH_DECODE_MAX_ROWS
            G._QWEN4_BATCH_DECODE_MAX_ROWS = moe_max
            applied.append(f"gdn_batch_max={old_g}->{moe_max}")
    except Exception as e:  # noqa: BLE001
        log.warning("qwen4 turbo: GDN batch extension skipped: %s", e)

    _INSTALLED = True
    if applied:
        log.info("qwen4 turbo: %s", ", ".join(applied))
    return applied
