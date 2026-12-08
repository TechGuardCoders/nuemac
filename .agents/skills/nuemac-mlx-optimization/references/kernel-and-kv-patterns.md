# Nuemac MLX Optimization — Technical Reference & Lessons Ledger

Concrete Metal patterns, memory formulas, and real A/B lessons learned on Apple Silicon (M4 16 GB, M4 Pro 24 GB, M4 Max 64 GB).

---

## 1. Coalesced `K8V4` Metal Unpacking Pattern (Group-64)

When storing `K` at 8-bit (`uint32` = 4 dims/word, stride 32 per 128-dim row or 64 per 256-dim row) and `V` at 4-bit (`uint32` = 8 dims/word, group 64 scales/biases unchanged):

- **Pitfall:** Loading `vq[row * 16 + (lane >> 1)] >> ((lane & 1) * 16)` causes 2-way shared-word loads and extra shifts in the software-pipelined inner loop (measured `0.78x–0.93x` slower than `K8V8` on M4).
- **Fix:** Cast `vq` to `const device ushort* vq16 = (const device ushort*)vq;` and issue one coalesced 16-bit load per lane with zero shift:

```metal
const device ushort* vq16 = (const device ushort*)vq;
// Inside hot loop (lane owns 4 consecutive dims, group = lane >> 4):
const uint vw = (VBITS == 4) ? uint(vq16[row * 32 + lane]) : vq[row * 32 + lane];
float v0, v1, v2, v3;
if (VBITS == 4) {
    v0 = float(vw & 0xfu);
    v1 = float((vw >> 4) & 0xfu);
    v2 = float((vw >> 8) & 0xfu);
    v3 = float((vw >> 12) & 0xfu);
} else {
    v0 = float(vw & 0xffu);
    v1 = float((vw >> 8) & 0xffu);
    v2 = float((vw >> 16) & 0xffu);
    v3 = float(vw >> 24);
}
```

Result on M4 (`Inkling 2 Mini`, 8 global layers): brought `K8V4` from `21.54 ms -> 17.09 ms` at 65K (`0.98x` of `K8V8`) while cutting global KV bytes by **23.5%** (`17.0 -> 13.0 KiB/tok`) at **`KL = 0.00053`, `100.0%` top-1**.

---

## 2. Shared GPU KV Pool Math (Single-Node Capacity)

Always budget live GPU KV capacity using:
```text
live_kv_budget = min(gpu_wired_limit, total_ram - headroom) - weights - reserve - prefill_pool
unique_tokens(N_slots) = (live_kv_budget - N_slots * fixed_state_per_slot) / kv_bytes_per_token
```

### Verified Reference Values
| Model & Hardware | `live_kv_budget` | `fixed_state_per_slot` | `kv_bytes_per_token` | Unique Live Tokens (at max slots) |
| --- | --- | --- | --- | --- |
| **Qwen4-35B-A3B** (`K8V4` + compact ix, 64 GB M4 Max, `wired=60000`) | `23.13 GiB` | `60 MiB` (30 FP32 GDN layers) | `8.75 KiB/tok` (`8.125` K8V4 + `0.625` pooled ix) | `~2.55M` @ 32 slots (`~2.76M` @ 1 slot; `3M–4.5M+` w/ shared-prefix dedup) |
| **Inkling 2 Mini oQ3e** (`K8V4`, 24 GB M4 Pro, `wired=21504`) | `8.70 GiB` | `~170 MiB` (40 compacted window layers) | `13.0 KiB/tok` (8 global layers) | `~660K+` unique tokens + `16 GiB` NVMe |
| **Inkling 2 Mini TG** (`K8V4`, 16 GB M4, `wired=14500`) | `~2.2–3.0 GiB` | `~170 MiB` (40 compacted window layers) | `13.0 KiB/tok` (8 global layers) | Fits full `96K` (`1.19 GiB` global) + concurrent/idle + `8 GiB` NVMe |

---

## 3. What Worked vs. What Failed (Do Not Repeat Dead Ends!)

| Experiment | Verdict | Measured Evidence & Root Cause |
| --- | --- | --- |
| **`K8V4` asymmetric KV** (Qwen4 & Inkling 2) | **BIG WIN** | Qwen4: `14.5 -> 8.75 KiB/tok` (w/ compact ix), `KL 0.00168`, `100%` top-1. Inkling 2: `17.0 -> 13.0 KiB/tok`, `KL 0.00053`, `100%` top-1. |
| **Compacted rolling-tail indexer** (Qwen4) | **BIG WIN** | Drops already-pooled raw BF16 indexer keys (keeps `<= 19` tail tokens + `0.64 KiB/tok` pooled keys). Bit-exact, saves `2.68 KiB/tok`. |
| **Zero-copy shared-prefix slabs** (`_RaggedQ8KV`) | **BIG WIN** | 32 lanes × 6,144 shared tokens: `518.8 MiB` vs `1,720.3 MiB` (`3.3x` smaller). Must also deduplicate in server `_in_use()` accounting. |
| **Direct quantized sparse prefill** (Qwen4 `prefill_sparse_attend`) | **BIG WIN** | Sparse QSA attends only to top-512 4-token blocks; direct 8-bit/4-bit read eliminates 5–10 GiB BF16 dequant OOM and unlocks 1M context (`520K` needle PASS @ `47.88 GiB` peak). |
| **Direct SIMT dense prefill** (Inkling `q8_prefill_attend`) | **FAILED AS DEFAULT** | Accurate (`max_err 0.000244`), but oMLX's `simdgroup_matrix` tensor-core `flash_banded_attention` beat SIMT by **~8×** at `L=256` (`43 ms` vs `367 ms` at `P=32K`). Kept opt-in only (`NUEMAC_Q8_PREFILL=1`). |
| **Custom SIMT tiled 4-bit MoE** (`moe_tiled.py`) | **FAILED AS DEFAULT** | Accurate (`0.00073`), but SIMT nibble unpacking (`0.70–3.65 ms/layer`) lost to oMLX's `qmv_fast`. Raising oMLX's `WINDOW_MAX_ROWS = 32` gave faster 2-launch fused decode. |
| **Raising upstream batch ceilings** (`moe_window_max=32`, `gdn_batch_max=32`, `hc_max_rows=8`) | **BIG WIN** | Unlocked 32 slots (`456.1 tok/s` on M4 Max); raising `gdn_batch_max` `16 -> 32` jumped `N=32` from `436.4 -> 456.1 tok/s`. Setting `hc_max_rows=8` (not `16`) avoided an `N=8` dip (`332 -> 345 tok/s`). |
| **Batched fused loop-mixer** (`mix_messages_batch`, `1..16` rows) | **BIG WIN** | `2.63x` faster at 4 rows (`2.83 -> 1.07 ms/tok`, `0.000000` error); boosted Inkling 2 batched decode `+10%..+17%` on 16 GB & 24 GB Macs and unlocked 8 slots (`71.5 tok/s`). |
| **FP16 active GPU GDN state** | **DO NOT DO** | oMLX's `_qwen4_states_ok` checks `cache[1].dtype == mx.float32`; FP16 on GPU silently disables the fused GDN decode kernel! Compress GDN state to **FP16 on NVMe disk only**, restoring to FP32 on load. |
| **Batched DFlash2 at `N = 8..16`** (Qwen4 on M4 Max) | **OPT-IN SOLO ONLY** | Wins big at `N=1..4` code (`270.2 tok/s`, `1.77x` solo; `265.4` at `N=4`), and hits `655.8 tok/s` on uniform boilerplate at `N=16`. On diverse real-world agents (`AL 2.4–4.1`), M4 Max's `4.35x` step-cost roofline (`146.5 ms` vs `33.7 ms`) makes plain batching faster at `N=8..16`. Keep `--draft dflash2` opt-in. |
| **Two-tier RAM + NVMe prefix cache** | **MASSIVE WIN** | Studio: `6.35 s -> 0.095 s` (`66.8x`) multi-turn, `0.90 s` cold restart. 24 GB M4 Pro: `9.80 s -> 0.44 s` (`22.2x`) multi-turn, `59.86 s -> 2.23 s` (`26.8x`) 4-agent burst, `0.68 s` cold restart. |
| **Post-prefill `WindowKVCache.compact()`** | **WIN** | Trims `window + chunk_alone + slack` (`360 MiB`) down to `window + 64` (`170 MiB`), saving `~190 MiB`/seq on 24 GB Macs. Must run before `snapshot()`. |

---

## 4. Operational & Remote Benchmarking Hygiene (Windows PowerShell → macOS/Linux)

- **Always base64-encode remote bash/python scripts** (`base64 -D` on macOS, `base64 -d` on Linux) when invoking via `ssh` from Windows PowerShell 5.1 — avoids `$()` expansion and quote escaping bugs.
- **Never put API keys in CLI arguments, logs, or chat.** Read from mode-600 key files on-host (`--api-key-env NAME`).
- **Always check `iogpu.wired_limit_mb` first** on any Mac before running benchmarks — a `0` value after reboot causes misleading OOMs at `~11.8 GiB` on 16 GB Macs.
- **Verify `PrefixCache` RAM budget guard:** Always check `self._in_use() + ck_bytes <= self.budget` before inserting RAM clones so tight 16 GB / 24 GB Macs spill safely to NVMe instead of OOMing.
