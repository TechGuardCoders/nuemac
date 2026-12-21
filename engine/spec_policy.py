"""Online marginal-row speculation policy with periodic anti-absorbing-refusal probing.

Combines online learned per-row verify cost (adapting to live batching/thermal conditions)
with concave expected-token gain scoring and a bounded periodic probe so a stream that
begins as high-entropy prose automatically re-enables speculation once it enters code/JSON.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class LaneSpecState:
    accept_ema: float = 0.55
    quiet_rounds: int = 0
    rounds: int = 0
    probes: int = 0
    last_width: int = 0


class MarginalSpecController:
    """Advisory speculative-depth controller choosing optimal width w in 0..max_k."""

    def __init__(
        self,
        max_k: int = 4,
        *,
        prior_row_cost_ratio: float = 0.22,
        probe_interval: int = 12,
        accept_alpha: float = 0.20,
        cost_alpha: float = 0.12,
        min_gain_margin: float = 1.04,
    ) -> None:
        self.max_k = max(0, int(max_k))
        self.row_cost_ratio = float(prior_row_cost_ratio)
        self.base_step_ms: float | None = None
        self.probe_interval = max(2, int(probe_interval))
        self.accept_alpha = float(accept_alpha)
        self.cost_alpha = float(cost_alpha)
        self.min_gain_margin = float(min_gain_margin)
        self._lanes: dict[int, LaneSpecState] = {}
        self.stats = {
            "decisions": 0,
            "spec_rounds": 0,
            "plain_rounds": 0,
            "probes_issued": 0,
            "tokens_committed": 0,
            "tokens_drafted": 0,
        }

    def _state(self, lane_id: int) -> LaneSpecState:
        st = self._lanes.get(lane_id)
        if st is None:
            st = LaneSpecState()
            self._lanes[lane_id] = st
        return st

    def release_lane(self, lane_id: int) -> None:
        self._lanes.pop(lane_id, None)

    def decide(self, lane_id: int, *, active_lanes: int = 1, max_cap: int | None = None) -> int:
        """Choose speculation width w in 0..cap for this lane on the next boundary."""
        cap = self.max_k if max_cap is None else min(self.max_k, max(0, int(max_cap)))
        self.stats["decisions"] += 1
        if cap <= 0:
            self.stats["plain_rounds"] += 1
            return 0

        st = self._state(lane_id)
        # Scale marginal row cost modestly with active concurrency (MoE expert saturation)
        eff_row_cost = self.row_cost_ratio * (1.0 + 0.18 * max(0, active_lanes - 1))

        best_w = 0
        best_score = 1.0  # plain decode baseline: 1 token per 1.0 baseline step
        p = max(0.02, min(0.98, st.accept_ema))
        exp_extra = 0.0
        p_pow = 1.0
        for w in range(1, cap + 1):
            p_pow *= p
            exp_extra += p_pow
            expected_tokens = 1.0 + exp_extra
            expected_cost = 1.0 + eff_row_cost * w
            score = expected_tokens / expected_cost
            if score >= best_score * self.min_gain_margin if best_w == 0 else score > best_score:
                best_score = score
                best_w = w

        # Anti-absorbing-refusal: periodically probe w=1 after probe_interval plain rounds
        if best_w == 0:
            st.quiet_rounds += 1
            if st.quiet_rounds >= self.probe_interval:
                st.quiet_rounds = 0
                st.probes += 1
                self.stats["probes_issued"] += 1
                best_w = 1
        else:
            st.quiet_rounds = 0

        st.last_width = best_w
        if best_w > 0:
            self.stats["spec_rounds"] += 1
        else:
            self.stats["plain_rounds"] += 1
        return best_w

    def observe_round(
        self,
        lane_id: int,
        width: int,
        accepted: int,
        elapsed_ms: float,
    ) -> None:
        """Update online acceptance EMA and marginal per-row verify cost from real measurements."""
        st = self._state(lane_id)
        st.rounds += 1
        elapsed_ms = max(0.1, float(elapsed_ms))

        if width <= 0:
            self.stats["tokens_committed"] += 1
            if self.base_step_ms is None:
                self.base_step_ms = elapsed_ms
            else:
                self.base_step_ms = (1.0 - self.cost_alpha) * self.base_step_ms + self.cost_alpha * elapsed_ms
            return

        accepted = max(0, min(int(accepted), int(width)))
        self.stats["tokens_drafted"] += int(width)
        self.stats["tokens_committed"] += accepted + 1

        # Per-token geometric acceptance estimate from this round
        obs_rate = accepted / float(width)
        st.accept_ema = (1.0 - self.accept_alpha) * st.accept_ema + self.accept_alpha * obs_rate

        if self.base_step_ms is not None and self.base_step_ms > 0.1:
            rel_extra = max(0.02, (elapsed_ms / self.base_step_ms - 1.0) / float(width))
            rel_extra = min(2.0, rel_extra)
            self.row_cost_ratio = (1.0 - self.cost_alpha) * self.row_cost_ratio + self.cost_alpha * rel_extra

    def snapshot(self) -> dict:
        return {
            "max_k": self.max_k,
            "row_cost_ratio": round(self.row_cost_ratio, 4),
            "base_step_ms": round(self.base_step_ms, 2) if self.base_step_ms is not None else None,
            "probe_interval": self.probe_interval,
            "active_lane_states": len(self._lanes),
            **self.stats,
        }
