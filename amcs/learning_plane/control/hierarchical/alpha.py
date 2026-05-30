"""Advisory alpha stack and maturation controller."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field

import numpy as np

from amcs.common.types import Observation


@dataclass
class AlphaAdvisorConfig:
    """Configuration for the advisory alpha stack."""

    enabled: bool = False
    maturation_enabled: bool = False
    trend_ema_slow_steps: int = 288
    trend_smoothing: float = 0.20
    carry_smoothing: float = 0.20
    mean_reversion_window_steps: int = 288
    chop_window_steps: int = 288
    downside_window_steps: int = 288
    downside_confidence_power: float = 1.5
    skew_window_steps: int = 288
    skew_asymmetry_enabled: bool = True
    vol_risk_premia_enabled: bool = True
    vol_risk_short_window_steps: int = 288
    vol_risk_long_window_steps: int = 2016
    funding_pressure_window_steps: int = 2016
    funding_pressure_persistence_steps: int = 288
    funding_pressure_enabled: bool = True
    vol_median_window_steps: int = 288
    vol_rise_lookback_steps: int = 12
    vol_filter_floor: float = 0.30
    trend_weight: float = 0.50
    carry_weight: float = 0.30
    vol_weight: float = 0.20
    mean_reversion_weight: float = 0.0
    chop_weight: float = 0.0
    downside_volatility_weight: float = 0.0
    skew_asymmetry_weight: float = 0.0
    vol_risk_premia_weight: float = 0.0
    funding_pressure_weight: float = 0.0


@dataclass
class AlphaSnapshot:
    """Per-step alpha component outputs."""

    trend_bias: float = 0.0
    carry_bias: float = 0.0
    mean_reversion_bias: float = 0.0
    downside_volatility_bias: float = 0.0
    skew_asymmetry_bias: float = 0.0
    vol_risk_premia_bias: float = 0.0
    funding_pressure_bias: float = 0.0
    vol_filter: float = 1.0
    chop_confidence: float = 0.5
    downside_volatility_confidence: float = 0.0
    skew_asymmetry_confidence: float = 0.0
    vol_risk_premia_confidence: float = 0.0
    funding_pressure_confidence: float = 0.0
    alpha_bias: float = 1.0
    advisor_signals: dict[str, float] = field(default_factory=dict)
    advisor_confidences: dict[str, float] = field(default_factory=dict)
    advisor_contributions: dict[str, float] = field(default_factory=dict)
    alpha_weights: dict[str, float] = field(default_factory=dict)
    usefulness_scores: dict[str, float] = field(default_factory=dict)
    mean_delta_pnl_scores: dict[str, float] = field(default_factory=dict)
    maturation_updated: bool = False
    maturation_update_reason: str = ""
    maturation_step: int = 0


@dataclass
class AdvisorSignal:
    """Single advisor output used by the maturation combiner."""

    advisor_id: str
    signal: float
    confidence: float


class AlphaMaturationController:
    """Rolling usefulness-based non-negative weight adapter."""

    DEFAULT_UPDATE_EVERY_STEPS: int = 288
    DEFAULT_SCORE_WINDOW_STEPS: int = 2016
    DEFAULT_EMA_ALPHA: float = 0.25
    DEFAULT_FLOOR_WEIGHT: float = 0.05

    def __init__(
        self,
        *,
        advisor_ids: list[str],
        base_weights: dict[str, float],
        enabled: bool,
        update_every_steps: int | None = None,
        score_window_steps: int | None = None,
        ema_alpha: float | None = None,
        floor_weight: float | None = None,
    ) -> None:
        self.advisor_ids = list(advisor_ids)
        self.enabled = bool(enabled)
        self.update_every_steps = int(
            update_every_steps if update_every_steps is not None else self.DEFAULT_UPDATE_EVERY_STEPS
        )
        self.score_window_steps = int(
            score_window_steps if score_window_steps is not None else self.DEFAULT_SCORE_WINDOW_STEPS
        )
        self.ema_alpha = float(
            ema_alpha if ema_alpha is not None else self.DEFAULT_EMA_ALPHA
        )
        self.floor_weight = float(
            floor_weight if floor_weight is not None else self.DEFAULT_FLOOR_WEIGHT
        )
        self._weights = self._normalize(base_weights)
        self._usefulness_scores = {aid: 0.0 for aid in self.advisor_ids}
        self._mean_delta_pnl_scores = {aid: 0.0 for aid in self.advisor_ids}
        self._delta_pnl_history: deque[dict[str, float]] = deque(
            maxlen=max(8, self.score_window_steps)
        )
        self._step: int = 0
        self._last_updated: bool = False
        self._last_update_reason: str = "INIT"
        self._last_update_step: int = 0
        self._eps: float = 1e-12

    def _normalize(self, raw: dict[str, float]) -> dict[str, float]:
        clipped = {aid: max(0.0, float(raw.get(aid, 0.0))) for aid in self.advisor_ids}
        total = float(sum(clipped.values()))
        if total <= 1e-12:
            uniform = 1.0 / max(1, len(self.advisor_ids))
            return {aid: uniform for aid in self.advisor_ids}
        return {aid: clipped[aid] / total for aid in self.advisor_ids}

    def combined_bias(self, signals: list[AdvisorSignal]) -> float:
        by_id = {s.advisor_id: float(s.signal) * float(s.confidence) for s in signals}
        val = 0.0
        for aid in self.advisor_ids:
            val += float(self._weights.get(aid, 0.0)) * float(by_id.get(aid, 0.0))
        return float(np.clip(val, -1.0, 1.0))

    def contributions(self, signals: list[AdvisorSignal]) -> dict[str, float]:
        by_id = {s.advisor_id: float(s.signal) * float(s.confidence) for s in signals}
        out: dict[str, float] = {}
        for aid in self.advisor_ids:
            out[aid] = float(self._weights.get(aid, 0.0)) * float(by_id.get(aid, 0.0))
        return out

    def observe_outcome(
        self,
        *,
        advisor_products: dict[str, float],
        advisor_delta_pnl: dict[str, float] | None = None,
        realized_return: float,
        safe_for_learning: bool,
        drawdown_state: str,
        uncertainty: float,
        uncertainty_threshold: float,
    ) -> None:
        self._step += 1
        self._last_updated = False
        self._last_update_reason = "NO_SCHEDULE"

        if safe_for_learning:
            if advisor_delta_pnl is not None:
                self._delta_pnl_history.append(
                    {aid: float(advisor_delta_pnl.get(aid, 0.0)) for aid in self.advisor_ids}
                )
            else:
                # Fallback path for legacy callers: proxy marginal attribution.
                self._delta_pnl_history.append(
                    {
                        aid: float(advisor_products.get(aid, 0.0)) * float(realized_return)
                        for aid in self.advisor_ids
                    }
                )

        if not self.enabled:
            self._last_update_reason = "DISABLED"
            return
        if self.update_every_steps <= 0 or (self._step % self.update_every_steps) != 0:
            return
        if str(drawdown_state).upper() in {"WOUNDED", "PROBATION", "KILLED"}:
            self._last_update_reason = "STATE_BLOCKED"
            return
        if float(uncertainty) >= float(uncertainty_threshold):
            self._last_update_reason = "UNCERTAINTY_BLOCKED"
            return
        if not safe_for_learning:
            self._last_update_reason = "SAFE_BLOCKED"
            return
        if len(self._delta_pnl_history) < max(8, min(self.score_window_steps, self.update_every_steps)):
            self._last_update_reason = "INSUFFICIENT_HISTORY"
            return

        scores: dict[str, float] = {}
        means: dict[str, float] = {}
        for aid in self.advisor_ids:
            vals = [float(d.get(aid, 0.0)) for d in self._delta_pnl_history]
            if vals:
                arr = np.array(vals, dtype=float)
                mean = float(np.mean(arr))
                std = float(np.std(arr))
                means[aid] = mean
                scores[aid] = float(mean / (std + self._eps))
            else:
                means[aid] = 0.0
                scores[aid] = 0.0
        self._mean_delta_pnl_scores = means
        self._usefulness_scores = scores

        target_raw = {
            aid: max(0.0, float(scores.get(aid, 0.0))) + float(self.floor_weight)
            for aid in self.advisor_ids
        }
        target = self._normalize(target_raw)
        blended = {
            aid: (1.0 - self.ema_alpha) * float(self._weights.get(aid, 0.0))
            + self.ema_alpha * float(target.get(aid, 0.0))
            for aid in self.advisor_ids
        }
        self._weights = self._normalize(blended)
        self._last_updated = True
        self._last_update_reason = "UPDATED"
        self._last_update_step = int(self._step)

    def weights(self) -> dict[str, float]:
        return dict(self._weights)

    def usefulness_scores(self) -> dict[str, float]:
        return dict(self._usefulness_scores)

    def mean_delta_pnl_scores(self) -> dict[str, float]:
        return dict(self._mean_delta_pnl_scores)

    def last_update_meta(self) -> tuple[bool, str, int]:
        return bool(self._last_updated), str(self._last_update_reason), int(self._last_update_step)

    def schedule(self) -> tuple[int, int]:
        return int(self.update_every_steps), int(self.score_window_steps)

    def state_dict(self) -> dict[str, object]:
        return {
            "advisor_ids": list(self.advisor_ids),
            "enabled": bool(self.enabled),
            "update_every_steps": int(self.update_every_steps),
            "score_window_steps": int(self.score_window_steps),
            "ema_alpha": float(self.ema_alpha),
            "floor_weight": float(self.floor_weight),
            "weights": {k: float(v) for k, v in self._weights.items()},
            "usefulness_scores": {k: float(v) for k, v in self._usefulness_scores.items()},
            "mean_delta_pnl_scores": {
                k: float(v) for k, v in self._mean_delta_pnl_scores.items()
            },
            "delta_pnl_history": [
                {k: float(v) for k, v in row.items()} for row in self._delta_pnl_history
            ],
            "step": int(self._step),
            "last_updated": bool(self._last_updated),
            "last_update_reason": str(self._last_update_reason),
            "last_update_step": int(self._last_update_step),
        }

    def load_state_dict(self, payload: dict[str, object] | None) -> None:
        if not payload:
            return
        self.enabled = bool(payload.get("enabled", self.enabled))
        self.update_every_steps = int(payload.get("update_every_steps", self.update_every_steps))
        self.score_window_steps = int(payload.get("score_window_steps", self.score_window_steps))
        self.ema_alpha = float(payload.get("ema_alpha", self.ema_alpha))
        self.floor_weight = float(payload.get("floor_weight", self.floor_weight))
        self._weights = self._normalize(
            {
                aid: float((payload.get("weights", {}) or {}).get(aid, self._weights.get(aid, 0.0)))
                for aid in self.advisor_ids
            }
        )
        self._usefulness_scores = {
            aid: float((payload.get("usefulness_scores", {}) or {}).get(aid, 0.0))
            for aid in self.advisor_ids
        }
        self._mean_delta_pnl_scores = {
            aid: float((payload.get("mean_delta_pnl_scores", {}) or {}).get(aid, 0.0))
            for aid in self.advisor_ids
        }
        hist_raw = payload.get("delta_pnl_history", [])
        hist_items = []
        if isinstance(hist_raw, list):
            for row in hist_raw:
                if isinstance(row, dict):
                    hist_items.append(
                        {aid: float(row.get(aid, 0.0)) for aid in self.advisor_ids}
                    )
        self._delta_pnl_history = deque(
            hist_items,
            maxlen=max(8, int(self.score_window_steps)),
        )
        self._step = int(payload.get("step", self._step))
        self._last_updated = bool(payload.get("last_updated", self._last_updated))
        self._last_update_reason = str(payload.get("last_update_reason", self._last_update_reason))
        self._last_update_step = int(payload.get("last_update_step", self._last_update_step))


class AlphaAdvisor:
    """Causal alpha advisor with no sizing authority."""

    def __init__(self, cfg: AlphaAdvisorConfig) -> None:
        self.cfg = cfg
        self._ema_slow: float | None = None
        self._prev_ema_slow: float | None = None
        self._trend_bias_smoothed: float = 0.0
        self._carry_bias_smoothed: float = 0.0
        self._mean_reversion_bias_smoothed: float = 0.0
        self._price_history: deque[float] = deque(
            maxlen=max(
                int(cfg.mean_reversion_window_steps),
                int(cfg.chop_window_steps),
                8,
            )
            + 4
        )
        self._returns_history: deque[float] = deque(
            maxlen=max(
                8,
                int(cfg.downside_window_steps),
                int(cfg.skew_window_steps),
                int(cfg.vol_risk_short_window_steps),
                int(cfg.vol_risk_long_window_steps),
            )
        )
        self._funding_history: deque[float] = deque(
            maxlen=max(
                8,
                int(cfg.vol_risk_long_window_steps),
                int(cfg.funding_pressure_window_steps),
            )
        )
        self._prev_vol_spike: float = 0.0
        self._vol_risk_decay_streak: int = 0
        self._funding_pressure_ema_abs: float = 0.0
        self._vol_history: deque[float] = deque(
            maxlen=max(2, int(cfg.vol_median_window_steps))
        )
        self._skew_sign_history: deque[float] = deque(
            maxlen=max(8, int(cfg.skew_window_steps))
        )
        self._advisor_ids = [
            "trend",
            "carry",
            "vol",
            "mean_reversion",
            "chop_detector",
            "downside_volatility",
            "skew_asymmetry",
        ]
        if bool(cfg.vol_risk_premia_enabled):
            self._advisor_ids.append("vol_risk_premia")
        if bool(cfg.funding_pressure_enabled):
            self._advisor_ids.append("funding_pressure")
        self._fixed_weights_raw = {
            "trend": float(cfg.trend_weight),
            "carry": float(cfg.carry_weight),
            "vol": float(cfg.vol_weight),
            "mean_reversion": float(cfg.mean_reversion_weight),
            "chop_detector": float(cfg.chop_weight),
            "downside_volatility": float(cfg.downside_volatility_weight),
            "skew_asymmetry": float(cfg.skew_asymmetry_weight),
        }
        if bool(cfg.vol_risk_premia_enabled):
            self._fixed_weights_raw["vol_risk_premia"] = float(cfg.vol_risk_premia_weight)
        if bool(cfg.funding_pressure_enabled):
            self._fixed_weights_raw["funding_pressure"] = float(
                cfg.funding_pressure_weight
            )
        self._maturation = AlphaMaturationController(
            advisor_ids=self._advisor_ids,
            base_weights=self._fixed_weights_raw,
            enabled=bool(cfg.maturation_enabled),
        )
        self._snapshot = AlphaSnapshot()
        self._last_products = {aid: 0.0 for aid in self._advisor_ids}
        self._last_contributions = {aid: 0.0 for aid in self._advisor_ids}

    @staticmethod
    def _smooth(prev: float, value: float, alpha: float) -> float:
        a = float(np.clip(alpha, 0.0, 1.0))
        return float((1.0 - a) * prev + a * value)

    @staticmethod
    def _sign(x: float, eps: float = 1e-12) -> float:
        if x > eps:
            return 1.0
        if x < -eps:
            return -1.0
        return 0.0

    def update(self, observation: Observation, uncertainty: float | None = None) -> AlphaSnapshot:
        """Update advisory components from the current observation."""
        if not self.cfg.enabled:
            self._snapshot = AlphaSnapshot(
                trend_bias=0.0,
                carry_bias=0.0,
                mean_reversion_bias=0.0,
                downside_volatility_bias=0.0,
                skew_asymmetry_bias=0.0,
                vol_risk_premia_bias=0.0,
                funding_pressure_bias=0.0,
                vol_filter=1.0,
                chop_confidence=0.5,
                downside_volatility_confidence=0.0,
                skew_asymmetry_confidence=0.0,
                vol_risk_premia_confidence=0.0,
                funding_pressure_confidence=0.0,
                alpha_bias=1.0,
                advisor_signals={aid: 0.0 for aid in self._advisor_ids},
                advisor_confidences={aid: 0.0 for aid in self._advisor_ids},
                advisor_contributions={aid: 0.0 for aid in self._advisor_ids},
                alpha_weights=self._maturation.weights(),
                usefulness_scores=self._maturation.usefulness_scores(),
                mean_delta_pnl_scores=self._maturation.mean_delta_pnl_scores(),
            )
            return self._snapshot

        close = float(observation.close)
        self._price_history.append(close)
        self._returns_history.append(float(observation.returns_1))
        self._funding_history.append(float(observation.funding_rate or 0.0))
        ema_alpha = 2.0 / (max(1, int(self.cfg.trend_ema_slow_steps)) + 1.0)
        if self._ema_slow is None:
            self._ema_slow = close
            self._prev_ema_slow = close
        else:
            self._prev_ema_slow = self._ema_slow
            self._ema_slow = (1.0 - ema_alpha) * self._ema_slow + ema_alpha * close

        slope = float(self._ema_slow - (self._prev_ema_slow if self._prev_ema_slow is not None else self._ema_slow))
        trend_raw = self._sign(slope)
        self._trend_bias_smoothed = self._smooth(
            self._trend_bias_smoothed,
            trend_raw,
            float(self.cfg.trend_smoothing),
        )

        funding = float(observation.funding_rate or 0.0)
        carry_raw = self._sign(-funding)
        self._carry_bias_smoothed = self._smooth(
            self._carry_bias_smoothed,
            carry_raw,
            float(self.cfg.carry_smoothing),
        )

        meanrev_window = max(8, int(self.cfg.mean_reversion_window_steps))
        prices = np.array(self._price_history, dtype=float)
        if prices.size == 0:
            zscore = 0.0
        else:
            window_prices = prices[-meanrev_window:]
            center = float(np.mean(window_prices))
            spread = float(np.std(window_prices))
            zscore = float((close - center) / spread) if spread > 1e-12 else 0.0
        mean_reversion_raw = float(np.tanh(-zscore))
        self._mean_reversion_bias_smoothed = self._smooth(
            self._mean_reversion_bias_smoothed,
            mean_reversion_raw,
            float(self.cfg.trend_smoothing),
        )
        mean_reversion_confidence = float(np.clip(abs(zscore) / 2.0, 0.0, 1.0))

        downside_window = max(8, int(self.cfg.downside_window_steps))
        ret = np.array(list(self._returns_history)[-downside_window:], dtype=float)
        if ret.size == 0:
            downside_bias = 0.0
            downside_confidence = 0.0
        else:
            upside_sq = np.square(np.maximum(ret, 0.0))
            downside_sq = np.square(np.maximum(-ret, 0.0))
            upside_vol = float(np.sqrt(np.mean(upside_sq)))
            downside_vol = float(np.sqrt(np.mean(downside_sq)))
            denom = max(downside_vol + upside_vol, 1e-12)
            structural_s = float((downside_vol - upside_vol) / denom)
            total_vol = float(np.sqrt(np.mean(np.square(ret))))
            p = float(np.clip(self.cfg.downside_confidence_power, 1.0, 2.0))
            downside_share = downside_vol / max(total_vol, 1e-12)
            vol_confidence = float(np.clip(downside_share**p, 0.0, 1.0))
            downside_bias = float(np.clip(-structural_s * vol_confidence, -1.0, 1.0))
            downside_confidence = float(np.clip(abs(downside_bias), 0.0, 1.0))

        skew_window = max(8, int(self.cfg.skew_window_steps))
        r_skew = np.array(list(self._returns_history)[-skew_window:], dtype=float)
        if r_skew.size == 0:
            skew_asym = 0.0
            skew_signal = 0.0
            skew_confidence = 0.0
        else:
            down = r_skew[r_skew < 0.0]
            up = r_skew[r_skew > 0.0]
            down_vol = float(np.sqrt(np.mean(np.square(down)))) if down.size else 0.0
            up_vol = float(np.sqrt(np.mean(np.square(up)))) if up.size else 0.0
            skew_asym = float(
                np.clip(
                    (down_vol - up_vol) / (down_vol + up_vol + 1e-12),
                    -1.0,
                    1.0,
                )
            )
            skew_signal = float(np.clip(-skew_asym, -1.0, 1.0))
            asym_sign = self._sign(skew_asym)
            self._skew_sign_history.append(asym_sign)
            non_zero_hist = [s for s in self._skew_sign_history if abs(s) > 1e-12]
            if abs(asym_sign) > 1e-12 and non_zero_hist:
                persist = float(
                    np.mean([1.0 if float(s) == float(asym_sign) else 0.0 for s in non_zero_hist])
                )
            else:
                persist = 0.0
            skew_confidence = float(np.clip(abs(skew_asym) * persist, 0.0, 1.0))
        if uncertainty is not None:
            u = float(np.clip(uncertainty, 0.0, 1.0))
            skew_confidence *= 1.0 - u
        if not bool(self.cfg.skew_asymmetry_enabled):
            skew_signal = 0.0
            skew_confidence = 0.0

        vol_short_n = max(8, int(self.cfg.vol_risk_short_window_steps))
        vol_long_n = max(vol_short_n + 1, int(self.cfg.vol_risk_long_window_steps))
        r_hist = np.array(list(self._returns_history)[-vol_long_n:], dtype=float)
        if r_hist.size >= vol_short_n:
            rv_short = float(np.std(r_hist[-vol_short_n:], ddof=0))
            rv_long = float(np.std(r_hist, ddof=0))
        else:
            rv_short = 0.0
            rv_long = 0.0
        vol_spike = float(np.clip(rv_short / (rv_long + 1e-12) - 1.0, 0.0, 3.0))
        vol_spike_norm = float(np.clip(vol_spike / 3.0, 0.0, 1.0))
        decay_amount = float(max(self._prev_vol_spike - vol_spike, 0.0))
        decay_indicator = float(np.clip(decay_amount / (self._prev_vol_spike + 1e-12), 0.0, 1.0))
        if vol_spike > 1e-12 and decay_amount > 1e-12:
            self._vol_risk_decay_streak += 1
        else:
            self._vol_risk_decay_streak = 0
        decay_persistence = float(np.clip(self._vol_risk_decay_streak / 3.0, 0.0, 1.0))

        f_hist = np.array(list(self._funding_history)[-vol_long_n:], dtype=float)
        if f_hist.size >= 8:
            f_mu = float(np.mean(f_hist))
            f_sd = float(np.std(f_hist, ddof=0))
            funding_z_vrp = float(
                (float(observation.funding_rate or 0.0) - f_mu) / (f_sd + 1e-12)
            )
        else:
            funding_z_vrp = 0.0
        adverse_funding = float(np.clip((funding_z_vrp - 1.0) / 2.0, 0.0, 1.0))

        vol_risk_signal = float(
            np.clip(vol_spike_norm * decay_indicator * (1.0 - adverse_funding), 0.0, 1.0)
        )
        vol_risk_conf = float(np.clip(0.5 * vol_spike_norm + 0.5 * decay_persistence, 0.0, 1.0))
        if uncertainty is not None:
            u = float(np.clip(uncertainty, 0.0, 1.0))
            vol_risk_conf *= 1.0 - u
        if not bool(self.cfg.vol_risk_premia_enabled):
            vol_risk_signal = 0.0
            vol_risk_conf = 0.0
        self._prev_vol_spike = vol_spike

        funding_window = max(8, int(self.cfg.funding_pressure_window_steps))
        funding_hist = np.array(list(self._funding_history)[-funding_window:], dtype=float)
        if funding_hist.size >= 8:
            f_mu_pressure = float(np.mean(funding_hist))
            f_sd_pressure = float(np.std(funding_hist, ddof=0))
            funding_z = float(
                (float(observation.funding_rate or 0.0) - f_mu_pressure)
                / (f_sd_pressure + 1e-12)
            )
        else:
            funding_z = 0.0
        pressure = float(np.clip(funding_z / 3.0, -1.0, 1.0))
        funding_pressure_signal = float(np.clip(-pressure, -1.0, 1.0))
        persist_steps = max(8, int(self.cfg.funding_pressure_persistence_steps))
        persist_alpha = 2.0 / (persist_steps + 1.0)
        self._funding_pressure_ema_abs = (1.0 - persist_alpha) * self._funding_pressure_ema_abs + (
            persist_alpha * abs(pressure)
        )
        persist_scaled = float(np.clip(self._funding_pressure_ema_abs, 0.0, 1.0))
        funding_pressure_conf = float(np.clip(abs(pressure) * persist_scaled, 0.0, 1.0))
        if uncertainty is not None:
            u = float(np.clip(uncertainty, 0.0, 1.0))
            funding_pressure_conf *= 1.0 - u
        if not bool(self.cfg.funding_pressure_enabled):
            funding_pressure_signal = 0.0
            funding_pressure_conf = 0.0

        rv = float(max(0.0, observation.realized_vol))
        self._vol_history.append(rv)
        med = float(np.median(np.array(self._vol_history, dtype=float))) if self._vol_history else rv
        vol_lb = max(1, int(self.cfg.vol_rise_lookback_steps))
        if len(self._vol_history) > vol_lb:
            prior = float(list(self._vol_history)[-1 - vol_lb])
        elif len(self._vol_history) >= 2:
            prior = float(list(self._vol_history)[-2])
        else:
            prior = rv
        vol_rising = rv > prior + 1e-12
        vol_filter = 1.0 if (rv <= med + 1e-12 and not vol_rising) else float(np.clip(self.cfg.vol_filter_floor, 0.0, 1.0))

        chop_window = max(8, int(self.cfg.chop_window_steps))
        if len(self._price_history) >= chop_window + 1:
            seg = np.array(list(self._price_history)[-(chop_window + 1) :], dtype=float)
            direction = float(abs(seg[-1] - seg[0]))
            path = float(np.sum(np.abs(np.diff(seg))))
            efficiency = float(direction / path) if path > 1e-12 else 0.0
        else:
            efficiency = 0.5
        chop_confidence = float(np.clip(efficiency, 0.0, 1.0))

        trend_w = float(self._fixed_weights_raw.get("trend", 0.0))
        carry_w = float(self._fixed_weights_raw.get("carry", 0.0))
        vol_w = float(self._fixed_weights_raw.get("vol", 0.0))
        meanrev_w = float(self._fixed_weights_raw.get("mean_reversion", 0.0))
        chop_w = float(self._fixed_weights_raw.get("chop_detector", 0.0))
        downside_w = float(self._fixed_weights_raw.get("downside_volatility", 0.0))
        skew_w = float(self._fixed_weights_raw.get("skew_asymmetry", 0.0))
        vol_risk_w = float(self._fixed_weights_raw.get("vol_risk_premia", 0.0))
        funding_pressure_w = float(
            self._fixed_weights_raw.get("funding_pressure", 0.0)
        )
        vol_raw = float(2.0 * vol_filter - 1.0)
        trend_confidence = float(np.clip(abs(self._trend_bias_smoothed) * chop_confidence, 0.0, 1.0))
        signals = [
            AdvisorSignal(
                advisor_id="trend",
                signal=self._sign(self._trend_bias_smoothed),
                confidence=trend_confidence,
            ),
            AdvisorSignal(
                advisor_id="carry",
                signal=self._sign(self._carry_bias_smoothed),
                confidence=float(np.clip(abs(self._carry_bias_smoothed), 0.0, 1.0)),
            ),
            AdvisorSignal(
                advisor_id="vol",
                signal=self._sign(vol_raw),
                confidence=float(np.clip(abs(vol_raw), 0.0, 1.0)),
            ),
            AdvisorSignal(
                advisor_id="mean_reversion",
                signal=self._sign(self._mean_reversion_bias_smoothed),
                confidence=mean_reversion_confidence,
            ),
            AdvisorSignal(
                advisor_id="chop_detector",
                signal=self._sign(self._trend_bias_smoothed),
                confidence=chop_confidence,
            ),
            AdvisorSignal(
                advisor_id="downside_volatility",
                signal=self._sign(downside_bias),
                confidence=downside_confidence,
            ),
            AdvisorSignal(
                advisor_id="skew_asymmetry",
                signal=skew_signal,
                confidence=skew_confidence,
            ),
            AdvisorSignal(
                advisor_id="vol_risk_premia",
                signal=vol_risk_signal,
                confidence=vol_risk_conf,
            ),
            AdvisorSignal(
                advisor_id="funding_pressure",
                signal=funding_pressure_signal,
                confidence=funding_pressure_conf,
            ),
        ]
        advisor_signals = {s.advisor_id: float(s.signal) for s in signals}
        advisor_confidences = {s.advisor_id: float(s.confidence) for s in signals}
        self._last_products = {
            s.advisor_id: float(s.signal) * float(s.confidence) for s in signals
        }
        self._last_contributions = self._maturation.contributions(signals)

        carry_primary_mode = (
            abs(trend_w) <= 1e-12
            and abs(carry_w - 1.0) <= 1e-12
            and abs(vol_w) <= 1e-12
            and abs(meanrev_w) <= 1e-12
            and abs(chop_w) <= 1e-12
            and abs(downside_w) <= 1e-12
            and abs(skew_w) <= 1e-12
            and abs(vol_risk_w) <= 1e-12
            and abs(funding_pressure_w) <= 1e-12
        )
        if carry_primary_mode and not self.cfg.maturation_enabled:
            # Carry provides direction; vol_filter is a pure risk gate in [0, 1].
            carry_direction = self._sign(self._carry_bias_smoothed)
            alpha_bias = float(np.clip(carry_direction * vol_filter, -1.0, 1.0))
        else:
            if self.cfg.maturation_enabled:
                alpha_bias = self._maturation.combined_bias(signals)
            else:
                alpha_raw = (
                    trend_w * self._trend_bias_smoothed
                    + carry_w * self._carry_bias_smoothed
                    + vol_w * vol_raw
                    + meanrev_w * self._mean_reversion_bias_smoothed
                    + chop_w * (self._sign(self._trend_bias_smoothed) * chop_confidence)
                    + downside_w * downside_bias
                    + skew_w * (skew_signal * skew_confidence)
                    + vol_risk_w * (vol_risk_signal * vol_risk_conf)
                    + funding_pressure_w
                    * (funding_pressure_signal * funding_pressure_conf)
                )
                alpha_bias = float(np.clip(alpha_raw, -1.0, 1.0))

        updated, update_reason, update_step = self._maturation.last_update_meta()

        self._snapshot = AlphaSnapshot(
            trend_bias=float(np.clip(self._trend_bias_smoothed, -1.0, 1.0)),
            carry_bias=float(np.clip(self._carry_bias_smoothed, -1.0, 1.0)),
            mean_reversion_bias=float(np.clip(self._mean_reversion_bias_smoothed, -1.0, 1.0)),
            downside_volatility_bias=downside_bias,
            skew_asymmetry_bias=skew_signal,
            vol_risk_premia_bias=vol_risk_signal,
            funding_pressure_bias=funding_pressure_signal,
            vol_filter=float(np.clip(vol_filter, 0.0, 1.0)),
            chop_confidence=float(np.clip(chop_confidence, 0.0, 1.0)),
            downside_volatility_confidence=downside_confidence,
            skew_asymmetry_confidence=skew_confidence,
            vol_risk_premia_confidence=vol_risk_conf,
            funding_pressure_confidence=funding_pressure_conf,
            alpha_bias=alpha_bias,
            advisor_signals=advisor_signals,
            advisor_confidences=advisor_confidences,
            advisor_contributions=dict(self._last_contributions),
            alpha_weights=self._maturation.weights(),
            usefulness_scores=self._maturation.usefulness_scores(),
            mean_delta_pnl_scores=self._maturation.mean_delta_pnl_scores(),
            maturation_updated=bool(updated),
            maturation_update_reason=str(update_reason),
            maturation_step=int(update_step),
        )
        return self._snapshot

    def on_outcome(
        self,
        *,
        realized_return: float,
        advisor_delta_pnl: dict[str, float] | None = None,
        safe_for_learning: bool,
        drawdown_state: str,
        uncertainty: float,
        uncertainty_threshold: float,
    ) -> None:
        if not self.cfg.enabled:
            return
        self._maturation.observe_outcome(
            advisor_products=self._last_products,
            advisor_delta_pnl=advisor_delta_pnl,
            realized_return=float(realized_return),
            safe_for_learning=bool(safe_for_learning),
            drawdown_state=str(drawdown_state),
            uncertainty=float(uncertainty),
            uncertainty_threshold=float(uncertainty_threshold),
        )
        updated, update_reason, update_step = self._maturation.last_update_meta()
        self._snapshot.alpha_weights = self._maturation.weights()
        self._snapshot.usefulness_scores = self._maturation.usefulness_scores()
        self._snapshot.mean_delta_pnl_scores = self._maturation.mean_delta_pnl_scores()
        self._snapshot.maturation_updated = bool(updated)
        self._snapshot.maturation_update_reason = str(update_reason)
        self._snapshot.maturation_step = int(update_step)

    def maturation_schedule(self) -> tuple[int, int]:
        return self._maturation.schedule()

    def advisor_ids(self) -> list[str]:
        return list(self._advisor_ids)

    def snapshot(self) -> AlphaSnapshot:
        return self._snapshot

    def state_dict(self) -> dict[str, object]:
        return {
            "ema_slow": None if self._ema_slow is None else float(self._ema_slow),
            "prev_ema_slow": None if self._prev_ema_slow is None else float(self._prev_ema_slow),
            "trend_bias_smoothed": float(self._trend_bias_smoothed),
            "carry_bias_smoothed": float(self._carry_bias_smoothed),
            "mean_reversion_bias_smoothed": float(self._mean_reversion_bias_smoothed),
            "price_history": [float(x) for x in self._price_history],
            "returns_history": [float(x) for x in self._returns_history],
            "funding_history": [float(x) for x in self._funding_history],
            "prev_vol_spike": float(self._prev_vol_spike),
            "vol_risk_decay_streak": int(self._vol_risk_decay_streak),
            "funding_pressure_ema_abs": float(self._funding_pressure_ema_abs),
            "vol_history": [float(x) for x in self._vol_history],
            "skew_sign_history": [float(x) for x in self._skew_sign_history],
            "last_products": {k: float(v) for k, v in self._last_products.items()},
            "last_contributions": {k: float(v) for k, v in self._last_contributions.items()},
            "snapshot": asdict(self._snapshot),
            "maturation": self._maturation.state_dict(),
        }

    def load_state_dict(self, payload: dict[str, object] | None) -> None:
        if not payload:
            return

        def _with_maxlen(src: object, maxlen: int) -> deque[float]:
            vals: list[float] = []
            if isinstance(src, list):
                vals = [float(x) for x in src]
            return deque(vals, maxlen=maxlen)

        raw_ema = payload.get("ema_slow", self._ema_slow)
        self._ema_slow = None if raw_ema is None else float(raw_ema)
        raw_prev_ema = payload.get("prev_ema_slow", self._prev_ema_slow)
        self._prev_ema_slow = None if raw_prev_ema is None else float(raw_prev_ema)
        self._trend_bias_smoothed = float(payload.get("trend_bias_smoothed", self._trend_bias_smoothed))
        self._carry_bias_smoothed = float(payload.get("carry_bias_smoothed", self._carry_bias_smoothed))
        self._mean_reversion_bias_smoothed = float(
            payload.get("mean_reversion_bias_smoothed", self._mean_reversion_bias_smoothed)
        )
        self._price_history = _with_maxlen(payload.get("price_history", []), self._price_history.maxlen)
        self._returns_history = _with_maxlen(
            payload.get("returns_history", []), self._returns_history.maxlen
        )
        self._funding_history = _with_maxlen(
            payload.get("funding_history", []), self._funding_history.maxlen
        )
        self._prev_vol_spike = float(payload.get("prev_vol_spike", self._prev_vol_spike))
        self._vol_risk_decay_streak = int(
            payload.get("vol_risk_decay_streak", self._vol_risk_decay_streak)
        )
        self._funding_pressure_ema_abs = float(
            payload.get("funding_pressure_ema_abs", self._funding_pressure_ema_abs)
        )
        self._vol_history = _with_maxlen(payload.get("vol_history", []), self._vol_history.maxlen)
        self._skew_sign_history = _with_maxlen(
            payload.get("skew_sign_history", []), self._skew_sign_history.maxlen
        )
        self._last_products = {
            aid: float((payload.get("last_products", {}) or {}).get(aid, 0.0))
            for aid in self._advisor_ids
        }
        self._last_contributions = {
            aid: float((payload.get("last_contributions", {}) or {}).get(aid, 0.0))
            for aid in self._advisor_ids
        }
        self._maturation.load_state_dict(payload.get("maturation"))

        snap_raw = payload.get("snapshot")
        if isinstance(snap_raw, dict):
            # Only consume known fields so older snapshots remain forward-compatible.
            default = AlphaSnapshot()
            merged = {k: snap_raw.get(k, getattr(default, k)) for k in default.__dataclass_fields__}
            self._snapshot = AlphaSnapshot(**merged)
